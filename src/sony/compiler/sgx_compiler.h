/*
 * Copyright © 2026 Willi Ye
 * SPDX-License-Identifier: MIT
 *
 * The psp2sgx shader compiler: NIR -> sgx IR -> USSE.
 *
 * NIR keeps vectors (sgx_nir.c); sgx_vec.cpp translates it into the vector
 * USSE backend (usse/), with control flow where NIR leaves it
 * (device/sony/vita docs/gpu-driver.md section 5).
 *
 * Register conventions of the generated code:
 *   vertex program:   attribute a, component c in pa[4a + c]; position out
 *                     in o0..o3, the varyings (sgx_shader.varyings order)
 *                     after it, each its words
 *   fragment program: the varyings (sgx_shader.varyings order) iterated
 *                     into pa0 up, each its words, the texel the PDS
 *                     reads (sgx_shader.pds_tex_unit) after the first;
 *                     o0 holds the destination colour on entry
 *                     and the colour leaves through it
 *   both:             the secondary attribute image described by
 *                     sgx_shader.sa; temporaries r0..r7 are the code
 *                     generator's scratch
 */
#ifndef SGX_COMPILER_H
#define SGX_COMPILER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct nir_shader;
struct nir_shader_compiler_options;

#define SGX_MAX_ATTRIBS         16
#define SGX_MAX_TC              10      /* the texture coordinate sets TC0-TC9 a vertex carries */
#define SGX_MAX_VARYINGS        (SGX_MAX_TC + 1)        /* a pixel program's iterator issues:
                                                         * the sets and the position */
/* sampler units a stage reads, as libgxm's (sceGxmSetFragmentTexture and
 * sceGxmSetVertexTexture take 0-15): a unit's four control words are
 * secondary attributes the SMP names (SaSampler), nothing per unit beyond
 * them */
#define SGX_MAX_SAMPLERS        16
/* storage blocks a program binds (ES 3.1 asks 4 of a compute program) */
#define SGX_MAX_SSBOS           16      /* half of them atomic counter buffers (st) */
/* a tessellated draw's storage blocks (sgx_nir_tess.c): its record, then transform
 * feedback's four buffers, past the programs' own */
#define SGX_TESS_SSBO           (SGX_MAX_SSBOS - 5)
/* a buffer bound to sampler unit u: block SGX_TBO_BLOCK(u) past the storage blocks, its base
 * and its texel count in the size word (sgx_nir.c lower_buffer_tex, psp2sgx_draw.c) */
#define SGX_TBO_BLOCK(u)        (SGX_MAX_SSBOS + (u))
#define SGX_MAX_BLOCKS          (SGX_MAX_SSBOS + SGX_MAX_SAMPLERS)
/* image units a compute program binds (ES 3.1 asks 4), each two vec4 uniforms after the
 * dispatch's (sgx_nir_compute_to_vertex) */
#define SGX_MAX_IMAGES          4
/* a vertex variant's image units: its program's, then a merged program's (key vs.gs_images,
 * vs.tcs_images) */
#define SGX_MAX_VS_IMAGES       (2 * SGX_MAX_IMAGES)
#define SGX_MAX_SA              112     /* secondary attributes a program may use */
#define SGX_MAX_UBOS            16      /* constant buffers: 0 the default uniforms */
#define SGX_MAX_TEMPS           64
#define SGX_SCRATCH_TEMPS       8

enum sgx_stage {
   SGX_STAGE_VERTEX,
   SGX_STAGE_FRAGMENT,
   /* a geometry program: never compiled alone, a vertex variant runs it (sgx_nir_gs.c) */
   SGX_STAGE_GEOMETRY,
   /* a tessellation control program: never compiled alone, a vertex variant runs it
    * (sgx_nir_tess.c); an evaluation program compiles as a vertex program (key vs.tes) */
   SGX_STAGE_TESS_CTRL,
};

/* Tessellation (sgx_nir_tess.c): the memory a draw's passes share is a header, then a
 * record per patch: the count pass's words, the control program's levels, its patch
 * outputs (the key's tess_pmask, in order), then each output vertex's (tess_vmask) */
#define SGX_TESS_HEADER         64
#define SGX_TESS_INFO           64
#define SGX_TESS_LEVELS         32
/* the header's words: the evaluation draw's numbers (count, instances, first, base), the
 * patches of an instance, all patches, the primitives the feedback buffers take, the
 * primitives generated and written (the count pass's) */
#define SGX_TESS_H_PPI          4
#define SGX_TESS_H_PATCHES      5
#define SGX_TESS_H_CAP          6
#define SGX_TESS_H_GENERATED    7
#define SGX_TESS_H_WRITTEN      8
/* a record's count words: its first place in the feedback buffers (primitives), its
 * primitives (points in point mode), the rounded inner and outer levels, the levels the
 * positions take (the rounded ones for equal spacing), 1 for the one-primitive case */
#define SGX_TESS_I_BASE         0
#define SGX_TESS_I_COUNT        1
#define SGX_TESS_I_N            2
#define SGX_TESS_I_F            8
#define SGX_TESS_I_SINGLE       14

enum sgx_tess_prim { SGX_TESS_TRIANGLES, SGX_TESS_QUADS, SGX_TESS_ISOLINES };
enum sgx_tess_spacing { SGX_TESS_EQUAL, SGX_TESS_ODD, SGX_TESS_EVEN };

/* A geometry program's input primitives as the draw makes them (sgx_key vs.gs_topo) */
enum sgx_gs_topo {
   SGX_GS_POINTS,
   SGX_GS_LINES,
   SGX_GS_LINE_STRIP,
   SGX_GS_TRIANGLES,
   SGX_GS_TRIANGLE_STRIP,
   SGX_GS_LINES_ADJ,
   SGX_GS_LINE_STRIP_ADJ,
   SGX_GS_TRIANGLES_ADJ,
   SGX_GS_TRIANGLE_FAN,
   /* each vertex's place from the draw's primitives (SGX_SA_GS_PRIMS) */
   SGX_GS_LINE_LOOP,
   SGX_GS_TRIANGLE_STRIP_ADJ,
};

/* What a word of the secondary attribute image holds */
enum sgx_sa_kind {
   SGX_SA_UNIFORM,      /* float index into constant buffer 0 */
   SGX_SA_LITERAL,      /* the value itself */
   SGX_SA_SAMPLER,      /* texture state word (index & 3) of unit (index >> 2) */
   SGX_SA_BLEND_COLOR,  /* component (index) of the blend colour */
   /* the address of constant buffer 0's copy in memory, minus one word (a
    * load reads from one word past its address): the slots the program
    * loads (sgx_vec.cpp, UniformLoad) */
   SGX_SA_UNIFORM_BASE,
   /* uniform block (index)'s address less one word, and the byte offset
    * of the last word a load may start at, as a uint32 */
   SGX_SA_UBO_BASE,
   SGX_SA_UBO_LIMIT,
   /* gl_VertexID's base, an integer: the first vertex of a non-indexed
    * draw (the vertex PDS's IR0 counts from 0), an indexed draw's bias (IR0
    * is the index) */
   SGX_SA_FIRST_VERTEX,
   /* gl_InstanceIndex's base, an integer: the draw's first instance (IR1 counts from 0) */
   SGX_SA_FIRST_INSTANCE,
   /* a 2D array's (index >> 2) layers: index & 3 is 0 the last layer as a
    * float, 1 the layer stride in 4 KiB, 2 and 3 the first layer's address
    * word >> 12 and & 0xfff (sgx_vec.cpp, ArrayState) */
   SGX_SA_TEX_ARRAY,
   /* the view of unit (index >> 2) at its first level, integers: index & 3
    * is 0 its width, 1 its height, 2 its depth or layers (1 for 2D and
    * cubes), 3 its levels (textureSize, textureQueryLevels) */
   SGX_SA_TEX_SIZE,
   /* a 3D texture at unit (index >> 2) (sgx_vec.cpp SliceRead): index & 3
    * is 0 its levels' table less one word (per level the slice's word 1,
    * its first slice's page, its slice stride in pages), 1 and 2 word 0
    * point and linear filtered (no mipmaps, no bias), 3 word 3 */
   SGX_SA_TEX_3D,
   /* transform feedback buffer (index >> 2): index & 3 is 0 the address of
    * the draw's first vertex in it, 1 its stride in bytes; 2 (buffer 0's
    * word) the draw's vertices an instance, 3 (buffer 0's) the places the
    * buffers take: the vertices of whole primitives that fit */
   SGX_SA_XFB,
   /* the control word (index & 3) of unit (index >> 2)'s second plane
    * (SGX_TEX_PLANES) */
   SGX_SA_TEX_PLANE,
   /* render target (index >> 2) the program stores (sgx_rt): index & 3 is
    * 0 its address, 1 its row stride in bytes, 2 a two-plane target's
    * second plane, from the first */
   SGX_SA_RT,
   /* the address of the program's literal table (sgx_shader.mem_literals)
    * in memory, minus one word: the literals it loads (sgx_vec.cpp,
    * PlaceUniforms) */
   SGX_SA_LITERAL_BASE,
   /* vertex attribute (index >> 1)'s stream, as the vertex PDS fetches it:
    * index & 1 is 0 the address of the draw's first vertex less one word
    * (a load reads one word past), 1 the stride in bytes
    * (sgx_vec.cpp, load_per_vertex_input) */
   SGX_SA_ATTRIB,
   /* an indexed flat variant's indices (key vs.flat_index), as the draw
    * gave them: their address less one word (sgx_vec.cpp, IndexLoad) */
   SGX_SA_INDEX,
   /* storage block (index >> 2), ES 3.1: index & 3 is 0 its address, 1 its
    * address less one word (a load reads one word past), 2 its size in
    * bytes (sgx_vec.cpp, SsboLoad) */
   SGX_SA_SSBO,
   /* the program's scratch: 64 instances a pipe, SGX_SCRATCH_PIPES pipes, scratch_bytes an
    * instance (usse_ir.cpp SpillQuad) */
   SGX_SA_SCRATCH,
   /* the border colour of unit (index >> 2), component index & 3, as a read of the view
    * returns a texel: in the format's range, its missing channels 0 and alpha 1, the view's
    * swizzle applied; floats, integers for an integer format (psp2sgx_draw.c border_lane) */
   SGX_SA_TEX_BORDER,
   /* a geometry variant's draw's input primitives, an integer: a line loop's last line and
    * a triangle strip with adjacency's last triangle take other places (sgx_nir_gs.c
    * topo_place; load_num_vertices) */
   SGX_SA_GS_PRIMS,
   /* the address of the draw's block of textures' words (sgx_shader.mem_tex) in memory,
    * minus one word: a size, 3D, array or border word (SGX_SA_TEX_SIZE, _3D, _ARRAY,
    * _BORDER) where the samplers' words left them no room (sgx_vec.cpp, PlaceUniforms) */
   SGX_SA_TEX_MEM,
   /* a single 32-bit word promoted from a CPU-readable UBO slot:
    * value = (slot << 12) | (byte_off >> 2) */
   SGX_SA_UBO_WORD,
   /* uniform vec4 (value = slot 0..255) packed to ABGR8888 on CPU for SOP2 tint */
   SGX_SA_UNIFORM_U8888,
   /* uniform vec4 half (value = (slot << 1) | half) packed to 2x F16 on CPU */
   SGX_SA_UNIFORM_F16,
   /* 2 adjacent CPU-readable UBO float words packed to 2x F16 on CPU:
    * value = (slot << 12) | (first_word_idx & 0xfff) */
   SGX_SA_UBO_F16,
   /* sampler lod_bias (exact F32) for lowered 3D/NPOT reads: value = (unit << 2) | lane */
   SGX_SA_TEX_BIAS,
};

/* the pipes whose instances share a program's scratch: 4 a core (sgxfeaturedefs.h SGX543
 * SGX_FEATURE_NUM_USE_PIPES), 4 cores; 64 instances a pipe (sgxdefs.h EURASIA_MAX_USE_INSTANCES) */
#define SGX_SCRATCH_PIPES 16
#define SGX_SCRATCH_INSTANCES 64

struct sgx_sa_word {
   uint8_t kind;        /* enum sgx_sa_kind */
   uint32_t value;
};

/* Colour output formats of a fragment program */
enum sgx_color_fmt {
   SGX_COLOR_U8888,     /* four unorm bytes, lanes r g b a */
   SGX_COLOR_U8888_SRGB, /* the same, r g b sRGB-encoded */
   /* one word the PBE stores as it is (its F16, F16F16, F32 and U2U10U10U10
    * modes from a 32-bit o0): the key's color_word packs it */
   SGX_COLOR_WORD,
};

/* The variant key: state the program depends on beyond its source */
/* nir_tex_instr::backend_flags of a 3D texture's slice read (lower_tex3d):
 * coordinates (s, t, slice), the level in the lod source; the texels
 * filtered linearly in s and t with SLICE_LINEAR, or where the
 * nir_tex_src_backend1 source is not 0 */
#define SGX_TEX_SLICE          0x1
#define SGX_TEX_SLICE_LINEAR   0x2
#define SGX_TEX_LOD_BIAS       0x4
/* an explicit-level (txl) read of one texel: the sampler's words with
 * point filters and no mip blend (the hardware's linear filter at a texel's
 * centre still mixes in a little of its neighbours) */
#define SGX_TEX_POINT          0x4
/* a texelFetch's read (lower_offset_fetch, as textureLod at its level): the
 * unit's words made for a point sampler over every level of the view, value
 * | SGX_SA_FETCH, whatever sampler is bound (a fetch ignores sampler state;
 * one without a mip filter gave the words level 0 alone) */
#define SGX_TEX_FETCH          0x8
#define SGX_SA_FETCH           0x100

/* Render targets.  Target 0 goes through the PBE (SGX_RT_PBE, the key's
 * color_fmt) unless its format needs another store; every other target,
 * and target 0 then, the program stores itself at the pixel's address,
 * as the PowerVR driver writes extra targets on this core (b: usegen.c,
 * USEGenPixDirectFragment, with its 8-, 16- and 32-bit stores).  The
 * direct kinds say how the colour's lanes become a pixel's bytes. */
#define SGX_MAX_RTS 4
enum sgx_rt {
   SGX_RT_PBE = 0,      /* target 0: the PBE; another target: none */
   SGX_RT_W32,          /* lane x's word */
   SGX_RT_W64,          /* lanes x and y */
   SGX_RT_W128,         /* x and y, then z and w in the second plane */
   SGX_RT_I8X4,         /* four integers' low bytes in one word */
   SGX_RT_I16X2,        /* two integers' low halves in one word */
   SGX_RT_I16X4,        /* four integers' low halves in two words */
   SGX_RT_U8888,        /* four unorm bytes */
   SGX_RT_U8,           /* one unorm byte, r */
   SGX_RT_U88,          /* two unorm bytes, r and g */
   SGX_RT_I8,           /* an integer's low byte */
   SGX_RT_I8X2,         /* two integers' low bytes */
   SGX_RT_I16,          /* an integer's low half */
   SGX_RT_F16,          /* r as a half */
   SGX_RT_F16X2,        /* r and g as halves in one word */
   SGX_RT_F16X4,        /* four halves in two words */
   SGX_RT_F11F11F10,    /* r and g in 11 bits, b in 10, unsigned floats */
   SGX_RT_U10X3_2,      /* three integers' low 10 bits and one's low 2 */
   /* unorm half-words, the bytes' top bits as the PBE's packs keep them:
    * B5G6R5 (r in 15:11), B5G5R5A1 (a in 15, r in 14:10), B4G4R4A4 (a in
    * 15:12, r in 11:8) */
   SGX_RT_U565,
   SGX_RT_U5551,
   SGX_RT_U4444,
   /* RGB10_A2: three unorm 10-bit channels and a 2-bit alpha, r in the low bits */
   SGX_RT_N10X3_2,
};

/* What a sampler unit's format needs of a read (sgx_key tex.tex_kind) */
#define SGX_TEX_NARROW 0       /* channels an F16 read returns exactly */
#define SGX_TEX_WIDE   1       /* 16-bit fixed or F32 channels: F32 reads only */
#define SGX_TEX_INT    2       /* integers, NORM off: an F32 read, then to integers */
#define SGX_TEX_RAW    3       /* 32-bit integer channels: the raw texel's words */
/* four 32-bit channels, which no base format has: two planes of two
 * (SGX_SA_TEX_PLANE), read at the same point; F32 or raw reads */
#define SGX_TEX_PLANES     4
#define SGX_TEX_RAW_PLANES 5
/* U2U10U10U10 integers: the raw word (a U32 read), its fields split in
 * the program */
#define SGX_TEX_RAW_1010102 6
/* U8U8U8U8 raw read (FCONV=0): 4 bytes packed in one word, split into 4 uint lanes */
#define SGX_TEX_RAW_U8X4    7

/* A 3D read's sampler state, which the program applies (sgx_key) */
#define SGX_TEX3D_PRESENT      0x80
#define SGX_TEX3D_MAG_LINEAR   0x01
#define SGX_TEX3D_MIN_LINEAR   0x02
#define SGX_TEX3D_MIP_NEAREST  0x04
#define SGX_TEX3D_MIP_LINEAR   0x08
#define SGX_TEX3D_WRAP_REPEAT  0x10    /* else clamped to the edge */
#define SGX_TEX3D_WRAP_MIRROR  0x20
#define SGX_TEX3D_WRAP_MIRROR_ONCE 0x40    /* MIRROR_CLAMP_TO_EDGE */
#define SGX_TEX3D_WRAP_BORDER  0x100   /* CLAMP_TO_BORDER on r */
#define SGX_TEX3D_S_BORDER     0x200   /* CLAMP_TO_BORDER on s */
#define SGX_TEX3D_T_BORDER     0x400   /* CLAMP_TO_BORDER on t */
#define SGX_TEX3D_LOD_BIAS     0x800   /* apply sampler lod_bias (SGX_SA_TEX_BIAS) */

/* A filtered read of a 2D texture or array with a side that is no power of
 * two, repeated or mirrored: the hardware wraps a point read at the size
 * but not its bilinear footprint, so the program reads the four texels
 * itself (sgx_nir.c lower_npot_wrap). Wrap per axis, the filters as above */
#define SGX_NPOT_S_REPEAT      0x01
#define SGX_NPOT_S_MIRROR      0x02
#define SGX_NPOT_T_REPEAT      0x04
#define SGX_NPOT_T_MIRROR      0x08
#define SGX_NPOT_MAG_LINEAR    0x10
#define SGX_NPOT_MIN_LINEAR    0x20
#define SGX_NPOT_MIP_NEAREST   0x40
#define SGX_NPOT_MIP_LINEAR    0x80
/* a LINEAR_STRIDED view, which the hardware only clamps (the SGX hardware notes:
 * REPEAT and MIRROR wrap at the next power of two): every repeated or mirrored read, point
 * and integer ones too, wraps in the program */
#define SGX_NPOT_STRIDED       0x100
/* CLAMP_TO_BORDER on s or t: the hardware's border modes read a border stored with the image
 * (the SGX hardware notes), so the program puts the sampler's border colour
 * (SGX_SA_TEX_BORDER) where a texel read is outside (sgx_nir.c border_select, npot_level_read) */
#define SGX_NPOT_S_BORDER      0x200
#define SGX_NPOT_T_BORDER      0x400
/* MIRROR_CLAMP_TO_EDGE (the hardware's MIRROR_CLAMP), wrapped in the program where the
 * others are */
#define SGX_NPOT_S_MIRROR_ONCE 0x800
#define SGX_NPOT_T_MIRROR_ONCE 0x1000
/* 0 < max_lod <= 0.5 rounded lod_hi to 0: clamp mip level to 0, but test unclamped
 * lambda <= 0.0 for mag/min selection (Vulkan §15.6.3). */
#define SGX_NPOT_MAX_LOD_POS   0x2000
#define SGX_NPOT_LOD_BIAS      0x4000  /* apply sampler lod_bias (SGX_SA_TEX_BIAS) */

struct sgx_key {
   enum sgx_stage stage;
   /* a robust context's: storage block accesses past the block's size go to offset 0
    * (nir_lower_robust_access); uniform blocks and images are bounded anyway */
   bool robust;
   /* Standalone GXP (libgxm) compilation mode: container-ordered SAs, dependent samplers,
    * static UBO bounds, fragment output into pa0 for sceGxmShaderPatcher */
   bool gxp_mode;
   bool gxp_frag_f16;           /* true: half4 in pa0..pa1 (TypeF16); false: U8888 in pa0 */
   bool gxp_fast_int;           /* true: 16-bit PackS16/PackU16 fast float->int (like psp2cgc -fastint) */
   /* bound UBO slots (bit 1..SGX_MAX_UBOS-1) that are CPU-readable and have no
    * pending/aliased GPU writes: const-offset words may be promoted to SGX_SA_UBO_WORD */
   uint16_t ubo_cpu_mask;
   /* the sampler units the program reads, either stage */
   struct {
      /* per sampler unit a 3D texture is read from: its sampler's
       * SGX_TEX3D_* (sgx_nir.c lower_tex3d), 0 for the others */
      uint16_t tex3d[SGX_MAX_SAMPLERS];
      /* per sampler unit a buffer is bound to: its view's format (enum pipe_format), the
       * texels a program loads from memory (sgx_nir.c lower_buffer_tex); 0 for the others */
      uint16_t buffer_fmt[SGX_MAX_SAMPLERS];
      /* the units whose sampler picks the nearest mip level: an explicit
       * LOD is rounded to the level ES 3.0 takes, ceil(lod + 0.5) - 1, for
       * the hardware's LOD replace truncates (sgx_nir.c round_lod) */
      uint16_t mip_nearest;
      /* the units whose cube is no hardware CUBE (a side that is no power
       * of two: its faces are an array's six layers): the program picks
       * the face (sgx_nir.c lower_cube_layers) */
      uint16_t cube_layers;
      /* the units whose cube array is a hardware CUBE (Vulkan's view of a six-layer cube
       * image): the one cube read as a cube, its array coordinate dropped */
      uint16_t cube_one;
      /* per sampler unit a non-power-of-two 2D texture or array is read
       * from with wrap and a linear filter, a strided view with wrap, or a
       * 2D texture or array with a border: SGX_NPOT_*, else 0 */
      uint16_t npot_wrap[SGX_MAX_SAMPLERS];
      /* a 3D or npot_wrap unit's sampler LOD range as levels: the lowest in
       * bits 3:0, 15 less the highest in 7:4 (0: no limit) */
      uint8_t tex3d_lod[SGX_MAX_SAMPLERS];
      /* per sampler unit: the view's swizzle applied to what a read
       * returns (PIPE_SWIZZLE_* + 1 per lane, 0 for the texel as it
       * is: depth modes, ES 3.0's texture swizzle), and a shadow read's
       * comparison (PIPE_FUNC_* + 1, 0 for none); shadow_float: a
       * shadow read's texture is float depth (its reference unclamped) */
      uint8_t swizzle[SGX_MAX_SAMPLERS][4];
      uint8_t compare[SGX_MAX_SAMPLERS];
      uint8_t tex_kind[SGX_MAX_SAMPLERS];   /* SGX_TEX_* */
      /* units whose sampled format is provably unsigned normalized [0, 1] */
      uint16_t tex_unorm;
      /* units whose sampled format is non-sRGB R8G8B8A8_UNORM with identity swizzle,
       * non-shadow, non-MS (eligible for raw PDS_FCONV_NONE U8888 SOP2 fast path) */
      uint16_t tex_raw_u8888;
      /* units with textureLod() whose bound texture+sampler is single-level / non-mipmapped
       * with equal min/mag filters and zero LOD bias (txl(lod=0) == tex for PDS DOUTT) */
      uint16_t tex_no_mip;
      /* the units whose view is a multisampled texture of 2 or 4 samples,
       * each pixel's samples a block of texels (psp2sgx_resource.h
       * samples_kept; sgx_nir.c lower_ms) */
      uint16_t ms2, ms4;
      bool shadow_float;
   } tex;
   union {
      struct {
         /* components the vertex format supplies per attribute (0: the
          * attribute is not bound, it reads (0, 0, 0, 1)) */
         uint8_t attrib_components[SGX_MAX_ATTRIBS];
         /* the attributes of a 2_10_10_10 format, fetched as their one word and
          * taken apart by the program (sgx_nir_unpack_attribs); of those, the
          * signed and the normalized ones */
         uint16_t attrib_1010102, attrib_signed, attrib_norm;
         /* attributes of 8- and 16-bit channels, fetched as their words and taken apart
          * by the program (signed: attrib_signed): integers, or with attrib_float
          * converted to floats (normalized: attrib_norm), with attrib_half 16-bit floats;
          * attrib_bgra the first and third channels swapped */
         uint16_t attrib_int8, attrib_int16, attrib_float, attrib_half, attrib_bgra;
         /* transform feedback: the outputs the program's xfb_info names
          * stored to the buffers (SGX_SA_XFB); xfb_discard: the vertex
          * placed where nothing is drawn (rasterizer discard with feedback or
          * memory writes) */
         bool xfb, xfb_discard;
         /* a compute program run as vertices (sgx_nir_compute_to_vertex):
          * each placed where nothing is drawn */
         bool compute;
         /* the fragment program's flat varyings (bit n: VAR0 + n), which
          * go as 16-bit halves or 11+11+10-bit vec3 chunks for scalars
          * (sgx_nir_split_flat_outputs) */
         uint32_t flat_mask;
         uint32_t flat_scalar_mask;
         /* SGX_FLAT_*: the primitives whose last vertex's flat outputs
          * every vertex stores (sgx_nir_provoking_flat_outputs) */
         uint8_t flat_prim;
         /* with flat_prim: the attributes read per instance (a divisor),
          * the same at every vertex of a primitive */
         uint16_t instance_attribs;
         /* with flat_prim, an indexed draw: its indices' size, 2 or 4 (8-bit
          * ones are copied as 16), which the program reads itself; 0 for a
          * non-indexed draw */
         uint8_t flat_index;
         /* a geometry program run after this one (sgx_nir_gs.c): its id (0 none), the
          * draw's input primitives (enum sgx_gs_topo), and where its bindings start: its
          * sampler units at gs_units, its uniforms as constant buffer gs_ubos, its blocks
          * after, its storage blocks at gs_ssbos, its image units at gs_images (an indexed
          * draw's indices as flat_index gives them). With tes: over the evaluation draw,
          * gs_topo its primitives' */
         uint32_t gs_id;
         uint8_t gs_topo;
         uint8_t gs_units, gs_ubos, gs_ssbos, gs_images;
         /* a layered framebuffer's layer this draw renders, + 1: the geometry program's
          * primitives of other layers culled (0: every primitive) */
         uint8_t gs_layer;
         /* the geometry program's feedback outputs stored to the feedback buffers at storage
          * blocks SGX_TESS_SSBO + 1 and up, each primitive at its place (an invocation's
          * primitives a count known when compiled, sgx_gs_static_prims), the input primitives
          * the buffers take in the header at SGX_TESS_SSBO (SGX_TESS_H_CAP) */
         bool gs_xfb;
         /* tessellation (sgx_nir_tess.c). tcs_id: the control program run after this one
          * (0 none), its bindings after this one's (tcs_units, tcs_ubos, tcs_ssbos,
          * tcs_images); tes: this is the evaluation program, drawn a corner of a generated
          * primitive a vertex. Both: the patch's input and output vertices, its record's
          * layout (the per-vertex output slots and the PATCHn ones), the primitive mode
          * (enum sgx_tess_prim), spacing, order, point mode; tess_xfb: the evaluation
          * program's outputs stored to the feedback buffers at storage blocks
          * SGX_TESS_SSBO + 1 and up */
         uint32_t tcs_id;
         bool tes;
         uint8_t tess_in, tess_out;
         uint8_t tess_prim, tess_spacing;
         bool tess_cw, tess_points, tess_xfb;
         uint8_t tcs_units, tcs_ubos, tcs_ssbos, tcs_images;
         uint32_t tess_pmask;
         uint64_t tess_vmask;
         /* the image units (of SGX_MAX_VS_IMAGES) bound to a face of a twiddled cube, as
          * fs.image_faces */
         uint8_t image_faces;
         bool depth_clamp;
         bool clip_halfz;
      } vs;
      struct {
         uint8_t color_fmt;             /* enum sgx_color_fmt */
         /* SGX_COLOR_WORD: the sgx_rt kind that makes target 0's word */
         uint8_t color_word;
         uint8_t rt[SGX_MAX_RTS];       /* enum sgx_rt */
         /* the targets past the first the program stores sRGB-encoded */
         uint8_t rt_srgb;
         /* the targets of integer formats, and the signed ones of them (a framebuffer read's
          * channels as integers) */
         uint8_t rt_int, rt_sint;
         /* targets 1 and up: their colour masks (0xf all, 0 none) */
         uint8_t rt_colormask[SGX_MAX_RTS];
         /* targets 1 and up: the ones that blend and their functions and factors
          * (gallium's; the program blends them, sgx_vec.cpp StoreDirect) */
         uint8_t rt_blend_enable;
         struct {
            uint8_t rgb_func, rgb_src, rgb_dst, alpha_func, alpha_src, alpha_dst;
         } rt_blend[SGX_MAX_RTS];
         /* blend: the pipe_blend_state of target 0, 0 for none */
         bool blend_enable;
         uint8_t rgb_func, rgb_src, rgb_dst;
         uint8_t alpha_func, alpha_src, alpha_dst;
         uint8_t colormask;
         /* a translucent program (blend_enable or a partial colormask)
          * into a multisampled PBE target: its samples a pixel, 2 or 4;
          * the blend then runs per sample in a phase of its own
          * (sgx_vec.cpp FragmentEnd). 0 otherwise */
         uint8_t samples;
         /* the program runs per sample (sample shading, gl_SampleID and the rest) into a
          * target of this many samples, 2 or 4: a pixel-rate phase that does nothing, then
          * the whole program in the per-sample phase (sgx_vec.cpp SampleRate). 0 otherwise */
         uint8_t sample_rate;
         /* a program reading sample positions (interpolateAtSample) or gl_SampleMaskIn at
          * pixel rate into a target of this many samples, 0 otherwise */
         uint8_t pos_samples;
         /* gl_Layer as the program reads it: the layer a layered framebuffer's render
          * covers (psp2sgx_draw.c), 0 otherwise */
         uint8_t layer;
         /* the samples glSampleMask clears in a multisampled target: the program runs per
          * sample (sample_rate) and discards those (sgx_nir.c), 0 none */
         uint8_t sample_drop;
         /* target 0 a multisampled texture that keeps its samples, of this many (2 or
          * 4): the program, run per sample, stores its sample at the sample's texel
          * (psp2sgx_resource.h samples_kept), the PBE nothing. 0 otherwise */
         uint8_t rt_samples;
         /* the image units bound to a face of a twiddled cube: Morton order
          * (sgx_nir.c image_instr), as a compute program's faces */
         uint8_t image_faces;
         /* gl_FrontFacing: GL's front faces are those with BFCONTROL's bit set, the
          * counter-clockwise ones (front_ccw, psp2sgx_draw.c fs_key) */
         bool face_swap;
         /* the bound views' formats of the units the program accesses with no format
          * (st's PBO downloads: PIPE_CAP image_store_formatted), PIPE_FORMAT_NONE else */
         uint16_t image_fmt[SGX_MAX_IMAGES];
         /* clip distances written by VS (VARYING_SLOT_CLIP_DIST0 components 0..3) */
         uint8_t clip_dist_mask;
         /* true when the shader's tint uniform vec4 is in [0, 1] (safe for U8888 SOP2) */
         bool tint_unorm;
         /* fragment sampler units bound to single-level NEAREST or LINEAR 2D, 2D_ARRAY,
          * or CUBE textures with matching min/mag filters, zero LOD bias, and lod_lo == 0
          * (safe for SKIPINV / zero-LOD fast path) */
         uint16_t nolod_tex_mask;
         /* GL_SAMPLE_ALPHA_TO_COVERAGE on a multisampled target: runs per sample
          * and discards samples whose color0.a falls below (sample_id + 0.5) / ns */
         bool alpha_to_coverage;
      } fs;
   };
   /* GXP-only trailing fields (omitted from non-GXP hashing/comparing/copying). */
   uint32_t gxp_ubo_size[SGX_MAX_UBOS]; /* static byte size per UBO slot (0 = unclamped) */
   uint16_t gxp_tex_width[SGX_MAX_SAMPLERS];
   uint16_t gxp_tex_height[SGX_MAX_SAMPLERS];
};

#define SGX_KEY_SIZE(k) \
   ((k)->gxp_mode ? sizeof(struct sgx_key) : offsetof(struct sgx_key, gxp_ubo_size))

/* sgx_key vs.flat_prim: IR0 is the vertex's place in a list of lines or
 * triangles, of the draw's vertices or (vs.flat_index) of its indices */
#define SGX_FLAT_NONE      0
#define SGX_FLAT_LINES     1
#define SGX_FLAT_TRIANGLES 2

/* load_per_vertex_input's base for the index at place src0 of an indexed
 * flat variant's indices (SGX_SA_INDEX) */
#define SGX_INDEX_STREAM   SGX_MAX_ATTRIBS

/* A varying: the gl_varying_slot it carries and its words, 2 (S and T of a
 * coordinate set, iterated in two dimensions) or 4 */
struct sgx_varying {
   uint8_t slot;
   uint8_t components;
   uint8_t f16;
};

#define SGX_MAX_PDS_TEX 8

struct sgx_pds_tex {
   uint8_t unit;       /* sampler unit 0..15 */
   uint8_t coord_slot; /* VARYING_SLOT_* of interpolated UV */
   uint8_t pa_base;    /* first PA register holding texel */
   uint8_t pa_words;   /* 1 (raw u32), 2 (f16x4), or 4 (f32x4) */
   uint8_t format;     /* 0=f32x4 (0x30), 1=f16x4 (0x20), 2=raw u32 (0x40) */
};

#define SGX_MAX_FS_PDS_TEX 8

struct sgx_fs_pds_tex {
   uint8_t varying;       /* index in sh->varyings[] */
   uint8_t unit;          /* texture / sampler unit (0..SGX_MAX_SAMPLERS-1) */
   uint8_t f16;           /* 1 = PDS_FCONV_F16 (2 PA words) */
   uint8_t raw;           /* 1 = PDS_FCONV_NONE (1 PA word) */
   uint8_t pa_base;       /* first PA word of the returned texel */
};

struct sgx_sa_span {
   uint8_t dst;
   uint8_t len;
   uint16_t src;
};

struct sgx_shader {
   enum sgx_stage stage;
   uint64_t *code;
   unsigned num_instrs;
   unsigned num_temps;          /* highest temporary used + 1 */
   /* the most registers live at one instruction and where (the lowered list's index):
    * what a register budget failure or a near miss comes from (sgxcc prints them) */
   unsigned peak_live, peak_at;
   /* fragment: the temporaries a pixel's task takes (the DMS word's):
    * num_temps, or with key fs.samples num_temps for each sample, which the
    * per-sample phase runs as instances of the pixel's task */
   unsigned pixel_temps;
   unsigned num_pa;             /* primary attributes read */

   struct sgx_sa_word *sa;      /* num_sa of them */
   unsigned num_sa;
   uint8_t *sa_dyn_idx;         /* non-SGX_SA_LITERAL indices in sa[] (when num_sa <= 128) */
   uint32_t *sa_dyn_slot;       /* sa[sa_dyn_idx[k]].value when sa_dyn_all_uniform */
   struct sgx_sa_span *sa_dyn_spans; /* coalesced (dst, len, src) uniform spans */
   uint32_t *sa_template;       /* pre-filled literal values (0 for dynamic slots) */
   uint32_t max_sa_dyn_slot;    /* max entry of sa_dyn_slot[] */
   uint32_t sa_dyn_slot_base;   /* sa_dyn_slot[0] when sa_dyn_contig */
   uint16_t num_sa_dyn;
   uint16_t num_sa_spans;
   uint8_t sa_dyn_base;         /* sa_dyn_idx[0] when sa_dyn_contig */
   bool sa_dyn_all_uniform;     /* every dynamic slot in sa_dyn_idx is SGX_SA_UNIFORM */
   bool sa_dyn_contig;          /* sa_dyn_idx[k] == base+k && sa_dyn_slot[k] == slot_base+k */
   bool sa_spans_all_len2;      /* sa_dyn_spans != NULL && num_sa_spans > 0 && all len == 2 */
   /* SGX_SA_UNIFORM_BASE: the slots of constant buffer 0 the copy in
    * memory must hold (a load reaches no further) */
   unsigned uniform_mem_slots;
   /* SGX_SA_LITERAL_BASE: four words a literal, the ones the secondary
    * attributes did not hold */
   uint32_t *mem_literals;
   unsigned num_mem_literals;
   /* SGX_SA_TEX_MEM's block: words of the secondary attribute kinds it holds, which the draw
    * computes as it does those kinds' */
   struct sgx_sa_word *mem_tex;
   unsigned num_mem_tex;
   /* per constant buffer, the bytes from its start that its loads at
    * constant offsets read: those take no clamp, so the draw gives them
    * memory that far (psp2sgx_draw.c, ubo_address) */
   uint32_t ubo_reach[SGX_MAX_UBOS];
   /* the storage blocks the program reads or writes (SGX_SA_SSBO), and
    * whether it stores to memory (it waits for its stores to land) */
   uint32_t ssbo_mask;
   /* a fragment program reading target 0's colour (load_output): its draws translucent */
   bool reads_target;
   /* a fragment or vertex program's images: their parameters at uniform slot image_slot,
    * two vec4s a unit (sgx_nir_lower_images) */
   unsigned image_slot, num_images;
   bool stores_memory;
   /* the bytes of scratch an instance takes (SGX_SA_SCRATCH) */
   unsigned scratch_bytes;
   /* it has atomics: a vertex task an invocation (sgx_vec.cpp MemAtomic) */
   bool atomics;

   /* vertex: the attributes read (bit a); fragment: unused */
   uint32_t attribs_read;
   /* vertex: packed even-aligned starting PA register per attribute slot */
   uint8_t attrib_pa[SGX_MAX_ATTRIBS];
   /* vertex: max 32-bit words actually read per attribute slot (0 = full format) */
   uint8_t attrib_words_read[SGX_MAX_ATTRIBS];
   /* vertex: the vertex PDS writes IR0 (the vertex) to pa[sysval_pa] and
    * IR1 (the instance) to pa[sysval_pa + 2] when the program reads them */
   bool reads_vertex_id, reads_instance_id;
   uint8_t sysval_pa;
   /* vertex, key vs.flat_index: the program reads the draw's indices and
    * loads its per-vertex attributes itself, so the draw lists its corners
    * in order (IR0 = the place) and the PDS fetches per-instance
    * attributes only.  Unset when the flat values read nothing per vertex
    * (the variant draws as any indexed one) */
   bool loads_indices;
   /* vertex: the outputs after the position; fragment: the inputs */
   struct sgx_varying varyings[SGX_MAX_VARYINGS];
   unsigned num_varyings;
   unsigned num_varying_words;  /* the sum of their words */
   /* vertex: gl_PointSize in the word after the varyings' (the PowerVR
    * compiler's place for it), OUTSELECTS' SIZE */
   bool writes_psiz;

   /* fragment: up to SGX_MAX_FS_PDS_TEX non-dependent texture reads issued by
    * the PDS before the program starts. Used varyings (bitmask
    * pds_varying_used_mask) are emitted as USE iterators first, followed by
    * the texture-only DOUTIs + DOUTTs in pds_tex[] order. */
   uint8_t num_pds_tex;
   uint32_t pds_varying_used_mask;
   struct sgx_fs_pds_tex pds_tex[SGX_MAX_FS_PDS_TEX];
   int pds_tex_unit;            /* legacy mirror of pds_tex[0].unit, or -1 */
   bool pds_tex_coord_read;
   bool pds_tex_f16;
   bool pds_tex_raw;            /* 1-word PDS_FCONV_NONE U8888 texel in pa0 */
   unsigned num_pa_issued;      /* fragment: the words the PDS writes to pa */

   bool uses_kill;
   bool writes_depth;           /* gl_FragDepth: `depthf`, the ISP's depth feedback */
   /* it branches on values its instances differ in: each instance runs on
    * its own (DOUTU per-instance mode) */
   bool per_instance;
   /* GXP metadata: instruction start of each PHAS, Container 14/19 SA split,
    * optional secondary program (uniform-hoisted ALU), and multi-query PDS table */
   uint32_t phase_starts[8];
   unsigned num_phases;
   unsigned gxp_uniform_floats;
   unsigned gxp_data_base;
   uint64_t *sec_code;
   unsigned num_sec_instrs;
   unsigned gxp_sec_regs;
   struct sgx_pds_tex gxp_pds_tex[SGX_MAX_PDS_TEX];
   unsigned gxp_num_pds_tex;
   char *disasm;                /* the IR listing when requested */
};

struct sgx_compile_options {
   bool print_ir;
   /* the secondary attributes kept back for the literals the translation makes itself
    * (0: 16); a program that needed more is refused with sa_short set to the words it
    * lacked, and compiles with them added (psp2sgx_program.c) */
   unsigned sa_reserve;
   unsigned sa_short;
   /* spill: the translation keeps the scratch's secondary attributes and the allocator may
    * spill quads to it (usse_ir.cpp SpillQuad); spill_short: refused for its register budget
    * without them, so the caller compiles it again with spill set (psp2sgx_program.c) */
   bool spill;
   bool spill_short;
   /* no_sec_hoist: disable secondary hoisting on retry; sec_hoist_retry: failed with
    * secondary hoisting active, so psp2sgx_program.c re-deserializes a fresh NIR
    * (FindPdsTex mutates nir_tex_src_coord in place) and retries with no_sec_hoist */
   bool no_sec_hoist;
   bool sec_hoist_retry;
   /* key vs.gs_id: the geometry program, prepared (sgx_nir_prepare_gs); the compile changes
    * it, the caller frees it */
   struct nir_shader *gs;
   /* key vs.tcs_id: the control program, prepared; the compile changes it, the caller
    * frees it */
   struct nir_shader *tcs;
};

/*
 * Compiles a shader that went through sgx_nir_prepare().  Returns NULL and
 * sets *error when the program uses something the backend does not support.
 */
struct sgx_shader *sgx_compile(struct nir_shader *s, const struct sgx_key *key,
                               struct sgx_compile_options *opts,
                               const char **error);
void sgx_shader_free(struct sgx_shader *sh);
bool sgx_usse_or_word(uint64_t *w, unsigned dst_bank, unsigned dst, unsigned a_bank, unsigned a,
                      unsigned b_bank, unsigned b);

/* The NIR options the backend wants the state tracker and tgsi_to_nir to
 * use */
const struct nir_shader_compiler_options *sgx_nir_options(void);

/* Lowering and optimisation to the form sgx_compile() accepts */
void sgx_nir_prepare(struct nir_shader *s);
void sgx_nir_prepare_gxp(struct nir_shader *s);
/* A variant's 3D reads as slice reads, with the key's sampler state */
bool sgx_nir_lower_tex3d(struct nir_shader *s, const struct sgx_key *key);
bool sgx_nir_lower_npot_wrap(struct nir_shader *s, const struct sgx_key *key);
/* a program's storage blocks moved up by `by` (a merged variant's second program) */
void sgx_nir_offset_ssbos(struct nir_shader *s, unsigned by);
bool sgx_nir_round_lod(struct nir_shader *s, const struct sgx_key *key);
bool sgx_nir_lower_query_lod(struct nir_shader *s, const struct sgx_key *key);
struct nir_builder;
struct nir_def;
struct nir_tex_instr;
struct nir_def *sgx_nir_cube_lod(struct nir_builder *b, struct nir_tex_instr *tex,
                                 struct nir_def *dpdx, struct nir_def *dpdy,
                                 const struct sgx_key *key);
bool sgx_nir_lower_ms(struct nir_shader *s, const struct sgx_key *key);
enum pipe_format;
bool sgx_image_format_ok(enum pipe_format f);
/* A compute program's shared variables in memory and its phases (split at its barriers)
 * as programs of their own: how many, at most `max`; the words an invocation spills */
/* the phases a compute program splits into at its barriers, unrolled loops' included */
#define SGX_MAX_PHASES          512
/* the uniform words the control flow around a compute program's barriers may read */
#define SGX_MAX_SPEC            8
unsigned sgx_nir_compute_phases(struct nir_shader *s, unsigned mem_slot,
                                struct nir_shader **out, unsigned max, unsigned *spill_words);
/* `slot`: the dispatch's vec4 uniform, the images' after it */
void sgx_nir_unpack_attribs(struct nir_shader *s, const struct sgx_key *key);
void sgx_shader_init_sa_dyn(struct sgx_shader *sh);

static inline bool
sgx_vs_hw_unpack_ok(const struct sgx_key *key)
{
   return !key->gxp_mode && !key->vs.gs_id && !key->vs.tcs_id && !key->vs.tes;
}
void sgx_nir_inf_compares(struct nir_shader *s);
bool sgx_nir_widen_bool_phis(struct nir_shader *s);
void sgx_nir_compute_to_vertex(struct nir_shader *s, unsigned slot, unsigned faces,
                               bool indirect);
unsigned sgx_nir_flat_images(struct nir_shader *s);
/* the formats a buffer texture's texels are read in (lower_buffer_tex) */
bool sgx_buffer_format_ok(enum pipe_format f);
void sgx_nir_lower_buffer_textures(struct nir_shader *s, const struct sgx_key *key);
/* a fragment or vertex program's `images` image units as memory accesses, their parameters in
 * the uniforms after its own: returns the first slot */
unsigned sgx_nir_lower_images(struct nir_shader *s, unsigned images, unsigned faces,
                              const uint16_t *formats);
/* a program's image units moved up by `by` (a merged variant's second program) */
void sgx_nir_offset_images(struct nir_shader *s, unsigned by);
unsigned sgx_nir_formatless_images(struct nir_shader *s);
/* -1: no barrier inside control flow; -2: one whose control flow reads more than uniforms
 * and constants; else the count of uniform words (slot * 4 + component) put in words */
int sgx_nir_barrier_uniforms(struct nir_shader *s, unsigned *words, unsigned max);
void sgx_nir_specialize(struct nir_shader *s, const unsigned *words, const uint32_t *values,
                        unsigned n);
bool sgx_nir_lower_gather(struct nir_shader *s, const struct sgx_key *key);
bool sgx_nir_lower_const_tex_size(struct nir_shader *s, const struct sgx_key *key);
bool sgx_nir_lower_cube_layers(struct nir_shader *s, const struct sgx_key *key);
bool sgx_nir_lower_tex_state(struct nir_shader *s, const struct sgx_key *key);
bool sgx_nir_saturate_int_targets(struct nir_shader *s, const struct sgx_key *key);
uint32_t sgx_nir_flat_inputs(struct nir_shader *s);
uint32_t sgx_nir_flat_scalar_inputs(struct nir_shader *s);
bool sgx_nir_split_flat_outputs(struct nir_shader *s, uint32_t mask, uint32_t scalar_mask);
bool sgx_nir_provoking_flat_outputs(struct nir_shader *s, const struct sgx_key *key);
void sgx_nir_listed_vertex(struct nir_shader *s, const struct sgx_key *key);
/* the flat variants' loads (sgx_nir.c): the index at place p; impl's vertex reads at v */
struct nir_builder;
struct nir_def;
struct nir_function_impl;
struct nir_def *sgx_nir_index_at(struct nir_builder *b, struct nir_def *p);
void sgx_nir_read_vertex(struct nir_function_impl *impl, const struct sgx_key *key,
                         struct nir_def *k, struct nir_def *v);
/* impl's memory writes and atomics where cond holds (sgx_nir.c) */
void sgx_nir_writes_if(struct nir_function_impl *impl, struct nir_def *cond);
/* geometry programs (sgx_nir_gs.c) */
void sgx_nir_prepare_gs(struct nir_shader *s);
void sgx_nir_finish_merged(struct nir_shader *s);
bool sgx_nir_lower_robust_ssbo(struct nir_shader *s);
bool sgx_nir_lower_sample_vars(struct nir_shader *s, unsigned samples, unsigned pos_samples);
bool sgx_nir_lower_fs_layer(struct nir_shader *s, unsigned layer);
bool sgx_nir_lower_depth_clamp(struct nir_shader *s, bool clip_halfz);
bool sgx_nir_lower_fs_clip_dist(struct nir_shader *s, uint8_t clip_dist_mask);
bool sgx_nir_drop_samples(struct nir_shader *s, unsigned drop);
bool sgx_nir_alpha_to_coverage(struct nir_shader *s, unsigned samples);
unsigned sgx_gs_topo_vertices(unsigned topo);
unsigned sgx_gs_slots(unsigned out_prim, unsigned max_vertices);
int sgx_gs_static_prims(struct nir_shader *gs);
const char *sgx_nir_merge_gs(struct nir_shader *s, struct nir_shader *gs,
                             const struct sgx_key *key);
/* tessellation (sgx_nir_tess.c) */
void sgx_nir_prepare_tess(struct nir_shader *s);
bool sgx_nir_tcs_has_barrier(struct nir_shader *tcs);
bool sgx_nir_split_shared_offsets(struct nir_shader *s);
unsigned sgx_tess_patch_bytes(unsigned out_vertices, uint64_t vmask, uint32_t pmask);
unsigned sgx_tess_corners(const struct sgx_key *key);
const char *sgx_nir_merge_tcs(struct nir_shader *s, struct nir_shader *tcs,
                              const struct sgx_key *key);
const char *sgx_nir_tes_vertex(struct nir_shader *s, const struct sgx_key *key);
void sgx_nir_tess_gs_input(struct nir_builder *b, const struct sgx_key *key, struct nir_def *p,
                           struct nir_def **live, struct nir_def **id, struct nir_def **place,
                           struct nir_def **cap);
struct nir_shader *sgx_nir_tess_count_program(const struct nir_shader_compiler_options *o);

#ifdef __cplusplus
}
#endif

#endif
