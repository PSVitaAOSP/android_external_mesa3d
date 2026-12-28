/*
 * Copyright © 2026 Willi Ye
 * SPDX-License-Identifier: MIT
 *
 * The context: bound state, shader programs and their variants, and the
 * job (one render of one framebuffer) that draws accumulate into.
 */
#ifndef PSP2SGX_CONTEXT_H
#define PSP2SGX_CONTEXT_H

#include "pipe/p_context.h"
#include "pipe/p_state.h"
#include "util/slab.h"
#include "util/u_dynarray.h"

#include "psp2sgx_etc2.h"
#include "psp2sgx_screen.h"
#include "sgx_compiler.h"

struct blitter_context;
struct u_upload_mgr;
struct primconvert_context;
struct hash_table;
struct nir_shader;
struct psp2sgx_job;
struct psp2sgx_scene;

struct psp2sgx_variant {
   struct sgx_key key;
   struct sgx_shader *shader;
   uint32_t code_va;            /* in the stage's code window */
   struct psp2sgx_bo *code_bo;  /* the window's chunk holding it */
   uint32_t sec_va;             /* optional uniform-hoisted secondary program */
   uint32_t sec_size;           /* uploaded secondary byte size (for free_code) */
   struct psp2sgx_bo *sec_bo;   /* the window's chunk holding sec_va */
   bool sa_per_draw;            /* SA contains per-draw dynamic values (first_vertex/index/xfb/etc.) */
   /* Precomputed pixel DMS word and vertex OUTSELECTS/TEXSIZE words. */
   uint32_t fs_dms_word;
   uint32_t vs_dms_key;
   uint32_t vs_dms_w2, vs_dms_w4, vs_dms_w5;
   uint32_t vs_outselects;
   uint32_t vs_texsize;
   /* Precomputed DOUTU word 0 and static fragment ISP pass/depth-only properties. */
   uint32_t code_doutu0;
   uint32_t sec_doutu0;
   bool fs_can_depth_only_cb;
   bool fs_can_depth_only_nocb;
   uint8_t fs_pass_novis;
   uint8_t fs_pass_vis;
   uint8_t fs_uses;
};

struct psp2sgx_program {
   enum sgx_stage stage;
   /* the prepared NIR, serialized: a live nir_shader costs 100 KiB and more
    * in allocator slabs however small it is, and a variant is compiled once */
   void *nir_blob;
   size_t nir_size;
   void *prepared_blob;         /* prepared NIR cached in-process to avoid repeat sgx_nir_prepare */
   size_t prepared_size;
   struct hash_table *variants; /* sgx_key -> psp2sgx_variant */
   /* recent variants found: draws mostly ask for a small working set, avoiding
    * key hashing on alternating state variants */
#define PSP2SGX_VARIANT_MRU 4
   struct psp2sgx_variant *last[PSP2SGX_VARIANT_MRU];
   uint8_t last_mru, last_next;
   uint16_t tex3d_units;        /* the sampler units it reads 3D textures from */
   uint16_t tex_units;          /* the sampler units it reads */
   uint16_t shadow_units;       /* those it reads with a comparison */
   uint16_t txl_units;          /* those it reads with nir_texop_txl */
   uint32_t flat_mask;          /* fragment: its flat varyings (sgx_key vs.flat_mask) */
   uint32_t flat_scalar_mask;   /* fragment: scalar flat varyings (11+11+10-bit vec3) */
   uint8_t clip_dist_mask;      /* vertex: VARYING_SLOT_CLIP_DIST0 components written */
   /* transform feedback: the buffers its outputs go to, their strides in
    * bytes (the NIR's xfb_info) */
   uint8_t xfb_buffers;
   uint16_t xfb_stride[PIPE_MAX_SO_BUFFERS];
   /* a compute program run as vertices (sgx_key vs.compute) */
   bool compute;
   /* its image units (a merged program's go after the vertex program's: sgx_key
    * vs.gs_images, vs.tcs_images), and its 2D ones, which a face of a twiddled cube may be
    * bound to (sgx_key fs.image_faces, vs.image_faces) */
   uint8_t images, flat_images;
   /* fragment: the image units it accesses with no format (sgx_key fs.image_fmt) */
   uint8_t formatless_images;
   /* fragment: it reads the framebuffer (sgx_shader.reads_target) */
   bool reads_target;
   /* fragment: it runs per sample whatever the minimum (gl_SampleID, gl_SamplePosition,
    * `sample` inputs: shader_info fs.uses_sample_shading) */
   bool sample_shading;
   /* fragment: it reads sample positions by index (interpolateAtSample: sgx_key
    * fs.pos_samples) */
   bool reads_sample_pos;
   bool reads_sample_mask;
   /* fragment: it reads gl_FrontFacing (sgx_key fs.face_swap) */
   bool reads_face;
   /* fragment: it reads gl_Layer (sgx_key fs.layer); geometry: it writes it */
   bool reads_layer, writes_layer;
   /* vertex: the attributes it reads (load_input's bases) */
   uint16_t attribs;
   /* vertex: it writes gl_PointSize; any: it writes memory (storage, images, atomics) */
   bool writes_psiz, writes_memory;
   /* the constant buffers it reads: the default uniforms and its blocks up to the highest
    * (SGX_MAX_UBOS for one indexed at run time); its storage blocks up to the highest
    * (SGX_MAX_SSBOS so) */
   uint8_t ubo_slots, ssbo_slots;
   /* fragment: cb0 vec4 uniform slot used in single-tex tinted quad (tex * u_color),
    * or -1 if the shader is not a single-tex tinted quad */
   int16_t tint_uniform_slot;
   /* a geometry program (sgx_nir_gs.c): its primitives (mesa_prim), max_vertices and
    * invocations, the primitives an invocation completes when known at compile time (-1
    * not: sgx_gs_static_prims), and the merged variants' key id */
   uint8_t gs_in_prim, gs_out_prim;
   uint16_t gs_max_vertices;
   uint8_t gs_invocations;
   int16_t gs_static_prims;
   uint32_t gs_id;
   /* tessellation (sgx_nir_tess.c): a control program's output vertices, the slots of its
    * per-vertex outputs and its PATCHn ones (its record's layout), the merged variants' key
    * id; an evaluation program (tes, compiled as a vertex program): its primitive mode
    * (enum sgx_tess_prim), spacing, order and point mode */
   uint8_t tess_out;
   /* a control program with barriers: one invocation a patch runs them all (sgx_nir_tess.c
    * serialize_tcs) */
   bool tcs_serial;
   uint64_t tess_vmask;
   uint32_t tess_pmask;
   uint32_t tcs_id;
   bool tes;
   /* true if nir_blob was already run through sgx_nir_prepare*(); false when
    * raw NIR was kept so disk-cache hits skip sgx_nir_prepare(). */
   bool nir_prepared;
   /* true once psp2sgx_link_shader() has linked/mutated this program's nir_blob
    * so a shader object shared across multiple glLinkProgram() calls is not
    * mutated a second time in place. */
   bool linked;
   uint8_t tess_prim, tess_spacing;
   bool tess_cw, tess_points;
};

/* a compute program as a vertex program (sgx_nir_compute_to_vertex) */
/* a compute program for what a dispatch binds: a program a phase, split at its barriers
 * (sgx_nir_compute_phases) */
struct psp2sgx_compute_variant {
   struct psp2sgx_compute_variant *next;
   unsigned faces;              /* the image units bound to a face of a twiddled cube */
   bool indirect;               /* the group counts read from memory */
   uint32_t values[SGX_MAX_SPEC];       /* the words of psp2sgx_compute.spec */
   unsigned phases;
   struct psp2sgx_program **prog;
   unsigned spill_words;        /* an invocation's words kept across barriers */
};

struct psp2sgx_compute {
   struct psp2sgx_compute_variant *variants;   /* the newest first */
   unsigned num_variants;
   /* the program, when a dispatch makes its variants */
   struct nir_shader *src;
   unsigned flat_images;        /* the units it reads or writes not as cubes */
   /* barriers under control flow (sgx_nir_specialize), the uniform words it reads */
   bool nested;
   unsigned spec[SGX_MAX_SPEC];
   unsigned num_spec;
   unsigned block[3];           /* the work group size */
   unsigned slot;               /* the uniform slot of the dispatch's vec4 */
   unsigned images;             /* the image units it reads, two vec4s each after slot */
   /* the vec4 after the images' (spill and shared buffers), when it has either */
   unsigned mem_slot;
   unsigned shared_size;        /* a work group's shared bytes */
};

#define PSP2SGX_STAGE_COMPUTE 2
/* the geometry program's bindings, which its draws move after the vertex program's */
#define PSP2SGX_STAGE_GEOMETRY 3
/* the tessellation programs' bindings, which their passes move into the vertex stage's
 * (psp2sgx_draw.c tess_draw) */
#define PSP2SGX_STAGE_TESS_CTRL 4
#define PSP2SGX_STAGE_TESS_EVAL 5
#define PSP2SGX_STAGES 6

/* an image unit's two vec4 uniforms (sgx_nir.c image_instr) */
void psp2sgx_image_uniforms(const struct pipe_image_view *v, uint32_t *u);

/* a stage's slot in the per-stage state: vertex 0, fragment 1, compute 2, geometry 3,
 * tessellation control 4 and evaluation 5 */
static inline unsigned
psp2sgx_stage_slot(mesa_shader_stage shader)
{
   return shader == MESA_SHADER_VERTEX ? 0 : shader == MESA_SHADER_FRAGMENT ? 1 :
          shader == MESA_SHADER_COMPUTE ? PSP2SGX_STAGE_COMPUTE :
          shader == MESA_SHADER_GEOMETRY ? PSP2SGX_STAGE_GEOMETRY :
          shader == MESA_SHADER_TESS_CTRL ? PSP2SGX_STAGE_TESS_CTRL :
          shader == MESA_SHADER_TESS_EVAL ? PSP2SGX_STAGE_TESS_EVAL : PSP2SGX_STAGES;
}

struct psp2sgx_so_target {
   struct pipe_stream_output_target base;
   uint32_t filled;             /* bytes written past buffer_offset */
   /* a tessellated draw's primitives written, counted on the GPU (the word at
    * pending_word of pending), pending_bytes each: added to filled when next needed */
   struct psp2sgx_bo *pending;
   unsigned pending_word, pending_bytes;
};

struct psp2sgx_sampler_state {
   uint32_t id;                 /* monotonic id for view->cached_words validation */
   /* texture word 0's filters, addressing and LOD bias (psp2sgx_state.c) */
   uint32_t word0;
   bool use_mips;
   bool same_filter;
   bool has_lod_bias;
   float lod_bias;
   /* the levels min_lod and max_lod leave sampled: the lowest and highest,
    * from the base level (psp2sgx_texture_words clamps them to the view) */
   uint8_t lod_lo, lod_hi;
   bool max_lod_le_zero;
   /* a 3D read's filters and r/s/t border addressing, which the program does
    * (SGX_TEX3D_* in the variant key) */
   uint16_t tex3d;
   /* SGX_NPOT_* of its wraps and filters, for non-power-of-two textures and borders */
   uint16_t npot;
   uint8_t compare;             /* PIPE_FUNC_* + 1 with a comparison, else 0 */
   union pipe_color_union border;
};

struct psp2sgx_sampler_view {
   struct pipe_sampler_view base;
   uint32_t cached_sampler_id;
   uint32_t cached_bo_handle;
   uint32_t cached_bo_va;
   bool cached_valid;
   uint32_t cached_words[4];
   uint64_t key_sig;
};

struct psp2sgx_vertex_elements {
   unsigned num;
   struct pipe_vertex_element e[SGX_MAX_ATTRIBS];
   uint8_t words[SGX_MAX_ATTRIBS];
};

struct psp2sgx_rasterizer_state {
   struct pipe_rasterizer_state base;
};

struct psp2sgx_constbuf {
   const void *user;            /* user constant buffer */
   struct pipe_resource *buffer;
   unsigned offset, size;
};

#define PSP2SGX_DIRTY_FRAMEBUFFER (1 << 0)
#define PSP2SGX_DIRTY_PROGRAM     (1 << 1)
#define PSP2SGX_DIRTY_BLEND       (1 << 2)
#define PSP2SGX_DIRTY_ZSA         (1 << 3)
#define PSP2SGX_DIRTY_RASTERIZER  (1 << 4)
#define PSP2SGX_DIRTY_VIEWPORT    (1 << 5)
#define PSP2SGX_DIRTY_SCISSOR     (1 << 6)
#define PSP2SGX_DIRTY_VERTEX      (1 << 7)
#define PSP2SGX_DIRTY_VS_TEX      (1 << 8)
#define PSP2SGX_DIRTY_CONSTANTS   (1 << 9)
#define PSP2SGX_DIRTY_FS_TEX      (1 << 10)
#define PSP2SGX_DIRTY_TEXTURES    (PSP2SGX_DIRTY_VS_TEX | PSP2SGX_DIRTY_FS_TEX)
#define PSP2SGX_DIRTY_ALL         0xffffffff

#define PSP2SGX_SEQ_INDICES       65536
/* the bytes the VDM's index fetch may read past a list (sgxdefs.h
 * EURASIA_VDM_INDEX_FETCH_BURST_SIZE) */
#define PSP2SGX_INDEX_FETCH_SLACK 64

/* The ISP's visibility counters a context's queries take, a core's words
 * PSP2SGX_VIS_CORE_BYTES apart (ISP_VISREGBASE, psp2sgx_render.c) */
#define PSP2SGX_NUM_CORES       4
#define PSP2SGX_VIS_SLOTS       1024
#define PSP2SGX_VIS_CORE_BYTES  (PSP2SGX_VIS_SLOTS * 4)

struct psp2sgx_query;

struct psp2sgx_raster_state {
   bool valid;
   uint32_t w, h;
   bool cull_front, cull_back, front_ccw;
   uint8_t tri_obj;
   bool depth_test, depth_write;
   uint8_t depth_func;
   bool scissor;
   bool scissor_empty;
   bool stencil;
   bool stencil_two;
   uint32_t cull_tri;
   uint32_t clip0, clip1;
   uint32_t vp_t[3], vp_s[3];
   uint32_t stencil_c[2];
   uint8_t stencil_ref[2];
   uint32_t gen;
};

struct psp2sgx_context {
   struct pipe_context base;
   struct psp2sgx_screen *screen;
   struct blitter_context *blitter;
   struct primconvert_context *primconvert;
   /* to lists only: vertex feedback of strips and fans */
   struct primconvert_context *primconvert_lists;
   struct u_upload_mgr *uploader;
   struct slab_child_pool transfer_pool;

   /* bound state */
   struct pipe_framebuffer_state framebuffer;
   struct pipe_blend_state *blend;
   struct pipe_depth_stencil_alpha_state *zsa;
   struct psp2sgx_rasterizer_state *rasterizer;
   struct pipe_viewport_state viewport;
   /* its pixels x0 y0 x1 y1, rounded as clip_rect takes them: rounded once a viewport, not
    * twice a draw (lroundf: 2.5% of gpubench's CPU samples, 3.9% of vkbench's, DevKit vk20) */
   long viewport_rect[4];
   struct pipe_scissor_state scissor;
   struct pipe_blend_color blend_color;
   struct pipe_stencil_ref stencil_ref;
   struct psp2sgx_program *vs, *fs;
   /* the bound geometry program, which the vertex program's variants run (sgx_nir_gs.c) */
   struct psp2sgx_program *gs;
   /* the bound tessellation programs and the patch size (sgx_nir_tess.c); tess_pass: the
    * pass a draw belongs to (1 the control pass, 2 the evaluation draw); xfb_stores: the
    * draw's last stage stores the feedback outputs itself (storage blocks SGX_TESS_SSBO + 1
    * and up): an evaluation program, or a geometry program (sgx_nir_gs.c) */
   struct psp2sgx_program *tcs, *tes;
   unsigned patch_vertices;
   unsigned tess_pass;
   bool xfb_stores;
   /* the mask updates' programs (psp2sgx_draw.c): a position, no colour */
   void *mask_vs, *mask_fs;
   /* an ETC1 upload's byte swap (psp2sgx_draw.c), made at the first */
   void *etc1_fs;
   /* BC blocks in the texture unit's order: 8-byte, 16-byte, BC2 and BC3 (psp2sgx_etc2.h) */
   void *bc_order_fs[3];
   /* PVRTC1 levels one block high, and one wide (psp2sgx_etc2.h) */
   void *pvrtc_order_fs[2];
   /* the ETC2 and EAC decodes (psp2sgx_etc2.c), each made at its first */
   void *etc2_fs[PSP2SGX_ETC2_KINDS];
   struct psp2sgx_vertex_elements *vtx;
   struct pipe_vertex_buffer vertex_buffers[PIPE_MAX_ATTRIBS];
   unsigned num_vertex_buffers;
   /* per stage, [0] the vertex's, [1] the fragment's, [2] the compute
    * program's (PSP2SGX_STAGE_COMPUTE), which a dispatch swaps into [0]
    * for its draws (psp2sgx_compute.c), [3] the geometry program's, which its draws put
    * after the vertex program's in [0] (psp2sgx_draw.c) */
   struct psp2sgx_sampler_state *samplers[PSP2SGX_STAGES][SGX_MAX_SAMPLERS];
   unsigned num_samplers[PSP2SGX_STAGES];
   /* texelFetch's words (SGX_SA_FETCH): point filters, every level, clamped */
   struct psp2sgx_sampler_state *fetch_sampler;
   struct pipe_sampler_view *views[PSP2SGX_STAGES][SGX_MAX_SAMPLERS];
   unsigned num_views[PSP2SGX_STAGES];
   /* per stage: buffer 0 the default uniforms, the rest uniform blocks
    * (SGX_MAX_UBOS). Keep dirty_sa_{cb0,other} 32B-aligned with constbuf[0][0]. */
   __attribute__((aligned(32))) bool dirty_sa_cb0[2]; /* per-stage (VS=0, FS=1) CB0 dirty flag */
   bool dirty_sa_other[2];                            /* per-stage non-CB0 SA dirty flag */
   struct psp2sgx_constbuf constbuf[PSP2SGX_STAGES][SGX_MAX_UBOS];
   /* per stage as the views: the storage blocks (SGX_SA_SSBO) */
   struct pipe_shader_buffer ssbo[PSP2SGX_STAGES][SGX_MAX_SSBOS];
   /* the image units (sgx_nir.c image_instr), per stage as the views; stage 0's past
    * SGX_MAX_IMAGES a merged program's during its draw. A dispatch reads the compute stage's
    * where they are */
   struct pipe_image_view images[PSP2SGX_STAGES][SGX_MAX_VS_IMAGES];
   /* the bound compute program; a dispatch is in progress (its draws stay out
    * of queries) */
   struct psp2sgx_compute *cs;
   bool dispatching;
   /* a robust context (PIPE_CONTEXT_ROBUST_BUFFER_ACCESS): storage accesses bounded in the
    * programs (sgx_key robust), draws' vertices within the buffers they read (psp2sgx_draw.c
    * robust_draw) */
   bool robust;
   /* glMinSampleShading's samples (set_min_samples) */
   unsigned min_samples;
   /* the state a dispatch's draws use (psp2sgx_compute.c), made at the first */
   void *cs_fs, *cs_rast, *cs_blend, *cs_zsa, *cs_vtx;
   /* the program that writes an indirect draw's index list (psp2sgx_indirect_patch), and
    * the buffers its dispatch reads and writes */
   struct psp2sgx_compute *patch_cs, *patch_sa_cs;
   /* an indirect dispatch's prep program and what it writes: the group counts and a draw's
    * numbers for each of its draws (psp2sgx_compute.c) */
   struct psp2sgx_compute *prep_cs;
   /* the tessellation count pass's program (sgx_nir_tess_count_program) */
   struct psp2sgx_compute *tess_cs;
   struct pipe_resource *dispatch_cmds;
   struct psp2sgx_bo *dispatch_bo[3];
   unsigned dispatched;         /* dispatch draws that went into jobs */
   unsigned sample_mask;
   uint32_t dirty;
   bool zs_has_stencil;
   bool zs_target_ok;
   bool clip_dirty, raster_dirty;
   bool cached_clip_scissor;
   uint16_t cached_clip_r[4];
   uint32_t cached_clip_w, cached_clip_h;
   struct psp2sgx_raster_state cached_raster;
   uint32_t raster_gen;
   const struct pipe_resource *zs_check_tex;
   const struct psp2sgx_program *zs_check_fs;
   bool zs_sampled;
   bool last_link_valid;
   uint32_t last_link_gen;
   struct psp2sgx_variant *last_link_vs, *last_link_fs;
   uint8_t last_link_map[SGX_MAX_VARYINGS];
#define PSP2SGX_VCACHE_SIZE 4
   struct psp2sgx_vs_vcache_entry {
      struct psp2sgx_program *prog;
      struct psp2sgx_vertex_elements *vtx;
      struct psp2sgx_variant *variant;
      uint32_t flat_mask, flat_scalar_mask;
      uint32_t meta; /* depth_clamp (0) | clip_halfz (1) | ubo_cpu_mask (16..31) */
   } vs_vcache[PSP2SGX_VCACHE_SIZE];
   struct psp2sgx_fs_vcache_entry {
      struct psp2sgx_program *prog;
      struct pipe_blend_state *blend;
      struct psp2sgx_variant *variant;
      uint32_t meta; /* clip_dist_mask (0..7) | face_swap (8) | tint_unorm (9) | ubo_cpu_mask (16..31) */
   } fs_vcache[PSP2SGX_VCACHE_SIZE];
   uint8_t vs_vcache_mru, vs_vcache_next;
   uint8_t fs_vcache_mru, fs_vcache_next;

   /* the render the draws go to, built until a flush */
   struct psp2sgx_job *job;
   /* a layered framebuffer (attachments of more than one layer): its layers, the one the
    * job renders (psp2sgx_job_create), the geometry key's layer + 1 while a draw goes
    * over the layers, and whether the layer is held (a clear or draw over the layers) */
   unsigned fb_layers, fb_layer;
   uint8_t gs_layer;
   bool layer_held;
#define PSP2SGX_SLOW_LAYERED   (1u << 0)
#define PSP2SGX_SLOW_TES       (1u << 1)
#define PSP2SGX_SLOW_ROBUST    (1u << 2)
#define PSP2SGX_SLOW_GS        (1u << 3)
#define PSP2SGX_SLOW_XFB       (1u << 4)
#define PSP2SGX_SLOW_FLAT      (1u << 5)
#define PSP2SGX_SLOW_TESS_PASS (1u << 6)
   uint8_t draw_slow_flags;
   /* a clear's rectangle while its quads are drawn (clear's scissor) */
   const struct pipe_scissor_state *clear_rect;
   /* a fence the next job waits for, from fence_server_sync */
   int in_fence_fd;
   /* the last submitted job's fence (or persistent DRM syncobj ring) */
   struct pipe_fence_handle *last_fence;
#define PSP2SGX_SYNCOBJ_RING 64
   uint32_t syncobjs[PSP2SGX_SYNCOBJ_RING];
   unsigned syncobj_next;
   bool has_syncobjs;
   uint32_t last_syncobj;
   bool last_syncobj_valid;
   uint64_t submit_seq;         /* monotonic submit counter (starts at 1) */
   /* optional external variant binary cache (used by sgxv VkPipelineCache) */
   const void *(*variant_cache_get)(void *cookie, const uint8_t key[20],
                                    size_t *size, void **release_handle);
   void (*variant_cache_release)(void *cookie, void *release_handle);
   void (*variant_cache_put)(void *cookie, const uint8_t key[20], const void *data, size_t size);
   void *variant_cache_cookie;
   /* Vulkan (sgxv): explicit pipeline barriers guard 3D->TA hazards instead of
    * per-BO dma_resv checks, which false-positive on VMA-suballocated memory. */
   bool is_vulkan;
   bool next_ta_wait_3d;
   bool next_ta_wait_3d_img;
   bool vk_ubo_cpu_mask_valid[2];
   uint16_t vk_ubo_cpu_mask[2];
   struct drm_psp2sgx_submit_bo *submit_bos;
   unsigned submit_bos_cap;
   /* parameter buffer and tiling memory of the renders (psp2sgx_render.c):
    * rotated across 4 slots so up to 3 in-flight TA/3D jobs never collide */
   struct psp2sgx_scene *scenes[4];
   unsigned scene_idx;
   /* the job arenas' chunks, kept as libgxm keeps its ring buffers: the
    * free ones of each arena, and those of submitted jobs with a fence each
    * (struct psp2sgx_chunk), oldest first (psp2sgx_job.c) */
   struct util_dynarray free_chunks[2];
   struct util_dynarray busy_chunks;
   unsigned busy_first;

   /* occlusion queries (psp2sgx_query.c): the cores' visibility counters,
    * which of them a query owns, the query the draws count into, and
    * u_blitter's pause */
   struct psp2sgx_bo *vis_bo;

   /* 16-bit indices 0 to PSP2SGX_SEQ_INDICES - 1, written once: the index
    * list of the non-indexed draws (psp2sgx_draw.c) */
   struct psp2sgx_bo *seq_bo;

   /* the programs' scratch (SGX_SA_SCRATCH), grown to the largest a draw asked for */
   struct psp2sgx_bo *scratch_bo;
   uint32_t vis_used[PSP2SGX_VIS_SLOTS / 32];
   struct psp2sgx_query *vis_query;
   bool queries_off;

   /* transform feedback (psp2sgx_so.c): the bound targets, the vertices a
    * draw stores an instance and the places the buffers take (SGX_SA_XFB),
    * the primitives queries count */
   struct pipe_stream_output_target *so_targets[PIPE_MAX_SO_BUFFERS];
   unsigned num_so_targets;
   uint32_t xfb_vertices, xfb_limit;
   struct psp2sgx_query *prims_query[2];  /* emitted, generated */
};

static inline struct psp2sgx_context *
psp2sgx_context(struct pipe_context *p)
{
   return (struct psp2sgx_context *)p;
}

struct pipe_context *psp2sgx_context_create(struct pipe_screen *pscreen,
                                            void *priv, unsigned flags);
void psp2sgx_state_init(struct pipe_context *pctx);
void psp2sgx_program_init(struct pipe_context *pctx);
void psp2sgx_draw_init(struct pipe_context *pctx);
void psp2sgx_query_context_init(struct pipe_context *pctx);
void psp2sgx_so_context_init(struct pipe_context *pctx);
/* A draw's primitives into PRIMITIVES_EMITTED (written) or GENERATED */
void psp2sgx_query_prims(struct psp2sgx_context *ctx, uint64_t prims, bool written);
/* A draw's primitives counted on the GPU, the words at `generated` and `written` of bo */
void psp2sgx_query_gpu_prims(struct psp2sgx_context *ctx, struct psp2sgx_bo *bo,
                             unsigned generated, unsigned written);
/* A transform feedback target's bytes filled, a pending GPU count waited for and added */
uint32_t psp2sgx_so_filled(struct psp2sgx_so_target *t);
/* The visibility counter the next draw counts into, or -1 */
int psp2sgx_query_vis_slot(struct psp2sgx_context *ctx);

/* The variant of a program for the current state, compiled on first use */
struct psp2sgx_variant *psp2sgx_get_variant(struct psp2sgx_context *ctx,
                                            struct psp2sgx_program *prog,
                                            const struct sgx_key *key);

/* Submits the current job; *fence gets its fence when fence is non-NULL */
void psp2sgx_compute_init(struct pipe_context *pctx);
void psp2sgx_compute_destroy(struct psp2sgx_context *ctx);
/* the secondary attribute words an indirect geometry draw's patch writes: the first
 * vertex, the index address, each attribute stream's address and the input primitives */
#define PSP2SGX_PATCH_SA_WORDS (SGX_MAX_ATTRIBS + 3)
bool psp2sgx_indirect_patch(struct psp2sgx_context *ctx, const uint32_t *u,
                            struct psp2sgx_bo *src, struct psp2sgx_bo *dst,
                            struct psp2sgx_bo *sa_bo);
/* The tessellation count pass over the memory in bo (sgx_nir_tess_count_program) */
bool psp2sgx_tess_count(struct psp2sgx_context *ctx, const uint32_t u[8], struct psp2sgx_bo *bo);
/* The state a dispatch's draws use in place of the application's: no colour, no depth,
 * nothing rasterized, no vertex attribute */
bool psp2sgx_dispatch_statics(struct psp2sgx_context *ctx);
void psp2sgx_last_fence(struct psp2sgx_context *ctx, int fd);
void psp2sgx_last_syncobj(struct psp2sgx_context *ctx, uint32_t syncobj);
uint32_t psp2sgx_next_syncobj(struct psp2sgx_context *ctx);
void psp2sgx_flush(struct psp2sgx_context *ctx,
                   struct pipe_fence_handle **fence);
/* The layer of a layered framebuffer the next render covers: the current one submitted
 * first when it changes */
void psp2sgx_set_fb_layer(struct psp2sgx_context *ctx, unsigned layer);

static inline void
psp2sgx_inval_vs_vcache(struct psp2sgx_context *ctx)
{
   for (unsigned i = 0; i < PSP2SGX_VCACHE_SIZE; i++)
      ctx->vs_vcache[i].prog = NULL;
   ctx->vs_vcache_mru = 0;
   ctx->vs_vcache_next = 0;
}

static inline void
psp2sgx_inval_fs_vcache(struct psp2sgx_context *ctx)
{
   for (unsigned i = 0; i < PSP2SGX_VCACHE_SIZE; i++)
      ctx->fs_vcache[i].prog = NULL;
   ctx->fs_vcache_mru = 0;
   ctx->fs_vcache_next = 0;
}

static inline void
psp2sgx_evict_vcache_prog(struct psp2sgx_context *ctx,
                          const struct psp2sgx_program *prog)
{
   for (unsigned i = 0; i < PSP2SGX_VCACHE_SIZE; i++) {
      if (ctx->vs_vcache[i].prog == prog)
         ctx->vs_vcache[i].prog = NULL;
      if (ctx->fs_vcache[i].prog == prog)
         ctx->fs_vcache[i].prog = NULL;
   }
}

static inline void
psp2sgx_evict_vcache_state(struct psp2sgx_context *ctx, const void *hwcso)
{
   for (unsigned i = 0; i < PSP2SGX_VCACHE_SIZE; i++) {
      if (ctx->vs_vcache[i].vtx == hwcso)
         ctx->vs_vcache[i].prog = NULL;
      if (ctx->fs_vcache[i].blend == hwcso)
         ctx->fs_vcache[i].prog = NULL;
   }
}

static inline void
psp2sgx_mark_dirty_sa_all(struct psp2sgx_context *ctx)
{
   ctx->dirty_sa_cb0[0] = ctx->dirty_sa_cb0[1] = true;
   ctx->dirty_sa_other[0] = ctx->dirty_sa_other[1] = true;
}

static inline void
psp2sgx_update_draw_slow_flags(struct psp2sgx_context *ctx)
{
   uint8_t f = 0;

   if (ctx->num_so_targets && ctx->vs && ctx->vs->xfb_buffers)
      f |= PSP2SGX_SLOW_XFB;
   if (ctx->tess_pass)
      f |= PSP2SGX_SLOW_TESS_PASS;
   if (!ctx->dispatching) {
      if (ctx->fb_layers > 1 && !ctx->layer_held)
         f |= PSP2SGX_SLOW_LAYERED;
      if (ctx->tes && !ctx->tess_pass)
         f |= PSP2SGX_SLOW_TES;
      if (ctx->robust)
         f |= PSP2SGX_SLOW_ROBUST;
      if (ctx->gs)
         f |= PSP2SGX_SLOW_GS;
      if (ctx->fs && ctx->fs->flat_mask)
         f |= PSP2SGX_SLOW_FLAT;
   }
   ctx->draw_slow_flags = f;
}
/* Submits the current job if it uses the resource (for writing, or at all
 * when write is true) */
void psp2sgx_flush_for_resource(struct psp2sgx_context *ctx,
                                struct pipe_resource *prsc, bool write);

#endif
