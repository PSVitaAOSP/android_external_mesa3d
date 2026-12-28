/*
 * Copyright © 2026 Willi Ye
 * SPDX-License-Identifier: MIT
 *
 * The screen: capabilities, formats, fences and the USSE code heaps.
 *
 * The capabilities are what the compiler and the draws can do today
 * (device/sony/vita docs/gpu-driver.md section 5 lists them); raising one
 * is the place to start when the backend grows a feature.
 */
#include <assert.h>
#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include "drm-uapi/drm.h"
#include "pipe/p_defines.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "renderonly/renderonly.h"
#include "util/detect_os.h"
#include "util/disk_cache.h"
#include "util/hex.h"
#include "util/log.h"
#include "util/mesa-blake3.h"
#include "util/format/u_format.h"
#include "util/hash_table.h"
#include "util/u_debug.h"
#include "util/u_memory.h"
#include "util/u_screen.h"

#include "psp2sgx_bo.h"
#include "psp2sgx_context.h"
#include "psp2sgx_etc2.h"
#include "psp2sgx_fence.h"
#include "psp2sgx_formats.h"
#include "psp2sgx_ptla.h"
#include "psp2sgx_render.h"
#include "psp2sgx_resource.h"
#include "psp2sgx_screen.h"
#include "sgx_compiler.h"

static const struct debug_named_value debug_options[] = {
   { "shaders", PSP2SGX_DEBUG_SHADERS, "Print the shader IR and USSE words" },
   { "jobs", PSP2SGX_DEBUG_JOBS, "Dump the register operations of each job" },
   { "bo", PSP2SGX_DEBUG_BO, "Log every BO created (from the cache or the kernel) and each resource" },
   { "ptla", PSP2SGX_DEBUG_PTLA, "Log every 2D copy: its surfaces, coordinates and command words" },
   { "spill", PSP2SGX_DEBUG_SPILL, "Log each program compiled again spilling quads to scratch: its scratch an instance and the compile time" },
   { "nocache", PSP2SGX_DEBUG_NOCACHE, "Skip the disk shader cache: compile every variant" },
   DEBUG_NAMED_VALUE_END
};

DEBUG_GET_ONCE_FLAGS_OPTION(psp2sgx_debug, "PSP2SGX_DEBUG", debug_options, 0)

static const char *
psp2sgx_get_vendor(struct pipe_screen *pscreen)
{
   return "psp2sgx";
}

static const char *
psp2sgx_get_device_vendor(struct pipe_screen *pscreen)
{
   return "Imagination Technologies";
}

/*
 * GL_RENDERER. Not Imagination's "PowerVR SGX 54x" form: Skia reads that (sscanf "PowerVR SGX
 * 54%d", which "PowerVR SGX543" matches) as Imagination's driver and applies its workarounds:
 * on Android no R8 textures, which Chromium's shared images still use for YUV planes, so every
 * such image was refused; no mipmaps; clears as draws.
 */
static const char *
psp2sgx_get_name(struct pipe_screen *pscreen)
{
   return "SGX543MP4+ (PS Vita)";
}

static int
psp2sgx_get_screen_fd(struct pipe_screen *pscreen)
{
   return psp2sgx_screen(pscreen)->fd;
}

/*
 * The vertex and fragment stages; the other stages stay zeroed, which marks
 * them unsupported.
 */
static void
init_shader_caps(struct pipe_screen *pscreen)
{
   /* compute: its programs are vertex programs (psp2sgx_compute.c) */
   static const mesa_shader_stage stages[] = {
      MESA_SHADER_VERTEX, MESA_SHADER_FRAGMENT, MESA_SHADER_COMPUTE, MESA_SHADER_GEOMETRY,
      MESA_SHADER_TESS_CTRL, MESA_SHADER_TESS_EVAL,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(stages); i++) {
      struct pipe_shader_caps *caps =
         (struct pipe_shader_caps *)&pscreen->shader_caps[stages[i]];
      bool vs = stages[i] == MESA_SHADER_VERTEX;
      bool cs = stages[i] == MESA_SHADER_COMPUTE;
      bool fs = stages[i] == MESA_SHADER_FRAGMENT;
      /* geometry: a vertex variant runs it after the vertex program (sgx_nir_gs.c), its
       * inputs and outputs a vertex program's outputs */
      bool gs = stages[i] == MESA_SHADER_GEOMETRY;
      /* tessellation (sgx_nir_tess.c): the control program's inputs are the vertex program's
       * outputs in registers, its outputs and the evaluation program's inputs a patch record
       * in memory, the evaluation program's outputs a vertex program's */
      bool tcs = stages[i] == MESA_SHADER_TESS_CTRL;
      bool tes = stages[i] == MESA_SHADER_TESS_EVAL;

      caps->max_instructions =
      caps->max_alu_instructions =
      caps->max_tex_instructions =
      caps->max_tex_indirections = 16384;
      /* loops the GLSL compiler cannot unroll and ifs around them stay
       * branches (sgx_nir.c); the rest is flattened */
      caps->max_control_flow_depth = 32;
      caps->cont_supported = true;
      /* a geometry or control program's inputs are the vertex program's outputs in the
       * variant's registers, not varyings: as many as a vertex program's inputs */
      caps->max_inputs = cs ? 0 : vs || gs || tcs || tes ? SGX_MAX_ATTRIBS : SGX_MAX_TC;
      caps->max_outputs = cs ? 0 : vs || gs || tes ? 1 + SGX_MAX_TC :
                          tcs ? SGX_MAX_ATTRIBS : SGX_MAX_RTS;
      /* storage blocks: a compute or fragment program's loads and stores (SGX_SA_SSBO);
       * atomic counters are storage atomics (st/mesa's lowering) */
      caps->max_shader_buffers = cs || fs ? SGX_MAX_SSBOS : 0;
      /* images: a compute or fragment program's loads and stores of their texels (sgx_nir.c) */
      caps->max_shader_images = cs || fs ? SGX_MAX_IMAGES : 0;
      /* 256 vectors (ES 3.0 asks 256 and 224): what the secondary
       * attributes cannot hold is loaded from memory (sgx_vec.cpp) */
      caps->max_const_buffer0_size = 256 * 16;
      caps->max_const_buffers = SGX_MAX_UBOS;
      caps->max_temps = 256;
      caps->max_texture_samplers =
      caps->max_sampler_views = SGX_MAX_SAMPLERS;
      /* Native F16 fragment ALU via USSE2 Vec16 (4xF16 per 2-reg pair).
       * Keep int16 off: integers use 32-bit regs on SGX543 anyway, so int16
       * only adds sign/zero-extension overhead without saving registers. */
      caps->fp16 = fs;
      /* st/mesa hands over NIR; TGSI (the host tests) goes through
       * tgsi_to_nir */
      caps->supported_irs = (1 << PIPE_SHADER_IR_NIR) |
                            (1 << PIPE_SHADER_IR_TGSI);
      caps->tgsi_sqrt_supported = true;
      caps->tgsi_any_inout_decl_range = true;
      /* 32-bit integers on the integer and bitwise units (sgx_vec.cpp
       * IntAlu); uniform arrays are indexed in memory, indirect temporaries
       * become if-else trees (st/mesa) */
      caps->integers = true;
      caps->indirect_temp_addr = false;
      caps->indirect_const_addr = true;
   }
}

static void
init_screen_caps(struct pipe_screen *pscreen)
{
   struct pipe_caps *caps = (struct pipe_caps *)&pscreen->caps;

   u_init_pipe_screen_caps(pscreen, 1);

   caps->npot_textures = true;
   /* OES_standard_derivatives: DSX and DSY, in sync sections per instance */
   caps->fragment_shader_derivatives = true;
   /* textureLod in fragment programs: LOD replace on 2D, cubes and arrays
    * (es3test cubelod, arraylod); half floats filter linearly (es3test
    * f16filter). With them Mesa exposes ES 3.0 itself */
   caps->fragment_shader_texture_lod = true;
   caps->texture_half_float_linear = true;
   caps->generate_mipmap = true;
   /* EXT_texture_mirror_clamp_to_edge: the texture unit's MIRROR_CLAMP */
   caps->texture_mirror_clamp_to_edge = true;
   caps->blend_equation_separate = true;
   caps->fs_coord_origin_upper_left = true;
   /* gl_FrontFacing as load_front_face: a special register's bit (sgx_vec.cpp) */
   caps->fs_face_is_integer_sysval = true;
   caps->fs_coord_pixel_center_half_integer = true;
   caps->vertex_input_alignment = PIPE_VERTEX_INPUT_ALIGNMENT_4BYTE;
   caps->mixed_framebuffer_sizes = true;
   /* a render without a colour buffer stores through an emit clipped to
    * nothing (psp2sgx_render.c pbe_words) */
   caps->framebuffer_no_attachment = true;
   /* sampled multisampled textures that keep their samples
    * (psp2sgx_resource.h samples_kept) */
   caps->texture_multisample = true;
   /* compute as instanced draws of the program's invocations
    * (psp2sgx_compute.c): ES 3.1's minimums and storage blocks of 2^27 bytes */
   caps->compute = true;
   /* images as image_load/store with a unit index (gl_nir_lower_images), which
    * sgx_nir.c image_instr lowers; their derefs are not translated */
   caps->nir_images_as_deref = false;
   caps->shader_buffer_offset_alignment = 4;
   caps->max_shader_buffer_size = 1u << 27;
   /* the numbers read on the GPU (psp2sgx_draw.c indirect_patch): without the cap the
    * state tracker reads them on the CPU */
   caps->draw_indirect = true;
   {
      struct pipe_compute_caps *cc = (struct pipe_compute_caps *)&pscreen->compute_caps;

      cc->address_bits = 32;
      cc->grid_dimension = 3;
      cc->max_grid_size[0] = cc->max_grid_size[1] = cc->max_grid_size[2] = 65535;
      cc->max_block_size[0] = cc->max_block_size[1] = 256;
      cc->max_block_size[2] = 64;
      cc->max_threads_per_block = 256;
      cc->max_local_size = 16384;
      cc->max_compute_units = 4;
      cc->max_mem_alloc_size = cc->max_global_size = 128u << 20;
   }
   caps->mixed_color_depth_bits = true;
   caps->uma = true;
   caps->native_fence_fd = true;
   /* window buffers come and go as dma-bufs (gralloc.vita) */
   caps->dmabuf = DRM_PRIME_CAP_IMPORT | DRM_PRIME_CAP_EXPORT;

   /* GLSL 1.30's features (native integers, already on through the
    * shader caps, depth cube textures, packing, textureQueryLevels):
    * the last of ES 3.0's requirements Mesa checks (OES_depth_texture_
    * cube_map, DevKit cube1 with a probe of compute_version_es2) */
   caps->glsl_feature_level =
   caps->glsl_feature_level_compatibility = 130;
   /* ESSL 3.20's language (EXT_gpu_shader5: run-time indices of sampler, image and block
    * arrays, sgx_nir.c index_ladder; gathers with four offsets) */
   caps->essl_feature_level = 320;
   /* geometry programs (sgx_nir_gs.c): one stream; each output vertex a vertex of the draw,
    * which the VDM counts in 22 bits */
   caps->max_geometry_output_vertices = 256;
   caps->max_geometry_total_output_components = 1024;
   caps->max_vertex_streams = 1;
   /* tessellation: the patch outputs in the patch's record (sgx_nir_tess.c) */
   caps->max_shader_patch_varyings = 30;
   caps->max_render_targets = SGX_MAX_RTS;
   /* buffer textures: their texels loaded by the program from memory (sgx_nir.c
    * lower_buffer_tex, image buffers in image_instr), a view starting on 16 bytes */
   caps->texture_buffer_objects = true;
   caps->texture_buffer_offset_alignment = 16;
   caps->max_texel_buffer_elements = 1 << 24;
   /* a target's colour read by the program (o0 in a translucent pass, or the pixel's words
    * in memory: sgx_vec.cpp TargetColour), in primitive order per pixel as the hardware's
    * blends: KHR_blend_equation_advanced through Mesa's lowering, EXT_shader_framebuffer_fetch */
   caps->fbfetch = SGX_MAX_RTS;
   caps->fbfetch_coherent = true;
   /* every target's blend and colour mask of its own (targets past the first, and float
    * ones, blended by the program: sgx_vec.cpp StoreDirect, WordColour) */
   caps->indep_blend_enable = true;
   caps->indep_blend_func = true;
   /* each target past the PBE's is stored by the program in its own format */
   caps->mixed_colorbuffer_formats = true;
   /* primitive restart: a draw split where the restart index is
    * (psp2sgx_draw.c); 8-bit index buffers are taken too, as u_vbuf's
    * rewrite of them (primconvert) kept the restart index as a vertex */
   caps->primitive_restart = true;
   caps->primitive_restart_fixed_index = true;
   /* instances through the index list's WRAPCOUNT and the vertex PDS's IR1,
    * any divisor ((IR1 x magic) >> shift, psp2sgx_render.c) */
   caps->vs_instanceid = true;
   caps->vertex_element_instance_divisor = true;
   caps->max_viewports = 1;
   /* 2048 x 2048, the GXM limit */
   caps->max_texture_2d_size = 2048;
   caps->max_texture_cube_levels = 12;
   /* cube arrays: 2D arrays of their faces (sgx_nir.c lower_cube_layers) */
   caps->cube_map_array = true;
   /* OES_copy_image: ETC and EAC levels map as their blocks (psp2sgx_resource.c
    * map_blocks), so util's copy through maps moves a block to or from a texel of its
    * size, a written level decoded again; st copies ASTC, which it decodes, itself */
   caps->copy_between_compressed_and_plain_formats = true;
   /* KHR_robustness: a robust context's storage accesses and draws stay in their buffers
    * (sgx_key robust, psp2sgx_draw.c robust_draw); uniform blocks and images are bounded in
    * every context */
   caps->robust_buffer_access_behavior = true;
   /* a pixel program's image access with no format takes its view's (sgx_key
    * fs.image_fmt): st's PBO downloads, ES 3.2's ARB_shader_image_load_store term */
   caps->image_store_formatted = true;
   /* reset notification (EGL_EXT_create_context_robustness): psp2sgx_context.c */
   caps->device_reset_status_query = true;
   /* sample shading: the pixel program in the per-sample phase (sgx_vec.cpp SampleRate),
    * which with EXT_gpu_shader5 gives OES_sample_shading and OES_sample_variables */
   caps->sample_shading = true;
   /* EXT_multisampled_render_to_texture: on-tile 4x MSAA resolved by EOT SCALE_AA */
   caps->surface_sample_count = true;
   /* 3D textures as slices the program reads two at a time (sgx_nir.c
    * lower_tex3d), each slice a 2D image: the 2D limit (ES 3.1's image
    * atomics take 3D images 320 wide) */
   caps->max_texture_3d_levels = 12;
   caps->max_varyings = SGX_MAX_TC;
   /* Keep vec2/vec3 varyings in their own TC slots when <= max_varyings so
    * multi-PDS DOUTT can prefetch every vec2 texcoord in hardware F16. */
   caps->prefer_pot_aligned_varyings = true;
   /* the ISP's visibility counters (psp2sgx_query.c) */
   caps->occlusion_query = true;
   /* transform feedback: the vertex program stores the outputs
    * (sgx_vec.cpp XfbStore), ES 3.0's minimums */
   caps->max_stream_output_buffers = 4;
   caps->max_stream_output_separate_components = 4;
   caps->max_stream_output_interleaved_components = 64;
   caps->stream_output_pause_resume = true;
   /* layers in pages of their own, read with the layer's address computed
    * (sgx_vec.cpp ArrayState): ES 3.0's 256 */
   caps->max_texture_array_layers = 256;
   caps->constant_buffer_offset_alignment = 16;
   /* a uniform block's byte offsets are packed to S16 (sgx_vec.cpp) */
   caps->max_constant_buffer_size = 16384;
   caps->min_map_buffer_alignment = 64;
   caps->max_vertex_attrib_stride = 2048;
   caps->endianness = PIPE_ENDIAN_LITTLE;
   caps->vendor_id =
   caps->device_id = 0xffffffff;
   caps->video_memory = 128;    /* MiB: the Vita has 512 MiB of main RAM, shared */
   caps->viewport_subpixel_bits = 4;    /* the ISP's 1/16 pixel grid */
   /* textureGather as four point reads (sgx_nir.c lower_gather_instr), any offset */
   caps->max_texture_gather_components = 4;

   /*
    * Defaults of u_init_pipe_screen_caps that are not the driver's: Mesa
    * 17.0 reported these as 0, and the driver still implements none of them.
    * (flatshade, alpha_test, two_sided_color and clip_planes keep their
    * defaults: in 17.0 the state tracker left them to the driver too, which
    * ignores them.)
    */
   /* variants are compiled into the program CSO per context state */
   caps->shareable_shaders = false;
   /* constant arrays would need indirect uniform loads */
   caps->prefer_imm_arrays_as_constbuf = false;
   /* texture uploads and downloads map the BO; there is no GPU blit */
   caps->texture_transfer_modes = 0;
   caps->user_vertex_buffers = false;
   caps->texture_shadow_map = false;
   /* CDRAM and shmem BOs are write-combined (CPU->GPU coherent on submit) */
   caps->buffer_map_persistent_coherent = true;
   caps->dithering = false;
   caps->max_dual_source_render_targets = 0;
   caps->min_texel_offset = caps->max_texel_offset = 0;
   caps->min_texture_gather_offset = -8;
   caps->max_texture_gather_offset = 7;

   caps->min_line_width =
   caps->min_line_width_aa =
   caps->min_point_size =
   caps->min_point_size_aa = 1.0f;
   caps->max_line_width =
   caps->max_line_width_aa =
   caps->max_point_size_aa = 1.0f;
   /* a point's size reaches the TA per vertex in sixteenths of a pixel, 16 bits
    * (docs/sgx/parameter-format.md); 511 as PowerVR's SGX drivers report */
   caps->max_point_size = 511.0f;
   caps->max_texture_anisotropy = 0.0f;
   caps->max_texture_lod_bias = 0.0f;
}

bool
psp2sgx_format_supported_texture(enum pipe_format format)
{
   return psp2sgx_texture_format(format) != NULL;
}

bool
psp2sgx_format_supported_rt(enum pipe_format format)
{
   return psp2sgx_rt_format(format) != NULL;
}

/* A vertex format of 8- or 16-bit channels the program takes apart from its words
 * (sgx_nir_unpack_attribs): integers, normalized or scaled ones and 16-bit floats, in RGBA
 * order or BGRA (no sRGB ones). GL's normalized, scaled and half-float ones go through
 * u_vbuf yet (psp2sgx_format_supported_vertex); Vulkan's are read so */
bool
psp2sgx_vertex_unpacked(enum pipe_format format)
{
   const struct util_format_description *desc = util_format_description(format);
   const struct util_format_channel_description *c0 = &desc->channel[0];
   bool bgra;

   if (desc->layout != UTIL_FORMAT_LAYOUT_PLAIN || desc->nr_channels > 4 ||
       desc->colorspace != UTIL_FORMAT_COLORSPACE_RGB || (c0->size != 8 && c0->size != 16) ||
       (c0->type == UTIL_FORMAT_TYPE_FLOAT ? c0->size != 16 :
        c0->type != UTIL_FORMAT_TYPE_SIGNED && c0->type != UTIL_FORMAT_TYPE_UNSIGNED))
      return false;
   bgra = desc->nr_channels >= 3 && desc->swizzle[0] == PIPE_SWIZZLE_Z;
   for (unsigned i = 0; i < desc->nr_channels; i++) {
      const struct util_format_channel_description *c = &desc->channel[i];

      if (c->size != c0->size || c->type != c0->type || c->normalized != c0->normalized ||
          c->pure_integer != c0->pure_integer ||
          desc->swizzle[i] != (bgra && i != 1 && i != 3 ? 2 - i : i))
         return false;
   }
   return true;
}

bool
psp2sgx_format_supported_vertex(enum pipe_format format)
{
   /* the compiler reads attributes as 32-bit floats or integers, a 2_10_10_10
    * word as it is (sgx_nir_unpack_attribs, no u_vbuf fallback has them) and
    * 8- and 16-bit channels as their words, taken apart by the program (VPCK /
    * sgx_nir_unpack_attribs); vertex_input_alignment = 4BYTE keeps Lda32 aligned */
   if (psp2sgx_vertex_unpacked(format))
      return true;
   if (util_format_is_pure_integer(format)) {
      const unsigned bits = util_format_description(format)->channel[0].size;

      return bits == 8 || bits == 16 || bits == 32;
   }
   switch (format) {
   case PIPE_FORMAT_R32_FLOAT:
   case PIPE_FORMAT_R32G32_FLOAT:
   case PIPE_FORMAT_R32G32B32_FLOAT:
   case PIPE_FORMAT_R32G32B32A32_FLOAT:
   case PIPE_FORMAT_R10G10B10A2_UNORM:
   case PIPE_FORMAT_R10G10B10A2_SNORM:
   case PIPE_FORMAT_R10G10B10A2_USCALED:
   case PIPE_FORMAT_R10G10B10A2_SSCALED:
      return true;
   default:
      return false;
   }
}

/* The screen's is_format_supported; it reads nothing of the screen. sgxv asks it with none and
 * takes the formats only Vulkan gets too (psp2sgx_texture_format's `vulkan`) */
bool
psp2sgx_is_format_supported(struct pipe_screen *pscreen,
                            enum pipe_format format,
                            enum pipe_texture_target target,
                            unsigned sample_count,
                            unsigned storage_sample_count,
                            unsigned usage)
{
   /* Multisampling: 2x and 4x, libgxm's MULTISAMPLE_2X and _4X
    * (psp2sgx_render.c). A multisampled colour renderbuffer holds the pixels
    * the PBE averaged from the samples at the end of each render (libgxm's
    * MSAA_DOWNSCALE), a multisampled colour texture every sample (plain
    * emits, psp2sgx_resource.h samples_kept), so only the targets the PBE
    * stores from o0's U8888 take samples, not a packed word or a target the
    * program stores; a depth-stencil buffer holds every sample (ZLS). ES
    * 3.1's sampled ones are read a sample at a time (sgx_nir.c lower_ms). */
   /* a buffer's texels, which programs load from memory: the plain formats of table 8.18
    * sampled, the image formats as images (sgx_nir.c) */
   if (target == PIPE_BUFFER && (usage & (PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_SHADER_IMAGE))) {
      if ((usage & PIPE_BIND_SAMPLER_VIEW) && !sgx_buffer_format_ok(format))
         return false;
      if ((usage & PIPE_BIND_SHADER_IMAGE) && !sgx_image_format_ok(format))
         return false;
      usage &= ~(PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_SHADER_IMAGE);
      if (!usage)
         return true;
   }
   /* 4 samples only: a program run per sample learns its sample from INSTNRINSLOT at 4x,
    * while at 2x it reads the same in both (DevKit ga34); a 2x request gets 4x */
   /* a framebuffer without attachments: any sample count a render takes */
   if (format == PIPE_FORMAT_NONE && usage == PIPE_BIND_RENDER_TARGET)
      return sample_count <= 1 || sample_count == 4;
   if (sample_count > 1 || storage_sample_count > 1) {
      const struct psp2sgx_rt_format *rt = psp2sgx_rt_format(format);

      /* a 2D array's layers each keep their samples, as a 2D texture's level 0 */
      if (sample_count != 4 ||
          (storage_sample_count && storage_sample_count != sample_count) ||
          (target != PIPE_TEXTURE_2D && target != PIPE_TEXTURE_RECT &&
           target != PIPE_TEXTURE_2D_ARRAY) ||
          (usage & ~(PIPE_BIND_RENDER_TARGET | PIPE_BIND_DEPTH_STENCIL | PIPE_BIND_SAMPLER_VIEW)))
         return false;
      if ((usage & PIPE_BIND_RENDER_TARGET) && (!rt || !rt->pbe || rt->word))
         return false;
      /* a sampled one is a colour texture the PBE stores, or depth */
      if ((usage & PIPE_BIND_SAMPLER_VIEW) && !util_format_is_depth_or_stencil(format) &&
          (!rt || !rt->pbe || rt->word))
         return false;
   }
   /* a cube array is a 2D array of its cubes' faces (sgx_nir.c lower_cube_layers) */
   if (target == PIPE_TEXTURE_1D_ARRAY)
      return false;
   /* an array or 3D texture is sampled, a layer or slice rendered as a 2D
    * target; never a depth buffer (the ISP's are 2D) */
   if (target != PIPE_TEXTURE_2D && target != PIPE_TEXTURE_RECT &&
       (usage & PIPE_BIND_DEPTH_STENCIL))
      return false;

   if ((usage & PIPE_BIND_VERTEX_BUFFER) &&
       !psp2sgx_format_supported_vertex(format))
      return false;
   /* index buffers: the VDM reads 16 and 32 bits, draws copy 8-bit ones
    * (and split a draw at its restart indices) themselves */
   if ((usage & PIPE_BIND_INDEX_BUFFER) && format != PIPE_FORMAT_R8_UINT &&
       format != PIPE_FORMAT_R16_UINT && format != PIPE_FORMAT_R32_UINT)
      return false;
   if ((usage & PIPE_BIND_SAMPLER_VIEW) &&
       (!psp2sgx_format_supported_texture(format) ||
        (pscreen && psp2sgx_texture_format(format)->vulkan)))
      return false;
   /* ETC1: 2D textures and cubes, read by the texture unit itself where
    * the sides are powers of two, else decoded as ETC2 RGB8
    * (psp2sgx_resource.c blocks_native) */
   if (format == PIPE_FORMAT_ETC1_RGB8)
      return !(usage & ~PIPE_BIND_SAMPLER_VIEW) &&
             (target == PIPE_TEXTURE_2D || target == PIPE_TEXTURE_CUBE);
   /* PVRTC1: 2D textures and cubes of power-of-two sides, read by the texture
    * unit, which no decoder stands in for (Mesa refuses other sizes and
    * targets, IMG_texture_compression_pvrtc) */
   if (psp2sgx_pvrtc(format))
      return !(usage & ~PIPE_BIND_SAMPLER_VIEW) &&
             (target == PIPE_TEXTURE_2D || target == PIPE_TEXTURE_CUBE);
   /* ETC2, EAC and BC1-BC5: stored as their decoded format and decoded on
    * the GPU when a level is written (psp2sgx_etc2.h), in the layouts that
    * format has.  ETC's ten all or none: st takes ETC2_RGB8's answer for
    * every one */
   if (psp2sgx_etc2_kind(format) >= 0)
      return !(usage & ~PIPE_BIND_SAMPLER_VIEW) &&
             (target == PIPE_TEXTURE_2D || target == PIPE_TEXTURE_2D_ARRAY ||
              target == PIPE_TEXTURE_CUBE || target == PIPE_TEXTURE_CUBE_ARRAY);
   /* a cube of 1-, 2- or 4-byte texels is twiddled by the 2D unit (not those a read takes
    * raw: R32I, R32UI, RGB10_A2UI), a cube of 8- or 16-byte texels is six layers whose face
    * the program picks (sgx_nir.c lower_cube_layers), 16-byte ones a layer's two planes */
   if ((usage & (PIPE_BIND_RENDER_TARGET | PIPE_BIND_DISPLAY_TARGET |
                 PIPE_BIND_SCANOUT | PIPE_BIND_SHARED)) &&
       !psp2sgx_format_supported_rt(format))
      return false;
   /* blending: every target but the integer ones, the U8888 forms by the PBE's SOP2, the
    * others by the program with the target's colour read back (sgx_vec.cpp StoreDirect,
    * WordColour): EXT_float_blend too */
   if ((usage & PIPE_BIND_BLENDABLE) &&
       (!psp2sgx_rt_format(format) || util_format_is_pure_integer(format)))
      return false;
   /* the ISP's load and store formats: I24ZI8S, I16ZI16Z and F32Z, the
    * last with its stencil in a plane of its own through the separate
    * stencil's bases (libgxm's DF32_S8; F32ZI8S hangs, docs/sgx/isp.md) */
   /* images: ES 3.1's formats, single-sampled, the texture targets it binds */
   if ((usage & PIPE_BIND_SHADER_IMAGE) &&
       (!sgx_image_format_ok(format) || sample_count > 1 ||
        (target != PIPE_TEXTURE_2D && target != PIPE_TEXTURE_2D_ARRAY &&
         target != PIPE_TEXTURE_3D && target != PIPE_TEXTURE_CUBE &&
         target != PIPE_TEXTURE_CUBE_ARRAY && target != PIPE_TEXTURE_RECT)))
      return false;
   if (usage & PIPE_BIND_DEPTH_STENCIL) {
      /* I16ZI16Z truncates on-chip float32 depth down on ZLS store (docs/sgx/isp.md),
       * breaking GL_EQUAL/GL_LEQUAL across partial renders and glFlush(). Keep it for
       * Vulkan (pscreen == NULL, where VK_FORMAT_D16_UNORM is mandatory) and let
       * Gallium/EGL/GL select a 24/32-bit depth format instead. */
      if (format == PIPE_FORMAT_Z16_UNORM)
         return pscreen == NULL;
      if (format != PIPE_FORMAT_Z24_UNORM_S8_UINT &&
          format != PIPE_FORMAT_Z24X8_UNORM &&
          format != PIPE_FORMAT_Z32_FLOAT &&
          format != PIPE_FORMAT_Z32_FLOAT_S8X24_UINT)
         return false;
   }
   return true;
}

/*
 * A program of several phases (a kill ends the first): each phase's PHAS
 * names where the next one starts, as an instruction index from the stage's
 * code base, and the temporaries it runs with; the compiler leaves both 0,
 * but for a phase that runs per sample (RATE, bits 44:43), whose
 * temporaries it gives (sgx_vec.cpp SampleBlend).
 * Without them the hardware started the second phase at the code base's
 * first instruction (every fragment of a program that kills lost, DevKit
 * flow2 to flow8). As another driver for this GPU places its programs.
 */
static void
place_phases(uint64_t *words, unsigned count, uint32_t index, unsigned temps)
{
   unsigned starts[8], n = 0;

   for (unsigned i = 0; i < count; i++) {
      /* 11111 010 s 100: OTHER2 PHAS, with its immediate (bit 50) */
      if (((words[i] >> 52) & 0xff7) == 0xfa4 && ((words[i] >> 50) & 1)) {
         assert(n < ARRAY_SIZE(starts));
         starts[n++] = i;
      }
   }
   for (unsigned k = 0; k + 1 < n; k++) {
      uint64_t *phas = &words[starts[k]];

      assert(index + starts[k + 1] < (1u << 20));
      const uint64_t count = (*phas >> 43) & 3 ? *phas & 0xffull << 32
                                               : (uint64_t)DIV_ROUND_UP(temps, 4) << 32;

      *phas = (*phas & ~(0xffull << 32 | 0xfffffull)) | count | (index + starts[k + 1]);
   }
}

/*
 * A program's code in its stage's window, 16-byte aligned (the padding is
 * zero), in 64 KiB chunks; `chunk` gets the chunk's BO, which the jobs that
 * run the program reference (psp2sgx_job_draw), so a chunk freed while they
 * run stays until they are done. A chunk no program uses any more is freed
 * (psp2sgx_free_code): the window is 8 MiB a stage, which a process that
 * keeps compiling (dEQP: 1700 cases into ga4's run) otherwise fills.
 */
uint32_t
psp2sgx_upload_code_aligned(struct psp2sgx_screen *screen, unsigned stage,
                            const void *code, uint32_t size, unsigned temps,
                            uint32_t align, struct psp2sgx_bo **chunk)
{
   struct psp2sgx_suballoc *sa = &screen->code[stage];
   const uint32_t base = stage ? screen->code_fragment_base : screen->code_vertex_base;
   uint32_t code_size = size;
   uint32_t va = 0;
   struct psp2sgx_code_chunk *ch;
   void *map;

   if (align < 16)
      align = 16;
   size = (size + 15) & ~15u;
   simple_mtx_lock(&screen->code_lock);
   uint32_t off = sa->cur >= 0 ? (sa->offset + align - 1) & ~(align - 1) : 0;
   if (sa->cur < 0 || off + size > sa->chunks[sa->cur].bo->size) {
      const uint32_t bytes = MAX2(sa->chunk_size, size);
      struct psp2sgx_bo *bo;
      int slot = -1;

      /* the chunk being filled is done: freed now if nothing in it lives */
      if (sa->cur >= 0 && !sa->chunks[sa->cur].live)
         psp2sgx_bo_unreference(&sa->chunks[sa->cur].bo);
      sa->cur = -1;
      for (unsigned i = 0; i < sa->num_chunks; i++)
         if (!sa->chunks[i].bo) {
            slot = (int)i;
            break;
         }
      if (slot < 0) {
         struct psp2sgx_code_chunk *chunks =
            REALLOC(sa->chunks, sa->num_chunks * sizeof(*chunks),
                    (sa->num_chunks + 1) * sizeof(*chunks));

         if (!chunks)
            goto out;
         sa->chunks = chunks;
         slot = (int)sa->num_chunks++;
         sa->chunks[slot].bo = NULL;
      }
      bo = psp2sgx_bo_create(screen, bytes, sa->heap, stage ? "fragment code" : "vertex code");
      if (!bo)
         goto out;
      sa->chunks[slot].bo = bo;
      sa->chunks[slot].live = 0;
      sa->cur = slot;
      sa->offset = 0;
      off = 0;
   }
   ch = &sa->chunks[sa->cur];
   map = psp2sgx_bo_map(ch->bo);
   if (!map)
      goto out;
   va = ch->bo->gpu_va + off;
   memcpy((char *)map + off, code, code_size);
   place_phases((uint64_t *)((char *)map + off), code_size / 8, (va - base) >> 3, temps);
   memset((char *)map + off + code_size, 0, size - code_size);
   sa->offset = off + size;
   ch->live += size;
   if (chunk)
      *chunk = ch->bo;
out:
   simple_mtx_unlock(&screen->code_lock);
   return va;
}

uint32_t
psp2sgx_upload_code(struct psp2sgx_screen *screen, unsigned stage,
                    const void *code, uint32_t size, unsigned temps,
                    struct psp2sgx_bo **chunk)
{
   return psp2sgx_upload_code_aligned(screen, stage, code, size, temps, 16, chunk);
}

/* A program's code no longer used: its chunk goes once nothing in it lives and
 * it is not the one being filled (the jobs that ran it hold its BO) */
void
psp2sgx_free_code(struct psp2sgx_screen *screen, unsigned stage, uint32_t va, uint32_t size)
{
   struct psp2sgx_suballoc *sa = &screen->code[stage];

   size = (size + 15) & ~15u;
   simple_mtx_lock(&screen->code_lock);
   for (unsigned i = 0; i < sa->num_chunks; i++) {
      struct psp2sgx_code_chunk *ch = &sa->chunks[i];

      if (!ch->bo || va < ch->bo->gpu_va || va >= ch->bo->gpu_va + ch->bo->size)
         continue;
      assert(ch->live >= size);
      ch->live -= size;
      if (!ch->live && (int)i != sa->cur)
         psp2sgx_bo_unreference(&ch->bo);
      break;
   }
   simple_mtx_unlock(&screen->code_lock);
}

/*
 * Where the debug flags' output goes: stderr, which an Android app's stderr
 * drops, so there <dir>/<pid>-debug.txt in the shader dump directory
 * (psp2sgx_program.c), line buffered
 */
static FILE *
debug_output(unsigned debug)
{
#if DETECT_OS_ANDROID
   char name[128];
   FILE *f;

   if (!debug)
      return stderr;
   snprintf(name, sizeof(name), "/data/local/tmp/mesa-shaders/%d-debug.txt", (int)getpid());
   f = fopen(name, "a");
   if (!f) {
      mesa_loge("psp2sgx: the debug output needs /data/local/tmp/mesa-shaders writable "
                "(adb shell mkdir -m 777 /data/local/tmp/mesa-shaders)");
      return stderr;
   }
   setvbuf(f, NULL, _IOLBF, 0);
   return f;
#else
   (void)debug;
   return stderr;
#endif
}

static struct disk_cache *
psp2sgx_get_disk_shader_cache(struct pipe_screen *pscreen)
{
   return psp2sgx_screen(pscreen)->disk_cache;
}

static void
psp2sgx_set_max_shader_compiler_threads(struct pipe_screen *pscreen,
                                        unsigned max_threads)
{
   struct psp2sgx_screen *screen = psp2sgx_screen(pscreen);

   if (max_threads == 0)
      max_threads = 1;
   else if (max_threads > 3)
      max_threads = 3;
   util_queue_adjust_num_threads(&screen->compiler_queue, max_threads, false);
}

static bool
psp2sgx_is_parallel_shader_compilation_finished(struct pipe_screen *pscreen,
                                                void *shader,
                                                mesa_shader_stage shader_type)
{
   (void)pscreen;
   (void)shader;
   (void)shader_type;
   return true;
}

static void
psp2sgx_driver_thread_add_job(struct pipe_screen *pscreen,
                              void *job,
                              struct util_queue_fence *fence,
                              pipe_driver_thread_func execute,
                              pipe_driver_thread_func cleanup,
                              const size_t job_size)
{
   struct psp2sgx_screen *screen = psp2sgx_screen(pscreen);

   util_queue_add_job(&screen->compiler_queue, job, fence, execute, cleanup, job_size);
}

static void
psp2sgx_screen_destroy(struct pipe_screen *pscreen)
{
   struct psp2sgx_screen *screen = psp2sgx_screen(pscreen);

   util_queue_destroy(&screen->compiler_queue);

   if (screen->debug_out && screen->debug_out != stderr)
      fclose(screen->debug_out);

   disk_cache_destroy(screen->disk_cache);

   for (unsigned s = 0; s < 2; s++) {
      for (unsigned i = 0; i < screen->code[s].num_chunks; i++)
         if (screen->code[s].chunks[i].bo)
            psp2sgx_bo_unreference(&screen->code[s].chunks[i].bo);
      FREE(screen->code[s].chunks);
   }
   psp2sgx_render_screen_fini(screen);
   psp2sgx_bo_cache_free_all(screen);
   slab_destroy_parent(&screen->transfer_pool);
   _mesa_hash_table_u64_destroy(screen->bo_handles);
   simple_mtx_destroy(&screen->handles_lock);
   simple_mtx_destroy(&screen->bo_lock);
   simple_mtx_destroy(&screen->code_lock);
   if (screen->signalled_fd >= 0)
      close(screen->signalled_fd);
   if (screen->ro)
      screen->ro->destroy(screen->ro);
   close(screen->fd);
   FREE(screen);
}

static bool
get_param(struct psp2sgx_screen *screen, uint32_t param, uint32_t *value)
{
   struct drm_psp2sgx_get_param p;

   memset(&p, 0, sizeof(p));
   p.param = param;
   if (psp2sgx_ioctl(screen, DRM_IOCTL_PSP2SGX_GET_PARAM, &p)) {
      mesa_loge("psp2sgx: GET_PARAM %u failed: %s", param,
                strerror(errno));
      return false;
   }
   *value = (uint32_t)p.value;
   return true;
}

struct pipe_screen *
psp2sgx_screen_create(int fd)
{
   return psp2sgx_screen_create_renderonly(fd, NULL);
}

struct pipe_screen *
psp2sgx_screen_create_renderonly(int fd, struct renderonly *ro)
{
   struct psp2sgx_screen *screen = CALLOC_STRUCT(psp2sgx_screen);
   struct pipe_screen *pscreen;
   uint32_t version = 0;

   if (!screen)
      return NULL;
   screen->fd = fd;
   screen->ro = ro;
   screen->debug = debug_get_option_psp2sgx_debug();
   screen->debug_out = debug_output(screen->debug);

   if (!get_param(screen, DRM_PSP2SGX_PARAM_UAPI_VERSION, &version) ||
       version != PSP2SGX_UAPI_VERSION) {
      mesa_loge("psp2sgx: kernel interface version %u, need %u",
                version, PSP2SGX_UAPI_VERSION);
      goto fail;
   }
   if (!get_param(screen, DRM_PSP2SGX_PARAM_CORE_ID, &screen->core_id) ||
       !get_param(screen, DRM_PSP2SGX_PARAM_CORE_REVISION,
                  &screen->core_revision) ||
       !get_param(screen, DRM_PSP2SGX_PARAM_NUM_CORES, &screen->num_cores) ||
       !get_param(screen, DRM_PSP2SGX_PARAM_GENERAL_HEAP_BASE,
                  &screen->general_base) ||
       !get_param(screen, DRM_PSP2SGX_PARAM_GENERAL_HEAP_SIZE,
                  &screen->general_size) ||
       !get_param(screen, DRM_PSP2SGX_PARAM_CODE_VERTEX_BASE,
                  &screen->code_vertex_base) ||
       !get_param(screen, DRM_PSP2SGX_PARAM_CODE_FRAGMENT_BASE,
                  &screen->code_fragment_base) ||
       !get_param(screen, DRM_PSP2SGX_PARAM_CODE_WINDOW_SIZE,
                  &screen->code_window_size) ||
       !get_param(screen, DRM_PSP2SGX_PARAM_PDS_HEAP_BASE, &screen->pds_base) ||
       !get_param(screen, DRM_PSP2SGX_PARAM_PDS_HEAP_SIZE, &screen->pds_size) ||
       !get_param(screen, DRM_PSP2SGX_PARAM_SCENE_REQ_BASE,
                  &screen->scene_req_base) ||
       !get_param(screen, DRM_PSP2SGX_PARAM_SCENE_HEAP_BASE,
                  &screen->scene_heap_base) ||
       !get_param(screen, DRM_PSP2SGX_PARAM_SCENE_HEAP_SIZE,
                  &screen->scene_heap_size) ||
       !get_param(screen, DRM_PSP2SGX_PARAM_MAX_REG_OPS, &screen->max_reg_ops))
      goto fail;
   /* older kernels know no CDRAM: the parameter fails there */
   if (!get_param(screen, DRM_PSP2SGX_PARAM_CDRAM_SIZE, &screen->cdram_size))
      screen->cdram_size = 0;

   simple_mtx_init(&screen->bo_lock, mtx_plain);
   simple_mtx_init(&screen->code_lock, mtx_plain);
   simple_mtx_init(&screen->handles_lock, mtx_plain);
   list_inithead(&screen->bo_cache);
   for (unsigned h = 0; h < 2; h++)
      for (unsigned b = 0; b < PSP2SGX_BO_CACHE_BUCKETS; b++)
         list_inithead(&screen->bo_buckets[h][b]);
   screen->bo_handles = _mesa_hash_table_u64_create(NULL);
   if (!screen->bo_handles)
      goto fail;
   screen->code[0].heap = PSP2SGX_BO_HEAP_CODE_VERTEX;
   screen->code[1].heap = PSP2SGX_BO_HEAP_CODE_FRAGMENT;
   screen->code[0].chunk_size = screen->code[1].chunk_size = 64 * 1024;
   screen->code[0].cur = screen->code[1].cur = -1;
   slab_create_parent(&screen->transfer_pool, sizeof(struct psp2sgx_transfer),
                      16);

   /* the disk shader cache: on Android there is no writable cache directory,
    * so it works through the EGL_ANDROID_blob_cache callbacks the framework
    * installs (each app's code_cache). Prefer the linked binary's ELF build-id
    * so any compiler, NIR/GLSL, or driver rebuild auto-invalidates the cache
    * (falling back to BoardConfig.mk's PSP2SGX_BUILD_ID). */
#ifndef PSP2SGX_BUILD_ID
#define PSP2SGX_BUILD_ID unknown
#endif
#define PSGX_STR2(x) #x
#define PSGX_STR(x) PSGX_STR2(x)
   const char *driver_id = PSGX_STR(PSP2SGX_BUILD_ID);
   char cache_id[BLAKE3_HEX_LEN];
   blake3_hasher bctx;
   _mesa_blake3_init(&bctx);
   if (disk_cache_get_function_identifier(psp2sgx_screen_create, &bctx)) {
      unsigned char blake3[BLAKE3_KEY_LEN];
      _mesa_blake3_final(&bctx, blake3);
      mesa_bytes_to_hex(cache_id, blake3, BLAKE3_KEY_LEN);
      driver_id = cache_id;
   }
   screen->disk_cache = disk_cache_create("psp2sgx", driver_id, 0);
   util_queue_init(&screen->compiler_queue, "sgx_sh", 32, 2,
                   UTIL_QUEUE_INIT_RESIZE_IF_FULL, NULL);

   pscreen = &screen->base;
   pscreen->destroy = psp2sgx_screen_destroy;
   pscreen->get_name = psp2sgx_get_name;
   pscreen->get_vendor = psp2sgx_get_vendor;
   pscreen->get_device_vendor = psp2sgx_get_device_vendor;
   pscreen->get_screen_fd = psp2sgx_get_screen_fd;
   pscreen->get_disk_shader_cache = psp2sgx_get_disk_shader_cache;
   pscreen->set_max_shader_compiler_threads = psp2sgx_set_max_shader_compiler_threads;
   pscreen->is_parallel_shader_compilation_finished =
      psp2sgx_is_parallel_shader_compilation_finished;
   pscreen->driver_thread_add_job = psp2sgx_driver_thread_add_job;
   pscreen->is_format_supported = psp2sgx_is_format_supported;
   pscreen->context_create = psp2sgx_context_create;
   pscreen->nir_options[MESA_SHADER_VERTEX] = sgx_nir_options();
   pscreen->nir_options[MESA_SHADER_FRAGMENT] = sgx_nir_options();
   /* compute programs become vertex programs (psp2sgx_compute.c) */
   pscreen->nir_options[MESA_SHADER_COMPUTE] = sgx_nir_options();
   pscreen->nir_options[MESA_SHADER_GEOMETRY] = sgx_nir_options();
   pscreen->nir_options[MESA_SHADER_TESS_CTRL] = sgx_nir_options();
   pscreen->nir_options[MESA_SHADER_TESS_EVAL] = sgx_nir_options();
   init_shader_caps(pscreen);
   init_screen_caps(pscreen);
   psp2sgx_resource_screen_init(pscreen);
   psp2sgx_fence_screen_init(pscreen);
   if (!psp2sgx_render_screen_init(screen)) {
      mesa_loge("psp2sgx: could not upload the render programs");
      psp2sgx_screen_destroy(pscreen);
      return NULL;
   }

   if (screen->debug)
      fprintf(screen->debug_out, "psp2sgx: core %08x rev %08x, %u cores\n",
              screen->core_id, screen->core_revision, screen->num_cores);
   return pscreen;

fail:
   if (screen->bo_handles)
      _mesa_hash_table_u64_destroy(screen->bo_handles);
   close(fd);
   FREE(screen);
   return NULL;
}
