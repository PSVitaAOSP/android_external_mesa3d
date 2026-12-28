/*
 * Copyright © 2026 Willi Ye
 * SPDX-License-Identifier: MIT
 *
 * State objects and the setters of the bound state.
 *
 * Texture state is GXM's four-word SceGxmTexture, as Vita3K decodes it
 * (gxm/include/gxm/types.h):
 *   word 0  bits 3-5 V addressing, 6-8 U addressing, 9 mip filter,
 *           10-11 min filter, 12-13 mag filter, 17-20 mip count - 1,
 *           21-26 LOD bias (31 = none), 31 the format's top bit
 *   word 1  bits 0-10 height - 1, 12-23 width - 1, 24-28 base format,
 *           29-31 layout (2 cube, 3 linear, 6 linear with an explicit
 *           stride)
 *   word 2  the texel address (bits 2-31)
 *   word 3  bits 28-30 swizzle, 31 normalisation
 * A strided linear texture keeps its stride / 4 - 1 in word 0's mip filter,
 * min filter, mip count and LOD bias bits (13 bits), so it filters with the
 * mag filter only and clamps.  Only a single-level texture whose rows are
 * not the plain linear stride (8-texel aligned) uses that layout, such as an
 * imported buffer; the others are plain linear, which can repeat.
 * Android's UI samples through this on the DevKit, but its home screen
 * shows a checkerboard pattern there that the emulator does not; which of
 * these words, if any, is wrong is not known yet.
 */
#include <assert.h>
#include <string.h>
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

#include "util/u_framebuffer.h"
#include "util/u_helpers.h"
#include "util/u_inlines.h"
#include "util/u_math.h"
#include "util/u_memory.h"

#include "psp2sgx_context.h"
#include "psp2sgx_formats.h"
#include "psp2sgx_resource.h"
#include "psp2sgx_state.h"

#define TEX_TYPE_SWIZZLED       0u
#define TEX_TYPE_CUBE           2u
#define TEX_TYPE_LINEAR         3u
#define TEX_TYPE_LINEAR_STRIDED 6u
#define GXM_ADDR_REPEAT         0u
#define GXM_ADDR_MIRROR         1u
#define GXM_ADDR_CLAMP          2u
#define GXM_ADDR_MIRROR_CLAMP   3u
#define GXM_FILTER_POINT        0u
#define GXM_FILTER_LINEAR       1u
#define GXM_LOD_BIAS_NONE       31u

/* A format code's bits in words 0 and 1: its extension bit in word 0 bit 31,
 * the rest in word 1 28:24 (a: sceGxmTextureInit* take format & 0x80000000
 * into word 0 and format & 0x1f000000 into word 1) */
static inline uint32_t
fmt_word0(const struct psp2sgx_texture_format *fmt)
{
   return (uint32_t)(fmt->base >> 7) << 31;
}

static inline uint32_t
fmt_word1(const struct psp2sgx_texture_format *fmt)
{
   return (uint32_t)(fmt->base & 0x1f) << 24;
}

static unsigned
gxm_wrap(unsigned wrap)
{
   switch (wrap) {
   case PIPE_TEX_WRAP_REPEAT:
      return GXM_ADDR_REPEAT;
   case PIPE_TEX_WRAP_MIRROR_REPEAT:
      return GXM_ADDR_MIRROR;
   case PIPE_TEX_WRAP_MIRROR_CLAMP_TO_EDGE:
      return GXM_ADDR_MIRROR_CLAMP;
   default:
      /* CLAMP_TO_EDGE; CLAMP_TO_BORDER clamps too, the program putting the border colour
       * where a texel is outside (SGX_NPOT_S_BORDER) */
      return GXM_ADDR_CLAMP;
   }
}

/*
 * The level a LOD limit lets the sampler reach (ES 3.0 3.8.10): with
 * nearest mipmaps the level of lod, ceil(lod + 1/2) - 1 above 1/2; with
 * linear ones the level below it for a minimum, above it for a maximum
 * (both levels of a fractional lod are read).  0 to 15, the field's range.
 */
static uint8_t
lod_level(float lod, bool mip_linear, bool max)
{
   float l;

   if (!(lod > 0.0f))
      return 0;
   if (lod >= 15.0f)
      return 15;
   if (mip_linear)
      l = max ? ceilf(lod) : floorf(lod);
   else
      l = lod <= 0.5f ? 0.0f : ceilf(lod + 0.5f) - 1.0f;
   return (uint8_t)CLAMP(l, 0.0f, 15.0f);
}

static void *
create_sampler_state(struct pipe_context *pctx,
                     const struct pipe_sampler_state *cso)
{
   struct psp2sgx_sampler_state *so = CALLOC_STRUCT(psp2sgx_sampler_state);
   unsigned min = cso->min_img_filter == PIPE_TEX_FILTER_LINEAR ?
                  GXM_FILTER_LINEAR : GXM_FILTER_POINT;
   unsigned mag = cso->mag_img_filter == PIPE_TEX_FILTER_LINEAR ?
                  GXM_FILTER_LINEAR : GXM_FILTER_POINT;
   unsigned mip = cso->min_mip_filter == PIPE_TEX_MIPFILTER_LINEAR;

   /* DADJUST: the bias in eighths from 31, -3.875 to +4 (Vulkan's mipLodBias; GL ES has
    * none) */
   const int bias = CLAMP((int)GXM_LOD_BIAS_NONE + (int)lroundf(cso->lod_bias * 8.0f), 0, 63);

   if (!so)
      return NULL;
   static uint32_t next_sampler_id;
   so->id = __atomic_add_fetch(&next_sampler_id, 1u, __ATOMIC_RELAXED);
   if (!so->id)
      so->id = __atomic_add_fetch(&next_sampler_id, 1u, __ATOMIC_RELAXED);
   so->word0 = gxm_wrap(cso->wrap_t) << 3 | gxm_wrap(cso->wrap_s) << 6 |
               mip << 9 | min << 10 | mag << 12 | (unsigned)bias << 21;
   so->use_mips = cso->min_mip_filter != PIPE_TEX_MIPFILTER_NONE;
   so->same_filter = (min == mag);
   so->lod_bias = cso->lod_bias;
   so->has_lod_bias = (bias != GXM_LOD_BIAS_NONE || cso->lod_bias != 0.0f);
   so->lod_lo = lod_level(cso->min_lod, mip, false);
   so->lod_hi = lod_level(cso->max_lod, mip, true);
   so->max_lod_le_zero = !(cso->max_lod > 0.0f);
   so->compare = cso->compare_mode == PIPE_TEX_COMPARE_R_TO_TEXTURE ?
                 (uint8_t)(cso->compare_func + 1) : 0;
   so->tex3d = SGX_TEX3D_PRESENT |
               (cso->mag_img_filter == PIPE_TEX_FILTER_LINEAR ? SGX_TEX3D_MAG_LINEAR : 0) |
               (cso->min_img_filter == PIPE_TEX_FILTER_LINEAR ? SGX_TEX3D_MIN_LINEAR : 0) |
               (cso->min_mip_filter == PIPE_TEX_MIPFILTER_NEAREST ? SGX_TEX3D_MIP_NEAREST :
                cso->min_mip_filter == PIPE_TEX_MIPFILTER_LINEAR ? SGX_TEX3D_MIP_LINEAR : 0) |
               (cso->wrap_r == PIPE_TEX_WRAP_REPEAT ? SGX_TEX3D_WRAP_REPEAT :
                cso->wrap_r == PIPE_TEX_WRAP_MIRROR_REPEAT ? SGX_TEX3D_WRAP_MIRROR :
                cso->wrap_r == PIPE_TEX_WRAP_MIRROR_CLAMP_TO_EDGE ? SGX_TEX3D_WRAP_MIRROR_ONCE :
                cso->wrap_r == PIPE_TEX_WRAP_CLAMP_TO_BORDER ? SGX_TEX3D_WRAP_BORDER : 0) |
               (cso->wrap_s == PIPE_TEX_WRAP_CLAMP_TO_BORDER ? SGX_TEX3D_S_BORDER : 0) |
               (cso->wrap_t == PIPE_TEX_WRAP_CLAMP_TO_BORDER ? SGX_TEX3D_T_BORDER : 0) |
               (so->has_lod_bias ? SGX_TEX3D_LOD_BIAS : 0);
   so->npot = (cso->wrap_s == PIPE_TEX_WRAP_REPEAT ? SGX_NPOT_S_REPEAT :
               cso->wrap_s == PIPE_TEX_WRAP_MIRROR_REPEAT ? SGX_NPOT_S_MIRROR : 0) |
              (cso->wrap_t == PIPE_TEX_WRAP_REPEAT ? SGX_NPOT_T_REPEAT :
               cso->wrap_t == PIPE_TEX_WRAP_MIRROR_REPEAT ? SGX_NPOT_T_MIRROR : 0) |
              (cso->mag_img_filter == PIPE_TEX_FILTER_LINEAR ? SGX_NPOT_MAG_LINEAR : 0) |
              (cso->min_img_filter == PIPE_TEX_FILTER_LINEAR ? SGX_NPOT_MIN_LINEAR : 0) |
              (cso->min_mip_filter == PIPE_TEX_MIPFILTER_NEAREST ? SGX_NPOT_MIP_NEAREST :
               cso->min_mip_filter == PIPE_TEX_MIPFILTER_LINEAR ? SGX_NPOT_MIP_LINEAR : 0) |
              (cso->wrap_s == PIPE_TEX_WRAP_CLAMP_TO_BORDER ? SGX_NPOT_S_BORDER : 0) |
              (cso->wrap_t == PIPE_TEX_WRAP_CLAMP_TO_BORDER ? SGX_NPOT_T_BORDER : 0) |
              (cso->wrap_s == PIPE_TEX_WRAP_MIRROR_CLAMP_TO_EDGE ? SGX_NPOT_S_MIRROR_ONCE : 0) |
              (cso->wrap_t == PIPE_TEX_WRAP_MIRROR_CLAMP_TO_EDGE ? SGX_NPOT_T_MIRROR_ONCE : 0) |
              (so->has_lod_bias ? SGX_NPOT_LOD_BIAS : 0);
   so->border = cso->border_color;
   return so;
}

static void
bind_sampler_states(struct pipe_context *pctx, mesa_shader_stage shader,
                    unsigned start, unsigned nr, void **hwcso)
{
   struct psp2sgx_context *ctx = psp2sgx_context(pctx);
   const unsigned s = psp2sgx_stage_slot(shader);
   bool changed = false;
   unsigned i;

   if (s >= PSP2SGX_STAGES)
      return;
   for (i = 0; i < nr && start + i < SGX_MAX_SAMPLERS; i++) {
      struct psp2sgx_sampler_state *ns = hwcso ? hwcso[i] : NULL;
      if (ctx->samplers[s][start + i] != ns) {
         ctx->samplers[s][start + i] = ns;
         changed = true;
      }
   }
   if (!changed)
      return;
   ctx->num_samplers[s] = 0;
   for (i = 0; i < SGX_MAX_SAMPLERS; i++)
      if (ctx->samplers[s][i])
         ctx->num_samplers[s] = i + 1;
   ctx->dirty |= (s == 1 ? PSP2SGX_DIRTY_FS_TEX : PSP2SGX_DIRTY_VS_TEX);
   if (s < 2)
      ctx->dirty_sa_other[s] = true;
}

static void
delete_state(struct pipe_context *pctx, void *hwcso)
{
   psp2sgx_evict_vcache_state(psp2sgx_context(pctx), hwcso);
   FREE(hwcso);
}

static uint64_t
sampler_view_key_sig(const struct pipe_sampler_view *v,
                     const struct psp2sgx_resource *rsc)
{
   STATIC_ASSERT(PIPE_FORMAT_COUNT <= 1024);
   STATIC_ASSERT(PIPE_MAX_TEXTURE_TYPES <= 16);
   STATIC_ASSERT(PIPE_SWIZZLE_MAX <= 8);

   if (!rsc)
      return 0;

   const enum pipe_format vf = psp2sgx_view_format(rsc, v->format);
   const unsigned ns = rsc->base.nr_samples;
   const unsigned ns_cls = ns <= 1 ? 0u : ns == 2 ? 1u : ns == 4 ? 2u : 3u;
   bool npot_dim = false;
   bool has_mips_view = false;

   if (v->target != PIPE_BUFFER && rsc->base.target != PIPE_BUFFER) {
      const unsigned bw = u_minify(rsc->base.width0, v->u.tex.first_level);
      const unsigned bh = u_minify(rsc->base.height0, v->u.tex.first_level);

      npot_dim = !util_is_power_of_two_nonzero(bw) ||
                 !util_is_power_of_two_nonzero(bh);
      has_mips_view = MIN2(v->u.tex.last_level, rsc->base.last_level) >
                      v->u.tex.first_level;
   }

   return ((uint64_t)(v->format & 0x3ffu)) |
          ((uint64_t)(vf & 0x3ffu) << 10) |
          ((uint64_t)(v->target & 0xfu) << 20) |
          ((uint64_t)(rsc->base.target == PIPE_BUFFER ? 1u : 0u) << 24) |
          ((uint64_t)(v->swizzle_r & 0x7u) << 25) |
          ((uint64_t)(v->swizzle_g & 0x7u) << 28) |
          ((uint64_t)(v->swizzle_b & 0x7u) << 31) |
          ((uint64_t)(v->swizzle_a & 0x7u) << 34) |
          ((uint64_t)ns_cls << 37) |
          ((uint64_t)(rsc->twiddled ? 1u : 0u) << 39) |
          ((uint64_t)(rsc->blocks ? 1u : 0u) << 40) |
          ((uint64_t)(psp2sgx_view_strided(v) ? 1u : 0u) << 41) |
          ((uint64_t)(npot_dim ? 1u : 0u) << 42) |
          ((uint64_t)(has_mips_view ? 1u : 0u) << 43);
}

static struct pipe_sampler_view *
create_sampler_view(struct pipe_context *pctx, struct pipe_resource *prsc,
                    const struct pipe_sampler_view *templ)
{
   struct psp2sgx_sampler_view *so = CALLOC_STRUCT(psp2sgx_sampler_view);

   if (!so)
      return NULL;
   so->base = *templ;
   pipe_reference_init(&so->base.reference, 1);
   so->base.texture = NULL;
   pipe_resource_reference(&so->base.texture, prsc);
   so->base.context = pctx;
   so->key_sig = sampler_view_key_sig(&so->base, psp2sgx_resource(prsc));
   return &so->base;
}

static void
sampler_view_destroy(struct pipe_context *pctx, struct pipe_sampler_view *view)
{
   pipe_resource_reference(&view->texture, NULL);
   FREE(view);
}

static void
set_sampler_views(struct pipe_context *pctx, mesa_shader_stage shader,
                  unsigned start, unsigned nr, unsigned unbind_trailing,
                  struct pipe_sampler_view **views)
{
   struct psp2sgx_context *ctx = psp2sgx_context(pctx);
   const unsigned s = psp2sgx_stage_slot(shader);
   bool changed = false, key_dirty = false;
   unsigned i;

   if (s >= PSP2SGX_STAGES)
      return;
   for (i = 0; i < nr + unbind_trailing && start + i < SGX_MAX_SAMPLERS; i++) {
      struct pipe_sampler_view *old = ctx->views[s][start + i];
      struct pipe_sampler_view *nv = (views && i < nr) ? views[i] : NULL;
      if (old != nv) {
         if ((old == NULL) != (nv == NULL) ||
             (old && ((const struct psp2sgx_sampler_view *)old)->key_sig !=
                     ((const struct psp2sgx_sampler_view *)nv)->key_sig))
            key_dirty = true;
         pipe_sampler_view_reference(&ctx->views[s][start + i], nv);
         changed = true;
      }
   }
   if (!changed)
      return;
   unsigned hi = MAX2(ctx->num_views[s], MIN2(start + nr, (unsigned)SGX_MAX_SAMPLERS));
   while (hi && !ctx->views[s][hi - 1])
      hi--;
   ctx->num_views[s] = hi;
   if (key_dirty)
      ctx->dirty |= (s == 1 ? PSP2SGX_DIRTY_FS_TEX : PSP2SGX_DIRTY_VS_TEX);
   if (s == 1)
      ctx->zs_check_fs = NULL;
   if (s < 2)
      ctx->dirty_sa_other[s] = true;
}

/* The words of `levels` levels of a linear texture at addr, rows of
 * `stride` bytes and cpp a texel at the first, w x h texels of fmt there,
 * filtered and addressed as w0 says */
static bool
plane_words(uint32_t addr, unsigned stride, unsigned cpp, const struct psp2sgx_texture_format *fmt,
            unsigned w, unsigned h, unsigned levels, uint32_t w0, uint32_t words[4])
{
   /* width - 1 is twelve bits of word 1, height - 1 eleven (sgxdefs.h
    * DOUTT1: [23:12] and [10:0]; usse_quirks.md) */
   if (!w || !h || w > 4096 || h > 2048)
      return false;
   if (levels == 1 && stride != align(w, PSP2SGX_LINEAR_ALIGN_TEXELS) * cpp) {
      uint32_t s = stride / 4 - 1;

      if (stride & 3 || s >= (1u << 13))
         return false;
      /* the stride takes the mip filter, min filter, mip count and LOD
       * bias bits; a strided texture only clamps (a: GPU guide), so
       * REPEAT and MIRROR become CLAMP here */
      w0 &= ~((1u << 9) | (3u << 10) | (15u << 17) | (63u << 21) |
              (63u << 3));
      w0 |= (s & 1) << 9 | ((s >> 1) & 3) << 10 | ((s >> 3) & 15) << 17 |
            ((s >> 7) & 63) << 21 | 2u << 3 | 2u << 6;
      words[1] = TEX_TYPE_LINEAR_STRIDED << 29;
   } else {
      /* plain linear: the hardware derives each level's stride from its
       * width (8-texel rows, psp2sgx_resource.h); it can repeat */
      w0 |= MIN2(levels - 1, 15u) << 17;
      words[1] = TEX_TYPE_LINEAR << 29;
   }
   words[0] = w0 | (uint32_t)fmt->gamma << 27 | fmt_word0(fmt);
   words[1] |= fmt_word1(fmt) | (w - 1) << 12 | (h - 1);
   words[2] = addr & ~3u;
   /* NORM: Sony sets it for every normalised format (a: live texture
    * state 0x80000000 for U8888 ABGR); off, integer channels read as
    * integers */
   words[3] = (psp2sgx_texture_format_norm(fmt) ? 1u << 31 : 0) | (uint32_t)fmt->swizzle << 28;
   return true;
}

/* The words of `levels` levels of rsc's linear texture from `level`, layer `layer` */
static bool
linear_words(struct psp2sgx_resource *rsc, unsigned level, unsigned layer,
             const struct psp2sgx_texture_format *fmt, unsigned w,
             unsigned h, unsigned levels, uint32_t w0, uint32_t words[4])
{
   return plane_words(psp2sgx_resource_address(rsc, level, layer), rsc->stride[level], rsc->cpp,
                      fmt, w, h, levels, w0, words);
}

/*
 * A twiddled cube's words: CUBE with the sides' log2 (w1 19:16 and 3:0),
 * face 0's level 0.  MIPMAPCLAMP 15 is a cube laid out without mipmaps
 * (faces touching); any other value leaves each face its whole chain to
 * 1x1 (docs/sgx/textures.md: whatever the clamp; the PowerVR driver writes
 * 0 and 13 to mipmapped cubes alike), so it is the highest level sampled,
 * `levels` - 1, up to 14.  A base level above 0 is refused (shifting
 * LODMIN/MIPMAPCLAMP with level 0's address hangs SGX543 on base_level and
 * generate.rgba5551).
 */
static bool
cube_words(struct psp2sgx_resource *rsc, const struct psp2sgx_texture_format *fmt,
           unsigned first, unsigned levels, uint32_t w0, uint32_t words[4])
{
   const uint32_t l2 = util_logbase2(rsc->base.width0);

   if (first)
      return false;
   w0 &= ~(15u << 17);
   w0 |= (rsc->base.last_level ? MIN2(levels - 1, 14u) : 15u) << 17;
   words[0] = w0 | (uint32_t)fmt->gamma << 27 | fmt_word0(fmt);
   words[1] = TEX_TYPE_CUBE << 29 | fmt_word1(fmt) | l2 << 16 | l2;
   words[2] = psp2sgx_resource_address(rsc, 0, 0) & ~3u;
   words[3] = (psp2sgx_texture_format_norm(fmt) ? 1u << 31 : 0) | (uint32_t)fmt->swizzle << 28;
   return true;
}

/*
 * An ETC1 2D texture's words: SWIZZLED with the sides' log2 (w1 19:16 the
 * width, 3:0 the height, as libgxm's sceGxmTextureInitSwizzled writes them),
 * from level `first`, whose chain follows it (psp2sgx_resource.c
 * blocks_layout).  A cube is CUBE as the other cubes.
 */
static bool
blocks_words(struct psp2sgx_resource *rsc, const struct psp2sgx_texture_format *fmt,
           unsigned first, unsigned levels, uint32_t w0, uint32_t words[4])
{
   const unsigned w = u_minify(rsc->base.width0, first), h = u_minify(rsc->base.height0, first);

   if (rsc->base.target == PIPE_TEXTURE_CUBE)
      return cube_words(rsc, fmt, first, levels, w0, words);
   assert(util_is_power_of_two_nonzero(w) && util_is_power_of_two_nonzero(h));
   w0 &= ~(15u << 17);
   w0 |= MIN2(levels - 1, 15u) << 17;
   words[0] = w0 | (uint32_t)fmt->gamma << 27 | fmt_word0(fmt);
   words[1] = TEX_TYPE_SWIZZLED << 29 | fmt_word1(fmt) | util_logbase2(w) << 16 |
              util_logbase2(h);
   words[2] = psp2sgx_resource_address(rsc, first, 0) & ~3u;
   words[3] = (psp2sgx_texture_format_norm(fmt) ? 1u << 31 : 0) | (uint32_t)fmt->swizzle << 28;
   return true;
}

bool
psp2sgx_texture_words(struct pipe_sampler_view *pview,
                      const struct psp2sgx_sampler_state *sampler,
                      uint32_t words[4])
{
   struct psp2sgx_sampler_view *sv = (struct psp2sgx_sampler_view *)pview;
   struct psp2sgx_resource *rsc = psp2sgx_resource(pview->texture);
   const uint32_t sid = sampler ? sampler->id : 0u;

   if (sv->cached_valid && sv->cached_sampler_id == sid && rsc->bo &&
       sv->cached_bo_handle == rsc->bo->handle && sv->cached_bo_va == rsc->bo->gpu_va) {
#ifdef __ARM_NEON
      vst1q_u32(words, vld1q_u32(sv->cached_words));
#else
      words[0] = sv->cached_words[0];
      words[1] = sv->cached_words[1];
      words[2] = sv->cached_words[2];
      words[3] = sv->cached_words[3];
#endif
      return true;
   }
   const struct psp2sgx_texture_format *fmt =
      psp2sgx_texture_format(psp2sgx_view_format(rsc, pview->format));
   unsigned first = pview->u.tex.first_level;
   unsigned last = MIN2(pview->u.tex.last_level, rsc->base.last_level);
   unsigned levels = last >= first ? last - first + 1 : 1;
   uint32_t w0;

   if (!fmt || rsc->base.target == PIPE_BUFFER)
      return false;
   w0 = sampler ? sampler->word0 : GXM_LOD_BIAS_NONE << 21;
   if (!sampler || !sampler->use_mips)
      levels = 1;
   /* the sampler's LOD range: MIPMAPCLAMP the highest level, LODMIN the
    * lowest */
   const unsigned hi = MIN2(levels - 1, sampler ? sampler->lod_hi : 15u);
   const unsigned lo = MIN2(hi, sampler && levels > 1 ? sampler->lod_lo : 0u);
   bool ok;

   if (pview->format == PIPE_FORMAT_X32_S8X24_UINT) {
      /* Z32F_S8's stencil: level 0's plane of bytes, a sample each (psp2sgx_resource.c) */
      unsigned w = rsc->base.width0, h = rsc->base.height0;

      assert(rsc->stencil_offset && first == 0);
      if (rsc->base.nr_samples > 1)
         psp2sgx_resource_texels(rsc, &w, &h);
      ok = plane_words(rsc->bo->gpu_va + rsc->stencil_offset +
                       pview->u.tex.first_layer * rsc->stencil_layer_size,
                       rsc->stencil_stride, 1, fmt, w, h, 1, w0, words);
   } else if (rsc->blocks) {
      ok = blocks_words(rsc, fmt, first, hi + 1, w0, words);
   } else if (rsc->twiddled) {
      ok = cube_words(rsc, fmt, first, hi + 1, w0, words);
   } else if (rsc->base.nr_samples > 1) {
      /* a multisampled texture or depth buffer: its samples as texels
       * (sgx_nir.c lower_ms picks a sample's) */
      unsigned w, h;

      psp2sgx_resource_texels(rsc, &w, &h);
      ok = linear_words(rsc, 0, pview->u.tex.first_layer, fmt, w, h, 1, w0, words);
   } else {
      ok = linear_words(rsc, first, pview->u.tex.first_layer, fmt,
                        u_minify(rsc->base.width0, first), u_minify(rsc->base.height0, first),
                        hi + 1, w0, words);
   }
   if (ok && lo) {
      /* LODMIN: w2 1:0 its high bits, w3 27:26 its low (docs/sgx/textures.md) */
      words[2] |= (lo >> 2) & 3;
      words[3] |= (lo & 3) << 26;
   }
   if (ok && rsc->bo) {
      sv->cached_sampler_id = sid;
      sv->cached_bo_handle = rsc->bo->handle;
      sv->cached_bo_va = rsc->bo->gpu_va;
      memcpy(sv->cached_words, words, sizeof(sv->cached_words));
      sv->cached_valid = true;
   }
   return ok;
}

bool
psp2sgx_slice_words(struct pipe_sampler_view *pview, unsigned level, uint32_t words[4])
{
   struct psp2sgx_resource *rsc = psp2sgx_resource(pview->texture);
   const struct psp2sgx_texture_format *fmt =
      psp2sgx_texture_format(psp2sgx_view_format(rsc, pview->format));

   if (!fmt || level > rsc->base.last_level)
      return false;
   return linear_words(rsc, level, 0, fmt, u_minify(rsc->base.width0, level),
                       u_minify(rsc->base.height0, level), 1, 0, words);
}

uint32_t
psp2sgx_slice_word0(const struct psp2sgx_sampler_state *sampler, bool linear)
{
   const uint32_t f = linear ? GXM_FILTER_LINEAR : GXM_FILTER_POINT;
   const uint32_t w0 = sampler ? sampler->word0 : 0;

   return (w0 & ~((1u << 9) | (3u << 10) | (3u << 12) | (15u << 17) | (63u << 21))) |
          f << 10 | f << 12 | GXM_LOD_BIAS_NONE << 21;
}

/*
 * A colour buffer read back by the background object (psp2sgx_render.c):
 * one level, point filters, clamped both ways, as the DDK reads its render
 * surface back (b: opengles2/accum.c SetupBGObject).  The texture swizzle
 * is the one that matches the target's PBE swizzle (psp2sgx_formats.c).
 */
bool
psp2sgx_rt_texture_words(const struct pipe_surface *surf, unsigned w,
                         unsigned h, uint32_t words[4])
{
   const struct psp2sgx_rt_format *rt =
      surf->texture ? psp2sgx_rt_format(surf->format) : NULL;
   const struct psp2sgx_texture_format *fmt =
      rt ? psp2sgx_texture_format(rt->load) : NULL;
   uint32_t w0 = GXM_ADDR_CLAMP << 3 | GXM_ADDR_CLAMP << 6 |
                 GXM_FILTER_POINT << 10 | GXM_FILTER_POINT << 12 |
                 GXM_LOD_BIAS_NONE << 21;

   struct psp2sgx_resource *rsc;

   if (!fmt || fmt->cpp != rt->cpp)
      return false;
   rsc = psp2sgx_resource(surf->texture);
   if (rsc->twiddled) {
      /* a cube face the render stores TWIDDLED: read as SWIZZLED */
      const uint32_t l2 = util_logbase2(w);

      words[0] = w0 | fmt_word0(fmt);
      words[1] = TEX_TYPE_SWIZZLED << 29 | fmt_word1(fmt) | l2 << 16 | l2;
      words[2] = psp2sgx_resource_address(rsc, surf->level, surf->first_layer) & ~3u;
      words[3] = 1u << 31 | (uint32_t)fmt->swizzle << 28;
      return true;
   }
   if (rsc->samples_kept)
      psp2sgx_resource_texels(rsc, &w, &h);
   return linear_words(rsc, surf->level, surf->first_layer, fmt, w, h, 1, w0, words);
}

/* ---- blend, depth/stencil/alpha, rasterizer ---- */

static void *
create_blend_state(struct pipe_context *pctx, const struct pipe_blend_state *cso)
{
   struct pipe_blend_state *so = MALLOC_STRUCT(pipe_blend_state);

   if (so)
      *so = *cso;
   return so;
}

static void
bind_blend_state(struct pipe_context *pctx, void *hwcso)
{
   struct psp2sgx_context *ctx = psp2sgx_context(pctx);

   ctx->blend = hwcso;
   ctx->dirty |= PSP2SGX_DIRTY_BLEND;
}

static void *
create_zsa_state(struct pipe_context *pctx,
                 const struct pipe_depth_stencil_alpha_state *cso)
{
   struct pipe_depth_stencil_alpha_state *so =
      MALLOC_STRUCT(pipe_depth_stencil_alpha_state);

   if (so)
      *so = *cso;
   return so;
}

static void
bind_zsa_state(struct pipe_context *pctx, void *hwcso)
{
   struct psp2sgx_context *ctx = psp2sgx_context(pctx);

   ctx->zsa = hwcso;
   ctx->dirty |= PSP2SGX_DIRTY_ZSA;
   ctx->raster_dirty = true;
}

static void *
create_rasterizer_state(struct pipe_context *pctx,
                        const struct pipe_rasterizer_state *cso)
{
   struct psp2sgx_rasterizer_state *so =
      CALLOC_STRUCT(psp2sgx_rasterizer_state);

   if (so)
      so->base = *cso;
   return so;
}

static void
bind_rasterizer_state(struct pipe_context *pctx, void *hwcso)
{
   struct psp2sgx_context *ctx = psp2sgx_context(pctx);

   ctx->rasterizer = hwcso;
   ctx->dirty |= PSP2SGX_DIRTY_RASTERIZER;
   ctx->raster_dirty = true;
   ctx->clip_dirty = true;
}

/* ---- vertex input ---- */

static void *
create_vertex_elements(struct pipe_context *pctx, unsigned num,
                       const struct pipe_vertex_element *elements)
{
   struct psp2sgx_vertex_elements *so =
      CALLOC_STRUCT(psp2sgx_vertex_elements);

   if (!so)
      return NULL;
   so->num = MIN2(num, (unsigned)SGX_MAX_ATTRIBS);
   memcpy(so->e, elements, so->num * sizeof(*elements));
   for (unsigned i = 0; i < so->num; i++)
      so->words[i] = (uint8_t)DIV_ROUND_UP(util_format_get_blocksize(elements[i].src_format), 4);
   return so;
}

static void
bind_vertex_elements(struct pipe_context *pctx, void *hwcso)
{
   struct psp2sgx_context *ctx = psp2sgx_context(pctx);

   ctx->vtx = hwcso;
   ctx->dirty |= PSP2SGX_DIRTY_VERTEX;
}

static void
set_vertex_buffers(struct pipe_context *pctx, unsigned count,
                   const struct pipe_vertex_buffer *vb)
{
   struct psp2sgx_context *ctx = psp2sgx_context(pctx);
   struct pipe_vertex_buffer *dst = ctx->vertex_buffers;
   const unsigned old_count = ctx->num_vertex_buffers;
   unsigned last_nonnull = 0;
   unsigned i = 0;

   if (vb) {
      for (; i < count; i++) {
         const struct pipe_vertex_buffer *s = &vb[i];
         struct pipe_vertex_buffer *d = &dst[i];

         if (s->buffer.resource)
            last_nonnull = i + 1;

         if (d->is_user_buffer == s->is_user_buffer &&
             d->buffer.resource == s->buffer.resource) {
            d->buffer_offset = s->buffer_offset;
            continue;
         }

         if (!d->is_user_buffer && !s->is_user_buffer) {
            pipe_resource_reference(&d->buffer.resource, s->buffer.resource);
            d->buffer_offset = s->buffer_offset;
         } else {
            if (!d->is_user_buffer)
               pipe_resource_reference(&d->buffer.resource, NULL);
            d->is_user_buffer = s->is_user_buffer;
            d->buffer_offset = s->buffer_offset;
            if (s->is_user_buffer) {
               d->buffer.user = s->buffer.user;
            } else {
               d->buffer.resource = NULL;
               pipe_resource_reference(&d->buffer.resource, s->buffer.resource);
            }
         }
      }
   }

   for (; i < old_count; i++) {
      if (dst[i].is_user_buffer)
         dst[i].buffer.user = NULL;
      else
         pipe_resource_reference(&dst[i].buffer.resource, NULL);
      dst[i].is_user_buffer = false;
      dst[i].buffer_offset = 0;
   }

   ctx->num_vertex_buffers = last_nonnull;
}

/* ---- the rest of the bound state ---- */

static void
set_constant_buffer(struct pipe_context *pctx, mesa_shader_stage shader,
                    uint index,
                    const struct pipe_constant_buffer *cb)
{
   struct psp2sgx_context *ctx = psp2sgx_context(pctx);
   struct psp2sgx_constbuf *c;

   if (likely(index == 0 && cb &&
              (shader == MESA_SHADER_VERTEX || shader == MESA_SHADER_FRAGMENT))) {
      const unsigned s = (shader == MESA_SHADER_FRAGMENT);
      c = &ctx->constbuf[s][0];
      if (likely(!c->buffer && !cb->buffer && cb->user_buffer &&
                 c->user == cb->user_buffer &&
                 c->offset == cb->buffer_offset &&
                 c->size == cb->buffer_size)) {
         ctx->dirty_sa_cb0[s] = true;
         return;
      }
   }

   const unsigned s = psp2sgx_stage_slot(shader);

   if (index >= SGX_MAX_UBOS || s >= PSP2SGX_STAGES)
      return;
   c = &ctx->constbuf[s][index];
   if (!cb) {
      if (!c->buffer && !c->user && !c->size)
         return;
      pipe_resource_reference(&c->buffer, NULL);
      c->user = NULL;
      c->size = 0;
      if (s < 2) {
         if (index == 0)
            ctx->dirty_sa_cb0[s] = true;
         else
            ctx->dirty_sa_other[s] = true;
      }
      return;
   }
   if (c->buffer == cb->buffer && c->user == cb->user_buffer &&
       c->offset == cb->buffer_offset && c->size == cb->buffer_size &&
       !cb->user_buffer)
      return;
   if (unlikely(c->buffer != cb->buffer))
      pipe_resource_reference(&c->buffer, cb->buffer);
   c->user = cb->user_buffer;
   c->offset = cb->buffer_offset;
   c->size = cb->buffer_size;
   if (s < 2) {
      if (index == 0)
         ctx->dirty_sa_cb0[s] = true;
      else
         ctx->dirty_sa_other[s] = true;
   }
}

static void
set_framebuffer_state(struct pipe_context *pctx,
                      const struct pipe_framebuffer_state *fb)
{
   struct psp2sgx_context *ctx = psp2sgx_context(pctx);

   if (util_framebuffer_state_equal(&ctx->framebuffer, fb))
      return;
   /* a render covers one framebuffer: the draws so far go now */
   psp2sgx_flush(ctx, NULL);
   util_copy_framebuffer_state(&ctx->framebuffer, fb);
   /* its layers: the attachments' (a complete layered framebuffer's agree) */
   ctx->fb_layers = 1;
   for (unsigned i = 0; i < fb->nr_cbufs; i++)
      if (fb->cbufs[i].texture)
         ctx->fb_layers = MAX2(ctx->fb_layers, fb->cbufs[i].last_layer - fb->cbufs[i].first_layer + 1u);
   if (fb->zsbuf.texture)
      ctx->fb_layers = MAX2(ctx->fb_layers, fb->zsbuf.last_layer - fb->zsbuf.first_layer + 1u);
   /* a draw or clear over the layers keeps its layer across the passes' own framebuffers */
   if (!ctx->layer_held || ctx->fb_layer >= ctx->fb_layers)
      ctx->fb_layer = 0;
   ctx->zs_has_stencil = fb->zsbuf.texture &&
                         util_format_has_stencil(util_format_description(fb->zsbuf.format));
   ctx->zs_target_ok = !fb->zsbuf.texture || psp2sgx_zs_target_ok(&ctx->framebuffer.zsbuf);
   psp2sgx_update_draw_slow_flags(ctx);
   psp2sgx_inval_fs_vcache(ctx);
   ctx->dirty |= PSP2SGX_DIRTY_FRAMEBUFFER | PSP2SGX_DIRTY_PROGRAM;
   ctx->raster_dirty = true;
   ctx->clip_dirty = true;
}

void
psp2sgx_set_fb_layer(struct psp2sgx_context *ctx, unsigned layer)
{
   if (layer == ctx->fb_layer)
      return;
   psp2sgx_flush(ctx, NULL);
   ctx->fb_layer = layer;
   psp2sgx_inval_fs_vcache(ctx);
   ctx->dirty |= PSP2SGX_DIRTY_FRAMEBUFFER;
   ctx->raster_dirty = true;
   ctx->clip_dirty = true;
}

static void
set_viewport_states(struct pipe_context *pctx, unsigned start, unsigned num,
                    const struct pipe_viewport_state *vp)
{
   struct psp2sgx_context *ctx = psp2sgx_context(pctx);

   ctx->viewport = *vp;
   ctx->viewport_rect[0] = lroundf(vp->translate[0] - fabsf(vp->scale[0]));
   ctx->viewport_rect[1] = lroundf(vp->translate[1] - fabsf(vp->scale[1]));
   ctx->viewport_rect[2] = lroundf(vp->translate[0] + fabsf(vp->scale[0]));
   ctx->viewport_rect[3] = lroundf(vp->translate[1] + fabsf(vp->scale[1]));
   ctx->dirty |= PSP2SGX_DIRTY_VIEWPORT;
   ctx->raster_dirty = true;
   ctx->clip_dirty = true;
}

static void
set_scissor_states(struct pipe_context *pctx, unsigned start, unsigned num,
                   const struct pipe_scissor_state *s)
{
   struct psp2sgx_context *ctx = psp2sgx_context(pctx);

   ctx->scissor = *s;
   ctx->dirty |= PSP2SGX_DIRTY_SCISSOR;
   ctx->raster_dirty = true;
   ctx->clip_dirty = true;
}

static void
set_blend_color(struct pipe_context *pctx, const struct pipe_blend_color *c)
{
   struct psp2sgx_context *ctx = psp2sgx_context(pctx);

   ctx->blend_color = *c;
   ctx->dirty |= PSP2SGX_DIRTY_CONSTANTS;
   ctx->dirty_sa_other[1] = true;
}

static void
set_stencil_ref(struct pipe_context *pctx, const struct pipe_stencil_ref r)
{
   struct psp2sgx_context *ctx = psp2sgx_context(pctx);

   ctx->stencil_ref = r;
   ctx->dirty |= PSP2SGX_DIRTY_ZSA;
   ctx->raster_dirty = true;
}

/* the vertices of a patch (sgx_nir_tess.c) */
static void
set_patch_vertices(struct pipe_context *pctx, uint8_t patch_vertices)
{
   psp2sgx_context(pctx)->patch_vertices = patch_vertices;
}

/* glMinSampleShading's samples: a draw into a multisampled framebuffer runs its pixel
 * program per sample above one (psp2sgx_draw.c fs_key) */
static void
set_min_samples(struct pipe_context *pctx, unsigned min_samples)
{
   struct psp2sgx_context *ctx = psp2sgx_context(pctx);

   ctx->min_samples = min_samples;
   psp2sgx_inval_fs_vcache(ctx);
   ctx->dirty |= PSP2SGX_DIRTY_PROGRAM;
}

static void
set_sample_mask(struct pipe_context *pctx, unsigned mask)
{
   struct psp2sgx_context *ctx = psp2sgx_context(pctx);

   if (ctx->sample_mask != mask) {
      ctx->sample_mask = mask;
      psp2sgx_inval_fs_vcache(ctx);
      ctx->dirty |= PSP2SGX_DIRTY_PROGRAM;
   }
}

/*
 * The ISP's sample positions (the SGX hardware notes, Multisampling), in
 * the order a texture that keeps its samples stores them (sample s of a
 * pixel at (s % sx, s / sx) of its block): 4x the rotated grid, one sample
 * a quadrant; 2x (0.25, 0.25) and (0.75, 0.75), the second row the second.
 */
static void
get_sample_position(struct pipe_context *pctx, unsigned sample_count, unsigned sample_index,
                    float *pos)
{
   static const float x4[4][2] = {
      { 0.375f, 0.125f }, { 0.875f, 0.375f }, { 0.125f, 0.625f }, { 0.625f, 0.875f },
   };
   static const float x2[2][2] = { { 0.25f, 0.25f }, { 0.75f, 0.75f } };

   if (sample_count == 4 && sample_index < 4) {
      pos[0] = x4[sample_index][0];
      pos[1] = x4[sample_index][1];
   } else if (sample_count == 2 && sample_index < 2) {
      pos[0] = x2[sample_index][0];
      pos[1] = x2[sample_index][1];
   } else {
      pos[0] = pos[1] = 0.5f;
   }
}

static void
set_clip_state(struct pipe_context *pctx, const struct pipe_clip_state *clip)
{
   /* no user clip planes in ES 2.0 */
}

static void
set_polygon_stipple(struct pipe_context *pctx,
                    const struct pipe_poly_stipple *stipple)
{
}

void
psp2sgx_state_init(struct pipe_context *pctx)
{
   pctx->create_sampler_state = create_sampler_state;
   pctx->bind_sampler_states = bind_sampler_states;
   pctx->delete_sampler_state = delete_state;
   pctx->create_sampler_view = create_sampler_view;
   pctx->sampler_view_destroy = sampler_view_destroy;
   pctx->sampler_view_release = u_default_sampler_view_release;
   pctx->set_sampler_views = set_sampler_views;
   pctx->create_blend_state = create_blend_state;
   pctx->bind_blend_state = bind_blend_state;
   pctx->delete_blend_state = delete_state;
   pctx->create_depth_stencil_alpha_state = create_zsa_state;
   pctx->bind_depth_stencil_alpha_state = bind_zsa_state;
   pctx->delete_depth_stencil_alpha_state = delete_state;
   pctx->create_rasterizer_state = create_rasterizer_state;
   pctx->bind_rasterizer_state = bind_rasterizer_state;
   pctx->delete_rasterizer_state = delete_state;
   pctx->create_vertex_elements_state = create_vertex_elements;
   pctx->bind_vertex_elements_state = bind_vertex_elements;
   pctx->delete_vertex_elements_state = delete_state;
   pctx->set_vertex_buffers = set_vertex_buffers;
   pctx->set_constant_buffer = set_constant_buffer;
   pctx->set_framebuffer_state = set_framebuffer_state;
   pctx->set_viewport_states = set_viewport_states;
   pctx->set_scissor_states = set_scissor_states;
   pctx->set_blend_color = set_blend_color;
   pctx->set_stencil_ref = set_stencil_ref;
   pctx->set_sample_mask = set_sample_mask;
   pctx->set_min_samples = set_min_samples;
   pctx->set_patch_vertices = set_patch_vertices;
   pctx->get_sample_position = get_sample_position;
   pctx->set_clip_state = set_clip_state;
   pctx->set_polygon_stipple = set_polygon_stipple;
}
