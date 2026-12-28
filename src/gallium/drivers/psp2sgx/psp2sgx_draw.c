/*
 * Copyright © 2026 Willi Ye
 * SPDX-License-Identifier: MIT
 *
 * Draws and clears: resolves the gallium state into a psp2sgx_draw (the
 * program variants, the attribute fetches, the secondary attribute images,
 * the varying links and the raster state) for psp2sgx_job_draw, which
 * encodes it for the hardware.
 */
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

#include "compiler/shader_enums.h"
#include "indices/u_primconvert.h"
#include "tgsi/tgsi_parse.h"
#include "tgsi/tgsi_text.h"
#include "util/log.h"
#include "util/u_blitter.h"
#include "util/format/u_format.h"
#include "util/u_draw.h"
#include "util/half_float.h"
#include "util/u_inlines.h"
#include "util/u_math.h"
#include "util/u_pack_color.h"
#include "util/u_prim.h"
#include "util/u_prim_restart.h"
#include "util/u_sampler.h"
#include "util/u_surface.h"

#include "psp2sgx_context.h"
#include "psp2sgx_etc2.h"
#include "psp2sgx_formats.h"
#include "psp2sgx_job.h"
#include "psp2sgx_ptla.h"
#include "psp2sgx_resource.h"
#include "psp2sgx_state.h"

static bool
prim_supported(enum mesa_prim prim)
{
   switch (prim) {
   case MESA_PRIM_POINTS:
   case MESA_PRIM_LINES:
   case MESA_PRIM_TRIANGLES:
   case MESA_PRIM_TRIANGLE_STRIP:
   case MESA_PRIM_TRIANGLE_FAN:
      return true;
   default:
      return false;
   }
}

/*
 * Lane `lane` of the border colour as a read of view v returns a texel (SGX_SA_TEX_BORDER):
 * st/mesa's colour (its base format's lanes filled, st_translate_color), the lanes the view's
 * format has no channel for as its unpacking fills them (R8's green 0, alpha 1) and as tex_key
 * fills those the hardware leaves undefined, the view's swizzle, then clamped to what the
 * channel holds: fixed point to its range, integers to their bits, floats as given (ES 3.2
 * 8.14.2; dEQP's sampleTextureBorder). A depth or stencil view's value is in red.
 */
static uint32_t
border_lane(const struct pipe_sampler_view *v, const struct psp2sgx_sampler_state *so,
            unsigned lane)
{
   const struct util_format_description *d = util_format_description(v->format);
   const struct psp2sgx_texture_format *tf =
      psp2sgx_texture_format(psp2sgx_view_format(psp2sgx_resource(v->texture), v->format));
   const unsigned ch = tf && tf->channels ? tf->channels : 4;
   const unsigned view[4] = { v->swizzle_r, v->swizzle_g, v->swizzle_b, v->swizzle_a };
   const bool zs = d->colorspace == UTIL_FORMAT_COLORSPACE_ZS;
   const bool is_int = util_format_is_pure_integer(v->format) ||
                       (zs && util_format_has_stencil(d) && !util_format_has_depth(d));
   const struct util_format_channel_description *c;
   unsigned sw = view[lane], idx;
   union { float f; uint32_t u; int32_t i; } r;

   if (sw <= PIPE_SWIZZLE_W && sw >= ch)
      sw = sw == PIPE_SWIZZLE_W ? PIPE_SWIZZLE_1 : PIPE_SWIZZLE_0;
   if (sw <= PIPE_SWIZZLE_W && !zs &&
       (d->swizzle[sw] == PIPE_SWIZZLE_0 || d->swizzle[sw] == PIPE_SWIZZLE_1))
      sw = d->swizzle[sw];
   if (sw == PIPE_SWIZZLE_0 || sw == PIPE_SWIZZLE_1) {
      r.u = sw == PIPE_SWIZZLE_1 ? (is_int ? 1u : fui(1.0f)) : 0u;
      return r.u;
   }
   assert(sw <= PIPE_SWIZZLE_W);
   idx = zs ? d->swizzle[is_int ? 1 : 0] : d->swizzle[sw];
   assert(idx <= PIPE_SWIZZLE_W);
   c = &d->channel[idx];
   r.u = so->border.ui[sw];
   if (is_int) {
      if (c->size < 32 && c->type == UTIL_FORMAT_TYPE_SIGNED)
         r.i = CLAMP(r.i, -(1 << (c->size - 1)), (1 << (c->size - 1)) - 1);
      else if (c->size < 32)
         r.u = MIN2(r.u, (1u << c->size) - 1);
   } else if (c->normalized) {
      r.f = CLAMP(r.f, c->type == UTIL_FORMAT_TYPE_SIGNED ? -1.0f : 0.0f, 1.0f);
   }
   return r.u;
}

/* The sampler units' part of a variant key: per unit the program reads,
 * the 3D sampler state, the view's swizzle over the format's channels, the
 * format's read and a shadow read's comparison (stage 0 vertex, 1 fragment) */
static void
tex_key(struct psp2sgx_context *ctx, const struct psp2sgx_program *prog, unsigned stage,
        struct sgx_key *key)
{
   u_foreach_bit(unit, prog->tex3d_units) {
      const struct psp2sgx_sampler_state *so = ctx->samplers[stage][unit];

      key->tex.tex3d[unit] = so ? so->tex3d : SGX_TEX3D_PRESENT;
      key->tex.tex3d_lod[unit] = so ? (uint8_t)(so->lod_lo | (15 - so->lod_hi) << 4) : 0;
   }
   u_foreach_bit(unit, prog->tex_units) {
      const struct pipe_sampler_view *v = ctx->views[stage][unit];
      const struct psp2sgx_sampler_state *so = ctx->samplers[stage][unit];

      /* a buffer: its texels loaded by the program (sgx_nir.c lower_buffer_tex) */
      if (v && v->texture->target == PIPE_BUFFER) {
         key->tex.buffer_fmt[unit] = (uint16_t)v->format;
         continue;
      }

      if (so && (so->tex3d & SGX_TEX3D_MIP_NEAREST))
         key->tex.mip_nearest |= (uint16_t)(1u << unit);
      /* a multisampled texture: a sample a read (sgx_nir.c lower_ms) */
      if (v && v->texture->nr_samples == 2)
         key->tex.ms2 |= (uint16_t)(1u << unit);
      if (v && v->texture->nr_samples == 4)
         key->tex.ms4 |= (uint16_t)(1u << unit);
      /* a cube the hardware's CUBE does not read: its faces as layers */
      if (v && v->target == PIPE_TEXTURE_CUBE && !psp2sgx_resource(v->texture)->twiddled &&
          !psp2sgx_resource(v->texture)->blocks)
         key->tex.cube_layers |= (uint16_t)(1u << unit);
      if (v && v->target == PIPE_TEXTURE_CUBE_ARRAY && psp2sgx_resource(v->texture)->twiddled)
         key->tex.cube_one |= (uint16_t)(1u << unit);
      /* a filtered, wrapped read of a non-power-of-two 2D texture or array,
       * a mipmapped read of a non-power-of-two 2D texture or array (the
       * hardware derives LOD from the floor power-of-two size), any wrapped
       * read of a strided view (the hardware's mirror clamp wraps the
       * others), or a read with a border (sgx_nir.c lower_npot_wrap) */
      if (v && so && (v->target == PIPE_TEXTURE_2D || v->target == PIPE_TEXTURE_2D_ARRAY)) {
         const unsigned bw = u_minify(v->texture->width0, v->u.tex.first_level);
         const unsigned bh = u_minify(v->texture->height0, v->u.tex.first_level);
         const bool npot_dim = !util_is_power_of_two_nonzero(bw) ||
                               !util_is_power_of_two_nonzero(bh);
         const bool has_mips =
            so->use_mips &&
            MIN2(v->u.tex.last_level, v->texture->last_level) > v->u.tex.first_level;
         const bool npot_mip = npot_dim && has_mips;

         if ((prog->txl_units & (1u << unit)) && !has_mips &&
             so->same_filter && !so->has_lod_bias && so->lod_lo == 0)
            key->tex.tex_no_mip |= (uint16_t)(1u << unit);

         if (npot_mip ||
             ((so->npot & (SGX_NPOT_S_REPEAT | SGX_NPOT_S_MIRROR | SGX_NPOT_T_REPEAT |
                           SGX_NPOT_T_MIRROR)) &&
              (psp2sgx_view_strided(v) ||
               (npot_dim && (so->npot & (SGX_NPOT_MAG_LINEAR | SGX_NPOT_MIN_LINEAR))))) ||
             ((so->npot & (SGX_NPOT_S_MIRROR_ONCE | SGX_NPOT_T_MIRROR_ONCE)) &&
              psp2sgx_view_strided(v)) ||
             (so->npot & (SGX_NPOT_S_BORDER | SGX_NPOT_T_BORDER))) {
            uint16_t npot = so->npot | (psp2sgx_view_strided(v) ? SGX_NPOT_STRIDED : 0);

            if (!has_mips)
               npot &= ~(SGX_NPOT_MIP_NEAREST | SGX_NPOT_MIP_LINEAR);
            /* When 0 < max_lod <= 0.5, lod_hi rounded to 0 (clamping mip level to 0),
             * so keep mag/min selection testing unclamped lambda <= 0.0 (Vulkan §15.6.3). */
            if (!so->max_lod_le_zero && so->lod_hi == 0)
               npot |= SGX_NPOT_MAX_LOD_POS;
            key->tex.npot_wrap[unit] = npot;
            key->tex.tex3d_lod[unit] = (uint8_t)(so->lod_lo | (15 - so->lod_hi) << 4);
         }
      }
   }
   u_foreach_bit(unit, prog->tex_units) {
      const struct pipe_sampler_view *v = ctx->views[stage][unit];
      const struct psp2sgx_texture_format *tf =
         v ? psp2sgx_texture_format(psp2sgx_view_format(psp2sgx_resource(v->texture),
                                                        v->format))
           : NULL;

      if (v) {
         /* the view's swizzle over the format's channels, the lanes the
          * format lacks 0 and alpha 1 */
         const unsigned ch = tf && tf->channels ? tf->channels : 4;
         const unsigned view[4] = { v->swizzle_r, v->swizzle_g, v->swizzle_b,
                                    v->swizzle_a };
         unsigned c, sw[4];
         bool identity = true;

         for (c = 0; c < 4; c++) {
            sw[c] = view[c];
            if (view[c] <= PIPE_SWIZZLE_W && view[c] >= ch)
               sw[c] = view[c] == PIPE_SWIZZLE_W ? PIPE_SWIZZLE_1 : PIPE_SWIZZLE_0;
            identity &= sw[c] == PIPE_SWIZZLE_X + c;
         }
         if (!identity)
            for (c = 0; c < 4; c++)
               key->tex.swizzle[unit][c] = (uint8_t)(sw[c] + 1);
         if (tf) {
            const enum pipe_format vf =
               psp2sgx_view_format(psp2sgx_resource(v->texture), v->format);
            key->tex.tex_kind[unit] = tf->kind;
            if (util_format_is_unorm(vf))
               key->tex.tex_unorm |= 1u << unit;
            if (identity && vf == PIPE_FORMAT_R8G8B8A8_UNORM &&
                !(prog->shadow_units & (1u << unit)) &&
                v->texture->nr_samples <= 1)
               key->tex.tex_raw_u8888 |= 1u << unit;
         }
      }
      if (prog->shadow_units & (1u << unit)) {
         /* a shadow read without a comparison is undefined (ES 3.0 3.8.16) */
         key->tex.compare[unit] = ctx->samplers[stage][unit] && ctx->samplers[stage][unit]->compare ?
                                 ctx->samplers[stage][unit]->compare : PIPE_FUNC_ALWAYS + 1;
         if (v && (v->format == PIPE_FORMAT_Z32_FLOAT ||
                   v->format == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT))
            key->tex.shadow_float = true;
      }
   }
}

static uint16_t
ubo_cpu_mask(const struct psp2sgx_context *ctx, unsigned stage, uint8_t ubo_slots)
{
   const unsigned limit = MIN2((unsigned)ubo_slots, (unsigned)SGX_MAX_UBOS);

   if (ctx->vk_ubo_cpu_mask_valid[stage]) {
      const uint16_t lim_mask = limit > 1 ? (uint16_t)(((1u << limit) - 1u) & ~1u) : 0u;
      return ctx->vk_ubo_cpu_mask[stage] & lim_mask;
   }
   uint16_t mask = 0;

   for (unsigned slot = 1; slot < limit; slot++) {
      const struct psp2sgx_constbuf *cb = &ctx->constbuf[stage][slot];

      if (cb->user) {
         mask |= 1u << slot;
         continue;
      }
      if (!cb->buffer)
         continue;
      struct psp2sgx_bo *bo = psp2sgx_resource(cb->buffer)->bo;
      if (bo->shared)
         continue;
      if (bo->gpu_written) {
         if (ctx->job && psp2sgx_job_uses_bo(ctx->job, bo, true))
            continue;
         if (!psp2sgx_bo_wait(bo, PSP2SGX_BO_WAIT_READ, 0))
            continue;
         bo->gpu_written = false;
      }
      bool aliased = false;
      for (unsigned st = 0; st < 2 && !aliased; st++) {
         for (unsigned i = 0; i < SGX_MAX_SSBOS; i++) {
            if (ctx->ssbo[st][i].buffer == cb->buffer) {
               aliased = true;
               break;
            }
         }
      }
      for (unsigned i = 0; i < ctx->num_so_targets && !aliased; i++) {
         if (ctx->so_targets[i] && ctx->so_targets[i]->buffer == cb->buffer)
            aliased = true;
      }
      if (!aliased)
         mask |= 1u << slot;
   }
   return mask;
}

static bool
fs_tint_is_unorm(struct psp2sgx_context *ctx)
{
   if (!ctx->fs || ctx->fs->tint_uniform_slot < 0)
      return false;
   const struct psp2sgx_constbuf *cb = &ctx->constbuf[1][0];
   const unsigned enc = (unsigned)ctx->fs->tint_uniform_slot;
   const bool splat = (enc & 0x1000u) != 0;
   const unsigned slot = enc & 0xffu;
   const unsigned comp = (enc >> 8) & 3u;
   const unsigned base = slot * 4u;
   const float *consts = NULL;
   unsigned num_consts = 0;

   if (cb->user) {
      consts = (const float *)((const char *)cb->user + cb->offset);
      num_consts = cb->size / 4u;
   } else if (cb->buffer) {
      struct psp2sgx_bo *bo = psp2sgx_resource(cb->buffer)->bo;
      if (bo->gpu_written)
         return false;
      char *map = psp2sgx_bo_map(bo);
      if (map) {
         consts = (const float *)(map + cb->offset);
         num_consts = cb->size / 4u;
      }
   }
   if (splat) {
      if (!consts || base + comp >= num_consts)
         return false;
      const float f = consts[base + comp];
      return f >= 0.0f && f <= 1.0f;
   }
   if (!consts || base + 4u > num_consts)
      return false;
   for (unsigned c = 0; c < 4u; c++) {
      const float f = consts[base + c];
      if (!(f >= 0.0f && f <= 1.0f))
         return false;
   }
   return true;
}

static void
vs_key(struct psp2sgx_context *ctx, struct sgx_key *key)
{
   unsigned i;

   memset(key, 0, offsetof(struct sgx_key, gxp_ubo_size));
   key->stage = SGX_STAGE_VERTEX;
   key->robust = ctx->robust;
   key->ubo_cpu_mask = ubo_cpu_mask(ctx, 0, ctx->vs->ubo_slots);
   for (i = 0; ctx->vtx && i < ctx->vtx->num; i++) {
      const struct util_format_description *desc =
         util_format_description(ctx->vtx->e[i].src_format);

      key->vs.attrib_components[i] = (uint8_t)desc->nr_channels;
      switch (ctx->vtx->e[i].src_format) {
      case PIPE_FORMAT_R10G10B10A2_SNORM:
         key->vs.attrib_signed |= 1u << i;
         FALLTHROUGH;
      case PIPE_FORMAT_R10G10B10A2_UNORM:
         key->vs.attrib_norm |= 1u << i;
         FALLTHROUGH;
      case PIPE_FORMAT_R10G10B10A2_USCALED:
         key->vs.attrib_1010102 |= 1u << i;
         key->vs.attrib_components[i] = 1;
         break;
      case PIPE_FORMAT_R10G10B10A2_SSCALED:
         key->vs.attrib_signed |= 1u << i;
         key->vs.attrib_1010102 |= 1u << i;
         key->vs.attrib_components[i] = 1;
         break;
      default:
         /* 8- and 16-bit channels: their words fetched, the channels taken apart by the
          * program (sgx_nir_unpack_attribs); attrib_components stays the channels */
         if (psp2sgx_vertex_unpacked(ctx->vtx->e[i].src_format)) {
            if (desc->channel[0].size == 8)
               key->vs.attrib_int8 |= 1u << i;
            else
               key->vs.attrib_int16 |= 1u << i;
            if (desc->channel[0].type == UTIL_FORMAT_TYPE_SIGNED)
               key->vs.attrib_signed |= 1u << i;
            if (desc->channel[0].type == UTIL_FORMAT_TYPE_FLOAT)
               key->vs.attrib_half |= 1u << i;
            else if (!desc->channel[0].pure_integer)
               key->vs.attrib_float |= 1u << i;
            if (desc->channel[0].normalized)
               key->vs.attrib_norm |= 1u << i;
            if (desc->swizzle[0] == PIPE_SWIZZLE_Z)
               key->vs.attrib_bgra |= 1u << i;
         }
         break;
      }
   }
   key->vs.flat_mask = ctx->fs ? ctx->fs->flat_mask : 0;
   key->vs.flat_scalar_mask = ctx->fs ? ctx->fs->flat_scalar_mask : 0;
   key->vs.compute = ctx->vs && ctx->vs->compute;
   key->vs.depth_clamp = ctx->rasterizer && ctx->rasterizer->base.depth_clamp;
   key->vs.clip_halfz = ctx->rasterizer && ctx->rasterizer->base.clip_halfz;
   tex_key(ctx, ctx->vs, 0, key);
}

/* The primitives whose last vertex's flat values the vertex program gives
 * every vertex (sgx_nir_provoking_flat_outputs): a list's, where IR0 is
 * the vertex's place and each place one primitive's (an indexed list's
 * corners listed in order, the program reading the indices) */
static uint8_t
flat_prim(const struct psp2sgx_context *ctx, const struct pipe_draw_info *info)
{
   if (!ctx->fs || !ctx->fs->flat_mask)
      return SGX_FLAT_NONE;
   switch (info->mode) {
   case MESA_PRIM_LINES:
      return SGX_FLAT_LINES;
   case MESA_PRIM_TRIANGLES:
      return SGX_FLAT_TRIANGLES;
   default:
      return SGX_FLAT_NONE;
   }
}

/* A blend factor that reads destination alpha reads 1 from a target
 * without alpha */
static unsigned
fix_dst_alpha(unsigned f, bool no_alpha)
{
   if (!no_alpha)
      return f;
   switch (f) {
   case PIPE_BLENDFACTOR_DST_ALPHA:
      return PIPE_BLENDFACTOR_ONE;
   case PIPE_BLENDFACTOR_INV_DST_ALPHA:
      return PIPE_BLENDFACTOR_ZERO;
   case PIPE_BLENDFACTOR_SRC_ALPHA_SATURATE:
      return PIPE_BLENDFACTOR_ZERO;
   default:
      return f;
   }
}

/* the units of `mask` whose stage `stage` image is a face of a twiddled cube, read in Morton
 * order (sgx_key fs.image_faces, vs.image_faces) */
static uint8_t
image_faces(const struct psp2sgx_context *ctx, unsigned stage, unsigned mask)
{
   uint8_t faces = 0;

   u_foreach_bit(i, mask) {
      const struct pipe_resource *r = i < SGX_MAX_VS_IMAGES ? ctx->images[stage][i].resource
                                                            : NULL;

      if (r && r->target != PIPE_BUFFER && psp2sgx_resource((struct pipe_resource *)r)->twiddled)
         faces |= 1u << i;
   }
   return faces;
}

static void
fs_key(struct psp2sgx_context *ctx, struct sgx_key *key)
{
   const struct pipe_rt_blend_state *rt = &ctx->blend->rt[0];
   const struct pipe_surface *cbuf = &ctx->framebuffer.cbufs[0];
   const struct psp2sgx_rt_format *fmt =
      cbuf->texture ? psp2sgx_rt_format(cbuf->format) : NULL;
   bool no_alpha = fmt && fmt->no_alpha;

   memset(key, 0, offsetof(struct sgx_key, gxp_ubo_size));
   key->stage = SGX_STAGE_FRAGMENT;
   key->robust = ctx->robust;
   key->ubo_cpu_mask = ubo_cpu_mask(ctx, 1, ctx->fs->ubo_slots);
   key->fs.tint_unorm = fs_tint_is_unorm(ctx);
   tex_key(ctx, ctx->fs, 1, key);
   u_foreach_bit(unit, ctx->fs->tex_units) {
      const struct pipe_sampler_view *v = ctx->views[1][unit];
      const struct psp2sgx_sampler_state *so = ctx->samplers[1][unit];

      if (v && so &&
          (v->target == PIPE_TEXTURE_2D || v->target == PIPE_TEXTURE_2D_ARRAY ||
           v->target == PIPE_TEXTURE_CUBE) &&
          v->texture->nr_samples <= 1 &&
          !(so->use_mips &&
            MIN2(v->u.tex.last_level, v->texture->last_level) > v->u.tex.first_level) &&
          so->same_filter && !so->has_lod_bias && so->lod_lo == 0)
         key->fs.nolod_tex_mask |= (uint16_t)(1u << unit);
   }
   key->fs.image_faces = image_faces(ctx, 1, ctx->fs->flat_images);
   u_foreach_bit(i, ctx->fs->formatless_images & BITFIELD_MASK(SGX_MAX_IMAGES))
      key->fs.image_fmt[i] = (uint16_t)ctx->images[1][i].format;
   /* BFCONTROL's bit 0 is set for triangles counter-clockwise in NDC, whichever way the
    * viewport turns y (unlike cull_mode's winding: gltest face:fbo and face:pb, DevKit omx6) */
   if (ctx->fs->reads_face)
      key->fs.face_swap = ctx->rasterizer->base.front_ccw;
   key->fs.clip_dist_mask = ctx->vs ? ctx->vs->clip_dist_mask : 0;
   key->fs.color_fmt = fmt && fmt->srgb ? SGX_COLOR_U8888_SRGB : SGX_COLOR_U8888;
   if (fmt && fmt->pbe && fmt->word) {
      key->fs.color_fmt = SGX_COLOR_WORD;
      key->fs.color_word = fmt->store;
   }
   for (unsigned i = 0; i < ctx->framebuffer.nr_cbufs && i < SGX_MAX_RTS; i++) {
      const struct pipe_surface *s = &ctx->framebuffer.cbufs[i];
      const struct psp2sgx_rt_format *f = s->texture ? psp2sgx_rt_format(s->format) : NULL;

      /* a texture keeping its samples: the program stores each (the PBE's plain emits keep
       * one word of a 4x pixel's four, the SGX hardware notes) */
      const bool kept = i == 0 && f && psp2sgx_resource(s->texture)->samples_kept;

      if (f)
         key->fs.rt[i] = i == 0 && f->pbe && !kept ? SGX_RT_PBE : f->store;
      if (kept)
         key->fs.rt_samples = (uint8_t)s->texture->nr_samples;
      if (f && f->srgb && i > 0)
         key->fs.rt_srgb |= 1u << i;
      if (f && util_format_is_pure_integer(s->format))
         key->fs.rt_int |= 1u << i;
      if (f && util_format_is_pure_sint(s->format))
         key->fs.rt_sint |= 1u << i;
      key->fs.rt_colormask[i] =
         ctx->blend->rt[ctx->blend->independent_blend_enable ? i : 0].colormask & 0xf;
      if (i > 0 && f) {
         const struct pipe_rt_blend_state *b =
            &ctx->blend->rt[ctx->blend->independent_blend_enable ? i : 0];

         if (b->blend_enable) {
            key->fs.rt_blend_enable |= 1u << i;
            key->fs.rt_blend[i].rgb_func = (uint8_t)b->rgb_func;
            key->fs.rt_blend[i].rgb_src = (uint8_t)fix_dst_alpha(b->rgb_src_factor, f->no_alpha);
            key->fs.rt_blend[i].rgb_dst = (uint8_t)fix_dst_alpha(b->rgb_dst_factor, f->no_alpha);
            key->fs.rt_blend[i].alpha_func = (uint8_t)b->alpha_func;
            key->fs.rt_blend[i].alpha_src =
               (uint8_t)fix_dst_alpha(b->alpha_src_factor, f->no_alpha);
            key->fs.rt_blend[i].alpha_dst =
               (uint8_t)fix_dst_alpha(b->alpha_dst_factor, f->no_alpha);
         }
      }
   }
   key->fs.colormask = rt->colormask & 0xf;
   if (no_alpha && (key->fs.colormask & 0x7) == 0x7)
      key->fs.colormask = 0xf;
   if (rt->blend_enable) {
      const uint8_t rgb_src = (uint8_t)fix_dst_alpha(rt->rgb_src_factor, no_alpha);
      const uint8_t rgb_dst = (uint8_t)fix_dst_alpha(rt->rgb_dst_factor, no_alpha);
      const uint8_t alpha_src = (uint8_t)fix_dst_alpha(rt->alpha_src_factor, no_alpha);
      const uint8_t alpha_dst = (uint8_t)fix_dst_alpha(rt->alpha_dst_factor, no_alpha);
      const bool noop_blend =
         rt->rgb_func == PIPE_BLEND_ADD &&
         rgb_src == PIPE_BLENDFACTOR_ONE && rgb_dst == PIPE_BLENDFACTOR_ZERO &&
         (no_alpha ||
          (rt->alpha_func == PIPE_BLEND_ADD &&
           alpha_src == PIPE_BLENDFACTOR_ONE && alpha_dst == PIPE_BLENDFACTOR_ZERO));
      if (!noop_blend) {
         key->fs.blend_enable = true;
         key->fs.rgb_func = (uint8_t)rt->rgb_func;
         key->fs.rgb_src = rgb_src;
         key->fs.rgb_dst = rgb_dst;
         key->fs.alpha_func = (uint8_t)rt->alpha_func;
         key->fs.alpha_src = alpha_src;
         key->fs.alpha_dst = alpha_dst;
      }
   }
   /* a translucent draw into a multisampled target blends per sample
    * (sgx_vec.cpp SampleBlend); the targets that take samples are the
    * PBE's U8888 ones (psp2sgx_screen.c) */
   const unsigned cbuf_ns = cbuf->texture ? MAX2(cbuf->nr_samples, cbuf->texture->nr_samples) : 0;
   if (fmt && fmt->pbe && !fmt->word && cbuf_ns > 1 && !key->fs.rt_samples &&
       (key->fs.blend_enable || key->fs.colormask != 0xf || ctx->fs->reads_target))
      key->fs.samples = (uint8_t)cbuf_ns;
   /* sample shading (glMinSampleShading over one sample, or a program reading a sample's
    * index, position or `sample` inputs) into a multisampled framebuffer: the program runs
    * per sample (sgx_vec.cpp SampleRate) */
   {
      const unsigned ns = cbuf->texture ? cbuf_ns :
                          ctx->framebuffer.zsbuf.texture ?
                          MAX2(ctx->framebuffer.zsbuf.nr_samples,
                               ctx->framebuffer.zsbuf.texture->nr_samples) :
                          ctx->framebuffer.samples;

      const unsigned drop = ns > 1 ? ~ctx->sample_mask & ((1u << ns) - 1) : 0;
      const bool a2c = ns > 1 && ctx->blend->alpha_to_coverage &&
                       cbuf->texture && !(key->fs.rt_int & 1u);
      /* a texture keeping its samples is stored at pixel rate, each covered sample, but
       * for a blend, a colour mask or a read of the target: each sample's own texel */
      const bool kept_per_sample = key->fs.rt_samples &&
                                   (key->fs.blend_enable || key->fs.colormask != 0xf ||
                                    ctx->fs->reads_target);

      key->fs.alpha_to_coverage = a2c;
      if (ns > 1 && (ctx->min_samples > 1 || ctx->fs->sample_shading ||
                     drop || a2c || kept_per_sample))
         key->fs.sample_rate = (uint8_t)ns;
      else if (ns > 1 && (ctx->fs->reads_sample_pos || ctx->fs->reads_sample_mask))
         key->fs.pos_samples = (uint8_t)ns;
      /* glSampleMask: no ISP state takes it, so a run per sample discards the cleared ones
       * (at pixel rate a texture keeping its samples leaves them out of its stores) */
      key->fs.sample_drop = (uint8_t)drop;
   }
   /* gl_Layer: the layer the render covers */
   if (ctx->fs->reads_layer && ctx->fb_layers > 1)
      key->fs.layer = (uint8_t)ctx->fb_layer;
}

/* The four state words of the texture at `unit`, its BO on the job; false
 * without a texture whose words can be made (the read would take address
 * 0: the draw is dropped) */
static bool
texture_state(struct psp2sgx_context *ctx, struct psp2sgx_job *job, unsigned stage,
              unsigned unit, uint32_t words[4], bool fetch)
{
   struct pipe_sampler_view *view = unit < SGX_MAX_SAMPLERS ? ctx->views[stage][unit] : NULL;

   if (!view || !view->texture) {
      memset(words, 0, 4 * sizeof(*words));
      mesa_loge_once("psp2sgx: texture unit %u read with nothing bound", unit);
      return false;
   }
   if (!psp2sgx_texture_words(view, fetch ? ctx->fetch_sampler : ctx->samplers[stage][unit],
                              words)) {
      memset(words, 0, 4 * sizeof(*words));
      mesa_loge_once("psp2sgx: texture unit %u: format %s or layout not supported", unit,
                     util_format_short_name(view->format));
      return false;
   }
   if (stage == 0)
      psp2sgx_job_add_bo_ta(job, psp2sgx_resource(view->texture)->bo, false);
   else
      psp2sgx_job_add_bo(job, psp2sgx_resource(view->texture)->bo, false);
   return true;
}

/* whether a fragment program samples a view of the texture */
static bool
samples_texture(struct psp2sgx_context *ctx,
                const struct pipe_resource *tex)
{
   if (!tex)
      return false;
   if (likely(ctx->zs_check_fs == ctx->fs && ctx->zs_check_tex == tex))
      return ctx->zs_sampled;
   bool sampled = false;
   u_foreach_bit(unit, ctx->fs->tex_units) {
      if (unit < SGX_MAX_SAMPLERS && ctx->views[1][unit] &&
          ctx->views[1][unit]->texture == tex) {
         sampled = true;
         break;
      }
   }
   ctx->zs_check_fs = ctx->fs;
   ctx->zs_check_tex = tex;
   ctx->zs_sampled = sampled;
   return sampled;
}

/* A 3D view's levels for its program (sgx_vec.cpp SliceRead), in the job's
 * data arena: per level from the view's first, the slice's word 1, its
 * first slice's page and the slice stride in pages; 0 when it cannot be */
static uint32_t
tex3d_table(struct psp2sgx_context *ctx, struct psp2sgx_job *job,
            struct pipe_sampler_view *view)
{
   struct psp2sgx_resource *rsc = psp2sgx_resource(view->texture);
   const unsigned first = view->u.tex.first_level;
   const unsigned last = MIN2(view->u.tex.last_level, rsc->base.last_level);
   uint32_t *table, va, words[4];
   unsigned i;

   if (rsc->base.target != PIPE_TEXTURE_3D || last < first)
      return 0;
   table = psp2sgx_job_alloc(job, false, (last - first + 1) * 16, 16, &va);
   if (!table)
      return 0;
   for (i = 0; i <= last - first; i++) {
      if (!psp2sgx_slice_words(view, first + i, words))
         return 0;
      table[4 * i] = words[1];
      table[4 * i + 1] = words[2] >> 12;
      table[4 * i + 2] = rsc->slice_size[first + i] >> 12;
      table[4 * i + 3] = 0;
   }
   return va;
}

/* A uniform block's address: its buffer, or a copy of a user buffer or of
 * zeros (nothing bound) in the job's data arena, 16 bytes past its end for a
 * load's four words; 0 when the arena is full.  The program's loads at
 * constant offsets read `reach` bytes unclamped (sgx_shader.ubo_reach): a
 * buffer whose resource ends before that is copied, zeros after the bound
 * range (reads past it are undefined, ES 3.0 2.12.6) */
static uint32_t
ubo_address(struct psp2sgx_context *ctx, struct psp2sgx_job *job,
            const struct psp2sgx_constbuf *cb, unsigned reach, unsigned stage)
{
   const unsigned size = MAX2(align(cb->size, 4), align(reach, 4));
   const char *from = cb->user ? (const char *)cb->user + cb->offset : NULL;
   uint32_t va;
   char *copy;

   if (cb->buffer) {
      struct psp2sgx_resource *rsc = psp2sgx_resource(cb->buffer);

      if (cb->offset + reach <= cb->buffer->width0) {
         if (stage == 0)
            psp2sgx_job_add_bo_ta(job, rsc->bo, false);
         else
            psp2sgx_job_add_bo(job, rsc->bo, false);
         return rsc->bo->gpu_va + cb->offset;
      }
      from = psp2sgx_bo_map(rsc->bo);
      if (!from)
         return 0;
      from += cb->offset;
   }
   copy = psp2sgx_job_alloc(job, false, size + 16, 16, &va);
   if (!copy)
      return 0;
   if (from) {
      const unsigned copy_bytes = MIN2(cb->size, size + 16);
      memcpy(copy, from, copy_bytes);
      if (copy_bytes < size + 16)
         memset((uint8_t *)copy + copy_bytes, 0, size + 16 - copy_bytes);
   } else {
      memset(copy, 0, size + 16);
   }
   return va;
}

/* Attribute a's stream as the vertex PDS fetches it: the address of vertex
 * `first` (instance `instance` for a divisor) and the stride; NULL for an
 * unbound attribute.  User arrays arrive uploaded (no user_vertex_buffers
 * cap) */
static struct psp2sgx_resource *
vertex_stream(const struct psp2sgx_context *ctx, unsigned a, uint32_t first,
              uint32_t instance, uint32_t *address, uint32_t *stride)
{
   const struct pipe_vertex_element *e;
   const struct pipe_vertex_buffer *vb;
   struct psp2sgx_resource *rsc;

   if (!ctx->vtx || a >= ctx->vtx->num)
      return NULL;
   e = &ctx->vtx->e[a];
   if (e->vertex_buffer_index >= ctx->num_vertex_buffers)
      return NULL;
   vb = &ctx->vertex_buffers[e->vertex_buffer_index];
   if (vb->is_user_buffer || !vb->buffer.resource)
      return NULL;
   rsc = psp2sgx_resource(vb->buffer.resource);
   *address = rsc->bo->gpu_va + vb->buffer_offset + e->src_offset +
              (e->instance_divisor ? instance : first) * e->src_stride;
   *stride = e->src_stride;
   return rsc;
}

static uint32_t
build_sa(struct psp2sgx_context *ctx, struct psp2sgx_job *job,
         const struct sgx_shader *sh, unsigned stage, const struct psp2sgx_draw *d,
         uint32_t index_address, bool *sa_fresh);

/* A vertex or fragment program's: with images, its uniforms and then the units' parameters
 * (the slots sgx_nir_lower_images gave them) as constant buffer 0, the images' buffers in
 * the job */
static ALWAYS_INLINE void
copy_sa_span(uint32_t *dst, const uint32_t *src, unsigned len)
{
   if (len == 2) {
      dst[0] = src[0];
      dst[1] = src[1];
   } else if (len == 4) {
#ifdef __ARM_NEON
      vst1q_u32(dst, vld1q_u32(src));
#else
      dst[0] = src[0];
      dst[1] = src[1];
      dst[2] = src[2];
      dst[3] = src[3];
#endif
   } else {
      unsigned k = 0;
#ifdef __ARM_NEON
      for (; k + 4 <= len; k += 4)
         vst1q_u32(dst + k, vld1q_u32(src + k));
#endif
      for (; k < len; k++)
         dst[k] = src[k];
   }
}

static bool __attribute__((noinline))
diff_sa_spans_slow(uint32_t *prev, const uint32_t *uconsts,
                   const struct sgx_sa_span *spans, unsigned nspans,
                   unsigned start_s, bool already_changed)
{
   bool changed = already_changed;
   for (unsigned s = start_s; s < nspans; s++) {
      uint32_t raw;
      memcpy(&raw, &spans[s], 4);
      const unsigned dst_off = raw & 0xffu;
      const unsigned len = (raw >> 8) & 0xffu;
      const unsigned src_off = raw >> 16;
      const uint32_t *src = uconsts + src_off;
      uint32_t *dst = prev + dst_off;

      if (changed) {
         copy_sa_span(dst, src, len);
         continue;
      }
      if (len == 2) {
         const uint32_t v0 = src[0], v1 = src[1];
         if (((v0 ^ dst[0]) | (v1 ^ dst[1])) != 0) {
            dst[0] = v0;
            dst[1] = v1;
            changed = true;
         }
      } else if (len == 4) {
         const uint32_t v0 = src[0], v1 = src[1], v2 = src[2], v3 = src[3];
         if (v0 != dst[0] || v1 != dst[1] || v2 != dst[2] || v3 != dst[3]) {
            dst[0] = v0;
            dst[1] = v1;
            dst[2] = v2;
            dst[3] = v3;
            changed = true;
         }
      } else {
         for (unsigned k = 0; k < len; k++) {
            if (src[k] != dst[k]) {
               dst[k] = src[k];
               for (k++; k < len; k++)
                  dst[k] = src[k];
               changed = true;
               break;
            }
         }
      }
   }
   return changed;
}

static uint32_t __attribute__((noinline))
build_sa_spans_fast(struct psp2sgx_context *ctx, struct psp2sgx_job *job,
                    const struct sgx_shader *sh, unsigned stage,
                    const uint32_t *uconsts, bool per_draw, bool *sa_fresh)
{
   STATIC_ASSERT((offsetof(struct psp2sgx_context, constbuf[0][0].size) & ~31u) ==
                 (offsetof(struct psp2sgx_context, dirty_sa[0]) & ~31u));
   STATIC_ASSERT(sizeof(struct sgx_sa_span) == 4 &&
                 offsetof(struct sgx_sa_span, dst) == 0 &&
                 offsetof(struct sgx_sa_span, len) == 1 &&
                 offsetof(struct sgx_sa_span, src) == 2);
   uint32_t *prev = job->last_sa_img[stage];
   const struct sgx_sa_span *spans = sh->sa_dyn_spans;
   const unsigned nspans = sh->num_sa_spans;
   bool changed = false;

   for (unsigned s = 0; s < nspans; s++) {
      uint32_t raw;
      memcpy(&raw, &spans[s], 4);
      const unsigned dst_off = raw & 0xffu;
      const unsigned len = (raw >> 8) & 0xffu;
      const unsigned src_off = raw >> 16;
      const uint32_t *src = uconsts + src_off;
      uint32_t *dst = prev + dst_off;

      if (unlikely(len != 2)) {
         changed = diff_sa_spans_slow(prev, uconsts, spans, nspans, s, false);
         break;
      }
      const uint32_t v0 = src[0], v1 = src[1];
      if (((v0 ^ dst[0]) | (v1 ^ dst[1])) != 0) {
         dst[0] = v0;
         dst[1] = v1;
         changed = true;
         for (s++; s < nspans; s++) {
            uint32_t raw2;
            memcpy(&raw2, &spans[s], 4);
            const unsigned len2 = (raw2 >> 8) & 0xffu;
            if (unlikely(len2 != 2)) {
               diff_sa_spans_slow(prev, uconsts, spans, nspans, s, true);
               break;
            }
            const uint32_t *src2 = uconsts + (raw2 >> 16);
            uint32_t *dst2 = prev + (raw2 & 0xffu);
            dst2[0] = src2[0];
            dst2[1] = src2[1];
         }
         break;
      }
   }

   if (!changed) {
      job->last_sa_sh[stage] = sh;
      if (!per_draw && !sh->num_images)
         ctx->dirty_sa[stage] = false;
      return job->last_sa_va[stage];
   }
   uint32_t va = 0;
   uint32_t *dst = psp2sgx_job_alloc(job, false, sh->num_sa * 4, 16, &va);
   if (!dst) {
      job->last_sa_va[stage] = 0;
      return 0;
   }
   *sa_fresh = true;
   const unsigned n = sh->num_sa;
   unsigned k = 0;
#ifdef __ARM_NEON
   for (; k + 4 <= n; k += 4)
      vst1q_u32(dst + k, vld1q_u32(prev + k));
#endif
   for (; k < n; k++)
      dst[k] = prev[k];
   job->last_sa_len[stage] = sh->num_sa;
   job->last_sa_va[stage] = va;
   job->last_sa_sh[stage] = sh;
   if (!per_draw && !sh->num_images)
      ctx->dirty_sa[stage] = false;
   return va;
}

static struct psp2sgx_bo * __attribute__((noinline))
ensure_scratch_bo(struct psp2sgx_context *ctx, uint32_t size)
{
   if (ctx->scratch_bo)
      psp2sgx_bo_unreference(&ctx->scratch_bo);
   ctx->scratch_bo = psp2sgx_bo_create(ctx->screen, size, PSP2SGX_BO_HEAP_GENERAL,
                                       "scratch");
   return ctx->scratch_bo;
}

static uint32_t __attribute__((noinline))
build_sa_images_slow(struct psp2sgx_context *ctx, struct psp2sgx_job *job,
                     const struct sgx_shader *sh, unsigned stage,
                     const struct psp2sgx_draw *d, uint32_t index_address,
                     bool *sa_fresh)
{
   const struct psp2sgx_constbuf cb = ctx->constbuf[stage][0];
   const unsigned words = (sh->image_slot + 2 * sh->num_images) * 4;
   uint32_t stack_u[64];
   uint32_t *u, va;
   bool heap_u = false;

   *sa_fresh = false;
   assert(sh->num_images <= (stage ? SGX_MAX_IMAGES : SGX_MAX_VS_IMAGES));
   if (words <= ARRAY_SIZE(stack_u)) {
      u = stack_u;
      memset(u, 0, words * sizeof(*u));
   } else {
      u = calloc(words, sizeof(*u));
      if (!u)
         return 0;
      heap_u = true;
   }
   if (cb.user) {
      memcpy(u, (const char *)cb.user + cb.offset, MIN2(cb.size, sh->image_slot * 16));
   } else if (cb.buffer) {
      const char *map = psp2sgx_bo_map(psp2sgx_resource(cb.buffer)->bo);

      if (map)
         memcpy(u, map + cb.offset, MIN2(cb.size, sh->image_slot * 16));
   }
   for (unsigned i = 0; i < sh->num_images; i++) {
      const struct pipe_image_view *v = &ctx->images[stage][i];

      psp2sgx_image_uniforms(v, &u[(sh->image_slot + 2 * i) * 4]);
      if (v->resource) {
         if (stage == 0)
            psp2sgx_job_add_bo_ta(job, psp2sgx_resource(v->resource)->bo, true);
         else
            psp2sgx_job_add_bo(job, psp2sgx_resource(v->resource)->bo, true);
      }
   }
   ctx->constbuf[stage][0] = (struct psp2sgx_constbuf){ .user = u, .size = words * 4 };
   va = build_sa(ctx, job, sh, stage, d, index_address, sa_fresh);
   ctx->constbuf[stage][0] = cb;
   if (heap_u)
      free(u);
   return va;
}

static inline uint32_t
build_sa_images(struct psp2sgx_context *ctx, struct psp2sgx_job *job,
                const struct sgx_shader *sh, unsigned stage, const struct psp2sgx_draw *d,
                uint32_t index_address, bool *sa_fresh)
{
   if (likely(!sh->num_images))
      return build_sa(ctx, job, sh, stage, d, index_address, sa_fresh);
   return build_sa_images_slow(ctx, job, sh, stage, d, index_address, sa_fresh);
}

/* The secondary attribute image of a program, in the job's data arena */
static uint32_t
build_sa(struct psp2sgx_context *ctx, struct psp2sgx_job *job,
         const struct sgx_shader *sh, unsigned stage, const struct psp2sgx_draw *d,
         uint32_t index_address, bool *sa_fresh)
{
   *sa_fresh = false;
   if (!sh->num_sa)
      return 0;
   const bool can_dedup = stage < 2 && sh->num_sa <= 128 && !sh->num_mem_tex;
   const bool per_draw = (stage == 0 && d->vs && d->vs->sa_per_draw) ||
                         (stage == 1 && d->fs && d->fs->sa_per_draw);
   const uint32_t last_va = can_dedup ? job->last_sa_va[stage] : 0;
   if (can_dedup && !per_draw && !ctx->dirty_sa[stage] && !sh->num_images &&
       last_va && job->last_sa_sh[stage] == sh &&
       job->last_sa_len[stage] == sh->num_sa)
      return last_va;
   const struct psp2sgx_constbuf *cb = &ctx->constbuf[stage][0];
   const float *consts = NULL;
   unsigned num_consts = 0;
   uint32_t va, uniforms_va, literals_va, texmem_va = 0, *img, *texmem = NULL;
   unsigned i;

   if (cb->user) {
      consts = (const float *)((const char *)cb->user + cb->offset);
      num_consts = cb->size / 4;
   } else if (cb->buffer) {
      struct psp2sgx_resource *rsc = psp2sgx_resource(cb->buffer);
      char *map = psp2sgx_bo_map(rsc->bo);

      if (map) {
         consts = (const float *)(map + cb->offset);
         num_consts = cb->size / 4;
      }
   }
   const bool fast_dyn = can_dedup && sh->sa_dyn_idx && sh->sa_template;
   const bool reuse_lit = fast_dyn && job->last_sa_sh[stage] == sh &&
                          job->last_sa_len[stage] == sh->num_sa &&
                          last_va != 0;
   uint32_t img_buf[128] __attribute__((aligned(16)));
   bool same = can_dedup && last_va &&
               job->last_sa_len[stage] == sh->num_sa &&
               (!fast_dyn || reuse_lit);
   bool in_place = false;
   if (can_dedup) {
      img = img_buf;
      va = 0;
      if (fast_dyn && !reuse_lit) {
         const uint32_t *tmpl = sh->sa_template;

         for (unsigned k = 0; k < sh->num_sa; k++)
            img_buf[k] = tmpl[k];
      }
   } else {
      img = psp2sgx_job_alloc(job, false, sh->num_sa * 4, 16, &va);
      if (!img)
         return 0;
      *sa_fresh = true;
   }
   if (fast_dyn && sh->sa_dyn_all_uniform) {
      const bool direct_consts = sh->sa_dyn_slot && sh->num_sa_dyn > 0 &&
                                 sh->max_sa_dyn_slot < num_consts && consts &&
                                 !((uintptr_t)consts & 3);
      if (reuse_lit) {
         uint32_t *prev = job->last_sa_img[stage];

         if (direct_consts && sh->sa_dyn_contig) {
            const uint32_t *uconsts = (const uint32_t *)consts + sh->sa_dyn_slot_base;
            uint32_t *p = prev + sh->sa_dyn_base;
            const unsigned n = sh->num_sa_dyn;

            for (unsigned iter = 0; iter < n; iter++) {
               const uint32_t val = uconsts[iter];

               if (val != p[iter]) {
                  same = false;
                  in_place = true;
                  p[iter] = val;
                  for (iter++; iter < n; iter++)
                     p[iter] = uconsts[iter];
                  break;
               }
            }
         } else if (direct_consts && sh->sa_dyn_spans) {
            return build_sa_spans_fast(ctx, job, sh, stage,
                                       (const uint32_t *)consts, per_draw,
                                       sa_fresh);
         } else if (direct_consts) {
            const uint32_t *uconsts = (const uint32_t *)consts;
            const uint32_t *slots = sh->sa_dyn_slot;

            for (unsigned iter = 0; iter < sh->num_sa_dyn; iter++) {
               const unsigned idx = sh->sa_dyn_idx[iter];
               const uint32_t val = uconsts[slots[iter]];

               if (val != prev[idx]) {
                  same = false;
                  in_place = true;
                  prev[idx] = val;
                  for (iter++; iter < sh->num_sa_dyn; iter++)
                     prev[sh->sa_dyn_idx[iter]] = uconsts[slots[iter]];
                  break;
               }
            }
         } else {
            for (unsigned iter = 0; iter < sh->num_sa_dyn; iter++) {
               i = sh->sa_dyn_idx[iter];
               const unsigned slot = sh->sa[i].value;
               uint32_t val = 0;

               if (slot < num_consts)
                  memcpy(&val, &consts[slot], 4);
               if (val != prev[i]) {
                  same = false;
                  in_place = true;
                  prev[i] = val;
                  for (iter++; iter < sh->num_sa_dyn; iter++) {
                     const unsigned j = sh->sa_dyn_idx[iter];
                     const unsigned s = sh->sa[j].value;
                     uint32_t v2 = 0;

                     if (s < num_consts)
                        memcpy(&v2, &consts[s], 4);
                     prev[j] = v2;
                  }
                  break;
               }
            }
         }
      } else if (direct_consts && sh->sa_dyn_contig) {
         const uint32_t *uconsts = (const uint32_t *)consts + sh->sa_dyn_slot_base;
         uint32_t *p = img_buf + sh->sa_dyn_base;

         for (unsigned iter = 0; iter < sh->num_sa_dyn; iter++)
            p[iter] = uconsts[iter];
      } else if (direct_consts && sh->sa_dyn_spans) {
         const uint32_t *uconsts = (const uint32_t *)consts;
         const struct sgx_sa_span *spans = sh->sa_dyn_spans;
         const unsigned nspans = sh->num_sa_spans;

         for (unsigned s = 0; s < nspans; s++)
            copy_sa_span(img_buf + spans[s].dst, uconsts + spans[s].src, spans[s].len);
      } else if (direct_consts) {
         const uint32_t *uconsts = (const uint32_t *)consts;
         const uint32_t *slots = sh->sa_dyn_slot;

         for (unsigned iter = 0; iter < sh->num_sa_dyn; iter++)
            img_buf[sh->sa_dyn_idx[iter]] = uconsts[slots[iter]];
      } else {
         for (unsigned iter = 0; iter < sh->num_sa_dyn; iter++) {
            i = sh->sa_dyn_idx[iter];
            const unsigned slot = sh->sa[i].value;
            uint32_t val = 0;

            if (slot < num_consts)
               memcpy(&val, &consts[slot], 4);
            img_buf[i] = val;
         }
      }
      goto finish_sa;
   }
   if (sh->num_mem_tex) {
      texmem = psp2sgx_job_alloc(job, false, sh->num_mem_tex * 4, 16, &texmem_va);
      if (!texmem)
         return 0;
   }
   uint32_t cached_tex_words[4];
   unsigned cached_tex_key = ~0u;
   STATIC_ASSERT(SGX_MAX_UBOS <= 32);
   const char *ubo_base[SGX_MAX_UBOS];
   unsigned ubo_avail[SGX_MAX_UBOS];
   uint32_t ubo_cached_mask = 0;
   uniforms_va = literals_va = 0;
   /* the textures' words in memory (SGX_SA_TEX_MEM's block) first, then the image, each word
    * as its kind's; when fast_dyn is set, skip immutable SGX_SA_LITERAL slots entirely */
   const unsigned loop_end = fast_dyn ? sh->num_sa_dyn : (sh->num_mem_tex + sh->num_sa);
   for (unsigned iter = 0; iter < loop_end; iter++) {
      i = fast_dyn ? sh->sa_dyn_idx[iter] : iter;
      const bool mem = !fast_dyn && i < sh->num_mem_tex;
      const struct sgx_sa_word *w = mem ? &sh->mem_tex[i] :
                                          &sh->sa[fast_dyn ? i : (i - sh->num_mem_tex)];
      union { float f; uint32_t u; } v = { .u = 0 };

      switch (w->kind) {
      case SGX_SA_UNIFORM:
         if (w->value < num_consts)
            v.f = consts[w->value];
         break;
      case SGX_SA_LITERAL:
         v.u = w->value;
         break;
      case SGX_SA_BLEND_COLOR:
         v.f = ctx->blend_color.color[w->value & 3];
         break;
      case SGX_SA_UBO_BASE:
         v.u = ubo_address(ctx, job, &ctx->constbuf[stage][w->value], sh->ubo_reach[w->value],
                           stage);
         if (!v.u)
            return 0;
         v.u -= 4;
         break;
      case SGX_SA_UBO_WORD: {
         const unsigned slot = w->value >> 12;
         const unsigned byte_off = (w->value & 0xfffu) << 2;

         if (slot < SGX_MAX_UBOS) {
            if (!(ubo_cached_mask & (1u << slot))) {
               const struct psp2sgx_constbuf *ucb = &ctx->constbuf[stage][slot];

               ubo_base[slot] = NULL;
               ubo_avail[slot] = 0;
               if (ucb->user) {
                  ubo_base[slot] = (const char *)ucb->user + ucb->offset;
                  ubo_avail[slot] = ucb->size;
               } else if (ucb->buffer) {
                  char *map = psp2sgx_bo_map(psp2sgx_resource(ucb->buffer)->bo);

                  if (map && ucb->offset < ucb->buffer->width0) {
                     ubo_base[slot] = map + ucb->offset;
                     ubo_avail[slot] = MIN2(ucb->size, ucb->buffer->width0 - ucb->offset);
                  }
               }
               ubo_cached_mask |= (1u << slot);
            }
            if (ubo_base[slot] && byte_off + 4u <= ubo_avail[slot])
               memcpy(&v.u, ubo_base[slot] + byte_off, 4);
         }
         break;
      }
      case SGX_SA_UNIFORM_U8888: {
         const bool splat = (w->value & 0x1000u) != 0;
         const unsigned base = (w->value & 0xffu) * 4u;
         uint32_t packed = 0;

         if (splat) {
            const unsigned comp = (w->value >> 8) & 3u;
            float f = (base + comp < num_consts) ? consts[base + comp] : 0.0f;

            if (!(f > 0.0f))
               f = 0.0f;
            else if (f > 1.0f)
               f = 1.0f;
            packed = (uint32_t)(f * 255.0f + 0.5f) * 0x01010101u;
         } else {
            for (unsigned c = 0; c < 4u; c++) {
               float f = (base + c < num_consts) ? consts[base + c] : 0.0f;

               if (!(f > 0.0f))
                  f = 0.0f;
               else if (f > 1.0f)
                  f = 1.0f;
               packed |= (uint32_t)(f * 255.0f + 0.5f) << (8u * c);
            }
         }
         v.u = packed;
         break;
      }
      case SGX_SA_UNIFORM_F16: {
         const unsigned base = (w->value >> 1) * 4u + (w->value & 1u) * 2u;
         const float f0 = (base < num_consts) ? consts[base] : 0.0f;
         const float f1 = (base + 1u < num_consts) ? consts[base + 1u] : 0.0f;
         v.u = (uint32_t)_mesa_float_to_half(f0) |
               ((uint32_t)_mesa_float_to_half(f1) << 16);
         break;
      }
      case SGX_SA_UBO_F16: {
         const unsigned slot = w->value >> 12;
         const unsigned byte_off = (w->value & 0xfffu) << 2;
         float f0 = 0.0f, f1 = 0.0f;

         if (slot < SGX_MAX_UBOS) {
            if (!(ubo_cached_mask & (1u << slot))) {
               const struct psp2sgx_constbuf *ucb = &ctx->constbuf[stage][slot];

               ubo_base[slot] = NULL;
               ubo_avail[slot] = 0;
               if (ucb->user) {
                  ubo_base[slot] = (const char *)ucb->user + ucb->offset;
                  ubo_avail[slot] = ucb->size;
               } else if (ucb->buffer) {
                  char *map = psp2sgx_bo_map(psp2sgx_resource(ucb->buffer)->bo);

                  if (map && ucb->offset < ucb->buffer->width0) {
                     ubo_base[slot] = map + ucb->offset;
                     ubo_avail[slot] = MIN2(ucb->size, ucb->buffer->width0 - ucb->offset);
                  }
               }
               ubo_cached_mask |= (1u << slot);
            }
            if (ubo_base[slot]) {
               if (byte_off + 4u <= ubo_avail[slot])
                  memcpy(&f0, ubo_base[slot] + byte_off, 4);
               if (byte_off + 8u <= ubo_avail[slot])
                  memcpy(&f1, ubo_base[slot] + byte_off + 4u, 4);
            }
         }
         v.u = (uint32_t)_mesa_float_to_half(f0) |
               ((uint32_t)_mesa_float_to_half(f1) << 16);
         break;
      }
      case SGX_SA_SCRATCH: {
         /* every instance's scratch, and a load's three words past the last */
         const uint32_t size = sh->scratch_bytes * SGX_SCRATCH_INSTANCES * SGX_SCRATCH_PIPES + 16;

         if (unlikely(!ctx->scratch_bo || ctx->scratch_bo->size < size)) {
            if (!ensure_scratch_bo(ctx, size))
               return 0;
         }
         if (stage == 0)
            psp2sgx_job_add_bo_ta(job, ctx->scratch_bo, true);
         else
            psp2sgx_job_add_bo(job, ctx->scratch_bo, true);
         /* its base, the LOCAL offset words of lanes 0-3 (the stride, 4 x (lane + 1):
          * usse_ir.cpp SpillQuad), a pipe's bytes */
         v.u = w->value == 0 ? ctx->scratch_bo->gpu_va :
               w->value <= 4 ? sh->scratch_bytes << 16 | 4 * w->value :
                               sh->scratch_bytes * SGX_SCRATCH_INSTANCES;
         break;
      }
      case SGX_SA_SSBO: {
         /* a storage block: its address, less one word for a load, or its size */
         const struct pipe_shader_buffer *sb = &ctx->ssbo[stage][w->value >> 2];
         struct psp2sgx_resource *rsc;

         if ((w->value >> 2) >= SGX_MAX_SSBOS) {
            /* a buffer texture's (SGX_TBO_BLOCK): its view's, the size in texels */
            const struct pipe_sampler_view *bv =
               ctx->views[stage][(w->value >> 2) - SGX_MAX_SSBOS];

            if (!bv || bv->texture->target != PIPE_BUFFER)
               return 0;
            rsc = psp2sgx_resource(bv->texture);
            if (stage == 0)
               psp2sgx_job_add_bo_ta(job, rsc->bo, false);
            else
               psp2sgx_job_add_bo(job, rsc->bo, false);
            v.u = rsc->bo->gpu_va + bv->u.buf.offset;
            if ((w->value & 3) == 1)
               v.u -= 4;
            else if ((w->value & 3) == 2)
               v.u = bv->u.buf.size / util_format_get_blocksize(bv->format);
            break;
         }

         if (!sb->buffer)
            return 0;
         rsc = psp2sgx_resource(sb->buffer);
         if (stage == 0)
            psp2sgx_job_add_bo_ta(job, rsc->bo, true);
         else
            psp2sgx_job_add_bo(job, rsc->bo, true);
         v.u = rsc->bo->gpu_va + sb->buffer_offset;
         if ((w->value & 3) == 1)
            v.u -= 4;
         else if ((w->value & 3) == 2)
            v.u = sb->buffer_size;
         break;
      }
      case SGX_SA_UBO_LIMIT: {
         /* the last word a load may start at: it fetches four (the
          * buffers have 16 bytes past their ends, psp2sgx_resource.c) */
         const unsigned size = ctx->constbuf[stage][w->value].size & ~3u;

         v.u = size >= 4 ? (size - 4) : 0;
         break;
      }
      case SGX_SA_XFB: {
         const unsigned b = w->value >> 2;
         struct pipe_stream_output_target *t =
            b < ctx->num_so_targets ? ctx->so_targets[b] : NULL;

         switch (w->value & 3) {
         case 0:
            v.u = t ? psp2sgx_resource(t->buffer)->bo->gpu_va + t->buffer_offset +
                      ((struct psp2sgx_so_target *)t)->filled : 0;
            break;
         case 1:
            v.u = ctx->vs->xfb_stride[b];
            break;
         case 2:
            v.u = ctx->xfb_vertices;
            break;
         default:
            v.u = ctx->xfb_limit;
            break;
         }
         break;
      }
      case SGX_SA_FIRST_VERTEX:
         v.u = d->first;
         break;
      case SGX_SA_FIRST_INSTANCE:
         v.u = d->first_instance;
         break;
      case SGX_SA_GS_PRIMS:
         v.u = d->gs_prims;
         break;
      case SGX_SA_ATTRIB: {
         /* a per-vertex stream the program loads itself (flat values of
          * the last vertex): the PDS's fetch address and stride */
         uint32_t address, stride;
         struct psp2sgx_resource *rsc =
            vertex_stream(ctx, w->value >> 1, d->first, 0, &address, &stride);

         if (!rsc)
            return 0;
         psp2sgx_job_add_bo_ta(job, rsc->bo, false);
         v.u = w->value & 1 ? stride : address - 4;
         break;
      }
      case SGX_SA_INDEX:
         /* the indices an indexed flat variant reads (the VDM reads the
          * sequential list) */
         if (!index_address)
            return 0;
         v.u = index_address - 4;
         break;
      case SGX_SA_UNIFORM_BASE:
         /* the program loads the slots the secondary attributes did not
          * take: constant buffer 0 copied once a draw, as far as its loads
          * reach (zeros past the buffer) */
         if (!uniforms_va) {
            const unsigned words = sh->uniform_mem_slots * 4;
            void *copy = psp2sgx_job_alloc(job, false, words * 4, 16, &uniforms_va);

            if (!copy)
               return 0;
            const unsigned copy_bytes = consts ? MIN2(num_consts, words) * 4 : 0;
            if (copy_bytes)
               memcpy(copy, consts, copy_bytes);
            if (copy_bytes < words * 4)
               memset((uint8_t *)copy + copy_bytes, 0, words * 4 - copy_bytes);
         }
         v.u = uniforms_va - 4;
         break;
      case SGX_SA_LITERAL_BASE:
         /* the literals the secondary attributes did not hold, four
          * words each; cached per job per stage */
         if (!literals_va) {
            const unsigned sidx = stage ? 1u : 0u;
            if (job->lit_sh[sidx] == sh && job->lit_va[sidx]) {
               literals_va = job->lit_va[sidx];
            } else {
               void *table = psp2sgx_job_alloc(job, false, sh->num_mem_literals * 16, 16,
                                               &literals_va);

               if (!table)
                  return 0;
               memcpy(table, sh->mem_literals, sh->num_mem_literals * 16);
               job->lit_sh[sidx] = sh;
               job->lit_va[sidx] = literals_va;
            }
         }
         v.u = literals_va - 4;
         break;
      case SGX_SA_TEX_MEM:
         v.u = texmem_va - 4;
         break;
      case SGX_SA_SAMPLER: {
         const unsigned unit = (w->value & ~SGX_SA_FETCH) >> 2;
         const bool fetch = (w->value & SGX_SA_FETCH) != 0;
         const unsigned tkey = (unit << 1) | (fetch ? 1u : 0u);

         if (cached_tex_key != tkey) {
            if (!texture_state(ctx, job, stage, unit, cached_tex_words, fetch))
               return 0;
            cached_tex_key = tkey;
         }
         v.u = cached_tex_words[w->value & 3];
         break;
      }
      case SGX_SA_RT: {
         /* a target the program stores: its level's address, row stride
          * and second plane; written by the job */
         const unsigned rt = w->value >> 2;
         const struct pipe_surface *surf = &ctx->framebuffer.cbufs[rt];
         struct psp2sgx_resource *rsc;

         if (rt >= ctx->framebuffer.nr_cbufs || !surf->texture)
            return 0;
         rsc = psp2sgx_resource(surf->texture);
         if (rsc->twiddled)
            return 0;
         psp2sgx_job_add_bo(job, rsc->bo, true);
         v.u = (w->value & 3) == 0 ?
               psp2sgx_resource_address(rsc, surf->level, surf->first_layer +
                                        (surf->last_layer > surf->first_layer ? ctx->fb_layer : 0)) :
               (w->value & 3) == 1 ? rsc->stride[surf->level] : rsc->plane_size;
         if (ctx->screen->debug & PSP2SGX_DEBUG_BO)
            mesa_logi("psp2sgx: target %u word %u: 0x%08x (BO at 0x%08x, %u bytes, %ux%u)", rt,
                      w->value & 3, v.u, rsc->bo->gpu_va, (unsigned)rsc->bo->size,
                      surf->texture->width0, surf->texture->height0);
         break;
      }
      case SGX_SA_TEX_PLANE: {
         /* the same words but for the address: the second plane's */
         const unsigned unit = (w->value & ~SGX_SA_FETCH) >> 2;
         const bool fetch = (w->value & SGX_SA_FETCH) != 0;
         const unsigned tkey = (unit << 1) | (fetch ? 1u : 0u);
         struct pipe_sampler_view *view = unit < SGX_MAX_SAMPLERS ? ctx->views[stage][unit] : NULL;

         if (!view || psp2sgx_resource(view->texture)->planes != 2)
            return 0;
         if (cached_tex_key != tkey) {
            if (!texture_state(ctx, job, stage, unit, cached_tex_words, fetch))
               return 0;
            cached_tex_key = tkey;
         }
         v.u = cached_tex_words[w->value & 3];
         if ((w->value & 3) == 2)
            v.u += psp2sgx_resource(view->texture)->plane_size;
         break;
      }
      case SGX_SA_TEX_BORDER: {
         const unsigned unit = w->value >> 2;

         assert(unit < SGX_MAX_SAMPLERS && ctx->views[stage][unit] && ctx->samplers[stage][unit]);
         v.u = border_lane(ctx->views[stage][unit], ctx->samplers[stage][unit], w->value & 3);
         break;
      }
      case SGX_SA_TEX_BIAS: {
         const unsigned unit = w->value >> 2;
         const struct psp2sgx_sampler_state *so =
            unit < SGX_MAX_SAMPLERS ? ctx->samplers[stage][unit] : NULL;

         v.f = ((w->value & 3) == 0 && so) ? so->lod_bias : 0.0f;
         break;
      }
      case SGX_SA_TEX_SIZE: {
         const unsigned unit = w->value >> 2;
         struct pipe_sampler_view *view = unit < SGX_MAX_SAMPLERS ? ctx->views[stage][unit] : NULL;
         const struct pipe_resource *t = view ? view->texture : NULL;
         const unsigned first = view ? view->u.tex.first_level : 0;

         if (!t) {
            v.u = 0;
            break;
         }
         /* a multisampled texture's view holds its samples as texels (sgx_nir.c lower_ms
          * divides by the grid) */
         unsigned tw = u_minify(t->width0, first), th = u_minify(t->height0, first);

         if (t->nr_samples > 1)
            psp2sgx_resource_texels(psp2sgx_resource(view->texture), &tw, &th);
         switch (w->value & 3) {
         case 0:
            v.u = tw;
            break;
         case 1:
            v.u = th;
            break;
         case 2:
            /* a cube array's cubes (sgx_nir.c lower_cube_layers), by the view's target:
             * Vulkan's cube array views are of 2D array images */
            v.u = t->target == PIPE_TEXTURE_3D ? u_minify(t->depth0, first) :
                  view->target == PIPE_TEXTURE_2D_ARRAY ?
                  view->u.tex.last_layer - view->u.tex.first_layer + 1 :
                  view->target == PIPE_TEXTURE_CUBE_ARRAY ?
                  (view->u.tex.last_layer - view->u.tex.first_layer + 1) / 6 : 1;
            break;
         default:
            v.u = MIN2(view->u.tex.last_level, t->last_level) - first + 1;
            break;
         }
         break;
      }
      case SGX_SA_TEX_3D: {
         const unsigned unit = w->value >> 2;
         const unsigned tkey = unit << 1;
         struct pipe_sampler_view *view = unit < SGX_MAX_SAMPLERS ? ctx->views[stage][unit] : NULL;

         if (cached_tex_key != tkey) {
            if (!texture_state(ctx, job, stage, unit, cached_tex_words, false))
               return 0;
            cached_tex_key = tkey;
         }
         if (!view || !view->texture) {
            v.u = 0;
            break;
         }
         switch (w->value & 3) {
         case 0: {
            const uint32_t table = tex3d_table(ctx, job, view);

            if (!table)
               return 0;
            v.u = table - 4;
            break;
         }
         case 1:
         case 2:
            v.u = psp2sgx_slice_word0(ctx->samplers[stage][unit], (w->value & 3) == 2);
            break;
         default:
            /* 3D slices are single-level 2D images; strip LODMIN (bits 27:26). */
            v.u = cached_tex_words[3] & ~(3u << 26);
            break;
         }
         break;
      }
      case SGX_SA_TEX_ARRAY: {
         const unsigned unit = w->value >> 2;
         const unsigned tkey = unit << 1;
         struct pipe_sampler_view *view = unit < SGX_MAX_SAMPLERS ? ctx->views[stage][unit] : NULL;

         if (cached_tex_key != tkey) {
            if (!texture_state(ctx, job, stage, unit, cached_tex_words, false))
               return 0;
            cached_tex_key = tkey;
         }
         if (!view || !view->texture) {
            v.u = 0;
            break;
         }
         switch (w->value & 3) {
         case 0:
            v.f = (float)(view->u.tex.last_layer - view->u.tex.first_layer);
            break;
         case 1:
            v.u = psp2sgx_resource(view->texture)->face_size >> 12;
            break;
         case 2:
            v.u = cached_tex_words[2] >> 12;
            break;
         default:
            v.u = cached_tex_words[2] & 0xfff;
            break;
         }
         if (ctx->screen->debug & PSP2SGX_DEBUG_BO)
            mesa_logi("psp2sgx: unit %u array word %u: 0x%08x (layers %u-%u, %u samples)", unit,
                      w->value & 3, v.u, view->u.tex.first_layer, view->u.tex.last_layer,
                      view->texture->nr_samples);
         break;
      }
      }
      if (mem) {
         texmem[i] = v.u;
      } else if (reuse_lit) {
         if (same) {
            if (v.u != job->last_sa_img[stage][i]) {
               const uint32_t *prev = job->last_sa_img[stage];

               same = false;
               for (unsigned k = 0; k < sh->num_sa; k++)
                  img_buf[k] = prev[k];
               img[i] = v.u;
            }
         } else {
            img[i] = v.u;
         }
      } else {
         const unsigned idx = fast_dyn ? i : (i - sh->num_mem_tex);

         img[idx] = v.u;
         if (same && v.u != job->last_sa_img[stage][idx])
            same = false;
      }
   }
finish_sa:
   if (can_dedup) {
      if (same) {
         job->last_sa_sh[stage] = sh;
         if (!per_draw && !sh->num_images)
            ctx->dirty_sa[stage] = false;
         return last_va;
      }
      uint32_t *dst = psp2sgx_job_alloc(job, false, sh->num_sa * 4, 16, &va);
      if (!dst) {
         if (in_place)
            job->last_sa_va[stage] = 0;
         return 0;
      }
      *sa_fresh = true;
      const uint32_t *src = in_place ? job->last_sa_img[stage] : img_buf;
      const unsigned n = sh->num_sa;
      unsigned k = 0;
#ifdef __ARM_NEON
      for (; k + 4 <= n; k += 4)
         vst1q_u32(dst + k, vld1q_u32(src + k));
#endif
      for (; k < n; k++)
         dst[k] = src[k];
      if (!in_place) {
         uint32_t *last = job->last_sa_img[stage];
         k = 0;
#ifdef __ARM_NEON
         for (; k + 4 <= n; k += 4)
            vst1q_u32(last + k, vld1q_u32(img_buf + k));
#endif
         for (; k < n; k++)
            last[k] = img_buf[k];
      }
      job->last_sa_len[stage] = sh->num_sa;
      job->last_sa_va[stage] = va;
      job->last_sa_sh[stage] = sh;
      if (!per_draw && !sh->num_images)
         ctx->dirty_sa[stage] = false;
   }
   return va;
}

/* 0 .. count - 1 for the VDM: the context's sequential list, past its
 * length read in blocks the VDM offsets (seq_blocks).  A fan's blocks would
 * offset its centre: a fan that long is refused. */
static bool __attribute__((noinline))
sequential_indices(struct psp2sgx_context *ctx, struct psp2sgx_job *job, uint32_t count,
                   struct psp2sgx_draw *d)
{
   unsigned i;

   if (count > PSP2SGX_SEQ_INDICES && d->prim == MESA_PRIM_TRIANGLE_FAN) {
      mesa_loge_once("psp2sgx: a triangle fan of %u vertices (at most %u)", count,
                     PSP2SGX_SEQ_INDICES);
      return false;
   }
   if (!ctx->seq_bo) {
      uint16_t *seq;

      ctx->seq_bo = psp2sgx_bo_create(ctx->screen,
                                      PSP2SGX_SEQ_INDICES * 2 + PSP2SGX_INDEX_FETCH_SLACK,
                                      PSP2SGX_BO_HEAP_GENERAL, "sequential indices");
      seq = ctx->seq_bo ? psp2sgx_bo_map(ctx->seq_bo) : NULL;
      if (!seq) {
         if (ctx->seq_bo)
            psp2sgx_bo_unreference(&ctx->seq_bo);
         return false;
      }
      for (i = 0; i < PSP2SGX_SEQ_INDICES; i++)
         seq[i] = (uint16_t)i;
   }
   d->index_address = ctx->seq_bo->gpu_va;
   d->index_size = 2;
   d->seq_blocks = count > PSP2SGX_SEQ_INDICES;
   psp2sgx_job_add_bo(job, ctx->seq_bo, false);
   return true;
}

/*
 * The draw's index list.  The VDM reads 16- and 32-bit indices in place at
 * their own alignment (the SGX hardware notes) and needs no index range:
 * the vertex PDS takes all of IR0 with 32-bit indices (psp2sgx_render.c),
 * and the bias is in the fetch addresses and gl_VertexID's base
 * (prepare_fetch, d->first).  8-bit and user indices are copied as they
 * are; a non-indexed draw reads the context's sequential list.
 */
static bool
prepare_indices(struct psp2sgx_context *ctx, struct psp2sgx_job *job,
                const struct pipe_draw_info *info,
                const struct pipe_draw_start_count_bias *draw,
                struct psp2sgx_draw *d)
{
   const unsigned index_size = info->index_size;
   const void *src = NULL;
   void *dst;
   uint32_t va;
   unsigned i;

   if (!index_size)
      return sequential_indices(ctx, job, draw->count, d);

   /* the index offset is part of draw->start */
   if (info->has_user_indices) {
      src = (const char *)info->index.user + draw->start * index_size;
   } else {
      struct psp2sgx_resource *rsc = psp2sgx_resource(info->index.resource);

      if (index_size >= 2) {
         /* read in place: the GPU never writes an index buffer, and a map
          * through transfer_map flushed the job this draw is being built
          * into when an earlier draw had used the same indices (hwui's
          * quads all do) */
         d->index_address = rsc->bo->gpu_va + draw->start * index_size;
         d->index_size = (uint8_t)index_size;
         psp2sgx_job_add_bo_ta(job, rsc->bo, false);
         return true;
      }
      src = psp2sgx_bo_map(rsc->bo);
      if (!src)
         return false;
      src = (const char *)src + draw->start;
   }

   /* a copy in the job's arena, 8-bit indices widened to 16 */
   d->index_size = index_size == 4 ? 4 : 2;
   dst = psp2sgx_job_alloc(job, false,
                           draw->count * d->index_size + PSP2SGX_INDEX_FETCH_SLACK, 16, &va);
   if (!dst)
      return false;
   if (index_size == 1) {
#ifdef __ARM_NEON
      const uint8_t *s8 = (const uint8_t *)src;
      uint16_t *d16 = (uint16_t *)dst;
      for (i = 0; i + 8 <= draw->count; i += 8)
         vst1q_u16(d16 + i, vmovl_u8(vld1_u8(s8 + i)));
      for (; i < draw->count; i++)
         d16[i] = s8[i];
#else
      for (i = 0; i < draw->count; i++)
         ((uint16_t *)dst)[i] = ((const uint8_t *)src)[i];
#endif
   } else {
      memcpy(dst, src, (size_t)draw->count * index_size);
   }
   d->index_address = va;
   return true;
}

/*
 * instance / n in the vertex PDS, which has no divide: the high half of
 * IR1L x magic, magic = 65536 / n rounded up.  Exact for an instance i
 * while i x (magic x n - 65536) < 65536: for every instance when n is a
 * power of two, checked against the draw's count otherwise.
 */
static bool
divisor_magic(struct psp2sgx_fetch *f, uint32_t instances)
{
   const uint32_t magic = (65536 + f->divisor - 1) / f->divisor;

   if ((uint64_t)(instances - 1) * (magic * f->divisor - 65536) >= 65536)
      return false;
   f->magic = (uint16_t)magic;
   return true;
}

/* The most instances divisor_magic is exact for: an indirect draw's bound (its patch
 * draws nothing past it) */
static uint32_t
divisor_instances(struct psp2sgx_fetch *f)
{
   const uint32_t magic = (65536 + f->divisor - 1) / f->divisor;
   const uint32_t err = magic * f->divisor - 65536;

   f->magic = (uint16_t)magic;
   return err ? MIN2(65535 / err + 1, 0x10000) : 0x10000;
}

static bool
prepare_fetch(struct psp2sgx_context *ctx, struct psp2sgx_job *job,
              const struct pipe_draw_info *info,
              const struct pipe_draw_start_count_bias *draw,
              struct psp2sgx_draw *d)
{
   const struct sgx_shader *vs = d->vs->shader;
   /* base + (index + bias) x stride in 32 bits, as the PDS adds: an
    * indexed draw's bias moves its per-vertex fetches */
   const uint32_t first = info->index_size ? (uint32_t)draw->index_bias : draw->start;

   d->num_fetch = 0;
   if (!ctx->vtx || !ctx->vtx->num)
      return true;
   const uint32_t mask = vs->attribs_read & ((1u << ctx->vtx->num) - 1u);
   struct psp2sgx_bo *last_bo = NULL;
   u_foreach_bit(a, mask) {
      const struct pipe_vertex_element *e;
      struct psp2sgx_resource *rsc;
      struct psp2sgx_fetch *f;
      uint32_t address, stride;

      e = &ctx->vtx->e[a];
      rsc = vertex_stream(ctx, a, first, info->start_instance, &address, &stride);
      if (!rsc)
         return false;
      f = &d->fetch[d->num_fetch++];
      f->address = address;
      f->stride = stride;
      f->divisor = e->instance_divisor;
      f->magic = 0;
      /* an indirect draw's instances are not known: its patch draws no more than the
       * divisor is exact for */
      if (f->divisor > 1 && d->indirect)
         d->max_instances = MIN2(d->max_instances, divisor_instances(f));
      else if (f->divisor > 1 && !divisor_magic(f, d->instances))
         return false;
      /* the vertices a non-indexed indirect draw can read (its list blocks) */
      if (d->indirect && !info->index_size && !f->divisor && stride)
         d->max_vertices = MIN2(d->max_vertices,
                                (rsc->bo->size - (address - rsc->bo->gpu_va)) / stride + 1);
      f->pa = vs->attrib_pa[a];
      /* an 8- or 16-bit format's whole words, the program taking its channels apart (the DMA
       * reads at any byte address; the up to 3 bytes past the element are in the buffer's
       * PSP2SGX_INDEX_FETCH_SLACK); strip trailing unused 32-bit words the VS never reads */
      uint8_t words = ctx->vtx->words[a];
      if (vs->attrib_words_read[a] > 0 && vs->attrib_words_read[a] < words)
         words = vs->attrib_words_read[a];
      f->words = words;
      if (rsc->bo != last_bo) {
         psp2sgx_job_add_bo_ta(job, rsc->bo, false);
         last_bo = rsc->bo;
      }
   }
   return true;
}

static bool
link_varyings(struct psp2sgx_context *ctx, struct psp2sgx_draw *d,
              uint8_t *out_map)
{
   const struct sgx_shader *vs = d->vs->shader, *fs = d->fs->shader;
   uint8_t map[SGX_MAX_VARYINGS];
   unsigned k, j;

   if (ctx && ctx->last_link_valid &&
       ctx->last_link_vs == d->vs && ctx->last_link_fs == d->fs) {
      d->fs_link = ctx->last_link_map;
      d->fs_link_gen = ctx->last_link_gen;
      return true;
   }
   for (k = 0; k < fs->num_varyings; k++) {
      if (fs->varyings[k].slot == VARYING_SLOT_POS) {
         map[k] = PSP2SGX_LINK_POSITION;
         continue;
      }
      for (j = 0; j < vs->num_varyings; j++)
         if (vs->varyings[j].slot == fs->varyings[k].slot)
            break;
      if (j == vs->num_varyings) {
         mesa_loge_once("psp2sgx: fragment input %s has no vertex output",
                        gl_varying_slot_name_for_stage(
                           (gl_varying_slot)fs->varyings[k].slot,
                           MESA_SHADER_FRAGMENT));
         return false;
      }
      /* the iterator's dimensions are the coordinate set's (both the
       * varying's type) */
      if (vs->varyings[j].components != fs->varyings[k].components) {
         mesa_loge_once("psp2sgx: varying %s is %u words out of the vertex program, "
                        "%u into the fragment program",
                        gl_varying_slot_name_for_stage(
                           (gl_varying_slot)fs->varyings[k].slot, MESA_SHADER_FRAGMENT),
                        vs->varyings[j].components, fs->varyings[k].components);
         return false;
      }
      map[k] = (uint8_t)j;
   }
   if (ctx) {
      ctx->last_link_vs = d->vs;
      ctx->last_link_fs = d->fs;
      if (fs->num_varyings)
         memcpy(ctx->last_link_map, map, fs->num_varyings);
      if (++ctx->last_link_gen == 0)
         ctx->last_link_gen = 1;
      ctx->last_link_valid = true;
      d->fs_link = ctx->last_link_map;
      d->fs_link_gen = ctx->last_link_gen;
   } else {
      if (fs->num_varyings)
         memcpy(out_map, map, fs->num_varyings);
      d->fs_link = out_map;
      d->fs_link_gen = 0;
   }
   return true;
}

/*
 * The rectangle a draw may write, x0 y0 x1 y1 in pixels: the viewport (GL
 * clips x and y there; the TA clips at a guard band 1.5 times its half
 * extent, the SGX hardware notes), the scissor's, within the target.
 * Returns whether it is smaller than the target.
 */
static bool
clip_rect(struct psp2sgx_context *ctx, const struct psp2sgx_job *job, uint16_t r[4])
{
   if (!ctx->clip_dirty && ctx->cached_clip_w == job->width &&
       ctx->cached_clip_h == job->height) {
      memcpy(r, ctx->cached_clip_r, sizeof(ctx->cached_clip_r));
      return ctx->cached_clip_scissor;
   }
   const struct pipe_scissor_state *s = &ctx->scissor;
   long x0 = ctx->viewport_rect[0], y0 = ctx->viewport_rect[1];
   long x1 = ctx->viewport_rect[2], y1 = ctx->viewport_rect[3];

   if (ctx->rasterizer->base.scissor) {
      x0 = MAX2(x0, (long)s->minx);
      y0 = MAX2(y0, (long)s->miny);
      x1 = MIN2(x1, (long)s->maxx);
      y1 = MIN2(y1, (long)s->maxy);
   }
   if (ctx->clear_rect) {
      x0 = MAX2(x0, (long)ctx->clear_rect->minx);
      y0 = MAX2(y0, (long)ctx->clear_rect->miny);
      x1 = MIN2(x1, (long)ctx->clear_rect->maxx);
      y1 = MIN2(y1, (long)ctx->clear_rect->maxy);
   }
   x0 = CLAMP(x0, 0, (long)job->width);
   x1 = CLAMP(x1, x0, (long)job->width);
   y0 = CLAMP(y0, 0, (long)job->height);
   y1 = CLAMP(y1, y0, (long)job->height);
   r[0] = (uint16_t)x0;
   r[1] = (uint16_t)y0;
   r[2] = (uint16_t)x1;
   r[3] = (uint16_t)y1;
   const bool partial = x0 || y0 || x1 != (long)job->width || y1 != (long)job->height;
   memcpy(ctx->cached_clip_r, r, sizeof(ctx->cached_clip_r));
   ctx->cached_clip_w = job->width;
   ctx->cached_clip_h = job->height;
   ctx->cached_clip_scissor = partial;
   ctx->clip_dirty = false;
   return partial;
}

/* ISP C's operations, in libgxm's order (the SGX hardware notes) */
static uint32_t
stencil_op(unsigned op)
{
   switch (op) {
   case PIPE_STENCIL_OP_INCR_WRAP: return 6;
   case PIPE_STENCIL_OP_DECR_WRAP: return 7;
   case PIPE_STENCIL_OP_INVERT: return 5;
   default: return op;           /* KEEP, ZERO, REPLACE, INCR, DECR: 0-4 */
   }
}

static inline uint32_t
fui_bits(float f)
{
   uint32_t u;
   memcpy(&u, &f, sizeof(u));
   return u;
}

static void
raster_state(struct psp2sgx_context *ctx, struct psp2sgx_draw *d)
{
   struct psp2sgx_job *job = ctx->job;
   struct psp2sgx_raster_state *cr = &ctx->cached_raster;

   if (likely(!ctx->raster_dirty && cr->valid &&
              cr->w == job->width && cr->h == job->height)) {
      d->raster = cr;
      return;
   }
   const struct pipe_rasterizer_state *rs = &ctx->rasterizer->base;
   const struct pipe_depth_stencil_alpha_state *zsa = ctx->zsa;
   unsigned i;

   cr->valid = true;
   cr->w = job->width;
   cr->h = job->height;
   cr->front_ccw = rs->front_ccw;
   assert(rs->fill_front == rs->fill_back && rs->fill_front != PIPE_POLYGON_MODE_FILL_RECTANGLE);
   cr->tri_obj = rs->fill_front == PIPE_POLYGON_MODE_LINE ? PSP2SGX_TRI_LINE :
                 rs->fill_front == PIPE_POLYGON_MODE_POINT ? PSP2SGX_TRI_POINT : 0;
   cr->cull_front = (rs->cull_face & PIPE_FACE_FRONT) != 0;
   cr->cull_back = (rs->cull_face & PIPE_FACE_BACK) != 0;
   if (cr->cull_front == cr->cull_back) {
      cr->cull_tri = 0;
   } else {
      const bool cull_ccw = cr->cull_back ? !cr->front_ccw : cr->front_ccw;
      cr->cull_tri = cull_ccw ? 2u : 1u;
   }
   cr->depth_test = ctx->framebuffer.zsbuf.texture && zsa && zsa->depth_enabled;
   cr->depth_write = cr->depth_test && zsa->depth_writemask;
   cr->depth_func = cr->depth_test ? (uint8_t)zsa->depth_func : PIPE_FUNC_ALWAYS;
   {
      uint16_t r[4];

      /* region clip on the clip rectangle's tiles (scissor_mask the rest) */
      cr->scissor = clip_rect(ctx, job, r);
      if (cr->scissor) {
         if (r[2] <= r[0] || r[3] <= r[1]) {
            cr->scissor_empty = true;
            cr->clip0 = 0;
            cr->clip1 = 0;
         } else {
            const unsigned l = r[0] / 32;
            const unsigned t = r[1] / 32;
            const unsigned rr = r[2] ? (r[2] - 1) / 32 : 0;
            const unsigned bt = r[3] ? (r[3] - 1) / 32 : 0;
            cr->scissor_empty = false;
            cr->clip0 = 2u << 30 | (l & 0xff) << 16 | (rr & 0xff);
            cr->clip1 = (t & 0xff) << 16 | (bt & 0xff);
         }
      } else {
         const unsigned tx = DIV_ROUND_UP(job->width, 32);
         const unsigned ty = DIV_ROUND_UP(job->height, 32);
         cr->scissor_empty = false;
         cr->clip0 = 2u << 30 | ((tx - 1) & 0xff);
         cr->clip1 = (ty - 1) & 0xff;
      }
   }
   for (i = 0; i < 3; i++) {
      cr->vp_s[i] = fui_bits(ctx->viewport.scale[i]);
      cr->vp_t[i] = fui_bits(ctx->viewport.translate[i]);
   }
   cr->stencil = zsa && zsa->stencil[0].enabled && ctx->zs_has_stencil;
   if (cr->stencil) {
      /* GL's back faces are the hardware's back words when culling them
       * takes cull mode 2 (psp2sgx_render.c), the front words otherwise */
      const bool back_is_back = !cr->front_ccw;

      for (i = 0; i < 2; i++) {
         unsigned face = (back_is_back ? i : !i) && zsa->stencil[1].enabled;
         const struct pipe_stencil_state *s = &zsa->stencil[face];

         cr->stencil_c[i] = (uint32_t)s->func << 25 | stencil_op(s->fail_op) << 22 |
                            stencil_op(s->zfail_op) << 19 | stencil_op(s->zpass_op) << 16 |
                            (uint32_t)s->valuemask << 8 | s->writemask;
         cr->stencil_ref[i] = ctx->stencil_ref.ref_value[face];
      }
      cr->stencil_two = cr->stencil_c[0] != cr->stencil_c[1] ||
                        cr->stencil_ref[0] != cr->stencil_ref[1];
   } else {
      cr->stencil_two = false;
   }
   if (++ctx->raster_gen == 0)
      ctx->raster_gen = 1;
   cr->gen = ctx->raster_gen;
   ctx->raster_dirty = false;
   d->raster = cr;
}

/*
 * A mask update over rectangles (x0, y0, x1, y1 in pixels, corners on pixel
 * edges): their samples' mask set or cleared (PSP2SGX_MASK_*), nothing
 * shaded.
 */
static bool
mask_draw(struct psp2sgx_context *ctx, struct psp2sgx_job *job, uint8_t op,
          const uint16_t (*rects)[4], unsigned n)
{
   struct psp2sgx_draw d;
   struct sgx_key key;
   uint32_t va, iva;
   float *v;
   uint16_t *idx;
   unsigned i, k;

   uint8_t mask_fs_link[SGX_MAX_VARYINGS];
   memset(&d, 0, sizeof(d));
   memset(&key, 0, sizeof(key));
   key.stage = SGX_STAGE_VERTEX;
   key.vs.attrib_components[0] = 2;
   d.vs = psp2sgx_get_variant(ctx, (struct psp2sgx_program *)ctx->mask_vs, &key);
   memset(&key, 0, sizeof(key));
   key.stage = SGX_STAGE_FRAGMENT;
   key.fs.color_fmt = SGX_COLOR_U8888;
   d.fs = psp2sgx_get_variant(ctx, (struct psp2sgx_program *)ctx->mask_fs, &key);
   if (!d.vs || !d.vs->shader || !d.fs || !d.fs->shader ||
       !link_varyings(NULL, &d, mask_fs_link))
      return false;
   v = psp2sgx_job_alloc(job, false, n * 6 * 2 * 4, 16, &va);
   idx = psp2sgx_job_alloc(job, false, n * 6 * 2, 16, &iva);
   if (!v || !idx)
      return false;
   for (i = 0; i < n; i++) {
      const float l = 2.0f * rects[i][0] / job->width - 1.0f;
      const float t = 2.0f * rects[i][1] / job->height - 1.0f;
      const float r = 2.0f * rects[i][2] / job->width - 1.0f;
      const float b = 2.0f * rects[i][3] / job->height - 1.0f;
      const float corner[6][2] = { { l, t }, { r, t }, { l, b }, { r, t }, { r, b }, { l, b } };

      for (k = 0; k < 6; k++) {
         v[(i * 6 + k) * 2] = corner[k][0];
         v[(i * 6 + k) * 2 + 1] = corner[k][1];
      }
   }
   for (i = 0; i < n * 6; i++)
      idx[i] = (uint16_t)i;
   d.prim = MESA_PRIM_TRIANGLES;
   d.count = n * 6;
   d.instances = 1;
   d.index_address = iva;
   d.index_size = 2;
   d.fetch[0].address = va;
   d.fetch[0].stride = 8;
   d.fetch[0].pa = 0;
   d.fetch[0].words = 2;
   d.num_fetch = 1;
   d.vs_sa_address = build_sa(ctx, job, d.vs->shader, 0, &d, 0, &d.vs_sa_fresh);
   d.fs_sa_address = build_sa_images(ctx, job, d.fs->shader, 1, &d, 0, &d.fs_sa_fresh);
   struct psp2sgx_raster_state mask_raster;
   memset(&mask_raster, 0, sizeof(mask_raster));
   mask_raster.depth_func = PIPE_FUNC_ALWAYS;
   mask_raster.clip0 = 2u << 30 | ((DIV_ROUND_UP(job->width, 32) - 1) & 0xff);
   mask_raster.clip1 = (DIV_ROUND_UP(job->height, 32) - 1) & 0xff;
   /* the whole target, pixel rows down as the region clip's tiles */
   mask_raster.vp_s[0] = mask_raster.vp_t[0] = fui_bits(job->width / 2.0f);
   mask_raster.vp_s[1] = mask_raster.vp_t[1] = fui_bits(job->height / 2.0f);
   mask_raster.vp_s[2] = mask_raster.vp_t[2] = fui_bits(0.5f);
   d.raster = &mask_raster;
   d.mask_update = op;
   return psp2sgx_job_draw(job, &d);
}

/*
 * The exact clip rectangle (clip_rect: the viewport and the scissor). Region
 * clip keeps a draw inside the tiles the rectangle touches; in the edge tiles
 * the ISP's mask rejects every sample outside it
 * (the SGX hardware notes, as another driver for this GPU does it): before
 * a draw whose rectangle is off the tile grid, a mask update sets the mask
 * again where an earlier rectangle cleared it, and another clears it in the
 * new rectangle's margin. A render starts with the mask set (ISP_BGOBJ).
 */
static bool
scissor_mask(struct psp2sgx_context *ctx, struct psp2sgx_job *job)
{
   uint16_t r[4];
   const bool part = clip_rect(ctx, job, r);
   const uint16_t x0 = r[0], y0 = r[1], x1 = r[2], y1 = r[3];
   const bool want = part && x1 > x0 && y1 > y0 &&
                     ((x0 & 31) || (y0 & 31) || ((x1 & 31) && x1 != job->width) ||
                      ((y1 & 31) && y1 != job->height));

   if (want == job->mask_active &&
       (!want || (job->mask_rect[0] == x0 && job->mask_rect[1] == y0 &&
                  job->mask_rect[2] == x1 && job->mask_rect[3] == y1)))
      return true;
   if (job->mask_dirty) {
      if (!mask_draw(ctx, job, PSP2SGX_MASK_SET, &job->mask_tiles, 1))
         return false;
      job->mask_dirty = false;
   }
   job->mask_active = want;
   if (want) {
      const uint16_t bx0 = x0 & ~31u, by0 = y0 & ~31u;
      const uint16_t bx1 = (uint16_t)MIN2((x1 + 31u) & ~31u, job->width);
      const uint16_t by1 = (uint16_t)MIN2((y1 + 31u) & ~31u, job->height);
      uint16_t margin[4][4];
      unsigned n = 0;

#define MARGIN(a, b, c, e) \
      do { \
         if ((a) < (c) && (b) < (e)) { \
            margin[n][0] = (a); margin[n][1] = (b); \
            margin[n][2] = (c); margin[n][3] = (e); \
            n++; \
         } \
      } while (0)
      MARGIN(bx0, by0, bx1, y0);
      MARGIN(bx0, y1, bx1, by1);
      MARGIN(bx0, y0, x0, y1);
      MARGIN(x1, y0, bx1, y1);
#undef MARGIN
      if (!mask_draw(ctx, job, PSP2SGX_MASK_CLEAR, margin, n))
         return false;
      job->mask_rect[0] = x0;
      job->mask_rect[1] = y0;
      job->mask_rect[2] = x1;
      job->mask_rect[3] = y1;
      job->mask_tiles[0] = bx0;
      job->mask_tiles[1] = by0;
      job->mask_tiles[2] = bx1;
      job->mask_tiles[3] = by1;
      job->mask_dirty = true;
   }
   return true;
}

/* An indirect draw's list blocks: an indexed draw's one list of up to 2^22 indices; a
 * non-indexed draw's blocks of the sequential list as psp2sgx_job_draw splits a long
 * draw (whole triangles, a strip's two places again), each with its first place as the
 * index offset */
static void
indirect_block(bool indexed, enum mesa_prim prim, unsigned *size, unsigned *step)
{
   if (indexed || prim == MESA_PRIM_TRIANGLE_FAN) {
      *size = *step = indexed ? 0x3fffff : PSP2SGX_SEQ_INDICES;
   } else if (prim == MESA_PRIM_TRIANGLES) {
      *size = *step = PSP2SGX_SEQ_INDICES - PSP2SGX_SEQ_INDICES % 3;
   } else {
      *size = PSP2SGX_SEQ_INDICES;
      *step = prim == MESA_PRIM_TRIANGLE_STRIP ? *size - 2 : *size;
   }
}

/* As many blocks as the vertex streams can feed (a count past them reads past their
 * buffers), at most 64 (the 22 bits of a list's indices); a fan's one. A geometry draw's
 * list is its corners, which the variant numbers: as many as 22 bits hold */
static unsigned
indirect_blocks(const struct pipe_draw_info *info, const struct psp2sgx_draw *d, bool gs)
{
   const bool indexed = info->index_size && !gs;
   const unsigned most = gs ? 0x3fffff : d->max_vertices;
   unsigned size, step;

   indirect_block(indexed, d->prim, &size, &step);
   if (indexed || d->prim == MESA_PRIM_TRIANGLE_FAN || most <= size)
      return 1;
   return MIN2(DIV_ROUND_UP(most - size, step) + 1, 64);
}

/* An input mode's primitives from its count (u_decomposed_prims_for_vertices): (count - a) / d,
 * none under the mode's least count (gs_draw) */
static void
prims_for_count(enum mesa_prim mode, uint32_t *a, uint32_t *d, uint32_t *least)
{
   static const uint8_t ad[][2] = {
      [MESA_PRIM_POINTS] = { 0, 1 },
      [MESA_PRIM_LINES] = { 0, 2 },
      [MESA_PRIM_LINE_LOOP] = { 0, 1 },
      [MESA_PRIM_LINE_STRIP] = { 1, 1 },
      [MESA_PRIM_TRIANGLES] = { 0, 3 },
      [MESA_PRIM_TRIANGLE_STRIP] = { 2, 1 },
      [MESA_PRIM_TRIANGLE_FAN] = { 2, 1 },
      [MESA_PRIM_LINES_ADJACENCY] = { 0, 4 },
      [MESA_PRIM_LINE_STRIP_ADJACENCY] = { 3, 1 },
      [MESA_PRIM_TRIANGLES_ADJACENCY] = { 0, 6 },
      [MESA_PRIM_TRIANGLE_STRIP_ADJACENCY] = { 4, 2 },
   };

   assert(mode < ARRAY_SIZE(ad) && ad[mode][1]);
   *a = ad[mode][0];
   *d = ad[mode][1];
   *least = u_prim_vertex_count(mode)->min;
   assert(*least >= *a);
}

/* An indirect draw's index list from its numbers in GPU memory (psp2sgx_indirect_patch): the
 * count trimmed to whole primitives as u_trim_pipe_prim does (a list's divisor, a strip's
 * least count), nothing drawn past what one list holds. A geometry draw's count becomes its
 * corners (`corners` a primitive), and its variant's first vertex, index address (flat_indices,
 * the indices it reads) and attribute streams take the draw's first vertex or index and base */
static bool
indirect_patch(struct psp2sgx_context *ctx, struct psp2sgx_job *job,
               const struct pipe_draw_info *info,
               const struct pipe_draw_indirect_info *indirect, const struct psp2sgx_draw *d,
               const struct psp2sgx_indirect_words *w, uint32_t corners, uint32_t flat_indices)
{
   struct psp2sgx_bo *bo = psp2sgx_resource(indirect->buffer)->bo;
   const bool indexed = info->index_size && !corners;
   unsigned k = 1, least = 1, size, step;
   uint32_t u[4 * (6 + PSP2SGX_PATCH_SA_WORDS)];

   switch (d->prim) {
   case MESA_PRIM_LINES:
      k = least = 2;
      break;
   case MESA_PRIM_TRIANGLES:
      k = least = 3;
      break;
   case MESA_PRIM_TRIANGLE_STRIP:
   case MESA_PRIM_TRIANGLE_FAN:
      least = 3;
      break;
   default:
      break;
   }
   indirect_block(indexed, d->prim, &size, &step);
   u[0] = bo->gpu_va + indirect->offset;
   u[1] = w->va;
   u[2] = k;
   u[3] = least;
   u[4] = w->list[0];
   u[5] = w->list[1];
   u[6] = w->list[2];
   u[7] = w->blocks;
   u[8] = w->list[4];
   u[9] = w->list[5];
   u[10] = w->state[0];
   u[11] = w->state[1];
   u[12] = indexed ? 1 : 0;
   u[13] = d->index_size == 4 ? 2 : 1;
   u[14] = size;
   u[15] = step;
   u[16] = d->max_instances;
   u[17] = corners;
   u[18] = u[19] = 0;
   u[20] = d->vs_sa_address;
   u[21] = u[22] = u[23] = 0;
   if (corners)
      prims_for_count(info->mode, &u[18], &u[19], &u[21]);

   /* a geometry variant's words, each its value for a first vertex or index of 0, the
    * multiplier, and the number it takes (an indexed draw's base vertex: 1; its input
    * primitives: 2); the rest write the first word again */
   const struct sgx_shader *sh = d->vs->shader;
   uint32_t *e = &u[24];
   unsigned n = 0;

   for (unsigned i = 0; corners && i < sh->num_sa; i++) {
      const struct sgx_sa_word *sa = &sh->sa[i];
      uint32_t base = 0, mul, which;

      if (sa->kind == SGX_SA_FIRST_VERTEX) {
         mul = 1;
         which = info->index_size ? 1 : 0;
      } else if (sa->kind == SGX_SA_INDEX) {
         /* the application's indices as the variant reads them (8-bit ones copied as
          * 16), not the corners' list */
         assert(flat_indices);
         base = flat_indices - 4;
         mul = info->index_size == 4 ? 4 : 2;
         which = 0;
      } else if (sa->kind == SGX_SA_ATTRIB && !(sa->value & 1)) {
         struct psp2sgx_resource *rsc =
            vertex_stream(ctx, sa->value >> 1, d->first, 0, &base, &mul);

         assert(rsc && d->first == 0);
         base -= 4;
         which = info->index_size ? 1 : 0;
      } else if (sa->kind == SGX_SA_GS_PRIMS) {
         mul = 1;
         which = 2;
      } else {
         continue;
      }
      assert(n < PSP2SGX_PATCH_SA_WORDS);
      e[4 * n + 0] = i;
      e[4 * n + 1] = base;
      e[4 * n + 2] = mul;
      e[4 * n + 3] = which;
      n++;
   }
   if (!n)
      return psp2sgx_indirect_patch(ctx, u, bo, w->bo, NULL);
   for (unsigned i = n; i < PSP2SGX_PATCH_SA_WORDS; i++)
      memcpy(&e[4 * i], &e[0], 4 * sizeof(*e));
   return psp2sgx_indirect_patch(ctx, u, bo, w->bo,
                                 psp2sgx_job_data_chunk(job, d->vs_sa_address));
}

/*
 * A robust context's draw (ARB_robust_buffer_access_behavior: a vertex past a buffer reads
 * values from within it, nothing faults): the vertices the per-vertex attributes the vertex
 * program reads hold; a draw whose indices (with the bias) or vertices go past them, or whose
 * indices past its index buffer, is drawn again from a list of its indices clamped to them
 * (restarts kept), as many as the index buffer holds. A per-instance attribute past its
 * buffer drops the draw. Returns whether it drew the draw.
 */
static bool
robust_draw(struct psp2sgx_context *ctx, const struct pipe_draw_info *info,
            unsigned drawid_offset, const struct pipe_draw_start_count_bias *draw)
{
   const struct psp2sgx_program *vs = ctx->vs;
   uint64_t limit = UINT64_MAX;
   unsigned count = draw->count;

   if (!vs || !ctx->vtx)
      return false;
   u_foreach_bit(a, vs->attribs & BITFIELD_MASK(ctx->vtx->num)) {
      const struct pipe_vertex_element *e = &ctx->vtx->e[a];
      const struct pipe_vertex_buffer *vb = e->vertex_buffer_index < ctx->num_vertex_buffers ?
                                            &ctx->vertex_buffers[e->vertex_buffer_index] : NULL;
      uint64_t need, n;

      if (!vb || vb->is_user_buffer || !vb->buffer.resource || !e->src_stride)
         continue;
      need = (uint64_t)vb->buffer_offset + e->src_offset +
             util_format_get_blocksize(e->src_format);
      n = vb->buffer.resource->width0 < need ? 0 :
          (vb->buffer.resource->width0 - need) / e->src_stride + 1;
      if (e->instance_divisor) {
         if ((uint64_t)(info->start_instance + MAX2(info->instance_count, 1) - 1) /
             e->instance_divisor >= n) {
            mesa_loge_once("psp2sgx: a robust context's instanced attribute past its buffer: "
                           "draw dropped");
            return true;
         }
         continue;
      }
      limit = MIN2(limit, n);
   }
   if (info->index_size && !info->has_user_indices) {
      const unsigned held = info->index.resource->width0 / info->index_size;

      count = draw->start >= held ? 0 : MIN2(count, held - draw->start);
   }
   if (limit == UINT64_MAX && count == draw->count)
      return false;
   if (!limit || !count)
      return true;              /* no vertex to read: nothing drawn */
   if (!info->index_size && (uint64_t)draw->start + count <= limit)
      return false;

   struct pipe_transfer *transfer = NULL;
   const void *src = NULL;
   const uint32_t restart = info->index_size == 1 ? 0xff : info->index_size == 2 ? 0xffff :
                            info->restart_index;
   uint32_t *idx;
   bool out = count != draw->count;

   if (info->index_size) {
      src = info->has_user_indices ?
            (const char *)info->index.user + (size_t)draw->start * info->index_size :
            pipe_buffer_map_range(&ctx->base, info->index.resource,
                                  draw->start * info->index_size, count * info->index_size,
                                  PIPE_MAP_READ, &transfer);
      if (!src)
         return true;
   }
   idx = malloc((size_t)count * 4);
   if (!idx) {
      if (transfer)
         pipe_buffer_unmap(&ctx->base, transfer);
      return true;
   }
   for (unsigned i = 0; i < count; i++) {
      const uint32_t k = info->index_size == 4 ? ((const uint32_t *)src)[i] :
                         info->index_size == 2 ? ((const uint16_t *)src)[i] :
                         info->index_size == 1 ? ((const uint8_t *)src)[i] : draw->start + i;
      int64_t v = (int64_t)k + (info->index_size ? draw->index_bias : 0);

      if (info->index_size && info->primitive_restart && k == restart) {
         idx[i] = UINT32_MAX;
         continue;
      }
      if (v < 0 || (uint64_t)v >= limit) {
         out = true;
         v = v < 0 ? 0 : (int64_t)limit - 1;
      }
      idx[i] = (uint32_t)v;
   }
   if (transfer)
      pipe_buffer_unmap(&ctx->base, transfer);
   if (out) {
      struct pipe_draw_info list = *info;
      const struct pipe_draw_start_count_bias at = { .start = 0, .count = count };

      list.index_size = 4;
      list.has_user_indices = true;
      list.index.user = idx;
      list.index_bounds_valid = false;
      list.restart_index = UINT32_MAX;
      ctx->base.draw_vbo(&ctx->base, &list, drawid_offset, NULL, &at, 1);
   }
   free(idx);
   return out;
}

static void gs_draw(struct psp2sgx_context *ctx, const struct pipe_draw_info *info,
                    const struct pipe_draw_indirect_info *indirect,
                    const struct pipe_draw_start_count_bias *draw);
static void draw_single(struct psp2sgx_context *ctx, const struct pipe_draw_info *info,
                        const struct pipe_draw_indirect_info *indirect,
                        const struct pipe_draw_start_count_bias *draw);

static void tess_draw(struct psp2sgx_context *ctx, const struct pipe_draw_info *info,
                      const struct pipe_draw_indirect_info *indirect,
                      const struct pipe_draw_start_count_bias *draw);

static void
draw_vbo(struct pipe_context *pctx, const struct pipe_draw_info *info,
         unsigned drawid_offset, const struct pipe_draw_indirect_info *indirect,
         const struct pipe_draw_start_count_bias *draws, unsigned num_draws)
{
   struct psp2sgx_context *ctx = psp2sgx_context(pctx);
   const struct pipe_draw_start_count_bias *draw = &draws[0];

   if (!num_draws)
      return;
   if (num_draws > 1) {
      util_draw_multi(pctx, info, drawid_offset, indirect, draws, num_draws);
      return;
   }
   /* no restart in the VDM: the draw split where the restart index is
    * (Mesa's helper); unsplit, an 8-bit 0xff became vertex 255 and the
    * fetch read past the vertices (dEQP's primitive_restart cases hung) */
   if (unlikely(info->index_size && info->primitive_restart)) {
      util_draw_vbo_without_prim_restart(pctx, info, drawid_offset, indirect, draw);
      return;
   }
   const uint8_t slow = ctx->draw_slow_flags;
   if (unlikely(slow)) {
      /* A layered framebuffer: a render a layer. A geometry program writing gl_Layer draws
       * into each, its primitives of the other layers culled (sgx_nir_gs.c); any other draw
       * goes to layer 0 (ES 3.2 9.8) */
      if (slow & PSP2SGX_SLOW_LAYERED) {
         if (ctx->gs && ctx->gs->writes_layer) {
            ctx->layer_held = true;
            psp2sgx_update_draw_slow_flags(ctx);
            for (unsigned l = 0; l < ctx->fb_layers; l++) {
               psp2sgx_set_fb_layer(ctx, l);
               ctx->gs_layer = (uint8_t)(l + 1);
               draw_vbo(pctx, info, drawid_offset, indirect, draws, num_draws);
            }
            ctx->gs_layer = 0;
            ctx->layer_held = false;
            psp2sgx_update_draw_slow_flags(ctx);
            return;
         }
         psp2sgx_set_fb_layer(ctx, 0);
      }
      /* patches: the tessellation passes (tess_draw) */
      if (slow & PSP2SGX_SLOW_TES) {
         tess_draw(ctx, info, indirect, draw);
         return;
      }
      if ((slow & PSP2SGX_SLOW_ROBUST) && !indirect &&
          robust_draw(ctx, info, drawid_offset, draw))
         return;
      /* a geometry program reads its input primitives as the draw makes them */
      if (slow & PSP2SGX_SLOW_GS) {
         gs_draw(ctx, info, indirect, draw);
         return;
      }
      /* vertex feedback or flat shading of a strip or fan (ES 3.2): converted to a list so
       * provoking-vertex flat outputs (flat_prim) and transform feedback see whole primitives */
      const bool xfb_list = (slow & PSP2SGX_SLOW_XFB) &&
                            info->mode != MESA_PRIM_POINTS && info->mode != MESA_PRIM_LINES &&
                            info->mode != MESA_PRIM_TRIANGLES;
      const bool flat_list = (slow & PSP2SGX_SLOW_FLAT) && !indirect &&
                             (info->mode == MESA_PRIM_TRIANGLE_STRIP ||
                              info->mode == MESA_PRIM_TRIANGLE_FAN);
      if (xfb_list || flat_list) {
         util_primconvert_save_rasterizer_state(ctx->primconvert_lists, &ctx->rasterizer->base);
         util_primconvert_draw_vbo(ctx->primconvert_lists, info, drawid_offset, indirect, draws, num_draws);
         return;
      }
   }
   const bool big_fan = unlikely(!info->index_size && info->mode == MESA_PRIM_TRIANGLE_FAN &&
                                 !ctx->dispatching && !indirect &&
                                 draw->count > PSP2SGX_SEQ_INDICES);
   if (unlikely(!prim_supported(info->mode) || big_fan)) {
      struct primconvert_context *pc = big_fan ? ctx->primconvert_lists
                                               : ctx->primconvert;

      util_primconvert_save_rasterizer_state(pc, &ctx->rasterizer->base);
      util_primconvert_draw_vbo(pc, info, drawid_offset, indirect, draws, num_draws);
      return;
   }
   draw_single(ctx, info, indirect, draw);
}

/* The draw's input primitives as a geometry program takes them (enum sgx_gs_topo); -1 for
 * one it cannot */
static int
gs_topo(enum mesa_prim mode)
{
   switch (mode) {
   case MESA_PRIM_POINTS: return SGX_GS_POINTS;
   case MESA_PRIM_LINES: return SGX_GS_LINES;
   case MESA_PRIM_LINE_STRIP: return SGX_GS_LINE_STRIP;
   case MESA_PRIM_TRIANGLES: return SGX_GS_TRIANGLES;
   case MESA_PRIM_TRIANGLE_STRIP: return SGX_GS_TRIANGLE_STRIP;
   case MESA_PRIM_TRIANGLE_FAN: return SGX_GS_TRIANGLE_FAN;
   case MESA_PRIM_LINES_ADJACENCY: return SGX_GS_LINES_ADJ;
   case MESA_PRIM_LINE_STRIP_ADJACENCY: return SGX_GS_LINE_STRIP_ADJ;
   case MESA_PRIM_TRIANGLES_ADJACENCY: return SGX_GS_TRIANGLES_ADJ;
   case MESA_PRIM_LINE_LOOP: return SGX_GS_LINE_LOOP;
   case MESA_PRIM_TRIANGLE_STRIP_ADJACENCY: return SGX_GS_TRIANGLE_STRIP_ADJ;
   default: return -1;
   }
}

/* stage 0's sampler units, views, constant buffers, storage blocks and image units, saved
 * and put back around a pass */
struct stage0 {
   struct psp2sgx_sampler_state *samplers[SGX_MAX_SAMPLERS];
   struct pipe_sampler_view *views[SGX_MAX_SAMPLERS];
   struct psp2sgx_constbuf constbuf[SGX_MAX_UBOS];
   struct pipe_shader_buffer ssbo[SGX_MAX_SSBOS];
   struct pipe_image_view images[SGX_MAX_VS_IMAGES];
   unsigned num_samplers, num_views;
};

static void
stage0_save(const struct psp2sgx_context *ctx, struct stage0 *s)
{
   memcpy(s->samplers, ctx->samplers[0], sizeof(s->samplers));
   memcpy(s->views, ctx->views[0], sizeof(s->views));
   memcpy(s->constbuf, ctx->constbuf[0], sizeof(s->constbuf));
   memcpy(s->ssbo, ctx->ssbo[0], sizeof(s->ssbo));
   memcpy(s->images, ctx->images[0], sizeof(s->images));
   s->num_samplers = ctx->num_samplers[0];
   s->num_views = ctx->num_views[0];
}

static void
stage0_restore(struct psp2sgx_context *ctx, const struct stage0 *s)
{
   memcpy(ctx->samplers[0], s->samplers, sizeof(s->samplers));
   memcpy(ctx->views[0], s->views, sizeof(s->views));
   memcpy(ctx->constbuf[0], s->constbuf, sizeof(s->constbuf));
   memcpy(ctx->ssbo[0], s->ssbo, sizeof(s->ssbo));
   memcpy(ctx->images[0], s->images, sizeof(s->images));
   ctx->num_samplers[0] = s->num_samplers;
   ctx->num_views[0] = s->num_views;
   ctx->dirty |= PSP2SGX_DIRTY_TEXTURES | PSP2SGX_DIRTY_CONSTANTS;
}

/* stage `from`'s bindings into stage 0's from sampler unit `units`, constant buffer `ubos`,
 * storage block `ssbos` (the storage blocks below `end`) and image unit `images` on */
static void
stage0_append(struct psp2sgx_context *ctx, unsigned from, unsigned units, unsigned ubos,
              unsigned ssbos, unsigned end, unsigned images)
{
   assert(images <= SGX_MAX_VS_IMAGES - SGX_MAX_IMAGES);
   for (unsigned i = 0; i < SGX_MAX_IMAGES; i++)
      ctx->images[0][images + i] = ctx->images[from][i];
   for (unsigned u = 0; units + u < SGX_MAX_SAMPLERS; u++) {
      ctx->samplers[0][units + u] = ctx->samplers[from][u];
      ctx->views[0][units + u] = ctx->views[from][u];
   }
   for (unsigned b = 0; ubos + b < SGX_MAX_UBOS; b++)
      ctx->constbuf[0][ubos + b] = ctx->constbuf[from][b];
   for (unsigned b = 0; ssbos + b < end; b++)
      ctx->ssbo[0][ssbos + b] = ctx->ssbo[from][b];
   ctx->num_samplers[0] = MAX2(units ? ctx->num_samplers[0] : 0,
                               units + ctx->num_samplers[from]);
   ctx->num_views[0] = MAX2(units ? ctx->num_views[0] : 0, units + ctx->num_views[from]);
   ctx->dirty |= PSP2SGX_DIRTY_TEXTURES | PSP2SGX_DIRTY_CONSTANTS;
}

/*
 * A draw with a geometry program (sgx_nir_gs.c): one draw of the output primitives' corners,
 * whose vertex variant runs the vertex and geometry programs. The geometry program's sampler
 * units, constant buffers, storage blocks and image units go after the vertex program's in
 * the vertex stage's for the draw (key vs.gs_units, gs_ubos, gs_ssbos, gs_images).
 */
static void
gs_draw(struct psp2sgx_context *ctx, const struct pipe_draw_info *info,
        const struct pipe_draw_indirect_info *indirect,
        const struct pipe_draw_start_count_bias *draw)
{
   const struct psp2sgx_program *vs = ctx->vs, *gs = ctx->gs;

   if (!vs)
      return;
   /* feedback: stored by the variant (sgx_nir_gs.c), each invocation's primitives a count
    * known when compiled, the input primitives counted on the CPU; a layered framebuffer
    * repeats the draw a layer, the feedback from the first */
   if (ctx->num_so_targets && gs->xfb_buffers && (gs->gs_static_prims < 0 || indirect)) {
      mesa_loge_once("psp2sgx: transform feedback from a geometry program whose primitive "
                     "count is known only when it runs, or of an indirect draw: dropped");
      return;
   }
   if (gs_topo(info->mode) < 0) {
      mesa_loge_once("psp2sgx: a geometry program's input of mode %u", info->mode);
      return;
   }
   /* max_vertices under one output primitive: nothing drawn */
   if (!sgx_gs_slots(gs->gs_out_prim, gs->gs_max_vertices))
      return;

   const unsigned units = util_last_bit(vs->tex_units);
   const unsigned ubos = vs->ubo_slots, ssbos = vs->ssbo_slots;
   const bool xfb = ctx->num_so_targets && gs->xfb_buffers && ctx->gs_layer <= 1;
   const unsigned ssbo_end = xfb ? SGX_TESS_SSBO : SGX_MAX_SSBOS;
   struct stage0 saved;

   if (units + util_last_bit(gs->tex_units) > SGX_MAX_SAMPLERS ||
       ubos + gs->ubo_slots > SGX_MAX_UBOS || ssbos + gs->ssbo_slots > ssbo_end) {
      mesa_loge_once("psp2sgx: vertex and geometry programs with %u + %u sampler units, "
                     "%u + %u constant buffers and %u + %u storage blocks", units,
                     util_last_bit(gs->tex_units), ubos, gs->ubo_slots, ssbos,
                     gs->ssbo_slots);
      return;
   }

   /* feedback: the primitives an input primitive makes and their corners, the input
    * primitives the buffers take, in a header at SGX_TESS_SSBO (SGX_TESS_H_CAP) */
   const unsigned per = xfb ? gs->gs_invocations * (unsigned)gs->gs_static_prims : 0;
   const unsigned out_corners = gs->gs_out_prim == MESA_PRIM_POINTS ? 1 :
                                gs->gs_out_prim == MESA_PRIM_LINE_STRIP ? 2 : 3;
   const uint64_t total = xfb ? (uint64_t)u_decomposed_prims_for_vertices(info->mode, draw->count) *
                                info->instance_count : 0;
   struct pipe_resource *mem = NULL;
   uint32_t cap = (uint32_t)MIN2(total, UINT32_MAX);

   if (xfb) {
      uint32_t *h;

      u_foreach_bit(i, gs->xfb_buffers) {
         struct psp2sgx_so_target *t = i < ctx->num_so_targets ?
                                       (struct psp2sgx_so_target *)ctx->so_targets[i] : NULL;

         if (!t || !gs->xfb_stride[i])
            return;
         const uint32_t filled = psp2sgx_so_filled(t);
         const uint32_t room = t->base.buffer_size > filled ? t->base.buffer_size - filled : 0;

         if (per)
            cap = MIN2(cap, room / (gs->xfb_stride[i] * out_corners * per));
      }
      mem = pipe_buffer_create(ctx->base.screen, PIPE_BIND_SHADER_BUFFER, PIPE_USAGE_DEFAULT,
                               SGX_TESS_HEADER);
      h = mem ? psp2sgx_bo_map(psp2sgx_resource(mem)->bo) : NULL;
      if (!h) {
         pipe_resource_reference(&mem, NULL);
         return;
      }
      memset(h, 0, SGX_TESS_HEADER);
      h[SGX_TESS_H_CAP] = cap;
   }
   /* the vertex stage's bindings, the geometry program's after the vertex program's: plain
    * copies, put back after the draw */
   stage0_save(ctx, &saved);
   stage0_append(ctx, PSP2SGX_STAGE_GEOMETRY, units, ubos, ssbos, ssbo_end, vs->images);
   if (xfb) {
      const unsigned saved_so = ctx->num_so_targets;

      ctx->ssbo[0][SGX_TESS_SSBO] = (struct pipe_shader_buffer){
         .buffer = mem, .buffer_offset = 0, .buffer_size = mem->width0 };
      u_foreach_bit(i, gs->xfb_buffers) {
         struct psp2sgx_so_target *t = (struct psp2sgx_so_target *)ctx->so_targets[i];

         ctx->ssbo[0][SGX_TESS_SSBO + 1 + i] = (struct pipe_shader_buffer){
            .buffer = t->base.buffer, .buffer_offset = t->base.buffer_offset + t->filled,
            .buffer_size = t->base.buffer_size - MIN2(t->filled, t->base.buffer_size) };
      }
      ctx->num_so_targets = 0;
      ctx->xfb_stores = true;
      psp2sgx_update_draw_slow_flags(ctx);
      draw_single(ctx, info, indirect, draw);
      ctx->xfb_stores = false;
      ctx->num_so_targets = saved_so;
      psp2sgx_update_draw_slow_flags(ctx);
      /* the input primitives' outputs the buffers took */
      const uint64_t written = MIN2(total, (uint64_t)cap) * per;

      u_foreach_bit(i, gs->xfb_buffers)
         ((struct psp2sgx_so_target *)ctx->so_targets[i])->filled +=
            (uint32_t)written * gs->xfb_stride[i] * out_corners;
      psp2sgx_query_prims(ctx, written, true);
      pipe_resource_reference(&mem, NULL);
   } else {
      draw_single(ctx, info, indirect, draw);
   }
   stage0_restore(ctx, &saved);
}

/* The control pass, a render of its own ahead of the application's: each patch's
 * invocations as points, the vertex and control programs' variant storing to the record
 * (sgx_nir_tess.c), the control program's bindings after the vertex program's */
static bool
tess_control_pass(struct psp2sgx_context *ctx, const struct pipe_draw_info *info,
                  const struct pipe_draw_start_count_bias *draw, struct pipe_resource *mem,
                  unsigned patches)
{
   struct pipe_context *pctx = &ctx->base;
   struct psp2sgx_job *held = ctx->job;
   struct pipe_framebuffer_state saved_fb = { 0 }, fb = { 0 };
   const struct pipe_viewport_state saved_vp = ctx->viewport;
   const struct pipe_viewport_state vp = {
      .scale = { 8.0f, 8.0f, 0.5f },
      .translate = { 8.0f, 8.0f, 0.5f },
      .swizzle_x = PIPE_VIEWPORT_SWIZZLE_POSITIVE_X,
      .swizzle_y = PIPE_VIEWPORT_SWIZZLE_POSITIVE_Y,
      .swizzle_z = PIPE_VIEWPORT_SWIZZLE_POSITIVE_Z,
      .swizzle_w = PIPE_VIEWPORT_SWIZZLE_POSITIVE_W,
   };
   struct psp2sgx_program *saved_fs = ctx->fs;
   struct psp2sgx_rasterizer_state *saved_rast = ctx->rasterizer;
   struct pipe_blend_state *saved_blend = ctx->blend;
   struct pipe_depth_stencil_alpha_state *saved_zsa = ctx->zsa;
   const unsigned saved_so = ctx->num_so_targets;
   const bool was_dispatching = ctx->dispatching;
   const unsigned saved_layer = ctx->fb_layer;
   struct pipe_draw_info a = *info;
   struct stage0 saved;
   bool ok;

   if (!psp2sgx_dispatch_statics(ctx))
      return false;
   stage0_save(ctx, &saved);
   ctx->job = NULL;
   util_copy_framebuffer_state(&saved_fb, &ctx->framebuffer);
   fb.width = fb.height = 16;
   fb.layers = 1;
   pctx->set_framebuffer_state(pctx, &fb);
   pctx->set_viewport_states(pctx, 0, 1, &vp);
   pctx->bind_fs_state(pctx, ctx->cs_fs);
   pctx->bind_rasterizer_state(pctx, ctx->cs_rast);
   pctx->bind_blend_state(pctx, ctx->cs_blend);
   pctx->bind_depth_stencil_alpha_state(pctx, ctx->cs_zsa);
   ctx->num_so_targets = 0;
   stage0_append(ctx, PSP2SGX_STAGE_TESS_CTRL, util_last_bit(ctx->vs->tex_units),
                 ctx->vs->ubo_slots, ctx->vs->ssbo_slots, SGX_TESS_SSBO, ctx->vs->images);
   ctx->ssbo[0][SGX_TESS_SSBO] = (struct pipe_shader_buffer){
      .buffer = mem, .buffer_offset = 0, .buffer_size = mem->width0 };
   ctx->dispatching = true;
   ctx->tess_pass = 1;
   psp2sgx_update_draw_slow_flags(ctx);
   a.mode = MESA_PRIM_POINTS;
   a.instance_count = patches;
   a.primitive_restart = false;
   draw_single(ctx, &a, NULL, draw);
   ok = ctx->job != NULL;
   if (ok) {
      psp2sgx_job_add_bo_ta(ctx->job, psp2sgx_resource(mem)->bo, true);
      psp2sgx_flush(ctx, NULL);
   }
   ctx->tess_pass = 0;
   ctx->dispatching = was_dispatching;
   ctx->num_so_targets = saved_so;
   psp2sgx_update_draw_slow_flags(ctx);
   stage0_restore(ctx, &saved);
   pctx->bind_depth_stencil_alpha_state(pctx, saved_zsa);
   pctx->bind_blend_state(pctx, saved_blend);
   pctx->bind_rasterizer_state(pctx, saved_rast);
   pctx->bind_fs_state(pctx, saved_fs);
   pctx->set_viewport_states(pctx, 0, 1, &saved_vp);
   pctx->set_framebuffer_state(pctx, &saved_fb);
   /* a layered draw's layer, which the pass's one-layer target reset */
   ctx->fb_layer = saved_layer;
   psp2sgx_inval_fs_vcache(ctx);
   util_unreference_framebuffer_state(&saved_fb);
   assert(!ctx->job);
   ctx->job = held;
   return ok;
}

/* The evaluation draw in the application's render: the evaluation program in the vertex
 * program's place with its bindings, no attributes, the record at storage block
 * SGX_TESS_SSBO and the feedback buffers after it, indirect from the count pass's numbers.
 * With a geometry program, a geometry draw over it (draw_single, sgx_nir_gs.c): its bindings
 * after the evaluation program's, as gs_draw puts them after the vertex program's */
static void
tess_eval_draw(struct psp2sgx_context *ctx, const struct pipe_draw_info *info,
               struct pipe_resource *mem, enum mesa_prim prim, bool xfb)
{
   struct pipe_context *pctx = &ctx->base;
   struct psp2sgx_program *saved_vs = ctx->vs;
   struct psp2sgx_vertex_elements *saved_vtx = ctx->vtx;
   const unsigned saved_so = ctx->num_so_targets;
   const struct pipe_draw_indirect_info ind = {
      .buffer = mem, .offset = 0, .draw_count = 1, .stride = 16,
   };
   const struct pipe_draw_start_count_bias range = { 0 };
   struct pipe_draw_info b = *info;
   struct stage0 saved;

   stage0_save(ctx, &saved);
   stage0_append(ctx, PSP2SGX_STAGE_TESS_EVAL, 0, 0, 0, SGX_TESS_SSBO, 0);
   if (ctx->gs)
      stage0_append(ctx, PSP2SGX_STAGE_GEOMETRY, util_last_bit(ctx->tes->tex_units),
                    ctx->tes->ubo_slots, ctx->tes->ssbo_slots, SGX_TESS_SSBO,
                    ctx->tes->images);
   ctx->ssbo[0][SGX_TESS_SSBO] = (struct pipe_shader_buffer){
      .buffer = mem, .buffer_offset = 0, .buffer_size = mem->width0 };
   if (xfb) {
      u_foreach_bit(i, (ctx->gs ? ctx->gs : ctx->tes)->xfb_buffers) {
         struct psp2sgx_so_target *t = (struct psp2sgx_so_target *)ctx->so_targets[i];

         ctx->ssbo[0][SGX_TESS_SSBO + 1 + i] = (struct pipe_shader_buffer){
            .buffer = t->base.buffer, .buffer_offset = t->base.buffer_offset + t->filled,
            .buffer_size = t->base.buffer_size - MIN2(t->filled, t->base.buffer_size) };
      }
   }
   pctx->bind_vs_state(pctx, ctx->tes);
   pctx->bind_vertex_elements_state(pctx, ctx->cs_vtx);
   ctx->num_so_targets = 0;
   ctx->xfb_stores = xfb;
   ctx->tess_pass = 2;
   psp2sgx_update_draw_slow_flags(ctx);
   b.mode = prim;
   b.index_size = 0;
   b.primitive_restart = false;
   b.instance_count = 1;
   draw_single(ctx, &b, &ind, &range);
   ctx->tess_pass = 0;
   ctx->xfb_stores = false;
   ctx->num_so_targets = saved_so;
   psp2sgx_update_draw_slow_flags(ctx);
   pctx->bind_vertex_elements_state(pctx, saved_vtx);
   pctx->bind_vs_state(pctx, saved_vs);
   stage0_restore(ctx, &saved);
}

/*
 * A draw of patches (sgx_nir_tess.c): the control pass into the draw's tessellation memory,
 * a render ahead of the application's; the count pass; then the evaluation draw, indirect
 * from its numbers, a geometry draw over its primitives with a geometry program. The queries
 * and the feedback targets take the count pass's totals.
 */
static void
tess_draw(struct psp2sgx_context *ctx, const struct pipe_draw_info *info,
          const struct pipe_draw_indirect_info *indirect,
          const struct pipe_draw_start_count_bias *draw)
{
   struct pipe_context *pctx = &ctx->base;
   const struct psp2sgx_program *vs = ctx->vs, *tcs = ctx->tcs, *tes = ctx->tes, *gs = ctx->gs;
   const unsigned pv = ctx->patch_vertices;

   if (!vs || !tes || !ctx->fs)
      return;
   if (!tcs) {
      mesa_loge_once("psp2sgx: a tessellated draw without a control program: dropped");
      return;
   }
   struct pipe_draw_info resolved_info;
   struct pipe_draw_start_count_bias resolved_draw;
   if (indirect) {
      if (!indirect->buffer)
         return;
      if (ctx->job &&
          psp2sgx_job_uses_bo(ctx->job, psp2sgx_resource(indirect->buffer)->bo, true))
         psp2sgx_flush(ctx, NULL);
      uint32_t cmd[5] = { 0 };
      const unsigned nbytes = info->index_size ? 20 : 16;
      if (indirect->offset + nbytes > indirect->buffer->width0)
         return;
      pipe_buffer_read(pctx, indirect->buffer, indirect->offset, nbytes, cmd);
      resolved_info = *info;
      resolved_draw = *draw;
      resolved_draw.count = cmd[0];
      resolved_info.instance_count = cmd[1];
      resolved_draw.start = (info->index_size ? draw->start : 0) + cmd[2];
      if (info->index_size) {
         resolved_draw.index_bias = (int32_t)cmd[3];
         resolved_info.start_instance = cmd[4];
      } else {
         resolved_info.start_instance = cmd[3];
      }
      info = &resolved_info;
      draw = &resolved_draw;
   }
   /* the stage feedback captures; a geometry program's needs each invocation's primitive
    * count known (sgx_nir_gs.c) */
   const struct psp2sgx_program *last = gs ? gs : tes;

   if (gs && ctx->num_so_targets && last->xfb_buffers && gs->gs_static_prims < 0) {
      mesa_loge_once("psp2sgx: transform feedback from a geometry program whose primitive "
                     "count is known only when it runs: dropped");
      return;
   }
   /* max_vertices under one output primitive: nothing drawn */
   if (gs && !sgx_gs_slots(gs->gs_out_prim, gs->gs_max_vertices))
      return;
   if (info->mode != MESA_PRIM_PATCHES || !pv || pv > 32 || !info->instance_count)
      return;
   const uint64_t patches = (uint64_t)(draw->count / pv) * info->instance_count;
   const unsigned units = util_last_bit(vs->tex_units);

   if (!patches)
      return;
   if (patches > 0x10000 || patches * tcs->tess_out > 0x3fffff) {
      mesa_loge_once("psp2sgx: a tessellated draw of %llu patches: dropped",
                     (unsigned long long)patches);
      return;
   }
   /* the storage blocks below the draw's own (SGX_TESS_SSBO); the geometry program's after
    * the evaluation program's (tess_eval_draw) */
   if (units + util_last_bit(tcs->tex_units) > SGX_MAX_SAMPLERS ||
       vs->ubo_slots + tcs->ubo_slots > SGX_MAX_UBOS ||
       vs->ssbo_slots + tcs->ssbo_slots > SGX_TESS_SSBO || tes->ssbo_slots > SGX_TESS_SSBO ||
       (gs && (util_last_bit(tes->tex_units) + util_last_bit(gs->tex_units) > SGX_MAX_SAMPLERS ||
               tes->ubo_slots + gs->ubo_slots > SGX_MAX_UBOS ||
               tes->ssbo_slots + gs->ssbo_slots > SGX_TESS_SSBO))) {
      mesa_loge_once("psp2sgx: vertex, control, evaluation and geometry programs with too many "
                     "sampler units, constant buffers or storage blocks: dropped");
      return;
   }
   const unsigned stride = sgx_tess_patch_bytes(tcs->tess_out, tcs->tess_vmask,
                                                tcs->tess_pmask);
   const uint64_t bytes = SGX_TESS_HEADER + patches * stride;
   const unsigned corners = tes->tess_points ? 1 : tes->tess_prim == SGX_TESS_ISOLINES ? 2 : 3;
   const enum mesa_prim prim = corners == 1 ? MESA_PRIM_POINTS :
                               corners == 2 ? MESA_PRIM_LINES : MESA_PRIM_TRIANGLES;
   /* a layered framebuffer repeats the draw a layer: feedback and the counts from the first */
   const bool xfb = ctx->num_so_targets && last->xfb_buffers && ctx->gs_layer <= 1;
   /* the captured primitives' corners, and those a generated primitive makes: a geometry
    * program's invocations' known count (else 1, its queries' count the generated ones) */
   const unsigned out_corners = !gs ? corners : gs->gs_out_prim == MESA_PRIM_POINTS ? 1 :
                                gs->gs_out_prim == MESA_PRIM_LINE_STRIP ? 2 : 3;
   const unsigned per = gs && gs->gs_static_prims >= 0 ?
                        gs->gs_invocations * (unsigned)gs->gs_static_prims : 1;
   uint32_t cap = UINT32_MAX;

   if (bytes > 64u << 20) {
      mesa_loge_once("psp2sgx: a tessellated draw's %llu bytes of patches: dropped",
                     (unsigned long long)bytes);
      return;
   }
   /* the primitives the feedback buffers take */
   if (xfb) {
      u_foreach_bit(i, tes->xfb_buffers) {
         struct psp2sgx_so_target *t = i < ctx->num_so_targets ?
                                       (struct psp2sgx_so_target *)ctx->so_targets[i] : NULL;

         if (!t || !last->xfb_stride[i])
            return;
         const uint32_t filled = psp2sgx_so_filled(t);
         const uint32_t room = t->base.buffer_size > filled ? t->base.buffer_size - filled : 0;

         if (per)
            cap = MIN2(cap, room / (last->xfb_stride[i] * out_corners * per));
      }
   }
   struct pipe_resource *mem = pipe_buffer_create(pctx->screen, PIPE_BIND_SHADER_BUFFER,
                                                  PIPE_USAGE_DEFAULT, (unsigned)bytes);
   struct psp2sgx_bo *bo;
   uint32_t *h;

   if (!mem)
      return;
   bo = psp2sgx_resource(mem)->bo;
   h = psp2sgx_bo_map(bo);
   if (!h) {
      pipe_resource_reference(&mem, NULL);
      return;
   }
   memset(h, 0, SGX_TESS_HEADER);
   h[SGX_TESS_H_PPI] = draw->count / pv;
   h[SGX_TESS_H_PATCHES] = (uint32_t)patches;
   h[SGX_TESS_H_CAP] = cap;
   if (tess_control_pass(ctx, info, draw, mem, (unsigned)patches)) {
      const uint32_t u[8] = { bo->gpu_va, tes->tess_prim, tes->tess_spacing, tes->tess_points,
                              stride, corners, per, 0 };

      if (psp2sgx_tess_count(ctx, u, bo)) {
         tess_eval_draw(ctx, info, mem, prim, xfb);
         if (ctx->gs_layer <= 1)
            psp2sgx_query_gpu_prims(ctx, bo, SGX_TESS_H_GENERATED, SGX_TESS_H_WRITTEN);
         if (xfb) {
            u_foreach_bit(i, last->xfb_buffers) {
               struct psp2sgx_so_target *t = (struct psp2sgx_so_target *)ctx->so_targets[i];

               t->pending = psp2sgx_bo_reference(bo);
               t->pending_word = SGX_TESS_H_WRITTEN;
               t->pending_bytes = last->xfb_stride[i] * out_corners;
            }
         }
      } else {
         mesa_loge_once("psp2sgx: a tessellated draw's count pass failed: dropped");
      }
   } else {
      mesa_loge_once("psp2sgx: a tessellated draw's control pass failed: dropped");
   }
   pipe_resource_reference(&mem, NULL);
}

static void
draw_single(struct psp2sgx_context *ctx, const struct pipe_draw_info *info,
            const struct pipe_draw_indirect_info *indirect,
            const struct pipe_draw_start_count_bias *draw)
{
   struct psp2sgx_job *job;
   struct psp2sgx_draw d;
   struct psp2sgx_indirect_words ind;
   struct sgx_key key;
   /* a geometry program's draw (gs_draw) */
   const struct psp2sgx_program *gs = ctx->gs && !ctx->dispatching ? ctx->gs : NULL;

   /* whole primitives only: a line list of an odd count left a TE core
    * waiting for the last line's second vertex after the TA had finished
    * (its DPM requestor ACTIVE), and the next scene reset's PIM clear
    * waited for good (dEQP-GLES3 primitive_restart's reference draws) */
   struct pipe_draw_start_count_bias trimmed = *draw;

   /* an indirect draw (ES 3.1): built with no numbers, its index list written on the GPU
    * from the application's (indirect_patch); the vertices from the start, the first
    * vertex or index bias in the list's index offset. Its count here: 8-bit indices are
    * widened whole */
   if (indirect) {
      if (indirect->count_from_stream_output || indirect->indirect_draw_count ||
          indirect->draw_count > 1 || !indirect->buffer) {
         mesa_loge_once("psp2sgx: an indirect draw of several draws or from transform "
                        "feedback: dropped");
         return;
      }
      /* an indexed one's start an offset into its index buffer, in indices (Vulkan's
       * bound offset; GL's st gives 0); 8-bit indices are widened from the buffer's start */
      trimmed.start = info->index_size >= 2 ? draw->start : 0;
      trimmed.index_bias = 0;
      trimmed.count = info->index_size == 1 ? info->index.resource->width0 :
                      info->index_size ? 1 : PSP2SGX_SEQ_INDICES;
   } else if (info->mode == MESA_PRIM_TRIANGLES) {
      if (trimmed.count < 3)
         return;
      trimmed.count -= trimmed.count % 3u;
   } else if (info->mode == MESA_PRIM_TRIANGLE_STRIP ||
              info->mode == MESA_PRIM_TRIANGLE_FAN) {
      if (trimmed.count < 3)
         return;
   } else if (info->mode == MESA_PRIM_LINES) {
      if (trimmed.count < 2)
         return;
      trimmed.count &= ~1u;
   } else if (info->mode == MESA_PRIM_LINE_LOOP ||
              info->mode == MESA_PRIM_LINE_STRIP) {
      if (trimmed.count < 2)
         return;
   } else if (info->mode == MESA_PRIM_POINTS) {
      if (!trimmed.count)
         return;
   } else if (!u_trim_pipe_prim(info->mode, &trimmed.count)) {
      return;
   }
   draw = &trimmed;
   if (!draw->count || !ctx->vs || !ctx->fs ||
       !ctx->framebuffer.width || !ctx->framebuffer.height || !ctx->rasterizer ||
       !ctx->blend || (!indirect && !info->instance_count)) {
      if (ctx->dispatching && (ctx->screen->debug & PSP2SGX_DEBUG_JOBS))
         fprintf(ctx->screen->debug_out, "psp2sgx: a dispatch's draw without its state\n");
      return;
   }
   if (ctx->framebuffer.zsbuf.texture && !ctx->zs_target_ok) {
      mesa_loge_once("psp2sgx: depth target level %u of a layout the ISP cannot store: "
                     "draw dropped", ctx->framebuffer.zsbuf.level);
      return;
   }
   /* a multisampled framebuffer has the PBE's colour buffer alone: a target
    * the program stores is written a pixel at a time from its position,
    * which no multisampled render has measured */
   if (ctx->framebuffer.cbufs[0].texture && ctx->framebuffer.cbufs[0].texture->nr_samples > 1) {
      for (unsigned i = 1; i < ctx->framebuffer.nr_cbufs; i++) {
         if (ctx->framebuffer.cbufs[i].texture) {
            mesa_loge_once("psp2sgx: a multisampled framebuffer with %u colour buffers: "
                           "draw dropped", ctx->framebuffer.nr_cbufs);
            return;
         }
      }
   }
   /* transform feedback of lists (strips and fans converted, draw_vbo): each vertex has
    * its place, an indexed draw's corners listed in order; the draw keeps the whole
    * primitives only */
   const bool xfb = (ctx->draw_slow_flags & PSP2SGX_SLOW_XFB) != 0;
   unsigned vpp = 0;

   /* a dispatch's draws are no primitives a query counts, nor an indirect draw's (ES 3.1
    * has no query that would) */
   if (unlikely(!ctx->dispatching && !indirect && ctx->prims_query[1])) {
      uint64_t prims = (uint64_t)u_prims_for_vertices(info->mode, draw->count) *
                       info->instance_count;

      /* a geometry program's, when the primitives it emits are known when compiled */
      if (gs && gs->gs_static_prims >= 0)
         prims *= gs->gs_invocations * (uint64_t)gs->gs_static_prims;
      psp2sgx_query_prims(ctx, prims, false);
   }
   /* under rasterizer discard, programs that write memory run with their primitives off the
    * viewport (key vs.xfb_discard), as transform feedback's */
   const bool stores = ctx->vs->writes_memory || (gs && gs->writes_memory);

   if (unlikely(ctx->rasterizer->base.rasterizer_discard && !xfb && !ctx->xfb_stores && !stores))
      return;
   /* points whose program writes no size have none (ES 3.2 13.3.1: undefined): drawn
    * nowhere, as Sony's GLES2 driver has them (drawvarray.c). Drawn at whatever the TA found,
    * dEQP's primitive_restart points cases drew each split draw at another size */
   if (unlikely(info->mode == MESA_PRIM_POINTS && !xfb && !ctx->xfb_stores &&
                !ctx->dispatching && !ctx->gs && !ctx->tes &&
                !ctx->vs->writes_psiz && !ctx->vs->writes_memory))
      return;
   /* a target a tessellated draw filled: its bytes counted on the GPU, waited for */
   if (unlikely(xfb)) {
      vpp = info->mode == MESA_PRIM_POINTS ? 1 :
            info->mode == MESA_PRIM_LINES ? 2 :
            info->mode == MESA_PRIM_TRIANGLES ? 3 : 0;
      u_foreach_bit(b, ctx->vs->xfb_buffers)
         if (b < ctx->num_so_targets && ctx->so_targets[b])
            psp2sgx_so_filled((struct psp2sgx_so_target *)ctx->so_targets[b]);
      if (!vpp || indirect) {
         mesa_loge_once("psp2sgx: transform feedback of an indirect draw or of mode %u",
                        info->mode);
         return;
      }
   }

   d.gs_prims = 0;
   d.index_address = 0;
   d.index_size = 0;
   d.seq_blocks = false;
   d.indirect = NULL;
   d.num_fetch = 0;
   d.mask_update = 0;
   d.vis = 0;
   if (unlikely(ctx->dirty & PSP2SGX_DIRTY_VS_TEX))
      psp2sgx_inval_vs_vcache(ctx);
   if (unlikely(ctx->dirty & (PSP2SGX_DIRTY_FRAMEBUFFER | PSP2SGX_DIRTY_FS_TEX)))
      psp2sgx_inval_fs_vcache(ctx);

   const bool simple_vs = !gs && !ctx->tess_pass && !xfb && !ctx->xfb_stores && !stores &&
                          !ctx->vs->flat_images &&
                          !(unlikely(ctx->draw_slow_flags & PSP2SGX_SLOW_FLAT) &&
                            flat_prim(ctx, info));
   const uint32_t vs_flat_mask = ctx->fs ? ctx->fs->flat_mask : 0;
   const uint32_t vs_flat_scalar_mask = ctx->fs ? ctx->fs->flat_scalar_mask : 0;
   const bool vs_depth_clamp = ctx->rasterizer && ctx->rasterizer->base.depth_clamp;
   const bool vs_clip_halfz = ctx->rasterizer && ctx->rasterizer->base.clip_halfz;
   const uint16_t vs_ubo_mask =
      ctx->vs->ubo_slots > 1 ? ubo_cpu_mask(ctx, 0, ctx->vs->ubo_slots) : 0;
   const uint32_t vs_meta = (vs_depth_clamp ? 1u : 0u) |
                            (vs_clip_halfz ? 2u : 0u) |
                            ((uint32_t)vs_ubo_mask << 16);
   d.vs = NULL;
   if (likely(simple_vs)) {
      STATIC_ASSERT((PSP2SGX_VCACHE_SIZE & (PSP2SGX_VCACHE_SIZE - 1)) == 0);
      const unsigned mru = ctx->vs_vcache_mru;
      const struct psp2sgx_vs_vcache_entry *e = &ctx->vs_vcache[mru];
      if (likely(e->prog == ctx->vs && e->vtx == ctx->vtx &&
                 e->flat_mask == vs_flat_mask &&
                 e->flat_scalar_mask == vs_flat_scalar_mask &&
                 e->meta == vs_meta)) {
         d.vs = e->variant;
      } else {
         for (unsigned off = 1; off < PSP2SGX_VCACHE_SIZE; off++) {
            const unsigned c = (mru + off) & (PSP2SGX_VCACHE_SIZE - 1);
            e = &ctx->vs_vcache[c];
            if (e->prog == ctx->vs && e->vtx == ctx->vtx &&
                e->flat_mask == vs_flat_mask &&
                e->flat_scalar_mask == vs_flat_scalar_mask &&
                e->meta == vs_meta) {
               d.vs = e->variant;
               ctx->vs_vcache_mru = (uint8_t)c;
               break;
            }
         }
      }
   }
   if (unlikely(!d.vs)) {
      vs_key(ctx, &key);
      key.vs.xfb = xfb;
      key.vs.flat_prim = flat_prim(ctx, info);
      if (gs) {
         /* the geometry variant (sgx_nir_gs.c): its corners take the provoking vertex's flat
          * values themselves; the geometry program's sampler units after the vertex program's
          * (gs_draw) */
         struct psp2sgx_program both = *ctx->vs;
         const unsigned units = util_last_bit(ctx->vs->tex_units);

         key.vs.flat_prim = SGX_FLAT_NONE;
         key.vs.gs_id = gs->gs_id;
         key.vs.gs_topo = (uint8_t)gs_topo(info->mode);
         key.vs.gs_units = (uint8_t)units;
         key.vs.gs_ubos = ctx->vs->ubo_slots;
         key.vs.gs_ssbos = ctx->vs->ssbo_slots;
         key.vs.gs_images = ctx->vs->images;
         key.vs.gs_layer = ctx->gs_layer;
         key.vs.gs_xfb = ctx->xfb_stores;
         both.tex_units |= (uint16_t)(gs->tex_units << units);
         both.shadow_units |= (uint16_t)(gs->shadow_units << units);
         both.tex3d_units |= (uint16_t)(gs->tex3d_units << units);
         tex_key(ctx, &both, 0, &key);
      }
      if (ctx->tess_pass == 1) {
         /* the control pass (sgx_nir_tess.c): the control program's sampler units after the
          * vertex program's (tess_control_pass) */
         struct psp2sgx_program both = *ctx->vs;
         const struct psp2sgx_program *tcs = ctx->tcs;
         const unsigned units = util_last_bit(ctx->vs->tex_units);

         key.vs.flat_prim = SGX_FLAT_NONE;
         key.vs.tcs_id = tcs->tcs_id;
         key.vs.tcs_units = (uint8_t)units;
         key.vs.tcs_ubos = ctx->vs->ubo_slots;
         key.vs.tcs_ssbos = ctx->vs->ssbo_slots;
         key.vs.tcs_images = ctx->vs->images;
         key.vs.tess_in = (uint8_t)ctx->patch_vertices;
         key.vs.tess_out = tcs->tess_out;
         key.vs.tess_vmask = tcs->tess_vmask;
         key.vs.tess_pmask = tcs->tess_pmask;
         both.tex_units |= (uint16_t)(tcs->tex_units << units);
         both.shadow_units |= (uint16_t)(tcs->shadow_units << units);
         both.tex3d_units |= (uint16_t)(tcs->tex3d_units << units);
         tex_key(ctx, &both, 0, &key);
      } else if (ctx->tess_pass == 2) {
         /* the evaluation draw: no attributes, the record's layout the control program's */
         const struct psp2sgx_program *tcs = ctx->tcs, *tes = ctx->vs;

         memset(key.vs.attrib_components, 0, sizeof(key.vs.attrib_components));
         key.vs.attrib_1010102 = key.vs.attrib_signed = key.vs.attrib_norm = 0;
         key.vs.attrib_int8 = key.vs.attrib_int16 = key.vs.attrib_float = 0;
         key.vs.attrib_half = key.vs.attrib_bgra = 0;
         key.vs.flat_prim = SGX_FLAT_NONE;
         key.vs.tes = true;
         key.vs.tess_out = tcs->tess_out;
         key.vs.tess_vmask = tcs->tess_vmask;
         key.vs.tess_pmask = tcs->tess_pmask;
         key.vs.tess_prim = tes->tess_prim;
         key.vs.tess_spacing = tes->tess_spacing;
         key.vs.tess_cw = tes->tess_cw;
         key.vs.tess_points = tes->tess_points;
         /* feedback from the last stage: the geometry program's after the evaluation one */
         key.vs.tess_xfb = ctx->xfb_stores && !gs;
         key.vs.gs_xfb = ctx->xfb_stores && gs;
      }
      /* the merged program's image units after the vertex program's (stage0_append) */
      if (!key.vs.compute)
         key.vs.image_faces =
            image_faces(ctx, 0, ctx->vs->flat_images |
                                (gs ? gs->flat_images << key.vs.gs_images : 0) |
                                (ctx->tess_pass == 1 ? ctx->tcs->flat_images << key.vs.tcs_images
                                                     : 0));
      if (key.vs.flat_prim && indirect) {
         /* the flat variants read the indices and list each corner: counts on the CPU */
         mesa_loge_once("psp2sgx: an indirect draw with flat varyings: dropped");
         return;
      }
      /* an indexed draw's feedback: its corners listed (sgx_nir_listed_vertex) */
      if (key.vs.flat_prim || gs || ctx->tess_pass == 1 || (xfb && info->index_size)) {
         for (unsigned a = 0; ctx->vtx && a < ctx->vtx->num; a++)
            if (ctx->vtx->e[a].instance_divisor)
               key.vs.instance_attribs |= (uint16_t)(1u << a);
         /* as prepare_indices leaves them: 8-bit indices copied as 16 */
         if (info->index_size)
            key.vs.flat_index = info->index_size == 4 ? 4 : 2;
      }
      key.vs.xfb_discard = (xfb || ctx->xfb_stores || stores) &&
                           ctx->rasterizer->base.rasterizer_discard;
      d.vs = psp2sgx_get_variant(ctx, ctx->vs, &key);
      if (simple_vs && d.vs && d.vs->shader) {
         const unsigned slot = ctx->vs_vcache_next++ & (PSP2SGX_VCACHE_SIZE - 1);
         ctx->vs_vcache[slot].prog = ctx->vs;
         ctx->vs_vcache[slot].vtx = ctx->vtx;
         ctx->vs_vcache[slot].variant = d.vs;
         ctx->vs_vcache[slot].flat_mask = vs_flat_mask;
         ctx->vs_vcache[slot].flat_scalar_mask = vs_flat_scalar_mask;
         ctx->vs_vcache[slot].meta = vs_meta;
         ctx->vs_vcache_mru = (uint8_t)slot;
      }
   }

   const bool simple_fs = !ctx->fs->flat_images && !ctx->fs->formatless_images;
   const uint8_t fs_clip_dist = ctx->vs ? ctx->vs->clip_dist_mask : 0;
   const bool fs_face_swap = ctx->fs->reads_face && ctx->rasterizer->base.front_ccw;
   const uint16_t fs_ubo_mask =
      ctx->fs->ubo_slots > 1 ? ubo_cpu_mask(ctx, 1, ctx->fs->ubo_slots) : 0;
   const bool fs_tint_unorm =
      ctx->fs->tint_uniform_slot >= 0 ? fs_tint_is_unorm(ctx) : false;
   STATIC_ASSERT(sizeof(ctx->fs_vcache[0]) == 16);
   const uint32_t fs_meta = (uint32_t)fs_clip_dist |
                            (fs_face_swap ? (1u << 8) : 0u) |
                            (fs_tint_unorm ? (1u << 9) : 0u) |
                            ((uint32_t)fs_ubo_mask << 16);
   d.fs = NULL;
   if (likely(simple_fs)) {
      const unsigned mru = ctx->fs_vcache_mru;
      const struct psp2sgx_fs_vcache_entry *e = &ctx->fs_vcache[mru];
      if (likely(e->prog == ctx->fs && e->blend == ctx->blend &&
                 e->meta == fs_meta)) {
         d.fs = e->variant;
      } else {
         for (unsigned off = 1; off < PSP2SGX_VCACHE_SIZE; off++) {
            const unsigned c = (mru + off) & (PSP2SGX_VCACHE_SIZE - 1);
            e = &ctx->fs_vcache[c];
            if (e->prog == ctx->fs && e->blend == ctx->blend &&
                e->meta == fs_meta) {
               d.fs = e->variant;
               ctx->fs_vcache_mru = (uint8_t)c;
               break;
            }
         }
      }
   }
   if (unlikely(!d.fs)) {
      fs_key(ctx, &key);
      d.fs = psp2sgx_get_variant(ctx, ctx->fs, &key);
      if (simple_fs && d.fs && d.fs->shader) {
         const unsigned slot = ctx->fs_vcache_next++ & (PSP2SGX_VCACHE_SIZE - 1);
         ctx->fs_vcache[slot].prog = ctx->fs;
         ctx->fs_vcache[slot].blend = ctx->blend;
         ctx->fs_vcache[slot].variant = d.fs;
         ctx->fs_vcache[slot].meta = fs_meta;
         ctx->fs_vcache_mru = (uint8_t)slot;
      }
   }
   ctx->dirty &= ~(PSP2SGX_DIRTY_PROGRAM | PSP2SGX_DIRTY_VERTEX |
                   PSP2SGX_DIRTY_FRAMEBUFFER | PSP2SGX_DIRTY_BLEND |
                   PSP2SGX_DIRTY_ZSA | PSP2SGX_DIRTY_RASTERIZER |
                   PSP2SGX_DIRTY_VS_TEX | PSP2SGX_DIRTY_FS_TEX);
   if (!d.vs || !d.vs->shader || !d.fs || !d.fs->shader)
      return;           /* reported when the variant failed to compile */
   if (!link_varyings(ctx, &d, NULL))
      return;           /* reported there */

   /* the depth-stencil buffer the pending render wrote, sampled (a Vulkan input attachment
    * of it): it lives in the ISP until the render stores it, so that render goes first */
   if (ctx->job && ctx->job->zs_written && samples_texture(ctx, ctx->job->zsbuf.texture))
      psp2sgx_flush(ctx, NULL);
   /* the numbers written by the pending render (transform feedback): it goes first */
   if (indirect && ctx->job &&
       psp2sgx_job_uses_bo(ctx->job, psp2sgx_resource(indirect->buffer)->bo, true))
      psp2sgx_flush(ctx, NULL);
   job = psp2sgx_get_job(ctx);
   if (!job) {
      mesa_loge_once("psp2sgx: no job for a draw: dropped");
      return;
   }
   if (!scissor_mask(ctx, job)) {
      mesa_loge_once("psp2sgx: the scissor's mask update failed");
      return;
   }
   d.prim = info->mode;
   d.count = xfb ? u_prims_for_vertices(info->mode, draw->count) * vpp : draw->count;
   /* a geometry draw's corners an input primitive makes: every invocation's primitive
    * slots, each its corners (sgx_nir_gs.c) */
   uint32_t corners = 0;

   if (gs) {
      d.prim = gs->gs_out_prim == MESA_PRIM_POINTS ? MESA_PRIM_POINTS :
               gs->gs_out_prim == MESA_PRIM_LINE_STRIP ? MESA_PRIM_LINES : MESA_PRIM_TRIANGLES;
      corners = gs->gs_invocations * sgx_gs_slots(gs->gs_out_prim, gs->gs_max_vertices) *
                mesa_vertices_per_prim(d.prim);

      /* an indirect one's from its count on the GPU (indirect_patch) */
      d.gs_prims = indirect ? 0 : u_decomposed_prims_for_vertices(info->mode, draw->count);
      const uint64_t n = indirect ? PSP2SGX_SEQ_INDICES : (uint64_t)d.gs_prims * corners;

      if (!n)
         return;
      if (n > 0x3fffff) {
         mesa_loge_once("psp2sgx: a geometry program's draw of %llu vertices",
                        (unsigned long long)n);
         return;
      }
      d.count = (uint32_t)n;
   }
   if (ctx->tess_pass == 1) {
      /* the control pass: each patch's invocations (its instance the patch), all in one
       * for a program with barriers */
      d.prim = MESA_PRIM_POINTS;
      d.count = ctx->tcs->tcs_serial ? 1 : ctx->tcs->tess_out;
   }
   d.instances = indirect ? 1 : info->instance_count;
   d.indirect = indirect ? &ind : NULL;
   d.max_instances = 0x10000;
   d.max_vertices = UINT32_MAX;
   if (xfb) {
      /* a vertex's place in the buffers is a mad.i32 of 16 bits */
      if ((uint64_t)d.count * d.instances > 0x10000) {
         mesa_loge_once("psp2sgx: transform feedback of %u x %u vertices", d.count,
                        d.instances);
         return;
      }
      ctx->xfb_vertices = d.count;
      /* ES 3.2 has no error for a draw the buffers cannot take (Mesa checks ES 3.0's
       * only without OES_geometry_shader): its whole primitives that fit are stored */
      uint32_t fit = d.count * d.instances / vpp;

      u_foreach_bit(b, ctx->vs->xfb_buffers) {
         if (b >= ctx->num_so_targets || !ctx->so_targets[b])
            return;
         const struct psp2sgx_so_target *t = (struct psp2sgx_so_target *)ctx->so_targets[b];

         fit = MIN2(fit, (t->base.buffer_size - MIN2(t->filled, t->base.buffer_size)) /
                         (ctx->vs->xfb_stride[b] * vpp));
         psp2sgx_job_add_bo_ta(job, psp2sgx_resource(ctx->so_targets[b]->buffer)->bo, true);
      }
      ctx->xfb_limit = fit * vpp;
   }
   d.first = info->index_size ? (uint32_t)draw->index_bias : draw->start;
   d.first_instance = info->start_instance;
   /* the index list counts every instance's indices in 22 bits, and the
    * vertex PDS multiplies IR1's low half */
   if ((uint64_t)d.count * d.instances > 0x3fffff || d.instances > 0x10000) {
      mesa_loge_once("psp2sgx: an instanced draw of %u x %u vertices is too large",
                     d.count, d.instances);
      return;
   }
   if (!prepare_indices(ctx, job, info, draw, &d)) {
      mesa_loge_once("psp2sgx: vertex input not supported");
      return;
   }
   /* an indexed flat variant reads the indices itself (SGX_SA_INDEX) and
    * the VDM lists the corners in order: no vertex shared, IR0 the place */
   uint32_t flat_indices = 0;

   if (d.vs->shader->loads_indices || gs || ctx->tess_pass == 1 || (xfb && info->index_size)) {
      /* a geometry variant's list: the output corners in order (the variant reads the
       * draw's indices itself when it reads any) */
      flat_indices = d.vs->shader->loads_indices ? d.index_address : 0;
      assert(d.index_size == 2 || !(flat_indices & 3));
      if (!sequential_indices(ctx, job, d.count, &d)) {
         mesa_loge_once("psp2sgx: vertex input not supported");
         return;
      }
   }
   if (!prepare_fetch(ctx, job, info, draw, &d)) {
      mesa_loge_once("psp2sgx: vertex input not supported");
      return;
   }
   if (indirect)
      ind.blocks = indirect_blocks(info, &d, gs != NULL);
   d.vs_sa_address = build_sa_images(ctx, job, d.vs->shader, 0, &d, flat_indices, &d.vs_sa_fresh);
   d.fs_sa_address = build_sa_images(ctx, job, d.fs->shader, 1, &d, 0, &d.fs_sa_fresh);
   /* an image that could not be made (a texture's words, a full arena)
    * would be read from address 0 */
   bool pds_tex_ok = true;
   for (unsigned t = 0; t < d.fs->shader->num_pds_tex; t++) {
      if (!texture_state(ctx, job, 1, d.fs->shader->pds_tex[t].unit, d.pds_tex[t], false)) {
         pds_tex_ok = false;
         break;
      }
   }
   if ((d.vs->shader->num_sa && !d.vs_sa_address) ||
       (d.fs->shader->num_sa && !d.fs_sa_address) || !pds_tex_ok) {
      mesa_loge_once("psp2sgx: a draw's secondary attributes could not be made: dropped");
      return;
   }
   raster_state(ctx, &d);
   if (d.raster->depth_test || d.raster->stencil)
      job->zs_used = job->zs_store = true;
   if (d.raster->depth_write || d.raster->stencil)
      job->zs_written = true;
   if (unlikely(!ctx->dispatching && ctx->vis_query && !ctx->queries_off)) {
      const int vis_slot = psp2sgx_query_vis_slot(ctx);

      if (vis_slot >= 0) {
         d.vis = (uint16_t)(vis_slot + 1);
         psp2sgx_job_add_bo(job, ctx->vis_bo, true);
      }
   }
   if (job->ta_wait_3d_img &&
       (ctx->dispatching || ctx->gs || ctx->tcs || ctx->tes ||
        (ctx->vs && (ctx->vs->tex_units || ctx->vs->images))))
      job->ta_wait_3d = true;
   if (!psp2sgx_job_draw(job, &d)) {
      mesa_loge_once("psp2sgx: draw dropped");
      return;
   }
   if (indirect && !indirect_patch(ctx, job, info, indirect, &d, &ind, corners, flat_indices))
      mesa_loge_once("psp2sgx: an indirect draw's patch failed: the draw draws nothing");
   if (xfb) {
      u_foreach_bit(b, ctx->vs->xfb_buffers)
         ((struct psp2sgx_so_target *)ctx->so_targets[b])->filled +=
            ctx->xfb_limit * ctx->vs->xfb_stride[b];
      psp2sgx_query_prims(ctx, ctx->xfb_limit / vpp, true);
   }
   if (ctx->dispatching && (ctx->screen->debug & PSP2SGX_DEBUG_JOBS))
      fprintf(ctx->screen->debug_out, "psp2sgx: a dispatch's draw of %u x %u into job %p\n",
              d.count, d.instances, (void *)job);
   /* nothing in a draw may flush the job it is built into */
   assert(ctx->job == job);
}

/* The clear colour as the target stores it: the U8888 forms as o0 holds
 * them, a word target's word (floats, or RGB10_A2UI's integers) */
static uint32_t
pack_clear(enum pipe_format format, const union pipe_color_union *color)
{
   const struct psp2sgx_rt_format *f = psp2sgx_rt_format(format);
   union util_color uc;

   if (f && f->word) {
      uint32_t word = 0;

      util_format_pack_rgba(format, &word, color, 1);
      return word;
   }
   /* All non-word PBE targets (RGBA8/BGRA8 UNORM+SRGB, R8/R8G8, B5G6R5/B5G5R5A1/B4G4R4A4)
    * receive R,G,B,A bytes in o0; the PBE applies swap_rb and 16-bit down-packing. */
   const float c[4] = {
      color->f[0], color->f[1], color->f[2],
      (f && f->no_alpha) ? 1.0f : color->f[3],
   };
   util_pack_color(c, (f && f->srgb) ? PIPE_FORMAT_R8G8B8A8_SRGB
                                     : PIPE_FORMAT_R8G8B8A8_UNORM, &uc);
   return uc.ui[0];
}

/*
 * The ISP has no clear: a tile starts from the render's background object,
 * and a tile no primitive reaches is skipped whole and keeps what memory
 * holds (a: DevKit, 2026-11-23: the launcher's drawer left its earlier
 * frames in every tile the current one did not draw in).  So a colour clear
 * is the background colour and a quad of that colour over the target, which
 * puts geometry in every tile.
 */
/* the state a blitter draw replaces */
static void
blitter_save(struct psp2sgx_context *ctx)
{
   struct blitter_context *blitter = ctx->blitter;
   struct pipe_constant_buffer cb = {
      .buffer = ctx->constbuf[1][0].buffer,
      .buffer_offset = ctx->constbuf[1][0].offset,
      .buffer_size = ctx->constbuf[1][0].size,
      .user_buffer = ctx->constbuf[1][0].user,
   };

   util_blitter_save_vertex_buffers(blitter, ctx->vertex_buffers,
                                    ctx->num_vertex_buffers);
   util_blitter_save_vertex_elements(blitter, ctx->vtx);
   util_blitter_save_vertex_shader(blitter, ctx->vs);
   util_blitter_save_geometry_shader(blitter, ctx->gs);
   util_blitter_save_tessctrl_shader(blitter, ctx->tcs);
   util_blitter_save_tesseval_shader(blitter, ctx->tes);
   util_blitter_save_so_targets(blitter, ctx->num_so_targets, ctx->so_targets,
                                MESA_PRIM_UNKNOWN);
   util_blitter_save_rasterizer(blitter, ctx->rasterizer);
   util_blitter_save_viewport(blitter, &ctx->viewport);
   util_blitter_save_scissor(blitter, &ctx->scissor);
   util_blitter_save_fragment_shader(blitter, ctx->fs);
   util_blitter_save_blend(blitter, ctx->blend);
   util_blitter_save_depth_stencil_alpha(blitter, ctx->zsa);
   util_blitter_save_stencil_ref(blitter, &ctx->stencil_ref);
   util_blitter_save_sample_mask(blitter, ctx->sample_mask, 0);
   util_blitter_save_fragment_constant_buffer_slot(blitter, &cb);
}

static void
clear_quad(struct psp2sgx_context *ctx, unsigned buffers, const union pipe_color_union *color)
{
   blitter_save(ctx);
   util_blitter_clear(ctx->blitter, ctx->framebuffer.width, ctx->framebuffer.height,
                      1, buffers, color, 1.0, 0, false);
}

static void
clear(struct pipe_context *pctx, unsigned buffers, uint32_t color_clear_mask,
      uint8_t stencil_clear_mask, const struct pipe_scissor_state *scissor,
      const union pipe_color_union *color, double depth, unsigned stencil)
{
   struct psp2sgx_context *ctx = psp2sgx_context(pctx);

   /* a layered framebuffer's clear clears every layer */
   if (ctx->fb_layers > 1 && !ctx->layer_held) {
      ctx->layer_held = true;
      for (unsigned l = 0; l < ctx->fb_layers; l++) {
         psp2sgx_set_fb_layer(ctx, l);
         clear(pctx, buffers, color_clear_mask, stencil_clear_mask, scissor, color, depth,
               stencil);
      }
      ctx->layer_held = false;
      return;
   }
   bool colour = (buffers & PIPE_CLEAR_COLOR0) &&
                 ctx->framebuffer.cbufs[0].texture;
   unsigned colours = 0;
   unsigned zs = ctx->framebuffer.zsbuf.texture ? buffers & PIPE_CLEAR_DEPTHSTENCIL : 0;

   /* every colour buffer cleared goes into the clear quad */
   for (unsigned i = 0; i < ctx->framebuffer.nr_cbufs && i < SGX_MAX_RTS; i++)
      if ((buffers & (PIPE_CLEAR_COLOR0 << i)) && ctx->framebuffer.cbufs[i].texture)
         colours |= PIPE_CLEAR_COLOR0 << i;
   bool zs_background = false;
   struct psp2sgx_job *job;

   /* A rectangle of the targets (sgxv's render areas and cleared rectangles): its quads
    * alone, in the render as it is. The background would start every tile the render
    * reaches from the clear's values, outside the rectangle too */
   if (scissor && (scissor->minx || scissor->miny || scissor->maxx < ctx->framebuffer.width ||
                   scissor->maxy < ctx->framebuffer.height)) {
      if (!psp2sgx_get_job(ctx))
         return;
      ctx->clear_rect = scissor;
      ctx->clip_dirty = ctx->raster_dirty = true;
      if (colours)
         clear_quad(ctx, colours, color);
      if (zs) {
         blitter_save(ctx);
         util_blitter_clear(ctx->blitter, ctx->framebuffer.width, ctx->framebuffer.height,
                            1, zs, color, depth, stencil, false);
      }
      ctx->clear_rect = NULL;
      ctx->clip_dirty = ctx->raster_dirty = true;
      return;
   }

   /* Depth and stencil start from the background's values beside a colour clear
    * or on a depth-only framebuffer (PROCESSEMPTY writes every tile via ZLS),
    * when all present depth/stencil channels are cleared. Any other clear is a
    * quad that writes them. */
   if (zs) {
      bool has_s = util_format_has_stencil(
         util_format_description(ctx->framebuffer.zsbuf.texture->format));
      bool has_cbuf = false;
      for (unsigned i = 0; i < ctx->framebuffer.nr_cbufs && i < SGX_MAX_RTS; i++) {
         if (ctx->framebuffer.cbufs[i].texture) {
            has_cbuf = true;
            break;
         }
      }

      zs_background = (colour || !has_cbuf) && (zs & PIPE_CLEAR_DEPTH) &&
                      (!has_s || (zs & PIPE_CLEAR_STENCIL));
   }
   /* A full-target background clear starts a new render after prior draws. */
   if ((colour || zs_background) && ctx->job &&
       (ctx->job->num_draws > ctx->job->clear_draws ||
        ctx->job->clear_draws ||
        (colour && ctx->job->clear_color &&
         ((color_clear_mask & 0xfu) != 0xfu ||
          colours != PIPE_CLEAR_COLOR0))))
      psp2sgx_flush(ctx, NULL);
   job = psp2sgx_get_job(ctx);
   if (!job)
      return;
   if (zs_background) {
      if (zs & PIPE_CLEAR_DEPTH) {
         job->clear_depth = true;
         job->clear_z = (float)depth;
      }
      if (zs & PIPE_CLEAR_STENCIL) {
         /* a partial write mask is drawn as a quad by the state tracker */
         assert(stencil_clear_mask == 0xff);
         job->clear_stencil = true;
         job->clear_s = (uint8_t)stencil;
      }
      job->zs_used = job->zs_store = job->zs_written = true;
   }
   bool skip_clear_quad = false;
   if (colour) {
      const struct psp2sgx_rt_format *f = psp2sgx_rt_format(ctx->framebuffer.cbufs[0].format);

      job->clear_color = true;
      /* the background's colour, for a target the PBE stores */
      job->clear_value = f && f->pbe ?
                         pack_clear(ctx->framebuffer.cbufs[0].format, color) : 0;
      if (f && f->pbe && colours == PIPE_CLEAR_COLOR0 &&
          ctx->framebuffer.nr_cbufs == 1 && (color_clear_mask & 0xfu) == 0xfu &&
          !psp2sgx_resource(ctx->framebuffer.cbufs[0].texture)->samples_kept)
         skip_clear_quad = true;
   }
   if (colours && !skip_clear_quad) {
      clear_quad(ctx, colours, color);
      /* the quad came through draw_vbo into this job */
      if (colour && ctx->job == job)
         job->clear_draws = job->num_draws;
   }
   if (zs && !zs_background) {
      blitter_save(ctx);
      util_blitter_clear(ctx->blitter, ctx->framebuffer.width, ctx->framebuffer.height,
                         1, zs, color, depth, stencil, false);
   }
}

static void
blitter_save_clear(struct psp2sgx_context *ctx)
{
   blitter_save(ctx);
   util_blitter_save_framebuffer(ctx->blitter, &ctx->framebuffer);
}

/*
 * A rectangle of a colour buffer: the blitter's quad of the colour.  A
 * twiddled cube face takes no render: the quad goes into a linear texture
 * of the level, which the 2D unit copies in whole (out first when the
 * rectangle leaves some of the level as it is), as a blit into one does.
 */
static void
clear_render_target(struct pipe_context *pctx, struct pipe_surface *dst,
                    const union pipe_color_union *color, unsigned x, unsigned y,
                    unsigned w, unsigned h, bool render_condition_enabled)
{
   struct psp2sgx_context *ctx = psp2sgx_context(pctx);
   struct psp2sgx_resource *rsc = psp2sgx_resource(dst->texture);

   if (!rsc->twiddled) {
      blitter_save_clear(ctx);
      util_blitter_clear_render_target(ctx->blitter, dst, color, x, y, w, h);
      return;
   }
   const unsigned side = u_minify(rsc->base.width0, dst->level);
   const struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D,
      .format = rsc->base.format,
      .width0 = side,
      .height0 = side,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW,
   };
   struct pipe_resource *lin = pctx->screen->resource_create(pctx->screen, &templ);
   const bool whole = x == 0 && y == 0 && w == side && h == side;

   if (!lin)
      return;
   struct pipe_surface surf = {
      .format = dst->format,
      .texture = lin,
   };

   if (whole || psp2sgx_twiddled_level_copy(ctx, rsc, dst->level, dst->first_layer,
                                            psp2sgx_resource(lin), false)) {
      blitter_save_clear(ctx);
      util_blitter_clear_render_target(ctx->blitter, &surf, color, x, y, w, h);
      psp2sgx_twiddled_level_copy(ctx, rsc, dst->level, dst->first_layer,
                                  psp2sgx_resource(lin), true);
   }
   pipe_resource_reference(&lin, NULL);
}

static void
clear_depth_stencil(struct pipe_context *pctx, struct pipe_surface *dst,
                    unsigned buffers, double depth, unsigned stencil,
                    unsigned x, unsigned y, unsigned w, unsigned h,
                    bool render_condition_enabled)
{
   struct psp2sgx_context *ctx = psp2sgx_context(pctx);

   /* the blitter's quad at the depth: the render loads the buffer and stores it (ZLS) */
   blitter_save_clear(ctx);
   util_blitter_clear_depth_stencil(ctx->blitter, dst, buffers, depth, stencil, x, y, w, h);
}

static void
blitter_save_blit(struct psp2sgx_context *ctx)
{
   blitter_save(ctx);
   util_blitter_save_framebuffer(ctx->blitter, &ctx->framebuffer);
   util_blitter_save_fragment_sampler_states(ctx->blitter, ctx->num_samplers[1],
                                             (void **)ctx->samplers[1]);
   util_blitter_save_fragment_sampler_views(ctx->blitter, ctx->num_views[1], ctx->views[1]);
}

/*
 * A blit as u_blitter's textured quads. An array's layers and a 3D texture's slices go one
 * at a time through a 2D view of each: u_blitter's texel fetches take the layer from an
 * iterated coordinate, and the TSP returns a constant just short of itself, truncated
 * (docs/sgx/tsp.md): layer 8 read as 7 (ga34 gltest ci:1), and the array read at level 0
 * stopped the GPU (ci:0, dEQP copy_image into float textures).
 */
static void
blitter_blit(struct psp2sgx_context *ctx, const struct pipe_blit_info *info)
{
   struct pipe_resource *src = info->src.resource;

   if ((src->target != PIPE_TEXTURE_2D_ARRAY && src->target != PIPE_TEXTURE_3D) ||
       info->src.box.depth != info->dst.box.depth) {
      blitter_save_blit(ctx);
      util_blitter_blit(ctx->blitter, info, NULL);
      return;
   }
   for (int i = 0; i < info->dst.box.depth; i++) {
      struct pipe_surface dst_templ;
      struct pipe_sampler_view src_templ, *view;
      struct pipe_box sbox = info->src.box, dbox = info->dst.box;

      util_blitter_default_dst_texture(&dst_templ, info->dst.resource, info->dst.level,
                                       info->dst.box.z + i);
      dst_templ.format = info->dst.format;
      util_blitter_default_src_texture(ctx->blitter, &src_templ, src, info->src.level);
      src_templ.format = info->src.format;
      src_templ.target = PIPE_TEXTURE_2D;
      src_templ.u.tex.first_layer = src_templ.u.tex.last_layer = info->src.box.z + i;
      if (info->swizzle_enable) {
         src_templ.swizzle_r = info->swizzle[0];
         src_templ.swizzle_g = info->swizzle[1];
         src_templ.swizzle_b = info->swizzle[2];
         src_templ.swizzle_a = info->swizzle[3];
      }
      sbox.z = dbox.z = 0;
      sbox.depth = dbox.depth = 1;
      view = ctx->base.create_sampler_view(&ctx->base, src, &src_templ);
      if (!view)
         return;
      blitter_save_blit(ctx);
      util_blitter_blit_generic(ctx->blitter, &dst_templ, &dbox, view, &sbox, src->width0,
                                src->height0, info->mask, info->filter,
                                info->scissor_enable ? &info->scissor : NULL,
                                info->alpha_blend, info->sample0_only, info->dst_sample, NULL);
      pipe_sampler_view_reference(&view, NULL);
   }
}

/*
 * A blit from or into a multisampled colour buffer. Such a buffer holds the
 * pixels the PBE averaged at its renders' ends (psp2sgx_render.c), so the
 * resolve ES 3.0 asks of glBlitFramebuffer (the same rectangle, the same
 * format, no scaling) is a copy of the rectangle, as is the window system's
 * resolve of its back buffer: the 2D unit's, in order with the renders.
 * Depth and stencil keep every sample and are not blitted (no depth blit is:
 * the programs write no depth).
 */
static bool
blit_samples(struct psp2sgx_context *ctx, const struct pipe_blit_info *info)
{
   struct psp2sgx_resource *src = psp2sgx_resource(info->src.resource);
   struct psp2sgx_resource *dst = psp2sgx_resource(info->dst.resource);
   const unsigned fmt_mask = util_format_get_mask(info->dst.format);
   int x0 = info->dst.box.x, y0 = info->dst.box.y;
   int x1 = x0 + info->dst.box.width, y1 = y0 + info->dst.box.height;

   if ((info->mask & PIPE_MASK_ZS) || (info->mask & fmt_mask) != fmt_mask ||
       info->src.box.width != info->dst.box.width ||
       info->src.box.height != info->dst.box.height || info->dst.box.depth != 1 ||
       info->alpha_blend || info->swizzle_enable || info->num_window_rectangles ||
       src->cpp != dst->cpp || src->planes || dst->planes || src->twiddled || dst->twiddled ||
       !psp2sgx_ptla_copies(src->cpp) ||
       util_format_get_blocksize(info->src.format) != src->cpp ||
       util_format_get_blocksize(info->dst.format) != dst->cpp ||
       (info->src.format != info->dst.format &&
        !util_is_format_compatible(util_format_description(info->src.format),
                                   util_format_description(info->dst.format))))
      return false;
   if (info->scissor_enable) {
      x0 = MAX2(x0, (int)info->scissor.minx);
      y0 = MAX2(y0, (int)info->scissor.miny);
      x1 = MIN2(x1, (int)info->scissor.maxx);
      y1 = MIN2(y1, (int)info->scissor.maxy);
      if (x1 <= x0 || y1 <= y0)
         return true;
   }
   const int sx = info->src.box.x + x0 - info->dst.box.x;
   const int sy = info->src.box.y + y0 - info->dst.box.y;

   /* the state tracker clipped both rectangles to their buffers */
   assert(x0 >= 0 && y0 >= 0 && sx >= 0 && sy >= 0);
   assert(x1 <= (int)u_minify(dst->base.width0, info->dst.level) &&
          y1 <= (int)u_minify(dst->base.height0, info->dst.level));
   const struct psp2sgx_ptla_surface s = {
      src->bo, src->offset[info->src.level] + info->src.box.z * src->slice_size[info->src.level],
      src->stride[info->src.level], PSP2SGX_PTLA_STRIDED,
   };
   const struct psp2sgx_ptla_surface d = {
      dst->bo, dst->offset[info->dst.level] + info->dst.box.z * dst->slice_size[info->dst.level],
      dst->stride[info->dst.level], PSP2SGX_PTLA_STRIDED,
   };

   return psp2sgx_ptla_copy(ctx, src->cpp, &d, (unsigned)x0, (unsigned)y0, &s, (unsigned)sx,
                            (unsigned)sy, (unsigned)(x1 - x0), (unsigned)(y1 - y0));
}

/*
 * A blit into a twiddled cube face: no render goes there, so the quad is
 * drawn into a linear texture of the level, which the 2D unit copies in
 * whole, and out first when the blit leaves some of the level as it is.
 */
static void
blit_twiddled(struct psp2sgx_context *ctx, const struct pipe_blit_info *info)
{
   struct pipe_screen *pscreen = ctx->base.screen;
   struct psp2sgx_resource *rsc = psp2sgx_resource(info->dst.resource);
   const unsigned side = u_minify(rsc->base.width0, info->dst.level);
   const struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D,
      .format = rsc->base.format,
      .width0 = side,
      .height0 = side,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW,
   };
   struct pipe_resource *lin = pscreen->resource_create(pscreen, &templ);
   struct pipe_blit_info to_lin = *info;
   const bool whole = info->dst.box.x == 0 && info->dst.box.y == 0 &&
                      info->dst.box.width == (int)side &&
                      info->dst.box.height == (int)side && !info->scissor_enable &&
                      !info->alpha_blend && (info->mask & PIPE_MASK_RGBA) == PIPE_MASK_RGBA;

   if (!lin)
      return;
   to_lin.dst.resource = lin;
   to_lin.dst.level = 0;
   to_lin.dst.box.z = 0;
   if (whole || psp2sgx_twiddled_level_copy(ctx, rsc, info->dst.level, info->dst.box.z,
                                            psp2sgx_resource(lin), false)) {
      blitter_blit(ctx, &to_lin);
      psp2sgx_twiddled_level_copy(ctx, rsc, info->dst.level, info->dst.box.z,
                                  psp2sgx_resource(lin), true);
   }
   pipe_resource_reference(&lin, NULL);
}

static void
blit(struct pipe_context *pctx, const struct pipe_blit_info *info)
{
   struct psp2sgx_context *ctx = psp2sgx_context(pctx);

   if (info->src.resource->nr_samples > 1 || info->dst.resource->nr_samples > 1) {
      /* a texture that keeps its samples resolves in a program: u_blitter's
       * average of each pixel's texelFetches (sgx_nir.c lower_ms) */
      if (psp2sgx_resource(info->src.resource)->samples_kept &&
          info->dst.resource->nr_samples <= 1 && !psp2sgx_resource(info->dst.resource)->twiddled &&
          util_blitter_is_blit_supported(ctx->blitter, info)) {
         blitter_blit(ctx, info);
         return;
      }
      if (!blit_samples(ctx, info))
         mesa_loge_once("psp2sgx: multisample blit %s -> %s (mask 0x%x) not supported",
                        util_format_short_name(info->src.format),
                        util_format_short_name(info->dst.format), info->mask);
      return;
   }
   /* same formats, no scaling: a copy; the rest a textured quad */
   if (util_try_blit_via_copy_region(pctx, info, false))
      return;
   /* one format both sides, of the resources' texel sizes: their bytes, whatever the
    * resources' formats (st's copies between formats blit in canonical formats, R16G16_UNORM
    * among them, which no target renders); depth and stencil excepted, whose formats pick
    * the parts a blit writes */
   if (info->src.format == info->dst.format &&
       !util_format_is_depth_or_stencil(info->src.resource->format) &&
       !util_format_is_depth_or_stencil(info->dst.resource->format) &&
       util_format_get_blocksize(info->src.format) ==
          util_format_get_blocksize(info->src.resource->format) &&
       util_format_get_blocksize(info->dst.format) ==
          util_format_get_blocksize(info->dst.resource->format) &&
       util_can_blit_via_copy_region(info, true, false)) {
      pctx->resource_copy_region(pctx, info->dst.resource, info->dst.level, info->dst.box.x,
                                 info->dst.box.y, info->dst.box.z, info->src.resource,
                                 info->src.level, &info->src.box);
      return;
   }
   const struct psp2sgx_texture_format *stf = psp2sgx_texture_format(info->src.format);
   bool blit_ok = util_blitter_is_blit_supported(ctx->blitter, info);
   if (!blit_ok && ctx->is_vulkan && stf && stf->vulkan &&
       !(info->mask & PIPE_MASK_S) &&
       psp2sgx_is_format_supported(NULL, info->src.format, info->src.resource->target,
                                   info->src.resource->nr_samples,
                                   info->src.resource->nr_storage_samples,
                                   PIPE_BIND_SAMPLER_VIEW) &&
       psp2sgx_is_format_supported(NULL, info->dst.format, info->dst.resource->target,
                                   info->dst.resource->nr_samples,
                                   info->dst.resource->nr_storage_samples,
                                   util_format_is_depth_or_stencil(info->dst.format)
                                      ? PIPE_BIND_DEPTH_STENCIL
                                      : PIPE_BIND_RENDER_TARGET))
      blit_ok = true;
   if (!blit_ok) {
      mesa_loge_once("psp2sgx: blit %s -> %s not supported",
                     util_format_short_name(info->src.format),
                     util_format_short_name(info->dst.format));
      return;
   }
   if (psp2sgx_resource(info->dst.resource)->twiddled)
      blit_twiddled(ctx, info);
   else
      blitter_blit(ctx, info);
}

/*
 * ETC1 blocks from GL's order to the texture unit's: each 32-bit word byte
 * reversed (the colour word first, each a little-endian word: the Vita emulator
 * docs/sgx/textures.md), the words in the order the 2D unit twiddles into
 * the SWIZZLED layout.  The target is X = the level's blocks down by Y =
 * twice its blocks across, transposed: pixel (x, y) is word y & 1 of block
 * (y >> 1, x), the shadow's texel (y, x).  Morton over (x, y) with y in the
 * low bit is then word k of block (bx, by) at 2 * Morton(bx, by) + k, the
 * SWIZZLED place of the blocks' words (psp2sgx_resource.c
 * psp2sgx_blocks_twiddle).  The program fetches the word raw and stores it
 * to an R32_UINT target, both bit-exact paths.
 */
static void *
etc1_fs(struct psp2sgx_context *ctx)
{
   static const char text[] =
      "FRAG\n"
      "DCL IN[0], POSITION, LINEAR\n"
      "DCL OUT[0], COLOR\n"
      "DCL SAMP[0]\n"
      "DCL SVIEW[0], 2D, UINT\n"
      "DCL TEMP[0..2]\n"
      /* 8, 16, 0x00ff00ff, 0xff00ff00 */
      "IMM[0] UINT32 {8, 16, 16711935, 4278255360}\n"
      "IMM[1] UINT32 {0, 0, 0, 0}\n"
      "F2U TEMP[0].xy, IN[0].xyyy\n"
      "MOV TEMP[1].x, TEMP[0].yyyy\n"
      "MOV TEMP[1].y, TEMP[0].xxxx\n"
      "MOV TEMP[1].zw, IMM[1].xxxx\n"
      "TXF TEMP[0].x, TEMP[1], SAMP[0], 2D\n"
      "SHL TEMP[1].x, TEMP[0].xxxx, IMM[0].xxxx\n"
      "AND TEMP[1].x, TEMP[1].xxxx, IMM[0].wwww\n"
      "USHR TEMP[1].y, TEMP[0].xxxx, IMM[0].xxxx\n"
      "AND TEMP[1].y, TEMP[1].yyyy, IMM[0].zzzz\n"
      "OR TEMP[2].x, TEMP[1].xxxx, TEMP[1].yyyy\n"
      "SHL TEMP[1].x, TEMP[2].xxxx, IMM[0].yyyy\n"
      "USHR TEMP[1].y, TEMP[2].xxxx, IMM[0].yyyy\n"
      "OR OUT[0].x, TEMP[1].xxxx, TEMP[1].yyyy\n"
      "MOV OUT[0].yzw, IMM[1].xxxx\n"
      "END\n";
   struct tgsi_token tokens[1000];
   struct pipe_shader_state state = { 0 };

   if (!ctx->etc1_fs) {
      if (!tgsi_text_translate(text, tokens, ARRAY_SIZE(tokens)))
         return NULL;
      pipe_shader_state_from_tgsi(&state, tokens);
      ctx->etc1_fs = ctx->base.create_fs_state(&ctx->base, &state);
   }
   return ctx->etc1_fs;
}

/* BC blocks' order program (psp2sgx_etc2.h psp2sgx_bc_order_nir) for rsc's format */
static void *
bc_order_fs(struct psp2sgx_context *ctx, enum pipe_format format)
{
   const int kind = psp2sgx_etc2_kind(format);
   const unsigned k = util_format_get_blocksize(format) == 8 ? 0 :
                      kind == PSP2SGX_BC2 || kind == PSP2SGX_BC3 ? 2 : 1;

   if (!ctx->bc_order_fs[k]) {
      struct pipe_shader_state state = {
         .type = PIPE_SHADER_IR_NIR,
         .ir.nir = psp2sgx_bc_order_nir(k ? 4 : 2, k == 2, sgx_nir_options()),
      };

      ctx->bc_order_fs[k] = ctx->base.create_fs_state(&ctx->base, &state);
   }
   return ctx->bc_order_fs[k];
}

static void *
pvrtc_order_fs(struct psp2sgx_context *ctx, bool tall)
{
   if (!ctx->pvrtc_order_fs[tall]) {
      struct pipe_shader_state state = {
         .type = PIPE_SHADER_IR_NIR,
         .ir.nir = psp2sgx_pvrtc_order_nir(tall, sgx_nir_options()),
      };

      ctx->pvrtc_order_fs[tall] = ctx->base.create_fs_state(&ctx->base, &state);
   }
   return ctx->pvrtc_order_fs[tall];
}

bool
psp2sgx_blocks_upload(struct psp2sgx_context *ctx, struct psp2sgx_resource *rsc,
                    unsigned level, unsigned layer)
{
   struct pipe_context *pctx = &ctx->base;
   struct pipe_resource *shadow = rsc->shadow[level];
   const bool etc1 = rsc->base.format == PIPE_FORMAT_ETC1_RGB8;
   const bool pvrtc = psp2sgx_pvrtc(rsc->base.format);
   const unsigned bw = psp2sgx_level_blocks_x(&rsc->base, level);
   const unsigned bh = psp2sgx_level_blocks_y(&rsc->base, level);
   const unsigned hx = pvrtc ? psp2sgx_pvrtc_blocks_x(&rsc->base, level) : 0;
   const unsigned hy = pvrtc ? psp2sgx_pvrtc_blocks_y(&rsc->base, level) : 0;
   /* the words in the order the 2D unit twiddles into the level: 8-byte blocks
    * transposed, block (bx, by)'s words down column by, 16-byte ones as 2x2 squares;
    * a PVRTC1 level's in one row as the level holds them */
   const struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R32_UINT,
      .width0 = pvrtc ? 2 * hx * hy : rsc->cpp == 8 ? bh : 2 * bw,
      .height0 = (uint16_t)(pvrtc ? 1 : 2 * (rsc->cpp == 8 ? bw : bh)),
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW,
   };
   struct pipe_sampler_view vt, *view;
   struct pipe_resource *lin;
   void *fs;
   bool ok;

   if (!shadow)
      return false;
   /* PVRTC1's bytes are the level's SWIZZLED order already where it is two
    * blocks or more each way: the layer's rows copied as they are, one after the
    * other. One block wide and up to two high, its blocks are the shadow's
    * first. The others take the order program; a copy of one block a row (8
    * bytes wide, strides 16 and 8) once left the 2D unit busy (the Vita emulator
    * docs/sgx/ptla.md) */
   if (pvrtc && ((hx > 1 && hy > 1) || (hx == 1 && hy <= 2))) {
      const struct psp2sgx_resource *s = psp2sgx_resource(shadow);
      const bool whole = hx > 1;
      const unsigned words = whole ? bw * rsc->cpp / 4 : 2 * hy;
      const struct psp2sgx_ptla_surface src = {
         s->bo, s->offset[0] + layer * s->slice_size[0], s->stride[0], PSP2SGX_PTLA_STRIDED,
      };
      const struct psp2sgx_ptla_surface dst = {
         rsc->bo, layer * rsc->face_size + rsc->offset[level], words * 4, PSP2SGX_PTLA_STRIDED,
      };

      return psp2sgx_ptla_copy(ctx, 4, &dst, 0, 0, &src, 0, 0, words, whole ? bh : 1);
   }
   fs = pvrtc ? pvrtc_order_fs(ctx, hx == 1) : etc1 ? etc1_fs(ctx) :
                bc_order_fs(ctx, rsc->base.format);
   if (!fs)
      return false;
   lin = pctx->screen->resource_create(pctx->screen, &templ);
   if (!lin)
      return false;
   u_sampler_view_default_template(&vt, shadow, PIPE_FORMAT_R32_UINT);
   vt.target = PIPE_TEXTURE_2D;
   vt.u.tex.first_layer = vt.u.tex.last_layer = layer;
   view = pctx->create_sampler_view(pctx, shadow, &vt);
   if (!view) {
      pipe_resource_reference(&lin, NULL);
      return false;
   }
   struct pipe_surface surf = {
      .format = PIPE_FORMAT_R32_UINT,
      .texture = lin,
   };

   blitter_save_clear(ctx);
   util_blitter_save_fragment_sampler_states(ctx->blitter, ctx->num_samplers[1],
                                             (void **)ctx->samplers[1]);
   util_blitter_save_fragment_sampler_views(ctx->blitter, ctx->num_views[1], ctx->views[1]);
   pctx->set_sampler_views(pctx, MESA_SHADER_FRAGMENT, 0, 1, 0, &view);
   util_blitter_custom_shader(ctx->blitter, &surf, templ.width0, templ.height0, ctx->mask_vs,
                              fs);
   /* the custom draw restores neither the textures nor the constants: the
    * shadow's view left at unit 0 was what the next draw sampled (st binds
    * its views again only when they change), so unit 0 is cleared and the
    * saved views and samplers put back, none when none were saved */
   pctx->set_sampler_views(pctx, MESA_SHADER_FRAGMENT, 0, 0, 1, NULL);
   util_blitter_restore_textures(ctx->blitter);
   util_blitter_restore_constant_buffer_state(ctx->blitter);
   pipe_sampler_view_reference(&view, NULL);
   /* the 2D unit's copy follows the render: it flushes the job first */
   if (pvrtc) {
      const struct psp2sgx_resource *l = psp2sgx_resource(lin);
      const struct psp2sgx_ptla_surface src = {
         l->bo, l->offset[0], l->stride[0], PSP2SGX_PTLA_STRIDED,
      };
      const struct psp2sgx_ptla_surface dst = {
         rsc->bo, layer * rsc->face_size + rsc->offset[level], templ.width0 * 4,
         PSP2SGX_PTLA_STRIDED,
      };

      ok = psp2sgx_ptla_copy(ctx, 4, &dst, 0, 0, &src, 0, 0, templ.width0, 1);
   } else {
      ok = psp2sgx_blocks_twiddle(ctx, rsc, level, layer, psp2sgx_resource(lin));
   }
   pipe_resource_reference(&lin, NULL);
   return ok;
}

/*
 * One face or layer of an ETC2 or EAC level decoded from its shadow
 * (psp2sgx_etc2.c): a render of the level's texels, each pixel reading its
 * block's words, stored as the decoded format's bytes through an integer
 * target, bit-exact as the ETC1 copy's.  A 2D or array level takes the
 * render where it lies; a twiddled cube face, which no render stores
 * (blit_twiddled), takes it in a linear texture of the level that the 2D
 * unit twiddles in.  The level is decoded whole: the shadow holds it.
 */
bool
psp2sgx_etc2_upload(struct psp2sgx_context *ctx, struct psp2sgx_resource *rsc,
                    unsigned level, unsigned layer)
{
   struct pipe_context *pctx = &ctx->base;
   struct pipe_resource *shadow = rsc->shadow[level];
   const int kind = psp2sgx_etc2_kind(rsc->base.format);
   const enum pipe_format store = psp2sgx_etc2_store_format(rsc->base.format);
   const unsigned w = u_minify(rsc->base.width0, level), h = u_minify(rsc->base.height0, level);
   struct pipe_sampler_view vt, *view;
   struct pipe_resource *lin = NULL;
   bool ok = true;

   if (!shadow || kind < 0)
      return false;
   if (!ctx->etc2_fs[kind]) {
      struct pipe_shader_state state = {
         .type = PIPE_SHADER_IR_NIR,
         .ir.nir = psp2sgx_etc2_nir(kind, sgx_nir_options()),
      };

      ctx->etc2_fs[kind] = pctx->create_fs_state(pctx, &state);
      if (!ctx->etc2_fs[kind])
         return false;
   }
   if (rsc->twiddled) {
      const struct pipe_resource templ = {
         .target = PIPE_TEXTURE_2D,
         .format = store,
         .width0 = w,
         .height0 = h,
         .depth0 = 1,
         .array_size = 1,
         .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW,
      };

      lin = pctx->screen->resource_create(pctx->screen, &templ);
      if (!lin)
         return false;
   }
   u_sampler_view_default_template(&vt, shadow, PIPE_FORMAT_R32_UINT);
   vt.target = PIPE_TEXTURE_2D;
   vt.u.tex.first_layer = vt.u.tex.last_layer = layer;
   view = pctx->create_sampler_view(pctx, shadow, &vt);
   if (!view) {
      pipe_resource_reference(&lin, NULL);
      return false;
   }
   struct pipe_surface surf = {
      .format = store,
      .texture = lin ? lin : &rsc->base,
      .level = lin ? 0 : level,
      .first_layer = lin ? 0 : layer,
      .last_layer = lin ? 0 : layer,
   };

   blitter_save_clear(ctx);
   util_blitter_save_fragment_sampler_states(ctx->blitter, ctx->num_samplers[1],
                                             (void **)ctx->samplers[1]);
   util_blitter_save_fragment_sampler_views(ctx->blitter, ctx->num_views[1], ctx->views[1]);
   pctx->set_sampler_views(pctx, MESA_SHADER_FRAGMENT, 0, 1, 0, &view);
   util_blitter_custom_shader(ctx->blitter, &surf, w, h, ctx->mask_vs, ctx->etc2_fs[kind]);
   /* as psp2sgx_blocks_upload: unit 0 cleared, the saved views, samplers and
    * constants put back */
   pctx->set_sampler_views(pctx, MESA_SHADER_FRAGMENT, 0, 0, 1, NULL);
   util_blitter_restore_textures(ctx->blitter);
   util_blitter_restore_constant_buffer_state(ctx->blitter);
   pipe_sampler_view_reference(&view, NULL);
   if (lin) {
      /* the 2D unit's copy follows the render: it flushes the job first */
      ok = psp2sgx_twiddled_level_copy(ctx, rsc, level, layer, psp2sgx_resource(lin), true);
      pipe_resource_reference(&lin, NULL);
   }
   return ok;
}

void
psp2sgx_draw_init(struct pipe_context *pctx)
{
   pctx->draw_vbo = draw_vbo;
   pctx->clear = clear;
   pctx->clear_render_target = clear_render_target;
   pctx->clear_depth_stencil = clear_depth_stencil;
   pctx->blit = blit;
}
