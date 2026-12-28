/*
 * Copyright © 2026 Willi Ye
 * SPDX-License-Identifier: MIT
 *
 * Resources and transfers.
 *
 * The CPU maps every BO write-combined, in CDRAM or system memory alike,
 * so a transfer maps the BO directly after waiting for the GPU; nothing is
 * staged.
 */
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include "drm-uapi/drm_fourcc.h"
#include "pipe/p_defines.h"
#include "frontend/winsys_handle.h"
#include "renderonly/renderonly.h"
#include "util/log.h"
#include "util/format/u_format.h"
#include "util/u_inlines.h"
#include "util/u_math.h"
#include "util/u_memory.h"
#include "util/u_surface.h"
#include "util/u_transfer.h"

#include "psp2sgx_context.h"
#include "psp2sgx_etc2.h"
#include "psp2sgx_job.h"
#include "psp2sgx_formats.h"
#include "psp2sgx_ptla.h"
#include "psp2sgx_resource.h"
#include "psp2sgx_screen.h"

/*
 * A cube of square power-of-two faces whose texels the 2D unit copies
 * exactly is twiddled (CUBE, the SGX hardware notes): each face its
 * levels' Morton squares back to back; a mipmapped face holds its whole
 * chain to 1x1, in a slot rounded up to 2 KiB when over 8 texels a side.
 * The other faces touch (the PowerVR driver's rule for the same core).
 * Not 32-bit integer channels or RGB10_A2UI, which a read takes raw (SGX_TEX_RAW,
 * _RAW_1010102): the CUBE read has no raw form, so their faces are an array's six layers
 * (sgx_nir.c lower_cube_layers).
 */
static bool
twiddled_cube(const struct pipe_resource *prsc, unsigned cpp)
{
   const struct psp2sgx_texture_format *tf = psp2sgx_texture_format(prsc->format);

   return prsc->target == PIPE_TEXTURE_CUBE && prsc->width0 == prsc->height0 &&
          !(tf && (tf->kind == SGX_TEX_RAW || tf->kind == SGX_TEX_RAW_1010102)) &&
          util_is_power_of_two_nonzero(prsc->width0) &&
          util_logbase2(prsc->width0) < PSP2SGX_MAX_LEVELS &&
          (!util_format_is_compressed(prsc->format) || psp2sgx_etc2_kind(prsc->format) >= 0) &&
          prsc->format != PIPE_FORMAT_Z32_FLOAT_S8X24_UINT &&    /* mapped joined (map_zs) */
          psp2sgx_ptla_copies(cpp);
}

/*
 * ETC1 and BC1-BC5: the texture unit reads blocks only SWIZZLED, or as a
 * CUBE's SWIZZLED faces: Morton order over the block grid, y in the low bit,
 * each level's blocks right after the level above (the Vita emulator
 * docs/sgx/textures.md; a: libgxm takes block formats only swizzled or
 * cube).  Sides are powers of two (blocks_native); a level under 4 texels
 * is one block.  A cube's faces touch without mipmaps; a mipmapped face
 * holds its chain to 1x1 in a 2 KiB slot above 8 texels, as the other cubes
 * (ETC1 measured at 64 and 128).  stride[level] is the level's row of
 * blocks, for its shadow.
 */
/* ETC1, BC and PVRTC1 in the texture unit's formats: a 2D texture, or for
 * ETC1 and PVRTC1 a square cube (a block format's cube slots are measured for
 * ETC1 alone; PVRTC1's are the PowerVR driver's), with power-of-two sides
 * (SWIZZLED_ARBITRARY spans the padded side and CUBE_ARBITRARY is not
 * measured, docs/sgx/textures.md); the other ETC1 and BC textures are
 * decoded (psp2sgx_etc2_kind), PVRTC1 has no others */
static bool
blocks_native(const struct pipe_resource *prsc)
{
   const bool etc1 = prsc->format == PIPE_FORMAT_ETC1_RGB8;
   const bool pvrtc = psp2sgx_pvrtc(prsc->format);

   return (etc1 || pvrtc || psp2sgx_etc2_kind(prsc->format) >= PSP2SGX_BC1_RGB) &&
          ((prsc->target == PIPE_TEXTURE_2D && prsc->array_size == 1) ||
           ((etc1 || pvrtc) && prsc->target == PIPE_TEXTURE_CUBE &&
            prsc->width0 == prsc->height0)) &&
          util_is_power_of_two_nonzero(prsc->width0) &&
          util_is_power_of_two_nonzero(prsc->height0);
}

static void
blocks_layout(struct psp2sgx_resource *rsc)
{
   const struct pipe_resource *prsc = &rsc->base;
   const bool cube = prsc->target == PIPE_TEXTURE_CUBE;
   const unsigned levels = cube && prsc->last_level ? util_logbase2(prsc->width0) + 1
                                                    : prsc->last_level + 1u;
   uint32_t offset = 0;

   rsc->blocks = true;
   for (unsigned level = 0; level < levels; level++) {
      const unsigned bw = psp2sgx_level_blocks_x(prsc, level);
      const unsigned bh = psp2sgx_level_blocks_y(prsc, level);

      rsc->offset[level] = offset;
      if (psp2sgx_pvrtc(prsc->format)) {
         rsc->stride[level] = psp2sgx_pvrtc_blocks_x(prsc, level) * 8;
         offset += rsc->stride[level] * psp2sgx_pvrtc_blocks_y(prsc, level);
      } else {
         rsc->stride[level] = bw * rsc->cpp;
         offset += bw * bh * rsc->cpp;
      }
   }
   /* PVRTC1 faces touch up to 16 texels (the PowerVR driver's
    * EURASIA_TAG_CUBEMAP_NO_ALIGN_SIZE) */
   if (cube)
      rsc->face_size = levels > 1 && prsc->width0 > (psp2sgx_pvrtc(prsc->format) ? 16u : 8u) ?
                       align(offset, 2048) : offset;
   else
      rsc->face_size = align(offset, 4096);
}

static void
layout(struct psp2sgx_resource *rsc)
{
   struct pipe_resource *prsc = &rsc->base;
   uint32_t offset = 0;
   unsigned level;

   if (blocks_native(prsc)) {
      rsc->cpp = (uint8_t)util_format_get_blocksize(prsc->format);
      blocks_layout(rsc);
      return;
   }
   /* ETC2, EAC and the other ETC1 textures: the decoded format's texels in
    * its layout */
   rsc->etc2 = psp2sgx_etc2_kind(prsc->format) >= 0;
   rsc->cpp = (uint8_t)util_format_get_blocksize(rsc->etc2 ? psp2sgx_etc2_decoded(prsc->format)
                                                           : prsc->format);
   if (rsc->cpp == 16) {
      rsc->cpp = 8;
      rsc->planes = 2;
   }
   if (prsc->format == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT)
      rsc->cpp = 4;     /* the depth plane; the stencil follows (resource_create) */
   if ((prsc->bind & PIPE_BIND_DEPTH_STENCIL) && prsc->last_level == 0) {
      unsigned sx, sy;

      /* what the ISP loads and stores: rows of whole 32x32 tiles, linear
       * (the SGX hardware notes, ZLS); sampled as a strided texture. A
       * depth texture with mipmaps takes the plain linear layout below, the
       * one its levels are sampled in: the ISP only renders into it where
       * that is whole tiles (psp2sgx_zs_target_ok). A multisampled one
       * holds every sample, its rows and tiles in samples: 2x twice the
       * rows, 4x twice the rows and columns (libgxm's depth surfaces;
       * the DDK's GLES2 doubles ZLSEXTENT for 4x) */
      assert(prsc->target == PIPE_TEXTURE_2D || prsc->target == PIPE_TEXTURE_RECT ||
             prsc->target == PIPE_TEXTURE_2D_ARRAY);
      /* whole pixel tiles, then their samples: the ISP stores a pixel tile's every sample tile
       * (4x: 64x64 samples), so a 32x16 4x target takes 64 sample rows, not 32 (libgxm's
       * samples size depth surfaces so: the tile-aligned pixels times the samples) */
      psp2sgx_sample_grid(prsc->nr_samples, &sx, &sy);
      rsc->stride[0] = align(prsc->width0, 32) * sx * rsc->cpp;
      rsc->face_size = align(rsc->stride[0] * align(prsc->height0, 32) * sy, 4096);
      return;
   }
   if (twiddled_cube(prsc, rsc->cpp)) {
      const unsigned levels = prsc->last_level ? util_logbase2(prsc->width0) + 1 : 1;

      rsc->twiddled = true;
      for (level = 0; level < levels; level++) {
         const unsigned side = u_minify(prsc->width0, level);

         rsc->offset[level] = offset;
         rsc->stride[level] = side * rsc->cpp;
         offset += side * side * rsc->cpp;
      }
      rsc->face_size = levels > 1 && prsc->width0 > 8 ? align(offset, 2048) : offset;
      return;
   }
   if (prsc->target == PIPE_TEXTURE_3D) {
      /* no volume textures on this core: each level's slices are 2D
       * images a whole number of pages apart (the program computes a
       * slice's address in pages, sgx_vec.cpp SliceRead) */
      for (level = 0; level <= prsc->last_level; level++) {
         const unsigned w = u_minify(prsc->width0, level);

         rsc->offset[level] = offset;
         rsc->stride[level] = align(w, PSP2SGX_LINEAR_ALIGN_TEXELS) * rsc->cpp;
         rsc->slice_size[level] = align(rsc->stride[level] * u_minify(prsc->height0, level),
                                        4096);
         offset += rsc->slice_size[level] * u_minify(prsc->depth0, level);
      }
      rsc->face_size = offset;
      return;
   }
   for (level = 0; level <= prsc->last_level; level++) {
      unsigned w = u_minify(prsc->width0, level);
      unsigned h = u_minify(prsc->height0, level);

      if (rsc->samples_kept) {
         assert(prsc->last_level == 0);
         psp2sgx_resource_texels(rsc, &w, &h);
      }

      rsc->offset[level] = offset;
      rsc->stride[level] = align(w, PSP2SGX_LINEAR_ALIGN_TEXELS) * rsc->cpp;
      if (prsc->last_level) {
         /* the texture unit places a mipmapped linear texture's levels at
          * the sizes rounded up to powers of two, back to back; rows keep
          * the level's own width rounded up to 8 texels (Vita3K's texture
          * cache; DevKit: 123 x 107's level 2 at 81920 bytes for U8888) */
         const unsigned pw = MAX2(util_next_power_of_two(prsc->width0) >> level, 1u);
         const unsigned ph = MAX2(util_next_power_of_two(prsc->height0) >> level, 1u);

         offset += align(pw, PSP2SGX_LINEAR_ALIGN_TEXELS) * rsc->cpp * ph;
      } else {
         offset += rsc->stride[level] * h;
      }
   }
   rsc->face_size = align(offset, 4096);
}

/* A depth target the ISP can load and store: level 0, layer 0, rows of whole
 * 32-sample tiles and, below level 1, rows enough for whole tiles */
bool
psp2sgx_zs_target_ok(const struct pipe_surface *zs)
{
   const struct psp2sgx_resource *rsc = psp2sgx_resource(zs->texture);

   return zs->level == 0 &&
          (zs->first_layer == 0 || rsc->base.target == PIPE_TEXTURE_2D_ARRAY) &&
          (rsc->stride[0] & (32u * rsc->cpp - 1u)) == 0 &&
          (rsc->base.last_level == 0 || rsc->base.height0 % 32 == 0);
}

static void
layout_slices(struct psp2sgx_resource *rsc)
{
   unsigned level;

   layout(rsc);
   if (rsc->base.target != PIPE_TEXTURE_3D)
      for (level = 0; level < PSP2SGX_MAX_LEVELS; level++)
         rsc->slice_size[level] = rsc->face_size;
}

/* A resource of templ laid out, without its BO; *size: the bytes its BO takes */
static struct psp2sgx_resource *
resource_layout(struct pipe_screen *pscreen, const struct pipe_resource *templ, uint32_t *size_out)
{
   struct psp2sgx_screen *screen = psp2sgx_screen(pscreen);
   struct psp2sgx_resource *rsc = CALLOC_STRUCT(psp2sgx_resource);
   struct pipe_resource *prsc;
   uint32_t size;

   if (!rsc)
      return NULL;
   prsc = &rsc->base;
   *prsc = *templ;
   pipe_reference_init(&prsc->reference, 1);
   prsc->screen = pscreen;

   if (prsc->target == PIPE_BUFFER) {
      rsc->cpp = 1;
      /* a uniform block's load fetches four words from the last one
       * named (sgx_vec.cpp, UboLoad), and the VDM's index fetch reads
       * up to 64 bytes past a list read in place (sgxdefs.h
       * EURASIA_VDM_INDEX_FETCH_BURST_SIZE) */
      size = prsc->width0 + PSP2SGX_INDEX_FETCH_SLACK;
   } else {
      if (prsc->last_level >= PSP2SGX_MAX_LEVELS)
         goto fail;
      /* a texture (st_texture_create's flag): Mesa binds every renderbuffer
       * as a sampler view too (main/renderbuffer.c), and those keep the PBE's
       * average, resolved as they render */
      rsc->samples_kept = prsc->nr_samples > 1 &&
                          (prsc->flags & PIPE_RESOURCE_FLAG_TEXTURING_MORE_LIKELY) &&
                          !(prsc->bind & PIPE_BIND_DEPTH_STENCIL);
      layout_slices(rsc);
      /* an array's layers face_size apart, as a cube's faces: a whole page
       * each (sgx_vec.cpp builds a layer's address in pages); a 3D
       * texture's levels and slices all in face_size */
      size = rsc->face_size * (prsc->target == PIPE_TEXTURE_CUBE ? 6 : prsc->array_size);
      if (rsc->planes == 2) {
         rsc->plane_size = size;
         size *= 2;
      }
      /* a target the program reads fetches four words at its pixel (sgx_vec.cpp
       * TargetColour): up to three words past the last one, so 16 bytes more (a page when
       * the image ends on one) */
      if (prsc->bind & PIPE_BIND_RENDER_TARGET)
         size += 16;
      if (prsc->format == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT &&
          (prsc->target == PIPE_TEXTURE_2D || prsc->target == PIPE_TEXTURE_RECT ||
           prsc->target == PIPE_TEXTURE_2D_ARRAY)) {
         unsigned sx, sy;

         /* level 0's stencil, a byte a sample in rows of whole tiles (the
          * other targets are sampled, never rendered: depth only) */
         psp2sgx_sample_grid(prsc->nr_samples, &sx, &sy);
         rsc->stencil_offset = align(size, 4096);
         rsc->stencil_stride = align(prsc->width0, 32) * sx;
         rsc->stencil_layer_size =
            align(rsc->stencil_stride * align(prsc->height0, 32) * sy, 4096);
         size = rsc->stencil_offset +
                rsc->stencil_layer_size *
                (prsc->target == PIPE_TEXTURE_2D_ARRAY ? prsc->array_size : 1u);
      }
   }
   if (screen->debug & PSP2SGX_DEBUG_BO)
      mesa_logi("psp2sgx: resource target %u, %ux%u, %s, bind 0x%x, usage %u, flags 0x%x",
                prsc->target, prsc->width0, prsc->height0,
                util_format_short_name(prsc->format), prsc->bind, prsc->usage,
                prsc->flags);
   *size_out = size;
   return rsc;

fail:
   FREE(rsc);
   return NULL;
}

static struct pipe_resource *
resource_create(struct pipe_screen *pscreen, const struct pipe_resource *templ)
{
   struct psp2sgx_screen *screen = psp2sgx_screen(pscreen);
   struct psp2sgx_resource *rsc;
   uint32_t size;

   rsc = resource_layout(pscreen, templ, &size);
   if (!rsc)
      return NULL;
   /* the ZLS bases are offsets from the scene window's requestor base */
   rsc->bo = psp2sgx_bo_create(screen, size,
                               (templ->bind & PIPE_BIND_DEPTH_STENCIL ?
                                PSP2SGX_BO_HEAP_SCENE : PSP2SGX_BO_HEAP_GENERAL),
                               templ->target == PIPE_BUFFER ? "buffer" : "texture");
   if (!rsc->bo) {
      FREE(rsc);
      return NULL;
   }
   if (screen->ro && (templ->bind & PIPE_BIND_SCANOUT)) {
      rsc->scanout = renderonly_scanout_for_resource(&rsc->base, screen->ro, NULL);
      if (!rsc->scanout) {
         psp2sgx_bo_unreference(&rsc->bo);
         FREE(rsc);
         return NULL;
      }
   }
   return &rsc->base;
}

bool
psp2sgx_resource_layout(struct pipe_screen *pscreen, const struct pipe_resource *templ,
                        struct psp2sgx_layout *layout)
{
   struct psp2sgx_resource *rsc;

   rsc = resource_layout(pscreen, templ, &layout->size);
   if (!rsc)
      return false;
   memcpy(layout->offset, rsc->offset, sizeof(layout->offset));
   memcpy(layout->stride, rsc->stride, sizeof(layout->stride));
   memcpy(layout->slice_size, rsc->slice_size, sizeof(layout->slice_size));
   FREE(rsc);
   return true;
}

struct pipe_resource *
psp2sgx_resource_place(struct pipe_screen *pscreen, const struct pipe_resource *templ,
                       struct psp2sgx_bo *bo, uint32_t offset)
{
   struct psp2sgx_resource *rsc;
   uint32_t size;

   /* a buffer's addresses are its BO's plus the binding's offset */
   assert(templ->target != PIPE_BUFFER || offset == 0);
   /* the ZLS bases are offsets from the scene window's requestor base */
   assert(!(templ->bind & PIPE_BIND_DEPTH_STENCIL) || bo->heap == PSP2SGX_BO_HEAP_SCENE);
   rsc = resource_layout(pscreen, templ, &size);
   if (!rsc)
      return NULL;
   /* its texels in the BO (a render target's 16 bytes of slack past them are the BO's own:
    * an imported gralloc buffer ends where its rows end, as resource_from_handle takes it) */
   assert(templ->target == PIPE_BUFFER ||
          offset + (uint64_t)rsc->face_size *
          (templ->target == PIPE_TEXTURE_CUBE ? 6 : templ->array_size) <= bo->size);
   for (unsigned level = 0; level < PSP2SGX_MAX_LEVELS; level++)
      rsc->offset[level] += offset;
   if (rsc->stencil_offset)
      rsc->stencil_offset += offset;
   psp2sgx_bo_reference(bo);
   rsc->bo = bo;
   return &rsc->base;
}

static struct pipe_resource *
resource_from_handle(struct pipe_screen *pscreen,
                     const struct pipe_resource *templ,
                     struct winsys_handle *whandle, unsigned usage)
{
   struct psp2sgx_screen *screen = psp2sgx_screen(pscreen);
   struct psp2sgx_resource *rsc;
   struct pipe_resource *prsc;

   /* a plane of a planar buffer (YV12's Cr and Cb) starts at an offset */
   if (templ->target != PIPE_TEXTURE_2D || templ->last_level != 0 ||
       (whandle->offset & 3)) {
      mesa_loge("psp2sgx: cannot import this resource layout (offset %u)",
                whandle->offset);
      return NULL;
   }
   rsc = CALLOC_STRUCT(psp2sgx_resource);
   if (!rsc)
      return NULL;
   prsc = &rsc->base;
   *prsc = *templ;
   pipe_reference_init(&prsc->reference, 1);
   prsc->screen = pscreen;

   switch (whandle->type) {
   case WINSYS_HANDLE_TYPE_FD:
      rsc->bo = psp2sgx_bo_import_dmabuf(screen, (int)whandle->handle);
      break;
   case WINSYS_HANDLE_TYPE_KMS:
      rsc->bo = psp2sgx_bo_open_handle(screen, whandle->handle);
      break;
   default:
      mesa_loge("psp2sgx: handle type %u not supported",
                whandle->type);
      break;
   }
   if (!rsc->bo) {
      FREE(rsc);
      return NULL;
   }
   rsc->cpp = (uint8_t)util_format_get_blocksize(prsc->format);
   rsc->offset[0] = whandle->offset;
   rsc->stride[0] = whandle->stride;
   rsc->face_size = rsc->bo->size - MIN2(whandle->offset, rsc->bo->size);
   rsc->slice_size[0] = rsc->face_size;
   if (rsc->stride[0] < prsc->width0 * rsc->cpp ||
       (uint64_t)whandle->offset + (uint64_t)rsc->stride[0] * prsc->height0 >
       rsc->bo->size) {
      mesa_loge("psp2sgx: imported buffer too small for %ux%u stride %u",
                prsc->width0, prsc->height0, rsc->stride[0]);
      psp2sgx_bo_unreference(&rsc->bo);
      FREE(rsc);
      return NULL;
   }
   if (screen->ro)
      rsc->scanout = renderonly_create_gpu_import_for_resource(prsc, screen->ro, NULL);
   return prsc;
}

static bool
resource_get_handle(struct pipe_screen *pscreen, struct pipe_context *pctx,
                    struct pipe_resource *prsc, struct winsys_handle *whandle,
                    unsigned usage)
{
   struct psp2sgx_screen *screen = psp2sgx_screen(pscreen);
   struct psp2sgx_resource *rsc = psp2sgx_resource(prsc);

   whandle->stride = rsc->stride[0];
   whandle->offset = 0;
   whandle->modifier = DRM_FORMAT_MOD_LINEAR;
   if (whandle->type == WINSYS_HANDLE_TYPE_KMS && screen->ro)
      return renderonly_get_handle(rsc->scanout, whandle);
   switch (whandle->type) {
   case WINSYS_HANDLE_TYPE_KMS:
      psp2sgx_bo_share(rsc->bo);
      whandle->handle = rsc->bo->handle;
      return true;
   case WINSYS_HANDLE_TYPE_FD: {
      int fd = psp2sgx_bo_export_dmabuf(rsc->bo);

      if (fd < 0)
         return false;
      whandle->handle = (unsigned)fd;
      return true;
   }
   default:
      return false;
   }
}

static void
resource_destroy(struct pipe_screen *pscreen, struct pipe_resource *prsc)
{
   struct psp2sgx_screen *screen = psp2sgx_screen(pscreen);
   struct psp2sgx_resource *rsc = psp2sgx_resource(prsc);

   for (unsigned level = 0; level < PSP2SGX_MAX_LEVELS; level++)
      pipe_resource_reference(&rsc->shadow[level], NULL);
   if (rsc->scanout)
      renderonly_scanout_destroy(rsc->scanout, screen->ro);
   psp2sgx_bo_unreference(&rsc->bo);
   FREE(rsc);
}

static void
resource_set_damage_region(struct pipe_screen *pscreen, struct pipe_resource *prsc,
                           unsigned nrects, const struct pipe_box *rects)
{
   struct psp2sgx_resource *rsc = psp2sgx_resource(prsc);

   if (!nrects || !rects) {
      rsc->has_damage = false;
      return;
   }
   unsigned x0 = prsc->width0, y0 = prsc->height0, x1 = 0, y1 = 0;
   for (unsigned i = 0; i < nrects; i++) {
      if (rects[i].width <= 0 || rects[i].height <= 0)
         continue;
      const unsigned rx0 = (unsigned)MAX2(rects[i].x, 0);
      const unsigned rx1 = (unsigned)MIN2(rects[i].x + rects[i].width, (int)prsc->width0);
      const int top = (int)prsc->height0 - (rects[i].y + rects[i].height);
      const int bot = (int)prsc->height0 - rects[i].y;
      const unsigned ry0 = (unsigned)MAX2(top, 0);
      const unsigned ry1 = (unsigned)MIN2(bot, (int)prsc->height0);
      if (rx0 < rx1 && ry0 < ry1) {
         if (rx0 < x0) x0 = rx0;
         if (ry0 < y0) y0 = ry0;
         if (rx1 > x1) x1 = rx1;
         if (ry1 > y1) y1 = ry1;
      }
   }
   if (x0 < x1 && y0 < y1) {
      rsc->has_damage = true;
      rsc->dmg_x0 = x0;
      rsc->dmg_y0 = y0;
      rsc->dmg_x1 = x1;
      rsc->dmg_y1 = y1;
   } else {
      rsc->has_damage = false;
   }
}

void
psp2sgx_resource_screen_init(struct pipe_screen *pscreen)
{
   pscreen->resource_create = resource_create;
   pscreen->resource_from_handle = resource_from_handle;
   pscreen->resource_get_handle = resource_get_handle;
   pscreen->resource_destroy = resource_destroy;
   pscreen->set_damage_region = resource_set_damage_region;
}

/* ---- transfers ---- */

/*
 * One level of a twiddled cube's face to or from lin, a linear copy of it:
 * the 2D unit converts the level whole, from a word.  A 1x1 level is the
 * same in both layouts: a strided surface from the word before it.  Another
 * level that is not at a word (faces of 1- and 2-byte texels that touch)
 * goes through a twiddled copy at one and a copy of its bytes.
 */
static bool
twiddled_copy(struct psp2sgx_context *ctx, struct psp2sgx_resource *rsc, unsigned level,
              unsigned face, const struct psp2sgx_ptla_surface *lin, bool to_twiddled)
{
   const unsigned side = u_minify(rsc->base.width0, level);
   const uint32_t offset = face * rsc->face_size + rsc->offset[level];
   const uint32_t bytes = side * side * rsc->cpp;
   const struct psp2sgx_ptla_surface around = {
      rsc->bo, offset & ~3u, align((offset & 3) + bytes, 4), PSP2SGX_PTLA_STRIDED,
   };
   struct psp2sgx_ptla_surface tw = {
      rsc->bo, offset, rsc->stride[level], PSP2SGX_PTLA_TWIDDLED,
   };
   struct psp2sgx_ptla_surface raw = { NULL };
   bool ok;

   if (side == 1) {
      const unsigned x = (offset & 3) / rsc->cpp;

      return to_twiddled ? psp2sgx_ptla_copy(ctx, rsc->cpp, &around, x, 0, lin, 0, 0, 1, 1)
                         : psp2sgx_ptla_copy(ctx, rsc->cpp, lin, 0, 0, &around, x, 0, 1, 1);
   }
   if (offset & 3) {
      tw.bo = psp2sgx_bo_create(ctx->screen, bytes, PSP2SGX_BO_HEAP_GENERAL,
                                "twiddled level");
      if (!tw.bo)
         return false;
      tw.offset = 0;
      raw = (struct psp2sgx_ptla_surface){ tw.bo, 0, bytes, PSP2SGX_PTLA_STRIDED };
   }
   if (to_twiddled)
      ok = psp2sgx_ptla_copy(ctx, rsc->cpp, &tw, 0, 0, lin, 0, 0, side, side) &&
           (tw.bo == rsc->bo ||
            psp2sgx_ptla_copy(ctx, 1, &around, offset & 3, 0, &raw, 0, 0, bytes, 1));
   else
      ok = (tw.bo == rsc->bo ||
            psp2sgx_ptla_copy(ctx, 1, &raw, 0, 0, &around, offset & 3, 0, bytes, 1)) &&
           psp2sgx_ptla_copy(ctx, rsc->cpp, lin, 0, 0, &tw, 0, 0, side, side);
   /* the copies hold the BO in the kernel; the cache takes it once idle */
   if (tw.bo != rsc->bo)
      psp2sgx_bo_unreference(&tw.bo);
   return ok;
}

bool
psp2sgx_twiddled_level_copy(struct psp2sgx_context *ctx, struct psp2sgx_resource *rsc,
                            unsigned level, unsigned face, struct psp2sgx_resource *lin,
                            bool to_twiddled)
{
   const struct psp2sgx_ptla_surface s = {
      lin->bo, lin->offset[0], lin->stride[0], PSP2SGX_PTLA_STRIDED,
   };

   assert(rsc->twiddled && !lin->twiddled && lin->cpp == rsc->cpp &&
          lin->base.width0 == u_minify(rsc->base.width0, level) &&
          lin->base.height0 == lin->base.width0);
   return twiddled_copy(ctx, rsc, level, face, &s, to_twiddled);
}

/*
 * A box of a twiddled cube through a linear staging BO of its whole level,
 * the only rectangle the 2D unit converts (psp2sgx_ptla.h): the unit copies
 * the level into it first unless the map discards all of it, and back on
 * the unmap after a write.  The kernel runs the copies in order with the
 * renders.
 */
static void *
map_twiddled(struct psp2sgx_context *ctx, struct psp2sgx_resource *rsc,
             unsigned level, unsigned usage, const struct pipe_box *box,
             struct pipe_transfer **ptrans)
{
   const unsigned side = u_minify(rsc->base.width0, level);
   const bool whole = box->x == 0 && box->y == 0 && box->width == (int)side &&
                      box->height == (int)side;
   struct psp2sgx_ptla_surface lin;
   struct psp2sgx_transfer *trans;
   struct pipe_transfer *ptr;
   struct psp2sgx_bo *staging;
   char *map;

   assert(box->depth == 1 && level <= rsc->base.last_level);
   staging = psp2sgx_bo_create(ctx->screen, rsc->stride[level] * side,
                               PSP2SGX_BO_HEAP_GENERAL, "twiddled staging");
   if (!staging)
      return NULL;
   lin = (struct psp2sgx_ptla_surface){
      staging, 0, rsc->stride[level], PSP2SGX_PTLA_STRIDED,
   };
   if (((usage & PIPE_MAP_READ) ||
        !((usage & PIPE_MAP_DISCARD_WHOLE_RESOURCE) ||
          (whole && (usage & PIPE_MAP_DISCARD_RANGE)))) &&
       (!twiddled_copy(ctx, rsc, level, box->z, &lin, false) ||
        !psp2sgx_bo_wait(staging, PSP2SGX_BO_WAIT_READ, OS_TIMEOUT_INFINITE))) {
      psp2sgx_bo_unreference(&staging);
      return NULL;
   }
   map = psp2sgx_bo_map(staging);
   trans = map ? slab_zalloc(&ctx->transfer_pool) : NULL;
   if (!trans) {
      psp2sgx_bo_unreference(&staging);
      return NULL;
   }
   trans->staging = staging;
   ptr = &trans->base;
   pipe_resource_reference(&ptr->resource, &rsc->base);
   ptr->level = level;
   ptr->usage = usage;
   ptr->box = *box;
   ptr->stride = lin.stride;
   ptr->layer_stride = lin.stride * side;
   if (usage & PIPE_MAP_WRITE)
      rsc->seqno++;
   *ptrans = ptr;
   return map + box->y * lin.stride + box->x * rsc->cpp;
}

/*
 * The 2D unit twiddles lin, X x Y words of a native block level in the
 * order psp2sgx_blocks_upload's program leaves them, into the level: Morton
 * over the words is the SWIZZLED order of the blocks.  The unit's measured
 * twiddles are squares (psp2sgx_ptla.h), so a level goes as squares of the
 * smaller side one after the other along the larger, the order the
 * SWIZZLED layout gives a non-square surface (docs/sgx/textures.md); a
 * level one word across is in order already.
 */
bool
psp2sgx_blocks_twiddle(struct psp2sgx_context *ctx, struct psp2sgx_resource *rsc,
                     unsigned level, unsigned layer, struct psp2sgx_resource *lin)
{
   const unsigned X = lin->base.width0, Y = lin->base.height0;
   const unsigned side = MIN2(X, Y), squares = MAX2(X, Y) / side;
   const uint32_t base = layer * rsc->face_size + rsc->offset[level];
   const struct psp2sgx_ptla_surface src = {
      lin->bo, lin->offset[0], lin->stride[0], PSP2SGX_PTLA_STRIDED,
   };
   bool ok = true;

   assert(rsc->blocks && lin->cpp == 4 && util_is_power_of_two_nonzero(X) &&
          util_is_power_of_two_nonzero(Y) && X * Y * 4 == psp2sgx_level_blocks_x(&rsc->base, level) *
          psp2sgx_level_blocks_y(&rsc->base, level) * rsc->cpp);
   if (X == 1) {
      const struct psp2sgx_ptla_surface dst = { rsc->bo, base, 4, PSP2SGX_PTLA_STRIDED };

      return psp2sgx_ptla_copy(ctx, 4, &dst, 0, 0, &src, 0, 0, 1, Y);
   }
   struct psp2sgx_ptla_blit blits[28];
   unsigned nb = 0;
   for (unsigned k = 0; ok && k < squares; k++) {
      blits[nb++] = (struct psp2sgx_ptla_blit) {
         .dst_offset = base + k * side * side * 4,
         .dst_stride = side * 4,
         .dst_layout = PSP2SGX_PTLA_TWIDDLED,
         .dx = 0, .dy = 0,
         .src_offset = lin->offset[0],
         .src_stride = lin->stride[0],
         .src_layout = PSP2SGX_PTLA_STRIDED,
         .sx = X > Y ? k * side : 0,
         .sy = X > Y ? 0 : k * side,
         .w = side, .h = side,
         .cpp = 4,
      };
      if (nb == ARRAY_SIZE(blits)) {
         ok = psp2sgx_ptla_copy_batch(ctx, rsc->bo, lin->bo, blits, nb);
         nb = 0;
      }
   }
   if (ok && nb)
      ok = psp2sgx_ptla_copy_batch(ctx, rsc->bo, lin->bo, blits, nb);
   return ok;
}

static void *transfer_map(struct pipe_context *pctx, struct pipe_resource *prsc,
                          unsigned level, unsigned usage, const struct pipe_box *box,
                          struct pipe_transfer **ptrans);
static void transfer_unmap(struct pipe_context *pctx, struct pipe_transfer *ptrans);

struct pipe_resource *
psp2sgx_etc_shadow(struct psp2sgx_context *ctx, struct psp2sgx_resource *rsc, unsigned level)
{
   const unsigned layers = rsc->base.target == PIPE_TEXTURE_CUBE ? 6 : rsc->base.array_size;
   const struct pipe_resource templ = {
      .target = layers > 1 ? PIPE_TEXTURE_2D_ARRAY : PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R32_UINT,
      .width0 = util_format_get_blocksize(rsc->base.format) / 4 *
                psp2sgx_level_blocks_x(&rsc->base, level),
      .height0 = (uint16_t)psp2sgx_level_blocks_y(&rsc->base, level),
      .depth0 = 1,
      .array_size = (uint16_t)layers,
      .bind = PIPE_BIND_SAMPLER_VIEW,
   };

   assert((rsc->blocks || rsc->etc2) && level <= rsc->base.last_level);
   if (!rsc->shadow[level])
      rsc->shadow[level] = resource_create(ctx->base.screen, &templ);
   return rsc->shadow[level];
}

/*
 * A block format's box maps its level's shadow: block rows in GL's order
 * (PVRTC1's, the level's bytes in order), an R32 texel for each 4 bytes of a
 * block.  The shadow always holds
 * the level, so a read needs no GPU work; an unmap after a write converts
 * the box's faces or layers whole.
 */
static void *
map_blocks(struct psp2sgx_context *ctx, struct psp2sgx_resource *rsc, unsigned level,
           unsigned usage, const struct pipe_box *box, struct pipe_transfer **ptrans)
{
   const unsigned words = util_format_get_blocksize(rsc->base.format) / 4;
   const unsigned bw = util_format_get_blockwidth(rsc->base.format);
   const unsigned bh = util_format_get_blockheight(rsc->base.format);
   struct psp2sgx_transfer *trans;
   struct pipe_transfer *ptr, *inner;
   struct pipe_box b;
   void *map;

   assert(level <= rsc->base.last_level && !(box->x % bw) && !(box->y % bh));
   if (!psp2sgx_etc_shadow(ctx, rsc, level))
      return NULL;
   u_box_3d(box->x / bw * words, box->y / bh, box->z, DIV_ROUND_UP(box->width, bw) * words,
            DIV_ROUND_UP(box->height, bh), box->depth, &b);
   map = transfer_map(&ctx->base, rsc->shadow[level], 0, usage, &b, &inner);
   if (!map)
      return NULL;
   trans = slab_zalloc(&ctx->transfer_pool);
   if (!trans) {
      transfer_unmap(&ctx->base, inner);
      return NULL;
   }
   trans->inner = inner;
   ptr = &trans->base;
   pipe_resource_reference(&ptr->resource, &rsc->base);
   ptr->level = level;
   ptr->usage = usage;
   ptr->box = *box;
   ptr->stride = inner->stride;
   ptr->layer_stride = inner->layer_stride;
   if (usage & PIPE_MAP_WRITE)
      rsc->seqno++;
   *ptrans = ptr;
   return map;
}

/* A two-plane texture's box: its texel at (x, y, z) of plane p */
static uint8_t *
plane_texel(struct psp2sgx_resource *rsc, const struct pipe_transfer *ptr, uint8_t *map,
            unsigned p, unsigned x, unsigned y, unsigned z)
{
   return map + p * rsc->plane_size + rsc->offset[ptr->level] +
          (ptr->box.z + z) * rsc->slice_size[ptr->level] +
          (ptr->box.y + y) * rsc->stride[ptr->level] + (ptr->box.x + x) * 8;
}

/* A Z32_FLOAT_S8X24_UINT box's texel (x, y, z) in Mesa's form (the float,
 * the stencil byte, three bytes of padding) to or from the two planes; the
 * stencil plane holds level 0 and layer 0 only */
static void
zs_texel(struct psp2sgx_resource *rsc, const struct pipe_transfer *ptr, uint8_t *map,
         unsigned x, unsigned y, unsigned z, uint8_t *t, bool to_planes)
{
   const unsigned px = ptr->box.x + x, py = ptr->box.y + y, pz = ptr->box.z + z;
   uint8_t *d = map + rsc->offset[ptr->level] + pz * rsc->slice_size[ptr->level] +
                py * rsc->stride[ptr->level] + px * 4;
   uint8_t *st = rsc->stencil_offset && ptr->level == 0 &&
                 (pz == 0 || rsc->base.target == PIPE_TEXTURE_2D_ARRAY) ?
                 map + rsc->stencil_offset + pz * rsc->stencil_layer_size +
                 py * rsc->stencil_stride + px : NULL;

   if (to_planes) {
      memcpy(d, t, 4);
      if (st)
         *st = t[4];
   } else {
      memcpy(t, d, 4);
      t[4] = st ? *st : 0;
      memset(t + 5, 0, 3);
   }
}

static void *
map_zs(struct psp2sgx_resource *rsc, struct psp2sgx_transfer *trans, uint8_t *map,
       unsigned usage)
{
   struct pipe_transfer *ptr = &trans->base;
   const struct pipe_box *b = &ptr->box;

   ptr->stride = b->width * 8;
   ptr->layer_stride = ptr->stride * b->height;
   trans->joined = malloc((size_t)ptr->layer_stride * b->depth);
   if (!trans->joined)
      return NULL;
   trans->zs = true;
   if (usage & PIPE_MAP_READ)
      for (int z = 0; z < b->depth; z++)
         for (int y = 0; y < b->height; y++)
            for (int x = 0; x < b->width; x++)
               zs_texel(rsc, ptr, map, x, y, z,
                        trans->joined + z * ptr->layer_stride + y * ptr->stride + x * 8, false);
   return trans->joined;
}

/* the box's 16-byte texels joined from the two planes in a copy, which
 * transfer_unmap splits back when written */
static void *
map_planes(struct psp2sgx_resource *rsc, struct psp2sgx_transfer *trans, uint8_t *map,
           unsigned usage)
{
   struct pipe_transfer *ptr = &trans->base;
   const struct pipe_box *b = &ptr->box;

   ptr->stride = b->width * 16;
   ptr->layer_stride = ptr->stride * b->height;
   trans->joined = malloc((size_t)ptr->layer_stride * b->depth);
   if (!trans->joined)
      return NULL;
   if (usage & PIPE_MAP_READ)
      for (int z = 0; z < b->depth; z++)
         for (int y = 0; y < b->height; y++)
            for (int x = 0; x < b->width; x++) {
               uint8_t *t = trans->joined + z * ptr->layer_stride + y * ptr->stride + x * 16;

               memcpy(t, plane_texel(rsc, ptr, map, 0, x, y, z), 8);
               memcpy(t + 8, plane_texel(rsc, ptr, map, 1, x, y, z), 8);
            }
   return trans->joined;
}

static void *
transfer_map(struct pipe_context *pctx, struct pipe_resource *prsc,
             unsigned level, unsigned usage, const struct pipe_box *box,
             struct pipe_transfer **ptrans)
{
   struct psp2sgx_context *ctx = psp2sgx_context(pctx);
   struct psp2sgx_resource *rsc = psp2sgx_resource(prsc);
   struct psp2sgx_transfer *trans;
   struct pipe_transfer *ptr;
   char *map;

   if (rsc->blocks || rsc->etc2)
      return map_blocks(ctx, rsc, level, usage, box, ptrans);
   if (rsc->twiddled)
      return map_twiddled(ctx, rsc, level, usage, box, ptrans);
   if ((usage & PIPE_MAP_DISCARD_WHOLE_RESOURCE) &&
       prsc->target == PIPE_BUFFER && !rsc->bo->shared &&
       ((ctx->job && psp2sgx_job_uses_bo(ctx->job, rsc->bo, false)) ||
        !psp2sgx_bo_wait(rsc->bo, PSP2SGX_BO_WAIT_WRITE, 0))) {
      /* in use by the pending job or the GPU: give the buffer fresh
       * storage, draws that were built keep the old BO referenced */
      struct psp2sgx_bo *bo = psp2sgx_bo_create(ctx->screen, rsc->bo->size,
                                                PSP2SGX_BO_HEAP_GENERAL,
                                                "buffer storage, the old busy");
      if (bo) {
         psp2sgx_bo_unreference(&rsc->bo);
         rsc->bo = bo;
         usage |= PIPE_MAP_UNSYNCHRONIZED;
      }
   }
   if (!(usage & PIPE_MAP_UNSYNCHRONIZED)) {
      bool write = usage & PIPE_MAP_WRITE;

      /* the current job must reach the GPU before the CPU can wait for it */
      psp2sgx_trace_begin("psp2sgx map: flush and wait");
      psp2sgx_flush_for_resource(ctx, prsc, write);
      const bool idle = psp2sgx_bo_wait(rsc->bo, write ? PSP2SGX_BO_WAIT_WRITE
                                                       : PSP2SGX_BO_WAIT_READ,
                                        (usage & PIPE_MAP_DONTBLOCK) ?
                                        0 : OS_TIMEOUT_INFINITE);
      psp2sgx_trace_end();
      if (!idle && (usage & PIPE_MAP_DONTBLOCK))
         return NULL;
      if (idle && !(ctx->job && psp2sgx_job_uses_bo(ctx->job, rsc->bo, true)))
         rsc->bo->gpu_written = false;
   }
   map = psp2sgx_bo_map(rsc->bo);
   if (!map)
      return NULL;

   trans = slab_zalloc(&ctx->transfer_pool);
   if (!trans)
      return NULL;
   ptr = &trans->base;
   pipe_resource_reference(&ptr->resource, prsc);
   ptr->level = level;
   ptr->usage = usage;
   ptr->box = *box;
   if (prsc->target == PIPE_BUFFER) {
      ptr->stride = 0;
      ptr->layer_stride = 0;
      *ptrans = ptr;
      return map + box->x;
   }
   ptr->stride = rsc->stride[level];
   ptr->layer_stride = rsc->slice_size[level];
   *ptrans = ptr;
   if (usage & PIPE_MAP_WRITE)
      rsc->seqno++;
   if (rsc->planes == 2)
      return map_planes(rsc, trans, (uint8_t *)map, usage);
   if (prsc->format == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT)
      return map_zs(rsc, trans, (uint8_t *)map, usage);
   return map + rsc->offset[level] + box->z * rsc->slice_size[level] +
          (box->y / util_format_get_blockheight(prsc->format)) * ptr->stride +
          (box->x / util_format_get_blockwidth(prsc->format)) * rsc->cpp;
}

static void
transfer_unmap(struct pipe_context *pctx, struct pipe_transfer *ptrans)
{
   struct psp2sgx_context *ctx = psp2sgx_context(pctx);
   struct psp2sgx_transfer *trans = (struct psp2sgx_transfer *)ptrans;

   if (trans->inner) {
      transfer_unmap(pctx, trans->inner);
      if (ptrans->usage & PIPE_MAP_WRITE) {
         struct psp2sgx_resource *rsc = psp2sgx_resource(ptrans->resource);

         for (int z = 0; z < ptrans->box.depth; z++)
            if (!(rsc->etc2 ? psp2sgx_etc2_upload : psp2sgx_blocks_upload)(ctx, rsc, ptrans->level,
                                                                        ptrans->box.z + z))
               mesa_loge("psp2sgx: %s level %u layer %d not converted",
                         util_format_short_name(rsc->base.format), ptrans->level,
                         ptrans->box.z + z);
      }
   }
   if (trans->joined) {
      if (ptrans->usage & PIPE_MAP_WRITE) {
         struct psp2sgx_resource *rsc = psp2sgx_resource(ptrans->resource);
         uint8_t *map = psp2sgx_bo_map(rsc->bo);
         const struct pipe_box *b = &ptrans->box;

         for (int z = 0; z < b->depth; z++)
            for (int y = 0; y < b->height; y++)
               for (int x = 0; x < b->width; x++) {
                  uint8_t *t = trans->joined + z * ptrans->layer_stride +
                               y * ptrans->stride + x * (trans->zs ? 8 : 16);

                  if (trans->zs) {
                     zs_texel(rsc, ptrans, map, x, y, z, t, true);
                     continue;
                  }
                  memcpy(plane_texel(rsc, ptrans, map, 0, x, y, z), t, 8);
                  memcpy(plane_texel(rsc, ptrans, map, 1, x, y, z), t + 8, 8);
               }
      }
      free(trans->joined);
   }
   if (trans->staging) {
      if (ptrans->usage & PIPE_MAP_WRITE) {
         struct psp2sgx_resource *rsc = psp2sgx_resource(ptrans->resource);
         const struct psp2sgx_ptla_surface lin = {
            trans->staging, 0, rsc->stride[ptrans->level], PSP2SGX_PTLA_STRIDED,
         };

         twiddled_copy(ctx, rsc, ptrans->level, ptrans->box.z, &lin, true);
      }
      /* the copy holds the BO in the kernel; the cache takes it once idle */
      psp2sgx_bo_unreference(&trans->staging);
   }
   if (ptrans->usage & PIPE_MAP_WRITE)
      ctx->dirty_sa[0] = ctx->dirty_sa[1] = true;
   pipe_resource_reference(&ptrans->resource, NULL);
   slab_free(&ctx->transfer_pool, ptrans);
}

static void
transfer_flush_region(struct pipe_context *pctx, struct pipe_transfer *ptrans,
                      const struct pipe_box *box)
{
   /* write-combined mappings need no flush */
}

static void
flush_resource(struct pipe_context *pctx, struct pipe_resource *prsc)
{
}

/* The contents go (a depth-stencil buffer at the swap, the end of a Vulkan render pass that
 * does not keep it): the open render need not store it, and the next does not load it. An
 * open render whose draws used it still loads it for them: it is invalid once that render
 * ends (psp2sgx_render.c) */
static void
invalidate_resource(struct pipe_context *pctx, struct pipe_resource *prsc)
{
   struct psp2sgx_context *ctx = psp2sgx_context(pctx);

   if (util_format_is_depth_or_stencil(prsc->format)) {
      if (ctx->job && ctx->job->zsbuf.texture == prsc && ctx->job->zs_used)
         ctx->job->zs_store = false;
      else
         psp2sgx_resource(prsc)->zs_valid = false;
   } else {
      if (ctx->job && ctx->job->cbuf.texture == prsc && ctx->job->num_draws)
         ctx->job->color_invalidate_after = true;
      else
         psp2sgx_resource(prsc)->color_invalid = true;
   }
}

/*
 * Mip levels on the 2D unit, each the 2x2 averages of the one above it.
 * The unit halves both directions or neither, so a chain with a level that
 * is not half of the one above in both (an odd side, or one side at 1
 * before the other) is refused whole.  A twiddled cube's faces go through
 * a linear chain in a staging BO: the unit converts their levels only
 * whole and unscaled.
 */
/* a texture the 2D unit copies a rectangle of: strided levels of plain texels */
static bool
ptla_texels(const struct psp2sgx_resource *rsc)
{
   return rsc->base.target != PIPE_BUFFER && !rsc->twiddled && !rsc->blocks && !rsc->etc2 &&
          !rsc->samples_kept && rsc->base.nr_samples <= 1 &&
          rsc->base.format != PIPE_FORMAT_Z32_FLOAT_S8X24_UINT &&
          !util_format_is_compressed(rsc->base.format);
}

/* Copy one or more buffer regions via direct CPU memmove (when small and both BOs
 * are idle) or batched PTLA TRANSFER submits (avoiding per-region serial GPU drains). */
bool
psp2sgx_copy_buffer_regions(struct psp2sgx_context *ctx,
                            struct psp2sgx_resource *dst,
                            struct psp2sgx_resource *src,
                            const struct psp2sgx_buffer_copy_region *regions,
                            unsigned count, bool *used_gpu)
{
   uint64_t total = 0;

   if (used_gpu)
      *used_gpu = false;
   for (unsigned i = 0; i < count; i++)
      total += regions[i].size;
   if (!total)
      return true;

   const uint64_t cpu_buf_limit = src->bo->cdram ? 8192 : 65536;
   if (total <= cpu_buf_limit &&
       !(ctx->job && (psp2sgx_job_uses_bo(ctx->job, dst->bo, false) ||
                      psp2sgx_job_uses_bo(ctx->job, src->bo, true))) &&
       psp2sgx_bo_wait(dst->bo, PSP2SGX_BO_WAIT_WRITE, 0) &&
       (dst->bo == src->bo || psp2sgx_bo_wait(src->bo, PSP2SGX_BO_WAIT_READ, 0))) {
      uint8_t *dmap = psp2sgx_bo_map(dst->bo);
      uint8_t *smap = dst->bo == src->bo ? dmap : psp2sgx_bo_map(src->bo);

      if (dmap && smap) {
         for (unsigned i = 0; i < count; i++) {
            if (regions[i].size)
               memmove(dmap + regions[i].dst_offset, smap + regions[i].src_offset,
                       regions[i].size);
         }
         ctx->dirty_sa[0] = ctx->dirty_sa[1] = true;
         return true;
      }
   }

   struct psp2sgx_ptla_blit blits[28];
   unsigned nb = 0;
   const unsigned row = 2048;

   for (unsigned i = 0; i < count; i++) {
      const unsigned dstx = regions[i].dst_offset;
      const unsigned srcx = regions[i].src_offset;
      const unsigned bytes = regions[i].size;
      if (!bytes)
         continue;
      const unsigned all = dstx | srcx | bytes;
      const unsigned cpp = !(all & 3) ? 4 : !(all & 1) ? 2 : 1;
      unsigned n = bytes / cpp, done = 0;

      while (n) {
         const unsigned rows = MIN2(n / row, 4096), w = rows ? row : n, h = rows ? rows : 1;
         const unsigned d = dstx + done * cpp, sx = srcx + done * cpp;

         blits[nb++] = (struct psp2sgx_ptla_blit) {
            .dst_offset = d & ~3u,
            .dst_stride = row * cpp,
            .dst_layout = PSP2SGX_PTLA_STRIDED,
            .dx = (d & 3) / cpp, .dy = 0,
            .src_offset = sx & ~3u,
            .src_stride = row * cpp,
            .src_layout = PSP2SGX_PTLA_STRIDED,
            .sx = (sx & 3) / cpp, .sy = 0,
            .w = w, .h = h,
            .cpp = cpp,
         };
         if (nb == ARRAY_SIZE(blits)) {
            if (!psp2sgx_ptla_copy_batch(ctx, dst->bo, src->bo, blits, nb))
               return false;
            nb = 0;
         }
         done += w * h;
         n -= w * h;
      }
   }
   if (nb && !psp2sgx_ptla_copy_batch(ctx, dst->bo, src->bo, blits, nb))
      return false;
   if (used_gpu)
      *used_gpu = true;
   ctx->dirty_sa[0] = ctx->dirty_sa[1] = true;
   return true;
}

/*
 * A region between resources on the 2D unit, in order with the renders: buffers, and the
 * strided textures of the same texel size (each layer; 8-byte texels as word pairs, a
 * two-plane texture's planes one by one). Twiddled cubes' parts, ETC and multisampled
 * textures and the separate-stencil depth take util's copy through maps (docs/gpu-driver.md).
 */
static void
resource_copy_region(struct pipe_context *pctx, struct pipe_resource *pdst, unsigned dst_level,
                     unsigned dstx, unsigned dsty, unsigned dstz, struct pipe_resource *psrc,
                     unsigned src_level, const struct pipe_box *box)
{
   struct psp2sgx_context *ctx = psp2sgx_context(pctx);
   struct psp2sgx_resource *dst = psp2sgx_resource(pdst), *src = psp2sgx_resource(psrc);

   if (pdst->target == PIPE_BUFFER && psrc->target == PIPE_BUFFER) {
      const struct psp2sgx_buffer_copy_region reg = {
         .dst_offset = dstx,
         .src_offset = (uint32_t)box->x,
         .size = (uint32_t)box->width,
      };
      if (!psp2sgx_copy_buffer_regions(ctx, dst, src, &reg, 1, NULL))
         mesa_loge("psp2sgx: a buffer copy refused by the kernel");
      return;
   }
   if (!ptla_texels(dst) || !ptla_texels(src) || dst->cpp != src->cpp ||
       dst->planes != src->planes ||
       util_format_get_blocksize(pdst->format) != util_format_get_blocksize(psrc->format)) {
      util_resource_copy_region(pctx, pdst, dst_level, dstx, dsty, dstz, psrc, src_level, box);
      return;
   }
   /* Direct CPU memmove bypass for small idle strided texture copies (avoids serial PTLA). */
   const unsigned planes = MAX2(dst->planes, 1);
   const uint64_t copy_bytes =
      (uint64_t)box->width * box->height * box->depth * planes * dst->cpp;
   const uint64_t cpu_tex_limit = src->bo->cdram ? 4096 : 32768;
   if (copy_bytes <= cpu_tex_limit &&
       !(ctx->job && (psp2sgx_job_uses_bo(ctx->job, dst->bo, false) ||
                      psp2sgx_job_uses_bo(ctx->job, src->bo, true))) &&
       psp2sgx_bo_wait(dst->bo, PSP2SGX_BO_WAIT_WRITE, 0) &&
       (dst->bo == src->bo || psp2sgx_bo_wait(src->bo, PSP2SGX_BO_WAIT_READ, 0))) {
      uint8_t *dmap = psp2sgx_bo_map(dst->bo);
      uint8_t *smap = dst->bo == src->bo ? dmap : psp2sgx_bo_map(src->bo);

      if (dmap && smap) {
         const size_t row_bytes = (size_t)box->width * dst->cpp;
         const uint32_t dstride = dst->stride[dst_level];
         const uint32_t sstride = src->stride[src_level];

         for (int z = 0; z < box->depth; z++) {
            for (unsigned p = 0; p < planes; p++) {
               uint8_t *dp = dmap + dst->offset[dst_level] +
                             (dstz + z) * dst->slice_size[dst_level] +
                             p * dst->plane_size + dsty * dstride + dstx * dst->cpp;
               uint8_t *sp = smap + src->offset[src_level] +
                             (box->z + z) * src->slice_size[src_level] +
                             p * src->plane_size + box->y * sstride + box->x * src->cpp;
               if (row_bytes == dstride && row_bytes == sstride) {
                  memmove(dp, sp, row_bytes * box->height);
               } else if (dst->bo == src->bo && dp > sp &&
                          dp < sp + (size_t)box->height * sstride) {
                  for (int y = box->height - 1; y >= 0; y--)
                     memmove(dp + (size_t)y * dstride, sp + (size_t)y * sstride, row_bytes);
               } else {
                  for (int y = 0; y < box->height; y++)
                     memmove(dp + (size_t)y * dstride, sp + (size_t)y * sstride, row_bytes);
               }
            }
         }
         dst->color_invalid = false;
         return;
      }
   }

   /* the unit's texels: 8 bytes as two words */
   const unsigned k = dst->cpp == 8 ? 2 : 1, cpp = dst->cpp / k;

   assert(psp2sgx_ptla_copies(cpp) && (box->x + box->width) * k <= 8192 &&
          (dstx + box->width) * k <= 8192);
   struct psp2sgx_ptla_blit blits[28];
   unsigned nb = 0;
   for (int z = 0; z < box->depth; z++) {
      for (unsigned p = 0; p < planes; p++) {
         blits[nb++] = (struct psp2sgx_ptla_blit) {
            .dst_offset = dst->offset[dst_level] + (dstz + z) * dst->slice_size[dst_level] +
                          p * dst->plane_size,
            .dst_stride = dst->stride[dst_level],
            .dst_layout = PSP2SGX_PTLA_STRIDED,
            .dx = dstx * k, .dy = dsty,
            .src_offset = src->offset[src_level] + (box->z + z) * src->slice_size[src_level] +
                          p * src->plane_size,
            .src_stride = src->stride[src_level],
            .src_layout = PSP2SGX_PTLA_STRIDED,
            .sx = box->x * k, .sy = box->y,
            .w = box->width * k, .h = box->height,
            .cpp = cpp,
         };
         if (nb == ARRAY_SIZE(blits)) {
            if (!psp2sgx_ptla_copy_batch(ctx, dst->bo, src->bo, blits, nb)) {
               mesa_loge("psp2sgx: a texture copy refused by the kernel");
               return;
            }
            nb = 0;
         }
      }
   }
   if (nb && !psp2sgx_ptla_copy_batch(ctx, dst->bo, src->bo, blits, nb))
      mesa_loge("psp2sgx: a texture copy refused by the kernel");
}

static bool
generate_mipmap(struct pipe_context *pctx, struct pipe_resource *prsc,
                enum pipe_format format, unsigned base_level, unsigned last_level,
                unsigned first_layer, unsigned last_layer)
{
   struct psp2sgx_context *ctx = psp2sgx_context(pctx);
   struct psp2sgx_resource *rsc = psp2sgx_resource(prsc);
   const int pf = psp2sgx_ptla_format(format);
   struct psp2sgx_bo *staging = NULL;
   uint32_t chain[PSP2SGX_MAX_LEVELS + 1];   /* the staging chain's levels */
   unsigned level, layer;
   bool ok = true;

   if (pf < 0 || util_format_get_blocksize(format) != rsc->cpp ||
       (prsc->target != PIPE_TEXTURE_2D && prsc->target != PIPE_TEXTURE_2D_ARRAY &&
        prsc->target != PIPE_TEXTURE_CUBE && prsc->target != PIPE_TEXTURE_CUBE_ARRAY))
      return false;
   chain[base_level] = 0;
   for (level = base_level; level < last_level; level++) {
      const unsigned w = u_minify(prsc->width0, level), h = u_minify(prsc->height0, level);

      if (w != 2 * u_minify(prsc->width0, level + 1) ||
          h != 2 * u_minify(prsc->height0, level + 1))
         return false;
      chain[level + 1] = chain[level] + align(w * h * rsc->cpp, 4);
   }
   if (rsc->twiddled) {
      const unsigned side = u_minify(prsc->width0, last_level);

      staging = psp2sgx_bo_create(ctx->screen,
                                  chain[last_level] + align(side * side * rsc->cpp, 4),
                                  PSP2SGX_BO_HEAP_GENERAL, "mipmap staging");
      if (!staging)
         return false;
   }
   for (layer = first_layer; ok && layer <= last_layer; layer++) {
      for (level = base_level; ok && level < last_level; level++) {
         const unsigned w = u_minify(prsc->width0, level + 1);
         const unsigned h = u_minify(prsc->height0, level + 1);
         struct psp2sgx_ptla_surface src, dst;

         if (!staging) {
            src = (struct psp2sgx_ptla_surface){
               rsc->bo, layer * rsc->face_size + rsc->offset[level], rsc->stride[level],
               PSP2SGX_PTLA_STRIDED,
            };
            dst = (struct psp2sgx_ptla_surface){
               rsc->bo, layer * rsc->face_size + rsc->offset[level + 1],
               rsc->stride[level + 1], PSP2SGX_PTLA_STRIDED,
            };
            ok = psp2sgx_ptla_halve(ctx, pf, &dst, &src, w, h);
            continue;
         }
         src = (struct psp2sgx_ptla_surface){
            staging, chain[level], 2 * w * rsc->cpp, PSP2SGX_PTLA_STRIDED,
         };
         /* a 1x1 level's one row: a word, the least stride measured */
         dst = (struct psp2sgx_ptla_surface){
            staging, chain[level + 1], h == 1 ? 4 : w * rsc->cpp, PSP2SGX_PTLA_STRIDED,
         };
         if (level == base_level)
            ok = twiddled_copy(ctx, rsc, level, layer, &src, false);
         ok = ok && psp2sgx_ptla_halve(ctx, pf, &dst, &src, w, h) &&
              twiddled_copy(ctx, rsc, level + 1, layer, &dst, true);
      }
   }
   /* the copies hold the BO in the kernel; the cache takes it once idle */
   if (staging)
      psp2sgx_bo_unreference(&staging);
   return ok;
}

void
psp2sgx_resource_context_init(struct pipe_context *pctx)
{
   pctx->buffer_map = transfer_map;
   pctx->texture_map = transfer_map;
   pctx->buffer_unmap = transfer_unmap;
   pctx->texture_unmap = transfer_unmap;
   pctx->transfer_flush_region = transfer_flush_region;
   pctx->buffer_subdata = u_default_buffer_subdata;
   pctx->texture_subdata = u_default_texture_subdata;
   pctx->resource_copy_region = resource_copy_region;
   pctx->generate_mipmap = generate_mipmap;
   pctx->flush_resource = flush_resource;
   pctx->invalidate_resource = invalidate_resource;
   pctx->resource_release = u_default_resource_release;
}
