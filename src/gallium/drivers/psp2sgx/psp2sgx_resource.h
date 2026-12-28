/*
 * Copyright © 2026 Willi Ye
 * SPDX-License-Identifier: MIT
 *
 * Resources.  Textures and render targets are linear: their levels follow
 * each other in one BO, rows padded to the stride the sampler and the pixel
 * back end expect.  Cube maps are twiddled, the only layout the texture unit
 * reads cubes in: the CPU maps a linear staging copy and the 2D unit
 * converts (psp2sgx_ptla.h).
 */
#ifndef PSP2SGX_RESOURCE_H
#define PSP2SGX_RESOURCE_H

#include "pipe/p_state.h"
#include "util/u_math.h"

#include "psp2sgx_bo.h"
#include "psp2sgx_etc2.h"

#define PSP2SGX_MAX_LEVELS 12

struct renderonly_scanout;

struct psp2sgx_resource {
   struct pipe_resource base;
   struct psp2sgx_bo *bo;
   struct renderonly_scanout *scanout;
   uint32_t offset[PSP2SGX_MAX_LEVELS];        /* level start, bytes */
   uint32_t stride[PSP2SGX_MAX_LEVELS];        /* bytes per row */
   uint32_t face_size;                         /* bytes per cube face or array layer */
   /* bytes from a level's layer, face or 3D slice to the next: face_size,
    * or a 3D level's slice in whole pages */
   uint32_t slice_size[PSP2SGX_MAX_LEVELS];
   uint8_t cpp;
   /* four 32-bit channels, which no base format holds: two planes of the
    * texture's layout for 8-byte texels (cpp 8), the second plane_size
    * bytes after the first; transfers split and join the 16-byte texels */
   uint8_t planes;
   /* Z32_FLOAT_S8X24_UINT: the depth an F32 plane (cpp 4) and level 0's
    * stencil a plane of bytes at stencil_offset, rows of
    * stencil_stride, as the ISP's separate stencil loads and stores it
    * (libgxm's DF32_S8); 0 for the other formats */
   uint32_t stencil_offset, stencil_stride, stencil_layer_size;
   uint32_t plane_size;
   /* a multisampled colour texture that keeps its samples (ES 3.1's texture
    * multisample; a renderbuffer does not, psp2sgx_resource.c): level 0 is width0 x sx by height0 x sy texels
    * (psp2sgx_sample_grid), a pixel's samples its sx x sy block, sample s at
    * (s % sx, s / sx), stored by plain emits; a multisampled renderbuffer
    * holds the PBE's average of them instead */
   bool samples_kept;
   /* a twiddled cube (CUBE): stride[level] is the level's side x cpp, a
    * mipmapped one's face slot holds the whole chain to 1x1 */
   bool twiddled;
   /* ETC1 and BC1-BC5 with power-of-two sides (a 2D texture, or ETC1's
    * square cube; others are decoded, etc2 below): the texture unit's 8- or
    * 16-byte blocks (cpp), SWIZZLED (or a CUBE's faces); shadow[level]
    * keeps what the CPU maps, the blocks in GL's order as an R32_UINT
    * texture of two or four words a block (a layer a cube face), which
    * psp2sgx_blocks_upload converts on the GPU */
   bool blocks;
   /* ETC2, EAC and BC: stored as psp2sgx_etc2_decoded() of the format, in its
    * layout (cpp is its); shadow[level] keeps the blocks as for ETC1, two
    * or four words a block, an array's layers or a cube's faces as its
    * layers, which psp2sgx_etc2_upload decodes into the level */
   bool etc2;
   struct pipe_resource *shadow[PSP2SGX_MAX_LEVELS];
   /* bumped whenever the contents change behind the GPU's back */
   uint32_t seqno;
   /* a depth-stencil buffer: a render stored it and nothing invalidated it
    * since, so the next render loads it */
   bool zs_valid;
   /* a colour buffer invalidated via glInvalidateFramebuffer /
    * glDiscardFramebufferEXT: the next render skips the background load */
   bool color_invalid;
   /* EGL_KHR_partial_update damage bounding box in surface pixels */
   bool has_damage;
   unsigned dmg_x0, dmg_y0, dmg_x1, dmg_y1;
};

struct psp2sgx_transfer {
   struct pipe_transfer base;
   struct psp2sgx_bo *staging;  /* the linear copy of a twiddled level */
   uint8_t *joined;             /* a two-plane box's 16-byte texels */
   bool zs;                     /* joined holds Z32_FLOAT_S8X24_UINT texels */
   struct pipe_transfer *inner; /* an ETC1/ETC2 box: the map of its shadow */
};

static inline struct psp2sgx_resource *
psp2sgx_resource(struct pipe_resource *p)
{
   return (struct psp2sgx_resource *)p;
}

/* Linear textures: rows are a multiple of 8 texels (unverified: GXM's
 * rule for linear textures as the SDK describes it), levels 16-byte
 * aligned */
#define PSP2SGX_LINEAR_ALIGN_TEXELS 8

struct psp2sgx_context;

/*
 * A twiddled level of a face and lin, a linear texture of the level's size:
 * the 2D unit copies one into the other, whole, in order with the renders.
 */
bool psp2sgx_zs_target_ok(const struct pipe_surface *zs);
bool psp2sgx_twiddled_level_copy(struct psp2sgx_context *ctx, struct psp2sgx_resource *rsc,
                                 unsigned level, unsigned face,
                                 struct psp2sgx_resource *lin, bool to_twiddled);

/* the format a view of rsc is sampled as: a decoded resource's decoded one */
static inline enum pipe_format
psp2sgx_view_format(const struct psp2sgx_resource *rsc, enum pipe_format format)
{
   return rsc->etc2 ? psp2sgx_etc2_decoded(format) : format;
}

/* A block format level's blocks across, or down: one under a block */
static inline unsigned
psp2sgx_level_blocks_x(const struct pipe_resource *prsc, unsigned level)
{
   return util_format_get_nblocksx(prsc->format, u_minify(prsc->width0, level));
}

static inline unsigned
psp2sgx_level_blocks_y(const struct pipe_resource *prsc, unsigned level)
{
   return util_format_get_nblocksy(prsc->format, u_minify(prsc->height0, level));
}

/* PVRTC1, whose levels the texture unit reads in the order applications give
 * them, but down to one block where theirs hold at least 2x2 */
static inline bool
psp2sgx_pvrtc(enum pipe_format format)
{
   return util_format_description(format)->layout == UTIL_FORMAT_LAYOUT_PVRTC;
}

/* A PVRTC1 level's blocks across, or down, as the texture unit reads it: one
 * or more of 4x4 texels (2bpp: 8x4), the PowerVR driver's level sizes; the
 * formats' blocks are IMG_texture_compression_pvrtc's 2x2 */
static inline unsigned
psp2sgx_pvrtc_blocks_x(const struct pipe_resource *prsc, unsigned level)
{
   return MAX2(u_minify(prsc->width0, level) / (util_format_get_blockwidth(prsc->format) / 2),
               1u);
}

static inline unsigned
psp2sgx_pvrtc_blocks_y(const struct pipe_resource *prsc, unsigned level)
{
   return MAX2(u_minify(prsc->height0, level) / 4, 1u);
}

/*
 * One face of a native block level from its shadow into the texture, on the
 * GPU: a render puts the words in order in lin (psp2sgx_draw.c: ETC1's
 * byte-swapped), the 2D unit twiddles lin into the level
 * (psp2sgx_blocks_twiddle); PVRTC1's level is copied as it is.
 */
bool psp2sgx_blocks_upload(struct psp2sgx_context *ctx, struct psp2sgx_resource *rsc,
                         unsigned level, unsigned layer);
/*
 * One face or layer of an ETC2 or EAC level decoded from its shadow into
 * the texture by a render (psp2sgx_draw.c); a twiddled cube's through a
 * linear texture of the level and the 2D unit.
 */
bool psp2sgx_etc2_upload(struct psp2sgx_context *ctx, struct psp2sgx_resource *rsc,
                         unsigned level, unsigned layer);
/* An ETC1, ETC2 or EAC level's shadow, made the first time: its blocks in rows, an R32_UINT
 * texel for each 4 bytes of a block, an array's layers or a cube's faces as its layers (the
 * CPU's maps and sgxv's copies write it, the uploads above decode it) */
struct pipe_resource *psp2sgx_etc_shadow(struct psp2sgx_context *ctx,
                                         struct psp2sgx_resource *rsc, unsigned level);
bool psp2sgx_blocks_twiddle(struct psp2sgx_context *ctx, struct psp2sgx_resource *rsc,
                          unsigned level, unsigned layer, struct psp2sgx_resource *lin);

struct psp2sgx_buffer_copy_region {
   uint32_t dst_offset;
   uint32_t src_offset;
   uint32_t size;
};

bool psp2sgx_copy_buffer_regions(struct psp2sgx_context *ctx,
                                 struct psp2sgx_resource *dst,
                                 struct psp2sgx_resource *src,
                                 const struct psp2sgx_buffer_copy_region *regions,
                                 unsigned count, bool *used_gpu);

void psp2sgx_resource_screen_init(struct pipe_screen *pscreen);
/* Resources in a BO the caller made, at an offset (sgxv's images, and buffers at 0): the
 * layout of one (the bytes it takes; per level its first byte, row stride and layer stride),
 * and one placed (the BO referenced). A depth target's BO is of the scene heap */
struct psp2sgx_layout {
   uint32_t size;
   uint32_t offset[PSP2SGX_MAX_LEVELS];
   uint32_t stride[PSP2SGX_MAX_LEVELS];
   uint32_t slice_size[PSP2SGX_MAX_LEVELS];
};

bool psp2sgx_resource_layout(struct pipe_screen *pscreen, const struct pipe_resource *templ,
                             struct psp2sgx_layout *layout);
struct pipe_resource *psp2sgx_resource_place(struct pipe_screen *pscreen,
                                             const struct pipe_resource *templ,
                                             struct psp2sgx_bo *bo, uint32_t offset);
void psp2sgx_resource_context_init(struct pipe_context *pctx);

/* The sample grid of a multisampled surface, libgxm's MULTISAMPLE_2X and _4X
 * (the SGX hardware notes, Multisampling): 2x doubles the rows, 4x both
 * sides; 1 x 1 without samples (nr_samples 0 or 1) */
static inline void
psp2sgx_sample_grid(unsigned nr_samples, unsigned *sx, unsigned *sy)
{
   *sx = nr_samples == 4 ? 2 : 1;
   *sy = nr_samples > 1 ? 2 : 1;
}

/* level 0's size in texels: a multisampled texture's or depth buffer's in samples */
static inline void
psp2sgx_resource_texels(const struct psp2sgx_resource *rsc, unsigned *w, unsigned *h)
{
   unsigned sx = 1, sy = 1;

   if (rsc->samples_kept || (rsc->base.nr_samples > 1 && (rsc->base.bind & PIPE_BIND_DEPTH_STENCIL)))
      psp2sgx_sample_grid(rsc->base.nr_samples, &sx, &sy);
   *w = rsc->base.width0 * sx;
   *h = rsc->base.height0 * sy;
}

/* A view its texture words make LINEAR_STRIDED (psp2sgx_state.c plane_words): rows other than
 * the hardware's own 8-texel rounding, which only clamp */
static inline bool
psp2sgx_view_strided(const struct pipe_sampler_view *v)
{
   const struct psp2sgx_resource *rsc = (const struct psp2sgx_resource *)v->texture;
   const unsigned l = v->u.tex.first_level;
   unsigned w, h;

   if (rsc->twiddled || rsc->blocks || v->target == PIPE_BUFFER || v->target == PIPE_TEXTURE_3D)
      return false;
   if (v->format == PIPE_FORMAT_X32_S8X24_UINT)
      return rsc->stencil_stride != align(rsc->base.width0, PSP2SGX_LINEAR_ALIGN_TEXELS);
   if (rsc->base.nr_samples > 1)
      psp2sgx_resource_texels(rsc, &w, &h);
   else
      w = u_minify(rsc->base.width0, l);
   return rsc->stride[l] != align(w, PSP2SGX_LINEAR_ALIGN_TEXELS) * rsc->cpp;
}

static inline uint32_t
psp2sgx_resource_address(struct psp2sgx_resource *rsc, unsigned level,
                         unsigned layer)
{
   return rsc->bo->gpu_va + rsc->offset[level] + layer * rsc->slice_size[level];
}

#endif
