/*
 * Copyright © 2026 Willi Ye
 * SPDX-License-Identifier: MIT
 *
 * The 2D unit's copies as TRANSFER jobs (psp2sgx_ptla.h).
 */
#include <assert.h>
#include <errno.h>
#include <string.h>
#include <unistd.h>

#include "util/log.h"
#include "util/macros.h"
#include "util/u_math.h"

#include "drm-uapi/psp2sgx_drm.h"

#include "psp2sgx_bo.h"
#include "psp2sgx_context.h"
#include "psp2sgx_job.h"
#include "psp2sgx_ptla.h"
#include "psp2sgx_screen.h"

/* command blocks (the SGX hardware notes) */
#define PTLA_SRCOFF   0x10000000u
#define PTLA_SRC_SURF 0x40000000u
#define PTLA_DST_SURF 0x50000000u
#define PTLA_BLIT     0x60000000u
#define PTLA_DOWNSCALE (1u << 7)

/* A copy between two surfaces of one of these formats moves the texels
 * exactly, in either layout (DevKit ptlatest): U8, U88, 8888 */
static const uint8_t ptla_format[5] = { [1] = 0, [2] = 4, [4] = 6 };

bool
psp2sgx_ptla_copies(unsigned cpp)
{
   return cpp == 1 || cpp == 2 || cpp == 4;
}

int
psp2sgx_ptla_format(enum pipe_format format)
{
   switch (format) {
   case PIPE_FORMAT_R8G8B8A8_UNORM:
   case PIPE_FORMAT_R8G8B8X8_UNORM:
   case PIPE_FORMAT_B8G8R8A8_UNORM:
   case PIPE_FORMAT_B8G8R8X8_UNORM:
      return 6;
   case PIPE_FORMAT_B5G6R5_UNORM:
      return 3;
   case PIPE_FORMAT_B5G5R5A1_UNORM:
      return 2;
   case PIPE_FORMAT_B4G4R4A4_UNORM:
      return 1;
   case PIPE_FORMAT_L8A8_UNORM:
      return 4;
   case PIPE_FORMAT_A8_UNORM:
   case PIPE_FORMAT_L8_UNORM:
      return 0;
   default:
      return -1;
   }
}

static uint32_t
surf(uint32_t block, const struct psp2sgx_ptla_surface *s, unsigned format)
{
   return block | (uint32_t)s->layout << 22 | format << 16 | s->stride;
}

static uint32_t
xy(unsigned x, unsigned y)
{
   return (uint32_t)x << 13 | y;
}

/* a twiddled surface only whole: its power-of-two square from (0, 0) */
ASSERTED static bool
twiddle_ok(const struct psp2sgx_ptla_surface *s, unsigned cpp, unsigned x,
           unsigned y, unsigned w, unsigned h)
{
   return s->layout != PSP2SGX_PTLA_TWIDDLED ||
          (x == 0 && y == 0 && w == h && util_is_power_of_two_nonzero(w) &&
           s->stride == w * cpp);
}

/* One blit of sw x sh texels at (sx, sy) to w x h at (dx, dy) as a job */
static bool
blit(struct psp2sgx_context *ctx, unsigned format, uint32_t flags,
     const struct psp2sgx_ptla_surface *dst, unsigned dx, unsigned dy,
     unsigned w, unsigned h, const struct psp2sgx_ptla_surface *src,
     unsigned sx, unsigned sy, unsigned sw, unsigned sh)
{
   const uint32_t words[] = {
      surf(PTLA_SRC_SURF, src, format), src->bo->gpu_va + src->offset,
      PTLA_SRCOFF | xy(sx, sy), xy(sw, sh),
      surf(PTLA_DST_SURF, dst, format), dst->bo->gpu_va + dst->offset,
      PTLA_BLIT | flags, xy(dx, dy), xy(w, h),
   };
   struct drm_psp2sgx_submit_bo bos[2] = {
      { dst->bo->handle, PSP2SGX_SUBMIT_BO_WRITE },
      { src->bo->handle, 0 },
   };
   struct drm_psp2sgx_submit submit;

   /* coordinates and sizes are 13 bits, strides 16, addresses words */
   if (dx + w > 8192 || dy + h > 8192 || sx + sw > 8192 || sy + sh > 8192 ||
       src->stride >= 65536 || dst->stride >= 65536 ||
       ((src->bo->gpu_va + src->offset) & 3) || ((dst->bo->gpu_va + dst->offset) & 3)) {
      mesa_loge("psp2sgx: invalid PTLA blit bounds/alignment");
      return false;
   }

   /* the pending render first when it uses what this writes or writes what
    * this reads: the kernel orders the jobs as they come */
   if (ctx->job && (psp2sgx_job_uses_bo(ctx->job, dst->bo, false) ||
                    psp2sgx_job_uses_bo(ctx->job, src->bo, true)))
      psp2sgx_flush(ctx, NULL);

   if (ctx->screen->debug & PSP2SGX_DEBUG_PTLA)
      mesa_logi("psp2sgx: 2D blit %ux%u -> %ux%u: src BO %u va 0x%x size %u +0x%x stride %u "
                "layout %u at %u,%u -> dst BO %u va 0x%x size %u +0x%x stride %u layout %u "
                "at %u,%u; words %08x %08x %08x %08x %08x %08x %08x %08x %08x",
                sw, sh, w, h, src->bo->handle, src->bo->gpu_va, src->bo->size, src->offset,
                src->stride, src->layout, sx, sy, dst->bo->handle, dst->bo->gpu_va,
                dst->bo->size, dst->offset, dst->stride, dst->layout, dx, dy, words[0],
                words[1], words[2], words[3], words[4], words[5], words[6], words[7],
                words[8]);
   uint32_t out_sync = psp2sgx_next_syncobj(ctx);
   memset(&submit, 0, sizeof(submit));
   submit.bos = (uintptr_t)bos;
   submit.nr_bos = dst->bo == src->bo ? 1 : 2;
   submit.cmds = (uintptr_t)words;
   submit.nr_cmds = sizeof(words) / sizeof(words[0]);
   submit.type = PSP2SGX_JOB_TRANSFER;
   submit.flags = out_sync ? 0 : PSP2SGX_SUBMIT_FENCE_FD_OUT;
   submit.out_sync = out_sync;
   submit.fence_fd = -1;
   if (ctx->in_fence_fd >= 0) {
      submit.flags |= PSP2SGX_SUBMIT_FENCE_FD_IN;
      submit.fence_fd = ctx->in_fence_fd;
   }
   if (psp2sgx_ioctl(ctx->screen, DRM_IOCTL_PSP2SGX_SUBMIT, &submit)) {
      mesa_loge("psp2sgx: 2D blit to %ux%u refused: %s", w, h, strerror(errno));
      return false;
   }
   if (ctx->in_fence_fd >= 0) {
      close(ctx->in_fence_fd);
      ctx->in_fence_fd = -1;
   }
   /* a flush after it hands out a fence that waits for it too */
   ctx->submit_seq++;
   if (out_sync)
      ctx->syncobj_next++;
   dst->bo->gpu_written = true;
   if (out_sync)
      psp2sgx_last_syncobj(ctx, out_sync);
   else
      psp2sgx_last_fence(ctx, submit.fence_fd);
   return true;
}

bool
psp2sgx_ptla_copy(struct psp2sgx_context *ctx, unsigned cpp,
                  const struct psp2sgx_ptla_surface *dst, unsigned dx,
                  unsigned dy, const struct psp2sgx_ptla_surface *src,
                  unsigned sx, unsigned sy, unsigned w, unsigned h)
{
   assert(psp2sgx_ptla_copies(cpp));
   assert(twiddle_ok(dst, cpp, dx, dy, w, h) && twiddle_ok(src, cpp, sx, sy, w, h));
   assert(dst->layout == PSP2SGX_PTLA_STRIDED || src->layout == PSP2SGX_PTLA_STRIDED);
   return blit(ctx, ptla_format[cpp], 0, dst, dx, dy, w, h, src, sx, sy, w, h);
}

bool
psp2sgx_ptla_copy_batch(struct psp2sgx_context *ctx,
                        struct psp2sgx_bo *dst_bo,
                        struct psp2sgx_bo *src_bo,
                        const struct psp2sgx_ptla_blit *blits,
                        unsigned count)
{
   const unsigned max_per_job = PSP2SGX_MAX_TRANSFER_WORDS / 9u;
   uint32_t words[PSP2SGX_MAX_TRANSFER_WORDS];
   struct drm_psp2sgx_submit_bo bos[2] = {
      { dst_bo->handle, PSP2SGX_SUBMIT_BO_WRITE },
      { src_bo->handle, 0 },
   };

   if (!count)
      return true;
   if (ctx->job && (psp2sgx_job_uses_bo(ctx->job, dst_bo, false) ||
                    psp2sgx_job_uses_bo(ctx->job, src_bo, true)))
      psp2sgx_flush(ctx, NULL);

   for (unsigned base = 0; base < count; base += max_per_job) {
      const unsigned n = MIN2(count - base, max_per_job);
      uint32_t nw = 0;

      for (unsigned i = 0; i < n; i++) {
         const struct psp2sgx_ptla_blit *b = &blits[base + i];
         const struct psp2sgx_ptla_surface ds = {
            dst_bo, b->dst_offset, b->dst_stride, b->dst_layout,
         };
         const struct psp2sgx_ptla_surface ss = {
            src_bo, b->src_offset, b->src_stride, b->src_layout,
         };
         const unsigned fmt = ptla_format[b->cpp];

         if (!psp2sgx_ptla_copies(b->cpp) ||
             !twiddle_ok(&ds, b->cpp, b->dx, b->dy, b->w, b->h) ||
             !twiddle_ok(&ss, b->cpp, b->sx, b->sy, b->w, b->h) ||
             (ds.layout != PSP2SGX_PTLA_STRIDED && ss.layout != PSP2SGX_PTLA_STRIDED) ||
             b->dx + b->w > 8192 || b->dy + b->h > 8192 ||
             b->sx + b->w > 8192 || b->sy + b->h > 8192 ||
             b->src_stride >= 65536 || b->dst_stride >= 65536 ||
             ((src_bo->gpu_va + b->src_offset) & 3) ||
             ((dst_bo->gpu_va + b->dst_offset) & 3)) {
            mesa_loge("psp2sgx: invalid batched PTLA blit bounds/alignment");
            return false;
         }

         words[nw++] = surf(PTLA_SRC_SURF, &ss, fmt);
         words[nw++] = src_bo->gpu_va + b->src_offset;
         words[nw++] = PTLA_SRCOFF | xy(b->sx, b->sy);
         words[nw++] = xy(b->w, b->h);
         words[nw++] = surf(PTLA_DST_SURF, &ds, fmt);
         words[nw++] = dst_bo->gpu_va + b->dst_offset;
         words[nw++] = PTLA_BLIT;
         words[nw++] = xy(b->dx, b->dy);
         words[nw++] = xy(b->w, b->h);
      }
      uint32_t out_sync = psp2sgx_next_syncobj(ctx);
      struct drm_psp2sgx_submit submit;
      memset(&submit, 0, sizeof(submit));
      submit.bos = (uintptr_t)bos;
      submit.nr_bos = dst_bo == src_bo ? 1 : 2;
      submit.cmds = (uintptr_t)words;
      submit.nr_cmds = nw;
      submit.type = PSP2SGX_JOB_TRANSFER;
      submit.flags = out_sync ? 0 : PSP2SGX_SUBMIT_FENCE_FD_OUT;
      submit.out_sync = out_sync;
      submit.fence_fd = -1;
      if (ctx->in_fence_fd >= 0) {
         submit.flags |= PSP2SGX_SUBMIT_FENCE_FD_IN;
         submit.fence_fd = ctx->in_fence_fd;
      }
      if (psp2sgx_ioctl(ctx->screen, DRM_IOCTL_PSP2SGX_SUBMIT, &submit)) {
         mesa_loge("psp2sgx: batched 2D blit (%u ops) refused: %s", n, strerror(errno));
         return false;
      }
      if (ctx->in_fence_fd >= 0) {
         close(ctx->in_fence_fd);
         ctx->in_fence_fd = -1;
      }
      ctx->submit_seq++;
      if (out_sync)
         ctx->syncobj_next++;
      dst_bo->gpu_written = true;
      if (out_sync)
         psp2sgx_last_syncobj(ctx, out_sync);
      else
         psp2sgx_last_fence(ctx, submit.fence_fd);
   }
   return true;
}

bool
psp2sgx_ptla_halve(struct psp2sgx_context *ctx, unsigned format,
                   const struct psp2sgx_ptla_surface *dst,
                   const struct psp2sgx_ptla_surface *src, unsigned w, unsigned h)
{
   /*
    * The unit's box filter goes wrong for a destination over 8 wide, under
    * 8 high and 5 to 7 past a multiple of 8 wide; the DDK (HW BRN 34939)
    * sends those columns as a blit of their own.
    */
   const unsigned rest = w > 8 && h < 8 && w % 8 >= 5 ? w % 8 : 0;

   assert(dst->layout == PSP2SGX_PTLA_STRIDED && src->layout == PSP2SGX_PTLA_STRIDED);
   return blit(ctx, format, PTLA_DOWNSCALE, dst, 0, 0, w - rest, h, src, 0, 0,
               2 * (w - rest), 2 * h) &&
          (!rest || blit(ctx, format, PTLA_DOWNSCALE, dst, w - rest, 0, rest, h, src,
                         2 * (w - rest), 0, 2 * rest, 2 * h));
}
