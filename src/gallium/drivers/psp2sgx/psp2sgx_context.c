/*
 * Copyright © 2026 Willi Ye
 * SPDX-License-Identifier: MIT
 */
#include <stdint.h>
#include <stdio.h>
#include <unistd.h>
#include <xf86drm.h>
#include "drm-uapi/drm.h"

#include "indices/u_primconvert.h"
#include "util/u_blitter.h"
#include "util/u_debug_cb.h"
#include "util/u_framebuffer.h"
#include "util/u_inlines.h"
#include "util/log.h"
#include "util/u_memory.h"
#include "util/u_prim.h"
#include "util/u_simple_shaders.h"
#include "util/u_upload_mgr.h"

#include "psp2sgx_context.h"
#include "psp2sgx_fence.h"
#include "psp2sgx_job.h"
#include "psp2sgx_render.h"
#include "psp2sgx_resource.h"

/* The fence of the job submitted last, which ends after every job before it (the kernel's
 * jobs end in order, on one fence context): the fence a flush hands out */
void
psp2sgx_last_fence(struct psp2sgx_context *ctx, int fd)
{
   struct pipe_fence_handle *f = psp2sgx_fence_create(fd);

   ctx->base.screen->fence_reference(ctx->base.screen, &ctx->last_fence, NULL);
   ctx->last_fence = f;
   ctx->last_syncobj_valid = false;
}

void
psp2sgx_last_syncobj(struct psp2sgx_context *ctx, uint32_t syncobj)
{
   ctx->base.screen->fence_reference(ctx->base.screen, &ctx->last_fence, NULL);
   ctx->last_syncobj = syncobj;
   ctx->last_syncobj_valid = syncobj != 0;
}

uint32_t
psp2sgx_next_syncobj(struct psp2sgx_context *ctx)
{
   if (!ctx->has_syncobjs)
      return 0;
   return ctx->syncobjs[ctx->syncobj_next & (PSP2SGX_SYNCOBJ_RING - 1)];
}

void
psp2sgx_flush(struct psp2sgx_context *ctx, struct pipe_fence_handle **fence)
{
   struct psp2sgx_job *job = ctx->job;
   int fd = -1;

   ctx->job = NULL;
   if (job) {
      psp2sgx_trace_begin("psp2sgx flush");
      fd = psp2sgx_job_submit(ctx, job, fence != NULL);
      psp2sgx_job_destroy(job);
      psp2sgx_trace_end();
      if (fd >= 0)
         psp2sgx_last_fence(ctx, fd);
   }
   if (fence) {
      /* nothing new: the last job's fence covers everything submitted */
      if (!ctx->last_fence && ctx->last_syncobj_valid) {
         struct drm_syncobj_handle exp = {
            .handle = ctx->last_syncobj,
            .flags = DRM_SYNCOBJ_HANDLE_TO_FD_FLAGS_EXPORT_SYNC_FILE,
            .fd = -1,
         };
         if (!psp2sgx_ioctl(ctx->screen, DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, &exp) && exp.fd >= 0) {
            psp2sgx_last_fence(ctx, exp.fd);
         } else {
            /* Do not return a prematurely-signalled fence for pending work. */
            int64_t timeout_ns = INT64_MAX;
            drmSyncobjWait(ctx->screen->fd, &ctx->last_syncobj, 1, timeout_ns,
                           DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL, NULL);
            ctx->last_syncobj_valid = false;
         }
      }
      if (ctx->last_fence)
         ctx->base.screen->fence_reference(ctx->base.screen, fence,
                                           ctx->last_fence);
      else
         *fence = psp2sgx_fence_create(-1);
   }
}

void
psp2sgx_flush_for_resource(struct psp2sgx_context *ctx,
                           struct pipe_resource *prsc, bool write)
{
   struct psp2sgx_resource *rsc = psp2sgx_resource(prsc);

   /* a CPU read waits for the job's writes, a CPU write for all its uses */
   if (ctx->job && psp2sgx_job_uses_bo(ctx->job, rsc->bo, !write))
      psp2sgx_flush(ctx, NULL);
}

static void
pctx_flush(struct pipe_context *pctx, struct pipe_fence_handle **fence,
           unsigned flags)
{
   psp2sgx_flush(psp2sgx_context(pctx), fence);
}

static void
render_condition(struct pipe_context *pctx, struct pipe_query *query,
                 bool condition, enum pipe_render_cond_flag mode)
{
}

static void
context_destroy(struct pipe_context *pctx)
{
   struct psp2sgx_context *ctx = psp2sgx_context(pctx);
   unsigned i;

   psp2sgx_flush(ctx, NULL);
   psp2sgx_render_context_fini(ctx);
   psp2sgx_job_chunks_fini(ctx);
   if (ctx->mask_vs)
      pctx->delete_vs_state(pctx, ctx->mask_vs);
   if (ctx->mask_fs)
      pctx->delete_fs_state(pctx, ctx->mask_fs);
   if (ctx->etc1_fs)
      pctx->delete_fs_state(pctx, ctx->etc1_fs);
   for (unsigned k = 0; k < ARRAY_SIZE(ctx->bc_order_fs); k++)
      if (ctx->bc_order_fs[k])
         pctx->delete_fs_state(pctx, ctx->bc_order_fs[k]);
   for (unsigned k = 0; k < ARRAY_SIZE(ctx->pvrtc_order_fs); k++)
      if (ctx->pvrtc_order_fs[k])
         pctx->delete_fs_state(pctx, ctx->pvrtc_order_fs[k]);
   if (ctx->fetch_sampler)
      pctx->delete_sampler_state(pctx, ctx->fetch_sampler);
   for (unsigned k = 0; k < PSP2SGX_ETC2_KINDS; k++)
      if (ctx->etc2_fs[k])
         pctx->delete_fs_state(pctx, ctx->etc2_fs[k]);
   if (ctx->blitter)
      util_blitter_destroy(ctx->blitter);
   if (ctx->primconvert)
      util_primconvert_destroy(ctx->primconvert);
   if (ctx->primconvert_lists)
      util_primconvert_destroy(ctx->primconvert_lists);
   if (ctx->uploader)
      u_upload_destroy(ctx->uploader);
   if (ctx->last_fence)
      pctx->screen->fence_reference(pctx->screen, &ctx->last_fence, NULL);
   if (ctx->has_syncobjs) {
      for (i = 0; i < PSP2SGX_SYNCOBJ_RING; i++) {
         if (ctx->syncobjs[i]) {
            struct drm_syncobj_destroy d = { .handle = ctx->syncobjs[i] };
            psp2sgx_ioctl(ctx->screen, DRM_IOCTL_SYNCOBJ_DESTROY, &d);
         }
      }
   }
   if (ctx->vis_bo)
      psp2sgx_bo_unreference(&ctx->vis_bo);
   if (ctx->scratch_bo)
      psp2sgx_bo_unreference(&ctx->scratch_bo);
   if (ctx->seq_bo)
      psp2sgx_bo_unreference(&ctx->seq_bo);
   if (ctx->in_fence_fd >= 0)
      close(ctx->in_fence_fd);
   psp2sgx_compute_destroy(ctx);
   util_unreference_framebuffer_state(&ctx->framebuffer);
   for (i = 0; i < PSP2SGX_STAGES * SGX_MAX_SAMPLERS; i++)
      pipe_sampler_view_reference(&ctx->views[i / SGX_MAX_SAMPLERS][i % SGX_MAX_SAMPLERS], NULL);
   for (i = 0; i < PSP2SGX_STAGES * SGX_MAX_SSBOS; i++)
      pipe_resource_reference(&ctx->ssbo[i / SGX_MAX_SSBOS][i % SGX_MAX_SSBOS].buffer, NULL);
   for (i = 0; i < PSP2SGX_STAGES * SGX_MAX_VS_IMAGES; i++)
      pipe_resource_reference(&ctx->images[i / SGX_MAX_VS_IMAGES][i % SGX_MAX_VS_IMAGES].resource,
                              NULL);
   for (i = 0; i < PIPE_MAX_SO_BUFFERS; i++)
      pipe_so_target_reference(&ctx->so_targets[i], NULL);
   for (i = 0; i < PIPE_MAX_ATTRIBS; i++)
      pipe_vertex_buffer_unreference(&ctx->vertex_buffers[i]);
   for (i = 0; i < PSP2SGX_STAGES * SGX_MAX_UBOS; i++)
      pipe_resource_reference(&ctx->constbuf[i / SGX_MAX_UBOS][i % SGX_MAX_UBOS].buffer, NULL);
   slab_destroy_child(&ctx->transfer_pool);
   FREE(ctx);
}

/* A GPU stop ends the process whose job stopped it (SIGBUS with a GPU core dump) and every
 * other process's jobs run again (the psp2sgx kernel): a context still running was never
 * reset */
static enum pipe_reset_status
get_device_reset_status(struct pipe_context *pctx)
{
   return PIPE_NO_RESET;
}

struct pipe_context *
psp2sgx_context_create(struct pipe_screen *pscreen, void *priv, unsigned flags)
{
   struct psp2sgx_screen *screen = psp2sgx_screen(pscreen);
   struct psp2sgx_context *ctx = CALLOC_STRUCT(psp2sgx_context);
   struct pipe_context *pctx;

   if (!ctx)
      return NULL;
   pctx = &ctx->base;
   pctx->screen = pscreen;
   pctx->priv = priv;
   ctx->screen = screen;
   ctx->in_fence_fd = -1;
   ctx->submit_seq = 1;
   ctx->has_syncobjs = true;
   for (unsigned s = 0; s < PSP2SGX_SYNCOBJ_RING; s++) {
      struct drm_syncobj_create c = { 0 };
      if (psp2sgx_ioctl(screen, DRM_IOCTL_SYNCOBJ_CREATE, &c) || !c.handle) {
         for (unsigned j = 0; j < s; j++) {
            struct drm_syncobj_destroy d = { .handle = ctx->syncobjs[j] };
            psp2sgx_ioctl(screen, DRM_IOCTL_SYNCOBJ_DESTROY, &d);
            ctx->syncobjs[j] = 0;
         }
         ctx->has_syncobjs = false;
         break;
      }
      ctx->syncobjs[s] = c.handle;
   }
   ctx->robust = flags & PIPE_CONTEXT_ROBUST_BUFFER_ACCESS;
   psp2sgx_update_draw_slow_flags(ctx);
   ctx->base.get_device_reset_status = get_device_reset_status;
   ctx->sample_mask = ~0u;
   ctx->dirty = PSP2SGX_DIRTY_ALL;
   ctx->clip_dirty = ctx->raster_dirty = true;
   slab_create_child(&ctx->transfer_pool, &screen->transfer_pool);

   pctx->destroy = context_destroy;
   pctx->flush = pctx_flush;
   pctx->set_debug_callback = u_default_set_debug_callback;
   pctx->render_condition = render_condition;
   psp2sgx_query_context_init(pctx);
   psp2sgx_so_context_init(pctx);
   psp2sgx_state_init(pctx);
   psp2sgx_program_init(pctx);
   psp2sgx_resource_context_init(pctx);
   psp2sgx_fence_context_init(pctx);
   psp2sgx_draw_init(pctx);
   psp2sgx_compute_init(pctx);

   /* user vertex arrays, indices and constants go through this (PIPE_BUFFER,
    * so system memory) */
   ctx->uploader = u_upload_create_default(pctx);
   if (!ctx->uploader)
      goto fail;
   pctx->stream_uploader = ctx->uploader;
   pctx->const_uploader = ctx->uploader;

   ctx->blitter = util_blitter_create(pctx);
   if (!ctx->blitter)
      goto fail;
   {
      const struct pipe_sampler_state fetch = {
         .wrap_s = PIPE_TEX_WRAP_CLAMP_TO_EDGE, .wrap_t = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
         .wrap_r = PIPE_TEX_WRAP_CLAMP_TO_EDGE, .min_img_filter = PIPE_TEX_FILTER_NEAREST,
         .mag_img_filter = PIPE_TEX_FILTER_NEAREST, .min_mip_filter = PIPE_TEX_MIPFILTER_NEAREST,
         .max_lod = 15.0f,
      };

      ctx->fetch_sampler = pctx->create_sampler_state(pctx, &fetch);
      if (!ctx->fetch_sampler)
         goto fail;
   }
   {
      const enum tgsi_semantic names[] = { TGSI_SEMANTIC_POSITION };
      const unsigned indexes[] = { 0 };

      ctx->mask_vs = util_make_vertex_passthrough_shader(pctx, 1, names, indexes, false);
      ctx->mask_fs = util_make_empty_fragment_shader(pctx);
      if (!ctx->mask_vs || !ctx->mask_fs)
         goto fail;
   }
   /* the VDM draws lists, strips and fans of triangles, line lists and
    * points (b: no line strips on SGX543); u_primconvert turns the rest
    * into triangle and line lists */
   ctx->primconvert = util_primconvert_create(pctx,
                                              (1 << MESA_PRIM_POINTS) |
                                              (1 << MESA_PRIM_LINES) |
                                              (1 << MESA_PRIM_TRIANGLES) |
                                              (1 << MESA_PRIM_TRIANGLE_STRIP) |
                                              (1 << MESA_PRIM_TRIANGLE_FAN));
   ctx->primconvert_lists = util_primconvert_create(pctx,
                                                    (1 << MESA_PRIM_POINTS) |
                                                    (1 << MESA_PRIM_LINES) |
                                                    (1 << MESA_PRIM_TRIANGLES));
   if (!ctx->primconvert || !ctx->primconvert_lists)
      goto fail;
   return pctx;

fail:
   context_destroy(pctx);
   return NULL;
}
