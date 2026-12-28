/*
 * Copyright © 2026 Willi Ye
 * SPDX-License-Identifier: MIT
 *
 * Jobs: bookkeeping (referenced BOs, the data and PDS arenas) and the
 * submit.  The hardware encoding of draws and of the two passes is in
 * psp2sgx_render.c.
 */
#include <errno.h>
#include <poll.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include "util/log.h"
#include "util/u_inlines.h"
#include "util/u_memory.h"

#include "psp2sgx_bo.h"
#include "psp2sgx_job.h"
#include "psp2sgx_render.h"
#include "psp2sgx_resource.h"

#define ARENA_CHUNK (64 * 1024)

/*
 * The arenas' chunks stay with the context, as libgxm's ring buffers stay
 * with it: a submitted job's chunks wait behind its fence, and a new job
 * takes the free ones first.  A chunk created for each job (from the BO
 * cache, which gives up at the first busy BO once the CPU runs ahead of the
 * GPU) cost the kernel's page clearing, cache cleaning and mapping.
 */
static void
chunks_reclaim(struct psp2sgx_context *ctx)
{
   struct psp2sgx_chunk *c = ctx->busy_chunks.data;
   unsigned n = util_dynarray_num_elements(&ctx->busy_chunks, struct psp2sgx_chunk);

   /* jobs end in order: the first busy chunk left ends the scan */
   while (ctx->busy_first < n &&
          psp2sgx_bo_wait(c[ctx->busy_first].bo, PSP2SGX_BO_WAIT_WRITE, 0)) {
      struct psp2sgx_chunk *done = &c[ctx->busy_first++];
      unsigned arena = done->bo->heap == PSP2SGX_BO_HEAP_PDS;

      util_dynarray_append_typed(&ctx->free_chunks[arena], struct psp2sgx_bo *, done->bo);
   }
   /* with jobs always in flight the list never empties: move what is left
    * to its start once the reclaimed part is the larger */
   if (ctx->busy_first && ctx->busy_first * 2 >= n) {
      memmove(c, c + ctx->busy_first, (n - ctx->busy_first) * sizeof(*c));
      ctx->busy_chunks.size = (n - ctx->busy_first) * sizeof(*c);
      ctx->busy_first = 0;
   }
}

static struct psp2sgx_bo *
chunk_get(struct psp2sgx_context *ctx, bool pds, uint32_t heap)
{
   struct util_dynarray *free_list = &ctx->free_chunks[pds];

   if (!util_dynarray_num_elements(free_list, struct psp2sgx_bo *))
      chunks_reclaim(ctx);
   if (util_dynarray_num_elements(free_list, struct psp2sgx_bo *))
      return util_dynarray_pop(free_list, struct psp2sgx_bo *);
   return psp2sgx_bo_create(ctx->screen, ARENA_CHUNK, heap, pds ? "job pds" : "job data");
}

void
psp2sgx_job_chunks_fini(struct psp2sgx_context *ctx)
{
   unsigned n = util_dynarray_num_elements(&ctx->busy_chunks, struct psp2sgx_chunk);
   struct psp2sgx_chunk *c = ctx->busy_chunks.data;

   for (unsigned i = ctx->busy_first; i < n; i++)
      psp2sgx_bo_unreference(&c[i].bo);
   util_dynarray_fini(&ctx->busy_chunks);
   for (unsigned a = 0; a < 2; a++) {
      util_dynarray_foreach(&ctx->free_chunks[a], struct psp2sgx_bo *, bo)
         psp2sgx_bo_unreference(bo);
      util_dynarray_fini(&ctx->free_chunks[a]);
   }
   FREE(ctx->submit_bos);
   ctx->submit_bos = NULL;
   ctx->submit_bos_cap = 0;
}

struct psp2sgx_job *
psp2sgx_job_create(struct psp2sgx_context *ctx)
{
   struct psp2sgx_job *job = CALLOC_STRUCT(psp2sgx_job);
   struct pipe_framebuffer_state *fb = &ctx->framebuffer;

   if (!job)
      return NULL;
   job->ctx = ctx;
   {
      uint32_t seq = p_atomic_inc_return(&ctx->screen->job_seq) & 0x0fffffffu;
      if (unlikely(!seq))
         seq = p_atomic_inc_return(&ctx->screen->job_seq) & 0x0fffffffu;
      job->tag = seq << 4;
   }
   job->ta_flag = ctx->is_vulkan ? 0 : PSP2SGX_SUBMIT_BO_TA;
   job->width = fb->width;
   job->height = fb->height;
   job->samples = fb->samples;
   job->cbuf = fb->cbufs[0];
   job->cbuf.texture = NULL;
   pipe_resource_reference(&job->cbuf.texture, fb->cbufs[0].texture);
   job->zsbuf = fb->zsbuf;
   job->zsbuf.texture = NULL;
   pipe_resource_reference(&job->zsbuf.texture, fb->zsbuf.texture);
   /* a layered framebuffer's render covers one layer (psp2sgx_draw.c draw_vbo) */
   if (ctx->fb_layers > 1) {
      if (job->cbuf.last_layer > job->cbuf.first_layer)
         job->cbuf.first_layer = job->cbuf.last_layer = job->cbuf.first_layer + ctx->fb_layer;
      if (job->zsbuf.last_layer > job->zsbuf.first_layer)
         job->zsbuf.first_layer = job->zsbuf.last_layer = job->zsbuf.first_layer + ctx->fb_layer;
   }
   util_dynarray_init(&job->bos, NULL);
   util_dynarray_init(&job->bo_flags, NULL);
   util_dynarray_ensure_cap(&job->bos, 64 * sizeof(struct psp2sgx_bo *));
   util_dynarray_ensure_cap(&job->bo_flags, 64 * sizeof(uint8_t));
   util_dynarray_init(&job->chunks[0], NULL);
   util_dynarray_init(&job->chunks[1], NULL);
   job->data.heap = PSP2SGX_BO_HEAP_GENERAL;
   job->pds.heap = PSP2SGX_BO_HEAP_PDS;
   job->bg_slot = -1;
   job->bg_slot2 = -1;
   job->ta_wait_3d = ctx->next_ta_wait_3d;
   job->ta_wait_3d_img = ctx->next_ta_wait_3d_img;
   ctx->next_ta_wait_3d = false;
   ctx->next_ta_wait_3d_img = false;
   if (job->cbuf.texture)
      psp2sgx_job_add_bo(job, psp2sgx_resource(job->cbuf.texture)->bo, true);
   if (job->zsbuf.texture)
      psp2sgx_job_add_bo(job, psp2sgx_resource(job->zsbuf.texture)->bo, true);
   return job;
}

void
psp2sgx_job_destroy(struct psp2sgx_job *job)
{
   /* chunks of a job that was not submitted: the GPU never had them */
   for (unsigned a = 0; a < 2; a++) {
      util_dynarray_foreach(&job->chunks[a], struct psp2sgx_bo *, bo)
         util_dynarray_append_typed(&job->ctx->free_chunks[a], struct psp2sgx_bo *, *bo);
      util_dynarray_fini(&job->chunks[a]);
   }
   util_dynarray_foreach(&job->bos, struct psp2sgx_bo *, bo)
      psp2sgx_bo_unreference(bo);
   util_dynarray_fini(&job->bos);
   util_dynarray_fini(&job->bo_flags);
   psp2sgx_bo_unreference(&job->data.bo);
   psp2sgx_bo_unreference(&job->pds.bo);
   pipe_resource_reference(&job->cbuf.texture, NULL);
   pipe_resource_reference(&job->zsbuf.texture, NULL);
   FREE(job);
}

struct psp2sgx_job * __attribute__((noinline))
psp2sgx_get_job_slow(struct psp2sgx_context *ctx)
{
   /* a colour buffer, a depth one alone or none (a framebuffer without
    * attachments: its size) */
   if (!ctx->framebuffer.width || !ctx->framebuffer.height)
      return NULL;
   ctx->job = psp2sgx_job_create(ctx);
   return ctx->job;
}

static int
find_bo(struct psp2sgx_job *job, struct psp2sgx_bo *bo)
{
   unsigned n = util_dynarray_num_elements(&job->bos, struct psp2sgx_bo *);
   struct psp2sgx_bo **bos = job->bos.data;

   if (bo->last_job == job && bo->last_job_idx < n && bos[bo->last_job_idx] == bo)
      return (int)bo->last_job_idx;
   for (unsigned i = 0; i < n; i++) {
      if (bos[i] == bo) {
         bo->last_job = job;
         bo->last_job_idx = i;
         return (int)i;
      }
   }
   return -1;
}

void __attribute__((noinline))
psp2sgx_job_add_bo_flags_slow(struct psp2sgx_job *job, struct psp2sgx_bo *bo,
                              uint8_t flags)
{
   int i = find_bo(job, bo);

   if (flags & PSP2SGX_SUBMIT_BO_WRITE)
      bo->gpu_written = true;
   if (i >= 0) {
      uint8_t new_flags = (((uint8_t *)job->bo_flags.data)[i] |= flags);
      p_atomic_set_relaxed(&bo->last_job_tag, job->tag | new_flags);
      return;
   }
   bo->last_job = job;
   bo->last_job_idx = util_dynarray_num_elements(&job->bos, struct psp2sgx_bo *);
   util_dynarray_append_typed(&job->bos, struct psp2sgx_bo *,
                              psp2sgx_bo_reference(bo));
   util_dynarray_append_typed(&job->bo_flags, uint8_t, flags);
   p_atomic_set_relaxed(&bo->last_job_tag, job->tag | flags);
}

bool
psp2sgx_job_uses_bo(struct psp2sgx_job *job, struct psp2sgx_bo *bo,
                    bool write_only)
{
   int i = find_bo(job, bo);

   if (i < 0)
      return false;
   return !write_only ||
          (((uint8_t *)job->bo_flags.data)[i] & PSP2SGX_SUBMIT_BO_WRITE) != 0;
}

struct psp2sgx_bo *
psp2sgx_job_data_chunk(struct psp2sgx_job *job, uint32_t va)
{
   util_dynarray_foreach(&job->chunks[0], struct psp2sgx_bo *, bo) {
      if (va >= (*bo)->gpu_va && va - (*bo)->gpu_va < (*bo)->size)
         return *bo;
   }
   UNREACHABLE("an address outside the job's data chunks");
}

void * __attribute__((noinline))
psp2sgx_job_alloc_slow(struct psp2sgx_job *job, bool pds, uint32_t size,
                       uint32_t align, uint32_t *va)
{
   struct psp2sgx_arena *a = pds ? &job->pds : &job->data;
   uint32_t offset;
   char *map;

   offset = a->bo ? (a->offset + align - 1) & ~(align - 1) : 0;
   if (!a->bo || offset + size > a->bo->size) {
      struct psp2sgx_bo *bo;

      if (size <= ARENA_CHUNK) {
         bo = chunk_get(job->ctx, pds, a->heap);
         if (!bo)
            return NULL;
         /* the job's until its fence, then the context's free list */
         util_dynarray_append_typed(&job->chunks[pds], struct psp2sgx_bo *, bo);
         psp2sgx_bo_reference(bo);
      } else {
         bo = psp2sgx_bo_create(job->ctx->screen, size, a->heap,
                                pds ? "job pds" : "job data");
         if (!bo)
            return NULL;
      }
      /* the job keeps the old chunk until it is done */
      psp2sgx_job_add_bo(job, bo, false);
      psp2sgx_bo_unreference(&a->bo);
      a->bo = bo;
      a->map = NULL;
      a->size = 0;
      offset = 0;
   }
   map = psp2sgx_bo_map(a->bo);
   if (!map)
      return NULL;
   a->map = map;
   a->gpu_va = a->bo->gpu_va;
   a->size = a->bo->size;
   a->offset = offset + size;
   *va = a->gpu_va + offset;
   return map + offset;
}

int
psp2sgx_job_submit(struct psp2sgx_context *ctx, struct psp2sgx_job *job,
                   bool want_fence_fd)
{
   struct psp2sgx_screen *screen = ctx->screen;
   struct drm_psp2sgx_submit submit;
   struct drm_psp2sgx_submit_bo *sbos;
   struct util_dynarray ops;
   unsigned n, i;
   int fd = -1;
   uint32_t out_sync = 0;
   bool submitted = false;

   if (!job->num_draws && !job->clear_color && !job->clear_depth)
      return -1;

   util_dynarray_init(&ops, NULL);
   if (!psp2sgx_render_emit(job, &ops)) {
      mesa_loge_once("psp2sgx: render dropped");
      util_dynarray_fini(&ops);
      return -1;
   }
   n = util_dynarray_num_elements(&job->bos, struct psp2sgx_bo *);
   if (n > ctx->submit_bos_cap) {
      unsigned new_cap = MAX2(n, MAX2(ctx->submit_bos_cap * 2u, 32u));
      struct drm_psp2sgx_submit_bo *grown = realloc(ctx->submit_bos, new_cap * sizeof(*grown));
      if (!grown) {
         util_dynarray_fini(&ops);
         return -1;
      }
      ctx->submit_bos = grown;
      ctx->submit_bos_cap = new_cap;
   }
   sbos = ctx->submit_bos;
   for (i = 0; i < n; i++) {
      sbos[i].handle = ((struct psp2sgx_bo **)job->bos.data)[i]->handle;
      sbos[i].flags = ((uint8_t *)job->bo_flags.data)[i];
   }

   out_sync = psp2sgx_next_syncobj(ctx);
   memset(&submit, 0, sizeof(submit));
   submit.bos = (uintptr_t)sbos;
   submit.nr_bos = n;
   submit.cmds = (uintptr_t)ops.data;
   submit.nr_cmds = util_dynarray_num_elements(&ops,
                                               struct drm_psp2sgx_reg_op);
   submit.type = PSP2SGX_JOB_RENDER;
   submit.flags = ((want_fence_fd || !out_sync) ? PSP2SGX_SUBMIT_FENCE_FD_OUT : 0) |
                  (job->ta_wait_3d ? PSP2SGX_SUBMIT_WAIT_3D : 0);
   submit.out_sync = out_sync;
   submit.fence_fd = -1;
   if (ctx->in_fence_fd >= 0) {
      submit.flags |= PSP2SGX_SUBMIT_FENCE_FD_IN;
      submit.fence_fd = ctx->in_fence_fd;
   }

   if (screen->debug & PSP2SGX_DEBUG_JOBS) {
      const struct drm_psp2sgx_reg_op *op = ops.data;

      fprintf(screen->debug_out, "psp2sgx: job %ux%u, %u draws, %u BOs, %u ops\n",
              job->width, job->height, job->num_draws, n, submit.nr_cmds);
      for (i = 0; i < submit.nr_cmds; i++)
         fprintf(screen->debug_out, "  %s %04x %08x %08x\n",
                 op[i].op == PSP2SGX_REG_WRITE ? "write" : "wait ",
                 op[i].reg, op[i].value, op[i].mask);
   }

   if (submit.nr_cmds > screen->max_reg_ops) {
      mesa_loge("psp2sgx: job needs %u register operations, the "
                "kernel takes %u", submit.nr_cmds, screen->max_reg_ops);
   } else {
      if (psp2sgx_ioctl(screen, DRM_IOCTL_PSP2SGX_SUBMIT, &submit)) {
         mesa_loge("psp2sgx: SUBMIT failed: %s", strerror(errno));
      } else {
         submitted = true;
         ctx->submit_seq++;
         if (out_sync)
            ctx->syncobj_next++;
         if (submit.flags & PSP2SGX_SUBMIT_FENCE_FD_OUT)
            fd = submit.fence_fd;
         else if (out_sync)
            psp2sgx_last_syncobj(ctx, out_sync);
      }
   }
   psp2sgx_render_submitted(job, fd, submitted ? out_sync : 0);
   /* the job's chunks wait behind their BO dma_resv; without a submit they are
    * free again when the job goes (psp2sgx_job_destroy) */
   if (submitted) {
      for (unsigned a = 0; a < 2; a++) {
         util_dynarray_foreach(&job->chunks[a], struct psp2sgx_bo *, bo) {
            struct psp2sgx_chunk c = { *bo };

            util_dynarray_append_typed(&ctx->busy_chunks, struct psp2sgx_chunk, c);
         }
         util_dynarray_clear(&job->chunks[a]);
      }
   }
   if (ctx->in_fence_fd >= 0) {
      /* On success the kernel took its own ref; on failure drop stale wait fd. */
      close(ctx->in_fence_fd);
      ctx->in_fence_fd = -1;
   }
   util_dynarray_fini(&ops);
   return fd;
}
