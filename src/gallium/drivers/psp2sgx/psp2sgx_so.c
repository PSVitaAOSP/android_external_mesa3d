/*
 * Copyright © 2026 Willi Ye
 * SPDX-License-Identifier: MIT
 *
 * Transform feedback targets. The vertex program stores the outputs itself
 * (sgx_vec.cpp XfbStore); a target keeps the bytes the draws filled, known
 * exactly from their counts: ES 3.0 captures glDrawArrays of whole points,
 * lines or triangles only (psp2sgx_draw.c).
 */
#include "util/u_inlines.h"
#include "util/os_time.h"
#include "util/u_memory.h"

#include "psp2sgx_bo.h"
#include "psp2sgx_context.h"
#include "psp2sgx_job.h"

static struct pipe_stream_output_target *
create_so_target(struct pipe_context *pctx, struct pipe_resource *prsc,
                 unsigned buffer_offset, unsigned buffer_size)
{
   struct psp2sgx_so_target *t = CALLOC_STRUCT(psp2sgx_so_target);

   if (!t)
      return NULL;
   pipe_reference_init(&t->base.reference, 1);
   pipe_resource_reference(&t->base.buffer, prsc);
   t->base.context = pctx;
   t->base.buffer_offset = buffer_offset;
   t->base.buffer_size = buffer_size;
   return &t->base;
}

static void
so_target_destroy(struct pipe_context *pctx, struct pipe_stream_output_target *target)
{
   psp2sgx_bo_unreference(&((struct psp2sgx_so_target *)target)->pending);
   pipe_resource_reference(&target->buffer, NULL);
   FREE(target);
}

/* The bytes a target holds: a tessellated draw's count (psp2sgx_draw.c tess_draw) waited
 * for, the job that holds its memory flushed first */
uint32_t
psp2sgx_so_filled(struct psp2sgx_so_target *t)
{
   if (t->pending) {
      struct psp2sgx_context *ctx = psp2sgx_context(t->base.context);
      const uint32_t *w;

      if (ctx->job && psp2sgx_job_uses_bo(ctx->job, t->pending, true))
         psp2sgx_flush(ctx, NULL);
      psp2sgx_bo_wait(t->pending, PSP2SGX_BO_WAIT_READ, OS_TIMEOUT_INFINITE);
      w = psp2sgx_bo_map(t->pending);
      if (w)
         t->filled += w[t->pending_word] * t->pending_bytes;
      psp2sgx_bo_unreference(&t->pending);
   }
   return t->filled;
}

/* offsets[i] is where the target's writes start, or -1 to append */
static void
set_so_targets(struct pipe_context *pctx, unsigned num_targets,
               struct pipe_stream_output_target **targets, const unsigned *offsets,
               enum mesa_prim output_prim)
{
   struct psp2sgx_context *ctx = psp2sgx_context(pctx);
   unsigned i;

   for (i = 0; i < PIPE_MAX_SO_BUFFERS; i++) {
      struct pipe_stream_output_target *t = i < num_targets ? targets[i] : NULL;

      pipe_so_target_reference(&ctx->so_targets[i], t);
      if (t && offsets[i] != (unsigned)-1) {
         psp2sgx_bo_unreference(&((struct psp2sgx_so_target *)t)->pending);
         ((struct psp2sgx_so_target *)t)->filled = offsets[i];
      }
   }
   ctx->num_so_targets = num_targets;
   psp2sgx_update_draw_slow_flags(ctx);
}

void
psp2sgx_so_context_init(struct pipe_context *pctx)
{
   pctx->create_stream_output_target = create_so_target;
   pctx->stream_output_target_destroy = so_target_destroy;
   pctx->set_stream_output_targets = set_so_targets;
}
