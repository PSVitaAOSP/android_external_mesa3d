/*
 * Copyright © 2026 Willi Ye
 * SPDX-License-Identifier: MIT
 */
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <time.h>
#include <unistd.h>
#include <xf86drm.h>

#include "util/libsync.h"
#include "util/os_time.h"
#include "util/u_inlines.h"
#include "util/u_memory.h"

#include "psp2sgx_bo.h"
#include "psp2sgx_context.h"
#include "psp2sgx_fence.h"
#include "psp2sgx_screen.h"

struct pipe_fence_handle *
psp2sgx_fence_create(int fd)
{
   struct pipe_fence_handle *f = CALLOC_STRUCT(pipe_fence_handle);

   if (!f) {
      if (fd >= 0)
         close(fd);
      return NULL;
   }
   pipe_reference_init(&f->reference, 1);
   f->fd = fd;
   return f;
}

static void
fence_reference(struct pipe_screen *pscreen, struct pipe_fence_handle **ptr,
                struct pipe_fence_handle *f)
{
   struct pipe_fence_handle *old = *ptr;

   if (pipe_reference(old ? &old->reference : NULL, f ? &f->reference : NULL)) {
      if (old->fd >= 0)
         close(old->fd);
      FREE(old);
   }
   *ptr = f;
}

static bool
fence_finish(struct pipe_screen *pscreen, struct pipe_context *ctx,
             struct pipe_fence_handle *f, uint64_t timeout)
{
   struct pollfd p;
   struct timespec now, end;
   int ms, ret;

   if (f->fd < 0)
      return true;
   p.fd = f->fd;
   p.events = POLLIN;
   p.revents = 0;
   if (timeout == OS_TIMEOUT_INFINITE) {
      ms = -1;
   } else {
      uint64_t clamped_ns = MIN2(timeout, (uint64_t)INT32_MAX * 1000000ULL);
      clock_gettime(CLOCK_MONOTONIC, &now);
      uint64_t end_ns = (uint64_t)now.tv_nsec + (clamped_ns % 1000000000ULL);
      end.tv_sec = now.tv_sec + (time_t)(clamped_ns / 1000000000ULL) + (time_t)(end_ns / 1000000000ULL);
      end.tv_nsec = (long)(end_ns % 1000000000ULL);
      ms = (int)(clamped_ns / 1000000ULL);
   }
   psp2sgx_trace_begin("psp2sgx fence wait");
   for (;;) {
      ret = poll(&p, 1, ms);
      if (ret >= 0 || errno != EINTR)
         break;
      if (timeout != OS_TIMEOUT_INFINITE) {
         clock_gettime(CLOCK_MONOTONIC, &now);
         int64_t rem_ms = (int64_t)(end.tv_sec - now.tv_sec) * 1000 +
                          (int64_t)(end.tv_nsec - now.tv_nsec) / 1000000;
         if (rem_ms <= 0) {
            ret = 0;
            break;
         }
         ms = (int)MIN2(rem_ms, (int64_t)INT32_MAX);
      }
   }
   psp2sgx_trace_end();
   return ret > 0 && !(p.revents & (POLLERR | POLLNVAL));
}

static int
fence_get_fd(struct pipe_screen *pscreen, struct pipe_fence_handle *f)
{
   if (!f)
      return -1;
   if (f->fd < 0) {
      struct psp2sgx_screen *screen = psp2sgx_screen(pscreen);

      if (screen->signalled_fd >= 0)
         return fcntl(screen->signalled_fd, F_DUPFD_CLOEXEC, 3);
      return -1;
   }
   return fcntl(f->fd, F_DUPFD_CLOEXEC, 3);
}

void
psp2sgx_fence_screen_init(struct pipe_screen *pscreen)
{
   struct psp2sgx_screen *screen = psp2sgx_screen(pscreen);
   uint32_t syncobj = 0;

   screen->signalled_fd = -1;
   if (drmSyncobjCreate(screen->fd, DRM_SYNCOBJ_CREATE_SIGNALED, &syncobj) == 0) {
      drmSyncobjExportSyncFile(screen->fd, syncobj, &screen->signalled_fd);
      drmSyncobjDestroy(screen->fd, syncobj);
   }
   pscreen->fence_reference = fence_reference;
   pscreen->fence_finish = fence_finish;
   pscreen->fence_get_fd = fence_get_fd;
}

static void
create_fence_fd(struct pipe_context *pctx, struct pipe_fence_handle **fence,
                int fd, enum pipe_fd_type type)
{
   /* sync_file fds only: no syncobjs, no timeline semaphores */
   if (type != PIPE_FD_TYPE_NATIVE_SYNC) {
      *fence = NULL;
      return;
   }
   int dupfd = fcntl(fd, F_DUPFD_CLOEXEC, 3);
   if (dupfd < 0) {
      *fence = NULL;
      return;
   }
   *fence = psp2sgx_fence_create(dupfd);
}

/* The next job waits for the fence before it starts */
static void
fence_server_sync(struct pipe_context *pctx, struct pipe_fence_handle *f,
                  uint64_t timeline_value)
{
   struct psp2sgx_context *ctx = psp2sgx_context(pctx);
   int fd;

   if (f->fd < 0)
      return;
   fd = fcntl(f->fd, F_DUPFD_CLOEXEC, 3);
   if (fd < 0)
      return;
   if (ctx->in_fence_fd >= 0) {
      int merged = sync_merge("psp2sgx", ctx->in_fence_fd, fd);

      if (merged >= 0) {
         close(ctx->in_fence_fd);
         close(fd);
         ctx->in_fence_fd = merged;
         return;
      }
      /* Fallback if sync_merge fails */
      struct pollfd p = { .fd = ctx->in_fence_fd, .events = POLLIN };
      int pr;

      do {
         p.revents = 0;
         pr = poll(&p, 1, -1);
      } while ((pr < 0 && errno == EINTR) ||
               (pr > 0 && !(p.revents & (POLLIN | POLLERR | POLLNVAL))));
      close(ctx->in_fence_fd);
   }
   ctx->in_fence_fd = fd;
}

void
psp2sgx_fence_context_init(struct pipe_context *pctx)
{
   pctx->create_fence_fd = create_fence_fd;
   pctx->fence_server_sync = fence_server_sync;
}
