/*
 * Copyright © 2026 Willi Ye
 * SPDX-License-Identifier: MIT
 */
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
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
   int ms, ret;

   if (f->fd < 0)
      return true;
   if (timeout == OS_TIMEOUT_INFINITE)
      ms = -1;
   else
      ms = (int)MIN2(timeout / 1000000, (uint64_t)INT32_MAX);
   p.fd = f->fd;
   p.events = POLLIN;
   p.revents = 0;
   psp2sgx_trace_begin("psp2sgx fence wait");
   do {
      ret = poll(&p, 1, ms);
   } while (ret < 0 && (errno == EINTR || errno == EAGAIN));
   psp2sgx_trace_end();
   return ret > 0 && !(p.revents & (POLLERR | POLLNVAL));
}

static int
fence_get_fd(struct pipe_screen *pscreen, struct pipe_fence_handle *f)
{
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
   *fence = psp2sgx_fence_create(fcntl(fd, F_DUPFD_CLOEXEC, 3));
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

      poll(&p, 1, -1);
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
