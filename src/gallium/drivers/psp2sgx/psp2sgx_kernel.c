/*
 * Copyright © 2026 Willi Ye
 * SPDX-License-Identifier: MIT
 *
 * The kernel interface.  Everything the driver asks of the psp2sgx DRM
 * driver goes through these functions, so a host test can link a model of
 * the kernel in place of this file.
 */
#include <fcntl.h>
#include <string.h>
#include <sys/mman.h>

#include <xf86drm.h>

#include "util/detect_os.h"
#if DETECT_OS_ANDROID
#define ATRACE_TAG ATRACE_TAG_GRAPHICS
#include <cutils/trace.h>
#endif

#include "psp2sgx_bo.h"
#include "psp2sgx_screen.h"

void
psp2sgx_trace_begin(const char *name)
{
#if DETECT_OS_ANDROID
   atrace_begin(ATRACE_TAG, name);
#endif
}

void
psp2sgx_trace_end(void)
{
#if DETECT_OS_ANDROID
   atrace_end(ATRACE_TAG);
#endif
}

int
psp2sgx_ioctl(struct psp2sgx_screen *screen, unsigned long request, void *arg)
{
   const char *slice = request == DRM_IOCTL_PSP2SGX_SUBMIT ? "psp2sgx submit" :
                       request == DRM_IOCTL_PSP2SGX_BO_WAIT ? "psp2sgx BO wait" : NULL;
   int ret;

   if (slice)
      psp2sgx_trace_begin(slice);
   ret = drmIoctl(screen->fd, request, arg);
   if (slice)
      psp2sgx_trace_end();
   return ret;
}

void *
psp2sgx_mmap(struct psp2sgx_screen *screen, uint64_t offset, uint32_t size)
{
   void *map = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED,
                    screen->fd, (off_t)offset);

   return map == MAP_FAILED ? NULL : map;
}

void
psp2sgx_munmap(struct psp2sgx_screen *screen, void *map, uint32_t size)
{
   munmap(map, size);
}

int
psp2sgx_prime_fd_to_handle(struct psp2sgx_screen *screen, int fd,
                           uint32_t *handle)
{
   return drmPrimeFDToHandle(screen->fd, fd, handle);
}

int
psp2sgx_prime_handle_to_fd(struct psp2sgx_screen *screen, uint32_t handle,
                           int *fd)
{
   return drmPrimeHandleToFD(screen->fd, handle, DRM_CLOEXEC | DRM_RDWR, fd);
}

void
psp2sgx_gem_close(struct psp2sgx_screen *screen, uint32_t handle)
{
   struct drm_gem_close close;

   memset(&close, 0, sizeof(close));
   close.handle = handle;
   drmIoctl(screen->fd, DRM_IOCTL_GEM_CLOSE, &close);
}
