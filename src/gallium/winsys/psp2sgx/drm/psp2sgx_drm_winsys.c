/*
 * Copyright © 2026 Willi Ye
 * SPDX-License-Identifier: MIT
 *
 * The psp2sgx driver talks to its DRM device directly (psp2sgx_kernel.c);
 * the winsys only hands it its own descriptor.
 */
#include <fcntl.h>

#include "psp2sgx_drm_public.h"
#include "psp2sgx/psp2sgx_screen.h"

struct pipe_screen *
psp2sgx_drm_screen_create(int fd)
{
   int dup = fcntl(fd, F_DUPFD_CLOEXEC, 3);

   if (dup < 0)
      return NULL;
   return psp2sgx_screen_create(dup);
}

struct pipe_screen *
psp2sgx_drm_screen_create_renderonly(int fd, struct renderonly *ro,
                                     const struct pipe_screen_config *config)
{
   int dup = fcntl(fd, F_DUPFD_CLOEXEC, 3);

   (void)config;
   if (dup < 0)
      return NULL;
   return psp2sgx_screen_create_renderonly(dup, ro);
}
