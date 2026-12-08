/*
 * Copyright © 2026 Willi Ye
 * SPDX-License-Identifier: MIT
 *
 * Fences are sync_file descriptors: the kernel returns one per submitted
 * job, which is what EGL_ANDROID_native_fence_sync hands to the compositor.
 */
#ifndef PSP2SGX_FENCE_H
#define PSP2SGX_FENCE_H

#include "pipe/p_state.h"

struct pipe_fence_handle {
   struct pipe_reference reference;
   int fd;              /* -1: already signalled */
};

struct pipe_fence_handle *psp2sgx_fence_create(int fd);
void psp2sgx_fence_screen_init(struct pipe_screen *pscreen);
void psp2sgx_fence_context_init(struct pipe_context *pctx);

#endif
