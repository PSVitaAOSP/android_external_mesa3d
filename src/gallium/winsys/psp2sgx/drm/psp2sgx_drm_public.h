/*
 * Copyright © 2026 Willi Ye
 * SPDX-License-Identifier: MIT
 */
#ifndef PSP2SGX_DRM_PUBLIC_H
#define PSP2SGX_DRM_PUBLIC_H

struct pipe_screen;
struct pipe_screen_config;
struct renderonly;

/* The screen of a psp2sgx DRM device; takes a duplicate of fd */
struct pipe_screen *psp2sgx_drm_screen_create(int fd);
struct pipe_screen *psp2sgx_drm_screen_create_renderonly(int fd,
                                                         struct renderonly *ro,
                                                         const struct pipe_screen_config *config);

#endif
