/*
 * Copyright © 2026 Willi Ye
 * SPDX-License-Identifier: MIT
 */
#ifndef PSP2SGX_STATE_H
#define PSP2SGX_STATE_H

#include <stdbool.h>
#include <stdint.h>

struct pipe_sampler_view;
struct pipe_surface;
struct psp2sgx_sampler_state;

/* The four texture state words of a view sampled with a sampler; false when
 * the combination cannot be expressed */
bool psp2sgx_texture_words(struct pipe_sampler_view *view,
                           const struct psp2sgx_sampler_state *sampler,
                           uint32_t words[4]);

/* The texture state words that read a colour buffer back: its first w x h
 * texels, point-sampled and clamped, in the order the pixel back end takes
 * them from o0; false when they cannot be expressed */
bool psp2sgx_rt_texture_words(const struct pipe_surface *surf, unsigned w,
                              unsigned h, uint32_t words[4]);

/* A 3D view's slice of `level` (the resource's) as a one-level 2D texture:
 * its words, the address that of the level's first slice */
bool psp2sgx_slice_words(struct pipe_sampler_view *view, unsigned level, uint32_t words[4]);

/* Word 0 of a 3D slice read: the sampler's s and t addressing, point or
 * linear filtered both ways, one level, no bias */
uint32_t psp2sgx_slice_word0(const struct psp2sgx_sampler_state *sampler, bool linear);

#endif
