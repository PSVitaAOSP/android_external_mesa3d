/*
 * Copyright © 2026 Willi Ye
 * SPDX-License-Identifier: MIT
 *
 * The 2D unit (PTLA): copies between surfaces as TRANSFER jobs, which the
 * kernel's microkernel runs in order with the render jobs.  Layout
 * conversions go through it (twiddled cube faces), never through the CPU.
 * The command words are the SGX hardware notes's, as Sony's 2D kicks
 * write them.
 */
#ifndef PSP2SGX_PTLA_H
#define PSP2SGX_PTLA_H

#include <stdbool.h>
#include <stdint.h>

#include "util/format/u_formats.h"

struct psp2sgx_bo;
struct psp2sgx_context;

/* surface word bits 23:22 */
#define PSP2SGX_PTLA_STRIDED  0u
#define PSP2SGX_PTLA_TWIDDLED 2u

struct psp2sgx_ptla_surface {
   struct psp2sgx_bo *bo;
   uint32_t offset;     /* bytes into the BO, a multiple of 4 */
   uint32_t stride;     /* bytes a row; a twiddled square's side × cpp */
   uint8_t layout;      /* PSP2SGX_PTLA_* */
};

/* Whether the 2D unit copies cpp-byte texels exactly */
bool psp2sgx_ptla_copies(unsigned cpp);

/*
 * w x h texels of cpp bytes from (sx, sy) of src to (dx, dy) of dst, as
 * one TRANSFER job behind the context's pending render if that uses
 * either BO.  False when the kernel refused it.
 *
 * A twiddled surface is copied whole, between it and a strided one: its
 * power-of-two square from (0, 0).  The unit converts no other rectangle
 * (the DDK's 2D transfers refuse them); given a part of one it raised its
 * completion and stayed busy for good (DevKit tbk64).
 */
bool psp2sgx_ptla_copy(struct psp2sgx_context *ctx, unsigned cpp,
                       const struct psp2sgx_ptla_surface *dst, unsigned dx,
                       unsigned dy, const struct psp2sgx_ptla_surface *src,
                       unsigned sx, unsigned sy, unsigned w, unsigned h);

struct psp2sgx_ptla_blit {
   uint32_t dst_offset, dst_stride;
   uint8_t dst_layout;
   unsigned dx, dy;
   uint32_t src_offset, src_stride;
   uint8_t src_layout;
   unsigned sx, sy;
   unsigned w, h;
   unsigned cpp;
};

/* Submit multiple PTLA copies between dst_bo and src_bo in batched TRANSFER jobs */
bool psp2sgx_ptla_copy_batch(struct psp2sgx_context *ctx,
                             struct psp2sgx_bo *dst_bo,
                             struct psp2sgx_bo *src_bo,
                             const struct psp2sgx_ptla_blit *blits,
                             unsigned count);

/* The unit's format with format's channels, which a downscale averages
 * one by one; -1 when it has none */
int psp2sgx_ptla_format(enum pipe_format format);

/*
 * The 2w x 2h texels at the start of src filtered two by two to the start
 * of dst, w x h: a mip level from the one above it.  Per channel at 8 bits
 * the unit averages each row's pair, then the two results, each rounded
 * down.  Both strided, in the unit's format (psp2sgx_ptla_format).  The
 * unit scales by one half in both directions or not at all.
 */
bool psp2sgx_ptla_halve(struct psp2sgx_context *ctx, unsigned format,
                        const struct psp2sgx_ptla_surface *dst,
                        const struct psp2sgx_ptla_surface *src, unsigned w, unsigned h);

#endif
