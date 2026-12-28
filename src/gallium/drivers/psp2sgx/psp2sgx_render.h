/*
 * Copyright © 2026 Willi Ye
 * SPDX-License-Identifier: MIT
 *
 * The hardware encoding of a render: the PDS programs, MTE state and VDM
 * control stream blocks of each draw (psp2sgx_job_draw), and the register
 * operations of the tiling (TA) and render (3D) passes that the kernel's
 * microkernel runs for a job (psp2sgx_render_emit).
 *
 * Provenance of the values, marked in psp2sgx_render.c:
 *   (a) seen on a Vita: a DevKit run, or Sony's driver traced or captured;
 *   (b) the SGX DDK's headers and generators for this core (SGX543 rev 216);
 *   (c) inferred, to be confirmed on a DevKit.
 */
#ifndef PSP2SGX_RENDER_H
#define PSP2SGX_RENDER_H

#include <stdbool.h>
#include <stdint.h>

#include "util/u_dynarray.h"

struct psp2sgx_context;
struct psp2sgx_job;
struct psp2sgx_screen;

/* The USSE programs every render uses, uploaded once per screen */
bool psp2sgx_render_screen_init(struct psp2sgx_screen *screen);
void psp2sgx_render_screen_fini(struct psp2sgx_screen *screen);

/* Frees the context's scene memory (parameter buffer, region arrays) */
void psp2sgx_render_context_fini(struct psp2sgx_context *ctx);

/* The register operations of the job's two passes, appended to ops
 * (struct drm_psp2sgx_reg_op) */
bool psp2sgx_render_emit(struct psp2sgx_job *job, struct util_dynarray *ops);

/* After the submit: syncobj (or fence_fd fallback) covers the scene memory the job used */
void psp2sgx_render_submitted(struct psp2sgx_job *job, int fence_fd, uint32_t syncobj);

#define OUTSELECTS_WPRESENT     (1u << 12)
#define OUTSELECTS_SIZE         (1u << 8)

/*
 * The data master words, as the DDK computes them (dmscalc.c) for this
 * core's 0x1000 attribute registers: the pixel DMS word of the MTE state
 * (without the address MSBs) and the vertex index list words 2, 4 and 5
 * (without the index size, PDS address, batch increment and data size).
 */
uint32_t psp2sgx_pixel_dms(unsigned pa, unsigned temps, unsigned sa);
void __attribute__((noinline))
psp2sgx_vertex_dms(unsigned pa, unsigned temps, unsigned sa,
                        unsigned out, bool one, uint32_t *w2, uint32_t *w4,
                        uint32_t *w5);

#endif
