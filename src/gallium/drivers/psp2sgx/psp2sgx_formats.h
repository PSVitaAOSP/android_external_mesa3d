/*
 * Copyright © 2026 Willi Ye
 * SPDX-License-Identifier: MIT
 *
 * Pipe formats and their SGX encodings: the texture format of the sampler
 * state words (GXM's base format and swizzle, as Vita3K decodes them) and
 * the pixel back end's format for render targets.
 */
#ifndef PSP2SGX_FORMATS_H
#define PSP2SGX_FORMATS_H

#include <stdbool.h>
#include <stdint.h>

#include "util/format/u_formats.h"
#include "sgx_compiler.h"

struct psp2sgx_texture_format {
   /* SceGxmTextureBaseFormat >> 24: bits 4:0 go in word 1 bits 28:24, bit 7
    * (the extended formats) in word 0 bit 31 */
   uint8_t base;
   uint8_t swizzle;     /* SceGxmTextureSwizzle >> 12 (word 3 bits 30:28) */
   uint8_t cpp;
   /* word 0 bits 28:27: 1 decodes r, g and b of U8888 (of U8 and U8U8, r) from sRGB, 3 r
    * and g of U8U8 (the SGX hardware notes) */
   uint8_t gamma;
   uint8_t kind;        /* SGX_TEX_*: how a read takes it; INT and RAW clear NORM */
   /* the channels the format has, 1-3, when the lanes past them are
    * undefined (the program puts 0 and alpha 1 there); 0 for all four */
   uint8_t channels;
   /* Vulkan's alone: GL's state tracker would take it over the renderable format it
    * converts that layout to (psp2sgx_is_format_supported) */
   uint8_t vulkan;
};

struct psp2sgx_rt_format {
   uint8_t cpp;
   bool swap_rb;        /* stored B, G, R, A */
   bool no_alpha;       /* X8: alpha reads 1, is not written */
   /* the texture format that reads the target's texels back in the order
    * the pixel back end takes them from o0 (the alpha form of an X8
    * target, so its fourth byte comes back as stored) */
   enum pipe_format load;
   bool srgb;           /* the program encodes r, g and b */
   /* how the program stores it (SGX_RT_*): every target past the first,
    * and target 0 when `pbe` is off */
   uint8_t store;
   /* target 0 goes through the PBE: from the U8888 o0, or (`word`) from
    * the word `store` packs */
   bool pbe;
   bool word;
   /* the PBE's word 0 pack mode, PACKMODE 31:28 and EXTMODE1 bit 23 (0:
    * U8888) */
   uint32_t pbe_mode;
};

const struct psp2sgx_texture_format *
psp2sgx_texture_format(enum pipe_format format);
const struct psp2sgx_rt_format *psp2sgx_rt_format(enum pipe_format format);

/* NORM (word 3 bit 31): off for integer channels, which then read as
 * integers */
static inline bool
psp2sgx_texture_format_norm(const struct psp2sgx_texture_format *f)
{
   return f->kind != SGX_TEX_INT && f->kind != SGX_TEX_RAW && f->kind != SGX_TEX_RAW_PLANES &&
          f->kind != SGX_TEX_RAW_1010102;
}

#endif
