/*
 * Copyright © 2026 Willi Ye
 * SPDX-License-Identifier: MIT
 *
 * ETC2 and EAC, and BC1-BC5 (S3TC and RGTC): the texture unit decodes no ETC2
 * or EAC, and BC only from SWIZZLED and CUBE layouts, so a texture of one is
 * stored decoded (RGBA8, R8, RG8, R16 or RG16, in the layout of that format)
 * and each written level is decoded on the GPU from its blocks
 * (psp2sgx_etc2.c builds the program, psp2sgx_draw.c runs it).
 */
#ifndef PSP2SGX_ETC2_H
#define PSP2SGX_ETC2_H

#include <stdbool.h>

#include "util/format/u_formats.h"

struct nir_shader;
struct nir_shader_compiler_options;

/* The decode programs: the sRGB forms share their linear form's */
enum psp2sgx_etc2_kind {
   PSP2SGX_ETC2_RGB8,
   PSP2SGX_ETC2_RGB8A1,
   PSP2SGX_ETC2_RGBA8,
   PSP2SGX_EAC_R11,
   PSP2SGX_EAC_RG11,
   PSP2SGX_EAC_R11_SNORM,
   PSP2SGX_EAC_RG11_SNORM,
   PSP2SGX_BC1_RGB,
   PSP2SGX_BC1_RGBA,
   PSP2SGX_BC2,
   PSP2SGX_BC3,
   PSP2SGX_BC4,
   PSP2SGX_BC4_SNORM,
   PSP2SGX_BC5,
   PSP2SGX_BC5_SNORM,
   PSP2SGX_ETC2_KINDS,
};

/* An ETC2, EAC or BC format's program, -1 for the other formats */
int psp2sgx_etc2_kind(enum pipe_format format);

/* The format a texture of an ETC2, EAC or BC format is stored and sampled as
 * (PIPE_FORMAT_NONE for the other formats): the same as st's CPU decode
 * produces */
enum pipe_format psp2sgx_etc2_decoded(enum pipe_format format);

/* The integer target the program stores a decoded texel to: its bytes as
 * they lie in the decoded format */
enum pipe_format psp2sgx_etc2_store_format(enum pipe_format format);

/*
 * The fragment program that decodes one level: the pixel at (x, y) reads
 * its block's words from sampler unit 0, an R32_UINT image of the blocks in
 * GL's byte order (block (bx, by) at texels bx * words .. + words - 1 of
 * row by), and writes the texel's bytes in colour 0's x.
 */
struct nir_shader *psp2sgx_etc2_nir(enum psp2sgx_etc2_kind kind,
                                    const struct nir_shader_compiler_options *options);

/*
 * The program that puts one level's BC blocks of `words` words (2 or 4) in the order the 2D
 * unit twiddles into the SWIZZLED layout (psp2sgx_draw.c psp2sgx_blocks_upload), from the
 * shadow on unit 0 as psp2sgx_etc2_nir reads it, to an R32_UINT target. Two words: pixel
 * (x, y) is word y & 1 of block (y >> 1, x). Four: word (y & 1) | (x & 1) << 1 of block
 * (x >> 1, y >> 1). Morton over the pixels with y in the low bit is then the blocks' Morton
 * order (y in the low bit), each block's words in order. color4: a BC2 or BC3 colour block
 * with c0 <= c1, which the texture unit reads as BC1's three colours, becomes its four-colour
 * equal (GL's rule for them): the endpoints swapped and each index's low bit flipped, or with
 * c0 == c1 every index 0.
 */
struct nir_shader *psp2sgx_bc_order_nir(unsigned words, bool color4,
                                        const struct nir_shader_compiler_options *options);

/*
 * A PVRTC1 level one block high or wide in the texture unit's order, from its
 * shadow's words (an application's level: at least 2x2 blocks in PVRTC1's
 * order, y in the low bit): pixel x of a row is word x & 1 of the level's
 * block x >> 1. One block high, the level's blocks are every second of the
 * shadow's row; tall, one block wide, they are the first two of each 8-word
 * row (the second two pad them on the right).
 */
struct nir_shader *psp2sgx_pvrtc_order_nir(bool tall,
                                           const struct nir_shader_compiler_options *options);

#endif
