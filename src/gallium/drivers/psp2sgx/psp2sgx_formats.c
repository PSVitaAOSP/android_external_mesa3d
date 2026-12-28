/*
 * Copyright © 2026 Willi Ye
 * SPDX-License-Identifier: MIT
 *
 * Format tables.  The texture encodings are GXM's (Vita3K gxm/types.h:
 * SceGxmTextureBaseFormat, SceGxmTextureSwizzle*), whose meaning Vita3K and
 * azahar agree on; which of them each pipe format needs was chosen here.
 *
 * Pipe formats name the components in memory order from the low byte for
 * the *8888 formats (R8G8B8A8_UNORM stores R first), GXM's swizzles name
 * them from the high bits (ABGR = R in the low byte).
 */
#include <stddef.h>

#include "c11/threads.h"
#include "psp2sgx_etc2.h"
#include "psp2sgx_formats.h"

enum {
   GXM_U8 = 0x00,
   GXM_S8 = 0x01,
   GXM_U4U4U4U4 = 0x02,
   GXM_U1U5U5U5 = 0x04,
   GXM_U5U6U5 = 0x05,
   GXM_U8U8 = 0x07,
   GXM_S8S8 = 0x08,
   GXM_U16 = 0x09,
   GXM_S16 = 0x0a,
   GXM_F16 = 0x0b,
   GXM_U8U8U8U8 = 0x0c,
   GXM_S8S8S8S8 = 0x0d,
   GXM_U2U10U10U10 = 0x0e,
   GXM_U16U16 = 0x0f,
   GXM_S16S16 = 0x10,
   GXM_F16F16 = 0x11,
   GXM_F32 = 0x12,
   GXM_X8U24 = 0x15,
   GXM_U32 = 0x17,
   GXM_S32 = 0x18,
   GXM_SE5M9M9M9 = 0x19,
   GXM_F11F11F10 = 0x1a,
   GXM_F16X4 = 0x1b,
   GXM_U16X4 = 0x1c,
   GXM_S16X4 = 0x1d,
   GXM_F32F32 = 0x1e,
   GXM_U32U32 = 0x1f,
   /* the extension bit << 7 | word 1 bits 28:24 (the SGX hardware notes) */
   GXM_PVRT2BPP = 0x80,
   GXM_PVRT4BPP = 0x81,
   GXM_ETC1 = 0x84,
   GXM_UBC1 = 0x85,
   GXM_UBC2 = 0x86,
   GXM_UBC3 = 0x87,
   GXM_UBC4 = 0x88,
   GXM_SBC4 = 0x89,
   GXM_UBC5 = 0x8a,
   GXM_SBC5 = 0x8b,
};

/*
 * SceGxmTextureSwizzle4/3/2/1 values >> 12.  A name lists the result's
 * A, B, G, R in that order and, for the formats with that many components,
 * the memory components from the most significant: ABGR is R in the low
 * bits, R000 puts a one-component texel in alpha.
 */
enum {
   SW4_ABGR = 0, SW4_ARGB = 1, SW4_RGBA = 2, SW4_BGRA = 3, SW4_1BGR = 4, SW4_1RGB = 5,
   SW3_BGR = 0,         /* R in the low bits */
   SW3_RGB = 1,         /* R in the high bits */
   SW2_GR = 0,          /* the low field in R */
   SW2_GRRR = 2,        /* luminance-alpha: L low, A high */
   SW1_1RRR = 5,        /* luminance */
   SW1_R000 = 6,        /* alpha */
};

static const struct {
   enum pipe_format pf;
   struct psp2sgx_texture_format f;
} textures[] = {
   { PIPE_FORMAT_R8G8B8A8_UNORM, { GXM_U8U8U8U8, SW4_ABGR, 4 } },
   { PIPE_FORMAT_R8G8B8X8_UNORM, { GXM_U8U8U8U8, SW4_1BGR, 4 } },
   { PIPE_FORMAT_B8G8R8A8_UNORM, { GXM_U8U8U8U8, SW4_ARGB, 4 } },
   { PIPE_FORMAT_B8G8R8X8_UNORM, { GXM_U8U8U8U8, SW4_1RGB, 4 } },
   { PIPE_FORMAT_R8G8B8A8_SRGB, { GXM_U8U8U8U8, SW4_ABGR, 4, 1 } },
   { PIPE_FORMAT_R8G8B8X8_SRGB, { GXM_U8U8U8U8, SW4_1BGR, 4, 1 } },
   { PIPE_FORMAT_B8G8R8A8_SRGB, { GXM_U8U8U8U8, SW4_ARGB, 4, 1 } },
   { PIPE_FORMAT_B8G8R8X8_SRGB, { GXM_U8U8U8U8, SW4_1RGB, 4, 1 } },
   /* B in the low bits */
   { PIPE_FORMAT_B5G6R5_UNORM, { GXM_U5U6U5, SW3_RGB, 2 } },
   { PIPE_FORMAT_B4G4R4A4_UNORM, { GXM_U4U4U4U4, SW4_ARGB, 2 } },
   /* Vulkan's B4G4R4A4_UNORM_PACK16 (GL ES uploads pick A4B4G4R4 or B4G4R4A4) */
   { PIPE_FORMAT_A4R4G4B4_UNORM, { GXM_U4U4U4U4, SW4_BGRA, 2 } },
   /* the packed layouts in the other orders: swizzle bit 0 swaps red and blue (of three
    * channels, mirrors the fields), bit 1 mirrors four fields over the texel */
   { PIPE_FORMAT_R5G6B5_UNORM, { GXM_U5U6U5, SW3_BGR, 2 } },
   { PIPE_FORMAT_A4B4G4R4_UNORM, { GXM_U4U4U4U4, SW4_RGBA, 2, 0, SGX_TEX_NARROW, 0, 1 } },
   { PIPE_FORMAT_A1B5G5R5_UNORM, { GXM_U1U5U5U5, SW4_RGBA, 2, 0, SGX_TEX_NARROW, 0, 1 } },
   { PIPE_FORMAT_A1R5G5B5_UNORM, { GXM_U1U5U5U5, SW4_BGRA, 2 } },
   { PIPE_FORMAT_B10G10R10A2_UNORM, { GXM_U2U10U10U10, SW4_ARGB, 4 } },
   { PIPE_FORMAT_B8G8R8A8_SNORM, { GXM_S8S8S8S8, SW4_ARGB, 4 } },
   { PIPE_FORMAT_B8G8R8A8_UINT, { GXM_U8U8U8U8, SW4_ARGB, 4, 0, SGX_TEX_INT, 0 } },
   { PIPE_FORMAT_B8G8R8A8_SINT, { GXM_S8S8S8S8, SW4_ARGB, 4, 0, SGX_TEX_INT, 0 } },
   { PIPE_FORMAT_R8_SRGB, { GXM_U8, SW1_1RRR, 1, 1, SGX_TEX_NARROW, 1 } },
   { PIPE_FORMAT_R8G8_SRGB, { GXM_U8U8, SW2_GR, 2, 3, SGX_TEX_NARROW, 2 } },
   { PIPE_FORMAT_A8_UNORM, { GXM_U8, SW1_R000, 1 } },
   { PIPE_FORMAT_L8_UNORM, { GXM_U8, SW1_1RRR, 1 } },
   { PIPE_FORMAT_L8A8_UNORM, { GXM_U8U8, SW2_GRRR, 2 } },
   /* 5551 has no GXM layout with alpha in bit 0; st/mesa picks another */
   /* depth, as the ISP stores it (docs/sgx/isp.md): the depth in red, the
    * view's swizzle and a shadow comparison in the program
    * (sgx_nir_lower_tex_state); X8U24 reads the low 24 bits / 2^24.  An
    * F16 read returns one byte of a 16-bit channel (docs/sgx/tsp.md) */
   { PIPE_FORMAT_Z16_UNORM, { GXM_U16, SW1_1RRR, 2, 0, SGX_TEX_WIDE } },
   { PIPE_FORMAT_Z24X8_UNORM, { GXM_X8U24, SW2_GR, 4, 0, SGX_TEX_WIDE } },
   { PIPE_FORMAT_Z24_UNORM_S8_UINT, { GXM_X8U24, SW2_GR, 4, 0, SGX_TEX_WIDE } },
   { PIPE_FORMAT_Z32_FLOAT, { GXM_F32, SW1_1RRR, 4, 0, SGX_TEX_WIDE } },
   /* its depth plane; the stencil is a plane of its own (stencil_offset) */
   { PIPE_FORMAT_Z32_FLOAT_S8X24_UINT, { GXM_F32, SW1_1RRR, 4, 0, SGX_TEX_WIDE } },
   /* stencil texturing: I24ZI8S's stencil is the word's top byte (docs/sgx/isp.md), the
    * bytes' RGBA order puts it in R; the separate plane's bytes (psp2sgx_texture_words) */
   { PIPE_FORMAT_X24S8_UINT, { GXM_U8U8U8U8, SW4_RGBA, 4, 0, SGX_TEX_INT, 1 } },
   { PIPE_FORMAT_X32_S8X24_UINT, { GXM_U8, SW1_1RRR, 1, 0, SGX_TEX_INT, 1 } },
   /* ES 3.0's (docs/sgx/textures.md's decodes).  The lanes a format lacks
    * are undefined: `channels` has the program fill them */
   { PIPE_FORMAT_R8_UNORM, { GXM_U8, SW1_1RRR, 1, 0, SGX_TEX_NARROW, 1 } },
   { PIPE_FORMAT_R8G8_UNORM, { GXM_U8U8, SW2_GR, 2, 0, SGX_TEX_NARROW, 2 } },
   { PIPE_FORMAT_R8_SNORM, { GXM_S8, SW1_1RRR, 1, 0, SGX_TEX_NARROW, 1 } },
   { PIPE_FORMAT_R8G8_SNORM, { GXM_S8S8, SW2_GR, 2, 0, SGX_TEX_NARROW, 2 } },
   { PIPE_FORMAT_R8G8B8A8_SNORM, { GXM_S8S8S8S8, SW4_ABGR, 4, 0, SGX_TEX_NARROW, 0 } },
   { PIPE_FORMAT_R8G8B8X8_SNORM, { GXM_S8S8S8S8, SW4_ABGR, 4, 0, SGX_TEX_NARROW, 3 } },
   { PIPE_FORMAT_R10G10B10A2_UNORM, { GXM_U2U10U10U10, SW4_ABGR, 4, 0, SGX_TEX_NARROW, 0 } },
   { PIPE_FORMAT_B5G5R5A1_UNORM, { GXM_U1U5U5U5, SW4_ARGB, 2, 0, SGX_TEX_NARROW, 0 } },
   /* 16-bit normalized: the F32 read is exact for them (an F16 read is
    * not); st's EAC R11 and RG11 decode to these */
   { PIPE_FORMAT_R16_UNORM, { GXM_U16, SW1_1RRR, 2, 0, SGX_TEX_WIDE, 1 } },
   { PIPE_FORMAT_R16_SNORM, { GXM_S16, SW1_1RRR, 2, 0, SGX_TEX_WIDE, 1 } },
   { PIPE_FORMAT_R16G16_UNORM, { GXM_U16U16, SW2_GR, 4, 0, SGX_TEX_WIDE, 2 } },
   { PIPE_FORMAT_R16G16_SNORM, { GXM_S16S16, SW2_GR, 4, 0, SGX_TEX_WIDE, 2 } },
   { PIPE_FORMAT_R16G16B16A16_UNORM, { GXM_U16X4, SW4_ABGR, 8, 0, SGX_TEX_WIDE, 0 } },
   { PIPE_FORMAT_R16G16B16A16_SNORM, { GXM_S16X4, SW4_ABGR, 8, 0, SGX_TEX_WIDE, 0 } },
   { PIPE_FORMAT_R16_FLOAT, { GXM_F16, SW1_1RRR, 2, 0, SGX_TEX_NARROW, 1 } },
   { PIPE_FORMAT_R16G16_FLOAT, { GXM_F16F16, SW2_GR, 4, 0, SGX_TEX_NARROW, 2 } },
   { PIPE_FORMAT_R16G16B16A16_FLOAT, { GXM_F16X4, SW4_ABGR, 8, 0, SGX_TEX_NARROW, 0 } },
   { PIPE_FORMAT_R16G16B16X16_FLOAT, { GXM_F16X4, SW4_ABGR, 8, 0, SGX_TEX_NARROW, 3 } },
   { PIPE_FORMAT_R32_FLOAT, { GXM_F32, SW1_1RRR, 4, 0, SGX_TEX_WIDE, 1 } },
   { PIPE_FORMAT_R32G32_FLOAT, { GXM_F32F32, SW2_GR, 8, 0, SGX_TEX_WIDE, 2 } },
   { PIPE_FORMAT_R11G11B10_FLOAT, { GXM_F11F11F10, SW3_BGR, 4, 0, SGX_TEX_NARROW, 3 } },
   { PIPE_FORMAT_R9G9B9E5_FLOAT, { GXM_SE5M9M9M9, SW3_BGR, 4, 0, SGX_TEX_NARROW, 3 } },
   /* integers: NORM off returns fixed-point channels as integers, which an
    * F32 read gives as floats (the program converts them); 32-bit ones
    * only the raw texel has.  Constant-one alpha reads 255 there: the
    * program's 1 instead */
   { PIPE_FORMAT_R8_UINT, { GXM_U8, SW1_1RRR, 1, 0, SGX_TEX_INT, 1 } },
   { PIPE_FORMAT_R8_SINT, { GXM_S8, SW1_1RRR, 1, 0, SGX_TEX_INT, 1 } },
   { PIPE_FORMAT_R8G8_UINT, { GXM_U8U8, SW2_GR, 2, 0, SGX_TEX_INT, 2 } },
   { PIPE_FORMAT_R8G8_SINT, { GXM_S8S8, SW2_GR, 2, 0, SGX_TEX_INT, 2 } },
   { PIPE_FORMAT_R8G8B8A8_UINT, { GXM_U8U8U8U8, SW4_ABGR, 4, 0, SGX_TEX_INT, 0 } },
   { PIPE_FORMAT_R8G8B8A8_SINT, { GXM_S8S8S8S8, SW4_ABGR, 4, 0, SGX_TEX_INT, 0 } },
   { PIPE_FORMAT_R8G8B8X8_UINT, { GXM_U8U8U8U8, SW4_ABGR, 4, 0, SGX_TEX_INT, 3 } },
   { PIPE_FORMAT_R8G8B8X8_SINT, { GXM_S8S8S8S8, SW4_ABGR, 4, 0, SGX_TEX_INT, 3 } },
   { PIPE_FORMAT_R16_UINT, { GXM_U16, SW1_1RRR, 2, 0, SGX_TEX_INT, 1 } },
   { PIPE_FORMAT_R16_SINT, { GXM_S16, SW1_1RRR, 2, 0, SGX_TEX_INT, 1 } },
   { PIPE_FORMAT_R16G16_UINT, { GXM_U16U16, SW2_GR, 4, 0, SGX_TEX_INT, 2 } },
   { PIPE_FORMAT_R16G16_SINT, { GXM_S16S16, SW2_GR, 4, 0, SGX_TEX_INT, 2 } },
   { PIPE_FORMAT_R16G16B16A16_UINT, { GXM_U16X4, SW4_ABGR, 8, 0, SGX_TEX_INT, 0 } },
   { PIPE_FORMAT_R16G16B16A16_SINT, { GXM_S16X4, SW4_ABGR, 8, 0, SGX_TEX_INT, 0 } },
   { PIPE_FORMAT_R16G16B16X16_UINT, { GXM_U16X4, SW4_ABGR, 8, 0, SGX_TEX_INT, 3 } },
   { PIPE_FORMAT_R16G16B16X16_SINT, { GXM_S16X4, SW4_ABGR, 8, 0, SGX_TEX_INT, 3 } },
   { PIPE_FORMAT_R32_UINT, { GXM_U32, SW1_1RRR, 4, 0, SGX_TEX_RAW, 1 } },
   { PIPE_FORMAT_R32_SINT, { GXM_S32, SW1_1RRR, 4, 0, SGX_TEX_RAW, 1 } },
   { PIPE_FORMAT_R32G32_UINT, { GXM_U32U32, SW2_GR, 8, 0, SGX_TEX_RAW, 2 } },
   { PIPE_FORMAT_R32G32_SINT, { GXM_U32U32, SW2_GR, 8, 0, SGX_TEX_RAW, 2 } },
   /* RGB10_A2UI: the word raw, as U32 (NORM off on U2U10U10U10 is not
    * measured; U5U6U5's channels come back widened to 8 bits) */
   { PIPE_FORMAT_R10G10B10A2_UINT, { GXM_U32, SW1_1RRR, 4, 0, SGX_TEX_RAW_1010102, 0 } },
   /* four 32-bit channels: two planes of two (psp2sgx_resource.h) */
   { PIPE_FORMAT_R32G32B32A32_FLOAT, { GXM_F32F32, SW2_GR, 8, 0, SGX_TEX_PLANES, 0 } },
   { PIPE_FORMAT_R32G32B32X32_FLOAT, { GXM_F32F32, SW2_GR, 8, 0, SGX_TEX_PLANES, 3 } },
   { PIPE_FORMAT_R32G32B32A32_UINT, { GXM_U32U32, SW2_GR, 8, 0, SGX_TEX_RAW_PLANES, 0 } },
   { PIPE_FORMAT_R32G32B32A32_SINT, { GXM_U32U32, SW2_GR, 8, 0, SGX_TEX_RAW_PLANES, 0 } },
   { PIPE_FORMAT_R32G32B32X32_UINT, { GXM_U32U32, SW2_GR, 8, 0, SGX_TEX_RAW_PLANES, 3 } },
   { PIPE_FORMAT_R32G32B32X32_SINT, { GXM_U32U32, SW2_GR, 8, 0, SGX_TEX_RAW_PLANES, 3 } },
   /* 8-byte blocks, SWIZZLED (psp2sgx_resource.c etc1_layout); the decoder
    * reads U8 x 4, alpha one (libgxm's ETC1_1BGR) */
   { PIPE_FORMAT_ETC1_RGB8, { GXM_ETC1, SW4_1BGR, 8, 0, SGX_TEX_NARROW, 0 } },
   /* BC1-BC5, in the layouts the texture unit reads them (psp2sgx_resource.c
    * blocks_native; the others are stored decoded): BC1-BC3 read as U8 x 4,
    * where only the swizzle's alpha-one bit acts, BC4 as U8, BC5 as U8U8 */
   { PIPE_FORMAT_DXT1_RGB, { GXM_UBC1, SW4_1BGR, 8, 0, SGX_TEX_NARROW, 0 } },
   { PIPE_FORMAT_DXT1_RGBA, { GXM_UBC1, SW4_ABGR, 8, 0, SGX_TEX_NARROW, 0 } },
   { PIPE_FORMAT_DXT3_RGBA, { GXM_UBC2, SW4_ABGR, 16, 0, SGX_TEX_NARROW, 0 } },
   { PIPE_FORMAT_DXT5_RGBA, { GXM_UBC3, SW4_ABGR, 16, 0, SGX_TEX_NARROW, 0 } },
   { PIPE_FORMAT_DXT1_SRGB, { GXM_UBC1, SW4_1BGR, 8, 1, SGX_TEX_NARROW, 0 } },
   { PIPE_FORMAT_DXT1_SRGBA, { GXM_UBC1, SW4_ABGR, 8, 1, SGX_TEX_NARROW, 0 } },
   { PIPE_FORMAT_DXT3_SRGBA, { GXM_UBC2, SW4_ABGR, 16, 1, SGX_TEX_NARROW, 0 } },
   { PIPE_FORMAT_DXT5_SRGBA, { GXM_UBC3, SW4_ABGR, 16, 1, SGX_TEX_NARROW, 0 } },
   { PIPE_FORMAT_RGTC1_UNORM, { GXM_UBC4, SW1_1RRR, 8, 0, SGX_TEX_NARROW, 1 } },
   { PIPE_FORMAT_RGTC1_SNORM, { GXM_SBC4, SW1_1RRR, 8, 0, SGX_TEX_NARROW, 1 } },
   { PIPE_FORMAT_RGTC2_UNORM, { GXM_UBC5, SW2_GR, 16, 0, SGX_TEX_NARROW, 2 } },
   { PIPE_FORMAT_RGTC2_SNORM, { GXM_SBC5, SW2_GR, 16, 0, SGX_TEX_NARROW, 2 } },
   /* PVRTC1 at power-of-two 2D textures and cubes alone, a format block 2x2 of
    * the unit's (u_format.yaml) */
   { PIPE_FORMAT_PVRTC1_RGB_2BPP, { GXM_PVRT2BPP, SW4_1BGR, 32, 0, SGX_TEX_NARROW, 0 } },
   { PIPE_FORMAT_PVRTC1_RGB_4BPP, { GXM_PVRT4BPP, SW4_1BGR, 32, 0, SGX_TEX_NARROW, 0 } },
   { PIPE_FORMAT_PVRTC1_RGBA_2BPP, { GXM_PVRT2BPP, SW4_ABGR, 32, 0, SGX_TEX_NARROW, 0 } },
   { PIPE_FORMAT_PVRTC1_RGBA_4BPP, { GXM_PVRT4BPP, SW4_ABGR, 32, 0, SGX_TEX_NARROW, 0 } },
   { PIPE_FORMAT_PVRTC1_SRGB_2BPP, { GXM_PVRT2BPP, SW4_1BGR, 32, 1, SGX_TEX_NARROW, 0 } },
   { PIPE_FORMAT_PVRTC1_SRGB_4BPP, { GXM_PVRT4BPP, SW4_1BGR, 32, 1, SGX_TEX_NARROW, 0 } },
   { PIPE_FORMAT_PVRTC1_SRGBA_2BPP, { GXM_PVRT2BPP, SW4_ABGR, 32, 1, SGX_TEX_NARROW, 0 } },
   { PIPE_FORMAT_PVRTC1_SRGBA_4BPP, { GXM_PVRT4BPP, SW4_ABGR, 32, 1, SGX_TEX_NARROW, 0 } },
};

/* Render targets: the pixel back end writes U8888 in either byte order
 * (the other layouts need the PBE's packed formats).  A target is read
 * back through the texture swizzle that matches its PBE swizzle, as the
 * DDK pairs them (b: sgx543pixfmts.h, ABGR8888 and ARGB8888 carry the same
 * swizzle in their texture words and their PBE word).  The PBE modes are
 * SceGxmColorBaseFormat's (a: sceGxmColorSurfaceInit takes the format's
 * bits 31:28, 24, 23 and 21:20 into word 0) and the DDK's for the same
 * formats (b: sgx543pixfmts.h). */
static const struct {
   enum pipe_format pf;
   struct psp2sgx_rt_format f;
} rts[] = {
   { PIPE_FORMAT_R8G8B8A8_UNORM,
     { 4, false, false, PIPE_FORMAT_R8G8B8A8_UNORM, false, SGX_RT_U8888, true } },
   { PIPE_FORMAT_R8G8B8X8_UNORM,
     { 4, false, true, PIPE_FORMAT_R8G8B8A8_UNORM, false, SGX_RT_U8888, true } },
   { PIPE_FORMAT_B8G8R8A8_UNORM,
     { 4, true, false, PIPE_FORMAT_B8G8R8A8_UNORM, false, SGX_RT_U8888, true } },
   { PIPE_FORMAT_B8G8R8X8_UNORM,
     { 4, true, true, PIPE_FORMAT_B8G8R8A8_UNORM, false, SGX_RT_U8888, true } },
   /* sRGB: the bytes loaded and stored as they are, the program converts */
   { PIPE_FORMAT_R8G8B8A8_SRGB,
     { 4, false, false, PIPE_FORMAT_R8G8B8A8_UNORM, true, SGX_RT_U8888, true } },
   { PIPE_FORMAT_R8G8B8X8_SRGB,
     { 4, false, true, PIPE_FORMAT_R8G8B8A8_UNORM, true, SGX_RT_U8888, true } },
   { PIPE_FORMAT_B8G8R8A8_SRGB,
     { 4, true, false, PIPE_FORMAT_B8G8R8A8_UNORM, true, SGX_RT_U8888, true } },
   { PIPE_FORMAT_B8G8R8X8_SRGB,
     { 4, true, true, PIPE_FORMAT_B8G8R8A8_UNORM, true, SGX_RT_U8888, true } },
   /* one and two channels: the PBE's EXTMODE1 U8 and U88 store R, and R
    * and G, from o0 (the SGX hardware notes); read back raw, a byte or
    * a half-word in the word's low bits */
   { PIPE_FORMAT_R8_UNORM,
     { 1, false, true, PIPE_FORMAT_R8_UNORM, false, SGX_RT_U8, true, false, 0x80800000u } },
   { PIPE_FORMAT_R8G8_UNORM,
     { 2, false, true, PIPE_FORMAT_R8G8_UNORM, false, SGX_RT_U88, true, false, 0xb0800000u } },
   /* 16-bit unorm: the PBE packs o0's bytes, cutting each channel to its
    * top bits; SWIZ 1 puts r above g and b (the SGX hardware notes,
    * azahar's sgxd stores the PICA's 16-bit buffers with these modes) */
   { PIPE_FORMAT_B5G6R5_UNORM,
     { 2, true, true, PIPE_FORMAT_B5G6R5_UNORM, false, SGX_RT_U565, true, false, 0x30000000u } },
   { PIPE_FORMAT_B5G5R5A1_UNORM,
     { 2, true, false, PIPE_FORMAT_B5G5R5A1_UNORM, false, SGX_RT_U5551, true, false,
       0x40000000u } },
   { PIPE_FORMAT_B4G4R4A4_UNORM,
     { 2, true, false, PIPE_FORMAT_B4G4R4A4_UNORM, false, SGX_RT_U4444, true, false,
       0x50000000u } },
   /* floats and RGB10_A2UI of one word: the program packs o0's word, the
    * PBE stores it as it is (F16: the low half; EXTMODE1 F16F16, F32 and
    * U2U10U10U10 from a 32-bit source: the word, the SGX hardware notes).
    * F11F11F10 has a PBE mode from half4 (a: 0x21000000, 64-bit output
    * registers); the program packs it into the F32 mode's raw word. Those two
    * load back as the raw word (R32_UINT): read as their own formats the
    * texture unit returns halves, which a framebuffer read took for the word
    * (DevKit ga33: RGB10_A2UI's red 511 came back as 0x37fe, its F16) */
   { PIPE_FORMAT_R16_FLOAT,
     { 2, false, true, PIPE_FORMAT_R16_FLOAT, false, SGX_RT_F16, true, true, 0xf0000000u } },
   { PIPE_FORMAT_R16G16_FLOAT,
     { 4, false, true, PIPE_FORMAT_R16G16_FLOAT, false, SGX_RT_F16X2, true, true, 0x00800000u } },
   { PIPE_FORMAT_R32_FLOAT,
     { 4, false, true, PIPE_FORMAT_R32_FLOAT, false, SGX_RT_W32, true, true, 0x10800000u } },
   { PIPE_FORMAT_R11G11B10_FLOAT,
     { 4, false, true, PIPE_FORMAT_R32_UINT, false, SGX_RT_F11F11F10, true, true,
       0x10800000u } },
   { PIPE_FORMAT_R10G10B10A2_UINT,
     { 4, false, false, PIPE_FORMAT_R32_UINT, false, SGX_RT_U10X3_2, true, true,
       0x60800000u } },
   /* RGB10_A2 (ES 3.0 colour-renderable): the program packs the unorm word */
   { PIPE_FORMAT_R10G10B10A2_UNORM,
     { 4, false, false, PIPE_FORMAT_R32_UINT, false, SGX_RT_N10X3_2, true, true,
       0x60800000u } },
   /* 64- and 128-bit pixels: the program stores them (the PBE's F16 x 4
    * and F32F32 take two-word output registers, DOUBLE_PIXEL_PARTITIONS) */
   { PIPE_FORMAT_R16G16B16A16_FLOAT, { 8, false, false, PIPE_FORMAT_NONE, false, SGX_RT_F16X4 } },
   { PIPE_FORMAT_R32G32_FLOAT, { 8, false, true, PIPE_FORMAT_NONE, false, SGX_RT_W64 } },
   { PIPE_FORMAT_R32G32B32A32_FLOAT,
     { 16, false, false, PIPE_FORMAT_NONE, false, SGX_RT_W128 } },
   /* integer targets: the program stores each pixel's bytes itself
    * (sgx_compiler.h, sgx_rt) */
   { PIPE_FORMAT_R8_UINT, { 1, false, false, PIPE_FORMAT_NONE, false, SGX_RT_I8 } },
   { PIPE_FORMAT_R8_SINT, { 1, false, false, PIPE_FORMAT_NONE, false, SGX_RT_I8 } },
   { PIPE_FORMAT_R8G8_UINT, { 2, false, false, PIPE_FORMAT_NONE, false, SGX_RT_I8X2 } },
   { PIPE_FORMAT_R8G8_SINT, { 2, false, false, PIPE_FORMAT_NONE, false, SGX_RT_I8X2 } },
   { PIPE_FORMAT_R16_UINT, { 2, false, false, PIPE_FORMAT_NONE, false, SGX_RT_I16 } },
   { PIPE_FORMAT_R16_SINT, { 2, false, false, PIPE_FORMAT_NONE, false, SGX_RT_I16 } },
   { PIPE_FORMAT_R32_UINT, { 4, false, false, PIPE_FORMAT_NONE, false, SGX_RT_W32 } },
   { PIPE_FORMAT_R32_SINT, { 4, false, false, PIPE_FORMAT_NONE, false, SGX_RT_W32 } },
   { PIPE_FORMAT_R32G32_UINT, { 8, false, false, PIPE_FORMAT_NONE, false, SGX_RT_W64 } },
   { PIPE_FORMAT_R32G32_SINT, { 8, false, false, PIPE_FORMAT_NONE, false, SGX_RT_W64 } },
   { PIPE_FORMAT_R32G32B32A32_UINT,
     { 16, false, false, PIPE_FORMAT_NONE, false, SGX_RT_W128 } },
   { PIPE_FORMAT_R32G32B32A32_SINT,
     { 16, false, false, PIPE_FORMAT_NONE, false, SGX_RT_W128 } },
   { PIPE_FORMAT_R8G8B8A8_UINT, { 4, false, false, PIPE_FORMAT_NONE, false, SGX_RT_I8X4 } },
   { PIPE_FORMAT_R8G8B8A8_SINT, { 4, false, false, PIPE_FORMAT_NONE, false, SGX_RT_I8X4 } },
   { PIPE_FORMAT_R16G16_UINT, { 4, false, false, PIPE_FORMAT_NONE, false, SGX_RT_I16X2 } },
   { PIPE_FORMAT_R16G16_SINT, { 4, false, false, PIPE_FORMAT_NONE, false, SGX_RT_I16X2 } },
   { PIPE_FORMAT_R16G16B16A16_UINT,
     { 8, false, false, PIPE_FORMAT_NONE, false, SGX_RT_I16X4 } },
   { PIPE_FORMAT_R16G16B16A16_SINT,
     { 8, false, false, PIPE_FORMAT_NONE, false, SGX_RT_I16X4 } },
};

static const struct psp2sgx_texture_format *tex_lut[PIPE_FORMAT_COUNT];
static const struct psp2sgx_rt_format *rt_lut[PIPE_FORMAT_COUNT];
static once_flag format_lut_once = ONCE_FLAG_INIT;
static bool format_luts_ready;

static void
init_format_luts(void)
{
   for (unsigned i = 0; i < sizeof(textures) / sizeof(textures[0]); i++)
      if ((unsigned)textures[i].pf < PIPE_FORMAT_COUNT && !tex_lut[textures[i].pf])
         tex_lut[textures[i].pf] = &textures[i].f;
   for (unsigned pf = 0; pf < PIPE_FORMAT_COUNT; pf++) {
      if (!tex_lut[pf]) {
         enum pipe_format dec = psp2sgx_etc2_decoded((enum pipe_format)pf);
         if (dec != PIPE_FORMAT_NONE && (unsigned)dec < PIPE_FORMAT_COUNT)
            tex_lut[pf] = tex_lut[dec];
      }
   }
   for (unsigned i = 0; i < sizeof(rts) / sizeof(rts[0]); i++)
      if ((unsigned)rts[i].pf < PIPE_FORMAT_COUNT && !rt_lut[rts[i].pf])
         rt_lut[rts[i].pf] = &rts[i].f;
   __atomic_store_n(&format_luts_ready, true, __ATOMIC_RELEASE);
}

const struct psp2sgx_texture_format *
psp2sgx_texture_format(enum pipe_format format)
{
   /* ETC2 and EAC are sampled as the format they are stored decoded in;
    * ETC1 and BC are the texture unit's own unless their resource is
    * decoded (psp2sgx_view_format) */
   if (unlikely(!__atomic_load_n(&format_luts_ready, __ATOMIC_ACQUIRE)))
      call_once(&format_lut_once, init_format_luts);
   return (unsigned)format < PIPE_FORMAT_COUNT ? tex_lut[format] : NULL;
}

const struct psp2sgx_rt_format *
psp2sgx_rt_format(enum pipe_format format)
{
   if (unlikely(!__atomic_load_n(&format_luts_ready, __ATOMIC_ACQUIRE)))
      call_once(&format_lut_once, init_format_luts);
   return (unsigned)format < PIPE_FORMAT_COUNT ? rt_lut[format] : NULL;
}
