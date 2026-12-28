/*
 * Copyright © 2026 Willi Ye
 * SPDX-License-Identifier: MIT
 *
 * ETC2 and EAC decoded by a fragment program, one texel a pixel, from the
 * blocks as GL holds them (the OpenGL ES 3.0 specification, appendix C.1,
 * and Mesa's texcompress_etc.c, which this matches bit for bit).  The
 * program has no branches: every mode's colour is made and the block's mode
 * selects one.  Bit numbers below are those of the big-endian words GL's
 * bytes form: hi = bytes 0-3, lo = bytes 4-7.  BC1-BC5 by the texture
 * unit's own rules (the SGX hardware notes), from little-endian
 * words.
 */
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/format/u_format.h"

#include "psp2sgx_etc2.h"

int
psp2sgx_etc2_kind(enum pipe_format format)
{
   switch (format) {
   case PIPE_FORMAT_ETC1_RGB8:   /* ETC2's individual and differential modes */
   case PIPE_FORMAT_ETC2_RGB8:
   case PIPE_FORMAT_ETC2_SRGB8:
      return PSP2SGX_ETC2_RGB8;
   case PIPE_FORMAT_ETC2_RGB8A1:
   case PIPE_FORMAT_ETC2_SRGB8A1:
      return PSP2SGX_ETC2_RGB8A1;
   case PIPE_FORMAT_ETC2_RGBA8:
   case PIPE_FORMAT_ETC2_SRGBA8:
      return PSP2SGX_ETC2_RGBA8;
   case PIPE_FORMAT_ETC2_R11_UNORM:
      return PSP2SGX_EAC_R11;
   case PIPE_FORMAT_ETC2_RG11_UNORM:
      return PSP2SGX_EAC_RG11;
   case PIPE_FORMAT_ETC2_R11_SNORM:
      return PSP2SGX_EAC_R11_SNORM;
   case PIPE_FORMAT_ETC2_RG11_SNORM:
      return PSP2SGX_EAC_RG11_SNORM;
   case PIPE_FORMAT_DXT1_RGB:
   case PIPE_FORMAT_DXT1_SRGB:
      return PSP2SGX_BC1_RGB;
   case PIPE_FORMAT_DXT1_RGBA:
   case PIPE_FORMAT_DXT1_SRGBA:
      return PSP2SGX_BC1_RGBA;
   case PIPE_FORMAT_DXT3_RGBA:
   case PIPE_FORMAT_DXT3_SRGBA:
      return PSP2SGX_BC2;
   case PIPE_FORMAT_DXT5_RGBA:
   case PIPE_FORMAT_DXT5_SRGBA:
      return PSP2SGX_BC3;
   case PIPE_FORMAT_RGTC1_UNORM:
      return PSP2SGX_BC4;
   case PIPE_FORMAT_RGTC1_SNORM:
      return PSP2SGX_BC4_SNORM;
   case PIPE_FORMAT_RGTC2_UNORM:
      return PSP2SGX_BC5;
   case PIPE_FORMAT_RGTC2_SNORM:
      return PSP2SGX_BC5_SNORM;
   default:
      return -1;
   }
}

enum pipe_format
psp2sgx_etc2_decoded(enum pipe_format format)
{
   switch (format) {
   case PIPE_FORMAT_ETC1_RGB8:
   case PIPE_FORMAT_ETC2_RGB8:
   case PIPE_FORMAT_ETC2_RGB8A1:
   case PIPE_FORMAT_ETC2_RGBA8:
   case PIPE_FORMAT_DXT1_RGB:
   case PIPE_FORMAT_DXT1_RGBA:
   case PIPE_FORMAT_DXT3_RGBA:
   case PIPE_FORMAT_DXT5_RGBA:
      return PIPE_FORMAT_R8G8B8A8_UNORM;
   case PIPE_FORMAT_ETC2_SRGB8:
   case PIPE_FORMAT_ETC2_SRGB8A1:
   case PIPE_FORMAT_ETC2_SRGBA8:
   case PIPE_FORMAT_DXT1_SRGB:
   case PIPE_FORMAT_DXT1_SRGBA:
   case PIPE_FORMAT_DXT3_SRGBA:
   case PIPE_FORMAT_DXT5_SRGBA:
      return PIPE_FORMAT_R8G8B8A8_SRGB;
   case PIPE_FORMAT_RGTC1_UNORM:
      return PIPE_FORMAT_R8_UNORM;
   case PIPE_FORMAT_RGTC1_SNORM:
      return PIPE_FORMAT_R8_SNORM;
   case PIPE_FORMAT_RGTC2_UNORM:
      return PIPE_FORMAT_R8G8_UNORM;
   case PIPE_FORMAT_RGTC2_SNORM:
      return PIPE_FORMAT_R8G8_SNORM;
   case PIPE_FORMAT_ETC2_R11_UNORM:
      return PIPE_FORMAT_R16_UNORM;
   case PIPE_FORMAT_ETC2_R11_SNORM:
      return PIPE_FORMAT_R16_SNORM;
   case PIPE_FORMAT_ETC2_RG11_UNORM:
      return PIPE_FORMAT_R16G16_UNORM;
   case PIPE_FORMAT_ETC2_RG11_SNORM:
      return PIPE_FORMAT_R16G16_SNORM;
   default:
      return PIPE_FORMAT_NONE;
   }
}

enum pipe_format
psp2sgx_etc2_store_format(enum pipe_format format)
{
   switch (util_format_get_blocksize(psp2sgx_etc2_decoded(format))) {
   case 1:
      return PIPE_FORMAT_R8_UINT;
   case 2:
      return PIPE_FORMAT_R16_UINT;
   default:
      return PIPE_FORMAT_R32_UINT;
   }
}

/* (x >> shift) & mask */
static nir_def *
bits(nir_builder *b, nir_def *x, unsigned shift, uint32_t mask)
{
   return nir_iand_imm(b, shift ? nir_ushr_imm(b, x, shift) : x, mask);
}

static nir_def *
splat3(nir_builder *b, nir_def *x)
{
   return nir_vec3(b, x, x, x);
}

static nir_def *
clamp3(nir_builder *b, nir_def *v, int lo, int hi)
{
   return nir_imin(b, nir_imax(b, v, nir_imm_ivec3(b, lo, lo, lo)), nir_imm_ivec3(b, hi, hi, hi));
}

/* GL's bytes 0-3 of a little-endian word as a big-endian word */
static nir_def *
bswap(nir_builder *b, nir_def *x)
{
   nir_def *t = nir_ior(b, nir_iand_imm(b, nir_ishl_imm(b, x, 8), 0xff00ff00u),
                        nir_iand_imm(b, nir_ushr_imm(b, x, 8), 0x00ff00ffu));

   return nir_ior(b, nir_ishl_imm(b, t, 16), nir_ushr_imm(b, t, 16));
}

/* byte k (0-7) of the table w0 (bytes 0-3, the lowest first), w1 (4-7) */
static nir_def *
byte8(nir_builder *b, nir_def *k, uint32_t w0, uint32_t w1)
{
   nir_def *w = nir_bcsel(b, nir_uge_imm(b, k, 4), nir_imm_int(b, (int)w1),
                          nir_imm_int(b, (int)w0));

   return nir_iand_imm(b, nir_ushr(b, w, nir_ishl_imm(b, nir_iand_imm(b, k, 3), 3)), 0xff);
}

#define BYTES4(a, b, c, d) ((uint32_t)(a) | (uint32_t)(b) << 8 | (uint32_t)(c) << 16 | \
                            (uint32_t)(d) << 24)

/*
 * The colour of texel (tx, ty) of an ETC2 RGB block (hi, lo): individual,
 * differential, T, H or planar.  punch: RGB8A1, where bit 33 is the opaque
 * bit instead of the differential one (no individual mode), and
 * *transparent is set for the texels that are 0 in all four channels.
 */
static nir_def *
etc2_rgb(nir_builder *b, nir_def *hi, nir_def *lo, nir_def *tx, nir_def *ty, bool punch,
         nir_def **transparent)
{
   nir_def *j = nir_iadd(b, nir_ishl_imm(b, tx, 2), ty);
   /* the texel's index: msb at lo bit 16 + j, lsb at bit j */
   nir_def *lsb = nir_ine_imm(b, nir_iand_imm(b, nir_ushr(b, lo, j), 1), 0);
   nir_def *msb = nir_ine_imm(b, nir_iand_imm(b, nir_ushr(b, lo, nir_iadd_imm(b, j, 16)), 1), 0);
   nir_def *bit1 = nir_ine_imm(b, nir_iand_imm(b, hi, 2), 0);
   nir_def *flip = nir_ine_imm(b, nir_iand_imm(b, hi, 1), 0);
   /* the second sub-block: the lower half flipped, else the right */
   nir_def *sub = nir_uge_imm(b, nir_bcsel(b, flip, ty, tx), 2);
   nir_def *hi3 = splat3(b, hi);

   /* the differential mode's 5-bit colour and its 3-bit signed delta; a
    * sum outside 0-31 in red, green or blue makes T, H or planar */
   nir_def *c5 = nir_iand_imm(b, nir_ushr(b, hi3, nir_imm_ivec3(b, 27, 19, 11)), 31);
   nir_def *d3 = nir_iand_imm(b, nir_ushr(b, hi3, nir_imm_ivec3(b, 24, 16, 8)), 7);
   nir_def *s5 = nir_iadd(b, c5, nir_iadd_imm(b, nir_ixor(b, d3, nir_imm_ivec3(b, 4, 4, 4)), -4));
   nir_def *over = nir_ult(b, nir_imm_ivec3(b, 31, 31, 31), s5);
   nir_def *or_ = nir_channel(b, over, 0), *og = nir_channel(b, over, 1);
   nir_def *ob = nir_channel(b, over, 2);
   nir_def *diff = punch ? nir_imm_true(b) : bit1;
   nir_def *is_t = nir_iand(b, diff, or_);
   nir_def *is_h = nir_iand(b, diff, nir_iand(b, nir_inot(b, or_), og));
   nir_def *is_p = nir_iand(b, diff, nir_iand(b, nir_inot(b, nir_ior(b, or_, og)), ob));
   nir_def *is_d = nir_iand(b, diff, nir_inot(b, nir_ior(b, nir_ior(b, or_, og), ob)));
   nir_def *is_th = nir_ior(b, is_t, is_h);

   /* which of the block's two base colours the texel takes: T's second
    * for indices 1-3, H's for 2 and 3, else the sub-block's */
   nir_def *second = nir_bcsel(b, is_t, nir_ior(b, lsb, msb), nir_bcsel(b, is_h, msb, sub));

   /* the 4-bit colours, packed R << 8 | G << 4 | B: individual (the first
    * colour in the high nibbles), T and H */
   nir_def *v = nir_bcsel(b, second, hi, nir_ushr_imm(b, hi, 4));
   nir_def *p_i = nir_ior(b, nir_ior(b, bits(b, v, 16, 0xf00), bits(b, v, 12, 0xf0)),
                          bits(b, v, 8, 0xf));
   nir_def *t1 = nir_ior(b, nir_ior(b, nir_ishl_imm(b, bits(b, hi, 27, 3), 10),
                                    nir_ishl_imm(b, bits(b, hi, 24, 3), 8)),
                         bits(b, hi, 16, 0xff));
   nir_def *t2 = bits(b, hi, 4, 0xfff);
   nir_def *h1 = nir_ior(b, nir_ior(b, bits(b, hi, 19, 0xfe0), bits(b, hi, 16, 0x18)),
                         bits(b, hi, 15, 7));
   nir_def *h2 = bits(b, hi, 3, 0xfff);
   nir_def *p4 = nir_bcsel(b, is_t, nir_bcsel(b, second, t2, t1),
                           nir_bcsel(b, is_h, nir_bcsel(b, second, h2, h1), p_i));
   nir_def *c4 = nir_iand_imm(b, nir_ushr(b, splat3(b, p4), nir_imm_ivec3(b, 8, 4, 0)), 15);
   nir_def *c4e = nir_ior(b, nir_ishl_imm(b, c4, 4), c4);
   nir_def *cd = nir_bcsel(b, splat3(b, second), s5, c5);
   nir_def *cde = nir_ior(b, nir_ishl_imm(b, cd, 3), nir_ushr_imm(b, cd, 2));
   nir_def *base = nir_bcsel(b, splat3(b, is_d), cde, c4e);

   /* individual and differential: the sub-block's table, a (index bit
    * lsb 0) or b; RGB8A1 without the opaque bit has 0 for a */
   nir_def *tbl = nir_bcsel(b, sub, bits(b, hi, 2, 7), bits(b, hi, 5, 7));
   nir_def *mi = nir_bcsel(b, lsb, byte8(b, tbl, BYTES4(8, 17, 29, 42), BYTES4(60, 80, 106, 183)),
                           byte8(b, tbl, BYTES4(2, 5, 9, 13), BYTES4(18, 24, 33, 47)));
   if (punch)
      mi = nir_bcsel(b, nir_ior(b, bit1, lsb), mi, nir_imm_int(b, 0));
   /* T and H: the distance; H's lowest index bit is whether the first
    * colour is at least the second */
   nir_def *di_t = nir_ior(b, bits(b, hi, 1, 6), nir_iand_imm(b, hi, 1));
   nir_def *di_h = nir_ior(b, nir_ior(b, nir_iand_imm(b, hi, 4),
                                      nir_ishl_imm(b, nir_iand_imm(b, hi, 1), 1)),
                           nir_b2i32(b, nir_uge(b, h1, h2)));
   nir_def *dist = byte8(b, nir_bcsel(b, is_t, di_t, di_h), BYTES4(3, 6, 11, 16),
                         BYTES4(23, 32, 41, 64));
   /* the modifier: individual, differential and T negative for msb, H for
    * lsb; T adds nothing for indices 0 and 2 */
   nir_def *mag = nir_bcsel(b, is_th, dist, mi);
   nir_def *neg = nir_bcsel(b, is_h, lsb, msb);
   nir_def *m = nir_bcsel(b, neg, nir_ineg(b, mag), mag);
   m = nir_bcsel(b, nir_iand(b, is_t, nir_inot(b, lsb)), nir_imm_int(b, 0), m);
   nir_def *rgb = clamp3(b, nir_iadd(b, base, splat3(b, m)), 0, 255);

   /* planar: O, H and V of 6, 7 and 6 bits, extended; (x (H - O) +
    * y (V - O) + 4 O + 2) >> 2 */
   nir_def *o = nir_vec3(b, bits(b, hi, 25, 63),
                         nir_ior(b, bits(b, hi, 18, 0x40), bits(b, hi, 17, 0x3f)),
                         nir_ior(b, nir_ior(b, bits(b, hi, 11, 0x20), bits(b, hi, 8, 0x18)),
                                 bits(b, hi, 7, 7)));
   nir_def *h = nir_vec3(b, nir_ior(b, bits(b, hi, 1, 0x3e), nir_iand_imm(b, hi, 1)),
                         bits(b, lo, 25, 0x7f), bits(b, lo, 19, 63));
   nir_def *vv = nir_vec3(b, bits(b, lo, 13, 63), bits(b, lo, 6, 0x7f), nir_iand_imm(b, lo, 63));
   nir_def *shl = nir_imm_ivec3(b, 2, 1, 2), *shr = nir_imm_ivec3(b, 4, 6, 4);
   o = nir_ior(b, nir_ishl(b, o, shl), nir_ushr(b, o, shr));
   h = nir_ior(b, nir_ishl(b, h, shl), nir_ushr(b, h, shr));
   vv = nir_ior(b, nir_ishl(b, vv, shl), nir_ushr(b, vv, shr));
   nir_def *pl = nir_iadd(b, nir_imul(b, splat3(b, tx), nir_isub(b, h, o)),
                          nir_imul(b, splat3(b, ty), nir_isub(b, vv, o)));
   pl = nir_ishr_imm(b, nir_iadd(b, pl, nir_iadd_imm(b, nir_ishl_imm(b, o, 2), 2)), 2);
   rgb = nir_bcsel(b, splat3(b, is_p), clamp3(b, pl, 0, 255), rgb);

   if (punch)
      *transparent = nir_iand(b, nir_inot(b, nir_ior(b, bit1, is_p)),
                              nir_iand(b, msb, nir_inot(b, lsb)));
   return rgb;
}

/*
 * Texel (tx, ty) of an EAC block (hi, lo): RGBA8's alpha byte, or an
 * 11-bit channel extended to 16 bits (signed: its two's complement in the
 * low half).  The block: base codeword 8 bits, multiplier 4, table 4, then
 * 3-bit indices, texel (x, y) at bits 45 - 3 (4 x + y) of the 48.
 */
static nir_def *
eac(nir_builder *b, nir_def *hi, nir_def *lo, nir_def *tx, nir_def *ty, bool alpha,
    bool snorm)
{
   /* table[t][k + 4] (k 0-3) in nibble t & 7 of word k * 2 + t / 8; its
    * negative halves are ~table[t][k + 4] */
   static const uint32_t pos[4][2] = {
      { 0x23221122, 0x23021111 },
      { 0x46653465, 0x45134345 },
      { 0x77875798, 0x67266777 },
      { 0xaaabccce, 0x88999999 },
   };
   nir_def *code = nir_ushr_imm(b, hi, 24);
   nir_def *mult = bits(b, hi, 20, 15);
   nir_def *tbl = bits(b, hi, 16, 15);
   nir_def *j = nir_iadd(b, nir_ishl_imm(b, tx, 2), ty);
   nir_def *bit = nir_isub(b, nir_imm_int(b, 45), nir_iadd(b, j, nir_ishl_imm(b, j, 1)));
   /* below bit 32: lo's bits and, for bit 30, hi's lowest */
   nir_def *in_lo = nir_ior(b, nir_ushr(b, lo, bit),
                            nir_ishl(b, nir_ishl_imm(b, hi, 1), nir_isub_imm(b, 31, bit)));
   nir_def *in_hi = nir_ushr(b, hi, nir_iadd_imm(b, bit, -32));
   nir_def *idx = nir_iand_imm(b, nir_bcsel(b, nir_ult_imm(b, bit, 32), in_lo, in_hi), 7);
   nir_def *k = nir_iand_imm(b, idx, 3);
   nir_def *upper = nir_uge_imm(b, tbl, 8);
   nir_def *w[4];

   for (unsigned i = 0; i < 4; i++)
      w[i] = nir_bcsel(b, upper, nir_imm_int(b, (int)pos[i][1]), nir_imm_int(b, (int)pos[i][0]));
   nir_def *k1 = nir_ine_imm(b, nir_iand_imm(b, k, 1), 0);
   nir_def *word = nir_bcsel(b, nir_uge_imm(b, k, 2), nir_bcsel(b, k1, w[3], w[2]),
                             nir_bcsel(b, k1, w[1], w[0]));
   nir_def *p = nir_iand_imm(b, nir_ushr(b, word, nir_ishl_imm(b, nir_iand_imm(b, tbl, 7), 2)),
                             15);
   nir_def *mod = nir_bcsel(b, nir_uge_imm(b, idx, 4), p, nir_inot(b, p));

   if (alpha) {
      nir_def *a = nir_iadd(b, code, nir_imul(b, mod, mult));

      return nir_imin(b, nir_imax(b, a, nir_imm_int(b, 0)), nir_imm_int(b, 255));
   }
   /* multiplier 0: the modifier as it is, else times 8 x multiplier */
   nir_def *scale = nir_bcsel(b, nir_ieq_imm(b, mult, 0), nir_imm_int(b, 1),
                              nir_ishl_imm(b, mult, 3));
   nir_def *d = nir_imul(b, mod, scale);

   if (!snorm) {
      nir_def *c = nir_iadd(b, nir_ior_imm(b, nir_ishl_imm(b, code, 3), 4), d);

      c = nir_imin(b, nir_imax(b, c, nir_imm_int(b, 0)), nir_imm_int(b, 2047));
      return nir_ior(b, nir_ishl_imm(b, c, 5), nir_ushr_imm(b, c, 6));
   }
   /* the codeword signed, -128 read as -127; the magnitude extended */
   nir_def *sc = nir_imax(b, nir_iadd_imm(b, nir_ixor(b, code, nir_imm_int(b, 0x80)), -0x80),
                          nir_imm_int(b, -127));
   nir_def *c = nir_iadd(b, nir_ishl_imm(b, sc, 3), d);

   c = nir_imin(b, nir_imax(b, c, nir_imm_int(b, -1023)), nir_imm_int(b, 1023));
   nir_def *mag = nir_imax(b, c, nir_ineg(b, c));
   nir_def *e = nir_ior(b, nir_ishl_imm(b, mag, 5), nir_ushr_imm(b, mag, 5));

   return nir_iand_imm(b, nir_bcsel(b, nir_ilt_imm(b, c, 0), nir_ineg(b, e), e), 0xffff);
}

/* x / d for x below 2^16, as a multiply and a shift (d = 3, 5 or 7) */
static nir_def *
div_small(nir_builder *b, nir_def *x, unsigned d)
{
   const unsigned shift = d == 3 ? 17 : 18;

   return nir_ushr_imm(b, nir_imul_imm(b, x, (int64_t)((1u << shift) + d - 1) / d), shift);
}

/* a 565 endpoint's colour, each field widened by repeating its top bits */
static nir_def *
bc_565(nir_builder *b, nir_def *e)
{
   nir_def *r = bits(b, e, 11, 31), *g = bits(b, e, 5, 63), *bl = nir_iand_imm(b, e, 31);

   return nir_vec3(b, nir_ior(b, nir_ishl_imm(b, r, 3), nir_ushr_imm(b, r, 2)),
                   nir_ior(b, nir_ishl_imm(b, g, 2), nir_ushr_imm(b, g, 4)),
                   nir_ior(b, nir_ishl_imm(b, bl, 3), nir_ushr_imm(b, bl, 2)));
}

/*
 * Texel j's colour of a BC1-BC3 colour block (endpoints e, indices idx): c0 and c1, then
 * (2 c0 + c1 + 1) / 3 and (c0 + 2 c1 + 1) / 3; with c0 <= c1 in BC1, (c0 + c1 + 1) / 2 and
 * black, *black set for that last one. BC2 and BC3 take four colours always (GL's S3TC).
 */
static nir_def *
bc_color(nir_builder *b, nir_def *e, nir_def *idx, nir_def *j, bool bc1, nir_def **black)
{
   nir_def *c0 = bc_565(b, bits(b, e, 0, 0xffff)), *c1 = bc_565(b, nir_ushr_imm(b, e, 16));
   nir_def *i = nir_iand_imm(b, nir_ushr(b, idx, nir_ishl_imm(b, j, 1)), 3);
   nir_def *four = bc1 ? nir_ult(b, nir_ushr_imm(b, e, 16), bits(b, e, 0, 0xffff))
                       : nir_imm_true(b);
   nir_def *one = nir_imm_ivec3(b, 1, 1, 1);
   nir_def *c2 = nir_bcsel(b, four,
                           div_small(b, nir_iadd(b, nir_iadd(b, nir_ishl_imm(b, c0, 1), c1), one), 3),
                           nir_ushr_imm(b, nir_iadd(b, nir_iadd(b, c0, c1), one), 1));
   nir_def *c3 = nir_bcsel(b, four,
                           div_small(b, nir_iadd(b, nir_iadd(b, c0, nir_ishl_imm(b, c1, 1)), one), 3),
                           nir_imm_ivec3(b, 0, 0, 0));

   *black = nir_iand(b, nir_inot(b, four), nir_ieq_imm(b, i, 3));
   return nir_bcsel(b, nir_ult_imm(b, i, 2), nir_bcsel(b, nir_ieq_imm(b, i, 0), c0, c1),
                    nir_bcsel(b, nir_ieq_imm(b, i, 2), c2, c3));
}

/*
 * Texel j of a BC3 alpha, BC4 or BC5 channel block (lo, hi): a0 and a1, then with a0 > a1
 * six values (n a0 + (7 - n) a1 + 3) / 7, n = 6 .. 1, else four (n a0 + (5 - n) a1 + 2) / 5,
 * n = 4 .. 1, and the format's 0 and 1. Signed: the bytes' values, -128 read as -127, the
 * byte of the result.
 */
static nir_def *
bc_channel(nir_builder *b, nir_def *lo, nir_def *hi, nir_def *j, bool snorm)
{
   nir_def *a0 = bits(b, lo, 0, 0xff), *a1 = bits(b, lo, 8, 0xff);
   nir_def *p = nir_iadd_imm(b, nir_imul_imm(b, j, 3), 16);
   nir_def *in_lo = nir_ior(b, nir_ushr(b, lo, p),
                            nir_ishl(b, nir_ishl_imm(b, hi, 1), nir_isub_imm(b, 31, p)));
   nir_def *in_hi = nir_ushr(b, hi, nir_iadd_imm(b, p, -32));
   nir_def *i = nir_iand_imm(b, nir_bcsel(b, nir_ult_imm(b, p, 32), in_lo, in_hi), 7);
   /* the values offset by 127 (signed), so the sums stay positive */
   const int bias = snorm ? 127 : 0;

   if (snorm) {
      a0 = nir_imax(b, nir_iadd_imm(b, nir_ixor(b, a0, nir_imm_int(b, 0x80)), -0x80),
                    nir_imm_int(b, -127));
      a1 = nir_imax(b, nir_iadd_imm(b, nir_ixor(b, a1, nir_imm_int(b, 0x80)), -0x80),
                    nir_imm_int(b, -127));
   }
   nir_def *eight = snorm ? nir_ilt(b, a1, a0) : nir_ult(b, a1, a0);
   nir_def *u0 = nir_iadd_imm(b, a0, bias), *u1 = nir_iadd_imm(b, a1, bias);
   /* index 2 .. 7 (eight) or 2 .. 5: a0's weight 8 - i or 6 - i, a1's i - 1 */
   nir_def *w1 = nir_iadd_imm(b, i, -1);
   nir_def *v7 = nir_iadd_imm(b, nir_iadd(b, nir_imul(b, nir_isub_imm(b, 8, i), u0),
                                          nir_imul(b, w1, u1)), 3);
   nir_def *v5 = nir_iadd_imm(b, nir_iadd(b, nir_imul(b, nir_isub_imm(b, 6, i), u0),
                                          nir_imul(b, w1, u1)), 2);
   nir_def *mid = nir_bcsel(b, eight, div_small(b, v7, 7), div_small(b, v5, 5));
   /* the six-value mode's indices 6 and 7: the format's 0 (-1) and 1, offset */
   nir_def *ends = nir_bcsel(b, nir_ieq_imm(b, i, 6), nir_imm_int(b, 0),
                             nir_imm_int(b, snorm ? 254 : 255));
   nir_def *v = nir_bcsel(b, nir_ult_imm(b, i, 2), nir_bcsel(b, nir_ieq_imm(b, i, 0), u0, u1),
                          nir_bcsel(b, nir_ior(b, eight, nir_ult_imm(b, i, 6)), mid, ends));

   return nir_iand_imm(b, nir_iadd_imm(b, v, -bias), 0xff);
}

/* word k of the pixel's block from the image on unit 0, as GL's bytes form it big-endian
 * (ETC2, EAC) or little-endian (BC) */
static nir_def *
block_word(nir_builder *b, nir_def *bx, nir_def *by, unsigned words, unsigned k, bool swap)
{
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, 2);
   nir_def *x = nir_iadd_imm(b, nir_imul_imm(b, bx, words), k);

   tex->op = nir_texop_txf;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_uint32;
   tex->texture_index = 0;
   tex->sampler_index = 0;
   tex->coord_components = 2;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_vec2(b, x, by));
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(b, 0));
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   return swap ? bswap(b, nir_channel(b, &tex->def, 0)) : nir_channel(b, &tex->def, 0);
}

/* the shadow's word at (x, y) on unit 0, raw */
static nir_def *
shadow_word(nir_builder *b, nir_def *x, nir_def *y)
{
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, 2);

   tex->op = nir_texop_txf;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_uint32;
   tex->texture_index = 0;
   tex->sampler_index = 0;
   tex->coord_components = 2;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_vec2(b, x, y));
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(b, 0));
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   return nir_channel(b, &tex->def, 0);
}

nir_shader *
psp2sgx_bc_order_nir(unsigned words, bool color4, const nir_shader_compiler_options *options)
{
   nir_builder bld = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, options, "bc order %u%s",
                                                    words, color4 ? " colour" : "");
   nir_builder *b = &bld;
   nir_variable *pos = nir_variable_create(b->shader, nir_var_shader_in, glsl_vec4_type(),
                                           "pos");
   nir_variable *out = nir_variable_create(b->shader, nir_var_shader_out, glsl_uvec4_type(),
                                           "color");
   nir_def *res;

   assert((words == 2 && !color4) || words == 4);
   pos->data.location = VARYING_SLOT_POS;
   out->data.location = FRAG_RESULT_COLOR;
   BITSET_SET(b->shader->info.textures_used, 0);
   BITSET_SET(b->shader->info.textures_used_by_txf, 0);

   nir_def *p = nir_f2u32(b, nir_trim_vector(b, nir_load_var(b, pos), 2));
   nir_def *px = nir_channel(b, p, 0), *py = nir_channel(b, p, 1);

   if (words == 2) {
      /* block (y >> 1, x)'s word y & 1: the shadow's texel (y, x) */
      res = shadow_word(b, py, px);
   } else {
      nir_def *bx4 = nir_ishl_imm(b, nir_ushr_imm(b, px, 1), 2), *by = nir_ushr_imm(b, py, 1);
      nir_def *k = nir_ior(b, nir_iand_imm(b, py, 1), nir_ishl_imm(b, nir_iand_imm(b, px, 1), 1));

      res = shadow_word(b, nir_iadd(b, bx4, k), by);
      if (color4) {
         nir_def *e = shadow_word(b, nir_iadd_imm(b, bx4, 2), by);
         nir_def *i = shadow_word(b, nir_iadd_imm(b, bx4, 3), by);
         nir_def *c0 = nir_iand_imm(b, e, 0xffff), *c1 = nir_ushr_imm(b, e, 16);
         nir_def *swap = nir_ult(b, c0, c1);
         nir_def *e4 = nir_bcsel(b, swap, nir_ior(b, c1, nir_ishl_imm(b, c0, 16)), e);
         nir_def *i4 = nir_bcsel(b, nir_ieq(b, c0, c1), nir_imm_int(b, 0),
                                 nir_bcsel(b, swap, nir_ixor(b, i, nir_imm_int(b, 0x55555555)), i));

         res = nir_bcsel(b, nir_ieq_imm(b, k, 2), e4, nir_bcsel(b, nir_ieq_imm(b, k, 3), i4, res));
      }
   }
   nir_store_var(b, out, nir_vec4(b, res, nir_imm_int(b, 0), nir_imm_int(b, 0),
                                  nir_imm_int(b, 0)), 0xf);
   nir_shader_gather_info(b->shader, nir_shader_get_entrypoint(b->shader));
   return b->shader;
}

nir_shader *
psp2sgx_pvrtc_order_nir(bool tall, const nir_shader_compiler_options *options)
{
   nir_builder bld = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, options, "pvrtc order %s",
                                                    tall ? "tall" : "wide");
   nir_builder *b = &bld;
   nir_variable *pos = nir_variable_create(b->shader, nir_var_shader_in, glsl_vec4_type(),
                                           "pos");
   nir_variable *out = nir_variable_create(b->shader, nir_var_shader_out, glsl_uvec4_type(),
                                           "color");

   pos->data.location = VARYING_SLOT_POS;
   out->data.location = FRAG_RESULT_COLOR;
   BITSET_SET(b->shader->info.textures_used, 0);
   BITSET_SET(b->shader->info.textures_used_by_txf, 0);

   nir_def *px = nir_f2u32(b, nir_channel(b, nir_load_var(b, pos), 0));
   nir_def *res =
      tall ? shadow_word(b, nir_iand_imm(b, px, 3), nir_ushr_imm(b, px, 2))
           : shadow_word(b, nir_ior(b, nir_ishl_imm(b, nir_ushr_imm(b, px, 1), 2),
                                    nir_iand_imm(b, px, 1)),
                         nir_imm_int(b, 0));

   nir_store_var(b, out, nir_vec4(b, res, nir_imm_int(b, 0), nir_imm_int(b, 0),
                                  nir_imm_int(b, 0)), 0xf);
   nir_shader_gather_info(b->shader, nir_shader_get_entrypoint(b->shader));
   return b->shader;
}

nir_shader *
psp2sgx_etc2_nir(enum psp2sgx_etc2_kind kind, const nir_shader_compiler_options *options)
{
   static const char *const names[PSP2SGX_ETC2_KINDS] = {
      "etc2 rgb8", "etc2 rgb8a1", "etc2 rgba8", "eac r11", "eac rg11", "eac r11 snorm",
      "eac rg11 snorm", "bc1 rgb", "bc1 rgba", "bc2", "bc3", "bc4", "bc4 snorm", "bc5",
      "bc5 snorm",
   };
   nir_builder bld = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, options, "%s",
                                                    names[kind]);
   nir_builder *b = &bld;
   const bool bc = kind >= PSP2SGX_BC1_RGB;
   const bool wide = kind == PSP2SGX_ETC2_RGBA8 || kind == PSP2SGX_EAC_RG11 ||
                     kind == PSP2SGX_EAC_RG11_SNORM || kind == PSP2SGX_BC2 ||
                     kind == PSP2SGX_BC3 || kind == PSP2SGX_BC5 || kind == PSP2SGX_BC5_SNORM;
   const unsigned words = wide ? 4 : 2;
   nir_variable *pos = nir_variable_create(b->shader, nir_var_shader_in, glsl_vec4_type(),
                                           "pos");
   nir_variable *out = nir_variable_create(b->shader, nir_var_shader_out, glsl_uvec4_type(),
                                           "color");
   nir_def *w[4], *res;

   pos->data.location = VARYING_SLOT_POS;
   out->data.location = FRAG_RESULT_COLOR;
   BITSET_SET(b->shader->info.textures_used, 0);
   BITSET_SET(b->shader->info.textures_used_by_txf, 0);

   nir_def *p = nir_f2u32(b, nir_trim_vector(b, nir_load_var(b, pos), 2));
   nir_def *px = nir_channel(b, p, 0), *py = nir_channel(b, p, 1);
   nir_def *bx = nir_ushr_imm(b, px, 2), *by = nir_ushr_imm(b, py, 2);
   nir_def *tx = nir_iand_imm(b, px, 3), *ty = nir_iand_imm(b, py, 3);

   for (unsigned k = 0; k < words; k++)
      w[k] = block_word(b, bx, by, words, k, !bc);
   /* a BC block's texels row by row */
   nir_def *j = nir_iadd(b, nir_ishl_imm(b, ty, 2), tx);

   switch (kind) {
   case PSP2SGX_BC1_RGB:
   case PSP2SGX_BC1_RGBA:
   case PSP2SGX_BC2:
   case PSP2SGX_BC3: {
      nir_def *black;
      nir_def *rgb = bc_color(b, w[words - 2], w[words - 1], j, words == 2, &black);
      nir_def *a;

      if (kind == PSP2SGX_BC2) {
         nir_def *a4 = nir_iand_imm(b, nir_ushr(b, nir_bcsel(b, nir_ult_imm(b, j, 8), w[0], w[1]),
                                                nir_ishl_imm(b, nir_iand_imm(b, j, 7), 2)), 15);

         a = nir_imul_imm(b, a4, 17);
      } else if (kind == PSP2SGX_BC3) {
         a = bc_channel(b, w[0], w[1], j, false);
      } else {
         /* BC1's black: RGBA's transparent, RGB's opaque */
         a = kind == PSP2SGX_BC1_RGBA ? nir_bcsel(b, black, nir_imm_int(b, 0), nir_imm_int(b, 255))
                                      : nir_imm_int(b, 255);
      }
      res = nir_ior(b, nir_ior(b, nir_channel(b, rgb, 0),
                               nir_ishl_imm(b, nir_channel(b, rgb, 1), 8)),
                    nir_ior(b, nir_ishl_imm(b, nir_channel(b, rgb, 2), 16),
                            nir_ishl_imm(b, a, 24)));
      break;
   }
   case PSP2SGX_BC4:
   case PSP2SGX_BC4_SNORM:
   case PSP2SGX_BC5:
   case PSP2SGX_BC5_SNORM: {
      const bool snorm = kind == PSP2SGX_BC4_SNORM || kind == PSP2SGX_BC5_SNORM;

      res = bc_channel(b, w[0], w[1], j, snorm);
      if (wide)
         res = nir_ior(b, res, nir_ishl_imm(b, bc_channel(b, w[2], w[3], j, snorm), 8));
      break;
   }
   case PSP2SGX_ETC2_RGB8:
   case PSP2SGX_ETC2_RGB8A1:
   case PSP2SGX_ETC2_RGBA8: {
      const bool punch = kind == PSP2SGX_ETC2_RGB8A1;
      nir_def *transparent = NULL;
      nir_def *rgb = wide ? etc2_rgb(b, w[2], w[3], tx, ty, false, NULL)
                          : etc2_rgb(b, w[0], w[1], tx, ty, punch, &transparent);
      nir_def *a = wide ? eac(b, w[0], w[1], tx, ty, true, false) : nir_imm_int(b, 255);

      res = nir_ior(b, nir_ior(b, nir_channel(b, rgb, 0),
                               nir_ishl_imm(b, nir_channel(b, rgb, 1), 8)),
                    nir_ior(b, nir_ishl_imm(b, nir_channel(b, rgb, 2), 16),
                            nir_ishl_imm(b, a, 24)));
      if (transparent)
         res = nir_bcsel(b, transparent, nir_imm_int(b, 0), res);
      break;
   }
   default: {
      const bool snorm = kind == PSP2SGX_EAC_R11_SNORM || kind == PSP2SGX_EAC_RG11_SNORM;

      res = eac(b, w[0], w[1], tx, ty, false, snorm);
      if (wide)
         res = nir_ior(b, res, nir_ishl_imm(b, eac(b, w[2], w[3], tx, ty, false, snorm), 16));
      break;
   }
   }
   nir_store_var(b, out, nir_vec4(b, res, nir_imm_int(b, 0), nir_imm_int(b, 0),
                                  nir_imm_int(b, 0)), 0xf);
   nir_shader_gather_info(b->shader, nir_shader_get_entrypoint(b->shader));
   return b->shader;
}
