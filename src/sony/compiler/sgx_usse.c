/*
 * Copyright © 2026 Willi Ye
 * SPDX-License-Identifier: MIT
 *
 * USSE instruction encoder; see sgx_usse.h.
 */
#include <string.h>

#include "sgx_usse.h"

const char *usse_error;

static bool
fail(const char *why)
{
   usse_error = why;
   return false;
}

/*
 * Field values by pattern letter.  A pattern is 64 characters, most
 * significant bit first: '0' and '1' are fixed bits, '-' is ignored (written
 * as 0) and a run of one letter is one field.
 */
struct fields {
   uint64_t v[128];
   bool set[128];
};

static void
put(struct fields *f, char letter, uint64_t value)
{
   f->v[(unsigned char)letter] = value;
   f->set[(unsigned char)letter] = true;
}

static bool
pack(uint64_t *out, const char *pattern, const struct fields *f)
{
   uint64_t word = 0;
   unsigned i = 0;

   if (strlen(pattern) != 64)
      return fail("usse: bad pattern");
   while (i < 64) {
      char c = pattern[i];
      unsigned j = i, width, shift;
      uint64_t value = 0;

      while (j < 64 && pattern[j] == c)
         j++;
      width = j - i;
      shift = 64 - j;
      if (c == '1') {
         value = (1ull << width) - 1;
      } else if (c != '0' && c != '-') {
         if (!f->set[(unsigned char)c])
            return fail("usse: field left unset");
         value = f->v[(unsigned char)c];
         if (width < 64 && (value >> width))
            return fail("usse: field value out of range");
      }
      word |= value << shift;
      i = j;
   }
   *out = word;
   return true;
}

/* Vita3K's decoder patterns */
#define PAT_V32NMAD "00001pppsrrydcbawwwwneeeemmoiittkkllffffffzzzzzzzggghhhhhhjjjjjj"
#define PAT_VCOMP   "00110pppsddyenr-aaaaobbccmmff-ttkk--ggggggg-------hhhhhhh---wwww"
#define PAT_VMOV    "00111pppstrydecbmmaanoooiwwwwkllffgghhhhjjjjjjqqqqqquuuuuuvvvvvv"
#define PAT_VPCK    "01000pppsnuydercaaaaffftttmmmmbbkkllgggggggoohiijjqqqqqqvwwwwwwx"
#define PAT_VTST    "01001pppsKoydrceavttiizzmhhhnnbbkkffgggggggwlluuuujjjjjjjqqqqqqq"
#define PAT_SMP     "11100pppsn-ymrceffaaddlltbbggkhhiijjoooooooqqqqqqquuuuuuuvvvvvvv"
#define PAT_LIMM    "11111100sn10deiiiiiipppmmmmm--tt----uuuuuuuvvvvvvvvvvvvvvvvvvvvv"

/*
 * SOP2, from the DDK's field definitions (sgxdefs.h EURASIA_USE0_* for the
 * low word, EURASIA_USE1_* the high; usedisasm.c DecodeSOP2Instruction) (b):
 *   high: 31..27 OP_SOP2 (16), 26..25 SPRED, 24 SOP2_CMOD1, 23 SKIPINV,
 *         22 INT_NOSCHED, 21..20 SOP2_ASEL1, 19 DBEXT, 18 END, 17 S1BEXT,
 *         16 S2BEXT, 15 SOP2_CMOD2, 14..12 INT_RCOUNT, 11 SOP2_AMOD1,
 *         10..9 SOP2_ASEL2, 8..6 SOP2_CSEL1, 5..3 SOP2_CSEL2, 2 SOP2_AMOD2,
 *         1..0 D1BANK;
 *   low:  31..30 S1BANK, 29..28 S2BANK, 27..21 DST, 20 SOP2_SRC1MOD,
 *         19..18 SOP2_COP, 17..16 SOP2_AOP, 15 SOP2_ASRC1MOD,
 *         14 SOP2_ADSTMOD, 13..7 SRC1, 6..0 SRC2.
 */
#define PAT_SOP2    "10000ppCsnAAdercDRRRMBBxxxyyyNttkkllgggggggmooaawzhhhhhhhjjjjjjj"

/* ---- operands ---- */

/* Destination bank code and extension bit */
static bool
dst_bank(struct usse_reg r, uint64_t *bank, uint64_t *ext)
{
   switch (r.bank) {
   case USSE_TEMP:
   case USSE_INTERNAL:
      *bank = 0; *ext = 0; return true;
   case USSE_OUT:
      *bank = 1; *ext = 0; return true;
   case USSE_PA:
      *bank = 2; *ext = 0; return true;
   case USSE_SA:
      *bank = 0; *ext = 1; return true;
   default:
      return fail("usse: no destination code for this bank");
   }
}

/* Source 1 and 2 bank code and extension bit */
static bool
src_bank(struct usse_reg r, uint64_t *bank, uint64_t *ext)
{
   switch (r.bank) {
   case USSE_TEMP:
   case USSE_INTERNAL:
      *bank = 0; *ext = 0; return true;
   case USSE_OUT:
      *bank = 1; *ext = 0; return true;
   case USSE_PA:
      *bank = 2; *ext = 0; return true;
   case USSE_SA:
      *bank = 3; *ext = 0; return true;
   case USSE_CONST:
      *bank = 1; *ext = 1; return true;
   default:
      return fail("usse: no source code for this bank");
   }
}

/* Source 0 bank code (the three-source forms) */
static bool
src0_bank(struct usse_reg r, uint64_t *bank, uint64_t *ext)
{
   switch (r.bank) {
   case USSE_TEMP:
   case USSE_INTERNAL:
      *bank = 0; *ext = 0; return true;
   case USSE_PA:
      *bank = 1; *ext = 0; return true;
   case USSE_OUT:
      *bank = 0; *ext = 1; return true;
   case USSE_SA:
      *bank = 1; *ext = 1; return true;
   default:
      return fail("usse: no source-0 code for this bank");
   }
}

/*
 * A register number in a field that addresses pairs; bits is the decoder's
 * register width (the field width plus one).  The internal registers sit at
 * the top of that range, the constants are not doubled.
 */
static bool
pair_num(struct usse_reg r, unsigned bits, uint64_t *num)
{
   unsigned limit = (1u << bits) - 8;

   switch (r.bank) {
   case USSE_INTERNAL:
      if (r.n > 2)
         return fail("usse: no such internal register");
      *num = (limit + 2 * r.n) >> 1;
      return true;
   case USSE_CONST:
      if (r.n >= (1u << (bits - 1)))
         return fail("usse: constant index out of range");
      *num = r.n;
      return true;
   default:
      if (r.n & 1)
         return fail("usse: odd register where a pair is addressed");
      if (r.n >= limit)
         return fail("usse: register out of range");
      *num = r.n >> 1;
      return true;
   }
}

/* A register number in a field that addresses single registers */
static bool
single_num(struct usse_reg r, unsigned bits, uint64_t *num)
{
   if (r.bank == USSE_INTERNAL) {
      if (r.n > 2)
         return fail("usse: no such internal register");
      *num = (1u << bits) - 4 + r.n;
      return true;
   }
   if (r.n >= (1u << bits) - 4)
      return fail("usse: register out of range");
   *num = r.n;
   return true;
}

/* Predicate codes: the vector forms number the negated ones differently */
static uint64_t
ext_vec_pred(enum usse_pred p)
{
   static const uint8_t code[] = { 0, 1, 2, 3, 4, 5 };
   return code[p];
}

static uint64_t
ext_pred(enum usse_pred p)
{
   static const uint8_t code[] = { 0, 1, 2, 3, 5, 6 };
   return code[p];
}

#define S(a, b, c, d) { USSE_##a, USSE_##b, USSE_##c, USSE_##d }
static const uint8_t vec4_std[16][4] = {
   S(X, X, X, X), S(Y, Y, Y, Y), S(Z, Z, Z, Z), S(W, W, W, W),
   S(X, Y, Z, W), S(Y, Z, W, W), S(X, Y, Z, Z), S(X, X, Y, Z),
   S(X, Y, X, Y), S(X, Y, W, Z), S(Z, X, Y, W), S(Z, W, Z, W),
   S(Y, Z, X, Z), S(X, X, Y, Y), S(X, Z, W, W), S(X, Y, Z, ONE),
};
#undef S

bool
usse_swizzle_std(const uint8_t swz[4], unsigned *index)
{
   for (unsigned i = 0; i < 16; i++) {
      if (!memcmp(vec4_std[i], swz, 4)) {
         *index = i;
         return true;
      }
   }
   return false;
}

struct usse_src
usse_scalar(struct usse_reg reg, uint8_t mod)
{
   struct usse_src s = { .reg = reg, .mod = mod };
   uint8_t chan = USSE_X;

   if (reg.bank != USSE_CONST && reg.bank != USSE_INTERNAL) {
      chan = reg.n & 1;
      s.reg.n &= ~1u;
   }
   memset(s.swz, chan, 4);
   return s;
}

struct usse_dst
usse_scalar_dst(struct usse_reg reg)
{
   struct usse_dst d = { .reg = reg, .mask = 1 };

   if (reg.bank != USSE_INTERNAL) {
      d.mask = 1u << (reg.n & 1);
      d.reg.n &= ~1u;
   }
   return d;
}

/* ---- instructions ---- */

bool
usse_vnmad(uint64_t *w, const struct usse_opts *o, enum usse_vop op,
           enum usse_pred pred, struct usse_dst dst,
           struct usse_src src1, struct usse_src src2)
{
   struct fields f = { .v = { 0 } };
   uint64_t db, dx, b1, x1, b2, x2, dn, n1, n2, sw1;
   unsigned sw2;

   if (!dst_bank(dst.reg, &db, &dx) || !src_bank(src1.reg, &b1, &x1) ||
       !src_bank(src2.reg, &b2, &x2) || !pair_num(dst.reg, 7, &dn) ||
       !pair_num(src1.reg, 7, &n1) || !pair_num(src2.reg, 7, &n2))
      return false;
   if (src2.mod & USSE_MOD_NEG)
      return fail("usse: the second source cannot be negated");
   if (!usse_swizzle_std(src2.swz, &sw2))
      return fail("usse: second-source swizzle outside the standard table");
   if (!dst.mask || dst.mask > 0xf)
      return fail("usse: bad write mask");
   sw1 = (uint64_t)src1.swz[0] | (uint64_t)src1.swz[1] << 3 |
         (uint64_t)src1.swz[2] << 6 | (uint64_t)src1.swz[3] << 9;

   put(&f, 'p', ext_vec_pred(pred));
   put(&f, 's', o->skipinv);
   put(&f, 'r', (sw1 >> 10) & 3);
   put(&f, 'y', 0);
   put(&f, 'd', dx);
   put(&f, 'c', (sw1 >> 9) & 1);
   put(&f, 'b', x1);
   put(&f, 'a', x2);
   put(&f, 'w', sw2);
   put(&f, 'n', 0);
   put(&f, 'e', dst.mask);
   put(&f, 'm', src1.mod);
   put(&f, 'o', (src2.mod & USSE_MOD_ABS) ? 1 : 0);
   put(&f, 'i', (sw1 >> 7) & 3);
   put(&f, 't', db);
   put(&f, 'k', b1);
   put(&f, 'l', b2);
   put(&f, 'f', dn);
   put(&f, 'z', sw1 & 0x7f);
   put(&f, 'g', op);
   put(&f, 'h', n1);
   put(&f, 'j', n2);
   return pack(w, PAT_V32NMAD, &f);
}

bool
usse_vcomp(uint64_t *w, const struct usse_opts *o, enum usse_cop op,
           enum usse_pred pred, struct usse_dst dst,
           struct usse_src src, unsigned comp)
{
   struct fields f = { .v = { 0 } };
   uint64_t db, dx, sb, sx, dn, sn;

   if (!dst_bank(dst.reg, &db, &dx) || !src_bank(src.reg, &sb, &sx) ||
       !pair_num(dst.reg, 8, &dn) || !pair_num(src.reg, 8, &sn))
      return false;
   if (comp > 3 || !dst.mask || dst.mask > 0xf)
      return fail("usse: bad component or mask");

   put(&f, 'p', ext_pred(pred));
   put(&f, 's', o->skipinv);
   put(&f, 'd', 0);
   put(&f, 'y', 0);
   put(&f, 'e', dx);
   put(&f, 'n', 0);
   put(&f, 'r', sx);
   put(&f, 'a', 0);
   put(&f, 'o', 0);
   put(&f, 'b', op);
   put(&f, 'c', 0);
   put(&f, 'm', src.mod);
   put(&f, 'f', comp);
   put(&f, 't', db);
   put(&f, 'k', sb);
   put(&f, 'g', dn);
   put(&f, 'h', sn);
   put(&f, 'w', dst.mask);
   return pack(w, PAT_VCOMP, &f);
}

bool
usse_vmov(uint64_t *w, const struct usse_opts *o, enum usse_pred pred,
          struct usse_dst dst, struct usse_src src)
{
   struct fields f = { .v = { 0 } };
   uint64_t db, dx, sb, sx, dn, sn;
   unsigned sw;

   if (!dst_bank(dst.reg, &db, &dx) || !src_bank(src.reg, &sb, &sx) ||
       !pair_num(dst.reg, 7, &dn) || !pair_num(src.reg, 7, &sn))
      return false;
   if (src.mod)
      return fail("usse: a move has no source modifier");
   if (!usse_swizzle_std(src.swz, &sw))
      return fail("usse: move swizzle outside the standard table");
   if (!dst.mask || dst.mask > 0xf)
      return fail("usse: bad write mask");

   put(&f, 'p', ext_pred(pred));
   put(&f, 's', o->skipinv);
   put(&f, 't', 0);
   put(&f, 'r', 0);
   put(&f, 'y', 0);
   put(&f, 'd', dx);
   put(&f, 'e', 0);
   put(&f, 'c', sx);
   put(&f, 'b', 0);
   put(&f, 'm', 0);             /* plain move */
   put(&f, 'a', 0);
   put(&f, 'n', 0);
   put(&f, 'o', 5);             /* f32 */
   put(&f, 'i', 0);
   put(&f, 'w', sw);
   put(&f, 'k', 0);
   put(&f, 'l', db);
   put(&f, 'f', sb);
   put(&f, 'g', 0);
   put(&f, 'h', dst.mask);
   put(&f, 'j', dn);
   put(&f, 'q', 0);
   put(&f, 'u', sn);
   put(&f, 'v', 0);
   return pack(w, PAT_VMOV, &f);
}

bool
usse_vmovc(uint64_t *w, const struct usse_opts *o, struct usse_dst dst,
           struct usse_src src0, struct usse_src src1, struct usse_src src2)
{
   struct fields f = { .v = { 0 } };
   uint64_t db, dx, b0, x0, b1, x1, b2, x2, dn, n0, n1, n2;
   unsigned sw;

   if (!dst_bank(dst.reg, &db, &dx) || !src0_bank(src0.reg, &b0, &x0) ||
       !src_bank(src1.reg, &b1, &x1) || !src_bank(src2.reg, &b2, &x2) ||
       !pair_num(dst.reg, 7, &dn) || !pair_num(src0.reg, 7, &n0) ||
       !pair_num(src1.reg, 7, &n1) || !pair_num(src2.reg, 7, &n2))
      return false;
   if (src0.mod || src1.mod || src2.mod)
      return fail("usse: a move has no source modifier");
   if (!usse_swizzle_std(src0.swz, &sw))
      return fail("usse: move swizzle outside the standard table");
   if (!dst.mask || dst.mask > 0xf)
      return fail("usse: bad write mask");

   put(&f, 'p', 0);
   put(&f, 's', o->skipinv);
   put(&f, 't', 0);
   put(&f, 'r', 0);
   put(&f, 'y', 0);
   put(&f, 'd', dx);
   put(&f, 'e', x0);
   put(&f, 'c', x1);
   put(&f, 'b', x2);
   put(&f, 'm', 1);             /* conditional */
   put(&f, 'a', 0);
   put(&f, 'n', 0);
   put(&f, 'o', 5);             /* f32 */
   put(&f, 'i', 1);             /* test: src0 != 0 */
   put(&f, 'w', sw);
   put(&f, 'k', b0);
   put(&f, 'l', db);
   put(&f, 'f', b1);
   put(&f, 'g', b2);
   put(&f, 'h', dst.mask);
   put(&f, 'j', dn);
   put(&f, 'q', n0);
   put(&f, 'u', n1);
   put(&f, 'v', n2);
   return pack(w, PAT_VMOV, &f);
}

bool
usse_vtst(uint64_t *w, const struct usse_opts *o, enum usse_cond cond,
          enum usse_pred pred, unsigned pdst, struct usse_src src1,
          unsigned chan, struct usse_src src2, bool src2_x)
{
   /*
    * The test subtracts src2 from src1 and tests the difference: the sign
    * (2 positive, 1 negative, 0 either), the zero flag (1 zero, 2 non-zero,
    * 0 either) and whether both must hold (1) or either (0).
    */
   static const uint8_t test[][3] = {
      [USSE_COND_GT] = { 2, 2, 1 },
      [USSE_COND_GE] = { 2, 1, 0 },
      [USSE_COND_LT] = { 1, 2, 1 },
      [USSE_COND_LE] = { 1, 1, 0 },
      [USSE_COND_EQ] = { 0, 1, 1 },
      [USSE_COND_NE] = { 0, 2, 1 },
   };
   struct fields f = { .v = { 0 } };
   uint64_t b1, x1, b2, x2, n1, n2;

   if (!src_bank(src1.reg, &b1, &x1) || !src_bank(src2.reg, &b2, &x2) ||
       !pair_num(src1.reg, 8, &n1) || !pair_num(src2.reg, 8, &n2))
      return false;
   if (pdst > 3 || chan > 3 || cond > USSE_COND_NE)
      return fail("usse: bad test operands");
   if ((src1.mod & USSE_MOD_ABS) || src2.mod)
      return fail("usse: a test negates its first source only");

   put(&f, 'p', ext_pred(pred));
   put(&f, 's', o->skipinv);
   put(&f, 'K', 0);
   put(&f, 'o', 0);
   put(&f, 'y', 0);
   put(&f, 'd', 1);
   put(&f, 'r', (src1.mod & USSE_MOD_NEG) ? 1 : 0);
   put(&f, 'c', x1);
   put(&f, 'e', x2);
   put(&f, 'a', 1);
   put(&f, 'v', src2_x);
   put(&f, 't', 0);
   put(&f, 'i', test[cond][0]);
   put(&f, 'z', test[cond][1]);
   put(&f, 'm', test[cond][2]);
   put(&f, 'h', chan);
   put(&f, 'n', pdst);
   put(&f, 'b', 1);
   put(&f, 'k', b1);
   put(&f, 'f', b2);
   put(&f, 'g', 0);
   put(&f, 'w', 0);
   put(&f, 'l', 0);
   put(&f, 'u', 14);            /* f32 subtract */
   put(&f, 'j', n1);
   put(&f, 'q', n2);
   return pack(w, PAT_VTST, &f);
}

bool
usse_smp2d(uint64_t *w, struct usse_reg dst, struct usse_reg coord,
           unsigned sampler_sa, unsigned drc)
{
   struct fields f = { .v = { 0 } };
   uint64_t cb, cx, cn;

   if (!src0_bank(coord, &cb, &cx) || !pair_num(coord, 8, &cn))
      return false;
   if (dst.bank != USSE_TEMP && dst.bank != USSE_PA)
      return fail("usse: a texture read lands in a temporary or a primary attribute");
   if (dst.n > 127 - 3 || (sampler_sa & 1) || sampler_sa > 254)
      return fail("usse: bad sample operands");
   /*
    * An F16 or F32 result starts on a 64-bit boundary (DDK usp_sample.c;
    * the field is not doubled, so an odd register would encode), and
    * there are two data-return counters (sgxdefs.h): usse_quirks.md, SMP.
    */
   if (dst.n & 1)
      return fail("usse: an f32 sample result starts on an even register");
   if (drc > 1)
      return fail("usse: there are two data-return counters");

   put(&f, 'p', 0);
   put(&f, 's', 0);
   put(&f, 'n', 0);
   put(&f, 'y', 0);
   put(&f, 'm', 0);
   put(&f, 'r', cx);
   put(&f, 'c', 0);
   put(&f, 'e', 1);             /* no LOD operand */
   put(&f, 'f', 3);             /* results as f32 */
   put(&f, 'a', 0);
   put(&f, 'd', 1);             /* 2D */
   put(&f, 'l', 0);             /* the hardware's own level */
   put(&f, 't', dst.bank == USSE_PA);
   put(&f, 'b', 0);
   put(&f, 'g', 0);             /* f32 coordinates */
   put(&f, 'k', cb);
   put(&f, 'h', drc);
   put(&f, 'i', 3);             /* state words in the secondary attributes */
   put(&f, 'j', 2);
   put(&f, 'o', dst.n);
   put(&f, 'q', cn);
   put(&f, 'u', sampler_sa >> 1);
   put(&f, 'v', 0);
   return pack(w, PAT_SMP, &f);
}

bool
usse_vpck4(uint64_t *w, const struct usse_opts *o, enum usse_fmt fmt,
           bool scale, struct usse_dst dst, struct usse_reg lo,
           struct usse_reg hi)
{
   struct fields f = { .v = { 0 } };
   uint64_t db, dx, lb, lx, hb = 2, hx = 1, dn, ln, hn = 0;

   if (!dst_bank(dst.reg, &db, &dx) || !src_bank(lo, &lb, &lx) ||
       !single_num(dst.reg, 7, &dn) || !pair_num(lo, 7, &ln))
      return false;
   if (lo.bank != USSE_INTERNAL &&
       (!src_bank(hi, &hb, &hx) || !pair_num(hi, 7, &hn)))
      return false;
   if (fmt != USSE_FMT_F32 && fmt != USSE_FMT_F16 && fmt != USSE_FMT_U8)
      return fail("usse: pack format not supported");
   if (!dst.mask || dst.mask > 0xf)
      return fail("usse: bad write mask");

   put(&f, 'p', 0);
   put(&f, 's', o->skipinv);
   put(&f, 'n', 0);
   put(&f, 'u', 0);
   put(&f, 'y', 0);
   put(&f, 'd', dx);
   put(&f, 'e', 0);
   put(&f, 'r', lx);
   put(&f, 'c', hx);
   put(&f, 'a', 0);
   put(&f, 'f', USSE_FMT_F32);
   put(&f, 't', fmt);
   put(&f, 'm', dst.mask);
   put(&f, 'b', db);
   put(&f, 'k', lb);
   put(&f, 'l', hb);
   put(&f, 'g', dn);
   put(&f, 'o', 3);             /* lanes x y z w */
   put(&f, 'h', scale);
   put(&f, 'i', 1);
   put(&f, 'j', 2);
   put(&f, 'q', ln);
   put(&f, 'v', 0);
   put(&f, 'w', hn);
   put(&f, 'x', 0);
   return pack(w, PAT_VPCK, &f);
}

bool
usse_vunpck_u8(uint64_t *w, const struct usse_opts *o, struct usse_reg dst,
               struct usse_reg src, unsigned byte)
{
   struct fields f = { .v = { 0 } };
   uint64_t db, dx, sb, sx, dn, sn;

   if (!dst_bank(dst, &db, &dx) || !src_bank(src, &sb, &sx) ||
       !single_num(dst, 7, &dn) || !single_num(src, 7, &sn))
      return false;
   if (dst.n > 127 - 1 || (dst.n & 1) || (byte != 0 && byte != 2) ||
       src.bank == USSE_INTERNAL || src.bank == USSE_CONST)
      return fail("usse: bad unpack operands");

   put(&f, 'p', 0);
   put(&f, 's', o->skipinv);
   put(&f, 'n', 0);
   put(&f, 'u', 0);
   put(&f, 'y', 0);
   put(&f, 'd', dx);
   put(&f, 'e', 0);
   put(&f, 'r', sx);
   put(&f, 'c', sx);
   put(&f, 'a', 0);
   put(&f, 'f', USSE_FMT_U8);
   put(&f, 't', USSE_FMT_F32);
   put(&f, 'm', 0x3);           /* x and y */
   put(&f, 'b', db);
   put(&f, 'k', sb);
   put(&f, 'l', sb);
   put(&f, 'g', dn);
   /* byte selects: lane x in lo bits 1..0 (the low bit of 'w' is its bit
    * 1, 'x' its bit 0), lane y 'i'; z and w are not written */
   put(&f, 'o', 3);
   put(&f, 'h', 1);             /* normalised */
   put(&f, 'i', byte + 1);
   put(&f, 'j', 2);
   /* an integer source is a single register: its number's low bit is 'v' */
   put(&f, 'q', sn >> 1);
   put(&f, 'v', sn & 1);
   put(&f, 'w', byte >> 1);
   put(&f, 'x', byte & 1);
   return pack(w, PAT_VPCK, &f);
}

/*
 * Framebuffer blending as the DDK's GLES2 driver encodes it
 * (opengles2/use.c EncodeTwoSourceBlend) (b).  The tables are indexed by
 * enum usse_blend_factor, the GLES2_BLENDFACTOR_* numbering.
 */

/* aui32SOP2FlipSel: the factor that reads the other operand, for reverse
 * subtract, which swaps the two sources (b) */
static const uint8_t blend_flip[16] = {
   [USSE_BF_ZERO] = USSE_BF_ZERO,
   [USSE_BF_ONE] = USSE_BF_ONE,
   [USSE_BF_SRC_COLOR] = USSE_BF_DST_COLOR,
   [USSE_BF_INV_SRC_COLOR] = USSE_BF_INV_DST_COLOR,
   [USSE_BF_SRC_ALPHA] = USSE_BF_DST_ALPHA,
   [USSE_BF_INV_SRC_ALPHA] = USSE_BF_INV_DST_ALPHA,
   [USSE_BF_DST_ALPHA] = USSE_BF_SRC_ALPHA,
   [USSE_BF_INV_DST_ALPHA] = USSE_BF_INV_SRC_ALPHA,
   [USSE_BF_DST_COLOR] = USSE_BF_SRC_COLOR,
   [USSE_BF_INV_DST_COLOR] = USSE_BF_INV_SRC_COLOR,
   [USSE_BF_SRC_ALPHA_SAT] = USSE_BF_DST_ALPHA_SAT,
   [USSE_BF_CONST_COLOR] = USSE_BF_CONST_COLOR,
   [USSE_BF_INV_CONST_COLOR] = USSE_BF_INV_CONST_COLOR,
   [USSE_BF_CONST_ALPHA] = USSE_BF_CONST_ALPHA,
   [USSE_BF_INV_CONST_ALPHA] = USSE_BF_INV_CONST_ALPHA,
   [USSE_BF_DST_ALPHA_SAT] = USSE_BF_SRC_ALPHA_SAT,
};

/*
 * aui32SOP2ColSrc1Sel and aui32SOP2ColSrc2Sel: the colour selector and its
 * complement bit (b).  The two tables hold the same values, and CSEL1 and
 * CSEL2 number the selectors 0..5 alike (EURASIA_USE1_SOP2_CSEL1_* and
 * CSEL2_*: ZERO 0, SRC1 1, SRC2 2, SRC1ALPHA 3, SRC2ALPHA 4,
 * MINSRC1A1MSRC2A 5), so one table serves both.  ONE is a complemented
 * ZERO.  Source 1 is the shader's colour and source 2 the target's.  The
 * constant factors have no selector: the DDK writes ZERO for them and takes
 * EncodeThreeSourceBlend instead; here they are refused (0xff).
 */
static const uint8_t blend_csel[16][2] = {
   [USSE_BF_ZERO] = { 0, 0 },
   [USSE_BF_ONE] = { 0, 1 },
   [USSE_BF_SRC_COLOR] = { 1, 0 },
   [USSE_BF_INV_SRC_COLOR] = { 1, 1 },
   [USSE_BF_SRC_ALPHA] = { 3, 0 },
   [USSE_BF_INV_SRC_ALPHA] = { 3, 1 },
   [USSE_BF_DST_ALPHA] = { 4, 0 },
   [USSE_BF_INV_DST_ALPHA] = { 4, 1 },
   [USSE_BF_DST_COLOR] = { 2, 0 },
   [USSE_BF_INV_DST_COLOR] = { 2, 1 },
   [USSE_BF_SRC_ALPHA_SAT] = { 5, 0 },
   [USSE_BF_CONST_COLOR] = { 0xff, 0 },
   [USSE_BF_INV_CONST_COLOR] = { 0xff, 0 },
   [USSE_BF_CONST_ALPHA] = { 0xff, 0 },
   [USSE_BF_INV_CONST_ALPHA] = { 0xff, 0 },
   [USSE_BF_DST_ALPHA_SAT] = { 5, 1 },
};

/*
 * aui32SOP2AlphaSrc1Sel and aui32SOP2AlphaSrc2Sel, likewise one table
 * (EURASIA_USE1_SOP2_ASEL1_* and ASEL2_*: ZERO 0, SRC1ALPHA 1,
 * SRC2ALPHA 2) (b).  A colour factor reads its operand's alpha on the alpha
 * channel; the saturate factors are ONE there.
 */
static const uint8_t blend_asel[16][2] = {
   [USSE_BF_ZERO] = { 0, 0 },
   [USSE_BF_ONE] = { 0, 1 },
   [USSE_BF_SRC_COLOR] = { 1, 0 },
   [USSE_BF_INV_SRC_COLOR] = { 1, 1 },
   [USSE_BF_SRC_ALPHA] = { 1, 0 },
   [USSE_BF_INV_SRC_ALPHA] = { 1, 1 },
   [USSE_BF_DST_ALPHA] = { 2, 0 },
   [USSE_BF_INV_DST_ALPHA] = { 2, 1 },
   [USSE_BF_DST_COLOR] = { 2, 0 },
   [USSE_BF_INV_DST_COLOR] = { 2, 1 },
   [USSE_BF_SRC_ALPHA_SAT] = { 0, 1 },
   [USSE_BF_CONST_COLOR] = { 0xff, 0 },
   [USSE_BF_INV_CONST_COLOR] = { 0xff, 0 },
   [USSE_BF_CONST_ALPHA] = { 0xff, 0 },
   [USSE_BF_INV_CONST_ALPHA] = { 0xff, 0 },
   [USSE_BF_DST_ALPHA_SAT] = { 0, 1 },
};

/* aui32SOP2ColBlendOp and aui32SOP2AlphaBlendOp: EURASIA_USE0_SOP2_COP_ADD
 * and AOP_ADD 0, SUB 1; reverse subtract is SUB on swapped sources (b) */
static const uint8_t blend_op[4] = {
   [USSE_BEQ_NONE] = 0,
   [USSE_BEQ_ADD] = 0,
   [USSE_BEQ_SUB] = 1,
   [USSE_BEQ_REVSUB] = 1,
};

bool
usse_sop2_blend(uint64_t *w, const struct usse_blend *b, struct usse_reg src,
                struct usse_reg dest_color, struct usse_reg dst, bool end)
{
   struct fields f = { .v = { 0 } };
   unsigned cs = b->col_src, cd = b->col_dst;
   unsigned as = b->alpha_src, ad = b->alpha_dst;
   struct usse_reg s1 = src, s2 = dest_color;
   uint64_t db, dx, b1, x1, b2, x2, dn, n1, n2;
   bool neg_alpha = false;

   if (b->col_eq < USSE_BEQ_ADD || b->col_eq > USSE_BEQ_REVSUB ||
       b->alpha_eq < USSE_BEQ_ADD || b->alpha_eq > USSE_BEQ_REVSUB ||
       cs > 15 || cd > 15 || as > 15 || ad > 15)
      return fail("usse: blend equation or factor out of range");

   /* "Reverse source and dest arguments for reverse subtract B-A since HW
    * only does A-B" (b) */
   if (b->col_eq == USSE_BEQ_REVSUB) {
      unsigned t;

      t = cs; cs = blend_flip[cd]; cd = blend_flip[t];
      t = as; as = blend_flip[ad]; ad = blend_flip[t];
      s1 = dest_color;
      s2 = src;
      /* -(B-A) = A-B (b) */
      neg_alpha = b->alpha_eq == USSE_BEQ_SUB;
   } else if (b->alpha_eq == USSE_BEQ_REVSUB) {
      /* -(A-B) = B-A (b) */
      neg_alpha = true;
   }
   if (blend_csel[cs][0] == 0xff || blend_csel[cd][0] == 0xff ||
       blend_asel[as][0] == 0xff || blend_asel[ad][0] == 0xff)
      return fail("usse: a constant blend factor has no SOP2 selector");

   if (!dst_bank(dst, &db, &dx) || !src_bank(s1, &b1, &x1) ||
       !src_bank(s2, &b2, &x2) || !single_num(dst, 7, &dn) ||
       !single_num(s1, 7, &n1) || !single_num(s2, 7, &n2))
      return false;
   if (dst.bank == USSE_INTERNAL || s1.bank == USSE_INTERNAL ||
       s2.bank == USSE_INTERNAL || s1.bank == USSE_CONST ||
       s2.bank == USSE_CONST || dx)
      return fail("usse: SOP2 takes unified-store operands");

   put(&f, 'p', 0);                     /* SPRED_ALWAYS */
   put(&f, 's', 1);                     /* SKIPINV, as the DDK (b) */
   put(&f, 'n', 0);
   put(&f, 'd', 0);
   put(&f, 'e', end);                   /* EURASIA_USE1_END (b) */
   put(&f, 'r', x1);
   put(&f, 'c', x2);
   put(&f, 'R', 0);                     /* no repeat */
   put(&f, 'x', blend_csel[cs][0]);
   put(&f, 'C', blend_csel[cs][1]);
   put(&f, 'y', blend_csel[cd][0]);
   put(&f, 'D', blend_csel[cd][1]);
   put(&f, 'A', blend_asel[as][0]);
   put(&f, 'M', blend_asel[as][1]);
   put(&f, 'B', blend_asel[ad][0]);
   put(&f, 'N', blend_asel[ad][1]);
   put(&f, 't', db);
   put(&f, 'k', b1);
   put(&f, 'l', b2);
   put(&f, 'g', dn);
   put(&f, 'm', 0);                     /* SRC1MOD_NONE */
   put(&f, 'o', blend_op[b->col_eq]);
   put(&f, 'a', blend_op[b->alpha_eq]);
   put(&f, 'w', 0);                     /* ASRC1MOD_NONE */
   put(&f, 'z', neg_alpha);             /* ADSTMOD_NEGATE */
   put(&f, 'h', n1);
   put(&f, 'j', n2);
   return pack(w, PAT_SOP2, &f);
}

bool
usse_limm(uint64_t *w, struct usse_reg dst, uint32_t value)
{
   struct fields f = { .v = { 0 } };
   uint64_t db, dx, dn;

   if (!dst_bank(dst, &db, &dx) || !single_num(dst, 7, &dn))
      return false;
   put(&f, 's', 0);
   put(&f, 'n', 0);
   put(&f, 'd', dx);
   put(&f, 'e', 0);
   put(&f, 'i', (value >> 26) & 0x3f);
   put(&f, 'p', 0);
   put(&f, 'm', (value >> 21) & 0x1f);
   put(&f, 't', db);
   put(&f, 'u', dn);
   put(&f, 'v', value & 0x1fffff);
   return pack(w, PAT_LIMM, &f);
}

uint64_t usse_phas_last(void) { return 0xfa44070000000000ull; }
uint64_t usse_phas_next(void) { return 0xfa44010000000000ull; }
uint64_t usse_nop(void) { return 0xf800094000000000ull; }
uint64_t usse_nop_end(void) { return 0xf804014000000000ull; }
uint64_t usse_end_vertex(void) { return 0xfb275000a0200000ull; }

uint64_t
usse_wdf(unsigned drc)
{
   return 0xf920000000000000ull | (uint64_t)(drc & 3) << 32;
}

bool
usse_kill_unless_p1(uint64_t *w, unsigned ctl_sa)
{
   if (ctl_sa > 127)
      return fail("usse: kill control word out of reach");
   /* The visibility test's two source numbers, both the control word */
   *w = 0xf9300406f0000000ull | (uint64_t)ctl_sa << 7 | ctl_sa;
   return true;
}
