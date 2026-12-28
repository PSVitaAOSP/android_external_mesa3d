/*
 * Copyright © 2026 Willi Ye
 * SPDX-License-Identifier: MIT
 *
 * PDS program builder; see psp2sgx_pds.h.  The MOVS layout is the kernel's
 * (psp2sgx_pds.c, dual-licensed GPL-2.0 OR MIT): condition in bits 26..24,
 * source 1 select/index in bits 23 and 22..18, source 2 in bits 17 and
 * 16..12, the four output swizzles in bits 11..4 and the port in 3..0.
 * Words are placed in the order they are put; a pair starts on an even
 * word.
 */
#include <string.h>

#include "psp2sgx_pds.h"

void
pds_init(struct pds_builder *b)
{
   /* the words are read up to the lengths only (pds_write); clearing the whole builder
    * was a tenth of a draw's CPU time (DevKit vk20, gpubench and vkbench) */
   b->ds_len[0] = b->ds_len[1] = 0;
   b->code_len = 0;
   b->overflow = false;
}

unsigned
pds_word(struct pds_builder *b, unsigned bank, uint32_t value)
{
   unsigned n = b->ds_len[bank];

   if (n + 1 > PDS_MAX_DS) {
      b->overflow = true;
      return 0;
   }
   b->ds[bank][n] = value;
   b->ds_len[bank] = n + 1;
   return n;
}

unsigned
pds_pair(struct pds_builder *b, unsigned bank, uint32_t lo, uint32_t hi)
{
   unsigned n = (b->ds_len[bank] + 1) & ~1u;

   if (n + 2 > PDS_MAX_DS) {
      b->overflow = true;
      return 0;
   }
   if (n != b->ds_len[bank])
      b->ds[bank][n - 1] = 0;           /* the word skipped to align the pair */
   b->ds[bank][n] = lo;
   b->ds[bank][n + 1] = hi;
   b->ds_len[bank] = n + 2;
   return n / 2;
}

void
pds_emit(struct pds_builder *b, uint32_t instr)
{
   if (b->code_len >= PDS_MAX_CODE) {
      b->overflow = true;
      return;
   }
   b->code[b->code_len++] = instr;
}

uint32_t
pds_movs(unsigned dest, unsigned src1_sel, unsigned src1, unsigned src2_sel,
         unsigned src2, unsigned swiz0, unsigned swiz1, unsigned swiz2,
         unsigned swiz3)
{
   /* instruction class MOV (0) and type MOVS (0) are both zero */
   return PDS_CC_ALWAYS << 24 | (src1_sel & 1) << 23 | (src1 & 0x1f) << 18 |
          (src2_sel & 1) << 17 | (src2 & 0x1f) << 12 | (swiz0 & 3) << 10 |
          (swiz1 & 3) << 8 | (swiz2 & 3) << 6 | (swiz3 & 3) << 4 |
          (dest & 0xf);
}

unsigned
pds_units(const struct pds_builder *b)
{
   unsigned words = b->ds_len[0] > b->ds_len[1] ? b->ds_len[0] : b->ds_len[1];

   /* a unit holds a pair of each bank */
   return (words + 1) / 2;
}

unsigned
pds_size(const struct pds_builder *b)
{
   return pds_units(b) * PDS_UNIT_BYTES + b->code_len * 4;
}

void
pds_write(const struct pds_builder *b, void *dst)
{
   uint32_t *out = dst;
   unsigned units = pds_units(b);
   const unsigned len0 = b->ds_len[0], len1 = b->ds_len[1];

   /* each word once: the program is in the GPU's memory */
   for (unsigned u = 0; u < units; u++, out += 4) {
      unsigned n = u * 2;

      out[0] = n < len0 ? b->ds[0][n] : 0;
      out[1] = n + 1 < len0 ? b->ds[0][n + 1] : 0;
      out[2] = n < len1 ? b->ds[1][n] : 0;
      out[3] = n + 1 < len1 ? b->ds[1][n + 1] : 0;
   }
   const unsigned code_len = b->code_len;
   for (unsigned i = 0; i < code_len; i++)
      out[i] = b->code[i];
}
