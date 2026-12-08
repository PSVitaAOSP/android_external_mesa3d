/*
 * Copyright © 2026 Willi Ye
 * SPDX-License-Identifier: MIT
 *
 * PDS programs.  A PDS program in GPU memory is its data segment followed by
 * its code; the data segment is made of 16-byte units, each two words of
 * DS0 followed by two words of DS1 (so DS0 word n is at byte
 * (n / 2) * 16 + (n % 2) * 4 and DS1 word n eight bytes further).  Code is
 * 32-bit instructions.  The instruction layouts are the kernel's
 * (drivers/gpu/drm/psp2sgx/psp2sgx_pds.c, whose words match Sony's
 * gpuinit_es4 programs) plus the draw forms the Vita emulator's tools/gpu_draw.py
 * decodes from captured Sony draws.
 *
 * The builder keeps DS0 and DS1 apart and lays them out at the end, so a
 * program is written as "put these words, then emit these instructions".
 */
#ifndef PSP2SGX_PDS_H
#define PSP2SGX_PDS_H

#include <stdbool.h>
#include <stdint.h>

/* MOVS destinations (the DOUT* ports) */
#define PDS_DOUTI       2       /* iterator words */
#define PDS_DOUTD       3       /* DMA into attributes */
#define PDS_DOUTT       4       /* texture state */
#define PDS_DOUTU       5       /* start the USSE task */
#define PDS_DOUTA       6       /* one word into an attribute */

/* MOVS sources: a DS word pair (bank 0 for source 1, bank 1 for source 2)
 * or an input register */
#define PDS_SRC_DS      0
#define PDS_SRC_REG     1
#define PDS_IR0         0
#define PDS_IR1         1

/* swizzle selectors: which 32-bit half of which source an output word is */
#define PDS_S1L         0
#define PDS_S1H         1
#define PDS_S2L         2
#define PDS_S2H         3

/* conditions (bits 26..24) */
#define PDS_CC_P0       0
#define PDS_CC_IF0      3       /* input flag 0 */
#define PDS_CC_IF1      4
#define PDS_CC_ALWAYS   7

#define PDS_HALT        0xaf000000u
#define PDS_UNIT_BYTES  16
#define PDS_MAX_DS      64      /* words per bank */
#define PDS_MAX_CODE    64

struct pds_builder {
   uint32_t ds[2][PDS_MAX_DS];
   unsigned ds_len[2];          /* words used, rounded to pairs by put */
   uint32_t code[PDS_MAX_CODE];
   unsigned code_len;
   bool overflow;
};

void pds_init(struct pds_builder *b);
/* Places one word in DS bank `bank` and returns its word index */
unsigned pds_word(struct pds_builder *b, unsigned bank, uint32_t value);
/* Places a pair of words in DS bank `bank` and returns its pair index */
unsigned pds_pair(struct pds_builder *b, unsigned bank, uint32_t lo,
                  uint32_t hi);
void pds_emit(struct pds_builder *b, uint32_t instr);
uint32_t pds_movs(unsigned dest, unsigned src1_sel, unsigned src1,
                  unsigned src2_sel, unsigned src2, unsigned swiz0,
                  unsigned swiz1, unsigned swiz2, unsigned swiz3);
/* The instruction with its condition replaced by `cc` */
static inline uint32_t
pds_cc(uint32_t instr, unsigned cc)
{
   return (instr & ~(7u << 24)) | (cc & 7) << 24;
}

/* MOVSA: a MOVS whose first output word is S1L + S2L (type 5); the vertex
 * fetch's "address + index * stride" (DDK generator: 0x2f0191a3) */
static inline uint32_t
pds_movsa(uint32_t movs)
{
   return movs | 5u << 27;
}

/*
 * MUL (class ARITH, type 4): a 16x16-bit product into a DS word.  Source 1
 * is an input register halfword (IR0L = 0) when src1_reg, else a DS0
 * halfword; source 2 a DS1 halfword; the product goes to DS1 word `dest`
 * when dest_ds1, else DS0.  The DDK's vertex program uses
 * "ds1[50] = IR0L * ds1.h0" (0x67800072); the other selector values are
 * inferred from that one word.
 */
static inline uint32_t
pds_mul(bool src1_reg, unsigned src1, unsigned src2_halfword, bool dest_ds1,
        unsigned dest)
{
   return 1u << 30 | 4u << 27 | PDS_CC_ALWAYS << 24 |
          (src1_reg ? 1u : 0) << 23 | (src1 & 0x7f) << 16 |
          (src2_halfword & 0x7f) << 8 | (dest_ds1 ? 1u : 0) << 6 |
          (dest & 0x3f);
}

/*
 * SHL (class LOGIC, type 6): a DS word shifted left by 0-63 into a DS word;
 * the source is DS1 when src_ds1, else DS0.  libgxm's 32-bit index fetch
 * uses "ds0[48] = ds0[48] << 16" (0xf7301030).
 */
static inline uint32_t
pds_shl(bool src_ds1, unsigned src, unsigned shift, bool dest_ds1, unsigned dest)
{
   return 3u << 30 | 6u << 27 | PDS_CC_ALWAYS << 24 |
          (src_ds1 ? 1u : 0) << 22 | (src & 0x3f) << 16 | (shift & 0x3f) << 8 |
          (dest_ds1 ? 1u : 0) << 6 | (dest & 0x3f);
}

/*
 * ADD (class ARITH, type 0): DS0 word src1 + DS1 word src2 into a DS word
 * (the SGX543's extended source 2 field, bits 14:9).  libgxm's 32-bit index
 * fetch uses "ds1[48] = ds0[48] + ds1[48]" (0x47606070).
 */
static inline uint32_t
pds_add(unsigned src1, unsigned src2, bool dest_ds1, unsigned dest)
{
   return 1u << 30 | PDS_CC_ALWAYS << 24 | (src1 & 0x3f) << 17 |
          (src2 & 0x3f) << 9 | (dest_ds1 ? 1u : 0) << 6 | (dest & 0x3f);
}

/*
 * The MOVS forms the DDK's generators emit (the words in the comments);
 * pair indices are DS0 pairs for source 1 and DS1 pairs for source 2.
 * The unused source 2 of the one-pair forms is pair 24, as the DDK's.
 */
/* DOUTD/DOUTA of DS0 pair `pair` (0x07018113 / 0x070181a6) */
static inline uint32_t
pds_doutd(unsigned pair)
{
   return pds_movs(PDS_DOUTD, PDS_SRC_DS, pair, PDS_SRC_DS, 24,
                   PDS_S1L, PDS_S1H, PDS_S1L, PDS_S1H);
}

static inline uint32_t
pds_douta(unsigned pair)
{
   return pds_movs(PDS_DOUTA, PDS_SRC_DS, pair, PDS_SRC_DS, 24,
                   PDS_S1L, PDS_S1H, PDS_S2L, PDS_S2L);
}

/* DOUTU of words 0/1 in DS0 pair `pair` and word 2 in DS1 word
 * `word2` (0x070401a5 with word 2 at DS1 word 0; 0x030801f5 with IF0 and
 * word 2 at DS1 word 1) */
static inline uint32_t
pds_doutu(unsigned pair, unsigned word2)
{
   return pds_movs(PDS_DOUTU, PDS_SRC_DS, pair, PDS_SRC_DS, word2 / 2,
                   PDS_S1L, PDS_S1H, word2 & 1 ? PDS_S2H : PDS_S2L,
                   word2 & 1 ? PDS_S2H : PDS_S2L);
}

/* A one-word output (DOUTI) of DS `bank` word `word` (DDK: 0x07040c02 for
 * DS1 word 1, 0x07041102 for DS0 word 2) */
static inline uint32_t
pds_out1(unsigned dest, unsigned bank, unsigned word)
{
   if (bank == 0)
      return pds_movs(dest, PDS_SRC_DS, word / 2, PDS_SRC_DS, word / 2,
                      word & 1 ? PDS_S1H : PDS_S1L, PDS_S1H, PDS_S1L,
                      PDS_S1L);
   return pds_movs(dest, PDS_SRC_DS, 1, PDS_SRC_DS, word / 2,
                   word & 1 ? PDS_S2H : PDS_S2L, PDS_S1L, PDS_S1L, PDS_S1L);
}

/* A DOUTI of DS `bank` word `word` whose USE iterator writes `itr_words`
 * words. DOUTI outputs one word, so the MOVS's last two swizzle fields
 * are TAGSIZE (7..6) and ITRSIZE (5..4) instead, each one less than the
 * words (pdsdisasm.c:635-636); a 4D F32 iterator is four words. */
static inline uint32_t
pds_douti(unsigned bank, unsigned word, unsigned itr_words)
{
   return (pds_out1(PDS_DOUTI, bank, word) & ~0xf0u) |
          ((itr_words - 1) & 3) << 4;
}

/* A DOUTI that issues only a texture read, whose result takes `tag_words`
 * words (TAGSIZE; ITRSIZE 0) */
static inline uint32_t
pds_douti_tex(unsigned bank, unsigned word, unsigned tag_words)
{
   return (pds_out1(PDS_DOUTI, bank, word) & ~0xf0u) |
          ((tag_words - 1) & 3) << 6;
}

/* A DOUTI that issues a texture read whose result takes `tag_words` words
 * and, with `itr_words` other than 0, a USE iterator of that many before it */
static inline uint32_t
pds_douti_issue(unsigned bank, unsigned word, unsigned itr_words, unsigned tag_words)
{
   return (pds_out1(PDS_DOUTI, bank, word) & ~0xf0u) |
          ((tag_words - 1) & 3) << 6 | (itr_words ? ((itr_words - 1) & 3) << 4 : 0);
}

/* DOUTT result conversions, MOVS bits 5..4 (sgxdefs.h
 * EURASIA_PDS_MOVS_DOUTT_FCONV_*): the texel in its own format (one word
 * for a U8888 texel), four halves, four floats */
#define PDS_FCONV_NONE  0
#define PDS_FCONV_F16   2
#define PDS_FCONV_F32   3

/* DOUTT: the four state words of the next texture issue, words 0 and 1
 * from DS0 pair `pair0` and words 2 and 3 from DS1 pair `pair1` (SWIZ, bit
 * 11, clear keeps that order; MINPACK, bit 6, clear), the result converted
 * by `fconv` (sgxdefs.h EURASIA_PDS_MOVS_DOUTT_*; the DDK's pixel program
 * generator lays the words out so, codegen/pds/pds.c) */
static inline uint32_t
pds_doutt(unsigned pair0, unsigned pair1, unsigned fconv)
{
   return pds_movs(PDS_DOUTT, PDS_SRC_DS, pair0, PDS_SRC_DS, pair1,
                   PDS_S1L, PDS_S1L, PDS_S1L, fconv);
}

/* Data segment units and total bytes of the finished program */
unsigned pds_units(const struct pds_builder *b);
unsigned pds_size(const struct pds_builder *b);
/* Writes the program (data segment then code) to dst */
void pds_write(const struct pds_builder *b, void *dst);

/*
 * The output word pairs of the DOUT forms the driver uses.  Each is
 * emitted as one MOVS of a DS0 pair and a DS1 pair (or an input register).
 */

/* DOUTU word 0: the USSE program at `index` (64-bit instructions) in code
 * base `code_base`, `temp_units` units of four temporaries (sgxdefs.h:
 * CBASE 3..0, EXE 23..4, TRC 31..24 with ALIGNSHIFT 2) */
static inline uint32_t
pds_doutu0(unsigned code_base, uint32_t index, unsigned temp_units)
{
   return (code_base & 0xf) | (index & 0xfffff) << 4 |
          (temp_units & 0xff) << 24;
}

/* DOUTD control word: `count` words to attribute `pa` (the second word of
 * the pair; sgxdefs.h BSIZE 7..0 = count - 1, AO 19..8); the first word
 * is the source address */
static inline uint32_t
pds_doutd1(unsigned pa, unsigned count)
{
   return ((count - 1) & 0xff) | (pa & 0xfff) << 8;
}

/* DOUTA control word: primary attribute `pa` */
static inline uint32_t
pds_douta1(unsigned pa)
{
   return (pa & 0xfff) << 8;
}

#endif
