/*
 * Copyright © 2026 Willi Ye
 * SPDX-License-Identifier: MIT
 *
 * USSE instruction encoder for the SGX543 of the PlayStation Vita.
 *
 * Each function builds one 64-bit instruction word.  The bit layouts are the
 * field patterns of Vita3K's decoder (usse_translator_entry.cpp), written out
 * here one letter per field; the field values of each form are the ones Sony's
 * shader compiler (psp2cgc) emits for the same operation.  The forms marked
 * CONSOLE below have run on a Vita through GXM in azahar's shader emitter; the
 * rest decode as intended in Vita3K but have not run on hardware yet.
 *
 * Register model: the unified store is 32 bits a register, and a float
 * operation on it addresses a register pair (a "doubled" register number), so
 * an operand that names r5 is the pair r4:r5 with channel y.  Temporaries (r),
 * primary attributes (pa), secondary attributes (sa) and outputs (o) work that
 * way; the constant bank (c) is indexed per register and returns fixed values
 * (c0 = 0.0, c2 = 1.0, c4 = 2.0, c12 = 0.5 on channel x).  The internal
 * registers i0-i2 are 128 bits each and not preserved across an instance
 * switch; the compiler in this directory does not use them.
 */
#ifndef SGX_USSE_H
#define SGX_USSE_H

#include <stdbool.h>
#include <stdint.h>

enum usse_bank {
   USSE_TEMP,
   USSE_PA,
   USSE_SA,
   USSE_OUT,
   USSE_INTERNAL,
   USSE_CONST,
};

struct usse_reg {
   uint8_t bank;        /* enum usse_bank */
   uint8_t n;           /* the register number the disassembly prints */
};

/* Swizzle channels as the hardware numbers them */
enum usse_chan {
   USSE_X, USSE_Y, USSE_Z, USSE_W,
   USSE_ZERO, USSE_ONE, USSE_TWO, USSE_HALF,
};

enum usse_mod {
   USSE_MOD_NONE = 0,
   USSE_MOD_NEG = 1,
   USSE_MOD_ABS = 2,
   USSE_MOD_NEG_ABS = 3,
};

struct usse_src {
   struct usse_reg reg;
   uint8_t swz[4];      /* enum usse_chan per lane */
   uint8_t mod;         /* enum usse_mod */
};

struct usse_dst {
   struct usse_reg reg;
   uint8_t mask;        /* lanes written, bit 0 = x */
};

enum usse_pred {
   USSE_PRED_NONE,
   USSE_PRED_P0,
   USSE_PRED_P1,
   USSE_PRED_P2,
   USSE_PRED_NOT_P0,
   USSE_PRED_NOT_P1,
};

/* The two-source float operations of V32NMAD */
enum usse_vop {
   USSE_VOP_MUL = 0,
   USSE_VOP_ADD = 1,
   USSE_VOP_FRC = 2,
   USSE_VOP_DSX = 3,
   USSE_VOP_DSY = 4,
   USSE_VOP_MIN = 5,
   USSE_VOP_MAX = 6,
   USSE_VOP_DOT = 7,
};

/* The single-component operations of VCOMP */
enum usse_cop {
   USSE_COP_RCP = 0,
   USSE_COP_RSQ = 1,
   USSE_COP_LOG2 = 2,
   USSE_COP_EXP2 = 3,
};

enum usse_cond {
   USSE_COND_GT,
   USSE_COND_GE,
   USSE_COND_LT,
   USSE_COND_LE,
   USSE_COND_EQ,
   USSE_COND_NE,
};

/* Pack formats of VPCK */
enum usse_fmt {
   USSE_FMT_U8 = 0,
   USSE_FMT_S8 = 1,
   USSE_FMT_O8 = 2,
   USSE_FMT_U16 = 3,
   USSE_FMT_S16 = 4,
   USSE_FMT_F16 = 5,
   USSE_FMT_F32 = 6,
   USSE_FMT_C10 = 7,
};

/*
 * Why the last encode failed: every encoder returns false for an operand the
 * form cannot express (a bank it has no code for, an odd register where a
 * pair is addressed, a swizzle outside its table).  That is a compiler bug,
 * reported with this string.
 */
extern const char *usse_error;

/* skipinv: skip the instruction for invalid instances (helper pixels) */
struct usse_opts {
   bool skipinv;
};

static inline struct usse_reg
usse_mkreg(enum usse_bank bank, unsigned n)
{
   struct usse_reg r;

   r.bank = (uint8_t)bank;
   r.n = (uint8_t)n;
   return r;
}

static inline struct usse_reg usse_r(unsigned n) { return usse_mkreg(USSE_TEMP, n); }
static inline struct usse_reg usse_pa(unsigned n) { return usse_mkreg(USSE_PA, n); }
static inline struct usse_reg usse_sa(unsigned n) { return usse_mkreg(USSE_SA, n); }
static inline struct usse_reg usse_o(unsigned n) { return usse_mkreg(USSE_OUT, n); }
static inline struct usse_reg usse_c(unsigned n) { return usse_mkreg(USSE_CONST, n); }
static inline struct usse_reg usse_i(unsigned n) { return usse_mkreg(USSE_INTERNAL, n); }

/*
 * One component of a 32-bit register as a float operand: the pair holding
 * it with the channel that selects it, broadcast to every lane.
 */
struct usse_src usse_scalar(struct usse_reg reg, uint8_t mod);
/* The destination lane that writes register reg alone */
struct usse_dst usse_scalar_dst(struct usse_reg reg);

/*
 * dst = op(src1, src2) on f32 (V32NMAD).  src1 has a free swizzle, src2 one
 * of the sixteen standard four-wide swizzles and no negate.  CONSOLE.
 */
bool usse_vnmad(uint64_t *w, const struct usse_opts *o, enum usse_vop op,
                enum usse_pred pred, struct usse_dst dst,
                struct usse_src src1, struct usse_src src2);

/* dst.<mask> = op(src.<comp>) on f32 (VCOMP).  CONSOLE. */
bool usse_vcomp(uint64_t *w, const struct usse_opts *o, enum usse_cop op,
                enum usse_pred pred, struct usse_dst dst,
                struct usse_src src, unsigned comp);

/*
 * dst = src on f32 (VMOV), src swizzled by a standard four-wide swizzle.
 * CONSOLE between internal registers; the unified-store form is the same
 * encoding with another bank code.
 */
bool usse_vmov(uint64_t *w, const struct usse_opts *o, enum usse_pred pred,
               struct usse_dst dst, struct usse_src src);

/* dst = (src0 != 0) ? src1 : src2 per lane, f32 (VMOV conditional). */
bool usse_vmovc(uint64_t *w, const struct usse_opts *o, struct usse_dst dst,
                struct usse_src src0, struct usse_src src1,
                struct usse_src src2);

/*
 * p<pdst> = src1.<chan> <cond> src2 (VTST, f32 subtract-and-test), src2
 * read at channel x when src2_x, else at chan.  A predicated test ANDs into
 * the destination: the result is written only where pred holds.  CONSOLE.
 */
bool usse_vtst(uint64_t *w, const struct usse_opts *o, enum usse_cond cond,
               enum usse_pred pred, unsigned pdst, struct usse_src src1,
               unsigned chan, struct usse_src src2, bool src2_x);

/*
 * Four f32 from the 2D texture whose state words are at sa<sampler_sa..+3>,
 * coordinates at coord (an even temporary or primary attribute pair) into
 * dst..dst+3 (dst even), completing at usse_wdf(drc), drc 0 or 1.  CONSOLE
 * (without LOD).
 */
bool usse_smp2d(uint64_t *w, struct usse_reg dst, struct usse_reg coord,
                unsigned sampler_sa, unsigned drc);

/*
 * Packs the four f32 in lo (lanes x, y) and hi (lanes z, w) to fmt at dst
 * (VPCK).  USSE_FMT_F32 is a four-wide move and USSE_FMT_F16 a pack to half4
 * over two registers, both CONSOLE; USSE_FMT_U8 with scale packs a colour to
 * one register of four unorm bytes (unverified).
 */
bool usse_vpck4(uint64_t *w, const struct usse_opts *o, enum usse_fmt fmt,
                bool scale, struct usse_dst dst, struct usse_reg lo,
                struct usse_reg hi);

/*
 * Two unorm bytes of src (a single register), bytes `byte` and `byte` + 1,
 * to two f32 in dst and dst+1 (VPCK U8 -> F32 with scale).  An f32 write to
 * the unified store covers one register pair, lanes x and y
 * (SGXVEC_USE1_VEC_DMSK_F32US_WRITEX/Y), so four bytes take two of these:
 * psp2test's colour program unpacks with 40a0018ea0c70202 (bytes 2 and 3)
 * and 40a4018ea0850200 (bytes 0 and 1).  How a fragment program reads the
 * target's colour from o0 to blend.
 */
bool usse_vunpck_u8(uint64_t *w, const struct usse_opts *o,
                    struct usse_reg dst, struct usse_reg src, unsigned byte);

/*
 * Framebuffer blend factors and equations, numbered as the DDK's GLES2
 * driver numbers them (opengles2/state.h GLES2_BLENDFACTOR_* and
 * GLES2_BLENDFUNC_*).  The INV_ factors are its ONEMINUS_ ones.
 */
enum usse_blend_factor {
   USSE_BF_ZERO = 0,
   USSE_BF_ONE = 1,
   USSE_BF_SRC_COLOR = 2,
   USSE_BF_INV_SRC_COLOR = 3,
   USSE_BF_SRC_ALPHA = 4,
   USSE_BF_INV_SRC_ALPHA = 5,
   USSE_BF_DST_ALPHA = 6,
   USSE_BF_INV_DST_ALPHA = 7,
   USSE_BF_DST_COLOR = 8,
   USSE_BF_INV_DST_COLOR = 9,
   USSE_BF_SRC_ALPHA_SAT = 10,
   USSE_BF_CONST_COLOR = 11,
   USSE_BF_INV_CONST_COLOR = 12,
   USSE_BF_CONST_ALPHA = 13,
   USSE_BF_INV_CONST_ALPHA = 14,
   USSE_BF_DST_ALPHA_SAT = 15,          /* only as reverse subtract's flip */
};

enum usse_blend_eq {
   USSE_BEQ_NONE = 0,
   USSE_BEQ_ADD = 1,
   USSE_BEQ_SUB = 2,
   USSE_BEQ_REVSUB = 3,
};

/* col_eq USSE_BEQ_NONE: no blend */
struct usse_blend {
   uint8_t col_eq, alpha_eq;                    /* enum usse_blend_eq */
   uint8_t col_src, col_dst, alpha_src, alpha_dst; /* enum usse_blend_factor */
};

/*
 * dst = blend(src, dest_color), four unorm bytes each (SOP2), encoded as
 * the DDK's EncodeTwoSourceBlend does: source 1 is the shader's colour,
 * source 2 the target's, reverse subtract swaps them, and SKIPINV is set.
 * Equations ADD, SUB and REVSUB only; the constant factors have no selector
 * and are refused.  end sets the end flag.
 */
bool usse_sop2_blend(uint64_t *w, const struct usse_blend *b,
                     struct usse_reg src, struct usse_reg dest_color,
                     struct usse_reg dst, bool end);

/* Load a 32-bit immediate into a register (LIMM).  DevKit-verified. */
bool usse_limm(uint64_t *w, struct usse_reg dst, uint32_t value);

/* Fixed words */
uint64_t usse_phas_last(void);          /* the last (or only) phase marker, CONSOLE */
uint64_t usse_phas_next(void);          /* a phase marker another phase follows, CONSOLE */
uint64_t usse_nop(void);                /* CONSOLE */
uint64_t usse_nop_end(void);            /* nop with the end bit, CONSOLE */
uint64_t usse_end_vertex(void);         /* ends a vertex program, CONSOLE */
uint64_t usse_wdf(unsigned drc);        /* wait for dependent reads on drc, CONSOLE */

/*
 * Discard the pixel unless p1 holds; ctl_sa is the secondary attribute
 * holding the kill's control word, 0x0000e000.  CONSOLE.
 */
bool usse_kill_unless_p1(uint64_t *w, unsigned ctl_sa);

/* Whether swz is one of the standard four-wide swizzles, and its index */
bool usse_swizzle_std(const uint8_t swz[4], unsigned *index);

#endif
