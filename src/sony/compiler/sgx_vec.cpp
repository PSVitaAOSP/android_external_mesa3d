/*
 * Copyright © 2026 Willi Ye
 * SPDX-License-Identifier: MIT
 *
 * NIR -> USSE through the vector backend in usse/ (its encoder and IR are
 * GPL-2.0-or-later, so the driver's binary is too).
 *
 * A NIR value is an operand: a register quad of the unified store (a virtual
 * quad the backend places, a primary or secondary attribute, the constant
 * bank), a swizzle that may name the constants 0, 1, 2 and 0.5, and a source
 * modifier.  Moves, vector constructors of one source, negation and absolute
 * value only make new operands.  Everything else is written the way the
 * backend's own emitters write a first tier: the second source into an
 * internal register, the operation four wide into another, the result moved
 * out to the destination's pairs; the backend's passes then fold the loads
 * and the moves away where an instruction can read or write the unified
 * store directly.  No internal register is live from one NIR instruction to
 * the next.
 *
 * Integers are 32-bit words (IntAlu) and a boolean is a float, 0.0 or 1.0,
 * once its value is needed; a comparison stays pending until then, so a
 * select tests its operands directly.  Kills are gathered into one test
 * before the colour is written (a program has one kill and two phases).
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <algorithm>
#include <bitset>
#include <vector>

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_xfb_info.h"
#include "util/bitscan.h"
#include "util/half_float.h"
#include "pipe/p_defines.h"

#include "sgx_compiler.h"
extern "C" {
#include "util/u_debug.h"
#include "sgx_usse.h"
}
#include "usse/usse_ir.h"

using namespace Usse;

namespace {

bool HwBlend(const sgx_key *k, usse_blend *b);

const Reg I0 = Reg::I(0), I1 = Reg::I(1), I2 = Reg::I(2);
const Src ConstZero{Reg::C(0), XXXX};
const Src ConstOne{Reg::C(2), XXXX};

/* the IR's MaxVirtualQuads (usse_ir.cpp), less room for the quads its passes add */
constexpr unsigned MaxQuads = 224;
/* the secondary attribute words a translation may take, past SGX_MAX_SA (sgx_compile) */
constexpr unsigned SaRoom = 4 * SGX_MAX_SA;

[[noreturn]] void
Refuse(const char *why)
{
   throw std::runtime_error(why);
}

/* A value where it is: `swz[c]` is component c's channel of the quad at
 * `reg` (or a constant), `mod` applies to every component.  `quad` is the
 * virtual quad it keeps alive, -1 for none. */
struct Operand {
   Reg reg{Bank::Const, 0};
   Swizzle swz = XXXX;
   Mod mod = Mod::None;
   int quad = -1;
   bool f16 = false;
};

struct Cmp {
   Cond cond = Cond::Ne;
   Operand a, b;
   /* 0 float; 1 and 2 32-bit integers, signed and unsigned (IntTest) */
   uint8_t kind = 0;
};

struct Val {
   bool set = false;
   bool pending = false;        /* a comparison nothing has asked the value of */
   bool has_alt = false;        /* memoized ToF32 (if op.f16) or ToF16 (if !op.f16) */
   uint8_t comps = 0;
   unsigned uses = 0;           /* reads left */
   unsigned seq = 0;            /* its definition's place in the translation */
   unsigned def_block = 0;      /* block in which the value was defined */
   Operand op;
   Operand alt;
   Cmp cmp;
};

bool
IsConst(Ch c)
{
   return c > Ch::W;
}

Mod
Negated(Mod m)
{
   switch (m) {
   case Mod::None: return Mod::Neg;
   case Mod::Neg: return Mod::None;
   case Mod::Abs: return Mod::NegAbs;
   default: return Mod::Abs;
   }
}

Cond
Inverted(Cond c)
{
   switch (c) {
   case Cond::Gt: return Cond::Le;
   case Cond::Ge: return Cond::Lt;
   case Cond::Lt: return Cond::Ge;
   case Cond::Le: return Cond::Gt;
   case Cond::Eq: return Cond::Ne;
   default: return Cond::Eq;
   }
}

Src
Direct(const Operand &o)
{
   return {o.reg, o.swz, o.mod};
}

/* The pair of a quad that holds channel ch, and the channel's lane in it */
Reg
PairOf(Reg quad, Ch ch)
{
   return {quad.bank, static_cast<uint16_t>(quad.n + (static_cast<unsigned>(ch) / 2) * 2)};
}

Reg
Pair(Reg quad, unsigned which)
{
   return {quad.bank, static_cast<uint16_t>(quad.n + which * 2)};
}

/* Whether a 16-bit load_const is consumed as an integer (raw bits) rather than F16. */
bool
LoadConstIsInt16(const nir_load_const_instr *lc)
{
   if (lc->def.bit_size != 16)
      return false;
   nir_foreach_use(src, &lc->def) {
      nir_instr *u = nir_src_use_instr(src);
      if (!u || u->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *alu = nir_instr_as_alu(u);
      const nir_op_info &info = nir_op_infos[alu->op];
      for (unsigned i = 0; i < info.num_inputs; i++) {
         if (&alu->src[i].src == src) {
            nir_alu_type bt = nir_alu_type_get_base_type(info.input_types[i]);
            if (bt == nir_type_int || bt == nir_type_uint)
               return true;
         }
      }
   }
   return false;
}

/* A load_const's value as LoadConst takes it */
void
LoadConstValue(const nir_load_const_instr *lc, float v[4])
{
   for (unsigned c = 0; c < 4; c++)
      v[c] = 0.0f;
   for (unsigned c = 0; c < lc->def.num_components; c++) {
      if (lc->def.bit_size == 1) {
         v[c] = lc->value[c].b ? 1.0f : 0.0f;
      } else if (lc->def.bit_size == 16) {
         if (LoadConstIsInt16(lc)) {
            uint32_t u = lc->value[c].u16;
            memcpy(&v[c], &u, 4);
         } else {
            v[c] = _mesa_half_to_float(lc->value[c].u16);
         }
      } else {
         v[c] = lc->value[c].f32;
      }
   }
}

/* Whether the swizzle constants (0, 1, 2, 0.5) make v: all positive or
 * (none of them zero) all negative, *negative then */
bool
SwizzleConst(const float *v, unsigned comps, bool *negative)
{
   static const float simple[] = {0.0f, 1.0f, 2.0f, 0.5f};
   bool pos = true, neg = true;

   for (unsigned c = 0; c < comps; c++) {
      bool p = false, n = false;

      for (unsigned k = 0; k < 4; k++) {
         p |= memcmp(&v[c], &simple[k], 4) == 0;
         n |= k && v[c] == -simple[k];
      }
      pos &= p;
      neg &= n;
   }
   *negative = !pos;
   return pos || neg;
}

/* The secondary attribute words ConstVec gives v, its bits in bits; 0 when
 * the swizzle constants make it */
unsigned
LiteralWords(const float *v, unsigned comps, uint32_t bits[4])
{
   bool negative;

   for (unsigned c = 0; c < 4; c++)
      bits[c] = 0;
   if (SwizzleConst(v, comps, &negative))
      return 0;
   for (unsigned c = 0; c < comps; c++)
      memcpy(&bits[c], &v[c], 4);
   return comps > 2 ? 4 : 2;
}

/* A use that takes the constant itself and never its value in a register:
 * a default uniform's slot, a uniform block's index and offset (UboLoad's
 * constant form) */
bool
ConstOnlyUse(nir_src *src)
{
   nir_intrinsic_instr *in;

   if (nir_src_is_if(src) || nir_src_use_instr(src)->type != nir_instr_type_intrinsic)
      return false;
   in = nir_instr_as_intrinsic(nir_src_use_instr(src));
   switch (in->intrinsic) {
   case nir_intrinsic_load_uniform:
      return src == &in->src[0];
   case nir_intrinsic_load_ubo:
      return true;
   /* a storage block's index, read when the program is translated (SsboAddress) */
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
   case nir_intrinsic_get_ssbo_size:
      return src == &in->src[0];
   case nir_intrinsic_store_ssbo:
      return src == &in->src[1];
   default:
      return false;
   }
}

/* A storage access's byte offset (SsboAddress) */
static bool
OffsetUse(nir_src *src)
{
   nir_intrinsic_instr *in;

   if (nir_src_is_if(src) || nir_src_use_instr(src)->type != nir_instr_type_intrinsic)
      return false;
   in = nir_instr_as_intrinsic(nir_src_use_instr(src));
   switch (in->intrinsic) {
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
      return src == &in->src[1];
   case nir_intrinsic_store_ssbo:
      return src == &in->src[2];
   default:
      return false;
   }
}

/* The instructions reading d as a value; *alu_only when ALU instructions
 * alone do, none of them as a shift count (IntAlu reads it as an
 * immediate and a register both); *offsets when storage accesses' byte
 * offsets alone do */
unsigned
ValueReads(nir_def *d, bool *alu_only, bool *offsets = nullptr)
{
   std::vector<nir_instr *> seen;
   unsigned n = 0;

   *alu_only = true;
   if (offsets)
      *offsets = true;
   nir_foreach_use_including_if(src, d) {
      nir_instr *user;

      if (nir_src_is_if(src)) {
         *alu_only = false;
         n++;
         continue;
      }
      if (ConstOnlyUse(src))
         continue;
      if (offsets && !OffsetUse(src))
         *offsets = false;
      user = nir_src_use_instr(src);
      if (user->type != nir_instr_type_alu) {
         *alu_only = false;
      } else {
         const nir_op op = nir_instr_as_alu(user)->op;

         if ((op == nir_op_ishl || op == nir_op_ishr || op == nir_op_ushr) &&
             src == &nir_instr_as_alu(user)->src[1].src)
            *alu_only = false;
      }
      if (std::find(seen.begin(), seen.end(), user) == seen.end()) {
         seen.push_back(user);
         n++;
      }
   }
   return n;
}

class Tx {
public:
   Tx(nir_shader *s_, const sgx_key *key_, sgx_shader *sh_, unsigned reserve)
      : s{s_}, key{key_}, sh{sh_}, sa_reserve{reserve} {}
   std::string SaFull() const;
   void KeepMemTex();
   void Run();
   bool spill = false;          /* sgx_compile_options.spill: the scratch's words kept */

private:
   nir_shader *s;
   const sgx_key *key;
   sgx_shader *sh;
   Ir::Builder e;
   std::vector<Val> vals;

   uint8_t quad_refs[MaxQuads] = {};
   std::vector<uint16_t> free_quads;
   unsigned quads_made = 0;

   /* PlaceUniforms: the secondary attributes kept back for the translation's own literals */
   unsigned sa_reserve;
   void SpillScratch();
   bool wait_pending = false;
   bool uses_kill = false;
   bool has_kill = false;
   Operand kill;
   /* gl_FragDepth: `depthf` ends the first phase in the kill's place */
   bool writes_depth = false;
   bool has_depth = false;
   Operand depth;
   bool has_color = false;
   bool color_f16 = false;      /* color is the issued texel's F16 pair */
   Operand color;
   /* SampleBlend's F32 blend: past the primary attributes the colour crosses
    * into the per-sample phase in, 0 for none */
   unsigned colour_pa = 0;
   /* the colours of targets 1 and up (target 0's is color) */
   bool has_extra[SGX_MAX_RTS] = {};
   Operand extra[SGX_MAX_RTS];
   int pos_pa = -1;             /* the position iterator, for direct stores */
   bool target_stored = false;  /* StoreTarget emitted a store */
   int psiz_loc = -1;           /* gl_PointSize's output */
   bool has_pos = false;
   /* the read the PDS issues (sgx_shader::pds_tex_unit): its input and
    * where its texel lands */
   nir_tex_instr *pds_tex = nullptr;
   std::vector<nir_tex_instr *> pds_same;     /* the same read elsewhere */
   unsigned pds_loc = 0;
   unsigned texel_pa = 0;
   int loc_map[64];
   int out_map[64];
   int color_all = -1;          /* gl_FragColor's location: it writes every target */
   uint8_t uniform_comps[256] = {};
   uint16_t uniform_reads[256] = {};
   int uniform_sa[256];
   /* slots loaded from memory: the secondary attributes did not hold them */
   bool uniform_mem[256] = {};
   unsigned samplers_used = 0;
   bool uniform_dynamic = false;     /* an array read at a run-time index */
   int max_attrib = -1;              /* the highest vertex input location read */
   Operand sixteen;                  /* 16 in a temporary (MemLoad) */
   /* the literals that take secondary attributes (LoadConst, ConstVec's
    * words): the instructions reading them as values, and their row in the
    * program's literal table when the secondary attributes do not hold them
    * (PlaceUniforms); fixed: read by something but ALU instructions (its
    * load from memory is waited for at once, LoadConst); offsets: read as
    * storage accesses' byte offsets alone, a word the integer unit builds
    * from immediates; built: built at each access instead (PlaceUniforms,
    * OffsetWord) */
   struct Lit {
      uint32_t bits[4];
      unsigned words, reads;
      bool fixed;
      int mem;
      bool offsets, built;
   };
   std::vector<Lit> lits;
   uint32_t ubo_blocks = 0;          /* the uniform blocks read */
   std::bitset<4 * SGX_MAX_BLOCKS> ssbo_words; /* the blocks' words read (SGX_SA_SSBO: 4 a block) */
   unsigned plan[5] = {};            /* PlaceUniforms: budget, placed, fixed, kept back, in memory */
   /* the units whose reads take four more words: a query's sizes, a 3D
    * slice table, a second plane, an array's layers, a border colour */
   uint32_t tex_extra[5] = {};
   /* the size, 3D, array and border words in the draw's block of them (SGX_SA_TEX_MEM), four
    * words a unit and kind, when the samplers' words leave them no room (PlaceUniforms) */
   bool tex_mem = false;
   std::vector<sgx_sa_word> mem_tex;
   bool ubo_const = false;           /* one read at a constant offset */

   /* ---- virtual quads ---- */
   int NewQuad();
   void Ref(const Operand &o);
   void Unref(Operand &o);
   Operand Fresh(unsigned comps);

   /* ---- secondary attributes ---- */
   int SaAlloc(unsigned words, unsigned align);
   int SaUniform(unsigned slot);
   int SaLiteral(const uint32_t *bits, unsigned words);
   int SaSampler(unsigned unit, bool fetch = false);
   int SaTexPlane(unsigned unit, bool fetch = false);
   int SaBlendColor();
   int SaUniformBase();
   int SaUbo(unsigned kind, unsigned slot, unsigned align = 1);
   int SaTexWords(unsigned kind, unsigned unit, unsigned align = 1);
   Operand TexWords(unsigned kind, unsigned unit, unsigned align = 1);
   void XfbStore(unsigned slot, unsigned comp, unsigned mask, const Operand &v);
   Operand xfb_addr[NIR_MAX_XFB_BUFFERS], xfb_room;
   bool xfb_ready = false, xfb_stored = false;
   void TexQuery(nir_tex_instr *tex);
   void SliceRead(nir_tex_instr *tex);
   void PackLow16(Reg dst, Reg src);
   Operand ArrayState(nir_tex_instr *tex, const Operand &coord);
   Operand PointState(nir_tex_instr *tex, Operand st);
   bool ArrayReads();
   bool LayerDivergent(nir_tex_instr *tex);
   Operand UboLoad(nir_intrinsic_instr *in);
   Operand IndexLoad(nir_intrinsic_instr *in);
   Reg SsboAddress(nir_intrinsic_instr *in, unsigned bi, unsigned oi, unsigned word, Operand &at);
   Operand SsboLoad(nir_intrinsic_instr *in);
   void SsboStore(nir_intrinsic_instr *in);
   Operand GlobalLoad(nir_intrinsic_instr *in);
   void GlobalStore(nir_intrinsic_instr *in);
   Operand MemAtomic(nir_intrinsic_instr *in, Reg at, unsigned data);
   void PlaceUniforms();
   Operand UniformLoad(nir_intrinsic_instr *in);
   Operand MemLoad(int base_sa, unsigned offset, unsigned comps);
   int SaLiteralBase();
   Lit *FindLit(const uint32_t *bits, unsigned words);
   void CountUses();
   void RematLiterals();

   /* ---- values ---- */
   Val &V(nir_def *d) { return vals[d->index]; }
   void Define(nir_def *d, const Operand &o);
   void DefineCmp(nir_def *d, Cond cond, const Operand &a, const Operand &b, uint8_t kind = 0);
   Operand RawValue(nir_def *d);
   Operand Value(nir_def *d);
   Operand Value16(nir_def *d);
   Operand AluSrcRaw(nir_alu_instr *alu, unsigned i, unsigned comps);
   Operand AluSrc16(nir_alu_instr *alu, unsigned i, unsigned comps);
   Operand AluSrc(nir_alu_instr *alu, unsigned i, unsigned comps);
   bool AluCmp(nir_alu_instr *alu, unsigned i, unsigned comps, Cmp &out);
   void Release(nir_def *d);
   static bool ReleaseSrc(nir_src *src, void *data);

   /* ---- emission ---- */
   void FlushWait();
   Src Materialize(Reg internal, const Operand &o);
   Operand ToF16(const Operand &o, unsigned comps);
   Operand ToF32(const Operand &o, unsigned comps);
   Src Direct16(const Operand &o);
   Src Materialize16(const Operand &o, unsigned comps, std::vector<Operand> &tmps);
   Operand Binary16(VecOp op, const Operand &a, const Operand &b, unsigned comps);
   bool TryAlu16(nir_alu_instr *alu);
   Operand Unmodified(const Operand &o, unsigned comps);
   void Store(Reg quad, uint8_t mask, Reg internal);
   void MoveLane(Reg dst_pair, uint8_t bit, const Operand &o, unsigned comp, Pred pred);
   void StoreOperand(Reg quad, uint8_t mask, const Operand &o, unsigned first = 0);
   Operand Binary(VecOp op, const Operand &a, const Operand &b, unsigned comps);
   Operand ToFloat(const Cmp &c, unsigned comps);
   void CmpPrepare(const Cmp &c);
   void CmpTest(const Cmp &c, uint8_t pred_n, unsigned lane);

   /* ---- 32-bit integers ---- */
   Reg IntLit(uint32_t v);
   Reg OffsetWord(nir_src &src, std::vector<Operand> &tmps);
   Operand IntAttribOne(nir_intrinsic_instr *in, Operand r);
   Reg IntReg(const Operand &o, unsigned c);
   Reg IntBits(const Operand &o, unsigned c, std::vector<Operand> &tmps);
   Reg IntWork(Reg r, std::vector<Operand> &tmps);
   bool IntAlu(nir_alu_instr *alu);
   void IntTest(const Cmp &c, uint8_t pred_n, unsigned lane);
   Operand IntToFloat(const Operand &o, unsigned comps, bool is_signed);
   Operand FloatToInt(const Operand &o, unsigned comps, bool is_signed);
   Operand Select(const Cmp &c, const Operand &x, const Operand &y, unsigned comps);
   Operand ConstVec(const float *v, unsigned comps);
   Operand InRegisters(const Operand &o, unsigned comps);

   void Alu(nir_alu_instr *alu);
   void LoadConst(nir_load_const_instr *lc);
   void Intrinsic(nir_intrinsic_instr *in);
   void Tex(nir_tex_instr *tex);
   void SetupIo();
   void Scan();
   int PdsTexInput(nir_tex_instr *tex);
   void FindPdsTex();
   void DefineTexel(nir_tex_instr *tex, Operand r);
   Operand BiasLevel(nir_tex_instr *tex);
   Operand ExplicitLevel(nir_tex_instr *tex);
   void BiasGradients(nir_tex_instr *tex, Operand &grad);
   void FragmentEnd();
   bool DirectTargets() const;
   bool PixelAddressed() const;
   bool SampleBlend() const;
   bool SampleRate() const;
   unsigned TargetWords(uint8_t kind, const Operand &vals, Reg words[2], Operand *held,
                        bool *have_held);
   void StoreTarget(unsigned rt, const Operand &v);
   Operand TargetAddress(unsigned rt);
   Operand SampleIndex();
   Operand UnpackTarget(uint8_t kind, Operand w, unsigned rt);
   Operand TargetColour(unsigned rt);
   void StoreDirect(unsigned rt, const Operand &v, bool blend, uint8_t mask, bool keep = false);
   void WordColour();
   void VertexEnd();
   /* a target's blend: gallium's functions and factors */
   struct BlendEq {
      unsigned rgb_func, rgb_src, rgb_dst, alpha_func, alpha_src, alpha_dst;
   };
   BlendEq RtBlend(unsigned rt) const;
   Operand Blend(const Operand &src, const Operand &dst, const BlendEq &q);
   Operand CompLanes(CompOp cop, const Operand &src, unsigned comps);
   Operand SrgbToLinear(const Operand &c);
   Operand LinearToSrgb(const Operand &c);
   Operand BlendFactor(unsigned factor, const Operand &src, const Operand &dst, bool alpha);
   void Finish(const Ir::LowerResult &lowered, Encoder &enc, bool end_on_last, uint64_t tail,
               bool has_tail);

   int kill_sa = -1;

   /* ---- control flow ---- */
   /* The loops around the point being translated, innermost last.  A value
    * read for the last time inside a loop it was defined outside of is held
    * by the outermost such loop until that loop ends: the next round reads
    * it again.  Outside means defined before the loop began, whatever the
    * depth: a value from an earlier loop read in a later one is held too. */
   struct Loop {
      int top, exit;
      std::vector<nir_def *> held;
      bool sync;                         /* its body holds a sync section */
      unsigned opened;                   /* defs when it began */
   };
   std::vector<Loop> loops;
   unsigned defs = 0;                    /* values defined so far */
   unsigned cur_block = 0;               /* current NIR block counter */
   std::vector<nir_def *> pending_defs;  /* comparisons since the last branch */
   std::vector<Operand> read_temps;      /* comparisons' values for one instruction */
   std::vector<nir_def *> block_alts;    /* cross-block memoized alt conversions */
   bool flow = false;                    /* the program branches */
   /* stores translated since the last fence: a storage load after them fences first */
   bool stores_unfenced = false;
   void FenceStores();
   bool divergent = false;               /* on a value instances differ in */

   void Drop(Val &v);
   void BeforeBranch(nir_def *cond = nullptr);
   void Settle(nir_def *d);
   bool Issued(const nir_tex_instr *tex) const;
   /* reads and derivatives under a per-pixel if whose sources could not
    * move before it (HoistGradients) */
   std::vector<nir_instr *> unhoisted;
   bool SyncIn(struct exec_list *list) const;
   void HoistGradients();
   bool Hoist(nir_instr *instr, nir_cf_node *before);
   void CubeLevels();
   void CfList(struct exec_list *list);
   void CfBlock(nir_block *block);
   void CfIf(nir_if *nif);
   void CfLoop(nir_loop *loop);
   void CfJump(nir_jump_instr *jump);
};

/* ---- virtual quads ---- */

int
Tx::NewQuad()
{
   int q;

   if (!free_quads.empty()) {
      /* the one freed last: the shortest hole in its range */
      q = free_quads.back();
      free_quads.pop_back();
   } else {
      if (quads_made >= MaxQuads)
         Refuse("too many values live at once");
      q = static_cast<int>(quads_made++);
   }
   quad_refs[q] = 1;
   return q;
}

void
Tx::Ref(const Operand &o)
{
   if (o.quad >= 0)
      quad_refs[o.quad]++;
}

void
Tx::Unref(Operand &o)
{
   if (o.quad < 0)
      return;
   if (--quad_refs[o.quad] == 0)
      free_quads.push_back(static_cast<uint16_t>(o.quad));
   o.quad = -1;
}

/* A new value of `comps` components in a quad of its own (one reference) */
Operand
Tx::Fresh(unsigned comps)
{
   Operand o;

   o.quad = NewQuad();
   o.reg = Reg::V(static_cast<uint16_t>(o.quad * 4));
   for (unsigned c = 0; c < 4; c++)
      o.swz[c] = static_cast<Ch>(c < comps ? c : 0);
   return o;
}

/* ---- secondary attributes ---- */

int
Tx::SaAlloc(unsigned words, unsigned align)
{
   unsigned base = (sh->num_sa + align - 1) & ~(align - 1);

   /* past SGX_MAX_SA the translation goes on, to count the words it lacks (sgx_compile) */
   if (base + words > SaRoom)
      Refuse(SaFull().c_str());
   while (sh->num_sa < base) {
      sh->sa[sh->num_sa].kind = SGX_SA_LITERAL;
      sh->sa[sh->num_sa].value = 0;
      sh->num_sa++;
   }
   sh->num_sa = base + words;
   return static_cast<int>(base);
}

/* What holds the secondary attributes, by kind (sgx_compiler.h's order), the plan and
 * the literals */
std::string
Tx::SaFull() const
{
   unsigned kinds[32] = {0};
   std::string what = "secondary attributes full:";

   for (unsigned i = 0; i < sh->num_sa; i++)
      kinds[sh->sa[i].kind & 31]++;
   for (unsigned k = 0; k < 32; k++)
      if (kinds[k])
         what += " kind " + std::to_string(k) + " x" + std::to_string(kinds[k]);
   what += "; plan: budget " + std::to_string(plan[0]) + ", placed " + std::to_string(plan[1]) +
           ", fixed " + std::to_string(plan[2]) + ", kept back " + std::to_string(plan[3]) +
           ", rows in memory " + std::to_string(plan[4]) + "; literals";
   char hex[12];
   for (unsigned i = 0, n = 0; i < sh->num_sa && n < 40; i += 2) {
      if (sh->sa[i].kind != SGX_SA_LITERAL)
         continue;
      snprintf(hex, sizeof(hex), " %x", sh->sa[i].value);
      what += hex;
      n++;
   }
   return what;
}

int
Tx::SaUniform(unsigned slot)
{
   if (slot >= 256)
      Refuse("uniform slot out of range");
   if (uniform_sa[slot] < 0) {
      unsigned words = (uniform_comps[slot] + 1u) & ~1u;
      int base = SaAlloc(words, 2);

      for (unsigned c = 0; c < words; c++) {
         sh->sa[base + c].kind = SGX_SA_UNIFORM;
         sh->sa[base + c].value = slot * 4 + c;
      }
      uniform_sa[slot] = base;
   }
   return uniform_sa[slot];
}

int
Tx::SaLiteral(const uint32_t *bits, unsigned words)
{
   int base;

   for (unsigned i = 0; i + words <= sh->num_sa; i += 2) {
      bool same = true;

      for (unsigned c = 0; c < words && same; c++)
         same = sh->sa[i + c].kind == SGX_SA_LITERAL && sh->sa[i + c].value == bits[c];
      if (same)
         return static_cast<int>(i);
   }
   base = SaAlloc(words, 2);
   for (unsigned c = 0; c < words; c++) {
      sh->sa[base + c].kind = SGX_SA_LITERAL;
      sh->sa[base + c].value = bits[c];
   }
   return base;
}

/* the unit's four state words; a fetch's (SGX_TEX_FETCH) apart, made for a point sampler */
int
Tx::SaSampler(unsigned unit, bool fetch)
{
   const uint32_t v = unit << 2 | (fetch ? SGX_SA_FETCH : 0);
   int base;

   for (unsigned i = 0; i < sh->num_sa; i += 4)
      if (sh->sa[i].kind == SGX_SA_SAMPLER && sh->sa[i].value == v)
         return static_cast<int>(i);
   base = SaAlloc(4, 4);
   for (unsigned c = 0; c < 4; c++) {
      sh->sa[base + c].kind = SGX_SA_SAMPLER;
      sh->sa[base + c].value = v | c;
   }
   return base;
}

/* the second plane's control words (SGX_TEX_PLANES), aligned as a sampler's */
int
Tx::SaTexPlane(unsigned unit, bool fetch)
{
   const uint32_t v = unit << 2 | (fetch ? SGX_SA_FETCH : 0);
   int base;

   for (unsigned i = 0; i < sh->num_sa; i += 4)
      if (sh->sa[i].kind == SGX_SA_TEX_PLANE && sh->sa[i].value == v)
         return static_cast<int>(i);
   base = SaAlloc(4, 4);
   for (unsigned c = 0; c < 4; c++) {
      sh->sa[base + c].kind = SGX_SA_TEX_PLANE;
      sh->sa[base + c].value = v | c;
   }
   return base;
}

/* Four words of `kind` for unit (SGX_SA_TEX_SIZE, SGX_SA_TEX_3D) */
int
Tx::SaTexWords(unsigned kind, unsigned unit, unsigned align)
{
   int base;

   for (unsigned i = 0; i < sh->num_sa; i++)
      if (sh->sa[i].kind == kind && sh->sa[i].value == unit << 2)
         return static_cast<int>(i);
   base = SaAlloc(4, align);
   for (unsigned c = 0; c < 4; c++) {
      sh->sa[base + c].kind = static_cast<uint8_t>(kind);
      sh->sa[base + c].value = unit << 2 | c;
   }
   return base;
}

/* Four words of `kind` for unit (SGX_SA_TEX_SIZE, _3D, _ARRAY, _BORDER), lane c word c: the
 * secondary attributes, or the draw's block of them loaded (and waited for) where the plan put
 * them in memory; the caller releases the operand (Unref) */
Operand
Tx::TexWords(unsigned kind, unsigned unit, unsigned align)
{
   Operand r;
   unsigned row = 0;

   if (!tex_mem) {
      r.reg = Reg::Sa(static_cast<uint8_t>(SaTexWords(kind, unit, align)));
      for (unsigned c = 0; c < 4; c++)
         r.swz[c] = static_cast<Ch>(c);
      return r;
   }
   while (row < mem_tex.size() / 4 &&
          !(mem_tex[4 * row].kind == kind && mem_tex[4 * row].value == unit << 2))
      row++;
   if (row == mem_tex.size() / 4)
      for (unsigned c = 0; c < 4; c++)
         mem_tex.push_back({static_cast<uint8_t>(kind), unit << 2 | c});
   int base = -1;

   for (unsigned i = 0; i < sh->num_sa && base < 0; i++)
      if (sh->sa[i].kind == SGX_SA_TEX_MEM)
         base = static_cast<int>(i);
   if (base < 0) {
      base = SaAlloc(1, 1);
      sh->sa[base].kind = SGX_SA_TEX_MEM;
      sh->sa[base].value = 0;
   }
   r = MemLoad(base, row * 16, 4);
   FlushWait();
   return r;
}

/* The block of textures' words the loads read (TexWords), for the draw to fill */
void
Tx::KeepMemTex()
{
   if (mem_tex.empty())
      return;
   sh->mem_tex = static_cast<sgx_sa_word *>(malloc(mem_tex.size() * sizeof(*sh->mem_tex)));
   if (!sh->mem_tex)
      Refuse("out of memory");
   memcpy(sh->mem_tex, mem_tex.data(), mem_tex.size() * sizeof(*sh->mem_tex));
   sh->num_mem_tex = static_cast<unsigned>(mem_tex.size());
}

int
Tx::SaUbo(unsigned kind, unsigned slot, unsigned align)
{
   int base;

   for (unsigned i = 0; i < sh->num_sa; i++)
      if (sh->sa[i].kind == kind && sh->sa[i].value == slot)
         return static_cast<int>(i);
   base = SaAlloc(1, align);
   sh->sa[base].kind = static_cast<uint8_t>(kind);
   sh->sa[base].value = slot;
   return base;
}

int
Tx::SaUniformBase()
{
   int base;

   for (unsigned i = 0; i < sh->num_sa; i++)
      if (sh->sa[i].kind == SGX_SA_UNIFORM_BASE)
         return static_cast<int>(i);
   base = SaAlloc(1, 1);
   sh->sa[base].kind = SGX_SA_UNIFORM_BASE;
   sh->sa[base].value = 0;
   return base;
}

int
Tx::SaLiteralBase()
{
   int base;

   for (unsigned i = 0; i < sh->num_sa; i++)
      if (sh->sa[i].kind == SGX_SA_LITERAL_BASE)
         return static_cast<int>(i);
   base = SaAlloc(1, 1);
   sh->sa[base].kind = SGX_SA_LITERAL_BASE;
   sh->sa[base].value = 0;
   return base;
}

int
Tx::SaBlendColor()
{
   int base;

   for (unsigned i = 0; i < sh->num_sa; i += 2)
      if (sh->sa[i].kind == SGX_SA_BLEND_COLOR && sh->sa[i].value == 0)
         return static_cast<int>(i);
   base = SaAlloc(4, 2);
   for (unsigned c = 0; c < 4; c++) {
      sh->sa[base + c].kind = SGX_SA_BLEND_COLOR;
      sh->sa[base + c].value = c;
   }
   return base;
}

/* ---- values ---- */

void
Tx::Define(nir_def *d, const Operand &o)
{
   Val &v = V(d);

   v.set = true;
   v.pending = false;
   v.comps = d->num_components;
   v.seq = defs++;
   v.def_block = cur_block;
   v.has_alt = false;
   v.op = o;
   if (!v.uses)
      Unref(v.op);      /* nothing reads it */
}

void
Tx::DefineCmp(nir_def *d, Cond cond, const Operand &a, const Operand &b, uint8_t kind)
{
   Val &v = V(d);

   v.set = true;
   v.pending = true;
   v.comps = d->num_components;
   v.seq = defs++;
   pending_defs.push_back(d);
   v.cmp.cond = cond;
   v.cmp.a = a;
   v.cmp.b = b;
   v.cmp.kind = kind;
   Ref(a);
   Ref(b);
   if (!v.uses) {
      Unref(v.cmp.a);
      Unref(v.cmp.b);
   }
}

/* The value as a float operand. A pending comparison's 0.0 or 1.0 lives
 * through the reading instruction only (CfBlock frees it); the comparison
 * stays one, as its tests take no register */
Operand
Tx::RawValue(nir_def *d)
{
   Val &v = V(d);

   if (!v.set)
      Refuse("value read before it is defined");
   if (v.pending) {
      read_temps.push_back(ToFloat(v.cmp, v.comps));
      return read_temps.back();
   }
   return v.op;
}

Operand
Tx::Value(nir_def *d)
{
   Val &v = V(d);
   Operand o = RawValue(d);

   if (o.f16) {
      if (v.has_alt)
         return v.alt;
      Operand f32 = ToF32(o, d->num_components);
      if (f32.quad >= 0) {
         if (v.uses > 1 && !v.pending) {
            v.alt = f32;
            v.has_alt = true;
            if (cur_block != v.def_block)
               block_alts.push_back(d);
         } else {
            read_temps.push_back(f32);
         }
      }
      return f32;
   }
   return o;
}

Operand
Tx::Value16(nir_def *d)
{
   Val &v = V(d);
   Operand o = RawValue(d);

   if (!o.f16) {
      if (v.has_alt)
         return v.alt;
      Operand f16 = ToF16(o, d->num_components);
      if (f16.quad >= 0) {
         if (v.uses > 1 && !v.pending) {
            v.alt = f16;
            v.has_alt = true;
            if (cur_block != v.def_block)
               block_alts.push_back(d);
         } else {
            read_temps.push_back(f16);
         }
      }
      return f16;
   }
   return o;
}

/* A pending comparison becomes its value for good */
void
Tx::Settle(nir_def *d)
{
   Val &v = V(d);

   if (!v.pending)
      return;
   v.op = ToFloat(v.cmp, v.comps);
   Unref(v.cmp.a);
   Unref(v.cmp.b);
   v.pending = false;
}

Operand
Tx::AluSrcRaw(nir_alu_instr *alu, unsigned i, unsigned comps)
{
   Operand v = RawValue(alu->src[i].src.ssa);
   Operand o = v;

   for (unsigned c = 0; c < 4; c++)
      o.swz[c] = v.swz[alu->src[i].swizzle[c < comps ? c : 0]];
   return o;
}

Operand
Tx::AluSrc16(nir_alu_instr *alu, unsigned i, unsigned comps)
{
   Operand v = Value16(alu->src[i].src.ssa);
   Operand o = v;

   for (unsigned c = 0; c < 4; c++)
      o.swz[c] = v.swz[alu->src[i].swizzle[c < comps ? c : 0]];
   return o;
}

/* Source i of an ALU instruction over `comps` components; no reference taken */
Operand
Tx::AluSrc(nir_alu_instr *alu, unsigned i, unsigned comps)
{
   Operand v = Value(alu->src[i].src.ssa);
   Operand o = v;

   for (unsigned c = 0; c < 4; c++)
      o.swz[c] = v.swz[alu->src[i].swizzle[c < comps ? c : 0]];
   return o;
}

/* Source i as a comparison when it is a pending one */
bool
Tx::AluCmp(nir_alu_instr *alu, unsigned i, unsigned comps, Cmp &out)
{
   Val &v = V(alu->src[i].src.ssa);

   if (!v.set)
      Refuse("value read before it is defined");
   if (!v.pending)
      return false;
   out = v.cmp;
   for (unsigned c = 0; c < 4; c++) {
      out.a.swz[c] = v.cmp.a.swz[alu->src[i].swizzle[c < comps ? c : 0]];
      out.b.swz[c] = v.cmp.b.swz[alu->src[i].swizzle[c < comps ? c : 0]];
   }
   return true;
}

void
Tx::Release(nir_def *d)
{
   Val &v = V(d);

   if (!v.uses || --v.uses)
      return;
   for (Loop &l : loops) {
      if (l.opened > v.seq) {
         l.held.push_back(d);
         return;
      }
   }
   Drop(v);
}

void
Tx::Drop(Val &v)
{
   Unref(v.op);
   if (v.has_alt) {
      Unref(v.alt);
      v.has_alt = false;
   }
   Unref(v.cmp.a);
   Unref(v.cmp.b);
}

bool
Tx::ReleaseSrc(nir_src *src, void *data)
{
   static_cast<Tx *>(data)->Release(src->ssa);
   return true;
}

/* ---- emission ---- */

/* The texture reads and loads issued so far are waited for before anything
 * else runs */
void
Tx::FlushWait()
{
   if (wait_pending) {
      if (key->stage == SGX_STAGE_VERTEX)
         e.WdfVertex(0);
      else
         e.Wdf(0);
      wait_pending = false;
   }
}

Src
Tx::Materialize(Reg internal, const Operand &o)
{
   e.Vec(VecOp::Mul, {internal, 0xf}, Direct(o), ConstOne);
   return {internal, XYZW};
}

static bool
IsPureSwizzleConst(const Operand &o)
{
   if (o.reg.bank != Bank::Const)
      return false;
   for (unsigned c = 0; c < 4; c++) {
      if (!IsConst(o.swz[c]))
         return false;
   }
   return true;
}

static bool
IsVec4StdSwizzle(const Swizzle &s)
{
   static constexpr Swizzle std_tbl[16] = {
      {Ch::X, Ch::X, Ch::X, Ch::X}, {Ch::Y, Ch::Y, Ch::Y, Ch::Y},
      {Ch::Z, Ch::Z, Ch::Z, Ch::Z}, {Ch::W, Ch::W, Ch::W, Ch::W},
      {Ch::X, Ch::Y, Ch::Z, Ch::W}, {Ch::Y, Ch::Z, Ch::W, Ch::W},
      {Ch::X, Ch::Y, Ch::Z, Ch::Z}, {Ch::X, Ch::X, Ch::Y, Ch::Z},
      {Ch::X, Ch::Y, Ch::X, Ch::Y}, {Ch::X, Ch::Y, Ch::W, Ch::Z},
      {Ch::Z, Ch::X, Ch::Y, Ch::W}, {Ch::Z, Ch::W, Ch::Z, Ch::W},
      {Ch::Y, Ch::Z, Ch::X, Ch::Z}, {Ch::X, Ch::X, Ch::Y, Ch::Y},
      {Ch::X, Ch::Z, Ch::W, Ch::W}, {Ch::X, Ch::Y, Ch::Z, Ch::One},
   };
   for (const Swizzle &t : std_tbl) {
      if (t == s)
         return true;
   }
   return false;
}

/* Convert an operand to packed F16 in a single 2-register pair (returns a fresh owned
 * quad unless o is a pure swizzle constant, which has quad == -1). */
Operand
Tx::ToF16(const Operand &o, unsigned comps)
{
   if (IsPureSwizzleConst(o)) {
      Operand c = o;
      c.f16 = true;
      c.quad = -1;
      return c;
   }
   FlushWait();
   if (o.f16) {
      Operand r = Fresh(2);
      const uint8_t m16 = comps > 2 ? 3 : 1;
      r.f16 = true;
      r.swz = XYZW;
      e.Vec16(VecOp::Add, {Pair(r.reg, 0), m16}, Direct16(o), {Reg::C(0), XXXX});
      return r;
   }
   Operand a;
   bool need_unref = false;
   if (o.reg.bank == Bank::Const || o.mod != Mod::None || o.swz != XYZW) {
      Materialize(I0, o);
      a = Fresh(4);
      Store(a.reg, 0xf, I0);
      need_unref = true;
   } else {
      a = o;
   }
   Operand r = Fresh(2);
   r.f16 = true;
   r.swz = XYZW;
   e.PackF16({Pair(r.reg, 0), 0xf}, Pair(a.reg, 0), Pair(a.reg, 1));
   if (need_unref)
      Unref(a);
   return r;
}

/* Convert an F16 operand back to a 4x32-bit F32 quad (returns a fresh owned quad
 * unless o is a pure swizzle constant). */
Operand
Tx::ToF32(const Operand &o, unsigned comps)
{
   if (IsPureSwizzleConst(o)) {
      Operand c = o;
      c.f16 = false;
      c.quad = -1;
      return c;
   }
   FlushWait();
   if (!o.f16) {
      Operand r = Fresh(comps);
      Materialize(I0, o);
      Store(r.reg, static_cast<uint8_t>((1u << comps) - 1), I0);
      return r;
   }
   Operand src = o;
   bool need_unref = false;
   if (o.mod != Mod::None || o.swz != XYZW) {
      const uint8_t m16 = comps > 2 ? 3 : 1;
      src = Fresh(2);
      src.f16 = true;
      e.Vec16(VecOp::Add, {Pair(src.reg, 0), m16}, Direct16(o), {Reg::C(0), XXXX});
      need_unref = true;
   }
   e.UnpackF16x4({I0, 0xf}, Pair(src.reg, 0));
   Operand r = Fresh(comps);
   Store(r.reg, static_cast<uint8_t>((1u << comps) - 1), I0);
   if (need_unref)
      Unref(src);
   return r;
}

Src
Tx::Direct16(const Operand &o)
{
   return {o.reg.bank == Bank::Const ? Reg::C(0) : Pair(o.reg, 0), o.swz, o.mod};
}

Src
Tx::Materialize16(const Operand &o, unsigned comps, std::vector<Operand> &tmps)
{
   if (o.f16 && o.reg.bank != Bank::Const && o.mod == Mod::None && IsVec4StdSwizzle(o.swz))
      return {Pair(o.reg, 0), o.swz, Mod::None};
   Operand t = ToF16(o, comps);
   if (t.quad >= 0) {
      tmps.push_back(t);
      return {Pair(t.reg, 0), XYZW, Mod::None};
   }
   /* Pure swizzle constant: materialize into an F16 pair so Vec4Std accepts it as src2. */
   Operand p = Fresh(2);
   const uint8_t m16 = comps > 2 ? 3 : 1;
   p.f16 = true;
   e.Vec16(VecOp::Add, {Pair(p.reg, 0), m16}, Direct16(t), {Reg::C(0), XXXX});
   tmps.push_back(p);
   return {Pair(p.reg, 0), XYZW, Mod::None};
}

Operand
Tx::Binary16(VecOp op, const Operand &a_in, const Operand &b_in, unsigned comps)
{
   std::vector<Operand> tmps;
   Operand a = a_in;
   if (!a.f16) {
      a = ToF16(a, comps);
      if (a.quad >= 0)
         tmps.push_back(a);
   }
   const Src sb = Materialize16(b_in, comps, tmps);
   Operand d = Fresh(2);
   const uint8_t m16 = comps > 2 ? 3 : 1;
   d.f16 = true;
   d.swz = XYZW;
   e.Vec16(op, {Pair(d.reg, 0), m16}, Direct16(a), sb);
   for (Operand &t : tmps)
      Unref(t);
   return d;
}

bool
Tx::TryAlu16(nir_alu_instr *alu)
{
   nir_def *d = &alu->def;
   const unsigned n = d->num_components;

   switch (alu->op) {
   case nir_op_f2f16:
   case nir_op_f2f16_rtne:
   case nir_op_f2f16_rtz:
   case nir_op_b2f16:
      Define(d, ToF16(AluSrc(alu, 0, n), n));
      return true;
   case nir_op_f2f32: {
      Operand s = AluSrcRaw(alu, 0, n);
      if (s.f16) {
         Define(d, ToF32(s, n));
      } else {
         Ref(s);
         Define(d, s);
      }
      return true;
   }
   default:
      break;
   }

   if (d->bit_size != 16)
      return false;

   switch (alu->op) {
   case nir_op_mov: {
      Cmp p;
      if (AluCmp(alu, 0, n, p)) {
         DefineCmp(d, p.cond, p.a, p.b, p.kind);
         return true;
      }
      Operand s = AluSrcRaw(alu, 0, n);
      if (!s.f16)
         return false;
      Ref(s);
      Define(d, s);
      return true;
   }
   case nir_op_fneg: {
      Operand s = AluSrcRaw(alu, 0, n);
      if (!s.f16)
         return false;
      s.mod = Negated(s.mod);
      Ref(s);
      Define(d, s);
      return true;
   }
   case nir_op_fabs: {
      Operand s = AluSrcRaw(alu, 0, n);
      if (!s.f16)
         return false;
      s.mod = Mod::Abs;
      Ref(s);
      Define(d, s);
      return true;
   }
   case nir_op_fadd:
      Define(d, Binary16(VecOp::Add, AluSrc16(alu, 0, n), AluSrc16(alu, 1, n), n));
      return true;
   case nir_op_fsub: {
      Operand b = AluSrc16(alu, 1, n);
      b.mod = Negated(b.mod);
      Define(d, Binary16(VecOp::Add, b, AluSrc16(alu, 0, n), n));
      return true;
   }
   case nir_op_fmul:
      Define(d, Binary16(VecOp::Mul, AluSrc16(alu, 0, n), AluSrc16(alu, 1, n), n));
      return true;
   case nir_op_fmin:
      Define(d, Binary16(VecOp::Min, AluSrc16(alu, 0, n), AluSrc16(alu, 1, n), n));
      return true;
   case nir_op_fmax:
      Define(d, Binary16(VecOp::Max, AluSrc16(alu, 0, n), AluSrc16(alu, 1, n), n));
      return true;
   case nir_op_ffract: {
      Operand a = AluSrc16(alu, 0, n);
      Define(d, Binary16(VecOp::Frc, a, a, n));
      return true;
   }
   case nir_op_ffma: {
      Operand a = AluSrc16(alu, 0, n);
      Operand b = AluSrc16(alu, 1, n);
      Operand c = AluSrc16(alu, 2, n);
      auto is_mad16_swz = [](const Swizzle &s, bool first) {
         if (s == XYZW)
            return true;
         if (s[0] == s[1] && s[0] == s[2] && s[0] == s[3] && !IsConst(s[0]))
            return true;
         if (first && s == Swizzle{Ch::Z, Ch::W, Ch::X, Ch::Y})
            return true;
         return false;
      };
      auto can_src0 = [&](const Operand &o) {
         return o.f16 && o.mod == Mod::None &&
                (o.reg.bank == Bank::Temp || o.reg.bank == Bank::PrimAttr ||
                 o.reg.bank == Bank::Virtual) &&
                is_mad16_swz(o.swz, true);
      };
      auto can_src12 = [&](const Operand &o) {
         return o.f16 && o.mod == Mod::None &&
                o.reg.bank != Bank::Internal &&
                (o.reg.bank != Bank::Const || o.reg.n == 0) &&
                is_mad16_swz(o.swz, false);
      };
      if (!can_src0(a) && can_src0(b))
         std::swap(a, b);
      if (can_src0(a) && can_src12(b) && can_src12(c)) {
         Operand r = Fresh(2);
         const uint8_t m16 = n > 2 ? 3 : 1;
         r.f16 = true;
         r.swz = XYZW;
         e.Mad16({Pair(r.reg, 0), m16}, Direct16(a), Direct16(b), Direct16(c));
         Define(d, r);
         return true;
      }
      Operand prod = Binary16(VecOp::Mul, a, b, n);
      Operand sum = Binary16(VecOp::Add, prod, c, n);
      Unref(prod);
      Define(d, sum);
      return true;
   }
   case nir_op_fdot4: {
      std::vector<Operand> tmps;
      Operand a = AluSrc16(alu, 0, 4);
      const Src sb = Materialize16(AluSrc16(alu, 1, 4), 4, tmps);
      Operand r = Fresh(2);
      r.f16 = true;
      r.swz = XXXX;
      e.Vec16(VecOp::Dp, {Pair(r.reg, 0), 0x1}, Direct16(a), sb);
      for (Operand &t : tmps)
         Unref(t);
      Define(d, r);
      return true;
   }
   case nir_op_frcp:
   case nir_op_frsq:
   case nir_op_fexp2:
   case nir_op_flog2: {
      if (n != 1)
         return false;
      Operand s = AluSrc16(alu, 0, 1);
      if (!s.f16 || s.reg.bank == Bank::Const || s.reg.bank == Bank::Internal || IsConst(s.swz[0]))
         return false;
      const CompOp op = alu->op == nir_op_frcp ? CompOp::Rcp :
                        alu->op == nir_op_frsq ? CompOp::Rsq :
                        alu->op == nir_op_fexp2 ? CompOp::Exp : CompOp::Log;
      Operand r = Fresh(2);
      r.f16 = true;
      r.swz = XXXX;
      e.Comp16(op, {Pair(r.reg, 0), 0x1}, {Pair(s.reg, 0), XYZW, s.mod},
               static_cast<uint8_t>(s.swz[0]), true, true);
      Define(d, r);
      return true;
   }
   default:
      return false;
   }
}

/* o as plain words: a float modifier (a negated or absolute value, a negated constant such as
 * -2.0) applied by the float unit into a register of its own, for the integer and bitwise
 * units that read words as they are (a stored value) */
Operand
Tx::Unmodified(const Operand &o, unsigned comps)
{
   if (o.mod == Mod::None)
      return o;
   Operand r = Fresh(comps);

   Materialize(I0, o);
   Store(r.reg, static_cast<uint8_t>((1u << comps) - 1), I0);
   return r;
}

void
Tx::Store(Reg quad, uint8_t mask, Reg internal)
{
   if (mask & 0x3)
      e.MoveInternal({Pair(quad, 0), static_cast<uint8_t>(mask & 0x3)}, {internal, XYZW});
   if (mask & 0xc)
      e.MoveInternal({Pair(quad, 1), static_cast<uint8_t>(mask >> 2)}, {internal, ZWZW});
}

/* Component `comp` of o into lane `bit` (1 or 2) of a unified-store pair */
void
Tx::MoveLane(Reg dst_pair, uint8_t bit, const Operand &o, unsigned comp, Pred pred)
{
   const Ch ch = o.swz[comp];
   Src src;

   if (IsConst(ch)) {
      static const uint8_t bank[] = {0, 2, 4, 12};      /* 0, 1, 2, 0.5 at lane x */

      src = {Reg::C(bank[static_cast<unsigned>(ch) - 4]), XXXX, o.mod};
   } else {
      src = {PairOf(o.reg, ch), (static_cast<unsigned>(ch) & 1) ? YYYY : XXXX, o.mod};
   }
   if (src.mod == Mod::None) {
      e.MoveInternal({dst_pair, bit}, {src.reg, src.swz}, pred);
   } else {
      e.Vec(VecOp::Mul, {dst_pair, bit}, src, ConstOne, pred);
   }
}

/* Components first.. of o into the lanes `mask` names of the quad at `quad`
 * (lane l takes component first + l): pairs that sit in one source pair in
 * order move whole, the rest lane by lane. */
void
Tx::StoreOperand(Reg quad, uint8_t mask, const Operand &o, unsigned first)
{
   for (unsigned h = 0; h < 2; h++) {
      const uint8_t m = static_cast<uint8_t>((mask >> (2 * h)) & 3);
      const unsigned c = 2 * h - first;         /* the component lane 2h takes */

      if (!m)
         continue;
      if (m == 3 && o.mod == Mod::None) {
         const Ch c0 = o.swz[c], c1 = o.swz[c + 1];

         if (!IsConst(c0) && !IsConst(c1) &&
             static_cast<unsigned>(c0) / 2 == static_cast<unsigned>(c1) / 2 &&
             (c0 == c1 || (static_cast<unsigned>(c0) & 1) == 0)) {
            const Swizzle sw = c0 != c1 ? XYZW : (static_cast<unsigned>(c0) & 1) ? YYYY : XXXX;

            e.MoveInternal({Pair(quad, h), 3}, {PairOf(o.reg, c0), sw});
            continue;
         }
      }
      if (m & 1)
         MoveLane(Pair(quad, h), 1, o, c, Pred::None);
      if (m & 2)
         MoveLane(Pair(quad, h), 2, o, c + 1, Pred::None);
   }
}

Operand
Tx::Binary(VecOp op, const Operand &a, const Operand &b, unsigned comps)
{
   Operand d = Fresh(comps);
   /* the second source through i1: it takes neither a free swizzle nor a
    * negation, and only the first reads the unified store four wide */
   const Src sb = Materialize(I1, b);

   e.Vec(op, {I2, 0xf}, Direct(a), sb);
   Store(d.reg, static_cast<uint8_t>((1u << comps) - 1), I2);
   return d;
}

/* A comparison's sources where its tests read them: a float one's in i0
 * and i1, an integer one's in their registers */
void
Tx::CmpPrepare(const Cmp &c)
{
   if (c.kind)
      return;
   Materialize(I0, c.a);
   Materialize(I1, c.b);
}

/* The comparison of lane `lane` into predicate pred_n (CmpPrepare first) */
void
Tx::CmpTest(const Cmp &c, uint8_t pred_n, unsigned lane)
{
   if (c.kind)
      IntTest(c, pred_n, lane);
   else
      e.Test(c.cond, pred_n, {I0}, static_cast<uint8_t>(lane), {I1}, false);
}

/* ---- 32-bit integers ----
 *
 * An integer is a 32-bit word in a register, which only the integer and
 * bitwise units and moves touch: the float unit's loads (a MUL by 1.0)
 * would flush the words that read as denormals.  The forms are the PowerVR
 * compiler's on this core (usc2 icvt_i32.c): IMA32 adds, subtracts and, in
 * two steps, multiplies; tests are the integer units' (Encoder::Test). */

Reg
Tx::IntLit(uint32_t v)
{
   return Reg::Sa(static_cast<uint8_t>(SaLiteral(&v, 1)));
}

/* A storage access's byte offset as an integer register: a literal the secondary attributes
 * had no room for (PlaceUniforms) built from the zero word and 7-bit immediates, in up to
 * three instructions; a temporary in tmps */
Reg
Tx::OffsetWord(nir_src &src, std::vector<Operand> &tmps)
{
   if (nir_src_is_const(src) && src.ssa->bit_size == 32) {
      const uint32_t c = nir_src_as_uint(src);

      for (const Lit &l : lits) {
         if (l.words != 2 || l.bits[0] != c || l.bits[1] || !l.built)
            continue;
         const unsigned shift = c ? static_cast<unsigned>(__builtin_ctz(c)) : 0;
         Operand t = Fresh(1);

         tmps.push_back(t);
         if ((c >> shift) <= 127) {
            e.Bitwise(BwOp::Or, t.reg, IOp::R(IntLit(0)), IOp::Imm(static_cast<uint8_t>(c >> shift)));
            if (shift)
               e.Bitwise(BwOp::Shl, t.reg, IOp::R(t.reg), IOp::Imm(static_cast<uint8_t>(shift)));
         } else {
            e.Bitwise(BwOp::Or, t.reg, IOp::R(IntLit(0)), IOp::Imm(static_cast<uint8_t>(c >> 7)));
            e.Bitwise(BwOp::Shl, t.reg, IOp::R(t.reg), IOp::Imm(7));
            e.Bitwise(BwOp::Or, t.reg, IOp::R(t.reg), IOp::Imm(static_cast<uint8_t>(c & 127)));
         }
         return t.reg;
      }
   }
   return IntWork(IntReg(Value(src.ssa), 0), tmps);
}

/* An integer attribute's missing w: the integer 1, not the float constant's bits */
Operand
Tx::IntAttribOne(nir_intrinsic_instr *in, Operand r)
{
   const nir_alu_type t = nir_alu_type_get_base_type(nir_intrinsic_dest_type(in));
   bool one = false;

   if (t != nir_type_int && t != nir_type_uint)
      return r;
   for (unsigned c = 0; c < in->num_components; c++)
      one |= r.swz[c] == Ch::One;
   if (!one)
      return r;
   Operand v = Fresh(in->num_components);

   for (unsigned c = 0; c < in->num_components; c++)
      e.Bitwise(BwOp::Or, Reg{v.reg.bank, static_cast<uint16_t>(v.reg.n + c)},
                IOp::R(r.swz[c] == Ch::One ? IntLit(1) : IntReg(r, c)), IOp::Imm(0));
   return v;
}

/* The register holding lane c of o; a swizzle's constant as its float's bits */
Reg
Tx::IntReg(const Operand &o, unsigned c)
{
   static const float k[] = {0.0f, 1.0f, 2.0f, 0.5f};
   const Ch ch = o.swz[c];

   if (o.mod != Mod::None)
      Refuse("a float modifier on an integer");
   if (IsConst(ch)) {
      uint32_t bits;

      memcpy(&bits, &k[static_cast<unsigned>(ch) - 4], 4);
      return IntLit(bits);
   }
   if (o.reg.bank == Bank::Internal || o.reg.bank == Bank::Const)
      Refuse("an integer in an internal or constant register");
   return Reg{o.reg.bank, static_cast<uint16_t>(o.reg.n + static_cast<unsigned>(ch))};
}

/* Lane c of o as a word for the bitwise and integer units, a float
 * modifier (an fabs or fneg the operation reads as bits, as the flat
 * split's shifts read a flat output) applied to the sign bit in a
 * temporary */
Reg
Tx::IntBits(const Operand &o, unsigned c, std::vector<Operand> &tmps)
{
   Operand p = o;

   p.mod = Mod::None;
   const Reg r = IntReg(p, c);

   if (o.mod == Mod::None)
      return r;
   Operand t = Fresh(1);

   if (o.mod == Mod::Abs)
      e.Bitwise(BwOp::And, t.reg, IOp::R(r), IOp::R(IntLit(0x7fffffffu)));
   else if (o.mod == Mod::Neg)
      e.Bitwise(BwOp::Xor, t.reg, IOp::R(r), IOp::R(IntLit(0x80000000u)));
   else
      e.Bitwise(BwOp::Or, t.reg, IOp::R(r), IOp::R(IntLit(0x80000000u)));
   tmps.push_back(t);
   return t.reg;
}

/* r in a temporary or primary attribute (IMA32's first source) */
Reg
Tx::IntWork(Reg r, std::vector<Operand> &tmps)
{
   if (r.bank == Bank::Virtual || r.bank == Bank::Temp || r.bank == Bank::PrimAttr)
      return r;
   Operand t = Fresh(1);

   e.Bitwise(BwOp::Or, t.reg, IOp::R(r), IOp::Imm(0));
   tmps.push_back(t);
   return t.reg;
}

/*
 * An integer comparison of one lane into a predicate. Equality is XOR tested
 * for zero; an order is the sign of a - b with the overflow taken out,
 * d ^ ((a ^ b) & (d ^ a)), and unsigned operands with their top bits
 * flipped first.
 */
void
Tx::IntTest(const Cmp &c, uint8_t pred_n, unsigned lane)
{
   std::vector<Operand> tmps;
   Reg a = IntReg(c.a, lane), b = IntReg(c.b, lane);
   Cond cond = c.cond;

   if (cond == Cond::Eq || cond == Cond::Ne) {
      e.Test(cond, pred_n, {a}, 0, {b}, false, Pred::None, TestAlu::Xor);
      return;
   }
   if (cond == Cond::Gt || cond == Cond::Le) {
      std::swap(a, b);
      cond = cond == Cond::Gt ? Cond::Lt : Cond::Ge;
   }
   if (c.kind == 2) {
      const Reg top = IntLit(0x80000000u);
      Operand fa = Fresh(1), fb = Fresh(1);

      e.Bitwise(BwOp::Xor, fa.reg, IOp::R(a), IOp::R(top));
      e.Bitwise(BwOp::Xor, fb.reg, IOp::R(b), IOp::R(top));
      tmps.push_back(fa);
      tmps.push_back(fb);
      a = fa.reg;
      b = fb.reg;
   }
   Operand d = Fresh(1), x = Fresh(1), y = Fresh(1);

   e.Ima32(d.reg, IntWork(a, tmps), IOp::Imm(1), IOp::R(b), 0, true, true);
   e.Bitwise(BwOp::Xor, x.reg, IOp::R(a), IOp::R(b));
   e.Bitwise(BwOp::Xor, y.reg, IOp::R(d.reg), IOp::R(a));
   e.Bitwise(BwOp::And, x.reg, IOp::R(x.reg), IOp::R(y.reg));
   e.Bitwise(BwOp::Xor, x.reg, IOp::R(x.reg), IOp::R(d.reg));
   e.Test(cond, pred_n, {x.reg}, 0, {IntLit(0)}, false, Pred::None, TestAlu::Or);
   Unref(d);
   Unref(x);
   Unref(y);
   for (Operand &t : tmps)
      Unref(t);
}

/* Integers to floats: each lane's halves (VPCK from U16 and S16) as
 * hi x 65536 + lo, which rounds once */
Operand
Tx::IntToFloat(const Operand &o, unsigned comps, bool is_signed)
{
   const float k = 65536.0f;
   Operand r = Fresh(comps);

   for (unsigned l = 0; l < comps; l++) {
      const Reg x = IntReg(o, l);
      const Reg pair{x.bank, static_cast<uint16_t>(x.n & ~1u)};
      const uint8_t sel = static_cast<uint8_t>((x.n & 1) << 1);
      Operand lo = Fresh(1), hi = Fresh(1), t, f;

      FlushWait();
      e.UnpackInt(lo.reg, pair, sel, 3);
      e.UnpackInt(hi.reg, pair, static_cast<uint8_t>(sel | 1), is_signed ? 4 : 3);
      lo.swz = XXXX;
      hi.swz = XXXX;
      t = Binary(VecOp::Mul, hi, ConstVec(&k, 1), 1);
      f = Binary(VecOp::Add, t, lo, 1);
      f.swz = XXXX;
      StoreOperand(r.reg, static_cast<uint8_t>(1u << l), f);
      Unref(lo);
      Unref(hi);
      Unref(t);
      Unref(f);
   }
   return r;
}

/*
 * Floats to integers, truncated toward zero, in 16-bit halves as the
 * PowerVR compiler converts (usc2 ExpandCVTFLT2INTInstruction): hi =
 * floor(|x| / 65536) and lo = floor(|x| - 65536 hi) are packed to U16
 * halves and joined, and a signed result takes x's sign bit, (u ^ m) - m
 * with m = x >> 31 arithmetically.
 */
Operand
Tx::FloatToInt(const Operand &o, unsigned comps, bool is_signed)
{
   const float inv = 1.0f / 65536.0f, k = 65536.0f;
   Operand r = Fresh(comps);

   for (unsigned l = 0; l < comps; l++) {
      const Reg dst{r.reg.bank, static_cast<uint16_t>(r.reg.n + l)};
      Operand xl = o, xa, xv, sc, hf, prod, d, lf, hw, lw;
      bool own = false;

      for (unsigned c = 0; c < 4; c++)
         xl.swz[c] = o.swz[l];
      xa = xl;
      xa.mod = Mod::Abs;
      /* hi = floor(|x| / 65536), exact below 2^32 */
      sc = Binary(VecOp::Mul, xa, ConstVec(&inv, 1), 1);
      Materialize(I0, sc);
      Unref(sc);
      e.Vec(VecOp::Frc, {I1, 0xf}, {I0, XYZW}, {I0, XYZW});
      e.Vec(VecOp::Add, {I2, 0xf}, {I1, XYZW, Mod::Neg}, {I0, XYZW});
      hf = Fresh(1);
      Store(hf.reg, 0x1, I2);
      hf.swz = XXXX;
      /* lo = floor(|x| - 65536 hi), below 65536 */
      prod = Binary(VecOp::Mul, hf, ConstVec(&k, 1), 1);
      prod.mod = Mod::Neg;
      d = Binary(VecOp::Add, xa, prod, 1);
      prod.mod = Mod::None;
      Unref(prod);
      Materialize(I0, d);
      Unref(d);
      e.Vec(VecOp::Frc, {I1, 0xf}, {I0, XYZW}, {I0, XYZW});
      e.Vec(VecOp::Add, {I2, 0xf}, {I1, XYZW, Mod::Neg}, {I0, XYZW});
      lf = Fresh(1);
      Store(lf.reg, 0x1, I2);
      hw = Fresh(1);
      lw = Fresh(1);
      e.PackU16(hw.reg, hf.reg, 0);
      e.PackU16(lw.reg, lf.reg, 0);
      e.Bitwise(BwOp::Shl, hw.reg, IOp::R(hw.reg), IOp::Imm(16));
      e.Bitwise(BwOp::Shl, lw.reg, IOp::R(lw.reg), IOp::Imm(16));
      e.Bitwise(BwOp::Shr, lw.reg, IOp::R(lw.reg), IOp::Imm(16));
      if (!is_signed) {
         e.Bitwise(BwOp::Or, dst, IOp::R(hw.reg), IOp::R(lw.reg));
      } else {
         /* x's bits, its modifier applied */
         xv = xl;
         if (xv.mod != Mod::None) {
            xv = Fresh(1);
            StoreOperand(xv.reg, 0x1, xl);
            xv.swz = XXXX;
            own = true;
         }
         Operand m = Fresh(1);

         e.Bitwise(BwOp::Or, hw.reg, IOp::R(hw.reg), IOp::R(lw.reg));
         e.Bitwise(BwOp::Asr, m.reg, IOp::R(IntReg(xv, 0)), IOp::Imm(31));
         e.Bitwise(BwOp::Xor, hw.reg, IOp::R(hw.reg), IOp::R(m.reg));
         e.Ima32(dst, hw.reg, IOp::Imm(1), IOp::R(m.reg), 0, true, true);
         Unref(m);
         if (own)
            Unref(xv);
      }
      Unref(hf);
      Unref(lf);
      Unref(hw);
      Unref(lw);
   }
   return r;
}

/* The 32-bit integer operations; false for the rest (floats, the 1-bit
 * booleans' float forms) */
bool
Tx::IntAlu(nir_alu_instr *alu)
{
   const nir_op op = alu->op;
   const unsigned n = alu->def.num_components;
   const unsigned sbits = nir_op_infos[op].num_inputs ? alu->src[0].src.ssa->bit_size : 0;
   Operand r;

   switch (op) {
   case nir_op_ilt:
   case nir_op_ige:
   case nir_op_ieq:
   case nir_op_ine:
   case nir_op_ult:
   case nir_op_uge:
      if (sbits != 32 && sbits != 16)
         return false;   /* ieq and ine of booleans: the float form */
      {
         Operand sa = AluSrc(alu, 0, n), sb = AluSrc(alu, 1, n);
         if (sbits == 16) {
            const bool is_signed = op == nir_op_ilt || op == nir_op_ige;
            Operand ea = Fresh(n), eb = Fresh(n);
            for (unsigned l = 0; l < n; l++) {
               std::vector<Operand> tmps;
               const Reg ra = IntBits(sa, l, tmps);
               const Reg rb = IntBits(sb, l, tmps);
               const Reg da{ea.reg.bank, static_cast<uint16_t>(ea.reg.n + l)};
               const Reg db{eb.reg.bank, static_cast<uint16_t>(eb.reg.n + l)};
               if (is_signed) {
                  Operand ta = Fresh(1), tb = Fresh(1);
                  e.Bitwise(BwOp::Shl, ta.reg, IOp::R(ra), IOp::Imm(16));
                  e.Bitwise(BwOp::Asr, da, IOp::R(ta.reg), IOp::Imm(16));
                  e.Bitwise(BwOp::Shl, tb.reg, IOp::R(rb), IOp::Imm(16));
                  e.Bitwise(BwOp::Asr, db, IOp::R(tb.reg), IOp::Imm(16));
                  tmps.push_back(ta);
                  tmps.push_back(tb);
               } else {
                  e.Bitwise(BwOp::And, da, IOp::R(ra), IOp::R(IntLit(0xffffu)));
                  e.Bitwise(BwOp::And, db, IOp::R(rb), IOp::R(IntLit(0xffffu)));
               }
               for (Operand &t : tmps)
                  Unref(t);
            }
            read_temps.push_back(ea);
            read_temps.push_back(eb);
            sa = ea;
            sb = eb;
         }
         DefineCmp(&alu->def,
                   op == nir_op_ilt || op == nir_op_ult ? Cond::Lt :
                   op == nir_op_ige || op == nir_op_uge ? Cond::Ge :
                   op == nir_op_ieq ? Cond::Eq : Cond::Ne,
                   sa, sb,
                   op == nir_op_ult || op == nir_op_uge ? 2 : 1);
      }
      return true;
   case nir_op_i2i16:
   case nir_op_u2u16:
   case nir_op_u2u32: {
      Operand sa = AluSrc(alu, 0, n);
      r = Fresh(n);
      for (unsigned l = 0; l < n; l++) {
         std::vector<Operand> tmps;
         const Reg ra = IntBits(sa, l, tmps);
         const Reg dl{r.reg.bank, static_cast<uint16_t>(r.reg.n + l)};
         e.Bitwise(BwOp::And, dl, IOp::R(ra), IOp::R(IntLit(0xffffu)));
         for (Operand &t : tmps)
            Unref(t);
      }
      Define(&alu->def, r);
      return true;
   }
   case nir_op_i2i32: {
      Operand sa = AluSrc(alu, 0, n);
      if (sbits == 16) {
         r = Fresh(n);
         for (unsigned l = 0; l < n; l++) {
            std::vector<Operand> tmps;
            const Reg ra = IntBits(sa, l, tmps);
            const Reg dl{r.reg.bank, static_cast<uint16_t>(r.reg.n + l)};
            Operand t = Fresh(1);
            e.Bitwise(BwOp::Shl, t.reg, IOp::R(ra), IOp::Imm(16));
            e.Bitwise(BwOp::Asr, dl, IOp::R(t.reg), IOp::Imm(16));
            tmps.push_back(t);
            for (Operand &x : tmps)
               Unref(x);
         }
         Define(&alu->def, r);
         return true;
      }
      Ref(sa);
      Define(&alu->def, sa);
      return true;
   }
   case nir_op_i2f16:
   case nir_op_u2f16: {
      Operand sa = AluSrc(alu, 0, n);
      if (sbits == 16) {
         Operand ex = Fresh(n);
         for (unsigned l = 0; l < n; l++) {
            std::vector<Operand> tmps;
            const Reg ra = IntBits(sa, l, tmps);
            const Reg dl{ex.reg.bank, static_cast<uint16_t>(ex.reg.n + l)};
            if (op == nir_op_i2f16) {
               Operand t = Fresh(1);
               e.Bitwise(BwOp::Shl, t.reg, IOp::R(ra), IOp::Imm(16));
               e.Bitwise(BwOp::Asr, dl, IOp::R(t.reg), IOp::Imm(16));
               tmps.push_back(t);
            } else {
               e.Bitwise(BwOp::And, dl, IOp::R(ra), IOp::R(IntLit(0xffffu)));
            }
            for (Operand &x : tmps)
               Unref(x);
         }
         Operand f = IntToFloat(ex, n, op == nir_op_i2f16);
         Unref(ex);
         Operand h = ToF16(f, n);
         Unref(f);
         Define(&alu->def, h);
         return true;
      }
      Operand f = IntToFloat(sa, n, op == nir_op_i2f16);
      Operand h = ToF16(f, n);
      Unref(f);
      Define(&alu->def, h);
      return true;
   }
   case nir_op_f2i16:
   case nir_op_f2u16:
      Define(&alu->def, FloatToInt(AluSrc(alu, 0, n), n, op == nir_op_f2i16));
      return true;
   case nir_op_b2i16: {
      Operand b = AluSrc(alu, 0, n);
      r = Fresh(n);
      for (unsigned l = 0; l < n; l++)
         e.Bitwise(BwOp::Shr, Reg{r.reg.bank, static_cast<uint16_t>(r.reg.n + l)},
                   IOp::R(IntReg(b, l)), IOp::Imm(29));
      Define(&alu->def, r);
      return true;
   }
   case nir_op_b2b1: {
      /* a boolean from memory: ~0 or 0 */
      Operand z;

      z.reg = IntLit(0);
      z.swz = XXXX;
      DefineCmp(&alu->def, Cond::Ne, AluSrc(alu, 0, n), z, 1);
      return true;
   }
   case nir_op_i2f32:
   case nir_op_u2f32: {
      Operand sa = AluSrc(alu, 0, n);
      if (sbits == 16) {
         Operand ex = Fresh(n);
         for (unsigned l = 0; l < n; l++) {
            std::vector<Operand> tmps;
            const Reg ra = IntBits(sa, l, tmps);
            const Reg dl{ex.reg.bank, static_cast<uint16_t>(ex.reg.n + l)};
            if (op == nir_op_i2f32) {
               Operand t = Fresh(1);
               e.Bitwise(BwOp::Shl, t.reg, IOp::R(ra), IOp::Imm(16));
               e.Bitwise(BwOp::Asr, dl, IOp::R(t.reg), IOp::Imm(16));
               tmps.push_back(t);
            } else {
               e.Bitwise(BwOp::And, dl, IOp::R(ra), IOp::R(IntLit(0xffffu)));
            }
            for (Operand &x : tmps)
               Unref(x);
         }
         Operand f = IntToFloat(ex, n, op == nir_op_i2f32);
         Unref(ex);
         Define(&alu->def, f);
         return true;
      }
      Define(&alu->def, IntToFloat(sa, n, op == nir_op_i2f32));
      return true;
   }
   case nir_op_f2i32:
   case nir_op_f2u32:
      Define(&alu->def, FloatToInt(AluSrc(alu, 0, n), n, op == nir_op_f2i32));
      return true;
   case nir_op_b2b32: {
      /* a 32-bit boolean (~0 or 0) from the float form: 1.0's bit 29 shifted to
       * the sign, then spread by an arithmetic shift */
      Operand b = AluSrc(alu, 0, n);
      Operand t = Fresh(n);

      r = Fresh(n);
      for (unsigned l = 0; l < n; l++) {
         e.Bitwise(BwOp::Shl, Reg{t.reg.bank, static_cast<uint16_t>(t.reg.n + l)},
                   IOp::R(IntReg(b, l)), IOp::Imm(2));
         e.Bitwise(BwOp::Asr, Reg{r.reg.bank, static_cast<uint16_t>(r.reg.n + l)},
                   IOp::R(IntReg(t, l)), IOp::Imm(31));
      }
      Define(&alu->def, r);
      return true;
   }
   case nir_op_b2i32: {
      /* the boolean's 1.0 (0x3f800000) or 0.0 shifted down to 1 or 0 */
      Operand b = AluSrc(alu, 0, n);

      r = Fresh(n);
      for (unsigned l = 0; l < n; l++)
         e.Bitwise(BwOp::Shr, Reg{r.reg.bank, static_cast<uint16_t>(r.reg.n + l)},
                   IOp::R(IntReg(b, l)), IOp::Imm(29));
      Define(&alu->def, r);
      return true;
   }
   case nir_op_imin:
   case nir_op_imax:
   case nir_op_umin:
   case nir_op_umax: {
      Cmp p;
      Operand a = AluSrc(alu, 0, n), b = AluSrc(alu, 1, n);
      const bool is_unsigned = op == nir_op_umin || op == nir_op_umax;

      if (alu->def.bit_size == 16) {
         Operand ea = Fresh(n), eb = Fresh(n);
         for (unsigned l = 0; l < n; l++) {
            std::vector<Operand> tmps;
            const Reg ra = IntBits(a, l, tmps);
            const Reg rb = IntBits(b, l, tmps);
            const Reg da{ea.reg.bank, static_cast<uint16_t>(ea.reg.n + l)};
            const Reg db{eb.reg.bank, static_cast<uint16_t>(eb.reg.n + l)};
            if (!is_unsigned) {
               Operand ta = Fresh(1), tb = Fresh(1);
               e.Bitwise(BwOp::Shl, ta.reg, IOp::R(ra), IOp::Imm(16));
               e.Bitwise(BwOp::Asr, da, IOp::R(ta.reg), IOp::Imm(16));
               e.Bitwise(BwOp::Shl, tb.reg, IOp::R(rb), IOp::Imm(16));
               e.Bitwise(BwOp::Asr, db, IOp::R(tb.reg), IOp::Imm(16));
               tmps.push_back(ta);
               tmps.push_back(tb);
            } else {
               e.Bitwise(BwOp::And, da, IOp::R(ra), IOp::R(IntLit(0xffffu)));
               e.Bitwise(BwOp::And, db, IOp::R(rb), IOp::R(IntLit(0xffffu)));
            }
            for (Operand &t : tmps)
               Unref(t);
         }
         read_temps.push_back(ea);
         read_temps.push_back(eb);
         a = ea;
         b = eb;
      }
      p.cond = Cond::Lt;
      p.a = a;
      p.b = b;
      p.kind = is_unsigned ? 2 : 1;
      r = op == nir_op_imin || op == nir_op_umin ? Select(p, a, b, n) : Select(p, b, a, n);
      Define(&alu->def, r);
      return true;
   }
   default:
      break;
   }
   if (alu->def.bit_size != 32 && alu->def.bit_size != 16)
      return false;
   switch (op) {
   case nir_op_iadd:
   case nir_op_isub:
   case nir_op_ineg:
   case nir_op_imul:
   case nir_op_ishl:
   case nir_op_ishr:
   case nir_op_ushr:
   case nir_op_iand:
   case nir_op_ior:
   case nir_op_ixor:
   case nir_op_inot:
      break;
   default:
      return false;
   }
   r = Fresh(n);
   for (unsigned l = 0; l < n; l++) {
      std::vector<Operand> tmps;
      const Reg d{r.reg.bank, static_cast<uint16_t>(r.reg.n + l)};
      const Reg a = IntBits(AluSrc(alu, 0, n), l, tmps);
      const Reg b = nir_op_infos[op].num_inputs > 1 ? IntBits(AluSrc(alu, 1, n), l, tmps) : a;

      switch (op) {
      case nir_op_iadd:
         e.Ima32(d, IntWork(a, tmps), IOp::Imm(1), IOp::R(b), 0, false, true);
         break;
      case nir_op_isub:
         e.Ima32(d, IntWork(a, tmps), IOp::Imm(1), IOp::R(b), 0, true, true);
         break;
      case nir_op_ineg: {
         /* ~a + 1 */
         Operand t = Fresh(1);

         e.Bitwise(BwOp::Xor, t.reg, IOp::R(a), IOp::R(IntLit(0xffffffffu)));
         e.Ima32(d, t.reg, IOp::Imm(1), IOp::Imm(1), 0, false, true);
         tmps.push_back(t);
         break;
      }
      case nir_op_imul: {
         /* a x lo16(b), then (a x hi16(b) << 16) + that */
         Operand t = Fresh(1);
         const Reg aw = IntWork(a, tmps);

         e.Ima32(t.reg, aw, IOp::R(b), IOp::Imm(0), 0, false, true);
         e.Ima32(d, aw, IOp::R(b), IOp::R(t.reg), 1, false, true);
         tmps.push_back(t);
         break;
      }
      case nir_op_ishl:
      case nir_op_ishr:
      case nir_op_ushr: {
         /* the count modulo bit_size (NIR's shifts): the hardware's give 0 from 32 */
         const BwOp bw = op == nir_op_ishl ? BwOp::Shl : op == nir_op_ishr ? BwOp::Asr : BwOp::Shr;
         const uint8_t smask = alu->def.bit_size == 16 ? 15 : 31;
         Reg src_a = a;
         if (alu->def.bit_size == 16 && op != nir_op_ishl) {
            Operand ex = Fresh(1);
            if (op == nir_op_ishr) {
               Operand sh = Fresh(1);
               e.Bitwise(BwOp::Shl, sh.reg, IOp::R(a), IOp::Imm(16));
               e.Bitwise(BwOp::Asr, ex.reg, IOp::R(sh.reg), IOp::Imm(16));
               tmps.push_back(sh);
            } else {
               e.Bitwise(BwOp::And, ex.reg, IOp::R(a), IOp::R(IntLit(0xffffu)));
            }
            tmps.push_back(ex);
            src_a = ex.reg;
         }
         nir_const_value *cv = nir_src_as_const_value(alu->src[1].src);

         if (cv) {
            e.Bitwise(bw, d, IOp::R(src_a), IOp::Imm(static_cast<uint8_t>(
                         nir_const_value_as_uint(cv[alu->src[1].swizzle[l]],
                                                 alu->src[1].src.ssa->bit_size) & smask)));
         } else {
            Operand t = Fresh(1);

            e.Bitwise(BwOp::And, t.reg, IOp::R(b), IOp::Imm(smask));
            e.Bitwise(bw, d, IOp::R(src_a), IOp::R(t.reg));
            tmps.push_back(t);
         }
         break;
      }
      case nir_op_iand:
         e.Bitwise(BwOp::And, d, IOp::R(a), IOp::R(b));
         break;
      case nir_op_ior:
         e.Bitwise(BwOp::Or, d, IOp::R(a), IOp::R(b));
         break;
      case nir_op_ixor:
         e.Bitwise(BwOp::Xor, d, IOp::R(a), IOp::R(b));
         break;
      case nir_op_inot:
         e.Bitwise(BwOp::Xor, d, IOp::R(a), IOp::R(IntLit(0xffffffffu)));
         break;
      default:
         break;
      }
      for (Operand &t : tmps)
         Unref(t);
   }
   Define(&alu->def, r);
   return true;
}

/* The comparison's value: 1.0 where it holds, 0.0 elsewhere */
Operand
Tx::ToFloat(const Cmp &c, unsigned comps)
{
   Operand d = Fresh(comps);

   CmpPrepare(c);
   for (unsigned l = 0; l < comps; l++) {
      const Dst lane{Pair(d.reg, l / 2), static_cast<uint8_t>(1u << (l & 1))};

      CmpTest(c, 2, l);
      e.MoveInternal(lane, ConstZero);
      e.MoveInternal(lane, ConstOne, Pred::P2);
   }
   return d;
}

/* c ? x : y by component */
Operand
Tx::Select(const Cmp &c, const Operand &x, const Operand &y, unsigned comps)
{
   Operand d = Fresh(comps);

   CmpPrepare(c);
   for (unsigned l = 0; l < comps; l++) {
      const Reg pair = Pair(d.reg, l / 2);
      const uint8_t bit = static_cast<uint8_t>(1u << (l & 1));

      CmpTest(c, 2, l);
      MoveLane(pair, bit, y, l, Pred::None);
      MoveLane(pair, bit, x, l, Pred::P2);
   }
   return d;
}

Operand
Tx::ConstVec(const float *v, unsigned comps)
{
   Operand o;
   uint32_t bits[4];
   const unsigned words = LiteralWords(v, comps, bits);
   bool negative;

   /* the constants a swizzle names, all positive or (none of them zero) all
    * negative */
   if (!words) {
      SwizzleConst(v, comps, &negative);
      for (unsigned c = 0; c < 4; c++) {
         const float f = v[c < comps ? c : 0];
         const float m = f < 0 ? -f : f;

         o.swz[c] = m == 0.0f ? Ch::Zero : m == 1.0f ? Ch::One : m == 2.0f ? Ch::Two : Ch::Half;
      }
      o.mod = negative ? Mod::Neg : Mod::None;
      return o;
   }
   o.reg = Reg::Sa(static_cast<uint8_t>(SaLiteral(bits, words)));
   for (unsigned c = 0; c < 4; c++)
      o.swz[c] = static_cast<Ch>(c < comps ? c : 0);
   return o;
}

/* o with every component a register's channel and no modifier (a copy in a
 * quad of its own when it is not); one reference either way */
Operand
Tx::InRegisters(const Operand &o, unsigned comps)
{
   bool plain = o.mod == Mod::None;

   for (unsigned c = 0; c < comps; c++)
      plain &= !IsConst(o.swz[c]);
   if (plain) {
      Ref(o);
      return o;
   }
   Operand d = Fresh(comps);

   StoreOperand(d.reg, static_cast<uint8_t>((1u << comps) - 1), o);
   return d;
}

void
Tx::Alu(nir_alu_instr *alu)
{
   nir_def *d = &alu->def;
   const unsigned n = d->num_components;
   const uint8_t mask = static_cast<uint8_t>((1u << n) - 1);
   Operand a, b, c, r;
   Cmp p;

   FlushWait();
   if (IntAlu(alu))
      return;
   if (TryAlu16(alu))
      return;
   switch (alu->op) {
   case nir_op_mov:
      if (AluCmp(alu, 0, n, p)) {
         DefineCmp(d, p.cond, p.a, p.b, p.kind);
         return;
      }
      r = AluSrc(alu, 0, n);
      Ref(r);
      break;
   case nir_op_b2f32:
      r = AluSrc(alu, 0, n);
      Ref(r);
      break;
   case nir_op_fneg:
      r = AluSrc(alu, 0, n);
      r.mod = Negated(r.mod);
      Ref(r);
      break;
   case nir_op_fabs:
      r = AluSrc(alu, 0, n);
      r.mod = Mod::Abs;
      Ref(r);
      break;

   case nir_op_vec2:
   case nir_op_vec3:
   case nir_op_vec4: {
      Operand lane[4];
      bool one = true, have = false;

      /* components of one quad under one modifier, and constants: an operand */
      for (unsigned i = 0; i < n; i++) {
         lane[i] = AluSrc(alu, i, 1);
         if (IsConst(lane[i].swz[0])) {
            one &= lane[i].mod == Mod::None;
         } else if (!have) {
            r = lane[i];
            have = true;
         } else {
            one &= lane[i].reg.bank == r.reg.bank && lane[i].reg.n == r.reg.n &&
                   lane[i].mod == r.mod;
         }
      }
      if (one && (!have || r.mod == Mod::None || n == 0)) {
         for (unsigned i = 0; i < 4; i++)
            r.swz[i] = lane[i < n ? i : 0].swz[0];
         if (!have) {
            r.reg = Reg::C(0);
            r.mod = Mod::None;
            r.quad = -1;
         }
         Ref(r);
         break;
      }
      if (one) {
         /* a modifier on the register components: fine unless a constant
          * would take it too */
         bool consts = false;

         for (unsigned i = 0; i < n; i++)
            consts |= IsConst(lane[i].swz[0]);
         if (!consts) {
            for (unsigned i = 0; i < 4; i++)
               r.swz[i] = lane[i < n ? i : 0].swz[0];
            Ref(r);
            break;
         }
      }
      r = Fresh(n);
      for (unsigned i = 0; i < n; i++)
         MoveLane(Pair(r.reg, i / 2), static_cast<uint8_t>(1u << (i & 1)), lane[i], 0,
                  Pred::None);
      break;
   }

   case nir_op_fadd:
      r = Binary(VecOp::Add, AluSrc(alu, 0, n), AluSrc(alu, 1, n), n);
      break;
   case nir_op_fsub:
      b = AluSrc(alu, 1, n);
      b.mod = Negated(b.mod);
      r = Binary(VecOp::Add, b, AluSrc(alu, 0, n), n);
      break;
   case nir_op_fmul:
      r = Binary(VecOp::Mul, AluSrc(alu, 0, n), AluSrc(alu, 1, n), n);
      break;
   case nir_op_fmin:
   case nir_op_iand:
      r = Binary(VecOp::Min, AluSrc(alu, 0, n), AluSrc(alu, 1, n), n);
      break;
   case nir_op_fmax:
   case nir_op_ior:
      r = Binary(VecOp::Max, AluSrc(alu, 0, n), AluSrc(alu, 1, n), n);
      break;

   case nir_op_ffma: {
      a = AluSrc(alu, 0, n);
      const Src sb = Materialize(I0, AluSrc(alu, 1, n));
      const Src sc = Materialize(I1, AluSrc(alu, 2, n));
      /* the multiply-add's first source only has the table swizzles */
      const Src sa = InVec4Tables(a.swz) ? Direct(a) : Materialize(I2, a);

      r = Fresh(n);
      e.Mad({I2, 0xf}, sa, sb, sc, true);
      Store(r.reg, mask, I2);
      break;
   }

   case nir_op_fdot2:
   case nir_op_fdot3:
   case nir_op_fdot4: {
      const unsigned w = alu->op == nir_op_fdot2 ? 2 : alu->op == nir_op_fdot3 ? 3 : 4;

      a = AluSrc(alu, 0, w);
      b = AluSrc(alu, 1, w);
      if (w == 2) {
         /* a three-wide dot whose third lane is 0 in both sources (-0 and
          * |0| are 0): 0 times the second source's repeated x is NaN where
          * that x is infinite (dEQP precision length, distance) */
         a.swz[2] = Ch::Zero;
         b.swz[2] = Ch::Zero;
      }
      const Src sb = Materialize(I1, b);

      r = Fresh(1);
      e.Dot({Pair(r.reg, 0), 0x1}, Direct(a), sb, w == 4);
      break;
   }

   case nir_op_ffract: {
      const Src sa = Materialize(I0, AluSrc(alu, 0, n));

      r = Fresh(n);
      e.Vec(VecOp::Frc, {I2, 0xf}, sa, sa);
      Store(r.reg, mask, I2);
      break;
   }
   case nir_op_ffloor: {
      const Src sa = Materialize(I0, AluSrc(alu, 0, n));

      r = Fresh(n);
      e.Vec(VecOp::Frc, {I1, 0xf}, sa, sa);
      e.Vec(VecOp::Add, {I2, 0xf}, {I1, XYZW, Mod::Neg}, sa);
      Store(r.reg, mask, I2);
      break;
   }
   case nir_op_fceil: {
      /* ceil(a) = a + fract(-a) */
      a = AluSrc(alu, 0, n);
      a.mod = Negated(a.mod);
      const Src sn = Materialize(I0, a);

      r = Fresh(n);
      e.Vec(VecOp::Frc, {I1, 0xf}, sn, sn);
      e.Vec(VecOp::Add, {I2, 0xf}, {I0, XYZW, Mod::Neg}, {I1, XYZW});
      Store(r.reg, mask, I2);
      break;
   }
   case nir_op_ftrunc: {
      /* f = floor(|a|); min(f, max(-f, a)) is f where a >= 0, -f below */
      Materialize(I0, AluSrc(alu, 0, n));
      r = Fresh(n);
      e.Vec(VecOp::Frc, {I1, 0xf}, {I0, XYZW, Mod::Abs}, {I0, XYZW, Mod::Abs});
      e.Vec(VecOp::Add, {I1, 0xf}, {I1, XYZW, Mod::Neg}, {I0, XYZW, Mod::Abs});
      e.Vec(VecOp::Max, {I2, 0xf}, {I1, XYZW, Mod::Neg}, {I0, XYZW});
      e.Vec(VecOp::Min, {I2, 0xf}, {I1, XYZW}, {I2, XYZW});
      Store(r.reg, mask, I2);
      break;
   }
   case nir_op_fround_even:
      /* floor(a + 0.5): ties round up, not to even */
      r = Fresh(n);
      e.Vec(VecOp::Add, {I0, 0xf}, Direct(AluSrc(alu, 0, n)), {Reg::C(12), XXXX});
      e.Vec(VecOp::Frc, {I1, 0xf}, {I0, XYZW}, {I0, XYZW});
      e.Vec(VecOp::Add, {I2, 0xf}, {I1, XYZW, Mod::Neg}, {I0, XYZW});
      Store(r.reg, mask, I2);
      break;
   case nir_op_fsign:
      Materialize(I0, AluSrc(alu, 0, n));
      r = Fresh(n);
      for (unsigned l = 0; l < n; l++) {
         const Dst lane{Pair(r.reg, l / 2), static_cast<uint8_t>(1u << (l & 1))};

         e.MoveInternal(lane, ConstZero);
         e.Test(Cond::Gt, 2, {I0}, static_cast<uint8_t>(l), ConstZero, true);
         e.MoveInternal(lane, ConstOne, Pred::P2);
         e.Test(Cond::Lt, 2, {I0}, static_cast<uint8_t>(l), ConstZero, true);
         e.Vec(VecOp::Mul, lane, {Reg::C(2), XXXX, Mod::Neg}, ConstOne, Pred::P2);
      }
      break;

   case nir_op_frcp:
   case nir_op_frsq:
   case nir_op_fexp2:
   case nir_op_flog2: {
      const CompOp cop = alu->op == nir_op_frcp ? CompOp::Rcp :
                         alu->op == nir_op_frsq ? CompOp::Rsq :
                         alu->op == nir_op_fexp2 ? CompOp::Exp : CompOp::Log;
      const Mod mod = AluSrc(alu, 0, n).mod;

      /* one component a word, read from its pair in place */
      a = AluSrc(alu, 0, n);
      a.mod = Mod::None;
      a = InRegisters(a, n);
      r = Fresh(n);
      for (unsigned l = 0; l < n; l++)
         e.Comp(cop, {Pair(r.reg, l / 2), static_cast<uint8_t>(1u << (l & 1))},
                {PairOf(a.reg, a.swz[l]), XYZW, mod},
                static_cast<uint8_t>(static_cast<unsigned>(a.swz[l]) & 1));
      Unref(a);
      break;
   }

   /* comparisons stay pending */
   case nir_op_flt:
   case nir_op_fge:
   case nir_op_feq:
   case nir_op_fneu:
   case nir_op_ixor:
      DefineCmp(d, alu->op == nir_op_flt ? Cond::Lt : alu->op == nir_op_fge ? Cond::Ge :
                   alu->op == nir_op_feq ? Cond::Eq : Cond::Ne,
                AluSrc(alu, 0, n), AluSrc(alu, 1, n));
      return;
   case nir_op_inot:
      if (AluCmp(alu, 0, n, p)) {
         DefineCmp(d, Inverted(p.cond), p.a, p.b, p.kind);
         return;
      }
      /* 1 - b */
      a = AluSrc(alu, 0, n);
      a.mod = Negated(a.mod);
      b.swz = {Ch::One, Ch::One, Ch::One, Ch::One};
      r = Binary(VecOp::Add, a, b, n);
      break;
   case nir_op_ine:
   case nir_op_ieq: {
      /* on booleans: b != 0 is b, b == 0 is !b */
      const Cond cond = alu->op == nir_op_ine ? Cond::Ne : Cond::Eq;
      const float zero[4] = {0, 0, 0, 0};

      for (unsigned i = 0; i < 2; i++) {
         nir_const_value *cv = nir_src_as_const_value(alu->src[1 - i].src);
         bool zeros = cv != NULL;

         for (unsigned k = 0; zeros && k < n; k++)
            zeros = nir_const_value_as_uint(cv[alu->src[1 - i].swizzle[k]],
                                            alu->src[1 - i].src.ssa->bit_size) == 0;
         if (!zeros)
            continue;
         if (AluCmp(alu, i, n, p))
            DefineCmp(d, cond == Cond::Ne ? p.cond : Inverted(p.cond), p.a, p.b,
                      p.kind);
         else
            DefineCmp(d, cond, AluSrc(alu, i, n), ConstVec(zero, n));
         return;
      }
      DefineCmp(d, cond, AluSrc(alu, 0, n), AluSrc(alu, 1, n));
      return;
   }
   case nir_op_b2b1: {
      /* a boolean from memory (a bool uniform: 0.0 or 1.0 here) is b != 0 */
      const float zero[4] = {0, 0, 0, 0};

      DefineCmp(d, Cond::Ne, AluSrc(alu, 0, n), ConstVec(zero, n));
      return;
   }
   case nir_op_bcsel:
      a = AluSrc(alu, 1, n);
      b = AluSrc(alu, 2, n);
      if (!AluCmp(alu, 0, n, p)) {
         const float zero[4] = {0, 0, 0, 0};

         p.cond = Cond::Ne;
         p.a = AluSrc(alu, 0, n);
         p.b = ConstVec(zero, n);
      }
      r = Select(p, a, b, n);
      break;

   default: {
      char why[96];

      snprintf(why, sizeof(why), "ALU operation %s not supported",
               nir_op_infos[alu->op].name);
      Refuse(why);
   }
   }
   if (d->bit_size == 16 && !r.f16) {
      Operand h = ToF16(r, n);
      Unref(r);
      r = h;
   }
   Define(d, r);
}

void
Tx::LoadConst(nir_load_const_instr *lc)
{
   const unsigned n = lc->def.num_components;
   float v[4];
   uint32_t bits[4];
   unsigned words;
   bool alu_only;

   LoadConstValue(lc, v);
   words = LiteralWords(v, n, bits);
   if (words) {
      const Lit *l = FindLit(bits, words);

      /* read as itself alone (a slot, an offset), or built at each access: no register */
      if (!ValueReads(&lc->def, &alu_only) || (l && l->built))
         return;
      if (l && l->mem >= 0) {
         Define(&lc->def, MemLoad(SaLiteralBase(), 16u * static_cast<unsigned>(l->mem), n));
         /* ALU instructions wait for loads themselves; a store, an if or a texture read
          * reading it as a register may not */
         if (l->fixed)
            FlushWait();
         return;
      }
   }
   Operand c = ConstVec(v, n);
   if (lc->def.bit_size == 16 && !LoadConstIsInt16(lc)) {
      Operand h = ToF16(c, n);
      Unref(c);
      c = h;
   }
   Define(&lc->def, c);
}

static unsigned
ConstOffset(nir_src *src)
{
   nir_const_value *cv = nir_src_as_const_value(*src);

   if (!cv)
      Refuse("indirect addressing not supported");
   return cv[0].u32;
}

/*
 * A uniform slot from constant buffer 0's copy in memory, four words into a
 * quad of its own, waited for before the next use (as a texture read).  The
 * slot, clamped to its array when the index is known only at run time (no
 * read outside the copy), becomes a byte offset added to the base word in a
 * temporary, and the load reads at that address: psp2cgc's `pack.u16.f32`,
 * `mad.i32` and `lda32 [reg, 0x0]` in its primary programs.
 */
Operand
Tx::MemLoad(int base_sa, unsigned offset, unsigned comps)
{
   Operand r, at;
   Reg from = Reg::Sa(static_cast<uint8_t>(base_sa));

   if (offset & 3)
      Refuse("a load at an offset not a multiple of four bytes");
   FlushWait();
   r = Fresh(4);
   at = Fresh(1);
   /* base + 16 x row, at most 63 a step (mad.i32's immediate); the words
    * within the row as the load's immediate */
   for (unsigned left = offset / 16; ; ) {
      const unsigned step = std::min(left, 63u);

      e.MadI32(at.reg, sixteen.reg, static_cast<uint8_t>(step), from);
      from = at.reg;
      left -= step;
      if (!left)
         break;
   }
   e.Lda32(r.reg, at.reg, nullptr, static_cast<uint8_t>((offset & 15) / 4), 4, 0);
   Unref(at);
   wait_pending = true;
   for (unsigned c = 0; c < 4; c++)
      r.swz[c] = static_cast<Ch>(c < comps ? c : 0);
   return r;
}

Operand
Tx::UniformLoad(nir_intrinsic_instr *in)
{
   const unsigned base = static_cast<unsigned>(nir_intrinsic_base(in));
   const unsigned range = nir_intrinsic_range(in);
   const float lo = 0.0f, hi = static_cast<float>(range - 1), at = static_cast<float>(base);
   nir_const_value *cv = nir_src_as_const_value(in->src[0]);
   Operand r, off, t0, t1, t2, idx;

   if (cv) {
      const unsigned slot = base + cv[0].u32;

      sh->uniform_mem_slots = std::max(sh->uniform_mem_slots, slot + 1);
      return MemLoad(SaUniformBase(), slot * 16, in->num_components);
   }
   FlushWait();
   r = Fresh(4);
   /* the integer index as a float for the clamp and the pack */
   off = IntToFloat(Value(in->src[0].ssa), 1, true);
   if (!range || base + range > 256)
      Refuse("uniform array past slot 255");
   sh->uniform_mem_slots = std::max(sh->uniform_mem_slots, base + range);
   t0 = Binary(VecOp::Max, off, ConstVec(&lo, 1), 1);
   Unref(off);
   t1 = Binary(VecOp::Min, t0, ConstVec(&hi, 1), 1);
   Unref(t0);
   t2 = base ? Binary(VecOp::Add, t1, ConstVec(&at, 1), 1) : t1;
   if (base)
      Unref(t1);
   idx = Fresh(1);
   PackLow16(idx.reg, t2.reg);
   Unref(t2);
   e.MadI32(idx.reg, idx.reg, 16, Reg::Sa(static_cast<uint8_t>(SaUniformBase())));
   e.Lda32(r.reg, idx.reg, nullptr, 0, 4, 0);
   Unref(idx);
   wait_pending = true;
   for (unsigned c = 0; c < 4; c++)
      r.swz[c] = static_cast<Ch>(c < in->num_components ? c : 0);
   return r;
}

/*
 * Four words of a uniform block from its byte offset (an integer, converted
 * to a float for the clamp), clamped to the bound buffer (the last word a
 * load may start at is a secondary attribute the draw fills): the same pack,
 * mad.i32 and lda32 as a default uniform's, by 1 onto the block's base word.
 */
Operand
Tx::UboLoad(nir_intrinsic_instr *in)
{
   nir_const_value *bi = nir_src_as_const_value(in->src[0]);
   const float lo = 0.0f;
   Operand r, off, limit, t0, t1, idx;
   unsigned slot;

   if (!bi)
      Refuse("a uniform block indexed at run time");
   /* block n is constant buffer n + 1 (no nir_lower_uniforms_to_ubo) */
   slot = bi[0].u32 + 1;
   if (slot >= SGX_MAX_UBOS)
      Refuse("uniform block out of range");
   if (nir_const_value *oc = nir_src_as_const_value(in->src[1])) {
      /* at a constant offset: no clamp, the draw gives the block memory
       * as far as these loads read (sgx_shader.ubo_reach) */
      const unsigned off = oc[0].u32;

      sh->ubo_reach[slot] = std::max(sh->ubo_reach[slot], off + 4 * in->num_components);
      return MemLoad(SaUbo(SGX_SA_UBO_BASE, slot), off, in->num_components);
   }
   FlushWait();
   r = Fresh(4);
   off = IntToFloat(Value(in->src[1].ssa), 1, false);
   /* even: a float operand, which a vector operation addresses as a pair
    * (an odd word failed "cannot address a pair", dEQP ubo.random) */
   limit.reg = Reg::Sa(static_cast<uint8_t>(SaUbo(SGX_SA_UBO_LIMIT, slot, 2)));
   t0 = Binary(VecOp::Max, off, ConstVec(&lo, 1), 1);
   Unref(off);
   t1 = Binary(VecOp::Min, t0, limit, 1);
   Unref(t0);
   idx = Fresh(1);
   PackLow16(idx.reg, t1.reg);
   Unref(t1);
   e.MadI32(idx.reg, idx.reg, 1, Reg::Sa(static_cast<uint8_t>(SaUbo(SGX_SA_UBO_BASE, slot))));
   e.Lda32(r.reg, idx.reg, nullptr, 0, 4, 0);
   Unref(idx);
   wait_pending = true;
   for (unsigned c = 0; c < 4; c++)
      r.swz[c] = static_cast<Ch>(c < in->num_components ? c : 0);
   return r;
}

/*
 * A storage block's address at a load or store (ES 3.1, compute): the block's base from its
 * secondary attribute (SGX_SA_SSBO word `word`: 1, less one word, for lda32, which reads one
 * past; 0 for sta32) plus the byte offset, an integer, in one IMA32
 */
Reg
Tx::SsboAddress(nir_intrinsic_instr *in, unsigned bi, unsigned oi, unsigned word, Operand &at)
{
   nir_const_value *b = nir_src_as_const_value(in->src[bi]);
   std::vector<Operand> tmps;

   if (!b || b[0].u32 >= SGX_MAX_BLOCKS)
      Refuse("a storage block indexed at run time or out of range");
   sh->ssbo_mask |= 1u << b[0].u32;
   FlushWait();
   const Reg off = OffsetWord(in->src[oi], tmps);
   const Reg base = Reg::Sa(static_cast<uint8_t>(SaUbo(SGX_SA_SSBO, b[0].u32 << 2 | word)));

   at = Fresh(1);
   e.Ima32(at.reg, off, IOp::Imm(1), IOp::R(base), 0, false, false);
   for (Operand &o : tmps)
      Unref(o);
   return at.reg;
}

/* The stores so far accepted by the memory system before what follows (an invocation's
 * loads see its stores, ES 3.1 7.11) */
void
Tx::FenceStores()
{
   e.Idf(0);
   if (sh->stage == SGX_STAGE_FRAGMENT)
      e.Wdf(0);
   else
      e.WdfVertex(0);
   stores_unfenced = false;
}

/* One to four words of a storage block: one lda32 of four */
Operand
Tx::SsboLoad(nir_intrinsic_instr *in)
{
   Operand at, r;

   if (in->def.bit_size != 32)
      Refuse("a storage load not of 32-bit words");
   if (stores_unfenced)
      FenceStores();
   SsboAddress(in, 0, 1, 1, at);
   r = Fresh(4);
   /* past the core's data caches, which do not see stores (the SGX hardware notes) */
   e.Lda32(r.reg, at.reg, nullptr, 0, 4, 0, true);
   Unref(at);
   wait_pending = true;
   for (unsigned c = 0; c < 4; c++)
      r.swz[c] = static_cast<Ch>(c < in->num_components ? c : 0);
   return r;
}

/* The written words of a storage block, a sta32 each, their bits as they are (the bitwise
 * unit's moves: a float move would flush the words that read as denormals). The loads issued
 * before are waited for first: a stored value may be one still in flight, and a store must
 * not reach memory before an earlier load of its word reads it (ga25 gltest) */
void
Tx::SsboStore(nir_intrinsic_instr *in)
{
   const unsigned mask = nir_intrinsic_write_mask(in);
   const Operand value = Value(in->src[0].ssa);
   std::vector<Operand> tmps;
   Operand at;

   if (nir_src_bit_size(in->src[0]) != 32)
      Refuse("a storage store not of 32-bit words");
   FlushWait();
   const Operand v = Unmodified(value, in->num_components);
   if (value.mod != Mod::None)
      tmps.push_back(v);
   SsboAddress(in, 1, 2, 0, at);
   u_foreach_bit(c, mask) {
      Operand w = Fresh(1);

      e.Bitwise(BwOp::Or, w.reg, IOp::R(IntReg(v, c)), IOp::Imm(0));
      e.Sta32(at.reg, static_cast<uint8_t>(c), w.reg, 0);
      tmps.push_back(w);
   }
   Unref(at);
   for (Operand &o : tmps)
      Unref(o);
   sh->stores_memory = true;
   stores_unfenced = true;
}

/* The allocator's scratch on a spilling compile (sgx_compile_options spill): the buffer's
 * base, the LOCAL offset words of four lanes and a pipe's bytes (usse_ir.cpp SpillQuad), which
 * the draw fills from the scratch the lowering reports */
void
Tx::SpillScratch()
{
   if (!spill)
      return;
   e.scratch_sa = {SaUbo(SGX_SA_SCRATCH, 0, 1), SaUbo(SGX_SA_SCRATCH, 1, 1),
                   SaUbo(SGX_SA_SCRATCH, 2, 1), SaUbo(SGX_SA_SCRATCH, 3, 1),
                   SaUbo(SGX_SA_SCRATCH, 4, 1), SaUbo(SGX_SA_SCRATCH, 5, 1)};
   e.scratch_vertex = sh->stage == SGX_STAGE_VERTEX;
}

/* One to four words at a 32-bit address (sgx_nir.c's images, ES 3.1): one lda32 of four from
 * the address less one word (a fetch reads one word past), past the core's data caches */
Operand
Tx::GlobalLoad(nir_intrinsic_instr *in)
{
   std::vector<Operand> tmps;
   Operand at, r;

   if (in->def.bit_size != 32 || nir_src_bit_size(in->src[0]) != 32)
      Refuse("a global load not of 32-bit words at a 32-bit address");
   if (stores_unfenced)
      FenceStores();
   FlushWait();
   const Reg a = IntWork(IntReg(Value(in->src[0].ssa), 0), tmps);

   at = Fresh(1);
   e.Ima32(at.reg, a, IOp::Imm(1), IOp::R(IntLit(0xfffffffcu)), 0, false, false);
   for (Operand &o : tmps)
      Unref(o);
   r = Fresh(4);
   e.Lda32(r.reg, at.reg, nullptr, 0, 4, 0, true);
   Unref(at);
   wait_pending = true;
   for (unsigned c = 0; c < 4; c++)
      r.swz[c] = static_cast<Ch>(c < in->num_components ? c : 0);
   return r;
}

/* The written words at a 32-bit address, a sta32 each, after the loads before (as
 * SsboStore) */
void
Tx::GlobalStore(nir_intrinsic_instr *in)
{
   const unsigned mask = nir_intrinsic_write_mask(in);
   const Operand value = Value(in->src[0].ssa);
   std::vector<Operand> tmps;

   if (nir_src_bit_size(in->src[0]) != 32 || nir_src_bit_size(in->src[1]) != 32)
      Refuse("a global store not of 32-bit words at a 32-bit address");
   FlushWait();
   const Operand v = Unmodified(value, in->num_components);
   if (value.mod != Mod::None)
      tmps.push_back(v);
   const Reg a = IntWork(IntReg(Value(in->src[1].ssa), 0), tmps);

   u_foreach_bit(c, mask) {
      Operand w = Fresh(1);

      e.Bitwise(BwOp::Or, w.reg, IOp::R(IntReg(v, c)), IOp::Imm(0));
      e.Sta32(a, static_cast<uint8_t>(c), w.reg, 0);
      tmps.push_back(w);
   }
   for (Operand &o : tmps)
      Unref(o);
   sh->stores_memory = true;
   stores_unfenced = true;
}

/*
 * An atomic on the word at `at` (ES 3.1, compute: storage blocks and shared variables):
 * the word loaded past the caches, the operation, the store and its wait, between the
 * core's lock #1 and its release (the microkernel takes #7). A program with atomics runs a
 * vertex task an invocation (sh->atomics, psp2sgx_vertex_dms), so the lock alone keeps a
 * core's invocations apart. Returns the word before; `data` is the source of the operand
 * (a swap's comparand, then its value).
 */
Operand
Tx::MemAtomic(nir_intrinsic_instr *in, Reg at, unsigned data)
{
   const nir_atomic_op op = nir_intrinsic_atomic_op(in);
   const bool swap = in->intrinsic == nir_intrinsic_ssbo_atomic_swap ||
                     in->intrinsic == nir_intrinsic_global_atomic_swap;
   const Operand d = Value(in->src[data].ssa);
   Operand old, before, word, from;
   std::vector<Operand> tmps;
   Cmp p;

   if (in->def.bit_size != 32)
      Refuse("an atomic not on a 32-bit word");
   /* the aligned four words holding it (the fetch reads four, from the register's address
    * plus one word): never past a buffer, an image having no slack after it (an atomic on
    * an image's last texels faulted on the page after it, ga20-ga22) */
   from = Fresh(1);
   e.Bitwise(BwOp::Shr, from.reg, IOp::R(at), IOp::Imm(4));
   e.Ima32(from.reg, from.reg, IOp::Imm(16), IOp::R(IntLit(0xfffffffcu)), 0, false, false);
   old = Fresh(4);
   if (stores_unfenced)
      FenceStores();
   FlushWait();
   e.Lock(1);
   e.Lda32(old.reg, from.reg, nullptr, 0, 4, 0, true);
   Unref(from);
   wait_pending = true;
   FlushWait();
   /* the word's place among them */
   {
      Operand k = Fresh(1), sel;
      Cmp is;

      e.Bitwise(BwOp::Shr, k.reg, IOp::R(at), IOp::Imm(2));
      e.Bitwise(BwOp::And, k.reg, IOp::R(k.reg), IOp::Imm(3));
      before = old;
      for (unsigned c = 0; c < 4; c++)
         before.swz[c] = Ch::X;
      /* word j where k ^ j is 0: immediates and the zero literal every program has, no
       * literal of its own (a program of 40 atomics filled the secondary attributes) */
      for (unsigned j = 1; j < 4; j++) {
         Operand w = old, t = Fresh(1);

         for (unsigned c = 0; c < 4; c++)
            w.swz[c] = static_cast<Ch>(j);
         e.Bitwise(BwOp::Xor, t.reg, IOp::R(k.reg), IOp::Imm(static_cast<uint8_t>(j)));
         is.cond = Cond::Eq;
         is.a = t;
         is.b = Operand();
         is.b.reg = IntLit(0);
         is.kind = 2;
         sel = Select(is, w, before, 1);
         Unref(t);
         if (j > 1)
            Unref(before);
         before = sel;
      }
      Unref(k);
      Unref(old);
   }
   switch (op) {
   case nir_atomic_op_iadd:
      word = Fresh(1);
      e.Ima32(word.reg, IntWork(IntReg(before, 0), tmps), IOp::Imm(1), IOp::R(IntReg(d, 0)), 0,
              false, true);
      break;
   case nir_atomic_op_iand:
   case nir_atomic_op_ior:
   case nir_atomic_op_ixor:
      word = Fresh(1);
      e.Bitwise(op == nir_atomic_op_iand ? BwOp::And : op == nir_atomic_op_ior ? BwOp::Or : BwOp::Xor,
                word.reg, IOp::R(IntReg(before, 0)), IOp::R(IntReg(d, 0)));
      break;
   case nir_atomic_op_xchg:
      word = Fresh(1);
      e.Bitwise(BwOp::Or, word.reg, IOp::R(IntReg(d, 0)), IOp::Imm(0));
      break;
   case nir_atomic_op_imin:
   case nir_atomic_op_umin:
   case nir_atomic_op_imax:
   case nir_atomic_op_umax:
      p.cond = Cond::Lt;
      p.a = before;
      p.b = d;
      p.kind = op == nir_atomic_op_umin || op == nir_atomic_op_umax ? 2 : 1;
      word = op == nir_atomic_op_imin || op == nir_atomic_op_umin ? Select(p, before, d, 1)
                                                                  : Select(p, d, before, 1);
      break;
   case nir_atomic_op_cmpxchg:
      if (!swap)
         Refuse("an atomic operation not supported");
      p.cond = Cond::Eq;
      p.a = before;
      p.b = d;
      p.kind = 2;
      word = Select(p, Value(in->src[data + 1].ssa), before, 1);
      break;
   default:
      Refuse("an atomic operation not supported");
   }
   e.Sta32(at, 0, IntReg(word, 0), 0);
   e.Idf(0);
   e.WdfVertex(0);
   stores_unfenced = false;
   e.Release(1);
   Unref(word);
   for (Operand &o : tmps)
      Unref(o);
   sh->stores_memory = true;
   sh->atomics = true;
   return before;
}

/*
 * The index at place p of an indexed flat variant's indices (key
 * vs.flat_index): the word holding it, from SGX_SA_INDEX's address less
 * one word + p x size (one IMA32; 16-bit indices from a word-aligned
 * address, the half by the byte address's bit 1).  The load waits at once:
 * the index is an address's input.
 */
Operand
Tx::IndexLoad(nir_intrinsic_instr *in)
{
   const unsigned size = key->vs.flat_index;
   std::vector<Operand> tmps;

   if (key->stage != SGX_STAGE_VERTEX || (size != 2 && size != 4))
      Refuse("an index read outside an indexed flat variant");
   FlushWait();
   const Reg p = IntWork(IntReg(Value(in->src[0].ssa), 0), tmps);
   const Reg base = Reg::Sa(static_cast<uint8_t>(SaUbo(SGX_SA_INDEX, 0)));
   Operand at = Fresh(1), w = Fresh(4);

   e.Ima32(at.reg, p, IOp::Imm(static_cast<uint8_t>(size)), IOp::R(base), 0, false, true);
   for (Operand &o : tmps)
      Unref(o);
   sh->loads_indices = true;
   if (size == 4) {
      e.Lda32(w.reg, at.reg, nullptr, 0, 4, 0);
      Unref(at);
      wait_pending = true;
      FlushWait();
      w.swz = XXXX;
      return w;
   }

   Operand word = Fresh(1), sh16 = Fresh(1), t = Fresh(1), r = Fresh(1);

   e.Bitwise(BwOp::And, word.reg, IOp::R(at.reg), IOp::R(IntLit(0xfffffffcu)));
   e.Lda32(w.reg, word.reg, nullptr, 0, 4, 0);
   Unref(word);
   wait_pending = true;
   FlushWait();
   /* (w >> 8 (at & 2)) & 0xffff */
   e.Bitwise(BwOp::And, sh16.reg, IOp::R(at.reg), IOp::Imm(2));
   Unref(at);
   e.Bitwise(BwOp::Shl, sh16.reg, IOp::R(sh16.reg), IOp::Imm(3));
   e.Bitwise(BwOp::Shr, t.reg, IOp::R(w.reg), IOp::R(sh16.reg));
   Unref(sh16);
   Unref(w);
   e.Bitwise(BwOp::And, r.reg, IOp::R(t.reg), IOp::R(IntLit(0xffffu)));
   Unref(t);
   r.swz = XXXX;
   return r;
}

void
Tx::Intrinsic(nir_intrinsic_instr *in)
{
   Operand r;

   switch (in->intrinsic) {
   case nir_intrinsic_load_uniform: {
      nir_const_value *cv = nir_src_as_const_value(in->src[0]);
      const unsigned slot = static_cast<unsigned>(nir_intrinsic_base(in)) +
                            (cv ? cv[0].u32 : 0);

      if (!cv || uniform_mem[slot]) {
         Define(&in->def, UniformLoad(in));
         return;
      }
      r.reg = Reg::Sa(static_cast<uint8_t>(SaUniform(slot)));
      for (unsigned c = 0; c < 4; c++)
         r.swz[c] = static_cast<Ch>(c < in->num_components ? c : 0);
      Define(&in->def, r);
      return;
   }

   case nir_intrinsic_load_ubo:
      Define(&in->def, UboLoad(in));
      return;

   case nir_intrinsic_load_ssbo:
      Define(&in->def, SsboLoad(in));
      return;

   case nir_intrinsic_store_ssbo:
      SsboStore(in);
      return;

   case nir_intrinsic_load_global:
      Define(&in->def, GlobalLoad(in));
      return;

   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap: {
      Operand at;

      SsboAddress(in, 0, 1, 0, at);
      Define(&in->def, MemAtomic(in, at.reg, 2));
      Unref(at);
      return;
   }

   case nir_intrinsic_global_atomic:
   case nir_intrinsic_global_atomic_swap: {
      std::vector<Operand> tmps;

      if (nir_src_bit_size(in->src[0]) != 32)
         Refuse("a global atomic at a 64-bit address");
      FlushWait();
      const Reg a = IntWork(IntReg(Value(in->src[0].ssa), 0), tmps);

      Define(&in->def, MemAtomic(in, a, 1));
      for (Operand &o : tmps)
         Unref(o);
      return;
   }

   case nir_intrinsic_store_global:
      GlobalStore(in);
      return;

   case nir_intrinsic_barrier:
      /* an execution barrier splits the program (not yet); a memory one has
       * this invocation's stores land first */
      if (nir_intrinsic_execution_scope(in) != SCOPE_NONE)
         Refuse("a compute program's barrier()");
      if (stores_unfenced)
         FenceStores();
      return;

   case nir_intrinsic_get_ssbo_size: {
      nir_const_value *bi = nir_src_as_const_value(in->src[0]);

      if (!bi || bi[0].u32 >= SGX_MAX_BLOCKS)
         Refuse("a storage block indexed at run time or out of range");
      sh->ssbo_mask |= 1u << bi[0].u32;
      r.reg = Reg::Sa(static_cast<uint8_t>(SaUbo(SGX_SA_SSBO, bi[0].u32 << 2 | 2)));
      r.swz = XXXX;
      Define(&in->def, r);
      return;
   }

   case nir_intrinsic_load_sample_id: {
      /* per sample only (1x programs have it as a constant, sgx_nir.c
       * sgx_nir_lower_sample_vars): SampleIndex */
      if (!SampleRate())
         Refuse("a sample's index in a program not run per sample");
      r = SampleIndex();
      r.swz = XXXX;
      Define(&in->def, r);
      return;
   }

   case nir_intrinsic_load_sample_mask_in: {
      /* INSTANCEVALIDMASK (g20): 1 << the sample in a per-sample run (the Vita emulator
       * docs/sgx/isp.md); a pixel-rate run's taken as its covered samples */
      const unsigned n = SampleRate() ? key->fs.sample_rate : key->fs.pos_samples;
      if (n < 2)
         Refuse("gl_SampleMaskIn without the target's samples");
      r = Fresh(1);
      e.Bitwise(BwOp::And, r.reg, IOp::R(Reg::C(0x54)), IOp::Imm((1u << n) - 1));
      r.swz = XXXX;
      Define(&in->def, r);
      return;
   }

   case nir_intrinsic_load_front_face: {
      /* BFCONTROL (special register 16, the DDK's EURASIA_USE_SPECIAL_BANK_BFCONTROL): bit 0
       * set for triangles counter-clockwise in NDC, front with face_swap; a boolean is 1.0 or
       * 0.0 */
      if (key->stage != SGX_STAGE_FRAGMENT)
         Refuse("gl_FrontFacing outside a fragment program");
      Operand m = Fresh(1);

      r = Fresh(1);
      e.Bitwise(BwOp::Or, m.reg, IOp::R(Reg::C(0x40 + 16)), IOp::Imm(0));
      if (!key->fs.face_swap)
         e.Bitwise(BwOp::Xor, m.reg, IOp::R(m.reg), IOp::Imm(1));
      e.Bitwise(BwOp::Shl, m.reg, IOp::R(m.reg), IOp::Imm(31));
      e.Bitwise(BwOp::Asr, m.reg, IOp::R(m.reg), IOp::Imm(31));
      e.Bitwise(BwOp::And, r.reg, IOp::R(m.reg), IOp::R(IntLit(0x3f800000u)));
      Unref(m);
      r.swz = XXXX;
      Define(&in->def, r);
      return;
   }

   case nir_intrinsic_load_helper_invocation:
      /* an instance of the 2x2 block no pixel covers: 1.0 written in every instance, then
       * taken away again by an instruction that skips the invalid ones (SKIPINV) */
      if (key->stage != SGX_STAGE_FRAGMENT)
         Refuse("a helper invocation outside a fragment program");
      r = Fresh(1);
      e.force_skip = 0;
      e.Bitwise(BwOp::Or, r.reg, IOp::R(IntLit(0x3f800000u)), IOp::Imm(0));
      e.force_skip = 1;
      e.Bitwise(BwOp::Xor, r.reg, IOp::R(r.reg), IOp::R(IntLit(0x3f800000u)));
      e.force_skip = -1;
      Define(&in->def, r);
      return;

   case nir_intrinsic_load_vertex_id_zero_base:
   case nir_intrinsic_load_instance_id:
      /* IR0 or IR1, which the vertex PDS writes whole: the integer itself */
      r.reg = Reg::Pa(static_cast<uint8_t>(
         sh->sysval_pa + (in->intrinsic == nir_intrinsic_load_instance_id ? 2 : 0)));
      r.swz = XXXX;
      Define(&in->def, r);
      return;

   case nir_intrinsic_load_first_vertex:
      r.reg = Reg::Sa(static_cast<uint8_t>(SaUbo(SGX_SA_FIRST_VERTEX, 0)));
      Define(&in->def, r);
      return;

   case nir_intrinsic_load_base_instance:
      r.reg = Reg::Sa(static_cast<uint8_t>(SaUbo(SGX_SA_FIRST_INSTANCE, 0)));
      Define(&in->def, r);
      return;

   case nir_intrinsic_load_num_vertices:
      /* a geometry variant's: the draw's input primitives (sgx_nir_gs.c topo_place) */
      if (key->stage != SGX_STAGE_VERTEX || !key->vs.gs_id)
         Refuse("a draw's input primitives outside a geometry variant");
      r.reg = Reg::Sa(static_cast<uint8_t>(SaUbo(SGX_SA_GS_PRIMS, 0)));
      Define(&in->def, r);
      return;

   case nir_intrinsic_load_per_vertex_input: {
      /* another vertex's attribute (sgx_nir_provoking_flat_outputs): four
       * words from the stream the PDS fetches, at base + vertex x stride
       * (imul's two steps), the format's missing lanes as load_input's */
      const unsigned loc = static_cast<unsigned>(nir_intrinsic_base(in)) +
                           ConstOffset(&in->src[1]);
      std::vector<Operand> tmps;

      if (loc == SGX_INDEX_STREAM) {
         Define(&in->def, IndexLoad(in));
         return;
      }
      if (key->stage != SGX_STAGE_VERTEX || loc >= SGX_MAX_ATTRIBS ||
          nir_intrinsic_component(in) != 0)
         Refuse("another vertex's input outside a vertex program");
      FlushWait();
      const Reg v = IntWork(IntReg(Value(in->src[0].ssa), 0), tmps);
      const Reg stride = Reg::Sa(static_cast<uint8_t>(SaUbo(SGX_SA_ATTRIB, loc << 1 | 1)));
      const Reg base = Reg::Sa(static_cast<uint8_t>(SaUbo(SGX_SA_ATTRIB, loc << 1)));
      Operand t = Fresh(1), at = Fresh(1);

      e.Ima32(t.reg, v, IOp::R(stride), IOp::R(base), 0, false, true);
      e.Ima32(at.reg, v, IOp::R(stride), IOp::R(t.reg), 1, false, true);
      Unref(t);
      for (Operand &o : tmps)
         Unref(o);
      r = Fresh(4);
      e.Lda32(r.reg, at.reg, nullptr, 0, 4, 0);
      Unref(at);
      wait_pending = true;
      for (unsigned c = 0; c < 4; c++)
         r.swz[c] = c < key->vs.attrib_components[loc] ? static_cast<Ch>(c) :
                    c == 3 ? Ch::One : Ch::Zero;
      Define(&in->def, r);
      return;
   }

   case nir_intrinsic_load_input: {
      const unsigned comp = nir_intrinsic_component(in);
      const unsigned loc = static_cast<unsigned>(nir_intrinsic_base(in)) +
                           ConstOffset(&in->src[0]);

      if (key->stage == SGX_STAGE_VERTEX) {
         if (loc >= SGX_MAX_ATTRIBS)
            Refuse("too many vertex attributes");
         sh->attribs_read |= 1u << loc;
         r.reg = Reg::Pa(static_cast<uint8_t>(loc * 4));
         for (unsigned c = 0; c < 4; c++) {
            const unsigned k = comp + (c < in->num_components ? c : 0);

            r.swz[c] = k < key->vs.attrib_components[loc] ? static_cast<Ch>(k) :
                       k == 3 ? Ch::One : Ch::Zero;
         }
         r = IntAttribOne(in, r);
      } else {
         if (loc >= 64 || loc_map[loc] < 0)
            Refuse("fragment input without an iterator");
         r.reg = Reg::Pa(static_cast<uint8_t>(loc_map[loc]));
         for (unsigned c = 0; c < 4; c++)
            r.swz[c] = static_cast<Ch>(comp + (c < in->num_components ? c : 0));
      }
      Define(&in->def, r);
      return;
   }

   case nir_intrinsic_load_output: {
      /* a framebuffer read (EXT_shader_framebuffer_fetch, KHR_blend_equation_advanced's
       * lowering): the target's colour as the program started (TargetColour) */
      const unsigned loc = static_cast<unsigned>(nir_intrinsic_base(in)) +
                           ConstOffset(&in->src[0]);
      const unsigned comp = nir_intrinsic_component(in);

      if (key->stage != SGX_STAGE_FRAGMENT || !nir_intrinsic_io_semantics(in).fb_fetch_output)
         Refuse("an output read");
      if (loc >= 64 || out_map[loc] < 0)
         Refuse("a framebuffer read of a target not bound");
      Operand dst = TargetColour(static_cast<unsigned>(out_map[loc]));

      for (unsigned c = 0; c < 4; c++)
         dst.swz[c] = dst.swz[std::min(comp + c, 3u)];
      Define(&in->def, dst);
      return;
   }
   case nir_intrinsic_store_output: {
      const unsigned comp = nir_intrinsic_component(in);
      const unsigned mask = nir_intrinsic_write_mask(in) & ((1u << in->num_components) - 1);
      const unsigned loc = static_cast<unsigned>(nir_intrinsic_base(in)) +
                           ConstOffset(&in->src[1]);
      if (loc >= 64)
         Refuse("output location out of range");
      if (sh->pds_tex_f16 && in->src[0].ssa == &pds_tex->def) {
         /* FindPdsTex chose this store: the texel packed as it is */
         if (out_map[loc] < 0 || comp != 0 || mask != 0xf || has_color)
            Refuse("the F16 texel's store is not the whole colour");
         color = V(in->src[0].ssa).op;
         Ref(color);
         color_f16 = true;
         has_color = true;
         return;
      }
      Operand v = Value(in->src[0].ssa);

      FlushWait();
      if (key->stage == SGX_STAGE_FRAGMENT &&
          nir_intrinsic_io_semantics(in).location == FRAG_RESULT_DEPTH) {
         if (has_depth || comp != 0 || !(mask & 1))
            Refuse("a depth written twice or not in x");
         depth = v;
         Ref(depth);
         has_depth = true;
         return;
      }
      if (key->stage == SGX_STAGE_FRAGMENT) {
         const auto store_extra = [&](unsigned rt) {
            if (!has_extra[rt]) {
               const float zero[4] = {0, 0, 0, 0};

               extra[rt] = Fresh(4);
               StoreOperand(extra[rt].reg, 0xf, ConstVec(zero, 4));
               has_extra[rt] = true;
            }
            StoreOperand(extra[rt].reg, static_cast<uint8_t>(mask << comp), v, comp);
         };

         if (out_map[loc] < 0)
            return;
         if (out_map[loc] > 0) {
            store_extra(static_cast<unsigned>(out_map[loc]));
            return;
         }
         /* gl_FragColor (util_blitter's clears among them): the targets the program stores
          * too */
         if (static_cast<int>(loc) == color_all)
            for (unsigned rt = 1; rt < SGX_MAX_RTS; rt++)
               if (key->fs.rt[rt] != SGX_RT_PBE)
                  store_extra(rt);
         if (comp == 0 && mask == 0xf && !has_color) {
            color = v;
            Ref(color);
         } else {
            /* written in parts: gathered in a quad of its own */
            if (!has_color) {
               const float zero[4] = {0, 0, 0, 0};

               color = Fresh(4);
               StoreOperand(color.reg, 0xf, ConstVec(zero, 4));
            } else if (color.quad < 0 || quad_refs[color.quad] != 1 || color.mod != Mod::None ||
                       color.swz != XYZW) {
               Operand whole = Fresh(4);

               StoreOperand(whole.reg, 0xf, color);
               Unref(color);
               color = whole;
            }
            StoreOperand(color.reg, static_cast<uint8_t>(mask << comp), v, comp);
         }
         has_color = true;
      } else {
         const nir_io_semantics sem = nir_intrinsic_io_semantics(in);
         const int flat = static_cast<int>(sem.location) - VARYING_SLOT_VAR0;
         /* a split flat output's halves are no capture: its raw store,
          * kept for transform feedback (no_varying), is */
         const bool split = flat >= 0 && flat < 16 && (key->vs.flat_mask & (1u << flat));

         if (key->vs.xfb && (sem.no_varying || !split))
            XfbStore(sem.location, comp, mask, v);
         if (sem.no_varying || loc_map[loc] < 0)
            return;
         if (loc_map[loc] == 0)
            has_pos = true;
         StoreOperand(Reg::O(static_cast<uint8_t>(loc_map[loc])),
                      static_cast<uint8_t>(mask << comp), v, comp);
      }
      return;
   }

   case nir_intrinsic_ddx:
   case nir_intrinsic_ddx_fine:
   case nir_intrinsic_ddx_coarse:
   case nir_intrinsic_ddy:
   case nir_intrinsic_ddy_fine:
   case nir_intrinsic_ddy_coarse: {
      const bool y = in->intrinsic == nir_intrinsic_ddy ||
                     in->intrinsic == nir_intrinsic_ddy_fine ||
                     in->intrinsic == nir_intrinsic_ddy_coarse;
      const unsigned n = in->def.num_components;

      if (std::find(unhoisted.begin(), unhoisted.end(), &in->instr) != unhoisted.end())
         Refuse("a derivative under a branch the instances take apart, of a value "
                "computed under it");
      FlushWait();
      /* the source in pairs of the unified store: a derivative reads the
       * neighbours' registers, and an internal register is not one they
       * share (a vector's DSX of i0 gave 0 in every lane, dEQP derivate
       * vec2/vec4; a scalar's, copy-propagated to its pa register, was
       * right).  Instances that run on their own also take a sync section
       * (Tex), which keeps the unified store */
      Operand copy = Fresh(n);

      StoreOperand(copy.reg, static_cast<uint8_t>((1u << n) - 1),
                   Value(in->src[0].ssa));
      r = Fresh(n);
      if (divergent)
         e.NopSyncEnd();
      for (unsigned h = 0; 2 * h < n; h++) {
         const uint8_t m = static_cast<uint8_t>(((1u << n) - 1) >> (2 * h) & 3);
         const Src pair{Pair(copy.reg, h), XYZW};

         if (divergent && h == 0)
            e.SyncNext();
         e.Vec(y ? VecOp::Dsy : VecOp::Dsx, {Pair(r.reg, h), m}, pair, pair);
      }
      Unref(copy);
      Define(&in->def, r);
      return;
   }

   /* kills take effect at the end either way: terminate and demote are the
    * same here */
   case nir_intrinsic_terminate:
   case nir_intrinsic_terminate_if:
   case nir_intrinsic_demote:
   case nir_intrinsic_demote_if: {
      Operand k;

      FlushWait();
      if (in->intrinsic == nir_intrinsic_terminate || in->intrinsic == nir_intrinsic_demote) {
         const float one[4] = {1, 1, 1, 1};

         k = ConstVec(one, 1);
      } else {
         k = Value(in->src[0].ssa);
         Ref(k);
      }
      if (flow) {
         /* p1 stays only where p1 held and this kill does not */
         Materialize(I1, k);
         e.Test(Cond::Eq, 1, {I1}, 0, ConstZero, true, Pred::P1);
         Unref(k);
      } else if (has_kill) {
         Operand both = Binary(VecOp::Max, kill, k, 1);

         Unref(kill);
         Unref(k);
         kill = both;
      } else {
         kill = k;
      }
      has_kill = true;
      return;
   }

   /* the registers phis became (Run, nir_convert_from_ssa): a quad each
    * for the whole program, since loops read them round after round */
   case nir_intrinsic_decl_reg:
      if (nir_intrinsic_num_array_elems(in) ||
          (nir_intrinsic_bit_size(in) != 32 && nir_intrinsic_bit_size(in) != 16))
         Refuse("register array or not 16/32 bits");
      r = Fresh(nir_intrinsic_num_components(in));
      Ref(r);
      Define(&in->def, r);
      return;

   case nir_intrinsic_store_reg: {
      const unsigned mask = nir_intrinsic_write_mask(in) & ((1u << in->num_components) - 1);

      if (nir_intrinsic_base(in) || nir_intrinsic_legacy_fsat(in))
         Refuse("register store form not supported");
      Operand v = Value(in->src[0].ssa);

      FlushWait();
      StoreOperand(V(in->src[1].ssa).op.reg, static_cast<uint8_t>(mask), v);
      return;
   }

   case nir_intrinsic_load_reg: {
      const unsigned n = in->def.num_components;

      if (nir_intrinsic_base(in) || nir_intrinsic_legacy_fabs(in) ||
          nir_intrinsic_legacy_fneg(in))
         Refuse("register load form not supported");
      /* a copy: a store to the register before the last read of this
       * value must not change it */
      r = Fresh(n);
      StoreOperand(r.reg, static_cast<uint8_t>((1u << n) - 1), V(in->src[0].ssa).op);
      Define(&in->def, r);
      return;
   }

   default:
      Refuse((std::string("intrinsic not supported: ") +
              nir_intrinsic_infos[in->intrinsic].name).c_str());
   }
}

/* textureSize and textureQueryLevels: the view's first level, which the
 * draw puts in the secondary attributes as floats (nir_lower_tex made
 * every size query one at level 0) */
void
Tx::TexQuery(nir_tex_instr *tex)
{
   Operand r;

   if (tex->texture_index >= SGX_MAX_SAMPLERS)
      Refuse("sampler unit out of range");
   /* even: the words are the query's operand, which vector moves address as pairs (an odd
    * base failed "cannot address a pair": the ASTC decoder's imageSize) */
   r = TexWords(SGX_SA_TEX_SIZE, tex->texture_index, 2);
   if (tex->op == nir_texop_query_levels) {
      for (unsigned c = 0; c < 4; c++)
         r.swz[c] = Ch::W;
   } else {
      const int li = nir_tex_instr_src_index(tex, nir_tex_src_lod);

      if (li >= 0 && !(nir_src_is_const(tex->src[li].src) &&
                       nir_src_as_float(tex->src[li].src) == 0.0f))
         Refuse("a size query at a level not 0");
      for (unsigned c = 0; c < 4; c++)
         r.swz[c] = static_cast<Ch>(c < 3 ? c : 2);
   }
   Define(&tex->def, r);
}

/*
 * One slice of a 3D texture's level (sgx_nir.c lower_tex3d): coordinates
 * (s, t, slice), the level in the lod source. The level's word 1, first
 * page and slice stride are a load from the draw's table, the slice's
 * address word built as an array layer's (ArrayState), word 0 point or
 * linear filtered, and the read takes zero gradients: the slice image has
 * one level, so the magnification filter, which word 0 sets as the
 * minification's.
 */
/* A non-negative float below 32768 as a whole 32-bit word: the S16 pack
 * writes only the low half (docs/sgx/usse-instructions.md), so the high
 * half is cleared; left as the register held it, it reached a computed
 * texture word (dEQP's 3D mixed-filter reads faulted at page 0) */
void
Tx::PackLow16(Reg dst, Reg src)
{
   e.PackS16(dst, src, 0);
   e.Bitwise(BwOp::Shl, dst, IOp::R(dst), IOp::Imm(16));
   e.Bitwise(BwOp::Shr, dst, IOp::R(dst), IOp::Imm(16));
}

void
Tx::SliceRead(nir_tex_instr *tex)
{
   const unsigned unit = tex->texture_index;
   Operand t3 = TexWords(SGX_SA_TEX_3D, unit);
   const int li = nir_tex_instr_src_index(tex, nir_tex_src_lod);
   const int fi = nir_tex_instr_src_index(tex, nir_tex_src_backend1);
   const float zero[4] = {0.0f, 0.0f, 0.0f, 0.0f};
   Operand coord = Value(tex->src[nir_tex_instr_src_index(tex, nir_tex_src_coord)].src.ssa);
   Operand slice = coord, lvl, sidx, lidx, tbl, st, grad, pair, r, t;

   const uint8_t kind = key->tex.tex_kind[unit];

   /* four 32-bit channels: two planes of two, the second plane_size past the first in every
    * level and slice (SGX_SA_TEX_PLANE's address less the sampler's), read at one point */
   const bool planes = kind == SGX_TEX_PLANES || kind == SGX_TEX_RAW_PLANES;

   if (li < 0)
      Refuse("a slice read without its level");
   /* the level's table entry: four words at 16 x level */
   t = Binary(VecOp::Max, Value(tex->src[li].src.ssa), ConstVec(zero, 1), 1);
   FlushWait();
   lidx = Fresh(1);
   PackLow16(lidx.reg, t.reg);
   Unref(t);
   e.MadI32(lidx.reg, lidx.reg, 16, t3.reg);
   tbl = Fresh(4);
   e.Lda32(tbl.reg, lidx.reg, nullptr, 0, 4, 0);
   Unref(lidx);
   wait_pending = true;
   slice.swz[0] = coord.swz[2];
   t = Binary(VecOp::Max, slice, ConstVec(zero, 1), 1);
   sidx = Fresh(1);
   PackLow16(sidx.reg, t.reg);
   Unref(t);
   st = Fresh(4);
   const auto w = [&](unsigned k) { return Reg{st.reg.bank, static_cast<uint16_t>(st.reg.n + k)}; };
   const auto sa = [&](unsigned k) { return Reg{t3.reg.bank, static_cast<uint16_t>(t3.reg.n + k)}; };
   if (fi >= 0) {
      /* point, with the linear bits where the filter flag (0 or 1) is set:
       * GXM_FILTER_LINEAR (1) at the min (10) and mag (12) fields */
      Operand f = Binary(VecOp::Max, Value(tex->src[fi].src.ssa), ConstVec(zero, 1), 1);
      Operand fb = Fresh(1), fm = Fresh(1);

      PackLow16(fb.reg, f.reg);
      Unref(f);
      e.Bitwise(BwOp::Shl, fm.reg, IOp::R(fb.reg), IOp::Imm(10));
      e.Bitwise(BwOp::Shl, fb.reg, IOp::R(fb.reg), IOp::Imm(12));
      e.Bitwise(BwOp::Or, fm.reg, IOp::R(fm.reg), IOp::R(fb.reg));
      e.Bitwise(BwOp::Or, w(0), IOp::R(sa(1)), IOp::R(fm.reg));
      Unref(fb);
      Unref(fm);
   } else {
      e.Bitwise(BwOp::Or, w(0), IOp::R(sa((tex->backend_flags & SGX_TEX_SLICE_LINEAR) ? 2 : 1)),
                IOp::Imm(0));
   }
   e.Bitwise(BwOp::Or, w(3), IOp::R(sa(3)), IOp::Imm(0));
   Unref(t3);
   FlushWait();
   e.Bitwise(BwOp::Or, w(1), IOp::R(Reg{tbl.reg.bank, tbl.reg.n}), IOp::Imm(0));
   e.MadU32(w(2), sidx.reg, Reg{tbl.reg.bank, static_cast<uint16_t>(tbl.reg.n + 2)},
            Reg{tbl.reg.bank, static_cast<uint16_t>(tbl.reg.n + 1)});
   e.Bitwise(BwOp::Shl, w(2), IOp::R(w(2)), IOp::Imm(12));
   Unref(sidx);
   Unref(tbl);
   /* (s, t) in a pair, zero gradients */
   pair = Fresh(2);
   StoreOperand(pair.reg, 0x3, coord);
   grad = Fresh(4);
   StoreOperand(grad.reg, 0xf, ConstVec(zero, 4));
   r = Fresh(4);
   /* 32-bit integer channels raw, as a 2D read takes them */
   const uint8_t fconv =
      kind == SGX_TEX_RAW || kind == SGX_TEX_RAW_1010102 || kind == SGX_TEX_RAW_PLANES ? 0 : 3;
   e.Sample2DGradState(r.reg, pair.reg, st.reg, grad.reg, 0, fconv);
   if (planes) {
      /* the same words with the second plane's address */
      Operand hi = Fresh(4), st1 = Fresh(4), d = Fresh(1);
      const int pl = SaTexPlane(unit), smp = SaSampler(unit);
      const Reg a1{st1.reg.bank, static_cast<uint16_t>(st1.reg.n + 2)};
      std::vector<Operand> tmps;

      for (unsigned k = 0; k < 4; k++)
         e.Bitwise(BwOp::Or, Reg{st1.reg.bank, static_cast<uint16_t>(st1.reg.n + k)},
                   IOp::R(w(k)), IOp::Imm(0));
      e.Ima32(d.reg, IntWork(Reg::Sa(static_cast<uint8_t>(pl + 2)), tmps), IOp::Imm(1),
              IOp::R(Reg::Sa(static_cast<uint8_t>(smp + 2))), 0, true, true);
      e.Ima32(a1, a1, IOp::Imm(1), IOp::R(d.reg), 0, false, true);
      for (Operand &o : tmps)
         Unref(o);
      Unref(d);
      e.Sample2DGradState(hi.reg, pair.reg, st1.reg, grad.reg, 0, fconv);
      Unref(st1);
      wait_pending = true;
      FlushWait();
      hi.swz = {Ch::X, Ch::Y, Ch::X, Ch::Y};
      StoreOperand(r.reg, 0xc, hi);
      Unref(hi);
   }
   wait_pending = true;
   Unref(grad);
   Unref(st);
   Unref(pair);
   DefineTexel(tex, r);
}

void
Tx::Tex(nir_tex_instr *tex)
{
   Operand coord, r;
   bool have = false;
   const bool cube = tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE;

   if (tex->op == nir_texop_txs || tex->op == nir_texop_query_levels) {
      TexQuery(tex);
      return;
   }
   if (tex->op == nir_texop_custom_border_color_agx) {
      /* the four words of SGX_SA_TEX_BORDER (sgx_nir.c border_color) */
      Operand r;

      if (tex->texture_index >= SGX_MAX_SAMPLERS)
         Refuse("sampler unit out of range");
      r = TexWords(SGX_SA_TEX_BORDER, tex->texture_index, 2);
      Define(&tex->def, r);
      return;
   }
   if (tex->backend_flags & SGX_TEX_SLICE) {
      /* zero gradients on a one-level slice image: no 2x2 block needed,
       * so vertex tasks read slices too */
      SliceRead(tex);
      return;
   }
   /* a vertex task has no 2x2 block to take a level from: its reads name
    * one (LOD replace), the base level for texture() (GLSL ES 3.00 8.9);
    * its textureGrad became textureLod (sgx_nir.c lower_offset_fetch) but
    * a cube's */
   const bool vertex = key->stage == SGX_STAGE_VERTEX;
   /* LOD replace, on every type: the PowerVR compiler keeps an explicit
    * level in that mode for cubes and arrays (ISMPREPLACE, which
    * ExpandConditionalTextureSamples leaves alone) */
   const bool replace = tex->op == nir_texop_txl || vertex;

   if (vertex && (tex->op == nir_texop_txb || tex->op == nir_texop_txd))
      Refuse("a vertex program's biased or cube gradient texture read not supported");
   if ((tex->op != nir_texop_tex && tex->op != nir_texop_txb && tex->op != nir_texop_txd &&
        tex->op != nir_texop_txl) ||
       (tex->sampler_dim != GLSL_SAMPLER_DIM_2D &&
        tex->sampler_dim != GLSL_SAMPLER_DIM_EXTERNAL && !cube) ||
       (tex->is_array && tex->sampler_dim != GLSL_SAMPLER_DIM_2D) || tex->is_shadow)
      Refuse("only 2D, 2D array and cube texture reads are supported");
   if (tex->texture_index >= SGX_MAX_SAMPLERS)
      Refuse("sampler unit out of range");
   const bool issued = Issued(tex);
   const uint8_t kind = key->tex.tex_kind[tex->texture_index];
   /* the raw texel for 32-bit integer channels (an F32 read returns 0);
    * USSE2 SMP fconv=2 is not F16, so non-PDS reads always use F32 (fconv=3) */
   const uint8_t fconv =
      kind == SGX_TEX_RAW || kind == SGX_TEX_RAW_PLANES || kind == SGX_TEX_RAW_1010102 ? 0 : 3;
   const bool planes = kind == SGX_TEX_PLANES || kind == SGX_TEX_RAW_PLANES;

   /* the PDS read it: the texel is waiting in pa */
   if (issued) {
      Operand texel;

      texel.reg = Reg::Pa(static_cast<uint8_t>(texel_pa));
      texel.swz = XYZW;
      Define(&tex->def, texel);
      return;
   }
   for (unsigned i = 0; i < tex->num_srcs; i++) {
      if (tex->src[i].src_type == nir_tex_src_coord) {
         coord = Value(tex->src[i].src.ssa);
         have = true;
      }
   }
   if (!have)
      Refuse("texture read without coordinates");

   if (std::find(unhoisted.begin(), unhoisted.end(), &tex->instr) != unhoisted.end())
      Refuse("a texture read under a branch the instances take apart, of coordinates "
             "computed under it");
   if (cube) {
      /* per instance at the level of its gradients (CubeLevels) */
      assert(!divergent || replace);
      /* the direction in three registers from a pair boundary (CDIM 2) */
      if (kind == SGX_TEX_RAW || kind == SGX_TEX_RAW_1010102 || planes)
         Refuse("a cube of 32-bit integer, RGB10_A2UI or four 32-bit channels not supported");
      FlushWait();
      Operand copy = Fresh(3), level;

      StoreOperand(copy.reg, 0x7, coord);
      if (tex->op == nir_texop_txb)
         level = BiasLevel(tex);
      else if (replace)
         level = ExplicitLevel(tex);
      r = Fresh(fconv == 2 ? 2 : 4);
      if (fconv == 2)
         r.f16 = true;
      if (replace)
         e.SampleCubeLod(r.reg, copy.reg, static_cast<uint8_t>(SaSampler(tex->texture_index, tex->backend_flags & SGX_TEX_FETCH)),
                         level.reg, 0, fconv);
      else
         e.SampleCube(r.reg, copy.reg, static_cast<uint8_t>(SaSampler(tex->texture_index, tex->backend_flags & SGX_TEX_FETCH)), 0,
                      tex->op == nir_texop_txb ? &level.reg : nullptr, fconv);
      wait_pending = true;
      if (tex->op == nir_texop_txb || replace)
         Unref(level);
      /* the coordinate's own reference stays its value's (Value takes none) */
      Unref(copy);
      DefineTexel(tex, r);
      return;
   }

   /* (u, v) in one pair of temporaries or primary attributes, in order; an array's layer
    * from the coordinate as it came (the pair's copy holds two lanes) */
   const Ch c0 = coord.swz[0], c1 = coord.swz[1];
   const Operand layered = coord;
   Reg at;

   if (coord.mod == Mod::None && !IsConst(c0) && (static_cast<unsigned>(c0) & 1) == 0 &&
       static_cast<unsigned>(c1) == static_cast<unsigned>(c0) + 1 &&
       (coord.reg.bank == Bank::PrimAttr || coord.reg.bank == Bank::Virtual)) {
      at = PairOf(coord.reg, c0);
      Ref(coord);
   } else {
      FlushWait();
      Operand copy = Fresh(2);

      StoreOperand(copy.reg, 0x3, coord);
      coord = copy;
      at = copy.reg;
   }
   r = Fresh(fconv == 2 ? 2 : 4);
   if (fconv == 2)
      r.f16 = true;
   if (planes) {
      /* two planes of two channels at the same point: never filtered
       * (ES 3.0 filters no 32-bit channel), so the two reads are exact */
      /* a named level (a compute program's textureLod), or level 0 in a vertex program; a
       * layer's read takes explicit gradients (as the one-plane array read), per instance
       * too (a cube's face as a layer that differs), and so does a 2D read per instance or
       * with gradients (HoistGradients' reads) */
      const bool at_level = tex->op == nir_texop_txl || vertex;

      if (tex->op != nir_texop_tex && tex->op != nir_texop_txl && tex->op != nir_texop_txd &&
          !(tex->op == nir_texop_txb && divergent))
         Refuse("four 32-bit channels read only plainly, at a named level or with gradients");
      Operand hi = Fresh(4), lod0;

      if (tex->op == nir_texop_txl) {
         lod0 = ExplicitLevel(tex);
      } else if (vertex) {
         const float zero = 0.0f;

         lod0 = Fresh(1);
         FlushWait();
         StoreOperand(lod0.reg, 0x1, ConstVec(&zero, 1));
      }
      if (tex->is_array) {
         /* a layer (a 16-byte cube's face, sgx_nir.c lower_cube_layers): its state, and
          * the same words with the second plane's address, both read at one level */
         Operand st = ArrayState(tex, layered), st1 = Fresh(4), d = Fresh(1), grad;
         const int pl = SaTexPlane(tex->texture_index, tex->backend_flags & SGX_TEX_FETCH), smp = SaSampler(tex->texture_index, tex->backend_flags & SGX_TEX_FETCH);
         const Reg a1{st1.reg.bank, static_cast<uint16_t>(st1.reg.n + 2)};
         std::vector<Operand> tmps;

         for (unsigned w = 0; w < 4; w++)
            e.Bitwise(BwOp::Or, Reg{st1.reg.bank, static_cast<uint16_t>(st1.reg.n + w)},
                      IOp::R(Reg{st.reg.bank, static_cast<uint16_t>(st.reg.n + w)}),
                      IOp::Imm(0));
         e.Ima32(d.reg, IntWork(Reg::Sa(static_cast<uint8_t>(pl + 2)), tmps), IOp::Imm(1),
                 IOp::R(Reg::Sa(static_cast<uint8_t>(smp + 2))), 0, true, true);
         e.Ima32(a1, a1, IOp::Imm(1), IOp::R(d.reg), 0, false, true);
         for (Operand &o : tmps)
            Unref(o);
         Unref(d);
         if (at_level) {
            e.Sample2DLodState(r.reg, at, st.reg, lod0.reg, 0, fconv);
            e.Sample2DLodState(hi.reg, at, st1.reg, lod0.reg, 0, fconv);
         } else {
            const Src pair{at, XYZW};

            grad = Fresh(4);
            FlushWait();
            if (tex->op == nir_texop_txd) {
               /* a cube face's (sgx_nir.c lower_cube_layers) */
               StoreOperand(grad.reg, 0x3,
                            Value(tex->src[nir_tex_instr_src_index(tex, nir_tex_src_ddx)].src.ssa));
               StoreOperand(grad.reg, 0xc,
                            Value(tex->src[nir_tex_instr_src_index(tex, nir_tex_src_ddy)].src.ssa), 2);
            } else {
               /* the 2x2 block together for its gradients, as the one-plane array read */
               if (divergent) {
                  e.NopSyncEnd();
                  e.SyncNext();
               }
               e.Vec(VecOp::Dsy, {Pair(grad.reg, 1), 0x3}, pair, pair);
               e.Vec(VecOp::Dsx, {Pair(grad.reg, 0), 0x3}, pair, pair);
               BiasGradients(tex, grad);
            }
            e.Sample2DGradState(r.reg, at, st.reg, grad.reg, 0, fconv);
            e.Sample2DGradState(hi.reg, at, st1.reg, grad.reg, 0, fconv);
            Unref(grad);
         }
         Unref(st);
         Unref(st1);
      } else if (!at_level && (divergent || tex->op == nir_texop_txd)) {
         /* both planes at the level of one set of gradients: given, or the 2x2 block's in a
          * sync section, as the one-plane read per instance */
         Operand grad = Fresh(4);
         const Src pair{at, XYZW};

         FlushWait();
         if (tex->op == nir_texop_txd) {
            StoreOperand(grad.reg, 0x3,
                         Value(tex->src[nir_tex_instr_src_index(tex, nir_tex_src_ddx)].src.ssa));
            StoreOperand(grad.reg, 0xc,
                         Value(tex->src[nir_tex_instr_src_index(tex, nir_tex_src_ddy)].src.ssa), 2);
         } else {
            e.NopSyncEnd();
            e.SyncNext();
            e.Vec(VecOp::Dsy, {Pair(grad.reg, 1), 0x3}, pair, pair);
            e.Vec(VecOp::Dsx, {Pair(grad.reg, 0), 0x3}, pair, pair);
            BiasGradients(tex, grad);
         }
         e.Sample2DGrad(r.reg, at, static_cast<uint8_t>(SaSampler(tex->texture_index, tex->backend_flags & SGX_TEX_FETCH)),
                        grad.reg, 0, fconv);
         e.Sample2DGrad(hi.reg, at, static_cast<uint8_t>(SaTexPlane(tex->texture_index, tex->backend_flags & SGX_TEX_FETCH)),
                        grad.reg, 0, fconv);
         Unref(grad);
      } else {
         e.Sample2D(r.reg, at, static_cast<uint8_t>(SaSampler(tex->texture_index, tex->backend_flags & SGX_TEX_FETCH)),
                    at_level ? &lod0.reg : nullptr, 0, false, fconv);
         e.Sample2D(hi.reg, at, static_cast<uint8_t>(SaTexPlane(tex->texture_index, tex->backend_flags & SGX_TEX_FETCH)),
                    at_level ? &lod0.reg : nullptr, 0, false, fconv);
      }
      if (at_level)
         Unref(lod0);
      wait_pending = true;
      FlushWait();
      hi.swz = {Ch::X, Ch::Y, Ch::X, Ch::Y};
      StoreOperand(r.reg, 0xc, hi);
      Unref(hi);
   } else if (tex->is_array && replace) {
      /* a named level with the layer's state: LOD replace, no gradients */
      Operand st = PointState(tex, ArrayState(tex, layered));
      Operand lod = ExplicitLevel(tex);

      e.Sample2DLodState(r.reg, at, st.reg, lod.reg, 0, fconv);
      Unref(lod);
      Unref(st);
   } else if (tex->is_array) {
      /* The state is each instance's, so the level comes from gradients,
       * as the PowerVR compiler reads arrays (ExpandConditionalTextureSamples) */
      Operand st = ArrayState(tex, layered);
      Operand grad = Fresh(4);
      const Src pair{at, XYZW};

      FlushWait();
      if (tex->op == nir_texop_txd) {
         StoreOperand(grad.reg, 0x3,
                      Value(tex->src[nir_tex_instr_src_index(tex, nir_tex_src_ddx)].src.ssa));
         StoreOperand(grad.reg, 0xc,
                      Value(tex->src[nir_tex_instr_src_index(tex, nir_tex_src_ddy)].src.ssa), 2);
      } else {
         if (divergent) {
            e.NopSyncEnd();
            e.SyncNext();
         }
         e.Vec(VecOp::Dsy, {Pair(grad.reg, 1), 0x3}, pair, pair);
         e.Vec(VecOp::Dsx, {Pair(grad.reg, 0), 0x3}, pair, pair);
         BiasGradients(tex, grad);
      }
      e.Sample2DGradState(r.reg, at, st.reg, grad.reg, 0, fconv);
      Unref(grad);
      Unref(st);
   } else if (replace && (tex->backend_flags & SGX_TEX_POINT)) {
      /* one texel at a named level: the sampler's words, point filtered */
      Operand st = PointState(tex, Operand{});
      Operand lod = ExplicitLevel(tex);

      e.Sample2DLodState(r.reg, at, st.reg, lod.reg, 0, fconv);
      Unref(lod);
      Unref(st);
   } else if (replace) {
      /* LOD replace: the level from source 2, an F32 in a temporary (Sony's
       * programs; docs/sgx/usse-instructions.md), no gradients to wait for */
      Operand lod = ExplicitLevel(tex);

      e.Sample2D(r.reg, at, static_cast<uint8_t>(SaSampler(tex->texture_index, tex->backend_flags & SGX_TEX_FETCH)), &lod.reg, 0,
                 false, fconv);
      Unref(lod);
   } else if (tex->op == nir_texop_txd) {
      /* the gradients HoistGradients computed before the branch */
      Operand grad = Fresh(4);

      FlushWait();
      StoreOperand(grad.reg, 0x3,
                   Value(tex->src[nir_tex_instr_src_index(tex, nir_tex_src_ddx)].src.ssa));
      StoreOperand(grad.reg, 0xc,
                   Value(tex->src[nir_tex_instr_src_index(tex, nir_tex_src_ddy)].src.ssa), 2);
      e.Sample2DGrad(r.reg, at, static_cast<uint8_t>(SaSampler(tex->texture_index, tex->backend_flags & SGX_TEX_FETCH)),
                     grad.reg, 0, fconv);
      Unref(grad);
   } else if (divergent) {
      /* Instances that run on their own reach a read at different times,
       * and the hardware's own level waits for the 2x2 block (a read like
       * that hung the GPU, DevKit flow1). psp2cgc's sync section instead:
       * a nop with SYNCEND, the 2x2 block's gradients together (SYNCSTART
       * on the first), the level from them. Here at the top level or in a
       * per-pixel loop (HoistGradients), whose exits carry SYNCEND (CfJump). */
      Operand grad = Fresh(4);
      const Src pair{at, XYZW};

      FlushWait();
      e.NopSyncEnd();
      e.SyncNext();
      e.Vec(VecOp::Dsy, {Pair(grad.reg, 1), 0x3}, pair, pair);
      e.Vec(VecOp::Dsx, {Pair(grad.reg, 0), 0x3}, pair, pair);
      BiasGradients(tex, grad);
      e.Sample2DGrad(r.reg, at, static_cast<uint8_t>(SaSampler(tex->texture_index, tex->backend_flags & SGX_TEX_FETCH)),
                     grad.reg, 0, fconv);
      Unref(grad);
   } else if (tex->op == nir_texop_txb) {
      Operand bias = BiasLevel(tex);

      e.Sample2D(r.reg, at, static_cast<uint8_t>(SaSampler(tex->texture_index, tex->backend_flags & SGX_TEX_FETCH)), &bias.reg, 0,
                 false, fconv, true);
      Unref(bias);
   } else {
      e.Sample2D(r.reg, at, static_cast<uint8_t>(SaSampler(tex->texture_index, tex->backend_flags & SGX_TEX_FETCH)), nullptr, 0,
                 false, fconv);
   }
   wait_pending = true;
   Unref(coord);
   DefineTexel(tex, r);
}

/* A read's level for LOD replace in a temporary: txl's, else 0 (a vertex
 * program's texture(), GLSL ES 3.00 8.9) */
Operand
Tx::ExplicitLevel(nir_tex_instr *tex)
{
   Operand lod = Fresh(1);
   const float zero = 0.0f;

   FlushWait();
   StoreOperand(lod.reg, 0x1,
                tex->op == nir_texop_txl ?
                Value(tex->src[nir_tex_instr_src_index(tex, nir_tex_src_lod)].src.ssa) :
                ConstVec(&zero, 1));
   return lod;
}

/* A read's bias (txb) in a temporary, for the SMP's bias mode: an F32 added
 * to the level the hardware takes from the 2x2 block */
Operand
Tx::BiasLevel(nir_tex_instr *tex)
{
   Operand bias = Fresh(1);

   FlushWait();
   StoreOperand(bias.reg, 0x1,
                Value(tex->src[nir_tex_instr_src_index(tex, nir_tex_src_bias)].src.ssa));
   return bias;
}

/* A bias on a level taken from gradients: both gradients times 2^bias, as
 * the level is the log2 of their length (gradient reads have no bias mode) */
void
Tx::BiasGradients(nir_tex_instr *tex, Operand &grad)
{
   if (tex->op != nir_texop_txb)
      return;
   Operand b = InRegisters(Value(tex->src[nir_tex_instr_src_index(tex, nir_tex_src_bias)].src.ssa), 1);
   Operand scale = Fresh(1), scaled;

   e.Comp(CompOp::Exp, {Pair(scale.reg, 0), 0x1}, {PairOf(b.reg, b.swz[0]), XYZW, Mod::None},
          static_cast<uint8_t>(static_cast<unsigned>(b.swz[0]) & 1));
   Unref(b);
   for (unsigned c = 0; c < 4; c++)
      scale.swz[c] = Ch::X;
   scaled = Binary(VecOp::Mul, grad, scale, 4);
   Unref(scale);
   Unref(grad);
   grad = scaled;
}

/* A read's result as its texel: an integer format read with NORM off
 * arrives as floats of the integers, converted here; r's reference taken */
void
Tx::DefineTexel(nir_tex_instr *tex, Operand r)
{
   const nir_alu_type base = nir_alu_type_get_base_type(tex->dest_type);

   if (key->tex.tex_kind[tex->texture_index] == SGX_TEX_INT &&
       (base == nir_type_int || base == nir_type_uint)) {
      FlushWait();
      Operand v = FloatToInt(r, 4, base == nir_type_int);

      Unref(r);
      r = v;
   } else if (key->tex.tex_kind[tex->texture_index] == SGX_TEX_RAW_1010102) {
      /* the word in lane x: r, g, b at bits 0, 10, 20 and a at 30 */
      const Reg w = r.reg;
      Operand v = Fresh(4);

      FlushWait();
      for (unsigned c = 0; c < 4; c++) {
         const Reg d{v.reg.bank, static_cast<uint16_t>(v.reg.n + c)};

         if (c)
            e.Bitwise(BwOp::Shr, d, IOp::R(w), IOp::Imm(static_cast<uint8_t>(10 * c)));
         if (c < 3)
            e.Bitwise(BwOp::And, d, IOp::R(c ? d : w), IOp::R(IntLit(0x3ff)));
      }
      Unref(r);
      r = v;
   }
   Define(&tex->def, r);
}

/*
 * A 2D array layer's control words, as the PowerVR compiler reads one on
 * this core (it has no array textures): the sampler's words in four
 * temporaries, the address word the layer's.  The layer (NIR rounded it)
 * is clamped to the view's, packed, and
 *    (base >> 12 + layer x stride / 4096) << 12 | base & 0xfff
 * with mad.i32's 16 x 16 bits (layer strides are whole pages).
 */
Operand
Tx::ArrayState(nir_tex_instr *tex, const Operand &coord)
{
   /* even: word 0, the last layer, is a vector operand */
   Operand arr = TexWords(SGX_SA_TEX_ARRAY, tex->texture_index, 2);
   const int smp = SaSampler(tex->texture_index, tex->backend_flags & SGX_TEX_FETCH);
   const float lo = 0.0f;
   Operand z = coord, last = arr, t0, t1, idx, st;
   const auto aw = [&](unsigned k) { return Reg{arr.reg.bank, static_cast<uint16_t>(arr.reg.n + k)}; };

   z.swz[0] = coord.swz[2];
   last.quad = -1;
   for (unsigned c = 0; c < 4; c++)
      last.swz[c] = Ch::X;
   t0 = Binary(VecOp::Max, z, ConstVec(&lo, 1), 1);
   t1 = Binary(VecOp::Min, t0, last, 1);
   Unref(t0);
   FlushWait();
   idx = Fresh(1);
   PackLow16(idx.reg, t1.reg);
   Unref(t1);
   st = Fresh(4);
   for (unsigned w : {0u, 1u, 3u})
      e.Bitwise(BwOp::Or, Reg{st.reg.bank, static_cast<uint16_t>(st.reg.n + w)},
                IOp::R(Reg::Sa(static_cast<uint8_t>(smp + w))), IOp::Imm(0));
   const Reg addr{st.reg.bank, static_cast<uint16_t>(st.reg.n + 2)};
   e.MadU32(addr, idx.reg, aw(1), aw(2));
   e.Bitwise(BwOp::Shl, addr, IOp::R(addr), IOp::Imm(12));
   e.Bitwise(BwOp::Or, addr, IOp::R(addr), IOp::R(aw(3)));
   Unref(idx);
   Unref(arr);
   return st;
}

/* st (or, empty, a copy of the unit's sampler words) with point filters and
 * no mip blend where the read is SGX_TEX_POINT: word 0's mip (9), min
 * (11:10) and mag (13:12) fields cleared */
Operand
Tx::PointState(nir_tex_instr *tex, Operand st)
{
   if (st.quad < 0) {
      const int smp = SaSampler(tex->texture_index, tex->backend_flags & SGX_TEX_FETCH);

      FlushWait();
      st = Fresh(4);
      for (unsigned w = 0; w < 4; w++)
         e.Bitwise(BwOp::Or, Reg{st.reg.bank, static_cast<uint16_t>(st.reg.n + w)},
                   IOp::R(Reg::Sa(static_cast<uint8_t>(smp + w))), IOp::Imm(0));
   }
   if (tex->backend_flags & SGX_TEX_POINT)
      e.Bitwise(BwOp::And, Reg{st.reg.bank, st.reg.n}, IOp::R(Reg{st.reg.bank, st.reg.n}),
                IOp::R(IntLit(~(0x1fu << 9))));
   return st;
}

/* A 2D array or 3D slice read in the program */
bool
Tx::ArrayReads()
{
   nir_foreach_block(block, nir_shader_get_entrypoint(s)) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_tex &&
             (nir_instr_as_tex(instr)->is_array ||
              (nir_instr_as_tex(instr)->backend_flags & SGX_TEX_SLICE)))
            return true;
      }
   }
   return false;
}

/* An array read whose layer (the coordinate's last component, a vector's
 * source after round_layer) the instances may differ in */
bool
Tx::LayerDivergent(nir_tex_instr *tex)
{
   const int ci = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   nir_def *c;

   if (!tex->is_array || ci < 0)
      return false;
   c = tex->src[ci].src.ssa;
   if (nir_def_instr(c)->type == nir_instr_type_alu) {
      nir_alu_instr *vec = nir_def_as_alu(c);

      if (nir_op_is_vec(vec->op))
         return nir_src_is_divergent(&vec->src[c->num_components - 1].src);
   }
   return nir_src_is_divergent(&tex->src[ci].src);
}

/* The PDS issued the read (FindPdsTex): its texel waits in pa */
bool
Tx::Issued(const nir_tex_instr *tex) const
{
   return tex == pds_tex || std::find(pds_same.begin(), pds_same.end(), tex) != pds_same.end();
}

/* The outermost if or loop around `block` that the instances take apart (a
 * branch on a value they differ in), or null; `in_if`: one of those is an if */
static nir_cf_node *
OutermostDivergent(nir_block *block, bool *in_if)
{
   nir_cf_node *found = nullptr;

   *in_if = false;
   for (nir_cf_node *n = block->cf_node.parent; n && n->type != nir_cf_node_function;
        n = n->parent) {
      if (n->type == nir_cf_node_if && nir_src_is_divergent(&nir_cf_node_as_if(n)->condition)) {
         found = n;
         *in_if = true;
      } else if (n->type == nir_cf_node_loop && nir_loop_is_divergent(nir_cf_node_as_loop(n))) {
         found = n;
      }
   }
   return found;
}

/* The instructions `d` comes from that `at` (the block before a construct)
 * does not dominate, each after its sources: arithmetic, constants and input
 * and uniform loads only */
static bool
Chain(nir_def *d, nir_block *at, std::vector<nir_instr *> &out)
{
   nir_instr *p = nir_def_instr(d);

   if (nir_block_dominates(p->block, at) || std::find(out.begin(), out.end(), p) != out.end())
      return true;
   switch (p->type) {
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
      break;
   case nir_instr_type_alu: {
      nir_alu_instr *alu = nir_instr_as_alu(p);

      for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++)
         if (!Chain(alu->src[i].src.ssa, at, out))
            return false;
      break;
   }
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *in = nir_instr_as_intrinsic(p);

      if (in->intrinsic != nir_intrinsic_load_input &&
          in->intrinsic != nir_intrinsic_load_uniform)
         return false;
      for (unsigned i = 0; i < nir_intrinsic_infos[in->intrinsic].num_srcs; i++)
         if (!Chain(in->src[i].ssa, at, out))
            return false;
      break;
   }
   default:
      return false;
   }
   out.push_back(p);
   return true;
}

static bool
IsDerivative(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   switch (nir_instr_as_intrinsic(instr)->intrinsic) {
   case nir_intrinsic_ddx:
   case nir_intrinsic_ddx_fine:
   case nir_intrinsic_ddx_coarse:
   case nir_intrinsic_ddy:
   case nir_intrinsic_ddy_fine:
   case nir_intrinsic_ddy_coarse:
      return true;
   default:
      return false;
   }
}

/*
 * Reads and derivatives under a branch the instances take apart, as psp2cgc
 * places them: what they need from the 2x2 block is computed before the
 * outermost such branch, where every instance of the block runs, and the read
 * inside takes the level from those gradients (txd), which needs no
 * neighbour. Only arithmetic on inputs, uniforms and constants moves. A
 * source computed inside a per-pixel loop stays there, in a sync section
 * (Tex); one computed under a per-pixel if is refused: a section there, with
 * the branches around it marked SYNCEND as psp2cgc marks them, hung the GPU
 * where the branch cut a 2x2 block (DevKit flow10, flow11).
 */
void
Tx::HoistGradients()
{
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   std::vector<nir_instr *> tried;

   for (;;) {
      nir_instr *pick = nullptr;
      nir_cf_node *before = nullptr;
      bool in_if = false;

      nir_metadata_require(impl, nir_metadata_dominance);
      nir_foreach_block(block, impl) {
         nir_cf_node *outer = OutermostDivergent(block, &in_if);

         if (!outer)
            continue;
         nir_foreach_instr(instr, block) {
            if (std::find(tried.begin(), tried.end(), instr) != tried.end())
               continue;
            if (IsDerivative(instr) ||
                (instr->type == nir_instr_type_tex && !Issued(nir_instr_as_tex(instr)) &&
                 (nir_instr_as_tex(instr)->op == nir_texop_tex ||
                  nir_instr_as_tex(instr)->op == nir_texop_txb) &&
                 nir_tex_instr_src_index(nir_instr_as_tex(instr), nir_tex_src_coord) >= 0)) {
               pick = instr;
               before = outer;
               break;
            }
         }
         if (pick)
            break;
      }
      if (!pick)
         return;
      tried.push_back(pick);
      if (!Hoist(pick, before) && in_if)
         unhoisted.push_back(pick);
   }
}

/* `instr`'s sources before `before`, and for a read its gradients there */
bool
Tx::Hoist(nir_instr *instr, nir_cf_node *before)
{
   nir_block *at = nir_cf_node_as_block(nir_cf_node_prev(before));
   std::vector<nir_instr *> chain;
   nir_def *src;
   int ci = -1;

   if (instr->type == nir_instr_type_tex) {
      ci = nir_tex_instr_src_index(nir_instr_as_tex(instr), nir_tex_src_coord);
      src = nir_instr_as_tex(instr)->src[ci].src.ssa;
   } else {
      src = nir_instr_as_intrinsic(instr)->src[0].ssa;
   }
   if (!Chain(src, at, chain))
      return false;
   for (nir_instr *i : chain)
      nir_instr_move(nir_before_cf_node(before), i);
   if (instr->type != nir_instr_type_tex) {
      nir_instr_move(nir_before_cf_node(before), instr);
   } else {
      nir_tex_instr *tex = nir_instr_as_tex(instr);
      nir_builder b = nir_builder_at(nir_before_cf_node(before));
      nir_def *dx = nir_ddx(&b, src), *dy = nir_ddy(&b, src);
      nir_def *bias = nir_steal_tex_src(tex, nir_tex_src_bias);

      /* a bias as gradients scaled by 2^bias, where the read is (the bias may be computed
       * under the branch) */
      if (bias) {
         b.cursor = nir_before_instr(instr);
         bias = nir_fexp2(&b, bias);
         dx = nir_fmul(&b, dx, bias);
         dy = nir_fmul(&b, dy, bias);
      }
      nir_tex_instr_add_src(tex, nir_tex_src_ddx, dx);
      nir_tex_instr_add_src(tex, nir_tex_src_ddy, dy);
      tex->op = nir_texop_txd;
   }
   nir_progress(true, nir_shader_get_entrypoint(s), nir_metadata_none);
   return true;
}

/*
 * A per-instance program's cube reads at the level their gradients give (sgx_nir.c
 * sgx_nir_cube_lod): the hardware's own level waits for the 2x2 block (Tex), and the cube
 * form takes no gradients. A read HoistGradients moved has them; one at the top level or in
 * a per-pixel loop takes them where it is, in sync sections.
 */
void
Tx::CubeLevels()
{
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   bool progress = false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_tex)
            continue;
         nir_tex_instr *tex = nir_instr_as_tex(instr);

         if (tex->sampler_dim != GLSL_SAMPLER_DIM_CUBE || Issued(tex) ||
             (tex->op != nir_texop_tex && tex->op != nir_texop_txb &&
              tex->op != nir_texop_txd))
            continue;
         nir_builder b = nir_builder_at(nir_before_instr(instr));
         nir_def *dx, *dy;

         if (tex->op == nir_texop_txd) {
            dx = nir_steal_tex_src(tex, nir_tex_src_ddx);
            dy = nir_steal_tex_src(tex, nir_tex_src_ddy);
         } else {
            nir_def *p = tex->src[nir_tex_instr_src_index(tex, nir_tex_src_coord)].src.ssa;

            dx = nir_ddx(&b, p);
            dy = nir_ddy(&b, p);
         }
         nir_def *lod = sgx_nir_cube_lod(&b, tex, dx, dy, key);

         nir_steal_tex_src(tex, nir_tex_src_bias);
         nir_tex_instr_add_src(tex, nir_tex_src_lod, lod);
         tex->op = nir_texop_txl;
         progress = true;
      }
   }
   nir_progress(progress, impl, nir_metadata_control_flow);
}

/* Whether a per-instance program's `list` holds a sync section: a texture
 * read the PDS did not issue, or a derivative */
bool
Tx::SyncIn(struct exec_list *list) const
{
   if (!divergent)
      return false;
   foreach_list_typed(nir_cf_node, node, node, list) {
      nir_foreach_block_in_cf_node(block, node) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_tex && !Issued(nir_instr_as_tex(instr)) &&
                nir_instr_as_tex(instr)->op != nir_texop_txd &&
                !nir_tex_instr_is_query(nir_instr_as_tex(instr)))
               return true;
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            switch (nir_instr_as_intrinsic(instr)->intrinsic) {
            case nir_intrinsic_ddx:
            case nir_intrinsic_ddx_fine:
            case nir_intrinsic_ddx_coarse:
            case nir_intrinsic_ddy:
            case nir_intrinsic_ddy_fine:
            case nir_intrinsic_ddy_coarse:
               return true;
            default:
               break;
            }
         }
      }
   }
   return false;
}

/* ---- the program's interface ---- */

/* The words of a varying: a vec2 or less is S and T of its coordinate set,
 * iterated in two dimensions; any other takes the four lanes */
static uint8_t
VaryingWords(const nir_variable *var)
{
   return var->data.location != VARYING_SLOT_POS &&
          glsl_type_is_vector_or_scalar(var->type) &&
          var->data.location_frac + glsl_get_vector_elements(var->type) <= 2 ? 2 : 4;
}

void
Tx::SetupIo()
{
   for (unsigned i = 0; i < 64; i++)
      loc_map[i] = out_map[i] = -1;
   for (unsigned i = 0; i < 256; i++)
      uniform_sa[i] = -1;

   if (key->stage == SGX_STAGE_FRAGMENT) {
      /* the input the PDS reads goes first: its iterator if the program
       * reads it too, then the texel */
      for (unsigned pass = pds_tex ? 0 : 1; pass < 2; pass++) {
         nir_foreach_shader_in_variable(var, s) {
            const unsigned loc = var->data.driver_location;
            const unsigned slot = var->data.location;
            const bool first = pds_tex && loc == pds_loc;

            if (first != (pass == 0))
               continue;
            if (loc >= 64)
               Refuse("input location out of range");
            /* gl_FragCoord is an iterator like a varying's, of the pixel's
             * position (the draw issues it from DOUTI USEISSUE_POSITION) */
            if (slot == VARYING_SLOT_PNTC || slot == VARYING_SLOT_FACE)
               continue;           /* an error where it is read */
            if (sh->num_varyings >= SGX_MAX_VARYINGS)
               Refuse("too many varyings");
            const uint8_t words = VaryingWords(var);

            sh->varyings[sh->num_varyings].slot = static_cast<uint8_t>(slot);
            sh->varyings[sh->num_varyings].components = words;
            sh->num_varying_words += words;
            sh->num_varyings++;
            if (!first || sh->pds_tex_coord_read) {
               loc_map[loc] = static_cast<int>(sh->num_pa_issued);
               sh->num_pa_issued += words;
            }
            if (first) {
               texel_pa = sh->num_pa_issued;
               sh->num_pa_issued += sh->pds_tex_f16 ? 2 : 4;
            }
         }
      }
      nir_foreach_shader_out_variable(var, s) {
         const unsigned loc = var->data.driver_location;
         const int rt = var->data.location == FRAG_RESULT_COLOR ? 0 :
                        static_cast<int>(var->data.location) - FRAG_RESULT_DATA0;

         if (loc >= 64 || rt < 0 || rt >= SGX_MAX_RTS ||
             (rt > 0 && key->fs.rt[rt] == SGX_RT_PBE))
            continue;
         if (var->data.location == FRAG_RESULT_COLOR)
            color_all = static_cast<int>(loc);
         for (unsigned i = 0; i < glsl_count_attribute_slots(var->type, false); i++)
            if (loc + i < 64 && rt + i < SGX_MAX_RTS)
               out_map[loc + i] = rt + static_cast<int>(i);
      }
      /* the direct stores' pixel: the position iterator, a varying the
       * program may read as gl_FragCoord too; only for a target the program writes or reads
       * (one under a colour mask of 0 takes none) */
      if (PixelAddressed()) {
         nir_foreach_shader_in_variable(var, s)
            if (var->data.location == VARYING_SLOT_POS && var->data.driver_location < 64)
               pos_pa = loc_map[var->data.driver_location];
         if (pos_pa < 0) {
            if (sh->num_varyings >= SGX_MAX_VARYINGS)
               Refuse("too many varyings");
            sh->varyings[sh->num_varyings].slot = VARYING_SLOT_POS;
            sh->varyings[sh->num_varyings].components = 4;
            sh->num_varying_words += 4;
            sh->num_varyings++;
            pos_pa = static_cast<int>(sh->num_pa_issued);
            sh->num_pa_issued += 4;
         }
      }
   } else {
      nir_foreach_shader_out_variable(var, s) {
         const unsigned loc = var->data.driver_location;
         const unsigned slot = var->data.location;

         if (loc >= 64)
            Refuse("output location out of range");
         if (slot == VARYING_SLOT_POS) {
            loc_map[loc] = 0;
         } else if (slot == VARYING_SLOT_PSIZ) {
            psiz_loc = static_cast<int>(loc);
         } else if (slot == VARYING_SLOT_CLIP_VERTEX) {
            continue;           /* dropped */
         } else {
            if (sh->num_varyings >= SGX_MAX_TC)
               Refuse("too many varyings");
            loc_map[loc] = 4 + static_cast<int>(sh->num_varying_words);
            sh->varyings[sh->num_varyings].slot = static_cast<uint8_t>(slot);
            sh->varyings[sh->num_varyings].components = VaryingWords(var);
            sh->num_varying_words += sh->varyings[sh->num_varyings].components;
            sh->num_varyings++;
         }
      }
      /* after every varying, as the PowerVR compiler places it */
      if (psiz_loc >= 0) {
         loc_map[psiz_loc] = 4 + static_cast<int>(sh->num_varying_words);
         sh->writes_psiz = true;
      }
   }
}

/*
 * A texture read the PDS can issue: 2D, of a varying's first two lanes as
 * they are (the DOUTI's coordinate set), no LOD or bias of its own (the
 * program's SMP takes a bias).  Returns the input's location, or -1.
 */
int
Tx::PdsTexInput(nir_tex_instr *tex)
{
   const int ci = nir_tex_instr_src_index(tex, nir_tex_src_coord);

   if (ci < 0 || tex->op != nir_texop_tex ||
       (tex->sampler_dim != GLSL_SAMPLER_DIM_2D &&
        tex->sampler_dim != GLSL_SAMPLER_DIM_EXTERNAL) ||
       tex->is_array || tex->is_shadow || tex->texture_index >= SGX_MAX_SAMPLERS ||
       key->tex.tex_kind[tex->texture_index] > SGX_TEX_WIDE)
      return -1;
   nir_instr *p = nir_def_instr(tex->src[ci].src.ssa);
   /* a move or vec2 of the input's x and y is the same */
   if (p->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(p);
      nir_def *from = alu->src[0].src.ssa;

      if (alu->op == nir_op_mov && alu->src[0].swizzle[0] == 0 &&
          alu->src[0].swizzle[1] == 1) {
         p = nir_def_instr(from);
      } else if (alu->op == nir_op_vec2 && alu->src[1].src.ssa == from &&
                 alu->src[0].swizzle[0] == 0 && alu->src[1].swizzle[0] == 1) {
         p = nir_def_instr(from);
      } else {
         return -1;
      }
   }
   if (p->type != nir_instr_type_intrinsic)
      return -1;
   nir_intrinsic_instr *in = nir_instr_as_intrinsic(p);
   if (in->intrinsic != nir_intrinsic_load_input || nir_intrinsic_component(in) != 0 ||
       in->num_components < 2)
      return -1;
   const unsigned loc = static_cast<unsigned>(nir_intrinsic_base(in)) + ConstOffset(&in->src[0]);
   nir_foreach_shader_in_variable(var, s) {
      if (var->data.driver_location == loc)
         return var->data.location == VARYING_SLOT_POS ||
                var->data.location == VARYING_SLOT_PNTC ||
                var->data.location == VARYING_SLOT_FACE ? -1 : static_cast<int>(loc);
   }
   return -1;
}

/*
 * The texture read the PDS issues, as Sony's: the program's first that it
 * can (libgxm's programs issue texture 0 and read every other dependently,
 * the SGX hardware notes).  Its coordinate source goes, and with it the
 * input's loads that only it used: the PDS reads the coordinate set itself.
 */
void
Tx::FindPdsTex()
{
   nir_function_impl *impl = nir_shader_get_entrypoint(s);

   sh->pds_tex_unit = -1;
   if (key->stage != SGX_STAGE_FRAGMENT)
      return;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_tex)
            continue;
         nir_tex_instr *tex = nir_instr_as_tex(instr);
         const int loc = PdsTexInput(tex);

         if (loc >= 0 && !pds_tex) {
            pds_tex = tex;
            pds_loc = static_cast<unsigned>(loc);
         } else if (pds_tex && static_cast<unsigned>(loc) == pds_loc && loc >= 0 &&
                    tex->op == pds_tex->op && tex->texture_index == pds_tex->texture_index &&
                    tex->sampler_index == pds_tex->sampler_index) {
            /* the same read again (another branch, say): the same texel */
            pds_same.push_back(tex);
         }
      }
   }
   if (!pds_tex)
      return;
   nir_tex_instr_remove_src(pds_tex, nir_tex_instr_src_index(pds_tex, nir_tex_src_coord));
   for (nir_tex_instr *t : pds_same)
      nir_tex_instr_remove_src(t, nir_tex_instr_src_index(t, nir_tex_src_coord));
   nir_opt_dce(s);
   sh->pds_tex_unit = static_cast<int>(pds_tex->texture_index);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);

         if (in->intrinsic == nir_intrinsic_load_input &&
             static_cast<unsigned>(nir_intrinsic_base(in)) + ConstOffset(&in->src[0]) == pds_loc)
            sh->pds_tex_coord_read = true;
      }
   }

   /* The texel in F16, two words, when it goes to the colour output as it
    * is and the epilogue packs it so: an F32 texel costs the shading about
    * 40% more than an F16 one (DevKit tbk80, gpubench's tex).  Every format
    * the driver samples has channels of 8 bits or fewer, which an F16 read
    * returns exactly (the SGX hardware notes). */
   usse_blend hwb = {};
   nir_instr *user = nullptr;
   unsigned uses = 0;

   if (!HwBlend(key, &hwb) && (key->fs.blend_enable || (key->fs.colormask & 0xf) != 0xf))
      return;
   if (key->fs.color_fmt != SGX_COLOR_U8888 || DirectTargets() ||
       key->tex.tex_kind[pds_tex->texture_index] != SGX_TEX_NARROW)
      return;
   if (!pds_same.empty())
      return;
   nir_foreach_use_including_if(src, &pds_tex->def) {
      uses++;
      if (!nir_src_is_if(src))
         user = nir_src_use_instr(src);
   }
   if (uses != 1 || !user || user->type != nir_instr_type_intrinsic)
      return;
   nir_intrinsic_instr *st = nir_instr_as_intrinsic(user);
   if (st->intrinsic != nir_intrinsic_store_output || st->src[0].ssa != &pds_tex->def ||
       nir_intrinsic_component(st) != 0 || st->num_components != 4 ||
       (nir_intrinsic_write_mask(st) & 0xf) != 0xf)
      return;
   const unsigned out = static_cast<unsigned>(nir_intrinsic_base(st)) + ConstOffset(&st->src[1]);
   nir_foreach_shader_out_variable(var, s) {
      /* gl_FragColor beside targets the program stores: those take the texel too */
      if (var->data.driver_location == out &&
          ((var->data.location == FRAG_RESULT_COLOR && key->fs.rt[1] == SGX_RT_PBE &&
            key->fs.rt[2] == SGX_RT_PBE && key->fs.rt[3] == SGX_RT_PBE) ||
           var->data.location == FRAG_RESULT_DATA0))
         sh->pds_tex_f16 = true;
   }
}

/* The reads of every value */
void
Tx::CountUses()
{
   nir_foreach_block(block, nir_shader_get_entrypoint(s)) {
      nir_foreach_instr(instr, block) {
         nir_def *d = nir_instr_def(instr);
         unsigned uses = 0;

         if (!d)
            continue;
         nir_foreach_use_including_if(src, d)
            uses++;
         vals[d->index].uses = uses;
      }
   }
}

Tx::Lit *
Tx::FindLit(const uint32_t *bits, unsigned words)
{
   for (Lit &l : lits)
      if (l.words == words && !memcmp(l.bits, bits, sizeof(l.bits)))
         return &l;
   return nullptr;
}

/* The reads of every value, each uniform slot's width and the literals'
 * reads, whether it kills */
void
Tx::Scan()
{
   nir_function_impl *impl = nir_shader_get_entrypoint(s);

   CountUses();
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_load_const) {
            nir_load_const_instr *lc = nir_instr_as_load_const(instr);
            float v[4];
            uint32_t bits[4];
            unsigned words, reads;
            bool alu_only;
            Lit *l;

            LoadConstValue(lc, v);
            words = LiteralWords(v, lc->def.num_components, bits);
            bool offsets;

            reads = words ? ValueReads(&lc->def, &alu_only, &offsets) : 0;
            if (!reads)
               continue;
            l = FindLit(bits, words);
            if (!l) {
               lits.push_back(Lit{{bits[0], bits[1], bits[2], bits[3]}, words, 0, false, -1,
                                  words == 2 && !bits[1] && bits[0] < (1u << 14), false});
               l = &lits.back();
            }
            l->reads += reads;
            l->fixed |= !alu_only;
            l->offsets &= offsets;
            continue;
         }
         if (instr->type == nir_instr_type_tex) {
            const nir_tex_instr *tex = nir_instr_as_tex(instr);
            const uint32_t bit = 1u << tex->texture_index;
            const uint8_t kind = tex->texture_index < SGX_MAX_SAMPLERS ?
                                 key->tex.tex_kind[tex->texture_index] : 0;

            samplers_used |= bit;
            if (tex->op == nir_texop_txs || tex->op == nir_texop_query_levels)
               tex_extra[0] |= bit;
            else if (tex->op == nir_texop_custom_border_color_agx)
               tex_extra[4] |= bit;
            else if (tex->backend_flags & SGX_TEX_SLICE)
               tex_extra[1] |= bit;
            else if (kind == SGX_TEX_PLANES || kind == SGX_TEX_RAW_PLANES)
               tex_extra[2] |= bit;
            else if (tex->is_array)
               tex_extra[3] |= bit;
            continue;
         }
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);

         switch (in->intrinsic) {
         case nir_intrinsic_load_uniform: {
            nir_const_value *cv = nir_src_as_const_value(in->src[0]);
            const unsigned slot = static_cast<unsigned>(nir_intrinsic_base(in)) +
                                  (cv ? cv[0].u32 : 0);

            if (slot >= 256)
               Refuse("uniform slot out of range");
            if (!cv) {
               uniform_dynamic = true;   /* loaded from memory (UniformLoad) */
               break;
            }
            if (in->num_components > uniform_comps[slot])
               uniform_comps[slot] = in->num_components;
            if (uniform_reads[slot] < UINT16_MAX)
               uniform_reads[slot]++;
            break;
         }
         case nir_intrinsic_load_ubo: {
            nir_const_value *bi = nir_src_as_const_value(in->src[0]);

            if (bi && bi[0].u32 + 1 < SGX_MAX_UBOS)
               ubo_blocks |= 1u << (bi[0].u32 + 1);
            ubo_const |= nir_src_is_const(in->src[1]);
            break;
         }
         /* SsboAddress's words: the base less one word for a load, the base for a store or
          * an atomic, the size */
         case nir_intrinsic_load_ssbo:
         case nir_intrinsic_store_ssbo:
         case nir_intrinsic_ssbo_atomic:
         case nir_intrinsic_ssbo_atomic_swap:
         case nir_intrinsic_get_ssbo_size: {
            nir_const_value *bi = nir_src_as_const_value(
               in->src[in->intrinsic == nir_intrinsic_store_ssbo ? 1 : 0]);
            const unsigned word = in->intrinsic == nir_intrinsic_load_ssbo ? 1 :
                                  in->intrinsic == nir_intrinsic_get_ssbo_size ? 2 : 0;

            if (bi && bi[0].u32 < SGX_MAX_BLOCKS)
               ssbo_words.set(bi[0].u32 * 4 + word);
            break;
         }
         case nir_intrinsic_load_input:
            if (key->stage == SGX_STAGE_VERTEX)
               max_attrib = std::max(max_attrib, static_cast<int>(nir_intrinsic_base(in)) +
                                     static_cast<int>(nir_src_is_const(in->src[0]) ?
                                                      nir_src_as_uint(in->src[0]) : 0));
            break;
         case nir_intrinsic_load_vertex_id_zero_base:
            sh->reads_vertex_id = true;
            break;
         case nir_intrinsic_store_output:
            /* transform feedback places a vertex by IR0 and IR1 */
            if (key->stage == SGX_STAGE_VERTEX && key->vs.xfb)
               sh->reads_vertex_id = sh->reads_instance_id = true;
            if (key->stage == SGX_STAGE_FRAGMENT &&
                nir_intrinsic_io_semantics(in).location == FRAG_RESULT_DEPTH)
               writes_depth = true;
            break;
         case nir_intrinsic_load_instance_id:
            sh->reads_instance_id = true;
            break;
         case nir_intrinsic_terminate:
         case nir_intrinsic_terminate_if:
         case nir_intrinsic_demote:
         case nir_intrinsic_demote_if:
            uses_kill = true;
            break;
         default:
            break;
         }
      }
   }
}

/*
 * The uniform slots read with constant offsets and the literals ALU
 * instructions read go into secondary attributes, the most read first, as
 * far as they fit beside the samplers' words (and the extra words of some
 * reads and of the targets the program stores), the uniform blocks' bases
 * and limits, the literals other instructions read and room for the code
 * generator's own (clamps, conversions, the kill's control word, the blend
 * colour, the memory bases); the rest are loaded from memory where they are
 * read (UniformLoad, LoadConst), as psp2cgc does with what its secondary
 * attributes cannot hold.  A literal in memory is loaded before each
 * instruction that reads it (RematLiterals): the fewest reads go there.
 */
void
Tx::PlaceUniforms()
{
   struct Item {
      unsigned reads, words;
      int slot, lit;
   };
   std::vector<Item> order;
   unsigned budget, used = 0, fixed = 0, rows = 0, extra = 0;
   const unsigned samplers = static_cast<unsigned>(__builtin_popcount(samplers_used));
   const unsigned blocks = static_cast<unsigned>(__builtin_popcount(ubo_blocks));

   for (unsigned i = 0; i < 5; i++)
      extra += 4 * static_cast<unsigned>(__builtin_popcount(tex_extra[i]));
   extra += static_cast<unsigned>(ssbo_words.count());
   if (key->stage == SGX_STAGE_FRAGMENT)
      for (unsigned i = 0; i < SGX_MAX_RTS; i++)
         extra += key->fs.rt[i] != SGX_RT_PBE ? 4 : 0;   /* SGX_SA_RT */
   /* where the samplers' words and the textures' others pass the attributes (sixteen units of
    * arrays and 3D textures), the size, 3D, array and border words go to the draw's block in
    * memory, a load before each read (TexWords); the second planes' stay, sampler words */
   const unsigned movable = 4 * static_cast<unsigned>(__builtin_popcount(tex_extra[0]) +
                                                      __builtin_popcount(tex_extra[1]) +
                                                      __builtin_popcount(tex_extra[3]) +
                                                      __builtin_popcount(tex_extra[4]));

   if (movable && samplers * 4 + extra + blocks * 2 + sa_reserve > SGX_MAX_SA) {
      tex_mem = true;
      extra = extra - movable + 1;
   }

   for (unsigned slot = 0; slot < 256; slot++)
      if (uniform_reads[slot])
         order.push_back({uniform_reads[slot], (uniform_comps[slot] + 1u) & ~1u,
                          static_cast<int>(slot), -1});
   for (unsigned i = 0; i < lits.size(); i++) {
      const unsigned words = lits[i].words;

      if (lits[i].fixed)
         fixed += words;
      order.push_back({lits[i].reads, words, -1, static_cast<int>(i)});
   }
   std::stable_sort(order.begin(), order.end(), [](const Item &a, const Item &b) {
      return a.reads > b.reads;
   });
   budget = SGX_MAX_SA -
            std::min<unsigned>(SGX_MAX_SA, samplers * 4 + extra + blocks * 2 + sa_reserve);
   plan[0] = budget;
   plan[2] = fixed;
   plan[3] = samplers * 4 + extra + blocks * 2 + sa_reserve;
   for (const Item &it : order) {
      if (used + it.words <= budget)
         used += it.words;
      else if (it.slot >= 0)
         uniform_mem[it.slot] = true;
      else if (lits[it.lit].fixed && lits[it.lit].offsets)
         lits[it.lit].built = true;
      else
         lits[it.lit].mem = static_cast<int>(rows++);
   }
   plan[1] = used;
   plan[4] = rows;
   /* the copy's base word first, at sa0, where psp2cgc keeps its buffer
    * bases */
   bool mem = uniform_dynamic;

   for (unsigned slot = 0; slot < 256; slot++)
      mem |= uniform_mem[slot];
   if (mem)
      SaUniformBase();
   if (rows) {
      sh->mem_literals = static_cast<uint32_t *>(calloc(rows * 4, sizeof(uint32_t)));
      if (!sh->mem_literals)
         Refuse("out of memory");
      sh->num_mem_literals = rows;
      for (const Lit &l : lits)
         if (l.mem >= 0)
            memcpy(&sh->mem_literals[4 * l.mem], l.bits, sizeof(l.bits));
      SaLiteralBase();
   }
}

/*
 * Every literal in memory a load before each instruction reading it, so
 * that it holds a register for that instruction alone: tgsi_to_nir puts the
 * constants at the top, and a value loaded there would live until its last
 * read.
 */
void
Tx::RematLiterals()
{
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   std::vector<nir_load_const_instr *> moved;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         nir_load_const_instr *lc;
         float v[4];
         uint32_t bits[4];
         unsigned words;
         const Lit *l;

         if (instr->type != nir_instr_type_load_const)
            continue;
         lc = nir_instr_as_load_const(instr);
         LoadConstValue(lc, v);
         words = LiteralWords(v, lc->def.num_components, bits);
         l = words ? FindLit(bits, words) : nullptr;
         if (l && l->mem >= 0)
            moved.push_back(lc);
      }
   }
   for (nir_load_const_instr *lc : moved) {
      std::vector<std::pair<nir_instr *, nir_load_const_instr *>> copies;

      nir_foreach_use_safe(src, &lc->def) {
         nir_instr *user = nir_src_use_instr(src);
         nir_load_const_instr *c = nullptr;

         for (const auto &p : copies)
            if (p.first == user)
               c = p.second;
         if (!c) {
            c = nir_load_const_instr_create(s, lc->def.num_components, lc->def.bit_size);
            memcpy(c->value, lc->value, sizeof(*lc->value) * lc->def.num_components);
            nir_instr_insert_before(user, &c->instr);
            copies.emplace_back(user, c);
         }
         nir_src_rewrite(src, &c->def);
      }
      /* an ALU-only literal (PlaceUniforms): no if reads it */
      if (nir_def_is_unused(&lc->def))
         nir_instr_remove(&lc->instr);
   }
   nir_index_ssa_defs(impl);
   vals.assign(impl->ssa_alloc + 1, Val{});
   CountUses();
}

/* ---- fragment epilogue: blending and the colour write ---- */

/* A gallium blend factor as the DDK's GLES2 numbering, or -1 */
int
HwBlendFactor(unsigned factor)
{
   switch (factor) {
   case PIPE_BLENDFACTOR_ZERO: return USSE_BF_ZERO;
   case PIPE_BLENDFACTOR_ONE: return USSE_BF_ONE;
   case PIPE_BLENDFACTOR_SRC_COLOR: return USSE_BF_SRC_COLOR;
   case PIPE_BLENDFACTOR_INV_SRC_COLOR: return USSE_BF_INV_SRC_COLOR;
   case PIPE_BLENDFACTOR_SRC_ALPHA: return USSE_BF_SRC_ALPHA;
   case PIPE_BLENDFACTOR_INV_SRC_ALPHA: return USSE_BF_INV_SRC_ALPHA;
   case PIPE_BLENDFACTOR_DST_ALPHA: return USSE_BF_DST_ALPHA;
   case PIPE_BLENDFACTOR_INV_DST_ALPHA: return USSE_BF_INV_DST_ALPHA;
   case PIPE_BLENDFACTOR_DST_COLOR: return USSE_BF_DST_COLOR;
   case PIPE_BLENDFACTOR_INV_DST_COLOR: return USSE_BF_INV_DST_COLOR;
   case PIPE_BLENDFACTOR_SRC_ALPHA_SATURATE: return USSE_BF_SRC_ALPHA_SAT;
   default: return -1;          /* the constant and dual-source factors */
   }
}

int
HwBlendEq(unsigned func)
{
   switch (func) {
   case PIPE_BLEND_ADD: return USSE_BEQ_ADD;
   case PIPE_BLEND_SUBTRACT: return USSE_BEQ_SUB;
   case PIPE_BLEND_REVERSE_SUBTRACT: return USSE_BEQ_REVSUB;
   default: return -1;          /* MIN, MAX */
   }
}

/*
 * The blend as one SOP2 of the packed colour and the target's, the way the
 * DDK's GLES2 driver blends (use.c CreateFBBlendUSECode, two-source case):
 * a full colour mask, ADD, SUBTRACT or REVERSE_SUBTRACT on both, and no
 * constant factor.  Everything else blends in f32.
 */
bool
HwBlend(const sgx_key *k, usse_blend *b)
{
   int ce, ae, cs, cd, as, ad;

   if (!k->fs.blend_enable || (k->fs.colormask & 0xf) != 0xf)
      return false;
   ce = HwBlendEq(k->fs.rgb_func);
   ae = HwBlendEq(k->fs.alpha_func);
   cs = HwBlendFactor(k->fs.rgb_src);
   cd = HwBlendFactor(k->fs.rgb_dst);
   as = HwBlendFactor(k->fs.alpha_src);
   ad = HwBlendFactor(k->fs.alpha_dst);
   if (ce < 0 || ae < 0 || cs < 0 || cd < 0 || as < 0 || ad < 0)
      return false;
   /* Reverse subtract swaps the sources and flips SRC_ALPHA_SATURATE to
    * the DDK's DSTALPHA_SATURATE, a complemented MINSRC1A1MSRC2A: that is
    * 1 - min(Ad, 1 - As), not min(As, 1 - Ad) */
   if (ce == USSE_BEQ_REVSUB && (cs == USSE_BF_SRC_ALPHA_SAT || cd == USSE_BF_SRC_ALPHA_SAT))
      return false;
   b->col_eq = static_cast<uint8_t>(ce);
   b->alpha_eq = static_cast<uint8_t>(ae);
   b->col_src = static_cast<uint8_t>(cs);
   b->col_dst = static_cast<uint8_t>(cd);
   b->alpha_src = static_cast<uint8_t>(as);
   b->alpha_dst = static_cast<uint8_t>(ad);
   return true;
}

/* A blend factor over four lanes (the colour's, or the alpha's in every
 * lane when `alpha`); one reference */
Operand
Tx::BlendFactor(unsigned factor, const Operand &src, const Operand &dst, bool alpha)
{
   const float ones[4] = {1, 1, 1, 1}, zeros[4] = {0, 0, 0, 0};
   Operand f, t;
   bool inv = false;

   auto alpha_of = [](Operand o) {
      o.swz = {o.swz[3], o.swz[3], o.swz[3], o.swz[3]};
      return o;
   };

   switch (factor) {
   case PIPE_BLENDFACTOR_ONE: return ConstVec(ones, 4);
   case PIPE_BLENDFACTOR_ZERO: return ConstVec(zeros, 4);
   case PIPE_BLENDFACTOR_INV_SRC_COLOR: inv = true; FALLTHROUGH;
   case PIPE_BLENDFACTOR_SRC_COLOR: f = alpha ? alpha_of(src) : src; break;
   case PIPE_BLENDFACTOR_INV_SRC_ALPHA: inv = true; FALLTHROUGH;
   case PIPE_BLENDFACTOR_SRC_ALPHA: f = alpha_of(src); break;
   case PIPE_BLENDFACTOR_INV_DST_COLOR: inv = true; FALLTHROUGH;
   case PIPE_BLENDFACTOR_DST_COLOR: f = alpha ? alpha_of(dst) : dst; break;
   case PIPE_BLENDFACTOR_INV_DST_ALPHA: inv = true; FALLTHROUGH;
   case PIPE_BLENDFACTOR_DST_ALPHA: f = alpha_of(dst); break;
   case PIPE_BLENDFACTOR_SRC_ALPHA_SATURATE: {
      if (alpha)
         return ConstVec(ones, 4);
      Operand na = alpha_of(dst);

      na.mod = Negated(na.mod);
      t = Binary(VecOp::Add, na, ConstVec(ones, 4), 4);         /* 1 - Ad */
      f = Binary(VecOp::Min, alpha_of(src), t, 4);
      Unref(t);
      return f;
   }
   case PIPE_BLENDFACTOR_INV_CONST_COLOR: inv = true; FALLTHROUGH;
   case PIPE_BLENDFACTOR_CONST_COLOR:
      f.reg = Reg::Sa(static_cast<uint8_t>(SaBlendColor()));
      f.swz = XYZW;
      if (alpha)
         f = alpha_of(f);
      break;
   case PIPE_BLENDFACTOR_INV_CONST_ALPHA: inv = true; FALLTHROUGH;
   case PIPE_BLENDFACTOR_CONST_ALPHA:
      f.reg = Reg::Sa(static_cast<uint8_t>(SaBlendColor()));
      f.swz = WWWW;
      break;
   default:
      Refuse("blend factor not supported");
   }
   if (!inv) {
      Ref(f);
      return f;
   }
   f.mod = Negated(f.mod);
   return Binary(VecOp::Add, f, ConstVec(ones, 4), 4);
}

/* Target rt's blend: target 0's in the key's own fields, the others' in rt_blend */
Tx::BlendEq
Tx::RtBlend(unsigned rt) const
{
   const sgx_key *k = key;

   if (rt == 0)
      return {k->fs.rgb_func, k->fs.rgb_src, k->fs.rgb_dst, k->fs.alpha_func, k->fs.alpha_src,
              k->fs.alpha_dst};
   return {k->fs.rt_blend[rt].rgb_func, k->fs.rt_blend[rt].rgb_src, k->fs.rt_blend[rt].rgb_dst,
           k->fs.rt_blend[rt].alpha_func, k->fs.rt_blend[rt].alpha_src,
           k->fs.rt_blend[rt].alpha_dst};
}

/* The f32 blend of src with the target's colour by q; one reference */
Operand
Tx::Blend(const Operand &src, const Operand &dst, const BlendEq &q)
{
   Operand part[2];
   const bool same = q.rgb_func == q.alpha_func && q.rgb_src == q.alpha_src &&
                     q.rgb_dst == q.alpha_dst &&
                     q.rgb_src != PIPE_BLENDFACTOR_SRC_ALPHA_SATURATE &&
                     q.rgb_dst != PIPE_BLENDFACTOR_SRC_ALPHA_SATURATE;

   for (unsigned i = 0; i < (same ? 1u : 2u); i++) {
      const bool alpha = i == 1;
      const unsigned func = alpha ? q.alpha_func : q.rgb_func;
      const unsigned sf = alpha ? q.alpha_src : q.rgb_src;
      const unsigned df = alpha ? q.alpha_dst : q.rgb_dst;

      if (func == PIPE_BLEND_MIN || func == PIPE_BLEND_MAX) {
         part[i] = Binary(func == PIPE_BLEND_MIN ? VecOp::Min : VecOp::Max, src, dst, 4);
         continue;
      }
      Operand fs = BlendFactor(sf, src, dst, alpha);
      Operand fd = BlendFactor(df, src, dst, alpha);
      Operand a = Binary(VecOp::Mul, src, fs, 4);
      Operand b = Binary(VecOp::Mul, dst, fd, 4);

      Unref(fs);
      Unref(fd);
      if (func == PIPE_BLEND_SUBTRACT)
         b.mod = Negated(b.mod);
      else if (func == PIPE_BLEND_REVERSE_SUBTRACT)
         a.mod = Negated(a.mod);
      part[i] = Binary(VecOp::Add, a, b, 4);
      Unref(a);
      Unref(b);
   }
   if (same)
      return part[0];
   Operand out = Fresh(4);

   StoreOperand(out.reg, 0x7, part[0]);
   StoreOperand(out.reg, 0x8, part[1]);
   Unref(part[0]);
   Unref(part[1]);
   return out;
}

/* a target the program stores itself with a colour mask, or reads: the pixel's address
 * wanted (TargetAddress) */
bool
Tx::PixelAddressed() const
{
   for (unsigned i = 0; i < SGX_MAX_RTS; i++) {
      if (key->fs.rt[i] == SGX_RT_PBE)
         continue;
      if (s->info.fs.uses_fbfetch_output ||
          (i ? key->fs.rt_colormask[i] : key->fs.colormask & 0xf))
         return true;
   }
   return false;
}

/* a target the program stores itself (sgx_rt) */
bool
Tx::DirectTargets() const
{
   for (unsigned i = 0; i < SGX_MAX_RTS; i++)
      if (key->fs.rt[i] != SGX_RT_PBE)
         return true;
   return false;
}

/*
 * A translucent program into a multisampled target (key fs.samples): the DDK's
 * GLES2 driver on this core blends such a draw in a phase of its own that
 * runs per sample where a pixel's samples differ, after the program's
 * phases at pixel rate (use.c bSeparateBlendPhase: PHAS with
 * RATE_SELECTIVE and WAITCOND_NONE). The colour crosses into that phase in
 * primary attributes, which the samples of a pixel share: no instance of the
 * blend phase writes them, and the program keeps its values in temporaries
 * ("Translucent MSAA cannot write to PAs (as they shared with all
 * subsamples)", use.c bReadOnlyPAs). The pixel's task takes the temporaries
 * once for each sample ("Need to allocate 4 times as many temps if running
 * at sample rate"; libgxm scales a pixel program's temporaries by its 2 or 4
 * samples, CalculatePixelDMSInfo's caller 0x81013864).
 */
bool
Tx::SampleBlend() const
{
   return key->stage == SGX_STAGE_FRAGMENT && key->fs.samples > 1 && !SampleRate();
}

/*
 * A program run per sample (key fs.sample_rate): its first phase, at pixel rate, does
 * nothing and leads into the per-sample phase SampleBlend's blend runs in (PHAS rate 2,
 * every sample), which holds the whole program: the primary attributes (the iterated inputs)
 * only read, the temporaries every sample's. Its blend then runs per sample as it is.
 */
bool
Tx::SampleRate() const
{
   return key->stage == SGX_STAGE_FRAGMENT && key->fs.sample_rate > 1;
}

/* The bytes a pixel of a target the program stores takes (a W128 plane's) */
static unsigned
TargetBytes(uint8_t kind)
{
   switch (kind) {
   case SGX_RT_U8:
   case SGX_RT_I8:
      return 1;
   case SGX_RT_U88:
   case SGX_RT_I8X2:
   case SGX_RT_I16:
   case SGX_RT_F16:
   case SGX_RT_U565:
   case SGX_RT_U5551:
   case SGX_RT_U4444:
      return 2;
   case SGX_RT_W64:
   case SGX_RT_W128:
   case SGX_RT_I16X4:
   case SGX_RT_F16X4:
      return 8;
   default:
      return 4;
   }
}

/* The bits of a target's word that hold channel c, 0 for none */
static uint32_t
TargetChannelBits(uint8_t kind, unsigned c)
{
   static const uint32_t f16[4] = {0xffff, 0xffff0000u, 0, 0};
   static const uint32_t f11[4] = {0x7ff, 0x7ffu << 11, 0x3ffu << 22, 0};
   static const uint32_t u10[4] = {0x3ff, 0x3ffu << 10, 0x3ffu << 20, 0x3u << 30};

   switch (kind) {
   case SGX_RT_F16:
      return c == 0 ? 0xffff : 0;
   case SGX_RT_F16X2:
      return f16[c];
   case SGX_RT_W32:
      return c == 0 ? 0xffffffffu : 0;
   case SGX_RT_F11F11F10:
      return f11[c];
   case SGX_RT_U10X3_2:
   case SGX_RT_N10X3_2:
      return u10[c];
   default:
      return 0;
   }
}

/*
 * The words of a pixel of target kind `kind` from the colour in the quad
 * vals: 1 or 2 (a W128's first plane), into words.  The plain kinds' words
 * are vals' lanes; a packed one's lie in *held, a new quad (one reference,
 * *have_held set).
 */
unsigned
Tx::TargetWords(uint8_t kind, const Operand &vals, Reg words[2], Operand *held, bool *have_held)
{
   auto lane = [&](const Operand &q, unsigned c) {
      return Reg{q.reg.bank, static_cast<uint16_t>(q.reg.n + c)};
   };
   /* dst = (lo & mask) | (hi & mask) << shift */
   auto join = [&](Reg dst, Reg lo, Reg hi, uint32_t mask, unsigned shift) {
      Operand t = Fresh(1);

      e.Bitwise(BwOp::And, dst, IOp::R(lo), IOp::R(IntLit(mask)));
      e.Bitwise(BwOp::And, t.reg, IOp::R(hi), IOp::R(IntLit(mask)));
      e.Bitwise(BwOp::Shl, t.reg, IOp::R(t.reg), IOp::Imm(static_cast<uint8_t>(shift)));
      e.Bitwise(BwOp::Or, dst, IOp::R(dst), IOp::R(t.reg));
      Unref(t);
   };
   /* dst |= ((src >> shr) & mask) << shl */
   auto field = [&](Reg dst, Reg src, unsigned shr, uint32_t mask, unsigned shl, bool first) {
      Operand t = Fresh(1);
      const Reg to = first ? dst : t.reg;

      if (shr)
         e.Bitwise(BwOp::Shr, to, IOp::R(src), IOp::Imm(static_cast<uint8_t>(shr)));
      e.Bitwise(BwOp::And, to, IOp::R(shr ? to : src), IOp::R(IntLit(mask)));
      if (shl)
         e.Bitwise(BwOp::Shl, to, IOp::R(to), IOp::Imm(static_cast<uint8_t>(shl)));
      if (!first)
         e.Bitwise(BwOp::Or, dst, IOp::R(dst), IOp::R(t.reg));
      Unref(t);
   };

   *have_held = false;
   switch (kind) {
   case SGX_RT_W32:
   case SGX_RT_I8:
   case SGX_RT_I16:
      words[0] = lane(vals, 0);
      return 1;
   case SGX_RT_W64:
   case SGX_RT_W128:
      words[0] = lane(vals, 0);
      words[1] = lane(vals, 1);
      return 2;
   default:
      break;
   }

   *held = Fresh(4);
   *have_held = true;
   const Reg h0 = lane(*held, 0), h1 = lane(*held, 1), h2 = lane(*held, 2);

   words[0] = h0;
   words[1] = h1;
   switch (kind) {
   case SGX_RT_I8X2:
      join(h0, lane(vals, 0), lane(vals, 1), 0xff, 8);
      return 1;
   case SGX_RT_I8X4:
      join(h0, lane(vals, 0), lane(vals, 1), 0xff, 8);
      join(h1, lane(vals, 2), lane(vals, 3), 0xff, 8);
      e.Bitwise(BwOp::Shl, h1, IOp::R(h1), IOp::Imm(16));
      e.Bitwise(BwOp::Or, h0, IOp::R(h0), IOp::R(h1));
      return 1;
   case SGX_RT_I16X2:
      join(h0, lane(vals, 0), lane(vals, 1), 0xffff, 16);
      return 1;
   case SGX_RT_I16X4:
      join(h0, lane(vals, 0), lane(vals, 1), 0xffff, 16);
      join(h1, lane(vals, 2), lane(vals, 3), 0xffff, 16);
      return 2;
   case SGX_RT_U10X3_2:
      join(h0, lane(vals, 0), lane(vals, 1), 0x3ff, 10);
      field(h0, lane(vals, 2), 0, 0x3ff, 20, false);
      field(h0, lane(vals, 3), 0, 0x3, 30, false);
      return 1;
   case SGX_RT_N10X3_2: {
      /* unorm: each channel clamped to [0, 1], x 1023 (alpha x 3), rounded to nearest */
      const float zeros[4] = {0, 0, 0, 0}, ones[4] = {1, 1, 1, 1};
      const float scale[4] = {1023, 1023, 1023, 3}, half[4] = {0.5f, 0.5f, 0.5f, 0.5f};
      Operand lo = Binary(VecOp::Max, vals, ConstVec(zeros, 4), 4);
      Operand cl = Binary(VecOp::Min, lo, ConstVec(ones, 4), 4);
      Unref(lo);
      Operand sc = Binary(VecOp::Mul, cl, ConstVec(scale, 4), 4);
      Unref(cl);
      Operand rd = Binary(VecOp::Add, sc, ConstVec(half, 4), 4);
      Unref(sc);
      Operand iv = FloatToInt(rd, 4, false);
      Unref(rd);
      join(h0, lane(iv, 0), lane(iv, 1), 0x3ff, 10);
      field(h0, lane(iv, 2), 0, 0x3ff, 20, false);
      field(h0, lane(iv, 3), 0, 0x3, 30, false);
      Unref(iv);
      return 1;
   }
   case SGX_RT_U8888:
   case SGX_RT_U8:
   case SGX_RT_U88:
      /* the bytes r g b a; the store takes the low one or two */
      e.PackU8(h0, Pair(vals.reg, 0), Pair(vals.reg, 1));
      return 1;
   case SGX_RT_U565:
   case SGX_RT_U5551:
   case SGX_RT_U4444: {
      /* the bytes r g b a in h0, each cut to its field's top bits */
      static const struct { uint8_t bits, shl; } f[3][4] = {
         {{5, 11}, {6, 5}, {5, 0}, {0, 0}},
         {{5, 10}, {5, 5}, {5, 0}, {1, 15}},
         {{4, 8}, {4, 4}, {4, 0}, {4, 12}},
      };
      const unsigned k = kind - SGX_RT_U565;

      e.PackU8(h0, Pair(vals.reg, 0), Pair(vals.reg, 1));
      for (unsigned c = 0; c < 4; c++)
         if (f[k][c].bits)
            field(h2, h0, c * 8 + 8 - f[k][c].bits, (1u << f[k][c].bits) - 1, f[k][c].shl, c == 0);
      words[0] = h2;
      return 1;
   }
   case SGX_RT_F16:
   case SGX_RT_F16X2:
   case SGX_RT_F16X4:
      /* four halves in h0 (r low, g high) and h1 (b, a); F32 to F16
       * saturates at the largest finite half (the Vita emulator
       * docs/sgx/usse-instructions.md) */
      e.PackF16({h0, 0xf}, Pair(vals.reg, 0), Pair(vals.reg, 1));
      return kind == SGX_RT_F16X4 ? 2 : 1;
   case SGX_RT_F11F11F10: {
      /* the halves of the colour clamped at 0 (the format has no sign),
       * cut to 6 and 5 mantissa bits: the half's exponent is the F11's
       * and F10's (5 bits, bias 15), so (h >> 4) and (h >> 5) */
      const float zeros[4] = {0, 0, 0, 0};
      Operand pos = Binary(VecOp::Max, vals, ConstVec(zeros, 4), 4);

      e.PackF16({h0, 0xf}, Pair(pos.reg, 0), Pair(pos.reg, 1));
      Unref(pos);
      field(h2, h0, 4, 0x7ff, 0, true);
      field(h2, h0, 20, 0x7ff, 11, false);
      field(h2, h1, 5, 0x3ff, 22, false);
      words[0] = h2;
      return 1;
   }
   default:
      Refuse("a render target of an unknown store");
   }
}

/*
 * The colour v of target rt stored at the pixel's place: the position
 * iterator's pixel centre made an integer (the centre's .5 truncated), then
 * base + y x stride + x x the texel's bytes (mad.i32 on 16-bit halves:
 * rows and strides under 65536), its words stored with sta32, its bytes
 * or half-words with the 8- and 16-bit stores (the PowerVR driver's
 * direct writes to an extra target, b: usegen.c).
 */
/* The byte address of the pixel in target rt (a W128's first plane); one reference */
/* A per-sample run's sample: INSTANCEVALIDMASK (g20) is 1 << it (the SGX hardware notes),
 * so of its 1, 2, 4 or 8 ((m >> 1 | m >> 3) & 1) | ((m >> 1 | m >> 2) & 2): masked, as a run
 * on a pixel two objects split reads all its object's samples */
Operand
Tx::SampleIndex()
{
   Operand m = Fresh(1), a = Fresh(1), b = Fresh(1), r = Fresh(1);

   /* a shift reads a special register as 0: copied first */
   e.Bitwise(BwOp::Or, m.reg, IOp::R(Reg::C(0x54)), IOp::Imm(0));
   e.Bitwise(BwOp::Shr, a.reg, IOp::R(m.reg), IOp::Imm(1));
   e.Bitwise(BwOp::Shr, b.reg, IOp::R(m.reg), IOp::Imm(3));
   e.Bitwise(BwOp::Or, b.reg, IOp::R(a.reg), IOp::R(b.reg));
   e.Bitwise(BwOp::And, r.reg, IOp::R(b.reg), IOp::Imm(1));
   e.Bitwise(BwOp::Shr, b.reg, IOp::R(m.reg), IOp::Imm(2));
   e.Bitwise(BwOp::Or, b.reg, IOp::R(a.reg), IOp::R(b.reg));
   e.Bitwise(BwOp::And, b.reg, IOp::R(b.reg), IOp::Imm(2));
   e.Bitwise(BwOp::Or, r.reg, IOp::R(r.reg), IOp::R(b.reg));
   Unref(m);
   Unref(a);
   Unref(b);
   r.swz = XXXX;
   return r;
}

Operand
Tx::TargetAddress(unsigned rt)
{
   const unsigned bytes = TargetBytes(key->fs.rt[rt]);
   const Reg base = Reg::Sa(static_cast<uint8_t>(SaTexWords(SGX_SA_RT, rt)));
   const Reg stride = Reg::Sa(static_cast<uint8_t>(base.n + 1));
   Operand p, xy, row, addr;

   if (pos_pa < 0)
      Refuse("a target's address without the position iterator");
   p.reg = Reg::Pa(static_cast<uint8_t>(pos_pa));
   p.swz = XYZW;
   FlushWait();
   xy = FloatToInt(p, 2, false);
   if (rt == 0 && key->fs.rt_samples && !SampleRate()) {
      /* a texture keeping its samples at pixel rate: the pixel's block, sample 0's texel
       * (StoreTarget stores each covered sample from it) */
      const Reg x = xy.reg, y{xy.reg.bank, static_cast<uint16_t>(xy.reg.n + 1)};

      if (key->fs.rt_samples == 4)
         e.Bitwise(BwOp::Shl, x, IOp::R(x), IOp::Imm(1));
      e.Bitwise(BwOp::Shl, y, IOp::R(y), IOp::Imm(1));
   } else if (rt == 0 && key->fs.rt_samples) {
      /* a texture keeping its samples: the pixel's sx x sy block, the sample at
       * (s % sx, s / sx) in it (psp2sgx_resource.h samples_kept) */
      const Reg x = xy.reg, y{xy.reg.bank, static_cast<uint16_t>(xy.reg.n + 1)};
      Operand si = SampleIndex(), t = Fresh(1);

      if (key->fs.rt_samples == 4) {
         e.Bitwise(BwOp::Shl, x, IOp::R(x), IOp::Imm(1));
         e.Bitwise(BwOp::And, t.reg, IOp::R(si.reg), IOp::Imm(1));
         e.Bitwise(BwOp::Or, x, IOp::R(x), IOp::R(t.reg));
         e.Bitwise(BwOp::Shr, t.reg, IOp::R(si.reg), IOp::Imm(1));
      } else {
         e.Bitwise(BwOp::Or, t.reg, IOp::R(si.reg), IOp::Imm(0));
      }
      e.Bitwise(BwOp::Shl, y, IOp::R(y), IOp::Imm(1));
      e.Bitwise(BwOp::Or, y, IOp::R(y), IOp::R(t.reg));
      Unref(si);
      Unref(t);
   }
   row = Fresh(1);
   addr = Fresh(1);
   e.MadU32(row.reg, Reg{xy.reg.bank, static_cast<uint16_t>(xy.reg.n + 1)}, stride, base);
   e.MadI32(addr.reg, xy.reg, static_cast<uint8_t>(bytes), row.reg);
   Unref(row);
   Unref(xy);
   return addr;
}

void
Tx::StoreTarget(unsigned rt, const Operand &v)
{
   target_stored = true;
   const uint8_t kind = key->fs.rt[rt];
   const unsigned bytes = TargetBytes(kind);
   /* the store's data type: 2 a byte, 1 a half-word, 0 a word */
   const uint8_t dtype = bytes == 1 ? 2 : bytes == 2 ? 1 : 0;
   const Reg plane = Reg::Sa(static_cast<uint8_t>(SaTexWords(SGX_SA_RT, rt) + 2));
   Operand addr = TargetAddress(rt), vals, held;
   Reg words[2];
   bool have_held;

   vals = Fresh(4);
   if (key->fs.rt_srgb & (1u << rt)) {
      Operand enc = LinearToSrgb(v);

      StoreOperand(vals.reg, 0xf, enc);
      Unref(enc);
   } else {
      StoreOperand(vals.reg, 0xf, v);
   }
   const unsigned nw = TargetWords(kind, vals, words, &held, &have_held);

   if (rt == 0 && key->fs.rt_samples && !SampleRate()) {
      /* a texture keeping its samples at pixel rate: each covered sample's texel, the
       * covered ones INSTANCEVALIDMASK's bits (the SGX hardware notes) less those
       * glSampleMask clears; sample s at (s % 2, s / 2) in the pixel's block at 4x, (0, s)
       * at 2x */
      const unsigned n = key->fs.rt_samples;
      const Reg stride = Reg::Sa(static_cast<uint8_t>(SaTexWords(SGX_SA_RT, rt) + 1));
      Operand m = Fresh(1), t = Fresh(1), a = Fresh(1);

      if (kind == SGX_RT_W128)
         Refuse("a texture keeping its samples in two planes");
      e.Bitwise(BwOp::And, m.reg, IOp::R(Reg::C(0x54)),
                IOp::Imm(((1u << n) - 1) & ~key->fs.sample_drop));
      for (unsigned s = 0; s < n; s++) {
         Reg at = addr.reg;

         if (s) {
            const bool right = n == 4 && (s & 1), down = n == 4 ? s >= 2 : true;

            if (right && down) {
               e.Ima32(a.reg, addr.reg, IOp::Imm(1), IOp::R(stride), 0, false, true);
               e.Ima32(a.reg, a.reg, IOp::Imm(1), IOp::Imm(bytes), 0, false, true);
            } else if (right) {
               e.Ima32(a.reg, addr.reg, IOp::Imm(1), IOp::Imm(bytes), 0, false, true);
            } else {
               e.Ima32(a.reg, addr.reg, IOp::Imm(1), IOp::R(stride), 0, false, true);
            }
            at = a.reg;
         }
         e.Bitwise(BwOp::And, t.reg, IOp::R(m.reg), IOp::Imm(1u << s));
         e.Test(Cond::Ne, 0, {t.reg}, 0, {t.reg}, false, Pred::None, TestAlu::Or);
         for (unsigned i = 0; i < nw; i++)
            e.Sta32(at, static_cast<uint8_t>(i), words[i], 0, dtype, Pred::P0);
      }
      Unref(m);
      Unref(t);
      Unref(a);
   } else {
      for (unsigned i = 0; i < nw; i++)
         e.Sta32(addr.reg, static_cast<uint8_t>(i), words[i], 0, dtype);
   }
   if (kind == SGX_RT_W128) {
      Operand addr2 = Fresh(1);

      e.Ima32(addr2.reg, addr.reg, IOp::Imm(1), IOp::R(plane), 0, false, true);
      e.Sta32(addr2.reg, 0, Reg{vals.reg.bank, static_cast<uint16_t>(vals.reg.n + 2)}, 0);
      e.Sta32(addr2.reg, 1, Reg{vals.reg.bank, static_cast<uint16_t>(vals.reg.n + 3)}, 0);
      Unref(addr2);
   }
   if (have_held)
      Unref(held);
   Unref(vals);
   Unref(addr);
}

/* a store kind of unsigned normalized channels: a blend's source is clamped to [0, 1] */
static bool
UnormKind(uint8_t kind)
{
   return kind == SGX_RT_U8888 || kind == SGX_RT_U8 || kind == SGX_RT_U88 ||
          kind == SGX_RT_U565 || kind == SGX_RT_U5551 || kind == SGX_RT_U4444;
}

/*
 * The f32 colour of a pixel of kind `kind` from its words in w (lane 0 and up, the low bits
 * of lane 0 for a pixel under a word): TargetWords' inverse, missing channels 0 and alpha 1.
 * The 5-, 6-, 4- and 1-bit fields are widened to bytes by repeating their bits, so a U8
 * unpack gives what a texture read of them does. Takes w's reference; one reference.
 */
Operand
Tx::UnpackTarget(uint8_t kind, Operand w, unsigned rt)
{
   const float ones[4] = {1, 1, 1, 1}, zeros[4] = {0, 0, 0, 0};
   auto lane = [&](const Operand &q, unsigned c) {
      return Reg{q.reg.bank, static_cast<uint16_t>(q.reg.n + c)};
   };
   auto set = [&](Reg dst, uint32_t v) {
      e.Bitwise(BwOp::Or, dst, IOp::R(IntLit(v)), IOp::Imm(0));
   };

   /* an integer target's channels: each field of its words, sign-extended for a signed
    * format; the missing channels 0, alpha 1 */
   if (key->fs.rt_int & (1u << rt)) {
      const bool sgn = (key->fs.rt_sint >> rt) & 1;
      struct { uint8_t word, bits, shl; } f[4] = {};
      unsigned n;

      switch (kind) {
      case SGX_RT_I8X4: case SGX_RT_I8X2: case SGX_RT_I8:
         n = kind == SGX_RT_I8X4 ? 4 : kind == SGX_RT_I8X2 ? 2 : 1;
         for (unsigned ch = 0; ch < n; ch++)
            f[ch] = {0, 8, static_cast<uint8_t>(8 * ch)};
         break;
      case SGX_RT_I16X4: case SGX_RT_I16X2: case SGX_RT_I16:
         n = kind == SGX_RT_I16X4 ? 4 : kind == SGX_RT_I16X2 ? 2 : 1;
         for (unsigned ch = 0; ch < n; ch++)
            f[ch] = {static_cast<uint8_t>(ch / 2), 16, static_cast<uint8_t>(16 * (ch & 1))};
         break;
      case SGX_RT_U10X3_2:
         n = 4;
         for (unsigned ch = 0; ch < 3; ch++)
            f[ch] = {0, 10, static_cast<uint8_t>(10 * ch)};
         f[3] = {0, 2, 30};
         break;
      case SGX_RT_W32: case SGX_RT_W64: case SGX_RT_W128:
         n = kind == SGX_RT_W32 ? 1 : kind == SGX_RT_W64 ? 2 : 4;
         for (unsigned ch = 0; ch < n; ch++)
            f[ch] = {static_cast<uint8_t>(ch), 32, 0};
         break;
      default:
         Refuse("a framebuffer read of this integer target");
      }
      Operand c = Fresh(4);

      for (unsigned ch = 0; ch < 4; ch++) {
         const Reg d = lane(c, ch), src = lane(w, f[ch].word);

         if (ch >= n) {
            set(d, ch == 3 ? 1u : 0u);
         } else if (f[ch].bits == 32) {
            e.Bitwise(BwOp::Or, d, IOp::R(src), IOp::Imm(0));
         } else if (sgn) {
            e.Bitwise(BwOp::Shl, d, IOp::R(src),
                      IOp::Imm(static_cast<uint8_t>(32 - f[ch].bits - f[ch].shl)));
            e.Bitwise(BwOp::Asr, d, IOp::R(d), IOp::Imm(static_cast<uint8_t>(32 - f[ch].bits)));
         } else {
            e.Bitwise(BwOp::Shr, d, IOp::R(src), IOp::Imm(f[ch].shl));
            e.Bitwise(BwOp::And, d, IOp::R(d), IOp::R(IntLit((1u << f[ch].bits) - 1)));
         }
      }
      Unref(w);
      return c;
   }
   /* the f32 lanes of the U8888 word in lane 0, alpha 1 unless the word has one */
   auto bytes = [&](const Operand &q, bool alpha) {
      Operand c = Fresh(4);

      e.UnpackU8({Pair(c.reg, 0), 0x3}, lane(q, 0));
      e.UnpackU8({Pair(c.reg, 1), 0x3}, lane(q, 0), 0xEE);
      if (!alpha)
         StoreOperand(c.reg, 0x8, ConstVec(ones, 4));
      return c;
   };
   Operand c;

   switch (kind) {
   case SGX_RT_U8888:
      c = bytes(w, true);
      break;
   case SGX_RT_U8:
   case SGX_RT_U88:
      e.Bitwise(BwOp::And, lane(w, 0), IOp::R(lane(w, 0)),
                IOp::R(IntLit(kind == SGX_RT_U8 ? 0xffu : 0xffffu)));
      c = bytes(w, false);
      break;
   case SGX_RT_U565:
   case SGX_RT_U5551:
   case SGX_RT_U4444: {
      /* TargetWords' fields: bits and place of r, g, b, a */
      static const struct { uint8_t bits, shl; } f[3][4] = {
         {{5, 11}, {6, 5}, {5, 0}, {0, 0}},
         {{5, 10}, {5, 5}, {5, 0}, {1, 15}},
         {{4, 8}, {4, 4}, {4, 0}, {4, 12}},
      };
      const unsigned k = kind - SGX_RT_U565;
      Operand t = Fresh(4);
      const Reg u = lane(t, 0), v = lane(t, 1), x = lane(t, 2);

      set(u, f[k][3].bits ? 0 : 0xff000000u);
      for (unsigned ch = 0; ch < 4; ch++) {
         const unsigned n = f[k][ch].bits;

         if (!n)
            continue;
         e.Bitwise(BwOp::Shr, v, IOp::R(lane(w, 0)), IOp::Imm(f[k][ch].shl));
         e.Bitwise(BwOp::And, v, IOp::R(v), IOp::R(IntLit((1u << n) - 1)));
         if (n == 1) {
            /* 0 or 255 */
            e.Bitwise(BwOp::Shl, v, IOp::R(v), IOp::Imm(31));
            e.Bitwise(BwOp::Asr, v, IOp::R(v), IOp::Imm(31));
            e.Bitwise(BwOp::And, v, IOp::R(v), IOp::R(IntLit(0xff)));
         } else {
            /* v << (8 - n) | v >> (2n - 8) */
            e.Bitwise(BwOp::Shr, x, IOp::R(v), IOp::Imm(static_cast<uint8_t>(2 * n - 8)));
            e.Bitwise(BwOp::Shl, v, IOp::R(v), IOp::Imm(static_cast<uint8_t>(8 - n)));
            e.Bitwise(BwOp::Or, v, IOp::R(v), IOp::R(x));
         }
         if (ch)
            e.Bitwise(BwOp::Shl, v, IOp::R(v), IOp::Imm(static_cast<uint8_t>(8 * ch)));
         e.Bitwise(BwOp::Or, u, IOp::R(u), IOp::R(v));
      }
      c = bytes(t, true);
      Unref(t);
      break;
   }
   case SGX_RT_F16:
   case SGX_RT_F16X2:
   case SGX_RT_F16X4:
   case SGX_RT_F11F11F10: {
      /* halves r g in lane 0, b a in lane 1 (a half's 1.0 is 0x3c00) */
      Operand t = Fresh(4);
      const Reg h0 = lane(t, 0), h1 = lane(t, 1), x = lane(t, 2);

      if (kind == SGX_RT_F11F11F10) {
         /* an F11's and F10's exponent and mantissa are a half's top bits */
         e.Bitwise(BwOp::And, h0, IOp::R(lane(w, 0)), IOp::R(IntLit(0x7ff)));
         e.Bitwise(BwOp::Shl, h0, IOp::R(h0), IOp::Imm(4));
         e.Bitwise(BwOp::Shr, x, IOp::R(lane(w, 0)), IOp::Imm(11));
         e.Bitwise(BwOp::And, x, IOp::R(x), IOp::R(IntLit(0x7ff)));
         e.Bitwise(BwOp::Shl, x, IOp::R(x), IOp::Imm(20));
         e.Bitwise(BwOp::Or, h0, IOp::R(h0), IOp::R(x));
         e.Bitwise(BwOp::Shr, h1, IOp::R(lane(w, 0)), IOp::Imm(22));
         e.Bitwise(BwOp::Shl, h1, IOp::R(h1), IOp::Imm(5));
         e.Bitwise(BwOp::Or, h1, IOp::R(h1), IOp::R(IntLit(0x3c000000u)));
      } else {
         e.Bitwise(BwOp::And, h0, IOp::R(lane(w, 0)),
                   IOp::R(IntLit(kind == SGX_RT_F16 ? 0xffffu : 0xffffffffu)));
         if (kind == SGX_RT_F16X4)
            e.Bitwise(BwOp::Or, h1, IOp::R(lane(w, 1)), IOp::Imm(0));
         else
            set(h1, 0x3c000000u);
      }
      /* the unpack writes an internal register */
      e.UnpackF16x4({I0, 0xf}, Pair(t.reg, 0));
      c = Fresh(4);
      Store(c.reg, 0xf, I0);
      Unref(t);
      break;
   }
   case SGX_RT_N10X3_2: {
      /* the unorm fields as integers, then x 1/1023 (alpha x 1/3) */
      Operand t = Fresh(4), f;
      const float inv[4] = {1.0f / 1023, 1.0f / 1023, 1.0f / 1023, 1.0f / 3};

      for (unsigned ch = 0; ch < 4; ch++) {
         if (ch)
            e.Bitwise(BwOp::Shr, lane(t, ch), IOp::R(lane(w, 0)),
                      IOp::Imm(static_cast<uint8_t>(10 * ch)));
         e.Bitwise(BwOp::And, lane(t, ch), IOp::R(ch ? lane(t, ch) : lane(w, 0)),
                   IOp::R(IntLit(ch == 3 ? 0x3u : 0x3ffu)));
      }
      f = IntToFloat(t, 4, false);
      Unref(t);
      c = Binary(VecOp::Mul, f, ConstVec(inv, 4), 4);
      Unref(f);
      break;
   }
   case SGX_RT_W32:
   case SGX_RT_W64:
   case SGX_RT_W128:
      /* the float words as they are */
      c = w;
      Ref(c);
      if (kind != SGX_RT_W128)
         StoreOperand(c.reg, kind == SGX_RT_W32 ? 0x6 : 0x4, ConstVec(zeros, 4));
      if (kind != SGX_RT_W128)
         StoreOperand(c.reg, 0x8, ConstVec(ones, 4));
      break;
   default:
      Refuse("a framebuffer read or blend of an integer target");
   }
   Unref(w);
   return c;
}

/*
 * Target rt's colour as the program started (unorm and float targets, f32): o0's for target
 * 0 through the PBE (a translucent pass holds the pixel's colour there until FragmentEnd
 * writes it), else the pixel's words loaded from the target at StoreTarget's place, waited
 * for. sRGB targets decoded. One reference; the program's draws are translucent.
 */
Operand
Tx::TargetColour(unsigned rt)
{
   uint8_t kind = key->fs.rt[rt];
   Operand w = Fresh(4), c;
   bool srgb = rt > 0 && (key->fs.rt_srgb & (1u << rt));

   sh->reads_target = true;
   if (kind == SGX_RT_PBE) {
      if (key->fs.samples)
         Refuse("a framebuffer read of a multisampled target");
      srgb = key->fs.color_fmt == SGX_COLOR_U8888_SRGB;
      kind = key->fs.color_fmt == SGX_COLOR_WORD ? key->fs.color_word
                                                   : static_cast<uint8_t>(SGX_RT_U8888);
      e.Bitwise(BwOp::Or, w.reg, IOp::R(Reg::O(0)), IOp::Imm(0));
   } else {
      const unsigned bytes = TargetBytes(kind);
      Operand addr = TargetAddress(rt);

      FlushWait();
      /* a load fetches four words from one past its base (the base is the address less one
       * word), past the core's data cache, which does not see the stores before it; up to
       * three words past the pixel, which a target's slack covers (psp2sgx_resource.c) */
      if (bytes < 4) {
         /* the word holding the pixel, shifted down to it */
         Operand at = Fresh(1), by = Fresh(1);

         e.Bitwise(BwOp::And, at.reg, IOp::R(addr.reg), IOp::R(IntLit(~3u)));
         e.Ima32(at.reg, at.reg, IOp::Imm(1), IOp::Imm(4), 0, true, false);
         e.Bitwise(BwOp::And, by.reg, IOp::R(addr.reg), IOp::Imm(3));
         e.Bitwise(BwOp::Shl, by.reg, IOp::R(by.reg), IOp::Imm(3));
         e.Lda32(w.reg, at.reg, nullptr, 0, 4, 0, true);
         wait_pending = true;
         FlushWait();
         e.Bitwise(BwOp::Shr, w.reg, IOp::R(w.reg), IOp::R(by.reg));
         Unref(at);
         Unref(by);
      } else {
         Operand at = Fresh(1);

         e.Ima32(at.reg, addr.reg, IOp::Imm(1), IOp::Imm(4), 0, true, false);
         e.Lda32(w.reg, at.reg, nullptr, 0, 4, 0, true);
         if (kind == SGX_RT_W128) {
            /* z and w from the second plane's first two words */
            const Reg plane = Reg::Sa(static_cast<uint8_t>(SaTexWords(SGX_SA_RT, rt) + 2));
            Operand addr2 = Fresh(1), w2 = Fresh(4);

            e.Ima32(addr2.reg, at.reg, IOp::Imm(1), IOp::R(plane), 0, false, true);
            e.Lda32(w2.reg, addr2.reg, nullptr, 0, 4, 0, true);
            wait_pending = true;
            FlushWait();
            for (unsigned c = 0; c < 2; c++)
               e.Bitwise(BwOp::Or, Reg{w.reg.bank, static_cast<uint16_t>(w.reg.n + 2 + c)},
                         IOp::R(Reg{w2.reg.bank, static_cast<uint16_t>(w2.reg.n + c)}),
                         IOp::Imm(0));
            Unref(addr2);
            Unref(w2);
         }
         Unref(at);
         wait_pending = true;
         FlushWait();
      }
      Unref(addr);
   }
   c = UnpackTarget(kind, w, rt);
   if (srgb) {
      Operand lin = SrgbToLinear(c);

      Unref(c);
      c = lin;
   }
   return c;
}

/* v into target rt, which the program stores: blended with the target's colour by its
 * blend, the channels outside mask kept */
void
Tx::StoreDirect(unsigned rt, const Operand &v, bool blend, uint8_t mask, bool keep)
{
   const float ones[4] = {1, 1, 1, 1}, zeros[4] = {0, 0, 0, 0};

   if (!blend && mask == 0xf && !keep) {
      StoreTarget(rt, v);
      return;
   }
   Operand dst = TargetColour(rt), res;

   if (blend) {
      if (UnormKind(key->fs.rt[rt])) {
         Operand lo = Binary(VecOp::Max, v, ConstVec(zeros, 4), 4);
         Operand src = Binary(VecOp::Min, lo, ConstVec(ones, 4), 4);

         Unref(lo);
         res = Blend(src, dst, RtBlend(rt));
         Unref(src);
      } else {
         res = Blend(v, dst, RtBlend(rt));
      }
   } else {
      res = v;
      Ref(res);
   }
   if (mask != 0xf) {
      Operand masked = Fresh(4);

      StoreOperand(masked.reg, mask, res);
      StoreOperand(masked.reg, static_cast<uint8_t>(~mask & 0xf), dst);
      Unref(res);
      res = masked;
   }
   if (keep) {
      /* a discarded sample of a per-sample run stores what it holds: p1 says the
       * fragment stays (FragmentEnd) */
      Operand sel = Fresh(4);

      for (unsigned c = 0; c < 4; c++) {
         const Reg l = Reg::V(static_cast<uint16_t>(sel.quad * 4 + c));

         e.Bitwise(BwOp::Or, l, IOp::R(IntReg(dst, c)), IOp::Imm(0));
         e.Bitwise(BwOp::Or, l, IOp::R(IntReg(res, c)), IOp::Imm(0), Pred::P1);
      }
      Unref(res);
      res = sel;
   }
   Unref(dst);
   StoreTarget(rt, res);
   Unref(res);
}

/*
 * Target 0's word for the PBE (SGX_COLOR_WORD) into o0, by an ending SOP2
 * copy (bytes exact: x * 255 / 255): a colour mask keeps the bits of the
 * channels it leaves from o0, which holds the background's or the earlier
 * fragments' word.  Blending is not offered on these formats.
 */
void
Tx::WordColour()
{
   const sgx_key *k = key;
   const uint8_t kind = k->fs.color_word;
   const unsigned mask = k->fs.colormask & 0xf;
   uint32_t bits = 0, all = 0;
   SopCtl copy;

   copy.cmod1 = copy.amod1 = true;
   if (color_f16)
      Refuse("the F16 texel into a target of a packed word");
   if (k->fs.blend_enable) {
      /* with o0's colour as it was (TargetColour) */
      Operand dst = TargetColour(0);
      Operand res = Blend(color, dst, RtBlend(0));

      Unref(dst);
      Unref(color);
      color = res;
   }
   for (unsigned c = 0; c < 4; c++) {
      all |= TargetChannelBits(kind, c);
      if (mask & (1u << c))
         bits |= TargetChannelBits(kind, c);
   }
   if (!bits) {
      /* nothing written: o0 as it is */
      Unref(color);
      e.Sop2(Reg::O(0), Reg::O(0), Reg::O(0), copy, true);
      return;
   }

   Operand vals = Fresh(4), held;
   Reg words[2];
   bool have_held;

   StoreOperand(vals.reg, 0xf, color);
   Unref(color);
   TargetWords(kind, vals, words, &held, &have_held);
   Reg w = words[0];
   Operand merged;

   if (bits != all) {
      Operand keep = Fresh(1);

      merged = Fresh(1);
      e.Bitwise(BwOp::And, merged.reg, IOp::R(w), IOp::R(IntLit(bits)));
      e.Bitwise(BwOp::And, keep.reg, IOp::R(Reg::O(0)), IOp::R(IntLit(~bits)));
      e.Bitwise(BwOp::Or, merged.reg, IOp::R(merged.reg), IOp::R(keep.reg));
      Unref(keep);
      w = merged.reg;
   }
   e.Sop2(Reg::O(0), w, w, copy, true);
   Unref(merged);
   if (have_held)
      Unref(held);
   Unref(vals);
}

/* exp2 or log2 of each of comps components; one reference */
Operand
Tx::CompLanes(CompOp cop, const Operand &src, unsigned comps)
{
   Operand a = src;
   const Mod mod = a.mod;

   a.mod = Mod::None;
   a = InRegisters(a, comps);
   Operand r = Fresh(comps);

   for (unsigned l = 0; l < comps; l++)
      e.Comp(cop, {Pair(r.reg, l / 2), static_cast<uint8_t>(1u << (l & 1))},
             {PairOf(a.reg, a.swz[l]), XYZW, mod},
             static_cast<uint8_t>(static_cast<unsigned>(a.swz[l]) & 1));
   Unref(a);
   return r;
}

/* The sRGB curves (ES 3.0 4.1.8, 3.8.15) on r, g and b, alpha as it is;
 * one reference */
Operand
Tx::SrgbToLinear(const Operand &c)
{
   const float lo_k[4] = {1 / 12.92f, 1 / 12.92f, 1 / 12.92f, 0};
   const float off[4] = {0.055f, 0.055f, 0.055f, 0};
   const float scale[4] = {1 / 1.055f, 1 / 1.055f, 1 / 1.055f, 0};
   const float expo[4] = {2.4f, 2.4f, 2.4f, 0};
   const float edge[4] = {0.04045f, 0.04045f, 0.04045f, 0};
   Operand lo = Binary(VecOp::Mul, c, ConstVec(lo_k, 3), 3);
   Operand t = Binary(VecOp::Add, c, ConstVec(off, 3), 3);
   Operand u = Binary(VecOp::Mul, t, ConstVec(scale, 3), 3);
   Unref(t);
   Operand l = CompLanes(CompOp::Log, u, 3);
   Unref(u);
   Operand m = Binary(VecOp::Mul, l, ConstVec(expo, 3), 3);
   Unref(l);
   Operand hi = CompLanes(CompOp::Exp, m, 3);
   Unref(m);
   Cmp ge;

   ge.cond = Cond::Ge;
   ge.a = c;
   ge.b = ConstVec(edge, 3);
   Operand sel = Select(ge, hi, lo, 3);
   Unref(hi);
   Unref(lo);
   Operand out = Fresh(4);

   StoreOperand(out.reg, 0x7, sel);
   StoreOperand(out.reg, 0x8, c);
   Unref(sel);
   return out;
}

Operand
Tx::LinearToSrgb(const Operand &c)
{
   const float lo_k[4] = {12.92f, 12.92f, 12.92f, 0};
   const float expo[4] = {1 / 2.4f, 1 / 2.4f, 1 / 2.4f, 0};
   const float scale[4] = {1.055f, 1.055f, 1.055f, 0};
   const float off[4] = {-0.055f, -0.055f, -0.055f, 0};
   const float edge[4] = {0.0031308f, 0.0031308f, 0.0031308f, 0};
   Operand lo = Binary(VecOp::Mul, c, ConstVec(lo_k, 3), 3);
   Operand l = CompLanes(CompOp::Log, c, 3);
   Operand m = Binary(VecOp::Mul, l, ConstVec(expo, 3), 3);
   Unref(l);
   Operand p = CompLanes(CompOp::Exp, m, 3);
   Unref(m);
   Operand q = Binary(VecOp::Mul, p, ConstVec(scale, 3), 3);
   Unref(p);
   Operand hi = Binary(VecOp::Add, q, ConstVec(off, 3), 3);
   Unref(q);
   Cmp ge;

   ge.cond = Cond::Ge;
   ge.a = c;
   ge.b = ConstVec(edge, 3);
   Operand sel = Select(ge, hi, lo, 3);
   Unref(hi);
   Unref(lo);
   Operand out = Fresh(4);

   StoreOperand(out.reg, 0x7, sel);
   StoreOperand(out.reg, 0x8, c);
   Unref(sel);
   return out;
}

void
Tx::FragmentEnd()
{
   const sgx_key *k = key;
   const float zeros[4] = {0, 0, 0, 0}, ones[4] = {1, 1, 1, 1};
   usse_blend hwb = {};
   uint64_t tail = 0;
   bool has_tail = false;
   Reg out = Reg::O(0);

   FlushWait();
   if (!has_color)
      color = ConstVec(zeros, 4);

   /* a discard in a per-sample run: no kill (a kill in the per-sample phase is a second
    * phase's, docs/sgx/usse-instructions.md), the sample keeps its colour, o0's in a
    * translucent pass, where p1 says the fragment is gone */
   const bool keep = has_kill && SampleRate();
   Operand kept;

   if (has_depth && SampleRate())
      Refuse("a depth write in a program run per sample");

   /* the program's own targets keep a discarded sample's texel by storing it back */
   const bool keep_direct = keep && k->fs.rt[0] != SGX_RT_PBE;

   if (keep) {
      if (keep_direct ? color_f16 :
          DirectTargets() || k->fs.color_fmt == SGX_COLOR_WORD || color_f16)
         Refuse("a discard in a program run per sample, into this target");
      if (!keep_direct) {
         kept = Fresh(1);
         e.Bitwise(BwOp::Or, kept.reg, IOp::R(Reg::O(0)), IOp::Imm(0));
         sh->reads_target = true;
      }
      if (!flow) {
         Operand kv = InRegisters(kill, 1);

         e.Test(Cond::Eq, 1, {PairOf(kv.reg, kv.swz[0])},
                static_cast<uint8_t>(static_cast<unsigned>(kv.swz[0]) & 1), ConstZero, true);
         Unref(kv);
         Unref(kill);
      }
   } else if (has_kill || has_depth) {
      const uint32_t ctl[2] = {0xe000, 0};

      /* p1: the fragment stays (with control flow, p1 already) */
      if (has_kill && !flow) {
         Operand kv = InRegisters(kill, 1);

         e.Test(Cond::Eq, 1, {PairOf(kv.reg, kv.swz[0])},
                static_cast<uint8_t>(static_cast<unsigned>(kv.swz[0]) & 1), ConstZero, true);
         Unref(kv);
         Unref(kill);
      }
      kill_sa = SaLiteral(ctl, 2);
      if (has_depth) {
         /* the depth in a kill's place, a discard its predicate (Sony's compiler:
          * `p1 depthf r0`); the ISP takes it as depth feedback (psp2sgx_render.c) */
         Operand dv = Fresh(1);

         StoreOperand(dv.reg, 0x1, depth);
         Unref(depth);
         e.DepthF(dv.reg, static_cast<uint8_t>(kill_sa), has_kill);
         Unref(dv);
      } else {
         e.KillUnlessP1();
      }
      e.NopAfterKill();
      e.PhaseStart();
      /* with a per-sample blend this phase leads into it (the DDK's three
       * phases: the kill, the colour, the blend) */
      if (SampleBlend())
         e.Phas(false, 1);
      else
         e.Phas(true);
      e.Nop();
      sh->uses_kill = has_kill;
      sh->writes_depth = has_depth;
   }

   /* the targets the program stores itself; then target 0's colour, if
    * it was one of them, goes to an emit that stores nothing */
   if (DirectTargets()) {
      const float zero4[4] = {0, 0, 0, 0};

      if (color_f16)
         Refuse("the F16 texel into a target the program stores");
      for (unsigned rt = 1; rt < SGX_MAX_RTS; rt++) {
         if (k->fs.rt[rt] == SGX_RT_PBE || !k->fs.rt_colormask[rt])
            continue;
         StoreDirect(rt, has_extra[rt] ? extra[rt] : ConstVec(zero4, 4),
                     (k->fs.rt_blend_enable >> rt) & 1, k->fs.rt_colormask[rt], keep_direct);
      }
      if (k->fs.rt[0] != SGX_RT_PBE) {
         if (k->fs.colormask & 0xf)
            StoreDirect(0, color, k->fs.blend_enable, k->fs.colormask & 0xf, keep_direct);
         Unref(color);
         color = ConstVec(zero4, 4);
      }
      /* the stores land before the program ends; a fence with none before it is left out
       * (a target-0 clear's quad beside a second target, which stores nothing, stopped the
       * GPU with one: DevKit ga31) */
      if (target_stored) {
         e.Idf(0);
         e.Wdf(0);
      }
   }
   for (unsigned rt = 1; rt < SGX_MAX_RTS; rt++)
      if (has_extra[rt])
         Unref(extra[rt]);

   /* a float, 10-bit or 11-bit target 0: its word, which the PBE stores as
    * it is, written by the program's last instruction */
   const bool word = k->fs.color_fmt == SGX_COLOR_WORD && k->fs.rt[0] == SGX_RT_PBE;

   if (word)
      WordColour();

   /* an sRGB target: its colour decoded for the blend, the result encoded
    * (the SOP2 blends the bytes as they are) */
   const bool srgb = k->fs.color_fmt == SGX_COLOR_U8888_SRGB;

   if (word) {
   } else if (!srgb && !keep && HwBlend(k, &hwb)) {
      /* U8888 into pa0, then the DDK's blend of pa0 with the target's colour
       * in o0, into o0, ending the program */
      if (!usse_sop2_blend(&tail, &hwb, usse_pa(0), usse_o(0), usse_o(0), true))
         Refuse("blend the SOP2 cannot express");
      has_tail = true;
      out = Reg::Pa(0);
   } else if (k->fs.blend_enable || (k->fs.colormask & 0xf) != 0xf) {
      if (color_f16)
         Refuse("the F16 texel into an F32 blend");
      if (SampleBlend()) {
         /* the colour into the primary attributes past the issued ones,
          * the end of the pixel-rate phase; the blend below runs per
          * sample, on that colour and the sample's o0 */
         const uint8_t p = static_cast<uint8_t>((sh->num_pa_issued + 1) & ~1u);

         StoreOperand(Reg::Pa(p), 0xf, color);
         Unref(color);
         e.NopAfterKill();
         e.PhaseStart();
         e.Phas(true);
         /* the blend's values in quads of their own: a quad keeps one home,
          * and one the colour's phase placed high would hold the blend's
          * temporaries there, which every sample takes */
         free_quads.clear();
         color = Operand();
         color.reg = Reg::Pa(p);
         color.swz = XYZW;
         colour_pa = p + 4u;
      }
      Operand dst = Fresh(4);
      Operand res;

      /* the target's colour: an f32 unpack into the unified store writes two
       * lanes, so two pairs */
      e.UnpackU8({Pair(dst.reg, 0), 0x3}, Reg::O(0));
      e.UnpackU8({Pair(dst.reg, 1), 0x3}, Reg::O(0), 0xEE);
      if (k->fs.blend_enable) {
         Operand lo = Binary(VecOp::Max, color, ConstVec(zeros, 4), 4);
         Operand src = Binary(VecOp::Min, lo, ConstVec(ones, 4), 4);
         Operand d = srgb ? SrgbToLinear(dst) : dst;

         if (!srgb)
            Ref(d);
         Unref(lo);
         res = Blend(src, d, RtBlend(0));
         Unref(d);
         Unref(src);
      } else {
         res = color;
         Ref(res);
      }
      if (srgb) {
         Operand enc = LinearToSrgb(res);

         Unref(res);
         res = enc;
      }
      if ((k->fs.colormask & 0xf) != 0xf) {
         Operand masked = Fresh(4);

         StoreOperand(masked.reg, static_cast<uint8_t>(k->fs.colormask & 0xf), res);
         StoreOperand(masked.reg, static_cast<uint8_t>(~k->fs.colormask & 0xf), dst);
         Unref(res);
         res = masked;
      }
      Unref(dst);
      Unref(color);
      color = res;
   } else if (srgb) {
      if (color_f16)
         Refuse("the F16 texel into an sRGB target");
      Operand enc = LinearToSrgb(color);

      Unref(color);
      color = enc;
   }

   /* f32 x4 -> U8888, saturating; the lanes picked by the pack's selects */
   bool plain = color.mod == Mod::None &&
                (color.reg.bank == Bank::Virtual || color.reg.bank == Bank::PrimAttr ||
                 color.reg.bank == Bank::SecAttr);
   uint8_t sel = 0;

   for (unsigned c = 0; c < 4; c++) {
      plain &= !IsConst(color.swz[c]);
      sel |= static_cast<uint8_t>((static_cast<unsigned>(color.swz[c]) & 3) << (2 * c));
   }
   if (word) {
   } else if (color_f16) {
      e.PackU8F16(out, color.reg);
   } else if (plain) {
      e.PackU8(out, Pair(color.reg, 0), Pair(color.reg, 1), sel);
   } else {
      Materialize(I2, color);
      e.PackU8(out, I2, I2);
   }
   Unref(color);
   if (keep) {
      e.Bitwise(BwOp::Or, out, IOp::R(kept.reg), IOp::Imm(0), Pred::NotP1);
      Unref(kept);
   }
   if (has_tail && SampleBlend()) {
      /* the SOP2 blend per sample: the colour in pa0 ends the pixel-rate
       * phase, the SOP2 reads it and the sample's o0 in the next */
      e.NopAfterKill();
      e.PhaseStart();
      e.Phas(true);
   }

   /* The quads go to the inputs' pairs past their last reference (a task's
    * size counts its primary attributes and its temporaries together), then
    * to the temporaries, then to primary attributes past the iterators. */
   const unsigned pa = sh->num_pa_issued;

   /* A run per sample skips its invalid instances everywhere: one writing registers for its
    * neighbours' derivatives wrote into another's, whose store then went to that address
    * (dEQP sample_qualifier: data-cache faults at 0 and 0x3ec00000, one run in three) */
   e.skip_invalid_auto = !SampleRate();
   e.skip_invalid = true;
   e.split_pairs = true;
   /* A pixel's registers, primary attributes and temporaries, count in fours in five bits of
    * the DMS word (psp2sgx_pixel_dms): 124 at most. 64 and 64 wrapped to none, and every
    * instance of the pixel task shared its registers: the GPU stopped (DevKit ga36 gltest
    * spill:30,4). The primary attributes past the inputs end at 60. */
   const unsigned pa_in = (pa + 3u) & ~3u;
   const uint8_t temp_end = static_cast<uint8_t>(MIN2(64u, 124u - MIN2(pa_in, 124u)));
   if (SampleBlend() || SampleRate()) {
      /* the primary attributes only read (SampleBlend, SampleRate) */
      e.AddClass({Bank::Temp, 0, temp_end});
      e.last_phase_alone = true;
   } else {
      e.AddClass({Bank::PrimAttr, 0, static_cast<uint8_t>(pa), SIZE_MAX, true});
      e.AddClass({Bank::Temp, 0, temp_end});
      if ((pa ? pa : 2) < 60)
         e.AddClass({Bank::PrimAttr, static_cast<uint8_t>(pa ? pa : 2), 60});
   }

   SpillScratch();
   e.dual_issue = true;
   Encoder enc;
   const Ir::LowerResult lowered = e.Lower(enc, 2);

   sh->peak_live = lowered.peak_live;
   sh->peak_at = lowered.peak_at;
   sh->scratch_bytes = MAX2(sh->scratch_bytes, lowered.scratch_bytes);

   if (sh->uses_kill)
      enc.PatchKills(static_cast<uint32_t>(kill_sa));
   sh->num_pa = pa ? pa : 2;    /* the colour may be packed through pa0 */
   /* the word path ended on its SOP2 */
   Finish(lowered, enc, !has_tail && !word, tail, has_tail);
   if (SampleBlend() || SampleRate()) {
      /* the per-sample phase's own temporaries, in fours, in the PHAS that
       * starts it (the DDK's blend temporaries; psp2sgx_screen.c
       * place_phases keeps them); the pixel's task holds them for every
       * sample, or the program's, the more */
      const unsigned blend = (lowered.phase_temps + 3) & ~3u;
      const unsigned rate = SampleRate() ? 2 : 1;
      const unsigned samples = SampleRate() ? k->fs.sample_rate : k->fs.samples;
      unsigned n = 0;

      for (unsigned i = 0; i < sh->num_instrs; i++) {
         uint64_t &w = sh->code[i];

         if (((w >> 52) & 0xff7) == 0xfa4 && ((w >> 50) & 1) && ((w >> 43) & 3) == rate) {
            w = (w & ~(0xffull << 32)) | static_cast<uint64_t>(blend / 4) << 32;
            n++;
         }
      }
      if (n != 1)
         Refuse("the per-sample blend's phase marker");
      sh->num_pa = std::max(sh->num_pa, colour_pa);
      sh->pixel_temps = std::max(sh->num_temps, blend * samples);
      /* the DMS word's size counts a pixel's registers in fours, in five
       * bits (psp2sgx_pixel_dms) */
      if (((sh->num_pa + ((sh->pixel_temps + 1) & ~1u) + 3) & ~3u) > 124)
         Refuse("the per-sample blend's temporaries for every sample");
   }
}

/*
 * Transform feedback (ES 3.0's: glDrawArrays of points, lines or triangles,
 * so each vertex has its place in the buffers): the components of an output
 * the program's xfb_info names, stored with sta32 at the buffer's address
 * of the draw's first vertex + (IR1 x vertices + IR0) x stride + the
 * output's offset. The addresses are made at the first such store: IR0
 * and IR1 stay in their primary attributes for the whole program.
 */
void
Tx::XfbStore(unsigned slot, unsigned comp, unsigned mask, const Operand &v)
{
   const nir_xfb_info *xfb = s->xfb_info;
   Operand vals;
   bool have = false;

   if (!xfb)
      Refuse("transform feedback without the program's outputs");
   for (unsigned i = 0; i < xfb->output_count; i++) {
      const nir_xfb_output_info *o = &xfb->outputs[i];
      const unsigned stored = o->component_mask & (mask << comp);

      if (o->location != slot || !stored)
         continue;
      if (!xfb_ready) {
         const Reg ir0 = Reg::Pa(sh->sysval_pa), ir1 = Reg::Pa(static_cast<uint8_t>(sh->sysval_pa + 2));
         Operand at = Fresh(1);

         FlushWait();
         e.MadU32(at.reg, ir1, Reg::Sa(static_cast<uint8_t>(SaUbo(SGX_SA_XFB, 2))), ir0);
         /* negative where the place is one the buffers take (ES 3.2 stores the whole
          * primitives that fit and no error stops the draw) */
         xfb_room = Fresh(1);
         e.Ima32(xfb_room.reg, at.reg, IOp::Imm(1),
                 IOp::R(Reg::Sa(static_cast<uint8_t>(SaUbo(SGX_SA_XFB, 3)))), 0, true, true);
         for (unsigned b = 0; b < NIR_MAX_XFB_BUFFERS; b++) {
            if (!(xfb->buffers_written & (1u << b)))
               continue;
            xfb_addr[b] = Fresh(1);
            e.MadU32(xfb_addr[b].reg, at.reg,
                     Reg::Sa(static_cast<uint8_t>(SaUbo(SGX_SA_XFB, b << 2 | 1))),
                     Reg::Sa(static_cast<uint8_t>(SaUbo(SGX_SA_XFB, b << 2))));
         }
         Unref(at);
         xfb_ready = true;
      }
      if (!have) {
         vals = Fresh(4);
         StoreOperand(vals.reg, static_cast<uint8_t>(mask << comp), v, comp);
         /* p0, which only a branch's test holds */
         e.Test(Cond::Lt, 0, {xfb_room.reg}, 0, {IntLit(0)}, false, Pred::None, TestAlu::Or);
         have = true;
      }
      u_foreach_bit(c, stored) {
         const unsigned word = o->offset / 4 + (c - o->component_offset);

         if (word > 127)
            Refuse("a transform feedback output past word 127 of its vertex");
         e.Sta32(xfb_addr[o->buffer].reg, static_cast<uint8_t>(word),
                 Reg{vals.reg.bank, static_cast<uint16_t>(vals.reg.n + c)}, 0, 0, Pred::P0);
      }
      xfb_stored = true;
   }
   if (have)
      Unref(vals);
}

void
Tx::VertexEnd()
{
   if (!has_pos) {
      const float zeros[4] = {0, 0, 0, 0};

      StoreOperand(Reg::O(0), 0xf, ConstVec(zeros, 4));
   }
   if (key->vs.xfb_discard || key->vs.compute) {
      /* rasterizer discard, or a compute program's invocation: every
       * primitive off the viewport */
      const float off[4] = {-4.0f, -4.0f, 0.0f, 1.0f};

      StoreOperand(Reg::O(0), 0xf, ConstVec(off, 4));
   }
   if (xfb_stored || stores_unfenced) {
      /* the stores land before the program ends (those before a branch were fenced there) */
      e.Idf(0);
      e.WdfVertex(0);
   }
   for (unsigned b = 0; b < NIR_MAX_XFB_BUFFERS; b++)
      if (xfb_ready && s->xfb_info && (s->xfb_info->buffers_written & (1u << b)))
         Unref(xfb_addr[b]);
   if (xfb_ready)
      Unref(xfb_room);
   e.EndVertex();
   e.skip_invalid = true;
   /* in register pairs, as fragment programs: a scalar or a pair is not a whole quad */
   e.split_pairs = true;
   /* the temporaries (no more than 64 in a vertex program: docs/sgx usse.md), then primary
    * attributes past the inputs (the attributes, IR0 and IR1), which the task's size then
    * counts (num_pa, psp2sgx_vertex_dms) */
   e.AddClass({Bank::Temp, 0, 64});
   if (sh->sysval_pa + 4u < 64u)
      e.AddClass({Bank::PrimAttr, static_cast<uint8_t>(sh->sysval_pa + 4u), 64});

   SpillScratch();
   e.dual_issue = true;
   Encoder enc;
   const Ir::LowerResult lowered = e.Lower(enc, 2);

   sh->peak_live = lowered.peak_live;
   sh->peak_at = lowered.peak_at;
   sh->scratch_bytes = MAX2(sh->scratch_bytes, lowered.scratch_bytes);

   for (unsigned i = 0; i < SGX_MAX_ATTRIBS; i++)
      if (sh->attribs_read & (1u << i))
         sh->num_pa = 4 * (i + 1);
   Finish(lowered, enc, false, 0, false);
}

/* VPCK's end flag (EURASIA_USE1_END) */
constexpr uint64_t PackEnd = 1ull << (32 + 18);

void
Tx::Finish(const Ir::LowerResult &lowered, Encoder &enc, bool end_on_last, uint64_t tail,
           bool has_tail)
{
   enc.FinishNosched();

   const std::vector<uint64_t> &words = enc.Words();
   const unsigned count = static_cast<unsigned>(words.size()) + (has_tail ? 1 : 0);

   sh->code = static_cast<uint64_t *>(malloc(count * sizeof(uint64_t)));
   if (!sh->code)
      Refuse("out of memory");
   memcpy(sh->code, words.data(), words.size() * sizeof(uint64_t));
   if (end_on_last)
      sh->code[words.size() - 1] |= PackEnd;
   if (has_tail)
      sh->code[count - 1] = tail;
   sh->num_instrs = count;
   sh->num_temps = lowered.temp_count;
   sh->pixel_temps = sh->num_temps;
   if (lowered.pa_count > sh->num_pa)
      sh->num_pa = lowered.pa_count;
}

void
Tx::Run()
{
   nir_function_impl *impl = nir_shader_get_entrypoint(s);

   FindPdsTex();
   flow = exec_list_length(&impl->body) != 1;
   if (flow || ArrayReads()) {
      /* A branch on a value the instances share runs them together; one on
       * a value they differ in (an input, a texel) runs each on its own.
       * So does a 2D array read at a layer they differ in: a 2x2 block's
       * read took one instance's layer for all four (DevKit arr1), the
       * control words being the block's (ArrayState). */
      nir_divergence_analysis(s);
      nir_foreach_block(block, impl) {
         nir_if *nif = nir_block_get_following_if(block);
         nir_loop *loop = nir_block_get_following_loop(block);

         if ((nif && nir_src_is_divergent(&nif->condition)) ||
             (loop && nir_loop_is_divergent(loop)))
            divergent = true;
         nir_foreach_instr(instr, block) {
            /* a 3D read's slices and level vary across a block as its
             * coordinates do: always per instance */
            if (instr->type == nir_instr_type_tex &&
                (LayerDivergent(nir_instr_as_tex(instr)) ||
                 (nir_instr_as_tex(instr)->backend_flags & SGX_TEX_SLICE)))
               divergent = true;
         }
      }
   }
   if (flow && divergent)
      HoistGradients();
   if (divergent && key->stage == SGX_STAGE_FRAGMENT)
      CubeLevels();
   if (flow) {
      /* the values phis join live in registers (decl_reg), one quad each, 32 bits */
      NIR_PASS(_, s, sgx_nir_widen_bool_phis);
      NIR_PASS(_, s, nir_convert_from_ssa, true, false);
   }
   sh->per_instance = divergent;
   nir_index_ssa_defs(impl);
   vals.resize(impl->ssa_alloc + 1);
   SetupIo();
   Scan();
   PlaceUniforms();
   if (sh->num_mem_literals)
      RematLiterals();
   /* the system values after the attributes, each in a pair of its own */
   sh->sysval_pa = static_cast<uint8_t>(4 * (max_attrib + 1));

   /* the first marker waits with condition 1 when another phase follows;
    * a per-sample blend phase follows the colour's at once (SampleBlend) */
   if (SampleRate()) {
      e.Phas(false, 2);
      e.Nop();
      e.NopAfterKill();
      e.PhaseStart();
      e.Phas(true);
   } else if (!uses_kill && !writes_depth && SampleBlend()) {
      e.Phas(false, 1);
   } else {
      e.Phas(!uses_kill && !writes_depth);
   }
   e.Nop();

   if (flow && uses_kill) {
      /* Kills on some paths only: as Sony's compiler, p1 (the fragment
       * stays) is set before the first branch and each kill clears it
       * where it holds, by a test predicated on it; nothing else writes
       * p1 (branches test p0, selects p2). */
      e.MoveInternal({I0, 0x1}, ConstZero);
      e.Test(Cond::Eq, 1, {I0}, 0, ConstZero, true);
      has_kill = true;
   }
   if (std::any_of(uniform_mem, uniform_mem + 256, [](bool m) { return m; }) ||
       sh->num_mem_literals || ubo_const || tex_mem) {
      /* the loads at constant offsets (MemLoad) multiply it by their rows,
       * for the whole program: defined here, before any branch */
      const float f = 16.0f;
      uint32_t bits;

      memcpy(&bits, &f, 4);
      sixteen = Fresh(1);
      PackLow16(sixteen.reg, Reg::Sa(static_cast<uint8_t>(SaLiteral(&bits, 1))));
   }
   CfList(&impl->body);
   if (!loops.empty())
      Refuse("a loop left open");

   if (key->stage == SGX_STAGE_FRAGMENT)
      FragmentEnd();
   else
      VertexEnd();
}

void
Tx::CfList(struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block:
         CfBlock(nir_cf_node_as_block(node));
         break;
      case nir_cf_node_if:
         CfIf(nir_cf_node_as_if(node));
         break;
      case nir_cf_node_loop:
         CfLoop(nir_cf_node_as_loop(node));
         break;
      default:
         Refuse("control flow node not supported");
      }
   }
}

/* What a branch or a label leaves behind is in registers: the texture reads
 * are waited for, and the comparisons not read yet become values (the paths
 * that join later did not all compute them).  `cond`, read only by the
 * branch, stays a comparison. The stores so far are fenced on the path that
 * made them: a fence with no store before it in a task stops the GPU (the Vita emulator
 * docs/sgx/usse-instructions.md), and a task whose instances all branch past
 * the stores would reach a fence at the program's end with none (DevKit vk27:
 * sgxv's copy of one row, rows 1-7 of its 8x8 group storing nothing) */
void
Tx::BeforeBranch(nir_def *cond)
{
   FlushWait();
   for (nir_def *d : pending_defs) {
      Val &v = V(d);

      if (v.pending && v.uses > (d == cond ? 1u : 0u))
         Settle(d);
   }
   pending_defs.clear();
   if (stores_unfenced)
      FenceStores();
}

void
Tx::CfIf(nir_if *nif)
{
   nir_def *c = nif->condition.ssa;
   Val &v = V(c);
   Cmp t;

   if (!v.set)
      Refuse("value read before it is defined");
   BeforeBranch(c);
   if (v.pending) {
      t = v.cmp;
   } else {
      const float zero[4] = {0, 0, 0, 0};

      t.cond = Cond::Ne;
      t.a = v.op;
      t.b = ConstVec(zero, 1);
   }
   CmpPrepare(t);
   CmpTest(t, 0, 0);
   Release(c);

   const int otherwise = e.NewLabel();

   e.Br(Pred::NotP0, otherwise);
   CfList(&nif->then_list);
   BeforeBranch();
   if (nir_cf_list_is_empty_block(&nif->else_list)) {
      e.Bind(otherwise);
      return;
   }
   const int end = e.NewLabel();

   e.Br(Pred::None, end);
   e.Bind(otherwise);
   CfList(&nif->else_list);
   BeforeBranch();
   e.Bind(end);
}

void
Tx::CfLoop(nir_loop *loop)
{
   if (nir_loop_has_continue_construct(loop))
      Refuse("loop with a continue construct");
   BeforeBranch();
   loops.push_back({e.NewLabel(), e.NewLabel(), {},
                    nir_loop_is_divergent(loop) && SyncIn(&loop->body), defs});
   e.Bind(loops.back().top);
   CfList(&loop->body);
   BeforeBranch();
   e.Br(Pred::None, loops.back().top);
   e.Bind(loops.back().exit);

   std::vector<nir_def *> held = std::move(loops.back().held);

   loops.pop_back();
   for (nir_def *d : held)
      Drop(V(d));
}

void
Tx::CfJump(nir_jump_instr *jump)
{
   if (loops.empty())
      Refuse("a jump outside a loop");
   BeforeBranch();
   switch (jump->type) {
   /* out of, or past the rest of, a body that holds a sync section: the
    * instances that leave say so (SYNCEND), as psp2cgc's loop exits */
   case nir_jump_break:
      e.Br(Pred::None, loops.back().exit, loops.back().sync);
      break;
   case nir_jump_continue:
      e.Br(Pred::None, loops.back().top, loops.back().sync);
      break;
   default:
      Refuse("jump not supported");
   }
}

void
Tx::CfBlock(nir_block *block)
{
   cur_block++;
   nir_foreach_instr(instr, block) {
      switch (instr->type) {
      case nir_instr_type_alu:
         Alu(nir_instr_as_alu(instr));
         break;
      case nir_instr_type_load_const:
         LoadConst(nir_instr_as_load_const(instr));
         break;
      case nir_instr_type_undef: {
         const float zeros[4] = {0, 0, 0, 0};
         nir_undef_instr *u = nir_instr_as_undef(instr);

         Define(&u->def, ConstVec(zeros, u->def.num_components));
         break;
      }
      case nir_instr_type_intrinsic:
         Intrinsic(nir_instr_as_intrinsic(instr));
         break;
      case nir_instr_type_tex:
         Tex(nir_instr_as_tex(instr));
         break;
      case nir_instr_type_jump:
         CfJump(nir_instr_as_jump(instr));
         break;
      default:
         Refuse("instruction type not supported");
      }
      nir_foreach_src(instr, ReleaseSrc, this);
      for (Operand &t : read_temps)
         Unref(t);
      read_temps.clear();
   }
   for (nir_def *d : block_alts) {
      Val &v = V(d);
      if (v.has_alt) {
         Unref(v.alt);
         v.has_alt = false;
      }
   }
   block_alts.clear();
}

} // namespace

extern "C" struct sgx_shader *
sgx_compile(struct nir_shader *s, const struct sgx_key *key,
            struct sgx_compile_options *opts, const char **error)
{
   /* the message outlives the call; one compile's at a time is kept */
   static char message[512];
   sgx_shader *sh = static_cast<sgx_shader *>(calloc(1, sizeof(*sh)));

   if (!sh) {
      *error = "out of memory";
      return NULL;
   }
   sh->stage = key->stage;
   sh->sa = static_cast<sgx_sa_word *>(calloc(SaRoom, sizeof(*sh->sa)));
   if (!sh->sa) {
      free(sh);
      *error = "out of memory";
      return NULL;
   }
   if (opts) {
      opts->sa_short = 0;
      opts->spill_short = false;
   }
   try {
      /* a vertex variant's image units: its program's, then a merged program's */
      unsigned images = key->stage == SGX_STAGE_VERTEX && !key->vs.compute ?
                        MIN2(s->info.num_images, SGX_MAX_IMAGES) : 0;

      if (key->stage == SGX_STAGE_VERTEX && key->vs.gs_id) {
         /* the geometry program after this one, per output vertex (sgx_nir_gs.c) */
         if (!opts || !opts->gs)
            Refuse("a geometry variant without its geometry program");
         sgx_nir_offset_ssbos(opts->gs, key->vs.gs_ssbos);
         if (opts->gs->info.num_images) {
            sgx_nir_offset_images(opts->gs, key->vs.gs_images);
            images = MAX2(images, key->vs.gs_images + MIN2(opts->gs->info.num_images,
                                                           SGX_MAX_IMAGES));
         }
         if (const char *why = sgx_nir_merge_gs(s, opts->gs, key))
            Refuse(why);
         sgx_nir_finish_merged(s);
      }
      if (key->stage == SGX_STAGE_VERTEX && key->vs.tcs_id) {
         /* the control program after this one, per patch invocation (sgx_nir_tess.c) */
         if (!opts || !opts->tcs)
            Refuse("a control variant without its control program");
         sgx_nir_offset_ssbos(opts->tcs, key->vs.tcs_ssbos);
         if (opts->tcs->info.num_images) {
            sgx_nir_offset_images(opts->tcs, key->vs.tcs_images);
            images = MAX2(images, key->vs.tcs_images + MIN2(opts->tcs->info.num_images,
                                                            SGX_MAX_IMAGES));
         }
         if (const char *why = sgx_nir_merge_tcs(s, opts->tcs, key))
            Refuse(why);
         sgx_nir_finish_merged(s);
      }
      /* the evaluation draw's program (sgx_nir_tess.c sgx_nir_tes_vertex, already made) */
      if (key->stage == SGX_STAGE_VERTEX && key->vs.tes && !key->vs.gs_id)
         sgx_nir_finish_merged(s);
      if (key->robust)
         sgx_nir_lower_robust_ssbo(s);
      if (key->stage == SGX_STAGE_FRAGMENT) {
         /* at pixel rate a texture keeping its samples leaves them out of its stores */
         sgx_nir_drop_samples(s, key->fs.sample_rate ? key->fs.sample_drop : 0);
         sgx_nir_lower_sample_vars(s, key->fs.sample_rate, key->fs.pos_samples);
         sgx_nir_lower_fs_layer(s, key->fs.layer);
      }
      sgx_nir_lower_query_lod(s, key);
      sgx_nir_lower_ms(s, key);
      sgx_nir_lower_gather(s, key);
      sgx_nir_lower_cube_layers(s, key);
      sgx_nir_lower_npot_wrap(s, key);
      sgx_nir_lower_tex3d(s, key);
      sgx_nir_round_lod(s, key);
      sgx_nir_lower_tex_state(s, key);
      sgx_nir_lower_buffer_textures(s, key);
      sgx_nir_saturate_int_targets(s, key);
      if (key->stage == SGX_STAGE_FRAGMENT && s->info.num_images) {
         sh->num_images = MIN2(s->info.num_images, SGX_MAX_IMAGES);
         sh->image_slot = sgx_nir_lower_images(s, sh->num_images, key->fs.image_faces,
                                               key->fs.image_fmt);
      } else if (images) {
         if (images > SGX_MAX_VS_IMAGES)
            Refuse("a merged program's image units past the variant's");
         sh->num_images = images;
         sh->image_slot = sgx_nir_lower_images(s, images, key->vs.image_faces, NULL);
      }
      if (key->stage == SGX_STAGE_VERTEX) {
         sgx_nir_unpack_attribs(s, key);
         sgx_nir_split_flat_outputs(s, key->vs.flat_mask);
         if (!sgx_nir_provoking_flat_outputs(s, key))
            sgx_nir_listed_vertex(s, key);
      }
      /* a merged variant (geometry, control or evaluation program after the vertex one)
       * is long and mostly one block: each value moved down to its first use there, so
       * fewer live at once */
      if (key->stage == SGX_STAGE_VERTEX && (key->vs.gs_id || key->vs.tcs_id || key->vs.tes)) {
         NIR_PASS(_, s, sgx_nir_split_shared_offsets);
         NIR_PASS(_, s, nir_opt_move,
                  (nir_move_options)(nir_move_const_undef | nir_move_alu | nir_move_copies |
                                     nir_move_comparisons | nir_move_load_ubo |
                                     nir_move_load_ssbo | nir_move_load_uniform |
                                     nir_move_load_input | nir_move_load_global));
      }
      sgx_nir_inf_compares(s);
      Tx tx{s, key, sh, opts && opts->sa_reserve ? opts->sa_reserve : 16u};

      tx.spill = opts && opts->spill;
      tx.Run();
      tx.KeepMemTex();
      if (sh->num_sa > SGX_MAX_SA) {
         /* the words it lacked: the caller compiles again keeping them back */
         if (opts)
            opts->sa_short = sh->num_sa - SGX_MAX_SA;
         Refuse(tx.SaFull().c_str());
      }
      if (sh->num_sa) {
         sgx_sa_word *fit = static_cast<sgx_sa_word *>(realloc(sh->sa, sh->num_sa * sizeof(*sh->sa)));

         if (fit)
            sh->sa = fit;
      }
      if (opts && opts->print_ir) {
         static const char *const kinds[] = {"uniform", "literal", "sampler", "blend", "ubase",
                                            "ubo", "ubolimit", "firstvertex", "firstinstance",
                                            "texarray", "texsize", "tex3d", "xfb", "texplane",
                                            "rt", "litbase", "attrib", "index", "ssbo",
                                            "scratch", "texborder", "gsprims", "texmem"};
         static_assert(ARRAY_SIZE(kinds) == SGX_SA_TEX_MEM + 1, "a name for each kind");
         size_t len = 0;
         FILE *f = open_memstream(&sh->disasm, &len);

         if (f) {
            for (unsigned i = 0; i < sh->num_sa; i++)
               fprintf(f, "  sa%u: %s 0x%x\n", i,
                       sh->sa[i].kind < ARRAY_SIZE(kinds) ? kinds[sh->sa[i].kind] : "?",
                       sh->sa[i].value);
            for (unsigned i = 0; i < sh->num_mem_literals; i++)
               fprintf(f, "  mlit%u: 0x%x 0x%x 0x%x 0x%x\n", i, sh->mem_literals[4 * i],
                       sh->mem_literals[4 * i + 1], sh->mem_literals[4 * i + 2],
                       sh->mem_literals[4 * i + 3]);
            for (unsigned i = 0; i < sh->num_mem_tex; i++)
               fprintf(f, "  mtex%u: %s 0x%x\n", i,
                       sh->mem_tex[i].kind < ARRAY_SIZE(kinds) ? kinds[sh->mem_tex[i].kind] : "?",
                       sh->mem_tex[i].value);
            fclose(f);
         }
      }
   } catch (const std::exception &ex) {
      /* a translation past the secondary attributes goes on to count the words it lacks,
       * and what fails after that (an encoder's field holding an attribute past 127, the
       * last one a 7-bit number reaches) is that shortage: the caller compiles again
       * keeping the words back, as for SaFull */
      if (sh->num_sa > SGX_MAX_SA) {
         snprintf(message, sizeof(message), "secondary attributes: %u words short (%s)",
                  sh->num_sa - SGX_MAX_SA, ex.what());
         if (opts)
            opts->sa_short = sh->num_sa - SGX_MAX_SA;
      } else {
         snprintf(message, sizeof(message), "%s", ex.what());
      }
      *error = message;
      if (opts && !opts->spill && strstr(message, "register budget"))
         opts->spill_short = true;
      free(sh->code);
      free(sh->mem_literals);
      free(sh->mem_tex);
      free(sh->sa);
      free(sh);
      return NULL;
   }
   return sh;
}

/* One `or dst, src1, src2` word for hand-built programs (psp2sgx_render.c's end-of-tile
 * probe): banks 0 temporary, 1 primary attribute, 2 constant or special (0x40 + N), 3
 * output */
extern "C" bool
sgx_usse_or_word(uint64_t *w, unsigned dst_bank, unsigned dst, unsigned a_bank, unsigned a,
                 unsigned b_bank, unsigned b)
{
   static const Bank banks[] = {Bank::Temp, Bank::PrimAttr, Bank::Const, Bank::Output};

   if (dst_bank > 3 || a_bank > 3 || b_bank > 3)
      return false;
   try {
      Encoder enc;

      enc.Bitwise(BwOp::Or, Reg{banks[dst_bank], static_cast<uint8_t>(dst)},
                  IOp::R(Reg{banks[a_bank], static_cast<uint8_t>(a)}),
                  IOp::R(Reg{banks[b_bank], static_cast<uint8_t>(b)}));
      if (enc.Count() != 1)
         return false;
      *w = enc.Words()[0];
      return true;
   } catch (const std::exception &) {
      return false;
   }
}

extern "C" void
sgx_shader_free(struct sgx_shader *sh)
{
   if (!sh)
      return;
   free(sh->code);
   free(sh->mem_literals);
   free(sh->mem_tex);
   free(sh->disasm);
   free(sh->sa);
   free(sh);
}
