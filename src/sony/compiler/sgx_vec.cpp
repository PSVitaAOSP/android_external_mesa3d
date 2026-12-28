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
#include <unordered_map>
#include <unordered_set>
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
constexpr unsigned MaxQuads = 16000;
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

struct CmpLeaf {
   Cond cond = Cond::Ne;
   Operand a, b;
   /* 0 float; 1 and 2 32-bit integers, signed and unsigned (IntTest) */
   uint8_t kind = 0;
};

struct Cmp {
   static constexpr unsigned MaxLeaves = 8;
   Cond cond = Cond::Ne;
   Operand a, b;
   /* 0 float; 1 and 2 32-bit integers, signed and unsigned (IntTest) */
   uint8_t kind = 0;
   /* Optional chained comparisons: 0 = single leaf, 1 = AND, 2 = OR */
   uint8_t chain = 0;
   uint8_t extra_count = 0;
   CmpLeaf extra[MaxLeaves - 1];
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

Cmp
InvertCmp(const Cmp &c)
{
   Cmp r = c;
   r.cond = Inverted(r.cond);
   if (r.chain) {
      for (unsigned k = 0; k < r.extra_count; k++)
         r.extra[k].cond = Inverted(r.extra[k].cond);
      r.chain = (r.chain == 1) ? 2 : 1;
   }
   return r;
}

/* Under strict IEEE-754 (Vulkan/GLES), inverting a float order comparison
 * (`!(a < b)` -> `a >= b`) returns false on NaN instead of true. Eq/Ne and
 * integer comparisons are exact to invert. */
bool
CanInvertCmp(const Cmp &c, bool gxp_mode)
{
   if (gxp_mode)
      return true;
   auto leaf_ok = [](uint8_t k, Cond cond) {
      return k != 0 || cond == Cond::Eq || cond == Cond::Ne;
   };
   if (!leaf_ok(c.kind, c.cond))
      return false;
   if (c.chain) {
      for (unsigned k = 0; k < c.extra_count; k++)
         if (!leaf_ok(c.extra[k].kind, c.extra[k].cond))
            return false;
   }
   return true;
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
   bool saw_int = false;
   std::vector<const nir_def *> work{&lc->def};
   std::unordered_set<const nir_def *> seen{&lc->def};
   while (!work.empty()) {
      const nir_def *cur = work.back();
      work.pop_back();
      nir_foreach_use(src, cur) {
         nir_instr *u = nir_src_use_instr(src);
         if (!u)
            continue;
         if (u->type == nir_instr_type_phi) {
            const nir_def *pd = &nir_instr_as_phi(u)->def;
            if (seen.insert(pd).second)
               work.push_back(pd);
            continue;
         }
         if (u->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(u);
         if (alu->op == nir_op_mov || alu->op == nir_op_vec2 ||
             alu->op == nir_op_vec3 || alu->op == nir_op_vec4) {
            if (seen.insert(&alu->def).second)
               work.push_back(&alu->def);
            continue;
         }
         const nir_op_info &info = nir_op_infos[alu->op];
         for (unsigned i = 0; i < info.num_inputs; i++) {
            if (&alu->src[i].src == src) {
               if (alu->op == nir_op_bcsel && i > 0) {
                  if (seen.insert(&alu->def).second)
                     work.push_back(&alu->def);
                  continue;
               }
               nir_alu_type bt = nir_alu_type_get_base_type(info.input_types[i]);
               if (bt == nir_type_float)
                  return false;
               if (bt == nir_type_int || bt == nir_type_uint)
                  saw_int = true;
            }
         }
      }
   }
   return saw_int;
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
LiteralWords(const float *v, unsigned comps, uint32_t bits[4], bool pack_scalar = true)
{
   bool negative;

   for (unsigned c = 0; c < 4; c++)
      bits[c] = 0;
   if (SwizzleConst(v, comps, &negative))
      return 0;
   for (unsigned c = 0; c < comps; c++)
      memcpy(&bits[c], &v[c], 4);
   if (pack_scalar) {
      bool all_same = true;
      for (unsigned c = 1; c < comps; c++)
         all_same &= (bits[c] == bits[0]);
      if (all_same)
         return 1;
   }
   return comps > 2 ? 4 : 2;
}

/* A use that takes the constant itself and never its value in a register:
 * a default uniform's slot, a uniform block's index and offset (UboLoad's
 * constant form) */
bool
ConstOnlyUse(nir_src *src)
{
   nir_intrinsic_instr *in;

   if (nir_src_is_if(src))
      return false;
   nir_instr *user = nir_src_use_instr(src);
   if (user->type == nir_instr_type_alu &&
       src->ssa->num_components == 1 &&
       (src->ssa->bit_size == 32 || src->ssa->bit_size == 16) &&
       nir_src_is_const(*src)) {
      nir_alu_instr *alu = nir_instr_as_alu(user);
      if (alu->def.bit_size == 32 || alu->def.bit_size == 16) {
         const uint32_t v = nir_src_as_uint(*src);
         const int32_t sv = static_cast<int32_t>(v);
         const bool imm7_u = v <= 127u;
         const bool imm7_s = imm7_u || (sv < 0 && -static_cast<int64_t>(sv) <= 127);
         switch (alu->op) {
         case nir_op_ishl:
         case nir_op_ishr:
         case nir_op_ushr:
            if (src == &alu->src[1].src)
               return true;
            break;
         case nir_op_iand:
         case nir_op_ior:
         case nir_op_ixor:
         case nir_op_imul: {
            const unsigned idx = src == &alu->src[0].src ? 0u : 1u;
            if (imm7_u && !nir_src_is_const(alu->src[1u - idx].src))
               return true;
            break;
         }
         case nir_op_iadd: {
            const unsigned idx = src == &alu->src[0].src ? 0u : 1u;
            if (imm7_s && !nir_src_is_const(alu->src[1u - idx].src))
               return true;
            break;
         }
         case nir_op_isub:
            if (src == &alu->src[1].src && imm7_s)
               return true;
            if (src == &alu->src[0].src && imm7_u && !nir_src_is_const(alu->src[1].src))
               return true;
            break;
         default:
            break;
         }
      }
   }
   if (user->type != nir_instr_type_intrinsic)
      return false;
   in = nir_instr_as_intrinsic(user);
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
ValueReads(nir_def *d, bool *alu_only, bool *offsets = nullptr,
           const std::unordered_set<const nir_instr *> *skip_users = nullptr)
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
      user = nir_src_use_instr(src);
      if (skip_users && skip_users->count(user))
         continue;
      if (offsets && !OffsetUse(src))
         *offsets = false;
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
   bool allow_sec_hoist = true;
   bool UsedSecHoist() const { return !sec_outs.empty(); }

private:
   nir_shader *s;
   const sgx_key *key;
   sgx_shader *sh;
   Ir::Builder e;
   std::vector<Val> vals;

   std::vector<bool> quad_is_phi;
   unsigned quads_made = 0;

   /* PlaceUniforms: the secondary attributes kept back for the translation's own literals */
   unsigned sa_reserve;
   void SpillScratch();
   bool wait_pending = false;
   bool wait_has_other = false;
   unsigned pending_loads = 0;
   std::vector<int> pending_load_quads;
   struct PendingUboUnpin {
      uint32_t def_idx;
      Operand orig;
      unsigned lane;
   };
   struct UboUnpinCopy {
      unsigned lane;
      Operand sc;
   };
   std::vector<PendingUboUnpin> pending_ubo_unpins;
   std::unordered_map<uint32_t, UboUnpinCopy> ubo_unpin_copies;
   struct SsboBaseEntry {
      uint32_t slot;
      nir_def *base;
      Operand ptr;
   };
   std::vector<SsboBaseEntry> ssbo_base_cache;
   void ClearSsboBaseCache() {
      for (SsboBaseEntry &ent : ssbo_base_cache)
         Unref(ent.ptr);
      ssbo_base_cache.clear();
   }
   bool uses_kill = false;
   bool has_kill = false;
   bool use_p1_kills = false;
   bool entry_kill = false;
   bool p1_inited = false;
   unsigned kill_count = 0;
   nir_intrinsic_instr *early_kill_instr = nullptr;
   bool early_killed = false;
   Operand kill;
   /* gl_FragDepth: `depthf` ends the first phase in the kill's place */
   bool writes_depth = false;
   bool has_depth = false;
   Operand depth;
   bool has_color = false;
   bool color_owned = false;    /* color quad belongs solely to store_output accumulation */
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
   /* Multi-query PDS non-dependent texture table (GLES/Vulkan fragment) */
   struct FsPdsEntry {
      unsigned loc;
      uint8_t unit;
      uint8_t sampler;
      bool f16;
      bool raw;
      uint8_t pa_base;
      std::vector<nir_tex_instr *> texes;
   };
   std::vector<FsPdsEntry> fs_pds;
   int FsPdsIndex(const nir_tex_instr *tex) const;
   /* Multi-query PDS non-dependent texture table (GXP mode) */
   struct GxpPdsEntry {
      uint8_t unit;
      uint8_t coord_slot;
      uint8_t pa_base;
      uint8_t pa_words;
      uint8_t format; /* 0=f32x4, 1=f16x4, 2=raw u32 */
      std::vector<nir_tex_instr *> texes;
   };
   std::vector<GxpPdsEntry> gxp_pds;
   int GxpPdsIndex(const nir_tex_instr *tex) const;
   int loc_map[64];
   bool loc_f16[64] = {};
   uint8_t loc_comp_off[64] = {};
   int out_map[64];
   int color_all = -1;          /* gl_FragColor's location: it writes every target */
   uint8_t uniform_comps[256] = {};
   uint16_t uniform_reads[256] = {};
   int uniform_sa[256];
   /* slots loaded from memory: the secondary attributes did not hold them */
   bool uniform_mem[256] = {};
   /* slots whose every use is f2f16 / f2f16_rtne: packed to F16 on CPU (SGX_SA_UNIFORM_F16) */
   bool uniform_f16_only[256] = {};
   unsigned samplers_used = 0;
   bool uniform_dynamic = false;     /* an array read at a run-time index */
   int max_attrib = -1;              /* the highest vertex input location read */
   uint32_t scanned_attribs = 0;     /* vertex input locations statically read */
   uint8_t attrib_max_comp[SGX_MAX_ATTRIBS] = {};
   bool attrib_indirect = false;
   unsigned vs_in_pa = 0;            /* packed vertex attribute PA count */
   bool sec_has_ubo_load = false;    /* secondary program executes lda32 UBO loads */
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
    * slice table, a second plane, an array's layers, a border colour, a lod bias */
   uint32_t tex_extra[6] = {};
   /* the size, 3D, array and border words in the draw's block of them (SGX_SA_TEX_MEM), four
    * words a unit and kind, when the samplers' words leave them no room (PlaceUniforms) */
   bool tex_mem = false;
   std::vector<sgx_sa_word> mem_tex;
   bool ubo_const = false;           /* one read at a constant offset */
   bool ubo_const_far = false;       /* one constant-offset read > 508B (needs sixteen) */

   /* GXP Secondary Program uniform hoisting */
   enum class SecState : uint8_t { None, Internal, Output };
   static constexpr uint16_t SecSymBase = 128;
   struct SecOut {
      nir_def *def;
      uint16_t sym_sa;
      uint8_t comps;
      bool f16;
      uint8_t f16_lane;
   };
   std::vector<SecState> sec_state;
   std::vector<Operand> sec_out_op;
   std::vector<SecOut> sec_outs;
   std::vector<nir_instr *> sec_instrs;
   unsigned sec_out_words = 0;
   bool in_secondary = false;
   std::unordered_set<const nir_instr *> pack_u8_skip;
   struct UnpackU8Vec4 {
      nir_def *packed;
      uint8_t packed_comp;
      uint8_t swz[4];
   };
   std::unordered_map<const nir_def *, UnpackU8Vec4> unpack_u8_vec4;
   std::unordered_set<const nir_instr *> pred_alu_skip;
   struct UboVec4 {
      uint8_t slot;
      uint16_t vec4_idx;
      uint8_t lane_mask;
      uint16_t reads;
      int sa_base;
      uint8_t start_lane;
      uint8_t words;
      bool f16_only;
   };
   std::vector<UboVec4> ubo_vec4s;
   std::vector<uint8_t> sa_pad_holes;
   void ClaimPadHole(unsigned idx);
   bool HasSaLiteralOrHole(uint32_t bit_val) const;
   bool FindPromotedUbo(const nir_intrinsic_instr *in, int &sa_base, unsigned &lane_off,
                        bool *is_f16 = nullptr) const;
   bool pds_raw_fast = false;
   int pds_raw_tint_slot = -1;
   int const_data_sa = -1;
   bool MatchPredAlu(const nir_alu_instr *sel, nir_alu_instr *&op_alu, unsigned &y_sel_idx,
                     unsigned &op_k_idx, bool &y_neg, bool &k_neg) const;
   void FindSecHoist();
   void EmitSecondary();

   /* ---- virtual quads ---- */
   int NewQuad(uint8_t bucket = 2);
   void Ref(const Operand &o);
   void Unref(Operand &o);
   Operand Fresh(unsigned comps, bool temp_only = false, bool unsplit = false);

   /* ---- secondary attributes ---- */
   int SaAlloc(unsigned words, unsigned align);
   int SaUniform(unsigned slot);
   int SaLiteral(const uint32_t *bits, unsigned words);
   int SaScalarLiteral(uint32_t bit_val);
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
   Reg SsboAddress(nir_intrinsic_instr *in, unsigned bi, unsigned oi, unsigned word, Operand &at,
                   bool batch_load = false);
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
   void DefineCmpObj(nir_def *d, const Cmp &c);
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
   Operand Binary16(VecOp op, const Operand &a, const Operand &b, unsigned comps,
                    bool non_nan = false);
   bool TryAlu16(nir_alu_instr *alu);
   Operand Unmodified(const Operand &o, unsigned comps);
   void Store(Reg quad, uint8_t mask, Reg internal);
   void MoveLane(Reg dst_pair, uint8_t bit, const Operand &o, unsigned comp, Pred pred);
   void StoreOperand(Reg quad, uint8_t mask, const Operand &o, unsigned first = 0);
   Operand Binary(VecOp op, const Operand &a, const Operand &b, unsigned comps);
   Operand ToFloat(const Cmp &c, unsigned comps);
   void CmpPrepare(const Cmp &c);
   void CmpTest(const Cmp &c, uint8_t pred_n, unsigned lane, Pred pred = Pred::None);

   /* ---- 32-bit integers ---- */
   Reg IntLit(uint32_t v);
   Reg OffsetWord(nir_src &src, std::vector<Operand> &tmps);
   Operand IntAttribOne(nir_intrinsic_instr *in, Operand r);
   Reg IntReg(const Operand &o, unsigned c);
   Reg IntBits(const Operand &o, unsigned c, std::vector<Operand> &tmps);
   Reg IntWork(Reg r, std::vector<Operand> &tmps);
   bool IntAlu(nir_alu_instr *alu);
   void IntTest(const Cmp &c, uint8_t pred_n, unsigned lane, Pred pred = Pred::None);
   Operand IntToFloat(const Operand &o, unsigned comps, bool is_signed, bool narrow16 = false);
   Operand FloatToInt(const Operand &o, unsigned comps, bool is_signed, bool narrow16 = false);
   bool IsSmallInt16(nir_def *d, bool is_signed) const;
   bool FloatRange(nir_def *d, uint8_t comp, float &lo, float &hi, int depth = 0) const;
   bool IsExactIntFloat(nir_def *d, uint8_t comp, float &lo, float &hi, int depth = 0) const;
   bool Lo16OnlyUses(nir_def *d, int depth = 0) const;
   bool IntRange(nir_def *d, int64_t &lo, int64_t &hi, int depth = 0,
                 const nir_def *skip_reg = nullptr) const;
   bool IsNonNeg31(nir_def *d) const;
   bool MatchPackU8Scale(const nir_alu_instr *alu, nir_def *&out_def, uint8_t &out_comp) const;
   bool CanAliasLoadReg(nir_intrinsic_instr *in) const;
   bool CmpDirectFloat(const Cmp &c, unsigned lane, Src &s1, uint8_t &chan, Src &s2, bool &s2_scalar, Cond &cond) const;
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
      bool single_trip;                  /* no continue + body ends in jump */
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
   void PreAllocPhis(nir_function_impl *impl);
   bool HasPhiCopies(nir_block *pred, nir_block *succ) const;
   void EmitPhiCopies(nir_block *pred, nir_block *succ);
};

/* ---- virtual quads ---- */

int
Tx::NewQuad(uint8_t /*bucket*/)
{
   if (quads_made >= MaxQuads)
      Refuse("too many values in program");
   const int q = static_cast<int>(quads_made++);
   if (quad_is_phi.size() <= static_cast<size_t>(q))
      quad_is_phi.resize(static_cast<size_t>(q) + 1, false);
   return q;
}

void
Tx::Ref(const Operand &/*o*/)
{
}

void
Tx::Unref(Operand &o)
{
   o.quad = -1;
}

/* A new value of `comps` components in a quad of its own (one reference) */
Operand
Tx::Fresh(unsigned comps, bool temp_only, bool unsplit)
{
   Operand o;
   const uint8_t bucket =
      temp_only ? 3u : unsplit ? 4u : (comps <= 1u ? 0u : comps == 2u ? 1u : 2u);

   o.quad = NewQuad(bucket);
   if (temp_only)
      e.MarkTempOnly(static_cast<uint32_t>(o.quad));
   o.reg = Reg::V(static_cast<uint16_t>(o.quad * 4));
   const unsigned pad = comps == 3 ? 2u : 0u;
   for (unsigned c = 0; c < 4; c++)
      o.swz[c] = static_cast<Ch>(c < comps ? c : pad);
   return o;
}

/* ---- secondary attributes ---- */

void
Tx::ClaimPadHole(unsigned idx)
{
   for (size_t k = 0; k < sa_pad_holes.size(); k++) {
      if (sa_pad_holes[k] == idx) {
         sa_pad_holes[k] = sa_pad_holes.back();
         sa_pad_holes.pop_back();
         return;
      }
   }
}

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
      if (!key->gxp_mode)
         sa_pad_holes.push_back(static_cast<uint8_t>(sh->num_sa));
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
   for (unsigned i = 0, n = 0; i < sh->num_sa && n < 40; i++) {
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
      if (!key->gxp_mode && uniform_f16_only[slot] && !uniform_dynamic) {
         int base = SaAlloc(2, 2);
         sh->sa[base].kind = SGX_SA_UNIFORM_F16;
         sh->sa[base].value = (slot << 1) | 0u;
         sh->sa[base + 1].kind = SGX_SA_UNIFORM_F16;
         sh->sa[base + 1].value = (slot << 1) | 1u;
         uniform_sa[slot] = base;
      } else {
         unsigned words = (uniform_comps[slot] + 1u) & ~1u;
         int base = SaAlloc(words, 2);

         for (unsigned c = 0; c < words; c++) {
            sh->sa[base + c].kind = SGX_SA_UNIFORM;
            sh->sa[base + c].value = slot * 4 + c;
         }
         uniform_sa[slot] = base;
      }
   }
   return uniform_sa[slot];
}

bool
Tx::HasSaLiteralOrHole(uint32_t bit_val) const
{
   if (!key->gxp_mode && !sa_pad_holes.empty())
      return true;
   const unsigned start = key->gxp_mode ? sh->gxp_data_base : 0u;
   for (unsigned i = start; i < sh->num_sa; i++) {
      if (sh->sa[i].kind == SGX_SA_LITERAL && sh->sa[i].value == bit_val)
         return true;
   }
   return false;
}

int
Tx::SaScalarLiteral(uint32_t bit_val)
{
   const unsigned start = key->gxp_mode ? sh->gxp_data_base : 0u;
   for (unsigned i = start; i < sh->num_sa; i++) {
      if (sh->sa[i].kind == SGX_SA_LITERAL && sh->sa[i].value == bit_val) {
         ClaimPadHole(i);
         return static_cast<int>(i);
      }
   }
   if (!key->gxp_mode && !sa_pad_holes.empty()) {
      const unsigned hole = sa_pad_holes.back();
      sa_pad_holes.pop_back();
      sh->sa[hole].kind = SGX_SA_LITERAL;
      sh->sa[hole].value = bit_val;
      return static_cast<int>(hole);
   }
   int base = SaAlloc(1, 1);
   sh->sa[base].kind = SGX_SA_LITERAL;
   sh->sa[base].value = bit_val;
   return base;
}

int
Tx::SaLiteral(const uint32_t *bits, unsigned words)
{
   int base;
   const unsigned start = key->gxp_mode ? sh->gxp_data_base : 0u;

   for (unsigned i = start; i + words <= sh->num_sa; i += 2) {
      bool same = true;

      for (unsigned c = 0; c < words && same; c++)
         same = sh->sa[i + c].kind == SGX_SA_LITERAL && sh->sa[i + c].value == bits[c];
      if (same) {
         for (unsigned c = 0; c < words; c++)
            ClaimPadHole(i + c);
         return static_cast<int>(i);
      }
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
   const uint32_t v = unit << 2 | ((fetch && !key->gxp_mode) ? SGX_SA_FETCH : 0);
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
   if (align == 1 && !key->gxp_mode && !sa_pad_holes.empty()) {
      base = static_cast<int>(sa_pad_holes.back());
      sa_pad_holes.pop_back();
   } else {
      base = SaAlloc(1, align);
   }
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
   Cmp c{};
   c.cond = cond;
   c.a = a;
   c.b = b;
   c.kind = kind;
   DefineCmpObj(d, c);
}

void
Tx::DefineCmpObj(nir_def *d, const Cmp &c)
{
   Val &v = V(d);

   v.set = true;
   v.pending = true;
   v.comps = d->num_components;
   v.seq = defs++;
   pending_defs.push_back(d);
   v.cmp = c;
   Ref(v.cmp.a);
   Ref(v.cmp.b);
   if (v.cmp.chain) {
      for (unsigned k = 0; k < v.cmp.extra_count; k++) {
         Ref(v.cmp.extra[k].a);
         Ref(v.cmp.extra[k].b);
      }
   }
   if (!v.uses) {
      Unref(v.cmp.a);
      Unref(v.cmp.b);
      if (v.cmp.chain) {
         for (unsigned k = 0; k < v.cmp.extra_count; k++) {
            Unref(v.cmp.extra[k].a);
            Unref(v.cmp.extra[k].b);
         }
         v.cmp.chain = 0;
         v.cmp.extra_count = 0;
      }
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
   if (v.cmp.chain) {
      for (unsigned k = 0; k < v.cmp.extra_count; k++) {
         Unref(v.cmp.extra[k].a);
         Unref(v.cmp.extra[k].b);
      }
      v.cmp.chain = 0;
      v.cmp.extra_count = 0;
   }
   v.pending = false;
}

Operand
Tx::AluSrcRaw(nir_alu_instr *alu, unsigned i, unsigned comps)
{
   Operand v = RawValue(alu->src[i].src.ssa);
   Operand o = v;
   const unsigned pad = comps == 3 ? 2u : 0u;

   for (unsigned c = 0; c < 4; c++)
      o.swz[c] = v.swz[alu->src[i].swizzle[c < comps ? c : pad]];
   return o;
}

Operand
Tx::AluSrc16(nir_alu_instr *alu, unsigned i, unsigned comps)
{
   Operand v = Value16(alu->src[i].src.ssa);
   Operand o = v;
   const unsigned pad = comps == 3 ? 2u : 0u;

   for (unsigned c = 0; c < 4; c++)
      o.swz[c] = v.swz[alu->src[i].swizzle[c < comps ? c : pad]];
   return o;
}

/* Source i of an ALU instruction over `comps` components; no reference taken */
Operand
Tx::AluSrc(nir_alu_instr *alu, unsigned i, unsigned comps)
{
   if (!in_secondary && !ubo_unpin_copies.empty()) {
      auto it = ubo_unpin_copies.find(alu->src[i].src.ssa->index);
      if (it != ubo_unpin_copies.end()) {
         bool all_match = true;
         for (unsigned c = 0; c < comps; c++) {
            if (alu->src[i].swizzle[c] != it->second.lane) {
               all_match = false;
               break;
            }
         }
         if (all_match) {
            Operand o = it->second.sc;
            o.swz = XXXX;
            return o;
         }
      }
   }
   Operand v = Value(alu->src[i].src.ssa);
   Operand o = v;
   const unsigned pad = comps == 3 ? 2u : 0u;

   for (unsigned c = 0; c < 4; c++)
      o.swz[c] = v.swz[alu->src[i].swizzle[c < comps ? c : pad]];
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
      const unsigned sw = alu->src[i].swizzle[c < comps ? c : 0];
      out.a.swz[c] = v.cmp.a.swz[sw];
      out.b.swz[c] = v.cmp.b.swz[sw];
      if (v.cmp.chain) {
         for (unsigned k = 0; k < v.cmp.extra_count; k++) {
            out.extra[k].a.swz[c] = v.cmp.extra[k].a.swz[sw];
            out.extra[k].b.swz[c] = v.cmp.extra[k].b.swz[sw];
         }
      }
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
      if (!l.single_trip && l.opened > v.seq) {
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
   if (v.cmp.chain) {
      for (unsigned k = 0; k < v.cmp.extra_count; k++) {
         Unref(v.cmp.extra[k].a);
         Unref(v.cmp.extra[k].b);
      }
      v.cmp.chain = 0;
      v.cmp.extra_count = 0;
   }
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
      wait_has_other = false;
      pending_loads = 0;
      pending_load_quads.clear();
      if (!pending_ubo_unpins.empty()) {
         std::vector<PendingUboUnpin> unpins = std::move(pending_ubo_unpins);
         pending_ubo_unpins.clear();
         for (const PendingUboUnpin &up : unpins) {
            Operand src_op = up.orig;
            const Ch ch = static_cast<Ch>(up.lane);
            src_op.swz = {ch, ch, ch, ch};
            src_op.mod = Mod::None;
            Operand sc = Fresh(1);
            StoreOperand(sc.reg, 1u, src_op);
            Ref(sc);
            ubo_unpin_copies[up.def_idx] = UboUnpinCopy{up.lane, sc};
         }
      }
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
   bool id_prefix = o.reg.bank != Bank::Const && o.reg.bank != Bank::Internal &&
                    o.mod == Mod::None;
   if (id_prefix) {
      for (unsigned c = 0; c < comps; c++) {
         if (o.swz[c] != static_cast<Ch>(c))
            id_prefix = false;
      }
      if (comps == 3 && o.reg.bank != Bank::Virtual)
         id_prefix &= (o.swz[3] == Ch::W);
   }
   if (!id_prefix) {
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
   if (comps <= 2)
      e.PackF16({Pair(r.reg, 0), 0xf}, Pair(a.reg, 0), Pair(a.reg, 0));
   else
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

static bool
IsZeroSwizzleConst(const Operand &o, unsigned comps)
{
   if (o.mod != Mod::None)
      return false;
   for (unsigned c = 0; c < comps; c++) {
      if (o.swz[c] != Ch::Zero)
         return false;
   }
   return true;
}

static bool
CanVec16Src2(const Operand &o, unsigned comps)
{
   if (IsZeroSwizzleConst(o, comps))
      return true;
   return o.f16 && o.reg.bank != Bank::Const && o.mod == Mod::None && IsVec4StdSwizzle(o.swz);
}

Src
Tx::Materialize16(const Operand &o, unsigned comps, std::vector<Operand> &tmps)
{
   if (IsZeroSwizzleConst(o, comps))
      return {Reg::C(0), XXXX, Mod::None};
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
Tx::Binary16(VecOp op, const Operand &a_in, const Operand &b_in, unsigned comps, bool non_nan)
{
   std::vector<Operand> tmps;
   Operand a = a_in, b = b_in;
   const bool comm = op == VecOp::Add || op == VecOp::Mul ||
                     ((op == VecOp::Min || op == VecOp::Max) && (key->gxp_mode || non_nan));
   if (comm && !CanVec16Src2(b, comps) && CanVec16Src2(a, comps))
      std::swap(a, b);
   if (!a.f16) {
      a = ToF16(a, comps);
      if (a.quad >= 0)
         tmps.push_back(a);
   }
   const Src sb = Materialize16(b, comps, tmps);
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
   case nir_op_f2f16_rtz: {
      Operand s = AluSrcRaw(alu, 0, n);
      if (s.f16) {
         Ref(s);
         Define(d, s);
      } else {
         Define(d, ToF16(s, n));
      }
      return true;
   }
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
   case nir_op_vec2:
   case nir_op_vec3:
   case nir_op_vec4: {
      Operand lane[4], r;
      bool one = true, have = false, has_const = false;
      for (unsigned i = 0; i < n; i++) {
         lane[i] = AluSrcRaw(alu, i, 1);
         if (IsConst(lane[i].swz[0])) {
            one &= lane[i].mod == Mod::None;
            has_const = true;
         } else if (!lane[i].f16) {
            one = false;
            break;
         } else if (!have) {
            r = lane[i];
            have = true;
         } else {
            one &= lane[i].reg.bank == r.reg.bank && lane[i].reg.n == r.reg.n &&
                   lane[i].mod == r.mod;
         }
      }
      if (one && (!have || r.mod == Mod::None || !has_const)) {
         for (unsigned i = 0; i < 4; i++)
            r.swz[i] = lane[i < n ? i : 0].swz[0];
         if (!have) {
            r.reg = Reg::C(0);
            r.mod = Mod::None;
            r.quad = -1;
         }
         r.f16 = true;
         Ref(r);
         Define(d, r);
         return true;
      }
      /* Multi-source F16 vec2/3/4 (e.g. mediump vec4(rgb, a)): assemble natively
       * into one F16 register pair using per-lane 4-bit F16 write masks instead
       * of widening every lane to F32 and repacking. */
      bool all_f16_or_const = true;
      for (unsigned i = 0; i < n; i++) {
         if (!IsConst(lane[i].swz[0]) && !lane[i].f16) {
            all_f16_or_const = false;
            break;
         }
      }
      if (all_f16_or_const && have) {
         Operand dst = Fresh(2);
         dst.f16 = true;
         dst.swz = XYZW;
         const uint8_t full_rm = n > 2 ? 3u : 1u;
         uint8_t done = 0;
         for (unsigned i = 0; i < n; i++) {
            if (done & (1u << i))
               continue;
            const bool first_write = (done == 0);
            const bool ic = IsConst(lane[i].swz[0]);
            const Mod mod = lane[i].mod;
            const Reg base_reg = ic ? Reg::C(0) : Pair(lane[i].reg, 0);
            Swizzle sw = {Ch::Zero, Ch::Zero, Ch::Zero, Ch::Zero};
            uint8_t lm = 0;
            for (unsigned j = i; j < n; j++) {
               if (done & (1u << j))
                  continue;
               const bool jc = IsConst(lane[j].swz[0]);
               const bool match = jc ? (lane[j].mod == mod)
                                     : (!ic && lane[j].reg.bank == lane[i].reg.bank &&
                                        lane[j].reg.n == lane[i].reg.n && lane[j].mod == mod);
               if (match) {
                  sw[j] = lane[j].swz[0];
                  lm |= static_cast<uint8_t>(1u << j);
               }
            }
            done |= lm;
            const uint8_t rm = first_write
                                  ? full_rm
                                  : static_cast<uint8_t>(((lm & 0x3u) ? 1u : 0u) |
                                                         ((lm & 0xcu) ? 2u : 0u));
            e.Vec16(VecOp::Add, {Pair(dst.reg, 0), rm}, {base_reg, sw, mod}, {Reg::C(0), XXXX},
                    Pred::None, false, first_write ? uint8_t{0} : lm);
         }
         Define(d, dst);
         return true;
      }
      return false;
   }
   case nir_op_bcsel: {
      if (in_secondary)
         return false;
      Operand a = AluSrcRaw(alu, 1, n);
      Operand b = AluSrcRaw(alu, 2, n);
      if (!a.f16 && !b.f16)
         return false;
      Cmp p;
      if (!AluCmp(alu, 0, n, p)) {
         const float zero[4] = {0, 0, 0, 0};
         p.cond = Cond::Ne;
         p.a = AluSrc(alu, 0, n);
         p.b = ConstVec(zero, n);
      }
      if (p.chain == 2 && CanInvertCmp(p, key->gxp_mode)) {
         p = InvertCmp(p);
         std::swap(a, b);
      }
      std::vector<Operand> tmps;
      if (!a.f16) {
         a = ToF16(a, n);
         if (a.quad >= 0)
            tmps.push_back(a);
      }
      if (!b.f16) {
         b = ToF16(b, n);
         if (b.quad >= 0)
            tmps.push_back(b);
      }
      CmpPrepare(p);
      bool scalar_cond = true;
      for (unsigned l = 1; l < n && scalar_cond; l++) {
         scalar_cond = p.a.swz[l] == p.a.swz[0] && p.b.swz[l] == p.b.swz[0];
         if (p.chain) {
            for (unsigned k = 0; k < p.extra_count && scalar_cond; k++)
               scalar_cond = p.extra[k].a.swz[l] == p.extra[k].a.swz[0] &&
                             p.extra[k].b.swz[l] == p.extra[k].b.swz[0];
         }
      }
      Operand dst = Fresh(2);
      const uint8_t m16 = n > 2 ? 3 : 1;
      dst.f16 = true;
      dst.swz = XYZW;
      e.Vec16(VecOp::Add, {Pair(dst.reg, 0), m16}, Direct16(b), {Reg::C(0), XXXX});
      if (scalar_cond) {
         CmpTest(p, 2, 0);
         e.Vec16(VecOp::Add, {Pair(dst.reg, 0), m16}, Direct16(a), {Reg::C(0), XXXX}, Pred::P2);
      } else {
         for (unsigned l = 0; l < n; l++) {
            CmpTest(p, 2, l);
            const uint8_t lm = static_cast<uint8_t>(1u << l);
            const uint8_t rm = l < 2 ? 1u : 2u;
            e.Vec16(VecOp::Add, {Pair(dst.reg, 0), rm}, Direct16(a), {Reg::C(0), XXXX}, Pred::P2,
                    false, lm);
         }
      }
      for (Operand &t : tmps)
         Unref(t);
      Define(d, dst);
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
   case nir_op_fmax: {
      auto is_non_nan_src = [&](unsigned idx) -> bool {
         nir_def *sd = alu->src[idx].src.ssa;
         nir_instr *si = nir_def_instr(sd);
         if (si->type == nir_instr_type_load_const) {
            nir_load_const_instr *lc = nir_instr_as_load_const(si);
            for (unsigned c = 0; c < n; c++) {
               float f = sd->bit_size == 16
                            ? _mesa_half_to_float(lc->value[alu->src[idx].swizzle[c]].u16)
                            : nir_const_value_as_float(lc->value[alu->src[idx].swizzle[c]], 32);
               if (std::isnan(f))
                  return false;
            }
            return true;
         }
         if (si->type == nir_instr_type_alu) {
            nir_alu_instr *sa = nir_instr_as_alu(si);
            if (sa->op == nir_op_fmin || sa->op == nir_op_fmax) {
               for (unsigned k = 0; k < 2; k++) {
                  nir_instr *ki = nir_def_instr(sa->src[k].src.ssa);
                  if (ki->type == nir_instr_type_load_const) {
                     nir_load_const_instr *lc = nir_instr_as_load_const(ki);
                     bool all_fin = true;
                     for (unsigned c = 0; c < n; c++) {
                        unsigned ch = sa->src[k].swizzle[alu->src[idx].swizzle[c]];
                        float f = sa->src[k].src.ssa->bit_size == 16
                                     ? _mesa_half_to_float(lc->value[ch].u16)
                                     : nir_const_value_as_float(lc->value[ch], 32);
                        if (std::isnan(f))
                           all_fin = false;
                     }
                     if (all_fin)
                        return true;
                  }
               }
            }
         }
         /* In the then-branch of if (flt/fge(c, x)) or (x, c) with finite c,
          * x is provably non-NaN because IEEE flt/fge return false on NaN. */
         auto dom_guard_non_nan = [&](unsigned chan) -> bool {
            nir_cf_node *child = &alu->instr.block->cf_node;
            for (nir_cf_node *p = child->parent; p; child = p, p = p->parent) {
               if (p->type != nir_cf_node_if)
                  continue;
               nir_if *nif = nir_cf_node_as_if(p);
               bool in_then = false;
               foreach_list_typed(nir_cf_node, it, node, &nif->then_list) {
                  if (it == child) {
                     in_then = true;
                     break;
                  }
               }
               if (!in_then)
                  continue;
               nir_instr *ci = nir_def_instr(nif->condition.ssa);
               if (ci->type != nir_instr_type_alu)
                  continue;
               nir_alu_instr *calu = nir_instr_as_alu(ci);
               if ((calu->op != nir_op_flt && calu->op != nir_op_fge) ||
                   calu->def.num_components != 1)
                  continue;
               for (int side = 0; side < 2; side++) {
                  nir_const_value *cv = nir_src_as_const_value(calu->src[side].src);
                  if (!cv)
                     continue;
                  const unsigned bs = calu->src[side].src.ssa->bit_size;
                  if (bs != 16 && bs != 32)
                     continue;
                  const float f = (float)nir_const_value_as_float(
                     cv[calu->src[side].swizzle[0]], bs);
                  if (!std::isfinite(f))
                     continue;
                  const nir_alu_src *xs = &calu->src[1 - side];
                  if (xs->src.ssa == sd && xs->swizzle[0] == chan)
                     return true;
               }
            }
            return false;
         };
         bool all_dom = true;
         for (unsigned c = 0; c < n; c++) {
            if (!dom_guard_non_nan(alu->src[idx].swizzle[c])) {
               all_dom = false;
               break;
            }
         }
         if (all_dom)
            return true;
         return false;
      };
      const bool non_nan = is_non_nan_src(0) && is_non_nan_src(1);
      Define(d, Binary16(alu->op == nir_op_fmin ? VecOp::Min : VecOp::Max,
                         AluSrc16(alu, 0, n), AluSrc16(alu, 1, n), n, non_nan));
      return true;
   }
   case nir_op_ffract: {
      Operand a = AluSrc16(alu, 0, n);
      Define(d, Binary16(VecOp::Frc, a, a, n));
      return true;
   }
   case nir_op_ffloor: {
      Operand a = AluSrc16(alu, 0, n);
      Operand zero;
      zero.reg = Reg::C(0);
      zero.swz = {Ch::Zero, Ch::Zero, Ch::Zero, Ch::Zero};
      zero.f16 = true;
      Operand neg_flr = Binary16(VecOp::Frc, zero, a, n);
      Operand pos_flr = neg_flr;
      pos_flr.mod = Mod::Neg;
      Operand res = Binary16(VecOp::Add, pos_flr, zero, n);
      Unref(neg_flr);
      Define(d, res);
      return true;
   }
   case nir_op_fceil: {
      Operand a = AluSrc16(alu, 0, n);
      Operand na = a;
      na.mod = Negated(na.mod);
      Operand zero;
      zero.reg = Reg::C(0);
      zero.swz = {Ch::Zero, Ch::Zero, Ch::Zero, Ch::Zero};
      zero.f16 = true;
      Define(d, Binary16(VecOp::Frc, zero, na, n));
      return true;
   }
   case nir_op_fsat: {
      Operand a = AluSrc16(alu, 0, n);
      Operand zero;
      zero.reg = Reg::C(0);
      zero.swz = {Ch::Zero, Ch::Zero, Ch::Zero, Ch::Zero};
      zero.f16 = true;
      Operand one;
      one.reg = Reg::C(0);
      one.swz = {Ch::One, Ch::One, Ch::One, Ch::One};
      one.f16 = true;
      Operand lo = Binary16(VecOp::Max, a, zero, n, false);
      Operand hi = Binary16(VecOp::Min, lo, one, n, false);
      Unref(lo);
      Define(d, hi);
      return true;
   }
   case nir_op_ftrunc: {
      /* 3-op branchless F16 trunc: -floor(|x|) clamped against x via max/min. */
      Operand a = AluSrc16(alu, 0, n);
      Operand abs_a = a;
      abs_a.mod = Mod::Abs;
      Operand zero;
      zero.reg = Reg::C(0);
      zero.swz = {Ch::Zero, Ch::Zero, Ch::Zero, Ch::Zero};
      zero.f16 = true;
      Operand neg_flr = Binary16(VecOp::Frc, zero, abs_a, n);
      Operand hi = Binary16(VecOp::Max, neg_flr, a, n, false);
      Operand pos_flr = neg_flr;
      pos_flr.mod = Mod::Neg;
      Operand res = Binary16(VecOp::Min, pos_flr, hi, n, false);
      Unref(neg_flr);
      Unref(hi);
      Define(d, res);
      return true;
   }
   case nir_op_fsign: {
      if (in_secondary)
         return false;
      Operand a = AluSrc16(alu, 0, n);
      Operand a32 = ToF32(a, n);
      const float zero[4] = {0, 0, 0, 0};
      Operand z = ConstVec(zero, n);
      Operand dst = Fresh(2);
      const uint8_t m16 = n > 2 ? 3 : 1;
      dst.f16 = true;
      dst.swz = XYZW;
      e.Vec16(VecOp::Add, {Pair(dst.reg, 0), m16}, {Reg::C(0), {Ch::Zero, Ch::Zero, Ch::Zero, Ch::Zero}},
              {Reg::C(0), XXXX});
      Cmp gt{}, lt{};
      gt.cond = Cond::Gt;
      gt.a = a32;
      gt.b = z;
      lt.cond = Cond::Lt;
      lt.a = a32;
      lt.b = z;
      CmpPrepare(gt);
      CmpPrepare(lt);
      for (unsigned l = 0; l < n; l++) {
         const uint8_t lm = static_cast<uint8_t>(1u << l);
         const uint8_t rm = l < 2 ? 1u : 2u;
         CmpTest(gt, 2, l);
         e.Vec16(VecOp::Add, {Pair(dst.reg, 0), rm}, {Reg::C(0), {Ch::One, Ch::One, Ch::One, Ch::One}},
                 {Reg::C(0), XXXX}, Pred::P2, false, lm);
         CmpTest(lt, 2, l);
         e.Vec16(VecOp::Add, {Pair(dst.reg, 0), rm},
                 {Reg::C(0), {Ch::One, Ch::One, Ch::One, Ch::One}, Mod::Neg},
                 {Reg::C(0), XXXX}, Pred::P2, false, lm);
      }
      Unref(a32);
      Define(d, dst);
      return true;
   }
   case nir_op_ffma: {
      Operand a = AluSrc16(alu, 0, n);
      Operand b = AluSrc16(alu, 1, n);
      Operand c = AluSrc16(alu, 2, n);
      auto norm_vec3_swz = [n](Operand &o) {
         if (n == 3 && o.swz[0] == Ch::X && o.swz[1] == Ch::Y && o.swz[2] == Ch::Z)
            o.swz = XYZW;
      };
      norm_vec3_swz(a);
      norm_vec3_swz(b);
      norm_vec3_swz(c);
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
      auto is_one_const = [n](const Operand &o) {
         if (!o.f16 || o.mod != Mod::None || o.reg.bank != Bank::Const)
            return false;
         for (unsigned k = 0; k < n; k++) {
            if (o.swz[k] != Ch::One)
               return false;
         }
         return true;
      };
      auto can_src12 = [&](const Operand &o) {
         if (is_one_const(o))
            return true;
         return o.f16 && o.mod == Mod::None &&
                o.reg.bank != Bank::Internal &&
                (o.reg.bank != Bank::Const || o.reg.n == 0) &&
                is_mad16_swz(o.swz, false);
      };
      auto mad16_src12 = [&](const Operand &o) -> Src {
         return is_one_const(o) ? Src{Reg::C(34), XXXX, Mod::None} : Direct16(o);
      };
      if (!can_src0(a) && can_src0(b))
         std::swap(a, b);
      if (can_src0(a) && can_src12(b) && can_src12(c)) {
         Operand r = Fresh(2);
         const uint8_t m16 = n > 2 ? 3 : 1;
         r.f16 = true;
         r.swz = XYZW;
         e.Mad16({Pair(r.reg, 0), m16}, Direct16(a), mad16_src12(b), mad16_src12(c));
         Define(d, r);
         return true;
      }
      Operand prod = Binary16(VecOp::Mul, a, b, n);
      Operand sum = Binary16(VecOp::Add, prod, c, n);
      Unref(prod);
      Define(d, sum);
      return true;
   }
   case nir_op_fdot2:
   case nir_op_fdot3:
   case nir_op_fdot4: {
      const unsigned dn = alu->op == nir_op_fdot2 ? 2u :
                          alu->op == nir_op_fdot3 ? 3u : 4u;
      if (dn == 4) {
         std::vector<Operand> tmps;
         Operand a = AluSrc16(alu, 0, 4);
         Operand b = AluSrc16(alu, 1, 4);
         if (!CanVec16Src2(b, 4) && CanVec16Src2(a, 4))
            std::swap(a, b);
         if (!a.f16) {
            a = ToF16(a, 4);
            if (a.quad >= 0)
               tmps.push_back(a);
         }
         const Src sb = Materialize16(b, 4, tmps);
         FlushWait();
         Operand r = Fresh(2);
         r.f16 = true;
         r.swz = XXXX;
         e.Vec16(VecOp::Dp, {Pair(r.reg, 0), 0x1}, Direct16(a), sb);
         for (Operand &t : tmps)
            Unref(t);
         Define(d, r);
         return true;
      }
      if (dn == 3) {
         /* Keep pure normalize() self-dots (single-use fdot3(v, v) feeding frsq) in F32:
          * gl_trex's 5 normalize() calls (incl. ts_normal & half_vector) all have a single
          * frsq use and flush <2^-14 to 0 -> Inf/NaN in F16, whereas gl_alu2's 16 light
          * fdot3(light_dir, light_dir) ops have 2 uses (attenuation ffma + frsq) and stay F16. */
         const bool is_self = alu->src[0].src.ssa == alu->src[1].src.ssa &&
                              alu->src[0].swizzle[0] == alu->src[1].swizzle[0] &&
                              alu->src[0].swizzle[1] == alu->src[1].swizzle[1] &&
                              alu->src[0].swizzle[2] == alu->src[1].swizzle[2];
         if (is_self && list_is_singular(&d->uses)) {
            bool feeds_frsq = false;
            nir_foreach_use(u, d) {
               nir_instr *ui = nir_src_use_instr(u);
               if (ui->type == nir_instr_type_alu &&
                   nir_instr_as_alu(ui)->op == nir_op_frsq) {
                  feeds_frsq = true;
                  break;
               }
            }
            if (feeds_frsq)
               return false;
         }
         Operand a = AluSrc16(alu, 0, 3);
         Operand b = AluSrc16(alu, 1, 3);
         /* Vec4Std[15] is {X, Y, Z, One}: put Zero in lane w of src1 and One in
          * lane w of src2 so lane w evaluates 0.0 * 1.0 = +0.0 (never reads b.w,
          * so 100% IEEE-safe even if b.w holds uninitialized NaN/Inf). */
         auto can_dot3_src2 = [](const Operand &o) {
            return o.f16 && o.mod == Mod::None && o.reg.bank != Bank::Const &&
                   o.swz[0] == Ch::X && o.swz[1] == Ch::Y && o.swz[2] == Ch::Z;
         };
         if (!can_dot3_src2(b) && can_dot3_src2(a))
            std::swap(a, b);
         if (can_dot3_src2(b)) {
            std::vector<Operand> tmps;
            if (!a.f16) {
               a = ToF16(a, 3);
               if (a.quad >= 0)
                  tmps.push_back(a);
            }
            a.swz[3] = Ch::Zero;
            b.swz[3] = Ch::One;
            FlushWait();
            Operand r = Fresh(2);
            r.f16 = true;
            r.swz = XXXX;
            e.Vec16(VecOp::Dp, {Pair(r.reg, 0), 0x1}, Direct16(a), Direct16(b));
            for (Operand &t : tmps)
               Unref(t);
            Define(d, r);
            return true;
         }
      }
      Operand a = AluSrc16(alu, 0, dn);
      Operand b = AluSrc16(alu, 1, dn);
      Operand prod = Binary16(VecOp::Mul, a, b, dn);
      Operand r = Fresh(2);
      r.f16 = true;
      r.swz = XXXX;
      if (dn == 2) {
         e.Vec16(VecOp::Add, {Pair(r.reg, 0), 1}, {Pair(prod.reg, 0), XXXX, Mod::None},
                 {Pair(prod.reg, 0), YYYY, Mod::None});
      } else {
         Operand t = Fresh(2);
         t.f16 = true;
         e.Vec16(VecOp::Add, {Pair(t.reg, 0), 1}, {Pair(prod.reg, 0), XXXX, Mod::None},
                 {Pair(prod.reg, 0), YYYY, Mod::None});
         e.Vec16(VecOp::Add, {Pair(r.reg, 0), 1}, {Pair(t.reg, 0), XXXX, Mod::None},
                 {Pair(prod.reg, 0), ZZZZ, Mod::None});
         Unref(t);
      }
      Unref(prod);
      Define(d, r);
      return true;
   }
   case nir_op_frsq: {
      /* Keep flog2/fexp2/frcp on proven F32 Comp: only VCOMP.RSQ on F16 was HW-verified on
       * SGX543, and gl_trex pow(0, specular_exponent) in F16 propagates NaN/black pixels.
       * Also keep frsq in F32 when its input is F32 so VPCK cannot flush tiny F32 dots to 0. */
      if (n != 1 || !V(alu->src[0].src.ssa).op.f16)
         return false;
      Operand s = AluSrc16(alu, 0, 1);
      if (!s.f16 || s.reg.bank == Bank::Const || s.reg.bank == Bank::Internal || IsConst(s.swz[0]))
         return false;
      const CompOp op = CompOp::Rsq;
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
         if (IsConst(c0) && IsConst(c1)) {
            if (c0 == c1) {
               static const uint8_t bank[] = {0, 2, 4, 12};
               e.MoveInternal({Pair(quad, h), 3}, {Reg::C(bank[static_cast<unsigned>(c0) - 4]), XXXX});
            } else {
               e.Vec(VecOp::Mul, {Pair(quad, h), 3}, {Reg::C(0), {c0, c1, c0, c1}}, ConstOne);
            }
            continue;
         }
      }
      if (m & 1)
         MoveLane(Pair(quad, h), 1, o, c, Pred::None);
      if (m & 2)
         MoveLane(Pair(quad, h), 2, o, c + 1, Pred::None);
   }
}

static bool
UniformSwizzleConst(const Operand &o, unsigned comps, uint8_t &bank)
{
   if (o.mod != Mod::None || !IsConst(o.swz[0]))
      return false;
   for (unsigned c = 1; c < comps; c++) {
      if (o.swz[c] != o.swz[0])
         return false;
   }
   static const uint8_t cbank[] = {0, 2, 4, 12}; /* 0, 1, 2, 0.5 at lane x */
   bank = cbank[static_cast<unsigned>(o.swz[0]) - 4];
   return true;
}

Operand
Tx::Binary(VecOp op, const Operand &a_in, const Operand &b_in, unsigned comps)
{
   Operand a = a_in, b = b_in;
   Operand d = Fresh(comps);
   uint8_t cbank = 0;
   const bool comm = op == VecOp::Add || op == VecOp::Mul ||
                     (key->gxp_mode && (op == VecOp::Min || op == VecOp::Max));

   if (UniformSwizzleConst(b, comps, cbank)) {
      e.Vec(op, {I2, 0xf}, Direct(a), {Reg::C(cbank), XXXX});
      Store(d.reg, static_cast<uint8_t>((1u << comps) - 1), I2);
      return d;
   }
   if (comm && UniformSwizzleConst(a, comps, cbank)) {
      e.Vec(op, {I2, 0xf}, Direct(b), {Reg::C(cbank), XXXX});
      Store(d.reg, static_cast<uint8_t>((1u << comps) - 1), I2);
      return d;
   }
   if (comm && b.mod != Mod::None && a.mod == Mod::None)
      std::swap(a, b);
   /* the second source through i1: it takes neither a free swizzle nor a
    * negation, and only the first reads the unified store four wide */
   const Src sb = Materialize(I1, b);

   e.Vec(op, {I2, 0xf}, Direct(a), sb);
   Store(d.reg, static_cast<uint8_t>((1u << comps) - 1), I2);
   return d;
}

static Cond
FlipCond(Cond c)
{
   switch (c) {
   case Cond::Lt: return Cond::Gt;
   case Cond::Le: return Cond::Ge;
   case Cond::Gt: return Cond::Lt;
   case Cond::Ge: return Cond::Le;
   default: return c;
   }
}

bool
Tx::CmpDirectFloat(const Cmp &c, unsigned lane, Src &s1, uint8_t &chan,
                   Src &s2, bool &s2_scalar, Cond &cond) const
{
   if (c.kind)
      return false;
   auto try_pair = [&](const Operand &a, const Operand &b, Cond cc) -> bool {
      if (a.mod != Mod::None && a.mod != Mod::Neg)
         return false;
      if (b.mod != Mod::None)
         return false;
      const Ch ca = a.swz[lane], cb = b.swz[lane];
      if (IsConst(ca) || a.reg.bank == Bank::Const || a.reg.bank == Bank::Internal)
         return false;
      const uint8_t al = static_cast<uint8_t>(static_cast<unsigned>(ca) & 1);
      s1 = {PairOf(a.reg, ca), XYZW, a.mod};
      chan = al;
      cond = cc;
      if (IsConst(cb)) {
         static const uint8_t cbank[] = {0, 2, 4, 12}; /* 0, 1, 2, 0.5 at lane x */
         s2 = {Reg::C(cbank[static_cast<unsigned>(cb) - 4]), XXXX};
         s2_scalar = true;
         return true;
      }
      if (b.reg.bank == Bank::Const || b.reg.bank == Bank::Internal)
         return false;
      const uint8_t bl = static_cast<uint8_t>(static_cast<unsigned>(cb) & 1);
      if (bl != 0 && bl != al)
         return false;
      s2 = {PairOf(b.reg, cb), XYZW};
      s2_scalar = (bl == 0);
      return true;
   };
   if (try_pair(c.a, c.b, c.cond))
      return true;
   if (try_pair(c.b, c.a, FlipCond(c.cond)))
      return true;
   return false;
}

/* A comparison's sources where its tests read them: a float one's in i0
 * and i1 unless all tested lanes can read unified-store registers directly,
 * an integer one's in their registers */
void
Tx::CmpPrepare(const Cmp &c)
{
   if (c.chain || c.kind)
      return;
   {
      Src s1, s2;
      uint8_t ch;
      bool sc;
      Cond cc;
      bool all_direct = true;
      for (unsigned l = 0; l < 4 && all_direct; l++)
         all_direct = CmpDirectFloat(c, l, s1, ch, s2, sc, cc);
      if (all_direct)
         return;
   }
   Materialize(I0, c.a);
   Materialize(I1, c.b);
}

/* The comparison of lane `lane` into predicate pred_n (CmpPrepare first) */
void
Tx::CmpTest(const Cmp &c, uint8_t pred_n, unsigned lane, Pred pred)
{
   auto emit_leaf = [&](Cond lc, const Operand &la, const Operand &lb, uint8_t lkind,
                        uint8_t pn, Pred lp, bool prepared) {
      Cmp leaf{};
      leaf.cond = lc;
      leaf.a = la;
      leaf.b = lb;
      leaf.kind = lkind;
      if (lkind) {
         IntTest(leaf, pn, lane, lp);
         return;
      }
      {
         Src s1, s2;
         uint8_t ch;
         bool sc;
         Cond cc;
         if (CmpDirectFloat(leaf, lane, s1, ch, s2, sc, cc)) {
            e.Test(cc, pn, s1, ch, s2, sc, lp);
            return;
         }
      }
      if (!prepared) {
         Materialize(I0, la);
         Materialize(I1, lb);
      }
      e.Test(lc, pn, {I0}, static_cast<uint8_t>(lane), {I1}, false, lp);
   };

   if (!c.chain) {
      emit_leaf(c.cond, c.a, c.b, c.kind, pred_n, pred, true);
      return;
   }
   if (c.chain == 1) {
      /* A && B && ... */
      if (pred == Pred::None) {
         const Pred p_pos = pred_n == 0 ? Pred::P0 : pred_n == 1 ? Pred::P1 : Pred::P2;
         emit_leaf(c.cond, c.a, c.b, c.kind, pred_n, Pred::None, false);
         for (unsigned k = 0; k < c.extra_count; k++)
            emit_leaf(c.extra[k].cond, c.extra[k].a, c.extra[k].b, c.extra[k].kind,
                      pred_n, p_pos, false);
         return;
      }
      if (pred == Pred::P1 && pred_n == 1) {
         emit_leaf(c.cond, c.a, c.b, c.kind, 1, Pred::P1, false);
         for (unsigned k = 0; k < c.extra_count; k++)
            emit_leaf(c.extra[k].cond, c.extra[k].a, c.extra[k].b, c.extra[k].kind,
                      1, Pred::P1, false);
         return;
      }
   }
   if (c.chain == 2 && pred == Pred::None && (pred_n == 0 || pred_n == 1)) {
      /* A || B || ... using !p0 / !p1 */
      const Pred p_neg = pred_n == 0 ? Pred::NotP0 : Pred::NotP1;
      emit_leaf(c.cond, c.a, c.b, c.kind, pred_n, Pred::None, false);
      for (unsigned k = 0; k < c.extra_count; k++)
         emit_leaf(c.extra[k].cond, c.extra[k].a, c.extra[k].b, c.extra[k].kind,
                   pred_n, p_neg, false);
      return;
   }
   /* Fallback for A || B || ... when pred_n == 2 (no !p2 predicate exists):
    * compute in p0 via !p0 and copy into p2. */
   if (pred_n == 2 && pred == Pred::None) {
      emit_leaf(c.cond, c.a, c.b, c.kind, 0, Pred::None, false);
      for (unsigned k = 0; k < c.extra_count; k++)
         emit_leaf(c.extra[k].cond, c.extra[k].a, c.extra[k].b, c.extra[k].kind,
                   0, Pred::NotP0, false);
      const Reg z = IntLit(0);
      e.Test(Cond::Ne, 2, {z}, 0, {z}, false, Pred::None, TestAlu::Xor);
      e.Test(Cond::Eq, 2, {z}, 0, {z}, false, Pred::P0, TestAlu::Xor);
      return;
   }
   /* Fallback for A || B || ... with outer Pred::P1 (pred_n != 2):
    * compute p2 = !A && !B && ..., then clear pred_n where p2 holds. */
   emit_leaf(Inverted(c.cond), c.a, c.b, c.kind, 2, Pred::None, false);
   for (unsigned k = 0; k < c.extra_count; k++)
      emit_leaf(Inverted(c.extra[k].cond), c.extra[k].a, c.extra[k].b, c.extra[k].kind,
                2, Pred::P2, false);
   const Reg z = IntLit(0);
   if (pred == Pred::None)
      e.Test(Cond::Eq, pred_n, {z}, 0, {z}, false, Pred::None, TestAlu::Xor);
   e.Test(Cond::Ne, pred_n, {z}, 0, {z}, false, Pred::P2, TestAlu::Xor);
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
   return Reg::Sa(static_cast<uint8_t>(SaScalarLiteral(v)));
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
         if ((l.words != 1 && l.words != 2) || l.bits[0] != c || l.bits[1] || !l.built)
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
   if (r.bank == Bank::Virtual || r.bank == Bank::Temp || r.bank == Bank::PrimAttr ||
       (in_secondary && r.bank == Bank::SecAttr))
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
Tx::IntTest(const Cmp &c, uint8_t pred_n, unsigned lane, Pred pred)
{
   std::vector<Operand> tmps;
   Reg a = IntReg(c.a, lane), b = IntReg(c.b, lane);
   Cond cond = c.cond;

   if (cond == Cond::Eq || cond == Cond::Ne) {
      e.Test(cond, pred_n, {a}, 0, {b}, false, pred, TestAlu::Xor);
      return;
   }
   if (c.kind == 1) {
      auto is_sa_zero = [&](Reg r) {
         return r.bank == Bank::SecAttr && r.n < sh->num_sa &&
                sh->sa[r.n].kind == SGX_SA_LITERAL && sh->sa[r.n].value == 0u;
      };
      if (is_sa_zero(b)) {
         e.Test(cond, pred_n, {a}, 0, {a}, false, pred, TestAlu::Or);
         return;
      }
      if (is_sa_zero(a)) {
         const Cond sc = cond == Cond::Lt ? Cond::Gt :
                         cond == Cond::Gt ? Cond::Lt :
                         cond == Cond::Le ? Cond::Ge : Cond::Le;
         e.Test(sc, pred_n, {b}, 0, {b}, false, pred, TestAlu::Or);
         return;
      }
   }
   if (key->gxp_fast_int) {
      if (c.kind == 1) {
         e.Test(cond, pred_n, {a}, 0, {b}, false, pred, TestAlu::ISub32);
         return;
      }
      if (c.kind == 2) {
         const Reg top = IntLit(0x80000000u);
         Operand fa = Fresh(1), fb = Fresh(1);
         e.Bitwise(BwOp::Xor, fa.reg, IOp::R(a), IOp::R(top));
         e.Bitwise(BwOp::Xor, fb.reg, IOp::R(b), IOp::R(top));
         e.Test(cond, pred_n, {fa.reg}, 0, {fb.reg}, false, pred, TestAlu::ISub32);
         Unref(fa);
         Unref(fb);
         return;
      }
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
   e.Test(cond, pred_n, {x.reg}, 0, {IntLit(0)}, false, pred, TestAlu::Or);
   Unref(d);
   Unref(x);
   Unref(y);
   for (Operand &t : tmps)
      Unref(t);
}

bool
Tx::FloatRange(nir_def *d, uint8_t comp, float &lo, float &hi, int depth) const
{
   if (depth > 8 || d->bit_size != 32 || comp >= d->num_components)
      return false;
   nir_instr *instr = nir_def_instr(d);
   if (instr->type == nir_instr_type_load_const) {
      const float v = nir_instr_as_load_const(instr)->value[comp].f32;
      if (!std::isfinite(v))
         return false;
      lo = hi = v;
      return true;
   }
   if (instr->type == nir_instr_type_tex) {
      const nir_tex_instr *t = nir_instr_as_tex(instr);
      const bool is_sample = t->op == nir_texop_tex || t->op == nir_texop_txb ||
                             t->op == nir_texop_txl || t->op == nir_texop_txd ||
                             t->op == nir_texop_txf;
      if (is_sample && nir_alu_type_get_base_type(t->dest_type) == nir_type_float &&
          t->texture_index < SGX_MAX_SAMPLERS &&
          (key->tex.tex_unorm & (1u << t->texture_index)) != 0) {
         lo = 0.0f;
         hi = 1.0f;
         return true;
      }
      return false;
   }
   if (instr->type == nir_instr_type_intrinsic) {
      const nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
      if (in->intrinsic == nir_intrinsic_load_input && key->stage == SGX_STAGE_VERTEX &&
          sgx_vs_hw_unpack_ok(key) && nir_src_is_const(in->src[0])) {
         const unsigned loc = static_cast<unsigned>(nir_intrinsic_base(in)) +
                              nir_src_as_uint(in->src[0]);
         if (loc < SGX_MAX_ATTRIBS) {
            const bool is_int8 = (key->vs.attrib_int8 & (1u << loc)) != 0;
            const bool is_int16 = (key->vs.attrib_int16 & (1u << loc)) != 0;
            const bool is_flt = (key->vs.attrib_float & (1u << loc)) != 0;
            const bool is_norm = (key->vs.attrib_norm & (1u << loc)) != 0;
            const bool is_half = (key->vs.attrib_half & (1u << loc)) != 0;
            const bool is_sgn = (key->vs.attrib_signed & (1u << loc)) != 0;
            if ((is_int8 || is_int16) && is_flt && !is_half) {
               const unsigned k = nir_intrinsic_component(in) + comp;
               if (k >= key->vs.attrib_components[loc]) {
                  lo = hi = (k == 3) ? 1.0f : 0.0f;
               } else if (is_norm) {
                  lo = is_sgn ? -1.0f : 0.0f;
                  hi = 1.0f;
               } else if (is_int8) {
                  lo = is_sgn ? -128.0f : 0.0f;
                  hi = is_sgn ? 127.0f : 255.0f;
               } else {
                  lo = is_sgn ? -32768.0f : 0.0f;
                  hi = is_sgn ? 32767.0f : 65535.0f;
               }
               return true;
            }
         }
      }
      return false;
   }
   if (instr->type != nir_instr_type_alu)
      return false;
   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   switch (alu->op) {
   case nir_op_mov:
      return FloatRange(alu->src[0].src.ssa, alu->src[0].swizzle[comp], lo, hi, depth + 1);
   case nir_op_vec2:
   case nir_op_vec3:
   case nir_op_vec4:
      if (comp < nir_op_infos[alu->op].num_inputs)
         return FloatRange(alu->src[comp].src.ssa, alu->src[comp].swizzle[0], lo, hi, depth + 1);
      return false;
   case nir_op_fsat:
      lo = 0.0f;
      hi = 1.0f;
      return true;
   case nir_op_fabs: {
      float alo, ahi;
      if (FloatRange(alu->src[0].src.ssa, alu->src[0].swizzle[comp], alo, ahi, depth + 1)) {
         lo = (alo <= 0.0f && ahi >= 0.0f) ? 0.0f : std::min(std::fabs(alo), std::fabs(ahi));
         hi = std::max(std::fabs(alo), std::fabs(ahi));
         return true;
      }
      return false;
   }
   case nir_op_fmin: {
      float alo, ahi, blo, bhi;
      if (FloatRange(alu->src[0].src.ssa, alu->src[0].swizzle[comp], alo, ahi, depth + 1) &&
          FloatRange(alu->src[1].src.ssa, alu->src[1].swizzle[comp], blo, bhi, depth + 1)) {
         lo = std::min(alo, blo);
         hi = std::min(ahi, bhi);
         return true;
      }
      return false;
   }
   case nir_op_fmax: {
      float alo, ahi, blo, bhi;
      if (FloatRange(alu->src[0].src.ssa, alu->src[0].swizzle[comp], alo, ahi, depth + 1) &&
          FloatRange(alu->src[1].src.ssa, alu->src[1].swizzle[comp], blo, bhi, depth + 1)) {
         lo = std::max(alo, blo);
         hi = std::max(ahi, bhi);
         return true;
      }
      return false;
   }
   case nir_op_fmul: {
      float alo, ahi, blo, bhi;
      if (FloatRange(alu->src[0].src.ssa, alu->src[0].swizzle[comp], alo, ahi, depth + 1) &&
          FloatRange(alu->src[1].src.ssa, alu->src[1].swizzle[comp], blo, bhi, depth + 1)) {
         const float p0 = alo * blo, p1 = alo * bhi, p2 = ahi * blo, p3 = ahi * bhi;
         lo = std::min({p0, p1, p2, p3});
         hi = std::max({p0, p1, p2, p3});
         return std::isfinite(lo) && std::isfinite(hi);
      }
      return false;
   }
   case nir_op_fadd: {
      float alo, ahi, blo, bhi;
      if (FloatRange(alu->src[0].src.ssa, alu->src[0].swizzle[comp], alo, ahi, depth + 1) &&
          FloatRange(alu->src[1].src.ssa, alu->src[1].swizzle[comp], blo, bhi, depth + 1)) {
         lo = alo + blo;
         hi = ahi + bhi;
         return std::isfinite(lo) && std::isfinite(hi);
      }
      return false;
   }
   case nir_op_ffma: {
      float alo, ahi, blo, bhi, clo, chi;
      if (FloatRange(alu->src[0].src.ssa, alu->src[0].swizzle[comp], alo, ahi, depth + 1) &&
          FloatRange(alu->src[1].src.ssa, alu->src[1].swizzle[comp], blo, bhi, depth + 1) &&
          FloatRange(alu->src[2].src.ssa, alu->src[2].swizzle[comp], clo, chi, depth + 1)) {
         const float p0 = alo * blo, p1 = alo * bhi, p2 = ahi * blo, p3 = ahi * bhi;
         lo = std::min({p0, p1, p2, p3}) + clo;
         hi = std::max({p0, p1, p2, p3}) + chi;
         return std::isfinite(lo) && std::isfinite(hi);
      }
      return false;
   }
   default:
      return false;
   }
}

/* True if lane `comp` of 32-bit float `d` is provably an exact integer within
 * [-32768, 65535], so round-to-nearest PackU16/PackS16 matches truncation. */
bool
Tx::IsExactIntFloat(nir_def *d, uint8_t comp, float &lo, float &hi, int depth) const
{
   if (depth > 8 || d->bit_size != 32 || comp >= d->num_components)
      return false;
   nir_instr *instr = nir_def_instr(d);
   if (instr->type == nir_instr_type_load_const) {
      const float v = nir_instr_as_load_const(instr)->value[comp].f32;
      if (!std::isfinite(v) || std::trunc(v) != v || v < -32768.0f || v > 65535.0f)
         return false;
      lo = hi = v;
      return true;
   }
   if (instr->type == nir_instr_type_intrinsic) {
      const nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
      if (in->intrinsic == nir_intrinsic_load_input && key->stage == SGX_STAGE_VERTEX &&
          sgx_vs_hw_unpack_ok(key) && nir_src_is_const(in->src[0])) {
         const unsigned loc = static_cast<unsigned>(nir_intrinsic_base(in)) +
                              nir_src_as_uint(in->src[0]);
         if (loc < SGX_MAX_ATTRIBS) {
            const bool is_int8 = (key->vs.attrib_int8 & (1u << loc)) != 0;
            const bool is_int16 = (key->vs.attrib_int16 & (1u << loc)) != 0;
            const bool is_flt = (key->vs.attrib_float & (1u << loc)) != 0;
            const bool is_norm = (key->vs.attrib_norm & (1u << loc)) != 0;
            const bool is_half = (key->vs.attrib_half & (1u << loc)) != 0;
            const bool is_sgn = (key->vs.attrib_signed & (1u << loc)) != 0;
            if ((is_int8 || is_int16) && is_flt && !is_norm && !is_half) {
               const unsigned k = nir_intrinsic_component(in) + comp;
               if (k >= key->vs.attrib_components[loc]) {
                  lo = hi = (k == 3) ? 1.0f : 0.0f;
               } else if (is_int8) {
                  lo = is_sgn ? -128.0f : 0.0f;
                  hi = is_sgn ? 127.0f : 255.0f;
               } else {
                  lo = is_sgn ? -32768.0f : 0.0f;
                  hi = is_sgn ? 32767.0f : 65535.0f;
               }
               return true;
            }
         }
      }
      return false;
   }
   if (instr->type != nir_instr_type_alu)
      return false;
   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   switch (alu->op) {
   case nir_op_mov:
      return IsExactIntFloat(alu->src[0].src.ssa, alu->src[0].swizzle[comp], lo, hi, depth + 1);
   case nir_op_vec2:
   case nir_op_vec3:
   case nir_op_vec4:
      if (comp < nir_op_infos[alu->op].num_inputs)
         return IsExactIntFloat(alu->src[comp].src.ssa, alu->src[comp].swizzle[0], lo, hi,
                                depth + 1);
      return false;
   default:
      return false;
   }
}

/* True if every use of scalar 32-bit integer `d` only observes its low 16 bits (e.g. GXP
 * UniformLoad MadI32, iand with <=0xffff, or lo16-only chains feeding narrow UnpackInt). */
bool
Tx::Lo16OnlyUses(nir_def *d, int depth) const
{
   if (depth > 4 || d->num_components != 1 || d->bit_size != 32)
      return false;
   bool any = false;
   nir_foreach_use_including_if(src, d) {
      any = true;
      if (nir_src_is_if(src))
         return false;
      nir_instr *u = nir_src_use_instr(src);
      if (u->type == nir_instr_type_intrinsic) {
         const nir_intrinsic_instr *in = nir_instr_as_intrinsic(u);
         if (in->intrinsic == nir_intrinsic_load_uniform && src == &in->src[0] &&
             key->gxp_mode &&
             static_cast<unsigned>(nir_intrinsic_base(in)) * 4u <= 127u &&
             nir_intrinsic_range(in) <= 256u)
            continue;
         return false;
      }
      if (u->type != nir_instr_type_alu)
         return false;
      const nir_alu_instr *alu = nir_instr_as_alu(u);
      if (alu->def.num_components != 1)
         return false;
      switch (alu->op) {
      case nir_op_iand: {
         bool masked16 = false;
         for (unsigned k = 0; k < 2; k++) {
            if (nir_src_is_const(alu->src[k].src) && nir_src_as_uint(alu->src[k].src) <= 0xffffu)
               masked16 = true;
         }
         if (masked16 || Lo16OnlyUses(&const_cast<nir_alu_instr *>(alu)->def, depth + 1))
            continue;
         return false;
      }
      case nir_op_ior:
      case nir_op_ixor:
      case nir_op_iadd:
      case nir_op_isub:
      case nir_op_imul:
         if (Lo16OnlyUses(&const_cast<nir_alu_instr *>(alu)->def, depth + 1))
            continue;
         return false;
      case nir_op_ishl:
         if (src == &alu->src[0].src && nir_src_is_const(alu->src[1].src) &&
             Lo16OnlyUses(&const_cast<nir_alu_instr *>(alu)->def, depth + 1))
            continue;
         return false;
      case nir_op_u2f32:
      case nir_op_u2f16:
         if (IsSmallInt16(alu->src[0].src.ssa, false))
            continue;
         return false;
      case nir_op_i2f32:
      case nir_op_i2f16:
         if (IsSmallInt16(alu->src[0].src.ssa, true) || IsSmallInt16(alu->src[0].src.ssa, false))
            continue;
         return false;
      default:
         return false;
      }
   }
   return any;
}

bool
Tx::IntRange(nir_def *d, int64_t &lo, int64_t &hi, int depth, const nir_def *skip_reg) const
{
   if (depth > 8)
      return false;
   nir_instr *instr = nir_def_instr(d);
   if (instr->type == nir_instr_type_phi) {
      nir_phi_instr *phi = nir_instr_as_phi(instr);
      if (d == skip_reg || depth > 5 || d->num_components != 1)
         return false;
      int64_t rlo = INT64_MAX, rhi = INT64_MIN;
      bool any = false;
      nir_foreach_phi_src(psrc, phi) {
         nir_def *val = psrc->src.ssa;
         if (val == d || val->num_components != 1 ||
             nir_def_instr(val)->type == nir_instr_type_undef)
            continue;
         nir_instr *vi = nir_def_instr(val);
         if (vi->type == nir_instr_type_alu && nir_instr_as_alu(vi)->op == nir_op_bcsel) {
            nir_alu_instr *sel = nir_instr_as_alu(vi);
            nir_def *s1 = sel->src[1].src.ssa;
            nir_def *s2 = sel->src[2].src.ssa;
            if (sel->src[1].swizzle[0] != 0 || sel->src[2].swizzle[0] != 0 ||
                s1->num_components != 1 || s2->num_components != 1)
               return false;
            if (s1 == d && s2 == d)
               continue;
            if (s1 == d || s2 == d) {
               int64_t slo, shi;
               if (!IntRange(s1 == d ? s2 : s1, slo, shi, depth + 2, d))
                  return false;
               rlo = std::min(rlo, slo);
               rhi = std::max(rhi, shi);
               any = true;
               continue;
            }
         }
         int64_t slo, shi;
         if (!IntRange(val, slo, shi, depth + 2, d))
            return false;
         rlo = std::min(rlo, slo);
         rhi = std::max(rhi, shi);
         any = true;
      }
      if (any) {
         lo = rlo;
         hi = rhi;
         return true;
      }
      return false;
   }
   if (instr->type == nir_instr_type_intrinsic) {
      const nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
      if (in->intrinsic == nir_intrinsic_load_reg && d->num_components == 1) {
         nir_def *reg = in->src[0].ssa;
         nir_intrinsic_instr *decl = nir_instr_as_intrinsic(nir_def_instr(reg));
         if (reg == skip_reg || depth > 5 || nir_intrinsic_num_components(decl) != 1)
            return false;
         auto is_self_load = [reg](nir_def *x) {
            nir_instr *xi = nir_def_instr(x);
            return xi->type == nir_instr_type_intrinsic &&
                   nir_instr_as_intrinsic(xi)->intrinsic == nir_intrinsic_load_reg &&
                   nir_instr_as_intrinsic(xi)->src[0].ssa == reg;
         };
         int64_t rlo = INT64_MAX, rhi = INT64_MIN;
         bool any = false;
         nir_foreach_use_including_if(usrc, reg) {
            if (nir_src_is_if(usrc))
               return false;
            nir_instr *ui = nir_src_use_instr(usrc);
            if (ui->type != nir_instr_type_intrinsic)
               return false;
            nir_intrinsic_instr *uin = nir_instr_as_intrinsic(ui);
            if (uin->intrinsic == nir_intrinsic_load_reg)
               continue;
            if (uin->intrinsic != nir_intrinsic_store_reg || usrc != &uin->src[1] ||
                (nir_intrinsic_write_mask(uin) & 1u) == 0)
               return false;
            nir_def *val = uin->src[0].ssa;
            if (val->num_components != 1)
               return false;
            if (is_self_load(val))
               continue;
            nir_instr *vi = nir_def_instr(val);
            if (vi->type == nir_instr_type_alu && nir_instr_as_alu(vi)->op == nir_op_bcsel) {
               nir_alu_instr *sel = nir_instr_as_alu(vi);
               nir_def *s1 = sel->src[1].src.ssa;
               nir_def *s2 = sel->src[2].src.ssa;
               if (sel->src[1].swizzle[0] != 0 || sel->src[2].swizzle[0] != 0 ||
                   s1->num_components != 1 || s2->num_components != 1)
                  return false;
               const bool self1 = is_self_load(s1);
               const bool self2 = is_self_load(s2);
               if (self1 && self2)
                  continue;
               if (self1 || self2) {
                  int64_t slo, shi;
                  if (!IntRange(self1 ? s2 : s1, slo, shi, depth + 2, reg))
                     return false;
                  rlo = std::min(rlo, slo);
                  rhi = std::max(rhi, shi);
                  any = true;
                  continue;
               }
            }
            int64_t slo, shi;
            if (!IntRange(val, slo, shi, depth + 2, reg))
               return false;
            rlo = std::min(rlo, slo);
            rhi = std::max(rhi, shi);
            any = true;
         }
         if (any) {
            lo = rlo;
            hi = rhi;
            return true;
         }
      }
      return false;
   }
   if (instr->type == nir_instr_type_load_const) {
      const nir_load_const_instr *lc = nir_instr_as_load_const(instr);
      int64_t mn = INT64_MAX, mx = INT64_MIN;
      for (unsigned c = 0; c < d->num_components; c++) {
         int64_t v;
         if (d->bit_size == 16) {
            const uint16_t u = lc->value[c].u16;
            if (u & 0x8000u)
               return false;
            v = static_cast<int64_t>(u);
         } else {
            v = static_cast<int64_t>(static_cast<int32_t>(lc->value[c].u32));
         }
         mn = std::min(mn, v);
         mx = std::max(mx, v);
      }
      lo = mn;
      hi = mx;
      return true;
   }
   if (instr->type == nir_instr_type_tex) {
      const nir_tex_instr *tex = nir_instr_as_tex(instr);
      if (tex->texture_index < SGX_MAX_SAMPLERS &&
          key->tex.tex_kind[tex->texture_index] == SGX_TEX_RAW_U8X4) {
         lo = 0;
         hi = 255;
         return true;
      }
      return false;
   }
   if (instr->type != nir_instr_type_alu)
      return false;
   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   switch (alu->op) {
   case nir_op_mov:
      return IntRange(alu->src[0].src.ssa, lo, hi, depth + 1);
   case nir_op_b2i32:
   case nir_op_b2i16:
      lo = 0;
      hi = 1;
      return true;
   case nir_op_f2i32:
   case nir_op_f2i16: {
      nir_def *td = nullptr;
      uint8_t tc = 0;
      if (MatchPackU8Scale(alu, td, tc)) {
         lo = 0;
         hi = 255;
         return true;
      }
      int64_t rlo = 32767, rhi = -32768;
      bool all_ok = true;
      for (unsigned c = 0; c < d->num_components; c++) {
         float flo, fhi;
         if (!FloatRange(alu->src[0].src.ssa, alu->src[0].swizzle[c], flo, fhi, 0) ||
             !std::isfinite(flo) || !std::isfinite(fhi)) {
            all_ok = false;
            break;
         }
         if (!key->gxp_fast_int && alu->op == nir_op_f2i32 &&
             (flo < -32768.0f || fhi > 32767.0f)) {
            all_ok = false;
            break;
         }
         const float clo = std::clamp(std::trunc(flo), -32768.0f, 32767.0f);
         const float chi = std::clamp(std::trunc(fhi), -32768.0f, 32767.0f);
         rlo = std::min(rlo, static_cast<int64_t>(clo));
         rhi = std::max(rhi, static_cast<int64_t>(chi));
      }
      if (all_ok) {
         lo = rlo;
         hi = rhi;
         return true;
      }
      if (!key->gxp_fast_int && alu->op == nir_op_f2i32)
         return false;
      lo = -32768;
      hi = 32767;
      return true;
   }
   case nir_op_f2u32:
   case nir_op_f2u16: {
      nir_def *td = nullptr;
      uint8_t tc = 0;
      if (MatchPackU8Scale(alu, td, tc)) {
         lo = 0;
         hi = 255;
         return true;
      }
      int64_t rlo = 65535, rhi = 0;
      bool all_ok = true;
      for (unsigned c = 0; c < d->num_components; c++) {
         float flo, fhi;
         if (!FloatRange(alu->src[0].src.ssa, alu->src[0].swizzle[c], flo, fhi, 0) ||
             !std::isfinite(flo) || !std::isfinite(fhi)) {
            all_ok = false;
            break;
         }
         if (!key->gxp_fast_int && alu->op == nir_op_f2u32 &&
             (flo < 0.0f || fhi > 65535.0f)) {
            all_ok = false;
            break;
         }
         const float clo = std::clamp(std::trunc(std::max(0.0f, flo)), 0.0f, 65535.0f);
         const float chi = std::clamp(std::trunc(std::max(0.0f, fhi)), 0.0f, 65535.0f);
         rlo = std::min(rlo, static_cast<int64_t>(clo));
         rhi = std::max(rhi, static_cast<int64_t>(chi));
      }
      if (all_ok) {
         lo = rlo;
         hi = rhi;
         return true;
      }
      if (!key->gxp_fast_int && alu->op == nir_op_f2u32)
         return false;
      lo = 0;
      hi = 65535;
      return true;
   }
   case nir_op_u2u32:
      if (alu->src[0].src.ssa->bit_size <= 16) {
         lo = 0;
         hi = 65535;
         return true;
      }
      return IntRange(alu->src[0].src.ssa, lo, hi, depth + 1);
   case nir_op_i2i32:
      if (alu->src[0].src.ssa->bit_size <= 16) {
         lo = -32768;
         hi = 32767;
         return true;
      }
      return IntRange(alu->src[0].src.ssa, lo, hi, depth + 1);
   case nir_op_iand: {
      int64_t best_hi = INT64_MAX;
      bool bounded = false;
      for (unsigned i = 0; i < 2; i++) {
         if (nir_src_is_const(alu->src[i].src)) {
            uint32_t m = 0;
            for (unsigned c = 0; c < d->num_components; c++)
               m = std::max(m, static_cast<uint32_t>(
                                  nir_src_comp_as_uint(alu->src[i].src, alu->src[i].swizzle[c])));
            if (m <= 0x7fffffffu) {
               best_hi = std::min<int64_t>(best_hi, m);
               bounded = true;
            }
         }
         int64_t slo, shi;
         if (IntRange(alu->src[i].src.ssa, slo, shi, depth + 1) && slo >= 0) {
            best_hi = std::min(best_hi, shi);
            bounded = true;
         }
      }
      if (bounded) {
         lo = 0;
         hi = best_hi;
         return true;
      }
      return false;
   }
   case nir_op_ushr:
      if (nir_src_is_const(alu->src[1].src)) {
         const unsigned sh =
            static_cast<unsigned>(nir_src_comp_as_uint(alu->src[1].src, alu->src[1].swizzle[0])) & 31u;
         bool uniform_sh = true;
         for (unsigned c = 1; c < d->num_components; c++) {
            const unsigned csh =
               static_cast<unsigned>(nir_src_comp_as_uint(alu->src[1].src, alu->src[1].swizzle[c])) & 31u;
            if (csh != sh) {
               uniform_sh = false;
               break;
            }
         }
         if (!uniform_sh)
            return false;
         int64_t alo, ahi;
         if (IntRange(alu->src[0].src.ssa, alo, ahi, depth + 1) && alo >= 0) {
            lo = alo >> sh;
            hi = ahi >> sh;
            return true;
         }
         if (sh >= 1) {
            lo = 0;
            hi = static_cast<int64_t>(0xffffffffu >> sh);
            return true;
         }
      }
      return false;
   case nir_op_ishr:
      if (nir_src_is_const(alu->src[1].src)) {
         const unsigned sh =
            static_cast<unsigned>(nir_src_comp_as_uint(alu->src[1].src, alu->src[1].swizzle[0])) & 31u;
         bool uniform_sh = true;
         for (unsigned c = 1; c < d->num_components; c++) {
            const unsigned csh =
               static_cast<unsigned>(nir_src_comp_as_uint(alu->src[1].src, alu->src[1].swizzle[c])) & 31u;
            if (csh != sh) {
               uniform_sh = false;
               break;
            }
         }
         if (!uniform_sh)
            return false;
         int64_t alo, ahi;
         if (IntRange(alu->src[0].src.ssa, alo, ahi, depth + 1)) {
            lo = alo >> sh;
            hi = ahi >> sh;
            return true;
         }
         if (sh >= 1) {
            lo = static_cast<int64_t>(INT32_MIN) >> sh;
            hi = static_cast<int64_t>(INT32_MAX) >> sh;
            return true;
         }
      }
      return false;
   case nir_op_ishl:
      if (nir_src_is_const(alu->src[1].src)) {
         const unsigned sh =
            static_cast<unsigned>(nir_src_comp_as_uint(alu->src[1].src, alu->src[1].swizzle[0])) & 31u;
         bool uniform_sh = true;
         for (unsigned c = 1; c < d->num_components; c++) {
            const unsigned csh =
               static_cast<unsigned>(nir_src_comp_as_uint(alu->src[1].src, alu->src[1].swizzle[c])) & 31u;
            if (csh != sh) {
               uniform_sh = false;
               break;
            }
         }
         if (!uniform_sh)
            return false;
         int64_t alo, ahi;
         if (sh < 31 && IntRange(alu->src[0].src.ssa, alo, ahi, depth + 1) &&
             alo >= INT32_MIN && ahi <= INT32_MAX) {
            const int64_t scale = int64_t{1} << sh;
            const int64_t nlo = alo * scale;
            const int64_t nhi = ahi * scale;
            if (nlo >= INT32_MIN && nhi <= INT32_MAX) {
               lo = nlo;
               hi = nhi;
               return true;
            }
         }
      }
      return false;
   case nir_op_iadd: {
      int64_t alo, ahi, blo, bhi;
      if (IntRange(alu->src[0].src.ssa, alo, ahi, depth + 1) &&
          IntRange(alu->src[1].src.ssa, blo, bhi, depth + 1)) {
         const int64_t nlo = alo + blo, nhi = ahi + bhi;
         if (nlo >= INT32_MIN && nhi <= INT32_MAX) {
            lo = nlo;
            hi = nhi;
            return true;
         }
      }
      return false;
   }
   case nir_op_isub: {
      int64_t alo, ahi, blo, bhi;
      if (IntRange(alu->src[0].src.ssa, alo, ahi, depth + 1) &&
          IntRange(alu->src[1].src.ssa, blo, bhi, depth + 1)) {
         const int64_t nlo = alo - bhi, nhi = ahi - blo;
         if (nlo >= INT32_MIN && nhi <= INT32_MAX) {
            lo = nlo;
            hi = nhi;
            return true;
         }
      }
      return false;
   }
   case nir_op_imul: {
      int64_t alo, ahi, blo, bhi;
      if (IntRange(alu->src[0].src.ssa, alo, ahi, depth + 1) &&
          IntRange(alu->src[1].src.ssa, blo, bhi, depth + 1)) {
         if (std::abs(alo) <= 0x1000000 && std::abs(ahi) <= 0x1000000 &&
             std::abs(blo) <= 0x1000000 && std::abs(bhi) <= 0x1000000) {
            const int64_t p0 = alo * blo, p1 = alo * bhi, p2 = ahi * blo, p3 = ahi * bhi;
            const int64_t nlo = std::min({p0, p1, p2, p3});
            const int64_t nhi = std::max({p0, p1, p2, p3});
            if (nlo >= INT32_MIN && nhi <= INT32_MAX) {
               lo = nlo;
               hi = nhi;
               return true;
            }
         }
      }
      return false;
   }
   case nir_op_ior:
   case nir_op_ixor: {
      int64_t alo, ahi, blo, bhi;
      if (IntRange(alu->src[0].src.ssa, alo, ahi, depth + 1) &&
          IntRange(alu->src[1].src.ssa, blo, bhi, depth + 1) &&
          alo >= 0 && blo >= 0) {
         const uint64_t u = static_cast<uint64_t>(ahi) | static_cast<uint64_t>(bhi);
         const uint64_t mask = u ? ((1ull << (64 - __builtin_clzll(u))) - 1ull) : 0ull;
         if (mask <= INT32_MAX) {
            lo = 0;
            hi = static_cast<int64_t>(mask);
            return true;
         }
      }
      return false;
   }
   case nir_op_bcsel: {
      int64_t alo, ahi, blo, bhi;
      if (IntRange(alu->src[1].src.ssa, alo, ahi, depth + 1) &&
          IntRange(alu->src[2].src.ssa, blo, bhi, depth + 1)) {
         lo = std::min(alo, blo);
         hi = std::max(ahi, bhi);
         return true;
      }
      return false;
   }
   case nir_op_imin: {
      int64_t alo, ahi, blo, bhi;
      if (IntRange(alu->src[0].src.ssa, alo, ahi, depth + 1) &&
          IntRange(alu->src[1].src.ssa, blo, bhi, depth + 1)) {
         lo = std::min(alo, blo);
         hi = std::min(ahi, bhi);
         return true;
      }
      return false;
   }
   case nir_op_imax: {
      int64_t alo, ahi, blo, bhi;
      if (IntRange(alu->src[0].src.ssa, alo, ahi, depth + 1) &&
          IntRange(alu->src[1].src.ssa, blo, bhi, depth + 1)) {
         lo = std::max(alo, blo);
         hi = std::max(ahi, bhi);
         return true;
      }
      return false;
   }
   case nir_op_umin: {
      int64_t alo, ahi, blo, bhi;
      if (IntRange(alu->src[0].src.ssa, alo, ahi, depth + 1) &&
          IntRange(alu->src[1].src.ssa, blo, bhi, depth + 1) &&
          alo >= 0 && blo >= 0) {
         lo = std::min(alo, blo);
         hi = std::min(ahi, bhi);
         return true;
      }
      return false;
   }
   case nir_op_umax: {
      int64_t alo, ahi, blo, bhi;
      if (IntRange(alu->src[0].src.ssa, alo, ahi, depth + 1) &&
          IntRange(alu->src[1].src.ssa, blo, bhi, depth + 1) &&
          alo >= 0 && blo >= 0) {
         lo = std::max(alo, blo);
         hi = std::max(ahi, bhi);
         return true;
      }
      return false;
   }
   default:
      return false;
   }
}

bool
Tx::MatchPackU8Scale(const nir_alu_instr *alu, nir_def *&out_def, uint8_t &out_comp) const
{
   if (!key->gxp_fast_int || alu->def.num_components != 1 || alu->def.bit_size != 32)
      return false;
   if (alu->op != nir_op_f2u32 && alu->op != nir_op_f2i32)
      return false;

   auto is_const_f = [](const nir_alu_src &s, uint8_t lane, float target) {
      nir_const_value *cv = nir_src_as_const_value(s.src);
      if (!cv || s.src.ssa->bit_size != 32)
         return false;
      return cv[s.swizzle[lane]].f32 == target;
   };
   auto is_norm_tex = [&](nir_def *d) {
      nir_instr *i = nir_def_instr(d);
      if (i->type != nir_instr_type_tex)
         return false;
      const nir_tex_instr *t = nir_instr_as_tex(i);
      return t->texture_index < SGX_MAX_SAMPLERS &&
             key->tex.tex_kind[t->texture_index] <= SGX_TEX_WIDE;
   };

   const uint8_t l0 = alu->src[0].swizzle[0];
   nir_instr *si = nir_def_instr(alu->src[0].src.ssa);
   if (si->type != nir_instr_type_alu)
      return false;
   const nir_alu_instr *s = nir_instr_as_alu(si);

   nir_def *cand = nullptr;
   uint8_t ccomp = 0;
   if (s->op == nir_op_ffma && is_const_f(s->src[2], l0, 0.5f)) {
      if (is_const_f(s->src[1], l0, 255.0f)) {
         cand = s->src[0].src.ssa;
         ccomp = s->src[0].swizzle[l0];
      } else if (is_const_f(s->src[0], l0, 255.0f)) {
         cand = s->src[1].src.ssa;
         ccomp = s->src[1].swizzle[l0];
      }
   } else if (s->op == nir_op_fmul) {
      if (is_const_f(s->src[1], l0, 255.0f)) {
         cand = s->src[0].src.ssa;
         ccomp = s->src[0].swizzle[l0];
      } else if (is_const_f(s->src[0], l0, 255.0f)) {
         cand = s->src[1].src.ssa;
         ccomp = s->src[1].swizzle[l0];
      }
   }
   if (!cand || !is_norm_tex(cand))
      return false;
   out_def = cand;
   out_comp = ccomp;
   return true;
}

bool
Tx::CanAliasLoadReg(nir_intrinsic_instr *in) const
{
   nir_def *reg = in->src[0].ssa;
   nir_intrinsic_instr *decl = nir_instr_as_intrinsic(nir_def_instr(reg));
   if (in->def.num_components != nir_intrinsic_num_components(decl))
      return false;
   nir_block *blk = in->instr.block;
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   const bool is_last_blk = (blk == nir_impl_last_block(impl));

   std::unordered_map<nir_instr *, unsigned> pos;
   unsigned idx = 0, my_pos = 0, store_pos = UINT_MAX;
   bool seen_self = false;
   nir_foreach_instr(inst, blk) {
      pos[inst] = idx;
      if (inst == &in->instr) {
         my_pos = idx;
         seen_self = true;
      } else if (seen_self && store_pos == UINT_MAX &&
                 inst->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *ii = nir_instr_as_intrinsic(inst);
         if (ii->intrinsic == nir_intrinsic_store_reg && ii->src[1].ssa == reg)
            store_pos = idx;
      }
      idx++;
   }

   std::vector<nir_def *> work = {&in->def};
   std::unordered_set<nir_def *> visited = {&in->def};
   while (!work.empty()) {
      nir_def *cur = work.back();
      work.pop_back();
      nir_foreach_use_including_if(src, cur) {
         if (nir_src_is_if(src)) {
            if (store_pos != UINT_MAX ||
                nir_block_get_following_if(blk) != nir_src_use_if(src))
               return false;
            continue;
         }
         nir_instr *u = nir_src_use_instr(src);
         auto it = pos.find(u);
         if (it == pos.end() || it->second >= store_pos || it->second <= my_pos)
            return false;
         if (u->type == nir_instr_type_intrinsic) {
            nir_intrinsic_op iop = nir_instr_as_intrinsic(u)->intrinsic;
            if (iop == nir_intrinsic_terminate_if || iop == nir_intrinsic_demote_if)
               return false;
            if (iop == nir_intrinsic_store_output && !(is_last_blk && store_pos == UINT_MAX))
               return false;
         } else if (u->type == nir_instr_type_alu) {
            nir_alu_instr *au = nir_instr_as_alu(u);
            const bool may_alias =
               au->def.bit_size == 1 || au->op == nir_op_mov || au->op == nir_op_fneg ||
               au->op == nir_op_fabs || au->op == nir_op_b2f32 || au->op == nir_op_vec2 ||
               au->op == nir_op_vec3 || au->op == nir_op_vec4 || au->op == nir_op_i2i32;
            if (may_alias && visited.insert(&au->def).second)
               work.push_back(&au->def);
         }
      }
   }
   return true;
}

bool
Tx::IsNonNeg31(nir_def *d) const
{
   if (d->bit_size <= 16)
      return true;
   int64_t lo, hi;
   return IntRange(d, lo, hi) && lo >= 0 && hi <= 0x7fffffff;
}

bool
Tx::IsSmallInt16(nir_def *d, bool is_signed) const
{
   if (d->bit_size <= 16)
      return true;
   int64_t lo, hi;
   if (!IntRange(d, lo, hi))
      return false;
   return is_signed ? (lo >= -32768 && hi <= 32767) : (lo >= 0 && hi <= 65535);
}

/* Integers to floats: each lane's halves (VPCK from U16 and S16) as
 * hi x 65536 + lo, which rounds once; or 1-instruction UnpackInt when
 * guaranteed to fit in 16 bits. */
Operand
Tx::IntToFloat(const Operand &o, unsigned comps, bool is_signed, bool narrow16)
{
   const float k = 65536.0f;
   Operand r = Fresh(comps);

   for (unsigned l = 0; l < comps; l++) {
      const Reg x = IntReg(o, l);
      const Reg pair{x.bank, static_cast<uint16_t>(x.n & ~1u)};
      const uint8_t sel = static_cast<uint8_t>((x.n & 1) << 1);

      FlushWait();
      if (narrow16) {
         const Reg dst{r.reg.bank, static_cast<uint16_t>(r.reg.n + l)};
         e.UnpackInt(dst, pair, sel, is_signed ? 4 : 3);
         continue;
      }
      Operand lo = Fresh(1), hi = Fresh(1), t, f;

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
 * with m = x >> 31 arithmetically. In fast-int / 16-bit mode, uses
 * hardware PackS16/PackU16 + sign/zero extension (2-3 instructions).
 */
Operand
Tx::FloatToInt(const Operand &o, unsigned comps, bool is_signed, bool narrow16)
{
   const float inv = 1.0f / 65536.0f, k = 65536.0f;
   Operand r = Fresh(comps);

   if (narrow16 || key->gxp_fast_int) {
      Operand src = InRegisters(o, comps);
      FlushWait();
      for (unsigned l = 0; l < comps; l++) {
         const Reg dst{r.reg.bank, static_cast<uint16_t>(r.reg.n + l)};
         const Ch ch = src.swz[l];
         const Reg spair = PairOf(src.reg, ch);
         const uint8_t comp = static_cast<uint8_t>(static_cast<unsigned>(ch) & 1);
         if (is_signed) {
            e.PackS16(dst, spair, comp);
            e.Bitwise(BwOp::Shl, dst, IOp::R(dst), IOp::Imm(16));
            e.Bitwise(BwOp::Asr, dst, IOp::R(dst), IOp::Imm(16));
         } else {
            e.PackU16(dst, spair, comp);
            e.Bitwise(BwOp::And, dst, IOp::R(dst), IOp::R(IntLit(0xffffu)));
         }
      }
      Unref(src);
      return r;
   }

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
         const bool uns = (op == nir_op_ult || op == nir_op_uge) &&
                          !(key->gxp_fast_int &&
                            IsNonNeg31(alu->src[0].src.ssa) &&
                            IsNonNeg31(alu->src[1].src.ssa));
         DefineCmp(&alu->def,
                   op == nir_op_ilt || op == nir_op_ult ? Cond::Lt :
                   op == nir_op_ige || op == nir_op_uge ? Cond::Ge :
                   op == nir_op_ieq ? Cond::Eq : Cond::Ne,
                   sa, sb, uns ? 2 : 1);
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
      bool is_signed = op == nir_op_i2f16;
      bool small = sbits == 16;
      if (!small) {
         if (IsSmallInt16(alu->src[0].src.ssa, is_signed)) {
            small = true;
         } else if (is_signed && IsSmallInt16(alu->src[0].src.ssa, false)) {
            small = true;
            is_signed = false;
         }
      }
      Operand f = IntToFloat(AluSrc(alu, 0, n), n, is_signed, small);
      Operand h = ToF16(f, n);
      Unref(f);
      Define(&alu->def, h);
      return true;
   }
   case nir_op_f2i16:
   case nir_op_f2u16:
      Define(&alu->def, FloatToInt(AluSrc(alu, 0, n), n, op == nir_op_f2i16, true));
      return true;
   case nir_op_b2i16: {
      Cmp p;
      if (AluCmp(alu, 0, n, p)) {
         bool invert = false;
         if (p.chain == 2 && CanInvertCmp(p, key->gxp_mode)) {
            p = InvertCmp(p);
            invert = true;
         }
         r = Fresh(n);
         CmpPrepare(p);
         for (unsigned l = 0; l < n; l++) {
            const Reg dl{r.reg.bank, static_cast<uint16_t>(r.reg.n + l)};
            CmpTest(p, 2, l);
            e.Bitwise(BwOp::Or, dl, IOp::Imm(0), IOp::Imm(invert ? 1 : 0));
            e.Bitwise(BwOp::Or, dl, IOp::Imm(0), IOp::Imm(invert ? 0 : 1), Pred::P2);
         }
         Define(&alu->def, r);
         return true;
      }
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
      bool is_signed = op == nir_op_i2f32;
      bool small = sbits == 16;
      if (!small) {
         if (IsSmallInt16(alu->src[0].src.ssa, is_signed)) {
            small = true;
         } else if (is_signed && IsSmallInt16(alu->src[0].src.ssa, false)) {
            small = true;
            is_signed = false;
         }
      }
      Define(&alu->def, IntToFloat(AluSrc(alu, 0, n), n, is_signed, small));
      return true;
   }
   case nir_op_f2i32:
   case nir_op_f2u32: {
      nir_def *tex_d = nullptr;
      uint8_t tex_c = 0;
      if (MatchPackU8Scale(alu, tex_d, tex_c)) {
         Operand tv = Value(tex_d);
         Operand src = InRegisters(tv, 4);
         const Ch ch = src.swz[tex_c];
         const Reg spair = PairOf(src.reg, ch);
         const uint8_t comp = static_cast<uint8_t>(static_cast<unsigned>(ch) & 1);
         r = Fresh(1);
         e.PackU8(r.reg, spair, Reg::C(0), static_cast<uint8_t>(0xA8u | comp));
         Unref(src);
         Release(tex_d);
         Define(&alu->def, r);
         return true;
      }
      bool is_signed = op == nir_op_f2i32;
      if (key->gxp_fast_int && n == 1) {
         float flo = 0.0f, fhi = 0.0f;
         if (is_signed && FloatRange(alu->src[0].src.ssa, alu->src[0].swizzle[0], flo, fhi, 0) &&
             flo >= 0.0f && fhi <= 32767.0f) {
            is_signed = false;
         }
         if (Lo16OnlyUses(&alu->def)) {
            Operand src = InRegisters(AluSrc(alu, 0, 1), 1);
            FlushWait();
            r = Fresh(1);
            const Ch ch = src.swz[0];
            const Reg spair = PairOf(src.reg, ch);
            const uint8_t comp = static_cast<uint8_t>(static_cast<unsigned>(ch) & 1);
            if (is_signed)
               e.PackS16(r.reg, spair, comp);
            else
               e.PackU16(r.reg, spair, comp);
            Unref(src);
            Define(&alu->def, r);
            return true;
         }
      }
      bool narrow16 = false;
      if (!key->gxp_fast_int) {
         float rlo = 65535.0f, rhi = -32768.0f;
         bool exact = true;
         for (unsigned c = 0; c < n; c++) {
            float flo = 0.0f, fhi = 0.0f;
            if (!IsExactIntFloat(alu->src[0].src.ssa, alu->src[0].swizzle[c], flo, fhi, 0)) {
               exact = false;
               break;
            }
            rlo = std::min(rlo, flo);
            rhi = std::max(rhi, fhi);
         }
         if (exact) {
            if (rlo >= 0.0f && rhi <= 65535.0f) {
               narrow16 = true;
               is_signed = false;
            } else if (is_signed && rlo >= -32768.0f && rhi <= 32767.0f) {
               narrow16 = true;
            }
         }
      }
      Define(&alu->def, FloatToInt(AluSrc(alu, 0, n), n, is_signed, narrow16));
      return true;
   }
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
      Cmp p;
      if (AluCmp(alu, 0, n, p)) {
         bool invert = false;
         if (p.chain == 2 && CanInvertCmp(p, key->gxp_mode)) {
            p = InvertCmp(p);
            invert = true;
         }
         r = Fresh(n);
         CmpPrepare(p);
         for (unsigned l = 0; l < n; l++) {
            const Reg dl{r.reg.bank, static_cast<uint16_t>(r.reg.n + l)};
            CmpTest(p, 2, l);
            e.Bitwise(BwOp::Or, dl, IOp::Imm(0), IOp::Imm(invert ? 1 : 0));
            e.Bitwise(BwOp::Or, dl, IOp::Imm(0), IOp::Imm(invert ? 0 : 1), Pred::P2);
         }
         Define(&alu->def, r);
         return true;
      }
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
      const bool uns_cmp = is_unsigned &&
                           !(key->gxp_fast_int &&
                             IsNonNeg31(alu->src[0].src.ssa) &&
                             IsNonNeg31(alu->src[1].src.ssa));
      p.kind = uns_cmp ? 2 : 1;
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
      const bool has_b = nir_op_infos[op].num_inputs > 1;
      auto get_const = [&](unsigned si, uint32_t &out) -> bool {
         nir_const_value *cv = nir_src_as_const_value(alu->src[si].src);
         if (!cv)
            return false;
         out = static_cast<uint32_t>(
            nir_const_value_as_uint(cv[alu->src[si].swizzle[l]],
                                    alu->src[si].src.ssa->bit_size));
         return true;
      };
      auto is_work = [&](Reg reg) {
         return reg.bank == Bank::Virtual || reg.bank == Bank::Temp || reg.bank == Bank::PrimAttr ||
                (in_secondary && reg.bank == Bank::SecAttr);
      };
      uint32_t ca = 0, cb = 0;
      const bool ka = get_const(0, ca);
      const bool kb = has_b && get_const(1, cb);

      switch (op) {
      case nir_op_iadd: {
         const int32_t sca = static_cast<int32_t>(ca);
         const int32_t scb = static_cast<int32_t>(cb);
         const bool kb_pos = kb && cb <= 127u;
         const bool kb_neg = kb && scb < 0 && -static_cast<int64_t>(scb) <= 127;
         const bool ka_pos = ka && ca <= 127u;
         const bool ka_neg = ka && sca < 0 && -static_cast<int64_t>(sca) <= 127;
         /* Use is_signed=false (mad.u32.s0): modular 32-bit math is identical, and
          * hardware treats 7-bit immediates 64..127 as unsigned instead of -64..-1. */
         if (!ka && (kb_pos || kb_neg)) {
            const Reg a = IntBits(AluSrc(alu, 0, n), l, tmps);
            const uint8_t imm = static_cast<uint8_t>(kb_pos ? cb : static_cast<uint32_t>(-scb));
            e.Ima32(d, IntWork(a, tmps), IOp::Imm(1), IOp::Imm(imm), 0, kb_neg, false);
         } else if (!kb && (ka_pos || ka_neg)) {
            const Reg b = IntBits(AluSrc(alu, 1, n), l, tmps);
            const uint8_t imm = static_cast<uint8_t>(ka_pos ? ca : static_cast<uint32_t>(-sca));
            e.Ima32(d, IntWork(b, tmps), IOp::Imm(1), IOp::Imm(imm), 0, ka_neg, false);
         } else {
            Reg a = IntBits(AluSrc(alu, 0, n), l, tmps);
            Reg b = IntBits(AluSrc(alu, 1, n), l, tmps);
            if (!is_work(a) && is_work(b))
               std::swap(a, b);
            e.Ima32(d, IntWork(a, tmps), IOp::Imm(1), IOp::R(b), 0, false, false);
         }
         break;
      }
      case nir_op_isub: {
         const int32_t scb = static_cast<int32_t>(cb);
         const bool kb_pos = kb && cb <= 127u;
         const bool kb_neg = kb && scb < 0 && -static_cast<int64_t>(scb) <= 127;
         if (kb_pos || kb_neg) {
            const Reg a = IntBits(AluSrc(alu, 0, n), l, tmps);
            const uint8_t imm = static_cast<uint8_t>(kb_pos ? cb : static_cast<uint32_t>(-scb));
            e.Ima32(d, IntWork(a, tmps), IOp::Imm(1), IOp::Imm(imm), 0, kb_pos, false);
         } else if (ka && ca <= 127u && !kb) {
            const Reg b = IntBits(AluSrc(alu, 1, n), l, tmps);
            Operand t = Fresh(1);
            e.Bitwise(BwOp::Or, t.reg, IOp::Imm(0), IOp::Imm(static_cast<uint8_t>(ca)));
            e.Ima32(d, t.reg, IOp::Imm(1), IOp::R(b), 0, true, false);
            tmps.push_back(t);
         } else {
            const Reg a = IntBits(AluSrc(alu, 0, n), l, tmps);
            const Reg b = IntBits(AluSrc(alu, 1, n), l, tmps);
            e.Ima32(d, IntWork(a, tmps), IOp::Imm(1), IOp::R(b), 0, true, false);
         }
         break;
      }
      case nir_op_ineg: {
         /* ~a + 1 */
         const Reg a = IntBits(AluSrc(alu, 0, n), l, tmps);
         Operand t = Fresh(1);

         e.Bitwise(BwOp::Xor, t.reg, IOp::R(a), IOp::R(IntLit(0xffffffffu)));
         e.Ima32(d, t.reg, IOp::Imm(1), IOp::Imm(1), 0, false, false);
         tmps.push_back(t);
         break;
      }
      case nir_op_imul: {
         if (!ka && kb && cb <= 127u) {
            const Reg a = IntBits(AluSrc(alu, 0, n), l, tmps);
            e.Ima32(d, IntWork(a, tmps), IOp::Imm(static_cast<uint8_t>(cb)), IOp::Imm(0), 0, false, false);
         } else if (!kb && ka && ca <= 127u) {
            const Reg b = IntBits(AluSrc(alu, 1, n), l, tmps);
            e.Ima32(d, IntWork(b, tmps), IOp::Imm(static_cast<uint8_t>(ca)), IOp::Imm(0), 0, false, false);
         } else if (!ka && kb && (cb >> 16) == 0) {
            const Reg a = IntBits(AluSrc(alu, 0, n), l, tmps);
            const Reg b = IntBits(AluSrc(alu, 1, n), l, tmps);
            e.Ima32(d, IntWork(a, tmps), IOp::R(b), IOp::Imm(0), 0, false, false);
         } else if (!kb && ka && (ca >> 16) == 0) {
            const Reg a = IntBits(AluSrc(alu, 0, n), l, tmps);
            const Reg b = IntBits(AluSrc(alu, 1, n), l, tmps);
            e.Ima32(d, IntWork(b, tmps), IOp::R(a), IOp::Imm(0), 0, false, false);
         } else {
            /* a x lo16(b), then (a x hi16(b) << 16) + that */
            Reg a = IntBits(AluSrc(alu, 0, n), l, tmps);
            Reg b = IntBits(AluSrc(alu, 1, n), l, tmps);
            if (!is_work(a) && is_work(b))
               std::swap(a, b);
            Operand t = Fresh(1);
            const Reg aw = IntWork(a, tmps);

            e.Ima32(t.reg, aw, IOp::R(b), IOp::Imm(0), 0, false, false);
            e.Ima32(d, aw, IOp::R(b), IOp::R(t.reg), 1, false, false);
            tmps.push_back(t);
         }
         break;
      }
      case nir_op_ishl:
      case nir_op_ishr:
      case nir_op_ushr: {
         /* the count modulo bit_size (NIR's shifts): the hardware's give 0 from 32 */
         const BwOp bw = op == nir_op_ishl ? BwOp::Shl : op == nir_op_ishr ? BwOp::Asr : BwOp::Shr;
         const uint8_t smask = alu->def.bit_size == 16 ? 15 : 31;
         const Reg a = IntBits(AluSrc(alu, 0, n), l, tmps);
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
            const Reg b = IntBits(AluSrc(alu, 1, n), l, tmps);
            int64_t slo = 0, shi = 0;
            if (alu->src[1].src.ssa->num_components == 1 &&
                IntRange(alu->src[1].src.ssa, slo, shi) && slo >= 0 && shi <= smask) {
               e.Bitwise(bw, d, IOp::R(src_a), IOp::R(b));
            } else {
               Operand t = Fresh(1);

               e.Bitwise(BwOp::And, t.reg, IOp::R(b), IOp::Imm(smask));
               e.Bitwise(bw, d, IOp::R(src_a), IOp::R(t.reg));
               tmps.push_back(t);
            }
         }
         break;
      }
      case nir_op_iand:
      case nir_op_ior:
      case nir_op_ixor: {
         const BwOp bw = op == nir_op_iand ? BwOp::And : op == nir_op_ior ? BwOp::Or : BwOp::Xor;
         if (!ka && kb && cb <= 127u) {
            const Reg a = IntBits(AluSrc(alu, 0, n), l, tmps);
            e.Bitwise(bw, d, IOp::R(a), IOp::Imm(static_cast<uint8_t>(cb)));
         } else if (!kb && ka && ca <= 127u) {
            const Reg b = IntBits(AluSrc(alu, 1, n), l, tmps);
            e.Bitwise(bw, d, IOp::R(b), IOp::Imm(static_cast<uint8_t>(ca)));
         } else {
            const Reg a = IntBits(AluSrc(alu, 0, n), l, tmps);
            const Reg b = IntBits(AluSrc(alu, 1, n), l, tmps);
            e.Bitwise(bw, d, IOp::R(a), IOp::R(b));
         }
         break;
      }
      case nir_op_inot: {
         const Reg a = IntBits(AluSrc(alu, 0, n), l, tmps);
         e.Bitwise(BwOp::Xor, d, IOp::R(a), IOp::R(IntLit(0xffffffffu)));
         break;
      }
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
Tx::ToFloat(const Cmp &c_in, unsigned comps)
{
   Cmp c = c_in;
   bool invert = false;
   if (c.chain == 2 && CanInvertCmp(c, key->gxp_mode)) {
      c = InvertCmp(c);
      invert = true;
   }
   Operand d = Fresh(comps);

   CmpPrepare(c);
   for (unsigned l = 0; l < comps; l++) {
      const Dst lane{Pair(d.reg, l / 2), static_cast<uint8_t>(1u << (l & 1))};

      CmpTest(c, 2, l);
      e.MoveInternal(lane, invert ? ConstOne : ConstZero);
      e.MoveInternal(lane, invert ? ConstZero : ConstOne, Pred::P2);
   }
   return d;
}

/* c ? x : y by component */
Operand
Tx::Select(const Cmp &c_in, const Operand &x_in, const Operand &y_in, unsigned comps)
{
   Cmp c = c_in;
   Operand x = x_in, y = y_in;
   if (c.chain == 2 && CanInvertCmp(c, key->gxp_mode)) {
      c = InvertCmp(c);
      std::swap(x, y);
   }
   Operand d = Fresh(comps);

   CmpPrepare(c);
   bool scalar_cond = comps > 1;
   for (unsigned l = 1; l < comps && scalar_cond; l++) {
      scalar_cond = c.a.swz[l] == c.a.swz[0] && c.b.swz[l] == c.b.swz[0];
      if (c.chain) {
         for (unsigned k = 0; k < c.extra_count && scalar_cond; k++)
            scalar_cond = c.extra[k].a.swz[l] == c.extra[k].a.swz[0] &&
                          c.extra[k].b.swz[l] == c.extra[k].b.swz[0];
      }
   }
   if (scalar_cond) {
      CmpTest(c, 2, 0);
      auto emit_move = [&](Reg dst_pair, uint8_t m, const Operand &o, unsigned base_c, Pred pred) {
         if (m == 3 && o.mod == Mod::None) {
            const Ch c0 = o.swz[base_c], c1 = o.swz[base_c + 1];
            if (!IsConst(c0) && !IsConst(c1) &&
                static_cast<unsigned>(c0) / 2 == static_cast<unsigned>(c1) / 2 &&
                (c0 == c1 || (static_cast<unsigned>(c0) & 1) == 0)) {
               const Swizzle sw = c0 != c1 ? XYZW : (static_cast<unsigned>(c0) & 1) ? YYYY : XXXX;
               e.MoveInternal({dst_pair, 3}, {PairOf(o.reg, c0), sw}, pred);
               return;
            }
         }
         if (m & 1)
            MoveLane(dst_pair, 1, o, base_c, pred);
         if (m & 2)
            MoveLane(dst_pair, 2, o, base_c + 1, pred);
      };
      auto same_lane = [](const Operand &a, const Operand &b, unsigned l) {
         if (a.mod != b.mod || a.swz[l] != b.swz[l])
            return false;
         if (IsConst(a.swz[l]))
            return true;
         return a.reg.bank == b.reg.bank && a.reg.n == b.reg.n;
      };
      for (unsigned h = 0; 2 * h < comps; h++) {
         const uint8_t m = static_cast<uint8_t>(((1u << comps) - 1) >> (2 * h) & 3);
         uint8_t diff_m = 0;
         if ((m & 1u) && !same_lane(x, y, 2 * h))
            diff_m |= 1u;
         if ((m & 2u) && !same_lane(x, y, 2 * h + 1))
            diff_m |= 2u;
         const Reg pair = Pair(d.reg, h);
         emit_move(pair, m, y, 2 * h, Pred::None);
         if (diff_m)
            emit_move(pair, diff_m, x, 2 * h, Pred::P2);
      }
      return d;
   }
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
      const unsigned pad = comps == 3 ? 2u : 0u;
      for (unsigned c = 0; c < 4; c++) {
         const float f = v[c < comps ? c : pad];
         const float m = f < 0 ? -f : f;

         o.swz[c] = m == 0.0f ? Ch::Zero : m == 1.0f ? Ch::One : m == 2.0f ? Ch::Two : Ch::Half;
      }
      o.mod = negative ? Mod::Neg : Mod::None;
      return o;
   }
   if (words == 1) {
      const int idx = SaScalarLiteral(bits[0]);
      const Ch ch = (idx & 1) ? Ch::Y : Ch::X;
      o.reg = Reg::Sa(static_cast<uint8_t>(idx & ~1u));
      o.swz = {ch, ch, ch, ch};
      return o;
   }
   o.reg = Reg::Sa(static_cast<uint8_t>(SaLiteral(bits, words)));
   const unsigned pad = comps == 3 ? 2u : 0u;
   for (unsigned c = 0; c < 4; c++)
      o.swz[c] = static_cast<Ch>(c < comps ? c : pad);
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

   bool defer_wait = false;
   if (wait_pending && !wait_has_other && pending_loads > 0 && pending_loads < 4 &&
       pending_load_quads.size() == pending_loads) {
      switch (alu->op) {
      case nir_op_iadd:
      case nir_op_isub:
      case nir_op_ishl:
      case nir_op_ishr:
      case nir_op_ushr:
      case nir_op_iand:
      case nir_op_ior:
      case nir_op_imul:
      case nir_op_imax:
      case nir_op_imin:
      case nir_op_mov:
         defer_wait = (alu->def.bit_size == 32);
         for (unsigned i = 0; defer_wait && i < nir_op_infos[alu->op].num_inputs; i++) {
            const int sq = V(alu->src[i].src.ssa).op.quad;
            if (sq >= 0 && std::find(pending_load_quads.begin(),
                                     pending_load_quads.end(), sq) != pending_load_quads.end())
               defer_wait = false;
         }
         break;
      default:
         break;
      }
   }
   if (!defer_wait)
      FlushWait();
   if (IntAlu(alu))
      return;
   if (defer_wait)
      FlushWait();
   if (TryAlu16(alu))
      return;
   switch (alu->op) {
   case nir_op_mov:
      if (AluCmp(alu, 0, n, p)) {
         DefineCmpObj(d, p);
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
      if (!in_secondary && alu->op == nir_op_vec4 && !unpack_u8_vec4.empty()) {
         auto uit = unpack_u8_vec4.find(&alu->def);
         if (uit != unpack_u8_vec4.end()) {
            Operand pk = Value(uit->second.packed);
            const unsigned pcomp = uit->second.packed_comp;
            const Ch pch = pk.swz[pcomp];
            const bool pk_even = (pk.reg.bank == Bank::Virtual || pk.reg.bank == Bank::Temp ||
                                  pk.reg.bank == Bank::PrimAttr) &&
                                 (pk.reg.n & 1u) == 0 &&
                                 static_cast<unsigned>(pch) <= static_cast<unsigned>(Ch::W) &&
                                 (static_cast<unsigned>(pch) & 1u) == 0u &&
                                 pk.mod == Mod::None;
            Operand src_even;
            Reg src_reg = pk.reg;
            if (pk_even) {
               src_reg = PairOf(pk.reg, pch);
            } else {
               src_even = Fresh(2);
               MoveLane(src_even.reg, 1, pk, pcomp, Pred::None);
               src_reg = src_even.reg;
            }
            r = Fresh(4);
            e.UnpackU8({Pair(r.reg, 0), 0x3}, src_reg);
            e.UnpackU8({Pair(r.reg, 1), 0x3}, src_reg, 0xEE);
            if (!pk_even)
               Unref(src_even);
            for (unsigned ci = 0; ci < 4; ci++)
               r.swz[ci] = static_cast<Ch>(uit->second.swz[ci]);
            Define(d, r);
            Release(uit->second.packed);
            return;
         }
      }
      if (key->gxp_mode && key->gxp_frag_f16 && alu->op == nir_op_vec4 &&
          alu->def.bit_size == 32) {
         /* If this vec4 passes through lanes of a pa0 F16 PDS texel and replaces the
          * remaining lane(s) with F32 scalars straight into store_output, update pa0..pa1
          * in place with 1-instruction PackF16X instead of unpacking to F32 and repacking. */
         nir_def *f16_def = nullptr;
         bool f16_ok = true;
         unsigned kept = 0;
         for (unsigned i = 0; i < 4; i++) {
            nir_def *sd = alu->src[i].src.ssa;
            Operand raw = RawValue(sd);
            if (raw.f16) {
               if (!f16_def)
                  f16_def = sd;
               if (sd != f16_def || alu->src[i].swizzle[0] != i ||
                   raw.mod != Mod::None || raw.swz != XYZW ||
                   raw.reg.bank != Bank::PrimAttr || raw.reg.n != 0) {
                  f16_ok = false;
                  break;
               }
               kept++;
            }
         }
         if (f16_def && f16_ok && kept >= 2 && list_is_singular(&d->uses)) {
            nir_src *u = list_first_entry(&d->uses, nir_src, use_link);
            if (!nir_src_is_if(u) && nir_src_use_instr(u)->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(nir_src_use_instr(u))->intrinsic ==
                   nir_intrinsic_store_output) {
               Operand base = RawValue(f16_def);
               FlushWait();
               for (unsigned i = 0; i < 4; i++) {
                  if (alu->src[i].src.ssa == f16_def)
                     continue;
                  Operand lv = AluSrc(alu, i, 1);
                  const uint8_t bit = static_cast<uint8_t>(1u << i);
                  if (lv.mod != Mod::None || IsConst(lv.swz[0]) ||
                      lv.reg.bank == Bank::Const || lv.reg.bank == Bank::Internal) {
                     Operand tmp = Fresh(1);
                     MoveLane(tmp.reg, 1, lv, 0, Pred::None);
                     e.PackF16X({Reg::Pa(0), bit}, tmp.reg, 0);
                     Unref(tmp);
                  } else {
                     const Ch ch = lv.swz[0];
                     e.PackF16X({Reg::Pa(0), bit}, PairOf(lv.reg, ch),
                                static_cast<uint8_t>(static_cast<unsigned>(ch) & 1u));
                  }
               }
               Define(d, base);
               return;
            }
         }
      }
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
      auto is_float_def = [&](nir_def *fd) -> bool {
         nir_instr *fi = nir_def_instr(fd);
         if (fi->type == nir_instr_type_tex) {
            const nir_tex_instr *t = nir_instr_as_tex(fi);
            return t->texture_index < SGX_MAX_SAMPLERS &&
                   key->tex.tex_kind[t->texture_index] <= SGX_TEX_WIDE;
         }
         if (fi->type == nir_instr_type_intrinsic) {
            const nir_intrinsic_instr *ii = nir_instr_as_intrinsic(fi);
            if (ii->intrinsic == nir_intrinsic_load_input) {
               const nir_alu_type bt = nir_alu_type_get_base_type(nir_intrinsic_dest_type(ii));
               return bt == nir_type_float;
            }
            return false;
         }
         if (fi->type != nir_instr_type_alu)
            return false;
         switch (nir_instr_as_alu(fi)->op) {
         case nir_op_fadd:
         case nir_op_fsub:
         case nir_op_fmul:
         case nir_op_ffma:
         case nir_op_fmin:
         case nir_op_fmax:
         case nir_op_fneg:
         case nir_op_fabs:
         case nir_op_frcp:
         case nir_op_frsq:
         case nir_op_ffloor:
         case nir_op_fceil:
         case nir_op_ffract:
         case nir_op_ftrunc:
         case nir_op_fround_even:
         case nir_op_fexp2:
         case nir_op_flog2:
         case nir_op_fdot2:
         case nir_op_fdot3:
         case nir_op_fdot4:
         case nir_op_i2f32:
         case nir_op_u2f32:
         case nir_op_f2f32:
            return true;
         default:
            return false;
         }
      };
      r = Fresh(n);
      for (unsigned h = 0; 2 * h < n; h++) {
         const Reg pair = Pair(r.reg, h);
         const unsigned i0 = 2 * h, i1 = i0 + 1;
         if (i1 < n && lane[i0].mod == Mod::None && lane[i1].mod == Mod::None) {
            const Ch c0 = lane[i0].swz[0], c1 = lane[i1].swz[0];
            if (!IsConst(c0) && !IsConst(c1) &&
                lane[i0].reg.bank == lane[i1].reg.bank && lane[i0].reg.n == lane[i1].reg.n &&
                static_cast<unsigned>(c0) / 2 == static_cast<unsigned>(c1) / 2 &&
                (c0 == c1 || ((static_cast<unsigned>(c0) & 1) == 0 &&
                              static_cast<unsigned>(c1) == static_cast<unsigned>(c0) + 1))) {
               const Swizzle sw = c0 != c1 ? XYZW : (static_cast<unsigned>(c0) & 1) ? YYYY : XXXX;
               e.MoveInternal({pair, 3}, {PairOf(lane[i0].reg, c0), sw});
               continue;
            }
            if (IsConst(c0) && IsConst(c1)) {
               if (c0 == c1) {
                  static const uint8_t bank[] = {0, 2, 4, 12};
                  e.MoveInternal({pair, 3}, {Reg::C(bank[static_cast<unsigned>(c0) - 4]), XXXX});
               } else {
                  e.Vec(VecOp::Mul, {pair, 3}, {Reg::C(0), {c0, c1, c0, c1}}, ConstOne);
               }
               continue;
            }
            if (alu->def.bit_size == 32 &&
                !IsConst(c0) && !IsConst(c1) &&
                lane[i0].reg.bank != lane[i1].reg.bank &&
                lane[i0].reg.bank != Bank::Const && lane[i0].reg.bank != Bank::Internal &&
                lane[i1].reg.bank != Bank::Const && lane[i1].reg.bank != Bank::Internal &&
                (lane[i0].reg.bank == Bank::SecAttr || lane[i1].reg.bank == Bank::SecAttr)) {
               const uint8_t s0 = static_cast<uint8_t>(c0) & 1u;
               const uint8_t s1 = static_cast<uint8_t>(2u + (static_cast<uint8_t>(c1) & 1u));
               const uint8_t sel = static_cast<uint8_t>(s0 | (s1 << 2));
               e.MoveF32x2({pair, 0x3}, PairOf(lane[i0].reg, c0), PairOf(lane[i1].reg, c1), sel);
               continue;
            }
            if (key->gxp_mode && alu->def.bit_size == 32 &&
                !IsConst(c0) && IsConst(c1) &&
                lane[i0].reg.bank != Bank::Const && lane[i0].reg.bank != Bank::Internal &&
                is_float_def(alu->src[i0].src.ssa)) {
               const Ch rch = (static_cast<unsigned>(c0) & 1) ? Ch::Y : Ch::X;
               e.Vec(VecOp::Mul, {pair, 3}, {PairOf(lane[i0].reg, c0), {rch, c1, rch, c1}},
                     ConstOne);
               continue;
            }
            if (key->gxp_mode && alu->def.bit_size == 32 &&
                IsConst(c0) && !IsConst(c1) &&
                lane[i1].reg.bank != Bank::Const && lane[i1].reg.bank != Bank::Internal &&
                is_float_def(alu->src[i1].src.ssa)) {
               const Ch rch = (static_cast<unsigned>(c1) & 1) ? Ch::Y : Ch::X;
               e.Vec(VecOp::Mul, {pair, 3}, {PairOf(lane[i1].reg, c1), {c0, rch, c0, rch}},
                     ConstOne);
               continue;
            }
         }
         MoveLane(pair, 1, lane[i0], 0, Pred::None);
         if (i1 < n)
            MoveLane(pair, 2, lane[i1], 0, Pred::None);
      }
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
      r = Binary(VecOp::Min, AluSrc(alu, 0, n), AluSrc(alu, 1, n), n);
      break;
   case nir_op_iand:
   case nir_op_ior:
      if (d->bit_size == 1) {
         Cmp p0, p1;
         const bool c0 = AluCmp(alu, 0, n, p0);
         const bool c1 = AluCmp(alu, 1, n, p1);
         const uint8_t op_chain = (alu->op == nir_op_iand) ? 1 : 2;
         const bool ok0 = !c0 || !p0.chain || p0.chain == op_chain;
         const bool ok1 = !c1 || !p1.chain || p1.chain == op_chain;
         const unsigned n0 = (c0 && p0.chain) ? (1u + p0.extra_count) : 1u;
         const unsigned n1 = (c1 && p1.chain) ? (1u + p1.extra_count) : 1u;
         if ((c0 || c1) && ok0 && ok1 && n0 + n1 <= Cmp::MaxLeaves) {
            const float zero[4] = {0, 0, 0, 0};
            if (!c0) {
               p0 = {};
               p0.cond = Cond::Ne;
               p0.a = AluSrc(alu, 0, n);
               p0.b = ConstVec(zero, n);
            }
            if (!c1) {
               p1 = {};
               p1.cond = Cond::Ne;
               p1.a = AluSrc(alu, 1, n);
               p1.b = ConstVec(zero, n);
            }
            Cmp comb = p0;
            comb.chain = op_chain;
            unsigned idx = p0.chain ? p0.extra_count : 0u;
            comb.extra[idx++] = {p1.cond, p1.a, p1.b, p1.kind};
            if (p1.chain) {
               for (unsigned k = 0; k < p1.extra_count; k++)
                  comb.extra[idx++] = p1.extra[k];
            }
            comb.extra_count = static_cast<uint8_t>(idx);
            if (comb.chain != 2 || CanInvertCmp(comb, key->gxp_mode)) {
               DefineCmpObj(d, comb);
               return;
            }
         }
      }
      r = Binary(alu->op == nir_op_iand ? VecOp::Min : VecOp::Max,
                 AluSrc(alu, 0, n), AluSrc(alu, 1, n), n);
      break;
   case nir_op_fmax:
      r = Binary(VecOp::Max, AluSrc(alu, 0, n), AluSrc(alu, 1, n), n);
      break;

   case nir_op_ffma: {
      a = AluSrc(alu, 0, n);
      b = AluSrc(alu, 1, n);
      c = AluSrc(alu, 2, n);

      auto same_base_swz = [&](const Operand &x, const Operand &y) {
         if (x.reg.bank != y.reg.bank || x.reg.n != y.reg.n || x.f16 != y.f16)
            return false;
         for (unsigned i = 0; i < n; i++)
            if (x.swz[i] != y.swz[i])
               return false;
         return true;
      };
      auto is_splat_op = [&](const Operand &x) {
         for (unsigned i = 1; i < n; i++)
            if (x.swz[i] != x.swz[0])
               return false;
         return true;
      };

      /* In GXP mode, rewrite (-c) * f + c  or  f * (-c) + c  as  c * (1 - f)
       * (avoids vmad2's rejection of negated src0 and saves 2 internal loads). */
      if (key->gxp_mode && c.mod == Mod::None) {
         const bool a_is_neg_c = (a.mod == Mod::Neg && same_base_swz(a, c));
         const bool b_is_neg_c = (!a_is_neg_c && b.mod == Mod::Neg && same_base_swz(b, c));
         if (a_is_neg_c || b_is_neg_c) {
            Operand factor = a_is_neg_c ? b : a;
            if (factor.mod == Mod::None || factor.mod == Mod::Neg) {
               const float ones[4] = {1.0f, 1.0f, 1.0f, 1.0f};
               const bool splat = is_splat_op(factor);
               Operand nf = factor;
               nf.mod = Negated(nf.mod);
               if (splat) {
                  for (unsigned i = 1; i < 4; i++)
                     nf.swz[i] = nf.swz[0];
               }
               Operand omf = Binary(VecOp::Add, nf, ConstVec(ones, splat ? 1u : n), splat ? 1u : n);
               if (splat)
                  omf.swz = XXXX;
               r = Binary(VecOp::Mul, c, omf, n);
               Unref(omf);
               break;
            }
         }
      }

      /* Split vec2 ffma((-k, +k), x.xx, c) into one scalar multiply by +k and
       * two adds so both lanes reuse a single positive SA literal (e.g. +1.04)
       * instead of allocating a duplicate (-1.04, +1.04) literal pair. */
      if (!in_secondary && !key->gxp_mode && n == 2 &&
          !(alu->fp_math_ctrl & nir_fp_exact)) {
         int k_idx = -1;
         if (nir_src_is_const(alu->src[0].src) && !nir_src_is_const(alu->src[1].src))
            k_idx = 0;
         else if (nir_src_is_const(alu->src[1].src) && !nir_src_is_const(alu->src[0].src))
            k_idx = 1;
         if (k_idx >= 0) {
            const nir_alu_src &ks = alu->src[k_idx];
            nir_const_value *cv = nir_src_as_const_value(ks.src);
            const uint32_t u0 = cv[ks.swizzle[0]].u32;
            const uint32_t u1 = cv[ks.swizzle[1]].u32;
            const Operand &x = (k_idx == 0) ? b : a;
            if ((u0 ^ u1) == 0x80000000u &&
                (u0 & 0x7f800000u) != 0x7f800000u &&
                (u0 & 0x7fffffffu) != 0u &&
                x.swz[0] == x.swz[1]) {
               const uint32_t pos_bits = u0 & 0x7fffffffu;
               float pos_f;
               memcpy(&pos_f, &pos_bits, 4);
               Operand xs = x;
               xs.mod = (x.mod == Mod::Abs || x.mod == Mod::NegAbs) ? Mod::Abs : Mod::None;
               xs.swz = {x.swz[0], x.swz[0], x.swz[0], x.swz[0]};
               Operand pk = ConstVec(&pos_f, 1);
               Operand p = Binary(VecOp::Mul, xs, pk, 1);
               Operand p0 = p, p1 = p;
               p0.swz = XXXX;
               p1.swz = XXXX;
               const bool lane0_neg = ((u0 & 0x80000000u) != 0) ^
                                      (x.mod == Mod::Neg || x.mod == Mod::NegAbs);
               if (lane0_neg)
                  p0.mod = Mod::Neg;
               else
                  p1.mod = Mod::Neg;
               Operand c0 = c, c1 = c;
               c0.swz = {c.swz[0], c.swz[0], c.swz[0], c.swz[0]};
               c1.swz = {c.swz[1], c.swz[1], c.swz[1], c.swz[1]};
               r = Fresh(2);
               auto emit_add_lane = [&](uint8_t lane_mask, const Operand &po, const Operand &co) {
                  const Src s0 = Materialize(I0, po);
                  const Src s1 = Materialize(I1, co);
                  e.Vec(VecOp::Add, {I2, 0xf}, s0, s1);
                  Store(r.reg, lane_mask, I2);
               };
               emit_add_lane(0x1, p0, c0);
               emit_add_lane(0x2, p1, c1);
               Unref(p);
               break;
            }
         }
      }

      /* Bit-exact IEEE-754 sign folding so vmad2 can accept src0 without Mod::Neg:
       * (-a) * (-b) == a * b, and (-a) * const_b == a * (-const_b). */
      const bool sa_room_ok =
         !in_secondary && (key->gxp_mode || sh->num_sa + 4u < SGX_MAX_SA);
      if (a.mod == Mod::Neg && b.mod == Mod::Neg) {
         a.mod = Mod::None;
         b.mod = Mod::None;
      } else if (sa_room_ok && a.mod == Mod::Neg && b.mod == Mod::None &&
                 alu->src[1].src.ssa->bit_size == 32 && nir_src_is_const(alu->src[1].src)) {
         nir_const_value *cv = nir_src_as_const_value(alu->src[1].src);
         float nv[4] = {};
         for (unsigned i = 0; i < n; i++)
            nv[i] = -cv[alu->src[1].swizzle[i]].f32;
         a.mod = Mod::None;
         b = ConstVec(nv, n);
      } else if (sa_room_ok && b.mod == Mod::Neg && a.mod == Mod::None &&
                 alu->src[0].src.ssa->bit_size == 32 && nir_src_is_const(alu->src[0].src)) {
         nir_const_value *cv = nir_src_as_const_value(alu->src[0].src);
         float nv[4] = {};
         for (unsigned i = 0; i < n; i++)
            nv[i] = -cv[alu->src[0].swizzle[i]].f32;
         b.mod = Mod::None;
         a = ConstVec(nv, n);
      }
      /* Prefer a Temp/PA/Virtual operand without Neg as src0 for vmad2. */
      auto vmad2_src0_ok = [](const Operand &o) {
         return (o.mod == Mod::None || o.mod == Mod::Abs) &&
                (o.reg.bank == Bank::Virtual || o.reg.bank == Bank::Temp ||
                 o.reg.bank == Bank::PrimAttr);
      };
      if (!vmad2_src0_ok(a) && vmad2_src0_ok(b))
         std::swap(a, b);

      if (vmad2_src0_ok(a)) {
         auto mad2_pair_ok = [&](const Operand &o, unsigned base_lane, unsigned pw, Src &out) -> bool {
            if (o.reg.bank == Bank::Const || o.reg.bank == Bank::Internal || (o.reg.n & 1u) != 0)
               return false;
            const Ch c0 = o.swz[base_lane];
            if (c0 > Ch::W)
               return false;
            if (pw == 1) {
               const Reg pair = PairOf(o.reg, c0);
               const Ch ch = (static_cast<unsigned>(c0) & 1u) ? Ch::Y : Ch::X;
               out = Src{pair, {ch, ch, ch, ch}, o.mod};
               return true;
            }
            const Ch c1 = o.swz[base_lane + 1];
            if (c1 > Ch::W ||
                (static_cast<unsigned>(c0) >> 1) != (static_cast<unsigned>(c1) >> 1))
               return false;
            const Ch l0 = (static_cast<unsigned>(c0) & 1u) ? Ch::Y : Ch::X;
            const Ch l1 = (static_cast<unsigned>(c1) & 1u) ? Ch::Y : Ch::X;
            if (l0 == Ch::Y && l1 == Ch::X)
               return false;
            out = Src{PairOf(o.reg, c0), {l0, l1, l0, l1}, o.mod};
            return true;
         };
         const unsigned const_sa_margin = n <= 2 ? 4u : 8u;
         const bool allow_const_sa =
            !in_secondary && (key->gxp_mode || sh->num_sa + const_sa_margin < SGX_MAX_SA);
         auto pair_ok_or_const = [&](const Operand &o, unsigned base_lane, unsigned pw, Src &out,
                                     bool &is_const, uint32_t &bits_out) -> bool {
            is_const = false;
            if (o.mod == Mod::None && mad2_pair_ok(o, base_lane, pw, out))
               return true;
            if (!allow_const_sa || (o.mod != Mod::None && o.mod != Mod::Neg))
               return false;
            const Ch ch0 = o.swz[base_lane];
            if (!IsConst(ch0))
               return false;
            if (pw == 2 && o.swz[base_lane + 1] != ch0)
               return false;
            static const float vals_f[] = {0.0f, 1.0f, 2.0f, 0.5f};
            float f = vals_f[static_cast<unsigned>(ch0) - 4];
            if (o.mod == Mod::Neg)
               f = -f;
            memcpy(&bits_out, &f, 4);
            /* Avoid allocating a brand-new SA slot solely for a hardware Bank::Const
             * value (0, 0.5, 1, 2) when the shader sits near the 64-SA chunk cliff. */
            if (!key->gxp_mode && !HasSaLiteralOrHole(bits_out)) {
               if (sh->num_sa >= 63u && sh->num_sa <= 70u)
                  return false;
            }
            is_const = true;
            return true;
         };
         auto commit_const_sa = [&](uint32_t bits) -> Src {
            const int idx = SaScalarLiteral(bits);
            const Ch ch = (idx & 1) ? Ch::Y : Ch::X;
            return Src{Reg::Sa(static_cast<uint8_t>(idx & ~1u)), {ch, ch, ch, ch}, Mod::None};
         };
         if (n <= 2) {
            Src sa2, sb2, sc2;
            bool cb = false, cc = false;
            uint32_t bb = 0, bc = 0;
            if (mad2_pair_ok(a, 0, n, sa2) &&
                pair_ok_or_const(b, 0, n, sb2, cb, bb) &&
                pair_ok_or_const(c, 0, n, sc2, cc, bc)) {
               if (cb)
                  sb2 = commit_const_sa(bb);
               if (cc)
                  sc2 = commit_const_sa(bc);
               r = Fresh(n);
               e.Mad2({Pair(r.reg, 0), mask}, sa2, sb2, sc2);
               break;
            }
         } else {
            const unsigned hi_w = n - 2;
            Src sa_lo, sb_lo, sc_lo, sa_hi, sb_hi, sc_hi;
            bool cb_lo = false, cc_lo = false, cb_hi = false, cc_hi = false;
            uint32_t bb_lo = 0, bc_lo = 0, bb_hi = 0, bc_hi = 0;
            if (mad2_pair_ok(a, 0, 2, sa_lo) &&
                pair_ok_or_const(b, 0, 2, sb_lo, cb_lo, bb_lo) &&
                pair_ok_or_const(c, 0, 2, sc_lo, cc_lo, bc_lo) &&
                mad2_pair_ok(a, 2, hi_w, sa_hi) &&
                pair_ok_or_const(b, 2, hi_w, sb_hi, cb_hi, bb_hi) &&
                pair_ok_or_const(c, 2, hi_w, sc_hi, cc_hi, bc_hi)) {
               if (cb_lo)
                  sb_lo = commit_const_sa(bb_lo);
               if (cc_lo)
                  sc_lo = commit_const_sa(bc_lo);
               if (cb_hi)
                  sb_hi = commit_const_sa(bb_hi);
               if (cc_hi)
                  sc_hi = commit_const_sa(bc_hi);
               r = Fresh(n);
               e.Mad2({Pair(r.reg, 0), 0x3}, sa_lo, sb_lo, sc_lo);
               e.Mad2({Pair(r.reg, 1), static_cast<uint8_t>((1u << hi_w) - 1u)}, sa_hi, sb_hi,
                      sc_hi);
               break;
            }
         }
      }
      /* For non-exact negated ffma (negated a, b, or c), 2-op MUL + ADD is
       * bit-exact in sign and saves internal-register materialization / VMAD. */
      if (!key->gxp_mode && n <= 4 && !(alu->fp_math_ctrl & nir_fp_exact) &&
          ((a.mod == Mod::Neg && b.mod == Mod::None) ||
           (b.mod == Mod::Neg && a.mod == Mod::None) ||
           (a.mod == Mod::None && b.mod == Mod::None && c.mod == Mod::Neg))) {
         Operand ap = a, bp = b;
         bool neg_p = false;
         if (ap.mod == Mod::Neg) {
            ap.mod = Mod::None;
            neg_p = true;
         } else if (bp.mod == Mod::Neg) {
            bp.mod = Mod::None;
            neg_p = true;
         }
         Operand p = Binary(VecOp::Mul, ap, bp, n);
         if (neg_p)
            p.mod = Mod::Neg;
         r = Binary(VecOp::Add, p, c, n);
         Unref(p);
         break;
      }
      const Src sb = Materialize(I0, b);
      const Src sc = Materialize(I1, c);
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
      if (key->gxp_mode) {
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
      /* SGX543 F32 VDP3/VDP4 truncates intermediate mantissas when aligning
       * term exponents, violating GLES3 precision.dot on near-cancellation and
       * extreme-exponent inputs. Lower to Mul + Add / sequential left-to-right
       * Mad2 in F32 (exact ((x+y)+z)+w order passes GLES3 precision.dot.*). */
      auto dot_src_ok = [](const Operand &o) {
         return (o.mod == Mod::None || o.mod == Mod::Abs) &&
                (o.reg.bank == Bank::Virtual || o.reg.bank == Bank::Temp ||
                 o.reg.bank == Bank::PrimAttr);
      };
      auto dot_lane_src = [](const Operand &o, unsigned lane, Src &out) -> bool {
         if (o.reg.bank == Bank::Const || o.reg.bank == Bank::Internal || (o.reg.n & 1u) != 0)
            return false;
         const Ch c0 = o.swz[lane];
         if (c0 > Ch::W)
            return false;
         const Reg pair = PairOf(o.reg, c0);
         const Ch ch = (static_cast<unsigned>(c0) & 1u) ? Ch::Y : Ch::X;
         out = Src{pair, {ch, ch, ch, ch}, o.mod};
         return true;
      };
      auto dot_mad2_step = [&](unsigned lane, const Operand &acc, Operand &out) -> bool {
         Operand x = a, y = b;
         if (!dot_src_ok(x) && dot_src_ok(y))
            std::swap(x, y);
         Src sx, sy, sc;
         if (!dot_src_ok(x) || y.mod != Mod::None || acc.mod != Mod::None ||
             !dot_lane_src(x, lane, sx) || !dot_lane_src(y, lane, sy) ||
             !dot_lane_src(acc, 0, sc))
            return false;
         out = Fresh(1);
         e.Mad2({Pair(out.reg, 0), 0x1}, sx, sy, sc);
         return true;
      };
      auto dot_lane_mul_add = [&](unsigned lane, const Operand &acc) -> Operand {
         Operand m;
         if (dot_mad2_step(lane, acc, m))
            return m;
         Operand x = a, y = b;
         const Ch ch = static_cast<Ch>(lane);
         x.swz = {a.swz[lane], a.swz[lane], a.swz[lane], a.swz[lane]};
         y.swz = {b.swz[lane], b.swz[lane], b.swz[lane], b.swz[lane]};
         (void)ch;
         Operand p_l = Binary(VecOp::Mul, x, y, 1);
         Operand res = Binary(VecOp::Add, acc, p_l, 1);
         Unref(p_l);
         return res;
      };
      Operand p = Binary(VecOp::Mul, a, b, 2);
      Operand px = p, py = p;
      px.swz = XXXX;
      py.swz = YYYY;
      Operand s0 = Binary(VecOp::Add, px, py, 1);
      Unref(p);
      if (w == 2) {
         r = s0;
      } else if (w == 3) {
         r = dot_lane_mul_add(2, s0);
         Unref(s0);
      } else {
         Operand s1 = dot_lane_mul_add(2, s0);
         Unref(s0);
         r = dot_lane_mul_add(3, s1);
         Unref(s1);
      }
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
      if (key->gxp_mode) {
         e.Vec(VecOp::Frc, {I2, 0xf}, ConstZero, sa);
         Store(r.reg, mask, I2);
         r.mod = Mod::Neg;
      } else {
         /* Frc(0, sa) = -floor(sa) preserves ±inf (unlike Frc(sa, sa) = NaN);
          * Add(-I1, +0.0) negates and normalizes -0.0 -> +0.0 for x in [0, 1). */
         e.Vec(VecOp::Frc, {I1, 0xf}, ConstZero, sa);
         e.Vec(VecOp::Add, {I2, 0xf}, {I1, XYZW, Mod::Neg}, ConstZero);
         Store(r.reg, mask, I2);
      }
      break;
   }
   case nir_op_fceil: {
      /* ceil(a) = -floor(-a) = Frc(0, -a) (1 op, preserves ±inf and +0.0) */
      a = AluSrc(alu, 0, n);
      a.mod = Negated(a.mod);
      const Src sn = Materialize(I0, a);

      r = Fresh(n);
      e.Vec(VecOp::Frc, {I2, 0xf}, ConstZero, sn);
      Store(r.reg, mask, I2);
      break;
   }
   case nir_op_ftrunc: {
      /* nf = -floor(|a|) = frc(0, |a|); min(-nf, max(nf, a)) is floor(a) for a >= 0,
       * -floor(|a|) for a < 0 (3 ops instead of 4; 1 op when a >= 0 in gxp_mode). */
      bool nonneg = key->gxp_mode;
      for (unsigned c = 0; c < n && nonneg; c++) {
         float flo = 0.0f, fhi = 0.0f;
         nonneg = FloatRange(alu->src[0].src.ssa, alu->src[0].swizzle[c], flo, fhi, 0) &&
                  flo >= 0.0f;
      }
      const Src sa = Materialize(I0, AluSrc(alu, 0, n));
      r = Fresh(n);
      if (nonneg) {
         e.Vec(VecOp::Frc, {I2, 0xf}, ConstZero, sa);
         Store(r.reg, mask, I2);
         r.mod = Mod::Neg;
      } else {
         e.Vec(VecOp::Frc, {I1, 0xf}, ConstZero, {I0, XYZW, Mod::Abs});
         e.Vec(VecOp::Max, {I2, 0xf}, {I1, XYZW}, {I0, XYZW});
         e.Vec(VecOp::Min, {I2, 0xf}, {I1, XYZW, Mod::Neg}, {I2, XYZW});
         Store(r.reg, mask, I2);
      }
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
      if (AluCmp(alu, 0, n, p) && CanInvertCmp(p, key->gxp_mode)) {
         DefineCmpObj(d, InvertCmp(p));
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
         if (AluCmp(alu, i, n, p) && (cond == Cond::Ne || CanInvertCmp(p, key->gxp_mode)))
            DefineCmpObj(d, cond == Cond::Ne ? p : InvertCmp(p));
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
   case nir_op_bcsel: {
      nir_alu_instr *op_alu = nullptr;
      unsigned y_sel_idx = 0, op_k_idx = 0;
      bool y_neg = false, k_neg = false;
      if (!in_secondary &&
          MatchPredAlu(alu, op_alu, y_sel_idx, op_k_idx, y_neg, k_neg) &&
          pred_alu_skip.count(&op_alu->instr)) {
         if (!AluCmp(alu, 0, 1, p)) {
            const float zero[4] = {0, 0, 0, 0};
            p.cond = Cond::Ne;
            p.a = AluSrc(alu, 0, 1);
            p.b = ConstVec(zero, 1);
         }
         bool ok = true;
         if (y_sel_idx == 1) {
            if (CanInvertCmp(p, key->gxp_mode))
               p = InvertCmp(p);
            else
               ok = false;
         }
         if (ok && p.chain == 2) {
            /* No !p2 predicate exists; fall through to standard Select if OR-chain cannot run on p2. */
            ok = false;
         }
         if (ok) {
            Operand y = AluSrc(alu, y_sel_idx, 1);
            r = Fresh(1);
            MoveLane(r.reg, 1, y, 0, Pred::None);
            if (op_alu->op == nir_op_iadd || op_alu->op == nir_op_isub) {
               std::vector<Operand> tmps;
               nir_const_value *cv = nir_src_as_const_value(op_alu->src[op_k_idx].src);
               bool neg2 = k_neg;
               IOp k_iop;
               if (cv) {
                  uint32_t uv = static_cast<uint32_t>(
                     nir_const_value_as_uint(cv[op_alu->src[op_k_idx].swizzle[0]], 32));
                  if (neg2) {
                     uv = 0u - uv;
                     neg2 = false;
                  }
                  const int64_t sv = static_cast<int32_t>(uv);
                  if (sv >= 0 && sv <= 127) {
                     k_iop = IOp::Imm(static_cast<uint8_t>(sv));
                  } else if (sv < 0 && -sv <= 127) {
                     k_iop = IOp::Imm(static_cast<uint8_t>(-sv));
                     neg2 = true;
                  } else {
                     k_iop = IOp::R(IntLit(uv));
                  }
               } else {
                  k_iop = IOp::R(IntBits(AluSrc(op_alu, op_k_idx, 1), 0, tmps));
               }
               CmpPrepare(p);
               CmpTest(p, 2, 0);
               e.Ima32(r.reg, r.reg, IOp::Imm(1), k_iop, 0, neg2, false, Pred::P2);
               for (Operand &t : tmps)
                  Unref(t);
            } else if (op_alu->op == nir_op_ffma) {
               /* 1-instruction predicated VMAD2 (SVPRED p0): r = a * b + r when cond holds. */
               Operand ma = AluSrc(op_alu, 0, 1);
               Operand mb = AluSrc(op_alu, 1, 1);
               auto can_mad2_s0 = [](const Operand &o) {
                  return !o.f16 && (o.mod == Mod::None || o.mod == Mod::Abs) &&
                         (o.reg.bank == Bank::Temp || o.reg.bank == Bank::PrimAttr ||
                          o.reg.bank == Bank::Virtual) &&
                         !IsConst(o.swz[0]);
               };
               auto can_mad2_s1 = [](const Operand &o) {
                  return !o.f16 && o.mod == Mod::None && o.reg.bank != Bank::Internal &&
                         o.reg.bank != Bank::Const && !IsConst(o.swz[0]);
               };
               if (!can_mad2_s0(ma) && can_mad2_s0(mb))
                  std::swap(ma, mb);
               if (can_mad2_s0(ma) && can_mad2_s1(mb)) {
                  CmpPrepare(p);
                  CmpTest(p, 0, 0);
                  const Ch ch0 = ma.swz[0], ch1 = mb.swz[0];
                  const Swizzle sw0 = (static_cast<unsigned>(ch0) & 1u) ? YYYY : XXXX;
                  const Swizzle sw1 = (static_cast<unsigned>(ch1) & 1u) ? YYYY : XXXX;
                  e.Mad2({r.reg, 0x1}, {PairOf(ma.reg, ch0), sw0, ma.mod},
                         {PairOf(mb.reg, ch1), sw1, Mod::None}, {r.reg, XXXX, Mod::None},
                         Pred::P0);
               } else {
                  Operand prod = Binary(VecOp::Mul, ma, mb, 1);
                  CmpPrepare(p);
                  CmpTest(p, 2, 0);
                  e.Vec(VecOp::Add, {r.reg, 0x1}, {r.reg, XXXX, Mod::None},
                        {prod.reg, XXXX, Mod::None}, Pred::P2);
                  Unref(prod);
               }
               Release(op_alu->src[0].src.ssa);
               Release(op_alu->src[1].src.ssa);
               break;
            } else {
               const VecOp vop = (op_alu->op == nir_op_fmul) ? VecOp::Mul : VecOp::Add;
               Operand k = AluSrc(op_alu, op_k_idx, 1);
               if (k_neg)
                  k.mod = Negated(k.mod);
               Src s_y{r.reg, XXXX, y_neg ? Mod::Neg : Mod::None};
               Src s_k;
               uint8_t cbank = 0;
               if (UniformSwizzleConst(k, 1, cbank)) {
                  s_k = {Reg::C(cbank), XXXX, Mod::None};
               } else if (IsConst(k.swz[0])) {
                  static const uint8_t cb[] = {0, 2, 4, 12};
                  s_k = {Reg::C(cb[static_cast<unsigned>(k.swz[0]) - 4]), XXXX, k.mod};
               } else {
                  const Ch ch = k.swz[0];
                  const Swizzle sw = (static_cast<unsigned>(ch) & 1u) ? YYYY : XXXX;
                  s_k = {PairOf(k.reg, ch), sw, k.mod};
               }
               CmpPrepare(p);
               CmpTest(p, 2, 0);
               if (s_k.mod != Mod::None && s_y.mod == Mod::None) {
                  e.Vec(vop, {r.reg, 0x1}, s_k, s_y, Pred::P2);
               } else if (s_k.mod != Mod::None) {
                  Operand kt = Fresh(1);
                  MoveLane(kt.reg, 1, k, 0, Pred::None);
                  e.Vec(vop, {r.reg, 0x1}, s_y, {kt.reg, XXXX, Mod::None}, Pred::P2);
                  Unref(kt);
               } else {
                  e.Vec(vop, {r.reg, 0x1}, s_y, s_k, Pred::P2);
               }
            }
            Release(op_alu->src[op_k_idx].src.ssa);
            break;
         }
      }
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
   }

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

static bool
IsSplitNegPosVec2Const(const nir_load_const_instr *lc, bool gxp_mode)
{
   if (gxp_mode || lc->def.num_components != 2 || lc->def.bit_size != 32)
      return false;
   const uint32_t u0 = lc->value[0].u32;
   const uint32_t u1 = lc->value[1].u32;
   if ((u0 ^ u1) != 0x80000000u ||
       (u0 & 0x7f800000u) == 0x7f800000u ||
       (u0 & 0x7fffffffu) == 0u)
      return false;
   if (list_is_empty(&lc->def.uses))
      return false;
   nir_foreach_use(u, &lc->def) {
      if (nir_src_is_if(u) || nir_src_use_instr(u)->type != nir_instr_type_alu)
         return false;
      nir_alu_instr *fa = nir_instr_as_alu(nir_src_use_instr(u));
      nir_alu_src *asrc = container_of(u, nir_alu_src, src);
      const unsigned si = static_cast<unsigned>(asrc - fa->src);
      if (fa->op != nir_op_ffma || fa->def.num_components != 2 ||
          (fa->fp_math_ctrl & nir_fp_exact) || si > 1 ||
          nir_src_is_const(fa->src[1 - si].src) ||
          fa->src[1 - si].swizzle[0] != fa->src[1 - si].swizzle[1] ||
          (asrc->swizzle[0] == asrc->swizzle[1]))
         return false;
   }
   return true;
}

void
Tx::LoadConst(nir_load_const_instr *lc)
{
   const unsigned n = lc->def.num_components;
   float v[4];
   uint32_t bits[4];
   unsigned words;
   bool alu_only;

   if (!in_secondary && IsSplitNegPosVec2Const(lc, key->gxp_mode)) {
      /* Defer to Tx::Alu(nir_op_ffma), which splits (-k, +k) onto the positive scalar. */
      Define(&lc->def, Operand{});
      return;
   }
   LoadConstValue(lc, v);
   words = LiteralWords(v, n, bits);
   if (words) {
      const Lit *l = FindLit(bits, words);

      /* read as itself alone (a slot, an offset), or built at each access: no register */
      if (!ValueReads(&lc->def, &alu_only, nullptr, &pack_u8_skip) ||
          (l && l->built))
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
   r = Fresh(4, false, true);
   if (offset / 4 <= 127) {
      e.Lda32(r.reg, from, nullptr, static_cast<uint8_t>(offset / 4), 4, 0);
      wait_pending = true;
      wait_has_other = true;
      const unsigned pad = comps == 3 ? 2u : 0u;
      for (unsigned c = 0; c < 4; c++)
         r.swz[c] = static_cast<Ch>(c < comps ? c : pad);
      return r;
   }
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
   wait_has_other = true;
   const unsigned pad = comps == 3 ? 2u : 0u;
   for (unsigned c = 0; c < 4; c++)
      r.swz[c] = static_cast<Ch>(c < comps ? c : pad);
   return r;
}

Operand
Tx::UniformLoad(nir_intrinsic_instr *in)
{
   const unsigned base = static_cast<unsigned>(nir_intrinsic_base(in));
   const unsigned range = nir_intrinsic_range(in);
   nir_const_value *cv = nir_src_as_const_value(in->src[0]);
   Operand r, idx;

   if (cv) {
      const unsigned slot = base + cv[0].u32;

      sh->uniform_mem_slots = std::max(sh->uniform_mem_slots, slot + 1);
      return MemLoad(SaUniformBase(), slot * 16, in->num_components);
   }
   if (!range || base + range > 256)
      Refuse("uniform array past slot 255");
   sh->uniform_mem_slots = std::max(sh->uniform_mem_slots, base + range);
   if (key->gxp_mode) {
      FlushWait();
      r = Fresh(4, false, true);
      std::vector<Operand> tmps;
      Reg idx_reg = IntWork(IntReg(Value(in->src[0].ssa), 0), tmps);
      idx = Fresh(1);
      uint8_t word_off = 0;
      if (base * 4 <= 127) {
         word_off = static_cast<uint8_t>(base * 4);
         e.MadI32(idx.reg, idx_reg, 16, Reg::Sa(static_cast<uint8_t>(SaUniformBase())));
      } else {
         Operand sum = Fresh(1);
         if (base <= 127)
            e.Ima32(sum.reg, idx_reg, IOp::Imm(1), IOp::Imm(static_cast<uint8_t>(base)), 0, false, false);
         else
            e.Ima32(sum.reg, idx_reg, IOp::Imm(1), IOp::R(IntLit(base)), 0, false, false);
         tmps.push_back(sum);
         idx_reg = sum.reg;
         e.Ima32(idx.reg, idx_reg, IOp::Imm(16),
                 IOp::R(Reg::Sa(static_cast<uint8_t>(SaUniformBase()))), 0, false, false);
      }
      for (Operand &o : tmps)
         Unref(o);
      e.Lda32(r.reg, idx.reg, nullptr, word_off, 4, 0);
      Unref(idx);
      wait_pending = true;
      wait_has_other = true;
      const unsigned pad = in->num_components == 3 ? 2u : 0u;
      for (unsigned c = 0; c < 4; c++)
         r.swz[c] = static_cast<Ch>(c < in->num_components ? c : pad);
      return r;
   }
   /* Integer-clamped dynamic uniform load (matching UboLoad's overflow-free
    * ISub32 clamp), batched up to 4 Lda32s per WDF via pending_loads. */
   bool need_flush = wait_pending && (wait_has_other || pending_loads >= 4);
   if (!need_flush && wait_pending && !pending_load_quads.empty()) {
      const int sq = V(in->src[0].ssa).op.quad;
      if (sq >= 0 && std::find(pending_load_quads.begin(), pending_load_quads.end(), sq) !=
                        pending_load_quads.end())
         need_flush = true;
   }
   if (need_flush)
      FlushWait();
   r = Fresh(4, false, true);
   std::vector<Operand> tmps;
   const Reg off_r = IntWork(IntReg(Value(in->src[0].ssa), 0), tmps);
   int64_t lo_i = -1, hi_i = 0;
   const bool has_range = IntRange(in->src[0].ssa, lo_i, hi_i);
   const bool non_neg31 = has_range && lo_i >= 0 && hi_i <= 0x7fffffffLL;
   const bool in_upper = has_range && lo_i >= 0 && hi_i <= static_cast<int64_t>(range - 1);
   Reg idx_reg = off_r;
   Operand clamped;
   const bool need_clamp = !(non_neg31 && in_upper);
   if (need_clamp) {
      const Reg lim_r = IntLit(range - 1);
      clamped = Fresh(1);
      e.Bitwise(BwOp::Or, clamped.reg, IOp::R(off_r), IOp::Imm(0));
      if (!non_neg31) {
         e.Test(Cond::Lt, 0, {off_r}, 0, {IntLit(0)}, false, Pred::None, TestAlu::ISub32);
         e.Bitwise(BwOp::Or, clamped.reg, IOp::R(IntLit(0)), IOp::Imm(0), Pred::P0);
      }
      e.Test(Cond::Gt, 0, {clamped.reg}, 0, {lim_r}, false, Pred::None, TestAlu::ISub32);
      e.Bitwise(BwOp::Or, clamped.reg, IOp::R(lim_r), IOp::Imm(0), Pred::P0);
      idx_reg = clamped.reg;
   }
   idx = Fresh(1);
   uint8_t word_off = 0;
   if (base * 4 <= 127) {
      word_off = static_cast<uint8_t>(base * 4);
      e.MadI32(idx.reg, idx_reg, 16, Reg::Sa(static_cast<uint8_t>(SaUniformBase())));
   } else {
      Operand sum = Fresh(1);
      if (base <= 127)
         e.Ima32(sum.reg, idx_reg, IOp::Imm(1), IOp::Imm(static_cast<uint8_t>(base)), 0, false, false);
      else
         e.Ima32(sum.reg, idx_reg, IOp::Imm(1), IOp::R(IntLit(base)), 0, false, false);
      e.MadI32(idx.reg, sum.reg, 16, Reg::Sa(static_cast<uint8_t>(SaUniformBase())));
      Unref(sum);
   }
   if (need_clamp)
      Unref(clamped);
   for (Operand &o : tmps)
      Unref(o);
   e.Lda32(r.reg, idx.reg, nullptr, word_off, 4, 0);
   Unref(idx);
   wait_pending = true;
   if (r.quad >= 0) {
      wait_has_other = false;
      pending_loads++;
      pending_load_quads.push_back(r.quad);
   } else {
      wait_has_other = true;
   }
   for (unsigned c = 0; c < 4; c++)
      r.swz[c] = static_cast<Ch>(c < in->num_components ? c : 0);
   return r;
}

/*
 * Four words of a uniform block from its byte offset (an integer), clamped
 * with exact 32-bit comparisons to [0, limit] (SGX_SA_UBO_LIMIT, uint32).
 */
bool
Tx::FindPromotedUbo(const nir_intrinsic_instr *in, int &sa_base, unsigned &lane_off,
                    bool *is_f16) const
{
   if (key->gxp_mode || ubo_vec4s.empty() || in->def.bit_size != 32)
      return false;
   nir_const_value *bi = nir_src_as_const_value(in->src[0]);
   nir_const_value *oc = nir_src_as_const_value(in->src[1]);
   if (!bi || !oc)
      return false;
   const unsigned slot = bi[0].u32 + 1u;
   const unsigned off = oc[0].u32;
   const unsigned n = in->num_components;
   if (slot >= SGX_MAX_UBOS || !(key->ubo_cpu_mask & (1u << slot)) || (off & 3u) != 0)
      return false;
   const unsigned l0 = (off >> 2) & 3u;
   if (l0 + n > 4u)
      return false;
   const uint16_t v4 = static_cast<uint16_t>(off >> 4);
   const uint8_t mask = static_cast<uint8_t>(((1u << n) - 1u) << l0);
   for (const UboVec4 &u : ubo_vec4s) {
      if (u.slot == slot && u.vec4_idx == v4) {
         if (u.sa_base >= 0 && (u.lane_mask & mask) == mask && l0 >= u.start_lane) {
            sa_base = u.sa_base;
            lane_off = l0 - u.start_lane;
            if (is_f16)
               *is_f16 = u.f16_only && u.words == 2 &&
                         sh->sa[u.sa_base].kind == SGX_SA_UBO_F16;
            return true;
         }
         return false;
      }
   }
   return false;
}

Operand
Tx::UboLoad(nir_intrinsic_instr *in)
{
   int promo_sa = -1;
   unsigned promo_lane = 0;
   bool promo_f16 = false;
   if (FindPromotedUbo(in, promo_sa, promo_lane, &promo_f16)) {
      Operand r;
      r.reg = Reg::Sa(static_cast<uint8_t>(promo_sa));
      r.f16 = promo_f16;
      for (unsigned c = 0; c < 4; c++)
         r.swz[c] = static_cast<Ch>(c < in->num_components ? (promo_lane + c) : promo_lane);
      return r;
   }
   nir_const_value *bi = nir_src_as_const_value(in->src[0]);
   Operand r, idx;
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
   r = Fresh(4, false, true);
   if (key->gxp_mode && key->gxp_ubo_size[slot] == 0) {
      /* Standalone GXP mode with trusted/unclamped UBO indexing: direct integer add
       * onto the UBO base pointer (-4), zero float conversion or clamp overhead. */
      std::vector<Operand> tmps;
      const Reg off_reg = OffsetWord(in->src[1], tmps);
      idx = Fresh(1);
      e.Ima32(idx.reg, off_reg, IOp::Imm(1),
              IOp::R(Reg::Sa(static_cast<uint8_t>(SaUbo(SGX_SA_UBO_BASE, slot)))), 0, false, false);
      for (Operand &o : tmps)
         Unref(o);
      e.Lda32(r.reg, idx.reg, nullptr, 0, 4, 0);
      Unref(idx);
      wait_pending = true;
      wait_has_other = true;
      for (unsigned c = 0; c < 4; c++)
         r.swz[c] = static_cast<Ch>(c < in->num_components ? c : 0);
      return r;
   }
   /* Exact overflow-free 32-bit integer clamp to [0, limit] (uint32 < 0x80000000).
    * off_r - 0 never overflows; setting idx = 0 on p0 guarantees 0 <= idx <= 0x7fffffff
    * before the unconditional idx - lim_r comparison. */
   std::vector<Operand> tmps;
   const Reg off_r = IntWork(IntReg(Value(in->src[1].ssa), 0), tmps);
   Reg lim_r;
   if (key->gxp_mode && key->gxp_ubo_size[slot] > 0) {
      const uint32_t lim_u = key->gxp_ubo_size[slot] > 4 ? key->gxp_ubo_size[slot] - 4 : 0;
      lim_r = IntLit(lim_u);
   } else {
      lim_r = Reg::Sa(static_cast<uint8_t>(SaUbo(SGX_SA_UBO_LIMIT, slot, 1)));
   }
   idx = Fresh(1);
   e.Bitwise(BwOp::Or, idx.reg, IOp::R(off_r), IOp::Imm(0));
   int64_t lo_i = -1, hi_i = 0;
   const bool non_neg31 = IntRange(in->src[1].ssa, lo_i, hi_i) &&
                          lo_i >= 0 && hi_i <= 0x7fffffffLL;
   if (!non_neg31) {
      e.Test(Cond::Lt, 0, {off_r}, 0, {IntLit(0)}, false, Pred::None, TestAlu::ISub32);
      e.Bitwise(BwOp::Or, idx.reg, IOp::R(IntLit(0)), IOp::Imm(0), Pred::P0);
   }
   e.Test(Cond::Gt, 0, {idx.reg}, 0, {lim_r}, false, Pred::None, TestAlu::ISub32);
   e.Bitwise(BwOp::Or, idx.reg, IOp::R(lim_r), IOp::Imm(0), Pred::P0);
   e.Ima32(idx.reg, idx.reg, IOp::Imm(1),
           IOp::R(Reg::Sa(static_cast<uint8_t>(SaUbo(SGX_SA_UBO_BASE, slot)))), 0, false, false);
   for (Operand &o : tmps)
      Unref(o);
   e.Lda32(r.reg, idx.reg, nullptr, 0, 4, 0);
   Unref(idx);
   wait_pending = true;
   wait_has_other = true;
   /* If a single channel of this unsplit 4-reg Lda32 quad is read in another
    * basic block (e.g. %254.w in b10 while %254.xyz die in b5), copy that lane to a
    * splittable Fresh(1) scalar in FlushWait() so the 4-reg quad dies right after b5. */
   if (!in_secondary && in->num_components >= 2) {
      nir_block *def_blk = nir_def_instr(&in->def)->block;
      uint8_t cross_mask = 0;
      bool ok = true;
      nir_foreach_use(u, &in->def) {
         if (nir_src_is_if(u)) {
            ok = false;
            break;
         }
         nir_instr *ui = nir_src_use_instr(u);
         if (ui->block == def_blk)
            continue;
         if (ui->type == nir_instr_type_phi || ui->type != nir_instr_type_alu) {
            ok = false;
            break;
         }
         nir_alu_instr *ualu = nir_instr_as_alu(ui);
         const unsigned n_in = nir_op_infos[ualu->op].num_inputs;
         bool matched = false;
         for (unsigned si = 0; si < n_in; si++) {
            if (&ualu->src[si].src != u)
               continue;
            matched = true;
            const unsigned n_c = nir_ssa_alu_instr_src_components(ualu, si);
            for (unsigned ci = 0; ci < n_c; ci++)
               cross_mask |= static_cast<uint8_t>(1u << ualu->src[si].swizzle[ci]);
         }
         if (!matched) {
            ok = false;
            break;
         }
      }
      if (ok && cross_mask != 0 && (cross_mask & (cross_mask - 1u)) == 0) {
         unsigned lane = 0;
         while ((cross_mask >> lane) != 1u)
            lane++;
         pending_ubo_unpins.push_back(PendingUboUnpin{in->def.index, r, lane});
      }
   }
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
Tx::SsboAddress(nir_intrinsic_instr *in, unsigned bi, unsigned oi, unsigned word, Operand &at,
                bool batch_load)
{
   nir_const_value *b = nir_src_as_const_value(in->src[bi]);
   std::vector<Operand> tmps;

   if (!b || b[0].u32 >= SGX_MAX_BLOCKS)
      Refuse("a storage block indexed at run time or out of range");
   sh->ssbo_mask |= 1u << b[0].u32;
   bool need_flush = !batch_load || pending_loads >= 4;
   if (!need_flush && !pending_load_quads.empty()) {
      const int oq = V(in->src[oi].ssa).op.quad;
      if (oq >= 0 && std::find(pending_load_quads.begin(), pending_load_quads.end(), oq) !=
                        pending_load_quads.end())
         need_flush = true;
   }
   if (need_flush)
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

/* One to four words of a storage block: one lda32 of four (batched up to 4 per WDF).
 * Folds iadd(base_off, const_bytes) (<= 508 B, 4-byte aligned) into Lda32 offset_words
 * and caches the base pointer per (block, slot, base_off). */
Operand
Tx::SsboLoad(nir_intrinsic_instr *in)
{
   Operand at, r;

   if (in->def.bit_size != 32)
      Refuse("a storage load not of 32-bit words");
   if (stores_unfenced)
      FenceStores();

   nir_const_value *b = nir_src_as_const_value(in->src[0]);
   if (!b || b[0].u32 >= SGX_MAX_BLOCKS)
      Refuse("a storage block indexed at run time or out of range");
   const uint32_t slot = b[0].u32;
   sh->ssbo_mask |= 1u << slot;

   nir_def *off_ssa = in->src[1].ssa;
   nir_def *base_off = off_ssa;
   uint32_t const_bytes = 0;
   if (!nir_src_is_const(in->src[1]) && off_ssa->num_components == 1 && off_ssa->bit_size == 32 &&
       nir_def_instr(off_ssa)->type == nir_instr_type_alu) {
      nir_alu_instr *oalu = nir_instr_as_alu(nir_def_instr(off_ssa));
      if (oalu->op == nir_op_iadd) {
         if (nir_src_is_const(oalu->src[1].src) && oalu->src[0].swizzle[0] == 0) {
            const uint32_t cb = nir_src_as_uint(oalu->src[1].src);
            if ((cb & 3u) == 0 && cb <= 508u) {
               base_off = oalu->src[0].src.ssa;
               const_bytes = cb;
            }
         } else if (nir_src_is_const(oalu->src[0].src) && oalu->src[1].swizzle[0] == 0) {
            const uint32_t cb = nir_src_as_uint(oalu->src[0].src);
            if ((cb & 3u) == 0 && cb <= 508u) {
               base_off = oalu->src[1].src.ssa;
               const_bytes = cb;
            }
         }
      }
   }

   bool need_flush = pending_loads >= 4;
   if (!need_flush && !pending_load_quads.empty()) {
      const int oq = V(off_ssa).op.quad;
      const int bq = V(base_off).op.quad;
      if ((oq >= 0 && std::find(pending_load_quads.begin(), pending_load_quads.end(), oq) !=
                         pending_load_quads.end()) ||
          (bq >= 0 && std::find(pending_load_quads.begin(), pending_load_quads.end(), bq) !=
                         pending_load_quads.end()))
         need_flush = true;
   }
   if (need_flush)
      FlushWait();

   Reg ptr_reg{};
   bool cached = false;
   if (!nir_src_is_const(in->src[1]) && !in_secondary) {
      for (const SsboBaseEntry &ent : ssbo_base_cache) {
         if (ent.slot == slot && ent.base == base_off) {
            ptr_reg = ent.ptr.reg;
            cached = true;
            break;
         }
      }
   }
   if (!cached) {
      std::vector<Operand> tmps;
      nir_src base_src = in->src[1];
      if (base_off != off_ssa) {
         nir_alu_instr *oalu = nir_instr_as_alu(nir_def_instr(off_ssa));
         base_src = (oalu->src[0].src.ssa == base_off) ? oalu->src[0].src : oalu->src[1].src;
      }
      const Reg off = OffsetWord(base_src, tmps);
      const Reg base = Reg::Sa(static_cast<uint8_t>(SaUbo(SGX_SA_SSBO, slot << 2 | 1)));
      at = Fresh(1);
      e.Ima32(at.reg, off, IOp::Imm(1), IOp::R(base), 0, false, false);
      for (Operand &o : tmps)
         Unref(o);
      ptr_reg = at.reg;
      if (!nir_src_is_const(in->src[1]) && !in_secondary) {
         Ref(at);
         ssbo_base_cache.push_back(SsboBaseEntry{slot, base_off, at});
      }
   }

   r = Fresh(4);
   /* past the core's data caches, which do not see stores (the SGX hardware notes) */
   e.Lda32(r.reg, ptr_reg, nullptr, static_cast<uint8_t>(const_bytes / 4u), 4, 0, true);
   if (!cached)
      Unref(at);
   wait_pending = true;
   pending_loads++;
   if (r.quad >= 0)
      pending_load_quads.push_back(r.quad);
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
   wait_has_other = true;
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
      if (!key->gxp_mode && uniform_f16_only[slot] && !uniform_dynamic)
         r.f16 = true;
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
      const bool hw_ok = sgx_vs_hw_unpack_ok(key) && in->def.bit_size == 32;
      const bool is_int8 = (key->vs.attrib_int8 & (1u << loc)) != 0;
      const bool is_int16 = (key->vs.attrib_int16 & (1u << loc)) != 0;
      const bool is_sgn = (key->vs.attrib_signed & (1u << loc)) != 0;
      const bool is_flt = (key->vs.attrib_float & (1u << loc)) != 0;
      const bool is_norm = (key->vs.attrib_norm & (1u << loc)) != 0;
      const bool is_hw_half = hw_ok && (key->vs.attrib_half & (1u << loc));
      const bool is_hw_unorm8 = hw_ok && is_int8 && !is_sgn && is_flt && is_norm;
      const bool is_hw_int =
         hw_ok && (is_int8 || is_int16) && is_flt && !is_hw_half && !is_hw_unorm8;
      const unsigned comps = key->vs.attrib_components[loc];
      if (is_hw_half) {
         const unsigned n_unp = std::min<unsigned>(comps, 4u);
         wait_pending = true;
         wait_has_other = true;
         if (n_unp) {
            FlushWait();
            e.UnpackF16x4({I0, 0xf}, Pair(r.reg, 0));
            Store(r.reg, static_cast<uint8_t>((1u << n_unp) - 1u), I0);
         }
         for (unsigned c = 0; c < 4; c++)
            r.swz[c] = c < comps ? static_cast<Ch>(c) :
                       c == 3 ? Ch::One : Ch::Zero;
      } else if (is_hw_unorm8) {
         const unsigned n_unp = std::min<unsigned>(comps, 4u);
         const bool bgra = comps >= 3 && (key->vs.attrib_bgra & (1u << loc)) != 0;
         wait_pending = true;
         wait_has_other = true;
         if (n_unp) {
            FlushWait();
            Operand u = Fresh(n_unp > 2 ? 4 : 2);
            e.UnpackU8({Pair(u.reg, 0), 0x3}, r.reg);
            if (n_unp > 2)
               e.UnpackU8({Pair(u.reg, 1), 0x3}, r.reg, 0xEE);
            Unref(r);
            r = u;
         }
         for (unsigned c = 0; c < 4; c++) {
            unsigned k = c;
            if (k < comps) {
               if (bgra && (k == 0 || k == 2))
                  k ^= 2u;
               r.swz[c] = static_cast<Ch>(k);
            } else {
               r.swz[c] = k == 3 ? Ch::One : Ch::Zero;
            }
         }
      } else if (is_hw_int) {
         const unsigned n_unp = std::min<unsigned>(comps, 4u);
         const bool bgra = comps >= 3 && (key->vs.attrib_bgra & (1u << loc)) != 0;
         wait_pending = true;
         wait_has_other = true;
         if (n_unp) {
            const uint8_t fmt = is_int8 ? (is_sgn ? 1u : 0u) : (is_sgn ? 4u : 3u);
            FlushWait();
            Operand u = Fresh(n_unp);
            for (unsigned c = 0; c < n_unp; c++)
               e.UnpackInt(Reg{u.reg.bank, static_cast<uint16_t>(u.reg.n + c)}, r.reg,
                           static_cast<uint8_t>(c), fmt);
            Unref(r);
            if (is_norm) {
               const float inv =
                  1.0f / static_cast<float>((1u << ((is_int8 ? 8u : 16u) - (is_sgn ? 1u : 0u))) - 1u);
               Operand old = u;
               u = Binary(VecOp::Mul, u, ConstVec(&inv, 1), n_unp);
               Unref(old);
               if (is_sgn) {
                  const float neg1 = -1.0f;
                  old = u;
                  u = Binary(VecOp::Max, u, ConstVec(&neg1, 1), n_unp);
                  Unref(old);
               }
            }
            r = u;
         }
         for (unsigned c = 0; c < 4; c++) {
            unsigned k = c;
            if (k < comps) {
               if (bgra && (k == 0 || k == 2))
                  k ^= 2u;
               r.swz[c] = static_cast<Ch>(k);
            } else {
               r.swz[c] = k == 3 ? Ch::One : Ch::Zero;
            }
         }
      } else {
         wait_pending = true;
         wait_has_other = true;
         for (unsigned c = 0; c < 4; c++)
            r.swz[c] = c < comps ? static_cast<Ch>(c) :
                       c == 3 ? Ch::One : Ch::Zero;
      }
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
         const bool hw_ok = sgx_vs_hw_unpack_ok(key) && in->def.bit_size == 32;
         const bool is_int8 = (key->vs.attrib_int8 & (1u << loc)) != 0;
         const bool is_int16 = (key->vs.attrib_int16 & (1u << loc)) != 0;
         const bool is_sgn = (key->vs.attrib_signed & (1u << loc)) != 0;
         const bool is_flt = (key->vs.attrib_float & (1u << loc)) != 0;
         const bool is_norm = (key->vs.attrib_norm & (1u << loc)) != 0;
         const bool is_hw_half = hw_ok && (key->vs.attrib_half & (1u << loc));
         const bool is_hw_unorm8 = hw_ok && is_int8 && !is_sgn && is_flt && is_norm;
         const bool is_hw_int =
            hw_ok && (is_int8 || is_int16) && is_flt && !is_hw_half && !is_hw_unorm8;
         const unsigned comps = key->vs.attrib_components[loc];
         const Reg pa = Reg::Pa(sh->attrib_pa[loc]);
         if (is_hw_half) {
            const unsigned n_unp = std::min<unsigned>(comps, 4u);
            if (n_unp) {
               r = Fresh(n_unp > 2 ? 4 : 2);
               e.UnpackF16x4({I0, 0xf}, Pair(pa, 0));
               Store(r.reg, static_cast<uint8_t>((1u << n_unp) - 1u), I0);
            } else {
               r.reg = pa;
            }
            for (unsigned c = 0; c < 4; c++) {
               const unsigned k = comp + (c < in->num_components ? c : 0);
               r.swz[c] = k < comps ? static_cast<Ch>(k) :
                          k == 3 ? Ch::One : Ch::Zero;
            }
         } else if (is_hw_unorm8) {
            const unsigned n_unp = std::min<unsigned>(comps, 4u);
            const bool bgra = comps >= 3 && (key->vs.attrib_bgra & (1u << loc)) != 0;
            if (n_unp) {
               r = Fresh(n_unp > 2 ? 4 : 2);
               e.UnpackU8({Pair(r.reg, 0), 0x3}, pa);
               if (n_unp > 2)
                  e.UnpackU8({Pair(r.reg, 1), 0x3}, pa, 0xEE);
            } else {
               r.reg = pa;
            }
            for (unsigned c = 0; c < 4; c++) {
               unsigned k = comp + (c < in->num_components ? c : 0);
               if (k < comps) {
                  if (bgra && (k == 0 || k == 2))
                     k ^= 2u;
                  r.swz[c] = static_cast<Ch>(k);
               } else {
                  r.swz[c] = k == 3 ? Ch::One : Ch::Zero;
               }
            }
         } else if (is_hw_int) {
            const unsigned n_unp = std::min<unsigned>(comps, 4u);
            const bool bgra = comps >= 3 && (key->vs.attrib_bgra & (1u << loc)) != 0;
            if (n_unp) {
               const uint8_t fmt = is_int8 ? (is_sgn ? 1u : 0u) : (is_sgn ? 4u : 3u);
               Operand u = Fresh(n_unp);
               for (unsigned c = 0; c < n_unp; c++)
                  e.UnpackInt(Reg{u.reg.bank, static_cast<uint16_t>(u.reg.n + c)}, pa,
                              static_cast<uint8_t>(c), fmt);
               if (is_norm) {
                  const float inv =
                     1.0f / static_cast<float>((1u << ((is_int8 ? 8u : 16u) - (is_sgn ? 1u : 0u))) - 1u);
                  Operand old = u;
                  u = Binary(VecOp::Mul, u, ConstVec(&inv, 1), n_unp);
                  Unref(old);
                  if (is_sgn) {
                     const float neg1 = -1.0f;
                     old = u;
                     u = Binary(VecOp::Max, u, ConstVec(&neg1, 1), n_unp);
                     Unref(old);
                  }
               }
               r = u;
            } else {
               r.reg = pa;
            }
            for (unsigned c = 0; c < 4; c++) {
               unsigned k = comp + (c < in->num_components ? c : 0);
               if (k < comps) {
                  if (bgra && (k == 0 || k == 2))
                     k ^= 2u;
                  r.swz[c] = static_cast<Ch>(k);
               } else {
                  r.swz[c] = k == 3 ? Ch::One : Ch::Zero;
               }
            }
         } else {
            r.reg = pa;
            for (unsigned c = 0; c < 4; c++) {
               const unsigned k = comp + (c < in->num_components ? c : 0);

               r.swz[c] = k < comps ? static_cast<Ch>(k) :
                          k == 3 ? Ch::One : Ch::Zero;
            }
            r = IntAttribOne(in, r);
         }
      } else {
         if (loc >= 64 || loc_map[loc] < 0)
            Refuse("fragment input without an iterator");
         r.reg = Reg::Pa(static_cast<uint8_t>(loc_map[loc]));
         r.f16 = loc_f16[loc];
         const unsigned base_comp = comp + loc_comp_off[loc];
         for (unsigned c = 0; c < 4; c++)
            r.swz[c] = static_cast<Ch>(base_comp + (c < in->num_components ? c : 0));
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
      if (key->stage == SGX_STAGE_FRAGMENT && out_map[loc] == 0 &&
          comp == 0 && mask == 0xf && !has_color &&
          key->fs.color_fmt == SGX_COLOR_U8888 && !DirectTargets()) {
         const Operand &raw = V(in->src[0].ssa).op;
         usse_blend hwb = {};
         if (raw.f16 && raw.mod == Mod::None && raw.swz == XYZW &&
             ((!key->fs.blend_enable && (key->fs.colormask & 0xf) == 0xf) ||
              HwBlend(key, &hwb))) {
            color = raw;
            Ref(color);
            color_f16 = true;
            has_color = true;
            return;
         }
      }
      if (key->gxp_mode && key->stage == SGX_STAGE_FRAGMENT &&
          nir_intrinsic_io_semantics(in).location != FRAG_RESULT_DEPTH &&
          out_map[loc] == 0 && comp == 0 && mask == 0xf && !has_color) {
         Operand raw = RawValue(in->src[0].ssa);
         if (raw.f16) {
            color = raw;
            Ref(color);
            color_f16 = true;
            has_color = true;
            return;
         }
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
            color_owned = false;
            Ref(color);
         } else {
            /* written in parts: gathered in a quad of its own */
            if (!has_color) {
               const float zero[4] = {0, 0, 0, 0};

               color = Fresh(4);
               color_owned = true;
               StoreOperand(color.reg, 0xf, ConstVec(zero, 4));
            } else if (!color_owned || color.quad < 0 || color.mod != Mod::None ||
                       color.swz != XYZW) {
               Operand whole = Fresh(4);

               StoreOperand(whole.reg, 0xf, color);
               Unref(color);
               color = whole;
               color_owned = true;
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
      /* temp_only keeps r out of PrimAttr so h=1 cannot overwrite copy's pa0..pa1
       * while quad neighbors still read them in h=0 (non-divergent SYNCSTART hangs). */
      r = Fresh(n, true);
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
    * same here (except an early top-level sole kill in GXP mode, which ends
    * phase 0 immediately like psp2cgc). */
   case nir_intrinsic_terminate:
   case nir_intrinsic_terminate_if:
   case nir_intrinsic_demote:
   case nir_intrinsic_demote_if: {
      const bool is_if = in->intrinsic == nir_intrinsic_terminate_if ||
                         in->intrinsic == nir_intrinsic_demote_if;
      if (in == early_kill_instr && is_if) {
         nir_def *c = in->src[0].ssa;
         BeforeBranch(c);
         Val &v = V(c);
         if (v.pending && CanInvertCmp(v.cmp, key->gxp_mode)) {
            Cmp inv = InvertCmp(v.cmp);
            CmpPrepare(inv);
            CmpTest(inv, 1, 0);
         } else {
            Operand kv = InRegisters(Value(c), 1);
            e.Test(Cond::Eq, 1, {PairOf(kv.reg, kv.swz[0])},
                   static_cast<uint8_t>(static_cast<unsigned>(kv.swz[0]) & 1), ConstZero, true);
            Unref(kv);
         }
         const uint32_t ctl[2] = {0xe000, 0};
         kill_sa = SaLiteral(ctl, 2);
         e.KillUnlessP1();
         e.NopAfterKill();
         e.PhaseStart();
         e.Phas(true);
         sh->uses_kill = true;
         early_killed = true;
         has_kill = true;
         return;
      }
      FlushWait();
      if (use_p1_kills) {
         const Pred p = p1_inited ? Pred::P1 : Pred::None;
         if (is_if && V(in->src[0].ssa).pending &&
             CanInvertCmp(V(in->src[0].ssa).cmp, key->gxp_mode) &&
             (p == Pred::None || V(in->src[0].ssa).cmp.chain != 1)) {
            Cmp inv = InvertCmp(V(in->src[0].ssa).cmp);
            CmpPrepare(inv);
            CmpTest(inv, 1, 0, p);
         } else if (!is_if) {
            e.Test(Cond::Ne, 1, ConstZero, 0, ConstZero, true, p);
         } else {
            Operand k = InRegisters(Value(in->src[0].ssa), 1);
            e.Test(Cond::Eq, 1, {PairOf(k.reg, k.swz[0])},
                   static_cast<uint8_t>(static_cast<unsigned>(k.swz[0]) & 1), ConstZero, true, p);
            Unref(k);
         }
         p1_inited = true;
         has_kill = true;
         return;
      }
      Operand k;
      if (!is_if) {
         const float one[4] = {1, 1, 1, 1};

         k = ConstVec(one, 1);
      } else {
         k = Value(in->src[0].ssa);
         Ref(k);
      }
      if (has_kill) {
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

   case nir_intrinsic_load_constant: {
      const unsigned n = in->def.num_components;
      const unsigned base_bytes = nir_intrinsic_base(in);
      if (!s->constant_data || in->def.bit_size != 32 || (base_bytes & 3u) != 0)
         Refuse("unsupported load_constant form");
      nir_const_value *cv = nir_src_as_const_value(in->src[0]);
      if (cv) {
         const unsigned off = base_bytes + cv[0].u32;
         if (off + n * 4u > s->constant_data_size)
            Refuse("load_constant out of bounds");
         float fv[4] = {};
         memcpy(fv, static_cast<const uint8_t *>(s->constant_data) + off, n * 4u);
         Define(&in->def, ConstVec(fv, n));
         return;
      }
      if (const_data_sa < 0)
         Refuse("dynamic load_constant without SA table");
      const unsigned cwords = (s->constant_data_size + 3u) / 4u;
      const unsigned base_words = base_bytes / 4u;
      if (base_words + n > cwords)
         Refuse("load_constant out of bounds");
      const unsigned max_word_off = cwords - base_words - n;
      const unsigned base_sa = static_cast<unsigned>(const_data_sa) + base_words;
      if (base_sa + (cwords - base_words) > 128u)
         Refuse("load_constant SA range > 128");
      /* Unwrap byte-offset scaling (idx << k or idx * c) directly into index1's multiplier
       * (unless off_def was hoisted into the secondary program, in which case its inputs are not
       * defined in primary). */
      nir_def *off_def = in->src[0].ssa;
      nir_def *idx_def = nullptr;
      uint8_t idx_comp = 0;
      uint8_t mul = 1;
      const bool off_in_sec = !in_secondary && !sec_state.empty() &&
                              off_def->index < sec_state.size() &&
                              sec_state[off_def->index] != SecState::None;
      if (!off_in_sec && nir_def_instr(off_def)->type == nir_instr_type_alu) {
         nir_alu_instr *oa = nir_instr_as_alu(nir_def_instr(off_def));
         if (oa->op == nir_op_ishl && nir_src_is_const(oa->src[1].src)) {
            const unsigned sh = nir_src_as_uint(oa->src[1].src) & 31u;
            if (sh >= 2 && sh <= 8) {
               idx_def = oa->src[0].src.ssa;
               idx_comp = oa->src[0].swizzle[0];
               mul = static_cast<uint8_t>(1u << (sh - 2u));
            }
         } else if (oa->op == nir_op_imul) {
            for (unsigned k = 0; k < 2; k++) {
               if (nir_src_is_const(oa->src[k].src)) {
                  const uint32_t c = nir_src_as_uint(oa->src[k].src);
                  if (c >= 4u && (c & 3u) == 0u && (c / 4u) <= 127u) {
                     idx_def = oa->src[1 - k].src.ssa;
                     idx_comp = oa->src[1 - k].swizzle[0];
                     mul = static_cast<uint8_t>(c / 4u);
                     break;
                  }
               }
            }
         }
      }
      FlushWait();
      std::vector<Operand> tmps;
      Reg idx_reg;
      if (idx_def) {
         idx_reg = IntWork(IntReg(Value(idx_def), idx_comp), tmps);
      } else {
         Operand woff = Fresh(1);
         e.Bitwise(BwOp::Shr, woff.reg, IOp::R(IntReg(Value(off_def), 0)), IOp::Imm(2));
         idx_reg = woff.reg;
         tmps.push_back(woff);
      }
      if (key->robust) {
         const float fl = 0.0f;
         const float fh = static_cast<float>(idx_def ? (max_word_off / mul) : max_word_off);
         Operand fidx = IntToFloat(Operand{idx_reg, XXXX}, 1, false);
         Operand lo = Binary(VecOp::Max, fidx, ConstVec(&fl, 1), 1);
         Unref(fidx);
         Operand hi = Binary(VecOp::Min, lo, ConstVec(&fh, 1), 1);
         Unref(lo);
         Operand clamped = Fresh(1);
         PackLow16(clamped.reg, hi.reg);
         Unref(hi);
         idx_reg = clamped.reg;
         tmps.push_back(clamped);
      }
      r = Fresh(n);
      e.LoadSaIndexed(r.reg, idx_reg, mul, static_cast<uint8_t>(base_sa), static_cast<uint8_t>(n));
      for (Operand &t : tmps)
         Unref(t);
      Define(&in->def, r);
      return;
   }

   /* the registers phis became (Run, nir_convert_from_ssa): a quad each
    * for the whole program, since loops read them round after round */
   case nir_intrinsic_decl_reg:
      if (nir_intrinsic_num_array_elems(in) ||
          (nir_intrinsic_bit_size(in) != 32 && nir_intrinsic_bit_size(in) != 16))
         Refuse("register array or not 16/32 bits");
      r = Fresh(nir_intrinsic_num_components(in));
      quad_is_phi[r.quad] = true;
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
      if (CanAliasLoadReg(in)) {
         r = V(in->src[0].ssa).op;
         Ref(r);
         Define(&in->def, r);
         return;
      }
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
   wait_has_other = true;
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
   /* 32-bit integer channels raw; USSE2 SMP fconv=2 is not F16, so non-PDS
    * reads always use F32 (fconv=3). */
   const uint8_t fconv =
      kind == SGX_TEX_RAW || kind == SGX_TEX_RAW_1010102 || kind == SGX_TEX_RAW_PLANES ? 0 : 3;
   r = Fresh(4);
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
   wait_has_other = true;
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
      /* SGX_SA_TEX_BIAS (sampler lod_bias) or SGX_SA_TEX_BORDER (sgx_nir.c) */
      Operand r;

      if (tex->texture_index >= SGX_MAX_SAMPLERS)
         Refuse("sampler unit out of range");
      r = TexWords((tex->backend_flags & SGX_TEX_LOD_BIAS) ? SGX_SA_TEX_BIAS : SGX_SA_TEX_BORDER,
                   tex->texture_index, 2);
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
      kind == SGX_TEX_RAW || kind == SGX_TEX_RAW_PLANES ||
      kind == SGX_TEX_RAW_1010102 || kind == SGX_TEX_RAW_U8X4 ? 0 : 3;
   const bool planes = kind == SGX_TEX_PLANES || kind == SGX_TEX_RAW_PLANES;

   /* the PDS read it: the texel is waiting in pa */
   if (issued) {
      Operand texel;

      if (key->gxp_mode) {
         const int pi = GxpPdsIndex(tex);
         const GxpPdsEntry &pe = gxp_pds[static_cast<size_t>(pi)];
         texel.reg = Reg::Pa(pe.pa_base);
         texel.swz = XYZW;
         if (pe.format == 1)
            texel.f16 = true;
         if (kind == SGX_TEX_RAW_U8X4)
            DefineTexel(tex, texel);
         else
            Define(&tex->def, texel);
         return;
      }
      const int pi = FsPdsIndex(tex);
      const FsPdsEntry &pe = fs_pds[static_cast<size_t>(pi)];
      texel.reg = Reg::Pa(pe.pa_base);
      texel.swz = XYZW;
      texel.f16 = pe.f16;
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
      bool need_flush = wait_pending && (wait_has_other || pending_loads >= 4);
      if (!need_flush && wait_pending && !pending_load_quads.empty()) {
         for (unsigned i = 0; i < tex->num_srcs; i++) {
            const nir_tex_src_type t = tex->src[i].src_type;
            if (t != nir_tex_src_coord && t != nir_tex_src_bias && t != nir_tex_src_lod)
               continue;
            const int sq = V(tex->src[i].src.ssa).op.quad;
            if (sq >= 0 && std::find(pending_load_quads.begin(), pending_load_quads.end(), sq) !=
                              pending_load_quads.end()) {
               need_flush = true;
               break;
            }
         }
      }
      if (need_flush)
         FlushWait();
      const bool nolod_cube =
         key->stage == SGX_STAGE_FRAGMENT && tex->texture_index < SGX_MAX_SAMPLERS &&
         (key->fs.nolod_tex_mask & (1u << tex->texture_index)) && tex->op == nir_texop_tex;
      const bool cube_mip_nearest =
         key->stage == SGX_STAGE_FRAGMENT && !replace && !nolod_cube &&
         tex->op == nir_texop_tex && tex->texture_index < SGX_MAX_SAMPLERS &&
         (key->tex.mip_nearest & (1u << tex->texture_index));
      Operand copy = Fresh(3), level;

      StoreOperand(copy.reg, 0x7, coord);
      if (tex->op == nir_texop_txb)
         level = BiasLevel(tex);
      else if (replace)
         level = ExplicitLevel(tex);
      else if (cube_mip_nearest) {
         /* Strictly below 0.5 (31/64, exact in f16/f32) so GL ES 3.0's
          * ceil(lod + 0.5) - 1 ties stay on the lower level (e.g. Level 3 stays 3),
          * with 4x more headroom than 127/256 for cubemap face edge ties. */
         const float half = 0.484375f;

         level = Fresh(1, true);
         StoreOperand(level.reg, 0x1, ConstVec(&half, 1));
      }
      r = Fresh(4);
      if (replace) {
         e.SampleCubeLod(r.reg, copy.reg, static_cast<uint8_t>(SaSampler(tex->texture_index, tex->backend_flags & SGX_TEX_FETCH)),
                         level.reg, 0, fconv);
      } else {
         e.SampleCube(r.reg, copy.reg, static_cast<uint8_t>(SaSampler(tex->texture_index, tex->backend_flags & SGX_TEX_FETCH)), 0,
                      (tex->op == nir_texop_txb || cube_mip_nearest) ? &level.reg : nullptr,
                      fconv, nolod_cube);
      }
      wait_pending = true;
      if (r.quad >= 0) {
         wait_has_other = false;
         pending_loads++;
         pending_load_quads.push_back(r.quad);
      } else {
         wait_has_other = true;
      }
      if (tex->op == nir_texop_txb || cube_mip_nearest || replace)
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
   const bool raw_single_word =
      !planes && fconv == 0 &&
      (kind == SGX_TEX_RAW_U8X4 || kind == SGX_TEX_RAW_1010102 ||
       (key->gxp_mode && kind == SGX_TEX_RAW));
   r = Fresh(raw_single_word ? 2 : 4, false, !raw_single_word);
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
      Operand hi = Fresh(4, false, true), lod0;

      if (tex->op == nir_texop_txl) {
         lod0 = ExplicitLevel(tex);
      } else if (vertex) {
         const float zero = 0.0f;

         lod0 = Fresh(1, true);
         FlushWait();
         StoreOperand(lod0.reg, 0x1, ConstVec(&zero, 1));
      }
      if (tex->is_array) {
         /* a layer (a 16-byte cube's face, sgx_nir.c lower_cube_layers): its state, and
          * the same words with the second plane's address, both read at one level */
         Operand st = ArrayState(tex, layered), st1 = Fresh(4, false, true), d = Fresh(1), grad;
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

            grad = Fresh(4, false, true);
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
         Operand grad = Fresh(4, false, true);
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
   } else if (tex->is_array &&
              (replace ||
               (key->stage == SGX_STAGE_FRAGMENT && tex->texture_index < SGX_MAX_SAMPLERS &&
                (key->fs.nolod_tex_mask & (1u << tex->texture_index)) &&
                tex->op == nir_texop_tex))) {
      /* a named level (or single-level nolod array at LOD 0) with the layer's state: no gradients */
      Operand st = PointState(tex, ArrayState(tex, layered));
      Operand lod = ExplicitLevel(tex);

      e.Sample2DLodState(r.reg, at, st.reg, lod.reg, 0, fconv);
      Unref(lod);
      Unref(st);
   } else if (tex->is_array) {
      /* The state is each instance's, so the level comes from gradients,
       * as the PowerVR compiler reads arrays (ExpandConditionalTextureSamples) */
      Operand st = ArrayState(tex, layered);
      Operand grad = Fresh(4, false, true);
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
      Operand grad = Fresh(4, false, true);

      FlushWait();
      StoreOperand(grad.reg, 0x3,
                   Value(tex->src[nir_tex_instr_src_index(tex, nir_tex_src_ddx)].src.ssa));
      StoreOperand(grad.reg, 0xc,
                   Value(tex->src[nir_tex_instr_src_index(tex, nir_tex_src_ddy)].src.ssa), 2);
      e.Sample2DGrad(r.reg, at, static_cast<uint8_t>(SaSampler(tex->texture_index, tex->backend_flags & SGX_TEX_FETCH)),
                     grad.reg, 0, fconv);
      Unref(grad);
   } else if (key->stage == SGX_STAGE_FRAGMENT && tex->texture_index < SGX_MAX_SAMPLERS &&
              (key->fs.nolod_tex_mask & (1u << tex->texture_index)) &&
              tex->sampler_dim == GLSL_SAMPLER_DIM_2D && !tex->is_array &&
              tex->op == nir_texop_tex) {
      if (divergent) {
         /* Per-instance shader: use LOD replace (l=2, 0.0f) so hardware never waits on 2x2 block. */
         Operand lod = ExplicitLevel(tex);
         e.Sample2D(r.reg, at,
                    static_cast<uint8_t>(SaSampler(tex->texture_index, tex->backend_flags & SGX_TEX_FETCH)),
                    &lod.reg, 0, false, fconv);
         Unref(lod);
      } else {
         e.Sample2DPoint(r.reg, at,
                         static_cast<uint8_t>(SaSampler(tex->texture_index, tex->backend_flags & SGX_TEX_FETCH)),
                         0, 4, fconv);
      }
   } else if (divergent) {
      /* Instances that run on their own reach a read at different times,
       * and the hardware's own level waits for the 2x2 block (a read like
       * that hung the GPU, DevKit flow1). psp2cgc's sync section instead:
       * a nop with SYNCEND, the 2x2 block's gradients together (SYNCSTART
       * on the first), the level from them. Here at the top level or in a
       * per-pixel loop (HoistGradients), whose exits carry SYNCEND (CfJump). */
      Operand grad = Fresh(4, false, true);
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
   if (raw_single_word)
      e.SetLastSampleMask(0x3);
   wait_pending = true;
   wait_has_other = true;
   Unref(coord);
   DefineTexel(tex, r);
}

/* A read's level for LOD replace in a temporary: txl's, else 0 (a vertex
 * program's texture(), GLSL ES 3.00 8.9) */
Operand
Tx::ExplicitLevel(nir_tex_instr *tex)
{
   Operand lod = Fresh(1, true);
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
   Operand bias = Fresh(1, true);
   Operand src = Value(tex->src[nir_tex_instr_src_index(tex, nir_tex_src_bias)].src.ssa);

   FlushWait();
   /* Non-divergent Cube txb takes hardware SMP lodm=1, which truncates like LOD replace;
    * add +0.5f when sampling nearest mipmap level (matches textures.md / sgx_nir_cube_lod). */
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE &&
       tex->texture_index < SGX_MAX_SAMPLERS &&
       (key->tex.mip_nearest & (1u << tex->texture_index))) {
      const float half = 0.5f;
      Operand adj = Binary(VecOp::Add, src, ConstVec(&half, 1), 1);

      StoreOperand(bias.reg, 0x1, adj);
      Unref(adj);
   } else {
      StoreOperand(bias.reg, 0x1, src);
   }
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
   } else if (key->tex.tex_kind[tex->texture_index] == SGX_TEX_RAW_U8X4) {
      /* raw U8U8U8U8 word in lane x: unpack only the read byte lanes into uint32 lanes */
      const Reg w = r.reg;
      const nir_component_mask_t read_mask = nir_def_components_read(&tex->def);
      Operand v = Fresh(4);

      FlushWait();
      for (unsigned c = 0; c < 4; c++) {
         if (!(read_mask & (1u << c)))
            continue;
         const Reg d{v.reg.bank, static_cast<uint16_t>(v.reg.n + c)};

         if (c)
            e.Bitwise(BwOp::Shr, d, IOp::R(w), IOp::Imm(static_cast<uint8_t>(8 * c)));
         if (c < 3)
            e.Bitwise(BwOp::And, d, IOp::R(c ? d : w), IOp::R(IntLit(0xff)));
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
   st = Fresh(4, false, true);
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
      st = Fresh(4, false, true);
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

int
Tx::GxpPdsIndex(const nir_tex_instr *tex) const
{
   for (size_t i = 0; i < gxp_pds.size(); i++) {
      if (std::find(gxp_pds[i].texes.begin(), gxp_pds[i].texes.end(), tex) != gxp_pds[i].texes.end())
         return static_cast<int>(i);
   }
   return -1;
}

/* The PDS issued the read (FindPdsTex): its texel waits in pa */
int
Tx::FsPdsIndex(const nir_tex_instr *tex) const
{
   for (size_t i = 0; i < fs_pds.size(); i++) {
      for (const nir_tex_instr *t : fs_pds[i].texes) {
         if (t == tex)
            return static_cast<int>(i);
      }
   }
   return -1;
}

bool
Tx::Issued(const nir_tex_instr *tex) const
{
   if (key->gxp_mode)
      return GxpPdsIndex(tex) >= 0;
   return FsPdsIndex(tex) >= 0;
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
      if (pick->type == nir_instr_type_tex) {
         nir_tex_instr *tex = nir_instr_as_tex(pick);
         if (key->stage == SGX_STAGE_FRAGMENT && tex->op == nir_texop_tex &&
             tex->texture_index < SGX_MAX_SAMPLERS &&
             (key->fs.nolod_tex_mask & (1u << tex->texture_index)) &&
             (tex->sampler_dim == GLSL_SAMPLER_DIM_2D ||
              tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE)) {
            nir_builder b = nir_builder_at(nir_before_instr(pick));
            nir_tex_instr_add_src(tex, nir_tex_src_lod, nir_imm_float(&b, 0.0f));
            tex->op = nir_texop_txl;
            nir_progress(true, impl, nir_metadata_control_flow);
            continue;
         }
      }
      tried.push_back(pick);
      if (!Hoist(pick, before) && in_if) {
         if (key->gxp_mode && pick->type == nir_instr_type_tex) {
            /* Implicit derivatives inside divergent control flow are undefined by spec
             * and SYNCEND under a divergent if hangs SGX543; sample at LOD 0 instead. */
            nir_tex_instr *tex = nir_instr_as_tex(pick);
            nir_builder b = nir_builder_at(nir_before_instr(pick));
            nir_steal_tex_src(tex, nir_tex_src_bias);
            nir_tex_instr_add_src(tex, nir_tex_src_lod, nir_imm_float(&b, 0.0f));
            tex->op = nir_texop_txl;
            nir_progress(true, impl, nir_metadata_control_flow);
         } else {
            unhoisted.push_back(pick);
         }
      }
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
         nir_def *lod;

         if (key->stage == SGX_STAGE_FRAGMENT && tex->op == nir_texop_tex &&
             tex->texture_index < SGX_MAX_SAMPLERS &&
             (key->fs.nolod_tex_mask & (1u << tex->texture_index))) {
            lod = nir_imm_float(&b, 0.0f);
         } else {
            nir_def *dx, *dy;

            if (tex->op == nir_texop_txd) {
               dx = nir_steal_tex_src(tex, nir_tex_src_ddx);
               dy = nir_steal_tex_src(tex, nir_tex_src_ddy);
            } else {
               nir_def *p = tex->src[nir_tex_instr_src_index(tex, nir_tex_src_coord)].src.ssa;

               dx = nir_ddx(&b, p);
               dy = nir_ddy(&b, p);
            }
            lod = sgx_nir_cube_lod(&b, tex, dx, dy, key);
         }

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
                nir_instr_as_tex(instr)->op != nir_texop_txl &&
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
   for (unsigned i = 0; i < 64; i++) {
      loc_map[i] = out_map[i] = -1;
      loc_f16[i] = false;
      loc_comp_off[i] = 0;
   }
   for (unsigned i = 0; i < 256; i++)
      uniform_sa[i] = -1;

   if (key->stage == SGX_STAGE_FRAGMENT && key->gxp_mode) {
      /* In GXP mode, emit only inputs still read after PDS promotion, then PDS
       * non-dependent texture queries (4-word F32x4 before 1-word raw U32 so all
       * F32x4 texels land on even PA registers). */
      uint64_t used_locs = 0;
      nir_foreach_block(block, nir_shader_get_entrypoint(s)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            if (in->intrinsic == nir_intrinsic_load_input) {
               const unsigned l = static_cast<unsigned>(nir_intrinsic_base(in)) + ConstOffset(&in->src[0]);
               if (l < 64)
                  used_locs |= 1ull << l;
            }
         }
      }
      nir_foreach_shader_in_variable(var, s) {
         const unsigned loc = var->data.driver_location;
         const unsigned slot = var->data.location;
         if (loc >= 64)
            Refuse("input location out of range");
         if (slot == VARYING_SLOT_PNTC || slot == VARYING_SLOT_FACE)
            continue;
         if (!(used_locs & (1ull << loc)))
            continue;
         if (sh->num_varyings >= SGX_MAX_VARYINGS)
            Refuse("too many varyings");
         const uint8_t words = VaryingWords(var);
         sh->varyings[sh->num_varyings].slot = static_cast<uint8_t>(slot);
         sh->varyings[sh->num_varyings].components = words;
         sh->num_varying_words += words;
         sh->num_varyings++;
         loc_map[loc] = static_cast<int>(sh->num_pa_issued);
         sh->num_pa_issued += words;
      }
      std::stable_sort(gxp_pds.begin(), gxp_pds.end(),
                       [](const GxpPdsEntry &a, const GxpPdsEntry &b) {
                          return a.pa_words > b.pa_words;
                       });
      sh->gxp_num_pds_tex = 0;
      for (GxpPdsEntry &pe : gxp_pds) {
         pe.pa_base = static_cast<uint8_t>(sh->num_pa_issued);
         sh->num_pa_issued += pe.pa_words;
         sh->gxp_pds_tex[sh->gxp_num_pds_tex++] = {
            pe.unit, pe.coord_slot, pe.pa_base, pe.pa_words, pe.format,
         };
      }
      nir_foreach_shader_out_variable(var, s) {
         const unsigned loc = var->data.driver_location;
         const int rt = var->data.location == FRAG_RESULT_COLOR ? 0 :
                        static_cast<int>(var->data.location) - FRAG_RESULT_DATA0;
         if (loc >= 64 || rt < 0 || rt >= SGX_MAX_RTS)
            continue;
         if (var->data.location == FRAG_RESULT_COLOR)
            color_all = static_cast<int>(loc);
         for (unsigned i = 0; i < glsl_count_attribute_slots(var->type, false); i++)
            if (loc + i < 64 && rt + i < SGX_MAX_RTS)
               out_map[loc + i] = rt + static_cast<int>(i);
      }
   } else if (key->stage == SGX_STAGE_FRAGMENT) {
      /* Emit all used varyings as USE iterators first, then all PDS-issued
       * texels in fs_pds[] order. */
      uint64_t read_locs = 0;
      bool loc_f16_ok[64];
      bool loc_store_out[64] = {};
      uint8_t loc_var_count[64] = {};
      uint8_t loc_max_comp[64] = {};
      std::fill_n(loc_f16_ok, 64, true);
      const bool u8_color_out = key->fs.color_fmt == SGX_COLOR_U8888 && !DirectTargets();
      nir_foreach_block(block, nir_shader_get_entrypoint(s)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            if (in->intrinsic == nir_intrinsic_load_input) {
               const unsigned l = static_cast<unsigned>(nir_intrinsic_base(in)) +
                                  ConstOffset(&in->src[0]);
               if (l < 64) {
                  read_locs |= 1ull << l;
                  const unsigned end_c = nir_intrinsic_component(in) + in->num_components;
                  if (end_c > loc_max_comp[l])
                     loc_max_comp[l] = static_cast<uint8_t>(end_c);
                  if (in->def.bit_size == 16)
                     continue;
                  if (in->def.bit_size != 32 || list_is_empty(&in->def.uses)) {
                     loc_f16_ok[l] = false;
                     continue;
                  }
                  nir_foreach_use_including_if(src, &in->def) {
                     if (nir_src_is_if(src)) {
                        loc_f16_ok[l] = false;
                        break;
                     }
                     nir_instr *ui = nir_src_use_instr(src);
                     if (ui->type == nir_instr_type_alu) {
                        const nir_op op = nir_instr_as_alu(ui)->op;
                        if (op != nir_op_f2f16 && op != nir_op_f2f16_rtne &&
                            op != nir_op_f2f16_rtz) {
                           loc_f16_ok[l] = false;
                           break;
                        }
                     } else if (u8_color_out && ui->type == nir_instr_type_intrinsic &&
                                nir_instr_as_intrinsic(ui)->intrinsic == nir_intrinsic_store_output) {
                        loc_store_out[l] = true;
                     } else {
                        loc_f16_ok[l] = false;
                        break;
                     }
                  }
               }
            }
         }
      }
      nir_foreach_shader_in_variable(var, s) {
         if (var->data.driver_location < 64)
            loc_var_count[var->data.driver_location]++;
      }
      int var_idx[64];
      std::fill_n(var_idx, 64, -1);
      sh->pds_varying_used_mask = 0;
      sh->num_pds_tex = 0;

      /* Collect fragment inputs so pairs of eligible 2D mediump/lowp float
       * varyings can be emitted consecutively as 1 PA word each (2 PA words
       * total, keeping all PA allocations even-aligned and addressing the
       * second member via .zw of the shared even PA pair). */
      struct FsInCand {
         unsigned loc, slot;
         uint8_t words;
         bool use;
         bool f16_4d;
         bool f16_2d;
      };
      std::vector<FsInCand> cands;
      unsigned f16_2d_total = 0;
      nir_foreach_shader_in_variable(var, s) {
         const unsigned loc = var->data.driver_location;
         const unsigned slot = var->data.location;

         if (loc >= 64)
            Refuse("input location out of range");
         /* gl_FragCoord is an iterator like a varying's, of the pixel's
          * position (the draw issues it from DOUTI USEISSUE_POSITION) */
         if (slot == VARYING_SLOT_PNTC || slot == VARYING_SLOT_FACE)
            continue;           /* an error where it is read */
         const uint8_t words = VaryingWords(var);
         bool is_pds_loc = false;
         for (const FsPdsEntry &pe : fs_pds)
            is_pds_loc |= (pe.loc == loc);
         const bool use = !is_pds_loc || ((read_locs & (1ull << loc)) != 0);
         const bool is_float_vec = glsl_type_is_vector_or_scalar(var->type) &&
                                   glsl_type_is_float(glsl_get_scalar_type(var->type));
         const bool f16_prec = var->data.precision == GLSL_PRECISION_MEDIUM ||
                               var->data.precision == GLSL_PRECISION_LOW;
         const bool f16_base = use &&
                               slot != VARYING_SLOT_POS &&
                               var->data.location_frac == 0 && loc_var_count[loc] == 1 &&
                               is_float_vec && var->data.interpolation != INTERP_MODE_FLAT &&
                               (read_locs & (1ull << loc)) != 0 &&
                               loc_f16_ok[loc] && (!loc_store_out[loc] || f16_prec);
         const bool f16_4d = f16_base && words == 4;
         const bool f16_2d = f16_base && words == 2 && loc_max_comp[loc] <= 2;
         if (f16_2d)
            f16_2d_total++;
         cands.push_back({loc, slot, words, use, f16_4d, f16_2d});
      }
      const unsigned f16_2d_pair_limit = (f16_2d_total / 2) * 2;
      std::vector<const FsInCand *> f16_2d_paired;
      f16_2d_paired.reserve(f16_2d_pair_limit);
      auto emit_varying = [&](const FsInCand &c, bool use_f16, uint8_t comp_off, int forced_pa) {
         if (sh->num_varyings >= SGX_MAX_VARYINGS)
            Refuse("too many varyings");
         const unsigned vi = sh->num_varyings;
         sh->varyings[vi].slot = static_cast<uint8_t>(c.slot);
         sh->varyings[vi].components = c.words;
         sh->varyings[vi].f16 = use_f16 ? 1 : 0;
         sh->num_varying_words += c.words;
         sh->num_varyings++;
         var_idx[c.loc] = static_cast<int>(vi);
         if (c.use) {
            loc_f16[c.loc] = use_f16;
            loc_comp_off[c.loc] = comp_off;
            sh->pds_varying_used_mask |= 1u << vi;
            loc_map[c.loc] = forced_pa >= 0 ? forced_pa : static_cast<int>(sh->num_pa_issued);
            sh->num_pa_issued += use_f16 ? (c.words + 1) / 2 : c.words;
         }
      };
      for (const FsInCand &c : cands) {
         if (c.f16_2d && f16_2d_paired.size() < f16_2d_pair_limit) {
            f16_2d_paired.push_back(&c);
            continue;
         }
         emit_varying(c, c.f16_4d, 0, -1);
      }
      for (size_t pi = 0; pi + 1 < f16_2d_paired.size(); pi += 2) {
         const int pair_pa = static_cast<int>(sh->num_pa_issued);
         emit_varying(*f16_2d_paired[pi], true, 0, pair_pa);
         emit_varying(*f16_2d_paired[pi + 1], true, 2, pair_pa);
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
       * (one under a colour mask of 0 takes none). Allocate before PDS texels so all USE
       * iterators precede all texture-only DOUTIs in PA order. */
      if (PixelAddressed()) {
         nir_foreach_shader_in_variable(var, s)
            if (var->data.location == VARYING_SLOT_POS && var->data.driver_location < 64)
               pos_pa = loc_map[var->data.driver_location];
         if (pos_pa < 0) {
            if (sh->num_varyings >= SGX_MAX_VARYINGS)
               Refuse("too many varyings");
            const unsigned vi = sh->num_varyings;
            sh->varyings[vi].slot = VARYING_SLOT_POS;
            sh->varyings[vi].components = 4;
            sh->num_varying_words += 4;
            sh->num_varyings++;
            sh->pds_varying_used_mask |= 1u << vi;
            pos_pa = static_cast<int>(sh->num_pa_issued);
            sh->num_pa_issued += 4;
         }
      }
      for (FsPdsEntry &pe : fs_pds) {
         if (pe.loc >= 64 || var_idx[pe.loc] < 0)
            Refuse("PDS texture varying missing");
         pe.pa_base = static_cast<uint8_t>(sh->num_pa_issued);
         const unsigned tw = pe.raw ? 1u : (pe.f16 ? 2u : 4u);
         sh->num_pa_issued += tw;
         sh->pds_tex[sh->num_pds_tex++] = {
            static_cast<uint8_t>(var_idx[pe.loc]),
            pe.unit,
            static_cast<uint8_t>(pe.f16 ? 1 : 0),
            static_cast<uint8_t>(pe.raw ? 1 : 0),
            pe.pa_base,
         };
      }
      if (pds_raw_fast && (fs_pds.empty() || fs_pds[0].pa_base != 0))
         pds_raw_fast = false;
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

   if (ci < 0 ||
       (tex->sampler_dim != GLSL_SAMPLER_DIM_2D &&
        tex->sampler_dim != GLSL_SAMPLER_DIM_EXTERNAL) ||
       tex->is_array || tex->is_shadow || tex->texture_index >= SGX_MAX_SAMPLERS ||
       (key->tex.tex_kind[tex->texture_index] > SGX_TEX_WIDE &&
        !(key->gxp_mode && (key->tex.tex_kind[tex->texture_index] == SGX_TEX_RAW_U8X4 ||
                            key->tex.tex_kind[tex->texture_index] == SGX_TEX_RAW))))
      return -1;
   if (tex->op == nir_texop_txl) {
      if (!(key->tex.tex_no_mip & (1u << tex->texture_index)) ||
          nir_tex_instr_src_index(tex, nir_tex_src_offset) >= 0 ||
          nir_tex_instr_src_index(tex, nir_tex_src_bias) >= 0)
         return -1;
      const int li = nir_tex_instr_src_index(tex, nir_tex_src_lod);
      if (li < 0 || !nir_src_is_const(tex->src[li].src) ||
          nir_src_as_float(tex->src[li].src) != 0.0f)
         return -1;
   } else if (tex->op != nir_texop_tex) {
      return -1;
   }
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
      if (var->data.driver_location == loc) {
         if (key->gxp_mode) {
            return (var->data.location >= VARYING_SLOT_VAR0 &&
                    var->data.location < VARYING_SLOT_VAR0 + 10)
                      ? static_cast<int>(loc)
                      : -1;
         }
         return var->data.location == VARYING_SLOT_POS ||
                var->data.location == VARYING_SLOT_PNTC ||
                var->data.location == VARYING_SLOT_FACE ? -1 : static_cast<int>(loc);
      }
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
   if (key->gxp_mode) {
      /* Promote unconditional 2D texture reads of interpolated TexCoord0..9
       * (including inside single-trip nir_lower_returns wrapper loops)
       * into hardware GXP non-dependent PDS queries (up to SGX_MAX_PDS_TEX). */
      std::function<bool(struct exec_list *)> has_continue = [&](struct exec_list *list) -> bool {
         foreach_list_typed(nir_cf_node, n, node, list) {
            if (n->type == nir_cf_node_block) {
               nir_foreach_instr(inst, nir_cf_node_as_block(n)) {
                  if (inst->type == nir_instr_type_jump &&
                      nir_instr_as_jump(inst)->type == nir_jump_continue)
                     return true;
               }
            } else if (n->type == nir_cf_node_if) {
               nir_if *nif = nir_cf_node_as_if(n);
               if (has_continue(&nif->then_list) || has_continue(&nif->else_list))
                  return true;
            }
         }
         return false;
      };
      std::function<void(struct exec_list *)> collect_list = [&](struct exec_list *list) {
         foreach_list_typed(nir_cf_node, node, node, list) {
            if (node->type == nir_cf_node_loop) {
               nir_loop *loop = nir_cf_node_as_loop(node);
               if (!has_continue(&loop->body))
                  collect_list(&loop->body);
               continue;
            }
            if (node->type != nir_cf_node_block)
               continue;
            nir_block *block = nir_cf_node_as_block(node);
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_tex)
                  continue;
               nir_tex_instr *tex = nir_instr_as_tex(instr);
               const int loc = PdsTexInput(tex);
               if (loc < 0)
                  continue;
               uint8_t coord_slot = 0;
               nir_foreach_shader_in_variable(var, s) {
                  if (var->data.driver_location == static_cast<unsigned>(loc)) {
                     coord_slot = static_cast<uint8_t>(var->data.location);
                     break;
                  }
               }
               if (coord_slot < VARYING_SLOT_VAR0 || coord_slot >= VARYING_SLOT_VAR0 + 10)
                  continue;
               int existing = -1;
               for (size_t i = 0; i < gxp_pds.size(); i++) {
                  if (gxp_pds[i].unit == tex->texture_index && gxp_pds[i].coord_slot == coord_slot) {
                     existing = static_cast<int>(i);
                     break;
                  }
               }
               if (existing >= 0) {
                  gxp_pds[static_cast<size_t>(existing)].texes.push_back(tex);
               } else if (gxp_pds.size() < SGX_MAX_PDS_TEX) {
                  const uint8_t tk = key->tex.tex_kind[tex->texture_index];
                  const bool is_raw = tk == SGX_TEX_RAW_U8X4 || tk == SGX_TEX_RAW;
                  GxpPdsEntry pe{};
                  pe.unit = static_cast<uint8_t>(tex->texture_index);
                  pe.coord_slot = coord_slot;
                  pe.pa_words = is_raw ? 1u : 4u;
                  pe.format = is_raw ? 2u : 0u;
                  pe.texes.push_back(tex);
                  gxp_pds.push_back(std::move(pe));
               }
            }
         }
      };
      collect_list(&impl->body);
      if (gxp_pds.empty())
         return;
      for (GxpPdsEntry &pe : gxp_pds) {
         for (nir_tex_instr *t : pe.texes)
            nir_tex_instr_remove_src(t, nir_tex_instr_src_index(t, nir_tex_src_coord));
      }
      nir_opt_dce(s);
      /* Promote a sole narrow PDS texel at pa0 to hardware F16 (2 PA words, format=1)
       * when it flows directly (or via a single lane-replacing vec4) into TypeF16 output. */
      if (key->gxp_frag_f16 && gxp_pds.size() == 1 && gxp_pds[0].texes.size() == 1 &&
          gxp_pds[0].format == 0 && key->tex.tex_kind[gxp_pds[0].unit] == SGX_TEX_NARROW) {
         bool any_input_left = false;
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type == nir_instr_type_intrinsic &&
                   nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_input)
                  any_input_left = true;
            }
         }
         if (!any_input_left) {
            nir_tex_instr *tex = gxp_pds[0].texes[0];
            auto is_color_out_store = [&](nir_instr *ui) -> bool {
               if (!ui || ui->type != nir_instr_type_intrinsic)
                  return false;
               nir_intrinsic_instr *st = nir_instr_as_intrinsic(ui);
               if (st->intrinsic != nir_intrinsic_store_output ||
                   nir_intrinsic_component(st) != 0 || st->num_components != 4 ||
                   (nir_intrinsic_write_mask(st) & 0xf) != 0xf)
                  return false;
               const unsigned out =
                  static_cast<unsigned>(nir_intrinsic_base(st)) + ConstOffset(&st->src[1]);
               nir_foreach_shader_out_variable(var, s) {
                  if (var->data.driver_location == out &&
                      (var->data.location == FRAG_RESULT_DATA0 ||
                       var->data.location == FRAG_RESULT_COLOR))
                     return true;
               }
               return false;
            };
            nir_instr *sole_user = nullptr;
            bool single_instr_user = true;
            nir_foreach_use_including_if(src, &tex->def) {
               if (nir_src_is_if(src)) {
                  single_instr_user = false;
                  break;
               }
               nir_instr *ui = nir_src_use_instr(src);
               if (!sole_user)
                  sole_user = ui;
               else if (sole_user != ui) {
                  single_instr_user = false;
                  break;
               }
            }
            bool use_f16_pds = false;
            if (single_instr_user && sole_user) {
               if (is_color_out_store(sole_user)) {
                  use_f16_pds = true;
               } else if (sole_user->type == nir_instr_type_alu &&
                          nir_instr_as_alu(sole_user)->op == nir_op_vec4 &&
                          nir_instr_as_alu(sole_user)->def.bit_size == 32 &&
                          list_is_singular(&nir_instr_as_alu(sole_user)->def.uses)) {
                  nir_alu_instr *va = nir_instr_as_alu(sole_user);
                  nir_src *vu = list_first_entry(&va->def.uses, nir_src, use_link);
                  if (!nir_src_is_if(vu) && is_color_out_store(nir_src_use_instr(vu))) {
                     bool ok = true;
                     unsigned kept = 0;
                     for (unsigned c = 0; c < 4; c++) {
                        if (va->src[c].src.ssa == &tex->def) {
                           if (va->src[c].swizzle[0] != c)
                              ok = false;
                           else
                              kept++;
                        }
                     }
                     use_f16_pds = ok && kept >= 2;
                  }
               }
            }
            if (use_f16_pds) {
               gxp_pds[0].pa_words = 2;
               gxp_pds[0].format = 1;
            }
         }
      }
      return;
   }
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_tex)
            continue;
         nir_tex_instr *tex = nir_instr_as_tex(instr);
         const int loc = PdsTexInput(tex);
         if (loc < 0)
            continue;
         int existing = -1;
         for (size_t i = 0; i < fs_pds.size(); i++) {
            if (fs_pds[i].loc == static_cast<unsigned>(loc) &&
                fs_pds[i].unit == tex->texture_index &&
                fs_pds[i].sampler == tex->sampler_index) {
               existing = static_cast<int>(i);
               break;
            }
         }
         if (existing >= 0) {
            fs_pds[static_cast<size_t>(existing)].texes.push_back(tex);
         } else if (fs_pds.size() < SGX_MAX_FS_PDS_TEX) {
            const bool f16 = (key->tex.tex_kind[tex->texture_index] == SGX_TEX_NARROW);
            unsigned pa_used = 0;
            for (const FsPdsEntry &e0 : fs_pds)
               pa_used += e0.f16 ? 2u : 4u;
            /* Keep PA pressure bounded for high unified-store occupancy when
             * expanding beyond 4 PDS DOUTT textures. */
            if (fs_pds.size() >= 4 && pa_used + (f16 ? 2u : 4u) > 20u)
               continue;
            FsPdsEntry pe{};
            pe.loc = static_cast<unsigned>(loc);
            pe.unit = static_cast<uint8_t>(tex->texture_index);
            pe.sampler = static_cast<uint8_t>(tex->sampler_index);
            pe.f16 = f16;
            pe.raw = false;
            pe.pa_base = 0;
            pe.texes.push_back(tex);
            fs_pds.push_back(std::move(pe));
         }
      }
   }
   if (fs_pds.empty())
      return;
   for (FsPdsEntry &pe : fs_pds) {
      for (nir_tex_instr *t : pe.texes) {
         nir_tex_instr_remove_src(t, nir_tex_instr_src_index(t, nir_tex_src_coord));
         const int li = nir_tex_instr_src_index(t, nir_tex_src_lod);
         if (li >= 0)
            nir_tex_instr_remove_src(t, li);
      }
   }
   nir_opt_dce(s);
   uint64_t read_locs = 0;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
         if (in->intrinsic == nir_intrinsic_load_input) {
            const unsigned l = static_cast<unsigned>(nir_intrinsic_base(in)) +
                               ConstOffset(&in->src[0]);
            if (l < 64)
               read_locs |= 1ull << l;
         }
      }
   }
   sh->pds_tex_unit = static_cast<int>(fs_pds[0].unit);
   sh->pds_tex_coord_read = (fs_pds[0].loc < 64) && ((read_locs & (1ull << fs_pds[0].loc)) != 0);
   sh->pds_tex_f16 = fs_pds[0].f16;

   /* Raw PDS_FCONV_NONE U8888 SOP2 fast path for Skia/HWUI/Chromium pass-through
    * and tinted quads (1 PA word, 0 temps, 1-2 USSE2 instructions). Excludes ETC1
    * and sRGB via key->tex.tex_raw_u8888. */
   usse_blend hwb = {};
   const bool raw_blend_ok =
      (!key->fs.blend_enable && (key->fs.colormask & 0xf) == 0xf) || HwBlend(key, &hwb);
   nir_tex_instr *sole_tex = (fs_pds.size() == 1 && fs_pds[0].texes.size() == 1)
                                ? fs_pds[0].texes[0]
                                : nullptr;
   if (sole_tex && !sh->pds_tex_coord_read && read_locs == 0 &&
       sole_tex->num_srcs == 0 && sole_tex->sampler_dim == GLSL_SAMPLER_DIM_2D &&
       (key->tex.tex_raw_u8888 & (1u << sole_tex->texture_index)) &&
       key->fs.color_fmt == SGX_COLOR_U8888 && !DirectTargets() &&
       !SampleRate() && !SampleBlend() && raw_blend_ok &&
       !s->info.fs.uses_discard && !s->info.writes_memory &&
       key->fs.clip_dist_mask == 0 && exec_list_length(&impl->body) == 1) {
      nir_block *blk = nir_start_block(impl);
      nir_intrinsic_instr *store = nullptr;
      bool clean = true;
      unsigned num_stores = 0, num_tex = 0;

      nir_foreach_instr(instr, blk) {
         if (instr->type == nir_instr_type_tex) {
            num_tex++;
         } else if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            if (in->intrinsic == nir_intrinsic_store_output) {
               store = in;
               num_stores++;
            } else if (in->intrinsic != nir_intrinsic_load_uniform) {
               clean = false;
            }
         }
      }
      if (clean && num_stores == 1 && num_tex == 1 && store &&
          nir_intrinsic_write_mask(store) == 0xf && store->num_components == 4 &&
          (nir_intrinsic_io_semantics(store).location == FRAG_RESULT_COLOR ||
           nir_intrinsic_io_semantics(store).location == FRAG_RESULT_DATA0)) {
         nir_def *out_def = store->src[0].ssa;
         if (out_def == &sole_tex->def) {
            fs_pds[0].raw = true;
            fs_pds[0].f16 = false;
            sh->pds_tex_raw = true;
            sh->pds_tex_f16 = false;
            pds_raw_fast = true;
            pds_raw_tint_slot = -1;
            return;
         }
         if (key->fs.tint_unorm && nir_def_instr(out_def)->type == nir_instr_type_alu) {
            nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(out_def));
            if (alu->op == nir_op_fmul && alu->def.num_components == 4 &&
                alu->def.bit_size == 32) {
               for (unsigned side = 0; side < 2; side++) {
                  if (alu->src[side].src.ssa != &sole_tex->def)
                     continue;
                  bool tex_id = true;
                  for (unsigned c = 0; c < 4; c++)
                     tex_id &= (alu->src[side].swizzle[c] == c);
                  if (!tex_id)
                     continue;
                  nir_instr *ui = nir_def_instr(alu->src[1 - side].src.ssa);
                  if (ui->type != nir_instr_type_intrinsic)
                     continue;
                  nir_intrinsic_instr *uin = nir_instr_as_intrinsic(ui);
                  if (uin->intrinsic != nir_intrinsic_load_uniform ||
                      uin->def.bit_size != 32 || !nir_src_is_const(uin->src[0]))
                     continue;
                  const unsigned slot =
                     static_cast<unsigned>(nir_intrinsic_base(uin)) + nir_src_as_uint(uin->src[0]);
                  if (slot >= 256)
                     continue;
                  const uint8_t *uswz = alu->src[1 - side].swizzle;
                  int enc = -1;
                  if (uin->num_components == 4 &&
                      uswz[0] == 0 && uswz[1] == 1 && uswz[2] == 2 && uswz[3] == 3) {
                     enc = static_cast<int>(slot);
                  } else if (uswz[0] == uswz[1] && uswz[0] == uswz[2] && uswz[0] == uswz[3]) {
                     const unsigned comp = nir_intrinsic_component(uin) + uswz[0];
                     if (comp < 4)
                        enc = static_cast<int>(0x1000u | (comp << 8) | slot);
                  }
                  if (enc >= 0) {
                     fs_pds[0].raw = true;
                     fs_pds[0].f16 = false;
                     sh->pds_tex_raw = true;
                     sh->pds_tex_f16 = false;
                     pds_raw_fast = true;
                     pds_raw_tint_slot = enc;
                     return;
                  }
               }
            }
         }
      }
   }
}

bool
Tx::MatchPredAlu(const nir_alu_instr *sel, nir_alu_instr *&op_alu, unsigned &y_sel_idx,
                 unsigned &op_k_idx, bool &y_neg, bool &k_neg) const
{
   if (sel->op != nir_op_bcsel || sel->def.num_components != 1 || sel->def.bit_size != 32)
      return false;
   auto same_src = [](const nir_alu_src &a, const nir_alu_src &b) {
      return a.src.ssa == b.src.ssa && a.swizzle[0] == b.swizzle[0];
   };
   for (unsigned op_side = 1; op_side <= 2; op_side++) {
      const unsigned y_side = 3u - op_side;
      nir_def *od = sel->src[op_side].src.ssa;
      if (od->num_components != 1 || od->bit_size != 32 || !list_is_singular(&od->uses))
         continue;
      nir_instr *oi = nir_def_instr(od);
      if (oi->type != nir_instr_type_alu || oi->block != sel->instr.block)
         continue;
      nir_alu_instr *oa = nir_instr_as_alu(oi);
      if (oa->op != nir_op_fadd && oa->op != nir_op_fsub && oa->op != nir_op_fmul &&
          oa->op != nir_op_iadd && oa->op != nir_op_isub && oa->op != nir_op_ffma)
         continue;
      const nir_alu_src &ysrc = sel->src[y_side];
      if (oa->op == nir_op_ffma) {
         if (same_src(oa->src[2], ysrc)) {
            op_alu = oa;
            y_sel_idx = y_side;
            op_k_idx = 0;
            y_neg = false;
            k_neg = false;
            return true;
         }
         continue;
      }
      if (oa->op == nir_op_fadd || oa->op == nir_op_fmul || oa->op == nir_op_iadd) {
         for (unsigned s = 0; s < 2; s++) {
            if (same_src(oa->src[s], ysrc)) {
               op_alu = oa;
               y_sel_idx = y_side;
               op_k_idx = 1u - s;
               y_neg = false;
               k_neg = false;
               return true;
            }
            /* fadd(fneg(y), k) -> k - y (e.g. 1.0 - pos.x in obj_vert) */
            if (oa->op == nir_op_fadd) {
               nir_instr *ni = nir_def_instr(oa->src[s].src.ssa);
               if (ni->type == nir_instr_type_alu && nir_instr_as_alu(ni)->op == nir_op_fneg) {
                  const nir_alu_instr *nalu = nir_instr_as_alu(ni);
                  const uint8_t lane = oa->src[s].swizzle[0];
                  if (lane < nalu->def.num_components &&
                      nalu->src[0].src.ssa == ysrc.src.ssa &&
                      nalu->src[0].swizzle[lane] == ysrc.swizzle[0]) {
                     op_alu = oa;
                     y_sel_idx = y_side;
                     op_k_idx = 1u - s;
                     y_neg = true;
                     k_neg = false;
                     return true;
                  }
               }
            }
         }
      } else if (oa->op == nir_op_fsub || oa->op == nir_op_isub) {
         if (same_src(oa->src[0], ysrc)) {
            op_alu = oa;
            y_sel_idx = y_side;
            op_k_idx = 1;
            y_neg = false;
            k_neg = true;
            return true;
         }
         if (oa->op == nir_op_fsub && same_src(oa->src[1], ysrc)) {
            op_alu = oa;
            y_sel_idx = y_side;
            op_k_idx = 0;
            y_neg = true;
            k_neg = false;
            return true;
         }
      }
   }
   return false;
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
   /* Extra ref for normalized texture source bypassed directly by MatchPackU8Scale,
    * and skip emitting single-purpose bypassed ffma/fmul instructions (and their 255/0.5 lits). */
   pack_u8_skip.clear();
   unpack_u8_vec4.clear();
   if (!key->gxp_mode) {
      auto match_u8_byte = [](nir_def *d, unsigned comp, nir_def *&src_out, unsigned &comp_out,
                              unsigned &byte_out, std::vector<const nir_instr *> &ops,
                              nir_block *blk) -> bool {
         nir_instr *mi = nir_def_instr(d);
         if (mi->type != nir_instr_type_alu || mi->block != blk)
            return false;
         nir_alu_instr *ma = nir_instr_as_alu(mi);
         if (ma->op != nir_op_fmul || ma->def.bit_size != 32)
            return false;
         int u2f_idx = -1;
         for (int k = 0; k < 2; k++) {
            if (!nir_src_is_const(ma->src[k].src))
               continue;
            const uint32_t cb = nir_src_as_const_value(ma->src[k].src)[ma->src[k].swizzle[comp]].u32;
            if (cb == 0x3b808081u) { /* 1.0f / 255.0f */
               u2f_idx = 1 - k;
               break;
            }
         }
         if (u2f_idx < 0)
            return false;
         nir_instr *ui = nir_def_instr(ma->src[u2f_idx].src.ssa);
         if (ui->type != nir_instr_type_alu || ui->block != blk)
            return false;
         nir_alu_instr *ua = nir_instr_as_alu(ui);
         if (ua->op != nir_op_u2f32)
            return false;
         const unsigned uc = ma->src[u2f_idx].swizzle[comp];
         nir_instr *bi = nir_def_instr(ua->src[0].src.ssa);
         if (bi->type != nir_instr_type_alu || bi->block != blk)
            return false;
         nir_alu_instr *ba = nir_instr_as_alu(bi);
         const unsigned bc = ua->src[0].swizzle[uc];
         nir_def *packed = nullptr;
         unsigned packed_comp = 0;
         unsigned byte_idx = 0;
         if (ba->op == nir_op_ushr) {
            if (!nir_src_is_const(ba->src[1].src))
               return false;
            const unsigned sh = nir_src_as_const_value(ba->src[1].src)[ba->src[1].swizzle[bc]].u32;
            if (sh != 24u || ba->src[0].src.ssa->bit_size != 32)
               return false;
            packed = ba->src[0].src.ssa;
            packed_comp = ba->src[0].swizzle[bc];
            byte_idx = 3u;
         } else if (ba->op == nir_op_iand) {
            int mask_idx = -1;
            for (int k = 0; k < 2; k++) {
               if (!nir_src_is_const(ba->src[k].src))
                  continue;
               const uint32_t mv = nir_src_as_const_value(ba->src[k].src)[ba->src[k].swizzle[bc]].u32;
               if (mv == 0xffu) {
                  mask_idx = k;
                  break;
               }
            }
            if (mask_idx < 0)
               return false;
            nir_def *es = ba->src[1 - mask_idx].src.ssa;
            const unsigned ec = ba->src[1 - mask_idx].swizzle[bc];
            nir_instr *ei = nir_def_instr(es);
            if (ei->type == nir_instr_type_alu && nir_instr_as_alu(ei)->op == nir_op_ushr &&
                ei->block == blk) {
               nir_alu_instr *ea = nir_instr_as_alu(ei);
               if (!nir_src_is_const(ea->src[1].src))
                  return false;
               const unsigned sh =
                  nir_src_as_const_value(ea->src[1].src)[ea->src[1].swizzle[ec]].u32;
               if ((sh != 8u && sh != 16u && sh != 24u) || ea->src[0].src.ssa->bit_size != 32)
                  return false;
               packed = ea->src[0].src.ssa;
               packed_comp = ea->src[0].swizzle[ec];
               byte_idx = sh >> 3;
               ops.push_back(ei);
            } else if (es->bit_size == 32) {
               packed = es;
               packed_comp = ec;
               byte_idx = 0u;
            } else {
               return false;
            }
         } else {
            return false;
         }
         if (!packed || packed->bit_size != 32 || packed_comp >= packed->num_components)
            return false;
         ops.push_back(bi);
         ops.push_back(ui);
         ops.push_back(mi);
         src_out = packed;
         comp_out = packed_comp;
         byte_out = byte_idx;
         return true;
      };
      nir_foreach_block(block, nir_shader_get_entrypoint(s)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *vec = nir_instr_as_alu(instr);
            if (vec->op != nir_op_vec4 || vec->def.bit_size != 32)
               continue;
            nir_def *packed = nullptr;
            unsigned packed_comp = 0;
            uint8_t swz[4]{};
            std::vector<const nir_instr *> ops;
            bool ok = true;
            for (unsigned c = 0; c < 4 && ok; c++) {
               nir_def *cur = nullptr;
               unsigned cur_comp = 0;
               unsigned bi = 0;
               if (!match_u8_byte(vec->src[c].src.ssa, vec->src[c].swizzle[0], cur, cur_comp, bi,
                                  ops, block)) {
                  ok = false;
                  break;
               }
               if (!packed) {
                  packed = cur;
                  packed_comp = cur_comp;
               } else if (packed != cur || packed_comp != cur_comp) {
                  ok = false;
               }
               swz[c] = static_cast<uint8_t>(bi);
            }
            if (!ok || !packed)
               continue;
            UnpackU8Vec4 entry{packed, static_cast<uint8_t>(packed_comp),
                               {swz[0], swz[1], swz[2], swz[3]}};
            unpack_u8_vec4[&vec->def] = entry;
            vals[packed->index].uses++;
            /* Iteratively mark intermediate ops in pack_u8_skip when all of their
             * uses live strictly inside {vec} U pack_u8_skip. */
            std::unordered_set<const nir_instr *> allowed(ops.begin(), ops.end());
            allowed.insert(instr);
            bool progress = true;
            while (progress) {
               progress = false;
               for (const nir_instr *oi : ops) {
                  if (pack_u8_skip.count(oi))
                     continue;
                  nir_def *od = nir_instr_def(const_cast<nir_instr *>(oi));
                  if (!od)
                     continue;
                  bool dead_out = true;
                  nir_foreach_use_including_if(usrc, od) {
                     if (nir_src_is_if(usrc)) {
                        dead_out = false;
                        break;
                     }
                     const nir_instr *ui = nir_src_use_instr(usrc);
                     if (ui != instr && !pack_u8_skip.count(ui)) {
                        dead_out = false;
                        break;
                     }
                  }
                  if (dead_out) {
                     pack_u8_skip.insert(oi);
                     progress = true;
                  }
               }
            }
         }
      }
   }
   nir_foreach_block(block, nir_shader_get_entrypoint(s)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         nir_def *tex_d = nullptr;
         uint8_t tex_c = 0;
         if (!MatchPackU8Scale(alu, tex_d, tex_c))
            continue;
         vals[tex_d->index].uses++;
         nir_def *mid = alu->src[0].src.ssa;
         bool all_pack = true;
         nir_foreach_use_including_if(usrc, mid) {
            if (nir_src_is_if(usrc) || nir_src_use_instr(usrc)->type != nir_instr_type_alu) {
               all_pack = false;
               break;
            }
            nir_def *dummy_d = nullptr;
            uint8_t dummy_c = 0;
            if (!MatchPackU8Scale(nir_instr_as_alu(nir_src_use_instr(usrc)), dummy_d, dummy_c)) {
               all_pack = false;
               break;
            }
         }
         if (all_pack)
            pack_u8_skip.insert(nir_def_instr(mid));
      }
   }
   /* Also skip single-use scalar ALU ops folded into predicated bcsel. */
   pred_alu_skip.clear();
   {
      nir_foreach_block(block, nir_shader_get_entrypoint(s)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *sel = nir_instr_as_alu(instr);
            nir_alu_instr *op_alu = nullptr;
            unsigned y_sel_idx = 0, op_k_idx = 0;
            bool y_neg = false, k_neg = false;
            if (!MatchPredAlu(sel, op_alu, y_sel_idx, op_k_idx, y_neg, k_neg))
               continue;
            if (!sec_state.empty() &&
                ((sel->def.index < sec_state.size() && sec_state[sel->def.index] != SecState::None) ||
                 (op_alu->def.index < sec_state.size() && sec_state[op_alu->def.index] != SecState::None)))
               continue;
            /* Only skip when the condition is a simple 32-bit single-op comparison in the same
             * block so V(cond).pending is guaranteed a single-leaf Cmp (never p.chain == 2). */
            nir_instr *ci = nir_def_instr(sel->src[0].src.ssa);
            if (ci->type != nir_instr_type_alu || ci->block != block)
               continue;
            const nir_alu_instr *calu = nir_instr_as_alu(ci);
            nir_op cop = calu->op;
            const bool simple_cmp = cop == nir_op_ieq || cop == nir_op_ine || cop == nir_op_ilt ||
                                    cop == nir_op_ige || cop == nir_op_feq || cop == nir_op_fneu ||
                                    cop == nir_op_flt || cop == nir_op_fge;
            if (!simple_cmp || calu->src[0].src.ssa->bit_size != 32 ||
                calu->src[1].src.ssa->bit_size != 32)
               continue;
            /* Under strict IEEE-754 (non-GXP), bcsel with y_sel_idx == 1 must invert the
             * comparison; float order compares (flt/fge) cannot be inverted without changing NaN. */
            if (!key->gxp_mode && y_sel_idx == 1 && (cop == nir_op_flt || cop == nir_op_fge))
               continue;
            pred_alu_skip.insert(&op_alu->instr);
            if (op_alu->op == nir_op_ffma) {
               vals[op_alu->src[0].src.ssa->index].uses++;
               vals[op_alu->src[1].src.ssa->index].uses++;
            } else {
               vals[op_alu->src[op_k_idx].src.ssa->index].uses++;
            }
         }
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

            reads = words ? ValueReads(&lc->def, &alu_only, &offsets, &pack_u8_skip)
                          : 0;
            if (!reads)
               continue;
            l = FindLit(bits, words);
            if (!l) {
               lits.push_back(Lit{{bits[0], bits[1], bits[2], bits[3]}, words, 0, false, -1,
                                  (words == 1 || words == 2) && !bits[1] && bits[0] < (1u << 14),
                                  false});
               l = &lits.back();
            }
            l->reads += reads;
            l->fixed |= !alu_only;
            l->offsets &= offsets;
            continue;
         }
         if (instr->type == nir_instr_type_tex) {
            const nir_tex_instr *tex = nir_instr_as_tex(instr);
            if (Issued(tex))
               continue;
            const uint32_t bit = 1u << tex->texture_index;
            const uint8_t kind = tex->texture_index < SGX_MAX_SAMPLERS ?
                                 key->tex.tex_kind[tex->texture_index] : 0;

            samplers_used |= bit;
            if (tex->op == nir_texop_txs || tex->op == nir_texop_query_levels)
               tex_extra[0] |= bit;
            else if (tex->op == nir_texop_custom_border_color_agx)
               tex_extra[(tex->backend_flags & SGX_TEX_LOD_BIAS) ? 5 : 4] |= bit;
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
            const unsigned used_c = util_last_bit(nir_def_components_read(&in->def));
            const unsigned nc = used_c ? used_c : in->num_components;
            if (nc > uniform_comps[slot])
               uniform_comps[slot] = nc;
            bool f16_use = !key->gxp_mode && in->def.bit_size == 32 &&
                           !list_is_empty(&in->def.uses);
            if (f16_use) {
               nir_foreach_use_including_if(src, &in->def) {
                  if (nir_src_is_if(src)) {
                     f16_use = false;
                     break;
                  }
                  nir_instr *ui = nir_src_use_instr(src);
                  if (ui->type != nir_instr_type_alu) {
                     f16_use = false;
                     break;
                  }
                  const nir_op op = nir_instr_as_alu(ui)->op;
                  if (op != nir_op_f2f16 && op != nir_op_f2f16_rtne) {
                     f16_use = false;
                     break;
                  }
               }
            }
            if (uniform_reads[slot] == 0)
               uniform_f16_only[slot] = f16_use;
            else
               uniform_f16_only[slot] &= f16_use;
            if (uniform_reads[slot] < UINT16_MAX)
               uniform_reads[slot]++;
            break;
         }
         case nir_intrinsic_load_ubo: {
            nir_const_value *bi = nir_src_as_const_value(in->src[0]);
            nir_const_value *oc = nir_src_as_const_value(in->src[1]);
            const unsigned slot = bi ? bi[0].u32 + 1u : SGX_MAX_UBOS;
            const unsigned n = in->num_components;

            if (!key->gxp_mode && bi && oc && slot < SGX_MAX_UBOS &&
                (key->ubo_cpu_mask & (1u << slot)) && in->def.bit_size == 32 &&
                (oc[0].u32 & 3u) == 0 && ((oc[0].u32 >> 2) & 3u) + n <= 4u &&
                (oc[0].u32 >> 2) + n <= 0x1000u) {
               const uint16_t v4 = static_cast<uint16_t>(oc[0].u32 >> 4);
               const unsigned l0 = (oc[0].u32 >> 2) & 3u;
               const uint8_t mask = static_cast<uint8_t>(((1u << n) - 1u) << l0);
               UboVec4 *entry = nullptr;
               for (UboVec4 &u : ubo_vec4s) {
                  if (u.slot == slot && u.vec4_idx == v4) {
                     entry = &u;
                     break;
                  }
               }
               bool f16_use = (key->stage == SGX_STAGE_FRAGMENT &&
                               !list_is_empty(&in->def.uses));
               if (f16_use) {
                  nir_foreach_use_including_if(src, &in->def) {
                     if (nir_src_is_if(src)) {
                        f16_use = false;
                        break;
                     }
                     nir_instr *ui = nir_src_use_instr(src);
                     if (ui->type != nir_instr_type_alu) {
                        f16_use = false;
                        break;
                     }
                     const nir_op op = nir_instr_as_alu(ui)->op;
                     if (op != nir_op_f2f16 && op != nir_op_f2f16_rtne) {
                        f16_use = false;
                        break;
                     }
                  }
               }
               if (!entry) {
                  ubo_vec4s.push_back(
                     {static_cast<uint8_t>(slot), v4, mask, 1, -1, 0, 0, f16_use});
               } else {
                  entry->lane_mask |= mask;
                  entry->f16_only &= f16_use;
                  if (entry->reads < UINT16_MAX)
                     entry->reads++;
               }
            }
            if (bi && slot < SGX_MAX_UBOS)
               ubo_blocks |= 1u << slot;
            ubo_const |= (oc != nullptr);
            ubo_const_far |= (oc != nullptr && oc[0].u32 / 4u > 127u);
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
            if (key->stage == SGX_STAGE_VERTEX) {
               if (nir_src_is_const(in->src[0])) {
                  const unsigned loc =
                     static_cast<unsigned>(nir_intrinsic_base(in)) + nir_src_as_uint(in->src[0]);
                  max_attrib = std::max(max_attrib, static_cast<int>(loc));
                  if (loc < SGX_MAX_ATTRIBS) {
                     scanned_attribs |= 1u << loc;
                     const unsigned end_c =
                        std::min<unsigned>(4u, nir_intrinsic_component(in) + in->num_components);
                     attrib_max_comp[loc] =
                        std::max<uint8_t>(attrib_max_comp[loc], static_cast<uint8_t>(end_c));
                  }
               } else {
                  attrib_indirect = true;
                  max_attrib = SGX_MAX_ATTRIBS - 1;
                  scanned_attribs = (1u << SGX_MAX_ATTRIBS) - 1u;
                  memset(attrib_max_comp, 4, sizeof(attrib_max_comp));
               }
            }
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
            kill_count++;
            break;
         default:
            break;
         }
      }
   }
   if (key->stage == SGX_STAGE_FRAGMENT && uses_kill) {
      nir_block *entry = nir_start_block(impl);
      nir_foreach_instr(instr, entry) {
         if (instr->type == nir_instr_type_intrinsic) {
            const nir_intrinsic_op iop = nir_instr_as_intrinsic(instr)->intrinsic;
            if (iop == nir_intrinsic_terminate || iop == nir_intrinsic_terminate_if ||
                iop == nir_intrinsic_demote || iop == nir_intrinsic_demote_if) {
               entry_kill = true;
               break;
            }
         }
      }
   }
   if (key->stage == SGX_STAGE_FRAGMENT && kill_count == 1 &&
       !writes_depth && !SampleRate() && !SampleBlend() && !s->info.writes_memory) {
      /* If the sole kill is a terminate_if (or GXP demote_if) in the entry block
       * before any branch, and (outside GXP) no derivatives/implicit-LOD textures
       * appear after it, emit the hardware kill immediately there instead of carrying p1. */
      nir_block *entry = nir_start_block(impl);
      nir_intrinsic_instr *cand_kill = nullptr;
      bool deriv_after = false;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (!cand_kill) {
               if (block == entry && instr->type == nir_instr_type_intrinsic) {
                  nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
                  if (in->intrinsic == nir_intrinsic_terminate_if ||
                      (key->gxp_mode && in->intrinsic == nir_intrinsic_demote_if))
                     cand_kill = in;
               }
               continue;
            }
            if (key->gxp_mode)
               break;
            if (instr->type == nir_instr_type_tex) {
               nir_tex_instr *t = nir_instr_as_tex(instr);
               if (t->op == nir_texop_tex || t->op == nir_texop_txb || t->op == nir_texop_lod)
                  deriv_after = true;
            } else if (instr->type == nir_instr_type_intrinsic) {
               switch (nir_instr_as_intrinsic(instr)->intrinsic) {
               case nir_intrinsic_ddx:
               case nir_intrinsic_ddx_fine:
               case nir_intrinsic_ddx_coarse:
               case nir_intrinsic_ddy:
               case nir_intrinsic_ddy_fine:
               case nir_intrinsic_ddy_coarse:
               case nir_intrinsic_load_helper_invocation:
               case nir_intrinsic_is_helper_invocation:
                  deriv_after = true;
                  break;
               default:
                  break;
               }
            }
         }
      }
      if (cand_kill && !deriv_after)
         early_kill_instr = cand_kill;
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

   for (unsigned i = 0; i < 6; i++)
      extra += 4 * static_cast<unsigned>(__builtin_popcount(tex_extra[i]));
   extra += static_cast<unsigned>(ssbo_words.count());
   if (key->stage == SGX_STAGE_FRAGMENT)
      for (unsigned i = 0; i < SGX_MAX_RTS; i++)
         extra += key->fs.rt[i] != SGX_RT_PBE ? 4 : 0;   /* SGX_SA_RT */
   if (!key->gxp_mode && s->constant_data && s->constant_data_size > 0 &&
       s->constant_data_size <= 256)
      extra += ((s->constant_data_size + 3u) / 4u + 1u) & ~1u;
   /* where the samplers' words and the textures' others pass the attributes (sixteen units of
    * arrays and 3D textures), the size, 3D, array and border words go to the draw's block in
    * memory, a load before each read (TexWords); the second planes' stay, sampler words */
   const unsigned movable = 4 * static_cast<unsigned>(__builtin_popcount(tex_extra[0]) +
                                                      __builtin_popcount(tex_extra[1]) +
                                                      __builtin_popcount(tex_extra[3]) +
                                                      __builtin_popcount(tex_extra[4]) +
                                                      __builtin_popcount(tex_extra[5]));

   if (movable && samplers * 4 + extra + blocks * 2 + sa_reserve > SGX_MAX_SA) {
      tex_mem = true;
      extra = extra - movable + 1;
   }

   for (unsigned slot = 0; slot < 256; slot++)
      if (uniform_reads[slot]) {
         const unsigned words =
            (!key->gxp_mode && uniform_f16_only[slot] && !uniform_dynamic)
               ? 2u
               : ((uniform_comps[slot] + 1u) & ~1u);
         order.push_back({uniform_reads[slot], words, static_cast<int>(slot), -1});
      }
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
   if (!key->gxp_mode && !ubo_vec4s.empty()) {
      /* Exclude UBO vec4s that are only consumed by hoistable uniform expressions so
       * FindSecHoist() can read them once per draw via lda32 in the secondary program
       * and write only the compact derived outputs into SA. */
      std::vector<bool> ubo_hoist_only(ubo_vec4s.size(), false);
      if (allow_sec_hoist) {
         nir_function_impl *impl = nir_shader_get_entrypoint(s);
         const size_t n_defs = vals.size();
         if (n_defs > 1) {
            std::vector<bool> is_uni(n_defs, false);
            std::vector<bool> is_real(n_defs, false);
            auto is_f16_alu = [](nir_op op) -> bool {
               switch (op) {
               case nir_op_mov: case nir_op_fneg: case nir_op_fabs:
               case nir_op_vec2: case nir_op_vec3: case nir_op_vec4:
               case nir_op_f2f16: case nir_op_f2f16_rtne: case nir_op_f2f16_rtz:
               case nir_op_fadd: case nir_op_fsub: case nir_op_fmul: case nir_op_ffma:
               case nir_op_fmin: case nir_op_fmax: case nir_op_fsat:
               case nir_op_ffloor: case nir_op_fceil: case nir_op_ftrunc:
               case nir_op_ffract: case nir_op_fsign:
               case nir_op_fdot2: case nir_op_fdot3: case nir_op_fdot4:
               case nir_op_bcsel: case nir_op_frcp: case nir_op_frsq:
               case nir_op_fexp2: case nir_op_flog2:
                  return true;
               default:
                  return false;
               }
            };
            auto uni_alu_kind = [](nir_op op) -> int {
               switch (op) {
               case nir_op_mov: case nir_op_fneg: case nir_op_fabs:
               case nir_op_b2f32: case nir_op_vec2: case nir_op_vec3: case nir_op_vec4:
                  return 1;
               case nir_op_iadd: case nir_op_isub: case nir_op_ineg: case nir_op_imul:
               case nir_op_ishl: case nir_op_ishr: case nir_op_ushr:
               case nir_op_iand: case nir_op_ior: case nir_op_ixor: case nir_op_inot:
               case nir_op_imin: case nir_op_imax: case nir_op_umin: case nir_op_umax:
               case nir_op_i2f32: case nir_op_u2f32: case nir_op_f2i32: case nir_op_f2u32:
               case nir_op_f2f16: case nir_op_f2f16_rtne: case nir_op_f2f16_rtz:
               case nir_op_f2f32: case nir_op_b2i32: case nir_op_b2b32: case nir_op_b2b1:
               case nir_op_fadd: case nir_op_fsub: case nir_op_fmul: case nir_op_ffma:
               case nir_op_fmin: case nir_op_fmax: case nir_op_fsat:
               case nir_op_frcp: case nir_op_frsq:
               case nir_op_ffloor: case nir_op_fceil: case nir_op_ffract:
               case nir_op_ftrunc: case nir_op_fround_even: case nir_op_fsign:
               case nir_op_fexp2: case nir_op_flog2:
               case nir_op_fdot2: case nir_op_fdot3: case nir_op_fdot4:
               case nir_op_bcsel:
               case nir_op_flt: case nir_op_fge: case nir_op_feq: case nir_op_fneu:
               case nir_op_ilt: case nir_op_ige: case nir_op_ieq: case nir_op_ine:
               case nir_op_ult: case nir_op_uge:
                  return 2;
               default:
                  return 0;
               }
            };
            nir_foreach_block(block, impl) {
               nir_foreach_instr(instr, block) {
                  nir_def *d = nir_instr_def(instr);
                  if (!d || d->index >= n_defs)
                     continue;
                  if (instr->type == nir_instr_type_load_const) {
                     nir_load_const_instr *lc = nir_instr_as_load_const(instr);
                     if (d->bit_size != 32 && d->bit_size != 16 && d->bit_size != 1)
                        continue;
                     if (d->bit_size == 16 && LoadConstIsInt16(lc))
                        continue;
                     float v[4];
                     uint32_t bits[4];
                     LoadConstValue(lc, v);
                     const unsigned w = LiteralWords(v, d->num_components, bits, true);
                     if (w) {
                        const Lit *l = FindLit(bits, w);
                        if (l && (l->mem >= 0 || l->built))
                           continue;
                     }
                     is_uni[d->index] = true;
                  } else if (instr->type == nir_instr_type_intrinsic) {
                     nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
                     if (in->intrinsic == nir_intrinsic_load_uniform) {
                        nir_const_value *cv = nir_src_as_const_value(in->src[0]);
                        if (cv) {
                           const unsigned slot = static_cast<unsigned>(nir_intrinsic_base(in)) + cv[0].u32;
                           if (slot < 256 && !uniform_mem[slot])
                              is_uni[d->index] = true;
                        }
                     } else if (in->intrinsic == nir_intrinsic_load_ubo &&
                                d->bit_size == 32 && d->num_components <= 4 &&
                                block->cf_node.parent == &impl->cf_node) {
                        nir_const_value *bi = nir_src_as_const_value(in->src[0]);
                        nir_const_value *oc = nir_src_as_const_value(in->src[1]);
                        if (bi && oc && bi[0].u32 + 1u < SGX_MAX_UBOS && (oc[0].u32 & 3u) == 0)
                           is_uni[d->index] = true;
                     }
                  } else if (instr->type == nir_instr_type_alu) {
                     nir_alu_instr *alu = nir_instr_as_alu(instr);
                     if (alu->fp_math_ctrl & nir_fp_exact)
                        continue;
                     const int kind = uni_alu_kind(alu->op);
                     if (!kind || d->num_components > 4)
                        continue;
                     if (d->bit_size == 16) {
                        if (!is_f16_alu(alu->op))
                           continue;
                     } else if (d->bit_size != 32 && d->bit_size != 1) {
                        continue;
                     }
                     if (alu->op == nir_op_bcsel && d->bit_size == 1)
                        continue;
                     bool ok = true;
                     bool any_real = (kind == 2);
                     bool any_root = false;
                     const unsigned nsrc = nir_op_infos[alu->op].num_inputs;
                     for (unsigned i = 0; i < nsrc && ok; i++) {
                        nir_def *sd = alu->src[i].src.ssa;
                        if (sd->index >= n_defs || !is_uni[sd->index] ||
                            (sd->bit_size != 32 && sd->bit_size != 16 && sd->bit_size != 1)) {
                           ok = false;
                        } else {
                           any_real |= is_real[sd->index];
                           if (nir_def_instr(sd)->type != nir_instr_type_load_const)
                              any_root = true;
                        }
                     }
                     if (ok && any_root) {
                        is_uni[d->index] = true;
                        is_real[d->index] = any_real;
                     }
                  }
               }
            }
            std::vector<bool> feeds_primary(n_defs, false);
            for (bool chg = true; chg; ) {
               chg = false;
               nir_foreach_block_reverse(block, impl) {
                  nir_foreach_instr_reverse(instr, block) {
                     nir_def *d = nir_instr_def(instr);
                     if (!d || d->index >= n_defs || !is_uni[d->index] ||
                         is_real[d->index] || feeds_primary[d->index])
                        continue;
                     nir_foreach_use_including_if(src, d) {
                        if (nir_src_is_if(src)) {
                           feeds_primary[d->index] = true;
                           chg = true;
                           break;
                        }
                        nir_instr *usr = nir_src_use_instr(src);
                        nir_def *ud = nir_instr_def(usr);
                        if (usr->type != nir_instr_type_alu || !ud ||
                            ud->index >= n_defs || !is_uni[ud->index] ||
                            (!is_real[ud->index] && feeds_primary[ud->index])) {
                           feeds_primary[d->index] = true;
                           chg = true;
                           break;
                        }
                     }
                  }
               }
            }
            ubo_hoist_only.assign(ubo_vec4s.size(), true);
            std::vector<bool> ubo_seen(ubo_vec4s.size(), false);
            nir_foreach_block(block, impl) {
               nir_foreach_instr(instr, block) {
                  if (instr->type != nir_instr_type_intrinsic)
                     continue;
                  nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
                  if (in->intrinsic != nir_intrinsic_load_ubo)
                     continue;
                  nir_const_value *bi = nir_src_as_const_value(in->src[0]);
                  nir_const_value *oc = nir_src_as_const_value(in->src[1]);
                  if (!bi || !oc)
                     continue;
                  const unsigned slot = bi[0].u32 + 1u;
                  const uint16_t v4 = static_cast<uint16_t>(oc[0].u32 >> 4);
                  size_t ui = ubo_vec4s.size();
                  for (size_t k = 0; k < ubo_vec4s.size(); k++) {
                     if (ubo_vec4s[k].slot == slot && ubo_vec4s[k].vec4_idx == v4) {
                        ui = k;
                        break;
                     }
                  }
                  if (ui == ubo_vec4s.size())
                     continue;
                  ubo_seen[ui] = true;
                  if (in->def.index >= n_defs || !is_uni[in->def.index] ||
                      list_is_empty(&in->def.uses) || feeds_primary[in->def.index])
                     ubo_hoist_only[ui] = false;
               }
            }
            for (size_t k = 0; k < ubo_vec4s.size(); k++) {
               if (!ubo_seen[k])
                  ubo_hoist_only[k] = false;
            }
         }
      }
      /* Promote hot const-offset CPU-readable UBO vec4s into PDS DOUTD SA words
       * (SGX_SA_UBO_WORD) so both primary ALU and FindSecHoist secondary programs
       * read them directly from SA without lda32 + wdf stalls. Skip entries only
       * consumed by hoistable uniform math so FindSecHoist computes them once per
       * draw via lda32 instead of pinning raw matrix inputs in SA. */
      std::vector<size_t> ubo_order(ubo_vec4s.size());
      for (size_t k = 0; k < ubo_order.size(); k++)
         ubo_order[k] = k;
      std::stable_sort(ubo_order.begin(), ubo_order.end(), [&](size_t a, size_t b) {
         return ubo_vec4s[a].reads > ubo_vec4s[b].reads;
      });
      const unsigned total_est = plan[3] + used;
      const unsigned sa_limit = 112u;
      const unsigned max_ubo_sa = 64u;
      const unsigned sa_cap =
         total_est < sa_limit ? std::min<unsigned>(max_ubo_sa, sa_limit - total_est) : 0u;
      unsigned ubo_sa_used = 0;

      for (size_t idx : ubo_order) {
         if (ubo_hoist_only[idx])
            continue;
         UboVec4 &u = ubo_vec4s[idx];
         const bool lo = (u.lane_mask & 0x3u) != 0;
         const bool hi = (u.lane_mask & 0xcu) != 0;
         const bool pack_f16 = u.f16_only && key->stage == SGX_STAGE_FRAGMENT;
         const uint8_t start_lane = pack_f16 ? 0u : ((!lo && hi) ? 2u : 0u);
         const uint8_t words = pack_f16 ? 2u : ((lo && hi) ? 4u : 2u);

         if (ubo_sa_used + words > sa_cap)
            continue;
         if (sh->num_sa + words + 1u > sa_limit)
            break;
         const int base = SaAlloc(words, 2);
         u.sa_base = base;
         u.start_lane = start_lane;
         u.words = words;
         if (pack_f16) {
            const unsigned w0 = static_cast<unsigned>(u.vec4_idx) * 4u;
            sh->sa[base + 0].kind = SGX_SA_UBO_F16;
            sh->sa[base + 0].value = (static_cast<uint32_t>(u.slot) << 12) | (w0 & 0xfffu);
            sh->sa[base + 1].kind = SGX_SA_UBO_F16;
            sh->sa[base + 1].value = (static_cast<uint32_t>(u.slot) << 12) | ((w0 + 2u) & 0xfffu);
         } else {
            for (unsigned c = 0; c < words; c++) {
               const unsigned word_idx = static_cast<unsigned>(u.vec4_idx) * 4u + start_lane + c;
               sh->sa[base + c].kind = SGX_SA_UBO_WORD;
               sh->sa[base + c].value = (static_cast<uint32_t>(u.slot) << 12) | (word_idx & 0xfffu);
            }
         }
         ubo_sa_used += words;
      }
      plan[1] += ubo_sa_used;
   }
   if (key->gxp_mode) {
      /* GXP Container 14 (DefaultUniforms) must be contiguous starting at SA 0,
       * followed by Container 19 (Data: buffer pointers, literals, samplers). */
      unsigned max_res_end = 0;
      for (unsigned slot = 0; slot < 256; slot++) {
         if (uniform_reads[slot] && !uniform_mem[slot]) {
            const unsigned end = slot * 4 + ((uniform_comps[slot] + 1u) & ~1u);
            if (end <= budget)
               max_res_end = std::max(max_res_end, end);
            else
               uniform_mem[slot] = true;
         }
      }
      /* Round Container 14 up to even so Container 19 starts on a 64-bit SA pair boundary. */
      max_res_end = (max_res_end + 1u) & ~1u;
      if (max_res_end > 0) {
         int base = SaAlloc(max_res_end, 2);
         (void)base;
         for (unsigned i = 0; i < max_res_end; i++) {
            sh->sa[i].kind = SGX_SA_UNIFORM;
            sh->sa[i].value = i;
         }
         for (unsigned slot = 0; slot < 256; slot++) {
            if (uniform_reads[slot] && !uniform_mem[slot])
               uniform_sa[slot] = static_cast<int>(slot * 4);
         }
      }
      sh->gxp_uniform_floats = max_res_end;
      sh->gxp_data_base = max_res_end;
   }
   if (s->constant_data && s->constant_data_size > 0 && s->constant_data_size <= 256) {
      const unsigned cwords = (s->constant_data_size + 3u) / 4u;
      if (sh->num_sa + cwords <= 96u) {
         const_data_sa = SaAlloc(cwords, 2);
         const auto *src = static_cast<const uint8_t *>(s->constant_data);
         for (unsigned i = 0; i < cwords; i++) {
            uint32_t w = 0;
            const unsigned avail = std::min(4u, s->constant_data_size - i * 4u);
            memcpy(&w, src + i * 4u, avail);
            sh->sa[const_data_sa + i].kind = SGX_SA_LITERAL;
            sh->sa[const_data_sa + i].value = w;
         }
      }
   }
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
      Operand sel = Fresh(4), rreg = InRegisters(res, 4);

      for (unsigned c = 0; c < 4; c++) {
         const Reg l = Reg::V(static_cast<uint16_t>(sel.quad * 4 + c));

         e.Bitwise(BwOp::Or, l, IOp::R(IntReg(dst, c)), IOp::Imm(0));
         e.Bitwise(BwOp::Or, l, IOp::R(IntReg(rreg, c)), IOp::Imm(0), Pred::P1);
      }
      Unref(rreg);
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

   if (keep && color_f16) {
      Operand f32 = ToF32(color, 4);
      Unref(color);
      color = f32;
      color_f16 = false;
   }
   if (keep) {
      if (keep_direct ? color_f16 :
          DirectTargets() || k->fs.color_fmt == SGX_COLOR_WORD || color_f16)
         Refuse("a discard in a program run per sample, into this target");
      if (!keep_direct) {
         kept = Fresh(1);
         e.Bitwise(BwOp::Or, kept.reg, IOp::R(Reg::O(0)), IOp::Imm(0));
         sh->reads_target = true;
      }
      if (!use_p1_kills) {
         Operand kv = InRegisters(kill, 1);

         e.Test(Cond::Eq, 1, {PairOf(kv.reg, kv.swz[0])},
                static_cast<uint8_t>(static_cast<unsigned>(kv.swz[0]) & 1), ConstZero, true);
         Unref(kv);
         Unref(kill);
      }
   } else if ((has_kill && !early_killed) || has_depth) {
      const uint32_t ctl[2] = {0xe000, 0};

      /* p1: the fragment stays (when use_p1_kills, p1 is already live) */
      if (has_kill && !use_p1_kills) {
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
         Operand dv = Fresh(1, true);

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
      sh->uses_kill = has_kill;
      sh->writes_depth = has_depth;
   }

   if (key->gxp_mode) {
      /* GXP fragment programs leave the final colour in pa0 (half4 in pa0..pa1 for TypeF16,
       * or packed U8888 in pa0) with no END flag; sceGxmShaderPatcher appends the output/blend
       * move into o0 with END. */
      if (key->gxp_frag_f16) {
         if (color_f16) {
            if (color.mod != Mod::None || color.swz != XYZW ||
                color.reg.bank != Bank::PrimAttr || color.reg.n != 0)
               e.Vec16(VecOp::Add, {Reg::Pa(0), 0x3}, Direct16(color), {Reg::C(0), XXXX});
         } else if (color.mod == Mod::None && color.swz == XYZW &&
                    (color.reg.bank == Bank::Virtual || color.reg.bank == Bank::PrimAttr ||
                     color.reg.bank == Bank::SecAttr)) {
            e.PackF16({Reg::Pa(0), 0xf}, Pair(color.reg, 0), Pair(color.reg, 1));
         } else {
            Materialize(I2, color);
            e.PackF16({Reg::Pa(0), 0xf}, I2, I2);
         }
      } else {
         bool plain = color.mod == Mod::None &&
                      (color.reg.bank == Bank::Virtual || color.reg.bank == Bank::PrimAttr ||
                       color.reg.bank == Bank::SecAttr);
         uint8_t sel = 0;
         for (unsigned c = 0; c < 4; c++) {
            plain &= !IsConst(color.swz[c]);
            sel |= static_cast<uint8_t>((static_cast<unsigned>(color.swz[c]) & 3) << (2 * c));
         }
         if (color_f16) {
            e.PackU8F16(Reg::Pa(0), color.reg);
         } else if (plain) {
            e.PackU8(Reg::Pa(0), Pair(color.reg, 0), Pair(color.reg, 1), sel);
         } else {
            Materialize(I2, color);
            e.PackU8(Reg::Pa(0), I2, I2);
         }
      }
      Unref(color);

      const unsigned pa = sh->num_pa_issued;
      e.skip_invalid_auto = true;
      e.skip_invalid = true;
      e.split_pairs = true;
      const unsigned pa_in = (pa + 3u) & ~3u;
      const uint8_t temp_end = static_cast<uint8_t>(MIN2(64u, 124u - MIN2(pa_in, 124u)));
      e.AddClass({Bank::PrimAttr, 0, static_cast<uint8_t>(pa), SIZE_MAX, true});
      e.AddClass({Bank::Temp, 0, temp_end});
      const unsigned free_pa = std::max<unsigned>((pa + 1u) & ~1u, 2u);
      if (free_pa < 60)
         e.AddClass({Bank::PrimAttr, static_cast<uint8_t>(free_pa), 60});

      SpillScratch();
      EmitSecondary();
      e.dual_issue = true;
      e.is_fragment = (sh->stage == SGX_STAGE_FRAGMENT);
      Encoder enc;
      const Ir::LowerResult lowered = e.Lower(enc, 2);
      sh->peak_live = lowered.peak_live;
      sh->peak_at = lowered.peak_at;
      sh->scratch_bytes = MAX2(sh->scratch_bytes, lowered.scratch_bytes);
      if (sh->uses_kill)
         enc.PatchKills(static_cast<uint32_t>(kill_sa));
      sh->num_pa = std::max(pa, key->gxp_frag_f16 ? 2u : 1u);
      Finish(lowered, enc, false, 0, false);
      return;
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
   EmitSecondary();
   e.dual_issue = true;
   if (e.InstCount() > 24 && !SampleBlend() && !SampleRate()) {
      const unsigned sa_chunks = (sh->num_sa + 31u) / 32u;
      const unsigned total_chunks = 0x900u / 32u;
      const unsigned chunks = total_chunks > sa_chunks + 8u ? total_chunks - sa_chunks : 8u;
      const unsigned use_regs = (chunks - 2u) / 3u * 32u;
      const unsigned quarter = (chunks - 4u) / 4u * 32u;
      const unsigned base_pa = pa ? pa : 2u;
      e.occupancy = [base_pa, chunks, use_regs, quarter](uint32_t temps,
                                                         uint32_t extra_pa) -> uint32_t {
         unsigned p = std::max(base_pa, extra_pa);
         unsigned sz = ((p + ((temps + 1u) & ~1u)) + 3u) & ~3u;
         if (sz && sz % 16u == 0u && sz < 124u)
            sz += 4u;
         unsigned regs = sz * 4u;
         if (!regs)
            return 16u;
         unsigned use = std::max(1u, std::min(use_regs / regs, 4u));
         if (quarter < regs)
            return 1u;
         unsigned use_chunks = (regs * use + 31u) / 32u;
         unsigned pds_chunks = chunks - 4u - 2u * (use_chunks - 1u);
         unsigned full = pds_chunks / use_chunks;
         unsigned limit = std::min(std::min(quarter / regs, 16u), 4u * use);
         unsigned pds = use * full + (pds_chunks - use_chunks * full) * 32u / regs;
         return std::min(pds, limit);
      };
   }
   e.is_fragment = (sh->stage == SGX_STAGE_FRAGMENT);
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
   unsigned in_pa = vs_in_pa;
   if (sh->reads_vertex_id || sh->reads_instance_id)
      in_pa = std::max(in_pa, sh->sysval_pa + 4u);
   if (in_pa > 0)
      e.AddClass({Bank::PrimAttr, 0, static_cast<uint8_t>(in_pa), SIZE_MAX, true});
   /* Pre-epilogue vertex outputs (already allocated by VDM/MTE for this vertex task)
    * can hold non-src0 temporaries before their first output write, like Sony psp2cgc. */
   const unsigned out_regs = std::min(
      64u, (4u + sh->num_varying_words + (!key->gxp_mode && sh->writes_psiz ? 1u : 0u)) & ~1u);
   if (out_regs >= 2u)
      e.AddClass({Bank::Output, 0, static_cast<uint8_t>(out_regs), SIZE_MAX, true});
   /* the temporaries (no more than 64 in a vertex program: docs/sgx usse.md), then primary
    * attributes past the inputs (the attributes, IR0 and IR1), which the task's size then
    * counts (num_pa, psp2sgx_vertex_dms) */
   e.AddClass({Bank::Temp, 0, 64});
   const unsigned free_pa_start =
      (sh->reads_vertex_id || sh->reads_instance_id) ? (sh->sysval_pa + 4u) : in_pa;
   if (free_pa_start < 64u)
      e.AddClass({Bank::PrimAttr, static_cast<uint8_t>(free_pa_start), 64});

   SpillScratch();
   EmitSecondary();
   e.dual_issue = true;
   if (!key->gxp_mode) {
      const unsigned base_pa = in_pa;
      const unsigned sa_aligned = (sh->num_sa + 31u) & ~31u;
      const unsigned out_dms =
         ((4u + sh->num_varying_words + (sh->writes_psiz ? 1u : 0u)) + 3u) & ~3u;
      const unsigned part_cap = out_dms ? std::min(128u / out_dms, 16u) : 16u;
      const bool one_inst = sh->atomics;
      e.occupancy = [base_pa, sa_aligned, part_cap, one_inst](uint32_t temps,
                                                              uint32_t extra_pa) -> uint32_t {
         if (one_inst)
            return 1u;
         unsigned p = std::max(base_pa, extra_pa);
         unsigned in_sz = ((p + ((temps + 1u) & ~1u)) + 3u) & ~3u;
         if (in_sz && in_sz % 16u == 0u)
            in_sz += 4u;
         unsigned max_inst = 8u;
         if (in_sz) {
            const unsigned avail =
               2304u > (126u + sa_aligned) ? (2304u - 126u - sa_aligned) : 0u;
            max_inst = std::max(1u, std::min(avail / 3u / in_sz, 8u));
         }
         return std::min(max_inst, part_cap);
      };
   }
   e.is_fragment = (sh->stage == SGX_STAGE_FRAGMENT);
   Encoder enc;
   const Ir::LowerResult lowered = e.Lower(enc, 2);

   sh->peak_live = lowered.peak_live;
   sh->peak_at = lowered.peak_at;
   sh->scratch_bytes = MAX2(sh->scratch_bytes, lowered.scratch_bytes);

   sh->num_pa = in_pa;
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
   sh->num_phases = static_cast<unsigned>(std::min<size_t>(lowered.phase_starts.size(), 8));
   for (unsigned i = 0; i < sh->num_phases; i++)
      sh->phase_starts[i] = lowered.phase_starts[i];
   if (lowered.pa_count > sh->num_pa)
      sh->num_pa = lowered.pa_count;
}

void
Tx::FindSecHoist()
{
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   const size_t n_defs = vals.size();
   if (n_defs <= 1)
      return;

   std::vector<bool> is_uniform(n_defs, false);
   std::vector<bool> has_real_alu(n_defs, false);
   std::vector<bool> is_f16_root(n_defs, false);
   std::vector<nir_instr *> def_instr(n_defs, nullptr);
   std::vector<nir_instr *> all_instrs;

   auto is_sec_f16_alu = [](nir_op op) -> bool {
      switch (op) {
      case nir_op_mov:
      case nir_op_fneg:
      case nir_op_fabs:
      case nir_op_vec2:
      case nir_op_vec3:
      case nir_op_vec4:
      case nir_op_f2f16:
      case nir_op_f2f16_rtne:
      case nir_op_f2f16_rtz:
      case nir_op_fadd:
      case nir_op_fsub:
      case nir_op_fmul:
      case nir_op_ffma:
      case nir_op_fmin:
      case nir_op_fmax:
      case nir_op_fsat:
      case nir_op_ffloor:
      case nir_op_fceil:
      case nir_op_ftrunc:
      case nir_op_ffract:
      case nir_op_fsign:
      case nir_op_fdot2:
      case nir_op_fdot3:
      case nir_op_fdot4:
      case nir_op_bcsel:
      case nir_op_frcp:
      case nir_op_frsq:
      case nir_op_fexp2:
      case nir_op_flog2:
         return true;
      default:
         return false;
      }
   };

   auto sec_alu_kind = [](nir_op op) -> int {
      /* 0 = unsupported, 1 = trivial (mov/neg/abs/vec), 2 = real ALU */
      switch (op) {
      case nir_op_mov:
      case nir_op_fneg:
      case nir_op_fabs:
      case nir_op_b2f32:
      case nir_op_vec2:
      case nir_op_vec3:
      case nir_op_vec4:
         return 1;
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
      case nir_op_imin:
      case nir_op_imax:
      case nir_op_umin:
      case nir_op_umax:
      case nir_op_i2f32:
      case nir_op_u2f32:
      case nir_op_f2i32:
      case nir_op_f2u32:
      case nir_op_f2f16:
      case nir_op_f2f16_rtne:
      case nir_op_f2f16_rtz:
      case nir_op_f2f32:
      case nir_op_b2i32:
      case nir_op_b2b32:
      case nir_op_b2b1:
      case nir_op_fadd:
      case nir_op_fsub:
      case nir_op_fmul:
      case nir_op_ffma:
      case nir_op_fmin:
      case nir_op_fmax:
      case nir_op_fsat:
      case nir_op_frcp:
      case nir_op_frsq:
      case nir_op_ffloor:
      case nir_op_fceil:
      case nir_op_ffract:
      case nir_op_ftrunc:
      case nir_op_fround_even:
      case nir_op_fsign:
      case nir_op_fexp2:
      case nir_op_flog2:
      case nir_op_fdot2:
      case nir_op_fdot3:
      case nir_op_fdot4:
      case nir_op_bcsel:
      case nir_op_flt:
      case nir_op_fge:
      case nir_op_feq:
      case nir_op_fneu:
      case nir_op_ilt:
      case nir_op_ige:
      case nir_op_ieq:
      case nir_op_ine:
      case nir_op_ult:
      case nir_op_uge:
         return 2;
      default:
         return 0;
      }
   };

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         all_instrs.push_back(instr);
         nir_def *d = nir_instr_def(instr);
         if (!d || d->index >= n_defs)
            continue;
         def_instr[d->index] = instr;
         if (instr->type == nir_instr_type_load_const) {
            nir_load_const_instr *lc = nir_instr_as_load_const(instr);
            if (d->bit_size != 32 && d->bit_size != 16 && d->bit_size != 1)
               continue;
            if (d->bit_size == 16 && LoadConstIsInt16(lc))
               continue;
            float v[4];
            uint32_t bits[4];
            LoadConstValue(lc, v);
            const unsigned words = LiteralWords(v, d->num_components, bits, true);
            if (words) {
               const Lit *l = FindLit(bits, words);
               if (l && (l->mem >= 0 || l->built))
                  continue;
            }
            is_uniform[d->index] = true;
         } else if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            if (in->intrinsic == nir_intrinsic_load_uniform) {
               nir_const_value *cv = nir_src_as_const_value(in->src[0]);
               if (cv) {
                  const unsigned slot = static_cast<unsigned>(nir_intrinsic_base(in)) + cv[0].u32;
                  if (slot < 256 && !uniform_mem[slot]) {
                     is_uniform[d->index] = true;
                     if (!key->gxp_mode && uniform_f16_only[slot] && !uniform_dynamic)
                        is_f16_root[d->index] = true;
                  }
               }
            } else if (in->intrinsic == nir_intrinsic_load_ubo) {
               int psa = -1;
               unsigned plane = 0;
               bool pf16 = false;
               if (FindPromotedUbo(in, psa, plane, &pf16)) {
                  is_uniform[d->index] = true;
                  if (pf16)
                     is_f16_root[d->index] = true;
               } else if (!key->gxp_mode && d->bit_size == 32 && d->num_components <= 4 &&
                          block->cf_node.parent == &impl->cf_node) {
                  /* Non-promoted static-offset UBO load (past CPU SA cap or GPU-written BO):
                   * hoist into the secondary program via lda32 so it executes once per draw
                   * instead of per pixel/vertex, and unlock folding of derived uniform math. */
                  nir_const_value *bi = nir_src_as_const_value(in->src[0]);
                  nir_const_value *oc = nir_src_as_const_value(in->src[1]);
                  if (bi && oc && bi[0].u32 + 1u < SGX_MAX_UBOS && (oc[0].u32 & 3u) == 0) {
                     is_uniform[d->index] = true;
                     has_real_alu[d->index] = true;
                  }
               }
            }
         } else if (instr->type == nir_instr_type_alu) {
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (!key->gxp_mode && (alu->fp_math_ctrl & nir_fp_exact))
               continue;
            const int kind = sec_alu_kind(alu->op);
            const bool is_f2f16 = alu->op == nir_op_f2f16 || alu->op == nir_op_f2f16_rtne ||
                                  alu->op == nir_op_f2f16_rtz;
            if (!kind || d->num_components > 4)
               continue;
            if (d->bit_size == 16) {
               if (!is_sec_f16_alu(alu->op))
                  continue;
            } else if (d->bit_size != 32 && d->bit_size != 1) {
               continue;
            }
            if (alu->op == nir_op_bcsel && d->bit_size == 1)
               continue;
            bool ok = true;
            bool any_real = (kind == 2);
            if (is_f2f16) {
               nir_def *sd = alu->src[0].src.ssa;
               if (sd->index < n_defs && is_f16_root[sd->index])
                  any_real = false;
            }
            bool any_uniform_root = false;
            const unsigned nsrc = nir_op_infos[alu->op].num_inputs;
            for (unsigned i = 0; i < nsrc && ok; i++) {
               nir_def *sd = alu->src[i].src.ssa;
               if (sd->index >= n_defs || !is_uniform[sd->index] ||
                   (sd->bit_size != 32 && sd->bit_size != 16 && sd->bit_size != 1)) {
                  ok = false;
               } else {
                  any_real |= has_real_alu[sd->index];
                  if (nir_def_instr(sd)->type != nir_instr_type_load_const)
                     any_uniform_root = true;
               }
            }
            if (ok && any_uniform_root) {
               is_uniform[d->index] = true;
               has_real_alu[d->index] = any_real;
            }
         }
      }
   }

   std::vector<bool> cand(n_defs, false);
   for (size_t i = 0; i < n_defs; i++)
      cand[i] = is_uniform[i] && has_real_alu[i];

   /* 1-bit comparisons that have any primary (non-cand) use stay in primary so their
    * 32-bit uniform sources become the hoisted SA outputs instead. */
   for (bool changed = true; changed; ) {
      changed = false;
      for (auto it = all_instrs.rbegin(); it != all_instrs.rend(); ++it) {
         nir_def *d = nir_instr_def(*it);
         if (!d || !cand[d->index] || d->bit_size != 1)
            continue;
         bool primary_use = false;
         nir_foreach_use_including_if(src, d) {
            if (nir_src_is_if(src)) {
               primary_use = true;
               break;
            }
            nir_def *ud = nir_instr_def(nir_src_use_instr(src));
            if (!ud || ud->index >= n_defs || !cand[ud->index]) {
               primary_use = true;
               break;
            }
         }
         if (primary_use) {
            cand[d->index] = false;
            changed = true;
         }
      }
   }

   bool any_ubo_cand = false;
   bool sec_need_sixteen_est = false;
   uint32_t sec_ubo_slots = 0;
   for (nir_instr *instr : all_instrs) {
      nir_def *d = nir_instr_def(instr);
      if (d && cand[d->index] && instr->type == nir_instr_type_intrinsic &&
          nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_ubo) {
         nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
         int psa = -1;
         unsigned plane = 0;
         if (!FindPromotedUbo(in, psa, plane)) {
            any_ubo_cand = true;
            nir_const_value *bc = nir_src_as_const_value(in->src[0]);
            if (bc && bc[0].u32 < 32u)
               sec_ubo_slots |= 1u << bc[0].u32;
            nir_const_value *oc = nir_src_as_const_value(in->src[1]);
            if (oc && oc[0].u32 / 4u > 127u)
               sec_need_sixteen_est = true;
         }
      }
   }

   /* Estimate remaining SA headroom before committing hoisted outputs. */
   const unsigned gxp_cwords =
      (s->constant_data && s->constant_data_size > 0 && s->constant_data_size <= 256)
         ? ((s->constant_data_size + 3u) / 4u) : 0u;
   const unsigned distinct_ubo_slots =
      static_cast<unsigned>(__builtin_popcount(sec_ubo_slots));
   const unsigned min_scratch =
      any_ubo_cand ? (sec_need_sixteen_est ? 8u : 6u) : 4u;
   const unsigned plan_used =
      (plan[3] + plan[1]) > std::min<unsigned>(sa_reserve, plan[3])
         ? (plan[3] + plan[1] - std::min<unsigned>(sa_reserve, plan[3]))
         : 0u;
   const unsigned est_used = key->gxp_mode
      ? (sh->num_sa + gxp_cwords +
         4u * static_cast<unsigned>(__builtin_popcount(samplers_used)) +
         2u * static_cast<unsigned>(__builtin_popcount(ubo_blocks)) +
         static_cast<unsigned>(lits.size()) + 12u)
      : (std::max<unsigned>(sh->num_sa, plan_used) + distinct_ubo_slots + 2u);
   const unsigned sa_limit = key->gxp_mode ? 116u : (124u - min_scratch);
   const unsigned max_words =
      key->gxp_mode
         ? ((est_used + 16u < sa_limit) ? (sa_limit - est_used - 16u) : 0u)
         : ((est_used < sa_limit) ? (sa_limit - est_used) : 0u);
   if (max_words == 0)
      return;

   sec_state.assign(n_defs, SecState::None);
   sec_out_op.assign(n_defs, Operand{});
   sec_outs.clear();
   sec_instrs.clear();
   sec_out_words = 0;

   int cur_f16_pair = -1;
   unsigned cur_f16_lane = 0;
   for (nir_instr *instr : all_instrs) {
      nir_def *d = nir_instr_def(instr);
      if (!d || !cand[d->index])
         continue;
      const bool is_f16 = (d->bit_size == 16 && d->num_components <= 4);
      if (d->bit_size != 32 && !is_f16)
         continue;
      bool primary_use = false;
      nir_foreach_use_including_if(src, d) {
         if (nir_src_is_if(src)) {
            primary_use = true;
            break;
         }
         nir_def *ud = nir_instr_def(nir_src_use_instr(src));
         if (!ud || ud->index >= n_defs || !cand[ud->index]) {
            primary_use = true;
            break;
         }
      }
      if (!primary_use)
         continue;

      const uint8_t comps = d->num_components;
      unsigned slot, next_words;
      Operand o{};
      if (is_f16 && comps == 1) {
         if (cur_f16_pair < 0 || cur_f16_lane == 4) {
            slot = (sec_out_words + 1u) & ~1u;
            next_words = slot + 2u;
            if (next_words > max_words || SecSymBase + slot + 2u >= 254u)
               continue;
            cur_f16_pair = static_cast<int>(SecSymBase + slot);
            cur_f16_lane = 0;
            sec_out_words = next_words;
         }
         const uint16_t sym = static_cast<uint16_t>(cur_f16_pair);
         const Ch ch = static_cast<Ch>(cur_f16_lane);
         o.reg = Reg::Sa(static_cast<uint8_t>(sym));
         o.f16 = true;
         o.swz = {ch, ch, ch, ch};
         sec_outs.push_back({d, sym, 1, true, static_cast<uint8_t>(cur_f16_lane++)});
      } else if (is_f16) {
         slot = (sec_out_words + 1u) & ~1u;
         next_words = slot + 2u;
         if (next_words > max_words || SecSymBase + slot + 2u >= 254u)
            continue;
         const uint16_t sym = static_cast<uint16_t>(SecSymBase + slot);
         o.reg = Reg::Sa(static_cast<uint8_t>(sym));
         o.f16 = true;
         const unsigned pad = comps == 3 ? 2u : 0u;
         for (unsigned c = 0; c < 4; c++)
            o.swz[c] = static_cast<Ch>(c < comps ? c : pad);
         sec_outs.push_back({d, sym, comps, true, 0});
         sec_out_words = next_words;
      } else if (comps == 1) {
         slot = sec_out_words;
         next_words = slot + 1u;
         if (next_words > max_words || SecSymBase + slot >= 254u)
            continue;
         const uint16_t sym = static_cast<uint16_t>(SecSymBase + slot);
         const Ch ch = (sym & 1u) ? Ch::Y : Ch::X;
         o.reg = Reg::Sa(static_cast<uint8_t>(sym & ~1u));
         o.swz = {ch, ch, ch, ch};
         sec_outs.push_back({d, sym, 1, false, 0});
         sec_out_words = next_words;
      } else {
         slot = (sec_out_words + 1u) & ~1u;
         const unsigned need = (comps + 1u) & ~1u;
         next_words = slot + need;
         if (next_words > max_words || SecSymBase + slot + need >= 254u)
            continue;
         const uint16_t sym = static_cast<uint16_t>(SecSymBase + slot);
         o.reg = Reg::Sa(static_cast<uint8_t>(sym));
         const unsigned pad = comps == 3 ? 2u : 0u;
         for (unsigned c = 0; c < 4; c++)
            o.swz[c] = static_cast<Ch>(c < comps ? c : pad);
         sec_outs.push_back({d, sym, comps, false, 0});
         sec_out_words = next_words;
      }
      sec_state[d->index] = SecState::Output;
      sec_out_op[d->index] = o;
   }

   if (sec_outs.empty()) {
      sec_state.clear();
      sec_out_op.clear();
      return;
   }

   /* Mark every def still needed in primary (walk backwards from all non-cand instrs and
    * any skipped cand instrs, stopping at SecState::Output defs). Anything cand && !primary_needed
    * is strictly internal to the secondary program and skipped in primary. */
   std::vector<bool> primary_needed(n_defs, false);
   std::function<void(nir_def *)> mark_prim = [&](nir_def *d) {
      if (!d || d->index >= n_defs || primary_needed[d->index])
         return;
      if (sec_state[d->index] == SecState::Output)
         return;
      primary_needed[d->index] = true;
      nir_instr *p = def_instr[d->index];
      if (!p)
         return;
      nir_foreach_src(p, [](nir_src *src, void *st) -> bool {
         (*static_cast<std::function<void(nir_def *)> *>(st))(src->ssa);
         return true;
      }, &mark_prim);
   };
   for (nir_instr *instr : all_instrs) {
      nir_def *d = nir_instr_def(instr);
      const bool skip_root = d && d->index < n_defs &&
                             (cand[d->index] || sec_state[d->index] == SecState::Output);
      if (skip_root)
         continue;
      nir_foreach_src(instr, [](nir_src *src, void *st) -> bool {
         (*static_cast<std::function<void(nir_def *)> *>(st))(src->ssa);
         return true;
      }, &mark_prim);
   }
   nir_foreach_block(block, impl) {
      if (nir_if *nif = nir_block_get_following_if(block))
         mark_prim(nif->condition.ssa);
   }
   for (size_t i = 0; i < n_defs; i++) {
      if (cand[i] && sec_state[i] != SecState::Output && !primary_needed[i])
         sec_state[i] = SecState::Internal;
   }

   /* Collect all NIR instructions needed to compute sec_outs, in forward program order. */
   std::vector<bool> sec_needed(n_defs, false);
   std::function<void(nir_def *)> mark_sec = [&](nir_def *d) {
      if (!d || d->index >= n_defs || sec_needed[d->index])
         return;
      sec_needed[d->index] = true;
      nir_instr *p = def_instr[d->index];
      if (!p || p->type == nir_instr_type_load_const || p->type == nir_instr_type_intrinsic)
         return;
      nir_foreach_src(p, [](nir_src *src, void *st) -> bool {
         (*static_cast<std::function<void(nir_def *)> *>(st))(src->ssa);
         return true;
      }, &mark_sec);
   };
   for (const SecOut &so : sec_outs)
      mark_sec(so.def);
   sec_has_ubo_load = false;
   for (nir_instr *instr : all_instrs) {
      nir_def *d = nir_instr_def(instr);
      if (d && d->index < n_defs && sec_needed[d->index]) {
         sec_instrs.push_back(instr);
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_ubo) {
            int psa = -1;
            unsigned plane = 0;
            if (!FindPromotedUbo(nir_instr_as_intrinsic(instr), psa, plane))
               sec_has_ubo_load = true;
         }
      }
   }
}

void
Tx::EmitSecondary()
{
   if (sec_outs.empty())
      return;

   /* Save primary builder & value state, then translate sec_instrs into sec_e. */
   Ir::Builder saved_e = std::move(e);
   std::vector<Val> saved_vals = std::move(vals);
   const unsigned saved_quads_made = quads_made;
   std::vector<bool> saved_quad_is_phi = std::move(quad_is_phi);
   std::vector<nir_def *> saved_pending_defs = std::move(pending_defs);
   std::vector<Operand> saved_read_temps = std::move(read_temps);
   std::vector<nir_def *> saved_block_alts = std::move(block_alts);
   const bool saved_wait = wait_pending;
   const bool saved_wait_other = wait_has_other;
   const unsigned saved_pending_loads = pending_loads;
   std::vector<int> saved_pending_load_quads = std::move(pending_load_quads);
   std::vector<PendingUboUnpin> saved_ubo_unpins = std::move(pending_ubo_unpins);
   std::unordered_map<uint32_t, UboUnpinCopy> saved_ubo_unpin_copies =
      std::move(ubo_unpin_copies);
   std::vector<SsboBaseEntry> saved_ssbo_cache = std::move(ssbo_base_cache);
   const bool saved_flow = flow;
   const bool saved_div = divergent;
   const unsigned saved_defs = defs;
   const unsigned saved_block = cur_block;
   const Operand saved_sixteen = sixteen;

   e = Ir::Builder();
   vals.assign(saved_vals.size(), Val{});
   quads_made = 0;
   quad_is_phi.clear();
   pending_defs.clear();
   read_temps.clear();
   block_alts.clear();
   wait_pending = false;
   wait_has_other = false;
   pending_loads = 0;
   pending_load_quads.clear();
   pending_ubo_unpins.clear();
   ubo_unpin_copies.clear();
   ssbo_base_cache.clear();
   flow = false;
   divergent = false;
   defs = 0;
   cur_block = 0;
   sixteen = Operand{};
   in_secondary = true;
   if (!key->gxp_mode)
      e.Phas(true);
   bool sec_need_sixteen = false;
   if (sec_has_ubo_load) {
      for (nir_instr *instr : sec_instrs) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_ubo) {
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            int psa = -1;
            unsigned plane = 0;
            nir_const_value *oc = nir_src_as_const_value(in->src[1]);
            if (!FindPromotedUbo(in, psa, plane) && oc && oc[0].u32 / 4u > 127u) {
               sec_need_sixteen = true;
               break;
            }
         }
      }
   }
   if (sec_need_sixteen) {
      sixteen = Fresh(1);
      e.Bitwise(BwOp::Or, sixteen.reg, IOp::Imm(0), IOp::Imm(16));
   }

   /* Count secondary-only uses so Release() reclaims virtual quads during secondary emission. */
   for (nir_instr *instr : sec_instrs) {
      nir_foreach_src(instr, [](nir_src *src, void *st) -> bool {
         auto *v = static_cast<std::vector<Val> *>(st);
         if (src->ssa->index < v->size())
            (*v)[src->ssa->index].uses++;
         return true;
      }, &vals);
   }
   for (const SecOut &so : sec_outs)
      vals[so.def->index].uses++;

   std::vector<int> out_idx(vals.size(), -1);
   for (size_t i = 0; i < sec_outs.size(); i++)
      out_idx[sec_outs[i].def->index] = static_cast<int>(i);
   std::vector<bool> flushed(sec_outs.size(), false);

   auto emit_sec_out = [&](const SecOut &so) {
      Operand v = Value(so.def);
      FlushWait();
      if (so.f16) {
         const Reg dst = Reg::Sa(static_cast<uint8_t>(so.sym_sa));
         if (so.comps == 1) {
            const uint8_t bit = static_cast<uint8_t>(1u << so.f16_lane);
            if (v.f16) {
               const Ch ch = v.swz[0];
               const Reg sreg = v.reg.bank == Bank::Const ? Reg::C(0) : Pair(v.reg, 0);
               const uint8_t rm = (bit & 0x3u) ? 1u : 2u;
               e.Vec16(VecOp::Add, {dst, rm}, {sreg, {ch, ch, ch, ch}, v.mod},
                       {Reg::C(0), XXXX}, Pred::None, false, bit);
            } else if (v.mod != Mod::None || IsConst(v.swz[0]) ||
                       v.reg.bank == Bank::Const || v.reg.bank == Bank::Internal) {
               Operand tmp = Fresh(1);
               MoveLane(tmp.reg, 1, v, 0, Pred::None);
               e.PackF16X({dst, bit}, tmp.reg, 0);
               Unref(tmp);
            } else {
               const Ch ch = v.swz[0];
               e.PackF16X({dst, bit}, PairOf(v.reg, ch),
                          static_cast<uint8_t>(static_cast<unsigned>(ch) & 1u));
            }
         } else {
            const uint8_t m16 = so.comps > 2 ? 3u : 1u;
            if (v.f16) {
               e.Vec16(VecOp::Add, {dst, m16}, Direct16(v), {Reg::C(0), XXXX});
            } else {
               Operand p = ToF16(v, so.comps);
               e.Vec16(VecOp::Add, {dst, m16}, Direct16(p), {Reg::C(0), XXXX});
               Unref(p);
            }
         }
      } else if (so.comps == 1) {
         const Reg pair = Reg::Sa(static_cast<uint8_t>(so.sym_sa & ~1u));
         const uint8_t bit = (so.sym_sa & 1u) ? 2u : 1u;
         MoveLane(pair, bit, v, 0, Pred::None);
      } else {
         StoreOperand(Reg::Sa(static_cast<uint8_t>(so.sym_sa)),
                      static_cast<uint8_t>((1u << so.comps) - 1), v);
      }
      Release(so.def);
   };

   for (nir_instr *instr : sec_instrs) {
      nir_def *d = nir_instr_def(instr);
      const int oi = (d && d->index < out_idx.size()) ? out_idx[d->index] : -1;
      const bool direct_f2f16_scalar =
         oi >= 0 && sec_outs[oi].f16 && sec_outs[oi].comps == 1 &&
         vals[d->index].uses == 1 && instr->type == nir_instr_type_alu &&
         (nir_instr_as_alu(instr)->op == nir_op_f2f16 ||
          nir_instr_as_alu(instr)->op == nir_op_f2f16_rtne ||
          nir_instr_as_alu(instr)->op == nir_op_f2f16_rtz) &&
         !AluSrcRaw(nir_instr_as_alu(instr), 0, 1).f16;
      if (direct_f2f16_scalar) {
         const SecOut &so = sec_outs[oi];
         Operand lv = AluSrc(nir_instr_as_alu(instr), 0, 1);
         FlushWait();
         const uint8_t bit = static_cast<uint8_t>(1u << so.f16_lane);
         if (lv.mod != Mod::None || IsConst(lv.swz[0]) ||
             lv.reg.bank == Bank::Const || lv.reg.bank == Bank::Internal) {
            Operand tmp = Fresh(1);
            MoveLane(tmp.reg, 1, lv, 0, Pred::None);
            e.PackF16X({Reg::Sa(static_cast<uint8_t>(so.sym_sa)), bit}, tmp.reg, 0);
            Unref(tmp);
         } else {
            const Ch ch = lv.swz[0];
            e.PackF16X({Reg::Sa(static_cast<uint8_t>(so.sym_sa)), bit}, PairOf(lv.reg, ch),
                       static_cast<uint8_t>(static_cast<unsigned>(ch) & 1u));
         }
         flushed[oi] = true;
      } else {
         switch (instr->type) {
         case nir_instr_type_load_const:
            LoadConst(nir_instr_as_load_const(instr));
            break;
         case nir_instr_type_intrinsic:
            Intrinsic(nir_instr_as_intrinsic(instr));
            break;
         case nir_instr_type_alu:
            Alu(nir_instr_as_alu(instr));
            break;
         default:
            break;
         }
         if (oi >= 0 && vals[d->index].uses == 1) {
            emit_sec_out(sec_outs[oi]);
            flushed[oi] = true;
         }
      }
      nir_foreach_src(instr, ReleaseSrc, this);
      for (Operand &t : read_temps)
         Unref(t);
      read_temps.clear();
   }

   for (size_t i = 0; i < sec_outs.size(); i++) {
      if (flushed[i])
         continue;
      emit_sec_out(sec_outs[i]);
      for (Operand &t : read_temps)
         Unref(t);
      read_temps.clear();
   }
   if (sec_need_sixteen)
      Unref(sixteen);
   e.EndSecondary();

   Ir::Builder sec_e = std::move(e);
   e = std::move(saved_e);
   vals = std::move(saved_vals);
   quads_made = saved_quads_made;
   quad_is_phi = std::move(saved_quad_is_phi);
   pending_defs = std::move(saved_pending_defs);
   read_temps = std::move(saved_read_temps);
   block_alts = std::move(saved_block_alts);
   wait_pending = saved_wait;
   wait_has_other = saved_wait_other;
   pending_loads = saved_pending_loads;
   pending_load_quads = std::move(saved_pending_load_quads);
   pending_ubo_unpins = std::move(saved_ubo_unpins);
   ubo_unpin_copies = std::move(saved_ubo_unpin_copies);
   ssbo_base_cache = std::move(saved_ssbo_cache);
   flow = saved_flow;
   divergent = saved_div;
   defs = saved_defs;
   cur_block = saved_block;
   sixteen = saved_sixteen;
   in_secondary = false;

   /* Container 19 (sh->num_sa) is now final. Place hoisted outputs right above it,
    * then secondary scratch above the outputs (up to 124: VDM SA count is 5 bits * 4 = 124). */
   const uint16_t hoist_base = static_cast<uint16_t>((sh->num_sa + 1u) & ~1u);
   const uint16_t scratch_base = static_cast<uint16_t>((hoist_base + sec_out_words + 1u) & ~1u);
   const uint8_t sec_cap = key->gxp_mode ? 120u : 124u;
   const unsigned req_scratch = sec_has_ubo_load ? (sec_need_sixteen ? 8u : 6u) : 4u;
   if (scratch_base + req_scratch > sec_cap)
      Refuse("secondary program SA budget exceeded");

   e.RemapSecAttr(SecSymBase, hoist_base, false);
   sec_e.RemapSecAttr(SecSymBase, hoist_base, true);

   sec_e.secondary = true;
   sec_e.skip_invalid = true;
   sec_e.split_pairs = true;
   sec_e.dual_issue = true;
   sec_e.AddClass({Bank::PrimAttr, static_cast<uint8_t>(scratch_base), sec_cap});

   Encoder sec_enc;
   const Ir::LowerResult sec_lowered = sec_e.Lower(sec_enc, 2);
   sec_enc.FinishNosched();

   const std::vector<uint64_t> &swords = sec_enc.Words();
   sh->sec_code = static_cast<uint64_t *>(malloc(swords.size() * sizeof(uint64_t)));
   if (!sh->sec_code)
      Refuse("out of memory");
   memcpy(sh->sec_code, swords.data(), swords.size() * sizeof(uint64_t));
   sh->num_sec_instrs = static_cast<unsigned>(swords.size());
   sh->gxp_sec_regs = std::max<unsigned>(hoist_base + sec_out_words, sec_lowered.pa_count);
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
      /* Widen 1-bit phis to 32-bit 0/1 integer phis; lower phis directly to Op::ParallelCopy. */
      NIR_PASS(_, s, sgx_nir_widen_bool_phis);
      NIR_PASS(_, s, nir_opt_constant_folding);
   }
   sh->per_instance = divergent;
   nir_index_ssa_defs(impl);
   vals.resize(impl->ssa_alloc + 1);
   SetupIo();
   if (pds_raw_fast && !fs_pds.empty() && fs_pds[0].pa_base == 0) {
      usse_blend hwb = {};
      uint64_t tail = 0;
      bool has_tail = false;

      if (HwBlend(key, &hwb)) {
         if (!usse_sop2_blend(&tail, &hwb, usse_pa(0), usse_o(0), usse_o(0), true))
            Refuse("blend the SOP2 cannot express");
         has_tail = true;
      }
      e.Phas(true);
      if (pds_raw_tint_slot >= 0) {
         const int sa = SaAlloc(1, 1);
         sh->sa[sa].kind = SGX_SA_UNIFORM_U8888;
         sh->sa[sa].value = static_cast<uint32_t>(pds_raw_tint_slot);
         SopCtl mul;
         mul.csel1 = 2; /* src2 (tint RGB) */
         mul.asel1 = 2; /* src2 alpha (tint A) */
         e.Sop2(has_tail ? Reg::Pa(0) : Reg::O(0), Reg::Pa(0),
                Reg::Sa(static_cast<uint8_t>(sa)), mul, !has_tail);
      } else if (!has_tail) {
         SopCtl copy;
         copy.cmod1 = copy.amod1 = true;
         e.Sop2(Reg::O(0), Reg::Pa(0), Reg::Pa(0), copy, true);
      }
      e.skip_invalid_auto = true;
      e.skip_invalid = true;
      e.split_pairs = true;
      e.dual_issue = false;
      e.is_fragment = (sh->stage == SGX_STAGE_FRAGMENT);
      Encoder enc;
      const Ir::LowerResult lowered = e.Lower(enc, 1);
      sh->num_pa = std::max(1u, sh->num_pa_issued);
      Finish(lowered, enc, false, tail, has_tail);
      return;
   }
   Scan();
   PlaceUniforms();
   if (sh->num_mem_literals)
      RematLiterals();
   if (allow_sec_hoist) {
      FindSecHoist();
      /* Drop any pred_alu_skip entry whose op or bcsel was hoisted into the secondary program. */
      if (!pred_alu_skip.empty() && !sec_state.empty()) {
         for (auto it = pred_alu_skip.begin(); it != pred_alu_skip.end(); ) {
            nir_def *od = nir_instr_def(const_cast<nir_instr *>(*it));
            bool hoisted = od && od->index < sec_state.size() && sec_state[od->index] != SecState::None;
            if (!hoisted && od && list_is_singular(&od->uses)) {
               nir_src *u = list_first_entry(&od->uses, nir_src, use_link);
               if (!nir_src_is_if(u)) {
                  nir_def *sd = nir_instr_def(nir_src_use_instr(u));
                  if (sd && sd->index < sec_state.size() && sec_state[sd->index] != SecState::None)
                     hoisted = true;
               }
            }
            if (hoisted)
               it = pred_alu_skip.erase(it);
            else
               ++it;
         }
      }
   }
   /* Pack vertex input primary attributes tightly (even-aligned pairs) and place
    * system values (IR0/IR1) right after them. */
   if (key->stage == SGX_STAGE_VERTEX) {
      unsigned pa_cursor = 0;
      if (key->gxp_mode || attrib_indirect) {
         for (unsigned a = 0; a < SGX_MAX_ATTRIBS; a++) {
            sh->attrib_pa[a] = static_cast<uint8_t>(4u * a);
            sh->attrib_words_read[a] = 4u;
         }
         pa_cursor = static_cast<unsigned>(4 * (max_attrib + 1));
      } else {
         for (unsigned a = 0; a < SGX_MAX_ATTRIBS; a++) {
            if (!(scanned_attribs & (1u << a))) {
               sh->attrib_pa[a] = 0;
               sh->attrib_words_read[a] = 0;
               continue;
            }
            const unsigned comps = key->vs.attrib_components[a];
            unsigned words = 0;
            if (comps > 0) {
               if (key->vs.attrib_int8 & (1u << a))
                  words = (comps + 3u) / 4u;
               else if (key->vs.attrib_int16 & (1u << a))
                  words = (comps * 2u + 3u) / 4u;
               else if (key->vs.attrib_1010102 & (1u << a))
                  words = 1u;
               else if (key->vs.attrib_bgra & (1u << a))
                  words = comps;
               else
                  words = std::min<unsigned>(comps, attrib_max_comp[a]);
            }
            sh->attrib_pa[a] = static_cast<uint8_t>(pa_cursor);
            sh->attrib_words_read[a] = static_cast<uint8_t>(words);
            pa_cursor += (words + 1u) & ~1u;
         }
      }
      if (pa_cursor + ((sh->reads_vertex_id || sh->reads_instance_id) ? 4u : 0u) > 64u)
         Refuse("too many vertex primary attributes");
      vs_in_pa = pa_cursor;
      sh->sysval_pa = static_cast<uint8_t>(pa_cursor);
   } else {
      sh->sysval_pa = 0;
   }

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

   use_p1_kills = uses_kill && !early_kill_instr;
   if (use_p1_kills && !entry_kill) {
      /* Kills on some paths only: p1 (the fragment stays) is initialized true via
       * cmp.eq.f32 p1, {0}, {0} without writing i0 (avoiding a leading post-PHAS NOP). */
      e.Test(Cond::Eq, 1, ConstZero, 0, ConstZero, true);
      p1_inited = true;
      has_kill = true;
   }
   if (std::any_of(uniform_mem + 32, uniform_mem + 256, [](bool m) { return m; }) ||
       sh->num_mem_literals > 32u || ubo_const_far || tex_mem) {
      /* the loads at constant offsets > 508 bytes (MemLoad) multiply it by their rows,
       * for the whole program: defined here, before any branch */
      sixteen = Fresh(1);
      e.Bitwise(BwOp::Or, sixteen.reg, IOp::Imm(0), IOp::Imm(16));
   }
   /* Pre-allocate primary multi-word literals before emitting blocks so scalar
    * literals appearing earlier in the shader (e.g. split vec4 load_const) can
    * deduplicate directly against lanes inside multi-word literal vectors. */
   if (!key->gxp_mode) {
      nir_foreach_block(blk, impl) {
         nir_foreach_instr(instr, blk) {
            if (instr->type != nir_instr_type_load_const)
               continue;
            nir_load_const_instr *lc = nir_instr_as_load_const(instr);
            if (lc->def.num_components < 2 || lc->def.bit_size != 32)
               continue;
            if (!sec_state.empty() && lc->def.index < sec_state.size() &&
                sec_state[lc->def.index] != SecState::None)
               continue;
            float lv[4];
            uint32_t lbits[4];
            LoadConstValue(lc, lv);
            const unsigned lwords = LiteralWords(lv, lc->def.num_components, lbits);
            if (lwords < 2 || IsSplitNegPosVec2Const(lc, key->gxp_mode))
               continue;
            const Lit *l = FindLit(lbits, lwords);
            bool alu_only = false;
            if (!l || l->built || l->mem >= 0 ||
                !ValueReads(&lc->def, &alu_only, nullptr, &pack_u8_skip))
               continue;
            if (sh->num_sa + lwords + sa_reserve <= SGX_MAX_SA)
               SaLiteral(lbits, lwords);
         }
      }
   }
   if (flow)
      PreAllocPhis(impl);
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
Tx::PreAllocPhis(nir_function_impl *impl)
{
   const unsigned n_defs = impl->ssa_alloc;
   std::vector<bool> phi_f16(n_defs, false);
   std::vector<bool> has_f16_op(n_defs, false);

   auto is_f16_alu_op = [](nir_op op) {
      switch (op) {
      case nir_op_f2f16:
      case nir_op_f2f16_rtne:
      case nir_op_f2f16_rtz:
      case nir_op_b2f16:
      case nir_op_i2f16:
      case nir_op_u2f16:
      case nir_op_fadd:
      case nir_op_fsub:
      case nir_op_fmul:
      case nir_op_ffma:
      case nir_op_fmin:
      case nir_op_fmax:
      case nir_op_fneg:
      case nir_op_fabs:
      case nir_op_ffract:
      case nir_op_ffloor:
      case nir_op_fceil:
      case nir_op_fsat:
      case nir_op_ftrunc:
      case nir_op_fsign:
      case nir_op_frcp:
      case nir_op_frsq:
      case nir_op_fexp2:
      case nir_op_flog2:
      case nir_op_fdot2:
      case nir_op_fdot3:
      case nir_op_fdot4:
         return true;
      default:
         return false;
      }
   };

   auto is_f16_consumer_op = [&](nir_op op) {
      if (is_f16_alu_op(op) || op == nir_op_f2f32 || op == nir_op_mov ||
          op == nir_op_vec2 || op == nir_op_vec3 || op == nir_op_vec4 ||
          op == nir_op_bcsel ||
          op == nir_op_flt || op == nir_op_fge || op == nir_op_feq || op == nir_op_fneu)
         return true;
      return false;
   };

   std::function<bool(nir_def *, unsigned)> is_f16_src = [&](nir_def *d, unsigned depth) -> bool {
      if (depth > 4 || d->bit_size != 16)
         return false;
      nir_instr *in = nir_def_instr(d);
      if (in->type == nir_instr_type_undef)
         return true;
      if (in->type == nir_instr_type_load_const)
         return !LoadConstIsInt16(nir_instr_as_load_const(in));
      if (in->type == nir_instr_type_phi)
         return d->index < n_defs && phi_f16[d->index];
      if (in->type == nir_instr_type_alu) {
         nir_alu_instr *alu = nir_instr_as_alu(in);
         if (is_f16_alu_op(alu->op))
            return true;
         if (alu->op == nir_op_bcsel)
            return is_f16_src(alu->src[1].src.ssa, depth + 1) &&
                   is_f16_src(alu->src[2].src.ssa, depth + 1);
         if (alu->op == nir_op_mov)
            return is_f16_src(alu->src[0].src.ssa, depth + 1);
         if (alu->op == nir_op_vec2 || alu->op == nir_op_vec3 || alu->op == nir_op_vec4) {
            for (unsigned i = 0; i < alu->def.num_components; i++) {
               if (!is_f16_src(alu->src[i].src.ssa, depth + 1))
                  return false;
            }
            return true;
         }
      }
      return false;
   };

   nir_foreach_block(block, impl) {
      nir_foreach_phi(phi, block) {
         if (phi->def.bit_size == 16 && phi->def.num_components <= 4 && phi->def.index < n_defs)
            phi_f16[phi->def.index] = true;
      }
   }

   for (bool changed = true; changed; ) {
      changed = false;
      nir_foreach_block(block, impl) {
         nir_foreach_phi(phi, block) {
            if (phi->def.index >= n_defs || !phi_f16[phi->def.index])
               continue;
            bool ok = true;
            nir_foreach_phi_src(psrc, phi) {
               if (!is_f16_src(psrc->src.ssa, 0)) {
                  ok = false;
                  break;
               }
            }
            if (ok) {
               nir_foreach_use_including_if(src, &phi->def) {
                  if (nir_src_is_if(src)) {
                     ok = false;
                     break;
                  }
                  nir_instr *ui = nir_src_use_instr(src);
                  if (ui->type == nir_instr_type_phi) {
                     nir_phi_instr *up = nir_instr_as_phi(ui);
                     if (up->def.index >= n_defs || !phi_f16[up->def.index]) {
                        ok = false;
                        break;
                     }
                  } else if (ui->type == nir_instr_type_alu) {
                     nir_alu_instr *ua = nir_instr_as_alu(ui);
                     if (!is_f16_consumer_op(ua->op)) {
                        ok = false;
                        break;
                     }
                     if (is_f16_alu_op(ua->op) || ua->op == nir_op_f2f32)
                        has_f16_op[phi->def.index] = true;
                  } else {
                     ok = false;
                     break;
                  }
               }
            }
            if (!ok) {
               phi_f16[phi->def.index] = false;
               changed = true;
            }
         }
      }
   }

   for (bool changed = true; changed; ) {
      changed = false;
      nir_foreach_block(block, impl) {
         nir_foreach_phi(phi, block) {
            if (phi->def.index >= n_defs || !phi_f16[phi->def.index])
               continue;
            if (!has_f16_op[phi->def.index]) {
               nir_foreach_phi_src(psrc, phi) {
                  nir_instr *si = nir_def_instr(psrc->src.ssa);
                  if (si->type == nir_instr_type_phi && psrc->src.ssa->index < n_defs &&
                      has_f16_op[psrc->src.ssa->index]) {
                     has_f16_op[phi->def.index] = true;
                     changed = true;
                  } else if (si->type == nir_instr_type_alu &&
                             is_f16_alu_op(nir_instr_as_alu(si)->op)) {
                     has_f16_op[phi->def.index] = true;
                     changed = true;
                  }
               }
            }
            if (has_f16_op[phi->def.index]) {
               nir_foreach_phi_src(psrc, phi) {
                  nir_instr *si = nir_def_instr(psrc->src.ssa);
                  if (si->type == nir_instr_type_phi && psrc->src.ssa->index < n_defs &&
                      phi_f16[psrc->src.ssa->index] && !has_f16_op[psrc->src.ssa->index]) {
                     has_f16_op[psrc->src.ssa->index] = true;
                     changed = true;
                  }
               }
            }
         }
      }
   }

   nir_foreach_block(block, impl) {
      nir_foreach_phi(phi, block) {
         if (phi->def.bit_size != 32 && phi->def.bit_size != 16)
            Refuse("phi with unsupported bit size");
         if (phi->def.index < n_defs && phi_f16[phi->def.index] && has_f16_op[phi->def.index]) {
            Operand r = Fresh(2);
            r.f16 = true;
            r.swz = XYZW;
            quad_is_phi[r.quad] = true;
            Define(&phi->def, r);
         } else {
            Operand r = Fresh(phi->def.num_components);
            quad_is_phi[r.quad] = true;
            Define(&phi->def, r);
         }
      }
   }
}

bool
Tx::HasPhiCopies(nir_block *pred, nir_block *succ) const
{
   if (!pred || !succ)
      return false;
   nir_foreach_phi(phi, succ) {
      nir_foreach_phi_src(psrc, phi) {
         if (psrc->pred == pred &&
             nir_def_instr(psrc->src.ssa)->type != nir_instr_type_undef)
            return true;
      }
   }
   return false;
}

void
Tx::EmitPhiCopies(nir_block *pred, nir_block *succ)
{
   if (!pred || !succ)
      return;
   std::vector<Ir::CopyEntry> entries;
   nir_foreach_phi(phi, succ) {
      nir_phi_src *match = nullptr;
      nir_foreach_phi_src(psrc, phi) {
         if (psrc->pred == pred) {
            match = psrc;
            break;
         }
      }
      if (!match || nir_def_instr(match->src.ssa)->type == nir_instr_type_undef)
         continue;
      const unsigned n = phi->def.num_components;
      const Reg dst_base = V(&phi->def).op.reg;
      if (V(&phi->def).op.f16) {
         Operand v = Value16(match->src.ssa);
         const uint8_t pmask = (n > 2) ? 0x3u : 0x1u;
         const bool direct = v.f16 && v.mod == Mod::None && v.reg.bank != Bank::Const &&
                             v.reg.bank != Bank::Internal &&
                             v.swz[0] == Ch::X && (n < 2 || v.swz[1] == Ch::Y) &&
                             (n < 3 || v.swz[2] == Ch::Z) && (n < 4 || v.swz[3] == Ch::W);
         if (!direct) {
            if (v.f16) {
               Operand t = Fresh(2);
               t.f16 = true;
               t.swz = XYZW;
               e.Vec16(VecOp::Add, {Pair(t.reg, 0), pmask}, Direct16(v), {Reg::C(0), XXXX});
               v = t;
               read_temps.push_back(v);
            } else {
               Operand h = ToF16(v, n);
               if (h.quad < 0) {
                  Operand t = Fresh(2);
                  t.f16 = true;
                  t.swz = XYZW;
                  e.Vec16(VecOp::Add, {Pair(t.reg, 0), pmask}, Direct16(h), {Reg::C(0), XXXX});
                  v = t;
               } else {
                  v = h;
               }
               read_temps.push_back(v);
            }
         }
         entries.push_back({Pair(dst_base, 0), pmask, {Pair(v.reg, 0), XYZW, Mod::None}});
         continue;
      }
      Operand v = Value(match->src.ssa);
      if (v.mod != Mod::None) {
         v = Unmodified(v, n);
         read_temps.push_back(v);
      }

      auto push_lane = [&](Reg dpair, uint8_t bit, unsigned c) {
         const Ch ch = v.swz[c];
         if (IsConst(ch)) {
            entries.push_back({dpair, bit, {Reg::C(0), {ch, ch, ch, ch}, Mod::None}});
         } else {
            const Ch rch = (static_cast<unsigned>(ch) & 1u) ? Ch::Y : Ch::X;
            entries.push_back({dpair, bit, {PairOf(v.reg, ch), {rch, rch, rch, rch}, Mod::None}});
         }
      };

      for (unsigned h = 0; 2 * h < n; h++) {
         const Reg dpair = Pair(dst_base, h);
         const unsigned i0 = 2 * h;
         const unsigned i1 = i0 + 1;
         if (i1 >= n) {
            push_lane(dpair, 0x1, i0);
            continue;
         }
         const Ch c0 = v.swz[i0], c1 = v.swz[i1];
         if (IsConst(c0) && IsConst(c1)) {
            entries.push_back({dpair, 0x3, {Reg::C(0), {c0, c1, c0, c1}, Mod::None}});
         } else if (!IsConst(c0) && !IsConst(c1) &&
                    (static_cast<unsigned>(c0) / 2) == (static_cast<unsigned>(c1) / 2)) {
            const Ch r0 = (static_cast<unsigned>(c0) & 1u) ? Ch::Y : Ch::X;
            const Ch r1 = (static_cast<unsigned>(c1) & 1u) ? Ch::Y : Ch::X;
            entries.push_back(
               {dpair, 0x3, {PairOf(v.reg, c0), {r0, r1, Ch::Z, Ch::W}, Mod::None}});
         } else {
            push_lane(dpair, 0x1, i0);
            push_lane(dpair, 0x2, i1);
         }
      }
   }
   if (!entries.empty())
      e.ParallelCopy(std::move(entries));
   for (Operand &t : read_temps)
      Unref(t);
   read_temps.clear();
   for (nir_def *d : block_alts) {
      Val &v = V(d);
      if (v.has_alt) {
         Unref(v.alt);
         v.has_alt = false;
      }
   }
   block_alts.clear();
}

void
Tx::BeforeBranch(nir_def *cond)
{
   FlushWait();
   for (nir_def *d : pending_defs) {
      Val &v = V(d);

      if (!v.pending)
         continue;
      auto is_phi_op = [&](const Operand &o) {
         return o.quad >= 0 && static_cast<size_t>(o.quad) < quad_is_phi.size() &&
                quad_is_phi[o.quad];
      };
      const bool cheap_cmp = !v.cmp.chain && v.cmp.kind != 2 &&
                             (key->gxp_fast_int || v.cmp.kind == 0 ||
                              v.cmp.cond == Cond::Eq || v.cmp.cond == Cond::Ne);
      const bool immutable_ops =
         !is_phi_op(v.cmp.a) && !is_phi_op(v.cmp.b) &&
         v.cmp.a.reg.bank != Bank::Internal && v.cmp.b.reg.bank != Bank::Internal;
      if (cond && cheap_cmp && immutable_ops &&
          (d == cond || (v.comps == 1 && v.uses <= 4u)))
         continue;
      if (v.uses > (d == cond ? 1u : 0u))
         Settle(d);
   }
   pending_defs.clear();
   if (stores_unfenced)
      FenceStores();
}

static bool CfListEndsInJump(struct exec_list *list);

void
Tx::CfIf(nir_if *nif)
{
   nir_def *c = nif->condition.ssa;
   Val &v = V(c);
   Cmp t;

   if (!v.set)
      Refuse("value read before it is defined");
   nir_block *after = nir_cf_node_as_block(nir_cf_node_next(&nif->cf_node));
   nir_block *then_last = nir_if_last_then_block(nif);
   nir_block *else_last = nir_if_last_else_block(nif);
   const bool then_empty =
      nir_cf_list_is_empty_block(&nif->then_list) && !HasPhiCopies(then_last, after);
   const bool else_empty =
      nir_cf_list_is_empty_block(&nif->else_list) && !HasPhiCopies(else_last, after);
   if (then_empty && else_empty) {
      BeforeBranch();
      Release(c);
      return;
   }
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

   if (then_empty && !else_empty) {
      const int end = e.NewLabel();
      e.Br(Pred::P0, end);
      CfList(&nif->else_list);
      if (!CfListEndsInJump(&nif->else_list)) {
         BeforeBranch();
         EmitPhiCopies(else_last, after);
      }
      e.Bind(end);
      return;
   }

   const int otherwise = e.NewLabel();

   e.Br(Pred::NotP0, otherwise);
   CfList(&nif->then_list);
   const bool then_jumps = CfListEndsInJump(&nif->then_list);
   if (!then_jumps) {
      BeforeBranch();
      EmitPhiCopies(then_last, after);
   }
   if (else_empty) {
      e.Bind(otherwise);
      return;
   }
   const int end = e.NewLabel();

   if (!then_jumps)
      e.Br(Pred::None, end);
   e.Bind(otherwise);
   CfList(&nif->else_list);
   if (!CfListEndsInJump(&nif->else_list)) {
      BeforeBranch();
      EmitPhiCopies(else_last, after);
   }
   e.Bind(end);
}

static bool
LoopHasContinue(struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_block) {
         nir_block *b = nir_cf_node_as_block(node);
         if (nir_block_ends_in_jump(b) &&
             nir_instr_as_jump(nir_block_last_instr(b))->type == nir_jump_continue)
            return true;
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (LoopHasContinue(&nif->then_list) || LoopHasContinue(&nif->else_list))
            return true;
      }
   }
   return false;
}

static bool
CfListEndsInJump(struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_block) {
         if (nir_block_ends_in_jump(nir_cf_node_as_block(node)))
            return true;
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (CfListEndsInJump(&nif->then_list) && CfListEndsInJump(&nif->else_list))
            return true;
      }
   }
   return false;
}

void
Tx::CfLoop(nir_loop *loop)
{
   if (nir_loop_has_continue_construct(loop))
      Refuse("loop with a continue construct");
   nir_block *pre = nir_cf_node_as_block(nir_cf_node_prev(&loop->cf_node));
   nir_block *header = nir_loop_first_block(loop);
   nir_block *latch = nir_loop_last_block(loop);
   BeforeBranch();
   EmitPhiCopies(pre, header);
   const bool single_trip = !LoopHasContinue(&loop->body) && CfListEndsInJump(&loop->body);
   loops.push_back({e.NewLabel(), e.NewLabel(), {},
                    !single_trip && nir_loop_is_divergent(loop) && SyncIn(&loop->body),
                    single_trip, defs});
   if (!single_trip)
      e.Bind(loops.back().top);
   CfList(&loop->body);
   if (!single_trip && !CfListEndsInJump(&loop->body)) {
      BeforeBranch();
      EmitPhiCopies(latch, header);
      e.Br(Pred::None, loops.back().top);
   }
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
   nir_block *blk = jump->instr.block;
   BeforeBranch();
   if (blk->successors[0])
      EmitPhiCopies(blk, blk->successors[0]);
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
   ClearSsboBaseCache();
   cur_block++;
   nir_foreach_instr(instr, block) {
      if (instr->type == nir_instr_type_phi)
         continue;
      if (!in_secondary &&
          ((!pack_u8_skip.empty() && pack_u8_skip.count(instr)) ||
           (!pred_alu_skip.empty() && pred_alu_skip.count(instr)))) {
         nir_foreach_src(instr, ReleaseSrc, this);
         continue;
      }
      if (!in_secondary && !sec_state.empty()) {
         if (nir_def *d = nir_instr_def(instr)) {
            const SecState st = sec_state[d->index];
            if (st == SecState::Internal)
               continue;
            if (st == SecState::Output) {
               Define(d, sec_out_op[d->index]);
               continue;
            }
         }
      }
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
      opts->sec_hoist_retry = false;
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
         sgx_nir_alpha_to_coverage(s, key->fs.alpha_to_coverage ? key->fs.sample_rate : 0);
         sgx_nir_lower_sample_vars(s, key->fs.sample_rate, key->fs.pos_samples);
         sgx_nir_lower_fs_layer(s, key->fs.layer);
         if (key->fs.clip_dist_mask)
            sgx_nir_lower_fs_clip_dist(s, key->fs.clip_dist_mask);
      }
      bool has_tex = false, has_query_lod = false, has_ms = false, has_gather = false;
      bool has_cube = false, has_buf_tex = false;
      nir_foreach_function_impl(impl, s) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_tex)
                  continue;
               const nir_tex_instr *tex = nir_instr_as_tex(instr);
               has_tex = true;
               if (tex->op == nir_texop_lod)
                  has_query_lod = true;
               else if (tex->op == nir_texop_tg4)
                  has_gather = true;
               if (tex->sampler_dim == GLSL_SAMPLER_DIM_MS)
                  has_ms = true;
               else if (tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE)
                  has_cube = true;
               else if (tex->sampler_dim == GLSL_SAMPLER_DIM_BUF)
                  has_buf_tex = true;
            }
         }
      }
      if (has_tex) {
         if (has_query_lod)
            sgx_nir_lower_query_lod(s, key);
         if (has_ms)
            sgx_nir_lower_ms(s, key);
         if (has_gather)
            sgx_nir_lower_gather(s, key);
         if (key->gxp_mode)
            sgx_nir_lower_const_tex_size(s, key);
         if (has_cube)
            sgx_nir_lower_cube_layers(s, key);
         sgx_nir_lower_npot_wrap(s, key);
         sgx_nir_lower_tex3d(s, key);
         sgx_nir_round_lod(s, key);
         sgx_nir_lower_tex_state(s, key);
         if (has_buf_tex)
            sgx_nir_lower_buffer_textures(s, key);
      }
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
         if (key->vs.depth_clamp)
            sgx_nir_lower_depth_clamp(s, key->vs.clip_halfz);
         sgx_nir_unpack_attribs(s, key);
         sgx_nir_split_flat_outputs(s, key->vs.flat_mask, key->vs.flat_scalar_mask);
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
      /* Split 32-bit multi-component load_const vectors whose uses only ever read
       * a single distinct lane per ALU source so swizzle constants (0, 1, -1, 2, 0.5)
       * move to Bank::Const and other lanes deduplicate individually via SaScalarLiteral. */
      if (!key->gxp_mode) {
         nir_function_impl *cimpl = nir_shader_get_entrypoint(s);
         bool split_any = false;
         nir_foreach_block(cblk, cimpl) {
            nir_foreach_instr_safe(cinstr, cblk) {
               if (cinstr->type != nir_instr_type_load_const)
                  continue;
               nir_load_const_instr *lc = nir_instr_as_load_const(cinstr);
               const unsigned n = lc->def.num_components;
               if (n < 2 || lc->def.bit_size != 32 || list_is_empty(&lc->def.uses))
                  continue;
               bool all_scalar = true;
               nir_foreach_use(u, &lc->def) {
                  if (nir_src_is_if(u)) {
                     all_scalar = false;
                     break;
                  }
                  nir_instr *ui = nir_src_use_instr(u);
                  if (ui->type != nir_instr_type_alu) {
                     all_scalar = false;
                     break;
                  }
                  nir_alu_instr *ua = nir_instr_as_alu(ui);
                  nir_alu_src *asrc = container_of(u, nir_alu_src, src);
                  const unsigned si = static_cast<unsigned>(asrc - ua->src);
                  const unsigned nread = nir_op_infos[ua->op].input_sizes[si]
                                            ? nir_op_infos[ua->op].input_sizes[si]
                                            : ua->def.num_components;
                  unsigned lane0 = asrc->swizzle[0];
                  for (unsigned c = 1; c < nread; c++) {
                     if (asrc->swizzle[c] != lane0) {
                        all_scalar = false;
                        break;
                     }
                  }
                  if (!all_scalar || lane0 >= n) {
                     all_scalar = false;
                     break;
                  }
               }
               if (!all_scalar)
                  continue;
               nir_load_const_instr *sc[4] = {};
               nir_foreach_use_safe(u, &lc->def) {
                  nir_alu_src *asrc = container_of(u, nir_alu_src, src);
                  const unsigned lane = asrc->swizzle[0];
                  if (!sc[lane]) {
                     sc[lane] = nir_load_const_instr_create(s, 1, 32);
                     sc[lane]->value[0] = lc->value[lane];
                     nir_instr_insert(nir_before_instr(&lc->instr), &sc[lane]->instr);
                  }
                  nir_src_rewrite(&asrc->src, &sc[lane]->def);
                  for (unsigned c = 0; c < NIR_MAX_VEC_COMPONENTS; c++)
                     asrc->swizzle[c] = 0;
               }
               nir_instr_remove(&lc->instr);
               split_any = true;
            }
         }
         if (split_any)
            nir_index_ssa_defs(cimpl);
      }
      const unsigned sa_reserve = opts && opts->sa_reserve ? opts->sa_reserve : 8u;
      Tx tx{s, key, sh, sa_reserve};

      tx.spill = opts && opts->spill;
      tx.allow_sec_hoist = !(opts && opts->no_sec_hoist);
      try {
         tx.Run();
         tx.KeepMemTex();
         if (sh->num_sa > SGX_MAX_SA) {
            /* the words it lacked: the caller compiles again keeping them back */
            if (opts)
               opts->sa_short = sh->num_sa - SGX_MAX_SA;
            Refuse(tx.SaFull().c_str());
         }
      } catch (const std::exception &) {
         /* FindPdsTex mutates s in place, so let psp2sgx_program.c retry on fresh NIR */
         if (!key->gxp_mode && tx.UsedSecHoist() && sh->num_sa <= SGX_MAX_SA &&
             opts && !opts->no_sec_hoist)
            opts->sec_hoist_retry = true;
         throw;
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
                                            "scratch", "texborder", "gsprims", "texmem",
                                            "uboword", "uniu8888", "unif16", "ubof16", "texbias"};
         static_assert(ARRAY_SIZE(kinds) == SGX_SA_TEX_BIAS + 1, "a name for each kind");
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
      free(sh->sec_code);
      free(sh->mem_literals);
      free(sh->mem_tex);
      free(sh->sa_dyn_idx);
      free(sh->sa_dyn_slot);
      free(sh->sa_dyn_spans);
      free(sh->sa_template);
      free(sh->sa);
      free(sh);
      return NULL;
   }
   sgx_shader_init_sa_dyn(sh);
   return sh;
}

extern "C" void
sgx_shader_init_sa_dyn(struct sgx_shader *sh)
{
   if (!sh || !sh->num_sa || sh->num_sa > 128)
      return;
   uint8_t *dyn = static_cast<uint8_t *>(malloc(sh->num_sa));
   uint32_t *tmpl = static_cast<uint32_t *>(calloc(sh->num_sa, sizeof(uint32_t)));
   if (!dyn || !tmpl) {
      free(dyn);
      free(tmpl);
      return;
   }
   uint16_t n = 0;
   bool all_uniform = true;
   for (unsigned i = 0; i < sh->num_sa; i++) {
      if (sh->sa[i].kind == SGX_SA_LITERAL) {
         tmpl[i] = sh->sa[i].value;
      } else {
         if (sh->sa[i].kind != SGX_SA_UNIFORM)
            all_uniform = false;
         dyn[n++] = static_cast<uint8_t>(i);
      }
   }
   uint32_t *slots = NULL;
   struct sgx_sa_span *spans = NULL;
   uint16_t num_spans = 0;
   uint32_t max_slot = 0;
   bool contig = false;
   uint8_t dyn_base = 0;
   uint32_t slot_base = 0;
   if (all_uniform && n > 0) {
      slots = static_cast<uint32_t *>(malloc(n * sizeof(uint32_t)));
      if (!slots) {
         free(dyn);
         free(tmpl);
         return;
      }
      {
         dyn_base = dyn[0];
         slot_base = sh->sa[dyn[0]].value;
         contig = true;
         for (uint16_t iter = 0; iter < n; iter++) {
            const uint32_t slot = sh->sa[dyn[iter]].value;
            slots[iter] = slot;
            if (slot > max_slot)
               max_slot = slot;
            if (dyn[iter] != dyn_base + iter || slot != slot_base + iter)
               contig = false;
         }
         if (max_slot <= UINT16_MAX) {
            spans = static_cast<struct sgx_sa_span *>(malloc(n * sizeof(*spans)));
            if (spans) {
               for (uint16_t iter = 0; iter < n; iter++) {
                  const uint8_t d = dyn[iter];
                  const uint16_t s = static_cast<uint16_t>(slots[iter]);
                  if (num_spans > 0) {
                     struct sgx_sa_span *prev = &spans[num_spans - 1];
                     if (d == prev->dst + prev->len &&
                         s == prev->src + prev->len &&
                         prev->len < UINT8_MAX) {
                        prev->len++;
                        continue;
                     }
                  }
                  spans[num_spans].dst = d;
                  spans[num_spans].len = 1;
                  spans[num_spans].src = s;
                  num_spans++;
               }
            }
         }
      }
   }
   bool all_len2 = (spans != NULL && num_spans > 0);
   for (uint16_t iter = 0; all_len2 && iter < num_spans; iter++) {
      if (spans[iter].len != 2)
         all_len2 = false;
   }
   sh->sa_dyn_idx = dyn;
   sh->sa_dyn_slot = slots;
   sh->sa_dyn_spans = spans;
   sh->sa_template = tmpl;
   sh->max_sa_dyn_slot = max_slot;
   sh->sa_dyn_slot_base = slot_base;
   sh->num_sa_dyn = n;
   sh->num_sa_spans = num_spans;
   sh->sa_dyn_base = dyn_base;
   sh->sa_dyn_all_uniform = all_uniform;
   sh->sa_dyn_contig = contig;
   sh->sa_spans_all_len2 = all_len2;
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
   free(sh->sec_code);
   free(sh->mem_literals);
   free(sh->mem_tex);
   free(sh->disasm);
   free(sh->sa_dyn_idx);
   free(sh->sa_dyn_slot);
   free(sh->sa_dyn_spans);
   free(sh->sa_template);
   free(sh->sa);
   free(sh);
}
