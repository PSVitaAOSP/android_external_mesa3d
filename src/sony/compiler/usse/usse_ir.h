/*
 * Copyright 2026 Azahar Emulator Project
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>
#include "usse_encoder.h"

namespace Usse::Ir {

/**
 * The instruction list between the emitters and the encoder. An emitter writes it through
 * the same builder calls the Encoder offers, but may name registers in the virtual bank:
 * `Reg::V(n)` is register n of a virtual unified store laid out in quads (four registers,
 * pair-aligned), so a float4 is V(4q) .. V(4q + 3) and the emitters' base + 2 arithmetic
 * for the second pair holds.
 *
 * Level 1, the first tier (the program a draw waits for, microseconds): liveness by
 * dataflow over the labels and branches (a loop keeps a value live to its back edge), then
 * linear scan over the register classes the emitter offered, in order: the temporaries,
 * then the primary attributes past the inputs, then (vertex programs) the output registers
 * the epilogue writes last. Running out of one class spills the longest-lived value to the
 * next; running out of all refuses the program.
 *
 * Level 2, the second tier (sgxd_shader_tier: off the drawing thread, for programs that
 * draw a lot), first runs the optimising passes, in this order:
 *  - dead stores: an instruction whose only effect is a write to a virtual quad nothing
 *    reads afterwards is dropped;
 *  - global hoist (hoisting level 3): an indexed uniform read whose address register is
 *    written only before every use (a skinning program's MOVA) is read once, after that
 *    write, and later reads of the same index use that quad;
 *  - load hoist (levels 2 and 3): consecutive uniform reads in a block are issued together,
 *    up to `level` of them, and wait once;
 *  - output coalescing: a whole virtual pair moved into an output pair and dead afterwards
 *    is that output pair throughout;
 *  - internal-register reloads: a four-wide load of the same operand into the same
 *    internal register, with neither changed in between, is dropped;
 *  - two-wide chains: four-wide ops accumulating in the internal registers (each reading
 *    the previous result, the last moved out to pairs) become two-wide ops on the unified
 *    store;
 *  - direct two-wide ops: a four-wide op into an internal register whose result is only
 *    moved out to unified-store pairs becomes one two-wide op per pair, when each pair's
 *    two lanes come from one source pair (the compiler's own idiom, `mul.f32 o0.xy,
 *    pa0.xy, sa12.xy`); the loads that fed only it die with it;
 *  - load sources: a load into an internal register whose readers are all two-wide ops,
 *    compares or pack reads gets folded into them (they read the source's pair or lane
 *    directly; commutative ops swap operands for a negated source, compares swap with
 *    the condition flipped) and the load goes;
 *  - results into internal registers: a quad assembled lane by lane only to be loaded
 *    whole into an internal register is assembled in that register;
 *  - internal registers placed again: within a block each full write starts a range,
 *    the ranges go over i0-i2 keeping loaded operands resident (the one loaded again
 *    soonest is spent last), and a load of an operand a register still holds, unchanged
 *    since, is dropped;
 *  - direct two-wide ops again, for the tails the chains leave;
 *  - internal-register dead writes: a write to i0-i2 nothing reads before it is
 *    overwritten, or before the next label or branch, is dropped; dead stores again.
 *
 * The lowering is tried at hoisting levels 3, 2 and 1 (none). A fragment program keeps the
 * level whose register counts let the PDS keep the most pixel tasks in flight (Builder's
 * occupancy), the most hoisting among equals; a vertex program keeps the highest level that
 * fits. The passes are for fewer instructions and fewer registers: a fragment program's
 * register counts decide how many of its pixel tasks a core runs at once (docs/sgxd/usse.md).
 *
 * The hardware's other registers (primary attributes the fetch fills, secondary
 * attributes, the internal registers, the constants, the outputs) are named physically and
 * pass through unchanged.
 */

/// Rows of the vertex uniform buffer repeated past entry 127, so a read at an immediate
/// offset from a neighbouring row's address lands on the row the wrapping index names.
constexpr uint32_t UniformMirrorRows = 4;

enum class Op : uint8_t {
    Phas,
    Nop,
    NopAfterKill,
    Wdf,
    WdfVertex,
    KillUnlessP1,
    DepthF,
    EndVertex,
    EndSecondary,
    Label,
    Br,
    PhaseStart,
    Vec,
    Vec16,
    Mad,
    Dot,
    Comp,
    MoveF32x4,
    PackF16,
    MoveInternal,
    CondMove,
    Test,
    Sample2D,
    Lda32,
    Bitwise,
    MadI16,
    MadI32,
    PackS16,
    Mad2,
    UnpackInt,
    Sta32,
    Idf,
    Lock,                      // u[0] the mutex; u[1] 1 for a release
    Sop2,
    Sop3,
    PackU8,
    UnpackU8,
    Mad16,
    Comp16,
    ParallelCopy,
    LoadSaIndexed,
};

struct CopyEntry {
    Reg dst{};
    uint8_t mask = 0x3;
    Src src{};
};

struct Inst {
    Op op;
    Dst dst{};
    Src src[3]{};
    Reg reg[2]{};
    IOp iop[2]{};
    Pred pred = Pred::None;
    uint8_t u[3]{};
    bool b[2]{};
    int label = -1;
    /// Sop2, Sop3: the SopCtl word; reg[0] the destination, reg[1] source 1, xreg[0] source
    /// 2 and xreg[1] (Sop3) source 0. PackU8: reg[0] the destination, reg[1] and xreg[0] the
    /// F32 lanes' pairs (lo, hi). Kept out of src[] so no pass folds a load into them.
    uint32_t ctl = 0;
    Reg xreg[2]{};
    /// Per-instance sync (psp2cgc's form, Tx::SyncSection): SYNCSTART on a vector operation,
    /// SYNCEND on a branch or a nop. A sync nop is a barrier: nothing moves across it and no
    /// internal register survives it.
    bool sync = false;
    /// Sample2D: src[0] holds gradients (LOD mode 3), not a level.
    bool grad = false;
    /// SKIPINV as given (1 set, 0 clear) where skip_invalid_auto places the rest; -1 placed.
    int8_t skip = -1;
    /// Sample2D: the control words are the quad at xreg[0], not secondary attributes u[0].
    bool reg_state = false;
    /// Sample2D: src[0] (b[0]) is a bias added to the hardware's level (LOD mode 1).
    bool bias = false;
    /// Lda32, Sta32: the address mode LOCAL (Encoder::Lda32), the offset register src[0].
    bool local = false;
};

/// A range of physical registers values may live in, offered in spill order.
struct RegClass {
    Bank bank;
    uint8_t first; ///< first register (pair-aligned)
    uint8_t end;   ///< one past the last
    /// Only values dead before the instruction at this index may use the class (the
    /// vertex epilogue writes the outputs); SIZE_MAX for no limit.
    std::size_t until = SIZE_MAX;
    /// The program's inputs (a pixel program's interpolants and issued texels): each pair is
    /// the program's from its start to its last reference, and free for a value born after it
    /// (Lowering::AllocatePairs only).
    bool inputs = false;
};


struct LowerResult {
    uint32_t temp_count = 0; ///< temporaries used, r0 up
    uint32_t pa_count = 0;   ///< primary attributes used
    uint32_t spilled = 0;    ///< quads that left the first class
    /// The most registers live at one instruction, over all units (AllocatePairs): what the
    /// temporaries and primary attributes could come to with no packing loss.
    uint32_t peak_live = 0;
    /// Where that is (the first such instruction of the lowered list) and the units live
    /// there, each its first virtual register (dumpusse: what holds the registers).
    uint32_t peak_at = 0;
    std::vector<uint16_t> peak_regs;
    std::vector<uint32_t> phase_starts{0};
    /// The scratch an instance takes for the quads spilled (Builder::scratch_sa), 16 bytes each.
    uint32_t scratch_bytes = 0;
    /// The temporaries the last phase uses (the values live past the last PhaseStart),
    /// r0 up; temp_count without a PhaseStart.
    uint32_t phase_temps = 0;
};

class Builder {
public:
    bool skip_invalid = true;
    /// skipinv as psp2cgc places it: on every instruction but those whose results reach the
    /// coordinates of a read with the hardware's own level (its LOD comes from the 2x2 quad's
    /// neighbours, invalid instances included). Takes the place of `skip_invalid`; no branches.
    bool skip_invalid_auto = false;
    /// The next instructions' SKIPINV under skip_invalid_auto: 1 set, 0 clear, -1 placed.
    int8_t force_skip = -1;
    bool secondary = false;
    /// The registers in pairs: a virtual quad no operand reaches across its middle is two
    /// pairs placed apart (Lowering::AllocatePairs), so a scalar or a two-lane value takes two
    /// registers, not four, and a whole quad any even base. The classes then hold only
    /// temporaries and primary attributes.
    bool split_pairs = false;
    /// Two neighbouring F32 operations that do not depend on each other go into one
    /// dual-issue word where one holds them (Encoder::Dual).
    bool dual_issue = false;
    /// The last phase starts with no temporary of the phases before it (it runs per sample:
    /// a value carried into it in a temporary is a lowering error).
    bool last_phase_alone = false;
    /// The secondary attributes of the program's scratch (SGX_SA_SCRATCH 0-5): its base, the
    /// LOCAL offset words of lanes 0-3 (the stride << 16 | 4 x (lane + 1)) and a pipe's bytes;
    /// -1, no spilling. With them, a quad the registers cannot hold lives in each instance's
    /// scratch (Lowering::SpillQuad).
    std::array<int, 6> scratch_sa{-1, -1, -1, -1, -1, -1};
    /// a vertex task's program (its waits WdfVertex)
    bool scratch_vertex = false;
    /// fragment shader (outputs live in Bank::Output, not Bank::PrimAttr)
    bool is_fragment = false;

    std::size_t Count() const {
        return insts.size();
    }
    const std::vector<Inst>& Insts() const {
        return insts;
    }
    /// Whether internal register i<reg> still holds what it held before instruction `from`: no
    /// instruction from there on writes it, and none deschedules the instance (a wait, load,
    /// read or branch, after which no internal register survives).
    bool InternalKept(std::size_t from, uint8_t reg) const;

    int NewLabel();
    void Bind(int label);
    /// `syncend`: SYNCEND, for the instances that take it past a sync section or out of a
    /// loop holding one (emitted even when it branches to the next word).
    void Br(Pred pred, int label, bool syncend = false);
    /// SYNCSTART on the next instruction (a vector operation).
    void SyncNext() {
        sync_next = true;
    }
    /// The nop with SYNCEND that opens a sync section.
    void NopSyncEnd();
    /// The next instruction starts a new phase (the fragment programs' second phase).
    void PhaseStart();

    /// rate: the next phase's, 0 per pixel, 1 selective, 2 per sample
    void Phas(bool wait_all, unsigned rate = 0);
    void Nop();
    void NopAfterKill();
    void Wdf(uint8_t drc);
    void WdfVertex(uint8_t drc);
    void KillUnlessP1();
    void DepthF(Reg src, uint8_t control_sa, bool unless_p1);
    void EndVertex();
    void EndSecondary();
    void Vec(VecOp op, Dst dst, Src src1, Src src2, Pred pred = Pred::None, bool nosched = false);
    /// The F16 forms. An F16 vector's four lanes are a register
    /// pair: `dst.mask` names the pair's registers (bit 0 the first, lanes x and y; bit 1 the
    /// second, z and w), each written whole; the swizzles name F16 lanes. Vec16's DP is a dp4.
    void Vec16(VecOp op, Dst dst, Src src1, Src src2, Pred pred = Pred::None, bool nosched = false,
               uint8_t lane_mask = 0);
    /// VMAD2 in F16, src0 * src1 + src2 over the lanes `dst.mask`'s registers hold; source 0
    /// is a temporary or a primary attribute, the swizzles XYZW or a broadcast (ZWXY for
    /// source 0 too).
    void Mad16(Dst dst, Src src0, Src src1, Src src2);
    /// VECCOMPLEX with F16 source and or destination types: `src_comp` is an F16 lane where
    /// the source is F16; an F16 result goes into the destination register's low half alone.
    void Comp16(CompOp op, Dst dst, Src src, uint8_t src_comp, bool f16_src, bool f16_dst);
    void Mad(Dst dst, Src src1, Src gpi0, Src gpi1, bool vec4, Pred pred = Pred::None,
             bool nosched = false);
    void Dot(Dst dst, Src src1, Src gpi0, bool vec4, Pred pred = Pred::None, bool nosched = false);
    /// A four-wide dot product that is also user clip plane `plane`'s test (psp2cgc's CLPn
    /// output, FDPC4): the TA clips at the plane by the result's sign. A plain write of the
    /// distance leaves the clip flags unset (triangles go missing). Unused: clip planes lock up
    /// the MTE's clipper (docs/sgxd/ta.md).
    void DotClip(Dst dst, Src src1, Src gpi0, uint8_t plane);
    void Mad2(Dst dst, Src src0, Src src1, Src src2, Pred pred = Pred::None);
    void Comp(CompOp op, Dst dst, Src src, uint8_t src_comp, Pred pred = Pred::None,
              bool nosched = false);
    void MoveF32x4(Dst dst, Reg lo, Reg hi, bool nosched = false);
    /// Two-wide cross-bank F32 pair move through VPCK (e.g. mov.f32 o8.xy, (pa2.y, sa4.x)).
    void MoveF32x2(Dst dst, Reg lo, Reg hi, uint8_t sel);
    /// Four F16 lanes of the register pair at `src` as four F32 lanes (pack.f32.f16): a
    /// MoveF32x4 that reads the one pair, so every pass treats it as one.
    void UnpackF16x4(Dst dst, Reg src);
    void PackF16(Dst dst, Reg lo, Reg hi, bool nosched = false);
    /// Every F16 lane from the F32 at `src`'s first register (pack.f16.f32 with the x select),
    /// its neighbour not read.
    void PackF16X(Dst dst, Reg src, uint8_t lane = 0);
    void MoveInternal(Dst dst, Src src, Pred pred = Pred::None, bool nosched = false);
    void CondMove(Dst dst, Src src0, Src src1, Src src2, bool nosched = false);
    void Test(Cond cond, uint8_t pred_n, Src src1, uint8_t chan, Src src2, bool src2_scalar,
              Pred pred = Pred::None, TestAlu alu = TestAlu::Sub);
    /// `fconv` 3 four F32 words, 2 four F16 in two words (Encoder::Sample2D); in Inst::ctl.
    /// `bias`: lod is a bias on the level the hardware takes from the 2x2 block (LOD mode 1).
    void Sample2D(Reg dst, Reg coord, uint8_t sampler_sa, const Reg* lod, uint8_t drc,
                  bool nosched = false, uint8_t fconv = 3, bool bias = false);
    /// Sample2D from a texture of one level, point sampled both ways (b[1]): the result does not
    /// depend on the level, so its coordinates need no neighbouring instance (skip_invalid_auto).
    /// `lanes`: the registers from `dst` the read writes, in dst.mask (Sample2D's four, or two
    /// for a one-channel format: its F32 word in the first, and the destination's 64-bit
    /// alignment keeps the pair). `fconv` as Sample2D's: 2 four F16 lanes in two words.
    void Sample2DPoint(Reg dst, Reg coord, uint8_t sampler_sa, uint8_t drc, uint8_t lanes = 4,
                       uint8_t fconv = 3);
    void SetLastSampleMask(uint8_t mask);
    /// Op::Sample2D with three coordinates (u[2] = 3): Encoder::SampleCube; `bias` as
    /// Sample2D's.
    void SampleCube(Reg dst, Reg coord, uint8_t sampler_sa, uint8_t drc,
                    const Reg* bias = nullptr, uint8_t fconv = 3, bool point = false);
    /// SampleCube in LOD replace (Encoder::SampleCubeLod): b[0] set, bias clear.
    void SampleCubeLod(Reg dst, Reg coord, uint8_t sampler_sa, Reg lod, uint8_t drc,
                       uint8_t fconv = 3);
    /// Sample2D with the level from gradients (`grad`: du/dx, dv/dx, du/dy, dv/dy, a quad):
    /// needs no neighbouring instance, so it takes skip-invalid as any other instruction.
    void Sample2DGrad(Reg dst, Reg coord, uint8_t sampler_sa, Reg grad, uint8_t drc,
                      uint8_t fconv = 3);
    /// Sample2DGrad with the control words in the quad at `state` (Encoder::Sample2DGradState).
    void Sample2DGradState(Reg dst, Reg coord, Reg state, Reg grad, uint8_t drc,
                           uint8_t fconv = 3);
    /// Sample2D in LOD replace with the control words in the quad at `state`
    /// (Encoder::Sample2DLodState).
    void Sample2DLodState(Reg dst, Reg coord, Reg state, Reg lod, uint8_t drc, uint8_t fconv = 3);
    /// Encoder::Lda32; `bypass` in b[1].
    void Lda32(Reg dst, Reg base_sa, const Reg* offset_reg, uint8_t offset_words, uint8_t count,
               uint8_t drc, bool bypass = false, bool local = false);
    /// Encoder::Sta32; `dtype` in u[2].
    /// `offset_reg` (src[0], b[0]) in place of the immediate.
    void Sta32(Reg base, uint8_t offset_words, Reg value, uint8_t drc, uint8_t dtype = 0,
               Pred pred = Pred::None, const Reg* offset_reg = nullptr, bool local = false);
    void Idf(uint8_t drc);
    /// Encoder::Lock and Release: nothing moves across them
    void Lock(uint8_t mutex);
    void Release(uint8_t mutex);
    void Bitwise(BwOp op, Reg dst, IOp src1, IOp src2, Pred pred = Pred::None);
    void MadI16(Reg dst, Reg src0, Reg src1, IOp src2);
    void MadI32(Reg dst, Reg src0, uint8_t imm, Reg src2);
    /// Encoder::MadU32: Op::MadI32 with b[0], the multiplier register in iop[0].
    void MadU32(Reg dst, Reg src0, Reg src1, Reg src2);
    /// Encoder::Ima32: Op::MadI32 with ctl 1, sources 1 and 2 in iop[0] and iop[1], the step
    /// in u[1], negate source 2 in b[1], signed in u[2].
    void Ima32(Reg dst, Reg src0, IOp src1, IOp src2, uint8_t step, bool neg2, bool is_signed,
               Pred pred = Pred::None);
    /// Encoder::PackU16: Op::PackS16 with ctl 1.
    void PackU16(Reg dst, Reg src, uint8_t comp);
    void PackS16(Reg dst, Reg src, uint8_t comp, Pred pred = Pred::None);
    /// The U8 colour forms (Encoder::Sop2, Sop3, PackU8, UnpackU8). A U8 value is one 32-bit
    /// register; a virtual one sits at its quad's first register.
    void Sop2(Reg dst, Reg src1, Reg src2, const SopCtl& c, bool end = false);
    void Sop3(Reg dst, Reg src0, Reg src1, Reg src2, const SopCtl& c, bool end = false);
    /// `sel`: Encoder::PackU8's lane selects, in Inst::u[0].
    void PackU8(Reg dst, Reg lo, Reg hi, uint8_t sel = PackSelIdentity);
    /// PackU8 from four F16 lanes in the one pair at `src` (Inst::b[1]).
    void PackU8F16(Reg dst, Reg src, uint8_t sel = PackSelIdentity);
    void UnpackU8(Dst dst, Reg src, uint8_t sel = PackSelIdentity);
    /// Lane `select` of the 64-bit register pair at `src` into the register `dst`, as an
    /// integer-valued float (VPCK to F32 without the scale flag, which writes lane x only):
    /// `format` is VPCK's source format, 0 U8 and 1 S8 (select a byte, 0-3 of the even
    /// register) or 4 S16 (select a half, 0-3 over the pair).
    void UnpackInt(Reg dst, Reg src, uint8_t select, uint8_t format = 0);
    /// Simultaneous SSA phi-edge copy lowered after register allocation.
    void ParallelCopy(std::vector<CopyEntry> entries);
    /// Dynamic SA table read via index1: dst[0..count-1] = sa[idx * mul + base_sa + 0..count-1].
    void LoadSaIndexed(Reg dst, Reg idx, uint8_t mul, uint8_t base_sa, uint8_t count);

    /// Where virtual quads may live, in spill order. Without a call, the temporaries.
    void AddClass(RegClass cls);
    /// Remap Bank::SecAttr registers with n >= sym_base to new_base + (n - sym_base);
    /// if to_pa is true, also convert all Bank::SecAttr operands to Bank::PrimAttr
    /// (for lowering a secondary program before Encoder::secondary).
    void RemapSecAttr(uint16_t sym_base, uint16_t new_base, bool to_pa = false);
    /// Number of IR instructions currently queued in the builder.
    std::size_t InstCount() const { return insts.size(); }
    /// Mark virtual quad `quad` as temp-only so register allocation never places it in PrimAttr.
    void MarkTempOnly(uint32_t quad) {
        temp_only_quads.push_back(quad);
    }

    /// Runs the passes (level 2 adds the optimising ones), allocates, and encodes into `e`
    /// (the caller then patches kills and places the nosched bits). Throws
    /// std::runtime_error when the values do not fit.
    LowerResult Lower(Encoder& e, int level = 1);
    /// With the optimising passes: the instances a placement lets run at once, from its
    /// temporaries and the primary attributes it spilled to. Set, every hoisting level is
    /// lowered and the one with the most instances kept (the most hoisting among equals):
    /// hoisted loads wait together but live longer, and the registers decide how many tasks
    /// hide the waits that are left. Unset, the most hoisting that fits.
    std::function<uint32_t(uint32_t temps, uint32_t pa)> occupancy;

private:
    Inst& Push(Op op);
    std::vector<Inst> insts;
    std::vector<std::vector<CopyEntry>> par_copies;
    std::vector<RegClass> classes;
    std::vector<uint32_t> temp_only_quads;
    int label_count = 0;
    bool sync_next = false;
};

} // namespace Usse::Ir
