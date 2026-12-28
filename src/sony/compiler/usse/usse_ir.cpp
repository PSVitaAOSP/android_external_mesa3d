/*
 * Copyright 2026 Azahar Emulator Project
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#include <algorithm>
#include <cassert>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <utility>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include "usse_ir.h"
#include "usse_bits.h"

namespace Usse::Ir {

namespace {

[[noreturn]] void Fail(const std::string& what) {
    throw std::runtime_error("usse ir: " + what);
}

bool IsVirtual(Reg r) {
    return r.bank == Bank::Virtual;
}


uint32_t QuadOf(Reg r) {
    return r.n / 4;
}

struct Ref {
    Reg* reg;
    bool def;
};

class RefList {
public:
    static constexpr std::size_t InlineCap = 12;

    void clear() {
        inline_n = 0;
        if (!spill.empty()) {
            spill.clear();
        }
    }
    void push_back(const Ref& r) {
        if (spill.empty() && inline_n < InlineCap) {
            inline_items[inline_n++] = r;
            return;
        }
        if (spill.empty()) {
            spill.reserve(InlineCap * 2);
            spill.insert(spill.end(), inline_items, inline_items + inline_n);
        }
        spill.push_back(r);
    }
    [[nodiscard]] std::size_t size() const {
        return spill.empty() ? inline_n : spill.size();
    }
    [[nodiscard]] bool empty() const {
        return spill.empty() && inline_n == 0;
    }
    const Ref& operator[](std::size_t k) const {
        return spill.empty() ? inline_items[k] : spill[k];
    }
    const Ref* begin() const {
        return spill.empty() ? inline_items : spill.data();
    }
    const Ref* end() const {
        return spill.empty() ? (inline_items + inline_n) : (spill.data() + spill.size());
    }

private:
    Ref inline_items[InlineCap];
    uint8_t inline_n = 0;
    std::vector<Ref> spill;
};

/// The registers an instruction touches, in a fixed order; `hi` of a four-wide move is
/// unused when `lo` is internal, and a load or sample defines a whole quad.
void Refs(Inst& i, RefList& out, std::vector<std::vector<CopyEntry>>* pc = nullptr) {
    out.clear();
    if (i.op == Op::ParallelCopy) {
        if (pc != nullptr && i.ctl < pc->size()) {
            for (CopyEntry& ce : (*pc)[i.ctl]) {
                out.push_back({&ce.dst, true});
                out.push_back({&ce.src.reg, false});
            }
        }
        return;
    }
    switch (i.op) {
    case Op::Vec:
    case Op::Vec16:
        out.push_back({&i.dst.reg, true});
        out.push_back({&i.src[0].reg, false});
        out.push_back({&i.src[1].reg, false});
        break;
    case Op::Mad:
    case Op::Mad2:
    case Op::Mad16:
    case Op::CondMove:
        out.push_back({&i.dst.reg, true});
        out.push_back({&i.src[0].reg, false});
        out.push_back({&i.src[1].reg, false});
        out.push_back({&i.src[2].reg, false});
        break;
    case Op::Dot:
        out.push_back({&i.dst.reg, true});
        out.push_back({&i.src[0].reg, false});
        out.push_back({&i.src[1].reg, false});
        break;
    case Op::Comp:
    case Op::Comp16:
    case Op::MoveInternal:
        out.push_back({&i.dst.reg, true});
        out.push_back({&i.src[0].reg, false});
        break;
    case Op::MoveF32x4:
    case Op::PackF16:
        out.push_back({&i.dst.reg, true});
        out.push_back({&i.reg[0], false});
        if (i.reg[0].bank != Bank::Internal) {
            out.push_back({&i.reg[1], false});
        }
        break;
    case Op::Test:
        out.push_back({&i.src[0].reg, false});
        out.push_back({&i.src[1].reg, false});
        break;
    case Op::Sample2D:
        out.push_back({&i.reg[0], true});
        out.push_back({&i.reg[1], false});
        if (i.b[0]) {
            out.push_back({&i.src[0].reg, false});
        }
        if (i.reg_state) {
            out.push_back({&i.xreg[0], false});
        }
        break;
    case Op::Lda32:
        out.push_back({&i.reg[0], true});
        out.push_back({&i.reg[1], false});
        if (i.b[0]) {
            out.push_back({&i.src[0].reg, false});
        }
        break;
    case Op::Bitwise:
        out.push_back({&i.reg[0], true});
        if (!i.iop[0].imm) {
            out.push_back({&i.iop[0].reg, false});
        }
        if (!i.iop[1].imm) {
            out.push_back({&i.iop[1].reg, false});
        }
        break;
    case Op::MadI16:
        out.push_back({&i.reg[0], true});
        out.push_back({&i.reg[1], false});
        out.push_back({&i.src[0].reg, false});
        if (!i.iop[0].imm) {
            out.push_back({&i.iop[0].reg, false});
        }
        break;
    case Op::MadI32:
        out.push_back({&i.reg[0], true});
        out.push_back({&i.reg[1], false});
        if (i.ctl == 1) {
            for (IOp& o : i.iop) {
                if (!o.imm) {
                    out.push_back({&o.reg, false});
                }
            }
            break;
        }
        out.push_back({&i.src[0].reg, false});
        if (i.b[0]) {
            out.push_back({&i.iop[0].reg, false});
        }
        break;
    case Op::PackS16:
    case Op::UnpackInt:
        out.push_back({&i.reg[0], true});
        out.push_back({&i.reg[1], false});
        break;
    case Op::DepthF:
        out.push_back({&i.reg[0], false});
        break;
    case Op::Sta32:
        out.push_back({&i.reg[0], false});
        out.push_back({&i.reg[1], false});
        if (i.b[0]) {
            out.push_back({&i.src[0].reg, false});
        }
        break;
    case Op::Sop2:
    case Op::Sop3:
        out.push_back({&i.reg[0], true});
        out.push_back({&i.reg[1], false});
        out.push_back({&i.xreg[0], false});
        if (i.op == Op::Sop3) {
            out.push_back({&i.xreg[1], false});
        }
        break;
    case Op::PackU8:
        out.push_back({&i.reg[0], true});
        out.push_back({&i.reg[1], false});
        if (i.reg[1].bank != Bank::Internal && !i.b[1]) {
            out.push_back({&i.xreg[0], false});
        }
        break;
    case Op::UnpackU8:
        out.push_back({&i.dst.reg, true});
        out.push_back({&i.reg[0], false});
        break;
    case Op::LoadSaIndexed:
        out.push_back({&i.reg[0], true});
        out.push_back({&i.reg[1], false});
        break;
    default:
        break;
    }
}

/// Whether removing the instruction changes nothing but its destination register.
bool PureWrite(const Inst& i) {
    switch (i.op) {
    case Op::Vec:
    case Op::Vec16:
    case Op::Mad:
    case Op::Mad2:
    case Op::Mad16:
    case Op::Dot:
    case Op::Comp:
    case Op::Comp16:
    case Op::MoveF32x4:
    case Op::PackF16:
    case Op::MoveInternal:
    case Op::CondMove:
    case Op::Bitwise:
    case Op::MadI16:
    case Op::MadI32:
    case Op::PackS16:
    case Op::UnpackInt:
    case Op::Sop2:
    case Op::Sop3:
    case Op::PackU8:
    case Op::UnpackU8:
    case Op::LoadSaIndexed:
        return true;
    default:
        return false; // loads and samples have waits paired with them; tests write predicates
    }
}

/// A four-wide load of a unified-store operand into an internal register: what the
/// emitters write to read an operand with a free swizzle.
bool IsInternalLoad(const Inst& i) {
    return i.op == Op::Vec && static_cast<VecOp>(i.u[0]) == VecOp::Mul &&
           i.dst.reg.bank == Bank::Internal && i.dst.mask == 0xf && i.pred == Pred::None &&
           i.src[1].reg.bank == Bank::Const && i.src[1].reg.n == 2 && i.src[1].swz == XXXX &&
           i.src[1].mod == Mod::None && i.src[0].reg.bank != Bank::Internal;
}

bool SameReg(Reg a, Reg b) {
    return a.bank == b.bank && a.n == b.n;
}

const char* OpName(Op op) {
    static const char* names[] = {
        "phas",     "nop",          "nop_after_kill",
        "wdf",      "wdf_vertex",   "kill_unless_p1",
        "depthf",   "end",          "end_secondary",
        "label",    "br",           "phase_start",
        "vec",      "vec16",        "mad",
        "dot",      "comp",         "mov_f32x4",
        "pack_f16", "mov_internal", "cond_mov",
        "test",     "sample2d",     "lda32",
        "bitwise",  "mad_i16",      "mad_i32",
        "pack_s16", "mad2",         "unpack_u8",
        "sta32",    "idf",          "lock",
        "sop2",     "sop3",         "pack_u8",
        "unpack_u8n", "mad16",      "comp16",
        "par_copy",   "ld_sa_idx",
    };
    const auto n = static_cast<std::size_t>(op);
    return n < sizeof(names) / sizeof(names[0]) ? names[n] : "?";
}

std::string RegName(Reg r) {
    static const char* banks[] = {"r", "pa", "sa", "i", "c", "o", "v", "?"};
    const auto b = static_cast<std::size_t>(r.bank);
    return std::string(b < 7 ? banks[b] : "?") + std::to_string(r.n);
}

std::string SrcName(const Src& s) {
    static const char chans[] = "xyzw01th";
    std::string out = RegName(s.reg) + ".";
    for (int l = 0; l < 4; l++) {
        out += chans[static_cast<int>(s.swz[l]) & 7];
    }
    static const char* mods[] = {"", "-", "|", "-|"};
    return mods[static_cast<int>(s.mod) & 3] + out;
}

std::string Describe(Inst& i) {
    RefList refs;
    Refs(i, refs);
    std::string out = OpName(i.op);
    if (i.op == Op::Br || i.op == Op::Label) {
        out += " L" + std::to_string(i.label);
    }
    for (const Ref& r : refs) {
        out += r.def ? " >" : " ";
        out += RegName(*r.reg);
    }
    static const char* preds[] = {"", "p0", "p1", "p2", "!p0", "!p1"};
    out += " |";
    out += std::string(" pred=") + preds[static_cast<int>(i.pred) % 6];
    out += " dst=" + RegName(i.dst.reg) + ":" + std::to_string(i.dst.mask);
    for (int k = 0; k < 3; k++) {
        out += " s" + std::to_string(k) + "=" + SrcName(i.src[k]);
    }
    out += " r0=" + RegName(i.reg[0]) + " r1=" + RegName(i.reg[1]);
    if (i.op == Op::Sop2 || i.op == Op::Sop3 || i.op == Op::PackU8) {
        out += " x0=" + RegName(i.xreg[0]) + " x1=" + RegName(i.xreg[1]) +
               " ctl=" + std::to_string(i.ctl);
    }
    out += " u=" + std::to_string(i.u[0]) + "," + std::to_string(i.u[1]) + "," + std::to_string(i.u[2]);
    out += " b=" + std::to_string(i.b[0]) + "," + std::to_string(i.b[1]);
    for (int k = 0; k < 2; k++) {
        out += " iop" + std::to_string(k) + "=" +
               (i.iop[k].imm ? "#" + std::to_string(i.iop[k].value) : RegName(i.iop[k].reg));
    }
    return out;
}

/// A read whose level the hardware takes from the 2x2 block (no level or gradients of its own,
/// or a bias on that level): its invalid instances' coordinates count, so they are computed.
bool NeedsBlock(const Inst& i) {
    return (!i.b[0] && !i.b[1]) || i.bias;
}

/// Where no internal register survives: labels and branches (the scheduler's instance
/// switch cannot be held across them), and the waits and memory reads that deschedule
/// the instance (psp2cgc hoists every uniform-buffer load ahead of its internal-register
/// work).
bool IsBarrier(const Inst& i) {
    switch (i.op) {
    case Op::Nop:
        return i.sync;
    case Op::Label:
    case Op::Br:
    case Op::PhaseStart:
    case Op::Wdf:
    case Op::WdfVertex:
    case Op::Lda32:
    case Op::Sta32:
    case Op::Idf:
    case Op::Lock:
    case Op::Sample2D:
    case Op::Phas:
    case Op::ParallelCopy:
        return true;
    default:
        return false;
    }
}

Mod Compose(Mod outer, Mod inner) {
    const bool outer_abs = outer == Mod::Abs || outer == Mod::NegAbs;
    const bool outer_neg = outer == Mod::Neg || outer == Mod::NegAbs;
    const bool inner_abs = inner == Mod::Abs || inner == Mod::NegAbs;
    const bool inner_neg = inner == Mod::Neg || inner == Mod::NegAbs;
    // An outer abs forgets the inner sign; an outer negation flips it.
    const bool abs = outer_abs || inner_abs;
    const bool neg = outer_abs ? outer_neg : (inner_neg != outer_neg);
    return abs ? (neg ? Mod::NegAbs : Mod::Abs) : (neg ? Mod::Neg : Mod::None);
}

} // Anonymous namespace

Inst& Builder::Push(Op op) {
    insts.push_back(Inst{op});
    insts.back().skip = force_skip;
    if (sync_next) {
        if (op != Op::Vec) {
            Fail("SYNCSTART on an instruction other than a vector operation");
        }
        insts.back().sync = true;
        sync_next = false;
    }
    return insts.back();
}

void Builder::NopSyncEnd() {
    Push(Op::Nop).sync = true;
}

int Builder::NewLabel() {
    return label_count++;
}

void Builder::Bind(int label) {
    Push(Op::Label).label = label;
}

void Builder::Br(Pred pred, int label, bool syncend) {
    Inst& i = Push(Op::Br);
    i.pred = pred;
    i.label = label;
    i.sync = syncend;
}

void Builder::PhaseStart() {
    Push(Op::PhaseStart);
}

void Builder::Phas(bool wait_all, unsigned rate) {
    Inst& i = Push(Op::Phas);
    i.b[0] = wait_all;
    i.u[0] = static_cast<uint8_t>(rate);
}
void Builder::Nop() {
    Push(Op::Nop);
}
void Builder::NopAfterKill() {
    Push(Op::NopAfterKill);
}
void Builder::Wdf(uint8_t drc) {
    Push(Op::Wdf).u[0] = drc;
}
void Builder::WdfVertex(uint8_t drc) {
    Push(Op::WdfVertex).u[0] = drc;
}
void Builder::KillUnlessP1() {
    Push(Op::KillUnlessP1);
}
void Builder::DepthF(Reg src, uint8_t control_sa, bool unless_p1) {
    Inst& i = Push(Op::DepthF);
    i.reg[0] = src;
    i.u[0] = control_sa;
    i.u[1] = unless_p1;
}
void Builder::EndVertex() {
    Push(Op::EndVertex);
}
void Builder::EndSecondary() {
    Push(Op::EndSecondary);
}

void Builder::Vec(VecOp op, Dst dst, Src src1, Src src2, Pred pred, bool) {
    Inst& i = Push(Op::Vec);
    i.u[0] = static_cast<uint8_t>(op);
    i.dst = dst;
    i.src[0] = src1;
    i.src[1] = src2;
    i.pred = pred;
}

void Builder::Vec16(VecOp op, Dst dst, Src src1, Src src2, Pred pred, bool, uint8_t lane_mask) {
    if ((dst.mask & ~3u) != 0) {
        Fail("an F16 operation's mask names the pair's two registers");
    }
    Inst& i = Push(Op::Vec16);
    i.u[0] = static_cast<uint8_t>(op);
    i.u[1] = lane_mask & 0xfu;
    i.dst = dst;
    i.src[0] = src1;
    i.src[1] = src2;
    i.pred = pred;
}

void Builder::Mad16(Dst dst, Src src0, Src src1, Src src2) {
    if ((dst.mask & ~3u) != 0) {
        Fail("an F16 operation's mask names the pair's two registers");
    }
    Inst& i = Push(Op::Mad16);
    i.dst = dst;
    i.src[0] = src0;
    i.src[1] = src1;
    i.src[2] = src2;
}

void Builder::Comp16(CompOp op, Dst dst, Src src, uint8_t src_comp, bool f16_src, bool f16_dst) {
    Inst& i = Push(Op::Comp16);
    i.u[0] = static_cast<uint8_t>(op);
    i.u[1] = src_comp;
    i.b[0] = f16_src;
    i.b[1] = f16_dst;
    i.dst = dst;
    i.src[0] = src;
}

void Builder::Mad(Dst dst, Src src1, Src gpi0, Src gpi1, bool vec4, Pred pred, bool) {
    Inst& i = Push(Op::Mad);
    i.dst = dst;
    i.src[0] = src1;
    i.src[1] = gpi0;
    i.src[2] = gpi1;
    i.b[0] = vec4;
    i.pred = pred;
}

void Builder::Mad2(Dst dst, Src src0, Src src1, Src src2, Pred pred) {
    Inst& i = Push(Op::Mad2);
    i.dst = dst;
    i.src[0] = src0;
    i.src[1] = src1;
    i.src[2] = src2;
    i.pred = pred;
}

void Builder::Dot(Dst dst, Src src1, Src gpi0, bool vec4, Pred pred, bool) {
    Inst& i = Push(Op::Dot);
    i.dst = dst;
    i.src[0] = src1;
    i.src[1] = gpi0;
    i.b[0] = vec4;
    i.pred = pred;
}

void Builder::DotClip(Dst dst, Src src1, Src gpi0, uint8_t plane) {
    Dot(dst, src1, gpi0, true);
    insts.back().u[2] = static_cast<uint8_t>(plane + 1);
}

void Builder::Comp(CompOp op, Dst dst, Src src, uint8_t src_comp, Pred pred, bool) {
    Inst& i = Push(Op::Comp);
    i.u[0] = static_cast<uint8_t>(op);
    i.u[1] = src_comp;
    i.dst = dst;
    i.src[0] = src;
    i.pred = pred;
}

void Builder::MoveF32x4(Dst dst, Reg lo, Reg hi, bool) {
    Inst& i = Push(Op::MoveF32x4);
    i.dst = dst;
    i.reg[0] = lo;
    i.reg[1] = hi;
}

void Builder::MoveF32x2(Dst dst, Reg lo, Reg hi, uint8_t sel) {
    MoveF32x4(dst, lo, hi);
    insts.back().b[1] = true;
    insts.back().u[0] = sel;
}

void Builder::UnpackF16x4(Dst dst, Reg src) {
    // From a fixed pair (an issued F16 iterator) or a virtual one (an F16 texture read): the
    // liveness reads the one pair (MoveF32x4's b[0]).
    if (dst.reg.bank != Bank::Internal) {
        Fail("an F16 unpack goes into an internal register");
    }
    MoveF32x4(dst, src, src);
    insts.back().b[0] = true;
}

void Builder::PackF16(Dst dst, Reg lo, Reg hi, bool) {
    Inst& i = Push(Op::PackF16);
    i.dst = dst;
    i.reg[0] = lo;
    i.reg[1] = hi;
}

void Builder::PackF16X(Dst dst, Reg src, uint8_t lane) {
    PackF16(dst, src, src);
    insts.back().b[1] = true;
    insts.back().u[0] = lane;
}

void Builder::MoveInternal(Dst dst, Src src, Pred pred, bool) {
    Inst& i = Push(Op::MoveInternal);
    i.dst = dst;
    i.src[0] = src;
    i.pred = pred;
}

void Builder::CondMove(Dst dst, Src src0, Src src1, Src src2, bool) {
    Inst& i = Push(Op::CondMove);
    i.dst = dst;
    i.src[0] = src0;
    i.src[1] = src1;
    i.src[2] = src2;
}

void Builder::Test(Cond cond, uint8_t pred_n, Src src1, uint8_t chan, Src src2, bool src2_scalar,
                   Pred pred, TestAlu alu) {
    Inst& i = Push(Op::Test);
    i.u[0] = static_cast<uint8_t>(cond);
    i.u[1] = pred_n;
    i.u[2] = chan;
    i.src[0] = src1;
    i.src[1] = src2;
    i.b[0] = src2_scalar;
    i.pred = pred;
    i.ctl = static_cast<uint32_t>(alu);
}

void Builder::SampleCube(Reg dst, Reg coord, uint8_t sampler_sa, uint8_t drc, const Reg* bias,
                         uint8_t fconv, bool point) {
    Sample2D(dst, coord, sampler_sa, bias, drc, false, fconv, bias != nullptr);
    insts.back().u[2] = 3;
    insts.back().b[1] = point && bias == nullptr;
}

void Builder::SampleCubeLod(Reg dst, Reg coord, uint8_t sampler_sa, Reg lod, uint8_t drc,
                            uint8_t fconv) {
    Sample2D(dst, coord, sampler_sa, &lod, drc, false, fconv);
    insts.back().u[2] = 3;
}

void Builder::Sample2D(Reg dst, Reg coord, uint8_t sampler_sa, const Reg* lod, uint8_t drc, bool,
                       uint8_t fconv, bool bias) {
    Inst& i = Push(Op::Sample2D);
    i.bias = bias;
    i.dst.mask = (fconv == 2) ? 0x3 : 0xf;
    i.reg[0] = dst;
    i.reg[1] = coord;
    i.u[0] = sampler_sa;
    i.u[1] = drc;
    i.u[2] = 2; // coordinates
    i.ctl = fconv;
    i.b[0] = lod != nullptr;
    if (lod != nullptr) {
        i.src[0].reg = *lod;
    }
}

bool Builder::InternalKept(std::size_t from, uint8_t reg) const {
    RefList refs;
    for (std::size_t i = from; i < insts.size(); i++) {
        Inst& inst = const_cast<Inst&>(insts[i]);
        if (IsBarrier(inst)) {
            return false;
        }
        Refs(inst, refs);
        for (const Ref& r : refs) {
            if (r.def && r.reg->bank == Bank::Internal && r.reg->n == reg) {
                return false;
            }
        }
    }
    return true;
}

void Builder::Sample2DGrad(Reg dst, Reg coord, uint8_t sampler_sa, Reg grad, uint8_t drc,
                           uint8_t fconv) {
    Sample2D(dst, coord, sampler_sa, &grad, drc, false, fconv);
    insts.back().grad = true;
}

void Builder::Sample2DGradState(Reg dst, Reg coord, Reg state, Reg grad, uint8_t drc,
                                uint8_t fconv) {
    Sample2DGrad(dst, coord, 0, grad, drc, fconv);
    insts.back().reg_state = true;
    insts.back().xreg[0] = state;
}

void Builder::Sample2DLodState(Reg dst, Reg coord, Reg state, Reg lod, uint8_t drc,
                               uint8_t fconv) {
    Sample2D(dst, coord, 0, &lod, drc, false, fconv);
    insts.back().reg_state = true;
    insts.back().xreg[0] = state;
}

void Builder::Sample2DPoint(Reg dst, Reg coord, uint8_t sampler_sa, uint8_t drc, uint8_t lanes,
                            uint8_t fconv) {
    Sample2D(dst, coord, sampler_sa, nullptr, drc, false, fconv);
    insts.back().b[1] = true;
    insts.back().dst.mask = static_cast<uint8_t>((1u << lanes) - 1);
}

void Builder::SetLastSampleMask(uint8_t mask) {
    if (!insts.empty() && insts.back().op == Op::Sample2D) {
        insts.back().dst.mask = mask;
    }
}

void Builder::Lda32(Reg dst, Reg base_sa, const Reg* offset_reg, uint8_t offset_words,
                    uint8_t count, uint8_t drc, bool bypass, bool local) {
    // Liveness and allocation work on quads: a wider load's other quads would get homes
    // of their own and never be written.
    if (IsVirtual(dst) && (dst.n & 3) + count > 4) {
        Fail("a load into virtual registers crosses a quad");
    }
    Inst& i = Push(Op::Lda32);
    i.reg[0] = dst;
    i.reg[1] = base_sa;
    i.u[0] = offset_words;
    i.u[1] = count;
    i.u[2] = drc;
    i.b[0] = offset_reg != nullptr;
    i.b[1] = bypass;
    i.local = local;
    if (offset_reg != nullptr) {
        i.src[0].reg = *offset_reg;
    }
}

void Builder::Sta32(Reg base, uint8_t offset_words, Reg value, uint8_t drc, uint8_t dtype,
                    Pred pred, const Reg* offset_reg, bool local) {
    Inst& i = Push(Op::Sta32);
    i.pred = pred;
    i.reg[0] = base;
    i.reg[1] = value;
    i.u[0] = offset_words;
    i.u[1] = drc;
    i.u[2] = dtype;
    i.b[0] = offset_reg != nullptr;
    i.local = local;
    if (offset_reg != nullptr) {
        i.src[0].reg = *offset_reg;
    }
}

void Builder::Idf(uint8_t drc) {
    Push(Op::Idf).u[0] = drc;
}

void Builder::Lock(uint8_t mutex) {
    Push(Op::Lock).u[0] = mutex;
}

void Builder::Release(uint8_t mutex) {
    Inst& i = Push(Op::Lock);
    i.u[0] = mutex;
    i.u[1] = 1;
}

void Builder::Bitwise(BwOp op, Reg dst, IOp src1, IOp src2, Pred pred) {
    Inst& i = Push(Op::Bitwise);
    i.u[0] = static_cast<uint8_t>(op);
    i.reg[0] = dst;
    i.iop[0] = src1;
    i.iop[1] = src2;
    i.pred = pred;
}

void Builder::MadI16(Reg dst, Reg src0, Reg src1, IOp src2) {
    Inst& i = Push(Op::MadI16);
    i.reg[0] = dst;
    i.reg[1] = src0;
    i.src[0].reg = src1;
    i.iop[0] = src2;
}

void Builder::MadI32(Reg dst, Reg src0, uint8_t imm, Reg src2) {
    Inst& i = Push(Op::MadI32);
    i.reg[0] = dst;
    i.reg[1] = src0;
    i.u[0] = imm;
    i.src[0].reg = src2;
}

void Builder::MadU32(Reg dst, Reg src0, Reg src1, Reg src2) {
    Inst& i = Push(Op::MadI32);
    i.reg[0] = dst;
    i.reg[1] = src0;
    i.b[0] = true;
    i.iop[0] = IOp::R(src1);
    i.src[0].reg = src2;
}

void Builder::Ima32(Reg dst, Reg src0, IOp src1, IOp src2, uint8_t step, bool neg2,
                    bool is_signed, Pred pred) {
    Inst& i = Push(Op::MadI32);
    i.ctl = 1;
    i.reg[0] = dst;
    i.reg[1] = src0;
    i.iop[0] = src1;
    i.iop[1] = src2;
    i.u[1] = step;
    i.b[1] = neg2;
    i.u[2] = is_signed ? 1 : 0;
    i.pred = pred;
}

void Builder::PackU16(Reg dst, Reg src, uint8_t comp) {
    PackS16(dst, src, comp);
    insts.back().ctl = 1;
}

void Builder::PackS16(Reg dst, Reg src, uint8_t comp, Pred pred) {
    Inst& i = Push(Op::PackS16);
    i.reg[0] = dst;
    i.reg[1] = src;
    i.u[0] = comp;
    i.pred = pred;
}

void Builder::UnpackInt(Reg dst, Reg src, uint8_t select, uint8_t format) {
    Inst& i = Push(Op::UnpackInt);
    i.reg[0] = dst;
    i.reg[1] = src;
    i.u[0] = select;
    i.u[1] = format;
}

void Builder::ParallelCopy(std::vector<CopyEntry> entries) {
    if (entries.empty()) {
        return;
    }
    const uint32_t idx = static_cast<uint32_t>(par_copies.size());
    par_copies.push_back(std::move(entries));
    Inst& i = Push(Op::ParallelCopy);
    i.ctl = idx;
}

void Builder::LoadSaIndexed(Reg dst, Reg idx, uint8_t mul, uint8_t base_sa, uint8_t count) {
    Inst& i = Push(Op::LoadSaIndexed);
    i.reg[0] = dst;
    i.reg[1] = idx;
    i.u[0] = mul;
    i.u[1] = base_sa;
    i.u[2] = count;
}

void Builder::Sop2(Reg dst, Reg src1, Reg src2, const SopCtl& c, bool end) {
    Inst& i = Push(Op::Sop2);
    i.reg[0] = dst;
    i.reg[1] = src1;
    i.xreg[0] = src2;
    i.ctl = c.Pack();
    i.b[0] = end;
}

void Builder::Sop3(Reg dst, Reg src0, Reg src1, Reg src2, const SopCtl& c, bool end) {
    Inst& i = Push(Op::Sop3);
    i.reg[0] = dst;
    i.reg[1] = src1;
    i.xreg[0] = src2;
    i.xreg[1] = src0;
    i.ctl = c.Pack();
    i.b[0] = end;
}

void Builder::PackU8(Reg dst, Reg lo, Reg hi, uint8_t sel) {
    Inst& i = Push(Op::PackU8);
    i.reg[0] = dst;
    i.reg[1] = lo;
    i.xreg[0] = hi;
    i.u[0] = sel;
}

void Builder::PackU8F16(Reg dst, Reg src, uint8_t sel) {
    Inst& i = Push(Op::PackU8);
    i.reg[0] = dst;
    i.reg[1] = src;
    i.b[1] = true;
    i.u[0] = sel;
}

void Builder::UnpackU8(Dst dst, Reg src, uint8_t sel) {
    Inst& i = Push(Op::UnpackU8);
    i.dst = dst;
    i.reg[0] = src;
    i.u[0] = sel;
}

void Builder::AddClass(RegClass cls) {
    classes.push_back(cls);
}

namespace {

/// Maximum virtual quads representable in 16-bit Reg::n (4 registers per quad).
constexpr uint32_t MaxVirtualQuads = 16384;

/// Dynamic flat bit-matrix of virtual quad lanes: rows = insts.size(), 4 lanes per row,
/// qwords = max(1, (quad_count + 63) / 64) 64-bit words per lane.
struct QuadLanesTable {
    std::size_t rows = 0;
    uint32_t qwords = 0;
    std::vector<uint64_t> data; // [(row * 4 + lane) * qwords + w]

    void Reset(std::size_t n, uint32_t qw) {
        rows = n;
        qwords = qw;
        const std::size_t sz = n * 4 * static_cast<std::size_t>(qw);
        data.resize(sz);
        if (sz != 0) {
            std::memset(data.data(), 0, sz * sizeof(uint64_t));
        }
    }
    void ResizeUninit(std::size_t n, uint32_t qw) {
        rows = n;
        qwords = qw;
        data.resize(n * 4 * static_cast<std::size_t>(qw));
    }
    void Clear() {
        rows = 0;
        qwords = 0;
        data.clear();
    }
    uint64_t* Lane(std::size_t i, unsigned l) {
        return data.data() + (i * 4 + l) * qwords;
    }
    const uint64_t* Lane(std::size_t i, unsigned l) const {
        return data.data() + (i * 4 + l) * qwords;
    }
    void Add(std::size_t i, uint32_t q, unsigned lanes) {
        const uint32_t w = q >> 6;
        const uint64_t b = 1ull << (q & 63u);
        uint64_t* base = data.data() + i * 4 * qwords + w;
        for (unsigned l = 0; l < 4; l++) {
            if ((lanes >> l) & 1u) {
                base[l * qwords] |= b;
            }
        }
    }
    uint8_t Of(std::size_t i, uint32_t q) const {
        const uint32_t w = q >> 6;
        const uint32_t b = q & 63u;
        const uint64_t* base = data.data() + i * 4 * qwords + w;
        return static_cast<uint8_t>(((base[0 * qwords] >> b) & 1u) |
                                    (((base[1 * qwords] >> b) & 1u) << 1) |
                                    (((base[2 * qwords] >> b) & 1u) << 2) |
                                    (((base[3 * qwords] >> b) & 1u) << 3));
    }
    bool HasLane(std::size_t i, uint32_t q, unsigned l) const {
        return ((Lane(i, l)[q >> 6] >> (q & 63u)) & 1u) != 0;
    }
};

struct Interval {
    std::size_t start = SIZE_MAX;
    std::size_t end = 0;
    bool used = false;
    bool temp_or_pa = false; ///< a load, sample or integer op names it: not an output register
    bool temp_only = false;  ///< depthf or a sample's level reads it: a temporary
    std::optional<Reg> home;
    /// Bit i set when the quad is live at instruction i (defined, used, or carried
    /// across): the allocator fits quads into the holes, not the hull.
    std::vector<uint64_t> active;

    void Reset(std::size_t words) {
        start = SIZE_MAX;
        end = 0;
        used = temp_or_pa = temp_only = false;
        home.reset();
        active.resize(words);
        if (words != 0) {
            std::memset(active.data(), 0, words * sizeof(uint64_t));
        }
    }
};

struct LoweringScratch {
    QuadLanesTable live, uses, defs, live_in, writes, reached_in, reached_out;
    std::vector<Interval> intervals;
    std::vector<bool> split;
    std::vector<std::array<Interval, 2>> halves;
};

class Lowering {
public:
    Lowering(std::vector<Inst>& insts_, std::vector<std::vector<CopyEntry>>& par_copies_,
             const std::vector<RegClass>& classes_, LoweringScratch& s)
        : insts{insts_}, par_copies{par_copies_}, classes{classes_}, live{s.live}, uses{s.uses},
          defs{s.defs}, live_in{s.live_in}, writes{s.writes}, reached_in{s.reached_in},
          reached_out{s.reached_out}, intervals{s.intervals}, split{s.split}, halves{s.halves} {}

    LowerResult Run(Encoder& e, int level);
    bool skip_auto = false;
    bool split_pairs = false;                              ///< Builder::split_pairs
    bool dual_issue = false;                               ///< Builder::dual_issue
    bool last_phase_alone = false;                         ///< Builder::last_phase_alone
    std::array<int, 6> scratch_sa{-1, -1, -1, -1, -1, -1}; ///< Builder::scratch_sa
    bool scratch_vertex = false;                           ///< Builder::scratch_vertex
    bool is_fragment = false;                              ///< Builder::is_fragment
    std::vector<uint32_t> temp_only_quads;                 ///< Builder::temp_only_quads
    uint32_t peak_live = 0;                                ///< LowerResult::peak_live
    uint32_t peak_at = 0;                                  ///< LowerResult::peak_at
    std::vector<uint16_t> peak_regs;                       ///< LowerResult::peak_regs
    std::function<uint32_t(uint32_t, uint32_t)> occupancy; ///< Builder::occupancy

private:
    std::vector<bool> SkipInvalid() const;
    /// `precise`: a read covers the lanes its operand reads (PreciseReads), not every lane
    /// from the register named; with split_pairs, `split` and `halves` too. Only for the
    /// allocation: the passes keep the coarser reads they were written against.
    void Liveness(bool precise = false);
    /// The first tier's `intervals` without Liveness: each quad's hull (whole quads, with
    /// split_pairs too).
    void Hulls();
    void MarkBanks();
    bool DeadStores();
    void Reloads();
    bool HoistLoads(int max_group, bool* reverted = nullptr);
    bool HoistLoadsGlobal();
    void CoalesceOutputs();
    void CoalesceVirtualMoves(bool liveness_valid = false);
    void FoldOutputCopy();
    void ColorDualDrc();
    void HoistSample2D();
    void SinkSampleWaits();
    bool ResultsIntoInternal();
    void TwoWideChains();
    std::optional<Src> LoadedSourceOf(std::size_t at, const Src& src) const;
    std::optional<Src> CopiedSourceOf(std::size_t at, const Src& half) const;
    /// Where the instructions write, for the two-wide passes' looks back (LoadedSourceOf,
    /// CopiedSourceOf): each list ascending, so the nearest earlier write is a search, not a
    /// walk back over the program (quadratic over a long one).
    struct WriteIndex {
        std::vector<std::size_t> barriers;
        std::array<std::vector<std::size_t>, 3> internal, internal_loads;
        std::vector<std::vector<std::size_t>> pairs;      ///< virtual pair (n >> 1) writes
        std::vector<std::vector<std::size_t>> virt_quads; ///< virtual quad (n >> 2) writes
        std::array<std::array<std::vector<std::size_t>, 32>, 6> phys_quads; ///< non-virtual (bank, quad)
    };
    std::optional<WriteIndex> writes_at;
    void IndexWrites();
    /// The last entry of `v` before `at`, or SIZE_MAX
    static std::size_t LastBefore(const std::vector<std::size_t>& v, std::size_t at);
    std::size_t LastBarrierBefore(std::size_t at) const;
    void DirectTwoWide();
    void LoadSources();
    bool InternalRegisters();
    bool InternalDeadWrites();
    /// Whether internal register `reg`'s lanes `lanes` are read before being fully
    /// rewritten, from instruction `from` on (a label or branch ends the search: the
    /// internal registers never hold a value across one).
    bool InternalRead(std::size_t from, uint8_t reg, uint8_t lanes);
    void Allocate();
    /// Allocate in register pairs (split_pairs): linear scan (Level 1 fast path).
    void AllocatePairs();
    /// Generalized Iterated Register Coalescing over 1/2/4-wide units with precolored
    /// PrimAttr/Output coalescing (Level >= 2).
    void AllocateGraph();
    /// Sequentialize Op::ParallelCopy instructions into concrete physical MoveInternals
    /// (breaking cycles with i0), then clean up branches whose arms became empty.
    void LowerParallelCopies();
    void CleanupEmptyBranches();
    void Refs(Inst& i, RefList& out) const {
        ::Usse::Ir::Refs(i, out, const_cast<std::vector<std::vector<CopyEntry>>*>(&par_copies));
    }
    /// USSE_IR_DUMP=1 in the environment prints the instruction list after each pass
    /// (host tests).
    void Dump(const char* stage) const;
    /// Refuses the program when an internal register is live across a barrier: the
    /// hardware would read stale lanes there.
    void CheckInternals() const;
    void CheckTemps() const;
    void Encode(Encoder& e, LowerResult& result);
    Reg Map(Reg r) const;
    uint32_t PhaseTemps() const;

    std::vector<Inst>& insts;
    std::vector<std::vector<CopyEntry>>& par_copies;
    const std::vector<RegClass>& classes;
    uint32_t quad_count = 0;
    /// live.Of(i, q): the lanes of virtual quad q live after instruction i has executed.
    QuadLanesTable& live;
    QuadLanesTable& uses;
    QuadLanesTable& defs;
    QuadLanesTable& live_in;
    QuadLanesTable& writes;
    QuadLanesTable& reached_in;
    QuadLanesTable& reached_out;
    std::vector<Interval>& intervals;
    /// split_pairs: whether a quad's two pairs live apart (no operand reaches across its
    /// middle), and each pair's interval (lanes 0-1, 2-3).
    std::vector<bool>& split;
    std::vector<std::array<Interval, 2>>& halves;
    std::set<uint32_t> coalesced_outputs; ///< output quads written in place: no spills there
    uint32_t spilled = 0;
    /// Spilling to scratch: the slots taken, the pair {base - 4, 4} each access adds to, and
    /// the quads a spill made (reloads, addresses, that pair), which never spill.
    uint32_t spill_slots = 0;
    int scratch_quad = -1;
    int scratch_addr = -1; ///< the quad whose first register each access computes its address in
    std::vector<bool> no_spill;
    /// the quads to spill, by their numbers in the input (they are spilled before the passes,
    /// which then keep internal registers out of the loads), and how many quads it has
    std::vector<uint32_t> spill_set;
    uint32_t spill_limit = UINT32_MAX;
    /// the quads an operand reaches into from the quad before, or out of into the next, on
    /// the program the spills are applied to: they stay (a spilled quad is renamed alone)
    std::vector<bool> reach;
    void MarkReach();
    struct SpillRequest {
        std::vector<uint32_t> quads;
    };
    [[noreturn]] void SpillOrFail(const Interval& failing, const std::string& why);
    void SpillQuad(uint32_t q);
    uint32_t temp_count = 0;
    uint32_t pa_count = 0;
    std::vector<std::array<bool, 2>> scalar_half;
};

/// The lanes of a virtual quad an operand touches: a write covers its mask from the
/// register named (a pair's two lanes, a load's count); a read is taken to cover every
/// lane from the register named upward, since a four-wide source spans the quad.
uint8_t WriteLanes(const Inst& inst, const Reg& r) {
    const unsigned at = r.n & 3;
    unsigned mask = 0xf;
    switch (inst.op) {
    case Op::Lda32:
        mask = (1u << std::min<unsigned>(inst.u[1], 4)) - 1;
        break;
    case Op::LoadSaIndexed:
        mask = (1u << std::min<unsigned>(inst.u[2], 4)) - 1;
        break;
    case Op::Sample2D:
        mask = inst.dst.mask; // Builder::Sample2DPoint's lanes
        break;
    case Op::Bitwise:
    case Op::MadI16:
    case Op::MadI32:
    case Op::PackS16:
    case Op::Sop2:
    case Op::Sop3:
    case Op::PackU8:
        mask = 1;
        break;
    case Op::UnpackInt:
        mask = 1;
        break;
    default:
        mask = inst.dst.mask;
        break;
    }
    return static_cast<uint8_t>((mask << at) & 0xf);
}

uint8_t ReadLanes(const Reg& r) {
    return static_cast<uint8_t>((0xf << (r.n & 3)) & 0xf);
}

/// The registers a source's channels name, from its register: channel c is register n + c in
/// the unified store (a two-wide op's pair is moved down to its lanes, HalfSource).
uint8_t SwizzleRegs(const Src& src, uint8_t mask) {
    uint8_t lanes = 0;
    for (int l = 0; l < 4; l++) {
        if ((mask >> l) & 1 && src.swz[l] <= Ch::W) {
            lanes |= static_cast<uint8_t>(1u << static_cast<int>(src.swz[l]));
        }
    }
    return lanes;
}

/// The registers an F16 source's lanes name (lanes x and y the first, z and w the second) for
/// the lanes the destination registers `regs` hold.
uint8_t SwizzleRegs16(const Src& src, uint8_t regs) {
    uint8_t out = 0;
    for (int l = 0; l < 4; l++) {
        if ((regs >> (l >> 1)) & 1 && src.swz[l] <= Ch::W) {
            out |= static_cast<uint8_t>(1u << (static_cast<int>(src.swz[l]) >> 1));
        }
    }
    return out;
}

/// f(register, registers) for each register an instruction reads: bit k of `registers` is
/// register n + k, which may reach past the register's quad. The shapes known here read
/// what their operands name (a pair, a U8 or integer word, a swizzle's channels); any other
/// is taken to read four registers from the one named.
template <typename F>
void PreciseReads(Inst& inst, RefList& refs, F&& f) {
    switch (inst.op) {
    case Op::Vec:
        f(inst.src[0].reg, SwizzleRegs(inst.src[0], inst.dst.mask));
        f(inst.src[1].reg, SwizzleRegs(inst.src[1], inst.dst.mask));
        return;
    case Op::Vec16: {
        // A DP reads all four lanes whatever it writes.
        const uint8_t lanes =
            static_cast<VecOp>(inst.u[0]) == VecOp::Dp ? uint8_t{0x3} : inst.dst.mask;
        f(inst.src[0].reg, SwizzleRegs16(inst.src[0], lanes));
        f(inst.src[1].reg, SwizzleRegs16(inst.src[1], lanes));
        return;
    }
    case Op::Mad16:
        for (int k = 0; k < 3; k++) {
            f(inst.src[k].reg, SwizzleRegs16(inst.src[k], inst.dst.mask));
        }
        return;
    case Op::Comp16:
        f(inst.src[0].reg, static_cast<uint8_t>(
                               1u << (inst.b[0] ? (inst.u[1] & 3) >> 1 : inst.u[1] & 3)));
        return;
    case Op::Mad:
        for (int k = 0; k < 3; k++) {
            f(inst.src[k].reg, SwizzleRegs(inst.src[k], inst.dst.mask & (inst.b[0] ? 0xf : 0x7)));
        }
        return;
    case Op::Dot:
        f(inst.src[0].reg, SwizzleRegs(inst.src[0], inst.b[0] ? 0xf : 0x7));
        f(inst.src[1].reg, SwizzleRegs(inst.src[1], inst.b[0] ? 0xf : 0x7));
        return;
    case Op::Comp:
        f(inst.src[0].reg, static_cast<uint8_t>(1u << (inst.u[1] & 3)));
        return;
    case Op::MoveInternal:
        f(inst.src[0].reg, SwizzleRegs(inst.src[0], inst.dst.mask));
        return;
    case Op::CondMove:
    case Op::Mad2:
        for (int k = 0; k < 3; k++) {
            f(inst.src[k].reg, SwizzleRegs(inst.src[k], inst.dst.mask));
        }
        return;
    case Op::Test:
        f(inst.src[0].reg, static_cast<uint8_t>(1u << (inst.u[2] & 3)));
        f(inst.src[1].reg, static_cast<uint8_t>(1u << (inst.b[0] ? 0 : (inst.u[2] & 3))));
        return;
    case Op::MoveF32x4:
    case Op::PackF16:
        // Pairs: (lo, hi), or the one pair of four F16 lanes; an internal source is whole.
        if (inst.op == Op::MoveF32x4 && inst.b[1] && inst.reg[0].bank != Bank::Internal) {
            f(inst.reg[0], static_cast<uint8_t>(1u << (inst.u[0] & 1u)));
            f(inst.reg[1], static_cast<uint8_t>(1u << ((inst.u[0] >> 2) & 1u)));
            return;
        }
        if (inst.op == Op::PackF16 && inst.b[1] && inst.reg[0].bank != Bank::Internal) {
            f(inst.reg[0], static_cast<uint8_t>(1u << (inst.u[0] & 1u)));
            return;
        }
        f(inst.reg[0], 0x3);
        if (inst.reg[0].bank != Bank::Internal && (inst.op == Op::PackF16 || !inst.b[0])) {
            f(inst.reg[1], 0x3);
        }
        return;
    case Op::PackU8:
        if (inst.reg[1].bank != Bank::Internal && !inst.b[1]) {
            // Two pairs of F32 lanes: the lanes the select takes (a broadcast's one).
            const uint8_t taken = PackSelLanes(static_cast<uint8_t>(inst.u[0]));
            if ((taken & 0x3) != 0) {
                f(inst.reg[1], static_cast<uint8_t>(taken & 0x3));
            }
            if ((taken & 0xc) != 0) {
                f(inst.xreg[0], static_cast<uint8_t>(taken >> 2));
            }
        } else {
            f(inst.reg[1], 0x3);
        }
        return;
    case Op::UnpackU8:
        f(inst.reg[0], 0x1);
        return;
    case Op::PackS16:
        f(inst.reg[1], static_cast<uint8_t>(1u << (inst.u[0] & 3)));
        return;
    case Op::UnpackInt: {
        const bool hi_word = (inst.u[1] == 3 || inst.u[1] == 4) && inst.u[0] >= 2;
        f(inst.reg[1], hi_word ? 0x2 : 0x1);
        return;
    }
    case Op::Bitwise:
        for (const IOp& o : inst.iop) {
            if (!o.imm) {
                f(o.reg, 0x1);
            }
        }
        return;
    case Op::Sop2:
    case Op::Sop3:
        f(inst.reg[1], 0x1);
        f(inst.xreg[0], 0x1);
        if (inst.op == Op::Sop3) {
            f(inst.xreg[1], 0x1);
        }
        return;
    case Op::MadI16:
    case Op::MadI32:
    case Op::Lda32:
    case Op::Sta32:
    case Op::LoadSaIndexed:
        // single registers: integer operands, an address, an offset, a stored word (as four,
        // a spill's store of lane 1-3 read the next quad: every spill temporary, allocated one
        // after another, stayed live from its last write to its neighbour's next store)
        Refs(inst, refs);
        for (const Ref& r : refs) {
            if (!r.def) {
                f(*r.reg, 0x1);
            }
        }
        return;
    case Op::Sample2D:
        f(inst.reg[1], inst.u[2] == 3 ? 0x7 : 0x3);
        if (inst.b[0]) {
            f(inst.src[0].reg, 0xf);
        }
        if (inst.reg_state) {
            f(inst.xreg[0], 0xf);
        }
        return;
    default:
        Refs(inst, refs);
        for (const Ref& r : refs) {
            if (!r.def) {
                f(*r.reg, 0xf);
            }
        }
        return;
    }
}

/// The lanes an instruction writes of an internal register (its number is not a lane
/// offset: i0-i2 are whole 128-bit registers).
uint8_t InternalWriteLanes(const Inst& inst) {
    switch (inst.op) {
    case Op::Vec:
    case Op::Mad:
    case Op::Mad2:
    case Op::Dot:
    case Op::Comp:
    case Op::MoveF32x4:
    case Op::PackF16:
    case Op::MoveInternal:
    case Op::CondMove:
    case Op::UnpackU8:
        return inst.dst.mask;
    case Op::Vec16:
        return inst.u[1] != 0
                   ? 0
                   : static_cast<uint8_t>(((inst.dst.mask & 1) ? 0x3u : 0u) |
                                          ((inst.dst.mask & 2) ? 0xcu : 0u));
    case Op::Mad16:
        return static_cast<uint8_t>(((inst.dst.mask & 1) ? 0x3u : 0u) |
                                    ((inst.dst.mask & 2) ? 0xcu : 0u));
    default:
        return 0xf;
    }
}

void Lowering::Liveness(bool precise) {
    const std::size_t n = insts.size();
    if (quad_count > MaxVirtualQuads) {
        Fail("more than " + std::to_string(MaxVirtualQuads) + " virtual quads");
    }
    RefList refs;
    std::vector<std::size_t> label_at;
    bool has_branch = false;
    for (std::size_t i = 0; i < n; i++) {
        if (insts[i].op == Op::Label) {
            const auto label = static_cast<std::size_t>(insts[i].label);
            if (label >= label_at.size()) {
                label_at.resize(label + 1, SIZE_MAX);
            }
            label_at[label] = i;
        } else if (insts[i].op == Op::Br) {
            has_branch = true;
        }
    }
    const auto successors = [&](std::size_t i, std::size_t out[2]) -> int {
        int count = 0;
        const Inst& inst = insts[i];
        if (inst.op == Op::Br) {
            const auto label = static_cast<std::size_t>(inst.label);
            if (label >= label_at.size() || label_at[label] == SIZE_MAX) {
                Fail("branch to an unbound label");
            }
            out[count++] = label_at[label];
            if (inst.pred == Pred::None) {
                return count;
            }
        }
        if (i + 1 < n) {
            out[count++] = i + 1;
        }
        return count;
    };

    const uint32_t qwords = std::max<uint32_t>(1u, (quad_count + 63u) / 64u);
    // Per instruction and quad: the lanes read and the lanes written outright. A
    // predicated write keeps the old lanes alive, so it reads them and defines nothing.
    uses.Reset(n, qwords);
    defs.Reset(n, qwords);
    // the lanes each instruction writes, predicated or not (reached, below)
    writes.Reset(n, qwords);
    // split_pairs: a quad stays whole when an operand reaches across its middle or past it.
    const bool pairs = precise && split_pairs;
    split.assign(pairs ? quad_count : 0, true);
    const auto touch = [&](const Reg& r, unsigned regs) {
        const uint32_t q = QuadOf(r);
        const unsigned lanes = regs << (r.n & 3);
        if (lanes == 0) {
            return;
        }
        if ((lanes & ~0xfu) != 0) {
            split[q] = false;
            if (q + 1 < quad_count) {
                split[q + 1] = false;
            }
        }
        // An operand counts its lanes from the register it names, at that half's home: one naming
        // the first half and reaching the second (a write of z and w through the quad's first
        // register) needs the halves side by side.
        if ((r.n & 2) == 0 && (lanes & 0xc) != 0) {
            split[q] = false;
        }
    };
    for (std::size_t i = 0; i < n; i++) {
        Inst& inst = insts[i];
        if (inst.op == Op::ParallelCopy) {
            for (const CopyEntry& ce : par_copies[inst.ctl]) {
                if (IsVirtual(ce.dst)) {
                    const uint32_t q = QuadOf(ce.dst);
                    const uint8_t lanes = static_cast<uint8_t>((ce.mask << (ce.dst.n & 3)) & 0xf);
                    writes.Add(i, q, lanes);
                    defs.Add(i, q, lanes);
                    if (pairs) {
                        touch(ce.dst, ce.mask);
                    }
                }
                if (IsVirtual(ce.src.reg)) {
                    const uint8_t regs =
                        precise ? SwizzleRegs(ce.src, ce.mask) : ReadLanes(ce.src.reg);
                    if (regs != 0) {
                        const unsigned lanes = static_cast<unsigned>(regs) << (ce.src.reg.n & 3);
                        uses.Add(i, QuadOf(ce.src.reg), lanes & 0xf);
                        if ((lanes >> 4) != 0 && QuadOf(ce.src.reg) + 1 < quad_count) {
                            uses.Add(i, QuadOf(ce.src.reg) + 1, lanes >> 4);
                        }
                        if (pairs) {
                            touch(ce.src.reg, regs);
                        }
                    }
                }
            }
            continue;
        }
        Refs(inst, refs);
        for (const Ref& r : refs) {
            if (!IsVirtual(*r.reg) || !r.def) {
                continue;
            }
            const uint32_t q = QuadOf(*r.reg);
            const uint8_t lanes = WriteLanes(inst, *r.reg);
            const bool partial_vec16 =
                inst.op == Op::Vec16 && inst.u[1] != 0 &&
                (((inst.u[1] & 0x3u) != 0 && (inst.u[1] & 0x3u) != 0x3u) ||
                 ((inst.u[1] & 0xcu) != 0 && (inst.u[1] & 0xcu) != 0xcu));
            writes.Add(i, q, lanes);
            if (inst.pred == Pred::None && !partial_vec16) {
                defs.Add(i, q, lanes);
            } else {
                uses.Add(i, q, lanes);
            }
            if (pairs) {
                // WriteLanes' mask before it is cut to the quad: a four-lane load or read
                // into a pair's second register reaches the next quad.
                touch(*r.reg, inst.op == Op::Lda32 ? (1u << std::min<unsigned>(inst.u[1], 4)) - 1
                              : (inst.op == Op::Sample2D) ? inst.dst.mask
                                                          : WriteLanes(inst, Reg{r.reg->bank, 0}));
            }
        }
        if (precise) {
            PreciseReads(inst, refs, [&](const Reg& r, uint8_t regs) {
                if (!IsVirtual(r)) {
                    return;
                }
                const unsigned lanes = static_cast<unsigned>(regs) << (r.n & 3);
                uses.Add(i, QuadOf(r), lanes & 0xf);
                if ((lanes >> 4) != 0 && QuadOf(r) + 1 < quad_count) {
                    uses.Add(i, QuadOf(r) + 1, lanes >> 4);
                }
                if (pairs) {
                    touch(r, regs);
                }
            });
        } else {
            for (const Ref& r : refs) {
                if (IsVirtual(*r.reg) && !r.def) {
                    uses.Add(i, QuadOf(*r.reg), ReadLanes(*r.reg));
                }
            }
        }
    }

    const uint32_t row_words = 4 * qwords;
    if (!has_branch) {
        live.ResizeUninit(n, qwords);
        live_in.ResizeUninit(n, qwords);
        if (n > 0) {
            std::memset(live.Lane(n - 1, 0), 0, row_words * sizeof(uint64_t));
        }
        for (std::size_t i = n; i-- > 0;) {
            uint64_t* li_out = live.Lane(i, 0);
            uint64_t* li_in = live_in.Lane(i, 0);
            const uint64_t* ui = uses.Lane(i, 0);
            const uint64_t* di = defs.Lane(i, 0);
            if (i + 1 < n) {
                const uint64_t* si = live_in.Lane(i + 1, 0);
                for (uint32_t idx = 0; idx < row_words; idx++) {
                    const uint64_t o = si[idx];
                    li_out[idx] = o;
                    li_in[idx] = ui[idx] | (o & ~di[idx]);
                }
            } else {
                for (uint32_t idx = 0; idx < row_words; idx++) {
                    li_in[idx] = ui[idx];
                }
            }
        }
    } else {
        live.Reset(n, qwords);
        live_in.Reset(n, qwords);
        std::vector<std::size_t> pred_off(n + 1, 0);
        for (std::size_t i = 0; i < n; i++) {
            std::size_t succ[2];
            const int count = successors(i, succ);
            for (int s = 0; s < count; s++) {
                pred_off[succ[s] + 1]++;
            }
        }
        for (std::size_t i = 0; i < n; i++) {
            pred_off[i + 1] += pred_off[i];
        }
        std::vector<std::size_t> pred_data(pred_off[n]);
        std::vector<std::size_t> pred_cur = pred_off;
        for (std::size_t i = 0; i < n; i++) {
            std::size_t succ[2];
            const int count = successors(i, succ);
            for (int s = 0; s < count; s++) {
                pred_data[pred_cur[succ[s]]++] = i;
            }
        }
        std::vector<uint64_t> out_buf(row_words, 0);
        std::vector<std::size_t> wl;
        wl.reserve(n);
        std::vector<uint8_t> in_wl(n, 1);
        for (std::size_t i = n; i-- > 0;) {
            wl.push_back(i);
        }
        for (std::size_t head = 0; head < wl.size(); head++) {
            const std::size_t i = wl[head];
            in_wl[i] = 0;
            std::size_t succ[2];
            const int count = successors(i, succ);
            std::fill(out_buf.begin(), out_buf.end(), 0);
            for (int s = 0; s < count; s++) {
                const uint64_t* si = live_in.Lane(succ[s], 0);
                for (uint32_t idx = 0; idx < row_words; idx++) {
                    out_buf[idx] |= si[idx];
                }
            }
            uint64_t* li_out = live.Lane(i, 0);
            uint64_t* li_in = live_in.Lane(i, 0);
            const uint64_t* ui = uses.Lane(i, 0);
            const uint64_t* di = defs.Lane(i, 0);
            bool in_changed = false;
            for (uint32_t idx = 0; idx < row_words; idx++) {
                const uint64_t o = out_buf[idx];
                li_out[idx] = o;
                const uint64_t val = ui[idx] | (o & ~di[idx]);
                if (val != li_in[idx]) {
                    li_in[idx] = val;
                    in_changed = true;
                }
            }
            if (in_changed) {
                for (std::size_t p = pred_off[i]; p < pred_off[i + 1]; p++) {
                    const std::size_t pr = pred_data[p];
                    if (!in_wl[pr]) {
                        in_wl[pr] = 1;
                        wl.push_back(pr);
                    }
                }
            }
        }
    }

    // Lanes no write reaches hold nothing: an operand reading a whole pair or quad of which
    // only part was written keeps the rest live from the program's start otherwise (the
    // evaluation draw's variants: every quad live at once). Forward: the lanes some write
    // reaches before (reached_in) and after (reached_out) each instruction.
    if (!has_branch) {
        reached_in.ResizeUninit(n, qwords);
        reached_out.ResizeUninit(n, qwords);
        if (n > 0) {
            std::memset(reached_in.Lane(0, 0), 0, row_words * sizeof(uint64_t));
        }
        for (std::size_t i = 0; i < n; i++) {
            const uint64_t* ri = reached_in.Lane(i, 0);
            const uint64_t* wi = writes.Lane(i, 0);
            uint64_t* ro = reached_out.Lane(i, 0);
            if (i + 1 < n) {
                uint64_t* sri = reached_in.Lane(i + 1, 0);
                for (uint32_t idx = 0; idx < row_words; idx++) {
                    const uint64_t val = ri[idx] | wi[idx];
                    ro[idx] = val;
                    sri[idx] = val;
                }
            } else {
                for (uint32_t idx = 0; idx < row_words; idx++) {
                    ro[idx] = ri[idx] | wi[idx];
                }
            }
        }
    } else {
        reached_in.Reset(n, qwords);
        reached_out.Reset(n, qwords);
        std::vector<std::size_t> fwl;
        fwl.reserve(n);
        std::vector<uint8_t> in_fwl(n, 1);
        for (std::size_t i = 0; i < n; i++) {
            fwl.push_back(i);
        }
        for (std::size_t head = 0; head < fwl.size(); head++) {
            const std::size_t i = fwl[head];
            in_fwl[i] = 0;
            const uint64_t* ri = reached_in.Lane(i, 0);
            const uint64_t* wi = writes.Lane(i, 0);
            uint64_t* ro = reached_out.Lane(i, 0);
            for (uint32_t idx = 0; idx < row_words; idx++) {
                ro[idx] = ri[idx] | wi[idx];
            }
            std::size_t succ[2];
            const int count = successors(i, succ);
            for (int k = 0; k < count; k++) {
                const std::size_t sc = succ[k];
                uint64_t* sri = reached_in.Lane(sc, 0);
                bool grew = false;
                for (uint32_t idx = 0; idx < row_words; idx++) {
                    const uint64_t more = ro[idx] & ~sri[idx];
                    if (more != 0) {
                        sri[idx] |= more;
                        grew = true;
                    }
                }
                if (grew && !in_fwl[sc]) {
                    in_fwl[sc] = 1;
                    fwl.push_back(sc);
                }
            }
        }
    }

    intervals.resize(quad_count);
    halves.resize(pairs ? quad_count : 0);
    std::vector<uint64_t> split_quads(qwords, 0);
    for (uint32_t q = 0; q < quad_count; q++) {
        intervals[q].Reset((n + 63) / 64);
        if (pairs) {
            halves[q][0].Reset((n + 63) / 64);
            halves[q][1].Reset((n + 63) / 64);
            split_quads[q >> 6] |= static_cast<uint64_t>(split[q]) << (q & 63u);
        }
    }
    const auto mark = [](Interval& iv, std::size_t i, bool used) {
        iv.start = std::min(iv.start, i);
        iv.end = std::max(iv.end, i);
        iv.used = iv.used || used;
        iv.active[i / 64] |= 1ull << (i % 64);
    };
    for (std::size_t i = 0; i < n; i++) {
        for (uint32_t w = 0; w < qwords; w++) {
            std::array<uint64_t, 4> lanes;
            std::array<uint64_t, 4> used;
            for (unsigned l = 0; l < 4; l++) {
                const uint64_t u = uses.Lane(i, l)[w];
                const uint64_t d = defs.Lane(i, l)[w];
                used[l] = u;
                lanes[l] = u | d |
                           (live_in.Lane(i, l)[w] & reached_in.Lane(i, l)[w]) |
                           (live.Lane(i, l)[w] & reached_out.Lane(i, l)[w]);
            }
            const uint64_t any = lanes[0] | lanes[1] | lanes[2] | lanes[3];
            const uint64_t any_used = used[0] | used[1] | used[2] | used[3];
            for (uint64_t bits = any; bits != 0; bits &= bits - 1) {
                const auto b = static_cast<uint32_t>(usse_ctz(bits));
                mark(intervals[w * 64 + b], i, (any_used >> b & 1) != 0);
            }
            for (int h = 0; h < 2; h++) {
                const uint64_t half = (lanes[2 * h] | lanes[2 * h + 1]) & split_quads[w];
                const uint64_t half_used = used[2 * h] | used[2 * h + 1];
                for (uint64_t bits = half; bits != 0; bits &= bits - 1) {
                    const auto b = static_cast<uint32_t>(usse_ctz(bits));
                    mark(halves[w * 64 + b][h], i, (half_used >> b & 1) != 0);
                }
            }
        }
    }
    MarkBanks();
}

void Lowering::MarkBanks() {
    for (const Inst& inst : insts) {
        if (inst.op == Op::Lda32 || inst.op == Op::Sample2D || inst.op == Op::DepthF ||
            inst.op == Op::Sta32) {
            for (const Reg r : {inst.reg[0], inst.reg[1]}) {
                if (IsVirtual(r)) {
                    intervals[QuadOf(r)].temp_or_pa = true;
                }
            }
            if ((inst.op == Op::Lda32 || inst.op == Op::Sta32) && inst.b[0] &&
                IsVirtual(inst.src[0].reg)) {
                intervals[QuadOf(inst.src[0].reg)].temp_or_pa = true;
            }
        }
        if ((inst.op == Op::MadI16 || inst.op == Op::MadI32 || inst.op == Op::LoadSaIndexed) &&
            IsVirtual(inst.reg[1])) {
            intervals[QuadOf(inst.reg[1])].temp_or_pa = true;
        }
        if (inst.op == Op::DepthF && IsVirtual(inst.reg[0])) {
            intervals[QuadOf(inst.reg[0])].temp_only = true;
        }
        // a replaced level: source 2 in the temporaries (Encoder::Sample)
        if (inst.op == Op::Sample2D && inst.b[0] && !inst.grad && IsVirtual(inst.src[0].reg)) {
            intervals[QuadOf(inst.src[0].reg)].temp_only = true;
        }
        if ((inst.op == Op::Mad2 || inst.op == Op::Mad16) && IsVirtual(inst.src[0].reg)) {
            intervals[QuadOf(inst.src[0].reg)].temp_or_pa = true;
        }
        if (inst.op == Op::Sop3 && IsVirtual(inst.xreg[1])) {
            intervals[QuadOf(inst.xreg[1])].temp_or_pa = true;
        }
        if (inst.op == Op::Sample2D && inst.reg_state && IsVirtual(inst.xreg[0])) {
            intervals[QuadOf(inst.xreg[0])].temp_or_pa = true;
        }
    }
    for (uint32_t q : temp_only_quads) {
        if (q < intervals.size()) {
            intervals[q].temp_only = true;
        }
    }
    for (uint32_t q = 0; q < halves.size(); q++) {
        halves[q][0].temp_or_pa = halves[q][1].temp_or_pa = intervals[q].temp_or_pa;
        halves[q][0].temp_only = halves[q][1].temp_only = intervals[q].temp_only;
    }
}

void Lowering::Hulls() {
    // A quad from its first reference to its last, and over every loop its range meets: a loop
    // may carry its value round, and Liveness's dataflow costs the first tier half its time.
    const std::size_t n = insts.size();
    if (quad_count > MaxVirtualQuads) {
        Fail("more than " + std::to_string(MaxVirtualQuads) + " virtual quads");
    }
    const std::size_t words = (n + 63) / 64;
    intervals.resize(quad_count);
    for (Interval& iv : intervals) {
        iv.Reset(words);
    }
    // No quad split: AllocatePairs takes whole quads, and reads no half.
    split.assign(split_pairs ? quad_count : 0, false);
    halves.clear();
    std::vector<std::size_t> label_at;
    RefList refs;
    for (std::size_t i = 0; i < n; i++) {
        Inst& inst = insts[i];
        if (inst.op == Op::Label) {
            const auto label = static_cast<std::size_t>(inst.label);
            if (label >= label_at.size()) {
                label_at.resize(label + 1, SIZE_MAX);
            }
            label_at[label] = i;
        }
        Refs(inst, refs);
        for (const Ref& r : refs) {
            if (IsVirtual(*r.reg)) {
                Interval& iv = intervals[QuadOf(*r.reg)];
                iv.start = std::min(iv.start, i);
                iv.end = std::max(iv.end, i);
                iv.used = iv.used || !r.def;
            }
        }
    }
    std::vector<std::pair<std::size_t, std::size_t>> loops;
    for (std::size_t i = 0; i < n; i++) {
        if (insts[i].op != Op::Br) {
            continue;
        }
        const auto label = static_cast<std::size_t>(insts[i].label);
        if (label >= label_at.size() || label_at[label] == SIZE_MAX) {
            Fail("branch to an unbound label");
        }
        if (label_at[label] <= i) {
            loops.emplace_back(label_at[label], i);
        }
    }
    // A range a loop widened can meet a loop it did not: again until none grows.
    for (bool grew = !loops.empty(); grew;) {
        grew = false;
        for (const auto& [head, tail] : loops) {
            for (Interval& iv : intervals) {
                if (iv.start <= tail && iv.end >= head && (iv.start > head || iv.end < tail)) {
                    iv.start = std::min(iv.start, head);
                    iv.end = std::max(iv.end, tail);
                    grew = true;
                }
            }
        }
    }
    for (Interval& iv : intervals) {
        if (iv.start == SIZE_MAX) {
            continue;
        }
        for (std::size_t w = iv.start / 64; w <= iv.end / 64; w++) {
            const std::size_t lo = std::max(iv.start, w * 64) - w * 64;
            const std::size_t hi = std::min(iv.end, w * 64 + 63) - w * 64;
            iv.active[w] = (hi == 63 ? ~0ull : (1ull << (hi + 1)) - 1) & ~((1ull << lo) - 1);
        }
    }
    MarkBanks();
}

bool Lowering::DeadStores() {
    RefList refs;
    std::vector<Inst> kept;
    kept.reserve(insts.size());
    bool changed = false;
    for (std::size_t i = 0; i < insts.size(); i++) {
        Inst& inst = insts[i];
        if (inst.op == Op::ParallelCopy) {
            std::vector<CopyEntry>& entries = par_copies[inst.ctl];
            std::vector<CopyEntry> live_entries;
            live_entries.reserve(entries.size());
            for (CopyEntry ce : entries) {
                if (!IsVirtual(ce.dst)) {
                    live_entries.push_back(ce);
                    continue;
                }
                const uint8_t live_q = live.Of(i, QuadOf(ce.dst));
                const uint8_t live_pair = static_cast<uint8_t>((live_q >> (ce.dst.n & 3)) & 0x3);
                const uint8_t new_mask = static_cast<uint8_t>(ce.mask & live_pair);
                if (new_mask != ce.mask) {
                    changed = true;
                }
                if (new_mask != 0) {
                    ce.mask = new_mask;
                    live_entries.push_back(ce);
                }
            }
            entries.swap(live_entries);
            if (!entries.empty()) {
                kept.push_back(inst);
            } else {
                changed = true;
            }
            continue;
        }
        bool dead = false;
        if (PureWrite(inst)) {
            Refs(inst, refs);
            for (const Ref& r : refs) {
                if (r.def) {
                    dead = IsVirtual(*r.reg) &&
                           (live.Of(i, QuadOf(*r.reg)) & WriteLanes(inst, *r.reg)) == 0;
                }
            }
        }
        if (!dead) {
            kept.push_back(inst);
        } else {
            changed = true;
        }
    }
    insts.swap(kept);
    return changed;
}

void Lowering::Reloads() {
    std::optional<Inst> held[3];
    RefList refs;
    std::vector<Inst> kept;
    kept.reserve(insts.size());
    for (Inst& inst : insts) {
        if (IsBarrier(inst)) {
            for (auto& h : held) {
                h.reset();
            }
            kept.push_back(inst);
            continue;
        }
        if (IsInternalLoad(inst)) {
            const auto& h = held[inst.dst.reg.n];
            if (h && SameReg(h->src[0].reg, inst.src[0].reg) && h->src[0].swz == inst.src[0].swz &&
                h->src[0].mod == inst.src[0].mod) {
                continue; // the register already holds it
            }
        }
        // Anything written invalidates: the internal register itself, or the source of a
        // load an internal register holds.
        Refs(inst, refs);
        for (const Ref& r : refs) {
            if (!r.def) {
                continue;
            }
            for (auto& h : held) {
                if (h && (SameReg(*r.reg, h->dst.reg) ||
                          (QuadOf(*r.reg) == QuadOf(h->src[0].reg) && r.reg->bank == h->src[0].reg.bank))) {
                    h.reset();
                }
            }
        }
        if (IsInternalLoad(inst)) {
            held[inst.dst.reg.n] = inst;
        }
        kept.push_back(inst);
    }
    insts.swap(kept);
}

bool Lowering::InternalRead(std::size_t from, uint8_t reg, uint8_t lanes) {
    RefList refs;
    for (std::size_t i = from; i < insts.size() && lanes != 0; i++) {
        Inst& inst = insts[i];
        if (IsBarrier(inst)) {
            return false;
        }
        Refs(inst, refs);
        for (const Ref& r : refs) {
            if (r.reg->bank != Bank::Internal || r.reg->n != reg) {
                continue;
            }
            if (!r.def) {
                return true; // conservatively any read
            }
        }
        // Writes after the reads: an unpredicated write clears what it covers.
        if (inst.pred == Pred::None) {
            for (const Ref& r : refs) {
                if (r.def && r.reg->bank == Bank::Internal && r.reg->n == reg) {
                    lanes &= static_cast<uint8_t>(~InternalWriteLanes(inst));
                }
            }
        }
    }
    return false;
}

bool Lowering::InternalDeadWrites() {
    RefList refs;
    std::vector<Inst> kept;
    kept.reserve(insts.size());
    for (std::size_t i = 0; i < insts.size(); i++) {
        Inst& inst = insts[i];
        bool dead = false;
        if (PureWrite(inst)) {
            Refs(inst, refs);
            for (const Ref& r : refs) {
                if (r.def && r.reg->bank == Bank::Internal) {
                    dead = !InternalRead(i + 1, r.reg->n, InternalWriteLanes(inst));
                }
            }
        }
        if (!dead) {
            kept.push_back(inst);
        }
    }
    const bool changed = kept.size() != insts.size();
    insts.swap(kept);
    return changed;
}

namespace {

/// The two-wide ops that split one four-wide op into its destination's pairs (two, or more where
/// a half is moved out to several places), put in an order where none reads a pair an earlier
/// one wrote (in place: `add r0, r0.zwxy, r1`, whose first half writes the r0.xy its second
/// reads). The given order when it is one. False when no order is.
bool OrderPairWrites(std::vector<Inst>& ops, int sources) {
    const auto clobbers = [sources](const Inst& first, const Inst& later) {
        for (int n = 0; n < sources; n++) {
            const Reg r = later.src[n].reg;
            if (r.bank == first.dst.reg.bank && r.bank != Bank::Internal &&
                r.bank != Bank::Const && r.n < first.dst.reg.n + 2 && first.dst.reg.n < r.n + 2) {
                return true;
            }
        }
        return false;
    };
    std::vector<std::size_t> order(ops.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    do {
        bool fine = true;
        for (std::size_t a = 0; a < order.size() && fine; a++) {
            for (std::size_t b = a + 1; b < order.size() && fine; b++) {
                fine = !clobbers(ops[order[a]], ops[order[b]]);
            }
        }
        if (fine) {
            std::vector<Inst> sorted;
            sorted.reserve(ops.size());
            for (const std::size_t k : order) {
                sorted.push_back(ops[k]);
            }
            ops.swap(sorted);
            return true;
        }
    } while (std::next_permutation(order.begin(), order.end()));
    return false;
}

/// The lanes (2h, 2h + 1) of a four-wide source as a two-wide source: the pair holding
/// them (both channels in one pair, or constants) with the channels moved down, or an
/// internal register with the lanes picked. `second` is the op's second source, which
/// only has the standard swizzle table and no negation.
std::optional<Src> HalfSource(const Src& src, int h, bool second, uint8_t mask = 0x3) {
    Ch c0 = src.swz[2 * h];
    Ch c1 = src.swz[2 * h + 1];
    if (mask == 0x1) {
        c1 = c0;
    } else if (mask == 0x2) {
        c0 = c1;
    }
    if (src.reg.bank == Bank::Internal) {
        if (second) {
            Swizzle s;
            if (src.mod == Mod::Neg || src.mod == Mod::NegAbs || !StdSwizzleForPair(c0, c1, s)) {
                return std::nullopt;
            }
            return Src{src.reg, s, src.mod};
        }
        return Src{src.reg, {c0, c1, c0, c1}, src.mod};
    }
    if (src.reg.bank == Bank::Const) {
        // Constants are read as (entry n, entry n + 1) pairs; XXXX/YYYY broadcasts survive
        // any half unchanged, the (0, 1) pair only as lanes x, y.
        if (c0 == c1 && c0 <= Ch::W) {
            return src;
        }
        if (c0 == Ch::X && c1 == Ch::Y) {
            return src;
        }
        if (!second && c0 > Ch::W && c1 > Ch::W) {
            return Src{src.reg, {c0, c1, c0, c1}, src.mod};
        }
        return std::nullopt;
    }
    const bool k0 = c0 <= Ch::W, k1 = c1 <= Ch::W;
    int pair = -1;
    if (k0) {
        pair = static_cast<int>(c0) / 2;
    }
    if (k1) {
        const int p1 = static_cast<int>(c1) / 2;
        if (pair >= 0 && p1 != pair) {
            return std::nullopt;
        }
        pair = p1;
    }
    if (pair < 0) {
        return std::nullopt; // two constants: no register to read
    }
    const Ch d0 = k0 ? static_cast<Ch>(static_cast<int>(c0) & 1) : c0;
    const Ch d1 = k1 ? static_cast<Ch>(static_cast<int>(c1) & 1) : c1;
    const Reg reg{src.reg.bank, static_cast<uint16_t>(src.reg.n + pair * 2)};
    if (second) {
        Swizzle s;
        if (!k0 || !k1 || src.mod == Mod::Neg || src.mod == Mod::NegAbs ||
            !StdSwizzleForPair(d0, d1, s)) {
            return std::nullopt;
        }
        return Src{reg, s, src.mod};
    }
    return Src{reg, {d0, d1, d0, d1}, src.mod};
}

} // Anonymous namespace

namespace {

void WrittenRegs(Inst& inst, std::vector<std::pair<Bank, int>>& out) {
    out.clear();
    RefList refs;
    Refs(inst, refs);
    for (const Ref& r : refs) {
        if (!r.def) {
            continue;
        }
        const Reg& reg = *r.reg;
        int count = 1;
        uint8_t mask = 1;
        switch (inst.op) {
        case Op::Lda32:
            count = std::min<int>(inst.u[1], 4);
            mask = static_cast<uint8_t>((1u << count) - 1);
            break;
        case Op::Sample2D:
            mask = inst.dst.mask;
            break;
        case Op::Bitwise:
        case Op::MadI16:
        case Op::MadI32:
        case Op::PackS16:
        case Op::Sop2:
        case Op::Sop3:
        case Op::PackU8:
            mask = 1;
            break;
        case Op::UnpackInt:
            mask = 1;
            break;
        default:
            mask = inst.dst.mask;
            break;
        }
        for (int l = 0; l < 4; l++) {
            if (mask & (1u << l)) {
                out.emplace_back(reg.bank, reg.n + l);
            }
        }
    }
}

} // Anonymous namespace

bool Lowering::HoistLoadsGlobal() {
    // Indexed uniform reads whose address register is written only before every use
    // (the MOVA at the top of a skinning program) are read once, right after that last
    // write, and every later read of the same index is that quad: the compiler keeps
    // the bone matrix in three temporaries for the whole program.
    RefList refs;
    struct Site {
        std::size_t start, load, wait;
        Reg addr, dst, areg, ones, ptr;
        int index;
    };
    std::vector<Site> sites;
    for (std::size_t w = 4; w < insts.size(); w++) {
        if (insts[w].op != Op::WdfVertex || insts[w - 1].op != Op::Lda32) {
            continue;
        }
        const Inst& load = insts[w - 1];
        const Inst& m16 = insts[w - 4];
        const Inst& bw = insts[w - 3];
        const Inst& m32 = insts[w - 2];
        if (load.b[0] || load.reg[0].bank != Bank::Virtual || load.reg[1].bank != Bank::Virtual ||
            load.u[0] != 0) {
            continue;
        }
        const Reg addr = load.reg[1];
        if (!(m16.op == Op::MadI16 && m16.iop[0].imm && SameReg(m16.reg[0], addr) &&
              bw.op == Op::Bitwise && static_cast<BwOp>(bw.u[0]) == BwOp::And && bw.iop[0].imm &&
              bw.iop[0].value == 0x7f && !bw.iop[1].imm && SameReg(bw.iop[1].reg, addr) &&
              SameReg(bw.reg[0], addr) && m32.op == Op::MadI32 && m32.u[0] == 16 &&
              SameReg(m32.reg[1], addr) && SameReg(m32.reg[0], addr) && m16.pred == Pred::None &&
              bw.pred == Pred::None && m32.pred == Pred::None)) {
            continue;
        }
        sites.push_back({w - 4, w - 1, w, addr, load.reg[0], m16.reg[1], m16.src[0].reg,
                         m32.src[0].reg, m16.iop[0].value});
    }
    if (sites.size() < 2) {
        return false;
    }
    std::map<std::pair<Bank, int>, std::size_t> last_write;
    std::vector<std::pair<Bank, int>> written;
    for (std::size_t i = 0; i < insts.size(); i++) {
        WrittenRegs(insts[i], written);
        for (const auto& wr : written) {
            last_write[wr] = i;
        }
    }
    // The hoisted reads go right after the register's last write, which must be in the
    // entry block so every path runs them.
    std::size_t entry_end = insts.size();
    for (std::size_t i = 0; i < insts.size(); i++) {
        if (insts[i].op == Op::Label || insts[i].op == Op::Br || insts[i].op == Op::PhaseStart) {
            entry_end = i;
            break;
        }
    }
    std::vector<bool> drop(insts.size(), false);
    std::map<std::size_t, std::vector<Inst>> insert_after; // instruction -> hoisted reads
    std::set<std::size_t> handled;
    for (std::size_t a = 0; a < sites.size(); a++) {
        if (handled.count(a)) {
            continue;
        }
        const Site& sa = sites[a];
        const auto lw = last_write.find({sa.areg.bank, sa.areg.n});
        if (lw == last_write.end() || lw->second >= sa.start || lw->second >= entry_end) {
            continue; // written after (or inside) a use, or under control flow
        }
        std::vector<std::size_t> members;
        for (std::size_t b = a; b < sites.size(); b++) {
            const Site& sb = sites[b];
            if (!handled.count(b) && SameReg(sb.areg, sa.areg) && SameReg(sb.ones, sa.ones) &&
                SameReg(sb.ptr, sa.ptr) && lw->second < sb.start) {
                members.push_back(b);
            }
        }
        // Distinct indices, lowest first; at most four quads per register.
        std::vector<int> indices;
        for (const std::size_t b : members) {
            if (std::find(indices.begin(), indices.end(), sites[b].index) == indices.end()) {
                indices.push_back(sites[b].index);
            }
        }
        std::sort(indices.begin(), indices.end());
        if (indices.size() > 4 || quad_count + 1 + indices.size() > 60) {
            continue;
        }
        // The hoisted reads: a chain per index, except that an index within three rows
        // of an earlier one loads at an immediate offset from its chain (the buffer's
        // mirror rows past 127 cover the wrap); the loads, one wait. The addresses share
        // one quad, a lane each.
        const uint16_t addr_quad = static_cast<uint16_t>(quad_count++ * 4);
        std::vector<Inst> hoisted;
        std::map<int, Reg> quad_of_index;
        {
            int lane = 0;
            int base_index = -1000;
            Reg base_addr{};
            for (const int index : indices) {
                Reg addr = base_addr;
                if (index - base_index > static_cast<int>(UniformMirrorRows) - 1) {
                    Inst m16 = insts[sa.start];
                    Inst bw = insts[sa.start + 1];
                    Inst m32 = insts[sa.start + 2];
                    addr = Reg::V(static_cast<uint16_t>(addr_quad + lane));
                    m16.reg[0] = addr;
                    m16.iop[0].value = static_cast<uint8_t>(index);
                    bw.reg[0] = addr;
                    bw.iop[1].reg = addr;
                    m32.reg[0] = addr;
                    m32.reg[1] = addr;
                    hoisted.push_back(m16);
                    hoisted.push_back(bw);
                    hoisted.push_back(m32);
                    base_index = index;
                    base_addr = addr;
                    lane++;
                }
                Inst load = insts[sa.load];
                const Reg dst = Reg::V(static_cast<uint16_t>(quad_count++ * 4));
                load.reg[0] = dst;
                load.reg[1] = addr;
                load.u[0] = static_cast<uint8_t>((index - base_index) * 4);
                hoisted.push_back(load);
                quad_of_index[index] = dst;
            }
            hoisted.push_back(insts[sa.wait]);
        }
        insert_after[lw->second].insert(insert_after[lw->second].end(), hoisted.begin(), hoisted.end());
        // Each site: dropped, its readers renamed to the hoisted quad until the load's
        // quad is written again or the block ends.
        for (const std::size_t b : members) {
            const Site& sb = sites[b];
            handled.insert(b);
            for (std::size_t i = sb.start; i <= sb.wait; i++) {
                drop[i] = true;
            }
            const Reg dst = quad_of_index[sb.index];
            for (std::size_t i = sb.wait + 1; i < insts.size(); i++) {
                Inst& inst = insts[i];
                if (IsBarrier(inst) && inst.op != Op::Wdf && inst.op != Op::WdfVertex &&
                    inst.op != Op::Lda32 && inst.op != Op::Sample2D) {
                    break; // control flow
                }
                WrittenRegs(inst, written);
                bool writes_dst = false;
                for (const auto& wr : written) {
                    writes_dst |= wr.first == Bank::Virtual && wr.second / 4 == static_cast<int>(QuadOf(sb.dst));
                }
                if (writes_dst) {
                    break;
                }
                Refs(inst, refs);
                for (const Ref& r : refs) {
                    if (!r.def && r.reg->bank == Bank::Virtual && QuadOf(*r.reg) == QuadOf(sb.dst)) {
                        r.reg->n = static_cast<uint16_t>(dst.n + (r.reg->n & 3));
                    }
                }
            }
        }
    }
    if (insert_after.empty()) {
        return false;
    }
    std::vector<Inst> out;
    out.reserve(insts.size() + 16);
    for (std::size_t i = 0; i < insts.size(); i++) {
        if (!drop[i]) {
            out.push_back(insts[i]);
        }
        const auto it = insert_after.find(i);
        if (it != insert_after.end()) {
            out.insert(out.end(), it->second.begin(), it->second.end());
        }
    }
    insts.swap(out);
    return true;
}

bool Lowering::HoistLoads(int max_group, bool* reverted) {
    // A uniform read is an address chain (mad.i16, and, mad.i32 into one register), the
    // load, and its wait. Consecutive reads in a block, with nothing between them that
    // writes what a later chain reads, are issued together and wait once, each with its
    // own address register and destination quad, so the values the reads feed stay in
    // the internal registers across the group (the compiler issues up to three loads
    // before a wait).
    const int MaxGroup = max_group;
    struct Sequence {
        std::size_t start, load, wait; // [start, wait] inclusive; load is the Lda32
        Reg addr;                      // the chain's register, or none (immediate form)
        bool has_addr;
        Reg dst;                       // the quad the load fills
        std::vector<std::pair<Bank, int>> inputs; // registers the chain and load read
    };
    std::vector<Sequence> seqs;
    RefList refs;
    // A load whose quad is written by no other instruction is one already hoisted (its
    // readers may sit in other blocks): left alone.
    std::map<uint32_t, int> quad_defs;
    for (const Inst& inst : insts) {
        if (inst.op == Op::Lda32 && inst.reg[0].bank == Bank::Virtual) {
            quad_defs[QuadOf(inst.reg[0])]++;
        }
    }
    for (std::size_t w = 1; w < insts.size(); w++) {
        if (insts[w].op != Op::WdfVertex || insts[w - 1].op != Op::Lda32) {
            continue;
        }
        const Inst& load = insts[w - 1];
        if (load.b[0] || load.b[1] || load.reg[0].bank != Bank::Virtual ||
            quad_defs[QuadOf(load.reg[0])] < 2) {
            // the register-offset form, a load of stored memory (it stays after the stores
            // before it), a physical destination, or a hoisted one
            continue;
        }
        if (load.reg[1].bank == Bank::Virtual && QuadOf(load.reg[1]) == QuadOf(load.reg[0])) {
            // Its address is the quad it loads into (a geometry table's row after its entry,
            // VertexEmitter::GsTableRead): a fresh destination would rename the address too,
            // and a group would issue it before the load it waits for. It stays as it is and
            // reads the entry wherever that load went.
            continue;
        }
        Sequence sq{w - 1, w - 1, w, load.reg[1], false, load.reg[0], {}};
        if (load.reg[1].bank == Bank::Virtual) {
            sq.has_addr = true;
            std::size_t st = w - 1;
            while (st > 0) {
                const Inst& c = insts[st - 1];
                const bool chain = (c.op == Op::MadI16 || c.op == Op::Bitwise || c.op == Op::MadI32) &&
                                   c.pred == Pred::None && SameReg(c.reg[0], sq.addr);
                if (!chain) {
                    break;
                }
                st--;
            }
            // A chain starts by writing its register from other inputs (mad.i16 from the
            // index). Instructions before that read a value made outside the chain (psp2sgx's
            // packed uniform index, then shl, shr, mad.i32), which a group's fresh address
            // lane would not hold: they stay where they are.
            const auto reads_addr = [&](Inst& c) {
                Refs(c, refs);
                for (const Ref& r : refs) {
                    if (!r.def && SameReg(*r.reg, sq.addr)) {
                        return true;
                    }
                }
                return false;
            };
            while (st < w - 1 && reads_addr(insts[st])) {
                st++;
            }
            sq.start = st;
            // No chain of its own (a load already hoisted at an immediate offset from
            // another's address register): the base stays what it is.
            sq.has_addr = st < w - 1;
        }
        for (std::size_t i = sq.start; i <= sq.load; i++) {
            Refs(insts[i], refs);
            for (const Ref& r : refs) {
                if (!r.def && !(sq.has_addr && SameReg(*r.reg, sq.addr))) {
                    sq.inputs.emplace_back(r.reg->bank, r.reg->n);
                }
            }
        }
        seqs.push_back(sq);
    }
    if (seqs.size() < 2) {
        return false;
    }
    struct ChainInfo {
        bool indexed = false;
        Reg areg{}, ones{}, ptr{};
        int index = 0;
    };
    std::vector<ChainInfo> chain_of(seqs.size());
    for (std::size_t k = 0; k < seqs.size(); k++) {
        const Sequence& sq = seqs[k];
        if (!sq.has_addr || sq.load - sq.start != 3) {
            continue;
        }
        const Inst& m16 = insts[sq.start];
        const Inst& bw = insts[sq.start + 1];
        const Inst& m32 = insts[sq.start + 2];
        if (m16.op == Op::MadI16 && m16.iop[0].imm && bw.op == Op::Bitwise &&
            static_cast<BwOp>(bw.u[0]) == BwOp::And && bw.iop[0].imm && bw.iop[0].value == 0x7f &&
            !bw.iop[1].imm && SameReg(bw.iop[1].reg, sq.addr) && m32.op == Op::MadI32 &&
            m32.u[0] == 16 && SameReg(m32.reg[1], sq.addr)) {
            ChainInfo& c = chain_of[k];
            c.indexed = true;
            c.areg = m16.reg[1];
            c.ones = m16.src[0].reg;
            c.ptr = m32.src[0].reg;
            c.index = m16.iop[0].value;
        }
    }
    // A read of the same uniform (same address register value, same index) earlier in
    // the block still holds in the quad it filled: the later read is that quad. Writes
    // to the address register, and barriers, end what is known.
    struct Known {
        ChainInfo chain;
        Reg dst;
    };
    std::vector<Known> known;
    std::vector<bool> done(seqs.size(), false);
    std::vector<Inst> out;
    out.reserve(insts.size() + 8);
    std::vector<std::pair<Bank, int>> written;
    // A load given a fresh quad leaves its original quad unwritten: every later read of that quad
    // is the fresh one's, in program order, until something writes the whole quad again (a memory
    // light's quad is read again after its later quads load). A read past a label or branch, or a
    // part of the quad written, keeps the program as it was.
    std::map<uint32_t, Reg> moved;
    std::set<uint32_t> crossed; ///< moved quads a label, branch or phase start came after
    bool keep_original = false;
    const std::vector<Inst> original = insts;
    const uint32_t original_quads = quad_count;
    const auto follow_moves = [&](Inst& inst) {
        if (inst.op == Op::Label || inst.op == Op::Br || inst.op == Op::PhaseStart) {
            for (const auto& [quad, to] : moved) {
                crossed.insert(quad);
            }
            moved.clear();
            return;
        }
        Refs(inst, refs);
        for (const Ref& r : refs) {
            if (r.def || r.reg->bank != Bank::Virtual) {
                continue;
            }
            keep_original |= crossed.count(QuadOf(*r.reg));
            const auto it = moved.find(QuadOf(*r.reg));
            if (it != moved.end()) {
                r.reg->n = static_cast<uint16_t>(it->second.n + (r.reg->n & 3));
            }
        }
        for (const Ref& r : refs) {
            if (!r.def || r.reg->bank != Bank::Virtual) {
                continue;
            }
            const uint32_t quad = QuadOf(*r.reg);
            const bool whole =
                inst.pred == Pred::None && (r.reg->n & 3) == 0 && WriteLanes(inst, *r.reg) == 0xf;
            if (moved.count(quad) || crossed.count(quad)) {
                keep_original |= !whole;
                moved.erase(quad);
                crossed.erase(quad);
            }
        }
    };
    const auto emit = [&](Inst inst) {
        follow_moves(inst);
        if (inst.op == Op::Label || inst.op == Op::Br || inst.op == Op::PhaseStart) {
            known.clear(); // control flow; waits and loads do not change a loaded quad
        } else {
            WrittenRegs(inst, written);
            for (const auto& wr : written) {
                for (std::size_t j = 0; j < known.size();) {
                    const Reg& a = known[j].chain.areg;
                    if (wr.first == a.bank && wr.second == a.n) {
                        known.erase(known.begin() + static_cast<long>(j));
                    } else {
                        j++;
                    }
                }
            }
        }
        out.push_back(inst);
    };
    const auto find_known = [&](const ChainInfo& c) -> const Reg* {
        if (!c.indexed) {
            return nullptr;
        }
        for (const Known& kn : known) {
            if (SameReg(kn.chain.areg, c.areg) && SameReg(kn.chain.ones, c.ones) &&
                SameReg(kn.chain.ptr, c.ptr) && kn.chain.index == c.index) {
                return &kn.dst;
            }
        }
        return nullptr;
    };
    std::size_t next = 0; // next instruction of `insts` not yet copied
    for (std::size_t a = 0; a < seqs.size(); a++) {
        if (done[a]) {
            continue;
        }
        // chain reads.
        std::size_t b = a;
        std::vector<std::pair<Bank, int>> gap_writes;
        while (b + 1 < seqs.size() && static_cast<int>(b - a + 1) < MaxGroup) {
            const Sequence& cur = seqs[b];
            const Sequence& nxt = seqs[b + 1];
            bool ok = true;
            for (std::size_t i = cur.wait + 1; i < nxt.start && ok; i++) {
                if (IsBarrier(insts[i]) || insts[i].op == Op::Lda32) {
                    ok = false;
                    break;
                }
                WrittenRegs(insts[i], written);
                gap_writes.insert(gap_writes.end(), written.begin(), written.end());
            }
            for (const auto& in : nxt.inputs) {
                for (const auto& wr : gap_writes) {
                    if (in.first == wr.first && in.second == wr.second) {
                        ok = false;
                    }
                }
            }
            // The next chain must not read the previous load's destination either (it
            // would be renamed): a dependent index goes through a MOVA, which writes
            // the address register the chain reads, so the write check covers it.
            if (!ok) {
                break;
            }
            b++;
        }
        for (; next < seqs[a].start; next++) {
            emit(insts[next]);
        }
        // MaxVirtualQuads at most, one for the addresses and one per member here.
        if (quad_count + 1 + (b - a + 1) > MaxVirtualQuads) {
            b = a;
        }
        if (b == a) {
            // reuse it.
            const Sequence& sq = seqs[a];
            const Reg* have = find_known(chain_of[a]);
            Reg dst = sq.dst;
            if (have != nullptr) {
                dst = *have;
                next = sq.wait + 1;
            } else if (quad_count < 64) {
                dst = Reg::V(static_cast<uint16_t>(quad_count * 4));
                quad_count++;
                for (; next <= sq.wait; next++) {
                    Inst inst = insts[next];
                    Refs(inst, refs);
                    for (const Ref& r : refs) {
                        if (r.reg->bank == Bank::Virtual && QuadOf(*r.reg) == QuadOf(sq.dst)) {
                            r.reg->n = static_cast<uint16_t>(dst.n + (r.reg->n & 3));
                        }
                    }
                    emit(inst);
                }
                if (chain_of[a].indexed) {
                    known.push_back({chain_of[a], dst});
                }
            } else {
                for (; next <= sq.wait; next++) {
                    emit(insts[next]);
                }
            }
            if (!SameReg(dst, sq.dst)) {
                moved[QuadOf(sq.dst)] = dst;
                crossed.erase(QuadOf(sq.dst));
            }
            done[a] = true;
            continue;
        }
        // One fresh quad holds the group's addresses (a lane each), and each member's
        // destination is a fresh quad.
        std::vector<Reg> new_addr(b - a + 1), new_dst(b - a + 1);
        const uint32_t addr_quad = quad_count++;
        for (std::size_t k = a; k <= b; k++) {
            new_addr[k - a] = Reg::V(static_cast<uint16_t>(addr_quad * 4 + (k - a)));
            new_dst[k - a] = Reg::V(static_cast<uint16_t>(quad_count * 4));
            quad_count++;
        }
        const auto rename = [&](Inst& inst, const Sequence& sq, Reg addr, Reg dst) {
            Refs(inst, refs);
            for (const Ref& r : refs) {
                if (sq.has_addr && SameReg(*r.reg, sq.addr)) {
                    *r.reg = addr;
                } else if (r.reg->bank == Bank::Virtual && QuadOf(*r.reg) == QuadOf(sq.dst)) {
                    r.reg->n = static_cast<uint16_t>(dst.n + (r.reg->n & 3));
                }
            }
        };
        // Members whose chain is the emitter's indexed form (mad.i16 index + a, and 0x7f, mad.i32 *
        // 16 + pointer) over the same address register and pointer share the lowest index's chain
        // and load at an immediate offset from it, up to three rows away: the PICA index wraps at
        // 128 per read, and the uniform buffer carries rows 0-3 again past 127 so an offset from
        // row 127 lands on the right data. A member already known from an earlier read is that
        // quad.
        std::vector<int> share_base(b - a + 1, -1);
        std::vector<bool> reused(b - a + 1, false);
        for (std::size_t k = a; k <= b; k++) {
            if (const Reg* have = find_known(chain_of[k])) {
                new_dst[k - a] = *have;
                reused[k - a] = true;
                continue;
            }
            const ChainInfo& c = chain_of[k];
            if (!c.indexed) {
                continue;
            }
            for (std::size_t j = a; j < k; j++) {
                const ChainInfo& d = chain_of[j];
                if (d.indexed && !reused[j - a] && share_base[j - a] < 0 && SameReg(d.areg, c.areg) &&
                    SameReg(d.ones, c.ones) && SameReg(d.ptr, c.ptr) && c.index >= d.index &&
                    c.index - d.index <= UniformMirrorRows - 1) {
                    share_base[k - a] = static_cast<int>(j - a);
                    break;
                }
            }
        }
        bool any_load = false;
        for (std::size_t k = a; k <= b; k++) {
            if (reused[k - a]) {
                continue;
            }
            any_load = true;
            if (share_base[k - a] >= 0) {
                Inst load = insts[seqs[k].load];
                rename(load, seqs[k], new_addr[k - a], new_dst[k - a]);
                load.reg[1] = new_addr[share_base[k - a]];
                load.u[0] = static_cast<uint8_t>(
                    (chain_of[k].index - chain_of[a + share_base[k - a]].index) * 4);
                emit(load);
            } else {
                for (std::size_t i = seqs[k].start; i <= seqs[k].load; i++) {
                    Inst inst = insts[i];
                    rename(inst, seqs[k], new_addr[k - a], new_dst[k - a]);
                    emit(inst);
                }
            }
            if (chain_of[k].indexed) {
                known.push_back({chain_of[k], new_dst[k - a]});
            }
        }
        if (any_load) {
            emit(insts[seqs[b].wait]);
        }
        // The gaps, in order: each member's quad is its fresh one from its own gap on. Its
        // address register is the fresh lane until the gap writes the register again: from
        // there it holds another value under its own name, which reads after the group take
        // (a select into it renamed lost its reader: dEQP-VK glsl.indexing, a vec2's
        // component by a uniform buffer's index, DevKit vk37). A predicated write keeps the
        // program as it was.
        const auto rename_addr = [&](Inst& inst, const Sequence& sq, Reg addr, bool& written) {
            if (!sq.has_addr || written) {
                return;
            }
            Refs(inst, refs);
            for (const Ref& r : refs) {
                if (!SameReg(*r.reg, sq.addr)) {
                    continue;
                }
                if (r.def) {
                    written = true;
                    keep_original |= inst.pred != Pred::None;
                } else {
                    *r.reg = addr;
                }
            }
        };
        for (std::size_t k = a; k < b; k++) {
            bool addr_written = false;

            moved[QuadOf(seqs[k].dst)] = new_dst[k - a];
            crossed.erase(QuadOf(seqs[k].dst));
            for (std::size_t i = seqs[k].wait + 1; i < seqs[k + 1].start; i++) {
                Inst inst = insts[i];
                rename_addr(inst, seqs[k], new_addr[k - a], addr_written);
                emit(inst);
            }
            done[k] = true;
        }
        moved[QuadOf(seqs[b].dst)] = new_dst[b - a];
        crossed.erase(QuadOf(seqs[b].dst));
        done[b] = true;
        next = seqs[b].wait + 1;
    }
    for (; next < insts.size(); next++) {
        emit(insts[next]);
    }
    if (keep_original) {
        insts = original;
        quad_count = original_quads;
        if (reverted) {
            *reverted = true;
        }
        return false;
    }
    insts.swap(out);
    return true;
}

void Lowering::IndexWrites() {
    WriteIndex w;
    w.pairs.resize(static_cast<std::size_t>(quad_count) * 2);
    w.virt_quads.resize(quad_count);
    RefList rr;
    for (std::size_t j = 0; j < insts.size(); j++) {
        Inst& d = insts[j];
        if (IsBarrier(d)) {
            w.barriers.push_back(j);
        }
        if (IsInternalLoad(d) && d.dst.reg.n < 3) {
            w.internal_loads[d.dst.reg.n].push_back(j);
        }
        Refs(d, rr);
        for (const Ref& r : rr) {
            if (!r.def) {
                continue;
            }
            if (r.reg->bank == Bank::Internal && r.reg->n < 3) {
                auto& v = w.internal[r.reg->n];
                if (v.empty() || v.back() != j) {
                    v.push_back(j);
                }
            }
            if (r.reg->bank == Bank::Virtual) {
                const std::size_t pi = static_cast<std::size_t>(r.reg->n >> 1);
                if (pi >= w.pairs.size()) {
                    w.pairs.resize(pi + 1);
                }
                auto& v = w.pairs[pi];
                if (v.empty() || v.back() != j) {
                    v.push_back(j);
                }
                const std::size_t qi = QuadOf(*r.reg);
                if (qi >= w.virt_quads.size()) {
                    w.virt_quads.resize(qi + 1);
                }
                auto& q = w.virt_quads[qi];
                if (q.empty() || q.back() != j) {
                    q.push_back(j);
                }
            } else {
                const unsigned bi = static_cast<unsigned>(r.reg->bank);
                const unsigned qi = QuadOf(*r.reg);
                if (bi < 6 && qi < 32) {
                    auto& q = w.phys_quads[bi][qi];
                    if (q.empty() || q.back() != j) {
                        q.push_back(j);
                    }
                }
            }
        }
    }
    writes_at = std::move(w);
}

std::size_t Lowering::LastBefore(const std::vector<std::size_t>& v, std::size_t at) {
    const auto it = std::lower_bound(v.begin(), v.end(), at);
    return it == v.begin() ? SIZE_MAX : *(it - 1);
}

std::size_t Lowering::LastBarrierBefore(std::size_t at) const {
    return LastBefore(writes_at->barriers, at);
}

std::optional<Src> Lowering::LoadedSourceOf(std::size_t at, const Src& src) const {
    // An internal-register read at `at` as a read of the unified quad the register was last
    // loaded from: the nearest earlier write of the register must be a whole-quad load, the
    // quad untouched since, and the read's channels compose through the load's; a barrier
    // between ends the search.
    if (src.reg.bank != Bank::Internal) {
        return src;
    }
    assert(writes_at && src.reg.n < 3);
    const std::size_t j = LastBefore(writes_at->internal[src.reg.n], at);
    const std::size_t bar = LastBarrierBefore(at);
    if (j == SIZE_MAX || (bar != SIZE_MAX && j <= bar)) {
        return std::nullopt;
    }
    // Any swizzle of real channels composes (a broadcast `sa42.yyyy` as much as
    // `xyzw`); a constant lane cannot be read through.
    const auto channels_only = [](const Swizzle& w) {
        return w[0] <= Ch::W && w[1] <= Ch::W && w[2] <= Ch::W && w[3] <= Ch::W;
    };
    if (!IsInternalLoad(insts[j]) || !channels_only(insts[j].src[0].swz) ||
        insts[j].src[0].mod != Mod::None || insts[j].src[0].reg.bank == Bank::Const) {
        return std::nullopt;
    }
    const Src loaded = insts[j].src[0];
    const std::vector<std::size_t>* qv = nullptr;
    if (loaded.reg.bank == Bank::Virtual) {
        const std::size_t qi = QuadOf(loaded.reg);
        if (qi < writes_at->virt_quads.size()) {
            qv = &writes_at->virt_quads[qi];
        }
    } else {
        const unsigned bi = static_cast<unsigned>(loaded.reg.bank);
        const unsigned qi = QuadOf(loaded.reg);
        if (bi < 6 && qi < 32) {
            qv = &writes_at->phys_quads[bi][qi];
        }
    }
    if (qv && !qv->empty()) {
        const std::size_t k = LastBefore(*qv, at);
        if (k != SIZE_MAX && k > j) {
            return std::nullopt; // the quad written since
        }
    }
    Swizzle swz;
    for (int l = 0; l < 4; l++) {
        const Ch ch = src.swz[l];
        swz[l] = ch <= Ch::W ? loaded.swz[static_cast<int>(ch)] : ch;
    }
    return Src{loaded.reg, swz, Compose(src.mod, loaded.mod)};
}

std::optional<Src> Lowering::CopiedSourceOf(std::size_t at, const Src& half) const {
    // A two-wide read of a virtual pair that a copy filled - `vec.mul v152.xy, sa42.yyyy,
    // c2.x` (the emitter's broadcast of a uniform scalar) or `mov v40.xy, sa26.xy` - as the
    // same read of what was copied: the pair untouched since, the copy unpredicated, the
    // source not virtual or internal (a secondary attribute, a primary attribute, a constant
    // the reader can take). Without this the copies stay alive for the chain's sake.
    if (half.reg.bank != Bank::Virtual) {
        return std::nullopt;
    }
    const uint16_t pair = static_cast<uint16_t>(half.reg.n & ~1u);
    assert(writes_at);
    const std::size_t pi = static_cast<std::size_t>(pair >> 1);
    const std::size_t bar = LastBarrierBefore(at);
    const std::size_t j =
        (pi < writes_at->pairs.size() && !writes_at->pairs[pi].empty())
            ? LastBefore(writes_at->pairs[pi], at)
            : SIZE_MAX;
    if (j == SIZE_MAX || (bar != SIZE_MAX && j <= bar)) {
        return std::nullopt;
    }
    {
        const Inst& d = insts[j];
        const bool by_one = d.op == Op::Vec && static_cast<VecOp>(d.u[0]) == VecOp::Mul &&
                            d.src[1].reg.bank == Bank::Const && d.src[1].reg.n == 2 &&
                            d.src[1].swz == XXXX && d.src[1].mod == Mod::None;
        const bool move = d.op == Op::MoveInternal;
        if (!(by_one || move) || d.pred != Pred::None || d.dst.reg.n != pair ||
            d.dst.mask != 0x3 || d.src[0].reg.bank == Bank::Internal ||
            d.src[0].mod != Mod::None) {
            return std::nullopt;
        }
        if (d.src[0].reg.bank == Bank::Virtual) {
            // A copy of another virtual pair: that pair must not have been written since.
            const std::size_t spi = static_cast<std::size_t>(d.src[0].reg.n >> 1);
            if (spi < writes_at->pairs.size() && !writes_at->pairs[spi].empty()) {
                const std::size_t k = LastBefore(writes_at->pairs[spi], at);
                if (k != SIZE_MAX && k > j) {
                    return std::nullopt;
                }
            }
        }
        // The half reads lanes x/y of the pair; the copy's lane l came from src.swz[l].
        Swizzle swz;
        for (int l = 0; l < 4; l++) {
            const Ch ch = half.swz[l];
            swz[l] = ch <= Ch::Y ? d.src[0].swz[static_cast<int>(ch)] : ch;
        }
        return Src{d.src[0].reg, swz, half.mod};
    }
    return std::nullopt;
}

void Lowering::TwoWideChains() {
    IndexWrites();
    // A chain of four-wide ops accumulating in the internal registers - `mad i2, v44, i0, i1; mad
    // i1, v48, i0, i2; mad i2, v52, i0, i1`, the compiler's skinning idiom, each link reading the
    // previous result as a gpi operand and the last moved out to unified pairs - becomes two-wide
    // ops on the unified store: each link two vmad2/vec ops over fresh virtual quads, reading the
    // loaded operands' quads directly, the last link writing the pairs the moves went to; the loads
    // that fed the internal registers die. A single op followed by its moves is DirectTwoWide's
    // case.
    const auto candidate = [](const Inst& inst) {
        const bool is_mad = inst.op == Op::Mad && inst.b[0];
        const bool is_vec = inst.op == Op::Vec &&
                            (static_cast<VecOp>(inst.u[0]) == VecOp::Add ||
                             static_cast<VecOp>(inst.u[0]) == VecOp::Mul ||
                             static_cast<VecOp>(inst.u[0]) == VecOp::Max ||
                             static_cast<VecOp>(inst.u[0]) == VecOp::Min);
        return (is_mad || is_vec) && !IsInternalLoad(inst) &&
               inst.dst.reg.bank == Bank::Internal && inst.dst.mask == 0xf &&
               inst.pred == Pred::None;
    };
    const auto reads_reg = [this](Inst& inst, uint8_t k, RefList& rr) {
        Refs(inst, rr);
        for (const Ref& r : rr) {
            if (!r.def && r.reg->bank == Bank::Internal && r.reg->n == k) {
                return true;
            }
        }
        return false;
    };
    const auto writes_reg = [this](Inst& inst, uint8_t k, RefList& rr) {
        Refs(inst, rr);
        for (const Ref& r : rr) {
            if (r.def && r.reg->bank == Bank::Internal && r.reg->n == k) {
                return true;
            }
        }
        return false;
    };
    RefList rr;
    std::vector<bool> drop(insts.size(), false);
    std::vector<std::vector<Inst>> replace(insts.size());
    for (std::size_t i = 0; i < insts.size(); i++) {
        if (drop[i] || !candidate(insts[i])) {
            continue;
        }
        std::vector<std::size_t> links{i};
        std::vector<std::size_t> moves;
        uint16_t cur = insts[i].dst.reg.n;
        std::size_t pos = i;
        bool ok = true;
        while (ok) {
            std::size_t reader = SIZE_MAX;
            for (std::size_t j = pos + 1; j < insts.size(); j++) {
                if (IsBarrier(insts[j]) || drop[j]) {
                    break;
                }
                if (reads_reg(insts[j], cur, rr)) {
                    reader = j;
                    break;
                }
                if (writes_reg(insts[j], cur, rr)) {
                    break;
                }
            }
            if (reader == SIZE_MAX) {
                ok = false;
                break;
            }
            Inst& r = insts[reader];
            if (candidate(r) && r.src[0].reg.bank != Bank::Internal &&
                ((r.src[1].reg.bank == Bank::Internal && r.src[1].reg.n == cur) ||
                 (r.op == Op::Mad && r.src[2].reg.bank == Bank::Internal &&
                  r.src[2].reg.n == cur)) &&
                r.dst.reg.n != cur) {
                // The link must be the only reader before the register is written again.
                bool sole = true;
                for (std::size_t j = reader + 1; j < insts.size() && sole; j++) {
                    if (IsBarrier(insts[j]) || writes_reg(insts[j], cur, rr)) {
                        break;
                    }
                    sole = !reads_reg(insts[j], cur, rr);
                }
                if (!sole) {
                    ok = false;
                    break;
                }
                links.push_back(reader);
                cur = r.dst.reg.n;
                pos = reader;
                continue;
            }
            // Terminal: the moves out, and nothing else reading the register after.
            std::size_t j = reader;
            while (j < insts.size() && insts[j].op == Op::MoveInternal &&
                   insts[j].src[0].reg.bank == Bank::Internal && insts[j].src[0].reg.n == cur &&
                   insts[j].pred == Pred::None && insts[j].dst.reg.bank != Bank::Internal &&
                   (insts[j].dst.mask & ~3u) == 0 &&
                   (insts[j].src[0].swz == XYZW || insts[j].src[0].swz == ZWZW)) {
                moves.push_back(j);
                j++;
            }
            if (moves.empty() || InternalRead(j, cur, 0xf)) {
                ok = false;
            }
            // The last link writes each half once, to its move's pair: two moves of one half
            // (a copy to two places) would leave the first pair unwritten.
            if (moves.size() == 2 && insts[moves[0]].src[0].swz == insts[moves[1]].src[0].swz) {
                ok = false;
            }
            break;
        }
        if (!ok || links.size() < 2 || moves.size() > 2) {
            continue;
        }
        // Nothing between the last link and its moves may touch the pairs the moves write.
        for (std::size_t j = links.back() + 1; j < moves.front() && ok; j++) {
            if (drop[j]) {
                continue;
            }
            Refs(insts[j], rr);
            for (const Ref& r : rr) {
                for (std::size_t m : moves) {
                    const Reg& d = insts[m].dst.reg;
                    if (r.reg->bank == d.bank &&
                        (IsVirtual(d) ? QuadOf(*r.reg) == QuadOf(d) : r.reg->n / 2 == d.n / 2)) {
                        ok = false;
                    }
                }
            }
        }
        if (!ok) {
            continue;
        }
        // Convert link by link. An internal operand is either the previous link's result,
        // now in a virtual quad, or a loaded quad read through the load.
        std::optional<std::pair<uint8_t, uint32_t>> carried; // internal register -> quad
        std::vector<std::vector<Inst>> produced(links.size());
        const uint32_t first_new_quad = quad_count;
        uint32_t new_quads = 0;
        for (std::size_t li = 0; li < links.size() && ok; li++) {
            const Inst& inst = insts[links[li]];
            const bool is_mad = inst.op == Op::Mad;
            const bool last = li + 1 == links.size();
            Src eff[3];
            const int nsrc = is_mad ? 3 : 2;
            for (int n = 0; n < nsrc && ok; n++) {
                const Src& src = inst.src[n];
                if (src.reg.bank == Bank::Internal && carried && src.reg.n == carried->first) {
                    Swizzle swz = src.swz;
                    eff[n] = Src{Reg::V(static_cast<uint16_t>(carried->second * 4)), swz, src.mod};
                } else if (src.reg.bank == Bank::Internal) {
                    const auto through = LoadedSourceOf(links[li], src);
                    if (!through) {
                        ok = false;
                        break;
                    }
                    eff[n] = *through;
                } else {
                    eff[n] = src;
                }
            }
            if (!ok) {
                break;
            }
            uint32_t dst_quad = 0;
            if (!last) {
                dst_quad = first_new_quad + new_quads++;
            }
            for (int h = 0; h < 2 && ok; h++) {
                Dst dst;
                if (last) {
                    // The pair the move of this half went to; a half nobody moved out is dead.
                    const Inst* move = nullptr;
                    for (std::size_t m : moves) {
                        if ((insts[m].src[0].swz == XYZW) == (h == 0)) {
                            move = &insts[m];
                        }
                    }
                    if (move == nullptr) {
                        continue;
                    }
                    dst = move->dst;
                } else {
                    dst = Dst{Reg::V(static_cast<uint16_t>(dst_quad * 4 + 2 * h)), 0x3};
                }
                Inst d;
                d.pred = Pred::None;
                d.dst = dst;
                if (is_mad) {
                    const auto src0_ok = [](const Src& x) {
                        return (x.reg.bank == Bank::Temp || x.reg.bank == Bank::PrimAttr ||
                                x.reg.bank == Bank::Virtual) &&
                               x.mod != Mod::Neg && x.mod != Mod::NegAbs;
                    };
                    auto s0 = HalfSource(eff[0], h, false);
                    auto s1 = HalfSource(eff[1], h, false);
                    auto s2 = HalfSource(eff[2], h, false);
                    uint64_t code;
                    const auto legal = [&](const std::optional<Src>& x) {
                        return x && x->reg.bank != Bank::Const && x->reg.bank != Bank::Internal &&
                               Encoder::Mad2Swizzle(x->swz, code);
                    };
                    for (auto* x : {&s0, &s1, &s2}) {
                        if (*x) {
                            if (const auto copied = CopiedSourceOf(links[li], **x)) {
                                if (const auto ch = HalfSource(*copied, 0, false); legal(ch)) {
                                    *x = ch;
                                }
                            }
                        }
                    }
                    if (!legal(s0) || !legal(s1) || !legal(s2)) {
                        ok = false;
                        break;
                    }
                    if (!src0_ok(*s0) && src0_ok(*s1) && s0->mod == Mod::None) {
                        std::swap(s0, s1);
                    }
                    if (!src0_ok(*s0) || s1->mod != Mod::None || s2->mod != Mod::None) {
                        ok = false;
                        break;
                    }
                    d.op = Op::Mad2;
                    d.src[0] = *s0;
                    d.src[1] = *s1;
                    d.src[2] = *s2;
                } else {
                    auto a = HalfSource(eff[0], h, false);
                    auto b = HalfSource(eff[1], h, true);
                    if (a) {
                        if (const auto copied = CopiedSourceOf(links[li], *a)) {
                            if (const auto ch = HalfSource(*copied, 0, false);
                                ch && ch->reg.bank != Bank::Internal) {
                                a = ch;
                            }
                        }
                    }
                    if (b) {
                        if (const auto copied = CopiedSourceOf(links[li], *b)) {
                            if (const auto ch = HalfSource(*copied, 0, true);
                                ch && ch->reg.bank != Bank::Internal) {
                                b = ch;
                            }
                        }
                    }
                    if (!a || !b || a->reg.bank == Bank::Internal || b->reg.bank == Bank::Internal) {
                        ok = false;
                        break;
                    }
                    d = inst;
                    d.dst = dst;
                    d.src[0] = *a;
                    d.src[1] = *b;
                    d.pred = Pred::None;
                }
                produced[li].push_back(d);
            }
            // The last link writes the destination itself, from sources that may be it.
            if (ok && last && !OrderPairWrites(produced[li], is_mad ? 3 : 2)) {
                ok = false;
            }
            if (ok && !last) {
                carried = std::make_pair(inst.dst.reg.n, dst_quad);
            }
        }
        if (!ok) {
            continue;
        }
        quad_count = first_new_quad + new_quads;
        if (std::getenv("USSE_IR_DUMP") != nullptr) {
            std::fprintf(stderr, "chain: %zu links at %zu, %zu moves\n", links.size(), i,
                         moves.size());
        }
        for (std::size_t li = 0; li < links.size(); li++) {
            replace[links[li]] = produced[li];
            drop[links[li]] = true;
        }
        for (std::size_t m : moves) {
            drop[m] = true;
        }
    }
    std::vector<Inst> out;
    out.reserve(insts.size());
    for (std::size_t i = 0; i < insts.size(); i++) {
        if (!drop[i]) {
            out.push_back(insts[i]);
            continue;
        }
        for (const Inst& d : replace[i]) {
            out.push_back(d);
        }
    }
    writes_at.reset();
    insts.swap(out);
}

void Lowering::DirectTwoWide() {
    IndexWrites();
    std::vector<Inst> out;
    out.reserve(insts.size());
    std::size_t i = 0;
    while (i < insts.size()) {
        const Inst& inst = insts[i];
        const bool is_mad = inst.op == Op::Mad && inst.b[0];
        const bool candidate =
            (is_mad || (inst.op == Op::Vec &&
                        (static_cast<VecOp>(inst.u[0]) == VecOp::Add ||
                         static_cast<VecOp>(inst.u[0]) == VecOp::Mul ||
                         static_cast<VecOp>(inst.u[0]) == VecOp::Max ||
                         static_cast<VecOp>(inst.u[0]) == VecOp::Min))) &&
            inst.dst.reg.bank == Bank::Internal && inst.dst.mask == 0xf &&
            inst.pred == Pred::None;
        if (!candidate) {
            out.push_back(inst);
            i++;
            continue;
        }
        // The moves out of the result: lanes xy to one pair, zw to another, nothing else
        // reading the register afterwards.
        const uint16_t k = inst.dst.reg.n;
        std::size_t j = i + 1;
        std::vector<Inst> direct;
        bool ok = true;
        uint8_t lanes_read = 0;
        while (j < insts.size() && insts[j].op == Op::MoveInternal &&
               insts[j].src[0].reg.bank == Bank::Internal && insts[j].src[0].reg.n == k &&
               insts[j].pred == Pred::None && insts[j].dst.reg.bank != Bank::Internal &&
               (insts[j].dst.mask & ~3u) == 0) {
            const Inst& move = insts[j];
            int h;
            if (move.src[0].swz == XYZW) {
                h = 0;
            } else if (move.src[0].swz == ZWZW) {
                h = 1;
            } else {
                ok = false;
                break;
            }
            // A mad's second and third sources are internal registers with the vec3
            // tables' lane picks; a vec op's second source has the standard table only.
            // An internal register a broadcast load filled (`vec i0, sa42.wwww, 1`) holds
            // the same value in every lane: read it as xx for either half, which is in
            // every table, the way the compiler reads its `i1.xxxx`.
            const auto broadcast = [&](const Src& src) -> Src {
                if (src.reg.bank != Bank::Internal) {
                    return src;
                }
                const auto through = LoadedSourceOf(i, src);
                if (!through) {
                    return src;
                }
                // the nearest earlier load into the register, no barrier between
                const std::size_t j = LastBefore(writes_at->internal_loads[src.reg.n], i);
                const std::size_t bar = LastBarrierBefore(i);
                if (j != SIZE_MAX && (bar == SIZE_MAX || j > bar)) {
                    const Swizzle& w = insts[j].src[0].swz;
                    if (w[0] == w[1] && w[1] == w[2] && w[2] == w[3] && w[0] <= Ch::W) {
                        return Src{src.reg, {Ch::X, Ch::X, Ch::X, Ch::X}, src.mod};
                    }
                }
                return src;
            };
            const uint8_t pm = move.dst.mask & 0x3;
            const auto a = HalfSource(inst.src[0], h, false, pm);
            const auto b = HalfSource(is_mad ? broadcast(inst.src[1]) : inst.src[1], h, !is_mad, pm);
            std::optional<Src> c;
            if (is_mad) {
                c = HalfSource(broadcast(inst.src[2]), h, false, pm);
                // vmad2 first: it reads the loaded quads directly and lets the loads die.
                const bool vec3 = a && b && c && InVec3Tables(a->swz) && InVec3Tables(b->swz) &&
                                  InVec3Tables(c->swz);
                bool mad2_done = false;
                {
                    // The three-source two-wide mad (vmad2) instead: every source a
                    // pair with an xx, yy or xy swizzle. An internal source that was just
                    // loaded from a unified quad is read from that quad.
                    const auto through = [&](const Src& src) -> std::optional<Src> {
                        Src eff = src;
                        if (src.reg.bank == Bank::Internal) {
                            // the quad the register was loaded from, untouched since
                            const auto loaded = LoadedSourceOf(i, src);
                            if (!loaded) {
                                return std::nullopt;
                            }
                            eff = *loaded;
                        }
                        const auto half = HalfSource(eff, h, false, pm);
                        uint64_t code;
                        if (!half || half->reg.bank == Bank::Const || half->reg.bank == Bank::Internal ||
                            !Encoder::Mad2Swizzle(half->swz, code)) {
                            return std::nullopt;
                        }
                        return half;
                    };
                    auto s0 = through(inst.src[0]);
                    auto s1 = through(inst.src[1]);
                    auto s2 = through(inst.src[2]);
                    // A source that is a copy of a uniform (`mov v44.xy, sa30.xy`) reads the
                    // uniform; the copies then die. src0 keeps the copy when the original
                    // is a bank src0 cannot take. Re-check bank and vmad2 swizzle legality
                    // after chasing copies (e.g. a copy of c0.h1h1 cannot go straight into vmad2).
                    uint64_t code;
                    for (auto* x : {&s1, &s2}) {
                        if (*x) {
                            if (const auto copied = CopiedSourceOf(i, **x)) {
                                if (const auto ch = HalfSource(*copied, 0, false, pm);
                                    ch && ch->reg.bank != Bank::Const &&
                                    ch->reg.bank != Bank::Internal &&
                                    Encoder::Mad2Swizzle(ch->swz, code)) {
                                    *x = ch;
                                }
                            }
                        }
                    }
                    if (s0) {
                        if (const auto copied = CopiedSourceOf(i, *s0)) {
                            if (const auto ch = HalfSource(*copied, 0, false, pm);
                                ch && (ch->reg.bank == Bank::PrimAttr ||
                                       ch->reg.bank == Bank::Virtual ||
                                       ch->reg.bank == Bank::Temp) &&
                                Encoder::Mad2Swizzle(ch->swz, code)) {
                                s0 = ch;
                            }
                        }
                    }
                    // src0 is a temporary or a primary attribute: swap the product's
                    // operands when needed.
                    const auto src0_ok = [](const Src& x) {
                        return (x.reg.bank == Bank::Temp || x.reg.bank == Bank::PrimAttr ||
                                x.reg.bank == Bank::Virtual) &&
                               x.mod != Mod::Neg && x.mod != Mod::NegAbs;
                    };
                    if (s0 && s1 && !src0_ok(*s0) && src0_ok(*s1) && s0->mod == Mod::None) {
                        std::swap(s0, s1);
                    }
                    if (s0 && s1 && s2 && s1->mod == Mod::None && s2->mod == Mod::None &&
                        src0_ok(*s0)) {
                        Inst d;
                        d.op = Op::Mad2;
                        d.dst = move.dst;
                        d.src[0] = *s0;
                        d.src[1] = *s1;
                        d.src[2] = *s2;
                        d.pred = Pred::None;
                        direct.push_back(d);
                        lanes_read |= static_cast<uint8_t>(h == 0 ? 0x3 : 0xc);
                        j++;
                        mad2_done = true;
                    }
                }
                if (mad2_done) {
                    continue;
                }
                if (!vec3) {
                    // The four-wide mad with a pair mask, the compiler's tail of a chain
                    // (`mad.f32 sa86.xy, sa50.xx, i1.zw, i0.zw`): the internal sources
                    // keep their register and take the table entry whose first two
                    // channels are this half's lanes; the unified source reads its pair.
                    const auto pair_swz = [](const Src& src, int half) -> std::optional<Src> {
                        const Ch c0 = src.swz[2 * half], c1 = src.swz[2 * half + 1];
                        if (c0 > Ch::W || c1 > Ch::W) {
                            return std::nullopt;
                        }
                        const auto swz = Vec4SwizzleForPair(c0, c1);
                        if (!swz) {
                            return std::nullopt;
                        }
                        return Src{src.reg, *swz, src.mod};
                    };
                    const auto a4 = a ? pair_swz(Src{a->reg, {a->swz[0], a->swz[1], a->swz[0],
                                                              a->swz[1]}, a->mod}, 0)
                                      : std::nullopt;
                    const auto b4 = pair_swz(broadcast(inst.src[1]), h);
                    const auto c4 = pair_swz(broadcast(inst.src[2]), h);
                    if (!a4 || !b4 || !c4) {
                        ok = false;
                        break;
                    }
                    Inst d = inst;
                    d.dst = move.dst;
                    d.src[0] = *a4;
                    d.src[1] = *b4;
                    d.src[2] = *c4;
                    d.b[0] = true; // the four-wide form, masked to the pair
                    direct.push_back(d);
                    lanes_read |= static_cast<uint8_t>(h == 0 ? 0x3 : 0xc);
                    j++;
                    continue;
                }
            }
            if (!a || !b) {
                ok = false;
                break;
            }
            Inst d = inst;
            d.dst = move.dst;
            d.src[0] = *a;
            d.src[1] = *b;
            if (is_mad) {
                d.src[2] = *c;
                d.b[0] = false; // the two-wide form takes the three-wide tables
            }
            direct.push_back(d);
            lanes_read |= static_cast<uint8_t>(h == 0 ? 0x3 : 0xc);
            j++;
        }
        if (!ok || direct.empty() || InternalRead(j, k, 0xf) ||
            !OrderPairWrites(direct, is_mad ? 3 : 2)) {
            out.push_back(inst);
            i++;
            continue;
        }
        for (const Inst& d : direct) {
            out.push_back(d);
        }
        i = j;
    }
    writes_at.reset();
    insts.swap(out);
}

namespace {


/// A two-wide read of an internal register that a load filled from `loaded`, as the same
/// read of the load's source: the channels composed, then the pair holding them.
std::optional<Src> ReadThroughLoad(const Src& read, const Src& loaded, bool second) {
    Swizzle swz;
    for (int l = 0; l < 2; l++) {
        const Ch c = read.swz[l];
        swz[l] = c <= Ch::W ? loaded.swz[static_cast<int>(c)] : c;
    }
    swz[2] = swz[0];
    swz[3] = swz[1];
    const Src composed{loaded.reg, swz, Compose(read.mod, loaded.mod)};
    return HalfSource(composed, 0, second);
}

bool SameSrc(const Src& a, const Src& b) {
    return SameReg(a.reg, b.reg) && a.swz == b.swz && a.mod == b.mod;
}

bool Commutative(VecOp op) {
    return op == VecOp::Add || op == VecOp::Mul || op == VecOp::Max || op == VecOp::Min;
}

Cond Flipped(Cond c) {
    switch (c) {
    case Cond::Gt: return Cond::Lt;
    case Cond::Ge: return Cond::Le;
    case Cond::Lt: return Cond::Gt;
    case Cond::Le: return Cond::Ge;
    default: return c;
    }
}

bool ReadsInternal(const Src& s, uint8_t k) {
    return s.reg.bank == Bank::Internal && s.reg.n == k;
}

/// A four-wide F32 op's second source in the unified store gives one register pair, F32 lanes x
/// and y: psp2cgc reads z or w there through the next pair (`sa14.xxxx` for sa12's z). The
/// channels the written lanes read must sit in one pair; one past the first, the read moves to it
/// (z, w as x, y). False when they span both.
bool PairSecondSource(Reg& reg, Swizzle& swz, uint8_t mask) {
    bool low = false, high = false;
    for (int l = 0; l < 4; l++) {
        if ((mask >> l & 1) && swz[l] <= Ch::W) {
            (swz[l] >= Ch::Z ? high : low) = true;
        }
    }
    if (low && high) {
        return false;
    }
    if (high) {
        reg.n = static_cast<uint16_t>(reg.n + 2);
        for (Ch& c : swz) {
            if (c <= Ch::W) {
                c = c >= Ch::Z ? static_cast<Ch>(static_cast<int>(c) - 2) : Ch::X;
            }
        }
    }
    return true;
}

bool SecondSourceInPair(const Src& s, uint8_t mask) {
    if (s.reg.bank == Bank::Internal || s.reg.bank == Bank::Const) {
        return true;
    }
    for (int l = 0; l < 4; l++) {
        if ((mask >> l & 1) && (s.swz[l] == Ch::Z || s.swz[l] == Ch::W)) {
            return false;
        }
    }
    return true;
}

/// A compare operand as the single register it reads: bank and absolute index (an
/// internal register's lanes count as four registers), or a constant kept as written.
struct TestOperand {
    Src orig;
    bool is_const;
    Bank bank;
    int idx;
    Mod mod;
};

/// A compare reading internal register `k`, filled by `loaded`, rewritten to read the
/// load's source. The operands become (register, channel) pairs: the first source names a
/// pair and a channel, the second the same channel of its pair or, as a scalar, an even
/// register; the operands swap (condition flipped) when only that order encodes.
bool FoldTest(Inst& d, uint8_t k, const Src& loaded, std::vector<int>& lanes_read) {
    const uint8_t chan = d.u[2];
    const bool scalar = d.b[0];
    TestOperand ops[2];
    for (int s = 0; s < 2; s++) {
        const Src& src = d.src[s];
        const int lane = (s == 1 && scalar) ? 0 : chan;
        TestOperand& o = ops[s];
        o.orig = src;
        o.is_const = src.reg.bank == Bank::Const;
        o.bank = src.reg.bank;
        o.mod = src.mod;
        o.idx = (src.reg.bank == Bank::Internal ? src.reg.n * 4 : src.reg.n) + lane;
        if (ReadsInternal(src, k)) {
            const Ch c = loaded.swz[lane];
            if (c > Ch::W) {
                return false;
            }
            o.bank = loaded.reg.bank;
            o.is_const = o.bank == Bank::Const;
            o.idx = loaded.reg.n + static_cast<int>(c);
            o.mod = Compose(src.mod, loaded.mod);
            if (o.is_const) {
                return false; // a constant channel: not worth the table
            }
            lanes_read.push_back(o.idx);
        }
    }
    const auto as_first = [&](const TestOperand& o, Src& out, int& out_chan) {
        if (o.mod != Mod::None && o.mod != Mod::Neg) {
            return false;
        }
        if (o.is_const) {
            out = o.orig;
            out_chan = chan;
            return true;
        }
        if (o.bank == Bank::Internal) {
            out = Src{Reg::I(static_cast<uint8_t>(o.idx / 4)), XYZW, o.mod};
            out_chan = o.idx % 4;
            return true;
        }
        out = Src{Reg{o.bank, static_cast<uint16_t>(o.idx & ~1)}, XYZW, o.mod};
        out_chan = o.idx & 1;
        return true;
    };
    const auto as_second = [&](const TestOperand& o, int first_chan, Src& out, bool& out_scalar) {
        if (o.mod != Mod::None) {
            return false;
        }
        if (o.is_const) {
            // As written: scalar reads its first entry whatever the channel, a pair read
            // needs the channel unchanged.
            if (!scalar && first_chan != chan) {
                return false;
            }
            out = o.orig;
            out_scalar = scalar;
            return true;
        }
        if (o.bank == Bank::Internal) {
            if (o.idx % 4 != first_chan) {
                return false;
            }
            out = Src{Reg::I(static_cast<uint8_t>(o.idx / 4)), XYZW, Mod::None};
            out_scalar = false;
            return true;
        }
        if ((o.idx & 1) == first_chan) {
            out = Src{Reg{o.bank, static_cast<uint16_t>(o.idx - first_chan)}, XYZW, Mod::None};
            out_scalar = false;
            return true;
        }
        if ((o.idx & 1) == 0) {
            out = Src{Reg{o.bank, static_cast<uint16_t>(o.idx)}, XYZW, Mod::None};
            out_scalar = true;
            return true;
        }
        return false;
    };
    for (int order = 0; order < 2; order++) {
        const TestOperand& a = ops[order];
        const TestOperand& b = ops[1 - order];
        Src s1, s2;
        int c1;
        bool sc;
        if (!as_first(a, s1, c1) || !as_second(b, c1, s2, sc)) {
            continue;
        }
        d.src[0] = s1;
        d.src[1] = s2;
        d.u[2] = static_cast<uint8_t>(c1);
        d.b[0] = sc;
        // A product's sign is the same either way round.
        if (order == 1 && static_cast<TestAlu>(d.ctl) == TestAlu::Sub) {
            d.u[0] = static_cast<uint8_t>(Flipped(static_cast<Cond>(d.u[0])));
        }
        return true;
    }
    return false;
}

/// The lanes of `src` an instruction reads, from its swizzle under the destination mask
/// (a lane the mask skips is not read); 0xf where the shape is not lane-selective.
uint8_t LanesRead(const Inst& inst, const Src& src, uint8_t mask) {
    uint8_t lanes = 0;
    for (int l = 0; l < 4; l++) {
        if ((mask >> l) & 1 && src.swz[l] <= Ch::W) {
            lanes |= static_cast<uint8_t>(1u << static_cast<int>(src.swz[l]));
        }
    }
    (void)inst;
    return lanes;
}

/// f(register, lanes) for each register an instruction reads, with the lanes it reads where
/// the shape is lane-selective (0xf otherwise). `refs` is scratch.
template <typename F>
void ForEachRead(Inst& inst, RefList& refs, F&& f) {
    switch (inst.op) {
    case Op::Vec:
        f(inst.src[0].reg, LanesRead(inst, inst.src[0], inst.dst.mask));
        f(inst.src[1].reg, LanesRead(inst, inst.src[1], inst.dst.mask));
        break;
    case Op::Vec16: {
        const bool is_dp = static_cast<VecOp>(inst.u[0]) == VecOp::Dp;
        const uint8_t regs = is_dp ? uint8_t{0x3} : inst.dst.mask;
        const uint8_t dmask =
            is_dp ? uint8_t{0xf}
                  : (inst.u[1] != 0
                         ? static_cast<uint8_t>(inst.u[1] & 0xfu)
                         : static_cast<uint8_t>(((inst.dst.mask & 1) ? 0x3u : 0u) |
                                                ((inst.dst.mask & 2) ? 0xcu : 0u)));
        f(inst.src[0].reg, inst.src[0].reg.bank == Bank::Internal
                               ? SwizzleRegs(inst.src[0], dmask)
                               : SwizzleRegs16(inst.src[0], regs));
        f(inst.src[1].reg, inst.src[1].reg.bank == Bank::Internal
                               ? SwizzleRegs(inst.src[1], dmask)
                               : SwizzleRegs16(inst.src[1], regs));
        break;
    }
    case Op::Mad16: {
        const uint8_t dmask = static_cast<uint8_t>(((inst.dst.mask & 1) ? 0x3u : 0u) |
                                                   ((inst.dst.mask & 2) ? 0xcu : 0u));
        for (int k = 0; k < 3; k++) {
            f(inst.src[k].reg, inst.src[k].reg.bank == Bank::Internal
                                   ? SwizzleRegs(inst.src[k], dmask)
                                   : SwizzleRegs16(inst.src[k], inst.dst.mask));
        }
        break;
    }
    case Op::Mad: // component-wise: the destination mask selects the lanes read
        for (int k = 0; k < 3; k++) {
            f(inst.src[k].reg,
              LanesRead(inst, inst.src[k], inst.dst.mask & (inst.b[0] ? 0xf : 0x7)));
        }
        break;
    case Op::Dot:
        f(inst.src[0].reg, LanesRead(inst, inst.src[0], inst.b[0] ? 0xf : 0x7));
        f(inst.src[1].reg, LanesRead(inst, inst.src[1], inst.b[0] ? 0xf : 0x7));
        break;
    case Op::Comp:
        f(inst.src[0].reg, static_cast<uint8_t>(1u << (inst.u[1] & 3)));
        break;
    case Op::MoveInternal:
        f(inst.src[0].reg, LanesRead(inst, inst.src[0], inst.dst.mask));
        break;
    case Op::CondMove:
    case Op::Mad2:
        for (int k = 0; k < 3; k++) {
            f(inst.src[k].reg, LanesRead(inst, inst.src[k], inst.dst.mask));
        }
        break;
    case Op::Test:
        f(inst.src[0].reg, static_cast<uint8_t>(1u << (inst.u[2] & 3)));
        f(inst.src[1].reg, static_cast<uint8_t>(1u << (inst.b[0] ? 0 : (inst.u[2] & 3))));
        break;
    case Op::PackS16:
        f(inst.reg[1], static_cast<uint8_t>(1u << (inst.u[0] & 3)));
        break;
    case Op::UnpackInt: {
        const bool hi_word = (inst.u[1] == 3 || inst.u[1] == 4) && inst.u[0] >= 2;
        f(inst.reg[1], hi_word ? 0x2 : 0x1);
        break;
    }
    case Op::PackU8:
        if (inst.reg[1].bank == Bank::Internal && !inst.b[1]) {
            uint8_t lanes = 0;
            for (int b = 0; b < 4; b++) {
                lanes |= static_cast<uint8_t>(1u << ((inst.u[0] >> (2 * b)) & 3));
            }
            f(inst.reg[1], lanes);
            break;
        }
        [[fallthrough]];
    default:
        Refs(inst, refs);
        for (const Ref& r : refs) {
            if (!r.def) {
                f(*r.reg, 0xf);
            }
        }
        break;
    }
}

} // Anonymous namespace

void Lowering::LoadSources() {
    // A load whose every reader is a two-wide op reading lanes one pair of the source holds: the
    // readers read the source, the load goes. The reader's own two-wide encoding is what the
    // compiler writes for such ops (`mul.f32 o0.xy, pa0.xy, sa12.xy`). A load is the unit multiply,
    // or a four-wide move of a unified-store quad (LoadVec4).
    RefList refs;
    std::vector<bool> drop(insts.size(), false);
    const auto quad_load = [](const Inst& inst) {
        return inst.op == Op::MoveF32x4 && !inst.b[0] && inst.dst.reg.bank == Bank::Internal &&
               inst.dst.mask == 0xf && inst.reg[0].bank != Bank::Internal &&
               inst.reg[0].bank != Bank::Const && inst.reg[1].bank == inst.reg[0].bank &&
               inst.reg[1].n == inst.reg[0].n + 2 && (inst.reg[0].n & 1) == 0;
    };
    for (std::size_t i = 0; i < insts.size(); i++) {
        const bool quad = quad_load(insts[i]);
        if (!IsInternalLoad(insts[i]) && !quad) {
            continue;
        }
        const uint16_t k = insts[i].dst.reg.n;
        const Src loaded = quad ? Src{insts[i].reg[0], XYZW, Mod::None} : insts[i].src[0];
        std::vector<std::pair<std::size_t, Inst>> rewrites;
        bool ok = true;
        std::set<int> clobbered; // registers of the source's bank written since the load
        std::vector<int> lanes_read;
        RefList read_refs;
        uint8_t fresh = 0; // lanes of the register written since the load
        uint8_t maybe = 0; // lanes a predicated write since the load may have written
        for (std::size_t j = i + 1; j < insts.size() && ok; j++) {
            Inst& inst = insts[j];
            if (IsBarrier(inst)) {
                break;
            }
            Refs(inst, refs);
            bool reads = false, writes = false;
            for (const Ref& r : refs) {
                if (r.reg->bank == Bank::Internal && r.reg->n == k) {
                    (r.def ? writes : reads) = true;
                }
            }
            // A read of only lanes written since the load is not the load's, and one of
            // only the load's lanes reads the source instead; a read that mixes them, or
            // of a lane a predicated write may have changed, keeps the load.
            uint8_t read_lanes = 0;
            if (reads) {
                ForEachRead(inst, read_refs, [&](const Reg& r, uint8_t lanes) {
                    if (r.bank == Bank::Internal && r.n == k) {
                        read_lanes |= lanes;
                    }
                });
                if ((read_lanes & ~fresh) == 0) {
                    reads = false;
                } else if ((read_lanes & (fresh | maybe)) != 0) {
                    ok = false;
                    break;
                }
            }
            if (reads) {
                Inst d = inst;
                lanes_read.clear();
                if (d.op == Op::Test) {
                    ok = FoldTest(d, k, loaded, lanes_read);
                } else if (d.op == Op::PackS16) {
                    const Ch c = loaded.swz[d.u[0] & 3];
                    ok = loaded.mod == Mod::None && c <= Ch::W && loaded.reg.bank != Bank::Const;
                    if (ok) {
                        d.reg[1] = loaded.reg;
                        d.u[0] = static_cast<uint8_t>(c);
                        lanes_read.push_back(loaded.reg.n + static_cast<int>(c));
                    }
                } else if (d.op == Op::Mad2) {
                    // Every source that reads the register takes the load's source pair;
                    // the swizzle must stay xx, yy or xy, and modifiers are not encodable.
                    ok = true;
                    for (int s = 0; s < 3 && ok; s++) {
                        if (!ReadsInternal(d.src[s], k)) {
                            continue;
                        }
                        const auto through = ReadThroughLoad(d.src[s], loaded, false);
                        uint64_t code;
                        ok = through && through->reg.bank != Bank::Const &&
                             Encoder::Mad2Swizzle(through->swz, code) &&
                             (s == 0 ? (through->mod == Mod::None || through->mod == Mod::Abs)
                                     : through->mod == Mod::None) &&
                             (s != 0 || through->reg.bank == Bank::Temp ||
                              through->reg.bank == Bank::PrimAttr || through->reg.bank == Bank::Virtual);
                        if (ok) {
                            for (int l = 0; l < 2; l++) {
                                if (through->swz[l] <= Ch::W) {
                                    lanes_read.push_back(through->reg.n + static_cast<int>(through->swz[l]));
                                }
                            }
                            d.src[s] = *through;
                        }
                    }
                } else if (d.op == Op::Dot) {
                    // A dot's first source reads any bank, its second an internal register:
                    // the load's source goes first, swapped there when the second read it and
                    // the first is an internal register on the standard table.
                    const bool r0 = ReadsInternal(d.src[0], k);
                    const bool r1 = ReadsInternal(d.src[1], k);
                    ok = !(r0 && r1) && loaded.reg.bank != Bank::Const;
                    if (ok && r1) {
                        ok = d.src[0].reg.bank == Bank::Internal && d.src[0].swz == XYZW &&
                             d.src[0].mod == Mod::None;
                        if (ok) {
                            std::swap(d.src[0], d.src[1]);
                        }
                    }
                    if (ok) {
                        Swizzle swz;
                        for (int l = 0; l < 4; l++) {
                            const Ch ch = d.src[0].swz[l];
                            swz[l] = ch <= Ch::W ? loaded.swz[static_cast<int>(ch)] : ch;
                        }
                        d.src[0] = Src{loaded.reg, swz, Compose(d.src[0].mod, loaded.mod)};
                        for (int l = 0; l < (d.b[0] ? 4 : 3); l++) {
                            if (swz[l] <= Ch::W) {
                                lanes_read.push_back(loaded.reg.n + static_cast<int>(swz[l]));
                            }
                        }
                    }
                } else if (d.op == Op::Vec && d.dst.reg.bank == Bank::Internal &&
                           !IsInternalLoad(d)) {
                    // A four-wide vector op (an internal destination, any lanes of it) reads any
                    // unified-store bank in either source (the compiler's `mul.f32 i0.xyzw,
                    // sa64.xyzw, sa46.yyyy` and `mul.f32 i1.xyz, pa16.xyz, pa14.xxx`): the load's
                    // source with the channels composed, where the swizzle is in the op's
                    // table - both tables for the first source, the standard one for the
                    // second, whose lanes come from one pair (PairSecondSource) - and the
                    // source is not a constant.
                    ok = true;
                    for (int sidx = 0; sidx < 2 && ok; sidx++) {
                        if (!ReadsInternal(d.src[sidx], k)) {
                            continue;
                        }
                        Swizzle swz;
                        for (int l = 0; l < 4; l++) {
                            const Ch ch = d.src[sidx].swz[l];
                            swz[l] = ch <= Ch::W ? loaded.swz[static_cast<int>(ch)] : ch;
                        }
                        const Mod mod = Compose(d.src[sidx].mod, loaded.mod);
                        Reg reg = loaded.reg;
                        Swizzle read = swz;
                        const bool table = sidx == 0 || (PairSecondSource(reg, read, d.dst.mask) &&
                                                         InVec4StdTable(read));
                        ok = loaded.reg.bank != Bank::Const && table &&
                             (sidx == 0 || (mod != Mod::Neg && mod != Mod::NegAbs));
                        if (ok) {
                            d.src[sidx] = Src{reg, read, mod};
                            for (int l = 0; l < 4; l++) {
                                if (swz[l] <= Ch::W) {
                                    lanes_read.push_back(loaded.reg.n + static_cast<int>(swz[l]));
                                }
                            }
                        }
                    }
                } else {
                    ok = d.op == Op::Vec && d.dst.reg.bank != Bank::Internal &&
                         (d.dst.mask & ~3u) == 0;
                    const bool r0 = ReadsInternal(d.src[0], k);
                    bool r1 = ReadsInternal(d.src[1], k);
                    std::optional<Src> t0, t1;
                    if (ok && r0) {
                        t0 = ReadThroughLoad(d.src[0], loaded, false);
                        ok = t0.has_value();
                    }
                    if (ok && r1) {
                        t1 = ReadThroughLoad(d.src[1], loaded, true);
                        if (!t1 && !r0 && Commutative(static_cast<VecOp>(d.u[0]))) {
                            // Only as the first source (a negation, a swizzle off the
                            // standard table): swap, if the other operand goes second.
                            const Src& o = d.src[0];
                            const auto other = HalfSource(
                                Src{o.reg, {o.swz[0], o.swz[1], o.swz[0], o.swz[1]}, o.mod}, 0, true);
                            const auto first = ReadThroughLoad(d.src[1], loaded, false);
                            if (other && first) {
                                d.src[1] = *other;
                                t0 = first;
                                r1 = false;
                            }
                        }
                        ok = t0.has_value() || t1.has_value();
                        if (r1 && !t1) {
                            ok = false;
                        }
                    }
                    if (ok) {
                        if (t0) {
                            d.src[0] = *t0;
                        }
                        if (t1) {
                            d.src[1] = *t1;
                        }
                        for (const Src* t : {t0 ? &*t0 : nullptr, t1 ? &*t1 : nullptr}) {
                            for (int l = 0; t && l < 2; l++) {
                                if (t->swz[l] <= Ch::W) {
                                    lanes_read.push_back(t->reg.n + static_cast<int>(t->swz[l]));
                                }
                            }
                        }
                    }
                }
                // The reader would now read the source's current registers: they must
                // hold what the load saw.
                for (const int lane : lanes_read) {
                    if (clobbered.count(lane)) {
                        ok = false;
                    }
                }
                if (ok) {
                    rewrites.emplace_back(j, d);
                }
            }
            if (writes) {
                // The scan ends once every lane is written again; until then the lanes left
                // may still be read from the load (above). A predicated write's lanes may
                // be either.
                const uint8_t lanes = InternalWriteLanes(inst);
                if (inst.pred != Pred::None) {
                    maybe |= static_cast<uint8_t>(lanes & ~fresh);
                } else {
                    fresh |= lanes;
                    maybe &= static_cast<uint8_t>(~lanes);
                }
                if (fresh == 0xf) {
                    break;
                }
            }
            for (const Ref& r : refs) {
                if (r.def && r.reg->bank == loaded.reg.bank) {
                    const uint8_t lanes = WriteLanes(inst, *r.reg);
                    for (int l = 0; l < 4; l++) {
                        if (lanes & (1u << l)) {
                            clobbered.insert(static_cast<int>(QuadOf(*r.reg) * 4 + l));
                        }
                    }
                }
            }
        }
        if (!ok || rewrites.empty()) {
            continue;
        }
        for (auto& [j, d] : rewrites) {
            insts[j] = d;
        }
        drop[i] = true;
    }
    std::vector<Inst> kept;
    kept.reserve(insts.size());
    for (std::size_t i = 0; i < insts.size(); i++) {
        if (!drop[i]) {
            kept.push_back(insts[i]);
        }
    }
    insts.swap(kept);
}

bool Lowering::InternalRegisters() {
    // The emitters name i0-i2 by hand and clobber one while another sits idle, then load
    // the same operand again. Within a block, each full write starts a range that ends at
    // its last read; the ranges are placed again over the three registers, keeping a
    // loaded operand resident as long as possible (the register whose held operand is
    // loaded again soonest is spent last), and a load of an operand a register still
    // holds, unchanged since, is dropped in favour of that register.
    struct Range {
        std::size_t start;
        std::size_t last;
        uint8_t orig;
        bool pinned;               ///< read before any full write in its block, or live out
        std::optional<Src> value;  ///< the operand a load filled it with, if nothing else wrote
        std::vector<std::pair<std::size_t, int>> refs; ///< (instruction, ref index)
        int phys = -1;
        bool drop_load = false;
    };
    RefList refs;
    const std::size_t n = insts.size();

    // Blocks, and the registers some block reads before writing (live across a barrier:
    // those keep their names).
    std::vector<std::pair<std::size_t, std::size_t>> blocks;
    bool exposed[3] = {false, false, false};
    for (std::size_t b = 0; b < n;) {
        std::size_t e = b;
        while (e < n && !IsBarrier(insts[e])) {
            e++;
        }
        if (e > b) {
            blocks.emplace_back(b, e);
            bool written[3] = {false, false, false};
            for (std::size_t i = b; i < e; i++) {
                Refs(insts[i], refs);
                for (const Ref& r : refs) {
                    if (r.reg->bank != Bank::Internal) {
                        continue;
                    }
                    if (!r.def && !written[r.reg->n]) {
                        exposed[r.reg->n] = true;
                    }
                }
                if (insts[i].pred == Pred::None && InternalWriteLanes(insts[i]) == 0xf) {
                    for (const Ref& r : refs) {
                        if (r.def && r.reg->bank == Bank::Internal) {
                            written[r.reg->n] = true;
                        }
                    }
                }
            }
        }
        b = e + 1;
    }

    std::vector<bool> drop(n, false);
    std::vector<int> new_name(n * 8, -1); // (instruction * 8 + ref index) -> register
    for (const auto& [b, e] : blocks) {
        std::vector<Range> ranges;
        int current[3] = {-1, -1, -1};
        std::map<std::pair<std::size_t, int>, std::size_t> range_of; // (inst, ref) -> range
        for (std::size_t i = b; i < e; i++) {
            Inst& inst = insts[i];
            Refs(inst, refs);
            const bool full = inst.pred == Pred::None && InternalWriteLanes(inst) == 0xf;
            // A full write that reads its own register (`vec i1.xyzw, i1, c`) continues the
            // range: the destination comes first in the references, so a range opened there
            // would take the read along to wherever the new range is placed.
            bool reads[3] = {false, false, false};
            for (const Ref& r : refs) {
                if (!r.def && r.reg->bank == Bank::Internal) {
                    reads[r.reg->n] = true;
                }
            }
            for (int x = 0; x < static_cast<int>(refs.size()); x++) {
                const Ref& r = refs[x];
                if (r.reg->bank != Bank::Internal) {
                    continue;
                }
                const uint8_t k = r.reg->n;
                if (r.def && full && !reads[k]) {
                    Range range{i, i, k, false, std::nullopt, {}};
                    if (IsInternalLoad(inst)) {
                        range.value = inst.src[0];
                    }
                    ranges.push_back(std::move(range));
                    current[k] = static_cast<int>(ranges.size()) - 1;
                } else if (current[k] < 0) {
                    ranges.push_back(Range{b, i, k, true, std::nullopt, {}});
                    current[k] = static_cast<int>(ranges.size()) - 1;
                }
                Range& range = ranges[current[k]];
                range.refs.emplace_back(i, x);
                range_of[{i, x}] = static_cast<std::size_t>(current[k]);
                range.last = i;
                if (r.def && (!full || reads[k])) {
                    range.value.reset();
                }
            }
        }
        for (int k = 0; k < 3; k++) {
            if (current[k] >= 0 && exposed[k]) {
                ranges[current[k]].pinned = true;
                ranges[current[k]].last = e - 1;
            }
        }
        if (ranges.empty()) {
            continue;
        }

        // The version of each unified quad: bumped by every write, so a held operand is
        // known unchanged when its quad's version still matches.
        struct Held {
            std::optional<Src> value;
            uint32_t version = 0;
            std::size_t busy_until = 0; ///< the range's last reference
            bool busy = false;
        };
        Held state[3];
        std::map<std::pair<Bank, uint32_t>, uint32_t> versions;
        const auto version_of = [&](const Src& src) -> uint32_t {
            const auto it = versions.find({src.reg.bank, QuadOf(src.reg)});
            return it == versions.end() ? 0 : it->second;
        };
        const auto next_load = [&](const Src& value, std::size_t from) -> std::size_t {
            for (std::size_t j = from; j < e; j++) {
                if (IsInternalLoad(insts[j]) && SameSrc(insts[j].src[0], value)) {
                    return j;
                }
            }
            return SIZE_MAX;
        };
        // Ranges in order of start; pinned ones hold their register over their span.
        std::vector<std::size_t> order(ranges.size());
        for (std::size_t r = 0; r < ranges.size(); r++) {
            order[r] = r;
        }
        std::stable_sort(order.begin(), order.end(),
                         [&](std::size_t x, std::size_t y) { return ranges[x].start < ranges[y].start; });
        bool failed = false;
        std::size_t cursor = b;
        // A computed value moved out to a whole virtual quad stays resident in its
        // register: a later load of that quad is served from it (stored[p] tracks the
        // lanes moved out so far).
        uint8_t stored_lanes[3] = {0, 0, 0};
        uint32_t stored_quad[3] = {0, 0, 0};
        for (const std::size_t ri : order) {
            Range& range = ranges[ri];
            for (; cursor < range.start; cursor++) {
                Inst& passed = insts[cursor];
                Refs(passed, refs);
                for (const Ref& r : refs) {
                    if (r.def && r.reg->bank != Bank::Internal) {
                        versions[{r.reg->bank, QuadOf(*r.reg)}]++;
                    }
                }
                if (passed.op == Op::MoveInternal && passed.pred == Pred::None &&
                    passed.src[0].reg.bank == Bank::Internal && passed.src[0].mod == Mod::None &&
                    passed.dst.reg.bank == Bank::Virtual && passed.dst.mask == 0x3 &&
                    (passed.dst.reg.n & 1) == 0) {
                    const auto it = range_of.find({cursor, 1}); // ref 1 is the source
                    if (it != range_of.end() && ranges[it->second].phys >= 0) {
                        const int p = ranges[it->second].phys;
                        const uint32_t q = QuadOf(passed.dst.reg);
                        const bool lo = (passed.dst.reg.n & 3) == 0 && passed.src[0].swz == XYZW;
                        const bool hi = (passed.dst.reg.n & 3) == 2 && passed.src[0].swz == ZWZW;
                        if (lo || hi) {
                            if (stored_quad[p] != q) {
                                stored_lanes[p] = 0;
                                stored_quad[p] = q;
                            }
                            stored_lanes[p] |= lo ? 0x3 : 0xc;
                            if (stored_lanes[p] == 0xf) {
                                state[p].value = Src{Reg::V(static_cast<uint16_t>(q * 4)), XYZW, Mod::None};
                                state[p].version = versions[{Bank::Virtual, q}];
                                stored_lanes[p] = 0;
                            }
                        }
                    }
                }
            }
            for (Held& h : state) {
                if (h.busy && h.busy_until < range.start) {
                    h.busy = false;
                }
            }
            if (range.pinned) {
                Held& h = state[range.orig];
                if (h.busy && h.busy_until >= range.start) {
                    // The register's current occupant reaches into a pinned use: the
                    // emitter's own naming was consistent, so this cannot happen unless a
                    // renaming put it there; give the block up.
                    failed = true;
                    break;
                }
                range.phys = range.orig;
                h = Held{std::nullopt, 0, range.last, true};
                continue;
            }
            int phys = -1;
            if (range.value) {
                for (int p = 0; p < 3; p++) {
                    if (state[p].value && SameSrc(*state[p].value, *range.value) &&
                        state[p].version == version_of(*range.value)) {
                        phys = p;
                        break;
                    }
                }
            }
            if (phys >= 0) {
                range.drop_load = true;
                range.phys = phys;
                Held& h = state[phys];
                h.busy = true;
                h.busy_until = std::max(h.busy_until, range.last);
                continue;
            }
            std::size_t best_next = 0;
            for (int p = 0; p < 3; p++) {
                if (state[p].busy) {
                    continue;
                }
                std::size_t next = SIZE_MAX;
                if (state[p].value && state[p].version == version_of(*state[p].value)) {
                    next = next_load(*state[p].value, range.start + 1);
                }
                if (phys < 0 || next > best_next || (next == best_next && p == range.orig)) {
                    phys = p;
                    best_next = next;
                }
            }
            if (phys < 0) {
                failed = true;
                break;
            }
            range.phys = phys;
            Held& h = state[phys];
            h.busy = true;
            h.busy_until = range.last;
            h.value = range.value;
            h.version = range.value ? version_of(*range.value) : 0;
            stored_lanes[phys] = 0;
        }
        if (failed) {
            continue;
        }
        for (const Range& range : ranges) {
            for (const auto& [i, x] : range.refs) {
                new_name[i * 8 + x] = range.phys;
            }
            if (range.drop_load) {
                drop[range.start] = true;
            }
        }
    }

    bool changed = false;
    std::vector<Inst> kept;
    kept.reserve(n);
    for (std::size_t i = 0; i < n; i++) {
        Inst& inst = insts[i];
        Refs(inst, refs);
        for (int x = 0; x < static_cast<int>(refs.size()); x++) {
            const int name = new_name[i * 8 + x];
            if (name >= 0) {
                if (refs[x].reg->n != static_cast<uint16_t>(name)) {
                    changed = true;
                }
                refs[x].reg->n = static_cast<uint16_t>(name);
            }
        }
        if (!drop[i]) {
            kept.push_back(inst);
        } else {
            changed = true;
        }
    }
    insts.swap(kept);
    return changed;
}

void Lowering::Dump(const char* stage) const {
    static const bool enabled = std::getenv("USSE_IR_DUMP") != nullptr;
    if (!enabled) {
        return;
    }
    std::fprintf(stderr, "== %s (%zu)\n", stage, insts.size());
    for (std::size_t i = 0; i < insts.size(); i++) {
        std::fprintf(stderr, "%4zu: %s\n", i, Describe(const_cast<Inst&>(insts[i])).c_str());
    }
}

void Lowering::CheckTemps() const {
    // Each operand reaches registers from the one it names, at that register's home: they are
    // the program's own (below temp_count, or other instances' tasks own them), and a split
    // quad's operand stays inside its half's pair (the other half has a home of its own).
    uint32_t out_limit = 0;
    for (const RegClass& cls : classes) {
        if (cls.bank == Bank::Output) {
            out_limit = std::max<uint32_t>(out_limit, cls.end);
        }
    }
    RefList refs;
    for (std::size_t i = 0; i < insts.size(); i++) {
        Inst& inst = const_cast<Inst&>(insts[i]);
        const auto check = [&](const Reg& r, unsigned regs, const char* what) {
            if (!IsVirtual(r) || regs == 0) {
                return;
            }
            const unsigned top = 31u - static_cast<unsigned>(usse_clz(regs));
            const uint32_t q = QuadOf(r);
            const Reg home = Map(r);
            const bool past_half = q < split.size() && split[q] && (r.n & 1) + top > 1;
            const bool past_temps = (home.bank == Bank::Temp && home.n + top >= temp_count) ||
                                    (home.bank == Bank::PrimAttr && home.n + top >= pa_count) ||
                                    (home.bank == Bank::Output && home.n + top >= out_limit);
            if (past_half || past_temps) {
                Fail(std::string("a ") + what + " of v" + std::to_string(r.n) + " reaches " +
                     std::to_string(top) + " registers past its home " + std::to_string(home.n) +
                     (past_half ? ", out of its split quad's half" : "") +
                     (past_temps ? ", past the " + std::to_string(temp_count) + " temporaries, " +
                                       std::to_string(pa_count) + " primary attributes and " +
                                       std::to_string(out_limit) + " outputs"
                                 : "") +
                     " at instruction " + std::to_string(i) + ": " + Describe(inst));
            }
        };
        Refs(inst, refs);
        for (const Ref& r : refs) {
            if (r.def && IsVirtual(*r.reg)) {
                check(*r.reg,
                      inst.op == Op::Lda32 ? (1u << std::min<unsigned>(inst.u[1], 4)) - 1
                      : inst.op == Op::Sample2D ? inst.dst.mask
                                                : WriteLanes(inst, Reg{r.reg->bank, 0}),
                      "write");
            }
        }
        // The reads PreciseReads knows exactly; its other ops read a whole quad by default.
        switch (inst.op) {
        case Op::Vec:
        case Op::Vec16:
        case Op::Mad16:
        case Op::Comp16:
        case Op::Mad:
        case Op::Dot:
        case Op::Comp:
        case Op::MoveInternal:
        case Op::CondMove:
        case Op::Mad2:
        case Op::Test:
        case Op::MoveF32x4:
        case Op::PackF16:
        case Op::PackU8:
        case Op::UnpackU8:
        case Op::PackS16:
        case Op::UnpackInt:
        case Op::Bitwise:
        case Op::Sop2:
        case Op::Sop3:
        case Op::Sample2D:
            PreciseReads(inst, refs, [&](const Reg& r, uint8_t regs) { check(r, regs, "read"); });
            break;
        default:
            break;
        }
    }
}

void Lowering::CheckInternals() const {
    RefList refs;
    // stale[k]: lanes of i<k> no instruction has written since the last barrier (or the
    // start); a read of one is a read of another instance's register on the hardware.
    uint8_t stale[3] = {0xf, 0xf, 0xf};
    for (std::size_t i = 0; i < insts.size(); i++) {
        Inst& inst = const_cast<Inst&>(insts[i]);
        if (IsBarrier(inst)) {
            stale[0] = stale[1] = stale[2] = 0xf;
            continue;
        }
        const auto check = [&](const Reg& r, uint8_t lanes) {
            if (r.bank != Bank::Internal || (lanes & stale[r.n]) == 0) {
                return;
            }
            std::string context;
            for (std::size_t j = i >= 10 ? i - 10 : 0; j <= i; j++) {
                context += "\n  " + std::to_string(j) + ": " + Describe(const_cast<Inst&>(insts[j]));
            }
            Fail("internal register i" + std::to_string(r.n) +
                 " read across a wait, load or branch at instruction " + std::to_string(i) +
                 context);
        };
        ForEachRead(inst, refs, check);
        if (inst.pred == Pred::None) {
            Refs(inst, refs);
            for (const Ref& r : refs) {
                if (r.def && r.reg->bank == Bank::Internal) {
                    stale[r.reg->n] &= static_cast<uint8_t>(~InternalWriteLanes(inst));
                }
            }
        }
    }
}

bool Lowering::ResultsIntoInternal() {
    // A quad assembled lane by lane (dots, single-lane moves) only to be loaded whole into
    // an internal register, and dead afterwards, is assembled in that register instead:
    // `dot.f32 i1.x, sa12.xyzw, i0.xyzw` is how the compiler writes a matrix multiply.
    // The register must be untouched between the first lane and the load, and no
    // barrier may lie between.
    bool has_cand = false;
    for (const Inst& load : insts) {
        if (IsInternalLoad(load) && load.src[0].swz == XYZW && load.src[0].mod == Mod::None &&
            load.src[0].reg.bank == Bank::Virtual && (load.src[0].reg.n & 3) == 0) {
            has_cand = true;
            break;
        }
    }
    if (!has_cand) {
        return false;
    }
    Liveness();
    RefList refs;
    std::vector<bool> drop(insts.size(), false);
    for (std::size_t m = 0; m < insts.size(); m++) {
        const Inst& load = insts[m];
        if (drop[m] || !IsInternalLoad(load) || load.src[0].swz != XYZW ||
            load.src[0].mod != Mod::None || load.src[0].reg.bank != Bank::Virtual ||
            (load.src[0].reg.n & 3) != 0) {
            continue;
        }
        const uint32_t q = QuadOf(load.src[0].reg);
        const uint16_t k = load.dst.reg.n;
        if (live.Of(m, q) != 0) {
            continue; // the quad lives on
        }
        // Walk back: the last writer of each lane, nothing else touching the quad or
        // the internal register.
        std::vector<std::size_t> defs; // instruction index per lane, or SIZE_MAX
        defs.assign(4, SIZE_MAX);
        uint8_t covered = 0;
        bool ok = true;
        std::size_t first = m;
        for (std::size_t i = m; i-- > 0 && ok && covered != 0xf;) {
            Inst& inst = insts[i];
            if (IsBarrier(inst)) {
                break;
            }
            Refs(inst, refs);
            bool touches_q = false;
            for (const Ref& r : refs) {
                if (r.reg->bank == Bank::Internal && r.reg->n == k) {
                    ok = false; // the register is in use across the span
                }
                if (r.reg->bank == Bank::Virtual && QuadOf(*r.reg) == q) {
                    touches_q = true;
                    if (!r.def) {
                        ok = false; // a read of the quad before the load
                    }
                }
            }
            if (!ok || !touches_q) {
                continue;
            }
            const bool single_lane_dot = inst.op == Op::Dot && inst.pred == Pred::None &&
                                         (inst.dst.mask == 1 || inst.dst.mask == 2);
            const bool single_lane_move = inst.op == Op::MoveInternal && inst.pred == Pred::None &&
                                          (inst.dst.mask == 1 || inst.dst.mask == 2) &&
                                          inst.src[0].reg.bank != Bank::Internal;
            if (!single_lane_dot && !single_lane_move) {
                ok = false;
                break;
            }
            const uint8_t lanes = WriteLanes(inst, inst.dst.reg);
            if ((lanes & covered) != 0 || (lanes & (lanes - 1)) != 0) {
                ok = false; // rewritten lane, or more than one
                break;
            }
            for (int l = 0; l < 4; l++) {
                if (lanes & (1u << l)) {
                    defs[l] = i;
                }
            }
            covered |= lanes;
            first = i;
        }
        if (!ok || covered != 0xf) {
            continue;
        }
        for (std::size_t i = first; i < m && ok; i++) {
            Refs(insts[i], refs);
            for (const Ref& r : refs) {
                if (r.reg->bank == Bank::Internal && r.reg->n == k && !r.def &&
                    !(insts[i].op == Op::Dot || insts[i].op == Op::MoveInternal)) {
                    ok = false;
                }
            }
        }
        if (!ok) {
            continue;
        }
        for (int l = 0; l < 4; l++) {
            Inst& d = insts[defs[l]];
            const int pair_lane = static_cast<int>(d.dst.reg.n & 1) + (d.dst.mask == 2 ? 1 : 0);
            (void)pair_lane;
            if (d.op == Op::MoveInternal) {
                // The pair move's lane l reads swz[l]; as an internal lane it reads the
                // same channel at that lane.
                const int src_lane = d.dst.mask == 2 ? 1 : 0;
                Swizzle swz = d.src[0].swz;
                swz[l] = d.src[0].swz[src_lane];
                d.src[0].swz = swz;
            }
            d.dst = Dst{Reg::I(k), static_cast<uint8_t>(1u << l)};
        }
        drop[m] = true;
    }
    bool changed = false;
    std::vector<Inst> kept;
    kept.reserve(insts.size());
    for (std::size_t i = 0; i < insts.size(); i++) {
        if (!drop[i]) {
            kept.push_back(insts[i]);
        } else {
            changed = true;
        }
    }
    if (changed) {
        insts.swap(kept);
    }
    return changed;
}

void Lowering::CoalesceOutputs() {
    // An epilogue move of a whole virtual pair into an output pair, with the virtual
    // pair dead afterwards, all uses in the same basic block, the output pair untouched
    // everywhere else, and nothing reading the quad across the pair boundary, is a
    // rename: the pair is the output pair throughout, the move goes, and every write
    // lands in place (the compiler's `mad.f32 o8.xy, pa4.xy, sa36.xy, sa38.xy`).
    constexpr std::size_t kNone = ~std::size_t{0};
    constexpr std::size_t kMulti = ~std::size_t{1};
    RefList refs;
    std::vector<unsigned> bb_id(insts.size(), 0);
    std::vector<std::size_t> out_pair_inst;
    std::unordered_map<uint32_t, std::vector<std::size_t>> quad_insts;
    unsigned cur_bb = 0;

    for (std::size_t i = 0; i < insts.size(); i++) {
        Inst& inst = insts[i];
        if (inst.op == Op::Label || inst.op == Op::PhaseStart) {
            cur_bb++;
        }
        bb_id[i] = cur_bb;
        Refs(inst, refs);
        for (const Ref& r : refs) {
            if (r.reg->bank == Bank::Output) {
                const std::size_t opair = static_cast<std::size_t>(r.reg->n >> 1);
                if (opair >= out_pair_inst.size()) {
                    out_pair_inst.resize(opair + 1, kNone);
                }
                if (out_pair_inst[opair] == kNone) {
                    out_pair_inst[opair] = i;
                } else if (out_pair_inst[opair] != i) {
                    out_pair_inst[opair] = kMulti;
                }
            } else if (r.reg->bank == Bank::Virtual) {
                auto& list = quad_insts[QuadOf(*r.reg)];
                if (list.empty() || list.back() != i) {
                    list.push_back(i);
                }
            }
        }
        if (inst.op == Op::Br) {
            cur_bb++;
        }
    }

    std::vector<bool> drop(insts.size(), false);
    for (std::size_t m = 0; m < insts.size(); m++) {
        const Inst& move = insts[m];
        if (drop[m] || move.op != Op::MoveInternal || move.pred != Pred::None ||
            move.dst.reg.bank != Bank::Output || move.dst.mask != 0x3 ||
            move.src[0].reg.bank != Bank::Virtual || move.src[0].swz != XYZW ||
            move.src[0].mod != Mod::None || (move.src[0].reg.n & 1) != 0 ||
            (move.dst.reg.n & 1) != 0) {
            continue;
        }
        const uint16_t p = move.src[0].reg.n; // the virtual pair
        const uint8_t o = move.dst.reg.n;    // the output pair
        const std::size_t opair = static_cast<std::size_t>(o >> 1);
        const uint32_t q = QuadOf(move.src[0].reg);
        if (opair >= out_pair_inst.size() || out_pair_inst[opair] != m) {
            continue; // output pair is also referenced elsewhere (before or after m)
        }
        const auto qit = quad_insts.find(q);
        if (qit == quad_insts.end()) {
            continue;
        }
        bool ok = true;
        for (std::size_t idx = 0; idx < qit->second.size() && ok; idx++) {
            const std::size_t i = qit->second[idx];
            if (i == m) {
                continue;
            }
            Inst& inst = insts[i];
            if (inst.op == Op::Lda32 || inst.op == Op::Sample2D || inst.op == Op::MoveF32x4 ||
                inst.op == Op::PackF16 || inst.op == Op::ParallelCopy) {
                // Loads and samples cannot land in outputs; four-wide moves and parallel copies
                // are handled by AllocateGraph's precolored Output affinity instead.
                Refs(inst, refs);
                for (const Ref& r : refs) {
                    ok &= !(r.reg->bank == Bank::Virtual && QuadOf(*r.reg) == q);
                }
                continue;
            }
            Refs(inst, refs);
            for (const Ref& r : refs) {
                if (i < m && inst.op == Op::MoveInternal &&
                    inst.dst.reg.bank == Bank::Output &&
                    inst.src[0].reg.bank == Bank::Virtual && (inst.src[0].reg.n & ~1) == p) {
                    ok = false; // recycled virtual pair moved to another output earlier; let BB-local coalescer handle each live range
                }
                if (r.reg->bank != Bank::Virtual || QuadOf(*r.reg) != q) {
                    continue;
                }
                if ((r.reg->n & ~1) == p && bb_id[i] != bb_id[m]) {
                    ok = false; // keep renaming within a single basic block
                }
                if (i > m && (r.reg->n & ~1) == p) {
                    ok = false; // the pair lives on after the move
                }
                if (r.def) {
                    // A two-wide write to the pair is renamed; a write from another
                    // register of the quad must not reach into it.
                    if (r.reg->n != p &&
                        ((WriteLanes(inst, *r.reg) >> (p & 2)) & 0x3) != 0) {
                        ok = false;
                    }
                    continue;
                }
                // A source in the quad: read from the pair base its used channels must
                // stay in the pair, read from another register they must not reach it
                // (a four-wide read at the quad base covers the upper pair).
                const Src* src = nullptr;
                for (const Src& c : inst.src) {
                    if (&c.reg == r.reg) {
                        src = &c;
                    }
                }
                if (src == nullptr) {
                    ok = false; // a Reg operand (integer op, pack): leave it
                    continue;
                }
                if ((inst.op == Op::Mad2 || inst.op == Op::Mad16) && src == &inst.src[0]) {
                    ok = false; // vmad2/mad16 src0 requires Temp or PrimAttr, never Output
                    continue;
                }
                uint8_t mask = 0xf;
                switch (inst.op) {
                case Op::Vec:
                case Op::Vec16:
                case Op::MoveInternal:
                case Op::CondMove:
                case Op::Mad2:
                case Op::Mad16:
                    mask = inst.dst.mask;
                    break;
                case Op::Mad:
                    mask = inst.dst.mask & (inst.b[0] ? 0xf : 0x7);
                    break;
                case Op::Dot:
                    mask = inst.b[0] ? 0xf : 0x7;
                    break;
                case Op::Test:
                    mask = static_cast<uint8_t>(1u << (inst.u[2] & 3));
                    break;
                default:
                    break;
                }
                for (int l = 0; l < 4; l++) {
                    if (((mask >> l) & 1) == 0 || src->swz[l] > Ch::W) {
                        continue;
                    }
                    const unsigned at = r.reg->n + static_cast<unsigned>(src->swz[l]);
                    if (r.reg->n == p ? at > p + 1u : (at & ~1u) == p) {
                        ok = false;
                    }
                }
            }
        }
        if (!ok) {
            continue;
        }
        for (std::size_t i : qit->second) {
            if (i == m) {
                continue;
            }
            Refs(insts[i], refs);
            for (const Ref& r : refs) {
                if (r.reg->bank == Bank::Virtual && (r.reg->n & ~1) == p) {
                    *r.reg = Reg::O(static_cast<uint8_t>(o + (r.reg->n & 1)));
                }
            }
        }
        out_pair_inst[opair] = kMulti;
        drop[m] = true;
        coalesced_outputs.insert(o / 4);
    }
    bool changed = false;
    std::vector<Inst> kept;
    kept.reserve(insts.size());
    for (std::size_t i = 0; i < insts.size(); i++) {
        if (!drop[i]) {
            kept.push_back(insts[i]);
        } else {
            changed = true;
        }
    }
    if (changed) {
        insts.swap(kept);
    }
}

void Lowering::HoistSample2D() {
    // Hoist Sample2D and Lda32 earlier within each basic block past independent ALU
    // so texture/memory latency overlaps more arithmetic before Wdf. Only land at
    // positions where internal_live_before == 0 because Sample2D/Lda32 can deschedule
    // and clobber Bank::Internal registers.
    if (insts.size() < 3) {
        return;
    }
    auto compute_internal_live = [&](std::vector<uint16_t>& live_after) {
        live_after.assign(insts.size(), 0);
        uint16_t live = 0;
        RefList scratch;
        for (std::size_t m = insts.size(); m-- > 0;) {
            live_after[m] = live;
            Inst& inst = insts[m];
            if (IsBarrier(inst)) {
                live = 0;
                continue;
            }
            if (inst.pred == Pred::None) {
                const uint8_t lanes = InternalWriteLanes(inst);
                Refs(inst, scratch);
                for (const Ref& r : scratch) {
                    if (r.def && r.reg->bank == Bank::Internal) {
                        live = static_cast<uint16_t>(live & ~(lanes << (r.reg->n * 4)));
                    }
                }
            }
            ForEachRead(inst, scratch, [&](const Reg& r, uint8_t lanes) {
                if (r.bank == Bank::Internal) {
                    live = static_cast<uint16_t>(live | (lanes & 0xf) << (r.n * 4));
                }
            });
        }
    };
    std::vector<uint16_t> internal_live_after;
    compute_internal_live(internal_live_after);
    RefList refs;
    for (std::size_t i = 1; i < insts.size(); i++) {
        const Inst& p = insts[i];
        if ((p.op != Op::Sample2D && p.op != Op::Lda32) || p.sync ||
            (p.pred != Pred::None && p.op != Op::Sample2D)) {
            continue;
        }
        const uint8_t drc = p.op == Op::Sample2D ? p.u[1] : p.u[2];
        std::vector<std::pair<Bank, uint16_t>> dst_regs, src_regs;
        auto push_range = [](std::vector<std::pair<Bank, uint16_t>>& vec, Reg r, unsigned cnt) {
            if (r.bank == Bank::Temp || r.bank == Bank::PrimAttr || r.bank == Bank::Output) {
                for (unsigned k = 0; k < cnt; k++) {
                    vec.push_back({r.bank, static_cast<uint16_t>(r.n + k)});
                }
            }
        };
        if (p.op == Op::Sample2D) {
            push_range(dst_regs, Map(p.reg[0]), (p.ctl == 2) ? 2 : 4);
            push_range(src_regs, Map(p.reg[1]), 4);
            if (p.b[0]) {
                push_range(src_regs, Map(p.src[0].reg), 4);
            }
            if (p.reg_state) {
                push_range(src_regs, Map(p.xreg[0]), 4);
            }
        } else {
            push_range(dst_regs, Map(p.reg[0]), p.u[1] ? p.u[1] : 4);
            push_range(src_regs, Map(p.reg[1]), 1);
            if (p.b[0]) {
                push_range(src_regs, Map(p.src[0].reg), 1);
            }
        }
        auto overlaps = [&](const std::vector<std::pair<Bank, uint16_t>>& vec, Reg r,
                            uint16_t nwords) {
            r = Map(r);
            if (r.bank != Bank::Temp && r.bank != Bank::PrimAttr && r.bank != Bank::Output) {
                return false;
            }
            for (const auto& wr : vec) {
                if (wr.first == r.bank && wr.second >= r.n && wr.second < r.n + nwords) {
                    return true;
                }
            }
            return false;
        };
        auto blocks_hoist = [&](std::size_t k) {
            const Inst& inst = insts[k];
            if (inst.sync || inst.op == Op::KillUnlessP1 ||
                inst.op == Op::DepthF || inst.op == Op::NopAfterKill ||
                inst.op == Op::EndVertex || inst.op == Op::EndSecondary ||
                (p.pred != Pred::None && inst.op == Op::Test)) {
                return true;
            }
            if (inst.op == Op::Wdf || inst.op == Op::WdfVertex) {
                if (inst.u[0] == drc) {
                    return true;
                }
                const uint8_t other_drc = inst.u[0];
                for (std::size_t m = k; m-- > 0;) {
                    const Inst& prev = insts[m];
                    if (prev.op == Op::Sample2D) {
                        if (prev.u[1] == other_drc) {
                            const uint16_t dw = (prev.ctl == 2) ? 2 : 4;
                            if (overlaps(src_regs, prev.reg[0], dw) ||
                                overlaps(dst_regs, prev.reg[0], dw) ||
                                overlaps(dst_regs, prev.reg[1], 4) ||
                                (prev.b[0] && overlaps(dst_regs, prev.src[0].reg, 4)) ||
                                (prev.reg_state && overlaps(dst_regs, prev.xreg[0], 4))) {
                                return true;
                            }
                        }
                        continue;
                    }
                    if (prev.op == Op::Lda32) {
                        if (prev.u[2] == other_drc) {
                            const uint16_t dw = prev.u[1] ? prev.u[1] : 4;
                            if (overlaps(src_regs, prev.reg[0], dw) ||
                                overlaps(dst_regs, prev.reg[0], dw) ||
                                overlaps(dst_regs, prev.reg[1], 1) ||
                                (prev.b[0] && overlaps(dst_regs, prev.src[0].reg, 1))) {
                                return true;
                            }
                        }
                        continue;
                    }
                    if (prev.op == Op::Wdf || prev.op == Op::WdfVertex) {
                        if (prev.u[0] == other_drc) {
                            break;
                        }
                        continue;
                    }
                    if (prev.op == Op::Sta32 || prev.op == Op::Idf || IsBarrier(prev)) {
                        break;
                    }
                }
            } else if (inst.op == Op::Sample2D) {
                if (inst.u[1] == drc) {
                    return true;
                }
            } else if (inst.op == Op::Lda32) {
                if (inst.u[2] == drc) {
                    return true;
                }
            } else if (IsBarrier(inst)) {
                return true;
            }
            Refs(const_cast<Inst&>(inst), refs);
            for (const Ref& r : refs) {
                const uint16_t nwords =
                    (inst.op == Op::Lda32 && r.def && inst.u[1] > 4) ? inst.u[1] : 4u;
                // Any write to our sources blocks hoisting (RAW).
                if (r.def && overlaps(src_regs, *r.reg, nwords)) {
                    return true;
                }
                // Any read or write of our destination blocks hoisting (WAR / WAW).
                if (overlaps(dst_regs, *r.reg, nwords)) {
                    return true;
                }
            }
            return false;
        };
        std::size_t best_k = i;
        for (std::size_t k = i; k-- > 0;) {
            if (blocks_hoist(k)) {
                break;
            }
            if (k == 0 || internal_live_after[k - 1] == 0) {
                best_k = k;
            }
        }
        if (best_k < i) {
            std::rotate(insts.begin() + static_cast<std::ptrdiff_t>(best_k),
                        insts.begin() + static_cast<std::ptrdiff_t>(i),
                        insts.begin() + static_cast<std::ptrdiff_t>(i + 1));
            std::rotate(internal_live_after.begin() + static_cast<std::ptrdiff_t>(best_k),
                        internal_live_after.begin() + static_cast<std::ptrdiff_t>(i),
                        internal_live_after.begin() + static_cast<std::ptrdiff_t>(i + 1));
            // Sample2D/Lda32 never touches Bank::Internal and best_k has no internal live before it.
            internal_live_after[best_k] = (best_k == 0) ? 0 : internal_live_after[best_k - 1];
        }
    }
}

void Lowering::ColorDualDrc() {
    // Dual-DRC coloring: within each basic block, alternate drc0/drc1 across
    // pure Sample2D/Lda32 wait groups so HoistSample2D() and SinkSampleWaits()
    // can overlap independent texture/memory fetches across Wdf(0)/Wdf(1).
    if (insts.size() < 3) {
        return;
    }
    uint8_t next_drc = 0;
    std::vector<std::size_t> pending;
    for (std::size_t idx = 0; idx < insts.size(); idx++) {
        const Inst& p = insts[idx];
        if (p.op == Op::Sample2D && !p.sync) {
            if (p.u[1] == 0) {
                pending.push_back(idx);
            } else {
                pending.clear();
                next_drc = 0;
            }
            continue;
        }
        if (p.op == Op::Lda32 && !p.sync) {
            if (p.u[2] == 0) {
                pending.push_back(idx);
            } else {
                pending.clear();
                next_drc = 0;
            }
            continue;
        }
        if ((p.op == Op::Wdf || p.op == Op::WdfVertex) && !p.sync) {
            if (p.u[0] == 0 && !pending.empty()) {
                for (std::size_t k : pending) {
                    if (insts[k].op == Op::Sample2D) {
                        insts[k].u[1] = next_drc;
                    } else if (insts[k].op == Op::Lda32) {
                        insts[k].u[2] = next_drc;
                    }
                }
                insts[idx].u[0] = next_drc;
                next_drc ^= 1u;
            } else {
                next_drc = 0;
            }
            pending.clear();
            continue;
        }
        if (IsBarrier(p) || p.sync || p.op == Op::KillUnlessP1 || p.op == Op::DepthF ||
            p.op == Op::NopAfterKill || p.op == Op::EndVertex || p.op == Op::EndSecondary) {
            pending.clear();
            next_drc = 0;
        }
    }
}

void Lowering::SinkSampleWaits() {
    // Sink each Wdf/WdfVertex past independent ALU (including Bank::Internal
    // chains, landing only where internal_live_before == 0) and across
    // other-DRC Sample2D/Lda32/Wdf instructions.
    if (insts.size() < 3) {
        return;
    }

    auto compute_internal_live = [&](std::vector<uint16_t>& live_after) {
        live_after.assign(insts.size(), 0);
        uint16_t live = 0;
        RefList scratch;
        for (std::size_t m = insts.size(); m-- > 0;) {
            live_after[m] = live;
            Inst& inst = insts[m];
            if (IsBarrier(inst)) {
                live = 0;
                continue;
            }
            if (inst.pred == Pred::None) {
                const uint8_t lanes = InternalWriteLanes(inst);
                Refs(inst, scratch);
                for (const Ref& r : scratch) {
                    if (r.def && r.reg->bank == Bank::Internal) {
                        live = static_cast<uint16_t>(live & ~(lanes << (r.reg->n * 4)));
                    }
                }
            }
            ForEachRead(inst, scratch, [&](const Reg& r, uint8_t lanes) {
                if (r.bank == Bank::Internal) {
                    live = static_cast<uint16_t>(live | (lanes & 0xf) << (r.n * 4));
                }
            });
        }
    };
    std::vector<uint16_t> internal_live_after;
    compute_internal_live(internal_live_after);

    RefList refs;
    for (std::size_t i = insts.size(); i-- > 0;) {
        const Op op = insts[i].op;
        if ((op != Op::Wdf && op != Op::WdfVertex) || insts[i].sync) {
            continue;
        }
        const uint8_t drc = insts[i].u[0];
        std::vector<std::pair<Bank, uint16_t>> dst_regs;
        std::vector<std::pair<Bank, uint16_t>> src_regs;
        auto add_range = [&](std::vector<std::pair<Bank, uint16_t>>& vec, Reg r, uint16_t nwords) {
            r = Map(r);
            if (r.bank != Bank::Temp && r.bank != Bank::PrimAttr && r.bank != Bank::Output) {
                return;
            }
            for (uint16_t w = 0; w < nwords; w++) {
                vec.push_back({r.bank, static_cast<uint16_t>(r.n + w)});
            }
        };
        bool has_other_mem = false;
        for (std::size_t k = i; k-- > 0;) {
            const Inst& p = insts[k];
            if (p.op == Op::Sample2D) {
                if (p.u[1] == drc) {
                    add_range(dst_regs, p.reg[0], (p.ctl == 2) ? 2 : 4);
                    add_range(src_regs, p.reg[1], 4);
                    if (p.b[0]) {
                        add_range(src_regs, p.src[0].reg, 4);
                    }
                    if (p.reg_state) {
                        add_range(src_regs, p.xreg[0], 4);
                    }
                }
                continue;
            }
            if (p.op == Op::Lda32) {
                if (p.u[2] == drc) {
                    add_range(dst_regs, p.reg[0], p.u[1] ? p.u[1] : 4);
                    add_range(src_regs, p.reg[1], 1);
                    if (p.b[0]) {
                        add_range(src_regs, p.src[0].reg, 1);
                    }
                }
                continue;
            }
            if (p.op == Op::Wdf || p.op == Op::WdfVertex) {
                if (p.u[0] == drc) {
                    break;
                }
                continue;
            }
            if (p.op == Op::Sta32) {
                if (p.u[1] == drc) {
                    has_other_mem = true;
                }
                break;
            }
            if (p.op == Op::Idf) {
                if (p.u[0] == drc) {
                    has_other_mem = true;
                }
                break;
            }
            if (IsBarrier(p)) {
                break;
            }
        }
        if (dst_regs.empty() || has_other_mem) {
            continue;
        }
        auto overlaps = [&](const std::vector<std::pair<Bank, uint16_t>>& vec, Reg r,
                            uint16_t nwords = 4) {
            r = Map(r);
            if (r.bank != Bank::Temp && r.bank != Bank::PrimAttr && r.bank != Bank::Output) {
                return false;
            }
            for (const auto& wr : vec) {
                if (wr.first == r.bank && wr.second >= r.n && wr.second < r.n + nwords) {
                    return true;
                }
            }
            return false;
        };
        auto blocks_sink = [&](const Inst& inst) {
            if (inst.sync || inst.op == Op::KillUnlessP1 || inst.op == Op::DepthF ||
                inst.op == Op::NopAfterKill || inst.op == Op::EndVertex ||
                inst.op == Op::EndSecondary) {
                return true;
            }
            if (inst.op == Op::Sample2D) {
                if (inst.u[1] == drc) {
                    return true;
                }
            } else if (inst.op == Op::Lda32) {
                if (inst.u[2] == drc) {
                    return true;
                }
            } else if (inst.op == Op::Wdf || inst.op == Op::WdfVertex) {
                if (inst.u[0] == drc) {
                    return true;
                }
            } else if (IsBarrier(inst)) {
                return true;
            }
            Refs(const_cast<Inst&>(inst), refs);
            for (const Ref& r : refs) {
                const uint16_t nwords =
                    (inst.op == Op::Lda32 && r.def && inst.u[1] > 4) ? inst.u[1] : 4u;
                // Any read or write to a sampled/loaded destination blocks sinking (RAW/WAW).
                if (overlaps(dst_regs, *r.reg, nwords)) {
                    return true;
                }
                // Any write to a register asynchronously read by Sample2D/Lda32 blocks sinking (WAR).
                if (r.def && overlaps(src_regs, *r.reg, nwords)) {
                    return true;
                }
            }
            return false;
        };
        std::size_t best_j = i + 1;
        for (std::size_t j = i + 1; j <= insts.size(); j++) {
            if (j > i + 1 && internal_live_after[j - 1] == 0) {
                best_j = j;
            }
            if (j == insts.size() || blocks_sink(insts[j])) {
                break;
            }
        }
        if (best_j > i + 1) {
            std::rotate(insts.begin() + static_cast<std::ptrdiff_t>(i),
                        insts.begin() + static_cast<std::ptrdiff_t>(i + 1),
                        insts.begin() + static_cast<std::ptrdiff_t>(best_j));
            std::rotate(internal_live_after.begin() + static_cast<std::ptrdiff_t>(i),
                        internal_live_after.begin() + static_cast<std::ptrdiff_t>(i + 1),
                        internal_live_after.begin() + static_cast<std::ptrdiff_t>(best_j));
            // Wdf/WdfVertex never touches Bank::Internal and landed where live_after == 0.
            internal_live_after[best_j - 1] =
                (best_j >= 2) ? internal_live_after[best_j - 2] : 0;
        }
    }
}

void Lowering::CoalesceVirtualMoves(bool liveness_valid) {
    // Eliminate redundant whole-pair MoveInternal copies within a basic block:
    //  - Pattern A (producer -> move): if virtual pair sp (split quad) is dead after
    //    `mov dp.xy, sp.xy`, its entire live range for this value starts at p_start in
    //    the same BB, and dp is untouched in [p_start, m), rename sp -> dp in [p_start, m)
    //    and drop m.
    //  - Pattern B (move -> consumer): if virtual pair dp (split quad) is written at
    //    `mov dp.xy, sp.xy` and dies at k in the same BB with no writes to dp or sp in
    //    (m, k] and sp is a valid bank for all readers of dp in (m, k], rename dp -> sp
    //    in (m, k] and drop m.
    auto is_pair_live = [&](const QuadLanesTable& tbl, std::size_t idx, uint16_t pair) {
        const uint32_t q = pair / 4;
        const unsigned h = (pair & 2u) >> 1;
        return tbl.HasLane(idx, q, 2 * h) || tbl.HasLane(idx, q, 2 * h + 1);
    };
    auto is_lane_live = [&](const QuadLanesTable& tbl, std::size_t idx, uint16_t pair, int lane) {
        const uint32_t q = pair / 4;
        const unsigned h = (pair & 2u) >> 1;
        return tbl.HasLane(idx, q, 2 * h + static_cast<unsigned>(lane));
    };
    auto is_bb_barrier = [](const Inst& inst) {
        return inst.op == Op::Label || inst.op == Op::Br || inst.op == Op::PhaseStart ||
               inst.op == Op::ParallelCopy;
    };
    auto ref_touches_pair = [&](const Reg& r, uint16_t pair) {
        if (r.bank != Bank::Virtual) {
            return false;
        }
        const uint32_t q = pair / 4;
        if (QuadOf(r) != q) {
            return false;
        }
        if (!split[q]) {
            return true;
        }
        return (r.n & ~1u) == pair;
    };
    auto ref_touches_reg_pair = [](const Reg& r, Reg pair) {
        return r.bank == pair.bank && (r.n & ~1u) == pair.n;
    };
    auto valid_src_bank = [](const Inst& inst, Bank b) {
        if (b == Bank::Virtual) {
            return true;
        }
        if (b != Bank::Temp && b != Bank::PrimAttr) {
            return false;
        }
        switch (inst.op) {
        case Op::Vec:
        case Op::Vec16:
        case Op::Mad:
        case Op::Mad2:
        case Op::Mad16:
        case Op::Dot:
        case Op::Comp:
        case Op::Comp16:
        case Op::MoveInternal:
        case Op::CondMove:
        case Op::Test:
        case Op::PackF16:
        case Op::PackU8:
        case Op::PackS16:
        case Op::UnpackInt:
        case Op::UnpackU8:
        case Op::Bitwise:
        case Op::MadI32:
        case Op::MadI16:
        case Op::Sample2D:
        case Op::Lda32:
        case Op::Sta32:
            return true;
        default:
            return false;
        }
    };

    auto valid_output_ref = [](const Inst& inst, const Ref& r) {
        if (inst.op == Op::Lda32 || inst.op == Op::Sample2D || inst.op == Op::Sta32 ||
            inst.op == Op::DepthF) {
            return false;
        }
        if ((inst.op == Op::Mad2 || inst.op == Op::Mad16) && !r.def && r.reg == &inst.src[0].reg) {
            return false;
        }
        if ((inst.op == Op::MadI32 || inst.op == Op::MadI16) && !r.def && r.reg == &inst.reg[1]) {
            return false;
        }
        if (inst.op == Op::Sop3 && !r.def && r.reg == &inst.xreg[1]) {
            return false;
        }
        return true;
    };
    std::vector<RefList> cached_refs;
    std::vector<uint8_t> cached_refs_valid;
    auto get_refs = [&](std::size_t idx) -> const RefList& {
        if (!cached_refs_valid[idx]) {
            Refs(insts[idx], cached_refs[idx]);
            cached_refs_valid[idx] = 1;
        }
        return cached_refs[idx];
    };
    RefList touch_pr;
    auto touches_target_range = [&](const Inst& inst, Reg dp, uint16_t lo_reg, uint16_t hi_reg) {
        Inst& mi = const_cast<Inst&>(inst);
        const std::size_t idx = static_cast<std::size_t>(&inst - insts.data());
        const RefList& touch_lr = get_refs(idx);
        for (const Ref& r : touch_lr) {
            if (r.reg->bank != dp.bank) {
                continue;
            }
            if (dp.bank == Bank::Virtual && !split[dp.n / 4] && QuadOf(*r.reg) == dp.n / 4) {
                return true;
            }
            if (r.def) {
                const uint8_t wl =
                    inst.op == Op::Lda32
                        ? static_cast<uint8_t>((1u << std::min<unsigned>(inst.u[1], 4)) - 1)
                    : inst.op == Op::Sample2D ? inst.dst.mask
                                              : WriteLanes(inst, Reg{r.reg->bank, 0});
                for (unsigned k = 0; k < 4; k++) {
                    if (((wl >> k) & 1u) && r.reg->n + k >= lo_reg && r.reg->n + k <= hi_reg) {
                        return true;
                    }
                }
            }
        }
        bool hit = false;
        PreciseReads(mi, touch_pr, [&](const Reg& rr, uint8_t regs) {
            if (hit || rr.bank != dp.bank) {
                return;
            }
            for (unsigned k = 0; k < 4; k++) {
                if (((regs >> k) & 1u) && rr.n + k >= lo_reg && rr.n + k <= hi_reg) {
                    hit = true;
                    return;
                }
            }
        });
        return hit;
    };
    auto touches_target_pair = [&](const Inst& inst, Reg dp) {
        return touches_target_range(inst, dp, dp.n, static_cast<uint16_t>(dp.n + 1));
    };
    auto touches_target_lane = [&](const Inst& inst, Reg dp, int dlane) {
        const uint16_t reg_lane = static_cast<uint16_t>(dp.n + dlane);
        return touches_target_range(inst, dp, reg_lane, reg_lane);
    };

    for (int iter = 0; iter < 32; iter++) {
        if (iter > 0 || !liveness_valid) {
            Liveness(true);
        }
        cached_refs.resize(insts.size());
        cached_refs_valid.assign(insts.size(), 0);
        std::vector<bool> drop(insts.size(), false);
        std::vector<bool> touched_q(quad_count, false);
        std::array<bool, 64> touched_out{};
        std::vector<bool> touched_inst(insts.size(), false);
        bool any = false;

        for (std::size_t m = 0; m < insts.size(); m++) {
            const Inst& mv = insts[m];
            if (drop[m] || touched_inst[m] || mv.op != Op::MoveInternal || mv.pred != Pred::None ||
                mv.src[0].mod != Mod::None ||
                (mv.dst.reg.bank != Bank::Virtual && mv.dst.reg.bank != Bank::Output) ||
                (mv.dst.reg.n & 1) != 0 || (mv.src[0].reg.n & 1) != 0) {
                continue;
            }
            const bool is_pair = (mv.dst.mask == 0x3 && mv.src[0].swz == XYZW);
            const bool is_lane0 = (mv.dst.mask == 0x1 && mv.src[0].swz[0] == Ch::X);
            const bool is_lane1 = (mv.dst.mask == 0x2 && mv.src[0].swz[1] == Ch::X);
            if (!is_pair && !is_lane0 && !is_lane1) {
                continue;
            }
            const Reg dreg = mv.dst.reg;
            const uint16_t dp = dreg.n;
            const uint32_t dq = dp / 4;
            const Reg sreg = mv.src[0].reg;
            const bool dst_virt = (dreg.bank == Bank::Virtual);
            if (dst_virt ? touched_q[dq] : (dp / 2 < 64 && touched_out[dp / 2])) {
                continue;
            }
            if (sreg.bank == Bank::Virtual && touched_q[sreg.n / 4]) {
                continue;
            }
            if (dst_virt && sreg.bank == Bank::Virtual && sreg.n == dp && (is_pair || is_lane0)) {
                drop[m] = true;
                touched_q[dq] = true;
                touched_inst[m] = true;
                any = true;
                continue;
            }

            // Pattern A3: back-coalesce whole-quad Sample2D into decl_reg virtual quad dp.
            if (dst_virt && is_pair && (dp & 3u) == 0 &&
                sreg.bank == Bank::Virtual && (sreg.n & 3u) == 0 && !split[sreg.n / 4]) {
                const uint16_t sp = sreg.n;
                const uint32_t sq = sp / 4;
                std::size_t smp_idx = SIZE_MAX;
                for (std::size_t k = m; k-- > 0;) {
                    if (drop[k] || touched_inst[k] || is_bb_barrier(insts[k])) {
                        break;
                    }
                    bool bad = false;
                    const RefList& krefs = get_refs(k);
                    for (const Ref& r : krefs) {
                        if (r.reg->bank == Bank::Virtual && QuadOf(*r.reg) == dq) {
                            bad = true;
                            break;
                        }
                        if (r.reg->bank == Bank::Virtual && QuadOf(*r.reg) == sq && !r.def) {
                            bad = true;
                            break;
                        }
                    }
                    if (bad) {
                        break;
                    }
                    if (insts[k].op == Op::Sample2D && insts[k].dst.mask == 0xf &&
                        insts[k].reg[0].bank == Bank::Virtual && insts[k].reg[0].n == sp) {
                        smp_idx = k;
                        break;
                    }
                    for (const Ref& r : krefs) {
                        if (r.def && r.reg->bank == Bank::Virtual && QuadOf(*r.reg) == sq) {
                            bad = true;
                            break;
                        }
                    }
                    if (bad) {
                        break;
                    }
                }
                if (smp_idx != SIZE_MAX) {
                    // Find matching upper-pair move m1 right after m (within same BB).
                    std::size_t m1 = SIZE_MAX;
                    bool m1_scalar = false;
                    for (std::size_t k = m + 1; k < insts.size(); k++) {
                        if (drop[k] || touched_inst[k] || is_bb_barrier(insts[k])) {
                            break;
                        }
                        const Inst& ik = insts[k];
                        if (ik.op == Op::MoveInternal && ik.pred == Pred::None &&
                            ik.src[0].mod == Mod::None &&
                            ik.dst.reg.bank == Bank::Virtual && ik.dst.reg.n == dp + 2 &&
                            ik.src[0].reg.bank == Bank::Virtual && ik.src[0].reg.n == sp + 2 &&
                            ((ik.dst.mask == 0x3 && ik.src[0].swz == XYZW) ||
                             (ik.dst.mask == 0x1 && ik.src[0].swz[0] == Ch::X))) {
                            m1 = k;
                            m1_scalar = (ik.dst.mask == 0x1);
                            break;
                        }
                        bool bad = false;
                        for (const Ref& r : get_refs(k)) {
                            if (r.reg->bank == Bank::Virtual &&
                                (QuadOf(*r.reg) == dq || QuadOf(*r.reg) == sq)) {
                                bad = true;
                                break;
                            }
                        }
                        if (bad) {
                            break;
                        }
                    }
                    if (m1 != SIZE_MAX && live.Of(m1, sq) == 0 &&
                        (!m1_scalar || !is_lane_live(live, m1, static_cast<uint16_t>(dp + 2), 1))) {
                        insts[smp_idx].reg[0].n = dp;
                        drop[m] = true;
                        drop[m1] = true;
                        for (std::size_t k = smp_idx; k <= m1; k++) {
                            touched_inst[k] = true;
                            cached_refs_valid[k] = 0;
                        }
                        touched_q[dq] = true;
                        touched_q[sq] = true;
                        any = true;
                        continue;
                    }
                }
            }

            // Pattern A2: back-coalesce single-instruction scalar producer into lane 0 or lane 1
            // of a virtual pair (e.g. tex2D coord) or Bank::Output pair (e.g. VS outputs).
            if ((is_lane0 || is_lane1) && sreg.bank == Bank::Virtual && split[sreg.n / 4] &&
                !is_pair_live(live, m, sreg.n) && !is_lane_live(live_in, m, sreg.n, 1)) {
                const uint16_t sp = sreg.n;
                const int dlane = is_lane1 ? 1 : 0;
                std::size_t prod = SIZE_MAX;
                for (std::size_t k = m; k-- > 0;) {
                    if (drop[k] || touched_inst[k] || is_bb_barrier(insts[k])) {
                        break;
                    }
                    if (is_lane_live(live, k, sp, 1) || is_lane_live(live_in, k, sp, 1)) {
                        break;
                    }
                    bool writes_sp = false, reads_sp = false;
                    for (const Ref& r : get_refs(k)) {
                        if (r.reg->bank == Bank::Virtual && (r.reg->n & ~1u) == sp) {
                            if (r.def) writes_sp = true;
                            else reads_sp = true;
                        }
                    }
                    if (writes_sp) {
                        if (!reads_sp && insts[k].pred == Pred::None && !is_pair_live(live_in, k, sp)) {
                            prod = k;
                        }
                        break;
                    }
                    if (reads_sp || touches_target_lane(insts[k], dreg, dlane)) {
                        break;
                    }
                }
                if (prod != SIZE_MAX) {
                    Inst& pinst = insts[prod];
                    bool can = false;
                    bool is_single_reg_dst = false;
                    bool is_vec_pair_dst = false;
                    switch (pinst.op) {
                    case Op::Bitwise:
                    case Op::MadI32:
                    case Op::MadI16:
                    case Op::PackS16:
                    case Op::PackU8:
                    case Op::UnpackInt:
                        if (pinst.reg[0].bank == Bank::Virtual && pinst.reg[0].n == sp) {
                            can = true;
                            is_single_reg_dst = true;
                        }
                        break;
                    case Op::MoveInternal:
                        if (pinst.dst.reg.bank == Bank::Virtual && pinst.dst.reg.n == sp &&
                            pinst.dst.mask == 0x1 &&
                            (dlane == 0 || pinst.src[0].swz[0] <= Ch::Y)) {
                            can = true;
                            is_vec_pair_dst = true;
                        }
                        break;
                    case Op::Vec: {
                        const auto vop = static_cast<VecOp>(pinst.u[0]);
                        if (vop != VecOp::Dsx && vop != VecOp::Dsy && vop != VecOp::Dp &&
                            pinst.dst.reg.bank == Bank::Virtual && pinst.dst.reg.n == sp &&
                            pinst.dst.mask == 0x1 &&
                            (dlane == 0 || pinst.src[1].swz[0] <= Ch::Y)) {
                            can = true;
                            is_vec_pair_dst = true;
                        }
                        break;
                    }
                    case Op::Mad2:
                        if (pinst.dst.reg.bank == Bank::Virtual && pinst.dst.reg.n == sp &&
                            pinst.dst.mask == 0x1 &&
                            (dlane == 0 || (pinst.src[0].swz[0] <= Ch::Y &&
                                            pinst.src[1].swz[0] <= Ch::Y &&
                                            pinst.src[2].swz[0] <= Ch::Y))) {
                            can = true;
                            is_vec_pair_dst = true;
                        }
                        break;
                    case Op::Comp:
                        if (pinst.dst.reg.bank == Bank::Virtual && pinst.dst.reg.n == sp &&
                            pinst.dst.mask == 0x1) {
                            can = true;
                            is_vec_pair_dst = true;
                        }
                        break;
                    default:
                        break;
                    }
                    if (can) {
                        if (is_single_reg_dst) {
                            pinst.reg[0] = Reg{dreg.bank, static_cast<uint16_t>(dp + dlane)};
                        } else if (is_vec_pair_dst) {
                            pinst.dst.reg = dreg;
                            if (dlane == 1) {
                                pinst.dst.mask = 0x2;
                                auto bcast = [](Swizzle& s) {
                                    const Ch c = s[0];
                                    s = {c, c, c, c};
                                };
                                if (pinst.op == Op::MoveInternal) {
                                    bcast(pinst.src[0].swz);
                                } else if (pinst.op == Op::Vec) {
                                    bcast(pinst.src[0].swz);
                                    bcast(pinst.src[1].swz);
                                } else if (pinst.op == Op::Mad2) {
                                    bcast(pinst.src[0].swz);
                                    bcast(pinst.src[1].swz);
                                    bcast(pinst.src[2].swz);
                                }
                            }
                        }
                        for (std::size_t k = prod; k <= m; k++) {
                            touched_inst[k] = true;
                            cached_refs_valid[k] = 0;
                        }
                        drop[m] = true;
                        if (dst_virt) {
                            touched_q[dq] = true;
                        } else if (dp / 2 < 64) {
                            touched_out[dp / 2] = true;
                        }
                        touched_q[sp / 4] = true;
                        any = true;
                        continue;
                    }
                }
            }

            if (is_lane1) {
                continue;
            }
            const bool is_scalar = is_lane0;
            if (is_scalar && (!dst_virt || !split[dq] || is_lane_live(live, m, dp, 1) ||
                              is_lane_live(live_in, m, dp, 1))) {
                continue;
            }

            // Pattern A-inv: `test p2, ...; mov sp, X; p2 mov sp, dp; mov dp, sp`
            // (e.g. `dp = min(dp, X)`). Invert the test when safe (integer or Eq/Ne)
            // and write `p2 mov dp, X` directly, dropping 2 moves.
            if (dst_virt && (is_pair || is_scalar) && m >= 3 &&
                sreg.bank == Bank::Virtual && split[sreg.n / 4] && !is_pair_live(live, m, sreg.n) &&
                (!is_scalar || !is_lane_live(live_in, m, sreg.n, 1))) {
                const uint16_t sp = sreg.n;
                const std::size_t t_idx = m - 3, i0_idx = m - 2, i1_idx = m - 1;
                if (!drop[t_idx] && !drop[i0_idx] && !drop[i1_idx] &&
                    !touched_inst[t_idx] && !touched_inst[i0_idx] && !touched_inst[i1_idx]) {
                    const Inst& it = insts[t_idx];
                    const Inst& i0 = insts[i0_idx];
                    const Inst& i1 = insts[i1_idx];
                    const auto talu = static_cast<TestAlu>(it.ctl);
                    const auto tcond = static_cast<Cond>(it.u[0]);
                    const bool inv_safe =
                        talu == TestAlu::ISub32 || talu == TestAlu::Xor || talu == TestAlu::Or ||
                        tcond == Cond::Eq || tcond == Cond::Ne;
                    const bool i0_ok =
                        i0.op == Op::MoveInternal && i0.pred == Pred::None &&
                        i0.src[0].mod == Mod::None &&
                        i0.dst.reg.bank == Bank::Virtual && i0.dst.reg.n == sp &&
                        i0.dst.mask == mv.dst.mask &&
                        !(i0.src[0].reg.bank == Bank::Virtual && (i0.src[0].reg.n & ~1u) == sp) &&
                        !(is_pair && i0.src[0].reg.bank == Bank::Virtual &&
                          (i0.src[0].reg.n & ~1u) == dp && i0.src[0].swz != XYZW) &&
                        !is_pair_live(live_in, i0_idx, sp);
                    const bool i1_ok =
                        i1.op == Op::MoveInternal && i1.pred == Pred::P2 &&
                        i1.src[0].mod == Mod::None &&
                        i1.dst.reg.bank == Bank::Virtual && i1.dst.reg.n == sp &&
                        i1.dst.mask == mv.dst.mask &&
                        i1.src[0].reg.bank == Bank::Virtual && i1.src[0].reg.n == dp &&
                        ((is_pair && i1.src[0].swz == XYZW) ||
                         (is_scalar && i1.src[0].swz[0] == Ch::X));
                    const bool lanes_ok =
                        !is_scalar ||
                        (!is_lane_live(live, i0_idx, sp, 1) && !is_lane_live(live_in, i0_idx, sp, 1) &&
                         !is_lane_live(live, i1_idx, sp, 1) && !is_lane_live(live_in, i1_idx, sp, 1) &&
                         !is_lane_live(live, i0_idx, dp, 1) && !is_lane_live(live_in, i0_idx, dp, 1));
                    if (it.op == Op::Test && it.pred == Pred::None && it.u[1] == 2 && inv_safe &&
                        i0_ok && i1_ok && lanes_ok) {
                        bool p2_dead = true;
                        for (std::size_t k = m + 1; k < insts.size(); k++) {
                            if (insts[k].pred == Pred::P2) {
                                p2_dead = false;
                                break;
                            }
                            if (is_bb_barrier(insts[k])) {
                                break;
                            }
                            if (insts[k].op == Op::Test && insts[k].pred == Pred::None &&
                                insts[k].u[1] == 2) {
                                break;
                            }
                        }
                        if (p2_dead) {
                            auto inv_cond = [](Cond c) {
                                switch (c) {
                                case Cond::Lt: return Cond::Ge;
                                case Cond::Ge: return Cond::Lt;
                                case Cond::Gt: return Cond::Le;
                                case Cond::Le: return Cond::Gt;
                                case Cond::Eq: return Cond::Ne;
                                default: return Cond::Eq;
                                }
                            };
                            insts[t_idx].u[0] = static_cast<uint8_t>(inv_cond(tcond));
                            insts[i0_idx].dst.reg = Reg::V(dp);
                            insts[i0_idx].pred = Pred::P2;
                            drop[i1_idx] = true;
                            drop[m] = true;
                            touched_inst[t_idx] = touched_inst[i0_idx] = true;
                            touched_inst[i1_idx] = touched_inst[m] = true;
                            cached_refs_valid[t_idx] = cached_refs_valid[i0_idx] = 0;
                            cached_refs_valid[i1_idx] = cached_refs_valid[m] = 0;
                            touched_q[dq] = true;
                            touched_q[sp / 4] = true;
                            any = true;
                            continue;
                        }
                    }
                }
            }

            // Pattern A: back-coalesce virtual pair producer into dp (Virtual or Output),
            // including 2-ins select pairs whose unpredicated init is `mov sp, dp`.
            if (sreg.bank == Bank::Virtual && split[sreg.n / 4] && !is_pair_live(live, m, sreg.n) &&
                (!is_scalar || !is_lane_live(live_in, m, sreg.n, 1))) {
                const uint16_t sp = sreg.n;
                bool ok = false;
                bool drop_init = false;
                std::size_t p_start = m;
                for (std::size_t k = m; k-- > 0;) {
                    if (drop[k] || touched_inst[k] || is_bb_barrier(insts[k])) {
                        break;
                    }
                    if (is_scalar && (is_lane_live(live, k, sp, 1) || is_lane_live(live_in, k, sp, 1) ||
                                      is_lane_live(live, k, dp, 1) || is_lane_live(live_in, k, dp, 1))) {
                        break;
                    }
                    const Inst& ik = insts[k];
                    const bool is_dp_self_init =
                        dst_virt &&
                        ik.op == Op::MoveInternal && ik.pred == Pred::None &&
                        ik.src[0].mod == Mod::None &&
                        ik.dst.reg.bank == Bank::Virtual && ik.dst.reg.n == sp &&
                        ik.src[0].reg.bank == Bank::Virtual && ik.src[0].reg.n == dp &&
                        ((is_pair && ik.dst.mask == 0x3 && ik.src[0].swz == XYZW) ||
                         (is_scalar && ik.dst.mask == 0x1 && ik.src[0].swz[0] == Ch::X)) &&
                        !is_pair_live(live_in, k, sp);
                    if (is_dp_self_init) {
                        p_start = k;
                        ok = true;
                        drop_init = true;
                        break;
                    }
                    if (touches_target_pair(insts[k], dreg)) {
                        break;
                    }
                    bool writes_sp = false;
                    for (const Ref& r : get_refs(k)) {
                        if (r.def && r.reg->bank == Bank::Virtual && (r.reg->n & ~1u) == sp) {
                            writes_sp = true;
                        }
                    }
                    if (writes_sp && !is_pair_live(live_in, k, sp)) {
                        p_start = k;
                        ok = true;
                        break;
                    }
                }
                if (ok) {
                    bool safe = true;
                    for (std::size_t k = p_start; k < m && safe; k++) {
                        for (const Ref& r : get_refs(k)) {
                            if (r.reg->bank == Bank::Virtual && (r.reg->n & ~1u) == sp) {
                                if (r.def && (insts[k].op == Op::Lda32 || insts[k].op == Op::Sample2D)) {
                                    safe = false;
                                }
                                if (!dst_virt && !valid_output_ref(insts[k], r)) {
                                    safe = false;
                                }
                            }
                        }
                    }
                    if (safe) {
                        for (std::size_t k = p_start; k < m; k++) {
                            touched_inst[k] = true;
                            if (drop_init && k == p_start) {
                                drop[k] = true;
                                cached_refs_valid[k] = 0;
                                continue;
                            }
                            for (const Ref& r : get_refs(k)) {
                                if (r.reg->bank == Bank::Virtual && (r.reg->n & ~1u) == sp) {
                                    *r.reg = Reg{dreg.bank, static_cast<uint16_t>(dp + (r.reg->n & 1u))};
                                }
                            }
                            cached_refs_valid[k] = 0;
                        }
                        drop[m] = true;
                        touched_inst[m] = true;
                        cached_refs_valid[m] = 0;
                        if (dst_virt) {
                            touched_q[dq] = true;
                        } else if (dp / 2 < 64) {
                            touched_out[dp / 2] = true;
                        }
                        touched_q[sp / 4] = true;
                        any = true;
                        continue;
                    }
                }
            }

            // Pattern B: forward-coalesce copy into consumer(s) within the same BB.
            if (dst_virt && split[dq] && (sreg.bank == Bank::Virtual || sreg.bank == Bank::Temp ||
                                          sreg.bank == Bank::PrimAttr)) {
                if (!is_pair_live(live, m, dp)) {
                    drop[m] = true;
                    touched_inst[m] = true;
                    touched_q[dq] = true;
                    any = true;
                    continue;
                }
                bool ok = false;
                std::size_t last_use = m;
                for (std::size_t k = m + 1; k < insts.size(); k++) {
                    if (drop[k] || touched_inst[k] || is_bb_barrier(insts[k])) {
                        break;
                    }
                    if (is_scalar && is_lane_live(live, k, dp, 1)) {
                        break;
                    }
                    bool bad = false;
                    bool reads_dp = false;
                    for (const Ref& r : get_refs(k)) {
                        if (r.def && ref_touches_pair(*r.reg, dp)) {
                            bad = true;
                            break;
                        }
                        if (r.def && (sreg.bank == Bank::Virtual ? ref_touches_pair(*r.reg, sreg.n)
                                                                 : ref_touches_reg_pair(*r.reg, sreg))) {
                            bad = true;
                            break;
                        }
                        if (!r.def && r.reg->bank == Bank::Virtual && (r.reg->n & ~1u) == dp) {
                            reads_dp = true;
                        }
                    }
                    if (bad || (reads_dp && !valid_src_bank(insts[k], sreg.bank))) {
                        break;
                    }
                    if (reads_dp) {
                        last_use = k;
                    }
                    if (!is_pair_live(live, k, dp)) {
                        ok = true;
                        break;
                    }
                }
                if (ok) {
                    for (std::size_t k = m + 1; k <= last_use; k++) {
                        touched_inst[k] = true;
                        for (const Ref& r : get_refs(k)) {
                            if (!r.def && r.reg->bank == Bank::Virtual && (r.reg->n & ~1u) == dp) {
                                *r.reg = Reg{sreg.bank, static_cast<uint16_t>(sreg.n + (r.reg->n & 1u))};
                            }
                        }
                        cached_refs_valid[k] = 0;
                    }
                    drop[m] = true;
                    touched_inst[m] = true;
                    cached_refs_valid[m] = 0;
                    touched_q[dq] = true;
                    if (sreg.bank == Bank::Virtual) {
                        touched_q[sreg.n / 4] = true;
                    }
                    any = true;
                    continue;
                }
            }
        }
        if (!any) {
            break;
        }
        std::vector<Inst> kept;
        kept.reserve(insts.size());
        for (std::size_t i = 0; i < insts.size(); i++) {
            if (!drop[i]) {
                kept.push_back(insts[i]);
            }
        }
        insts.swap(kept);
        if (iter == 31) {
            Liveness(true);
        }
    }
}

void Lowering::FoldOutputCopy() {
    // After the registers are placed: the U8 colour's last copy into pa0
    // (FragmentEmitter::U8Output, a SOP2 of ONE x the colour + ZERO) goes, the instruction that
    // made the colour writing pa0 itself and the reads between taking pa0, when nothing between
    // touches pa0 and the colour is read by U8 operations alone.
    if (insts.empty()) {
        return;
    }
    const auto same = [](Reg a, Reg b) { return a.bank == b.bank && a.n == b.n; };
    // A register a reference at r may touch from x's word: x itself, or a pair or quad whose
    // base is below it (they are aligned).
    const auto touches = [](Reg r, Reg x) {
        return r.bank == x.bank && (r.n == x.n || r.n == (x.n & ~1) || r.n == (x.n & ~3));
    };
    const auto u8_op = [](Op op) { return op == Op::Sop2 || op == Op::Sop3 || op == Op::PackU8; };
    SopCtl identity;
    identity.cmod1 = identity.amod1 = true;
    const std::size_t c = insts.size() - 1;
    Inst& copy = insts[c];
    const Reg pa0 = Reg::Pa(0);
    if (copy.op != Op::Sop2 || copy.b[0] || copy.ctl != identity.Pack() ||
        !same(Map(copy.reg[0]), pa0) || !same(Map(copy.reg[1]), Map(copy.xreg[0]))) {
        return;
    }
    const Reg x = Map(copy.reg[1]);
    if (x.bank == Bank::Internal || same(x, pa0)) {
        return;
    }
    RefList refs;
    std::size_t p = c;
    for (std::size_t k = c; k-- > 0 && p == c;) {
        Refs(insts[k], refs);
        for (const Ref& r : refs) {
            if (r.def && touches(Map(*r.reg), x)) {
                p = k;
            }
        }
    }
    // Its maker writes the whole word: a SOP or a pack, into x exactly.
    if (p == c || !u8_op(insts[p].op) || !same(Map(insts[p].reg[0]), x)) {
        return;
    }
    for (std::size_t k = p + 1; k < c; k++) {
        Refs(insts[k], refs);
        for (const Ref& r : refs) {
            const Reg m = Map(*r.reg);
            if (touches(m, pa0) || (touches(m, x) && (r.def || !u8_op(insts[k].op) ||
                                                      !same(m, x)))) {
                return;
            }
        }
    }
    insts[p].reg[0] = pa0;
    for (std::size_t k = p + 1; k < c; k++) {
        Refs(insts[k], refs);
        for (const Ref& r : refs) {
            if (same(Map(*r.reg), x)) {
                *r.reg = pa0;
            }
        }
    }
    insts.pop_back();
}

// A spill instead of a refusal where the program has scratch (Builder::scratch_sa): of the
// quads live at `at`, where the unit that found no register starts, those live furthest on
// go to memory, as many as the registers live there exceed the classes by.
// An operand naming a quad's third register and reading or writing four reaches the next
// quad (PreciseReads, Liveness's split pairs): both are marked. The integer forms and the
// loads' and stores' address, offset and value operands are single registers, which
// PreciseReads takes as four (its default).
void Lowering::MarkReach() {
    reach.assign(quad_count, false);
    RefList refs;
    const auto mark = [&](const Reg& r, unsigned regs) {
        if (!IsVirtual(r) || ((regs << (r.n & 3)) & ~0xfu) == 0) {
            return;
        }
        const uint32_t q = QuadOf(r);
        reach[q] = true;
        if (q + 1 < quad_count) {
            reach[q + 1] = true;
        }
    };
    for (Inst& inst : insts) {
        if (inst.op == Op::ParallelCopy) {
            for (const CopyEntry& ce : par_copies[inst.ctl]) {
                mark(ce.dst, ce.mask);
                mark(ce.src.reg, SwizzleRegs(ce.src, ce.mask));
            }
            continue;
        }
        Refs(inst, refs);
        for (const Ref& r : refs) {
            if (r.def && IsVirtual(*r.reg)) {
                mark(*r.reg, inst.op == Op::Lda32 ? (1u << std::min<unsigned>(inst.u[1], 4)) - 1
                             : inst.op == Op::Sample2D ? inst.dst.mask
                                                       : WriteLanes(inst, Reg{r.reg->bank, 0}));
            }
        }
        if (inst.op == Op::MadI32 || inst.op == Op::MadI16 || inst.op == Op::Lda32 ||
            inst.op == Op::Sta32) {
            continue;
        }
        PreciseReads(inst, refs, [&](const Reg& r, uint8_t regs) { mark(r, regs); });
    }
}

void Lowering::SpillOrFail(const Interval& failing, const std::string& why) {
    if (scratch_sa[0] < 0 || failing.start == SIZE_MAX || failing.start >= insts.size()) {
        Fail(why);
    }
    // The unit found every register taken somewhere in its range, not necessarily at its
    // start: the spills are chosen where most registers are live among its instructions.
    std::size_t at = failing.start;
    {
        const std::size_t n = insts.size();
        std::vector<uint32_t> pressure(n, 0);
        for (uint32_t q = 0; q < quad_count; q++) {
            const Interval& iv = intervals[q];
            for (std::size_t i = iv.start; iv.start != SIZE_MAX && i <= iv.end && i < n; i++) {
                if ((iv.active[i / 64] >> (i % 64) & 1) != 0) {
                    pressure[i] += 4;
                }
            }
        }
        for (std::size_t i = failing.start; i <= failing.end && i < n; i++) {
            if ((failing.active[i / 64] >> (i % 64) & 1) != 0 && pressure[i] > pressure[at]) {
                at = i;
            }
        }
    }
    if (spill_slots >= 127) {
        Fail(why + "; spilled: 127 slots");
    }
    if (spill_limit == UINT32_MAX) {
        MarkReach(); // the first tier spills the program as it is
    }
    std::vector<std::pair<std::size_t, uint32_t>> cand; // (end, quad)
    uint32_t live_regs = 0, room = 0, made = 0, temp_only = 0, kept = 0, reached = 0;
    std::size_t made_from = SIZE_MAX, made_to = 0;
    for (const RegClass& c : classes) {
        if (!c.inputs && (c.bank == Bank::Temp || c.bank == Bank::PrimAttr)) {
            room += c.end - c.first;
        }
    }
    for (uint32_t q = 0; q < quad_count; q++) {
        const Interval& iv = intervals[q];
        if (iv.start != SIZE_MAX && iv.start <= at && iv.end >= at &&
            (iv.active[at / 64] >> (at % 64) & 1) != 0) {
            live_regs += 4;
        }
        if (iv.start == SIZE_MAX || iv.start > at || iv.end < at ||
            (iv.active[at / 64] >> (at % 64) & 1) == 0) {
            continue;
        }
        // live there: why one stays in registers
        if (q >= spill_limit) {
            made++;
            made_from = std::min(made_from, iv.start);
            made_to = std::max<std::size_t>(made_to, iv.end);
        } else if (iv.temp_only) {
            temp_only++;
        } else if (q < no_spill.size() && no_spill[q]) {
            kept++;
        } else if (q < reach.size() && reach[q]) {
            reached++;
        } else {
            cand.emplace_back(iv.end, q);
        }
    }
    if (cand.empty()) {
        // the run around the point with an internal register live before each instruction
        // (where the spills' loads cannot go), and what it is made of
        std::string run;
        {
            const std::size_t n = insts.size();
            std::vector<bool> chained(n, false);
            RefList rr;
            unsigned live = 0;
            for (std::size_t i = n; i-- > 0;) {
                Refs(insts[i], rr);
                unsigned d = 0, u = 0;
                for (const Ref& r : rr) {
                    if (r.reg->bank == Bank::Internal) {
                        (r.def ? d : u) |= 1u << (r.reg->n & 7);
                    }
                }
                live = (live & ~d) | u;
                chained[i] = live != 0;
            }
            std::size_t a = at, b = at;
            while (a > 0 && chained[a - 1]) {
                a--;
            }
            while (b + 1 < n && chained[b + 1]) {
                b++;
            }
            std::map<std::string, unsigned> ops;
            for (std::size_t i = a; i <= b && i < n; i++) {
                ops[OpName(insts[i].op)]++;
            }
            std::vector<std::pair<unsigned, std::string>> top;
            for (const auto& [name, c] : ops) {
                top.emplace_back(c, name);
            }
            std::sort(top.begin(), top.end(), std::greater<>());
            run = "; " + std::string(chained[at] ? "internal run " : "no internal run, near ") +
                  std::to_string(a) + ".." + std::to_string(b) + ":";
            for (std::size_t k = 0; k < top.size() && k < 6; k++) {
                run += " " + std::to_string(top[k].first) + " " + top[k].second;
            }
            run += "; made quads live " + std::to_string(made_from) + ".." +
                   std::to_string(made_to) + "; at: " + Describe(insts[at]);
        }
        Fail(why + "; spilled " + std::to_string(spill_slots) + " slots, none of the quads live there can go: " +
             std::to_string(made) + " made by the spills and passes, " + std::to_string(temp_only) +
             " temporaries only, " + std::to_string(kept) + " spill registers, " +
             std::to_string(reached) + " reached across" + run);
    }
    std::sort(cand.begin(), cand.end(), std::greater<>());
    const uint32_t over = live_regs > room ? (live_regs - room + 3) / 4 : 1;
    const std::size_t k = std::min<std::size_t>({cand.size(), std::max<uint32_t>(over, 1),
                                                  127 - spill_slots});
    SpillRequest r;
    for (std::size_t i = 0; i < k; i++) {
        r.quads.push_back(cand[i].second);
    }
    throw r;
}

// Quad q in scratch slot spill_slots: its accesses' address is 16 x slot + (base - 4). A
// LOCAL load of four from there reads from one word past, the slot's words; a LOCAL store
// adds its offset word's lo16, 4 x (lane + 1) (Encoder::Lda32, docs/sgx
// usse-instructions.md). Stores are fenced so a later load sees them. The first spill puts
// the base pair's preamble after the program's opening phas: (CORENUMBER x 4 + PIPENUMBER) x
// a pipe's bytes + the scratch base, less 4, and 16.
void Lowering::SpillQuad(uint32_t q) {
    if (q < reach.size() && reach[q]) {
        Fail("spill: a quad an operand reaches across");
    }
    const uint32_t slot = spill_slots++;
    no_spill.resize(quad_count, false);
    const auto fresh = [&] {
        const uint32_t n = quad_count++;
        no_spill.resize(quad_count, false);
        no_spill[n] = true;
        return n;
    };
    const auto wait = [&](Builder& b) {
        if (scratch_vertex) {
            b.WdfVertex(0);
        } else {
            b.Wdf(0);
        }
    };
    if (scratch_quad < 0) {
        scratch_quad = static_cast<int>(fresh());
        scratch_addr = static_cast<int>(fresh());
        const Reg bx = Reg::V(static_cast<uint16_t>(4 * scratch_quad)),
                  by = Reg::V(static_cast<uint16_t>(4 * scratch_quad + 1));
        const Reg sa_base = Reg::Sa(static_cast<uint8_t>(scratch_sa[0])),
                  sa_pipe = Reg::Sa(static_cast<uint8_t>(scratch_sa[5]));
        Builder b;
        b.Bitwise(BwOp::Or, by, IOp::R(Reg::C(64 + 17)), IOp::Imm(0), Pred::None);
        b.Bitwise(BwOp::Or, bx, IOp::R(Reg::C(64 + 45)), IOp::Imm(0), Pred::None);
        b.Bitwise(BwOp::Shl, bx, IOp::R(bx), IOp::Imm(2), Pred::None);
        b.Bitwise(BwOp::Or, by, IOp::R(bx), IOp::R(by), Pred::None);
        b.Ima32(bx, by, IOp::R(sa_pipe), IOp::R(sa_base), 0, false, false);
        b.Ima32(bx, by, IOp::R(sa_pipe), IOp::R(bx), 1, false, false);
        b.Ima32(bx, bx, IOp::Imm(1), IOp::Imm(4), 0, true, false);
        b.Bitwise(BwOp::Or, by, IOp::R(Reg::C(0)), IOp::Imm(16), Pred::None);
        // after the program's opening phas (and its nop) or phase start
        std::size_t at = 0;
        if (!insts.empty() && (insts[0].op == Op::Phas || insts[0].op == Op::PhaseStart)) {
            at = insts.size() > 1 && insts[1].op == Op::Nop && !insts[1].sync ? 2 : 1;
        }
        insts.insert(insts.begin() + static_cast<std::ptrdiff_t>(at), b.Insts().begin(),
                     b.Insts().end());
    }
    const Reg bx = Reg::V(static_cast<uint16_t>(4 * scratch_quad)),
              by = Reg::V(static_cast<uint16_t>(4 * scratch_quad + 1));
    const auto off = [&](unsigned lane) {
        return Reg::Sa(static_cast<uint8_t>(scratch_sa[1 + lane]));
    };
    const auto in_q = [&](const Reg& r) { return IsVirtual(r) && QuadOf(r) == q; };
    const std::size_t n = insts.size();
    RefList refs;
    // Internal registers never survive a wait, a load or a branch, so the loads and stores go
    // where none is live: a chain is a run of instructions with one live before each, and
    // the quad lives in one temporary through a chain, loaded at its start when the chain
    // reads it (or writes part of it) and stored at its end.
    std::vector<bool> chained(n, false);
    std::vector<uint8_t> reads_q(n, 0), writes_q(n, 0);
    {
        unsigned live = 0;
        for (std::size_t i = n; i-- > 0;) {
            if (insts[i].op == Op::ParallelCopy) {
                for (const CopyEntry& ce : par_copies[insts[i].ctl]) {
                    if (in_q(ce.dst)) {
                        writes_q[i] |= static_cast<uint8_t>((ce.mask << (ce.dst.n & 3)) & 0xf);
                    }
                    if (in_q(ce.src.reg)) {
                        reads_q[i] = 1;
                    }
                }
                live = 0;
                chained[i] = false;
                continue;
            }
            Refs(insts[i], refs);
            unsigned d = 0, u = 0;
            for (const Ref& r : refs) {
                if (r.reg->bank == Bank::Internal) {
                    (r.def ? d : u) |= 1u << (r.reg->n & 7);
                }
                if (in_q(*r.reg)) {
                    if (r.def) {
                        writes_q[i] |= WriteLanes(insts[i], *r.reg);
                    } else {
                        reads_q[i] = 1;
                    }
                }
            }
            if (writes_q[i] && insts[i].pred != Pred::None) {
                reads_q[i] = 1;
            }
            live = (live & ~d) | u;
            chained[i] = live != 0;
        }
    }
    std::vector<Inst> out;
    std::vector<Inst> after_wait;
    out.reserve(n + n / 4);
    // one temporary for every chain: they never overlap, and the allocator fits the holes
    const uint32_t tq = fresh();
    const Reg ra = Reg::V(static_cast<uint16_t>(4 * scratch_addr));
    uint32_t tc = UINT32_MAX;
    uint8_t written = 0;
    bool async = false;
    const auto store = [&] {
        if (tc != UINT32_MAX && written != 0) {
            Builder b;
            for (unsigned l = 0; l < 4; l++) {
                if ((written >> l & 1) == 0) {
                    continue;
                }
                const Reg o = off(l);
                b.Ima32(ra, by, IOp::Imm(static_cast<uint8_t>(slot)), IOp::R(bx), 0, false, false);
                b.Sta32(ra, 0, Reg::V(static_cast<uint16_t>(4 * tc + l)), 0, 0, Pred::None, &o,
                        true);
            }
            b.Idf(0);
            wait(b);
            std::vector<Inst>& to = async ? after_wait : out;
            to.insert(to.end(), b.Insts().begin(), b.Insts().end());
        }
        tc = UINT32_MAX;
        written = 0;
        async = false;
    };
    for (std::size_t i = 0; i < n; i++) {
        if (!chained[i]) {
            store();
            bool any = false, load = false;
            for (std::size_t j = i; j < n && (j == i || chained[j]); j++) {
                any = any || reads_q[j] || writes_q[j];
                load = load || reads_q[j] || (writes_q[j] && writes_q[j] != 0xf);
            }
            if (any) {
                tc = tq;
            }
            if (load) {
                Builder b;
                const Reg o = off(0);
                b.Ima32(ra, by, IOp::Imm(static_cast<uint8_t>(slot)), IOp::R(bx), 0, false, false);
                b.Lda32(Reg::V(static_cast<uint16_t>(4 * tc)), ra, &o, 0, 4, 0, true, true);
                wait(b);
                out.insert(out.end(), b.Insts().begin(), b.Insts().end());
            }
        }
        Inst inst = insts[i];
        if (reads_q[i] || writes_q[i]) {
            if (inst.op == Op::ParallelCopy) {
                for (CopyEntry& ce : par_copies[inst.ctl]) {
                    if (in_q(ce.dst)) {
                        ce.dst.n = static_cast<uint16_t>(4 * tc + (ce.dst.n & 3));
                    }
                    if (in_q(ce.src.reg)) {
                        ce.src.reg.n = static_cast<uint16_t>(4 * tc + (ce.src.reg.n & 3));
                    }
                }
            } else {
                Refs(inst, refs);
                for (const Ref& r : refs) {
                    if (in_q(*r.reg)) {
                        r.reg->n = static_cast<uint16_t>(4 * tc + (r.reg->n & 3));
                    }
                }
            }
            written |= writes_q[i];
            async = async || (writes_q[i] && (inst.op == Op::Lda32 || inst.op == Op::Sample2D));
        }
        out.push_back(inst);
        if (!after_wait.empty() && (inst.op == Op::Wdf || inst.op == Op::WdfVertex)) {
            out.insert(out.end(), after_wait.begin(), after_wait.end());
            after_wait.clear();
        }
    }
    store();
    if (!after_wait.empty()) {
        Fail("spill: a load's result never waited for");
    }
    insts = std::move(out);
}

void Lowering::Allocate() {
    // Linear scan over the classes in order; a value that fits nowhere in a class moves
    // to the next (the spill). Each class is a set of quads.
    // A slot is a physical quad; it holds every quad whose live positions do not
    // overlap the positions already taken in it.
    const std::size_t words = (insts.size() + 63) / 64;
    struct Slot {
        Reg base;
        std::vector<uint64_t> taken;
        bool reserved = false; ///< an output quad written in place: no spills
    };
    std::vector<std::vector<Slot>> slots(classes.size());
    for (std::size_t c = 0; c < classes.size(); c++) {
        for (uint32_t r = classes[c].first; r + 4 <= classes[c].end; r += 4) {
            Slot slot{Reg{classes[c].bank, static_cast<uint16_t>(r)}, std::vector<uint64_t>(words, 0)};
            if (classes[c].bank == Bank::Output && coalesced_outputs.count(r / 4) != 0) {
                slot.reserved = true;
            }
            slots[c].push_back(slot);
        }
    }
    std::vector<uint32_t> order;
    for (uint32_t q = 0; q < quad_count; q++) {
        if (intervals[q].start != SIZE_MAX) {
            order.push_back(q);
        }
    }
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        return intervals[a].start < intervals[b].start;
    });
    for (const uint32_t q : order) {
        Interval& iv = intervals[q];
        bool placed = false;
        for (std::size_t c = 0; c < classes.size() && !placed; c++) {
            if (iv.end >= classes[c].until || classes[c].inputs) {
                continue;
            }
            if (iv.temp_or_pa && classes[c].bank != Bank::Temp && classes[c].bank != Bank::PrimAttr) {
                continue;
            }
            for (Slot& s : slots[c]) {
                if (s.reserved) {
                    continue;
                }
                bool overlap = false;
                for (std::size_t w = 0; w < words && !overlap; w++) {
                    overlap = (s.taken[w] & iv.active[w]) != 0;
                }
                if (!overlap) {
                    for (std::size_t w = 0; w < words; w++) {
                        s.taken[w] |= iv.active[w];
                    }
                    iv.home = s.base;
                    placed = true;
                    if (c != 0) {
                        spilled++;
                    }
                    break;
                }
            }
        }
        if (!placed) {
            SpillOrFail(iv, "register budget: " + std::to_string(order.size()) + " quads live");
        }
        if (iv.home->bank == Bank::Temp) {
            temp_count = std::max<uint32_t>(temp_count, iv.home->n + 4);
        } else if (iv.home->bank == Bank::PrimAttr) {
            pa_count = std::max<uint32_t>(pa_count, iv.home->n + 4);
        }
    }
}

void Lowering::AllocatePairs() {
    // Linear scan as Allocate, over register pairs and single scalar registers: a whole quad
    // takes two neighbouring free pairs, a two-lane half takes one pair, and a single-lane
    // scalar half whose ops all accept odd/even placement packs into either lane of a pair.
    const std::size_t words = (insts.size() + 63) / 64;
    struct Slot {
        Reg base;
        std::vector<uint64_t> taken[2];
    };
    std::vector<std::vector<Slot>> slots(classes.size());
    // Each primary attribute's first/last reference (precise reads + writes), and each
    // output register's first/last reference so dead inputs and pre-epilogue VS outputs
    // can be reused as scratch without inflating register counts.
    std::array<std::size_t, 128> pa_last;
    std::array<std::size_t, 128> pa_first;
    std::array<std::size_t, 128> o_last;
    std::array<std::size_t, 128> o_first;
    pa_last.fill(SIZE_MAX);
    pa_first.fill(SIZE_MAX);
    o_last.fill(SIZE_MAX);
    o_first.fill(SIZE_MAX);
    {
        RefList refs;
        auto mark_phys = [&](const Reg& r, uint8_t regs, std::size_t i) {
            if (r.bank != Bank::PrimAttr && r.bank != Bank::Output) {
                return;
            }
            auto& fl = (r.bank == Bank::PrimAttr) ? pa_first : o_first;
            auto& ll = (r.bank == Bank::PrimAttr) ? pa_last : o_last;
            for (unsigned k = 0; k < 4 && r.n + k < ll.size(); k++) {
                if ((regs >> k) & 1u) {
                    ll[r.n + k] = i;
                    fl[r.n + k] = std::min(fl[r.n + k], i);
                }
            }
        };
        for (std::size_t i = 0; i < insts.size(); i++) {
            Inst& inst = insts[i];
            if (inst.op == Op::ParallelCopy) {
                for (const CopyEntry& ce : par_copies[inst.ctl]) {
                    if (ce.dst.bank == Bank::PrimAttr || ce.dst.bank == Bank::Output) {
                        mark_phys(ce.dst, ce.mask, i);
                    }
                    if (ce.src.reg.bank == Bank::PrimAttr || ce.src.reg.bank == Bank::Output) {
                        mark_phys(ce.src.reg, SwizzleRegs(ce.src, ce.mask), i);
                    }
                }
                continue;
            }
            Refs(inst, refs);
            for (const Ref& r : refs) {
                if (r.def && (r.reg->bank == Bank::PrimAttr || r.reg->bank == Bank::Output)) {
                    const uint8_t wmask =
                        inst.op == Op::Lda32
                            ? static_cast<uint8_t>((1u << std::min<unsigned>(inst.u[1], 4)) - 1)
                        : inst.op == Op::Sample2D ? inst.dst.mask
                                                  : WriteLanes(inst, Reg{r.reg->bank, 0});
                    mark_phys(*r.reg, wmask, i);
                }
            }
            PreciseReads(inst, refs, [&](const Reg& r, uint8_t regs) { mark_phys(r, regs, i); });
        }
        // A loop reads/writes its inputs/outputs again each round: extend live bounds over loops.
        std::map<int, std::size_t> label_at;
        std::vector<std::pair<std::size_t, std::size_t>> loops; // (top, back branch)
        for (std::size_t i = 0; i < insts.size(); i++) {
            if (insts[i].op == Op::Label) {
                label_at[insts[i].label] = i;
            } else if (insts[i].op == Op::Br) {
                const auto it = label_at.find(insts[i].label);
                if (it != label_at.end()) {
                    loops.emplace_back(it->second, i);
                }
            }
        }
        for (std::size_t k = 0; k < pa_last.size(); k++) {
            for (const auto& [top, back] : loops) {
                if (pa_last[k] != SIZE_MAX && pa_first[k] <= back && pa_last[k] >= top &&
                    pa_last[k] < back) {
                    pa_last[k] = back;
                }
                if (o_first[k] != SIZE_MAX && o_first[k] <= back && o_last[k] >= top &&
                    o_first[k] > top) {
                    o_first[k] = top;
                }
            }
        }
    }
    for (std::size_t c = 0; c < classes.size(); c++) {
        if (classes[c].bank != Bank::Temp && classes[c].bank != Bank::PrimAttr &&
            classes[c].bank != Bank::Output) {
            Fail("pairs: a class of temporaries, primary attributes or outputs only");
        }
        for (uint32_t r = classes[c].first; r + 2 <= classes[c].end; r += 2) {
            Slot slot{Reg{classes[c].bank, static_cast<uint16_t>(r)},
                      {std::vector<uint64_t>(words, 0), std::vector<uint64_t>(words, 0)}};
            if (classes[c].bank == Bank::PrimAttr && classes[c].inputs) {
                for (int lane = 0; lane < 2; lane++) {
                    const std::size_t last = pa_last[r + lane];
                    for (std::size_t i = 0; last != SIZE_MAX && i <= last; i++) {
                        slot.taken[lane][i / 64] |= 1ull << (i % 64);
                    }
                }
            } else if (classes[c].bank == Bank::Output) {
                for (int lane = 0; lane < 2; lane++) {
                    const std::size_t first = o_first[r + lane];
                    for (std::size_t i = first; first != SIZE_MAX && i < insts.size(); i++) {
                        slot.taken[lane][i / 64] |= 1ull << (i % 64);
                    }
                }
            }
            slots[c].push_back(std::move(slot));
        }
    }

    // Identify split halves that only ever touch lane x and only appear in instructions
    // that support odd/even single-register placement (SingleNum or scalar DoubledNum).
    scalar_half.assign(quad_count, {false, false});
    if (!last_phase_alone && live.rows == insts.size() && live.qwords > 0) {
        const uint32_t qwords = live.qwords;
        std::vector<uint64_t> lane1_used[2] = {std::vector<uint64_t>(qwords, 0),
                                               std::vector<uint64_t>(qwords, 0)};
        for (std::size_t i = 0; i < insts.size(); i++) {
            for (uint32_t w = 0; w < qwords; w++) {
                lane1_used[0][w] |= uses.Lane(i, 1)[w] | defs.Lane(i, 1)[w] |
                                    live.Lane(i, 1)[w] | live_in.Lane(i, 1)[w];
                lane1_used[1][w] |= uses.Lane(i, 3)[w] | defs.Lane(i, 3)[w] |
                                    live.Lane(i, 3)[w] | live_in.Lane(i, 3)[w];
            }
        }
        for (uint32_t q = 0; q < quad_count; q++) {
            if (!split[q]) {
                continue;
            }
            for (uint32_t h = 0; h < 2; h++) {
                if (halves[q][h].start != SIZE_MAX &&
                    ((lane1_used[h][q / 64] >> (q % 64)) & 1ull) == 0) {
                    scalar_half[q][h] = true;
                }
            }
        }
        RefList refs;
        for (Inst& inst : insts) {
            Refs(inst, refs);
            for (const Ref& r : refs) {
                if (!IsVirtual(*r.reg)) {
                    continue;
                }
                const uint32_t q = QuadOf(*r.reg);
                const uint32_t h = (r.reg->n & 3u) >> 1;
                if (!scalar_half[q][h]) {
                    continue;
                }
                if ((r.reg->n & 1u) != 0) {
                    scalar_half[q][h] = false;
                    continue;
                }
                bool ok = false;
                switch (inst.op) {
                case Op::Bitwise:
                case Op::MadI32:
                case Op::MadI16:
                case Op::DepthF:
                case Op::Sta32:
                    ok = true;
                    break;
                case Op::Lda32:
                    ok = !r.def;
                    break;
                case Op::Test: {
                    const auto talu = static_cast<TestAlu>(inst.ctl);
                    if (talu == TestAlu::ISub32 || talu == TestAlu::Xor || talu == TestAlu::Or) {
                        ok = true;
                    } else {
                        ok = &inst.src[0].reg == r.reg && &inst.src[1].reg != r.reg &&
                             inst.u[2] == 0 && inst.b[0];
                    }
                    break;
                }
                case Op::PackS16:
                    ok = r.def || inst.u[0] == 0;
                    break;
                case Op::PackU8:
                    ok = r.def;
                    break;
                case Op::UnpackInt:
                    ok = r.def || ((inst.u[1] == 3 || inst.u[1] == 4) && inst.u[0] == 0);
                    break;
                case Op::MoveInternal:
                    if (r.def) {
                        ok = inst.dst.mask == 0x1 && inst.src[0].swz[0] <= Ch::W;
                    } else {
                        ok = (inst.dst.mask & ~0x3u) == 0;
                        for (int l = 0; l < 2 && ok; l++) {
                            if ((inst.dst.mask >> l) & 1) {
                                ok = inst.src[0].swz[l] == Ch::X;
                            }
                        }
                    }
                    break;
                case Op::Vec: {
                    const auto vop = static_cast<VecOp>(inst.u[0]);
                    if (vop == VecOp::Dsx || vop == VecOp::Dsy || vop == VecOp::Dp) {
                        ok = false;
                        break;
                    }
                    if (r.def) {
                        ok = inst.dst.mask == 0x1 && inst.src[1].swz[0] <= Ch::W;
                    } else {
                        const Src& s = (&inst.src[0].reg == r.reg) ? inst.src[0] : inst.src[1];
                        ok = (inst.dst.mask & ~0x3u) == 0;
                        for (int l = 0; l < 2 && ok; l++) {
                            if ((inst.dst.mask >> l) & 1) {
                                ok = s.swz[l] == Ch::X || s.swz[l] > Ch::W;
                            }
                        }
                    }
                    break;
                }
                case Op::Mad2:
                    if (r.def) {
                        ok = inst.dst.mask == 0x1 && inst.src[0].swz[0] <= Ch::Y &&
                             inst.src[1].swz[0] <= Ch::Y && inst.src[2].swz[0] <= Ch::Y;
                    } else {
                        const Src& s = (&inst.src[0].reg == r.reg) ? inst.src[0]
                                       : (&inst.src[1].reg == r.reg) ? inst.src[1]
                                                                     : inst.src[2];
                        ok = (inst.dst.mask & ~0x3u) == 0;
                        for (int l = 0; l < 2 && ok; l++) {
                            if ((inst.dst.mask >> l) & 1) {
                                ok = s.swz[l] == Ch::X;
                            }
                        }
                    }
                    break;
                case Op::Comp:
                    ok = r.def ? (inst.dst.mask == 0x1) : (inst.u[1] == 0);
                    break;
                default:
                    ok = false;
                    break;
                }
                if (!ok) {
                    scalar_half[q][h] = false;
                }
            }
        }
    }

    struct Unit {
        Interval* iv;
        uint32_t regs; // 4 a whole quad, 2 a pair, 1 a scalar
        uint16_t first; // its first virtual register
    };
    std::vector<Unit> units;
    units.reserve(quad_count * 2);
    for (uint32_t q = 0; q < quad_count; q++) {
        if (split[q]) {
            for (uint32_t h = 0; h < 2; h++) {
                if (halves[q][h].start != SIZE_MAX) {
                    units.push_back({&halves[q][h], scalar_half[q][h] ? 1u : 2u,
                                     static_cast<uint16_t>(q * 4 + h * 2)});
                }
            }
        } else if (intervals[q].start != SIZE_MAX) {
            units.push_back({&intervals[q], 4, static_cast<uint16_t>(q * 4)});
        }
    }
    // The units only the temporaries take go first: placed by start alone, the values before
    // them could fill the temporaries while the primary attributes past the inputs had room
    // (dEQP's 2d_array mipmapped mirror reads: their eight levels spilled at 66 live).
    std::stable_sort(units.begin(), units.end(), [](const Unit& a, const Unit& b) {
        if (a.iv->temp_only != b.iv->temp_only) {
            return a.iv->temp_only;
        }
        return a.iv->start < b.iv->start;
    });
    // The pressure: registers live at each instruction, every unit counted (dumpusse's
    // peak_live, against temp_count + pa_count).
    {
        std::vector<uint32_t> live(insts.size(), 0);
        for (const Unit& u : units) {
            for (std::size_t w = 0; w < words; w++) {
                for (uint64_t bits = u.iv->active[w]; bits != 0; bits &= bits - 1) {
                    const std::size_t i = w * 64 + static_cast<std::size_t>(usse_ctz(bits));
                    if (i < live.size()) {
                        live[i] += u.regs;
                    }
                }
            }
        }
        for (std::size_t i = 0; i < live.size(); i++) {
            if (live[i] > peak_live) {
                peak_live = live[i];
                peak_at = static_cast<uint32_t>(i);
            }
        }
        peak_regs.clear();
        static const bool dump = std::getenv("USSE_IR_DUMP") != nullptr;
        if (dump) {
            std::fprintf(stderr, "== peak: %u registers at %u\n", peak_live, peak_at);
        }
        for (const Unit& u : units) {
            if (peak_live != 0 && (u.iv->active[peak_at / 64] >> (peak_at % 64) & 1) != 0) {
                peak_regs.push_back(u.first);
                if (dump) {
                    std::fprintf(stderr, "   v%u: %u registers, %zu to %zu\n", u.first, u.regs,
                                 u.iv->start, u.iv->end);
                }
            }
        }
    }
    const auto free_lane = [&](const Slot& s, int lane, const Interval& iv) {
        for (std::size_t w = 0; w < words; w++) {
            if ((s.taken[lane][w] & iv.active[w]) != 0) {
                return false;
            }
        }
        return true;
    };
    const auto free_pair = [&](const Slot& s, const Interval& iv) {
        for (std::size_t w = 0; w < words; w++) {
            if (((s.taken[0][w] | s.taken[1][w]) & iv.active[w]) != 0) {
                return false;
            }
        }
        return true;
    };
    const auto take_lane = [&](Slot& s, int lane, const Interval& iv) {
        for (std::size_t w = 0; w < words; w++) {
            s.taken[lane][w] |= iv.active[w];
        }
    };
    const auto take_pair = [&](Slot& s, const Interval& iv) {
        for (std::size_t w = 0; w < words; w++) {
            s.taken[0][w] |= iv.active[w];
            s.taken[1][w] |= iv.active[w];
        }
    };

    // Build flat copy-coalescing hints indexed by virtual pair (reg.n / 2).
    const std::size_t num_pairs = quad_count * 2;
    std::vector<std::vector<uint16_t>> hints(num_pairs);
    for (const Inst& inst : insts) {
        const bool pair_mv = inst.dst.mask == 0x3 && inst.src[0].swz == XYZW;
        const bool scalar_mv = inst.dst.mask == 0x1 && inst.src[0].swz[0] == Ch::X;
        if (inst.op == Op::MoveInternal && inst.pred == Pred::None && (pair_mv || scalar_mv) &&
            inst.src[0].mod == Mod::None &&
            inst.dst.reg.bank == Bank::Virtual && inst.src[0].reg.bank == Bank::Virtual &&
            (inst.dst.reg.n & 1) == 0 && (inst.src[0].reg.n & 1) == 0 &&
            inst.dst.reg.n != inst.src[0].reg.n) {
            const uint16_t dp = static_cast<uint16_t>(inst.dst.reg.n >> 1);
            const uint16_t sp = static_cast<uint16_t>(inst.src[0].reg.n >> 1);
            if (dp < num_pairs && sp < num_pairs) {
                hints[dp].push_back(sp);
                hints[sp].push_back(dp);
            }
        }
    }
    std::vector<std::optional<Reg>> placed_home(num_pairs);
    std::vector<std::vector<std::size_t>> last_end(classes.size());
    for (std::size_t c = 0; c < classes.size(); c++) {
        last_end[c].assign(slots[c].size(), 0);
    }
    for (const Unit& u : units) {
        Interval& iv = *u.iv;
        bool placed = false;
        const uint16_t p_idx = static_cast<uint16_t>(u.first >> 1);
        if (u.regs <= 2 && p_idx < num_pairs && !hints[p_idx].empty()) {
            for (const uint16_t partner : hints[p_idx]) {
                if (!placed_home[partner]) {
                    continue;
                }
                const Reg want = *placed_home[partner];
                if (u.regs == 2 && (want.n & 1u) != 0) {
                    continue;
                }
                const uint16_t base_n = static_cast<uint16_t>(want.n & ~1u);
                const int lane = static_cast<int>(want.n & 1u);
                for (std::size_t c = 0; c < classes.size() && !placed; c++) {
                    if (classes[c].bank != want.bank || iv.end >= classes[c].until ||
                        (iv.temp_only && classes[c].bank != Bank::Temp) ||
                        (iv.temp_or_pa && classes[c].bank == Bank::Output)) {
                        continue;
                    }
                    for (Slot& sl : slots[c]) {
                        if (sl.base.n != base_n) {
                            continue;
                        }
                        if (u.regs == 1 ? free_lane(sl, lane, iv) : free_pair(sl, iv)) {
                            if (u.regs == 1) {
                                take_lane(sl, lane, iv);
                                iv.home = want;
                            } else {
                                take_pair(sl, iv);
                                iv.home = sl.base;
                            }
                            placed = true;
                            if (classes[c].bank == Bank::PrimAttr && !classes[c].inputs) {
                                spilled++;
                            }
                            break;
                        }
                    }
                }
                if (placed) {
                    break;
                }
            }
        }
        // Zero-growth cross-class LRU pass across BOTH PrimAttr inputs and already-allocated
        // Temp registers (< temp_count) so chains spread across distinct idle regs instead of
        // piling into pa0 when varyings occupy pa2..pa12 (unblocks Pass 2B dual-issue).
        {
            const int passes = (u.regs == 1) ? 2 : 1;
            for (int pass = 0; pass < passes && !placed; pass++) {
                const bool empty_only = (u.regs == 1 && pass == 0);
                std::size_t best_c = SIZE_MAX, best_k = SIZE_MAX;
                std::size_t best_end = SIZE_MAX;
                for (std::size_t c = 0; c < classes.size(); c++) {
                    if (iv.end >= classes[c].until ||
                        (iv.temp_only && classes[c].bank != Bank::Temp) ||
                        (iv.temp_or_pa && classes[c].bank == Bank::Output)) {
                        continue;
                    }
                    if (!(classes[c].bank == Bank::Temp ||
                          (classes[c].bank == Bank::PrimAttr && classes[c].inputs))) {
                        continue;
                    }
                    const uint32_t cap = classes[c].inputs ? classes[c].end : temp_count;
                    const std::vector<Slot>& ss = slots[c];
                    for (std::size_t k = 0; k < ss.size(); k++) {
                        if (ss[k].base.n + u.regs > cap) {
                            continue;
                        }
                        if (u.regs == 4 && (k + 1 >= ss.size() || ss[k + 1].base.n + 2u > cap)) {
                            continue;
                        }
                        const std::size_t le = (k < last_end[c].size()) ? last_end[c][k] : 0;
                        if (le >= best_end) {
                            continue;
                        }
                        bool ok = false;
                        if (u.regs == 1) {
                            if (empty_only) {
                                ok = free_pair(ss[k], iv);
                            } else {
                                ok = free_lane(ss[k], 0, iv) || free_lane(ss[k], 1, iv);
                            }
                        } else if (u.regs == 2) {
                            ok = free_pair(ss[k], iv);
                        } else {
                            ok = free_pair(ss[k], iv) && free_pair(ss[k + 1], iv);
                        }
                        if (ok) {
                            best_end = le;
                            best_c = c;
                            best_k = k;
                        }
                    }
                }
                if (best_c != SIZE_MAX) {
                    Slot& sl = slots[best_c][best_k];
                    if (u.regs == 1) {
                        const int lane = empty_only ? 0 : (free_lane(sl, 0, iv) ? 0 : 1);
                        take_lane(sl, lane, iv);
                        iv.home = Reg{sl.base.bank, static_cast<uint16_t>(sl.base.n + lane)};
                    } else if (u.regs == 2) {
                        take_pair(sl, iv);
                        iv.home = sl.base;
                    } else {
                        take_pair(sl, iv);
                        take_pair(slots[best_c][best_k + 1], iv);
                        iv.home = sl.base;
                        if (best_k + 1 < last_end[best_c].size()) {
                            last_end[best_c][best_k + 1] = iv.end + 1;
                        }
                    }
                    if (best_k < last_end[best_c].size()) {
                        last_end[best_c][best_k] = iv.end + 1;
                    }
                    placed = true;
                }
            }
        }
        for (std::size_t c = 0; c < classes.size() && !placed; c++) {
            if (iv.end >= classes[c].until || (iv.temp_only && classes[c].bank != Bank::Temp) ||
                (iv.temp_or_pa && classes[c].bank == Bank::Output)) {
                continue;
            }
            std::vector<Slot>& ss = slots[c];
            auto try_slot = [&](std::size_t k) -> bool {
                if (u.regs == 1) {
                    for (int lane = 0; lane < 2; lane++) {
                        if (free_lane(ss[k], lane, iv)) {
                            take_lane(ss[k], lane, iv);
                            iv.home = Reg{ss[k].base.bank,
                                          static_cast<uint16_t>(ss[k].base.n + lane)};
                            return true;
                        }
                    }
                } else if (u.regs == 2) {
                    if (free_pair(ss[k], iv)) {
                        take_pair(ss[k], iv);
                        iv.home = ss[k].base;
                        return true;
                    }
                } else if (k + 1 < ss.size() && free_pair(ss[k], iv) && free_pair(ss[k + 1], iv)) {
                    take_pair(ss[k], iv);
                    take_pair(ss[k + 1], iv);
                    iv.home = ss[k].base;
                    return true;
                }
                return false;
            };
            for (std::size_t k = 0; k < ss.size() && !placed; k++) {
                if (try_slot(k)) {
                    placed = true;
                    if (k < last_end[c].size()) {
                        last_end[c][k] = iv.end + 1;
                    }
                    if (u.regs == 4 && k + 1 < last_end[c].size()) {
                        last_end[c][k + 1] = iv.end + 1;
                    }
                }
            }
            if (placed && classes[c].bank == Bank::PrimAttr && !classes[c].inputs) {
                spilled++;
            }
        }
        if (!placed) {
            SpillOrFail(iv, "register budget: " + std::to_string(peak_live) + " registers live at " +
                 std::to_string(peak_at) + " (" + std::to_string(units.size()) + " units)");
        }
        if (p_idx < num_pairs) {
            placed_home[p_idx] = *iv.home;
            if (u.regs == 4 && static_cast<std::size_t>(p_idx) + 1 < num_pairs) {
                placed_home[p_idx + 1] = Reg{iv.home->bank, static_cast<uint16_t>(iv.home->n + 2)};
            }
        }
        if (iv.home->bank == Bank::Temp) {
            temp_count = std::max<uint32_t>(temp_count, iv.home->n + u.regs);
        } else if (iv.home->bank == Bank::PrimAttr) {
            pa_count = std::max<uint32_t>(pa_count, iv.home->n + u.regs);
        }
    }

    // Materialize scalar virtual halves placed in odd physical registers into their concrete
    // physical registers (rewriting pair-addressed ops to even base + lane 1).
    auto odd_home = [&](Reg r) -> std::optional<Reg> {
        if (!IsVirtual(r)) {
            return std::nullopt;
        }
        const uint32_t q = QuadOf(r);
        const uint32_t h = (r.n & 3u) >> 1;
        if (q < scalar_half.size() && scalar_half[q][h] && halves[q][h].home &&
            (halves[q][h].home->n & 1u) != 0) {
            return halves[q][h].home;
        }
        return std::nullopt;
    };
    const auto bcast_x = [](Swizzle& s) {
        const Ch c = s[0];
        s = {c, c, c, c};
    };
    for (Inst& inst : insts) {
        switch (inst.op) {
        case Op::Bitwise:
            if (auto h = odd_home(inst.reg[0])) inst.reg[0] = *h;
            for (IOp& o : inst.iop) {
                if (!o.imm) {
                    if (auto h = odd_home(o.reg)) o.reg = *h;
                }
            }
            break;
        case Op::MadI32:
            if (auto h = odd_home(inst.reg[0])) inst.reg[0] = *h;
            if (auto h = odd_home(inst.reg[1])) inst.reg[1] = *h;
            if (inst.ctl == 1) {
                for (IOp& o : inst.iop) {
                    if (!o.imm) {
                        if (auto h = odd_home(o.reg)) o.reg = *h;
                    }
                }
            } else {
                if (auto h = odd_home(inst.src[0].reg)) inst.src[0].reg = *h;
                if (inst.b[0]) {
                    if (auto h = odd_home(inst.iop[0].reg)) inst.iop[0].reg = *h;
                }
            }
            break;
        case Op::MadI16:
            if (auto h = odd_home(inst.reg[0])) inst.reg[0] = *h;
            if (auto h = odd_home(inst.reg[1])) inst.reg[1] = *h;
            if (auto h = odd_home(inst.src[0].reg)) inst.src[0].reg = *h;
            if (!inst.iop[0].imm) {
                if (auto h = odd_home(inst.iop[0].reg)) inst.iop[0].reg = *h;
            }
            break;
        case Op::DepthF:
            if (auto h = odd_home(inst.reg[0])) inst.reg[0] = *h;
            break;
        case Op::LoadSaIndexed:
            if (auto h = odd_home(inst.reg[1])) inst.reg[1] = *h;
            break;
        case Op::Lda32:
            if (auto h = odd_home(inst.reg[1])) inst.reg[1] = *h;
            if (inst.b[0]) {
                if (auto h = odd_home(inst.src[0].reg)) inst.src[0].reg = *h;
            }
            break;
        case Op::Sta32:
            if (auto h = odd_home(inst.reg[0])) inst.reg[0] = *h;
            if (auto h = odd_home(inst.reg[1])) inst.reg[1] = *h;
            if (inst.b[0]) {
                if (auto h = odd_home(inst.src[0].reg)) inst.src[0].reg = *h;
            }
            break;
        case Op::PackU8:
            if (auto h = odd_home(inst.reg[0])) inst.reg[0] = *h;
            break;
        case Op::PackS16:
            if (auto h = odd_home(inst.reg[0])) inst.reg[0] = *h;
            if (auto h = odd_home(inst.reg[1])) {
                inst.reg[1] = Reg{h->bank, static_cast<uint16_t>(h->n & ~1u)};
                inst.u[0] = 1;
            }
            break;
        case Op::UnpackInt:
            if (auto h = odd_home(inst.reg[0])) inst.reg[0] = *h;
            if (auto h = odd_home(inst.reg[1])) {
                inst.reg[1] = Reg{h->bank, static_cast<uint16_t>(h->n & ~1u)};
                inst.u[0] = 2;
            }
            break;
        case Op::Test: {
            const auto talu = static_cast<TestAlu>(inst.ctl);
            if (talu == TestAlu::ISub32 || talu == TestAlu::Xor || talu == TestAlu::Or) {
                if (auto h = odd_home(inst.src[0].reg)) inst.src[0].reg = *h;
                if (auto h = odd_home(inst.src[1].reg)) inst.src[1].reg = *h;
            } else if (auto h = odd_home(inst.src[0].reg)) {
                inst.src[0].reg = Reg{h->bank, static_cast<uint16_t>(h->n & ~1u)};
                inst.u[2] = 1;
            }
            break;
        }
        case Op::MoveInternal:
            if (auto h = odd_home(inst.dst.reg)) {
                inst.dst.reg = Reg{h->bank, static_cast<uint16_t>(h->n & ~1u)};
                inst.dst.mask = 0x2;
                bcast_x(inst.src[0].swz);
            }
            if (auto h = odd_home(inst.src[0].reg)) {
                inst.src[0].reg = Reg{h->bank, static_cast<uint16_t>(h->n & ~1u)};
                inst.src[0].swz = YYYY;
            }
            break;
        case Op::Vec:
            if (auto h = odd_home(inst.dst.reg)) {
                inst.dst.reg = Reg{h->bank, static_cast<uint16_t>(h->n & ~1u)};
                inst.dst.mask = 0x2;
                bcast_x(inst.src[0].swz);
                bcast_x(inst.src[1].swz);
            }
            for (int k = 0; k < 2; k++) {
                if (auto h = odd_home(inst.src[k].reg)) {
                    inst.src[k].reg = Reg{h->bank, static_cast<uint16_t>(h->n & ~1u)};
                    for (Ch& ch : inst.src[k].swz) {
                        if (ch == Ch::X) {
                            ch = Ch::Y;
                        }
                    }
                }
            }
            break;
        case Op::Mad2:
            if (auto h = odd_home(inst.dst.reg)) {
                inst.dst.reg = Reg{h->bank, static_cast<uint16_t>(h->n & ~1u)};
                inst.dst.mask = 0x2;
                bcast_x(inst.src[0].swz);
                bcast_x(inst.src[1].swz);
                bcast_x(inst.src[2].swz);
            }
            for (int k = 0; k < 3; k++) {
                if (auto h = odd_home(inst.src[k].reg)) {
                    inst.src[k].reg = Reg{h->bank, static_cast<uint16_t>(h->n & ~1u)};
                    inst.src[k].swz = YYYY;
                }
            }
            break;
        case Op::Comp:
            if (auto h = odd_home(inst.dst.reg)) {
                inst.dst.reg = Reg{h->bank, static_cast<uint16_t>(h->n & ~1u)};
                inst.dst.mask = 0x2;
            }
            if (auto h = odd_home(inst.src[0].reg)) {
                inst.src[0].reg = Reg{h->bank, static_cast<uint16_t>(h->n & ~1u)};
                inst.u[1] = 1;
            }
            break;
        default:
            break;
        }
    }
}

void Lowering::AllocateGraph() {
    // Generalized Iterated Register Coalescing (George-Appel IRC + SRH heterogeneous width
    // squeeze) over 1-, 2-, and 4-register virtual units with exact CFG physical PA/Output
    // dataflow liveness, per-lane copy-aware physical interference, precolored PA/Output
    // affinity, conservative Briggs coalescing, biased coloring, and occupancy-aware packing.
    const std::size_t n = insts.size();
    const std::size_t words = (n + 63) / 64;

    // 1. Discover loops, CFG successors, and exact physical PrimAttr/Output backward liveness.
    std::vector<std::size_t> label_at;
    std::vector<uint8_t> loop_depth(n, 0);
    for (std::size_t i = 0; i < n; i++) {
        if (insts[i].op == Op::Label) {
            const auto lbl = static_cast<std::size_t>(insts[i].label);
            if (lbl >= label_at.size()) {
                label_at.resize(lbl + 1, SIZE_MAX);
            }
            label_at[lbl] = i;
        }
    }
    for (std::size_t i = 0; i < n; i++) {
        if (insts[i].op == Op::Br) {
            const auto lbl = static_cast<std::size_t>(insts[i].label);
            if (lbl < label_at.size() && label_at[lbl] <= i) {
                for (std::size_t k = label_at[lbl]; k <= i; k++) {
                    if (loop_depth[k] < 4) {
                        loop_depth[k]++;
                    }
                }
            }
        }
    }
    const auto successors = [&](std::size_t i, std::size_t out[2]) -> int {
        int count = 0;
        const Inst& inst = insts[i];
        if (inst.op == Op::Br) {
            const auto lbl = static_cast<std::size_t>(inst.label);
            if (lbl >= label_at.size() || label_at[lbl] == SIZE_MAX) {
                Fail("branch to an unbound label");
            }
            out[count++] = label_at[lbl];
            if (inst.pred == Pred::None) {
                return count;
            }
        }
        if (i + 1 < n) {
            out[count++] = i + 1;
        }
        return count;
    };

    using PhysMask = std::array<uint64_t, 2>; // 128 registers per physical bank
    auto pm_set = [](PhysMask& m, uint16_t reg) {
        if (reg < 128u) {
            m[reg >> 6] |= 1ull << (reg & 63u);
        }
    };
    auto pm_test = [](const PhysMask& m, uint16_t reg) -> bool {
        return reg < 128u && ((m[reg >> 6] >> (reg & 63u)) & 1ull) != 0;
    };

    std::vector<PhysMask> pa_uses(n), pa_defs(n), pa_writes(n), pa_live(n), pa_live_in(n);
    std::vector<PhysMask> o_uses(n), o_defs(n), o_writes(n), o_live(n), o_live_in(n);
    PhysMask pa_ever_written{}, o_ever_written{};
    {
        RefList refs;
        for (std::size_t i = 0; i < n; i++) {
            Inst& inst = insts[i];
            if (inst.op == Op::ParallelCopy) {
                for (const CopyEntry& ce : par_copies[inst.ctl]) {
                    if (ce.dst.bank == Bank::PrimAttr || ce.dst.bank == Bank::Output) {
                        auto& d_arr = (ce.dst.bank == Bank::PrimAttr) ? pa_defs[i] : o_defs[i];
                        auto& w_arr = (ce.dst.bank == Bank::PrimAttr) ? pa_writes[i] : o_writes[i];
                        auto& ew = (ce.dst.bank == Bank::PrimAttr) ? pa_ever_written : o_ever_written;
                        for (unsigned k = 0; k < 4; k++) {
                            if ((ce.mask >> k) & 1u) {
                                pm_set(d_arr, static_cast<uint16_t>(ce.dst.n + k));
                                pm_set(w_arr, static_cast<uint16_t>(ce.dst.n + k));
                                pm_set(ew, static_cast<uint16_t>(ce.dst.n + k));
                            }
                        }
                    }
                    if (ce.src.reg.bank == Bank::PrimAttr || ce.src.reg.bank == Bank::Output) {
                        auto& u_arr = (ce.src.reg.bank == Bank::PrimAttr) ? pa_uses[i] : o_uses[i];
                        const uint8_t regs = SwizzleRegs(ce.src, ce.mask);
                        for (unsigned k = 0; k < 4; k++) {
                            if ((regs >> k) & 1u) {
                                pm_set(u_arr, static_cast<uint16_t>(ce.src.reg.n + k));
                            }
                        }
                    }
                }
                continue;
            }
            Refs(inst, refs);
            for (const Ref& r : refs) {
                if (!r.def || (r.reg->bank != Bank::PrimAttr && r.reg->bank != Bank::Output)) {
                    continue;
                }
                const uint8_t wmask =
                    inst.op == Op::Lda32
                        ? static_cast<uint8_t>((1u << std::min<unsigned>(inst.u[1], 4)) - 1)
                    : inst.op == Op::Sample2D ? inst.dst.mask
                    : inst.op == Op::PackF16  ? uint8_t{0x3}
                                              : WriteLanes(inst, Reg{r.reg->bank, 0});
                auto& d_arr = (r.reg->bank == Bank::PrimAttr) ? pa_defs[i] : o_defs[i];
                auto& u_arr = (r.reg->bank == Bank::PrimAttr) ? pa_uses[i] : o_uses[i];
                auto& w_arr = (r.reg->bank == Bank::PrimAttr) ? pa_writes[i] : o_writes[i];
                auto& ew = (r.reg->bank == Bank::PrimAttr) ? pa_ever_written : o_ever_written;
                for (unsigned k = 0; k < 4; k++) {
                    if ((wmask >> k) & 1u) {
                        const uint16_t reg = static_cast<uint16_t>(r.reg->n + k);
                        pm_set(w_arr, reg);
                        pm_set(ew, reg);
                        const bool partial_vec16 =
                            inst.op == Op::Vec16 && inst.u[1] != 0 &&
                            (((inst.u[1] & 0x3u) != 0 && (inst.u[1] & 0x3u) != 0x3u) ||
                             ((inst.u[1] & 0xcu) != 0 && (inst.u[1] & 0xcu) != 0xcu));
                        if (inst.pred == Pred::None && !partial_vec16 &&
                            !(inst.op == Op::PackF16 && inst.dst.mask != 0xf)) {
                            pm_set(d_arr, reg);
                        } else {
                            pm_set(u_arr, reg);
                        }
                    }
                }
            }
            PreciseReads(inst, refs, [&](const Reg& r, uint8_t regs) {
                if (r.bank != Bank::PrimAttr && r.bank != Bank::Output) {
                    return;
                }
                auto& u_arr = (r.bank == Bank::PrimAttr) ? pa_uses[i] : o_uses[i];
                for (unsigned k = 0; k < 4; k++) {
                    if ((regs >> k) & 1u) {
                        pm_set(u_arr, static_cast<uint16_t>(r.n + k));
                    }
                }
            });
        }
        // Backward worklist dataflow for PrimAttr and Output registers.
        std::vector<std::size_t> pred_off(n + 1, 0);
        for (std::size_t i = 0; i < n; i++) {
            std::size_t succ[2];
            const int cnt = successors(i, succ);
            for (int s = 0; s < cnt; s++) {
                pred_off[succ[s] + 1]++;
            }
        }
        for (std::size_t i = 0; i < n; i++) {
            pred_off[i + 1] += pred_off[i];
        }
        std::vector<std::size_t> pred_data(pred_off[n]);
        std::vector<std::size_t> pred_cur = pred_off;
        for (std::size_t i = 0; i < n; i++) {
            std::size_t succ[2];
            const int cnt = successors(i, succ);
            for (int s = 0; s < cnt; s++) {
                pred_data[pred_cur[succ[s]]++] = i;
            }
        }
        std::vector<std::size_t> wl;
        wl.reserve(n);
        std::vector<uint8_t> in_wl(n, 1);
        for (std::size_t i = n; i-- > 0;) {
            wl.push_back(i);
        }
        for (std::size_t head = 0; head < wl.size(); head++) {
            const std::size_t i = wl[head];
            in_wl[i] = 0;
            std::size_t succ[2];
            const int cnt = successors(i, succ);
            PhysMask po_out{}, oo_out{};
            if (cnt == 0) {
                if (!is_fragment) {
                    po_out = pa_ever_written;
                }
                oo_out = o_ever_written;
            } else {
                for (int s = 0; s < cnt; s++) {
                    po_out[0] |= pa_live_in[succ[s]][0];
                    po_out[1] |= pa_live_in[succ[s]][1];
                    oo_out[0] |= o_live_in[succ[s]][0];
                    oo_out[1] |= o_live_in[succ[s]][1];
                }
            }
            bool in_changed = false;
            for (int w = 0; w < 2; w++) {
                pa_live[i][w] = po_out[w];
                const uint64_t pin = pa_uses[i][w] | (po_out[w] & ~pa_defs[i][w]);
                if (pin != pa_live_in[i][w]) {
                    pa_live_in[i][w] = pin;
                    in_changed = true;
                }
                o_live[i][w] = oo_out[w];
                const uint64_t oin = o_uses[i][w] | (oo_out[w] & ~o_defs[i][w]);
                if (oin != o_live_in[i][w]) {
                    o_live_in[i][w] = oin;
                    in_changed = true;
                }
            }
            if (in_changed) {
                for (std::size_t p = pred_off[i]; p < pred_off[i + 1]; p++) {
                    const std::size_t pr = pred_data[p];
                    if (!in_wl[pr]) {
                        in_wl[pr] = 1;
                        wl.push_back(pr);
                    }
                }
            }
        }
    }

    // 2. Flatten physical register classes into indexed pairs & single lanes, with lookup table.
    struct PhysSlot {
        Reg base;
        std::size_t cls = 0;
        bool next_same_class = false;
    };
    std::vector<PhysSlot> pslots;
    std::vector<std::pair<std::size_t, std::size_t>> class_slot_range(classes.size());
    std::array<uint32_t, 128> pa_col, o_col;
    pa_col.fill(UINT32_MAX);
    o_col.fill(UINT32_MAX);
    for (std::size_t c = 0; c < classes.size(); c++) {
        if (classes[c].bank != Bank::Temp && classes[c].bank != Bank::PrimAttr &&
            classes[c].bank != Bank::Output) {
            Fail("graph: a class of temporaries, primary attributes or outputs only");
        }
        const std::size_t begin_s = pslots.size();
        for (uint32_t r = classes[c].first; r + 2 <= classes[c].end; r += 2) {
            const uint32_t col0 = static_cast<uint32_t>(pslots.size() * 2);
            if (classes[c].bank == Bank::PrimAttr && r + 1 < 128u) {
                if (pa_col[r] == UINT32_MAX) pa_col[r] = col0;
                if (pa_col[r + 1] == UINT32_MAX) pa_col[r + 1] = col0 + 1;
            } else if (classes[c].bank == Bank::Output && r + 1 < 128u) {
                if (o_col[r] == UINT32_MAX) o_col[r] = col0;
                if (o_col[r + 1] == UINT32_MAX) o_col[r + 1] = col0 + 1;
            }
            pslots.push_back(PhysSlot{Reg{classes[c].bank, static_cast<uint16_t>(r)},
                                      c,
                                      r + 4 <= classes[c].end});
        }
        class_slot_range[c] = {begin_s, pslots.size()};
    }
    const std::size_t total_pairs = pslots.size();
    const std::size_t total_lanes = total_pairs * 2;
    const std::size_t phys_words = std::max<std::size_t>(1, (total_lanes + 63) / 64);
    auto phys_col_of = [&](Bank b, uint16_t r) -> uint32_t {
        if (r >= 128u) {
            return UINT32_MAX;
        }
        if (b == Bank::PrimAttr) return pa_col[r];
        if (b == Bank::Output) return o_col[r];
        return UINT32_MAX;
    };

    // 3. Identify single-lane halves (only_lane0) and odd-addressable scalars (scalar_half).
    std::vector<std::array<bool, 2>> only_lane0(quad_count, {false, false});
    scalar_half.assign(quad_count, {false, false});
    if (live.rows == n && live.qwords > 0) {
        const uint32_t qwords = live.qwords;
        std::vector<uint64_t> lane1_used[2] = {std::vector<uint64_t>(qwords, 0),
                                               std::vector<uint64_t>(qwords, 0)};
        for (std::size_t i = 0; i < n; i++) {
            for (uint32_t w = 0; w < qwords; w++) {
                lane1_used[0][w] |= uses.Lane(i, 1)[w] | defs.Lane(i, 1)[w] |
                                    live.Lane(i, 1)[w] | live_in.Lane(i, 1)[w];
                lane1_used[1][w] |= uses.Lane(i, 3)[w] | defs.Lane(i, 3)[w] |
                                    live.Lane(i, 3)[w] | live_in.Lane(i, 3)[w];
            }
        }
        for (uint32_t q = 0; q < quad_count; q++) {
            if (!split[q]) {
                continue;
            }
            for (uint32_t h = 0; h < 2; h++) {
                if (halves[q][h].start != SIZE_MAX &&
                    ((lane1_used[h][q >> 6] >> (q & 63u)) & 1ull) == 0) {
                    only_lane0[q][h] = true;
                    if (!last_phase_alone) {
                        scalar_half[q][h] = true;
                    }
                }
            }
        }
        if (!last_phase_alone) {
            RefList refs;
            for (Inst& inst : insts) {
                if (inst.op == Op::ParallelCopy) {
                    for (const CopyEntry& ce : par_copies[inst.ctl]) {
                        if (IsVirtual(ce.dst)) {
                            const uint32_t q = QuadOf(ce.dst);
                            const uint32_t h = (ce.dst.n & 3u) >> 1;
                            if (scalar_half[q][h] &&
                                ((ce.dst.n & 1u) != 0 || ce.mask != 0x1)) {
                                scalar_half[q][h] = false;
                            }
                        }
                        if (IsVirtual(ce.src.reg)) {
                            const uint32_t q = QuadOf(ce.src.reg);
                            const uint32_t h = (ce.src.reg.n & 3u) >> 1;
                            if (scalar_half[q][h]) {
                                bool ok = (ce.src.reg.n & 1u) == 0 && (ce.mask & ~0x3u) == 0;
                                for (int l = 0; l < 2 && ok; l++) {
                                    if ((ce.mask >> l) & 1u) {
                                        ok = ce.src.swz[l] == Ch::X || ce.src.swz[l] > Ch::W;
                                    }
                                }
                                if (!ok) {
                                    scalar_half[q][h] = false;
                                }
                            }
                        }
                    }
                    continue;
                }
                Refs(inst, refs);
                for (const Ref& r : refs) {
                    if (!IsVirtual(*r.reg)) {
                        continue;
                    }
                    const uint32_t q = QuadOf(*r.reg);
                    const uint32_t h = (r.reg->n & 3u) >> 1;
                    if (!scalar_half[q][h]) {
                        continue;
                    }
                    if ((r.reg->n & 1u) != 0) {
                        scalar_half[q][h] = false;
                        continue;
                    }
                    bool ok = false;
                    switch (inst.op) {
                    case Op::Bitwise:
                    case Op::MadI32:
                    case Op::MadI16:
                    case Op::DepthF:
                    case Op::Sta32:
                        ok = true;
                        break;
                    case Op::LoadSaIndexed:
                        ok = !r.def;
                        break;
                    case Op::Lda32:
                        ok = !r.def;
                        break;
                    case Op::Test: {
                        const auto talu = static_cast<TestAlu>(inst.ctl);
                        if (talu == TestAlu::ISub32 || talu == TestAlu::Xor || talu == TestAlu::Or) {
                            ok = true;
                        } else {
                            ok = &inst.src[0].reg == r.reg && &inst.src[1].reg != r.reg &&
                                 inst.u[2] == 0 && inst.b[0];
                        }
                        break;
                    }
                    case Op::PackS16:
                        ok = r.def || inst.u[0] == 0;
                        break;
                    case Op::PackU8:
                        ok = r.def;
                        break;
                    case Op::UnpackInt:
                        ok = r.def || ((inst.u[1] == 3 || inst.u[1] == 4) && inst.u[0] == 0);
                        break;
                    case Op::MoveInternal:
                        if (r.def) {
                            ok = inst.dst.mask == 0x1 && inst.src[0].swz[0] <= Ch::W;
                        } else {
                            ok = (inst.dst.mask & ~0x3u) == 0;
                            for (int l = 0; l < 2 && ok; l++) {
                                if ((inst.dst.mask >> l) & 1) {
                                    ok = inst.src[0].swz[l] == Ch::X;
                                }
                            }
                        }
                        break;
                    case Op::Vec: {
                        const auto vop = static_cast<VecOp>(inst.u[0]);
                        if (vop == VecOp::Dsx || vop == VecOp::Dsy || vop == VecOp::Dp) {
                            ok = false;
                            break;
                        }
                        if (r.def) {
                            ok = inst.dst.mask == 0x1 && inst.src[1].swz[0] <= Ch::W;
                        } else {
                            const Src& s = (&inst.src[0].reg == r.reg) ? inst.src[0] : inst.src[1];
                            ok = (inst.dst.mask & ~0x3u) == 0;
                            for (int l = 0; l < 2 && ok; l++) {
                                if ((inst.dst.mask >> l) & 1) {
                                    ok = s.swz[l] == Ch::X || s.swz[l] > Ch::W;
                                }
                            }
                        }
                        break;
                    }
                    case Op::Mad2:
                        if (r.def) {
                            ok = inst.dst.mask == 0x1 && inst.src[0].swz[0] <= Ch::Y &&
                                 inst.src[1].swz[0] <= Ch::Y && inst.src[2].swz[0] <= Ch::Y;
                        } else {
                            const Src& s = (&inst.src[0].reg == r.reg) ? inst.src[0]
                                           : (&inst.src[1].reg == r.reg) ? inst.src[1]
                                                                         : inst.src[2];
                            ok = (inst.dst.mask & ~0x3u) == 0;
                            for (int l = 0; l < 2 && ok; l++) {
                                if ((inst.dst.mask >> l) & 1) {
                                    ok = s.swz[l] == Ch::X;
                                }
                            }
                        }
                        break;
                    case Op::Comp:
                        ok = r.def ? (inst.dst.mask == 0x1) : (inst.u[1] == 0);
                        break;
                    default:
                        ok = false;
                        break;
                    }
                    if (!ok) {
                        scalar_half[q][h] = false;
                    }
                }
            }
        }
    }

    // 4. Create graph nodes for all active virtual units and record peak live pressure.
    struct Node {
        Interval* iv;
        uint32_t regs;
        uint16_t first;
        bool only_lane0;
        bool temp_only;
        bool temp_or_pa;
        std::size_t end;
        double spill_cost = 0.0;
    };
    std::vector<Node> nodes;
    nodes.reserve(quad_count * 2);
    std::vector<uint32_t> node_of_pair(quad_count * 2, UINT32_MAX);
    for (uint32_t q = 0; q < quad_count; q++) {
        if (split[q]) {
            for (uint32_t h = 0; h < 2; h++) {
                if (halves[q][h].start != SIZE_MAX) {
                    const uint32_t id = static_cast<uint32_t>(nodes.size());
                    node_of_pair[q * 2 + h] = id;
                    nodes.push_back({&halves[q][h], scalar_half[q][h] ? 1u : 2u,
                                     static_cast<uint16_t>(q * 4 + h * 2), only_lane0[q][h],
                                     halves[q][h].temp_only, halves[q][h].temp_or_pa,
                                     halves[q][h].end, 0.0});
                }
            }
        } else if (intervals[q].start != SIZE_MAX) {
            const uint32_t id = static_cast<uint32_t>(nodes.size());
            node_of_pair[q * 2] = id;
            node_of_pair[q * 2 + 1] = id;
            nodes.push_back({&intervals[q], 4u, static_cast<uint16_t>(q * 4), false,
                             intervals[q].temp_only, intervals[q].temp_or_pa,
                             intervals[q].end, 0.0});
        }
    }
    const std::size_t N = nodes.size();
    if (N == 0) {
        return;
    }

    {
        std::vector<uint32_t> press(n, 0);
        for (const Node& nd : nodes) {
            for (std::size_t w = 0; w < words; w++) {
                for (uint64_t bits = nd.iv->active[w]; bits != 0; bits &= bits - 1) {
                    const std::size_t i = w * 64 + static_cast<std::size_t>(usse_ctz(bits));
                    if (i < n) {
                        press[i] += nd.regs;
                    }
                }
            }
        }
        for (std::size_t i = 0; i < n; i++) {
            if (press[i] > peak_live) {
                peak_live = press[i];
                peak_at = static_cast<uint32_t>(i);
            }
        }
        peak_regs.clear();
        static const bool dump = std::getenv("USSE_IR_DUMP") != nullptr;
        if (dump) {
            std::fprintf(stderr, "== peak: %u registers at %u\n", peak_live, peak_at);
        }
        for (const Node& nd : nodes) {
            if (peak_live != 0 && (nd.iv->active[peak_at / 64] >> (peak_at % 64) & 1) != 0) {
                peak_regs.push_back(nd.first);
                if (dump) {
                    std::fprintf(stderr, "   v%u: %u registers, %zu to %zu\n", nd.first, nd.regs,
                                 nd.iv->start, nd.iv->end);
                }
            }
        }
    }

    // 5. Build copy-aware interference graph and loop-weighted move affinity list.
    const std::size_t adj_words = (N + 63) / 64;
    std::vector<uint64_t> adj_bits(N * adj_words, 0);
    std::vector<std::vector<uint32_t>> adj_list(N);
    const auto has_edge = [&](uint32_t u, uint32_t v) -> bool {
        return ((adj_bits[u * adj_words + (v >> 6)] >> (v & 63u)) & 1ull) != 0;
    };
    const auto add_edge = [&](uint32_t u, uint32_t v) {
        if (u == v || has_edge(u, v)) {
            return;
        }
        adj_bits[u * adj_words + (v >> 6)] |= 1ull << (v & 63u);
        adj_bits[v * adj_words + (u >> 6)] |= 1ull << (u & 63u);
        adj_list[u].push_back(v);
        adj_list[v].push_back(u);
    };

    struct MoveEdge {
        uint32_t a, b;
        uint32_t weight;
        bool active = true;
        uint32_t seq = 0;
    };
    std::vector<MoveEdge> moves;
    std::vector<MoveEdge> xwidth_bias;
    // Precolored physical affinity: (virtual node -> list of (phys_col, weight)).
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> phys_bias(N);
    auto add_virt_move = [&](uint32_t du, uint32_t su, uint32_t mw) {
        const uint32_t lo = std::min(du, su);
        const uint32_t hi = std::max(du, su);
        moves.push_back({lo, hi, mw, true, static_cast<uint32_t>(moves.size())});
    };
    auto add_phys_bias = [&](uint32_t u, uint32_t col, uint32_t mw) {
        if (col == UINT32_MAX) {
            return;
        }
        for (auto& [c, w] : phys_bias[u]) {
            if (c == col) {
                w += mw;
                return;
            }
        }
        phys_bias[u].emplace_back(col, mw);
    };

    // 6a. Initialize per-node forbidden physical lane bitmasks with class legality.
    std::vector<uint64_t> phys_bad(N * phys_words, 0);
    auto set_bad = [&](std::size_t u, std::size_t col) {
        phys_bad[u * phys_words + (col >> 6)] |= 1ull << (col & 63u);
    };
    for (std::size_t u = 0; u < N; u++) {
        const Node& nd = nodes[u];
        for (std::size_t p = 0; p < total_pairs; p++) {
            const RegClass& cls = classes[pslots[p].cls];
            const bool cls_ok = nd.end < cls.until &&
                                (!nd.temp_only || cls.bank == Bank::Temp) &&
                                (!nd.temp_or_pa || cls.bank != Bank::Output);
            if (!cls_ok) {
                set_bad(u, 2 * p);
                set_bad(u, 2 * p + 1);
            }
        }
    }

    {
        const uint32_t qwords = live.qwords;
        std::vector<uint32_t> def_nodes, live_out_nodes, use_nodes;
        std::vector<uint32_t> stamp(N, 0);
        uint32_t cur_stamp = 0;

        auto collect_table = [&](const QuadLanesTable& tbl, const QuadLanesTable* mask_tbl,
                                 std::size_t i, std::vector<uint32_t>& out) {
            out.clear();
            cur_stamp++;
            for (uint32_t w = 0; w < qwords; w++) {
                uint64_t l0 = tbl.Lane(i, 0)[w];
                uint64_t l1 = tbl.Lane(i, 1)[w];
                uint64_t l2 = tbl.Lane(i, 2)[w];
                uint64_t l3 = tbl.Lane(i, 3)[w];
                if (mask_tbl) {
                    l0 &= mask_tbl->Lane(i, 0)[w];
                    l1 &= mask_tbl->Lane(i, 1)[w];
                    l2 &= mask_tbl->Lane(i, 2)[w];
                    l3 &= mask_tbl->Lane(i, 3)[w];
                }
                for (uint64_t bits = l0 | l1; bits != 0; bits &= bits - 1) {
                    const uint32_t q = w * 64 + static_cast<uint32_t>(usse_ctz(bits));
                    if (q < quad_count) {
                        const uint32_t nid = node_of_pair[q * 2];
                        if (nid != UINT32_MAX && stamp[nid] != cur_stamp) {
                            stamp[nid] = cur_stamp;
                            out.push_back(nid);
                        }
                    }
                }
                for (uint64_t bits = l2 | l3; bits != 0; bits &= bits - 1) {
                    const uint32_t q = w * 64 + static_cast<uint32_t>(usse_ctz(bits));
                    if (q < quad_count) {
                        const uint32_t nid = node_of_pair[q * 2 + 1];
                        if (nid != UINT32_MAX && stamp[nid] != cur_stamp) {
                            stamp[nid] = cur_stamp;
                            out.push_back(nid);
                        }
                    }
                }
            }
        };

        auto is_safe_inplace = [](const Inst& inst) {
            if (inst.pred != Pred::None) {
                return false;
            }
            switch (inst.op) {
            case Op::MoveInternal:
            case Op::Bitwise:
            case Op::MadI16:
            case Op::MadI32:
            case Op::PackS16:
            case Op::PackF16:
            case Op::PackU8:
            case Op::UnpackInt:
            case Op::Comp:
            case Op::Comp16:
            case Op::Vec16:
            case Op::Mad2:
            case Op::Mad16:
            case Op::ParallelCopy:
                return true;
            case Op::Vec: {
                const auto vop = static_cast<VecOp>(inst.u[0]);
                return vop != VecOp::Dsx && vop != VecOp::Dsy;
            }
            default:
                return false;
            }
        };

        // Mark physical lane conflicts for a virtual node `u` against physical conflict mask `pm`
        // (checking exact per-lane masks so lane 0 does not spuriously conflict with sibling lane 1).
        auto block_phys_for_node = [&](uint32_t u, Bank bank, const PhysMask& pm,
                                       uint8_t active_lanes) {
            if ((pm[0] | pm[1]) == 0 || active_lanes == 0) {
                return;
            }
            const uint32_t regs = nodes[u].regs;
            for (int w = 0; w < 2; w++) {
                for (uint64_t bits = pm[w]; bits != 0; bits &= bits - 1) {
                    const uint16_t pr = static_cast<uint16_t>(w * 64 + usse_ctz(bits));
                    const uint32_t col = phys_col_of(bank, pr);
                    if (col == UINT32_MAX) {
                        continue;
                    }
                    if (regs == 1) {
                        if (active_lanes & 1u) {
                            set_bad(u, col);
                        }
                    } else if (regs == 2) {
                        // A 2-reg pair placed at (col & ~1) puts lane (col & 1) at `col`.
                        if ((active_lanes >> (col & 1u)) & 1u) {
                            set_bad(u, col);
                        }
                    } else {
                        // A 4-reg quad placed at pair `p` puts lane k at `2*p + k`.
                        // If `u` touches lane k, block `col` directly if k == (col & 1), or
                        // block the preceding pair's matching lane if k >= 2.
                        const uint32_t l_mod2 = col & 1u;
                        if ((active_lanes >> l_mod2) & 1u) {
                            set_bad(u, col);
                        }
                        if (((active_lanes >> (2u + l_mod2)) & 1u) && col >= 2u) {
                            const uint32_t p_prev = (col >> 1) - 1u;
                            if (pslots[p_prev].next_same_class &&
                                pslots[p_prev].base.bank == bank) {
                                set_bad(u, col);
                            }
                        }
                    }
                }
            }
        };

        auto node_lanes_in = [&](const QuadLanesTable& tbl, const QuadLanesTable* mask_tbl,
                                 std::size_t i, uint32_t u) -> uint8_t {
            const uint32_t q = nodes[u].first / 4;
            const uint32_t h = (nodes[u].first & 2u) >> 1;
            const uint32_t w = q >> 6;
            const uint32_t b = q & 63u;
            uint8_t m = 0;
            const unsigned l_lo = (nodes[u].regs == 4) ? 0u : (2u * h);
            const unsigned l_hi = (nodes[u].regs == 4) ? 4u : (2u * h + 2u);
            for (unsigned l = l_lo; l < l_hi; l++) {
                uint64_t v = tbl.Lane(i, l)[w];
                if (mask_tbl) {
                    v &= mask_tbl->Lane(i, l)[w];
                }
                if ((v >> b) & 1ull) {
                    m |= static_cast<uint8_t>(1u << (l - l_lo));
                }
            }
            return m;
        };

        for (std::size_t i = 0; i < n; i++) {
            const Inst& inst = insts[i];
            collect_table(writes, nullptr, i, def_nodes);
            collect_table(uses, nullptr, i, use_nodes);
            collect_table(live, &reached_out, i, live_out_nodes);

            const double w_cost = static_cast<double>(1u << std::min<uint8_t>(loop_depth[i], 3u));
            const uint32_t lw = 1u << std::min<uint8_t>(loop_depth[i], 3u);
            for (uint32_t d : def_nodes) {
                nodes[d].spill_cost += w_cost;
            }
            for (uint32_t u : use_nodes) {
                nodes[u].spill_cost += w_cost;
            }

            // Physical-vs-virtual interference at instruction i.
            const bool safe_ip = is_safe_inplace(inst);
            const PhysMask pa_def_or_live{pa_live[i][0] | pa_writes[i][0],
                                          pa_live[i][1] | pa_writes[i][1]};
            const PhysMask o_def_or_live{o_live[i][0] | o_writes[i][0],
                                         o_live[i][1] | o_writes[i][1]};
            const PhysMask pa_def_live_use{
                pa_def_or_live[0] | (!safe_ip ? pa_uses[i][0] : 0ull),
                pa_def_or_live[1] | (!safe_ip ? pa_uses[i][1] : 0ull)};
            const PhysMask o_def_live_use{
                o_def_or_live[0] | (!safe_ip ? o_uses[i][0] : 0ull),
                o_def_or_live[1] | (!safe_ip ? o_uses[i][1] : 0ull)};
            for (uint32_t u : live_out_nodes) {
                const uint8_t m = node_lanes_in(live, &reached_out, i, u);
                block_phys_for_node(u, Bank::PrimAttr, pa_def_or_live, m);
                block_phys_for_node(u, Bank::Output, o_def_or_live, m);
            }
            for (uint32_t d : def_nodes) {
                const uint8_t m = node_lanes_in(writes, nullptr, i, d);
                block_phys_for_node(d, Bank::PrimAttr, pa_def_live_use, m);
                block_phys_for_node(d, Bank::Output, o_def_live_use, m);
            }
            if (!safe_ip) {
                for (uint32_t u : use_nodes) {
                    const uint8_t m = node_lanes_in(uses, nullptr, i, u);
                    block_phys_for_node(u, Bank::PrimAttr, pa_writes[i], m);
                    block_phys_for_node(u, Bank::Output, o_writes[i], m);
                }
            }

            if (inst.op == Op::ParallelCopy) {
                // ParallelCopy: each entry d <- s avoids interfering with its own source s;
                // distinct destinations interfere so they never collide on the same physical reg.
                std::vector<uint32_t> entry_src_of_dst(def_nodes.size(), UINT32_MAX);
                for (const CopyEntry& ce : par_copies[inst.ctl]) {
                    if (!IsVirtual(ce.dst) || (ce.dst.n & 1u) != 0) {
                        continue;
                    }
                    const uint32_t du = node_of_pair[ce.dst.n >> 1];
                    if (du == UINT32_MAX || ce.src.mod != Mod::None) {
                        continue;
                    }
                    if (IsVirtual(ce.src.reg) && (ce.src.reg.n & 1u) == 0) {
                        const uint32_t su = node_of_pair[ce.src.reg.n >> 1];
                        if (su != UINT32_MAX && su != du && nodes[du].regs == nodes[su].regs) {
                            const bool pair_mv = ce.mask == 0x3 && ce.src.swz == XYZW;
                            const bool scalar_mv = ce.mask == 0x1 && ce.src.swz[0] == Ch::X;
                            if ((nodes[du].regs == 2 &&
                                 (pair_mv || (scalar_mv && nodes[du].only_lane0 &&
                                              nodes[su].only_lane0))) ||
                                (nodes[du].regs == 1 && scalar_mv)) {
                                add_virt_move(du, su, nodes[du].regs * lw * 2u);
                                for (std::size_t idx = 0; idx < def_nodes.size(); idx++) {
                                    if (def_nodes[idx] == du) {
                                        entry_src_of_dst[idx] = su;
                                    }
                                }
                            }
                        }
                    } else if (ce.src.reg.bank == Bank::PrimAttr ||
                               ce.src.reg.bank == Bank::Output) {
                        uint32_t pcol = UINT32_MAX;
                        if (nodes[du].regs == 2 && ce.mask == 0x3 && ce.src.swz == XYZW &&
                            (ce.src.reg.n & 1u) == 0) {
                            pcol = phys_col_of(ce.src.reg.bank, ce.src.reg.n);
                        } else if (nodes[du].regs == 1 && ce.mask == 0x1 &&
                                   ce.src.swz[0] <= Ch::Y) {
                            const uint16_t pr = static_cast<uint16_t>(
                                (ce.src.reg.n & ~1u) + (ce.src.swz[0] == Ch::Y ? 1u : 0u));
                            pcol = phys_col_of(ce.src.reg.bank, pr);
                        } else if (nodes[du].regs == 2 && ce.mask == 0x1 &&
                                   ce.src.swz[0] == Ch::X && (ce.src.reg.n & 1u) == 0) {
                            pcol = phys_col_of(ce.src.reg.bank, ce.src.reg.n);
                        } else if (nodes[du].regs == 2 && ce.mask == 0x2 &&
                                   ce.src.swz[1] == Ch::Y && (ce.src.reg.n & 1u) == 0) {
                            pcol = phys_col_of(ce.src.reg.bank, ce.src.reg.n);
                        }
                        if (pcol != UINT32_MAX) {
                            add_phys_bias(du, pcol, nodes[du].regs * lw * 2u);
                        }
                    }
                }
                for (std::size_t idx = 0; idx < def_nodes.size(); idx++) {
                    const uint32_t d = def_nodes[idx];
                    const uint32_t s = entry_src_of_dst[idx];
                    for (uint32_t v : live_out_nodes) {
                        if (v != d && v != s) {
                            add_edge(d, v);
                        }
                    }
                }
                for (std::size_t a = 0; a < def_nodes.size(); a++) {
                    for (std::size_t b = a + 1; b < def_nodes.size(); b++) {
                        add_edge(def_nodes[a], def_nodes[b]);
                    }
                }
                continue;
            }

            // Detect plain same-width virtual-to-virtual or virtual<->physical MoveInternal.
            uint32_t copy_dst = UINT32_MAX, copy_src = UINT32_MAX;
            if (inst.op == Op::MoveInternal && inst.pred == Pred::None && !inst.sync &&
                inst.src[0].mod == Mod::None) {
                const bool pair_mv = inst.dst.mask == 0x3 && inst.src[0].swz == XYZW;
                const bool scalar_mv = inst.dst.mask == 0x1 && inst.src[0].swz[0] == Ch::X;
                if (inst.dst.reg.bank == Bank::Virtual && inst.src[0].reg.bank == Bank::Virtual &&
                    (inst.dst.reg.n & 1u) == 0 && (inst.src[0].reg.n & 1u) == 0) {
                    const uint32_t du = node_of_pair[inst.dst.reg.n >> 1];
                    const uint32_t su = node_of_pair[inst.src[0].reg.n >> 1];
                    if (du != UINT32_MAX && su != UINT32_MAX && du != su) {
                        if (nodes[du].regs == nodes[su].regs) {
                            if ((nodes[du].regs == 2 &&
                                 (pair_mv || (scalar_mv && nodes[du].only_lane0 &&
                                              nodes[su].only_lane0))) ||
                                (nodes[du].regs == 1 && scalar_mv)) {
                                copy_dst = du;
                                copy_src = su;
                            }
                        } else if (scalar_mv &&
                                   ((nodes[du].regs == 2 && nodes[su].regs == 1) ||
                                    (nodes[du].regs == 1 && nodes[su].regs == 2))) {
                            xwidth_bias.push_back({du, su, lw, true});
                        }
                    }
                } else if (inst.dst.reg.bank == Bank::Virtual && (inst.dst.reg.n & 1u) == 0 &&
                           (inst.src[0].reg.bank == Bank::PrimAttr ||
                            inst.src[0].reg.bank == Bank::Output)) {
                    const uint32_t du = node_of_pair[inst.dst.reg.n >> 1];
                    if (du != UINT32_MAX) {
                        uint32_t pcol = UINT32_MAX;
                        if (nodes[du].regs == 2 && pair_mv && (inst.src[0].reg.n & 1u) == 0) {
                            pcol = phys_col_of(inst.src[0].reg.bank, inst.src[0].reg.n);
                        } else if (nodes[du].regs == 1 && inst.dst.mask == 0x1 &&
                                   inst.src[0].swz[0] <= Ch::Y) {
                            const uint16_t pr = static_cast<uint16_t>(
                                (inst.src[0].reg.n & ~1u) +
                                (inst.src[0].swz[0] == Ch::Y ? 1u : 0u));
                            pcol = phys_col_of(inst.src[0].reg.bank, pr);
                        } else if (nodes[du].regs == 2 &&
                                   ((inst.dst.mask == 0x1 && inst.src[0].swz[0] == Ch::X) ||
                                    (inst.dst.mask == 0x2 && inst.src[0].swz[1] == Ch::Y)) &&
                                   (inst.src[0].reg.n & 1u) == 0) {
                            pcol = phys_col_of(inst.src[0].reg.bank, inst.src[0].reg.n);
                        }
                        if (pcol != UINT32_MAX) {
                            add_phys_bias(du, pcol, nodes[du].regs * lw);
                        }
                    }
                } else if ((inst.dst.reg.bank == Bank::PrimAttr ||
                            inst.dst.reg.bank == Bank::Output) &&
                           inst.src[0].reg.bank == Bank::Virtual &&
                           (inst.src[0].reg.n & 1u) == 0) {
                    const uint32_t su = node_of_pair[inst.src[0].reg.n >> 1];
                    if (su != UINT32_MAX) {
                        uint32_t pcol = UINT32_MAX;
                        if (nodes[su].regs == 2 && pair_mv && (inst.dst.reg.n & 1u) == 0) {
                            pcol = phys_col_of(inst.dst.reg.bank, inst.dst.reg.n);
                        } else if (nodes[su].regs == 1 &&
                                   ((inst.dst.mask == 0x1 && inst.src[0].swz[0] == Ch::X) ||
                                    (inst.dst.mask == 0x2 && inst.src[0].swz[1] == Ch::X)) &&
                                   (inst.dst.reg.n & 1u) == 0) {
                            const uint16_t pr = static_cast<uint16_t>(
                                inst.dst.reg.n + (inst.dst.mask == 0x2 ? 1u : 0u));
                            pcol = phys_col_of(inst.dst.reg.bank, pr);
                        }
                        if (pcol != UINT32_MAX) {
                            add_phys_bias(su, pcol, nodes[su].regs * lw);
                        }
                    }
                }
            }

            if (copy_dst != UINT32_MAX) {
                for (uint32_t v : live_out_nodes) {
                    if (v != copy_dst && v != copy_src) {
                        add_edge(copy_dst, v);
                    }
                }
                add_virt_move(copy_dst, copy_src, nodes[copy_dst].regs * lw);
            } else {
                for (uint32_t d : def_nodes) {
                    for (uint32_t v : live_out_nodes) {
                        add_edge(d, v);
                    }
                    if (!safe_ip) {
                        for (uint32_t u : use_nodes) {
                            add_edge(d, u);
                        }
                    }
                }
                for (std::size_t a = 0; a < def_nodes.size(); a++) {
                    for (std::size_t b = a + 1; b < def_nodes.size(); b++) {
                        add_edge(def_nodes[a], def_nodes[b]);
                    }
                }
            }
        }
    }

    // Deduplicate and sum parallel virtual move edges via flat sort (avoids std::map churn),
    // preserving first-seen insertion order via `seq` for deterministic tie-breaking.
    if (moves.size() > 1) {
        std::sort(moves.begin(), moves.end(), [](const MoveEdge& x, const MoveEdge& y) {
            return x.a != y.a ? x.a < y.a : (x.b != y.b ? x.b < y.b : x.seq < y.seq);
        });
        std::size_t out = 0;
        for (std::size_t i = 1; i < moves.size(); i++) {
            if (moves[i].a == moves[out].a && moves[i].b == moves[out].b) {
                moves[out].weight += moves[i].weight;
            } else {
                moves[++out] = moves[i];
            }
        }
        moves.resize(out + 1);
        std::sort(moves.begin(), moves.end(), [](const MoveEdge& x, const MoveEdge& y) {
            return x.seq < y.seq;
        });
    }

    // 6b. Helper for counting available aligned slots in a forbidden bitmask.
    auto avail_slots = [&](uint32_t regs, const uint64_t* bad) -> uint32_t {
        uint32_t count = 0;
        const auto is_bad = [&](std::size_t col) -> bool {
            return ((bad[col >> 6] >> (col & 63u)) & 1ull) != 0;
        };
        if (regs == 1) {
            for (std::size_t col = 0; col < total_lanes; col++) {
                if (!is_bad(col)) {
                    count++;
                }
            }
        } else if (regs == 2) {
            for (std::size_t p = 0; p < total_pairs; p++) {
                if (!is_bad(2 * p) && !is_bad(2 * p + 1)) {
                    count++;
                }
            }
        } else {
            for (std::size_t p = 0; p < total_pairs; p++) {
                if (pslots[p].next_same_class && !is_bad(2 * p) && !is_bad(2 * p + 1) &&
                    !is_bad(2 * p + 2) && !is_bad(2 * p + 3)) {
                    count++;
                }
            }
        }
        return count;
    };

    // 7. Generalized Iterated Register Coalescing (Simplify / Coalesce / Freeze / Spill).
    auto squeeze = [](uint32_t u_regs, uint32_t v_regs) -> uint32_t {
        if (u_regs == 1) {
            return v_regs;
        }
        if (u_regs == 2) {
            return (v_regs + 1u) >> 1;
        }
        return (v_regs == 4) ? 3u : 2u;
    };

    // Prune initially interfering moves and sort remaining moves by descending weight.
    std::vector<MoveEdge> bias_moves;
    std::vector<MoveEdge> work_moves;
    for (const MoveEdge& m : moves) {
        if (!has_edge(m.a, m.b)) {
            work_moves.push_back(m);
            bias_moves.push_back(m);
        }
    }
    std::sort(work_moves.begin(), work_moves.end(),
              [](const MoveEdge& x, const MoveEdge& y) { return x.weight > y.weight; });
    std::sort(bias_moves.begin(), bias_moves.end(),
              [](const MoveEdge& x, const MoveEdge& y) { return x.weight > y.weight; });

    std::vector<uint32_t> alias(N);
    for (std::size_t u = 0; u < N; u++) {
        alias[u] = static_cast<uint32_t>(u);
    }
    auto find_rep = [&](uint32_t u) -> uint32_t {
        while (alias[u] != u) {
            alias[u] = alias[alias[u]];
            u = alias[u];
        }
        return u;
    };

    enum : uint8_t { StActive = 0, StStacked = 1, StCoalesced = 2 };
    std::vector<uint8_t> state(N, StActive);
    std::vector<uint32_t> K(N, 0), wdeg(N, 0), move_cnt(N, 0), move_wt(N, 0);
    for (std::size_t u = 0; u < N; u++) {
        K[u] = avail_slots(nodes[u].regs, &phys_bad[u * phys_words]);
        uint32_t wd = 0;
        for (uint32_t v : adj_list[u]) {
            wd += squeeze(nodes[u].regs, nodes[v].regs);
        }
        wdeg[u] = wd;
    }
    std::vector<std::vector<uint32_t>> node_moves(N);
    for (uint32_t mi = 0; mi < work_moves.size(); mi++) {
        const MoveEdge& m = work_moves[mi];
        move_cnt[m.a]++;
        move_cnt[m.b]++;
        move_wt[m.a] += m.weight;
        move_wt[m.b] += m.weight;
        node_moves[m.a].push_back(mi);
        node_moves[m.b].push_back(mi);
    }

    std::array<std::vector<uint32_t>, 6> simplify_buckets;
    std::vector<uint8_t> in_simplify(N, 0);
    auto try_enqueue_simplify = [&](uint32_t x) {
        if (state[x] == StActive && move_cnt[x] == 0 && wdeg[x] < K[x] && !in_simplify[x]) {
            in_simplify[x] = 1;
            const unsigned b = (nodes[x].temp_only ? 3u : 0u) +
                               (nodes[x].regs <= 1 ? 0u : (nodes[x].regs == 2 ? 1u : 2u));
            simplify_buckets[b].push_back(x);
        }
    };
    for (std::size_t u = 0; u < N; u++) {
        try_enqueue_simplify(static_cast<uint32_t>(u));
    }

    std::vector<uint32_t> select_stack;
    select_stack.reserve(N);
    std::size_t active_count = N;
    std::vector<uint32_t> mark_stamp(N, 0);
    uint32_t cur_mark = 0;
    std::vector<uint32_t> move_stamp(work_moves.size(), 0);
    uint32_t cur_move_mark = 0;
    std::vector<uint64_t> tmp_bad(phys_words);

    auto remove_to_stack = [&](uint32_t u) {
        state[u] = StStacked;
        active_count--;
        select_stack.push_back(u);
        cur_mark++;
        for (uint32_t raw_v : adj_list[u]) {
            const uint32_t v = find_rep(raw_v);
            if (state[v] == StActive && mark_stamp[v] != cur_mark) {
                mark_stamp[v] = cur_mark;
                const uint32_t sq = squeeze(nodes[v].regs, nodes[u].regs);
                wdeg[v] = (wdeg[v] > sq) ? (wdeg[v] - sq) : 0u;
                try_enqueue_simplify(v);
            }
        }
    };

    auto deactivate_node_moves = [&](uint32_t u) {
        for (uint32_t mi : node_moves[u]) {
            MoveEdge& m = work_moves[mi];
            if (!m.active) {
                continue;
            }
            const uint32_t a = find_rep(m.a);
            const uint32_t b = find_rep(m.b);
            if (a == u || b == u) {
                m.active = false;
                if (move_cnt[a] > 0) {
                    move_cnt[a]--;
                    move_wt[a] -= m.weight;
                    if (move_cnt[a] == 0) {
                        try_enqueue_simplify(a);
                    }
                }
                if (b != a && move_cnt[b] > 0) {
                    move_cnt[b]--;
                    move_wt[b] -= m.weight;
                    if (move_cnt[b] == 0) {
                        try_enqueue_simplify(b);
                    }
                }
            }
        }
        node_moves[u].clear();
    };

    while (active_count > 0) {
        // 7a. Simplify: push trivially colorable, non-move-related nodes in O(1) amortized
        // using 6 priority buckets (non-temp_only & narrower nodes first so temp_only & 4-wide
        // quads are popped & colored first in Select).
        bool simplified = false;
        for (;;) {
            uint32_t pick = UINT32_MAX;
            for (unsigned b = 0; b < 6; b++) {
                auto& wl = simplify_buckets[b];
                while (!wl.empty()) {
                    const uint32_t u = wl.back();
                    wl.pop_back();
                    in_simplify[u] = 0;
                    if (state[u] == StActive && move_cnt[u] == 0 && wdeg[u] < K[u]) {
                        pick = u;
                        break;
                    }
                }
                if (pick != UINT32_MAX) {
                    break;
                }
            }
            if (pick == UINT32_MAX) {
                break;
            }
            remove_to_stack(pick);
            simplified = true;
        }
        if (active_count == 0) {
            break;
        }
        if (simplified) {
            continue;
        }

        // 7b. Coalesce: conservative Briggs test on highest-weight active move.
        bool coalesced = false;
        for (MoveEdge& m : work_moves) {
            if (!m.active) {
                continue;
            }
            const uint32_t u = find_rep(m.a);
            const uint32_t v = find_rep(m.b);
            if (u == v || state[u] != StActive || state[v] != StActive || has_edge(u, v)) {
                m.active = false;
                if (state[u] == StActive && move_cnt[u] > 0) {
                    move_cnt[u]--;
                    move_wt[u] -= m.weight;
                    if (move_cnt[u] == 0) {
                        try_enqueue_simplify(u);
                    }
                }
                if (v != u && state[v] == StActive && move_cnt[v] > 0) {
                    move_cnt[v]--;
                    move_wt[v] -= m.weight;
                    if (move_cnt[v] == 0) {
                        try_enqueue_simplify(v);
                    }
                }
                continue;
            }
            // Check physical compatibility & merged slot count.
            for (std::size_t w = 0; w < phys_words; w++) {
                tmp_bad[w] = phys_bad[u * phys_words + w] | phys_bad[v * phys_words + w];
            }
            const uint32_t m_K = avail_slots(nodes[u].regs, tmp_bad.data());
            if (m_K == 0) {
                m.active = false;
                move_cnt[u]--;
                move_wt[u] -= m.weight;
                if (move_cnt[u] == 0) {
                    try_enqueue_simplify(u);
                }
                move_cnt[v]--;
                move_wt[v] -= m.weight;
                if (move_cnt[v] == 0) {
                    try_enqueue_simplify(v);
                }
                continue;
            }
            // Briggs test over union of active neighbors of u and v.
            cur_mark++;
            uint32_t high_sq = 0;
            for (const uint32_t src_n : {u, v}) {
                for (uint32_t raw_w : adj_list[src_n]) {
                    const uint32_t w = find_rep(raw_w);
                    if (w == u || w == v || state[w] != StActive || mark_stamp[w] == cur_mark) {
                        continue;
                    }
                    mark_stamp[w] = cur_mark;
                    // Subtract shared edge if w is adjacent to BOTH u and v.
                    uint32_t eff_wdeg = wdeg[w];
                    if (has_edge(u, w) && has_edge(v, w)) {
                        const uint32_t sq = squeeze(nodes[w].regs, nodes[u].regs);
                        eff_wdeg = (eff_wdeg > sq) ? (eff_wdeg - sq) : 0u;
                    }
                    if (eff_wdeg >= K[w]) {
                        high_sq += squeeze(nodes[u].regs, nodes[w].regs);
                    }
                }
            }
            if (high_sq >= m_K) {
                continue;
            }

            // Perform coalesce: merge v into u.
            m.active = false;
            move_cnt[u]--;
            move_wt[u] -= m.weight;
            move_cnt[v]--;
            move_wt[v] -= m.weight;

            alias[v] = u;
            state[v] = StCoalesced;
            active_count--;
            for (std::size_t w = 0; w < phys_words; w++) {
                phys_bad[u * phys_words + w] = tmp_bad[w];
            }
            K[u] = m_K;
            nodes[u].temp_only = nodes[u].temp_only || nodes[v].temp_only;
            nodes[u].temp_or_pa = nodes[u].temp_or_pa || nodes[v].temp_or_pa;
            nodes[u].end = std::max(nodes[u].end, nodes[v].end);
            nodes[u].spill_cost += nodes[v].spill_cost;

            // Transfer all edges of v to u (both active and stacked for symmetry in Select).
            const std::vector<uint32_t> v_nbrs = adj_list[v];
            cur_mark++;
            for (uint32_t raw_w : v_nbrs) {
                const uint32_t w = find_rep(raw_w);
                if (w == u || w == v || mark_stamp[w] == cur_mark) {
                    continue;
                }
                mark_stamp[w] = cur_mark;
                if (has_edge(u, w)) {
                    if (state[w] == StActive) {
                        const uint32_t sq = squeeze(nodes[w].regs, nodes[v].regs);
                        wdeg[w] = (wdeg[w] > sq) ? (wdeg[w] - sq) : 0u;
                        try_enqueue_simplify(w);
                    }
                } else {
                    add_edge(u, w);
                    if (state[w] == StActive) {
                        wdeg[u] += squeeze(nodes[u].regs, nodes[w].regs);
                    }
                }
            }
            // Merge incident move lists of v into u, pruning self-looping/interfering moves.
            node_moves[u].insert(node_moves[u].end(), node_moves[v].begin(), node_moves[v].end());
            node_moves[v].clear();
            cur_move_mark++;
            move_cnt[u] = 0;
            move_wt[u] = 0;
            std::size_t keep_m = 0;
            for (uint32_t mi : node_moves[u]) {
                if (move_stamp[mi] == cur_move_mark) {
                    continue;
                }
                move_stamp[mi] = cur_move_mark;
                MoveEdge& om = work_moves[mi];
                if (!om.active) {
                    continue;
                }
                const uint32_t oa = find_rep(om.a);
                const uint32_t ob = find_rep(om.b);
                if (oa != u && ob != u) {
                    continue;
                }
                const uint32_t other = (oa == u) ? ob : oa;
                if (other == u || state[other] != StActive || has_edge(u, other)) {
                    om.active = false;
                    if (other != u && state[other] == StActive && move_cnt[other] > 0) {
                        move_cnt[other]--;
                        move_wt[other] -= om.weight;
                        if (move_cnt[other] == 0) {
                            try_enqueue_simplify(other);
                        }
                    }
                } else {
                    node_moves[u][keep_m++] = mi;
                    move_cnt[u]++;
                    move_wt[u] += om.weight;
                }
            }
            node_moves[u].resize(keep_m);
            move_cnt[v] = 0;
            move_wt[v] = 0;
            try_enqueue_simplify(u);
            coalesced = true;
            break;
        }
        if (coalesced) {
            continue;
        }

        // 7c. Freeze: freeze lowest-weight trivially-colorable move-related node.
        uint32_t freeze_pick = UINT32_MAX;
        for (std::size_t u = 0; u < N; u++) {
            if (state[u] != StActive || move_cnt[u] == 0 || wdeg[u] >= K[u]) {
                continue;
            }
            if (freeze_pick == UINT32_MAX || move_wt[u] < move_wt[freeze_pick]) {
                freeze_pick = static_cast<uint32_t>(u);
            }
        }
        if (freeze_pick != UINT32_MAX) {
            deactivate_node_moves(freeze_pick);
            continue;
        }

        // 7d. Potential spill: push lowest spill-cost active node onto select_stack.
        uint32_t spill_pick = UINT32_MAX;
        double best_metric = 1e30;
        for (std::size_t u = 0; u < N; u++) {
            if (state[u] != StActive) {
                continue;
            }
            const uint32_t q = nodes[u].first / 4;
            const bool pinned = (q < no_spill.size() && no_spill[q]);
            const double mult = (nodes[u].temp_only ? 1000.0 : 1.0) * (pinned ? 100.0 : 1.0);
            const double metric =
                (nodes[u].spill_cost * mult) / static_cast<double>(std::max(1u, wdeg[u] * nodes[u].regs));
            if (spill_pick == UINT32_MAX || metric < best_metric) {
                best_metric = metric;
                spill_pick = static_cast<uint32_t>(u);
            }
        }
        deactivate_node_moves(spill_pick);
        remove_to_stack(spill_pick);
    }

    // 8. Select phase: pop LIFO, apply biased coloring + SGX543 occupancy-aware packing.
    std::vector<uint32_t> color(N, UINT32_MAX);
    std::vector<bool> used_lane(total_lanes, false);
    // Group bias_moves and precolored phys_bias by final coalesced representative.
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> rep_bias(N);
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> rep_phys_bias(N);
    for (std::size_t u = 0; u < N; u++) {
        const uint32_t ru = find_rep(static_cast<uint32_t>(u));
        for (const auto& [col, wt] : phys_bias[u]) {
            bool merged = false;
            for (auto& [ec, ew] : rep_phys_bias[ru]) {
                if (ec == col) {
                    ew += wt;
                    merged = true;
                    break;
                }
            }
            if (!merged) {
                rep_phys_bias[ru].emplace_back(col, wt);
            }
        }
    }
    for (auto& v : rep_phys_bias) {
        std::sort(v.begin(), v.end(),
                  [](const auto& x, const auto& y) { return x.second > y.second; });
    }
    for (const MoveEdge& m : bias_moves) {
        const uint32_t ru = find_rep(m.a);
        const uint32_t rv = find_rep(m.b);
        if (ru != rv && !has_edge(ru, rv)) {
            rep_bias[ru].emplace_back(rv, m.weight);
            rep_bias[rv].emplace_back(ru, m.weight);
        }
    }
    for (const MoveEdge& m : xwidth_bias) {
        const uint32_t ru = find_rep(m.a);
        const uint32_t rv = find_rep(m.b);
        if (ru != rv && !has_edge(ru, rv)) {
            rep_bias[ru].emplace_back(rv, m.weight);
            rep_bias[rv].emplace_back(ru, m.weight);
        }
    }
    for (auto& v : rep_bias) {
        std::sort(v.begin(), v.end(),
                  [](const auto& x, const auto& y) { return x.second > y.second; });
    }

    std::vector<uint64_t> bad(phys_words);
    auto is_bad = [&](std::size_t col) -> bool {
        return ((bad[col >> 6] >> (col & 63u)) & 1ull) != 0;
    };
    auto slot_free = [&](std::size_t col, uint32_t regs) -> bool {
        if (col + regs > total_lanes) {
            return false;
        }
        if (regs >= 2 && (col & 1u) != 0) {
            return false;
        }
        if (regs == 4 && !pslots[col >> 1].next_same_class) {
            return false;
        }
        for (uint32_t k = 0; k < regs; k++) {
            if (is_bad(col + k)) {
                return false;
            }
        }
        return true;
    };

    for (std::size_t s = select_stack.size(); s-- > 0;) {
        const uint32_t u = select_stack[s];
        const uint32_t regs = nodes[u].regs;
        std::copy_n(&phys_bad[u * phys_words], phys_words, bad.begin());
        for (uint32_t raw_w : adj_list[u]) {
            const uint32_t w = find_rep(raw_w);
            if (color[w] != UINT32_MAX) {
                for (uint32_t k = 0; k < nodes[w].regs; k++) {
                    const std::size_t col = color[w] + k;
                    bad[col >> 6] |= 1ull << (col & 63u);
                }
            }
        }

        uint32_t chosen = UINT32_MAX;
        // Priority 1a: precolored physical affinity (PrimAttr inputs / VS Outputs).
        for (const auto& [pcol, wt] : rep_phys_bias[u]) {
            (void)wt;
            if (slot_free(pcol, regs)) {
                chosen = pcol;
                break;
            }
        }
        // Priority 1b: biased coloring toward an already-colored virtual move partner.
        for (const auto& [partner, wt] : rep_bias[u]) {
            (void)wt;
            if (chosen != UINT32_MAX) {
                break;
            }
            if (color[partner] != UINT32_MAX && slot_free(color[partner], regs)) {
                chosen = color[partner];
                break;
            }
        }
        // Priority 2: occupancy-aware class scan.
        for (std::size_t c = 0; c < classes.size() && chosen == UINT32_MAX; c++) {
            const auto [sb, se] = class_slot_range[c];
            if (regs == 1) {
                // First try packing into a partially-used pair (sibling lane already used).
                for (std::size_t p = sb; p < se && chosen == UINT32_MAX; p++) {
                    for (int lane = 0; lane < 2; lane++) {
                        const std::size_t col = 2 * p + lane;
                        if (used_lane[col ^ 1] && slot_free(col, 1)) {
                            chosen = static_cast<uint32_t>(col);
                            break;
                        }
                    }
                }
                for (std::size_t p = sb; p < se && chosen == UINT32_MAX; p++) {
                    for (int lane = 0; lane < 2; lane++) {
                        const std::size_t col = 2 * p + lane;
                        if (slot_free(col, 1)) {
                            chosen = static_cast<uint32_t>(col);
                            break;
                        }
                    }
                }
            } else {
                for (std::size_t p = sb; p < se; p++) {
                    const std::size_t col = 2 * p;
                    if (slot_free(col, regs)) {
                        chosen = static_cast<uint32_t>(col);
                        break;
                    }
                }
            }
        }
        if (chosen == UINT32_MAX) {
            SpillOrFail(*nodes[u].iv,
                        "register budget: " + std::to_string(peak_live) + " registers live at " +
                            std::to_string(peak_at) + " (" + std::to_string(N) + " units)");
        }
        color[u] = chosen;
        for (uint32_t k = 0; k < regs; k++) {
            used_lane[chosen + k] = true;
        }
    }

    // 9. Assign concrete homes to all virtual units and update register counts.
    for (std::size_t u = 0; u < N; u++) {
        const uint32_t rep = find_rep(static_cast<uint32_t>(u));
        const uint32_t col = color[rep];
        const PhysSlot& sl = pslots[col >> 1];
        const Reg home{sl.base.bank, static_cast<uint16_t>(sl.base.n + (col & 1u))};
        nodes[u].iv->home = home;
        if (home.bank == Bank::Temp) {
            temp_count = std::max<uint32_t>(temp_count, home.n + nodes[u].regs);
        } else if (home.bank == Bank::PrimAttr) {
            pa_count = std::max<uint32_t>(pa_count, home.n + nodes[u].regs);
            if (!classes[sl.cls].inputs) {
                spilled++;
            }
        }
    }

    // 10. Materialize scalar virtual halves placed in odd physical registers.
    auto odd_home = [&](Reg r) -> std::optional<Reg> {
        if (!IsVirtual(r)) {
            return std::nullopt;
        }
        const uint32_t q = QuadOf(r);
        const uint32_t h = (r.n & 3u) >> 1;
        if (q < scalar_half.size() && scalar_half[q][h] && halves[q][h].home &&
            (halves[q][h].home->n & 1u) != 0) {
            return halves[q][h].home;
        }
        return std::nullopt;
    };
    const auto bcast_x = [](Swizzle& s) {
        const Ch c = s[0];
        s = {c, c, c, c};
    };
    for (Inst& inst : insts) {
        switch (inst.op) {
        case Op::Bitwise:
            if (auto h = odd_home(inst.reg[0])) inst.reg[0] = *h;
            for (IOp& o : inst.iop) {
                if (!o.imm) {
                    if (auto h = odd_home(o.reg)) o.reg = *h;
                }
            }
            break;
        case Op::MadI32:
            if (auto h = odd_home(inst.reg[0])) inst.reg[0] = *h;
            if (auto h = odd_home(inst.reg[1])) inst.reg[1] = *h;
            if (inst.ctl == 1) {
                for (IOp& o : inst.iop) {
                    if (!o.imm) {
                        if (auto h = odd_home(o.reg)) o.reg = *h;
                    }
                }
            } else {
                if (auto h = odd_home(inst.src[0].reg)) inst.src[0].reg = *h;
                if (inst.b[0]) {
                    if (auto h = odd_home(inst.iop[0].reg)) inst.iop[0].reg = *h;
                }
            }
            break;
        case Op::MadI16:
            if (auto h = odd_home(inst.reg[0])) inst.reg[0] = *h;
            if (auto h = odd_home(inst.reg[1])) inst.reg[1] = *h;
            if (auto h = odd_home(inst.src[0].reg)) inst.src[0].reg = *h;
            if (!inst.iop[0].imm) {
                if (auto h = odd_home(inst.iop[0].reg)) inst.iop[0].reg = *h;
            }
            break;
        case Op::DepthF:
            if (auto h = odd_home(inst.reg[0])) inst.reg[0] = *h;
            break;
        case Op::LoadSaIndexed:
            if (auto h = odd_home(inst.reg[1])) inst.reg[1] = *h;
            break;
        case Op::Lda32:
            if (auto h = odd_home(inst.reg[1])) inst.reg[1] = *h;
            if (inst.b[0]) {
                if (auto h = odd_home(inst.src[0].reg)) inst.src[0].reg = *h;
            }
            break;
        case Op::Sta32:
            if (auto h = odd_home(inst.reg[0])) inst.reg[0] = *h;
            if (auto h = odd_home(inst.reg[1])) inst.reg[1] = *h;
            if (inst.b[0]) {
                if (auto h = odd_home(inst.src[0].reg)) inst.src[0].reg = *h;
            }
            break;
        case Op::PackU8:
            if (auto h = odd_home(inst.reg[0])) inst.reg[0] = *h;
            break;
        case Op::PackS16:
            if (auto h = odd_home(inst.reg[0])) inst.reg[0] = *h;
            if (auto h = odd_home(inst.reg[1])) {
                inst.reg[1] = Reg{h->bank, static_cast<uint16_t>(h->n & ~1u)};
                inst.u[0] = 1;
            }
            break;
        case Op::UnpackInt:
            if (auto h = odd_home(inst.reg[0])) inst.reg[0] = *h;
            if (auto h = odd_home(inst.reg[1])) {
                inst.reg[1] = Reg{h->bank, static_cast<uint16_t>(h->n & ~1u)};
                inst.u[0] = 2;
            }
            break;
        case Op::Test: {
            const auto talu = static_cast<TestAlu>(inst.ctl);
            if (talu == TestAlu::ISub32 || talu == TestAlu::Xor || talu == TestAlu::Or) {
                if (auto h = odd_home(inst.src[0].reg)) inst.src[0].reg = *h;
                if (auto h = odd_home(inst.src[1].reg)) inst.src[1].reg = *h;
            } else if (auto h = odd_home(inst.src[0].reg)) {
                inst.src[0].reg = Reg{h->bank, static_cast<uint16_t>(h->n & ~1u)};
                inst.u[2] = 1;
            }
            break;
        }
        case Op::MoveInternal:
            if (auto h = odd_home(inst.dst.reg)) {
                inst.dst.reg = Reg{h->bank, static_cast<uint16_t>(h->n & ~1u)};
                inst.dst.mask = 0x2;
                bcast_x(inst.src[0].swz);
            }
            if (auto h = odd_home(inst.src[0].reg)) {
                inst.src[0].reg = Reg{h->bank, static_cast<uint16_t>(h->n & ~1u)};
                inst.src[0].swz = YYYY;
            }
            break;
        case Op::Vec:
            if (auto h = odd_home(inst.dst.reg)) {
                inst.dst.reg = Reg{h->bank, static_cast<uint16_t>(h->n & ~1u)};
                inst.dst.mask = 0x2;
                bcast_x(inst.src[0].swz);
                bcast_x(inst.src[1].swz);
            }
            for (int k = 0; k < 2; k++) {
                if (auto h = odd_home(inst.src[k].reg)) {
                    inst.src[k].reg = Reg{h->bank, static_cast<uint16_t>(h->n & ~1u)};
                    for (Ch& ch : inst.src[k].swz) {
                        if (ch == Ch::X) {
                            ch = Ch::Y;
                        }
                    }
                }
            }
            break;
        case Op::Mad2:
            if (auto h = odd_home(inst.dst.reg)) {
                inst.dst.reg = Reg{h->bank, static_cast<uint16_t>(h->n & ~1u)};
                inst.dst.mask = 0x2;
                bcast_x(inst.src[0].swz);
                bcast_x(inst.src[1].swz);
                bcast_x(inst.src[2].swz);
            }
            for (int k = 0; k < 3; k++) {
                if (auto h = odd_home(inst.src[k].reg)) {
                    inst.src[k].reg = Reg{h->bank, static_cast<uint16_t>(h->n & ~1u)};
                    inst.src[k].swz = YYYY;
                }
            }
            break;
        case Op::Comp:
            if (auto h = odd_home(inst.dst.reg)) {
                inst.dst.reg = Reg{h->bank, static_cast<uint16_t>(h->n & ~1u)};
                inst.dst.mask = 0x2;
            }
            if (auto h = odd_home(inst.src[0].reg)) {
                inst.src[0].reg = Reg{h->bank, static_cast<uint16_t>(h->n & ~1u)};
                inst.u[1] = 1;
            }
            break;
        default:
            break;
        }
    }
}

void Lowering::LowerParallelCopies() {
    bool has_pc = false;
    for (const Inst& inst : insts) {
        if (inst.op == Op::ParallelCopy) {
            has_pc = true;
            break;
        }
    }
    if (!has_pc) {
        return;
    }

    auto const_bank = [](Ch c) -> uint16_t {
        static const uint16_t bank[] = {0, 2, 4, 12}; // Zero, One, Two, Half
        return bank[static_cast<unsigned>(c) - static_cast<unsigned>(Ch::Zero)];
    };
    auto is_const_ch = [](Ch c) -> bool { return c >= Ch::Zero; };

    struct Transfer {
        Reg d_pair;
        uint8_t mask; // 0x1, 0x2, or 0x3
        Reg s_pair;
        Swizzle swz;
        Mod mod;
        int8_t skip;
    };

    auto reads_lane = [&](const Transfer& t, Bank b, uint16_t r) -> bool {
        if (t.s_pair.bank != b || b == Bank::Const) {
            return false;
        }
        for (int l = 0; l < 2; l++) {
            if (((t.mask >> l) & 1u) == 0) {
                continue;
            }
            const Ch c = t.swz[l];
            if (!is_const_ch(c)) {
                const uint16_t sr = (b == Bank::Internal)
                                        ? static_cast<uint16_t>(t.s_pair.n * 4 + static_cast<uint16_t>(c))
                                        : static_cast<uint16_t>(t.s_pair.n + static_cast<uint16_t>(c));
                if (sr == r) {
                    return true;
                }
            }
        }
        return false;
    };

    auto split_transfer = [](const Transfer& t, Transfer& t0, Transfer& t1) {
        t0 = t;
        t0.mask = 0x1;
        t0.swz = {t.swz[0], t.swz[0], t.swz[0], t.swz[0]};
        t1 = t;
        t1.mask = 0x2;
        t1.swz = {t.swz[1], t.swz[1], t.swz[1], t.swz[1]};
    };

    auto emit_transfer = [&](std::vector<Inst>& out, const Transfer& t) {
        auto push_move = [&](Reg dp, uint8_t m, Reg sp, Swizzle swz, Mod mod) {
            if (mod != Mod::None) {
                Inst v{Op::Vec};
                v.u[0] = static_cast<uint8_t>(VecOp::Mul);
                v.dst = {dp, m};
                v.src[0] = {sp, swz, mod};
                v.src[1] = {Reg::C(2), XXXX, Mod::None};
                v.skip = t.skip;
                out.push_back(v);
                return;
            }
            if (m == 0x1 || m == 0x2) {
                const Ch c = swz[m == 0x1 ? 0 : 1];
                Inst mv{Op::MoveInternal};
                mv.dst = {dp, m};
                if (is_const_ch(c)) {
                    mv.src[0] = {Reg::C(const_bank(c)), XXXX, Mod::None};
                } else {
                    mv.src[0] = {sp, {c, c, c, c}, Mod::None};
                }
                mv.skip = t.skip;
                out.push_back(mv);
                return;
            }
            // m == 0x3
            const Ch c0 = swz[0], c1 = swz[1];
            if (is_const_ch(c0) && is_const_ch(c1)) {
                if (c0 == c1) {
                    Inst mv{Op::MoveInternal};
                    mv.dst = {dp, 0x3};
                    mv.src[0] = {Reg::C(const_bank(c0)), XXXX, Mod::None};
                    mv.skip = t.skip;
                    out.push_back(mv);
                } else {
                    Inst v{Op::Vec};
                    v.u[0] = static_cast<uint8_t>(VecOp::Mul);
                    v.dst = {dp, 0x3};
                    v.src[0] = {Reg::C(0), {c0, c1, c0, c1}, Mod::None};
                    v.src[1] = {Reg::C(2), XXXX, Mod::None};
                    v.skip = t.skip;
                    out.push_back(v);
                }
                return;
            }
            if (!is_const_ch(c0) && !is_const_ch(c1) &&
                ((c0 == Ch::X && c1 == Ch::Y) || (c0 == Ch::X && c1 == Ch::X) ||
                 (c0 == Ch::Y && c1 == Ch::Y))) {
                Inst mv{Op::MoveInternal};
                mv.dst = {dp, 0x3};
                mv.src[0] = {sp, (c0 != c1) ? XYZW : (c0 == Ch::X ? XXXX : YYYY), Mod::None};
                mv.skip = t.skip;
                out.push_back(mv);
                return;
            }
            // Mixed register/const or swapped pair (e.g. .yx): emit two 1-lane moves.
            Inst mv0{Op::MoveInternal};
            mv0.dst = {dp, 0x1};
            mv0.src[0] = is_const_ch(c0) ? Src{Reg::C(const_bank(c0)), XXXX, Mod::None}
                                         : Src{sp, {c0, c0, c0, c0}, Mod::None};
            mv0.skip = t.skip;
            out.push_back(mv0);
            Inst mv1{Op::MoveInternal};
            mv1.dst = {dp, 0x2};
            mv1.src[0] = is_const_ch(c1) ? Src{Reg::C(const_bank(c1)), XXXX, Mod::None}
                                         : Src{sp, {c1, c1, c1, c1}, Mod::None};
            mv1.skip = t.skip;
            out.push_back(mv1);
        };
        push_move(t.d_pair, t.mask, t.s_pair, t.swz, t.mod);
    };

    std::vector<Inst> out;
    out.reserve(insts.size() + 32);
    for (const Inst& inst : insts) {
        if (inst.op != Op::ParallelCopy) {
            out.push_back(inst);
            continue;
        }
        std::vector<Transfer> pending;
        for (const CopyEntry& ce : par_copies[inst.ctl]) {
            Reg d = Map(ce.dst);
            Reg s = Map(ce.src.reg);
            uint8_t m = ce.mask;
            Swizzle swz = ce.src.swz;
            if ((d.n & 1u) != 0) {
                d.n = static_cast<uint16_t>(d.n & ~1u);
                m = 0x2;
                swz = {swz[0], swz[0], swz[0], swz[0]};
            }
            if (s.bank != Bank::Const && s.bank != Bank::Internal && (s.n & 1u) != 0) {
                s.n = static_cast<uint16_t>(s.n & ~1u);
                for (Ch& ch : swz) {
                    if (ch == Ch::X) {
                        ch = Ch::Y;
                    }
                }
            }
            // Trim trivial self-copy lanes.
            if (ce.src.mod == Mod::None && d.bank == s.bank && d.n == s.n) {
                if ((m & 0x1u) != 0 && swz[0] == Ch::X) {
                    m = static_cast<uint8_t>(m & ~0x1u);
                }
                if ((m & 0x2u) != 0 && swz[1] == Ch::Y) {
                    m = static_cast<uint8_t>(m & ~0x2u);
                }
                if (m == 0) {
                    continue;
                }
            }
            // Split any mask == 0x3 transfer that cannot emit as a single atomic 2-lane op
            // (mixed reg/const or swapped .yx) into 1-lane transfers so dependencies and
            // cycles order safely without self-clobber or false lane coupling.
            const bool atomic_pair =
                ce.src.mod != Mod::None ||
                (is_const_ch(swz[0]) && is_const_ch(swz[1])) ||
                (!is_const_ch(swz[0]) && !is_const_ch(swz[1]) &&
                 ((swz[0] == Ch::X && swz[1] == Ch::Y) ||
                  (swz[0] == Ch::X && swz[1] == Ch::X) ||
                  (swz[0] == Ch::Y && swz[1] == Ch::Y)));
            if (m == 0x3 && !atomic_pair) {
                Transfer t0, t1;
                split_transfer({d, m, s, swz, ce.src.mod, inst.skip}, t0, t1);
                pending.push_back(t0);
                pending.push_back(t1);
                continue;
            }
            pending.push_back({d, m, s, swz, ce.src.mod, inst.skip});
        }

        while (!pending.empty()) {
            // 1. Find an unblocked transfer (prefer one reading Bank::Internal to free i0..i2 first).
            std::size_t pick = SIZE_MAX;
            for (std::size_t i = 0; i < pending.size(); i++) {
                const Transfer& t = pending[i];
                bool blocked = false;
                for (std::size_t j = 0; j < pending.size() && !blocked; j++) {
                    if (j == i) {
                        continue;
                    }
                    for (int l = 0; l < 2 && !blocked; l++) {
                        if (((t.mask >> l) & 1u) != 0 &&
                            reads_lane(pending[j], t.d_pair.bank,
                                       static_cast<uint16_t>(t.d_pair.n + l))) {
                            blocked = true;
                        }
                    }
                }
                if (!blocked) {
                    if (pick == SIZE_MAX ||
                        (pending[i].s_pair.bank == Bank::Internal &&
                         pending[pick].s_pair.bank != Bank::Internal)) {
                        pick = i;
                    }
                }
            }
            if (pick != SIZE_MAX) {
                emit_transfer(out, pending[pick]);
                pending.erase(pending.begin() + static_cast<std::ptrdiff_t>(pick));
                continue;
            }

            // 2. Try splitting a 2-lane transfer whose two lanes are not mutually coupled.
            bool did_split = false;
            for (std::size_t i = 0; i < pending.size(); i++) {
                if (pending[i].mask != 0x3) {
                    continue;
                }
                bool b0 = false, b1 = false;
                for (std::size_t j = 0; j < pending.size(); j++) {
                    if (j == i) {
                        continue;
                    }
                    b0 = b0 || reads_lane(pending[j], pending[i].d_pair.bank, pending[i].d_pair.n);
                    b1 = b1 || reads_lane(pending[j], pending[i].d_pair.bank,
                                          static_cast<uint16_t>(pending[i].d_pair.n + 1));
                }
                if (!b0 || !b1) {
                    Transfer t0, t1;
                    split_transfer(pending[i], t0, t1);
                    pending[i] = t0;
                    pending.push_back(t1);
                    did_split = true;
                    break;
                }
            }
            if (did_split) {
                continue;
            }

            // 3. True cycle: pick a transfer (prefer mask == 0x3 to save whole pair in 1 move)
            // and save its overwritten destination lanes into a free internal register i0..i2.
            std::size_t cyc = 0;
            for (std::size_t i = 0; i < pending.size(); i++) {
                if (pending[i].mask == 0x3) {
                    cyc = i;
                    break;
                }
            }
            uint16_t free_i = 3;
            for (uint16_t ir = 0; ir < 3; ir++) {
                bool used_i = false;
                for (const Transfer& o : pending) {
                    if (o.s_pair.bank == Bank::Internal && o.s_pair.n == ir) {
                        used_i = true;
                        break;
                    }
                }
                if (!used_i) {
                    free_i = ir;
                    break;
                }
            }
            if (free_i >= 3) {
                Fail("parallel copy cycle exhausted internal registers");
            }
            const Transfer t = pending[cyc];
            const Reg ireg = Reg::I(free_i);
            Inst save{Op::MoveInternal};
            save.dst = {ireg, t.mask};
            save.src[0] = {t.d_pair, XYZW, Mod::None};
            save.skip = t.skip;
            out.push_back(save);

            // Rewrite every other pending transfer reading t's written lanes to read from ireg.
            for (std::size_t j = 0; j < pending.size(); j++) {
                if (j == cyc) {
                    continue;
                }
                Transfer& o = pending[j];
                if (o.s_pair.bank != t.d_pair.bank || o.s_pair.n != t.d_pair.n) {
                    continue;
                }
                if (o.mask == 0x3 && t.mask != 0x3) {
                    Transfer o0, o1;
                    split_transfer(o, o0, o1);
                    o = o0;
                    pending.push_back(o1);
                }
                Transfer& cur = pending[j];
                bool hits = false;
                for (int l = 0; l < 2; l++) {
                    if (((cur.mask >> l) & 1u) != 0 && !is_const_ch(cur.swz[l]) &&
                        ((t.mask >> static_cast<unsigned>(cur.swz[l])) & 1u) != 0) {
                        hits = true;
                    }
                }
                if (hits) {
                    cur.s_pair = ireg;
                }
            }
            emit_transfer(out, t);
            pending.erase(pending.begin() + static_cast<std::ptrdiff_t>(cyc));
        }
    }
    insts.swap(out);
}

void Lowering::CleanupEmptyBranches() {
    for (int iter = 0; iter < 16; iter++) {
        bool changed = false;

        // 1. Thread consecutive labels (Label L1; Label L2) and jump-to-jump (Label L1; Br L2).
        std::map<int, int> redirect;
        for (std::size_t i = 0; i + 1 < insts.size(); i++) {
            if (insts[i].op == Op::Label && insts[i + 1].op == Op::Label &&
                insts[i].label != insts[i + 1].label) {
                redirect[insts[i].label] = insts[i + 1].label;
            } else if (insts[i].op == Op::Label && insts[i + 1].op == Op::Br &&
                       insts[i + 1].pred == Pred::None && !insts[i + 1].sync &&
                       insts[i].label != insts[i + 1].label) {
                redirect[insts[i].label] = insts[i + 1].label;
            }
        }
        if (!redirect.empty()) {
            for (Inst& inst : insts) {
                if (inst.op == Op::Br) {
                    int target = inst.label;
                    for (int hops = 0; hops < 8; hops++) {
                        auto it = redirect.find(target);
                        if (it == redirect.end() || it->second == target) {
                            break;
                        }
                        target = it->second;
                    }
                    if (target != inst.label) {
                        inst.label = target;
                        changed = true;
                    }
                }
            }
        }

        // 2. Drop branches to the immediately following label, and flip empty-arm
        //    `!p0 br L1; br L2; L1:` -> `p0 br L2; L1:`.
        std::vector<Inst> out;
        out.reserve(insts.size());
        for (std::size_t i = 0; i < insts.size(); i++) {
            const Inst& cur = insts[i];
            if (cur.op == Op::Br && !cur.sync && i + 1 < insts.size() &&
                insts[i + 1].op == Op::Label && insts[i + 1].label == cur.label) {
                changed = true;
                continue;
            }
            if (cur.op == Op::Br && (cur.pred == Pred::NotP0 || cur.pred == Pred::P0) &&
                !cur.sync && i + 2 < insts.size() && insts[i + 1].op == Op::Br &&
                insts[i + 1].pred == Pred::None && insts[i + 2].op == Op::Label &&
                insts[i + 2].label == cur.label) {
                Inst flipped = insts[i + 1];
                flipped.pred = (cur.pred == Pred::NotP0) ? Pred::P0 : Pred::NotP0;
                out.push_back(flipped);
                i++; // skip insts[i + 1]
                changed = true;
                continue;
            }
            out.push_back(cur);
        }
        insts.swap(out);

        // 3. Remove unreferenced labels so newly adjacent branches can collapse next round.
        std::set<int> used_labels;
        for (const Inst& inst : insts) {
            if (inst.op == Op::Br) {
                used_labels.insert(inst.label);
            }
        }
        out.clear();
        for (const Inst& inst : insts) {
            if (inst.op == Op::Label && used_labels.count(inst.label) == 0) {
                changed = true;
                continue;
            }
            out.push_back(inst);
        }
        insts.swap(out);

        if (!changed) {
            break;
        }
    }
}

uint32_t Lowering::PhaseTemps() const {
    std::size_t last = SIZE_MAX;
    for (std::size_t i = 0; i < insts.size(); i++) {
        if (insts[i].op == Op::PhaseStart) {
            last = i;
        }
    }
    if (last == SIZE_MAX) {
        return temp_count;
    }
    // A phase keeps no temporary of the one before: the quads homed in temporaries and
    // live past the boundary are the last phase's own (a quad's number may hold a value of
    // each phase: its live positions, not its hull).
    const auto live_at = [](const Interval& iv, std::size_t i) {
        return i / 64 < iv.active.size() && ((iv.active[i / 64] >> (i % 64)) & 1) != 0;
    };
    uint32_t n = 0;
    // A quad an instruction before the boundary names: one first written after it is live
    // there only by lanes nothing writes (undefined), which the phase need not keep.
    const auto touched_before = [&](uint32_t q) {
        for (std::size_t i = 0; i < last; i++) {
            Inst c = insts[i];
            RefList refs;

            Refs(c, refs);
            for (const Ref& r : refs) {
                if (IsVirtual(*r.reg) && QuadOf(*r.reg) == q) {
                    return true;
                }
            }
        }
        return false;
    };
    const auto take = [&](const Interval& iv, uint32_t regs, uint32_t q) {
        if (!iv.home || iv.home->bank != Bank::Temp || iv.start == SIZE_MAX || iv.end <= last) {
            return;
        }
        if (last_phase_alone && live_at(iv, last) && touched_before(q)) {
            Fail("a temporary carried into the last phase");
        }
        for (std::size_t i = last + 1; i <= iv.end; i++) {
            if (live_at(iv, i)) {
                n = std::max<uint32_t>(n, iv.home->n + regs);
                break;
            }
        }
    };
    for (uint32_t q = 0; q < quad_count; q++) {
        if (q < split.size() && split[q]) {
            const uint32_t r0 = (q < scalar_half.size() && scalar_half[q][0]) ? 1u : 2u;
            const uint32_t r1 = (q < scalar_half.size() && scalar_half[q][1]) ? 1u : 2u;
            take(halves[q][0], r0, q);
            take(halves[q][1], r1, q);
        } else if (q < intervals.size()) {
            take(intervals[q], 4, q);
        }
    }
    return n;
}

Reg Lowering::Map(Reg r) const {
    if (!IsVirtual(r)) {
        return r;
    }
    const uint32_t q = QuadOf(r);
    if (q < split.size() && split[q]) {
        const Interval& h = halves[q][(r.n & 3) >> 1];
        if (!h.home) {
            Fail("virtual register without a home");
        }
        return {h.home->bank, static_cast<uint16_t>(h.home->n + (r.n & 1))};
    }
    const Interval& iv = intervals[q];
    if (!iv.home) {
        Fail("virtual register without a home");
    }
    return {iv.home->bank, static_cast<uint16_t>(iv.home->n + (r.n & 3))};
}

std::vector<bool> Lowering::SkipInvalid() const {
    // Backward from each read with the hardware's own level: the registers its coordinates
    // come from are needed in every instance. An instruction writing a needed register runs in
    // every instance and needs its sources in turn. An unpredicated write ends the need for
    // what it certainly writes: an F32 op's mask (one register a lane), a read's four words, a
    // load's count; internal registers by lane. A read needs four registers from the one
    // named. A predicated write needs the predicate, so every test before it runs in every
    // instance too (predicates are not tracked apart).
    std::vector<bool> skip(insts.size(), true);
    uint64_t needed[8][2]{}; // bank (0..7) x reg/lane (0..127)
    RefList refs;
    bool predicates = false;
    const auto set_regs = [&](const Reg& r, uint8_t mask) {
        const unsigned b = static_cast<unsigned>(r.bank) & 7u;
        const unsigned base = (r.bank == Bank::Internal) ? (4u * r.n) : r.n;
        for (unsigned k = 0; k < 4; k++) {
            if ((mask & (1u << k)) && base + k < 128u) {
                needed[b][(base + k) >> 6] |= 1ull << ((base + k) & 63u);
            }
        }
    };
    const auto clr_regs = [&](const Reg& r, uint8_t mask) {
        const unsigned b = static_cast<unsigned>(r.bank) & 7u;
        const unsigned base = (r.bank == Bank::Internal) ? (4u * r.n) : r.n;
        for (unsigned k = 0; k < 4; k++) {
            if ((mask & (1u << k)) && base + k < 128u) {
                needed[b][(base + k) >> 6] &= ~(1ull << ((base + k) & 63u));
            }
        }
    };
    const auto any_needed = [&](const Reg& r, uint8_t mask) {
        const unsigned b = static_cast<unsigned>(r.bank) & 7u;
        const unsigned base = (r.bank == Bank::Internal) ? (4u * r.n) : r.n;
        for (unsigned k = 0; k < 4; k++) {
            if ((mask & (1u << k)) && base + k < 128u &&
                ((needed[b][(base + k) >> 6] >> ((base + k) & 63u)) & 1ull) != 0) {
                return true;
            }
        }
        return false;
    };
    // The registers a definition certainly writes (an empty mask: not known, no kill) and
    // those it may write.
    const auto written = [](const Inst& inst, const Reg& r, bool certain) -> uint8_t {
        if (r.bank == Bank::Internal) {
            return InternalWriteLanes(inst);
        }
        switch (inst.op) {
        case Op::Vec:
        case Op::Mad:
        case Op::Mad2:
        case Op::Dot:
        case Op::Comp:
        case Op::MoveInternal:
        case Op::CondMove:
            return inst.dst.mask;
        case Op::Vec16:
            return (certain && inst.u[1] != 0) ? 0 : inst.dst.mask;
        case Op::Mad16:
        case Op::Comp16:
            return inst.dst.mask; // the registers (Builder::Vec16)
        case Op::Sample2D:
            return inst.dst.mask;
        case Op::Lda32:
            return static_cast<uint8_t>((1u << std::min<unsigned>(inst.u[1], 4)) - 1);
        case Op::LoadSaIndexed:
            return static_cast<uint8_t>((1u << std::min<unsigned>(inst.u[2], 4)) - 1);
        case Op::Bitwise:
        case Op::MadI16:
        case Op::MadI32:
        case Op::PackS16:
        case Op::UnpackInt:
        case Op::Sop2:
        case Op::Sop3:
        case Op::PackU8:
            return 1;
        case Op::UnpackU8:
            return inst.dst.mask;
        default:
            return certain ? 0 : 0xf; // F16 ops and packs: lanes are not registers
        }
    };
    const auto pred_n = [](Pred p) -> uint8_t {
        return p == Pred::P0 || p == Pred::NotP0 ? 0 : p == Pred::P1 || p == Pred::NotP1 ? 1 : 2;
    };
    bool branches = false;
    for (const Inst& inst : insts) {
        branches = branches || inst.op == Op::Br;
    }
    // A derivative reads its neighbours' sources, invalid instances' included: they are
    // computed in every instance, though the derivative itself may skip (psp2cgc's dsx/dsy).
    const auto derivative = [](const Inst& inst) {
        return inst.op == Op::Vec && (static_cast<VecOp>(inst.u[0]) == VecOp::Dsx ||
                                      static_cast<VecOp>(inst.u[0]) == VecOp::Dsy);
    };
    const auto need_sources = [&](const Inst& inst) {
        for (const Src* s : {&inst.src[0], &inst.src[1]}) {
            set_regs(Map(s->reg), 0xf);
        }
    };
    if (branches) {
        for (const Inst& inst : insts) {
            if (derivative(inst)) {
                need_sources(inst);
            }
        }
        uint8_t preds = 0;
        for (const Inst& inst : insts) {
            if (inst.op == Op::Br && inst.pred != Pred::None) {
                preds |= static_cast<uint8_t>(1u << pred_n(inst.pred));
            }
        }
        for (bool changed = true; changed;) {
            changed = false;
            for (std::size_t n = 0; n < insts.size(); n++) {
                const Inst& inst = insts[n];
                if (!skip[n] || inst.op == Op::Br || inst.op == Op::Label) {
                    continue;
                }
                Refs(const_cast<Inst&>(inst), refs);
                bool keep = (inst.op == Op::Sample2D && NeedsBlock(inst)) ||
                            (inst.op == Op::Test && ((preds >> inst.u[1]) & 1u) != 0);
                for (const Ref& r : refs) {
                    if (r.def && !keep) {
                        const Reg mr = Map(*r.reg);
                        keep = any_needed(mr, written(inst, mr, false));
                    }
                }
                if (!keep) {
                    continue;
                }
                skip[n] = false;
                changed = true;
                for (const Ref& r : refs) {
                    if (!r.def || inst.pred != Pred::None) {
                        set_regs(Map(*r.reg), 0xf);
                    }
                }
                if (inst.pred != Pred::None) {
                    preds |= static_cast<uint8_t>(1u << pred_n(inst.pred));
                }
            }
        }
        return skip;
    }
    for (std::size_t n = insts.size(); n-- > 0;) {
        const Inst& inst = insts[n];
        Refs(const_cast<Inst&>(inst), refs);
        if (derivative(inst)) {
            need_sources(inst);
        }
        bool keep = (inst.op == Op::Sample2D && NeedsBlock(inst)) ||
                    (inst.op == Op::Test && predicates);
        for (const Ref& r : refs) {
            if (r.def && !keep) {
                const Reg mr = Map(*r.reg);
                keep = any_needed(mr, written(inst, mr, false));
            }
        }
        if (!keep) {
            continue;
        }
        skip[n] = false;
        for (const Ref& r : refs) {
            if (r.def && inst.pred == Pred::None) {
                const Reg mr = Map(*r.reg);
                clr_regs(mr, written(inst, mr, true));
            }
        }
        for (const Ref& r : refs) {
            if (!r.def || inst.pred != Pred::None) {
                set_regs(Map(*r.reg), 0xf);
            }
        }
        predicates = predicates || inst.pred != Pred::None;
    }
    return skip;
}

void Lowering::Encode(Encoder& e, LowerResult& result) {
    std::vector<bool> skip = skip_auto ? SkipInvalid() : std::vector<bool>{};
    for (std::size_t n = 0; n < skip.size(); n++) {
        if (insts[n].skip >= 0) {
            skip[n] = insts[n].skip != 0;
        }
    }
    std::map<int, std::size_t> label_word;
    std::vector<std::pair<std::size_t, int>> fixups; // (branch word, label)
    const auto S = [&](const Src& s) { return Src{Map(s.reg), s.swz, s.mod}; };
    const auto D = [&](const Dst& d) { return Dst{Map(d.reg), d.mask}; };
    const auto I = [&](const IOp& o) { return o.imm ? o : IOp::R(Map(o.reg)); };
    RefList refs;
    // An F32 or F16 operation as a dual-issue word can hold it, its registers placed.
    const auto dual_of = [&](const Inst& i, DualOp& out) {
        if (i.pred != Pred::None) {
            return false;
        }
        out = {};
        out.dst = D(i.dst);
        // A unified-store destination's z and w are a second word (Encoder::Vec).
        const bool pair = out.dst.reg.bank == Bank::Internal || (out.dst.mask & 0xc) == 0;
        switch (i.op) {
        case Op::Vec: {
            const auto op = static_cast<VecOp>(i.u[0]);
            if (!pair || (op != VecOp::Mul && op != VecOp::Add && op != VecOp::Frc)) {
                return false;
            }
            out.src[0] = S(i.src[0]);
            out.src[1] = S(i.src[1]);
            out.count = 2;
            const Src& s0 = out.src[0];
            const Src& s1 = out.src[1];
            if (op == VecOp::Mul && s1.reg.bank == Bank::Const && s1.reg.n == 2 &&
                s1.swz == XXXX && s1.mod == Mod::None) {
                out.kind = DualOp::Kind::Mov; // times one: the operand itself
                out.count = 1;
            } else if (op == VecOp::Mul && s0.reg.bank == Bank::Const && s0.reg.n == 2 &&
                       s0.swz == XXXX && s0.mod == Mod::None) {
                out.src[0] = s1;
                out.kind = DualOp::Kind::Mov;
                out.count = 1;
            } else {
                out.kind = op == VecOp::Mul   ? DualOp::Kind::Mul
                           : op == VecOp::Add ? DualOp::Kind::Add
                                              : DualOp::Kind::Frc;
            }
            return true;
        }
        case Op::Vec16: {
            const auto op = static_cast<VecOp>(i.u[0]);
            if (i.u[1] != 0 ||
                (op != VecOp::Mul && op != VecOp::Add && op != VecOp::Frc && op != VecOp::Dp)) {
                return false;
            }
            out.f16 = true;
            out.src[0] = S(i.src[0]);
            out.src[1] = S(i.src[1]);
            out.count = 2;
            out.vec4 = op == VecOp::Dp;
            out.kind = op == VecOp::Mul   ? DualOp::Kind::Mul
                       : op == VecOp::Add ? DualOp::Kind::Add
                       : op == VecOp::Frc ? DualOp::Kind::Frc
                                          : DualOp::Kind::Dot;
            return true;
        }
        case Op::Mad:
            out.kind = DualOp::Kind::Mad;
            out.src = {S(i.src[0]), S(i.src[1]), S(i.src[2])};
            out.count = 3;
            out.vec4 = i.b[0];
            return true;
        case Op::Mad2:
            if (!pair) {
                return false;
            }
            out.kind = DualOp::Kind::Mad;
            out.src = {S(i.src[0]), S(i.src[1]), S(i.src[2])};
            out.count = 3;
            out.vec4 = false;
            return true;
        case Op::Mad16:
            out.f16 = true;
            out.kind = DualOp::Kind::Mad;
            out.src = {S(i.src[0]), S(i.src[1]), S(i.src[2])};
            out.count = 3;
            out.vec4 = true;
            return true;
        case Op::Dot:
            if (i.u[2] != 0) {
                return false; // a clip plane's test
            }
            out.kind = DualOp::Kind::Dot;
            out.src[0] = S(i.src[0]);
            out.src[1] = S(i.src[1]);
            out.count = 2;
            out.vec4 = i.b[0];
            return true;
        case Op::Comp: {
            static constexpr DualOp::Kind kinds[4] = {DualOp::Kind::Rcp, DualOp::Kind::Rsq,
                                                      DualOp::Kind::Log, DualOp::Kind::Exp};
            out.kind = kinds[i.u[0] & 3];
            out.src[0] = S(i.src[0]);
            const Ch lane = static_cast<Ch>(i.u[1] & 3); // the one lane it reads
            out.src[0].swz = {lane, lane, lane, lane};
            out.count = 1;
            return true;
        }
        case Op::Comp16: {
            if (!i.b[0] || !i.b[1]) {
                return false; // mixed F32<->F16 comp
            }
            static constexpr DualOp::Kind kinds[4] = {DualOp::Kind::Rcp, DualOp::Kind::Rsq,
                                                      DualOp::Kind::Log, DualOp::Kind::Exp};
            out.f16 = true;
            out.kind = kinds[i.u[0] & 3];
            out.src[0] = S(i.src[0]);
            const Ch lane = static_cast<Ch>(i.u[1] & 3);
            out.src[0].swz = {lane, lane, lane, lane};
            out.count = 1;
            return true;
        }
        case Op::MoveInternal:
            if (!pair) {
                return false;
            }
            out.kind = DualOp::Kind::Mov;
            out.src[0] = S(i.src[0]);
            out.count = 1;
            return true;
        default:
            return false;
        }
    };
    const auto is_self_move = [&](const Inst& mv) {
        if (mv.op != Op::MoveInternal || mv.sync || mv.src[0].mod != Mod::None) {
            return false;
        }
        const Reg d = Map(mv.dst.reg);
        const Reg s = Map(mv.src[0].reg);
        if (d.bank != s.bank || d.n != s.n || d.bank == Bank::Internal) {
            return false;
        }
        if (mv.dst.mask == 0x3) {
            return mv.src[0].swz == XYZW;
        }
        if (mv.dst.mask == 0x1) {
            return mv.src[0].swz[0] == Ch::X;
        }
        if (mv.dst.mask == 0x2) {
            return mv.src[0].swz[1] == Ch::Y;
        }
        return false;
    };
    // Strip redundant self-moves before liveness and dual-issue scheduling so
    // insts[] indices match emitted instructions cleanly.
    {
        std::size_t w = 0;
        for (std::size_t r = 0; r < insts.size(); r++) {
            if (is_self_move(insts[r])) {
                continue;
            }
            if (w != r) {
                insts[w] = std::move(insts[r]);
                if (skip_auto) {
                    skip[w] = skip[r];
                }
            }
            w++;
        }
        insts.resize(w);
        if (skip_auto) {
            skip.resize(w);
        }
    }
    // Split non-overlapping 4-wide (or high-pair-only) unified-store Op::Vec into
    // 2-wide Op::Vec instructions (identical to Encoder::Vec()) so both halves
    // become eligible for dual_of(), Pass 1 retargeting, and Pass 2 W=16 packing.
    if (dual_issue) {
        auto vec_overwrites = [](const Dst& dst, const Src& src, uint8_t mask) {
            if (dst.reg.bank != src.reg.bank || dst.reg.bank == Bank::Internal ||
                dst.reg.bank == Bank::Const) {
                return false;
            }
            uint32_t read = 0;
            for (unsigned l = 0; l < 4; l++) {
                if ((mask & (1u << l)) && src.swz[l] <= Ch::W) {
                    read |= 1u << static_cast<unsigned>(src.swz[l]);
                }
            }
            for (unsigned k = 0; k < 4; k++) {
                if ((read & (1u << k)) && src.reg.n + k >= dst.reg.n &&
                    src.reg.n + k < dst.reg.n + 2u &&
                    (dst.mask & (1u << (src.reg.n + k - dst.reg.n)))) {
                    return true;
                }
            }
            return false;
        };
        auto src2_pair_ok = [](const Src& s, uint8_t m) {
            if (s.reg.bank == Bank::Internal || s.reg.bank == Bank::Const) {
                return true;
            }
            for (unsigned l = 0; l < 2; l++) {
                if ((m & (1u << l)) && s.swz[l] > Ch::Y && s.swz[l] <= Ch::W) {
                    return false;
                }
            }
            return true;
        };
        std::vector<Inst> split_insts;
        std::vector<bool> split_skip;
        split_insts.reserve(insts.size() + 32);
        if (skip_auto) {
            split_skip.reserve(skip.size() + 32);
        }
        for (std::size_t idx = 0; idx < insts.size(); idx++) {
            const Inst& ia = insts[idx];
            const Reg dreg = Map(ia.dst.reg);
            if (ia.op == Op::Vec && !ia.sync && ia.pred == Pred::None &&
                dreg.bank != Bank::Internal && dreg.bank != Bank::Const &&
                (ia.dst.mask & 0xcu) != 0) {
                const uint8_t lo_m = ia.dst.mask & 0x3u;
                const uint8_t hi_m = static_cast<uint8_t>((ia.dst.mask >> 2) & 0x3u);
                const Src s0 = {Map(ia.src[0].reg), ia.src[0].swz, ia.src[0].mod};
                const Src s1 = {Map(ia.src[1].reg), ia.src[1].swz, ia.src[1].mod};
                Inst lo = ia;
                lo.dst = {dreg, lo_m};
                lo.src[0] = {s0.reg, {s0.swz[0], s0.swz[1], s0.swz[0], s0.swz[1]}, s0.mod};
                lo.src[1] = {s1.reg, {s1.swz[0], s1.swz[1], s1.swz[0], s1.swz[1]}, s1.mod};
                Inst hi = ia;
                hi.dst = {Reg{dreg.bank, static_cast<uint16_t>(dreg.n + 2)}, hi_m};
                hi.src[0] = {s0.reg, {s0.swz[2], s0.swz[3], s0.swz[2], s0.swz[3]}, s0.mod};
                hi.src[1] = {s1.reg, {s1.swz[2], s1.swz[3], s1.swz[2], s1.swz[3]}, s1.mod};
                if ((lo_m == 0 || src2_pair_ok(lo.src[1], lo_m)) &&
                    src2_pair_ok(hi.src[1], hi_m)) {
                    if (lo_m == 0) {
                        split_insts.push_back(hi);
                        if (skip_auto) {
                            split_skip.push_back(skip[idx]);
                        }
                        continue;
                    }
                    const bool lo_first = !vec_overwrites(lo.dst, hi.src[0], hi_m) &&
                                          !vec_overwrites(lo.dst, hi.src[1], hi_m);
                    const bool hi_first = !lo_first &&
                                          !vec_overwrites(hi.dst, lo.src[0], lo_m) &&
                                          !vec_overwrites(hi.dst, lo.src[1], lo_m);
                    if (lo_first || hi_first) {
                        split_insts.push_back(lo_first ? lo : hi);
                        split_insts.push_back(lo_first ? hi : lo);
                        if (skip_auto) {
                            split_skip.push_back(skip[idx]);
                            split_skip.push_back(skip[idx]);
                        }
                        continue;
                    }
                }
            }
            split_insts.push_back(ia);
            if (skip_auto) {
                split_skip.push_back(skip[idx]);
            }
        }
        insts.swap(split_insts);
        if (skip_auto) {
            skip.swap(split_skip);
        }
    }
    // Whether `b` reads nothing `a` writes and they write apart: then the two in one word,
    // each reading before either writes, are the two in a row.
    const auto dual_apart = [](const DualOp& a, const DualOp& b) {
        const auto word = [](const Reg& r, unsigned lane, bool is_f16) {
            return static_cast<int>(r.bank) << 16 |
                   static_cast<int>(r.bank == Bank::Internal
                                        ? r.n * 4 + lane
                                        : r.n + (is_f16 ? (lane >> 1) : lane));
        };
        const auto dst_lanes = [](const DualOp& op) -> uint8_t {
            if (!op.f16) {
                return op.dst.mask & 0xfu;
            }
            return static_cast<uint8_t>(((op.dst.mask & 1) ? 0x3u : 0u) |
                                        ((op.dst.mask & 2) ? 0xcu : 0u));
        };
        const uint8_t a_lanes = dst_lanes(a);
        const uint8_t b_lanes = dst_lanes(b);
        std::array<int, 4> written{};
        unsigned count = 0;
        for (unsigned l = 0; l < 4; l++) {
            if (a_lanes >> l & 1) {
                written[count++] = word(a.dst.reg, l, a.f16);
            }
        }
        const auto hits = [&](int w) {
            return std::find(written.begin(), written.begin() + count, w) !=
                   written.begin() + count;
        };
        for (unsigned l = 0; l < 4; l++) {
            if ((b_lanes >> l & 1) && hits(word(b.dst.reg, l, b.f16))) {
                return false;
            }
        }
        const uint8_t lanes = b.kind == DualOp::Kind::Dot ? (b.vec4 ? 0xf : 0x7) : b_lanes;
        for (unsigned k = 0; k < b.count; k++) {
            const Src& src = b.src[k];
            if (src.reg.bank == Bank::Const) {
                continue;
            }
            for (unsigned l = 0; l < 4; l++) {
                if ((lanes >> l & 1) && src.swz[l] <= Ch::W &&
                    hits(word(src.reg, static_cast<unsigned>(src.swz[l]), b.f16))) {
                    return false;
                }
            }
        }
        return true;
    };
    // Whether an instruction emits strictly one USSE2 word (required for insts[n+2]
    // following a dual-issue pair that leaves internal regs live across after[W]).
    const auto emits_one_word = [&](const Inst& x) {
        const Reg d = Map(x.dst.reg);
        const bool pair = d.bank == Bank::Internal || (x.dst.mask & 0xc) == 0;
        switch (x.op) {
        case Op::Vec:
        case Op::MoveInternal:
        case Op::CondMove:
        case Op::Mad2:
        case Op::UnpackU8:
            return pair;
        case Op::Mad:
        case Op::Dot:
        case Op::Comp:
        case Op::Vec16:
        case Op::Mad16:
        case Op::Comp16:
        case Op::PackU8:
        case Op::PackS16:
        case Op::UnpackInt:
        case Op::Test:
        case Op::Wdf:
        case Op::WdfVertex:
        case Op::Nop:
        case Op::NopAfterKill:
        case Op::Bitwise:
        case Op::MadI16:
        case Op::MadI32:
        case Op::Sop2:
        case Op::Sop3:
        case Op::DepthF:
        case Op::KillUnlessP1:
        case Op::EndVertex:
        case Op::EndSecondary:
            return true;
        case Op::PackF16:
            return Map(x.reg[0]).bank == Bank::Internal || (x.dst.mask & 0xc) == 0;
        default:
            return false;
        }
    };
    const auto compute_internal_live = [&](std::vector<uint16_t>& live_after) {
        live_after.assign(insts.size(), 0);
        uint16_t live = 0;
        RefList scratch;
        for (std::size_t m = insts.size(); m-- > 0;) {
            live_after[m] = live;
            Inst& inst = insts[m];
            if (IsBarrier(inst)) {
                live = 0;
                continue;
            }
            if (inst.pred == Pred::None) {
                const uint8_t lanes = InternalWriteLanes(inst);
                Refs(inst, scratch);
                for (const Ref& r : scratch) {
                    if (r.def && r.reg->bank == Bank::Internal) {
                        live = static_cast<uint16_t>(live & ~(lanes << (r.reg->n * 4)));
                    }
                }
            }
            ForEachRead(inst, scratch, [&](const Reg& r, uint8_t lanes) {
                if (r.bank == Bank::Internal) {
                    live = static_cast<uint16_t>(live | (lanes & 0xf) << (r.n * 4));
                }
            });
        }
    };
    std::vector<uint16_t> internal_live_after;
    compute_internal_live(internal_live_after);

    // Bounded basic-block dual-issue packer (window W = 32):
    // 1. Retarget short-lived single-use Temp-writing F32 ops in adjacent pairs
    //    to i0 when immediately consumed by insts[n+2], unlocking DVEC3/DVEC4.
    // 2. Move independent unified-store (non-internal) dual-issue ops next to an
    //    internal-writing op whose immediate consumer kills internal liveness,
    //    using exact register-word overlap and Encoder::CanDual() verification.
    if (dual_issue && insts.size() >= 3) {
        constexpr std::size_t Window = 32;
        RefList r1, r2;
        auto is_sched_barrier = [](const Inst& ia) {
            return IsBarrier(ia) || ia.sync || ia.pred != Pred::None ||
                   ia.op == Op::KillUnlessP1 || ia.op == Op::DepthF || ia.op == Op::Test ||
                   ia.op == Op::LoadSaIndexed || ia.op == Op::EndVertex ||
                   ia.op == Op::EndSecondary || ia.op == Op::Lda32 || ia.op == Op::Sta32 ||
                   ia.op == Op::Sample2D;
        };
        auto touches_internal = [&](const Inst& ia) {
            Refs(const_cast<Inst&>(ia), r1);
            for (const Ref& x : r1) {
                if (Map(*x.reg).bank == Bank::Internal) {
                    return true;
                }
            }
            return false;
        };
        struct RegSet {
            std::array<int, 12> r{};
            std::array<int, 4> w{};
            unsigned nr = 0, nw = 0;
            bool ok = true;
        };
        auto collect_regs = [&](const Inst& ia) {
            RegSet rs;
            auto add_w = [&](Reg reg, uint8_t mask) {
                reg = Map(reg);
                if (reg.bank == Bank::Const) {
                    return;
                }
                for (unsigned k = 0; k < 4; k++) {
                    if (mask & (1u << k)) {
                        if (rs.nw >= rs.w.size()) {
                            rs.ok = false;
                            return;
                        }
                        rs.w[rs.nw++] = static_cast<int>(reg.bank) << 16 |
                                        static_cast<int>(reg.bank == Bank::Internal
                                                             ? reg.n * 4 + k
                                                             : reg.n + k);
                    }
                }
            };
            auto add_r = [&](Reg reg, uint8_t mask) {
                reg = Map(reg);
                if (reg.bank == Bank::Const) {
                    return;
                }
                for (unsigned k = 0; k < 4; k++) {
                    if (mask & (1u << k)) {
                        if (rs.nr >= rs.r.size()) {
                            rs.ok = false;
                            return;
                        }
                        rs.r[rs.nr++] = static_cast<int>(reg.bank) << 16 |
                                        static_cast<int>(reg.bank == Bank::Internal
                                                             ? reg.n * 4 + k
                                                             : reg.n + k);
                    }
                }
            };
            Refs(const_cast<Inst&>(ia), r2);
            for (const Ref& x : r2) {
                if (x.def) {
                    const uint8_t wm = WriteLanes(ia, Reg{x.reg->bank, 0});
                    add_w(*x.reg, wm);
                }
            }
            PreciseReads(const_cast<Inst&>(ia), r2,
                         [&](const Reg& reg, uint8_t mask) { add_r(reg, mask); });
            return rs;
        };
        auto regs_conflict = [](const RegSet& a, const RegSet& b) {
            if (!a.ok || !b.ok) {
                return true;
            }
            for (unsigned i = 0; i < a.nw; i++) {
                for (unsigned j = 0; j < b.nw; j++) {
                    if (a.w[i] == b.w[j]) {
                        return true;
                    }
                }
                for (unsigned j = 0; j < b.nr; j++) {
                    if (a.w[i] == b.r[j]) {
                        return true;
                    }
                }
            }
            for (unsigned i = 0; i < b.nw; i++) {
                for (unsigned j = 0; j < a.nr; j++) {
                    if (b.w[i] == a.r[j]) {
                        return true;
                    }
                }
            }
            return false;
        };
        // Pass 1: Retarget one of two adjacent Temp-writing dual-eligible F32 or F16 ops to
        // a free internal register (i0..i2) when its sole remaining consumer is the
        // immediately following 1-word instruction and no internal register stays live past n+2.
        // Also scan a small lookahead window (j in [n+2..n+6]) when insts[n+1] is already
        // insts[n]'s consumer so an independent partner can rotate into n+1 before retargeting.
        auto is_retargetable_producer = [](const Inst& ia) {
                return ia.op == Op::Vec || ia.op == Op::MoveInternal || ia.op == Op::Comp ||
                       ia.op == Op::Mad2 || (ia.op == Op::Vec16 && ia.u[1] == 0) ||
                       ia.op == Op::Mad16;
            };
            auto is_retargetable_consumer = [](Op op, bool is_f16) {
                if (is_f16) {
                    return op == Op::Vec16 || op == Op::Mad16;
                }
                return op == Op::Vec || op == Op::MoveInternal || op == Op::Comp ||
                       op == Op::Mad2 || op == Op::Dot || op == Op::Mad;
            };
            auto touches_ireg = [&](const Inst& ia, uint8_t ireg) {
                Refs(const_cast<Inst&>(ia), r1);
                for (const Ref& x : r1) {
                    const Reg mr = Map(*x.reg);
                    if (mr.bank == Bank::Internal && mr.n == ireg) {
                        return true;
                    }
                }
                return false;
            };
            auto can_guard_prev = [&](const Inst& prev) {
                return !is_sched_barrier(prev) || (prev.op == Op::Nop && !prev.sync);
            };
            auto can_retarget_into = [&](const Inst& t, const DualOp& dt, const DualOp& partner,
                                         bool t_first, const Inst& c, std::size_t after_c,
                                         uint8_t free_ireg, uint8_t& tm_internal_out) -> bool {
                const bool is_f16 = dt.f16;
                if (!is_retargetable_producer(t) || !is_retargetable_consumer(c.op, is_f16) ||
                    !emits_one_word(c)) {
                    return false;
                }
                const uint16_t tn = dt.dst.reg.n;
                const Bank tb = dt.dst.reg.bank;
                const uint8_t tm = dt.dst.mask & (is_f16 ? 0x3u : 0xfu);
                if (tm == 0) {
                    return false;
                }
                const uint8_t tm_internal =
                    is_f16 ? static_cast<uint8_t>(((tm & 1) ? 0x3u : 0u) |
                                                  ((tm & 2) ? 0xcu : 0u))
                           : tm;
                DualOp dt_i0 = dt;
                dt_i0.dst.reg = Reg::I(free_ireg);
                if (!e.CanDual(t_first ? dt_i0 : partner, t_first ? partner : dt_i0)) {
                    return false;
                }
                const unsigned c_nsrc =
                    (c.op == Op::Mad2 || c.op == Op::Mad || c.op == Op::Mad16) ? 3u
                    : (c.op == Op::Vec || c.op == Op::Vec16 || c.op == Op::Dot) ? 2u
                                                                                : 1u;
                bool c_uses_tn = false;
                for (unsigned k = 0; k < c_nsrc; k++) {
                    const Reg sr = Map(c.src[k].reg);
                    if (sr.bank != tb) {
                        continue;
                    }
                    if (sr.n == tn) {
                        if ((c.op == Op::Mad2 || c.op == Op::Mad16) && k == 0) {
                            return false;
                        }
                        uint8_t used_lanes = 0;
                        if (is_f16) {
                            const uint8_t c_f16_lanes =
                                (c.op == Op::Vec16 && static_cast<VecOp>(c.u[0]) == VecOp::Dp)
                                    ? uint8_t{0xf}
                                    : ((c.op == Op::Vec16 && c.u[1] != 0)
                                           ? static_cast<uint8_t>(c.u[1] & 0xfu)
                                           : static_cast<uint8_t>(
                                                 ((c.dst.mask & 1) ? 0x3u : 0u) |
                                                 ((c.dst.mask & 2) ? 0xcu : 0u)));
                            for (unsigned l = 0; l < 4; l++) {
                                if ((c_f16_lanes >> l & 1) && c.src[k].swz[l] <= Ch::W) {
                                    used_lanes |= static_cast<uint8_t>(
                                        1u << (static_cast<unsigned>(c.src[k].swz[l]) >> 1));
                                }
                            }
                        } else if (c.op == Op::Comp) {
                            used_lanes = static_cast<uint8_t>(1u << (c.u[1] & 3u));
                        } else {
                            const uint8_t cm =
                                c.op == Op::Dot
                                    ? (c.b[0] ? uint8_t{0xf} : uint8_t{0x7})
                                    : (c.op == Op::Mad
                                           ? static_cast<uint8_t>(c.dst.mask &
                                                                  (c.b[0] ? 0xfu : 0x7u))
                                           : static_cast<uint8_t>(c.dst.mask & 0xfu));
                            for (unsigned l = 0; l < 4; l++) {
                                if ((cm >> l & 1) && c.src[k].swz[l] <= Ch::W) {
                                    used_lanes |= static_cast<uint8_t>(
                                        1u << static_cast<unsigned>(c.src[k].swz[l]));
                                }
                            }
                        }
                        if ((used_lanes & ~tm) != 0) {
                            return false;
                        }
                        if (used_lanes != 0) {
                            c_uses_tn = true;
                        }
                    } else {
                        const unsigned span = is_f16 ? 2u : 4u;
                        for (unsigned l = 0; l < span; l++) {
                            if ((tm >> l & 1) && tn + l >= sr.n && tn + l < sr.n + span) {
                                return false;
                            }
                        }
                    }
                }
                if (!c_uses_tn) {
                    return false;
                }
                uint8_t alive = tm;
                if (Map(c.dst.reg).bank == tb && !(c.op == Op::Vec16 && c.u[1] != 0)) {
                    const uint16_t cd = Map(c.dst.reg).n;
                    const uint8_t cwm = WriteLanes(c, Reg{tb, 0});
                    for (unsigned l = 0; l < 4; l++) {
                        if ((alive >> l & 1) && tn + l >= cd && tn + l < cd + 4 &&
                            (cwm >> (tn + l - cd) & 1)) {
                            alive = static_cast<uint8_t>(alive & ~(1u << l));
                        }
                    }
                }
                bool hit_end = true;
                for (std::size_t m = after_c; m < insts.size() && alive != 0; m++) {
                    const Inst& f = insts[m];
                    if (f.op == Op::EndVertex || f.op == Op::EndSecondary) {
                        alive = 0;
                        break;
                    }
                    if (f.op == Op::Br || f.op == Op::Label || f.op == Op::PhaseStart ||
                        f.op == Op::Phas || f.op == Op::ParallelCopy) {
                        hit_end = false;
                        break;
                    }
                    bool read_hit = false;
                    PreciseReads(const_cast<Inst&>(f), r2, [&](const Reg& reg, uint8_t mask) {
                        const Reg mr = Map(reg);
                        if (mr.bank != tb) {
                            return;
                        }
                        for (unsigned l = 0; l < 4; l++) {
                            if ((alive >> l & 1) && tn + l >= mr.n && tn + l < mr.n + 4 &&
                                (mask >> (tn + l - mr.n) & 1)) {
                                read_hit = true;
                            }
                        }
                    });
                    if (read_hit) {
                        hit_end = false;
                        break;
                    }
                    if (f.pred == Pred::None) {
                        if ((f.op == Op::Vec16 && f.u[1] != 0) ||
                            (f.op == Op::PackF16 && f.dst.mask != 0xf)) {
                            continue;
                        }
                        Refs(const_cast<Inst&>(f), r2);
                        for (const Ref& x : r2) {
                            if (!x.def) {
                                continue;
                            }
                            const Reg mr = Map(*x.reg);
                            if (mr.bank != tb) {
                                continue;
                            }
                            const uint8_t wm = WriteLanes(f, Reg{tb, 0});
                            for (unsigned l = 0; l < 4; l++) {
                                if ((alive >> l & 1) && tn + l >= mr.n && tn + l < mr.n + 4 &&
                                    (wm >> (tn + l - mr.n) & 1)) {
                                    alive = static_cast<uint8_t>(alive & ~(1u << l));
                                }
                            }
                        }
                    }
                }
                if (hit_end) {
                    alive = 0;
                }
                if (alive != 0) {
                    return false;
                }
                tm_internal_out = tm_internal;
                return true;
            };
        auto run_retarget_pass = [&](const std::vector<uint8_t>* skip_paired) {
            bool retargeted_any = false;
            for (std::size_t n = 1; n + 2 < insts.size(); n++) {
                if (skip_paired &&
                    ((*skip_paired)[n - 1] || (*skip_paired)[n] || (*skip_paired)[n + 1])) {
                    continue;
                }
                if (!can_guard_prev(insts[n - 1]) || is_sched_barrier(insts[n]) ||
                    is_sched_barrier(insts[n + 1])) {
                    continue;
                }
                if (skip_auto && skip[n] != skip[n + 1]) {
                    continue;
                }
                DualOp d0;
                if (!dual_of(insts[n], d0) ||
                    (d0.dst.reg.bank != Bank::Temp && d0.dst.reg.bank != Bank::PrimAttr)) {
                    continue;
                }
                bool done = false;
                // Case A: adjacent [n, n+1] Temp/PrimAttr-writing pair with sole consumer at n+2.
                DualOp d1;
                if ((!skip_paired || !(*skip_paired)[n + 2]) &&
                    !is_sched_barrier(insts[n + 2]) && (!skip_auto || skip[n] == skip[n + 2]) &&
                    internal_live_after[n + 2] == 0 && dual_of(insts[n + 1], d1) &&
                    d0.f16 == d1.f16 &&
                    (d1.dst.reg.bank == Bank::Temp || d1.dst.reg.bank == Bank::PrimAttr) &&
                    dual_apart(d0, d1) && dual_apart(d1, d0) && !e.CanDual(d0, d1)) {
                    const uint16_t busy_live = static_cast<uint16_t>(internal_live_after[n] |
                                                                     internal_live_after[n + 1]);
                    uint8_t free_ireg = 0xff;
                    for (uint8_t cand_i = 0; cand_i < 3; cand_i++) {
                        if ((busy_live & (0xfu << (cand_i * 4))) == 0 &&
                            !touches_ireg(insts[n], cand_i) &&
                            !touches_ireg(insts[n + 1], cand_i) &&
                            !touches_ireg(insts[n + 2], cand_i)) {
                            free_ireg = cand_i;
                            break;
                        }
                    }
                    if (free_ireg != 0xff) {
                        Inst& c = insts[n + 2];
                        const unsigned c_nsrc =
                            (c.op == Op::Mad2 || c.op == Op::Mad || c.op == Op::Mad16) ? 3u
                            : (c.op == Op::Vec || c.op == Op::Vec16 || c.op == Op::Dot) ? 2u
                                                                                        : 1u;
                        for (int side = 0; side < 2 && !done; side++) {
                            Inst& t = insts[n + static_cast<std::size_t>(side)];
                            const DualOp& dt = side == 0 ? d0 : d1;
                            const DualOp& other = side == 0 ? d1 : d0;
                            uint8_t tm_internal = 0;
                            if (!can_retarget_into(t, dt, other, side == 0, c, n + 3, free_ireg,
                                                   tm_internal)) {
                                continue;
                            }
                            const uint16_t tn = dt.dst.reg.n;
                            const Bank tb = dt.dst.reg.bank;
                            t.dst.reg = Reg::I(free_ireg);
                            for (unsigned k = 0; k < c_nsrc; k++) {
                                const Reg sr = Map(c.src[k].reg);
                                if (sr.bank == tb && sr.n == tn) {
                                    c.src[k].reg = Reg::I(free_ireg);
                                }
                            }
                            internal_live_after[n] = static_cast<uint16_t>(
                                internal_live_after[n] | (tm_internal << (free_ireg * 4)));
                            internal_live_after[n + 1] = static_cast<uint16_t>(
                                internal_live_after[n + 1] | (tm_internal << (free_ireg * 4)));
                            retargeted_any = true;
                            done = true;
                            n += 2;
                        }
                    }
                }
                if (done) {
                    continue;
                }
                // Case B: insts[n+1] is insts[n]'s sole consumer; pull an independent
                // non-internal dual-issue partner from j in [n+2..n+6] into n+1.
                if (internal_live_after[n + 1] != 0 ||
                    !is_retargetable_producer(insts[n]) ||
                    !is_retargetable_consumer(insts[n + 1].op, d0.f16) ||
                    !emits_one_word(insts[n + 1])) {
                    continue;
                }
                const uint16_t busy_live = internal_live_after[n];
                uint8_t free_ireg = 0xff;
                for (uint8_t cand_i = 0; cand_i < 3; cand_i++) {
                    if ((busy_live & (0xfu << (cand_i * 4))) == 0 &&
                        !touches_ireg(insts[n], cand_i) &&
                        !touches_ireg(insts[n + 1], cand_i)) {
                        free_ireg = cand_i;
                        break;
                    }
                }
                if (free_ireg == 0xff) {
                    continue;
                }
                const std::size_t j_lim = std::min(insts.size(), n + 11);
                for (std::size_t j = n + 2; j < j_lim; j++) {
                    if (is_sched_barrier(insts[j])) {
                        break;
                    }
                    DualOp dj;
                    if ((skip_paired &&
                         ((*skip_paired)[j] ||
                          (j + 1 < insts.size() && (*skip_paired)[j + 1]))) ||
                        (skip_auto && skip[j] != skip[n]) || touches_internal(insts[j]) ||
                        !dual_of(insts[j], dj) || dj.f16 != d0.f16 ||
                        dj.dst.reg.bank == Bank::Internal ||
                        !dual_apart(d0, dj) || !dual_apart(dj, d0)) {
                        continue;
                    }
                    const RegSet rj = collect_regs(insts[j]);
                    bool indep = rj.ok;
                    for (std::size_t m = n + 1; m < j && indep; m++) {
                        if (is_sched_barrier(insts[m]) ||
                            regs_conflict(rj, collect_regs(insts[m]))) {
                            indep = false;
                        }
                    }
                    if (!indep) {
                        continue;
                    }
                    uint8_t tm_internal = 0;
                    if (!can_retarget_into(insts[n], d0, dj, true, insts[n + 1], n + 2, free_ireg,
                                           tm_internal)) {
                        continue;
                    }
                    // Rotate insts[j] into slot n+1 (consumer moves to n+2), then retarget n -> ireg.
                    std::rotate(insts.begin() + static_cast<std::ptrdiff_t>(n + 1),
                                insts.begin() + static_cast<std::ptrdiff_t>(j),
                                insts.begin() + static_cast<std::ptrdiff_t>(j + 1));
                    if (skip_auto) {
                        std::rotate(skip.begin() + static_cast<std::ptrdiff_t>(n + 1),
                                    skip.begin() + static_cast<std::ptrdiff_t>(j),
                                    skip.begin() + static_cast<std::ptrdiff_t>(j + 1));
                    }
                    std::rotate(internal_live_after.begin() + static_cast<std::ptrdiff_t>(n + 1),
                                internal_live_after.begin() + static_cast<std::ptrdiff_t>(j),
                                internal_live_after.begin() + static_cast<std::ptrdiff_t>(j + 1));
                    internal_live_after[n + 1] = internal_live_after[n];
                    if (skip_paired) {
                        std::rotate(const_cast<std::vector<uint8_t>*>(skip_paired)->begin() +
                                        static_cast<std::ptrdiff_t>(n + 1),
                                    const_cast<std::vector<uint8_t>*>(skip_paired)->begin() +
                                        static_cast<std::ptrdiff_t>(j),
                                    const_cast<std::vector<uint8_t>*>(skip_paired)->begin() +
                                        static_cast<std::ptrdiff_t>(j + 1));
                    }
                    Inst& c = insts[n + 2];
                    const unsigned c_nsrc =
                        (c.op == Op::Mad2 || c.op == Op::Mad || c.op == Op::Mad16) ? 3u
                        : (c.op == Op::Vec || c.op == Op::Vec16 || c.op == Op::Dot) ? 2u
                                                                                    : 1u;
                    const uint16_t tn = d0.dst.reg.n;
                    const Bank tb = d0.dst.reg.bank;
                    insts[n].dst.reg = Reg::I(free_ireg);
                    for (unsigned k = 0; k < c_nsrc; k++) {
                        const Reg sr = Map(c.src[k].reg);
                        if (sr.bank == tb && sr.n == tn) {
                            c.src[k].reg = Reg::I(free_ireg);
                        }
                    }
                    internal_live_after[n] = static_cast<uint16_t>(
                        internal_live_after[n] | (tm_internal << (free_ireg * 4)));
                    internal_live_after[n + 1] = static_cast<uint16_t>(
                        internal_live_after[n + 1] | (tm_internal << (free_ireg * 4)));
                    retargeted_any = true;
                    n += 2;
                    break;
                }
            }
            if (retargeted_any) {
                compute_internal_live(internal_live_after);
            }
        };
        // Pre-pass (internal_chain_pass): promote short-lived single-use Temp/PrimAttr
        // producers (within 1..4 instructions inside a basic block) to a free internal
        // register (i0..i2) when doing so drops a dual-eligible consumer's unified-store
        // read count to 0 (unlocking pairing with any <= 1-U-read neighbor in Pass 2).
        {
            auto is_u_bank = [](Bank b) {
                return b == Bank::Temp || b == Bank::PrimAttr || b == Bank::SecAttr ||
                       b == Bank::Output;
            };
            auto op_nsrc = [](Op op) -> unsigned {
                return (op == Op::Mad2 || op == Op::Mad || op == Op::Mad16) ? 3u
                       : (op == Op::Vec || op == Op::Vec16 || op == Op::Dot) ? 2u
                                                                             : 1u;
            };
            auto is_dead_after = [&](Bank tb, uint16_t tn, uint8_t tm, bool is_f16,
                                     const Inst& c, std::size_t after_c) -> bool {
                uint8_t alive = tm;
                if (Map(c.dst.reg).bank == tb && !(c.op == Op::Vec16 && c.u[1] != 0)) {
                    const uint16_t cd = Map(c.dst.reg).n;
                    const uint8_t cwm = WriteLanes(c, Reg{tb, 0});
                    for (unsigned l = 0; l < 4; l++) {
                        if ((alive >> l & 1) && tn + l >= cd && tn + l < cd + 4 &&
                            (cwm >> (tn + l - cd) & 1)) {
                            alive = static_cast<uint8_t>(alive & ~(1u << l));
                        }
                    }
                }
                bool hit_end = true;
                for (std::size_t m = after_c; m < insts.size() && alive != 0; m++) {
                    const Inst& f = insts[m];
                    if (f.op == Op::EndVertex || f.op == Op::EndSecondary) {
                        alive = 0;
                        break;
                    }
                    if (f.op == Op::Br || f.op == Op::Label || f.op == Op::PhaseStart ||
                        f.op == Op::Phas || f.op == Op::ParallelCopy) {
                        hit_end = false;
                        break;
                    }
                    bool read_hit = false;
                    PreciseReads(const_cast<Inst&>(f), r2, [&](const Reg& reg, uint8_t mask) {
                        const Reg mr = Map(reg);
                        if (mr.bank != tb) {
                            return;
                        }
                        for (unsigned l = 0; l < 4; l++) {
                            if ((alive >> l & 1) && tn + l >= mr.n && tn + l < mr.n + 4 &&
                                (mask >> (tn + l - mr.n) & 1)) {
                                read_hit = true;
                            }
                        }
                    });
                    if (read_hit) {
                        hit_end = false;
                        break;
                    }
                    if (f.pred == Pred::None) {
                        if ((f.op == Op::Vec16 && f.u[1] != 0) ||
                            (f.op == Op::PackF16 && f.dst.mask != 0xf)) {
                            continue;
                        }
                        Refs(const_cast<Inst&>(f), r2);
                        for (const Ref& x : r2) {
                            if (!x.def) {
                                continue;
                            }
                            const Reg mr = Map(*x.reg);
                            if (mr.bank != tb) {
                                continue;
                            }
                            const uint8_t wm = WriteLanes(f, Reg{tb, 0});
                            for (unsigned l = 0; l < 4; l++) {
                                if ((alive >> l & 1) && tn + l >= mr.n && tn + l < mr.n + 4 &&
                                    (wm >> (tn + l - mr.n) & 1)) {
                                    alive = static_cast<uint8_t>(alive & ~(1u << l));
                                }
                            }
                        }
                    }
                }
                (void)is_f16;
                return hit_end || alive == 0;
            };
            // Iterate up to 3 hops so 2-hop I -> I -> U chains (e.g. Fresnel x^2 -> x^4 -> x^5)
            // promote the middle 0-U-read op to Bank::Internal, unlocking pairing with any
            // 1-U-read U-writing neighbor in Pass 2.
            auto is_zero_u_op = [&](const Inst& pi, Op op) -> bool {
                const unsigned nsrc = op_nsrc(op);
                for (unsigned k = 0; k < nsrc; k++) {
                    if (is_u_bank(Map(pi.src[k].reg).bank)) {
                        return false;
                    }
                }
                return true;
            };
            bool any_iter_changed = false;
            for (int iter = 0; iter < 3; iter++) {
            bool chained_any = false;
            for (std::size_t c = 2; c < insts.size(); c++) {
                Inst& ci = insts[c];
                if (is_sched_barrier(ci) || !emits_one_word(ci)) {
                    continue;
                }
                DualOp dc;
                if (!dual_of(ci, dc) || !is_retargetable_consumer(ci.op, dc.f16)) {
                    continue;
                }
                const unsigned c_nsrc = op_nsrc(ci.op);
                unsigned u_count = 0;
                unsigned u_srcs[3]{};
                bool bad = false;
                for (unsigned k = 0; k < c_nsrc; k++) {
                    const Reg sr = Map(ci.src[k].reg);
                    if (!is_u_bank(sr.bank)) {
                        continue;
                    }
                    if ((ci.op == Op::Mad2 || ci.op == Op::Mad16) && k == 0) {
                        bad = true;
                        break;
                    }
                    if (ci.src[k].mod == Mod::Abs || ci.src[k].mod == Mod::NegAbs) {
                        bad = true;
                        break;
                    }
                    u_srcs[u_count++] = k;
                }
                if (bad || u_count == 0 || u_count > 2) {
                    continue;
                }
                // Key UGroup by (bank, n, lane_mask) so two unrelated scalars packed into
                // .x and .y of the same pair (e.g. MUL pa0.x = pa0.y, pa0.x) stay separate.
                auto src_lane_mask = [&](unsigned k) -> uint8_t {
                    if (dc.f16) {
                        const uint8_t c_f16_lanes =
                            (ci.op == Op::Vec16 && static_cast<VecOp>(ci.u[0]) == VecOp::Dp)
                                ? uint8_t{0xf}
                                : ((ci.op == Op::Vec16 && ci.u[1] != 0)
                                       ? static_cast<uint8_t>(ci.u[1] & 0xfu)
                                       : static_cast<uint8_t>(((ci.dst.mask & 1) ? 0x3u : 0u) |
                                                              ((ci.dst.mask & 2) ? 0xcu : 0u)));
                        uint8_t m = 0;
                        for (unsigned l = 0; l < 4; l++) {
                            if ((c_f16_lanes >> l & 1) && ci.src[k].swz[l] <= Ch::W) {
                                m |= static_cast<uint8_t>(
                                    1u << (static_cast<unsigned>(ci.src[k].swz[l]) >> 1));
                            }
                        }
                        return m;
                    }
                    if (ci.op == Op::Comp) {
                        return static_cast<uint8_t>(1u << (ci.u[1] & 3u));
                    }
                    const uint8_t cm =
                        ci.op == Op::Dot
                            ? (ci.b[0] ? uint8_t{0xf} : uint8_t{0x7})
                            : (ci.op == Op::Mad
                                   ? static_cast<uint8_t>(ci.dst.mask & (ci.b[0] ? 0xfu : 0x7u))
                                   : static_cast<uint8_t>(ci.dst.mask & 0xfu));
                    uint8_t m = 0;
                    for (unsigned l = 0; l < 4; l++) {
                        if ((cm >> l & 1) && ci.src[k].swz[l] <= Ch::W) {
                            m |= static_cast<uint8_t>(
                                1u << static_cast<unsigned>(ci.src[k].swz[l]));
                        }
                    }
                    return m;
                };
                struct UGroup {
                    Bank bank = Bank::Const;
                    uint16_t n = 0;
                    uint8_t lane_mask = 0;
                    uint8_t k_mask = 0;
                    bool need_neg = false;
                };
                UGroup groups[3]{};
                unsigned ngroups = 0;
                for (unsigned ui = 0; ui < u_count; ui++) {
                    const unsigned k = u_srcs[ui];
                    const Reg sr = Map(ci.src[k].reg);
                    const uint8_t lm = src_lane_mask(k);
                    bool merged = false;
                    for (unsigned g = 0; g < ngroups; g++) {
                        if (groups[g].bank == sr.bank && groups[g].n == sr.n &&
                            groups[g].lane_mask == lm) {
                            groups[g].k_mask |= static_cast<uint8_t>(1u << k);
                            groups[g].need_neg |= (ci.src[k].mod == Mod::Neg);
                            merged = true;
                            break;
                        }
                    }
                    if (!merged) {
                        groups[ngroups++] =
                            UGroup{sr.bank, sr.n, lm, static_cast<uint8_t>(1u << k),
                                   ci.src[k].mod == Mod::Neg};
                    }
                }
                struct Plan {
                    std::size_t p = 0;
                    uint8_t k_mask = 0;
                    uint8_t ireg = 0xff;
                    uint8_t tm_internal = 0;
                };
                Plan plans[2]{};
                unsigned nplans = 0;
                uint8_t used_iregs = 0;
                bool matched_all = true;
                if (ngroups > 2) {
                    continue;
                }
                for (unsigned gi = 0; gi < ngroups; gi++) {
                    const Reg sr{groups[gi].bank, groups[gi].n};
                    const uint8_t k_mask = groups[gi].k_mask;
                    const bool need_neg = groups[gi].need_neg;
                    const std::size_t p_min = c > 4 ? c - 4 : 1;
                    bool found = false;
                    for (std::size_t p = c; p-- > p_min;) {
                        if (is_sched_barrier(insts[p]) ||
                            (skip_auto && skip[p] != skip[c])) {
                            break;
                        }
                        if (!can_guard_prev(insts[p - 1])) {
                            continue;
                        }
                        bool already_p = false;
                        for (unsigned x = 0; x < nplans; x++) {
                            if (plans[x].p == p) {
                                already_p = true;
                            }
                        }
                        if (already_p) {
                            continue;
                        }
                        const Inst& pi = insts[p];
                        DualOp dp;
                        if (!is_retargetable_producer(pi) || !dual_of(pi, dp) ||
                            dp.f16 != dc.f16 ||
                            (dp.dst.reg.bank != Bank::Temp && dp.dst.reg.bank != Bank::PrimAttr) ||
                            dp.dst.reg.bank != sr.bank || dp.dst.reg.n != sr.n) {
                            // Stop if instruction p clobbers any word of sr.
                            bool clobber = false;
                            Refs(const_cast<Inst&>(pi), r2);
                            for (const Ref& x : r2) {
                                if (x.def) {
                                    const Reg mr = Map(*x.reg);
                                    if (mr.bank == sr.bank && mr.n < sr.n + 4 && sr.n < mr.n + 4) {
                                        clobber = true;
                                    }
                                }
                            }
                            if (clobber) {
                                break;
                            }
                            continue;
                        }
                        const uint8_t tm = dp.dst.mask & (dc.f16 ? 0x3u : 0xfu);
                        if (tm == 0) {
                            break;
                        }
                        uint8_t used_lanes = 0;
                        for (unsigned k = 0; k < c_nsrc; k++) {
                            if (!(k_mask & (1u << k))) {
                                continue;
                            }
                            if (dc.f16) {
                                const uint8_t c_f16_lanes =
                                    (ci.op == Op::Vec16 && static_cast<VecOp>(ci.u[0]) == VecOp::Dp)
                                        ? uint8_t{0xf}
                                        : ((ci.op == Op::Vec16 && ci.u[1] != 0)
                                               ? static_cast<uint8_t>(ci.u[1] & 0xfu)
                                               : static_cast<uint8_t>(
                                                     ((ci.dst.mask & 1) ? 0x3u : 0u) |
                                                     ((ci.dst.mask & 2) ? 0xcu : 0u)));
                                for (unsigned l = 0; l < 4; l++) {
                                    if ((c_f16_lanes >> l & 1) && ci.src[k].swz[l] <= Ch::W) {
                                        used_lanes |= static_cast<uint8_t>(
                                            1u << (static_cast<unsigned>(ci.src[k].swz[l]) >> 1));
                                    }
                                }
                            } else if (ci.op == Op::Comp) {
                                used_lanes |= static_cast<uint8_t>(1u << (ci.u[1] & 3u));
                            } else {
                                const uint8_t cm =
                                    ci.op == Op::Dot
                                        ? (ci.b[0] ? uint8_t{0xf} : uint8_t{0x7})
                                        : (ci.op == Op::Mad
                                               ? static_cast<uint8_t>(ci.dst.mask &
                                                                      (ci.b[0] ? 0xfu : 0x7u))
                                               : static_cast<uint8_t>(ci.dst.mask & 0xfu));
                                for (unsigned l = 0; l < 4; l++) {
                                    if ((cm >> l & 1) && ci.src[k].swz[l] <= Ch::W) {
                                        used_lanes |= static_cast<uint8_t>(
                                            1u << static_cast<unsigned>(ci.src[k].swz[l]));
                                    }
                                }
                            }
                        }
                        if (used_lanes == 0 || (used_lanes & ~tm) != 0) {
                            break;
                        }
                        // Ensure no non-grouped source of ci overlaps sr, and no inst in (p..c) reads/writes sr.
                        bool overlap = false;
                        const unsigned span = dc.f16 ? 2u : 4u;
                        for (unsigned ok_k = 0; ok_k < c_nsrc && !overlap; ok_k++) {
                            if (k_mask & (1u << ok_k)) {
                                continue;
                            }
                            const Reg osr = Map(ci.src[ok_k].reg);
                            if (osr.bank == sr.bank && osr.n < sr.n + span && sr.n < osr.n + span) {
                                overlap = true;
                            }
                        }
                        for (std::size_t m = p + 1; m < c && !overlap; m++) {
                            if (is_sched_barrier(insts[m]) || (skip_auto && skip[m] != skip[c])) {
                                overlap = true;
                                break;
                            }
                            PreciseReads(const_cast<Inst&>(insts[m]), r2,
                                         [&](const Reg& reg, uint8_t mask) {
                                             const Reg mr = Map(reg);
                                             if (mr.bank != sr.bank) {
                                                 return;
                                             }
                                             for (unsigned l = 0; l < 4; l++) {
                                                 if ((tm >> l & 1) && sr.n + l >= mr.n &&
                                                     sr.n + l < mr.n + 4 &&
                                                     (mask >> (sr.n + l - mr.n) & 1)) {
                                                     overlap = true;
                                                 }
                                             }
                                         });
                            Refs(const_cast<Inst&>(insts[m]), r2);
                            for (const Ref& x : r2) {
                                if (x.def) {
                                    const Reg mr = Map(*x.reg);
                                    if (mr.bank == sr.bank && mr.n < sr.n + span &&
                                        sr.n < mr.n + span) {
                                        overlap = true;
                                    }
                                }
                            }
                        }
                        if (overlap || !is_dead_after(sr.bank, sr.n, tm, dc.f16, ci, c + 1)) {
                            break;
                        }
                        // Pick a free internal register unused across [p..c] (i1 required for Neg).
                        static constexpr uint8_t order_none[3] = {0, 1, 2};
                        static constexpr uint8_t order_neg[3] = {1, 0xff, 0xff};
                        const uint8_t* cand_list = need_neg ? order_neg : order_none;
                        uint8_t free_i = 0xff;
                        for (int idx_i = 0; idx_i < 3; idx_i++) {
                            const uint8_t cand_i = cand_list[idx_i];
                            if (cand_i == 0xff || (used_iregs & (1u << cand_i))) {
                                continue;
                            }
                            bool busy = false;
                            for (std::size_t m = p; m <= c && !busy; m++) {
                                if (touches_ireg(insts[m], cand_i)) {
                                    busy = true;
                                }
                                if (m < c && (internal_live_after[m] & (0xfu << (cand_i * 4)))) {
                                    busy = true;
                                }
                            }
                            if (!busy) {
                                free_i = cand_i;
                                break;
                            }
                        }
                        if (free_i == 0xff) {
                            break;
                        }
                        const uint8_t tm_internal =
                            dc.f16 ? static_cast<uint8_t>(((tm & 1) ? 0x3u : 0u) |
                                                          ((tm & 2) ? 0xcu : 0u))
                                   : tm;
                        plans[nplans++] = Plan{p, k_mask, free_i, tm_internal};
                        used_iregs |= static_cast<uint8_t>(1u << free_i);
                        found = true;
                        break;
                    }
                    if (!found) {
                        matched_all = false;
                    }
                }
                // Commit if all U sources dropped to 0, OR (2-hop rule) a 0-U-read producer
                // gets promoted to Bank::Internal (dropping ci from 2 -> 1 U read).
                bool commit = (matched_all && nplans == ngroups);
                if (!commit && nplans == 1 && ngroups == 2 &&
                    is_zero_u_op(insts[plans[0].p], insts[plans[0].p].op)) {
                    commit = true;
                }
                if (!commit) {
                    continue;
                }
                for (unsigned x = 0; x < nplans; x++) {
                    insts[plans[x].p].dst.reg = Reg::I(plans[x].ireg);
                    for (unsigned k = 0; k < c_nsrc; k++) {
                        if (plans[x].k_mask & (1u << k)) {
                            ci.src[k].reg = Reg::I(plans[x].ireg);
                        }
                    }
                    for (std::size_t m = plans[x].p; m < c; m++) {
                        internal_live_after[m] = static_cast<uint16_t>(
                            internal_live_after[m] |
                            (plans[x].tm_internal << (plans[x].ireg * 4)));
                    }
                }
                chained_any = true;
            }
            if (!chained_any) {
                break;
            }
            any_iter_changed = true;
            compute_internal_live(internal_live_after);
            }
            (void)any_iter_changed;
        }
        run_retarget_pass(nullptr);
        bool packed_any = false;
        std::vector<uint8_t> paired(insts.size(), 0);
        for (std::size_t n = 0; n + 2 < insts.size();) {
            if (paired[n] || is_sched_barrier(insts[n])) {
                n++;
                continue;
            }
            DualOp d0, d1;
            if (!dual_of(insts[n], d0)) {
                n++;
                continue;
            }
            // Already paired with n+1?
            if (!paired[n + 1] && !is_sched_barrier(insts[n + 1]) &&
                (!skip_auto || skip[n] == skip[n + 1]) &&
                dual_of(insts[n + 1], d1) && dual_apart(d0, d1) && e.CanDual(d0, d1)) {
                paired[n] = paired[n + 1] = 1;
                n += 2;
                continue;
            }
            const std::size_t limit = std::min(insts.size(), n + 1 + Window);
            if (d0.dst.reg.bank == Bank::Internal) {
                // Only pair when n+1 kills internal liveness cleanly in 1 word.
                if (internal_live_after[n + 1] != 0 || !emits_one_word(insts[n + 1])) {
                    n++;
                    continue;
                }
                // Look ahead for an independent non-internal unified-store op to move into n+1.
                bool moved = false;
                for (std::size_t j = n + 2; j < limit; j++) {
                    if (is_sched_barrier(insts[j])) {
                        break;
                    }
                    DualOp dj;
                    if (paired[j] || (skip_auto && skip[j] != skip[n]) ||
                        touches_internal(insts[j]) ||
                        !dual_of(insts[j], dj) || dj.dst.reg.bank == Bank::Internal ||
                        !dual_apart(d0, dj) || !e.CanDual(d0, dj)) {
                        continue;
                    }
                    const RegSet rj = collect_regs(insts[j]);
                    bool indep = rj.ok;
                    for (std::size_t m = n + 1; m < j && indep; m++) {
                        if (is_sched_barrier(insts[m]) || regs_conflict(rj, collect_regs(insts[m]))) {
                            indep = false;
                        }
                    }
                    if (!indep) {
                        continue;
                    }
                    std::rotate(insts.begin() + static_cast<std::ptrdiff_t>(n + 1),
                                insts.begin() + static_cast<std::ptrdiff_t>(j),
                                insts.begin() + static_cast<std::ptrdiff_t>(j + 1));
                    if (skip_auto) {
                        std::rotate(skip.begin() + static_cast<std::ptrdiff_t>(n + 1),
                                    skip.begin() + static_cast<std::ptrdiff_t>(j),
                                    skip.begin() + static_cast<std::ptrdiff_t>(j + 1));
                    }
                    std::rotate(internal_live_after.begin() + static_cast<std::ptrdiff_t>(n + 1),
                                internal_live_after.begin() + static_cast<std::ptrdiff_t>(j),
                                internal_live_after.begin() + static_cast<std::ptrdiff_t>(j + 1));
                    internal_live_after[n + 1] = internal_live_after[n];
                    std::rotate(paired.begin() + static_cast<std::ptrdiff_t>(n + 1),
                                paired.begin() + static_cast<std::ptrdiff_t>(j),
                                paired.begin() + static_cast<std::ptrdiff_t>(j + 1));
                    paired[n] = paired[n + 1] = 1;
                    packed_any = true;
                    moved = true;
                    break;
                }
                n += moved ? 2 : 1;
            } else if (!touches_internal(insts[n]) ||
                       (d0.dst.reg.bank != Bank::Internal && internal_live_after[n] == 0)) {
                // Unified-store non-internal-writing op at n (including 0-U-read consumers
                // that kill their internal inputs): try moving n forward right before an
                // internal-writing op j whose consumer j+1 kills internal liveness.
                const bool n_reads_internal = touches_internal(insts[n]);
                const RegSet rn = collect_regs(insts[n]);
                if (!rn.ok) {
                    n++;
                    continue;
                }
                bool rotated = false;
                for (std::size_t j = n + 1; j + 1 < limit; j++) {
                    if (is_sched_barrier(insts[j])) {
                        break;
                    }
                    if (n_reads_internal && (paired[j] || !can_guard_prev(insts[j]))) {
                        break;
                    }
                    DualOp dj;
                    if (!paired[j] && (!skip_auto || skip[j] == skip[n]) &&
                        dual_of(insts[j], dj) && dj.dst.reg.bank == Bank::Internal &&
                        internal_live_after[j + 1] == 0 && emits_one_word(insts[j + 1]) &&
                        dual_apart(d0, dj) && e.CanDual(d0, dj)) {
                        if (j > n + 1) {
                            if (paired[j - 1] || !can_guard_prev(insts[j - 1])) {
                                continue;
                            }
                            std::rotate(insts.begin() + static_cast<std::ptrdiff_t>(n),
                                        insts.begin() + static_cast<std::ptrdiff_t>(n + 1),
                                        insts.begin() + static_cast<std::ptrdiff_t>(j));
                            if (skip_auto) {
                                std::rotate(skip.begin() + static_cast<std::ptrdiff_t>(n),
                                            skip.begin() + static_cast<std::ptrdiff_t>(n + 1),
                                            skip.begin() + static_cast<std::ptrdiff_t>(j));
                            }
                            std::rotate(internal_live_after.begin() + static_cast<std::ptrdiff_t>(n),
                                        internal_live_after.begin() + static_cast<std::ptrdiff_t>(n + 1),
                                        internal_live_after.begin() + static_cast<std::ptrdiff_t>(j));
                            internal_live_after[j - 1] = internal_live_after[j - 2];
                            std::rotate(paired.begin() + static_cast<std::ptrdiff_t>(n),
                                        paired.begin() + static_cast<std::ptrdiff_t>(n + 1),
                                        paired.begin() + static_cast<std::ptrdiff_t>(j));
                            paired[j - 1] = paired[j] = 1;
                            if (n_reads_internal) {
                                compute_internal_live(internal_live_after);
                            }
                            packed_any = true;
                            rotated = true;
                        }
                        break;
                    }
                    if (regs_conflict(rn, collect_regs(insts[j]))) {
                        break;
                    }
                }
                if (!rotated) {
                    n++;
                }
            } else {
                n++;
            }
        }
        if (packed_any) {
            compute_internal_live(internal_live_after);
            // Pass 2 rotations may expose new adjacent Temp-writing pairs; keep paired[] intact.
            run_retarget_pass(&paired);
        }
        // Pass 2B: Retarget-and-Pair across Window = 32 for unpaired U-writing ops where
        // combined U-read count <= 1 (pairs the large 0-U -> U and 1-U -> U pools directly).
        auto count_u_reads = [](const DualOp& op) -> unsigned {
            unsigned cnt = 0;
            for (unsigned k = 0; k < op.count; k++) {
                if (op.src[k].reg.bank != Bank::Const && op.src[k].reg.bank != Bank::Internal) {
                    cnt++;
                }
            }
            return cnt;
        };
        auto find_retarget_slot = [&](std::size_t idx, const DualOp& di, const DualOp& partner,
                                      bool idx_first, uint8_t& free_ireg_out,
                                      uint8_t& tm_internal_out) -> bool {
            if (idx == 0 || idx + 1 >= insts.size() || paired[idx - 1] || paired[idx + 1] ||
                !can_guard_prev(insts[idx - 1]) || is_sched_barrier(insts[idx + 1]) ||
                (skip_auto && skip[idx] != skip[idx + 1]) ||
                internal_live_after[idx + 1] != 0 ||
                !is_retargetable_producer(insts[idx]) ||
                (di.dst.reg.bank != Bank::Temp && di.dst.reg.bank != Bank::PrimAttr) ||
                !is_retargetable_consumer(insts[idx + 1].op, di.f16) ||
                !emits_one_word(insts[idx + 1])) {
                return false;
            }
            const uint16_t busy_live = internal_live_after[idx];
            for (uint8_t cand_i = 0; cand_i < 3; cand_i++) {
                if ((busy_live & (0xfu << (cand_i * 4))) != 0 ||
                    touches_ireg(insts[idx], cand_i) ||
                    touches_ireg(insts[idx + 1], cand_i)) {
                    continue;
                }
                bool partner_uses_i = false;
                for (unsigned k = 0; k < partner.count; k++) {
                    if (partner.src[k].reg.bank == Bank::Internal &&
                        partner.src[k].reg.n == cand_i) {
                        partner_uses_i = true;
                    }
                }
                if (partner_uses_i) {
                    continue;
                }
                DualOp di_i = di;
                di_i.dst.reg = Reg::I(cand_i);
                const DualOp& first_d = idx_first ? di_i : partner;
                const DualOp& second_d = idx_first ? partner : di_i;
                if (!dual_apart(first_d, second_d) || !e.CanDual(first_d, second_d)) {
                    continue;
                }
                uint8_t tm_int = 0;
                if (can_retarget_into(insts[idx], di, partner, idx_first, insts[idx + 1], idx + 2,
                                      cand_i, tm_int)) {
                    free_ireg_out = cand_i;
                    tm_internal_out = tm_int;
                    return true;
                }
            }
            return false;
        };
        auto rewrite_consumer_src = [&](std::size_t idx, const DualOp& di, uint8_t ireg) {
            Inst& c = insts[idx + 1];
            const unsigned c_nsrc =
                (c.op == Op::Mad2 || c.op == Op::Mad || c.op == Op::Mad16) ? 3u
                : (c.op == Op::Vec || c.op == Op::Vec16 || c.op == Op::Dot) ? 2u
                                                                            : 1u;
            const uint16_t tn = di.dst.reg.n;
            const uint16_t pair_base = static_cast<uint16_t>(tn & ~1u);
            const Ch want_ch = (tn & 1u) ? Ch::Y : Ch::X;
            const Bank tb = di.dst.reg.bank;
            const bool scalar_dst = (di.dst.mask == 0x1u);
            insts[idx].dst.reg = Reg::I(ireg);
            for (unsigned k = 0; k < c_nsrc; k++) {
                const Reg sr = Map(c.src[k].reg);
                if (sr.bank != tb) {
                    continue;
                }
                if (sr.n == tn && (!scalar_dst || (tn & 1u) == 0u || c.src[k].swz[0] == Ch::X)) {
                    c.src[k].reg = Reg::I(ireg);
                } else if (scalar_dst && sr.n == pair_base && (tn & 1u) != 0u &&
                           c.src[k].swz[0] == want_ch &&
                           c.src[k].swz[1] == want_ch) {
                    c.src[k].reg = Reg::I(ireg);
                    c.src[k].swz = {Ch::X, Ch::X, Ch::X, Ch::X};
                }
            }
        };
        bool pass2b_any = false;
        for (std::size_t n = 1; n + 2 < insts.size();) {
            if (paired[n] || is_sched_barrier(insts[n]) || internal_live_after[n] != 0) {
                n++;
                continue;
            }
            const bool n_touches_i = touches_internal(insts[n]);
            DualOp dn;
            if (!dual_of(insts[n], dn) || dn.dst.reg.bank == Bank::Internal) {
                n++;
                continue;
            }
            const unsigned u_n = count_u_reads(dn);
            if (u_n > 1) {
                n++;
                continue;
            }
            const RegSet rn = collect_regs(insts[n]);
            if (!rn.ok) {
                n++;
                continue;
            }
            const std::size_t limit = std::min(insts.size() - 1, n + 1 + Window);
            bool did_pair = false;
            bool n_indep_forward = true;
            for (std::size_t j = n + 1; j < limit; j++) {
                if (is_sched_barrier(insts[j])) {
                    break;
                }
                DualOp dj;
                if (!paired[j] && internal_live_after[j] == 0 &&
                    (!skip_auto || skip[j] == skip[n]) &&
                    dual_of(insts[j], dj) && dj.dst.reg.bank != Bank::Internal &&
                    dj.f16 == dn.f16 && u_n + count_u_reads(dj) <= 1) {
                    const bool j_touches_i = touches_internal(insts[j]);
                    uint8_t free_i = 0xff, tm_int = 0;
                    // Way 1: move n (!touches_internal) right before j (to j-1), retarget j -> free_i.
                    // If j reads Bank::Internal, j >= n+2 (so its producer P sits at j-1) and when
                    // j == n+2, P shifts left to n so n-1 must stay un-paired and able to guard P.
                    // If insts[n+1] is an earlier I-producer (internal_live_after[n+1] != 0)
                    // and j > n+2, rotating n forward shifts n+1 onto n, so n-1 must also guard n+1.
                    const bool way1_i_ok =
                        !n_touches_i &&
                        (!internal_live_after[n + 1] ||
                         (!paired[n - 1] && can_guard_prev(insts[n - 1]))) &&
                        (!j_touches_i ||
                         (j >= n + 2 &&
                          (j > n + 2 || (!paired[n - 1] && can_guard_prev(insts[n - 1])))));
                    if (way1_i_ok && n_indep_forward &&
                        !regs_conflict(rn, collect_regs(insts[j])) &&
                        !paired[j - 1] && can_guard_prev(insts[j - 1]) &&
                        find_retarget_slot(j, dj, dn, false, free_i, tm_int)) {
                        if (j > n + 1) {
                            std::rotate(insts.begin() + static_cast<std::ptrdiff_t>(n),
                                        insts.begin() + static_cast<std::ptrdiff_t>(n + 1),
                                        insts.begin() + static_cast<std::ptrdiff_t>(j));
                            if (skip_auto) {
                                std::rotate(skip.begin() + static_cast<std::ptrdiff_t>(n),
                                            skip.begin() + static_cast<std::ptrdiff_t>(n + 1),
                                            skip.begin() + static_cast<std::ptrdiff_t>(j));
                            }
                            std::rotate(paired.begin() + static_cast<std::ptrdiff_t>(n),
                                        paired.begin() + static_cast<std::ptrdiff_t>(n + 1),
                                        paired.begin() + static_cast<std::ptrdiff_t>(j));
                        }
                        rewrite_consumer_src(j, dj, free_i);
                        paired[j - 1] = paired[j] = 1;
                        compute_internal_live(internal_live_after);
                        pass2b_any = true;
                        did_pair = true;
                        break;
                    }
                    // Way 2: pull j (!touches_internal) back to n+1, retarget n -> free_i (old n+1 moves to n+2).
                    // Allow crossing complete internal live ranges [P..C] as long as internal_live_after[j-1] == 0
                    // (shifting [P..C] together by +1 preserves P -> C adjacency and NOSCHED).
                    if (!j_touches_i && j >= n + 2 && internal_live_after[j - 1] == 0 &&
                        !regs_conflict(rn, collect_regs(insts[j])) &&
                        !paired[n - 1] && can_guard_prev(insts[n - 1]) &&
                        find_retarget_slot(n, dn, dj, true, free_i, tm_int)) {
                        const RegSet rj = collect_regs(insts[j]);
                        bool rj_indep = rj.ok;
                        for (std::size_t m = n + 1; m < j && rj_indep; m++) {
                            if (is_sched_barrier(insts[m]) ||
                                regs_conflict(rj, collect_regs(insts[m]))) {
                                rj_indep = false;
                            }
                        }
                        if (rj_indep) {
                            // Rotate insts[j] into n+1 (consumer moves to n+2), then retarget n.
                            std::rotate(insts.begin() + static_cast<std::ptrdiff_t>(n + 1),
                                        insts.begin() + static_cast<std::ptrdiff_t>(j),
                                        insts.begin() + static_cast<std::ptrdiff_t>(j + 1));
                            if (skip_auto) {
                                std::rotate(skip.begin() + static_cast<std::ptrdiff_t>(n + 1),
                                            skip.begin() + static_cast<std::ptrdiff_t>(j),
                                            skip.begin() + static_cast<std::ptrdiff_t>(j + 1));
                            }
                            std::rotate(paired.begin() + static_cast<std::ptrdiff_t>(n + 1),
                                        paired.begin() + static_cast<std::ptrdiff_t>(j),
                                        paired.begin() + static_cast<std::ptrdiff_t>(j + 1));
                            // Consumer of n is now at n+2 (temporarily shift index +1 for helper).
                            Inst& c = insts[n + 2];
                            const unsigned c_nsrc =
                                (c.op == Op::Mad2 || c.op == Op::Mad || c.op == Op::Mad16) ? 3u
                                : (c.op == Op::Vec || c.op == Op::Vec16 || c.op == Op::Dot) ? 2u
                                                                                            : 1u;
                            insts[n].dst.reg = Reg::I(free_i);
                            for (unsigned k = 0; k < c_nsrc; k++) {
                                const Reg sr = Map(c.src[k].reg);
                                if (sr.bank == dn.dst.reg.bank && sr.n == dn.dst.reg.n) {
                                    c.src[k].reg = Reg::I(free_i);
                                }
                            }
                            paired[n] = paired[n + 1] = 1;
                            compute_internal_live(internal_live_after);
                            pass2b_any = true;
                            did_pair = true;
                            n += 2;
                            break;
                        }
                    }
                }
                if (regs_conflict(rn, collect_regs(insts[j]))) {
                    n_indep_forward = false;
                }
            }
            if (!did_pair) {
                n++;
            }
        }
        (void)pass2b_any;
    }
    bool at_label = false;
    const auto guarded = [&](std::size_t n) {
        // NOSCHED has 1-instruction lookahead: word W-1 guards after[W] (= internal_live_after[n+1]).
        // A dual-issue word W has no NOSCHED bit, so after[W+1] must be 0 (insts[n+2] must
        // emit 1 word and kill all internal regs whenever after[W] != 0).
        if (internal_live_after[n + 1] != 0 && (at_label || !e.LastCanGuardNext())) {
            return false;
        }
        if (n + 2 >= insts.size()) {
            return true;
        }
        if (internal_live_after[n + 2] != 0) {
            return false;
        }
        return internal_live_after[n + 1] == 0 || emits_one_word(insts[n + 2]);
    };
    for (std::size_t n = 0; n < insts.size(); n++) {
        const Inst& i = insts[n];
        if (skip_auto) {
            e.skip_invalid = skip[n];
        }
        e.sync_start = i.sync && i.op == Op::Vec;
        if (dual_issue && n + 1 < insts.size() &&
            (!skip_auto || skip[n] == skip[n + 1]) &&
            !i.sync && !insts[n + 1].sync && guarded(n)) {
            DualOp first, second;
            if (dual_of(i, first) && dual_of(insts[n + 1], second) && dual_apart(first, second) &&
                e.Dual(first, second)) {
                at_label = false;
                n++;
                continue;
            }
        }
        const std::size_t words_before = e.Count();
        switch (i.op) {
        case Op::Phas: {
            e.Phas(i.b[0], i.u[0]);
            // PHAS carries no nosched bit: emit a nosched NOP only when the first emitted
            // instruction after PHAS writes an internal register (matching psp2cgc and Op::Label).
            std::size_t k = n + 1;
            while (k < insts.size() &&
                   (insts[k].op == Op::PhaseStart || is_self_move(insts[k]))) {
                k++;
            }
            if (k < insts.size() && insts[k].op != Op::Label) {
                bool writes_internal = false;
                Refs(const_cast<Inst&>(insts[k]), refs);
                for (const Ref& r : refs) {
                    writes_internal |= r.def && r.reg->bank == Bank::Internal;
                }
                if (writes_internal) {
                    e.Nop();
                }
            }
            break;
        }
        case Op::Nop:
            if (i.sync) {
                e.NopSyncEnd();
            } else {
                e.Nop();
            }
            break;
        case Op::NopAfterKill:
            e.NopAfterKill();
            break;
        case Op::Wdf:
            e.Wdf(i.u[0]);
            break;
        case Op::WdfVertex:
            e.WdfVertex(i.u[0]);
            break;
        case Op::KillUnlessP1:
            e.KillUnlessP1();
            break;
        case Op::DepthF:
            e.DepthF(Map(i.reg[0]), i.u[0], i.u[1] != 0);
            break;
        case Op::EndVertex:
            e.EndVertex();
            break;
        case Op::EndSecondary:
            e.EndSecondary();
            break;
        case Op::Label: {
            label_word[i.label] = e.Count();
            // psp2cgc never sets nosched on a branch: when the instruction at a join
            // starts an internal-register live range, it puts a nop at the target to
            // carry the nosched bit that guards the boundary after that instruction
            // (`#99: nop; mov.f32 i0.xyz, r8.xyz; mad.f32 i1.xyz, ..., i0.yzx`).
            bool writes_internal = false;
            if (n + 1 < insts.size()) {
                Refs(const_cast<Inst&>(insts[n + 1]), refs);
                for (const Ref& r : refs) {
                    writes_internal |= r.def && r.reg->bank == Bank::Internal;
                }
            }
            if (writes_internal) {
                e.Nop();
            }
            break;
        }
        case Op::Br:
            if (n + 1 < insts.size() && insts[n + 1].op == Op::Label &&
                insts[n + 1].label == i.label && !i.sync) {
                break;
            }
            if ((i.pred == Pred::NotP0 || i.pred == Pred::P0) && !i.sync &&
                n + 2 < insts.size() &&
                insts[n + 1].op == Op::Br && insts[n + 1].pred == Pred::None &&
                insts[n + 2].op == Op::Label && insts[n + 2].label == i.label) {
                const Pred flipped = (i.pred == Pred::NotP0) ? Pred::P0 : Pred::NotP0;
                fixups.emplace_back(e.Br(flipped, insts[n + 1].sync), insts[n + 1].label);
                n++; // skip the unconditional branch
                break;
            }
            fixups.emplace_back(e.Br(i.pred, i.sync), i.label);
            break;
        case Op::PhaseStart:
            result.phase_starts.push_back(static_cast<uint32_t>(e.Count()));
            break;
        case Op::Vec:
            if (!SecondSourceInPair(S(i.src[1]), i.dst.mask)) {
                Fail("a vector op's second source reads z or w of a unified-store register: " +
                     Describe(const_cast<Inst&>(i)));
            }
            e.Vec(static_cast<VecOp>(i.u[0]), D(i.dst), S(i.src[0]), S(i.src[1]), i.pred);
            break;
        case Op::Vec16:
            e.Vec16(static_cast<VecOp>(i.u[0]), D(i.dst), S(i.src[0]), S(i.src[1]), i.pred, false,
                    i.u[1]);
            break;
        case Op::Mad:
            e.Mad(D(i.dst), S(i.src[0]), S(i.src[1]), S(i.src[2]), i.b[0], i.pred);
            break;
        case Op::Dot:
            e.Dot(D(i.dst), S(i.src[0]), S(i.src[1]), i.b[0], i.pred, false, i.u[2]);
            break;
        case Op::Mad2:
            e.Mad2(D(i.dst), S(i.src[0]), S(i.src[1]), S(i.src[2]), i.pred);
            break;
        case Op::Mad16:
            e.Mad16(D(i.dst), S(i.src[0]), S(i.src[1]), S(i.src[2]));
            break;
        case Op::Comp:
            e.Comp(static_cast<CompOp>(i.u[0]), D(i.dst), S(i.src[0]), i.u[1], i.pred);
            break;
        case Op::Comp16:
            e.Comp16(static_cast<CompOp>(i.u[0]), D(i.dst), S(i.src[0]), i.u[1], i.b[0], i.b[1]);
            break;
        case Op::MoveF32x4:
            if (i.b[0]) {
                e.UnpackF16x4(D(i.dst), Map(i.reg[0]));
            } else {
                e.MoveF32x4(D(i.dst), Map(i.reg[0]), Map(i.reg[1]), false,
                            i.b[1] ? i.u[0] : PackSelIdentity);
            }
            break;
        case Op::PackF16:
            e.PackF16(D(i.dst), Map(i.reg[0]), Map(i.reg[1]), false,
                      i.b[1] ? PackSelBroadcast(i.u[0] & 1u) : PackSelIdentity);
            break;
        case Op::MoveInternal:
            e.MoveInternal(D(i.dst), S(i.src[0]), i.pred);
            break;
        case Op::CondMove:
            e.CondMove(D(i.dst), S(i.src[0]), S(i.src[1]), S(i.src[2]));
            break;
        case Op::Test:
            e.Test(static_cast<Cond>(i.u[0]), i.u[1], S(i.src[0]), i.u[2], S(i.src[1]), i.b[0],
                   i.pred, static_cast<TestAlu>(i.ctl));
            break;
        case Op::Sample2D: {
            const Reg lod = Map(i.src[0].reg);
            if (i.u[2] == 3 && i.b[0] && !i.bias) {
                e.SampleCubeLod(Map(i.reg[0]), Map(i.reg[1]), i.u[0], lod, i.u[1],
                                static_cast<uint8_t>(i.ctl));
                break;
            }
            if (i.u[2] == 3) {
                e.SampleCube(Map(i.reg[0]), Map(i.reg[1]), i.u[0], i.u[1],
                             i.b[0] ? &lod : nullptr, static_cast<uint8_t>(i.ctl), i.b[1]);
                break;
            }
            if (i.grad && i.reg_state) {
                e.Sample2DGradState(Map(i.reg[0]), Map(i.reg[1]), Map(i.xreg[0]), lod, i.u[1],
                                    static_cast<uint8_t>(i.ctl));
                break;
            }
            if (i.reg_state) {
                e.Sample2DLodState(Map(i.reg[0]), Map(i.reg[1]), Map(i.xreg[0]), lod, i.u[1],
                                   static_cast<uint8_t>(i.ctl));
                break;
            }
            if (i.grad) {
                e.Sample2DGrad(Map(i.reg[0]), Map(i.reg[1]), i.u[0], lod, i.u[1],
                               static_cast<uint8_t>(i.ctl));
                break;
            }
            e.Sample2D(Map(i.reg[0]), Map(i.reg[1]), i.u[0], i.b[0] ? &lod : nullptr, i.u[1], false,
                       static_cast<uint8_t>(i.ctl), i.b[1], i.bias);
            break;
        }
        case Op::Lda32: {
            const Reg off = Map(i.src[0].reg);
            e.Lda32(Map(i.reg[0]), Map(i.reg[1]), i.b[0] ? &off : nullptr, i.u[0], i.u[1], i.u[2],
                    i.b[1], i.local);
            break;
        }
        case Op::Bitwise:
            e.Bitwise(static_cast<BwOp>(i.u[0]), Map(i.reg[0]), I(i.iop[0]), I(i.iop[1]), i.pred);
            break;
        case Op::MadI16:
            e.MadI16(Map(i.reg[0]), Map(i.reg[1]), Map(i.src[0].reg), I(i.iop[0]));
            break;
        case Op::MadI32:
            if (i.ctl == 1) {
                e.Ima32(Map(i.reg[0]), Map(i.reg[1]), I(i.iop[0]), I(i.iop[1]), i.u[1], i.b[1],
                        i.u[2] != 0, i.pred);
                break;
            }
            if (i.b[0]) {
                e.MadU32(Map(i.reg[0]), Map(i.reg[1]), Map(i.iop[0].reg), Map(i.src[0].reg));
                break;
            }
            e.MadI32(Map(i.reg[0]), Map(i.reg[1]), i.u[0], Map(i.src[0].reg));
            break;
        case Op::PackS16:
            if (i.ctl == 1) {
                e.PackU16(Map(i.reg[0]), Map(i.reg[1]), i.u[0]);
                break;
            }
            e.PackS16(Map(i.reg[0]), Map(i.reg[1]), i.u[0], i.pred);
            break;
        case Op::UnpackInt:
            e.UnpackInt(Map(i.reg[0]), Map(i.reg[1]), i.u[0], i.u[1]);
            break;
        case Op::Sta32: {
            const Reg off = Map(i.src[0].reg);
            e.Sta32(Map(i.reg[0]), i.u[0], Map(i.reg[1]), i.u[1], i.u[2], i.pred,
                    i.b[0] ? &off : nullptr, i.local);
            break;
        }
        case Op::Idf:
            e.Idf(i.u[0]);
            break;
        case Op::Lock:
            if (i.u[1])
                e.Release(i.u[0]);
            else
                e.Lock(i.u[0]);
            break;
        case Op::Sop2:
            e.Sop2(Map(i.reg[0]), Map(i.reg[1]), Map(i.xreg[0]), SopCtl::Unpack(i.ctl), i.b[0]);
            break;
        case Op::Sop3:
            e.Sop3(Map(i.reg[0]), Map(i.xreg[1]), Map(i.reg[1]), Map(i.xreg[0]),
                   SopCtl::Unpack(i.ctl), i.b[0]);
            break;
        case Op::PackU8:
            if (i.b[1]) {
                e.PackU8F16(Map(i.reg[0]), Map(i.reg[1]), i.u[0]);
            } else {
                // A pair the select takes no lane of is read for nothing (PreciseReads), and
                // may have no home: the other pair in its place.
                const uint8_t taken = PackSelLanes(static_cast<uint8_t>(i.u[0]));
                const Reg lo = (taken & 0x3) != 0 ? i.reg[1] : i.xreg[0];
                const Reg hi = (taken & 0xc) != 0 ? i.xreg[0] : i.reg[1];
                e.PackU8(Map(i.reg[0]), Map(lo), Map(hi), i.u[0]);
            }
            break;
        case Op::UnpackU8:
            e.UnpackU8(D(i.dst), Map(i.reg[0]), i.u[0]);
            break;
        case Op::LoadSaIndexed: {
            const Reg dst = Map(i.reg[0]);
            const Reg idx = Map(i.reg[1]);
            e.SetIndex1(idx, i.u[0], i.u[1]);
            for (uint8_t k = 0; k < i.u[2]; k++) {
                e.ReadSaIndexed(Reg{dst.bank, static_cast<uint16_t>(dst.n + k)}, k);
            }
            break;
        }
        case Op::ParallelCopy:
            Fail("unlowered parallel copy reached encoder");
        }
        if (i.op == Op::Label) {
            at_label = (e.Count() == words_before);
        } else if (e.Count() > words_before) {
            at_label = false;
        }
    }
    for (const auto& [word, label] : fixups) {
        const auto it = label_word.find(label);
        if (it == label_word.end()) {
            Fail("branch to an unbound label");
        }
        e.PatchBr(word, it->second);
    }
}

LowerResult Lowering::Run(Encoder& e, int level) {
    RefList refs;
    bool has_flow = false;
    bool has_par_copy = false;
    unsigned num_loads = 0;
    for (Inst& i : insts) {
        if (i.op == Op::Br || i.op == Op::Label || i.op == Op::PhaseStart) {
            has_flow = true;
        } else if (i.op == Op::ParallelCopy) {
            has_par_copy = true;
        } else if (i.op == Op::Sample2D || i.op == Op::Lda32) {
            num_loads++;
        }
        Refs(i, refs);
        for (const Ref& r : refs) {
            if (IsVirtual(*r.reg)) {
                quad_count = std::max(quad_count, QuadOf(*r.reg) + 1);
            }
        }
    }
    if (quad_count != 0 && classes.empty()) {
        Fail("no register class");
    }
    const bool tiny_linear = level >= 2 && !occupancy && !has_flow && !has_par_copy &&
                             insts.size() <= 24 && quad_count <= 8;
    // The first tier only places the registers (spilling as needed): microseconds, and
    // the program the draw waits for. The second tier, off the drawing thread for programs
    // that draw a lot, runs the optimising passes first. Hoisting loads lengthens live
    // ranges; when the registers then do not fit, the program is lowered again without
    // it. The first tier places registers by each quad's hull (Hulls): no dataflow.
    std::vector<Inst> original;
    std::vector<std::vector<CopyEntry>> original_par_copies;
    if (level >= 2) {
        original = insts;
        original_par_copies = par_copies;
    }
    const uint32_t original_quads = quad_count;
    // The intervals and sets stay: Liveness makes them again in place.
    const auto reset = [&] {
        insts = original;
        par_copies = original_par_copies;
        quad_count = original_quads;
        coalesced_outputs.clear();
        spilled = temp_count = pa_count = peak_live = peak_at = 0;
        spill_slots = 0;
        scratch_quad = scratch_addr = -1;
        no_spill.clear();
    };
    // One lowering with loads hoisted in groups of three (and the global pass), two, or not
    // at all (1); throws when the registers do not fit.
    if (level >= 2) {
        spill_limit = original_quads;
        if (scratch_sa[0] >= 0) {
            MarkReach(); // on the input, which the spills are applied to
        }
    }
    const auto lower = [&](int hoist, bool* hoist_reverted = nullptr) -> bool {
      bool hoisted = false;
      for (;;) {
        if (level >= 2) {
            if (quad_count == 0) {
                bool ir_changed = ResultsIntoInternal();
                ir_changed |= InternalRegisters();
                if (ir_changed) {
                    InternalDeadWrites();
                }
                break;
            }
            for (const uint32_t q : spill_set) {
                SpillQuad(q);
            }
            // The dead stores by the lanes each operand reads (as the allocator places them): a
            // read of a quad's first register is not a read of the rest (the U8 zero beside white).
            Liveness(true);
            DeadStores();
            Dump("input");
            if (hoist >= 2 && num_loads >= 2) {
                if (hoist == 3) {
                    hoisted |= HoistLoadsGlobal();
                    Dump("hoist global");
                }
                hoisted |= HoistLoads(hoist, hoist_reverted);
                Dump("hoist");
            }
            CoalesceOutputs();
            Dump("coalesce");
            Reloads();
            Dump("reloads");
            TwoWideChains();
            Dump("chains");
            DirectTwoWide();
            Dump("two-wide");
            LoadSources();
            Dump("load sources");
            bool ir_changed = ResultsIntoInternal();
            Dump("results into internal");
            ir_changed |= InternalRegisters();
            Dump("internal registers");
            // The chains that pass forms (a mad reading the previous mad's register) end
            // in a mad plus its moves out: run the two-wide pass again only when changed.
            if (ir_changed) {
                DirectTwoWide();
                Dump("two-wide again");
            }
            InternalDeadWrites();
            if (tiny_linear && spill_set.empty() && split_pairs) {
                try {
                    Hulls();
                    AllocatePairs();
                    break;
                } catch (const SpillRequest&) {
                    temp_count = pa_count = spilled = 0;
                }
            }
            Liveness(true);
            bool dirty = DeadStores();
            dirty |= InternalDeadWrites();
            CoalesceVirtualMoves(!dirty);
            Dump("final");
            // The first tier spills in place (it runs no passes); the second lowers again from
            // its input with the quad added to the spill set.
            bool again = false;
            bool liveness_ready = (level >= 2 && split_pairs);
            for (;;) {
                if (level < 2) {
                    Hulls();
                } else if (!liveness_ready) {
                    Liveness(split_pairs);
                }
                liveness_ready = false;
                try {
                    if (split_pairs) {
                        if (level >= 2) {
                            AllocateGraph();
                        } else {
                            AllocatePairs();
                        }
                    } else {
                        Allocate();
                    }
                } catch (const SpillRequest& r) {
                    temp_count = pa_count = spilled = 0;
                    if (level >= 2) {
                        spill_set.insert(spill_set.end(), r.quads.begin(), r.quads.end());
                        again = true;
                        break;
                    }
                    for (const uint32_t sq : r.quads) {
                        SpillQuad(sq);
                    }
                    continue;
                }
                break;
            }
            if (!again) {
                break;
            }
            reset();
            continue;
        }
        // The first tier spills in place (it runs no passes).
        bool again = false;
        for (;;) {
            Hulls();
            try {
                if (split_pairs) {
                    AllocatePairs();
                } else {
                    Allocate();
                }
            } catch (const SpillRequest& r) {
                temp_count = pa_count = spilled = 0;
                for (const uint32_t sq : r.quads) {
                    SpillQuad(sq);
                }
                continue;
            }
            break;
        }
        if (!again) {
            break;
        }
        reset();
      }
        if (level >= 2) {
            FoldOutputCopy();
            ColorDualDrc();
            HoistSample2D();
            SinkSampleWaits();
        }
        return hoisted;
    };
    if (level >= 2 && occupancy) {
        // The lowering with the most instances is kept as it ended, and encoded from that.
        struct Kept {
            std::vector<Inst> insts;
            std::vector<std::vector<CopyEntry>> par_copies;
            uint32_t quad_count = 0;
            QuadLanesTable live, uses, defs, live_in;
            std::vector<Interval> intervals;
            std::vector<bool> split;
            std::vector<std::array<Interval, 2>> halves;
            std::vector<std::array<bool, 2>> scalar_half;
            std::set<uint32_t> coalesced_outputs;
            uint32_t spilled = 0, temp_count = 0, pa_count = 0, peak_live = 0, peak_at = 0;
            std::vector<uint16_t> peak_regs;
            uint32_t spill_slots = 0;
            int scratch_quad = -1, scratch_addr = -1;
            std::vector<bool> no_spill;
        };
        const auto swap_state = [this](Kept& k) {
            std::swap(insts, k.insts);
            std::swap(par_copies, k.par_copies);
            std::swap(quad_count, k.quad_count);
            std::swap(live, k.live);
            std::swap(uses, k.uses);
            std::swap(defs, k.defs);
            std::swap(live_in, k.live_in);
            std::swap(intervals, k.intervals);
            std::swap(split, k.split);
            std::swap(halves, k.halves);
            std::swap(scalar_half, k.scalar_half);
            std::swap(coalesced_outputs, k.coalesced_outputs);
            std::swap(spilled, k.spilled);
            std::swap(temp_count, k.temp_count);
            std::swap(pa_count, k.pa_count);
            std::swap(peak_live, k.peak_live);
            std::swap(peak_at, k.peak_at);
            std::swap(peak_regs, k.peak_regs);
            std::swap(spill_slots, k.spill_slots);
            std::swap(scratch_quad, k.scratch_quad);
            std::swap(scratch_addr, k.scratch_addr);
            std::swap(no_spill, k.no_spill);
        };
        std::optional<Kept> kept;
        uint32_t best = 0;
        const uint32_t max_instances = occupancy(0, 0);
        for (const int hoist : {3, 2, 1}) {
            bool hoisted = false;
            bool reverted = false;
            try {
                hoisted = lower(hoist, &reverted);
            } catch (const std::exception&) {
                reset();
                continue;
            }
            const uint32_t instances = occupancy(temp_count, pa_count);
            if (instances > best) {
                best = instances;
                kept.emplace();
                swap_state(*kept);
            }
            if ((!hoisted && !reverted) || best >= max_instances) {
                if (!kept) {
                    reset();
                }
                break;
            }
            reset();
        }
        if (kept) {
            swap_state(*kept);
        } else {
            // None kept (each threw, or none had an instance): the plain lowering.
            lower(1);
        }
    } else {
        for (int hoist = 3;; hoist--) {
            try {
                lower(hoist);
            } catch (const std::exception&) {
                if (level >= 2 && hoist >= 2) {
                    reset();
                    continue;
                }
                throw;
            }
            break;
        }
    }
    LowerResult result;
    result.temp_count = temp_count;
    result.phase_temps = PhaseTemps();
    result.peak_live = peak_live;
    result.peak_at = peak_at;
    result.peak_regs = peak_regs;
    result.pa_count = pa_count;
    result.spilled = spilled;
    result.scratch_bytes = spill_slots * 16;
    LowerParallelCopies();
    // Strip coalesced physical self-moves before Encode so Dual pairing and empty-arm branch
    // collapse operate on the cleaned stream (PhaseTemps ran above on original indices).
    if (level >= 2) {
        std::vector<Inst> cleaned;
        cleaned.reserve(insts.size());
        for (const Inst& mv : insts) {
            bool self_mv = false;
            if (mv.op == Op::MoveInternal && !mv.sync && mv.src[0].mod == Mod::None) {
                const Reg d = Map(mv.dst.reg);
                const Reg s = Map(mv.src[0].reg);
                if (d.bank == s.bank && d.n == s.n && d.bank != Bank::Internal) {
                    if (mv.dst.mask == 0x3) {
                        self_mv = (mv.src[0].swz == XYZW);
                    } else if (mv.dst.mask == 0x1) {
                        self_mv = (mv.src[0].swz[0] == Ch::X);
                    } else if (mv.dst.mask == 0x2) {
                        self_mv = (mv.src[0].swz[1] == Ch::Y);
                    }
                }
            }
            if (!self_mv) {
                cleaned.push_back(mv);
            }
        }
        insts.swap(cleaned);
        CleanupEmptyBranches();
    }
    CheckInternals();
    CheckTemps();
    Encode(e, result);
    return result;
}

} // Anonymous namespace

void Builder::RemapSecAttr(uint16_t sym_base, uint16_t new_base, bool to_pa) {
    RefList refs;
    for (Inst& inst : insts) {
        Refs(inst, refs, &par_copies);
        for (const Ref& r : refs) {
            if (r.reg->bank == Bank::SecAttr) {
                if (r.reg->n >= sym_base) {
                    r.reg->n = static_cast<uint16_t>(new_base + (r.reg->n - sym_base));
                }
                if (to_pa) {
                    r.reg->bank = Bank::PrimAttr;
                }
            }
        }
    }
}

LowerResult Builder::Lower(Encoder& e, int level) {
    e.skip_invalid = skip_invalid;
    e.secondary = secondary;
    std::vector<RegClass> cls = classes;
    if (cls.empty()) {
        cls.push_back({Bank::Temp, 0, 64});
    }
    LoweringScratch s;
    Lowering lowering{insts, par_copies, cls, s};
    lowering.skip_auto = skip_invalid_auto;
    lowering.split_pairs = split_pairs;
    lowering.dual_issue = dual_issue;
    lowering.last_phase_alone = last_phase_alone;
    lowering.scratch_sa = scratch_sa;
    lowering.scratch_vertex = scratch_vertex;
    lowering.is_fragment = is_fragment;
    lowering.temp_only_quads = temp_only_quads;
    lowering.occupancy = occupancy;
    return lowering.Run(e, level);
}

} // namespace Usse::Ir
