/*
 * Copyright 2026 Azahar Emulator Project
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#include <algorithm>
#include <cassert>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <utility>
#include <stdexcept>
#include <string>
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
    void clear() {
        count = 0;
    }
    void push_back(const Ref& r) {
        if (count == items.size()) {
            Fail("more than four registers in an instruction");
        }
        items[count++] = r;
    }
    [[nodiscard]] std::size_t size() const {
        return count;
    }
    [[nodiscard]] bool empty() const {
        return count == 0;
    }
    const Ref& operator[](std::size_t k) const {
        return items[k];
    }
    const Ref* begin() const {
        return items.data();
    }
    const Ref* end() const {
        return items.data() + count;
    }

private:
    std::array<Ref, 4> items{};
    std::size_t count = 0;
};

/// The registers an instruction touches, in a fixed order; `hi` of a four-wide move is
/// unused when `lo` is internal, and a load or sample defines a whole quad.
void Refs(Inst& i, RefList& out) {
    out.clear();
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
        "sta32",    "idf",          "sop2",
        "sop3",     "pack_u8",      "unpack_u8n",
        "mad16",    "comp16",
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

void Builder::Vec16(VecOp op, Dst dst, Src src1, Src src2, Pred pred, bool) {
    if ((dst.mask & ~3u) != 0) {
        Fail("an F16 operation's mask names the pair's two registers");
    }
    Inst& i = Push(Op::Vec16);
    i.u[0] = static_cast<uint8_t>(op);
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

void Builder::PackF16X(Dst dst, Reg src) {
    PackF16(dst, src, src);
    insts.back().b[1] = true;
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
                         uint8_t fconv) {
    Sample2D(dst, coord, sampler_sa, bias, drc, false, fconv, bias != nullptr);
    insts.back().u[2] = 3;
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
                    bool is_signed) {
    Inst& i = Push(Op::MadI32);
    i.ctl = 1;
    i.reg[0] = dst;
    i.reg[1] = src0;
    i.iop[0] = src1;
    i.iop[1] = src2;
    i.u[1] = step;
    i.b[1] = neg2;
    i.u[2] = is_signed ? 1 : 0;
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

/// The virtual quads a program may hold: 64 words of planes (MaxVirtualQuads / 64 a lane).
constexpr uint32_t MaxVirtualQuads = 256;
constexpr unsigned QuadWords = MaxVirtualQuads / 64;
using QuadPlane = std::array<uint64_t, QuadWords>;

/// A lane set of every virtual quad, one plane a lane: bit q of lane[l] is lane l of quad q.
struct QuadLanes {
    std::array<QuadPlane, 4> lane{};

    void Add(uint32_t q, unsigned lanes) {
        for (unsigned l = 0; l < 4; l++) {
            lane[l][q / 64] |= static_cast<uint64_t>((lanes >> l) & 1) << (q % 64);
        }
    }
    uint8_t Of(uint32_t q) const {
        const unsigned w = q / 64, b = q % 64;
        return static_cast<uint8_t>((lane[0][w] >> b & 1) | (lane[1][w] >> b & 1) << 1 |
                                    (lane[2][w] >> b & 1) << 2 | (lane[3][w] >> b & 1) << 3);
    }
    bool operator==(const QuadLanes& o) const {
        return lane == o.lane;
    }
    bool operator!=(const QuadLanes& o) const {
        return !(*this == o);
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
        active.assign(words, 0);
    }
};

struct LoweringScratch {
    std::vector<QuadLanes> live, uses, defs, live_in;
    std::vector<Interval> intervals;
    std::vector<bool> split;
    std::vector<std::array<Interval, 2>> halves;
};

class Lowering {
public:
    Lowering(std::vector<Inst>& insts_, const std::vector<RegClass>& classes_, LoweringScratch& s)
        : insts{insts_}, classes{classes_}, live{s.live}, uses{s.uses}, defs{s.defs},
          live_in{s.live_in}, intervals{s.intervals}, split{s.split}, halves{s.halves} {}

    LowerResult Run(Encoder& e, int level);
    bool skip_auto = false;
    bool split_pairs = false;                              ///< Builder::split_pairs
    bool dual_issue = false;                               ///< Builder::dual_issue
    bool last_phase_alone = false;                         ///< Builder::last_phase_alone
    std::array<int, 6> scratch_sa{-1, -1, -1, -1, -1, -1}; ///< Builder::scratch_sa
    bool scratch_vertex = false;                           ///< Builder::scratch_vertex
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
    void DeadStores();
    void Reloads();
    void HoistLoads(int max_group);
    void HoistLoadsGlobal();
    void CoalesceOutputs();
    void FoldOutputCopy();
    void SinkSampleWaits();
    void ResultsIntoInternal();
    void TwoWideChains();
    std::optional<Src> LoadedSourceOf(std::size_t at, const Src& src) const;
    std::optional<Src> CopiedSourceOf(std::size_t at, const Src& half) const;
    /// Where the instructions write, for the two-wide passes' looks back (LoadedSourceOf,
    /// CopiedSourceOf): each list ascending, so the nearest earlier write is a search, not a
    /// walk back over the program (quadratic over a long one).
    struct WriteIndex {
        std::vector<std::size_t> barriers;
        std::array<std::vector<std::size_t>, 3> internal, internal_loads;
        std::map<uint32_t, std::vector<std::size_t>> pairs; ///< a virtual pair's writes
        std::map<uint32_t, std::vector<std::size_t>> quads; ///< (bank, quad) writes
    };
    std::optional<WriteIndex> writes_at;
    void IndexWrites();
    /// The last entry of `v` before `at`, or SIZE_MAX
    static std::size_t LastBefore(const std::vector<std::size_t>& v, std::size_t at);
    std::size_t LastBarrierBefore(std::size_t at) const;
    static uint32_t QuadKey(const Reg& r) {
        return static_cast<uint32_t>(r.bank) << 16 | QuadOf(r);
    }
    void DirectTwoWide();
    void LoadSources();
    void InternalRegisters();
    void InternalDeadWrites();
    /// Whether internal register `reg`'s lanes `lanes` are read before being fully
    /// rewritten, from instruction `from` on (a label or branch ends the search: the
    /// internal registers never hold a value across one).
    bool InternalRead(std::size_t from, uint8_t reg, uint8_t lanes);
    void Allocate();
    /// Allocate in register pairs (split_pairs): a split quad's halves anywhere, a whole quad
    /// on a 4-aligned base.
    void AllocatePairs();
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
    const std::vector<RegClass>& classes;
    uint32_t quad_count = 0;
    /// live[i].Of(q): the lanes of virtual quad q live after instruction i has executed.
    std::vector<QuadLanes>& live;
    std::vector<QuadLanes>& uses;
    std::vector<QuadLanes>& defs;
    std::vector<QuadLanes>& live_in;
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
        // Pairs: (lo, hi), or the one pair of four F16 lanes; an internal source is whole. A
        // PackF16X reads lo's first register alone.
        if (inst.op == Op::PackF16 && inst.b[1] && inst.reg[0].bank != Bank::Internal) {
            f(inst.reg[0], 0x1);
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
    case Op::UnpackInt:
        f(inst.reg[1], 0x3); // a lane of the 64-bit pair at the register
        return;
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
    case Op::Vec16:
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
    for (std::size_t i = 0; i < n; i++) {
        if (insts[i].op == Op::Label) {
            const auto label = static_cast<std::size_t>(insts[i].label);
            if (label >= label_at.size()) {
                label_at.resize(label + 1, SIZE_MAX);
            }
            label_at[label] = i;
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

    // Per instruction and quad: the lanes read and the lanes written outright. A
    // predicated write keeps the old lanes alive, so it reads them and defines nothing.
    uses.assign(n, {});
    defs.assign(n, {});
    // the lanes each instruction writes, predicated or not (reached, below)
    std::vector<QuadLanes> writes(n);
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
        Refs(inst, refs);
        for (const Ref& r : refs) {
            if (!IsVirtual(*r.reg) || !r.def) {
                continue;
            }
            const uint32_t q = QuadOf(*r.reg);
            const uint8_t lanes = WriteLanes(inst, *r.reg);
            writes[i].Add(q, lanes);
            if (inst.pred == Pred::None) {
                defs[i].Add(q, lanes);
            } else {
                uses[i].Add(q, lanes);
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
                uses[i].Add(QuadOf(r), lanes & 0xf);
                if ((lanes >> 4) != 0 && QuadOf(r) + 1 < quad_count) {
                    uses[i].Add(QuadOf(r) + 1, lanes >> 4);
                }
                if (pairs) {
                    touch(r, regs);
                }
            });
        } else {
            for (const Ref& r : refs) {
                if (IsVirtual(*r.reg) && !r.def) {
                    uses[i].Add(QuadOf(*r.reg), ReadLanes(*r.reg));
                }
            }
        }
    }

    live.assign(n, {});
    live_in.assign(n, {});
    bool changed = true;
    while (changed) {
        changed = false;
        for (std::size_t i = n; i-- > 0;) {
            std::size_t succ[2];
            const int count = successors(i, succ);
            QuadLanes out;
            for (int s = 0; s < count; s++) {
                for (int l = 0; l < 4; l++) {
                    for (unsigned w = 0; w < QuadWords; w++) {
                        out.lane[l][w] |= live_in[succ[s]].lane[l][w];
                    }
                }
            }
            if (out != live[i]) {
                live[i] = out;
                changed = true;
            }
            QuadLanes in;
            for (int l = 0; l < 4; l++) {
                for (unsigned w = 0; w < QuadWords; w++) {
                    in.lane[l][w] = uses[i].lane[l][w] | (out.lane[l][w] & ~defs[i].lane[l][w]);
                }
            }
            if (in != live_in[i]) {
                live_in[i] = in;
                changed = true;
            }
        }
    }

    // Lanes no write reaches hold nothing: an operand reading a whole pair or quad of which
    // only part was written keeps the rest live from the program's start otherwise (the
    // evaluation draw's variants: every quad live at once). Forward: the lanes some write
    // reaches before (reached_in) and after (reached_out) each instruction.
    std::vector<QuadLanes> reached_in(n), reached_out(n);
    for (bool grew = true; grew;) {
        grew = false;
        for (std::size_t i = 0; i < n; i++) {
            QuadLanes out;
            for (int l = 0; l < 4; l++) {
                for (unsigned w = 0; w < QuadWords; w++) {
                    out.lane[l][w] = reached_in[i].lane[l][w] | writes[i].lane[l][w];
                }
            }
            if (out != reached_out[i]) {
                reached_out[i] = out;
                grew = true;
            }
            std::size_t succ[2];
            const int count = successors(i, succ);
            for (int k = 0; k < count; k++) {
                for (int l = 0; l < 4; l++) {
                    for (unsigned w = 0; w < QuadWords; w++) {
                        const uint64_t more = out.lane[l][w] & ~reached_in[succ[k]].lane[l][w];
                        if (more != 0) {
                            reached_in[succ[k]].lane[l][w] |= more;
                            grew = true;
                        }
                    }
                }
            }
        }
    }

    intervals.resize(quad_count);
    halves.resize(pairs ? quad_count : 0);
    QuadPlane split_quads{};
    for (uint32_t q = 0; q < quad_count; q++) {
        intervals[q].Reset((n + 63) / 64);
        if (pairs) {
            halves[q][0].Reset((n + 63) / 64);
            halves[q][1].Reset((n + 63) / 64);
            split_quads[q / 64] |= static_cast<uint64_t>(split[q]) << (q % 64);
        }
    }
    const auto mark = [](Interval& iv, std::size_t i, bool used) {
        iv.start = std::min(iv.start, i);
        iv.end = std::max(iv.end, i);
        iv.used = iv.used || used;
        iv.active[i / 64] |= 1ull << (i % 64);
    };
    for (std::size_t i = 0; i < n; i++) {
        for (unsigned w = 0; w < QuadWords; w++) {
            std::array<uint64_t, 4> lanes;
            for (int l = 0; l < 4; l++) {
                lanes[l] = uses[i].lane[l][w] | defs[i].lane[l][w] |
                           (live_in[i].lane[l][w] & reached_in[i].lane[l][w]) |
                           (live[i].lane[l][w] & reached_out[i].lane[l][w]);
            }
            const std::array<uint64_t, 4> used{uses[i].lane[0][w], uses[i].lane[1][w],
                                               uses[i].lane[2][w], uses[i].lane[3][w]};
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
        if (inst.op == Op::Lda32 || inst.op == Op::Sample2D || inst.op == Op::MadI16 ||
            inst.op == Op::MadI32 || inst.op == Op::DepthF || inst.op == Op::UnpackInt ||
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
        if (inst.op == Op::DepthF && IsVirtual(inst.reg[0])) {
            intervals[QuadOf(inst.reg[0])].temp_only = true;
        }
        // a replaced level: source 2 in the temporaries (Encoder::Sample)
        if (inst.op == Op::Sample2D && inst.b[0] && !inst.grad && IsVirtual(inst.src[0].reg)) {
            intervals[QuadOf(inst.src[0].reg)].temp_only = true;
        }
        if (inst.op == Op::Mad2 && IsVirtual(inst.src[0].reg)) {
            intervals[QuadOf(inst.src[0].reg)].temp_or_pa = true;
        }
        if (inst.op == Op::Sop3 && IsVirtual(inst.xreg[1])) {
            intervals[QuadOf(inst.xreg[1])].temp_or_pa = true;
        }
        if (inst.op == Op::Sample2D && inst.reg_state && IsVirtual(inst.xreg[0])) {
            intervals[QuadOf(inst.xreg[0])].temp_or_pa = true;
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

void Lowering::DeadStores() {
    RefList refs;
    std::vector<Inst> kept;
    kept.reserve(insts.size());
    for (std::size_t i = 0; i < insts.size(); i++) {
        Inst& inst = insts[i];
        bool dead = false;
        if (PureWrite(inst)) {
            Refs(inst, refs);
            for (const Ref& r : refs) {
                if (r.def) {
                    dead = IsVirtual(*r.reg) &&
                           (live[i].Of(QuadOf(*r.reg)) & WriteLanes(inst, *r.reg)) == 0;
                }
            }
        }
        if (!dead) {
            kept.push_back(inst);
        }
    }
    insts.swap(kept);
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

void Lowering::InternalDeadWrites() {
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
    insts.swap(kept);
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
std::optional<Src> HalfSource(const Src& src, int h, bool second) {
    const Ch c0 = src.swz[2 * h];
    const Ch c1 = src.swz[2 * h + 1];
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

void Lowering::HoistLoadsGlobal() {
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
        return;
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
        return;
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
}

void Lowering::HoistLoads(int max_group) {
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
        return;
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
        return;
    }
    insts.swap(out);
}

void Lowering::IndexWrites() {
    WriteIndex w;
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
                auto& v = w.pairs[r.reg->n & ~1u];
                if (v.empty() || v.back() != j) {
                    v.push_back(j);
                }
            }
            auto& q = w.quads[QuadKey(*r.reg)];
            if (q.empty() || q.back() != j) {
                q.push_back(j);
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
    const auto it = writes_at->quads.find(QuadKey(loaded.reg));
    if (it != writes_at->quads.end()) {
        const std::size_t k = LastBefore(it->second, at);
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
    const auto pw = writes_at->pairs.find(pair);
    const std::size_t bar = LastBarrierBefore(at);
    const std::size_t j = pw == writes_at->pairs.end() ? SIZE_MAX : LastBefore(pw->second, at);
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
            const auto sw = writes_at->pairs.find(static_cast<uint32_t>(d.src[0].reg.n & ~1u));
            if (sw != writes_at->pairs.end()) {
                const std::size_t k = LastBefore(sw->second, at);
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
    const auto reads_reg = [](Inst& inst, uint8_t k, RefList& rr) {
        Refs(inst, rr);
        for (const Ref& r : rr) {
            if (!r.def && r.reg->bank == Bank::Internal && r.reg->n == k) {
                return true;
            }
        }
        return false;
    };
    const auto writes_reg = [](Inst& inst, uint8_t k, RefList& rr) {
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
                    for (auto* x : {&s0, &s1, &s2}) {
                        if (*x) {
                            if (const auto copied = CopiedSourceOf(links[li], **x)) {
                                *x = copied;
                            }
                        }
                    }
                    uint64_t code;
                    const auto legal = [&](const std::optional<Src>& x) {
                        return x && x->reg.bank != Bank::Const && x->reg.bank != Bank::Internal &&
                               Encoder::Mad2Swizzle(x->swz, code);
                    };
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
                    for (auto* x : {&a, &b}) {
                        if (*x) {
                            if (const auto copied = CopiedSourceOf(links[li], **x)) {
                                *x = copied;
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
            const auto a = HalfSource(inst.src[0], h, false);
            const auto b = HalfSource(is_mad ? broadcast(inst.src[1]) : inst.src[1], h, !is_mad);
            std::optional<Src> c;
            if (is_mad) {
                c = HalfSource(broadcast(inst.src[2]), h, false);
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
                        const auto half = HalfSource(eff, h, false);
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
                    // is a bank src0 cannot take.
                    for (auto* x : {&s1, &s2}) {
                        if (*x) {
                            if (const auto copied = CopiedSourceOf(i, **x)) {
                                *x = copied;
                            }
                        }
                    }
                    if (s0) {
                        if (const auto copied = CopiedSourceOf(i, *s0);
                            copied && (copied->reg.bank == Bank::PrimAttr ||
                                       copied->reg.bank == Bank::Virtual ||
                                       copied->reg.bank == Bank::Temp)) {
                            s0 = copied;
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
    case Op::Vec16:
        f(inst.src[0].reg, LanesRead(inst, inst.src[0], inst.dst.mask));
        f(inst.src[1].reg, LanesRead(inst, inst.src[1], inst.dst.mask));
        break;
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
    case Op::UnpackInt:
        f(inst.reg[1], 1);
        break;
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

void Lowering::InternalRegisters() {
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

    std::vector<Inst> kept;
    kept.reserve(n);
    for (std::size_t i = 0; i < n; i++) {
        Inst& inst = insts[i];
        Refs(inst, refs);
        for (int x = 0; x < static_cast<int>(refs.size()); x++) {
            const int name = new_name[i * 8 + x];
            if (name >= 0) {
                refs[x].reg->n = static_cast<uint16_t>(name);
            }
        }
        if (!drop[i]) {
            kept.push_back(inst);
        }
    }
    insts.swap(kept);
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
                                    (home.bank == Bank::PrimAttr && home.n + top >= pa_count);
            if (past_half || past_temps) {
                Fail(std::string("a ") + what + " of v" + std::to_string(r.n) + " reaches " +
                     std::to_string(top) + " registers past its home " + std::to_string(home.n) +
                     (past_half ? ", out of its split quad's half" : "") +
                     (past_temps ? ", past the " + std::to_string(temp_count) + " temporaries and " +
                                       std::to_string(pa_count) + " primary attributes"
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

void Lowering::ResultsIntoInternal() {
    // A quad assembled lane by lane (dots, single-lane moves) only to be loaded whole into
    // an internal register, and dead afterwards, is assembled in that register instead:
    // `dot.f32 i1.x, sa12.xyzw, i0.xyzw` is how the compiler writes a matrix multiply.
    // The register must be untouched between the first lane and the load, and no
    // barrier may lie between.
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
        if (live[m].Of(q) != 0) {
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
    std::vector<Inst> kept;
    for (std::size_t i = 0; i < insts.size(); i++) {
        if (!drop[i]) {
            kept.push_back(insts[i]);
        }
    }
    insts.swap(kept);
}

void Lowering::CoalesceOutputs() {
    // An epilogue move of a whole virtual pair into an output pair, with the virtual
    // pair dead afterwards and nothing reading the quad across the pair boundary, is a
    // rename: the pair is the output pair throughout, the move goes, and every write
    // lands in place (the compiler's `mad.f32 o8.xy, pa4.xy, sa36.xy, sa38.xy`).
    RefList refs;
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
        const uint32_t q = QuadOf(move.src[0].reg);
        bool ok = true;
        for (std::size_t i = 0; i < insts.size() && ok; i++) {
            Inst& inst = insts[i];
            if (i == m) {
                continue;
            }
            if (inst.op == Op::Lda32 || inst.op == Op::Sample2D || inst.op == Op::MoveF32x4 ||
                inst.op == Op::PackF16) {
                // Loads and samples cannot land in outputs; four-wide moves read pairs
                // as registers we do not retarget here.
                Refs(inst, refs);
                for (const Ref& r : refs) {
                    ok &= !(r.reg->bank == Bank::Virtual && QuadOf(*r.reg) == q);
                }
                continue;
            }
            Refs(inst, refs);
            for (const Ref& r : refs) {
                if (r.reg->bank == Bank::Output && (r.reg->n & ~1) == o && i < m) {
                    ok = false; // the output pair is in use before the move
                }
                if (r.reg->bank != Bank::Virtual || QuadOf(*r.reg) != q) {
                    continue;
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
                uint8_t mask = 0xf;
                switch (inst.op) {
                case Op::Vec:
                case Op::Vec16:
                case Op::MoveInternal:
                case Op::CondMove:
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
        for (std::size_t i = 0; i < insts.size(); i++) {
            Refs(insts[i], refs);
            for (const Ref& r : refs) {
                if (r.reg->bank == Bank::Virtual && (r.reg->n & ~1) == p) {
                    *r.reg = Reg::O(static_cast<uint8_t>(o + (r.reg->n & 1)));
                }
            }
        }
        drop[m] = true;
        coalesced_outputs.insert(o / 4);
    }
    std::vector<Inst> kept;
    for (std::size_t i = 0; i < insts.size(); i++) {
        if (!drop[i]) {
            kept.push_back(insts[i]);
        }
    }
    insts.swap(kept);
}

void Lowering::SinkSampleWaits() {
    // Move each Wdf/WdfVertex for preceding Sample2D(s) past independent ALU
    // instructions, guarding both RAW/WAW on Sample2D destinations and WAR on
    // Sample2D source registers (coord, lod/grad, state) read asynchronously.
    if (insts.size() < 3) {
        return;
    }
    RefList refs;
    std::size_t i = 0;
    while (i < insts.size()) {
        const Op op = insts[i].op;
        if (op != Op::Wdf && op != Op::WdfVertex) {
            i++;
            continue;
        }
        const uint8_t drc = insts[i].u[0];
        std::vector<std::pair<Bank, uint16_t>> dst_regs;
        std::vector<std::pair<Bank, uint16_t>> src_regs;
        auto add_range = [](std::vector<std::pair<Bank, uint16_t>>& vec, Reg r, uint16_t nwords) {
            if (r.bank != Bank::Temp && r.bank != Bank::PrimAttr) {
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
                has_other_mem = true;
                break;
            }
            if (IsBarrier(p)) {
                break;
            }
        }
        if (dst_regs.empty() || has_other_mem) {
            i++;
            continue;
        }
        auto overlaps = [](const std::vector<std::pair<Bank, uint16_t>>& vec, Reg r) {
            if (r.bank != Bank::Temp && r.bank != Bank::PrimAttr) {
                return false;
            }
            for (const auto& wr : vec) {
                if (wr.first == r.bank && wr.second >= r.n && wr.second < r.n + 4) {
                    return true;
                }
            }
            return false;
        };
        auto blocks_sink = [&](const Inst& inst) {
            if (IsBarrier(inst) || inst.op == Op::KillUnlessP1 || inst.op == Op::DepthF ||
                inst.op == Op::NopAfterKill || inst.op == Op::EndVertex) {
                return true;
            }
            Refs(const_cast<Inst&>(inst), refs);
            for (const Ref& r : refs) {
                // Any read or write to a sampled destination blocks sinking (RAW/WAW).
                if (overlaps(dst_regs, *r.reg)) {
                    return true;
                }
                // Any write to a register asynchronously read by Sample2D blocks sinking (WAR).
                if (r.def && overlaps(src_regs, *r.reg)) {
                    return true;
                }
            }
            return false;
        };
        std::size_t j = i + 1;
        while (j < insts.size() && !blocks_sink(insts[j])) {
            j++;
        }
        if (j > i + 1) {
            Inst w = insts[i];
            insts.erase(insts.begin() + static_cast<std::ptrdiff_t>(i));
            insts.insert(insts.begin() + static_cast<std::ptrdiff_t>(j - 1), w);
            i = j;
        } else {
            i++;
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
            Refs(inst, refs);
            for (const Ref& r : refs) {
                if (in_q(*r.reg)) {
                    r.reg->n = static_cast<uint16_t>(4 * tc + (r.reg->n & 3));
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
    // Linear scan as Allocate, over register pairs: a split quad's halves each take any free
    // pair, a whole quad two neighbouring free pairs. An even base is all a quad needs: the wide
    // unified-store source numbers registers in 64-bit units, and a read's result starts on a
    // 64-bit boundary.
    const std::size_t words = (insts.size() + 63) / 64;
    struct Slot {
        Reg base;
        std::vector<uint64_t> taken;
    };
    std::vector<std::vector<Slot>> slots(classes.size());
    // Each primary attribute's last reference, read or write (the colour's pack into pa0 at
    // the end), four registers from the one an operand names: an input pair is busy until then.
    std::array<std::size_t, 128> pa_last;
    pa_last.fill(SIZE_MAX);
    {
        RefList refs;
        for (std::size_t i = 0; i < insts.size(); i++) {
            Refs(insts[i], refs);
            for (const Ref& r : refs) {
                if (r.reg->bank == Bank::PrimAttr) {
                    for (unsigned k = 0; k < 4 && r.reg->n + k < pa_last.size(); k++) {
                        pa_last[r.reg->n + k] = i;
                    }
                }
            }
        }
        // A loop reads its inputs again each round: an input referenced inside a loop (a
        // label and a later branch back to it) is busy until that branch.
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
        std::array<std::size_t, 128> pa_first;
        pa_first.fill(SIZE_MAX);
        for (std::size_t i = 0; i < insts.size() && !loops.empty(); i++) {
            Refs(insts[i], refs);
            for (const Ref& r : refs) {
                if (r.reg->bank == Bank::PrimAttr) {
                    for (unsigned k = 0; k < 4 && r.reg->n + k < pa_first.size(); k++) {
                        pa_first[r.reg->n + k] = std::min(pa_first[r.reg->n + k], i);
                    }
                }
            }
        }
        for (std::size_t k = 0; k < pa_last.size(); k++) {
            for (const auto& [top, back] : loops) {
                if (pa_last[k] != SIZE_MAX && pa_first[k] <= back && pa_last[k] >= top &&
                    pa_last[k] < back) {
                    pa_last[k] = back;
                }
            }
        }
    }
    for (std::size_t c = 0; c < classes.size(); c++) {
        if (classes[c].bank != Bank::Temp && classes[c].bank != Bank::PrimAttr) {
            Fail("pairs: a class of temporaries or primary attributes only");
        }
        for (uint32_t r = classes[c].first; r + 2 <= classes[c].end; r += 2) {
            Slot slot{Reg{classes[c].bank, static_cast<uint16_t>(r)}, std::vector<uint64_t>(words, 0)};
            if (classes[c].inputs) {
                std::size_t last = SIZE_MAX;
                for (const uint32_t k : {r, r + 1}) {
                    if (pa_last[k] != SIZE_MAX) {
                        last = last == SIZE_MAX ? pa_last[k] : std::max(last, pa_last[k]);
                    }
                }
                for (std::size_t i = 0; last != SIZE_MAX && i <= last; i++) {
                    slot.taken[i / 64] |= 1ull << (i % 64);
                }
            }
            slots[c].push_back(std::move(slot));
        }
    }
    struct Unit {
        Interval* iv;
        uint32_t regs; // 4 a whole quad, 2 a pair
        uint16_t first; // its first virtual register
    };
    std::vector<Unit> units;
    for (uint32_t q = 0; q < quad_count; q++) {
        if (split[q]) {
            for (uint32_t h = 0; h < 2; h++) {
                if (halves[q][h].start != SIZE_MAX) {
                    units.push_back({&halves[q][h], 2, static_cast<uint16_t>(q * 4 + h * 2)});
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
    const auto free_over = [&](const Slot& s, const Interval& iv) {
        for (std::size_t w = 0; w < words; w++) {
            if ((s.taken[w] & iv.active[w]) != 0) {
                return false;
            }
        }
        return true;
    };
    const auto take = [&](Slot& s, const Interval& iv) {
        for (std::size_t w = 0; w < words; w++) {
            s.taken[w] |= iv.active[w];
        }
    };
    for (const Unit& u : units) {
        Interval& iv = *u.iv;
        bool placed = false;
        for (std::size_t c = 0; c < classes.size() && !placed; c++) {
            if (iv.end >= classes[c].until || (iv.temp_only && classes[c].bank != Bank::Temp)) {
                continue;
            }
            std::vector<Slot>& ss = slots[c];
            for (std::size_t k = 0; k < ss.size() && !placed; k++) {
                if (u.regs == 2) {
                    if (free_over(ss[k], iv)) {
                        take(ss[k], iv);
                        iv.home = ss[k].base;
                        placed = true;
                    }
                } else if (k + 1 < ss.size() && free_over(ss[k], iv) && free_over(ss[k + 1], iv)) {
                    take(ss[k], iv);
                    take(ss[k + 1], iv);
                    iv.home = ss[k].base;
                    placed = true;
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
        if (iv.home->bank == Bank::Temp) {
            temp_count = std::max<uint32_t>(temp_count, iv.home->n + u.regs);
        } else {
            pa_count = std::max<uint32_t>(pa_count, iv.home->n + u.regs);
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
            take(halves[q][0], 2, q);
            take(halves[q][1], 2, q);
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
    std::set<std::pair<int, int>> needed; // (bank, register); internal: (bank, 4 * n + lane)
    RefList refs;
    bool predicates = false;
    const auto regs_of = [](const Reg& r, uint8_t mask, std::vector<std::pair<int, int>>& out) {
        out.clear();
        for (int k = 0; k < 4; k++) {
            if (mask & (1 << k)) {
                out.push_back(r.bank == Bank::Internal
                                  ? std::pair{static_cast<int>(r.bank), 4 * r.n + k}
                                  : std::pair{static_cast<int>(r.bank), r.n + k});
            }
        }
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
        case Op::Mad16:
        case Op::Comp16:
            return inst.dst.mask; // the registers (Builder::Vec16)
        case Op::Sample2D:
            return inst.dst.mask;
        case Op::Lda32:
            return static_cast<uint8_t>((1u << std::min<unsigned>(inst.u[1], 4)) - 1);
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
    std::vector<std::pair<int, int>> regs;
    const auto pred_n = [](Pred p) {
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
            regs_of(Map(s->reg), 0xf, regs);
            needed.insert(regs.begin(), regs.end());
        }
    };
    if (branches) {
        for (const Inst& inst : insts) {
            if (derivative(inst)) {
                need_sources(inst);
            }
        }
        // A branch has no SKIPINV bit, so an invalid instance branches on its own predicates:
        // what decides a branch runs in every instance, or that instance would branch on a stale
        // predicate (and could stay in a loop), as Sony's compiler keeps the loop counter's
        // operations. So do the reads that need their neighbours (above). Without an order to
        // follow around the loops, any write to a register such an instruction reads is kept,
        // until nothing changes.
        std::set<int> preds;
        for (const Inst& inst : insts) {
            if (inst.op == Op::Br && inst.pred != Pred::None) {
                preds.insert(pred_n(inst.pred));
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
                            (inst.op == Op::Test && preds.count(inst.u[1]) != 0);
                for (const Ref& r : refs) {
                    if (r.def) {
                        regs_of(Map(*r.reg), written(inst, Map(*r.reg), false), regs);
                        for (const auto& k : regs) {
                            keep = keep || needed.count(k) != 0;
                        }
                    }
                }
                if (!keep) {
                    continue;
                }
                skip[n] = false;
                changed = true;
                for (const Ref& r : refs) {
                    if (!r.def || inst.pred != Pred::None) {
                        regs_of(Map(*r.reg), 0xf, regs);
                        needed.insert(regs.begin(), regs.end());
                    }
                }
                if (inst.pred != Pred::None) {
                    preds.insert(pred_n(inst.pred));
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
            if (r.def) {
                regs_of(Map(*r.reg), written(inst, Map(*r.reg), false), regs);
                for (const auto& k : regs) {
                    keep = keep || needed.count(k) != 0;
                }
            }
        }
        if (!keep) {
            continue;
        }
        skip[n] = false;
        for (const Ref& r : refs) {
            if (r.def && inst.pred == Pred::None) {
                regs_of(Map(*r.reg), written(inst, Map(*r.reg), true), regs);
                for (const auto& k : regs) {
                    needed.erase(k);
                }
            }
        }
        for (const Ref& r : refs) {
            if (!r.def || inst.pred != Pred::None) {
                regs_of(Map(*r.reg), 0xf, regs);
                needed.insert(regs.begin(), regs.end());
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
    // An F32 operation as a dual-issue word can hold it, its registers placed.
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
            const Src& one = out.src[1];
            if (op == VecOp::Mul && one.reg.bank == Bank::Const && one.reg.n == 2 &&
                one.swz == XXXX && one.mod == Mod::None) {
                out.kind = DualOp::Kind::Mov; // times one: the operand itself
                out.count = 1;
            } else {
                out.kind = op == VecOp::Mul   ? DualOp::Kind::Mul
                           : op == VecOp::Add ? DualOp::Kind::Add
                                              : DualOp::Kind::Frc;
            }
            return true;
        }
        case Op::Mad:
            out.kind = DualOp::Kind::Mad;
            out.src = {S(i.src[0]), S(i.src[1]), S(i.src[2])};
            out.count = 3;
            out.vec4 = i.b[0];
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
    // Whether `b` reads nothing `a` writes and they write apart: then the two in one word,
    // each reading before either writes, are the two in a row.
    const auto dual_apart = [](const DualOp& a, const DualOp& b) {
        const auto word = [](const Reg& r, unsigned lane) {
            return static_cast<int>(r.bank) << 16 |
                   static_cast<int>(r.bank == Bank::Internal ? r.n * 4 + lane : r.n + lane);
        };
        std::array<int, 4> written{};
        unsigned count = 0;
        for (unsigned l = 0; l < 4; l++) {
            if (a.dst.mask >> l & 1) {
                written[count++] = word(a.dst.reg, l);
            }
        }
        const auto hits = [&](int w) {
            return std::find(written.begin(), written.begin() + count, w) !=
                   written.begin() + count;
        };
        for (unsigned l = 0; l < 4; l++) {
            if ((b.dst.mask >> l & 1) && hits(word(b.dst.reg, l))) {
                return false;
            }
        }
        const uint8_t lanes = b.kind == DualOp::Kind::Dot ? (b.vec4 ? 0xf : 0x7) : b.dst.mask;
        for (unsigned k = 0; k < b.count; k++) {
            const Src& src = b.src[k];
            if (src.reg.bank == Bank::Const) {
                continue;
            }
            for (unsigned l = 0; l < 4; l++) {
                if ((lanes >> l & 1) && src.swz[l] <= Ch::W &&
                    hits(word(src.reg, static_cast<unsigned>(src.swz[l])))) {
                    return false;
                }
            }
        }
        return true;
    };
    // The internal lanes live after each instruction (none across a barrier: the emitters keep none
    // there). A dual-issue word has no NOSCHED bit, and the hardware does not take it as set: the
    // boundary after the word that follows it is left unguarded, and an internal register live
    // across it is lost when the pipe runs another task there (docs/sgxd/usse.md).
    // A pair is made only where nothing internal is live after its second instruction (which may
    // encode as more than one word: the word after the pair can be its own second half) nor after
    // the next two (which may be a pair themselves).
    std::vector<uint16_t> internal_live_after(insts.size(), 0);
    {
        uint16_t live = 0;
        RefList scratch;
        for (std::size_t m = insts.size(); m-- > 0;) {
            internal_live_after[m] = live;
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
    }
    const auto guarded = [&](std::size_t n) {
        return internal_live_after[n + 1] == 0 &&
               (n + 2 >= insts.size() || internal_live_after[n + 2] == 0) &&
               (n + 3 >= insts.size() || internal_live_after[n + 3] == 0);
    };
    // 1-instruction lookahead: if insts[n] can dual-issue with insts[n+2] and
    // insts[n+1] is independent of insts[n+2] (no barrier, no register overlap),
    // swap insts[n+1] and insts[n+2] so the emitter pairs them.
    if (dual_issue && insts.size() >= 3) {
        RefList r1, r2;
        auto disjoint_insts = [&](std::size_t a, std::size_t b) {
            const Inst& ia = insts[a];
            const Inst& ib = insts[b];
            if (IsBarrier(ia) || IsBarrier(ib) || ia.sync || ib.sync ||
                ia.pred != Pred::None || ib.pred != Pred::None ||
                ia.op == Op::KillUnlessP1 || ib.op == Op::KillUnlessP1 ||
                ia.op == Op::DepthF || ib.op == Op::DepthF ||
                ia.op == Op::Test || ib.op == Op::Test ||
                ia.op == Op::EndVertex || ib.op == Op::EndVertex) {
                return false;
            }
            Refs(const_cast<Inst&>(ia), r1);
            Refs(const_cast<Inst&>(ib), r2);
            for (const Ref& x : r1) {
                if (x.reg->bank == Bank::Internal) {
                    return false;
                }
                if (x.reg->bank == Bank::Const) {
                    continue;
                }
                for (const Ref& y : r2) {
                    if (y.reg->bank == Bank::Internal) {
                        return false;
                    }
                    if ((x.def || y.def) && x.reg->bank == y.reg->bank &&
                        x.reg->n < y.reg->n + 4 && y.reg->n < x.reg->n + 4) {
                        return false;
                    }
                }
            }
            return true;
        };
        for (std::size_t n = 0; n + 2 < insts.size(); n++) {
            DualOp d0, d1, d2;
            if (insts[n].sync || !dual_of(insts[n], d0)) {
                continue;
            }
            if ((!skip_auto || skip[n] == skip[n + 1]) && !insts[n + 1].sync &&
                dual_of(insts[n + 1], d1) && dual_apart(d0, d1)) {
                n++;
                continue;
            }
            if ((!skip_auto || (skip[n] == skip[n + 2] && skip[n + 1] == skip[n + 2])) &&
                !insts[n + 2].sync && internal_live_after[n] == 0 &&
                internal_live_after[n + 1] == 0 && internal_live_after[n + 2] == 0 &&
                dual_of(insts[n + 2], d2) && dual_apart(d0, d2) &&
                disjoint_insts(n + 1, n + 2)) {
                std::swap(insts[n + 1], insts[n + 2]);
                n++;
            }
        }
    }
    for (std::size_t n = 0; n < insts.size(); n++) {
        const Inst& i = insts[n];
        if (skip_auto) {
            e.skip_invalid = skip[n];
        }
        e.sync_start = i.sync && i.op == Op::Vec;
        if (dual_issue && n + 1 < insts.size() && (!skip_auto || skip[n] == skip[n + 1]) &&
            !i.sync && !insts[n + 1].sync && guarded(n)) {
            DualOp first, second;
            if (dual_of(i, first) && dual_of(insts[n + 1], second) && dual_apart(first, second) &&
                e.Dual(first, second)) {
                n++;
                continue;
            }
        }
        switch (i.op) {
        case Op::Phas:
            e.Phas(i.b[0], i.u[0]);
            break;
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
            e.Vec16(static_cast<VecOp>(i.u[0]), D(i.dst), S(i.src[0]), S(i.src[1]), i.pred);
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
                e.MoveF32x4(D(i.dst), Map(i.reg[0]), Map(i.reg[1]));
            }
            break;
        case Op::PackF16:
            e.PackF16(D(i.dst), Map(i.reg[0]), Map(i.reg[1]), false,
                      i.b[1] ? PackSelBroadcast(0) : PackSelIdentity);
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
                             i.b[0] ? &lod : nullptr, static_cast<uint8_t>(i.ctl));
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
                        i.u[2] != 0);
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
    for (Inst& i : insts) {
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
    // The first tier only places the registers (spilling as needed): microseconds, and
    // the program the draw waits for. The second tier, off the drawing thread for programs
    // that draw a lot, runs the optimising passes first. Hoisting loads lengthens live
    // ranges; when the registers then do not fit, the program is lowered again without
    // it. The first tier places registers by each quad's hull (Hulls): no dataflow.
    std::vector<Inst> original;
    if (level >= 2) {
        original = insts;
    }
    const uint32_t original_quads = quad_count;
    // The intervals and sets stay: Liveness makes them again in place.
    const auto reset = [&] {
        insts = original;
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
    const auto lower = [&](int hoist) {
      for (;;) {
        if (level >= 2) {
            for (const uint32_t q : spill_set) {
                SpillQuad(q);
            }
            // The dead stores by the lanes each operand reads (as the allocator places them): a
            // read of a quad's first register is not a read of the rest (the U8 zero beside white).
            Liveness(true);
            DeadStores();
            Dump("input");
            if (hoist >= 2) {
                if (hoist == 3) {
                    HoistLoadsGlobal();
                    Dump("hoist global");
                }
                HoistLoads(hoist);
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
            ResultsIntoInternal();
            Dump("results into internal");
            InternalRegisters();
            Dump("internal registers");
            // The chains that pass forms (a mad reading the previous mad's register) end
            // in a mad plus its moves out: the two-wide pass again for those tails.
            DirectTwoWide();
            Dump("two-wide again");
            InternalDeadWrites();
            Liveness(true);
            DeadStores();
            Dump("final");
        }
        // The first tier spills in place (it runs no passes); the second lowers again from
        // its input with the quad added to the spill set.
        bool again = false;
        for (;;) {
            if (level < 2) {
                Hulls();
            } else {
                Liveness(split_pairs);
            }
            try {
                if (split_pairs) {
                    AllocatePairs();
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
      }
        if (level >= 2) {
            FoldOutputCopy();
            SinkSampleWaits();
        }
    };
    if (level >= 2 && occupancy) {
        // The lowering with the most instances is kept as it ended, and encoded from that.
        struct Kept {
            std::vector<Inst> insts;
            uint32_t quad_count = 0;
            std::vector<QuadLanes> live, uses, defs, live_in;
            std::vector<Interval> intervals;
            std::vector<bool> split;
            std::vector<std::array<Interval, 2>> halves;
            std::set<uint32_t> coalesced_outputs;
            uint32_t spilled = 0, temp_count = 0, pa_count = 0, peak_live = 0, peak_at = 0;
            std::vector<uint16_t> peak_regs;
            uint32_t spill_slots = 0;
            int scratch_quad = -1, scratch_addr = -1;
            std::vector<bool> no_spill;
        };
        const auto swap_state = [this](Kept& k) {
            std::swap(insts, k.insts);
            std::swap(quad_count, k.quad_count);
            std::swap(live, k.live);
            std::swap(uses, k.uses);
            std::swap(defs, k.defs);
            std::swap(live_in, k.live_in);
            std::swap(intervals, k.intervals);
            std::swap(split, k.split);
            std::swap(halves, k.halves);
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
        for (const int hoist : {3, 2, 1}) {
            try {
                lower(hoist);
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
    CheckInternals();
    CheckTemps();
    LowerResult result;
    result.temp_count = temp_count;
    result.phase_temps = PhaseTemps();
    result.peak_live = peak_live;
    result.peak_at = peak_at;
    result.peak_regs = peak_regs;
    result.pa_count = pa_count;
    result.spilled = spilled;
    result.scratch_bytes = spill_slots * 16;
    Encode(e, result);
    return result;
}

} // Anonymous namespace

LowerResult Builder::Lower(Encoder& e, int level) {
    e.skip_invalid = skip_invalid;
    e.secondary = secondary;
    std::vector<RegClass> cls = classes;
    if (cls.empty()) {
        cls.push_back({Bank::Temp, 0, 64});
    }
    LoweringScratch s;
    Lowering lowering{insts, cls, s};
    lowering.skip_auto = skip_invalid_auto;
    lowering.split_pairs = split_pairs;
    lowering.dual_issue = dual_issue;
    lowering.last_phase_alone = last_phase_alone;
    lowering.scratch_sa = scratch_sa;
    lowering.scratch_vertex = scratch_vertex;
    lowering.occupancy = occupancy;
    return lowering.Run(e, level);
}

} // namespace Usse::Ir
