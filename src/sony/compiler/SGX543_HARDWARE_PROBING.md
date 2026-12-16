# SGX543MP4+ (PS Vita) Hardware Probing & Verification Guide

This guide documents what to verify on real PS Vita silicon (SGX543MP4+, 4 cores × 4 USSE2 pipes) when validating recent `sgx_gxp_cc` optimizations and when implementing the remaining ISA features needed to match or beat Sony's `psp2cgc.dll` across all shaders.

> **Why `psp2shaderperf.dll` alone is not enough:** Sony's offline analyzer validates USSE2 instruction encoding, bank/register counts, and static hazards, and reports straight-line cycle estimates. It does **not** simulate multi-task pipe interleaving, `NOSCHED` deschedule windows, `SKIPINV` data-cache faults, ISP depth/kill feedback timing, or actual per-pixel silicon issue rate. Every item below must be checked on hardware (or a multi-task full-screen Vita draw, not just a single-task microtest).

---

## Baseline Status (Pass 10 + Uniform Conditional Bias Hoisting)

Against Sony `psp2cgc.dll` across the 40-shader DSVita suite (`psp2shaderperf.dll`):
* **Total straight-line cycles:** `1,968.0` vs. Sony `2,330.5` (**0.84×**, −362.5 cycles; **0.90× geomean**, **0.95× median**)
* **Per-shader standing:** **40 / 40 ≤ Sony** (25 faster, 15 tied, **0 slower**)
* **Primary USSE2 instructions:** `2,869` vs. Sony `2,920` (**0.983×**, −51 ins)
* **Total GXP binary size:** `44,244 B` vs. Sony `45,224 B` (**0.98×**, −980 B)
* **Temp registers:** `4.7` avg (`188` total) vs. Sony `6.6` avg (`264` total) (**0.71×**)

Every shader in the 40-shader DSVita suite now matches or beats Sony while keeping the hardware-required `min(depth, 1.0)` clamp before `depthf`.

---

## Part 1: Recent Optimizations to Smoke-Test on Real Vita Hardware First

These changes are already committed and pass `psp2shaderperf.dll` with 0 errors and 0 warnings, matching Sony's emitted patterns in raw GXP binaries, but should be explicitly verified under full-screen multi-task rendering on a PS Vita:

### 1. Conditional Post-`PHAS` `NOP` Removal (`04be1a6`)
* **What changed:** Removed unconditional `e.Nop()` after opening `e.Phas(...)` and after Phase-1 `e.Phas(true)` following `kill`/`depthf` `nop.end`. `Lowering::Encode()` now emits `NOP(nosched=1)` after `Op::Phas` only when the first emitted instruction writes `Bank::Internal`.
* **What to watch for on hardware:**
  * Sparse single-pixel or 2×2-block corruption/flicker on draws with high occupancy (many concurrent tasks per pipe) — the classic signature of a missing `NOSCHED` guard on `i0..i2`.
  * Verify specifically on:
    * `overlay_frag` (`cnt=1`, bare `PHAS` with 0 body instructions) — confirm `sceGxmShaderPatcher` appends the output/blend move cleanly and renders identical output.
    * Punch-through (`text_frag`, `bg_frag_display_3d`, `render_frag_z_alpha`, `bg_frag_text_4bpp`) and depth-feedback (`render_frag_w_*`) shaders where Phase 1 begins immediately after `nop.end; phas` with no intervening `nop`.
    * `SampleRate()` shaders (which kept their Phase-0 `e.Nop()` before `NopAfterKill()`).

### 2. No-`i0` `p1 = true` Initialization (`04be1a6`)
* **What changed:** Multi-kill fragment shaders (`bg_frag_affine`, `bg_frag_affine_extended`, `bg_frag_bitmap`, `bg_frag_text_8bpp`, `obj_frag_4bpp`, `obj_frag_8bpp`, `obj_frag_bitmap`, `render_frag_w_alpha`) now open with `cmp.eq.f32 p1, {0}, {0}` (`VTST` with both sources in `Bank::Const` / `FPCONSTANT` entry 0) instead of `mov i0.x, {0}; cmp.eq.f32 p1, i0.x, {0}`.
* **What to watch for on hardware:**
  * Verify `VTST` accepts two `FPCONSTANT` sources (`src1_bank = Const, src2_bank = Const`) on real SGX543 silicon with no bank-conflict hazard or silently false `p1`.
  * Failure symptom: entire 2D BG/OBJ layers or alpha-tested 3D geometry disappearing (all pixels killed because `p1` stayed `0`).

### 3. Hardware F16 PDS Texture Sampling (`b2e542d`)
* **What changed:** `overlay_frag` and `merge_frag` now request `tex2D<half4>` from the PDS (`pa_words = 2`, descriptor `w3 = 0x20`, `pa0..pa1`) instead of `tex2D<float4>` (`pa_words = 4`, `w3 = 0x30`), and `merge_frag` updates alpha in place via `pack.f16.f32 pa0.---w, sa0.---x`.
* **What to watch for on hardware:**
  * Verify `pa0.---w` partial-mask `VPCK` (`mask = 0x8`) preserves the existing F16 `r, g, b` halves in `pa0` and low half of `pa1` without corrupting lane `z` (`pa1` low 16 bits).
  * Verify F16 PDS sampling produces exact colors on `RGBA8888`, `RGB565`, and `A8` textures bound to `overlay_frag` and `merge_frag` under `libgxm` / `vitaGL`.

### 4. Direct `pack.f16.f32 pa0.xyzw, i2.xyzw` and 1-op `ffloor` / 3-op `ftrunc` (`b2e542d`)
* **What changed:**
  * `FragmentEnd()` now encodes `pack.f16.f32 pa0.xyzw, i2.xyzw` directly from `i2` (matching `ra_frag` in Sony's output) instead of spilling `i2` to a temporary quad.
  * `ffloor(x)` emits `frc.f32 i2, {0}, sa` with `Mod::Neg` (using `frc(a, b) = a - floor(b)` so `frc(0, b) = -floor(b)`), and `ftrunc(x)` emits `frc(0, |a|); max; min`.
* **What to watch for on hardware:**
  * Verify `frc.f32 i2, {0}, x` handles exact integers (`0.0`, `1.0`, `255.0`), negative values (`-0.5`, `-1.0`, `-1.5`), and `-0.0` cleanly on `vram_display_frag` and any shader using `floor()`/`trunc()`.
  * Verify `text_frag` (`mul.f32 i2.xyzw, pa0.111x, {1,1,1,1}; pack.f16.f32 pa0.xyzw, i2.xyzw`) has `NOSCHED` set on the instruction *preceding* `mul i2` (`3: mul.f32 pa0.x, pa0.x, sa0.x`) so `i2` cannot be lost before `pack.f16`.

### 5. `Lo16OnlyUses()` + `MadI32` in GXP `UniformLoad` (`04be1a6`)
* **What changed:** `f2i32`/`f2u32` feeding only `lo16` consumers (such as `render_frag_*`'s toon/fog table index into `mad.i32 r4.x, r0.lo16, 0x10.lo16, sa4.x`) skips `shl 16; asr 16` / `and 0xffff`.
* **What to watch for on hardware:**
  * Confirm `pack.s16.f32` / `pack.u16.f32` leaves the low 16 bits intact and `mad.i32` (`I32MAD` with `src0` 16-bit mode) ignores the upper 16 bits of `r0` regardless of prior garbage in `r0[31:16]`.
  * Verify signed negative inputs to `pack.s16.f32` + `mad.i32` (if any shader passes negative indices) vs. clamped non-negative indices (`0..31` in `render_frag_*`).

### 6. `index1` (`IL`) Dynamic SA Indexing (`SetIndex1` / `ReadSaIndexed`, Pass 10)
* **Encoding verified from `PVR_PSP2` (`sgxvec34usedefs.h`, `useasm.c`, `usedisasm.c`) and Sony `obj_vert.gxp` (`w[37..39]`):**
  * **Write `index1`:** `I16MAD` (`op1 = 20`, `mode = 2`, `src1_format = 1`, `src2_format = 1`) with `dest_bank_ext = 1`, `dest_bank = 2` (`EURASIA_USE1_D1EXTBANK_INDEX`), `dest_n = 1` (`index1` / `USEREG_INDEX_L`), computing `index1 = src0.lo16 * mul + base_sa`.
  * **Read `sa[index1 + off]` (`off` in `0..31`):** `VBW OR` (`op1 = 10`, `op2 = 1`) with `src1_ext = 1`, `src1_bank = 0` (`SGXVEC_USE0_S1EXTBANK_INDEXED_IL`), `src1_n = (3 << 5) | off` (`3 = EURASIA_USE_INDEX_BANK_SECATTR`), `src2 = #0`.
  * Emitted atomically via `Op::LoadSaIndexed` in `obj_vert` (`SizeLookup[12]`, cutting `obj_vert` from `154.0 → 140.0` cycles, beating Sony's `145.0`) and `bg_vert_bitmap`.
* **What to watch for on hardware:**
  * Verify `SizeLookup[12]` sprite dimensions and `bg_vert_bitmap` affine dimensions match Sony's output pixel-for-pixel across all 12 OBJ shape/size combinations.
  * Confirm whether `index1` survives a deschedule between `SetIndex1` and `ReadSaIndexed` under heavy multi-task concurrency (our `Op::LoadSaIndexed` keeps them adjacent, but if `index1` behaves like `i0..i2` and needs `NOSCHED` across `SetIndex1 → ReadSaIndexed`, sprite sizes would flicker on multi-task draws — if observed, add a `NOSCHED` guard on the word preceding `SetIndex1` / on `SetIndex1`).
  * Verify `ContainerData` literal placement for `s->constant_data` under `libgxm` / `vitaGL` (contiguous `SGX_SA_LITERAL` words starting at `const_data_sa`).

### 7. Cross-Bank F32 `VPCK` Pair Move (`MoveF32x2`, Pass 10)
* **Encoding verified from `PVR_PSP2` (`sgxvec34usedefs.h:754–770`) and Sony `blend_3d_vert.gxp` (`w[2] = 0x40c00d8db1020105`):**
  * `VPCK` (`op1 = 8`, `dest_fmt = 6`, `src_fmt = 6`, `dst.mask = 0x3`) with `lo` and `hi` in different unified-store banks (one in `Bank::SecAttr`), `C0SSEL = c0 & 1` (lane 0..1 of `lo`), `C1SSEL = 2 + (c1 & 1)` (lane 0..1 of `hi`).
  * Used in `blend_3d_vert` (`8.0 → 7.0` cyc, tying Sony) and `blend_vert` (`8.0 → 7.0` cyc, beating Sony's `8.0`).
* **What to watch for on hardware:**
  * Verify `o8.xy` (`masterBrightAddr`) and `o6.xy` (`bldCntAlphaYAddr`) in `blend_3d_vert` and `blend_vert` receive the exact `(pa, sa)` / `(o, sa)` lanes without swapping or reading stale sibling words.

### 8. Predicated `VECNONMAD` & `IMA32` (`MatchPredAlu`, Pass 10) + Uniform Conditional Bias Hoisting
* **Encoding verified from `PVR_PSP2` (`sgxvec34usedefs.h:188`, `sgxima32usedefs.h`) and Sony `render_frag_w_no_tex.gxp` (`w[22]`) / `obj_vert.gxp` (`w[57]`):**
  * Full 3-bit `EPRED` (`Pred::P2`, bits `58:56`) on `VECNONMAD` (`add.f32`, `mul.f32`) and `I32MAD2` (`mad.u32.s0`).
  * Used in `obj_vert` (predicated `oamX -= 512`, `oamY -= 256`, `1.0 - pos.x/y`), 2D shaders, and general `bcsel` ops; for uniform-conditioned `y + u_k` (`render_frag_w_*`'s W-depth bias), `fold_gxp_affine_fma_instr` rewrites `bcsel(u_cond, y + u_k, y) → y + bcsel(u_cond, u_k, 0.0)` so `FindSecHoist` runs the select once per draw in the secondary program and `nir_opt_algebraic` fuses the bias into `mad.f32`.
* **What to watch for on hardware:**
  * Confirm predicated `add.f32` / `mad.u32.s0` with `Pred::P2` leaves the destination untouched when `p2 == 0` across both uniform and divergent 2×2 pixel blocks (including under `SKIPINV = 1`).
  * Verify `render_frag_w_*`'s hoisted secondary depth bias (`sa14.y`) selects `0.0` vs. `-255.0 / 16777215.0` accurately when toggling `polygonAttrs & 0x80` across consecutive draws.

---

## Part 2: Optional Future Hardware Probes (Beyond 40 / 40 Parity)

With **40 / 40 shaders ≤ Sony**, these remaining probes are optional throughput wins for widening our lead on integer-heavy and depth-feedback shaders:

### 1. `depthf` Clamping on `gl_FragDepth` (`render_frag_w_*`, optional −1.0 cyc)
* **What Sony does:** Sony's `render_frag_w_*` shaders do **not** emit `min.f32 r0.x, pa0.x, {1}` before `depthf r0`, whereas `sgx_nir.c`'s `clamp_frag_depth` keeps it.
* **Known hardware evidence (`psp2-lle/docs/sgx/evidence.md:149`, `android-fragdepth`):**
  * On real SGX543 hardware, depths `< 0.0` clamped to `0.0`, while depths `> 1.0` were **not** clamped by hardware and failed `dEQP-GLES3 fbo.depth depth_write_clamp` / `depth_test_clamp` without the explicit `min(d, 1.0)`.
* **What to probe / decide:**
  * **Keep `min(d, 1.0)` for GLES/Vulkan conformance** (and by default in GXP mode, since all 3 `render_frag_w_*` shaders already beat Sony with the clamp enabled).
  * Only consider an opt-in `--no-clamp-depth` flag if Vita hardware testing confirms `depthf > 1.0` is safe for the target app's depth range.

### 2. Optional Future Throughput Probes (Beyond Parity)
* **Hardware 5-bit shift-count masking:** Probe whether `shr.u32` / `shl.u32` / `asr.u32` masks dynamic shift counts to 5 bits (`& 0x1f`) in silicon or returns `0` for counts `>= 32` (as `sgx_vec.cpp:3433` currently assumes). If hardware masks to 5 bits, we can drop the remaining explicit `and r, sa, 0x1f` before variable-count shifts in `bg_frag_*` and `obj_frag_*`.
* **Native 16-bit (`i16`/`u16`) & 8-bit (`u8`/`fx8`) integer pipeline:** `PVR_PSP2` provides the exact encodings for dual 16-bit ops (`shr.u16`, `asr.u16`, `mad.i16`) and 8-bit/16-bit `VTST` (`ALUSEL = 1`, `cmp.*.u8`, `cmp.*.i16`). Probe upper-bit masking (`hi[31:8]` / `hi[31:16]`) on silicon before wiring them in for further gains on `obj_vert`, `obj_frag_4bpp`, and `bg_frag_text_4bpp`.
* **`VMAD2` short predication (`hi[25:24]`):** `sgxvec34usedefs.h:112` defines `SGXVEC_USE1_VECMAD_SVPRED_SHIFT = 24` (`0 = none, 1 = p0, 2 = !p0`). Probe on silicon before removing the `Fail("usse: vmad2 predication is unverified")` guard in `usse_encoder.cpp:1246`.

---

## Part 3: Known SGX543 Silicon Traps (Do Not Regress)

Cross-check every new optimization against these hardware-proven failure modes from `psp2-lle/docs/sgx/`:

1. **Dual-issue (`DVEC3`/`DVEC4`) has NO `NOSCHED` bit in pixel tasks:** The boundary after the instruction *following* a dual-issue word is unguarded. Never pair an instruction into `Dual` if any `i0..i2` lane is live past `n + 1` (or `n + 2` / `n + 3`). Single-task microtests will **not** catch this — only full-screen multi-task pixel draws do.
2. **Every `NOSCHED` bit has a 1-instruction lookahead:** Setting `NOSCHED` on word `k` guards the boundary after word `k + 1`. Always verify `FinishNosched()` after any pass that inserts/removes words near `PHAS`, `Label`, `Br`, `Wdf`, or `Dual`.
3. **`SKIPINV` consistency across `mad.i32` / `lda32` and per-sample tasks:** Never clear `SKIPINV` on `lda32` while setting it on its address `mad.i32` (invalid instances dereference stale addresses and fault the data cache at page 0). In per-sample tasks, every register-writing instruction must set `SKIPINV = 1`.
4. **Phase-count limit:** Three phases or a second `kill` in Phase 1 locks the GPU. Every discard/depth-feedback shader must have at most one `kill` or `depthf` ending Phase 0 with `nop.end`.
5. **Unified-store occupancy cliff:** The unified store is 3,328 registers per core (`0x900` left to tasks under `libgxm`). Watch `pa_count + temp_count` alongside cycle count — saving 1 cycle at the cost of crossing an occupancy bucket (e.g., jumping from 8 to 12 temps) can be a net wall-clock loss on silicon.
6. **Hardware counters vs. `psp2shaderperf.dll`:** Measure real frame times on Vita (or SGX performance counter group 1, counter 0: USSE fragment-instructions, ~3.8× scaling per `psp2-lle/docs/sgx/performance.md`) on full-screen opaque + blended draws; `psp2shaderperf.dll` straight-line cycle counts ignore texture cache latency, memory stalls, and branch divergence.

---

## Part 4: Compiler CPU Profile & Runtime Compilation Notes (ARM Cortex-A9)

Measured in-process across all 40 DSVita shaders (`b2e542d`, x86_64 host, 5-run median, excluding process spawn):

| Pipeline Stage | 40-Shader Sum | Share | Avg / Shader | Largest (`blend_frag_top`, 286 ins) |
|---|---:|---:|---:|---:|
| `spirv_to_nir` | 10.10 ms | 16.0% | 0.25 ms | 0.53 ms |
| Reflection + basic NIR opt | 12.28 ms | 19.5% | 0.31 ms | 0.88 ms |
| `sgx_nir_prepare_gxp` | 10.18 ms | 16.1% | 0.25 ms | 1.28 ms |
| `sgx_compile` (`Tx::Run` + sec) | 9.75 ms | 15.5% | 0.24 ms | 0.56 ms |
| `sgx_compile` (`Lowering::Run`) | 20.74 ms | 32.9% | 0.52 ms | 1.77 ms |
| **Total in-process** | **63.07 ms** | **100%** | **1.58 ms** | **5.02 ms** |

Top passes inside `Lowering::Run` (`20.74 ms` total across 40 shaders):
1. **`AllocateGraph()`:** `4.35 ms` (`21.0%`; `0.56 ms` on `blend_frag_top`) — no quadratic blowup.
2. **`Liveness()`:** `3.66 ms` (`17.7%`; `0.30 ms` on `blend_frag_top`) — runs 2–3× per shader.
3. **`CoalesceVirtualMoves()`:** `3.55 ms` (`17.1%`) — largest single optimization target if on-device Vita ARM Cortex-A9 runtime compile latency needs trimming.
4. **`DirectTwoWide()`:** `2.21 ms` (`10.7%`) — runs twice per shader.
5. **`TwoWideChains()`:** `1.44 ms` (`6.9%`) and **`Encode()`:** `1.34 ms` (`6.5%`).

On PS Vita's ARM Cortex-A9 (typically ~15–25× slower per core than host x86_64), this projects to roughly **25–40 ms average** and **75–125 ms** for the largest fragment shader at `level = 2` (fast enough for pipeline-cached runtime Vulkan/GLES compilation, with `level = 1` available as an ultra-fast fallback).
