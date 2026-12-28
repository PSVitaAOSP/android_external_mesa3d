/*
 * Copyright © 2026 Willi Ye
 * SPDX-License-Identifier: MIT
 *
 * Draws and renders for the SGX543MP4+; see psp2sgx_render.h.
 *
 * A job is one render of one framebuffer.  Each draw adds
 *   - its fragment programs' PDS programs: a secondary one that loads the
 *     secondary attributes (constants, texture state) and a primary one
 *     that issues the varying iterators and starts the fragment program;
 *   - the MTE state packet (ISP words, the fragment PDS pointers, viewport,
 *     output layout) with the PDS program that loads it into attributes and
 *     starts the USSE program that emits it to the MTE;
 *   - the vertex program's secondary PDS program and its vertex PDS program,
 *     which fetches the attributes of each vertex and starts the vertex
 *     program;
 *   - the control stream blocks that run them: a state block for the MTE
 *     state, one for the vertex secondaries, and the index list.
 * The render closes the stream (a dummy secondary block, the terminate
 * state block, the terminate word), and emits the register operations of
 * the TA pass (set up the tiling engine, reset the scene, start the VDM,
 * wait) and the 3D pass (set up the ISP, the background object that starts
 * every tile from the clear colour or from the target's contents, and the
 * pixel event program that writes finished tiles through the pixel back
 * end, start, wait).  The parameter buffer is the kernel's, for every
 * context: it adds the DPM's free lists, state slots and deallocation.
 *
 * Provenance marks: (a) seen on a Vita (DevKit or Sony's driver traced or
 * captured), (b) the SGX DDK for this core, (c) inferred.  The research
 * notes behind them are in device/sony/vita/docs/gpu-driver.md.
 */
#include <assert.h>
#include <errno.h>
#include <limits.h>
#include <poll.h>
#include "drm-uapi/drm.h"
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

#include "util/log.h"
#include "util/simple_mtx.h"
#include "util/u_debug.h"
#include "util/u_math.h"
#include "util/u_memory.h"

#include "psp2sgx_bo.h"
#include "psp2sgx_context.h"
#include "drm-uapi/psp2sgx_drm.h"
#include "psp2sgx_formats.h"
#include "psp2sgx_job.h"
#include "psp2sgx_pds.h"
#include "psp2sgx_render.h"
#include "psp2sgx_resource.h"
#include "psp2sgx_screen.h"
#include "psp2sgx_state.h"
#include "sgx_compiler.h"
#include "sgx_usse.h"

/* ------------------------------------------------------------ registers */

/* Bank 0: writes reach every core, reads come from core 0 (a) */
#define R_EVENT_HOST_CLEAR2             0x0114
#define R_EVENT_STATUS2                 0x0118
#define R_EVENT_STATUS                  0x012c
#define R_EVENT_HOST_CLEAR              0x0134
#define R_DOUBLE_PIXEL_PARTITIONS       0x0148
#define R_VDM_START                     0x0200
#define R_TE_AA                         0x0204
#define R_TE_MTILE1                     0x0208
#define R_TE_MTILE2                     0x020c
#define R_TE_SCREEN                     0x0210
#define R_TE_MTILE                      0x0214
#define R_TE_PSG                        0x0218
#define R_TE_PSGREGION_BASE             0x021c
#define R_TE_TPC_BASE                   0x0220
#define R_TE_TPCCONTROL                 0x0224
#define R_VDM_CTRL_STREAM_BASE          0x0238
#define R_MTE_CTRL                      0x023c
#define R_MTE_WCOMPARE                  0x0240
#define R_MTE_WCLAMP                    0x0244
#define R_MTE_SCREEN                    0x0248
#define R_MTE_OTPM_OP                   0x024c
#define R_MTE_MULTISAMPLECTL            0x0250
#define R_TE_STATE                      0x0274
#define R_TE_RGNHDR_INIT                0x0380
#define R_MTE_FIXED_POINT               0x0388
#define R_PIXELBE                       0x0400
#define R_ISP_RENDER                    0x0404
#define R_ISP_RGN_BASE                  0x0408
#define R_ISP_RENDBOX1                  0x040c
#define R_ISP_RENDBOX2                  0x0410
#define R_ISP_IPFMISC                   0x0414
#define R_ISP_OGL_MODE                  0x0418
#define R_ISP_PERPENDICULAR             0x041c
#define R_ISP_CULLVALUE                 0x0420
#define R_ISP_DBIAS                     0x0424
#define R_ISP_START_RENDER              0x0428
#define R_3D_AA_MODE                    0x042c
#define R_4KX4K_RENDER                  0x044c
#define R_ISP_ZLSCTL                    0x0480
#define R_ISP_ZLOAD_BASE                0x0484
#define R_ISP_ZSTORE_BASE               0x0488
#define R_ISP_STENCIL_LOAD_BASE         0x048c
#define R_ISP_STENCIL_STORE_BASE        0x0490
#define R_ISP_BGOBJDEPTH                0x04b8
#define R_ISP_BGOBJ                     0x04bc
#define R_ISP_VISREGBASE                0x04c0
#define R_ISP_BGOBJTAG                  0x04c4
#define R_ISP_MULTISAMPLECTL            0x04c8
#define R_ISP_MULTISAMPLECTL2           0x04cc
#define R_ISP_TAGCTRL                   0x04dc
#define R_ISP_ZLS_EXTZ_RGN_BASE         0x050c
#define R_PDS_PP_INDEPENDANT_STATE      0x0ae8
#define R_ISP_MTILE1                    0x0520
#define R_ISP_MTILE2                    0x0524
#define R_ISP_MTILE                     0x0528
#define R_DPM_STATE_CONTEXT_ID          0x0630
#define R_DPM_TASK_STATE                0x0694
#define R_DPM_TASK_CONTROL              0x0698
#define R_DPM_MTILE_ABORTED             0x0750
#define R_EVENT_PIXEL_PDS_EXEC          0x0a5c
#define R_EVENT_PIXEL_PDS_DATA          0x0a60
#define R_EVENT_PIXEL_PDS_INFO          0x0a64

/* Master bank (sgxmpdefs.h) */
#define R_MASTER_EVENT_STATUS           0x412c
#define R_MASTER_EVENT_HOST_CLEAR       0x4134
#define R_MASTER_VDM_PIM                0x435c
#define R_MASTER_VDM_PIM_STATUS         0x4360
#define R_MASTER_DPM_TASK_DPLIST        0x4368
#define R_MASTER_DPM_DPLIST_STATUS      0x436c
#define R_MASTER_DPM_DPLIST_CLEAR       0x4370
#define R_MASTER_ISP_RGN_BASE(core)     (0x4510 + ((core) - 1) * 4)
#define R_MASTER_ISP_RGN                0x451c
#define R_MASTER_DPM_PROACTIVE_PIM_SPEC 0x4800

/* A core's own copy of a register (psp2sgx_regs.h SGX_CORE_BANK) */
#define R_CORE(core, reg)               (0x8000 + (core) * 0x4000 + (reg))
#define NUM_CORES                       4

/* EVENT_STATUS bits (sgx543defs.h) */
#define EV_DPM_3D_MEM_FREE              0x00000001
#define EV_DPM_STATE_CLEAR              0x00000040
#define EV_DPM_CONTROL_CLEAR            0x00000200
#define EV_TPC_FLUSH                    0x00000400
#define EV_TA_FINISHED                  0x00002000
#define EV_PIXELBE_END_RENDER           0x00040000
#define EV_OTPM_INV                     0x00100000
/* EVENT_STATUS2 bits */
#define EV2_TE_RGNHDR_INIT_COMPLETE     0x00000020

/* ------------------------------------------------------------ constants */

#define BG_SLOTS                32      /* two a render: its own, the reload */
#define BG_SLOT_BYTES           128
/* ISP_ZLSCTL's store (ZSTOREEN, FORCEZSTORE, SSTOREEN, MSTOREEN, the format) and load fields */
#define ZLS_STORE_BITS          0x070e0004u
#define ZLS_LOAD_BITS           0x00e0e002u
#define VDM_GUARD_BYTES         256     /* VDM read-ahead (b: buffers.c) */
#define VDM_CHUNK_BYTES         16384   /* direct WC GPU chunk per VDM_LINK */
#define MAX_STRIDES             7       /* DS1 temporaries 50..62 */
#define PDS_TEMP_START          48      /* a bank's first temporary word */
/* MUL source 1 input register halves (the DDK's EURASIA_PDS_MUL_SRC1_*) */
#define PDS_IR0L                0
#define PDS_IR0H                1
#define PDS_IR1L                2
#define STATE_WORDS             24      /* the full MTE state packet */
#define EOT_CACHE_SIZE          64

/* VDM block words (sgxdefs.h, SGX543 layout) */
#define VDM_LINK                (0u << 30)      /* the next word's address >> 2 */
#define INDIRECT_LINE           128     /* at least an SLC line */
#define VDM_STATE               (1u << 30)
#define VDM_INDEXLIST           (2u << 30)
#define VDM_TERMINATE           0xc0000000u
#define VDM_LASTTASK            (1u << 29)
#define VDMS_SD                 (1u << 25)
#define VDMS_MTE_EMIT           (1u << 17)
#define VDMS_USEPIPE(n)         ((uint32_t)(n) << 13)
#define VDMS_USEPIPE_ALL        VDMS_USEPIPE(7)
#define VDMS_PARTITIONS(n)      ((uint32_t)(n) << 9)
#define VDMS_SECONDARY          (1u << 8)
#define VDMI_PRES2              (1u << 22)
#define VDMI_PRES3              (1u << 23)
#define VDMI_PRES45             (1u << 24)
#define VDMI_IDXSIZE32          (1u << 24)
#define VDMI_BATCH_INCREMENT    (1u << 8)

/* MTE state packet */
#define ISPA_PASSTYPE(n)        ((uint32_t)(n) << 25)
#define ISPA_DCMP(n)            ((uint32_t)(n) << 22)
#define ISPA_DWRITEDIS          (1u << 20)
#define ISPA_OBJTYPE(n)         ((uint32_t)(n) << 15)
#define ISPA_BPRES              (1u << 9)
#define ISPA_CPRES              (1u << 8)       /* the object's ISP C word counts */
#define ISPA_2SIDED             (1u << 11)      /* back faces take words 4-6 (b) */
#define ISPA_TAGWRITEDIS        (1u << 21)      /* never shaded */
/* the visibility test as libgxm sets it (the DDK's VISTEST_IN_MEMORY
 * layout): count into counter (A 13:12, B 11:0) */
#define ISPA_VISTEST            (1u << 14)
#define ISPA_VISREGHI(n)        (((uint32_t)(n) >> 12) << 12)
#define ISPB_VISREGLO(n)        ((uint32_t)(n) & 0xfff)
#define ISPC_STENCIL_OFF        0x0e000000u     /* (a)(b) */
/* a mask update's covered samples take its stencil test's result as their
 * mask: NEVER clears it, ALWAYS sets it; the compare mask keeps the word
 * from being 0 (Sony's; the SGX hardware notes) */
#define ISPC_MASK_CLEAR         0x0000ff00u
#define ISPC_MASK_SET           0x0e00ff00u
#define PDS_PTR_MSB_SEC         (1u << 14)
#define PDS_PTR_MSB_PRIM        (1u << 13)
#define OUTSELECTS_WPRESENT     (1u << 12)
#define OUTSELECTS_SIZE         (1u << 8)
#define MTECTRL_WCLAMPEN        (1u << 15)

/* DOUT words */
#define DOUTU1_PERINSTANCE      (1u << 0)       /* instances run on their own */
#define DOUTU1_SDSOFT           (1u << 1)
#define DOUTU1_ITERATORSDEP     (1u << 2)
#define DOUTU1_TEXTUREDEP       (1u << 3)
#define DOUTI_TEXISSUE_TC(n)    ((uint32_t)(n))
#define DOUTI_TEXISSUE_NONE     15u
#define DOUTI_TEXPROJ_RHW       (1u << 8)
#define DOUTI_TEXLASTISSUE      (1u << 11)
#define DOUTI_USEISSUE_TC(n)    ((uint32_t)(n) << 12)
#define DOUTI_USEISSUE_NONE     (15u << 12)
#define DOUTI_USEISSUE_POSITION (13u << 12)
#define DOUTI_USEDIM_2D         (1u << 22)
#define DOUTI_USEDIM_4D         (3u << 22)
#define DOUTI_USEPERSPECTIVE    (1u << 24)
#define DOUTI_USELASTISSUE      (1u << 25)
#define DOUTI_GOURAUD           (3u << 26)
#define DOUTI_USEFORMAT_F16     (1u << 29)

/* Fixed USSE words */
#define USSE_SKIPINV            (0x00800000ull << 32)   /* EURASIA_USE1_SKIPINV */
#define USSE_PHAS_END           0xfa4c070000000000ull   /* (b) PHAS, END */
#define USSE_EMITMTE_STATE      0xfb2f4000a0200000ull   /* (a)(b) */
#define USSE_EMITPIX_EOT        0xfb24000001200082ull   /* (b) */
/* the emit's sideband (low word bits 27:22) bit 0, SCALE_AA: each pixel the
 * average of its samples; the EOT form carries TILERELATIVE (bit 2), so with
 * it the sideband is libgxm's 5 (a: fw trace msaa2x-trace) */
#define USSE_EMIT_SCALE_AA      (1ull << 22)
#define USSE_EMITPIX_EOR        0xfb26000081200000ull   /* (b) */

/* The BRN31988 workaround every state copy and dummy fragment program
 * starts with: nop; and.tstnz p0; (p0) ldad; wdf (b, and Sony's copy
 * programs (a)) */
static const uint64_t brn31988[4] = {
   0xf800094000000000ull, 0x48830280a00c0000ull,
   0xe9833084a0000000ull, 0xf920000000000000ull,
};

/* The pixel event PDS program's code (DDK pixelevent.asm, extended
 * sources): on end of tile, start the EOT program with IR0 as DOUTU word
 * 2; on end of render, the EOR program; otherwise the PTOFF program (b) */
static const uint32_t pixel_event_code[13] = {
   0x93800003, 0x07020185, 0xaf000000, 0x9480000b, 0xcf088230,
   0x87600000, 0xcf800630, 0xc7600830, 0x10000a60, 0x07600b05,
   0xaf000000, 0x07041185, 0xaf000000,
};

/* ------------------------------------------------------------ statics */

struct eot_entry {
   uint32_t words[6];
   bool scale_aa;
   uint32_t va;
   struct psp2sgx_bo *chunk;
};

struct psp2sgx_render_statics {
   /* vertex code base */
   uint32_t dummy_vs;
   uint32_t copy_state;         /* MTE state copy of STATE_WORDS words */
   uint32_t copy_terminate;     /* of the 2 terminate words */
   /* fragment code base */
   uint32_t dummy_fs;           /* the BRN31988 dummy */
   uint32_t bg_fs;              /* mov o0, sa0 */
   uint32_t bg_load_fs;         /* mov o0, pa0 */
   uint32_t eor, ptoff;
   /* the chunks holding the above, a stage each: listed in every render, which a dying
    * process's last jobs need mapped after its handles close */
   struct psp2sgx_bo *chunk[2];
   struct eot_entry eot[EOT_CACHE_SIZE];
   unsigned num_eot;
   simple_mtx_t lock;
};

static uint32_t
upload(struct psp2sgx_screen *screen, unsigned stage, const uint64_t *code,
       unsigned n, struct psp2sgx_bo **chunk)
{
   /* one phase each: no marker to place */
   return psp2sgx_upload_code(screen, stage, code, n * 8, 0, chunk);
}

/* a static program, in the stage's one chunk of them */
static uint32_t
upload_static(struct psp2sgx_screen *screen, unsigned stage, const uint64_t *code,
              unsigned n)
{
   struct psp2sgx_render_statics *s = screen->render;
   struct psp2sgx_bo *chunk = NULL;
   const uint32_t va = upload(screen, stage, code, n, &chunk);

   if (!va)
      return 0;
   assert(!s->chunk[stage] || s->chunk[stage] == chunk);
   s->chunk[stage] = chunk;
   return va;
}

/* The USSE program that copies n state words from the primary attributes
 * to the outputs and emits them to the MTE (b: USEGenWriteStateEmitProgram;
 * the words match Sony's (a)) */
static unsigned
state_copy_program(uint64_t *code, unsigned n)
{
   unsigned len = 0, done;

   code[len++] = usse_phas_last();
   memcpy(code + len, brn31988, sizeof(brn31988));
   len += 4;
   for (done = 0; done < n; done += 16) {
      unsigned r = MIN2(n - done, 16);

      /* or o[done..], pa[done..], #0, repeat r */
      code[len++] = (uint64_t)(0x50a10009u | (r - 1) << 12) << 32 |
                    (0xa0000000u | done << 21 | done << 7);
   }
   code[len++] = USSE_EMITMTE_STATE;
   return len;
}

bool
psp2sgx_render_screen_init(struct psp2sgx_screen *screen)
{
   struct psp2sgx_render_statics *s = CALLOC_STRUCT(psp2sgx_render_statics);
   uint64_t code[16];
   unsigned n;

   if (!s)
      return false;
   simple_mtx_init(&s->lock, mtx_plain);
   screen->render = s;

   /* dummy programs for the secondary tasks: "all secondary tasks with
    * DMA must have a USSE program executed on them" (b: shader.c) */
   code[0] = USSE_PHAS_END;
   s->dummy_vs = upload_static(screen, 0, code, 1);

   code[0] = usse_phas_last();
   memcpy(code + 1, brn31988, sizeof(brn31988));
   code[5] = usse_nop_end();
   s->dummy_fs = upload_static(screen, 1, code, 6);

   n = state_copy_program(code, STATE_WORDS);
   s->copy_state = upload_static(screen, 0, code, n);
   n = state_copy_program(code, 2);
   s->copy_terminate = upload_static(screen, 0, code, n);

   /* background: the colour the secondary put in sa0 to the output buffer
    * (the or-copy form of the state copy with source bank 3, SA; the word
    * already carries SKIPINV). The DevKit rendered it (b: the Vita emulator
    * pixel-probe run 16) */
   code[0] = usse_phas_last();
   code[1] = 0x50a10009e0000000ull;
   code[2] = usse_nop_end();
   s->bg_fs = upload_static(screen, 1, code, 3);

   /* background that loads the target: the texel the primary's texture
    * issue put in pa0 to the output buffer (the state copy's own or-copy
    * word, source PA). The DevKit ran this word as a pixel program and it
    * copied pa0 to o0 (a: the Vita emulator pixel-probe runs 01-03, OR_O0_PA0) */
   code[0] = usse_phas_last();
   code[1] = 0x50a10009a0000000ull;
   code[2] = usse_nop_end();
   s->bg_load_fs = upload_static(screen, 1, code, 3);

   /* end of render: emit two zero words with FREEP; pixel-time-off: a
    * PHAS with END (b: pixevent.c, words from the DDK generator) */
   code[0] = usse_phas_last();
   code[1] = 0xfca0000000000000ull;
   code[2] = 0xfca0000000200000ull;
   code[3] = USSE_EMITPIX_EOR;
   s->eor = upload_static(screen, 1, code, 4);
   code[0] = USSE_PHAS_END;
   s->ptoff = upload_static(screen, 1, code, 1);

   return s->dummy_vs && s->dummy_fs && s->copy_state && s->copy_terminate &&
          s->bg_fs && s->bg_load_fs && s->eor && s->ptoff;
}

void
psp2sgx_render_screen_fini(struct psp2sgx_screen *screen)
{
   if (!screen->render)
      return;
   simple_mtx_destroy(&screen->render->lock);
   FREE(screen->render);
   screen->render = NULL;
}

/* The end-of-tile program for a set of PBE words: six LIMMs and the emit
 * (b: WriteEndOfTileUSSECode; the words match the DDK generator's), with
 * SCALE_AA for a multisampled render: one averaging emit a tile, its sizes
 * and clip in pixels, as libgxm resolves 2x and 4x (a: fw trace
 * msaa2x-trace; the SGX hardware notes). A render's emits are then all
 * SCALE_AA, so none follows a plain one in the PBE (the mix that hangs).
 * Cached: a program per render target, never freed. */
static uint32_t
eot_program(struct psp2sgx_screen *screen, const uint32_t pbe[6], bool scale_aa,
            struct psp2sgx_bo **chunk)
{
   struct psp2sgx_render_statics *s = screen->render;
   uint64_t code[8];
   uint32_t va = 0;
   unsigned i, n;

   simple_mtx_lock(&s->lock);
   for (i = 0; i < s->num_eot; i++) {
      if (!memcmp(s->eot[i].words, pbe, sizeof(s->eot[i].words)) &&
          s->eot[i].scale_aa == scale_aa) {
         va = s->eot[i].va;
         *chunk = s->eot[i].chunk;
         goto out;
      }
   }
   code[0] = usse_phas_last();
   for (i = 0; i < 6; i++) {
      struct usse_reg r = { USSE_TEMP, (uint8_t)i };

      if (!usse_limm(&code[1 + i], r, pbe[i]))
         goto out;
      code[1 + i] |= USSE_SKIPINV;      /* as the DDK's (b) */
   }
   n = 7;
   code[n++] = USSE_EMITPIX_EOT | (scale_aa ? USSE_EMIT_SCALE_AA : 0);
   va = upload(screen, 1, code, n, chunk);
   if (va) {
      /* the oldest entry makes room; its code stays where it is */
      if (s->num_eot == EOT_CACHE_SIZE) {
         memmove(s->eot, s->eot + 1, (EOT_CACHE_SIZE - 1) * sizeof(s->eot[0]));
         s->num_eot--;
      }
      memcpy(s->eot[s->num_eot].words, pbe, sizeof(s->eot[0].words));
      s->eot[s->num_eot].scale_aa = scale_aa;
      s->eot[s->num_eot].chunk = *chunk;
      s->eot[s->num_eot++].va = va;
   }
out:
   simple_mtx_unlock(&s->lock);
   return va;
}

/* DOUTU word 0 of a program at `va` in the stage's code window */
static uint32_t
doutu0(struct psp2sgx_screen *screen, unsigned stage, uint32_t va,
       unsigned temps)
{
   uint32_t base = stage ? screen->code_fragment_base :
                           screen->code_vertex_base;

   return pds_doutu0(stage, (va - base) >> 3, DIV_ROUND_UP(temps, 4));
}

/* ------------------------------------------------------------ DMS words */

/* The unified store registers the PDS may give to attributes: SGX543 has
 * 3328 (sgxdefs.h EURASIA_USE_NUM_UNIFIED_REGISTERS) less 8 output
 * partitions of 128.  libgxm reads the same number from the kernel driver
 * (g_numUSEAttributeRegisters); Sony's captured pixel DMS words fit it and
 * no budget from 0xa20 up (nskbl_re/sgx_ta_state_words.md). */
#define ATTRIB_REGS     0x900

/* libgxm's CalculatePixelDMSInfo (0x8100ba88, 3.65) (a) for one sample, without
 * its chunk-boundary padding.  It is not the DDK's common/dmscalc: no chunks
 * are held back for vertex secondaries, and the USE task, PDS task and
 * quarter limits leave two and four chunks aside.  The DDK formula with
 * 0x1000 registers asked for PDS tasks up to 1.75 times libgxm's from 12
 * registers a pixel up.  Temporaries count in pairs, as libgxm's
 * caller (0x81013864) rounds them. */
uint32_t
psp2sgx_pixel_dms(unsigned pa, unsigned temps, unsigned sa)
{
   unsigned size = align(pa + align(temps, 2), 4), regs;
   unsigned sa_chunks = DIV_ROUND_UP(sa, 32), use, pds;

   /* Avoid unified-store bank-stride collisions when per-pixel allocation is a
    * multiple of 16 registers (same BRN28249 stride hazard as vertex DMS). */
   if (size && size % 16 == 0 && size < 124)
      size += 4;
   regs = size * 4;

   /* the size in fours has five bits: the compiler keeps a pixel to 124 (sgx_vec.cpp) */
   assert(size <= 124);

   if (!regs)
      return 3u << 15 | sa_chunks << 17;           /* PDS and USE task 16 */

   {
      unsigned chunks = ATTRIB_REGS / 32 - sa_chunks;
      unsigned use_regs = (chunks - 2) / 3 * 32;
      unsigned quarter = (chunks - 4) / 4 * 32;

      use = MAX2(MIN2(use_regs / regs, 4), 1);
      if (quarter < regs) {
         pds = 1;
      } else {
         unsigned use_chunks = DIV_ROUND_UP(regs * use, 32);
         unsigned pds_chunks = chunks - 4 - 2 * (use_chunks - 1);
         unsigned full = pds_chunks / use_chunks;
         unsigned limit = MIN3(quarter / regs, 16, 4 * use);

         pds = use * full + (pds_chunks - use_chunks * full) * 32 / regs;
         pds = MIN2(pds, limit);
      }
   }
   return (pds & 15) << 22 | (use - 1) << 15 | sa_chunks << 17 |
          (size >> 2) << 27;
}

/* libgxm's vertex DMS (0x8100b9a0, 3.65) (a): the input instances that fit a
 * third of the attribute budget less 126 registers and the secondaries,
 * at most 8; temporaries in pairs.  The DDK's BRN28249 padding (a size
 * that is a multiple of 16 grows by 4) is kept: libgxm pads only
 * multiples of 32 and only on a flag, and padding just lowers the count.
 * `one`: a task an instance (a program with atomics, sgx_vec.cpp MemAtomic). */
void
psp2sgx_vertex_dms(unsigned pa, unsigned temps, unsigned sa, unsigned out, bool one,
                   uint32_t *w2, uint32_t *w4, uint32_t *w5)
{
   unsigned in = align(pa + align(temps, 2), 4), max_inst, part, adv;

   if (in && in % 16 == 0)
      in += 4;
   if (in) {
      max_inst = (ATTRIB_REGS - 126 - align(sa, 32)) / 3 / in;
      max_inst = CLAMP(max_inst, 1, 8);
   } else {
      max_inst = 8;
   }
   if (one)
      max_inst = 1;
   out = align(out, 4);
   part = out ? MIN2(128 / out, 16) : 16;
   part = MIN2(part, max_inst);
   adv = MIN2(part, 4) - 1;
   *w2 = (max_inst - 1) << 28;
   *w4 = (part - 1) << 28;
   *w5 = (out >> 2) << 25 | adv << 23 | (in >> 2) << 9;
}

/* ------------------------------------------------------------ helpers */

static uint32_t
fui_(float f)
{
   union { float f; uint32_t u; } v = { .f = f };

   return v.u;
}

/* Writes a PDS program into the job's PDS arena: its address, or 0 */
static uint32_t
put_pds(struct psp2sgx_job *job, const struct pds_builder *b, unsigned align,
        unsigned *units)
{
   uint32_t va;
   void *p;

   if (b->overflow)
      return 0;
   p = psp2sgx_job_alloc(job, true, pds_size(b), align, &va);
   if (!p)
      return 0;
   pds_write(b, p);
   *units = pds_units(b);
   return va;
}

/* A secondary PDS program: `count` words from `sa` into the secondary
 * attributes (none when count is 0), then the dummy USSE program (b: the
 * DDK's pixel SA program with bKickUSEDummyProgram) */
static uint32_t
secondary_pds(struct psp2sgx_job *job, uint32_t sa, unsigned count,
              uint32_t doutu0_val, uint32_t doutu1_val, unsigned *units)
{
   uint32_t va;
   uint32_t *out;

   if (count) {
      out = psp2sgx_job_alloc(job, true, 2 * PDS_UNIT_BYTES + 3 * 4, 16, &va);
      if (!out)
         return 0;
      out[0] = sa;
      out[1] = pds_doutd1(0, count);
      out[2] = 0;
      out[3] = 0;
      out[4] = doutu0_val;
      out[5] = doutu1_val;
      out[6] = 0;
      out[7] = 0;
      out[8] = pds_doutd(0);
      out[9] = pds_doutu(1, 0);
      out[10] = PDS_HALT;
      *units = 2;
      return va;
   }
   out = psp2sgx_job_alloc(job, true, PDS_UNIT_BYTES + 2 * 4, 16, &va);
   if (!out)
      return 0;
   out[0] = doutu0_val;
   out[1] = doutu1_val;
   out[2] = 0;
   out[3] = 0;
   out[4] = pds_doutu(0, 0);
   out[5] = PDS_HALT;
   *units = 1;
   return va;
}

/* The PDS state pointer words of the MTE state and the background object:
 * data size in units and address >> 4 (b: PIXEL_PDSADDR_FULL_RANGE, the
 * address MSB goes into the DMS word) */
static uint32_t
pds_ptr(uint32_t va, unsigned units)
{
   return (uint32_t)units << 27 | ((va >> 4) & 0x07ffffff);
}

static uint32_t
pds_msbs(uint32_t sec, uint32_t prim)
{
   return (sec & 0x80000000u ? PDS_PTR_MSB_SEC : 0) |
          (prim & 0x80000000u ? PDS_PTR_MSB_PRIM : 0);
}

static bool __attribute__((noinline))
vdm_grow(struct psp2sgx_job *job)
{
   if (unlikely(job->vdm_oom))
      return false;

   uint32_t new_va = 0;
   uint32_t *chunk = psp2sgx_job_alloc(job, false, VDM_CHUNK_BYTES, 16, &new_va);
   if (unlikely(!chunk)) {
      job->vdm_oom = true;
      job->vdm_rem = 0;
      return false;
   }
   if (job->vdm_cur) {
      *job->vdm_cur = VDM_LINK | (new_va >> 2);
      memset(job->vdm_cur + 1, 0, VDM_GUARD_BYTES);
   } else {
      job->vdm_first_va = new_va;
   }
   job->vdm_base = chunk;
   job->vdm_cur = chunk;
   job->vdm_rem = (VDM_CHUNK_BYTES - 4u - VDM_GUARD_BYTES) / 4u;
   job->vdm_cur_va = new_va;
   return true;
}

static ALWAYS_INLINE bool
vdm_ensure(struct psp2sgx_job *job, unsigned n)
{
   if (likely(job->vdm_rem >= n))
      return true;
   return vdm_grow(job);
}

static ALWAYS_INLINE void
vdm_put(struct psp2sgx_job *job, const uint32_t *w, unsigned n)
{
   if (unlikely(!vdm_ensure(job, n)))
      return;
   uint32_t *dst = job->vdm_cur;
   for (unsigned i = 0; i < n; i++)
      dst[i] = w[i];
   job->vdm_cur = dst + n;
   job->vdm_rem -= n;
}

/* Winding the hardware culls, gallium's: CULLMODE 1 culls clockwise and 2
 * counter-clockwise triangles as they land in memory, rows going down (c:
 * SceGxmCullMode), gallium's Y=0=top sense of front_ccw whichever way the
 * viewport turns y (GL's state tracker flips front_ccw for FBOs itself; as
 * gl_FrontFacing, fs_key) */
static unsigned
cull_mode(const struct psp2sgx_draw *d)
{
   bool cull_ccw;

   if (d->cull_front == d->cull_back)
      return 0;
   /* culling back faces removes the winding that is not front */
   cull_ccw = d->cull_back ? !d->front_ccw : d->front_ccw;
   return cull_ccw ? 2 : 1;
}

static bool
is_triangles(enum mesa_prim prim)
{
   return prim == MESA_PRIM_TRIANGLES || prim == MESA_PRIM_TRIANGLE_STRIP ||
          prim == MESA_PRIM_TRIANGLE_FAN;
}

/* ------------------------------------------------------------ draws */

bool
psp2sgx_job_draw(struct psp2sgx_job *job, const struct psp2sgx_draw *d)
{
   struct psp2sgx_screen *screen = job->ctx->screen;
   struct psp2sgx_render_statics *st = screen->render;
   const struct sgx_shader *vs = d->vs->shader, *fs = d->fs->shader;
   struct pds_builder b;
   uint32_t fs_sec, fs_prim, state_va, copy_pds, vs_sec = 0, vs_pds;
   unsigned fs_sec_units, fs_prim_units, copy_units, vs_sec_units = 0;
   unsigned vs_units, i, k, fs_pa, vs_pa;
   uint32_t *state, w2, w4, w5, blk[6], vdm_type, isp_a, isp_c, obj, pass;
   uint32_t isp_a_back, isp_c_back, isp_b = 0;
   unsigned cull = 0, tx = DIV_ROUND_UP(job->width, 32),
            ty = DIV_ROUND_UP(job->height, 32);
   unsigned l, r, t, bt, pipe;

   if (is_triangles(d->prim)) {
      cull = cull_mode(d);
      if (d->cull_front && d->cull_back)
         return true;           /* nothing is drawn */
   }
   /* the programs' code chunks, held until the job is done (a deleted
    * program's chunk may be freed meanwhile, psp2sgx_free_code) */
   if (job->code_bo[0] != d->vs->code_bo) {
      psp2sgx_job_add_bo(job, d->vs->code_bo, false);
      job->code_bo[0] = d->vs->code_bo;
   }
   if (d->vs->sec_bo && job->sec_code_bo[0] != d->vs->sec_bo) {
      psp2sgx_job_add_bo(job, d->vs->sec_bo, false);
      job->sec_code_bo[0] = d->vs->sec_bo;
   }
   if (job->code_bo[1] != d->fs->code_bo) {
      psp2sgx_job_add_bo(job, d->fs->code_bo, false);
      job->code_bo[1] = d->fs->code_bo;
   }
   if (d->fs->sec_bo && job->sec_code_bo[1] != d->fs->sec_bo) {
      psp2sgx_job_add_bo(job, d->fs->sec_bo, false);
      job->sec_code_bo[1] = d->fs->sec_bo;
   }
   /* 1. fragment secondary program: constants, texture state, and uniform-hoisted ALU */
   const uint32_t fs_sec_va = d->fs->sec_va ? d->fs->sec_va : st->dummy_fs;
   const unsigned fs_sa_regs = MAX2(fs->num_sa, fs->gxp_sec_regs);
   {
      bool fs_sec_hit = false;
      if (!d->fs_sa_fresh) {
         const unsigned mru = job->last_fs_sec_slot;
         for (unsigned off = 0; off < PSP2SGX_SEC_PDS_CACHE; off++) {
            const unsigned c = (mru + off) % PSP2SGX_SEC_PDS_CACHE;
            if (job->fs_sec_cache[c].pds &&
                job->fs_sec_cache[c].sa == d->fs_sa_address &&
                job->fs_sec_cache[c].num_sa == fs->num_sa &&
                job->fs_sec_cache[c].sec_va == fs_sec_va) {
               fs_sec = job->fs_sec_cache[c].pds;
               fs_sec_units = job->fs_sec_cache[c].units;
               job->last_fs_sec_slot = (uint8_t)c;
               fs_sec_hit = true;
               break;
            }
         }
      }
      if (!fs_sec_hit) {
         fs_sec = secondary_pds(job, d->fs_sa_address, fs->num_sa,
                                doutu0(screen, 1, fs_sec_va, 0),
                                d->fs->sec_va ? DOUTU1_SDSOFT : 0, &fs_sec_units);
         if (fs_sec) {
            unsigned slot = job->fs_sec_next++ % PSP2SGX_SEC_PDS_CACHE;
            job->fs_sec_cache[slot].sa = d->fs_sa_address;
            job->fs_sec_cache[slot].num_sa = fs->num_sa;
            job->fs_sec_cache[slot].sec_va = fs_sec_va;
            job->fs_sec_cache[slot].pds = fs_sec;
            job->fs_sec_cache[slot].units = fs_sec_units;
            job->last_fs_sec_slot = (uint8_t)slot;
         }
      }
   }

   /* 2. fragment primary program: start the program, iterate the varyings
    *    into the primary attributes one after the other (b: DOUTU first,
    *    then the DOUTIs; a varying is an F32 texture coordinate set,
    *    perspective-correct, Gouraud, in two dimensions for a vec2 or less
    *    as Sony's 0x0E40000F, else in four).
    *    gl_FragCoord iterates the pixel's position the same way (a: psp2cgc
    *    issues WPOS from USEISSUE_POSITION; the DDK's GLES2 takes
    *    gl_FragCoord from it unadjusted but for the y flip, so its x and y
    *    are pixel centres from the top left; its fourth lane is not known).
    *    The texture read the program leaves to the PDS is varying 0's:
    *    one DOUTI with its iterator, as libgxm's 0x0E400900, or alone,
    *    0x0000F900, when the program does not read the varying (a: a read
    *    of the set's S and T corrected by RHW, the last read; within one
    *    DOUTI the iterator comes before its texel, the Vita emulator
    *    docs/sgx/tsp.md); its four state words in the DOUTT after it, as
    *    the DDK orders them, the texel converted to F16 or F32 as the
    *    program takes it */
   const unsigned num_pds_tex = fs->num_pds_tex;
   const uint32_t used_mask = fs->pds_varying_used_mask;
   const unsigned uses = util_bitcount(used_mask);
   bool fs_prim_hit = false;

   if (job->last_fs_variant == d->fs && job->last_fs_prim) {
      bool fs_link_eq = true;

      for (i = 0; i < fs->num_varyings; i++) {
         if (job->last_fs_link[i] != d->fs_link[i]) {
            fs_link_eq = false;
            break;
         }
      }
      if (fs_link_eq) {
         bool pds_tex_eq = true;

         if (num_pds_tex) {
            const uint32_t *a = &job->last_pds_tex[0][0];
            const uint32_t *b = &d->pds_tex[0][0];
            const unsigned words = num_pds_tex * 4u;

#ifdef __ARM_NEON
            uint32x4_t diff = vdupq_n_u32(0);
            for (i = 0; i < words; i += 4)
               diff = vorrq_u32(diff, veorq_u32(vld1q_u32(a + i), vld1q_u32(b + i)));
            uint32x2_t d2 = vorr_u32(vget_low_u32(diff), vget_high_u32(diff));
            pds_tex_eq = (vget_lane_u64(vreinterpret_u64_u32(d2), 0) == 0);
#else
            for (i = 0; i < words; i++) {
               if (a[i] != b[i]) {
                  pds_tex_eq = false;
                  break;
               }
            }
#endif
         }
         fs_prim_hit = pds_tex_eq;
      }
   }

   if (fs_prim_hit) {
      fs_prim = job->last_fs_prim;
      fs_prim_units = job->last_fs_prim_units;
   } else {
      pds_init(&b);
      k = pds_pair(&b, 0, doutu0(screen, 1, d->fs->code_va, fs->num_temps),
                   DOUTU1_SDSOFT | (uses ? DOUTU1_ITERATORSDEP : 0) |
                   (num_pds_tex ? DOUTU1_TEXTUREDEP : 0) |
                   (fs->per_instance ? DOUTU1_PERINSTANCE : 0));
      pds_word(&b, 1, 0);                  /* DOUTU word 2 */
      pds_emit(&b, pds_doutu(k, 0));
      int last_use = -1;
      for (i = 0; i < fs->num_varyings; i++) {
         if (used_mask & (1u << i))
            last_use = (int)i;
      }
      for (i = 0; i < fs->num_varyings; i++) {
         if (!(used_mask & (1u << i)))
            continue;
         const unsigned comps = fs->varyings[i].components;
         const bool f16 = fs->varyings[i].f16 != 0;
         const unsigned words = f16 ? (comps + 1) / 2 : comps;
         uint32_t douti =
            (d->fs_link[i] == PSP2SGX_LINK_POSITION ?
             DOUTI_USEISSUE_POSITION : DOUTI_USEISSUE_TC(d->fs_link[i])) |
            (comps == 2 ? DOUTI_USEDIM_2D : DOUTI_USEDIM_4D) |
            (f16 ? DOUTI_USEFORMAT_F16 : 0) |
            DOUTI_USEPERSPECTIVE | DOUTI_GOURAUD | DOUTI_TEXISSUE_NONE;
         if ((int)i == last_use)
            douti |= DOUTI_USELASTISSUE;
         pds_emit(&b, pds_douti(1, pds_word(&b, 1, douti), words));
      }
      for (unsigned t = 0; t < num_pds_tex; t++) {
         const struct sgx_fs_pds_tex *pt = &fs->pds_tex[t];
         uint32_t douti = DOUTI_USEISSUE_NONE |
                          DOUTI_TEXISSUE_TC(d->fs_link[pt->varying]) |
                          DOUTI_TEXPROJ_RHW;
         if (t == num_pds_tex - 1)
            douti |= DOUTI_TEXLASTISSUE;
         const unsigned w = pds_word(&b, 1, douti);
         const unsigned t01 = pds_pair(&b, 0, d->pds_tex[t][0], d->pds_tex[t][1]);
         const unsigned t23 = pds_pair(&b, 1, d->pds_tex[t][2], d->pds_tex[t][3]);

         pds_emit(&b, pds_douti_tex(1, w, pt->raw ? 1 : (pt->f16 ? 2 : 4)));
         pds_emit(&b, pds_doutt(t01, t23,
                                pt->raw ? PDS_FCONV_NONE :
                                (pt->f16 ? PDS_FCONV_F16 : PDS_FCONV_F32)));
      }
      pds_emit(&b, PDS_HALT);
      fs_prim = put_pds(job, &b, 16, &fs_prim_units);
      if (fs_prim) {
         job->last_fs_variant = d->fs;
         if (fs->num_varyings)
            memcpy(job->last_fs_link, d->fs_link, fs->num_varyings);
         if (num_pds_tex)
            memcpy(job->last_pds_tex, d->pds_tex,
                   num_pds_tex * sizeof(d->pds_tex[0]));
         job->last_fs_prim = fs_prim;
         job->last_fs_prim_units = fs_prim_units;
      }
   }
   if (!fs_sec || !fs_prim)
      return false;

   /* 3. the MTE state packet, every group but TERMINATE (a: Sony's first
    *    packet of a scene, header 0xdfff) */
   switch (d->prim) {
   case MESA_PRIM_POINTS:
      obj = 3;                  /* SPRITEUV (b: GLES2 points) */
      vdm_type = 2;
      break;
   case MESA_PRIM_LINES:
      obj = 1;
      vdm_type = 1;
      break;
   case MESA_PRIM_TRIANGLE_STRIP:
      obj = d->tri_obj;
      vdm_type = 3;
      break;
   case MESA_PRIM_TRIANGLE_FAN:
      obj = d->tri_obj;
      vdm_type = 4;
      break;
   case MESA_PRIM_TRIANGLES:
      obj = d->tri_obj;
      vdm_type = 0;
      break;
   default:
      return false;             /* line strips go through u_primconvert */
   }
   /* Opaque (0) unless the program reads the target (blending, a partial
    * colour mask: translucent, 1). A program that kills waits for the ISP's
    * feedback after its first phase: FASTPT (4) when opaque, TRANSPT (2)
    * when translucent, as another driver for this GPU draws them. Under an
    * occlusion query TRANSPT, libgxm's SCE_GXM_PASS_TYPE_DISCARD: a FASTPT
    * draw's surviving samples were not counted (dEQP-GLES31
    * fbo.no_attachments, ga4: the one pixel the program keeps read as not
    * drawn) */
   /* a program writing memory runs for every fragment its depth test passes, in order:
    * translucent too (an opaque one hidden by a later primitive is never shaded) */
   bool direct_rt = false;
   for (unsigned rt = 0; rt < SGX_MAX_RTS; rt++) {
      if (d->fs->key.fs.rt[rt] != SGX_RT_PBE)
         direct_rt = true;
   }
   const bool depth_only = !direct_rt &&
                           (!job->cbuf.texture || (d->fs->key.fs.colormask & 0xf) == 0) &&
                           !fs->uses_kill && !d->fs->key.fs.sample_drop &&
                           !fs->writes_depth && !fs->stores_memory &&
                           !d->mask_update && !d->vis;
   if (depth_only)
      pass = 0;
   else if (d->fs->key.fs.blend_enable || d->fs->key.fs.colormask != 0xf || fs->stores_memory ||
            fs->reads_target)
      pass = fs->uses_kill ? 2 : 1;
   else
      pass = fs->uses_kill ? (d->vis ? 2 : 4) : 0;
   /* a program that writes its depth: DEPTHFEEDBACK (5), libgxm's DEPTH_REPLACE, its
    * discard in the same `depthf` (docs/sgx/isp.md) */
   if (fs->writes_depth)
      pass = 5;
   job->stores |= fs->stores_memory;
   isp_a = ISPA_PASSTYPE(pass) | ISPA_DCMP(d->depth_test ? d->depth_func : 7) |
           (d->depth_write ? 0 : ISPA_DWRITEDIS) | ISPA_OBJTYPE(obj) |
           (depth_only ? ISPA_TAGWRITEDIS : 0) | ISPA_BPRES;
   isp_c = ISPC_STENCIL_OFF;
   isp_a_back = isp_a;
   isp_c_back = isp_c;
   if (d->stencil) {
      /* ISP C counts with CPRES; SREF is ISP A's low byte */
      bool two = d->stencil_c[0] != d->stencil_c[1] ||
                 d->stencil_ref[0] != d->stencil_ref[1];

      /* without 2SIDED every primitive takes the front words (b:
       * opengles2/validate.c sets it in both A words) */
      isp_a_back = isp_a | ISPA_CPRES | d->stencil_ref[1] | (two ? ISPA_2SIDED : 0);
      isp_a |= ISPA_CPRES | d->stencil_ref[0] | (two ? ISPA_2SIDED : 0);
      isp_c = d->stencil_c[0];
      isp_c_back = d->stencil_c[1];
   }
   if (d->mask_update) {
      /* libgxm's SCE_GXM_PASS_TYPE_MASK_UPDATE */
      isp_a = ISPA_PASSTYPE(3) | ISPA_TAGWRITEDIS | ISPA_DCMP(7) | ISPA_DWRITEDIS |
              ISPA_OBJTYPE(obj) | ISPA_BPRES | ISPA_CPRES;
      isp_c = d->mask_update == PSP2SGX_MASK_SET ? ISPC_MASK_SET : ISPC_MASK_CLEAR;
      isp_a_back = isp_a;
      isp_c_back = isp_c;
   }
   if (d->vis) {
      isp_a |= ISPA_VISTEST | ISPA_VISREGHI(d->vis - 1u);
      isp_a_back |= ISPA_VISTEST | ISPA_VISREGHI(d->vis - 1u);
      isp_b = ISPB_VISREGLO(d->vis - 1u);
   }
   fs_pa = MAX2(fs->num_pa, fs->num_pa_issued);
   if (d->scissor) {
      l = d->scissor_minx / 32;
      t = d->scissor_miny / 32;
      r = d->scissor_maxx ? (d->scissor_maxx - 1) / 32 : 0;
      bt = d->scissor_maxy ? (d->scissor_maxy - 1) / 32 : 0;
      if (d->scissor_maxx <= d->scissor_minx ||
          d->scissor_maxy <= d->scissor_miny)
         return true;           /* empty scissor: nothing is drawn */
   } else {
      l = t = 0;
      r = tx - 1;
      bt = ty - 1;
   }
   const uint32_t clip0 = 2u << 30 | (l & 0xff) << 16 | (r & 0xff);
   const uint32_t clip1 = (t & 0xff) << 16 | (bt & 0xff);
   const uint32_t mte_ctrl = MTECTRL_WCLAMPEN | cull;
   uint32_t pixel_dms;
   if (d->fs->fs_dms_valid && d->fs->fs_dms_pa == fs_pa &&
       d->fs->fs_dms_sa_regs == fs_sa_regs) {
      pixel_dms = d->fs->fs_dms_word;
   } else {
      pixel_dms = psp2sgx_pixel_dms(fs_pa, fs->pixel_temps, fs_sa_regs);
      d->fs->fs_dms_pa = fs_pa;
      d->fs->fs_dms_sa_regs = fs_sa_regs;
      d->fs->fs_dms_word = pixel_dms;
      d->fs->fs_dms_valid = true;
   }
   const uint32_t dms_word = pixel_dms | pds_msbs(fs_sec, fs_prim);
   const uint32_t outselects =
      (4 + vs->num_varying_words + (vs->writes_psiz ? 1 : 0)) << 24 |
      OUTSELECTS_WPRESENT | (vs->writes_psiz ? OUTSELECTS_SIZE : 0);
   uint32_t texsize;
   if (d->vs->vs_texsize_valid) {
      texsize = d->vs->vs_texsize;
   } else {
      texsize = 0;
      for (k = 0; k < vs->num_varyings; k++)         /* UV or UVST */
         texsize |= (vs->varyings[k].components == 2 ? 1u : 7u) << (3 * k);
      d->vs->vs_texsize = texsize;
      d->vs->vs_texsize_valid = true;
   }

   const uint32_t vp_t0 = fui_(d->viewport_translate[0]);
   const uint32_t vp_s0 = fui_(d->viewport_scale[0]);
   const uint32_t vp_t1 = fui_(d->viewport_translate[1]);
   const uint32_t vp_s1 = fui_(d->viewport_scale[1]);
   const uint32_t vp_t2 = fui_(d->viewport_translate[2]);
   const uint32_t vp_s2 = fui_(d->viewport_scale[2]);

   if (job->has_last_state &&
       job->last_state_fs_sec == fs_sec && job->last_state_fs_prim == fs_prim &&
       job->last_state_fs_sec_units == fs_sec_units &&
       job->last_state_fs_prim_units == fs_prim_units &&
       job->last_state[1] == isp_a && job->last_state[2] == isp_b &&
       job->last_state[3] == isp_c && job->last_state[4] == isp_a_back &&
       job->last_state[6] == isp_c_back &&
       job->last_state[8] == dms_word &&
       job->last_state[10] == clip0 && job->last_state[11] == clip1 &&
       job->last_state[19] == outselects &&
       job->last_state[21] == mte_ctrl &&
       job->last_state[22] == texsize &&
       job->last_state[12] == vp_t0 && job->last_state[13] == vp_s0 &&
       job->last_state[14] == vp_t1 && job->last_state[15] == vp_s1 &&
       job->last_state[16] == vp_t2 && job->last_state[17] == vp_s2) {
      copy_pds = job->last_copy_pds;
      copy_units = job->last_copy_units;
   } else {
      /* Write directly into write-combined GPU memory; never read state[] back. */
      state = psp2sgx_job_alloc(job, false, STATE_WORDS * 4, 16, &state_va);
      if (!state)
         return false;
      i = 0;
      state[i++] = 0xdfff;
      state[i++] = isp_a;                                  /* ISPA front */
      state[i++] = isp_b;                                  /* ISPB (a) */
      state[i++] = isp_c;                                  /* ISPC */
      state[i++] = isp_a_back;                             /* back face */
      state[i++] = isp_b;
      state[i++] = isp_c_back;
      state[i++] = pds_ptr(fs_sec, fs_sec_units);
      state[i++] = dms_word;
      state[i++] = pds_ptr(fs_prim, fs_prim_units);
      /* region clip: draw only inside the tiles l..r x t..bt (b: OUTSIDE
       * mode).  Tile-granular: the pixel-exact scissor is not done yet (c) */
      state[i++] = clip0;
      state[i++] = clip1;
      state[i++] = vp_t0;                                  /* (a) order */
      state[i++] = vp_s0;
      state[i++] = vp_t1;
      state[i++] = vp_s1;
      state[i++] = vp_t2;
      state[i++] = vp_s2;
      state[i++] = 0;                                      /* WRAP */
      /* position and a texture coordinate set per varying, of its words */
      state[i++] = outselects;
      state[i++] = 0x3727c5ac;                             /* WCLAMP 1e-5 (a) */
      state[i++] = mte_ctrl;                               /* (a) */
      state[i++] = texsize;
      state[i++] = 0;                                      /* TEXFLOAT: F32 */
      assert(i == STATE_WORDS);

      /* ... and the program that loads it (b: the runtime state copy
       *    program; 32 bytes of data as Sony's (a)) */
      pds_init(&b);
      k = pds_pair(&b, 0, state_va, pds_doutd1(0, STATE_WORDS));
      i = pds_pair(&b, 0, doutu0(screen, 0, st->copy_state, 0), 0);
      pds_word(&b, 1, 0);
      pds_emit(&b, pds_doutd(k));
      pds_emit(&b, pds_doutu(i, 0));
      pds_emit(&b, PDS_HALT);
      copy_pds = put_pds(job, &b, 16, &copy_units);
      if (copy_pds) {
         job->last_state[1] = isp_a;
         job->last_state[2] = isp_b;
         job->last_state[3] = isp_c;
         job->last_state[4] = isp_a_back;
         job->last_state[6] = isp_c_back;
         job->last_state[8] = dms_word;
         job->last_state[10] = clip0;
         job->last_state[11] = clip1;
         job->last_state[12] = vp_t0;
         job->last_state[13] = vp_s0;
         job->last_state[14] = vp_t1;
         job->last_state[15] = vp_s1;
         job->last_state[16] = vp_t2;
         job->last_state[17] = vp_s2;
         job->last_state[19] = outselects;
         job->last_state[21] = mte_ctrl;
         job->last_state[22] = texsize;
         job->last_state_fs_sec = fs_sec;
         job->last_state_fs_prim = fs_prim;
         job->last_state_fs_sec_units = fs_sec_units;
         job->last_state_fs_prim_units = fs_prim_units;
         job->last_copy_pds = copy_pds;
         job->last_copy_units = copy_units;
         job->has_last_state = true;
      }
   }

   /* 4. vertex secondaries */
   const uint32_t vs_sec_va = d->vs->sec_va ? d->vs->sec_va : st->dummy_vs;
   const unsigned vs_sa_regs = MAX2(vs->num_sa, vs->gxp_sec_regs);
   if (vs->num_sa || d->vs->sec_va) {
      bool vs_sec_hit = false;
      if (!d->vs_sa_fresh) {
         const unsigned mru = job->last_vs_sec_slot;
         for (unsigned off = 0; off < PSP2SGX_SEC_PDS_CACHE; off++) {
            const unsigned c = (mru + off) % PSP2SGX_SEC_PDS_CACHE;
            if (job->vs_sec_cache[c].pds &&
                job->vs_sec_cache[c].sa == d->vs_sa_address &&
                job->vs_sec_cache[c].num_sa == vs->num_sa &&
                job->vs_sec_cache[c].sec_va == vs_sec_va) {
               vs_sec = job->vs_sec_cache[c].pds;
               vs_sec_units = job->vs_sec_cache[c].units;
               job->last_vs_sec_slot = (uint8_t)c;
               vs_sec_hit = true;
               break;
            }
         }
      }
      if (!vs_sec_hit) {
         vs_sec = secondary_pds(job, d->vs_sa_address, vs->num_sa,
                                doutu0(screen, 0, vs_sec_va, 0),
                                d->vs->sec_va ? DOUTU1_SDSOFT : 0,
                                &vs_sec_units);
         if (!vs_sec)
            return false;
         unsigned slot = job->vs_sec_next++ % PSP2SGX_SEC_PDS_CACHE;
         job->vs_sec_cache[slot].sa = d->vs_sa_address;
         job->vs_sec_cache[slot].num_sa = vs->num_sa;
         job->vs_sec_cache[slot].sec_va = vs_sec_va;
         job->vs_sec_cache[slot].pds = vs_sec;
         job->vs_sec_cache[slot].units = vs_sec_units;
         job->last_vs_sec_slot = (uint8_t)slot;
      }
   }

   /* 5. the vertex program: per attribute, address + index * stride (b:
    *    the DDK's MUL into a DS1 temporary and MOVSA DOUTD), then start
    *    the program on the batch's last vertex (IF0).  Memoized per job
    *    across a 4-entry cache to keep PDS_DSC0/PDS_CSC hot in the TA. */
   {
      const uint8_t vs_pds_flags =
         (vs->per_instance ? 1u : 0u) |
         (vs->reads_vertex_id ? 2u : 0u) |
         (vs->reads_instance_id ? 4u : 0u) |
         ((d->index_size == 4 || d->seq_blocks || d->indirect) ? 8u : 0u);
      bool vs_pds_hit = false;
      const unsigned mru = job->last_vs_pds_slot;

      for (unsigned off = 0; off < PSP2SGX_VS_PDS_CACHE; off++) {
         const unsigned c = (mru + off) % PSP2SGX_VS_PDS_CACHE;
         if (!job->vs_pds_cache[c].valid ||
             job->vs_pds_cache[c].code_va != d->vs->code_va ||
             job->vs_pds_cache[c].num_temps != (uint8_t)vs->num_temps ||
             job->vs_pds_cache[c].sysval_pa != vs->sysval_pa ||
             job->vs_pds_cache[c].flags != vs_pds_flags ||
             job->vs_pds_cache[c].num_fetch != (uint8_t)d->num_fetch)
            continue;
         bool fetch_eq = true;
         if (d->num_fetch) {
            if (job->vs_pds_cache[c].fetch[0].address != d->fetch[0].address ||
                job->vs_pds_cache[c].fetch[0].stride != d->fetch[0].stride)
               continue;
            STATIC_ASSERT(sizeof(d->fetch[0]) == 16);
            const uint32_t *a = (const uint32_t *)job->vs_pds_cache[c].fetch;
            const uint32_t *b = (const uint32_t *)d->fetch;
            const unsigned words = d->num_fetch * 4u;

#ifdef __ARM_NEON
            uint32x4_t diff = vdupq_n_u32(0);
            for (unsigned wi = 0; wi < words; wi += 4)
               diff = vorrq_u32(diff, veorq_u32(vld1q_u32(a + wi), vld1q_u32(b + wi)));
            uint32x2_t d2 = vorr_u32(vget_low_u32(diff), vget_high_u32(diff));
            fetch_eq = (vget_lane_u64(vreinterpret_u64_u32(d2), 0) == 0);
#else
            for (unsigned wi = 2; wi < words; wi++) {
               if (a[wi] != b[wi]) {
                  fetch_eq = false;
                  break;
               }
            }
#endif
         }
         if (fetch_eq) {
            vs_pds = job->vs_pds_cache[c].vs_pds;
            vs_units = job->vs_pds_cache[c].vs_units;
            vs_pa = job->vs_pds_cache[c].vs_pa;
            job->last_vs_pds_slot = (uint8_t)c;
            vs_pds_hit = true;
            break;
         }
      }
      if (!vs_pds_hit) {
         unsigned num_strides = 0;
         uint16_t strides[MAX_STRIDES + 1] = { 0 }, magics[MAX_STRIDES] = { 0 };
         uint32_t divisors[MAX_STRIDES] = { 0 };
         unsigned stride_of[SGX_MAX_ATTRIBS];
         for (i = 0; i < d->num_fetch; i++) {
            for (k = 0; k < num_strides; k++)
               if (strides[k] == d->fetch[i].stride && divisors[k] == d->fetch[i].divisor)
                  break;
            if (k == num_strides) {
               if (num_strides == MAX_STRIDES || d->fetch[i].stride > 0xffff)
                  return false;
               strides[num_strides] = (uint16_t)d->fetch[i].stride;
               divisors[num_strides] = d->fetch[i].divisor;
               magics[num_strides++] = d->fetch[i].magic;
            }
            stride_of[i] = k;
         }
         pds_init(&b);
         /* DS1: word 0 strides 0-1, word 1 DOUTU word 2, words 2.. strides 2- */
         pds_word(&b, 1, strides[0] | (uint32_t)strides[1] << 16);
         pds_word(&b, 1, 0);
         for (k = 2; k < num_strides; k += 2)
            pds_word(&b, 1, strides[k] | (uint32_t)strides[k + 1] << 16);
         {
            unsigned pairs[SGX_MAX_ATTRIBS], kick, magic_word[MAX_STRIDES], sys[2] = { 0, 0 };

            for (k = 0; k < num_strides; k++)
               magic_word[k] = divisors[k] > 1 ? pds_word(&b, 1, magics[k]) : 0;
            /* DOUTA's control words: IR0 and IR1 into the program's pairs */
            if (vs->reads_vertex_id)
               sys[0] = pds_pair(&b, 1, pds_douta1(vs->sysval_pa), 0);
            if (vs->reads_instance_id)
               sys[1] = pds_pair(&b, 1, pds_douta1(vs->sysval_pa + 2u), 0);
            vs_pa = 0;
            for (i = 0; i < d->num_fetch; i++) {
               const struct psp2sgx_fetch *f = &d->fetch[i];

               pairs[i] = pds_pair(&b, 0, f->address, pds_doutd1(f->pa, f->words));
               vs_pa = MAX2(vs_pa, f->pa + f->words);
            }
            kick = pds_pair(&b, 0, doutu0(screen, 0, d->vs->code_va,
                                          vs->num_temps),
                            vs->per_instance ? DOUTU1_PERINSTANCE : 0);
            /* data words are a bank's first 48, temporaries the rest (the DDK's
             * EURASIA_PDS_DATASTORE_TEMPSTART); a product written to a data word
             * read back as the old value (es3test div2) */
            if (b.ds_len[0] > PDS_TEMP_START || b.ds_len[1] > PDS_TEMP_START)
               return false;
            for (k = 0; k < num_strides; k++) {
               const unsigned stride_hw = k < 2 ? k : k + 2;

               if (divisors[k] > 1) {
                  /* into DS0 temporary 48, its high half (halfword 97) by the
                   * stride: each product is used right after it is made */
                  pds_emit(&b, pds_mul(true, PDS_IR1L, 2 * magic_word[k], false, PDS_TEMP_START));
                  pds_emit(&b, pds_mul(false, 2 * PDS_TEMP_START + 1, stride_hw, true, 50 + 2 * k));
               } else {
                  pds_emit(&b, pds_mul(true, divisors[k] ? PDS_IR1L : PDS_IR0L, stride_hw,
                                       true, 50 + 2 * k));
                  if (!divisors[k] && (d->index_size == 4 || d->seq_blocks || d->indirect)) {
                     pds_emit(&b, pds_mul(true, PDS_IR0H, stride_hw, false, PDS_TEMP_START));
                     pds_emit(&b, pds_shl(false, PDS_TEMP_START, 16, false, PDS_TEMP_START));
                     pds_emit(&b, pds_add(PDS_TEMP_START, 50 + 2 * k, true, 50 + 2 * k));
                  }
               }
            }
            for (i = 0; i < d->num_fetch; i++)
               pds_emit(&b, pds_movsa(pds_movs(PDS_DOUTD, PDS_SRC_DS, pairs[i],
                                               PDS_SRC_DS, 25 + stride_of[i],
                                               PDS_S1L, PDS_S1H, PDS_S2L,
                                               PDS_S2L)));
            if (vs->reads_vertex_id)
               pds_emit(&b, pds_movs(PDS_DOUTA, PDS_SRC_REG, PDS_IR0, PDS_SRC_DS, sys[0],
                                     PDS_S1L, PDS_S2L, PDS_S1L, PDS_S2L));
            if (vs->reads_instance_id)
               pds_emit(&b, pds_movs(PDS_DOUTA, PDS_SRC_REG, PDS_IR1, PDS_SRC_DS, sys[1],
                                     PDS_S1L, PDS_S2L, PDS_S1L, PDS_S2L));
            pds_emit(&b, pds_cc(pds_doutu(kick, 1), PDS_CC_IF0));
            pds_emit(&b, PDS_HALT);
         }
         if (vs->reads_vertex_id || vs->reads_instance_id)
            vs_pa = MAX2(vs_pa, vs->sysval_pa + 4u);
         vs_pds = put_pds(job, &b, 32, &vs_units);
         if (vs_pds) {
            unsigned slot = job->vs_pds_next++ % PSP2SGX_VS_PDS_CACHE;
            job->vs_pds_cache[slot].valid = true;
            job->vs_pds_cache[slot].code_va = d->vs->code_va;
            job->vs_pds_cache[slot].num_temps = (uint8_t)vs->num_temps;
            job->vs_pds_cache[slot].sysval_pa = vs->sysval_pa;
            job->vs_pds_cache[slot].flags = vs_pds_flags;
            job->vs_pds_cache[slot].num_fetch = (uint8_t)d->num_fetch;
            if (d->num_fetch)
               memcpy(job->vs_pds_cache[slot].fetch, d->fetch,
                      d->num_fetch * sizeof(d->fetch[0]));
            job->vs_pds_cache[slot].vs_pds = vs_pds;
            job->vs_pds_cache[slot].vs_units = vs_units;
            job->vs_pds_cache[slot].vs_pa = vs_pa;
            job->last_vs_pds_slot = (uint8_t)slot;
         }
      }
   }
   if (!copy_pds || !vs_pds)
      return false;
   vs_pa = MAX2(vs_pa, vs->num_pa);

   /* 6. the control stream blocks: state copy on a rotating pipe (b),
    *    vertex secondaries on all pipes, the index list.  Skip redundant
    *    VDM_STATE blocks when MTE state / vertex secondaries are unchanged. */
   if (d->indirect || !job->has_emitted_copy_pds || job->last_emitted_copy_pds != copy_pds) {
      pipe = 1 + job->num_draws % 4;
      blk[0] = VDM_STATE | (copy_pds >> 4);
      blk[1] = (uint32_t)copy_units << 27 | VDMS_SD | VDMS_MTE_EMIT |
               VDMS_USEPIPE(pipe) | VDMS_PARTITIONS(1) |
               DIV_ROUND_UP(STATE_WORDS, 4);
      vdm_put(job, blk, 2);
      if (d->indirect) {
         memcpy(d->indirect->state, blk, sizeof(d->indirect->state));
         job->has_emitted_copy_pds = false;
      } else {
         job->has_emitted_copy_pds = true;
         job->last_emitted_copy_pds = copy_pds;
      }
   }
   if (vs_sec && (d->indirect || job->last_emitted_vs_sec != vs_sec ||
                  job->last_emitted_vs_sa_regs != vs_sa_regs)) {
      blk[0] = VDM_STATE | (vs_sec >> 4);
      blk[1] = (uint32_t)vs_sec_units << 27 | VDMS_USEPIPE_ALL |
               VDMS_SECONDARY | DIV_ROUND_UP(vs_sa_regs, 4);
      vdm_put(job, blk, 2);
      if (d->indirect) {
         job->last_emitted_vs_sec = 0;
      } else {
         job->last_emitted_vs_sec = vs_sec;
         job->last_emitted_vs_sa_regs = vs_sa_regs;
      }
   }
   {
      const uint32_t vs_out = 4 + vs->num_varying_words + (vs->writes_psiz ? 1 : 0);

      if (d->vs->vs_dms_valid && d->vs->vs_dms_pa == vs_pa &&
          d->vs->vs_dms_sa_regs == vs_sa_regs && d->vs->vs_dms_out == vs_out &&
          d->vs->vs_dms_one == vs->atomics) {
         w2 = d->vs->vs_dms_w2;
         w4 = d->vs->vs_dms_w4;
         w5 = d->vs->vs_dms_w5;
      } else {
         psp2sgx_vertex_dms(vs_pa, vs->num_temps, vs_sa_regs, vs_out, vs->atomics,
                            &w2, &w4, &w5);
         d->vs->vs_dms_pa = vs_pa;
         d->vs->vs_dms_sa_regs = vs_sa_regs;
         d->vs->vs_dms_out = vs_out;
         d->vs->vs_dms_one = vs->atomics;
         d->vs->vs_dms_w2 = w2;
         d->vs->vs_dms_w4 = w4;
         d->vs->vs_dms_w5 = w5;
         d->vs->vs_dms_valid = true;
      }
   }
   /* an instanced draw's list holds one instance: the TA reads index n %
    * WRAPCOUNT at position n and gives the vertex PDS IR1 = n / WRAPCOUNT
    * (the SGX hardware notes).
    * A draw past the sequential list reads it in blocks, each a primitive
    * sequence of its own whose indices the VDM offsets by the block's first
    * place (word 2 bits 23:0, IDXOFF: b: the DDK's
    * DrawArraysBatchedStaticIndices): lists in whole primitives, a strip
    * from an even place (its winding) with the two places before it again.
    * Instances go block by block, so an instanced draw that long draws
    * each block's part of every instance before the next block */
   if (d->indirect) {
      /* the back link in a line of its own: the patch's stores leave the lists' lines dirty
       * in the SLC, which writes them back whole over what the CPU wrote since (docs/sgx
       * memory.md); up to it, the state block again, which the VDM reads past harmlessly */
      const unsigned words = ALIGN_POT(6 * d->indirect->blocks, INDIRECT_LINE / 4);
      uint32_t *lists;

      blk[0] = VDM_INDEXLIST | vdm_type << 26 | VDMI_PRES2 | VDMI_PRES3 | VDMI_PRES45;
      blk[1] = d->index_address;
      blk[2] = w2 | (d->index_size == 4 ? VDMI_IDXSIZE32 : 0);
      blk[3] = 0;
      blk[4] = w4 | ((vs_pds >> 4) & 0x0fffffff);
      blk[5] = w5 | VDMI_BATCH_INCREMENT | (vs_units & 0x1f);
      memcpy(d->indirect->list, blk, sizeof(d->indirect->list));
      assert(d->indirect->blocks >= 1 && d->indirect->blocks <= 64);
      /* the lists, the link back and the VDM's read-ahead past it */
      lists = psp2sgx_job_alloc(job, false, 4 * words + INDIRECT_LINE + VDM_GUARD_BYTES,
                                INDIRECT_LINE, &d->indirect->va);
      if (!lists)
         return false;
      d->indirect->bo = job->data.bo;
      for (i = 0; i < words; i++)
         lists[i] = d->indirect->state[i & 1];
      memset(lists + words, 0, 4 + VDM_GUARD_BYTES);
      /* Ensure room for the link plus up to 5 words (e.g. submit tail) so
       * the return VDM_LINK lands directly on the next stream word. */
      if (unlikely(!vdm_ensure(job, 6)))
         return false;
      *job->vdm_cur++ = VDM_LINK | (d->indirect->va >> 2);
      job->vdm_rem--;
      {
         const uint32_t next_va = job->vdm_cur_va +
            (uint32_t)(job->vdm_cur - job->vdm_base) * 4u;
         lists[words] = VDM_LINK | (next_va >> 2);
      }
   } else {
      uint32_t size = d->count, step = d->count, off = 0;

      if (d->seq_blocks) {
         assert(d->index_size == 2 && d->prim != MESA_PRIM_TRIANGLE_FAN);
         size = step = PSP2SGX_SEQ_INDICES;
         if (d->prim == MESA_PRIM_TRIANGLES)
            size = step = PSP2SGX_SEQ_INDICES - PSP2SGX_SEQ_INDICES % 3;
         else if (d->prim == MESA_PRIM_TRIANGLE_STRIP)
            step = size - 2;
      }
      for (;;) {
         const uint32_t n = MIN2(size, d->count - off);

         blk[0] = VDM_INDEXLIST | vdm_type << 26 | VDMI_PRES2 | VDMI_PRES3 |
                  VDMI_PRES45 | ((n * d->instances) & 0x3fffff);
         blk[1] = d->index_address;
         blk[2] = w2 | (d->index_size == 4 ? VDMI_IDXSIZE32 : 0) | off;
         blk[3] = d->instances > 1 ? n : 0;   /* WRAPCOUNT, 0 as Sony's single draws (a) */
         blk[4] = w4 | ((vs_pds >> 4) & 0x0fffffff);
         blk[5] = w5 | VDMI_BATCH_INCREMENT | (vs_units & 0x1f);
         vdm_put(job, blk, 6);
         if (off + size >= d->count)
            break;
         off += step;
      }
   }

   if (unlikely(job->vdm_oom))
      return false;
   job->num_draws++;
   return true;
}

/* ------------------------------------------------------------ scene */

struct psp2sgx_scene {
   struct psp2sgx_bo *bo;
   uint32_t req_base;           /* the kernel's BIF requestor base */
   uint32_t rgn_size, tpc_size; /* per core */
   uint32_t rgn_va[NUM_CORES], tpc_va[NUM_CORES];
   uint32_t extz_va;            /* ISP_ZLS_EXTZ_RGN_BASE, see get_scene */
   uint32_t bg_va;
   uint32_t *bg_map;
   int bg_fence[BG_SLOTS];
   uint32_t bg_syncobj[BG_SLOTS];
   uint64_t bg_seq[BG_SLOTS];
   unsigned bg_next;
};

/* The tiling of a render target (a: gpu_es4.c FUN_8100c898 and
 * FUN_8100c008) */
struct tiling {
   unsigned tx, ty, count, mx, my;
   uint32_t mtile1, mtile2, stride, te_screen, mte_screen;
   uint32_t rgn_size, tpc_size;
};

/* The macrotiles count pixel tiles, each side rounded up to four, or to two
 * along a side the samples double; TE_SCREEN and MTE_SCREEN are the pixels'.
 * The region headers and the tail pointer cache hold the sample tiles: 2x
 * twice the rows, 4x twice the rows and columns (a: Sony's 2x render, its
 * region array 0x300 bytes for a 32x32 target; FUN_8100c008 multiplies both
 * by the samples along each side) */
static void
tiling_setup(struct tiling *t, unsigned w, unsigned h, unsigned samples)
{
   unsigned p, sx, sy, rx, ry;

   psp2sgx_sample_grid(samples, &sx, &sy);
   rx = sx == 2 ? 2 : 4;
   ry = sy == 2 ? 2 : 4;
   t->tx = DIV_ROUND_UP(w, 32);
   t->ty = DIV_ROUND_UP(h, 32);
   if (w * h < 0x4b000) {
      t->count = 2;
      t->mx = align((t->tx + 1) / 2, rx);
      t->my = align((t->ty + 1) / 2, ry);
      t->mtile1 = t->mx << 22 | t->mx << 12 | t->mx;
      t->mtile2 = t->my << 22 | t->my << 12 | t->my;
   } else {
      t->count = 4;
      t->mx = align((t->tx + 3) / 4, rx);
      t->my = align((t->ty + 3) / 4, ry);
      t->mtile1 = 1u << 31 | t->mx << 22 | 2 * t->mx << 12 | 3 * t->mx;
      t->mtile2 = t->my << 22 | 2 * t->my << 12 | 3 * t->my;
   }
   t->stride = t->mx * t->my;
   t->te_screen = (t->ty - 1) << 12 | (t->tx - 1);
   t->mte_screen = (h - 1) << 12 | (w - 1);
   /* region headers: 12 bytes a tile of every macrotile; the tail pointer
    * cache: 8 bytes a tile of the next power-of-two square (a) */
   t->rgn_size = align(t->count * t->count * t->mx * sx * t->my * sy * 12, 64);
   p = util_next_power_of_two(MAX2(t->count * t->mx * sx, t->count * t->my * sy));
   t->tpc_size = align(p * p * 8, 64);
}

/* The multisample registers by the samples of a pixel, 1, 2 or 4: TE_AA
 * (AA along y, bit 30, and x, bit 31), 3D_AA_MODE (disabled, 2X, 4X) and the
 * sample positions of MTE_MULTISAMPLECTL and ISP_MULTISAMPLECTL, in
 * sixteenths of a pixel; MULTISAMPLECTL2 iterates at the pixel centre
 * either way (0x188). 1x and 2x are Sony's renders (a: first-triangle, fw
 * trace msaa2x-trace); 4x is the kernel's own table for libgxm's 4X, x and
 * y flags set, mode 2, 0xEAA26E26 (a: gpu_es4.c FUN_8100c898; the positions
 * measured, the SGX hardware notes) with the DDK's names for the fields
 * (b: sgx543defs.h) */
static const struct {
   uint32_t te_aa, aa_mode, positions;
} aa_regs[3] = {
   { 0, 0, 0x88 },                      /* the pixel centre */
   { 0x40000000, 1, 0xcc44 },           /* (0.25, 0.25), (0.75, 0.75) */
   { 0xc0000000, 2, 0xeaa26e26 },       /* the rotated grid */
};

static void
wait_fence(int fd)
{
   struct pollfd p = { .fd = fd, .events = POLLIN };

   while (poll(&p, 1, -1) < 0 && (errno == EINTR || errno == EAGAIN))
      ;
}

static void
scene_free(struct psp2sgx_scene *sc)
{
   for (unsigned i = 0; i < BG_SLOTS; i++)
      if (sc->bg_fence[i] >= 0)
         close(sc->bg_fence[i]);
   psp2sgx_bo_unreference(&sc->bo);
   FREE(sc);
}

void
psp2sgx_render_context_fini(struct psp2sgx_context *ctx)
{
   for (unsigned i = 0; i < ARRAY_SIZE(ctx->scenes); i++) {
      if (ctx->scenes[i])
         scene_free(ctx->scenes[i]);
      ctx->scenes[i] = NULL;
   }
}

/* The context's scene memory, big enough for the tiling: one BO in the
 * kernel's scene heap, which the requestor base the kernel writes lies
 * below, holding per core the region headers, one more region block for
 * ISP_ZLS_EXTZ_RGN_BASE, per core the tail pointer cache, and the
 * background object records.  Ping-ponged across two scene buffers so the
 * next render's TA does not collide with the previous render's 3D in flight. */
static struct psp2sgx_scene *
get_scene(struct psp2sgx_context *ctx, const struct tiling *t)
{
   struct psp2sgx_screen *screen = ctx->screen;
   const unsigned slot = ctx->scene_idx;
   struct psp2sgx_scene *sc = ctx->scenes[slot];
   uint32_t size, off, i;
   char *map;

   ctx->scene_idx = (slot + 1) % ARRAY_SIZE(ctx->scenes);
   if (sc && sc->rgn_size >= t->rgn_size && sc->tpc_size >= t->tpc_size)
      return sc;
   if (sc)
      scene_free(sc);           /* jobs that used it hold its BO */
   ctx->scenes[slot] = NULL;

   sc = CALLOC_STRUCT(psp2sgx_scene);
   if (!sc)
      return NULL;
   for (i = 0; i < BG_SLOTS; i++)
      sc->bg_fence[i] = -1;
   sc->rgn_size = t->rgn_size;
   sc->tpc_size = t->tpc_size;
   size = (NUM_CORES + 1) * t->rgn_size + NUM_CORES * t->tpc_size +
          BG_SLOTS * BG_SLOT_BYTES;
   sc->bo = psp2sgx_bo_create(screen, size,
                              PSP2SGX_BO_HEAP_SCENE,
                              "scene");
   map = sc->bo ? psp2sgx_bo_map(sc->bo) : NULL;
   if (!map) {
      scene_free(sc);
      return NULL;
   }
   /* the background tag counts 16-byte units from the requestor base in
    * 24 bits: everything lies within 256 MiB above it (a) */
   sc->req_base = screen->scene_req_base;
   assert(sc->bo->gpu_va >= sc->req_base &&
          sc->bo->gpu_va + size - sc->req_base <= 0x10000000u);
   off = 0;
   for (i = 0; i < NUM_CORES; i++, off += t->rgn_size)
      sc->rgn_va[i] = sc->bo->gpu_va + off;
   sc->extz_va = sc->bo->gpu_va + off;
   off += t->rgn_size;
   for (i = 0; i < NUM_CORES; i++, off += t->tpc_size)
      sc->tpc_va[i] = sc->bo->gpu_va + off;
   sc->bg_va = sc->bo->gpu_va + off;
   sc->bg_map = (uint32_t *)(map + off);
   /* the tail pointer caches start zeroed (a); the region headers are
    * written by TE_RGNHDR_INIT (c) */
   memset(map + NUM_CORES * t->rgn_size, 0, t->rgn_size + NUM_CORES * t->tpc_size);
   ctx->scenes[slot] = sc;
   return sc;
}

/* A background record slot the GPU is done with */
static unsigned
get_bg_slot(struct psp2sgx_context *ctx, struct psp2sgx_scene *sc)
{
   struct psp2sgx_screen *screen = ctx->screen;
   unsigned slot = sc->bg_next;

   sc->bg_next = (slot + 1) % BG_SLOTS;
   if (sc->bg_syncobj[slot]) {
      if (ctx->submit_seq - sc->bg_seq[slot] >= PSP2SGX_SYNCOBJ_RING) {
         /* The ring handle was recycled for a newer submit; wait on the scene
          * BO's own dma_resv (almost always already idle). */
         psp2sgx_bo_wait(sc->bo, PSP2SGX_BO_WAIT_WRITE, UINT64_MAX);
      } else {
         uint32_t handle = sc->bg_syncobj[slot];
         struct drm_syncobj_wait w = {
            .handles = (uintptr_t)&handle,
            .timeout_nsec = INT64_MAX,
            .count_handles = 1,
            .flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL,
         };
         if (psp2sgx_ioctl(screen, DRM_IOCTL_SYNCOBJ_WAIT, &w) < 0)
            psp2sgx_bo_wait(sc->bo, PSP2SGX_BO_WAIT_WRITE, UINT64_MAX);
      }
      sc->bg_syncobj[slot] = 0;
      sc->bg_seq[slot] = 0;
   }
   if (sc->bg_fence[slot] >= 0) {
      wait_fence(sc->bg_fence[slot]);
      close(sc->bg_fence[slot]);
      sc->bg_fence[slot] = -1;
   }
   return slot;
}

void
psp2sgx_render_submitted(struct psp2sgx_job *job, int fence_fd, uint32_t syncobj)
{
   struct psp2sgx_scene *sc = job->scene;

   if (!sc || (!syncobj && fence_fd < 0))
      return;
   for (unsigned i = 0; i < 2; i++) {
      int slot = i ? job->bg_slot2 : job->bg_slot;

      if (slot < 0)
         continue;
      if (sc->bg_fence[slot] >= 0) {
         close(sc->bg_fence[slot]);
         sc->bg_fence[slot] = -1;
      }
      if (syncobj) {
         sc->bg_syncobj[slot] = syncobj;
         sc->bg_seq[slot] = job->ctx->submit_seq;
      } else {
         sc->bg_syncobj[slot] = 0;
         sc->bg_seq[slot] = 0;
         sc->bg_fence[slot] = dup(fence_fd);
      }
   }
}

/* ------------------------------------------------------------ render */

static void
op_write(struct util_dynarray *ops, uint32_t reg, uint32_t value)
{
   struct drm_psp2sgx_reg_op op = {
      .op = PSP2SGX_REG_WRITE, .reg = reg, .value = value, .mask = 0,
   };

   util_dynarray_append_typed(ops, struct drm_psp2sgx_reg_op, op);
}

/* PSP2SGX_REG_PARTIAL or _RELOAD: the last write of reg as (written & ~mask) | value */
static void
op_variant(struct util_dynarray *ops, uint32_t kind, uint32_t reg, uint32_t value,
           uint32_t mask)
{
   struct drm_psp2sgx_reg_op op = {
      .op = kind, .reg = reg, .value = value, .mask = mask,
   };

   util_dynarray_append_typed(ops, struct drm_psp2sgx_reg_op, op);
}

static void
op_wait(struct util_dynarray *ops, uint32_t reg, uint32_t mask)
{
   struct drm_psp2sgx_reg_op op = {
      .op = PSP2SGX_REG_WAIT, .reg = reg, .value = mask, .mask = mask,
   };

   util_dynarray_append_typed(ops, struct drm_psp2sgx_reg_op, op);
}

/* The six PBE words of a linear 32-bit target (b: pixeventpbesetup.c for
 * the layout; a: Sony's values for the counts, stride and sizes) */
/* A background object record in a slot of the scene (*slot): what every pixel of a tile
 * starts as, the target's contents (load, tex its texture state words) or the clear colour.
 * Its ISP_BGOBJTAG, or 0. */
static uint32_t
bg_object(struct psp2sgx_job *job, struct psp2sgx_scene *sc, bool load, const uint32_t *tex,
          int *slot)
{
   struct psp2sgx_screen *screen = job->ctx->screen;
   struct psp2sgx_render_statics *st = screen->render;
   struct pds_builder b;
   uint32_t bg_sec, bg_prim, *rec, bg_rec_va, *bg_colour, bg_colour_va, sa_chunks, i;
   unsigned bg_sec_units, bg_prim_units;
   float du = 0.0f, dv = 0.0f;

   if (load) {
      unsigned kick, douti, tex01, tex23;

      /* The primary reads the target at the pixel before the program runs
       * (a non-dependent read): a DOUTI texture issue of the record's UVs
       * (TC0) with the target's state words in the DOUTT, FCONV NONE so a
       * U8888 texel comes back as one word in the order its swizzle gives,
       * into pa0; the program copies pa0 to o0 once the read is in
       * (TEXTUREDEP). No SA: the secondary only kicks the dummy. The
       * DDK's GLES2 background object loads its render surface so (b:
       * opengles2/accum.c SetupBGObject; codegen/pds/pds.c for the order
       * DOUTU, DOUTI, DOUTT), and Sony's shell reads a framebuffer through
       * DOUTT FCONV NONE (a: the Vita emulator's software renderer banded while it
       * took that for F16). The read alone starts the task: TEXLASTISSUE
       * marks it the last issue (a: DevKit tbk104, the device tree's
       * gpu/pdsreuse, every loaded pixel right).
       *
       * A tile no geometry of the render reaches is EMPTY in every core's
       * region headers (a: DevKit TA dump) and most likely not rendered at
       * all (c, see ISP_IPFMISC below): it keeps its memory, which is what
       * the load would store, so the load is right either way. */
      bg_sec = secondary_pds(job, 0, 0, doutu0(screen, 1, st->dummy_fs, 0), 0,
                             &bg_sec_units);
      pds_init(&b);
      kick = pds_pair(&b, 0, doutu0(screen, 1, st->bg_load_fs, 0),
                      DOUTU1_SDSOFT | DOUTU1_TEXTUREDEP);
      pds_word(&b, 1, 0);               /* DOUTU word 2 */
      douti = pds_word(&b, 1, DOUTI_TEXISSUE_TC(0) | DOUTI_TEXLASTISSUE |
                              DOUTI_USEISSUE_NONE);
      tex01 = pds_pair(&b, 0, tex[0], tex[1]);
      tex23 = pds_pair(&b, 1, tex[2], tex[3]);
      pds_emit(&b, pds_doutu(kick, 0));
      pds_emit(&b, pds_douti_tex(1, douti, 1));
      pds_emit(&b, pds_doutt(tex01, tex23, PDS_FCONV_NONE));
      pds_emit(&b, PDS_HALT);
      bg_prim = put_pds(job, &b, 16, &bg_prim_units);
      sa_chunks = 0;
      /* Point sampling reads texel floor(u * w). Where the iterators
       * evaluate is not measured: at the pixel centre, as the model reads
       * MULTISAMPLECTL2's XY4, or at its corner (gpu_es4 moves its
       * rectangle half a pixel for some targets, FUN_8100c008's 0x3ff8).
       * With the UVs a quarter texel on, u * w is x + 0.75 or x + 0.25,
       * texel x either way (c). */
      du = 0.25f / job->width;
      dv = 0.25f / job->height;
   } else {
      /* The secondary DMAs the colour into sa0 of every pipe, which takes
       * an SA chunk in the record's size word. A primary's DOUTA does not
       * reach the pixels: it writes an attribute chunk that only one task
       * per primitive and tile reads back, so the old DOUTA-into-pa0
       * background showed stale attributes. The DevKit renders the colour
       * this way (b: the Vita emulator, evidence/sgx/devkit-20260926, pixel-probe
       * runs 01, 10-16). */
      bg_colour = psp2sgx_job_alloc(job, false, 4, 16, &bg_colour_va);
      if (!bg_colour)
         return 0;
      *bg_colour = job->clear_color ? job->clear_value : 0;
      bg_sec = secondary_pds(job, bg_colour_va, 1,
                             doutu0(screen, 1, st->dummy_fs, 0), 0,
                             &bg_sec_units);
      pds_init(&b);
      i = pds_pair(&b, 0, doutu0(screen, 1, st->bg_fs, 0), DOUTU1_SDSOFT);
      pds_word(&b, 1, 0);
      pds_emit(&b, pds_doutu(i, 0));
      pds_emit(&b, PDS_HALT);
      bg_prim = put_pds(job, &b, 16, &bg_prim_units);
      sa_chunks = 1;                    /* one 32-register chunk, for sa0 */
   }
   if (!bg_sec || !bg_prim)
      return 0;
   *slot = (int)get_bg_slot(job->ctx, sc);
   rec = sc->bg_map + *slot * (BG_SLOT_BYTES / 4);
   bg_rec_va = sc->bg_va + *slot * BG_SLOT_BYTES;
   /* the record (a: gpu_es4.c FUN_8100c008): PDS state, the UVs of the
    * three corners, 2 and 0, then X/Y (16.4 fixed point, +1024) and Z of
    * (0,0), (w,0), (0,h) */
   rec[0] = pds_ptr(bg_sec, bg_sec_units);
   rec[1] = 1u << 27 /* PIXELSIZE 1 */ | 0u << 22 /* PDSTASKSIZE 16 */ |
            sa_chunks << 17 /* SECATTRSIZE */ |
            3u << 15 /* USETASKSIZE 4 */ | pds_msbs(bg_sec, bg_prim);
   rec[2] = pds_ptr(bg_prim, bg_prim_units);
   rec[3] = fui_(du);
   rec[4] = fui_(dv);
   rec[5] = fui_(1.0f + du);
   rec[6] = fui_(dv);
   rec[7] = fui_(du);
   rec[8] = fui_(1.0f + dv);
   rec[9] = 2;
   rec[10] = 0;
   rec[11] = 0x4000u << 16 | 0x4000u;
   rec[12] = fui_(1.0f);
   rec[13] = ((job->width + 0x400) * 0x10) << 16 | 0x4000u;
   rec[14] = fui_(1.0f);
   rec[15] = 0x4000u << 16 | (job->height + 0x400) * 0x10;
   rec[16] = fui_(1.0f);
   return (((bg_rec_va - sc->req_base) >> 4) & 0xffffff) | 2u << 24;
}

static bool
pbe_words(struct psp2sgx_job *job, uint32_t pbe[6])
{
   struct psp2sgx_resource *rsc;
   const struct psp2sgx_rt_format *fmt;
   unsigned level = job->cbuf.level, w = job->width, h = job->height;
   uint32_t addr, stride_px;

   if (!job->cbuf.texture) {
      /* no colour buffer (depth alone, or no attachment): the emit the tile
       * needs, clipped to nothing, which stores nothing and still ends the
       * tile (docs/sgx/pbe.md) */
      memset(pbe, 0, 6 * sizeof(pbe[0]));
      pbe[0] = 256u << 8;
      pbe[4] = 4095u | 4095u << 12;
      return true;
   }
   rsc = psp2sgx_resource(job->cbuf.texture);
   fmt = psp2sgx_rt_format(job->cbuf.format);
   addr = psp2sgx_resource_address(rsc, level, job->cbuf.first_layer);
   if ((fmt && !fmt->pbe) || rsc->samples_kept) {
      /* target 0 is the program's (a texture keeping its samples too, sgx_key
       * fs.rt_samples): the emit the tile needs, clipped to nothing (XMIN and
       * YMIN past XMAX and YMAX) */
      pbe[0] = 256u << 8;
      pbe[1] = addr & ~3u;
      pbe[2] = 0;
      pbe[3] = 0;
      pbe[4] = 4095u | 4095u << 12;
      pbe[5] = 0;
      return true;
   }
   if (!fmt || addr & 3)
      return false;
   if (rsc->twiddled) {
      /* a cube face: the PBE's TWIDDLED store is the texture unit's
       * SWIZZLED order, from a base on 128 bytes (the Vita emulator
       * docs/sgx/pbe.md); faces of 4 texels and small levels are not */
      if (addr & 127) {
         mesa_loge_once("psp2sgx: a cube face %u texels a side at level %u is not a render target",
                        job->width, level);
         return false;
      }
   } else if (rsc->stride[level] % 8) {
      return false;
   }
   stride_px = rsc->stride[level] / fmt->cpp;
   if (rsc->samples_kept) {
      /* a multisampled texture keeps its samples: the plain emit stores the
       * render's sample tiles, its sizes and clip in samples */
      psp2sgx_resource_texels(rsc, &w, &h);
   }
   /* COUNT 256 = a 32x32 tile over 4 pipes; SWIZ ABGR stores R, G, B, A
    * and ARGB stores B, G, R, A; PACKMODE the format's (U8888, or a mode
    * that stores o0's word or its low bytes as they are), MEMLAYOUT
    * linear or twiddled */
   pbe[0] = fmt->pbe_mode | 256u << 8 | (fmt->swap_rb ? 1u : 0) << 20 |
            (rsc->twiddled ? 2u << 26 : 0);
   pbe[1] = addr;
   pbe[2] = (stride_px - 1) >> 1;
   pbe[3] = 0;
   /* XSIZE/YSIZE: log2 of the size in 16-pixel units, as Sony writes
    * them for 960x544 (a: 5, 5); twiddled surfaces need them (b) */
   pbe[4] = util_logbase2(DIV_ROUND_UP(w, 16)) << 24 | util_logbase2(DIV_ROUND_UP(h, 16)) << 28;
   pbe[5] = (w - 1) | (h - 1) << 12;
   return true;
}

bool
psp2sgx_render_emit(struct psp2sgx_job *job, struct util_dynarray *ops)
{
   struct psp2sgx_context *ctx = job->ctx;
   struct psp2sgx_screen *screen = ctx->screen;
   struct psp2sgx_render_statics *st = screen->render;
   struct psp2sgx_scene *sc;
   struct tiling t;
   struct pds_builder b;
   unsigned samples, aa;
   uint32_t pbe[6], eot, term_pds, dummy_pds, ev_va;
   struct psp2sgx_bo *eot_chunk = NULL;
   uint32_t zls_ctl, zls_base, stencil_base, zls_load = 0, zls_store = 0;
   uint32_t stream_va, region, bg_tag, reload_tag;
   unsigned term_units, dummy_units, n, i, k;
   uint32_t tex[4];
   bool load, readable;

   job->bg_slot = -1;
   job->bg_slot2 = -1;
   if (!job->width || !job->height || job->width > 4096 || job->height > 4096)
      return false;
   if (!pbe_words(job, pbe)) {
      mesa_loge_once("psp2sgx: render target layout not supported");
      return false;
   }
   if (screen->debug & PSP2SGX_DEBUG_JOBS)
      fprintf(screen->debug_out, "psp2sgx: render %ux%u, pbe %08x %08x %08x %08x %08x %08x\n",
              job->width, job->height, pbe[0], pbe[1], pbe[2], pbe[3], pbe[4], pbe[5]);
   /* the samples of a pixel: the colour buffer's, which a depth buffer
    * beside it shares (a complete framebuffer's attachments agree), the
    * depth buffer's alone, or a framebuffer without attachments' own */
   samples = MAX2(job->cbuf.texture ? MAX2(job->cbuf.nr_samples, job->cbuf.texture->nr_samples) :
                  job->zsbuf.texture ? MAX2(job->zsbuf.nr_samples, job->zsbuf.texture->nr_samples) :
                  job->samples, 1);
   assert(samples == 1 || samples == 2 || samples == 4);
   assert(!job->zsbuf.texture ||
          MAX2(MAX2(job->zsbuf.nr_samples, job->zsbuf.texture->nr_samples), 1) == samples);
   aa = samples == 4 ? 2 : samples - 1;
   tiling_setup(&t, job->width, job->height, samples);
   sc = get_scene(ctx, &t);
   if (!sc)
      return false;
   job->scene = sc;
   psp2sgx_job_add_bo(job, sc->bo, true);
   psp2sgx_job_add_bo(job, st->chunk[0], false);
   psp2sgx_job_add_bo(job, st->chunk[1], false);
   /* a multisampled render's end of tile averages each pixel's samples
    * (SCALE_AA) unless its target keeps them */
   {
      const bool kept = job->cbuf.texture && psp2sgx_resource(job->cbuf.texture)->samples_kept;

      eot = eot_program(screen, pbe, samples > 1 && !kept, &eot_chunk);
   }
   if (!eot)
      return false;
   psp2sgx_job_add_bo(job, eot_chunk, false);

   /* ---- close the control stream ---- */
   {
      unsigned tx0 = 0, tx1 = t.tx - 1, ty0 = 0, ty1 = t.ty - 1;
      if (job->cbuf.texture) {
         struct psp2sgx_resource *crsc = psp2sgx_resource(job->cbuf.texture);
         if (crsc->has_damage) {
            tx0 = MIN2(crsc->dmg_x0 / 32, t.tx - 1);
            tx1 = MIN2((crsc->dmg_x1 - 1) / 32, t.tx - 1);
            ty0 = MIN2(crsc->dmg_y0 / 32, t.ty - 1);
            ty1 = MIN2((crsc->dmg_y1 - 1) / 32, t.ty - 1);
         }
      }
      region = tx0 << 24 | tx1 << 16 | ty0 << 8 | ty1;  /* TARNDCLIP */
   }

   /* the dummy vertex secondary block (a: Sony's 0x0800e100) */
   dummy_pds = secondary_pds(job, 0, 0, doutu0(screen, 0, st->dummy_vs, 0), 0,
                             &dummy_units);
   /* the terminate state: PA0 = TERMINATE presence (0x2000), PA1 = the
    * render's tile rectangle, the last DOUTA twice more for BRN31988, then
    * the 2-word state copy program (b: PDSGenerateTerminateStateProgram;
    * 48 bytes of data as Sony's (a)) */
   pds_init(&b);
   k = pds_pair(&b, 0, 0x2000, pds_douta1(0));
   n = pds_pair(&b, 0, region, pds_douta1(1));
   i = pds_pair(&b, 0, doutu0(screen, 0, st->copy_terminate, 0), 0);
   pds_word(&b, 1, 0);
   pds_emit(&b, pds_douta(k));
   pds_emit(&b, pds_douta(n));
   pds_emit(&b, pds_douta(n));
   pds_emit(&b, pds_douta(n));
   pds_emit(&b, pds_doutu(i, 0));
   pds_emit(&b, PDS_HALT);
   term_pds = put_pds(job, &b, 16, &term_units);
   if (!dummy_pds || !term_pds)
      return false;
   {
      uint32_t tail[5] = {
         VDM_STATE | (dummy_pds >> 4),
         (uint32_t)dummy_units << 27 | VDMS_USEPIPE_ALL | VDMS_SECONDARY,
         VDM_STATE | VDM_LASTTASK | (term_pds >> 4),
         (uint32_t)term_units << 27 | VDMS_SD | VDMS_MTE_EMIT |
            VDMS_USEPIPE(1) | VDMS_PARTITIONS(1) | 1,
         VDM_TERMINATE,
      };

      vdm_put(job, tail, 5);
   }
   if (unlikely(job->vdm_oom || !job->vdm_cur))
      return false;
   memset(job->vdm_cur, 0, VDM_GUARD_BYTES);
   stream_va = job->vdm_first_va;

   /* ---- the pixel event program (b: the DDK template, patched) ---- */
   {
      uint32_t data[12] = {
         doutu0(screen, 1, eot, 6), 0,          /* EOT: 6 temps */
         doutu0(screen, 1, st->eor, 2), 0,      /* EOR: a temp pair */
         doutu0(screen, 1, st->ptoff, 0), 0, 0,
         0xfffeffff, 0x100, 0x30000 /* EOR2: PBENABLE | ENDOFRENDER */,
         0x20000, 0,
      };
      uint32_t *p = psp2sgx_job_alloc(job, true, sizeof(data) +
                                      sizeof(pixel_event_code), 16, &ev_va);

      if (!p)
         return false;
      memcpy(p, data, sizeof(data));
      memcpy(p + 12, pixel_event_code, sizeof(pixel_event_code));
   }

   /* ---- the background object: what every pixel of a tile starts as ---- */
   /* A render that clears starts from the clear colour. One that does not
    * starts from the target's contents: a render ends wherever the driver
    * flushes (a framebuffer change, a clear after draws, a transfer of a
    * resource the job uses), and the next render of the same target goes
    * on from what the last one stored. A transparent background there
    * wiped every tile the later render drew in (on DevKit, Android's
    * notification shade showed the wallpaper in the tiles around
    * its icons and text). */
   {
      struct psp2sgx_resource *crsc = job->cbuf.texture ? psp2sgx_resource(job->cbuf.texture) : NULL;
      load = !job->clear_color && !(crsc && crsc->color_invalid) &&
             psp2sgx_rt_format(job->cbuf.format) &&
             psp2sgx_rt_format(job->cbuf.format)->pbe;
      if (crsc)
         crsc->color_invalid = job->color_invalidate_after;
   }
   readable = psp2sgx_rt_format(job->cbuf.format) &&
              psp2sgx_rt_format(job->cbuf.format)->pbe &&
              psp2sgx_rt_texture_words(&job->cbuf, job->width, job->height, tex);
   if (load && !readable) {
      mesa_loge_once("psp2sgx: render target cannot be read back; renders "
                     "without a clear start transparent");
      load = false;
   }
   bg_tag = bg_object(job, sc, load, tex, &job->bg_slot);
   if (!bg_tag)
      return false;
   /* After a partial render (the kernel's, when the binning runs out of the
    * parameter buffer) every tile goes on from what it stored. Non-PBE targets
    * are written directly by the fragment shader so PBE never wipes them. */
   reload_tag = 0;
   {
      const struct psp2sgx_rt_format *rt_fmt =
         job->cbuf.texture ? psp2sgx_rt_format(job->cbuf.format) : NULL;
      const bool pbe_rt = rt_fmt && rt_fmt->pbe &&
                          !psp2sgx_resource(job->cbuf.texture)->samples_kept;

      if (!load && pbe_rt) {
         if (readable) {
            reload_tag = bg_object(job, sc, true, tex, &job->bg_slot2);
            if (!reload_tag)
               return false;
         } else {
            mesa_loge_once("psp2sgx: render target cannot be read back; a partial "
                           "render of it starts from the clear colour again");
         }
      }
   }

   /* ======== TA pass (a: the order of Sony's microkernel) ========
    * The parameter buffer is the kernel's, one for every context: it
    * writes the requestor bases, loaded the free lists once, and stores
    * and loads the scene's DPM state slot between the TA and the 3D, whose
    * deallocation gives the pages back.  The TA allocates in slot 1, the
    * 3D frees in slot 0 (DPM_STATE_CONTEXT_ID 5, then 0xd with NCOP). */
   op_write(ops, R_DPM_STATE_CONTEXT_ID, 0xd);

   /* tiling engine and MTE, in Sony's order.  TE_PSG: COMPLETEONTERMINATE
    * only.  Sony sets EXTERNALZBUFFER (0x02000000) only with a depth buffer
    * (ZLSCTL 0x025440e8, 628 kicks) and leaves it out without one (ZLSCTL
    * 0, 102 kicks: 0x00400000 here, 0x01400000 at the kick) (a); this
    * driver renders without depth load or store */
   op_write(ops, R_TE_AA, aa_regs[aa].te_aa);
   op_write(ops, R_TE_MTILE1, t.mtile1);
   op_write(ops, R_TE_MTILE2, t.mtile2);
   op_write(ops, R_TE_SCREEN, t.te_screen);
   op_write(ops, R_TE_MTILE, t.stride);
   op_write(ops, R_TE_PSG, 0x00400000);
   for (i = 0; i < NUM_CORES; i++) {
      op_write(ops, R_CORE(i, R_TE_PSGREGION_BASE), sc->rgn_va[i]);
      op_write(ops, R_CORE(i, R_TE_TPC_BASE), sc->tpc_va[i]);
   }
   op_write(ops, R_MTE_CTRL, 0xa2);
   op_write(ops, R_MTE_WCOMPARE, 0x358637bd);           /* 1e-6 */
   op_write(ops, R_MTE_WCLAMP, 0x358637bd);
   op_write(ops, R_MTE_SCREEN, t.mte_screen);
   op_write(ops, R_MTE_FIXED_POINT, 0);
   op_write(ops, R_MTE_MULTISAMPLECTL, aa_regs[aa].positions);
   op_write(ops, R_VDM_CTRL_STREAM_BASE, stream_va);

   /* scene reset: the TA's slot cleared */
   op_write(ops, R_DPM_STATE_CONTEXT_ID, 5);
   op_write(ops, R_MASTER_VDM_PIM, 1);
   op_write(ops, R_MASTER_DPM_TASK_DPLIST, 1);
   op_write(ops, R_TE_RGNHDR_INIT, 1);
   op_write(ops, R_DPM_STATE_CONTEXT_ID, 0xd);
   op_write(ops, R_DPM_TASK_STATE, 2);
   op_write(ops, R_DPM_TASK_CONTROL, 2);
   op_write(ops, R_MTE_OTPM_OP, 1);
   op_wait(ops, R_EVENT_STATUS,
           EV_OTPM_INV | EV_DPM_CONTROL_CLEAR | EV_DPM_STATE_CLEAR);
   op_write(ops, R_EVENT_HOST_CLEAR,
            EV_OTPM_INV | EV_DPM_CONTROL_CLEAR | EV_DPM_STATE_CLEAR);
   op_wait(ops, R_EVENT_STATUS2, EV2_TE_RGNHDR_INIT_COMPLETE);
   op_write(ops, R_EVENT_HOST_CLEAR2, EV2_TE_RGNHDR_INIT_COMPLETE);
   op_wait(ops, R_MASTER_VDM_PIM_STATUS, 1);
   op_wait(ops, R_MASTER_DPM_DPLIST_STATUS, 1);
   op_write(ops, R_MASTER_DPM_DPLIST_CLEAR, 1);

   /* start: TE_PSG as Sony's for a render without depth, with
    * ENABLE_CONTEXT_STATE_RESTORE: every core's TE starts from the TE_STATE
    * just written instead of the state the last scene left (a: Sony sets it
    * on every kick; DevKit read TE_STATE 0x000a0000/0x00050000
    * after a TA) */
   op_write(ops, R_DPM_MTILE_ABORTED, 0);
   for (i = 0; i < NUM_CORES; i++)
      op_write(ops, R_CORE(i, R_TE_STATE), 0);
   op_write(ops, R_TE_PSG, 0x01400000);
   op_write(ops, R_VDM_START, 1);

   /* TA done: the master bank's copy of the bit (c: which bank latches it
    * is open), cleared in both */
   op_wait(ops, R_MASTER_EVENT_STATUS, EV_TA_FINISHED);
   op_write(ops, R_EVENT_HOST_CLEAR, EV_TA_FINISHED);
   op_write(ops, R_MASTER_EVENT_HOST_CLEAR, EV_TA_FINISHED);
   op_write(ops, R_MASTER_DPM_PROACTIVE_PIM_SPEC, 0x1fff);
   op_write(ops, R_TE_TPCCONTROL, 0x40000000);          /* flush */
   op_wait(ops, R_EVENT_STATUS, EV_TPC_FLUSH);
   op_write(ops, R_EVENT_HOST_CLEAR, EV_TPC_FLUSH);

   /* ======== 3D pass (a: Sony's order; the DPM's part is the kernel's) ======== */

   /* each core's visibility counters (psp2sgx_query.c) */
   for (i = 0; i < NUM_CORES; i++)
      op_write(ops, R_CORE(i, R_ISP_VISREGBASE),
               ctx->vis_bo && psp2sgx_job_uses_bo(job, ctx->vis_bo, true) ?
               ctx->vis_bo->gpu_va + i * PSP2SGX_VIS_CORE_BYTES : 0);
   op_write(ops, R_ISP_RENDBOX1, 0);
   op_write(ops, R_ISP_RENDBOX2, 0);
   op_write(ops, R_PIXELBE, 0x80);
   op_write(ops, R_ISP_RENDER, 0);
   op_write(ops, R_ISP_RGN_BASE, sc->rgn_va[0]);
   for (i = 1; i < NUM_CORES; i++)
      op_write(ops, R_MASTER_ISP_RGN_BASE(i), sc->rgn_va[i]);
   op_write(ops, R_MASTER_ISP_RGN, t.rgn_size);
   /* PROCESSEMPTY (bit 8) invokes the background shader on tiles with no TA
    * primitives, letting full-screen single-RT and depth-only clears skip clear_quad(). */
   const bool pe = (job->clear_color && !job->clear_draws && job->cbuf.texture != NULL) ||
                   (job->clear_depth && !job->cbuf.texture && job->zsbuf.texture != NULL);
   op_write(ops, R_ISP_IPFMISC, pe ? 0x100u : 0u);
   op_write(ops, R_ISP_OGL_MODE, 1);
   op_write(ops, R_ISP_PERPENDICULAR, 0x1e3ce508);      /* 1e-20 */
   op_write(ops, R_ISP_CULLVALUE, 0x1e3ce508);
   for (i = 0; i < NUM_CORES; i++)
      op_write(ops, R_CORE(i, R_ISP_ZLS_EXTZ_RGN_BASE), sc->extz_va);
   op_write(ops, R_ISP_DBIAS, 0xe9);
   op_write(ops, R_3D_AA_MODE, aa_regs[aa].aa_mode);
   op_write(ops, R_4KX4K_RENDER, 0);
   /* Depth and stencil in memory, for a render that uses them: loaded
    * unless the render clears both or memory holds nothing, stored unless
    * the buffer was invalidated since its last use. Linear rows of whole
    * tiles, EXTERNALZBUFFER, forced load and store, I24ZI8S with the
    * stencil in the word, I16ZI16Z, or F32Z with the stencil in a plane of
    * its own (libgxm's DF32_S8), as another driver for this GPU does
    * (the SGX hardware notes). A multisampled buffer's rows and tiles
    * are of samples (psp2sgx_resource.c), ZLSEXTENT its sample tiles a
    * row: Sony's 2x render stores one 32x32-sample tile a row for a 32x32
    * target (a: fw trace msaa2x-trace) */
   zls_ctl = 0;
   zls_base = 0;
   stencil_base = 0;
   if (job->zsbuf.texture && job->zs_used) {
      struct psp2sgx_resource *zs = psp2sgx_resource(job->zsbuf.texture);
      const bool has_s = util_format_has_stencil(util_format_description(zs->base.format));
      const bool f32 = zs->base.format == PIPE_FORMAT_Z32_FLOAT ||
                       zs->base.format == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT;
      const uint32_t fmt = zs->cpp == 2 ? 2 : f32 ? 0 : 1;

      const uint32_t zs_addr = psp2sgx_resource_address(zs, 0, job->zsbuf.first_layer);

      assert(zs->bo->gpu_va >= sc->req_base &&
             zs_addr - sc->req_base < 0x10000000u);
      zls_base = zs_addr - sc->req_base;
      /* the separate stencil moves only with ENABLE, bit 0 of its bases
       * (the SGX hardware notes); its offset is from the BO's start */
      if (zs->stencil_offset)
         stencil_base = (zs->bo->gpu_va + zs->stencil_offset +
                         job->zsbuf.first_layer * zs->stencil_layer_size - sc->req_base) | 1u;
      zls_ctl = 1u << 20 | (zs->stride[0] / zs->cpp / 32 - 1) << 3;
      zls_load = 1u << 14 | 1u << 1 | (has_s ? 1u << 13 : 0) | fmt << 21;
      zls_store = 1u << 18 | 1u << 2 | (has_s ? 1u << 17 : 0) | fmt << 24;
      if (zs->zs_valid && !(job->clear_depth && (job->clear_stencil || !has_s)))
         zls_ctl |= zls_load;
      if (job->zs_store)
         zls_ctl |= zls_store;
      zs->zs_valid = job->zs_store;
   }
   op_write(ops, R_ISP_ZLSCTL, zls_ctl);
   /* a partial render stores depth and stencil, every render after one loads them */
   if (zls_store) {
      op_variant(ops, PSP2SGX_REG_PARTIAL, R_ISP_ZLSCTL, zls_store, ZLS_STORE_BITS);
      op_variant(ops, PSP2SGX_REG_RELOAD, R_ISP_ZLSCTL, zls_load, ZLS_LOAD_BITS);
   }
   op_write(ops, R_ISP_ZLOAD_BASE, zls_base);
   op_write(ops, R_ISP_ZSTORE_BASE, zls_base);
   op_write(ops, R_ISP_STENCIL_LOAD_BASE, stencil_base);
   op_write(ops, R_ISP_STENCIL_STORE_BASE, stencil_base);
   op_write(ops, R_ISP_BGOBJDEPTH,
            fui_(job->clear_depth ? job->clear_z : 1.0f));
   /* MASK | ENABLEBGTAG, the starting stencil */
   op_write(ops, R_ISP_BGOBJ, 0x300 | (job->clear_stencil ? job->clear_s : 0));
   op_write(ops, R_ISP_BGOBJTAG, bg_tag);
   if (reload_tag)
      op_variant(ops, PSP2SGX_REG_RELOAD, R_ISP_BGOBJTAG, reload_tag, ~0u);
   op_write(ops, R_ISP_MULTISAMPLECTL, aa_regs[aa].positions);
   op_write(ops, R_ISP_MULTISAMPLECTL2, 0x188);
   op_write(ops, R_ISP_TAGCTRL, 8);
   op_write(ops, R_ISP_MTILE1, t.mtile1);
   op_write(ops, R_ISP_MTILE2, t.mtile2);
   op_write(ops, R_ISP_MTILE, t.stride);
   op_write(ops, R_DOUBLE_PIXEL_PARTITIONS, 0);         /* (b) */
   op_write(ops, R_EVENT_PIXEL_PDS_EXEC, ev_va);
   op_write(ops, R_EVENT_PIXEL_PDS_DATA, 3);            /* 48 bytes */
   op_write(ops, R_EVENT_PIXEL_PDS_INFO, 0x4000);       /* (a)(b) */
   for (i = NUM_CORES; i-- > 0;)                         /* (a): 3 to 0 */
      op_write(ops, R_CORE(i, R_PDS_PP_INDEPENDANT_STATE), 0);
   op_write(ops, R_ISP_START_RENDER, 1);

   op_wait(ops, R_MASTER_EVENT_STATUS, EV_PIXELBE_END_RENDER);
   op_write(ops, R_EVENT_HOST_CLEAR, EV_PIXELBE_END_RENDER | EV_DPM_3D_MEM_FREE);
   op_write(ops, R_MASTER_EVENT_HOST_CLEAR,
            EV_PIXELBE_END_RENDER | EV_DPM_3D_MEM_FREE);
   return true;
}
