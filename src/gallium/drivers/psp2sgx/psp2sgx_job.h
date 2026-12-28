/*
 * Copyright © 2026 Willi Ye
 * SPDX-License-Identifier: MIT
 *
 * Jobs: one render of one framebuffer.  Draws add their programs and
 * control stream blocks to the job; the flush turns it into the register
 * operations of a tiling (TA) pass and a render (3D) pass and submits them.
 */
#ifndef PSP2SGX_JOB_H
#define PSP2SGX_JOB_H

#include <stdbool.h>
#include <stdint.h>

#include "pipe/p_state.h"
#include "util/u_dynarray.h"

#include "psp2sgx_bo.h"
#include "psp2sgx_context.h"

/* A bump allocator over BOs of one heap for the job's data */
struct psp2sgx_arena {
   uint32_t heap;
   struct psp2sgx_bo *bo;
   uint32_t offset;
};

/* A chunk of a context's arena pool: free, or held by a submitted job's BO resv */
struct psp2sgx_chunk {
   struct psp2sgx_bo *bo;
};

/* One attribute's fetch: `words` 32-bit words per vertex from
 * address + index * stride into primary attributes pa..pa + words - 1 */
struct psp2sgx_fetch {
   uint32_t address;
   uint32_t stride;
   /* 0: by the vertex (IR0); n: by the instance (IR1) / n, as the high
    * half of IR1 x magic when n > 1 */
   uint32_t divisor;
   uint16_t magic;
   uint8_t pa;
   uint8_t words;
};

/* fs_link of gl_FragCoord, which no vertex output feeds */
#define PSP2SGX_LINK_POSITION   0xff

/* Everything a draw needs from the gallium state, resolved */
/*
 * An indirect draw's index lists (ES 3.1): its count, instances and first vertex or index
 * are in GPU memory, so a patch dispatch (psp2sgx_indirect_patch) writes the lists in the
 * job's data, which the control stream links to at `word`; the lists' last word, at
 * `back`, links back to the word after it, written when the flush places the stream
 * (psp2sgx_render.c). Until the patch runs the lists are the draw's state block three
 * times over each: nothing drawn.
 */
struct psp2sgx_indirect {
   unsigned word;
   uint32_t *back;
};

/* What psp2sgx_job_draw leaves for an indirect draw's patch */
struct psp2sgx_indirect_words {
   /* in: the index lists the draw takes, a block of the sequential list each (a
    * non-indexed draw past it, psp2sgx_draw.c indirect_blocks), one for an indexed draw */
   unsigned blocks;
   uint32_t list[6];            /* out: an index list, its count and index offset 0 */
   uint32_t state[2];           /* out: the draw's state block */
   struct psp2sgx_bo *bo;       /* out: the BO of the lists the patch writes */
   uint32_t va;
};

struct psp2sgx_draw {
   enum mesa_prim prim;
   uint32_t count;              /* vertices, or indices, of one instance */
   uint32_t instances;          /* 1 or more: IR1 counts them (WRAPCOUNT) */
   /* gl_VertexID's base: a non-indexed draw's first vertex, an indexed
    * draw's index bias */
   uint32_t first;
   uint32_t first_instance;     /* gl_InstanceIndex's base (Vulkan's firstInstance) */
   uint32_t gs_prims;           /* a geometry draw's input primitives (SGX_SA_GS_PRIMS) */
   uint32_t index_address;
   uint8_t index_size;          /* 2 or 4: the PDS adds IR0's high half for 4 */
   /* count is past the context's sequential list (index_address): the VDM
    * reads the list in blocks, each with its first place as the index
    * offset, and the PDS adds IR0's high half (psp2sgx_render.c) */
   bool seq_blocks;
   /* an indirect draw: its index list's words go here (struct psp2sgx_indirect); the
    * instances its divisors are exact for, the vertices its streams hold (prepare_fetch) */
   struct psp2sgx_indirect_words *indirect;
   uint32_t max_instances, max_vertices;

   struct psp2sgx_variant *vs, *fs;
   struct psp2sgx_fetch fetch[SGX_MAX_ATTRIBS];
   unsigned num_fetch;
   /* the secondary attribute images, in GPU memory */
   uint32_t vs_sa_address, fs_sa_address;
   bool vs_sa_fresh, fs_sa_fresh;
   /* fragment varying k is the vertex program's varying fs_link[k], or
    * gl_FragCoord (PSP2SGX_LINK_POSITION) */
   uint8_t fs_link[SGX_MAX_VARYINGS];
   /* the state words of the textures the PDS reads (sgx_shader::pds_tex[]) */
   uint32_t pds_tex[SGX_MAX_FS_PDS_TEX][4];

   /* raster state */
   bool cull_front, cull_back, front_ccw;
   /* a triangle's ISP object type: 0 filled, PSP2SGX_TRI_LINE its edges, PSP2SGX_TRI_POINT its
    * corners (the rasterizer's fill mode, one for both faces) */
   uint8_t tri_obj;
   bool depth_test, depth_write;
   uint8_t depth_func;          /* PIPE_FUNC_* */
   bool scissor;
   uint16_t scissor_minx, scissor_miny, scissor_maxx, scissor_maxy;
   float viewport_scale[3], viewport_translate[3];
   /* the stencil test, when the target has a stencil and the state enables
    * it: ISP C and the reference of the hardware's front words (a positive
    * area, rows going down) and back words */
   bool stencil;
   uint32_t stencil_c[2];
   uint8_t stencil_ref[2];
   /* 0, or a mask-update object (PSP2SGX_MASK_*): no colour, the covered
    * samples' mask set or cleared */
   uint8_t mask_update;
   /* 0, or the visibility counter its passing samples count into, + 1
    * (psp2sgx_query.c) */
   uint16_t vis;
};

/* libgxm's SCE_GXM_POLYGON_MODE_TRIANGLE_LINE and _POINT, the ISP A word's 17:15 */
#define PSP2SGX_TRI_LINE   5
#define PSP2SGX_TRI_POINT  6

#define PSP2SGX_MASK_SET   1
#define PSP2SGX_MASK_CLEAR 2

struct psp2sgx_job {
   struct psp2sgx_context *ctx;
   /* a draw's program wrote memory: a memory barrier submits the job (psp2sgx_compute.c) */
   bool stores;
   /* the code chunks last added to bos, vertex and fragment: a draw adds its
    * programs' chunks when they differ (psp2sgx_job_draw) */
   struct psp2sgx_bo *code_bo[2];
   struct psp2sgx_bo *sec_code_bo[2];
   /* Per-job cache of the last uploaded SGX_SA_LITERAL_BASE per stage */
   const struct sgx_shader *lit_sh[2];
   uint32_t lit_va[2];
   uint32_t width, height;
   /* a framebuffer without attachments: its samples (0 or 1: one) */
   uint8_t samples;
   /* the exact scissor's mask (psp2sgx_draw.c): the rectangle it is cleared
    * outside of, x0 y0 x1 y1 (mask_active), and the tiles it may be clear in,
    * in pixels on the tile grid (mask_dirty) */
   bool mask_active, mask_dirty;
   uint16_t mask_rect[4], mask_tiles[4];
   /* copies of the framebuffer's surfaces, holding texture references;
    * cbuf.texture is NULL without a colour buffer */
   struct pipe_surface cbuf;
   struct pipe_surface zsbuf;

   /* referenced BOs: psp2sgx_bo pointers, with write flags beside */
   struct util_dynarray bos;
   struct util_dynarray bo_flags;

   struct psp2sgx_arena data;           /* general heap */
   struct psp2sgx_arena pds;            /* PDS heap */
   /* the context's chunks the job took: struct psp2sgx_bo *, by arena */
   struct util_dynarray chunks[2];
   struct util_dynarray vdm;            /* control stream words, copied at flush */
   struct util_dynarray indirect;       /* struct psp2sgx_indirect */
   unsigned num_draws;
   unsigned clear_draws;                /* of them, a colour clear's quad */

   bool clear_color;
   uint32_t clear_value;                /* packed as the target stores it */
   bool clear_depth;
   float clear_z;
   bool clear_stencil;
   uint8_t clear_s;
   /* a draw or clear used the depth-stencil buffer; one did since its last
    * invalidate (the swap's): load it before, store it after the render */
   bool zs_used, zs_store;
   /* a draw or clear wrote it: a program that samples it waits for the store */
   bool zs_written;
   /* invalidate_resource(COLOR) called while draws were already queued on cbuf:
    * keep loading for this job, then mark cbuf color_invalid for the next job */
   bool color_invalidate_after;
   /* explicit 3D->TA barrier (Vulkan): wait for prior 3D before starting TA */
   bool ta_wait_3d;
   /* image-only ALL_GRAPHICS/ALL_COMMANDS barrier: only wait if TA reads images/textures */
   bool ta_wait_3d_img;

   /* the scene and background record slots the render uses, or NULL / -1 */
   struct psp2sgx_scene *scene;
   int bg_slot, bg_slot2;       /* the background records' slots (bg_slot2: the reload) */

   /* per-job draw PDS / MTE state packet memoization */
   struct psp2sgx_variant *last_fs_variant;
   uint8_t last_fs_link[SGX_MAX_VARYINGS];
   uint32_t last_pds_tex[SGX_MAX_FS_PDS_TEX][4];
   uint32_t last_fs_prim, last_fs_prim_units;
   /* 4-entry per-job secondary PDS caches (match vs_pds_cache) */
#define PSP2SGX_SEC_PDS_CACHE 4
   struct {
      uint32_t sa, num_sa, sec_va, pds, units;
   } fs_sec_cache[PSP2SGX_SEC_PDS_CACHE], vs_sec_cache[PSP2SGX_SEC_PDS_CACHE];
   uint8_t fs_sec_next, vs_sec_next;
   uint8_t last_fs_sec_slot, last_vs_sec_slot;
   bool has_last_state;
   uint32_t last_state[24];
   uint32_t last_state_fs_sec, last_state_fs_prim;
   unsigned last_state_fs_sec_units, last_state_fs_prim_units;
   uint32_t last_copy_pds, last_copy_units;
   /* last emitted VDM_STATE blocks in the current control stream */
   bool has_emitted_copy_pds;
   uint32_t last_emitted_copy_pds;
   uint32_t last_emitted_vs_sec;
   unsigned last_emitted_vs_sa_regs;
   /* 4-entry per-job vertex fetch PDS (vs_pds) memoization cache */
#define PSP2SGX_VS_PDS_CACHE 4
   struct {
      bool valid;
      uint32_t code_va;
      uint8_t num_temps;
      uint8_t sysval_pa;
      uint8_t flags;
      uint8_t num_fetch;
      struct psp2sgx_fetch fetch[SGX_MAX_ATTRIBS];
      uint32_t vs_pds;
      unsigned vs_units;
      unsigned vs_pa;
   } vs_pds_cache[PSP2SGX_VS_PDS_CACHE];
   unsigned vs_pds_next;
   uint8_t last_vs_pds_slot;
   uint32_t last_sa_va[2];
   uint32_t last_sa_len[2];
   const struct sgx_shader *last_sa_sh[2];
   uint32_t last_sa_img[2][128] __attribute__((aligned(16)));
};

struct psp2sgx_job *psp2sgx_job_create(struct psp2sgx_context *ctx);
void psp2sgx_job_destroy(struct psp2sgx_job *job);
/* The job of the current framebuffer, created on first use */
struct psp2sgx_job *psp2sgx_get_job(struct psp2sgx_context *ctx);

void psp2sgx_job_add_bo_flags_slow(struct psp2sgx_job *job,
                                   struct psp2sgx_bo *bo, uint8_t flags);

static inline void
psp2sgx_job_add_bo_flags(struct psp2sgx_job *job, struct psp2sgx_bo *bo,
                         uint8_t flags)
{
   unsigned n = util_dynarray_num_elements(&job->bos, struct psp2sgx_bo *);
   struct psp2sgx_bo **bos = (struct psp2sgx_bo **)job->bos.data;

   if (bo->last_job == job && bo->last_job_idx < n && bos[bo->last_job_idx] == bo) {
      if (flags & PSP2SGX_SUBMIT_BO_WRITE)
         bo->gpu_written = true;
      ((uint8_t *)job->bo_flags.data)[bo->last_job_idx] |= flags;
      return;
   }
   psp2sgx_job_add_bo_flags_slow(job, bo, flags);
}

static inline void
psp2sgx_job_add_bo(struct psp2sgx_job *job, struct psp2sgx_bo *bo, bool write)
{
   psp2sgx_job_add_bo_flags(job, bo, write ? PSP2SGX_SUBMIT_BO_WRITE : 0);
}

static inline void
psp2sgx_job_add_bo_ta(struct psp2sgx_job *job, struct psp2sgx_bo *bo, bool write)
{
   psp2sgx_job_add_bo_flags(job, bo,
                            (write ? PSP2SGX_SUBMIT_BO_WRITE : 0) |
                            (job->ctx->is_vulkan ? 0 : PSP2SGX_SUBMIT_BO_TA));
}
bool psp2sgx_job_uses_bo(struct psp2sgx_job *job, struct psp2sgx_bo *bo,
                         bool write_only);
void *psp2sgx_job_alloc_slow(struct psp2sgx_job *job, bool pds, uint32_t size,
                             uint32_t align, uint32_t *va);
/* Space in the job's data (general heap) or PDS arena: CPU pointer, GPU
 * address in *va; NULL when out of memory. align must be a power of two. */
static inline void *
psp2sgx_job_alloc(struct psp2sgx_job *job, bool pds, uint32_t size,
                  uint32_t align, uint32_t *va)
{
   struct psp2sgx_arena *a = pds ? &job->pds : &job->data;

   if (a->bo && a->bo->map) {
      const uint32_t offset = (a->offset + align - 1) & ~(align - 1);

      if (size <= a->bo->size && offset <= a->bo->size - size) {
         a->offset = offset + size;
         *va = a->bo->gpu_va + offset;
         return (char *)a->bo->map + offset;
      }
   }
   return psp2sgx_job_alloc_slow(job, pds, size, align, va);
}
/* The data arena's chunk that holds GPU address va, an allocation of no more than a chunk */
struct psp2sgx_bo *psp2sgx_job_data_chunk(struct psp2sgx_job *job, uint32_t va);

/* Adds a draw's programs and control stream blocks */
bool psp2sgx_job_draw(struct psp2sgx_job *job, const struct psp2sgx_draw *d);

/* Submits the job; returns its fence fd when want_fence_fd is set (or fallback), else -1 */
int psp2sgx_job_submit(struct psp2sgx_context *ctx, struct psp2sgx_job *job,
                       bool want_fence_fd);

/* The context's arena chunks, freed */
void psp2sgx_job_chunks_fini(struct psp2sgx_context *ctx);

#endif
