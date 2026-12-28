/*
 * Copyright © 2026 Willi Ye
 * SPDX-License-Identifier: MIT
 *
 * The psp2sgx screen: the PlayStation Vita's PowerVR SGX543MP4+ behind the
 * psp2sgx DRM driver: OpenGL ES 2.0, and ES 3.0 as it is being built.
 */
#ifndef PSP2SGX_SCREEN_H
#define PSP2SGX_SCREEN_H

#include <stdio.h>
#include <stdint.h>

#include "pipe/p_screen.h"
#include "util/list.h"
#include "util/simple_mtx.h"
#include "util/slab.h"
#include "util/u_queue.h"

struct psp2sgx_bo;
struct disk_cache;

/* A bump allocator over BOs of one heap, for data that lives as long as the
 * screen (shader code) */
/* a chunk of a stage's code window and the bytes of it that programs still
 * use (psp2sgx_upload_code, psp2sgx_free_code) */
struct psp2sgx_code_chunk {
   struct psp2sgx_bo *bo;       /* NULL: a free slot */
   uint32_t live;
};

struct psp2sgx_suballoc {
   uint32_t heap;
   uint32_t chunk_size;
   int cur;                     /* the chunk being filled, -1 for none */
   uint32_t offset;
   struct psp2sgx_code_chunk *chunks;
   unsigned num_chunks;
};

struct hash_table_u64;
struct renderonly;

struct psp2sgx_screen {
   struct pipe_screen base;
   int fd;
   struct renderonly *ro;

   uint32_t core_id, core_revision, num_cores;
   uint32_t general_base, general_size;
   uint32_t code_vertex_base, code_fragment_base, code_window_size;
   uint32_t pds_base, pds_size;
   /* the kernel's scene window: the requestor base and the scene heap */
   uint32_t scene_req_base, scene_heap_base, scene_heap_size;
   uint32_t max_reg_ops;
   uint32_t cdram_size;         /* 0: no CDRAM (every BO in system memory) */

#define PSP2SGX_BO_CACHE_BUCKETS 16

   simple_mtx_t bo_lock;
   struct list_head bo_cache;   /* idle BOs of the general and PDS heaps (LRU order) */
   struct list_head bo_buckets[2][PSP2SGX_BO_CACHE_BUCKETS];
   uint32_t bo_cache_bytes;

   /* exported and imported BOs by GEM handle: an import of a buffer this
    * file already has returns the handle it has, which must stay one BO */
   simple_mtx_t handles_lock;
   struct hash_table_u64 *bo_handles;

   /* USSE code of both stages, uploaded once per compiled variant */
   simple_mtx_t code_lock;
   struct psp2sgx_suballoc code[2];     /* vertex, fragment */

   struct slab_parent_pool transfer_pool;
   unsigned debug;
   /* where the debug flags' output goes (psp2sgx_screen.c, debug_output) */
   FILE *debug_out;

   /* the USSE programs every render uses (psp2sgx_render.c) */
   struct psp2sgx_render_statics *render;

   /* the disk shader cache: st/mesa's linked NIR and the compiled variants
    * (psp2sgx_program.c), stored through EGL_ANDROID_blob_cache */
   struct disk_cache *disk_cache;

   /* cached pre-signalled sync_file fd for idle fence exports */
   int signalled_fd;

   /* monotonic job tag sequence (upper 28 bits of bo->last_job_tag) */
   uint32_t job_seq;

   /* parallel shader compilation queue (KHR_parallel_shader_compile) */
   struct util_queue compiler_queue;
};

#define PSP2SGX_DEBUG_SHADERS   (1 << 0)        /* print IR and words */
#define PSP2SGX_DEBUG_JOBS      (1 << 1)        /* dump submitted jobs */
#define PSP2SGX_DEBUG_NOCACHE   (1 << 2)        /* skip the disk shader cache */
#define PSP2SGX_DEBUG_BO        (1 << 3)        /* log BO creations */
#define PSP2SGX_DEBUG_PTLA      (1 << 4)        /* log every 2D copy */
#define PSP2SGX_DEBUG_SPILL     (1 << 8)        /* log the programs that spill to scratch */

static inline struct psp2sgx_screen *
psp2sgx_screen(struct pipe_screen *p)
{
   return (struct psp2sgx_screen *)p;
}

struct pipe_screen *psp2sgx_screen_create(int fd);
struct pipe_screen *psp2sgx_screen_create_renderonly(int fd, struct renderonly *ro);

/* Uploads code into the stage's window, its phase markers placed for the
 * address and its `temps` temporaries: returns the GPU address or 0 */
uint32_t psp2sgx_upload_code(struct psp2sgx_screen *screen, unsigned stage,
                             const void *code, uint32_t size, unsigned temps,
                             struct psp2sgx_bo **chunk);
uint32_t psp2sgx_upload_code_aligned(struct psp2sgx_screen *screen, unsigned stage,
                                     const void *code, uint32_t size, unsigned temps,
                                     uint32_t align, struct psp2sgx_bo **chunk);
void psp2sgx_free_code(struct psp2sgx_screen *screen, unsigned stage, uint32_t va,
                       uint32_t size);

bool psp2sgx_is_format_supported(struct pipe_screen *pscreen, enum pipe_format format,
                                 enum pipe_texture_target target, unsigned sample_count,
                                 unsigned storage_sample_count, unsigned usage);
bool psp2sgx_format_supported_texture(enum pipe_format format);
bool psp2sgx_format_supported_rt(enum pipe_format format);
bool psp2sgx_format_supported_vertex(enum pipe_format format);
bool psp2sgx_vertex_unpacked(enum pipe_format format);

#endif
