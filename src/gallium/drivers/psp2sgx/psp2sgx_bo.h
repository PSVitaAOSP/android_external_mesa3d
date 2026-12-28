/*
 * Copyright © 2026 Willi Ye
 * SPDX-License-Identifier: MIT
 *
 * Buffer objects of the psp2sgx kernel driver.  Every BO has an address in
 * this file's GPU address space from the moment it exists; the heap it was
 * created in decides the range (general memory, the two USSE code windows,
 * the PDS heap).  PSP2SGX_BO_CDRAM with the heap asks for CDRAM, which the
 * kernel gives when it has room (see psp2sgx_bo_create).
 */
#ifndef PSP2SGX_BO_H
#define PSP2SGX_BO_H

#include <stdbool.h>
#include <stdint.h>

#include "pipe/p_state.h"
#include "util/u_inlines.h"
#include "util/list.h"

#include "drm-uapi/psp2sgx_drm.h"

struct psp2sgx_screen;

struct psp2sgx_bo {
   /* Cache line 0 (0..31 B): hot draw/submit lookup and mapping fields. */
   struct pipe_reference reference;
   uint32_t gpu_va;
   uint32_t handle;
   uint32_t size;
   uint32_t last_job_tag;
   void *map;
   bool gpu_written;            /* written by a GPU job or PTLA blit since last CPU wait */
   bool shared;                 /* exported or imported: never cached */
   bool cdram;                  /* the kernel placed it in CDRAM */
   bool map_failed;             /* BO_INFO or mmap failed: avoid repeating syscalls */

   /* Cold metadata, idle-cache links, and slow-path job hint. */
   struct psp2sgx_screen *screen;
   uint32_t heap;               /* PSP2SGX_BO_HEAP_* */
   uint32_t flags;              /* as created: heap | PSP2SGX_BO_CDRAM */
   const char *name;

   /* in the screen's cache of idle BOs */
   struct list_head cache_link;
   struct list_head bucket_link;
   int64_t cache_time;
   /* O(1) hint for psp2sgx_job find_bo() */
   void *last_job;
   uint32_t last_job_idx;
};

struct psp2sgx_bo *psp2sgx_bo_create(struct psp2sgx_screen *screen,
                                     uint32_t size, uint32_t flags,
                                     const char *name);
struct psp2sgx_bo *psp2sgx_bo_import_dmabuf(struct psp2sgx_screen *screen,
                                            int fd);
struct psp2sgx_bo *psp2sgx_bo_open_handle(struct psp2sgx_screen *screen,
                                          uint32_t handle);
int psp2sgx_bo_export_dmabuf(struct psp2sgx_bo *bo);
void psp2sgx_bo_share(struct psp2sgx_bo *bo);
void *psp2sgx_bo_map(struct psp2sgx_bo *bo);
bool psp2sgx_bo_wait(struct psp2sgx_bo *bo, uint32_t op, uint64_t timeout_ns);
void psp2sgx_bo_last_unreference(struct psp2sgx_bo *bo);
void psp2sgx_bo_unreference_shared(struct psp2sgx_bo *bo);
void psp2sgx_bo_cache_free_all(struct psp2sgx_screen *screen);

static inline struct psp2sgx_bo *
psp2sgx_bo_reference(struct psp2sgx_bo *bo)
{
   pipe_reference(NULL, &bo->reference);
   return bo;
}

static inline void
psp2sgx_bo_unreference(struct psp2sgx_bo **bo)
{
   if (!*bo)
      return;
   if ((*bo)->shared)
      psp2sgx_bo_unreference_shared(*bo);
   else if (pipe_reference(&(*bo)->reference, NULL))
      psp2sgx_bo_last_unreference(*bo);
   *bo = NULL;
}

/* The kernel interface; psp2sgx_kernel.c talks to the DRM device, a host
 * test links its own model instead */
int psp2sgx_ioctl(struct psp2sgx_screen *screen, unsigned long request,
                  void *arg);
void *psp2sgx_mmap(struct psp2sgx_screen *screen, uint64_t offset,
                   uint32_t size);
void psp2sgx_munmap(struct psp2sgx_screen *screen, void *map, uint32_t size);
int psp2sgx_prime_fd_to_handle(struct psp2sgx_screen *screen, int fd,
                               uint32_t *handle);
int psp2sgx_prime_handle_to_fd(struct psp2sgx_screen *screen, uint32_t handle,
                               int *fd);
void psp2sgx_gem_close(struct psp2sgx_screen *screen, uint32_t handle);
/* A slice of the trace's gfx category (atrace on Android, nothing while not
 * traced, nothing elsewhere): where the driver waits or works at length */
void psp2sgx_trace_begin(const char *name);
void psp2sgx_trace_end(void);

#endif
