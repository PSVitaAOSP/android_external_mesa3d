/*
 * Copyright © 2026 Willi Ye
 * SPDX-License-Identifier: MIT
 *
 * Buffer objects, and a cache of idle ones: the draw path allocates its
 * per-scene memory (control streams, PDS programs, attribute images) from
 * BOs that come back here once the GPU is done with them.
 */
#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#include "util/bitscan.h"
#include "util/log.h"
#include "util/hash_table.h"
#include "util/os_time.h"
#include "util/u_memory.h"

#include "psp2sgx_bo.h"
#include "psp2sgx_screen.h"

/* keep idle BOs for this long, and no more than this many bytes of them */
#define CACHE_SECONDS   4
#define CACHE_BYTES     (16u << 20)

static void
bo_free(struct psp2sgx_bo *bo)
{
   struct psp2sgx_screen *screen = bo->screen;

   if (screen->debug & PSP2SGX_DEBUG_BO)
      mesa_logi("psp2sgx: BO %s, %u bytes at 0x%08x: closed", bo->name, bo->size, bo->gpu_va);
   if (bo->map)
      psp2sgx_munmap(screen, bo->map, bo->size);
   psp2sgx_gem_close(screen, bo->handle);
   FREE(bo);
}

static inline struct list_head *
bo_bucket(struct psp2sgx_screen *screen, uint32_t size, uint32_t heap)
{
   unsigned h = (heap == PSP2SGX_BO_HEAP_PDS) ? 1 : 0;
   unsigned pages = size >> 12;
   unsigned b = pages ? util_logbase2(pages) : 0;
   if (b >= PSP2SGX_BO_CACHE_BUCKETS)
      b = PSP2SGX_BO_CACHE_BUCKETS - 1;
   return &screen->bo_buckets[h][b];
}

static void
cache_trim(struct psp2sgx_screen *screen, int64_t now)
{
   list_for_each_entry_safe(struct psp2sgx_bo, bo, &screen->bo_cache,
                            cache_link) {
      if (now - bo->cache_time < CACHE_SECONDS * 1000000ll &&
          screen->bo_cache_bytes <= CACHE_BYTES)
         break;
      list_del(&bo->cache_link);
      list_del(&bo->bucket_link);
      screen->bo_cache_bytes -= bo->size;
      bo_free(bo);
   }
}

/* An idle cached BO of the heap, placement and size, or NULL */
static struct psp2sgx_bo *
cache_get(struct psp2sgx_screen *screen, uint32_t size, uint32_t flags)
{
   struct list_head *bucket = bo_bucket(screen, size, flags & PSP2SGX_BO_HEAP_MASK);
   struct psp2sgx_bo *found = NULL;
   int checked = 0;

   simple_mtx_lock(&screen->bo_lock);
   list_for_each_entry(struct psp2sgx_bo, bo, bucket, bucket_link) {
      if (bo->size != size || bo->flags != flags)
         continue;
      if ((flags & PSP2SGX_BO_CDRAM) && !bo->cdram)
         continue;
      if (!psp2sgx_bo_wait(bo, PSP2SGX_BO_WAIT_WRITE, 0)) {
         if (++checked >= 4)
            break;
         continue;
      }
      list_del(&bo->cache_link);
      list_del(&bo->bucket_link);
      screen->bo_cache_bytes -= bo->size;
      found = bo;
      break;
   }
   simple_mtx_unlock(&screen->bo_lock);
   if (found) {
      pipe_reference_init(&found->reference, 1);
      found->gpu_written = false;
   }
   return found;
}

/*
 * flags: a PSP2SGX_BO_HEAP_*.  Every object goes to CDRAM where the kernel
 * has it (the Vita's LPDDR is short: buffers, staging and job memory too),
 * and the allocation fails when CDRAM is full.
 */
struct psp2sgx_bo *
psp2sgx_bo_create(struct psp2sgx_screen *screen, uint32_t size, uint32_t flags,
                  const char *name)
{
   struct drm_psp2sgx_bo_create create;
   struct psp2sgx_bo *bo;
   uint32_t heap = flags & PSP2SGX_BO_HEAP_MASK;

   size = (size + 4095) & ~4095u;
   if (!size)
      size = 4096;
   /* Kernel tries CDRAM first and falls back to shmem on -ENOMEM unless
    * PSP2SGX_BO_CDRAM is explicitly requested (scanout/VIP). */
   if (heap == PSP2SGX_BO_HEAP_GENERAL || heap == PSP2SGX_BO_HEAP_PDS) {
      bo = cache_get(screen, size, flags);
      if (bo) {
         bo->name = name;
         if (screen->debug & PSP2SGX_DEBUG_BO)
            mesa_logi("psp2sgx: BO %s, %u bytes at 0x%08x, heap %u: cache", name, size,
                      bo->gpu_va, heap);
         return bo;
      }
   }
   const int64_t t0 = (screen->debug & PSP2SGX_DEBUG_BO) ? os_time_get_nano() : 0;

   memset(&create, 0, sizeof(create));
   create.size = size;
   create.flags = flags;
   if (psp2sgx_ioctl(screen, DRM_IOCTL_PSP2SGX_BO_CREATE, &create)) {
      /* the address space may be full of cached BOs */
      simple_mtx_lock(&screen->bo_lock);
      cache_trim(screen, INT64_MAX);
      simple_mtx_unlock(&screen->bo_lock);
      if (psp2sgx_ioctl(screen, DRM_IOCTL_PSP2SGX_BO_CREATE, &create)) {
         mesa_loge("psp2sgx: BO_CREATE of %u bytes (%s) failed: %s",
                   size, name, strerror(errno));
         return NULL;
      }
   }
   if (screen->debug & PSP2SGX_DEBUG_BO)
      mesa_logi("psp2sgx: BO %s, %u bytes at 0x%08x, heap %u: kernel, %lld us", name, size,
                create.gpu_va, heap, (long long)((os_time_get_nano() - t0) / 1000));

   bo = CALLOC_STRUCT(psp2sgx_bo);
   if (!bo) {
      psp2sgx_gem_close(screen, create.handle);
      return NULL;
   }
   pipe_reference_init(&bo->reference, 1);
   bo->screen = screen;
   bo->handle = create.handle;
   bo->size = size;
   bo->gpu_va = create.gpu_va;
   bo->heap = heap;
   bo->flags = flags;
   bo->cdram = create.placement == PSP2SGX_BO_PLACEMENT_CDRAM;
   bo->name = name;
   list_inithead(&bo->cache_link);
   list_inithead(&bo->bucket_link);
   return bo;
}

/*
 * The BO of a GEM handle this file has, one per handle: the kernel keeps a
 * single reference and GPU address per handle, so a second BO's close would
 * take both from the first, whose GPU address a later BO then gets.  Android's
 * SurfaceFlinger imports the same window buffer again for a new EGLImage and
 * drops the old one: the image left sampled another buffer's memory, and
 * later imports failed (EGL_BAD_ALLOC on DevKit).
 */
static struct psp2sgx_bo *
bo_open_handle(struct psp2sgx_screen *screen, uint32_t handle, bool close_on_err)
{
   struct drm_psp2sgx_bo_info info;
   struct psp2sgx_bo *bo;

   simple_mtx_lock(&screen->handles_lock);
   bo = _mesa_hash_table_u64_search(screen->bo_handles, handle);
   if (bo) {
      pipe_reference(NULL, &bo->reference);
      simple_mtx_unlock(&screen->handles_lock);
      return bo;
   }
   memset(&info, 0, sizeof(info));
   info.handle = handle;
   if (psp2sgx_ioctl(screen, DRM_IOCTL_PSP2SGX_BO_INFO, &info)) {
      mesa_loge("psp2sgx: BO_INFO of handle %u failed: %s", handle,
                strerror(errno));
      simple_mtx_unlock(&screen->handles_lock);
      if (close_on_err)
         psp2sgx_gem_close(screen, handle);
      return NULL;
   }
   bo = CALLOC_STRUCT(psp2sgx_bo);
   if (!bo) {
      simple_mtx_unlock(&screen->handles_lock);
      if (close_on_err)
         psp2sgx_gem_close(screen, handle);
      return NULL;
   }
   pipe_reference_init(&bo->reference, 1);
   bo->screen = screen;
   bo->handle = handle;
   bo->size = (uint32_t)info.size;
   bo->gpu_va = info.gpu_va;
   bo->heap = PSP2SGX_BO_HEAP_GENERAL;
   bo->flags = bo->heap;
   bo->name = "shared";
   bo->shared = true;
   list_inithead(&bo->cache_link);
   _mesa_hash_table_u64_insert(screen->bo_handles, handle, bo);
   simple_mtx_unlock(&screen->handles_lock);
   return bo;
}

struct psp2sgx_bo *
psp2sgx_bo_open_handle(struct psp2sgx_screen *screen, uint32_t handle)
{
   return bo_open_handle(screen, handle, false);
}

struct psp2sgx_bo *
psp2sgx_bo_import_dmabuf(struct psp2sgx_screen *screen, int fd)
{
   uint32_t handle;

   if (psp2sgx_prime_fd_to_handle(screen, fd, &handle)) {
      mesa_loge("psp2sgx: dma-buf import failed: %s", strerror(errno));
      return NULL;
   }
   /* An import of a buffer this file already has returns the same handle,
    * which bo_open_handle() finds in the screen's table */
   return bo_open_handle(screen, handle, true);
}

int
psp2sgx_bo_export_dmabuf(struct psp2sgx_bo *bo)
{
   int fd = -1;

   if (psp2sgx_prime_handle_to_fd(bo->screen, bo->handle, &fd))
      return -1;
   psp2sgx_bo_share(bo);
   return fd;
}

/* The BO leaves this file: a later import of it here returns its handle */
void
psp2sgx_bo_share(struct psp2sgx_bo *bo)
{
   simple_mtx_lock(&bo->screen->handles_lock);
   bo->shared = true;
   _mesa_hash_table_u64_insert(bo->screen->bo_handles, bo->handle, bo);
   simple_mtx_unlock(&bo->screen->handles_lock);
}

void *
psp2sgx_bo_map(struct psp2sgx_bo *bo)
{
   struct drm_psp2sgx_bo_info info;

   if (bo->map)
      return bo->map;
   if (bo->map_failed)
      return NULL;
   memset(&info, 0, sizeof(info));
   info.handle = bo->handle;
   if (psp2sgx_ioctl(bo->screen, DRM_IOCTL_PSP2SGX_BO_INFO, &info)) {
      bo->map_failed = true;
      mesa_loge("psp2sgx: BO_INFO failed: %s", strerror(errno));
      return NULL;
   }
   bo->map = psp2sgx_mmap(bo->screen, info.mmap_offset, bo->size);
   if (!bo->map)
      bo->map_failed = true;
   return bo->map;
}

bool
psp2sgx_bo_wait(struct psp2sgx_bo *bo, uint32_t op, uint64_t timeout_ns)
{
   struct drm_psp2sgx_bo_wait wait;
   int64_t deadline;

   /* the kernel takes an absolute CLOCK_MONOTONIC time */
   if (timeout_ns == 0) {
      deadline = 0;
   } else if (timeout_ns >= (uint64_t)INT64_MAX / 2) {
      deadline = INT64_MAX;
   } else {
      deadline = os_time_get_nano() + (int64_t)timeout_ns;
   }
   memset(&wait, 0, sizeof(wait));
   wait.handle = bo->handle;
   wait.op = op;
   wait.timeout_ns = deadline;
   return psp2sgx_ioctl(bo->screen, DRM_IOCTL_PSP2SGX_BO_WAIT, &wait) == 0;
}

void
psp2sgx_bo_last_unreference(struct psp2sgx_bo *bo)
{
   struct psp2sgx_screen *screen = bo->screen;
   int64_t now;

   if (bo->shared || (bo->heap != PSP2SGX_BO_HEAP_GENERAL &&
                      bo->heap != PSP2SGX_BO_HEAP_PDS)) {
      bo_free(bo);
      return;
   }
   now = os_time_get();
   simple_mtx_lock(&screen->bo_lock);
   bo->cache_time = now;
   list_addtail(&bo->cache_link, &screen->bo_cache);
   list_addtail(&bo->bucket_link, bo_bucket(screen, bo->size, bo->heap));
   screen->bo_cache_bytes += bo->size;
   cache_trim(screen, now);
   simple_mtx_unlock(&screen->bo_lock);
}

/* Under the table's lock, so that an import cannot find a BO being freed */
void
psp2sgx_bo_unreference_shared(struct psp2sgx_bo *bo)
{
   struct psp2sgx_screen *screen = bo->screen;

   simple_mtx_lock(&screen->handles_lock);
   if (pipe_reference(&bo->reference, NULL)) {
      _mesa_hash_table_u64_remove(screen->bo_handles, bo->handle);
      bo_free(bo);
   }
   simple_mtx_unlock(&screen->handles_lock);
}

void
psp2sgx_bo_cache_free_all(struct psp2sgx_screen *screen)
{
   simple_mtx_lock(&screen->bo_lock);
   cache_trim(screen, INT64_MAX);
   simple_mtx_unlock(&screen->bo_lock);
}
