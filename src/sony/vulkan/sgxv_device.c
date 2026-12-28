/*
 * Copyright © 2026 Willi Ye
 * SPDX-License-Identifier: MIT
 *
 * The device: the GL driver's screen on its own render node file (its own GPU address space,
 * as each GL context's screen) and one context, the queue's. Memory as the GL driver's buffer
 * objects, buffers as offsets in them, images as its resources placed in them; the queue.
 */
#include <errno.h>
#include <fcntl.h>
#include <string.h>
#include <unistd.h>

#include "drm-uapi/psp2sgx_drm.h"
#include "util/blob.h"
#include "util/u_inlines.h"
#include "util/u_math.h"
#include "util/format/u_format.h"
#include "vk_common_entrypoints.h"
#include "vk_format.h"
#include "vk_pipeline_cache.h"
#include "util/detect_os.h"
#include "vk_util.h"
#if DETECT_OS_ANDROID
#include <vulkan/vk_android_native_buffer.h>
#include "vk_android.h"
#endif

#include "psp2sgx_bo.h"
#include "psp2sgx_context.h"
#include "psp2sgx_screen.h"
#include "sgxv_private.h"

struct sgxv_cached_variant {
   struct vk_pipeline_cache_object base;
   uint8_t key[20];
   uint32_t size;
   uint8_t data[];
};

static bool
sgxv_cached_variant_serialize(struct vk_pipeline_cache_object *object, struct blob *blob)
{
   struct sgxv_cached_variant *v = container_of(object, struct sgxv_cached_variant, base);

   blob_write_uint32(blob, v->size);
   blob_write_bytes(blob, v->data, v->size);
   return !blob->out_of_memory;
}

static void
sgxv_cached_variant_destroy(struct vk_device *device, struct vk_pipeline_cache_object *object)
{
   struct sgxv_cached_variant *v = container_of(object, struct sgxv_cached_variant, base);

   vk_pipeline_cache_object_finish(&v->base);
   vk_free(&device->alloc, v);
}

static struct vk_pipeline_cache_object *
sgxv_cached_variant_deserialize(struct vk_pipeline_cache *cache, const void *key_data,
                                size_t key_size, struct blob_reader *blob);

static const struct vk_pipeline_cache_object_ops sgxv_cached_variant_ops = {
   .serialize = sgxv_cached_variant_serialize,
   .deserialize = sgxv_cached_variant_deserialize,
   .destroy = sgxv_cached_variant_destroy,
};

static struct vk_pipeline_cache_object *
sgxv_cached_variant_deserialize(struct vk_pipeline_cache *cache, const void *key_data,
                                size_t key_size, struct blob_reader *blob)
{
   if (key_size != 20)
      return NULL;
   uint32_t size = blob_read_uint32(blob);
   if (blob->overrun)
      return NULL;
   const void *bytes = blob_read_bytes(blob, size);
   if (!bytes || blob->overrun)
      return NULL;

   struct sgxv_cached_variant *v =
      vk_alloc(&cache->base.device->alloc, sizeof(*v) + size, 8,
               VK_SYSTEM_ALLOCATION_SCOPE_CACHE);
   if (!v)
      return NULL;
   memcpy(v->key, key_data, 20);
   vk_pipeline_cache_object_init(cache->base.device, &v->base, &sgxv_cached_variant_ops,
                                 v->key, sizeof(v->key));
   v->size = size;
   memcpy(v->data, bytes, size);
   v->base.data_size = sizeof(size) + size;
   return &v->base;
}

static const void *
sgxv_variant_cache_get(void *cookie, const uint8_t key[20],
                       size_t *out_size, void **release_handle)
{
   struct vk_pipeline_cache *cache = cookie;
   bool cache_hit = false;
   struct vk_pipeline_cache_object *obj =
      vk_pipeline_cache_lookup_object(cache, key, 20, &sgxv_cached_variant_ops, &cache_hit);
   if (!obj)
      return NULL;
   struct sgxv_cached_variant *v = container_of(obj, struct sgxv_cached_variant, base);
   *out_size = v->size;
   *release_handle = obj;
   return v->data;
}

static void
sgxv_variant_cache_release(void *cookie, void *release_handle)
{
   struct vk_pipeline_cache *cache = cookie;
   struct vk_pipeline_cache_object *obj = release_handle;

   if (obj)
      vk_pipeline_cache_object_unref(cache->base.device, obj);
}

static void
sgxv_variant_cache_put(void *cookie, const uint8_t key[20], const void *data, size_t size)
{
   struct vk_pipeline_cache *cache = cookie;
   struct sgxv_cached_variant *v =
      vk_alloc(&cache->base.device->alloc, sizeof(*v) + size, 8,
               VK_SYSTEM_ALLOCATION_SCOPE_CACHE);
   if (!v)
      return;
   memcpy(v->key, key, 20);
   vk_pipeline_cache_object_init(cache->base.device, &v->base, &sgxv_cached_variant_ops,
                                 v->key, sizeof(v->key));
   v->size = (uint32_t)size;
   memcpy(v->data, data, size);
   v->base.data_size = sizeof(v->size) + v->size;
   struct vk_pipeline_cache_object *added = vk_pipeline_cache_add_object(cache, &v->base);
   vk_pipeline_cache_object_unref(cache->base.device, added);
}

VKAPI_ATTR void VKAPI_CALL
sgxv_DestroyPipelineCache(VkDevice _device, VkPipelineCache _cache,
                          const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(sgxv_device, dev, _device);
   VK_FROM_HANDLE(vk_pipeline_cache, cache, _cache);

   if (!cache)
      return;
   simple_mtx_lock(&dev->lock);
   list_for_each_entry(struct sgxv_pipeline, p, &dev->pipelines, dev_link) {
      if (p->cache == cache)
         p->cache = NULL;
   }
   struct psp2sgx_context *pctx = psp2sgx_context(dev->pctx);
   if (pctx->variant_cache_cookie == cache)
      pctx->variant_cache_cookie = NULL;
   simple_mtx_unlock(&dev->lock);
   vk_pipeline_cache_destroy(cache, pAllocator);
}

VKAPI_ATTR VkResult VKAPI_CALL
sgxv_CreateDevice(VkPhysicalDevice physicalDevice, const VkDeviceCreateInfo *pCreateInfo,
                  const VkAllocationCallbacks *pAllocator, VkDevice *pDevice)
{
   VK_FROM_HANDLE(sgxv_physical_device, pdev, physicalDevice);
   struct vk_device_dispatch_table dispatch;
   struct sgxv_device *dev;
   VkResult result;
   int fd;

   dev = vk_zalloc2(&pdev->vk.instance->alloc, pAllocator, sizeof(*dev), 8,
                    VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!dev)
      return vk_error(pdev, VK_ERROR_OUT_OF_HOST_MEMORY);

   vk_device_dispatch_table_from_entrypoints(&dispatch, &sgxv_device_entrypoints, true);
   sgxv_add_enqueue_entrypoints(&dispatch);
   vk_device_dispatch_table_from_entrypoints(&dispatch, &vk_common_device_entrypoints, false);
   result = vk_device_init(&dev->vk, &pdev->vk, &dispatch, pCreateInfo, pAllocator);
   if (result != VK_SUCCESS) {
      vk_free(&dev->vk.alloc, dev);
      return result;
   }
   dev->vk.command_buffer_ops = &sgxv_cmd_buffer_ops;
   vk_device_enable_threaded_submit(&dev->vk);
   simple_mtx_init(&dev->lock, mtx_plain);
   mtx_init(&dev->event_lock, mtx_plain);
   cnd_init(&dev->event_cnd);
   list_inithead(&dev->pipelines);

   fd = open(pdev->path, O_RDWR | O_CLOEXEC);
   if (fd < 0) {
      result = vk_errorf(dev, VK_ERROR_INITIALIZATION_FAILED, "%s: %s", pdev->path,
                         strerror(errno));
      goto fail_init;
   }
   /* the screen owns the file */
   dev->pscreen = psp2sgx_screen_create(fd);
   if (!dev->pscreen) {
      result = vk_errorf(dev, VK_ERROR_INITIALIZATION_FAILED, "psp2sgx screen");
      goto fail_init;
   }
   vk_device_set_drm_fd(&dev->vk, psp2sgx_screen(dev->pscreen)->fd);
   dev->pctx = dev->pscreen->context_create(dev->pscreen, NULL, 0);
   if (!dev->pctx) {
      result = vk_errorf(dev, VK_ERROR_INITIALIZATION_FAILED, "psp2sgx context");
      goto fail_screen;
   }
   {
      struct psp2sgx_context *pctx = psp2sgx_context(dev->pctx);
      pctx->variant_cache_get = sgxv_variant_cache_get;
      pctx->variant_cache_release = sgxv_variant_cache_release;
      pctx->variant_cache_put = sgxv_variant_cache_put;
      pctx->is_vulkan = true;
   }

   /* one queue family */
   assert(pCreateInfo->queueCreateInfoCount == 1 &&
          pCreateInfo->pQueueCreateInfos[0].queueCount <= SGXV_QUEUES);
   for (uint32_t i = 0; i < pCreateInfo->pQueueCreateInfos[0].queueCount; i++) {
      result = sgxv_queue_init(dev, &dev->queues[i], &pCreateInfo->pQueueCreateInfos[0], i);
      if (result != VK_SUCCESS)
         goto fail_queues;
      dev->num_queues++;
   }

   *pDevice = sgxv_device_to_handle(dev);
   return VK_SUCCESS;

fail_queues:
   for (uint32_t i = 0; i < dev->num_queues; i++)
      sgxv_queue_finish(&dev->queues[i]);
   dev->pctx->destroy(dev->pctx);
fail_screen:
   dev->pscreen->destroy(dev->pscreen);
fail_init:
   cnd_destroy(&dev->event_cnd);
   mtx_destroy(&dev->event_lock);
   simple_mtx_destroy(&dev->lock);
   vk_device_finish(&dev->vk);
   vk_free(&dev->vk.alloc, dev);
   return result;
}

VKAPI_ATTR void VKAPI_CALL
sgxv_DestroyDevice(VkDevice _device, const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(sgxv_device, dev, _device);

   if (!dev)
      return;
   for (uint32_t i = 0; i < dev->num_queues; i++)
      sgxv_queue_finish(&dev->queues[i]);
   if (dev->fetch_sampler)
      dev->pctx->delete_sampler_state(dev->pctx, dev->fetch_sampler);
   for (unsigned i = 0; i < 2; i++)
      for (unsigned k = 0; k < 4; k++)
         if (dev->copy16[i][k])
            dev->pctx->delete_compute_state(dev->pctx, dev->copy16[i][k]);
   for (unsigned i = 0; i < 3; i++)
      for (unsigned k = 0; k < 2; k++)
         if (dev->zs_copy[i][k])
            dev->pctx->delete_compute_state(dev->pctx, dev->zs_copy[i][k]);
   for (unsigned i = 0; i < SGXV_CSO_CACHE_SIZE; i++) {
      if (dev->rast_cache[i].cso)
         dev->pctx->delete_rasterizer_state(dev->pctx, dev->rast_cache[i].cso);
      if (dev->dsa_cache[i].cso)
         dev->pctx->delete_depth_stencil_alpha_state(dev->pctx, dev->dsa_cache[i].cso);
   }
   for (unsigned i = 0; i < SGXV_STAGING_RING; i++) {
      if (dev->staging_ring[i].res)
         pipe_resource_reference(&dev->staging_ring[i].res, NULL);
      if (dev->staging_ring[i].bo)
         psp2sgx_bo_unreference(&dev->staging_ring[i].bo);
   }
   dev->pctx->destroy(dev->pctx);
   dev->pscreen->destroy(dev->pscreen);
   cnd_destroy(&dev->event_cnd);
   mtx_destroy(&dev->event_lock);
   simple_mtx_destroy(&dev->lock);
   vk_device_finish(&dev->vk);
   vk_free(&dev->vk.alloc, dev);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
sgxv_GetDeviceProcAddr(VkDevice _device, const char *pName)
{
   VK_FROM_HANDLE(sgxv_device, dev, _device);

   return vk_device_get_proc_addr(&dev->vk, pName);
}

/* Memory */

VKAPI_ATTR VkResult VKAPI_CALL
sgxv_AllocateMemory(VkDevice _device, const VkMemoryAllocateInfo *pAllocateInfo,
                    const VkAllocationCallbacks *pAllocator, VkDeviceMemory *pMem)
{
   VK_FROM_HANDLE(sgxv_device, dev, _device);
   const VkDeviceSize size = pAllocateInfo->allocationSize;
   struct sgxv_device_memory *mem;
   struct pipe_resource templ = {
      .target = PIPE_BUFFER,
      .format = PIPE_FORMAT_R8_UNORM,
      .width0 = (uint32_t)size,
      .height0 = 1,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_VERTEX_BUFFER | PIPE_BIND_INDEX_BUFFER | PIPE_BIND_CONSTANT_BUFFER |
              PIPE_BIND_SHADER_BUFFER | PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_SHADER_IMAGE,
   };

   const VkImportMemoryFdInfoKHR *import =
      vk_find_struct_const(pAllocateInfo->pNext, IMPORT_MEMORY_FD_INFO_KHR);

   assert(pAllocateInfo->memoryTypeIndex < SGXV_MEMORY_TYPES);
   if (size > UINT32_MAX - PSP2SGX_INDEX_FETCH_SLACK)
      return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   mem = vk_device_memory_create(&dev->vk, pAllocateInfo, pAllocator, sizeof(*mem));
   if (!mem)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   /* a dma-buf (an opaque fd is one too: another device's or process's memory of this
    * driver, or a swapchain's gralloc buffer); buffers bind to it where the read slack
    * below fits in it, as in the memory this driver exports */
   if (import && import->handleType) {
      assert(import->handleType == VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT ||
             import->handleType == VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT);
      mem->bo = psp2sgx_bo_import_dmabuf(psp2sgx_screen(dev->pscreen), import->fd);
      if (!mem->bo || mem->bo->size < size) {
         psp2sgx_bo_unreference(&mem->bo);
         vk_device_memory_destroy(&dev->vk, pAllocator, &mem->vk);
         return vk_error(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE);
      }
      /* the memory owns the fd now: the BO holds the buffer */
      close(import->fd);
      if (mem->bo->size >= size + PSP2SGX_INDEX_FETCH_SLACK)
         mem->buffer = psp2sgx_resource_place(dev->pscreen, &templ, mem->bo, 0);
      *pMem = sgxv_device_memory_to_handle(mem);
      return VK_SUCCESS;
   }
   /* a buffer's reads go up to 64 bytes past its end (the VDM's index fetch; a uniform
    * block's load, 16): the slack the GL driver's buffers have, past the memory's end */
   mem->bo = psp2sgx_bo_create(psp2sgx_screen(dev->pscreen),
                               (uint32_t)size + PSP2SGX_INDEX_FETCH_SLACK,
                               pAllocateInfo->memoryTypeIndex == SGXV_MEMORY_SCENE ?
                               PSP2SGX_BO_HEAP_SCENE : PSP2SGX_BO_HEAP_GENERAL,
                               "vulkan");
   if (!mem->bo) {
      vk_device_memory_destroy(&dev->vk, pAllocator, &mem->vk);
      return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   }
   mem->buffer = psp2sgx_resource_place(dev->pscreen, &templ, mem->bo, 0);
   if (!mem->buffer) {
      psp2sgx_bo_unreference(&mem->bo);
      vk_device_memory_destroy(&dev->vk, pAllocator, &mem->vk);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
   *pMem = sgxv_device_memory_to_handle(mem);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
sgxv_FreeMemory(VkDevice _device, VkDeviceMemory _mem, const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(sgxv_device, dev, _device);
   VK_FROM_HANDLE(sgxv_device_memory, mem, _mem);

   if (!mem)
      return;
   /* the BO lives on while a job not yet ended holds it */
   if (mem->buffer)
      pipe_resource_reference(&mem->buffer, NULL);
   psp2sgx_bo_unreference(&mem->bo);
   vk_device_memory_destroy(&dev->vk, pAllocator, &mem->vk);
}

/* Memory as a dma-buf, for either handle type */
VKAPI_ATTR VkResult VKAPI_CALL
sgxv_GetMemoryFdKHR(VkDevice _device, const VkMemoryGetFdInfoKHR *pGetFdInfo, int *pFd)
{
   VK_FROM_HANDLE(sgxv_device, dev, _device);
   VK_FROM_HANDLE(sgxv_device_memory, mem, pGetFdInfo->memory);

   assert(pGetFdInfo->handleType == VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT ||
          pGetFdInfo->handleType == VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT);
   *pFd = psp2sgx_bo_export_dmabuf(mem->bo);
   return *pFd < 0 ? vk_error(dev, VK_ERROR_TOO_MANY_OBJECTS) : VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
sgxv_GetMemoryFdPropertiesKHR(VkDevice _device, VkExternalMemoryHandleTypeFlagBits handleType,
                              int fd, VkMemoryFdPropertiesKHR *pMemoryFdProperties)
{
   VK_FROM_HANDLE(sgxv_device, dev, _device);

   if (handleType != VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT)
      return vk_error(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE);
   pMemoryFdProperties->memoryTypeBits = BITFIELD_BIT(SGXV_MEMORY_GENERAL);
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
sgxv_MapMemory2KHR(VkDevice _device, const VkMemoryMapInfoKHR *pMemoryMapInfo, void **ppData)
{
   VK_FROM_HANDLE(sgxv_device, dev, _device);
   VK_FROM_HANDLE(sgxv_device_memory, mem, pMemoryMapInfo->memory);

   if (!mem->map)
      mem->map = psp2sgx_bo_map(mem->bo);
   if (!mem->map)
      return vk_error(dev, VK_ERROR_MEMORY_MAP_FAILED);
   *ppData = (uint8_t *)mem->map + pMemoryMapInfo->offset;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
sgxv_UnmapMemory2KHR(VkDevice _device, const VkMemoryUnmapInfoKHR *pMemoryUnmapInfo)
{
   /* the BO's mapping stays until it is freed */
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
sgxv_FlushMappedMemoryRanges(VkDevice _device, uint32_t memoryRangeCount,
                             const VkMappedMemoryRange *pMemoryRanges)
{
   return VK_SUCCESS;           /* coherent: write-combined */
}

VKAPI_ATTR VkResult VKAPI_CALL
sgxv_InvalidateMappedMemoryRanges(VkDevice _device, uint32_t memoryRangeCount,
                                  const VkMappedMemoryRange *pMemoryRanges)
{
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
sgxv_GetDeviceMemoryCommitment(VkDevice device, VkDeviceMemory memory,
                               VkDeviceSize *pCommittedMemoryInBytes)
{
   VK_FROM_HANDLE(sgxv_device_memory, mem, memory);

   *pCommittedMemoryInBytes = mem->vk.size;
}

/* Buffers */

VKAPI_ATTR VkResult VKAPI_CALL
sgxv_CreateBuffer(VkDevice _device, const VkBufferCreateInfo *pCreateInfo,
                  const VkAllocationCallbacks *pAllocator, VkBuffer *pBuffer)
{
   VK_FROM_HANDLE(sgxv_device, dev, _device);
   struct sgxv_buffer *buffer;

   buffer = vk_buffer_create(&dev->vk, pCreateInfo, pAllocator, sizeof(*buffer));
   if (!buffer)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   *pBuffer = sgxv_buffer_to_handle(buffer);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
sgxv_DestroyBuffer(VkDevice _device, VkBuffer _buffer, const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(sgxv_device, dev, _device);
   VK_FROM_HANDLE(sgxv_buffer, buffer, _buffer);

   if (buffer)
      vk_buffer_destroy(&dev->vk, pAllocator, &buffer->vk);
}

/* Memory of its own gives a buffer or an image nothing (VK_KHR_dedicated_allocation) */
static void
no_dedicated(VkMemoryRequirements2 *req)
{
   VkMemoryDedicatedRequirements *d = vk_find_struct(req->pNext, MEMORY_DEDICATED_REQUIREMENTS);

   if (d)
      d->prefersDedicatedAllocation = d->requiresDedicatedAllocation = false;
}

VKAPI_ATTR void VKAPI_CALL
sgxv_GetDeviceBufferMemoryRequirements(VkDevice _device,
                                       const VkDeviceBufferMemoryRequirements *pInfo,
                                       VkMemoryRequirements2 *pMemoryRequirements)
{
   /* 64: a uniform or storage buffer's binding and a vertex stream may start at its start */
   pMemoryRequirements->memoryRequirements = (VkMemoryRequirements) {
      .size = align64(pInfo->pCreateInfo->size, 64),
      .alignment = 64,
      .memoryTypeBits = BITFIELD_BIT(SGXV_MEMORY_GENERAL),
   };
   no_dedicated(pMemoryRequirements);
}

VKAPI_ATTR VkResult VKAPI_CALL
sgxv_BindBufferMemory2(VkDevice _device, uint32_t bindInfoCount,
                       const VkBindBufferMemoryInfo *pBindInfos)
{
   for (uint32_t i = 0; i < bindInfoCount; i++) {
      VK_FROM_HANDLE(sgxv_buffer, buffer, pBindInfos[i].buffer);
      VK_FROM_HANDLE(sgxv_device_memory, mem, pBindInfos[i].memory);

      /* an import too small for the reads past a buffer's end takes images alone */
      assert(mem->buffer);
      buffer->mem = mem;
      buffer->offset = pBindInfos[i].memoryOffset;
   }
   return VK_SUCCESS;
}

/* Images: the GL driver's resources, laid out as it lays out its own (linear rows, cubes
 * twiddled) whatever the tiling, so a linear image maps as the GPU reads it */

/* 1D images are 2D ones of a row (their sampling lowered to 2D, sgxv_shader.c) */
static enum pipe_texture_target
image_target(const struct vk_image *image)
{
   if (image->image_type == VK_IMAGE_TYPE_3D)
      return PIPE_TEXTURE_3D;
   if ((image->create_flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) && image->array_layers == 6)
      return PIPE_TEXTURE_CUBE;
   return image->array_layers > 1 ? PIPE_TEXTURE_2D_ARRAY : PIPE_TEXTURE_2D;
}

VKAPI_ATTR VkResult VKAPI_CALL
sgxv_CreateImage(VkDevice _device, const VkImageCreateInfo *pCreateInfo,
                 const VkAllocationCallbacks *pAllocator, VkImage *pImage)
{
   VK_FROM_HANDLE(sgxv_device, dev, _device);
   const VkImageUsageFlags usage = pCreateInfo->usage;
   const struct vk_format_ycbcr_info *ycbcr = vk_format_get_ycbcr_info(pCreateInfo->format);
   struct sgxv_image *image;
   enum pipe_texture_target target;
   uint32_t offset = 0;

   image = vk_image_create(&dev->vk, pCreateInfo, pAllocator, sizeof(*image));
   if (!image)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   target = image_target(&image->vk);
   if (ycbcr && ycbcr->n_planes == 1)
      ycbcr = NULL;
   image->plane_count = ycbcr ? ycbcr->n_planes : 1;
   for (unsigned p = 0; p < image->plane_count; p++) {
      struct sgxv_image_plane *plane = &image->planes[p];
      const unsigned dw = ycbcr ? ycbcr->planes[p].denominator_scales[0] : 1;
      const unsigned dh = ycbcr ? ycbcr->planes[p].denominator_scales[1] : 1;

      plane->templ = (struct pipe_resource) {
         .target = target,
         .format = vk_format_to_pipe_format(ycbcr ? ycbcr->planes[p].format :
                                                    image->vk.format),
         .width0 = image->vk.extent.width / dw,
         .height0 = (uint16_t)(image->vk.extent.height / dh),
         .depth0 = (uint16_t)image->vk.extent.depth,
         .array_size = (uint16_t)(target == PIPE_TEXTURE_CUBE ? 1 : image->vk.array_layers),
         .last_level = (uint8_t)(image->vk.mip_levels - 1),
         .nr_samples = (uint8_t)image->vk.samples,
         .nr_storage_samples = (uint8_t)image->vk.samples,
         .bind = ((usage & (VK_IMAGE_USAGE_SAMPLED_BIT |
                            VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT)) ? PIPE_BIND_SAMPLER_VIEW : 0) |
                 ((usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ? PIPE_BIND_RENDER_TARGET : 0) |
                 ((usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) ?
                  PIPE_BIND_DEPTH_STENCIL : 0) |
                 ((usage & VK_IMAGE_USAGE_STORAGE_BIT) ? PIPE_BIND_SHADER_IMAGE : 0),
      };
      if (!psp2sgx_resource_layout(dev->pscreen, &plane->templ, &plane->layout)) {
         vk_image_destroy(&dev->vk, pAllocator, &image->vk);
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
      plane->offset = offset;
      offset += align(plane->layout.size, 4096);
   }
#if DETECT_OS_ANDROID
   /* a swapchain's: gralloc.vita's buffer, laid out as the GL driver lays out its own (rows
    * of whole 8 texels), its memory the buffer's dma-buf */
   if (image->vk.android_buffer_type == ANDROID_BUFFER_NATIVE) {
      const VkNativeBufferANDROID *anb =
         vk_find_struct_const(pCreateInfo->pNext, NATIVE_BUFFER_ANDROID);
      struct sgxv_image_plane *plane = &image->planes[0];
      VkResult result;

      assert(image->plane_count == 1);
      assert(plane->templ.last_level == 0 && plane->templ.array_size == 1);
      plane->layout.stride[0] =
         (uint32_t)anb->stride * util_format_get_blocksize(plane->templ.format);
      plane->layout.size = plane->layout.stride[0] * plane->templ.height0;
      result = vk_android_import_anb(&dev->vk, pCreateInfo, pAllocator, &image->vk);
      if (result != VK_SUCCESS) {
         vk_image_destroy(&dev->vk, pAllocator, &image->vk);
         return result;
      }
   }
#endif
   *pImage = sgxv_image_to_handle(image);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
sgxv_DestroyImage(VkDevice _device, VkImage _image, const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(sgxv_device, dev, _device);
   VK_FROM_HANDLE(sgxv_image, image, _image);

   if (!image)
      return;
   for (unsigned p = 0; p < image->plane_count; p++)
      pipe_resource_reference(&image->planes[p].res, NULL);
   /* a swapchain image's memory goes with it (vk_image_finish) */
   vk_image_destroy(&dev->vk, pAllocator, &image->vk);
}

VKAPI_ATTR void VKAPI_CALL
sgxv_GetImageMemoryRequirements2(VkDevice _device, const VkImageMemoryRequirementsInfo2 *pInfo,
                                 VkMemoryRequirements2 *pMemoryRequirements)
{
   VK_FROM_HANDLE(sgxv_image, image, pInfo->image);
   const struct sgxv_image_plane *last = &image->planes[image->plane_count - 1];

   /* pages: an array's layers, a cube's faces and the planes are whole pages apart */
   pMemoryRequirements->memoryRequirements = (VkMemoryRequirements) {
      .size = last->offset + align64(last->layout.size, 4096),
      .alignment = 4096,
      .memoryTypeBits = BITFIELD_BIT(image->planes[0].templ.bind & PIPE_BIND_DEPTH_STENCIL ?
                                     SGXV_MEMORY_SCENE : SGXV_MEMORY_GENERAL),
   };
   no_dedicated(pMemoryRequirements);
}

VKAPI_ATTR void VKAPI_CALL
sgxv_GetImageSparseMemoryRequirements2(VkDevice device,
                                       const VkImageSparseMemoryRequirementsInfo2 *pInfo,
                                       uint32_t *pSparseMemoryRequirementCount,
                                       VkSparseImageMemoryRequirements2 *pSparseMemoryRequirements)
{
   *pSparseMemoryRequirementCount = 0;
}

VKAPI_ATTR VkResult VKAPI_CALL
sgxv_BindImageMemory2(VkDevice _device, uint32_t bindInfoCount,
                      const VkBindImageMemoryInfo *pBindInfos)
{
   VK_FROM_HANDLE(sgxv_device, dev, _device);

   for (uint32_t i = 0; i < bindInfoCount; i++) {
      VK_FROM_HANDLE(sgxv_image, image, pBindInfos[i].image);
      VK_FROM_HANDLE(sgxv_device_memory, mem, pBindInfos[i].memory);

      for (unsigned p = 0; p < image->plane_count; p++) {
         struct sgxv_image_plane *plane = &image->planes[p];

         assert(!plane->res);
         plane->res = psp2sgx_resource_place(dev->pscreen, &plane->templ, mem->bo,
                                             (uint32_t)pBindInfos[i].memoryOffset +
                                             plane->offset);
         if (!plane->res)
            return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
   }
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
sgxv_GetImageSubresourceLayout2KHR(VkDevice _device, VkImage _image,
                                   const VkImageSubresource2KHR *pSubresource,
                                   VkSubresourceLayout2KHR *pLayout)
{
   VK_FROM_HANDLE(sgxv_image, image, _image);
   const VkImageSubresource *sub = &pSubresource->imageSubresource;
   const struct sgxv_image_plane *plane = sgxv_image_plane(image, sub->aspectMask);
   const struct psp2sgx_layout *l = &plane->layout;
   const unsigned level = sub->mipLevel;

   pLayout->subresourceLayout = (VkSubresourceLayout) {
      .offset = plane->offset + l->offset[level] +
                (uint64_t)l->slice_size[level] * sub->arrayLayer,
      .size = (uint64_t)l->stride[level] * u_minify(plane->templ.height0, level),
      .rowPitch = l->stride[level],
      .arrayPitch = l->slice_size[level],
      .depthPitch = l->slice_size[level],
   };
}

/* The queues: a submit's waits, its command buffers replayed on the context (each queue's
 * submits in turn, under the device lock), the context's flush, whose fence (a sync_file) its
 * signals take */

static VkResult
sgxv_queue_submit(struct vk_queue *vk_queue, struct vk_queue_submit *submit)
{
   struct sgxv_device *dev = container_of(vk_queue->base.device, struct sgxv_device, vk);
   struct pipe_fence_handle *fence = NULL;
   VkResult result;
   int fd;

   result = VK_SUCCESS;
   simple_mtx_lock(&dev->lock);
   for (uint32_t i = 0; i < submit->wait_count && result == VK_SUCCESS; i++) {
      int wait_fd = -1;
      VkResult wres = vk_sync_export_sync_file(&dev->vk, submit->waits[i].sync, &wait_fd);

      if (wres == VK_SUCCESS) {
         if (wait_fd >= 0) {
            struct pipe_fence_handle *wait_fence = NULL;

            dev->pctx->create_fence_fd(dev->pctx, &wait_fence, wait_fd, PIPE_FD_TYPE_NATIVE_SYNC);
            close(wait_fd);
            if (wait_fence) {
               dev->pctx->fence_server_sync(dev->pctx, wait_fence, 0);
               dev->pscreen->fence_reference(dev->pscreen, &wait_fence, NULL);
            } else {
               result = vk_errorf(dev, VK_ERROR_OUT_OF_HOST_MEMORY,
                                  "failed to import wait sync_file");
            }
         }
      } else {
         simple_mtx_unlock(&dev->lock);
         result = vk_sync_wait(&dev->vk, submit->waits[i].sync,
                               submit->waits[i].wait_value,
                               VK_SYNC_WAIT_COMPLETE, UINT64_MAX);
         simple_mtx_lock(&dev->lock);
      }
   }
   for (uint32_t i = 0; i < submit->command_buffer_count && result == VK_SUCCESS; i++) {
      struct sgxv_cmd_buffer *cmd =
         container_of(submit->command_buffers[i], struct sgxv_cmd_buffer, vk);

      result = sgxv_execute(dev, cmd);
   }
   dev->pctx->flush(dev->pctx, &fence, 0);
   simple_mtx_unlock(&dev->lock);
   if (result != VK_SUCCESS) {
      dev->pscreen->fence_reference(dev->pscreen, &fence, NULL);
      return vk_device_set_lost(&dev->vk, "a command buffer failed to replay");
   }

   /* -1: every job submitted has ended */
   fd = dev->pscreen->fence_get_fd(dev->pscreen, fence);
   dev->pscreen->fence_reference(dev->pscreen, &fence, NULL);
   for (uint32_t i = 0; i < submit->signal_count && result == VK_SUCCESS; i++) {
      struct vk_sync *sync = submit->signals[i].sync;

      if (fd >= 0)
         result = vk_sync_import_sync_file(&dev->vk, sync, fd);
      else
         result = vk_sync_signal(&dev->vk, sync, submit->signals[i].signal_value);
   }
   if (fd >= 0)
      close(fd);
   return result;
}

VkResult
sgxv_queue_init(struct sgxv_device *dev, struct sgxv_queue *queue,
                const VkDeviceQueueCreateInfo *info, uint32_t index)
{
   VkResult result = vk_queue_init(&queue->vk, &dev->vk, info, index);

   if (result != VK_SUCCESS)
      return result;
   queue->vk.driver_submit = sgxv_queue_submit;
   result = vk_queue_enable_submit_thread(&queue->vk);
   if (result != VK_SUCCESS) {
      vk_queue_finish(&queue->vk);
      return result;
   }
   return VK_SUCCESS;
}

void
sgxv_queue_finish(struct sgxv_queue *queue)
{
   vk_queue_finish(&queue->vk);
}
