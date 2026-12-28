/*
 * Copyright © 2026 Willi Ye
 * SPDX-License-Identifier: MIT
 *
 * Views, samplers, events and query pools.
 */
#include <string.h>

#include "drm-uapi/psp2sgx_drm.h"
#include "util/u_atomic.h"
#include "util/u_inlines.h"

#include "psp2sgx_bo.h"
#include "psp2sgx_screen.h"
#include "sgxv_private.h"

VKAPI_ATTR VkResult VKAPI_CALL
sgxv_CreateBufferView(VkDevice _device, const VkBufferViewCreateInfo *pCreateInfo,
                      const VkAllocationCallbacks *pAllocator, VkBufferView *pView)
{
   VK_FROM_HANDLE(sgxv_device, dev, _device);
   struct sgxv_buffer_view *view;

   view = vk_buffer_view_create(&dev->vk, pCreateInfo, pAllocator, sizeof(*view));
   if (!view)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   *pView = sgxv_buffer_view_to_handle(view);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
sgxv_DestroyBufferView(VkDevice _device, VkBufferView bufferView,
                       const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(sgxv_device, dev, _device);
   VK_FROM_HANDLE(sgxv_buffer_view, view, bufferView);

   if (!view)
      return;
   if (view->sampler_view) {
      simple_mtx_lock(&dev->lock);
      pipe_sampler_view_reference(&view->sampler_view, NULL);
      simple_mtx_unlock(&dev->lock);
   }
   vk_buffer_view_destroy(&dev->vk, pAllocator, &view->vk);
}

VKAPI_ATTR VkResult VKAPI_CALL
sgxv_CreateImageView(VkDevice _device, const VkImageViewCreateInfo *pCreateInfo,
                     const VkAllocationCallbacks *pAllocator, VkImageView *pView)
{
   VK_FROM_HANDLE(sgxv_device, dev, _device);
   struct sgxv_image_view *view;

   view = vk_image_view_create(&dev->vk, pCreateInfo, pAllocator, sizeof(*view));
   if (!view)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   *pView = sgxv_image_view_to_handle(view);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
sgxv_DestroyImageView(VkDevice _device, VkImageView imageView,
                      const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(sgxv_device, dev, _device);
   VK_FROM_HANDLE(sgxv_image_view, view, imageView);

   if (!view)
      return;
   simple_mtx_lock(&dev->lock);
   for (unsigned p = 0; p < ARRAY_SIZE(view->sampler_view); p++)
      pipe_sampler_view_reference(&view->sampler_view[p], NULL);
   simple_mtx_unlock(&dev->lock);
   vk_image_view_destroy(&dev->vk, pAllocator, &view->vk);
}

VKAPI_ATTR VkResult VKAPI_CALL
sgxv_CreateSampler(VkDevice _device, const VkSamplerCreateInfo *pCreateInfo,
                   const VkAllocationCallbacks *pAllocator, VkSampler *pSampler)
{
   VK_FROM_HANDLE(sgxv_device, dev, _device);
   struct sgxv_sampler *sampler;

   sampler = vk_sampler_create(&dev->vk, pCreateInfo, pAllocator, sizeof(*sampler));
   if (!sampler)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   sampler->info = *pCreateInfo;
   sampler->info.pNext = NULL;
   *pSampler = sgxv_sampler_to_handle(sampler);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
sgxv_DestroySampler(VkDevice _device, VkSampler _sampler, const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(sgxv_device, dev, _device);
   VK_FROM_HANDLE(sgxv_sampler, sampler, _sampler);

   if (!sampler)
      return;
   if (sampler->cso) {
      simple_mtx_lock(&dev->lock);
      dev->pctx->delete_sampler_state(dev->pctx, sampler->cso);
      simple_mtx_unlock(&dev->lock);
   }
   vk_sampler_destroy(&dev->vk, pAllocator, &sampler->vk);
}

/* Events: set and reset by the host here; vkCmdSetEvent and the waits are the command
 * buffer's (sgxv_cmd_buffer.c) */

VKAPI_ATTR VkResult VKAPI_CALL
sgxv_CreateEvent(VkDevice _device, const VkEventCreateInfo *pCreateInfo,
                 const VkAllocationCallbacks *pAllocator, VkEvent *pEvent)
{
   VK_FROM_HANDLE(sgxv_device, dev, _device);
   struct sgxv_event *event;

   event = vk_object_zalloc(&dev->vk, pAllocator, sizeof(*event), VK_OBJECT_TYPE_EVENT);
   if (!event)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   *pEvent = sgxv_event_to_handle(event);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
sgxv_DestroyEvent(VkDevice _device, VkEvent _event, const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(sgxv_device, dev, _device);
   VK_FROM_HANDLE(sgxv_event, event, _event);

   struct pipe_fence_handle *old;

   if (!event)
      return;
   mtx_lock(&dev->event_lock);
   old = event->fence;
   event->fence = NULL;
   mtx_unlock(&dev->event_lock);
   if (old)
      dev->pscreen->fence_reference(dev->pscreen, &old, NULL);
   vk_object_free(&dev->vk, pAllocator, event);
}

uint32_t
sgxv_event_value(struct sgxv_device *dev, struct sgxv_event *event)
{
   struct pipe_fence_handle *done = NULL;
   uint32_t set;

   mtx_lock(&dev->event_lock);
   if (event->fence && dev->pscreen->fence_finish(dev->pscreen, NULL, event->fence, 0)) {
      event->set = event->pending;
      done = event->fence;
      event->fence = NULL;
   }
   set = event->set;
   mtx_unlock(&dev->event_lock);
   if (done)
      dev->pscreen->fence_reference(dev->pscreen, &done, NULL);
   return set;
}

VKAPI_ATTR VkResult VKAPI_CALL
sgxv_GetEventStatus(VkDevice _device, VkEvent _event)
{
   VK_FROM_HANDLE(sgxv_device, dev, _device);
   VK_FROM_HANDLE(sgxv_event, event, _event);
   uint32_t set;

   simple_mtx_lock(&dev->lock);
   set = sgxv_event_value(dev, event);
   simple_mtx_unlock(&dev->lock);
   return set ? VK_EVENT_SET : VK_EVENT_RESET;
}

static void
host_set(struct sgxv_device *dev, struct sgxv_event *event, uint32_t value)
{
   struct pipe_fence_handle *old;

   /* event_lock alone protects event->fence/set so vkSetEvent() never blocks
    * behind a queue thread replaying a command buffer under dev->lock. */
   mtx_lock(&dev->event_lock);
   old = event->fence;
   event->fence = NULL;
   event->set = value;
   if (value)
      cnd_broadcast(&dev->event_cnd);
   mtx_unlock(&dev->event_lock);
   if (old)
      dev->pscreen->fence_reference(dev->pscreen, &old, NULL);
}

VKAPI_ATTR VkResult VKAPI_CALL
sgxv_SetEvent(VkDevice _device, VkEvent _event)
{
   host_set(sgxv_device_from_handle(_device), sgxv_event_from_handle(_event), 1);
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
sgxv_ResetEvent(VkDevice _device, VkEvent _event)
{
   host_set(sgxv_device_from_handle(_device), sgxv_event_from_handle(_event), 0);
   return VK_SUCCESS;
}

/* Query pools: the GL driver's occlusion queries (sgxv_private.h) */

VKAPI_ATTR VkResult VKAPI_CALL
sgxv_CreateQueryPool(VkDevice _device, const VkQueryPoolCreateInfo *pCreateInfo,
                     const VkAllocationCallbacks *pAllocator, VkQueryPool *pQueryPool)
{
   VK_FROM_HANDLE(sgxv_device, dev, _device);
   const uint32_t n = pCreateInfo->queryCount;
   struct sgxv_query_pool *pool;

   assert(pCreateInfo->queryType == VK_QUERY_TYPE_OCCLUSION);
   pool = vk_query_pool_create(&dev->vk, pCreateInfo, pAllocator, sizeof(*pool));
   if (!pool)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   pool->queries = vk_zalloc2(&dev->vk.alloc, pAllocator, n * sizeof(*pool->queries), 8,
                              VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   pool->results = vk_zalloc2(&dev->vk.alloc, pAllocator, n * sizeof(*pool->results), 8,
                              VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   pool->state = vk_zalloc2(&dev->vk.alloc, pAllocator, n, 8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!pool->queries || !pool->results || !pool->state) {
      vk_free2(&dev->vk.alloc, pAllocator, pool->queries);
      vk_free2(&dev->vk.alloc, pAllocator, pool->results);
      vk_free2(&dev->vk.alloc, pAllocator, pool->state);
      vk_query_pool_destroy(&dev->vk, pAllocator, &pool->vk);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
   *pQueryPool = sgxv_query_pool_to_handle(pool);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
sgxv_DestroyQueryPool(VkDevice _device, VkQueryPool queryPool,
                      const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(sgxv_device, dev, _device);
   VK_FROM_HANDLE(sgxv_query_pool, pool, queryPool);

   if (!pool)
      return;
   simple_mtx_lock(&dev->lock);
   for (uint32_t i = 0; i < pool->vk.query_count; i++)
      if (pool->queries[i])
         dev->pctx->destroy_query(dev->pctx, pool->queries[i]);
   simple_mtx_unlock(&dev->lock);
   vk_free2(&dev->vk.alloc, pAllocator, pool->queries);
   vk_free2(&dev->vk.alloc, pAllocator, pool->results);
   vk_free2(&dev->vk.alloc, pAllocator, pool->state);
   vk_query_pool_destroy(&dev->vk, pAllocator, &pool->vk);
}

bool
sgxv_query_result(struct sgxv_device *dev, struct sgxv_query_pool *pool, uint32_t query,
                  bool wait)
{
   union pipe_query_result r;

   if (pool->state[query] == SGXV_QUERY_ENDED &&
       dev->pctx->get_query_result(dev->pctx, pool->queries[query], wait, &r)) {
      pool->results[query] = r.u64;
      pool->state[query] = SGXV_QUERY_AVAILABLE;
   }
   return pool->state[query] == SGXV_QUERY_AVAILABLE;
}

VKAPI_ATTR VkResult VKAPI_CALL
sgxv_GetQueryPoolResults(VkDevice _device, VkQueryPool queryPool, uint32_t firstQuery,
                         uint32_t queryCount, size_t dataSize, void *pData, VkDeviceSize stride,
                         VkQueryResultFlags flags)
{
   VK_FROM_HANDLE(sgxv_device, dev, _device);
   VK_FROM_HANDLE(sgxv_query_pool, pool, queryPool);
   VkResult result = VK_SUCCESS;

   if (firstQuery > pool->vk.query_count ||
       queryCount > pool->vk.query_count - firstQuery)
      return vk_errorf(dev, VK_ERROR_UNKNOWN, "query range out of bounds");
   simple_mtx_lock(&dev->lock);
   for (uint32_t i = 0; i < queryCount; i++) {
      const uint32_t q = firstQuery + i;
      uint8_t *out = (uint8_t *)pData + stride * i;
      bool available;

      /* a query the application waits for ended in a submit before (vkGetQueryPoolResults) */
      assert(pool->state[q] != SGXV_QUERY_RESET || !(flags & VK_QUERY_RESULT_WAIT_BIT));
      available = sgxv_query_result(dev, pool, q, flags & VK_QUERY_RESULT_WAIT_BIT);
      if (!available)
         result = VK_NOT_READY;
      if (flags & VK_QUERY_RESULT_64_BIT) {
         if (available || (flags & VK_QUERY_RESULT_PARTIAL_BIT))
            ((uint64_t *)out)[0] = available ? pool->results[q] : 0;
         if (flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT)
            ((uint64_t *)out)[1] = available;
      } else {
         if (available || (flags & VK_QUERY_RESULT_PARTIAL_BIT))
            ((uint32_t *)out)[0] = available ? (uint32_t)pool->results[q] : 0;
         if (flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT)
            ((uint32_t *)out)[1] = available;
      }
   }
   simple_mtx_unlock(&dev->lock);
   return result;
}
