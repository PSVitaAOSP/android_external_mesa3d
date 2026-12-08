/*
 * Copyright © 2026 Willi Ye
 * SPDX-License-Identifier: MIT
 *
 * Command buffers: the runtime's command queue records the commands the replay takes
 * (sgxv_execute.c); the runtime's wrappers turn the others into them (render passes into
 * vkCmdBeginRendering, the 1.0 binds and copies into their 2 forms).
 */
#include "vk_cmd_enqueue_entrypoints.h"

#include "sgxv_private.h"

static VkResult
sgxv_cmd_buffer_create(struct vk_command_pool *pool, VkCommandBufferLevel level,
                       struct vk_command_buffer **out)
{
   struct sgxv_cmd_buffer *cmd;
   VkResult result;

   cmd = vk_zalloc(&pool->alloc, sizeof(*cmd), 8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!cmd)
      return vk_error(pool->base.device, VK_ERROR_OUT_OF_HOST_MEMORY);
   result = vk_command_buffer_init_with_params(
      &cmd->vk, &(struct vk_command_buffer_init_params) {
         .pool = pool,
         .ops = &sgxv_cmd_buffer_ops,
         .level = level,
         .needs_cmd_queue = true,
      });
   if (result != VK_SUCCESS) {
      vk_free(&pool->alloc, cmd);
      return result;
   }
   *out = &cmd->vk;
   return VK_SUCCESS;
}

static void
sgxv_cmd_buffer_reset(struct vk_command_buffer *vk_cmd, VkCommandBufferResetFlags flags)
{
   vk_command_buffer_reset(vk_cmd);
}

static void
sgxv_cmd_buffer_destroy(struct vk_command_buffer *vk_cmd)
{
   struct sgxv_cmd_buffer *cmd = container_of(vk_cmd, struct sgxv_cmd_buffer, vk);

   vk_command_buffer_finish(&cmd->vk);
   vk_free(&cmd->vk.pool->alloc, cmd);
}

const struct vk_command_buffer_ops sgxv_cmd_buffer_ops = {
   .create = sgxv_cmd_buffer_create,
   .reset = sgxv_cmd_buffer_reset,
   .destroy = sgxv_cmd_buffer_destroy,
};

VKAPI_ATTR VkResult VKAPI_CALL
sgxv_BeginCommandBuffer(VkCommandBuffer commandBuffer, const VkCommandBufferBeginInfo *pBeginInfo)
{
   VK_FROM_HANDLE(sgxv_cmd_buffer, cmd, commandBuffer);

   vk_command_buffer_begin(&cmd->vk, pBeginInfo);
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
sgxv_EndCommandBuffer(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(sgxv_cmd_buffer, cmd, commandBuffer);

   return vk_command_buffer_end(&cmd->vk);
}

/* The commands recorded as they are: what sgxv_execute replays, and the rest of the 1.0
 * commands, which it reports when a submit meets one it has no path for yet */
void
sgxv_add_enqueue_entrypoints(struct vk_device_dispatch_table *disp)
{
   struct vk_device_dispatch_table q;

   vk_device_dispatch_table_from_entrypoints(&q, &vk_cmd_enqueue_device_entrypoints, true);
#define ENQUEUE(name)                                                                     \
   assert(q.name);                                                                        \
   disp->name = q.name;

   ENQUEUE(CmdExecuteCommands)
   ENQUEUE(CmdBindPipeline)
   ENQUEUE(CmdSetViewport)
   ENQUEUE(CmdSetScissor)
   ENQUEUE(CmdSetLineWidth)
   ENQUEUE(CmdSetDepthBias)
   ENQUEUE(CmdSetBlendConstants)
   ENQUEUE(CmdSetDepthBounds)
   ENQUEUE(CmdSetStencilCompareMask)
   ENQUEUE(CmdSetStencilWriteMask)
   ENQUEUE(CmdSetStencilReference)
   ENQUEUE(CmdBindDescriptorSets2)
   ENQUEUE(CmdBindIndexBuffer2)
   ENQUEUE(CmdBindVertexBuffers2)
   ENQUEUE(CmdPushConstants2)
   ENQUEUE(CmdPushDescriptorSet2)
   ENQUEUE(CmdPushDescriptorSetWithTemplate2)
   ENQUEUE(CmdDraw)
   ENQUEUE(CmdDrawIndexed)
   ENQUEUE(CmdDrawIndirect)
   ENQUEUE(CmdDrawIndexedIndirect)
   ENQUEUE(CmdDispatch)
   ENQUEUE(CmdDispatchIndirect)
   ENQUEUE(CmdCopyBuffer2)
   ENQUEUE(CmdCopyImage2)
   ENQUEUE(CmdBlitImage2)
   ENQUEUE(CmdCopyBufferToImage2)
   ENQUEUE(CmdCopyImageToBuffer2)
   ENQUEUE(CmdResolveImage2)
   ENQUEUE(CmdUpdateBuffer)
   ENQUEUE(CmdFillBuffer)
   ENQUEUE(CmdClearColorImage)
   ENQUEUE(CmdClearDepthStencilImage)
   ENQUEUE(CmdClearAttachments)
   ENQUEUE(CmdSetEvent2)
   ENQUEUE(CmdResetEvent2)
   ENQUEUE(CmdWaitEvents2)
   ENQUEUE(CmdPipelineBarrier2)
   ENQUEUE(CmdBeginQuery)
   ENQUEUE(CmdEndQuery)
   ENQUEUE(CmdResetQueryPool)
   ENQUEUE(CmdWriteTimestamp2)
   ENQUEUE(CmdCopyQueryPoolResults)
   ENQUEUE(CmdBeginRendering)
   ENQUEUE(CmdEndRendering)
#undef ENQUEUE
}
