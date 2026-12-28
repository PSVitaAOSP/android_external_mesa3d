/*
 * Copyright © 2026 Willi Ye
 * SPDX-License-Identifier: MIT
 *
 * Descriptor set layouts, pools and sets. A set holds the objects its descriptors name, in
 * binding order; a draw takes what its programs read from them (sgxv_cmd_buffer.c).
 */
#include <string.h>

#include "util/log.h"
#include "util/mesa-blake3.h"

#include "vk_descriptor_update_template.h"

#include "sgxv_private.h"

static bool
dynamic_buffer(VkDescriptorType type)
{
   return type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
          type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
}

static bool
takes_sampler(VkDescriptorType type)
{
   return type == VK_DESCRIPTOR_TYPE_SAMPLER ||
          type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
}

VKAPI_ATTR VkResult VKAPI_CALL
sgxv_CreateDescriptorSetLayout(VkDevice _device, const VkDescriptorSetLayoutCreateInfo *pCreateInfo,
                               const VkAllocationCallbacks *pAllocator,
                               VkDescriptorSetLayout *pSetLayout)
{
   VK_FROM_HANDLE(sgxv_device, dev, _device);
   struct sgxv_descriptor_set_layout *layout;
   uint32_t binding_count = 0, immutable_count = 0;
   struct sgxv_sampler **immutable;
   struct mesa_blake3 hash;
   size_t size;

   for (uint32_t i = 0; i < pCreateInfo->bindingCount; i++) {
      const VkDescriptorSetLayoutBinding *b = &pCreateInfo->pBindings[i];

      binding_count = MAX2(binding_count, b->binding + 1);
      if (takes_sampler(b->descriptorType) && b->pImmutableSamplers)
         immutable_count += b->descriptorCount;
   }
   size = sizeof(*layout) + binding_count * sizeof(layout->bindings[0]) +
          immutable_count * sizeof(struct sgxv_sampler *);
   layout = vk_descriptor_set_layout_zalloc(&dev->vk, size, pCreateInfo);
   if (!layout)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   layout->binding_count = binding_count;
   immutable = (struct sgxv_sampler **)&layout->bindings[binding_count];

   for (uint32_t i = 0; i < pCreateInfo->bindingCount; i++) {
      const VkDescriptorSetLayoutBinding *b = &pCreateInfo->pBindings[i];
      struct sgxv_descriptor_set_binding_layout *bl = &layout->bindings[b->binding];

      bl->type = b->descriptorType;
      bl->count = b->descriptorCount;
      bl->stages = b->stageFlags;
      if (takes_sampler(b->descriptorType) && b->pImmutableSamplers) {
         bl->immutable_samplers = immutable;
         for (uint32_t j = 0; j < b->descriptorCount; j++)
            immutable[j] = sgxv_sampler_from_handle(b->pImmutableSamplers[j]);
         immutable += b->descriptorCount;
      }
   }

   /* descriptors and dynamic offsets in binding order */
   _mesa_blake3_init(&hash);
   for (uint32_t i = 0; i < binding_count; i++) {
      struct sgxv_descriptor_set_binding_layout *bl = &layout->bindings[i];
      const uint32_t words[] = { bl->type, bl->count, bl->stages, !!bl->immutable_samplers };

      bl->first = layout->descriptor_count;
      bl->slot_kind = (uint8_t)sgxv_slot_kind(bl->type);
      bl->is_dynamic = dynamic_buffer(bl->type);
      layout->descriptor_count += bl->count;
      if (bl->count) {
         const enum sgxv_slot_kind kind = (enum sgxv_slot_kind)bl->slot_kind;
         layout->slot_kind_mask |= (uint8_t)(1u << kind);
         layout->slot_counts[kind] += bl->count;
      }
      if (bl->is_dynamic) {
         bl->dynamic_first = layout->vk.dynamic_descriptor_count;
         layout->vk.dynamic_descriptor_count += bl->count;
      }
      _mesa_blake3_update(&hash, words, sizeof(words));
      for (uint32_t j = 0; bl->immutable_samplers && j < bl->count; j++) {
         const struct vk_ycbcr_conversion *c = bl->immutable_samplers[j]->vk.ycbcr_conversion;

         _mesa_blake3_update(&hash, &bl->immutable_samplers[j]->info,
                             sizeof(bl->immutable_samplers[j]->info));
         /* a conversion is the shader's (sgxv_shader.c) */
         if (c)
            _mesa_blake3_update(&hash, &c->state, sizeof(c->state));
      }
   }
   if (layout->vk.dynamic_descriptor_count > SGXV_MAX_DYNAMIC_BUFFERS) {
      vk_descriptor_set_layout_unref(&dev->vk, &layout->vk);
      return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   }
   _mesa_blake3_final(&hash, layout->vk.blake3);

   *pSetLayout = sgxv_descriptor_set_layout_to_handle(layout);
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
sgxv_CreateDescriptorPool(VkDevice _device, const VkDescriptorPoolCreateInfo *pCreateInfo,
                          const VkAllocationCallbacks *pAllocator, VkDescriptorPool *pDescriptorPool)
{
   VK_FROM_HANDLE(sgxv_device, dev, _device);
   struct sgxv_descriptor_pool *pool;

   pool = vk_object_zalloc(&dev->vk, pAllocator, sizeof(*pool), VK_OBJECT_TYPE_DESCRIPTOR_POOL);
   if (!pool)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   list_inithead(&pool->sets);
   pool->max_sets = pCreateInfo->maxSets;
   pool->set_count = 0;
   *pDescriptorPool = sgxv_descriptor_pool_to_handle(pool);
   return VK_SUCCESS;
}

static void
set_free(struct sgxv_device *dev, struct sgxv_descriptor_pool *pool,
         struct sgxv_descriptor_set *set)
{
   list_del(&set->link);
   pool->set_count--;
   vk_descriptor_set_layout_unref(&dev->vk, &set->layout->vk);
   vk_object_free(&dev->vk, NULL, set);
}

static void
pool_reset(struct sgxv_device *dev, struct sgxv_descriptor_pool *pool)
{
   list_for_each_entry_safe(struct sgxv_descriptor_set, set, &pool->sets, link)
      set_free(dev, pool, set);
}

VKAPI_ATTR void VKAPI_CALL
sgxv_DestroyDescriptorPool(VkDevice _device, VkDescriptorPool descriptorPool,
                           const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(sgxv_device, dev, _device);
   VK_FROM_HANDLE(sgxv_descriptor_pool, pool, descriptorPool);

   if (!pool)
      return;
   pool_reset(dev, pool);
   vk_object_free(&dev->vk, pAllocator, pool);
}

VKAPI_ATTR VkResult VKAPI_CALL
sgxv_ResetDescriptorPool(VkDevice _device, VkDescriptorPool descriptorPool,
                         VkDescriptorPoolResetFlags flags)
{
   VK_FROM_HANDLE(sgxv_device, dev, _device);
   VK_FROM_HANDLE(sgxv_descriptor_pool, pool, descriptorPool);

   pool_reset(dev, pool);
   return VK_SUCCESS;
}

/* A set's descriptors as its layout has them: each one's type, the immutable samplers */
void
sgxv_descriptor_set_init(struct sgxv_descriptor_set *set, struct sgxv_descriptor_set_layout *layout)
{
   set->layout = layout;
   for (uint32_t b = 0; b < layout->binding_count; b++) {
      const struct sgxv_descriptor_set_binding_layout *bl = &layout->bindings[b];

      for (uint32_t j = 0; j < bl->count; j++) {
         struct sgxv_descriptor *d = &set->descriptors[bl->first + j];

         d->type = bl->type;
         if (bl->immutable_samplers)
            d->image.sampler = bl->immutable_samplers[j];
      }
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
sgxv_AllocateDescriptorSets(VkDevice _device, const VkDescriptorSetAllocateInfo *pAllocateInfo,
                            VkDescriptorSet *pDescriptorSets)
{
   VK_FROM_HANDLE(sgxv_device, dev, _device);
   VK_FROM_HANDLE(sgxv_descriptor_pool, pool, pAllocateInfo->descriptorPool);
   VkResult err = VK_ERROR_OUT_OF_HOST_MEMORY;
   uint32_t i;

   if (pAllocateInfo->descriptorSetCount > pool->max_sets - pool->set_count) {
      for (uint32_t j = 0; j < pAllocateInfo->descriptorSetCount; j++)
         pDescriptorSets[j] = VK_NULL_HANDLE;
      return vk_error(dev, VK_ERROR_OUT_OF_POOL_MEMORY);
   }
   for (i = 0; i < pAllocateInfo->descriptorSetCount; i++) {
      VK_FROM_HANDLE(sgxv_descriptor_set_layout, layout, pAllocateInfo->pSetLayouts[i]);
      struct sgxv_descriptor_set *set;

      set = vk_object_zalloc(&dev->vk, NULL,
                             sizeof(*set) + layout->descriptor_count * sizeof(set->descriptors[0]),
                             VK_OBJECT_TYPE_DESCRIPTOR_SET);
      if (!set)
         break;
      vk_descriptor_set_layout_ref(&layout->vk);
      sgxv_descriptor_set_init(set, layout);
      set->pool = pool;
      list_addtail(&set->link, &pool->sets);
      pool->set_count++;
      pDescriptorSets[i] = sgxv_descriptor_set_to_handle(set);
   }
   if (i == pAllocateInfo->descriptorSetCount)
      return VK_SUCCESS;

   for (uint32_t j = 0; j < i; j++)
      set_free(dev, pool, sgxv_descriptor_set_from_handle(pDescriptorSets[j]));
   for (uint32_t j = 0; j < pAllocateInfo->descriptorSetCount; j++)
      pDescriptorSets[j] = VK_NULL_HANDLE;
   return vk_error(dev, err);
}

VKAPI_ATTR VkResult VKAPI_CALL
sgxv_FreeDescriptorSets(VkDevice _device, VkDescriptorPool descriptorPool, uint32_t count,
                        const VkDescriptorSet *pDescriptorSets)
{
   VK_FROM_HANDLE(sgxv_device, dev, _device);
   VK_FROM_HANDLE(sgxv_descriptor_pool, pool, descriptorPool);

   for (uint32_t i = 0; i < count; i++) {
      VK_FROM_HANDLE(sgxv_descriptor_set, set, pDescriptorSets[i]);

      if (set) {
         if (set->pool != pool) {
            mesa_loge("sgxv: FreeDescriptorSets passed set from a different pool");
            continue;
         }
         set_free(dev, pool, set);
      }
   }
   return VK_SUCCESS;
}

/* The descriptor at array element `element` of `binding`: a write past a binding's last
 * element goes on into the next binding's, which follows it in the set */
static struct sgxv_descriptor *
descriptor_at(struct sgxv_descriptor_set *set, uint32_t binding, uint32_t element)
{
   if (!set || !set->layout || binding >= set->layout->binding_count)
      return NULL;
   const struct sgxv_descriptor_set_binding_layout *bl = &set->layout->bindings[binding];

   if (bl->first >= set->layout->descriptor_count ||
       element >= set->layout->descriptor_count - bl->first)
      return NULL;
   return &set->descriptors[bl->first + element];
}

static void
write_descriptor(struct sgxv_descriptor *d, const VkWriteDescriptorSet *w, uint32_t j)
{
   if (!d || d->type != w->descriptorType) {
      mesa_loge_once("sgxv: invalid descriptor write (type=%u)", w->descriptorType);
      return;
   }
   switch (w->descriptorType) {
   case VK_DESCRIPTOR_TYPE_SAMPLER:
      d->image.sampler = sgxv_sampler_from_handle(w->pImageInfo[j].sampler);
      break;
   case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
      d->image.view = sgxv_image_view_from_handle(w->pImageInfo[j].imageView);
      /* an immutable sampler stays: the write's is ignored */
      if (w->pImageInfo[j].sampler && !d->image.sampler)
         d->image.sampler = sgxv_sampler_from_handle(w->pImageInfo[j].sampler);
      break;
   case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
   case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
   case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
      d->image.view = sgxv_image_view_from_handle(w->pImageInfo[j].imageView);
      break;
   case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
      d->buffer_view = sgxv_buffer_view_from_handle(w->pTexelBufferView[j]);
      break;
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: {
      const VkDescriptorBufferInfo *info = &w->pBufferInfo[j];
      struct sgxv_buffer *buffer = sgxv_buffer_from_handle(info->buffer);

      d->buffer.buffer = buffer;
      d->buffer.offset = info->offset;
      d->buffer.range = buffer ? vk_buffer_range(&buffer->vk, info->offset, info->range) : 0;
      break;
   }
   default:
      UNREACHABLE("descriptor type the driver reports no support for");
   }
}

/* A write's elements */
void
sgxv_write_descriptors(struct sgxv_descriptor_set *set, const VkWriteDescriptorSet *w)
{
   for (uint32_t j = 0; j < w->descriptorCount; j++)
      write_descriptor(descriptor_at(set, w->dstBinding, w->dstArrayElement + j), w, j);
}

/* A template's entries as writes, one element each (the runtime keeps the template) */
void
sgxv_write_template(struct sgxv_descriptor_set *set,
                    const struct vk_descriptor_update_template *templ, const void *pData)
{
   for (uint32_t i = 0; i < templ->entry_count; i++) {
      const struct vk_descriptor_template_entry *e = &templ->entries[i];

      for (uint32_t j = 0; j < e->array_count; j++) {
         const void *at = (const uint8_t *)pData + e->offset + j * e->stride;
         const VkWriteDescriptorSet w = {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstBinding = e->binding,
            .dstArrayElement = e->array_element + j,
            .descriptorCount = 1,
            .descriptorType = e->type,
            .pImageInfo = at,
            .pBufferInfo = at,
            .pTexelBufferView = at,
         };

         write_descriptor(descriptor_at(set, e->binding, e->array_element + j), &w, 0);
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
sgxv_UpdateDescriptorSetWithTemplate(VkDevice _device, VkDescriptorSet descriptorSet,
                                     VkDescriptorUpdateTemplate descriptorUpdateTemplate,
                                     const void *pData)
{
   VK_FROM_HANDLE(sgxv_descriptor_set, set, descriptorSet);
   VK_FROM_HANDLE(vk_descriptor_update_template, templ, descriptorUpdateTemplate);

   sgxv_write_template(set, templ, pData);
}

VKAPI_ATTR void VKAPI_CALL
sgxv_UpdateDescriptorSets(VkDevice _device, uint32_t descriptorWriteCount,
                          const VkWriteDescriptorSet *pDescriptorWrites,
                          uint32_t descriptorCopyCount,
                          const VkCopyDescriptorSet *pDescriptorCopies)
{
   for (uint32_t i = 0; i < descriptorWriteCount; i++)
      sgxv_write_descriptors(sgxv_descriptor_set_from_handle(pDescriptorWrites[i].dstSet),
                             &pDescriptorWrites[i]);
   for (uint32_t i = 0; i < descriptorCopyCount; i++) {
      const VkCopyDescriptorSet *c = &pDescriptorCopies[i];
      VK_FROM_HANDLE(sgxv_descriptor_set, src, c->srcSet);
      VK_FROM_HANDLE(sgxv_descriptor_set, dst, c->dstSet);

      for (uint32_t j = 0; j < c->descriptorCount; j++) {
         struct sgxv_descriptor *dd = descriptor_at(dst, c->dstBinding, c->dstArrayElement + j);
         const struct sgxv_descriptor *sd = descriptor_at(src, c->srcBinding, c->srcArrayElement + j);

         if (dd && sd && dd->type == sd->type)
            *dd = *sd;
      }
   }
}
