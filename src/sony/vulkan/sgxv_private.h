/*
 * Copyright © 2026 Willi Ye
 * SPDX-License-Identifier: MIT
 *
 * sgxv: Vulkan on the PlayStation Vita's PowerVR SGX543MP4+. README item 14 of the LineageOS
 * port.
 *
 * The hardware side is the GL driver's (src/gallium/drivers/psp2sgx), verified by dEQP's
 * ES 3.2 runs: memory is its buffer objects, buffers and images its resources placed in them,
 * shaders its programs (SPIR-V to NIR in the form its state tracker hands it, sgxv_shader.c),
 * pipelines its state objects. Command buffers record the commands (the runtime's command
 * queue); a submit replays them on the queue's context (sgxv_execute.c) and flushes it, the
 * flush's sync_file fence signalling the submit's semaphores and fence. What sgxv saves
 * against GL is the GL state tracker's work a draw.
 */
#ifndef SGXV_PRIVATE_H
#define SGXV_PRIVATE_H

#include <stdbool.h>
#include <stdint.h>

#include "c11/threads.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/list.h"
#include "util/simple_mtx.h"
#include "vk_alloc.h"
#include "vk_buffer.h"
#include "vk_buffer_view.h"
#include "vk_command_buffer.h"
#include "vk_command_pool.h"
#include "vk_descriptor_set_layout.h"
#include "vk_device.h"
#include "vk_device_memory.h"
#include "vk_enum_to_str.h"
#include "vk_graphics_state.h"
#include "vk_image.h"
#include "vk_instance.h"
#include "vk_log.h"
#include "vk_physical_device.h"
#include "vk_pipeline_layout.h"
#include "vk_query_pool.h"
#include "vk_queue.h"
#include "vk_sampler.h"
#include "vk_sync.h"

#include "psp2sgx_resource.h"
#include "sgx_compiler.h"
#include "sgxv_entrypoints.h"

struct nir_shader;
struct psp2sgx_bo;

/* Imagination's PCI vendor ID, as PowerVR drivers report it */
#define SGXV_VENDOR_ID 0x1010

/* The memory types: CDRAM at the general heap's addresses, and at the scene heap's for
 * depth targets (the ISP's load and store bases are offsets in the scene's window) */
#define SGXV_MEMORY_GENERAL 0
#define SGXV_MEMORY_SCENE 1
#define SGXV_MEMORY_TYPES 2

struct sgxv_instance {
   struct vk_instance vk;
};

VK_DEFINE_HANDLE_CASTS(sgxv_instance, vk.base, VkInstance, VK_OBJECT_TYPE_INSTANCE)

struct sgxv_physical_device {
   struct vk_physical_device vk;
   char path[64];               /* the render node */
   uint32_t core_id, core_revision, num_cores;
   uint64_t cdram_size;         /* bytes of CDRAM for buffer objects */
   struct vk_sync_type syncobj_type;
   const struct vk_sync_type *sync_types[2];
};

VK_DEFINE_HANDLE_CASTS(sgxv_physical_device, vk.base, VkPhysicalDevice,
                       VK_OBJECT_TYPE_PHYSICAL_DEVICE)

VkResult sgxv_physical_device_try_create(struct vk_instance *vk_instance,
                                         struct _drmDevice *drm_device,
                                         struct vk_physical_device **out);
void sgxv_physical_device_destroy(struct vk_physical_device *vk_pdev);

struct sgxv_queue {
   struct vk_queue vk;
};

#define SGXV_QUEUES 2

struct sgxv_device {
   struct vk_device vk;
   struct pipe_screen *pscreen; /* psp2sgx's, on the device's own render node file */
   struct pipe_context *pctx;   /* the queues': a submit replays its commands on it */
   simple_mtx_t lock;           /* pctx, and the state objects made on it */
   mtx_t event_lock;            /* VkEvent state & wakeup (lock order: dev->lock -> event_lock) */
   cnd_t event_cnd;
   struct list_head pipelines;  /* live pipelines (for VkPipelineCache lifetime) */
   /* SGXV_QUEUES at most, of the one family: their submits take the context in turn */
   struct sgxv_queue queues[SGXV_QUEUES];
   uint32_t num_queues;
   /* the sampler state of a unit whose shader names no sampler (a fetch from a sampled
    * image), made at first use (device lock) */
   void *fetch_sampler;
   /* the programs that copy 16-byte texels between buffers and images (sgxv_execute.c
    * copy16), [to the image][image kind], made when a copy first needs one */
   void *copy16[2][4];
   /* the programs of a packed depth-stencil image's copies (sgxv_execute.c zs_program),
    * [mode][array] */
   void *zs_copy[3][2];
   /* cached rasterizer & depth-stencil-alpha CSOs (protected by dev->lock) */
#define SGXV_CSO_CACHE_SIZE 32
#define SGXV_CSO_HASH_SIZE 64
   struct {
      struct pipe_rasterizer_state state;
      void *cso;
   } rast_cache[SGXV_CSO_CACHE_SIZE];
   uint8_t rast_hash[SGXV_CSO_HASH_SIZE]; /* slot + 1, 0 = empty */
   unsigned rast_cache_next;
   struct {
      struct pipe_depth_stencil_alpha_state state;
      void *cso;
   } dsa_cache[SGXV_CSO_CACHE_SIZE];
   uint8_t dsa_hash[SGXV_CSO_HASH_SIZE]; /* slot + 1, 0 = empty */
   unsigned dsa_cache_next;
   /* persistent staging BO ring for update_buffer/fill_buffer (protected by dev->lock) */
#define SGXV_STAGING_RING 4
   struct {
      struct psp2sgx_bo *bo;
      struct pipe_resource *res;
      uint32_t size;
   } staging_ring[SGXV_STAGING_RING];
   unsigned staging_ring_next;
};

VK_DEFINE_HANDLE_CASTS(sgxv_device, vk.base, VkDevice, VK_OBJECT_TYPE_DEVICE)

struct sgxv_device_memory {
   struct vk_device_memory vk;
   struct psp2sgx_bo *bo;
   /* the memory as one buffer resource: a buffer bound in it is an offset in it */
   struct pipe_resource *buffer;
   void *map;
   /* enclosing byte range [start, end) written by GPU commands since last writer-wait */
   uint64_t gpu_write_start;
   uint64_t gpu_write_end;
   /* submit_seq at which psp2sgx_bo_wait(..., READ, 0) last returned busy */
   uint64_t busy_checked_seq;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(sgxv_device_memory, vk.base, VkDeviceMemory,
                               VK_OBJECT_TYPE_DEVICE_MEMORY)

struct sgxv_buffer {
   struct vk_buffer vk;
   struct sgxv_device_memory *mem;
   VkDeviceSize offset;
   bool gpu_written;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(sgxv_buffer, vk.base, VkBuffer, VK_OBJECT_TYPE_BUFFER)

/* An image's plane: a GL resource. A multi-planar image's planes are resources of their own
 * formats (R8, R8G8) and sizes, one after another in its memory, each from a page */
struct sgxv_image_plane {
   struct pipe_resource templ;
   struct psp2sgx_layout layout;        /* the GL driver's layout of templ */
   uint32_t offset;                     /* in the image's memory */
   struct pipe_resource *res;           /* placed in its memory when bound */
};

struct sgxv_image {
   struct vk_image vk;
   unsigned plane_count;
   struct sgxv_image_plane planes[3];
};

VK_DEFINE_NONDISP_HANDLE_CASTS(sgxv_image, vk.base, VkImage, VK_OBJECT_TYPE_IMAGE)

/* The plane an aspect names: PLANE_1 or PLANE_2 alone, or the first */
static inline struct sgxv_image_plane *
sgxv_image_plane(struct sgxv_image *image, VkImageAspectFlags aspect)
{
   return &image->planes[aspect == VK_IMAGE_ASPECT_PLANE_1_BIT ? 1 :
                         aspect == VK_IMAGE_ASPECT_PLANE_2_BIT ? 2 : 0];
}

struct sgxv_buffer_view {
   struct vk_buffer_view vk;
   /* a uniform texel buffer's, made on the queue's context when a draw first reads the view
    * (device lock) */
   struct pipe_sampler_view *sampler_view;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(sgxv_buffer_view, vk.base, VkBufferView,
                               VK_OBJECT_TYPE_BUFFER_VIEW)

struct sgxv_image_view {
   struct vk_image_view vk;
   /* made on the queue's context when a draw first reads the view (device lock): a
    * multi-planar view's, one a plane */
   struct pipe_sampler_view *sampler_view[3];
};

VK_DEFINE_NONDISP_HANDLE_CASTS(sgxv_image_view, vk.base, VkImageView, VK_OBJECT_TYPE_IMAGE_VIEW)

struct sgxv_sampler {
   struct vk_sampler vk;
   VkSamplerCreateInfo info;    /* its filters and LOD range; pNext NULL */
   void *cso;                   /* made on the queue's context at first use (device lock) */
};

VK_DEFINE_NONDISP_HANDLE_CASTS(sgxv_sampler, vk.base, VkSampler, VK_OBJECT_TYPE_SAMPLER)

/* An event: its value, or the value a command set and the fence of the work before it,
 * which a status read takes once the fence has signalled (device lock) */
struct sgxv_event {
   struct vk_object_base base;
   uint32_t set;
   uint32_t pending;
   struct pipe_fence_handle *fence;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(sgxv_event, base, VkEvent, VK_OBJECT_TYPE_EVENT)

/* Occlusion queries: the GL driver's (psp2sgx_query.c, the ISP's visibility counters, read
 * on the CPU), made at a query's first begin; a slot's state and result (device lock) */
enum sgxv_query_state {
   SGXV_QUERY_RESET,
   SGXV_QUERY_ENDED,
   SGXV_QUERY_AVAILABLE,
};

struct sgxv_query_pool {
   struct vk_query_pool vk;
   struct pipe_query **queries;
   uint64_t *results;
   uint8_t *state;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(sgxv_query_pool, vk.base, VkQueryPool, VK_OBJECT_TYPE_QUERY_POOL)

/* Descriptors: the objects themselves. A draw binds what they name to the GL driver's slots
 * (sgxv_binding_slot) */
#define SGXV_MAX_SETS 4
#define SGXV_MAX_DYNAMIC_BUFFERS 12
#define SGXV_MAX_VERTEX_BUFFERS SGX_MAX_ATTRIBS
#define SGXV_PUSH_CONSTANTS 128

struct sgxv_descriptor {
   VkDescriptorType type;
   union {
      struct {
         struct sgxv_buffer *buffer;
         VkDeviceSize offset, range;
      } buffer;
      struct {
         struct sgxv_image_view *view;
         struct sgxv_sampler *sampler;
      } image;
      struct sgxv_buffer_view *buffer_view;
   };
};

struct sgxv_descriptor_set_binding_layout {
   VkDescriptorType type;
   uint32_t count;
   uint32_t first;              /* its first descriptor in the set */
   uint32_t dynamic_first;      /* a dynamic buffer's first dynamic offset */
   VkShaderStageFlags stages;
   uint8_t slot_kind;           /* enum sgxv_slot_kind */
   bool is_dynamic;
   struct sgxv_sampler **immutable_samplers;    /* count of them, or NULL */
};

/* The GL driver's slot of a binding's first descriptor: a uniform buffer's is its load_ubo
 * block (its constant buffer is the block + 1: buffer 0 holds the push constants), a storage
 * buffer's its load_ssbo block, a sampled image's its sampler unit, a storage image's its
 * image unit. Slots number the pipeline layout's sets in order, so sets of compatible
 * layouts take the same ones */
enum sgxv_slot_kind {
   SGXV_SLOT_UBO,
   SGXV_SLOT_SSBO,
   SGXV_SLOT_TEXTURE,
   SGXV_SLOT_IMAGE,
   SGXV_SLOT_KINDS,
};

struct sgxv_descriptor_set_layout {
   struct vk_descriptor_set_layout vk;
   uint32_t descriptor_count;
   uint32_t binding_count;      /* the highest binding + 1 */
   uint8_t slot_kind_mask;      /* bitmask of (1u << enum sgxv_slot_kind) present */
   uint32_t slot_counts[SGXV_SLOT_KINDS];
   struct sgxv_descriptor_set_binding_layout bindings[];
};

VK_DEFINE_NONDISP_HANDLE_CASTS(sgxv_descriptor_set_layout, vk.base, VkDescriptorSetLayout,
                               VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT)

struct sgxv_descriptor_set {
   struct vk_object_base base;
   struct sgxv_descriptor_set_layout *layout;
   struct sgxv_descriptor_pool *pool;
   struct list_head link;       /* in its pool's sets */
   struct sgxv_descriptor descriptors[];
};

VK_DEFINE_NONDISP_HANDLE_CASTS(sgxv_descriptor_set, base, VkDescriptorSet,
                               VK_OBJECT_TYPE_DESCRIPTOR_SET)

struct vk_descriptor_update_template;
void sgxv_descriptor_set_init(struct sgxv_descriptor_set *set,
                              struct sgxv_descriptor_set_layout *layout);
void sgxv_write_descriptors(struct sgxv_descriptor_set *set, const VkWriteDescriptorSet *w);
void sgxv_write_template(struct sgxv_descriptor_set *set,
                         const struct vk_descriptor_update_template *templ, const void *pData);

struct sgxv_descriptor_pool {
   struct vk_object_base base;
   struct list_head sets;
   uint32_t max_sets;
   uint32_t set_count;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(sgxv_descriptor_pool, base, VkDescriptorPool,
                               VK_OBJECT_TYPE_DESCRIPTOR_POOL)

enum sgxv_slot_kind sgxv_slot_kind(VkDescriptorType type);
unsigned sgxv_binding_slot(const struct vk_pipeline_layout *layout, uint32_t set,
                           uint32_t binding);

/* A shader's texture units, the GL driver's sampler units: each the image view and the
 * sampler of the descriptors (set, binding, array element) its texture instructions pair (a
 * combined image sampler pairs with itself, a fetch from a sampled image with none), a
 * dynamically indexed array taking consecutive units (sgxv_shader.c lower_tex) */
struct sgxv_tex_unit {
   uint8_t set, sampler_set;
   bool sampler;
   uint8_t plane;               /* a multi-planar view's plane (nir_tex_src_plane) */
   uint16_t binding, sampler_binding;
   uint16_t index, sampler_index;
};

struct sgxv_tex_units {
   unsigned count;
   struct sgxv_tex_unit unit[SGX_MAX_SAMPLERS];
};

/* Pipelines */
struct sgxv_pipeline {
   struct vk_object_base base;
   struct list_head dev_link;
   struct vk_pipeline_cache *cache;
   struct vk_pipeline_layout *layout;
   bool compute;
   struct nir_shader *nir[MESA_SHADER_COMPUTE + 1];     /* the graphics stages, or compute */
   struct sgxv_tex_units units[MESA_SHADER_COMPUTE + 1];
   struct vk_graphics_pipeline_all_state all;
   struct vk_graphics_pipeline_state state;
   /* the vertex program's attributes in driver order: their locations */
   uint8_t attrib_location[SGX_MAX_ATTRIBS];
   unsigned num_attribs;
   /* the graphics stages it has, in order: vertex, the tessellation ones, geometry, fragment */
   mesa_shader_stage stages[MESA_SHADER_FRAGMENT + 1];
   uint8_t num_stages;
   uint16_t workgroup_size[3];
   /* made on the queue's context at its first bind (device lock) */
   bool made;
   void *vs, *tcs, *tes, *gs, *fs, *blend, *velems;
   void *cs;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(sgxv_pipeline, base, VkPipeline, VK_OBJECT_TYPE_PIPELINE)

/* SPIR-V to the NIR the GL driver's programs take */
struct vk_pipeline_cache;
VkResult sgxv_shader_to_nir(struct sgxv_device *dev, struct vk_pipeline_cache *cache,
                            const VkPipelineShaderStageCreateInfo *stage,
                            const struct vk_pipeline_layout *layout,
                            const struct vk_input_attachment_location_state *ial,
                            struct nir_shader **out, struct sgxv_tex_units *units);
void sgxv_pipeline_make(struct sgxv_device *dev, struct sgxv_pipeline *pipeline);
void sgxv_lower_position_z(struct nir_shader *nir);
struct nir_shader *sgxv_passthrough_gs(const struct nir_shader *vs, enum mesa_prim prim);

/* Command buffers: the runtime's command queue holds what they record */
struct sgxv_cmd_buffer {
   struct vk_command_buffer vk;
};

VK_DEFINE_HANDLE_CASTS(sgxv_cmd_buffer, vk.base, VkCommandBuffer,
                       VK_OBJECT_TYPE_COMMAND_BUFFER)

extern const struct vk_command_buffer_ops sgxv_cmd_buffer_ops;
void sgxv_add_enqueue_entrypoints(struct vk_device_dispatch_table *dispatch);

/* Replays a command buffer on the queue's context (device lock held) */
VkResult sgxv_execute(struct sgxv_device *dev, struct sgxv_cmd_buffer *cmd);

/* A query's result taken when the GPU has it, `wait` for it (device lock held) */
bool sgxv_query_result(struct sgxv_device *dev, struct sgxv_query_pool *pool, uint32_t query,
                       bool wait);
/* An event's value, a pending one taken once its fence has signalled (device lock held) */
uint32_t sgxv_event_value(struct sgxv_device *dev, struct sgxv_event *event);

VkResult sgxv_queue_init(struct sgxv_device *dev, struct sgxv_queue *queue,
                         const VkDeviceQueueCreateInfo *info, uint32_t index);
void sgxv_queue_finish(struct sgxv_queue *queue);

/* The formats the driver takes: the texture, render target and vertex formats it knows */
VkFormatFeatureFlags2 sgxv_format_features(VkFormat format, VkImageTiling tiling);
VkFormatFeatureFlags2 sgxv_buffer_format_features(VkFormat format);

#endif
