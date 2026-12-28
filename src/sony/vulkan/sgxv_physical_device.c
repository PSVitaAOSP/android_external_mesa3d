/*
 * Copyright © 2026 Willi Ye
 * SPDX-License-Identifier: MIT
 *
 * The instance and the one physical device: the psp2sgx render node. Android 8.1's loader
 * refuses instances asking for more than Vulkan 1.0, so the driver reports 1.0. The limits
 * are the hardware's as the GL driver reports them (psp2sgx_screen.c), some below 1.0's
 * minimums (2048 texels a side, 40 varying components, no texel offsets).
 */
#include <fcntl.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include <xf86drm.h>

#include "drm-uapi/psp2sgx_drm.h"
#include "util/build_id.h"
#include "util/detect_os.h"
#include "util/mesa-blake3.h"
#include "vk_drm_syncobj.h"
#include "vk_format.h"
#include "vk_enum_defines.h"
#include "vk_util.h"

#include "sgxv_private.h"

#include "sgx_compiler.h"

static const struct vk_instance_extension_table instance_extensions = {
   .KHR_get_physical_device_properties2 = true,
   .KHR_external_memory_capabilities = true,
   .KHR_external_semaphore_capabilities = true,
   .KHR_external_fence_capabilities = true,
   .EXT_debug_report = true,
   .EXT_debug_utils = true,
};

VKAPI_ATTR VkResult VKAPI_CALL
sgxv_EnumerateInstanceVersion(uint32_t *pApiVersion)
{
   *pApiVersion = VK_MAKE_API_VERSION(0, 1, 0, VK_HEADER_VERSION);
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
sgxv_EnumerateInstanceExtensionProperties(const char *pLayerName, uint32_t *pPropertyCount,
                                          VkExtensionProperties *pProperties)
{
   if (pLayerName)
      return vk_error(NULL, VK_ERROR_LAYER_NOT_PRESENT);
   return vk_enumerate_instance_extension_properties(&instance_extensions, pPropertyCount,
                                                     pProperties);
}

VKAPI_ATTR VkResult VKAPI_CALL
sgxv_CreateInstance(const VkInstanceCreateInfo *pCreateInfo,
                    const VkAllocationCallbacks *pAllocator, VkInstance *pInstance)
{
   struct vk_instance_dispatch_table dispatch;
   struct sgxv_instance *instance;
   VkResult result;

   if (!pAllocator)
      pAllocator = vk_default_allocator();
   instance = vk_alloc(pAllocator, sizeof(*instance), 8, VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);
   if (!instance)
      return vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);

   vk_instance_dispatch_table_from_entrypoints(&dispatch, &sgxv_instance_entrypoints, true);
   result = vk_instance_init(&instance->vk, &instance_extensions, &dispatch, pCreateInfo,
                             pAllocator);
   if (result != VK_SUCCESS) {
      vk_free(pAllocator, instance);
      return vk_error(NULL, result);
   }
   instance->vk.physical_devices.try_create_for_drm = sgxv_physical_device_try_create;
   instance->vk.physical_devices.destroy = sgxv_physical_device_destroy;

   *pInstance = sgxv_instance_to_handle(instance);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
sgxv_DestroyInstance(VkInstance _instance, const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(sgxv_instance, instance, _instance);

   if (!instance)
      return;
   vk_instance_finish(&instance->vk);
   vk_free(&instance->vk.alloc, instance);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
sgxv_GetInstanceProcAddr(VkInstance _instance, const char *pName)
{
   VK_FROM_HANDLE(sgxv_instance, instance, _instance);

   return vk_instance_get_proc_addr(instance ? &instance->vk : NULL,
                                    &sgxv_instance_entrypoints, pName);
}

PUBLIC VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName)
{
   return sgxv_GetInstanceProcAddr(instance, pName);
}

static int
get_param(int fd, enum drm_psp2sgx_param param, uint64_t *value)
{
   struct drm_psp2sgx_get_param p = { .param = param };
   int ret = drmIoctl(fd, DRM_IOCTL_PSP2SGX_GET_PARAM, &p);

   if (ret)
      return ret;
   *value = p.value;
   return 0;
}

static void
sgxv_get_features(struct vk_features *f)
{
   *f = (struct vk_features) {
      .fullDrawIndexUint32 = true,
      .independentBlend = true,
      .depthClamp = true,
      /* SGX only supports CLIP_DIST0 (4 components), below Vulkan's min 8 */
      .shaderClipDistance = false,
      /* the GL driver's cube arrays: 2D arrays of faces (sgx_nir.c lower_cube_layers) */
      .imageCubeArray = true,
      /* triangles as their edges or corners: the ISP's triangle-line and triangle-point
       * objects (libgxm's SCE_GXM_POLYGON_MODE_TRIANGLE_LINE, _POINT) */
      .fillModeNonSolid = true,
      /* the GL driver's (ES 3.2): geometry programs in vertex variants, tessellation in a
       * control pass, a count pass and an indirect draw (docs/gpu-driver.md) */
      .geometryShader = true,
      .tessellationShader = true,
      .largePoints = true,
      .shaderTessellationAndGeometryPointSize = true,
      /* the replay loops an indirect draw's draws */
      .multiDrawIndirect = true,
      .occlusionQueryPrecise = true,
      /* the GL driver's programs of every stage store, images and atomics included (a
       * geometry program's once for each output corner: sgx_nir_gs.c) */
      .vertexPipelineStoresAndAtomics = true,
      .fragmentStoresAndAtomics = true,
      /* block indices the GL compiler selects among; sampled arrays on runs of units */
      .shaderUniformBufferArrayDynamicIndexing = true,
      .shaderSampledImageArrayDynamicIndexing = true,
      .shaderStorageBufferArrayDynamicIndexing = true,
      .samplerYcbcrConversion = true,
      .timelineSemaphore = true,
      .dynamicRendering = true,
      .vertexAttributeInstanceRateDivisor = true,
      .customBorderColors = true,
      .customBorderColorWithoutFormat = true,
   };
   /* ETC2 and EAC: the GL driver's (decoded on the GPU), if each is sampled, filtered and
    * blitted from */
   f->textureCompressionETC2 = true;
   for (VkFormat format = VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK;
        format <= VK_FORMAT_EAC_R11G11_SNORM_BLOCK; format++) {
      const VkFormatFeatureFlags2 need = VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT |
                                         VK_FORMAT_FEATURE_2_BLIT_SRC_BIT |
                                         VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT;

      if ((sgxv_format_features(format, VK_IMAGE_TILING_OPTIMAL) & need) != need)
         f->textureCompressionETC2 = false;
   }
}

static void
sgxv_get_properties(const struct sgxv_physical_device *pdev, struct vk_properties *p)
{
   const VkSampleCountFlags samples = VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT;

   *p = (struct vk_properties) {
      .apiVersion = VK_MAKE_API_VERSION(0, 1, 0, VK_HEADER_VERSION),
      .driverVersion = vk_get_driver_version(),
      .vendorID = SGXV_VENDOR_ID,
      .deviceID = pdev->core_id,
      .deviceType = VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU,

      .maxImageDimension1D = 2048,
      .maxImageDimension2D = 2048,
      .maxImageDimension3D = 2048,
      .maxImageDimensionCube = 2048,
      .maxImageArrayLayers = 256,
      .maxTexelBufferElements = 1 << 24,
      .maxUniformBufferRange = 16384,
      .maxStorageBufferRange = 1 << 27,
      .maxPushConstantsSize = 128,
      .maxMemoryAllocationCount = 4096,
      .maxSamplerAllocationCount = 4000,
      .maxCustomBorderColorSamplers = 4000,
      .bufferImageGranularity = 1,
      .maxBoundDescriptorSets = 4,
      .maxPushDescriptors = 32,
      /* points clipped as the GL driver's are */
      .pointClippingBehavior = VK_POINT_CLIPPING_BEHAVIOR_ALL_CLIP_PLANES,
      .maxPerStageDescriptorSamplers = SGX_MAX_SAMPLERS,
      .maxPerStageDescriptorUniformBuffers = SGX_MAX_UBOS - 1,
      .maxPerStageDescriptorStorageBuffers = SGX_MAX_SSBOS,
      .maxPerStageDescriptorSampledImages = SGX_MAX_SAMPLERS,
      .maxPerStageDescriptorStorageImages = SGX_MAX_IMAGES,
      .maxPerStageDescriptorInputAttachments = SGX_MAX_RTS,
      .maxPerStageResources = SGX_MAX_SAMPLERS + SGX_MAX_UBOS + SGX_MAX_SSBOS + SGX_MAX_RTS,
      .maxDescriptorSetSamplers = 2 * SGX_MAX_SAMPLERS,
      .maxDescriptorSetUniformBuffers = 2 * (SGX_MAX_UBOS - 1),
      .maxDescriptorSetUniformBuffersDynamic = 8,
      .maxDescriptorSetStorageBuffers = 2 * SGX_MAX_SSBOS,
      .maxDescriptorSetStorageBuffersDynamic = 4,
      .maxDescriptorSetSampledImages = 2 * SGX_MAX_SAMPLERS,
      .maxDescriptorSetStorageImages = SGX_MAX_IMAGES,
      .maxDescriptorSetInputAttachments = SGX_MAX_RTS,
      .maxVertexInputAttributes = SGX_MAX_ATTRIBS,
      .maxVertexInputBindings = SGX_MAX_ATTRIBS,
      .maxVertexInputAttributeOffset = 2047,
      .maxVertexInputBindingStride = 2048,
      .maxVertexOutputComponents = 4 * SGX_MAX_TC,
      .maxClipDistances = 4,
      .maxCombinedClipAndCullDistances = 4,
      /* the GL driver's limits (psp2sgx_screen.c): a control or geometry program's inputs
       * are a vertex program's outputs in registers, a patch's outputs a record in memory */
      .maxTessellationGenerationLevel = 64,
      .maxTessellationPatchSize = 32,
      .maxTessellationControlPerVertexInputComponents = 4 * SGX_MAX_ATTRIBS,
      .maxTessellationControlPerVertexOutputComponents = 4 * SGX_MAX_ATTRIBS,
      .maxTessellationControlPerPatchOutputComponents = 120,
      .maxTessellationControlTotalOutputComponents = 2048,
      .maxTessellationEvaluationInputComponents = 4 * SGX_MAX_ATTRIBS,
      .maxTessellationEvaluationOutputComponents = 4 * SGX_MAX_TC,
      .maxGeometryShaderInvocations = 32,
      .maxGeometryInputComponents = 4 * SGX_MAX_ATTRIBS,
      .maxGeometryOutputComponents = 4 * SGX_MAX_TC,
      .maxGeometryOutputVertices = 256,
      .maxGeometryTotalOutputComponents = 1024,
      .maxFragmentInputComponents = 4 * SGX_MAX_TC,
      .maxFragmentOutputAttachments = SGX_MAX_RTS,
      .maxFragmentCombinedOutputResources = SGX_MAX_RTS + SGX_MAX_SSBOS + SGX_MAX_IMAGES,
      .maxComputeSharedMemorySize = 16384,
      .maxComputeWorkGroupCount = { 65535, 65535, 65535 },
      .maxComputeWorkGroupInvocations = 256,
      .maxComputeWorkGroupSize = { 256, 256, 64 },
      .subPixelPrecisionBits = 4,
      .subTexelPrecisionBits = 4,
      .mipmapPrecisionBits = 4,
      .maxDrawIndexedIndexValue = UINT32_MAX,
      /* the replay draws an indirect call's draws one by one */
      .maxDrawIndirectCount = UINT32_MAX,
      .maxVertexAttribDivisor = UINT32_MAX,
      .maxTimelineSemaphoreValueDifference = UINT64_MAX,
      /* the texture unit's DADJUST (psp2sgx_state.c) */
      .maxSamplerLodBias = 4.0f,
      .maxSamplerAnisotropy = 1.0f,
      .maxViewports = 1,
      .maxViewportDimensions = { 2048, 2048 },
      .viewportBoundsRange = { -4096.0f, 4095.0f },
      .viewportSubPixelBits = 4,
      .minMemoryMapAlignment = 64,
      .minTexelBufferOffsetAlignment = 16,
      .minUniformBufferOffsetAlignment = 16,
      .minStorageBufferOffsetAlignment = 4,
      /* offsets go into the coordinates (sgx_nir.c lower_offset_fetch): ES 3.0's range */
      .minTexelOffset = -8,
      .maxTexelOffset = 7,
      .minTexelGatherOffset = -8,
      .maxTexelGatherOffset = 7,
      .maxFramebufferWidth = 2048,
      .maxFramebufferHeight = 2048,
      .maxFramebufferLayers = 256,
      .framebufferColorSampleCounts = samples,
      .framebufferDepthSampleCounts = samples,
      .framebufferStencilSampleCounts = samples,
      .framebufferNoAttachmentsSampleCounts = samples,
      .maxColorAttachments = SGX_MAX_RTS,
      .sampledImageColorSampleCounts = samples,
      .sampledImageIntegerSampleCounts = VK_SAMPLE_COUNT_1_BIT,
      .sampledImageDepthSampleCounts = samples,
      .sampledImageStencilSampleCounts = samples,
      .storageImageSampleCounts = VK_SAMPLE_COUNT_1_BIT,
      .maxSampleMaskWords = 1,
      .timestampPeriod = 1.0f,
      .discreteQueuePriorities = 2,
      .pointSizeRange = { 1.0f, 511.0f },
      .pointSizeGranularity = 1.0f / 16.0f,
      .lineWidthRange = { 1.0f, 1.0f },
      .standardSampleLocations = true,
      .optimalBufferCopyOffsetAlignment = 16,
      .optimalBufferCopyRowPitchAlignment = 16,
      .nonCoherentAtomSize = 64,
   };
   snprintf(p->deviceName, sizeof(p->deviceName), "PowerVR SGX543MP%u+ (psp2sgx)",
            pdev->num_cores);

   const struct build_id_note *note = build_id_find_nhdr_for_addr(sgxv_get_properties);
   blake3_hash hash;
   struct mesa_blake3 ctx;

   _mesa_blake3_init(&ctx);
   if (note)
      _mesa_blake3_update(&ctx, build_id_data(note), build_id_length(note));
   _mesa_blake3_update(&ctx, &pdev->core_id, sizeof(pdev->core_id));
   _mesa_blake3_final(&ctx, hash);
   memcpy(p->pipelineCacheUUID, hash, VK_UUID_SIZE);
   /* the device and the driver build, which external memory's users match (the device's
    * memory layouts are this build's) */
   memcpy(p->driverUUID, hash, VK_UUID_SIZE);
   _mesa_blake3_init(&ctx);
   _mesa_blake3_update(&ctx, "sgxv device", 11);
   _mesa_blake3_update(&ctx, &pdev->core_id, sizeof(pdev->core_id));
   _mesa_blake3_final(&ctx, hash);
   memcpy(p->deviceUUID, hash, VK_UUID_SIZE);
}

VkResult
sgxv_physical_device_try_create(struct vk_instance *vk_instance, struct _drmDevice *drm_device,
                                struct vk_physical_device **out)
{
   struct sgxv_instance *instance = container_of(vk_instance, struct sgxv_instance, vk);
   struct vk_physical_device_dispatch_table dispatch;
   /* swapchains are the loader's, over gralloc buffers it hands the driver */
   struct vk_device_extension_table extensions = {
      .ANDROID_native_buffer = DETECT_OS_ANDROID,
      .IMG_format_pvrtc = true,
      .KHR_bind_memory2 = true,
      .KHR_dedicated_allocation = true,
      .KHR_descriptor_update_template = true,
      .KHR_get_memory_requirements2 = true,
      /* negative viewport heights (the GL driver's rectangle takes |scale|), pool trimming
       * (the runtime's), transfer features; 3D images' 2D views refused (ImageFormatProperties) */
      .KHR_maintenance1 = true,
      .KHR_sampler_mirror_clamp_to_edge = true,
      .KHR_push_descriptor = true,
      /* multi-planar images of R8/R8G8 (and wider) planes, converted in the program
       * (nir_vk_lower_ycbcr_tex) */
      .KHR_sampler_ycbcr_conversion = true,
      /* view usage, input attachment aspects and the tessellation domain's origin are the
       * runtime's state; images with block-texel views or extended usage are refused
       * (ImageFormatProperties) */
      .KHR_maintenance2 = true,
      /* memory as dma-bufs (psp2sgx's PRIME), semaphores and fences as DRM syncobjs (the
       * runtime's) */
      .KHR_external_memory = true,
      .KHR_external_memory_fd = true,
      .EXT_external_memory_dma_buf = true,
      .KHR_external_semaphore = true,
      .KHR_external_semaphore_fd = true,
      .KHR_external_fence = true,
      .KHR_external_fence_fd = true,
      .KHR_timeline_semaphore = true,
      .KHR_dynamic_rendering = true,
      .EXT_vertex_attribute_divisor = true,
      .EXT_custom_border_color = true,
   };
   struct sgxv_physical_device *pdev;
   struct vk_properties properties;
   struct vk_features features;
   drmVersionPtr version;
   uint64_t v;
   VkResult result;
   int fd;

   if (!(drm_device->available_nodes & (1 << DRM_NODE_RENDER)))
      return VK_ERROR_INCOMPATIBLE_DRIVER;
   fd = open(drm_device->nodes[DRM_NODE_RENDER], O_RDWR | O_CLOEXEC);
   if (fd < 0)
      return VK_ERROR_INCOMPATIBLE_DRIVER;
   version = drmGetVersion(fd);
   if (!version || strcmp(version->name, "psp2sgx")) {
      drmFreeVersion(version);
      close(fd);
      return VK_ERROR_INCOMPATIBLE_DRIVER;
   }
   drmFreeVersion(version);

   pdev = vk_zalloc(&instance->vk.alloc, sizeof(*pdev), 8, VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);
   if (!pdev) {
      close(fd);
      return vk_error(instance, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
   snprintf(pdev->path, sizeof(pdev->path), "%s", drm_device->nodes[DRM_NODE_RENDER]);
   if (get_param(fd, DRM_PSP2SGX_PARAM_UAPI_VERSION, &v) || v < PSP2SGX_UAPI_VERSION ||
       get_param(fd, DRM_PSP2SGX_PARAM_CORE_ID, &v)) {
      result = vk_errorf(instance, VK_ERROR_INCOMPATIBLE_DRIVER,
                         "%s: psp2sgx older than UAPI %u: update the kernel", pdev->path,
                         PSP2SGX_UAPI_VERSION);
      goto fail;
   }
   pdev->core_id = v;
   if (get_param(fd, DRM_PSP2SGX_PARAM_CORE_REVISION, &v))
      goto fail_param;
   pdev->core_revision = v;
   if (get_param(fd, DRM_PSP2SGX_PARAM_NUM_CORES, &v))
      goto fail_param;
   pdev->num_cores = v;
   if (get_param(fd, DRM_PSP2SGX_PARAM_CDRAM_SIZE, &v))
      goto fail_param;
   pdev->cdram_size = v;

   pdev->syncobj_type = vk_drm_syncobj_get_type(fd);
   close(fd);
   fd = -1;
   if (!pdev->syncobj_type.features) {
      result = vk_errorf(instance, VK_ERROR_INCOMPATIBLE_DRIVER, "%s: no DRM syncobjs",
                         pdev->path);
      goto fail;
   }

   sgxv_get_features(&features);
   sgxv_get_properties(pdev, &properties);
   vk_physical_device_dispatch_table_from_entrypoints(&dispatch,
                                                      &sgxv_physical_device_entrypoints,
                                                      true);
   result = vk_physical_device_init(&pdev->vk, &instance->vk, &extensions, &features,
                                    &properties, &dispatch);
   if (result != VK_SUCCESS)
      goto fail;
   pdev->sync_types[0] = &pdev->syncobj_type;
   pdev->sync_types[1] = NULL;
   pdev->vk.supported_sync_types = pdev->sync_types;

   *out = &pdev->vk;
   return VK_SUCCESS;

fail_param:
   result = vk_errorf(instance, VK_ERROR_INITIALIZATION_FAILED, "%s: GET_PARAM failed",
                      pdev->path);
fail:
   if (fd >= 0)
      close(fd);
   vk_free(&instance->vk.alloc, pdev);
   return result;
}

void
sgxv_physical_device_destroy(struct vk_physical_device *vk_pdev)
{
   struct sgxv_physical_device *pdev = container_of(vk_pdev, struct sgxv_physical_device, vk);

   vk_physical_device_finish(&pdev->vk);
   vk_free(&pdev->vk.instance->alloc, pdev);
}

VKAPI_ATTR void VKAPI_CALL
sgxv_GetPhysicalDeviceQueueFamilyProperties2(VkPhysicalDevice physicalDevice,
                                             uint32_t *pQueueFamilyPropertyCount,
                                             VkQueueFamilyProperties2 *pQueueFamilyProperties)
{
   VK_OUTARRAY_MAKE_TYPED(VkQueueFamilyProperties2, out, pQueueFamilyProperties,
                          pQueueFamilyPropertyCount);

   vk_outarray_append_typed(VkQueueFamilyProperties2, &out, p) {
      p->queueFamilyProperties = (VkQueueFamilyProperties) {
         .queueFlags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT,
         .queueCount = SGXV_QUEUES,
         .timestampValidBits = 0,
         .minImageTransferGranularity = { 1, 1, 1 },
      };
   }
}

VKAPI_ATTR void VKAPI_CALL
sgxv_GetPhysicalDeviceMemoryProperties2(VkPhysicalDevice physicalDevice,
                                        VkPhysicalDeviceMemoryProperties2 *pMemoryProperties)
{
   VK_FROM_HANDLE(sgxv_physical_device, pdev, physicalDevice);

   /* CDRAM, which every buffer object asks for (it goes to system memory when full); the
    * CPU maps it write-combined. Two types of it: the general heap's addresses, and the
    * scene heap's for depth targets (the ISP's load and store bases are offsets in the
    * scene's window) */
   pMemoryProperties->memoryProperties = (VkPhysicalDeviceMemoryProperties) {
      .memoryTypeCount = SGXV_MEMORY_TYPES,
      .memoryTypes[SGXV_MEMORY_GENERAL] = {
         .propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
         .heapIndex = 0,
      },
      .memoryTypes[SGXV_MEMORY_SCENE] = {
         .propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
         .heapIndex = 0,
      },
      .memoryHeapCount = 1,
      .memoryHeaps[0] = {
         /* Report 3/4 of raw CDRAM so apps/emulators leave headroom for
          * SurfaceFlinger/PB instead of hitting CDRAM -ENOMEM. */
         .size = (pdev->cdram_size * 3) / 4,
         .flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT,
      },
   };
}

VKAPI_ATTR void VKAPI_CALL
sgxv_GetPhysicalDeviceFormatProperties2(VkPhysicalDevice physicalDevice, VkFormat format,
                                        VkFormatProperties2 *pFormatProperties)
{
   pFormatProperties->formatProperties = (VkFormatProperties) {
      .linearTilingFeatures =
         vk_format_features2_to_features(sgxv_format_features(format, VK_IMAGE_TILING_LINEAR)),
      .optimalTilingFeatures =
         vk_format_features2_to_features(sgxv_format_features(format, VK_IMAGE_TILING_OPTIMAL)),
      .bufferFeatures = vk_format_features2_to_features(sgxv_buffer_format_features(format)),
   };
}

/* Memory shared as a dma-buf (the opaque fd is one): buffers either way, images as opaque fds
 * alone (their layout is this driver's, with no modifier to name it) */
static const VkExternalMemoryHandleTypeFlags fd_handles =
   VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT | VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;

static VkExternalMemoryProperties
fd_memory(VkExternalMemoryHandleTypeFlags handles)
{
   return (VkExternalMemoryProperties) {
      .externalMemoryFeatures = VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT |
                                VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT,
      .exportFromImportedHandleTypes = handles,
      .compatibleHandleTypes = handles,
   };
}

VKAPI_ATTR void VKAPI_CALL
sgxv_GetPhysicalDeviceExternalBufferProperties(VkPhysicalDevice physicalDevice,
                                               const VkPhysicalDeviceExternalBufferInfo *info,
                                               VkExternalBufferProperties *props)
{
   props->externalMemoryProperties =
      (info->handleType & fd_handles) ? fd_memory(fd_handles)
                                      : (VkExternalMemoryProperties){
                                           .compatibleHandleTypes = info->handleType };
}

/* What CreateImage makes: 1D images as 2D ones of a row (their shaders' 1D sampling lowered
 * to 2D, sgxv_shader.c), 2D, cube-compatible and 3D ones, at the GL driver's sizes (2048, 12
 * levels, 256 layers); multisampled ones 2D attachments alone; transfer usage where the format
 * has the transfer features */
VKAPI_ATTR VkResult VKAPI_CALL
sgxv_GetPhysicalDeviceImageFormatProperties2(VkPhysicalDevice physicalDevice,
                                             const VkPhysicalDeviceImageFormatInfo2 *info,
                                             VkImageFormatProperties2 *props)
{
   const VkFormatFeatureFlags2 features = sgxv_format_features(info->format, info->tiling);
   const VkImageCreateFlags known = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT |
                                    VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
   VkImageFormatProperties *p = &props->imageFormatProperties;
   const VkPhysicalDeviceExternalImageFormatInfo *ext =
      vk_find_struct_const(info->pNext, PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO);
   VkExternalImageFormatProperties *ext_props =
      vk_find_struct(props->pNext, EXTERNAL_IMAGE_FORMAT_PROPERTIES);
   VkSamplerYcbcrConversionImageFormatProperties *ycbcr_props =
      vk_find_struct(props->pNext, SAMPLER_YCBCR_CONVERSION_IMAGE_FORMAT_PROPERTIES);
   const unsigned planes = vk_format_get_plane_count(info->format);
   VkFormatFeatureFlags2 need = 0;

   memset(p, 0, sizeof(*p));
   if (ext && ext->handleType) {
      if (ext->handleType != VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT)
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
      if (ext_props)
         ext_props->externalMemoryProperties =
            fd_memory(VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT);
   }
   if (info->usage & VK_IMAGE_USAGE_SAMPLED_BIT)
      need |= VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT;
   if (info->usage & VK_IMAGE_USAGE_STORAGE_BIT)
      need |= VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT;
   if (info->usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)
      need |= VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT;
   if (info->usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)
      need |= VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT;
   if (info->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT)
      need |= VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT;
   if (info->usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT)
      need |= VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT;
   if (!features || (features & need) != need || (info->flags & ~known) ||
       (planes > 1 && (info->type != VK_IMAGE_TYPE_2D ||
                       (info->flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT))) ||
       (vk_format_is_compressed(info->format) && info->type != VK_IMAGE_TYPE_2D) ||
       ((info->flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) && info->type != VK_IMAGE_TYPE_2D) ||
       (info->tiling == VK_IMAGE_TILING_LINEAR && info->type != VK_IMAGE_TYPE_2D))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   switch (info->type) {
   case VK_IMAGE_TYPE_1D:
      p->maxExtent = (VkExtent3D){ 2048, 1, 1 };
      break;
   case VK_IMAGE_TYPE_2D:
      p->maxExtent = (VkExtent3D){ 2048, 2048, 1 };
      break;
   default:
      p->maxExtent = (VkExtent3D){ 2048, 2048, 2048 };
      break;
   }
   /* multi-planar images: one level and layer, as the spec allows */
   p->maxMipLevels = planes > 1 ? 1 : 12;
   p->maxArrayLayers = info->type == VK_IMAGE_TYPE_3D || planes > 1 ? 1 :
                       info->tiling == VK_IMAGE_TILING_LINEAR ? 1 : 256;
   /* a combined image sampler is one descriptor, its view's planes and all */
   if (ycbcr_props)
      ycbcr_props->combinedImageSamplerDescriptorCount = 1;
   p->sampleCounts = VK_SAMPLE_COUNT_1_BIT;
   if (info->type == VK_IMAGE_TYPE_2D && info->tiling == VK_IMAGE_TILING_OPTIMAL &&
       !(info->flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) &&
       !(info->usage & VK_IMAGE_USAGE_STORAGE_BIT) &&
       (features & (VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT |
                    VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT)))
      p->sampleCounts |= VK_SAMPLE_COUNT_4_BIT;
   p->maxResourceSize = UINT32_MAX;
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
sgxv_GetPhysicalDeviceSparseImageFormatProperties2(
   VkPhysicalDevice physicalDevice, const VkPhysicalDeviceSparseImageFormatInfo2 *pFormatInfo,
   uint32_t *pPropertyCount, VkSparseImageFormatProperties2 *pProperties)
{
   *pPropertyCount = 0;
}
