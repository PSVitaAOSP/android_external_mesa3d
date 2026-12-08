/*
 * Copyright © 2026 Willi Ye
 * SPDX-License-Identifier: MIT
 *
 * The formats sgxv takes: what the GL driver samples, draws to, stores and fetches
 * (psp2sgx_is_format_supported), images laid out as its own (linear rows whatever the
 * tiling, cubes twiddled: a linear image takes what an optimal one does but depth), copies
 * on the 2D unit (texels of 1, 2 and 4 bytes, and of 8 and 12 as their words; ETC2 and EAC
 * blocks to the GL driver's shadow it decodes; depth rows as the ISP stores them, a packed
 * D24S8's through programs), and 16-byte texels, two planes in the GL driver, by a program
 * between buffers and images (sgxv_execute.c copy16, a cube's faces as layers), plane by plane
 * on the 2D unit between images.
 * Multi-planar Y'CbCr formats are their planes' formats (sgxv_device.c).
 */
#include "util/format/u_format.h"
#include "vk_format.h"

#include "psp2sgx_etc2.h"
#include "psp2sgx_ptla.h"
#include "psp2sgx_resource.h"
#include "psp2sgx_screen.h"
#include "sgxv_private.h"

static bool
supported(enum pipe_format pf, enum pipe_texture_target target, unsigned bind)
{
   return psp2sgx_is_format_supported(NULL, pf, target, 0, 0, bind);
}

/* A multi-planar format: each plane a resource of its own format, sampled, filtered and
 * copied as one, the conversion the program's (sgxv_shader.c). Chroma either cosited or
 * between luma samples, filtered as the sampler filters (no separate or explicit
 * reconstruction); no disjoint planes */
static VkFormatFeatureFlags2
ycbcr_features(const struct vk_format_ycbcr_info *ycbcr, VkImageTiling tiling)
{
   const VkFormatFeatureFlags2 need = VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT |
                                      VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
                                      VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT |
                                      VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT;

   if (ycbcr->n_planes == 1)
      return 0;
   for (unsigned p = 0; p < ycbcr->n_planes; p++)
      if ((sgxv_format_features(ycbcr->planes[p].format, tiling) & need) != need)
         return 0;
   return need | VK_FORMAT_FEATURE_2_MIDPOINT_CHROMA_SAMPLES_BIT |
          VK_FORMAT_FEATURE_2_COSITED_CHROMA_SAMPLES_BIT |
          VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_YCBCR_CONVERSION_LINEAR_FILTER_BIT;
}

VkFormatFeatureFlags2
sgxv_format_features(VkFormat format, VkImageTiling tiling)
{
   const enum pipe_format pf = vk_format_to_pipe_format(format);
   const struct vk_format_ycbcr_info *ycbcr = vk_format_get_ycbcr_info(format);
   const struct util_format_description *desc;
   VkFormatFeatureFlags2 f = 0;
   bool depth, integer;
   unsigned bytes;

   if (ycbcr)
      return ycbcr_features(ycbcr, tiling);
   if (pf == PIPE_FORMAT_NONE)
      return 0;
   desc = util_format_description(pf);
   depth = util_format_is_depth_or_stencil(pf);
   integer = util_format_is_pure_integer(pf);
   bytes = util_format_get_blocksize(pf);
   if (depth) {
      /* depth images are optimal: the ISP's load and store layout; copies of its rows, a
       * packed D24S8's stencil and depth uploads by programs (sgxv_execute.c
       * copy_buffer_depth) */
      if (tiling == VK_IMAGE_TILING_OPTIMAL &&
          supported(pf, PIPE_TEXTURE_2D, PIPE_BIND_DEPTH_STENCIL))
         f |= VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT;
      if (tiling == VK_IMAGE_TILING_OPTIMAL && util_format_has_depth(desc) &&
          supported(pf, PIPE_TEXTURE_2D, PIPE_BIND_SAMPLER_VIEW))
         f |= VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT |
              VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT;
      if (f)
         f |= VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT | VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT;
      /* blits of depth alone: u_blitter's program writes the depth */
      if ((f & VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT) &&
          (f & VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT) && !util_format_has_stencil(desc))
         f |= VK_FORMAT_FEATURE_2_BLIT_SRC_BIT | VK_FORMAT_FEATURE_2_BLIT_DST_BIT;
      return f;
   }
   /* the texture unit filters no 32-bit floats (the SGX hardware notes) */
   if (supported(pf, PIPE_TEXTURE_2D, PIPE_BIND_SAMPLER_VIEW)) {
      f |= VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_2_BLIT_SRC_BIT;
      if (!integer && !(desc->channel[0].type == UTIL_FORMAT_TYPE_FLOAT &&
                        desc->channel[0].size == 32))
         f |= VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
   }
   if (supported(pf, PIPE_TEXTURE_2D, PIPE_BIND_RENDER_TARGET)) {
      f |= VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_2_BLIT_DST_BIT;
      if (!integer)
         f |= VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BLEND_BIT;
   }
   /* one-word images' atomics: the texel's word as a global atomic's (sgx_nir.c) */
   if (supported(pf, PIPE_TEXTURE_2D, PIPE_BIND_SHADER_IMAGE))
      f |= VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT |
           (pf == PIPE_FORMAT_R32_UINT || pf == PIPE_FORMAT_R32_SINT ?
            VK_FORMAT_FEATURE_2_STORAGE_IMAGE_ATOMIC_BIT : 0);
   if (f && (util_format_is_compressed(pf) ? (psp2sgx_etc2_kind(pf) >= 0 || psp2sgx_pvrtc(pf)) :
             bytes <= 4 ? psp2sgx_ptla_copies(bytes) : bytes % 4 == 0 && bytes <= 16))
      f |= VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT | VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT;
   return f;
}

VkFormatFeatureFlags2
sgxv_buffer_format_features(VkFormat format)
{
   const enum pipe_format pf = vk_format_to_pipe_format(format);
   VkFormatFeatureFlags2 f = 0;

   if (pf == PIPE_FORMAT_NONE)
      return 0;
   /* what GL reads, and the 8- and 16-bit channels GL leaves to u_vbuf the program reads */
   if (supported(pf, PIPE_BUFFER, PIPE_BIND_VERTEX_BUFFER) || psp2sgx_vertex_unpacked(pf))
      f |= VK_FORMAT_FEATURE_2_VERTEX_BUFFER_BIT;
   if (supported(pf, PIPE_BUFFER, PIPE_BIND_SAMPLER_VIEW))
      f |= VK_FORMAT_FEATURE_2_UNIFORM_TEXEL_BUFFER_BIT;
   if (supported(pf, PIPE_BUFFER, PIPE_BIND_SHADER_IMAGE))
      f |= VK_FORMAT_FEATURE_2_STORAGE_TEXEL_BUFFER_BIT |
           (pf == PIPE_FORMAT_R32_UINT || pf == PIPE_FORMAT_R32_SINT ?
            VK_FORMAT_FEATURE_2_STORAGE_TEXEL_BUFFER_ATOMIC_BIT : 0);
   return f;
}
