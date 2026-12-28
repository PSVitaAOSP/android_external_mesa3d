/*
 * Copyright © 2026 Willi Ye
 * SPDX-License-Identifier: MIT
 *
 * A command buffer's commands replayed on the queue's context (the device lock held): the
 * GL driver's state set from the Vulkan state, its draws and clears. A command with no path
 * yet fails the submit, the log naming it.
 */
#include <string.h>
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

#include "util/u_inlines.h"
#include "util/u_math.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/box.h"
#include "util/log.h"
#include "util/u_sampler.h"
#include "util/format/u_format.h"
#include "vk_cmd_queue.h"
#include "vk_descriptor_update_template.h"
#include "vk_format.h"
#include "vk_pipeline_layout.h"

#include "psp2sgx_bo.h"
#include "psp2sgx_context.h"
#include "psp2sgx_job.h"
#include "psp2sgx_ptla.h"
#include "psp2sgx_resource.h"
#include "psp2sgx_screen.h"
#include "sgx_compiler.h"
#include "sgxv_private.h"

struct bound_set {
   struct sgxv_descriptor_set *set;
   uint32_t dynamic_offsets[SGXV_MAX_DYNAMIC_BUFFERS];
};

/* the descriptor sets of each bind point */
enum bind_point {
   BIND_GRAPHICS,
   BIND_COMPUTE,
   BIND_POINTS,
};

struct exec {
   struct sgxv_device *dev;
   struct pipe_context *pctx;
   struct sgxv_pipeline *pipeline;
   struct sgxv_pipeline *compute;
   enum mesa_prim prim;

   struct bound_set sets[BIND_POINTS][SGXV_MAX_SETS];
   /* Per-set push descriptor cache (VK_KHR_push_descriptor), avoiding UAF when
    * pushing multiple set indices with different layouts on one bind point. */
   struct sgxv_descriptor_set *push_set[BIND_POINTS][SGXV_MAX_SETS];
   uint8_t push[SGXV_PUSH_CONSTANTS];
   struct {
      struct sgxv_buffer *buffer;
      VkDeviceSize offset;
   } vb[SGXV_MAX_VERTEX_BUFFERS];
   unsigned num_vb;
   struct {
      struct sgxv_buffer *buffer;
      VkDeviceSize offset;
      VkIndexType type;
   } ib;

   /* the dynamic state, and the pipeline's static values of it at its bind */
   VkViewport viewport;
   VkRect2D scissor;
   float line_width;
   struct {
      float constant, clamp, slope;
   } depth_bias;
   float blend_constants[4];
   struct {
      uint8_t compare_mask, write_mask, reference;
   } stencil[2];

   /* the state objects made from both, current */
   void *rast, *dsa;
   unsigned last_rast_idx, last_dsa_idx;
   bool dirty_pipeline, dirty_compute, dirty_rast, dirty_dsa, dirty_viewport, dirty_vb,
        dirty_blend_color, dirty_stencil_ref, dirty_push;
   uint8_t dirty_sets[BIND_POINTS];
   unsigned bound_samplers[MESA_SHADER_STAGES];
   unsigned bound_ssbos[MESA_SHADER_STAGES];
   unsigned bound_images[MESA_SHADER_STAGES];
   struct sgxv_buffer *bound_ubo[BIND_POINTS][SGX_MAX_UBOS];
   unsigned bound_ubo_count[BIND_POINTS];
   unsigned max_ubo_slot;
   struct sgxv_buffer *bound_ssbo[BIND_POINTS][SGX_MAX_SSBOS];
   unsigned bound_ssbo_count[BIND_POINTS];
   struct sgxv_buffer *bound_img_buf[BIND_POINTS][SGX_MAX_IMAGES];
   unsigned bound_img_buf_count[BIND_POINTS];

   struct pipe_framebuffer_state fb;
   bool has_depth, has_stencil;
   const VkRenderingInfo *rendering;    /* the render pass begun, until its end */
};

/* What a replay cannot do yet: the submit fails (the device is lost), its reason logged */
static VkResult
unsupported(const char *what)
{
   mesa_loge("sgxv: %s: not implemented yet", what);
   return vk_errorf(NULL, VK_ERROR_FEATURE_NOT_PRESENT, "%s: not implemented yet", what);
}

static VkResult
not_implemented(const struct vk_cmd_queue_entry *e)
{
   mesa_loge("sgxv: vkCmd%s: not implemented yet", vk_cmd_queue_type_names[e->type]);
   return vk_errorf(NULL, VK_ERROR_FEATURE_NOT_PRESENT, "vkCmd%s: not implemented yet",
                    vk_cmd_queue_type_names[e->type]);
}

static enum mesa_prim
topology(VkPrimitiveTopology t)
{
   static const enum mesa_prim prims[] = {
      [VK_PRIMITIVE_TOPOLOGY_POINT_LIST] = MESA_PRIM_POINTS,
      [VK_PRIMITIVE_TOPOLOGY_LINE_LIST] = MESA_PRIM_LINES,
      [VK_PRIMITIVE_TOPOLOGY_LINE_STRIP] = MESA_PRIM_LINE_STRIP,
      [VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST] = MESA_PRIM_TRIANGLES,
      [VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP] = MESA_PRIM_TRIANGLE_STRIP,
      [VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN] = MESA_PRIM_TRIANGLE_FAN,
      [VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY] = MESA_PRIM_LINES_ADJACENCY,
      [VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY] = MESA_PRIM_LINE_STRIP_ADJACENCY,
      [VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY] = MESA_PRIM_TRIANGLES_ADJACENCY,
      [VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY] = MESA_PRIM_TRIANGLE_STRIP_ADJACENCY,
      [VK_PRIMITIVE_TOPOLOGY_PATCH_LIST] = MESA_PRIM_PATCHES,
   };

   assert(t < ARRAY_SIZE(prims));
   return prims[t];
}

static unsigned
stencil_op(uint8_t op)
{
   switch (op) {
   case VK_STENCIL_OP_KEEP: return PIPE_STENCIL_OP_KEEP;
   case VK_STENCIL_OP_ZERO: return PIPE_STENCIL_OP_ZERO;
   case VK_STENCIL_OP_REPLACE: return PIPE_STENCIL_OP_REPLACE;
   case VK_STENCIL_OP_INCREMENT_AND_CLAMP: return PIPE_STENCIL_OP_INCR;
   case VK_STENCIL_OP_DECREMENT_AND_CLAMP: return PIPE_STENCIL_OP_DECR;
   case VK_STENCIL_OP_INVERT: return PIPE_STENCIL_OP_INVERT;
   case VK_STENCIL_OP_INCREMENT_AND_WRAP: return PIPE_STENCIL_OP_INCR_WRAP;
   case VK_STENCIL_OP_DECREMENT_AND_WRAP: return PIPE_STENCIL_OP_DECR_WRAP;
   default: UNREACHABLE("stencil op");
   }
}

static unsigned
wrap(VkSamplerAddressMode m)
{
   switch (m) {
   case VK_SAMPLER_ADDRESS_MODE_REPEAT: return PIPE_TEX_WRAP_REPEAT;
   case VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT: return PIPE_TEX_WRAP_MIRROR_REPEAT;
   case VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE: return PIPE_TEX_WRAP_CLAMP_TO_EDGE;
   case VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER: return PIPE_TEX_WRAP_CLAMP_TO_BORDER;
   case VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE: return PIPE_TEX_WRAP_MIRROR_CLAMP_TO_EDGE;
   default: UNREACHABLE("address mode");
   }
}

static unsigned
swizzle(VkComponentSwizzle s)
{
   switch (s) {
   case VK_COMPONENT_SWIZZLE_ZERO: return PIPE_SWIZZLE_0;
   case VK_COMPONENT_SWIZZLE_ONE: return PIPE_SWIZZLE_1;
   case VK_COMPONENT_SWIZZLE_R: return PIPE_SWIZZLE_X;
   case VK_COMPONENT_SWIZZLE_G: return PIPE_SWIZZLE_Y;
   case VK_COMPONENT_SWIZZLE_B: return PIPE_SWIZZLE_Z;
   case VK_COMPONENT_SWIZZLE_A: return PIPE_SWIZZLE_W;
   default: UNREACHABLE("swizzle");
   }
}

static struct sgxv_image *
view_image(const struct sgxv_image_view *view)
{
   return container_of(view->vk.image, struct sgxv_image, vk);
}

/* The plane a view names (a multi-planar view: the first) */
static struct sgxv_image_plane *
view_plane(const struct sgxv_image_view *view)
{
   return sgxv_image_plane(view_image(view), view->vk.aspects);
}

/* A view's target on the GL driver's resources (1D ones are 2D) */
static enum pipe_texture_target
view_target(VkImageViewType type)
{
   switch (type) {
   case VK_IMAGE_VIEW_TYPE_CUBE:
      return PIPE_TEXTURE_CUBE;
   case VK_IMAGE_VIEW_TYPE_CUBE_ARRAY:
      return PIPE_TEXTURE_CUBE_ARRAY;
   case VK_IMAGE_VIEW_TYPE_3D:
      return PIPE_TEXTURE_3D;
   case VK_IMAGE_VIEW_TYPE_1D_ARRAY:
   case VK_IMAGE_VIEW_TYPE_2D_ARRAY:
      return PIPE_TEXTURE_2D_ARRAY;
   default:
      return PIPE_TEXTURE_2D;
   }
}

/* A view's sampler view; a multi-planar view's plane's, the plane's resource in its own
 * format (a shader's Y'CbCr conversion samples each, sgxv_shader.c) */
static struct pipe_sampler_view *
sampler_view(struct exec *x, struct sgxv_image_view *view, unsigned plane)
{
   const bool planar = vk_format_get_plane_count(view->vk.view_format) > 1;
   struct pipe_resource *res = planar ? view_image(view)->planes[plane].res :
                                        view_plane(view)->res;
   enum pipe_format format = planar ? res->format :
                                      vk_format_to_pipe_format(view->vk.view_format);
   struct pipe_sampler_view templ;

   assert(planar || plane == 0);
   if (view->sampler_view[plane])
      return view->sampler_view[plane];
   /* a depth-stencil image's stencil aspect (S8_UINT) as the GL driver samples a buffer's
    * stencil: X24S8_UINT, X32_S8X24_UINT (psp2sgx_formats.c) */
   if (format == PIPE_FORMAT_S8_UINT && util_format_is_depth_and_stencil(res->format))
      format = util_format_stencil_only(res->format);
   u_sampler_view_default_template(&templ, res, format);
   templ.target = view_target(view->vk.view_type);
   templ.u.tex.first_level = view->vk.base_mip_level;
   templ.u.tex.last_level = view->vk.base_mip_level + view->vk.level_count - 1;
   templ.u.tex.first_layer = view->vk.base_array_layer;
   templ.u.tex.last_layer = view->vk.base_array_layer + view->vk.layer_count - 1;
   templ.swizzle_r = swizzle(view->vk.swizzle.r);
   templ.swizzle_g = swizzle(view->vk.swizzle.g);
   templ.swizzle_b = swizzle(view->vk.swizzle.b);
   templ.swizzle_a = swizzle(view->vk.swizzle.a);
   view->sampler_view[plane] = x->pctx->create_sampler_view(x->pctx, res, &templ);
   return view->sampler_view[plane];
}

/* A uniform texel buffer: the GL driver's buffer texture, which programs load from memory */
static struct pipe_sampler_view *
buffer_sampler_view(struct exec *x, struct sgxv_buffer_view *view)
{
   const struct sgxv_buffer *buf = container_of(view->vk.buffer, struct sgxv_buffer, vk);
   struct pipe_sampler_view templ;

   if (view->sampler_view)
      return view->sampler_view;
   memset(&templ, 0, sizeof(templ));
   templ.target = PIPE_BUFFER;
   templ.format = vk_format_to_pipe_format(view->vk.format);
   templ.u.buf.offset = (unsigned)(buf->offset + view->vk.offset);
   templ.u.buf.size = (unsigned)view->vk.range;
   templ.swizzle_r = PIPE_SWIZZLE_X;
   templ.swizzle_g = PIPE_SWIZZLE_Y;
   templ.swizzle_b = PIPE_SWIZZLE_Z;
   templ.swizzle_a = PIPE_SWIZZLE_W;
   view->sampler_view = x->pctx->create_sampler_view(x->pctx, buf->mem->buffer, &templ);
   return view->sampler_view;
}

static void *
sampler_state(struct exec *x, struct sgxv_sampler *sampler)
{
   const VkSamplerCreateInfo *i = &sampler->info;
   struct pipe_sampler_state ss = {
      .wrap_s = wrap(i->addressModeU),
      .wrap_t = wrap(i->addressModeV),
      .wrap_r = wrap(i->addressModeW),
      .min_img_filter = i->minFilter == VK_FILTER_LINEAR ? PIPE_TEX_FILTER_LINEAR
                                                         : PIPE_TEX_FILTER_NEAREST,
      .mag_img_filter = i->magFilter == VK_FILTER_LINEAR ? PIPE_TEX_FILTER_LINEAR
                                                         : PIPE_TEX_FILTER_NEAREST,
      .min_mip_filter = i->mipmapMode == VK_SAMPLER_MIPMAP_MODE_LINEAR ?
                        PIPE_TEX_MIPFILTER_LINEAR : PIPE_TEX_MIPFILTER_NEAREST,
      .compare_mode = i->compareEnable ? PIPE_TEX_COMPARE_R_TO_TEXTURE : PIPE_TEX_COMPARE_NONE,
      /* VkCompareOp's NEVER .. ALWAYS are PIPE_FUNC_NEVER .. ALWAYS */
      .compare_func = i->compareOp,
      .unnormalized_coords = i->unnormalizedCoordinates,
      .seamless_cube_map = true,
      .border_color_is_integer = vk_border_color_is_int(i->borderColor),
      .lod_bias = i->mipLodBias,
      .min_lod = i->minLod,
      .max_lod = i->maxLod,
   };

   if (sampler->cso)
      return sampler->cso;
   memcpy(&ss.border_color, &sampler->vk.border_color_value, sizeof(ss.border_color));
   sampler->cso = x->pctx->create_sampler_state(x->pctx, &ss);
   return sampler->cso;
}

/* The pipeline's static values of the dynamic state */
static void
bind_pipeline(struct exec *x, struct sgxv_pipeline *pipeline)
{
   const struct vk_graphics_pipeline_state *s = &pipeline->state;
   const bool same = x->pipeline == pipeline;
   bool dirty_vp = !same, dirty_rast = !same, dirty_dsa = !same;
   bool dirty_bc = !same, dirty_sref = !same;

#define STATIC(state) !BITSET_TEST(s->dynamic, MESA_VK_DYNAMIC_##state)
   if (s->vp) {
      if (STATIC(VP_VIEWPORTS) && s->vp->viewport_count) {
         if (memcmp(&x->viewport, &s->vp->viewports[0], sizeof(x->viewport)) != 0) {
            x->viewport = s->vp->viewports[0];
            dirty_vp = true;
         }
      }
      if (STATIC(VP_SCISSORS) && s->vp->scissor_count) {
         if (memcmp(&x->scissor, &s->vp->scissors[0], sizeof(x->scissor)) != 0) {
            x->scissor = s->vp->scissors[0];
            dirty_vp = true;
         }
      }
   } else {
      /* no viewport state under a static rasterizer discard, but the vertex stages run: a
       * zero viewport and scissor stopped the TA */
      const VkViewport vp = { .width = 1.0f, .height = 1.0f, .maxDepth = 1.0f };
      const VkRect2D sc = { .extent = { 1, 1 } };
      if (memcmp(&x->viewport, &vp, sizeof(vp)) != 0) {
         x->viewport = vp;
         dirty_vp = true;
      }
      if (memcmp(&x->scissor, &sc, sizeof(sc)) != 0) {
         x->scissor = sc;
         dirty_vp = true;
      }
   }
   if (STATIC(RS_LINE_WIDTH)) {
      if (memcmp(&x->line_width, &s->rs->line.width, sizeof(x->line_width)) != 0) {
         x->line_width = s->rs->line.width;
         dirty_rast = true;
      }
   }
   if (STATIC(RS_DEPTH_BIAS_FACTORS)) {
      const float c = s->rs->depth_bias.constant_factor;
      const float cl = s->rs->depth_bias.clamp;
      const float sl = s->rs->depth_bias.slope_factor;
      if (memcmp(&x->depth_bias.constant, &c, sizeof(c)) != 0 ||
          memcmp(&x->depth_bias.clamp, &cl, sizeof(cl)) != 0 ||
          memcmp(&x->depth_bias.slope, &sl, sizeof(sl)) != 0) {
         x->depth_bias.constant = c;
         x->depth_bias.clamp = cl;
         x->depth_bias.slope = sl;
         dirty_rast = true;
      }
   }
   if (STATIC(CB_BLEND_CONSTANTS) && s->cb) {
      if (memcmp(x->blend_constants, s->cb->blend_constants, sizeof(x->blend_constants)) != 0) {
         memcpy(x->blend_constants, s->cb->blend_constants, sizeof(x->blend_constants));
         dirty_bc = true;
      }
   }
   if (s->ds) {
      if (STATIC(DS_STENCIL_COMPARE_MASK)) {
         const uint8_t f = (uint8_t)s->ds->stencil.front.compare_mask;
         const uint8_t b = (uint8_t)s->ds->stencil.back.compare_mask;
         if (x->stencil[0].compare_mask != f || x->stencil[1].compare_mask != b) {
            x->stencil[0].compare_mask = f;
            x->stencil[1].compare_mask = b;
            dirty_dsa = true;
         }
      }
      if (STATIC(DS_STENCIL_WRITE_MASK)) {
         const uint8_t f = (uint8_t)s->ds->stencil.front.write_mask;
         const uint8_t b = (uint8_t)s->ds->stencil.back.write_mask;
         if (x->stencil[0].write_mask != f || x->stencil[1].write_mask != b) {
            x->stencil[0].write_mask = f;
            x->stencil[1].write_mask = b;
            dirty_dsa = true;
         }
      }
      if (STATIC(DS_STENCIL_REFERENCE)) {
         const uint8_t f = (uint8_t)s->ds->stencil.front.reference;
         const uint8_t b = (uint8_t)s->ds->stencil.back.reference;
         if (x->stencil[0].reference != f || x->stencil[1].reference != b) {
            x->stencil[0].reference = f;
            x->stencil[1].reference = b;
            dirty_sref = true;
         }
      }
   }
#undef STATIC
   if (dirty_vp)
      x->dirty_viewport = true;
   if (dirty_rast)
      x->dirty_rast = true;
   if (dirty_dsa)
      x->dirty_dsa = true;
   if (dirty_bc)
      x->dirty_blend_color = true;
   if (dirty_sref)
      x->dirty_stencil_ref = true;
   if (same)
      return;
   x->pipeline = pipeline;
   x->prim = topology(s->ia->primitive_topology);
   x->dirty_pipeline = true;
   x->dirty_vb = true;
   x->dirty_sets[BIND_GRAPHICS] = 0xff;
}

static inline uint32_t
sgxv_cso_hash(const void *data, size_t size)
{
   const uint32_t *w = (const uint32_t *)data;
   const uint8_t *b;
   uint32_t h = 2166136261u;
   size_t n = size / 4;

   for (size_t i = 0; i < n; i++) {
      h ^= w[i];
      h *= 16777619u;
   }
   b = (const uint8_t *)(w + n);
   for (size_t i = 0; i < (size & 3); i++) {
      h ^= b[i];
      h *= 16777619u;
   }
   return h ^ (h >> 16);
}

static void
replace_rast(struct exec *x)
{
   const struct vk_rasterization_state *rs = x->pipeline->state.rs;
   const VkSampleCountFlagBits samples = x->pipeline->state.ms ?
                                         x->pipeline->state.ms->rasterization_samples : 1;
   const unsigned fill = rs->polygon_mode == VK_POLYGON_MODE_LINE ? PIPE_POLYGON_MODE_LINE :
                         rs->polygon_mode == VK_POLYGON_MODE_POINT ? PIPE_POLYGON_MODE_POINT :
                         PIPE_POLYGON_MODE_FILL;
   struct pipe_rasterizer_state r = {
      .front_ccw = rs->front_face == VK_FRONT_FACE_COUNTER_CLOCKWISE,
      .cull_face = ((rs->cull_mode & VK_CULL_MODE_FRONT_BIT) ? PIPE_FACE_FRONT : 0) |
                   ((rs->cull_mode & VK_CULL_MODE_BACK_BIT) ? PIPE_FACE_BACK : 0),
      .fill_front = fill,
      .fill_back = fill,
      .scissor = true,
      /* pixel centres at halves, the top-left rule in rows going down (no bottom edge
       * rule), the first vertex provoking */
      .half_pixel_center = true,
      .flatshade_first = true,
      .rasterizer_discard = rs->rasterizer_discard_enable,
      .depth_clamp = rs->depth_clamp_enable,
      .depth_clip_near = !rs->depth_clamp_enable,
      .depth_clip_far = !rs->depth_clamp_enable,
      .multisample = samples > 1,
      .point_size_per_vertex = true,
      .point_quad_rasterization = true,
      .sprite_coord_mode = PIPE_SPRITE_COORD_UPPER_LEFT,
      .line_width = x->line_width,
      .point_size = 1.0f,
      .offset_tri = rs->depth_bias.enable,
      .offset_line = rs->depth_bias.enable,
      .offset_point = rs->depth_bias.enable,
      .offset_units = x->depth_bias.constant,
      .offset_clamp = x->depth_bias.clamp,
      .offset_scale = x->depth_bias.slope,
   };
   struct sgxv_device *dev = x->dev;
   void *cso = NULL;

   assert(rs->polygon_mode <= VK_POLYGON_MODE_POINT);
   if (dev->rast_cache[x->last_rast_idx].cso &&
       memcmp(&dev->rast_cache[x->last_rast_idx].state, &r, sizeof(r)) == 0) {
      cso = dev->rast_cache[x->last_rast_idx].cso;
   } else {
      const unsigned bucket = sgxv_cso_hash(&r, sizeof(r)) & (SGXV_CSO_HASH_SIZE - 1);
      const unsigned hslot = dev->rast_hash[bucket];
      if (hslot && dev->rast_cache[hslot - 1].cso &&
          memcmp(&dev->rast_cache[hslot - 1].state, &r, sizeof(r)) == 0) {
         cso = dev->rast_cache[hslot - 1].cso;
         x->last_rast_idx = hslot - 1;
      } else {
         for (unsigned i = 0; i < SGXV_CSO_CACHE_SIZE; i++) {
            if (dev->rast_cache[i].cso &&
                memcmp(&dev->rast_cache[i].state, &r, sizeof(r)) == 0) {
               cso = dev->rast_cache[i].cso;
               x->last_rast_idx = i;
               dev->rast_hash[bucket] = (uint8_t)(i + 1);
               break;
            }
         }
      }
      if (!cso) {
         unsigned slot = dev->rast_cache_next++ % SGXV_CSO_CACHE_SIZE;
         if (dev->rast_cache[slot].cso) {
            if (x->rast == dev->rast_cache[slot].cso)
               x->pctx->bind_rasterizer_state(x->pctx, NULL);
            x->pctx->delete_rasterizer_state(x->pctx, dev->rast_cache[slot].cso);
         }
         cso = x->pctx->create_rasterizer_state(x->pctx, &r);
         dev->rast_cache[slot].state = r;
         dev->rast_cache[slot].cso = cso;
         dev->rast_hash[bucket] = (uint8_t)(slot + 1);
         x->last_rast_idx = slot;
      }
   }
   if (x->rast != cso) {
      x->rast = cso;
      x->pctx->bind_rasterizer_state(x->pctx, cso);
   }
}

static void
replace_dsa(struct exec *x)
{
   const struct vk_depth_stencil_state *ds = x->pipeline->state.ds;
   struct pipe_depth_stencil_alpha_state d = {0};
   struct sgxv_device *dev = x->dev;
   void *cso = NULL;

   /* a test without the attachment passes */
   if (ds && x->has_depth && ds->depth.test_enable) {
      d.depth_enabled = true;
      d.depth_writemask = ds->depth.write_enable;
      /* VkCompareOp's NEVER .. ALWAYS are PIPE_FUNC_NEVER .. ALWAYS */
      d.depth_func = ds->depth.compare_op;
   }
   if (ds && x->has_stencil && ds->stencil.test_enable) {
      const struct vk_stencil_test_face_state *f[2] = { &ds->stencil.front, &ds->stencil.back };

      for (unsigned i = 0; i < 2; i++) {
         d.stencil[i] = (struct pipe_stencil_state) {
            .enabled = true,
            .func = f[i]->op.compare,
            .fail_op = stencil_op(f[i]->op.fail),
            .zpass_op = stencil_op(f[i]->op.pass),
            .zfail_op = stencil_op(f[i]->op.depth_fail),
            .valuemask = x->stencil[i].compare_mask,
            .writemask = x->stencil[i].write_mask,
         };
      }
   }
   if (dev->dsa_cache[x->last_dsa_idx].cso &&
       memcmp(&dev->dsa_cache[x->last_dsa_idx].state, &d, sizeof(d)) == 0) {
      cso = dev->dsa_cache[x->last_dsa_idx].cso;
   } else {
      const unsigned bucket = sgxv_cso_hash(&d, sizeof(d)) & (SGXV_CSO_HASH_SIZE - 1);
      const unsigned hslot = dev->dsa_hash[bucket];
      if (hslot && dev->dsa_cache[hslot - 1].cso &&
          memcmp(&dev->dsa_cache[hslot - 1].state, &d, sizeof(d)) == 0) {
         cso = dev->dsa_cache[hslot - 1].cso;
         x->last_dsa_idx = hslot - 1;
      } else {
         for (unsigned i = 0; i < SGXV_CSO_CACHE_SIZE; i++) {
            if (dev->dsa_cache[i].cso &&
                memcmp(&dev->dsa_cache[i].state, &d, sizeof(d)) == 0) {
               cso = dev->dsa_cache[i].cso;
               x->last_dsa_idx = i;
               dev->dsa_hash[bucket] = (uint8_t)(i + 1);
               break;
            }
         }
      }
      if (!cso) {
         unsigned slot = dev->dsa_cache_next++ % SGXV_CSO_CACHE_SIZE;
         if (dev->dsa_cache[slot].cso) {
            if (x->dsa == dev->dsa_cache[slot].cso)
               x->pctx->bind_depth_stencil_alpha_state(x->pctx, NULL);
            x->pctx->delete_depth_stencil_alpha_state(x->pctx, dev->dsa_cache[slot].cso);
         }
         cso = x->pctx->create_depth_stencil_alpha_state(x->pctx, &d);
         dev->dsa_cache[slot].state = d;
         dev->dsa_cache[slot].cso = cso;
         dev->dsa_hash[bucket] = (uint8_t)(slot + 1);
         x->last_dsa_idx = slot;
      }
   }
   if (x->dsa != cso) {
      x->dsa = cso;
      x->pctx->bind_depth_stencil_alpha_state(x->pctx, cso);
   }
}

static const mesa_shader_stage compute_stage = MESA_SHADER_COMPUTE;

static void
image_view(struct pipe_image_view *iv, const struct sgxv_descriptor *d)
{
   if (d->type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER) {
      const struct sgxv_buffer *buf = container_of(d->buffer_view->vk.buffer, struct sgxv_buffer, vk);

      iv->resource = buf->mem->buffer;
      iv->format = vk_format_to_pipe_format(d->buffer_view->vk.format);
      iv->u.buf.offset = (unsigned)(buf->offset + d->buffer_view->vk.offset);
      iv->u.buf.size = (unsigned)d->buffer_view->vk.range;
   } else {
      const struct sgxv_image_view *v = d->image.view;

      iv->resource = view_plane(v)->res;
      iv->format = vk_format_to_pipe_format(v->vk.view_format);
      /* a 3D view's layers are its level's slices: the view's one layer is not its depth */
      const bool volume = v->vk.view_type == VK_IMAGE_VIEW_TYPE_3D;

      iv->u.tex.level = v->vk.base_mip_level;
      iv->u.tex.first_layer = volume ? v->vk.storage.z_slice_offset : v->vk.base_array_layer;
      iv->u.tex.last_layer = volume ? v->vk.storage.z_slice_offset + v->vk.storage.z_slice_count - 1
                                    : v->vk.base_array_layer + v->vk.layer_count - 1;
      iv->u.tex.single_layer_view = v->vk.view_type != VK_IMAGE_VIEW_TYPE_2D_ARRAY &&
                                    v->vk.view_type != VK_IMAGE_VIEW_TYPE_CUBE &&
                                    v->vk.view_type != VK_IMAGE_VIEW_TYPE_CUBE_ARRAY &&
                                    v->vk.view_type != VK_IMAGE_VIEW_TYPE_3D;
   }
   iv->access = iv->shader_access = PIPE_IMAGE_ACCESS_READ_WRITE;
}

/* The descriptor at a set's binding and array element, NULL with no set bound */
static const struct sgxv_descriptor *
descriptor(const struct exec *x, enum bind_point bp, unsigned set, unsigned binding,
           unsigned index)
{
   const struct sgxv_descriptor_set *ds = x->sets[bp][set].set;

   return ds ? &ds->descriptors[ds->layout->bindings[binding].first + index] : NULL;
}

/* A stage's texture units (struct sgxv_tex_units): the views and samplers of the descriptors
 * each pairs */
static VkResult
bind_textures(struct exec *x, enum bind_point bp, mesa_shader_stage stage,
              const struct sgxv_tex_units *u)
{
   struct pipe_sampler_view *views[SGX_MAX_SAMPLERS] = {0};
   void *samplers[SGX_MAX_SAMPLERS] = {0};

   for (unsigned k = 0; k < u->count; k++) {
      const struct sgxv_tex_unit *t = &u->unit[k];
      const struct sgxv_descriptor *d = descriptor(x, bp, t->set, t->binding, t->index);

      if (!d)
         continue;
      if (d->type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER) {
         if (d->buffer_view)
            views[k] = buffer_sampler_view(x, d->buffer_view);
      } else if (d->image.view) {
         views[k] = sampler_view(x, d->image.view, t->plane);
      }
      if (t->sampler) {
         const struct sgxv_descriptor *sd =
            descriptor(x, bp, t->sampler_set, t->sampler_binding, t->sampler_index);

         if (sd && sd->image.sampler)
            samplers[k] = sampler_state(x, sd->image.sampler);
      } else {
         /* a fetch or a size: no filtering, any state */
         if (!x->dev->fetch_sampler) {
            const struct pipe_sampler_state ss = {
               .wrap_s = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
               .wrap_t = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
               .wrap_r = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
               .min_img_filter = PIPE_TEX_FILTER_NEAREST,
               .mag_img_filter = PIPE_TEX_FILTER_NEAREST,
               .min_mip_filter = PIPE_TEX_MIPFILTER_NEAREST,
               .max_lod = 16.0f,
            };

            x->dev->fetch_sampler = x->pctx->create_sampler_state(x->pctx, &ss);
         }
         samplers[k] = x->dev->fetch_sampler;
      }
   }
   const unsigned prev = x->bound_samplers[stage];
   const unsigned unbind = prev > u->count ? prev - u->count : 0;
   const unsigned nsamplers = MAX2(u->count, prev);

   if (u->count || unbind)
      x->pctx->set_sampler_views(x->pctx, stage, 0, u->count, unbind, views);
   if (nsamplers)
      x->pctx->bind_sampler_states(x->pctx, stage, 0, nsamplers, samplers);
   x->bound_samplers[stage] = u->count;
   return VK_SUCCESS;
}

static void
mark_buffer_gpu_written(struct sgxv_buffer *buf)
{
   if (!buf)
      return;
   buf->gpu_written = true;
   if (buf->mem)
      buf->mem->busy_checked_seq = 0;
   if (buf->mem && buf->vk.size > 0) {
      const uint64_t start = buf->offset;
      const uint64_t end = buf->offset + buf->vk.size;
      if (buf->mem->gpu_write_end == 0) {
         buf->mem->gpu_write_start = start;
         buf->mem->gpu_write_end = end;
      } else {
         buf->mem->gpu_write_start = MIN2(buf->mem->gpu_write_start, start);
         buf->mem->gpu_write_end = MAX2(buf->mem->gpu_write_end, end);
      }
   }
}

static VkShaderStageFlagBits
sgxv_vk_stage(mesa_shader_stage s)
{
   switch (s) {
   case MESA_SHADER_VERTEX:    return VK_SHADER_STAGE_VERTEX_BIT;
   case MESA_SHADER_TESS_CTRL: return VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT;
   case MESA_SHADER_TESS_EVAL: return VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;
   case MESA_SHADER_GEOMETRY:  return VK_SHADER_STAGE_GEOMETRY_BIT;
   case MESA_SHADER_FRAGMENT:  return VK_SHADER_STAGE_FRAGMENT_BIT;
   case MESA_SHADER_COMPUTE:   return VK_SHADER_STAGE_COMPUTE_BIT;
   default:                    return 0;
   }
}

/* The bind point's descriptors at the GL driver's slots (sgxv_binding_slot), its stages' */
static VkResult
bind_descriptors(struct exec *x, enum bind_point bp)
{
   const struct sgxv_pipeline *pipeline = bp == BIND_COMPUTE ? x->compute : x->pipeline;
   const struct vk_pipeline_layout *layout = pipeline->layout;
   const mesa_shader_stage *stages = bp == BIND_COMPUTE ? &compute_stage : pipeline->stages;
   const unsigned num_stages = bp == BIND_COMPUTE ? 1 : pipeline->num_stages;
   unsigned slot[SGXV_SLOT_KINDS] = {0};
   struct pipe_shader_buffer ssbos[SGX_MAX_SSBOS] = {0};
   struct pipe_image_view images[SGX_MAX_IMAGES] = {0};
   const struct pipe_constant_buffer push = {
      .user_buffer = x->push,
      .buffer_size = SGXV_PUSH_CONSTANTS,
   };

   const uint8_t dirty = x->dirty_sets[bp];
   const bool full = (bp == BIND_COMPUTE) ? x->dirty_compute : x->dirty_pipeline;
   uint8_t dirty_kinds = full ? 0xffu : 0u;
   bool any_ssbo = false, any_image = false;

   if (full || x->dirty_push) {
      for (unsigned s = 0; s < num_stages; s++)
         x->pctx->set_constant_buffer(x->pctx, stages[s], 0, &push);
   }

   if (!full) {
      for (uint32_t set = 0; set < layout->set_count; set++) {
         if (!(dirty & (1u << set)) || !layout->set_layouts[set])
            continue;
         const struct sgxv_descriptor_set_layout *l =
            container_of(layout->set_layouts[set], struct sgxv_descriptor_set_layout, vk);
         dirty_kinds |= l->slot_kind_mask;
      }
   }

   const bool need_ssbo = (dirty_kinds & (1u << SGXV_SLOT_SSBO)) != 0;
   const bool need_image = (dirty_kinds & (1u << SGXV_SLOT_IMAGE)) != 0;
   const bool need_tex = (dirty_kinds & (1u << SGXV_SLOT_TEXTURE)) != 0;

   if (need_ssbo)
      memset(x->bound_ssbo[bp], 0, sizeof(x->bound_ssbo[bp]));
   if (need_image)
      memset(x->bound_img_buf[bp], 0, sizeof(x->bound_img_buf[bp]));

   for (uint32_t set = 0; set < layout->set_count; set++) {
      const struct sgxv_descriptor_set_layout *l = layout->set_layouts[set] ?
         container_of(layout->set_layouts[set], struct sgxv_descriptor_set_layout, vk) : NULL;
      const struct bound_set *bs = &x->sets[bp][set];
      const bool set_dirty = (dirty & (1u << set)) != 0;

      if (!l)
         continue;
      if (!set_dirty &&
          !(need_ssbo && (l->slot_kind_mask & (1u << SGXV_SLOT_SSBO))) &&
          !(need_image && (l->slot_kind_mask & (1u << SGXV_SLOT_IMAGE)))) {
         for (unsigned k = 0; k < SGXV_SLOT_KINDS; k++)
            slot[k] += l->slot_counts[k];
         continue;
      }

      for (uint32_t b = 0; b < l->binding_count; b++) {
         const struct sgxv_descriptor_set_binding_layout *bl = &l->bindings[b];
         if (!bl->count)
            continue;
         const enum sgxv_slot_kind kind = (enum sgxv_slot_kind)bl->slot_kind;
         const bool dynamic = bl->is_dynamic;

         if (kind == SGXV_SLOT_TEXTURE ||
             (kind == SGXV_SLOT_UBO && !set_dirty) ||
             (kind == SGXV_SLOT_SSBO && !need_ssbo) ||
             (kind == SGXV_SLOT_IMAGE && !need_image)) {
            slot[kind] += bl->count;
            continue;
         }

         if (!bs->set) {
            if (kind == SGXV_SLOT_UBO) {
               for (uint32_t i = 0; i < bl->count; i++) {
                  const unsigned at = slot[kind] + i;
                  if (at + 1 >= SGX_MAX_UBOS)
                     return vk_errorf(x->dev, VK_ERROR_OUT_OF_DEVICE_MEMORY, "UBO slot overflow");
                  x->bound_ubo[bp][at + 1] = NULL;
               }
            }
            slot[kind] += bl->count;
            continue;
         }

         for (uint32_t i = 0; i < bl->count; i++) {
            if (bl->first >= bs->set->layout->descriptor_count ||
                i >= bs->set->layout->descriptor_count - bl->first)
               return vk_errorf(x->dev, VK_ERROR_UNKNOWN, "descriptor index out of range");
            const struct sgxv_descriptor *d = &bs->set->descriptors[bl->first + i];
            const unsigned at = slot[kind] + i;

            switch (kind) {
            case SGXV_SLOT_UBO: {
               struct pipe_constant_buffer cb = {0};

               if (at + 1 >= SGX_MAX_UBOS)
                  return vk_errorf(x->dev, VK_ERROR_OUT_OF_DEVICE_MEMORY, "UBO slot overflow");
               x->bound_ubo[bp][at + 1] = d->buffer.buffer;
               if (!d->buffer.buffer)
                  break;
               uint64_t rel_off = d->buffer.offset;
               if (dynamic && bl->dynamic_first + i < SGXV_MAX_DYNAMIC_BUFFERS)
                  rel_off += bs->dynamic_offsets[bl->dynamic_first + i];
               const uint64_t buf_size = d->buffer.buffer->vk.size;
               const uint64_t clamped_off = MIN2(rel_off, buf_size);
               const uint64_t clamped_size = MIN2(d->buffer.range, buf_size - clamped_off);
               cb.buffer = d->buffer.buffer->mem->buffer;
               cb.buffer_offset = (uint32_t)(d->buffer.buffer->offset + clamped_off);
               cb.buffer_size = (uint32_t)clamped_size;
               for (unsigned s = 0; s < num_stages; s++) {
                  if (bl->stages & sgxv_vk_stage(stages[s]))
                     x->pctx->set_constant_buffer(x->pctx, stages[s], at + 1, &cb);
               }
               break;
            }
            case SGXV_SLOT_SSBO:
               if (at >= SGX_MAX_SSBOS)
                  return vk_errorf(x->dev, VK_ERROR_OUT_OF_DEVICE_MEMORY, "SSBO slot overflow");
               x->bound_ssbo[bp][at] = d->buffer.buffer;
               if (!d->buffer.buffer)
                  break;
               any_ssbo = true;
               mark_buffer_gpu_written(d->buffer.buffer);
               {
                  uint64_t rel_off = d->buffer.offset;
                  if (dynamic && bl->dynamic_first + i < SGXV_MAX_DYNAMIC_BUFFERS)
                     rel_off += bs->dynamic_offsets[bl->dynamic_first + i];
                  const uint64_t buf_size = d->buffer.buffer->vk.size;
                  const uint64_t clamped_off = MIN2(rel_off, buf_size);
                  const uint64_t clamped_size = MIN2(d->buffer.range, buf_size - clamped_off);
                  ssbos[at].buffer = d->buffer.buffer->mem->buffer;
                  ssbos[at].buffer_offset = (unsigned)(d->buffer.buffer->offset + clamped_off);
                  ssbos[at].buffer_size = (unsigned)clamped_size;
               }
               break;
            case SGXV_SLOT_TEXTURE:
               /* on the stages' units (bind_textures) */
               break;
            case SGXV_SLOT_IMAGE:
               if (at >= SGX_MAX_IMAGES)
                  return vk_errorf(x->dev, VK_ERROR_OUT_OF_DEVICE_MEMORY, "image slot overflow");
               if (d->image.view || (d->type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER &&
                                     d->buffer_view)) {
                  any_image = true;
                  if (d->type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER && d->buffer_view) {
                     struct sgxv_buffer *tbuf =
                        container_of(d->buffer_view->vk.buffer, struct sgxv_buffer, vk);
                     mark_buffer_gpu_written(tbuf);
                     x->bound_img_buf[bp][at] = tbuf;
                  }
                  image_view(&images[at], d);
               }
               break;
            default:
               UNREACHABLE("slot kind");
            }
         }
         slot[kind] += bl->count;
      }
   }
   {
      const unsigned n_ubo = MIN2(slot[SGXV_SLOT_UBO], SGX_MAX_UBOS - 1u);
      for (unsigned u = n_ubo + 1; u <= x->bound_ubo_count[bp] && u < SGX_MAX_UBOS; u++)
         x->bound_ubo[bp][u] = NULL;
      x->bound_ubo_count[bp] = n_ubo;
      if (n_ubo > x->max_ubo_slot)
         x->max_ubo_slot = n_ubo;
   }
   if (need_ssbo)
      x->bound_ssbo_count[bp] = any_ssbo ? MIN2(slot[SGXV_SLOT_SSBO], SGX_MAX_SSBOS) : 0u;
   if (need_image)
      x->bound_img_buf_count[bp] = any_image ? MIN2(slot[SGXV_SLOT_IMAGE], SGX_MAX_IMAGES) : 0u;
   for (unsigned s = 0; s < num_stages; s++) {
      if (need_tex && (pipeline->units[stages[s]].count || x->bound_samplers[stages[s]])) {
         VkResult result = bind_textures(x, bp, stages[s], &pipeline->units[stages[s]]);

         if (result != VK_SUCCESS)
            return result;
      }
      if (need_ssbo && (any_ssbo || x->bound_ssbos[stages[s]])) {
         const unsigned n_ssbo = any_ssbo ? MIN2(slot[SGXV_SLOT_SSBO], SGX_MAX_SSBOS) : 0u;
         const unsigned bind_n = MAX2(n_ssbo, x->bound_ssbos[stages[s]]);
         if (bind_n)
            x->pctx->set_shader_buffers(x->pctx, stages[s], 0, bind_n, ssbos,
                                        BITFIELD_MASK(n_ssbo));
         x->bound_ssbos[stages[s]] = n_ssbo;
      }
      if (need_image && (any_image || x->bound_images[stages[s]])) {
         const unsigned n_img = any_image ? MIN2(slot[SGXV_SLOT_IMAGE], SGX_MAX_IMAGES) : 0u;
         const unsigned prev_img = x->bound_images[stages[s]];
         const unsigned unbind_n = prev_img > n_img ? prev_img - n_img : 0u;
         if (n_img || unbind_n)
            x->pctx->set_shader_images(x->pctx, stages[s], 0, n_img, unbind_n, images);
         x->bound_images[stages[s]] = n_img;
      }
   }
   return VK_SUCCESS;
}

static void
bind_vertex_buffers(struct exec *x)
{
   struct pipe_vertex_buffer vbs[SGXV_MAX_VERTEX_BUFFERS] = {0};

   for (unsigned i = 0; i < x->num_vb; i++) {
      if (!x->vb[i].buffer)
         continue;
      /* the context takes references of its own (util_set_vertex_buffers_count), as st/mesa
       * hands it its buffers */
      vbs[i].buffer.resource = x->vb[i].buffer->mem->buffer;
      vbs[i].buffer_offset = (unsigned)(x->vb[i].buffer->offset + x->vb[i].offset);
   }
   x->pctx->set_vertex_buffers(x->pctx, x->num_vb, vbs);
}

/* Vulkan's depth range from GL's: z went to 2z - w in the vertex program (sgxv_shader.c) */
static void
set_viewport(struct exec *x)
{
   const VkViewport *v = &x->viewport;
   const struct pipe_viewport_state vp = {
      .scale = { v->width / 2.0f, v->height / 2.0f, (v->maxDepth - v->minDepth) / 2.0f },
      .translate = { v->x + v->width / 2.0f, v->y + v->height / 2.0f,
                     (v->maxDepth + v->minDepth) / 2.0f },
      .swizzle_x = PIPE_VIEWPORT_SWIZZLE_POSITIVE_X,
      .swizzle_y = PIPE_VIEWPORT_SWIZZLE_POSITIVE_Y,
      .swizzle_z = PIPE_VIEWPORT_SWIZZLE_POSITIVE_Z,
      .swizzle_w = PIPE_VIEWPORT_SWIZZLE_POSITIVE_W,
   };
   const VkRect2D *r = &x->scissor;
   const struct pipe_scissor_state sc = {
      .minx = (uint16_t)MAX2(r->offset.x, 0),
      .miny = (uint16_t)MAX2(r->offset.y, 0),
      .maxx = (uint16_t)MIN2((int64_t)r->offset.x + r->extent.width, UINT16_MAX),
      .maxy = (uint16_t)MIN2((int64_t)r->offset.y + r->extent.height, UINT16_MAX),
   };

   x->pctx->set_viewport_states(x->pctx, 0, 1, &vp);
   x->pctx->set_scissor_states(x->pctx, 0, 1, &sc);
}

static VkResult
prepare_draw(struct exec *x)
{
   VkResult result = VK_SUCCESS;

   struct pipe_context *pctx = x->pctx;
   struct sgxv_pipeline *p = x->pipeline;

   assert(p);
   if (x->dirty_pipeline) {
      pctx->bind_vs_state(pctx, p->vs);
      pctx->bind_tcs_state(pctx, p->tcs);
      pctx->bind_tes_state(pctx, p->tes);
      pctx->bind_gs_state(pctx, p->gs);
      pctx->bind_fs_state(pctx, p->fs);
      if (p->tcs)
         pctx->set_patch_vertices(pctx, (uint8_t)p->state.ts->patch_control_points);
      pctx->bind_blend_state(pctx, p->blend);
      pctx->bind_vertex_elements_state(pctx, p->velems);
   }
   if (x->dirty_rast)
      replace_rast(x);
   if (x->dirty_dsa)
      replace_dsa(x);
   if (x->dirty_viewport)
      set_viewport(x);
   if (x->dirty_blend_color) {
      struct pipe_blend_color bc;

      memcpy(bc.color, x->blend_constants, sizeof(bc.color));
      pctx->set_blend_color(pctx, &bc);
   }
   if (x->dirty_stencil_ref) {
      const struct pipe_stencil_ref ref = {
         .ref_value = { x->stencil[0].reference, x->stencil[1].reference },
      };

      pctx->set_stencil_ref(pctx, ref);
   }
   if (x->dirty_vb)
      bind_vertex_buffers(x);
   if (x->dirty_sets[BIND_GRAPHICS]) {
      result = bind_descriptors(x, BIND_GRAPHICS);
   } else if (x->dirty_push) {
      /* new push constants alone: their buffer, not every descriptor again (rebinding
       * them a draw was 13% of vkbench's CPU time, DevKit vk20) */
      const struct pipe_constant_buffer push = {
         .user_buffer = x->push,
         .buffer_size = SGXV_PUSH_CONSTANTS,
      };

      for (unsigned s = 0; s < p->num_stages; s++)
         pctx->set_constant_buffer(pctx, p->stages[s], 0, &push);
   }
   x->dirty_pipeline = x->dirty_rast = x->dirty_dsa = x->dirty_viewport = false;
   x->dirty_vb = x->dirty_blend_color = x->dirty_stencil_ref = false;
   x->dirty_sets[BIND_GRAPHICS] = 0;
   x->dirty_push = false;
   {
      struct psp2sgx_context *sgx = psp2sgx_context(pctx);
      uint16_t ubo_mask = 0;
      const unsigned n_ubo = x->bound_ubo_count[BIND_GRAPHICS];
      const unsigned n_ssbo = x->bound_ssbo_count[BIND_GRAPHICS];
      const unsigned n_img_buf = x->bound_img_buf_count[BIND_GRAPHICS];

      for (unsigned u = 1; u <= n_ubo && u < SGX_MAX_UBOS; u++) {
         struct sgxv_buffer *ub = x->bound_ubo[BIND_GRAPHICS][u];
         if (!ub || !ub->mem || !ub->mem->bo || ub->mem->bo->shared)
            continue;
         bool aliased = false;
         for (unsigned s = 0; s < n_ssbo; s++) {
            struct sgxv_buffer *sb = x->bound_ssbo[BIND_GRAPHICS][s];
            if (!sb)
               continue;
            if (sb == ub ||
                (sb->mem == ub->mem &&
                 sb->offset < ub->offset + ub->vk.size &&
                 ub->offset < sb->offset + sb->vk.size)) {
               aliased = true;
               break;
            }
         }
         for (unsigned s = 0; s < n_img_buf && !aliased; s++) {
            struct sgxv_buffer *sb = x->bound_img_buf[BIND_GRAPHICS][s];
            if (!sb)
               continue;
            if (sb == ub ||
                (sb->mem == ub->mem &&
                 sb->offset < ub->offset + ub->vk.size &&
                 ub->offset < sb->offset + sb->vk.size)) {
               aliased = true;
               break;
            }
         }
         if (aliased)
            continue;
         const bool range_dirty =
            ub->mem->gpu_write_end > ub->offset &&
            ub->mem->gpu_write_start < ub->offset + ub->vk.size;
         if (ub->gpu_written || range_dirty) {
            if ((sgx->job && psp2sgx_job_uses_bo(sgx->job, ub->mem->bo, true)) ||
                ub->mem->busy_checked_seq == sgx->submit_seq)
               continue;
            if (!psp2sgx_bo_wait(ub->mem->bo, PSP2SGX_BO_WAIT_READ, 0)) {
               ub->mem->busy_checked_seq = sgx->submit_seq;
               continue;
            }
            ub->gpu_written = false;
            ub->mem->gpu_write_start = 0;
            ub->mem->gpu_write_end = 0;
            ub->mem->busy_checked_seq = 0;
         }
         ubo_mask |= 1u << u;
      }
      sgx->vk_ubo_cpu_mask_valid[0] = sgx->vk_ubo_cpu_mask_valid[1] = true;
      sgx->vk_ubo_cpu_mask[0] = sgx->vk_ubo_cpu_mask[1] = ubo_mask;
      sgx->variant_cache_cookie = p->cache;
   }
   return result;
}

static struct pipe_surface
surface(const struct sgxv_image_view *view)
{
   return (struct pipe_surface) {
      .format = vk_format_to_pipe_format(view->vk.view_format),
      .texture = view_plane(view)->res,
      .level = view->vk.base_mip_level,
      .first_layer = (uint16_t)view->vk.base_array_layer,
      .last_layer = (uint16_t)(view->vk.base_array_layer + view->vk.layer_count - 1),
      .nr_samples = view_plane(view)->templ.nr_samples,
   };
}

/* The end of a render pass: multisampled colour resolved into its resolve attachment over the
 * render area (the GL driver's resolving blit), and depth and stencil the pass does not keep
 * left in the tiles (the ISP skips their store) */
static void
end_rendering(struct exec *x)
{
   const VkRenderingInfo *ri = x->rendering;
   const VkRect2D *area = &ri->renderArea;
   const VkRenderingAttachmentInfo *d = ri->pDepthAttachment, *s = ri->pStencilAttachment;
   const struct sgxv_image_view *zs = NULL;

   for (uint32_t i = 0; i < ri->colorAttachmentCount; i++) {
      const VkRenderingAttachmentInfo *a = &ri->pColorAttachments[i];
      VK_FROM_HANDLE(sgxv_image_view, src, a->imageView);
      VK_FROM_HANDLE(sgxv_image_view, dst, a->resolveImageView);
      struct pipe_blit_info blit;

      if (!src || !dst || a->resolveMode == VK_RESOLVE_MODE_NONE)
         continue;
      memset(&blit, 0, sizeof(blit));
      blit.src.resource = view_plane(src)->res;
      blit.src.level = src->vk.base_mip_level;
      blit.src.format = vk_format_to_pipe_format(src->vk.view_format);
      u_box_2d_zslice(area->offset.x, area->offset.y, (int)src->vk.base_array_layer,
                      (int)area->extent.width, (int)area->extent.height, &blit.src.box);
      blit.dst.resource = view_plane(dst)->res;
      blit.dst.level = dst->vk.base_mip_level;
      blit.dst.format = vk_format_to_pipe_format(dst->vk.view_format);
      u_box_2d_zslice(area->offset.x, area->offset.y, (int)dst->vk.base_array_layer,
                      (int)area->extent.width, (int)area->extent.height, &blit.dst.box);
      blit.mask = PIPE_MASK_RGBA;
      blit.filter = PIPE_TEX_FILTER_NEAREST;
      x->pctx->blit(x->pctx, &blit);
   }
   const bool whole = area->offset.x == 0 && area->offset.y == 0 &&
                      area->extent.width >= x->fb.width && area->extent.height >= x->fb.height;
   if (whole) {
      for (uint32_t i = 0; i < ri->colorAttachmentCount; i++) {
         const VkRenderingAttachmentInfo *a = &ri->pColorAttachments[i];
         VK_FROM_HANDLE(sgxv_image_view, view, a->imageView);

         if (view && a->storeOp == VK_ATTACHMENT_STORE_OP_DONT_CARE)
            x->pctx->invalidate_resource(x->pctx, view_plane(view)->res);
      }
   }
   if (d && d->imageView)
      zs = sgxv_image_view_from_handle(d->imageView);
   else if (s && s->imageView)
      zs = sgxv_image_view_from_handle(s->imageView);
   if (zs && (!x->has_depth || d->storeOp == VK_ATTACHMENT_STORE_OP_DONT_CARE) &&
       (!x->has_stencil || s->storeOp == VK_ATTACHMENT_STORE_OP_DONT_CARE))
      x->pctx->invalidate_resource(x->pctx, view_plane(zs)->res);
   x->rendering = NULL;
}

static void
begin_rendering(struct exec *x, const VkRenderingInfo *ri)
{
   struct pipe_framebuffer_state *fb = &x->fb;
   const VkRect2D *area = &ri->renderArea;
   const struct sgxv_image_view *zs = NULL;
   unsigned clear_zs = 0;
   double depth = 0;
   unsigned stencil = 0;
   bool whole;

   memset(fb, 0, sizeof(*fb));
   fb->width = UINT32_MAX;
   fb->height = UINT32_MAX;
   for (uint32_t i = 0; i < ri->colorAttachmentCount; i++) {
      VK_FROM_HANDLE(sgxv_image_view, view, ri->pColorAttachments[i].imageView);

      if (!view)
         continue;
      fb->cbufs[i] = surface(view);
      fb->width = MIN2(fb->width, u_minify(view_image(view)->vk.extent.width,
                                           view->vk.base_mip_level));
      fb->height = MIN2(fb->height, u_minify(view_image(view)->vk.extent.height,
                                             view->vk.base_mip_level));
   }
   fb->nr_cbufs = (uint8_t)ri->colorAttachmentCount;
   if (ri->pDepthAttachment && ri->pDepthAttachment->imageView)
      zs = sgxv_image_view_from_handle(ri->pDepthAttachment->imageView);
   else if (ri->pStencilAttachment && ri->pStencilAttachment->imageView)
      zs = sgxv_image_view_from_handle(ri->pStencilAttachment->imageView);
   x->has_depth = ri->pDepthAttachment && ri->pDepthAttachment->imageView;
   x->has_stencil = ri->pStencilAttachment && ri->pStencilAttachment->imageView;
   if (zs) {
      fb->zsbuf = surface(zs);
      fb->width = MIN2(fb->width, u_minify(view_image(zs)->vk.extent.width,
                                           zs->vk.base_mip_level));
      fb->height = MIN2(fb->height, u_minify(view_image(zs)->vk.extent.height,
                                             zs->vk.base_mip_level));
   }
   /* no attachments: the render area's extent, at least 1x1, as a framebuffer's sides are
    * (dEQP's tessellation cases store from the evaluation program under an empty area) */
   if (fb->width == UINT32_MAX) {
      fb->width = MAX2(area->offset.x + area->extent.width, 1);
      fb->height = MAX2(area->offset.y + area->extent.height, 1);
   }
   fb->layers = (uint16_t)ri->layerCount;
   x->pctx->set_framebuffer_state(x->pctx, fb);
   x->dirty_dsa = true;
   x->rendering = ri;
   /* the clears, scissored to the render area unless it is the whole target */
   whole = area->offset.x == 0 && area->offset.y == 0 && area->extent.width >= fb->width &&
           area->extent.height >= fb->height;
   /* color attachments with LOAD_OP_DONT_CARE over the whole target: skip bg_object load */
   if (whole) {
      for (uint32_t i = 0; i < ri->colorAttachmentCount; i++) {
         const VkRenderingAttachmentInfo *a = &ri->pColorAttachments[i];
         VK_FROM_HANDLE(sgxv_image_view, view, a->imageView);

         if (view && a->loadOp == VK_ATTACHMENT_LOAD_OP_DONT_CARE)
            x->pctx->invalidate_resource(x->pctx, view_plane(view)->res);
      }
   }
   /* depth and stencil the pass neither loads nor clears: not loaded */
   if (zs && (!x->has_depth || ri->pDepthAttachment->loadOp == VK_ATTACHMENT_LOAD_OP_DONT_CARE) &&
       (!x->has_stencil || ri->pStencilAttachment->loadOp == VK_ATTACHMENT_LOAD_OP_DONT_CARE))
      x->pctx->invalidate_resource(x->pctx, view_plane(zs)->res);
   const struct pipe_scissor_state sc = {
      .minx = (uint16_t)area->offset.x,
      .miny = (uint16_t)area->offset.y,
      .maxx = (uint16_t)(area->offset.x + area->extent.width),
      .maxy = (uint16_t)(area->offset.y + area->extent.height),
   };
   if (x->has_depth && ri->pDepthAttachment->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) {
      clear_zs |= PIPE_CLEAR_DEPTH;
      depth = ri->pDepthAttachment->clearValue.depthStencil.depth;
   }
   if (x->has_stencil && ri->pStencilAttachment->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) {
      clear_zs |= PIPE_CLEAR_STENCIL;
      stencil = ri->pStencilAttachment->clearValue.depthStencil.stencil;
   }
   for (uint32_t i = 0; i < ri->colorAttachmentCount; i++) {
      const VkRenderingAttachmentInfo *a = &ri->pColorAttachments[i];
      union pipe_color_union color;

      if (!a->imageView || a->loadOp != VK_ATTACHMENT_LOAD_OP_CLEAR)
         continue;
      memcpy(&color, &a->clearValue.color, sizeof(color));
      if (i == 0 && clear_zs) {
         x->pctx->clear(x->pctx, PIPE_CLEAR_COLOR0 | clear_zs, 0xffffffff, 0xff,
                        whole ? NULL : &sc, &color, depth, stencil);
         clear_zs = 0;
      } else {
         x->pctx->clear(x->pctx, PIPE_CLEAR_COLOR0 << i, 0xffffffff, 0xff,
                        whole ? NULL : &sc, &color, 0, 0);
      }
   }
   if (clear_zs)
      x->pctx->clear(x->pctx, clear_zs, 0, 0xff, whole ? NULL : &sc, NULL, depth, stencil);
}

static VkResult
draw(struct exec *x, uint32_t count, uint32_t instances, uint32_t first, uint32_t first_instance)
{
   const struct pipe_draw_info info = {
      .mode = x->prim,
      .start_instance = first_instance,
      .instance_count = instances,
   };
   const struct pipe_draw_start_count_bias d = { .start = first, .count = count };
   VkResult result = prepare_draw(x);

   if (result == VK_SUCCESS)
      x->pctx->draw_vbo(x->pctx, &info, 0, NULL, &d, 1);
   return result;
}

static VkResult
draw_indexed(struct exec *x, const struct vk_cmd_draw_indexed *c)
{
   const unsigned size = x->ib.type == VK_INDEX_TYPE_UINT16 ? 2 : 4;
   const VkDeviceSize at = x->ib.buffer->offset + x->ib.offset;
   const struct vk_input_assembly_state *ia = x->pipeline->state.ia;
   struct pipe_draw_info info = {
      .mode = x->prim,
      .index_size = (uint16_t)size,
      .primitive_restart = ia->primitive_restart_enable,
      .restart_index = size == 2 ? 0xffff : 0xffffffff,
      .start_instance = c->first_instance,
      .instance_count = c->instance_count,
   };
   const struct pipe_draw_start_count_bias d = {
      .start = (unsigned)(at / size) + c->first_index,
      .count = c->index_count,
      .index_bias = c->vertex_offset,
   };

   assert(x->ib.type == VK_INDEX_TYPE_UINT16 || x->ib.type == VK_INDEX_TYPE_UINT32);
   assert(at % size == 0);
   VkResult result;

   info.index.resource = x->ib.buffer->mem->buffer;
   result = prepare_draw(x);
   if (result == VK_SUCCESS)
      x->pctx->draw_vbo(x->pctx, &info, 0, NULL, &d, 1);
   return result;
}

static void
bind_descriptor_sets(struct exec *x, const VkBindDescriptorSetsInfo *info)
{
   for (enum bind_point bp = 0; bp < BIND_POINTS; bp++) {
      const VkShaderStageFlags stages = bp == BIND_COMPUTE ? VK_SHADER_STAGE_COMPUTE_BIT
                                                           : VK_SHADER_STAGE_ALL_GRAPHICS;
      uint32_t dynamic = 0;

      if (!(info->stageFlags & stages))
         continue;
      if (info->firstSet >= SGXV_MAX_SETS ||
          info->descriptorSetCount > SGXV_MAX_SETS - info->firstSet) {
         mesa_loge_once("sgxv: bind_descriptor_sets out of range (%u+%u)",
                        info->firstSet, info->descriptorSetCount);
         continue;
      }
      for (uint32_t i = 0; i < info->descriptorSetCount; i++) {
         VK_FROM_HANDLE(sgxv_descriptor_set, set, info->pDescriptorSets[i]);
         struct bound_set *bs = &x->sets[bp][info->firstSet + i];

         bs->set = set;
         for (uint32_t j = 0; set && j < set->layout->vk.dynamic_descriptor_count; j++) {
            if (dynamic >= info->dynamicOffsetCount) {
               mesa_loge_once("sgxv: bind_descriptor_sets dynamicOffsetCount too small (%u/%u)",
                              dynamic, info->dynamicOffsetCount);
               break;
            }
            bs->dynamic_offsets[j] = info->pDynamicOffsets[dynamic++];
         }
         x->dirty_sets[bp] |= (uint8_t)(1u << (info->firstSet + i));
      }
   }
}

/* The bind point's push set for the layout's set `set`, bound there */
static VkResult
push_set(struct exec *x, enum bind_point bp, VkPipelineLayout _layout, uint32_t set,
         struct sgxv_descriptor_set **out)
{
   VK_FROM_HANDLE(vk_pipeline_layout, layout, _layout);

   if (!layout || set >= SGXV_MAX_SETS || set >= layout->set_count || !layout->set_layouts[set])
      return vk_errorf(x->dev, VK_ERROR_UNKNOWN, "push descriptor set %u out of range", set);
   struct sgxv_descriptor_set_layout *l =
      container_of(layout->set_layouts[set], struct sgxv_descriptor_set_layout, vk);
   if (l->vk.dynamic_descriptor_count)
      return vk_errorf(x->dev, VK_ERROR_UNKNOWN, "push descriptor set cannot have dynamic buffers");
   struct sgxv_descriptor_set *s = x->push_set[bp][set];

   if (!s || s->layout != l) {
      struct sgxv_descriptor_set *ns =
         vk_zalloc(&x->dev->vk.alloc, sizeof(*ns) + l->descriptor_count * sizeof(ns->descriptors[0]),
                   8, VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
      if (!ns)
         return vk_error(x->dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      sgxv_descriptor_set_init(ns, l);
      if (s) {
         if (x->sets[bp][set].set == s)
            x->sets[bp][set].set = NULL;
         vk_free(&x->dev->vk.alloc, s);
      }
      x->push_set[bp][set] = ns;
      s = ns;
   }
   x->sets[bp][set].set = s;
   *out = s;
   return VK_SUCCESS;
}

static VkResult
push_descriptor_set(struct exec *x, const VkPushDescriptorSetInfo *info)
{
   for (enum bind_point bp = 0; bp < BIND_POINTS; bp++) {
      const VkShaderStageFlags stages = bp == BIND_COMPUTE ? VK_SHADER_STAGE_COMPUTE_BIT
                                                           : VK_SHADER_STAGE_ALL_GRAPHICS;
      struct sgxv_descriptor_set *s;
      VkResult result;

      if (!(info->stageFlags & stages))
         continue;
      result = push_set(x, bp, info->layout, info->set, &s);
      if (result != VK_SUCCESS)
         return result;
      for (uint32_t i = 0; i < info->descriptorWriteCount; i++)
         sgxv_write_descriptors(s, &info->pDescriptorWrites[i]);
      x->dirty_sets[bp] |= (uint8_t)(1u << info->set);
   }
   return VK_SUCCESS;
}

static VkResult
push_descriptor_template(struct exec *x, const VkPushDescriptorSetWithTemplateInfo *info)
{
   VK_FROM_HANDLE(vk_descriptor_update_template, templ, info->descriptorUpdateTemplate);
   const enum bind_point bp = templ->bind_point == VK_PIPELINE_BIND_POINT_COMPUTE ? BIND_COMPUTE
                                                                                : BIND_GRAPHICS;
   struct sgxv_descriptor_set *s;
   VkResult result = push_set(x, bp, info->layout, info->set, &s);

   if (result != VK_SUCCESS)
      return result;
   sgxv_write_template(s, templ, info->pData);
   x->dirty_sets[bp] |= (uint8_t)(1u << info->set);
   return VK_SUCCESS;
}

/* A dispatch: the GL driver's (launch_grid), its descriptors the compute bind point's */
static VkResult
dispatch(struct exec *x, const uint32_t groups[3], struct sgxv_buffer *indirect,
         VkDeviceSize offset)
{
   const struct sgxv_pipeline *p = x->compute;
   struct pipe_grid_info info = {0};

   assert(p);
   if (!p->cs)
      return vk_errorf(NULL, VK_ERROR_UNKNOWN, "a compute program the GL driver refused");
   psp2sgx_context(x->pctx)->variant_cache_cookie = p->cache;
   x->pctx->bind_compute_state(x->pctx, p->cs);
   if (x->dirty_compute || x->dirty_sets[BIND_COMPUTE]) {
      VkResult result = bind_descriptors(x, BIND_COMPUTE);

      if (result != VK_SUCCESS)
         return result;
      x->dirty_compute = false;
      x->dirty_sets[BIND_COMPUTE] = 0;
   }
   for (unsigned i = 0; i < 3; i++) {
      info.block[i] = p->workgroup_size[i];
      info.grid[i] = groups ? groups[i] : 0;
   }
   info.work_dim = 3;
   if (indirect) {
      info.indirect = indirect->mem->buffer;
      info.indirect_offset = (unsigned)(indirect->offset + offset);
   }
   x->pctx->launch_grid(x->pctx, &info);
   return VK_SUCCESS;
}

/* Transfers: on the 2D unit (the GL driver's resource_copy_region and psp2sgx_ptla_copy), in
 * order with the renders (a copy waits for a pending render using its BOs), each job handing
 * the context its fence */

static void
copy_buffer(struct exec *x, struct pipe_resource *dst, uint64_t dst_offset,
            struct pipe_resource *src, uint64_t src_offset, uint64_t size)
{
   struct pipe_box box;

   u_box_1d((int)src_offset, (int)size, &box);
   x->pctx->resource_copy_region(x->pctx, dst, 0, (unsigned)dst_offset, 0, 0, src, 0, &box);
}

static inline void
staging_write(uint32_t *map, uint32_t size, const void *data, uint32_t fill)
{
   if (data) {
      memcpy(map, data, size);
   } else {
      const uint32_t words = size / 4;
#ifdef __ARM_NEON
      const uint32x4_t v = vdupq_n_u32(fill);
      uint32_t i = 0;
      for (; i + 4 <= words; i += 4)
         vst1q_u32(map + i, v);
      for (; i < words; i++)
         map[i] = fill;
#else
      for (uint32_t i = 0; i < words; i++)
         map[i] = fill;
#endif
   }
}

/* bytes of data in a staging buffer object, as a buffer resource */
static struct pipe_resource *
staging(struct exec *x, uint32_t size, const void *data, uint32_t fill)
{
   struct sgxv_device *dev = x->dev;
   struct psp2sgx_context *sgx = psp2sgx_context(x->pctx);
   const uint32_t need = size + PSP2SGX_INDEX_FETCH_SLACK;
   struct pipe_resource *res = NULL;
   struct psp2sgx_bo *bo;
   uint32_t *map;

   /* Reuse an idle slot from the persistent staging ring (protected by dev->lock). */
   for (unsigned off = 0; off < SGXV_STAGING_RING; off++) {
      const unsigned slot = (dev->staging_ring_next + off) % SGXV_STAGING_RING;
      if (!dev->staging_ring[slot].bo)
         continue;
      if (sgx->job && psp2sgx_job_uses_bo(sgx->job, dev->staging_ring[slot].bo, false))
         continue;
      if (!psp2sgx_bo_wait(dev->staging_ring[slot].bo, PSP2SGX_BO_WAIT_WRITE, 0))
         continue;
      if (dev->staging_ring[slot].size < size)
         continue;
      map = psp2sgx_bo_map(dev->staging_ring[slot].bo);
      if (!map)
         continue;
      staging_write(map, size, data, fill);
      pipe_resource_reference(&res, dev->staging_ring[slot].res);
      dev->staging_ring_next = (slot + 1) % SGXV_STAGING_RING;
      return res;
   }

   /* Allocate or grow an empty/idle ring slot when available. */
   for (unsigned off = 0; off < SGXV_STAGING_RING; off++) {
      const unsigned slot = (dev->staging_ring_next + off) % SGXV_STAGING_RING;
      if (dev->staging_ring[slot].bo &&
          ((sgx->job && psp2sgx_job_uses_bo(sgx->job, dev->staging_ring[slot].bo, false)) ||
           !psp2sgx_bo_wait(dev->staging_ring[slot].bo, PSP2SGX_BO_WAIT_WRITE, 0)))
         continue;
      const uint32_t alloc_size = MAX2(size, 8192u);
      const struct pipe_resource templ = {
         .target = PIPE_BUFFER, .format = PIPE_FORMAT_R8_UNORM, .width0 = alloc_size,
         .height0 = 1, .depth0 = 1, .array_size = 1,
      };
      bo = psp2sgx_bo_create(psp2sgx_screen(dev->pscreen),
                             alloc_size + PSP2SGX_INDEX_FETCH_SLACK,
                             PSP2SGX_BO_HEAP_GENERAL, "vulkan staging");
      if (!bo)
         return NULL;
      map = psp2sgx_bo_map(bo);
      if (!map) {
         psp2sgx_bo_unreference(&bo);
         return NULL;
      }
      staging_write(map, size, data, fill);
      struct pipe_resource *placed = psp2sgx_resource_place(dev->pscreen, &templ, bo, 0);
      if (!placed) {
         psp2sgx_bo_unreference(&bo);
         return NULL;
      }
      if (dev->staging_ring[slot].res)
         pipe_resource_reference(&dev->staging_ring[slot].res, NULL);
      if (dev->staging_ring[slot].bo)
         psp2sgx_bo_unreference(&dev->staging_ring[slot].bo);
      dev->staging_ring[slot].bo = bo;
      dev->staging_ring[slot].res = placed;
      dev->staging_ring[slot].size = alloc_size;
      pipe_resource_reference(&res, placed);
      dev->staging_ring_next = (slot + 1) % SGXV_STAGING_RING;
      return res;
   }

   /* All ring slots are busy in-flight: fall back to a one-shot staging BO. */
   const struct pipe_resource templ = {
      .target = PIPE_BUFFER, .format = PIPE_FORMAT_R8_UNORM, .width0 = size,
      .height0 = 1, .depth0 = 1, .array_size = 1,
   };
   bo = psp2sgx_bo_create(psp2sgx_screen(dev->pscreen), need,
                          PSP2SGX_BO_HEAP_GENERAL, "vulkan staging");
   if (!bo)
      return NULL;
   map = psp2sgx_bo_map(bo);
   if (!map) {
      psp2sgx_bo_unreference(&bo);
      return NULL;
   }
   staging_write(map, size, data, fill);
   res = psp2sgx_resource_place(dev->pscreen, &templ, bo, 0);
   psp2sgx_bo_unreference(&bo);
   return res;
}

static VkResult
update_buffer(struct exec *x, const struct vk_cmd_update_buffer *c)
{
   VK_FROM_HANDLE(sgxv_buffer, buf, c->dst_buffer);
   struct psp2sgx_context *sgx = psp2sgx_context(x->pctx);
   struct psp2sgx_bo *bo = buf->mem ? buf->mem->bo : NULL;

   if (bo && !(sgx->job && psp2sgx_job_uses_bo(sgx->job, bo, false)) &&
       psp2sgx_bo_wait(bo, PSP2SGX_BO_WAIT_WRITE, 0)) {
      uint8_t *map = psp2sgx_bo_map(bo);
      if (map) {
         memcpy(map + buf->offset + c->dst_offset, c->data, c->data_size);
         buf->gpu_written = false;
         psp2sgx_mark_dirty_sa_all(sgx);
         return VK_SUCCESS;
      }
   }
   struct pipe_resource *src = staging(x, (uint32_t)c->data_size, c->data, 0);

   if (!src)
      return vk_error(x->dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   mark_buffer_gpu_written(buf);
   copy_buffer(x, buf->mem->buffer, buf->offset + c->dst_offset, src, 0, c->data_size);
   pipe_resource_reference(&src, NULL);
   return VK_SUCCESS;
}

/* A fill: 8 KiB of the word from a staging buffer, then the filled part copied after itself,
 * doubling, all on the 2D unit */
static VkResult
fill_buffer(struct exec *x, const struct vk_cmd_fill_buffer *c)
{
   VK_FROM_HANDLE(sgxv_buffer, buf, c->dst_buffer);
   const uint64_t size = c->size == VK_WHOLE_SIZE ? (buf->vk.size - c->dst_offset) & ~3ull
                                                  : c->size;
   const uint64_t at = buf->offset + c->dst_offset;
   const uint32_t first = (uint32_t)MIN2(size, 8192);
   struct pipe_resource *src = staging(x, first, NULL, c->data);
   uint64_t done = first;

   if (!src)
      return vk_error(x->dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   mark_buffer_gpu_written(buf);
   copy_buffer(x, buf->mem->buffer, at, src, 0, first);
   pipe_resource_reference(&src, NULL);
   while (done < size) {
      const uint64_t n = MIN2(done, size - done);

      copy_buffer(x, buf->mem->buffer, at + done, buf->mem->buffer, at, n);
      done += n;
   }
   return VK_SUCCESS;
}

/* A rectangle between a buffer's rows and a strided surface, on the 2D unit (texels of 8 and
 * 12 bytes as their words) */
static bool
rect_copy(struct exec *x, unsigned bytes, const struct psp2sgx_ptla_surface *buf, uint32_t at,
          const struct psp2sgx_ptla_surface *surf, unsigned sx, unsigned sy, unsigned w,
          unsigned h, bool to_surface)
{
   const unsigned k = bytes > 4 ? bytes / 4 : 1, cpp = bytes / k;
   const struct psp2sgx_ptla_surface b = { buf->bo, at & ~3u, buf->stride, PSP2SGX_PTLA_STRIDED };
   const unsigned bx = (at & 3) / cpp;
   struct psp2sgx_context *ctx = psp2sgx_context(x->pctx);

   return to_surface ? psp2sgx_ptla_copy(ctx, cpp, surf, sx * k, sy, &b, bx, 0, w * k, h)
                     : psp2sgx_ptla_copy(ctx, cpp, &b, bx, 0, surf, sx * k, sy, w * k, h);
}

/* A region of a twiddled cube's face level through a linear copy of the level, the only
 * rectangle the 2D unit twiddles (psp2sgx_twiddled_level_copy): the level copied out first
 * unless the region writes it whole, and back after a write; in order with the renders */
static bool
twiddled_rect(struct exec *x, struct sgxv_image_plane *img, unsigned level, unsigned face,
              const struct psp2sgx_ptla_surface *buf, uint32_t at, unsigned ix, unsigned iy,
              unsigned w, unsigned h, bool to_image)
{
   struct psp2sgx_resource *rsc = psp2sgx_resource(img->res);
   const unsigned side = u_minify(img->templ.width0, level);
   const struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D, .format = img->templ.format, .width0 = side,
      .height0 = (uint16_t)side, .depth0 = 1, .array_size = 1,
      .bind = PIPE_BIND_SAMPLER_VIEW,
   };
   struct pipe_resource *lin = x->dev->pscreen->resource_create(x->dev->pscreen, &templ);
   struct psp2sgx_context *ctx = psp2sgx_context(x->pctx);
   const bool whole = ix == 0 && iy == 0 && w == side && h == side;
   bool ok;

   if (!lin)
      return false;
   {
      struct psp2sgx_resource *l = psp2sgx_resource(lin);
      const struct psp2sgx_ptla_surface ls = {
         l->bo, l->offset[0], l->stride[0], PSP2SGX_PTLA_STRIDED,
      };

      ok = (whole && to_image) ||
           psp2sgx_twiddled_level_copy(ctx, rsc, level, face, l, false);
      ok = ok && rect_copy(x, rsc->cpp, buf, at, &ls, ix, iy, w, h, to_image);
      ok = ok && (!to_image || psp2sgx_twiddled_level_copy(ctx, rsc, level, face, l, true));
   }
   /* the jobs hold its BO */
   pipe_resource_reference(&lin, NULL);
   return ok;
}

/* The layers a storage view of img may address: a cube's faces are layers of the GL
 * driver's resource, whose array_size is 1 */
static unsigned
image_layers(const struct sgxv_image_plane *img)
{
   return img->res->target == PIPE_TEXTURE_CUBE ? 6 : img->res->array_size;
}

/* The image kinds a 16-byte copy program addresses: 2D, 2D array (and cube faces), 3D */
enum copy16_kind { COPY16_2D, COPY16_ARRAY, COPY16_3D, COPY16_KINDS };

/* A program moving 16-byte texels between a storage buffer and a storage image, an invocation
 * a texel in 8x8 groups (z a layer or slice). Constant buffer 0: the region's x, y and first
 * layer, then its width, height, and the buffer's row length and rows, in texels */
static void *
copy16_program(struct exec *x, bool to_image, enum copy16_kind kind)
{
   static const enum glsl_sampler_dim dims[] = {
      GLSL_SAMPLER_DIM_2D, GLSL_SAMPLER_DIM_2D, GLSL_SAMPLER_DIM_3D,
   };
   void **cso = &x->dev->copy16[to_image][kind];
   nir_builder b;
   nir_def *id, *at, *size, *coord, *offset, *v;
   struct pipe_compute_state state = { .ir_type = PIPE_SHADER_IR_NIR };

   if (*cso)
      return *cso;
   b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, sgx_nir_options(), "sgxv copy16");
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 8;
   b.shader->info.workgroup_size[2] = 1;
   id = nir_load_global_invocation_id(&b, 32);
   at = nir_load_uniform(&b, 4, 32, nir_imm_int(&b, 0), .base = 0, .range = 1,
                         .dest_type = nir_type_uint32);
   size = nir_load_uniform(&b, 4, 32, nir_imm_int(&b, 0), .base = 1, .range = 1,
                           .dest_type = nir_type_uint32);
   nir_push_if(&b, nir_iand(&b, nir_ult(&b, nir_channel(&b, id, 0), nir_channel(&b, size, 0)),
                            nir_ult(&b, nir_channel(&b, id, 1), nir_channel(&b, size, 1))));
   coord = nir_vec4(&b, nir_iadd(&b, nir_channel(&b, at, 0), nir_channel(&b, id, 0)),
                    nir_iadd(&b, nir_channel(&b, at, 1), nir_channel(&b, id, 1)),
                    nir_iadd(&b, nir_channel(&b, at, 2), nir_channel(&b, id, 2)),
                    nir_imm_int(&b, 0));
   offset = nir_imul_imm(&b,
                         nir_iadd(&b, nir_imul(&b, nir_iadd(&b, nir_imul(&b, nir_channel(&b, id, 2),
                                                                     nir_channel(&b, size, 3)),
                                                            nir_channel(&b, id, 1)),
                                               nir_channel(&b, size, 2)),
                                  nir_channel(&b, id, 0)),
                         16);
   if (to_image) {
      v = nir_load_ssbo(&b, 4, 32, nir_imm_int(&b, 0), offset, .align_mul = 16);
      nir_image_store(&b, nir_imm_int(&b, 0), coord, nir_undef(&b, 1, 32), v, nir_imm_int(&b, 0),
                      .image_dim = dims[kind], .image_array = kind == COPY16_ARRAY,
                      .format = PIPE_FORMAT_R32G32B32A32_UINT, .access = ACCESS_NON_READABLE,
                      .src_type = nir_type_uint32);
   } else {
      v = nir_image_load(&b, 4, 32, nir_imm_int(&b, 0), coord, nir_undef(&b, 1, 32),
                         nir_imm_int(&b, 0), .image_dim = dims[kind],
                         .image_array = kind == COPY16_ARRAY,
                         .format = PIPE_FORMAT_R32G32B32A32_UINT, .access = ACCESS_NON_WRITEABLE,
                         .dest_type = nir_type_uint32);
      nir_store_ssbo(&b, v, nir_imm_int(&b, 0), offset, .write_mask = 0xf, .align_mul = 16);
   }
   nir_pop_if(&b, NULL);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   b.shader->info.num_images = 1;
   b.shader->info.num_ssbos = 1;
   BITSET_SET(b.shader->info.images_used, 0);
   /* the constants' vec4s: the dispatch's own and the image's uniforms follow them */
   b.shader->num_uniforms = 2;
   state.prog = b.shader;
   *cso = x->pctx->create_compute_state(x->pctx, &state);
   return *cso;
}

/* 16-byte texels between a buffer and an image (two planes of 8-byte texels in the GL driver,
 * which the 2D unit's narrow columns cannot split: they hung it) by copy16_program, the
 * image an R32G32B32A32_UINT storage view whatever its format (the bits as they are); the
 * replay's compute bindings made again for its next dispatch and draw */
static VkResult
copy16(struct exec *x, struct sgxv_buffer *buf, struct sgxv_image_plane *img,
       const VkBufferImageCopy2 *r, bool to_image)
{
   const VkImageSubresourceLayers *sub = &r->imageSubresource;
   const enum pipe_texture_target target = img->templ.target;
   const enum copy16_kind kind = target == PIPE_TEXTURE_3D ? COPY16_3D :
                                 target == PIPE_TEXTURE_2D ? COPY16_2D : COPY16_ARRAY;
   const bool volume = kind == COPY16_3D;
   const uint32_t row_len = r->bufferRowLength ? r->bufferRowLength : r->imageExtent.width;
   const uint32_t rows = r->bufferImageHeight ? r->bufferImageHeight : r->imageExtent.height;
   const unsigned layers = volume ? r->imageExtent.depth : sub->layerCount;
   const uint32_t constants[8] = {
      (uint32_t)r->imageOffset.x, (uint32_t)r->imageOffset.y,
      volume ? (uint32_t)r->imageOffset.z : (kind == COPY16_ARRAY ? sub->baseArrayLayer : 0), 0,
      r->imageExtent.width, r->imageExtent.height, row_len, rows,
   };
   const struct pipe_constant_buffer cb = { .user_buffer = constants,
                                            .buffer_size = sizeof(constants) };
   const struct pipe_shader_buffer sb = {
      .buffer = buf->mem->buffer,
      .buffer_offset = (unsigned)(buf->offset + r->bufferOffset),
      .buffer_size = (unsigned)((VkDeviceSize)row_len * rows * layers * 16),
   };
   struct pipe_image_view iv = {
      .resource = img->res,
      .format = PIPE_FORMAT_R32G32B32A32_UINT,
      .access = to_image ? PIPE_IMAGE_ACCESS_WRITE : PIPE_IMAGE_ACCESS_READ,
      .shader_access = to_image ? PIPE_IMAGE_ACCESS_WRITE : PIPE_IMAGE_ACCESS_READ,
   };
   struct pipe_grid_info info = {
      .work_dim = 3,
      .block = { 8, 8, 1 },
      .grid = { DIV_ROUND_UP(r->imageExtent.width, 8), DIV_ROUND_UP(r->imageExtent.height, 8),
                layers },
   };
   void *cs = copy16_program(x, to_image, kind);

   if (!cs) {
      mesa_loge("sgxv: the 16-byte copy program refused by the GL driver");
      return vk_errorf(NULL, VK_ERROR_DEVICE_LOST, "the 16-byte copy program refused");
   }
   iv.u.tex.level = sub->mipLevel;
   iv.u.tex.first_layer = 0;
   iv.u.tex.last_layer = volume ? u_minify(img->templ.depth0, sub->mipLevel) - 1 :
                                  image_layers(img) - 1;
   x->pctx->bind_compute_state(x->pctx, cs);
   x->pctx->set_constant_buffer(x->pctx, MESA_SHADER_COMPUTE, 0, &cb);
   x->pctx->set_shader_buffers(x->pctx, MESA_SHADER_COMPUTE, 0, 1, &sb, to_image ? 0 : 1);
   x->pctx->set_shader_images(x->pctx, MESA_SHADER_COMPUTE, 0, 1, 0, &iv);
   x->bound_ssbos[MESA_SHADER_COMPUTE] = MAX2(x->bound_ssbos[MESA_SHADER_COMPUTE], 1u);
   x->bound_images[MESA_SHADER_COMPUTE] = MAX2(x->bound_images[MESA_SHADER_COMPUTE], 1u);
   x->pctx->launch_grid(x->pctx, &info);
   x->dirty_compute = true;
   x->dirty_sets[BIND_GRAPHICS] = x->dirty_sets[BIND_COMPUTE] = 0xff;
   return VK_SUCCESS;
}

/* Copies between buffers and ETC2 or EAC images: the blocks between the buffer and the
 * level's shadow on the 2D unit (an R32 texel each 4 bytes of a block), and each layer a copy
 * wrote decoded into the image on the GPU (psp2sgx_etc2_upload) */
static VkResult
copy_buffer_blocks(struct exec *x, struct sgxv_buffer *buf, struct sgxv_image_plane *img,
                   const VkBufferImageCopy2 *r, bool to_image)
{
   struct psp2sgx_context *ctx = psp2sgx_context(x->pctx);
   struct psp2sgx_resource *rsc = psp2sgx_resource(img->res);
   const VkImageSubresourceLayers *sub = &r->imageSubresource;
   const unsigned bw = util_format_get_blockwidth(img->templ.format);
   const unsigned bh = util_format_get_blockheight(img->templ.format);
   const unsigned words = util_format_get_blocksize(img->templ.format) / 4;
   const uint32_t row =
      DIV_ROUND_UP(r->bufferRowLength ? r->bufferRowLength : r->imageExtent.width, bw) * words * 4;
   const uint32_t rows =
      DIV_ROUND_UP(r->bufferImageHeight ? r->bufferImageHeight : r->imageExtent.height, bh);
   struct pipe_resource *shadow = psp2sgx_etc_shadow(ctx, rsc, sub->mipLevel);

   if (!shadow) {
      mesa_loge("sgxv: no memory for a compressed level's blocks");
      return vk_errorf(NULL, VK_ERROR_OUT_OF_DEVICE_MEMORY, "no memory for a compressed level");
   }
   assert(!(r->imageOffset.x % bw) && !(r->imageOffset.y % bh));
   for (unsigned l = 0; l < sub->layerCount; l++) {
      const struct psp2sgx_resource *s = psp2sgx_resource(shadow);
      const unsigned layer = sub->baseArrayLayer + l;
      const struct psp2sgx_ptla_surface bs = { buf->mem->bo, 0, row, PSP2SGX_PTLA_STRIDED };
      const struct psp2sgx_ptla_surface ss = {
         s->bo, s->offset[0] + layer * s->slice_size[0], s->stride[0], PSP2SGX_PTLA_STRIDED,
      };
      const uint32_t at = (uint32_t)(buf->offset + r->bufferOffset + (VkDeviceSize)l * row * rows);
      bool ok = rect_copy(x, 4, &bs, at, &ss, r->imageOffset.x / bw * words, r->imageOffset.y / bh,
                          DIV_ROUND_UP(r->imageExtent.width, bw) * words,
                          DIV_ROUND_UP(r->imageExtent.height, bh), to_image);

      if (ok && to_image)
         ok = (rsc->etc2 ? psp2sgx_etc2_upload : psp2sgx_blocks_upload)(ctx, rsc, sub->mipLevel,
                                                                      layer);
      if (!ok)
         return vk_errorf(NULL, VK_ERROR_DEVICE_LOST, "an ETC2 copy refused by the kernel");
   }
   return VK_SUCCESS;
}

/* The copies of a packed depth-stencil image the 2D unit cannot make */
enum zs_mode { ZS_STENCIL_OUT, ZS_DEPTH_IN, ZS_STENCIL_IN, ZS_MODES };

/* A program for a packed D24S8 image's copies (the depth the low 24 bits of a word, the stencil
 * the top 8), on the image as R32_UINT words. Constant buffer 0: the region's x, y and first
 * layer; its width, height, and the buffer's row length and rows, in texels; its layers and
 * the buffer words it covers. The stencil out: an invocation a buffer word (64 a group), each
 * byte the texel it is in the buffer's rows, the bytes outside the region kept. In: an
 * invocation a texel (8x8 groups), the other part of its word kept */
static void *
zs_program(struct exec *x, enum zs_mode mode, bool array)
{
   void **cso = &x->dev->zs_copy[mode][array];
   nir_builder b;
   nir_def *id, *at, *size, *more, *zero, *word;
   struct pipe_compute_state state = { .ir_type = PIPE_SHADER_IR_NIR };

   if (*cso)
      return *cso;
   b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, sgx_nir_options(), "sgxv zs copy");
   b.shader->info.workgroup_size[0] = mode == ZS_STENCIL_OUT ? 64 : 8;
   b.shader->info.workgroup_size[1] = mode == ZS_STENCIL_OUT ? 1 : 8;
   b.shader->info.workgroup_size[2] = 1;
   id = nir_load_global_invocation_id(&b, 32);
   at = nir_load_uniform(&b, 4, 32, nir_imm_int(&b, 0), .base = 0, .range = 1,
                         .dest_type = nir_type_uint32);
   size = nir_load_uniform(&b, 4, 32, nir_imm_int(&b, 0), .base = 1, .range = 1,
                           .dest_type = nir_type_uint32);
   more = nir_load_uniform(&b, 4, 32, nir_imm_int(&b, 0), .base = 2, .range = 1,
                           .dest_type = nir_type_uint32);
   zero = nir_imm_int(&b, 0);
#define ZS_IMAGE(op, ...) \
   op(&b, __VA_ARGS__, .image_dim = GLSL_SAMPLER_DIM_2D, .image_array = array, \
      .format = PIPE_FORMAT_R32_UINT)
   if (mode == ZS_STENCIL_OUT) {
      nir_def *w = nir_channel(&b, id, 0);

      nir_push_if(&b, nir_ult(&b, w, nir_channel(&b, more, 1)));
      word = nir_load_ssbo(&b, 1, 32, zero, nir_ishl_imm(&b, w, 2), .align_mul = 4);
      for (unsigned k = 0; k < 4; k++) {
         nir_def *j = nir_iadd_imm(&b, nir_ishl_imm(&b, w, 2), k);
         nir_def *t = nir_udiv(&b, j, nir_channel(&b, size, 2));
         nir_def *xx = nir_umod(&b, j, nir_channel(&b, size, 2));
         nir_def *yy = nir_umod(&b, t, nir_channel(&b, size, 3));
         nir_def *zz = nir_udiv(&b, t, nir_channel(&b, size, 3));
         nir_def *inside = nir_iand(&b, nir_iand(&b, nir_ult(&b, xx, nir_channel(&b, size, 0)),
                                                 nir_ult(&b, yy, nir_channel(&b, size, 1))),
                                    nir_ult(&b, zz, nir_channel(&b, more, 0)));
         nir_def *coord = nir_vec4(&b, nir_iadd(&b, nir_channel(&b, at, 0), xx),
                                   nir_iadd(&b, nir_channel(&b, at, 1), yy),
                                   nir_iadd(&b, nir_channel(&b, at, 2), zz), zero);
         nir_def *v = ZS_IMAGE(nir_image_load, 4, 32, zero, coord, nir_undef(&b, 1, 32), zero,
                               .access = ACCESS_NON_WRITEABLE, .dest_type = nir_type_uint32);
         nir_def *s = nir_ishl_imm(&b, nir_ushr_imm(&b, nir_channel(&b, v, 0), 24), 8 * k);

         word = nir_bcsel(&b, inside,
                          nir_ior(&b, nir_iand_imm(&b, word, ~(0xffu << (8 * k))), s), word);
      }
      nir_store_ssbo(&b, word, zero, nir_ishl_imm(&b, w, 2), .write_mask = 0x1, .align_mul = 4);
      nir_pop_if(&b, NULL);
   } else {
      nir_def *coord, *j, *old, *v;

      nir_push_if(&b, nir_iand(&b, nir_ult(&b, nir_channel(&b, id, 0), nir_channel(&b, size, 0)),
                               nir_ult(&b, nir_channel(&b, id, 1), nir_channel(&b, size, 1))));
      coord = nir_vec4(&b, nir_iadd(&b, nir_channel(&b, at, 0), nir_channel(&b, id, 0)),
                       nir_iadd(&b, nir_channel(&b, at, 1), nir_channel(&b, id, 1)),
                       nir_iadd(&b, nir_channel(&b, at, 2), nir_channel(&b, id, 2)), zero);
      j = nir_iadd(&b, nir_imul(&b, nir_iadd(&b, nir_imul(&b, nir_channel(&b, id, 2),
                                                           nir_channel(&b, size, 3)),
                                                  nir_channel(&b, id, 1)),
                                nir_channel(&b, size, 2)),
                   nir_channel(&b, id, 0));
      old = nir_channel(&b, ZS_IMAGE(nir_image_load, 4, 32, zero, coord, nir_undef(&b, 1, 32),
                                     zero, .access = 0, .dest_type = nir_type_uint32), 0);
      if (mode == ZS_DEPTH_IN) {
         v = nir_load_ssbo(&b, 1, 32, zero, nir_ishl_imm(&b, j, 2), .align_mul = 4);
         word = nir_ior(&b, nir_iand_imm(&b, old, 0xff000000u), nir_iand_imm(&b, v, 0xffffffu));
      } else {
         v = nir_load_ssbo(&b, 1, 32, zero, nir_iand_imm(&b, j, ~3u), .align_mul = 4);
         v = nir_iand_imm(&b, nir_ushr(&b, v, nir_ishl_imm(&b, nir_iand_imm(&b, j, 3), 3)), 0xff);
         word = nir_ior(&b, nir_iand_imm(&b, old, 0xffffffu), nir_ishl_imm(&b, v, 24));
      }
      ZS_IMAGE(nir_image_store, zero, coord, nir_undef(&b, 1, 32),
               nir_vec4(&b, word, zero, zero, zero), zero, .access = 0,
               .src_type = nir_type_uint32);
      nir_pop_if(&b, NULL);
   }
#undef ZS_IMAGE
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   b.shader->info.num_images = 1;
   b.shader->info.num_ssbos = 1;
   BITSET_SET(b.shader->info.images_used, 0);
   b.shader->num_uniforms = 3;
   state.prog = b.shader;
   *cso = x->pctx->create_compute_state(x->pctx, &state);
   return *cso;
}

/* A packed D24S8 image's copy by zs_program; the replay's compute bindings made again for its
 * next dispatch and draw */
static VkResult
zs_copy(struct exec *x, struct sgxv_buffer *buf, struct sgxv_image_plane *img,
        const VkBufferImageCopy2 *r, enum zs_mode mode)
{
   const VkImageSubresourceLayers *sub = &r->imageSubresource;
   const bool array = img->templ.target != PIPE_TEXTURE_2D;
   const uint32_t row_len = r->bufferRowLength ? r->bufferRowLength : r->imageExtent.width;
   const uint32_t rows = r->bufferImageHeight ? r->bufferImageHeight : r->imageExtent.height;
   const unsigned bytes = mode == ZS_DEPTH_IN ? 4 : 1;
   /* the bytes from the region's first in the buffer to past its last */
   const uint32_t span = (row_len * (rows * (sub->layerCount - 1) + r->imageExtent.height - 1) +
                          r->imageExtent.width) * bytes;
   const uint32_t words = DIV_ROUND_UP(span, 4);
   const uint32_t constants[12] = {
      (uint32_t)r->imageOffset.x, (uint32_t)r->imageOffset.y, array ? sub->baseArrayLayer : 0, 0,
      r->imageExtent.width, r->imageExtent.height, row_len, rows,
      sub->layerCount, words, 0, 0,
   };
   const struct pipe_constant_buffer cb = { .user_buffer = constants,
                                            .buffer_size = sizeof(constants) };
   const struct pipe_shader_buffer sb = {
      .buffer = buf->mem->buffer,
      .buffer_offset = (unsigned)(buf->offset + r->bufferOffset),
      .buffer_size = words * 4,
   };
   struct pipe_image_view iv = {
      .resource = img->res,
      .format = PIPE_FORMAT_R32_UINT,
      .access = mode == ZS_STENCIL_OUT ? PIPE_IMAGE_ACCESS_READ : PIPE_IMAGE_ACCESS_READ_WRITE,
      .shader_access = mode == ZS_STENCIL_OUT ? PIPE_IMAGE_ACCESS_READ
                                              : PIPE_IMAGE_ACCESS_READ_WRITE,
   };
   struct pipe_grid_info info = { .work_dim = 3 };
   void *cs = zs_program(x, mode, array);

   assert(r->bufferOffset % 4 == 0);
   if (!cs) {
      mesa_loge("sgxv: a depth-stencil copy program refused by the GL driver");
      return vk_errorf(NULL, VK_ERROR_DEVICE_LOST, "a depth-stencil copy program refused");
   }
   if (mode == ZS_STENCIL_OUT) {
      info.block[0] = 64;
      info.block[1] = info.block[2] = 1;
      info.grid[0] = DIV_ROUND_UP(words, 64);
      info.grid[1] = info.grid[2] = 1;
   } else {
      info.block[0] = info.block[1] = 8;
      info.block[2] = 1;
      info.grid[0] = DIV_ROUND_UP(r->imageExtent.width, 8);
      info.grid[1] = DIV_ROUND_UP(r->imageExtent.height, 8);
      info.grid[2] = sub->layerCount;
   }
   iv.u.tex.level = sub->mipLevel;
   iv.u.tex.first_layer = 0;
   iv.u.tex.last_layer = image_layers(img) - 1;
   x->pctx->bind_compute_state(x->pctx, cs);
   x->pctx->set_constant_buffer(x->pctx, MESA_SHADER_COMPUTE, 0, &cb);
   x->pctx->set_shader_buffers(x->pctx, MESA_SHADER_COMPUTE, 0, 1, &sb,
                               mode == ZS_STENCIL_OUT ? 1 : 0);
   x->pctx->set_shader_images(x->pctx, MESA_SHADER_COMPUTE, 0, 1, 0, &iv);
   x->bound_ssbos[MESA_SHADER_COMPUTE] = MAX2(x->bound_ssbos[MESA_SHADER_COMPUTE], 1u);
   x->bound_images[MESA_SHADER_COMPUTE] = MAX2(x->bound_images[MESA_SHADER_COMPUTE], 1u);
   x->pctx->launch_grid(x->pctx, &info);
   x->dirty_compute = true;
   x->dirty_sets[BIND_GRAPHICS] = x->dirty_sets[BIND_COMPUTE] = 0xff;
   return VK_SUCCESS;
}

/* Copies between buffers and depth or stencil images, in the rows the ISP loads and stores
 * (psp2sgx_resource.h): the depth as its words (D24's top byte, the stencil's, undefined in a
 * buffer), Z32_FLOAT_S8X24's stencil from its plane of bytes. A packed D24S8's stencil (every
 * fourth byte: the 2D unit's narrow columns hung it) and depth uploads there (the stencil
 * kept) by zs_copy. An upload's depth is what the next render loads */
static VkResult
copy_buffer_depth(struct exec *x, struct sgxv_buffer *buf, struct sgxv_image_plane *img,
                  const VkBufferImageCopy2 *r, bool to_image)
{
   struct psp2sgx_resource *rsc = psp2sgx_resource(img->res);
   const VkImageSubresourceLayers *sub = &r->imageSubresource;
   const enum pipe_format format = img->templ.format;
   const bool stencil = sub->aspectMask == VK_IMAGE_ASPECT_STENCIL_BIT;
   const unsigned bytes = stencil ? 1 : rsc->cpp;
   const uint32_t row = (r->bufferRowLength ? r->bufferRowLength : r->imageExtent.width) * bytes;
   const uint32_t rows = r->bufferImageHeight ? r->bufferImageHeight : r->imageExtent.height;
   const unsigned level = sub->mipLevel;

   assert(sub->aspectMask == VK_IMAGE_ASPECT_DEPTH_BIT || stencil);
   if (to_image)
      rsc->zs_valid = true;
   if (stencil && !rsc->stencil_offset)
      return zs_copy(x, buf, img, r, to_image ? ZS_STENCIL_IN : ZS_STENCIL_OUT);
   if (!stencil && to_image && util_format_has_stencil(util_format_description(format)) &&
       !rsc->stencil_offset)
      return zs_copy(x, buf, img, r, ZS_DEPTH_IN);
   assert(!stencil || (level == 0 && sub->layerCount == 1));
   for (unsigned l = 0; l < sub->layerCount; l++) {
      const struct psp2sgx_ptla_surface bs = { buf->mem->bo, 0, row, PSP2SGX_PTLA_STRIDED };
      const struct psp2sgx_ptla_surface is = stencil ?
         (struct psp2sgx_ptla_surface){ rsc->bo, rsc->stencil_offset, rsc->stencil_stride,
                                        PSP2SGX_PTLA_STRIDED } :
         (struct psp2sgx_ptla_surface){ rsc->bo, rsc->offset[level] +
                                                    (sub->baseArrayLayer + l) *
                                                    rsc->slice_size[level],
                                        rsc->stride[level], PSP2SGX_PTLA_STRIDED };
      const uint32_t at = (uint32_t)(buf->offset + r->bufferOffset + (VkDeviceSize)l * row * rows);

      if (!rect_copy(x, bytes, &bs, at, &is, r->imageOffset.x, r->imageOffset.y,
                     r->imageExtent.width, r->imageExtent.height, to_image))
         return vk_errorf(NULL, VK_ERROR_DEVICE_LOST, "a 2D copy refused by the kernel");
   }
   return VK_SUCCESS;
}

/* Copies between buffers and images on the 2D unit: each layer (a 3D image's each slice) of
 * a strided level, a cube's faces through their linear copies */
static VkResult
copy_buffer_image(struct exec *x, struct sgxv_buffer *buf, struct sgxv_image *image,
                  const VkBufferImageCopy2 *r, bool to_image)
{
   const VkImageSubresourceLayers *sub = &r->imageSubresource;
   struct sgxv_image_plane *img = sgxv_image_plane(image, sub->aspectMask);
   struct psp2sgx_resource *rsc = psp2sgx_resource(img->res);
   const unsigned bytes = util_format_get_blocksize(img->templ.format);
   const unsigned level = sub->mipLevel;
   const uint32_t row = (r->bufferRowLength ? r->bufferRowLength : r->imageExtent.width) * bytes;
   const uint32_t rows = r->bufferImageHeight ? r->bufferImageHeight : r->imageExtent.height;
   const bool volume = img->templ.target == PIPE_TEXTURE_3D;
   const unsigned n = volume ? r->imageExtent.depth : sub->layerCount;
   const unsigned first = volume ? (unsigned)r->imageOffset.z : sub->baseArrayLayer;

   if (rsc->blocks || rsc->etc2)
      return copy_buffer_blocks(x, buf, img, r, to_image);
   if (sub->aspectMask & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT))
      return copy_buffer_depth(x, buf, img, r, to_image);
   if (util_format_is_compressed(img->templ.format) ||
       !(sub->aspectMask & (VK_IMAGE_ASPECT_COLOR_BIT | VK_IMAGE_ASPECT_PLANE_0_BIT |
                            VK_IMAGE_ASPECT_PLANE_1_BIT | VK_IMAGE_ASPECT_PLANE_2_BIT)))
      return unsupported("copies between buffers and compressed or depth images");
   if (rsc->planes) {
      if (rsc->twiddled)
         return unsupported("copies between buffers and cubes of 16-byte texels");
      return copy16(x, buf, img, r, to_image);
   }
   assert(bytes <= 4 ? psp2sgx_ptla_copies(bytes) : bytes % 4 == 0 && bytes <= 12);
   for (unsigned l = 0; l < n; l++) {
      const struct psp2sgx_ptla_surface bs = { buf->mem->bo, 0, row, PSP2SGX_PTLA_STRIDED };
      const uint32_t at = (uint32_t)(buf->offset + r->bufferOffset + (VkDeviceSize)l * row * rows);
      bool ok;

      if (rsc->twiddled) {
         ok = twiddled_rect(x, img, level, first + l, &bs, at, r->imageOffset.x,
                            r->imageOffset.y, r->imageExtent.width, r->imageExtent.height,
                            to_image);
      } else {
         const struct psp2sgx_ptla_surface is = {
            rsc->bo, rsc->offset[level] + (first + l) * rsc->slice_size[level],
            rsc->stride[level], PSP2SGX_PTLA_STRIDED,
         };

         ok = rect_copy(x, bytes, &bs, at, &is, r->imageOffset.x, r->imageOffset.y,
                        r->imageExtent.width, r->imageExtent.height, to_image);
      }
      if (!ok)
         return vk_errorf(NULL, VK_ERROR_DEVICE_LOST, "a 2D copy refused by the kernel");
   }
   return VK_SUCCESS;
}

static VkResult
copy_image(struct exec *x, const VkCopyImageInfo2 *info)
{
   VK_FROM_HANDLE(sgxv_image, src, info->srcImage);
   VK_FROM_HANDLE(sgxv_image, dst, info->dstImage);

   /* a 3D image's slices as layers: z from the offset, the extent's depth (a 2D array's
    * layers to a 3D image's slices and back, VK_KHR_maintenance1) */
   const bool src3d = src->vk.image_type == VK_IMAGE_TYPE_3D;
   const bool dst3d = dst->vk.image_type == VK_IMAGE_TYPE_3D;

   for (uint32_t i = 0; i < info->regionCount; i++) {
      const VkImageCopy2 *r = &info->pRegions[i];
      struct pipe_box box;

      u_box_3d(r->srcOffset.x, r->srcOffset.y,
               src3d ? r->srcOffset.z : (int)r->srcSubresource.baseArrayLayer,
               r->extent.width, r->extent.height,
               src3d ? (int)r->extent.depth : (int)r->srcSubresource.layerCount, &box);
      x->pctx->resource_copy_region(x->pctx,
                                    sgxv_image_plane(dst, r->dstSubresource.aspectMask)->res,
                                    r->dstSubresource.mipLevel, r->dstOffset.x, r->dstOffset.y,
                                    dst3d ? (unsigned)r->dstOffset.z :
                                            r->dstSubresource.baseArrayLayer,
                                    sgxv_image_plane(src, r->srcSubresource.aspectMask)->res,
                                    r->srcSubresource.mipLevel, &box);
   }
   return VK_SUCCESS;
}

static VkResult
blit_image(struct exec *x, const VkBlitImageInfo2 *info)
{
   VK_FROM_HANDLE(sgxv_image, src, info->srcImage);
   VK_FROM_HANDLE(sgxv_image, dst, info->dstImage);

   for (uint32_t i = 0; i < info->regionCount; i++) {
      const VkImageBlit2 *r = &info->pRegions[i];
      const VkOffset3D *so = r->srcOffsets, *d = r->dstOffsets;
      struct pipe_blit_info b = {
         .dst.resource = dst->planes[0].res,
         .dst.level = r->dstSubresource.mipLevel,
         .dst.format = dst->planes[0].templ.format,
         .src.resource = src->planes[0].res,
         .src.level = r->srcSubresource.mipLevel,
         .src.format = src->planes[0].templ.format,
         .mask = (r->srcSubresource.aspectMask & VK_IMAGE_ASPECT_COLOR_BIT ? PIPE_MASK_RGBA : 0) |
                 (r->srcSubresource.aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT ? PIPE_MASK_Z : 0) |
                 (r->srcSubresource.aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT ? PIPE_MASK_S : 0),
         .filter = info->filter == VK_FILTER_LINEAR ? PIPE_TEX_FILTER_LINEAR
                                                    : PIPE_TEX_FILTER_NEAREST,
      };
      /* a flip in the destination as one in the source (only a source box may be negative);
       * a 3D image's z range from the offsets, an array's from its layers */
      const bool fx = (d[1].x < d[0].x) != (so[1].x < so[0].x);
      const bool fy = (d[1].y < d[0].y) != (so[1].y < so[0].y);
      const bool fz = (d[1].z < d[0].z) != (so[1].z < so[0].z);
      const int sx0 = MIN2(so[0].x, so[1].x), sx1 = MAX2(so[0].x, so[1].x);
      const int sy0 = MIN2(so[0].y, so[1].y), sy1 = MAX2(so[0].y, so[1].y);
      const int sz0 = MIN2(so[0].z, so[1].z), sz1 = MAX2(so[0].z, so[1].z);
      const bool s3d = src->vk.image_type == VK_IMAGE_TYPE_3D;
      const bool d3d = dst->vk.image_type == VK_IMAGE_TYPE_3D;

      u_box_3d(MIN2(d[0].x, d[1].x), MIN2(d[0].y, d[1].y),
               d3d ? MIN2(d[0].z, d[1].z) : (int)r->dstSubresource.baseArrayLayer,
               abs(d[1].x - d[0].x), abs(d[1].y - d[0].y),
               d3d ? abs(d[1].z - d[0].z) : (int)r->dstSubresource.layerCount, &b.dst.box);
      u_box_3d(fx ? sx1 : sx0, fy ? sy1 : sy0,
               s3d ? (fz ? sz1 : sz0) : (int)r->srcSubresource.baseArrayLayer,
               fx ? sx0 - sx1 : sx1 - sx0, fy ? sy0 - sy1 : sy1 - sy0,
               s3d ? (fz ? sz0 - sz1 : sz1 - sz0) : (int)r->srcSubresource.layerCount,
               &b.src.box);
      x->pctx->blit(x->pctx, &b);
   }
   return VK_SUCCESS;
}

/* A resolve: the GL driver's resolving blit (a program's average of a texture's kept samples,
 * or a copy of the PBE's averaged pixels) for each region */
static void
resolve_image(struct exec *x, const VkResolveImageInfo2 *info)
{
   VK_FROM_HANDLE(sgxv_image, src, info->srcImage);
   VK_FROM_HANDLE(sgxv_image, dst, info->dstImage);

   for (uint32_t i = 0; i < info->regionCount; i++) {
      const VkImageResolve2 *r = &info->pRegions[i];
      struct pipe_blit_info b = {
         .dst.resource = dst->planes[0].res,
         .dst.level = r->dstSubresource.mipLevel,
         .dst.format = dst->planes[0].templ.format,
         .src.resource = src->planes[0].res,
         .src.level = r->srcSubresource.mipLevel,
         .src.format = src->planes[0].templ.format,
         .mask = PIPE_MASK_RGBA,
         .filter = PIPE_TEX_FILTER_NEAREST,
      };

      u_box_3d(r->dstOffset.x, r->dstOffset.y, r->dstSubresource.baseArrayLayer,
               r->extent.width, r->extent.height, r->dstSubresource.layerCount, &b.dst.box);
      u_box_3d(r->srcOffset.x, r->srcOffset.y, r->srcSubresource.baseArrayLayer,
               r->extent.width, r->extent.height, r->srcSubresource.layerCount, &b.src.box);
      x->pctx->blit(x->pctx, &b);
   }
}

static void
clear_color_image(struct exec *x, const struct vk_cmd_clear_color_image *c)
{
   VK_FROM_HANDLE(sgxv_image, image, c->image);
   /* not a multi-planar image (Y'CbCr formats are not cleared) */
   struct sgxv_image_plane *img = &image->planes[0];
   struct pipe_screen *screen = x->dev->pscreen;
   enum pipe_format format = img->templ.format;
   union pipe_color_union color;

   memcpy(&color, c->color, sizeof(color));
   /* a format the GPU renders no target of (snorm, 16-bit unorm, the packed orders, R9G9B9E5,
    * BGRA integers): the texel's bits through a UINT view of its size, which it does */
   if (!screen->is_format_supported(screen, format, PIPE_TEXTURE_2D, 0, 0,
                                    PIPE_BIND_RENDER_TARGET)) {
      static const enum pipe_format views[17] = {
         [1] = PIPE_FORMAT_R8_UINT, [2] = PIPE_FORMAT_R16_UINT, [4] = PIPE_FORMAT_R32_UINT,
         [8] = PIPE_FORMAT_R32G32_UINT, [16] = PIPE_FORMAT_R32G32B32A32_UINT,
      };
      const unsigned size = util_format_get_blocksize(format);
      uint32_t bits[4] = {0};

      assert(size <= 16 && views[size] != PIPE_FORMAT_NONE);
      /* the colour's floats or integers, as the format takes them */
      util_format_pack_rgba(format, bits, &color, 1);
      memset(&color, 0, sizeof(color));
      memcpy(color.ui, bits, size);
      format = views[size];
   }
   for (uint32_t i = 0; i < c->range_count; i++) {
      const VkImageSubresourceRange *r = &c->ranges[i];
      const uint32_t levels = vk_image_subresource_level_count(&image->vk, r);
      const uint32_t layers = vk_image_subresource_layer_count(&image->vk, r);

      for (uint32_t l = r->baseMipLevel; l < r->baseMipLevel + levels; l++) {
         /* a 3D image's level: every slice of it */
         const bool volume = img->templ.target == PIPE_TEXTURE_3D;
         const uint32_t first = volume ? 0 : r->baseArrayLayer;
         const uint32_t count = volume ? u_minify(img->templ.depth0, l) : layers;

         for (uint32_t a = first; a < first + count; a++) {
            struct pipe_surface surf = {
               .format = format, .texture = img->res, .level = l,
               .first_layer = (uint16_t)a, .last_layer = (uint16_t)a,
            };

            x->pctx->clear_render_target(x->pctx, &surf, &color, 0, 0,
                                         u_minify(img->templ.width0, l),
                                         u_minify(img->templ.height0, l), false);
         }
      }
   }
}

static void
clear_depth_stencil_image(struct exec *x, const struct vk_cmd_clear_depth_stencil_image *c)
{
   VK_FROM_HANDLE(sgxv_image, image, c->image);
   struct sgxv_image_plane *img = &image->planes[0];

   for (uint32_t i = 0; i < c->range_count; i++) {
      const VkImageSubresourceRange *r = &c->ranges[i];
      const unsigned flags = (r->aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT ? PIPE_CLEAR_DEPTH : 0) |
                             (r->aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT ? PIPE_CLEAR_STENCIL : 0);
      const uint32_t levels = vk_image_subresource_level_count(&image->vk, r);
      const uint32_t layers = vk_image_subresource_layer_count(&image->vk, r);

      for (uint32_t l = r->baseMipLevel; l < r->baseMipLevel + levels; l++) {
         for (uint32_t a = r->baseArrayLayer; a < r->baseArrayLayer + layers; a++) {
            struct pipe_surface surf = {
               .format = img->templ.format, .texture = img->res, .level = l,
               .first_layer = (uint16_t)a, .last_layer = (uint16_t)a,
            };

            x->pctx->clear_depth_stencil(x->pctx, &surf, flags, c->depth_stencil->depth,
                                         c->depth_stencil->stencil, 0, 0,
                                         u_minify(img->templ.width0, l),
                                         u_minify(img->templ.height0, l), false);
         }
      }
   }
}

/* In a render: the bound attachments' rectangles, scissored */
static void
clear_attachments(struct exec *x, const struct vk_cmd_clear_attachments *c)
{
   for (uint32_t r = 0; r < c->rect_count; r++) {
      const VkRect2D *rect = &c->rects[r].rect;
      const struct pipe_scissor_state sc = {
         .minx = (uint16_t)rect->offset.x,
         .miny = (uint16_t)rect->offset.y,
         .maxx = (uint16_t)(rect->offset.x + rect->extent.width),
         .maxy = (uint16_t)(rect->offset.y + rect->extent.height),
      };

      for (uint32_t i = 0; i < c->attachment_count; i++) {
         const VkClearAttachment *a = &c->attachments[i];

         if (a->aspectMask & VK_IMAGE_ASPECT_COLOR_BIT) {
            union pipe_color_union color;

            memcpy(&color, &a->clearValue.color, sizeof(color));
            x->pctx->clear(x->pctx, PIPE_CLEAR_COLOR0 << a->colorAttachment, 0xffffffff, 0xff,
                           &sc, &color, 0, 0);
         } else {
            const unsigned flags =
               (a->aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT ? PIPE_CLEAR_DEPTH : 0) |
               (a->aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT ? PIPE_CLEAR_STENCIL : 0);

            x->pctx->clear(x->pctx, flags, 0, 0xff, &sc, NULL, a->clearValue.depthStencil.depth,
                           a->clearValue.depthStencil.stencil);
         }
      }
   }
}

/* Indirect draws: the GL driver's, one a call (an indexed one's start the bound offset) */
static VkResult
draw_indirect(struct exec *x, const struct vk_cmd_draw_indirect *c, bool indexed)
{
   VK_FROM_HANDLE(sgxv_buffer, buf, c->buffer);
   struct pipe_draw_info info = {
      .mode = x->prim,
      .instance_count = 1,
   };
   struct pipe_draw_start_count_bias d = {0};
   VkResult result;

   if (indexed) {
      const unsigned size = x->ib.type == VK_INDEX_TYPE_UINT32 ? 4 : 2;
      const VkDeviceSize at = x->ib.buffer->offset + x->ib.offset;

      assert(x->ib.type == VK_INDEX_TYPE_UINT16 || x->ib.type == VK_INDEX_TYPE_UINT32);
      assert(at % size == 0);
      info.index_size = size;
      info.index.resource = x->ib.buffer->mem->buffer;
      d.start = (unsigned)(at / size);
   }
   result = prepare_draw(x);
   for (uint32_t i = 0; i < c->draw_count && result == VK_SUCCESS; i++) {
      const struct pipe_draw_indirect_info ind = {
         .buffer = buf->mem->buffer,
         .offset = (unsigned)(buf->offset + c->offset + (VkDeviceSize)i * c->stride),
         .draw_count = 1,
         .stride = c->stride,
      };

      x->pctx->draw_vbo(x->pctx, &info, 0, &ind, &d, 1);
   }
   return result;
}

static struct pipe_query *
query(struct exec *x, struct sgxv_query_pool *pool, uint32_t q)
{
   if (!pool->queries[q])
      pool->queries[q] = x->pctx->create_query(x->pctx, PIPE_QUERY_OCCLUSION_COUNTER, 0);
   return pool->queries[q];
}

/* Results written where later commands read them: the GPU's work before taken (a CPU wait),
 * the buffer's earlier writers ended */
static VkResult
copy_query_results(struct exec *x, const struct vk_cmd_copy_query_pool_results *c)
{
   VK_FROM_HANDLE(sgxv_query_pool, pool, c->query_pool);
   VK_FROM_HANDLE(sgxv_buffer, buf, c->dst_buffer);
   const bool wide = c->flags & VK_QUERY_RESULT_64_BIT;
   uint8_t *map;

   x->pctx->flush(x->pctx, NULL, 0);
   if (!psp2sgx_bo_wait(buf->mem->bo, PSP2SGX_BO_WAIT_WRITE, OS_TIMEOUT_INFINITE))
      return vk_errorf(NULL, VK_ERROR_DEVICE_LOST, "a query copy's buffer wait");
   map = psp2sgx_bo_map(buf->mem->bo);
   if (!map)
      return vk_error(x->dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   map += buf->offset + c->dst_offset;
   for (uint32_t i = 0; i < c->query_count; i++) {
      const uint32_t q = c->first_query + i;
      const bool available = sgxv_query_result(x->dev, pool, q, true);
      uint8_t *out = map + c->stride * i;

      if (available || (c->flags & VK_QUERY_RESULT_PARTIAL_BIT)) {
         if (wide)
            ((uint64_t *)out)[0] = available ? pool->results[q] : 0;
         else
            ((uint32_t *)out)[0] = available ? (uint32_t)pool->results[q] : 0;
      }
      if (c->flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) {
         if (wide)
            ((uint64_t *)out)[1] = available;
         else
            ((uint32_t *)out)[1] = available;
      }
   }
   return VK_SUCCESS;
}

/* An event a command sets: the value once the work before it has ended (its fence) */
static void
apply_dependency_info(struct exec *x, const VkDependencyInfo *dep)
{
   const VkAccessFlags2 write_mask =
      VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
      VK_ACCESS_2_MEMORY_WRITE_BIT;
   const VkAccessFlags2 gpu_write_mask =
      write_mask | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_TRANSFER_WRITE_BIT;
   const VkPipelineStageFlags2 src_3d =
      VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
      VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
      VK_PIPELINE_STAGE_2_TRANSFER_BIT |
      VK_PIPELINE_STAGE_2_COPY_BIT |
      VK_PIPELINE_STAGE_2_BLIT_BIT |
      VK_PIPELINE_STAGE_2_RESOLVE_BIT |
      VK_PIPELINE_STAGE_2_CLEAR_BIT |
      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
      VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
      VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
   const VkPipelineStageFlags2 dst_ta_img_explicit =
      VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
      VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT |
      VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT |
      VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT |
      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
      VK_PIPELINE_STAGE_2_TRANSFER_BIT |
      VK_PIPELINE_STAGE_2_COPY_BIT |
      VK_PIPELINE_STAGE_2_BLIT_BIT |
      VK_PIPELINE_STAGE_2_CLEAR_BIT;
   const VkPipelineStageFlags2 dst_ta_all =
      VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
      VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
   const VkPipelineStageFlags2 dst_ta =
      dst_ta_img_explicit | dst_ta_all |
      VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
      VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT |
      VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT |
      VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT;
   bool flush_writes = false;
   bool dirty_sa = false;
   bool wait_3d_for_ta = false;
   bool wait_3d_for_ta_img = false;

   for (uint32_t i = 0; i < dep->memoryBarrierCount; i++) {
      const VkMemoryBarrier2 *b = &dep->pMemoryBarriers[i];
      if (b->srcAccessMask & write_mask)
         flush_writes = true;
      if ((b->srcAccessMask & VK_ACCESS_2_HOST_WRITE_BIT) ||
          (b->srcStageMask & VK_PIPELINE_STAGE_2_HOST_BIT))
         dirty_sa = true;
      if ((b->srcStageMask & src_3d) && (b->dstStageMask & dst_ta) &&
          ((b->srcAccessMask & gpu_write_mask) ||
           (b->dstAccessMask & gpu_write_mask)))
         wait_3d_for_ta = true;
   }
   for (uint32_t i = 0; i < dep->bufferMemoryBarrierCount; i++) {
      const VkBufferMemoryBarrier2 *b = &dep->pBufferMemoryBarriers[i];
      if (b->srcAccessMask & write_mask)
         flush_writes = true;
      if ((b->srcAccessMask & VK_ACCESS_2_HOST_WRITE_BIT) ||
          (b->srcStageMask & VK_PIPELINE_STAGE_2_HOST_BIT))
         dirty_sa = true;
      if ((b->srcStageMask & src_3d) && (b->dstStageMask & dst_ta) &&
          ((b->srcAccessMask & gpu_write_mask) ||
           (b->dstAccessMask & gpu_write_mask)))
         wait_3d_for_ta = true;
   }
   for (uint32_t i = 0; i < dep->imageMemoryBarrierCount; i++) {
      const VkImageMemoryBarrier2 *b = &dep->pImageMemoryBarriers[i];
      if (b->srcAccessMask & write_mask)
         flush_writes = true;
      if ((b->srcAccessMask & VK_ACCESS_2_HOST_WRITE_BIT) ||
          (b->srcStageMask & VK_PIPELINE_STAGE_2_HOST_BIT))
         dirty_sa = true;
      if ((b->srcStageMask & src_3d) &&
          ((b->srcAccessMask & gpu_write_mask) ||
           (b->dstAccessMask & gpu_write_mask) ||
           b->oldLayout != b->newLayout)) {
         if (b->dstStageMask & dst_ta_img_explicit)
            wait_3d_for_ta = true;
         else if (b->dstStageMask & dst_ta_all)
            wait_3d_for_ta_img = true;
      }
   }
   if (dirty_sa) {
      struct psp2sgx_context *pctx = psp2sgx_context(x->pctx);
      psp2sgx_mark_dirty_sa_all(pctx);
   }
   if (flush_writes)
      x->pctx->memory_barrier(x->pctx, ~0u);
   if (wait_3d_for_ta || wait_3d_for_ta_img) {
      struct psp2sgx_context *pctx = psp2sgx_context(x->pctx);
      if (pctx->job)
         psp2sgx_flush(pctx, NULL);
      if (wait_3d_for_ta)
         pctx->next_ta_wait_3d = true;
      else
         pctx->next_ta_wait_3d_img = true;
   }
}

static void
set_event(struct exec *x, VkEvent _event, uint32_t value)
{
   VK_FROM_HANDLE(sgxv_event, event, _event);
   struct pipe_screen *screen = x->dev->pscreen;
   struct pipe_fence_handle *fence = NULL, *old;

   x->pctx->flush(x->pctx, &fence, 0);
   mtx_lock(&x->dev->event_lock);
   old = event->fence;
   if (fence) {
      event->fence = fence;
      event->pending = value;
   } else {
      event->fence = NULL;
      event->set = value;
   }
   if (value)
      cnd_broadcast(&x->dev->event_cnd);
   mtx_unlock(&x->dev->event_lock);
   if (old)
      screen->fence_reference(screen, &old, NULL);
}

/* A wait: events set by earlier commands are ordered before it (the queue's jobs end in
 * order); events not yet set wait on event_cnd without holding dev->lock so the host thread
 * can call vkSetEvent() after vkQueueSubmit() returns (submit thread enabled on queues). */
static VkResult
wait_events(struct exec *x, const struct vk_cmd_wait_events2 *c)
{
   for (uint32_t i = 0; i < c->event_count; i++) {
      VK_FROM_HANDLE(sgxv_event, event, c->events[i]);

      mtx_lock(&x->dev->event_lock);
      if (!(event->fence ? event->pending : event->set)) {
         mtx_unlock(&x->dev->event_lock);
         if (psp2sgx_context(x->pctx)->job)
            psp2sgx_flush(psp2sgx_context(x->pctx), NULL);
         /* Acquire event_lock before releasing dev->lock so host_set() cannot slip
          * between the state check and cnd_wait() (lock order: dev->lock -> event_lock). */
         mtx_lock(&x->dev->event_lock);
         simple_mtx_unlock(&x->dev->lock);
         while (!(event->fence ? event->pending : event->set))
            cnd_wait(&x->dev->event_cnd, &x->dev->event_lock);
         mtx_unlock(&x->dev->event_lock);
         simple_mtx_lock(&x->dev->lock);
         /* A host thread may have written mapped UBO memory before calling vkSetEvent(). */
         psp2sgx_mark_dirty_sa_all(psp2sgx_context(x->pctx));
      } else {
         mtx_unlock(&x->dev->event_lock);
      }
      if (c->dependency_infos)
         apply_dependency_info(x, &c->dependency_infos[i]);
   }
   return VK_SUCCESS;
}

static void
unbind(struct exec *x)
{
   struct pipe_context *pctx = x->pctx;

   const unsigned ubo_end = MIN2(x->max_ubo_slot + 1u, (unsigned)SGX_MAX_UBOS);

   /* nothing of the command buffer stays bound: a pipeline may go once it has ended, and
    * memory once nothing uses it */
   for (mesa_shader_stage s = MESA_SHADER_VERTEX; s <= MESA_SHADER_COMPUTE; s++) {
      for (unsigned i = 0; i < ubo_end; i++)
         pctx->set_constant_buffer(pctx, s, i, NULL);
      if (x->bound_samplers[s]) {
         pctx->set_sampler_views(pctx, s, 0, 0, x->bound_samplers[s], NULL);
         pctx->bind_sampler_states(pctx, s, 0, x->bound_samplers[s], NULL);
      }
      if (x->bound_ssbos[s])
         pctx->set_shader_buffers(pctx, s, 0, x->bound_ssbos[s], NULL, 0);
      if (x->bound_images[s])
         pctx->set_shader_images(pctx, s, 0, 0, x->bound_images[s], NULL);
   }
   pctx->set_vertex_buffers(pctx, 0, NULL);
   pctx->bind_compute_state(pctx, NULL);
   pctx->bind_vs_state(pctx, NULL);
   pctx->bind_tcs_state(pctx, NULL);
   pctx->bind_tes_state(pctx, NULL);
   pctx->bind_gs_state(pctx, NULL);
   pctx->bind_fs_state(pctx, NULL);
   pctx->bind_blend_state(pctx, NULL);
   pctx->bind_vertex_elements_state(pctx, NULL);
   pctx->bind_rasterizer_state(pctx, NULL);
   pctx->bind_depth_stencil_alpha_state(pctx, NULL);
   psp2sgx_context(pctx)->vk_ubo_cpu_mask_valid[0] = false;
   psp2sgx_context(pctx)->vk_ubo_cpu_mask_valid[1] = false;
   psp2sgx_context(pctx)->variant_cache_cookie = NULL;
}

static VkResult
replay(struct exec *x, struct sgxv_cmd_buffer *cmd)
{
   VkResult result = VK_SUCCESS;

   list_for_each_entry(struct vk_cmd_queue_entry, e, &cmd->vk.cmd_queue.cmds, cmd_link) {
      switch (e->type) {
      case VK_CMD_BIND_PIPELINE:
         if (e->u.bind_pipeline.pipeline_bind_point == VK_PIPELINE_BIND_POINT_COMPUTE) {
            x->compute = sgxv_pipeline_from_handle(e->u.bind_pipeline.pipeline);
            x->dirty_compute = true;
            x->dirty_sets[BIND_COMPUTE] = 0xff;
            break;
         }
         assert(e->u.bind_pipeline.pipeline_bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS);
         bind_pipeline(x, sgxv_pipeline_from_handle(e->u.bind_pipeline.pipeline));
         break;
      case VK_CMD_DISPATCH: {
         const uint32_t groups[3] = { e->u.dispatch.group_count_x, e->u.dispatch.group_count_y,
                                      e->u.dispatch.group_count_z };

         result = dispatch(x, groups, NULL, 0);
         break;
      }
      case VK_CMD_DISPATCH_INDIRECT:
         result = dispatch(x, NULL, sgxv_buffer_from_handle(e->u.dispatch_indirect.buffer),
                           e->u.dispatch_indirect.offset);
         break;
      case VK_CMD_SET_VIEWPORT:
         assert(e->u.set_viewport.first_viewport == 0);
         x->viewport = e->u.set_viewport.viewports[0];
         x->dirty_viewport = true;
         break;
      case VK_CMD_SET_SCISSOR:
         assert(e->u.set_scissor.first_scissor == 0);
         x->scissor = e->u.set_scissor.scissors[0];
         x->dirty_viewport = true;
         break;
      case VK_CMD_SET_LINE_WIDTH:
         x->line_width = e->u.set_line_width.line_width;
         x->dirty_rast = true;
         break;
      case VK_CMD_SET_DEPTH_BIAS:
         x->depth_bias.constant = e->u.set_depth_bias.depth_bias_constant_factor;
         x->depth_bias.clamp = e->u.set_depth_bias.depth_bias_clamp;
         x->depth_bias.slope = e->u.set_depth_bias.depth_bias_slope_factor;
         x->dirty_rast = true;
         break;
      case VK_CMD_SET_BLEND_CONSTANTS:
         memcpy(x->blend_constants, e->u.set_blend_constants.blend_constants,
                sizeof(x->blend_constants));
         x->dirty_blend_color = true;
         break;
      case VK_CMD_SET_DEPTH_BOUNDS:
         /* depthBounds is not reported */
         break;
      case VK_CMD_SET_STENCIL_COMPARE_MASK:
         for (unsigned f = 0; f < 2; f++)
            if (e->u.set_stencil_compare_mask.face_mask & BITFIELD_BIT(f))
               x->stencil[f].compare_mask = (uint8_t)e->u.set_stencil_compare_mask.compare_mask;
         x->dirty_dsa = true;
         break;
      case VK_CMD_SET_STENCIL_WRITE_MASK:
         for (unsigned f = 0; f < 2; f++)
            if (e->u.set_stencil_write_mask.face_mask & BITFIELD_BIT(f))
               x->stencil[f].write_mask = (uint8_t)e->u.set_stencil_write_mask.write_mask;
         x->dirty_dsa = true;
         break;
      case VK_CMD_SET_STENCIL_REFERENCE:
         for (unsigned f = 0; f < 2; f++)
            if (e->u.set_stencil_reference.face_mask & BITFIELD_BIT(f))
               x->stencil[f].reference = (uint8_t)e->u.set_stencil_reference.reference;
         x->dirty_stencil_ref = true;
         break;
      case VK_CMD_BIND_DESCRIPTOR_SETS2:
         bind_descriptor_sets(x, e->u.bind_descriptor_sets2.bind_descriptor_sets_info);
         break;
      case VK_CMD_PUSH_DESCRIPTOR_SET2:
         result = push_descriptor_set(x, e->u.push_descriptor_set2.push_descriptor_set_info);
         break;
      case VK_CMD_PUSH_DESCRIPTOR_SET_WITH_TEMPLATE2:
         result = push_descriptor_template(
            x, e->u.push_descriptor_set_with_template2.push_descriptor_set_with_template_info);
         break;
      case VK_CMD_PUSH_CONSTANTS2: {
         const VkPushConstantsInfo *p = e->u.push_constants2.push_constants_info;

         if (p->offset > SGXV_PUSH_CONSTANTS || p->size > SGXV_PUSH_CONSTANTS - p->offset) {
            result = vk_errorf(x->dev, VK_ERROR_UNKNOWN, "push constants out of range");
            break;
         }
         memcpy(x->push + p->offset, p->pValues, p->size);
         x->dirty_push = true;
         x->dirty_compute = true;
         x->dirty_sets[BIND_COMPUTE] = 0xff;
         break;
      }
      case VK_CMD_BIND_VERTEX_BUFFERS2: {
         const struct vk_cmd_bind_vertex_buffers2 *c = &e->u.bind_vertex_buffers2;

         /* strides are the pipeline's: VK_EXT_extended_dynamic_state is not reported */
         assert(!c->strides);
         if (c->first_binding >= SGXV_MAX_VERTEX_BUFFERS ||
             c->binding_count > SGXV_MAX_VERTEX_BUFFERS - c->first_binding) {
            result = vk_errorf(x->dev, VK_ERROR_UNKNOWN, "vertex buffer binding out of range");
            break;
         }
         for (uint32_t i = 0; i < c->binding_count; i++) {
            x->vb[c->first_binding + i].buffer = sgxv_buffer_from_handle(c->buffers[i]);
            x->vb[c->first_binding + i].offset = c->offsets[i];
         }
         x->num_vb = MAX2(x->num_vb, c->first_binding + c->binding_count);
         x->dirty_vb = true;
         break;
      }
      case VK_CMD_BIND_INDEX_BUFFER2:
         x->ib.buffer = sgxv_buffer_from_handle(e->u.bind_index_buffer2.buffer);
         x->ib.offset = e->u.bind_index_buffer2.offset;
         x->ib.type = e->u.bind_index_buffer2.index_type;
         break;
      case VK_CMD_DRAW:
         result = draw(x, e->u.draw.vertex_count, e->u.draw.instance_count,
                       e->u.draw.first_vertex, e->u.draw.first_instance);
         break;
      case VK_CMD_DRAW_INDEXED:
         result = draw_indexed(x, &e->u.draw_indexed);
         break;
      case VK_CMD_BEGIN_RENDERING:
         begin_rendering(x, e->u.begin_rendering.rendering_info);
         break;
      case VK_CMD_END_RENDERING:
         end_rendering(x);
         break;
      case VK_CMD_COPY_BUFFER2: {
         const VkCopyBufferInfo2 *c = e->u.copy_buffer2.copy_buffer_info;
         VK_FROM_HANDLE(sgxv_buffer, src, c->srcBuffer);
         VK_FROM_HANDLE(sgxv_buffer, dst, c->dstBuffer);
         struct psp2sgx_buffer_copy_region regs[32];
         bool used_gpu = false;

         for (uint32_t base = 0; base < c->regionCount; base += ARRAY_SIZE(regs)) {
            const uint32_t n = MIN2(c->regionCount - base, ARRAY_SIZE(regs));
            bool chunk_gpu = false;

            for (uint32_t i = 0; i < n; i++) {
               regs[i].dst_offset = (uint32_t)(dst->offset + c->pRegions[base + i].dstOffset);
               regs[i].src_offset = (uint32_t)(src->offset + c->pRegions[base + i].srcOffset);
               regs[i].size = (uint32_t)c->pRegions[base + i].size;
            }
            if (!psp2sgx_copy_buffer_regions(psp2sgx_context(x->pctx),
                                             psp2sgx_resource(dst->mem->buffer),
                                             psp2sgx_resource(src->mem->buffer),
                                             regs, n, &chunk_gpu))
               mesa_loge("psp2sgx: a buffer copy refused by the kernel");
            used_gpu |= chunk_gpu;
         }
         if (used_gpu)
            mark_buffer_gpu_written(dst);
         break;
      }
      case VK_CMD_COPY_BUFFER_TO_IMAGE2: {
         const VkCopyBufferToImageInfo2 *c = e->u.copy_buffer_to_image2.copy_buffer_to_image_info;

         for (uint32_t i = 0; i < c->regionCount && result == VK_SUCCESS; i++)
            result = copy_buffer_image(x, sgxv_buffer_from_handle(c->srcBuffer),
                                       sgxv_image_from_handle(c->dstImage), &c->pRegions[i],
                                       true);
         break;
      }
      case VK_CMD_COPY_IMAGE_TO_BUFFER2: {
         const VkCopyImageToBufferInfo2 *c = e->u.copy_image_to_buffer2.copy_image_to_buffer_info;

         mark_buffer_gpu_written(sgxv_buffer_from_handle(c->dstBuffer));
         for (uint32_t i = 0; i < c->regionCount && result == VK_SUCCESS; i++)
            result = copy_buffer_image(x, sgxv_buffer_from_handle(c->dstBuffer),
                                       sgxv_image_from_handle(c->srcImage), &c->pRegions[i],
                                       false);
         break;
      }
      case VK_CMD_COPY_IMAGE2:
         result = copy_image(x, e->u.copy_image2.copy_image_info);
         break;
      case VK_CMD_RESOLVE_IMAGE2:
         resolve_image(x, e->u.resolve_image2.resolve_image_info);
         break;
      case VK_CMD_BLIT_IMAGE2:
         result = blit_image(x, e->u.blit_image2.blit_image_info);
         break;
      case VK_CMD_UPDATE_BUFFER:
         result = update_buffer(x, &e->u.update_buffer);
         break;
      case VK_CMD_FILL_BUFFER:
         result = fill_buffer(x, &e->u.fill_buffer);
         break;
      case VK_CMD_CLEAR_COLOR_IMAGE:
         clear_color_image(x, &e->u.clear_color_image);
         break;
      case VK_CMD_CLEAR_DEPTH_STENCIL_IMAGE:
         clear_depth_stencil_image(x, &e->u.clear_depth_stencil_image);
         break;
      case VK_CMD_CLEAR_ATTACHMENTS:
         clear_attachments(x, &e->u.clear_attachments);
         break;
      case VK_CMD_DRAW_INDIRECT:
         result = draw_indirect(x, &e->u.draw_indirect, false);
         break;
      case VK_CMD_DRAW_INDEXED_INDIRECT:
         /* the same fields as a draw_indirect's */
         result = draw_indirect(x, (const struct vk_cmd_draw_indirect *)&e->u.draw_indexed_indirect,
                                true);
         break;
      case VK_CMD_EXECUTE_COMMANDS:
         /* secondaries replay in the primary's state (a render pass's, inherited) */
         for (uint32_t i = 0; i < e->u.execute_commands.command_buffer_count &&
                              result == VK_SUCCESS; i++)
            result = replay(x, sgxv_cmd_buffer_from_handle(
                                  e->u.execute_commands.command_buffers[i]));
         break;
      case VK_CMD_RESET_QUERY_POOL: {
         VK_FROM_HANDLE(sgxv_query_pool, pool, e->u.reset_query_pool.query_pool);

         memset(pool->state + e->u.reset_query_pool.first_query, SGXV_QUERY_RESET,
                e->u.reset_query_pool.query_count);
         break;
      }
      case VK_CMD_BEGIN_QUERY: {
         VK_FROM_HANDLE(sgxv_query_pool, pool, e->u.begin_query.query_pool);
         struct pipe_query *q = query(x, pool, e->u.begin_query.query);

         if (!q)
            result = vk_errorf(NULL, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                               "an occlusion query: no visibility counter left");
         else
            x->pctx->begin_query(x->pctx, q);
         break;
      }
      case VK_CMD_END_QUERY: {
         VK_FROM_HANDLE(sgxv_query_pool, pool, e->u.end_query.query_pool);

         x->pctx->end_query(x->pctx, pool->queries[e->u.end_query.query]);
         pool->state[e->u.end_query.query] = SGXV_QUERY_ENDED;
         break;
      }
      case VK_CMD_COPY_QUERY_POOL_RESULTS:
         result = copy_query_results(x, &e->u.copy_query_pool_results);
         break;
      case VK_CMD_SET_EVENT2:
         set_event(x, e->u.set_event2.event, 1);
         break;
      case VK_CMD_RESET_EVENT2:
         set_event(x, e->u.reset_event2.event, 0);
         break;
      case VK_CMD_WAIT_EVENTS2:
         result = wait_events(x, &e->u.wait_events2);
         break;
      case VK_CMD_PIPELINE_BARRIER2:
         apply_dependency_info(x, e->u.pipeline_barrier2.dependency_info);
         break;
      case VK_CMD_WRITE_TIMESTAMP2:
         /* timestampValidBits == 0; treat as no-op instead of failing the submit. */
         break;
      default:
         result = not_implemented(e);
         break;
      }
      if (result != VK_SUCCESS)
         break;
   }
   return result;
}

VkResult
sgxv_execute(struct sgxv_device *dev, struct sgxv_cmd_buffer *cmd)
{
   struct exec x = {
      .dev = dev,
      .pctx = dev->pctx,
      .line_width = 1.0f,
   };
   VkResult result = replay(&x, cmd);

   unbind(&x);
   for (unsigned bp = 0; bp < BIND_POINTS; bp++)
      for (unsigned s = 0; s < SGXV_MAX_SETS; s++)
         vk_free(&dev->vk.alloc, x.push_set[bp][s]);
   return result;
}
