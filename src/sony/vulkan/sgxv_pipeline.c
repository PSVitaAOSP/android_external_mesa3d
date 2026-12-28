/*
 * Copyright © 2026 Willi Ye
 * SPDX-License-Identifier: MIT
 *
 * Pipelines: their shaders in the GL driver's NIR (sgxv_shader.c) and their state.
 * The GL driver's state objects are made on the queue's context when the pipeline is first
 * bound (sgxv_pipeline_make); the rasterizer and depth-stencil ones take the dynamic state
 * too, so a draw makes them (sgxv_execute.c).
 */
#include <stdlib.h>

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/log.h"
#include "util/u_inlines.h"
#include "vk_format.h"
#include "vk_pipeline.h"
#include "vk_pipeline_cache.h"

#include "sgx_compiler.h"
#include "sgxv_private.h"

static unsigned
blend_factor(VkBlendFactor f)
{
   switch (f) {
   case VK_BLEND_FACTOR_ZERO: return PIPE_BLENDFACTOR_ZERO;
   case VK_BLEND_FACTOR_ONE: return PIPE_BLENDFACTOR_ONE;
   case VK_BLEND_FACTOR_SRC_COLOR: return PIPE_BLENDFACTOR_SRC_COLOR;
   case VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR: return PIPE_BLENDFACTOR_INV_SRC_COLOR;
   case VK_BLEND_FACTOR_DST_COLOR: return PIPE_BLENDFACTOR_DST_COLOR;
   case VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR: return PIPE_BLENDFACTOR_INV_DST_COLOR;
   case VK_BLEND_FACTOR_SRC_ALPHA: return PIPE_BLENDFACTOR_SRC_ALPHA;
   case VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA: return PIPE_BLENDFACTOR_INV_SRC_ALPHA;
   case VK_BLEND_FACTOR_DST_ALPHA: return PIPE_BLENDFACTOR_DST_ALPHA;
   case VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA: return PIPE_BLENDFACTOR_INV_DST_ALPHA;
   case VK_BLEND_FACTOR_CONSTANT_COLOR: return PIPE_BLENDFACTOR_CONST_COLOR;
   case VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR: return PIPE_BLENDFACTOR_INV_CONST_COLOR;
   case VK_BLEND_FACTOR_CONSTANT_ALPHA: return PIPE_BLENDFACTOR_CONST_ALPHA;
   case VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA: return PIPE_BLENDFACTOR_INV_CONST_ALPHA;
   case VK_BLEND_FACTOR_SRC_ALPHA_SATURATE: return PIPE_BLENDFACTOR_SRC_ALPHA_SATURATE;
   case VK_BLEND_FACTOR_SRC1_COLOR: return PIPE_BLENDFACTOR_SRC1_COLOR;
   case VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR: return PIPE_BLENDFACTOR_INV_SRC1_COLOR;
   case VK_BLEND_FACTOR_SRC1_ALPHA: return PIPE_BLENDFACTOR_SRC1_ALPHA;
   case VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA: return PIPE_BLENDFACTOR_INV_SRC1_ALPHA;
   default: UNREACHABLE("blend factor");
   }
}

static void *
make_blend(struct pipe_context *pctx, const struct vk_graphics_pipeline_state *state)
{
   struct pipe_blend_state blend = { .independent_blend_enable = true };
   const struct vk_color_blend_state *cb = state->cb;

   for (unsigned i = 0; cb && i < cb->attachment_count; i++) {
      const struct vk_color_blend_attachment_state *a = &cb->attachments[i];
      struct pipe_rt_blend_state *rt = &blend.rt[i];

      /* VK_COLOR_COMPONENT_R_BIT .. A_BIT are PIPE_MASK_R .. A */
      rt->colormask = a->write_mask;
      if (!a->blend_enable || state->rs->rasterizer_discard_enable)
         continue;
      /* VkBlendOp's ADD .. MAX are PIPE_BLEND_ADD .. MAX */
      rt->blend_enable = true;
      rt->rgb_func = a->color_blend_op;
      rt->rgb_src_factor = blend_factor(a->src_color_blend_factor);
      rt->rgb_dst_factor = blend_factor(a->dst_color_blend_factor);
      rt->alpha_func = a->alpha_blend_op;
      rt->alpha_src_factor = blend_factor(a->src_alpha_blend_factor);
      rt->alpha_dst_factor = blend_factor(a->dst_alpha_blend_factor);
   }
   if (state->ms)
      blend.alpha_to_coverage = state->ms->alpha_to_coverage_enable;
   return pctx->create_blend_state(pctx, &blend);
}

static void *
make_vertex_elements(struct pipe_context *pctx, const struct sgxv_pipeline *pipeline)
{
   struct pipe_vertex_element elems[SGX_MAX_ATTRIBS] = {0};
   const struct vk_vertex_input_state *vi = pipeline->state.vi;

   for (unsigned i = 0; i < pipeline->num_attribs; i++) {
      const struct vk_vertex_attribute_state *a = &vi->attributes[pipeline->attrib_location[i]];
      const struct vk_vertex_binding_state *b = &vi->bindings[a->binding];

      assert(vi->attributes_valid & BITFIELD_BIT(pipeline->attrib_location[i]));
      elems[i] = (struct pipe_vertex_element) {
         .src_offset = (uint16_t)a->offset,
         .vertex_buffer_index = (uint8_t)a->binding,
         .src_format = vk_format_to_pipe_format(a->format),
         .src_stride = b->stride,
         .instance_divisor = b->input_rate == VK_VERTEX_INPUT_RATE_INSTANCE ? b->divisor : 0,
      };
   }
   return pctx->create_vertex_elements_state(pctx, pipeline->num_attribs, elems);
}

static void *
make_shader(struct pipe_context *pctx, nir_shader **nir_ptr)
{
   nir_shader *nir = *nir_ptr;
   const mesa_shader_stage stage = nir->info.stage;
   const struct pipe_shader_state cso = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = nir,       /* the program takes ownership directly */
   };

   *nir_ptr = NULL;
   switch (stage) {
   case MESA_SHADER_VERTEX: return pctx->create_vs_state(pctx, &cso);
   case MESA_SHADER_TESS_CTRL: return pctx->create_tcs_state(pctx, &cso);
   case MESA_SHADER_TESS_EVAL: return pctx->create_tes_state(pctx, &cso);
   case MESA_SHADER_GEOMETRY: return pctx->create_gs_state(pctx, &cso);
   case MESA_SHADER_FRAGMENT: return pctx->create_fs_state(pctx, &cso);
   default: UNREACHABLE("graphics stage");
   }
}

void
sgxv_pipeline_make(struct sgxv_device *dev, struct sgxv_pipeline *pipeline)
{
   struct pipe_context *pctx = dev->pctx;

   if (pipeline->made)
      return;
   if (pipeline->compute) {
      nir_shader *nir = pipeline->nir[MESA_SHADER_COMPUTE];
      const struct pipe_compute_state cso = {
         .ir_type = PIPE_SHADER_IR_NIR,
         .prog = nir,       /* the program takes ownership directly */
         .static_shared_mem = nir->info.shared_size,
      };

      pipeline->nir[MESA_SHADER_COMPUTE] = NULL;
      pipeline->cs = pctx->create_compute_state(pctx, &cso);
      pipeline->made = true;
      return;
   }
   pipeline->vs = make_shader(pctx, &pipeline->nir[MESA_SHADER_VERTEX]);
   if (pipeline->nir[MESA_SHADER_TESS_CTRL]) {
      pipeline->tcs = make_shader(pctx, &pipeline->nir[MESA_SHADER_TESS_CTRL]);
      pipeline->tes = make_shader(pctx, &pipeline->nir[MESA_SHADER_TESS_EVAL]);
   }
   if (pipeline->nir[MESA_SHADER_GEOMETRY])
      pipeline->gs = make_shader(pctx, &pipeline->nir[MESA_SHADER_GEOMETRY]);
   pipeline->fs = make_shader(pctx, &pipeline->nir[MESA_SHADER_FRAGMENT]);
   pipeline->blend = make_blend(pctx, &pipeline->state);
   pipeline->velems = make_vertex_elements(pctx, pipeline);
   pipeline->made = true;
}

static void
pipeline_destroy(struct sgxv_device *dev, struct sgxv_pipeline *pipeline,
                 const VkAllocationCallbacks *pAllocator)
{
   if (pipeline->dev_link.next) {
      simple_mtx_lock(&dev->lock);
      list_del(&pipeline->dev_link);
      simple_mtx_unlock(&dev->lock);
   }
   if (pipeline->made && pipeline->compute) {
      simple_mtx_lock(&dev->lock);
      if (pipeline->cs)
         dev->pctx->delete_compute_state(dev->pctx, pipeline->cs);
      simple_mtx_unlock(&dev->lock);
   } else if (pipeline->made) {
      simple_mtx_lock(&dev->lock);
      dev->pctx->delete_vs_state(dev->pctx, pipeline->vs);
      if (pipeline->tcs) {
         dev->pctx->delete_tcs_state(dev->pctx, pipeline->tcs);
         dev->pctx->delete_tes_state(dev->pctx, pipeline->tes);
      }
      if (pipeline->gs)
         dev->pctx->delete_gs_state(dev->pctx, pipeline->gs);
      dev->pctx->delete_fs_state(dev->pctx, pipeline->fs);
      dev->pctx->delete_blend_state(dev->pctx, pipeline->blend);
      dev->pctx->delete_vertex_elements_state(dev->pctx, pipeline->velems);
      simple_mtx_unlock(&dev->lock);
   }
   for (unsigned s = 0; s < ARRAY_SIZE(pipeline->nir); s++)
      ralloc_free(pipeline->nir[s]);
   if (pipeline->layout)
      vk_pipeline_layout_unref(&dev->vk, pipeline->layout);
   vk_object_free(&dev->vk, pAllocator, pipeline);
}

/* A varying's variable widened to n components: its loads trimmed back, its stores padded */
static void
widen_varying(nir_shader *nir, nir_variable *var, unsigned n)
{
   var->type = glsl_vector_type(glsl_get_base_type(var->type), n);
   nir_fixup_deref_types(nir);
   nir_foreach_function_impl(impl, nir) {
      nir_builder b = nir_builder_create(impl);

      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            nir_intrinsic_instr *in;

            if (instr->type != nir_instr_type_intrinsic)
               continue;
            in = nir_instr_as_intrinsic(instr);
            if ((in->intrinsic != nir_intrinsic_load_deref &&
                 in->intrinsic != nir_intrinsic_store_deref) ||
                nir_deref_instr_get_variable(nir_src_as_deref(in->src[0])) != var)
               continue;
            assert(nir_src_as_deref(in->src[0])->deref_type == nir_deref_type_var);
            if (in->intrinsic == nir_intrinsic_load_deref) {
               const unsigned old = in->def.num_components;

               in->num_components = n;
               in->def.num_components = n;
               b.cursor = nir_after_instr(instr);
               nir_def_rewrite_uses_after(&in->def, nir_trim_vector(&b, &in->def, old));
            } else {
               b.cursor = nir_before_instr(instr);
               nir_src_rewrite(&in->src[1], nir_pad_vector(&b, in->src[1].ssa, n));
               in->num_components = n;
            }
         }
      }
      nir_progress(true, impl, nir_metadata_control_flow);
   }
}

/* Vulkan lets a fragment shader read an input no earlier output writes (undefined values), and a
 * varying be two components or fewer on one side and more on the other; the GL driver links
 * varyings as GL's linker leaves them, an iterator of the last stage's output words each
 * (psp2sgx_draw.c link_varyings). An unwritten input becomes a temporary, and the narrower side
 * of a varying takes the wider side's size */
static int
compare_var_location(const void *a, const void *b)
{
   const nir_variable *va = *(const nir_variable *const *)a;
   const nir_variable *vb = *(const nir_variable *const *)b;

   return (int)va->data.location - (int)vb->data.location;
}

/* Split packed vec4 float varyings whose .zw components feed 2D nir_texop_tex
 * into two vec2 varyings when TC slots remain (<= 8 total), allowing SGX543 PDS
 * DOUTT (which only iterates .xy of a TC slot) to issue both textures directly. */
static void
split_packed_uv_varyings(nir_shader *prev, nir_shader *fs)
{
   if (prev->xfb_info)
      return;
   uint32_t used_var_mask = 0;
   unsigned num_tc_vars = 0;
   nir_foreach_shader_in_variable(in, fs) {
      const unsigned slots = MAX2(glsl_count_attribute_slots(in->type, false), 1u);
      if (in->data.location != VARYING_SLOT_PNTC &&
          in->data.location != VARYING_SLOT_FACE)
         num_tc_vars += slots;
      if (in->data.location < VARYING_SLOT_VAR0)
         continue;
      for (unsigned s = 0; s < slots; s++) {
         const unsigned idx = in->data.location - VARYING_SLOT_VAR0 + s;
         if (idx < 32)
            used_var_mask |= 1u << idx;
      }
   }
   if (num_tc_vars >= 8)
      return;

   /* Collect fs input variables whose .zw lanes directly feed a 2D texop_tex coord. */
   nir_variable *cands[8];
   unsigned ncands = 0;
   nir_function_impl *fs_impl = nir_shader_get_entrypoint(fs);
   nir_foreach_block(block, fs_impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_tex)
            continue;
         nir_tex_instr *tex = nir_instr_as_tex(instr);
         if (tex->op != nir_texop_tex ||
             (tex->sampler_dim != GLSL_SAMPLER_DIM_2D &&
              tex->sampler_dim != GLSL_SAMPLER_DIM_EXTERNAL) ||
             tex->is_array || tex->is_shadow)
            continue;
         int ci = nir_tex_instr_src_index(tex, nir_tex_src_coord);
         if (ci < 0)
            continue;
         nir_instr *p = nir_def_instr(tex->src[ci].src.ssa);
         if (p->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(p);
         nir_def *from = NULL;
         if (alu->op == nir_op_mov &&
             alu->src[0].swizzle[0] == 2 && alu->src[0].swizzle[1] == 3) {
            from = alu->src[0].src.ssa;
         } else if (alu->op == nir_op_vec2 &&
                    alu->src[0].src.ssa == alu->src[1].src.ssa &&
                    alu->src[0].swizzle[0] == 2 && alu->src[1].swizzle[0] == 3) {
            from = alu->src[0].src.ssa;
         }
         if (!from)
            continue;
         nir_instr *li = nir_def_instr(from);
         if (li->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *in = nir_instr_as_intrinsic(li);
         if (in->intrinsic != nir_intrinsic_load_deref)
            continue;
         nir_variable *var = nir_intrinsic_get_var(in, 0);
         if (!var || var->data.mode != nir_var_shader_in ||
             var->data.location < VARYING_SLOT_VAR0 ||
             var->data.location_frac != 0 ||
             var->data.interpolation == INTERP_MODE_FLAT ||
             !glsl_type_is_vector(var->type) ||
             glsl_get_vector_elements(var->type) != 4 ||
             glsl_get_base_type(var->type) != GLSL_TYPE_FLOAT)
            continue;
         bool seen = false;
         for (unsigned k = 0; k < ncands; k++)
            if (cands[k] == var)
               seen = true;
         if (!seen && ncands < 8)
            cands[ncands++] = var;
      }
   }
   if (!ncands)
      return;

   bool changed = false;
   nir_function_impl *prev_impl = nir_shader_get_entrypoint(prev);
   for (unsigned k = 0; k < ncands && num_tc_vars < 8; k++) {
      nir_variable *in = cands[k];
      nir_variable *out = NULL;
      nir_foreach_shader_out_variable(o, prev) {
         if (o->data.location == in->data.location && o->data.location_frac == 0) {
            out = o;
            break;
         }
      }
      if (!out || !glsl_type_is_vector(out->type) ||
          glsl_get_vector_elements(out->type) != 4 ||
          glsl_get_base_type(out->type) != GLSL_TYPE_FLOAT)
         continue;

      /* Verify all derefs of `in` in fs only feed load_deref (no interp_at/copy/child)
       * and all derefs of `out` in prev only feed store_deref (no load/copy/child). */
      bool safe = true;
      nir_foreach_block(block, fs_impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_deref)
               continue;
            nir_deref_instr *d = nir_instr_as_deref(instr);
            if (d->deref_type != nir_deref_type_var || d->var != in)
               continue;
            nir_foreach_use_including_if(src, &d->def) {
               if (nir_src_is_if(src)) {
                  safe = false;
                  break;
               }
               nir_instr *ui = nir_src_use_instr(src);
               if (ui->type != nir_instr_type_intrinsic ||
                   nir_instr_as_intrinsic(ui)->intrinsic != nir_intrinsic_load_deref) {
                  safe = false;
                  break;
               }
            }
            if (!safe)
               break;
         }
         if (!safe)
            break;
      }
      if (safe) {
         nir_foreach_block(block, prev_impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_deref)
                  continue;
               nir_deref_instr *d = nir_instr_as_deref(instr);
               if (d->deref_type != nir_deref_type_var || d->var != out)
                  continue;
               nir_foreach_use_including_if(src, &d->def) {
                  if (nir_src_is_if(src)) {
                     safe = false;
                     break;
                  }
                  nir_instr *ui = nir_src_use_instr(src);
                  if (ui->type != nir_instr_type_intrinsic ||
                      nir_instr_as_intrinsic(ui)->intrinsic != nir_intrinsic_store_deref) {
                     safe = false;
                     break;
                  }
               }
               if (!safe)
                  break;
            }
            if (!safe)
               break;
         }
      }
      if (!safe)
         continue;

      /* Find an unused VARYING_SLOT_VARn in both prev and fs (cap at 10 HW TC slots). */
      uint32_t both_mask = used_var_mask;
      nir_foreach_shader_out_variable(o, prev) {
         if (o->data.location < VARYING_SLOT_VAR0)
            continue;
         const unsigned slots = MAX2(glsl_count_attribute_slots(o->type, false), 1u);
         for (unsigned s = 0; s < slots; s++) {
            const unsigned idx = o->data.location - VARYING_SLOT_VAR0 + s;
            if (idx < 32)
               both_mask |= 1u << idx;
         }
      }
      int free_idx = -1;
      for (int idx = 0; idx < 10; idx++) {
         if (!(both_mask & (1u << idx))) {
            free_idx = idx;
            break;
         }
      }
      if (free_idx < 0)
         break;

      const unsigned new_loc = VARYING_SLOT_VAR0 + (unsigned)free_idx;
      const struct glsl_type *vec2_type = glsl_vec_type(2);

      /* Split in FS: original var becomes vec2 (.xy), new var holds .zw */
      nir_variable *in_zw = nir_variable_clone(in, fs);
      in_zw->type = vec2_type;
      in_zw->data.location = new_loc;
      in_zw->data.location_frac = 0;
      nir_shader_add_variable(fs, in_zw);
      in->type = vec2_type;

      nir_builder fb = nir_builder_create(fs_impl);
      nir_foreach_block(block, fs_impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type == nir_instr_type_deref) {
               nir_deref_instr *d = nir_instr_as_deref(instr);
               if (d->deref_type == nir_deref_type_var && d->var == in)
                  d->type = vec2_type;
               continue;
            }
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *li = nir_instr_as_intrinsic(instr);
            if (li->intrinsic != nir_intrinsic_load_deref || nir_intrinsic_get_var(li, 0) != in)
               continue;
            fb.cursor = nir_before_instr(instr);
            nir_def *xy = nir_load_var(&fb, in);
            nir_def *zw = nir_load_var(&fb, in_zw);
            nir_def *comb = nir_vec4(&fb, nir_channel(&fb, xy, 0), nir_channel(&fb, xy, 1),
                                     nir_channel(&fb, zw, 0), nir_channel(&fb, zw, 1));
            nir_def_rewrite_uses(&li->def, comb);
            nir_instr_remove(instr);
         }
      }

      /* Split in prev (VS/GS/TES): original out becomes vec2 (.xy), new out holds .zw */
      nir_variable *out_zw = nir_variable_clone(out, prev);
      out_zw->type = vec2_type;
      out_zw->data.location = new_loc;
      out_zw->data.location_frac = 0;
      nir_shader_add_variable(prev, out_zw);
      out->type = vec2_type;

      nir_builder pb = nir_builder_create(prev_impl);
      nir_foreach_block(block, prev_impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type == nir_instr_type_deref) {
               nir_deref_instr *d = nir_instr_as_deref(instr);
               if (d->deref_type == nir_deref_type_var && d->var == out)
                  d->type = vec2_type;
               continue;
            }
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *si = nir_instr_as_intrinsic(instr);
            if (si->intrinsic != nir_intrinsic_store_deref || nir_intrinsic_get_var(si, 0) != out)
               continue;
            const unsigned wmask = nir_intrinsic_write_mask(si);
            nir_def *val = si->src[1].ssa;
            pb.cursor = nir_before_instr(instr);
            if (wmask & 0x3) {
               nir_def *xy = nir_channels(&pb, val, 0x3);
               nir_store_var(&pb, out, xy, wmask & 0x3);
            }
            if (wmask & 0xc) {
               nir_def *zw = nir_channels(&pb, val, 0xc);
               nir_store_var(&pb, out_zw, zw, (wmask >> 2) & 0x3);
            }
            nir_instr_remove(instr);
         }
      }

      used_var_mask |= 1u << (unsigned)free_idx;
      num_tc_vars++;
      changed = true;
   }

   if (changed) {
      const uint16_t p_ubos = prev->info.num_ubos, p_ssbos = prev->info.num_ssbos;
      const uint16_t p_tex = prev->info.num_textures, p_img = prev->info.num_images;
      const uint16_t f_ubos = fs->info.num_ubos, f_ssbos = fs->info.num_ssbos;
      const uint16_t f_tex = fs->info.num_textures, f_img = fs->info.num_images;

      NIR_PASS(_, fs, nir_opt_copy_prop);
      NIR_PASS(_, fs, nir_opt_algebraic);
      NIR_PASS(_, fs, nir_opt_dce);
      nir_assign_io_var_locations(fs, nir_var_shader_in);
      nir_shader_gather_info(fs, nir_shader_get_entrypoint(fs));
      fs->info.num_ubos = f_ubos;
      fs->info.num_ssbos = f_ssbos;
      fs->info.num_textures = f_tex;
      fs->info.num_images = f_img;

      NIR_PASS(_, prev, nir_opt_copy_prop);
      NIR_PASS(_, prev, nir_opt_dce);
      nir_assign_io_var_locations(prev, nir_var_shader_out);
      nir_shader_gather_info(prev, nir_shader_get_entrypoint(prev));
      prev->info.num_ubos = p_ubos;
      prev->info.num_ssbos = p_ssbos;
      prev->info.num_textures = p_tex;
      prev->info.num_images = p_img;
   }
}

static void
link_varyings(nir_shader *prev, nir_shader *fs)
{
   bool unwritten = false;
   bool dropped = false;
   uint64_t fs_read_slots = 0;

   nir_foreach_shader_in_variable(in, fs) {
      nir_variable *out = NULL;
      unsigned ni, no;

      if (in->data.location < VARYING_SLOT_VAR0)
         continue;
      const unsigned slots = MAX2(glsl_count_attribute_slots(in->type, false), 1u);
      for (unsigned s = 0; s < slots; s++) {
         const unsigned loc = in->data.location + s;
         if (loc < 64)
            fs_read_slots |= BITFIELD64_BIT(loc);
      }
      nir_foreach_shader_out_variable(o, prev)
         if (o->data.location == in->data.location &&
             o->data.location_frac == in->data.location_frac)
            out = o;
      if (!out) {
         in->data.mode = nir_var_shader_temp;
         unwritten = true;
         continue;
      }
      if (!glsl_type_is_vector_or_scalar(in->type) || !glsl_type_is_vector_or_scalar(out->type))
         continue;
      ni = glsl_get_vector_elements(in->type);
      no = glsl_get_vector_elements(out->type);
      if ((in->data.location_frac + ni <= 2) == (out->data.location_frac + no <= 2))
         continue;
      if (ni < no)
         widen_varying(fs, in, no);
      else
         widen_varying(prev, out, ni);
   }
   if (unwritten) {
      nir_fixup_deref_modes(fs);
      NIR_PASS(_, fs, nir_lower_global_vars_to_local);
      NIR_PASS(_, fs, nir_lower_vars_to_ssa);
   }
   split_packed_uv_varyings(prev, fs);

   /* Cross-stage dead output elimination: drop user varyings in prev that fs
    * never reads (e.g. unused f_world_position / f_uv_two / f_material_id),
    * allowing DCE to eliminate their ALU, SSBO loads, and unused VS inputs. */
   if (!prev->xfb_info) {
      nir_foreach_shader_out_variable_safe(o, prev) {
         if (o->data.location < VARYING_SLOT_VAR0)
            continue;
         const unsigned slots = MAX2(glsl_count_attribute_slots(o->type, false), 1u);
         bool used = false;
         for (unsigned s = 0; s < slots; s++) {
            const unsigned loc = o->data.location + s;
            if (loc >= 64 || (fs_read_slots & BITFIELD64_BIT(loc)))
               used = true;
         }
         if (!used) {
            o->data.mode = nir_var_shader_temp;
            dropped = true;
         }
      }
   }
   if (dropped) {
      const uint16_t num_ubos = prev->info.num_ubos;
      const uint16_t num_ssbos = prev->info.num_ssbos;
      const uint16_t num_textures = prev->info.num_textures;
      const uint16_t num_images = prev->info.num_images;

      nir_fixup_deref_modes(prev);
      NIR_PASS(_, prev, nir_lower_global_vars_to_local);
      NIR_PASS(_, prev, nir_lower_vars_to_ssa);
      NIR_PASS(_, prev, nir_opt_dce);
      nir_variable_mode dead_modes = nir_var_shader_out | nir_var_function_temp;
      if (prev->info.stage == MESA_SHADER_VERTEX)
         dead_modes |= nir_var_shader_in;
      NIR_PASS(_, prev, nir_remove_dead_variables, dead_modes, NULL);
      if (prev->info.stage == MESA_SHADER_VERTEX) {
         nir_variable *vars[SGX_MAX_ATTRIBS];
         unsigned n = 0;

         nir_foreach_shader_in_variable(var, prev) {
            assert(n < SGX_MAX_ATTRIBS);
            vars[n++] = var;
         }
         qsort(vars, n, sizeof(vars[0]), compare_var_location);
         for (unsigned i = 0; i < n; i++)
            vars[i]->data.driver_location = i;
      }
      nir_assign_io_var_locations(prev, nir_var_shader_out);
      nir_shader_gather_info(prev, nir_shader_get_entrypoint(prev));
      prev->info.num_ubos = num_ubos;
      prev->info.num_ssbos = num_ssbos;
      prev->info.num_textures = num_textures;
      prev->info.num_images = num_images;
   }
}

/* The tessellator's modes may be in either shader (SPIR-V's execution modes, Vulkan 1.0
 * "Tessellator"); the GL driver reads the evaluation program's, and the control program's
 * output vertices. Vulkan's domain origin is the upper left unless the pipeline says otherwise:
 * GL's lower-left domain with the winding reversed (as lavapipe does) */
static void
merge_tess_info(nir_shader *tcs, nir_shader *tes, VkTessellationDomainOrigin origin)
{
   struct shader_info *c = &tcs->info, *e = &tes->info;

   assert(!c->tess.tcs_vertices_out || !e->tess.tcs_vertices_out ||
          c->tess.tcs_vertices_out == e->tess.tcs_vertices_out);
   c->tess.tcs_vertices_out |= e->tess.tcs_vertices_out;
   e->tess.tcs_vertices_out = c->tess.tcs_vertices_out;
   assert(c->tess.spacing == TESS_SPACING_UNSPECIFIED ||
          e->tess.spacing == TESS_SPACING_UNSPECIFIED || c->tess.spacing == e->tess.spacing);
   e->tess.spacing |= c->tess.spacing;
   assert(!c->tess._primitive_mode || !e->tess._primitive_mode ||
          c->tess._primitive_mode == e->tess._primitive_mode);
   e->tess._primitive_mode |= c->tess._primitive_mode;
   e->tess.ccw |= c->tess.ccw;
   e->tess.point_mode |= c->tess.point_mode;
   if (origin == VK_TESSELLATION_DOMAIN_ORIGIN_UPPER_LEFT)
      e->tess.ccw = !e->tess.ccw;
   c->tess.spacing = e->tess.spacing;
   c->tess._primitive_mode = e->tess._primitive_mode;
   c->tess.ccw = e->tess.ccw;
   c->tess.point_mode = e->tess.point_mode;
   NIR_PASS(_, tes, nir_lower_patch_vertices, c->tess.tcs_vertices_out, NULL);
}

static VkResult
graphics_pipeline_create(struct sgxv_device *dev, struct vk_pipeline_cache *cache,
                         const VkGraphicsPipelineCreateInfo *info,
                         const VkAllocationCallbacks *pAllocator, VkPipeline *pPipeline)
{
   VK_FROM_HANDLE(vk_pipeline_layout, layout, info->layout);
   struct sgxv_pipeline *pipeline;
   VkResult result;

   pipeline = vk_object_zalloc(&dev->vk, pAllocator, sizeof(*pipeline), VK_OBJECT_TYPE_PIPELINE);
   if (!pipeline)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   pipeline->layout = vk_pipeline_layout_ref(layout);
   result = vk_graphics_pipeline_state_fill(&dev->vk, &pipeline->state, info, NULL, NULL, 0,
                                            &pipeline->all, NULL,
                                            VK_SYSTEM_ALLOCATION_SCOPE_OBJECT, NULL);
   if (result != VK_SUCCESS)
      goto fail;

   for (uint32_t i = 0; i < info->stageCount; i++) {
      const mesa_shader_stage stage = vk_to_mesa_shader_stage(info->pStages[i].stage);

      assert(stage <= MESA_SHADER_FRAGMENT);
      result = sgxv_shader_to_nir(dev, cache, &info->pStages[i], layout, pipeline->state.ial,
                                  &pipeline->nir[stage], &pipeline->units[stage]);
      if (result != VK_SUCCESS)
         goto fail;
   }
   /* a pipeline without a fragment shader (depth only, or rasterization discarded) writes no
    * colour: an empty one */
   if (!pipeline->nir[MESA_SHADER_FRAGMENT]) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, sgx_nir_options(),
                                                     "sgxv empty");

      nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
      pipeline->nir[MESA_SHADER_FRAGMENT] = b.shader;
   }
   assert(!pipeline->nir[MESA_SHADER_TESS_CTRL] == !pipeline->nir[MESA_SHADER_TESS_EVAL]);
   /* an adjacency topology with no geometry shader: one that drops the adjacent vertices */
   if (!pipeline->nir[MESA_SHADER_GEOMETRY] && !pipeline->nir[MESA_SHADER_TESS_CTRL] &&
       pipeline->state.ia) {
      const VkPrimitiveTopology t = pipeline->state.ia->primitive_topology;
      const enum mesa_prim prim =
         t == VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY ? MESA_PRIM_LINES_ADJACENCY :
         t == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY ? MESA_PRIM_LINE_STRIP_ADJACENCY :
         t == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY ? MESA_PRIM_TRIANGLES_ADJACENCY :
         t == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY ?
            MESA_PRIM_TRIANGLE_STRIP_ADJACENCY : MESA_PRIM_COUNT;

      if (prim != MESA_PRIM_COUNT)
         pipeline->nir[MESA_SHADER_GEOMETRY] =
            sgxv_passthrough_gs(pipeline->nir[MESA_SHADER_VERTEX], prim);
   }
   if (pipeline->nir[MESA_SHADER_TESS_CTRL])
      merge_tess_info(pipeline->nir[MESA_SHADER_TESS_CTRL], pipeline->nir[MESA_SHADER_TESS_EVAL],
                      pipeline->state.ts ? pipeline->state.ts->domain_origin :
                                           VK_TESSELLATION_DOMAIN_ORIGIN_UPPER_LEFT);
   for (mesa_shader_stage s = MESA_SHADER_VERTEX; s <= MESA_SHADER_FRAGMENT; s++)
      if (pipeline->nir[s])
         pipeline->stages[pipeline->num_stages++] = s;
   /* the stage before the rasterizer: its position into GL's clip volume, its outputs linked
    * with the fragment shader's inputs */
   assert(pipeline->num_stages >= 2);
   {
      nir_shader *last = pipeline->nir[pipeline->stages[pipeline->num_stages - 2]];

      assert(last->info.stage != MESA_SHADER_TESS_CTRL);
      sgxv_lower_position_z(last);
      link_varyings(last, pipeline->nir[MESA_SHADER_FRAGMENT]);
   }
   nir_foreach_shader_in_variable(var, pipeline->nir[MESA_SHADER_VERTEX]) {
      pipeline->attrib_location[var->data.driver_location] =
         (uint8_t)(var->data.location - VERT_ATTRIB_GENERIC0);
      pipeline->num_attribs = MAX2(pipeline->num_attribs, var->data.driver_location + 1);
   }
   pipeline->cache = cache;
   simple_mtx_lock(&dev->lock);
   sgxv_pipeline_make(dev, pipeline);
   list_addtail(&pipeline->dev_link, &dev->pipelines);
   simple_mtx_unlock(&dev->lock);

   *pPipeline = sgxv_pipeline_to_handle(pipeline);
   return VK_SUCCESS;

fail:
   pipeline_destroy(dev, pipeline, pAllocator);
   return result;
}

VKAPI_ATTR VkResult VKAPI_CALL
sgxv_CreateGraphicsPipelines(VkDevice _device, VkPipelineCache pipelineCache, uint32_t count,
                             const VkGraphicsPipelineCreateInfo *pCreateInfos,
                             const VkAllocationCallbacks *pAllocator, VkPipeline *pPipelines)
{
   VK_FROM_HANDLE(sgxv_device, dev, _device);
   VK_FROM_HANDLE(vk_pipeline_cache, cache, pipelineCache);
   VkResult result = VK_SUCCESS;

   for (uint32_t i = 0; i < count; i++) {
      VkResult r = graphics_pipeline_create(dev, cache, &pCreateInfos[i], pAllocator, &pPipelines[i]);

      if (r != VK_SUCCESS) {
         pPipelines[i] = VK_NULL_HANDLE;
         result = r;
      }
   }
   return result;
}

/* A compute pipeline: its program the GL driver's compute program (a vertex program over a
 * 16x16 target a dispatch, psp2sgx_compute.c), made at its first bind */
static VkResult
compute_pipeline_create(struct sgxv_device *dev, struct vk_pipeline_cache *cache,
                        const VkComputePipelineCreateInfo *info,
                        const VkAllocationCallbacks *pAllocator, VkPipeline *pPipeline)
{
   VK_FROM_HANDLE(vk_pipeline_layout, layout, info->layout);
   struct sgxv_pipeline *pipeline;
   VkResult result;

   pipeline = vk_object_zalloc(&dev->vk, pAllocator, sizeof(*pipeline), VK_OBJECT_TYPE_PIPELINE);
   if (!pipeline)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   pipeline->compute = true;
   pipeline->layout = vk_pipeline_layout_ref(layout);
   result = sgxv_shader_to_nir(dev, cache, &info->stage, layout, NULL,
                               &pipeline->nir[MESA_SHADER_COMPUTE],
                               &pipeline->units[MESA_SHADER_COMPUTE]);
   if (result != VK_SUCCESS) {
      pipeline_destroy(dev, pipeline, pAllocator);
      return result;
   }
   for (unsigned i = 0; i < 3; i++)
      pipeline->workgroup_size[i] = pipeline->nir[MESA_SHADER_COMPUTE]->info.workgroup_size[i];
   pipeline->cache = cache;
   simple_mtx_lock(&dev->lock);
   sgxv_pipeline_make(dev, pipeline);
   list_addtail(&pipeline->dev_link, &dev->pipelines);
   simple_mtx_unlock(&dev->lock);
   *pPipeline = sgxv_pipeline_to_handle(pipeline);
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
sgxv_CreateComputePipelines(VkDevice _device, VkPipelineCache pipelineCache, uint32_t count,
                            const VkComputePipelineCreateInfo *pCreateInfos,
                            const VkAllocationCallbacks *pAllocator, VkPipeline *pPipelines)
{
   VK_FROM_HANDLE(sgxv_device, dev, _device);
   VK_FROM_HANDLE(vk_pipeline_cache, cache, pipelineCache);
   VkResult result = VK_SUCCESS;

   for (uint32_t i = 0; i < count; i++) {
      VkResult r = compute_pipeline_create(dev, cache, &pCreateInfos[i], pAllocator, &pPipelines[i]);

      if (r != VK_SUCCESS) {
         pPipelines[i] = VK_NULL_HANDLE;
         result = r;
      }
   }
   return result;
}

VKAPI_ATTR void VKAPI_CALL
sgxv_DestroyPipeline(VkDevice _device, VkPipeline _pipeline,
                     const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(sgxv_device, dev, _device);
   VK_FROM_HANDLE(sgxv_pipeline, pipeline, _pipeline);

   if (pipeline)
      pipeline_destroy(dev, pipeline, pAllocator);
}
