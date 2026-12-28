/*
 * Copyright © 2026 Willi Ye
 * SPDX-License-Identifier: MIT
 *
 * SPIR-V to the NIR the GL driver's programs take (psp2sgx_program.c), the form GL's state
 * tracker hands it: I/O variables at driver locations, push constants as load_uniform of
 * constant buffer 0's vec4 slots, uniform and storage buffers as load_ubo and load_ssbo of
 * block indices, sampled images as sampler units (variable bindings, nir_lower_samplers in
 * sgx_nir_prepare). The descriptor sets' bindings take the slots sgxv_binding_slot numbers.
 */
#include <stdlib.h>

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_serialize.h"
#include "compiler/spirv/nir_spirv.h"
#include "util/blob.h"
#include "util/log.h"
#include "util/mesa-blake3.h"
#include "util/set.h"
#include "vk_nir_convert_ycbcr.h"
#include "vk_pipeline.h"
#include "vk_pipeline_cache.h"
#include "vk_sampler.h"

#include "sgxv_private.h"

enum sgxv_slot_kind
sgxv_slot_kind(VkDescriptorType type)
{
   switch (type) {
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
      return SGXV_SLOT_UBO;
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
      return SGXV_SLOT_SSBO;
   case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
   case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
      return SGXV_SLOT_IMAGE;
   default:
      return SGXV_SLOT_TEXTURE;
   }
}

static const struct sgxv_descriptor_set_layout *
set_layout(const struct vk_pipeline_layout *layout, uint32_t set)
{
   return layout->set_layouts[set] ?
          container_of(layout->set_layouts[set], struct sgxv_descriptor_set_layout, vk) : NULL;
}

unsigned
sgxv_binding_slot(const struct vk_pipeline_layout *layout, uint32_t set, uint32_t binding)
{
   const enum sgxv_slot_kind kind = sgxv_slot_kind(set_layout(layout, set)->bindings[binding].type);
   unsigned slot = 0;

   for (uint32_t s = 0; s <= set; s++) {
      const struct sgxv_descriptor_set_layout *l = set_layout(layout, s);

      for (uint32_t b = 0; l && b < (s == set ? binding : l->binding_count); b++)
         if (sgxv_slot_kind(l->bindings[b].type) == kind)
            slot += l->bindings[b].count;
   }
   return slot;
}

struct lower_state {
   const struct vk_pipeline_layout *layout;
   const char *error;
   struct sgxv_tex_units *units;
   /* the slots past the highest the program's bindings take, a kind */
   unsigned end[SGXV_SLOT_KINDS];
};

static void
take_slots(struct lower_state *st, uint32_t set, uint32_t binding)
{
   const struct sgxv_descriptor_set_binding_layout *bl = &set_layout(st->layout, set)->bindings[binding];
   const enum sgxv_slot_kind kind = sgxv_slot_kind(bl->type);

   st->end[kind] = MAX2(st->end[kind], sgxv_binding_slot(st->layout, set, binding) + bl->count);
}

/* Buffer descriptors as GL's block indices: (index, offset) in the 32-bit index-offset form;
 * a dynamic buffer's offset is its binding's (sgxv_execute.c) */
static bool
lower_descriptor(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   struct lower_state *st = data;

   switch (in->intrinsic) {
   case nir_intrinsic_vulkan_resource_index: {
      const unsigned slot = sgxv_binding_slot(st->layout, nir_intrinsic_desc_set(in),
                                              nir_intrinsic_binding(in));

      take_slots(st, nir_intrinsic_desc_set(in), nir_intrinsic_binding(in));
      b->cursor = nir_before_instr(&in->instr);
      nir_def_replace(&in->def, nir_vec2(b, nir_iadd_imm(b, in->src[0].ssa, slot),
                                         nir_imm_int(b, 0)));
      return true;
   }
   case nir_intrinsic_vulkan_resource_reindex:
      b->cursor = nir_before_instr(&in->instr);
      nir_def_replace(&in->def,
                      nir_vec2(b, nir_iadd(b, nir_channel(b, in->src[0].ssa, 0), in->src[1].ssa),
                               nir_channel(b, in->src[0].ssa, 1)));
      return true;
   case nir_intrinsic_load_vulkan_descriptor:
      nir_def_replace(&in->def, in->src[0].ssa);
      return true;
   default:
      return false;
   }
}

/* Push constants are constant buffer 0, whose vec4 slots load_uniform reads (a program's
 * secondary attributes hold the ones it reads at constant offsets) */
static bool
lower_push_constant(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   struct lower_state *st = data;
   nir_def *comps[NIR_MAX_VEC_COMPONENTS];
   unsigned word;

   if (in->intrinsic != nir_intrinsic_load_push_constant)
      return false;
   if (!nir_src_is_const(in->src[0]) || in->def.bit_size != 32) {
      st->error = "push constants read at a varying offset, or not as 32-bit words";
      return false;
   }
   word = (nir_intrinsic_base(in) + nir_src_as_uint(in->src[0])) / 4;
   b->cursor = nir_before_instr(&in->instr);
   for (unsigned c = 0; c < in->def.num_components; c++) {
      nir_def *slot = nir_load_uniform(b, 4, 32, nir_imm_int(b, 0), .base = (word + c) / 4,
                                       .range = 1, .dest_type = nir_type_uint32);

      comps[c] = nir_channel(b, slot, (word + c) % 4);
   }
   nir_def_replace(&in->def, nir_vec(b, comps, in->def.num_components));
   return true;
}

/* A texture or sampler deref: its variable and array element, or the dynamic index into its
 * array */
struct ref {
   nir_variable *var;
   unsigned index, length;
   nir_def *dynamic;
};

static bool
deref_ref(nir_deref_instr *d, struct ref *r)
{
   r->index = 0;
   r->length = 1;
   r->dynamic = NULL;
   if (d->deref_type == nir_deref_type_var) {
      r->var = d->var;
      return true;
   }
   if (d->deref_type != nir_deref_type_array ||
       nir_deref_instr_parent(d)->deref_type != nir_deref_type_var)
      return false;
   r->var = nir_deref_instr_parent(d)->var;
   r->length = glsl_get_length(nir_deref_instr_parent(d)->type);
   if (nir_src_is_const(d->arr.index))
      r->index = nir_src_as_uint(d->arr.index);
   else
      r->dynamic = d->arr.index.ssa;
   return true;
}

static struct sgxv_tex_unit
make_unit(const struct ref *t, unsigned i, const struct ref *s, unsigned j, unsigned plane)
{
   struct sgxv_tex_unit unit;

   /* compared whole (memcmp): no stray padding */
   memset(&unit, 0, sizeof(unit));
   unit.set = (uint8_t)t->var->data.descriptor_set;
   unit.binding = (uint16_t)t->var->data.binding;
   unit.index = (uint16_t)i;
   unit.plane = (uint8_t)plane;
   unit.sampler = s != NULL;
   if (s) {
      unit.sampler_set = (uint8_t)s->var->data.descriptor_set;
      unit.sampler_binding = (uint16_t)s->var->data.binding;
      unit.sampler_index = (uint16_t)j;
   }
   return unit;
}

/* The first of `n` consecutive units pairing texture t and sampler s (s NULL: none), element
 * e of the run t's element i + e (dt) or i, s's j + e (ds) or j: the run already there, or a
 * new one; -1 when the units are all taken */
static int
run_units(struct sgxv_tex_units *u, unsigned n, const struct ref *t, unsigned i, bool dt,
          const struct ref *s, unsigned j, bool ds, unsigned plane)
{
   struct sgxv_tex_unit want[SGX_MAX_SAMPLERS];

   if (n > SGX_MAX_SAMPLERS)
      return -1;
   for (unsigned e = 0; e < n; e++)
      want[e] = make_unit(t, i + (dt ? e : 0), s, j + (ds ? e : 0), plane);
   for (unsigned k = 0; k + n <= u->count; k++)
      if (!memcmp(&u->unit[k], want, n * sizeof(want[0])))
         return (int)k;
   if (u->count + n > SGX_MAX_SAMPLERS)
      return -1;
   memcpy(&u->unit[u->count], want, n * sizeof(want[0]));
   u->count += n;
   return (int)(u->count - n);
}

/* A combined image sampler's Y'CbCr conversion: its immutable sampler's, the only kind that
 * has one (nir_vk_lower_ycbcr_tex) */
static const struct vk_ycbcr_conversion_state *
ycbcr_conversion(const void *data, uint32_t set, uint32_t binding, uint32_t array_index)
{
   const struct sgxv_descriptor_set_binding_layout *bl =
      &set_layout(data, set)->bindings[binding];
   const struct vk_sampler *sampler;

   assert(set != VK_NIR_YCBCR_SET_IMMUTABLE_SAMPLERS);
   if (!bl->immutable_samplers)
      return NULL;
   sampler = &bl->immutable_samplers[array_index]->vk;
   return sampler->ycbcr_conversion ? &sampler->ycbcr_conversion->state : NULL;
}

/* Texture instructions on units (struct sgxv_tex_units): a constant pair takes one unit, a
 * dynamically indexed array its elements' run of units (the run's first unit, the index as the
 * texture and sampler offset: the GL compiler selects among them) */
static bool
lower_tex(nir_builder *b, nir_instr *instr, void *data)
{
   struct lower_state *st = data;
   struct sgxv_tex_units *u = st->units;
   nir_tex_instr *tex;
   struct ref t, s;
   int ti, si, pi, base = -1;
   unsigned plane;
   bool sampler;
   nir_def *offset = NULL;

   if (instr->type != nir_instr_type_tex)
      return false;
   tex = nir_instr_as_tex(instr);
   /* a multi-planar view's plane (nir_vk_lower_ycbcr_tex), a unit of its own */
   pi = nir_tex_instr_src_index(tex, nir_tex_src_plane);
   plane = pi >= 0 ? nir_src_as_uint(tex->src[pi].src) : 0;
   ti = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   si = nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref);
   if (ti < 0)
      return false;
   if (!deref_ref(nir_src_as_deref(tex->src[ti].src), &t) ||
       (si >= 0 && !deref_ref(nir_src_as_deref(tex->src[si].src), &s))) {
      st->error = "arrays of arrays of textures";
      return false;
   }
   /* a combined sampler pairs with itself; a sampled image with no sampler (a fetch, a size)
    * with none */
   if (glsl_type_is_sampler(glsl_without_array(t.var->type)))
      s = t;
   sampler = si >= 0 || glsl_type_is_sampler(glsl_without_array(t.var->type));
   if (t.dynamic && sampler && s.var != t.var && s.dynamic) {
      st->error = "a texture and a separate sampler both indexed dynamically";
      return false;
   }
   if (t.dynamic || (sampler && s.dynamic)) {
      /* the run: every element of the dynamic array, the other's element fixed (a combined
       * sampler's both) */
      const bool dt = t.dynamic != NULL, ds = sampler && s.dynamic != NULL;

      offset = dt ? t.dynamic : s.dynamic;
      base = run_units(u, dt ? t.length : s.length, &t, dt ? 0 : t.index, dt,
                       sampler ? &s : NULL, !sampler ? 0 : ds ? 0 : s.index, ds, plane);
   } else {
      base = run_units(u, 1, &t, t.index, false, sampler ? &s : NULL,
                       sampler ? s.index : 0, false, plane);
   }
   if (base < 0) {
      st->error = "more texture units than a program has";
      return false;
   }
   b->cursor = nir_before_instr(instr);
   if (offset)
      offset = nir_u2u32(b, offset);
   nir_tex_instr_remove_src(tex, nir_tex_instr_src_index(tex, nir_tex_src_texture_deref));
   si = nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref);
   if (si >= 0)
      nir_tex_instr_remove_src(tex, si);
   pi = nir_tex_instr_src_index(tex, nir_tex_src_plane);
   if (pi >= 0)
      nir_tex_instr_remove_src(tex, pi);
   tex->texture_index = tex->sampler_index = (unsigned)base;
   if (offset) {
      nir_tex_instr_add_src(tex, nir_tex_src_texture_offset, offset);
      nir_tex_instr_add_src(tex, nir_tex_src_sampler_offset, offset);
   }
   return true;
}

/* An image's unit: its binding's slot plus its array index, as GL's units
 * (gl_nir_lower_images) */
static bool
lower_image(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   nir_deref_instr *deref;
   nir_variable *var;
   nir_def *unit;

   switch (in->intrinsic) {
   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
   case nir_intrinsic_image_deref_size:
   case nir_intrinsic_image_deref_samples:
      break;
   default:
      return false;
   }
   deref = nir_src_as_deref(in->src[0]);
   var = nir_deref_instr_get_variable(deref);
   b->cursor = nir_before_instr(&in->instr);
   unit = deref->deref_type == nir_deref_type_array
             ? nir_iadd_imm(b, deref->arr.index.ssa, var->data.binding)
             : nir_imm_int(b, var->data.binding);
   nir_rewrite_image_intrinsic(in, unit, false);
   if (b->shader->options->lower_image_offset_to_range_base)
      nir_intrinsic_set_range_base(in, 0);
   /* a 1D image is the 2D one of a row it is (sgxv_device.c): y 0, the layer the third */
   if (nir_intrinsic_image_dim(in) == GLSL_SAMPLER_DIM_1D) {
      const bool array = nir_intrinsic_image_array(in);

      nir_intrinsic_set_image_dim(in, GLSL_SAMPLER_DIM_2D);
      if (in->intrinsic == nir_intrinsic_image_size) {
         nir_def *size;

         in->def.num_components = array ? 3 : 2;
         in->num_components = in->def.num_components;
         b->cursor = nir_after_instr(&in->instr);
         size = array ? nir_vec2(b, nir_channel(b, &in->def, 0), nir_channel(b, &in->def, 2))
                      : nir_channel(b, &in->def, 0);
         nir_def_rewrite_uses_after(&in->def, size);
      } else if (in->intrinsic != nir_intrinsic_image_samples) {
         nir_def *c = in->src[1].ssa;

         nir_src_rewrite(&in->src[1],
                         nir_vec4(b, nir_channel(b, c, 0), nir_imm_int(b, 0),
                                  array ? nir_channel(b, c, 1) : nir_imm_int(b, 0),
                                  nir_channel(b, c, 3)));
      }
   }
   return true;
}

/* Workgroup memory's variables at byte offsets */
static void
shared_type_info(const struct glsl_type *type, unsigned *size, unsigned *align)
{
   const unsigned comp = glsl_type_is_boolean(type) ? 4 : glsl_get_bit_size(type) / 8;

   assert(glsl_type_is_vector_or_scalar(type));
   *size = comp * glsl_get_vector_elements(type);
   *align = comp;
}

/* Vulkan's clip volume is 0 <= z <= w; the TA clips at GL's -w <= z <= w: z as 2z - w, the
 * viewport mapping GL's range to the depth range (sgxv_execute.c) */
static bool
lower_position_z_instr(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   nir_variable *var;
   nir_def *pos;

   if (in->intrinsic != nir_intrinsic_store_deref)
      return false;
   var = nir_deref_instr_get_variable(nir_src_as_deref(in->src[0]));
   if (!var || var->data.mode != nir_var_shader_out || var->data.location != VARYING_SLOT_POS)
      return false;
   assert(nir_intrinsic_write_mask(in) == 0xf);
   b->cursor = nir_before_instr(&in->instr);
   pos = in->src[1].ssa;
   nir_src_rewrite(&in->src[1],
                   nir_vec4(b, nir_channel(b, pos, 0), nir_channel(b, pos, 1),
                            nir_fsub(b, nir_fmul_imm(b, nir_channel(b, pos, 2), 2.0f),
                                     nir_channel(b, pos, 3)),
                            nir_channel(b, pos, 3)));
   return true;
}

/* in the last stage before the rasterizer (sgxv_pipeline.c) */
void
sgxv_lower_position_z(nir_shader *nir)
{
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_position_z_instr, nir_metadata_control_flow,
            NULL);
}

static int
compare_location(const void *a, const void *b)
{
   const nir_variable *va = *(const nir_variable *const *)a;
   const nir_variable *vb = *(const nir_variable *const *)b;

   return va->data.location - vb->data.location;
}

static void
optimize(nir_shader *nir)
{
   bool progress;

   do {
      progress = false;
      NIR_PASS(progress, nir, nir_split_array_vars, nir_var_function_temp);
      NIR_PASS(progress, nir, nir_shrink_vec_array_vars, nir_var_function_temp);
      NIR_PASS(progress, nir, nir_opt_deref);
      NIR_PASS(progress, nir, nir_lower_vars_to_ssa);
      NIR_PASS(progress, nir, nir_opt_copy_prop_vars);
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_dce);
      NIR_PASS(progress, nir, nir_opt_remove_phis);
      if (nir->info.stage == MESA_SHADER_FRAGMENT)
         NIR_PASS(progress, nir, nir_opt_phi_precision);
      NIR_PASS(progress, nir, nir_opt_dead_cf);
      NIR_PASS(progress, nir, nir_opt_cse);
      NIR_PASS(progress, nir, nir_opt_algebraic);
      NIR_PASS(progress, nir, nir_opt_constant_folding);
      NIR_PASS(progress, nir, nir_opt_undef);
      NIR_PASS(progress, nir, nir_opt_loop_unroll);
   } while (progress);
}

/* A geometry shader that passes the vertex shader's primitives on without their adjacent
 * vertices: Vulkan's adjacency topologies drawn without one (the GL driver draws adjacency
 * only into a geometry program) */
nir_shader *
sgxv_passthrough_gs(const nir_shader *vs, enum mesa_prim prim)
{
   nir_shader *nir = nir_create_passthrough_gs(sgx_nir_options(), vs, prim, prim, false, false,
                                               false);

   nir_assign_io_var_locations(nir, nir_var_shader_in);
   nir_assign_io_var_locations(nir, nir_var_shader_out);
   optimize(nir);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   return nir;
}

/* Input attachments as texel fetches of the attachment's view at the fragment's position
 * (nir_lower_input_attachments makes SUBPASS fetches of x, y and the layer): 2D ones, the
 * layer 0 without layered rendering, the variable a texture's on a unit without a sampler
 * (sgxv_execute.c binds the attachment's image view there) */
static bool
subpass_fetch(nir_builder *b, nir_instr *instr, void *data)
{
   nir_tex_instr *tex;
   int ci;

   if (instr->type != nir_instr_type_tex)
      return false;
   tex = nir_instr_as_tex(instr);
   if (tex->sampler_dim != GLSL_SAMPLER_DIM_SUBPASS &&
       tex->sampler_dim != GLSL_SAMPLER_DIM_SUBPASS_MS)
      return false;
   ci = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   b->cursor = nir_before_instr(instr);
   nir_src_rewrite(&tex->src[ci].src, nir_trim_vector(b, tex->src[ci].src.ssa, 2));
   tex->coord_components = 2;
   tex->is_array = false;
   tex->sampler_dim = tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS ? GLSL_SAMPLER_DIM_2D
                                                                  : GLSL_SAMPLER_DIM_MS;
   return true;
}

/* An input attachment that is one of the subpass's colour attachments (the render pass's map,
 * ial): the target's pixel as the fragment started, read on the chip (the GL driver's
 * framebuffer fetch, sgx_vec.cpp TargetColour), not the attachment's memory, which the render
 * still holds */
static bool
target_read(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   nir_def **fb = data;
   nir_variable *var;

   if (in->intrinsic != nir_intrinsic_image_deref_load)
      return false;
   var = nir_deref_instr_get_variable(nir_src_as_deref(in->src[0]));
   if (!var || glsl_get_sampler_dim(glsl_without_array(var->type)) != GLSL_SAMPLER_DIM_SUBPASS ||
       var->data.index >= MESA_VK_MAX_COLOR_ATTACHMENTS || !fb[var->data.index])
      return false;
   nir_def_replace(&in->def, nir_pad_vector(b, fb[var->data.index], in->def.num_components));
   return true;
}

static bool
lower_target_reads(nir_shader *nir, const struct vk_input_attachment_location_state *ial)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_def *fb[MESA_VK_MAX_COLOR_ATTACHMENTS] = { 0 };
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   bool any = false;

   if (!ial || ial->color_attachment_count == MESA_VK_COLOR_ATTACHMENT_COUNT_UNKNOWN)
      return false;
   nir_foreach_variable_with_modes(var, nir, nir_var_image) {
      const struct glsl_type *bare = glsl_without_array(var->type);
      unsigned a;

      if (glsl_get_sampler_dim(bare) != GLSL_SAMPLER_DIM_SUBPASS ||
          var->data.index >= MESA_VK_MAX_COLOR_ATTACHMENTS || fb[var->data.index])
         continue;
      for (a = 0; a < ial->color_attachment_count; a++)
         if (ial->color_map[a] == var->data.index)
            break;
      if (a == ial->color_attachment_count)
         continue;

      nir_variable *out = nir_find_variable_with_location(nir, nir_var_shader_out,
                                                          FRAG_RESULT_DATA0 + a);

      if (!out) {
         out = nir_variable_create(nir, nir_var_shader_out,
                                   glsl_vector_type(glsl_get_sampler_result_type(bare), 4),
                                   "input attachment's target");
         out->data.location = FRAG_RESULT_DATA0 + a;
      }
      out->data.fb_fetch_output = true;
      fb[var->data.index] = nir_load_var(&b, out);
      any = true;
   }
   if (any)
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, target_read, nir_metadata_control_flow, fb);
   return any;
}

static void
lower_input_attachments(nir_shader *nir, const struct vk_input_attachment_location_state *ial)
{
   const nir_input_attachment_options ia = { 0 };
   const bool read = lower_target_reads(nir, ial);
   bool progress = false;

   NIR_PASS(progress, nir, nir_lower_input_attachments, &ia);
   if (!progress && !read)
      return;
   NIR_PASS(_, nir, nir_shader_instructions_pass, subpass_fetch, nir_metadata_control_flow, NULL);
   nir_foreach_variable_with_modes(var, nir, nir_var_image) {
      const struct glsl_type *bare = glsl_without_array(var->type);
      const enum glsl_sampler_dim dim = glsl_get_sampler_dim(bare);

      if (dim != GLSL_SAMPLER_DIM_SUBPASS && dim != GLSL_SAMPLER_DIM_SUBPASS_MS)
         continue;
      var->type = glsl_type_wrap_in_arrays(
         glsl_texture_type(dim == GLSL_SAMPLER_DIM_SUBPASS ? GLSL_SAMPLER_DIM_2D
                                                           : GLSL_SAMPLER_DIM_MS,
                           false, glsl_get_sampler_result_type(bare)),
         var->type);
      var->data.mode = nir_var_uniform;
   }
   nir_fixup_deref_types(nir);
   nir_fixup_deref_modes(nir);
   /* the layer the lowering asked for, and the variables of attachments read on the chip,
    * unused now */
   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_image | nir_var_uniform, NULL);
}

/* The inputs and outputs indexed by a value past their vertex (a loop's counter): each access an
 * if-else tree of constant indices, as GL's linker makes them, for the split below, which reads
 * an index as a constant (a control shader's loop over a patch array stored every element at
 * one place: dEQP-VK tessellation.user_defined_io, DevKit gap7). A vertex index stays a value;
 * compact and per-view arrays are not split. */
static bool
lower_indirect_io(nir_shader *nir)
{
   struct set *vars = _mesa_pointer_set_create(NULL);
   bool progress = false;

   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            nir_deref_instr *d, *parent;
            nir_variable *var;

            if (instr->type != nir_instr_type_deref)
               continue;
            d = nir_instr_as_deref(instr);
            if (d->deref_type != nir_deref_type_array || nir_src_is_const(d->arr.index) ||
                !nir_deref_mode_is_one_of(d, nir_var_shader_in | nir_var_shader_out))
               continue;
            var = nir_deref_instr_get_variable(d);
            parent = nir_deref_instr_parent(d);
            if (!var || var->data.compact || var->data.per_view ||
                (parent->deref_type == nir_deref_type_var &&
                 nir_is_arrayed_io(var, nir->info.stage)))
               continue;
            _mesa_set_add(vars, var);
         }
      }
   }
   if (vars->entries)
      progress = nir_lower_indirect_var_derefs_to_if_else_trees(nir, vars);
   _mesa_set_destroy(vars, NULL);
   return progress;
}

/* A struct between the stages a variable a member, at the locations the members take one after
 * another, as GL's linker leaves them (nir_lower_io_array_vars_to_elements splits no structs);
 * a member that is a struct is split in the next round */
static bool
split_io_structs(nir_shader *nir)
{
   bool progress = false, again = true;

   while (again) {
      again = false;
      nir_foreach_variable_with_modes_safe(var, nir, nir_var_shader_in | nir_var_shader_out) {
         const struct glsl_type *t = var->type;
         nir_variable *members[16];
         unsigned slot = 0;

         if (!glsl_type_is_struct(t))
            continue;
         assert(glsl_get_length(t) <= ARRAY_SIZE(members));
         for (unsigned i = 0; i < glsl_get_length(t); i++) {
            nir_variable *m = nir_variable_clone(var, nir);
            const unsigned precision = glsl_get_struct_field_data(t, i)->precision;

            m->type = glsl_get_struct_field(t, i);
            nir_variable_set_namef(nir, m, "%s_%s", var->name ? var->name : "",
                                   glsl_get_struct_elem_name(t, i));
            m->data.location = var->data.location + slot;
            m->data.location_frac = 0;
            if (precision != GLSL_PRECISION_NONE)
               m->data.precision = precision;
            nir_shader_add_variable(nir, m);
            members[i] = m;
            slot += glsl_count_attribute_slots(m->type, false);
         }
         nir_foreach_function_impl(impl, nir) {
            nir_builder b = nir_builder_create(impl);

            nir_foreach_block(block, impl) {
               nir_foreach_instr_safe(instr, block) {
                  nir_deref_instr *d, *parent;

                  if (instr->type != nir_instr_type_deref)
                     continue;
                  d = nir_instr_as_deref(instr);
                  if (d->deref_type != nir_deref_type_struct)
                     continue;
                  parent = nir_deref_instr_parent(d);
                  if (parent->deref_type != nir_deref_type_var || parent->var != var)
                     continue;
                  b.cursor = nir_before_instr(instr);
                  nir_def_rewrite_uses(&d->def,
                                       &nir_build_deref_var(&b, members[d->strct.index])->def);
                  nir_instr_remove(instr);
               }
            }
            nir_remove_dead_derefs_impl(impl);
            nir_progress(true, impl, nir_metadata_control_flow);
         }
         exec_node_remove(&var->node);
         progress = again = true;
      }
   }
   return progress;
}

struct sgxv_cached_shader {
   struct vk_pipeline_cache_object base;
   blake3_hash key;
   struct sgxv_tex_units units;
   uint32_t nir_size;
   uint8_t nir_data[];
};

static bool
sgxv_cached_shader_serialize(struct vk_pipeline_cache_object *object, struct blob *blob)
{
   struct sgxv_cached_shader *s = container_of(object, struct sgxv_cached_shader, base);

   blob_write_bytes(blob, &s->units, sizeof(s->units));
   blob_write_uint32(blob, s->nir_size);
   blob_write_bytes(blob, s->nir_data, s->nir_size);
   return !blob->out_of_memory;
}

static void
sgxv_cached_shader_destroy(struct vk_device *device, struct vk_pipeline_cache_object *object)
{
   struct sgxv_cached_shader *s = container_of(object, struct sgxv_cached_shader, base);

   vk_pipeline_cache_object_finish(&s->base);
   vk_free(&device->alloc, s);
}

static struct vk_pipeline_cache_object *
sgxv_cached_shader_deserialize(struct vk_pipeline_cache *cache, const void *key_data,
                               size_t key_size, struct blob_reader *blob);

static const struct vk_pipeline_cache_object_ops sgxv_cached_shader_ops = {
   .serialize = sgxv_cached_shader_serialize,
   .deserialize = sgxv_cached_shader_deserialize,
   .destroy = sgxv_cached_shader_destroy,
};

static struct vk_pipeline_cache_object *
sgxv_cached_shader_deserialize(struct vk_pipeline_cache *cache, const void *key_data,
                               size_t key_size, struct blob_reader *blob)
{
   struct sgxv_tex_units units;
   uint32_t nir_size;

   if (key_size != sizeof(blake3_hash))
      return NULL;
   blob_copy_bytes(blob, &units, sizeof(units));
   nir_size = blob_read_uint32(blob);
   if (blob->overrun)
      return NULL;
   const void *nir_bytes = blob_read_bytes(blob, nir_size);
   if (!nir_bytes || blob->overrun)
      return NULL;

   struct sgxv_cached_shader *s =
      vk_alloc(&cache->base.device->alloc, sizeof(*s) + nir_size, 8,
               VK_SYSTEM_ALLOCATION_SCOPE_CACHE);
   if (!s)
      return NULL;
   memcpy(s->key, key_data, sizeof(s->key));
   vk_pipeline_cache_object_init(cache->base.device, &s->base, &sgxv_cached_shader_ops,
                                 s->key, sizeof(s->key));
   s->units = units;
   s->nir_size = nir_size;
   memcpy(s->nir_data, nir_bytes, nir_size);
   s->base.data_size = sizeof(units) + sizeof(nir_size) + nir_size;
   return &s->base;
}

static void
hash_shader_key(const VkPipelineShaderStageCreateInfo *stage,
                const struct vk_pipeline_layout *layout,
                const struct vk_input_attachment_location_state *ial,
                blake3_hash out_key)
{
   blake3_hash stage_hash;
   struct mesa_blake3 ctx;
   static const uint32_t magic = 0x53475857u; /* "SGXV" v2 (fragment FP16 RelaxedPrecision) */

   vk_pipeline_hash_shader_stage(0, stage, NULL, stage_hash);
   _mesa_blake3_init(&ctx);
   _mesa_blake3_update(&ctx, &magic, sizeof(magic));
   _mesa_blake3_update(&ctx, stage_hash, sizeof(stage_hash));
   _mesa_blake3_update(&ctx, &layout->set_count, sizeof(layout->set_count));
   for (uint32_t set = 0; set < layout->set_count; set++) {
      const struct sgxv_descriptor_set_layout *l = layout->set_layouts[set] ?
         container_of(layout->set_layouts[set], struct sgxv_descriptor_set_layout, vk) : NULL;
      uint32_t bcount = l ? l->binding_count : 0;
      _mesa_blake3_update(&ctx, &bcount, sizeof(bcount));
      for (uint32_t b = 0; l && b < l->binding_count; b++) {
         const struct sgxv_descriptor_set_binding_layout *bl = &l->bindings[b];
         _mesa_blake3_update(&ctx, &bl->type, sizeof(bl->type));
         _mesa_blake3_update(&ctx, &bl->count, sizeof(bl->count));
         _mesa_blake3_update(&ctx, &bl->first, sizeof(bl->first));
         uint8_t has_imm = bl->immutable_samplers != NULL;
         _mesa_blake3_update(&ctx, &has_imm, sizeof(has_imm));
      }
   }
   if (ial)
      _mesa_blake3_update(&ctx, ial, sizeof(*ial));
   _mesa_blake3_final(&ctx, out_key);
}

VkResult
sgxv_shader_to_nir(struct sgxv_device *dev, struct vk_pipeline_cache *cache,
                   const VkPipelineShaderStageCreateInfo *stage,
                   const struct vk_pipeline_layout *layout,
                   const struct vk_input_attachment_location_state *ial, nir_shader **out,
                   struct sgxv_tex_units *units)
{
   blake3_hash cache_key;

   if (cache) {
      bool cache_hit = false;
      hash_shader_key(stage, layout, ial, cache_key);
      struct vk_pipeline_cache_object *obj =
         vk_pipeline_cache_lookup_object(cache, cache_key, sizeof(cache_key),
                                         &sgxv_cached_shader_ops, &cache_hit);
      if (obj) {
         struct sgxv_cached_shader *s = container_of(obj, struct sgxv_cached_shader, base);
         struct blob_reader reader;

         blob_reader_init(&reader, s->nir_data, s->nir_size);
         nir_shader *nir = nir_deserialize(NULL, sgx_nir_options(), &reader);
         *units = s->units;
         vk_pipeline_cache_object_unref(&dev->vk, obj);
         if (nir) {
            *out = nir;
            return VK_SUCCESS;
         }
      }
   }
   const struct spirv_to_nir_options spirv_options = {
      .environment = NIR_SPIRV_VULKAN,
      .ubo_addr_format = nir_address_format_32bit_index_offset,
      .ssbo_addr_format = nir_address_format_32bit_index_offset,
      .push_const_addr_format = nir_address_format_32bit_offset,
      .shared_addr_format = nir_address_format_32bit_offset,
      .phys_ssbo_addr_format = nir_address_format_32bit_global,
      .constant_addr_format = nir_address_format_32bit_global,
      .mediump_16bit_alu = stage->stage == VK_SHADER_STAGE_FRAGMENT_BIT,
      .mediump_16bit_float_only = true,
      .mediump_16bit_derivatives = false,
   };
   struct lower_state st = { .layout = layout };
   nir_variable *vars[SGX_MAX_ATTRIBS];
   unsigned n = 0;
   nir_shader *nir;
   VkResult result;

   result = vk_pipeline_shader_stage_to_nir(&dev->vk, 0, stage, &spirv_options,
                                            sgx_nir_options(), NULL, &nir);
   if (result != VK_SUCCESS)
      return result;

   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      /* gl_FragCoord as GL's: the position's iterator (sgx_vec.cpp), no system value; the
       * primitive ID as GL's, the flat varying a geometry shader writes */
      const nir_lower_sysvals_to_varyings_options sysvals = { .frag_coord = true,
                                                              .primitive_id = true };

      lower_input_attachments(nir, ial);
      NIR_PASS(_, nir, nir_lower_sysvals_to_varyings, &sysvals);
   }
   /* the inputs and outputs read and written whole (a matrix's OpLoad) as copies, and those as
    * a load or store a vector: the split below takes a whole matrix's load for its first
    * column alone (a fragment shader's mat2 input read its second column undefined: dEQP-VK
    * glsl.matrix, DevKit vk32) */
   NIR_PASS(_, nir, nir_lower_io_vars_to_temporaries, nir_shader_get_entrypoint(nir),
            nir_var_shader_out | nir_var_shader_in);     /* not a control program's: shared */
   NIR_PASS(_, nir, nir_split_var_copies);
   NIR_PASS(_, nir, nir_lower_var_copies);
   NIR_PASS(_, nir, split_io_structs);
   NIR_PASS(_, nir, lower_indirect_io);
   /* arrays and matrices between the stages a variable a location, as GL's linker leaves them
    * (the fragment program finds an iterator by an input's location) */
   NIR_PASS(_, nir, nir_lower_io_array_vars_to_elements_no_indirects, false);
   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   NIR_PASS(_, nir, nir_lower_system_values);
   NIR_PASS(_, nir, nir_remove_dead_variables,
            nir_var_shader_in | nir_var_shader_out | nir_var_system_value, NULL);

   if (nir->info.stage == MESA_SHADER_COMPUTE) {
      if (!nir->info.shared_memory_explicit_layout)
         NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, nir_var_mem_shared,
                  shared_type_info);
      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_shared,
               nir_address_format_32bit_offset);
   }

   /* buffers and push constants */
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_descriptor, nir_metadata_control_flow,
            &st);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_ubo | nir_var_mem_ssbo,
            nir_address_format_32bit_index_offset);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_push_const,
            nir_address_format_32bit_offset);
   /* the offsets the struct members add up to, as constants */
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_push_constant, nir_metadata_control_flow,
            &st);
   nir->num_uniforms = SGXV_PUSH_CONSTANTS / 16;

   /* 1D sampling as 2D (1D images are 2D ones of a row, sgxv_device.c) */
   {
      const nir_lower_tex_options tex_options = { .lower_1d = true };

      NIR_PASS(_, nir, nir_lower_tex, &tex_options);
   }
   /* Y'CbCr conversions: each plane read on its own unit (lower_tex), converted in the
    * program, as GL's YV12 imports */
   NIR_PASS(_, nir, nir_vk_lower_ycbcr_tex, ycbcr_conversion, layout);
   /* textures on the shader's units; images at their slots */
   memset(units, 0, sizeof(*units));
   st.units = units;
   NIR_PASS(_, nir, nir_shader_instructions_pass, lower_tex, nir_metadata_control_flow, &st);
   nir_foreach_variable_with_modes(var, nir, nir_var_image) {
      const struct glsl_type *type = glsl_without_array(var->type);

      if (!glsl_type_is_image(type))
         continue;
      take_slots(&st, var->data.descriptor_set, var->data.binding);
      var->data.binding = sgxv_binding_slot(layout, var->data.descriptor_set, var->data.binding);
      var->data.descriptor_set = 0;
   }
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_image, nir_metadata_control_flow, NULL);

   /* the vertex program's attributes in location order, the vertex elements' (sgxv_pipeline.c);
    * the varyings and outputs at driver locations by location */
   if (nir->info.stage == MESA_SHADER_VERTEX) {
      nir_foreach_shader_in_variable(var, nir) {
         assert(n < SGX_MAX_ATTRIBS);
         vars[n++] = var;
      }
      qsort(vars, n, sizeof(vars[0]), compare_location);
      for (unsigned i = 0; i < n; i++)
         vars[i]->data.driver_location = i;
   } else {
      nir_assign_io_var_locations(nir, nir_var_shader_in);
   }
   nir_assign_io_var_locations(nir, nir_var_shader_out);

   optimize(nir);
   /* temporaries still indexed by a value as if-else trees, as st/mesa makes them for the GL
    * driver (psp2sgx_screen.c indirect_temp_addr): after the unroller, which takes a loop over
    * an array for its length (sgx_nir_options force_indirect_unrolling; lowered first, a loop
    * to a uniform's count kept its trees and read wrong, dEQP-VK glsl.indexing, DevKit vk35) */
   {
      bool lowered = false;

      NIR_PASS(lowered, nir, nir_lower_indirect_derefs_to_if_else_trees, nir_var_function_temp,
               UINT32_MAX);
      if (lowered)
         optimize(nir);
   }
   NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_function_temp, NULL);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   /* the counts take the slots: GL's are dense, a layout's need not be */
   nir->info.num_ubos = st.end[SGXV_SLOT_UBO];
   nir->info.num_ssbos = st.end[SGXV_SLOT_SSBO];
   nir->info.num_textures = units->count;
   nir->info.num_images = st.end[SGXV_SLOT_IMAGE];
   if (st.end[SGXV_SLOT_UBO] + 1 > SGX_MAX_UBOS || st.end[SGXV_SLOT_SSBO] > SGX_MAX_SSBOS ||
       st.end[SGXV_SLOT_IMAGE] > SGX_MAX_IMAGES)
      st.error = "more buffers, textures or images than a program has units for";

   if (st.error) {
      mesa_loge("sgxv: %s shader: %s", _mesa_shader_stage_to_string(nir->info.stage), st.error);
      result = vk_errorf(dev, VK_ERROR_UNKNOWN, "%s shader: %s",
                         _mesa_shader_stage_to_string(nir->info.stage), st.error);
      ralloc_free(nir);
      return result;
   }
   if (cache) {
      struct blob blob;
      blob_init(&blob);
      nir_serialize(&blob, nir, false);
      if (!blob.out_of_memory) {
         struct sgxv_cached_shader *s =
            vk_alloc(&dev->vk.alloc, sizeof(*s) + blob.size, 8,
                     VK_SYSTEM_ALLOCATION_SCOPE_CACHE);
         if (s) {
            memcpy(s->key, cache_key, sizeof(cache_key));
            vk_pipeline_cache_object_init(&dev->vk, &s->base, &sgxv_cached_shader_ops,
                                          s->key, sizeof(s->key));
            s->units = *units;
            s->nir_size = (uint32_t)blob.size;
            memcpy(s->nir_data, blob.data, blob.size);
            s->base.data_size = sizeof(s->units) + sizeof(s->nir_size) + s->nir_size;
            struct vk_pipeline_cache_object *added =
               vk_pipeline_cache_add_object(cache, &s->base);
            vk_pipeline_cache_object_unref(&dev->vk, added);
         }
      }
      blob_finish(&blob);
   }
   *out = nir;
   return VK_SUCCESS;
}
