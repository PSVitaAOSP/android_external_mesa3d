/*
 * Copyright © 2026 Willi Ye
 * SPDX-License-Identifier: MIT
 *
 * Tessellation (ES 3.2) on a core without the stages: three passes a draw
 * (psp2sgx_draw.c tess_draw), sharing the draw's tessellation memory (sgx_compiler.h:
 * a header, a record per patch).
 *
 *  1. The control pass, a render of its own: a vertex variant of the vertex program
 *     (key vs.tcs_id) drawn as points, IR1 the patch (each instance's in turn), IR0 the
 *     control program's invocation. It loads the patch's input vertices itself (as the
 *     geometry variants do, sgx_nir_gs.c), runs the vertex program on each, then the
 *     control program, whose output and level writes go to the patch's record; its reads of
 *     outputs take what it wrote itself. A program with barriers runs once a patch, each
 *     stretch between barriers for every invocation in turn (serialize_tcs), its reads of
 *     vertex outputs any vertex's, from the record. The vertex program's memory writes and
 *     atomics run for each invocation that runs it.
 *  2. The count pass (sgx_nir_tess_count_program, one invocation): each patch's levels
 *     clamped and rounded, its primitives counted and its first place in the feedback
 *     buffers, into its record; the largest count as the evaluation draw's numbers.
 *  3. The evaluation draw, indirect from those numbers: the evaluation program as a vertex
 *     variant (key vs.tes), IR1 the patch, IR0 (primitive x corners + corner). A vertex finds
 *     its corner's place in the patch's tessellation (tess_coord) and runs the evaluation
 *     program there, its inputs from the record; a slot past the patch's count is put
 *     outside the clip volume. With a geometry program (key vs.gs_id), this variant is the
 *     one sgx_nir_merge_gs runs on each input vertex: the generated primitive p's corner j
 *     is its vertex (p x corners + j), as the topologies' lists number them.
 *
 * The tessellation (ES 3.2 11.1.2.2): an edge of n segments at level f has its points
 * (f - n + 2k) / 2f from the nearer end (n - 2 equal segments and two shorter ones at the
 * ends, all equal at f = n), mirrored, on a 2^-23 grid so that 1 - x and the barycentric
 * sums are exact. A triangle's inner rings have their corners on the medians and their
 * edges' points over the inner level's subdivision; a quad has one ring with a grid inside.
 * The strip between two rings (the outer edge and the first ring) of a and b segments is
 * a's triangles, triangle i to b point floor((2i + 1) b / 2a), then b's, each to the a point
 * between its ends; where a = b + 2 (every inner ring's strip, the outer one at the inner
 * level) the grid's cells instead, a's triangle i to b point min(i, b) and b's triangle j to a
 * point j + 1, each triangle half a cell as other tessellators make them (dEQP's grid cases
 * find the cells from their triangles). Every triangle is clockwise in (u, v), its last two
 * corners swapped for ccw.
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_xfb_info.h"
#include "util/bitscan.h"
#include "util/hash_table.h"

#include "sgx_compiler.h"

unsigned
sgx_tess_patch_bytes(unsigned out_vertices, uint64_t vmask, uint32_t pmask)
{
   return SGX_TESS_INFO + SGX_TESS_LEVELS +
          16 * (util_bitcount(pmask) + out_vertices * util_bitcount64(vmask));
}

/* the evaluation draw's vertices a primitive */
unsigned
sgx_tess_corners(const struct sgx_key *key)
{
   return key->vs.tess_points ? 1 : key->vs.tess_prim == SGX_TESS_ISOLINES ? 2 : 3;
}

/* the record's offsets: a patch output's, an output vertex's slot */
static unsigned
patch_offset(const struct sgx_key *key, unsigned loc)
{
   if (loc == VARYING_SLOT_TESS_LEVEL_OUTER)
      return SGX_TESS_INFO;
   if (loc == VARYING_SLOT_TESS_LEVEL_INNER)
      return SGX_TESS_INFO + 16;
   assert(loc >= VARYING_SLOT_PATCH0);
   return SGX_TESS_INFO + SGX_TESS_LEVELS +
          16 * util_bitcount(key->vs.tess_pmask & BITFIELD_MASK(loc - VARYING_SLOT_PATCH0));
}

static unsigned
vertex_base(const struct sgx_key *key)
{
   return SGX_TESS_INFO + SGX_TESS_LEVELS + 16 * util_bitcount(key->vs.tess_pmask);
}

static unsigned
vertex_slots(const struct sgx_key *key)
{
   return util_bitcount64(key->vs.tess_vmask);
}

static unsigned
vertex_rank(const struct sgx_key *key, unsigned loc)
{
   return util_bitcount64(key->vs.tess_vmask & BITFIELD64_MASK(loc));
}

/* the slots [loc, loc + n) all kept (an array read at a run-time index stays inside) */
static bool
vertex_kept(const struct sgx_key *key, unsigned loc, unsigned n)
{
   return loc + n <= 64 && (key->vs.tess_vmask & (BITFIELD64_MASK(n) << loc)) ==
                           (BITFIELD64_MASK(n) << loc);
}

static bool
patch_kept(const struct sgx_key *key, unsigned loc, unsigned n)
{
   if (loc == VARYING_SLOT_TESS_LEVEL_OUTER || loc == VARYING_SLOT_TESS_LEVEL_INNER)
      return n == 1;
   if (loc < VARYING_SLOT_PATCH0 || loc + n > VARYING_SLOT_PATCH0 + 32)
      return false;
   const uint32_t m = BITFIELD_MASK(n) << (loc - VARYING_SLOT_PATCH0);

   return (key->vs.tess_pmask & m) == m;
}

static nir_variable *
vec4_var(nir_shader *s, nir_function_impl *impl, const char *name)
{
   return impl ? nir_local_variable_create(impl, glsl_vec4_type(), name) :
                 nir_variable_create(s, nir_var_shader_temp, glsl_vec4_type(), name);
}

/* v widened to a vec4 at component comp (undefined elsewhere), with its write mask */
static nir_def *
at_component(nir_builder *b, nir_def *v, unsigned comp)
{
   nir_def *c[4];

   for (unsigned i = 0; i < 4; i++)
      c[i] = i >= comp && i < comp + v->num_components ? nir_channel(b, v, i - comp) :
                                                       nir_undef(b, 1, 32);
   return nir_vec(b, c, 4);
}

static nir_def *
load_block(nir_builder *b, unsigned comps, nir_def *offset)
{
   return nir_load_ssbo(b, comps, 32, nir_imm_int(b, SGX_TESS_SSBO), offset, .align_mul = 4,
                        .align_offset = 0);
}

/* ---- the control pass ---- */

struct tcs_state {
   const struct sgx_key *key;
   unsigned n_in, n_loc;
   uint8_t loc[VARYING_SLOT_MAX];
   int loc_index[VARYING_SLOT_MAX];
   /* what this invocation wrote: its vertex's outputs and the patch's */
   nir_variable *own[VARYING_SLOT_TESS_MAX];
   /* a program with barriers (serialize_tcs): its vertex outputs read from the record */
   bool serial;
   const char *refused;
};

/* params: 0 the invocation, 1 the patch (gl_PrimitiveID), 2 the record's offset, then each
 * input vertex's outputs (vertex j's location loc[i] at 3 + j x n_loc + i) */
#define TCS_PARAM_INV 0
#define TCS_PARAM_PRIM 1
#define TCS_PARAM_REC 2
#define TCS_PARAM_VTX 3

static nir_variable *
own_var(struct tcs_state *st, nir_function_impl *impl, unsigned l)
{
   if (!st->own[l])
      st->own[l] = vec4_var(NULL, impl, "tcs_own");
   return st->own[l];
}

static bool
exec_barrier(const nir_instr *instr)
{
   return instr->type == nir_instr_type_intrinsic &&
          nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_barrier &&
          nir_intrinsic_execution_scope(nir_instr_as_intrinsic(instr)) != SCOPE_NONE;
}

bool
sgx_nir_tcs_has_barrier(nir_shader *tcs)
{
   nir_foreach_function_impl(impl, tcs)
      nir_foreach_block(block, impl)
         nir_foreach_instr(instr, block)
            if (exec_barrier(instr))
               return true;
   return false;
}

/*
 * A control program with barriers, which stand in main outside control flow (ES 3.2
 * 11.1.1.1), as one run for the whole patch: each stretch between barriers once for every
 * invocation in turn, gl_InvocationID that invocation's constant; a value one stretch makes
 * for a later one is the same invocation's copy's. A local variable stays in one stretch.
 */
static const char *
serialize_tcs(nir_function_impl *impl, unsigned n)
{
   nir_instr *bar[16];
   nir_cf_list seg[ARRAY_SIZE(bar) + 1];
   struct hash_table *remap[32];
   struct hash_table *var_seg = _mesa_pointer_hash_table_create(NULL);
   nir_variable *inv = nir_local_variable_create(impl, glsl_uint_type(), "tcs_inv");
   nir_builder b = nir_builder_create(impl);
   const char *refused = NULL;
   unsigned nb = 0;

   assert(n && n <= ARRAY_SIZE(remap));
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (exec_barrier(instr)) {
            if (block->cf_node.parent != &impl->cf_node)
               refused = "a control program's barrier() inside control flow";
            else if (nb == ARRAY_SIZE(bar))
               refused = "a control program of more than 16 barriers";
            else
               bar[nb++] = instr;
         } else if (instr->type == nir_instr_type_intrinsic &&
                    nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_invocation_id) {
            b.cursor = nir_before_instr(instr);
            nir_def_replace(&nir_instr_as_intrinsic(instr)->def, nir_load_var(&b, inv));
         } else if (instr->type == nir_instr_type_deref &&
                    nir_instr_as_deref(instr)->deref_type == nir_deref_type_var &&
                    nir_instr_as_deref(instr)->var->data.mode == nir_var_function_temp &&
                    nir_instr_as_deref(instr)->var != inv) {
            nir_variable *var = nir_instr_as_deref(instr)->var;
            struct hash_entry *e = _mesa_hash_table_search(var_seg, var);

            if (!e)
               _mesa_hash_table_insert(var_seg, var, (void *)(uintptr_t)(nb + 1));
            else if ((uintptr_t)e->data != nb + 1)
               refused = "a control program's local variable across a barrier";
         }
      }
   }
   _mesa_hash_table_destroy(var_seg, NULL);
   if (refused)
      return refused;
   for (unsigned i = nb; i-- > 0;) {
      nir_cf_extract(&seg[i + 1], nir_after_instr(bar[i]), nir_after_impl(impl));
      nir_instr_remove(bar[i]);
   }
   nir_cf_extract(&seg[0], nir_before_impl(impl), nir_after_impl(impl));
   for (unsigned k = 0; k < n; k++)
      remap[k] = _mesa_pointer_hash_table_create(NULL);
   for (unsigned i = 0; i <= nb; i++) {
      for (unsigned k = 0; k < n; k++) {
         nir_cf_list copy;

         b.cursor = nir_after_impl(impl);
         nir_store_var(&b, inv, nir_imm_int(&b, k), 0x1);
         nir_cf_list_clone(&copy, &seg[i], &impl->cf_node, remap[k]);
         nir_cf_reinsert(&copy, nir_after_impl(impl));
      }
   }
   for (unsigned i = nb + 1; i-- > 0;)
      nir_cf_delete(&seg[i]);
   for (unsigned k = 0; k < n; k++)
      _mesa_hash_table_destroy(remap[k], NULL);
   nir_progress(true, impl, nir_metadata_none);
   return NULL;
}

static bool
rewrite_tcs(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   struct tcs_state *st = data;
   const struct sgx_key *key = st->key;
   nir_function_impl *impl = b->impl;

   b->cursor = nir_before_instr(&in->instr);
   switch (in->intrinsic) {
   case nir_intrinsic_load_invocation_id:
      nir_def_replace(&in->def, nir_load_param(b, TCS_PARAM_INV));
      return true;
   case nir_intrinsic_load_primitive_id:
      nir_def_replace(&in->def, nir_load_param(b, TCS_PARAM_PRIM));
      return true;
   case nir_intrinsic_load_patch_vertices_in:
      nir_def_replace(&in->def, nir_imm_int(b, st->n_in));
      return true;
   case nir_intrinsic_load_per_vertex_input: {
      /* input vertex k's output, k at run time a choice among them */
      const unsigned l = nir_intrinsic_io_semantics(in).location + nir_src_as_uint(in->src[1]);
      const unsigned comp = nir_intrinsic_component(in);
      nir_def *k = in->src[0].ssa, *v = NULL;

      if (st->loc_index[l] < 0) {
         v = nir_undef(b, 4, 32);
      } else {
         for (unsigned j = st->n_in; j-- > 0;) {
            nir_def *p = nir_load_param(b, TCS_PARAM_VTX + j * st->n_loc + st->loc_index[l]);

            v = v ? nir_bcsel(b, nir_ieq_imm(b, k, j), p, v) : p;
         }
      }
      nir_def_replace(&in->def, nir_channels(b, v, nir_component_mask(in->def.num_components)
                                                  << comp));
      return true;
   }
   case nir_intrinsic_store_per_vertex_output:
   case nir_intrinsic_store_output: {
      const bool vtx = in->intrinsic == nir_intrinsic_store_per_vertex_output;
      nir_src *off = &in->src[vtx ? 2 : 1];
      const nir_io_semantics sem = nir_intrinsic_io_semantics(in);
      const unsigned comp = nir_intrinsic_component(in);
      const unsigned mask = nir_intrinsic_write_mask(in);
      nir_def *v = in->src[0].ssa, *at;

      if (sem.location == VARYING_SLOT_BOUNDING_BOX0 ||
          sem.location == VARYING_SLOT_BOUNDING_BOX1) {
         nir_instr_remove(&in->instr);
         return true;
      }
      if (!(vtx ? vertex_kept(key, sem.location, sem.num_slots) :
                  patch_kept(key, sem.location, sem.num_slots))) {
         st->refused = "a control program output out of the record's layout";
         return false;
      }
      if (vtx) {
         nir_def *slot = nir_iadd_imm(b, off->ssa, vertex_rank(key, sem.location));

         at = nir_iadd(b, nir_imul_imm(b, in->src[1].ssa, vertex_slots(key) * 16),
                       nir_imul_imm(b, slot, 16));
         at = nir_iadd_imm(b, at, vertex_base(key) + comp * 4);
      } else {
         at = nir_iadd_imm(b, nir_imul_imm(b, off->ssa, 16),
                           patch_offset(key, sem.location) + comp * 4);
      }
      at = nir_iadd(b, nir_load_param(b, TCS_PARAM_REC), at);
      nir_store_ssbo(b, v, nir_imm_int(b, SGX_TESS_SSBO), at, .write_mask = mask,
                     .align_mul = 4, .align_offset = 0);
      /* this invocation's copy, for its reads (a serial program reads its vertex outputs
       * from the record) */
      if (nir_src_is_const(*off) && !(vtx && st->serial)) {
         const unsigned l = sem.location + nir_src_as_uint(*off);

         nir_store_var(b, own_var(st, impl, l), at_component(b, v, comp),
                       (mask & nir_component_mask(v->num_components)) << comp);
      }
      nir_instr_remove(&in->instr);
      return true;
   }
   case nir_intrinsic_load_per_vertex_output:
   case nir_intrinsic_load_output: {
      /* what this invocation wrote (another's needs a barrier) */
      const bool vtx = in->intrinsic == nir_intrinsic_load_per_vertex_output;
      nir_src *off = &in->src[vtx ? 1 : 0];
      const unsigned comp = nir_intrinsic_component(in);

      if (vtx && st->serial) {
         /* any vertex's, as the record holds it (the loads after stores fenced,
          * sgx_vec.cpp SsboLoad) */
         const nir_io_semantics sem = nir_intrinsic_io_semantics(in);
         nir_def *at, *slot;

         if (!vertex_kept(key, sem.location, sem.num_slots)) {
            nir_def_replace(&in->def, nir_undef(b, in->def.num_components, 32));
            return true;
         }
         slot = nir_iadd_imm(b, off->ssa, vertex_rank(key, sem.location));
         at = nir_iadd(b, nir_imul_imm(b, in->src[0].ssa, vertex_slots(key) * 16),
                       nir_imul_imm(b, slot, 16));
         at = nir_iadd_imm(b, at, vertex_base(key) + comp * 4);
         at = nir_iadd(b, nir_load_param(b, TCS_PARAM_REC), at);
         nir_def_replace(&in->def, nir_load_ssbo(b, in->def.num_components, 32,
                                                 nir_imm_int(b, SGX_TESS_SSBO), at,
                                                 .align_mul = 4, .align_offset = 0));
         return true;
      }
      if (!nir_src_is_const(*off)) {
         st->refused = "a control program's output read at a run-time slot";
         return false;
      }
      const unsigned l = nir_intrinsic_io_semantics(in).location + nir_src_as_uint(*off);
      nir_def *v = nir_load_var(b, own_var(st, impl, l));

      nir_def_replace(&in->def, nir_channels(b, v, nir_component_mask(in->def.num_components)
                                                  << comp));
      return true;
   }
   case nir_intrinsic_barrier:
      /* a serial program's are gone (serialize_tcs) */
      assert(nir_intrinsic_execution_scope(in) == SCOPE_NONE);
      nir_instr_remove(&in->instr);
      return true;
   case nir_intrinsic_load_uniform: {
      /* the default uniforms: a uniform block at constant buffer vs.tcs_ubos */
      nir_def *off = nir_iadd_imm(b, nir_imul_imm(b, in->src[0].ssa, 16),
                                  nir_intrinsic_base(in) * 16);

      nir_def_replace(&in->def, nir_load_ubo(b, in->def.num_components, in->def.bit_size,
                                             nir_imm_int(b, key->vs.tcs_ubos - 1), off,
                                             .align_mul = 4, .align_offset = 0,
                                             .range_base = 0, .range = ~0));
      return true;
   }
   case nir_intrinsic_load_ubo:
      nir_src_rewrite(&in->src[0], nir_iadd_imm(b, in->src[0].ssa, key->vs.tcs_ubos));
      return true;
   default:
      return false;
   }
}

static bool
rewrite_tcs_tex(nir_builder *b, nir_tex_instr *tex, void *data)
{
   const struct tcs_state *st = data;

   tex->texture_index += st->key->vs.tcs_units;
   tex->sampler_index += st->key->vs.tcs_units;
   return true;
}

/* The vertex program's copy for an input vertex: its outputs into vsout[l] */
static void
outputs_to_vars(nir_function_impl *impl, nir_variable **vsout)
{
   nir_builder b = nir_builder_create(impl);

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);

         if (in->intrinsic != nir_intrinsic_store_output)
            continue;
         const nir_io_semantics sem = nir_intrinsic_io_semantics(in);
         const unsigned l = sem.location + nir_src_as_uint(in->src[1]);
         nir_def *v = in->src[0].ssa;

         if (l < VARYING_SLOT_MAX && vsout[l] && !sem.no_varying) {
            b.cursor = nir_before_instr(instr);
            nir_store_var(&b, vsout[l], at_component(&b, v, nir_intrinsic_component(in)),
                          (nir_intrinsic_write_mask(in) & nir_component_mask(v->num_components))
                          << nir_intrinsic_component(in));
         }
         nir_instr_remove(instr);
      }
   }
   nir_progress(true, impl, nir_metadata_none);
}

/* the vertex program's copy's gl_InstanceID (param 1) */
static bool
instance_param(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   if (in->intrinsic != nir_intrinsic_load_instance_id)
      return false;
   b->cursor = nir_before_instr(&in->instr);
   nir_def_replace(&in->def, nir_load_param(b, 1));
   return true;
}

const char *
sgx_nir_merge_tcs(nir_shader *s, nir_shader *tcs, const struct sgx_key *key)
{
   nir_function_impl *timpl = nir_shader_get_entrypoint(tcs);
   nir_function_impl *vimpl = nir_shader_get_entrypoint(s);
   struct tcs_state st = { .key = key, .n_in = key->vs.tess_in };
   const unsigned stride = sgx_tess_patch_bytes(key->vs.tess_out, key->vs.tess_vmask,
                                                key->vs.tess_pmask);

   if (!st.n_in || !key->vs.tess_out)
      return "a patch of no vertices";
   if (key->vs.instance_attribs)
      return "a tessellated draw with per-instance attributes";

   /* the vertex outputs it reads */
   memset(st.loc_index, -1, sizeof(st.loc_index));
   nir_foreach_block(block, timpl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);

         if (in->intrinsic != nir_intrinsic_load_per_vertex_input)
            continue;
         if (!nir_src_is_const(in->src[1]))
            return "a control program's input read at a run-time slot";
         const unsigned l = nir_intrinsic_io_semantics(in).location + nir_src_as_uint(in->src[1]);

         if (l >= VARYING_SLOT_MAX)
            return "a control program's input out of range";
         if (st.loc_index[l] < 0) {
            st.loc_index[l] = (int)st.n_loc;
            st.loc[st.n_loc++] = (uint8_t)l;
         }
      }
   }
   timpl->function->num_params = TCS_PARAM_VTX + st.n_in * st.n_loc;
   timpl->function->params = rzalloc_array(tcs, nir_parameter, timpl->function->num_params);
   for (unsigned i = 0; i < timpl->function->num_params; i++) {
      timpl->function->params[i].num_components = i < TCS_PARAM_VTX ? 1 : 4;
      timpl->function->params[i].bit_size = 32;
   }
   st.serial = sgx_nir_tcs_has_barrier(tcs);
   if (st.serial) {
      const char *why;

      if (key->vs.tess_out > 32)
         return "a control program of more than 32 vertices";
      /* no returns left (sgx_nir_prepare_tess) */
      why = serialize_tcs(timpl, key->vs.tess_out);
      if (why)
         return why;
      /* the vertices the copies write and read as constants */
      NIR_PASS(_, tcs, nir_lower_vars_to_ssa);
      NIR_PASS(_, tcs, nir_opt_constant_folding);
      NIR_PASS(_, tcs, nir_opt_copy_prop);
      NIR_PASS(_, tcs, nir_opt_algebraic);
      NIR_PASS(_, tcs, nir_opt_constant_folding);
      NIR_PASS(_, tcs, nir_opt_cse);
      NIR_PASS(_, tcs, nir_opt_dce);
   }
   nir_shader_intrinsics_pass(tcs, rewrite_tcs, nir_metadata_none, &st);
   if (st.refused)
      return st.refused;
   nir_shader_tex_pass(tcs, rewrite_tcs_tex, nir_metadata_control_flow, &st);
   nir_progress(true, timpl, nir_metadata_none);
   NIR_PASS(_, tcs, nir_lower_vars_to_ssa);

   /* the vertex program, one copy an input vertex (param 0 its vertex, 1 its instance) */
   nir_function *vfn = nir_function_create(s, "sgx_tcs_vs");
   nir_function_impl *vtemplate = nir_function_impl_clone(s, vimpl);

   nir_function_set_impl(vfn, vtemplate);
   vfn->num_params = 2;
   vfn->params = rzalloc_array(s, nir_parameter, 2);
   for (unsigned i = 0; i < 2; i++) {
      vfn->params[i].num_components = 1;
      vfn->params[i].bit_size = 32;
   }
   {
      nir_builder b = nir_builder_at(nir_before_impl(vtemplate));

      sgx_nir_read_vertex(vtemplate, key, NULL, nir_load_param(&b, 0));
      nir_function_intrinsics_pass(vtemplate, instance_param, nir_metadata_none, NULL);
   }
   {
      nir_cf_list list;

      nir_cf_extract(&list, nir_before_impl(vimpl), nir_after_impl(vimpl));
      nir_cf_delete(&list);
   }
   nir_builder b = nir_builder_at(nir_before_impl(vimpl));
   nir_def *inv = nir_load_vertex_id_zero_base(&b);
   nir_def *g = nir_load_instance_id(&b);
   nir_def *ppi = nir_umax(&b, load_block(&b, 1, nir_imm_int(&b, SGX_TESS_H_PPI * 4)),
                           nir_imm_int(&b, 1));
   nir_def *prim = nir_umod(&b, g, ppi), *instance = nir_udiv(&b, g, ppi);
   nir_def **params = rzalloc_array(s, nir_def *, TCS_PARAM_VTX + st.n_in * st.n_loc);

   params[TCS_PARAM_INV] = inv;
   params[TCS_PARAM_PRIM] = prim;
   params[TCS_PARAM_REC] = nir_iadd_imm(&b, nir_imul_imm(&b, g, stride), SGX_TESS_HEADER);
   for (unsigned j = 0; j < st.n_in; j++) {
      nir_variable *vsout[VARYING_SLOT_MAX] = { NULL };
      nir_function *fn = nir_function_create(s, "sgx_tcs_vs_copy");
      nir_function_impl *copy = nir_function_impl_clone(s, vtemplate);
      nir_def *place = nir_iadd_imm(&b, nir_imul_imm(&b, prim, st.n_in), j);
      nir_def *args[2];

      nir_function_set_impl(fn, copy);
      fn->num_params = 2;
      fn->params = vfn->params;
      for (unsigned i = 0; i < st.n_loc; i++)
         vsout[st.loc[i]] = nir_variable_create(s, nir_var_shader_temp, glsl_vec4_type(),
                                                "tcs_vsout");
      outputs_to_vars(copy, vsout);
      args[0] = key->vs.flat_index ? sgx_nir_index_at(&b, place) : place;
      args[1] = instance;
      nir_inline_function_impl(&b, copy, args, NULL);
      nir_index_ssa_defs(vimpl);
      for (unsigned i = 0; i < st.n_loc; i++)
         params[TCS_PARAM_VTX + j * st.n_loc + i] = nir_load_var(&b, vsout[st.loc[i]]);
   }
   {
      struct hash_table *remap = _mesa_pointer_hash_table_create(NULL);

      nir_inline_function_impl(&b, timpl, params, remap);
      _mesa_hash_table_destroy(remap, NULL);
      nir_index_ssa_defs(vimpl);
   }
   /* a point nothing draws */
   nir_foreach_shader_out_variable_safe(var, s)
      exec_node_remove(&var->node);
   {
      nir_variable *pos = nir_variable_create(s, nir_var_shader_out, glsl_vec4_type(),
                                              "tcs_position");

      pos->data.location = VARYING_SLOT_POS;
      pos->data.driver_location = 0;
      s->info.outputs_written = VARYING_BIT_POS;
      s->num_outputs = 1;
      nir_store_output(&b, nir_imm_vec4(&b, 0, 0, 2, 1), nir_imm_int(&b, 0), .base = 0,
                       .component = 0, .write_mask = 0xf, .src_type = nir_type_float32,
                       .io_semantics = (nir_io_semantics){ .location = VARYING_SLOT_POS,
                                                           .num_slots = 1 });
   }
   nir_progress(true, vimpl, nir_metadata_none);
   nir_remove_non_entrypoints(s);
   return NULL;
}

/* ---- the tessellation ---- */

/* x on the 2^-23 grid */
static nir_def *
grid23(nir_builder *b, nir_def *x)
{
   return nir_fmul_imm(b, nir_ffloor(b, nir_fadd_imm(b, nir_fmul_imm(b, x, 8388608.0), 0.5)),
                       1.0 / 8388608.0);
}

/* point k of an edge of n segments at level f (f = n: equal spacing) */
static nir_def *
edge_pos(nir_builder *b, nir_def *f, nir_def *n, nir_def *k)
{
   nir_def *nk = nir_isub(b, n, k);
   nir_def *kk = nir_umin(b, k, nk);
   nir_def *x = nir_fdiv(b, nir_fadd(b, nir_fsub(b, f, nir_u2f32(b, n)),
                                     nir_u2f32(b, nir_ishl_imm(b, kk, 1))),
                         nir_fmul_imm(b, f, 2.0));

   x = nir_bcsel(b, nir_ieq_imm(b, kk, 0), nir_imm_float(b, 0.0f), grid23(b, x));
   return nir_bcsel(b, nir_ult(b, nk, k), nir_fsub(b, nir_imm_float(b, 1.0f), x), x);
}

static nir_def *
pick(nir_builder *b, nir_def *i, nir_def *const *v, unsigned n)
{
   nir_def *r = v[n - 1];

   for (unsigned j = n - 1; j-- > 0;)
      r = nir_bcsel(b, nir_ieq_imm(b, i, j), v[j], r);
   return r;
}

/* the count pass's words for the patch */
struct levels {
   nir_def *n[6];      /* inner 0, 1, outer 0-3 */
   nir_def *f[6];
   nir_def *single;
};

/* a triangle's point k of ring r's edge e (ring 0 the outer edges) */
static nir_def *
tri_point(nir_builder *b, const struct levels *lv, nir_def *r, nir_def *e, nir_def *k)
{
   nir_def *ring0 = nir_ieq_imm(b, r, 0);
   nir_def *f = nir_bcsel(b, ring0, pick(b, e, &lv->f[2], 3), lv->f[0]);
   nir_def *n = nir_bcsel(b, ring0, pick(b, e, &lv->n[2], 3), lv->n[0]);
   nir_def *m = nir_isub(b, n, nir_ishl_imm(b, r, 1));
   nir_def *tau = edge_pos(b, f, n, r);
   nir_def *a2 = nir_fmul_imm(b, grid23(b, nir_fmul_imm(b, tau, 1.0 / 3.0)), 2.0);
   nir_def *x = edge_pos(b, f, n, nir_iadd(b, r, k));
   nir_def *one = nir_imm_float(b, 1.0f);
   /* along the edge from its corner P to Q, the third corner's coordinate R constant */
   nir_def *q = nir_bcsel(b, nir_ieq(b, k, m), nir_fsub(b, one, nir_fmul_imm(b, a2, 2.0)),
                          nir_fadd(b, a2, nir_fsub(b, x, tau)));
   nir_def *rr = a2;
   nir_def *p = nir_fsub(b, nir_fsub(b, one, q), rr);
   nir_def *e0 = nir_vec3(b, rr, q, p), *e1 = nir_vec3(b, p, rr, q), *e2 = nir_vec3(b, q, p, rr);
   nir_def *third = nir_imm_float(b, 2796203.0f / 8388608.0f);
   nir_def *center = nir_vec3(b, third, third,
                              nir_imm_float(b, 1.0f - 2.0f * (2796203.0f / 8388608.0f)));
   nir_def *pt = nir_bcsel(b, nir_ieq_imm(b, e, 0), e0, nir_bcsel(b, nir_ieq_imm(b, e, 1), e1, e2));

   return nir_bcsel(b, nir_iand(b, nir_inot(b, ring0), nir_ieq_imm(b, m, 0)), center, pt);
}

/* a strip's triangle te of a = na segments (the outer ring's) and b = nb: the corner c's
 * point, on a (*on_a) at *k_out */
static void
strip_corner(nir_builder *b, nir_def *na, nir_def *nb, nir_def *te, nir_def *c,
             nir_def **on_a, nir_def **k_out)
{
   nir_def *a_tri = nir_ult(b, te, na);
   nir_def *ja = nir_udiv(b, nir_imul(b, nir_iadd_imm(b, nir_ishl_imm(b, te, 1), 1), nb),
                          nir_umax(b, nir_ishl_imm(b, na, 1), nir_imm_int(b, 1)));
   nir_def *jb = nir_isub(b, te, na);
   nir_def *nb1 = nir_umax(b, nb, nir_imm_int(b, 1));
   nir_def *ib = nir_umin(b, na, nir_ushr_imm(b, nir_udiv(b, nir_iadd(b, nir_imul(b, nir_ishl_imm(b, na, 1), nir_iadd_imm(b, jb, 1)),
                                                                     nir_iadd_imm(b, nb1, -1)),
                                                          nb1), 1));
   nir_def *c0 = nir_ieq_imm(b, c, 0), *c2 = nir_ieq_imm(b, c, 2);
   /* a = b + 2: the grid's cells */
   nir_def *grid = nir_ieq(b, na, nir_iadd_imm(b, nb, 2));

   ja = nir_bcsel(b, grid, nir_umin(b, te, nb), ja);
   ib = nir_bcsel(b, grid, nir_iadd_imm(b, jb, 1), ib);
   /* a's triangle: (a_i, a_i+1, b_j); b's: (b_j+1, b_j, a_i) */
   *on_a = nir_bcsel(b, a_tri, nir_inot(b, c2), c2);
   *k_out = nir_bcsel(b, a_tri, nir_bcsel(b, c2, ja, nir_bcsel(b, c0, te, nir_iadd_imm(b, te, 1))),
                      nir_bcsel(b, c2, ib, nir_bcsel(b, c0, nir_iadd_imm(b, jb, 1), jb)));
}

/* the largest k in [0, kmax] with step x k x (span - k) <= t: from the root, corrected by
 * one either way */
static nir_def *
ring_of(nir_builder *b, nir_def *t, nir_def *span, unsigned step, nir_def *kmax)
{
   nir_def *sf = nir_u2f32(b, span);
   nir_def *d = nir_fmax(b, nir_fsub(b, nir_fmul(b, sf, sf),
                                     nir_fmul_imm(b, nir_u2f32(b, t), 4.0 / step)),
                         nir_imm_float(b, 0.0f));
   nir_def *k = nir_f2u32(b, nir_fmax(b, nir_ffloor(b, nir_fmul_imm(b, nir_fsub(b, sf, nir_fsqrt(b, d)), 0.5)),
                                      nir_imm_float(b, 0.0f)));
#define CUM(kk) nir_imul_imm(b, nir_imul(b, (kk), nir_isub(b, span, (kk))), step)
   k = nir_imin(b, k, kmax);
   nir_def *k1 = nir_iadd_imm(b, k, 1);

   k = nir_bcsel(b, nir_iand(b, nir_ilt(b, k, kmax), nir_uge(b, t, CUM(k1))), k1, k);
   k = nir_bcsel(b, nir_iand(b, nir_ilt(b, nir_imm_int(b, 0), k), nir_ult(b, t, CUM(k))),
                 nir_iadd_imm(b, k, -1), k);
   k = nir_imax(b, k, nir_imm_int(b, 0));
#undef CUM
   return k;
}

static nir_def *
tri_coord(nir_builder *b, const struct sgx_key *key, const struct levels *lv, nir_def *t,
          nir_def *c)
{
   static const unsigned corner_edge[3] = { 0, 2, 1 };  /* W, V, U: edges 0, 2, 1's starts */
   nir_def *n = lv->n[0];
   nir_def *o[3] = { lv->n[2], lv->n[3], lv->n[4] };
   nir_def *ce = nir_bcsel(b, nir_ieq_imm(b, c, 0), nir_imm_int(b, corner_edge[0]),
                           nir_bcsel(b, nir_ieq_imm(b, c, 1), nir_imm_int(b, corner_edge[1]),
                                     nir_imm_int(b, corner_edge[2])));
   nir_def *K = nir_ushr_imm(b, n, 1);
   nir_def *odd = nir_ine_imm(b, nir_iand_imm(b, n, 1), 0);
   nir_def *r, *e, *k;

   if (key->vs.tess_points) {
      nir_def *s1 = o[0], *s2 = nir_iadd(b, o[0], o[1]), *so = nir_iadd(b, s2, o[2]);
      nir_def *oe = nir_bcsel(b, nir_ult(b, t, s1), nir_imm_int(b, 0),
                              nir_bcsel(b, nir_ult(b, t, s2), nir_imm_int(b, 1), nir_imm_int(b, 2)));
      nir_def *ok = nir_isub(b, t, nir_bcsel(b, nir_ult(b, t, s1), nir_imm_int(b, 0),
                                             nir_bcsel(b, nir_ult(b, t, s2), s1, s2)));
      nir_def *tp = nir_isub(b, t, so);
      /* rings 1..: 3 m points each (m = n - 2r), the centre one; ring r's first point
       * after 3 (r - 1)(n - r) */
      nir_def *cstart = nir_imul_imm(b, nir_imul(b, nir_iadd_imm(b, K, -1), nir_isub(b, n, K)), 3);
      nir_def *centre = nir_iand(b, nir_inot(b, odd), nir_uge(b, tp, cstart));
      nir_def *kmax = nir_bcsel(b, odd, nir_iadd_imm(b, K, -1), nir_iadd_imm(b, K, -2));
      nir_def *k0 = ring_of(b, tp, nir_iadd_imm(b, n, -1), 3, kmax);
      nir_def *rr = nir_iadd_imm(b, k0, 1);
      nir_def *m = nir_umax(b, nir_isub(b, n, nir_ishl_imm(b, rr, 1)), nir_imm_int(b, 1));
      nir_def *q = nir_isub(b, tp, nir_imul_imm(b, nir_imul(b, k0, nir_isub(b, nir_iadd_imm(b, n, -1), k0)), 3));
      nir_def *outer = nir_ult(b, t, so);

      r = nir_bcsel(b, outer, nir_imm_int(b, 0), nir_bcsel(b, centre, K, rr));
      e = nir_bcsel(b, outer, oe, nir_bcsel(b, centre, nir_imm_int(b, 0), nir_udiv(b, q, m)));
      k = nir_bcsel(b, outer, ok, nir_bcsel(b, centre, nir_imm_int(b, 0), nir_umod(b, q, m)));
      /* the one-triangle case's three corners */
      r = nir_bcsel(b, lv->single, nir_imm_int(b, 0), r);
      e = nir_bcsel(b, lv->single, nir_bcsel(b, nir_ieq_imm(b, t, 0), nir_imm_int(b, 0),
                                             nir_bcsel(b, nir_ieq_imm(b, t, 1), nir_imm_int(b, 2),
                                                       nir_imm_int(b, 1))), e);
      k = nir_bcsel(b, lv->single, nir_imm_int(b, 0), k);
      return tri_point(b, lv, r, e, k);
   }

   /* the outer strips: edge e's of o_e + (n - 2) triangles */
   nir_def *m1 = nir_iadd_imm(b, n, -2);
   nir_def *s0 = nir_iadd(b, o[0], m1), *s01 = nir_iadd(b, s0, nir_iadd(b, o[1], m1));
   nir_def *so = nir_iadd(b, s01, nir_iadd(b, o[2], m1));
   nir_def *outer = nir_ult(b, t, so);
   nir_def *oe = nir_bcsel(b, nir_ult(b, t, s0), nir_imm_int(b, 0),
                           nir_bcsel(b, nir_ult(b, t, s01), nir_imm_int(b, 1), nir_imm_int(b, 2)));
   nir_def *ote = nir_isub(b, t, nir_bcsel(b, nir_ult(b, t, s0), nir_imm_int(b, 0),
                                           nir_bcsel(b, nir_ult(b, t, s01), s0, s01)));
   /* the ring strips: ring r's to ring r + 1, 6 (m - 1) triangles (m = n - 2r), the strips
    * before ring r + 1's 6 r (n - 2 - r); an odd level's centre triangle last */
   nir_def *tp = nir_isub(b, t, so);
   nir_def *cstart = nir_imul_imm(b, nir_imul(b, nir_iadd_imm(b, K, -1), K), 6);
   nir_def *centre = nir_iand(b, odd, nir_uge(b, tp, cstart));
   nir_def *k0 = ring_of(b, tp, m1, 6, nir_iadd_imm(b, K, -2));
   nir_def *rr = nir_iadd_imm(b, k0, 1);
   nir_def *m = nir_isub(b, n, nir_ishl_imm(b, rr, 1));
   nir_def *per = nir_umax(b, nir_iadd_imm(b, nir_ishl_imm(b, m, 1), -2), nir_imm_int(b, 1));
   nir_def *local = nir_isub(b, tp, nir_imul_imm(b, nir_imul(b, k0, nir_isub(b, m1, k0)), 6));
   nir_def *se = nir_bcsel(b, outer, oe, nir_udiv(b, local, per));
   nir_def *ste = nir_bcsel(b, outer, ote, nir_umod(b, local, per));
   nir_def *na = nir_bcsel(b, outer, pick(b, oe, o, 3), m);
   nir_def *nb = nir_bcsel(b, outer, m1, nir_iadd_imm(b, m, -2));
   nir_def *ra = nir_bcsel(b, outer, nir_imm_int(b, 0), rr);
   nir_def *on_a, *sk;

   strip_corner(b, na, nb, ste, c, &on_a, &sk);
   r = nir_bcsel(b, on_a, ra, nir_iadd_imm(b, ra, 1));
   e = se;
   k = sk;
   /* the centre triangle (ring K's corners), the one-triangle case (the outer corners) */
   r = nir_bcsel(b, nir_iand(b, nir_inot(b, outer), centre), K, r);
   r = nir_bcsel(b, lv->single, nir_imm_int(b, 0), r);
   e = nir_bcsel(b, nir_ior(b, lv->single, nir_iand(b, nir_inot(b, outer), centre)), ce, e);
   k = nir_bcsel(b, nir_ior(b, lv->single, nir_iand(b, nir_inot(b, outer), centre)),
                 nir_imm_int(b, 0), k);
   return tri_point(b, lv, r, e, k);
}

/* A quad's point: on outer edge e (E0 u = 0 up, E1 v = 1 right, E2 u = 1 down, E3 v = 0
 * left: outer levels 0, 3, 2, 1) at k, or else the inner grid's (gi, gj) */
static nir_def *
quad_point(nir_builder *b, const struct levels *lv, nir_def *outer, nir_def *e, nir_def *k,
           nir_def *gi, nir_def *gj)
{
   static const unsigned level[4] = { 2, 5, 4, 3 };
   nir_def *fo[4], *no[4];

   for (unsigned i = 0; i < 4; i++) {
      fo[i] = lv->f[level[i]];
      no[i] = lv->n[level[i]];
   }
   nir_def *F = pick(b, e, fo, 4), *N = pick(b, e, no, 4);
   nir_def *idx = nir_bcsel(b, nir_ult(b, e, nir_imm_int(b, 2)), k, nir_isub(b, N, k));
   nir_def *even = nir_ieq_imm(b, nir_iand_imm(b, e, 1), 0);
   nir_def *fixed = nir_bcsel(b, nir_ior(b, nir_ieq_imm(b, e, 1), nir_ieq_imm(b, e, 2)),
                              nir_imm_float(b, 1.0f), nir_imm_float(b, 0.0f));
   nir_def *u = edge_pos(b, nir_bcsel(b, outer, F, lv->f[0]), nir_bcsel(b, outer, N, lv->n[0]),
                         nir_bcsel(b, outer, idx, gi));
   nir_def *v = edge_pos(b, nir_bcsel(b, outer, F, lv->f[1]), nir_bcsel(b, outer, N, lv->n[1]),
                         nir_bcsel(b, outer, idx, gj));

   u = nir_bcsel(b, nir_iand(b, outer, even), fixed, u);
   v = nir_bcsel(b, nir_iand(b, outer, nir_inot(b, even)), fixed, v);
   return nir_vec3(b, u, v, nir_imm_float(b, 0.0f));
}

static nir_def *
quad_coord(nir_builder *b, const struct sgx_key *key, const struct levels *lv, nir_def *t,
           nir_def *c)
{
   static const unsigned level[4] = { 2, 5, 4, 3 };
   nir_def *n0 = lv->n[0], *n1 = lv->n[1];
   nir_def *o[4], *s[4], *nb[4];

   for (unsigned i = 0; i < 4; i++)
      o[i] = lv->n[level[i]];
   if (key->vs.tess_points) {
      nir_def *p1 = o[0], *p2 = nir_iadd(b, p1, o[1]), *p3 = nir_iadd(b, p2, o[2]);
      nir_def *so = nir_iadd(b, p3, o[3]);
      nir_def *outer = nir_iand(b, nir_ult(b, t, so), nir_inot(b, lv->single));
      nir_def *e = nir_bcsel(b, nir_ult(b, t, p1), nir_imm_int(b, 0),
                             nir_bcsel(b, nir_ult(b, t, p2), nir_imm_int(b, 1),
                                       nir_bcsel(b, nir_ult(b, t, p3), nir_imm_int(b, 2),
                                                 nir_imm_int(b, 3))));
      nir_def *pre[4] = { nir_imm_int(b, 0), p1, p2, p3 };
      nir_def *k = nir_isub(b, t, pick(b, e, pre, 4));
      /* the grid inside the ring, (n0 - 1) a row; the one-quad case's corners */
      nir_def *tp = nir_isub(b, t, so);
      nir_def *w = nir_umax(b, nir_iadd_imm(b, n0, -1), nir_imm_int(b, 1));
      nir_def *gi = nir_iadd_imm(b, nir_umod(b, tp, w), 1);
      nir_def *gj = nir_iadd_imm(b, nir_udiv(b, tp, w), 1);

      gi = nir_bcsel(b, lv->single, nir_iand_imm(b, t, 1), gi);
      gj = nir_bcsel(b, lv->single, nir_ushr_imm(b, t, 1), gj);
      return quad_point(b, lv, outer, e, k, gi, gj);
   }

   for (unsigned i = 0; i < 4; i++) {
      nb[i] = nir_iadd_imm(b, (i & 1) ? n0 : n1, -2);
      s[i] = nir_iadd(b, o[i], nb[i]);
   }
   nir_def *p1 = s[0], *p2 = nir_iadd(b, p1, s[1]), *p3 = nir_iadd(b, p2, s[2]);
   nir_def *ps = nir_iadd(b, p3, s[3]);
   nir_def *strip = nir_iand(b, nir_ult(b, t, ps), nir_inot(b, lv->single));
   nir_def *e = nir_bcsel(b, nir_ult(b, t, p1), nir_imm_int(b, 0),
                          nir_bcsel(b, nir_ult(b, t, p2), nir_imm_int(b, 1),
                                    nir_bcsel(b, nir_ult(b, t, p3), nir_imm_int(b, 2),
                                              nir_imm_int(b, 3))));
   nir_def *pre[4] = { nir_imm_int(b, 0), p1, p2, p3 };
   nir_def *te = nir_isub(b, t, pick(b, e, pre, 4));
   nir_def *on_a, *sk;

   strip_corner(b, pick(b, e, o, 4), pick(b, e, nb, 4), te, c, &on_a, &sk);
   /* a ring point (b side) of edge e at sk, as a grid point */
   nir_def *rgi[4] = { nir_imm_int(b, 1), nir_iadd_imm(b, sk, 1), nir_iadd_imm(b, n0, -1),
                       nir_isub(b, nir_iadd_imm(b, n0, -1), sk) };
   nir_def *rgj[4] = { nir_iadd_imm(b, sk, 1), nir_iadd_imm(b, n1, -1),
                       nir_isub(b, nir_iadd_imm(b, n1, -1), sk), nir_imm_int(b, 1) };
   /* the grid: (n0 - 2) cells a row, two triangles each; the one-quad case's from (0, 0).
    * A cell's diagonal points away from the centre, as D3D11's rings mirror theirs at each
    * edge's middle (dEQP's fill_overlap references): (i, j)-(i + 1, j + 1) in the lower left
    * and upper right quarters and on a middle column, (i, j + 1)-(i + 1, j) in the others
    * and on a middle row. Triangles (i, j), (i, j + 1), (i + 1, j + 1) and (i, j),
    * (i + 1, j + 1), (i + 1, j), or (i, j), (i, j + 1), (i + 1, j) and (i + 1, j),
    * (i, j + 1), (i + 1, j + 1) */
   nir_def *tg = nir_bcsel(b, lv->single, t, nir_isub(b, t, ps));
   nir_def *w = nir_bcsel(b, lv->single, nir_imm_int(b, 1),
                          nir_umax(b, nir_iadd_imm(b, n0, -2), nir_imm_int(b, 1)));
   nir_def *cell = nir_ushr_imm(b, tg, 1);
   nir_def *base = nir_bcsel(b, lv->single, nir_imm_int(b, 0), nir_imm_int(b, 1));
   nir_def *ci = nir_iadd(b, nir_umod(b, cell, w), base), *cj = nir_iadd(b, nir_udiv(b, cell, w), base);
   /* flipped (the second split) where h and v differ in sign or v is 0; corner c's offsets
    * are bit c + 3 x second + 6 x flipped of 0xb34 (i) and 0xc96 (j) */
   nir_def *h = nir_isub(b, nir_iadd_imm(b, nir_ishl_imm(b, ci, 1), 1), n0);
   nir_def *v = nir_isub(b, nir_iadd_imm(b, nir_ishl_imm(b, cj, 1), 1), n1);
   nir_def *flip = nir_ior(b, nir_ilt_imm(b, nir_imul(b, h, v), 0), nir_ieq_imm(b, v, 0));
   nir_def *k = nir_iadd(b, nir_iadd(b, c, nir_imul_imm(b, nir_iand_imm(b, tg, 1), 3)),
                         nir_imul_imm(b, nir_b2i32(b, flip), 6));
   nir_def *di = nir_iand_imm(b, nir_ushr(b, nir_imm_int(b, 0xb34), k), 1);
   nir_def *dj = nir_iand_imm(b, nir_ushr(b, nir_imm_int(b, 0xc96), k), 1);
   nir_def *gi = nir_bcsel(b, strip, pick(b, e, rgi, 4), nir_iadd(b, ci, di));
   nir_def *gj = nir_bcsel(b, strip, pick(b, e, rgj, 4), nir_iadd(b, cj, dj));

   return quad_point(b, lv, nir_iand(b, strip, on_a), e, sk, gi, gj);
}

static nir_def *
iso_coord(nir_builder *b, const struct sgx_key *key, const struct levels *lv, nir_def *t,
          nir_def *c)
{
   nir_def *o0 = lv->n[2], *o1 = lv->n[3];
   nir_def *per = key->vs.tess_points ? nir_iadd_imm(b, o1, 1) : o1;
   nir_def *l = nir_udiv(b, t, nir_umax(b, per, nir_imm_int(b, 1)));
   nir_def *i = nir_umod(b, t, nir_umax(b, per, nir_imm_int(b, 1)));

   if (!key->vs.tess_points)
      i = nir_iadd(b, i, c);
   return nir_vec3(b, edge_pos(b, lv->f[3], o1, i), edge_pos(b, nir_u2f32(b, o0), o0, l),
                   nir_imm_float(b, 0.0f));
}

/* ---- the evaluation draw ---- */

struct tes_state {
   const struct sgx_key *key;
   nir_variable *out[VARYING_SLOT_MAX];
   nir_intrinsic_instr *store[VARYING_SLOT_MAX];
   const char *refused;
};

#define TES_PARAM_COORD 0
#define TES_PARAM_PRIM 1
#define TES_PARAM_REC 2

static bool
rewrite_tes(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   struct tes_state *st = data;
   const struct sgx_key *key = st->key;

   b->cursor = nir_before_instr(&in->instr);
   switch (in->intrinsic) {
   case nir_intrinsic_load_tess_coord:
      nir_def_replace(&in->def, nir_load_param(b, TES_PARAM_COORD));
      return true;
   case nir_intrinsic_load_tess_coord_xy:
      nir_def_replace(&in->def, nir_channels(b, nir_load_param(b, TES_PARAM_COORD), 0x3));
      return true;
   case nir_intrinsic_load_primitive_id:
      nir_def_replace(&in->def, nir_load_param(b, TES_PARAM_PRIM));
      return true;
   case nir_intrinsic_load_patch_vertices_in:
      nir_def_replace(&in->def, nir_imm_int(b, key->vs.tess_out));
      return true;
   case nir_intrinsic_load_tess_level_outer:
   case nir_intrinsic_load_tess_level_inner: {
      const unsigned at = in->intrinsic == nir_intrinsic_load_tess_level_outer ?
                          SGX_TESS_INFO : SGX_TESS_INFO + 16;

      nir_def_replace(&in->def, load_block(b, in->def.num_components,
                                           nir_iadd_imm(b, nir_load_param(b, TES_PARAM_REC), at)));
      return true;
   }
   case nir_intrinsic_load_per_vertex_input:
   case nir_intrinsic_load_input: {
      const bool vtx = in->intrinsic == nir_intrinsic_load_per_vertex_input;
      nir_src *off = &in->src[vtx ? 1 : 0];
      const nir_io_semantics sem = nir_intrinsic_io_semantics(in);
      const unsigned comp = nir_intrinsic_component(in);
      nir_def *at;

      if (!(vtx ? vertex_kept(key, sem.location, sem.num_slots) :
                  patch_kept(key, sem.location, sem.num_slots))) {
         /* nothing the control program wrote */
         nir_def_replace(&in->def, nir_undef(b, in->def.num_components, 32));
         return true;
      }
      if (vtx) {
         nir_def *slot = nir_iadd_imm(b, off->ssa, vertex_rank(key, sem.location));

         at = nir_iadd(b, nir_imul_imm(b, in->src[0].ssa, vertex_slots(key) * 16),
                       nir_imul_imm(b, slot, 16));
         at = nir_iadd_imm(b, at, vertex_base(key) + comp * 4);
      } else {
         at = nir_iadd_imm(b, nir_imul_imm(b, off->ssa, 16),
                           patch_offset(key, sem.location) + comp * 4);
      }
      at = nir_iadd(b, nir_load_param(b, TES_PARAM_REC), at);
      nir_def_replace(&in->def, load_block(b, in->def.num_components, at));
      return true;
   }
   case nir_intrinsic_store_output: {
      if (!nir_src_is_const(in->src[1])) {
         st->refused = "an evaluation program output written at a run-time slot";
         return false;
      }
      const unsigned l = nir_intrinsic_io_semantics(in).location + nir_src_as_uint(in->src[1]);
      nir_def *v = in->src[0].ssa;

      if (l >= VARYING_SLOT_MAX) {
         st->refused = "an evaluation program output out of range";
         return false;
      }
      if (!st->out[l]) {
         st->out[l] = vec4_var(b->shader, NULL, "tes_out");
         st->store[l] = in;
      }
      nir_store_var(b, st->out[l], at_component(b, v, nir_intrinsic_component(in)),
                    (nir_intrinsic_write_mask(in) & nir_component_mask(v->num_components))
                    << nir_intrinsic_component(in));
      nir_instr_remove(&in->instr);
      return true;
   }
   default:
      return false;
   }
}

/* The evaluation variant's record loads as one each where a geometry variant runs it on
 * every input vertex: nothing in that draw writes the record */
static bool
record_load_reorder(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   if (in->intrinsic != nir_intrinsic_load_ssbo || !nir_src_is_const(in->src[0]) ||
       nir_src_as_uint(in->src[0]) != SGX_TESS_SSBO)
      return false;
   nir_intrinsic_set_access(in, nir_intrinsic_access(in) | ACCESS_CAN_REORDER |
                                ACCESS_NON_WRITEABLE);
   return true;
}

/*
 * The evaluation program (prepared) made the vertex program of the evaluation draw: a new
 * entry decodes the vertex's patch and corner and, when the patch has that primitive, calls
 * the program at the corner's coordinate; the outputs stored after, the position outside
 * the clip volume for a slot past the count (and at every vertex of a program that writes
 * none: undefined, so nothing drawn; its stores run), the feedback stores (key vs.tess_xfb)
 * each corner's at its primitive's place.
 */
const char *
sgx_nir_tes_vertex(nir_shader *s, const struct sgx_key *key)
{
   nir_function_impl *timpl = nir_shader_get_entrypoint(s);
   struct tes_state st = { .key = key };
   const unsigned corners = sgx_tess_corners(key);
   const unsigned stride = sgx_tess_patch_bytes(key->vs.tess_out, key->vs.tess_vmask,
                                                key->vs.tess_pmask);
   nir_xfb_info *xfb = key->vs.tess_xfb ? s->xfb_info : NULL;

   if (key->vs.tess_xfb && !xfb)
      return "transform feedback without the program's outputs";
   timpl->function->num_params = 3;
   timpl->function->params = rzalloc_array(s, nir_parameter, 3);
   timpl->function->params[TES_PARAM_COORD].num_components = 3;
   timpl->function->params[TES_PARAM_COORD].bit_size = 32;
   for (unsigned i = 1; i < 3; i++) {
      timpl->function->params[i].num_components = 1;
      timpl->function->params[i].bit_size = 32;
   }
   nir_shader_intrinsics_pass(s, rewrite_tes, nir_metadata_none, &st);
   if (st.refused)
      return st.refused;
   timpl->function->is_entrypoint = false;
   nir_progress(true, timpl, nir_metadata_none);

   nir_function *main = nir_function_create(s, "sgx_tes_main");
   nir_function_impl *impl = nir_function_impl_create(main);

   main->is_entrypoint = true;
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *hw = nir_load_vertex_id_zero_base(&b);
   nir_def *g = nir_load_instance_id(&b);
   nir_def *corner = nir_umod_imm(&b, hw, corners);
   nir_def *slot = nir_udiv_imm(&b, hw, corners);
   nir_def *rec = nir_iadd_imm(&b, nir_imul_imm(&b, g, stride), SGX_TESS_HEADER);
   nir_def *w[4];
   struct levels lv;

   for (unsigned i = 0; i < 4; i++)
      w[i] = load_block(&b, 4, nir_iadd_imm(&b, rec, 16 * i));
   for (unsigned i = 0; i < 6; i++) {
      lv.n[i] = nir_channel(&b, w[(SGX_TESS_I_N + i) / 4], (SGX_TESS_I_N + i) % 4);
      lv.f[i] = nir_channel(&b, w[(SGX_TESS_I_F + i) / 4], (SGX_TESS_I_F + i) % 4);
   }
   lv.single = nir_ine_imm(&b, nir_channel(&b, w[SGX_TESS_I_SINGLE / 4], SGX_TESS_I_SINGLE % 4), 0);
   nir_def *count = nir_channel(&b, w[0], SGX_TESS_I_COUNT);
   nir_def *base = nir_channel(&b, w[0], SGX_TESS_I_BASE);
   nir_def *valid = nir_ult(&b, slot, count);
   nir_def *ppi = nir_umax(&b, load_block(&b, 1, nir_imm_int(&b, SGX_TESS_H_PPI * 4)),
                           nir_imm_int(&b, 1));

   /* the program runs for every slot, past the count too (its coordinate any, the position
    * then outside the clip volume; an if around it would be flattened into predicated
    * writes, each register it writes live from the start), its memory writes only in the
    * slots the count has */
   {
      /* ccw: the clockwise triangles' last two corners swapped */
      nir_def *c = corner;

      if (corners == 3 && !key->vs.tess_cw)
         c = nir_bcsel(&b, nir_ieq_imm(&b, corner, 1), nir_imm_int(&b, 2),
                       nir_bcsel(&b, nir_ieq_imm(&b, corner, 2), nir_imm_int(&b, 1), corner));
      nir_def *coord = key->vs.tess_prim == SGX_TESS_TRIANGLES ? tri_coord(&b, key, &lv, slot, c) :
                       key->vs.tess_prim == SGX_TESS_QUADS ? quad_coord(&b, key, &lv, slot, c) :
                       iso_coord(&b, key, &lv, slot, c);
      nir_def *params[3] = { coord, nir_umod(&b, g, ppi), rec };

      /* the program is this shader's: its variables are the ones read below (a remap
       * would clone them) */
      nir_inline_function_impl(&b, timpl, params, NULL);
      nir_index_ssa_defs(impl);
      sgx_nir_writes_if(impl, valid);
      b.cursor = nir_after_impl(impl);
   }

   /* the outputs; the feedback stores of a primitive the buffers take */
   nir_def *place = nir_iadd(&b, base, slot);
   nir_def *cap = load_block(&b, 1, nir_imm_int(&b, SGX_TESS_H_CAP * 4));
   nir_def *vplace = nir_iadd(&b, nir_imul_imm(&b, place, corners), corner);

   if (xfb) {
      nir_push_if(&b, nir_iand(&b, valid, nir_ult(&b, place, cap)));
      for (unsigned i = 0; i < xfb->output_count; i++) {
         const nir_xfb_output_info *o = &xfb->outputs[i];

         if (o->location >= VARYING_SLOT_MAX || !st.out[o->location])
            continue;
         nir_def *v = nir_load_var(&b, st.out[o->location]);
         nir_def *at = nir_iadd_imm(&b, nir_imul_imm(&b, vplace, xfb->buffers[o->buffer].stride),
                                    o->offset);

         /* component c at word offset / 4 + (c - component_offset), as XfbStore has it */
         u_foreach_bit(c, o->component_mask)
            nir_store_ssbo(&b, nir_channel(&b, v, c),
                           nir_imm_int(&b, SGX_TESS_SSBO + 1 + o->buffer),
                           nir_iadd_imm(&b, at, 4 * (c - o->component_offset)),
                           .write_mask = 0x1, .align_mul = 4, .align_offset = 0);
      }
      nir_pop_if(&b, NULL);
   }
   for (unsigned l = 0; l < VARYING_SLOT_MAX; l++) {
      if (!st.out[l])
         continue;
      nir_def *v = nir_load_var(&b, st.out[l]);
      nir_intrinsic_instr *o = st.store[l];

      if (l == VARYING_SLOT_POS)
         v = nir_bcsel(&b, valid, v, nir_imm_vec4(&b, 0, 0, 2, 1));
      nir_store_output(&b, v, nir_imm_int(&b, 0),
                       .base = nir_intrinsic_base(o) + nir_src_as_uint(o->src[1]),
                       .component = 0, .write_mask = 0xf, .src_type = nir_type_float32,
                       .io_semantics = (nir_io_semantics){
                          .location = l, .num_slots = 1,
                          .no_varying = nir_intrinsic_io_semantics(o).no_varying });
   }
   if (!st.out[VARYING_SLOT_POS]) {
      nir_variable *pos = nir_variable_create(s, nir_var_shader_out, glsl_vec4_type(),
                                              "tes_position");

      pos->data.location = VARYING_SLOT_POS;
      pos->data.driver_location = s->num_outputs++;
      s->info.outputs_written |= VARYING_BIT_POS;
      nir_store_output(&b, nir_imm_vec4(&b, 0, 0, 2, 1), nir_imm_int(&b, 0),
                       .base = pos->data.driver_location, .component = 0, .write_mask = 0xf,
                       .src_type = nir_type_float32,
                       .io_semantics = (nir_io_semantics){ .location = VARYING_SLOT_POS,
                                                           .num_slots = 1 });
   }
   /* points without gl_PointSize are 1 across */
   if (key->vs.tess_points && !st.out[VARYING_SLOT_PSIZ]) {
      nir_variable *psiz = nir_variable_create(s, nir_var_shader_out, glsl_float_type(),
                                               "tes_point_size");

      psiz->data.location = VARYING_SLOT_PSIZ;
      psiz->data.driver_location = s->num_outputs++;
      s->info.outputs_written |= VARYING_BIT_PSIZ;
      nir_store_output(&b, nir_imm_float(&b, 1.0f), nir_imm_int(&b, 0),
                       .base = psiz->data.driver_location, .component = 0, .write_mask = 0x1,
                       .src_type = nir_type_float32,
                       .io_semantics = (nir_io_semantics){ .location = VARYING_SLOT_PSIZ,
                                                           .num_slots = 1 });
   }
   nir_progress(true, impl, nir_metadata_none);
   nir_remove_non_entrypoints(s);

   /* a vertex program now, of no attributes */
   nir_foreach_shader_in_variable_safe(var, s)
      exec_node_remove(&var->node);
   s->info.stage = MESA_SHADER_VERTEX;
   s->xfb_info = NULL;
   memset(&s->info.tess, 0, sizeof(s->info.tess));
   memset(&s->info.vs, 0, sizeof(s->info.vs));
   s->info.inputs_read = 0;
   s->info.patch_inputs_read = 0;
   s->num_inputs = 0;
   s->info.next_stage = MESA_SHADER_FRAGMENT;
   if (key->vs.gs_id)
      nir_shader_intrinsics_pass(s, record_load_reorder, nir_metadata_all, NULL);
   return NULL;
}

/*
 * A geometry variant over the evaluation draw (sgx_nir_gs.c): whether the patch (the
 * instance) generated primitive p, p's gl_PrimitiveIDIn, the primitives the instance's
 * patches generated before it, and for feedback (place not NULL) p's place among the draw's
 * generated primitives and the ones the buffers take (SGX_TESS_H_CAP).
 */
void
sgx_nir_tess_gs_input(nir_builder *b, const struct sgx_key *key, nir_def *p, nir_def **live,
                      nir_def **id, nir_def **place, nir_def **cap)
{
   const unsigned stride = sgx_tess_patch_bytes(key->vs.tess_out, key->vs.tess_vmask,
                                                key->vs.tess_pmask);
   const enum gl_access_qualifier ro = ACCESS_CAN_REORDER | ACCESS_NON_WRITEABLE;
   nir_def *g = nir_load_instance_id(b);
   nir_def *ppi = nir_umax(b, nir_load_ssbo(b, 1, 32, nir_imm_int(b, SGX_TESS_SSBO),
                                            nir_imm_int(b, SGX_TESS_H_PPI * 4), .access = ro,
                                            .align_mul = 4, .align_offset = 0),
                           nir_imm_int(b, 1));
   nir_def *g0 = nir_isub(b, g, nir_umod(b, g, ppi));
   nir_def *w = nir_load_ssbo(b, 4, 32, nir_imm_int(b, SGX_TESS_SSBO),
                              nir_iadd_imm(b, nir_imul_imm(b, g, stride), SGX_TESS_HEADER),
                              .access = ro, .align_mul = 4, .align_offset = 0);
   nir_def *first = nir_load_ssbo(b, 1, 32, nir_imm_int(b, SGX_TESS_SSBO),
                                  nir_iadd_imm(b, nir_imul_imm(b, g0, stride),
                                               SGX_TESS_HEADER + SGX_TESS_I_BASE * 4),
                                  .access = ro, .align_mul = 4, .align_offset = 0);

   STATIC_ASSERT(SGX_TESS_I_BASE == 0 && SGX_TESS_I_COUNT == 1);
   *live = nir_ult(b, p, nir_channel(b, w, SGX_TESS_I_COUNT));
   *id = nir_iadd(b, nir_isub(b, nir_channel(b, w, SGX_TESS_I_BASE), first), p);
   if (place) {
      *place = nir_iadd(b, nir_channel(b, w, SGX_TESS_I_BASE), p);
      *cap = nir_load_ssbo(b, 1, 32, nir_imm_int(b, SGX_TESS_SSBO),
                           nir_imm_int(b, SGX_TESS_H_CAP * 4), .access = ro, .align_mul = 4,
                           .align_offset = 0);
   }
}

/* ---- the count pass ---- */

/* a level clamped (NaN to the least) and rounded as the spacing has it: n, and f the level
 * the positions take (n for equal spacing) */
static void
round_level(nir_builder *b, nir_def *x, nir_def *spacing, nir_def **n, nir_def **f)
{
   nir_def *odd = nir_ieq_imm(b, spacing, SGX_TESS_ODD);
   nir_def *even = nir_ieq_imm(b, spacing, SGX_TESS_EVEN);
   nir_def *lo = nir_bcsel(b, even, nir_imm_float(b, 2.0f), nir_imm_float(b, 1.0f));
   nir_def *hi = nir_bcsel(b, odd, nir_imm_float(b, 63.0f), nir_imm_float(b, 64.0f));
   nir_def *c = nir_fmin(b, nir_bcsel(b, nir_flt(b, lo, x), x, lo), hi);
   nir_def *k = nir_f2u32(b, nir_fceil(b, c));

   k = nir_bcsel(b, odd, nir_ior_imm(b, k, 1),
                 nir_bcsel(b, even, nir_iand_imm(b, nir_iadd_imm(b, k, 1), ~1u), k));
   *n = k;
   *f = nir_bcsel(b, nir_ieq_imm(b, spacing, SGX_TESS_EQUAL), nir_u2f32(b, k), c);
}

/*
 * One invocation, uniforms (the memory's address, the primitive mode, the spacing, point
 * mode), (the record's bytes, the corners, the primitives the queries count a generated one
 * (1, or a geometry program's), 0): every patch's record counted in order, then the draw's
 * numbers and the totals into the header.
 */
nir_shader *
sgx_nir_tess_count_program(const nir_shader_compiler_options *o)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, o, "psp2sgx tess count");
   nir_def *u0, *u1, *addr, *prim, *spacing, *points, *stride, *corners, *patches, *cap, *per;
   nir_variable *gv, *basev, *maxv;

   b.shader->info.workgroup_size[0] = 1;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->num_uniforms = 2;
   u0 = nir_load_uniform(&b, 4, 32, nir_imm_int(&b, 0), .base = 0, .range = 1,
                         .dest_type = nir_type_uint32);
   u1 = nir_load_uniform(&b, 4, 32, nir_imm_int(&b, 0), .base = 1, .range = 1,
                         .dest_type = nir_type_uint32);
   addr = nir_channel(&b, u0, 0);
   prim = nir_channel(&b, u0, 1);
   spacing = nir_channel(&b, u0, 2);
   points = nir_ine_imm(&b, nir_channel(&b, u0, 3), 0);
   stride = nir_channel(&b, u1, 0);
   corners = nir_channel(&b, u1, 1);
   per = nir_channel(&b, u1, 2);
   patches = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, SGX_TESS_H_PATCHES * 4),
                             .align_mul = 4);
   cap = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, addr, SGX_TESS_H_CAP * 4), .align_mul = 4);
   gv = nir_local_variable_create(b.impl, glsl_uint_type(), "patch");
   basev = nir_local_variable_create(b.impl, glsl_uint_type(), "base");
   maxv = nir_local_variable_create(b.impl, glsl_uint_type(), "most");
   nir_store_var(&b, gv, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, basev, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, maxv, nir_imm_int(&b, 0), 1);

   nir_push_loop(&b);
   {
      nir_def *g = nir_load_var(&b, gv);

      nir_push_if(&b, nir_uge(&b, g, patches));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *rec = nir_iadd(&b, nir_iadd_imm(&b, addr, SGX_TESS_HEADER), nir_imul(&b, g, stride));
      nir_def *lo = nir_load_global(&b, 4, 32, nir_iadd_imm(&b, rec, SGX_TESS_INFO), .align_mul = 4);
      nir_def *li = nir_load_global(&b, 2, 32, nir_iadd_imm(&b, rec, SGX_TESS_INFO + 16),
                                    .align_mul = 4);
      nir_def *tri = nir_ieq_imm(&b, prim, SGX_TESS_TRIANGLES);
      nir_def *quad = nir_ieq_imm(&b, prim, SGX_TESS_QUADS);
      nir_def *iso = nir_ieq_imm(&b, prim, SGX_TESS_ISOLINES);
      nir_def *odd = nir_ieq_imm(&b, spacing, SGX_TESS_ODD);
      nir_def *n[6], *f[6], *gone = nir_imm_false(&b);

      /* a relevant outer level not above 0 (or NaN) discards the patch */
      for (unsigned i = 0; i < 4; i++) {
         nir_def *used = i < 2 ? nir_imm_true(&b) : i == 2 ? nir_inot(&b, iso) : quad;

         gone = nir_ior(&b, gone, nir_iand(&b, used, nir_inot(&b, nir_flt(&b, nir_imm_float(&b, 0.0f),
                                                                      nir_channel(&b, lo, i)))));
      }
      for (unsigned i = 0; i < 2; i++)
         round_level(&b, nir_channel(&b, li, i), spacing, &n[i], &f[i]);
      for (unsigned i = 0; i < 4; i++)
         round_level(&b, nir_channel(&b, lo, i), spacing, &n[2 + i], &f[2 + i]);
      /* isolines: the first outer level counts the lines, at equal spacing */
      {
         nir_def *ne, *fe;

         round_level(&b, nir_channel(&b, lo, 0), nir_imm_int(&b, SGX_TESS_EQUAL), &ne, &fe);
         n[2] = nir_bcsel(&b, iso, ne, n[2]);
         f[2] = nir_bcsel(&b, iso, fe, f[2]);
      }
      nir_def *ones = nir_iand(&b, nir_iand(&b, nir_ieq_imm(&b, n[2], 1), nir_ieq_imm(&b, n[3], 1)),
                               nir_ieq_imm(&b, n[4], 1));
      nir_def *single = nir_bcsel(&b, tri, nir_iand(&b, ones, nir_ieq_imm(&b, n[0], 1)),
                                  nir_iand(&b, quad, nir_iand(&b, nir_iand(&b, ones, nir_ieq_imm(&b, n[5], 1)),
                                                              nir_iand(&b, nir_ieq_imm(&b, n[0], 1),
                                                                       nir_ieq_imm(&b, n[1], 1)))));
      /* an inner level of 1 with more outside: 1 + epsilon, rounded; an odd spacing's short
       * segments as epsilon goes to 0, of length 0, so the ring lies on the outer edge and its
       * triangles are outer ones, as with all levels 1 (dEQP's inner triangle sets) */
      for (unsigned i = 0; i < 2; i++) {
         nir_def *up = nir_iand(&b, nir_inot(&b, single), nir_ieq_imm(&b, n[i], 1));

         n[i] = nir_bcsel(&b, up, nir_bcsel(&b, odd, nir_imm_int(&b, 3), nir_imm_int(&b, 2)), n[i]);
         f[i] = nir_bcsel(&b, up, nir_bcsel(&b, odd, nir_imm_float(&b, 1.0f),
                                            nir_imm_float(&b, 2.0f)),
                          f[i]);
      }

      /* the primitives (points in point mode) */
      nir_def *so3 = nir_iadd(&b, nir_iadd(&b, n[2], n[3]), n[4]);
      nir_def *so4 = nir_iadd(&b, so3, n[5]);
      nir_def *ni = n[0], *K = nir_ushr_imm(&b, ni, 1);
      nir_def *nodd = nir_ine_imm(&b, nir_iand_imm(&b, ni, 1), 0);
      nir_def *tri_prims = nir_isub(&b, nir_iadd(&b, so3, nir_imul_imm(&b, nir_imul(&b, K, nir_isub(&b, nir_iadd_imm(&b, ni, -1), K)), 6)),
                                    nir_bcsel(&b, nodd, nir_imm_int(&b, 2), nir_imm_int(&b, 0)));
      nir_def *tri_points = nir_iadd(&b, so3,
                                     nir_bcsel(&b, nodd,
                                               nir_imul_imm(&b, nir_imul(&b, K, nir_isub(&b, nir_iadd_imm(&b, ni, -1), K)), 3),
                                               nir_iadd_imm(&b, nir_imul_imm(&b, nir_imul(&b, nir_iadd_imm(&b, K, -1), nir_isub(&b, ni, K)), 3), 1)));
      nir_def *a0 = nir_iadd_imm(&b, n[0], -2), *a1 = nir_iadd_imm(&b, n[1], -2);
      nir_def *quad_prims = nir_iadd(&b, so4, nir_ishl_imm(&b, nir_iadd(&b, nir_iadd(&b, nir_imul(&b, a0, a1), a0), a1), 1));
      nir_def *quad_points = nir_iadd(&b, so4, nir_imul(&b, nir_iadd_imm(&b, n[0], -1), nir_iadd_imm(&b, n[1], -1)));
      nir_def *iso_prims = nir_imul(&b, n[2], n[3]);
      nir_def *iso_points = nir_imul(&b, n[2], nir_iadd_imm(&b, n[3], 1));
      nir_def *count =
         nir_bcsel(&b, tri,
                   nir_bcsel(&b, single, nir_bcsel(&b, points, nir_imm_int(&b, 3), nir_imm_int(&b, 1)),
                             nir_bcsel(&b, points, tri_points, tri_prims)),
                   nir_bcsel(&b, quad,
                             nir_bcsel(&b, single, nir_bcsel(&b, points, nir_imm_int(&b, 4), nir_imm_int(&b, 2)),
                                       nir_bcsel(&b, points, quad_points, quad_prims)),
                             nir_bcsel(&b, points, iso_points, iso_prims)));
      count = nir_bcsel(&b, gone, nir_imm_int(&b, 0), count);

      nir_def *base = nir_load_var(&b, basev);

      nir_store_global(&b, nir_vec4(&b, base, count, n[0], n[1]), rec, .write_mask = 0xf,
                       .align_mul = 4);
      nir_store_global(&b, nir_vec4(&b, n[2], n[3], n[4], n[5]), nir_iadd_imm(&b, rec, 16),
                       .write_mask = 0xf, .align_mul = 4);
      nir_store_global(&b, nir_vec4(&b, f[0], f[1], f[2], f[3]), nir_iadd_imm(&b, rec, 32),
                       .write_mask = 0xf, .align_mul = 4);
      nir_store_global(&b, nir_vec4(&b, f[4], f[5], nir_b2i32(&b, single), nir_imm_int(&b, 0)),
                       nir_iadd_imm(&b, rec, 48), .write_mask = 0xf, .align_mul = 4);
      nir_store_var(&b, basev, nir_iadd(&b, base, count), 1);
      nir_store_var(&b, maxv, nir_umax(&b, nir_load_var(&b, maxv), count), 1);
      nir_store_var(&b, gv, nir_iadd_imm(&b, g, 1), 1);
   }
   nir_pop_loop(&b, NULL);

   nir_def *total = nir_load_var(&b, basev);

   nir_store_global(&b, nir_vec4(&b, nir_imul(&b, nir_load_var(&b, maxv), corners), patches,
                                 nir_imm_int(&b, 0), nir_imm_int(&b, 0)),
                    addr, .write_mask = 0xf, .align_mul = 4);
   /* the totals in the primitives the queries count: a geometry program's (per a generated
    * one), the written ones the generated ones the buffers take */
   nir_store_global(&b, nir_vec2(&b, nir_imul(&b, total, per),
                                 nir_imul(&b, nir_umin(&b, total, cap), per)),
                    nir_iadd_imm(&b, addr, SGX_TESS_H_GENERATED * 4), .write_mask = 0x3,
                    .align_mul = 4);
   return b.shader;
}
