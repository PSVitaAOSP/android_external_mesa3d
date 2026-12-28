/*
 * Copyright © 2026 Willi Ye
 * SPDX-License-Identifier: MIT
 *
 * Geometry programs (ES 3.2) on a core without the stage: a vertex program variant
 * (sgx_key vs.gs_id) runs the vertex program on every vertex of a primitive and then the
 * geometry program, once for each vertex the draw makes. The draw lists, for each geometry
 * invocation (a primitive and an invocation number), a primitive slot for every primitive
 * its max_vertices could emit, each of the output primitive's vertex count: hardware vertex
 *    ((invocation x slots + slot) x corners + corner)
 * (IR0, the draw not indexed; IR1 the instance). That vertex loads its primitive's input
 * vertices itself (their indices from the index list, the attributes from their streams:
 * the flat variants' loads, sgx_nir.c read_vertex), runs the vertex program on each, then the
 * geometry program, keeping the outputs of the emitted vertex its corner names: slot s is
 * the primitive the (s + corners - 1)th emitted vertex completes, when that vertex is far
 * enough into its strip, the corners in the strip's order. A slot no emitted primitive fills
 * puts its corners outside the clip volume.
 *
 * After tessellation (key vs.tes) the vertex program is the evaluation draw's
 * (sgx_nir_tess.c sgx_nir_tes_vertex), the input primitives a patch's generated ones (IR1
 * the patch): one past the patch's count is no primitive, its corners culled.
 *
 * Transform feedback (key vs.gs_xfb) needs each invocation to emit a count of primitives
 * known when compiled: a primitive's place in the buffers is then its input primitive's
 * place (the instance's before it, or over tessellation the count pass's) times the
 * primitives an input primitive makes, plus its invocation's and its rank among the
 * invocation's, which every corner counts as it runs the program.
 *
 * The geometry program's bindings follow the vertex program's: its sampler units from
 * key vs.gs_units, its uniforms a uniform block at constant buffer vs.gs_ubos, its blocks
 * after it, its storage blocks from vs.gs_ssbos and its image units from vs.gs_images (the
 * draw binds them so, psp2sgx_draw.c). Its memory writes and atomics run once an invocation,
 * as the stage's invocations are counted exactly (Vulkan's invariance cases record each
 * primitive from one): in the invocation's slot 0, corner 0, the other corners' atomics
 * undefined. The vertex program's run in every vertex that runs it, as many times as an
 * input vertex is read (the vertex stages' counts are the implementation's).
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_xfb_info.h"
#include "util/bitscan.h"
#include "util/hash_table.h"

#include "sgx_compiler.h"

/* the vertices of the input primitive */
unsigned
sgx_gs_topo_vertices(unsigned topo)
{
   static const uint8_t n[] = {
      [SGX_GS_POINTS] = 1, [SGX_GS_LINES] = 2, [SGX_GS_LINE_STRIP] = 2,
      [SGX_GS_TRIANGLES] = 3, [SGX_GS_TRIANGLE_STRIP] = 3, [SGX_GS_LINES_ADJ] = 4,
      [SGX_GS_LINE_STRIP_ADJ] = 4, [SGX_GS_TRIANGLES_ADJ] = 6, [SGX_GS_TRIANGLE_FAN] = 3,
      [SGX_GS_LINE_LOOP] = 2, [SGX_GS_TRIANGLE_STRIP_ADJ] = 6,
   };

   return topo < ARRAY_SIZE(n) ? n[topo] : 0;
}

/* The place in the draw of input vertex j of primitive p, the last vertex the provoking one
 * (gallium's draw_decompose_tmp.h, last_vertex_last): a strip's odd triangle takes its first
 * two swapped, a fan's triangle is (0, p + 1, p + 2). A line loop's last line ends at vertex
 * 0; a triangle strip with adjacency's places are the spec's table (GL 4.6 10.1.13), its
 * first and last triangles told by the draw's primitives (SGX_SA_GS_PRIMS) */
static nir_def *
topo_place(nir_builder *b, unsigned topo, nir_def *p, unsigned j)
{
   switch (topo) {
   case SGX_GS_LINE_LOOP:
      if (j == 0)
         return p;
      return nir_bcsel(b, nir_ieq(b, nir_iadd_imm(b, p, 1), nir_load_num_vertices(b)),
                       nir_imm_int(b, 0), nir_iadd_imm(b, p, 1));
   case SGX_GS_TRIANGLE_STRIP_ADJ: {
      /* even p: 2p, 2p - 2 (1 for the first), 2p + 2, far, 2p + 4, 2p + 3;
       * odd p: 2p + 2, 2p - 2, 2p, 2p + 3, 2p + 4, far; far 2p + 6, 2p + 5 for the last */
      nir_def *p2 = nir_ishl_imm(b, p, 1);
      nir_def *odd = nir_ine_imm(b, nir_iand_imm(b, p, 1), 0);
      nir_def *far, *near;

      switch (j) {
      case 0:
         return nir_bcsel(b, odd, nir_iadd_imm(b, p2, 2), p2);
      case 1:
         return nir_bcsel(b, nir_ieq_imm(b, p, 0), nir_imm_int(b, 1), nir_iadd_imm(b, p2, -2));
      case 2:
         return nir_bcsel(b, odd, p2, nir_iadd_imm(b, p2, 2));
      case 4:
         return nir_iadd_imm(b, p2, 4);
      default:
         far = nir_bcsel(b, nir_ieq(b, nir_iadd_imm(b, p, 1), nir_load_num_vertices(b)),
                         nir_iadd_imm(b, p2, 5), nir_iadd_imm(b, p2, 6));
         near = nir_iadd_imm(b, p2, 3);
         return j == 3 ? nir_bcsel(b, odd, near, far) : nir_bcsel(b, odd, far, near);
      }
   }
   case SGX_GS_POINTS:
      return p;
   case SGX_GS_LINES:
      return nir_iadd_imm(b, nir_imul_imm(b, p, 2), j);
   case SGX_GS_LINES_ADJ:
      return nir_iadd_imm(b, nir_imul_imm(b, p, 4), j);
   case SGX_GS_TRIANGLES:
      return nir_iadd_imm(b, nir_imul_imm(b, p, 3), j);
   case SGX_GS_TRIANGLES_ADJ:
      return nir_iadd_imm(b, nir_imul_imm(b, p, 6), j);
   case SGX_GS_TRIANGLE_STRIP:
      if (j < 2) {
         nir_def *odd = nir_iand_imm(b, p, 1);

         /* j 0: p + odd, j 1: p + 1 - odd */
         return j == 0 ? nir_iadd(b, p, odd) : nir_isub(b, nir_iadd_imm(b, p, 1), odd);
      }
      return nir_iadd_imm(b, p, j);
   case SGX_GS_TRIANGLE_FAN:
      return j == 0 ? nir_imm_int(b, 0) : nir_iadd_imm(b, p, j);
   default: /* the strips: consecutive */
      return nir_iadd_imm(b, p, j);
   }
}

static unsigned
corners(enum mesa_prim out)
{
   return out == MESA_PRIM_POINTS ? 1 : out == MESA_PRIM_LINE_STRIP ? 2 : 3;
}

/* the primitive slots of an invocation */
unsigned
sgx_gs_slots(unsigned out, unsigned max_vertices)
{
   const unsigned n = corners(out);

   return max_vertices >= n ? max_vertices - (n - 1) : 0;
}

/* The primitives an invocation completes, when every emit is in the program's main body with
 * its place in its strip known (loops unrolled, sgx_nir_prepare_gs); -1 otherwise */
int
sgx_gs_static_prims(nir_shader *gs)
{
   const unsigned n = corners(gs->info.gs.output_primitive);
   nir_function_impl *impl = nir_shader_get_entrypoint(gs);
   int prims = 0;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic ||
             nir_instr_as_intrinsic(instr)->intrinsic != nir_intrinsic_emit_vertex_with_counter)
            continue;
         nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);

         if (block->cf_node.parent != &impl->cf_node || (n > 1 && !nir_src_is_const(in->src[1])))
            return -1;
         prims += n == 1 || nir_src_as_uint(in->src[1]) >= n - 1;
      }
   }
   return prims;
}

struct gs_state {
   const struct sgx_key *key;
   unsigned n_in;                 /* input vertices */
   unsigned n_loc;                /* the vertex outputs it reads, loc[] */
   uint8_t loc[VARYING_SLOT_MAX];
   int loc_index[VARYING_SLOT_MAX];
   /* per geometry output location: the current value and the kept one */
   nir_variable *cur[VARYING_SLOT_MAX], *res[VARYING_SLOT_MAX];
   /* the store each output location took (its base and semantics), for the final stores */
   nir_intrinsic_instr *store[VARYING_SLOT_MAX];
   nir_variable *valid;
   /* the slot's triangle is a strip's odd one (vertex s's place in its strip) */
   nir_variable *odd;
   /* feedback (key vs.gs_xfb): the primitives completed so far, and the slot's primitive's
    * rank among the invocation's */
   nir_variable *done, *rank;
   unsigned corners;
};

/* params: 0 the slot, 1 the corner, 2 the primitive, 3 the invocation number, 4 whether the
 * input primitive exists (a bool), 5 its place among the draw's and 6 the input primitives
 * the feedback buffers take (key vs.gs_xfb), then each input vertex's outputs (vertex j's
 * location loc[i] at 7 + j x n_loc + i) */
#define GS_PARAM_SLOT 0
#define GS_PARAM_CORNER 1
#define GS_PARAM_PRIM 2
#define GS_PARAM_INV 3
#define GS_PARAM_LIVE 4
#define GS_PARAM_PLACE 5
#define GS_PARAM_CAP 6
#define GS_PARAM_VTX 7

static nir_def *
param(nir_builder *b, unsigned i, unsigned comps)
{
   assert(b->impl->function->params[i].num_components == comps);
   return nir_load_param(b, i);
}

/* the input vertex v's value at location l: v constant or picked by a ladder */
static nir_def *
vertex_value(nir_builder *b, struct gs_state *st, nir_def *v, unsigned l)
{
   const int li = st->loc_index[l];

   if (li < 0)
      return nir_imm_vec4(b, 0, 0, 0, 0);
   if (nir_src_is_const(nir_src_for_ssa(v))) {
      const unsigned j = nir_src_as_uint(nir_src_for_ssa(v));

      return j < st->n_in ? param(b, GS_PARAM_VTX + j * st->n_loc + li, 4) :
                            nir_imm_vec4(b, 0, 0, 0, 0);
   }
   nir_def *r = param(b, GS_PARAM_VTX + li, 4);

   for (unsigned j = 1; j < st->n_in; j++)
      r = nir_bcsel(b, nir_ieq_imm(b, v, j), param(b, GS_PARAM_VTX + j * st->n_loc + li, 4), r);
   return r;
}

static nir_variable *
vec4_local(nir_function_impl *impl, const char *name)
{
   return nir_local_variable_create(impl, glsl_vec4_type(), name);
}

/*
 * Emitted vertex `count` (the count-th of the invocation, q-th of its strip): kept when it is
 * the one this vertex's corner of slot s names. Slot s's primitive is the one vertex
 * s + corners - 1 completes, valid when that vertex is far enough into its strip (the slot's
 * vertices then all in it). A line's corners are vertices s and s + 1; a triangle's, in the
 * draw module's order, (s, s + 1, s + 2), an odd triangle of its strip (vertex s's place odd)
 * (s + 1, s, s + 2). A flat varying is the provoking (last) vertex's at every corner. Each
 * output keeps one value: no history of the emitted vertices.
 */
static void
emit_vertex(nir_builder *b, struct gs_state *st, nir_def *count, nir_def *q)
{
   const unsigned n = st->corners;
   nir_def *slot = param(b, GS_PARAM_SLOT, 1), *corner = param(b, GS_PARAM_CORNER, 1);
   nir_def *last = nir_ieq(b, count, nir_iadd_imm(b, slot, n - 1));
   nir_def *want, *take = n > 1 ? nir_iand(b, last, nir_uge_imm(b, q, n - 1)) : last;

   if (n == 3) {
      /* the vertex an even triangle's corner names, s + corner, and an odd one's, the
       * first two swapped; the parity is vertex s's place in its strip */
      nir_def *at0 = nir_ieq(b, count, slot);
      nir_def *odd = nir_bcsel(b, at0, nir_ine_imm(b, nir_iand_imm(b, q, 1), 0),
                               nir_load_var(b, st->odd));
      nir_def *even_at = nir_iadd(b, slot, corner);
      nir_def *odd_at = nir_iadd(b, slot, nir_bcsel(b, nir_ult_imm(b, corner, 2),
                                                    nir_isub_imm(b, 1, corner), corner));

      nir_store_var(b, st->odd, odd, 0x1);
      want = nir_ieq(b, count, nir_bcsel(b, odd, odd_at, even_at));
   } else {
      want = nir_ieq(b, count, nir_iadd(b, slot, corner));
   }
   if (st->done) {
      nir_def *done = nir_load_var(b, st->done);
      nir_def *completes = n > 1 ? nir_uge_imm(b, q, n - 1) : nir_imm_true(b);

      nir_store_var(b, st->rank, nir_bcsel(b, take, done, nir_load_var(b, st->rank)), 0x1);
      nir_store_var(b, st->done, nir_iadd(b, done, nir_b2i32(b, completes)), 0x1);
   }
   for (unsigned l = 0; l < VARYING_SLOT_MAX; l++) {
      if (!st->cur[l])
         continue;
      /* gl_Layer the primitive's: its last vertex's at every corner */
      const bool flat = l == VARYING_SLOT_LAYER ||
                        (l >= VARYING_SLOT_VAR0 && l < VARYING_SLOT_VAR0 + 32 &&
                         (st->key->vs.flat_mask & (1u << (l - VARYING_SLOT_VAR0))));

      nir_store_var(b, st->res[l],
                    nir_bcsel(b, flat ? last : want, nir_load_var(b, st->cur[l]),
                              nir_load_var(b, st->res[l])), 0xf);
   }
   nir_store_var(b, st->valid, nir_ior(b, nir_load_var(b, st->valid), take), 0x1);
}

/* The geometry program's memory writes and atomics once an invocation: its slot 0, corner
 * 0, over tessellation of an input primitive that exists */
static void
writes_once(nir_function_impl *gimpl, const struct sgx_key *key)
{
   nir_builder b = nir_builder_at(nir_before_impl(gimpl));
   nir_def *once = nir_iand(&b, nir_ieq_imm(&b, param(&b, GS_PARAM_SLOT, 1), 0),
                            nir_ieq_imm(&b, param(&b, GS_PARAM_CORNER, 1), 0));

   if (key->vs.tes)
      once = nir_iand(&b, once, param(&b, GS_PARAM_LIVE, 1));
   sgx_nir_writes_if(gimpl, once);
}

/* The geometry program's intrinsics as the merged variant's (in its own shader, which the
 * variant inlines) */
static bool
rewrite_gs(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   struct gs_state *st = data;
   const struct sgx_key *key = st->key;

   b->cursor = nir_before_instr(&in->instr);
   switch (in->intrinsic) {
   case nir_intrinsic_load_per_vertex_input: {
      if (!nir_src_is_const(in->src[1]))
         return false;          /* refused by the caller's check */
      const unsigned l = nir_intrinsic_io_semantics(in).location + nir_src_as_uint(in->src[1]);
      nir_def *v = vertex_value(b, st, in->src[0].ssa, l);
      const unsigned comp = nir_intrinsic_component(in);

      nir_def_replace(&in->def, nir_channels(b, v, nir_component_mask(in->num_components) << comp));
      return true;
   }
   case nir_intrinsic_load_primitive_id:
      nir_def_replace(&in->def, param(b, GS_PARAM_PRIM, 1));
      return true;
   case nir_intrinsic_load_invocation_id:
      nir_def_replace(&in->def, param(b, GS_PARAM_INV, 1));
      return true;
   case nir_intrinsic_store_output: {
      const unsigned l = nir_intrinsic_io_semantics(in).location + nir_src_as_uint(in->src[1]);
      const unsigned comp = nir_intrinsic_component(in);
      nir_def *v = in->src[0].ssa;
      nir_def *c[4];

      if (l >= VARYING_SLOT_MAX || !st->cur[l])
         return false;
      for (unsigned i = 0; i < 4; i++)
         c[i] = i >= comp && i < comp + v->num_components ? nir_channel(b, v, i - comp) :
                nir_undef(b, 1, 32);
      nir_store_var(b, st->cur[l], nir_vec(b, c, 4),
                    (nir_intrinsic_write_mask(in) & nir_component_mask(v->num_components))
                    << comp);
      nir_instr_remove(&in->instr);
      return true;
   }
   case nir_intrinsic_emit_vertex_with_counter:
      emit_vertex(b, st, in->src[0].ssa, in->src[1].ssa);
      nir_instr_remove(&in->instr);
      return true;
   case nir_intrinsic_end_primitive_with_counter:
   case nir_intrinsic_set_vertex_and_primitive_count:
      nir_instr_remove(&in->instr);
      return true;
   case nir_intrinsic_load_uniform: {
      /* the default uniforms: a uniform block at constant buffer vs.gs_ubos (load_ubo's
       * index n is buffer n + 1) */
      nir_def *off = nir_iadd_imm(b, nir_imul_imm(b, in->src[0].ssa, 16),
                                  nir_intrinsic_base(in) * 16);
      nir_def *v = nir_load_ubo(b, in->def.num_components, in->def.bit_size,
                                nir_imm_int(b, key->vs.gs_ubos - 1), off, .align_mul = 4,
                                .align_offset = 0, .range_base = 0, .range = ~0);

      nir_def_replace(&in->def, v);
      return true;
   }
   case nir_intrinsic_load_ubo:
      nir_src_rewrite(&in->src[0], nir_iadd_imm(b, in->src[0].ssa, key->vs.gs_ubos));
      return true;
   default:
      return false;
   }
}

static bool
rewrite_gs_tex(nir_builder *b, nir_tex_instr *tex, void *data)
{
   const struct gs_state *st = data;

   tex->texture_index += st->key->vs.gs_units;
   tex->sampler_index += st->key->vs.gs_units;
   return true;
}

/* The vertex program's copy for input vertex j: its vertex vertex param 0, its outputs into
 * vsout[l] */
static void
vs_outputs_to_vars(nir_function_impl *impl, nir_variable **vsout)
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
         const unsigned comp = nir_intrinsic_component(in);
         nir_def *v = in->src[0].ssa, *c[4];

         if (l < VARYING_SLOT_MAX && vsout[l] && !sem.no_varying) {
            b.cursor = nir_before_instr(instr);
            for (unsigned i = 0; i < 4; i++)
               c[i] = i >= comp && i < comp + v->num_components ?
                      nir_channel(&b, v, i - comp) : nir_undef(&b, 1, 32);
            nir_store_var(&b, vsout[l], nir_vec(&b, c, 4),
                          (nir_intrinsic_write_mask(in) & nir_component_mask(v->num_components))
                          << comp);
         }
         nir_instr_remove(instr);
      }
   }
   nir_progress(true, impl, nir_metadata_none);
}

const char *
sgx_nir_merge_gs(nir_shader *s, nir_shader *gs, const struct sgx_key *key)
{
   const unsigned topo = key->vs.gs_topo;
   const enum mesa_prim out = gs->info.gs.output_primitive;
   const unsigned max_v = gs->info.gs.vertices_out;
   const unsigned inv_n = MAX2(gs->info.gs.invocations, 1);
   nir_function_impl *gimpl = nir_shader_get_entrypoint(gs);
   nir_function_impl *vimpl = nir_shader_get_entrypoint(s);
   struct gs_state st = { .key = key, .n_in = sgx_gs_topo_vertices(topo),
                          .corners = corners(out) };
   const unsigned slots = sgx_gs_slots(out, max_v);
   const nir_xfb_info *xfb = key->vs.gs_xfb ? gs->xfb_info : NULL;
   const int prims = key->vs.gs_xfb ? sgx_gs_static_prims(gs) : 0;

   if (!st.n_in || st.n_in != mesa_vertices_per_prim(gs->info.gs.input_primitive))
      return "a geometry program of another input primitive than the draw's";
   if (gs->info.gs.active_stream_mask > 1)
      return "a geometry program with streams";
   if (!slots)
      return "a geometry program that emits no whole primitive";
   if (key->vs.gs_xfb && (!xfb || prims < 0))
      return "transform feedback from a geometry program without its outputs, or of a "
             "primitive count known only when it runs";

   /* the vertex outputs it reads */
   memset(st.loc_index, -1, sizeof(st.loc_index));
   nir_foreach_block(block, gimpl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);

         if (in->intrinsic == nir_intrinsic_load_per_vertex_input) {
            if (!nir_src_is_const(in->src[1]))
               return "a geometry program's input read at a run-time slot";
            const unsigned l = nir_intrinsic_io_semantics(in).location + nir_src_as_uint(in->src[1]);

            if (l >= VARYING_SLOT_MAX)
               return "a geometry program's input out of range";
            if (st.loc_index[l] < 0) {
               st.loc_index[l] = (int)st.n_loc;
               st.loc[st.n_loc++] = (uint8_t)l;
            }
         } else if (in->intrinsic == nir_intrinsic_store_output) {
            if (!nir_src_is_const(in->src[1]))
               return "a geometry program's output written at a run-time slot";
            const unsigned l = nir_intrinsic_io_semantics(in).location + nir_src_as_uint(in->src[1]);

            if (l >= VARYING_SLOT_MAX)
               return "a geometry program's output out of range";
            if (!st.cur[l]) {
               st.cur[l] = vec4_local(gimpl, "gs_cur");
               st.res[l] = vec4_local(gimpl, "gs_res");
               st.store[l] = in;
            }
         } else if (in->intrinsic == nir_intrinsic_load_layer_id ||
                    in->intrinsic == nir_intrinsic_load_view_index) {
            return "a geometry program reading a layer";
         }
      }
   }
   if (!st.cur[VARYING_SLOT_POS])
      return "a geometry program that writes no position";
   if (st.cur[VARYING_SLOT_VIEWPORT])
      return "a geometry program writing a viewport index";
   st.valid = nir_local_variable_create(gimpl, glsl_bool_type(), "gs_valid");
   st.odd = nir_local_variable_create(gimpl, glsl_bool_type(), "gs_odd");
   if (xfb) {
      st.done = nir_local_variable_create(gimpl, glsl_uint_type(), "gs_done");
      st.rank = nir_local_variable_create(gimpl, glsl_uint_type(), "gs_rank");
   }
   gimpl->function->num_params = GS_PARAM_VTX + st.n_in * st.n_loc;
   gimpl->function->params = rzalloc_array(gs, nir_parameter, gimpl->function->num_params);
   for (unsigned i = 0; i < gimpl->function->num_params; i++) {
      gimpl->function->params[i].num_components = i < GS_PARAM_VTX ? 1 : 4;
      gimpl->function->params[i].bit_size = i == GS_PARAM_LIVE ? 1 : 32;
   }

   /* the geometry program in its own shader, as the variant inlines it */
   {
      nir_builder b = nir_builder_at(nir_before_impl(gimpl));

      nir_store_var(&b, st.valid, nir_imm_false(&b), 0x1);
      nir_store_var(&b, st.odd, nir_imm_false(&b), 0x1);
      if (xfb) {
         nir_store_var(&b, st.done, nir_imm_int(&b, 0), 0x1);
         nir_store_var(&b, st.rank, nir_imm_int(&b, 0), 0x1);
      }
      /* undefined until kept: a slot nothing fills is culled by its position */
      for (unsigned l = 0; l < VARYING_SLOT_MAX; l++)
         if (st.cur[l])
            nir_store_var(&b, st.res[l], nir_undef(&b, 4, 32), 0xf);
   }
   nir_shader_intrinsics_pass(gs, rewrite_gs, nir_metadata_none, &st);
   nir_shader_tex_pass(gs, rewrite_gs_tex, nir_metadata_control_flow, &st);
   writes_once(gimpl, key);
   {
      /* the kept outputs, the position outside the clip volume (z = 2w) when no emitted
       * primitive filled the slot */
      nir_builder b = nir_builder_at(nir_after_impl(gimpl));
      nir_def *valid = nir_load_var(&b, st.valid);

      if (key->vs.tes)
         valid = nir_iand(&b, valid, param(&b, GS_PARAM_LIVE, 1));
      /* feedback: the slot's primitive at its place, (input primitive x invocations +
       * invocation) x the invocation's primitives + its rank, when the buffers take the input
       * primitive; stored by a layered framebuffer's first render alone */
      if (xfb && key->vs.gs_layer <= 1) {
         nir_def *place = param(&b, GS_PARAM_PLACE, 1);
         nir_def *at_prim = nir_iadd(&b, nir_imul_imm(&b, nir_iadd(&b, nir_imul_imm(&b, place, inv_n),
                                                                   param(&b, GS_PARAM_INV, 1)),
                                                      prims),
                                     nir_load_var(&b, st.rank));
         nir_def *vplace = nir_iadd(&b, nir_imul_imm(&b, at_prim, st.corners),
                                    param(&b, GS_PARAM_CORNER, 1));

         nir_push_if(&b, nir_iand(&b, valid, nir_ult(&b, place, param(&b, GS_PARAM_CAP, 1))));
         for (unsigned i = 0; i < xfb->output_count; i++) {
            const nir_xfb_output_info *o = &xfb->outputs[i];

            if (o->location >= VARYING_SLOT_MAX || !st.cur[o->location])
               continue;
            nir_def *v = nir_load_var(&b, st.res[o->location]);
            nir_def *at = nir_iadd_imm(&b, nir_imul_imm(&b, vplace, xfb->buffers[o->buffer].stride),
                                       o->offset);

            /* component c at word offset / 4 + (c - component_offset) (sgx_nir_tes_vertex) */
            u_foreach_bit(c, o->component_mask)
               nir_store_ssbo(&b, nir_channel(&b, v, c),
                              nir_imm_int(&b, SGX_TESS_SSBO + 1 + o->buffer),
                              nir_iadd_imm(&b, at, 4 * (c - o->component_offset)),
                              .write_mask = 0x1, .align_mul = 4, .align_offset = 0);
         }
         nir_pop_if(&b, NULL);
      }
      /* a layered framebuffer's render of layer gs_layer - 1: the other layers' primitives
       * culled (an unwritten gl_Layer is 0); gl_Layer itself is no varying */
      if (key->vs.gs_layer) {
         nir_def *layer = st.cur[VARYING_SLOT_LAYER] ?
                          nir_channel(&b, nir_load_var(&b, st.res[VARYING_SLOT_LAYER]), 0) :
                          nir_imm_int(&b, 0);

         valid = nir_iand(&b, valid, nir_ieq_imm(&b, layer, key->vs.gs_layer - 1));
      }
      for (unsigned l = 0; l < VARYING_SLOT_MAX; l++) {
         if (!st.cur[l] || l == VARYING_SLOT_LAYER)
            continue;
         nir_def *v = nir_load_var(&b, st.res[l]);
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
      /* points without gl_PointSize from the geometry program are 1 across (ES 3.2 13.6
       * with no OES_geometry_point_size) */
      if (out == MESA_PRIM_POINTS && !st.cur[VARYING_SLOT_PSIZ]) {
         nir_variable *psiz = nir_variable_create(gs, nir_var_shader_out, glsl_float_type(),
                                                  "gs_point_size");

         psiz->data.location = VARYING_SLOT_PSIZ;
         psiz->data.driver_location = gs->num_outputs++;
         gs->info.outputs_written |= VARYING_BIT_PSIZ;
         nir_store_output(&b, nir_imm_float(&b, 1.0f), nir_imm_int(&b, 0),
                          .base = psiz->data.driver_location, .component = 0,
                          .write_mask = 0x1, .src_type = nir_type_float32,
                          .io_semantics = (nir_io_semantics){ .location = VARYING_SLOT_PSIZ,
                                                              .num_slots = 1 });
      }
   }
   nir_progress(true, gimpl, nir_metadata_none);
   NIR_PASS(_, gs, nir_lower_vars_to_ssa);

   /* the vertex program, one copy an input vertex (its vertex param 0) */
   nir_function *vfn = nir_function_create(s, "sgx_gs_vs");
   nir_function_impl *vtemplate = nir_function_impl_clone(s, vimpl);

   nir_function_set_impl(vfn, vtemplate);
   vfn->num_params = 1;
   vfn->params = rzalloc_array(s, nir_parameter, 1);
   vfn->params[0].num_components = 1;
   vfn->params[0].bit_size = 32;
   {
      nir_builder b = nir_builder_at(nir_before_impl(vtemplate));
      nir_def *k = nir_load_param(&b, 0);

      sgx_nir_read_vertex(vtemplate, key, NULL, k);
   }
   /* the entry: emptied, then built */
   {
      nir_cf_list list;

      nir_cf_extract(&list, nir_before_impl(vimpl), nir_after_impl(vimpl));
      nir_cf_delete(&list);
   }
   nir_builder b = nir_builder_at(nir_before_impl(vimpl));
   nir_def *hw = nir_load_vertex_id_zero_base(&b);
   nir_def *corner = nir_umod_imm(&b, hw, st.corners);
   nir_def *rest = nir_udiv_imm(&b, hw, st.corners);
   nir_def *slot = nir_umod_imm(&b, rest, slots);
   nir_def *g = nir_udiv_imm(&b, rest, slots);
   nir_def *prim = nir_udiv_imm(&b, g, inv_n), *inv = nir_umod_imm(&b, g, inv_n);
   nir_def **params = rzalloc_array(s, nir_def *, GS_PARAM_VTX + st.n_in * st.n_loc);

   params[GS_PARAM_SLOT] = slot;
   params[GS_PARAM_CORNER] = corner;
   params[GS_PARAM_PRIM] = prim;
   params[GS_PARAM_INV] = inv;
   params[GS_PARAM_LIVE] = nir_imm_true(&b);
   params[GS_PARAM_PLACE] = nir_imm_int(&b, 0);
   params[GS_PARAM_CAP] = nir_imm_int(&b, 0);
   /* over the evaluation draw: a slot past the patch's count is no input primitive */
   if (key->vs.tes) {
      sgx_nir_tess_gs_input(&b, key, prim, &params[GS_PARAM_LIVE], &params[GS_PARAM_PRIM],
                            xfb ? &params[GS_PARAM_PLACE] : NULL,
                            xfb ? &params[GS_PARAM_CAP] : NULL);
   } else if (xfb) {
      /* the instance's input primitives before (the draw's, SGX_SA_GS_PRIMS), the cap in the
       * draw's header (psp2sgx_draw.c gs_draw) */
      params[GS_PARAM_PLACE] = nir_iadd(&b, nir_imul(&b, nir_load_instance_id(&b),
                                                     nir_load_num_vertices(&b)), prim);
      params[GS_PARAM_CAP] = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, SGX_TESS_SSBO),
                                           nir_imm_int(&b, SGX_TESS_H_CAP * 4),
                                           .access = ACCESS_CAN_REORDER | ACCESS_NON_WRITEABLE,
                                           .align_mul = 4, .align_offset = 0);
   }
   for (unsigned j = 0; j < st.n_in; j++) {
      nir_variable *vsout[VARYING_SLOT_MAX] = { NULL };
      nir_function *fn = nir_function_create(s, "sgx_gs_vs_copy");
      nir_function_impl *copy = nir_function_impl_clone(s, vtemplate);
      nir_def *place = topo_place(&b, topo, prim, j), *v;

      nir_function_set_impl(fn, copy);
      fn->num_params = 1;
      fn->params = vfn->params;
      /* globals, which the copy's clone keeps (locals made local again after) */
      for (unsigned i = 0; i < st.n_loc; i++)
         vsout[st.loc[i]] = nir_variable_create(s, nir_var_shader_temp, glsl_vec4_type(),
                                                "gs_vsout");
      vs_outputs_to_vars(copy, vsout);
      v = key->vs.flat_index ? sgx_nir_index_at(&b, place) : place;
      nir_inline_function_impl(&b, copy, &v, NULL);
      /* the inlined defs keep the copy's numbers */
      nir_index_ssa_defs(vimpl);
      for (unsigned i = 0; i < st.n_loc; i++)
         params[GS_PARAM_VTX + j * st.n_loc + i] = nir_load_var(&b, vsout[st.loc[i]]);
   }
   {
      struct hash_table *remap = _mesa_pointer_hash_table_create(NULL);

      nir_inline_function_impl(&b, gimpl, params, remap);
      _mesa_hash_table_destroy(remap, NULL);
      nir_index_ssa_defs(vimpl);
   }
   nir_progress(true, vimpl, nir_metadata_none);
   nir_remove_non_entrypoints(s);

   /* the outputs are the geometry program's */
   nir_foreach_shader_out_variable_safe(var, s)
      exec_node_remove(&var->node);
   nir_foreach_shader_out_variable(var, gs)
      if (var->data.location != VARYING_SLOT_LAYER)
         nir_shader_add_variable(s, nir_variable_clone(var, s));
   s->info.outputs_written = gs->info.outputs_written & ~VARYING_BIT_LAYER;
   s->num_outputs = gs->num_outputs;
   return NULL;
}
