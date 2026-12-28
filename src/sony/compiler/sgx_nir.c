/*
 * Copyright © 2026 Willi Ye
 * SPDX-License-Identifier: MIT
 *
 * The NIR options and the NIR preparation before sgx_compile() (sgx_vec.cpp).
 *
 * The state tracker gives the driver NIR with I/O variables and uniforms
 * already lowered to load_uniform (vec4 slots); TGSI goes through
 * tgsi_to_nir first.  sgx_nir_prepare lowers the I/O variables to
 * load_input and store_output (the outputs stored once, at the end, when a
 * store is left inside control flow), unrolls
 * the loops it can and flattens every if it can into selects
 * (nir_opt_peephole_select without a limit).  What is left, loops with a
 * count not known and ifs around them, reaches the translation as control
 * flow.
 *
 * Vectors stay vectors: only the reductions the hardware has no form for
 * (the any and all comparisons) are split.  Integers are native 32-bit
 * words (the integer and bitwise units, sgx_vec.cpp IntAlu); division and
 * the bitfield operations are lowered to them.  NIR's 1-bit booleans stay,
 * the translation's 0.0 and 1.0.
 */
#include <math.h>
#include <string.h>

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "pipe/p_defines.h"
#include "util/format/u_format.h"
#include "util/half_float.h"
#include "util/ralloc.h"
#include "util/u_dynarray.h"

#include "sgx_compiler.h"

static const nir_shader_compiler_options sgx_options = {
   /* a * b + c is one instruction (VMAD / VMAD2.F16) */
   .float_mul_add16 = nir_float_muladd_support_has_ffma |
                      nir_float_muladd_support_fuse,
   .float_mul_add32 = nir_float_muladd_support_has_ffma |
                      nir_float_muladd_support_fuse,
   .lower_fdiv = true,
   .lower_flrp16 = true,
   .lower_flrp32 = true,
   .lower_fpow = true,
   .lower_fsat = true,
   .lower_fsqrt = true,
   .lower_fmod = true,
   .lower_scmp = true,
   .lower_extract_byte = true,
   .lower_extract_word = true,
   .lower_insert_byte = true,
   .lower_insert_word = true,
   /* packSnorm2x16 and its kin from conversions, shifts and masks (GL's compiler lowers them
    * before NIR, SPIR-V's arrive as these; the half ones and fquantize2f16 lower_half_packing) */
   .lower_pack_snorm_2x16 = true,
   .lower_pack_unorm_2x16 = true,
   .lower_unpack_snorm_2x16 = true,
   .lower_unpack_unorm_2x16 = true,
   .lower_pack_snorm_4x8 = true,
   .lower_pack_unorm_4x8 = true,
   .lower_unpack_snorm_4x8 = true,
   .lower_unpack_unorm_4x8 = true,
   /* a varying every vertex writes the same stays interpolated: flat means
    * declared flat, which goes as 16-bit halves (split_flat_varyings) */
   .io_options = nir_io_always_interpolate_convergent_fs_inputs |
                 nir_io_prefer_unpacked_fs_varyings,
   /* the integer forms the translation has: add, multiply, the bitwise
    * operations, shifts, tests; the rest from them */
   .lower_bitfield_extract = true,
   .lower_bitfield_insert = true,
   .lower_bitfield_reverse = true,
   .lower_bit_count = true,
   .lower_ifind_msb = true,
   .lower_ufind_msb = true,
   .lower_find_lsb = true,
   .lower_uadd_carry = true,
   .lower_usub_borrow = true,
   .lower_mul_high = true,
   .lower_isign = true,
   .lower_iabs = true,
   .lower_hadd = true,
   .lower_uadd_sat = true,
   .lower_iadd_sat = true,
   .lower_mul_2x32_64 = true,
   /* gl_VertexID as the vertex PDS's IR0 plus the draw's first vertex */
   .vertex_id_zero_based = true,
   .max_unroll_iterations = 32,
   /* a loop that indexes arrays by its counter is unrolled: the indices
    * become constants */
   .force_indirect_unrolling = nir_var_all,
   .force_indirect_unrolling_sampler = true,
};

const struct nir_shader_compiler_options *
sgx_nir_options(void)
{
   return &sgx_options;
}

/* ---- preparation ---- */

/*
 * sin and cos: no USSE operation, so a polynomial.  The argument is reduced
 * to s in [-0.5, 0.5) turns, and sin(2 pi s) is its Taylor series to the
 * 13th power (error below 3e-5 over the range).
 */
static nir_def *
build_sin(nir_builder *b, nir_def *x, bool is_cos)
{
   /* Single-polynomial modulo-pi Cody-Waite reduction into [-pi/2, pi/2]:
    * - Upcast f16 inputs (mediump_fragment in GLES3 and Vulkan) to f32 so
    *   reduction keeps full precision, then downcast back to f16.
    * - Replace huge inputs (|x| > 12867) with 0.0 (sin=0, cos=1; dEQP allows
    *   error |x|*2^-12 > 2.0 above |x| > 8192 and Interval(-1,1)|NaN on +/-Inf)
    *   without the 4-op ffract fallback.
    * - Negative -PI1/-PI2/-PI3 with nir_ffma unlocks 1-op Op::Mad2 (no fneg).
    * - For mediump (was_f16), use 2-term reduction + odd degree-5 minimax
    *   (max_err=1.64e-4, max|v|=0.99999911 across [-12867, 12867], ~7x inside
    *   mediump 2^-10 tolerance) to cut 3 ops/call vs highp.
    * - For highp, odd degree-9 minimax serves both sin and cos (max|v|<=1.0,
    *   max_err=1.84e-7 on [-pi/2, pi/2], max abs err <= 1.66e-7 on [-pi, pi]). */
   const bool was_f16 = x->bit_size == 16;
   if (was_f16)
      x = nir_f2f32(b, x);

   nir_def *big = nir_flt(b, nir_imm_float(b, 12867.0f), nir_fabs(b, x));
   nir_def *xs = nir_bcsel(b, big, nir_imm_float(b, 0.0f), x);

   nir_def *scaled = nir_fmul(b, xs, nir_imm_float(b, 0.31830988618f));
   nir_def *q = is_cos ? nir_ffloor(b, scaled)
                       : nir_ffloor(b, nir_fadd(b, scaled, nir_imm_float(b, 0.5f)));
   nir_def *m = is_cos ? nir_fadd(b, q, nir_imm_float(b, 0.5f)) : q;
   nir_def *r = nir_ffma(b, m, nir_imm_float(b, -3.140625f), xs);
   nir_def *p;
   if (was_f16) {
      r = nir_ffma(b, m, nir_imm_float(b, -9.67653589793e-4f), r);
      nir_def *u = nir_fmul(b, r, r);
      p = nir_ffma(b, u, nir_imm_float(b, 7.61e-3f),
                   nir_imm_float(b, -1.6605e-1f));
      p = nir_fmul(b, nir_ffma(b, p, u, nir_imm_float(b, 1.0f)), r);
   } else {
      r = nir_ffma(b, m, nir_imm_float(b, -9.675025939941e-4f), r);
      r = nir_ffma(b, m, nir_imm_float(b, -1.509958025281e-7f), r);
      nir_def *u = nir_fmul(b, r, r);

      /* Degree-9 minimax polynomial for sin(r)/r on [-pi/2, pi/2]; c1 is nudged
       * ~-1.9e-7 below -1/6 (0xbe2aaab7) so max|v| <= 0x3f7ffff4 (12 ULPs below
       * 1.0) even under SGX543 intermediate rounding (fixes dEQP cos 0x1.000002p0),
       * keeping max_err <= 9.25e-7 (~527x inside highp tolerance). */
      p = nir_ffma(b, u, nir_imm_float(b, 2.6335e-6f),
                   nir_imm_float(b, -1.982273970e-4f));
      p = nir_ffma(b, p, u, nir_imm_float(b, 8.333242498e-3f));
      p = nir_ffma(b, p, u, nir_imm_float(b, -1.6666685045e-1f));
      p = nir_fmul(b, nir_ffma(b, p, u, nir_imm_float(b, 1.0f)), r);
   }

   nir_def *qi = nir_f2i32(b, q);
   if (is_cos)
      qi = nir_iadd_imm(b, qi, 1);
   nir_def *neg = nir_i2b(b, nir_iand_imm(b, qi, 1));
   nir_def *res = nir_bcsel(b, neg, nir_fneg(b, p), p);
   return was_f16 ? nir_f2f16(b, res) : res;
}

static bool
lower_trig_instr(nir_builder *b, nir_alu_instr *alu, void *data)
{
   nir_def *x;

   if (alu->op != nir_op_fsin && alu->op != nir_op_fcos)
      return false;
   b->cursor = nir_before_instr(&alu->instr);
   x = nir_mov_alu(b, alu->src[0], alu->def.num_components);
   nir_def_replace(&alu->def, build_sin(b, x, alu->op == nir_op_fcos));
   return true;
}

static bool
lower_trig(nir_shader *s)
{
   return nir_shader_alu_pass(s, lower_trig_instr, nir_metadata_control_flow,
                              NULL);
}

/*
 * findMSB of a 32-bit unsigned value, which the backend has no op for (findMSB, findLSB and
 * the signed form all come to it: lower_ifind_msb, lower_find_lsb): the exponent of the value
 * as a float, exact below 2^24, so a value with bits above 23 is shifted down by 8 first; -1
 * for 0
 */
static bool
lower_ufind_msb_instr(nir_builder *b, nir_alu_instr *alu, void *data)
{
   nir_def *x, *big, *e;

   if (alu->op != nir_op_ufind_msb || alu->src[0].src.ssa->bit_size != 32)
      return false;
   b->cursor = nir_before_instr(&alu->instr);
   x = nir_mov_alu(b, alu->src[0], alu->def.num_components);
   big = nir_uge_imm(b, x, 1u << 24);
   e = nir_u2f32(b, nir_bcsel(b, big, nir_ushr_imm(b, x, 8), x));
   e = nir_iadd(b, nir_iadd_imm(b, nir_ushr_imm(b, e, 23), -127),
                nir_bcsel(b, big, nir_imm_int(b, 8), nir_imm_int(b, 0)));
   nir_def_replace(&alu->def, nir_bcsel(b, nir_ieq_imm(b, x, 0), nir_imm_int(b, -1), e));
   return true;
}

static unsigned
type_size_vec4(const struct glsl_type *type, bool bindless)
{
   return glsl_count_attribute_slots(type, false);
}

/*
 * A constant offset of an input, output or uniform goes into the base, and
 * the offset becomes 0: the translation reads the base.
 */
static bool
fold_io_offset_instr(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   nir_src *src;

   switch (in->intrinsic) {
   case nir_intrinsic_load_uniform:
   case nir_intrinsic_load_input:
   case nir_intrinsic_store_output:
      break;
   default:
      return false;
   }
   src = nir_get_io_offset_src(in);
   if (!nir_src_is_const(*src) || !nir_src_as_uint(*src))
      return false;
   b->cursor = nir_before_instr(&in->instr);
   nir_intrinsic_set_base(in, nir_intrinsic_base(in) + nir_src_as_uint(*src));
   nir_src_rewrite(src, nir_imm_int(b, 0));
   return true;
}

static bool
fold_io_offsets(nir_shader *s)
{
   return nir_shader_intrinsics_pass(s, fold_io_offset_instr,
                                     nir_metadata_control_flow, NULL);
}

/* A 2D array's layer: floor(z + 0.5), the GL rule (the pack to an integer
 * rounds to nearest); the clamp to the view's layers is the translation's. An
 * integer layer (texelFetch of a multisampled array) is whole already; an LOD
 * query's coordinate has none */
static bool
round_layer(nir_builder *b, nir_tex_instr *tex, void *data)
{
   const int ci = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   nir_def *c, *l;

   if (!tex->is_array || ci < 0 || nir_tex_instr_src_type(tex, ci) != nir_type_float ||
       tex->op == nir_texop_lod)
      return false;
   c = tex->src[ci].src.ssa;
   b->cursor = nir_before_instr(&tex->instr);
   l = nir_ffloor(b, nir_fadd_imm(b, nir_channel(b, c, c->num_components - 1), 0.5));
   nir_src_rewrite(&tex->src[ci].src, nir_vector_insert_imm(b, c, l, c->num_components - 1));
   return true;
}

/*
 * An integer from an interpolated float: the iterator returns a whole number alike at every
 * vertex just short of itself, 16 significant bits truncated toward zero (the Vita emulator
 * docs/sgx/tsp.md), so int() and floor() of it came out one less (dEQP's texelfetch fragment
 * cases, gltest tfq: every pixel one level low). A conversion that reads a smooth varying
 * raises it by 2^-14 of itself first, two of the iterator's steps.
 */
static bool
whole_varying_instr(nir_builder *b, nir_alu_instr *alu, void *data)
{
   const uint64_t smooth = *(const uint64_t *)data;
   bool reads = false;

   if ((alu->op != nir_op_f2i32 && alu->op != nir_op_f2u32 && alu->op != nir_op_ffloor) ||
       nir_src_bit_size(alu->src[0].src) != 32)
      return false;
   for (unsigned c = 0; c < alu->def.num_components; c++) {
      nir_scalar v = nir_scalar_chase_movs(nir_get_scalar(alu->src[0].src.ssa,
                                                          alu->src[0].swizzle[c]));

      if (nir_scalar_is_intrinsic(v) && nir_scalar_intrinsic_op(v) == nir_intrinsic_load_input) {
         nir_intrinsic_instr *in = nir_def_as_intrinsic(v.def);

         reads |= nir_src_is_const(in->src[0]) &&
                  (smooth >> (nir_intrinsic_base(in) + nir_src_as_uint(in->src[0]))) & 1;
      }
   }
   if (!reads)
      return false;
   b->cursor = nir_before_instr(&alu->instr);
   nir_def *r = nir_fmul_imm(b, nir_ssa_for_alu_src(b, alu, 0), 1.0 + 1.0 / 16384.0);

   nir_src_rewrite(&alu->src[0].src, r);
   for (unsigned i = 0; i < NIR_MAX_VEC_COMPONENTS; i++)
      alu->src[0].swizzle[i] = i < r->num_components ? i : 0;
   return true;
}

static bool
whole_varyings(nir_shader *s)
{
   uint64_t smooth = 0;

   nir_foreach_shader_in_variable(var, s) {
      if (var->data.interpolation == INTERP_MODE_FLAT || var->data.location < VARYING_SLOT_VAR0 ||
          glsl_get_base_type(glsl_without_array(var->type)) != GLSL_TYPE_FLOAT)
         continue;
      for (unsigned k = 0; k < glsl_count_attribute_slots(var->type, false); k++)
         if (var->data.driver_location + k < 64)
            smooth |= 1ull << (var->data.driver_location + k);
   }
   if (!smooth)
      return false;
   return nir_shader_alu_pass(s, whole_varying_instr, nir_metadata_control_flow, &smooth);
}

/* The reductions without a USSE form: by component */
static bool
scalarize(const nir_instr *instr, const void *data)
{
   const nir_alu_instr *alu;

   if (instr->type != nir_instr_type_alu)
      return false;
   alu = nir_instr_as_alu(instr);
   switch (alu->op) {
   case nir_op_fdot2:
   case nir_op_fdot3:
   case nir_op_fdot4:
   case nir_op_vec2:
   case nir_op_vec3:
   case nir_op_vec4:
      return false;
   default:
      return nir_op_infos[alu->op].output_size != 0;
   }
}

static bool lower_half_packing(nir_shader *s);

static bool
block_is_only_kill(nir_block *block, nir_intrinsic_op *out_op)
{
   nir_intrinsic_instr *found = NULL;

   nir_foreach_instr(instr, block) {
      if (found || instr->type != nir_instr_type_intrinsic)
         return false;
      nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
      if (in->intrinsic != nir_intrinsic_terminate && in->intrinsic != nir_intrinsic_demote)
         return false;
      found = in;
   }
   if (!found)
      return false;
   *out_op = found->intrinsic;
   return true;
}

static bool
lower_if_terminate_cf_list(nir_builder *b, struct exec_list *cf_list)
{
   bool progress = false;

   foreach_list_typed_safe(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_loop) {
         progress |= lower_if_terminate_cf_list(b, &nir_cf_node_as_loop(node)->body);
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         progress |= lower_if_terminate_cf_list(b, &nif->then_list);
         progress |= lower_if_terminate_cf_list(b, &nif->else_list);

         nir_intrinsic_op kop;
         bool then_empty = nir_cf_list_is_empty_block(&nif->then_list);
         bool else_empty = nir_cf_list_is_empty_block(&nif->else_list);
         bool then_kill = !then_empty && exec_list_is_singular(&nif->then_list) &&
                          block_is_only_kill(nir_if_first_then_block(nif), &kop);
         bool else_kill = false;
         if (!then_kill) {
            else_kill = !else_empty && exec_list_is_singular(&nif->else_list) &&
                        block_is_only_kill(nir_if_first_else_block(nif), &kop);
         }
         if ((then_kill && else_empty) || (else_kill && then_empty)) {
            nir_block *after = nir_cf_node_as_block(nir_cf_node_next(&nif->cf_node));
            if (nir_block_first_instr(after) &&
                nir_block_first_instr(after)->type == nir_instr_type_phi)
               continue;
            b->cursor = nir_before_cf_node(&nif->cf_node);
            nir_def *cond = nif->condition.ssa;
            if (else_kill)
               cond = nir_inot(b, cond);
            if (kop == nir_intrinsic_terminate)
               nir_terminate_if(b, cond);
            else
               nir_demote_if(b, cond);
            nir_cf_node_remove(&nif->cf_node);
            progress = true;
         }
      }
   }
   return progress;
}

static bool
lower_if_terminate(nir_shader *s)
{
   bool progress = false;

   nir_foreach_function_impl(impl, s) {
      nir_builder b = nir_builder_create(impl);
      bool p = lower_if_terminate_cf_list(&b, &impl->body);
      nir_progress(p, impl, nir_metadata_none);
      progress |= p;
   }
   return progress;
}

/* Combine consecutive same-block demote_if/terminate_if separated only by pure ALU/consts
 * into a single kill with an OR condition so early-kill chaining can emit 1 phase/predicate chain. */
static bool
merge_consecutive_kills(nir_shader *s)
{
   bool progress = false;

   nir_foreach_function_impl(impl, s) {
      nir_builder b = nir_builder_create(impl);
      bool p = false;
      nir_foreach_block(block, impl) {
         nir_intrinsic_instr *prev_kill = NULL;
         nir_foreach_instr_safe(instr, block) {
            if (instr->type == nir_instr_type_alu ||
                instr->type == nir_instr_type_load_const ||
                instr->type == nir_instr_type_undef) {
               continue;
            }
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
               if (in->intrinsic == nir_intrinsic_demote_if ||
                   in->intrinsic == nir_intrinsic_terminate_if) {
                  if (prev_kill && prev_kill->intrinsic == in->intrinsic) {
                     b.cursor = nir_before_instr(&in->instr);
                     nir_def *comb = nir_ior(&b, prev_kill->src[0].ssa, in->src[0].ssa);
                     nir_src_rewrite(&in->src[0], comb);
                     nir_instr_remove(&prev_kill->instr);
                     prev_kill = in;
                     p = true;
                     continue;
                  }
                  prev_kill = in;
                  continue;
               }
            }
            prev_kill = NULL;
         }
      }
      nir_progress(p, impl, nir_metadata_control_flow);
      progress |= p;
   }
   return progress;
}

static bool
is_scalar_f32_const(const nir_alu_src *src, float *out)
{
   nir_const_value *cv = nir_src_as_const_value(src->src);
   if (!cv || src->src.ssa->bit_size != 32)
      return false;
   float v = cv[src->swizzle[0]].f32;
   if (!isfinite(v))
      return false;
   *out = v;
   return true;
}

static bool
is_const_uniform_load(nir_def *d)
{
   nir_instr *i = nir_def_instr(d);
   if (i->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_instr *in = nir_instr_as_intrinsic(i);
   return in->intrinsic == nir_intrinsic_load_uniform && nir_src_is_const(in->src[0]);
}

/* True if `d` is a pure uniform expression (depends only on const-offset uniforms and constants,
 * with at least one uniform root), so FindSecHoist can move derived expressions to secondary. */
static bool
is_uniform_expr_rec(nir_def *d, int depth, bool *has_uni)
{
   if (depth > 6)
      return false;
   nir_instr *i = nir_def_instr(d);
   if (i->type == nir_instr_type_load_const)
      return true;
   if (i->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *in = nir_instr_as_intrinsic(i);
      if (in->intrinsic == nir_intrinsic_load_uniform && nir_src_is_const(in->src[0])) {
         *has_uni = true;
         return true;
      }
      return false;
   }
   if (i->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *a = nir_instr_as_alu(i);
   const unsigned nsrc = nir_op_infos[a->op].num_inputs;
   for (unsigned k = 0; k < nsrc; k++) {
      if (!is_uniform_expr_rec(a->src[k].src.ssa, depth + 1, has_uni))
         return false;
   }
   return true;
}

static bool
is_uniform_expr(nir_def *d)
{
   bool has_uni = false;
   return is_uniform_expr_rec(d, 0, &has_uni) && has_uni;
}

/* GXP-mode algebraic affine/FMA distribution:
 *  - (x + b) * c            -> ffma(x, c, b * c)
 *  - ffma(x, a, b) * c      -> ffma(x, a * c, b * c)
 *  - ffma(ffma(x,a,b), c, d)-> ffma(x, a * c, b * c + d)
 *  - ffma(x + b, c, d)      -> ffma(x, c, b * c + d)
 *  - ffma(x, a, b) + d      -> ffma(x, a, b + d)
 *  - ffma(x * c, u, b)      -> ffma(x, u * c, b) when u is a const-offset uniform (hoists u*c) */
static bool
fold_gxp_affine_fma_instr(nir_builder *b, nir_alu_instr *alu, void *data)
{
   const bool full = data != NULL;

   if (nir_alu_instr_is_exact(alu) || alu->def.bit_size != 32 || alu->def.num_components != 1)
      return false;

   /* Helper: unwrap fneg(y) inside a scalar constant-multiplied FMA so src0 stays unnegated
    * (vmad2 rejects Mod::Neg on src0). 100% IEEE-754 bit-exact. */
   if (alu->op == nir_op_ffma) {
      for (unsigned ci = 0; ci < 2; ci++) {
         float c;
         if (!is_scalar_f32_const(&alu->src[ci], &c))
            continue;
         float dv_chk;
         if (is_scalar_f32_const(&alu->src[2], &dv_chk) && c == dv_chk &&
             (c == 0.5f || c == 1.0f || c == 2.0f))
            continue;
         nir_def *other = alu->src[1 - ci].src.ssa;
         nir_instr *oi = nir_def_instr(other);
         if (oi->type == nir_instr_type_alu && nir_instr_as_alu(oi)->op == nir_op_fneg &&
             !nir_alu_instr_is_exact(nir_instr_as_alu(oi)) && other->num_components == 1) {
            nir_alu_instr *neg = nir_instr_as_alu(oi);
            b->cursor = nir_before_instr(&alu->instr);
            nir_def *y = nir_ssa_for_alu_src(b, neg, 0);
            nir_def *d = nir_ssa_for_alu_src(b, alu, 2);
            nir_def_replace(&alu->def, nir_ffma(b, y, nir_imm_float(b, -c), d));
            return true;
         }
      }
   }

   if (full && alu->op == nir_op_fmul) {
      for (unsigned ci = 0; ci < 2; ci++) {
         float c;
         if (!is_scalar_f32_const(&alu->src[ci], &c))
            continue;
         nir_def *other = alu->src[1 - ci].src.ssa;
         if (other->num_components != 1 || !list_is_singular(&other->uses))
            continue;
         nir_instr *oi = nir_def_instr(other);
         if (oi->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *oalu = nir_instr_as_alu(oi);
         if (nir_alu_instr_is_exact(oalu))
            continue;
         if (oalu->op == nir_op_fadd) {
            for (unsigned bi = 0; bi < 2; bi++) {
               float bv;
               if (!is_scalar_f32_const(&oalu->src[bi], &bv))
                  continue;
               float bc = bv * c;
               if (!isfinite(bc))
                  continue;
               b->cursor = nir_before_instr(&alu->instr);
               nir_def *x = nir_ssa_for_alu_src(b, oalu, 1 - bi);
               nir_def_replace(&alu->def, nir_ffma(b, x, nir_imm_float(b, c), nir_imm_float(b, bc)));
               return true;
            }
         } else if (oalu->op == nir_op_ffma) {
            float av, bv;
            if (!is_scalar_f32_const(&oalu->src[2], &bv))
               continue;
            for (unsigned ai = 0; ai < 2; ai++) {
               if (!is_scalar_f32_const(&oalu->src[ai], &av))
                  continue;
               float ac = av * c, bc = bv * c;
               if (!isfinite(ac) || !isfinite(bc))
                  continue;
               b->cursor = nir_before_instr(&alu->instr);
               nir_def *x = nir_ssa_for_alu_src(b, oalu, 1 - ai);
               nir_def_replace(&alu->def, nir_ffma(b, x, nir_imm_float(b, ac), nir_imm_float(b, bc)));
               return true;
            }
         }
      }
      /* (x + const_b) * uniform_u -> ffma(x, uniform_u, uniform_u * const_b) so FindSecHoist
       * moves uniform_u * const_b into the secondary program. */
      for (unsigned ui = 0; ui < 2; ui++) {
         if (!is_uniform_expr(alu->src[ui].src.ssa))
            continue;
         nir_def *other = alu->src[1 - ui].src.ssa;
         if (other->num_components != 1 || !list_is_singular(&other->uses))
            continue;
         nir_instr *oi = nir_def_instr(other);
         if (oi->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *oalu = nir_instr_as_alu(oi);
         if (nir_alu_instr_is_exact(oalu) || oalu->op != nir_op_fadd)
            continue;
         for (unsigned bi = 0; bi < 2; bi++) {
            float bv;
            if (!is_scalar_f32_const(&oalu->src[bi], &bv))
               continue;
            if (is_uniform_expr(oalu->src[1 - bi].src.ssa))
               continue;
            b->cursor = nir_before_instr(&alu->instr);
            nir_def *x = nir_ssa_for_alu_src(b, oalu, 1 - bi);
            nir_def *u = nir_ssa_for_alu_src(b, alu, ui);
            nir_def *ub = nir_fmul(b, u, nir_imm_float(b, bv));
            nir_def_replace(&alu->def, nir_ffma(b, x, u, ub));
            return true;
         }
      }
      return false;
   }

   if (full && alu->op == nir_op_fadd) {
      for (unsigned di = 0; di < 2; di++) {
         float dv;
         if (!is_scalar_f32_const(&alu->src[di], &dv))
            continue;
         nir_def *other = alu->src[1 - di].src.ssa;
         if (other->num_components != 1 || !list_is_singular(&other->uses))
            continue;
         nir_instr *oi = nir_def_instr(other);
         if (oi->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *oalu = nir_instr_as_alu(oi);
         if (nir_alu_instr_is_exact(oalu) || oalu->op != nir_op_ffma)
            continue;
         float bv;
         if (!is_scalar_f32_const(&oalu->src[2], &bv))
            continue;
         float bd = bv + dv;
         if (!isfinite(bd))
            continue;
         b->cursor = nir_before_instr(&alu->instr);
         nir_def *s0 = nir_ssa_for_alu_src(b, oalu, 0);
         nir_def *s1 = nir_ssa_for_alu_src(b, oalu, 1);
         nir_def_replace(&alu->def, nir_ffma(b, s0, s1, nir_imm_float(b, bd)));
         return true;
      }
      return false;
   }

   if (full && alu->op == nir_op_ffma) {
      float dv;
      if (is_scalar_f32_const(&alu->src[2], &dv)) {
         for (unsigned ci = 0; ci < 2; ci++) {
            float c;
            if (is_scalar_f32_const(&alu->src[ci], &c)) {
               nir_def *other = alu->src[1 - ci].src.ssa;
               if (other->num_components != 1 || !list_is_singular(&other->uses))
                  continue;
               nir_instr *oi = nir_def_instr(other);
               if (oi->type != nir_instr_type_alu)
                  continue;
               nir_alu_instr *oalu = nir_instr_as_alu(oi);
               if (nir_alu_instr_is_exact(oalu))
                  continue;
               if (oalu->op == nir_op_ffma) {
                  float av, bv;
                  if (!is_scalar_f32_const(&oalu->src[2], &bv))
                     continue;
                  for (unsigned ai = 0; ai < 2; ai++) {
                     if (!is_scalar_f32_const(&oalu->src[ai], &av))
                        continue;
                     float ac = av * c, bcd = bv * c + dv;
                     if (!isfinite(ac) || !isfinite(bcd))
                        continue;
                     b->cursor = nir_before_instr(&alu->instr);
                     nir_def *x = nir_ssa_for_alu_src(b, oalu, 1 - ai);
                     nir_def_replace(&alu->def, nir_ffma(b, x, nir_imm_float(b, ac), nir_imm_float(b, bcd)));
                     return true;
                  }
               } else if (oalu->op == nir_op_fadd) {
                  for (unsigned bi = 0; bi < 2; bi++) {
                     float bv;
                     if (!is_scalar_f32_const(&oalu->src[bi], &bv))
                        continue;
                     float bcd = bv * c + dv;
                     if (!isfinite(bcd))
                        continue;
                     b->cursor = nir_before_instr(&alu->instr);
                     nir_def *x = nir_ssa_for_alu_src(b, oalu, 1 - bi);
                     nir_def_replace(&alu->def, nir_ffma(b, x, nir_imm_float(b, c), nir_imm_float(b, bcd)));
                     return true;
                  }
               } else if (oalu->op == nir_op_fmul) {
                  for (unsigned ai = 0; ai < 2; ai++) {
                     float av;
                     if (!is_scalar_f32_const(&oalu->src[ai], &av))
                        continue;
                     float ac = av * c;
                     if (!isfinite(ac))
                        continue;
                     b->cursor = nir_before_instr(&alu->instr);
                     nir_def *x = nir_ssa_for_alu_src(b, oalu, 1 - ai);
                     nir_def *res = (ac == 1.0f)
                        ? nir_fadd(b, x, nir_imm_float(b, dv))
                        : nir_ffma(b, x, nir_imm_float(b, ac), nir_imm_float(b, dv));
                     nir_def_replace(&alu->def, res);
                     return true;
                  }
               }
            }
            /* ffma(fmul(x, const_a), uniform_u, d) -> ffma(x, fmul(uniform_u, const_a), d)
             * so FindSecHoist moves u * const_a to the secondary program. */
            if (is_const_uniform_load(alu->src[ci].src.ssa)) {
               nir_def *other = alu->src[1 - ci].src.ssa;
               if (other->num_components != 1)
                  continue;
               nir_instr *oi = nir_def_instr(other);
               if (oi->type != nir_instr_type_alu)
                  continue;
               nir_alu_instr *oalu = nir_instr_as_alu(oi);
               if (nir_alu_instr_is_exact(oalu) || oalu->op != nir_op_fmul)
                  continue;
               for (unsigned ai = 0; ai < 2; ai++) {
                  float av;
                  if (!is_scalar_f32_const(&oalu->src[ai], &av))
                     continue;
                  nir_def *x_def = oalu->src[1 - ai].src.ssa;
                  if (is_const_uniform_load(x_def))
                     continue;
                  b->cursor = nir_before_instr(&alu->instr);
                  nir_def *x = nir_ssa_for_alu_src(b, oalu, 1 - ai);
                  nir_def *u = nir_ssa_for_alu_src(b, alu, ci);
                  nir_def *uc = nir_fmul(b, u, nir_imm_float(b, av));
                  nir_def_replace(&alu->def, nir_ffma(b, x, uc, nir_imm_float(b, dv)));
                  return true;
               }
            }
         }
      }
   }

   /* bcsel(u_cond, y + u_k, y) -> y + bcsel(u_cond, u_k, 0.0) when u_cond and u_k are
    * uniform/const, so FindSecHoist moves the select to the secondary program and
    * nir_opt_algebraic fuses y + bias into ffma. */
   if (alu->op == nir_op_bcsel && is_uniform_expr(alu->src[0].src.ssa)) {
      for (unsigned op_side = 1; op_side <= 2; op_side++) {
         const unsigned y_side = 3u - op_side;
         nir_def *od = alu->src[op_side].src.ssa;
         if (od->num_components != 1 || !list_is_singular(&od->uses))
            continue;
         nir_instr *oi = nir_def_instr(od);
         if (oi->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *oalu = nir_instr_as_alu(oi);
         if (nir_alu_instr_is_exact(oalu) ||
             (oalu->op != nir_op_fadd && oalu->op != nir_op_fsub))
            continue;
         nir_def *yd = alu->src[y_side].src.ssa;
         uint8_t ysw = alu->src[y_side].swizzle[0];
         if (nir_def_instr(yd)->type == nir_instr_type_load_const || is_uniform_expr(yd))
            continue;
         int k_idx = -1;
         bool neg_k = false;
         if (oalu->op == nir_op_fadd) {
            for (unsigned s = 0; s < 2; s++) {
               nir_def *kd = oalu->src[1 - s].src.ssa;
               if (oalu->src[s].src.ssa == yd && oalu->src[s].swizzle[0] == ysw &&
                   (nir_def_instr(kd)->type == nir_instr_type_load_const || is_uniform_expr(kd))) {
                  k_idx = (int)(1 - s);
                  break;
               }
            }
         } else {
            nir_def *kd = oalu->src[1].src.ssa;
            if (oalu->src[0].src.ssa == yd && oalu->src[0].swizzle[0] == ysw &&
                (nir_def_instr(kd)->type == nir_instr_type_load_const || is_uniform_expr(kd))) {
               k_idx = 1;
               neg_k = true;
            }
         }
         if (k_idx >= 0) {
            b->cursor = nir_before_instr(&alu->instr);
            nir_def *cond = nir_ssa_for_alu_src(b, alu, 0);
            nir_def *y = nir_ssa_for_alu_src(b, alu, y_side);
            nir_def *k = nir_ssa_for_alu_src(b, oalu, (unsigned)k_idx);
            if (neg_k)
               k = nir_fneg(b, k);
            nir_def *z = nir_imm_float(b, 0.0f);
            nir_def *bias = (op_side == 1) ? nir_bcsel(b, cond, k, z) : nir_bcsel(b, cond, z, k);
            nir_def_replace(&alu->def, nir_fadd(b, y, bias));
            return true;
         }
      }
      return false;
   }

   return false;
}

static bool
fold_gxp_affine_fma(nir_shader *s)
{
   return nir_shader_alu_pass(s, fold_gxp_affine_fma_instr, nir_metadata_control_flow,
                              (void *)(uintptr_t)1);
}

static bool
fold_safe_affine_fma(nir_shader *s)
{
   return nir_shader_alu_pass(s, fold_gxp_affine_fma_instr, nir_metadata_control_flow, NULL);
}

/* Collapse a multi-component per-lane ALU whose inputs are all splatted (same lane or same
 * constant value across all components) into a single scalar ALU + broadcast swizzle. */
static bool
scalarize_splat_alu_instr(nir_builder *b, nir_alu_instr *alu, void *data)
{
   const unsigned n = alu->def.num_components;
   const nir_op_info *info = &nir_op_infos[alu->op];
   if (n <= 1 || info->output_size != 0 || alu->op == nir_op_mov)
      return false;
   for (unsigned i = 0; i < info->num_inputs; i++) {
      if (info->input_sizes[i] != 0)
         return false;
      nir_const_value *cv = nir_src_as_const_value(alu->src[i].src);
      if (cv) {
         const unsigned bs = alu->src[i].src.ssa->bit_size;
         const uint64_t v0 = nir_const_value_as_uint(cv[alu->src[i].swizzle[0]], bs);
         for (unsigned c = 1; c < n; c++) {
            if (nir_const_value_as_uint(cv[alu->src[i].swizzle[c]], bs) != v0)
               return false;
         }
      } else {
         const uint8_t s0 = alu->src[i].swizzle[0];
         for (unsigned c = 1; c < n; c++) {
            if (alu->src[i].swizzle[c] != s0)
               return false;
         }
      }
   }
   b->cursor = nir_before_instr(&alu->instr);
   nir_alu_instr *sc = nir_alu_instr_create(b->shader, alu->op);
   nir_def_init(&sc->instr, &sc->def, 1, alu->def.bit_size);
   sc->fp_math_ctrl = alu->fp_math_ctrl;
   for (unsigned i = 0; i < info->num_inputs; i++) {
      sc->src[i].src = nir_src_for_ssa(alu->src[i].src.ssa);
      sc->src[i].swizzle[0] = alu->src[i].swizzle[0];
   }
   nir_builder_instr_insert(b, &sc->instr);
   unsigned swz[NIR_MAX_VEC_COMPONENTS] = {0};
   nir_def *bcast = nir_swizzle(b, &sc->def, swz, n);
   nir_def_replace(&alu->def, bcast);
   return true;
}

static bool
scalarize_splat_alu(nir_shader *s)
{
   return nir_shader_alu_pass(s, scalarize_splat_alu_instr, nir_metadata_control_flow, NULL);
}

/* Vectorize vec2(fmax(a0, c), fmax(a1, c)) / vec2(fmin(a0, c), fmin(a1, c)) into a single
 * 2-wide fmax/fmin instruction when both scalar producers live in the same block. */
static bool
vectorize_vec2_minmax_instr(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if (alu->op != nir_op_vec2 || alu->def.bit_size != 32)
      return false;
   nir_def *d0 = alu->src[0].src.ssa;
   nir_def *d1 = alu->src[1].src.ssa;
   if (d0 == d1 || d0->num_components != 1 || d1->num_components != 1 ||
       !list_is_singular(&d0->uses) || !list_is_singular(&d1->uses))
      return false;
   nir_instr *i0 = nir_def_instr(d0);
   nir_instr *i1 = nir_def_instr(d1);
   if (i0->type != nir_instr_type_alu || i1->type != nir_instr_type_alu ||
       i0->block != alu->instr.block || i1->block != alu->instr.block)
      return false;
   nir_alu_instr *a0 = nir_instr_as_alu(i0);
   nir_alu_instr *a1 = nir_instr_as_alu(i1);
   if ((a0->op != nir_op_fmax && a0->op != nir_op_fmin) || a0->op != a1->op)
      return false;

   int ci0 = -1, ci1 = -1;
   float c0 = 0.0f, c1 = 0.0f;
   for (unsigned k = 0; k < 2; k++) {
      if (ci0 < 0 && is_scalar_f32_const(&a0->src[k], &c0))
         ci0 = (int)k;
      if (ci1 < 0 && is_scalar_f32_const(&a1->src[k], &c1))
         ci1 = (int)k;
   }
   if (ci0 < 0 || ci1 < 0 || c0 != c1)
      return false;
   /* Only vectorize when both non-const inputs are scalar ALU ops in the same block (so Pattern A2
    * writes them directly into the pair with zero copy moves). */
   nir_def *v0 = a0->src[1 - ci0].src.ssa;
   nir_def *v1 = a1->src[1 - ci1].src.ssa;
   if (nir_def_instr(v0)->type != nir_instr_type_alu ||
       nir_def_instr(v1)->type != nir_instr_type_alu ||
       nir_def_instr(v0)->block != alu->instr.block ||
       nir_def_instr(v1)->block != alu->instr.block)
      return false;

   b->cursor = nir_before_instr(&alu->instr);
   nir_def *x0 = nir_ssa_for_alu_src(b, a0, 1 - ci0);
   nir_def *x1 = nir_ssa_for_alu_src(b, a1, 1 - ci1);
   nir_def *pair = nir_vec2(b, x0, x1);
   nir_def *cvec = nir_imm_vec2(b, c0, c1);
   nir_def *res = (a0->op == nir_op_fmax) ? nir_fmax(b, pair, cvec) : nir_fmin(b, pair, cvec);
   nir_def_replace(&alu->def, res);
   return true;
}

static bool
vectorize_vec2_minmax(nir_shader *s)
{
   return nir_shader_alu_pass(s, vectorize_vec2_minmax_instr, nir_metadata_control_flow, NULL);
}

static void
known_bits_32(nir_def *d, unsigned comp, uint32_t *out_zero, uint32_t *out_one, int depth)
{
   *out_zero = 0;
   *out_one = 0;
   if (depth > 8 || d->bit_size != 32 || comp >= d->num_components)
      return;
   nir_instr *instr = nir_def_instr(d);
   if (instr->type == nir_instr_type_load_const) {
      uint32_t v = nir_instr_as_load_const(instr)->value[comp].u32;
      *out_one = v;
      *out_zero = ~v;
      return;
   }
   if (instr->type != nir_instr_type_alu)
      return;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   switch (alu->op) {
   case nir_op_mov:
      known_bits_32(alu->src[0].src.ssa, alu->src[0].swizzle[comp], out_zero, out_one, depth + 1);
      return;
   case nir_op_vec2:
   case nir_op_vec3:
   case nir_op_vec4:
      if (comp < nir_op_infos[alu->op].num_inputs)
         known_bits_32(alu->src[comp].src.ssa, alu->src[comp].swizzle[0], out_zero, out_one,
                       depth + 1);
      return;
   case nir_op_ishl:
      if (nir_src_is_const(alu->src[1].src)) {
         unsigned k = (unsigned)nir_src_comp_as_uint(alu->src[1].src, alu->src[1].swizzle[comp]) & 31u;
         uint32_t za, oa;
         known_bits_32(alu->src[0].src.ssa, alu->src[0].swizzle[comp], &za, &oa, depth + 1);
         *out_zero = (za << k) | (k ? ((1u << k) - 1u) : 0u);
         *out_one = oa << k;
      }
      return;
   case nir_op_ushr:
      if (nir_src_is_const(alu->src[1].src)) {
         unsigned k = (unsigned)nir_src_comp_as_uint(alu->src[1].src, alu->src[1].swizzle[comp]) & 31u;
         uint32_t za, oa;
         known_bits_32(alu->src[0].src.ssa, alu->src[0].swizzle[comp], &za, &oa, depth + 1);
         *out_zero = (za >> k) | (k ? (~0u << (32u - k)) : 0u);
         *out_one = oa >> k;
      }
      return;
   case nir_op_ishr:
      if (nir_src_is_const(alu->src[1].src)) {
         unsigned k = (unsigned)nir_src_comp_as_uint(alu->src[1].src, alu->src[1].swizzle[comp]) & 31u;
         uint32_t za, oa;
         known_bits_32(alu->src[0].src.ssa, alu->src[0].swizzle[comp], &za, &oa, depth + 1);
         uint32_t hi = k ? (~0u << (32u - k)) : 0u;
         *out_zero = (za >> k) | ((za & 0x80000000u) ? hi : 0u);
         *out_one = (oa >> k) | ((oa & 0x80000000u) ? hi : 0u);
      }
      return;
   case nir_op_iand: {
      uint32_t za, oa, zb, ob;
      known_bits_32(alu->src[0].src.ssa, alu->src[0].swizzle[comp], &za, &oa, depth + 1);
      known_bits_32(alu->src[1].src.ssa, alu->src[1].swizzle[comp], &zb, &ob, depth + 1);
      *out_zero = za | zb;
      *out_one = oa & ob;
      return;
   }
   case nir_op_ior: {
      uint32_t za, oa, zb, ob;
      known_bits_32(alu->src[0].src.ssa, alu->src[0].swizzle[comp], &za, &oa, depth + 1);
      known_bits_32(alu->src[1].src.ssa, alu->src[1].swizzle[comp], &zb, &ob, depth + 1);
      *out_zero = za & zb;
      *out_one = oa | ob;
      return;
   }
   case nir_op_ixor: {
      uint32_t za, oa, zb, ob;
      known_bits_32(alu->src[0].src.ssa, alu->src[0].swizzle[comp], &za, &oa, depth + 1);
      known_bits_32(alu->src[1].src.ssa, alu->src[1].swizzle[comp], &zb, &ob, depth + 1);
      *out_zero = (za & zb) | (oa & ob);
      *out_one = (za & ob) | (oa & zb);
      return;
   }
   case nir_op_iadd: {
      uint32_t za, oa, zb, ob;
      known_bits_32(alu->src[0].src.ssa, alu->src[0].swizzle[comp], &za, &oa, depth + 1);
      known_bits_32(alu->src[1].src.ssa, alu->src[1].swizzle[comp], &zb, &ob, depth + 1);
      /* Low bits where one operand is known 0 have no carry-in from below */
      uint32_t low_zero_a = (za == 0xffffffffu) ? 0xffffffffu : ((1u << __builtin_ctz(~za)) - 1u);
      uint32_t low_zero_b = (zb == 0xffffffffu) ? 0xffffffffu : ((1u << __builtin_ctz(~zb)) - 1u);
      *out_one = (ob & low_zero_a) | (oa & low_zero_b);
      *out_zero = (zb & low_zero_a) | (za & low_zero_b);
      return;
   }
   case nir_op_imul: {
      uint32_t za, oa, zb, ob;
      known_bits_32(alu->src[0].src.ssa, alu->src[0].swizzle[comp], &za, &oa, depth + 1);
      known_bits_32(alu->src[1].src.ssa, alu->src[1].swizzle[comp], &zb, &ob, depth + 1);
      unsigned tz = (za == 0xffffffffu ? 32u : (unsigned)__builtin_ctz(~za)) +
                    (zb == 0xffffffffu ? 32u : (unsigned)__builtin_ctz(~zb));
      if (tz >= 32u)
         *out_zero = 0xffffffffu;
      else if (tz > 0u)
         *out_zero = (1u << tz) - 1u;
      return;
   }
   default:
      return;
   }
}

static bool
fold_known_bits_instr(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if (alu->def.bit_size != 32 || alu->def.num_components != 1)
      return false;
   if (alu->op == nir_op_iand) {
      for (unsigned i = 0; i < 2; i++) {
         if (!nir_src_is_const(alu->src[i].src))
            continue;
         uint32_t mask = (uint32_t)nir_src_comp_as_uint(alu->src[i].src, alu->src[i].swizzle[0]);
         nir_def *other = alu->src[1 - i].src.ssa;
         uint32_t z, o;
         known_bits_32(other, alu->src[1 - i].swizzle[0], &z, &o, 0);
         if ((mask & ~(z | o)) == 0) {
            b->cursor = nir_before_instr(&alu->instr);
            nir_def_replace(&alu->def, nir_imm_int(b, mask & o));
            return true;
         }
      }
      return false;
   }
   /* ((1 << k) - 1) - x -> x ^ ((1 << k) - 1) when all bits of x above the mask are known 0. */
   if (alu->op == nir_op_isub && nir_src_is_const(alu->src[0].src)) {
      uint32_t c = (uint32_t)nir_src_comp_as_uint(alu->src[0].src, alu->src[0].swizzle[0]);
      if (c != 0u && (c & (c + 1u)) == 0u) {
         uint32_t z, o;
         known_bits_32(alu->src[1].src.ssa, alu->src[1].swizzle[0], &z, &o, 0);
         if ((z & ~c) == ~c) {
            b->cursor = nir_before_instr(&alu->instr);
            nir_def *x = nir_ssa_for_alu_src(b, alu, 1);
            nir_def_replace(&alu->def, nir_ixor(b, x, nir_imm_int(b, c)));
            return true;
         }
      }
   }
   return false;
}

static bool
fold_known_bits(nir_shader *s)
{
   return nir_shader_alu_pass(s, fold_known_bits_instr, nir_metadata_control_flow, NULL);
}

static bool
fold_iadd_ineg_instr(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if (alu->op != nir_op_iadd || (alu->def.bit_size != 32 && alu->def.bit_size != 16))
      return false;
   for (unsigned i = 0; i < 2; i++) {
      nir_instr *src_i = nir_def_instr(alu->src[i].src.ssa);
      if (src_i->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *neg = nir_instr_as_alu(src_i);
      if (neg->op != nir_op_ineg || neg->def.bit_size != alu->def.bit_size)
         continue;
      b->cursor = nir_before_instr(&alu->instr);
      nir_def *a = nir_ssa_for_alu_src(b, alu, 1 - i);
      nir_def *sub_src = nir_ssa_for_alu_src(b, neg, 0);
      unsigned swiz[NIR_MAX_VEC_COMPONENTS];
      for (unsigned c = 0; c < alu->def.num_components; c++)
         swiz[c] = alu->src[i].swizzle[c];
      nir_def *sub_swz = nir_swizzle(b, sub_src, swiz, alu->def.num_components);
      nir_def_replace(&alu->def, nir_isub(b, a, sub_swz));
      return true;
   }
   return false;
}

/* Reuse dominating 32-bit load_ubo vectors whose byte range covers a later load_ubo
 * at the same block and base SSA + constant offset (e.g. %254 vec4 at +80 covers
 * %356 scalar at +92 as %254.w). */
struct ubo_load_rec {
   nir_intrinsic_instr *in;
   uint32_t block_idx;
   nir_def *base;
   uint32_t off;
   bool is_ssbo;
};

static void
decompose_ubo_offset(nir_src src, nir_def **base_out, uint32_t *off_out)
{
   if (nir_src_is_const(src)) {
      *base_out = NULL;
      *off_out = nir_src_as_uint(src);
      return;
   }
   nir_def *d = src.ssa;
   if (d->num_components == 1 && d->bit_size == 32 &&
       nir_def_instr(d)->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(d));
      if (alu->op == nir_op_iadd) {
         if (nir_src_is_const(alu->src[1].src) && alu->src[0].swizzle[0] == 0) {
            *base_out = alu->src[0].src.ssa;
            *off_out = nir_src_as_uint(alu->src[1].src);
            return;
         }
         if (nir_src_is_const(alu->src[0].src) && alu->src[1].swizzle[0] == 0) {
            *base_out = alu->src[1].src.ssa;
            *off_out = nir_src_as_uint(alu->src[0].src);
            return;
         }
      }
   }
   *base_out = d;
   *off_out = 0;
}

static bool
sgx_nir_reuse_ubo_loads(nir_shader *s)
{
   bool progress = false;

   nir_foreach_function_impl(impl, s) {
      nir_metadata_require(impl, nir_metadata_dominance);
      struct util_dynarray recs;
      util_dynarray_init(&recs, NULL);
      nir_builder b = nir_builder_create(impl);
      bool impl_progress = false;

      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            bool is_ssbo = in->intrinsic == nir_intrinsic_load_ssbo;
            if ((in->intrinsic != nir_intrinsic_load_ubo &&
                 !(is_ssbo && ((nir_intrinsic_access(in) & ACCESS_NON_WRITEABLE) ||
                               !s->info.writes_memory))) ||
                in->def.bit_size != 32 || !nir_src_is_const(in->src[0]))
               continue;
            uint32_t bidx = nir_src_as_uint(in->src[0]);
            nir_def *base = NULL;
            uint32_t off = 0;
            decompose_ubo_offset(in->src[1], &base, &off);
            const unsigned comps = in->def.num_components;
            bool replaced = false;

            util_dynarray_foreach(&recs, struct ubo_load_rec, rec) {
               if (rec->is_ssbo != is_ssbo || rec->block_idx != bidx || rec->base != base)
                  continue;
               const unsigned rcomps = rec->in->def.num_components;
               if (is_ssbo && rcomps == 3 && comps == 1 && off == rec->off + 12u &&
                   rec->in->instr.block == block) {
                  /* Same-block vec3 + trailing .w load: widen once into a single vec4 load. */
                  b.cursor = nir_before_instr(&rec->in->instr);
                  nir_def *v4 = nir_load_ssbo(&b, 4, 32, rec->in->src[0].ssa,
                                              rec->in->src[1].ssa,
                                              .align_mul = nir_intrinsic_align_mul(rec->in),
                                              .align_offset = nir_intrinsic_align_offset(rec->in),
                                              .access = nir_intrinsic_access(rec->in));
                  nir_def_replace(&rec->in->def, nir_channels(&b, v4, 0x7u));
                  b.cursor = nir_before_instr(instr);
                  nir_def_replace(&in->def, nir_channel(&b, v4, 3));
                  rec->in = nir_instr_as_intrinsic(nir_def_instr(v4));
                  replaced = true;
                  impl_progress = true;
                  break;
               }
               if (comps > rcomps || off < rec->off)
                  continue;
               const uint32_t diff = off - rec->off;
               if ((diff & 3u) != 0 || diff > (uint32_t)(rcomps - comps) * 4u)
                  continue;
               if (!nir_block_dominates(rec->in->instr.block, block))
                  continue;
               const unsigned first_comp = diff / 4u;
               const unsigned mask = ((1u << comps) - 1u) << first_comp;
               b.cursor = nir_before_instr(instr);
               nir_def *repl = nir_channels(&b, &rec->in->def, mask);
               nir_def_replace(&in->def, repl);
               replaced = true;
               impl_progress = true;
               break;
            }
            if (!replaced) {
               struct ubo_load_rec nr = { in, bidx, base, off, is_ssbo };
               util_dynarray_append(&recs, nr);
            }
         }
      }
      util_dynarray_fini(&recs);
      if (impl_progress) {
         nir_progress(true, impl, nir_metadata_control_flow);
         progress = true;
      }
   }
   return progress;
}

static bool
fold_iadd_ineg(nir_shader *s)
{
   return nir_shader_alu_pass(s, fold_iadd_ineg_instr, nir_metadata_control_flow, NULL);
}

static unsigned
count_real_alu_in_list(struct exec_list *cf_list)
{
   unsigned n = 0;

   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type != nir_cf_node_block)
         return 100;
      nir_foreach_instr(instr, nir_cf_node_as_block(node)) {
         if (instr->type == nir_instr_type_alu) {
            nir_op op = nir_instr_as_alu(instr)->op;
            if (op != nir_op_mov && op != nir_op_vec2 && op != nir_op_vec3 && op != nir_op_vec4)
               n++;
         } else if (instr->type != nir_instr_type_load_const &&
                    instr->type != nir_instr_type_undef) {
            n += 4;
         }
      }
   }
   return n;
}

static void
mark_dont_flatten_cf_list(struct exec_list *cf_list)
{
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_loop) {
         mark_dont_flatten_cf_list(&nir_cf_node_as_loop(node)->body);
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         mark_dont_flatten_cf_list(&nif->then_list);
         mark_dont_flatten_cf_list(&nif->else_list);
         if (nif->control == nir_selection_control_none) {
            nir_block *after = nir_cf_node_as_block(nir_cf_node_next(&nif->cf_node));
            unsigned phi_comps = 0;
            nir_foreach_phi(phi, after) {
               phi_comps += phi->def.num_components;
            }
            if (phi_comps > 4) {
               nif->control = nir_selection_control_dont_flatten;
            } else if (phi_comps >= 3) {
               unsigned alu_cost = count_real_alu_in_list(&nif->then_list) +
                                   count_real_alu_in_list(&nif->else_list);
               if (alu_cost >= 2)
                  nif->control = nir_selection_control_dont_flatten;
            }
         }
      }
   }
}

static bool
is_inot_of(nir_def *d, nir_def *cond)
{
   nir_instr *instr = nir_def_instr(d);
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   return alu->op == nir_op_inot && alu->def.num_components == 1 &&
          alu->src[0].src.ssa == cond && alu->src[0].swizzle[0] == 0;
}

static bool
dom_before_if(nir_def *d, nir_block *before_if)
{
   nir_instr *instr = nir_def_instr(d);
   return nir_block_dominates(instr->block, before_if) ||
          instr->type == nir_instr_type_load_const;
}

static nir_def *
ensure_before_if(nir_builder *b, nir_if *nif, nir_block *before_if, nir_def *d)
{
   nir_instr *instr = nir_def_instr(d);
   if (nir_block_dominates(instr->block, before_if))
      return d;
   nir_load_const_instr *lc = nir_instr_as_load_const(instr);
   b->cursor = nir_before_cf_node(&nif->cf_node);
   return nir_build_imm(b, d->num_components, d->bit_size, lc->value);
}

typedef struct {
   nir_alu_instr *alu;
   nir_def *t_def;
   nir_def *e_def;
   bool t_const_bool;
   bool e_const_bool;
} post_if_select_match;

static bool
match_post_if_select(nir_alu_instr *alu, nir_def *cond, nir_block *before_if,
                     post_if_select_match *m)
{
   const unsigned n = alu->def.num_components;
   *m = (post_if_select_match){ .alu = alu };

   if (alu->op == nir_op_bcsel) {
      nir_def *cs = alu->src[0].src.ssa;
      bool inv = false;
      if (cs == cond) {
         inv = false;
      } else if (is_inot_of(cs, cond)) {
         inv = true;
      } else {
         return false;
      }
      for (unsigned c = 0; c < n; c++) {
         if (alu->src[0].swizzle[c] != 0)
            return false;
      }
      nir_def *s1 = alu->src[1].src.ssa;
      nir_def *s2 = alu->src[2].src.ssa;
      if (s1->num_components != n || s2->num_components != n)
         return false;
      for (unsigned c = 0; c < n; c++) {
         if (alu->src[1].swizzle[c] != c || alu->src[2].swizzle[c] != c)
            return false;
      }
      if (!dom_before_if(s1, before_if) || !dom_before_if(s2, before_if))
         return false;
      m->t_def = inv ? s2 : s1;
      m->e_def = inv ? s1 : s2;
      return true;
   }

   if (n == 1 && (alu->op == nir_op_imin || alu->op == nir_op_imax ||
                  alu->op == nir_op_umin || alu->op == nir_op_umax)) {
      nir_instr *ci = nir_def_instr(cond);
      if (ci->type != nir_instr_type_alu)
         return false;
      nir_alu_instr *calu = nir_instr_as_alu(ci);
      const bool is_signed = alu->op == nir_op_imin || alu->op == nir_op_imax;
      const bool is_min = alu->op == nir_op_imin || alu->op == nir_op_umin;
      bool cond_lt = false;
      if (is_signed && calu->op == nir_op_ilt)
         cond_lt = true;
      else if (is_signed && calu->op == nir_op_ige)
         cond_lt = false;
      else if (!is_signed && calu->op == nir_op_ult)
         cond_lt = true;
      else if (!is_signed && calu->op == nir_op_uge)
         cond_lt = false;
      else
         return false;
      if (calu->src[0].swizzle[0] != 0 || calu->src[1].swizzle[0] != 0 ||
          calu->src[0].src.ssa->num_components != 1 ||
          calu->src[1].src.ssa->num_components != 1)
         return false;
      if (alu->src[0].swizzle[0] != 0 || alu->src[1].swizzle[0] != 0 ||
          alu->src[0].src.ssa->num_components != 1 ||
          alu->src[1].src.ssa->num_components != 1)
         return false;
      nir_def *cx = calu->src[0].src.ssa;
      nir_def *cy = calu->src[1].src.ssa;
      nir_def *a = alu->src[0].src.ssa;
      nir_def *b = alu->src[1].src.ssa;
      if (!((a == cx && b == cy) || (a == cy && b == cx)))
         return false;
      if (!dom_before_if(cx, before_if) || !dom_before_if(cy, before_if))
         return false;
      const bool pick_cx_when_true = (cond_lt == is_min);
      m->t_def = pick_cx_when_true ? cx : cy;
      m->e_def = pick_cx_when_true ? cy : cx;
      return true;
   }

   if (n == 1 && alu->def.bit_size == 1 &&
       (alu->op == nir_op_iand || alu->op == nir_op_ior)) {
      const bool is_and = alu->op == nir_op_iand;
      for (unsigned i = 0; i < 2; i++) {
         if (alu->src[0].swizzle[0] != 0 || alu->src[1].swizzle[0] != 0)
            return false;
         nir_def *s = alu->src[i].src.ssa;
         nir_def *other = alu->src[1 - i].src.ssa;
         if (other->num_components != 1 || !dom_before_if(other, before_if))
            continue;
         if (s == cond) {
            if (is_and) {
               m->t_def = other;
               m->e_const_bool = false;
            } else {
               m->t_const_bool = true;
               m->e_def = other;
            }
            return true;
         }
         if (is_inot_of(s, cond)) {
            if (is_and) {
               m->t_const_bool = false;
               m->e_def = other;
            } else {
               m->t_def = other;
               m->e_const_bool = true;
            }
            return true;
         }
      }
   }

   return false;
}

static bool
unflatten_post_if_selects_cf_list(nir_builder *b, struct exec_list *cf_list)
{
   bool progress = false;

   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_loop) {
         progress |= unflatten_post_if_selects_cf_list(b, &nir_cf_node_as_loop(node)->body);
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         progress |= unflatten_post_if_selects_cf_list(b, &nif->then_list);
         progress |= unflatten_post_if_selects_cf_list(b, &nif->else_list);

         if (nif->control == nir_selection_control_flatten)
            continue;

         nir_block *before_if = nir_cf_node_as_block(nir_cf_node_prev(&nif->cf_node));
         nir_block *after = nir_cf_node_as_block(nir_cf_node_next(&nif->cf_node));
         nir_block *then_last = nir_if_last_then_block(nif);
         nir_block *else_last = nir_if_last_else_block(nif);
         if (then_last->successors[0] != after || then_last->successors[1] != NULL ||
             else_last->successors[0] != after || else_last->successors[1] != NULL ||
             util_dynarray_num_elements(&after->predecessors, nir_block *) != 2)
            continue;

         nir_def *cond = nif->condition.ssa;
         if (cond->num_components != 1 || cond->bit_size != 1)
            continue;

         unsigned existing_phi_comps = 0;
         nir_foreach_phi(phi, after)
            existing_phi_comps += phi->def.num_components;

         struct util_dynarray matches;
         util_dynarray_init(&matches, NULL);
         unsigned new_comps = 0;
         nir_foreach_instr(instr, after) {
            if (instr->type != nir_instr_type_alu)
               continue;
            post_if_select_match m;
            if (match_post_if_select(nir_instr_as_alu(instr), cond, before_if, &m)) {
               util_dynarray_append_typed(&matches, post_if_select_match, m);
               new_comps += m.alu->def.num_components;
            }
         }
         if (new_comps == 0) {
            util_dynarray_fini(&matches);
            continue;
         }

         const unsigned body_cost = count_real_alu_in_list(&nif->then_list) +
                                    count_real_alu_in_list(&nif->else_list);
         const bool stays_branch =
            nif->control == nir_selection_control_dont_flatten ||
            existing_phi_comps + new_comps > 4 ||
            body_cost > 8;
         if (!stays_branch) {
            util_dynarray_fini(&matches);
            continue;
         }

         nif->control = nir_selection_control_dont_flatten;
         util_dynarray_foreach(&matches, post_if_select_match, m) {
            nir_def *tv = m->t_def ? ensure_before_if(b, nif, before_if, m->t_def) : NULL;
            nir_def *ev = m->e_def ? ensure_before_if(b, nif, before_if, m->e_def) : NULL;
            if (!tv) {
               b->cursor = nir_before_cf_node(&nif->cf_node);
               tv = nir_imm_bool(b, m->t_const_bool);
            }
            if (!ev) {
               b->cursor = nir_before_cf_node(&nif->cf_node);
               ev = nir_imm_bool(b, m->e_const_bool);
            }
            nir_phi_instr *phi = nir_phi_instr_create(b->shader);
            nir_def_init(&phi->instr, &phi->def,
                         m->alu->def.num_components, m->alu->def.bit_size);
            nir_phi_instr_add_src(phi, then_last, tv);
            nir_phi_instr_add_src(phi, else_last, ev);
            nir_instr_insert_before_block(after, &phi->instr);
            nir_def_replace(&m->alu->def, &phi->def);
         }
         util_dynarray_fini(&matches);
         progress = true;
      }
   }
   return progress;
}

static bool
unflatten_post_if_selects(nir_shader *s)
{
   bool any = false;

   nir_foreach_function_impl(impl, s) {
      nir_metadata_require(impl, nir_metadata_dominance);
      nir_builder b = nir_builder_create(impl);
      bool p = unflatten_post_if_selects_cf_list(&b, &impl->body);
      nir_progress(p, impl, nir_metadata_control_flow);
      any |= p;
   }
   return any;
}

static bool
mark_dont_flatten_many_phis(nir_shader *s)
{
   nir_foreach_function_impl(impl, s) {
      mark_dont_flatten_cf_list(&impl->body);
   }
   return false;
}

static bool
is_hoistable_sibling_alu(const nir_alu_instr *alu)
{
   switch (alu->op) {
   case nir_op_fadd:
   case nir_op_fsub:
   case nir_op_fmul:
   case nir_op_ffma:
   case nir_op_fneg:
   case nir_op_fabs:
   case nir_op_fmin:
   case nir_op_fmax:
   case nir_op_fsat:
   case nir_op_f2f16:
   case nir_op_f2f16_rtne:
   case nir_op_f2f16_rtz:
   case nir_op_f2f32:
      return true;
   default:
      return false;
   }
}

static bool
hoist_sibling_if_alu_cf_list(nir_shader *s, struct exec_list *cf_list)
{
   bool progress = false;
   nir_if *first_if = NULL;
   nir_block *anchor = NULL;
   struct util_dynarray cands;

   util_dynarray_init(&cands, NULL);
   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type != nir_cf_node_if)
         continue;
      nir_if *nif = nir_cf_node_as_if(node);
      if (!first_if) {
         first_if = nif;
         anchor = nir_cf_node_as_block(nir_cf_node_prev(node));
         if (nir_block_ends_in_jump(anchor))
            break;
      }
      nir_block *tb = nir_if_first_then_block(nif);
      nir_foreach_instr(instr, tb) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (!is_hoistable_sibling_alu(alu))
            continue;
         const unsigned nsrc = nir_op_infos[alu->op].num_inputs;
         bool dom_ok = true;
         for (unsigned i = 0; i < nsrc; i++) {
            nir_block *sb = nir_def_block(alu->src[i].src.ssa);
            if (!nir_block_dominates(sb, anchor)) {
               dom_ok = false;
               break;
            }
         }
         if (dom_ok)
            util_dynarray_append(&cands, alu);
      }
   }

   if (first_if && !nir_block_ends_in_jump(anchor)) {
      const unsigned n = util_dynarray_num_elements(&cands, nir_alu_instr *);
      nir_alu_instr **arr = util_dynarray_begin(&cands);
      for (unsigned i = 0; i < n; i++) {
         if (!arr[i])
            continue;
         unsigned matches = 1;
         for (unsigned j = i + 1; j < n; j++) {
            if (!arr[j] || arr[j]->instr.block == arr[i]->instr.block)
               continue;
            if (arr[j]->fp_math_ctrl == arr[i]->fp_math_ctrl &&
                nir_instrs_equal(&arr[i]->instr, &arr[j]->instr))
               matches++;
         }
         if (matches < 2)
            continue;
         nir_instr *hoisted = nir_instr_clone(s, &arr[i]->instr);
         nir_instr_insert_after_block(anchor, hoisted);
         nir_def *hdef = &nir_instr_as_alu(hoisted)->def;
         nir_alu_instr *ref = arr[i];
         for (unsigned j = i + 1; j < n; j++) {
            if (!arr[j])
               continue;
            if (arr[j]->fp_math_ctrl == ref->fp_math_ctrl &&
                nir_instrs_equal(&ref->instr, &arr[j]->instr)) {
               nir_def_replace(&arr[j]->def, hdef);
               arr[j] = NULL;
            }
         }
         nir_def_replace(&ref->def, hdef);
         arr[i] = NULL;
         progress = true;
      }
   }
   util_dynarray_fini(&cands);

   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         progress |= hoist_sibling_if_alu_cf_list(s, &nif->then_list);
         progress |= hoist_sibling_if_alu_cf_list(s, &nif->else_list);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         progress |= hoist_sibling_if_alu_cf_list(s, &loop->body);
      }
   }
   return progress;
}

static bool
hoist_sibling_if_alu(nir_shader *s)
{
   bool any = false;

   nir_foreach_function_impl(impl, s) {
      nir_metadata_require(impl, nir_metadata_dominance);
      bool p = hoist_sibling_if_alu_cf_list(s, &impl->body);
      nir_progress(p, impl, nir_metadata_control_flow);
      any |= p;
   }
   return any;
}

static bool
dom_cond_minmax_match(const nir_alu_src *s, nir_def *x, uint8_t xswz)
{
   return s->src.ssa == x && s->swizzle[0] == xswz;
}

static bool
dom_cond_is_const_val(const nir_alu_src *s, float val, unsigned bit_size)
{
   nir_const_value *cv = nir_src_as_const_value(s->src);

   if (!cv)
      return false;
   const float v = (float)nir_const_value_as_float(cv[s->swizzle[0]], bit_size);

   return isfinite(v) && v == val;
}

static bool
dom_cond_rewrite_cf_list(struct exec_list *cf_list, nir_op rw_op,
                         nir_def *x, uint8_t xswz, float c, unsigned bit_size)
{
   bool progress = false;

   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_block) {
         nir_block *blk = nir_cf_node_as_block(node);
         nir_foreach_instr_safe(instr, blk) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op != rw_op || alu->def.num_components != 1 ||
                alu->def.bit_size != bit_size)
               continue;
            int xi = -1;
            if (dom_cond_minmax_match(&alu->src[0], x, xswz) &&
                dom_cond_is_const_val(&alu->src[1], c, bit_size))
               xi = 0;
            else if (dom_cond_minmax_match(&alu->src[1], x, xswz) &&
                     dom_cond_is_const_val(&alu->src[0], c, bit_size))
               xi = 1;
            if (xi < 0)
               continue;
            if (alu->src[xi].swizzle[0] != 0) {
               nir_builder b = nir_builder_at(nir_before_instr(&alu->instr));
               nir_def *swz = nir_channel(&b, alu->src[xi].src.ssa, alu->src[xi].swizzle[0]);
               nir_def_rewrite_uses(&alu->def, swz);
            } else {
               nir_def_rewrite_uses(&alu->def, alu->src[xi].src.ssa);
            }
            nir_instr_remove(&alu->instr);
            progress = true;
         }
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         progress |= dom_cond_rewrite_cf_list(&nif->then_list, rw_op, x, xswz, c, bit_size);
         progress |= dom_cond_rewrite_cf_list(&nif->else_list, rw_op, x, xswz, c, bit_size);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         progress |= dom_cond_rewrite_cf_list(&loop->body, rw_op, x, xswz, c, bit_size);
      }
   }
   return progress;
}

static bool
dom_is_non_neg_src(const nir_alu_src *s, unsigned depth)
{
   if (depth > 4)
      return false;
   nir_const_value *cv = nir_src_as_const_value(s->src);
   if (cv) {
      const unsigned bs = s->src.ssa->bit_size;
      if (bs != 16 && bs != 32)
         return false;
      const float v = (float)nir_const_value_as_float(cv[s->swizzle[0]], bs);
      return isfinite(v) && v >= 0.0f;
   }
   nir_instr *si = nir_def_instr(s->src.ssa);
   if (si->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *a = nir_instr_as_alu(si);
   switch (a->op) {
   case nir_op_f2f16:
   case nir_op_f2f32:
   case nir_op_f2f16_rtne:
   case nir_op_f2f16_rtz: {
      nir_alu_src sub = a->src[0];
      sub.swizzle[0] = a->src[0].swizzle[s->swizzle[0]];
      return dom_is_non_neg_src(&sub, depth + 1);
   }
   case nir_op_fabs:
   case nir_op_ffract:
      return true;
   case nir_op_fmul:
      return a->src[0].src.ssa == a->src[1].src.ssa &&
             a->src[0].swizzle[s->swizzle[0]] == a->src[1].swizzle[s->swizzle[0]];
   case nir_op_fdot2:
   case nir_op_fdot3:
   case nir_op_fdot4: {
      const unsigned dn = a->op == nir_op_fdot2 ? 2u : a->op == nir_op_fdot3 ? 3u : 4u;
      if (a->src[0].src.ssa != a->src[1].src.ssa)
         return false;
      for (unsigned k = 0; k < dn; k++) {
         if (a->src[0].swizzle[k] != a->src[1].swizzle[k])
            return false;
      }
      return true;
   }
   default:
      return false;
   }
}

static bool
dom_is_non_pos_src(const nir_alu_src *s, unsigned depth)
{
   if (depth > 4)
      return false;
   nir_const_value *cv = nir_src_as_const_value(s->src);
   if (cv) {
      const unsigned bs = s->src.ssa->bit_size;
      if (bs != 16 && bs != 32)
         return false;
      const float v = (float)nir_const_value_as_float(cv[s->swizzle[0]], bs);
      return isfinite(v) && v <= 0.0f;
   }
   nir_instr *si = nir_def_instr(s->src.ssa);
   if (si->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *a = nir_instr_as_alu(si);
   switch (a->op) {
   case nir_op_f2f16:
   case nir_op_f2f32:
   case nir_op_f2f16_rtne:
   case nir_op_f2f16_rtz: {
      nir_alu_src sub = a->src[0];
      sub.swizzle[0] = a->src[0].swizzle[s->swizzle[0]];
      return dom_is_non_pos_src(&sub, depth + 1);
   }
   case nir_op_fneg: {
      nir_alu_src sub = a->src[0];
      sub.swizzle[0] = a->src[0].swizzle[s->swizzle[0]];
      return dom_is_non_neg_src(&sub, depth + 1);
   }
   default:
      return false;
   }
}

static bool
opt_dom_minmax_cf_list(struct exec_list *cf_list)
{
   bool progress = false;

   foreach_list_typed(nir_cf_node, node, node, cf_list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         nir_instr *ci = nir_def_instr(nif->condition.ssa);
         if (ci->type == nir_instr_type_alu) {
            nir_alu_instr *calu = nir_instr_as_alu(ci);
            if ((calu->op == nir_op_flt || calu->op == nir_op_fge) &&
                calu->def.num_components == 1) {
               const unsigned bs = calu->src[0].src.ssa->bit_size;
               if (bs == 16 || bs == 32) {
                  for (int side = 0; side < 2; side++) {
                     nir_const_value *cv = nir_src_as_const_value(calu->src[side].src);
                     if (!cv)
                        continue;
                     const float c = (float)nir_const_value_as_float(
                        cv[calu->src[side].swizzle[0]], bs);
                     if (!isfinite(c))
                        continue;
                     /* For fge with c == 0.0, skip to preserve -0.0 semantics. */
                     if (calu->op == nir_op_fge && c == 0.0f)
                        continue;
                     const nir_alu_src *xs = &calu->src[1 - side];
                     /* flt(c, x) or fge(x, c) => x > c (or >= c) => fmax(x, c) == x
                      * flt(x, c) or fge(c, x) => x < c (or <= c) => fmin(x, c) == x */
                     const bool is_lower_bound =
                        (calu->op == nir_op_flt && side == 0) ||
                        (calu->op == nir_op_fge && side == 1);
                     const nir_op rw = is_lower_bound ? nir_op_fmax : nir_op_fmin;
                     progress |= dom_cond_rewrite_cf_list(
                        &nif->then_list, rw, xs->src.ssa, xs->swizzle[0], c, bs);
                     /* Inside then_list x is provably non-NaN; if x = ffma(non_pos, non_neg, c2)
                      * with finite non-zero c2, x <= c2 always so fmin(x, c2) == x. */
                     nir_instr *xi = nir_def_instr(xs->src.ssa);
                     if (xi->type == nir_instr_type_alu) {
                        nir_alu_instr *xalu = nir_instr_as_alu(xi);
                        if (xalu->op == nir_op_ffma && xalu->def.num_components == 1 &&
                            xalu->def.bit_size == bs) {
                           nir_const_value *c2v = nir_src_as_const_value(xalu->src[2].src);
                           if (c2v) {
                              const float c2 = (float)nir_const_value_as_float(
                                 c2v[xalu->src[2].swizzle[0]], bs);
                              if (isfinite(c2) && c2 != 0.0f &&
                                  ((dom_is_non_pos_src(&xalu->src[0], 0) &&
                                    dom_is_non_neg_src(&xalu->src[1], 0)) ||
                                   (dom_is_non_neg_src(&xalu->src[0], 0) &&
                                    dom_is_non_pos_src(&xalu->src[1], 0)))) {
                                 progress |= dom_cond_rewrite_cf_list(
                                    &nif->then_list, nir_op_fmin, xs->src.ssa, xs->swizzle[0],
                                    c2, bs);
                              }
                           }
                        }
                     }
                  }
               }
            }
         }
         progress |= opt_dom_minmax_cf_list(&nif->then_list);
         progress |= opt_dom_minmax_cf_list(&nif->else_list);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         progress |= opt_dom_minmax_cf_list(&loop->body);
      }
   }
   return progress;
}

static bool
opt_dom_minmax(nir_shader *s)
{
   bool any = false;

   nir_foreach_function_impl(impl, s) {
      bool p = opt_dom_minmax_cf_list(&impl->body);
      nir_progress(p, impl, nir_metadata_control_flow);
      any |= p;
   }
   return any;
}

static bool
cf_list_has_loops(const struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_loop)
         return true;
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (cf_list_has_loops(&nif->then_list) || cf_list_has_loops(&nif->else_list))
            return true;
      }
   }
   return false;
}

static bool
shader_has_loops(const nir_shader *s)
{
   nir_foreach_function_impl(impl, (nir_shader *)s) {
      if (cf_list_has_loops(&impl->body))
         return true;
   }
   return false;
}

static void
optimize(nir_shader *s, bool gxp_mode)
{
   /* Vulkan/Gallium uses ~0 to flatten every if; GXP mode preserves real branches
    * around discards, texture reads, UBO/uniform loads, expensive ALU, and multi-phi
    * state updates (e.g. sortBg priority swaps). */
   const nir_opt_peephole_select_options select = gxp_mode
      ? (nir_opt_peephole_select_options){
           .limit = 8,
           .indirect_load_ok = false,
           .expensive_alu_ok = false,
           .discard_ok = false,
           .skip_dont_flatten = true,
        }
      : (nir_opt_peephole_select_options){
           .limit = 12,
           .indirect_load_ok = false,
           .expensive_alu_ok = false,
           .discard_ok = false,
           .skip_dont_flatten = true,
        };
   bool progress;
   bool has_loops = shader_has_loops(s);

   NIR_PASS(_, s, nir_lower_vars_to_ssa);
   do {
      progress = false;
      NIR_PASS(progress, s, nir_lower_alu_to_scalar, scalarize, NULL);
      NIR_PASS(progress, s, nir_opt_copy_prop);
      NIR_PASS(progress, s, nir_opt_remove_phis);
      NIR_PASS(progress, s, nir_opt_dce);
      NIR_PASS(progress, s, nir_opt_dead_cf);
      NIR_PASS(progress, s, lower_if_terminate);
      NIR_PASS(progress, s, merge_consecutive_kills);
      if (gxp_mode) {
         NIR_PASS(progress, s, unflatten_post_if_selects);
         mark_dont_flatten_many_phis(s);
      }
      NIR_PASS(progress, s, hoist_sibling_if_alu);
      NIR_PASS(progress, s, opt_dom_minmax);
      NIR_PASS(progress, s, nir_opt_cse);
      NIR_PASS(progress, s, nir_opt_peephole_select, &select);
      NIR_PASS(progress, s, nir_opt_algebraic);
      NIR_PASS(progress, s, scalarize_splat_alu);
      if (gxp_mode) {
         NIR_PASS(progress, s, fold_gxp_affine_fma);
      } else {
         NIR_PASS(progress, s, fold_safe_affine_fma);
      }
      NIR_PASS(progress, s, fold_known_bits);
      bool folded = false;
      NIR_PASS(folded, s, nir_opt_constant_folding);
      progress |= folded;
      NIR_PASS(progress, s, nir_opt_undef);
      if (has_loops) {
         bool unrolled = false;
         NIR_PASS(unrolled, s, nir_opt_loop_unroll);
         progress |= unrolled;
         if (unrolled)
            has_loops = shader_has_loops(s);
      }
      if (folded)
         NIR_PASS(_, s, nir_lower_vars_to_ssa);
   } while (progress);
}

/* An output stored inside a branch or a loop */
static bool
outputs_in_control_flow(nir_shader *s)
{
   nir_foreach_block(block, nir_shader_get_entrypoint(s)) {
      if (block->cf_node.parent->type == nir_cf_node_function)
         continue;
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_store_output)
            return true;
      }
   }
   return false;
}

/*
 * Flat varyings.  The iterators interpolate every texture coordinate set,
 * flat shading or not, and keep 17 significant bits of a word (the Vita emulator
 * docs/sgx/tsp.md): a flat 32-bit component goes as two floats, its low and
 * high 16 bits, the high ones at the varying's location + 16 (the cap keeps
 * varyings below VAR8), which the fragment program rounds and joins.
 * Exact where the primitive's vertices agree (a point's always do); a
 * triangle's different flat values come out mixed.  st rebuilds the I/O
 * variables after nir_opt_varyings, whose promotion of uniform-valued
 * varyings to flat the options turn off (with it, splitting them doubled
 * programs' varyings: dEQP's UBO cases were refused).  The fragment
 * program's inputs split here; the vertex program's
 * outputs carry no flatness after the linker packs them (a flat uint came
 * as a float of interpolation NONE), so its variant splits the locations
 * the fragment program names (sgx_key vs.flat_mask,
 * sgx_nir_split_flat_outputs).
 */
#define SGX_FLAT_HI_SLOTS 16

static nir_variable *
flat_hi(nir_shader *s, nir_variable *var, nir_variable_mode mode)
{
   nir_foreach_variable_with_modes(v, s, mode)
      if (v->data.location == var->data.location + SGX_FLAT_HI_SLOTS)
         return v;
   return NULL;
}

static bool
split_flat_varyings(nir_shader *s)
{
   const nir_variable_mode mode = nir_var_shader_in;
   bool progress = false;
   bool any_scalar = false;
   uint8_t slot_count[SGX_FLAT_HI_SLOTS] = {0};

   if (s->info.stage != MESA_SHADER_FRAGMENT)
      return false;
   /* st assigned the driver locations: the high halves take the next ones */
   unsigned next = 0;

   nir_foreach_variable_with_modes(var, s, mode) {
      next = MAX2(next, var->data.driver_location +
                        glsl_count_attribute_slots(var->type, false));
      if (var->data.location >= VARYING_SLOT_VAR0 &&
          var->data.location < VARYING_SLOT_VAR0 + SGX_FLAT_HI_SLOTS)
         slot_count[var->data.location - VARYING_SLOT_VAR0]++;
   }
   nir_foreach_variable_with_modes_safe(var, s, mode) {
      if (var->data.interpolation != INTERP_MODE_FLAT ||
          var->data.location < VARYING_SLOT_VAR0 ||
          var->data.location >= VARYING_SLOT_VAR0 + SGX_FLAT_HI_SLOTS ||
          !glsl_type_is_vector_or_scalar(var->type) ||
          glsl_get_bit_size(var->type) != 32)
         continue;
      const unsigned n = var->data.location - VARYING_SLOT_VAR0;
      if (glsl_get_vector_elements(var->type) == 1 &&
          var->data.location_frac == 0 && slot_count[n] == 1) {
         /* Scalar 32-bit flat varying: pack as 11+11+10-bit unsigned chunks
          * in a single vec3 slot. Each chunk is in [0, 2047], so 16-bit
          * perspective division error stays within +/-0.125 and fround_even
          * recovers all 32 bits exactly under arbitrary 3D perspective. */
         var->type = glsl_vec_type(3);
         var->data.interpolation = INTERP_MODE_SMOOTH;
         var->data.precision = GLSL_PRECISION_HIGH;
         var->data.how_declared = nir_var_hidden;
         any_scalar = true;
         progress = true;
         continue;
      }
      const struct glsl_type *ft =
         glsl_vector_type(GLSL_TYPE_FLOAT, glsl_get_vector_elements(var->type));
      nir_variable *hi = nir_variable_clone(var, s);

      hi->type = ft;
      hi->data.location += SGX_FLAT_HI_SLOTS;
      hi->data.driver_location = next++;
      hi->data.interpolation = INTERP_MODE_SMOOTH;
      hi->data.precision = GLSL_PRECISION_HIGH;
      nir_shader_add_variable(s, hi);
      var->type = ft;
      var->data.interpolation = INTERP_MODE_SMOOTH;
      var->data.precision = GLSL_PRECISION_HIGH;
      var->data.how_declared = nir_var_hidden;   /* marks the split ones */
      progress = true;
   }
   if (!progress)
      return false;
   if (any_scalar)
      nir_fixup_deref_types(s);

   nir_foreach_function_impl(impl, s) {
      nir_builder b = nir_builder_create(impl);

      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);

            if (in->intrinsic != nir_intrinsic_load_deref)
               continue;
            nir_deref_instr *d = nir_src_as_deref(in->src[0]);

            if (d->deref_type != nir_deref_type_var || !(d->var->data.mode & mode) ||
                d->var->data.how_declared != nir_var_hidden)
               continue;
            nir_variable *var = d->var, *hi = flat_hi(s, var, mode);

            b.cursor = nir_before_instr(instr);
            if (!hi) {
               nir_def *c = nir_load_deref(&b, nir_build_deref_var(&b, var));
               nir_def *b0 = nir_iand_imm(&b, nir_f2i32(&b, nir_fround_even(&b, nir_channel(&b, c, 0))), 0x7ff);
               nir_def *b1 = nir_iand_imm(&b, nir_f2i32(&b, nir_fround_even(&b, nir_channel(&b, c, 1))), 0x7ff);
               nir_def *b2 = nir_iand_imm(&b, nir_f2i32(&b, nir_fround_even(&b, nir_channel(&b, c, 2))), 0x3ff);
               nir_def *v = nir_ior(&b, nir_ior(&b, b0, nir_ishl_imm(&b, b1, 11)),
                                    nir_ishl_imm(&b, b2, 22));

               nir_def_rewrite_uses(&in->def, v);
               nir_instr_remove(instr);
               continue;
            }
            nir_def *lo = nir_load_deref(&b, nir_build_deref_var(&b, var));
            nir_def *h = nir_load_deref(&b, nir_build_deref_var(&b, hi));
            /* each half comes as a signed 16-bit value, truncated toward 0
             * by up to one ulp (sgx_nir_split_flat_outputs): a quarter away
             * from 0 makes the rounding exact */
            nir_def *hc = nir_fadd(&b, h, nir_fmul_imm(&b, nir_fsign(&b, h), 0.25));
            nir_def *lc = nir_fadd(&b, lo, nir_fmul_imm(&b, nir_fsign(&b, lo), 0.25));
            nir_def *hi16 = nir_f2i32(&b, nir_fround_even(&b, hc));
            nir_def *lo16 = nir_iand_imm(&b, nir_f2i32(&b, nir_fround_even(&b, lc)), 0xffff);
            nir_def *v = nir_ior(&b, nir_ishl_imm(&b, hi16, 16), lo16);

            nir_def_rewrite_uses(&in->def, v);
            nir_instr_remove(instr);
         }
      }
      nir_progress(true, impl, nir_metadata_control_flow);
   }
   nir_foreach_variable_with_modes(var, s, mode)
      if (var->data.how_declared == nir_var_hidden)
         var->data.how_declared = nir_var_declared_normally;
   return true;
}

/* The flat locations (bit n: VARYING_SLOT_VAR0 + n) of a fragment program's
 * inputs, before split_flat_varyings */
uint32_t
sgx_nir_flat_inputs(nir_shader *s)
{
   uint32_t mask = 0;

   if (s->info.stage != MESA_SHADER_FRAGMENT)
      return 0;
   nir_foreach_shader_in_variable(var, s)
      if (var->data.interpolation == INTERP_MODE_FLAT &&
          var->data.location >= VARYING_SLOT_VAR0 &&
          var->data.location < VARYING_SLOT_VAR0 + SGX_FLAT_HI_SLOTS &&
          glsl_type_is_vector_or_scalar(var->type) &&
          glsl_get_bit_size(var->type) == 32)
         mask |= 1u << (var->data.location - VARYING_SLOT_VAR0);
   return mask;
}

/* The subset of sgx_nir_flat_inputs() that are sole scalar variables at their
 * slot (packed into a single vec3 as 11+11+10-bit chunks). */
uint32_t
sgx_nir_flat_scalar_inputs(nir_shader *s)
{
   uint32_t mask = 0;
   uint8_t slot_count[SGX_FLAT_HI_SLOTS] = {0};

   if (s->info.stage != MESA_SHADER_FRAGMENT)
      return 0;
   nir_foreach_shader_in_variable(var, s)
      if (var->data.location >= VARYING_SLOT_VAR0 &&
          var->data.location < VARYING_SLOT_VAR0 + SGX_FLAT_HI_SLOTS)
         slot_count[var->data.location - VARYING_SLOT_VAR0]++;
   nir_foreach_shader_in_variable(var, s) {
      const int n = var->data.location - VARYING_SLOT_VAR0;

      if (var->data.interpolation == INTERP_MODE_FLAT &&
          n >= 0 && n < SGX_FLAT_HI_SLOTS && slot_count[n] == 1 &&
          var->data.location_frac == 0 &&
          glsl_type_is_scalar(var->type) &&
          glsl_get_bit_size(var->type) == 32)
         mask |= 1u << n;
   }
   return mask;
}

/* A vertex variant's outputs at the fragment program's flat locations, as
 * split_flat_varyings splits the inputs: scalar locations in scalar_mask are
 * packed as 11+11+10-bit unsigned chunks in one vec3 slot (exact under 3D
 * perspective); vector locations split into two signed 16-bit half slots. */
bool
sgx_nir_split_flat_outputs(nir_shader *s, uint32_t mask, uint32_t scalar_mask)
{
   bool progress = false;
   unsigned next = 0;

   if (s->info.stage != MESA_SHADER_VERTEX || !mask)
      return false;
   nir_foreach_shader_out_variable(var, s)
      next = MAX2(next, var->data.driver_location +
                        glsl_count_attribute_slots(var->type, false));
   nir_foreach_shader_out_variable_safe(var, s) {
      const int n = var->data.location - VARYING_SLOT_VAR0;

      if (n < 0 || n >= SGX_FLAT_HI_SLOTS || !(mask & (1u << n)) ||
          !glsl_type_is_vector_or_scalar(var->type))
         continue;
      if (scalar_mask & (1u << n)) {
         var->type = glsl_vec_type(3);
         progress = true;
         continue;
      }
      const struct glsl_type *ft =
         glsl_vector_type(GLSL_TYPE_FLOAT, glsl_get_vector_elements(var->type));
      nir_variable *hi = nir_variable_clone(var, s);

      hi->type = ft;
      hi->data.location += SGX_FLAT_HI_SLOTS;
      hi->data.driver_location = next++;
      nir_shader_add_variable(s, hi);
      var->type = ft;
      progress = true;
   }
   if (!progress)
      return false;
   nir_foreach_function_impl(impl, s) {
      nir_builder b = nir_builder_create(impl);

      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);

            if (in->intrinsic != nir_intrinsic_store_output)
               continue;
            nir_io_semantics sem = nir_intrinsic_io_semantics(in);
            const int n = (int)sem.location - VARYING_SLOT_VAR0;

            if (n < 0 || n >= SGX_FLAT_HI_SLOTS || !(mask & (1u << n)))
               continue;
            if (scalar_mask & (1u << n)) {
               const unsigned comp = nir_intrinsic_component(in);
               const unsigned wmask = nir_intrinsic_write_mask(in);

               if (comp == 0 && (wmask & 1)) {
                  nir_def *v = nir_channel(&b, in->src[0].ssa, 0);

                  b.cursor = nir_before_instr(instr);
                  nir_def *c0 = nir_u2f32(&b, nir_iand_imm(&b, v, 0x7ff));
                  nir_def *c1 = nir_u2f32(&b, nir_iand_imm(&b, nir_ushr_imm(&b, v, 11), 0x7ff));
                  nir_def *c2 = nir_u2f32(&b, nir_ushr_imm(&b, v, 22));
                  nir_store_output(&b, nir_vec3(&b, c0, c1, c2), in->src[1].ssa,
                                   .base = nir_intrinsic_base(in),
                                   .component = 0,
                                   .write_mask = 0x7,
                                   .src_type = nir_type_float32, .io_semantics = sem);
               }
               if (s->xfb_info) {
                  sem.no_varying = 1;
                  nir_intrinsic_set_io_semantics(in, sem);
               } else {
                  nir_instr_remove(instr);
               }
               continue;
            }
            nir_variable *hi = NULL;

            nir_foreach_shader_out_variable(v, s)
               if (v->data.location == (int)sem.location + SGX_FLAT_HI_SLOTS)
                  hi = v;
            if (!hi)
               continue;
            nir_def *v = in->src[0].ssa;

            b.cursor = nir_before_instr(instr);
            nir_store_output(&b, nir_i2f32(&b, nir_ishr_imm(&b, nir_ishl_imm(&b, v, 16), 16)),
                             in->src[1].ssa,
                             .base = nir_intrinsic_base(in),
                             .component = nir_intrinsic_component(in),
                             .write_mask = nir_intrinsic_write_mask(in),
                             .src_type = nir_type_float32, .io_semantics = sem);
            sem.location += SGX_FLAT_HI_SLOTS;
            nir_store_output(&b, nir_i2f32(&b, nir_ishr_imm(&b, v, 16)), in->src[1].ssa,
                             .base = hi->data.driver_location,
                             .component = nir_intrinsic_component(in),
                             .write_mask = nir_intrinsic_write_mask(in),
                             .src_type = nir_type_float32, .io_semantics = sem);
            if (s->xfb_info) {
               /* the raw words stay for transform feedback alone */
               sem.location -= SGX_FLAT_HI_SLOTS;
               sem.no_varying = 1;
               nir_intrinsic_set_io_semantics(in, sem);
            } else {
               nir_instr_remove(instr);
            }
         }
      }
      nir_progress(true, impl, nir_metadata_control_flow);
   }
   return true;
}

/*
 * The provoking vertex's flat values (key vs.flat_prim).  No issue, VDM or
 * MTE flat setting makes a texture coordinate set flat (the Vita emulator
 * docs/sgx/tsp.md), so every vertex of a primitive stores the flat outputs
 * of its last vertex, and the split halves, the same at the three, iterate
 * exactly.  The program runs a second time for those outputs alone, with
 * that vertex's gl_VertexID; the first run loses its flat halves (a
 * transform feedback variant keeps the raw words it captures).  IR0 is the
 * vertex's place in a non-indexed list: the last vertex of its line is
 * k | 1, of its triangle 3 floor(k / 3) + 2.  The second run's
 * per-vertex attributes are that vertex's too, loaded by the program from
 * the streams the PDS fetches (load_per_vertex_input: four words at a
 * stream's base + vertex x stride, SGX_SA_ATTRIB), one load an attribute;
 * per-instance attributes stay as fetched.
 *
 * An indexed draw (key vs.flat_index) lists its corners in order instead
 * (psp2sgx_draw.c), so IR0 is the place in its indices and no vertex is
 * shared: both runs read their vertex's index (SGX_INDEX_STREAM), the
 * first at the vertex's own place, and both load their per-vertex
 * attributes, which the PDS cannot fetch by a loaded index.  gl_VertexID
 * is the index (+ the bias, load_first_vertex).  When the flat values
 * read nothing per vertex, the three vertices agree already: no second
 * run, and the variant draws as any other.
 */
static bool
flat_half_store(nir_intrinsic_instr *in, uint32_t mask)
{
   if (in->intrinsic != nir_intrinsic_store_output)
      return false;
   const nir_io_semantics sem = nir_intrinsic_io_semantics(in);
   int n = (int)sem.location - VARYING_SLOT_VAR0;

   if (sem.no_varying)
      return false;
   if (n >= SGX_FLAT_HI_SLOTS)
      n -= SGX_FLAT_HI_SLOTS;
   return n >= 0 && n < SGX_FLAT_HI_SLOTS && (mask & (1u << n));
}

/* k / 3 = 21845 (k >> 16) + ((k >> 16) + (k & 0xffff)) / 3, the last part
 * as x * 43691 >> 17, exact for x < 98304: k below 2^22, the index list's
 * count */
static nir_def *
last_vertex(nir_builder *b, nir_def *k, unsigned prim)
{
   if (prim == SGX_FLAT_LINES)
      return nir_ior_imm(b, k, 1);
   nir_def *h = nir_ushr_imm(b, k, 16);
   nir_def *x = nir_iadd(b, h, nir_iand_imm(b, k, 0xffff));
   nir_def *t = nir_iadd(b, nir_imul_imm(b, h, 21845),
                         nir_ushr_imm(b, nir_imul_imm(b, x, 43691), 17));

   return nir_iadd_imm(b, nir_imul_imm(b, t, 3), 2);
}

static nir_def *half_to_float(nir_builder *b, nir_def *h);

/* An attribute of 8- or 16-bit channels from its fetched words: each channel shifted out
 * (extended by its sign when signed) as an integer, or converted to a float (normalized as
 * ES 3.0 2.9.1 says, a 16-bit float's bits widened); the missing ones (0, 0, 1) */
static nir_def *
unpack_small_attrib(nir_builder *b, nir_intrinsic_instr *in, unsigned loc, unsigned bits,
                    bool sgn, bool to_float, bool norm, bool half, bool bgra, unsigned channels)
{
   const unsigned words = DIV_ROUND_UP(channels * bits, 32);
   nir_def *w = nir_load_input(b, words, 32, nir_imm_int(b, 0), .base = loc, .component = 0,
                               .dest_type = nir_type_uint32,
                               .io_semantics = nir_intrinsic_io_semantics(in));
   nir_def *c[4];

   for (unsigned i = 0; i < 4; i++) {
      if (i >= channels) {
         c[i] = to_float || half ? nir_imm_float(b, i == 3 ? 1.0f : 0.0f) :
                                   nir_imm_int(b, i == 3 ? 1 : 0);
         continue;
      }
      const unsigned at = i * bits % 32;
      nir_def *f = nir_ishl_imm(b, nir_channel(b, w, i * bits / 32), 32 - at - bits);

      f = sgn && !half ? nir_ishr_imm(b, f, 32 - bits) : nir_ushr_imm(b, f, 32 - bits);
      if (half) {
         f = half_to_float(b, f);
      } else if (to_float) {
         f = sgn ? nir_i2f32(b, f) : nir_u2f32(b, f);
         if (norm)
            f = nir_fmul_imm(b, f, 1.0 / ((1u << (bits - sgn)) - 1));
         if (norm && sgn)
            f = nir_fmax(b, f, nir_imm_float(b, -1.0f));
      }
      c[i] = f;
   }
   if (bgra) {
      nir_def *t = c[0];

      c[0] = c[2];
      c[2] = t;
   }
   return nir_vec(b, c, 4);
}

/* The 2_10_10_10 attributes (no vertex fetch converts them, nor u_vbuf): the word
 * as it is (attrib_components 1), its fields taken apart, converted as ES 3.0 says
 * (2.9.1: a signed normalized field c of b bits is max(c / (2^(b-1) - 1), -1)).
 * Attributes of 8- and 16-bit channels likewise from their words (unpack_small_attrib) */
void
sgx_nir_unpack_attribs(nir_shader *s, const struct sgx_key *key)
{
   const uint16_t ints = key->vs.attrib_int8 | key->vs.attrib_int16;
   const uint16_t packed = key->vs.attrib_1010102 | ints;
   nir_function_impl *impl;

   if (s->info.stage != MESA_SHADER_VERTEX || !packed)
      return;
   impl = nir_shader_get_entrypoint(s);
   nir_builder b = nir_builder_create(impl);
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);

         if (in->intrinsic != nir_intrinsic_load_input)
            continue;
         assert(nir_src_is_const(in->src[0]));
         const unsigned loc = nir_intrinsic_base(in) + nir_src_as_uint(in->src[0]);

         if (loc >= SGX_MAX_ATTRIBS || !(packed & (1u << loc)))
            continue;
         const bool sgn = key->vs.attrib_signed & (1u << loc);
         const bool norm = key->vs.attrib_norm & (1u << loc);
         nir_def *c[4], *w;

         b.cursor = nir_before_instr(instr);
         if (ints & (1u << loc)) {
            const bool is_int8 = (key->vs.attrib_int8 & (1u << loc)) != 0;
            const bool is_half = (key->vs.attrib_half & (1u << loc)) != 0;
            const bool is_flt = (key->vs.attrib_float & (1u << loc)) != 0;

            /* Leave F16, UNORM8, SNORM8, USCALED8, SSCALED8, and *16 float/norm/scaled
             * vertex attributes packed for hardware VPCK in sgx_vec.cpp load_input. */
            if (sgx_vs_hw_unpack_ok(key) && in->def.bit_size == 32 &&
                (is_half || is_flt))
               continue;
            nir_def *v = unpack_small_attrib(&b, in, loc, is_int8 ? 8 : 16, sgn,
                                             is_flt, norm, is_half,
                                             key->vs.attrib_bgra & (1u << loc),
                                             key->vs.attrib_components[loc]);

            nir_def_replace(&in->def, nir_channels(&b, v, nir_component_mask(in->num_components)
                                                          << nir_intrinsic_component(in)));
            continue;
         }
         w = nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = loc, .component = 0,
                            .dest_type = nir_type_uint32,
                            .io_semantics = nir_intrinsic_io_semantics(in));
         for (unsigned i = 0; i < 4; i++) {
            const unsigned bits = i == 3 ? 2 : 10;
            nir_def *f = nir_ishl_imm(&b, w, 32 - 10 * i - bits);

            f = sgn ? nir_i2f32(&b, nir_ishr_imm(&b, f, 32 - bits)) :
                      nir_u2f32(&b, nir_ushr_imm(&b, f, 32 - bits));
            const unsigned denom = (1u << (bits - sgn)) - 1;
            if (norm && denom > 1)
               f = nir_fmul_imm(&b, f, 1.0 / denom);
            if (norm && sgn)
               f = nir_fmax(&b, f, nir_imm_float(&b, -1.0f));
            c[i] = f;
         }
         nir_def_replace(&in->def, nir_channels(&b, nir_vec(&b, c, 4),
                                                nir_component_mask(in->num_components)
                                                << nir_intrinsic_component(in)));
      }
   }
   nir_progress(true, impl, nir_metadata_none);
}

/* An equality with a constant infinity, compared as words: VTST tests a float comparison
 * on a - b, and inf - inf is a NaN, so GLSL's isinf (|x| == inf) was never true (Skia's
 * stroke tessellation marks a conic with an infinite w: Chromium drew no canvas arcs). An
 * infinity has one encoding and |x| is x with bit 31 clear, so the integer test is exact */
static bool
inf_compare(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if ((alu->op != nir_op_feq && alu->op != nir_op_fneu) || alu->src[0].src.ssa->bit_size != 32)
      return false;
   for (unsigned i = 0; i < 2; i++) {
      nir_const_value *cv = nir_src_as_const_value(alu->src[i].src);
      bool inf = cv != NULL;

      for (unsigned c = 0; inf && c < alu->def.num_components; c++)
         inf = isinf(nir_const_value_as_float(cv[alu->src[i].swizzle[c]], 32));
      if (!inf)
         continue;
      b->cursor = nir_before_instr(&alu->instr);
      nir_def *k = nir_ssa_for_alu_src(b, alu, i);
      nir_def *y = alu->src[1 - i].src.ssa;
      nir_alu_instr *abs = nir_def_instr_type(y) == nir_instr_type_alu ? nir_def_as_alu(y) : NULL;
      nir_def *x;

      if (abs && abs->op == nir_op_fabs) {
         unsigned swz[NIR_MAX_VEC_COMPONENTS];

         for (unsigned c = 0; c < alu->def.num_components; c++)
            swz[c] = alu->src[1 - i].swizzle[c];
         x = nir_iand_imm(b, nir_swizzle(b, nir_ssa_for_alu_src(b, abs, 0), swz,
                                         alu->def.num_components),
                          0x7fffffff);
      } else {
         x = nir_ssa_for_alu_src(b, alu, 1 - i);
      }
      nir_def_replace(&alu->def, alu->op == nir_op_feq ? nir_ieq(b, x, k) : nir_ine(b, x, k));
      return true;
   }
   return false;
}

void
sgx_nir_inf_compares(nir_shader *s)
{
   nir_shader_alu_pass(s, inf_compare, nir_metadata_control_flow, NULL);
}

/* The index at place p of the draw's indices */
nir_def *
sgx_nir_index_at(nir_builder *b, nir_def *p)
{
   const nir_io_semantics sem = { .location = VERT_ATTRIB_GENERIC0, .num_slots = 1,
                                  .no_validate = 1 };

   return nir_load_per_vertex_input(b, 1, 32, p, nir_imm_int(b, 0), .base = SGX_INDEX_STREAM,
                                    .component = 0, .io_semantics = sem);
}

/* impl's gl_VertexID (but the place k) and per-vertex attributes those of
 * vertex v: the attributes loaded whole (CSE leaves one load each);
 * unbound ones are constants, per-instance ones the same at every vertex */
void
sgx_nir_read_vertex(nir_function_impl *impl, const struct sgx_key *key, nir_def *k, nir_def *v)
{
   nir_builder b = nir_builder_create(impl);

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);

         if (in->intrinsic == nir_intrinsic_load_vertex_id_zero_base) {
            if (&in->def != k)
               nir_def_replace(&in->def, v);
         } else if (in->intrinsic == nir_intrinsic_load_input &&
                    nir_src_is_const(in->src[0])) {
            const unsigned loc = nir_intrinsic_base(in) + nir_src_as_uint(in->src[0]);

            if (loc >= SGX_MAX_ATTRIBS || !key->vs.attrib_components[loc] ||
                (key->vs.instance_attribs & (1u << loc)))
               continue;
            b.cursor = nir_before_instr(instr);
            nir_def *a = nir_load_per_vertex_input(&b, 4, 32, v, nir_imm_int(&b, 0),
                                                   .base = loc, .component = 0,
                                                   .io_semantics = nir_intrinsic_io_semantics(in));
            const unsigned comp = nir_intrinsic_component(in);

            nir_def_replace(&in->def,
                            nir_channels(&b, a, nir_component_mask(in->num_components) << comp));
         }
      }
   }
   nir_progress(true, impl, nir_metadata_none);
}

static bool
reads_vertex_id(nir_function_impl *impl)
{
   nir_foreach_block(block, impl)
      nir_foreach_instr(instr, block)
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_vertex_id_zero_base)
            return true;
   return false;
}

bool
sgx_nir_provoking_flat_outputs(nir_shader *s, const struct sgx_key *key)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   const uint32_t mask = key->vs.flat_mask;
   const unsigned prim = key->vs.flat_prim;
   bool any = false;

   if (s->info.stage != MESA_SHADER_VERTEX || !mask || prim == SGX_FLAT_NONE)
      return false;
   nir_foreach_block(block, impl)
      nir_foreach_instr(instr, block)
         if (instr->type == nir_instr_type_intrinsic &&
             flat_half_store(nir_instr_as_intrinsic(instr), mask))
            any = true;
   if (!any)
      return false;

   /* the second run: the flat halves alone, at the last vertex */
   nir_function *fn = nir_function_create(s, "sgx_provoking");
   nir_function_impl *copy = nir_function_impl_clone(s, impl);

   nir_function_set_impl(fn, copy);
   nir_builder b = nir_builder_create(copy);

   nir_foreach_block(block, copy) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_store_output &&
             !flat_half_store(nir_instr_as_intrinsic(instr), mask))
            nir_instr_remove(instr);
      }
   }
   /* the last vertex (its index), once, ahead of every use */
   b.cursor = nir_before_impl(copy);
   nir_def *k = nir_load_vertex_id_zero_base(&b);
   nir_def *last = last_vertex(&b, k, prim);

   /* a geometry variant's flat_index is its input primitives' (IR0 a vertex of the list
    * it draws) */
   if (key->vs.flat_index && !key->vs.gs_id)
      last = sgx_nir_index_at(&b, last);
   sgx_nir_read_vertex(copy, key, k, last);
   /* left with the flat values' slice: a place read means a vertex read */
   NIR_PASS(_, s, nir_opt_dce);
   if (!reads_vertex_id(copy)) {
      nir_remove_non_entrypoints(s);
      return false;
   }
   if (key->vs.flat_index && !key->vs.gs_id) {
      /* the first run's vertex: the index at its own place */
      b = nir_builder_at(nir_before_impl(impl));
      nir_def *k0 = nir_load_vertex_id_zero_base(&b);

      sgx_nir_read_vertex(impl, key, k0, sgx_nir_index_at(&b, k0));
   }
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             flat_half_store(nir_instr_as_intrinsic(instr), mask))
            nir_instr_remove(instr);
      }
   }
   /* the second run first: its values are dead before the first run's
    * peak, which transform feedback's addresses and raw words raise (after
    * it, a random transform feedback program of dEQP's needed 19 quads) */
   b = nir_builder_at(nir_before_impl(impl));
   nir_inline_function_impl(&b, copy, NULL, NULL);
   /* the inlined defs keep the copy's numbers, which the entry's already
    * use: DCE's live sets are by number (validation: "ssa_defs_found") */
   nir_index_ssa_defs(impl);
   nir_progress(true, impl, nir_metadata_none);
   nir_remove_non_entrypoints(s);
   NIR_PASS(_, s, nir_opt_copy_prop);
   NIR_PASS(_, s, nir_opt_cse);
   NIR_PASS(_, s, nir_opt_dce);
   NIR_PASS(_, s, nir_opt_dead_cf);
   NIR_PASS(_, s, nir_remove_dead_variables, nir_var_function_temp, NULL);
   return true;
}

/* impl's memory writes and atomics each in an if on cond, a value that dominates them: a
 * merged variant's runs of a program that the API counts exactly. An atomic's result is
 * undefined where cond does not hold */
void
sgx_nir_writes_if(nir_function_impl *impl, nir_def *cond)
{
   struct util_dynarray list;

   util_dynarray_init(&list, NULL);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_intrinsic_writes_external_memory(nir_instr_as_intrinsic(instr)))
            util_dynarray_append_typed(&list, nir_intrinsic_instr *, nir_instr_as_intrinsic(instr));
      }
   }
   util_dynarray_foreach(&list, nir_intrinsic_instr *, p) {
      nir_intrinsic_instr *in = *p;
      nir_builder b = nir_builder_at(nir_before_instr(&in->instr));

      nir_push_if(&b, cond);
      nir_instr_remove(&in->instr);
      nir_builder_instr_insert(&b, &in->instr);
      nir_pop_if(&b, NULL);
      if (nir_intrinsic_infos[in->intrinsic].has_dest) {
         nir_def *phi = nir_if_phi(&b, &in->def,
                                   nir_undef(&b, in->def.num_components, in->def.bit_size));

         /* every use but the phi's own source */
         nir_foreach_use_including_if_safe(src, &in->def)
            if (nir_src_is_if(src) || nir_src_use_instr(src) != nir_def_instr(phi))
               nir_src_rewrite(src, phi);
      }
   }
   util_dynarray_fini(&list);
}

/* An indexed draw's transform feedback variant (keys vs.xfb and vs.flat_index): the draw
 * lists its corners in order, so IR0 is the place each stores at, and the program reads
 * its vertex's index and attributes as an indexed flat variant's first run does */
void
sgx_nir_listed_vertex(nir_shader *s, const struct sgx_key *key)
{
   if (s->info.stage != MESA_SHADER_VERTEX || !key->vs.xfb || !key->vs.flat_index ||
       key->vs.gs_id || key->vs.tcs_id || key->vs.tes)
      return;
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *k = nir_load_vertex_id_zero_base(&b);

   sgx_nir_read_vertex(impl, key, k, sgx_nir_index_at(&b, k));
}

/* The view's base level size as integers, comps components (txs) */
static nir_def *
base_size(nir_builder *b, nir_tex_instr *tex, unsigned comps)
{
   nir_tex_instr *q = nir_tex_instr_create(b->shader, 1);

   q->op = nir_texop_txs;
   q->sampler_dim = tex->sampler_dim;
   q->is_array = tex->is_array;
   q->dest_type = nir_type_int32;
   q->texture_index = tex->texture_index;
   q->sampler_index = tex->sampler_index;
   q->src[0] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(b, 0));
   nir_def_init(&q->instr, &q->def, nir_tex_instr_dest_size(q), 32);
   nir_builder_instr_insert(b, &q->instr);
   return nir_trim_vector(b, &q->def, comps);
}

/*
 * textureGrad as textureLod: the LOD from the gradients, log2 of their
 * largest component in texels of the base level (as lower_tex3d), at least
 * 0 (every LOD up to 0 magnifies, ES 3.0 3.8.11).  For a read whose offset
 * needs the level, and in a vertex program, whose SMP names its level.
 */
static void
grad_to_lod(nir_builder *b, nir_tex_instr *tex, unsigned n)
{
   const int xi = nir_tex_instr_src_index(tex, nir_tex_src_ddx);
   const int yi = nir_tex_instr_src_index(tex, nir_tex_src_ddy);
   nir_def *size = nir_i2f32(b, base_size(b, tex, n));
   nir_def *dx = nir_fmul(b, nir_fabs(b, nir_trim_vector(b, tex->src[xi].src.ssa, n)), size);
   nir_def *dy = nir_fmul(b, nir_fabs(b, nir_trim_vector(b, tex->src[yi].src.ssa, n)), size);
   nir_def *rho = nir_fmax(b, nir_channel(b, dx, 0), nir_channel(b, dy, 0));

   for (unsigned c = 1; c < n; c++)
      rho = nir_fmax(b, rho, nir_fmax(b, nir_channel(b, dx, c), nir_channel(b, dy, c)));
   nir_tex_instr_remove_src(tex, nir_tex_instr_src_index(tex, nir_tex_src_ddx));
   nir_tex_instr_remove_src(tex, nir_tex_instr_src_index(tex, nir_tex_src_ddy));
   nir_tex_instr_add_src(tex, nir_tex_src_lod,
                         nir_fmax(b, nir_flog2(b, rho), nir_imm_float(b, 0.0f)));
   tex->op = nir_texop_txl;
}

/*
 * Texel offsets and texelFetch, in the coordinates: the hardware has
 * neither.  An offset moves the coordinates by offset / size at the read's
 * level: the level textureLod's LOD picks with a nearest mipmap filter,
 * ceil(lod + 0.5) - 1 (ES 3.0 3.8.11; a linear one's nearer level),
 * textureGrad's as textureLod's (grad_to_lod), the base level's for reads
 * whose level the hardware picks (exact there only).  texelFetch reads the
 * texel's centre, (i + offset + 0.5) / size, with textureLod at its level:
 * a filter returns that texel there.  An array's layer is left alone.
 */
static nir_def *tex_query(nir_builder *b, nir_tex_instr *tex, nir_texop op, unsigned comps);
static nir_def *read_lambda(nir_builder *b, nir_tex_instr *tex, nir_def *coord, nir_def *size,
                            unsigned comps, uint8_t lod, bool has_lod_bias);

static bool
lower_offset_fetch(nir_builder *b, nir_tex_instr *tex, void *data)
{
   const bool fetch = tex->op == nir_texop_txf;
   const bool grad = tex->op == nir_texop_txd && tex->sampler_dim != GLSL_SAMPLER_DIM_CUBE &&
                     (nir_tex_instr_src_index(tex, nir_tex_src_offset) >= 0 ||
                      b->shader->info.stage == MESA_SHADER_VERTEX);
   int ci = nir_tex_instr_src_index(tex, nir_tex_src_coord);

   if ((!fetch && !grad && nir_tex_instr_src_index(tex, nir_tex_src_offset) < 0) || ci < 0 ||
       tex->sampler_dim == GLSL_SAMPLER_DIM_BUF || tex->sampler_dim == GLSL_SAMPLER_DIM_MS ||
       tex->sampler_dim == GLSL_SAMPLER_DIM_RECT)
      return false;
   b->cursor = nir_before_instr(&tex->instr);
   const unsigned n = tex->coord_components - (tex->is_array ? 1 : 0);

   if (grad)
      grad_to_lod(b, tex, n);
   ci = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   const int oi = nir_tex_instr_src_index(tex, nir_tex_src_offset);
   const int li = nir_tex_instr_src_index(tex, nir_tex_src_lod);
   nir_def *coord = tex->src[ci].src.ssa, *level, *size, *spatial;

   if (!fetch && oi < 0)
      return true;
   if (fetch) {
      level = li >= 0 ? tex->src[li].src.ssa : nir_imm_int(b, 0);
   } else if (tex->op == nir_texop_txl) {
      nir_def *lod = tex->src[li].src.ssa;
      nir_def *near = nir_fadd_imm(b, nir_fneg(b, nir_ffloor(b, nir_fneg(b,
                                   nir_fadd_imm(b, lod, 0.5f)))), -1.0f);

      level = nir_f2i32(b, nir_fmax(b, near, nir_imm_float(b, 0.0f)));
   } else if (b->shader->info.stage == MESA_SHADER_FRAGMENT &&
              tex->sampler_dim != GLSL_SAMPLER_DIM_CUBE &&
              nir_cursor_current_block(b->cursor)->cf_node.parent->type == nir_cf_node_function) {
      nir_def *base = nir_imax(b, base_size(b, tex, n), nir_imm_int(b, 1));
      nir_def *max_lv = nir_fadd_imm(b, tex_query(b, tex, nir_texop_query_levels, 1), -1.0f);
      nir_def *lambda = read_lambda(b, tex, nir_trim_vector(b, coord, n),
                                    nir_i2f32(b, base), n, 0, false);
      nir_def *near = nir_fadd_imm(b, nir_fneg(b, nir_ffloor(b, nir_fneg(b,
                                   nir_fadd_imm(b, lambda, 0.5f)))), -1.0f);

      level = nir_f2i32(b, nir_fmin(b, nir_fmax(b, near, nir_imm_float(b, 0.0f)), max_lv));
   } else {
      level = nir_imm_int(b, 0);
   }
   size = nir_i2f32(b, nir_imax(b, nir_ishr(b, base_size(b, tex, n), level), nir_imm_int(b, 1)));
   spatial = nir_trim_vector(b, coord, n);
   if (fetch) {
      if (oi >= 0)
         spatial = nir_iadd(b, spatial, nir_trim_vector(b, tex->src[oi].src.ssa, n));
      spatial = nir_fdiv(b, nir_fadd_imm(b, nir_i2f32(b, spatial), 0.5f), size);
   } else {
      spatial = nir_fadd(b, spatial,
                         nir_fdiv(b, nir_i2f32(b, nir_trim_vector(b, tex->src[oi].src.ssa, n)),
                                  size));
   }
   if (tex->is_array) {
      nir_def *layer = nir_channel(b, coord, n);

      spatial = nir_vector_insert_imm(b, nir_pad_vector(b, spatial, n + 1),
                                      fetch ? nir_i2f32(b, layer) : layer, n);
   }
   nir_src_rewrite(&tex->src[ci].src, spatial);
   if (fetch) {
      tex->op = nir_texop_txl;
      tex->backend_flags |= SGX_TEX_FETCH;
      if (li >= 0)
         nir_src_rewrite(&tex->src[li].src, nir_i2f32(b, level));
      else
         nir_tex_instr_add_src(tex, nir_tex_src_lod, nir_imm_float(b, 0.0f));
   }
   if (oi >= 0)
      nir_tex_instr_remove_src(tex, nir_tex_instr_src_index(tex, nir_tex_src_offset));
   return true;
}

/* A terminate as a demote, in place: a kill takes effect at the program's end either way
 * (sgx_vec.cpp), and nir_lower_terminate_to_demote's halt after it is a jump the backend has
 * not (ga29: gltest fs:discard's program refused) */
static bool
terminate_as_demote(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   if (in->intrinsic == nir_intrinsic_terminate)
      in->intrinsic = nir_intrinsic_demote;
   else if (in->intrinsic == nir_intrinsic_terminate_if)
      in->intrinsic = nir_intrinsic_demote_if;
   else
      return false;
   return true;
}

/* The source of instr that picks a sampler unit, an image unit or a block, and how many
 * there are past the instruction's own base; NULL when it has none */
static nir_src *
index_src(nir_shader *s, nir_instr *instr, unsigned *count)
{
   if (instr->type == nir_instr_type_tex) {
      nir_tex_instr *tex = nir_instr_as_tex(instr);
      const int k = nir_tex_instr_src_index(tex, nir_tex_src_texture_offset);

      if (k < 0)
         return NULL;
      *count = s->info.num_textures > tex->texture_index ? s->info.num_textures - tex->texture_index
                                                         : 0;
      return &tex->src[k].src;
   }
   if (instr->type != nir_instr_type_intrinsic)
      return NULL;
   nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);

   switch (in->intrinsic) {
   case nir_intrinsic_load_ubo:
      *count = s->info.num_ubos;
      return &in->src[0];
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
   case nir_intrinsic_get_ssbo_size:
      *count = s->info.num_ssbos;
      return &in->src[0];
   case nir_intrinsic_store_ssbo:
      *count = s->info.num_ssbos;
      return &in->src[1];
   case nir_intrinsic_image_load:
   case nir_intrinsic_image_store:
   case nir_intrinsic_image_size:
   case nir_intrinsic_image_samples:
   case nir_intrinsic_image_atomic:
   case nir_intrinsic_image_atomic_swap:
      *count = s->info.num_images;
      return &in->src[0];
   default:
      return NULL;
   }
}

/*
 * An array of samplers, images or blocks indexed by a value known only at run time (ESSL
 * 3.20's dynamically uniform indices): the access once a member, each under an if on the
 * index, the results joined. The units and the blocks' words are the program's own, picked
 * when it is translated (sgx_vec.cpp); an index past the array reads zero.
 */
static bool
index_ladder(nir_builder *b, nir_instr *instr, void *data)
{
   unsigned count = 0;
   nir_src *src = index_src(b->shader, instr, &count);
   nir_def *def = nir_instr_def(instr), *r;
   nir_def *vals[32];
   nir_if *ifs[32];

   if (!src || nir_src_is_const(*src))
      return false;
   assert(count > 0 && count <= ARRAY_SIZE(vals));
   b->cursor = nir_before_instr(instr);
   nir_def *sel = src->ssa;

   /* a clone's sources have no use links until it is inserted: inserted first, then
    * changed */
   for (unsigned i = 0; i < count; i++) {
      nir_instr *c = nir_instr_clone(b->shader, instr);

      ifs[i] = nir_push_if(b, nir_ieq_imm(b, sel, i));
      nir_def *imm = c->type == nir_instr_type_tex ? NULL : nir_imm_int(b, (int)i);

      nir_builder_instr_insert(b, c);
      if (c->type == nir_instr_type_tex) {
         nir_tex_instr *tex = nir_instr_as_tex(c);
         int k;

         while ((k = nir_tex_instr_src_index(tex, nir_tex_src_texture_offset)) >= 0)
            nir_tex_instr_remove_src(tex, k);
         while ((k = nir_tex_instr_src_index(tex, nir_tex_src_sampler_offset)) >= 0)
            nir_tex_instr_remove_src(tex, k);
         tex->texture_index += i;
         tex->sampler_index += i;
      } else {
         unsigned count2;
         nir_src *cs = index_src(b->shader, c, &count2);

         nir_src_rewrite(cs, imm);
      }
      vals[i] = nir_instr_def(c);
      nir_push_else(b, NULL);
   }
   r = def ? nir_imm_zero(b, def->num_components, def->bit_size) : NULL;
   for (unsigned i = count; i-- > 0;) {
      nir_pop_if(b, ifs[i]);
      if (def)
         r = nir_if_phi(b, vals[i], r);
   }
   if (def)
      nir_def_replace(def, r);
   else
      nir_instr_remove(instr);
   return true;
}

/* interpolateAtCentroid, interpolateAtOffset and interpolateAtSample, and inputs qualified
 * `sample` (at the run's own sample): the input at the pixel's centre and its gradients
 * (the iterators give the centre, a per-sample run's too; the sample's position from
 * sgx_nir_lower_sample_vars) */
static bool
lower_interp_at(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   nir_def *v, *off, *id = NULL;

   switch (in->intrinsic) {
   case nir_intrinsic_interp_deref_at_centroid:
   case nir_intrinsic_interp_deref_at_offset:
      break;
   case nir_intrinsic_interp_deref_at_sample:
      id = in->src[1].ssa;
      break;
   case nir_intrinsic_load_deref: {
      nir_variable *var = nir_deref_instr_get_variable(nir_src_as_deref(in->src[0]));

      if (!var || var->data.mode != nir_var_shader_in || !var->data.sample ||
          glsl_get_base_type(glsl_without_array(var->type)) != GLSL_TYPE_FLOAT)
         return false;
      b->cursor = nir_before_instr(&in->instr);
      id = nir_load_sample_id(b);
      break;
   }
   default:
      return false;
   }
   b->cursor = nir_before_instr(&in->instr);
   /* for a load_deref the same load again, which this pass does not visit (it is before the
    * instruction it replaces) */
   v = nir_load_deref(b, nir_src_as_deref(in->src[0]));
   if (in->intrinsic == nir_intrinsic_interp_deref_at_centroid) {
      nir_def_replace(&in->def, v);
      return true;
   }
   off = in->intrinsic == nir_intrinsic_interp_deref_at_offset ? in->src[1].ssa :
         nir_fadd_imm(b, nir_load_sample_pos_from_id(b, 32, id), -0.5f);
   v = nir_fadd(b, v, nir_fadd(b, nir_fmul(b, nir_ddx(b, v), nir_channel(b, off, 0)),
                               nir_fmul(b, nir_ddy(b, v), nir_channel(b, off, 1))));
   nir_def_replace(&in->def, v);
   return true;
}

/*
 * gl_SampleMask (ES 3.2 14.9.3): the samples whose bit is clear are discarded. The output a
 * temporary (all ones until written), its last value tested at the program's end against
 * the sample's bit; a program writing it runs per sample (psp2sgx_program.c), where a
 * discard keeps that sample's colour (sgx_vec.cpp FragmentEnd)
 */
static bool
lower_sample_mask_out(nir_shader *s)
{
   nir_variable *var = nir_find_variable_with_location(s, nir_var_shader_out,
                                                       FRAG_RESULT_SAMPLE_MASK);

   if (!var)
      return false;
   NIR_PASS(_, s, nir_lower_returns);
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   const bool array = glsl_type_is_array(var->type);
   nir_deref_instr *d;

   var->data.mode = nir_var_shader_temp;
   d = nir_build_deref_var(&b, var);
   nir_store_deref(&b, array ? nir_build_deref_array_imm(&b, d, 0) : d, nir_imm_int(&b, -1), 1);
   b.cursor = nir_after_impl(impl);
   d = nir_build_deref_var(&b, var);
   nir_def *m = nir_load_deref(&b, array ? nir_build_deref_array_imm(&b, d, 0) : d);

   nir_demote_if(&b, nir_ieq_imm(&b, nir_iand_imm(&b, nir_ushr(&b, m, nir_load_sample_id(&b)), 1),
                                 0));
   nir_fixup_deref_modes(s);
   s->info.outputs_written &= ~BITFIELD64_BIT(FRAG_RESULT_SAMPLE_MASK);
   return nir_progress(true, impl, nir_metadata_none);
}

/* gl_FragDepth above 1 as 1: the ISP takes a program's depth below 0 as 0, not one above 1
 * (DevKit vk34: dEQP-GLES3 fbo.depth depth_write_clamp stored it, depth_test_clamp compared it) */
static bool
clamp_frag_depth(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   nir_variable *var;

   if (in->intrinsic != nir_intrinsic_store_deref)
      return false;
   var = nir_intrinsic_get_var(in, 0);
   if (!var || var->data.mode != nir_var_shader_out || var->data.location != FRAG_RESULT_DEPTH)
      return false;
   b->cursor = nir_before_instr(&in->instr);
   nir_src_rewrite(&in->src[1], nir_fmin(b, in->src[1].ssa, nir_imm_float(b, 1.0f)));
   return true;
}

/* Widen 16-bit integer division/modulo to 32-bit before nir_lower_idiv so
 * lower_ufind_msb_instr (32-bit) and nir_lower_idiv produce exact results
 * without extra 16-bit sign-extension register pressure on ivec4. */
static bool
widen_int16_div_instr(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if (alu->def.bit_size != 16)
      return false;
   bool is_unsigned = false;
   switch (alu->op) {
   case nir_op_idiv:
   case nir_op_imod:
   case nir_op_irem:
      break;
   case nir_op_udiv:
   case nir_op_umod:
      is_unsigned = true;
      break;
   default:
      return false;
   }
   b->cursor = nir_before_instr(&alu->instr);
   nir_def *a = nir_ssa_for_alu_src(b, alu, 0);
   nir_def *c = nir_ssa_for_alu_src(b, alu, 1);
   nir_def *a32 = is_unsigned ? nir_u2u32(b, a) : nir_i2i32(b, a);
   nir_def *c32 = is_unsigned ? nir_u2u32(b, c) : nir_i2i32(b, c);
   nir_def *res32 = nir_build_alu2(b, alu->op, a32, c32);
   nir_def *res16 = is_unsigned ? nir_u2u16(b, res32) : nir_i2i16(b, res32);
   nir_def_replace(&alu->def, res16);
   return true;
}

static bool
widen_int16_div(nir_shader *s)
{
   return nir_shader_alu_pass(s, widen_int16_div_instr, nir_metadata_control_flow, NULL);
}

enum {
   SGX_NIR_HAS_HALF_PACK = 1u << 0,
   SGX_NIR_HAS_INTERP_AT = 1u << 1,
   SGX_NIR_HAS_TEX       = 1u << 2,
   SGX_NIR_HAS_TRIG      = 1u << 3,
   SGX_NIR_HAS_FREXP     = 1u << 4,
   SGX_NIR_HAS_FLRP      = 1u << 5,
   SGX_NIR_HAS_IDIV      = 1u << 6,
   SGX_NIR_HAS_INT16_DIV = 1u << 7,
   SGX_NIR_HAS_UFIND_MSB = 1u << 8,
};

static uint32_t
scan_nir_features(const nir_shader *s)
{
   uint32_t f = 0;

   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_tex) {
               f |= SGX_NIR_HAS_TEX;
            } else if (instr->type == nir_instr_type_alu) {
               const nir_alu_instr *alu = nir_instr_as_alu(instr);

               switch (alu->op) {
               case nir_op_pack_half_2x16:
               case nir_op_unpack_half_2x16:
               case nir_op_fquantize2f16:
                  f |= SGX_NIR_HAS_HALF_PACK;
                  break;
               case nir_op_fsin:
               case nir_op_fcos:
                  f |= SGX_NIR_HAS_TRIG;
                  break;
               case nir_op_frexp_sig:
               case nir_op_frexp_exp:
                  f |= SGX_NIR_HAS_FREXP;
                  break;
               case nir_op_flrp:
                  f |= SGX_NIR_HAS_FLRP;
                  break;
               case nir_op_idiv:
               case nir_op_imod:
               case nir_op_irem:
               case nir_op_udiv:
               case nir_op_umod:
                  f |= SGX_NIR_HAS_IDIV;
                  if (alu->def.bit_size == 16)
                     f |= SGX_NIR_HAS_INT16_DIV;
                  break;
               case nir_op_ufind_msb:
                  f |= SGX_NIR_HAS_UFIND_MSB;
                  break;
               default:
                  break;
               }
            } else if (instr->type == nir_instr_type_intrinsic) {
               const nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);

               switch (in->intrinsic) {
               case nir_intrinsic_interp_deref_at_centroid:
               case nir_intrinsic_interp_deref_at_offset:
               case nir_intrinsic_interp_deref_at_sample:
                  f |= SGX_NIR_HAS_INTERP_AT;
                  break;
               case nir_intrinsic_load_deref: {
                  const nir_variable *var =
                     nir_deref_instr_get_variable(nir_src_as_deref(in->src[0]));
                  if (var && var->data.mode == nir_var_shader_in && var->data.sample)
                     f |= SGX_NIR_HAS_INTERP_AT;
                  break;
               }
               default:
                  break;
               }
            }
         }
      }
   }
   return f;
}

/* Check whether an intrinsic is pure/read-only (safe to hoist independent
 * texture fetches across within the same basic block). */
static bool
is_pure_read_intrinsic(const nir_intrinsic_instr *in)
{
   switch (in->intrinsic) {
   case nir_intrinsic_load_input:
   case nir_intrinsic_load_interpolated_input:
   case nir_intrinsic_load_uniform:
   case nir_intrinsic_load_ubo:
   case nir_intrinsic_load_constant:
   case nir_intrinsic_load_push_constant:
   case nir_intrinsic_load_barycentric_pixel:
   case nir_intrinsic_load_barycentric_centroid:
   case nir_intrinsic_load_barycentric_sample:
   case nir_intrinsic_load_barycentric_at_offset:
   case nir_intrinsic_load_barycentric_at_sample:
   case nir_intrinsic_load_frag_coord:
   case nir_intrinsic_load_front_face:
   case nir_intrinsic_load_point_coord:
   case nir_intrinsic_load_instance_id:
   case nir_intrinsic_load_vertex_id:
   case nir_intrinsic_load_sample_id:
   case nir_intrinsic_load_sample_pos:
   case nir_intrinsic_load_sample_mask_in:
      return true;
   default:
      return false;
   }
}

static bool
is_batchable_tex(const nir_tex_instr *tex)
{
   return tex->op == nir_texop_tex &&
          (tex->sampler_dim == GLSL_SAMPLER_DIM_2D ||
           tex->sampler_dim == GLSL_SAMPLER_DIM_EXTERNAL ||
           tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE) &&
          !tex->is_array && !tex->is_shadow && tex->num_srcs > 0;
}

static bool
def_before_anchor(const nir_def *def, const nir_block *block, unsigned anchor_idx)
{
   const nir_instr *di = nir_def_instr(def);
   return di->block != block || di->index < anchor_idx;
}

/* Batch up to 4 independent plain 2D texture reads within the same basic block
 * so the backend issues their SMP2D instructions back-to-back under a single
 * WDF instead of stalling on each texture read serially. */
static bool
batch_independent_tex(nir_shader *s)
{
   if (s->info.stage != MESA_SHADER_FRAGMENT)
      return false;
   bool progress = false;
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   if (!impl)
      return false;

   nir_foreach_block(block, impl) {
      /* Do not hoist/batch 4 texel fetches inside a cold dont_flatten branch
       * (e.g. the 1-texel NPOT seam fallback): keeping 4 vec4 results live at
       * once inflates whole-shader num_temps and cuts occupancy on the hot path. */
      if (block->cf_node.parent &&
          block->cf_node.parent->type == nir_cf_node_if &&
          nir_cf_node_as_if(block->cf_node.parent)->control ==
             nir_selection_control_dont_flatten)
         continue;
      unsigned idx = 1;
      nir_foreach_instr(instr, block)
         instr->index = idx++;

      nir_instr *cur = nir_block_first_instr(block);
      while (cur) {
         if (cur->type != nir_instr_type_tex || !is_batchable_tex(nir_instr_as_tex(cur))) {
            cur = nir_instr_next(cur);
            continue;
         }
         nir_instr *anchor = cur;
         const unsigned anchor_idx = anchor->index;
         nir_instr *last_batched = anchor;
         unsigned batched = 1;

         nir_instr *scan = nir_instr_next(anchor);
         unsigned non_tex_dist = 0;
         while (scan && batched < 4) {
            nir_instr *next = nir_instr_next(scan);
            if (scan->type == nir_instr_type_call || scan->type == nir_instr_type_jump ||
                scan->type == nir_instr_type_phi)
               break;
            if (scan->type == nir_instr_type_intrinsic &&
                !is_pure_read_intrinsic(nir_instr_as_intrinsic(scan)))
               break;
            if (scan->type != nir_instr_type_tex) {
               if (++non_tex_dist > 24)
                  break;
               scan = next;
               continue;
            }
            if (scan->type == nir_instr_type_tex) {
               nir_tex_instr *cand = nir_instr_as_tex(scan);
               if (!is_batchable_tex(cand))
                  break;
               bool ok = true;
               nir_instr *coord_moves[4];
               unsigned num_coord_moves = 0;
               for (unsigned si = 0; si < cand->num_srcs && ok; si++) {
                  nir_def *sd = cand->src[si].src.ssa;
                  if (def_before_anchor(sd, block, anchor_idx))
                     continue;
                  nir_instr *sdi = nir_def_instr(sd);
                  if (sdi->block == block && sdi->type == nir_instr_type_alu &&
                      num_coord_moves < 4) {
                     nir_alu_instr *ca = nir_instr_as_alu(sdi);
                     if (ca->op == nir_op_vec2 || ca->op == nir_op_vec3 ||
                         ca->op == nir_op_vec4 || ca->op == nir_op_mov) {
                        bool ca_ok = true;
                        for (unsigned k = 0; k < nir_op_infos[ca->op].num_inputs; k++) {
                           if (!def_before_anchor(ca->src[k].src.ssa, block, anchor_idx)) {
                              ca_ok = false;
                              break;
                           }
                        }
                        if (ca_ok) {
                           bool dup = false;
                           for (unsigned m = 0; m < num_coord_moves; m++)
                              dup |= (coord_moves[m] == sdi);
                           if (!dup)
                              coord_moves[num_coord_moves++] = sdi;
                           continue;
                        }
                     }
                  }
                  ok = false;
               }
               if (!ok)
                  break;
               if (scan != nir_instr_next(last_batched)) {
                  for (unsigned m = 0; m < num_coord_moves; m++) {
                     nir_instr_move(nir_before_instr(anchor), coord_moves[m]);
                     coord_moves[m]->index = anchor_idx - 1;
                  }
                  nir_instr_move(nir_after_instr(last_batched), scan);
                  progress = true;
               }
               last_batched = scan;
               batched++;
            }
            scan = next;
         }
         cur = nir_instr_next(last_batched);
      }
   }
   if (progress)
      nir_progress(true, impl, nir_metadata_control_flow);
   return progress;
}

static bool
is_dynamic_load_uniform(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   const nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
   return in->intrinsic == nir_intrinsic_load_uniform && !nir_src_is_const(in->src[0]);
}

static bool
is_uniform_addr_alu(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_alu)
      return false;
   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->def.bit_size != 32 || alu->def.num_components != 1)
      return false;
   switch (alu->op) {
   case nir_op_iadd:
   case nir_op_isub:
   case nir_op_imul:
   case nir_op_ishl:
   case nir_op_ishr:
   case nir_op_ushr:
   case nir_op_iand:
   case nir_op_ior:
   case nir_op_mov:
      return true;
   default:
      return false;
   }
}

static nir_def *
uniform_idx_root(nir_def *d)
{
   nir_instr *di = nir_def_instr(d);
   if (di->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(di);
      if (alu->op == nir_op_iadd || alu->op == nir_op_isub) {
         if (nir_src_is_const(alu->src[1].src))
            return alu->src[0].src.ssa;
         if (alu->op == nir_op_iadd && nir_src_is_const(alu->src[0].src))
            return alu->src[1].src.ssa;
      }
   }
   return d;
}

/* Sink groups of up to 4 consecutive dynamic load_uniforms sharing an index
 * root right before their earliest consumer in the same block, keeping their
 * Lda32s back-to-back under one WDF while cutting live register pressure. */
static bool
sink_dynamic_uniform_loads(nir_shader *s)
{
   bool progress = false;
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   if (!impl)
      return false;

   struct uload_group {
      nir_instr *loads[4];
      unsigned n;
      nir_instr *target;
   };

   nir_foreach_block(block, impl) {
      unsigned idx = 1;
      unsigned dyn_count = 0;
      nir_foreach_instr(instr, block) {
         instr->index = idx++;
         if (is_dynamic_load_uniform(instr))
            dyn_count++;
      }
      if (dyn_count <= 4)
         continue;

      struct uload_group *groups = calloc(dyn_count, sizeof(*groups));
      if (!groups)
         return progress;
      unsigned ngroups = 0;

      nir_instr *cur = nir_block_first_instr(block);
      while (cur) {
         if (!is_dynamic_load_uniform(cur)) {
            cur = nir_instr_next(cur);
            continue;
         }
         nir_intrinsic_instr *first = nir_instr_as_intrinsic(cur);
         nir_def *root = uniform_idx_root(first->src[0].ssa);
         const unsigned first_base = nir_intrinsic_base(first);
         const unsigned first_range = nir_intrinsic_range(first);
         struct uload_group g = { .n = 0, .target = NULL };
         g.loads[g.n++] = cur;

         nir_instr *scan = nir_instr_next(cur);
         while (scan && g.n < 4) {
            if (is_uniform_addr_alu(scan)) {
               scan = nir_instr_next(scan);
               continue;
            }
            if (!is_dynamic_load_uniform(scan))
               break;
            nir_intrinsic_instr *li = nir_instr_as_intrinsic(scan);
            if (nir_intrinsic_base(li) != first_base ||
                nir_intrinsic_range(li) != first_range ||
                uniform_idx_root(li->src[0].ssa) != root)
               break;
            g.loads[g.n++] = scan;
            scan = nir_instr_next(scan);
         }

         const unsigned last_idx = g.loads[g.n - 1]->index;
         unsigned min_use_idx = UINT32_MAX;
         nir_instr *target = NULL;
         bool ok = true;
         for (unsigned k = 0; k < g.n && ok; k++) {
            nir_intrinsic_instr *li = nir_instr_as_intrinsic(g.loads[k]);
            nir_foreach_use_including_if(u, &li->def) {
               if (nir_src_is_if(u)) {
                  ok = false;
                  break;
               }
               nir_instr *ui = nir_src_use_instr(u);
               if (ui->block != block)
                  continue;
               if (ui->type == nir_instr_type_phi) {
                  ok = false;
                  break;
               }
               if (ui->index < min_use_idx) {
                  min_use_idx = ui->index;
                  target = ui;
               }
            }
         }
         if (ok && target && min_use_idx > last_idx + 1) {
            for (unsigned k = 0; k < g.n; k++) {
               if (target == g.loads[k]) {
                  ok = false;
                  break;
               }
            }
            if (ok) {
               g.target = target;
               groups[ngroups++] = g;
            }
         }
         cur = nir_instr_next(g.loads[g.n - 1]);
      }

      for (unsigned gi = 0; gi < ngroups; gi++) {
         struct uload_group *g = &groups[gi];
         for (unsigned k = 0; k < g->n; k++)
            nir_instr_move(nir_before_instr(g->target), g->loads[k]);
         progress = true;
      }
      free(groups);
   }
   if (progress)
      nir_progress(true, impl, nir_metadata_control_flow);
   return progress;
}

/* Vectorize 16-bit vec2/3/4(f2f16*(base.c0), f2f16*(base.c1), ...) into a
 * single multi-component f2f16* on base so the backend emits one PackF16
 * (or zero ops for an already-F16 PDS texel) instead of per-component scalar
 * F32->F16->F32->F16 round-trips. */
static bool
vectorize_f2f16_vec_instr(nir_builder *b, nir_alu_instr *alu, void *data)
{
   (void)data;
   if (alu->def.bit_size != 16)
      return false;
   if (alu->op != nir_op_vec2 && alu->op != nir_op_vec3 && alu->op != nir_op_vec4)
      return false;

   const unsigned n = alu->def.num_components;
   nir_op fop = nir_num_opcodes;
   nir_def *base = NULL;
   unsigned fp_ctrl = 0;
   unsigned count = 0;
   uint8_t base_swz[4] = { 0, 0, 0, 0 };
   int8_t lane_pos[4] = { -1, -1, -1, -1 };

   for (unsigned i = 0; i < n; i++) {
      nir_instr *si = nir_def_instr(alu->src[i].src.ssa);
      if (si->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *sa = nir_instr_as_alu(si);
      if (sa->def.num_components != 1)
         continue;
      if (sa->op != nir_op_f2f16 && sa->op != nir_op_f2f16_rtne &&
          sa->op != nir_op_f2f16_rtz)
         continue;
      if (sa->src[0].src.ssa->bit_size != 32)
         continue;
      nir_def *src_def = sa->src[0].src.ssa;
      uint8_t src_ch = sa->src[0].swizzle[alu->src[i].swizzle[0]];
      if (!base) {
         base = src_def;
         fop = sa->op;
         fp_ctrl = sa->fp_math_ctrl;
      } else if (src_def != base || sa->op != fop || sa->fp_math_ctrl != fp_ctrl) {
         continue;
      }
      lane_pos[i] = (int8_t)count;
      base_swz[count++] = src_ch;
   }
   if (count < 2)
      return false;

   b->cursor = nir_before_instr(&alu->instr);
   nir_alu_instr *vec_f = nir_alu_instr_create(b->shader, fop);
   vec_f->fp_math_ctrl = fp_ctrl;
   nir_def_init(&vec_f->instr, &vec_f->def, count, 16);
   vec_f->src[0].src = nir_src_for_ssa(base);
   for (unsigned c = 0; c < count; c++)
      vec_f->src[0].swizzle[c] = base_swz[c];
   nir_builder_instr_insert(b, &vec_f->instr);

   if (count == n) {
      nir_def_rewrite_uses(&alu->def, &vec_f->def);
      nir_instr_remove(&alu->instr);
      return true;
   }
   for (unsigned i = 0; i < n; i++) {
      if (lane_pos[i] >= 0) {
         nir_src_rewrite(&alu->src[i].src, &vec_f->def);
         alu->src[i].swizzle[0] = (uint8_t)lane_pos[i];
      }
   }
   return true;
}

static bool
vectorize_f2f16_vec(nir_shader *s)
{
   return nir_shader_alu_pass(s, vectorize_f2f16_vec_instr, nir_metadata_control_flow, NULL);
}

static bool
is_exact_f16_bits(uint32_t u)
{
   float f;
   memcpy(&f, &u, sizeof(f));
   uint16_t h = _mesa_float_to_half(f);
   float back = _mesa_half_to_float(h);
   uint32_t bu;
   memcpy(&bu, &back, sizeof(bu));
   return bu == u;
}

static bool
is_narrowable_f16_comp(nir_def *d, unsigned comp, const bool *cand_phi, unsigned depth)
{
   if (depth > 4)
      return false;
   nir_instr *in = nir_def_instr(d);
   switch (in->type) {
   case nir_instr_type_undef:
      return true;
   case nir_instr_type_load_const: {
      nir_load_const_instr *lc = nir_instr_as_load_const(in);
      return comp < lc->def.num_components && is_exact_f16_bits(lc->value[comp].u32);
   }
   case nir_instr_type_phi:
      return cand_phi[d->index];
   case nir_instr_type_alu: {
      nir_alu_instr *alu = nir_instr_as_alu(in);
      if (alu->op == nir_op_f2f32)
         return alu->src[0].src.ssa->bit_size == 16;
      if (alu->op == nir_op_mov)
         return is_narrowable_f16_comp(alu->src[0].src.ssa, alu->src[0].swizzle[comp],
                                       cand_phi, depth + 1);
      if (alu->op == nir_op_vec2 || alu->op == nir_op_vec3 || alu->op == nir_op_vec4)
         return comp < alu->def.num_components &&
                is_narrowable_f16_comp(alu->src[comp].src.ssa, alu->src[comp].swizzle[0],
                                       cand_phi, depth + 1);
      return false;
   }
   default:
      return false;
   }
}

static nir_def *
extract_narrowed_f16_comp(nir_builder *b, nir_def *d, unsigned comp, const bool *cand_phi)
{
   nir_instr *in = nir_def_instr(d);
   switch (in->type) {
   case nir_instr_type_undef:
      return nir_undef(b, 1, 16);
   case nir_instr_type_load_const: {
      nir_load_const_instr *lc = nir_instr_as_load_const(in);
      float f;
      memcpy(&f, &lc->value[comp].u32, sizeof(f));
      return nir_imm_intN_t(b, _mesa_float_to_half(f), 16);
   }
   case nir_instr_type_phi:
      assert(cand_phi[d->index]);
      return nir_channel(b, d, comp);
   case nir_instr_type_alu: {
      nir_alu_instr *alu = nir_instr_as_alu(in);
      if (alu->op == nir_op_f2f32)
         return nir_channel(b, alu->src[0].src.ssa, alu->src[0].swizzle[comp]);
      if (alu->op == nir_op_mov)
         return extract_narrowed_f16_comp(b, alu->src[0].src.ssa,
                                          alu->src[0].swizzle[comp], cand_phi);
      if (alu->op == nir_op_vec2 || alu->op == nir_op_vec3 || alu->op == nir_op_vec4)
         return extract_narrowed_f16_comp(b, alu->src[comp].src.ssa,
                                          alu->src[comp].swizzle[0], cand_phi);
      UNREACHABLE("unexpected alu in narrow_f16_phis");
   }
   default:
      UNREACHABLE("unexpected instr in narrow_f16_phis");
   }
}

/* Narrow 32-bit phis whose every incoming lane is f2f32(16-bit) or an exact-FP16
 * constant (e.g. 0.0 / 1.0) and that feed at least one f2f16 consumer (directly or
 * through a chain of narrowed phis), eliminating per-branch F16<->F32 round-trips. */
static bool
narrow_f16_phis(nir_shader *s)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   nir_index_ssa_defs(impl);
   const unsigned n_defs = impl->ssa_alloc;
   if (n_defs == 0)
      return false;

   bool *cand = calloc(n_defs, sizeof(bool));
   bool *useful = calloc(n_defs, sizeof(bool));
   if (!cand || !useful) {
      free(cand);
      free(useful);
      return false;
   }

   bool any_cand = false;
   nir_foreach_block(block, impl) {
      nir_foreach_phi(phi, block) {
         if (phi->def.bit_size == 32 && phi->def.num_components <= 4) {
            cand[phi->def.index] = true;
            any_cand = true;
         }
      }
   }
   if (!any_cand) {
      free(cand);
      free(useful);
      return false;
   }

   for (bool changed = true; changed; ) {
      changed = false;
      nir_foreach_block(block, impl) {
         nir_foreach_phi(phi, block) {
            if (!cand[phi->def.index])
               continue;
            const unsigned n = phi->def.num_components;
            bool ok = true;
            nir_foreach_phi_src(psrc, phi) {
               for (unsigned c = 0; c < n && ok; c++) {
                  if (!is_narrowable_f16_comp(psrc->src.ssa, c, cand, 0))
                     ok = false;
               }
               if (!ok)
                  break;
            }
            if (!ok) {
               cand[phi->def.index] = false;
               changed = true;
            }
         }
      }
   }

   /* Only narrow phis that actually avoid an f2f16 conversion (either directly
    * or along a phi chain that feeds an f2f16). */
   nir_foreach_block(block, impl) {
      nir_foreach_phi(phi, block) {
         if (!cand[phi->def.index])
            continue;
         nir_foreach_use(src, &phi->def) {
            nir_instr *ui = nir_src_use_instr(src);
            if (ui->type == nir_instr_type_alu) {
               nir_op op = nir_instr_as_alu(ui)->op;
               if (op == nir_op_f2f16 || op == nir_op_f2f16_rtne || op == nir_op_f2f16_rtz) {
                  useful[phi->def.index] = true;
                  break;
               }
            }
         }
      }
   }
   for (bool changed = true; changed; ) {
      changed = false;
      nir_foreach_block(block, impl) {
         nir_foreach_phi(phi, block) {
            if (!cand[phi->def.index] || !useful[phi->def.index])
               continue;
            const unsigned n = phi->def.num_components;
            nir_foreach_phi_src(psrc, phi) {
               /* Mark any cand phi reachable through mov/vec from a useful phi. */
               nir_def *stack[16];
               unsigned sp = 0;
               stack[sp++] = psrc->src.ssa;
               while (sp > 0) {
                  nir_def *sd = stack[--sp];
                  nir_instr *si = nir_def_instr(sd);
                  if (si->type == nir_instr_type_phi) {
                     if (sd->index < n_defs && cand[sd->index] && !useful[sd->index]) {
                        useful[sd->index] = true;
                        changed = true;
                     }
                  } else if (si->type == nir_instr_type_alu) {
                     nir_alu_instr *sa = nir_instr_as_alu(si);
                     if (sa->op == nir_op_mov && sp < 16) {
                        stack[sp++] = sa->src[0].src.ssa;
                     } else if (sa->op == nir_op_vec2 || sa->op == nir_op_vec3 ||
                                sa->op == nir_op_vec4) {
                        unsigned nsrc = nir_op_infos[sa->op].num_inputs;
                        for (unsigned k = 0; k < nsrc && sp < 16; k++)
                           stack[sp++] = sa->src[k].src.ssa;
                     }
                  }
               }
               (void)n;
            }
         }
      }
      nir_foreach_block(block, impl) {
         nir_foreach_phi(phi, block) {
            if (!cand[phi->def.index] || useful[phi->def.index])
               continue;
            nir_foreach_phi_src(psrc, phi) {
               nir_def *sd = psrc->src.ssa;
               if (nir_def_instr(sd)->type == nir_instr_type_phi &&
                   sd->index < n_defs && useful[sd->index]) {
                  useful[phi->def.index] = true;
                  changed = true;
                  break;
               }
            }
         }
      }
   }

   bool progress = false;
   for (unsigned i = 0; i < n_defs; i++) {
      if (cand[i] && !useful[i])
         cand[i] = false;
      if (cand[i])
         progress = true;
   }
   if (!progress) {
      free(cand);
      free(useful);
      return false;
   }

   /* Step 1: flip all narrowed phi defs to 16-bit. */
   nir_foreach_block(block, impl) {
      nir_foreach_phi(phi, block) {
         if (cand[phi->def.index])
            phi->def.bit_size = 16;
      }
   }

   nir_builder b = nir_builder_create(impl);

   /* Step 2: rewrite each narrowed phi's incoming edges to 16-bit. */
   nir_foreach_block(block, impl) {
      nir_foreach_phi(phi, block) {
         if (!cand[phi->def.index])
            continue;
         const unsigned n = phi->def.num_components;
         nir_foreach_phi_src(psrc, phi) {
            nir_def *orig = psrc->src.ssa;
            if (nir_def_instr(orig)->type == nir_instr_type_phi &&
                cand[orig->index] && orig->num_components == n)
               continue;
            b.cursor = nir_after_block_before_jump(psrc->pred);
            nir_def *lanes[4];
            for (unsigned c = 0; c < n; c++)
               lanes[c] = extract_narrowed_f16_comp(&b, orig, c, cand);
            nir_def *v16 = (n == 1) ? lanes[0] : nir_vec(&b, lanes, n);
            nir_src_rewrite(&psrc->src, v16);
         }
      }
   }

   /* Step 3: rewrite uses of narrowed phis (f2f16 -> mov, other 32-bit -> f2f32). */
   nir_foreach_block(block, impl) {
      nir_foreach_phi(phi, block) {
         if (!cand[phi->def.index])
            continue;
         nir_def *widened = NULL;
         nir_foreach_use_including_if_safe(src, &phi->def) {
            if (nir_src_is_if(src))
               continue;
            nir_instr *ui = nir_src_use_instr(src);
            if (widened && ui == nir_def_instr(widened))
               continue;
            if (ui->type == nir_instr_type_phi &&
                nir_instr_as_phi(ui)->def.index < n_defs &&
                cand[nir_instr_as_phi(ui)->def.index])
               continue;
            if (ui->type == nir_instr_type_alu) {
               nir_alu_instr *alu = nir_instr_as_alu(ui);
               if ((alu->op == nir_op_f2f16 || alu->op == nir_op_f2f16_rtne ||
                    alu->op == nir_op_f2f16_rtz) &&
                   alu->src[0].src.ssa == &phi->def) {
                  alu->op = nir_op_mov;
                  alu->fp_math_ctrl = nir_fp_fast_math;
                  continue;
               }
               /* Already 16-bit consumer (e.g. our newly built nir_vec for another phi). */
               if (alu->def.bit_size == 16 &&
                   (alu->op == nir_op_mov || alu->op == nir_op_vec2 ||
                    alu->op == nir_op_vec3 || alu->op == nir_op_vec4))
                  continue;
            }
            if (!widened) {
               b.cursor = nir_after_phis(block);
               widened = nir_f2f32(&b, &phi->def);
            }
            nir_src_rewrite(src, widened);
         }
      }
   }

   free(cand);
   free(useful);
   return nir_progress(true, impl, nir_metadata_control_flow);
}

/* Trace a single channel of a phi incoming value through mov/vec to a constant
 * or another phi. Returns false if the channel is non-constant/unknown. */
static bool
trace_phi_channel(nir_def *d, unsigned comp, unsigned depth,
                  bool *is_const, uint64_t *val,
                  nir_phi_instr **out_phi, unsigned *out_ch)
{
   if (depth > 16 || comp >= d->num_components)
      return false;
   nir_instr *in = nir_def_instr(d);
   switch (in->type) {
   case nir_instr_type_load_const: {
      nir_load_const_instr *lc = nir_instr_as_load_const(in);
      *is_const = true;
      *val = d->bit_size == 16 ? lc->value[comp].u16 : lc->value[comp].u32;
      return true;
   }
   case nir_instr_type_phi:
      *is_const = false;
      *out_phi = nir_instr_as_phi(in);
      *out_ch = comp;
      return true;
   case nir_instr_type_alu: {
      nir_alu_instr *alu = nir_instr_as_alu(in);
      if (alu->op == nir_op_mov)
         return trace_phi_channel(alu->src[0].src.ssa, alu->src[0].swizzle[comp],
                                  depth + 1, is_const, val, out_phi, out_ch);
      if (alu->op == nir_op_vec2 || alu->op == nir_op_vec3 || alu->op == nir_op_vec4)
         return trace_phi_channel(alu->src[comp].src.ssa, alu->src[comp].swizzle[0],
                                  depth + 1, is_const, val, out_phi, out_ch);
      return false;
   }
   default:
      return false;
   }
}

/* Replace phi vector channels that are provably constant across every branch
 * (e.g. a vec4 color accumulator whose .w stays 1.0 across unrolled light ifs)
 * so nir_opt_shrink_vectors can narrow vec4 phis to vec3 and eliminate vec4 rebuilds. */
static bool
opt_const_phi_channels(nir_shader *s)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   nir_index_ssa_defs(impl);
   const unsigned n_defs = impl->ssa_alloc;
   if (n_defs == 0)
      return false;

   uint8_t *state = calloc((size_t)n_defs * 4, sizeof(uint8_t)); /* 0=undef, 1=const, 2=varying */
   uint64_t *cval = calloc((size_t)n_defs * 4, sizeof(uint64_t));
   if (!state || !cval) {
      free(state);
      free(cval);
      return false;
   }

   bool any_vec_phi = false;
   nir_foreach_block(block, impl) {
      nir_foreach_phi(phi, block) {
         if (phi->def.num_components > 1 && phi->def.num_components <= 4 &&
             (phi->def.bit_size == 16 || phi->def.bit_size == 32))
            any_vec_phi = true;
      }
   }
   if (!any_vec_phi) {
      free(state);
      free(cval);
      return false;
   }

   for (bool changed = true; changed; ) {
      changed = false;
      nir_foreach_block(block, impl) {
         nir_foreach_phi(phi, block) {
            const unsigned n = phi->def.num_components;
            if (n <= 1 || n > 4 || (phi->def.bit_size != 16 && phi->def.bit_size != 32))
               continue;
            const unsigned base = phi->def.index * 4;
            for (unsigned c = 0; c < n; c++) {
               if (state[base + c] == 2)
                  continue;
               nir_foreach_phi_src(psrc, phi) {
                  bool is_const = false;
                  uint64_t val = 0;
                  nir_phi_instr *ophi = NULL;
                  unsigned och = 0;
                  if (!trace_phi_channel(psrc->src.ssa, c, 0, &is_const, &val, &ophi, &och)) {
                     state[base + c] = 2;
                     changed = true;
                     break;
                  }
                  if (is_const) {
                     if (state[base + c] == 0) {
                        state[base + c] = 1;
                        cval[base + c] = val;
                        changed = true;
                     } else if (cval[base + c] != val) {
                        state[base + c] = 2;
                        changed = true;
                        break;
                     }
                  } else {
                     if (ophi->def.index >= n_defs || ophi->def.bit_size != phi->def.bit_size ||
                         och >= 4) {
                        state[base + c] = 2;
                        changed = true;
                        break;
                     }
                     const uint8_t s2 = state[ophi->def.index * 4 + och];
                     const uint64_t v2 = cval[ophi->def.index * 4 + och];
                     if (s2 == 2) {
                        state[base + c] = 2;
                        changed = true;
                        break;
                     } else if (s2 == 1) {
                        if (state[base + c] == 0) {
                           state[base + c] = 1;
                           cval[base + c] = v2;
                           changed = true;
                        } else if (cval[base + c] != v2) {
                           state[base + c] = 2;
                           changed = true;
                           break;
                        }
                     }
                  }
               }
            }
         }
      }
   }

   bool progress = false;
   nir_builder b = nir_builder_create(impl);
   nir_foreach_block(block, impl) {
      nir_foreach_phi(phi, block) {
         const unsigned n = phi->def.num_components;
         if (n <= 1 || n > 4 || (phi->def.bit_size != 16 && phi->def.bit_size != 32))
            continue;
         if (phi->def.index >= n_defs)
            continue;
         const unsigned base = phi->def.index * 4;
         uint8_t const_mask = 0;
         for (unsigned c = 0; c < n; c++) {
            if (state[base + c] == 1)
               const_mask |= (1u << c);
         }
         if (!const_mask)
            continue;
         /* Only rewrite if some consumer actually reads at least one constant channel. */
         nir_component_mask_t read_mask = nir_def_components_read(&phi->def);
         if ((read_mask & const_mask) == 0)
            continue;

         b.cursor = nir_after_phis(block);
         nir_def *lanes[4];
         nir_instr *created[4] = { NULL, NULL, NULL, NULL };
         for (unsigned c = 0; c < n; c++) {
            if (const_mask & (1u << c)) {
               lanes[c] = nir_imm_intN_t(&b, cval[base + c], phi->def.bit_size);
            } else {
               lanes[c] = nir_channel(&b, &phi->def, c);
               created[c] = nir_def_instr(lanes[c]);
            }
         }
         nir_def *repl = nir_vec(&b, lanes, n);
         nir_foreach_use_including_if_safe(src, &phi->def) {
            if (!nir_src_is_if(src)) {
               nir_instr *ui = nir_src_use_instr(src);
               bool is_ours = false;
               for (unsigned c = 0; c < n; c++) {
                  if (ui == created[c])
                     is_ours = true;
               }
               if (is_ours)
                  continue;
            }
            nir_src_rewrite(src, repl);
         }
         progress = true;
      }
   }

   free(state);
   free(cval);
   return nir_progress(progress, impl, nir_metadata_control_flow);
}

/* Promote small 32-bit constant local arrays (<= 128 B total) into s->constant_data
 * so the backend can serve dynamic lookups from index1-addressed SA registers. */
static bool
can_opt_small_constants(const nir_shader *s)
{
   if (s->constant_data_size > 0)
      return false;
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   if (!impl)
      return false;
   unsigned total = 0;
   bool any = false;
   nir_foreach_function_temp_variable(var, impl) {
      unsigned sz = 0, align = 0;
      glsl_get_natural_size_align_bytes(var->type, &sz, &align);
      if (sz < 16)
         continue;
      if (!glsl_type_is_array(var->type))
         continue;
      if (glsl_get_bit_size(glsl_without_array(var->type)) != 32 || (sz & 3u) != 0)
         return false;
      total += sz;
      any = true;
      if (total > 128)
         return false;
   }
   return any;
}

static void
prepare(nir_shader *s, bool outputs_at_end, bool gxp_mode)
{
   /* a size query at a level: the first level's, shifted */
   /* textureGatherOffsets as four gathers, each offset in its coordinate (lower_offset_fetch) */
   struct nir_lower_tex_options tex = { .lower_txp = ~0u, .lower_txs_lod = true,
                                        .lower_tg4_offsets = true };
   const nir_lower_idiv_options idiv = { .allow_fp16 = false };

   if (gxp_mode)
      NIR_PASS(_, s, nir_lower_returns);
   if (s->info.stage == MESA_SHADER_FRAGMENT) {
      NIR_PASS(_, s, lower_sample_mask_out);
      NIR_PASS(_, s, nir_shader_intrinsics_pass, clamp_frag_depth, nir_metadata_control_flow,
               NULL);
   }
   NIR_PASS(_, s, nir_lower_global_vars_to_local);
   NIR_PASS(_, s, nir_lower_reg_intrinsics_to_ssa);
   NIR_PASS(_, s, nir_lower_continue_constructs);

   const uint32_t f1 = scan_nir_features(s);
   if (f1 & SGX_NIR_HAS_HALF_PACK)
      NIR_PASS(_, s, lower_half_packing);
   if (s->info.stage == MESA_SHADER_FRAGMENT && (f1 & SGX_NIR_HAS_INTERP_AT))
      NIR_PASS(_, s, nir_shader_intrinsics_pass, lower_interp_at, nir_metadata_control_flow, NULL);
   if (!gxp_mode)
      NIR_PASS(_, s, split_flat_varyings);
   NIR_PASS(_, s, nir_opt_dce);
   if (outputs_at_end) {
      /* every output written once, in the last block */
      NIR_PASS(_, s, nir_lower_io_vars_to_temporaries, nir_shader_get_entrypoint(s),
               nir_var_shader_out);
      NIR_PASS(_, s, nir_split_var_copies);
      NIR_PASS(_, s, nir_lower_var_copies);
      NIR_PASS(_, s, nir_lower_global_vars_to_local);
   }
   /* the inputs and outputs by vec4 slot, at their driver locations */
   NIR_PASS(_, s, nir_lower_io, nir_var_shader_in | nir_var_shader_out,
            type_size_vec4, (nir_lower_io_options)0);
   /* texture and sampler derefs to indices (tgsi_to_nir without a screen
    * keeps derefs) */
   if (f1 & SGX_NIR_HAS_TEX)
      NIR_PASS(_, s, nir_lower_samplers);
   NIR_PASS(_, s, nir_opt_copy_prop);
   NIR_PASS(_, s, nir_opt_constant_folding);
   if (s->info.stage == MESA_SHADER_FRAGMENT)
      NIR_PASS(_, s, whole_varyings);
   NIR_PASS(_, s, nir_shader_instructions_pass, index_ladder, nir_metadata_none, NULL);
   if (f1 & SGX_NIR_HAS_TEX) {
      NIR_PASS(_, s, nir_lower_tex, &tex);
      NIR_PASS(_, s, nir_shader_tex_pass, lower_offset_fetch, nir_metadata_control_flow, NULL);
      NIR_PASS(_, s, nir_shader_tex_pass, round_layer, nir_metadata_control_flow, NULL);
   }
   if (f1 & SGX_NIR_HAS_TRIG)
      NIR_PASS(_, s, lower_trig);
   /* frexp's significand and exponent from the float's bits (the backend has no op of its own:
    * ga25, every frexp draw dropped) */
   if (f1 & SGX_NIR_HAS_FREXP)
      NIR_PASS(_, s, nir_lower_frexp);
   /* a fragment's memory writes: none from a helper instance or after a discard, which
    * takes effect at the program's end (sgx_vec.cpp): every kill a demote, each write under
    * !is_helper_invocation, that the helper flag or a demote so far */
   if (s->info.stage == MESA_SHADER_FRAGMENT && s->info.writes_memory) {
      NIR_PASS(_, s, nir_shader_intrinsics_pass, terminate_as_demote, nir_metadata_all, NULL);
      NIR_PASS(_, s, nir_lower_helper_writes, true);
      NIR_PASS(_, s, nir_lower_is_helper_invocation);
   }
   /* flrp is a pass of its own now, not nir_opt_algebraic's */
   if (f1 & SGX_NIR_HAS_FLRP)
      NIR_PASS(_, s, nir_lower_flrp, 32 | 16, false);
   s->info.flrp_lowered = true;
   if (!gxp_mode && can_opt_small_constants(s))
      NIR_PASS(_, s, nir_opt_large_constants, glsl_get_natural_size_align_bytes, 16);
   optimize(s, gxp_mode);
   bool post_opt = false;
   NIR_PASS(post_opt, s, fold_io_offsets);
   /* division and remainder from the reciprocal and corrections; their
    * umul_high by nir_lower_alu (lower_mul_high) */
   const uint32_t f2 = scan_nir_features(s);
   if (f2 & SGX_NIR_HAS_INT16_DIV)
      NIR_PASS(post_opt, s, widen_int16_div);
   if (f2 & SGX_NIR_HAS_IDIV)
      NIR_PASS(post_opt, s, nir_lower_idiv, &idiv);
   NIR_PASS(post_opt, s, nir_lower_alu);
   if (post_opt)
      optimize(s, gxp_mode);
   if ((f2 & (SGX_NIR_HAS_IDIV | SGX_NIR_HAS_UFIND_MSB)) || post_opt)
      NIR_PASS(_, s, nir_shader_alu_pass, lower_ufind_msb_instr, nir_metadata_control_flow, NULL);
   NIR_PASS(_, s, nir_opt_algebraic_late);
   if (gxp_mode) {
      bool p = false;
      NIR_PASS(p, s, fold_gxp_affine_fma);
      if (p) {
         NIR_PASS(_, s, nir_opt_copy_prop);
         NIR_PASS(_, s, nir_opt_constant_folding);
         NIR_PASS(_, s, nir_opt_dce);
         NIR_PASS(_, s, nir_opt_algebraic_late);
      }
   }
   NIR_PASS(_, s, vectorize_f2f16_vec);
   bool narrowed_phi = false;
   NIR_PASS(narrowed_phi, s, narrow_f16_phis);
   bool shrunk_phi = false;
   NIR_PASS(shrunk_phi, s, opt_const_phi_channels);
   if (narrowed_phi || shrunk_phi) {
      NIR_PASS(_, s, nir_opt_copy_prop);
      NIR_PASS(_, s, nir_opt_constant_folding);
      if (shrunk_phi)
         NIR_PASS(_, s, nir_opt_shrink_vectors, false);
      NIR_PASS(_, s, nir_opt_dce);
      NIR_PASS(_, s, nir_opt_algebraic_late);
   }
   NIR_PASS(_, s, vectorize_vec2_minmax);
   NIR_PASS(_, s, fold_iadd_ineg);
   NIR_PASS(_, s, sgx_nir_reuse_ubo_loads);
   NIR_PASS(_, s, nir_opt_copy_prop);
   NIR_PASS(_, s, nir_opt_dce);
   NIR_PASS(_, s, batch_independent_tex);
   NIR_PASS(_, s, sink_dynamic_uniform_loads);
   NIR_PASS(_, s, nir_remove_dead_variables, nir_var_function_temp, NULL);
   nir_sweep(s);
}

/* ---- 3D textures (a variant's sampler state) ---- */

/* textureSize at the view's first level (s, t, depth) or its levels, as
 * floats */
static nir_def *
tex_query(nir_builder *b, nir_tex_instr *tex, nir_texop op, unsigned comps)
{
   nir_tex_instr *q = nir_tex_instr_create(b->shader, op == nir_texop_txs ? 1 : 0);

   q->op = op;
   q->sampler_dim = tex->sampler_dim;
   q->is_array = tex->is_array;
   q->dest_type = nir_type_int32;
   q->texture_index = tex->texture_index;
   q->sampler_index = tex->sampler_index;
   if (op == nir_texop_txs)
      q->src[0] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(b, 0.0f));
   nir_def_init(&q->instr, &q->def, comps, 32);
   nir_builder_instr_insert(b, &q->instr);
   return nir_i2f32(b, &q->def);
}

static nir_def *
slice_read(nir_builder *b, nir_tex_instr *tex, nir_def *st, nir_def *slice, nir_def *level,
           nir_def *linear, bool always_linear)
{
   nir_tex_instr *r = nir_tex_instr_create(b->shader, linear ? 3 : 2);

   r->op = nir_texop_txl;
   r->sampler_dim = GLSL_SAMPLER_DIM_3D;
   r->dest_type = tex->dest_type;
   r->texture_index = tex->texture_index;
   r->sampler_index = tex->sampler_index;
   r->coord_components = 3;
   r->backend_flags = SGX_TEX_SLICE | (always_linear ? SGX_TEX_SLICE_LINEAR : 0);
   r->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                   nir_vec3(b, nir_channel(b, st, 0), nir_channel(b, st, 1),
                                            slice));
   r->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, level);
   if (linear)
      r->src[2] = nir_tex_src_for_ssa(nir_tex_src_backend1, linear);
   nir_def_init(&r->instr, &r->def, 4, 32);
   nir_builder_instr_insert(b, &r->instr);
   return &r->def;
}

static nir_def *
lerp(nir_builder *b, nir_def *a, nir_def *c, nir_def *f)
{
   return nir_ffma(b, nir_fsub(b, c, a), f, a);
}

/*
 * A read's level of detail as the hardware would take it, for the passes
 * that pick levels themselves: the explicit LOD, 0 in a vertex task (no
 * derivatives: texture() reads the base level, GLSL ES 3.00 8.9), else
 * log2 of the largest derivative of the first `comps` coordinates in
 * texels of the base level, the bias added; then the sampler's LOD range
 * (lod: the lowest level in bits 3:0, 15 less the highest in 7:4)
 */
static nir_def *
tex_lod_bias(nir_builder *b, nir_tex_instr *tex)
{
   nir_tex_instr *q = nir_tex_instr_create(b->shader, 0);

   q->op = nir_texop_custom_border_color_agx;
   q->backend_flags = SGX_TEX_LOD_BIAS;
   q->sampler_dim = tex->sampler_dim;
   q->dest_type = nir_type_float32;
   q->texture_index = tex->texture_index;
   q->sampler_index = tex->sampler_index;
   nir_def_init(&q->instr, &q->def, 4, 32);
   nir_builder_instr_insert(b, &q->instr);
   return nir_channel(b, &q->def, 0);
}

static nir_def *
read_lambda(nir_builder *b, nir_tex_instr *tex, nir_def *coord, nir_def *size, unsigned comps,
            uint8_t lod, bool has_lod_bias)
{
   const int li = nir_tex_instr_src_index(tex, nir_tex_src_lod);
   const int bi = nir_tex_instr_src_index(tex, nir_tex_src_bias);
   nir_def *lambda;

   if (tex->op == nir_texop_txl) {
      lambda = tex->src[li].src.ssa;
   } else if (b->shader->info.stage == MESA_SHADER_VERTEX && tex->op != nir_texop_txd) {
      lambda = nir_imm_float(b, 0.0f);
   } else {
      nir_def *dx, *dy, *rx, *ry;

      if (tex->op == nir_texop_txd) {
         dx = tex->src[nir_tex_instr_src_index(tex, nir_tex_src_ddx)].src.ssa;
         dy = tex->src[nir_tex_instr_src_index(tex, nir_tex_src_ddy)].src.ssa;
      } else {
         dx = nir_ddx(b, coord);
         dy = nir_ddy(b, coord);
      }
      dx = nir_fmul(b, nir_fabs(b, nir_trim_vector(b, dx, comps)), size);
      dy = nir_fmul(b, nir_fabs(b, nir_trim_vector(b, dy, comps)), size);
      rx = nir_channel(b, dx, 0);
      ry = nir_channel(b, dy, 0);
      for (unsigned c = 1; c < comps; c++) {
         rx = nir_fmax(b, rx, nir_channel(b, dx, c));
         ry = nir_fmax(b, ry, nir_channel(b, dy, c));
      }
      lambda = nir_flog2(b, nir_fmax(b, rx, ry));
      if (bi >= 0)
         lambda = nir_fadd(b, lambda, tex->src[bi].src.ssa);
   }
   /* Vulkan mipLodBias applies to both implicit (texture) and explicit (textureLod/txl)
    * reads before [minLod, maxLod] clamping (cf. nir_lower_tex.c lower_sampler_lod_bias). */
   if (has_lod_bias)
      lambda = nir_fadd(b, lambda, tex_lod_bias(b, tex));
   if (lod & 0xf)
      lambda = nir_fmax(b, lambda, nir_imm_float(b, (float)(lod & 0xf)));
   if (lod >> 4)
      lambda = nir_fmin(b, lambda, nir_imm_float(b, (float)(15 - (lod >> 4))));
   return lambda;
}

static bool
offset_ssbo(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   const unsigned by = *(const unsigned *)data;
   nir_src *src;

   switch (in->intrinsic) {
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
   case nir_intrinsic_get_ssbo_size:
      src = &in->src[0];
      break;
   case nir_intrinsic_store_ssbo:
      src = &in->src[1];
      break;
   default:
      return false;
   }
   b->cursor = nir_before_instr(&in->instr);
   nir_src_rewrite(src, nir_iadd_imm(b, src->ssa, by));
   return true;
}

void
sgx_nir_offset_ssbos(nir_shader *s, unsigned by)
{
   if (by)
      nir_shader_intrinsics_pass(s, offset_ssbo, nir_metadata_control_flow, &by);
}

static bool
offset_image(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   switch (in->intrinsic) {
   case nir_intrinsic_image_load:
   case nir_intrinsic_image_store:
   case nir_intrinsic_image_size:
   case nir_intrinsic_image_samples:
   case nir_intrinsic_image_atomic:
   case nir_intrinsic_image_atomic_swap:
      break;
   default:
      return false;
   }
   b->cursor = nir_before_instr(&in->instr);
   nir_src_rewrite(&in->src[0], nir_iadd_imm(b, in->src[0].ssa, *(const unsigned *)data));
   return true;
}

void
sgx_nir_offset_images(nir_shader *s, unsigned by)
{
   if (by)
      nir_shader_intrinsics_pass(s, offset_image, nir_metadata_control_flow, &by);
}

/*
 * textureQueryLod (Vulkan's OpImageQueryLod, fragment programs only): the LOD a read would
 * compute (read_lambda's, the hardware's largest derivative; the coordinate has no layer) and
 * the level it would take: that LOD clamped to the view's levels, rounded as ES 3.0 rounds
 * (ceil(lod + 0.5) - 1) for a sampler that takes the nearest level. A cube's coordinate is its
 * face's first: the major axis' other two over twice its magnitude. The sampler's LOD range
 * is not in the key.
 */
/* v in the axes of p's face: the major axis last (cz: z is it, cy: y is) */
static nir_def *
face_axes(nir_builder *b, nir_def *v, nir_def *cz, nir_def *cy)
{
   static const unsigned yzx[3] = { 1, 2, 0 }, xzy[3] = { 0, 2, 1 };

   return nir_bcsel(b, cz, v, nir_bcsel(b, cy, nir_swizzle(b, v, xzy, 3),
                                        nir_swizzle(b, v, yzx, 3)));
}

static void
face_select(nir_builder *b, nir_def *p, nir_def **cz, nir_def **cy)
{
   nir_def *a = nir_fabs(b, p);
   nir_def *ax = nir_channel(b, a, 0), *ay = nir_channel(b, a, 1), *az = nir_channel(b, a, 2);

   *cz = nir_fge(b, az, nir_fmax(b, ax, ay));
   *cy = nir_fge(b, ay, nir_fmax(b, ax, az));
}

/* the level ES 3.0 takes for a sampler that picks the nearest one: the hardware's LOD replace
 * truncates (sgx_nir_round_lod) */
static nir_def *
nearest_level(nir_builder *b, nir_def *lod)
{
   return nir_fmax(b, nir_fadd_imm(b, nir_fceil(b, nir_fadd_imm(b, lod, 0.5f)), -1.0f),
                   nir_imm_float(b, 0.0f));
}

/*
 * A cube read's LOD from its direction's gradients, as the hardware takes one (read_lambda):
 * log2 of the largest derivative, in texels of the base level, of the face's coordinate (the
 * other two axes over twice the major one's magnitude, by the quotient rule), the bias added.
 * The per-instance reads of sgx_vec.cpp (CubeLevels) read at it, rounded for a sampler that
 * picks the nearest level.
 */
nir_def *
sgx_nir_cube_lod(nir_builder *b, nir_tex_instr *tex, nir_def *dpdx, nir_def *dpdy,
                 const struct sgx_key *key)
{
   const int bi = nir_tex_instr_src_index(tex, nir_tex_src_bias);
   nir_def *p = nir_trim_vector(b, tex->src[nir_tex_instr_src_index(tex, nir_tex_src_coord)].src.ssa,
                                3);
   nir_def *cz, *cy, *q, *qx, *qy, *t, *gx, *gy, *size, *lambda;

   assert(tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE && !tex->is_array);
   face_select(b, p, &cz, &cy);
   q = face_axes(b, p, cz, cy);
   qx = face_axes(b, nir_trim_vector(b, dpdx, 3), cz, cy);
   qy = face_axes(b, nir_trim_vector(b, dpdy, 3), cz, cy);
   t = nir_fmul(b, nir_trim_vector(b, q, 2), nir_frcp(b, nir_channel(b, q, 2)));
   gx = nir_fabs(b, nir_fsub(b, nir_trim_vector(b, qx, 2), nir_fmul(b, t, nir_channel(b, qx, 2))));
   gy = nir_fabs(b, nir_fsub(b, nir_trim_vector(b, qy, 2), nir_fmul(b, t, nir_channel(b, qy, 2))));
   size = nir_channel(b, tex_query(b, tex, nir_texop_txs, 2), 0);
   lambda = nir_flog2(b, nir_fmul(b, nir_fmax(b, nir_fmax(b, nir_channel(b, gx, 0),
                                                           nir_channel(b, gx, 1)),
                                                 nir_fmax(b, nir_channel(b, gy, 0),
                                                           nir_channel(b, gy, 1))),
                                  nir_fmul(b, nir_fmul_imm(b, size, 0.5f),
                                           nir_frcp(b, nir_fabs(b, nir_channel(b, q, 2))))));
   if (bi >= 0)
      lambda = nir_fadd(b, lambda, tex->src[bi].src.ssa);
   return key->tex.mip_nearest >> tex->texture_index & 1 ? nearest_level(b, lambda) : lambda;
}

static bool
lower_query_lod(nir_builder *b, nir_tex_instr *tex, void *data)
{
   const struct sgx_key *key = data;
   const bool cube = tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE;
   unsigned comps;
   nir_def *coord, *size, *lambda, *levels, *level;

   if (tex->op != nir_texop_lod)
      return false;
   b->cursor = nir_before_instr(&tex->instr);
   coord = tex->src[nir_tex_instr_src_index(tex, nir_tex_src_coord)].src.ssa;
   comps = tex->coord_components;
   if (cube) {
      nir_def *p = nir_trim_vector(b, coord, 3), *cz, *cy, *q;

      face_select(b, p, &cz, &cy);
      q = face_axes(b, p, cz, cy);
      coord = nir_fmul(b, nir_trim_vector(b, q, 2),
                       nir_frcp(b, nir_fmul_imm(b, nir_fabs(b, nir_channel(b, q, 2)), 2.0f)));
      comps = 2;
   }
   size = nir_trim_vector(b, tex_query(b, tex, nir_texop_txs, comps + (tex->is_array ? 1 : 0)),
                          comps);
   lambda = read_lambda(b, tex, nir_trim_vector(b, coord, comps), size, comps, 0, false);
   levels = tex_query(b, tex, nir_texop_query_levels, 1);
   level = key->tex.mip_nearest >> tex->texture_index & 1 ?
           nir_fadd_imm(b, nir_fceil(b, nir_fadd_imm(b, lambda, 0.5f)), -1.0f) : lambda;
   nir_def_replace(&tex->def, nir_vec2(b, nir_fmin(b, nir_fmax(b, level, nir_imm_float(b, 0.0f)),
                                                   nir_fadd_imm(b, levels, -1.0f)),
                                       lambda));
   return true;
}

bool
sgx_nir_lower_query_lod(nir_shader *s, const struct sgx_key *key)
{
   return s->info.stage == MESA_SHADER_FRAGMENT &&
          nir_shader_tex_pass(s, lower_query_lod, nir_metadata_control_flow, (void *)key);
}

/* a level's size, floor(n / 2^level) and at least 1, for n a level 0 size and level an integral
 * float: shifted as integers, exactly (the hardware's exp2 is an approximation) */
static nir_def *
level_size(nir_builder *b, nir_def *n, nir_def *level)
{
   return nir_u2f32(b, nir_umax(b, nir_ushr(b, nir_f2u32(b, n), nir_f2u32(b, level)),
                                nir_imm_int(b, 1)));
}

static nir_def *
border_texel(nir_builder *b, const struct sgx_key *key, nir_tex_instr *tex, nir_def *cmp);

/*
 * One 3D slice read with S/T CLAMP_TO_BORDER support: nearest checks [0, 1)
 * around a single hardware 2D slice_read; linear uses 4 point slice_reads so
 * out-of-range taps blend with the sampler's border color.
 */
static nir_def *
slice_st_read_linear(nir_builder *b, nir_tex_instr *tex, uint16_t k, nir_def *st,
                     nir_def *slice, nir_def *level, nir_def *size0, nir_def *border)
{
   nir_def *w = level_size(b, nir_channel(b, size0, 0), level);
   nir_def *h = level_size(b, nir_channel(b, size0, 1), level);
   nir_def *wlast = nir_fadd_imm(b, w, -1.0f);
   nir_def *hlast = nir_fadd_imm(b, h, -1.0f);
   nir_def *u = nir_fadd_imm(b, nir_fmul(b, nir_channel(b, st, 0), w), -0.5f);
   nir_def *v = nir_fadd_imm(b, nir_fmul(b, nir_channel(b, st, 1), h), -0.5f);
   nir_def *i0 = nir_ffloor(b, u);
   nir_def *j0 = nir_ffloor(b, v);
   nir_def *i1 = nir_fadd_imm(b, i0, 1.0f);
   nir_def *j1 = nir_fadd_imm(b, j0, 1.0f);
   nir_def *fu = nir_fsub(b, u, i0);
   nir_def *fv = nir_fsub(b, v, j0);
   nir_def *i0c = (k & SGX_TEX3D_S_BORDER)
                     ? nir_fmin(b, nir_fmax(b, i0, nir_imm_float(b, 0.0f)), wlast)
                     : i0;
   nir_def *i1c = (k & SGX_TEX3D_S_BORDER)
                     ? nir_fmin(b, nir_fmax(b, i1, nir_imm_float(b, 0.0f)), wlast)
                     : i1;
   nir_def *j0c = (k & SGX_TEX3D_T_BORDER)
                     ? nir_fmin(b, nir_fmax(b, j0, nir_imm_float(b, 0.0f)), hlast)
                     : j0;
   nir_def *j1c = (k & SGX_TEX3D_T_BORDER)
                     ? nir_fmin(b, nir_fmax(b, j1, nir_imm_float(b, 0.0f)), hlast)
                     : j1;
   nir_def *s0 = nir_fdiv(b, nir_fadd_imm(b, i0c, 0.5f), w);
   nir_def *s1 = nir_fdiv(b, nir_fadd_imm(b, i1c, 0.5f), w);
   nir_def *t0c = nir_fdiv(b, nir_fadd_imm(b, j0c, 0.5f), h);
   nir_def *t1c = nir_fdiv(b, nir_fadd_imm(b, j1c, 0.5f), h);
   nir_def *o_i0 = (k & SGX_TEX3D_S_BORDER)
                      ? nir_ior(b, nir_flt_imm(b, i0, 0.0f), nir_fge(b, i0, w))
                      : nir_imm_false(b);
   nir_def *o_i1 = (k & SGX_TEX3D_S_BORDER)
                      ? nir_ior(b, nir_flt_imm(b, i1, 0.0f), nir_fge(b, i1, w))
                      : nir_imm_false(b);
   nir_def *o_j0 = (k & SGX_TEX3D_T_BORDER)
                      ? nir_ior(b, nir_flt_imm(b, j0, 0.0f), nir_fge(b, j0, h))
                      : nir_imm_false(b);
   nir_def *o_j1 = (k & SGX_TEX3D_T_BORDER)
                      ? nir_ior(b, nir_flt_imm(b, j1, 0.0f), nir_fge(b, j1, h))
                      : nir_imm_false(b);
   nir_def *p00 = nir_bcsel(b, nir_ior(b, o_i0, o_j0), border,
                            slice_read(b, tex, nir_vec2(b, s0, t0c), slice, level, NULL, false));
   nir_def *p10 = nir_bcsel(b, nir_ior(b, o_i1, o_j0), border,
                            slice_read(b, tex, nir_vec2(b, s1, t0c), slice, level, NULL, false));
   nir_def *p01 = nir_bcsel(b, nir_ior(b, o_i0, o_j1), border,
                            slice_read(b, tex, nir_vec2(b, s0, t1c), slice, level, NULL, false));
   nir_def *p11 = nir_bcsel(b, nir_ior(b, o_i1, o_j1), border,
                            slice_read(b, tex, nir_vec2(b, s1, t1c), slice, level, NULL, false));
   return lerp(b, lerp(b, p00, p10, fu), lerp(b, p01, p11, fu), fv);
}

static nir_def *
slice_st_read(nir_builder *b, nir_tex_instr *tex, uint16_t k, nir_def *st, nir_def *slice,
              nir_def *level, nir_def *size0, nir_def *linear, bool always_linear,
              nir_def *border)
{
   if (!(k & (SGX_TEX3D_S_BORDER | SGX_TEX3D_T_BORDER)))
      return slice_read(b, tex, st, slice, level, linear, always_linear);

   nir_def *out = nir_imm_false(b);
   if (k & SGX_TEX3D_S_BORDER) {
      nir_def *s = nir_channel(b, st, 0);
      out = nir_ior(b, out, nir_ior(b, nir_flt_imm(b, s, 0.0f), nir_fge_imm(b, s, 1.0f)));
   }
   if (k & SGX_TEX3D_T_BORDER) {
      nir_def *t = nir_channel(b, st, 1);
      out = nir_ior(b, out, nir_ior(b, nir_flt_imm(b, t, 0.0f), nir_fge_imm(b, t, 1.0f)));
   }
   if (always_linear)
      return slice_st_read_linear(b, tex, k, st, slice, level, size0, border);
   nir_def *near = nir_bcsel(b, out, border, slice_read(b, tex, st, slice, level, NULL, false));
   if (!linear)
      return near;
   nir_def *lin = slice_st_read_linear(b, tex, k, st, slice, level, size0, border);
   return nir_bcsel(b, nir_fneu(b, linear, nir_imm_float(b, 0.0f)), lin, near);
}

/*
 * One level of a 3D texture at (s, t, r): r wrapped as the sampler says,
 * the nearest slice, or the two around r and their mix. The texels within
 * a slice are the hardware's 2D filter (point or linear, as `linear` or
 * the key say), or 4-tap software border mix when S/T use CLAMP_TO_BORDER.
 */
static nir_def *
level_read(nir_builder *b, nir_tex_instr *tex, uint16_t k, nir_def *st, nir_def *r,
           nir_def *level, nir_def *size0, nir_def *linear, nir_def *border)
{
   const bool any_linear = k & (SGX_TEX3D_MAG_LINEAR | SGX_TEX3D_MIN_LINEAR);
   const bool all_linear = (k & SGX_TEX3D_MAG_LINEAR) && (k & SGX_TEX3D_MIN_LINEAR);
   const bool r_border = (k & SGX_TEX3D_WRAP_BORDER) != 0;
   nir_def *depth0 = nir_channel(b, size0, 2);
   nir_def *d = level_size(b, depth0, level);
   nir_def *last = nir_fadd_imm(b, d, -1.0f);
   nir_def *rr, *sn, *z, *s0, *s1, *f, *t0, *t1, *r_out = NULL;

   if (k & SGX_TEX3D_WRAP_REPEAT) {
      rr = nir_ffract(b, r);
   } else if (k & SGX_TEX3D_WRAP_MIRROR) {
      nir_def *m = nir_fsub(b, r, nir_fmul_imm(b, nir_ffloor(b, nir_fmul_imm(b, r, 0.5f)), 2.0f));

      rr = nir_bcsel(b, nir_flt(b, m, nir_imm_float(b, 1.0f)), m, nir_fsub_imm(b, 2.0f, m));
   } else if (k & SGX_TEX3D_WRAP_MIRROR_ONCE) {
      rr = nir_fabs(b, r);
   } else {
      rr = r;
   }
   if (r_border)
      r_out = nir_ior(b, nir_flt_imm(b, r, 0.0f), nir_fge_imm(b, r, 1.0f));
   sn = nir_fmin(b, nir_fmax(b, nir_ffloor(b, nir_fmul(b, rr, d)), nir_imm_float(b, 0.0f)),
                 last);
   if (!any_linear) {
      nir_def *v = slice_st_read(b, tex, k, st, sn, level, size0, NULL, false, border);
      return r_border ? nir_bcsel(b, r_out, border, v) : v;
   }
   z = nir_fadd_imm(b, nir_fmul(b, rr, d), -0.5f);
   s0 = nir_ffloor(b, z);
   f = nir_fsub(b, z, s0);
   s1 = nir_fadd_imm(b, s0, 1.0f);
   nir_def *s0_out = NULL, *s1_out = NULL;
   if (k & SGX_TEX3D_WRAP_REPEAT) {
      s0 = nir_bcsel(b, nir_flt(b, s0, nir_imm_float(b, 0.0f)), nir_fadd(b, s0, d), s0);
      s1 = nir_bcsel(b, nir_fge(b, s1, d), nir_fsub(b, s1, d), s1);
   } else {
      if (r_border) {
         s0_out = nir_ior(b, nir_flt_imm(b, s0, 0.0f), nir_fge(b, s0, d));
         s1_out = nir_ior(b, nir_flt_imm(b, s1, 0.0f), nir_fge(b, s1, d));
      }
      /* the edge slice twice: clamped, or mirrored one slice out; both
       * ends for each, as a clamped r is not wrapped into [0, 1] */
      s0 = nir_fmin(b, nir_fmax(b, s0, nir_imm_float(b, 0.0f)), last);
      s1 = nir_fmin(b, nir_fmax(b, s1, nir_imm_float(b, 0.0f)), last);
   }
   if (!all_linear) {
      /* nearest in r where the filter is */
      nir_def *on = nir_fneu(b, linear, nir_imm_float(b, 0.0f));

      s0 = nir_bcsel(b, on, s0, sn);
      s1 = nir_bcsel(b, on, s1, sn);
      f = nir_bcsel(b, on, f, nir_imm_float(b, 0.0f));
      if (r_border) {
         s0_out = nir_bcsel(b, on, s0_out, r_out);
         s1_out = nir_bcsel(b, on, s1_out, r_out);
      }
   }
   t0 = slice_st_read(b, tex, k, st, s0, level, size0, all_linear ? NULL : linear, all_linear,
                      border);
   t1 = slice_st_read(b, tex, k, st, s1, level, size0, all_linear ? NULL : linear, all_linear,
                      border);
   if (r_border) {
      t0 = nir_bcsel(b, s0_out, border, t0);
      t1 = nir_bcsel(b, s1_out, border, t1);
   }
   return lerp(b, t0, t1, f);
}

static bool
lower_tex3d_instr(nir_builder *b, nir_tex_instr *tex, void *data)
{
   const struct sgx_key *key = data;
   const int ci = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   uint16_t k;
   nir_def *coord, *size, *lambda, *q, *mag, *linear = NULL, *res, *l0, *border = NULL;

   if (tex->sampler_dim != GLSL_SAMPLER_DIM_3D || (tex->backend_flags & SGX_TEX_SLICE) ||
       tex->texture_index >= SGX_MAX_SAMPLERS ||
       (tex->op != nir_texop_tex && tex->op != nir_texop_txb && tex->op != nir_texop_txl &&
        tex->op != nir_texop_txd) || ci < 0)
      return false;
   k = key->tex.tex3d[tex->texture_index];
   /* an integer texture is complete with nearest filters only (ES 3.0
    * 3.8.13): one slice of one level, never a mix */
   if (nir_alu_type_get_base_type(tex->dest_type) != nir_type_float)
      k &= ~(SGX_TEX3D_MAG_LINEAR | SGX_TEX3D_MIN_LINEAR | SGX_TEX3D_MIP_LINEAR);
   b->cursor = nir_before_instr(&tex->instr);
   coord = tex->src[ci].src.ssa;
   size = tex_query(b, tex, nir_texop_txs, 3);
   q = nir_fadd_imm(b, tex_query(b, tex, nir_texop_query_levels, 1), -1.0f);
   lambda = read_lambda(b, tex, coord, size, 3, key->tex.tex3d_lod[tex->texture_index],
                        (k & SGX_TEX3D_LOD_BIAS) != 0);
   if (k & (SGX_TEX3D_WRAP_BORDER | SGX_TEX3D_S_BORDER | SGX_TEX3D_T_BORDER))
      border = border_texel(b, key, tex, NULL);
   /* magnified at lambda <= 0, as the hardware's reads (ES 2.0's c of 0.5 is not ES 3.0's) */
   mag = nir_fle_imm(b, lambda, 0.0f);
   if (!(k & SGX_TEX3D_MAG_LINEAR) != !(k & SGX_TEX3D_MIN_LINEAR))
      linear = nir_b2f32(b, (k & SGX_TEX3D_MAG_LINEAR) ? mag : nir_inot(b, mag));
   if (k & SGX_TEX3D_MIP_LINEAR) {
      nir_def *lc = nir_fmin(b, nir_fmax(b, lambda, nir_imm_float(b, 0.0f)), q);
      nir_def *l1, *fl;

      l0 = nir_bcsel(b, mag, nir_imm_float(b, 0.0f), nir_ffloor(b, lc));
      l1 = nir_fmin(b, nir_fadd_imm(b, l0, 1.0f), q);
      fl = nir_bcsel(b, mag, nir_imm_float(b, 0.0f), nir_fsub(b, lc, l0));
      res = lerp(b, level_read(b, tex, k, coord, nir_channel(b, coord, 2), l0, size, linear,
                               border),
                 level_read(b, tex, k, coord, nir_channel(b, coord, 2), l1, size, linear,
                            border),
                 fl);
   } else {
      if (k & SGX_TEX3D_MIP_NEAREST) {
         /* ceil(lambda + 0.5) - 1 */
         nir_def *n = nir_fadd_imm(b, nir_fneg(b, nir_ffloor(b, nir_fneg(b,
                                   nir_fadd_imm(b, lambda, 0.5f)))), -1.0f);

         l0 = nir_bcsel(b, mag, nir_imm_float(b, 0.0f),
                        nir_fmin(b, nir_fmax(b, n, nir_imm_float(b, 0.0f)), q));
      } else {
         l0 = nir_imm_float(b, 0.0f);
      }
      res = level_read(b, tex, k, coord, nir_channel(b, coord, 2), l0, size, linear, border);
   }
   nir_def_replace(&tex->def, nir_trim_vector(b, res, tex->def.num_components));
   return true;
}

bool
sgx_nir_lower_tex3d(nir_shader *s, const struct sgx_key *key)
{
   unsigned i;
   bool any = false;

   for (i = 0; i < SGX_MAX_SAMPLERS; i++)
      any |= key->tex.tex3d[i] != 0;
   if (!any || !nir_shader_tex_pass(s, lower_tex3d_instr, nir_metadata_control_flow,
                                    (void *)key))
      return false;
   optimize(s, false);
   NIR_PASS(_, s, nir_opt_algebraic_late);
   NIR_PASS(_, s, vectorize_f2f16_vec);
   NIR_PASS(_, s, nir_opt_copy_prop);
   NIR_PASS(_, s, nir_opt_dce);
   NIR_PASS(_, s, batch_independent_tex);
   return true;
}

enum sgx_wrap { SGX_WRAP_CLAMP, SGX_WRAP_REPEAT, SGX_WRAP_MIRROR, SGX_WRAP_MIRROR_ONCE };

/* an axis' wrap in an npot_wrap key (t: the second axis) */
static enum sgx_wrap
npot_axis_wrap(uint16_t k, bool t)
{
   if (k & (t ? SGX_NPOT_T_REPEAT : SGX_NPOT_S_REPEAT))
      return SGX_WRAP_REPEAT;
   if (k & (t ? SGX_NPOT_T_MIRROR : SGX_NPOT_S_MIRROR))
      return SGX_WRAP_MIRROR;
   if (k & (t ? SGX_NPOT_T_MIRROR_ONCE : SGX_NPOT_S_MIRROR_ONCE))
      return SGX_WRAP_MIRROR_ONCE;
   return SGX_WRAP_CLAMP;
}

/*
 * Index i of an axis of n texels wrapped as the sampler says: repeated,
 * mirrored (period 2n), mirrored once about 0, else clamped to the edge. i
 * and n are integral floats; the +0.5 keeps the floor off an integer the
 * reciprocal misses.
 */
static nir_def *
wrap_index(nir_builder *b, nir_def *i, nir_def *n, enum sgx_wrap wrap)
{
   if (wrap == SGX_WRAP_REPEAT)
      return nir_fsub(b, i, nir_fmul(b, n, nir_ffloor(b, nir_fdiv(b, nir_fadd_imm(b, i, 0.5f), n))));
   if (wrap == SGX_WRAP_MIRROR_ONCE) {
      /* texel -1 - i for i below 0 */
      nir_def *m = nir_fadd_imm(b, nir_fabs(b, nir_fadd_imm(b, i, 0.5f)), -0.5f);

      return nir_fmin(b, m, nir_fadd_imm(b, n, -1.0f));
   }
   if (wrap == SGX_WRAP_MIRROR) {
      nir_def *n2 = nir_fmul_imm(b, n, 2.0f);
      nir_def *m = nir_fsub(b, i, nir_fmul(b, n2, nir_ffloor(b, nir_fdiv(b, nir_fadd_imm(b, i, 0.5f),
                                                                        n2))));

      return nir_bcsel(b, nir_flt(b, m, n), m, nir_fsub(b, nir_fadd_imm(b, n2, -1.0f), m));
   }
   return nir_fmin(b, nir_fmax(b, i, nir_imm_float(b, 0.0f)), nir_fadd_imm(b, n, -1.0f));
}

/* the texel (i, j) of `level`, read at its centre (the layer as given), compared with cmp
 * where given (nir_lower_tex_shadow, after) */
static nir_def *
texel_read(nir_builder *b, nir_tex_instr *tex, nir_def *i, nir_def *j, nir_def *w, nir_def *h,
           nir_def *layer, nir_def *level, nir_def *cmp)
{
   nir_tex_instr *r = nir_tex_instr_create(b->shader, cmp ? 3 : 2);
   nir_def *s = nir_fdiv(b, nir_fadd_imm(b, i, 0.5f), w);
   nir_def *t = nir_fdiv(b, nir_fadd_imm(b, j, 0.5f), h);

   r->op = nir_texop_txl;
   r->backend_flags = SGX_TEX_POINT;
   r->sampler_dim = tex->sampler_dim;
   r->is_array = tex->is_array;
   r->dest_type = tex->dest_type;
   r->texture_index = tex->texture_index;
   r->sampler_index = tex->sampler_index;
   r->coord_components = layer ? 3 : 2;
   r->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                   layer ? nir_vec3(b, s, t, layer) : nir_vec2(b, s, t));
   r->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, level);
   if (cmp) {
      r->is_shadow = true;
      r->src[2] = nir_tex_src_for_ssa(nir_tex_src_comparator, cmp);
   }
   nir_def_init(&r->instr, &r->def, 4, 32);
   nir_builder_instr_insert(b, &r->instr);
   return &r->def;
}

/* The unit's border colour as a read of it returns a texel (SGX_SA_TEX_BORDER) */
static nir_def *
border_color(nir_builder *b, nir_tex_instr *tex)
{
   nir_tex_instr *q = nir_tex_instr_create(b->shader, 0);

   q->op = nir_texop_custom_border_color_agx;
   q->sampler_dim = tex->sampler_dim;
   q->dest_type = tex->dest_type;
   q->texture_index = tex->texture_index;
   q->sampler_index = tex->sampler_index;
   nir_def_init(&q->instr, &q->def, 4, 32);
   nir_builder_instr_insert(b, &q->instr);
   return &q->def;
}

/* What a read returns for a border texel: the border colour, or for a shadow read (reference
 * cmp) the colour's red compared and put in the view's lanes as nir_lower_tex_shadow (after)
 * does a texel's */
static nir_def *
border_texel(nir_builder *b, const struct sgx_key *key, nir_tex_instr *tex, nir_def *cmp)
{
   const uint8_t *w = key->tex.swizzle[tex->texture_index];
   const uint8_t f = key->tex.compare[tex->texture_index];
   nir_def *c = border_color(b, tex), *r, *lane[6], *v[4];

   if (!cmp)
      return c;
   if (!key->tex.shadow_float)
      cmp = nir_fsat(b, cmp);
   r = nir_b2f32(b, nir_compare_func(b, f ? (enum compare_func)(f - 1) : COMPARE_FUNC_ALWAYS, cmp,
                                     nir_channel(b, c, 0)));
   lane[0] = r;
   lane[1] = lane[2] = lane[4] = nir_imm_float(b, 0.0f);
   lane[3] = lane[5] = nir_imm_float(b, 1.0f);
   for (unsigned i = 0; i < 4; i++)
      v[i] = lane[w[0] ? w[i] - 1 : i];
   return nir_vec(b, v, 4);
}

/* texel as read at (i, j) of a w x h level, i and j not wrapped: border where they are past a
 * bordered axis' ends (SGX_NPOT_S_BORDER, T; border NULL: none) */
static nir_def *
border_mix(nir_builder *b, uint16_t k, nir_def *border, nir_def *i, nir_def *j, nir_def *w,
           nir_def *h, nir_def *texel)
{
   nir_def *out;

   if (!border)
      return texel;
   out = nir_imm_false(b);
   if (k & SGX_NPOT_S_BORDER)
      out = nir_ior(b, out, nir_ior(b, nir_flt_imm(b, i, 0.0f), nir_fge(b, i, w)));
   if (k & SGX_NPOT_T_BORDER)
      out = nir_ior(b, out, nir_ior(b, nir_flt_imm(b, j, 0.0f), nir_fge(b, j, h)));
   return nir_bcsel(b, out, nir_trim_vector(b, border, texel->num_components), texel);
}

/*
 * Software 4-tap (or 1-tap nearest) read of one level of a non-power-of-two
 * texture at (s, t): the level's size floor(size0 / 2^level), the nearest
 * texel or the four around (s, t) wrapped and mixed.
 */
static nir_def *
npot_level_read_sw(nir_builder *b, nir_tex_instr *tex, uint16_t k, nir_def *st, nir_def *off,
                   nir_def *layer, nir_def *level, nir_def *size0, nir_def *linear,
                   bool all_linear, nir_def *cmp, nir_def *border)
{
   const enum sgx_wrap ws = npot_axis_wrap(k, false), wt = npot_axis_wrap(k, true);
   nir_def *w = level_size(b, nir_channel(b, size0, 0), level);
   nir_def *h = level_size(b, nir_channel(b, size0, 1), level);
   nir_def *u = nir_fmul(b, nir_channel(b, st, 0), w);
   nir_def *v = nir_fmul(b, nir_channel(b, st, 1), h);
   nir_def *iu, *jv, *in, *jn, *i0, *j0, *i1, *j1, *fu, *fv, *t00, *t10, *row0, *t01, *t11, *row1;
   /* a border's indices unwrapped (border_mix): kept only where there is one, so a read
    * without wraps its indices once, before the nearest texel's pick (DevKit vk16: the
    * picks between unwrapped indices took 72 registers where these took 62, and the
    * spilled program of dEQP's 2d_array mirror cases stopped the GPU) */
   nir_def *bi0 = NULL, *bj0 = NULL, *bi1 = NULL, *bj1 = NULL;

   if (off) {
      u = nir_fadd(b, u, nir_i2f32(b, nir_channel(b, off, 0)));
      v = nir_fadd(b, v, nir_i2f32(b, nir_channel(b, off, 1)));
   }
   iu = nir_ffloor(b, u);
   in = wrap_index(b, iu, w, ws);
   jv = nir_ffloor(b, v);
   jn = wrap_index(b, jv, h, wt);
   if (!linear && !all_linear)
      return border_mix(b, k, border, iu, jv, w, h,
                        texel_read(b, tex, in, jn, w, h, layer, level, cmp));
   u = nir_fadd_imm(b, u, -0.5f);
   v = nir_fadd_imm(b, v, -0.5f);
   i0 = nir_ffloor(b, u);
   j0 = nir_ffloor(b, v);
   fu = nir_fsub(b, u, i0);
   fv = nir_fsub(b, v, j0);
   if (border) {
      bi0 = i0;
      bj0 = j0;
      bi1 = nir_fadd_imm(b, i0, 1.0f);
      bj1 = nir_fadd_imm(b, j0, 1.0f);
   }
   i1 = wrap_index(b, nir_fadd_imm(b, i0, 1.0f), w, ws);
   j1 = wrap_index(b, nir_fadd_imm(b, j0, 1.0f), h, wt);
   i0 = wrap_index(b, i0, w, ws);
   j0 = wrap_index(b, j0, h, wt);
   if (!all_linear) {
      /* the nearest texel where the filter is */
      nir_def *on = nir_fneu(b, linear, nir_imm_float(b, 0.0f));

      i0 = nir_bcsel(b, on, i0, in);
      i1 = nir_bcsel(b, on, i1, in);
      j0 = nir_bcsel(b, on, j0, jn);
      j1 = nir_bcsel(b, on, j1, jn);
      if (border) {
         bi0 = nir_bcsel(b, on, bi0, iu);
         bi1 = nir_bcsel(b, on, bi1, iu);
         bj0 = nir_bcsel(b, on, bj0, jv);
         bj1 = nir_bcsel(b, on, bj1, jv);
      }
      fu = nir_bcsel(b, on, fu, nir_imm_float(b, 0.0f));
      fv = nir_bcsel(b, on, fv, nir_imm_float(b, 0.0f));
   }
   /* Reduce row0 before fetching row1 to keep peak live registers low. */
   t00 = border_mix(b, k, border, bi0, bj0, w, h,
                    texel_read(b, tex, i0, j0, w, h, layer, level, cmp));
   t10 = border_mix(b, k, border, bi1, bj0, w, h,
                    texel_read(b, tex, i1, j0, w, h, layer, level, cmp));
   row0 = lerp(b, t00, t10, fu);
   t01 = border_mix(b, k, border, bi0, bj1, w, h,
                    texel_read(b, tex, i0, j1, w, h, layer, level, cmp));
   t11 = border_mix(b, k, border, bi1, bj1, w, h,
                    texel_read(b, tex, i1, j1, w, h, layer, level, cmp));
   row1 = lerp(b, t01, t11, fu);
   return lerp(b, row0, row1, fv);
}

static nir_def *
npot_hw_txl(nir_builder *b, nir_tex_instr *tex, nir_def *st, nir_def *level)
{
   nir_tex_instr *hw = nir_tex_instr_create(b->shader, 2);

   hw->op = nir_texop_txl;
   hw->sampler_dim = tex->sampler_dim;
   hw->dest_type = tex->dest_type;
   hw->texture_index = tex->texture_index;
   hw->sampler_index = tex->sampler_index;
   hw->coord_components = 2;
   hw->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, st);
   hw->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, level);
   nir_def_init(&hw->instr, &hw->def, 4, 32);
   nir_builder_instr_insert(b, &hw->instr);
   return &hw->def;
}

/*
 * One level of a non-power-of-two texture at (s, t): uses hardware bilinear
 * txl(st, level) for CLAMP_TO_EDGE and for interior pixels of REPEAT/MIRROR
 * (branching on the 1-texel wrap seam at the level's w x h dimensions).
 */
static nir_def *
npot_level_read(nir_builder *b, nir_tex_instr *tex, uint16_t k, nir_def *st, nir_def *off,
                nir_def *layer, nir_def *level, nir_def *size0, nir_def *linear, bool all_linear,
                nir_def *cmp, nir_def *border)
{
   if (all_linear && !cmp && !off && !layer && !border &&
       !(k & (SGX_NPOT_STRIDED | SGX_NPOT_S_MIRROR_ONCE | SGX_NPOT_T_MIRROR_ONCE))) {
      const bool wrap_s = (k & (SGX_NPOT_S_REPEAT | SGX_NPOT_S_MIRROR)) != 0;
      const bool wrap_t = (k & (SGX_NPOT_T_REPEAT | SGX_NPOT_T_MIRROR)) != 0;

      if (!wrap_s && !wrap_t)
         return npot_hw_txl(b, tex, st, level);

      nir_def *on_seam = nir_imm_false(b);
      if (wrap_s) {
         nir_def *w = level_size(b, nir_channel(b, size0, 0), level);
         nir_def *fs = nir_ffract(b, nir_channel(b, st, 0));
         nir_def *hs = nir_fdiv(b, nir_imm_float(b, 0.52f), w);
         on_seam = nir_ior(b, on_seam,
                           nir_ior(b, nir_flt(b, fs, hs),
                                   nir_flt(b, nir_fsub(b, nir_imm_float(b, 1.0f), hs), fs)));
      }
      if (wrap_t) {
         nir_def *h = level_size(b, nir_channel(b, size0, 1), level);
         nir_def *ft = nir_ffract(b, nir_channel(b, st, 1));
         nir_def *ht = nir_fdiv(b, nir_imm_float(b, 0.52f), h);
         on_seam = nir_ior(b, on_seam,
                           nir_ior(b, nir_flt(b, ft, ht),
                                   nir_flt(b, nir_fsub(b, nir_imm_float(b, 1.0f), ht), ft)));
      }
      nir_if *nif = nir_push_if(b, on_seam);
      nif->control = nir_selection_control_dont_flatten;
      nir_def *seam_val = npot_level_read_sw(b, tex, k, st, NULL, NULL, level, size0, NULL, true,
                                             NULL, NULL);
      nir_push_else(b, nif);
      nir_def *hw_val = npot_hw_txl(b, tex, st, level);
      nir_pop_if(b, nif);
      return nir_if_phi(b, seam_val, hw_val);
   }
   return npot_level_read_sw(b, tex, k, st, off, layer, level, size0, linear, all_linear, cmp,
                             border);
}

/* Match sgx_vec.cpp PdsTexInput(): true when a 2D FS nir_texop_tex can be
 * promoted to a non-dependent hardware PDS DOUTT (F16) read. */
static bool
npot_pds_tex_eligible(nir_shader *s, const struct sgx_key *key, nir_tex_instr *tex, nir_def *coord)
{
   if (s->info.stage != MESA_SHADER_FRAGMENT || tex->op != nir_texop_tex ||
       tex->sampler_dim != GLSL_SAMPLER_DIM_2D || tex->is_array || tex->is_shadow ||
       tex->texture_index >= SGX_MAX_SAMPLERS ||
       key->tex.tex_kind[tex->texture_index] > SGX_TEX_WIDE)
      return false;
   nir_instr *p = nir_def_instr(coord);
   if (p->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(p);
      nir_def *from = alu->src[0].src.ssa;
      if (alu->op == nir_op_mov && alu->src[0].swizzle[0] == 0 &&
          alu->src[0].swizzle[1] == 1) {
         p = nir_def_instr(from);
      } else if (alu->op == nir_op_vec2 && alu->src[1].src.ssa == from &&
                 alu->src[0].swizzle[0] == 0 && alu->src[1].swizzle[0] == 1) {
         p = nir_def_instr(from);
      } else {
         return false;
      }
   }
   if (p->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_instr *in = nir_instr_as_intrinsic(p);
   if (in->intrinsic != nir_intrinsic_load_input || nir_intrinsic_component(in) != 0 ||
       in->num_components < 2 || !nir_src_is_const(in->src[0]))
      return false;
   const unsigned loc = (unsigned)nir_intrinsic_base(in) + nir_src_as_uint(in->src[0]);
   nir_foreach_shader_in_variable(var, s) {
      if (var->data.driver_location == loc)
         return var->data.location != VARYING_SLOT_POS &&
                var->data.location != VARYING_SLOT_PNTC &&
                var->data.location != VARYING_SLOT_FACE;
   }
   return false;
}

/*
 * A nearest-filtered read with a border (SGX_NPOT_S_BORDER, T): the texel it takes is past the
 * level's ends exactly where its coordinate is below 0 or from 1 on, at every level, so the
 * read stays the hardware's (clamped to the edge) and the border colour replaces it there.
 * Texel offsets are in the coordinate already (lower_offset_fetch).
 */
static bool
border_select(nir_builder *b, const struct sgx_key *key, nir_tex_instr *tex, uint16_t k)
{
   const int ci = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   const int ri = nir_tex_instr_src_index(tex, nir_tex_src_comparator);
   nir_def *c, *one, *border, *r;

   assert(nir_tex_instr_src_index(tex, nir_tex_src_offset) < 0);
   b->cursor = nir_before_instr(&tex->instr);
   c = tex->src[ci].src.ssa;
   one = nir_imm_float(b, 1.0f);
   border = border_texel(b, key, tex, ri >= 0 ? tex->src[ri].src.ssa : NULL);
   b->cursor = nir_after_instr(&tex->instr);
   r = border_mix(b, k, border, nir_channel(b, c, 0), nir_channel(b, c, 1), one, one, &tex->def);
   nir_def_rewrite_uses_after(&tex->def, r);
   return true;
}

static bool
lower_npot_wrap_instr(nir_builder *b, nir_tex_instr *tex, void *data)
{
   const struct sgx_key *key = data;
   const int ci = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   const int oi = nir_tex_instr_src_index(tex, nir_tex_src_offset);
   const int ri = nir_tex_instr_src_index(tex, nir_tex_src_comparator);
   uint16_t k;
   bool all_linear;
   nir_def *coord, *st, *layer, *off, *size, *lambda, *q, *mag, *linear = NULL, *res, *l0, *cmp;
   nir_def *border;

   if (tex->sampler_dim != GLSL_SAMPLER_DIM_2D || tex->texture_index >= SGX_MAX_SAMPLERS ||
       (tex->op != nir_texop_tex && tex->op != nir_texop_txb && tex->op != nir_texop_txl &&
        tex->op != nir_texop_txd) || ci < 0 ||
       (tex->backend_flags & (SGX_TEX_POINT | SGX_TEX_FETCH)))
      return false;
   k = key->tex.npot_wrap[tex->texture_index];
   if (!k)
      return false;
   /* an integer texture is complete with nearest filters only (ES 3.0
    * 3.8.13), which the hardware wraps right; on a strided view it clamps,
    * but the program's reads of one (stencil texturing's D24S8, S8 and
    * D32F_S8 2D views) read rows apart (ga4, ga5: stripes where ga3 passed).
    * A border on nearest reads the hardware wraps: the read and the colour
    * where the coordinate is past the ends */
   if ((k & (SGX_NPOT_S_BORDER | SGX_NPOT_T_BORDER)) &&
       (nir_alu_type_get_base_type(tex->dest_type) != nir_type_float ||
        (!(k & (SGX_NPOT_MAG_LINEAR | SGX_NPOT_MIN_LINEAR)) &&
         !((k & SGX_NPOT_STRIDED) &&
           (k & (SGX_NPOT_S_REPEAT | SGX_NPOT_S_MIRROR | SGX_NPOT_S_MIRROR_ONCE |
                 SGX_NPOT_T_REPEAT | SGX_NPOT_T_MIRROR | SGX_NPOT_T_MIRROR_ONCE))))))
      return border_select(b, key, tex, k);
   if (nir_alu_type_get_base_type(tex->dest_type) != nir_type_float)
      return false;
   /* a shadow read's texels each compared (nir_lower_tex_shadow, after), then filtered */
   cmp = ri >= 0 ? tex->src[ri].src.ssa : NULL;
   all_linear = (k & SGX_NPOT_MAG_LINEAR) && (k & SGX_NPOT_MIN_LINEAR);
   b->cursor = nir_before_instr(&tex->instr);
   coord = tex->src[ci].src.ssa;
   st = nir_trim_vector(b, coord, 2);
   layer = tex->is_array ? nir_channel(b, coord, 2) : NULL;
   off = oi >= 0 ? tex->src[oi].src.ssa : NULL;
   size = nir_trim_vector(b, tex_query(b, tex, nir_texop_txs, tex->is_array ? 3 : 2), 2);
   /* Single-level non-strided non-border LINEAR NPOT texture with REPEAT/MIRROR:
    * hardware bilinear filtering on TEX_TYPE_LINEAR is exact on every interior pixel
    * and only mis-blends along the 1-texel wrap seam (textures.md). Branch on the
    * seam so ~99% of pixels take 1 hardware bilinear read (or a zero-latency PDS
    * non-dependent F16 DOUTT when sampled directly from a varying) instead of 4 point reads. */
   if (all_linear && !cmp && !off && !tex->is_array &&
       !(k & (SGX_NPOT_S_BORDER | SGX_NPOT_T_BORDER | SGX_NPOT_STRIDED |
              SGX_NPOT_MIP_NEAREST | SGX_NPOT_MIP_LINEAR |
              SGX_NPOT_S_MIRROR_ONCE | SGX_NPOT_T_MIRROR_ONCE)) &&
       (tex->op == nir_texop_tex || tex->op == nir_texop_txl)) {
      nir_def *on_seam = nir_imm_false(b);

      if (k & (SGX_NPOT_S_REPEAT | SGX_NPOT_S_MIRROR)) {
         nir_def *fs = nir_ffract(b, nir_channel(b, st, 0));
         nir_def *hs = nir_fdiv(b, nir_imm_float(b, 0.52f), nir_channel(b, size, 0));
         nir_def *ss = nir_ior(b, nir_flt(b, fs, hs),
                               nir_flt(b, nir_fsub(b, nir_imm_float(b, 1.0f), hs), fs));
         on_seam = nir_ior(b, on_seam, ss);
      }
      if (k & (SGX_NPOT_T_REPEAT | SGX_NPOT_T_MIRROR)) {
         nir_def *ft = nir_ffract(b, nir_channel(b, st, 1));
         nir_def *ht = nir_fdiv(b, nir_imm_float(b, 0.52f), nir_channel(b, size, 1));
         nir_def *st_seam = nir_ior(b, nir_flt(b, ft, ht),
                                    nir_flt(b, nir_fsub(b, nir_imm_float(b, 1.0f), ht), ft));
         on_seam = nir_ior(b, on_seam, st_seam);
      }
      const bool pds_ok = npot_pds_tex_eligible(b->shader, key, tex, coord);
      nir_if *nif = nir_push_if(b, on_seam);
      nif->control = nir_selection_control_dont_flatten;
      nir_def *seam_val = npot_level_read_sw(b, tex, k, st, NULL, NULL,
                                             nir_imm_float(b, 0.0f), size, NULL, true, NULL, NULL);
      nir_push_else(b, nif);
      nir_def *hw_val;
      if (pds_ok) {
         nir_tex_instr *hw = nir_tex_instr_create(b->shader, 1);
         hw->op = nir_texop_tex;
         hw->sampler_dim = tex->sampler_dim;
         hw->dest_type = tex->dest_type;
         hw->texture_index = tex->texture_index;
         hw->sampler_index = tex->sampler_index;
         hw->coord_components = 2;
         hw->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                          coord->num_components == 2 ? coord : st);
         nir_def_init(&hw->instr, &hw->def, 4, 32);
         nir_builder_instr_insert(b, &hw->instr);
         hw_val = &hw->def;
      } else {
         hw_val = npot_hw_txl(b, tex, st, nir_imm_float(b, 0.0f));
      }
      nir_pop_if(b, nif);
      res = nir_if_phi(b, seam_val, hw_val);
      nir_def_replace(&tex->def, nir_trim_vector(b, res, tex->def.num_components));
      return true;
   }
   q = nir_fadd_imm(b, tex_query(b, tex, nir_texop_query_levels, 1), -1.0f);
   const uint8_t lod_lim = key->tex.tex3d_lod[tex->texture_index];
   nir_def *lambda_raw = read_lambda(
      b, tex, coord, size, 2, (k & SGX_NPOT_MAX_LOD_POS) ? (uint8_t)(lod_lim & 0xf) : lod_lim,
      (k & SGX_NPOT_LOD_BIAS) != 0);
   lambda = (k & SGX_NPOT_MAX_LOD_POS) ? nir_fmin(b, lambda_raw, nir_imm_float(b, 0.0f)) : lambda_raw;
   border = k & (SGX_NPOT_S_BORDER | SGX_NPOT_T_BORDER) ? border_texel(b, key, tex, cmp) : NULL;
   /* magnified at lambda <= 0, as the hardware's reads (ES 2.0's c of 0.5 is not ES 3.0's) */
   mag = nir_fle_imm(b, lambda_raw, 0.0f);
   /* NULL with neither filter linear: the nearest texel alone (npot_level_read) */
   if (!all_linear && (k & (SGX_NPOT_MAG_LINEAR | SGX_NPOT_MIN_LINEAR)))
      linear = nir_b2f32(b, (k & SGX_NPOT_MAG_LINEAR) ? mag : nir_inot(b, mag));
   if (k & SGX_NPOT_MIP_LINEAR) {
      nir_def *lc = nir_fmin(b, nir_fmax(b, lambda, nir_imm_float(b, 0.0f)), q);
      nir_def *l1, *fl, *v0;

      l0 = nir_bcsel(b, mag, nir_imm_float(b, 0.0f), nir_ffloor(b, lc));
      l1 = nir_fmin(b, nir_fadd_imm(b, l0, 1.0f), q);
      fl = nir_bcsel(b, mag, nir_imm_float(b, 0.0f), nir_fsub(b, lc, l0));
      v0 = npot_level_read(b, tex, k, st, off, layer, l0, size, linear, all_linear, cmp, border);
      nir_if *nif = nir_push_if(b, nir_flt(b, nir_imm_float(b, 0.0f), fl));
      nif->control = nir_selection_control_dont_flatten;
      nir_def *v1 = npot_level_read(b, tex, k, st, off, layer, l1, size, linear, all_linear, cmp,
                                    border);
      nir_def *blended = lerp(b, v0, v1, fl);
      nir_pop_if(b, nif);
      res = nir_if_phi(b, blended, v0);
   } else {
      if (k & SGX_NPOT_MIP_NEAREST) {
         /* ceil(lambda + 0.5) - 1 */
         nir_def *n = nir_fadd_imm(b, nir_fneg(b, nir_ffloor(b, nir_fneg(b,
                                   nir_fadd_imm(b, lambda, 0.5f)))), -1.0f);

         l0 = nir_bcsel(b, mag, nir_imm_float(b, 0.0f),
                        nir_fmin(b, nir_fmax(b, n, nir_imm_float(b, 0.0f)), q));
      } else {
         l0 = nir_imm_float(b, 0.0f);
      }
      res = npot_level_read(b, tex, k, st, off, layer, l0, size, linear, all_linear, cmp, border);
   }
   nir_def_replace(&tex->def, nir_trim_vector(b, res, tex->def.num_components));
   return true;
}

/*
 * A multisampled texture's reads (ES 3.1): its view holds level 0's samples as texels, a
 * pixel's samples its sx x sy block (psp2sgx_resource.h samples_kept; ZLS's depth alike), so
 * texelFetch of sample s at p is a point read of texel p x (sx, sy) + (s % sx, s / sx), and
 * textureSize is the view's size over the grid.
 */
static bool
lower_ms_instr(nir_builder *b, nir_tex_instr *tex, void *data)
{
   const struct sgx_key *key = data;
   nir_def *size, *p, *s, *i, *j, *r;
   unsigned sx, sy;

   if (tex->sampler_dim != GLSL_SAMPLER_DIM_MS)
      return false;
   assert(tex->texture_index < SGX_MAX_SAMPLERS);
   sx = key->tex.ms4 & (1u << tex->texture_index) ? 2 : 1;
   sy = key->tex.ms4 & (1u << tex->texture_index) || key->tex.ms2 & (1u << tex->texture_index) ?
        2 : 1;
   b->cursor = nir_before_instr(&tex->instr);
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   size = base_size(b, tex, tex->is_array ? 3 : 2);
   if (tex->op == nir_texop_txs) {
      /* an array's layers as they are */
      r = nir_vec2(b, nir_ishr_imm(b, nir_channel(b, size, 0), sx - 1),
                   nir_ishr_imm(b, nir_channel(b, size, 1), sy - 1));
      if (tex->is_array)
         r = nir_vec3(b, nir_channel(b, r, 0), nir_channel(b, r, 1), nir_channel(b, size, 2));
      nir_def_replace(&tex->def, nir_trim_vector(b, r, tex->def.num_components));
      return true;
   }
   assert(tex->op == nir_texop_txf_ms);
   p = tex->src[nir_tex_instr_src_index(tex, nir_tex_src_coord)].src.ssa;
   s = tex->src[nir_tex_instr_src_index(tex, nir_tex_src_ms_index)].src.ssa;
   i = nir_imul_imm(b, nir_channel(b, p, 0), sx);
   j = nir_imul_imm(b, nir_channel(b, p, 1), sy);
   if (sx == 2) {
      i = nir_iadd(b, i, nir_iand_imm(b, s, 1));
      j = nir_iadd(b, j, nir_ishr_imm(b, s, 1));
   } else if (sy == 2) {
      j = nir_iadd(b, j, s);
   }
   size = nir_i2f32(b, size);
   r = texel_read(b, tex, nir_i2f32(b, i), nir_i2f32(b, j), nir_channel(b, size, 0),
                  nir_channel(b, size, 1),
                  tex->is_array ? nir_i2f32(b, nir_channel(b, p, 2)) : NULL,
                  nir_imm_float(b, 0.0f), NULL);
   nir_def_replace(&tex->def, nir_trim_vector(b, r, tex->def.num_components));
   return true;
}

bool
sgx_nir_lower_ms(nir_shader *s, const struct sgx_key *key)
{
   if (!nir_shader_tex_pass(s, lower_ms_instr, nir_metadata_control_flow, (void *)key))
      return false;
   optimize(s, false);
   NIR_PASS(_, s, nir_opt_dce);
   return true;
}

/* ---- images (ES 3.1, compute) ---- */

/*
 * A compute program's images as loads and stores of their texels in memory: the texture
 * unit stores nothing, and the program's own loads see its stores (past the caches,
 * sgx_vec.cpp GlobalLoad). Image i is described by two vec4 uniforms after the dispatch's
 * (`slot`, psp2sgx_compute.c): slot + 1 + 2i (the level's first layer, row stride, layer
 * stride, plane offset | twiddled) and slot + 2 + 2i (width, height, layers, the end of
 * its buffer). A texel is at base + z x layer stride + y x row stride + x x its bytes, in
 * a twiddled cube face at its Morton index (y in the low bit, the Vita emulator
 * docs/sgx/textures.md); a 16-byte texel's B and A are the plane offset further. A texel
 * outside the image reads as zero and is not written (ES 3.1 8.22). Formats are the
 * declared ones (ES 3.1 requires a format on every image), converted with 32-bit integer
 * operations.
 */

static nir_def *
image_uniform(nir_builder *b, unsigned slot, unsigned i, unsigned k)
{
   return nir_load_uniform(b, 4, 32, nir_imm_int(b, 0), .base = slot + 1 + 2 * i + k,
                           .range = 1, .dest_type = nir_type_uint32);
}

/* x's low 16 bits to the even bits */
static nir_def *
morton_spread(nir_builder *b, nir_def *x)
{
   x = nir_iand_imm(b, nir_ior(b, x, nir_ishl_imm(b, x, 8)), 0x00ff00ff);
   x = nir_iand_imm(b, nir_ior(b, x, nir_ishl_imm(b, x, 4)), 0x0f0f0f0f);
   x = nir_iand_imm(b, nir_ior(b, x, nir_ishl_imm(b, x, 2)), 0x33333333);
   return nir_iand_imm(b, nir_ior(b, x, nir_ishl_imm(b, x, 1)), 0x55555555);
}

/* The texel's address (its first plane), and in *inside whether the image has it; bytes a
 * plane's of a texel of `words` words; `face`: the unit holds one face of a twiddled cube,
 * read as a 2D image */
static nir_def *
image_texel(nir_builder *b, nir_intrinsic_instr *in, nir_def *p, nir_def *s, unsigned bytes,
            unsigned words, bool face, nir_def **inside)
{
   const enum glsl_sampler_dim dim = nir_intrinsic_image_dim(in);
   const bool buf = dim == GLSL_SAMPLER_DIM_BUF;
   const bool layered = !buf && (dim != GLSL_SAMPLER_DIM_2D || nir_intrinsic_image_array(in));
   nir_def *coord = in->src[1].ssa;
   /* a buffer's texels in one row (image_uniforms: a height of 1) */
   nir_def *x = nir_channel(b, coord, 0), *y = buf ? nir_imm_int(b, 0) : nir_channel(b, coord, 1);
   nir_def *z = layered ? nir_channel(b, coord, 2) : nir_imm_int(b, 0);
   nir_def *off;

   *inside = nir_iand(b, nir_ult(b, x, nir_channel(b, s, 0)), nir_ult(b, y, nir_channel(b, s, 1)));
   if (layered)
      *inside = nir_iand(b, *inside, nir_ult(b, z, nir_channel(b, s, 2)));
   /* a buffer's 16-byte texels are whole, their second half where a plane would be: 16 a
    * texel, not a plane's 8 */
   off = nir_iadd(b, nir_imul(b, y, nir_channel(b, p, 1)),
                  nir_imul_imm(b, x, buf && bytes == 8 && words == 4 ? 16 : bytes));
   if (dim == GLSL_SAMPLER_DIM_CUBE || face) {
      nir_def *m = nir_ior(b, morton_spread(b, y), nir_ishl_imm(b, morton_spread(b, x), 1));

      off = face ? nir_imul_imm(b, m, bytes)
                 : nir_bcsel(b, nir_ine_imm(b, nir_iand_imm(b, nir_channel(b, p, 3), 1), 0),
                             nir_imul_imm(b, m, bytes), off);
   }
   return nir_iadd(b, nir_iadd(b, nir_channel(b, p, 0), nir_imul(b, z, nir_channel(b, p, 2))),
                   off);
}

/* n words (1 or 2) at `at`: the load fetches four, so from the buffer's last 16 bytes when
 * fewer are left (nothing is mapped past a buffer), the texel's words picked from them */
static void
image_load_words(nir_builder *b, nir_def *at, nir_def *end, unsigned n, nir_def **out)
{
   nir_def *from = nir_umin(b, at, nir_iadd_imm(b, end, -16));
   nir_def *v = nir_load_global(b, 4, 32, from, .align_mul = 4);
   nir_def *k = nir_ushr_imm(b, nir_isub(b, at, from), 2);

   for (unsigned c = 0; c < n; c++) {
      nir_def *r = nir_channel(b, v, c);

      for (unsigned j = 1; j + n <= 4; j++)
         r = nir_bcsel(b, nir_ieq_imm(b, k, j), nir_channel(b, v, c + j), r);
      out[c] = r;
   }
}

/* The half in h's low 16 bits as a float */
static nir_def *
half_to_float(nir_builder *b, nir_def *h)
{
   nir_def *em = nir_iand_imm(b, h, 0x7fff);
   nir_def *sign = nir_ishl_imm(b, nir_iand_imm(b, h, 0x8000), 16);
   nir_def *normal = nir_iadd_imm(b, nir_ishl_imm(b, em, 13), 0x38000000);
   nir_def *special = nir_ior_imm(b, nir_ishl_imm(b, em, 13), 0x7f800000);
   nir_def *small = nir_fmul_imm(b, nir_u2f32(b, em), 1.0f / 16777216.0f);

   return nir_ior(b, sign, nir_bcsel(b, nir_ult_imm(b, em, 0x400), small,
                                     nir_bcsel(b, nir_uge_imm(b, em, 0x7c00), special, normal)));
}

/* f as a half (in the low 16 bits), rounded to the nearest */
static nir_def *
float_to_half(nir_builder *b, nir_def *f)
{
   nir_def *sign = nir_iand_imm(b, nir_ushr_imm(b, f, 16), 0x8000);
   nir_def *a = nir_iand_imm(b, f, 0x7fffffff);
   /* the exponent rebiased, the mantissa rounded to even; past the largest half, infinity */
   nir_def *normal = nir_ushr_imm(b, nir_iadd(b, nir_iadd_imm(b, a, 0xfff - 0x38000000),
                                              nir_iand_imm(b, nir_ushr_imm(b, a, 13), 1)), 13);
   nir_def *small = nir_f2u32(b, nir_fadd_imm(b, nir_fmul_imm(b, a, 16777216.0f), 0.5f));
   nir_def *h = nir_bcsel(b, nir_ult_imm(b, a, 0x38800000), small, nir_umin_imm(b, normal, 0x7c00));

   return nir_ior(b, sign, nir_bcsel(b, nir_ult_imm(b, a, 0x7f800001), h, nir_imm_int(b, 0x7e00)));
}

/* packHalf2x16, unpackHalf2x16 (SPIR-V's; GL's compiler lowers them before NIR) and
 * OpQuantizeToF16 in integer operations: the translation has no 16-bit floats. A quantized
 * value under the smallest normal half is zero of its sign (nir_opcodes.py) */
static bool
lower_half_pack(nir_builder *b, nir_alu_instr *alu, void *data)
{
   nir_def *v, *r, *c[NIR_MAX_VEC_COMPONENTS];

   if (alu->op != nir_op_pack_half_2x16 && alu->op != nir_op_unpack_half_2x16 &&
       alu->op != nir_op_fquantize2f16)
      return false;
   b->cursor = nir_before_instr(&alu->instr);
   v = nir_ssa_for_alu_src(b, alu, 0);
   if (alu->op == nir_op_pack_half_2x16) {
      r = nir_ior(b, float_to_half(b, nir_channel(b, v, 0)),
                  nir_ishl_imm(b, float_to_half(b, nir_channel(b, v, 1)), 16));
   } else if (alu->op == nir_op_unpack_half_2x16) {
      r = nir_vec2(b, half_to_float(b, nir_iand_imm(b, v, 0xffff)),
                   half_to_float(b, nir_ushr_imm(b, v, 16)));
   } else {
      assert(v->bit_size == 32);
      for (unsigned i = 0; i < v->num_components; i++) {
         nir_def *x = nir_channel(b, v, i);

         c[i] = nir_bcsel(b, nir_flt_imm(b, nir_fabs(b, x), 1.0 / 16384.0),
                          nir_iand_imm(b, x, 0x80000000u),
                          half_to_float(b, float_to_half(b, x)));
      }
      r = nir_vec(b, c, v->num_components);
   }
   nir_def_replace(&alu->def, r);
   return true;
}

static bool
lower_half_packing(nir_shader *s)
{
   return nir_shader_alu_pass(s, lower_half_pack, nir_metadata_control_flow, NULL);
}

static nir_def *
byte_of(nir_builder *b, nir_def *w, unsigned c, bool sign)
{
   return sign ? nir_ishr_imm(b, nir_ishl_imm(b, w, 24 - 8 * c), 24)
               : nir_iand_imm(b, nir_ushr_imm(b, w, 8 * c), 0xff);
}

static nir_def *
half_of(nir_builder *b, nir_def *w, unsigned c, bool sign)
{
   return sign ? nir_ishr_imm(b, c ? w : nir_ishl_imm(b, w, 16), 16)
               : (c ? nir_ushr_imm(b, w, 16) : nir_iand_imm(b, w, 0xffff));
}

/* The words of a texel of format f as its vec4 */
static nir_def *
image_unpack(nir_builder *b, enum pipe_format f, nir_def **w)
{
   nir_def *c[4];

   switch (f) {
   case PIPE_FORMAT_R32_FLOAT:
      return nir_vec4(b, w[0], nir_imm_float(b, 0.0f), nir_imm_float(b, 0.0f),
                      nir_imm_float(b, 1.0f));
   case PIPE_FORMAT_R32_UINT:
   case PIPE_FORMAT_R32_SINT:
      return nir_vec4(b, w[0], nir_imm_int(b, 0), nir_imm_int(b, 0), nir_imm_int(b, 1));
   case PIPE_FORMAT_R32G32_FLOAT:
      return nir_vec4(b, w[0], w[1], nir_imm_float(b, 0.0f), nir_imm_float(b, 1.0f));
   case PIPE_FORMAT_R32G32_UINT:
   case PIPE_FORMAT_R32G32_SINT:
      return nir_vec4(b, w[0], w[1], nir_imm_int(b, 0), nir_imm_int(b, 1));
   case PIPE_FORMAT_R32G32B32A32_FLOAT:
   case PIPE_FORMAT_R32G32B32A32_UINT:
   case PIPE_FORMAT_R32G32B32A32_SINT:
      return nir_vec(b, w, 4);
   case PIPE_FORMAT_R16G16B16A16_FLOAT:
      for (unsigned i = 0; i < 4; i++)
         c[i] = half_to_float(b, half_of(b, w[i / 2], i & 1, false));
      return nir_vec(b, c, 4);
   case PIPE_FORMAT_R16G16B16A16_UINT:
   case PIPE_FORMAT_R16G16B16A16_SINT:
      for (unsigned i = 0; i < 4; i++)
         c[i] = half_of(b, w[i / 2], i & 1, f == PIPE_FORMAT_R16G16B16A16_SINT);
      return nir_vec(b, c, 4);
   case PIPE_FORMAT_R8G8B8A8_UNORM:
      for (unsigned i = 0; i < 4; i++)
         c[i] = nir_fmul_imm(b, nir_u2f32(b, byte_of(b, w[0], i, false)), 1.0f / 255.0f);
      return nir_vec(b, c, 4);
   case PIPE_FORMAT_R8G8B8A8_SNORM:
      for (unsigned i = 0; i < 4; i++)
         c[i] = nir_fmax(b, nir_fmul_imm(b, nir_i2f32(b, byte_of(b, w[0], i, true)), 1.0f / 127.0f),
                         nir_imm_float(b, -1.0f));
      return nir_vec(b, c, 4);
   case PIPE_FORMAT_R8G8B8A8_UINT:
   case PIPE_FORMAT_R8G8B8A8_SINT:
      for (unsigned i = 0; i < 4; i++)
         c[i] = byte_of(b, w[0], i, f == PIPE_FORMAT_R8G8B8A8_SINT);
      return nir_vec(b, c, 4);
   default:
      UNREACHABLE("an image format ES 3.1 does not have");
   }
}

/* v (a vec4) as the words of a texel of format f */
static void
image_pack(nir_builder *b, enum pipe_format f, nir_def *v, nir_def **w)
{
   nir_def *c[4];

   for (unsigned i = 0; i < 4; i++)
      c[i] = nir_channel(b, v, i);
   switch (f) {
   case PIPE_FORMAT_R32_FLOAT:
   case PIPE_FORMAT_R32_UINT:
   case PIPE_FORMAT_R32_SINT:
   case PIPE_FORMAT_R32G32_FLOAT:
   case PIPE_FORMAT_R32G32_UINT:
   case PIPE_FORMAT_R32G32_SINT:
   case PIPE_FORMAT_R32G32B32A32_FLOAT:
   case PIPE_FORMAT_R32G32B32A32_UINT:
   case PIPE_FORMAT_R32G32B32A32_SINT:
      for (unsigned i = 0; i < 4; i++)
         w[i] = c[i];
      return;
   case PIPE_FORMAT_R16G16B16A16_FLOAT:
      for (unsigned i = 0; i < 4; i++)
         c[i] = float_to_half(b, c[i]);
      break;
   case PIPE_FORMAT_R16G16B16A16_UINT:
      for (unsigned i = 0; i < 4; i++)
         c[i] = nir_umin_imm(b, c[i], 0xffff);
      break;
   case PIPE_FORMAT_R16G16B16A16_SINT:
      for (unsigned i = 0; i < 4; i++)
         c[i] = nir_iand_imm(b, nir_imin(b, nir_imax(b, c[i], nir_imm_int(b, -32768)),
                                         nir_imm_int(b, 32767)), 0xffff);
      break;
   case PIPE_FORMAT_R8G8B8A8_UNORM:
      /* no fsat: no algebraic pass follows the fragment programs' image lowering */
      for (unsigned i = 0; i < 4; i++)
         c[i] = nir_f2u32(b, nir_fadd_imm(b, nir_fmul_imm(b, nir_fmin(b, nir_fmax(b, c[i],
                                                  nir_imm_float(b, 0.0f)), nir_imm_float(b, 1.0f)),
                                                  255.0f), 0.5f));
      break;
   case PIPE_FORMAT_R8G8B8A8_SNORM:
      for (unsigned i = 0; i < 4; i++) {
         nir_def *s = nir_fmul_imm(b, nir_fmin(b, nir_fmax(b, c[i], nir_imm_float(b, -1.0f)),
                                               nir_imm_float(b, 1.0f)), 127.0f);

         s = nir_fadd(b, s, nir_bcsel(b, nir_fge_imm(b, s, 0.0f), nir_imm_float(b, 0.5f),
                                      nir_imm_float(b, -0.5f)));
         c[i] = nir_iand_imm(b, nir_f2i32(b, s), 0xff);
      }
      break;
   case PIPE_FORMAT_R8G8B8A8_UINT:
      for (unsigned i = 0; i < 4; i++)
         c[i] = nir_umin_imm(b, c[i], 0xff);
      break;
   case PIPE_FORMAT_R8G8B8A8_SINT:
      for (unsigned i = 0; i < 4; i++)
         c[i] = nir_iand_imm(b, nir_imin(b, nir_imax(b, c[i], nir_imm_int(b, -128)),
                                         nir_imm_int(b, 127)), 0xff);
      break;
   default:
      UNREACHABLE("an image format ES 3.1 does not have");
   }
   if (util_format_get_blocksize(f) == 8) {
      w[0] = nir_ior(b, c[0], nir_ishl_imm(b, c[1], 16));
      w[1] = nir_ior(b, c[2], nir_ishl_imm(b, c[3], 16));
   } else {
      w[0] = nir_ior(b, nir_ior(b, c[0], nir_ishl_imm(b, c[1], 8)),
                     nir_ior(b, nir_ishl_imm(b, c[2], 16), nir_ishl_imm(b, c[3], 24)));
   }
}

/* the formats an image of a compute program takes: ES 3.1's (table 8.27) */
bool
sgx_image_format_ok(enum pipe_format f)
{
   switch (f) {
   case PIPE_FORMAT_R32_FLOAT:
   case PIPE_FORMAT_R32_UINT:
   case PIPE_FORMAT_R32_SINT:
   case PIPE_FORMAT_R32G32_FLOAT:      /* Vulkan's: GL ES has no RG32 images */
   case PIPE_FORMAT_R32G32_UINT:
   case PIPE_FORMAT_R32G32_SINT:
   case PIPE_FORMAT_R32G32B32A32_FLOAT:
   case PIPE_FORMAT_R32G32B32A32_UINT:
   case PIPE_FORMAT_R32G32B32A32_SINT:
   case PIPE_FORMAT_R16G16B16A16_FLOAT:
   case PIPE_FORMAT_R16G16B16A16_UINT:
   case PIPE_FORMAT_R16G16B16A16_SINT:
   case PIPE_FORMAT_R8G8B8A8_UNORM:
   case PIPE_FORMAT_R8G8B8A8_SNORM:
   case PIPE_FORMAT_R8G8B8A8_UINT:
   case PIPE_FORMAT_R8G8B8A8_SINT:
      return true;
   default:
      return false;
   }
}

struct image_lower {
   unsigned slot;
   unsigned units;      /* the units it has */
   unsigned faces;      /* the units bound to one face of a twiddled cube */
   const uint16_t *formats;     /* a unit's format for an access with none, or NULL */
};

static bool
image_instr(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   const struct image_lower *l = (const struct image_lower *)data;
   const unsigned slot = l->slot;
   enum pipe_format f;
   unsigned i, bytes, words, n;
   nir_def *p, *s, *at, *inside, *zero, *w[4];
   bool atomic;

   switch (in->intrinsic) {
   case nir_intrinsic_image_load:
   case nir_intrinsic_image_store:
   case nir_intrinsic_image_size:
   case nir_intrinsic_image_samples:
   case nir_intrinsic_image_atomic:
   case nir_intrinsic_image_atomic_swap:
      break;
   default:
      return false;
   }
   /* ES 3.1 indexes arrays of images with constant expressions only */
   if (!nir_src_is_const(in->src[0]) || nir_src_as_uint(in->src[0]) >= l->units)
      return false;
   i = nir_src_as_uint(in->src[0]);
   b->cursor = nir_before_instr(&in->instr);
   p = image_uniform(b, slot, i, 0);
   s = image_uniform(b, slot, i, 1);
   if (in->intrinsic == nir_intrinsic_image_size) {
      nir_def *size = nir_trim_vector(b, s, in->def.num_components);

      /* a cube array's cubes, its layers over 6 */
      if (nir_intrinsic_image_dim(in) == GLSL_SAMPLER_DIM_CUBE && nir_intrinsic_image_array(in))
         size = nir_vector_insert_imm(b, size,
                                      nir_f2u32(b, nir_ffloor(b, nir_fadd_imm(b,
                                         nir_fmul_imm(b, nir_u2f32(b, nir_channel(b, s, 2)),
                                                      1.0f / 6.0f), 0.5f))), 2);
      nir_def_replace(&in->def, size);
      return true;
   }
   if (in->intrinsic == nir_intrinsic_image_samples) {
      nir_def_replace(&in->def, nir_imm_int(b, 1));
      return true;
   }
   f = nir_intrinsic_format(in);
   if (f == PIPE_FORMAT_NONE && l->formats)
      f = (enum pipe_format)l->formats[i];
   if (!sgx_image_format_ok(f) || nir_intrinsic_image_dim(in) == GLSL_SAMPLER_DIM_MS ||
       nir_intrinsic_image_dim(in) == GLSL_SAMPLER_DIM_1D)
      return false;
   /* 16-byte texels in two planes of 8 */
   bytes = MIN2(util_format_get_blocksize(f), 8);
   words = util_format_get_blocksize(f) / 4;
   n = MIN2(words, 2);
   if (words != 1 && (in->intrinsic == nir_intrinsic_image_atomic ||
                      in->intrinsic == nir_intrinsic_image_atomic_swap))
      return false;
   at = image_texel(b, in, p, s, bytes, words,
                    nir_intrinsic_image_dim(in) != GLSL_SAMPLER_DIM_CUBE && (l->faces >> i & 1),
                    &inside);
   atomic = in->intrinsic == nir_intrinsic_image_atomic ||
            in->intrinsic == nir_intrinsic_image_atomic_swap;
   /* a texel outside reads as zero: the phi's other source, defined before the if */
   zero = atomic ? nir_imm_int(b, 0) : nir_imm_zero(b, 4, 32);
   nir_push_if(b, inside);
   if (atomic) {
      /* r32ui, r32i, r32f's exchange: the texel's word as a global atomic's
       * (sgx_vec.cpp MemAtomic) */
      nir_def *v;

      v = in->intrinsic == nir_intrinsic_image_atomic
             ? nir_global_atomic(b, 32, at, in->src[3].ssa,
                                 .atomic_op = nir_intrinsic_atomic_op(in))
             : nir_global_atomic_swap(b, 32, at, in->src[3].ssa, in->src[4].ssa,
                                      .atomic_op = nir_intrinsic_atomic_op(in));
      nir_pop_if(b, NULL);
      nir_def_replace(&in->def, nir_if_phi(b, v, zero));
      return true;
   }
   if (in->intrinsic == nir_intrinsic_image_load) {
      nir_def *end = nir_channel(b, s, 3), *v;

      image_load_words(b, at, end, n, w);
      if (words == 4)
         image_load_words(b, nir_iadd(b, at, nir_iand_imm(b, nir_channel(b, p, 3), ~1u)), end,
                          2, w + 2);
      v = image_unpack(b, f, w);
      nir_pop_if(b, NULL);
      nir_def_replace(&in->def, nir_trim_vector(b, nir_if_phi(b, v, zero),
                                                in->def.num_components));
      return true;
   }
   image_pack(b, f, in->src[3].ssa, w);
   nir_store_global(b, nir_vec(b, w, n), at, .write_mask = BITFIELD_MASK(n), .align_mul = 4);
   if (words == 4)
      nir_store_global(b, nir_vec(b, w + 2, 2),
                       nir_iadd(b, at, nir_iand_imm(b, nir_channel(b, p, 3), ~1u)),
                       .write_mask = 0x3, .align_mul = 4);
   nir_pop_if(b, NULL);
   nir_instr_remove(&in->instr);
   return true;
}

/* ---- buffer textures (ES 3.2, OES_texture_buffer) ---- */

/* the formats a buffer texture's texels are read in: plain channels of one size, 8, 16 or 32
 * bits (three only of 32), in RGBA order (ES 3.2 table 8.18's); and Vulkan's other required
 * uniform texel buffers, BGRA8, 10:10:10:2 and 11:11:10 */
bool
sgx_buffer_format_ok(enum pipe_format f)
{
   const struct util_format_description *d = util_format_description(f);
   unsigned size;

   if (f == PIPE_FORMAT_B8G8R8A8_UNORM || f == PIPE_FORMAT_R10G10B10A2_UNORM ||
       f == PIPE_FORMAT_R10G10B10A2_UINT || f == PIPE_FORMAT_R11G11B10_FLOAT)
      return true;

   if (!d || d->layout != UTIL_FORMAT_LAYOUT_PLAIN || d->colorspace != UTIL_FORMAT_COLORSPACE_RGB ||
       d->nr_channels < 1 || d->nr_channels > 4)
      return false;
   size = d->channel[0].size;
   if ((size != 8 && size != 16 && size != 32) || (d->nr_channels == 3 && size != 32))
      return false;
   for (unsigned i = 0; i < d->nr_channels; i++) {
      const struct util_format_channel_description *ch = &d->channel[i];

      if (ch->size != size || d->swizzle[i] != PIPE_SWIZZLE_X + i ||
          (ch->type != UTIL_FORMAT_TYPE_UNSIGNED && ch->type != UTIL_FORMAT_TYPE_SIGNED &&
           ch->type != UTIL_FORMAT_TYPE_FLOAT) ||
          (ch->type == UTIL_FORMAT_TYPE_FLOAT && size == 8))
         return false;
   }
   return true;
}

/* A texel of format f from its words w (a texel under a word in w[0]'s low bits) as a vec4 in
 * the format's swizzle, the missing channels 0 and the fourth 1 */
static nir_def *
unpack_plain(nir_builder *b, enum pipe_format f, nir_def **w)
{
   const struct util_format_description *d = util_format_description(f);
   const bool ints = util_format_is_pure_integer(f);
   nir_def *c[4], *v4[4];

   /* 11- and 10-bit floats are halves without the sign and the low mantissa bits (NIR's
    * unpack goes through 16-bit conversions the backend lacks) */
   if (f == PIPE_FORMAT_R11G11B10_FLOAT)
      return nir_vec4(b, half_to_float(b, nir_ishl_imm(b, nir_iand_imm(b, w[0], 0x7ff), 4)),
                      half_to_float(b, nir_iand_imm(b, nir_ushr_imm(b, w[0], 7), 0x7ff0)),
                      half_to_float(b, nir_iand_imm(b, nir_ushr_imm(b, w[0], 17), 0x7fe0)),
                      nir_imm_float(b, 1.0f));
   for (unsigned i = 0; i < d->nr_channels; i++) {
      const struct util_format_channel_description *ch = &d->channel[i];
      const bool sign = ch->type == UTIL_FORMAT_TYPE_SIGNED;
      const unsigned size = ch->size, sh = ch->shift % 32;
      nir_def *word = w[ch->shift / 32], *v;

      if (size == 32)
         v = word;
      else if (sign)
         v = nir_ishr_imm(b, nir_ishl_imm(b, word, 32 - sh - size), 32 - size);
      else
         v = nir_iand_imm(b, nir_ushr_imm(b, word, sh), (1u << size) - 1);
      if (ch->type == UTIL_FORMAT_TYPE_FLOAT && size == 16) {
         v = half_to_float(b, v);
      } else if (ch->normalized) {
         const float m = (float)((1u << (size - (sign ? 1 : 0))) - 1);

         v = sign ? nir_fmax(b, nir_fmul_imm(b, nir_i2f32(b, v), 1.0f / m), nir_imm_float(b, -1.0f))
                  : nir_fmul_imm(b, nir_u2f32(b, v), 1.0f / m);
      }
      c[i] = v;
   }
   for (unsigned i = 0; i < 4; i++) {
      const unsigned s = d->swizzle[i];

      v4[i] = s <= PIPE_SWIZZLE_W ? c[s] :
              ints ? nir_imm_int(b, s == PIPE_SWIZZLE_1) :
                     nir_imm_float(b, s == PIPE_SWIZZLE_1 ? 1.0f : 0.0f);
   }
   return nir_vec(b, v4, 4);
}

/*
 * texelFetch and textureSize of a buffer bound to sampler unit u: the texels in memory, block
 * SGX_TBO_BLOCK(u)'s (its base, and its texel count where a storage block's size is), in the
 * key's format. A texel past the count reads zero. The load fetches four words, so from the
 * view's last 16 bytes when fewer are left (nothing is mapped past a buffer).
 */
static bool
lower_buffer_tex(nir_builder *b, nir_tex_instr *tex, void *data)
{
   const struct sgx_key *key = data;
   const int ci = nir_tex_instr_src_index(tex, nir_tex_src_coord);

   if (tex->sampler_dim != GLSL_SAMPLER_DIM_BUF)
      return false;
   assert(tex->texture_index < SGX_MAX_SAMPLERS &&
          (tex->op == nir_texop_txf || tex->op == nir_texop_txs));
   const enum pipe_format f = key->tex.buffer_fmt[tex->texture_index];
   nir_def *block = NULL, *count, *zero;

   b->cursor = nir_before_instr(&tex->instr);
   if (f != PIPE_FORMAT_NONE) {
      block = nir_imm_int(b, SGX_TBO_BLOCK(tex->texture_index));
      count = nir_get_ssbo_size(b, 32, block);
   } else {
      count = nir_imm_int(b, 0);
   }
   if (tex->op == nir_texop_txs) {
      nir_def_replace(&tex->def, count);
      return true;
   }
   zero = util_format_is_pure_integer(f) || f == PIPE_FORMAT_NONE
             ? nir_imm_ivec4(b, 0, 0, 0, 0) : nir_imm_vec4(b, 0, 0, 0, 0);
   if (f == PIPE_FORMAT_NONE) {
      nir_def_replace(&tex->def, nir_trim_vector(b, zero, tex->def.num_components));
      return true;
   }
   const unsigned cpp = util_format_get_blocksize(f), n = DIV_ROUND_UP(cpp, 4);
   nir_def *i = nir_channel(b, tex->src[ci].src.ssa, 0);
   nir_def *at = nir_imul_imm(b, i, cpp), *end = nir_imul_imm(b, count, cpp), *w[4], *v;

   nir_push_if(b, nir_ult(b, i, count));
   {
      nir_def *word = nir_iand_imm(b, at, ~3u);
      nir_def *from = nir_umin(b, word, nir_bcsel(b, nir_ult_imm(b, end, 16), nir_imm_int(b, 0),
                                                  nir_iadd_imm(b, end, -16)));
      nir_def *q = nir_load_ssbo(b, 4, 32, block, from, .align_mul = 4);
      nir_def *k = nir_ushr_imm(b, nir_isub(b, word, from), 2);

      for (unsigned c = 0; c < n; c++) {
         nir_def *r = nir_channel(b, q, c);

         for (unsigned j = 1; j + n <= 4; j++)
            r = nir_bcsel(b, nir_ieq_imm(b, k, j), nir_channel(b, q, c + j), r);
         w[c] = r;
      }
      if (cpp < 4)
         w[0] = nir_ushr(b, w[0], nir_ishl_imm(b, nir_iand_imm(b, at, 3), 3));
      v = unpack_plain(b, f, w);
   }
   nir_pop_if(b, NULL);
   nir_def_replace(&tex->def, nir_trim_vector(b, nir_if_phi(b, v, zero), tex->def.num_components));
   return true;
}

void
sgx_nir_lower_buffer_textures(nir_shader *s, const struct sgx_key *key)
{
   NIR_PASS(_, s, nir_shader_tex_pass, lower_buffer_tex, nir_metadata_none, (void *)key);
}

/* ---- shared memory and barriers (ES 3.1, compute) ---- */

/*
 * A work group's shared variables and the values its invocations keep across a barrier are
 * in memory, in buffers a dispatch gives (psp2sgx_compute.c): the vec4 uniform at
 * `mem_slot` holds the spill buffer's address (x) and the shared buffer's (y).
 */
static nir_def *
mem_uniform(nir_builder *b, unsigned mem_slot)
{
   return nir_load_uniform(b, 4, 32, nir_imm_int(b, 0), .base = mem_slot, .range = 1,
                           .dest_type = nir_type_uint32);
}

/* a shared load or store as a global one: the group's place is its index in its draw (the
 * draw's instance, psp2sgx_compute.c) times the program's shared size */
static bool
shared_instr(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   const unsigned mem_slot = *(const unsigned *)data;
   const bool load = in->intrinsic == nir_intrinsic_load_shared;
   const bool atomic = in->intrinsic == nir_intrinsic_shared_atomic ||
                       in->intrinsic == nir_intrinsic_shared_atomic_swap;
   nir_def *at;

   if (atomic) {
      if (in->def.bit_size != 32)
         return false;
      b->cursor = nir_before_instr(&in->instr);
      at = nir_iadd(b, nir_channel(b, mem_uniform(b, mem_slot), 1),
                    nir_imul_imm(b, nir_load_instance_id(b), b->shader->info.shared_size));
      at = nir_iadd(b, at, nir_iadd_imm(b, in->src[0].ssa, nir_intrinsic_base(in)));
      nir_def_replace(&in->def,
                      in->intrinsic == nir_intrinsic_shared_atomic
                         ? nir_global_atomic(b, 32, at, in->src[1].ssa,
                                             .atomic_op = nir_intrinsic_atomic_op(in))
                         : nir_global_atomic_swap(b, 32, at, in->src[1].ssa, in->src[2].ssa,
                                                  .atomic_op = nir_intrinsic_atomic_op(in)));
      return true;
   }
   if (!load && in->intrinsic != nir_intrinsic_store_shared)
      return false;
   if ((load ? in->def.bit_size : nir_src_bit_size(in->src[0])) != 32)
      return false;             /* the translation refuses it */
   b->cursor = nir_before_instr(&in->instr);
   at = nir_iadd(b, nir_channel(b, mem_uniform(b, mem_slot), 1),
                 nir_imul_imm(b, nir_load_instance_id(b), b->shader->info.shared_size));
   at = nir_iadd(b, at, nir_iadd_imm(b, in->src[load ? 0 : 1].ssa, nir_intrinsic_base(in)));
   if (load) {
      nir_def_replace(&in->def, nir_load_global(b, in->def.num_components, 32, at,
                                                .align_mul = 4));
   } else {
      nir_store_global(b, in->src[0].ssa, at, .write_mask = nir_intrinsic_write_mask(in),
                       .align_mul = 4);
      nir_instr_remove(&in->instr);
   }
   return true;
}

/*
 * barrier() splits a program into phases, each a program of its own that a dispatch runs
 * over every group before the next; one in a loop or an if (GLSL ES 3.10 asks only that
 * the control flow be uniform) is brought to the top first by sgx_nir_specialize. A value
 * one phase makes and a later one reads goes through the spill buffer, a word a component
 * at the invocation's place; constants, uniforms, the IDs and arithmetic on them only are
 * computed again instead. The marks live in instr->index, which nothing else sets between
 * mark_phases and their use.
 */
#define SEG_MASK  0x7fffffffu
#define SEG_REMAT 0x80000000u

static bool
split_barrier(nir_instr *instr)
{
   return instr->type == nir_instr_type_intrinsic &&
          nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_barrier &&
          nir_intrinsic_execution_scope(nir_instr_as_intrinsic(instr)) != SCOPE_NONE;
}

static bool
src_remat(nir_src *src, void *data)
{
   return (nir_def_instr(src->ssa)->index & SEG_REMAT) != 0;
}

static bool
instr_remat(nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
      return true;
   case nir_instr_type_alu:
      return nir_foreach_src(instr, src_remat, NULL);
   case nir_instr_type_intrinsic:
      switch (nir_instr_as_intrinsic(instr)->intrinsic) {
      case nir_intrinsic_load_uniform:
      case nir_intrinsic_load_local_invocation_index:
      case nir_intrinsic_load_local_invocation_id:
      case nir_intrinsic_load_workgroup_id:
      case nir_intrinsic_load_workgroup_index:
      case nir_intrinsic_load_num_workgroups:
      case nir_intrinsic_load_global_invocation_id:
      case nir_intrinsic_load_global_invocation_index:
      case nir_intrinsic_load_workgroup_size:
         return nir_foreach_src(instr, src_remat, NULL);
      default:
         return false;
      }
   default:
      return false;
   }
}

/* Each instruction's phase (the top-level barriers before it) in index, with
 * SEG_REMAT on top-level ones a later phase may compute again; each if's phase in `ifs`.
 * False when a barrier is inside control flow or there are too many. */
static bool
mark_phases(nir_function_impl *impl, struct hash_table *ifs, unsigned *phases)
{
   unsigned seg = 0;

   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type == nir_cf_node_block) {
         nir_foreach_instr(instr, nir_cf_node_as_block(node)) {
            if (split_barrier(instr) && ++seg >= SEG_MASK)
               return false;
            instr->index = seg;
            if (!split_barrier(instr) && instr_remat(instr))
               instr->index |= SEG_REMAT;
         }
         continue;
      }
      /* a top-level if or loop under its node (an if's node is its nir_if) */
      _mesa_hash_table_insert(ifs, node, (void *)(uintptr_t)seg);
      nir_foreach_block_in_cf_node(block, node) {
         nir_if *nif = nir_block_get_following_if(block);

         if (nif)
            _mesa_hash_table_insert(ifs, nif, (void *)(uintptr_t)seg);
         nir_foreach_instr(instr, block) {
            if (split_barrier(instr))
               return false;
            instr->index = seg;
         }
      }
   }
   *phases = seg + 1;
   return true;
}

/* the map's keys: an if's node is its nir_if */
static_assert(offsetof(nir_if, cf_node) == 0, "nir_if starts with its node");

static unsigned
use_phase(nir_src *src, struct hash_table *ifs)
{
   if (nir_src_is_if(src))
      return (uintptr_t)_mesa_hash_table_search(ifs, nir_src_use_if(src))->data;
   return nir_src_use_instr(src)->index & SEG_MASK;
}

/* def is read in a phase after its own (`in`: that one) and not computed again there */
static bool
def_crosses(nir_def *def, struct hash_table *ifs, int in)
{
   const unsigned seg = nir_def_instr(def)->index & SEG_MASK;

   if (nir_def_instr(def)->index & SEG_REMAT)
      return false;
   nir_foreach_use_including_if(src, def) {
      const unsigned u = use_phase(src, ifs);

      if (in < 0 ? u > seg : u == (unsigned)in)
         return true;
   }
   return false;
}

struct spill {
   nir_def *def;
   unsigned slot;
};

/* The values that cross a barrier and their words in an invocation's spill place, in
 * program order (the same in every clone); false for one of a width the words do not hold */
static bool
find_spills(nir_function_impl *impl, struct hash_table *ifs, struct util_dynarray *out,
            unsigned *words)
{
   *words = 0;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         nir_def *def = nir_instr_def(instr);
         struct spill sp;

         if (!def || !def_crosses(def, ifs, -1))
            continue;
         if (def->bit_size != 32 && def->bit_size != 1)
            return false;
         sp.def = def;
         sp.slot = *words;
         *words += def->num_components;
         util_dynarray_append_typed(out, struct spill, sp);
      }
   }
   return true;
}

/* Phase k of a clone of the program: its own instructions, those of earlier phases that
 * are computed again, the values it reads from earlier phases loaded at its start and
 * those later phases read stored where they are made */
static void
keep_phase(nir_shader *s, unsigned k, unsigned mem_slot, unsigned local)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   struct hash_table *ifs = _mesa_pointer_hash_table_create(NULL);
   struct util_dynarray spills, drop_instrs, drop_cf;
   nir_builder b = nir_builder_create(impl);
   nir_def *place;
   unsigned phases, words;
   bool ok;

   util_dynarray_init(&spills, NULL);
   util_dynarray_init(&drop_instrs, NULL);
   util_dynarray_init(&drop_cf, NULL);
   ok = mark_phases(impl, ifs, &phases) && find_spills(impl, ifs, &spills, &words);
   assert(ok);
   (void)ok;
   /* what goes: every other phase but what is computed again from earlier ones, and the
    * barriers */
   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type == nir_cf_node_block) {
         nir_foreach_instr(instr, nir_cf_node_as_block(node)) {
            const unsigned seg = instr->index & SEG_MASK;

            if (split_barrier(instr) ||
                (seg != k && !(seg < k && (instr->index & SEG_REMAT))))
               util_dynarray_append_typed(&drop_instrs, nir_instr *, instr);
         }
      } else if ((uintptr_t)_mesa_hash_table_search(ifs, node)->data != k) {
         util_dynarray_append_typed(&drop_cf, nir_cf_node *, node);
      }
   }
   /* the invocation's spill place: its group's in its draw (the draw's instance) */
   b.cursor = nir_before_impl(impl);
   place = nir_iadd(&b, nir_imul_imm(&b, nir_load_instance_id(&b), local),
                    nir_load_local_invocation_index(&b));
   place = nir_iadd(&b, nir_channel(&b, mem_uniform(&b, mem_slot), 0),
                    nir_imul_imm(&b, place, MAX2(words, 1) * 4));
   util_dynarray_foreach(&spills, struct spill, sp) {
      nir_instr *instr = nir_def_instr(sp->def);
      const unsigned seg = instr->index & SEG_MASK;
      nir_def *at, *v;

      if (seg == k) {
         /* made here, read later: stored where it is made (in a loop, each time: the
          * last is what the later phase reads) */
         b.cursor = instr->type == nir_instr_type_phi ? nir_after_phis(instr->block)
                                                      : nir_after_instr(instr);
         v = sp->def->bit_size == 1 ? nir_b2i32(&b, sp->def) : sp->def;
         nir_store_global(&b, v, nir_iadd_imm(&b, place, sp->slot * 4),
                          .write_mask = BITFIELD_MASK(v->num_components), .align_mul = 4);
      } else if (seg < k && def_crosses(sp->def, ifs, k)) {
         b.cursor = nir_after_instr(nir_def_instr(place));
         at = nir_iadd_imm(&b, place, sp->slot * 4);
         v = nir_load_global(&b, sp->def->num_components, 32, at, .align_mul = 4);
         if (sp->def->bit_size == 1)
            v = nir_ine_imm(&b, v, 0);
         nir_def_rewrite_uses(sp->def, v);
      }
   }
   util_dynarray_foreach_reverse(&drop_instrs, nir_instr *, instr)
      nir_instr_remove(*instr);
   util_dynarray_foreach(&drop_cf, nir_cf_node *, node)
      nir_cf_node_remove(*node);
   nir_progress(true, impl, nir_metadata_none);
   util_dynarray_fini(&spills);
   util_dynarray_fini(&drop_instrs);
   util_dynarray_fini(&drop_cf);
   _mesa_hash_table_destroy(ifs, NULL);
   NIR_PASS(_, s, nir_opt_dead_cf);
   NIR_PASS(_, s, nir_opt_dce);
}

/*
 * A barrier in a loop or an if: the uniform words that control flow reads, so that a
 * variant with their values in (sgx_nir_specialize) has every loop around a barrier's trip
 * count known and its ifs decided. The conditions walked are those of the ifs that hold a
 * barrier and of the ifs that leave a loop holding one (or a loop inside such a loop).
 */
struct barrier_words {
   unsigned *words;
   unsigned max, n;
   bool bad;
   struct set *seen;
};

static bool
list_has_barrier(struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      nir_foreach_block_in_cf_node(block, node) {
         nir_foreach_instr(instr, block)
            if (split_barrier(instr))
               return true;
      }
   }
   return false;
}

/* A break or continue in the list, outside the loops inside it */
static bool
list_jumps(struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block: {
         nir_instr *last = nir_block_last_instr(nir_cf_node_as_block(node));

         if (last && last->type == nir_instr_type_jump)
            return true;
         break;
      }
      case nir_cf_node_if:
         if (list_jumps(&nir_cf_node_as_if(node)->then_list) ||
             list_jumps(&nir_cf_node_as_if(node)->else_list))
            return true;
         break;
      default:
         break;
      }
   }
   return false;
}

static void
barrier_words_def(struct barrier_words *u, nir_def *d)
{
   nir_instr *instr = nir_def_instr(d);

   if (u->bad || _mesa_set_search(u->seen, d))
      return;
   _mesa_set_add(u->seen, d);
   switch (instr->type) {
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
      return;
   case nir_instr_type_alu: {
      nir_alu_instr *alu = nir_instr_as_alu(instr);

      for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++)
         barrier_words_def(u, alu->src[i].src.ssa);
      return;
   }
   case nir_instr_type_phi:
      nir_foreach_phi_src(src, nir_instr_as_phi(instr))
         barrier_words_def(u, src->src.ssa);
      return;
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);

      if (in->intrinsic == nir_intrinsic_load_uniform && nir_src_is_const(in->src[0]) &&
          in->def.bit_size == 32) {
         const unsigned slot = nir_intrinsic_base(in) + nir_src_as_uint(in->src[0]);

         for (unsigned c = 0; c < in->def.num_components; c++) {
            const unsigned w = slot * 4 + c;
            unsigned i;

            for (i = 0; i < u->n && u->words[i] != w; i++)
               ;
            if (i < u->n)
               continue;
            if (u->n == u->max) {
               u->bad = true;
               return;
            }
            u->words[u->n++] = w;
         }
         return;
      }
      u->bad = true;
      return;
   }
   default:
      u->bad = true;
      return;
   }
}

/* `in_loop`: the list is inside a loop that holds a barrier */
static void
barrier_words_list(struct barrier_words *u, struct exec_list *list, bool in_loop)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);

         if (list_has_barrier(&nif->then_list) || list_has_barrier(&nif->else_list) ||
             (in_loop && (list_jumps(&nif->then_list) || list_jumps(&nif->else_list))))
            barrier_words_def(u, nif->condition.ssa);
         barrier_words_list(u, &nif->then_list, in_loop);
         barrier_words_list(u, &nif->else_list, in_loop);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);

         barrier_words_list(u, &loop->body, in_loop || list_has_barrier(&loop->body));
      }
   }
}

int
sgx_nir_barrier_uniforms(nir_shader *s, unsigned *words, unsigned max)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   struct barrier_words u = { words, max, 0, false, _mesa_pointer_set_create(NULL) };
   bool nested = false;

   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type == nir_cf_node_block)
         continue;
      nir_foreach_block_in_cf_node(block, node) {
         nir_foreach_instr(instr, block)
            nested |= split_barrier(instr);
      }
   }
   if (nested)
      barrier_words_list(&u, &impl->body, false);
   _mesa_set_destroy(u.seen, NULL);
   if (!nested)
      return -1;
   return u.bad ? -2 : (int)u.n;
}

static bool
specialize_instr(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   const struct barrier_words *u = (const struct barrier_words *)data;
   const uint32_t *values = (const uint32_t *)(u->words + u->max);
   nir_const_value v[NIR_MAX_VEC_COMPONENTS];
   unsigned slot;

   if (in->intrinsic != nir_intrinsic_load_uniform || !nir_src_is_const(in->src[0]) ||
       in->def.bit_size != 32)
      return false;
   slot = nir_intrinsic_base(in) + nir_src_as_uint(in->src[0]);
   for (unsigned c = 0; c < in->def.num_components; c++) {
      unsigned i;

      for (i = 0; i < u->n && u->words[i] != slot * 4 + c; i++)
         ;
      if (i == u->n)
         return false;
      v[c] = nir_const_value_for_raw_uint(values[i], 32);
   }
   b->cursor = nir_before_instr(&in->instr);
   nir_def_replace(&in->def, nir_build_imm(b, in->def.num_components, 32, v));
   return true;
}

static bool
mark_unroll(struct exec_list *list)
{
   bool any = false;

   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         any |= mark_unroll(&nir_cf_node_as_if(node)->then_list);
         any |= mark_unroll(&nir_cf_node_as_if(node)->else_list);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);

         /* the loops inside one that holds a barrier go too: an outer loop is unrolled
          * only once its inner ones are */
         if (list_has_barrier(&loop->body)) {
            loop->control = nir_loop_control_unroll;
            nir_foreach_block_in_cf_node(block, &loop->cf_node) {
               if (block->cf_node.parent->type == nir_cf_node_loop)
                  nir_cf_node_as_loop(block->cf_node.parent)->control = nir_loop_control_unroll;
            }
            any = true;
         }
         any |= mark_unroll(&loop->body);
      }
   }
   return any;
}

/*
 * The uniform words from sgx_nir_barrier_uniforms with their values in, and the loops
 * around barriers unrolled, their ifs decided: what is left for sgx_nir_compute_phases.
 */
void
sgx_nir_specialize(nir_shader *s, const unsigned *words, const uint32_t *values, unsigned n)
{
   unsigned buf[2 * SGX_MAX_SPEC];
   struct barrier_words u = { buf, SGX_MAX_SPEC, n, false, NULL };
   bool progress;

   assert(n <= SGX_MAX_SPEC);
   memcpy(buf, words, n * sizeof(*words));
   memcpy(buf + SGX_MAX_SPEC, values, n * sizeof(*values));
   if (n)
      NIR_PASS(_, s, nir_shader_intrinsics_pass, specialize_instr, nir_metadata_control_flow,
               &u);
   do {
      progress = false;
      mark_unroll(&nir_shader_get_entrypoint(s)->body);
      NIR_PASS(progress, s, nir_opt_constant_folding);
      NIR_PASS(progress, s, nir_opt_copy_prop);
      NIR_PASS(progress, s, nir_opt_algebraic);
      NIR_PASS(progress, s, nir_opt_remove_phis);
      NIR_PASS(progress, s, nir_opt_dce);
      NIR_PASS(progress, s, nir_opt_dead_cf);
      NIR_PASS(progress, s, nir_opt_loop_unroll);
   } while (progress);
}

unsigned
sgx_nir_compute_phases(nir_shader *s, unsigned mem_slot, nir_shader **out, unsigned max,
                       unsigned *spill_words)
{
   const unsigned local = s->info.workgroup_size[0] * s->info.workgroup_size[1] *
                          s->info.workgroup_size[2];
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   struct hash_table *ifs;
   struct util_dynarray spills;
   unsigned phases = 1;
   bool ok;

   *spill_words = 0;
   if (s->info.shared_size)
      NIR_PASS(_, s, nir_shader_intrinsics_pass, shared_instr, nir_metadata_control_flow,
               &mem_slot);
   ifs = _mesa_pointer_hash_table_create(NULL);
   util_dynarray_init(&spills, NULL);
   ok = mark_phases(impl, ifs, &phases) && phases <= max &&
        find_spills(impl, ifs, &spills, spill_words);
   util_dynarray_fini(&spills);
   _mesa_hash_table_destroy(ifs, NULL);
   if (!ok || phases == 1) {
      /* one phase, or a barrier the split cannot take: left for the translation to refuse */
      out[0] = s;
      return 1;
   }
   for (unsigned k = 0; k < phases; k++) {
      out[k] = nir_shader_clone(NULL, s);
      keep_phase(out[k], k, mem_slot, local);
   }
   ralloc_free(s);
   return phases;
}

/*
 * A compute program's system values as a vertex program's (ES 3.1): a dispatch is an
 * instanced draw of points (psp2sgx_compute.c), each vertex an invocation, its local index
 * the vertex (IR0), and each instance a work group, its index in the dispatch the instance
 * (IR1) plus the draw's first group; the group counts (x, y, z) and that first group (w) are
 * the vec4 uniform at `slot`. nir_lower_compute_system_values builds the IDs from those
 * indices.
 */
struct sysval_lower {
   unsigned slot;
   bool indirect;       /* the group counts at the address in the vec4's x */
};

static bool
compute_sysval_instr(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   const struct sysval_lower *l = (const struct sysval_lower *)data;
   const unsigned slot = l->slot;
   nir_def *u, *r;

   switch (in->intrinsic) {
   case nir_intrinsic_load_local_invocation_index:
      b->cursor = nir_before_instr(&in->instr);
      r = nir_load_vertex_id_zero_base(b);
      break;
   case nir_intrinsic_load_workgroup_index:
      b->cursor = nir_before_instr(&in->instr);
      u = nir_load_uniform(b, 4, 32, nir_imm_int(b, 0), .base = slot, .range = 1,
                           .dest_type = nir_type_uint32);
      r = nir_iadd(b, nir_load_instance_id(b), nir_channel(b, u, 3));
      break;
   case nir_intrinsic_load_num_workgroups:
      b->cursor = nir_before_instr(&in->instr);
      u = nir_load_uniform(b, 4, 32, nir_imm_int(b, 0), .base = slot, .range = 1,
                           .dest_type = nir_type_uint32);
      /* an indirect dispatch's counts as its prep program copied them (16 bytes) */
      if (l->indirect)
         u = nir_load_global(b, 4, 32, nir_channel(b, u, 0), .align_mul = 4);
      r = nir_trim_vector(b, u, in->def.num_components);
      break;
   default:
      return false;
   }
   nir_def_replace(&in->def, r);
   return true;
}

/* The image units a program reads or writes not as cubes: one bound to a face of a twiddled
 * cube needs a variant (sgx_nir_compute_to_vertex's `faces`) */
unsigned
sgx_nir_flat_images(nir_shader *s)
{
   unsigned mask = 0;

   NIR_PASS(_, s, nir_opt_constant_folding);     /* the units, as in image_instr */
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            nir_intrinsic_instr *in;

            if (instr->type != nir_instr_type_intrinsic)
               continue;
            in = nir_instr_as_intrinsic(instr);
            if ((in->intrinsic == nir_intrinsic_image_load ||
                 in->intrinsic == nir_intrinsic_image_store) &&
                nir_intrinsic_image_dim(in) != GLSL_SAMPLER_DIM_CUBE &&
                nir_src_is_const(in->src[0]) && nir_src_as_uint(in->src[0]) < SGX_MAX_IMAGES)
               mask |= 1u << nir_src_as_uint(in->src[0]);
         }
      }
   }
   return mask;
}

/* The image units a program loads, stores or does atomics on with no format: their views'
 * formats are a variant's (sgx_key fs.image_fmt) */
unsigned
sgx_nir_formatless_images(nir_shader *s)
{
   unsigned mask = 0;

   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            nir_intrinsic_instr *in;

            if (instr->type != nir_instr_type_intrinsic)
               continue;
            in = nir_instr_as_intrinsic(instr);
            if ((in->intrinsic == nir_intrinsic_image_load ||
                 in->intrinsic == nir_intrinsic_image_store ||
                 in->intrinsic == nir_intrinsic_image_atomic ||
                 in->intrinsic == nir_intrinsic_image_atomic_swap) &&
                nir_intrinsic_format(in) == PIPE_FORMAT_NONE &&
                nir_src_is_const(in->src[0]) && nir_src_as_uint(in->src[0]) < SGX_MAX_IMAGES)
               mask |= 1u << nir_src_as_uint(in->src[0]);
         }
      }
   }
   return mask;
}

unsigned
sgx_nir_lower_images(nir_shader *s, unsigned images, unsigned faces, const uint16_t *formats)
{
   const unsigned first = s->num_uniforms;
   /* image_instr's units at slot + 1 + 2 * unit */
   const struct image_lower l = { first - 1u, images, faces, formats };

   assert(s->info.stage == MESA_SHADER_FRAGMENT || s->info.stage == MESA_SHADER_VERTEX);
   assert(images <= SGX_MAX_VS_IMAGES);
   NIR_PASS(_, s, nir_opt_constant_folding);
   NIR_PASS(_, s, nir_shader_intrinsics_pass, image_instr, nir_metadata_none, (void *)&l);
   s->num_uniforms = first + 2 * images;
   return first;
}

void
sgx_nir_compute_to_vertex(nir_shader *s, unsigned slot, unsigned faces, bool indirect)
{
   const nir_lower_compute_system_values_options o = {
      .lower_cs_local_id_to_index = true,
      .lower_workgroup_id_to_index = true,
   };
   const unsigned images = MIN2(s->info.num_images, SGX_MAX_IMAGES);
   const struct image_lower l = { slot, SGX_MAX_IMAGES, faces, NULL };
   const struct sysval_lower sl = { slot, indirect };

   assert(s->info.stage == MESA_SHADER_COMPUTE && !s->info.workgroup_size_variable);
   NIR_PASS(_, s, nir_lower_compute_system_values, &o);
   NIR_PASS(_, s, nir_shader_intrinsics_pass, compute_sysval_instr, nir_metadata_control_flow,
            (void *)&sl);
   /* an image's unit is its deref's offset plus its location (gl_nir_lower_images),
    * left unfolded past the first unit: image_instr takes constants */
   NIR_PASS(_, s, nir_opt_constant_folding);
   NIR_PASS(_, s, nir_shader_intrinsics_pass, image_instr, nir_metadata_none, (void *)&l);
   /* the uniform at `slot` (a vec4) follows the program's own, the images' after it */
   s->num_uniforms = MAX2(s->num_uniforms, slot + 1 + 2 * images);
   s->info.stage = MESA_SHADER_VERTEX;
   /* the stage's own fields share a union: no compute fields read as vertex ones */
   memset(&s->info.vs, 0, sizeof(s->info.vs));
}

/*
 * The direction through texel (i, j) of a cube face of w x h texels, at its centre (`face`
 * 0-5: +X, -X, +Y, -Y, +Z, -Z): the inverse of OpenGL ES 3.0 table 3.21 (+X: -t, -s; -X: -t,
 * s; +Y: s, t; -Y: s, -t; +Z: s, -t; -Z: -s, -t, with s, t in [-1, 1]). An index past the
 * face's edge gives a direction into the face beyond it.
 */
static nir_def *
cube_texel_dir(nir_builder *b, nir_def *face, nir_def *i, nir_def *j, nir_def *w, nir_def *h)
{
   nir_def *s = nir_fadd_imm(b, nir_fmul_imm(b, nir_fdiv(b, nir_fadd_imm(b, i, 0.5f), w), 2.0f), -1.0f);
   nir_def *t = nir_fadd_imm(b, nir_fmul_imm(b, nir_fdiv(b, nir_fadd_imm(b, j, 0.5f), h), 2.0f), -1.0f);
   nir_def *one = nir_imm_float(b, 1.0f), *mone = nir_imm_float(b, -1.0f);
   nir_def *ns = nir_fneg(b, s), *nt = nir_fneg(b, t);
   nir_def *x, *y, *z;

#define SGX_FACE(f, a, c) nir_bcsel(b, nir_feq_imm(b, face, f), a, c)
   x = SGX_FACE(0, one, SGX_FACE(1, mone, SGX_FACE(5, ns, s)));
   y = SGX_FACE(2, one, SGX_FACE(3, mone, nt));
   z = SGX_FACE(0, ns, SGX_FACE(1, s, SGX_FACE(2, t, SGX_FACE(3, nt, SGX_FACE(4, one, mone)))));
#undef SGX_FACE
   return nir_vec3(b, x, y, z);
}

/*
 * The face a direction names (as lower_cube_layers_instr: the major axis, ties to x, then y)
 * and the point on it in texels, (u, v) of w x h
 */
static nir_def *
cube_project(nir_builder *b, nir_def *dir, nir_def *w, nir_def *h, nir_def **u, nir_def **v)
{
   nir_def *x = nir_channel(b, dir, 0), *y = nir_channel(b, dir, 1), *z = nir_channel(b, dir, 2);
   nir_def *ax = nir_fabs(b, x), *ay = nir_fabs(b, y), *az = nir_fabs(b, z);
   nir_def *xm = nir_iand(b, nir_fge(b, ax, ay), nir_fge(b, ax, az));
   nir_def *ym = nir_iand(b, nir_inot(b, xm), nir_fge(b, ay, az));
   nir_def *ma = nir_frcp(b, nir_bcsel(b, xm, ax, nir_bcsel(b, ym, ay, az)));
   nir_def *sc, *tc;

   sc = nir_bcsel(b, xm, nir_bcsel(b, nir_flt_imm(b, x, 0.0f), z, nir_fneg(b, z)),
                  nir_bcsel(b, ym, x, nir_bcsel(b, nir_flt_imm(b, z, 0.0f), nir_fneg(b, x), x)));
   tc = nir_bcsel(b, ym, nir_bcsel(b, nir_flt_imm(b, y, 0.0f), nir_fneg(b, z), z), nir_fneg(b, y));
   *u = nir_fmul(b, nir_fadd_imm(b, nir_fmul_imm(b, nir_fmul(b, sc, ma), 0.5f), 0.5f), w);
   *v = nir_fmul(b, nir_fadd_imm(b, nir_fmul_imm(b, nir_fmul(b, tc, ma), 0.5f), 0.5f), h);
   return nir_bcsel(b, xm, nir_bcsel(b, nir_flt_imm(b, x, 0.0f), nir_imm_float(b, 1.0f),
                                     nir_imm_float(b, 0.0f)),
                    nir_bcsel(b, ym, nir_bcsel(b, nir_flt_imm(b, y, 0.0f), nir_imm_float(b, 3.0f),
                                               nir_imm_float(b, 2.0f)),
                              nir_bcsel(b, nir_flt_imm(b, z, 0.0f), nir_imm_float(b, 5.0f),
                                        nir_imm_float(b, 4.0f))));
}

/*
 * A cube's level-0 texel (i, j) of `face`, read at its centre, seamless (ES 3.0 3.8.9.1 for
 * every cube): an index one past the edge is the texel of the face beyond it that the
 * direction through it meets, at that texel's own centre. Past two edges (a corner) it is
 * one of the three faces' texels, which the specification leaves open for a gather.
 */
static nir_def *
cube_texel_read(nir_builder *b, nir_tex_instr *tex, nir_def *face, nir_def *i, nir_def *j,
                nir_def *w, nir_def *h, nir_def *layer, nir_def *cmp)
{
   nir_tex_instr *r = nir_tex_instr_create(b->shader, cmp ? 3 : 2);
   nir_def *u, *v, *f, *dir;

   f = cube_project(b, cube_texel_dir(b, face, i, j, w, h), w, h, &u, &v);
   u = nir_fmin(b, nir_fmax(b, nir_ffloor(b, u), nir_imm_float(b, 0.0f)), nir_fadd_imm(b, w, -1.0f));
   v = nir_fmin(b, nir_fmax(b, nir_ffloor(b, v), nir_imm_float(b, 0.0f)), nir_fadd_imm(b, h, -1.0f));
   r->op = nir_texop_txl;
   r->backend_flags = SGX_TEX_POINT;
   r->sampler_dim = GLSL_SAMPLER_DIM_CUBE;
   r->is_array = layer != NULL;
   r->dest_type = tex->dest_type;
   r->texture_index = tex->texture_index;
   r->sampler_index = tex->sampler_index;
   r->coord_components = layer ? 4 : 3;
   dir = cube_texel_dir(b, f, u, v, w, h);
   r->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                   layer ? nir_vec4(b, nir_channel(b, dir, 0), nir_channel(b, dir, 1),
                                                    nir_channel(b, dir, 2), layer)
                                         : dir);
   r->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(b, 0.0f));
   if (cmp) {
      r->is_shadow = true;
      r->src[2] = nir_tex_src_for_ssa(nir_tex_src_comparator, cmp);
   }
   nir_def_init(&r->instr, &r->def, 4, 32);
   nir_builder_instr_insert(b, &r->instr);
   return &r->def;
}

/*
 * textureGather as four point reads of the base level's texels around the coordinate, at their
 * centres: (i0, j1), (i1, j1), (i1, j0), (i0, j0) (ES 3.1 8.14.2), the named component of each
 * or, for a shadow sampler, its comparison (nir_lower_tex_shadow after this). A power-of-two
 * texture's reads wrap in the sampler; a non-power-of-two one's, and those of a sampler with a
 * border, are wrapped here as lower_npot_wrap does; a cube's past its face's edges are the
 * next faces' (seamless, as ES 3.0 has every cube). The offset is in the coordinate already
 * (lower_offset_fetch).
 */
static bool
lower_gather_instr(nir_builder *b, nir_tex_instr *tex, void *data)
{
   const struct sgx_key *key = data;
   const int ci = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   const int ri = nir_tex_instr_src_index(tex, nir_tex_src_comparator);
   const bool cube = tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE;
   nir_def *c, *cmp, *size, *w, *h, *u, *v, *i0, *j0, *i1, *j1, *layer = NULL, *face = NULL;
   nir_def *t[4], *res[4], *border = NULL;
   uint16_t k;

   if (tex->op != nir_texop_tg4)
      return false;
   assert(ci >= 0 && tex->texture_index < SGX_MAX_SAMPLERS);
   assert(nir_tex_instr_src_index(tex, nir_tex_src_offset) < 0);
   assert(tex->sampler_dim == GLSL_SAMPLER_DIM_2D || cube);
   k = key->tex.npot_wrap[tex->texture_index];
   b->cursor = nir_before_instr(&tex->instr);
   c = tex->src[ci].src.ssa;
   cmp = ri >= 0 ? tex->src[ri].src.ssa : NULL;
   size = nir_i2f32(b, base_size(b, tex, 2));
   w = nir_channel(b, size, 0);
   h = nir_channel(b, size, 1);
   if (cube) {
      face = cube_project(b, nir_trim_vector(b, c, 3), w, h, &u, &v);
      /* a cube array's cube (rounded, sgx_nir.c round_layer) */
      layer = tex->is_array ? nir_channel(b, c, 3) : NULL;
   } else {
      u = nir_fmul(b, nir_channel(b, c, 0), w);
      v = nir_fmul(b, nir_channel(b, c, 1), h);
      layer = tex->is_array ? nir_channel(b, c, 2) : NULL;
   }
   i0 = nir_ffloor(b, nir_fadd_imm(b, u, -0.5f));
   j0 = nir_ffloor(b, nir_fadd_imm(b, v, -0.5f));
   i1 = nir_fadd_imm(b, i0, 1.0f);
   j1 = nir_fadd_imm(b, j0, 1.0f);
   if (cube) {
      /* a cube's texels past its face's edges are the next faces' (cube_texel_read) */
      t[0] = cube_texel_read(b, tex, face, i0, j1, w, h, layer, cmp);
      t[1] = cube_texel_read(b, tex, face, i1, j1, w, h, layer, cmp);
      t[2] = cube_texel_read(b, tex, face, i1, j0, w, h, layer, cmp);
      t[3] = cube_texel_read(b, tex, face, i0, j0, w, h, layer, cmp);
   } else if (k) {
      /* wrapped here, a border's texels from the unwrapped indices */
      const enum sgx_wrap ws = npot_axis_wrap(k, false), wt = npot_axis_wrap(k, true);
      nir_def *l0 = nir_imm_float(b, 0.0f);

      if (k & (SGX_NPOT_S_BORDER | SGX_NPOT_T_BORDER))
         border = border_texel(b, key, tex, cmp);
#define SGX_TEXEL(i, j) \
      border_mix(b, k, border, i, j, w, h, \
                 texel_read(b, tex, wrap_index(b, i, w, ws), wrap_index(b, j, h, wt), \
                            w, h, layer, l0, cmp))
      t[0] = SGX_TEXEL(i0, j1);
      t[1] = SGX_TEXEL(i1, j1);
      t[2] = SGX_TEXEL(i1, j0);
      t[3] = SGX_TEXEL(i0, j0);
#undef SGX_TEXEL
   } else {
      nir_def *l0 = nir_imm_float(b, 0.0f);

      t[0] = texel_read(b, tex, i0, j1, w, h, layer, l0, cmp);
      t[1] = texel_read(b, tex, i1, j1, w, h, layer, l0, cmp);
      t[2] = texel_read(b, tex, i1, j0, w, h, layer, l0, cmp);
      t[3] = texel_read(b, tex, i0, j0, w, h, layer, l0, cmp);
   }
   for (unsigned n = 0; n < 4; n++)
      res[n] = nir_channel(b, t[n], cmp ? 0 : tex->component);
   nir_def_replace(&tex->def, nir_vec(b, res, 4));
   return true;
}

bool
sgx_nir_lower_gather(nir_shader *s, const struct sgx_key *key)
{
   if (!nir_shader_tex_pass(s, lower_gather_instr, nir_metadata_control_flow, (void *)key))
      return false;
   optimize(s, false);
   NIR_PASS(_, s, nir_opt_algebraic_late);
   NIR_PASS(_, s, vectorize_f2f16_vec);
   NIR_PASS(_, s, nir_opt_copy_prop);
   NIR_PASS(_, s, nir_opt_dce);
   NIR_PASS(_, s, batch_independent_tex);
   return true;
}

/*
 * A cube read as a read of its faces as a 2D array's layers: the major
 * axis picks the face, (s, t) as OpenGL ES 3.0 table 3.21 has them (+X:
 * -z, -y; -X: z, -y; +Y: x, z; -Y: x, -z; +Z: x, -y; -Z: -x, -y), ties to
 * x, then y. Not seamless, as the hardware's cubes; textureGrad's
 * direction gradients are not projected (the read takes its own). A
 * pixel's implicit level comes from the direction's gradients on its face,
 * d(sc / 2|m| + 1/2) = (dsc - sc d|m| / |m|) / 2|m|: (s, t)'s own jump
 * where a 2x2 block crosses a face's edge, and the level with them. A cube
 * array is one too (its layers six a cube): cube n's face at layer
 * 6n + face, n clamped to the cubes there are (the draw gives the view's
 * cubes as its size's third component); an array that is one hardware
 * CUBE is read as that cube (cube_one).
 */
static bool
lower_cube_layers_instr(nir_builder *b, nir_tex_instr *tex, void *data)
{
   const struct sgx_key *key = data;
   const int ci = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   nir_def *c, *x, *y, *z, *ax, *ay, *az, *xm, *ym, *sc, *tc, *ma, *face, *s, *t;

   if (tex->sampler_dim != GLSL_SAMPLER_DIM_CUBE || ci < 0 ||
       tex->texture_index >= SGX_MAX_SAMPLERS ||
       (!tex->is_array && !(key->tex.cube_layers & (1u << tex->texture_index))) ||
       (tex->op != nir_texop_tex && tex->op != nir_texop_txb && tex->op != nir_texop_txl))
      return false;
   b->cursor = nir_before_instr(&tex->instr);
   c = tex->src[ci].src.ssa;
   /* one cube: an array of one clamps every index to it */
   if (tex->is_array && (key->tex.cube_one & (1u << tex->texture_index))) {
      nir_src_rewrite(&tex->src[ci].src, nir_trim_vector(b, c, 3));
      tex->is_array = false;
      tex->coord_components = 3;
      return true;
   }
   x = nir_channel(b, c, 0);
   y = nir_channel(b, c, 1);
   z = nir_channel(b, c, 2);
   ax = nir_fabs(b, x);
   ay = nir_fabs(b, y);
   az = nir_fabs(b, z);
   xm = nir_iand(b, nir_fge(b, ax, ay), nir_fge(b, ax, az));
   ym = nir_iand(b, nir_inot(b, xm), nir_fge(b, ay, az));
   ma = nir_bcsel(b, xm, ax, nir_bcsel(b, ym, ay, az));
   face = nir_bcsel(b, xm, nir_bcsel(b, nir_flt_imm(b, x, 0.0f), nir_imm_float(b, 1.0f),
                                     nir_imm_float(b, 0.0f)),
                    nir_bcsel(b, ym, nir_bcsel(b, nir_flt_imm(b, y, 0.0f), nir_imm_float(b, 3.0f),
                                               nir_imm_float(b, 2.0f)),
                              nir_bcsel(b, nir_flt_imm(b, z, 0.0f), nir_imm_float(b, 5.0f),
                                        nir_imm_float(b, 4.0f))));
   /* sc: +X -z, -X z, +-Y x, +Z x, -Z -x; tc: +-X -y, +Y z, -Y -z, +-Z -y */
   sc = nir_bcsel(b, xm, nir_bcsel(b, nir_flt_imm(b, x, 0.0f), z, nir_fneg(b, z)),
                  nir_bcsel(b, ym, x, nir_bcsel(b, nir_flt_imm(b, z, 0.0f), nir_fneg(b, x), x)));
   tc = nir_bcsel(b, ym, nir_bcsel(b, nir_flt_imm(b, y, 0.0f), nir_fneg(b, z), z), nir_fneg(b, y));
   ma = nir_frcp(b, ma);
   s = nir_fadd_imm(b, nir_fmul_imm(b, nir_fmul(b, sc, ma), 0.5f), 0.5f);
   t = nir_fadd_imm(b, nir_fmul_imm(b, nir_fmul(b, tc, ma), 0.5f), 0.5f);
   if (b->shader->info.stage == MESA_SHADER_FRAGMENT && tex->op != nir_texop_txl) {
      const int bi = nir_tex_instr_src_index(tex, nir_tex_src_bias);
      nir_def *scale = bi >= 0 ? nir_fexp2(b, tex->src[bi].src.ssa) : NULL;
      nir_def *dir = nir_trim_vector(b, c, 3), *g[2];

      for (unsigned k = 0; k < 2; k++) {
         nir_def *d = k ? nir_ddy(b, dir) : nir_ddx(b, dir);
         nir_def *dx = nir_channel(b, d, 0), *dy = nir_channel(b, d, 1), *dz = nir_channel(b, d, 2);
         nir_def *dsc, *dtc, *dm;

         dsc = nir_bcsel(b, xm, nir_bcsel(b, nir_flt_imm(b, x, 0.0f), dz, nir_fneg(b, dz)),
                         nir_bcsel(b, ym, dx, nir_bcsel(b, nir_flt_imm(b, z, 0.0f), nir_fneg(b, dx), dx)));
         dtc = nir_bcsel(b, ym, nir_bcsel(b, nir_flt_imm(b, y, 0.0f), nir_fneg(b, dz), dz),
                         nir_fneg(b, dy));
         dm = nir_bcsel(b, xm, nir_fmul(b, nir_fsign(b, x), dx),
                        nir_bcsel(b, ym, nir_fmul(b, nir_fsign(b, y), dy),
                                  nir_fmul(b, nir_fsign(b, z), dz)));
         /* ma is 1 / |m| here */
         g[k] = nir_fmul_imm(b, nir_vec2(b,
                   nir_fmul(b, nir_ffma(b, nir_fneg(b, nir_fmul(b, sc, ma)), dm, dsc), ma),
                   nir_fmul(b, nir_ffma(b, nir_fneg(b, nir_fmul(b, tc, ma)), dm, dtc), ma)), 0.5f);
         if (scale)
            g[k] = nir_fmul(b, g[k], scale);
      }
      if (bi >= 0)
         nir_tex_instr_remove_src(tex, bi);
      nir_tex_instr_add_src(tex, nir_tex_src_ddx, g[0]);
      nir_tex_instr_add_src(tex, nir_tex_src_ddy, g[1]);
      tex->op = nir_texop_txd;
   }
   if (tex->is_array) {
      nir_def *cubes = nir_i2f32(b, nir_channel(b, base_size(b, tex, 3), 2));
      nir_def *n = nir_fmin(b, nir_fmax(b, nir_channel(b, c, 3), nir_imm_float(b, 0.0f)),
                            nir_fadd_imm(b, cubes, -1.0f));

      face = nir_fadd(b, nir_fmul_imm(b, n, 6.0f), face);
   }
   nir_src_rewrite(&tex->src[nir_tex_instr_src_index(tex, nir_tex_src_coord)].src,
                   nir_vec3(b, s, t, face));
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->is_array = true;
   tex->coord_components = 3;
   return true;
}

bool
sgx_nir_lower_cube_layers(nir_shader *s, const struct sgx_key *key)
{
   return nir_shader_tex_pass(s, lower_cube_layers_instr, nir_metadata_control_flow,
                              (void *)key);
}

static bool
round_lod_instr(nir_builder *b, nir_tex_instr *tex, void *data)
{
   const struct sgx_key *key = data;
   const int li = nir_tex_instr_src_index(tex, nir_tex_src_lod);
   nir_def *lod;

   if (tex->op != nir_texop_txl || li < 0 || tex->texture_index >= SGX_MAX_SAMPLERS ||
       !(key->tex.mip_nearest & (1u << tex->texture_index)))
      return false;
   b->cursor = nir_before_instr(&tex->instr);
   lod = nearest_level(b, tex->src[li].src.ssa);
   nir_src_rewrite(&tex->src[li].src, lod);
   return true;
}

/*
 * An explicit LOD on a unit whose sampler picks the nearest mip level: the
 * level ES 3.0 takes (3.8.11, ceil(lod + 0.5) - 1, 0 for a magnification),
 * since the hardware's LOD replace truncates the LOD (es3test gradoff: 1.75
 * read level 1). Integer levels (the lowerings' own) come out unchanged, and
 * a constant LOD folds.
 */
bool
sgx_nir_round_lod(nir_shader *s, const struct sgx_key *key)
{
   if (!key->tex.mip_nearest)
      return false;
   return nir_shader_tex_pass(s, round_lod_instr, nir_metadata_control_flow, (void *)key);
}

bool
sgx_nir_lower_npot_wrap(nir_shader *s, const struct sgx_key *key)
{
   bool any = false, progress = false;

   for (unsigned i = 0; i < SGX_MAX_SAMPLERS; i++)
      any |= key->tex.npot_wrap[i] != 0;
   if (!any)
      return false;
   nir_foreach_function_impl(impl, s) {
      nir_builder b = nir_builder_create(impl);
      struct util_dynarray texs = UTIL_DYNARRAY_INIT;

      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_tex)
               util_dynarray_append(&texs, nir_instr_as_tex(instr));
         }
      }
      bool impl_progress = false;
      util_dynarray_foreach(&texs, nir_tex_instr *, t) {
         if (lower_npot_wrap_instr(&b, *t, (void *)key))
            impl_progress = true;
      }
      util_dynarray_fini(&texs);
      if (impl_progress) {
         nir_progress(true, impl, nir_metadata_none);
         progress = true;
      }
   }
   if (!progress)
      return false;
   optimize(s, false);
   NIR_PASS(_, s, nir_opt_algebraic_late);
   NIR_PASS(_, s, vectorize_f2f16_vec);
   NIR_PASS(_, s, nir_opt_copy_prop);
   NIR_PASS(_, s, nir_opt_dce);
   NIR_PASS(_, s, batch_independent_tex);
   return true;
}

/*
 * An integer target narrower than the program's values: each stored channel clamped to the
 * format's range, as dEQP's references convert (framebuffer_fetch.framebuffer_format: 127 +
 * 127 into RGBA8I is 127, 255 + 255 into RGBA8UI 255), where the packs would keep the low
 * bits. Targets past the first by their store kind, target 0 by its PBE word's.
 */
static unsigned
int_target_bits(const struct sgx_key *key, unsigned rt, unsigned c)
{
   uint8_t kind = key->fs.rt[rt];

   if (rt == 0 && kind == SGX_RT_PBE)
      kind = key->fs.color_fmt == SGX_COLOR_WORD ? key->fs.color_word : SGX_RT_PBE;
   switch (kind) {
   case SGX_RT_I8X4:
   case SGX_RT_I8X2:
   case SGX_RT_I8:
      return 8;
   case SGX_RT_I16X4:
   case SGX_RT_I16X2:
   case SGX_RT_I16:
      return 16;
   case SGX_RT_U10X3_2:
      return c == 3 ? 2 : 10;
   default:
      return 32;
   }
}

static bool
saturate_int_store(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   const struct sgx_key *key = data;
   nir_def *ch[4], *v;
   bool any = false;

   if (in->intrinsic != nir_intrinsic_store_output)
      return false;
   const int rt = (int)nir_intrinsic_io_semantics(in).location - FRAG_RESULT_DATA0;
   if (rt < 0 || rt >= SGX_MAX_RTS || !(key->fs.rt_int & (1u << rt)) ||
       !nir_src_is_const(in->src[1]) || nir_src_as_uint(in->src[1]))
      return false;
   const bool sgn = (key->fs.rt_sint >> rt) & 1;
   const unsigned comp = nir_intrinsic_component(in);

   v = in->src[0].ssa;
   b->cursor = nir_before_instr(&in->instr);
   for (unsigned c = 0; c < v->num_components; c++) {
      const unsigned bits = int_target_bits(key, rt, comp + c);

      ch[c] = nir_channel(b, v, c);
      if (bits >= 32)
         continue;
      if (sgn)
         ch[c] = nir_imin(b, nir_imax(b, ch[c], nir_imm_int(b, -(1 << (bits - 1)))),
                          nir_imm_int(b, (1 << (bits - 1)) - 1));
      else
         ch[c] = nir_umin(b, ch[c], nir_imm_int(b, (int)((1u << bits) - 1)));
      any = true;
   }
   if (!any)
      return false;
   nir_src_rewrite(&in->src[0], nir_vec(b, ch, v->num_components));
   return true;
}

bool
sgx_nir_saturate_int_targets(nir_shader *s, const struct sgx_key *key)
{
   if (key->stage != SGX_STAGE_FRAGMENT || !key->fs.rt_int)
      return false;
   return nir_shader_intrinsics_pass(s, saturate_int_store, nir_metadata_control_flow,
                                     (void *)key);
}

/* What the texture unit cannot do, by the variant's sampler state: shadow
 * comparisons (no compare in the TSP) and the views' swizzles */
bool
sgx_nir_lower_tex_state(nir_shader *s, const struct sgx_key *key)
{
   enum compare_func funcs[SGX_MAX_SAMPLERS];
   nir_lower_tex_shadow_swizzle shadow_swz[SGX_MAX_SAMPLERS];
   nir_lower_tex_options tex = { 0 };
   bool shadow = false, progress = false;
   unsigned i, c;

   for (i = 0; i < SGX_MAX_SAMPLERS; i++) {
      const uint8_t *w = key->tex.swizzle[i];
      uint8_t lane[4];

      for (c = 0; c < 4; c++)
         lane[c] = w[0] ? w[c] - 1 : c;
      funcs[i] = key->tex.compare[i] ? (enum compare_func)(key->tex.compare[i] - 1)
                                    : COMPARE_FUNC_ALWAYS;
      shadow_swz[i] = (nir_lower_tex_shadow_swizzle){ lane[0], lane[1], lane[2], lane[3] };
      shadow |= key->tex.compare[i] != 0;
      if (w[0] && !key->tex.compare[i]) {
         tex.swizzle_result |= 1u << i;
         memcpy(tex.swizzles[i], lane, 4);
      }
   }
   if (shadow)
      NIR_PASS(progress, s, nir_lower_tex_shadow, SGX_MAX_SAMPLERS, funcs, shadow_swz,
               !key->tex.shadow_float);
   if (tex.swizzle_result)
      NIR_PASS(progress, s, nir_lower_tex, &tex);
   if (!progress)
      return false;
   optimize(s, false);
   NIR_PASS(_, s, nir_opt_algebraic_late);
   NIR_PASS(_, s, vectorize_f2f16_vec);
   NIR_PASS(_, s, nir_opt_copy_prop);
   NIR_PASS(_, s, nir_opt_dce);
   NIR_PASS(_, s, batch_independent_tex);
   return true;
}

/*
 * A geometry program, for the vertex variants that run it (sgx_nir_gs.c): its emits with the
 * vertex counts they carry (the strip each vertex is in), then the vertex programs' lowering
 * with its outputs stored where it stores them (each emit takes what was stored before it).
 */
/* The sample positions in a pixel by gl_SampleID (the SGX hardware notes: the 4x rotated
 * grid of ISP_MULTISAMPLECTL, 2x on the diagonal) */
static const float sample_pos4[4][2] = {
   { 0.375f, 0.125f }, { 0.875f, 0.375f }, { 0.125f, 0.625f }, { 0.625f, 0.875f },
};
static const float sample_pos2[2][2] = { { 0.25f, 0.25f }, { 0.75f, 0.75f } };

struct sample_vars {
   unsigned samples, pos_samples;
};

static bool
lower_sample_var(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   const struct sample_vars *k = data;
   const unsigned samples = k->samples;
   nir_def *r;

   b->cursor = nir_before_instr(&in->instr);
   switch (in->intrinsic) {
   case nir_intrinsic_load_sample_id:
      if (samples > 1)
         return false;
      r = nir_imm_int(b, 0);
      break;
   case nir_intrinsic_load_sample_mask_in:
      /* into a multisampled target, INSTANCEVALIDMASK (sgx_vec.cpp) */
      if (samples > 1 || k->pos_samples > 1)
         return false;
      r = nir_imm_int(b, 1);
      break;
   case nir_intrinsic_load_sample_pos:
   case nir_intrinsic_load_sample_pos_or_center:
   case nir_intrinsic_load_sample_pos_from_id: {
      const bool from_id = in->intrinsic == nir_intrinsic_load_sample_pos_from_id;
      const unsigned n = samples > 1 ? samples : from_id ? k->pos_samples : 0;

      if (n > 1) {
         nir_def *id = nir_iand_imm(b, from_id ? in->src[0].ssa : nir_load_sample_id(b), n - 1);
         const float (*pos)[2] = n == 4 ? sample_pos4 : sample_pos2;

         r = nir_imm_vec2(b, pos[0][0], pos[0][1]);
         for (unsigned i = 1; i < n; i++)
            r = nir_bcsel(b, nir_ieq_imm(b, id, i), nir_imm_vec2(b, pos[i][0], pos[i][1]), r);
      } else {
         r = nir_imm_vec2(b, 0.5f, 0.5f);
      }
      break;
   }
   default:
      return false;
   }
   nir_def_replace(&in->def, r);
   return true;
}

/* A fragment program's sample variables: constants unless it runs per sample (samples 2
 * or 4, key fs.sample_rate), the position then from the sample's index */
/* glSampleMask's cleared samples (sgx_key fs.sample_drop) in a program run per sample: the
 * sample discarded when its bit is in `drop` */
bool
sgx_nir_drop_samples(nir_shader *s, unsigned drop)
{
   if (!drop)
      return false;
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   nir_builder b = nir_builder_at(nir_before_impl(impl));

   nir_demote_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, nir_ushr(&b, nir_imm_int(&b, drop),
                                                               nir_load_sample_id(&b)), 1), 0));
   s->info.fs.uses_discard = true;
   return nir_progress(true, impl, nir_metadata_none);
}

/* GL_SAMPLE_ALPHA_TO_COVERAGE on a multisampled target run per sample:
 * discard each sample whose color0 alpha is below (sample_id + 0.5) / samples. */
bool
sgx_nir_alpha_to_coverage(nir_shader *s, unsigned samples)
{
   if (samples <= 1)
      return false;

   uint64_t color0_drv_mask = 0;
   nir_foreach_shader_out_variable(var, s) {
      if ((var->data.location == FRAG_RESULT_COLOR ||
           var->data.location == FRAG_RESULT_DATA0) &&
          var->data.driver_location < 64)
         color0_drv_mask |= 1ull << var->data.driver_location;
   }

   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   nir_builder b = nir_builder_create(impl);
   bool progress = false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
         if (in->intrinsic != nir_intrinsic_store_output)
            continue;
         const gl_frag_result loc =
            (gl_frag_result)nir_intrinsic_io_semantics(in).location;
         const unsigned base = nir_intrinsic_base(in);
         const bool is_color0 =
            loc == FRAG_RESULT_COLOR || loc == FRAG_RESULT_DATA0 ||
            (base < 64 && (color0_drv_mask & (1ull << base)) &&
             nir_src_is_const(in->src[1]) && nir_src_as_uint(in->src[1]) == 0);
         if (!is_color0)
            continue;
         if (nir_alu_type_get_base_type(nir_intrinsic_src_type(in)) != nir_type_float)
            continue;
         const unsigned comp = nir_intrinsic_component(in);
         const unsigned wmask = nir_intrinsic_write_mask(in);
         if (comp > 3 || comp + in->num_components <= 3)
            continue;
         const unsigned alpha_ch = 3u - comp;
         if (!(wmask & (1u << alpha_ch)))
            continue;

         b.cursor = nir_before_instr(instr);
         nir_def *a = nir_channel(&b, in->src[0].ssa, alpha_ch);
         if (a->bit_size == 16)
            a = nir_f2f32(&b, a);
         else if (a->bit_size != 32)
            continue;
         nir_def *sid = nir_i2f32(&b, nir_load_sample_id(&b));
         nir_def *thr = nir_fmul_imm(&b, nir_fadd_imm(&b, sid, 0.5f),
                                     1.0f / (float)samples);
         nir_demote_if(&b, nir_inot(&b, nir_fge(&b, a, thr)));
         progress = true;
      }
   }
   if (progress) {
      s->info.fs.uses_discard = true;
      return nir_progress(true, impl, nir_metadata_none);
   }
   return false;
}

/* gl_Layer in a pixel program: the layer the render covers (sgx_key fs.layer), no varying */
static bool
lower_fs_layer_instr(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   const unsigned layer = *(const unsigned *)data;

   if (!(in->intrinsic == nir_intrinsic_load_layer_id ||
         (in->intrinsic == nir_intrinsic_load_input &&
          nir_intrinsic_io_semantics(in).location == VARYING_SLOT_LAYER)))
      return false;
   b->cursor = nir_before_instr(&in->instr);
   nir_def_replace(&in->def, nir_imm_intN_t(b, layer, in->def.bit_size));
   return true;
}

bool
sgx_nir_lower_fs_layer(nir_shader *s, unsigned layer)
{
   if (!nir_shader_intrinsics_pass(s, lower_fs_layer_instr, nir_metadata_control_flow, &layer))
      return false;
   nir_foreach_shader_in_variable_safe(var, s)
      if (var->data.location == VARYING_SLOT_LAYER)
         exec_node_remove(&var->node);
   s->info.inputs_read &= ~VARYING_BIT_LAYER;
   BITSET_CLEAR(s->info.system_values_read, SYSTEM_VALUE_LAYER_ID);
   return true;
}

static bool
lower_depth_clamp_instr(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   const bool clip_halfz = *(const bool *)data;

   if (in->intrinsic != nir_intrinsic_store_output ||
       nir_intrinsic_io_semantics(in).location != VARYING_SLOT_POS)
      return false;
   const unsigned comp = nir_intrinsic_component(in);
   const unsigned mask = nir_intrinsic_write_mask(in);
   if (comp != 0 || (mask & 0xc) != 0xc || in->src[0].ssa->num_components < 4)
      return false;

   b->cursor = nir_before_instr(&in->instr);
   nir_def *pos = in->src[0].ssa;
   nir_def *z = nir_channel(b, pos, 2);
   nir_def *w = nir_channel(b, pos, 3);
   nir_def *lo = clip_halfz ? nir_imm_float(b, 0.0f) : nir_fneg(b, w);
   nir_def *clamped = nir_fmin(b, nir_fmax(b, z, lo), w);
   nir_src_rewrite(&in->src[0], nir_vector_insert_imm(b, pos, clamped, 2));
   return true;
}

bool
sgx_nir_lower_depth_clamp(nir_shader *s, bool clip_halfz)
{
   return nir_shader_intrinsics_pass(s, lower_depth_clamp_instr,
                                     nir_metadata_control_flow, &clip_halfz);
}

bool
sgx_nir_lower_fs_clip_dist(nir_shader *s, uint8_t clip_dist_mask)
{
   clip_dist_mask &= 0xf;
   if (!clip_dist_mask)
      return false;

   nir_variable *var = NULL;
   nir_foreach_shader_in_variable(v, s) {
      if (v->data.location == VARYING_SLOT_CLIP_DIST0) {
         var = v;
         break;
      }
   }
   if (!var) {
      var = nir_variable_create(s, nir_var_shader_in, glsl_vec4_type(), "clip_dist0");
      var->data.location = VARYING_SLOT_CLIP_DIST0;
      var->data.driver_location = s->num_inputs++;
      s->info.inputs_read |= VARYING_BIT_CLIP_DIST0;
   }

   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *clip = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                                  .base = var->data.driver_location,
                                  .io_semantics = {
                                     .location = VARYING_SLOT_CLIP_DIST0,
                                     .num_slots = 1,
                                  });
   nir_def *kill = NULL;
   for (unsigned i = 0; i < 4; i++) {
      if (!(clip_dist_mask & (1u << i)))
         continue;
      nir_def *neg = nir_flt_imm(&b, nir_channel(&b, clip, i), 0.0f);
      kill = kill ? nir_ior(&b, kill, neg) : neg;
   }
   if (kill) {
      nir_discard_if(&b, kill);
      s->info.fs.uses_discard = true;
   }
   nir_progress(true, impl, nir_metadata_control_flow);
   return true;
}

bool
sgx_nir_lower_sample_vars(nir_shader *s, unsigned samples, unsigned pos_samples)
{
   struct sample_vars k = { samples, pos_samples };

   return nir_shader_intrinsics_pass(s, lower_sample_var, nir_metadata_control_flow, &k);
}

static bool
robust_ssbo_filter(const nir_intrinsic_instr *in, const void *data)
{
   return in->intrinsic == nir_intrinsic_load_ssbo || in->intrinsic == nir_intrinsic_store_ssbo ||
          in->intrinsic == nir_intrinsic_ssbo_atomic ||
          in->intrinsic == nir_intrinsic_ssbo_atomic_swap;
}

/* A robust context's storage accesses: past the block's size at offset 0 */
bool
sgx_nir_lower_robust_ssbo(nir_shader *s)
{
   if (!s->info.num_ssbos)
      return false;
   if (!nir_lower_robust_access(s, robust_ssbo_filter, NULL))
      return false;
   NIR_PASS(_, s, nir_opt_constant_folding);
   NIR_PASS(_, s, nir_opt_dce);
   return true;
}

/* A merged geometry variant (sgx_nir_merge_gs) as prepare leaves a program: its variables
 * to values, its divisions and selects lowered, optimized */
void
sgx_nir_finish_merged(nir_shader *s)
{
   const nir_lower_idiv_options idiv = { .allow_fp16 = false };

   NIR_PASS(_, s, nir_lower_global_vars_to_local);
   NIR_PASS(_, s, nir_lower_vars_to_ssa);
   NIR_PASS(_, s, nir_lower_indirect_derefs_to_if_else_trees,
            nir_var_function_temp | nir_var_shader_temp, UINT32_MAX);
   NIR_PASS(_, s, nir_lower_vars_to_ssa);
   NIR_PASS(_, s, nir_opt_copy_prop);
   NIR_PASS(_, s, nir_opt_constant_folding);
   NIR_PASS(_, s, nir_opt_idiv_const, 32);
   NIR_PASS(_, s, nir_lower_idiv, &idiv);
   NIR_PASS(_, s, nir_lower_alu);
   optimize(s, false);
   NIR_PASS(_, s, nir_shader_alu_pass, lower_ufind_msb_instr, nir_metadata_control_flow, NULL);
   NIR_PASS(_, s, nir_opt_algebraic_late);
   NIR_PASS(_, s, nir_opt_copy_prop);
   NIR_PASS(_, s, nir_opt_dce);
   NIR_PASS(_, s, nir_remove_dead_variables, nir_var_function_temp | nir_var_shader_temp, NULL);
   nir_sweep(s);
}

/* A storage block offset (x + a constant) that several accesses share: each access its own
 * add, so the offsets do not stay live between them (a serial control program's record
 * addresses, sgx_nir_tess.c serialize_tcs) */
static bool
offset_use(const nir_src *src)
{
   if (nir_src_is_if(src) || nir_src_use_instr(src)->type != nir_instr_type_intrinsic)
      return false;
   const nir_intrinsic_instr *in = nir_instr_as_intrinsic(nir_src_use_instr(src));

   return (in->intrinsic == nir_intrinsic_load_ssbo && src == &in->src[1]) ||
          (in->intrinsic == nir_intrinsic_store_ssbo && src == &in->src[2]);
}

bool
sgx_nir_split_shared_offsets(nir_shader *s)
{
   bool progress = false;

   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            bool all = true, first = true;

            if (alu->op != nir_op_iadd ||
                !(nir_src_is_const(alu->src[0].src) || nir_src_is_const(alu->src[1].src)) ||
                list_is_singular(&alu->def.uses))
               continue;
            nir_foreach_use_including_if(src, &alu->def)
               all &= offset_use(src);
            if (!all)
               continue;
            nir_foreach_use_safe(src, &alu->def) {
               if (first) {
                  first = false;
                  continue;
               }
               nir_instr *copy = nir_instr_clone(s, instr);

               nir_instr_insert_before(nir_src_use_instr(src), copy);
               nir_src_rewrite(src, &nir_instr_as_alu(copy)->def);
            }
            progress = true;
         }
      }
      nir_progress(progress, impl, nir_metadata_control_flow);
   }
   return progress;
}

void
sgx_nir_prepare_gs(nir_shader *s)
{
   NIR_PASS(_, s, nir_lower_returns);
   NIR_PASS(_, s, nir_lower_gs_intrinsics, nir_lower_gs_intrinsics_count_vertices_per_primitive);
   prepare(s, false, false);
}

/* a tessellation program: its outputs stay where they are stored (sgx_nir_tess.c moves
 * them) */
void
sgx_nir_prepare_tess(nir_shader *s)
{
   NIR_PASS(_, s, nir_lower_returns);
   prepare(s, false, false);
}

static bool
has_control_flow(const nir_shader *s)
{
   nir_function_impl *impl = nir_shader_get_entrypoint((nir_shader *)s);

   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type != nir_cf_node_block)
         return true;
   }
   return false;
}

static bool
lower_const_tex_size_instr(nir_builder *b, nir_tex_instr *tex, void *data)
{
   const struct sgx_key *key = data;

   if (tex->op != nir_texop_txs || tex->texture_index >= SGX_MAX_SAMPLERS)
      return false;
   const uint16_t w = key->gxp_tex_width[tex->texture_index];
   const uint16_t h = key->gxp_tex_height[tex->texture_index];
   if (!w || !h)
      return false;
   b->cursor = nir_before_instr(&tex->instr);
   const unsigned n = tex->def.num_components;
   nir_def *c[4] = {
      nir_imm_int(b, w),
      nir_imm_int(b, h),
      nir_imm_int(b, 1),
      nir_imm_int(b, 1),
   };
   nir_def_replace(&tex->def, nir_vec(b, c, n));
   return true;
}

bool
sgx_nir_lower_const_tex_size(nir_shader *s, const struct sgx_key *key)
{
   if (!key->gxp_mode)
      return false;
   bool progress = false;
   NIR_PASS(progress, s, nir_shader_tex_pass, lower_const_tex_size_instr,
            nir_metadata_control_flow, (void *)key);
   if (progress) {
      NIR_PASS(_, s, nir_opt_constant_folding);
      NIR_PASS(_, s, nir_opt_algebraic);
      NIR_PASS(_, s, nir_opt_constant_folding);
      NIR_PASS(_, s, nir_opt_copy_prop);
      NIR_PASS(_, s, nir_opt_dce);
   }
   return progress;
}

void
sgx_nir_prepare(nir_shader *s)
{
   if (!has_control_flow(s)) {
      prepare(s, false, false);
      return;
   }
   if (s->info.stage != MESA_SHADER_GEOMETRY) {
      prepare(s, true, false);
      return;
   }
   nir_shader *again = nir_shader_clone(NULL, s);

   prepare(s, false, false);
   /* The translation writes outputs where they are stored, which suits a
    * program that stores them in one block: they are not kept until the end.
    * A store left in a branch or a loop moves to the end instead. */
   if (outputs_in_control_flow(s)) {
      prepare(again, true, false);
      nir_shader_replace(s, again);
   } else {
      ralloc_free(again);
   }
}

void
sgx_nir_prepare_gxp(nir_shader *s)
{
   /* When control flow exists, lower output vars to temporaries after nir_lower_returns
    * in a single pass instead of cloning and running prepare() twice. */
   prepare(s, has_control_flow(s), true);
}

/*
 * 1-bit phis as 32-bit ones holding 0 or 1, for nir_convert_from_ssa: the registers it makes
 * of phis are 32-bit quads (sgx_vec.cpp decl_reg). Each source widened at the end of its
 * block (b2i32), unless it is such a phi itself; the users read ine(phi, 0).
 */
bool
sgx_nir_widen_bool_phis(nir_shader *s)
{
   bool any = false;

   nir_foreach_function_impl(impl, s) {
      nir_builder b = nir_builder_create(impl);
      struct util_dynarray phis;
      bool progress = false;

      util_dynarray_init(&phis, NULL);
      nir_foreach_block(block, impl) {
         nir_foreach_phi(phi, block) {
            if (phi->def.bit_size == 1)
               util_dynarray_append_typed(&phis, nir_phi_instr *, phi);
         }
      }
      util_dynarray_foreach(&phis, nir_phi_instr *, p)
         (*p)->def.bit_size = 32;
      util_dynarray_foreach(&phis, nir_phi_instr *, p) {
         nir_phi_instr *phi = *p;
         bool need_narrow = false;

         nir_foreach_use_including_if(use, &phi->def) {
            if (nir_src_is_if(use) ||
                nir_src_use_instr(use)->type != nir_instr_type_phi) {
               need_narrow = true;
               break;
            }
         }
         if (need_narrow) {
            b.cursor = nir_after_phis(phi->instr.block);
            nir_def *narrow = nir_ine_imm(&b, &phi->def, 0);
            nir_foreach_use_including_if_safe(use, &phi->def) {
               if (!nir_src_is_if(use) &&
                   (nir_src_use_instr(use) == nir_def_instr(narrow) ||
                    nir_src_use_instr(use)->type == nir_instr_type_phi))
                  continue;
               nir_src_rewrite(use, narrow);
            }
         }
         progress = true;
      }
      util_dynarray_foreach(&phis, nir_phi_instr *, p) {
         nir_foreach_phi_src(src, *p) {
            if (src->src.ssa->bit_size != 1)
               continue;
            b.cursor = nir_after_block_before_jump(src->pred);
            nir_src_rewrite(&src->src, nir_b2i32(&b, src->src.ssa));
         }
      }
      util_dynarray_fini(&phis);
      nir_progress(progress, impl, nir_metadata_control_flow);
      any |= progress;
   }
   return any;
}
