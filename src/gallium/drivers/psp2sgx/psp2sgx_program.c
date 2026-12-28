/*
 * Copyright © 2026 Willi Ye
 * SPDX-License-Identifier: MIT
 *
 * Shader programs: NIR from st/mesa (or TGSI, through tgsi_to_nir) goes
 * through the compiler's NIR preparation once, when the CSO is created;
 * each variant
 * (the state a program depends on: vertex formats, blending, the colour
 * mask) is compiled and uploaded into its stage's code window on first use.
 * Compiled variants are kept in the disk shader cache (the screen's
 * disk_cache, through EGL_ANDROID_blob_cache), so a later run uploads them
 * without compiling.
 */
#include <stdio.h>
#include <string.h>
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif
#include <unistd.h>

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_serialize.h"
#include "compiler/nir/nir_xfb_info.h"
#include "util/blob.h"
#include "util/disk_cache.h"
#include "nir/tgsi_to_nir.h"
#include "tgsi/tgsi_dump.h"
#include "util/log.h"
#include "util/os_time.h"
#include "util/u_atomic.h"
#include "util/hash_table.h"
#include "util/ralloc.h"
#include "util/u_debug.h"
#include "util/u_memory.h"

#include "psp2sgx_context.h"
#include "psp2sgx_pds.h"
#include "psp2sgx_render.h"
#include "psp2sgx_screen.h"
#include "sgx_compiler.h"

static uint32_t
key_hash(const void *key)
{
   return _mesa_hash_data(key, SGX_KEY_SIZE((const struct sgx_key *)key));
}

static bool
key_equal(const void *a, const void *b)
{
   STATIC_ASSERT(sizeof(struct sgx_key) % 4 == 0);
   STATIC_ASSERT(offsetof(struct sgx_key, gxp_ubo_size) % 4 == 0);
   const struct sgx_key *ka = a;
   const struct sgx_key *kb = b;
   if (ka->gxp_mode != kb->gxp_mode)
      return false;
   const size_t sz = SGX_KEY_SIZE(ka);
   if (!(((uintptr_t)a | (uintptr_t)b) & 3)) {
      const uint32_t *wa = a;
      const uint32_t *wb = b;
      size_t i = sz / 4;
#ifdef __ARM_NEON
      while (i & 3) {
         i--;
         if (wa[i] != wb[i])
            return false;
      }
      while (i >= 4) {
         i -= 4;
         uint32x4_t diff = veorq_u32(vld1q_u32(wa + i), vld1q_u32(wb + i));
         uint32x2_t d = vorr_u32(vget_low_u32(diff), vget_high_u32(diff));
         if (vget_lane_u64(vreinterpret_u64_u32(d), 0) != 0)
            return false;
      }
#else
      while (i-- > 0) {
         if (wa[i] != wb[i])
            return false;
      }
#endif
      return true;
   }
   return memcmp(a, b, sz) == 0;
}

struct psp2sgx_prog_meta {
   uint32_t tex_units;
   uint32_t shadow_units;
   uint32_t tex3d_units;
   uint32_t txl_units;
   uint16_t attribs;
   uint8_t ubo_slots;
   uint8_t ssbo_slots;
   uint8_t reads_sample_pos;
   uint8_t xfb_buffers;
   int16_t tint_uniform_slot;
   uint16_t xfb_stride[PIPE_MAX_SO_BUFFERS];
};

static void
prog_meta_cache_key(struct disk_cache *cache, const void *raw_nir, size_t raw_size,
                    uint8_t stage, cache_key ckey)
{
   struct blob b;

   blob_init(&b);
   blob_write_bytes(&b, "sgx_meta_v5", 11);
   blob_write_uint8(&b, stage);
   blob_write_bytes(&b, raw_nir, raw_size);
   disk_cache_compute_key(cache, b.data, b.size, ckey);
   blob_finish(&b);
}

static struct psp2sgx_program *
program_create(struct pipe_context *pctx, const struct pipe_shader_state *cso,
               enum sgx_stage stage)
{
   struct psp2sgx_context *ctx = psp2sgx_context(pctx);
   struct psp2sgx_program *prog = CALLOC_STRUCT(psp2sgx_program);
   struct nir_shader *nir;
   struct blob blob;

   if (!prog)
      return NULL;
   prog->stage = stage;
   if (cso->type == PIPE_SHADER_IR_NIR) {
      /* the CSO hands the shader over */
      nir = cso->ir.nir;
   } else {
      if (ctx->screen->debug & PSP2SGX_DEBUG_SHADERS)
         tgsi_dump_to_file(cso->tokens, 0, ctx->screen->debug_out);
      nir = tgsi_to_nir(cso->tokens, pctx->screen, false);
   }
   if (!nir) {
      FREE(prog);
      return NULL;
   }
   prog->flat_mask = sgx_nir_flat_inputs(nir);
   prog->flat_scalar_mask = sgx_nir_flat_scalar_inputs(nir);
   prog->images = MIN2(nir->info.num_images, SGX_MAX_IMAGES);
   if (nir->info.stage != MESA_SHADER_FRAGMENT && prog->images)
      prog->flat_images = sgx_nir_flat_images(nir);
   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      prog->flat_images = sgx_nir_flat_images(nir);
      prog->formatless_images = sgx_nir_formatless_images(nir);
      prog->reads_target = nir->info.fs.uses_fbfetch_output;
      /* gl_SampleMask written: each sample tests its bit (sgx_nir.c lower_sample_mask_out);
       * gl_SampleMaskIn is read at either rate (sgx_vec.cpp) */
      prog->reads_sample_mask = BITSET_TEST(nir->info.system_values_read,
                                            SYSTEM_VALUE_SAMPLE_MASK_IN);
      prog->reads_face = BITSET_TEST(nir->info.system_values_read, SYSTEM_VALUE_FRONT_FACE);
      prog->reads_layer = (nir->info.inputs_read & VARYING_BIT_LAYER) ||
                          BITSET_TEST(nir->info.system_values_read, SYSTEM_VALUE_LAYER_ID);
      prog->sample_shading = nir->info.fs.uses_sample_shading ||
                             nir->info.fs.uses_sample_qualifier ||
                             (nir->info.outputs_written &
                              BITFIELD64_BIT(FRAG_RESULT_SAMPLE_MASK));
   }
   prog->writes_memory = nir->info.writes_memory;
   if (nir->info.stage == MESA_SHADER_VERTEX &&
       (nir->info.outputs_written & VARYING_BIT_CLIP_DIST0)) {
      unsigned n = nir->info.clip_distance_array_size;
      prog->clip_dist_mask = n ? (uint8_t)((1u << MIN2(n, 4u)) - 1u) : 0xf;
   }
   if (nir->info.stage == MESA_SHADER_VERTEX)
      prog->writes_psiz = (nir->info.outputs_written & VARYING_BIT_PSIZ) != 0;
   if (nir->info.stage == MESA_SHADER_TESS_CTRL) {
      static uint32_t tcs_ids;

      /* its record's layout (sgx_nir_tess.c): the per-vertex outputs but the levels and the
       * bounding box, which are the patch's or go nowhere */
      prog->tess_out = (uint8_t)nir->info.tess.tcs_vertices_out;
      prog->tess_vmask = nir->info.outputs_written &
                         ~(VARYING_BIT_TESS_LEVEL_OUTER | VARYING_BIT_TESS_LEVEL_INNER |
                           VARYING_BIT_BOUNDING_BOX0 | VARYING_BIT_BOUNDING_BOX1);
      prog->tess_pmask = nir->info.patch_outputs_written;
      prog->tcs_id = p_atomic_inc_return(&tcs_ids);
      sgx_nir_prepare_tess(nir);
      prog->tcs_serial = sgx_nir_tcs_has_barrier(nir);
   } else if (nir->info.stage == MESA_SHADER_TESS_EVAL) {
      const enum tess_primitive_mode mode = nir->info.tess._primitive_mode;

      prog->tes = true;
      prog->tess_prim = mode == TESS_PRIMITIVE_QUADS ? SGX_TESS_QUADS :
                        mode == TESS_PRIMITIVE_ISOLINES ? SGX_TESS_ISOLINES : SGX_TESS_TRIANGLES;
      prog->tess_spacing = nir->info.tess.spacing == TESS_SPACING_FRACTIONAL_ODD ? SGX_TESS_ODD :
                           nir->info.tess.spacing == TESS_SPACING_FRACTIONAL_EVEN ? SGX_TESS_EVEN :
                           SGX_TESS_EQUAL;
      prog->tess_cw = nir->info.tess.ccw == false;
      prog->tess_points = nir->info.tess.point_mode;
      sgx_nir_prepare_tess(nir);
   } else if (stage == SGX_STAGE_GEOMETRY) {
      static uint32_t gs_ids;

      prog->gs_in_prim = (uint8_t)nir->info.gs.input_primitive;
      prog->gs_out_prim = (uint8_t)nir->info.gs.output_primitive;
      prog->writes_layer = (nir->info.outputs_written & VARYING_BIT_LAYER) != 0;
      prog->gs_max_vertices = (uint16_t)nir->info.gs.vertices_out;
      prog->gs_invocations = (uint8_t)MAX2(nir->info.gs.invocations, 1);
      prog->gs_id = p_atomic_inc_return(&gs_ids);
      sgx_nir_prepare_gs(nir);
      prog->gs_static_prims = (int16_t)sgx_gs_static_prims(nir);
   } else {
      /* Standard VS/FS: serialize raw NIR first so warm disk-cache hits can
       * restore scanned metadata and skip sgx_nir_prepare() completely. */
      struct disk_cache *cache = ctx->screen->disk_cache;
      const bool use_cache = cache &&
                             !(ctx->screen->debug & (PSP2SGX_DEBUG_NOCACHE | PSP2SGX_DEBUG_SHADERS));
      if (use_cache) {
         cache_key mkey;
         size_t msize = 0;

         blob_init(&blob);
         nir_serialize(&blob, nir, true);
         if (blob.out_of_memory) {
            blob_finish(&blob);
            ralloc_free(nir);
            FREE(prog);
            return NULL;
         }
         blob_finish_get_buffer(&blob, &prog->nir_blob, &prog->nir_size);
         prog_meta_cache_key(cache, prog->nir_blob, prog->nir_size, (uint8_t)stage, mkey);
         struct psp2sgx_prog_meta *m = disk_cache_get(cache, mkey, &msize);
         if (m && msize == sizeof(*m)) {
            prog->tex_units = m->tex_units;
            prog->shadow_units = m->shadow_units;
            prog->tex3d_units = m->tex3d_units;
            prog->txl_units = m->txl_units;
            prog->attribs = m->attribs;
            prog->ubo_slots = m->ubo_slots;
            prog->ssbo_slots = m->ssbo_slots;
            prog->reads_sample_pos = m->reads_sample_pos != 0;
            prog->xfb_buffers = m->xfb_buffers;
            prog->tint_uniform_slot = m->tint_uniform_slot;
            memcpy(prog->xfb_stride, m->xfb_stride, sizeof(prog->xfb_stride));
            free(m);
            ralloc_free(nir);
            prog->nir_prepared = false;
            prog->variants = _mesa_hash_table_create(NULL, key_hash, key_equal);
            return prog;
         }
         free(m);
         sgx_nir_prepare(nir);
         prog->nir_prepared = false;
      } else {
         sgx_nir_prepare(nir);
         prog->nir_prepared = true;
      }
   }
   if (nir->info.stage == MESA_SHADER_TESS_CTRL ||
       nir->info.stage == MESA_SHADER_TESS_EVAL ||
       stage == SGX_STAGE_GEOMETRY)
      prog->nir_prepared = true;
   prog->ubo_slots = 1;
   prog->tint_uniform_slot = -1;
   nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
      nir_foreach_instr(instr, block) {
         nir_tex_instr *tex;

         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_input &&
             nir->info.stage == MESA_SHADER_VERTEX) {
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            const unsigned a = nir_intrinsic_base(in) +
                               (nir_src_is_const(in->src[0]) ? nir_src_as_uint(in->src[0]) : 0);

            prog->attribs |= nir_src_is_const(in->src[0]) && a < SGX_MAX_ATTRIBS ?
                             (uint16_t)(1u << a) : (uint16_t)BITFIELD_MASK(SGX_MAX_ATTRIBS);
         }
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_sample_pos_from_id)
            prog->reads_sample_pos = true;
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_ubo) {
            nir_src *bi = &nir_instr_as_intrinsic(instr)->src[0];

            prog->ubo_slots = nir_src_is_const(*bi) ?
                              MAX2(prog->ubo_slots, MIN2(nir_src_as_uint(*bi) + 2, SGX_MAX_UBOS)) :
                              SGX_MAX_UBOS;
         }
         if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            const nir_src *bi = in->intrinsic == nir_intrinsic_store_ssbo ? &in->src[1] :
                                in->intrinsic == nir_intrinsic_load_ssbo ||
                                in->intrinsic == nir_intrinsic_ssbo_atomic ||
                                in->intrinsic == nir_intrinsic_ssbo_atomic_swap ||
                                in->intrinsic == nir_intrinsic_get_ssbo_size ? &in->src[0] : NULL;

            if (bi)
               prog->ssbo_slots = nir_src_is_const(*bi) ?
                                  MAX2(prog->ssbo_slots,
                                       MIN2(nir_src_as_uint(*bi) + 1, SGX_MAX_SSBOS)) :
                                  SGX_MAX_SSBOS;
         }
         if (instr->type != nir_instr_type_tex)
            continue;
         tex = nir_instr_as_tex(instr);
         if (tex->texture_index >= SGX_MAX_SAMPLERS)
            continue;
         prog->tex_units |= 1u << tex->texture_index;
         if (tex->is_shadow)
            prog->shadow_units |= 1u << tex->texture_index;
         if (tex->sampler_dim == GLSL_SAMPLER_DIM_3D)
            prog->tex3d_units |= 1u << tex->texture_index;
         if (tex->op == nir_texop_txl)
            prog->txl_units |= 1u << tex->texture_index;
      }
   }
   if (stage == SGX_STAGE_FRAGMENT && !nir->info.fs.uses_discard && !nir->info.writes_memory) {
      nir_function_impl *impl = nir_shader_get_entrypoint(nir);

      if (exec_list_length(&impl->body) == 1) {
         nir_block *blk = nir_start_block(impl);
         nir_intrinsic_instr *store = NULL;
         unsigned num_stores = 0, num_tex = 0;

         nir_foreach_instr(instr, blk) {
            if (instr->type == nir_instr_type_tex) {
               num_tex++;
            } else if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
               if (in->intrinsic == nir_intrinsic_store_output) {
                  store = in;
                  num_stores++;
               }
            }
         }
         if (num_stores == 1 && num_tex == 1 && store &&
             nir_intrinsic_write_mask(store) == 0xf &&
             store->num_components == 4 &&
             (nir_intrinsic_io_semantics(store).location == FRAG_RESULT_COLOR ||
              nir_intrinsic_io_semantics(store).location == FRAG_RESULT_DATA0)) {
            nir_instr *src_i = nir_def_instr(store->src[0].ssa);
            if (src_i->type == nir_instr_type_alu) {
               nir_alu_instr *alu = nir_instr_as_alu(src_i);
               if (alu->op == nir_op_fmul && alu->def.num_components == 4 &&
                   alu->def.bit_size == 32) {
                  for (unsigned side = 0; side < 2; side++) {
                     nir_instr *ti = nir_def_instr(alu->src[side].src.ssa);
                     nir_instr *ui = nir_def_instr(alu->src[1 - side].src.ssa);
                     if (ti->type != nir_instr_type_tex || ui->type != nir_instr_type_intrinsic)
                        continue;
                     nir_intrinsic_instr *uin = nir_instr_as_intrinsic(ui);
                     if (uin->intrinsic != nir_intrinsic_load_uniform ||
                         uin->def.bit_size != 32 || !nir_src_is_const(uin->src[0]))
                        continue;
                     bool tex_id = true;
                     for (unsigned c = 0; c < 4; c++)
                        tex_id &= (alu->src[side].swizzle[c] == c);
                     if (!tex_id)
                        continue;
                     const unsigned slot = nir_intrinsic_base(uin) + nir_src_as_uint(uin->src[0]);
                     if (slot >= 256)
                        continue;
                     const uint8_t *uswz = alu->src[1 - side].swizzle;
                     if (uin->num_components == 4 &&
                         uswz[0] == 0 && uswz[1] == 1 && uswz[2] == 2 && uswz[3] == 3) {
                        prog->tint_uniform_slot = (int16_t)slot;
                     } else if (uswz[0] == uswz[1] && uswz[0] == uswz[2] && uswz[0] == uswz[3]) {
                        const unsigned comp = nir_intrinsic_component(uin) + uswz[0];
                        if (comp < 4)
                           prog->tint_uniform_slot = (int16_t)(0x1000u | (comp << 8) | slot);
                     }
                  }
               }
            }
         }
      }
   }
   if (nir->xfb_info) {
      for (unsigned b = 0; b < PIPE_MAX_SO_BUFFERS; b++) {
         if (nir->xfb_info->buffers_written & (1u << b)) {
            prog->xfb_buffers |= 1u << b;
            prog->xfb_stride[b] = nir->xfb_info->buffers[b].stride;
         }
      }
   }
   if (ctx->screen->debug & PSP2SGX_DEBUG_SHADERS)
      nir_print_shader(nir, ctx->screen->debug_out);
   if (!prog->nir_blob) {
      blob_init(&blob);
      nir_serialize(&blob, nir, true);
      ralloc_free(nir);
      if (blob.out_of_memory) {
         blob_finish(&blob);
         FREE(prog);
         return NULL;
      }
      blob_finish_get_buffer(&blob, &prog->nir_blob, &prog->nir_size);
   } else {
      struct psp2sgx_prog_meta meta = {
         .tex_units = prog->tex_units,
         .shadow_units = prog->shadow_units,
         .tex3d_units = prog->tex3d_units,
         .txl_units = prog->txl_units,
         .attribs = prog->attribs,
         .ubo_slots = prog->ubo_slots,
         .ssbo_slots = prog->ssbo_slots,
         .reads_sample_pos = prog->reads_sample_pos ? 1 : 0,
         .xfb_buffers = prog->xfb_buffers,
         .tint_uniform_slot = prog->tint_uniform_slot,
      };
      cache_key mkey;

      memcpy(meta.xfb_stride, prog->xfb_stride, sizeof(meta.xfb_stride));
      prog_meta_cache_key(ctx->screen->disk_cache, prog->nir_blob, prog->nir_size,
                          (uint8_t)stage, mkey);
      disk_cache_put(ctx->screen->disk_cache, mkey, &meta, sizeof(meta), NULL);
      /* Keep the already-prepared NIR serialized so the imminent cold variant
       * compile (and any subsequent variants or spill retries) does not run
       * sgx_nir_prepare() a second time while nir_blob stays raw for cache keys. */
      blob_init(&blob);
      nir_serialize(&blob, nir, false);
      if (!blob.out_of_memory)
         blob_finish_get_buffer(&blob, &prog->prepared_blob, &prog->prepared_size);
      else
         blob_finish(&blob);
      ralloc_free(nir);
   }
   prog->variants = _mesa_hash_table_create(NULL, key_hash, key_equal);
   return prog;
}

static void *
create_vs_state(struct pipe_context *pctx, const struct pipe_shader_state *cso)
{
   return program_create(pctx, cso, SGX_STAGE_VERTEX);
}

static void *
create_fs_state(struct pipe_context *pctx, const struct pipe_shader_state *cso)
{
   return program_create(pctx, cso, SGX_STAGE_FRAGMENT);
}

static void *
create_gs_state(struct pipe_context *pctx, const struct pipe_shader_state *cso)
{
   return program_create(pctx, cso, SGX_STAGE_GEOMETRY);
}

static void *
create_tcs_state(struct pipe_context *pctx, const struct pipe_shader_state *cso)
{
   return program_create(pctx, cso, SGX_STAGE_TESS_CTRL);
}

/* an evaluation program: a vertex program's variants (sgx_nir_tess.c sgx_nir_tes_vertex) */
static void *
create_tes_state(struct pipe_context *pctx, const struct pipe_shader_state *cso)
{
   return program_create(pctx, cso, SGX_STAGE_VERTEX);
}

static void
delete_program(struct pipe_context *pctx, void *hwcso)
{
   struct psp2sgx_context *ctx = psp2sgx_context(pctx);
   struct psp2sgx_program *prog = hwcso;

   psp2sgx_evict_vcache_prog(ctx, prog);
   if (ctx->zs_check_fs == prog)
      ctx->zs_check_fs = NULL;
   ctx->last_link_valid = false;

   /* the code's chunk goes when nothing in it lives; jobs in flight that
    * run it hold its BO (psp2sgx_job_draw) */
   hash_table_foreach(prog->variants, entry) {
      struct psp2sgx_variant *v = entry->data;

      if (v->code_va)
         psp2sgx_free_code(psp2sgx_context(pctx)->screen, prog->stage, v->code_va,
                           v->shader->num_instrs * 8);
      if (v->sec_va)
         psp2sgx_free_code(psp2sgx_context(pctx)->screen, prog->stage, v->sec_va,
                           v->sec_size);
      sgx_shader_free(v->shader);
      FREE(v);
   }
   _mesa_hash_table_destroy(prog->variants, NULL);
   free(prog->prepared_blob);
   free(prog->nir_blob);
   FREE(prog);
}

static void
bind_vs_state(struct pipe_context *pctx, void *hwcso)
{
   struct psp2sgx_context *ctx = psp2sgx_context(pctx);

   ctx->vs = hwcso;
   psp2sgx_update_draw_slow_flags(ctx);
   ctx->dirty |= PSP2SGX_DIRTY_PROGRAM;
}

static void
bind_gs_state(struct pipe_context *pctx, void *hwcso)
{
   struct psp2sgx_context *ctx = psp2sgx_context(pctx);

   ctx->gs = hwcso;
   psp2sgx_update_draw_slow_flags(ctx);
   ctx->dirty |= PSP2SGX_DIRTY_PROGRAM;
}

static void
bind_tcs_state(struct pipe_context *pctx, void *hwcso)
{
   struct psp2sgx_context *ctx = psp2sgx_context(pctx);

   ctx->tcs = hwcso;
   ctx->dirty |= PSP2SGX_DIRTY_PROGRAM;
}

static void
bind_tes_state(struct pipe_context *pctx, void *hwcso)
{
   struct psp2sgx_context *ctx = psp2sgx_context(pctx);

   ctx->tes = hwcso;
   psp2sgx_update_draw_slow_flags(ctx);
   ctx->dirty |= PSP2SGX_DIRTY_PROGRAM;
}

static void
bind_fs_state(struct pipe_context *pctx, void *hwcso)
{
   struct psp2sgx_context *ctx = psp2sgx_context(pctx);

   ctx->fs = hwcso;
   psp2sgx_update_draw_slow_flags(ctx);
   ctx->dirty |= PSP2SGX_DIRTY_PROGRAM;
}

/*
 * Bring-up: every compiled variant goes to the GLSL capture directory as
 * <pid>-<n>-<vs|fs>.sgx: the NIR it came from, the secondary attribute map
 * and the code words.  The directory is Mesa's shader capture
 * path (MESA_SHADER_CAPTURE_PATH, on Android also the property
 * debug.mesa.shader.capture.path), or else /data/local/tmp/mesa-shaders
 * while it exists (the device's init creates it).
 */
#define PSP2SGX_DUMP_PATH "/data/local/tmp/mesa-shaders"

static const char *
dump_path(void)
{
   static const char *path;
   static int enabled = -1;

   if (enabled < 0) {
      path = os_get_option_dup("MESA_SHADER_CAPTURE_PATH");
      if (!path || !*path)
         path = PSP2SGX_DUMP_PATH;
      enabled = access(path, W_OK) == 0;
   }
   return enabled ? path : NULL;
}

static unsigned dump_seq;

static bool
dump_variants(void)
{
   return dump_path() != NULL;
}

/* A variant's input before it is compiled, for the host's sgxcc --nir (a
 * program that crashes the compiler still leaves it): "SGXN", the pointer
 * size (nir_serialize writes structs with pointers as they are: only a build
 * of that size reads the blob), the key's size and bytes, the NIR blob's
 * size and bytes */
static void
dump_input(const struct psp2sgx_program *prog, const struct sgx_key *key, unsigned seq)
{
   const uint32_t ptr_size = sizeof(void *), key_size = sizeof(*key), blob_size = prog->nir_size;
   char name[128];
   FILE *f;

   snprintf(name, sizeof(name), "%s/%d-%u-%s.nir", dump_path(), (int)getpid(), seq,
            prog->stage == SGX_STAGE_VERTEX ? "vs" : "fs");
   f = fopen(name, "wb");
   if (!f)
      return;
   fwrite("SGXN", 1, 4, f);
   fwrite(&ptr_size, sizeof(ptr_size), 1, f);
   fwrite(&key_size, sizeof(key_size), 1, f);
   if (key->gxp_mode) {
      fwrite(key, key_size, 1, f);
   } else {
      struct sgx_key tmp;

      memset(&tmp, 0, sizeof(tmp));
      memcpy(&tmp, key, SGX_KEY_SIZE(key));
      fwrite(&tmp, key_size, 1, f);
   }
   fwrite(&blob_size, sizeof(blob_size), 1, f);
   fwrite(prog->nir_blob, 1, prog->nir_size, f);
   fclose(f);
}

/* the geometry or control program a variant takes in, as it came: <pid>-<n>-gs.sgx, -tcs.sgx */
static void
dump_linked(const struct nir_shader *nir, const char *what, unsigned seq)
{
   char name[128];
   FILE *f;

   snprintf(name, sizeof(name), "%s/%d-%u-%s.sgx", dump_path(), (int)getpid(), seq, what);
   f = fopen(name, "w");
   if (!f)
      return;
   nir_print_shader((struct nir_shader *)nir, f);
   fclose(f);
}

static void
dump_variant(const struct psp2sgx_program *prog, const struct nir_shader *nir,
             const struct psp2sgx_variant *v, unsigned seq)
{
   char name[128];
   unsigned i;
   FILE *f;

   snprintf(name, sizeof(name), "%s/%d-%u-%s.sgx", dump_path(), (int)getpid(), seq,
            prog->stage == SGX_STAGE_VERTEX ? "vs" : "fs");
   f = fopen(name, "w");
   if (!f)
      return;
   nir_print_shader((struct nir_shader *)nir, f);
   fprintf(f, "\n%u instructions, %u secondary, %u temps, %u SAs\n%s", v->shader->num_instrs,
           v->shader->num_sec_instrs, v->shader->num_temps, v->shader->num_sa,
           v->shader->disasm ? v->shader->disasm : "");
   for (i = 0; i < v->shader->num_instrs; i++)
      fprintf(f, "  %016llx\n", (unsigned long long)v->shader->code[i]);
   fclose(f);
}

/* ---- the disk shader cache ---- */

/* A compiled variant's flat form: everything the draws and the upload read,
 * without the debug listing. Bump the version when the layout changes. */
#define SHADER_CACHE_VERSION 42

static void
shader_serialize(struct blob *b, const struct sgx_shader *sh)
{
   blob_write_uint32(b, SHADER_CACHE_VERSION);
   blob_write_uint32(b, sh->stage);
   blob_write_uint32(b, sh->num_instrs);
   blob_write_bytes(b, sh->code, sh->num_instrs * sizeof(uint64_t));
   blob_write_uint32(b, sh->num_temps);
   blob_write_uint32(b, sh->pixel_temps);
   blob_write_uint32(b, sh->num_pa);
   blob_write_uint32(b, sh->num_sa);
   for (unsigned i = 0; i < sh->num_sa; i++) {
      blob_write_uint8(b, sh->sa[i].kind);
      blob_write_uint32(b, sh->sa[i].value);
   }
   blob_write_uint32(b, sh->uniform_mem_slots);
   blob_write_uint32(b, sh->num_mem_literals);
   if (sh->num_mem_literals)
      blob_write_bytes(b, sh->mem_literals, sh->num_mem_literals * sizeof(uint32_t));
   blob_write_uint32(b, sh->num_mem_tex);
   for (unsigned i = 0; i < sh->num_mem_tex; i++) {
      blob_write_uint8(b, sh->mem_tex[i].kind);
      blob_write_uint32(b, sh->mem_tex[i].value);
   }
   blob_write_bytes(b, sh->ubo_reach, sizeof(sh->ubo_reach));
   blob_write_uint32(b, sh->ssbo_mask);
   blob_write_uint8(b, sh->reads_target);
   blob_write_uint32(b, sh->image_slot);
   blob_write_uint32(b, sh->num_images);
   blob_write_uint8(b, sh->stores_memory);
   blob_write_uint32(b, sh->scratch_bytes);
   blob_write_uint8(b, sh->atomics);
   blob_write_uint32(b, sh->attribs_read);
   blob_write_bytes(b, sh->attrib_pa, sizeof(sh->attrib_pa));
   blob_write_bytes(b, sh->attrib_words_read, sizeof(sh->attrib_words_read));
   blob_write_uint8(b, sh->reads_vertex_id);
   blob_write_uint8(b, sh->reads_instance_id);
   blob_write_uint8(b, sh->sysval_pa);
   blob_write_uint8(b, sh->loads_indices);
   blob_write_bytes(b, sh->varyings, sizeof(sh->varyings));
   blob_write_uint32(b, sh->num_varyings);
   blob_write_uint32(b, sh->num_varying_words);
   blob_write_uint8(b, sh->writes_psiz);
   blob_write_uint8(b, sh->num_pds_tex);
   blob_write_uint32(b, sh->pds_varying_used_mask);
   if (sh->num_pds_tex)
      blob_write_bytes(b, sh->pds_tex, sh->num_pds_tex * sizeof(sh->pds_tex[0]));
   blob_write_uint32(b, (uint32_t)sh->pds_tex_unit);
   blob_write_uint8(b, sh->pds_tex_coord_read);
   blob_write_uint8(b, sh->pds_tex_f16);
   blob_write_uint8(b, sh->pds_tex_raw);
   blob_write_uint32(b, sh->num_pa_issued);
   blob_write_uint8(b, sh->uses_kill);
   blob_write_uint8(b, sh->writes_depth);
   blob_write_uint8(b, sh->per_instance);
   blob_write_uint32(b, sh->num_sec_instrs);
   if (sh->num_sec_instrs)
      blob_write_bytes(b, sh->sec_code, sh->num_sec_instrs * sizeof(uint64_t));
   blob_write_uint32(b, sh->gxp_sec_regs);
}

static struct sgx_shader *
shader_deserialize(const void *data, size_t size)
{
   struct blob_reader reader;
   struct sgx_shader *sh;

   blob_reader_init(&reader, data, size);
   if (blob_read_uint32(&reader) != SHADER_CACHE_VERSION)
      return NULL;
   sh = CALLOC_STRUCT(sgx_shader);
   if (!sh)
      return NULL;
   sh->stage = blob_read_uint32(&reader);
   sh->num_instrs = blob_read_uint32(&reader);
   if (!sh->num_instrs || sh->num_instrs > (1 << 20))
      goto fail;
   sh->code = malloc(sh->num_instrs * sizeof(uint64_t));
   if (!sh->code)
      goto fail;
   blob_copy_bytes(&reader, sh->code, sh->num_instrs * sizeof(uint64_t));
   sh->num_temps = blob_read_uint32(&reader);
   sh->pixel_temps = blob_read_uint32(&reader);
   sh->num_pa = blob_read_uint32(&reader);
   sh->num_sa = blob_read_uint32(&reader);
   if (sh->num_sa > SGX_MAX_SA)
      goto fail;
   sh->sa = calloc(sh->num_sa, sizeof(struct sgx_sa_word));
   if (sh->num_sa && !sh->sa)
      goto fail;
   for (unsigned i = 0; i < sh->num_sa; i++) {
      sh->sa[i].kind = blob_read_uint8(&reader);
      sh->sa[i].value = blob_read_uint32(&reader);
   }
   sh->uniform_mem_slots = blob_read_uint32(&reader);
   sh->num_mem_literals = blob_read_uint32(&reader);
   if (sh->num_mem_literals > (1 << 20))
      goto fail;
   sh->mem_literals = malloc(sh->num_mem_literals * sizeof(uint32_t));
   if (sh->num_mem_literals && !sh->mem_literals)
      goto fail;
   if (sh->num_mem_literals)
      blob_copy_bytes(&reader, sh->mem_literals, sh->num_mem_literals * sizeof(uint32_t));
   sh->num_mem_tex = blob_read_uint32(&reader);
   if (sh->num_mem_tex > (1 << 16))
      goto fail;
   sh->mem_tex = calloc(sh->num_mem_tex, sizeof(struct sgx_sa_word));
   if (sh->num_mem_tex && !sh->mem_tex)
      goto fail;
   for (unsigned i = 0; i < sh->num_mem_tex; i++) {
      sh->mem_tex[i].kind = blob_read_uint8(&reader);
      sh->mem_tex[i].value = blob_read_uint32(&reader);
   }
   blob_copy_bytes(&reader, sh->ubo_reach, sizeof(sh->ubo_reach));
   sh->ssbo_mask = blob_read_uint32(&reader);
   sh->reads_target = blob_read_uint8(&reader);
   sh->image_slot = blob_read_uint32(&reader);
   sh->num_images = blob_read_uint32(&reader);
   sh->stores_memory = blob_read_uint8(&reader);
   sh->scratch_bytes = blob_read_uint32(&reader);
   sh->atomics = blob_read_uint8(&reader);
   sh->attribs_read = blob_read_uint32(&reader);
   blob_copy_bytes(&reader, sh->attrib_pa, sizeof(sh->attrib_pa));
   blob_copy_bytes(&reader, sh->attrib_words_read, sizeof(sh->attrib_words_read));
   sh->reads_vertex_id = blob_read_uint8(&reader);
   sh->reads_instance_id = blob_read_uint8(&reader);
   sh->sysval_pa = blob_read_uint8(&reader);
   sh->loads_indices = blob_read_uint8(&reader);
   blob_copy_bytes(&reader, sh->varyings, sizeof(sh->varyings));
   sh->num_varyings = blob_read_uint32(&reader);
   sh->num_varying_words = blob_read_uint32(&reader);
   sh->writes_psiz = blob_read_uint8(&reader);
   sh->num_pds_tex = blob_read_uint8(&reader);
   sh->pds_varying_used_mask = blob_read_uint32(&reader);
   if (sh->num_pds_tex > SGX_MAX_FS_PDS_TEX)
      goto fail;
   if (sh->num_pds_tex)
      blob_copy_bytes(&reader, sh->pds_tex, sh->num_pds_tex * sizeof(sh->pds_tex[0]));
   sh->pds_tex_unit = (int)blob_read_uint32(&reader);
   sh->pds_tex_coord_read = blob_read_uint8(&reader);
   sh->pds_tex_f16 = blob_read_uint8(&reader);
   sh->pds_tex_raw = blob_read_uint8(&reader);
   sh->num_pa_issued = blob_read_uint32(&reader);
   sh->uses_kill = blob_read_uint8(&reader);
   sh->writes_depth = blob_read_uint8(&reader);
   sh->per_instance = blob_read_uint8(&reader);
   sh->num_sec_instrs = blob_read_uint32(&reader);
   if (sh->num_sec_instrs > (1 << 16))
      goto fail;
   if (sh->num_sec_instrs) {
      sh->sec_code = malloc(sh->num_sec_instrs * sizeof(uint64_t));
      if (!sh->sec_code)
         goto fail;
      blob_copy_bytes(&reader, sh->sec_code, sh->num_sec_instrs * sizeof(uint64_t));
   }
   sh->gxp_sec_regs = blob_read_uint32(&reader);
   if (reader.overrun || sh->num_varyings > SGX_MAX_VARYINGS)
      goto fail;
   sgx_shader_init_sa_dyn(sh);
   return sh;

fail:
   sgx_shader_free(sh);
   return NULL;
}

/* The cache key: the program's prepared NIR, the merged geometry/control
 * programs' NIR, the variant key (memset-constructed, psp2sgx_draw.c) and
 * whether this is an evaluation program. The driver build id is in the
 * cache's own key blob (disk_cache_compute_key). */
static void
variant_cache_key(struct psp2sgx_context *ctx, struct psp2sgx_program *prog,
                  const struct sgx_key *key, cache_key ckey)
{
   struct blob b;

   blob_init(&b);
   blob_write_bytes(&b, prog->nir_blob, prog->nir_size);
   if (key->stage == SGX_STAGE_VERTEX && key->vs.gs_id && ctx->gs)
      blob_write_bytes(&b, ctx->gs->nir_blob, ctx->gs->nir_size);
   if (key->stage == SGX_STAGE_VERTEX && key->vs.tcs_id && ctx->tcs)
      blob_write_bytes(&b, ctx->tcs->nir_blob, ctx->tcs->nir_size);
   blob_write_bytes(&b, key, SGX_KEY_SIZE(key));
   blob_write_uint8(&b, prog->tes ? 1 : 0);
   disk_cache_compute_key(ctx->screen->disk_cache, b.data, b.size, ckey);
   blob_finish(&b);
}

static __attribute__((noinline)) struct psp2sgx_variant *
psp2sgx_compile_variant(struct psp2sgx_context *ctx, struct psp2sgx_program *prog,
                        const struct sgx_key *key)
{
   struct psp2sgx_screen *screen = ctx->screen;
   struct sgx_compile_options opts = {
      .print_ir = (screen->debug & PSP2SGX_DEBUG_SHADERS) != 0 ||
                  dump_variants(),
   };
   struct psp2sgx_variant *v;
   struct blob_reader reader;
   struct nir_shader *nir;
   const char *error = NULL;
   unsigned i, seq = 0;

   v = CALLOC_STRUCT(psp2sgx_variant);
   if (!v)
      return NULL;
   memcpy(&v->key, key, SGX_KEY_SIZE(key));

   /* the disk shader cache (and optional external VkPipelineCache): a variant
    * compiled in an earlier run skips sgx_compile; its code is still uploaded
    * into the stage's window */
   struct disk_cache *cache = screen->disk_cache;
   cache_key ckey = {0};
   bool cache_ok = cache && !(screen->debug & PSP2SGX_DEBUG_NOCACHE);
   bool ext_cache = ctx->variant_cache_get && ctx->variant_cache_cookie &&
                    !(screen->debug & PSP2SGX_DEBUG_NOCACHE);
   if (ext_cache || cache_ok)
      variant_cache_key(ctx, prog, key, ckey);
   if (ext_cache) {
      size_t size;
      void *release_handle = NULL;
      const void *data = ctx->variant_cache_get(ctx->variant_cache_cookie, ckey,
                                                &size, &release_handle);
      if (data) {
         v->shader = shader_deserialize(data, size);
         if (ctx->variant_cache_release)
            ctx->variant_cache_release(ctx->variant_cache_cookie, release_handle);
         else
            free((void *)data);
      }
   }
   if (!v->shader && cache_ok) {
      size_t size;
      void *data = disk_cache_get(cache, ckey, &size);
      if (data) {
         v->shader = shader_deserialize(data, size);
         free(data);
      }
   }
   if (v->shader)
      goto upload;

   if (dump_variants()) {
      seq = __sync_add_and_fetch(&dump_seq, 1);
      dump_input(prog, key, seq);
   }
   const int64_t compile_start = os_time_get_nano();
   for (;;) {
      if (prog->prepared_blob) {
         blob_reader_init(&reader, prog->prepared_blob, prog->prepared_size);
         nir = nir_deserialize(NULL, sgx_nir_options(), &reader);
      } else {
         blob_reader_init(&reader, prog->nir_blob, prog->nir_size);
         nir = nir_deserialize(NULL, sgx_nir_options(), &reader);
         if (!prog->nir_prepared) {
            sgx_nir_prepare(nir);
            struct blob pblob;
            blob_init(&pblob);
            nir_serialize(&pblob, nir, false);
            if (!pblob.out_of_memory)
               blob_finish_get_buffer(&pblob, &prog->prepared_blob, &prog->prepared_size);
            else
               blob_finish(&pblob);
         }
      }
      if (key->stage == SGX_STAGE_VERTEX && key->vs.gs_id) {
         /* the geometry program this variant runs (sgx_nir_gs.c), bound for the draw */
         assert(ctx->gs && ctx->gs->gs_id == key->vs.gs_id);
         blob_reader_init(&reader, ctx->gs->nir_blob, ctx->gs->nir_size);
         opts.gs = nir_deserialize(NULL, sgx_nir_options(), &reader);
         if (seq)
            dump_linked(opts.gs, "gs", seq);
      }
      if (key->stage == SGX_STAGE_VERTEX && key->vs.tcs_id) {
         /* the control program this variant runs (sgx_nir_tess.c), bound for the draw */
         assert(ctx->tcs && ctx->tcs->tcs_id == key->vs.tcs_id);
         blob_reader_init(&reader, ctx->tcs->nir_blob, ctx->tcs->nir_size);
         opts.tcs = nir_deserialize(NULL, sgx_nir_options(), &reader);
         if (seq)
            dump_linked(opts.tcs, "tcs", seq);
      }
      /* an evaluation program, made the evaluation draw's vertex program */
      if (key->stage == SGX_STAGE_VERTEX && key->vs.tes) {
         error = prog->tes ? sgx_nir_tes_vertex(nir, key) :
                 "an evaluation variant of a program that is not one";
         v->shader = NULL;
         if (!error)
            v->shader = sgx_compile(nir, key, &opts, &error);
      } else {
         v->shader = sgx_compile(nir, key, &opts, &error);
      }
      ralloc_free(opts.gs);
      opts.gs = NULL;
      ralloc_free(opts.tcs);
      opts.tcs = NULL;
      /* secondary hoisting failed: retry on a fresh NIR without it */
      if (!v->shader && opts.sec_hoist_retry && !opts.no_sec_hoist) {
         opts.no_sec_hoist = true;
         opts.sec_hoist_retry = false;
         opts.spill_short = false;
         ralloc_free(nir);
         continue;
      }
      /* registers short: again with quads spilled to scratch */
      if (!v->shader && opts.spill_short && !opts.spill) {
         opts.spill = true;
         opts.spill_short = false;
         ralloc_free(nir);
         continue;
      }
      /* short of secondary attributes for its own literals: again with them kept back */
      if (v->shader || !opts.sa_short || opts.sa_reserve >= SGX_MAX_SA)
         break;
      opts.sa_reserve = (opts.sa_reserve ? opts.sa_reserve : 16) + opts.sa_short;
      ralloc_free(nir);
   }
   if (v->shader && v->shader->scratch_bytes && (ctx->screen->debug & PSP2SGX_DEBUG_SPILL))
      mesa_logi("psp2sgx: %s program spills: %u bytes of scratch an instance, compiled in %lld ms",
                prog->stage == SGX_STAGE_VERTEX ? "vertex" : "fragment", v->shader->scratch_bytes,
                (long long)((os_time_get_nano() - compile_start) / 1000000));
   if (!v->shader) {
      /* the program cannot run: draws with it are dropped */
      mesa_loge("psp2sgx: %s program not supported: %s",
                prog->stage == SGX_STAGE_VERTEX ? "vertex" : "fragment", error);
   } else {
      if (ext_cache || cache_ok) {
         struct blob b;
         blob_init(&b);
         shader_serialize(&b, v->shader);
         if (ext_cache && ctx->variant_cache_put)
            ctx->variant_cache_put(ctx->variant_cache_cookie, ckey, b.data, b.size);
         if (cache_ok)
            disk_cache_put(cache, ckey, b.data, b.size, NULL);
         blob_finish(&b);
      }
      if (dump_variants())
         dump_variant(prog, nir, v, seq);
      if (screen->debug & PSP2SGX_DEBUG_SHADERS) {
         fprintf(screen->debug_out, "psp2sgx: %s variant, %u instructions, %u temps\n%s",
                 prog->stage == SGX_STAGE_VERTEX ? "vertex" : "fragment",
                 v->shader->num_instrs, v->shader->num_temps,
                 v->shader->disasm ? v->shader->disasm : "");
         for (i = 0; i < v->shader->num_instrs; i++)
            fprintf(screen->debug_out, "  %016llx\n",
                    (unsigned long long)v->shader->code[i]);
      }
   }
   ralloc_free(nir);

upload:
   if (v->shader) {
      v->sa_per_draw = false;
      for (i = 0; i < v->shader->num_sa; i++) {
         switch (v->shader->sa[i].kind) {
         case SGX_SA_FIRST_VERTEX:
         case SGX_SA_FIRST_INSTANCE:
         case SGX_SA_XFB:
         case SGX_SA_ATTRIB:
         case SGX_SA_INDEX:
         case SGX_SA_GS_PRIMS:
         case SGX_SA_RT:
            v->sa_per_draw = true;
            break;
         default:
            break;
         }
      }
      v->code_va = psp2sgx_upload_code(screen, prog->stage,
                                       v->shader->code,
                                       v->shader->num_instrs * 8,
                                       v->shader->num_temps, &v->code_bo);
      if (v->code_va && v->shader->sec_code && v->shader->num_sec_instrs > 0) {
         /* BRN31988 PDS DMA fence after PHAS (DDK finalise.c AddFixForBRN31988),
          * aligned to a 256-byte USSE I-cache line so tst+ldad never split across lines. */
         static const uint64_t brn31988[4] = {
            0xf800094000000000ull, 0x48830280a00c0000ull,
            0xe9833084a0000000ull, 0xf920000000000000ull,
         };
         const unsigned n = v->shader->num_sec_instrs;
         uint64_t *buf = malloc((n + 4) * sizeof(uint64_t));

         if (buf) {
            buf[0] = v->shader->sec_code[0];
            memcpy(buf + 1, brn31988, sizeof(brn31988));
            if (n > 1)
               memcpy(buf + 5, v->shader->sec_code + 1, (n - 1) * sizeof(uint64_t));
            v->sec_size = (n + 4) * 8;
            v->sec_va = psp2sgx_upload_code_aligned(screen, prog->stage, buf, v->sec_size, 0,
                                                    256, &v->sec_bo);
            free(buf);
         }
         if (!v->sec_va) {
            psp2sgx_free_code(screen, prog->stage, v->code_va, v->shader->num_instrs * 8);
            v->code_va = 0;
            v->code_bo = NULL;
            v->sec_size = 0;
            v->sec_bo = NULL;
         }
      }
      if (!v->code_va) {
         sgx_shader_free(v->shader);
         v->shader = NULL;
      } else {
         const unsigned stage = prog->stage == SGX_STAGE_FRAGMENT ? 1u : 0u;
         const uint32_t base = stage ? screen->code_fragment_base :
                                       screen->code_vertex_base;

         v->code_doutu0 = pds_doutu0(stage, (v->code_va - base) >> 3,
                                     DIV_ROUND_UP(v->shader->num_temps, 4));
         if (v->sec_va)
            v->sec_doutu0 = pds_doutu0(stage, (v->sec_va - base) >> 3, 0);
         if (prog->stage == SGX_STAGE_FRAGMENT) {
            bool direct_rt = false;
            for (unsigned rt = 0; rt < SGX_MAX_RTS; rt++) {
               if (v->key.fs.rt[rt] != SGX_RT_PBE)
                  direct_rt = true;
            }
            const bool base_depth_only = !direct_rt &&
                                         !v->shader->uses_kill && !v->key.fs.sample_drop &&
                                         !v->shader->writes_depth && !v->shader->stores_memory;
            v->fs_can_depth_only_nocb = base_depth_only;
            v->fs_can_depth_only_cb = base_depth_only && ((v->key.fs.colormask & 0xf) == 0);
            if (v->shader->writes_depth) {
               v->fs_pass_novis = 5;
               v->fs_pass_vis = 5;
            } else if (v->key.fs.blend_enable || v->key.fs.colormask != 0xf ||
                       v->shader->stores_memory || v->shader->reads_target) {
               const uint8_t p = v->shader->uses_kill ? 2 : 1;
               v->fs_pass_novis = p;
               v->fs_pass_vis = p;
            } else {
               v->fs_pass_novis = v->shader->uses_kill ? 4 : 0;
               v->fs_pass_vis = v->shader->uses_kill ? 2 : 0;
            }
            v->fs_uses = (uint8_t)util_bitcount(v->shader->pds_varying_used_mask);
            const unsigned fs_pa = MAX2(v->shader->num_pa, v->shader->num_pa_issued);
            const unsigned fs_sa_regs = MAX2(v->shader->num_sa, v->shader->gxp_sec_regs);
            v->fs_dms_word = psp2sgx_pixel_dms(fs_pa, v->shader->pixel_temps, fs_sa_regs);
         } else {
            v->vs_outselects =
               (4u + v->shader->num_varying_words + (v->shader->writes_psiz ? 1u : 0u)) << 24 |
               OUTSELECTS_WPRESENT | (v->shader->writes_psiz ? OUTSELECTS_SIZE : 0u);
            uint32_t texsize = 0;
            for (unsigned k = 0; k < v->shader->num_varyings; k++)
               texsize |= (v->shader->varyings[k].components == 2 ? 1u : 7u) << (3 * k);
            v->vs_texsize = texsize;
         }
      }
   }
   /* a failed compile is cached too, so it is reported once */
   _mesa_hash_table_insert(prog->variants, &v->key, v);
   STATIC_ASSERT((PSP2SGX_VARIANT_MRU & (PSP2SGX_VARIANT_MRU - 1)) == 0);
   {
      const unsigned slot = prog->last_next++ & (PSP2SGX_VARIANT_MRU - 1);
      prog->last[slot] = v;
      prog->last_mru = (uint8_t)slot;
   }
   return v;
}

struct psp2sgx_variant *
psp2sgx_get_variant(struct psp2sgx_context *ctx, struct psp2sgx_program *prog,
                    const struct sgx_key *key)
{
   struct hash_entry *entry;
   const unsigned mru = prog->last_mru;

   for (unsigned off = 0; off < PSP2SGX_VARIANT_MRU; off++) {
      const unsigned c = (mru + off) & (PSP2SGX_VARIANT_MRU - 1);
      struct psp2sgx_variant *v = prog->last[c];

      if (v && key_equal(&v->key, key)) {
         prog->last_mru = (uint8_t)c;
         return v;
      }
   }
   entry = _mesa_hash_table_search(prog->variants, key);
   if (entry) {
      struct psp2sgx_variant *v = entry->data;
      const unsigned slot = prog->last_next++ & (PSP2SGX_VARIANT_MRU - 1);

      prog->last[slot] = v;
      prog->last_mru = (uint8_t)slot;
      return v;
   }
   return psp2sgx_compile_variant(ctx, prog, key);
}

static bool
fs_may_have_uv_split(nir_shader *fs)
{
   bool has_vec4_in = false;
   bool has_2d_tex = false;

   if (fs->info.separate_shader)
      return false;
   nir_foreach_shader_in_variable(in, fs) {
      if (in->data.location >= VARYING_SLOT_VAR0 &&
          in->data.location_frac == 0 &&
          in->data.interpolation != INTERP_MODE_FLAT &&
          glsl_type_is_vector(in->type) &&
          glsl_get_vector_elements(in->type) == 4 &&
          glsl_get_base_type(in->type) == GLSL_TYPE_FLOAT) {
         has_vec4_in = true;
         break;
      }
   }
   if (!has_vec4_in)
      return false;
   nir_function_impl *impl = nir_shader_get_entrypoint(fs);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_tex)
            continue;
         nir_tex_instr *tex = nir_instr_as_tex(instr);
         if ((tex->op == nir_texop_tex || tex->op == nir_texop_txl) &&
             (tex->sampler_dim == GLSL_SAMPLER_DIM_2D ||
              tex->sampler_dim == GLSL_SAMPLER_DIM_EXTERNAL) &&
             !tex->is_array && !tex->is_shadow) {
            has_2d_tex = true;
            break;
         }
      }
      if (has_2d_tex)
         break;
   }
   return has_2d_tex;
}

static void
cache_prepared_nir(struct psp2sgx_program *prog, nir_shader *nir)
{
   struct blob pblob;

   blob_init(&pblob);
   nir_serialize(&pblob, nir, false);
   if (!pblob.out_of_memory)
      blob_finish_get_buffer(&pblob, &prog->prepared_blob, &prog->prepared_size);
   else
      blob_finish(&pblob);
}

/* Split smooth vec4 varyings whose .zw lanes directly feed a 2D texture lookup
 * into two vec2 varyings so PdsTexInput() can issue both via PDS DOUTT (GLES3
 * equivalent of sgxv_pipeline.c split_packed_uv_varyings, operating on lowered
 * load_input / store_output NIR). */
static void
psp2sgx_link_shader(struct pipe_context *pctx, void **handles)
{
   struct psp2sgx_program *vs_prog = handles[MESA_SHADER_VERTEX];
   struct psp2sgx_program *fs_prog = handles[MESA_SHADER_FRAGMENT];

   if (!vs_prog || !fs_prog ||
       handles[MESA_SHADER_GEOMETRY] ||
       handles[MESA_SHADER_TESS_CTRL] ||
       handles[MESA_SHADER_TESS_EVAL])
      return;
   if (vs_prog->xfb_buffers || !fs_prog->tex_units ||
       !vs_prog->nir_blob || !fs_prog->nir_blob)
      return;
   if (vs_prog->linked || fs_prog->linked)
      return;
   if (_mesa_hash_table_num_entries(vs_prog->variants) != 0 ||
       _mesa_hash_table_num_entries(fs_prog->variants) != 0)
      return;

   struct blob_reader reader;
   const bool fs_from_prepared = fs_prog->prepared_blob != NULL;
   if (fs_from_prepared)
      blob_reader_init(&reader, fs_prog->prepared_blob, fs_prog->prepared_size);
   else
      blob_reader_init(&reader, fs_prog->nir_blob, fs_prog->nir_size);
   nir_shader *fs = nir_deserialize(NULL, sgx_nir_options(), &reader);
   if (!fs)
      return;
   if (fs->info.separate_shader) {
      ralloc_free(fs);
      return;
   }
   /* On warm metadata-cache hits, nir_blob holds raw unlowered NIR (derefs)
    * while prepared_blob is NULL; prepare candidates deterministically so
    * cold and warm runs split identically and compute matching cache keys. */
   if (!fs_from_prepared && !fs_prog->nir_prepared) {
      if (!fs_may_have_uv_split(fs)) {
         ralloc_free(fs);
         return;
      }
      sgx_nir_prepare(fs);
      cache_prepared_nir(fs_prog, fs);
   }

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
   if (num_tc_vars >= 8) {
      ralloc_free(fs);
      return;
   }

   nir_variable *cands[8];
   unsigned ncands = 0;
   nir_function_impl *fs_impl = nir_shader_get_entrypoint(fs);
   nir_foreach_block(block, fs_impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_tex)
            continue;
         nir_tex_instr *tex = nir_instr_as_tex(instr);
         if ((tex->op != nir_texop_tex && tex->op != nir_texop_txl) ||
             (tex->sampler_dim != GLSL_SAMPLER_DIM_2D &&
              tex->sampler_dim != GLSL_SAMPLER_DIM_EXTERNAL) ||
             tex->is_array || tex->is_shadow)
            continue;
         int ci = nir_tex_instr_src_index(tex, nir_tex_src_coord);
         if (ci < 0)
            continue;
         nir_instr *p = nir_def_instr(tex->src[ci].src.ssa);
         nir_intrinsic_instr *li = NULL;
         if (p->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *in = nir_instr_as_intrinsic(p);
            if (in->intrinsic == nir_intrinsic_load_input &&
                nir_intrinsic_component(in) == 2 && in->num_components == 2 &&
                nir_src_is_const(in->src[0]) && nir_src_as_uint(in->src[0]) == 0)
               li = in;
         } else if (p->type == nir_instr_type_alu) {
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
            if (from && nir_def_instr(from)->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *in = nir_instr_as_intrinsic(nir_def_instr(from));
               if (in->intrinsic == nir_intrinsic_load_input &&
                   nir_intrinsic_component(in) == 0 && in->num_components == 4 &&
                   nir_src_is_const(in->src[0]) && nir_src_as_uint(in->src[0]) == 0)
                  li = in;
            }
         }
         if (!li)
            continue;
         const unsigned base = nir_intrinsic_base(li);
         nir_variable *var = NULL;
         nir_foreach_shader_in_variable(v, fs) {
            if (v->data.driver_location == base) {
               var = v;
               break;
            }
         }
         if (!var || var->data.location < VARYING_SLOT_VAR0 ||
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
   if (!ncands) {
      ralloc_free(fs);
      return;
   }

   const bool vs_from_prepared = vs_prog->prepared_blob != NULL;
   if (vs_from_prepared)
      blob_reader_init(&reader, vs_prog->prepared_blob, vs_prog->prepared_size);
   else
      blob_reader_init(&reader, vs_prog->nir_blob, vs_prog->nir_size);
   nir_shader *vs = nir_deserialize(NULL, sgx_nir_options(), &reader);
   if (!vs || vs->xfb_info || vs->info.separate_shader) {
      ralloc_free(vs);
      ralloc_free(fs);
      return;
   }
   if (!vs_from_prepared && !vs_prog->nir_prepared) {
      sgx_nir_prepare(vs);
      cache_prepared_nir(vs_prog, vs);
   }

   nir_function_impl *vs_impl = nir_shader_get_entrypoint(vs);
   bool changed = false;

   for (unsigned k = 0; k < ncands && num_tc_vars < 8; k++) {
      nir_variable *in = cands[k];
      nir_variable *out = NULL;
      nir_foreach_shader_out_variable(o, vs) {
         if (o->data.location == in->data.location && o->data.location_frac == 0) {
            out = o;
            break;
         }
      }
      if (!out || !glsl_type_is_vector(out->type) ||
          glsl_get_vector_elements(out->type) != 4 ||
          glsl_get_base_type(out->type) != GLSL_TYPE_FLOAT)
         continue;

      /* Verify all accesses in FS and VS are direct const-offset 32-bit load_input / store_output. */
      bool safe = true;
      nir_foreach_block(block, fs_impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *ii = nir_instr_as_intrinsic(instr);
            if (ii->intrinsic == nir_intrinsic_load_interpolated_input &&
                nir_intrinsic_base(ii) == in->data.driver_location) {
               safe = false;
               break;
            }
            if (ii->intrinsic == nir_intrinsic_load_input &&
                nir_intrinsic_base(ii) == in->data.driver_location) {
               if (!nir_src_is_const(ii->src[0]) || nir_src_as_uint(ii->src[0]) != 0 ||
                   ii->def.bit_size != 32) {
                  safe = false;
                  break;
               }
            }
         }
         if (!safe)
            break;
      }
      if (safe) {
         nir_foreach_block(block, vs_impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *ii = nir_instr_as_intrinsic(instr);
               if (ii->intrinsic == nir_intrinsic_load_output &&
                   nir_intrinsic_base(ii) == out->data.driver_location) {
                  safe = false;
                  break;
               }
               if (ii->intrinsic == nir_intrinsic_store_output &&
                   nir_intrinsic_base(ii) == out->data.driver_location) {
                  if (!nir_src_is_const(ii->src[1]) || nir_src_as_uint(ii->src[1]) != 0 ||
                      ii->src[0].ssa->bit_size != 32) {
                     safe = false;
                     break;
                  }
               }
            }
            if (!safe)
               break;
         }
      }
      if (!safe)
         continue;

      uint32_t both_mask = used_var_mask;
      nir_foreach_shader_out_variable(o, vs) {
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
      const unsigned old_fs_drv = in->data.driver_location;
      const unsigned old_vs_drv = out->data.driver_location;
      const unsigned new_fs_drv = fs->num_inputs++;
      const unsigned new_vs_drv = vs->num_outputs++;

      nir_variable *in_zw = nir_variable_clone(in, fs);
      in_zw->type = vec2_type;
      in_zw->data.location = new_loc;
      in_zw->data.location_frac = 0;
      in_zw->data.driver_location = new_fs_drv;
      nir_shader_add_variable(fs, in_zw);
      in->type = vec2_type;
      fs->info.inputs_read |= BITFIELD64_BIT(new_loc);

      nir_builder fb = nir_builder_create(fs_impl);
      nir_foreach_block(block, fs_impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *li = nir_instr_as_intrinsic(instr);
            if (li->intrinsic != nir_intrinsic_load_input ||
                nir_intrinsic_base(li) != old_fs_drv)
               continue;
            const unsigned comp = nir_intrinsic_component(li);
            const unsigned ncomp = li->num_components;
            if (comp >= 2) {
               nir_intrinsic_set_base(li, new_fs_drv);
               nir_intrinsic_set_component(li, comp - 2);
               nir_io_semantics sem = nir_intrinsic_io_semantics(li);
               sem.location = new_loc;
               nir_intrinsic_set_io_semantics(li, sem);
            } else if (comp + ncomp > 2) {
               fb.cursor = nir_before_instr(instr);
               const unsigned lo_n = 2 - comp;
               const unsigned hi_n = comp + ncomp - 2;
               nir_io_semantics sem_lo = nir_intrinsic_io_semantics(li);
               nir_io_semantics sem_hi = sem_lo;
               sem_hi.location = new_loc;
               nir_def *lo = nir_load_input(&fb, lo_n, 32, nir_imm_int(&fb, 0),
                                            .base = old_fs_drv, .component = comp,
                                            .dest_type = nir_intrinsic_dest_type(li),
                                            .io_semantics = sem_lo);
               nir_def *hi = nir_load_input(&fb, hi_n, 32, nir_imm_int(&fb, 0),
                                            .base = new_fs_drv, .component = 0,
                                            .dest_type = nir_intrinsic_dest_type(li),
                                            .io_semantics = sem_hi);
               nir_def *ch[4];
               for (unsigned c = 0; c < lo_n; c++)
                  ch[c] = nir_channel(&fb, lo, c);
               for (unsigned c = 0; c < hi_n; c++)
                  ch[lo_n + c] = nir_channel(&fb, hi, c);
               nir_def *comb = nir_vec(&fb, ch, ncomp);
               nir_def_rewrite_uses(&li->def, comb);
               nir_instr_remove(instr);
            }
         }
      }

      nir_variable *out_zw = nir_variable_clone(out, vs);
      out_zw->type = vec2_type;
      out_zw->data.location = new_loc;
      out_zw->data.location_frac = 0;
      out_zw->data.driver_location = new_vs_drv;
      nir_shader_add_variable(vs, out_zw);
      out->type = vec2_type;
      vs->info.outputs_written |= BITFIELD64_BIT(new_loc);

      nir_builder vb = nir_builder_create(vs_impl);
      nir_foreach_block(block, vs_impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *si = nir_instr_as_intrinsic(instr);
            if (si->intrinsic != nir_intrinsic_store_output ||
                nir_intrinsic_base(si) != old_vs_drv)
               continue;
            const unsigned comp = nir_intrinsic_component(si);
            const unsigned wmask = nir_intrinsic_write_mask(si);
            const unsigned full_mask = wmask << comp;
            nir_def *val = si->src[0].ssa;
            nir_io_semantics sem_lo = nir_intrinsic_io_semantics(si);
            nir_io_semantics sem_hi = sem_lo;
            sem_hi.location = new_loc;
            vb.cursor = nir_before_instr(instr);

            if (full_mask & 0x3u) {
               const unsigned lo_mask = full_mask & 0x3u;
               const unsigned lo_comp = (lo_mask & 1u) ? 0u : 1u;
               const unsigned lo_wmask = lo_mask >> lo_comp;
               const unsigned src_shift = lo_comp - comp;
               nir_def *lo_val = (lo_wmask == 3u)
                                    ? nir_channels(&vb, val, 0x3u << src_shift)
                                    : nir_channel(&vb, val, src_shift);
               nir_store_output(&vb, lo_val, nir_imm_int(&vb, 0),
                                .base = old_vs_drv, .component = lo_comp,
                                .write_mask = lo_wmask,
                                .src_type = nir_intrinsic_src_type(si),
                                .io_semantics = sem_lo);
            }
            if (full_mask & 0xcu) {
               const unsigned hi_mask = (full_mask >> 2) & 0x3u;
               const unsigned hi_comp = (hi_mask & 1u) ? 0u : 1u;
               const unsigned hi_wmask = hi_mask >> hi_comp;
               const unsigned src_shift = (2u + hi_comp) - comp;
               nir_def *hi_val = (hi_wmask == 3u)
                                    ? nir_channels(&vb, val, 0x3u << src_shift)
                                    : nir_channel(&vb, val, src_shift);
               nir_store_output(&vb, hi_val, nir_imm_int(&vb, 0),
                                .base = new_vs_drv, .component = hi_comp,
                                .write_mask = hi_wmask,
                                .src_type = nir_intrinsic_src_type(si),
                                .io_semantics = sem_hi);
            }
            nir_instr_remove(instr);
         }
      }

      used_var_mask |= 1u << (unsigned)free_idx;
      num_tc_vars++;
      changed = true;
   }

   if (changed) {
      vs_prog->linked = fs_prog->linked = true;
      nir_opt_copy_prop(fs);
      nir_opt_algebraic(fs);
      nir_opt_dce(fs);
      nir_opt_dce(vs);

      struct blob bf, bv;
      blob_init(&bf);
      blob_init(&bv);
      nir_serialize(&bf, fs, true);
      nir_serialize(&bv, vs, true);
      if (!bf.out_of_memory && !bv.out_of_memory) {
         free(fs_prog->nir_blob);
         blob_finish_get_buffer(&bf, &fs_prog->nir_blob, &fs_prog->nir_size);
         free(fs_prog->prepared_blob);
         fs_prog->prepared_blob = NULL;
         fs_prog->prepared_size = 0;
         fs_prog->nir_prepared = true;

         free(vs_prog->nir_blob);
         blob_finish_get_buffer(&bv, &vs_prog->nir_blob, &vs_prog->nir_size);
         free(vs_prog->prepared_blob);
         vs_prog->prepared_blob = NULL;
         vs_prog->prepared_size = 0;
         vs_prog->nir_prepared = true;
      } else {
         blob_finish(&bf);
         blob_finish(&bv);
      }
   }

   ralloc_free(vs);
   ralloc_free(fs);
}

void
psp2sgx_program_init(struct pipe_context *pctx)
{
   pctx->create_vs_state = create_vs_state;
   pctx->create_fs_state = create_fs_state;
   pctx->bind_vs_state = bind_vs_state;
   pctx->bind_fs_state = bind_fs_state;
   pctx->delete_vs_state = delete_program;
   pctx->delete_fs_state = delete_program;
   pctx->link_shader = psp2sgx_link_shader;
   pctx->create_gs_state = create_gs_state;
   pctx->bind_gs_state = bind_gs_state;
   pctx->delete_gs_state = delete_program;
   pctx->create_tcs_state = create_tcs_state;
   pctx->bind_tcs_state = bind_tcs_state;
   pctx->delete_tcs_state = delete_program;
   pctx->create_tes_state = create_tes_state;
   pctx->bind_tes_state = bind_tes_state;
   pctx->delete_tes_state = delete_program;
}
