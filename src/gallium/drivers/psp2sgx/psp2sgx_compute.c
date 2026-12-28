/*
 * Copyright © 2026 Willi Ye
 * SPDX-License-Identifier: MIT
 *
 * Compute (ES 3.1). The core has no compute data master, so a compute program
 * is compiled as a vertex program (sgx_nir_compute_to_vertex) and a dispatch is
 * a render of its own: an instanced draw of points into a framebuffer without
 * attachments, each vertex an invocation (its local index) and each instance a
 * work group, every vertex placed where nothing is drawn (sgx_key vs.compute).
 * Its storage blocks are loads and stores in the program (SGX_SA_SSBO), and so
 * are its images, described by uniforms after the dispatch's (sgx_nir.c).
 */

#include <string.h>

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "pipe/p_state.h"
#include "tgsi/tgsi_text.h"
#include "tgsi/tgsi_parse.h"
#include "util/log.h"
#include "util/u_framebuffer.h"
#include "util/u_inlines.h"
#include "util/u_math.h"
#include "util/u_memory.h"
#include "psp2sgx_context.h"
#include "psp2sgx_job.h"
#include "psp2sgx_resource.h"
#include "sgx_compiler.h"

/* the variants a program keeps: one a new uniform value makes past them takes the oldest's
 * place */
#define MAX_VARIANTS 8

static void
variant_free(struct pipe_context *pctx, struct psp2sgx_compute_variant *v)
{
   for (unsigned p = 0; p < v->phases; p++)
      if (v->prog[p])
         pctx->delete_vs_state(pctx, v->prog[p]);
   FREE(v->prog);
   FREE(v);
}

/*
 * The programs of `s` (taken) for the units in `faces` bound to one face of a twiddled
 * cube, the uniform words the control flow around its barriers reads (cs->spec) at
 * `values`: unrolled, split at the barriers, each phase a vertex program
 */
static struct psp2sgx_compute_variant *
compute_variant(struct pipe_context *pctx, struct psp2sgx_compute *cs, nir_shader *s,
                unsigned faces, const uint32_t *values, bool indirect)
{
   struct psp2sgx_compute_variant *v = CALLOC_STRUCT(psp2sgx_compute_variant);
   nir_shader **phases = MALLOC(SGX_MAX_PHASES * sizeof(*phases));
   bool ok;

   if (!v || !phases) {
      ralloc_free(s);
      FREE(phases);
      FREE(v);
      return NULL;
   }
   v->faces = faces;
   v->indirect = indirect;
   if (cs->num_spec)
      memcpy(v->values, values, cs->num_spec * sizeof(*values));
   if (cs->nested)
      sgx_nir_specialize(s, cs->spec, values, cs->num_spec);
   v->phases = sgx_nir_compute_phases(s, cs->mem_slot, phases, SGX_MAX_PHASES, &v->spill_words);
   v->prog = CALLOC(v->phases, sizeof(*v->prog));
   ok = v->prog != NULL;
   for (unsigned p = 0; p < v->phases; p++) {
      struct pipe_shader_state state = { 0 };

      if (!ok) {
         ralloc_free(phases[p]);
         continue;
      }
      if (v->spill_words || cs->shared_size)
         phases[p]->num_uniforms = MAX2(phases[p]->num_uniforms, cs->mem_slot + 1);
      sgx_nir_compute_to_vertex(phases[p], cs->slot, faces, indirect);
      state.type = PIPE_SHADER_IR_NIR;
      state.ir.nir = phases[p];
      v->prog[p] = pctx->create_vs_state(pctx, &state);
      ok = v->prog[p] != NULL;
      if (ok)
         v->prog[p]->compute = true;
   }
   FREE(phases);
   if (!ok) {
      if (v->prog)
         variant_free(pctx, v);
      else
         FREE(v);
      return NULL;
   }
   return v;
}

static void *
create_compute_state(struct pipe_context *pctx, const struct pipe_compute_state *cso)
{
   struct psp2sgx_compute *cs = CALLOC_STRUCT(psp2sgx_compute);
   nir_shader *nir = (nir_shader *)cso->prog;
   int spec;

   if (!cs)
      return NULL;
   assert(cso->ir_type == PIPE_SHADER_IR_NIR);
   for (unsigned i = 0; i < 3; i++)
      cs->block[i] = nir->info.workgroup_size[i];
   cs->slot = nir->num_uniforms;
   cs->images = MIN2(nir->info.num_images, SGX_MAX_IMAGES);
   cs->mem_slot = cs->slot + 1 + 2 * cs->images;
   cs->shared_size = nir->info.shared_size;
   cs->flat_images = sgx_nir_flat_images(nir);
   spec = sgx_nir_barrier_uniforms(nir, cs->spec, SGX_MAX_SPEC);
   if (spec == -2) {
      mesa_loge("psp2sgx: a compute program's barrier() under control flow that reads more "
                "than uniforms and constants is not supported");
      ralloc_free(nir);
      FREE(cs);
      return NULL;
   }
   cs->nested = spec >= 0;
   cs->num_spec = MAX2(spec, 0);
   /* kept for the variants a dispatch makes (what it binds, an indirect one); the one a
    * direct dispatch with nothing such bound takes is made now */
   cs->src = nir;
   if (cs->flat_images || cs->num_spec)
      return cs;
   cs->variants = compute_variant(pctx, cs, nir_shader_clone(NULL, nir), 0, NULL, false);
   if (!cs->variants) {
      ralloc_free(cs->src);
      FREE(cs);
      return NULL;
   }
   cs->num_variants = 1;
   return cs;
}

static void
bind_compute_state(struct pipe_context *pctx, void *cso)
{
   psp2sgx_context(pctx)->cs = cso;
}

static void
delete_compute_state(struct pipe_context *pctx, void *cso)
{
   struct psp2sgx_compute *cs = cso;

   while (cs->variants) {
      struct psp2sgx_compute_variant *v = cs->variants;

      cs->variants = v->next;
      variant_free(pctx, v);
   }
   ralloc_free(cs->src);
   FREE(cs);
}

static void
set_shader_buffers(struct pipe_context *pctx, mesa_shader_stage shader, unsigned start,
                   unsigned count, const struct pipe_shader_buffer *buffers,
                   unsigned writable_bitmask)
{
   struct psp2sgx_context *ctx = psp2sgx_context(pctx);
   const unsigned s = psp2sgx_stage_slot(shader);

   /* fragment and compute programs' (ES 3.2 asks both), and the other stages' reads
    * (Vulkan's; GL reports none for them) */
   for (unsigned i = 0; i < count && start + i < SGX_MAX_SSBOS; i++) {
      struct pipe_shader_buffer *sb = &ctx->ssbo[s][start + i];

      if (buffers && buffers[i].buffer) {
         pipe_resource_reference(&sb->buffer, buffers[i].buffer);
         sb->buffer_offset = buffers[i].buffer_offset;
         sb->buffer_size = buffers[i].buffer_size;
      } else {
         pipe_resource_reference(&sb->buffer, NULL);
         sb->buffer_offset = sb->buffer_size = 0;
      }
   }
   if (s < 2)
      ctx->dirty_sa_other[s] = true;
}

static void
set_shader_images(struct pipe_context *pctx, mesa_shader_stage shader, unsigned start,
                  unsigned count, unsigned unbind_trailing, const struct pipe_image_view *images)
{
   struct psp2sgx_context *ctx = psp2sgx_context(pctx);
   const unsigned s = psp2sgx_stage_slot(shader);

   /* every stage's (ES 3.2 asks fragment and compute programs'; Vulkan's vertex pipeline
    * stores) */
   for (unsigned i = 0; i < count + unbind_trailing && start + i < SGX_MAX_IMAGES; i++) {
      struct pipe_image_view *v = &ctx->images[s][start + i];

      if (images && i < count && images[i].resource) {
         pipe_resource_reference(&v->resource, images[i].resource);
         v->format = images[i].format;
         v->access = images[i].access;
         v->shader_access = images[i].shader_access;
         v->u = images[i].u;
      } else {
         pipe_resource_reference(&v->resource, NULL);
         memset(v, 0, sizeof(*v));
      }
   }
   if (s < 2) {
      ctx->dirty_sa_other[s] = true;
      if (s == 1)
         psp2sgx_inval_fs_vcache(ctx);
   }
}

/*
 * Image unit i's two vec4 uniforms (sgx_nir.c image_instr): its level's first layer, row
 * stride, layer stride, plane offset | twiddled; width, height, layers, its buffer's end.
 * An empty unit or a buffer's is all zeros: every texel outside.
 */
void
psp2sgx_image_uniforms(const struct pipe_image_view *v, uint32_t *u)
{
   struct psp2sgx_resource *rsc;
   unsigned level;

   memset(u, 0, 8 * sizeof(*u));
   if (!v->resource)
      return;
   if (v->resource->target == PIPE_BUFFER) {
      /* one row of size / cpp texels; 16-byte texels in one piece (their second half 8
       * bytes on, where a texture's second plane would be) */
      rsc = psp2sgx_resource(v->resource);
      u[0] = rsc->bo->gpu_va + v->u.buf.offset;
      u[3] = 8;
      u[4] = v->u.buf.size / util_format_get_blocksize(v->format);
      u[5] = u[6] = 1;
      u[7] = rsc->bo->gpu_va + rsc->bo->size;
      return;
   }
   rsc = psp2sgx_resource(v->resource);
   level = v->u.tex.level;
   u[0] = psp2sgx_resource_address(rsc, level, v->u.tex.first_layer);
   u[1] = rsc->stride[level];
   u[2] = rsc->slice_size[level];
   u[3] = (rsc->planes == 2 ? rsc->plane_size : 0) | (rsc->twiddled ? 1u : 0);
   u[4] = u_minify(v->resource->width0, level);
   u[5] = u_minify(v->resource->height0, level);
   u[6] = v->u.tex.last_layer - v->u.tex.first_layer + 1;
   u[7] = rsc->bo->gpu_va + rsc->bo->size;
}

/* Every dispatch's job ends with the dispatch, and jobs run in order: what a
 * dispatch stored is in memory before anything after it reads it. A draw's
 * fragment writes are in memory once its job is: a job holding any is submitted */
static void
memory_barrier(struct pipe_context *pctx, unsigned flags)
{
   struct psp2sgx_context *ctx = psp2sgx_context(pctx);

   if (ctx->job && ctx->job->stores)
      psp2sgx_flush(ctx, NULL);
}

/* glBlendBarrier: framebuffer reads are in primitive order already (a translucent pass,
 * caps fbfetch_coherent). glTextureBarrier's sampler barrier: the render's targets are
 * written when its job is, so the job is submitted before a draw samples them */
static void
texture_barrier(struct pipe_context *pctx, unsigned flags)
{
   struct psp2sgx_context *ctx = psp2sgx_context(pctx);

   if (flags & PIPE_TEXTURE_BARRIER_SAMPLER)
      psp2sgx_flush(ctx, NULL);
}

/* The state a dispatch's draws use in place of the application's, made at
 * the first dispatch: no colour written, no depth, nothing rasterized, no
 * vertex attribute */
bool
psp2sgx_dispatch_statics(struct psp2sgx_context *ctx)
{
   struct pipe_context *pctx = &ctx->base;

   if (!ctx->cs_fs) {
      static const char text[] = "FRAG\nEND\n";
      struct tgsi_token tokens[32];
      struct pipe_shader_state fs = { 0 };
      struct pipe_rasterizer_state rast = { 0 };
      struct pipe_blend_state blend = { 0 };
      struct pipe_depth_stencil_alpha_state zsa = { 0 };

      if (!tgsi_text_translate(text, tokens, ARRAY_SIZE(tokens)))
         return false;
      pipe_shader_state_from_tgsi(&fs, tokens);
      ctx->cs_fs = pctx->create_fs_state(pctx, &fs);
      rast.half_pixel_center = 1;
      rast.depth_clip_near = rast.depth_clip_far = 1;
      rast.point_size = 1.0f;
      rast.line_width = 1.0f;
      ctx->cs_rast = pctx->create_rasterizer_state(pctx, &rast);
      ctx->cs_blend = pctx->create_blend_state(pctx, &blend);
      ctx->cs_zsa = pctx->create_depth_stencil_alpha_state(pctx, &zsa);
      ctx->cs_vtx = pctx->create_vertex_elements_state(pctx, 0, NULL);
   }
   return ctx->cs_fs && ctx->cs_rast && ctx->cs_blend && ctx->cs_zsa && ctx->cs_vtx;
}

#define SWAP_ARRAY(a, b) do {                  \
   char t_[sizeof(a)];                         \
   memcpy(t_, &(a), sizeof(a));                \
   memcpy(&(a), &(b), sizeof(a));              \
   memcpy(&(b), t_, sizeof(a));                \
} while (0)

/* The compute stage's samplers, views and uniforms into the vertex stage's
 * places and back (the draw path reads stage 0) */
static void
swap_stages(struct psp2sgx_context *ctx)
{
   SWAP_ARRAY(ctx->samplers[0], ctx->samplers[PSP2SGX_STAGE_COMPUTE]);
   SWAP_ARRAY(ctx->num_samplers[0], ctx->num_samplers[PSP2SGX_STAGE_COMPUTE]);
   SWAP_ARRAY(ctx->views[0], ctx->views[PSP2SGX_STAGE_COMPUTE]);
   SWAP_ARRAY(ctx->num_views[0], ctx->num_views[PSP2SGX_STAGE_COMPUTE]);
   SWAP_ARRAY(ctx->constbuf[0], ctx->constbuf[PSP2SGX_STAGE_COMPUTE]);
   SWAP_ARRAY(ctx->ssbo[0], ctx->ssbo[PSP2SGX_STAGE_COMPUTE]);
   ctx->dirty |= PSP2SGX_DIRTY_TEXTURES | PSP2SGX_DIRTY_CONSTANTS;
}

/* an indirect dispatch's draws: as many groups as they hold run (each draw 65536 groups,
 * fewer for groups of over 64 invocations) */
#define INDIRECT_DRAWS 4
/* the bytes of spill and of shared memory a draw's groups may take */
#define DRAW_MEMORY (4u << 20)

static bool dispatch_prep(struct psp2sgx_context *ctx, const struct pipe_grid_info *info,
                          unsigned local, unsigned per_draw, unsigned groups);

/*
 * A dispatch: the render the application was building is flushed, then the
 * groups go as instanced draws of the work group's invocations, as many
 * groups a draw as the index list counts (65536 instances, 2^22 vertices),
 * the first group of each in the vec4 uniform after the program's own (with
 * the group counts), into a 16x16 framebuffer without attachments, a job of
 * their own.
 */
static void
launch_grid(struct pipe_context *pctx, const struct pipe_grid_info *info)
{
   struct psp2sgx_context *ctx = psp2sgx_context(pctx);
   struct psp2sgx_compute *cs = ctx->cs;
   struct pipe_framebuffer_state saved_fb = { 0 }, fb = { 0 };
   struct psp2sgx_program *saved_vs = ctx->vs, *saved_fs = ctx->fs;
   struct psp2sgx_rasterizer_state *saved_rast = ctx->rasterizer;
   struct pipe_blend_state *saved_blend = ctx->blend;
   struct pipe_depth_stencil_alpha_state *saved_zsa = ctx->zsa;
   struct psp2sgx_vertex_elements *saved_vtx = ctx->vtx;
   const struct pipe_viewport_state saved_vp = ctx->viewport;
   /* the 16x16 framebuffer's: the draw's clip rectangle comes from the viewport, and the
    * application's (zero in a program that never drew) dropped every dispatch (ga6, ga7) */
   const struct pipe_viewport_state vp = {
      .scale = { 8.0f, 8.0f, 0.5f },
      .translate = { 8.0f, 8.0f, 0.5f },
      .swizzle_x = PIPE_VIEWPORT_SWIZZLE_POSITIVE_X,
      .swizzle_y = PIPE_VIEWPORT_SWIZZLE_POSITIVE_Y,
      .swizzle_z = PIPE_VIEWPORT_SWIZZLE_POSITIVE_Z,
      .swizzle_w = PIPE_VIEWPORT_SWIZZLE_POSITIVE_W,
   };
   const unsigned saved_so = ctx->num_so_targets;
   struct psp2sgx_constbuf cb0;
   const unsigned local = info->block[0] * info->block[1] * info->block[2];
   const bool indirect = info->indirect != NULL;
   const bool was_dispatching = ctx->dispatching;
   unsigned groups = indirect ? 0 : info->grid[0] * info->grid[1] * info->grid[2];
   struct psp2sgx_bo *mem[2] = { NULL, NULL };
   struct psp2sgx_compute_variant *v, **link;
   uint32_t values[SGX_MAX_SPEC];
   unsigned per_draw, words, faces = 0;
   uint32_t *uniforms;

   if (ctx->screen->debug & PSP2SGX_DEBUG_JOBS)
      fprintf(ctx->screen->debug_out, "psp2sgx: dispatch %ux%ux%u of %u, program %p%s\n",
              info->grid[0], info->grid[1], info->grid[2], local, (void *)cs,
              info->indirect ? ", indirect" : "");
   if (!cs || !local || (!indirect && !groups))
      return;
   assert(info->block[0] == cs->block[0] && info->block[1] == cs->block[1] &&
          info->block[2] == cs->block[2]);
   if (!psp2sgx_dispatch_statics(ctx))
      return;
   /* a face of a twiddled cube bound for a program's 2D image: Morton order (a variant) */
   u_foreach_bit(i, cs->flat_images)
      if (i < cs->images && ctx->images[PSP2SGX_STAGE_COMPUTE][i].resource &&
          ctx->images[PSP2SGX_STAGE_COMPUTE][i].resource->target != PIPE_BUFFER &&
          psp2sgx_resource(ctx->images[PSP2SGX_STAGE_COMPUTE][i].resource)->twiddled)
         faces |= 1u << i;
   per_draw = MIN2(65536u, 0x3fffffu / local);
   if (!per_draw) {
      mesa_loge_once("psp2sgx: a work group of %u invocations: dispatch dropped", local);
      return;
   }

   /* the program's uniforms with the dispatch's vec4 after them */
   cb0 = ctx->constbuf[PSP2SGX_STAGE_COMPUTE][0];
   words = MAX2(cb0.size / 4, (cs->mem_slot + 1) * 4);
   uniforms = CALLOC(words, 4);
   if (!uniforms)
      return;
   if (cb0.user) {
      memcpy(uniforms, (const char *)cb0.user + cb0.offset, cb0.size);
   } else if (cb0.buffer) {
      const char *map = psp2sgx_bo_map(psp2sgx_resource(cb0.buffer)->bo);

      if (map)
         memcpy(uniforms, map + cb0.offset, cb0.size);
   }

   /* the variant for the faces bound and the uniforms its barriers' control flow reads */
   for (unsigned i = 0; i < cs->num_spec; i++)
      values[i] = cs->spec[i] < words ? uniforms[cs->spec[i]] : 0;
   for (link = &cs->variants; (v = *link); link = &v->next)
      if (v->faces == faces && v->indirect == indirect &&
          !memcmp(v->values, values, cs->num_spec * sizeof(*values)))
         break;
   if (v) {
      *link = v->next;
   } else {
      assert(cs->src);
      v = compute_variant(pctx, cs, nir_shader_clone(NULL, cs->src), faces, values,
                          indirect);
      if (!v) {
         mesa_loge_once("psp2sgx: a compute program's variant did not compile: dispatch dropped");
         FREE(uniforms);
         return;
      }
      if (++cs->num_variants > MAX_VARIANTS) {
         for (link = &cs->variants; (*link)->next; link = &(*link)->next)
            ;
         variant_free(pctx, *link);
         *link = NULL;
         cs->num_variants--;
      }
   }
   v->next = cs->variants;
   cs->variants = v;

   /* the values kept across barriers (an invocation's words at its place) and the groups'
    * shared variables (sgx_nir.c) are at the groups' places in their draw: a draw takes no
    * more groups than DRAW_MEMORY holds, and runs its phases before the next reuses them */
   const uint64_t group_bytes = MAX2((uint64_t)local * v->spill_words * 4, cs->shared_size);

   if (group_bytes) {
      per_draw = MIN2(per_draw, DRAW_MEMORY / group_bytes);
      if (!per_draw) {
         mesa_loge_once("psp2sgx: a work group of %llu bytes of memory: dispatch dropped",
                        (unsigned long long)group_bytes);
         goto out_mem;
      }
   }
   /* an indirect dispatch's groups: no more than INDIRECT_DRAWS draws hold (the prep
    * program runs no more) */
   if (indirect)
      groups = INDIRECT_DRAWS * per_draw;

   /* a draw's memory, each with the 16 bytes a load fetches past its last word */
   if (group_bytes) {
      const unsigned n = MIN2(per_draw, groups);
      const uint32_t bytes[2] = { n * local * v->spill_words * 4, n * cs->shared_size };

      for (unsigned i = 0; i < 2; i++) {
         if (!bytes[i])
            continue;
         mem[i] = psp2sgx_bo_create(ctx->screen, bytes[i] + 16, PSP2SGX_BO_HEAP_GENERAL,
                                    i ? "compute shared" : "compute spill");
         if (!mem[i])
            goto out_mem;
      }
   }

   psp2sgx_flush(ctx, NULL);
   if (indirect) {
      /* the counts copied and each draw's numbers written, after what came before */
      if (!dispatch_prep(ctx, info, local, per_draw, groups)) {
         mesa_loge_once("psp2sgx: an indirect dispatch's prep failed: dropped");
         goto out_mem;
      }
      uniforms[cs->slot * 4 + 0] = psp2sgx_resource(ctx->dispatch_cmds)->bo->gpu_va;
   } else {
      uniforms[cs->slot * 4 + 0] = info->grid[0];
      uniforms[cs->slot * 4 + 1] = info->grid[1];
      uniforms[cs->slot * 4 + 2] = info->grid[2];
   }
   for (unsigned i = 0; i < cs->images; i++)
      psp2sgx_image_uniforms(&ctx->images[PSP2SGX_STAGE_COMPUTE][i], &uniforms[(cs->slot + 1 + 2 * i) * 4]);
   for (unsigned i = 0; i < 2; i++)
      uniforms[cs->mem_slot * 4 + i] = mem[i] ? mem[i]->gpu_va : 0;
   if (ctx->screen->debug & PSP2SGX_DEBUG_JOBS) {
      fprintf(ctx->screen->debug_out, "psp2sgx: dispatch uniforms (%u words, the group "
              "vec4 at %u, memory at %u, spill %u words):", words, cs->slot, cs->mem_slot,
              v->spill_words);
      for (unsigned i = 0; i < words; i++)
         fprintf(ctx->screen->debug_out, "%s%08x", i % 8 ? " " : "\n  ", uniforms[i]);
      fprintf(ctx->screen->debug_out, "\n");
   }

   const unsigned saved_layer = ctx->fb_layer;

   util_copy_framebuffer_state(&saved_fb, &ctx->framebuffer);
   fb.width = fb.height = 16;
   fb.layers = 1;
   pctx->set_framebuffer_state(pctx, &fb);
   pctx->set_viewport_states(pctx, 0, 1, &vp);
   pctx->bind_fs_state(pctx, ctx->cs_fs);
   pctx->bind_rasterizer_state(pctx, ctx->cs_rast);
   pctx->bind_blend_state(pctx, ctx->cs_blend);
   pctx->bind_depth_stencil_alpha_state(pctx, ctx->cs_zsa);
   pctx->bind_vertex_elements_state(pctx, ctx->cs_vtx);
   ctx->num_so_targets = 0;
   swap_stages(ctx);
   ctx->constbuf[0][0].user = uniforms;
   ctx->constbuf[0][0].buffer = NULL;
   ctx->constbuf[0][0].offset = 0;
   ctx->constbuf[0][0].size = words * 4;
   ctx->dispatching = true;
   psp2sgx_update_draw_slow_flags(ctx);

   /* each phase a job of its own: the next starts when its stores are in memory. Without
    * memory a phase runs over every group; with it each draw runs every phase, the next
    * draw's groups taking the same places after */
   const unsigned draws = DIV_ROUND_UP(groups, per_draw);
   const unsigned rounds = group_bytes ? draws : 1;

   for (unsigned r = 0; r < rounds; r++)
   for (unsigned p = 0; p < v->phases; p++) {
      pctx->bind_vs_state(pctx, v->prog[p]);
      for (unsigned k = group_bytes ? r : 0; k < (group_bytes ? r + 1 : draws); k++) {
         const unsigned first = k * per_draw;
         const struct pipe_draw_info draw = {
            .mode = MESA_PRIM_POINTS,
            .instance_count = MIN2(per_draw, groups - first),
         };
         const struct pipe_draw_start_count_bias range = { .start = 0, .count = local };
         /* an indirect dispatch's draw k: its numbers as the prep program wrote them */
         const struct pipe_draw_indirect_info ind = {
            .buffer = ctx->dispatch_cmds, .offset = 16 + 16 * k, .draw_count = 1,
            .stride = 16,
         };

         uniforms[cs->slot * 4 + 3] = first;
         pctx->draw_vbo(pctx, &draw, 0, indirect ? &ind : NULL, &range, 1);
         if (!ctx->job)
            continue;
         ctx->dispatched++;
         /* the images' and the phases' buffers held and ordered as written by the
          * draw's job */
         for (unsigned i = 0; i < cs->images; i++)
            if (ctx->images[PSP2SGX_STAGE_COMPUTE][i].resource)
               psp2sgx_job_add_bo_ta(ctx->job, psp2sgx_resource(ctx->images[PSP2SGX_STAGE_COMPUTE][i].resource)->bo,
                                     true);
         for (unsigned i = 0; i < 2; i++)
            if (mem[i])
               psp2sgx_job_add_bo_ta(ctx->job, mem[i], true);
         for (unsigned i = 0; i < 3; i++)
            if (ctx->dispatch_bo[i])
               psp2sgx_job_add_bo_ta(ctx->job, ctx->dispatch_bo[i], i >= 1);
         /* an indirect dispatch's programs load the group counts */
         if (indirect)
            psp2sgx_job_add_bo_ta(ctx->job, psp2sgx_resource(ctx->dispatch_cmds)->bo, false);
      }
      psp2sgx_flush(ctx, NULL);
   }

   ctx->dispatching = was_dispatching;
   ctx->constbuf[0][0] = cb0;
   swap_stages(ctx);
   ctx->num_so_targets = saved_so;
   psp2sgx_update_draw_slow_flags(ctx);
   pctx->bind_vertex_elements_state(pctx, saved_vtx);
   pctx->bind_depth_stencil_alpha_state(pctx, saved_zsa);
   pctx->bind_blend_state(pctx, saved_blend);
   pctx->bind_rasterizer_state(pctx, saved_rast);
   pctx->bind_fs_state(pctx, saved_fs);
   pctx->bind_vs_state(pctx, saved_vs);
   pctx->set_viewport_states(pctx, 0, 1, &saved_vp);
   pctx->set_framebuffer_state(pctx, &saved_fb);
   /* a layered draw's layer, which the dispatch's one-layer target reset */
   ctx->fb_layer = saved_layer;
   psp2sgx_inval_fs_vcache(ctx);
   util_unreference_framebuffer_state(&saved_fb);
out_mem:
   FREE(uniforms);
   /* the jobs hold them until they are done */
   for (unsigned i = 0; i < 2; i++)
      if (mem[i])
         psp2sgx_bo_unreference(&mem[i]);
}

/*
 * The program that writes an indirect draw's index lists (psp2sgx_draw.c indirect_patch,
 * one invocation). Its uniforms, six vec4s (more with `sa`, below):
 *   0: the numbers' address, the lists' address, the mode's list divisor and least count;
 *   1: a list's words 0-2 with no count or index offset, the blocks;
 *   2: its words 4 and 5, the draw's state block (a block where nothing is drawn);
 *   3: indexed, log2 of the index size, the indices a block holds, its step;
 *   4: the most instances (the divisors' bound), a geometry draw's numbers (below);
 *   5: with `sa`, the secondary attributes' image's address; a geometry draw's least count.
 * The numbers (DrawArraysIndirectCommand, DrawElementsIndirectCommand): the count, the
 * instances, the first vertex or index, the base vertex. The count is trimmed to whole
 * primitives; block j takes up to a block's indices from j steps on (a strip's blocks
 * overlap by two), the first vertex plus its start or the base vertex in its index offset
 * (word 2's low 24 bits, which the VDM adds to each index), the first index on the list's
 * address. Nothing is drawn of a count of no whole primitive, past the blocks, or of
 * instances past the bound or the VDM's 22 bits.
 *
 * A geometry draw's (vec4 4's last three: the corners an input primitive makes, a and d,
 * the corners 0 for any other draw): its list the variant's corners in order, sequential, so
 * the count becomes the corners, (count - a) / d input primitives (none under the least)
 * times those; the index offset is the block's alone. The variant reads the vertices itself:
 * with `sa`, the draw's first vertex, first index and base and its input primitives go into
 * its secondary attributes, PSP2SGX_PATCH_SA_WORDS words (vec4s 6 on: the word, its value at
 * 0, the multiplier, and 0 for the third number, 1 for the fourth, 2 for the primitives).
 */
static nir_shader *
patch_build(struct pipe_screen *pscreen, bool sa)
{
   const nir_shader_compiler_options *o = pscreen->nir_options[MESA_SHADER_COMPUTE];
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, o, "psp2sgx indirect");
   const unsigned vec4s = 6 + (sa ? PSP2SGX_PATCH_SA_WORDS : 0);
   nir_def *u[6 + PSP2SGX_PATCH_SA_WORDS], *p, *count, *inst, *t, *ok, *indexed, *size,
           *step, *blocks, *first, *gs, *prims;
   nir_variable *jv;
   nir_loop *loop;

   b.shader->info.workgroup_size[0] = 1;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->num_uniforms = vec4s;
   for (unsigned i = 0; i < vec4s; i++)
      u[i] = nir_load_uniform(&b, 4, 32, nir_imm_int(&b, 0), .base = i, .range = 1,
                              .dest_type = nir_type_uint32);
   p = nir_load_global(&b, 4, 32, nir_channel(&b, u[0], 0), .align_mul = 4);
   count = nir_channel(&b, p, 0);
   inst = nir_channel(&b, p, 1);
   gs = nir_ine_imm(&b, nir_channel(&b, u[4], 1), 0);
   first = nir_bcsel(&b, gs, nir_imm_int(&b, 0), nir_channel(&b, p, 2));
   prims = nir_bcsel(&b, nir_uge(&b, count, nir_channel(&b, u[5], 1)),
                     nir_udiv(&b, nir_isub(&b, count, nir_channel(&b, u[4], 2)),
                              nir_umax(&b, nir_channel(&b, u[4], 3), nir_imm_int(&b, 1))),
                     nir_imm_int(&b, 0));
   count = nir_bcsel(&b, gs, nir_imul(&b, prims, nir_channel(&b, u[4], 1)), count);
   indexed = nir_ine_imm(&b, nir_channel(&b, u[3], 0), 0);
   blocks = nir_channel(&b, u[1], 3);
   size = nir_channel(&b, u[3], 2);
   step = nir_channel(&b, u[3], 3);
   t = nir_isub(&b, count, nir_umod(&b, count, nir_channel(&b, u[0], 2)));
   /* whole primitives, no more than the blocks hold, 1 to the bound's instances, the
    * largest block's indices of every instance in 22 bits */
   ok = nir_iand(&b, nir_uge(&b, t, nir_channel(&b, u[0], 3)),
                 nir_uge(&b, nir_iadd(&b, nir_imul(&b, nir_iadd_imm(&b, blocks, -1), step),
                                      size), t));
   ok = nir_iand(&b, ok, nir_iand(&b, nir_ine_imm(&b, inst, 0),
                                  nir_uge(&b, nir_channel(&b, u[4], 0), inst)));
   ok = nir_iand(&b, ok, nir_uge(&b, nir_udiv(&b, nir_imm_int(&b, 0x3fffff),
                                              nir_umax(&b, nir_umin(&b, t, size),
                                                       nir_imm_int(&b, 1))),
                                 inst));

   jv = nir_local_variable_create(b.impl, glsl_uint_type(), "block");
   nir_store_var(&b, jv, nir_imm_int(&b, 0), 1);
   loop = nir_push_loop(&b);
   {
      nir_def *j = nir_load_var(&b, jv), *off, *n, *here, *at, *w[6];

      nir_push_if(&b, nir_uge(&b, j, blocks));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);
      off = nir_imul(&b, j, step);
      /* the first block, or one that starts before the count's last places */
      here = nir_ior(&b, nir_ieq_imm(&b, j, 0),
                     nir_ult(&b, nir_iadd(&b, off, nir_isub(&b, size, step)), t));
      here = nir_iand(&b, ok, here);
      n = nir_umin(&b, size, nir_isub(&b, t, nir_umin(&b, off, t)));
      w[0] = nir_ior(&b, nir_channel(&b, u[1], 0), nir_imul(&b, n, inst));
      w[1] = nir_bcsel(&b, indexed,
                       nir_iadd(&b, nir_channel(&b, u[1], 1),
                                nir_ishl(&b, nir_channel(&b, p, 2), nir_channel(&b, u[3], 1))),
                       nir_channel(&b, u[1], 1));
      w[2] = nir_ior(&b, nir_channel(&b, u[1], 2),
                     nir_iand_imm(&b, nir_bcsel(&b, indexed, nir_channel(&b, p, 3),
                                                nir_iadd(&b, first, off)),
                                  0xffffff));
      w[3] = n;
      w[4] = nir_channel(&b, u[2], 0);
      w[5] = nir_channel(&b, u[2], 1);
      /* nothing drawn: the state block three times */
      for (unsigned i = 0; i < 6; i++)
         w[i] = nir_bcsel(&b, here, w[i], nir_channel(&b, u[2], 2 + (i & 1)));
      at = nir_iadd(&b, nir_channel(&b, u[0], 1), nir_imul_imm(&b, j, 24));
      nir_store_global(&b, nir_vec4(&b, w[0], w[1], w[2], w[3]), at, .write_mask = 0xf,
                       .align_mul = 4);
      nir_store_global(&b, nir_vec2(&b, w[4], w[5]), nir_iadd_imm(&b, at, 16),
                       .write_mask = 0x3, .align_mul = 4);
      nir_store_var(&b, jv, nir_iadd_imm(&b, j, 1), 1);
   }
   nir_pop_loop(&b, loop);
   for (unsigned i = 0; sa && i < PSP2SGX_PATCH_SA_WORDS; i++) {
      nir_def *e = u[6 + i];
      nir_def *x = nir_bcsel(&b, nir_ieq_imm(&b, nir_channel(&b, e, 3), 2), prims,
                             nir_bcsel(&b, nir_ine_imm(&b, nir_channel(&b, e, 3), 0),
                                       nir_channel(&b, p, 3), nir_channel(&b, p, 2)));
      nir_def *at = nir_iadd(&b, nir_channel(&b, u[5], 0),
                             nir_ishl_imm(&b, nir_channel(&b, e, 0), 2));

      nir_store_global(&b, nir_iadd(&b, nir_channel(&b, e, 1),
                                    nir_imul(&b, nir_channel(&b, e, 2), x)),
                       at, .write_mask = 0x1, .align_mul = 4);
   }
   NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
   return b.shader;
}

static nir_shader *
patch_program(struct pipe_screen *pscreen)
{
   return patch_build(pscreen, false);
}

static nir_shader *
patch_program_sa(struct pipe_screen *pscreen)
{
   return patch_build(pscreen, true);
}

/*
 * One of the driver's own programs (made by `make` at its first use) over one invocation in
 * a job of its own, run now, after what was submitted and ahead of the render the context
 * is building, which stays its own. `u`: its uniforms; `src`: the buffer it reads, `dst`
 * and `dst2` (or NULL) those it writes, held by its job.
 */
static bool
internal_dispatch(struct psp2sgx_context *ctx, struct psp2sgx_compute **cs,
                  nir_shader *(*make)(struct pipe_screen *), const uint32_t *u, unsigned words,
                  struct psp2sgx_bo *src, struct psp2sgx_bo *dst, struct psp2sgx_bo *dst2)
{
   struct pipe_context *pctx = &ctx->base;
   struct psp2sgx_job *held = ctx->job;
   struct psp2sgx_compute *saved_cs = ctx->cs;
   const struct psp2sgx_constbuf saved_cb = ctx->constbuf[PSP2SGX_STAGE_COMPUTE][0];
   const struct pipe_grid_info grid = { .block = { 1, 1, 1 }, .grid = { 1, 1, 1 } };
   const unsigned before = ctx->dispatched;
   /* an evaluation draw's indirect patch: the dispatch is no pass of the tessellated draw */
   const unsigned tess_pass = ctx->tess_pass;

   if (!*cs) {
      const struct pipe_compute_state cso = {
         .ir_type = PIPE_SHADER_IR_NIR,
         .prog = make(pctx->screen),
      };

      *cs = create_compute_state(pctx, &cso);
      if (!*cs)
         return false;
   }
   ctx->job = NULL;
   ctx->cs = *cs;
   ctx->constbuf[PSP2SGX_STAGE_COMPUTE][0] = (struct psp2sgx_constbuf){
      .user = u, .size = words * sizeof(*u),
   };
   ctx->dispatch_bo[0] = src;
   ctx->dispatch_bo[1] = dst;
   ctx->dispatch_bo[2] = dst2;
   ctx->tess_pass = 0;
   psp2sgx_update_draw_slow_flags(ctx);
   launch_grid(pctx, &grid);
   ctx->tess_pass = tess_pass;
   psp2sgx_update_draw_slow_flags(ctx);
   ctx->dispatch_bo[0] = ctx->dispatch_bo[1] = ctx->dispatch_bo[2] = NULL;
   ctx->constbuf[PSP2SGX_STAGE_COMPUTE][0] = saved_cb;
   ctx->cs = saved_cs;
   assert(!ctx->job);
   ctx->job = held;
   return ctx->dispatched != before;
}

/* An indirect draw's index list written on the GPU (psp2sgx_draw.c): patch_program; with
 * a geometry variant's secondary attributes in sa_bo, patch_program_sa */
bool
psp2sgx_indirect_patch(struct psp2sgx_context *ctx, const uint32_t *u,
                       struct psp2sgx_bo *src, struct psp2sgx_bo *dst, struct psp2sgx_bo *sa_bo)
{
   if (sa_bo)
      return internal_dispatch(ctx, &ctx->patch_sa_cs, patch_program_sa, u,
                               4 * (6 + PSP2SGX_PATCH_SA_WORDS), src, dst, sa_bo);
   return internal_dispatch(ctx, &ctx->patch_cs, patch_program, u, 24, src, dst, NULL);
}

static nir_shader *
tess_count_make(struct pipe_screen *pscreen)
{
   return sgx_nir_tess_count_program(pscreen->nir_options[MESA_SHADER_COMPUTE]);
}

/* A tessellated draw's count pass (psp2sgx_draw.c tess_draw) */
bool
psp2sgx_tess_count(struct psp2sgx_context *ctx, const uint32_t u[8], struct psp2sgx_bo *bo)
{
   return internal_dispatch(ctx, &ctx->tess_cs, tess_count_make, u, 8, bo, bo, NULL);
}

/*
 * An indirect dispatch's prep program (one invocation): the DispatchIndirectCommand's group
 * counts copied to the start of ctx->dispatch_cmds (16 bytes, which the dispatch's programs
 * load), and for each of its INDIRECT_DRAWS draws a DrawArraysIndirectCommand after them:
 * the work group's invocations and the groups that draw runs. Uniforms, two vec4s: the
 * command's address, 0, the copies' address, the groups a draw holds; the invocations of
 * a group, the most groups run. The command is 12 bytes, its load 16: a buffer has
 * PSP2SGX_INDEX_FETCH_SLACK bytes past its end (a load clamped to the end began before a
 * 12-byte buffer, in the page before it: ga14 gen_in_compute).
 */
static nir_shader *
prep_program(struct pipe_screen *pscreen)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  pscreen->nir_options[MESA_SHADER_COMPUTE],
                                                  "psp2sgx dispatch prep");
   nir_def *u0, *u1, *v, *g[3], *gxy, *groups, *out, *per;

   b.shader->info.workgroup_size[0] = 1;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->num_uniforms = 2;
   u0 = nir_load_uniform(&b, 4, 32, nir_imm_int(&b, 0), .base = 0, .range = 1,
                         .dest_type = nir_type_uint32);
   u1 = nir_load_uniform(&b, 4, 32, nir_imm_int(&b, 0), .base = 1, .range = 1,
                         .dest_type = nir_type_uint32);
   v = nir_load_global(&b, 4, 32, nir_channel(&b, u0, 0), .align_mul = 4);
   for (unsigned i = 0; i < 3; i++)
      g[i] = nir_channel(&b, v, i);
   out = nir_channel(&b, u0, 2);
   nir_store_global(&b, nir_vec4(&b, g[0], g[1], g[2], nir_imm_int(&b, 0)), out,
                    .write_mask = 0xf, .align_mul = 4);
   /* the groups, no more than u1.y (gx and gy are at most 65535: their product fits) */
   gxy = nir_imul(&b, g[0], g[1]);
   groups = nir_bcsel(&b, nir_ult(&b, nir_udiv(&b, nir_channel(&b, u1, 1),
                                               nir_umax(&b, gxy, nir_imm_int(&b, 1))), g[2]),
                      nir_channel(&b, u1, 1), nir_imul(&b, gxy, g[2]));
   groups = nir_umin(&b, groups, nir_channel(&b, u1, 1));
   per = nir_channel(&b, u0, 3);
   for (unsigned k = 0; k < INDIRECT_DRAWS; k++) {
      nir_def *first = nir_imul_imm(&b, per, k);
      nir_def *n = nir_bcsel(&b, nir_ult(&b, first, groups),
                             nir_umin(&b, nir_isub(&b, groups, first), per), nir_imm_int(&b, 0));

      nir_store_global(&b, nir_vec4(&b, nir_channel(&b, u1, 0), n, nir_imm_int(&b, 0),
                                    nir_imm_int(&b, 0)),
                       nir_iadd_imm(&b, out, 16 + 16 * k), .write_mask = 0xf, .align_mul = 4);
   }
   return b.shader;
}

static bool
dispatch_prep(struct psp2sgx_context *ctx, const struct pipe_grid_info *info, unsigned local,
              unsigned per_draw, unsigned groups)
{
   struct psp2sgx_resource *cmd = psp2sgx_resource(info->indirect);
   struct psp2sgx_bo *out;
   uint32_t u[8];

   if (!ctx->dispatch_cmds) {
      ctx->dispatch_cmds = pipe_buffer_create(ctx->base.screen, PIPE_BIND_COMMAND_ARGS_BUFFER,
                                              PIPE_USAGE_DEFAULT, 16 + 16 * INDIRECT_DRAWS);
      if (!ctx->dispatch_cmds)
         return false;
   }
   out = psp2sgx_resource(ctx->dispatch_cmds)->bo;
   assert(cmd->bo->size >= info->indirect_offset + 16);
   u[0] = cmd->bo->gpu_va + info->indirect_offset;
   u[1] = 0;
   u[2] = out->gpu_va;
   u[3] = per_draw;
   u[4] = local;
   u[5] = groups;
   u[6] = u[7] = 0;
   return internal_dispatch(ctx, &ctx->prep_cs, prep_program, u, 8, cmd->bo, out, NULL);
}

void
psp2sgx_compute_init(struct pipe_context *pctx)
{
   pctx->create_compute_state = create_compute_state;
   pctx->bind_compute_state = bind_compute_state;
   pctx->delete_compute_state = delete_compute_state;
   pctx->set_shader_buffers = set_shader_buffers;
   pctx->set_shader_images = set_shader_images;
   pctx->memory_barrier = memory_barrier;
   pctx->texture_barrier = texture_barrier;
   pctx->launch_grid = launch_grid;
}

void
psp2sgx_compute_destroy(struct psp2sgx_context *ctx)
{
   struct pipe_context *pctx = &ctx->base;

   if (ctx->cs_fs)
      pctx->delete_fs_state(pctx, ctx->cs_fs);
   if (ctx->cs_rast)
      pctx->delete_rasterizer_state(pctx, ctx->cs_rast);
   if (ctx->cs_blend)
      pctx->delete_blend_state(pctx, ctx->cs_blend);
   if (ctx->cs_zsa)
      pctx->delete_depth_stencil_alpha_state(pctx, ctx->cs_zsa);
   if (ctx->cs_vtx)
      pctx->delete_vertex_elements_state(pctx, ctx->cs_vtx);
   if (ctx->patch_cs)
      delete_compute_state(pctx, ctx->patch_cs);
   if (ctx->patch_sa_cs)
      delete_compute_state(pctx, ctx->patch_sa_cs);
   if (ctx->prep_cs)
      delete_compute_state(pctx, ctx->prep_cs);
   if (ctx->tess_cs)
      delete_compute_state(pctx, ctx->tess_cs);
   pipe_resource_reference(&ctx->dispatch_cmds, NULL);
}
