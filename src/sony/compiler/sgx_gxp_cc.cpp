/*
 * Copyright © 2026 Willi Ye
 * SPDX-License-Identifier: MIT
 *
 * sgx_gxp_cc: standalone offline SPIR-V -> NIR -> SGX543 USSE2 -> SceGxmProgram (.gxp) compiler.
 *
 * Accepts SPIR-V compiled from HLSL (dxc / glslangValidator -D -V), Slang (slangc -target spirv),
 * or GLSL (glslangValidator -V / -G) with full 16-bit FP16/Int16 support, and emits a console-ready
 * GXP container (optionally wrapped with vitaGL's unserialize_shader header via --vitagl).
 */
#include <cassert>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <getopt.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/spirv/nir_spirv.h"
#include "compiler/spirv/spirv.h"
#include "util/ralloc.h"
#include "util/u_dynarray.h"
#include "gxp_writer.h"
#include "sgx_compiler.h"

using namespace SgxGxp;

namespace {

struct TexDimSpec {
   std::string target; /* numeric unit or sampler name */
   uint16_t width;
   uint16_t height;
};

struct CliOptions {
   std::string input_path;
   std::string output_path;
   std::string entry_name;
   mesa_shader_stage stage = MESA_SHADER_NONE;
   bool opengl_env = false;
   bool vitagl_header = false;
   bool u8_out = false;
   bool fast_int = false;
   bool dump_nir = false;
   bool print_ir = false;
   bool verbose = false;
   int default_ubo = -1;
   std::vector<TexDimSpec> tex_sizes;
   std::vector<std::string> raw_texes;
   std::map<unsigned, uint32_t> ubo_sizes;
};

void
print_usage(const char *prog, FILE *f)
{
   fprintf(f,
           "Usage: %s [options] <input.spv> -o <output.gxp>\n"
           "Options:\n"
           "  -o, --output <path>       Output .gxp path (required unless --print-ir/--dump-nir only)\n"
           "  -s, --stage <vs|fs>       Shader stage (auto-detected if unambiguous)\n"
           "  -e, --entry <name>        Entry point name (auto-detected if unambiguous)\n"
           "  -g, --opengl              Parse SPIR-V with OpenGL semantics (glslangValidator -G)\n"
           "      --vitagl              Prepend vitaGL glShaderBinary header (u32 matrix_count)\n"
           "      --u8-out              Pack fragment output as U8888 in pa0 (default: half4 TypeF16)\n"
           "      --fast-int            Use 16-bit PackS16/PackU16 float-to-int (like psp2cgc -fastint)\n"
           "      --default-ubo <N>     Lower UBO binding N into Container 14 default uniforms\n"
           "      --tex-size <T>=WxH    Constant dimensions for texelFetch lowering (unit or name)\n"
           "      --raw-tex <T>         Force raw FCONV=0 u32 sampling in .x (unit or name)\n"
           "      --ubo-size <N>=BYTES  Static bounds clamp for UBO slot N (default: unclamped)\n"
           "      --dump-nir            Print lowered NIR to stderr\n"
           "      --print-ir            Print SA layout and USSE stats to stderr\n"
           "  -v, --verbose             Verbose reflection and compilation summary\n"
           "  -h, --help                Show this help\n",
           prog);
}

mesa_shader_stage
parse_stage(const char *s)
{
   if (!strcasecmp(s, "vs") || !strcasecmp(s, "vert") || !strcasecmp(s, "vertex"))
      return MESA_SHADER_VERTEX;
   if (!strcasecmp(s, "fs") || !strcasecmp(s, "frag") || !strcasecmp(s, "fragment"))
      return MESA_SHADER_FRAGMENT;
   return MESA_SHADER_NONE;
}

mesa_shader_stage
stage_from_exec_model(uint32_t model)
{
   switch (model) {
   case SpvExecutionModelVertex:
      return MESA_SHADER_VERTEX;
   case SpvExecutionModelFragment:
      return MESA_SHADER_FRAGMENT;
   default:
      return MESA_SHADER_NONE;
   }
}

bool
detect_entry_point(const uint32_t *words, size_t word_count,
                   mesa_shader_stage &stage, std::string &entry)
{
   struct Candidate {
      mesa_shader_stage stage;
      std::string name;
   };
   std::vector<Candidate> cands;
   const uint32_t *w = words + 5;
   const uint32_t *end = words + word_count;
   while (w < end) {
      const uint32_t op = w[0] & SpvOpCodeMask;
      const uint32_t cnt = w[0] >> SpvWordCountShift;
      if (cnt == 0 || w + cnt > end)
         break;
      if (op == SpvOpEntryPoint && cnt >= 4) {
         mesa_shader_stage st = stage_from_exec_model(w[1]);
         const char *name_bytes = reinterpret_cast<const char *>(&w[3]);
         size_t max_len = (cnt - 3) * 4;
         size_t len = strnlen(name_bytes, max_len);
         cands.push_back({st, std::string(name_bytes, len)});
      }
      w += cnt;
   }
   std::vector<Candidate> matches;
   for (const auto &c : cands) {
      if (stage != MESA_SHADER_NONE && c.stage != stage)
         continue;
      if (!entry.empty() && c.name != entry)
         continue;
      matches.push_back(c);
   }
   if (matches.size() != 1) {
      fprintf(stderr, "sgx_gxp_cc: %s matching entry point(s) in SPIR-V\n",
              matches.empty() ? "no" : "multiple");
      for (const auto &c : cands)
         fprintf(stderr, "  stage=%s entry=\"%s\"\n",
                 c.stage == MESA_SHADER_VERTEX ? "vs" :
                 c.stage == MESA_SHADER_FRAGMENT ? "fs" : "other",
                 c.name.c_str());
      return false;
   }
   stage = matches[0].stage;
   entry = matches[0].name;
   return stage == MESA_SHADER_VERTEX || stage == MESA_SHADER_FRAGMENT;
}

uint32_t
fnv1a32(const void *data, size_t len)
{
   const auto *p = static_cast<const uint8_t *>(data);
   uint32_t h = 2166136261u;
   for (size_t i = 0; i < len; i++) {
      h ^= p[i];
      h *= 16777619u;
   }
   return h;
}

unsigned
type_size_vec4(const struct glsl_type *type, bool bindless)
{
   (void)bindless;
   return glsl_count_attribute_slots(type, false);
}

ParamType
param_type_from_glsl(const struct glsl_type *t)
{
   const struct glsl_type *el = glsl_without_array(t);
   switch (glsl_get_base_type(el)) {
   case GLSL_TYPE_FLOAT16:
      return ParamType::F16;
   case GLSL_TYPE_UINT:
      return ParamType::U32;
   case GLSL_TYPE_INT:
   case GLSL_TYPE_BOOL:
      return ParamType::S32;
   case GLSL_TYPE_UINT16:
      return ParamType::U16;
   case GLSL_TYPE_INT16:
      return ParamType::S16;
   case GLSL_TYPE_UINT8:
      return ParamType::U8;
   case GLSL_TYPE_INT8:
      return ParamType::S8;
   default:
      return ParamType::F32;
   }
}

/* Split I/O structs into per-member variables (matching sgxv_shader.c). */
bool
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
         assert(glsl_get_length(t) <= 16);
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
                  if (instr->type != nir_instr_type_deref)
                     continue;
                  nir_deref_instr *d = nir_instr_as_deref(instr);
                  if (d->deref_type != nir_deref_type_struct)
                     continue;
                  nir_deref_instr *parent = nir_deref_instr_parent(d);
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

struct LowerDescState {
   int default_ubo = -1;
   unsigned default_uniform_slots = 0;
   const char *error = nullptr;
};

/* Lower Vulkan resource descriptors: binding B -> block index B (or 0xFFFF for default_ubo). */
bool
lower_descriptor_instr(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   auto *st = static_cast<LowerDescState *>(data);

   switch (in->intrinsic) {
   case nir_intrinsic_vulkan_resource_index: {
      const unsigned binding = nir_intrinsic_binding(in);
      b->cursor = nir_before_instr(&in->instr);
      nir_def_replace(&in->def,
                      nir_vec2(b, nir_iadd_imm(b, in->src[0].ssa, binding), nir_imm_int(b, 0)));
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
      (void)st;
      return false;
   }
}

/* Lower push constants (and optionally --default-ubo) into load_uniform (Container 14). */
bool
lower_push_and_default_ubo(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   auto *st = static_cast<LowerDescState *>(data);
   bool is_push = (in->intrinsic == nir_intrinsic_load_push_constant);
   bool is_def_ubo = false;

   if (in->intrinsic == nir_intrinsic_load_ubo && st->default_ubo >= 0) {
      nir_const_value *bi = nir_src_as_const_value(in->src[0]);
      if (bi && static_cast<int>(bi[0].u32) == st->default_ubo)
         is_def_ubo = true;
   }
   if (!is_push && !is_def_ubo)
      return false;

   nir_src *off_src = is_push ? &in->src[0] : &in->src[1];
   if (!nir_src_is_const(*off_src)) {
      if (in->def.bit_size != 32) {
         st->error = "dynamic default uniform load with unsupported bit size";
         return false;
      }
      /* Dynamic indexing into a 16-byte-strided default uniform array (e.g. float4 toonTable[32]).
       * Container 14's uniform_mem buffer lays out each vec4 slot at 16-byte stride.
       * Peel constant multiple-of-16 byte offsets and (idx << 4) so UniformLoad receives
       * a clean slot index and static base slot. */
      b->cursor = nir_before_instr(&in->instr);
      nir_def *byte_off = off_src->ssa;
      unsigned base_bytes = is_push ? nir_intrinsic_base(in) : 0u;
      if (nir_def_instr(byte_off)->type == nir_instr_type_alu) {
         nir_alu_instr *add = nir_def_as_alu(byte_off);
         if (add->op == nir_op_iadd) {
            for (unsigned i = 0; i < 2; i++) {
               if (nir_src_is_const(add->src[i].src)) {
                  const unsigned c = nir_src_as_uint(add->src[i].src);
                  if ((base_bytes + c) % 16u == 0) {
                     base_bytes += c;
                     byte_off = nir_ssa_for_alu_src(b, add, 1 - i);
                     break;
                  }
               }
            }
         }
      }
      unsigned base_slot = base_bytes / 16u;
      if (base_bytes % 16u != 0) {
         byte_off = nir_iadd_imm(b, byte_off, base_bytes);
         base_slot = 0;
      }
      nir_def *slot_idx = nullptr;
      if (nir_def_instr(byte_off)->type == nir_instr_type_alu) {
         nir_alu_instr *sh = nir_def_as_alu(byte_off);
         if (sh->op == nir_op_ishl && nir_src_is_const(sh->src[1].src) &&
             (nir_src_as_uint(sh->src[1].src) & 31u) == 4u)
            slot_idx = nir_ssa_for_alu_src(b, sh, 0);
      }
      if (!slot_idx)
         slot_idx = nir_ushr_imm(b, byte_off, 4);
      const unsigned avail = st->default_uniform_slots > base_slot
                                ? st->default_uniform_slots - base_slot
                                : 1u;
      nir_def *res = nir_load_uniform(b, in->def.num_components, 32, slot_idx,
                                      .base = static_cast<int>(base_slot),
                                      .range = std::max(1u, avail),
                                      .dest_type = nir_type_uint32);
      nir_def_replace(&in->def, res);
      return true;
   }
   if (in->def.bit_size != 32 && in->def.bit_size != 16) {
      st->error = "default uniform load with unsupported bit size";
      return false;
   }
   const unsigned base_bytes = (is_push ? nir_intrinsic_base(in) : 0u) + nir_src_as_uint(*off_src);
   const unsigned word = base_bytes / 4;
   b->cursor = nir_before_instr(&in->instr);
   nir_def *comps[NIR_MAX_VEC_COMPONENTS];
   if (in->def.bit_size == 32) {
      for (unsigned c = 0; c < in->def.num_components; c++) {
         nir_def *slot = nir_load_uniform(b, 4, 32, nir_imm_int(b, 0),
                                          .base = static_cast<int>((word + c) / 4),
                                          .range = 1, .dest_type = nir_type_uint32);
         comps[c] = nir_channel(b, slot, (word + c) % 4);
      }
      nir_def_replace(&in->def, nir_vec(b, comps, in->def.num_components));
   } else {
      /* 16-bit packed uniform load: load 32-bit word(s) and extract 16-bit halves. */
      for (unsigned c = 0; c < in->def.num_components; c++) {
         const unsigned byte_off = base_bytes + c * 2;
         const unsigned w = byte_off / 4;
         const unsigned half = (byte_off & 2) ? 16 : 0;
         nir_def *slot = nir_load_uniform(b, 4, 32, nir_imm_int(b, 0),
                                          .base = static_cast<int>(w / 4),
                                          .range = 1, .dest_type = nir_type_uint32);
         nir_def *val = nir_channel(b, slot, w % 4);
         if (half)
            val = nir_ushr_imm(b, val, 16);
         comps[c] = nir_u2u16(b, val);
      }
      nir_def_replace(&in->def, nir_vec(b, comps, in->def.num_components));
   }
   return true;
}

struct SamplerInfo {
   std::string name;
   uint32_t unit;
   bool is_integer;
};

struct LowerTexState {
   std::vector<SamplerInfo> samplers;
   const char *error = nullptr;
};

int
find_or_add_sampler(LowerTexState *st, const nir_variable *var, uint32_t unit)
{
   for (size_t i = 0; i < st->samplers.size(); i++)
      if (st->samplers[i].unit == unit)
         return static_cast<int>(i);
   const struct glsl_type *t = glsl_without_array(var->type);
   enum glsl_base_type bt = glsl_get_sampler_result_type(t);
   bool is_int = (bt == GLSL_TYPE_UINT || bt == GLSL_TYPE_INT);
   std::string name = var->name ? var->name : ("tex" + std::to_string(unit));
   st->samplers.push_back({name, unit, is_int});
   return static_cast<int>(st->samplers.size() - 1);
}

bool
lower_tex_derefs(nir_builder *b, nir_instr *instr, void *data)
{
   auto *st = static_cast<LowerTexState *>(data);
   if (instr->type != nir_instr_type_tex)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   const int ti = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   if (ti < 0)
      return false;

   nir_deref_instr *td = nir_src_as_deref(tex->src[ti].src);
   nir_variable *tvar = nir_deref_instr_get_variable(td);
   unsigned unit = tvar->data.binding;
   if (td->deref_type == nir_deref_type_array && nir_src_is_const(td->arr.index))
      unit += nir_src_as_uint(td->arr.index);
   if (unit >= SGX_MAX_SAMPLERS) {
      st->error = "sampler binding exceeds 15";
      return false;
   }
   find_or_add_sampler(st, tvar, unit);

   nir_tex_instr_remove_src(tex, ti);
   const int si = nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref);
   if (si >= 0)
      nir_tex_instr_remove_src(tex, si);
   tex->texture_index = unit;
   tex->sampler_index = unit;
   (void)b;
   return true;
}

void
reflect_block_members_to_default_uniforms(const struct glsl_type *block_type,
                                          std::vector<GxpUniform> &out_uniforms)
{
   if (!glsl_type_is_struct_or_ifc(block_type))
      return;
   const unsigned n = glsl_get_length(block_type);
   for (unsigned i = 0; i < n; i++) {
      const struct glsl_struct_field *f = glsl_get_struct_field_data(block_type, i);
      const struct glsl_type *ft = f->type;
      const uint32_t sa_off = static_cast<uint32_t>(f->offset / 4);
      GxpUniform u;
      u.name = f->name ? f->name : ("u" + std::to_string(i));
      u.sa_offset = sa_off;
      u.type = param_type_from_glsl(ft);
      if (glsl_type_is_array(ft)) {
         const struct glsl_type *elem = glsl_get_array_element(ft);
         u.array_size = glsl_get_length(ft);
         u.components = static_cast<uint8_t>(std::max(1u, glsl_get_vector_elements(elem)));
         u.is_matrix = glsl_type_is_matrix(elem);
      } else if (glsl_type_is_matrix(ft)) {
         u.components = static_cast<uint8_t>(glsl_get_vector_elements(ft));
         u.array_size = glsl_get_matrix_columns(ft);
         u.is_matrix = true;
      } else {
         u.components = static_cast<uint8_t>(std::max(1u, glsl_get_vector_elements(ft)));
         u.array_size = 1;
         u.is_matrix = false;
      }
      out_uniforms.push_back(std::move(u));
   }
}

void
optimize_nir_basic(nir_shader *nir)
{
   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_dce);
      NIR_PASS(progress, nir, nir_opt_cse);
      NIR_PASS(progress, nir, nir_opt_constant_folding);
      NIR_PASS(progress, nir, nir_opt_algebraic);
      NIR_PASS(progress, nir, nir_opt_dead_cf);
   } while (progress);
}

int
varying_gxm_order(unsigned slot)
{
   if (slot == VARYING_SLOT_POS)
      return 0;
   if (slot == VARYING_SLOT_COL0)
      return 1;
   if (slot == VARYING_SLOT_COL1)
      return 2;
   if (slot >= VARYING_SLOT_VAR0 && slot < VARYING_SLOT_VAR0 + 10)
      return 10 + static_cast<int>(slot - VARYING_SLOT_VAR0);
   return 100 + static_cast<int>(slot);
}

bool
matches_sampler_spec(const std::string &spec, uint32_t unit, const std::string &name)
{
   if (spec == name)
      return true;
   char *endp = nullptr;
   unsigned long v = strtoul(spec.c_str(), &endp, 10);
   return endp && *endp == '\0' && v == unit;
}

} // namespace

int
main(int argc, char **argv)
{
   CliOptions opt;

   static const struct option long_opts[] = {
      {"output",      required_argument, nullptr, 'o'},
      {"stage",       required_argument, nullptr, 's'},
      {"entry",       required_argument, nullptr, 'e'},
      {"opengl",      no_argument,       nullptr, 'g'},
      {"vitagl",      no_argument,       nullptr, 1000},
      {"u8-out",      no_argument,       nullptr, 1001},
      {"fast-int",    no_argument,       nullptr, 1008},
      {"default-ubo", required_argument, nullptr, 1002},
      {"tex-size",    required_argument, nullptr, 1003},
      {"raw-tex",     required_argument, nullptr, 1004},
      {"ubo-size",    required_argument, nullptr, 1005},
      {"dump-nir",    no_argument,       nullptr, 1006},
      {"print-ir",    no_argument,       nullptr, 1007},
      {"verbose",     no_argument,       nullptr, 'v'},
      {"help",        no_argument,       nullptr, 'h'},
      {nullptr,       0,                 nullptr, 0},
   };

   int ch;
   while ((ch = getopt_long(argc, argv, "o:s:e:gvh", long_opts, nullptr)) != -1) {
      switch (ch) {
      case 'o':
         opt.output_path = optarg;
         break;
      case 's':
         opt.stage = parse_stage(optarg);
         if (opt.stage == MESA_SHADER_NONE) {
            fprintf(stderr, "sgx_gxp_cc: invalid stage '%s' (expected vs or fs)\n", optarg);
            return 1;
         }
         break;
      case 'e':
         opt.entry_name = optarg;
         break;
      case 'g':
         opt.opengl_env = true;
         break;
      case 1000:
         opt.vitagl_header = true;
         break;
      case 1001:
         opt.u8_out = true;
         break;
      case 1008:
         opt.fast_int = true;
         break;
      case 1002:
         opt.default_ubo = atoi(optarg);
         break;
      case 1003: {
         const char *eq = strchr(optarg, '=');
         const char *x = eq ? strchr(eq + 1, 'x') : nullptr;
         if (!eq || !x) {
            fprintf(stderr, "sgx_gxp_cc: invalid --tex-size '%s' (expected UNIT=WxH)\n", optarg);
            return 1;
         }
         TexDimSpec d;
         d.target.assign(optarg, static_cast<size_t>(eq - optarg));
         d.width = static_cast<uint16_t>(atoi(eq + 1));
         d.height = static_cast<uint16_t>(atoi(x + 1));
         opt.tex_sizes.push_back(std::move(d));
         break;
      }
      case 1004:
         opt.raw_texes.emplace_back(optarg);
         break;
      case 1005: {
         const char *eq = strchr(optarg, '=');
         if (!eq) {
            fprintf(stderr, "sgx_gxp_cc: invalid --ubo-size '%s' (expected SLOT=BYTES)\n", optarg);
            return 1;
         }
         unsigned slot = static_cast<unsigned>(atoi(optarg));
         uint32_t bytes = static_cast<uint32_t>(strtoul(eq + 1, nullptr, 0));
         opt.ubo_sizes[slot] = bytes;
         break;
      }
      case 1006:
         opt.dump_nir = true;
         break;
      case 1007:
         opt.print_ir = true;
         break;
      case 'v':
         opt.verbose = true;
         break;
      case 'h':
         print_usage(argv[0], stdout);
         return 0;
      default:
         print_usage(argv[0], stderr);
         return 1;
      }
   }

   if (optind >= argc) {
      print_usage(argv[0], stderr);
      return 1;
   }
   opt.input_path = argv[optind];

   int fd = open(opt.input_path.c_str(), O_RDONLY);
   if (fd < 0) {
      fprintf(stderr, "sgx_gxp_cc: cannot open '%s': %s\n", opt.input_path.c_str(), strerror(errno));
      return 1;
   }
   struct stat st_file{};
   if (fstat(fd, &st_file) != 0 || st_file.st_size <= 20 || (st_file.st_size % 4) != 0) {
      fprintf(stderr, "sgx_gxp_cc: '%s' is not a valid SPIR-V file\n", opt.input_path.c_str());
      close(fd);
      return 1;
   }
   const size_t byte_len = static_cast<size_t>(st_file.st_size);
   const size_t word_count = byte_len / 4;
   void *mapped = mmap(nullptr, byte_len, PROT_READ, MAP_PRIVATE, fd, 0);
   close(fd);
   if (mapped == MAP_FAILED) {
      fprintf(stderr, "sgx_gxp_cc: mmap failed: %s\n", strerror(errno));
      return 1;
   }
   const auto *words = static_cast<const uint32_t *>(mapped);
   if (words[0] != SpvMagicNumber) {
      fprintf(stderr, "sgx_gxp_cc: bad SPIR-V magic 0x%08x\n", words[0]);
      munmap(mapped, byte_len);
      return 1;
   }

   if (!detect_entry_point(words, word_count, opt.stage, opt.entry_name)) {
      munmap(mapped, byte_len);
      return 1;
   }

   glsl_type_singleton_init_or_ref();

   spirv_to_nir_options spirv_opts{};
   spirv_opts.environment = opt.opengl_env ? NIR_SPIRV_OPENGL : NIR_SPIRV_VULKAN;
   spirv_opts.mediump_16bit_alu = true;
   spirv_opts.ubo_addr_format = nir_address_format_32bit_index_offset;
   spirv_opts.ssbo_addr_format = nir_address_format_32bit_index_offset;
   spirv_opts.push_const_addr_format = nir_address_format_32bit_offset;
   spirv_opts.shared_addr_format = nir_address_format_32bit_offset;
   spirv_opts.phys_ssbo_addr_format = nir_address_format_32bit_global;
   spirv_opts.constant_addr_format = nir_address_format_32bit_global;

   nir_shader *nir = spirv_to_nir(words, word_count, nullptr, opt.stage, opt.entry_name.c_str(),
                                  &spirv_opts, sgx_nir_options());
   const uint32_t source_guid = fnv1a32(words, byte_len);
   munmap(mapped, byte_len);

   if (!nir) {
      fprintf(stderr, "sgx_gxp_cc: spirv_to_nir failed\n");
      glsl_type_singleton_decref();
      return 1;
   }

   /* Collect reflection before I/O lowering removes variables. */
   GxpProgram gxp;
   gxp.vertex = (opt.stage == MESA_SHADER_VERTEX);
   gxp.source_guid = source_guid;
   gxp.frag_output_type = opt.u8_out ? ParamType::U8 : ParamType::F16;

   if (opt.stage == MESA_SHADER_FRAGMENT) {
      const nir_lower_sysvals_to_varyings_options sysvals = {
         .frag_coord = true,
         .primitive_id = true,
      };
      NIR_PASS(_, nir, nir_lower_sysvals_to_varyings, &sysvals);
   }

   NIR_PASS(_, nir, nir_lower_io_vars_to_temporaries, nir_shader_get_entrypoint(nir),
            nir_var_shader_out | nir_var_shader_in);
   NIR_PASS(_, nir, nir_split_var_copies);
   NIR_PASS(_, nir, nir_lower_var_copies);
   NIR_PASS(_, nir, split_io_structs);
   NIR_PASS(_, nir, nir_lower_io_array_vars_to_elements_no_indirects, false);
   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   NIR_PASS(_, nir, nir_lower_system_values);
   NIR_PASS(_, nir, nir_remove_dead_variables,
            nir_var_shader_in | nir_var_shader_out | nir_var_system_value, nullptr);

   /* Reflect push constants / default uniforms / named UBOs. */
   unsigned default_uniform_slots = 0;
   nir_foreach_variable_with_modes(var, nir, nir_var_mem_push_const) {
      reflect_block_members_to_default_uniforms(var->type, gxp.uniforms);
      default_uniform_slots =
         std::max(default_uniform_slots,
                  (glsl_get_explicit_size(var->type, false) + 15u) / 16u);
   }
   nir_foreach_variable_with_modes(var, nir, nir_var_mem_ubo) {
      const uint16_t b = static_cast<uint16_t>(var->data.binding);
      if (static_cast<int>(b) == opt.default_ubo) {
         reflect_block_members_to_default_uniforms(var->interface_type ? var->interface_type : var->type,
                                                   gxp.uniforms);
         default_uniform_slots =
            std::max(default_uniform_slots,
                     (glsl_get_explicit_size(var->type, false) + 15u) / 16u);
      } else {
         std::string bname = var->name && var->name[0]
                                ? var->name
                                : (var->interface_type && glsl_get_type_name(var->interface_type)
                                      ? glsl_get_type_name(var->interface_type)
                                      : ("ubo" + std::to_string(b)));
         gxp.uniform_blocks.push_back({bname, b});
      }
   }
   /* OpenGL-style loose uniforms (nir_var_uniform, non-opaque). */
   {
      unsigned slot = default_uniform_slots;
      nir_foreach_variable_with_modes(var, nir, nir_var_uniform) {
         const struct glsl_type *ut = glsl_without_array(var->type);
         if (glsl_type_is_sampler(ut) || glsl_type_is_texture(ut) || glsl_type_is_image(ut))
            continue;
         var->data.driver_location = slot;
         const unsigned slots = static_cast<unsigned>(type_size_vec4(var->type, false));
         GxpUniform u;
         u.name = var->name ? var->name : ("u" + std::to_string(slot));
         u.sa_offset = slot * 4;
         u.type = param_type_from_glsl(var->type);
         if (glsl_type_is_array(var->type)) {
            const struct glsl_type *elem = glsl_get_array_element(var->type);
            u.array_size = glsl_get_length(var->type);
            u.components = static_cast<uint8_t>(glsl_get_vector_elements(elem));
            u.is_matrix = glsl_type_is_matrix(elem);
         } else if (glsl_type_is_matrix(var->type)) {
            u.components = static_cast<uint8_t>(glsl_get_vector_elements(var->type));
            u.array_size = glsl_get_matrix_columns(var->type);
            u.is_matrix = true;
         } else {
            u.components = static_cast<uint8_t>(std::max(1u, glsl_get_vector_elements(var->type)));
            u.array_size = 1;
            u.is_matrix = false;
         }
         gxp.uniforms.push_back(std::move(u));
         slot += slots;
      }
      if (slot > default_uniform_slots) {
         NIR_PASS(_, nir, nir_lower_io, nir_var_uniform, type_size_vec4, nir_lower_io_options(0));
         default_uniform_slots = slot;
      }
   }

   LowerDescState desc_st{opt.default_ubo, default_uniform_slots, nullptr};
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_descriptor_instr,
            nir_metadata_control_flow, &desc_st);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_ubo | nir_var_mem_ssbo,
            nir_address_format_32bit_index_offset);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_push_const,
            nir_address_format_32bit_offset);
   optimize_nir_basic(nir);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_push_and_default_ubo,
            nir_metadata_control_flow, &desc_st);
   if (desc_st.error) {
      fprintf(stderr, "sgx_gxp_cc: %s\n", desc_st.error);
      ralloc_free(nir);
      glsl_type_singleton_decref();
      return 1;
   }
   nir->num_uniforms = std::max(nir->num_uniforms, default_uniform_slots);

   {
      const nir_lower_tex_options tex_opts = {.lower_1d = true};
      NIR_PASS(_, nir, nir_lower_tex, &tex_opts);
   }

   LowerTexState tex_st{};
   NIR_PASS(_, nir, nir_shader_instructions_pass, lower_tex_derefs,
            nir_metadata_control_flow, &tex_st);
   if (tex_st.error) {
      fprintf(stderr, "sgx_gxp_cc: %s\n", tex_st.error);
      ralloc_free(nir);
      glsl_type_singleton_decref();
      return 1;
   }

   /* Sort VS attributes and VS/FS varyings deterministically in GXM order. */
   if (opt.stage == MESA_SHADER_VERTEX) {
      std::vector<nir_variable *> in_vars;
      nir_foreach_shader_in_variable(var, nir)
         in_vars.push_back(var);
      std::sort(in_vars.begin(), in_vars.end(),
                [](const nir_variable *a, const nir_variable *b) {
                   return a->data.location < b->data.location;
                });
      for (size_t i = 0; i < in_vars.size(); i++) {
         nir_variable *v = in_vars[i];
         const unsigned loc = (v->data.location >= VERT_ATTRIB_GENERIC0)
                                 ? (v->data.location - VERT_ATTRIB_GENERIC0)
                                 : static_cast<unsigned>(i);
         v->data.driver_location = loc;
         const uint8_t comps = static_cast<uint8_t>(std::max(1u, glsl_get_vector_elements(v->type)));
         const uint32_t res = loc * 4;
         gxp.attributes.push_back({v->name ? v->name : ("attr" + std::to_string(loc)),
                                   res, comps, param_type_from_glsl(v->type)});
         gxp.attrib_pa_regs |= ((1ull << comps) - 1ull) << res;
      }

      std::vector<nir_variable *> out_vars;
      nir_foreach_shader_out_variable(var, nir)
         out_vars.push_back(var);
      std::sort(out_vars.begin(), out_vars.end(),
                [](const nir_variable *a, const nir_variable *b) {
                   return varying_gxm_order(a->data.location) < varying_gxm_order(b->data.location);
                });
      for (size_t i = 0; i < out_vars.size(); i++)
         out_vars[i]->data.driver_location = static_cast<unsigned>(i);
   } else {
      std::vector<nir_variable *> in_vars;
      nir_foreach_shader_in_variable(var, nir)
         in_vars.push_back(var);
      std::sort(in_vars.begin(), in_vars.end(),
                [](const nir_variable *a, const nir_variable *b) {
                   return varying_gxm_order(a->data.location) < varying_gxm_order(b->data.location);
                });
      for (size_t i = 0; i < in_vars.size(); i++)
         in_vars[i]->data.driver_location = static_cast<unsigned>(i);

      nir_assign_io_var_locations(nir, nir_var_shader_out);
   }

   optimize_nir_basic(nir);
   /* Move read-only constant arrays (e.g. SizeLookup[12]) into nir->constant_data so the
    * backend can lower dynamic indexing via SGX543 index1 (sa[index1 + k]) instead of a
    * 26-instruction if-else / bcsel search tree. */
   NIR_PASS(_, nir, nir_opt_large_constants, glsl_get_natural_size_align_bytes, 16);
   {
      bool lowered = false;
      NIR_PASS(lowered, nir, nir_lower_indirect_derefs_to_if_else_trees,
               nir_var_function_temp, UINT32_MAX);
      if (lowered)
         optimize_nir_basic(nir);
   }
   NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_function_temp, nullptr);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

   /* Prepare NIR with SGX GXP passes (bounded peephole_select, no flat-varying split). */
   sgx_nir_prepare_gxp(nir);
   if (opt.dump_nir)
      nir_print_shader(nir, stderr);

   /* Build sgx_key for GXP mode. */
   sgx_key key{};
   key.stage = opt.stage == MESA_SHADER_VERTEX ? SGX_STAGE_VERTEX : SGX_STAGE_FRAGMENT;
   key.gxp_mode = true;
   key.gxp_frag_f16 = !opt.u8_out;
   key.gxp_fast_int = opt.fast_int;

   for (const auto &kv : opt.ubo_sizes) {
      if (kv.first + 1 < SGX_MAX_UBOS)
         key.gxp_ubo_size[kv.first + 1] = kv.second;
   }

   for (const auto &s : tex_st.samplers) {
      if (s.is_integer)
         key.tex.tex_kind[s.unit] = SGX_TEX_RAW_U8X4;
      else
         key.tex.tex_kind[s.unit] = SGX_TEX_NARROW;

      for (const auto &raw_spec : opt.raw_texes) {
         if (matches_sampler_spec(raw_spec, s.unit, s.name))
            key.tex.tex_kind[s.unit] = SGX_TEX_RAW;
      }
      if (key.gxp_fast_int && key.tex.tex_kind[s.unit] == SGX_TEX_NARROW)
         key.tex.tex_unorm |= 1u << s.unit;
      for (const auto &dim : opt.tex_sizes) {
         if (matches_sampler_spec(dim.target, s.unit, s.name)) {
            key.gxp_tex_width[s.unit] = dim.width;
            key.gxp_tex_height[s.unit] = dim.height;
         }
      }
   }
   /* Also apply numeric --tex-size / --raw-tex directly if passed by unit index. */
   for (const auto &dim : opt.tex_sizes) {
      char *endp = nullptr;
      unsigned long u = strtoul(dim.target.c_str(), &endp, 10);
      if (endp && *endp == '\0' && u < SGX_MAX_SAMPLERS) {
         key.gxp_tex_width[u] = dim.width;
         key.gxp_tex_height[u] = dim.height;
      }
   }

   if (opt.stage == MESA_SHADER_VERTEX) {
      for (const auto &a : gxp.attributes) {
         unsigned loc = a.resource / 4;
         if (loc < SGX_MAX_ATTRIBS)
            key.vs.attrib_components[loc] = a.components;
      }
   }

   /* Compile NIR -> USSE2 (retry with larger sa_reserve or spill if needed). */
   sgx_compile_options copts{};
   copts.print_ir = opt.print_ir || opt.verbose;
   const char *err = nullptr;
   sgx_shader *sh = nullptr;
   for (int attempt = 0; attempt < 3; attempt++) {
      nir_shader *work = nir_shader_clone(nullptr, nir);
      sh = sgx_compile(work, &key, &copts, &err);
      ralloc_free(work);
      if (sh)
         break;
      if (copts.sa_short > 0) {
         copts.sa_reserve = (copts.sa_reserve ? copts.sa_reserve : 16u) + copts.sa_short;
         continue;
      }
      if (copts.spill_short && !copts.spill) {
         copts.spill = true;
         continue;
      }
      break;
   }

   if (!sh) {
      fprintf(stderr, "sgx_gxp_cc: compile failed: %s\n", err ? err : "unknown error");
      ralloc_free(nir);
      glsl_type_singleton_decref();
      return 1;
   }

   /* Populate GxpProgram from sgx_shader output. */
   gxp.per_instance = sh->per_instance;
   gxp.uses_discard = sh->uses_kill;
   gxp.writes_depth = sh->writes_depth;
   gxp.pa_count = std::max(sh->num_pa, 1u);
   gxp.temp_count = sh->num_temps;
   gxp.uniform_floats = sh->gxp_uniform_floats;
   gxp.buffer_floats = std::max(sh->gxp_uniform_floats, sh->uniform_mem_slots * 4u);
   gxp.data_base = sh->gxp_data_base;
   gxp.data_size = (sh->num_sa > sh->gxp_data_base) ? (sh->num_sa - sh->gxp_data_base) : 0u;
   gxp.secondary_reg_count = std::max(sh->num_sa, sh->gxp_sec_regs);

   gxp.primary.assign(sh->code, sh->code + sh->num_instrs);
   if (sh->sec_code && sh->num_sec_instrs > 0)
      gxp.secondary.assign(sh->sec_code, sh->sec_code + sh->num_sec_instrs);
   gxp.phase_starts.clear();
   for (unsigned i = 0; i < sh->num_phases; i++)
      gxp.phase_starts.push_back(sh->phase_starts[i]);
   if (gxp.phase_starts.empty())
      gxp.phase_starts.push_back(0);
   gxp.binary_guid = fnv1a32(sh->code, sh->num_instrs * sizeof(uint64_t));

   /* Map SA words in ContainerData (>= gxp_data_base) into GXP tables. */
   uint32_t used_sampler_mask = 0;
   for (unsigned i = sh->gxp_data_base; i < sh->num_sa; i++) {
      const uint32_t data_off = i - sh->gxp_data_base;
      const sgx_sa_word &sw = sh->sa[i];
      switch (sw.kind) {
      case SGX_SA_LITERAL:
         gxp.literals.push_back({data_off, sw.value});
         break;
      case SGX_SA_SAMPLER: {
         const uint32_t unit = (sw.value & ~SGX_SA_FETCH) >> 2;
         const uint32_t word = sw.value & 3u;
         used_sampler_mask |= 1u << unit;
         gxp.dep_sampler_words.push_back({static_cast<uint16_t>(unit * 4 + word),
                                          static_cast<uint16_t>(data_off)});
         break;
      }
      case SGX_SA_UNIFORM_BASE:
         gxp.buffer_pointers.push_back({14, static_cast<uint16_t>(data_off), -4});
         break;
      case SGX_SA_UBO_BASE: {
         if (sw.value == 0 || sw.value > 14) {
            fprintf(stderr, "sgx_gxp_cc: UBO slot %u out of GXM range (1..14)\n", sw.value);
            sgx_shader_free(sh);
            ralloc_free(nir);
            glsl_type_singleton_decref();
            return 1;
         }
         gxp.buffer_pointers.push_back({static_cast<uint16_t>(sw.value - 1),
                                        static_cast<uint16_t>(data_off), -4});
         break;
      }
      default:
         fprintf(stderr, "sgx_gxp_cc: unsupported SA kind %u at sa%u in GXP mode\n",
                 sw.kind, i);
         sgx_shader_free(sh);
         ralloc_free(nir);
         glsl_type_singleton_decref();
         return 1;
      }
   }

   /* Map PDS non-dependent texture queries into GXP fragment table + sampler mask. */
   for (unsigned i = 0; i < sh->gxp_num_pds_tex; i++) {
      const sgx_pds_tex &pt = sh->gxp_pds_tex[i];
      used_sampler_mask |= 1u << pt.unit;
      gxp.pds_textures.push_back({
         pt.unit,
         static_cast<uint8_t>(pt.coord_slot - VARYING_SLOT_VAR0),
         pt.pa_words,
         pt.format,
      });
   }

   /* Prune unused default uniforms past the allocated Container 14 / default buffer extent,
    * and unused UBO blocks without a buffer pointer (keeps sceGxmProgramCheck happy). */
   gxp.uniforms.erase(
      std::remove_if(gxp.uniforms.begin(), gxp.uniforms.end(),
                     [&](const GxpUniform &u) { return u.sa_offset >= gxp.buffer_floats; }),
      gxp.uniforms.end());
   gxp.uniform_blocks.erase(
      std::remove_if(gxp.uniform_blocks.begin(), gxp.uniform_blocks.end(),
                     [&](const GxpUniformBlock &ub) {
                        for (const auto &bp : gxp.buffer_pointers)
                           if (bp.reside_buffer == ub.buffer_index)
                              return false;
                        return true;
                     }),
      gxp.uniform_blocks.end());

   for (const auto &s : tex_st.samplers) {
      if (!(used_sampler_mask & (1u << s.unit)))
         continue;
      GxpSampler gs;
      gs.name = s.name;
      gs.unit = s.unit;
      gs.type = (key.tex.tex_kind[s.unit] == SGX_TEX_RAW_U8X4 ||
                 key.tex.tex_kind[s.unit] == SGX_TEX_RAW)
                   ? ParamType::U32
                   : ParamType::F16;
      gs.components = 4;
      gxp.samplers.push_back(std::move(gs));
   }

   /* Populate VS outputs or FS interpolated inputs from sh->varyings. */
   if (gxp.vertex) {
      uint32_t out_regs = 4 + sh->num_varying_words;
      uint32_t vo1 = (out_regs << 24) | 0x1000u; /* POSITION */
      uint32_t vo2 = 0;
      for (unsigned i = 0; i < sh->num_varyings; i++) {
         const uint8_t slot = sh->varyings[i].slot;
         const uint8_t comps = sh->varyings[i].components;
         if (slot == VARYING_SLOT_COL0) {
            vo1 |= 0x0800u;
         } else if (slot == VARYING_SLOT_COL1) {
            vo1 |= 0x0400u;
         } else if (slot >= VARYING_SLOT_VAR0 && slot < VARYING_SLOT_VAR0 + 10) {
            const unsigned tc = slot - VARYING_SLOT_VAR0;
            const uint32_t bits = comps <= 2 ? 1u : (comps == 3 ? 3u : 7u);
            vo2 |= bits << (3u * tc);
         }
      }
      gxp.vertex_outputs1 = vo1;
      gxp.vertex_outputs2 = vo2;
   } else {
      for (unsigned i = 0; i < sh->num_varyings; i++) {
         const uint8_t slot = sh->varyings[i].slot;
         const uint8_t comps = sh->varyings[i].components;
         FragmentInput fi = FragmentInput::TexCoord0;
         if (slot == VARYING_SLOT_POS) {
            fi = FragmentInput::Position;
         } else if (slot == VARYING_SLOT_COL0) {
            fi = FragmentInput::Color0;
         } else if (slot == VARYING_SLOT_COL1) {
            fi = FragmentInput::Color1;
         } else if (slot >= VARYING_SLOT_VAR0 && slot < VARYING_SLOT_VAR0 + 10) {
            fi = static_cast<FragmentInput>(static_cast<uint32_t>(FragmentInput::TexCoord0) +
                                            (slot - VARYING_SLOT_VAR0));
         }
         gxp.inputs.push_back({fi, comps});
      }
   }

   std::vector<uint8_t> bytes = WriteGxp(gxp, opt.vitagl_header);

   if (opt.verbose || opt.print_ir) {
      fprintf(stderr,
              "sgx_gxp_cc: %s (%s) -> %zu bytes | instrs=%u phases=%zu pa=%u temps=%u sa=%u "
              "(c14=%u c19=%u lits=%zu samplers=%zu ubos=%zu)\n",
              opt.input_path.c_str(), gxp.vertex ? "VS" : "FS", bytes.size(),
              sh->num_instrs, gxp.phase_starts.size(), gxp.pa_count, gxp.temp_count,
              sh->num_sa, gxp.uniform_floats, gxp.data_size,
              gxp.literals.size(), gxp.samplers.size(), gxp.uniform_blocks.size());
      if (sh->disasm)
         fprintf(stderr, "%s", sh->disasm);
   }

   if (!opt.output_path.empty()) {
      FILE *out = fopen(opt.output_path.c_str(), "wb");
      if (!out) {
         fprintf(stderr, "sgx_gxp_cc: cannot write '%s': %s\n",
                 opt.output_path.c_str(), strerror(errno));
         sgx_shader_free(sh);
         ralloc_free(nir);
         glsl_type_singleton_decref();
         return 1;
      }
      if (fwrite(bytes.data(), 1, bytes.size(), out) != bytes.size()) {
         fprintf(stderr, "sgx_gxp_cc: short write to '%s'\n", opt.output_path.c_str());
         fclose(out);
         sgx_shader_free(sh);
         ralloc_free(nir);
         glsl_type_singleton_decref();
         return 1;
      }
      fclose(out);
   }

   sgx_shader_free(sh);
   ralloc_free(nir);
   glsl_type_singleton_decref();
   return 0;
}
