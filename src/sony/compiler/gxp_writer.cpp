/*
 * Copyright © 2026 Willi Ye / Azahar Emulator Project
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
#include "gxp_writer.h"

#include <algorithm>
#include <cstring>

namespace SgxGxp {

namespace {

constexpr uint32_t HeaderSize = 0x9c;
constexpr uint32_t FieldSize = 0x08;
constexpr uint32_t FieldBinaryGuid = 0x0c;
constexpr uint32_t FieldSourceGuid = 0x10;
constexpr uint32_t FieldProgramFlags = 0x14;
constexpr uint32_t FieldBufferFlags = 0x18;
constexpr uint32_t FieldTexunitFlags0 = 0x1c;
constexpr uint32_t FieldTexunitFlags1 = 0x20;
constexpr uint32_t FieldParameterCount = 0x24;
constexpr uint32_t FieldParametersOffset = 0x28;
constexpr uint32_t FieldVaryingsOffset = 0x2c;
constexpr uint32_t FieldPrimaryRegCount = 0x30;
constexpr uint32_t FieldSecondaryRegCount = 0x32;
constexpr uint32_t FieldTempRegCount1 = 0x34;
constexpr uint32_t FieldPhaseCount = 0x3a;
constexpr uint32_t FieldPrimaryInstrCount = 0x3c;
constexpr uint32_t FieldPrimaryOffset = 0x40;
constexpr uint32_t FieldSecondaryInstrCount = 0x44;
constexpr uint32_t FieldSecondaryOffset = 0x48;
constexpr uint32_t FieldSecondaryOffsetEnd = 0x4c;
constexpr uint32_t FieldDataBufferCount = 0x5c;
constexpr uint32_t FieldDefaultUniformBufferCount = 0x64;
constexpr uint32_t FieldLiteralBufferDataOffset = 0x68;
constexpr uint32_t FieldCompilerVersion = 0x6c;
constexpr uint32_t FieldLiteralsCount = 0x70;
constexpr uint32_t FieldLiteralsOffset = 0x74;
constexpr uint32_t FieldUniformBufferCount = 0x78;
constexpr uint32_t FieldUniformBufferOffset = 0x7c;
constexpr uint32_t FieldDependentSamplerCount = 0x80;
constexpr uint32_t FieldDependentSamplerOffset = 0x84;
constexpr uint32_t FieldTextureBufferDependentSamplerOffset = 0x8c;
constexpr uint32_t FieldContainerCount = 0x90;
constexpr uint32_t FieldContainerOffset = 0x94;
constexpr uint32_t FieldSamplerQueryInfoOffset = 0x98;

constexpr uint8_t MajorVersion = 1;
constexpr uint8_t MinorVersion = 5;
constexpr uint16_t SdkVersion = 0x350;
constexpr uint32_t CompilerVersion = 0x33dc0;

constexpr uint32_t FlagFragment = 1u << 0;
constexpr uint32_t FlagNonDependentTex = 0x0800;
constexpr uint32_t FlagIterators = 0x1000;
constexpr uint32_t FlagIteratorsPresent = 0x4;
constexpr uint32_t FlagAlways = 0x180000;
constexpr uint32_t FlagDiscardUsed = 1u << 3;
constexpr uint32_t FlagDepthUsed = 1u << 4;
constexpr uint32_t FlagVertexAlways = 0x190000;
constexpr uint32_t FlagPerInstance = 1u << 1;

constexpr uint32_t TexunitNonDependent = 1;
constexpr uint32_t TexunitDependent = 2;

constexpr uint16_t ContainerDefaultUniforms = 14;
constexpr uint16_t ContainerData = 19;

constexpr uint8_t CategoryAttribute = 0;
constexpr uint8_t CategoryUniform = 1;
constexpr uint8_t CategorySampler = 2;
constexpr uint8_t CategoryUniformBuffer = 4;
constexpr uint8_t SemanticSampler = 1;

class Writer {
public:
   std::vector<uint8_t> out;

   uint32_t Size() const { return static_cast<uint32_t>(out.size()); }
   void Pad(uint32_t n) { out.insert(out.end(), n, 0); }
   void AlignTo(uint32_t a) {
      while (out.size() % a != 0)
         out.push_back(0);
   }
   void U8(uint8_t v) { out.push_back(v); }
   void U16(uint16_t v) {
      out.push_back(static_cast<uint8_t>(v));
      out.push_back(static_cast<uint8_t>(v >> 8));
   }
   void U32(uint32_t v) {
      for (int i = 0; i < 4; i++)
         out.push_back(static_cast<uint8_t>(v >> (i * 8)));
   }
   void U64(uint64_t v) {
      for (int i = 0; i < 8; i++)
         out.push_back(static_cast<uint8_t>(v >> (i * 8)));
   }
   void PatchU16(uint32_t at, uint16_t v) {
      out[at] = static_cast<uint8_t>(v);
      out[at + 1] = static_cast<uint8_t>(v >> 8);
   }
   void PatchU32(uint32_t at, uint32_t v) {
      for (int i = 0; i < 4; i++)
         out[at + i] = static_cast<uint8_t>(v >> (i * 8));
   }
   void PatchOffset(uint32_t field, uint32_t target) { PatchU32(field, target - field); }
};

uint32_t
VaryingDescriptor(const GxpProgram &program, size_t index)
{
   const auto &input = program.inputs[index];
   uint32_t info = 0x0c00000f | (static_cast<uint32_t>(input.input) << 12) |
                   (static_cast<uint32_t>(input.components - 1) << 22);
   if (input.input == FragmentInput::Color0 || input.input == FragmentInput::Color1)
      info |= 0x00100000;
   if (index + 1 == program.inputs.size())
      info |= 0x02000000;
   return info;
}

} // namespace

std::vector<uint8_t>
WriteGxp(const GxpProgram &program, bool vitagl_header)
{
   Writer w;
   w.out.reserve(1024);

   w.out.insert(w.out.end(), {'G', 'X', 'P', '\0'});
   w.U8(MajorVersion);
   w.U8(MinorVersion);
   w.U16(SdkVersion);
   w.Pad(HeaderSize - w.Size());

   uint32_t flags = FlagFragment | FlagAlways;
   if (program.vertex) {
      flags = FlagVertexAlways | (program.per_instance ? FlagPerInstance : 0);
   } else {
      if (!program.inputs.empty())
         flags |= FlagIterators | FlagIteratorsPresent;
      if (!program.pds_textures.empty())
         flags |= FlagNonDependentTex;
      if (program.uses_discard)
         flags |= FlagDiscardUsed;
      if (program.writes_depth)
         flags |= FlagDepthUsed;
   }
   w.PatchU32(FieldBinaryGuid, program.binary_guid);
   w.PatchU32(FieldSourceGuid, program.source_guid);
   w.PatchU32(FieldProgramFlags, flags);

   uint32_t buffer_flags = 0;
   const bool has_uniforms = program.uniform_floats != 0;
   if (has_uniforms)
      buffer_flags |= 1u << (ContainerDefaultUniforms * 2);
   for (const auto &bp : program.buffer_pointers) {
      if (bp.reside_buffer <= ContainerDefaultUniforms)
         buffer_flags |= 1u << (bp.reside_buffer * 2 + 1);
   }
   w.PatchU32(FieldBufferFlags, buffer_flags);

   uint32_t texunit_flags0 = 0;
   uint32_t texunit_flags1 = 0;
   for (const auto &pt : program.pds_textures) {
      if (pt.unit < 8)
         texunit_flags0 |= TexunitNonDependent << (pt.unit * 4);
      else if (pt.unit < 16)
         texunit_flags1 |= TexunitNonDependent << ((pt.unit - 8) * 4);
   }
   for (const auto &sw : program.dep_sampler_words) {
      const uint32_t unit = sw.unit_word >> 2;
      if (unit < 8)
         texunit_flags0 |= TexunitDependent << (unit * 4);
      else if (unit < 16)
         texunit_flags1 |= TexunitDependent << ((unit - 8) * 4);
   }
   w.PatchU32(FieldTexunitFlags0, texunit_flags0);
   w.PatchU32(FieldTexunitFlags1, texunit_flags1);

   w.PatchU16(FieldPrimaryRegCount, static_cast<uint16_t>(program.pa_count));
   const uint32_t sec_regs =
      std::max(program.data_base + program.data_size, program.secondary_reg_count);
   w.PatchU16(FieldSecondaryRegCount, static_cast<uint16_t>(sec_regs));
   w.PatchU32(FieldDataBufferCount, program.data_size);
   w.PatchU32(FieldLiteralsCount, static_cast<uint32_t>(program.literals.size()));
   w.PatchU32(FieldTempRegCount1, program.temp_count);
   w.PatchU16(FieldPhaseCount, static_cast<uint16_t>(program.phase_starts.size()));
   w.PatchU32(FieldPrimaryInstrCount, static_cast<uint32_t>(program.primary.size()));
   w.PatchU32(FieldSecondaryInstrCount, static_cast<uint32_t>(program.secondary.size()));
   w.PatchU32(FieldDefaultUniformBufferCount,
              std::max(program.uniform_floats, program.buffer_floats));
   w.PatchU32(FieldCompilerVersion, CompilerVersion);

   /* --- varyings --- */
   w.PatchOffset(FieldVaryingsOffset, w.Size());
   if (program.vertex) {
      w.U64(program.attrib_pa_regs);
      w.U64(0);
      w.U32(program.vertex_outputs1);
      w.U32(program.vertex_outputs2);
      w.U32(0);
      w.U16(0);
      w.U16(0);
   } else {
      w.Pad(8);
      w.U8(0); /* fragment_output_start = pa0 */
      w.U8(0);
      w.U8(static_cast<uint8_t>(program.frag_output_type));
      w.U8(4);
      w.U16(static_cast<uint16_t>(program.inputs.size() + program.pds_textures.size()));
      w.U16(static_cast<uint16_t>(program.pds_textures.size()));
      w.U32(4); /* descriptors follow immediately */
      for (size_t i = 0; i < program.inputs.size(); i++) {
         const auto &input = program.inputs[i];
         w.U32(VaryingDescriptor(program, i));
         w.U32(0);
         w.U32(static_cast<uint32_t>(input.components - 1) << 4);
         w.U32(0);
      }
      for (size_t i = 0; i < program.pds_textures.size(); i++) {
         const auto &pt = program.pds_textures[i];
         uint32_t w0 = 0x0000f100u | (static_cast<uint32_t>(pt.coord_index) & 0xfu);
         if (i + 1 == program.pds_textures.size())
            w0 |= 0x00000800u;
         const uint32_t w2 = static_cast<uint32_t>(pt.pa_words - 1) << 6;
         const uint32_t w3 = pt.format == 2 ? 0x40u : (pt.format == 1 ? 0x20u : 0x30u);
         w.U32(w0);
         w.U32(pt.unit);
         w.U32(w2);
         w.U32(w3);
      }
   }

   /* --- secondary program, phase table, primary program --- */
   const uint32_t secondary_at = w.Size();
   w.PatchOffset(FieldSecondaryOffset, secondary_at);
   for (const uint64_t word : program.secondary)
      w.U64(word);
   w.PatchOffset(FieldSecondaryOffsetEnd, w.Size());
   for (const uint32_t start : program.phase_starts)
      w.U32(start);
   w.PatchOffset(FieldPrimaryOffset, w.Size());
   for (const uint64_t word : program.primary)
      w.U64(word);

   /* --- literals: (SA offset inside ContainerData, raw u32) --- */
   w.PatchOffset(FieldLiteralsOffset, w.Size());
   for (const auto &lit : program.literals) {
      w.U32(lit.data_sa_offset);
      w.U32(lit.value);
   }

   /* --- dependent samplers --- */
   const uint32_t samplers_at = w.Size();
   w.PatchOffset(FieldDependentSamplerOffset, samplers_at);
   w.PatchOffset(FieldLiteralBufferDataOffset, samplers_at);
   w.PatchU32(FieldDependentSamplerCount, static_cast<uint32_t>(program.dep_sampler_words.size()));
   for (const auto &sw : program.dep_sampler_words) {
      w.U16(sw.unit_word);
      w.U16(sw.data_sa_offset);
   }

   /* --- containers --- */
   const uint32_t containers_at = w.Size();
   uint32_t container_count = 0;
   if (has_uniforms) {
      w.U16(ContainerDefaultUniforms);
      w.U16(0);
      w.U16(0);
      w.U16(static_cast<uint16_t>(program.uniform_floats));
      container_count++;
   }
   if (program.data_size != 0) {
      w.U16(ContainerData);
      w.U16(0);
      w.U16(static_cast<uint16_t>(program.data_base));
      w.U16(static_cast<uint16_t>(program.data_size));
      container_count++;
   }
   w.PatchU32(FieldContainerCount, container_count);
   w.PatchOffset(FieldContainerOffset, containers_at);
   w.PatchOffset(FieldTextureBufferDependentSamplerOffset, containers_at);

   /* --- uniform buffer pointer info (SceGxmUniformBufferInfo) --- */
   uint32_t buffer_info_at = 0;
   if (!program.buffer_pointers.empty()) {
      buffer_info_at = w.Size();
      for (const auto &bp : program.buffer_pointers) {
         w.U16(bp.reside_buffer);
         w.U16(bp.ldst_base_offset);
         w.U32(static_cast<uint32_t>(bp.ldst_base_value));
      }
      w.PatchU32(FieldUniformBufferCount, static_cast<uint32_t>(program.buffer_pointers.size()));
   }

   /* --- parameter table --- */
   const uint32_t params_at = w.Size();
   const uint32_t param_count = static_cast<uint32_t>(
      program.attributes.size() + program.uniforms.size() +
      program.uniform_blocks.size() + program.samplers.size());
   w.PatchU32(FieldParameterCount, param_count);
   w.PatchOffset(FieldParametersOffset, params_at);

   std::vector<uint32_t> name_fields;
   std::vector<uint32_t> matrix_param_indices;
   uint32_t param_idx = 0;

   for (const auto &a : program.attributes) {
      name_fields.push_back(w.Size());
      w.U32(0);
      w.U16(static_cast<uint16_t>(CategoryAttribute |
                                  (static_cast<uint16_t>(a.type) << 4) |
                                  (static_cast<uint16_t>(a.components) << 8)));
      w.U8(0);
      w.U8(0);
      w.U32(1);
      w.U32(a.resource);
      param_idx++;
   }
   for (const auto &u : program.uniforms) {
      if (u.is_matrix)
         matrix_param_indices.push_back(param_idx);
      name_fields.push_back(w.Size());
      w.U32(0);
      w.U16(static_cast<uint16_t>(CategoryUniform |
                                  (static_cast<uint16_t>(u.type) << 4) |
                                  (static_cast<uint16_t>(u.components) << 8) |
                                  (ContainerDefaultUniforms << 12)));
      w.U8(0);
      w.U8(0);
      w.U32(u.array_size);
      w.U32(u.sa_offset);
      param_idx++;
   }
   for (const auto &ub : program.uniform_blocks) {
      name_fields.push_back(w.Size());
      w.U32(0);
      w.U16(static_cast<uint16_t>(CategoryUniformBuffer |
                                  (static_cast<uint16_t>(ParamType::Aggregate) << 4)));
      w.U8(0);
      w.U8(0);
      w.U32(1);
      w.U32(ub.buffer_index);
      param_idx++;
   }
   for (const auto &s : program.samplers) {
      name_fields.push_back(w.Size());
      w.U32(0);
      w.U16(static_cast<uint16_t>(CategorySampler |
                                  (static_cast<uint16_t>(s.type) << 4) |
                                  (static_cast<uint16_t>(s.components) << 8)));
      w.U8(SemanticSampler);
      w.U8(0);
      w.U32(1);
      w.U32(s.unit);
      param_idx++;
   }

   /* --- sampler query info (32 bytes when samplers are present) --- */
   if (!program.samplers.empty()) {
      w.PatchOffset(FieldSamplerQueryInfoOffset, w.Size());
      uint16_t units[16]{};
      for (const auto &s : program.samplers)
         units[s.unit & 15] = 0x0301;
      for (const uint16_t u : units)
         w.U16(u);
   }

   /* --- parameter names --- */
   size_t name_index = 0;
   const auto put_name = [&](const std::string &name) {
      const uint32_t field = name_fields[name_index++];
      w.PatchU32(field, w.Size() - field);
      w.out.insert(w.out.end(), name.begin(), name.end());
      w.U8(0);
   };
   for (const auto &a : program.attributes)
      put_name(a.name);
   for (const auto &u : program.uniforms)
      put_name(u.name);
   for (const auto &ub : program.uniform_blocks)
      put_name(ub.name);
   for (const auto &s : program.samplers)
      put_name(s.name);

   w.PatchOffset(FieldUniformBufferOffset,
                 !program.buffer_pointers.empty() ? buffer_info_at : params_at);

   w.PatchU32(FieldSize, w.Size());
   w.AlignTo(4);

   if (!vitagl_header)
      return w.out;

   /* vitaGL unserialize_shader expects [u32 matrix_count][u32 idx...][GXP\0...] */
   Writer wrapped;
   wrapped.out.reserve(w.out.size() + 4 * (matrix_param_indices.size() + 1));
   wrapped.U32(static_cast<uint32_t>(matrix_param_indices.size()));
   for (uint32_t idx : matrix_param_indices)
      wrapped.U32(idx);
   wrapped.out.insert(wrapped.out.end(), w.out.begin(), w.out.end());
   return wrapped.out;
}

} // namespace SgxGxp
