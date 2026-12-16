/*
 * Copyright © 2026 Willi Ye / Azahar Emulator Project
 * SPDX-License-Identifier: GPL-2.0-or-later
 *
 * Generic SceGxmProgram (GXP) container serializer for USSE2 programs
 * produced by libpsp2sgx_compiler. Derived from Azahar's console-verified
 * gxp_writer and generalized for arbitrary SPIR-V/NIR reflection metadata.
 */
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace SgxGxp {

enum class FragmentInput : uint32_t {
   TexCoord0 = 0x0,
   TexCoord1 = 0x1,
   TexCoord2 = 0x2,
   TexCoord3 = 0x3,
   TexCoord4 = 0x4,
   TexCoord5 = 0x5,
   TexCoord6 = 0x6,
   TexCoord7 = 0x7,
   TexCoord8 = 0x8,
   TexCoord9 = 0x9,
   Color0 = 0xA,
   Color1 = 0xB,
   Fog = 0xC,
   Position = 0xD,
};

enum class ParamType : uint8_t {
   F32 = 0,
   F16 = 1,
   C10 = 2,
   U32 = 3,
   S32 = 4,
   U16 = 5,
   S16 = 6,
   U8 = 7,
   S8 = 8,
   Aggregate = 9,
};

struct GxpInput {
   FragmentInput input;
   uint8_t components; /* 1..4 */
};

struct GxpPdsTexture {
   uint8_t unit;        /* TEXUNITn 0..15 */
   uint8_t coord_index; /* 0..9 = TEXCOORD0..9 */
   uint8_t pa_words;    /* 1 (raw u32), 2 (f16x4), or 4 (f32x4) */
   uint8_t format;      /* 0=f32x4 (0x30), 1=f16x4 (0x20), 2=raw u32 (0x40) */
};

struct GxpAttribute {
   std::string name;
   uint32_t resource; /* first PA register (4 * location) */
   uint8_t components = 4;
   ParamType type = ParamType::F32;
};

struct GxpUniform {
   std::string name;
   uint32_t sa_offset; /* register offset inside ContainerDefaultUniforms (14) */
   uint8_t components; /* 1..4 */
   uint32_t array_size;
   ParamType type = ParamType::F32;
   bool is_matrix = false;
};

struct GxpUniformBlock {
   std::string name;
   uint16_t buffer_index; /* 0..13 (libgxm BUFFER[n]) */
};

struct GxpBufferPointer {
   uint16_t reside_buffer;    /* 0..13 for named UBO, 14 for default uniform buffer */
   uint16_t ldst_base_offset; /* SA offset within ContainerData (19) */
   int32_t ldst_base_value;   /* -4 for lda32.fetchN */
};

struct GxpSampler {
   std::string name;
   uint32_t unit; /* TEXUNITn, 0..15 */
   ParamType type = ParamType::F32;
   uint8_t components = 4;
};

struct GxpLiteral {
   uint32_t data_sa_offset; /* SA offset within ContainerData (19) */
   uint32_t value;
};

struct GxpDepSamplerWord {
   uint16_t unit_word;      /* unit * 4 + k (k in 0..3) */
   uint16_t data_sa_offset; /* SA offset within ContainerData (19) */
};

struct GxpProgram {
   bool vertex = false;
   bool per_instance = false;
   bool uses_discard = false;
   bool writes_depth = false;
   ParamType frag_output_type = ParamType::F16;

   uint32_t pa_count = 0;
   uint32_t temp_count = 0;
   uint32_t uniform_floats = 0;      /* Container 14 size in SAs */
   uint32_t buffer_floats = 0;       /* total default uniform buffer size in floats */
   uint32_t data_base = 0;           /* Container 19 base SA */
   uint32_t data_size = 0;           /* Container 19 size in SAs */
   uint32_t secondary_reg_count = 0; /* total SA registers allocated */

   uint64_t attrib_pa_regs = 0;
   uint32_t vertex_outputs1 = 0;
   uint32_t vertex_outputs2 = 0;

   std::vector<GxpInput> inputs;
   std::vector<GxpPdsTexture> pds_textures;
   std::vector<GxpAttribute> attributes;
   std::vector<GxpUniform> uniforms;
   std::vector<GxpUniformBlock> uniform_blocks;
   std::vector<GxpSampler> samplers;

   std::vector<GxpLiteral> literals;
   std::vector<GxpDepSamplerWord> dep_sampler_words;
   std::vector<GxpBufferPointer> buffer_pointers;

   std::vector<uint32_t> phase_starts{0};
   std::vector<uint64_t> primary;
   std::vector<uint64_t> secondary;

   uint32_t binary_guid = 0;
   uint32_t source_guid = 0;
};

std::vector<uint8_t> WriteGxp(const GxpProgram &program, bool vitagl_header = false);

} // namespace SgxGxp
