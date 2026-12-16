# Copyright © 2026 Willi Ye
# SPDX-License-Identifier: MIT

# The USSE backend (GPL-2.0-or-later): the encoder and the IR with its passes.
# It reports what it cannot encode by exception.
libpsp2sgx_usse = static_library(
  'psp2sgx_usse',
  files(
    'usse/usse_bits.h',
    'usse/usse_enc.h',
    'usse/usse_encoder.cpp',
    'usse/usse_encoder.h',
    'usse/usse_ir.cpp',
    'usse/usse_ir.h',
  ),
  cpp_args : ['-fexceptions'],
  gnu_symbol_visibility : 'hidden',
)

# NIR to USSE programs, for either driver
libpsp2sgx_compiler = static_library(
  'psp2sgx_compiler',
  files(
    'sgx_compiler.h',
    'sgx_nir.c',
    'sgx_nir_gs.c',
    'sgx_nir_tess.c',
    'sgx_usse.c',
    'sgx_usse.h',
    'sgx_vec.cpp',
  ),
  include_directories : [inc_src, inc_include, inc_gallium, inc_gallium_aux],
  cpp_args : ['-fexceptions'],
  gnu_symbol_visibility : 'hidden',
  link_with : libpsp2sgx_usse,
  dependencies : [idep_nir_headers, idep_mesautil],
)

idep_psp2sgx_compiler = declare_dependency(
  include_directories : include_directories('.'),
  link_with : libpsp2sgx_compiler,
)

if with_tools.contains('sony')
  sgx_gxp_cc = executable(
    'sgx_gxp_cc',
    files(
      'gxp_writer.h',
      'gxp_writer.cpp',
      'sgx_gxp_cc.cpp',
    ),
    include_directories : [inc_src, inc_include, inc_gallium, inc_gallium_aux],
    cpp_args : ['-fexceptions'],
    dependencies : [dep_m, idep_psp2sgx_compiler, idep_vtn, idep_nir, idep_mesautil],
    install : true,
  )
endif
