# Copyright © 2026 Willi Ye
# SPDX-License-Identifier: MIT

files_psp2sgx = files(
  'psp2sgx_bo.c',
  'psp2sgx_bo.h',
  'psp2sgx_context.c',
  'psp2sgx_context.h',
  'psp2sgx_compute.c',
  'psp2sgx_draw.c',
  'psp2sgx_etc2.c',
  'psp2sgx_etc2.h',
  'psp2sgx_fence.c',
  'psp2sgx_fence.h',
  'psp2sgx_formats.c',
  'psp2sgx_formats.h',
  'psp2sgx_job.c',
  'psp2sgx_job.h',
  'psp2sgx_pds.c',
  'psp2sgx_pds.h',
  'psp2sgx_program.c',
  'psp2sgx_query.c',
  'psp2sgx_ptla.c',
  'psp2sgx_ptla.h',
  'psp2sgx_render.c',
  'psp2sgx_render.h',
  'psp2sgx_resource.c',
  'psp2sgx_resource.h',
  'psp2sgx_screen.c',
  'psp2sgx_so.c',
  'psp2sgx_screen.h',
  'psp2sgx_state.c',
  'psp2sgx_state.h',
)

# psp2sgx_kernel.c is the only file that talks to the kernel; the host tests
# (device/sony/vita/gpu/tests/mesa) link libpsp2sgx with a model of the
# kernel in its place.
libpsp2sgx = static_library(
  'psp2sgx',
  files_psp2sgx,
  include_directories : [
    inc_src, inc_include, inc_gallium, inc_gallium_aux, inc_gallium_drivers,
  ],
  gnu_symbol_visibility : 'hidden',
  dependencies : [dep_libdrm, idep_nir_headers, idep_mesautil, idep_psp2sgx_compiler],
)

psp2sgx_kernel_deps = [dep_libdrm, idep_mesautil]
if with_platform_android
  psp2sgx_kernel_deps += dep_android    # cutils, for the trace slices
endif

libpsp2sgx_kernel = static_library(
  'psp2sgx_kernel',
  files('psp2sgx_kernel.c'),
  include_directories : [
    inc_src, inc_include, inc_gallium, inc_gallium_aux, inc_gallium_drivers,
  ],
  gnu_symbol_visibility : 'hidden',
  dependencies : psp2sgx_kernel_deps,
)

driver_psp2sgx = declare_dependency(
  compile_args : '-DGALLIUM_PSP2SGX',
  link_with : [libpsp2sgxwinsys, libpsp2sgx, libpsp2sgx_kernel],
  dependencies : idep_nir,
)
