# Copyright © 2026 Willi Ye
# SPDX-License-Identifier: MIT

sgxv_entrypoints = custom_target(
  'sgxv_entrypoints',
  input : [vk_entrypoints_gen, vk_api_xml],
  output : ['sgxv_entrypoints.h', 'sgxv_entrypoints.c'],
  command : [
    prog_python, '@INPUT0@', '--xml', '@INPUT1@', '--proto', '--weak',
    '--out-h', '@OUTPUT0@', '--out-c', '@OUTPUT1@', '--prefix', 'sgxv',
    '--beta', with_vulkan_beta.to_string()
  ],
  depend_files : vk_entrypoints_gen_depend_files,
)

libvulkan_psp2sgx = shared_library(
  'vulkan_psp2sgx',
  [
    files(
      'sgxv_cmd_buffer.c',
      'sgxv_descriptor.c',
      'sgxv_device.c',
      'sgxv_execute.c',
      'sgxv_formats.c',
      'sgxv_objects.c',
      'sgxv_physical_device.c',
      'sgxv_pipeline.c',
      'sgxv_private.h',
      'sgxv_shader.c',
    ),
    sgxv_entrypoints,
  ],
  include_directories : [inc_include, inc_src, inc_gallium, inc_gallium_aux,
                         include_directories('../../gallium/drivers/psp2sgx')],
  link_with : [libvulkan_wsi, libpsp2sgx, libpsp2sgx_kernel, libgallium],
  dependencies : [
    dep_libdrm,
    idep_mesautil,
    idep_nir,
    idep_psp2sgx_compiler,
    idep_vulkan_runtime,
    idep_vulkan_util,
    idep_vulkan_wsi,
  ],
  link_args : [vulkan_icd_link_args, ld_args_build_id, ld_args_bsymbolic, ld_args_gc_sections],
  link_depends : vulkan_icd_link_depends,
  gnu_symbol_visibility : 'hidden',
  install : true,
)
