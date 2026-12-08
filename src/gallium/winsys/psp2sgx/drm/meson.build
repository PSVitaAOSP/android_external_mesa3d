# Copyright © 2026 Willi Ye
# SPDX-License-Identifier: MIT

libpsp2sgxwinsys = static_library(
  'psp2sgxwinsys',
  files('psp2sgx_drm_winsys.c'),
  include_directories : [
    inc_src, inc_include, inc_gallium, inc_gallium_aux, inc_gallium_drivers,
  ],
  gnu_symbol_visibility : 'hidden',
  dependencies : [dep_libdrm, idep_mesautil],
)
