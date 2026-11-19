# Copyright (c) 2026 Shawn Chain
# SPDX-License-Identifier: MIT

pvr_native_sources = [
  'pvr_native_screen.c', 'pvr_native_drm.c', 'pvr_native_context.c',
  'pvr_native_clear.c', 'pvr_native_render.c', 'pvr_native_nir.c',
  'pvr_native_cdm.c', 'pvr_native_tess_nir.c', 'pvr_native_xfb.c',
  'pvr_native_blit_clip.c', 'pvr_native_robustness.c', 'pco_overlap_cube_wait.c',
]
pvr_native_includes = [inc_imagination, inc_gallium, inc_gallium_aux, inc_include, inc_compiler, inc_mesa, inc_src, libpowervr_pds_includes]
pvr_native_dependencies = [idep_pco_pygen, dep_csbgen, idep_vtn, idep_nir, idep_mesautil,
                            idep_pco_uscgen_programs_headers, idep_pdsc_precomp_programs_headers]
pvr_native_links = [libpowervr_compiler, libpowervr_common, libpowervr_uscgen, libpowervr_pds,
                    libpowervr_pdsc, libpowervr_pdsc_precomp]

if with_gallium_powervr
  if host_machine.system() != 'linux'
    error('The experimental PowerVR Gallium driver requires Linux DRM')
  endif
  libpowervr_gallium = static_library(
    'powervr_gallium',
    pvr_native_sources,
    include_directories : pvr_native_includes,
    dependencies : pvr_native_dependencies,
    c_args : ['-DHAVE_POWERVR'],
    gnu_symbol_visibility : 'hidden',
    install : false,
  )
  driver_powervr = declare_dependency(
    compile_args : '-DGALLIUM_POWERVR',
    link_args : ['-Wl,--wrap=pco_group_instrs', '-Wl,--wrap=st_init_extensions',
                 '-Wl,--wrap=_mesa_clip_blit'],
    link_with : [libpowervr_gallium] + pvr_native_links,
    dependencies : [idep_nir],
  )

  if with_egl and with_glvnd and with_platform_wayland
    shared_library(
      'expej_egl_desktop_damage',
      'pvr_egl_desktop_damage.c',
      include_directories : inc_include,
      dependencies : [dep_dl, dep_m],
      install : true,
      install_tag : 'runtime',
    )
  endif
endif
