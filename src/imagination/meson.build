# Copyright © 2022 Imagination Technologies Ltd.
# SPDX-License-Identifier: MIT

# Copyright (c) 2026 Shawn Chain (Expej modifications)

imagination_c_args = cc.get_supported_arguments(
  '-Werror=pointer-arith',
)

inc_imagination = include_directories([
  '.',
  'common',
  'include',
])

if with_imagination_vk or with_tools.contains('imagination')
  subdir('common')
  subdir('csbgen')
  subdir('pco')
endif

if with_imagination_vk
  subdir('pdsc')
  subdir('vulkan')

  if with_tools.contains('drm-shim')
    subdir('drm-shim')
  endif
endif
