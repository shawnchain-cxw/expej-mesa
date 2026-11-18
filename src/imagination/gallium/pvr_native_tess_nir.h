/* SPDX-License-Identifier: MIT */
/* Copyright (c) 2026 Shawn Chain */
#ifndef PVR_NATIVE_TESS_NIR_H
#define PVR_NATIVE_TESS_NIR_H

#include "pvr_native_render.h"
#include "compiler/shader_enums.h"

typedef struct nir_shader nir_shader;

enum {
   PVR_NATIVE_TESS_DATA = PVR_NATIVE_SSBO_COUNT - 1,
   PVR_NATIVE_TESS_COORDS = PVR_NATIVE_SSBO_COUNT - 2,
   PVR_NATIVE_TESS_OFFSETS = PVR_NATIVE_SSBO_COUNT - 3,
   PVR_NATIVE_TESS_VERTEX = PVR_NATIVE_SSBO_COUNT - 4,
   PVR_NATIVE_TESS_INPUT_INDEX = PVR_NATIVE_SSBO_COUNT - 5,
   PVR_NATIVE_TESS_VERTEX_WORDS = VARYING_SLOT_MAX * 4,
   PVR_NATIVE_TESS_PATCH_WORDS = 8 + MAX_VARYING * 4,
   PVR_NATIVE_TESS_MAX_PATCH_VERTICES = 32,
};

nir_shader *pvr_native_tess_capture(const nir_shader *vs, unsigned first_vertex, unsigned vertices_per_instance);
nir_shader *pvr_native_tess_control(const nir_shader *tcs, unsigned patch_vertices,
                                   unsigned index_size, unsigned index_offset, unsigned first_index,
                                   unsigned patches_per_instance, unsigned vertices_per_instance);
nir_shader *pvr_native_tess_evaluate(const nir_shader *tes, unsigned tcs_vertices, unsigned patches_per_instance);

#endif
