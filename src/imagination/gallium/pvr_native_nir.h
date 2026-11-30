/* SPDX-License-Identifier: MIT */

/* Copyright (c) 2026 Shawn Chain (Expej modifications) */
#ifndef PVR_NATIVE_NIR_H
#define PVR_NATIVE_NIR_H

#include "pvr_native_render.h"
#include "pco/pco.h"
#include "util/format/u_formats.h"

struct pipe_blend_state;
struct pipe_poly_stipple;

nir_shader *pvr_native_pack_sample_channels(const nir_shader *source, uint32_t opaque_views,
                                            unsigned *rgb_slot, unsigned *red_slot, bool *needs_opaque);

struct pvr_native_vertex_constants {
   uint32_t mask;
   uint8_t components[PVR_NATIVE_VERTEX_STREAMS];
   uint32_t value[PVR_NATIVE_VERTEX_STREAMS][4];
};

nir_shader *pvr_native_inline_vertex_inputs(const nir_shader *vertex,
                                           const struct pvr_native_vertex_constants *constants);

struct pvr_native_constant_stage {
   uint32_t words[PVR_NATIVE_VERTEX_CONSTANT_DWORDS];
   bool known[PVR_NATIVE_VERTEX_CONSTANT_DWORDS];
};

struct pvr_native_varying_constants {
   unsigned count;
   uint32_t words[PVR_NATIVE_VERTEX_CONSTANT_DWORDS];
   BITSET_DECLARE(used, PVR_NATIVE_VERTEX_CONSTANT_DWORDS);
};

struct pvr_native_specialization {
   struct pvr_native_constant_stage vertex, fragment;
   const struct pvr_native_vertex_constants *mesh_inputs;
   struct pvr_native_varying_constants *varyings;
};

pco_shader *pvr_native_compile_color_load(pco_ctx *ctx, enum pipe_format format, bool volume);
pco_shader *pvr_native_compile_mrt_load(pco_ctx *ctx, const struct pvr_native_color_layout *layout,
                                        unsigned volume_mask);
pco_shader *pvr_native_compile_mrt_eot(pco_ctx *ctx, const struct pvr_device_info *info,
                                        unsigned attachment_count, unsigned spill_count,
                                        const uint64_t *tile_addresses);
pco_shader *pvr_native_compile_color_scale(pco_ctx *ctx, bool fixed_mip);
enum pvr_native_copy_coords { PVR_COPY_DIRECT, PVR_COPY_FLIP_Y, PVR_COPY_AFFINE };
pco_shader *pvr_native_compile_color_copy(pco_ctx *ctx, enum pvr_native_copy_coords coords);
pco_shader *pvr_native_compile_color_resolve(pco_ctx *ctx, enum pipe_format format, unsigned samples);
pco_shader *pvr_native_compile_color_ms_load(pco_ctx *ctx, enum pipe_format format, unsigned samples);

/* One RGBA8 render target and optional stage-local constants at buffer slot zero.
 * The input NIR remains owned by the caller.
 */
struct pvr_native_texture_usage {
   uint32_t vertex, fragment;
};

/* Sampler state which selects a shader variant, one bit per sampler.
 * lod_bias is set unless the sampler is used, bound and has no bias. */
struct pvr_native_sampler_modes {
   struct pvr_native_texture_usage lod_crossover, lod_bias;
};

enum {
   PVR_NATIVE_GS_OUTPUT_BYTES = 2304,
};

struct pvr_native_shader_resources {
   bool depth_clamp;
   struct pvr_native_texture_usage textures;
   struct pvr_native_texture_usage arrays, gathers;
   uint32_t vertex_ubos, geometry_ubos, fragment_ubos;
   uint32_t geometry_textures, geometry_arrays, geometry_gathers;
   unsigned geometry_texture_base, geometry_array_base, geometry_gather_base;
   unsigned geometry_vertices;
   bool vertex_ssbos, fragment_ssbos, geometry_segmented, geometry_instanced, bounded_geometry_replay;
   unsigned vertex_image_end, fragment_image_end;
   uint32_t vertex_images[PVR_NATIVE_IMAGES], fragment_images[PVR_NATIVE_IMAGES];
};

struct pvr_native_shadow_state {
   uint32_t scalar_rgb;
   uint16_t vertex[PVR_NATIVE_SAMPLERS];
   uint16_t geometry[PVR_NATIVE_SAMPLERS];
   uint16_t fragment[PVR_NATIVE_SAMPLERS];
};

unsigned pvr_native_geometry_vertex_limit(const nir_shader *shader);

static inline unsigned
pvr_native_xfb_triangle_vertices(const nir_shader *shader)
{
   return 3 * (MAX2(shader->info.gs.vertices_out, 2) - 2);
}

static inline unsigned
pvr_native_geometry_segment_vertices(const nir_shader *shader, unsigned limit)
{
   /* Use the available UVS allocation on each replay. Triangle strips
    * repeat two boundary vertices and must advance by an even count. */
   if (shader->info.gs.output_primitive == MESA_PRIM_TRIANGLE_STRIP)
      return limit & ~1u;
   return limit;
}

void pvr_native_lower_explicit_lod_crossover(nir_shader *shader, uint32_t samplers);
bool pvr_native_compile_graphics(pco_ctx *ctx, const nir_shader *vertex,
                                 const nir_shader *geometry, const nir_shader *fragment,
                                 bool geometry_query, bool ordered_xfb, bool layered, bool depth_clamp,
                             const enum pipe_format attributes[VERT_ATTRIB_MAX],
                             unsigned vertex_constant_dwords, unsigned fragment_constant_dwords,
                             const struct pipe_blend_state *blend,
                             const struct pvr_native_color_layout *color,
                             int texture_alpha, bool normalized_samples,
                             struct pvr_native_sampler_modes sampler_modes,
                             uint32_t single_level_filter,
                             const struct pvr_native_shadow_state *shadow,
                             bool clip_halfz, bool points, bool flip_point_coord, float fixed_point_size,
                             const struct pipe_poly_stipple *stipple,
                             const struct pvr_native_specialization *specialization,
                             bool preload_literals,
                             void *mem_ctx, pco_shader **vs, pco_shader **gs, pco_shader **fs,
                             struct pvr_native_shader_resources *resources);

bool pvr_native_compile_pair(pco_ctx *ctx, const nir_shader *vertex,
                             const nir_shader *fragment,
                             const enum pipe_format attributes[VERT_ATTRIB_MAX],
                             unsigned vertex_constant_dwords, unsigned fragment_constant_dwords,
                             const struct pipe_blend_state *blend,
                             const struct pvr_native_color_layout *color,
                             int texture_alpha, bool normalized_samples,
                             struct pvr_native_sampler_modes sampler_modes,
                             uint32_t single_level_filter,
                             const struct pvr_native_shadow_state *shadow,
                             bool clip_halfz, bool points, bool flip_point_coord, float fixed_point_size,
                             const struct pipe_poly_stipple *stipple,
                             const struct pvr_native_specialization *specialization,
                             bool preload_literals,
                             void *mem_ctx, pco_shader **vs, pco_shader **fs,
                             struct pvr_native_shader_resources *resources);

enum { PVR_NATIVE_COMPUTE_BUFFER_DWORDS = 4 * (PVR_NATIVE_UBO_COUNT + 2 + PVR_NATIVE_SSBO_COUNT),
       PVR_NATIVE_COMPUTE_SHARED_DWORDS = PVR_NATIVE_COMPUTE_BUFFER_DWORDS +
          PVR_NATIVE_IMAGE_DWORDS * PVR_NATIVE_IMAGES + 4 + 3 +
          PVR_NATIVE_SAMPLERS * (PVR_NATIVE_TEXTURE_STATE_DWORDS + PVR_NATIVE_SAMPLER_STATE_DWORDS + 3) + 3 + 3 };

struct pvr_native_compute_resources {
   uint32_t ubo[PVR_NATIVE_UBO_COUNT + 1];
   uint32_t ssbo[PVR_NATIVE_SSBO_COUNT];
   uint32_t image[PVR_NATIVE_IMAGES];
   uint32_t textures, arrays, gathers;
   unsigned texture_base, array_base, compare_base, gather_base;
};

struct _pco_cs_data;
pco_shader *pvr_native_compile_shared_init(pco_ctx *ctx, const struct _pco_cs_data *shared,
                                          unsigned usc_slots);
pco_shader *pvr_native_compile_compute(pco_ctx *ctx, const nir_shader *shader,
                                      struct pvr_native_compute_resources *resources,
                                      unsigned local_mem_dwords);

#endif
