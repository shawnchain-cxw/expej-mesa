/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/*
 * Copyright (c) 2026 Shawn Chain (Expej modifications)
 *
 * Transform feedback backport from Mesa merge request !44385.
 * Upstream contributions in this file by Simon Perretta.
 */

#ifndef PCO_DATA_H
#define PCO_DATA_H

/**
 * \file pco_data.h
 *
 * \brief PCO shader-specific data/compiler-driver interface.
 */

#include "common/pvr_limits.h"
#include "compiler/shader_enums.h"
#include "nir/nir_lower_blend.h"
#include "nir/nir_xfb_info.h"
#include "util/format/u_format.h"

#include <stdbool.h>

#define PCO_POINT_SAMPLER 0xffff
#define PCO_IA_SAMPLER 0xfffe
/* Use the auxiliary linear sampler for a native GL filtered lookup. */
#define PCO_TEX_USE_LINEAR_SAMPLER (1u << 0)
/* The bound sampler is known to have no LOD bias. */
#define PCO_TEX_ZERO_LOD_BIAS (1u << 1)

/* Standard raster sample locations, with x in the low nibble and y in the
 * high nibble of each sample byte. Coordinates are in sixteenths of a pixel.
 */
static inline uint32_t
pco_native_packed_sample_positions(unsigned samples)
{
   switch (samples) {
   case 1: return 0x88;
   case 2: return 0x44cc;
   case 4: return 0xeaa26e26;
   default: UNREACHABLE("Unsupported native sample count");
   }
}

/* Compiler-specific forward-declarations. */
typedef struct _pco_shader pco_shader;

/** Generic range struct. */
typedef struct _pco_range {
   unsigned start;
   unsigned count;
   union {
      unsigned stride;
      unsigned offset;
   };
} pco_range;

/** PCO vertex shader-specific data. */
typedef struct _pco_vs_data {
   bool omit_default_point_size;
   unsigned uniform_input_words; /** Draw parameters supplied by the native VS DMA. */
   unsigned uniform_preamble_offset, uniform_preamble_temps;
   pco_range uniform_results; /** Shared words produced after the DMA completes. */
   bool writes_uvs_inputs;

   /** Attributes/input mappings. */
   pco_range attribs[VERT_ATTRIB_MAX];

   enum pipe_format attrib_formats[VERT_ATTRIB_MAX];

   /** Varyings/output mappings. */
   pco_range varyings[VARYING_SLOT_MAX];

   unsigned clip_count;
   unsigned cull_count;

   nir_xfb_info *xfb_info;

   unsigned f32_smooth; /** Number of F32 linear varyings. */
   unsigned f32_flat; /** Number of F32 flat varyings. */
   unsigned f32_npc; /** Number of F32 NPC varyings. */

   unsigned f16_smooth; /** Number of F16 linear varyings. */
   unsigned f16_flat; /** Number of F16 flat varyings. */
   unsigned f16_npc; /** Number of F16 NPC varyings. */

   unsigned vtxouts; /** How many vertex outputs are written to. */
} pco_vs_data;

enum pco_front_face_op {
   PCO_FRONT_FACE_OP_NOP,
   PCO_FRONT_FACE_OP_SWAP,
   PCO_FRONT_FACE_OP_TRUE,
   PCO_FRONT_FACE_OP_FALSE,
};

/** PCO fragment shader-specific data. */
typedef struct _pco_fs_data {
   /** Varyings/input mappings. */
   pco_range varyings[VARYING_SLOT_MAX];

   /** Results/output mappings. */
   pco_range outputs[FRAG_RESULT_MAX];

   /** If outputs are to be placed in tile buffers. */
   uint8_t output_tile_buffers;

   /** Fragment output formats. */
   enum pipe_format output_formats[FRAG_RESULT_MAX];

   /** On-chip input attachment mappings. */
   pco_range ias_onchip[8];

   /** On-chip input attachment formats. */
   enum pipe_format ia_formats[8];

   uint8_t ia_tile_buffers;
   uint8_t ia_has_stencil;

   unsigned num_tile_buffers;

   pco_range meta;
   pco_range depth_range;
   bool viewport_depth_clamp;
   bool depth_clamp_zero_one;

   gl_frag_result z_replicate;

   /* Blend options. */
   nir_lower_blend_options blend_opts;
   pco_range blend_consts;
   uint8_t blend_consts_needed;

   uint16_t rasterization_samples;
   bool frag_coord_pixel_center;
   bool native_iterated_sampling;
   bool native_packed_color_blend;
   bool native_pixel_merge_safe;
   bool native_checked_rgba_blend;
   unsigned uniform_preamble_offset; /** Zero when no fragment preamble. */

   /* Unspecified state remains dynamic, including non-Vulkan callers. */
   struct {
      bool alpha_to_coverage_known;
      bool alpha_to_one_known;
      bool alpha_to_one;
      bool sample_mask_known;
      bool ignore_sample_mask_out;
      uint16_t sample_mask;
   } static_state;

   pco_range tile_buffers;

   pco_range sample_locations;

   gl_varying_slot view_index_slot;

   struct {
      bool w; /** Whether the shader uses pos.w. */
      bool z; /** Whether the shader uses pos.z */
      bool pntc; /** Whether the shader uses point coord. */
      bool phase_change; /** Whether the shader does a phase change. */
      bool fbfetch; /** Whether the shader fetches from the framebuffer. */
      bool depth_feedback;
      bool discard;
      bool early_frag;
      bool sample_shading;
      bool sample_locations;
      bool alpha_to_coverage;
      bool olchk_skip;
   } uses;

   struct {
      bool color_write_enable;
   } meta_present;
   bool pixel_merge_allowed;
} pco_fs_data;

/** PCO compute shader-specific data. */
typedef struct _pco_cs_data {
   unsigned workgroup_size[3]; /** Workgroup size. */

   pco_range shmem;
   unsigned local_mem_dwords;
   unsigned global_shmem_bytes;
   unsigned global_shmem_base;
   bool zero_shmem;
   bool zero_global_shmem;
} pco_cs_data;

/** PCO image descriptor metadata. */
enum pco_image_meta {
   PCO_IMAGE_META_LAYER_SIZE,
   PCO_IMAGE_META_BUFFER_ELEMS,
   PCO_IMAGE_META_Z_SLICE,
   PCO_IMAGE_META_PCK_INFO,

   PCO_IMAGE_META_COUNT,
};

/* High bit of PCO_IMAGE_META_PCK_INFO for native Gallium storage images. */
#define PCO_IMAGE_META_NATIVE_BOUND (1U << 31)
/* Two-dimensional integer views reuse the buffer-only size word. A positive
 * value is a byte pitch; a negative value encodes the tiled square's side. */
#define PCO_IMAGE_META_2D_LAYOUT PCO_IMAGE_META_BUFFER_ELEMS

/** PCO sampler descriptor metadata. */
enum pco_sampler_meta {
   PCO_SAMPLER_META_COMPARE_OP,
   PCO_SAMPLER_META_RSVD0,
   PCO_SAMPLER_META_RSVD1,
   PCO_SAMPLER_META_RSVD2,

   PCO_SAMPLER_META_COUNT,
};

/** PCO descriptor binding data. */
typedef struct _pco_binding_data {
   pco_range range; /** Descriptor location range. */
   bool used; /** Whether the descriptor binding is used by the shader. */

   /** Whether the descriptor binding is a combined image sampler. */
   bool is_img_smp;

   /** Ordinary immutable-at-record-time UBO descriptor, eligible for PDS
    * preloading. Dynamic, inline and descriptor-indexing bindings stay off.
    */
   bool can_preload_ubo;
   unsigned descriptor_count; /** Declared descriptor array bound. */
} pco_binding_data;

/** PCO descriptor set data. */
typedef struct _pco_descriptor_set_data {
   pco_range range; /** Descriptor location range. */
   pco_range dynamic_range; /** Dynamic descriptor location range. */

   unsigned binding_count; /** Number of bindings. */
   pco_binding_data *bindings; /** Descriptor set bindings. */

   bool used; /** Whether the descriptor set is used by the shader. */
} pco_descriptor_set_data;

/** PCO push constant data. */
typedef struct _pco_push_const_data {
   pco_range range; /** Push constant range. */

   unsigned used;
} pco_push_const_data;

#define PCO_MAX_UBO_PRELOADS 4U
#define PCO_UBO_PRELOAD_MAX_DWORDS 64U
#define PCO_UBO_PRELOAD_TOTAL_DWORDS 128U

/** A UBO range copied by PDS at GPU execution time, never by the CPU. */
typedef struct _pco_ubo_preload {
   unsigned desc_set;
   unsigned binding;
   unsigned elem;
   unsigned offset; /** First dword in the descriptor's buffer range. */
   unsigned count;
   unsigned start; /** First shared register, allocated by the driver. */
} pco_ubo_preload;

#define PCO_DEFAULT_LITERAL_DWORDS 16U
#define PCO_MAX_FS_LITERAL_DWORDS 32U

/** PCO common data. */
typedef struct _pco_common_data {
   /** System value mappings. */
   pco_range sys_vals[SYSTEM_VALUE_MAX];

   /** Descriptor set data. */
   pco_descriptor_set_data desc_sets[PVR_MAX_DESCRIPTOR_SETS];

   /** Push constant data. */
   pco_push_const_data push_consts;

   pco_range point_sampler;
   pco_range ia_sampler;

   unsigned temps; /** Number of allocated temp registers. */
   unsigned vtxins; /** Number of allocated vertex input registers. */
   unsigned interns; /** Number of allocated internal registers. */

   unsigned spilled_temps;
   pco_range spill_info; /* addr_lo, addr_hi, block_size */

   unsigned scratch;
   pco_range scratch_info; /* addr_lo, addr_hi, block_size */

   unsigned coeffs; /** Number of allocated coefficient registers. */
   unsigned shareds; /** Number of allocated shared registers. */

   pco_ubo_preload ubo_preloads[PCO_MAX_UBO_PRELOADS];
   unsigned num_ubo_preloads;

   /* Exact immutable bits, uploaded once per pipeline and read through PDS.
    * Capacity is approved by the driver before any SHARED access is emitted.
    */
   pco_range fs_literals; /* Also used for native vertex uploads. */
   unsigned fs_literal_capacity;
   uint32_t fs_literal_values[PCO_MAX_FS_LITERAL_DWORDS];

   unsigned entry_offset; /** Offset of the shader entrypoint. */

   struct {
      bool atomics; /** Whether the shader uses atomics. */
      bool barriers; /** Whether the shader uses barriers. */
      bool side_effects; /** Whether the shader has side effects. */
      bool empty; /** Whether the shader is empty. */
      bool point_sampler; /** Whether the shader uses a point sampler. */
      bool ia_sampler; /** Does the shader use an input attachment sampler? */
      bool usclib; /** Does the shader use usclib functions? */
   } uses;

   bool robust_buffer_access;
   bool robust_uniform_buffer_access;
   bool robust_storage_buffer_access;
   bool variable_storage_buffer_pointers;
   bool robust_image_access;
   bool null_descriptor;
   bool image_2d_view_of_3d;
   bool native_texture_fetch;
   bool multiview;
} pco_common_data;

/** PCO shader data. */
typedef struct _pco_data {
   union {
      pco_vs_data vs;
      pco_fs_data fs;
      pco_cs_data cs;
   };

   pco_common_data common;
} pco_data;

/** PCO precompiled shader data. */
typedef struct PACKED _pco_precomp_data {
   uint8_t temps;
   uint8_t vtxins;

   uint16_t coeffs : 12;
   uint16_t shareds : 12;

   uint16_t size_dwords;

   uint8_t pad[1];

   uint16_t scratch_dwords;
   uint16_t scratch_base;

   uint32_t binary[];
} pco_precomp_data;
static_assert(sizeof(pco_precomp_data) == 12, "pco_precomp_data must be dword aligned");

pco_precomp_data pco_get_precomp_data(pco_shader *shader);

struct pvr_stats pco_get_pvr_stats(pco_shader *shader);
#endif /* PCO_DATA_H */
