/*
 * Copyright © 2025 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/*
 * Copyright (c) 2026 Shawn Chain (Expej modifications)
 */

/**
 * \file pco_nir_tex.c
 *
 * \brief PCO NIR texture/image/sampler lowering passes.
 */

#include "hwdef/rogue_hw_defs.h"
#include "nir.h"
#include "nir_builder.h"
#include "nir_builtin_builder.h"
#include "pco.h"
#include "pco_builder.h"
#include "pco_common.h"
#include "pco_internal.h"
#include "pco_usclib.h"
#include "pvr_iface.h"
#include "util/macros.h"

#include <assert.h>
#include <stdbool.h>
#include <stdio.h>

#define __pvr_address_type pvr_dev_addr_t
#include "csbgen/rogue/texstate.h"
#undef __pvr_address_type

struct state {
   pco_data *data;
   pco_ctx *ctx;
   nir_component_mask_t components_read;
};

static inline nir_def *get_src_def(nir_tex_instr *tex,
                                   nir_tex_src_type src_type)
{
   int src_idx = nir_tex_instr_src_index(tex, src_type);
   return src_idx >= 0 ? tex->src[src_idx].src.ssa : NULL;
}

/**
 * \brief Lowers a basic texture query (no sampling required).
 *
 * \param[in] b NIR builder.
 * \param[in] tex NIR texture instruction.
 * \param[in] tex_state Texture state words.
 * \return The replacement/lowered def.
 */
static nir_def *lower_tex_query_basic(nir_builder *b,
                                      nir_tex_instr *tex,
                                      nir_def *tex_state,
                                      nir_def *tex_meta,
                                      pco_data *data)
{
   switch (tex->op) {
   case nir_texop_query_levels:
      data->common.uses.usclib = true;
      return usclib_tex_state_levels(b, tex_state);

   case nir_texop_texture_samples:
      data->common.uses.usclib = true;
      return usclib_tex_state_samples(b, tex_state);

   case nir_texop_txs: {
      if (tex->sampler_dim == GLSL_SAMPLER_DIM_BUF) {
         assert(tex->def.num_components == 1);
         assert(!tex->is_array);

         return nir_channel(b, tex_meta, PCO_IMAGE_META_BUFFER_ELEMS);
      }

      nir_def *num_comps = nir_imm_int(b, tex->def.num_components);
      nir_def *dim = nir_imm_int(b, tex->sampler_dim);
      nir_def *is_array = nir_imm_bool(b, tex->is_array);
      nir_def *is_image = nir_imm_bool(b, false);
      nir_def *lod = get_src_def(tex, nir_tex_src_lod);
      nir_def *size_comps = usclib_tex_state_size(b,
                                                  tex_state,
                                                  num_comps,
                                                  dim,
                                                  is_array,
                                                  is_image,
                                                  lod);

      data->common.uses.usclib = true;

      return nir_trim_vector(b, size_comps, tex->def.num_components);
   }

   default:
      break;
   }

   UNREACHABLE("");
}

static inline enum pco_dim to_pco_dim(enum glsl_sampler_dim dim)
{
   switch (dim) {
   case GLSL_SAMPLER_DIM_1D:
   case GLSL_SAMPLER_DIM_BUF:
      return PCO_DIM_1D;

   case GLSL_SAMPLER_DIM_2D:
   case GLSL_SAMPLER_DIM_MS:
   case GLSL_SAMPLER_DIM_SUBPASS:
   case GLSL_SAMPLER_DIM_SUBPASS_MS:
      return PCO_DIM_2D;

   case GLSL_SAMPLER_DIM_3D:
   case GLSL_SAMPLER_DIM_CUBE:
      return PCO_DIM_3D;

   /* case GLSL_SAMPLER_DIM_RECT: */
   /* case GLSL_SAMPLER_DIM_EXTERNAL: */
   default:
      break;
   }

   UNREACHABLE("");
}

static nir_def *lower_tex_query_lod(nir_builder *b,
                                    nir_def *coords,
                                    nir_def *smp_coeffs,
                                    pco_smp_params *params,
                                    pco_data *data,
                                    pco_ctx *ctx)
{
   nir_def *lod_dval_post_clamp =
      nir_channel(b, smp_coeffs, ROGUE_SMP_COEFF_LOD_DVAL_POST_CLAMP);
   nir_def *lod_dval_pre_clamp =
      nir_channel(b, smp_coeffs, ROGUE_SMP_COEFF_LOD_DVAL_PRE_CLAMP);
   nir_def *tfrac_post_clamp =
      nir_channel(b, smp_coeffs, ROGUE_SMP_COEFF_TFRAC_POST_CLAMP);
   nir_def *tfrac_pre_clamp =
      nir_channel(b, smp_coeffs, ROGUE_SMP_COEFF_TFRAC_PRE_CLAMP);

   /* Unpack. */
   lod_dval_post_clamp = nir_fmul_imm(b, lod_dval_post_clamp, 255.0f);
   lod_dval_pre_clamp = nir_fmul_imm(b, lod_dval_pre_clamp, 255.0f);

   tfrac_post_clamp = nir_fmul_imm(b, tfrac_post_clamp, 255.0f);
   tfrac_pre_clamp = nir_fmul_imm(b, tfrac_pre_clamp, 255.0f);

   /* Scale. */
   tfrac_post_clamp = nir_fdiv_imm(b, tfrac_post_clamp, 256.0f);
   tfrac_pre_clamp = nir_fdiv_imm(b, tfrac_pre_clamp, 256.0f);

   if (PVR_HAS_QUIRK(ctx->dev_info, 74056)) {
      lod_dval_post_clamp =
         usclib_tex_lod_dval_post_clamp_resource_to_view_space(
            b,
            params->tex_state,
            params->smp_state,
            lod_dval_post_clamp);

      data->common.uses.usclib = true;
   }

   /* Calculate coord deltas. */
   nir_def *coord_deltas = nir_imm_int(b, 0);
   for (unsigned c = 0; c < coords->num_components; ++c) {
      nir_def *coord = nir_channel(b, coords, c);
      coord_deltas = nir_fadd(b,
                              coord_deltas,
                              nir_fadd(b,
                                       nir_fabs(b, nir_ddx(b, coord)),
                                       nir_fabs(b, nir_ddy(b, coord))));
   }

   nir_def *lod_comps[2] = {
      [0] = nir_fadd(b, lod_dval_post_clamp, tfrac_post_clamp),
      [1] = nir_fadd(
         b,
         nir_fadd_imm(b, tfrac_pre_clamp, -128.0f),
         nir_fcsel(b, coord_deltas, lod_dval_pre_clamp, nir_imm_float(b, 0.0f))),
   };

   return nir_vec(b, lod_comps, ARRAY_SIZE(lod_comps));
}

static inline unsigned process_coords(nir_builder *b,
                                      bool is_array,
                                      bool coords_are_float,
                                      nir_def *coords,
                                      nir_def **float_coords,
                                      nir_def **int_coords,
                                      nir_def **float_array_index,
                                      nir_def **int_array_index)
{
   unsigned num_comps = coords->num_components;

   *float_coords = coords_are_float ? coords : nir_i2f32(b, coords);
   *int_coords = !coords_are_float ? coords : nir_f2i32(b, coords);
   *float_array_index = NULL;
   *int_array_index = NULL;

   if (!is_array)
      return num_comps;

   *float_array_index = nir_channel(b, *float_coords, num_comps - 1);
   *int_array_index = coords_are_float
                         ? nir_f2i32_rtne(b, *float_array_index)
                         : nir_channel(b, *int_coords, num_comps - 1);

   *float_coords = nir_trim_vector(b, *float_coords, num_comps - 1);
   *int_coords = nir_trim_vector(b, *int_coords, num_comps - 1);

   return num_comps - 1;
}

static inline bool tex_src_is_float(nir_tex_instr *tex,
                                    nir_tex_src_type src_type)
{
   int src_idx = nir_tex_instr_src_index(tex, src_type);
   assert(src_idx >= 0);
   return nir_tex_instr_src_type(tex, src_idx) == nir_type_float;
}

nir_intrinsic_instr *pco_emit_nir_smp(nir_builder *b, pco_smp_params *params)
{
   nir_def *comps[NIR_MAX_VEC_COMPONENTS];
   unsigned count = 0;
   pco_smp_flags smp_flags = {
      .dim = to_pco_dim(params->sampler_dim),
      .fcnorm = nir_alu_type_get_base_type(params->dest_type) == nir_type_float,
      .nncoords = params->nncoords,
      .lod_mode = PCO_LOD_MODE_NORMAL,
      .integer = params->int_mode,
   };

   /* Emit coords (excluding array component if present). */
   for (unsigned c = 0; c < params->coords->num_components; ++c)
      comps[count++] = nir_channel(b, params->coords, c);

   /* Emit projector (if present). */
   if (params->proj) {
      comps[count++] = params->proj;
      smp_flags.proj = true;
   }

   /* Emit hardware array component (if present). */
   if (params->array_index) {
      comps[count++] = params->array_index;
      smp_flags.array = true;
   }

   /* Emit LOD (if present). */
   bool lod_present = false;
   assert(!!params->lod_ddx == !!params->lod_ddy);
   assert((!!params->lod_bias + !!params->lod_replace + !!params->lod_ddx) < 2);
   if (params->lod_bias) {
      lod_present = true;
      comps[count++] = params->lod_bias;

      smp_flags.pplod = true;
      smp_flags.lod_mode = PCO_LOD_MODE_BIAS;
   } else if (params->lod_replace) {
      lod_present = true;
      comps[count++] = params->lod_replace;

      smp_flags.pplod = true;
      smp_flags.lod_mode = PCO_LOD_MODE_REPLACE;
   } else if (params->lod_ddx) {
      lod_present = true;

      for (unsigned c = 0; c < params->lod_ddx->num_components; ++c) {
         comps[count++] = nir_channel(b, params->lod_ddx, c);
         comps[count++] = nir_channel(b, params->lod_ddy, c);
      }

      smp_flags.lod_mode = PCO_LOD_MODE_GRADIENTS;
   }

   /* Emit address override (if present). */
   assert(!!params->addr_lo == !!params->addr_hi);
   if (params->addr_lo) {
      /* Set a per-pixel lod bias of 0 if none has been set yet. */
      if (!lod_present) {
         comps[count++] = nir_imm_int(b, 0);
         smp_flags.pplod = true;
         smp_flags.lod_mode = PCO_LOD_MODE_BIAS;
         lod_present = true;
      }

      comps[count++] = params->addr_lo;
      comps[count++] = params->addr_hi;

      smp_flags.tao = true;
   }

   /* Emit lookup options (if present). */
   if (params->offset || params->ms_index) {
      nir_def *lookup = nir_imm_int(b, 0);

      if (params->offset) {
         const unsigned packed_offset_start[] = { ROGUE_SMP_LOOKUP_U_OFF_START,
                                                  ROGUE_SMP_LOOKUP_V_OFF_START,
                                                  ROGUE_SMP_LOOKUP_W_OFF_START };
         const unsigned packed_offset_size[] = { ROGUE_SMP_LOOKUP_U_OFF_BITS,
                                                 ROGUE_SMP_LOOKUP_V_OFF_BITS,
                                                 ROGUE_SMP_LOOKUP_W_OFF_BITS };

         for (unsigned c = 0; c < params->offset->num_components; ++c) {
            lookup = nir_bitfield_insert(b,
                                         lookup,
                                         nir_channel(b, params->offset, c),
                                         nir_imm_int(b, packed_offset_start[c]),
                                         nir_imm_int(b, packed_offset_size[c]));
         }

         smp_flags.soo = true;
      }

      if (params->ms_index) {
         lookup =
            nir_bitfield_insert(b,
                                lookup,
                                params->ms_index,
                                nir_imm_int(b, ROGUE_SMP_LOOKUP_MS_NUM_START),
                                nir_imm_int(b, ROGUE_SMP_LOOKUP_MS_NUM_BITS));

         smp_flags.sno = true;
      }

      comps[count++] = lookup;
   }

   /* Emit write data (if present). */
   if (params->write_data) {
      for (unsigned c = 0; c < params->write_data->num_components; ++c)
         comps[count++] = nir_channel(b, params->write_data, c);

      smp_flags.wrt = true;
   }

   /* Pad out the rest of the data words. */
   assert(count <= NIR_MAX_VEC_COMPONENTS);

   nir_def *undef = nir_undef(b, 1, 32);
   for (unsigned c = count; c < ARRAY_SIZE(comps); ++c)
      comps[c] = undef;

   nir_def *smp_data = nir_vec(b, comps, ARRAY_SIZE(comps));

   if (params->sample_coeffs) {
      assert(!params->sample_raw);
      assert(!params->sample_components);
      assert(!params->write_data);

      nir_def *def = nir_smp_coeffs_pco(b,
                                        smp_data,
                                        params->tex_state,
                                        params->smp_state,
                                        .smp_flags_pco = smp_flags._,
                                        .range = count);

      return nir_def_as_intrinsic(def);
   }

   if (params->sample_raw) {
      assert(!params->sample_coeffs);
      assert(!params->sample_components);
      assert(!params->write_data);

      nir_def *def = nir_smp_raw_pco(b,
                                     smp_data,
                                     params->tex_state,
                                     params->smp_state,
                                     .smp_flags_pco = smp_flags._,
                                     .range = count);

      return nir_def_as_intrinsic(def);
   }

   if (params->write_data) {
      assert(!params->sample_coeffs);
      assert(!params->sample_raw);
      assert(!params->sample_components);

      return nir_smp_write_pco(b,
                               smp_data,
                               params->tex_state,
                               params->smp_state,
                               .smp_flags_pco = smp_flags._,
                               .range = count);
   }

   assert(!params->sample_coeffs);
   assert(!params->sample_raw);
   assert(!params->write_data);

   if (!params->sample_components)
      params->sample_components = 4;

   nir_def *def = nir_smp_pco(b,
                              params->sample_components,
                              smp_data,
                              params->tex_state,
                              params->smp_state,
                              .smp_flags_pco = smp_flags._,
                              .range = count);

   return nir_def_as_intrinsic(def);
}

static nir_def *
lower_tex_gather(nir_builder *b, nir_tex_instr *tex, nir_def *raw_data)
{
   assert(!nir_tex_instr_has_explicit_tg4_offsets(tex));

#define TG4_SEL(sample) (((sample) * 4) + tex->component)
   unsigned swiz[] = { TG4_SEL(2), TG4_SEL(3), TG4_SEL(1), TG4_SEL(0) };
#undef TG4_SEL

   return nir_swizzle(b, raw_data, swiz, ARRAY_SIZE(swiz));
}

static nir_def *lower_tex_shadow(nir_builder *b,
                                 nir_def *data,
                                 nir_def *comparator,
                                 nir_def *compare_op)
{
   nir_def *result_comps[NIR_MAX_VEC_COMPONENTS];

   for (unsigned u = 0; u < data->num_components; ++u) {
      result_comps[u] =
         nir_alphatst_pco(b, nir_channel(b, data, u), comparator, compare_op);
   }

   return nir_vec(b, result_comps, data->num_components);
}

/* SMP returns a prefix of the formatted/swizzled sample result. Record
 * permission to omit the trailing alpha only when every original NIR user
 * proves it unread. Keep the full SSA result and allocation until encoding.
 */
static unsigned filtered_sample_components(nir_shader *shader,
                                           nir_tex_instr *tex,
                                           const pco_smp_params *params,
                                           nir_component_mask_t read)
{
   unsigned components = tex->def.num_components;
   if (shader->info.stage != MESA_SHADER_FRAGMENT || shader->info.internal ||
       tex->op != nir_texop_tex || tex->sampler_dim != GLSL_SAMPLER_DIM_2D ||
       tex->is_array || tex->is_shadow || tex->is_sparse ||
       tex->texture_non_uniform || tex->sampler_non_uniform ||
       tex->coord_components != 2 || components != 4 ||
       tex->def.bit_size != 32 || tex->dest_type != nir_type_float32 ||
       params->sampler_dim != GLSL_SAMPLER_DIM_2D || params->int_mode ||
       params->nncoords || params->proj || params->array_index ||
       params->lod_bias || params->lod_replace || params->lod_ddx ||
       params->lod_ddy || params->addr_lo || params->addr_hi ||
       params->offset || params->ms_index || params->write_data ||
       params->sample_raw || params->sample_coeffs)
      return components;

   for (unsigned s = 0; s < tex->num_srcs; ++s) {
      switch (tex->src[s].src_type) {
      case nir_tex_src_coord:
      case nir_tex_src_backend1:
      case nir_tex_src_backend2:
         break;
      default:
         return components;
      }
   }

   return read && !(read & BITFIELD_BIT(3)) ? 3 : components;
}

static nir_def *
fetch_in_bounds(nir_builder *b, nir_tex_instr *tex, nir_def *state, nir_def *meta)
{
   nir_def *coords = get_src_def(tex, nir_tex_src_coord);
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_BUF)
      return nir_ult(b, coords, nir_channel(b, meta, PCO_IMAGE_META_BUFFER_ELEMS));

   nir_def *lod = get_src_def(tex, nir_tex_src_lod);
   nir_def *valid = nir_imm_true(b);
   if (lod) {
      valid = nir_ult(b, lod, usclib_tex_state_levels(b, state));
      lod = nir_bcsel(b, valid, lod, nir_imm_int(b, 0));
   } else {
      lod = nir_imm_int(b, 0);
   }

   unsigned components = coords->num_components;
   nir_def *size = usclib_tex_state_size(b, state, nir_imm_int(b, components),
                                       nir_imm_int(b, tex->sampler_dim),
                                       nir_imm_bool(b, tex->is_array),
                                       nir_imm_false(b), lod);
   size = nir_trim_vector(b, size, components);
   valid = nir_iand(b, valid, nir_ball(b, nir_ult(b, coords, size)));

   nir_def *sample = get_src_def(tex, nir_tex_src_ms_index);
   if (sample)
      valid = nir_iand(b, valid, nir_ult(b, sample, usclib_tex_state_samples(b, state)));

   return valid;
}

/* The Rogue TPU reports the fractional LOD before truncating it for
 * trilinear filtering. With sampler bias enabled, retain that precision by
 * filtering the two adjacent mips separately and blending their results.
 *
 * Restrict this to isotropic 2D filtering with integer LOD clamps. A
 * fractional clamp can itself cause an endpoint sample to blend two mips.
 */
static nir_def *
lower_native_biased_mip_filter(nir_builder *b,
                               pco_smp_params *params,
                               bool implicit_lod)
{
   nir_def *word0 = nir_channel(b, params->smp_state, 0);
   nir_def *word1 = nir_channel(b, params->smp_state, 1);
   /* SAMPLER_WORD0 packs biased Q5.8 DADJUST followed by two Q4.6 clamps. */
   nir_def *fixed_bias = nir_iadd_imm(b, nir_iand_imm(b, word0, 0x1fff), -4095);
   nir_def *min_fixed = nir_iand_imm(b, nir_ushr_imm(b, word0, 13), 0x3ff);
   nir_def *max_fixed = nir_ior(b, nir_ushr_imm(b, word0, 23),
                                nir_ishl_imm(b, nir_iand_imm(b, word1, 1), 9));
   nir_def *min_lod = nir_fmul_imm(b, nir_u2f32(b, min_fixed), 1.0f / 64.0f);
   nir_def *max_lod = nir_fmul_imm(b, nir_u2f32(b, max_fixed), 1.0f / 64.0f);
   nir_def *mip_linear = nir_ine_imm(b, nir_iand_imm(b, word1, BITFIELD_BIT(8)), 0);
   /* ANISOCTL and NON_NORMALIZED_COORDS occupy bits 1–3 and 17 here. */
   nir_def *isotropic_normalized = nir_ieq_imm(b,
      nir_iand_imm(b, word1, BITFIELD_RANGE(1, 3) | BITFIELD_BIT(17)), 0);
   nir_def *integer_clamps = nir_ieq_imm(b,
      nir_iand_imm(b, nir_ior(b, min_fixed, max_fixed), 63), 0);
   nir_def *eligible = nir_iand(b, mip_linear, isotropic_normalized);
   eligible = nir_iand(b, eligible, integer_clamps);
   eligible = nir_iand(b, eligible, nir_ine_imm(b, fixed_bias, 0));

   /* LOD zero is the boundary between magnification and minification.
    * Their spatial filters must agree when used to reconstruct a blend.
    */
   nir_def *mag = nir_iand_imm(b, nir_ushr_imm(b, word1, 4), 3);
   nir_def *min = nir_iand_imm(b, nir_ushr_imm(b, word1, 6), 3);
   eligible = nir_iand(b, eligible, nir_ieq(b, mag, min));

   /* This branch depends only on sampler state and is uniform for the draw.
    * Keep zero-bias samples on the original path, including GLES samplers.
    */
   nir_push_if(b, eligible);
   nir_def *bias = nir_fmul_imm(b, nir_i2f32(b, fixed_bias), 1.0f / 256.0f);
   nir_def *lod;
   nir_def *ddx = NULL;
   nir_def *ddy = NULL;
   if (implicit_lod) {
      pco_smp_params footprint = *params;
      footprint.sample_coeffs = true;
      footprint.sample_components = 0;
      nir_def *coeffs = &pco_emit_nir_smp(b, &footprint)->def;
      nir_def *whole = nir_channel(b, coeffs, ROGUE_SMP_COEFF_LOD_DVAL_PRE_CLAMP);
      nir_def *fraction = nir_channel(b, coeffs, ROGUE_SMP_COEFF_TFRAC_PRE_CLAMP);
      whole = nir_fadd_imm(b, nir_fround_even(b, nir_fmul_imm(b, whole, 255.0f)), -128.0f);
      fraction = nir_fmul_imm(b, nir_fround_even(b, nir_fmul_imm(b, fraction, 255.0f)),
                             1.0f / 256.0f);
      lod = nir_fadd(b, whole, fraction);
      ddx = nir_ddx_fine(b, params->coords);
      ddy = nir_ddy_fine(b, params->coords);
   } else {
      lod = nir_fadd(b, params->lod_replace, bias);
   }

   nir_def *clamped = nir_fclamp(b, lod, min_lod, max_lod);
   nir_def *base = nir_ffloor(b, clamped);
   nir_def *frac = nir_fadd(b, clamped, nir_fneg(b, base));
   pco_smp_params level = *params;
   nir_def *a;
   if (implicit_lod) {
      /* Convert a change in log2 LOD to a scale factor on the footprint.
       * Adding it to the per-pixel bias can overflow before DADJUST is added.
       */
      nir_def *lower_bias = nir_fadd(b, params->lod_bias, nir_fadd(b, base, nir_fneg(b, lod)));
      nir_def *scale = nir_fexp2(b, lower_bias);
      level.lod_bias = NULL;
      level.lod_ddx = nir_fmul(b, ddx, scale);
      level.lod_ddy = nir_fmul(b, ddy, scale);
      a = &pco_emit_nir_smp(b, &level)->def;
      level.lod_ddx = nir_fmul_imm(b, level.lod_ddx, 2.0f);
      level.lod_ddy = nir_fmul_imm(b, level.lod_ddy, 2.0f);
   } else {
      level.lod_replace = nir_fadd(b, base, nir_fneg(b, bias));
      a = &pco_emit_nir_smp(b, &level)->def;
      level.lod_replace = nir_fadd_imm(b, level.lod_replace, 1.0f);
   }
   nir_def *c = &pco_emit_nir_smp(b, &level)->def;
   nir_def *filtered = nir_fadd(b,
      nir_fmul(b, a, nir_fadd_imm(b, nir_fneg(b, frac), 1.0f)),
      nir_fmul(b, c, frac));

   /* At exact or clamped LODs retain the hardware's original sample. */
   nir_def *at_level = &pco_emit_nir_smp(b, params)->def;
   filtered = nir_bcsel(b, nir_flt(b, nir_imm_float(b, 0.0f), frac), filtered, at_level);

   nir_push_else(b, NULL);
   nir_def *hw = &pco_emit_nir_smp(b, params)->def;
   nir_pop_if(b, NULL);
   nir_progress(true, b->impl, nir_metadata_none);
   return nir_if_phi(b, filtered, hw);
}

/**
 * \brief Lowers a texture instruction.
 *
 * \param[in] b NIR builder.
 * \param[in] instr NIR instruction.
 * \param[in] cb_data User callback data.
 * \return The replacement/lowered def.
 */
static nir_def *lower_tex(nir_builder *b, nir_instr *instr, void *cb_data)
{
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   struct state *state = cb_data;
   pco_data *data = state->data;
   pco_ctx *ctx = state->ctx;
   const struct pvr_device_info *dev_info = ctx->dev_info;

   unsigned tex_desc_set;
   unsigned tex_binding;
   pco_unpack_desc(tex->texture_index, &tex_desc_set, &tex_binding);

   unsigned smp_desc_set;
   unsigned smp_binding;
   pco_unpack_desc(tex->sampler_index, &smp_desc_set, &smp_binding);

   bool hw_array_support = false;
   bool native_fetch = data->common.native_texture_fetch && tex->op == nir_texop_txf;
   bool hw_int_support = (native_fetch || PCO_DEBUG(INT_SMP)) &&
                         PVR_HAS_FEATURE(dev_info, tpu_extended_integer_lookup);

   b->cursor = nir_before_instr(instr);

   /* Process tex sources, build up the smp flags and data words. */
   BITSET_DECLARE(tex_src_set, nir_num_tex_src_types) = { 0 };
   nir_def *tex_srcs[nir_num_tex_src_types];
   pco_smp_params params = {
      .dest_type = tex->dest_type,
      .sampler_dim = tex->sampler_dim,
   };

   for (unsigned s = 0; s < nir_num_tex_src_types; ++s)
      if ((tex_srcs[s] = get_src_def(tex, s)) != NULL)
         BITSET_SET(tex_src_set, s);

   nir_def *tex_elem = nir_imm_int(b, 0);
   if (BITSET_TEST(tex_src_set, nir_tex_src_backend1)) {
      tex_elem = tex_srcs[nir_tex_src_backend1];
      BITSET_CLEAR(tex_src_set, nir_tex_src_backend1);
   }

   nir_def *smp_elem = nir_imm_int(b, 0);
   if (BITSET_TEST(tex_src_set, nir_tex_src_backend2)) {
      smp_elem = tex_srcs[nir_tex_src_backend2];
      BITSET_CLEAR(tex_src_set, nir_tex_src_backend2);
   }

   nir_def *tex_state = nir_load_tex_state_pco(b,
                                               ROGUE_NUM_TEXSTATE_DWORDS,
                                               tex_elem,
                                               .desc_set = tex_desc_set,
                                               .binding = tex_binding);

   nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                             PCO_IMAGE_META_COUNT,
                                             tex_elem,
                                             .desc_set = tex_desc_set,
                                             .binding = tex_binding);

   if (nir_tex_instr_is_query(tex) && tex->op != nir_texop_lod)
      return lower_tex_query_basic(b, tex, tex_state, tex_meta, data);

   nir_if *fetch_if = NULL;
   nir_def *oob = NULL;
   if (data->common.robust_image_access &&
       (tex->op == nir_texop_txf || tex->op == nir_texop_txf_ms)) {
      oob = nir_imm_zero(b, tex->def.num_components, tex->def.bit_size);
      fetch_if = nir_push_if(b, fetch_in_bounds(b, tex, tex_state, tex_meta));
      data->common.uses.usclib = true;
   }

   nir_def *smp_state =
      nir_load_smp_state_pco(b,
                             ROGUE_NUM_TEXSTATE_DWORDS,
                             smp_elem,
                             .desc_set = smp_desc_set,
                             .binding = smp_binding,
                             .flags = tex->op == nir_texop_tg4 ||
                                      (tex->backend_flags & PCO_TEX_USE_LINEAR_SAMPLER));

   if (native_fetch) {
      /* GL texel fetch ignores sampler bias, LOD clamps and filtering.
       * Keep the address mode and border descriptor for ordinary samples. */
      const uint64_t mask = BITFIELD64_MASK(33) | BITFIELD64_RANGE(36, 5);
      const uint64_t point = 4095 | (UINT64_C(959) << 23);
      for (unsigned i = 0; i < 2; i++) {
         nir_def *word = nir_channel(b, smp_state, i);
         unsigned shift = i * 32;
         word = nir_ior_imm(b, nir_iand_imm(b, word, ~(uint32_t)(mask >> shift)),
                            (uint32_t)(point >> shift));
         smp_state = nir_vector_insert_imm(b, smp_state, word, i);
      }
   }

   params.tex_state = tex_state;
   params.smp_state = smp_state;

   bool is_cube_array = tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE &&
                        tex->is_array;
   bool is_2d_view_of_3d = false;

   /* Special case, override buffers to be 2D. */
   if ((tex->op == nir_texop_txf || tex->op == nir_texop_txf_ms) &&
       tex->sampler_dim == GLSL_SAMPLER_DIM_BUF) {
      assert(!tex_src_is_float(tex, nir_tex_src_coord));

      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      params.sampler_dim = tex->sampler_dim;
      tex_srcs[nir_tex_src_coord] =
         nir_vec2(b,
                  nir_umod_imm(b, tex_srcs[nir_tex_src_coord], 8192),
                  nir_udiv_imm(b, tex_srcs[nir_tex_src_coord], 8192));
   } else if (data->common.image_2d_view_of_3d && tex->op != nir_texop_lod &&
              tex->sampler_dim == GLSL_SAMPLER_DIM_2D && !tex->is_array) {
      tex->sampler_dim = GLSL_SAMPLER_DIM_3D;
      params.sampler_dim = tex->sampler_dim;

      nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                PCO_IMAGE_META_COUNT,
                                                tex_elem,
                                                .desc_set = tex_desc_set,
                                                .binding = tex_binding);

      nir_def *z_slice = nir_channel(b, tex_meta, PCO_IMAGE_META_Z_SLICE);

      if (tex_src_is_float(tex, nir_tex_src_coord))
         z_slice = nir_i2f32(b, z_slice);

      tex_srcs[nir_tex_src_coord] =
         nir_pad_vector(b, tex_srcs[nir_tex_src_coord], 3);
      tex_srcs[nir_tex_src_coord] =
         nir_vector_insert_imm(b, tex_srcs[nir_tex_src_coord], z_slice, 2);

      is_2d_view_of_3d = true;
   }

   assert((BITSET_TEST(tex_src_set, nir_tex_src_bias) +
           BITSET_TEST(tex_src_set, nir_tex_src_lod) +
           BITSET_TEST(tex_src_set, nir_tex_src_ddx)) < 2);

   bool lod_set = false;
   if (BITSET_TEST(tex_src_set, nir_tex_src_bias)) {
      params.lod_bias = tex_src_is_float(tex, nir_tex_src_bias)
                           ? tex_srcs[nir_tex_src_bias]
                           : nir_i2f32(b, tex_srcs[nir_tex_src_bias]);

      lod_set = true;
      BITSET_CLEAR(tex_src_set, nir_tex_src_bias);
   } else if (BITSET_TEST(tex_src_set, nir_tex_src_lod)) {
      params.lod_replace = tex_src_is_float(tex, nir_tex_src_lod)
                              ? tex_srcs[nir_tex_src_lod]
                              : nir_i2f32(b, tex_srcs[nir_tex_src_lod]);

      lod_set = true;
      BITSET_CLEAR(tex_src_set, nir_tex_src_lod);
   } else if (BITSET_TEST(tex_src_set, nir_tex_src_ddx)) {
      assert(BITSET_TEST(tex_src_set, nir_tex_src_ddy));
      assert(tex_src_is_float(tex, nir_tex_src_ddx) &&
             tex_src_is_float(tex, nir_tex_src_ddy));

      params.lod_ddx = tex_srcs[nir_tex_src_ddx];
      params.lod_ddy = tex_srcs[nir_tex_src_ddy];

      if (is_2d_view_of_3d) {
         params.lod_ddx = nir_pad_vector(b, params.lod_ddx, 3);
         params.lod_ddx =
            nir_vector_insert_imm(b, params.lod_ddx, nir_imm_int(b, 0), 2);

         params.lod_ddy = nir_pad_vector(b, params.lod_ddy, 3);
         params.lod_ddy =
            nir_vector_insert_imm(b, params.lod_ddy, nir_imm_int(b, 0), 2);
      }

      lod_set = true;
      BITSET_CLEAR(tex_src_set, nir_tex_src_ddx);
      BITSET_CLEAR(tex_src_set, nir_tex_src_ddy);
   }

   /* Disable integer coordinate support if LOD is present due to lack of
    * clamping in this scenario.
    */
   if (lod_set && !native_fetch)
      hw_int_support = false;

   nir_def *float_coords;
   nir_def *int_coords;
   nir_def *float_array_index;
   nir_def *int_array_index;
   process_coords(b,
                  tex->is_array && tex->op != nir_texop_lod,
                  tex_src_is_float(tex, nir_tex_src_coord),
                  tex_srcs[nir_tex_src_coord],
                  &float_coords,
                  &int_coords,
                  &float_array_index,
                  &int_array_index);

   bool use_int_coords = !tex_src_is_float(tex, nir_tex_src_coord) &&
                         hw_int_support;

   params.int_mode = use_int_coords;
   if (native_fetch && use_int_coords)
      params.lod_replace = tex_srcs[nir_tex_src_lod];

   assert(BITSET_TEST(tex_src_set, nir_tex_src_coord));
   if (BITSET_TEST(tex_src_set, nir_tex_src_coord)) {
      params.coords = use_int_coords ? int_coords : float_coords;
      BITSET_CLEAR(tex_src_set, nir_tex_src_coord);
   }

   nir_def *proj = NULL;
   if (BITSET_TEST(tex_src_set, nir_tex_src_projector)) {
      assert(tex_src_is_float(tex, nir_tex_src_projector));
      proj = tex_srcs[nir_tex_src_projector];
      params.proj = use_int_coords ? nir_f2i32(b, proj) : proj;
      BITSET_CLEAR(tex_src_set, nir_tex_src_projector);
   }

   if (tex->op == nir_texop_tg4) {
      assert(!lod_set);
      params.lod_replace = nir_imm_int(b, 0);
      lod_set = true;
   }

   if (!lod_set && is_2d_view_of_3d) {
      params.lod_bias = nir_imm_int(b, 0);
      lod_set = true;
   }

   if (tex->is_array && tex->op != nir_texop_lod) {
      if (hw_array_support) {
         params.array_index = int_array_index;
         UNREACHABLE("Hardware support for array indexing not implemented");
      } else {
         nir_def *array_index = int_array_index;
         assert(array_index);

         nir_def *array_max = usclib_tex_state_array_max(b, tex_state);
         array_index = nir_iclamp(b, array_index, nir_imm_int(b, 0), array_max);
         if (is_cube_array)
            array_index = nir_imul_imm(b, array_index, 6);

         nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                   PCO_IMAGE_META_COUNT,
                                                   tex_elem,
                                                   .desc_set = tex_desc_set,
                                                   .binding = tex_binding);

         nir_def *array_stride =
            nir_channel(b, tex_meta, PCO_IMAGE_META_LAYER_SIZE);

         nir_def *array_offset = nir_imul(b, array_index, array_stride);

         nir_def *base_addr = usclib_tex_state_address(b, tex_state);
         nir_def *base_addr_lo = nir_channel(b, base_addr, 0);
         nir_def *base_addr_hi = nir_channel(b, base_addr, 1);

         nir_def *addr =
            nir_uadd64_32(b, base_addr_lo, base_addr_hi, array_offset);

         params.addr_lo = nir_channel(b, addr, 0);
         params.addr_hi = nir_channel(b, addr, 1);

         data->common.uses.usclib = true;
      }
   }

   if (BITSET_TEST(tex_src_set, nir_tex_src_offset)) {
      params.offset = tex_srcs[nir_tex_src_offset];
      BITSET_CLEAR(tex_src_set, nir_tex_src_offset);
   }

   if (BITSET_TEST(tex_src_set, nir_tex_src_ms_index)) {
      params.ms_index = tex_srcs[nir_tex_src_ms_index];
      BITSET_CLEAR(tex_src_set, nir_tex_src_ms_index);
   }

   /* Shadow comparator. */
   nir_def *comparator = NULL;
   if (BITSET_TEST(tex_src_set, nir_tex_src_comparator)) {
      comparator = tex_srcs[nir_tex_src_comparator];

      if (proj)
         comparator = nir_fdiv(b, comparator, proj);

      BITSET_CLEAR(tex_src_set, nir_tex_src_comparator);
   }

   assert(BITSET_IS_EMPTY(tex_src_set));

   nir_def *result;
   nir_intrinsic_instr *smp;
   switch (tex->op) {
   case nir_texop_lod:
      params.sample_coeffs = true;
      smp = pco_emit_nir_smp(b, &params);
      result =
         lower_tex_query_lod(b, float_coords, &smp->def, &params, data, ctx);
      break;

   case nir_texop_txf:
   case nir_texop_txf_ms:
      params.nncoords = !use_int_coords;
      FALLTHROUGH;

   case nir_texop_tex:
   case nir_texop_txb:
   case nir_texop_txd:
   case nir_texop_txl: {
      params.sample_components = tex->def.num_components;
      if (data->common.native_texture_fetch &&
          !(tex->backend_flags & PCO_TEX_ZERO_LOD_BIAS) &&
          ((tex->op == nir_texop_txb && b->shader->info.stage == MESA_SHADER_FRAGMENT) ||
           (tex->op == nir_texop_txl && b->shader->info.stage == MESA_SHADER_VERTEX)) &&
          tex->sampler_dim == GLSL_SAMPLER_DIM_2D && tex->dest_type == nir_type_float32 &&
          !tex->is_array && !tex->is_shadow && !tex->is_sparse && !params.proj) {
         result = lower_native_biased_mip_filter(b, &params, tex->op == nir_texop_txb);
         break;
      }
      bool omit_alpha = filtered_sample_components(b->shader, tex, &params,
                                                   state->components_read) <
                        params.sample_components;
      smp = pco_emit_nir_smp(b, &params);
      if (omit_alpha) {
         pco_smp_flags flags = { ._ = nir_intrinsic_smp_flags_pco(smp) };
         flags.omit_alpha = true;
         nir_intrinsic_set_smp_flags_pco(smp, flags._);
      }
      result = &smp->def;
      if (native_fetch && use_int_coords &&
          nir_alu_type_get_base_type(tex->dest_type) == nir_type_float) {
         /* The integer-coordinate TPU lookup returns the integer bit
          * pattern for SRC_ONE with the packed D24 image format. Restore
          * float one for those descriptor channels on native GL fetches.
          */
         nir_def *word = nir_channel(b, tex_state, 0);
         nir_def *format = nir_ior(b, nir_ushr_imm(b, word, 27),
                                    nir_ishl_imm(b, nir_iand_imm(b, nir_channel(b, tex_state, 1), 3), 5));
         nir_def *packed_depth = nir_ieq_imm(b, format, ROGUE_TEXSTATE_FORMAT_X8U24);
         nir_def *channels[4];
         for (unsigned i = 0; i < result->num_components; i++) {
            nir_def *swizzle = nir_ubitfield_extract_imm(b, word, 14 - 3 * i, 3);
            nir_def *one = nir_ieq_imm(b, swizzle, ROGUE_TEXSTATE_SWIZ_SRC_ONE);
            channels[i] = nir_bcsel(b, nir_iand(b, packed_depth, one),
                                    nir_imm_float(b, 1.0f), nir_channel(b, result, i));
         }
         result = nir_vec(b, channels, result->num_components);
      }
      break;
   }

   case nir_texop_tg4:
      params.sample_raw = true;
      smp = pco_emit_nir_smp(b, &params);
      result = lower_tex_gather(b, tex, &smp->def);
      break;

   default:
      UNREACHABLE("");
   }

   if (tex->is_shadow) {
      nir_def *compare_op =
         nir_load_smp_meta_pco(b,
                               1,
                               smp_elem,
                               .desc_set = smp_desc_set,
                               .binding = smp_binding,
                               .component = PCO_SAMPLER_META_COMPARE_OP);

      /*
       * From the Vulkan 1.4.339 spec, 17.2.4. Depth Compare Operation:
       *
       * "If the image being sampled has an unsigned normalized fixed-point
       * format, then Dref is clamped to [0,1] before the compare operation."
       *
       * -> Clamp the comparator to the range 0.0 - 1.0 for unorm formats.
       */

      nir_def *pck_info = nir_channel(b, tex_meta, PCO_IMAGE_META_PCK_INFO);
      nir_def *is_unorm = nir_ubitfield_extract_imm(b, pck_info, 8, 1);
      is_unorm = nir_ine_imm(b, is_unorm, 0);

      comparator = nir_bcsel(b, is_unorm, nir_fsat(b, comparator), comparator);

      result = lower_tex_shadow(b, result, comparator, compare_op);
   }

   if (fetch_if) {
      nir_pop_if(b, fetch_if);
      result = nir_if_phi(b, result, oob);
   }

   return result;
}

/**
 * \brief Filters texture instructions.
 *
 * \param[in] instr NIR instruction.
 * \param[in] cb_data User callback data.
 * \return True if the instruction matches the filter.
 */
static bool is_tex(const nir_instr *instr, const void *cb_data)
{
   if (instr->type != nir_instr_type_tex)
      return false;

   /* The lowering callback temporarily detaches old_def->uses. Capture the
    * original consumers in the filter, before that happens.
    */
   struct state *state = (struct state *)cb_data;
   state->components_read = nir_def_components_read(&nir_instr_as_tex(instr)->def);
   return true;
}

/**
 * \brief Texture lowering pass.
 *
 * \param[in,out] shader NIR shader.
 * \param[in,out] data Shader data.
 * \param[in] ctx PCO compiler context.
 * \return True if the pass made progress.
 */
bool pco_nir_lower_tex(nir_shader *shader, pco_data *data, pco_ctx *ctx)
{
   struct state state = {
      .data = data,
      .ctx = ctx,
   };

   return nir_shader_lower_instructions(shader, is_tex, lower_tex, &state);
}

static enum util_format_type nir_type_to_util_type(nir_alu_type nir_type)
{
   switch (nir_alu_type_get_base_type(nir_type)) {
   case nir_type_int:
      return UTIL_FORMAT_TYPE_SIGNED;

   case nir_type_uint:
      return UTIL_FORMAT_TYPE_UNSIGNED;

   case nir_type_float:
      return UTIL_FORMAT_TYPE_FLOAT;

   default:
      break;
   }

   UNREACHABLE("Unsupported nir_alu_type.");
}

static enum pipe_format nir_type_to_pipe_format(nir_alu_type nir_type,
                                                unsigned num_components)
{
   enum util_format_type format_type = nir_type_to_util_type(nir_type);
   unsigned bits = nir_alu_type_get_type_size(nir_type);
   bool pure_integer = format_type != UTIL_FORMAT_TYPE_FLOAT;

   return util_format_get_array(format_type,
                                bits,
                                num_components,
                                false,
                                pure_integer);
}

static nir_def *native_image_bound(nir_builder *b, nir_def *meta)
{
   nir_def *info = nir_channel(b, meta, PCO_IMAGE_META_PCK_INFO);
   return nir_ine_imm(b, nir_iand_imm(b, info, PCO_IMAGE_META_NATIVE_BOUND), 0);
}

static nir_def *native_image_coord_in_bounds(nir_builder *b,
                                            enum glsl_sampler_dim dim, bool is_array,
                                            nir_def *coords, nir_def *tex_state, nir_def *tex_meta)
{
   if (dim == GLSL_SAMPLER_DIM_BUF)
      return nir_ult(b, coords, nir_channel(b, tex_meta, PCO_IMAGE_META_BUFFER_ELEMS));

   unsigned components = coords->num_components;
   unsigned size_components = dim == GLSL_SAMPLER_DIM_CUBE && !is_array ? 2 : components;
   nir_def *size = usclib_tex_state_size(b, tex_state, nir_imm_int(b, size_components),
                                         nir_imm_int(b, dim), nir_imm_bool(b, is_array),
                                         nir_imm_true(b), nir_imm_int(b, 0));
   if (dim == GLSL_SAMPLER_DIM_CUBE) {
      nir_def *faces = is_array ? nir_imul_imm(b, nir_channel(b, size, 2), 6) : nir_imm_int(b, 6);
      size = nir_vector_insert_imm(b, size, faces, 2);
   }
   nir_def *in_bounds = nir_ball(b, nir_ult(b, coords, nir_trim_vector(b, size, components)));
   return nir_iand(b, in_bounds, native_image_bound(b, tex_meta));
}

static nir_def *
native_image_word_offset(nir_builder *b, nir_def *coords, nir_def *layout)
{
   nir_def *x = nir_channel(b, coords, 0);
   nir_def *y = nir_channel(b, coords, 1);
   nir_def *side = nir_ineg(b, layout);
   nir_def *mask = nir_iadd_imm(b, side, -1);
   nir_def *within = nir_interleave(b, nir_i2i16(b, nir_iand(b, y, mask)),
                                    nir_i2i16(b, nir_iand(b, x, mask)));
   nir_def *block = nir_iand(b, nir_ior(b, x, y), nir_inot(b, mask));
   nir_def *tiled = nir_imul_imm(b, nir_iadd(b, within, nir_imul(b, block, side)), 4);
   nir_def *linear = nir_iadd(b, nir_imul(b, y, layout), nir_imul_imm(b, x, 4));
   return nir_bcsel(b, nir_ilt_imm(b, layout, 0), tiled, linear);
}

static nir_def *lower_image_view(nir_builder *b, nir_instr *instr, void *cb_data,
                                 nir_def *volume_slice)
{
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   struct state *state = cb_data;
   pco_data *data = state->data;
   pco_ctx *ctx = state->ctx;
   const struct pvr_device_info *dev_info = ctx->dev_info;
   enum glsl_sampler_dim image_dim = nir_intrinsic_image_dim(intr);
   bool is_array = nir_intrinsic_image_array(intr);
   enum pipe_format format = nir_intrinsic_format(intr);
   nir_def *resource = intr->src[0].ssa;
   unsigned desc_set = nir_scalar_as_uint(nir_scalar_resolved(resource, 0));
   unsigned binding = nir_scalar_as_uint(nir_scalar_resolved(resource, 1));
   nir_def *elem = nir_channel(b, resource, 2);

   if (intr->intrinsic == nir_intrinsic_image_deref_samples) {
      nir_def *tex_state = nir_load_tex_state_pco(b, ROGUE_NUM_TEXSTATE_DWORDS,
                                                elem, .desc_set = desc_set,
                                                .binding = binding);
      data->common.uses.usclib = true;
      return usclib_tex_state_samples(b, tex_state);
   }

   nir_def *lod = NULL;
   switch (intr->intrinsic) {
   case nir_intrinsic_image_deref_load:
      lod = intr->src[3].ssa;
      break;

   case nir_intrinsic_image_deref_store:
      lod = intr->src[4].ssa;
      break;

   case nir_intrinsic_image_deref_size:
      lod = intr->src[1].ssa;
      break;

   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
      lod = nir_imm_int(b, 0);
      break;

   default:
      UNREACHABLE("");
   }

   if (intr->intrinsic == nir_intrinsic_image_deref_size) {
      if (image_dim == GLSL_SAMPLER_DIM_BUF) {
         assert(intr->def.num_components == 1);
         nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                   PCO_IMAGE_META_COUNT,
                                                   elem,
                                                   .desc_set = desc_set,
                                                   .binding = binding);

         return nir_channel(b, tex_meta, PCO_IMAGE_META_BUFFER_ELEMS);
      }

      nir_def *tex_state = nir_load_tex_state_pco(b,
                                                  ROGUE_NUM_TEXSTATE_DWORDS,
                                                  elem,
                                                  .desc_set = desc_set,
                                                  .binding = binding);

      nir_def *num_comps = nir_imm_int(b, intr->def.num_components);
      nir_def *dim = nir_imm_int(b, image_dim);
      nir_def *is_array_ = nir_imm_bool(b, is_array);
      nir_def *is_image = nir_imm_bool(b, true);
      nir_def *size_comps = usclib_tex_state_size(b,
                                                  tex_state,
                                                  num_comps,
                                                  dim,
                                                  is_array_,
                                                  is_image,
                                                  lod);

      data->common.uses.usclib = true;

      size_comps = nir_trim_vector(b, size_comps, intr->def.num_components);
      if (data->common.native_texture_fetch) {
         nir_def *meta = nir_load_tex_meta_pco(b, PCO_IMAGE_META_COUNT, elem,
                                              .desc_set = desc_set, .binding = binding);
         size_comps = nir_bcsel(b, native_image_bound(b, meta), size_comps,
                               nir_imm_zero(b, intr->def.num_components, 32));
      }
      return size_comps;
   }

   nir_alu_type type = nir_type_invalid;
   if (intr->intrinsic == nir_intrinsic_image_deref_load)
      type = nir_intrinsic_dest_type(intr);
   else if (intr->intrinsic == nir_intrinsic_image_deref_store)
      type = nir_intrinsic_src_type(intr);

   bool msaa = image_dim == GLSL_SAMPLER_DIM_MS ||
               image_dim == GLSL_SAMPLER_DIM_SUBPASS_MS;

   nir_def *coords = intr->src[1].ssa;
   nir_def *sample_index = msaa ? intr->src[2].ssa : NULL;

   nir_def *write_data = intr->intrinsic == nir_intrinsic_image_deref_store
                            ? intr->src[3].ssa
                            : NULL;

   bool hw_array_support = false;
   bool hw_int_support =
      PCO_DEBUG(INT_SMP)
         ? PVR_HAS_FEATURE(dev_info, tpu_extended_integer_lookup)
         : false;

   if (write_data) {
      assert(intr->num_components == 4);
      assert(write_data->num_components == 4);

      if (format != PIPE_FORMAT_NONE) {
         const struct util_format_description *desc =
            util_format_description(format);

         enum pipe_format data_format =
            nir_type_to_pipe_format(type, desc->nr_channels);

         if (format != data_format) {
            bool scale = false;
            bool roundzero = false;
            bool split = false;
            enum pco_pck_format pck_format =
               pco_pipe_to_pck_format(format, &scale, &roundzero, &split);

            if (pck_format != ~0) {
               if (split) {
                  nir_def *lower =
                     nir_pck_prog_pco(b,
                                      nir_channels(b, write_data, 0b0011),
                                      nir_imm_int(b, pck_format),
                                      .scale = scale,
                                      .roundzero = roundzero);
                  nir_def *upper =
                     nir_pck_prog_pco(b,
                                      nir_channels(b, write_data, 0b1100),
                                      nir_imm_int(b, pck_format),
                                      .scale = scale,
                                      .roundzero = roundzero);

                  write_data = nir_vec4(b,
                                        nir_channel(b, lower, 0),
                                        nir_channel(b, lower, 1),
                                        nir_channel(b, upper, 0),
                                        nir_channel(b, upper, 1));
               } else {
                  write_data = nir_pck_prog_pco(b,
                                                write_data,
                                                nir_imm_int(b, pck_format),
                                                .scale = scale,
                                                .roundzero = roundzero);
               }
            }
         }
      } else {
         /* Formatless write. */
         nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                   PCO_IMAGE_META_COUNT,
                                                   elem,
                                                   .desc_set = desc_set,
                                                   .binding = binding);

         nir_def *pck_info = nir_channel(b, tex_meta, PCO_IMAGE_META_PCK_INFO);
         nir_def *pck_format =
            nir_ubitfield_extract_imm(b,
                                      pck_info,
                                      PVR_PCK_INFO_FORMAT_OFFSET,
                                      PVR_PCK_INFO_FORMAT_LENGTH);
         nir_def *pck_skip = nir_ieq_imm(b, pck_format, PVR_PCK_FORMAT_INVALID);
         nir_def *pck_split =
            nir_ubitfield_extract_imm(b, pck_info, PVR_PCK_INFO_SPLIT_OFFSET, 1);
         pck_split = nir_ine_imm(b, pck_split, 0);
         nir_def *pck_scale =
            nir_ubitfield_extract_imm(b, pck_info, PVR_PCK_INFO_SCALE_OFFSET, 1);
         pck_scale = nir_ine_imm(b, pck_scale, 0);
         /* nir_def *pck_roundzero = nir_ubitfield_extract_imm(b, pck_info,
          * PVR_PCK_INFO_ROUNDZERO_OFFSET,
          * 1); */
         /* pck_roundzero = nir_ine_imm(b, pck_roundzero, 0); */

         /* TODO: ideally would like for only 4 regs to be used, since only one
          * of these code paths is going to be taken... look into conditional
          * execution instead
          */
         /* TODO: probably nicest to do this in uscgen? */

         nir_def *write_data_scale =
            nir_pck_prog_pco(b, write_data, pck_format, .scale = true);
         nir_def *write_data_noscale =
            nir_pck_prog_pco(b, write_data, pck_format, .scale = false);

         nir_def *split_lower_scale =
            nir_pck_prog_pco(b,
                             nir_channels(b, write_data, 0b0011),
                             pck_format,
                             .scale = true);
         nir_def *split_upper_scale =
            nir_pck_prog_pco(b,
                             nir_channels(b, write_data, 0b1100),
                             pck_format,
                             .scale = true);
         nir_def *write_data_split_scale =
            nir_vec4(b,
                     nir_channel(b, split_lower_scale, 0),
                     nir_channel(b, split_lower_scale, 1),
                     nir_channel(b, split_upper_scale, 0),
                     nir_channel(b, split_upper_scale, 1));

         nir_def *split_lower_noscale =
            nir_pck_prog_pco(b,
                             nir_channels(b, write_data, 0b0011),
                             pck_format,
                             .scale = false);
         nir_def *split_upper_noscale =
            nir_pck_prog_pco(b,
                             nir_channels(b, write_data, 0b1100),
                             pck_format,
                             .scale = false);
         nir_def *write_data_split_noscale =
            nir_vec4(b,
                     nir_channel(b, split_lower_noscale, 0),
                     nir_channel(b, split_lower_noscale, 1),
                     nir_channel(b, split_upper_noscale, 0),
                     nir_channel(b, split_upper_noscale, 1));

         nir_def *write_data_split = nir_bcsel(b,
                                               pck_scale,
                                               write_data_split_scale,
                                               write_data_split_noscale);

         nir_def *write_data_unsplit =
            nir_bcsel(b, pck_scale, write_data_scale, write_data_noscale);

         write_data = nir_bcsel(
            b,
            pck_skip,
            write_data,
            nir_bcsel(b, pck_split, write_data_split, write_data_unsplit));
      }
   }

   bool ia = image_dim == GLSL_SAMPLER_DIM_SUBPASS ||
             image_dim == GLSL_SAMPLER_DIM_SUBPASS_MS;

   if (ia) {
      assert(!is_array);
      if (resource->num_components == 4) {
         unsigned ia_idx = nir_scalar_as_uint(nir_scalar_resolved(resource, 3));
         return nir_load_output(b,
                      intr->def.num_components,
                      intr->def.bit_size,
                      nir_imm_int(b, 0),
                      .base = ia_idx,
                      .component = 0,
                      .dest_type = nir_intrinsic_dest_type(intr),
                      .io_semantics.location = FRAG_RESULT_COLOR,
                      .io_semantics.num_slots = 1,
                      .io_semantics.fb_fetch_output = true);
      }
   }

   nir_def *tex_state = nir_load_tex_state_pco(b,
                                               ROGUE_NUM_TEXSTATE_DWORDS,
                                               elem,
                                               .desc_set = desc_set,
                                               .binding = binding);

   unsigned num_coord_comps = nir_image_intrinsic_coord_components(intr);
   if (coords)
      coords = nir_trim_vector(b, coords, num_coord_comps);
   if (volume_slice) {
      image_dim = GLSL_SAMPLER_DIM_3D;
      coords = nir_vec3(b, nir_channel(b, coords, 0), nir_channel(b, coords, 1),
                        volume_slice);
   }

   if (intr->intrinsic == nir_intrinsic_image_deref_atomic ||
       intr->intrinsic == nir_intrinsic_image_deref_atomic_swap) {
      assert(util_format_is_plain(format));
      assert(util_format_is_pure_integer(format));

      assert(util_format_get_nr_components(format) == 1);
      assert(util_format_get_blockwidth(format) == 1);
      assert(util_format_get_blockheight(format) == 1);
      assert(util_format_get_blockdepth(format) == 1);
      assert(util_format_get_blocksize(format) == sizeof(uint32_t));

      bool native = data->common.native_texture_fetch;
      if (native) {
         /* Atomics use raw memory addresses. Validate the coordinates in
          * image space before calculating a tiled offset. */
         nir_def *meta = nir_load_tex_meta_pco(b, PCO_IMAGE_META_COUNT, elem,
                                              .desc_set = desc_set, .binding = binding);
         nir_def *valid = native_image_coord_in_bounds(b, image_dim, is_array,
                                                       coords, tex_state, meta);
         nir_push_if(b, valid);
      }

      if (image_dim == GLSL_SAMPLER_DIM_CUBE) {
         image_dim = GLSL_SAMPLER_DIM_2D;
         is_array = true;
      } else if (image_dim == GLSL_SAMPLER_DIM_BUF) {
         image_dim = GLSL_SAMPLER_DIM_1D;
      }

      nir_def *twiddled_offset = NULL;
      nir_def *array_index = NULL;
      switch (image_dim) {
      case GLSL_SAMPLER_DIM_1D: {
         twiddled_offset = nir_channel(b, coords, 0);
         twiddled_offset =
            nir_imul_imm(b, twiddled_offset, util_format_get_blocksize(format));
         if (is_array)
            array_index = nir_channel(b, coords, 1);
         break;
      }

      case GLSL_SAMPLER_DIM_2D: {
         /* Calculate untwiddled offset. */
         nir_def *x = nir_i2i16(b, nir_channel(b, coords, 0));
         nir_def *y = nir_i2i16(b, nir_channel(b, coords, 1));
         twiddled_offset = nir_interleave(b, y, x);
         twiddled_offset =
            nir_imul_imm(b, twiddled_offset, util_format_get_blocksize(format));

         if (native) {
            nir_def *meta = nir_load_tex_meta_pco(b, PCO_IMAGE_META_COUNT, elem,
                                                 .desc_set = desc_set, .binding = binding);
            nir_def *layout = nir_channel(b, meta, PCO_IMAGE_META_2D_LAYOUT);
            twiddled_offset = nir_bcsel(b, nir_ine_imm(b, layout, 0),
                                        native_image_word_offset(b, coords, layout), twiddled_offset);
         }
         if (is_array)
            array_index = nir_channel(b, coords, 2);

         break;
      }

      case GLSL_SAMPLER_DIM_3D: {
         assert(!is_array);

         /* Calculate untwiddled offset. */
         nir_def *num_comps = nir_imm_int(b, 3);
         nir_def *dim = nir_imm_int(b, image_dim);
         nir_def *_is_array = nir_imm_bool(b, is_array);
         nir_def *is_image = nir_imm_bool(b, true);
         nir_def *size_comps = usclib_tex_state_size(b,
                                                     tex_state,
                                                     num_comps,
                                                     dim,
                                                     _is_array,
                                                     is_image,
                                                     lod);

         twiddled_offset = usclib_twiddle3d(b, coords, size_comps);
         data->common.uses.usclib = true;

         twiddled_offset =
            nir_imul_imm(b, twiddled_offset, util_format_get_blocksize(format));

         break;
      }

      default:
         UNREACHABLE("");
      }

      assert(twiddled_offset);

      if (is_array) {
         assert(array_index);
         nir_def *array_max = usclib_tex_state_array_max(b, tex_state);
         array_index = nir_iclamp(b, array_index, nir_imm_int(b, 0), array_max);

         nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                   PCO_IMAGE_META_COUNT,
                                                   elem,
                                                   .desc_set = desc_set,
                                                   .binding = binding);

         nir_def *array_stride =
            nir_channel(b, tex_meta, PCO_IMAGE_META_LAYER_SIZE);

         nir_def *array_offset = nir_imul(b, array_index, array_stride);
         twiddled_offset = nir_iadd(b, twiddled_offset, array_offset);
      }

      /* Offset the address by the co-ordinates. */
      nir_def *base_addr = usclib_tex_state_address(b, tex_state);
      nir_def *base_addr_lo = nir_channel(b, base_addr, 0);
      nir_def *base_addr_hi = nir_channel(b, base_addr, 1);

      nir_def *addr =
         nir_uadd64_32(b, base_addr_lo, base_addr_hi, twiddled_offset);

      nir_def *addr_lo = nir_channel(b, addr, 0);
      nir_def *addr_hi = nir_channel(b, addr, 1);

      nir_def *result;
      if (intr->intrinsic == nir_intrinsic_image_deref_atomic_swap) {
         nir_def *compare = intr->src[3].ssa;
         nir_def *dma_data = intr->src[4].ssa;

         nir_def *addr_data = nir_vec4(b, addr_lo, addr_hi, compare, dma_data);

         result = nir_global_atomic_swap_pco(b, addr_data,
                                             .atomic_op = nir_intrinsic_atomic_op(intr));
      } else {
         nir_def *dma_data = intr->src[3].ssa;
         nir_def *addr_data = nir_vec3(b, addr_lo, addr_hi, dma_data);
         result = nir_global_atomic_pco(b, addr_data,
                                        .atomic_op = nir_intrinsic_atomic_op(intr));
      }

      data->common.uses.usclib = true;
      if (!native)
         return result;
      nir_push_else(b, NULL);
      nir_def *zero = nir_imm_zero(b, result->num_components, result->bit_size);
      nir_pop_if(b, NULL);
      nir_progress(true, b->impl, nir_metadata_none);
      return nir_if_phi(b, result, zero);
   }

   unsigned smp_desc = ia ? PCO_IA_SAMPLER : PCO_POINT_SAMPLER;
   nir_def *smp_state = nir_load_smp_state_pco(b,
                                               ROGUE_NUM_TEXSTATE_DWORDS,
                                               nir_imm_int(b, 0),
                                               .desc_set = smp_desc,
                                               .binding = smp_desc);

   bool native = data->common.native_texture_fetch;
   nir_def *meta = NULL;
   nir_def *word = NULL;
   nir_if *direct = NULL;
   if (native) {
      /* Check API coordinates before translating buffer and cube images. */
      meta = nir_load_tex_meta_pco(b, PCO_IMAGE_META_COUNT, elem,
                                  .desc_set = desc_set, .binding = binding);
      nir_def *valid = native_image_coord_in_bounds(b, image_dim, is_array,
                                                    coords, tex_state, meta);
      data->common.uses.usclib = true;
      nir_push_if(b, valid);
      bool buffer = image_dim == GLSL_SAMPLER_DIM_BUF;
      if ((intr->intrinsic == nir_intrinsic_image_deref_load ||
           intr->intrinsic == nir_intrinsic_image_deref_store) && !ia &&
          (buffer || image_dim == GLSL_SAMPLER_DIM_2D) && !is_array && !msaa &&
          (format == PIPE_FORMAT_R32_UINT || format == PIPE_FORMAT_R32_SINT) &&
          (nir_intrinsic_access(intr) & ACCESS_COHERENT)) {
         /* Image atomics run on the memory unit. The texture sampler can
          * return a stale word immediately after an atomic in the same lane. */
         nir_def *layout = nir_channel(b, meta, PCO_IMAGE_META_2D_LAYOUT);
         direct = nir_push_if(b, buffer ? nir_imm_true(b) : nir_ine_imm(b, layout, 0));
         nir_def *base = usclib_tex_state_address(b, tex_state);
         nir_def *offset = buffer ? nir_imul_imm(b, coords, 4)
                                  : native_image_word_offset(b, coords, layout);
         nir_def *address = nir_uadd64_32(b, nir_channel(b, base, 0), nir_channel(b, base, 1),
                                          offset);
         if (intr->intrinsic == nir_intrinsic_image_deref_store) {
            nir_store_global_2x32(b, nir_channel(b, intr->src[3].ssa, 0), address,
                                  .access = nir_intrinsic_access(intr), .write_mask = 1,
                                  .align_mul = 4, .align_offset = 0);
         } else {
            nir_def *r = nir_load_global_2x32(b, 1, 32, address, .access = nir_intrinsic_access(intr),
                                              .align_mul = 4, .align_offset = 0);
            word = nir_trim_vector(b, nir_vec4(b, r, nir_imm_int(b, 0), nir_imm_int(b, 0),
                                               nir_imm_int(b, 1)), intr->def.num_components);
         }
         nir_push_else(b, direct);
      }
   }

   /* Special case, override buffers to be 2D. */
   if (image_dim == GLSL_SAMPLER_DIM_BUF) {
      image_dim = GLSL_SAMPLER_DIM_2D;
      coords = nir_vec2(b,
                        nir_umod_imm(b, coords, 8192),
                        nir_udiv_imm(b, coords, 8192));
   }
   /* Special case; lower image cube to arrayed 2d textures. */
   else if (image_dim == GLSL_SAMPLER_DIM_CUBE) {
      image_dim = GLSL_SAMPLER_DIM_2D;
      is_array = true;
   } else if (ia) {
      nir_variable *pos = nir_get_variable_with_location(b->shader,
                                                         nir_var_shader_in,
                                                         VARYING_SLOT_POS,
                                                         glsl_vec4_type());
      pos->data.interpolation = INTERP_MODE_NOPERSPECTIVE;

      nir_def *frag_coords = nir_load_input(b,
                                            2,
                                            32,
                                            nir_imm_int(b, 0),
                                            .dest_type = nir_type_float32,
                                            .io_semantics = (nir_io_semantics){
                                               .location = VARYING_SLOT_POS,
                                               .num_slots = 1,
                                            });

      frag_coords = nir_f2i32(b, frag_coords);
      coords = nir_iadd(b, frag_coords, coords);

      nir_def *layer = nir_load_layer_id(b);

      /* Use the view index instead if we're in multiview. */
      if (data->common.multiview) {
         assert(data->fs.view_index_slot >= VARYING_SLOT_VAR0 &&
                data->fs.view_index_slot < VARYING_SLOT_MAX);
         layer = nir_load_input(b,
                                1,
                                32,
                                nir_imm_int(b, 0),
                                .dest_type = nir_type_uint32,
                                .io_semantics = (nir_io_semantics){
                                   .location = data->fs.view_index_slot,
                                   .num_slots = 1,
                                });

         nir_variable *view_index_var =
            nir_get_variable_with_location(b->shader,
                                           nir_var_shader_in,
                                           data->fs.view_index_slot,
                                           glsl_uint_type());

         view_index_var->data.interpolation = INTERP_MODE_FLAT;
      }

      coords = nir_pad_vector(b, coords, 3);
      coords = nir_vector_insert_imm(b, coords, layer, 2);
      is_array = true;
   } else if (data->common.image_2d_view_of_3d &&
              image_dim == GLSL_SAMPLER_DIM_2D && !is_array) {
      image_dim = GLSL_SAMPLER_DIM_3D;

      nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                PCO_IMAGE_META_COUNT,
                                                elem,
                                                .desc_set = desc_set,
                                                .binding = binding);

      nir_def *z_slice = nir_channel(b, tex_meta, PCO_IMAGE_META_Z_SLICE);

      coords = nir_pad_vector(b, coords, 3);
      coords = nir_vector_insert_imm(b, coords, z_slice, 2);
   }

   nir_def *float_coords;
   nir_def *int_coords;
   nir_def *float_array_index;
   nir_def *int_array_index;
   num_coord_comps = process_coords(b,
                                    is_array,
                                    false,
                                    coords,
                                    &float_coords,
                                    &int_coords,
                                    &float_array_index,
                                    &int_array_index);

   pco_smp_params params = {
      .tex_state = tex_state,
      .smp_state = smp_state,

      .dest_type = type,

      .sampler_dim = image_dim,

      .nncoords = !hw_int_support,
      .coords = hw_int_support ? int_coords : float_coords,

      .ms_index = sample_index,

      .write_data = write_data,

      .lod_replace = lod,

      .sample_components = intr->intrinsic == nir_intrinsic_image_deref_load
                              ? intr->def.num_components
                              : 0,
      .int_mode = hw_int_support,
   };

   if (is_array) {
      if (hw_array_support) {
         params.array_index = int_array_index;
         UNREACHABLE("Hardware support for array indexing not implemented");
      } else {
         nir_def *array_index = int_array_index;
         assert(array_index);

         nir_def *array_max = usclib_tex_state_array_max(b, tex_state);
         array_index = nir_iclamp(b, array_index, nir_imm_int(b, 0), array_max);

         nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                   PCO_IMAGE_META_COUNT,
                                                   elem,
                                                   .desc_set = desc_set,
                                                   .binding = binding);

         nir_def *array_stride =
            nir_channel(b, tex_meta, PCO_IMAGE_META_LAYER_SIZE);

         nir_def *array_offset = nir_imul(b, array_index, array_stride);

         nir_def *base_addr = usclib_tex_state_address(b, tex_state);
         nir_def *base_addr_lo = nir_channel(b, base_addr, 0);
         nir_def *base_addr_hi = nir_channel(b, base_addr, 1);

         nir_def *addr =
            nir_uadd64_32(b, base_addr_lo, base_addr_hi, array_offset);

         params.addr_lo = nir_channel(b, addr, 0);
         params.addr_hi = nir_channel(b, addr, 1);

         data->common.uses.usclib = true;
      }
   }

   nir_intrinsic_instr *smp = pco_emit_nir_smp(b, &params);
   bool load = intr->intrinsic == nir_intrinsic_image_deref_load;
   nir_def *value = load ? &smp->def : NULL;
   if (direct) {
      nir_pop_if(b, direct);
      if (load)
         value = nir_if_phi(b, word, value);
   }
   if (native) {
      nir_def *zero = NULL;
      if (load) {
         nir_push_else(b, NULL);
         zero = nir_imm_zero(b, intr->def.num_components, intr->def.bit_size);
      }
      nir_pop_if(b, NULL);
      nir_progress(true, b->impl, nir_metadata_none);
      if (load)
         value = nir_if_phi(b, value, zero);
   }
   return load ? value : NIR_LOWER_INSTR_PROGRESS_REPLACE;
}

static nir_def *lower_image(nir_builder *b, nir_instr *instr, void *cb_data)
{
   struct state *state = cb_data;
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (!state->data->common.native_texture_fetch ||
       nir_intrinsic_image_dim(intr) != GLSL_SAMPLER_DIM_2D ||
       nir_intrinsic_image_array(intr) ||
       intr->intrinsic == nir_intrinsic_image_deref_size ||
       intr->intrinsic == nir_intrinsic_image_deref_samples)
      return lower_image_view(b, instr, cb_data, NULL);

   /* Gallium can bind a single slice of a tiled 3D texture to an image2D.
    * The TPU needs a 3D access for that binding, including for slice zero. */
   nir_def *resource = intr->src[0].ssa;
   nir_def *meta = nir_load_tex_meta_pco(b, PCO_IMAGE_META_COUNT,
      nir_channel(b, resource, 2),
      .desc_set = nir_scalar_as_uint(nir_scalar_resolved(resource, 0)),
      .binding = nir_scalar_as_uint(nir_scalar_resolved(resource, 1)));
   nir_def *selector = nir_channel(b, meta, PCO_IMAGE_META_Z_SLICE);
   nir_if *slice = nir_push_if(b, nir_ine_imm(b, selector, 0));
   nir_def *volume = lower_image_view(b, instr, cb_data, nir_iadd_imm(b, selector, -1));
   nir_push_else(b, slice);
   nir_def *plane = lower_image_view(b, instr, cb_data, NULL);
   nir_pop_if(b, slice);
   nir_progress(true, b->impl, nir_metadata_none);
   if (intr->intrinsic == nir_intrinsic_image_deref_store)
      return NIR_LOWER_INSTR_PROGRESS_REPLACE;
   return nir_if_phi(b, volume, plane);
}

static bool is_image(const nir_instr *instr, UNUSED const void *cb_data)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
   case nir_intrinsic_image_deref_size:
   case nir_intrinsic_image_deref_samples:
      return true;

   default:
      break;
   }

   return false;
}

bool pco_nir_lower_images(nir_shader *shader, pco_data *data, pco_ctx *ctx)
{
   struct state state = {
      .data = data,
      .ctx = ctx,
   };
   return nir_shader_lower_instructions(shader, is_image, lower_image, &state);
}
