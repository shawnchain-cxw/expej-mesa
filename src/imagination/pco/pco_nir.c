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

/**
 * \file pco_nir.c
 *
 * \brief NIR-specific functions.
 */

#include "nir/nir_builder.h"
#include "nir/nir_lower_blend.h"
#include "nir/nir_schedule.h"
#include "nir/nir_xfb_info.h"
#include "pco.h"
#include "pco_internal.h"
#include "pvr_limits.h"
#include "util/u_debug.h"

#include <fenv.h>
#include <math.h>
#include <stdio.h>

/** SPIR-V to NIR options. */
static const struct spirv_to_nir_options spirv_options = {
   .environment = NIR_SPIRV_VULKAN,

   .ubo_addr_format = nir_address_format_vec2_index_32bit_offset,
   .ssbo_addr_format = nir_address_format_vec2_index_32bit_offset,
   .phys_ssbo_addr_format = nir_address_format_2x32bit_global,
   .push_const_addr_format = nir_address_format_32bit_offset,
   .shared_addr_format = nir_address_format_32bit_offset,

   .min_ubo_alignment = PVR_UNIFORM_BUFFER_OFFSET_ALIGNMENT,
   .min_ssbo_alignment = PVR_STORAGE_BUFFER_OFFSET_ALIGNMENT,
};

/** NIR options. */
static const nir_shader_compiler_options nir_options = {
   .lower_pack_32_2x16_split = true,
   .lower_unpack_32_2x16_split = true,
   .lower_extract_byte = true,
   .lower_extract_word = true,
   .discard_is_demote = true,
   .fuse_ffma32 = true,

   .has_f2i32_rtne = true,

   .instance_id_includes_base_index = true,

   .lower_device_index_to_zero = true,

   .lower_bitfield_extract = true,
   .lower_bitfield_insert = true,
   .lower_fdiv = true,
   .lower_ffract = true,
   .lower_find_lsb = true,
   .lower_fquantize2f16 = true,
   .lower_flrp32 = true,
   .lower_fmod = true,
   .lower_fpow = true,
   .lower_fsqrt = true,
   .lower_ftrunc = true,
   .lower_iadd_sat = true,
   .lower_layer_fs_input_to_sysval = true,
   .lower_mul_2x32_64 = true,
   .compact_arrays = true,
   .scalarize_ddx = true,

   .lower_int64_options = ~0U,
   .lower_pack_64_2x32 = true,
   .lower_pack_64_2x32_split = true,
   .lower_unpack_64_2x32_split = true,

   .lower_interpolate_at = true,

   .lower_helper_invocation = true,

   .max_unroll_iterations = 16,
   .max_samples = 4,

   .io_options = nir_io_vectorizer_ignores_types,
};

/**
 * \brief Returns the SPIR-V to NIR options.
 *
 * \return The SPIR-V to NIR options.
 */
const struct spirv_to_nir_options *pco_spirv_options(void)
{
   return &spirv_options;
}

/**
 * \brief Returns the NIR options for a PCO compiler
 * context.
 *
 * \return The NIR options.
 */
const nir_shader_compiler_options *pco_nir_options(void)
{
   return &nir_options;
}

/**
 * \brief Returns the GLSL type size.
 *
 * \param[in] type Type.
 * \param[in] bindless Whether the access is bindless.
 * \return The size.
 */
static int glsl_type_size(const struct glsl_type *type, UNUSED bool bindless)
{
   return glsl_count_attribute_slots(type, false);
}

/**
 * \brief Returns the vectorization with for a given instruction.
 *
 * \param[in] instr Instruction.
 * \param[in] data User data.
 * \return The vectorization width.
 */
static uint8_t vectorize_filter(const nir_instr *instr, UNUSED const void *data)
{
   if (instr->type == nir_instr_type_load_const)
      return 1;

   if (instr->type != nir_instr_type_alu)
      return 0;

   /* TODO */
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   switch (alu->op) {
   default:
      break;
   }

   /* Basic for now. */
   return 2;
}

/**
 * \brief Filter for fragment shader inputs that need to be scalar.
 *
 * \param[in] instr Instruction.
 * \param[in] data User data.
 * \return True if the instruction was found.
 */
static bool frag_in_scalar_filter(const nir_intrinsic_instr *intr, const void *data)
{
   nir_shader *nir = (nir_shader *)data;

   if (intr->intrinsic != nir_intrinsic_load_input &&
       intr->intrinsic != nir_intrinsic_load_interpolated_input) {
      return false;
   }

   gl_varying_slot location = nir_intrinsic_io_semantics(intr).location;
   if (location == VARYING_SLOT_POS)
      return true;

   nir_variable *var =
      nir_find_variable_with_location(nir, nir_var_shader_in, location);
   assert(var);

   enum glsl_interp_mode interp_mode = var->data.interpolation;

   if (intr->intrinsic == nir_intrinsic_load_interpolated_input) {
      nir_intrinsic_instr *bary = nir_src_as_intrinsic(intr->src[0]);
      assert(bary);

      interp_mode = nir_intrinsic_interp_mode(bary);
   }

   if (interp_mode == INTERP_MODE_FLAT)
      return true;

   return false;
}

static void
shared_var_info(const struct glsl_type *type, unsigned *size, unsigned *align)
{
   assert(glsl_type_is_vector_or_scalar(type));

   uint32_t comp_size =
      glsl_type_is_boolean(type) ? 4 : glsl_get_bit_size(type) / 8;
   unsigned length = glsl_get_vector_elements(type);
   *size = comp_size * length, *align = comp_size;
}

/**
 * \brief Checks whether two varying variables are the same.
 *
 * \param[in] out_var The first varying being compared.
 * \param[in] in_var The second varying being compared.
 * \return True if the varyings match.
 */
static bool varyings_match(nir_variable *out_var, nir_variable *in_var)
{
   return in_var->data.location == out_var->data.location &&
          in_var->data.location_frac == out_var->data.location_frac &&
          in_var->type == out_var->type;
}

/**
 * \brief Gather fragment shader data pass.
 *
 * \param[in] b NIR builder.
 * \param[in] intr NIR intrinsic instruction.
 * \param[in,out] cb_data Callback data.
 * \return True if the shader was modified (always return false).
 */
static bool gather_fs_data_pass(struct nir_builder *b,
                                nir_intrinsic_instr *intr,
                                void *cb_data)
{
   pco_data *data = cb_data;

   switch (intr->intrinsic) {
   /* Check whether the shader accesses z/w. */
   case nir_intrinsic_load_input:
   case nir_intrinsic_load_interpolated_input: {
      struct nir_io_semantics io_semantics = nir_intrinsic_io_semantics(intr);
      if (io_semantics.location != VARYING_SLOT_POS)
         return false;

      unsigned component = nir_intrinsic_component(intr);
      unsigned chans = intr->def.num_components;
      assert(component == 2 || chans == 1);

      data->fs.uses.z |= (component == 2);
      data->fs.uses.w |= (component + chans > 3);
      break;
   }

   case nir_intrinsic_load_fs_coeffs_pco: {
      struct nir_io_semantics io_semantics = nir_intrinsic_io_semantics(intr);
      b->shader->info.inputs_read |= BITFIELD64_BIT(io_semantics.location);

      if (io_semantics.location != VARYING_SLOT_POS)
         return false;

      unsigned component = nir_intrinsic_component(intr);
      data->fs.uses.z |= (component == 2);
      data->fs.uses.w |= (component == 3);
      break;
   }

   case nir_intrinsic_load_blend_const_color_rgba:
      data->fs.blend_consts_needed |= PIPE_MASK_RGBA;
      break;

   case nir_intrinsic_load_front_face_op_pco:
      BITSET_SET(b->shader->info.system_values_read, SYSTEM_VALUE_FRONT_FACE);
      break;

   default:
      break;
   }

   return false;
}

/**
 * \brief Gathers fragment shader data.
 *
 * \param[in] nir NIR shader.
 * \param[in,out] data Shader data.
 */
static void gather_fs_data(nir_shader *nir, pco_data *data)
{
   nir_shader_intrinsics_pass(nir, gather_fs_data_pass, nir_metadata_all, data);

   /* If any inputs use smooth shading, then w is needed. */
   if (!data->fs.uses.w) {
      nir_foreach_shader_in_variable (var, nir) {
         if (var->data.interpolation > INTERP_MODE_SMOOTH)
            continue;

         data->fs.uses.w = true;
         break;
      }
   }

   data->fs.uses.fbfetch = nir->info.fs.uses_fbfetch_output;
   data->fs.uses.fbfetch |= data->fs.meta_present.color_write_enable;

   data->fs.uses.early_frag = nir->info.fs.early_fragment_tests;
   data->fs.uses.sample_shading |= nir->info.fs.uses_sample_shading;
}

static void gather_vs_xfb_data(nir_shader *nir, pco_vs_data *vs_data)
{
   if (nir->info.internal)
      return;

   nir_gather_xfb_info_from_intrinsics(nir);
   if (!nir->xfb_info)
      return;

   unsigned xfb_info_size = nir_xfb_info_size(nir->xfb_info->output_count);
   vs_data->xfb_info = rzalloc_size(NULL, xfb_info_size);
   memcpy(vs_data->xfb_info, nir->xfb_info, xfb_info_size);
}

/**
 * \brief Gathers vertex shader data.
 *
 * \param[in] nir NIR shader.
 * \param[in,out] data Shader data.
 */
static void gather_vs_data(nir_shader *nir, pco_data *data)
{
   pco_vs_data *vs_data = &data->vs;
   gather_vs_xfb_data(nir, vs_data);

   vs_data->clip_count = nir->info.clip_distance_array_size;
   vs_data->cull_count = nir->info.cull_distance_array_size;
}

/**
 * \brief Gathers compute shader data.
 *
 * \param[in] nir NIR shader.
 * \param[in,out] data Shader data.
 */
static void gather_cs_data(nir_shader *nir, pco_data *data)
{
   for (unsigned u = 0; u < ARRAY_SIZE(data->cs.workgroup_size); ++u)
      data->cs.workgroup_size[u] = nir->info.workgroup_size[u];
}

/**
 * \brief Checks whether a NIR intrinsic op is atomic.
 *
 * \param[in] op The NIR intrinsic op.
 * \return True if the intrinsic op is atomic, else false.
 */
/* TODO: what about emulated atomic ops? */
static inline bool intr_op_is_atomic(nir_intrinsic_op op)
{
   switch (op) {
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_shared_atomic:
   case nir_intrinsic_shared_atomic_swap:
      return true;

   default:
      break;
   }
   return false;
}

static void gather_common_store_data(nir_intrinsic_instr *intr,
                                     pco_common_data *common)
{
   nir_src *offset_src;
   unsigned num_components;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_push_constant:
      offset_src = &intr->src[0];
      num_components = intr->def.num_components;
      break;

   default:
      return;
   }

   if (nir_src_is_const(*offset_src) && common->push_consts.used != ~0U) {
      unsigned offset = nir_src_as_uint(*offset_src);
      common->push_consts.used =
         MAX2(common->push_consts.used, offset + num_components);
   } else {
      common->push_consts.used = ~0U;
   }
}

/**
 * \brief Gather common data pass.
 *
 * \param[in] b NIR builder.
 * \param[in] intr NIR intrinsic instruction.
 * \param[in,out] cb_data Callback data.
 * \return True if the shader was modified (always return false).
 */
static bool gather_common_data_pass(UNUSED struct nir_builder *b,
                                    nir_intrinsic_instr *intr,
                                    void *cb_data)
{
   pco_data *data = cb_data;
   data->common.uses.atomics |= intr_op_is_atomic(intr->intrinsic);
   gather_common_store_data(intr, &data->common);

   return false;
}

/**
 * \brief Gathers data common to all shader stages.
 *
 * \param[in] nir NIR shader.
 * \param[in,out] data Shader data.
 */
static void gather_common_data(nir_shader *nir, pco_data *data)
{
   nir_shader_intrinsics_pass(nir,
                              gather_common_data_pass,
                              nir_metadata_all,
                              data);

   data->common.scratch = nir->scratch_size;
}

/**
 * \brief Gathers shader data.
 *
 * \param[in] nir NIR shader.
 * \param[in,out] data Shader data.
 */
static void gather_data(nir_shader *nir, pco_data *data)
{
   gather_common_data(nir, data);

   switch (nir->info.stage) {
   case MESA_SHADER_FRAGMENT:
      return gather_fs_data(nir, data);

   case MESA_SHADER_VERTEX:
   case MESA_SHADER_GEOMETRY:
      return gather_vs_data(nir, data);

   case MESA_SHADER_COMPUTE:
      return gather_cs_data(nir, data);

   default:
      break;
   }

   UNREACHABLE("");
}

static bool should_vectorize_mem_cb(unsigned align_mul,
                                    unsigned align_offset,
                                    unsigned bit_size,
                                    unsigned num_components,
                                    int64_t hole_size,
                                    nir_intrinsic_instr *low,
                                    nir_intrinsic_instr *high,
                                    void *data)
{
   if (bit_size > 32 || hole_size > 0)
      return false;

   /* Retyping a physical dereference must keep each new component aligned.
    * For example, two byte vectors at byte alignment cannot be treated as
    * a single vector of halfwords.
    */
   if (low->intrinsic == nir_intrinsic_load_deref &&
       nir_deref_mode_may_be(nir_src_as_deref(low->src[0]), nir_var_mem_global) &&
       (bit_size != low->def.bit_size || bit_size != high->def.bit_size) &&
       ((align_mul | align_offset) & ((bit_size / 8) - 1)))
      return false;

   /* Keep explicit buffer operations in the dword format expected by PCO.
    * Dereferences can still be combined at their storage width because the
    * memory access lowering pass will convert those accesses afterward.
    */
   if (bit_size < 32 &&
       low->intrinsic != nir_intrinsic_load_deref &&
       low->intrinsic != nir_intrinsic_store_deref)
      return false;

   if (bit_size == 32 && ((align_mul | align_offset) & 3))
      return false;

   if (num_components > 4 || !nir_num_components_valid(num_components))
      return false;

   if (bit_size == 32) {
      unsigned align = util_next_power_of_two(num_components * sizeof(uint32_t));
      if ((align_mul | align_offset) & (align - 1))
         return false;
   }

   return true;
}

/* PCO integer ALU instructions work on 32-bit registers. Keep narrow
 * storage and bitcasts intact, and widen only arithmetic and comparisons.
 */
static unsigned
pco_lower_int_bit_size(const nir_instr *instr, UNUSED void *data)
{
   if (instr->type != nir_instr_type_alu)
      return 0;

   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   const nir_op_info *info = &nir_op_infos[alu->op];

   if (info->is_conversion || nir_op_is_vec_or_mov(alu->op) ||
       alu->op == nir_op_bcsel)
      return 0;

   for (unsigned i = 0; i < info->num_inputs; i++) {
      const nir_alu_type type = info->input_types[i];
      if (nir_alu_type_get_type_size(type) || type == nir_type_bool)
         continue;
      if (type != nir_type_int && type != nir_type_uint)
         return 0;
   }

   const nir_alu_type out = nir_alu_type_get_base_type(info->output_type);
   if (out != nir_type_uint && out != nir_type_int && out != nir_type_bool)
      return 0;

   if (!nir_alu_type_get_type_size(info->output_type) &&
       (alu->def.bit_size == 8 || alu->def.bit_size == 16))
      return 32;

   for (unsigned i = 0; i < info->num_inputs; i++) {
      const unsigned bits = alu->src[i].src.ssa->bit_size;
      if (!nir_alu_type_get_type_size(info->input_types[i]) &&
          (bits == 8 || bits == 16))
         return 32;
   }

   return 0;
}

static bool
fold_constant_address_add(nir_builder *b, nir_instr *instr, UNUSED void *data)
{
   if (instr->type != nir_instr_type_alu)
      return false;

   nir_alu_instr *add = nir_instr_as_alu(instr);
   if (add->op != nir_op_uadd64_32 || !nir_src_is_const(add->src[2].src))
      return false;

   b->cursor = nir_before_instr(instr);
   uint64_t offset = nir_alu_src_as_uint(add->src[2]);
   if (!offset) {
      nir_def_replace(&add->def, nir_vec2(b, nir_ssa_for_alu_src(b, add, 0),
                                         nir_ssa_for_alu_src(b, add, 1)));
      return true;
   }

   nir_def *base = add->src[0].src.ssa;
   if (add->src[1].src.ssa != base || add->src[0].swizzle[0] != 0 ||
       add->src[1].swizzle[0] != 1 || !nir_src_is_alu(add->src[0].src))
      return false;

   nir_alu_instr *parent = nir_src_as_alu(add->src[0].src);
   if (parent->op != nir_op_uadd64_32 || !nir_src_is_const(parent->src[2].src))
      return false;

   /* Preserve the high-word carry when both increments exceed one dword. */
   offset += nir_alu_src_as_uint(parent->src[2]);
   if (offset > UINT32_MAX)
      return false;

   nir_def_replace(&add->def,
                   nir_uadd64_32(b, nir_ssa_for_alu_src(b, parent, 0),
                                 nir_ssa_for_alu_src(b, parent, 1),
                                 nir_imm_intN_t(b, offset, 32)));
   return true;
}

static void pco_nir_opt(pco_ctx *ctx, nir_shader *nir, bool algebraic)
{
   bool progress;

   unsigned count = 0;
   do {
      progress = false;

      if (count++ > 1000) {
         printf("WARNING! Infinite opt loop!\n");
         break;
      }

      NIR_PASS(progress, nir, nir_shrink_vec_array_vars, nir_var_function_temp);
      NIR_PASS(progress, nir, nir_opt_deref);

      bool progress_opt_memcpy = false;
      NIR_PASS(progress_opt_memcpy, nir, nir_opt_memcpy);
      progress |= progress_opt_memcpy;

      if (progress_opt_memcpy)
         NIR_PASS(progress, nir, nir_split_var_copies);

      NIR_PASS(progress, nir, nir_lower_vars_to_ssa);

      if (!nir->info.var_copies_lowered)
         NIR_PASS(progress, nir, nir_opt_find_array_copies);
      NIR_PASS(progress, nir, nir_opt_copy_prop_vars);
      NIR_PASS(progress, nir, nir_opt_dead_write_vars);

      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_remove_phis);
      NIR_PASS(progress, nir, nir_opt_dce);
      NIR_PASS(progress, nir, nir_opt_dead_cf);
      NIR_PASS(progress, nir, nir_opt_cse);
      NIR_PASS(progress, nir, nir_opt_if, nir_opt_if_optimize_phi_true_false);
      nir_opt_peephole_select_options peep_opts = {
         .limit = 64,
         .expensive_alu_ok = true,
      };
      NIR_PASS(progress, nir, nir_opt_peephole_select, &peep_opts);

      NIR_PASS(progress, nir, nir_lower_int64);

      NIR_PASS(progress, nir, nir_opt_phi_precision);
      NIR_PASS(progress, nir, nir_lower_alu);
      NIR_PASS(progress, nir, nir_lower_pack);

      if (algebraic) {
         NIR_PASS(progress, nir, nir_opt_algebraic);
         NIR_PASS(progress, nir, pco_nir_lower_algebraic);
         NIR_PASS(progress, nir, nir_shader_instructions_pass,
                  fold_constant_address_add, nir_metadata_control_flow, NULL);
      }

      NIR_PASS(progress, nir, nir_opt_constant_folding);

      nir_load_store_vectorize_options vectorize_opts = {
         .modes = nir_var_mem_ubo | nir_var_mem_ssbo | nir_var_mem_global,
         .callback = should_vectorize_mem_cb,
      };
      NIR_PASS(progress, nir, nir_opt_load_store_vectorize, &vectorize_opts);

      NIR_PASS(progress, nir, nir_opt_shrink_stores, false);
      NIR_PASS(progress, nir, nir_opt_shrink_vectors, true);

      NIR_PASS(progress, nir, nir_opt_loop);
      NIR_PASS(progress, nir, nir_lower_alu_to_scalar, NULL, NULL);
      NIR_PASS(progress, nir, nir_opt_undef);
      NIR_PASS(progress, nir, nir_opt_loop_unroll);
   } while (progress);
}

static bool check_mem_writes(nir_builder *b,
                             nir_intrinsic_instr *intr,
                             UNUSED void *cb_data)
{
   b->shader->info.writes_memory |= nir_intrinsic_writes_external_memory(intr);
   return false;
}

static bool preserve_uniform_coordinate_scale(nir_builder *b, nir_alu_instr *alu,
                                               void *data);

static bool needs_rounding_signed_zero_lowering(const nir_instr *instr,
                                                const void *data)
{
   if (instr->type != nir_instr_type_alu)
      return false;

   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->def.bit_size != 32 ||
       !nir_alu_instr_is_signed_zero_preserve(alu))
      return false;

   switch (alu->op) {
   case nir_op_fceil:
   case nir_op_ffloor:
   case nir_op_ftrunc:
   case nir_op_ffract:
   case nir_op_fsign:
      return true;
   default:
      return false;
   }
}

static nir_def *
lower_rounding_signed_zero(nir_builder *b, nir_instr *instr, void *data)
{
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   nir_def *src = nir_ssa_for_alu_src(b, alu, 0);
   nir_def *result = &alu->def;

   /* Use the bit pattern since a USC float comparison can discard the sign
    * of zero. Floor, ceil and trunc retain the input sign for a zero result.
    * Fract returns positive zero for an integral input.
    */
   const uint32_t sign_bit = 0x80000000u;
   switch (alu->op) {
   case nir_op_fsign:
      return nir_bcsel(b,
                       nir_ieq_imm(b, nir_iand_imm(b, src, ~sign_bit), 0),
                       src,
                       result);
   case nir_op_ffract:
      return nir_bcsel(b,
                       nir_ieq_imm(b, nir_iand_imm(b, result, ~sign_bit), 0),
                       nir_imm_int(b, 0),
                       result);
   default:
      return nir_bcsel(b,
                       nir_ieq_imm(b, nir_iand_imm(b, result, ~sign_bit), 0),
                       nir_iand_imm(b, src, sign_bit),
                       result);
   }
}

static bool
needs_float_minmax_lowering(const nir_instr *instr, const void *data)
{
   if (instr->type != nir_instr_type_alu)
      return false;

   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   return alu->def.bit_size == 32 &&
          (alu->op == nir_op_fmin || alu->op == nir_op_fmax) &&
          (nir_alu_instr_is_signed_zero_preserve(alu) ||
           nir_alu_instr_is_nan_preserve(alu));
}

static nir_def *
lower_float_minmax(nir_builder *b, nir_instr *instr, void *data)
{
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   nir_def *a = nir_ssa_for_alu_src(b, alu, 0);
   nir_def *c = nir_ssa_for_alu_src(b, alu, 1);
   if (alu->def.num_components == 1 &&
       !nir_is_denorm_flush_to_zero(b->shader->info.float_controls_execution_mode, 32)) {
      for (unsigned i = 0; i < 2; i++) {
         if (!nir_src_is_const(alu->src[i].src) ||
             (nir_alu_src_as_uint(alu->src[i]) & 0x7fffffff))
            continue;
         nir_def *zero = i ? c : a;
         nir_def *x = i ? a : c;
         /* Unsigned FP32 encodings from +0 through +inf are contiguous.
          * Signed integer order starts at -0 and reaches -inf before any
          * negative NaN. Select x in the desired interval, or the literal
          * zero otherwise, including its sign for unordered comparisons. */
         nir_def *in_range = alu->op == nir_op_fmax ?
            nir_ult_imm(b, x, 0x7f800001) : nir_ilt_imm(b, x, -0x007fffff);
         return nir_bcsel(b, in_range, x, zero);
      }
   }
   nir_def *abs_a = nir_iand_imm(b, a, 0x7fffffff);
   nir_def *abs_c = nir_iand_imm(b, c, 0x7fffffff);
   nir_def *result = &alu->def;

   /* FP32 min/max must choose the numeric operand when exactly one is NaN.
    * Classify the operands by bits so the hardware compare cannot flush or
    * otherwise modify their values.
    */
   if (nir_alu_instr_is_nan_preserve(alu)) {
      nir_def *infinity = nir_imm_int(b, 0x7f800000);
      result = nir_bcsel(b, nir_ult(b, infinity, abs_c), a, result);
      result = nir_bcsel(b, nir_ult(b, infinity, abs_a), c, result);
   }

   /* Zeroes compare equal in hardware. Choose the negative zero for min and
    * the positive zero for max when the two inputs have different signs.
    */
   if (nir_alu_instr_is_signed_zero_preserve(alu)) {
      nir_def *both_zero = nir_ieq_imm(b, nir_ior(b, abs_a, abs_c), 0);
      nir_def *zero = alu->op == nir_op_fmin ? nir_ior(b, a, c)
                                           : nir_iand(b, a, c);
      result = nir_bcsel(b, both_zero, zero, result);
   }

   return result;
}

static bool mask_inactive_fragment_write(nir_builder *b,
                                         nir_intrinsic_instr *intr,
                                         void *data);

/**
 * \brief Runs pre-processing passes on a NIR shader.
 *
 * \param[in] ctx PCO compiler context.
 * \param[in,out] nir NIR shader.
 */
void pco_preprocess_nir(pco_ctx *ctx, nir_shader *nir)
{
   nir_shader_lower_instructions(nir,
                                 needs_rounding_signed_zero_lowering,
                                 lower_rounding_signed_zero,
                                 NULL);
   nir_shader_lower_instructions(nir,
                                 needs_float_minmax_lowering,
                                 lower_float_minmax,
                                 NULL);

   if (nir->info.stage == MESA_SHADER_FRAGMENT && !nir->info.internal &&
       !nir->info.float_controls_execution_mode)
      NIR_PASS(_, nir, nir_shader_alu_pass, preserve_uniform_coordinate_scale,
               nir_metadata_all, NULL);

   if (nir->info.stage == MESA_SHADER_FRAGMENT)
      nir_shader_intrinsics_pass(nir, check_mem_writes, nir_metadata_all, NULL);

   if (nir->info.stage == MESA_SHADER_COMPUTE)
      NIR_PASS(_, nir, pco_nir_compute_instance_check);

   if (nir->info.internal)
      NIR_PASS(_, nir, nir_lower_returns);

   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      const struct nir_lower_sysvals_to_varyings_options sysvals_to_varyings = {
         .frag_coord = true,
         .point_coord = true,
         .primitive_id = nir->info.stage == MESA_SHADER_FRAGMENT,
      };
      NIR_PASS(_, nir, nir_lower_sysvals_to_varyings, &sysvals_to_varyings);
      NIR_PASS(_, nir, nir_lower_terminate_to_demote);
      NIR_PASS(_, nir, nir_lower_halt_to_return);
      NIR_PASS(_, nir, nir_lower_returns);

      if (nir->info.internal)
         NIR_PASS(_, nir, nir_lower_helper_writes, true);
      else
         NIR_PASS(_, nir, nir_shader_intrinsics_pass,
                  mask_inactive_fragment_write, nir_metadata_none, NULL);
   }

   NIR_PASS(_, nir, nir_lower_system_values);

   /* Volatile HelperInvocation reads are turned into is_helper_invocation
    * by system-value lowering. Track them after that pass and after all
    * terminate operations have been lowered to demote.
    */
   if (nir->info.stage == MESA_SHADER_FRAGMENT)
      NIR_PASS(_, nir, nir_lower_is_helper_invocation);

   if (nir->info.stage == MESA_SHADER_COMPUTE) {
      NIR_PASS(_,
               nir,
               nir_lower_compute_system_values,
               &(nir_lower_compute_system_values_options){
                  .lower_cs_local_id_to_index = true,
               });
   }

   NIR_PASS(_, nir, pco_nir_lower_subgroups);

   NIR_PASS(_,
            nir,
            nir_lower_io_vars_to_temporaries,
            nir_shader_get_entrypoint(nir),
            nir_var_shader_out | nir_var_shader_in);

   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   NIR_PASS(_, nir, nir_split_var_copies);
   NIR_PASS(_, nir, nir_lower_var_copies);
   NIR_PASS(_, nir, nir_split_per_member_structs);
   NIR_PASS(_,
            nir,
            nir_split_struct_vars,
            nir_var_function_temp | nir_var_shader_temp);
   NIR_PASS(_,
            nir,
            nir_split_array_vars,
            nir_var_function_temp | nir_var_shader_temp);

   pco_nir_opt(ctx, nir, true);

   NIR_PASS(_,
            nir,
            nir_lower_indirect_derefs_to_if_else_trees,
            nir_var_shader_in | nir_var_shader_out,
            UINT32_MAX);

   NIR_PASS(_, nir, nir_lower_vars_to_ssa);

   if (!nir->info.internal) {
      /* TODO: test with different size_threshold values. */
      NIR_PASS(_,
               nir,
               nir_lower_vars_to_scratch,
               8,
               glsl_get_natural_size_align_bytes,
               glsl_get_word_size_align_bytes);
   }

   NIR_PASS(_,
            nir,
            nir_lower_indirect_derefs_to_if_else_trees,
            nir_var_function_temp,
            UINT32_MAX);

   pco_nir_opt(ctx, nir, true);
   NIR_PASS(_, nir, nir_lower_bit_size, pco_lower_int_bit_size, NULL);
   NIR_PASS(_, nir, nir_opt_idiv_const, 32);
   NIR_PASS(_,
            nir,
            nir_lower_idiv,
            &(nir_lower_idiv_options){
               .allow_fp16 = false,
            });

   NIR_PASS(_, nir, nir_scale_fdiv);
   NIR_PASS(_, nir, nir_lower_frexp);
   NIR_PASS(_, nir, nir_lower_flrp, 32, true);

   NIR_PASS(_, nir, nir_remove_dead_derefs);
   NIR_PASS(_, nir, nir_opt_undef);
   NIR_PASS(_, nir, nir_lower_undef_to_zero);
   NIR_PASS(_, nir, nir_opt_cse);
   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_,
            nir,
            nir_remove_dead_variables,
            nir_var_function_temp | nir_var_shader_temp,
            NULL);

   /* Fold constant offset srcs for IO. */
   NIR_PASS(_,
            nir,
            nir_opt_constant_folding);

   NIR_PASS(_,
            nir,
            nir_lower_io_array_vars_to_elements_no_indirects,
            nir->info.stage == MESA_SHADER_VERTEX);

   pco_nir_opt(ctx, nir, true);

   if (pco_should_print_nir(nir)) {
      puts("after pco_preprocess_nir:");
      nir_print_shader(nir, stdout);
   }
}

static bool can_remove_var(nir_variable *var, UNUSED void *data)
{
   return !var->data.always_active_io;
}

/**
 * \brief Performs linking optimizations on consecutive NIR shader stages.
 *
 * \param[in] ctx PCO compiler context.
 * \param[in,out] producer NIR producer shader.
 * \param[in,out] consumer NIR consumer shader.
 * \param[in,out] producer_data Producer shader data.
 * \param[in,out] consumer_data Consumer shader data.
 */
void pco_link_nir(pco_ctx *ctx,
                  nir_shader *producer,
                  nir_shader *consumer,
                  pco_data *producer_data,
                  pco_data *consumer_data)
{
   pco_nir_link_multiview(producer, consumer, consumer_data);
   pco_nir_link_clip_cull_vars(producer, consumer);

   nir_lower_io_array_vars_to_elements(producer, consumer);
   nir_validate_shader(producer, "after nir_lower_io_array_vars_to_elements");
   nir_validate_shader(consumer, "after nir_lower_io_array_vars_to_elements");

   NIR_PASS(_, producer, nir_lower_io_vars_to_scalar, nir_var_shader_out);
   NIR_PASS(_, consumer, nir_lower_io_vars_to_scalar, nir_var_shader_in);

   pco_nir_opt(ctx, producer, true);
   pco_nir_opt(ctx, consumer, true);

   if (nir_link_opt_varyings(producer, consumer))
      pco_nir_opt(ctx, consumer, true);

   nir_remove_dead_variables_options rdv = {
      .can_remove_var = can_remove_var,
   };

   NIR_PASS(_, producer, nir_remove_dead_variables, nir_var_shader_out, &rdv);
   NIR_PASS(_, consumer, nir_remove_dead_variables, nir_var_shader_in, &rdv);

   bool progress = nir_remove_unused_varyings(producer, consumer);
   nir_compact_varyings(producer, consumer, true);

   if (progress) {
      NIR_PASS(_, producer, nir_lower_global_vars_to_local);
      NIR_PASS(_, consumer, nir_lower_global_vars_to_local);

      NIR_PASS(_,
               producer,
               nir_lower_indirect_derefs_to_if_else_trees,
               nir_var_shader_in | nir_var_shader_out,
               UINT32_MAX);
      NIR_PASS(_,
               consumer,
               nir_lower_indirect_derefs_to_if_else_trees,
               nir_var_shader_in | nir_var_shader_out,
               UINT32_MAX);

      pco_nir_opt(ctx, producer, true);
      pco_nir_opt(ctx, consumer, true);
   }

   NIR_PASS(_, producer, nir_opt_vectorize_io_vars, nir_var_shader_out);
   NIR_PASS(_, producer, nir_opt_combine_stores, nir_var_shader_out);
   NIR_PASS(_, consumer, nir_opt_vectorize_io_vars, nir_var_shader_in);

   if (pco_should_print_nir(producer)) {
      puts("producer after pco_link_nir:");
      nir_print_shader(producer, stdout);
   }

   if (pco_should_print_nir(consumer)) {
      puts("consumer after pco_link_nir:");
      nir_print_shader(consumer, stdout);
   }
}

/**
 * \brief Performs reverse linking optimizations on consecutive NIR shader
 * stages.
 *
 * \param[in] ctx PCO compiler context.
 * \param[in,out] producer NIR producer shader.
 * \param[in,out] consumer NIR consumer shader.
 */
void pco_rev_link_nir(pco_ctx *ctx, nir_shader *producer, nir_shader *consumer)
{
   /* Propagate back/adjust the interpolation qualifiers. */
   nir_foreach_shader_in_variable (in_var, consumer) {
      if (in_var->data.location == VARYING_SLOT_POS ||
          in_var->data.location == VARYING_SLOT_PNTC) {
         in_var->data.interpolation = INTERP_MODE_NOPERSPECTIVE;
      } else if (in_var->data.interpolation == INTERP_MODE_NONE) {
         in_var->data.interpolation = INTERP_MODE_SMOOTH;
      }

      nir_foreach_shader_out_variable (out_var, producer) {
         if (!varyings_match(out_var, in_var))
            continue;

         out_var->data.interpolation = in_var->data.interpolation;
         break;
      }
   }

   if (pco_should_print_nir(producer)) {
      puts("producer after pco_rev_link_nir:");
      nir_print_shader(producer, stdout);
   }

   if (pco_should_print_nir(consumer)) {
      puts("consumer after pco_rev_link_nir:");
      nir_print_shader(consumer, stdout);
   }
}

/* Keep memory operations ordered when lowering scoped SPIR-V barriers to
 * coherent accesses. Backend writes complete before later storage operations,
 * and reads in these shaders bypass per-USC caches.
 */
static bool protect_vulkan_memory_access(UNUSED nir_builder *b,
                                         nir_intrinsic_instr *intr,
                                         UNUSED void *data)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_deref:
   case nir_intrinsic_store_deref:
      if (!nir_deref_mode_may_be(nir_src_as_deref(intr->src[0]),
                                 nir_var_mem_ssbo | nir_var_mem_global))
         return false;
      break;

   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_store_ssbo:
   case nir_intrinsic_load_global:
   case nir_intrinsic_store_global:
   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_store:
      break;

   default:
      return false;
   }

   unsigned access = nir_intrinsic_access(intr);
   unsigned ordered = (access | ACCESS_COHERENT | ACCESS_VOLATILE) &
                      ~ACCESS_CAN_REORDER;
   if (ordered == access)
      return false;

   nir_intrinsic_set_access(intr, ordered);
   return true;
}

static bool robustness_filter(const nir_intrinsic_instr *intr,
                              const void *data)
{
   const pco_common_data *common = data;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_ubo:
      return common->robust_buffer_access || common->robust_uniform_buffer_access;

   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_store_ssbo:
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
      return common->robust_buffer_access || common->robust_storage_buffer_access;

   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap: {
      enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
      /* Render-pass input access is constrained by the fragment footprint. */
      return common->robust_image_access &&
             dim != GLSL_SAMPLER_DIM_SUBPASS &&
             dim != GLSL_SAMPLER_DIM_SUBPASS_MS;
   }

   default:
      return false;
   }
}

/* Keep load grouping within a single read-only fragment block. In particular,
 * do this before Vulkan texture derefs become backend array-index sources, so
 * nir_opt_group_loads can identify the actual resource. Resource writes,
 * control flow and non-ordinary sample modes retain their existing order.
 * The post-RA sample scheduler still proves every physical dependency and
 * retains both waits, with at most one request on each DRC.
 */
static bool can_group_sample_loads(nir_shader *nir)
{
   const bool vertex = nir->info.stage == MESA_SHADER_VERTEX;
   if ((!vertex && nir->info.stage != MESA_SHADER_FRAGMENT) || nir->info.internal)
      return false;

   unsigned functions = 0;
   nir_foreach_function_impl (impl, nir) {
      if (++functions != 1 || !impl->function->is_entrypoint)
         return false;
   }
   if (functions != 1)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   unsigned blocks = 0, samples = 0;
   nir_foreach_block (block, impl) {
      if (++blocks != 1)
         return false;
      nir_foreach_instr (instr, block) {
         if (instr->type == nir_instr_type_tex) {
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            if ((tex->op != nir_texop_tex && !(vertex && tex->op == nir_texop_txl)) ||
                tex->sampler_dim != GLSL_SAMPLER_DIM_2D || tex->is_array ||
                tex->is_sparse || tex->is_shadow || tex->texture_non_uniform ||
                tex->sampler_non_uniform || tex->coord_components != 2 ||
                tex->def.bit_size != 32 ||
                nir_alu_type_get_base_type(tex->dest_type) != nir_type_float)
               return false;
            for (unsigned s = 0; s < tex->num_srcs; ++s) {
               switch (tex->src[s].src_type) {
               case nir_tex_src_coord:
               case nir_tex_src_texture_deref:
               case nir_tex_src_sampler_deref:
               case nir_tex_src_texture_handle:
               case nir_tex_src_sampler_handle:
                  break;
               case nir_tex_src_lod:
                  if (!vertex || tex->op != nir_texop_txl)
                     return false;
                  break;
               default:
                  return false;
               }
            }
            ++samples;
         } else if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_store_output:
               continue;
            case nir_intrinsic_store_deref:
               if (!nir_deref_mode_is(nir_src_as_deref(intr->src[0]),
                                      nir_var_shader_out))
                  return false;
               continue;
            case nir_intrinsic_load_deref:
               if (!nir_deref_mode_is_one_of(nir_src_as_deref(intr->src[0]),
                                             nir_var_shader_in | nir_var_uniform))
                  return false;
               break;
            case nir_intrinsic_load_preamble:
               if (!vertex)
                  return false;
               break;
            case nir_intrinsic_load_ubo:
            case nir_intrinsic_load_ubo_vec4:
            case nir_intrinsic_load_push_constant:
            case nir_intrinsic_load_uniform:
            case nir_intrinsic_load_input:
            case nir_intrinsic_load_interpolated_input:
            case nir_intrinsic_load_barycentric_pixel:
            case nir_intrinsic_load_barycentric_centroid:
            case nir_intrinsic_load_barycentric_sample:
            case nir_intrinsic_load_barycentric_at_sample:
            case nir_intrinsic_load_barycentric_at_offset:
            case nir_intrinsic_vulkan_resource_index:
            case nir_intrinsic_vulkan_resource_reindex:
            case nir_intrinsic_load_vulkan_descriptor:
               break;
            default:
               return false;
            }
            if (!nir_intrinsic_can_reorder(intr))
               return false;
         } else if (instr->type != nir_instr_type_alu &&
                    instr->type != nir_instr_type_load_const &&
                    instr->type != nir_instr_type_deref &&
                    instr->type != nir_instr_type_undef) {
            return false;
         }
      }
   }
   return samples >= 2;
}

/**
 * \brief Lowers a NIR shader.
 *
 * \param[in] ctx PCO compiler context.
 * \param[in,out] nir NIR shader.
 * \param[in,out] data Shader data.
 */
/* Rogue buffer loads read dwords. Reuse NIR's aligned load and masked
 * store lowering for integer storage with smaller component sizes.
 */
static nir_mem_access_size_align
pco_mem_access_size(nir_intrinsic_op intrin, uint8_t bytes, uint8_t bit_size,
                    uint32_t align_mul, uint32_t align_offset,
                    bool offset_is_const, enum gl_access_qualifier access,
                    const void *data)
{
   return (nir_mem_access_size_align){
      .num_components = bit_size < 32 ? 1 : MIN2(4, bytes / (bit_size / 8)),
      .bit_size = MAX2(bit_size, 32),
      .align = 4,
      .shift = nir_mem_access_shift_method_scalar,
   };
}

/* Both uncovered lanes and lanes demoted by the shader are helpers. Keep
 * them available for derivatives and exclude them from external writes.
 */
static bool mask_inactive_fragment_write(nir_builder *b,
                                         nir_intrinsic_instr *intr,
                                         UNUSED void *data)
{
   if (!nir_intrinsic_writes_external_memory(intr))
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *coverage = nir_load_sample_mask_in(b);
   nir_def *active = nir_iand(b, nir_ine_imm(b, coverage, 0),
                             nir_inot(b, nir_is_helper_invocation(b, 1)));
   nir_if *covered = nir_push_if(b, active);
   nir_instr_remove(&intr->instr);
   nir_builder_instr_insert(b, &intr->instr);

   const bool has_result = nir_intrinsic_infos[intr->intrinsic].has_dest;
   nir_def *inactive = NULL;
   if (has_result) {
      nir_push_else(b, covered);
      inactive = nir_imm_zero(b, intr->def.num_components, intr->def.bit_size);
   }
   nir_pop_if(b, covered);

   if (has_result) {
      nir_def *result = nir_if_phi(b, &intr->def, inactive);
      nir_def_rewrite_uses(&intr->def, result);
      nir_phi_instr *phi = nir_instr_as_phi(nir_def_instr(result));
      nir_phi_src *written = nir_phi_get_src_from_block(phi, intr->instr.block);
      nir_src_rewrite(&written->src, &intr->def);
   }

   return true;
}

static bool lower_bounded_global_load(nir_builder *b,
                                      nir_intrinsic_instr *intr,
                                      UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_global_bounded)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *base = intr->src[0].ssa;
   nir_def *bound = intr->src[1].ssa;
   nir_def *offset = intr->src[2].ssa;
   const unsigned channels = intr->def.num_components;
   const unsigned bits = intr->def.bit_size;
   const unsigned bytes = channels * bits / 8;
   nir_def *in_bounds = nir_iand(b, nir_uge_imm(b, bound, bytes),
      nir_uge(b, nir_iadd_imm(b, bound, -(int)bytes), offset));

   nir_if *inside = nir_push_if(b, in_bounds);
   nir_def *addr = nir_iadd(b, base, nir_u2u64(b, offset));
   nir_def *value = nir_load_global(b, channels, bits, addr,
      .access = nir_intrinsic_access(intr),
      .align_mul = nir_intrinsic_align_mul(intr),
      .align_offset = nir_intrinsic_align_offset(intr));
   nir_push_else(b, inside);
   nir_def *zero = nir_imm_zero(b, channels, bits);
   nir_pop_if(b, inside);
   nir_def_replace(&intr->def, nir_if_phi(b, value, zero));
   return true;
}

static bool lower_sub_dword_global_address(nir_builder *b,
                                          nir_intrinsic_instr *intr,
                                          UNUSED void *data)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_global_2x32: {
      if (intr->def.bit_size >= 32)
         return false;

      b->cursor = nir_before_instr(&intr->instr);
      nir_def *value = nir_load_global(
         b, intr->def.num_components, intr->def.bit_size,
         nir_pack_64_2x32(b, intr->src[0].ssa),
         .access = nir_intrinsic_access(intr),
         .align_mul = nir_intrinsic_align_mul(intr),
         .align_offset = nir_intrinsic_align_offset(intr));
      nir_def_replace(&intr->def, value);
      return true;
   }
   case nir_intrinsic_store_global_2x32:
      if (intr->src[0].ssa->bit_size >= 32)
         return false;

      b->cursor = nir_before_instr(&intr->instr);
      nir_store_global(b, intr->src[0].ssa,
                       nir_pack_64_2x32(b, intr->src[1].ssa),
                       .write_mask = nir_intrinsic_write_mask(intr),
                       .access = nir_intrinsic_access(intr),
                       .align_mul = nir_intrinsic_align_mul(intr),
                       .align_offset = nir_intrinsic_align_offset(intr));
      nir_instr_remove(&intr->instr);
      return true;
   default:
      return false;
   }
}

static bool pack_global_address(nir_builder *b,
                                nir_intrinsic_instr *intr,
                                UNUSED void *data)
{
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *value;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_global:
      value = nir_load_global_2x32(b, intr->def.num_components, intr->def.bit_size,
         nir_unpack_64_2x32(b, intr->src[0].ssa),
         .access = nir_intrinsic_access(intr),
         .align_mul = nir_intrinsic_align_mul(intr),
         .align_offset = nir_intrinsic_align_offset(intr));
      break;
   case nir_intrinsic_store_global:
      nir_store_global_2x32(b, intr->src[0].ssa,
         nir_unpack_64_2x32(b, intr->src[1].ssa),
         .write_mask = nir_intrinsic_write_mask(intr),
         .access = nir_intrinsic_access(intr),
         .align_mul = nir_intrinsic_align_mul(intr),
         .align_offset = nir_intrinsic_align_offset(intr));
      nir_instr_remove(&intr->instr);
      return true;
   case nir_intrinsic_global_atomic:
      value = nir_global_atomic_2x32(b, intr->def.bit_size,
         nir_unpack_64_2x32(b, intr->src[0].ssa), intr->src[1].ssa,
         .atomic_op = nir_intrinsic_atomic_op(intr));
      break;
   case nir_intrinsic_global_atomic_swap:
      value = nir_global_atomic_swap_2x32(b, intr->def.bit_size,
         nir_unpack_64_2x32(b, intr->src[0].ssa), intr->src[1].ssa, intr->src[2].ssa,
         .atomic_op = nir_intrinsic_atomic_op(intr));
      break;
   default:
      return false;
   }
   nir_def_replace(&intr->def, value);
   return true;
}

static bool
lower_physical_pointer_index(nir_builder *b, nir_instr *instr, UNUSED void *data)
{
   if (instr->type != nir_instr_type_deref)
      return false;

   nir_deref_instr *deref = nir_instr_as_deref(instr);
   if (deref->deref_type != nir_deref_type_ptr_as_array ||
       !nir_deref_mode_is(deref, nir_var_mem_global))
      return false;

   /* The two-word address format adds a zero-extended offset. Pointer
    * arithmetic can move backwards, including when NIR merges loads.
    * Keep the signed index and full stride product until after the add.
    */
   const unsigned stride = nir_deref_instr_array_stride(deref);
   unsigned align_mul = 0, align_offset = 0;
   nir_get_explicit_deref_align(deref, false, &align_mul, &align_offset);

   b->cursor = nir_before_instr(instr);
   nir_def *base = nir_pack_64_2x32(b, deref->parent.ssa);
   nir_def *index = nir_i2i64(b, deref->arr.index.ssa);
   nir_def *offset = nir_imul_imm(b, index, stride);
   nir_def *addr = nir_unpack_64_2x32(b, nir_iadd(b, base, offset));
   nir_deref_instr *cast = nir_build_deref_cast_with_alignment(
      b, addr, deref->modes, deref->type, stride, align_mul, align_offset);
   nir_def_replace(&deref->def, &cast->def);
   return true;
}

void pco_lower_nir(pco_ctx *ctx, nir_shader *nir, pco_data *data)
{
   if (nir->info.stage == MESA_SHADER_VERTEX && nir->xfb_info)
      pco_nir_link_clip_cull_vars(nir, NULL);

   NIR_PASS(_,
            nir,
            nir_opt_access,
            &(nir_opt_access_options){ .is_vulkan = true });

   NIR_PASS(_, nir, nir_opt_barrier_modes);
   NIR_PASS(_, nir, nir_opt_combine_barriers, NULL, NULL);
   if (nir->info.assume_no_data_races) {
      NIR_PASS(_, nir, nir_lower_memory_model);
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, protect_vulkan_memory_access,
               nir_metadata_control_flow, NULL);
   }

   const bool allow_shared_spill = nir->info.stage == MESA_SHADER_COMPUTE &&
                                   data->cs.local_mem_dwords != 0;
   if (!allow_shared_spill)
      NIR_PASS(_, nir, pco_nir_lower_barriers, data);

   if (!nir->info.assume_no_data_races)
      NIR_PASS(_, nir, nir_lower_memory_model);

   NIR_PASS(_, nir, nir_opt_licm);

   NIR_PASS(_, nir, nir_lower_memcpy);

   if (nir->info.stage == MESA_SHADER_FRAGMENT)
      NIR_PASS(_, nir, nir_opt_vectorize_io_vars, nir_var_shader_out);

   if (data->common.variable_storage_buffer_pointers) {
      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_ubo,
               nir_address_format_vec2_index_32bit_offset);
      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_ssbo,
               nir_address_format_64bit_bounded_global);
      NIR_PASS(_, nir, nir_shader_intrinsics_pass,
               lower_bounded_global_load, nir_metadata_none, NULL);
   } else {
      NIR_PASS(_, nir, nir_lower_explicit_io,
               nir_var_mem_ubo | nir_var_mem_ssbo,
               nir_address_format_vec2_index_32bit_offset);
   }

   NIR_PASS(_, nir, nir_shader_instructions_pass, lower_physical_pointer_index,
            nir_metadata_control_flow, NULL);
   NIR_PASS(_,
            nir,
            nir_lower_explicit_io,
            nir_var_mem_global,
            nir_address_format_2x32bit_global);
   NIR_PASS(_, nir, pco_nir_lower_algebraic);

   nir_move_options move_options = nir_move_load_global | nir_move_load_ubo |
                                   nir_move_load_ssbo | nir_move_load_input |
                                   nir_move_load_frag_coord | nir_move_alu |
                                   nir_move_comparisons | nir_move_copies;

   NIR_PASS(_, nir, nir_opt_sink, move_options);
   NIR_PASS(_, nir, nir_opt_move, move_options);

   if (!nir->info.shared_memory_explicit_layout) {
      NIR_PASS(_,
               nir,
               nir_lower_vars_to_explicit_types,
               nir_var_mem_shared,
               shared_var_info);
   }

   NIR_PASS(_,
            nir,
            nir_lower_explicit_io,
            nir_var_mem_push_const | nir_var_mem_shared,
            nir_address_format_32bit_offset);
   NIR_PASS(_,
            nir,
            nir_lower_io_to_scalar,
            nir_var_mem_push_const | nir_var_mem_shared,
            NULL,
            NULL);

   if (allow_shared_spill) {
      /* Leave space for common-store descriptors, workgroup IDs and barriers. */
      const unsigned budget = 3 * data->cs.local_mem_dwords;
      if (nir->info.shared_size > budget) {
         const unsigned slots = PVR_GET_FEATURE_VALUE(ctx->dev_info, usc_slots, 1);
         data->cs.global_shmem_bytes = ALIGN_POT(nir->info.shared_size, 16);
         data->cs.global_shmem_base = ALIGN_POT(data->common.shareds, 2);
         data->common.shareds = data->cs.global_shmem_base + 2;
         data->cs.zero_global_shmem = nir->info.zero_initialize_shared_memory;
         nir->info.shared_size = data->cs.global_shmem_bytes;
         NIR_PASS(_, nir, pco_nir_lower_shared_io_to_global, data->cs.global_shmem_base, slots);
         nir->info.shared_size = 0;
         nir->info.zero_initialize_shared_memory = false;
      }
      /* The linked barrier helper retains its on-chip coefficient counter. */
      NIR_PASS(_, nir, pco_nir_lower_barriers, data);
   }

   if (data->common.robust_buffer_access ||
       data->common.robust_uniform_buffer_access ||
       data->common.robust_storage_buffer_access ||
       data->common.robust_image_access)
      NIR_PASS(_, nir, nir_lower_robust_access, robustness_filter, &data->common);

   if (data->common.null_descriptor) {
      NIR_PASS(_,
               nir,
               pco_nir_lower_null_descriptors,
               pco_nir_lower_null_descriptor_all);
   }

   if (can_group_sample_loads(nir)) {
      const bool vertex = nir->info.stage == MESA_SHADER_VERTEX;
      NIR_PASS(_, nir, nir_opt_group_loads,
               vertex ? nir_group_all : nir_group_same_resource_only, vertex ? 64 : 8);
   }

   const nir_lower_mem_access_bit_sizes_options access_sizes = {
      .callback = pco_mem_access_size,
      .modes = nir_var_mem_ssbo | nir_var_mem_global | nir_var_mem_shared,
      .may_lower_unaligned_stores_to_atomics = true,
   };
   /* The common memory pass needs scalar addresses to lower sub-dword
    * physical buffer accesses. Keep other physical addresses in PCO's
    * native format and split the lowered addresses after that pass.
    */
   bool sub_dword_global_access = false;
   NIR_PASS(sub_dword_global_access, nir, nir_shader_intrinsics_pass,
            lower_sub_dword_global_address, nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, nir_lower_mem_access_bit_sizes, &access_sizes);

   NIR_PASS(_, nir, pco_nir_lower_vk, data);
   if (sub_dword_global_access || data->common.variable_storage_buffer_pointers)
      NIR_PASS(_, nir, nir_shader_intrinsics_pass,
               pack_global_address, nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, pco_nir_lower_io);

   NIR_PASS(_, nir, nir_opt_constant_folding);

   NIR_PASS(_,
            nir,
            nir_lower_io,
            nir_var_shader_in | nir_var_shader_out,
            glsl_type_size,
            nir_lower_io_lower_64bit_to_32 |
               nir_lower_io_use_interpolated_input_intrinsics);

   nir_variable_mode vec_modes = nir->info.stage == MESA_SHADER_FRAGMENT
                                    ? nir_var_shader_out
                                    : nir_var_shader_in;
   NIR_PASS(_, nir, nir_lower_io_to_scalar, vec_modes, NULL, NULL);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_opt_cse);
   NIR_PASS(_, nir, nir_opt_vectorize_io, vec_modes, false);

   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_opt_constant_folding);

   /* Internal shaders will be using invalid32 types at this stage. */
   if (!nir->info.internal)
      NIR_PASS(_, nir, nir_unlower_io_to_vars, true);

   if (nir->info.stage == MESA_SHADER_VERTEX)
      NIR_PASS(_, nir, pco_nir_lower_clip_cull_vars);

   NIR_PASS(_, nir, pco_nir_lower_images, data, ctx);
   NIR_PASS(_, nir, pco_nir_lower_atomics, data);
   NIR_PASS(_,
            nir,
            nir_lower_tex,
            &(nir_lower_tex_options){
               .lower_txd_cube_map = true,
               .lower_tg4_offsets = true,
               .lower_txf_offset = data->common.robust_image_access,
            });
   NIR_PASS(_, nir, pco_nir_lower_tex, data, ctx);

   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      NIR_PASS(_, nir, pco_nir_lower_alpha_to_coverage, &data->fs);

      NIR_PASS(_, nir, nir_lower_blend, &data->fs.blend_opts);

      nir_opt_peephole_select_options peep_opts = {
         .limit = 0,
         .discard_ok = true,
      };
      NIR_PASS(_, nir, nir_opt_peephole_select, &peep_opts);
      NIR_PASS(_, nir, pco_nir_lower_interpolation, &data->fs);
      NIR_PASS(_, nir, pco_nir_pfo, &data->fs);
      NIR_PASS(_, nir, pco_nir_lower_fs_intrinsics);
   } else if (nir->info.stage == MESA_SHADER_VERTEX) {
      /* If needed, duplicate the point size for xfb prior to it being clamped.
       */
      NIR_PASS(_, nir, pco_nir_point_size_xfb);

      NIR_PASS(_,
               nir,
               nir_lower_point_size,
               PVR_POINT_SIZE_RANGE_MIN,
               PVR_POINT_SIZE_RANGE_MAX);

      if (!nir->info.internal && !data->vs.omit_default_point_size)
         NIR_PASS(_, nir, pco_nir_point_size);

      NIR_PASS(_, nir, pco_nir_pvi, &data->vs);
      NIR_PASS(_, nir, pco_nir_lower_vs_intrinsics);
   }

   if (data->common.uses.usclib) {
      assert(ctx->usclib);

      nir_link_shader_functions(nir, ctx->usclib);
      NIR_PASS(_, nir, nir_inline_functions);
      nir_remove_non_entrypoints(nir);
      NIR_PASS(_, nir, nir_opt_deref);
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      NIR_PASS(_, nir, nir_remove_dead_derefs);
      NIR_PASS(_,
               nir,
               nir_remove_dead_variables,
               nir_var_function_temp | nir_var_shader_temp,
               NULL);
      NIR_PASS(_,
               nir,
               nir_lower_vars_to_explicit_types,
               nir_var_shader_temp | nir_var_function_temp,
               glsl_get_cl_type_size_align);

      NIR_PASS(_, nir, nir_opt_idiv_const, 32);
      NIR_PASS(_,
               nir,
               nir_lower_idiv,
               &(nir_lower_idiv_options){
                  .allow_fp16 = false,
               });
   }

   NIR_PASS(_,
            nir,
            nir_lower_io_to_scalar,
            nir_var_shader_in | nir_var_shader_out,
            NULL,
            NULL);

   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_opt_copy_prop_vars);
   NIR_PASS(_, nir, nir_opt_dead_write_vars);
   NIR_PASS(_, nir, nir_opt_combine_stores, nir_var_all);

   pco_nir_opt(ctx, nir, true);

   vec_modes = nir_var_shader_in;
   /* Fragment shader needs scalar writes after pfo. */
   if (nir->info.stage != MESA_SHADER_FRAGMENT)
      vec_modes |= nir_var_shader_out;

   NIR_PASS(_, nir, nir_opt_vectorize_io, vec_modes, false);

   /* Special case for frag coords:
    * - x,y come from (non-consecutive) special regs - always scalar.
    * - z,w are iterated and driver will make sure they're consecutive.
    *   - TODO: keep scalar for now, but add pass to vectorize.
    */
   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      NIR_PASS(_,
               nir,
               nir_lower_io_to_scalar,
               nir_var_shader_in,
               frag_in_scalar_filter,
               nir);
   }

   pco_nir_opt(ctx, nir, true);

   if (pco_should_print_nir(nir)) {
      puts("after pco_lower_nir:");
      nir_print_shader(nir, stdout);
   }
}

static bool is_phi_with_undefs(const nir_instr *instr,
                               UNUSED const void *cb_data)
{
   if (instr->type != nir_instr_type_phi)
      return false;

   nir_phi_instr *phi = nir_instr_as_phi(instr);

   nir_foreach_phi_src (phi_src, phi) {
      if (nir_src_is_undef(phi_src->src))
         return true;
   }

   return false;
}

static nir_def *
lower_phi_with_undefs(nir_builder *b, nir_instr *instr, UNUSED void *cb_data)
{
   nir_phi_instr *phi = nir_instr_as_phi(instr);

   nir_foreach_phi_src (phi_src, phi) {
      if (nir_src_is_undef(phi_src->src)) {
         b->cursor = nir_after_block(phi_src->pred);
         nir_src_rewrite(&phi_src->src,
                         nir_imm_intN_t(b, 0, phi_src->src.ssa->bit_size));
      }
   }

   return NIR_LOWER_INSTR_PROGRESS;
}

static bool
remat_load_const(nir_builder *b, nir_instr *instr, UNUSED void *cb_data)
{
   if (instr->type != nir_instr_type_load_const)
      return false;

   nir_load_const_instr *nconst = nir_instr_as_load_const(instr);

   if (list_is_singular(&nconst->def.uses))
      return false;

   nir_foreach_use_safe (src, &nconst->def) {
      nir_instr *use_instr = nir_src_parent_instr(src);
      b->cursor = nir_before_instr(use_instr);

      nir_def *remat_const = nir_build_imm(b,
                                           nconst->def.num_components,
                                           nconst->def.bit_size,
                                           nconst->value);

      nir_src_rewrite(src, remat_const);
   }

   nir_instr_remove(instr);

   return true;
}
/** Select small, statically addressed UBO ranges for PDS preloading.
 *
 * Only unconditional entry-block reads establish the range. A conditional
 * out-of-range read need not execute, so using it to extend a speculative DMA
 * could invalidate otherwise legal reads of a smaller descriptor. This first
 * implementation leaves robust, volatile/coherent, dynamic descriptor,
 * compute, barrier-using and memory-writing shaders on the existing load path.
 * Fragment discard/demote/terminate also retains the original loads.
 */
static void gather_ubo_preloads(nir_shader *nir, pco_common_data *common)
{
   common->num_ubo_preloads = 0;
   if (!debug_get_bool_option("PVR_UBO_PRELOAD", true) || nir->info.internal ||
       (nir->info.stage != MESA_SHADER_VERTEX &&
        nir->info.stage != MESA_SHADER_FRAGMENT) || nir->info.writes_memory ||
       common->uses.barriers || common->robust_uniform_buffer_access ||
       common->null_descriptor)
      return;

   if (nir->info.stage == MESA_SHADER_FRAGMENT &&
       (!debug_get_bool_option("PVR_FS_UBO_PRELOAD", true) ||
        nir->info.fs.uses_discard))
      return;

   /* The sticky uses.barriers bit above also rejects barriers already removed
    * by pco_nir_lower_barriers. Keep this scan for any remaining barriers.
    */
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_foreach_block (block, impl) {
      nir_foreach_instr (instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_barrier)
            return;
      }
   }

   struct {
      uint32_t packed_desc;
      uint32_t elem;
      uint32_t lo;
      uint32_t hi;
   } ubos[16];
   unsigned num_ubos = 0;

   nir_foreach_instr (instr, nir_start_block(impl)) {
      if (instr->type != nir_instr_type_intrinsic)
         continue;

      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic != nir_intrinsic_load_ubo ||
          intr->def.bit_size != 32 || !nir_src_is_const(intr->src[0]) ||
          !nir_src_is_const(intr->src[1]) ||
          (nir_intrinsic_access(intr) & (ACCESS_VOLATILE | ACCESS_COHERENT)) ||
          nir_src_as_uint(intr->src[1]) % sizeof(uint32_t))
         continue;

      uint32_t packed_desc = nir_src_comp_as_uint(intr->src[0], 0);
      uint32_t elem = nir_src_comp_as_uint(intr->src[0], 1);
      unsigned desc_set;
      unsigned binding;
      pco_unpack_desc(packed_desc, &desc_set, &binding);
      if (desc_set >= ARRAY_SIZE(common->desc_sets) ||
          binding >= common->desc_sets[desc_set].binding_count ||
          !common->desc_sets[desc_set].bindings)
         continue;

      const pco_binding_data *binding_data =
         &common->desc_sets[desc_set].bindings[binding];
      if (!binding_data->can_preload_ubo || elem >= binding_data->descriptor_count)
         continue;

      uint32_t lo = nir_src_as_uint(intr->src[1]) / sizeof(uint32_t);
      uint32_t hi = lo + intr->def.num_components;
      unsigned u;
      for (u = 0; u < num_ubos; ++u) {
         if (ubos[u].packed_desc == packed_desc && ubos[u].elem == elem)
            break;
      }

      if (u == num_ubos) {
         if (num_ubos == ARRAY_SIZE(ubos))
            continue;

         ubos[num_ubos].packed_desc = packed_desc;
         ubos[num_ubos].elem = elem;
         ubos[num_ubos].lo = lo;
         ubos[num_ubos].hi = hi;
         ++num_ubos;
      } else {
         ubos[u].lo = MIN2(ubos[u].lo, lo);
         ubos[u].hi = MAX2(ubos[u].hi, hi);
      }
   }

   unsigned total = 0;
   for (unsigned u = 0;
        u < num_ubos && common->num_ubo_preloads < PCO_MAX_UBO_PRELOADS;
        ++u) {
      /* Align the source down to 16 bytes without extending the end. */
      unsigned lo = ubos[u].lo & ~3U;
      unsigned count = ubos[u].hi - lo;
      if (count > PCO_UBO_PRELOAD_MAX_DWORDS ||
          count > PCO_UBO_PRELOAD_TOTAL_DWORDS - total)
         continue;

      unsigned desc_set;
      unsigned binding;
      pco_unpack_desc(ubos[u].packed_desc, &desc_set, &binding);
      common->ubo_preloads[common->num_ubo_preloads++] = (pco_ubo_preload){
         .desc_set = desc_set,
         .binding = binding,
         .elem = ubos[u].elem,
         .offset = lo,
         .count = count,
      };
      total += count;
   }
}

struct literal_color_bounds {
   float lo, hi;
};

static nir_scalar color_input(const nir_alu_instr *alu, unsigned src,
                             unsigned component)
{
   return nir_scalar_resolved(alu->src[src].src.ssa,
                              alu->src[src].swizzle[component]);
}

static bool get_literal_color_bounds(nir_scalar scalar, unsigned depth,
                                     struct literal_color_bounds *bounds)
{
   if (!depth || scalar.def->bit_size != 32)
      return false;
   if (nir_scalar_is_const(scalar)) {
      float value = nir_scalar_as_float(scalar);
      if (signbit(value) || (value != 0.0f && !isnormal(value)))
         return false;
      *bounds = (struct literal_color_bounds){ value, value };
      return true;
   }
   if (!nir_scalar_is_alu(scalar))
      return false;
   const nir_alu_instr *alu = nir_scalar_as_alu(scalar);
   if (alu->fp_math_ctrl)
      return false;

   struct literal_color_bounds a, b, c;
   switch (alu->op) {
   case nir_op_bcsel:
      if (!get_literal_color_bounds(color_input(alu, 1, scalar.comp), depth - 1, &a) ||
          !get_literal_color_bounds(color_input(alu, 2, scalar.comp), depth - 1, &b))
         return false;
      *bounds = (struct literal_color_bounds){ MIN2(a.lo, b.lo), MAX2(a.hi, b.hi) };
      return true;
   case nir_op_ffma:
      if (!get_literal_color_bounds(color_input(alu, 0, scalar.comp), depth - 1, &a) ||
          !get_literal_color_bounds(color_input(alu, 1, scalar.comp), depth - 1, &b) ||
          !get_literal_color_bounds(color_input(alu, 2, scalar.comp), depth - 1, &c))
         return false;
      /* A positive normal addend keeps every result away from denormals.
       * The remaining operands are finite, and all three are nonnegative.
       */
      if (c.lo <= 0.0f)
         return false;
      *bounds = (struct literal_color_bounds){
         fmaf(a.lo, b.lo, c.lo), fmaf(a.hi, b.hi, c.hi),
      };
      return isfinite(bounds->hi);
   default:
      return false;
   }
}

/* Collapse equal literal arms and remove saturation only when every possible
 * source is already an ordinary nonnegative F32 value no greater than one.
 */
static bool simplify_literal_color(nir_builder *b, nir_alu_instr *alu,
                                   UNUSED void *data)
{
   if (alu->def.bit_size != 32 || alu->def.num_components != 1)
      return false;
   nir_scalar source;
   if (alu->op == nir_op_bcsel) {
      source = color_input(alu, 1, 0);
      nir_scalar other = color_input(alu, 2, 0);
      if (!nir_scalar_is_const(source) || !nir_scalar_is_const(other) ||
          nir_scalar_as_uint(source) != nir_scalar_as_uint(other))
         return false;
   } else if (alu->op == nir_op_fsat) {
      struct literal_color_bounds bounds;
      source = color_input(alu, 0, 0);
      if (!get_literal_color_bounds(source, 6, &bounds) || bounds.hi > 1.0f)
         return false;
   } else {
      return false;
   }
   b->cursor = nir_before_instr(&alu->instr);
   nir_def_replace(&alu->def, nir_channel(b, source.def, source.comp));
   return true;
}

static bool feeds_texture_coordinate(nir_def *def, unsigned depth)
{
   nir_foreach_use (use, def) {
      if (nir_src_is_if(use))
         continue;
      nir_instr *instr = nir_src_parent_instr(use);
      if (instr->type == nir_instr_type_tex) {
         nir_tex_instr *tex = nir_instr_as_tex(instr);
         for (unsigned i = 0; i < tex->num_srcs; ++i)
            if (&tex->src[i].src == use && tex->src[i].src_type == nir_tex_src_coord)
               return true;
      } else if (depth && instr->type == nir_instr_type_alu) {
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (nir_op_is_vec_or_mov(alu->op) && feeds_texture_coordinate(&alu->def, depth - 1))
            return true;
      }
   }
   return false;
}

static bool constant_ubo_dereference(nir_deref_instr *deref)
{
   if (!nir_deref_mode_is(deref, nir_var_mem_ubo))
      return false;
   for (;;) {
      if (deref->deref_type == nir_deref_type_var)
         return true;
      if (nir_deref_instr_is_arr(deref) && !nir_src_is_const(deref->arr.index))
         return false;
      nir_deref_instr *parent = nir_deref_instr_parent(deref);
      if (parent) {
         deref = parent;
         continue;
      }

      if (deref->deref_type != nir_deref_type_cast ||
          !nir_src_is_intrinsic(deref->parent))
         return false;
      const nir_intrinsic_instr *desc = nir_src_as_intrinsic(deref->parent);
      if (desc->intrinsic != nir_intrinsic_load_vulkan_descriptor ||
          !nir_src_is_intrinsic(desc->src[0]))
         return false;
      const nir_intrinsic_instr *index = nir_src_as_intrinsic(desc->src[0]);
      return index->intrinsic == nir_intrinsic_vulkan_resource_index &&
             nir_src_is_const(index->src[0]);
   }
}

static bool uniform_coordinate_scale(nir_scalar value)
{
   if (!nir_scalar_is_alu(value) || nir_scalar_alu_op(value) != nir_op_fmul)
      return false;
   const nir_alu_instr *mul = nir_scalar_as_alu(value);
   nir_scalar constant = color_input(mul, 0, value.comp);
   nir_scalar uniform = color_input(mul, 1, value.comp);
   if (!nir_scalar_is_const(constant)) {
      nir_scalar swap = constant;
      constant = uniform;
      uniform = swap;
   }
   if (!nir_scalar_is_const(constant) || !nir_scalar_is_intrinsic(uniform))
      return false;
   const uint32_t magnitude = nir_scalar_as_uint(constant) & 0x7fffffffU;
   if (magnitude <= 0x3f800000U || magnitude >= 0x7f800000U || (magnitude & 0x7fffffU))
      return false;
   const nir_intrinsic_instr *load = nir_def_as_intrinsic(uniform.def);
   if (load->intrinsic == nir_intrinsic_load_deref) {
      nir_deref_instr *deref = nir_src_as_deref(load->src[0]);
      return constant_ubo_dereference(deref) &&
             !(nir_intrinsic_access(load) & (ACCESS_VOLATILE | ACCESS_COHERENT));
   }
   return load->intrinsic == nir_intrinsic_load_ubo &&
          nir_src_is_const(load->src[0]) && nir_src_is_const(load->src[1]) &&
          !(nir_intrinsic_access(load) & (ACCESS_VOLATILE | ACCESS_COHERENT));
}

/* Keep a separately specified uniform scale visible to the backend. An
 * explicit fused operation never matches this add of an existing multiply.
 */
static bool preserve_uniform_coordinate_scale(UNUSED nir_builder *b,
                                               nir_alu_instr *alu,
                                               UNUSED void *data)
{
   if (alu->op != nir_op_fadd || alu->def.bit_size != 32 ||
       nir_alu_instr_no_contract(alu))
      return false;
   for (unsigned c = 0; c < alu->def.num_components; ++c) {
      if ((uniform_coordinate_scale(color_input(alu, 0, c)) ||
           uniform_coordinate_scale(color_input(alu, 1, c))) &&
          feeds_texture_coordinate(&alu->def, 3)) {
         alu->fp_math_ctrl |= nir_fp_no_contract | nir_fp_no_transform;
         return true;
      }
   }
   return false;
}

/* Try a pressure-aware order for long straight-line fragment expressions.
 * Limit this to a single color store with read-only inputs. Backend operations
 * with hidden state or side effects need their own scheduler dependencies.
 */
static bool can_schedule_fragment_expression(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   if (!exec_list_is_singular(&impl->body))
      return false;

   unsigned arithmetic = 0, outputs = 0;
   nir_foreach_instr(instr, nir_start_block(impl)) {
      switch (instr->type) {
      case nir_instr_type_alu:
         ++arithmetic;
         continue;
      case nir_instr_type_undef:
      case nir_instr_type_load_const:
         continue;
      case nir_instr_type_intrinsic:
         break;
      default:
         return false;
      }
      switch (nir_instr_as_intrinsic(instr)->intrinsic) {
      case nir_intrinsic_store_output:
         ++outputs;
         break;
      case nir_intrinsic_decl_reg:
      case nir_intrinsic_load_reg:
      case nir_intrinsic_store_reg:
      case nir_intrinsic_load_barycentric_pixel:
      case nir_intrinsic_load_interpolated_input:
      case nir_intrinsic_load_preamble:
      case nir_intrinsic_pack_pco:
      case nir_intrinsic_smp_pco:
         break;
      default:
         return false;
      }
   }
   return arithmetic >= 48 && outputs == 1;
}

static void finish_nir_order(nir_shader *nir)
{
   if (!nir->info.internal || (nir->info.stage == MESA_SHADER_COMPUTE && nir->scratch_size)) {
      nir_shader_instructions_pass(nir,
                                   remat_load_const,
                                   nir_metadata_none,
                                   NULL);
   }

   /* Re-index everything. */
   nir_foreach_function_with_impl (_, impl, nir) {
      nir_index_blocks(impl);
      nir_index_instrs(impl);
      nir_index_ssa_defs(impl);
   }

   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
}

/* A strict min/max with one finite literal can select that literal on
 * unordered inputs in the same comparison that chooses the extremum.
 * Do this after algebraic optimization so the ordered select reaches
 * instruction selection intact. */
static bool fold_ordered_float_bound(nir_builder *b, nir_alu_instr *alu, void *unused)
{
   if (alu->op != nir_op_bcsel || alu->def.bit_size != 32 || alu->def.num_components != 1)
      return false;
   nir_scalar select = nir_get_scalar(&alu->def, 0);
   nir_scalar unordered = nir_scalar_chase_alu_src(select, 0);
   nir_scalar literal = nir_scalar_chase_alu_src(select, 1);
   nir_scalar extremum = nir_scalar_chase_alu_src(select, 2);
   if (!nir_scalar_is_alu(unordered) || nir_scalar_alu_op(unordered) != nir_op_fneu ||
       !nir_scalar_is_const(literal) || !nir_scalar_is_alu(extremum))
      return false;
   nir_op op = nir_scalar_alu_op(extremum);
   if (op != nir_op_fmin && op != nir_op_fmax)
      return false;
   nir_scalar x = nir_scalar_chase_alu_src(unordered, 0);
   if (x.def->bit_size != 32 || !nir_scalar_equal(x, nir_scalar_chase_alu_src(unordered, 1)))
      return false;
   nir_scalar left = nir_scalar_chase_alu_src(extremum, 0);
   nir_scalar right = nir_scalar_chase_alu_src(extremum, 1);
   if (!nir_scalar_equal(x, left))
      SWAP(left, right);
   uint32_t bits = nir_scalar_as_uint(literal);
   if (!nir_scalar_equal(x, left) || !nir_scalar_is_const(right) ||
       nir_scalar_as_uint(right) != bits || (bits & 0x7f800000u) == 0x7f800000u)
      return false;
   /* A tie returns the literal. Keep the original sequence for subnormal
    * bounds and signed-zero ties which could require the other operand. */
   if (!(bits & 0x7f800000u) && (bits != (op == nir_op_fmin ? 0x80000000u : 0u)))
      return false;
   b->cursor = nir_before_instr(&alu->instr);
   nir_def *input = nir_channel(b, x.def, x.comp);
   nir_def *bound = nir_imm_int(b, bits);
   nir_def *use_input = op == nir_op_fmin ? nir_flt(b, input, bound) : nir_flt(b, bound, input);
   nir_def_replace(&alu->def, nir_bcsel(b, use_input, input, bound));
   return true;
}

void pco_schedule_fragment_alternative(nir_shader *nir)
{
   const nir_schedule_options schedule = { .threshold = 16 };
   NIR_PASS(_, nir, nir_schedule, &schedule);
   finish_nir_order(nir);
}

/* A scalar register snapshot at a branch can keep the register and its copy
 * live across the entire loop. Delay a read to its consumer only if the CFG
 * has a single path back to the original read and no store on that path. */
static bool can_delay_register_read(nir_intrinsic_instr *load, nir_instr *consumer)
{
   nir_intrinsic_instr *reg = nir_reg_get_decl(load->src[0].ssa);
   nir_block *block = consumer->block;
   for (unsigned depth = 0; depth < 8; depth++) {
      nir_foreach_reg_store(use, reg) {
         nir_instr *store = nir_src_parent_instr(use);
         if (store->block == block &&
             (block != consumer->block || store->index < consumer->index) &&
             (block != load->instr.block || store->index > load->instr.index))
            return false;
      }
      if (block == load->instr.block)
         return true;
      if (nir_block_num_preds(block) != 1)
         return false;
      block = *_nir_pred_iter_begin(block);
   }
   return false;
}

static bool delay_register_read(nir_builder *b, nir_intrinsic_instr *load, void *unused)
{
   if (load->intrinsic != nir_intrinsic_load_reg || load->def.num_components != 1)
      return false;
   bool changed = false;
   nir_foreach_use_safe(use, &load->def) {
      nir_instr *consumer = nir_src_parent_instr(use);
      if (consumer->block == load->instr.block || consumer->type == nir_instr_type_phi ||
          !can_delay_register_read(load, consumer))
         continue;
      b->cursor = nir_before_instr(consumer);
      nir_instr *copy = nir_instr_clone(b->shader, &load->instr);
      nir_builder_instr_insert(b, copy);
      nir_src_rewrite(use, &nir_instr_as_intrinsic(copy)->def);
      changed = true;
   }
   return changed;
}

/**
 * \brief Runs post-processing passes on a NIR shader.
 *
 * \param[in] ctx PCO compiler context.
 * \param[in,out] nir NIR shader.
 * \param[in,out] data Shader data.
 */
void pco_postprocess_nir_with_alternative(pco_ctx *ctx, nir_shader *nir,
                                          pco_data *data, nir_shader **alternative)
{
   if (alternative)
      *alternative = NULL;
   nir_move_options move_options = nir_move_const_undef | nir_move_copies |
                                   nir_move_comparisons | nir_move_alu;
   NIR_PASS(_, nir, nir_opt_sink, move_options);
   NIR_PASS(_, nir, nir_opt_move, move_options);

   bool progress;
   do {
      progress = false;

      NIR_PASS(_, nir, nir_opt_algebraic_late);
      NIR_PASS(_, nir, pco_nir_lower_algebraic_late);
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_lower_load_const_to_scalar);
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_dce);
      NIR_PASS(_, nir, nir_opt_cse);
   } while (progress);

   pco_nir_opt(ctx, nir, false);

   bool lowered_int = false;
   NIR_PASS(lowered_int, nir, nir_lower_bit_size, pco_lower_int_bit_size, NULL);
   if (lowered_int) {
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_lower_load_const_to_scalar);
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_dce);
   }

   if (nir->info.stage == MESA_SHADER_FRAGMENT && !nir->info.internal &&
       !nir->info.float_controls_execution_mode && fegetround() == FE_TONEAREST) {
      bool changed = false;
      NIR_PASS(changed, nir, nir_shader_alu_pass, simplify_literal_color,
               nir_metadata_control_flow, NULL);
      if (changed) {
         NIR_PASS(_, nir, nir_opt_copy_prop);
         NIR_PASS(_, nir, nir_opt_constant_folding);
         NIR_PASS(_, nir, nir_opt_dce);
      }
   }

   if (alternative && data->common.native_texture_fetch &&
       !nir_is_denorm_preserve(nir->info.float_controls_execution_mode, 32))
      NIR_PASS(_, nir, pco_guard_unorm_color);

   NIR_PASS(_, nir, nir_lower_all_phis_to_scalar);
   if (nir->info.stage == MESA_SHADER_FRAGMENT && data->common.native_texture_fetch &&
       !nir_is_denorm_preserve(nir->info.float_controls_execution_mode, 32)) {
      NIR_PASS(_, nir, nir_shader_alu_pass, fold_ordered_float_bound,
               nir_metadata_control_flow, NULL);
   }

   /* Temporary: lower phi undefs to zero because at this stage we don't want to
    * lower *all* undefs to zero, but still want to avoid undefined behaviour...
    */
   nir_shader_lower_instructions(nir,
                                 is_phi_with_undefs,
                                 lower_phi_with_undefs,
                                 NULL);

   NIR_PASS(_, nir, nir_convert_from_ssa, true, false);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_move_vec_src_uses_to_dest, false);
   NIR_PASS(_, nir, nir_opt_dce);

   if (nir->info.stage == MESA_SHADER_FRAGMENT && data->common.native_texture_fetch) {
      nir_function_impl *entry = nir_shader_get_entrypoint(nir);
      unsigned registers = 0;
      nir_foreach_instr(instr, nir_start_block(entry)) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_decl_reg)
            registers++;
      }
      if (registers >= 64) {
         nir_index_instrs(entry);
         NIR_PASS(_, nir, nir_shader_intrinsics_pass, delay_register_read,
                  nir_metadata_control_flow, NULL);
         NIR_PASS(_, nir, nir_opt_dce);
      }
   }

   progress = false;
   NIR_PASS(progress, nir, nir_opt_rematerialize_compares);
   if (progress)
      NIR_PASS(_, nir, nir_opt_dce);

   NIR_PASS(_, nir, nir_trivialize_registers);

   if (alternative && nir->info.stage == MESA_SHADER_FRAGMENT && !nir->info.internal &&
       data->common.native_texture_fetch && can_schedule_fragment_expression(nir))
      *alternative = nir_shader_clone(ralloc_parent(nir), nir);

   finish_nir_order(nir);

   gather_data(nir, data);
   gather_ubo_preloads(nir, &data->common);

   if (pco_should_print_nir(nir)) {
      puts("after pco_postprocess_nir:");
      nir_print_shader(nir, stdout);
   }
}


void pco_postprocess_nir(pco_ctx *ctx, nir_shader *nir, pco_data *data)
{
   pco_postprocess_nir_with_alternative(ctx, nir, data, NULL);
}
