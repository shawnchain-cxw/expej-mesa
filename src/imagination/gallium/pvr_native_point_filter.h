/* Copyright (c) 2026 Shawn Chain */
/* SPDX-License-Identifier: MIT */
#ifndef PVR_NATIVE_POINT_FILTER_H
#define PVR_NATIVE_POINT_FILTER_H

#include "pvr_native_filter_draw.h"
#include "pco/pco_data.h"

/* Combine equal coefficients over adjacent samples in a reassociable
 * weighted sum. The fallback retains the original nearest lookups. */
enum { PVR_POINT_MAX_READS = 32 };

struct pvr_point_box {
   int left, top;
   unsigned width, height;
   float store_scale;
   bool render_color;
};

struct pvr_point_read {
   nir_tex_instr *tex;
   int x, y;
   unsigned group;
};

struct pvr_point_group {
   int x, y;
   unsigned members;
   bool pair_x, pair_y;
};

/* Record the linear coefficient of each sample in one output channel.
 * Only combine terms when the source expression permits reassociation. */
static inline bool
pvr_point_weights(nir_scalar value, unsigned channel, double gain,
                  const struct pvr_point_read *reads, unsigned count,
                  double *weights, unsigned *budget)
{
   if (!*budget || !isfinite(gain) || fabs(gain) > 1.0)
      return false;
   --*budget;
   value = nir_scalar_chase_movs(value);
   if (value.def->bit_size != 32)
      return false;
   if (nir_scalar_is_const(value))
      return nir_scalar_as_float(value) == 0;
   if (!nir_scalar_is_alu(value)) {
      for (unsigned i = 0; i < count; i++) {
         if (value.def == &reads[i].tex->def && value.comp == channel) {
            weights[i] += gain;
            return true;
         }
      }
      return false;
   }
   nir_alu_instr *alu = nir_scalar_as_alu(value);
   if (nir_alu_instr_is_exact(alu) || nir_alu_instr_no_reassoc(alu) || nir_alu_instr_no_transform(alu) ||
       (alu->op != nir_op_fadd && alu->op != nir_op_fmul && alu->op != nir_op_ffma))
      return false;
   nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(value, 0));
   nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(value, 1));
   if (alu->op == nir_op_fadd)
      return pvr_point_weights(a, channel, gain, reads, count, weights, budget) &&
             pvr_point_weights(b, channel, gain, reads, count, weights, budget);
   if (!nir_scalar_is_const(b)) {
      nir_scalar tmp = a;
      a = b;
      b = tmp;
   }
   return nir_scalar_is_const(b) &&
          pvr_point_weights(a, channel, gain * nir_scalar_as_float(b), reads, count, weights, budget) &&
          (alu->op != nir_op_ffma ||
           pvr_point_weights(nir_scalar_chase_alu_src(value, 2), channel, gain, reads, count, weights, budget));
}

static inline unsigned
pvr_point_sampler(const nir_shader *fs)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(fs);
   if (!impl || !exec_list_is_singular(&impl->body) || fs->info.writes_memory ||
       fs->info.fs.uses_discard || fs->info.float_controls_execution_mode)
      return 0;

   unsigned unit = 0, count = 0;
   nir_foreach_instr(instr, nir_start_block(impl)) {
      switch (instr->type) {
      case nir_instr_type_load_const:
      case nir_instr_type_deref:
         break;
      case nir_instr_type_alu: {
         nir_op op = nir_instr_as_alu(instr)->op;
         if (!nir_op_is_vec_or_mov(op) && op != nir_op_fadd && op != nir_op_fmul &&
             op != nir_op_ffma && op != nir_op_fneg && op != nir_op_fabs &&
             op != nir_op_fcanonicalize && op != nir_op_fsat && op != nir_op_fmin && op != nir_op_fmax)
            return 0;
         break;
      }
      case nir_instr_type_intrinsic: {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_deref &&
             !(intr->intrinsic == nir_intrinsic_store_deref &&
               pvr_native_filter_variable(intr->src[0], nir_var_shader_out)))
            return 0;
         break;
      }
      case nir_instr_type_tex: {
         nir_tex_instr *tex = nir_instr_as_tex(instr);
         if (tex->op != nir_texop_tex || tex->sampler_dim != GLSL_SAMPLER_DIM_2D ||
             tex->coord_components != 2 || tex->num_srcs != 1 ||
             tex->src[0].src_type != nir_tex_src_coord || tex->is_sparse || tex->is_array ||
             tex->is_shadow || tex->skip_helpers || tex->embedded_sampler || tex->backend_flags ||
             tex->sampler_non_uniform || tex->texture_non_uniform || tex->dest_type != nir_type_float32 ||
             tex->def.num_components != 4 || tex->sampler_index != tex->texture_index ||
             (count && unit != (unsigned)tex->texture_index + 1) || ++count > PVR_POINT_MAX_READS)
            return 0;
         unit = tex->texture_index + 1;
         break;
      }
      default:
         return 0;
      }
   }
   return count >= 4 ? unit : 0;
}

/* Only move an 8-bit color pack when every possible weighted sum has an
 * unambiguous nearest byte. Keep a margin around half-integers for the
 * hardware packer's scale and tie behavior. Compute the shader's original
 * FP32 product first; the comparison uses double to avoid another round. */
static inline float
pvr_point_store_scale(float scale, unsigned count)
{
   if (!(scale > 0.0f) || !isfinite(scale))
      return 0.0f;
   for (unsigned i = 0; i <= 255 * count; ++i) {
      float product = i * scale;
      double byte = product * 255.0;
      if (byte >= 255.0)
         break;
      if (fabs(byte - (floor(byte) + 0.5)) <= 1.0 / 256.0)
         return 0.0f;
   }
   return scale;
}

/* Rendering a texel's result once is independent of the enclosing triangle
 * only when its color depends exclusively on samples and constants. The
 * offsets and the texel-center grid are proved separately. Walk scalar
 * components so unrelated channels of a vector cannot hide a varying. */
static bool
pvr_point_sample_expression(nir_scalar value, unsigned *budget)
{
   if (!*budget)
      return false;
   --*budget;
   value = nir_scalar_chase_movs(value);
   if (nir_scalar_is_const(value) || nir_def_instr(value.def)->type == nir_instr_type_tex)
      return true;
   if (!nir_scalar_is_alu(value))
      return false;
   nir_alu_instr *alu = nir_scalar_as_alu(value);
   const nir_op_info *op = &nir_op_infos[alu->op];
   if (op->output_size)
      return false;
   for (unsigned i = 0; i < op->num_inputs; ++i) {
      if (op->input_sizes[i] ||
          !pvr_point_sample_expression(nir_scalar_chase_alu_src(value, i), budget))
         return false;
   }
   return true;
}

static inline bool
pvr_point_filter(nir_shader *fs, const unsigned extent[2], enum pvr_native_box_mode mode,
                 bool render_only, struct pvr_point_box *box)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(fs);
   nir_block *block = nir_start_block(impl);
   nir_def *coord = NULL;
   struct pvr_point_read reads[PVR_POINT_MAX_READS] = {0};
   unsigned count = 0;
   nir_foreach_instr(instr, block) {
      if (instr->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_deref &&
             pvr_native_filter_variable(intr->src[0], nir_var_shader_in)) {
            if (coord || intr->def.num_components < 2 || intr->def.bit_size != 32)
               return false;
            coord = &intr->def;
         }
      }
      if (instr->type != nir_instr_type_tex)
         continue;
      if (!coord || count == PVR_POINT_MAX_READS)
         return false;
      nir_tex_instr *tex = nir_instr_as_tex(instr);
      int offsets[2];
      for (unsigned axis = 0; axis < 2; axis++) {
         double offset;
         if (!pvr_native_filter_scalar_offset(nir_scalar_resolved(tex->src[0].src.ssa, axis),
                                              nir_get_scalar(coord, axis), &offset))
            return false;
         double scaled = offset * extent[axis];
         double rounded = round(scaled);
         if (!(fabs(scaled - rounded) <= 1.0 / 32.0 && fabs(rounded) <= 64.0))
            return false;
         offsets[axis] = (int)rounded;
      }
      for (unsigned i = 0; i < count; i++)
         if (reads[i].x == offsets[0] && reads[i].y == offsets[1])
            return false;
      reads[count++] = (struct pvr_point_read){tex, offsets[0], offsets[1], UINT_MAX};
   }
   if (count < 4)
      return false;

   const nir_intrinsic_instr *store = pvr_native_filter_output(fs, FRAG_RESULT_DATA0);
   if (!store)
      store = pvr_native_filter_output(fs, FRAG_RESULT_COLOR);
   if (!store || util_bitcount64(fs->info.outputs_written) != 1 || store->src[1].ssa->num_components != 4)
      return false;
   unsigned budget = 32 * count + 32;
   box->render_color = true;
   for (unsigned c = 0; c < 4; ++c)
      box->render_color &= pvr_point_sample_expression(nir_scalar_resolved(store->src[1].ssa, c), &budget);
   if (mode == PVR_FILTER_RENDERED) {
      if (!box->render_color)
         return false;
      nir_builder b = nir_builder_at(nir_before_instr(&store->instr));
      nir_tex_instr *sample = nir_instr_as_tex(nir_instr_clone(fs, &reads[0].tex->instr));
      sample->src[0].src = nir_src_for_ssa(nir_trim_vector(&b, coord, 2));
      nir_builder_instr_insert(&b, &sample->instr);
      nir_intrinsic_instr *out = (nir_intrinsic_instr *)store;
      nir_src_rewrite(&out->src[1], &sample->def);
      nir_progress(true, impl, nir_metadata_none);
      nir_opt_dce(fs);
      return true;
   }
   if (render_only)
      return false;
   nir_scalar original[4];
   double weights[PVR_POINT_MAX_READS] = {0};
   unsigned mask = 0;
   for (unsigned c = 0; c < 4; c++) {
      original[c] = nir_scalar_resolved(store->src[1].ssa, c);
      if (nir_scalar_is_const(original[c]))
         continue;
      double channel[PVR_POINT_MAX_READS] = {0};
      unsigned budget = 4 * count + 16;
      if (!pvr_point_weights(original[c], c, 1.0, reads, count, channel, &budget))
         return false;
      for (unsigned i = 0; i < count; i++) {
         if (!isfinite(channel[i]) || channel[i] != (float)channel[i] ||
             (mask && channel[i] != weights[i]))
            return false;
         weights[i] = channel[i];
      }
      mask |= 1u << c;
   }
   if (!mask)
      return false;
   for (unsigned i = 1; i < count; i++)
      if (weights[i] != weights[0])
         return false;

   int left = reads[0].x, right = left, top = reads[0].y, bottom = top;
   for (unsigned i = 1; i < count; ++i) {
      left = MIN2(left, reads[i].x);
      right = MAX2(right, reads[i].x);
      top = MIN2(top, reads[i].y);
      bottom = MAX2(bottom, reads[i].y);
   }
   /* Duplicate offsets were rejected above, so area proves full coverage. */
   if ((right - left + 1) * (bottom - top + 1) == (int)count)
      *box = (struct pvr_point_box){left, top, right - left + 1, bottom - top + 1};
   if (box->width)
      box->store_scale = pvr_point_store_scale(weights[0] / 255.0f, count);
   if ((mode && !box->width) || (mode == PVR_BOX_UNORM8 && !box->store_scale))
      return false;

   struct pvr_point_group groups[PVR_POINT_MAX_READS];
   unsigned group_count = 0, saved = 0;
   while (!mode) {
      unsigned best = 0;
      int best_x = 0, best_y = 0;
      bool best_pair_x = false, best_pair_y = false;
      for (unsigned i = 0; i < count; i++) {
         if (reads[i].group != UINT_MAX)
            continue;
         /* A bilinear lookup can average either adjacent pair or a full
          * square when all its participating texels have the same weight. */
         for (unsigned axes = 1; axes < 4; axes++) {
            unsigned dx = axes & 1, dy = axes >> 1;
            int x = reads[i].x, y = reads[i].y;
            unsigned members = 0;
            for (unsigned j = 0; j < count; j++) {
               if (reads[j].group == UINT_MAX && weights[j] == weights[i] &&
                   (unsigned)(reads[j].x - x) <= dx && (unsigned)(reads[j].y - y) <= dy)
                  members |= 1u << j;
            }
            if (util_bitcount(members) == (1 + dx) * (1 + dy) &&
                util_bitcount(members) > util_bitcount(best)) {
               best = members;
               best_x = x;
               best_y = y;
               best_pair_x = dx;
               best_pair_y = dy;
            }
         }
      }
      if (util_bitcount(best) < 2)
         break;
      groups[group_count] = (struct pvr_point_group){best_x, best_y, best, best_pair_x, best_pair_y};
      u_foreach_bit(i, best)
         reads[i].group = group_count;
      saved += util_bitcount(best) - 1;
      group_count++;
   }
   if (!mode && saved < 3)
      return false;
   box->render_color = false;

   /* The draw proof places UV on the texel-center lattice. A small
    * positive phase keeps normalized FP32 roundoff away from the TPU's
    * fixed-point truncation boundary at a half or whole texel. */
   nir_builder b = nir_builder_at(nir_after_instr(nir_def_instr(coord)));
   nir_def *uv = nir_trim_vector(&b, coord, 2);

   nir_intrinsic_instr *output = (nir_intrinsic_instr *)store;
   b.cursor = nir_before_instr(&output->instr);
   nir_def *sum;
   if (mode == PVR_BOX_UNORM8) {
      nir_tex_instr *tex = nir_instr_as_tex(nir_instr_clone(fs, &reads[0].tex->instr));
      tex->src[0].src = nir_src_for_ssa(uv);
      nir_builder_instr_insert(&b, &tex->instr);
      sum = &tex->def;
   } else if (mode == PVR_BOX_SUMS) {
      /* The two byte planes contain disjoint bits of the exact sum. Both
       * positions stay on texel centers in the double-height image. */
      nir_def *x = nir_channel(&b, uv, 0);
      nir_def *y = nir_fmul_imm(&b, nir_channel(&b, uv, 1), 0.5f);
      nir_def *planes[2];
      for (unsigned plane = 0; plane < 2; ++plane) {
         nir_tex_instr *tex = nir_instr_as_tex(nir_instr_clone(fs, &reads[0].tex->instr));
         tex->dest_type = nir_type_uint32;
         tex->src[0].src = nir_src_for_ssa(nir_vec2(&b, x, plane ? nir_fadd_imm(&b, y, 0.5f) : y));
         nir_builder_instr_insert(&b, &tex->instr);
         planes[plane] = &tex->def;
      }
      sum = nir_u2f32(&b, nir_ior(&b, nir_ishl_imm(&b, planes[0], util_logbase2_ceil(count)), planes[1]));
   } else {
      const float bias = 12582912.0f;
      nir_def *acc[2] = {nir_imm_float(&b, bias), nir_imm_float(&b, -bias)};
      unsigned emitted = 0;
      b.fp_math_ctrl = nir_fp_no_fast_math;
      for (unsigned i = 0; i < count; i++) {
         nir_def *result = &reads[i].tex->def;
         unsigned texels = 1;
         if (reads[i].group != UINT_MAX) {
            const struct pvr_point_group *group = &groups[reads[i].group];
            if (i != (unsigned)(ffs(group->members) - 1))
               continue;
            float dx = group->x + 0.5f * group->pair_x, dy = group->y + 0.5f * group->pair_y;
            const float phase = 1.0f / 512.0f;
            nir_def *coord = nir_fadd(&b, nir_imm_vec2(&b, (dx + phase) / extent[0],
                                                        (dy + phase) / extent[1]), uv);
            nir_tex_instr *tex = nir_instr_as_tex(nir_instr_clone(fs, &reads[i].tex->instr));
            tex->backend_flags |= PCO_TEX_USE_LINEAR_SAMPLER;
            tex->src[0].src = nir_src_for_ssa(coord);
            nir_builder_instr_insert(&b, &tex->instr);
            result = &tex->def;
            texels = util_bitcount(group->members);
         }
         /* FP32 spacing remains one throughout both accumulator ranges.
          * Fusing each product with the previous integer rounds just once,
          * recovering the UNORM8 texel sum while accumulating it. The
          * opposite offsets cancel exactly after the two independent chains. */
         unsigned chain = emitted++ & 1;
         acc[chain] = nir_ffma(&b, nir_imm_float(&b, 255.0f * texels), result, acc[chain]);
      }
      sum = nir_fadd(&b, acc[0], acc[1]);
   }
   if (mode != PVR_BOX_UNORM8)
      sum = nir_fmul(&b, nir_imm_float(&b, weights[0] / 255.0f), sum);
   nir_def *outputs[4];
   for (unsigned c = 0; c < 4; c++)
      outputs[c] = (mask & (1u << c)) ? nir_channel(&b, sum, c) :
                   nir_imm_float(&b, nir_scalar_as_float(original[c]));
   nir_src_rewrite(&output->src[1], nir_vec(&b, outputs, 4));
   nir_progress(true, impl, nir_metadata_none);
   nir_opt_dce(fs);
   return true;
}

#endif
