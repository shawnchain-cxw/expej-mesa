/* Copyright (c) 2026 Shawn Chain */
/* SPDX-License-Identifier: MIT */
#ifndef PVR_NATIVE_LINEAR_FILTER_NIR_H
#define PVR_NATIVE_LINEAR_FILTER_NIR_H

#include "compiler/nir/nir_builder.h"
#include "pvr_native_linear_filter.h"

enum { PVR_NATIVE_FILTER_MAX_TAPS = 64 };

/* Draw-time proof for a particular sampling operation. In addition to the
 * phase requirement in pvr_native_pack_linear_filter(), the caller must prove
 * fixed linear sampling at one level, finite non-subnormal coordinates, and
 * an ordinary unsigned normalized color format.
 * Coordinates are the two SSA components before applying each tap's offset.
 */
struct pvr_native_linear_filter_state {
   nir_scalar coord[2];
   unsigned texture, sampler;
   unsigned axis, size;
   double phase;
};

struct pvr_native_linear_filter_match {
   const struct pvr_native_linear_filter_state *state;
   const nir_tex_instr *texture;
   struct pvr_native_filter_tap taps[PVR_NATIVE_FILTER_MAX_TAPS];
   unsigned count;
};

static inline bool
pvr_native_filter_scalar_offset(nir_scalar coord, nir_scalar base, double *offset)
{
   if (nir_scalar_is_alu(coord) && nir_scalar_as_alu(coord)->op == nir_op_fcanonicalize)
      coord = nir_scalar_chase_movs(nir_scalar_chase_alu_src(coord, 0));

   if (nir_scalar_equal(coord, base)) {
      *offset = 0.0;
      return true;
   }

   if (!nir_scalar_is_alu(coord) || nir_scalar_as_alu(coord)->op != nir_op_fadd ||
       nir_alu_instr_is_exact(nir_scalar_as_alu(coord)))
      return false;

   nir_scalar lhs = nir_scalar_chase_movs(nir_scalar_chase_alu_src(coord, 0));
   nir_scalar rhs = nir_scalar_chase_movs(nir_scalar_chase_alu_src(coord, 1));
   if (nir_scalar_is_const(lhs)) {
      nir_scalar saved = lhs;
      lhs = rhs;
      rhs = saved;
   }
   if (!nir_scalar_equal(lhs, base) || !nir_scalar_is_const(rhs))
      return false;

   *offset = nir_scalar_as_float(rhs);
   return true;
}

static inline bool
pvr_native_filter_match_sample(struct pvr_native_linear_filter_match *match,
                               nir_scalar scalar, double weight)
{
   const struct pvr_native_linear_filter_state *state = match->state;
   nir_instr *instr = nir_def_instr(scalar.def);
   if (instr->type != nir_instr_type_tex || match->count == PVR_NATIVE_FILTER_MAX_TAPS ||
       !(weight >= 0.0 && weight <= 1.0))
      return false;

   const nir_tex_instr *tex = nir_instr_as_tex(instr);
   if (tex->op != nir_texop_tex || tex->sampler_dim != GLSL_SAMPLER_DIM_2D ||
       tex->coord_components != 2 || tex->num_srcs != 1 ||
       tex->src[0].src_type != nir_tex_src_coord || tex->backend_flags ||
       tex->is_array || tex->is_shadow || tex->is_sparse || tex->skip_helpers ||
       tex->embedded_sampler || tex->texture_non_uniform || tex->sampler_non_uniform ||
       tex->dest_type != nir_type_float32 || tex->texture_index != state->texture ||
       tex->sampler_index != state->sampler)
      return false;

   nir_def *coords = tex->src[0].src.ssa;
   unsigned axis = state->axis, other = 1 - axis;
   double offset, other_offset;
   if (!pvr_native_filter_scalar_offset(nir_scalar_resolved(coords, other),
                                       state->coord[other], &other_offset) || other_offset != 0.0 ||
       !pvr_native_filter_scalar_offset(nir_scalar_resolved(coords, axis),
                                       state->coord[axis], &offset))
      return false;

   match->taps[match->count++] = (struct pvr_native_filter_tap){ offset * state->size, weight };
   if (!match->texture)
      match->texture = tex;
   return true;
}

/* Recognize a linear combination of one component of one sampler. The depth
 * bound caps work even when an unsuitable expression fans out across SSA uses.
 */
static inline bool
pvr_native_filter_match_sum(struct pvr_native_linear_filter_match *match,
                            nir_scalar value, unsigned component, unsigned depth)
{
   value = nir_scalar_chase_movs(value);
   if (!depth || value.def->bit_size != 32)
      return false;
   if (nir_scalar_is_const(value))
      return nir_scalar_as_float(value) == 0.0;
   if (!nir_scalar_is_alu(value))
      return value.comp == component && pvr_native_filter_match_sample(match, value, 1.0);

   nir_alu_instr *alu = nir_scalar_as_alu(value);
   if (nir_alu_instr_is_exact(alu) || nir_alu_instr_no_reassoc(alu) ||
       nir_alu_instr_no_transform(alu))
      return false;

   if (alu->op != nir_op_fadd && alu->op != nir_op_fmul && alu->op != nir_op_ffma)
      return false;

   nir_scalar lhs = nir_scalar_chase_movs(nir_scalar_chase_alu_src(value, 0));
   nir_scalar rhs = nir_scalar_chase_movs(nir_scalar_chase_alu_src(value, 1));
   if (alu->op == nir_op_fadd)
      return pvr_native_filter_match_sum(match, lhs, component, depth - 1) &&
             pvr_native_filter_match_sum(match, rhs, component, depth - 1);

   if (nir_scalar_is_const(lhs)) {
      nir_scalar saved = lhs;
      lhs = rhs;
      rhs = saved;
   }
   if (!nir_scalar_is_const(rhs) || lhs.comp != component ||
       !pvr_native_filter_match_sample(match, lhs, nir_scalar_as_float(rhs)))
      return false;

   return alu->op == nir_op_fmul ||
          pvr_native_filter_match_sum(match, nir_scalar_chase_alu_src(value, 2), component, depth - 1);
}

enum { PVR_NATIVE_DYNAMIC_FILTER_TAPS = 16 };

struct pvr_native_dynamic_filter {
   struct pvr_native_filter_tap taps[PVR_NATIVE_DYNAMIC_FILTER_TAPS];
   unsigned count, axis, extent, outputs;
};

/* The shader is invariant across a fractional translation of the grid.
 * Use an inline UBO for the per-draw offsets and weights instead of
 * compiling a new program for each subtexel phase.
 */
static inline bool
pvr_native_nir_uniform_linear_filter(nir_builder *b, nir_def *root,
                                     const struct pvr_native_linear_filter_state *state,
                                     struct pvr_native_dynamic_filter *filter)
{
   if (state->axis > 1 || !state->size || !nir_def_instr(root)->block || root->bit_size != 32 ||
       !root->num_components || root->num_components > 4)
      return false;

   struct pvr_native_linear_filter_match match = { .state = state };
   nir_scalar channels[4];
   unsigned filtered = 0;
   for (unsigned c = 0; c < root->num_components; c++) {
      channels[c] = nir_scalar_resolved(root, c);
      if (nir_scalar_is_const(channels[c]))
         continue;
      struct pvr_native_linear_filter_match channel = { .state = state };
      if (!pvr_native_filter_match_sum(&channel, channels[c], c, PVR_NATIVE_FILTER_MAX_TAPS) ||
          !channel.count || channel.count > PVR_NATIVE_DYNAMIC_FILTER_TAPS)
         return false;
      if (!filtered) {
         match = channel;
      } else {
         if (channel.count != match.count)
            return false;
         for (unsigned tap = 0; tap < match.count; tap++) {
            if (channel.taps[tap].offset != match.taps[tap].offset ||
                channel.taps[tap].weight != match.taps[tap].weight)
               return false;
         }
      }
      filtered |= 1u << c;
   }
   if (!match.count)
      return false;

   double total = 0.0, lo = match.taps[0].offset, hi = lo;
   for (unsigned i = 0; i < match.count; i++) {
      double offset = match.taps[i].offset;
      total += match.taps[i].weight;
      lo = MIN2(lo, offset);
      hi = MAX2(hi, offset);
   }
   if (!(total > 0 && total <= 1.0 && lo >= -63 && hi < 63))
      return false;
   /* The footprint includes both endpoints of each linear sample. */
   unsigned taps = ((unsigned)ceil(hi - lo) + 3) / 2;
   if (taps >= match.count)
      return false;

   b->cursor = nir_before_instr(nir_def_instr(root));
   nir_def *base[] = { nir_channel(b, state->coord[0].def, state->coord[0].comp),
                       nir_channel(b, state->coord[1].def, state->coord[1].comp) };
   nir_def *sum = NULL;
   for (unsigned i = 0; i < taps; i++) {
      nir_def *packed = nir_load_ubo(b, 2, 32, nir_imm_int(b, 0),
                                    nir_imm_int(b, 2 * i * sizeof(uint32_t)), .align_mul = 4);
      nir_def *coords[] = {base[0], base[1]};
      /* The scalar add and multiply accept a shared register in source 0. */
      coords[state->axis] = nir_fadd(b, nir_channel(b, packed, 0), base[state->axis]);
      nir_tex_instr *tex = nir_instr_as_tex(nir_instr_clone(b->shader, &match.texture->instr));
      tex->src[0].src = nir_src_for_ssa(nir_vec2(b, coords[0], coords[1]));
      nir_builder_instr_insert(b, &tex->instr);
      nir_def *sample = nir_channels(b, &tex->def, filtered);
      nir_def *weight = nir_channel(b, packed, 1);
      sum = sum ? nir_ffma(b, weight, sample, sum) : nir_fmul(b, weight, sample);
   }

   nir_def *replacement[4];
   unsigned next = 0;
   for (unsigned c = 0; c < root->num_components; c++) {
      if (filtered & (1u << c))
         replacement[c] = nir_channel(b, sum, next++);
      else
         replacement[c] = nir_channel(b, channels[c].def, channels[c].comp);
   }
   nir_def_rewrite_uses(root, nir_vec(b, replacement, root->num_components));
   *filter = (struct pvr_native_dynamic_filter){
      .count = match.count, .axis = state->axis, .extent = state->size, .outputs = taps,
   };
   memcpy(filter->taps, match.taps, match.count * sizeof(match.taps[0]));
   return true;
}

#endif
