/* Copyright (c) 2026 Shawn Chain */
/* SPDX-License-Identifier: MIT */
#ifndef PVR_NATIVE_RECT_NIR_H
#define PVR_NATIVE_RECT_NIR_H

#include "pvr_native_linear_filter_nir.h"

static inline const nir_variable *
pvr_native_rect_variable(nir_src ref, nir_variable_mode mode)
{
   const nir_instr *instr = nir_def_instr(ref.ssa);
   if (instr->type != nir_instr_type_deref)
      return NULL;

   const nir_deref_instr *deref = nir_instr_as_deref(instr);
   return deref->deref_type == nir_deref_type_var && deref->var->data.mode == mode ?
          deref->var : NULL;
}

static inline const nir_variable *
pvr_native_rect_input(nir_scalar value, unsigned component)
{
   value = nir_scalar_chase_movs(value);
   if (value.comp != component || value.def->bit_size != 32 ||
       nir_def_instr(value.def)->type != nir_instr_type_intrinsic)
      return NULL;

   const nir_intrinsic_instr *load = nir_instr_as_intrinsic(nir_def_instr(value.def));
   if (load->intrinsic != nir_intrinsic_load_deref)
      return NULL;

   const nir_variable *var = pvr_native_rect_variable(load->src[0], nir_var_shader_in);
   return var && !var->data.location_frac && !var->data.compact ? var : NULL;
}

static inline const nir_intrinsic_instr *
pvr_native_rect_output(const nir_shader *shader, unsigned location)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   if (!impl || !exec_list_is_singular(&impl->body))
      return NULL;

   const nir_intrinsic_instr *store = NULL;
   nir_foreach_instr(instr, nir_start_block(impl)) {
      if (instr->type != nir_instr_type_intrinsic)
         continue;
      const nir_intrinsic_instr *candidate = nir_instr_as_intrinsic(instr);
      if (candidate->intrinsic != nir_intrinsic_store_deref)
         continue;
      const nir_variable *var = pvr_native_rect_variable(candidate->src[0], nir_var_shader_out);
      if (!var)
         return NULL;
      if (var->data.location != location)
         continue;
      if (store || var->data.location_frac || var->data.compact ||
          nir_intrinsic_write_mask(candidate) != BITFIELD_MASK(candidate->src[1].ssa->num_components))
         return NULL;
      store = candidate;
   }

   return store;
}

static inline const nir_variable *
pvr_native_rect_forwarded_vec2(nir_def *value)
{
   if (value->num_components < 2)
      return NULL;

   const nir_variable *x = pvr_native_rect_input(nir_get_scalar(value, 0), 0);
   const nir_variable *y = pvr_native_rect_input(nir_get_scalar(value, 1), 1);
   return x == y ? x : NULL;
}

static inline bool
pvr_native_rect_vertex_attributes(const nir_shader *vertex, unsigned varying,
                                    unsigned *position_attribute, unsigned *uv_attribute)
{
   const nir_intrinsic_instr *position = pvr_native_rect_output(vertex, VARYING_SLOT_POS);
   const nir_intrinsic_instr *uv = pvr_native_rect_output(vertex, varying);
   if (!position || !uv || position->src[1].ssa->num_components != 4)
      return false;

   nir_scalar z = nir_scalar_resolved(position->src[1].ssa, 2);
   if (!nir_scalar_is_const(z) || nir_scalar_as_float(z) != 0.0)
      return false;

   nir_scalar w = nir_scalar_resolved(position->src[1].ssa, 3);
   if (!nir_scalar_is_const(w) || nir_scalar_as_float(w) != 1.0)
      return false;

   const nir_variable *position_input = pvr_native_rect_forwarded_vec2(position->src[1].ssa);
   const nir_variable *uv_input = pvr_native_rect_forwarded_vec2(uv->src[1].ssa);
   if (!position_input || !uv_input)
      return false;

   *position_attribute = position_input->data.location;
   *uv_attribute = uv_input->data.location;
   return true;
}

/* Accept a shader whose entire result is one unmodified RGBA sample. */
static inline const nir_variable *
pvr_native_rect_texture_input(const nir_shader *fragment)
{
   const nir_intrinsic_instr *out =
      pvr_native_rect_output(fragment, FRAG_RESULT_DATA0);
   if (!out)
      out = pvr_native_rect_output(fragment, FRAG_RESULT_COLOR);
   if (!out || fragment->info.writes_memory || fragment->info.fs.uses_discard ||
       util_bitcount64(fragment->info.outputs_written) != 1)
      return NULL;

   nir_def *color = out->src[1].ssa;
   if (color->num_components != 4 || color->bit_size != 32)
      return NULL;
   nir_scalar first = nir_scalar_resolved(color, 0);
   if (first.comp != 0 || nir_def_instr(first.def)->type != nir_instr_type_tex)
      return NULL;
   for (unsigned c = 1; c < 4; c++) {
      nir_scalar component = nir_scalar_resolved(color, c);
      if (component.def != first.def || component.comp != c)
         return NULL;
   }

   const nir_tex_instr *tex = nir_instr_as_tex(nir_def_instr(first.def));
   if (tex->op != nir_texop_tex || tex->sampler_dim != GLSL_SAMPLER_DIM_2D ||
       tex->coord_components != 2 || tex->num_srcs != 1 || tex->src[0].src_type != nir_tex_src_coord ||
       tex->dest_type != nir_type_float32 || tex->texture_index || tex->sampler_index ||
       tex->backend_flags || tex->is_array || tex->is_shadow || tex->is_sparse ||
       tex->skip_helpers || tex->embedded_sampler || tex->texture_non_uniform || tex->sampler_non_uniform)
      return NULL;

   const nir_variable *varying = pvr_native_rect_forwarded_vec2(tex->src[0].src.ssa);
   if (!varying || varying->data.location < VARYING_SLOT_VAR0 || varying->data.centroid ||
       varying->data.sample || varying->data.interpolation == INTERP_MODE_FLAT)
      return NULL;
   return varying;
}

enum { PVR_NATIVE_RECT_FILTER_TAPS = 16 };

struct pvr_native_rect_filter {
   unsigned count, axis;
   struct {
      float offset, weight;
   } taps[PVR_NATIVE_RECT_FILTER_TAPS];
};

static inline const nir_variable *
pvr_native_rect_filter_input(const nir_shader *fragment, struct pvr_native_rect_filter *filter)
{
   const nir_intrinsic_instr *out =
      pvr_native_rect_output(fragment, FRAG_RESULT_DATA0);
   if (!out)
      out = pvr_native_rect_output(fragment, FRAG_RESULT_COLOR);
   if (!out || fragment->info.writes_memory || fragment->info.fs.uses_discard ||
       util_bitcount64(fragment->info.outputs_written) != 1)
      return NULL;

   nir_def *color = out->src[1].ssa;
   if (color->num_components != 4 || color->bit_size != 32)
      return NULL;
   nir_scalar alpha = nir_scalar_resolved(color, 3);
   if (!nir_scalar_is_const(alpha) || nir_scalar_as_float(alpha) != 1.0)
      return NULL;

   const nir_variable *varying = NULL;
   nir_def *coords = NULL;
   nir_function_impl *impl = nir_shader_get_entrypoint(fragment);
   nir_foreach_instr(instr, nir_start_block(impl)) {
      if (instr->type != nir_instr_type_intrinsic)
         continue;
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic != nir_intrinsic_load_deref)
         continue;
      const nir_variable *input = pvr_native_rect_variable(intr->src[0], nir_var_shader_in);
      if (!input)
         continue;
      if (coords || input->data.location < VARYING_SLOT_VAR0 || input->data.location_frac ||
          input->data.centroid || input->data.sample || input->data.compact ||
          input->data.interpolation == INTERP_MODE_FLAT || intr->def.num_components < 2 ||
          intr->def.bit_size != 32)
         return NULL;
      varying = input;
      coords = &intr->def;
   }
   if (!coords)
      return NULL;

   struct pvr_native_linear_filter_state state = {
      .coord = {nir_get_scalar(coords, 0), nir_get_scalar(coords, 1)},
   };
   for (unsigned axis = 0; axis < 2; axis++) {
      state.axis = axis;
      state.size = 1;
      struct pvr_native_linear_filter_match rgb[3] = {
         {.state = &state}, {.state = &state}, {.state = &state},
      };
      bool match = true;
      for (unsigned c = 0; c < 3; c++)
         match &= pvr_native_filter_match_sum(&rgb[c], nir_scalar_resolved(color, c), c,
                                              PVR_NATIVE_FILTER_MAX_TAPS);
      unsigned count = rgb[0].count;
      if (!match || count < 2 || count > PVR_NATIVE_RECT_FILTER_TAPS ||
          rgb[1].count != count || rgb[2].count != count ||
          memcmp(rgb[0].taps, rgb[1].taps, count * sizeof(rgb[0].taps[0])) ||
          memcmp(rgb[0].taps, rgb[2].taps, count * sizeof(rgb[0].taps[0])))
         continue;

      double total = 0.0;
      for (unsigned i = 0; i < count; i++)
         total += rgb[0].taps[i].weight;
      if (total > 1.0)
         continue;
      bool valid = true;
      for (unsigned i = 0; i < count; i++)
         valid &= fabs(rgb[0].taps[i].offset) <= 1.0;
      if (!valid)
         continue;
      filter->axis = axis;
      filter->count = count;
      for (unsigned i = 0; i < count; i++) {
         filter->taps[i].offset = rgb[0].taps[i].offset;
         filter->taps[i].weight = rgb[0].taps[i].weight;
      }
      return varying;
   }
   return NULL;
}

#endif
