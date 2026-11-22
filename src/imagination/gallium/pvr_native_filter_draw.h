/* Copyright (c) 2026 Shawn Chain */
/* SPDX-License-Identifier: MIT */
#ifndef PVR_NATIVE_FILTER_DRAW_H
#define PVR_NATIVE_FILTER_DRAW_H

#include "pvr_native_linear_filter_nir.h"

/* Describe an affine varying and the texture state used to prove that its
 * samples along one or both axes lie on the texel-center grid. */
enum pvr_native_box_mode { PVR_BOX_NONE, PVR_BOX_SUMS, PVR_BOX_UNORM8, PVR_FILTER_RENDERED };

struct pvr_native_filter_draw_key {
   unsigned varying;
   unsigned extent[2];
   unsigned point_unit;
   enum pvr_native_box_mode box_mode;
   bool render_only;
};

static inline const nir_variable *
pvr_native_filter_variable(nir_src ref, nir_variable_mode mode)
{
   const nir_instr *instr = nir_def_instr(ref.ssa);
   if (instr->type != nir_instr_type_deref)
      return NULL;

   const nir_deref_instr *deref = nir_instr_as_deref(instr);
   return deref->deref_type == nir_deref_type_var && deref->var->data.mode == mode ?
          deref->var : NULL;
}

static inline const nir_variable *
pvr_native_filter_input(nir_scalar value, unsigned component)
{
   value = nir_scalar_chase_movs(value);
   if (value.comp != component || value.def->bit_size != 32 ||
       nir_def_instr(value.def)->type != nir_instr_type_intrinsic)
      return NULL;

   const nir_intrinsic_instr *load = nir_instr_as_intrinsic(nir_def_instr(value.def));
   if (load->intrinsic != nir_intrinsic_load_deref)
      return NULL;

   const nir_variable *var = pvr_native_filter_variable(load->src[0], nir_var_shader_in);
   return var && !var->data.location_frac && !var->data.compact ? var : NULL;
}

static inline const nir_intrinsic_instr *
pvr_native_filter_output(const nir_shader *shader, unsigned location)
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
      const nir_variable *var = pvr_native_filter_variable(candidate->src[0], nir_var_shader_out);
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
pvr_native_filter_forwarded_vec2(nir_def *value)
{
   if (value->num_components < 2)
      return NULL;

   const nir_variable *x = pvr_native_filter_input(nir_get_scalar(value, 0), 0);
   const nir_variable *y = pvr_native_filter_input(nir_get_scalar(value, 1), 1);
   return x == y ? x : NULL;
}

static inline bool
pvr_native_filter_vertex_attributes(const nir_shader *vertex, unsigned varying,
                                    unsigned *position_attribute, unsigned *uv_attribute)
{
   const nir_intrinsic_instr *position = pvr_native_filter_output(vertex, VARYING_SLOT_POS);
   const nir_intrinsic_instr *uv = pvr_native_filter_output(vertex, varying);
   if (!position || !uv || position->src[1].ssa->num_components != 4)
      return false;

   nir_scalar w = nir_scalar_resolved(position->src[1].ssa, 3);
   if (!nir_scalar_is_const(w) || nir_scalar_as_float(w) != 1.0)
      return false;

   const nir_variable *position_input = pvr_native_filter_forwarded_vec2(position->src[1].ssa);
   const nir_variable *uv_input = pvr_native_filter_forwarded_vec2(uv->src[1].ssa);
   if (!position_input || !uv_input)
      return false;

   *position_attribute = position_input->data.location;
   *uv_attribute = uv_input->data.location;
   return true;
}

/* Compare each vertex with a translated (or mirrored) unit-slope grid.
 * For W=1 the difference inside a triangle is bounded by the differences
 * at its vertices. Check the full endpoints so phase drift is also bounded
 * for wide draws. The tolerance covers rounding in normalized UVs. */
static inline bool
pvr_native_filter_grid_axis(const float clip[4], const float uv[4],
                             float scale, float translate, unsigned extent, double *phase)
{
   if (!extent || !isfinite(scale) || !isfinite(translate) || scale == 0.0f)
      return false;

   double first = (double)clip[0] * scale + translate;
   double source = (double)uv[0] * extent;
   const double error = 1.0 / 16384.0;
   for (int direction = -1; direction <= 1; direction += 2) {
      double translation = source - direction * first;
      bool match = true;
      for (unsigned i = 0; i < 4; i++) {
         double dest = (double)clip[i] * scale + translate;
         double texel = (double)uv[i] * extent;
         match &= fabs(texel - direction * dest - translation) <= error;
      }
      if (match) {
         *phase = translation - floor(translation);
         return true;
      }
   }
   return false;
}

static inline bool
pvr_native_filter_direct_sample(const nir_shader *shader, unsigned location)
{
   if (shader->info.writes_memory || shader->info.fs.uses_discard ||
       util_bitcount64(shader->info.outputs_written) != 1)
      return false;

   const nir_intrinsic_instr *store = pvr_native_filter_output(shader, FRAG_RESULT_DATA0);
   if (!store)
      store = pvr_native_filter_output(shader, FRAG_RESULT_COLOR);
   if (!store || store->src[1].ssa->num_components != 4)
      return false;

   nir_scalar first = nir_scalar_resolved(store->src[1].ssa, 0);
   if (first.comp || nir_def_instr(first.def)->type != nir_instr_type_tex)
      return false;
   for (unsigned c = 1; c < 4; c++) {
      nir_scalar chan = nir_scalar_resolved(store->src[1].ssa, c);
      if (chan.def != first.def || chan.comp != c)
         return false;
   }

   const nir_tex_instr *tex = nir_instr_as_tex(nir_def_instr(first.def));
   if (tex->op != nir_texop_tex || tex->sampler_dim != GLSL_SAMPLER_DIM_2D ||
       tex->coord_components != 2 || tex->num_srcs != 1 || tex->src[0].src_type != nir_tex_src_coord ||
       tex->texture_index || tex->sampler_index || tex->dest_type != nir_type_float32 ||
       tex->backend_flags || tex->is_array || tex->is_shadow || tex->is_sparse ||
       tex->skip_helpers || tex->embedded_sampler || tex->texture_non_uniform || tex->sampler_non_uniform)
      return false;

   const nir_variable *input = pvr_native_filter_forwarded_vec2(tex->src[0].src.ssa);
   return input && input->data.location == location;
}

static inline bool
pvr_native_filter_pack_fragment(nir_shader *shader, struct pvr_native_filter_draw_key key,
                                struct pvr_native_dynamic_filter *filter)
{
   const nir_intrinsic_instr *store = pvr_native_filter_output(shader, FRAG_RESULT_DATA0);
   if (!store)
      store = pvr_native_filter_output(shader, FRAG_RESULT_COLOR);
   if (!store)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   nir_def *coord = NULL;
   nir_foreach_instr(instr, nir_start_block(impl)) {
      if (instr->type != nir_instr_type_intrinsic)
         continue;
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic != nir_intrinsic_load_deref)
         continue;
      const nir_variable *var = pvr_native_filter_variable(intr->src[0], nir_var_shader_in);
      if (!var || var->data.location != key.varying)
         continue;
      if (coord || var->data.location_frac || var->data.centroid || var->data.sample ||
          var->data.interpolation == INTERP_MODE_FLAT || intr->def.num_components < 2 ||
          intr->def.bit_size != 32)
         return false;
      coord = &intr->def;
   }
   if (!coord)
      return false;

   nir_builder b = nir_builder_create(impl);
   struct pvr_native_linear_filter_state state = {
      .coord = { nir_get_scalar(coord, 0), nir_get_scalar(coord, 1) },
   };
   for (unsigned axis = 0; axis < 2; axis++) {
      state.axis = axis;
      state.size = key.extent[axis];
      if (pvr_native_nir_uniform_linear_filter(&b, store->src[1].ssa, &state, filter))
         return true;
   }
   return false;
}

#endif
