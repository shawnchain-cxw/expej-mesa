/* SPDX-License-Identifier: MIT */

/* Copyright (c) 2026 Shawn Chain (Expej modifications) */
#include "pvr_native_nir.h"
#include "pvr_native_filter_draw.h"

#include <math.h>
#include "pvr_native_render.h"
#include "pipe/p_state.h"

#include "hwdef/rogue_hw_utils.h"
#include "nir/nir_constant_expressions.h"
#include "pco/pco_data.h"
#include "pco/usclib/pco_usclib.h"
#include "util/format/u_format.h"
#include "util/hash_table.h"
#include "util/u_debug.h"
#include "util/ralloc.h"

static bool supported_resources(const nir_shader *shader)
{
   if (!shader || shader->info.io_lowered)
      return false;

   /* Validate the remaining declarations here and each UBO access during
    * lowering. An internal shader can retain a reserved slot in num_ubos.
    */
   nir_foreach_variable_with_modes(var, shader, nir_var_uniform | nir_var_mem_ubo | nir_var_mem_ssbo) {
      if (var->data.mode == nir_var_uniform && glsl_type_is_sampler(var->type))
         continue;
      if (var->data.mode != nir_var_mem_ubo && var->data.mode != nir_var_mem_ssbo)
         return false;
   }

   return true;
}

/* Sampler arrays selected by a dynamically uniform GLSL index can use the
 * fixed descriptor slots of the existing native sampling path.
 */
static nir_def *
native_sampler_selection(nir_builder *b, const nir_tex_instr *tex, nir_def *index,
                         unsigned first, unsigned last)
{
   if (first == last) {
      nir_tex_instr *sample = nir_instr_as_tex(nir_instr_clone(b->shader, &tex->instr));
      sample->is_gather_implicit_lod = tex->is_gather_implicit_lod;
      nir_builder_instr_insert(b, &sample->instr);
      int src = nir_tex_instr_src_index(sample, nir_tex_src_texture_offset);
      nir_tex_instr_remove_src(sample, src);
      src = nir_tex_instr_src_index(sample, nir_tex_src_sampler_offset);
      if (src >= 0)
         nir_tex_instr_remove_src(sample, src);
      sample->texture_index += first;
      sample->sampler_index += first;
      return &sample->def;
   }

   const unsigned mid = first + (last - first) / 2;
   nir_push_if(b, nir_ule_imm(b, index, mid));
   nir_def *low = native_sampler_selection(b, tex, index, first, mid);
   nir_push_else(b, NULL);
   nir_def *high = native_sampler_selection(b, tex, index, mid + 1, last);
   nir_pop_if(b, NULL);
   return nir_if_phi(b, low, high);
}

static bool
native_lower_sampler_offset(nir_builder *b, nir_instr *instr, void *range)
{
   if (instr->type != nir_instr_type_tex)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   const int texture = nir_tex_instr_src_index(tex, nir_tex_src_texture_offset);
   const int sampler = nir_tex_instr_src_index(tex, nir_tex_src_sampler_offset);
   if (texture < 0 || tex->offset_non_uniform || tex->texture_index >= PVR_NATIVE_SAMPLERS ||
       (sampler >= 0 && (tex->texture_index != tex->sampler_index ||
                        tex->src[texture].src.ssa != tex->src[sampler].src.ssa)))
      return false;

   /* Queries and texel fetch have no sampler operand in some NIR forms. */
   if (sampler < 0 && !nir_tex_instr_is_query(tex) && tex->op != nir_texop_txf &&
       tex->op != nir_texop_txf_ms)
      return false;

   nir_def *index = tex->src[texture].src.ssa;
   const unsigned max_slot = PVR_NATIVE_SAMPLERS - 1 - tex->texture_index;
   const unsigned last = MIN2(max_slot, nir_unsigned_upper_bound(b->shader, range,
                                                                 nir_get_scalar(index, 0)));
   b->cursor = nir_before_instr(instr);
   nir_def *result = native_sampler_selection(b, tex, index, 0, last);
   nir_def_replace(&tex->def, result);
   return true;
}

static void
native_lower_sampler_offsets(nir_shader *shader)
{
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex ||
                nir_tex_instr_src_index(nir_instr_as_tex(instr), nir_tex_src_texture_offset) < 0)
               continue;
            nir_opt_constant_folding(shader);
            nir_opt_cse(shader);
            struct hash_table *range = _mesa_pointer_hash_table_create(NULL);
            nir_shader_instructions_pass(shader, native_lower_sampler_offset, nir_metadata_none, range);
            _mesa_hash_table_destroy(range, NULL);
            return;
         }
      }
   }
}

/* Scalarization exposes the live component mask, but it need not change the
 * arithmetic handed to the backend. Apply the proven replacement to a fresh
 * clone after confirming both bindings are unique and ordered there too. */
static nir_shader *
native_apply_channel_pair(const nir_shader *source, unsigned rgb_slot, unsigned red_slot, bool opaque)
{
   nir_shader *result = nir_shader_clone(NULL, source);
   if (!result)
      return NULL;
   nir_tex_instr *rgb = NULL, *red = NULL;
   nir_foreach_function_impl(impl, result) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            if (tex->texture_index == rgb_slot) {
               if (rgb || red)
                  goto fail;
               rgb = tex;
            }
            if (tex->texture_index == red_slot) {
               if (!rgb || red || rgb->instr.block != block)
                  goto fail;
               red = tex;
            }
         }
      }
   }
   if (!red)
      goto fail;
   nir_builder b = nir_builder_at(nir_after_instr(&rgb->instr));
   if (opaque) {
      /* The original view supplied one to the old alpha consumers. Keep
       * those uses distinct from the new alpha read of the private image. */
      nir_def *original = nir_vec4(&b, nir_channel(&b, &rgb->def, 0), nir_channel(&b, &rgb->def, 1),
                                   nir_channel(&b, &rgb->def, 2), nir_imm_float(&b, 1));
      nir_def_rewrite_uses_after(&rgb->def, original);
   }
   b.cursor = nir_before_instr(&red->instr);
   nir_def *alpha = nir_channel(&b, &rgb->def, 3);
   nir_def_replace(&red->def, nir_replicate(&b, alpha, 4));
   nir_shader_gather_info(result, nir_shader_get_entrypoint(result));
   return result;
fail:
   ralloc_free(result);
   return NULL;
}

/* The combined fetch occupies the original RGB fetch's position. Each bound
 * slot is referenced exactly once, with the same implicit derivatives and
 * the same SSA coordinate. The original shader remains available for any
 * bindings for which one RGBA image cannot represent these two fetches. */
nir_shader *
pvr_native_pack_sample_channels(const nir_shader *source, uint32_t opaque_views,
                                unsigned *rgb_slot, unsigned *red_slot, bool *needs_opaque)
{
   if (source->info.stage != MESA_SHADER_FRAGMENT || source->info.writes_memory ||
       source->info.fs.uses_discard || source->info.uses_memory_barrier ||
       source->info.uses_control_barrier || source->info.num_textures < 2)
      return NULL;

   nir_shader *shader = nir_shader_clone(NULL, source);
   if (!shader)
      return NULL;
   nir_lower_alu_to_scalar(shader, NULL, NULL);
   nir_opt_copy_prop(shader);
   nir_opt_cse(shader);
   nir_opt_dce(shader);

   unsigned seen = 0, repeated = 0;
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   if (!impl)
      goto fail;
   nir_foreach_function_impl(fn, shader) {
      if (fn != impl)
         goto fail;
   }
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_tex)
            continue;
         nir_tex_instr *tex = nir_instr_as_tex(instr);
         if (tex->texture_index >= PVR_NATIVE_SAMPLERS || tex->sampler_index != tex->texture_index)
            goto fail;
         for (unsigned i = 0; i < tex->num_srcs; ++i) {
            switch (tex->src[i].src_type) {
            case nir_tex_src_coord: case nir_tex_src_lod: case nir_tex_src_bias:
            case nir_tex_src_ddx: case nir_tex_src_ddy: case nir_tex_src_offset:
            case nir_tex_src_projector: case nir_tex_src_comparator: case nir_tex_src_ms_index:
               break;
            default:
               goto fail;
            }
         }
         unsigned bit = BITFIELD_BIT(tex->texture_index);
         repeated |= seen & bit;
         seen |= bit;
      }
   }

   nir_foreach_block(block, impl) {
      nir_tex_instr *rgb[PVR_NATIVE_SAMPLERS];
      unsigned count = 0;
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_tex)
            continue;
         nir_tex_instr *tex = nir_instr_as_tex(instr);
         if (tex->op != nir_texop_tex || tex->sampler_dim != GLSL_SAMPLER_DIM_2D ||
             tex->is_array || tex->is_shadow || tex->is_sparse || tex->embedded_sampler ||
             tex->texture_non_uniform || tex->sampler_non_uniform || tex->skip_helpers ||
             tex->array_is_lowered_cube || tex->backend_flags || tex->coord_components != 2 ||
             tex->num_srcs != 1 || tex->src[0].src_type != nir_tex_src_coord ||
             tex->dest_type != nir_type_float32 || tex->def.num_components != 4 ||
             tex->def.bit_size != 32 || (repeated & BITFIELD_BIT(tex->texture_index)))
            continue;
         nir_component_mask_t used = nir_def_components_read(&tex->def);
         if (used == 7 || (used == 15 && (opaque_views & BITFIELD_BIT(tex->texture_index)))) {
            rgb[count++] = tex;
         } else if (used == 1) {
            /* Prefer the nearest eligible producer to avoid keeping the
             * packed fourth word live across unrelated computations. */
            for (unsigned n = count; n > 0; --n) {
               nir_tex_instr *color = rgb[n - 1];
               if (color->src[0].src.ssa != tex->src[0].src.ssa ||
                   color->can_speculate != tex->can_speculate)
                  continue;
               *rgb_slot = color->texture_index;
               *red_slot = tex->texture_index;
               *needs_opaque = nir_def_components_read(&color->def) & 8;
               ralloc_free(shader);
               return native_apply_channel_pair(source, *rgb_slot, *red_slot, *needs_opaque);
            }
         }
      }
   }
fail:
   ralloc_free(shader);
   return NULL;
}

static bool native_textures(nir_shader *shader, uint32_t *mask, uint32_t *arrays, uint32_t *gathers)
{
   /* Sampler declarations and lowered instructions can both contribute to
    * num_textures. Only the actual indexed bindings consume state slots.
    */
   *mask = 0;
   *arrays = 0;
   *gathers = 0;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            /* The state tracker supplies 2D views for external images.
             * Rectangle views use the same instruction with unnormalized
             * coordinates selected in their sampler descriptors.
             */
            if (tex->sampler_dim == GLSL_SAMPLER_DIM_RECT ||
                tex->sampler_dim == GLSL_SAMPLER_DIM_EXTERNAL)
               tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
            bool fetch = tex->op == nir_texop_txf;
            bool size = tex->op == nir_texop_txs;
            bool levels = tex->op == nir_texop_query_levels;
            bool multisample = tex->sampler_dim == GLSL_SAMPLER_DIM_MS;
            bool buffer = tex->sampler_dim == GLSL_SAMPLER_DIM_BUF;
            if (buffer || multisample) {
               int dummy_lod = nir_tex_instr_src_index(tex, nir_tex_src_lod);
               if (dummy_lod >= 0) {
                  nir_src source = tex->src[dummy_lod].src;
                  if (!nir_src_is_const(source) || nir_src_as_uint(source))
                     return false;
                  nir_tex_instr_remove_src(tex, dummy_lod);
               }
            }
            bool fetch_ms = tex->op == nir_texop_txf_ms;
            bool samples = tex->op == nir_texop_texture_samples;
            bool query = size || levels || samples;
            bool lod = tex->op == nir_texop_txl || (fetch && !buffer) ||
                       (size && !multisample && !buffer);
            bool bias = tex->op == nir_texop_txb;
            bool gradients = tex->op == nir_texop_txd;
            bool gather = tex->op == nir_texop_tg4;
            int projector = nir_tex_instr_src_index(tex, nir_tex_src_projector);
            int comparator = nir_tex_instr_src_index(tex, nir_tex_src_comparator);
            int offset = nir_tex_instr_src_index(tex, nir_tex_src_offset);
            unsigned coords = glsl_get_sampler_dim_coordinate_components(tex->sampler_dim);
            if ((tex->op != nir_texop_tex && !lod && !bias && !gradients && !query &&
                 !gather && !fetch_ms && !fetch) ||
                (buffer && !fetch && !size) ||
                (multisample && !fetch_ms && !size && !samples) ||
                (!multisample && (fetch_ms || samples)) ||
                (fetch_ms && nir_tex_instr_src_index(tex, nir_tex_src_ms_index) < 0) ||
                (gather && (projector >= 0 || tex->component > 3)) ||
                (tex->sampler_dim != GLSL_SAMPLER_DIM_1D &&
                 tex->sampler_dim != GLSL_SAMPLER_DIM_2D &&
                 tex->sampler_dim != GLSL_SAMPLER_DIM_3D &&
                 tex->sampler_dim != GLSL_SAMPLER_DIM_CUBE && !multisample && !buffer) ||
                (tex->is_array && (!multisample && tex->sampler_dim != GLSL_SAMPLER_DIM_1D &&
                                   tex->sampler_dim != GLSL_SAMPLER_DIM_2D &&
                                   tex->sampler_dim != GLSL_SAMPLER_DIM_CUBE)) ||
                tex->is_sparse || (!query && tex->is_shadow != (comparator >= 0)) ||
                (fetch && tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE) ||
                (query && (offset >= 0 || projector >= 0 || comparator >= 0)) ||
                tex->texture_index >= PVR_NATIVE_SAMPLERS || tex->sampler_index != tex->texture_index ||
                (!query && tex->coord_components != coords + tex->is_array) ||
                (tex->dest_type != nir_type_float32 && tex->dest_type != nir_type_int32 &&
                 tex->dest_type != nir_type_uint32) ||
                tex->num_srcs != (unsigned)!query + (lod || bias || fetch_ms) + 2 * gradients +
                                 (projector >= 0) + (comparator >= 0) + (offset >= 0) ||
                (!query && nir_tex_instr_src_index(tex, nir_tex_src_coord) < 0) ||
                (lod && nir_tex_instr_src_index(tex, nir_tex_src_lod) < 0) ||
                (bias && nir_tex_instr_src_index(tex, nir_tex_src_bias) < 0) ||
                (gradients && (nir_tex_instr_src_index(tex, nir_tex_src_ddx) < 0 ||
                               nir_tex_instr_src_index(tex, nir_tex_src_ddy) < 0)))
               return false;
            for (unsigned i = 0; i < tex->num_srcs; ++i) {
               if (nir_src_bit_size(tex->src[i].src) != 32)
                  return false;
            }
            *mask |= BITFIELD_BIT(tex->texture_index);
            if (tex->is_array || buffer)
               *arrays |= BITFIELD_BIT(tex->texture_index);
            if (gather || (tex->backend_flags & PCO_TEX_USE_LINEAR_SAMPLER))
               *gathers |= BITFIELD_BIT(tex->sampler_index);
         }
      }
   }
   return true;
}

static bool native_lower_shadow(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   if (!tex->is_shadow || nir_tex_instr_is_query(tex))
      return false;
   const uint16_t *states = data;
   unsigned state = states ? states[tex->sampler_index] : 0;
   int cmp = nir_tex_instr_src_index(tex, nir_tex_src_comparator);
   int proj = nir_tex_instr_src_index(tex, nir_tex_src_projector);
   b->cursor = nir_before_instr(instr);
   nir_def *ref = tex->src[cmp].src.ssa;
   if (proj >= 0)
      ref = nir_fdiv(b, ref, tex->src[proj].src.ssa);
   if (!(state & BITFIELD_BIT(15)))
      ref = nir_fsat(b, ref);

   nir_tex_instr *sample = nir_tex_instr_create(b->shader, tex->num_srcs - 1);
   sample->op = tex->op;
   sample->sampler_dim = tex->sampler_dim;
   sample->dest_type = tex->dest_type;
   sample->coord_components = tex->coord_components;
   sample->is_array = tex->is_array;
   sample->texture_index = tex->texture_index;
   sample->sampler_index = tex->sampler_index;
   sample->component = tex->component;
   for (unsigned i = 0, j = 0; i < tex->num_srcs; i++) {
      if (i != cmp) {
         sample->src[j].src_type = tex->src[i].src_type;
         sample->src[j++].src = nir_src_for_ssa(tex->src[i].src.ssa);
      }
   }
   nir_def_init(&sample->instr, &sample->def, 4, 32);
   nir_builder_instr_insert(b, &sample->instr);
   const bool gather = tex->op == nir_texop_tg4;
   nir_def *depth = gather ? &sample->def : nir_channel(b, &sample->def, 0);
   nir_def *pass;
   switch (state & 7) {
   case PIPE_FUNC_NEVER: pass = nir_imm_false(b); break;
   case PIPE_FUNC_LESS: pass = nir_flt(b, ref, depth); break;
   case PIPE_FUNC_EQUAL: pass = nir_feq(b, ref, depth); break;
   case PIPE_FUNC_LEQUAL: pass = nir_fge(b, depth, ref); break;
   case PIPE_FUNC_GREATER: pass = nir_flt(b, depth, ref); break;
   case PIPE_FUNC_NOTEQUAL: pass = nir_fneu(b, ref, depth); break;
   case PIPE_FUNC_GEQUAL: pass = nir_fge(b, ref, depth); break;
   default: pass = nir_imm_true(b); break;
   }
   nir_def *result = nir_b2f32(b, pass);
   if (gather && result->num_components == 1)
      result = nir_vec4(b, result, result, result, result);
   else if (!gather && !tex->is_new_style_shadow) {
      nir_def *channels[4];
      for (unsigned i = 0; i < 4; i++) {
         unsigned swizzle = (state >> (3 + i * 3)) & 7;
         channels[i] = swizzle < PIPE_SWIZZLE_0 ? result :
                       nir_imm_float(b, swizzle == PIPE_SWIZZLE_1);
      }
      result = nir_vec(b, channels, 4);
   }
   nir_def_replace(&tex->def, result);
   return true;
}

/* Move a relaxed vector sum through smooth interpolation, including sums
 * assembled from components in several packed varying slots. The shader
 * linker removes producer outputs no longer consumed by the fragment stage. */
static bool native_link_affine_components(nir_shader *vs, nir_shader *fs)
{
   nir_function_impl *vi = nir_shader_get_entrypoint(vs), *fi = nir_shader_get_entrypoint(fs);
   if (vs->info.has_transform_feedback_varyings || vs->info.float_controls_execution_mode ||
       fs->info.float_controls_execution_mode || !exec_list_is_singular(&vi->body) ||
       !exec_list_is_singular(&fi->body))
      return false;
   nir_foreach_instr(instr, nir_start_block(fi)) {
      if (instr->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *add = nir_instr_as_alu(instr);
      unsigned n = add->def.num_components;
      if (add->op != nir_op_fadd || add->fp_math_ctrl || n < 2 || n > 4 || add->def.bit_size != 32)
         continue;
      nir_scalar values[2][4] = {0};
      unsigned precision = 0;
      bool valid = true;
      for (unsigned k = 0; valid && k < 2; k++) {
         for (unsigned c = 0; valid && c < n; c++) {
            nir_scalar src = nir_scalar_resolved(add->src[k].src.ssa, add->src[k].swizzle[c]);
            nir_instr *def = nir_def_instr(src.def);
            if (def->type != nir_instr_type_intrinsic ||
                nir_instr_as_intrinsic(def)->intrinsic != nir_intrinsic_load_deref) {
               valid = false;
               break;
            }
            nir_deref_instr *d = nir_src_as_deref(nir_instr_as_intrinsic(def)->src[0]);
            if (d->deref_type != nir_deref_type_var || d->var->data.mode != nir_var_shader_in ||
                d->var->data.location < VARYING_SLOT_VAR0 || d->var->data.location_frac ||
                d->var->data.interpolation != INTERP_MODE_SMOOTH || d->var->data.invariant ||
                d->var->data.centroid || d->var->data.sample || d->var->data.patch ||
                d->var->data.per_primitive ||
                (precision && precision != d->var->data.precision)) {
               valid = false;
               break;
            }
            precision = d->var->data.precision;
            const nir_intrinsic_instr *store = pvr_native_filter_output(vs, d->var->data.location);
            if (!store || src.comp >= store->src[1].ssa->num_components ||
                nir_src_as_deref(store->src[0])->var->data.invariant) {
               valid = false;
               break;
            }
            values[k][c] = nir_get_scalar(store->src[1].ssa, src.comp);
         }
      }
      if (!valid)
         continue;
      unsigned slot = VARYING_SLOT_VAR0;
      uint64_t occupied = vs->info.outputs_written | fs->info.inputs_read;
      while (slot < MIN2(VARYING_SLOT_MAX, 64) && (occupied & BITFIELD64_BIT(slot)))
         ++slot;
      if (slot >= MIN2(VARYING_SLOT_MAX, 64))
         continue;
      const struct glsl_type *type = glsl_vector_type(GLSL_TYPE_FLOAT, n);
      nir_variable *out = nir_create_variable_with_location(vs, nir_var_shader_out, slot, type);
      nir_variable *in = nir_create_variable_with_location(fs, nir_var_shader_in, slot, type);
      out->data.interpolation = in->data.interpolation = INTERP_MODE_SMOOTH;
      out->data.precision = in->data.precision = precision;
      nir_builder v = nir_builder_at(nir_after_block_before_jump(nir_start_block(vi)));
      nir_def *channels[4];
      for (unsigned c = 0; c < n; c++)
         channels[c] = nir_fadd(&v, nir_channel(&v, values[0][c].def, values[0][c].comp),
                                nir_channel(&v, values[1][c].def, values[1][c].comp));
      nir_store_var(&v, out, nir_vec(&v, channels, n), BITFIELD_MASK(n));
      nir_builder f = nir_builder_at(nir_before_instr(instr));
      nir_def_replace(&add->def, nir_load_var(&f, in));
      nir_opt_dce(fs);
      nir_shader_gather_info(vs, vi);
      nir_shader_gather_info(fs, fi);
      return true;
   }
   return false;
}

static bool native_pixel_merge_safe(nir_shader *shader)
{
   if (shader->info.uses_wide_subgroup_intrinsics || shader->info.fs.require_full_quads ||
       shader->info.fs.needs_full_quad_helper_invocations)
      return false;
   if (!shader->info.fs.needs_coarse_quad_helper_invocations)
      return true;

   /* Ordinary samples are handled by the sampler-state check at draw time.
    * Explicit quad operations and helper-dependent code still need quads.
    */
   nir_foreach_function_impl (impl, shader) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (nir_intrinsic_has_semantic(intr, NIR_INTRINSIC_QUADGROUP) ||
                nir_intrinsic_has_semantic(intr, NIR_INTRINSIC_SUBGROUP) ||
                intr->intrinsic == nir_intrinsic_load_helper_invocation ||
                intr->intrinsic == nir_intrinsic_is_helper_invocation)
               return false;
         }
      }
   }
   return true;
}

struct native_texture_layout {
   unsigned base, array_base, compare_base, gather_base;
   uint32_t arrays, gathers;
   bool compute;
};

static bool lower_texture_state(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct native_texture_layout *layout = data;
   unsigned base = layout->base;
   unsigned slot = nir_intrinsic_has_desc_set(intr) ? nir_intrinsic_desc_set(intr) : 0;
   /* Storage images and PCO's point sampler use the descriptor-set layout. */
   if (slot >= PVR_NATIVE_SAMPLERS ||
       (nir_intrinsic_has_binding(intr) && nir_intrinsic_binding(intr)))
      return false;
   bool gather = false;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_tex_meta_pco: {
      unsigned first = nir_intrinsic_component(intr);
      b->cursor = nir_before_instr(&intr->instr);
      nir_def *components[PCO_IMAGE_META_COUNT];
      for (unsigned i = 0; i < intr->num_components; i++) {
         if ((first + i == PCO_IMAGE_META_LAYER_SIZE || first + i == PCO_IMAGE_META_BUFFER_ELEMS) &&
             (layout->arrays & BITFIELD_BIT(slot))) {
            unsigned rank = util_bitcount(layout->arrays & BITFIELD_MASK(slot));
            components[i] = nir_load_preamble(b, 1, 32, .base = layout->array_base + rank);
         } else if (layout->compute && first + i == PCO_IMAGE_META_PCK_INFO) {
            components[i] = nir_load_preamble(b, 1, 32, .base = layout->compare_base + 2 * slot + 1);
         } else {
            components[i] = nir_imm_int(b, 0);
         }
      }
      nir_def_replace(&intr->def, nir_vec(b, components, intr->num_components));
      return true;
   }
   case nir_intrinsic_load_smp_meta_pco:
      assert(layout->compute && intr->num_components == 1 &&
             nir_intrinsic_component(intr) == PCO_SAMPLER_META_COMPARE_OP);
      b->cursor = nir_before_instr(&intr->instr);
      nir_def_replace(&intr->def, nir_load_preamble(b, 1, 32, .base = layout->compare_base + 2 * slot));
      return true;
   case nir_intrinsic_load_tex_state_pco:
      break;
   case nir_intrinsic_load_smp_state_pco:
      gather = nir_intrinsic_flags(intr);
      base += PVR_NATIVE_SAMPLER_SHARED - PVR_NATIVE_TEXTURE_SHARED;
      break;
   default:
      return false;
   }
   /* Gallium supplies the slot as an unpacked texture index. PCO's
    * descriptor lowering puts its low 16 bits in the set field.
    */
   assert(!nir_intrinsic_binding(intr));
   if (gather) {
      assert(layout->gathers & BITFIELD_BIT(slot));
      unsigned rank = util_bitcount(layout->gathers & BITFIELD_MASK(slot));
      base = layout->gather_base + rank * PVR_NATIVE_SAMPLER_STATE_DWORDS;
   } else {
      base += slot * PVR_NATIVE_TEXTURE_STATE_DWORDS;
   }
   b->cursor = nir_before_instr(&intr->instr);
   unsigned first = nir_intrinsic_component(intr);
   nir_def *load = nir_load_preamble(b, intr->num_components, 32, .base = base + first);
   nir_def_replace(&intr->def, load);
   return true;
}

static bool native_trim_sample(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_smp_pco)
      return false;
   unsigned components = util_last_bit(nir_def_components_read(&intr->def));
   if (!components || components == intr->def.num_components)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *sample = nir_smp_pco(b, components, intr->src[0].ssa, intr->src[1].ssa, intr->src[2].ssa,
                                 .smp_flags_pco = nir_intrinsic_smp_flags_pco(intr),
                                 .range = nir_intrinsic_range(intr));
   nir_def_replace(&intr->def, nir_pad_vector(b, sample, intr->def.num_components));
   return true;
}

/* Encode the normalized descriptor's result range for NIR's arithmetic
 * passes. The redundant clamp is dropped after optimization.
 */
static bool native_bound_normalized_sample(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_smp_pco || intr->def.bit_size != 32)
      return false;

   b->cursor = nir_after_instr(&intr->instr);
   nir_def_rewrite_uses_after(&intr->def, nir_fsat(b, &intr->def));
   return true;
}

static bool native_positive_constant(nir_scalar value)
{
   if (!nir_scalar_is_const(value))
      return false;
   double number = nir_scalar_as_float(value);
   return isfinite(number) && number > 0.0;
}

/* A normalized sample has a nonnegative value with an unsigned zero.
 * A piecewise function with y = k*x around zero, for finite positive k,
 * already returns +0 there. The outer greater-than-zero guard is redundant.
 */
static bool native_fold_sample_zero_guard(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if (alu->op != nir_op_bcsel || alu->def.num_components != 1 || alu->def.bit_size != 32)
      return false;

   nir_scalar select = nir_get_scalar(&alu->def, 0);
   nir_scalar guard = nir_scalar_chase_alu_src(select, 0);
   nir_scalar curve = nir_scalar_chase_alu_src(select, 1);
   if (!nir_scalar_is_zero(nir_scalar_chase_alu_src(select, 2)) ||
       !nir_scalar_is_alu(guard) || nir_scalar_alu_op(guard) != nir_op_flt ||
       !nir_scalar_is_zero(nir_scalar_chase_alu_src(guard, 0)) ||
       !nir_scalar_is_alu(curve) || nir_scalar_alu_op(curve) != nir_op_bcsel)
      return false;

   nir_scalar value = nir_scalar_chase_alu_src(guard, 1);
   if (!nir_scalar_is_alu(value) || nir_scalar_alu_op(value) != nir_op_fsat)
      return false;
   nir_scalar sample = nir_scalar_chase_alu_src(value, 0);
   if (!nir_scalar_is_intrinsic(sample) || nir_scalar_intrinsic_op(sample) != nir_intrinsic_smp_pco)
      return false;

   nir_scalar threshold = nir_scalar_chase_alu_src(curve, 0);
   nir_scalar linear = nir_scalar_chase_alu_src(curve, 1);
   if (!nir_scalar_is_alu(threshold) || nir_scalar_alu_op(threshold) != nir_op_flt ||
       !nir_scalar_equal(nir_scalar_chase_alu_src(threshold, 0), value) ||
       !native_positive_constant(nir_scalar_chase_alu_src(threshold, 1)) ||
       !nir_scalar_is_alu(linear) || nir_scalar_alu_op(linear) != nir_op_fmul)
      return false;
   nir_scalar a = nir_scalar_chase_alu_src(linear, 0);
   nir_scalar c = nir_scalar_chase_alu_src(linear, 1);
   if (!((nir_scalar_equal(a, value) && native_positive_constant(c)) ||
         (nir_scalar_equal(c, value) && native_positive_constant(a))))
      return false;

   b->cursor = nir_before_instr(&alu->instr);
   nir_def_replace(&alu->def, nir_channel(b, curve.def, curve.comp));
   return true;
}

static bool native_scalar_op(nir_scalar value, nir_op op)
{
   return nir_scalar_is_alu(value) && nir_scalar_alu_op(value) == op;
}

static bool native_float_in_range(nir_scalar value, float lo, float hi)
{
   if (!nir_scalar_is_const(value))
      return false;
   double number = nir_scalar_as_float(value);
   return number >= lo && number <= hi;
}

static bool native_open_positive_power(nir_scalar value, nir_scalar *base,
                                       float *exponent)
{
   if (!native_scalar_op(value, nir_op_fexp2) ||
       nir_alu_instr_is_exact(nir_instr_as_alu(nir_def_instr(value.def))))
      return false;

   nir_scalar product = nir_scalar_chase_alu_src(value, 0);
   if (!native_scalar_op(product, nir_op_fmul) ||
       nir_alu_instr_is_exact(nir_instr_as_alu(nir_def_instr(product.def))))
      return false;

   nir_scalar logarithm = nir_scalar_chase_alu_src(product, 0);
   nir_scalar scale = nir_scalar_chase_alu_src(product, 1);
   if (nir_scalar_is_const(logarithm))
      SWAP(logarithm, scale);
   if (!native_scalar_op(logarithm, nir_op_flog2) ||
       nir_alu_instr_is_exact(nir_instr_as_alu(nir_def_instr(logarithm.def))) ||
       !native_float_in_range(scale, 0.25f, 4.0f))
      return false;

   *base = nir_scalar_chase_alu_src(logarithm, 0);
   *exponent = nir_scalar_as_float(scale);
   return true;
}

static bool native_match_scaled_sample(nir_scalar value, nir_scalar input,
                                       float minimum, float maximum)
{
   if (!native_scalar_op(value, nir_op_fmul))
      return false;
   nir_scalar sample = nir_scalar_chase_alu_src(value, 0);
   nir_scalar factor = nir_scalar_chase_alu_src(value, 1);
   if (nir_scalar_is_const(sample))
      SWAP(sample, factor);
   return nir_scalar_equal(sample, input) &&
          native_float_in_range(factor, minimum, maximum);
}

/* PCK with U8888 scaling implements packUnorm4x8's own [0, 1] clamp.
 * A scalar may pass through one vector construction on the way to the pack.
 */
static bool native_consumed_by_unorm8_pack(const nir_def *value, bool follow_vec)
{
   if (nir_def_used_by_if(value))
      return false;

   nir_foreach_use(use, value) {
      nir_instr *consumer = nir_src_parent_instr(use);
      if (consumer->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(consumer);
         if (intr->intrinsic != nir_intrinsic_pack_pco ||
             !util_format_is_rgba8_variant(util_format_description(nir_intrinsic_format(intr))) ||
             !util_format_is_unorm(nir_intrinsic_format(intr)))
            return false;
      } else if (follow_vec && consumer->type == nir_instr_type_alu) {
         nir_alu_instr *vec = nir_instr_as_alu(consumer);
         if (!nir_op_is_vec_or_mov(vec->op) ||
             !native_consumed_by_unorm8_pack(&vec->def, false))
            return false;
      } else {
         return false;
      }
   }
   return true;
}

/* Combine the powers in a piecewise curve on a normalized input:
 *   pow(x < t ? k*x : pow(a*x+c, p), q)
 * becomes one power with a selected base and exponent. The high base is
 * bounded away from zero and overflow, including before the second power.
 * Retain the positive-input guard for zero on the low branch.
 */
static bool native_fuse_piecewise_power(nir_builder *b, nir_alu_instr *alu,
                                       void *data)
{
   if (alu->op != nir_op_bcsel || alu->def.num_components != 1 ||
       alu->def.bit_size != 32 || nir_alu_instr_is_exact(alu) ||
       nir_is_rounding_mode_rtz(b->shader->info.float_controls_execution_mode, 32))
      return false;

   nir_scalar result = nir_get_scalar(&alu->def, 0);
   nir_scalar guard = nir_scalar_chase_alu_src(result, 0);
   nir_scalar saturation = nir_scalar_chase_alu_src(result, 1);
   if (!nir_scalar_is_zero(nir_scalar_chase_alu_src(result, 2)) ||
       !native_scalar_op(guard, nir_op_flt) ||
       !nir_scalar_is_zero(nir_scalar_chase_alu_src(guard, 0)) ||
       !native_scalar_op(saturation, nir_op_fsat))
      return false;

   nir_scalar piecewise;
   float outer_exponent;
   if (!native_open_positive_power(nir_scalar_chase_alu_src(saturation, 0),
                                   &piecewise, &outer_exponent) ||
       !nir_scalar_equal(nir_scalar_chase_alu_src(guard, 1), piecewise) ||
       !native_scalar_op(piecewise, nir_op_bcsel))
      return false;

   nir_scalar condition = nir_scalar_chase_alu_src(piecewise, 0);
   nir_scalar low = nir_scalar_chase_alu_src(piecewise, 1);
   nir_scalar high_power = nir_scalar_chase_alu_src(piecewise, 2);
   if (!native_scalar_op(condition, nir_op_flt) ||
       !native_float_in_range(nir_scalar_chase_alu_src(condition, 1), 0.0f, 1.0f))
      return false;

   nir_scalar input = nir_scalar_chase_alu_src(condition, 0);
   if (!native_scalar_op(input, nir_op_fsat) ||
       !native_match_scaled_sample(low, input, 0.0f, 2.0f))
      return false;

   nir_scalar high;
   float inner_exponent;
   if (!native_open_positive_power(high_power, &high, &inner_exponent) ||
       !native_scalar_op(high, nir_op_fadd))
      return false;

   nir_scalar scaled = nir_scalar_chase_alu_src(high, 0);
   nir_scalar bias = nir_scalar_chase_alu_src(high, 1);
   if (nir_scalar_is_const(scaled))
      SWAP(scaled, bias);
   if (!native_float_in_range(bias, 1.0f / 32.0f, 1.0f) ||
       !native_match_scaled_sample(scaled, input, 0.0f, 1.0f))
      return false;

   b->cursor = nir_before_instr(&alu->instr);
   nir_def *cond = nir_channel(b, condition.def, condition.comp);
   nir_def *base = nir_bcsel(b, cond, nir_channel(b, low.def, low.comp),
                                nir_channel(b, high.def, high.comp));
   nir_def *exponent = nir_bcsel(b, cond, nir_imm_float(b, outer_exponent),
                                     nir_imm_float(b, inner_exponent * outer_exponent));
   nir_def *power = nir_fexp2(b, nir_fmul(b, nir_flog2(b, base), exponent));
   if (!native_consumed_by_unorm8_pack(&alu->def, true))
      power = nir_fsat(b, power);
   nir_def *zero = nir_imm_float(b, 0.0f);
   nir_def_replace(&alu->def,
                   nir_bcsel(b, nir_flt(b, zero, base), power, zero));
   return true;
}

/* Called for normalized sampler views whose results already lie in [0, 1]. */
static bool native_drop_sample_saturation(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if (alu->op != nir_op_fsat || alu->def.bit_size != 32)
      return false;

   for (unsigned c = 0; c < alu->def.num_components; c++) {
      nir_scalar channel = nir_scalar_resolved(alu->src[0].src.ssa, alu->src[0].swizzle[c]);
      nir_instr *source = nir_def_instr(channel.def);
      if (source->type != nir_instr_type_intrinsic ||
          nir_instr_as_intrinsic(source)->intrinsic != nir_intrinsic_smp_pco)
         return false;
   }

   b->cursor = nir_before_instr(&alu->instr);
   nir_def_replace(&alu->def, nir_ssa_for_alu_src(b, alu, 0));
   return true;
}

static bool lower_native_point_size(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_output ||
       nir_intrinsic_io_semantics(intr).location != VARYING_SLOT_PSIZ)
      return false;
   if (data) {
      b->cursor = nir_before_instr(&intr->instr);
      nir_src_rewrite(&intr->src[0], nir_imm_float(b, *(const float *)data));
   } else {
      nir_instr_remove(&intr->instr);
   }
   return true;
}

struct native_constants {
   unsigned dwords, base;
   unsigned ubo_base;
   uint32_t ubos;
   bool valid, default_in_memory;
   const struct pvr_native_constant_stage *specialized;
};

static uint32_t native_ubo_mask(nir_shader *shader, bool default_in_memory)
{
   uint32_t mask = 0;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_ubo && intr->intrinsic != nir_intrinsic_load_ubo_vec4)
               continue;
            if (!nir_src_is_const(intr->src[0])) {
               /* Dynamic bindings index a dense descriptor table. */
               mask |= BITFIELD_MASK(PVR_NATIVE_UBO_COUNT + 1);
               continue;
            }
            if (nir_src_as_uint(intr->src[0]) > PVR_NATIVE_UBO_COUNT)
               return UINT32_MAX;
            unsigned binding = nir_src_as_uint(intr->src[0]);
            if (binding || default_in_memory || !nir_src_is_const(intr->src[1]))
               mask |= BITFIELD_BIT(binding);
         }
      }
   }
   return mask;
}

static nir_def *native_load_ubo(nir_builder *b, nir_intrinsic_instr *intr,
                                nir_def *descriptor, bool vec4)
{
   nir_def *offset = intr->src[1].ssa;
   if (vec4) {
      offset = nir_ishl_imm(b, nir_iadd_imm(b, offset, nir_intrinsic_base(intr)), 4);
      offset = nir_iadd_imm(b, offset, 4 * nir_intrinsic_component(intr));
   }
   unsigned size = intr->num_components * sizeof(uint32_t);
   nir_def *bound = nir_channel(b, descriptor, 2);
   nir_def *in_bounds = nir_iand(b, nir_uge_imm(b, bound, size),
                                  nir_uge(b, nir_iadd_imm(b, bound, -(int)size), offset));
   nir_push_if(b, in_bounds);
   nir_def *base_lo = nir_channel(b, descriptor, 0);
   nir_def *lo = nir_iadd(b, base_lo, offset);
   nir_def *hi = nir_iadd(b, nir_channel(b, descriptor, 1),
                           nir_b2i32(b, nir_ult(b, lo, base_lo)));
   nir_def *load = nir_load_global_2x32(b, intr->num_components, 32, nir_vec2(b, lo, hi),
                                        .access = ACCESS_NON_WRITEABLE,
                                        .align_mul = sizeof(uint32_t), .align_offset = 0);
   nir_push_else(b, NULL);
   nir_def *zero = nir_imm_zero(b, intr->num_components, 32);
   nir_pop_if(b, NULL);
   return nir_if_phi(b, load, zero);
}

static bool lower_constants(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   bool vec4 = intr->intrinsic == nir_intrinsic_load_ubo_vec4;
   if (intr->intrinsic != nir_intrinsic_load_ubo && !vec4)
      return false;
   struct native_constants *constants = data;
   if (intr->def.bit_size != 32 || intr->num_components > 4 ||
       (nir_intrinsic_access(intr) & (ACCESS_VOLATILE | ACCESS_COHERENT))) {
      constants->valid = false;
      return false;
   }
   if (!nir_src_is_const(intr->src[0])) {
      b->cursor = nir_before_instr(&intr->instr);
      nir_def *binding = intr->src[0].ssa;
      nir_def *descriptor = nir_imm_zero(b, PVR_NATIVE_UBO_DESCRIPTOR_DWORDS, 32);
      u_foreach_bit(slot, constants->ubos) {
         nir_def *value = nir_load_preamble(b, PVR_NATIVE_UBO_DESCRIPTOR_DWORDS, 32,
                  .base = constants->ubo_base + slot * PVR_NATIVE_UBO_DESCRIPTOR_DWORDS);
         descriptor = nir_bcsel(b, nir_ieq_imm(b, binding, slot), value, descriptor);
      }
      nir_def_replace(&intr->def, native_load_ubo(b, intr, descriptor, vec4));
      return true;
   }
   unsigned binding = nir_src_as_uint(intr->src[0]);
   if (binding || constants->default_in_memory || !nir_src_is_const(intr->src[1])) {
      unsigned rank = util_bitcount(constants->ubos & BITFIELD_MASK(binding));
      b->cursor = nir_before_instr(&intr->instr);
      nir_def *descriptor = nir_load_preamble(b, PVR_NATIVE_UBO_DESCRIPTOR_DWORDS, 32,
                  .base = constants->ubo_base + rank * PVR_NATIVE_UBO_DESCRIPTOR_DWORDS);
      nir_def *load = native_load_ubo(b, intr, descriptor, vec4);
      nir_def_replace(&intr->def, load);
      return true;
   }
   uint64_t offset = nir_src_as_uint(intr->src[1]);
   if (vec4)
      offset = (offset + nir_intrinsic_base(intr)) * 16 + nir_intrinsic_component(intr) * 4;
   if ((offset & 3) || offset / 4 > constants->dwords ||
       intr->num_components > constants->dwords - offset / 4) {
      constants->valid = false;
      return false;
   }
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *load = nir_load_preamble(b, intr->num_components, 32, .base = constants->base + offset / 4);
   if (constants->specialized) {
      const struct pvr_native_constant_stage *stage = constants->specialized;
      nir_def *components[NIR_MAX_VEC_COMPONENTS];
      for (unsigned i = 0; i < intr->num_components; i++) {
         unsigned word = offset / 4 + i;
         components[i] = stage->known[word] ? nir_imm_int(b, stage->words[word]) : nir_channel(b, load, i);
      }
      load = nir_vec(b, components, intr->num_components);
   }
   nir_def_replace(&intr->def, load);
   return true;
}

static void reserve(pco_range *range, unsigned *cursor, unsigned count)
{
   range->start = *cursor;
   range->count = count;
   *cursor += count;
}

static unsigned slot_size(nir_shader *shader, nir_variable_mode mode, unsigned location)
{
   unsigned total = 0;
   nir_foreach_variable_with_modes(var, shader, mode) {
      if (var->data.location == location)
         total += glsl_count_dword_slots(var->type, false);
   }
   return total;
}


/* Check the shader before lowering the blend so that the packed backend
 * only substitutes a single smooth RGBA input written directly to color. */
static bool native_direct_color_blend(nir_shader *fragment, const nir_lower_blend_rt *rt)
{
   if (rt->colormask != 0xf || rt->rgb.func != PIPE_BLEND_ADD ||
       rt->rgb.src_factor != PIPE_BLENDFACTOR_SRC_ALPHA ||
       rt->rgb.dst_factor != PIPE_BLENDFACTOR_INV_SRC_ALPHA ||
       rt->alpha.func != PIPE_BLEND_ADD || rt->alpha.src_factor != PIPE_BLENDFACTOR_ZERO ||
       rt->alpha.dst_factor != PIPE_BLENDFACTOR_ONE)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(fragment);
   if (!exec_list_is_singular(&impl->body))
      return false;
   nir_intrinsic_instr *output = NULL;
   nir_foreach_block (block, impl) {
      nir_foreach_instr (instr, block) {
         if (instr->type == nir_instr_type_deref || instr->type == nir_instr_type_alu ||
             instr->type == nir_instr_type_load_const)
            continue;
         if (instr->type != nir_instr_type_intrinsic)
            return false;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_deref)
            continue;
         if (output || intr->intrinsic != nir_intrinsic_store_deref ||
             nir_intrinsic_write_mask(intr) != 0xf)
            return false;
         nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
         if (deref->deref_type != nir_deref_type_var ||
             !nir_deref_mode_is(deref, nir_var_shader_out) ||
             deref->var->data.location != FRAG_RESULT_DATA0)
            return false;
         output = intr;
      }
   }
   if (!output || nir_src_num_components(output->src[1]) != 4 ||
       nir_src_bit_size(output->src[1]) != 32)
      return false;

   nir_def *value = output->src[1].ssa;
   nir_scalar first = nir_scalar_resolved(value, 0);
   if (first.comp != 0 || first.def->num_components != 4 ||
       nir_def_instr(first.def)->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_instr *load = nir_instr_as_intrinsic(nir_def_instr(first.def));
   if (load->intrinsic != nir_intrinsic_load_deref)
      return false;
   nir_deref_instr *deref = nir_src_as_deref(load->src[0]);
   if (deref->deref_type != nir_deref_type_var ||
       !nir_deref_mode_is(deref, nir_var_shader_in) ||
       deref->var->data.location < VARYING_SLOT_VAR0 ||
       (deref->var->data.interpolation != INTERP_MODE_NONE &&
        deref->var->data.interpolation != INTERP_MODE_SMOOTH))
      return false;
   for (unsigned i = 1; i < 4; ++i) {
      nir_scalar component = nir_scalar_resolved(value, i);
      if (component.def != first.def || component.comp != i)
         return false;
   }
   return true;
}

static bool native_inline_vertex_input(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct pvr_native_vertex_constants *constants = data;
   if (intr->intrinsic != nir_intrinsic_load_deref || intr->def.bit_size != 32 ||
       intr->def.num_components > 4)
      return false;
   nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
   if (deref->deref_type != nir_deref_type_var || !nir_deref_mode_is(deref, nir_var_shader_in))
      return false;
   const nir_variable *var = deref->var;
   unsigned index = var->data.location - VERT_ATTRIB_GENERIC0;
   if (index >= PVR_NATIVE_VERTEX_STREAMS || !(constants->mask & BITFIELD_BIT(index)) ||
       var->data.location_frac || !glsl_type_is_vector_or_scalar(var->type) ||
       glsl_get_base_type(var->type) != GLSL_TYPE_FLOAT)
      return false;
   if (constants->components[index] != 0xf)
      return false;
   const unsigned count = intr->def.num_components;
   nir_const_value words[4];
   for (unsigned i = 0; i < count; i++)
      words[i].u32 = constants->value[index][i];
   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, nir_build_imm(b, count, 32, words));
   return true;
}

/* Changing a single component early can regroup surrounding floating-point
 * operations. Substitute the physical fetch after NIR has chosen its FMAs. */
static bool native_replace_fixed_fetch(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct pvr_native_vertex_constants *constants = data;
   if (intr->intrinsic != nir_intrinsic_load_input || intr->def.bit_size != 32 ||
       !nir_src_is_const(intr->src[0]) || nir_src_as_uint(intr->src[0]) != 0)
      return false;
   unsigned index = nir_intrinsic_io_semantics(intr).location - VERT_ATTRIB_GENERIC0;
   unsigned count = intr->def.num_components, first = nir_intrinsic_component(intr);
   if (index >= PVR_NATIVE_VERTEX_STREAMS || first + count > 4 ||
       !(constants->mask & BITFIELD_BIT(index)) || constants->components[index] == 0xf)
      return false;
   unsigned fixed = (constants->components[index] >> first) & BITFIELD_MASK(count);
   if (!fixed)
      return false;
   if (fixed == BITFIELD_MASK(count)) {
      nir_const_value words[4];
      for (unsigned i = 0; i < count; i++)
         words[i].u32 = constants->value[index][first + i];
      b->cursor = nir_before_instr(&intr->instr);
      nir_def_replace(&intr->def, nir_build_imm(b, count, 32, words));
   } else {
      /* Keep the original load for the components that depend on the vertex.
       * Its new channel reads precede the replacement vector. */
      b->cursor = nir_after_instr(&intr->instr);
      nir_def *channels[4];
      for (unsigned i = 0; i < count; i++)
         channels[i] = fixed & BITFIELD_BIT(i) ? nir_imm_int(b, constants->value[index][first + i])
                                               : nir_channel(b, &intr->def, i);
      nir_def_rewrite_uses_after(&intr->def, nir_vec(b, channels, count));
   }
   return true;
}

nir_shader *pvr_native_inline_vertex_inputs(const nir_shader *vertex,
                                           const struct pvr_native_vertex_constants *constants)
{
   nir_shader *clone = nir_shader_clone(NULL, vertex);
   if (clone)
      nir_shader_intrinsics_pass(clone, native_inline_vertex_input,
                                 nir_metadata_control_flow, (void *)constants);
   return clone;
}

static bool lower_unwritten_legacy_input(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_deref)
      return false;
   nir_variable *var = nir_intrinsic_get_var(intr, 0);
   if (!var || var->data.mode != nir_var_shader_in || var->data.location >= VARYING_SLOT_VAR0)
      return false;
   unsigned count = glsl_count_attribute_slots(var->type, false);
   uint64_t slots = BITFIELD64_RANGE(var->data.location, count);
   if (slots & ~*(const uint64_t *)data)
      return false;

   /* A built-in varying that the vertex shader does not write is undefined. */
   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, nir_imm_zero(b, intr->num_components, intr->def.bit_size));
   return true;
}

static bool setup_io(nir_shader *vs, nir_shader *raster, nir_shader *fs,
                     pco_data *vertex, pco_data *output, pco_data *fragment)
{
   const uint64_t interpolated = VARYING_BITS_COLOR | VARYING_BIT_FOGC | VARYING_BITS_TEX_ANY |
                                 BITFIELD64_RANGE(VARYING_SLOT_VAR0, MAX_VARYING) |
                                 (raster != vs ? VARYING_BIT_PRIMITIVE_ID | VARYING_BIT_LAYER : 0);
   BITSET_DECLARE(fragment_system_values, SYSTEM_VALUE_MAX);
   memcpy(fragment_system_values, fs->info.system_values_read, sizeof(fragment_system_values));
   BITSET_CLEAR(fragment_system_values, SYSTEM_VALUE_BARYCENTRIC_PERSP_PIXEL);
   BITSET_CLEAR(fragment_system_values, SYSTEM_VALUE_BARYCENTRIC_LINEAR_PIXEL);
   BITSET_CLEAR(fragment_system_values, SYSTEM_VALUE_BARYCENTRIC_PERSP_SAMPLE);
   BITSET_CLEAR(fragment_system_values, SYSTEM_VALUE_BARYCENTRIC_LINEAR_SAMPLE);
   BITSET_CLEAR(fragment_system_values, SYSTEM_VALUE_BARYCENTRIC_PERSP_CENTROID);
   BITSET_CLEAR(fragment_system_values, SYSTEM_VALUE_BARYCENTRIC_LINEAR_CENTROID);
   BITSET_CLEAR(fragment_system_values, SYSTEM_VALUE_FRONT_FACE);
   BITSET_CLEAR(fragment_system_values, SYSTEM_VALUE_SAMPLE_ID);
   BITSET_CLEAR(fragment_system_values, SYSTEM_VALUE_SAMPLE_POS);
   BITSET_CLEAR(fragment_system_values, SYSTEM_VALUE_SAMPLE_MASK_IN);
   const uint64_t clip_outputs = VARYING_BIT_CLIP_DIST0 | VARYING_BIT_CLIP_DIST1;
   if (raster->info.clip_distance_array_size > 8 || raster->info.cull_distance_array_size)
      return false;
   BITSET_DECLARE(vertex_system_values, SYSTEM_VALUE_MAX);
   memcpy(vertex_system_values, vs->info.system_values_read, sizeof(vertex_system_values));
   BITSET_CLEAR(vertex_system_values, SYSTEM_VALUE_VERTEX_ID);
   BITSET_CLEAR(vertex_system_values, SYSTEM_VALUE_INSTANCE_ID);
   /* Color-masked draws still run the fragment shader for depth and discard. */
   if (!BITSET_IS_EMPTY(vertex_system_values) || !BITSET_IS_EMPTY(fragment_system_values) ||
       (fs->info.outputs_written & ~BITFIELD64_RANGE(FRAG_RESULT_DATA0, PVR_NATIVE_COLOR_ATTACHMENTS)) ||
       raster->info.outputs_written & ~(VARYING_BIT_POS | VARYING_BIT_PSIZ | clip_outputs | interpolated) ||
       fs->info.inputs_read & ~(VARYING_BIT_POS | VARYING_BIT_PNTC | interpolated))
      return false;

   nir_foreach_shader_in_variable(var, vs) {
      unsigned location = var->data.location;
      if (location >= VERT_ATTRIB_MAX || vertex->vs.attrib_formats[location] == PIPE_FORMAT_NONE)
         return false;
   }
   /* DDMAD writes every bound element in Gallium slot order. Reserve
    * its full format width even when NIR drops unused input components.
    */
   for (unsigned location = 0; location < VERT_ATTRIB_MAX; location++) {
      enum pipe_format format = vertex->vs.attrib_formats[location];
      if (format != PIPE_FORMAT_NONE)
         reserve(&vertex->vs.attribs[location], &vertex->common.vtxins,
                 util_format_get_blocksize(format) / sizeof(uint32_t));
   }
   if (BITSET_TEST(vs->info.system_values_read, SYSTEM_VALUE_VERTEX_ID))
      reserve(&vertex->common.sys_vals[SYSTEM_VALUE_VERTEX_ID], &vertex->common.vtxins, 1);
   if (BITSET_TEST(vs->info.system_values_read, SYSTEM_VALUE_INSTANCE_ID))
      reserve(&vertex->common.sys_vals[SYSTEM_VALUE_INSTANCE_ID], &vertex->common.vtxins, 1);
   if (slot_size(raster, nir_var_shader_out, VARYING_SLOT_POS) != 4)
      return false;
   reserve(&output->vs.varyings[VARYING_SLOT_POS], &output->vs.vtxouts, 4);

   unsigned position_coeffs = (unsigned)fragment->fs.uses.z + fragment->fs.uses.w;
   reserve(&fragment->fs.varyings[VARYING_SLOT_POS], &fragment->common.coeffs,
           position_coeffs * ROGUE_USC_COEFFICIENT_SET_SIZE);
   unsigned point_coords = slot_size(fs, nir_var_shader_in, VARYING_SLOT_PNTC);
   if (point_coords) {
      if (point_coords != 2)
         return false;
      reserve(&fragment->fs.varyings[VARYING_SLOT_PNTC], &fragment->common.coeffs,
              2 * ROGUE_USC_COEFFICIENT_SET_SIZE);
      fragment->fs.uses.pntc = true;
   }
   /* The linked consumer determines the mode, including convergent
    * inputs that NIR promotes to flat after linking GLSL varyings.
    */
   const uint64_t slots = (raster->info.outputs_written | fs->info.inputs_read) & interpolated;
   u_foreach_bit64(slot, slots) {
      nir_variable *out = nir_find_variable_with_location(raster, nir_var_shader_out, slot);
      nir_variable *in = nir_find_variable_with_location(fs, nir_var_shader_in, slot);
      if (in && (!out || slot_size(raster, nir_var_shader_out, slot) < slot_size(fs, nir_var_shader_in, slot)))
         return false;
      if (out) {
         enum glsl_interp_mode mode = in ? in->data.interpolation : out->data.interpolation;
         out->data.interpolation = mode == INTERP_MODE_NONE ? INTERP_MODE_SMOOTH : mode;
      }
   }
   for (enum glsl_interp_mode mode = INTERP_MODE_SMOOTH; mode <= INTERP_MODE_NOPERSPECTIVE; ++mode) {
      u_foreach_bit64(slot, slots) {
         nir_variable *out = nir_find_variable_with_location(raster, nir_var_shader_out, slot);
         if (!out || out->data.interpolation != mode)
            continue;
         unsigned components = slot_size(raster, nir_var_shader_out, slot);
         reserve(&output->vs.varyings[slot], &output->vs.vtxouts, components);
         reserve(&fragment->fs.varyings[slot], &fragment->common.coeffs,
                 components * ROGUE_USC_COEFFICIENT_SET_SIZE);
         if (mode == INTERP_MODE_SMOOTH)
            output->vs.f32_smooth += components;
         else if (mode == INTERP_MODE_FLAT)
            output->vs.f32_flat += components;
         else
            output->vs.f32_npc += components;
      }
   }
   unsigned point_size = slot_size(raster, nir_var_shader_out, VARYING_SLOT_PSIZ);
   if (point_size > 1)
      return false;
   reserve(&output->vs.varyings[VARYING_SLOT_PSIZ], &output->vs.vtxouts, point_size);
   for (unsigned i = 0; i < 2; i++) {
      const unsigned slot = VARYING_SLOT_CLIP_DIST0 + i;
      const unsigned components = CLAMP((int)raster->info.clip_distance_array_size - (int)i * 4, 0, 4);
      if (components)
         reserve(&output->vs.varyings[slot], &output->vs.vtxouts, components);
   }
   return true;
}

static void native_finish_graphics_stage(pco_shader *compiled, void *owner)
{
   /* Descriptor arrays are allocated under the lowered NIR. Keep only
    * the metadata that the binary references after the compile scratch
    * context and all of its cloned shaders are released. */
   pco_data *data = pco_shader_data(compiled);
   for (unsigned i = 0; i < ARRAY_SIZE(data->common.desc_sets); i++) {
      if (data->common.desc_sets[i].bindings)
         ralloc_steal(compiled, data->common.desc_sets[i].bindings);
   }
   pco_discard_encoded_ir(compiled);
   ralloc_steal(owner, compiled);
}

static pco_shader *encode_internal_fragment(pco_ctx *ctx, nir_shader *nir, pco_data *data)
{
   pco_preprocess_nir(ctx, nir);
   pco_lower_nir(ctx, nir, data);
   pco_postprocess_nir(ctx, nir, data);
   pco_shader *shader = pco_compile_shader(ctx, nir, data, NULL);
   if (shader)
      ralloc_steal(shader, nir);
   else
      ralloc_free(nir);
   return shader;
}

static nir_def *native_volume_coords(nir_builder *b, nir_def *coords, unsigned base)
{
   nir_def *state = nir_load_preamble(b, 3, 32, .base = base);
   return nir_vec3(b, nir_fmul(b, nir_channel(b, coords, 0), nir_channel(b, state, 0)),
                    nir_fmul(b, nir_channel(b, coords, 1), nir_channel(b, state, 1)),
                    nir_channel(b, state, 2));
}

/* Match the 8-bit fractional coordinate and final half-up rounding of the
 * mapped RGBA8 reducer. In a mip chain each source extent is either twice
 * the destination, twice plus one, or a clamped single texel. */
static nir_def *native_fixed_mip_sample(nir_builder *b, pco_smp_params sample)
{
   nir_def *source = nir_load_preamble(b, 2, 32, .base = PVR_NATIVE_TEXTURE_STATE_DWORDS);
   nir_def *dest = nir_load_preamble(b, 2, 32, .base = PVR_NATIVE_TEXTURE_STATE_DWORDS + 2);
   nir_def *pixel = nir_f2u32(b, sample.coords);
   nir_def *odd = nir_imul(b, nir_iand_imm(b, source, 1),
                          nir_iadd_imm(b, nir_ishl_imm(b, pixel, 1), 1));
   nir_def *delta = nir_udiv(b, nir_iadd(b, nir_ishl_imm(b, odd, 7),
                                        nir_ushr_imm(b, dest, 1)), dest);
   nir_def *fixed = nir_iadd(b, nir_iadd_imm(b, nir_ishl_imm(b, pixel, 9), 128), delta);
   fixed = nir_bcsel(b, nir_ieq_imm(b, source, 1), nir_imm_ivec2(b, 0, 0), fixed);
   nir_def *corner = nir_ushr_imm(b, fixed, 8);
   nir_def *fraction = nir_iand_imm(b, fixed, 255);
   nir_def *weight[2] = { nir_isub(b, nir_imm_ivec2(b, 256, 256), fraction), fraction };
   nir_def *sum = nir_imm_ivec4(b, 32768, 32768, 32768, 32768);
   for (unsigned y = 0; y < 2; y++) {
      for (unsigned x = 0; x < 2; x++) {
         nir_def *xy = nir_iadd(b, corner, nir_imm_ivec2(b, x, y));
         sample.coords = nir_fadd_imm(b, nir_u2f32(b, xy), 0.5f);
         nir_def *rgba = &pco_emit_nir_smp(b, &sample)->def;
         nir_def *bytes = nir_f2u32(b, nir_fadd_imm(b, nir_fmul_imm(b, rgba, 255.0f), 0.5f));
         nir_def *w = nir_imul(b, nir_channel(b, weight[x], 0), nir_channel(b, weight[y], 1));
         sum = nir_iadd(b, sum, nir_imul(b, bytes, w));
      }
   }
   return nir_fmul_imm(b, nir_u2f32(b, nir_ushr_imm(b, sum, 16)), 1.0f / 255.0f);
}

static pco_shader *native_compile_color_read(pco_ctx *ctx, enum pipe_format format,
                                             unsigned coord_words, bool volume, unsigned samples,
                                             bool per_sample, bool fixed_mip)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, pco_nir_options(),
                                                  "PowerVR color attachment load");
   nir_variable *pos = nir_get_variable_with_location(b.shader, nir_var_shader_in,
                                                      VARYING_SLOT_POS, glsl_vec4_type());
   pos->data.interpolation = INTERP_MODE_NOPERSPECTIVE;
   nir_alu_type type = util_format_is_pure_uint(format) ? nir_type_uint32 :
                       util_format_is_pure_sint(format) ? nir_type_int32 : nir_type_float32;
   nir_create_variable_with_location(b.shader, nir_var_shader_out, FRAG_RESULT_DATA0,
                                     glsl_vector_type(nir_get_glsl_base_type_for_nir_type(type), 4));
   nir_def *coords = nir_channels(&b, nir_load_var(&b, pos), 3);
   if (volume) {
      coords = native_volume_coords(&b, coords, PVR_NATIVE_TEXTURE_STATE_DWORDS);
   } else if (coord_words == 1) {
      nir_def *origin = nir_load_preamble(&b, 1, 32, .base = PVR_NATIVE_TEXTURE_STATE_DWORDS);
      coords = nir_vec2(&b, nir_channel(&b, coords, 0), nir_fsub(&b, origin, nir_channel(&b, coords, 1)));
   } else if (coord_words && !fixed_mip) {
      coords = nir_fmul(&b, coords, nir_load_preamble(&b, 2, 32, .base = PVR_NATIVE_TEXTURE_STATE_DWORDS));
   }
   if (coord_words == 4 && !fixed_mip)
      coords = nir_fadd(&b, coords, nir_load_preamble(&b, 2, 32, .base = PVR_NATIVE_TEXTURE_STATE_DWORDS + 2));
   pco_smp_params params = {
      .tex_state = nir_load_preamble(&b, 4, 32, .base = 0),
      .smp_state = nir_load_preamble(&b, 4, 32, .base = 4),
      .dest_type = type,
      .nncoords = !volume,
      .coords = coords,
      .sampler_dim = volume ? GLSL_SAMPLER_DIM_3D : GLSL_SAMPLER_DIM_2D,
   };
   nir_def *color;
   if (fixed_mip) {
      color = native_fixed_mip_sample(&b, params);
   } else if (samples > 1) {
      params.int_mode = true;
      params.nncoords = false;
      params.coords = nir_f2i32(&b, coords);
      params.ms_index = per_sample ? nir_load_sample_id(&b) : nir_imm_int(&b, 0);
      color = &pco_emit_nir_smp(&b, &params)->def;
      if (!per_sample && type == nir_type_float32) {
         for (unsigned i = 1; i < samples; i++) {
            params.ms_index = nir_imm_int(&b, i);
            color = nir_fadd(&b, color, &pco_emit_nir_smp(&b, &params)->def);
         }
         color = nir_fmul_imm(&b, color, 1.0f / samples);
      }
   } else {
      color = &pco_emit_nir_smp(&b, &params)->def;
   }
   nir_store_output(&b, color, nir_imm_int(&b, 0),
                    .src_type = type, .write_mask = 0xf,
                    .io_semantics.location = FRAG_RESULT_DATA0, .io_semantics.num_slots = 1);
   nir_jump(&b, nir_jump_return);

   pco_data data = {0};
   data.common.shareds = PVR_NATIVE_TEXTURE_STATE_DWORDS + coord_words;
   data.fs.rasterization_samples = per_sample ? samples : 1;
   data.fs.static_state.sample_mask_known = true;
   data.fs.static_state.sample_mask = UINT16_MAX;
   data.fs.output_formats[FRAG_RESULT_DATA0] = format;
   data.fs.outputs[FRAG_RESULT_DATA0] = (pco_range){.count = pvr_native_color_dwords(format)};
   return encode_internal_fragment(ctx, b.shader, &data);
}

pco_shader *pvr_native_compile_color_load(pco_ctx *ctx, enum pipe_format format, bool volume)
{
   return native_compile_color_read(ctx, format, volume ? 3 : 0, volume, 1, false, false);
}

pco_shader *pvr_native_compile_color_scale(pco_ctx *ctx, bool fixed_mip)
{
   return native_compile_color_read(ctx, PIPE_FORMAT_R8G8B8A8_UNORM, fixed_mip ? 4 : 2,
                                    false, 1, false, fixed_mip);
}

pco_shader *pvr_native_compile_color_copy(pco_ctx *ctx, enum pvr_native_copy_coords coords)
{
   const unsigned words = coords == PVR_COPY_DIRECT ? 0 : coords == PVR_COPY_FLIP_Y ? 1 : 4;
   return native_compile_color_read(ctx, PIPE_FORMAT_R8G8B8A8_UNORM, words, false, 1, false, false);
}

pco_shader *pvr_native_compile_color_resolve(pco_ctx *ctx, enum pipe_format format, unsigned samples)
{
   return native_compile_color_read(ctx, format, 4, false, samples, false, false);
}

pco_shader *pvr_native_compile_color_ms_load(pco_ctx *ctx, enum pipe_format format, unsigned samples)
{
   return native_compile_color_read(ctx, format, 0, false, samples, true, false);
}

static void
native_fragment_output(pco_fs_data *data, const struct pvr_native_color_layout *layout, unsigned slot)
{
   unsigned location = FRAG_RESULT_DATA0 + slot;
   enum pipe_format format = layout->formats[slot];
   bool spilled = layout->tile_mask & BITFIELD_BIT(slot);
   data->output_formats[location] = format;
   data->outputs[location] = (pco_range){
      .start = spilled ? util_bitcount(layout->tile_mask & BITFIELD_MASK(slot)) : layout->offsets[slot],
      .count = pvr_native_color_dwords(format),
   };
   if (spilled) {
      data->output_tile_buffers |= BITFIELD_BIT(slot);
      data->num_tile_buffers = layout->tile_count;
   }
}

static void
native_fragment_tiles(pco_data *data)
{
   if (!data->fs.num_tile_buffers)
      return;
   data->common.shareds = ALIGN_POT(data->common.shareds, 2);
   reserve(&data->fs.tile_buffers, &data->common.shareds, 2 * data->fs.num_tile_buffers);
   data->fs.tile_buffers.stride = 2;
}

pco_shader *pvr_native_compile_mrt_load(pco_ctx *ctx, const struct pvr_native_color_layout *layout,
                                        unsigned volume_mask)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, pco_nir_options(),
                                                  "PowerVR color attachment loads");
   nir_variable *pos = nir_get_variable_with_location(b.shader, nir_var_shader_in,
                                                      VARYING_SLOT_POS, glsl_vec4_type());
   pos->data.interpolation = INTERP_MODE_NOPERSPECTIVE;
   nir_def *screen = nir_channels(&b, nir_load_var(&b, pos), 3);
   pco_data data = {0};
   data.fs.rasterization_samples = MAX2(layout->samples, 1);
   data.fs.static_state.sample_mask_known = true;
   data.fs.static_state.sample_mask = UINT16_MAX;
   for (unsigned i = 0; i < PVR_NATIVE_COLOR_ATTACHMENTS; i++) {
      enum pipe_format format = layout->formats[i];
      if (format == PIPE_FORMAT_NONE)
         continue;
      unsigned location = FRAG_RESULT_DATA0 + i;
      nir_alu_type type = util_format_is_pure_uint(format) ? nir_type_uint32 :
                          util_format_is_pure_sint(format) ? nir_type_int32 : nir_type_float32;
      nir_create_variable_with_location(b.shader, nir_var_shader_out, location,
                                        glsl_vector_type(nir_get_glsl_base_type_for_nir_type(type), 4));
      unsigned base = i * PVR_NATIVE_MRT_BACKGROUND_STRIDE;
      bool volume = volume_mask & BITFIELD_BIT(i);
      pco_smp_params params = {
         .tex_state = nir_load_preamble(&b, 4, 32, .base = base),
         .smp_state = nir_load_preamble(&b, 4, 32, .base = base + 4),
         .dest_type = type,
         .nncoords = !volume,
         .coords = volume ? native_volume_coords(&b, screen, base + PVR_NATIVE_TEXTURE_STATE_DWORDS) : screen,
         .sampler_dim = volume ? GLSL_SAMPLER_DIM_3D : GLSL_SAMPLER_DIM_2D,
      };
      if (layout->samples > 1) {
         params.int_mode = true;
         params.nncoords = false;
         params.coords = nir_f2i32(&b, params.coords);
         params.ms_index = nir_load_sample_id(&b);
      }
      nir_def *color = &pco_emit_nir_smp(&b, &params)->def;
      nir_store_output(&b, color, nir_imm_int(&b, 0),
                       .src_type = type, .write_mask = 0xf,
                       .io_semantics.location = location, .io_semantics.num_slots = 1);
      data.common.shareds = base + (volume ? PVR_NATIVE_BACKGROUND_DWORDS : PVR_NATIVE_TEXTURE_STATE_DWORDS);
      native_fragment_output(&data.fs, layout, i);
   }
   native_fragment_tiles(&data);
   nir_jump(&b, nir_jump_return);
   return encode_internal_fragment(ctx, b.shader, &data);
}

pco_shader *pvr_native_compile_mrt_eot(pco_ctx *ctx, const struct pvr_device_info *info,
                                        unsigned attachment_count, unsigned spill_count,
                                        const uint64_t *tile_addresses)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, pco_nir_options(),
                                                  "PowerVR multi-attachment end of tile");
   for (unsigned i = 0; i < attachment_count; i++) {
      if (i)
         nir_wop_pco(&b);

      if (i >= attachment_count - spill_count) {
         uint64_t address = tile_addresses[i - (attachment_count - spill_count)];
         unsigned dwords = PVR_GET_FEATURE_VALUE(info, tile_size_x, 0) *
                           PVR_GET_FEATURE_VALUE(info, tile_size_y, 0) *
                           PVR_NATIVE_COLOR_OUTPUT_DWORDS / rogue_num_uscs_per_tile(info);
         unsigned scale = rogue_usc_indexed_pixel_output_index_scale(info);
         for (unsigned start = 0; start < dwords; start += 1024) {
            uint64_t source = address + start * sizeof(uint32_t);
            nir_flush_tile_buffer_pco(&b, nir_imm_int(&b, source), nir_imm_int(&b, source >> 32),
                                       .base = start / scale, .range = MIN2(dwords - start, 1024));
         }
      }

      nir_intrinsic_instr *emit = nir_emitpix_pco(&b, nir_imm_int(&b, pvr_native_eot_marker(i, 0)),
                                                  nir_imm_int(&b, pvr_native_eot_marker(i, 1)));
      nir_intrinsic_set_freep(emit, i + 1 == attachment_count);
   }
   nir_jump(&b, nir_jump_return);
   pco_data data = {.fs.uses.olchk_skip = true};
   return encode_internal_fragment(ctx, b.shader, &data);
}

static void dump_failed_pair(nir_shader *vs, nir_shader *fs, unsigned constants, const char *step)
{
   if (!debug_get_bool_option("PVR_NATIVE_DUMP_NIR", false))
      return;
   fprintf(stderr, "PowerVR native compile rejected: %s, %u constant dwords\n", step, constants);
   nir_print_shader(vs, stderr);
   nir_print_shader(fs, stderr);
}

/* A bias cannot change either the level or the filter of these samplers. */
static bool native_fold_texture_bias(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;

   nir_tex_instr *tex = nir_instr_as_tex(instr);
   const uint32_t mask = *(const uint32_t *)data;
   if (tex->op != nir_texop_txb || tex->sampler_dim != GLSL_SAMPLER_DIM_2D ||
       tex->is_shadow || tex->is_array || tex->num_srcs != 2 ||
       tex->sampler_index != tex->texture_index ||
       tex->sampler_index >= PVR_NATIVE_SAMPLERS ||
       !(mask & BITFIELD_BIT(tex->sampler_index)))
      return false;

   const int bias = nir_tex_instr_src_index(tex, nir_tex_src_bias);
   if (bias < 0 || nir_tex_instr_src_index(tex, nir_tex_src_coord) < 0)
      return false;

   b->cursor = nir_before_instr(instr);
   tex->op = nir_texop_txl;
   tex->src[bias].src_type = nir_tex_src_lod;
   nir_src_rewrite(&tex->src[bias].src, nir_imm_float(b, 0.0f));
   return true;
}

/* A proven scalar view replicates the same normalized sample into RGB.
 * Keeping one SSA value lets instruction selection request fewer TPU result
 * words. Alpha retains the independent swizzle selected by the API. */
static bool native_fold_scalar_sample(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   if ((tex->op != nir_texop_tex && tex->op != nir_texop_txb && tex->op != nir_texop_txl) ||
       tex->is_shadow || tex->texture_index >= PVR_NATIVE_SAMPLERS ||
       tex->texture_index != tex->sampler_index ||
       !(*(const uint32_t *)data & BITFIELD_BIT(tex->texture_index)) ||
       tex->dest_type != nir_type_float32 || tex->def.num_components != 4)
      return false;
   for (unsigned i = 0; i < tex->num_srcs; i++)
      if (tex->src[i].src_type != nir_tex_src_coord && tex->src[i].src_type != nir_tex_src_lod &&
          tex->src[i].src_type != nir_tex_src_bias)
         return false;
   b->cursor = nir_after_instr(instr);
   nir_def *r = nir_channel(b, &tex->def, 0);
   nir_def *rgba = nir_vec4(b, r, r, r, nir_channel(b, &tex->def, 3));
   nir_def_rewrite_uses_after(&tex->def, rgba);
   return true;
}

static bool native_fold_sample_alpha(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   if ((tex->op != nir_texop_tex && tex->op != nir_texop_txb) ||
       tex->is_shadow || tex->texture_index || tex->sampler_index ||
       tex->dest_type != nir_type_float32 || tex->def.num_components != 4 || tex->def.bit_size != 32)
      return false;
   for (unsigned i = 0; i < tex->num_srcs; ++i) {
      if (tex->src[i].src_type != nir_tex_src_coord && tex->src[i].src_type != nir_tex_src_bias)
         return false;
   }

   b->cursor = nir_after_instr(instr);
   nir_def *rgba = nir_vec4(b, nir_channel(b, &tex->def, 0), nir_channel(b, &tex->def, 1),
                            nir_channel(b, &tex->def, 2), nir_imm_float(b, *(const int *)data));
   nir_def_rewrite_uses_after(&tex->def, rgba);
   return true;
}

static bool native_copy_xfb_position(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_deref)
      return false;
   const nir_variable *var = nir_intrinsic_get_var(intr, 0);
   if (!var || var->data.mode != nir_var_shader_out || var->data.location != VARYING_SLOT_POS)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_store_var(b, data, intr->src[1].ssa, nir_intrinsic_write_mask(intr));
   return true;
}

static bool native_xfb_position(nir_shader *vs)
{
   nir_xfb_info *xfb = vs->xfb_info;
   if (!xfb)
      return true;
   unsigned slot = 0;
   for (unsigned i = 0; i < xfb->output_count; i++) {
      if (xfb->outputs[i].location != VARYING_SLOT_POS)
         continue;
      if (!slot) {
         unsigned free = ffsll(~vs->info.outputs_written & BITFIELD64_RANGE(VARYING_SLOT_VAR0, MAX_VARYING));
         if (!free)
            return false;
         slot = free - 1;
      }
      xfb->outputs[i].location = slot;
   }
   if (slot) {
      nir_variable *out = nir_create_variable_with_location(vs, nir_var_shader_out, slot, glsl_vec4_type());
      out->data.interpolation = INTERP_MODE_FLAT;
      out->data.is_xfb = true;
      out->data.is_xfb_only = true;
      out->data.always_active_io = true;
      vs->info.outputs_written |= BITFIELD64_BIT(slot);
      nir_shader_intrinsics_pass(vs, native_copy_xfb_position, nir_metadata_control_flow, out);
   }
   return true;
}

static bool native_color_output_base(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if ((intr->intrinsic != nir_intrinsic_store_output && intr->intrinsic != nir_intrinsic_load_output) ||
       nir_intrinsic_io_semantics(intr).location < FRAG_RESULT_DATA0 || !nir_intrinsic_base(intr))
      return false;
   nir_intrinsic_set_base(intr, 0);
   return true;
}

/* Legacy GL and GLES use the magnification filter through lambda = 0.5 for a
 * linear mag filter paired with nearest sampling within the mip levels.
 * Rogue's explicit LOD crosses over at zero.
 */
static bool lower_explicit_lod_crossover(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   if (tex->op != nir_texop_txl || tex->sampler_index >= PVR_NATIVE_SAMPLERS ||
       !(BITFIELD_BIT(tex->sampler_index) & *(const uint32_t *)data))
      return false;
   int idx = nir_tex_instr_src_index(tex, nir_tex_src_lod);
   nir_def *lod = tex->src[idx].src.ssa;
   b->cursor = nir_before_instr(instr);
   nir_def *zero = nir_imm_float(b, 0.0f);
   nir_def *magnified = nir_fge(b, nir_imm_float(b, 0.5f), lod);
   nir_src_rewrite(&tex->src[idx].src, nir_bcsel(b, magnified, nir_fmin(b, lod, zero), lod));
   return true;
}

void pvr_native_lower_explicit_lod_crossover(nir_shader *shader, uint32_t samplers)
{
   if (samplers)
      NIR_PASS(_, shader, nir_shader_instructions_pass, lower_explicit_lod_crossover,
               nir_metadata_control_flow, &samplers);
}

/* Biased trilinear samples need a longer sequence in the compiler. Its
 * runtime test for a bias is redundant when the draw state rules one out. */
static bool mark_zero_lod_bias(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   if ((tex->op != nir_texop_txb && tex->op != nir_texop_txl) || tex->backend_flags ||
       tex->texture_index != tex->sampler_index || tex->sampler_index >= PVR_NATIVE_SAMPLERS ||
       nir_tex_instr_src_index(tex, nir_tex_src_sampler_offset) >= 0 ||
       nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle) >= 0 ||
       (BITFIELD_BIT(tex->sampler_index) & *(const uint32_t *)data))
      return false;
   tex->backend_flags = PCO_TEX_ZERO_LOD_BIAS;
   return true;
}

static void native_mark_zero_lod_bias(nir_shader *shader, uint32_t biased)
{
   NIR_PASS(_, shader, nir_shader_instructions_pass, mark_zero_lod_bias,
            nir_metadata_all, &biased);
}

static void native_lower_polygon_stipple(nir_shader *fragment,
                                         const struct pipe_poly_stipple *stipple)
{
   nir_builder b = nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(fragment)));
   const uint32_t *pattern = stipple->stipple;
   const unsigned size = ARRAY_SIZE(stipple->stipple);
   nir_def *pixel = nir_f2u32(&b, nir_trim_vector(&b, nir_load_frag_coord(&b), 2));
   nir_def *y = nir_channel(&b, pixel, 1);
   nir_def *rows[32];
   for (unsigned i = 0; i < size; i++)
      rows[i] = nir_imm_int(&b, pattern[i]);
   /* Select one of the 32 constant rows with the low five bits of Y. */
   for (unsigned bit = 1, count = size; count > 1; bit <<= 1, count >>= 1) {
      nir_def *odd = nir_ine_imm(&b, nir_iand_imm(&b, y, bit), 0);
      for (unsigned i = 0; i < count / 2; i++)
         rows[i] = nir_bcsel(&b, odd, rows[i * 2 + 1], rows[i * 2]);
   }
   /* Gallium's row has the leftmost fragment in the most significant bit. */
   nir_def *x = nir_iand_imm(&b, nir_channel(&b, pixel, 0), 31);
   nir_def *shift = nir_ixor(&b, x, nir_imm_int(&b, 31));
   nir_def *visible = nir_iand_imm(&b, nir_ushr(&b, rows[0], shift), 1);
   nir_discard_if(&b, nir_ieq_imm(&b, visible, 0));
   fragment->info.fs.uses_discard = true;
}

enum {
   native_compute_buffer_bindings = PVR_NATIVE_UBO_COUNT + 1 + PVR_NATIVE_SSBO_COUNT,
   native_compute_bindings = native_compute_buffer_bindings + PVR_NATIVE_IMAGES,
};

struct native_compute_bindings {
   pco_data *data;
   pco_binding_data *bindings;
   struct pvr_native_compute_resources *resources;
   nir_variable *images[PVR_NATIVE_IMAGES];
   bool valid;
};

/* Only shaders which select a UBO at run time need a dense table. All UBO
 * references in that shader must address the same descriptor locations.
 */
static void
native_prepare_indexed_ubos(nir_shader *nir, struct native_compute_bindings *state)
{
   nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if ((intr->intrinsic != nir_intrinsic_load_ubo &&
              intr->intrinsic != nir_intrinsic_get_ubo_size) ||
             nir_src_is_const(intr->src[0]))
            continue;

         unsigned count = ARRAY_SIZE(state->resources->ubo);
         pco_binding_data *desc = &state->bindings[0];
         /* Dispatch zeroes the final descriptor, including its byte count. */
         reserve(&desc->range, &state->data->common.shareds, 4 * (count + 1));
         desc->range.stride = 4;
         desc->used = true;
         desc->descriptor_count = count + 1;
         for (unsigned i = 0; i < count; i++)
            state->resources->ubo[i] = desc->range.start + 4 * i;
         return;
      }
   }
}

static bool
native_lower_compute_buffer(nir_builder *b, nir_intrinsic_instr *intr, void *arg)
{
   struct native_compute_bindings *state = arg;
   bool ubo = false;
   unsigned source = 0;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_ubo:
   case nir_intrinsic_get_ubo_size:
      ubo = true;
      break;
   case nir_intrinsic_store_ssbo:
      source = 1;
      FALLTHROUGH;
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_get_ssbo_size:
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
      break;
   default:
      return false;
   }

   if (ubo && state->bindings[0].descriptor_count > 1) {
      b->cursor = nir_before_instr(&intr->instr);
      nir_def *elem = nir_umin_imm(b, intr->src[source].ssa,
                                   ARRAY_SIZE(state->resources->ubo));
      nir_src_rewrite(&intr->src[source], nir_vec2(b, nir_imm_int(b, 0), elem));
      return true;
   }

   if (!nir_src_is_const(intr->src[source])) {
      state->valid = false;
      return false;
   }
   unsigned index = nir_src_as_uint(intr->src[source]);
   if (index >= (ubo ? PVR_NATIVE_UBO_COUNT + 1 : PVR_NATIVE_SSBO_COUNT)) {
      state->valid = false;
      return false;
   }
   unsigned binding = ubo ? index : index + PVR_NATIVE_UBO_COUNT + 1;
   pco_binding_data *desc = &state->bindings[binding];
   if (!desc->used) {
      reserve(&desc->range, &state->data->common.shareds, 4);
      desc->range.stride = 4;
      desc->used = true;
      desc->descriptor_count = 1;
      (ubo ? state->resources->ubo : state->resources->ssbo)[index] = desc->range.start;
   }

   b->cursor = nir_before_instr(&intr->instr);
   /* pco_pack_desc(set=0, binding), array element zero. */
   nir_src_rewrite(&intr->src[source], nir_imm_ivec2(b, binding << 16, 0));
   return true;
}

static bool
native_lower_storage_image(nir_builder *b, nir_intrinsic_instr *intr, void *arg)
{
   struct native_compute_bindings *state = arg;
   nir_intrinsic_op op;
   switch (intr->intrinsic) {
   case nir_intrinsic_image_load:
   case nir_intrinsic_image_deref_load:
      op = nir_intrinsic_image_deref_load;
      break;
   case nir_intrinsic_image_store:
   case nir_intrinsic_image_deref_store:
      op = nir_intrinsic_image_deref_store;
      break;
   case nir_intrinsic_image_atomic:
   case nir_intrinsic_image_deref_atomic:
      op = nir_intrinsic_image_deref_atomic;
      break;
   case nir_intrinsic_image_atomic_swap:
   case nir_intrinsic_image_deref_atomic_swap:
      op = nir_intrinsic_image_deref_atomic_swap;
      break;
   case nir_intrinsic_image_size:
   case nir_intrinsic_image_deref_size:
      op = nir_intrinsic_image_deref_size;
      break;
   default:
      return false;
   }

   unsigned index;
   enum pipe_format format = nir_intrinsic_format(intr);
   enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
   bool array = nir_intrinsic_image_array(intr);
   if (op == intr->intrinsic) {
      nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
      if (!deref) {
         state->valid = false;
         return false;
      }
      const struct glsl_type *type = deref->type;
      unsigned offset = 0, stride = 1;
      while (deref->deref_type == nir_deref_type_array) {
         nir_deref_instr *parent = nir_deref_instr_parent(deref);
         if (!nir_src_is_const(deref->arr.index)) {
            state->valid = false;
            return false;
         }
         unsigned length = glsl_get_length(parent->type);
         offset += MIN2(nir_src_as_uint(deref->arr.index), length - 1) * stride;
         stride *= length;
         deref = parent;
      }
      if (deref->deref_type != nir_deref_type_var) {
         state->valid = false;
         return false;
      }
      index = deref->var->data.binding + offset;
      dim = glsl_get_sampler_dim(type);
      array = glsl_sampler_type_is_array(type);
      if (format == PIPE_FORMAT_NONE)
         format = deref->var->data.image.format;
   } else {
      if (!nir_src_is_const(intr->src[0])) {
         state->valid = false;
         return false;
      }
      index = nir_src_as_uint(intr->src[0]) + nir_intrinsic_range_base(intr);
   }
   if (index >= PVR_NATIVE_IMAGES) {
      state->valid = false;
      return false;
   }
   const bool atomic = op == nir_intrinsic_image_deref_atomic || op == nir_intrinsic_image_deref_atomic_swap;
   if (format == PIPE_FORMAT_NONE && (atomic || dim == GLSL_SAMPLER_DIM_BUF)) {
      nir_foreach_image_variable(var, b->shader) {
         if (var->data.binding == index && var->data.image.format != PIPE_FORMAT_NONE) {
            format = var->data.image.format;
            break;
         }
      }
   }
   if (atomic) {
      if (format == PIPE_FORMAT_R32_FLOAT && nir_intrinsic_atomic_op(intr) == nir_atomic_op_xchg)
         format = PIPE_FORMAT_R32_UINT;
      if (format != PIPE_FORMAT_R32_UINT && format != PIPE_FORMAT_R32_SINT) {
         state->valid = false;
         return false;
      }
   }
   unsigned binding = native_compute_buffer_bindings + index;
   if (dim != GLSL_SAMPLER_DIM_2D && dim != GLSL_SAMPLER_DIM_3D &&
       dim != GLSL_SAMPLER_DIM_CUBE && dim != GLSL_SAMPLER_DIM_BUF) {
      state->valid = false;
      return false;
   }
   if (!state->images[index]) {
      const struct glsl_type *type =
         glsl_image_type(dim, array, GLSL_TYPE_UINT);
      nir_variable *image = nir_variable_create(b->shader, nir_var_image, type, "image");
      image->data.binding = binding;
      image->data.image.format = format;
      state->images[index] = image;
      pco_binding_data *desc = &state->bindings[binding];
      state->data->common.shareds = ALIGN_POT(state->data->common.shareds, 4);
      reserve(&desc->range, &state->data->common.shareds, PVR_NATIVE_IMAGE_DWORDS);
      desc->range.stride = PVR_NATIVE_IMAGE_DWORDS;
      desc->descriptor_count = 1;
      state->resources->image[index] = desc->range.start;
   }

   b->cursor = nir_before_instr(&intr->instr);
   nir_deref_instr *deref = nir_build_deref_var(b, state->images[index]);
   const enum gl_access_qualifier access = nir_intrinsic_access(intr);
   nir_alu_type type = nir_intrinsic_has_src_type(intr) ? nir_intrinsic_src_type(intr) :
                       nir_intrinsic_has_dest_type(intr) ? nir_intrinsic_dest_type(intr) : nir_type_invalid;
   const nir_atomic_op atomic_op = nir_intrinsic_has_atomic_op(intr) ? nir_intrinsic_atomic_op(intr) : 0;
   if (nir_alu_type_get_base_type(type) == nir_type_invalid) {
      type = util_format_is_pure_uint(format) ? nir_type_uint32 :
             util_format_is_pure_sint(format) ? nir_type_int32 : nir_type_float32;
   }
   intr->intrinsic = op;
   memset(intr->const_index, 0, sizeof(intr->const_index));
   nir_src_rewrite(&intr->src[0], &deref->def);
   nir_intrinsic_set_image_dim(intr, dim);
   nir_intrinsic_set_image_array(intr, array);
   nir_intrinsic_set_access(intr, access);
   nir_intrinsic_set_format(intr, format);
   if (nir_intrinsic_has_src_type(intr))
      nir_intrinsic_set_src_type(intr, type);
   if (nir_intrinsic_has_dest_type(intr))
      nir_intrinsic_set_dest_type(intr, type);
   if (nir_intrinsic_has_atomic_op(intr))
      nir_intrinsic_set_atomic_op(intr, atomic_op);
   return true;
}

struct native_graphics_ssbos {
   pco_binding_data *bindings;
   bool valid;
};

static bool
native_lower_graphics_ssbo(nir_builder *b, nir_intrinsic_instr *intr, void *arg)
{
   struct native_graphics_ssbos *state = arg;
   unsigned source;
   switch (intr->intrinsic) {
   case nir_intrinsic_store_ssbo:
      source = 1;
      break;
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_get_ssbo_size:
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
      source = 0;
      break;
   default:
      return false;
   }

   if (!nir_src_is_const(intr->src[source]) ||
       nir_src_as_uint(intr->src[source]) >= PVR_NATIVE_SSBO_COUNT) {
      state->valid = false;
      return false;
   }

   unsigned slot = nir_src_as_uint(intr->src[source]);
   state->bindings[slot].used = true;
   b->cursor = nir_before_instr(&intr->instr);
   nir_src_rewrite(&intr->src[source], nir_imm_ivec2(b, slot << 16, 0));
   return true;
}

static bool native_setup_graphics_resources(nir_shader *shader, pco_data *data,
                                            uint32_t locations[PVR_NATIVE_IMAGES])
{
   bool ssbos = shader->info.num_ssbos != 0;
   bool images = shader->info.num_images != 0;
   if (!ssbos && !images)
      return true;

   unsigned count = images ? native_compute_bindings : PVR_NATIVE_SSBO_COUNT;
   pco_binding_data *bindings = rzalloc_array(shader, pco_binding_data, count);
   if (!bindings)
      return false;
   data->common.desc_sets[0] = (pco_descriptor_set_data){
      .used = true, .bindings = bindings, .binding_count = count,
   };
   nir_opt_constant_folding(shader);

   if (ssbos) {
      unsigned base = align(data->common.shareds, 4);
      for (unsigned i = 0; i < PVR_NATIVE_SSBO_COUNT; i++) {
         bindings[i].range = (pco_range){.start = base + 4 * i, .count = 4, .stride = 4};
         bindings[i].descriptor_count = 1;
      }
      data->common.shareds = base + PVR_NATIVE_SSBO_DWORDS;
      data->common.robust_buffer_access = true;
      struct native_graphics_ssbos state = {.bindings = bindings, .valid = true};
      nir_shader_intrinsics_pass(shader, native_lower_graphics_ssbo, nir_metadata_control_flow, &state);
      if (!state.valid)
         return false;
   }

   if (images) {
      struct pvr_native_compute_resources resources;
      memset(resources.image, 0xff, sizeof(resources.image));
      struct native_compute_bindings state = {
         .data = data, .bindings = bindings, .resources = &resources, .valid = true,
      };
      nir_shader_intrinsics_pass(shader, native_lower_storage_image, nir_metadata_control_flow, &state);
      memcpy(locations, resources.image, sizeof(resources.image));
      if (!state.valid)
         return false;
   }
   return true;
}

static void native_setup_point_sampler(pco_data *data)
{
   if (data->common.uses.point_sampler) {
      data->common.shareds = align(data->common.shareds, 4);
      reserve(&data->common.point_sampler, &data->common.shareds, 4);
      data->common.point_sampler.stride = 4;
   }
}

static bool native_flip_point_coord(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_deref)
      return false;
   const nir_variable *var = nir_intrinsic_get_var(intr, 0);
   if (!var || var->data.mode != nir_var_shader_in || var->data.location != VARYING_SLOT_PNTC)
      return false;

   /* The Rogue point iterator starts at the top of the sprite. */
   b->cursor = nir_after_instr(&intr->instr);
   nir_def *x = nir_channel(b, &intr->def, 0);
   nir_def *y = nir_fsub(b, nir_imm_float(b, 1.0f), nir_channel(b, &intr->def, 1));
   nir_def_rewrite_uses_after(&intr->def, nir_vec2(b, x, y));
   return true;
}

struct native_geometry_io {
   pco_data *vs, *gs;
   unsigned vertex_index, primitive_base_word, invocation_word;
   bool primitive_id, valid;
};

static bool lower_native_geometry_io(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct native_geometry_io *io = data;
   nir_intrinsic_op op = intr->intrinsic;
   const bool store = op == nir_intrinsic_store_output && b->shader->info.stage == MESA_SHADER_VERTEX;
   if (!store && op != nir_intrinsic_load_per_vertex_input &&
       op != nir_intrinsic_load_primitive_id && op != nir_intrinsic_load_invocation_id)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   if (op == nir_intrinsic_load_primitive_id || op == nir_intrinsic_load_invocation_id) {
      nir_def *value = op == nir_intrinsic_load_primitive_id ?
         nir_load_vtxin_pco(b, 1, nir_imm_int(b, 0)) :
         io->invocation_word == UINT_MAX ? nir_imm_int(b, 0) :
         nir_load_preamble(b, 1, 32, .base = io->invocation_word);
      if (op == nir_intrinsic_load_primitive_id && io->primitive_base_word != UINT_MAX)
         value = nir_iadd(b, value, nir_load_preamble(b, 1, 32, .base = io->primitive_base_word));
      nir_def_replace(&intr->def, value);
      return true;
   }

   const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   const unsigned component = nir_intrinsic_component(intr);
   const pco_range range = io->vs->vs.varyings[sem.location];
   if (!nir_src_is_const(intr->src[1]) || nir_src_as_uint(intr->src[1]) != 0 ||
       intr->num_components + component > range.count ||
       (store ? intr->src[0].ssa->bit_size : intr->def.bit_size) != 32) {
      io->valid = false;
      return false;
   }

   if (store) {
      nir_def *index = nir_load_vtxin_pco(b, 1, nir_imm_int(b, io->vertex_index));
      nir_def *address = nir_imul_imm(b, index, io->vs->vs.vtxouts);
      unsigned mask = nir_intrinsic_write_mask(intr);
      u_foreach_bit(c, mask)
         nir_store_uvs_pco(b, address, nir_channel(b, intr->src[0].ssa, c),
                           .base = range.start + component + c);
      nir_instr_remove(&intr->instr);
   } else {
      nir_def *vertex = intr->src[0].ssa;
      const unsigned count = io->gs->common.vtxins - io->primitive_id;
      nir_def *address;
      if (nir_src_is_const(intr->src[0])) {
         unsigned i = nir_src_as_uint(intr->src[0]);
         address = nir_load_vtxin_pco(b, 1, nir_imm_int(b, io->primitive_id + MIN2(i, count - 1)));
      } else {
         address = nir_load_vtxin_pco(b, 1, nir_imm_int(b, io->primitive_id));
         for (unsigned i = 1; i < count; i++) {
            nir_def *candidate = nir_load_vtxin_pco(b, 1, nir_imm_int(b, io->primitive_id + i));
            address = nir_bcsel(b, nir_ieq_imm(b, vertex, i), candidate, address);
         }
      }
      nir_def_replace(&intr->def, nir_load_uvs_pco(b, intr->num_components, address,
                                                  .base = range.start + component));
   }
   return true;
}

static void native_rematerialize_geometry_inputs(nir_shader *gs)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(gs);
   struct util_dynarray loads;
   util_dynarray_init(&loads, NULL);

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_uvs_pco)
            util_dynarray_append(&loads, nir_instr_as_intrinsic(instr));
      }
   }

   /* The UVS input is immutable throughout the geometry invocation. Delay
    * each read until its use so large input arrays do not stay in USC
    * registers across control flow. */
   nir_builder b = nir_builder_create(impl);
   util_dynarray_foreach(&loads, nir_intrinsic_instr *, load) {
      nir_intrinsic_instr *intr = *load;
      nir_foreach_use_including_if_safe(use, &intr->def) {
         b.cursor = nir_before_src(use);
         nir_def *value = nir_load_uvs_pco(&b, intr->num_components, intr->src[0].ssa,
                                           .base = nir_intrinsic_base(intr));
         nir_src_rewrite(use, value);
      }
      nir_instr_remove(&intr->instr);
   }
   nir_progress(util_dynarray_num_elements(&loads, nir_intrinsic_instr *) > 0,
                impl, nir_metadata_control_flow);
   util_dynarray_fini(&loads);
}

static bool setup_geometry_io(nir_shader *vs, nir_shader *gs, pco_data *v, pco_data *g,
                               unsigned primitive_base_word, unsigned invocation_word)
{
   nir_shader_gather_info(vs, nir_shader_get_entrypoint(vs));
   nir_shader_gather_info(gs, nir_shader_get_entrypoint(gs));
   v->vs.vtxouts = 0;
   u_foreach_bit64(slot, vs->info.outputs_written) {
      unsigned components = slot_size(vs, nir_var_shader_out, slot);
      if (!components)
         return false;
      reserve(&v->vs.varyings[slot], &v->vs.vtxouts, components);
   }
   if (v->vs.vtxouts > PVR_NATIVE_SMOOTH_COMPONENTS)
      return false;

   /* Intermediate vertices have four scratch words before the VS outputs.
    * Keep offsets relative to the same UVS address passed by the VDM. */
   for (unsigned i = 0; i < VARYING_SLOT_MAX; i++)
      if (v->vs.varyings[i].count)
         v->vs.varyings[i].start += 4;
   v->vs.vtxouts += 4;
   unsigned vertex_index = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(v->vs.attrib_formats); i++)
      if (v->vs.attrib_formats[i] != PIPE_FORMAT_NONE)
         vertex_index += util_format_get_blocksize(v->vs.attrib_formats[i]) / sizeof(uint32_t);
   vertex_index += BITSET_TEST(vs->info.system_values_read, SYSTEM_VALUE_VERTEX_ID);
   vertex_index += BITSET_TEST(vs->info.system_values_read, SYSTEM_VALUE_INSTANCE_ID);
   const bool primitive_id = BITSET_TEST(gs->info.system_values_read, SYSTEM_VALUE_PRIMITIVE_ID);
   g->common.vtxins = gs->info.gs.vertices_in + primitive_id;
   struct native_geometry_io io = {
      .vs = v, .gs = g, .vertex_index = vertex_index, .primitive_id = primitive_id, .valid = true,
      .primitive_base_word = primitive_base_word, .invocation_word = invocation_word,
   };
   nir_shader_intrinsics_pass(vs, lower_native_geometry_io, nir_metadata_control_flow, &io);
   nir_shader_intrinsics_pass(gs, lower_native_geometry_io, nir_metadata_control_flow, &io);
   return io.valid;
}

unsigned pvr_native_geometry_vertex_limit(const nir_shader *shader)
{
   /* UVS reserves five words per GS output in addition to the shader
    * outputs. Position and point size can be added during lowering.
    */
   unsigned words = 5 + 4 + (shader->info.gs.output_primitive == MESA_PRIM_POINTS);
   nir_foreach_shader_out_variable(var, shader) {
      const unsigned slot = var->data.location;
      if (slot != VARYING_SLOT_POS && slot != VARYING_SLOT_PSIZ &&
          (shader->info.outputs_written & BITFIELD64_BIT(slot)))
         words += glsl_count_dword_slots(var->type, false);
   }
   /* Keep the clip-space position when stream output captures it. */
   if (shader->xfb_info) {
      for (unsigned i = 0; i < shader->xfb_info->output_count; ++i) {
         if (shader->xfb_info->outputs[i].location == VARYING_SLOT_POS) {
            words += 4;
            break;
         }
      }
   }
   return PVR_NATIVE_GS_OUTPUT_BYTES / (words * sizeof(uint32_t));
}

struct native_gs_strip_output {
   nir_variable *output;
   nir_variable *current;
   nir_variable *previous[2];
};

static void
native_expand_xfb_triangles(nir_shader *shader)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_variable *count = nir_local_variable_create(impl, glsl_uint_type(), "strip_vertices");
   nir_store_var(&b, count, nir_imm_int(&b, 0), 1);

   struct util_dynarray outputs;
   util_dynarray_init(&outputs, NULL);
   nir_foreach_shader_out_variable(var, shader) {
      struct native_gs_strip_output output = {
         .output = var,
         .current = nir_local_variable_create(impl, var->type, "strip_current_vertex"),
      };
      for (unsigned i = 0; i < 2; ++i)
         output.previous[i] = nir_local_variable_create(impl, var->type, "strip_previous_vertex");
      util_dynarray_append(&outputs, output);
   }

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_end_primitive) {
            b.cursor = nir_before_instr(instr);
            nir_store_var(&b, count, nir_imm_int(&b, 0), 1);
            nir_instr_remove(instr);
            continue;
         }
         if (intr->intrinsic != nir_intrinsic_emit_vertex)
            continue;

         b.cursor = nir_before_instr(instr);
         nir_def *index = nir_load_var(&b, count);
         nir_def *odd = nir_ine_imm(&b, nir_iand_imm(&b, index, 1), 0);
         util_dynarray_foreach(&outputs, struct native_gs_strip_output, output)
            nir_copy_var(&b, output->current, output->output);
         nir_push_if(&b, nir_uge_imm(&b, index, 2));
         for (unsigned vertex = 0; vertex < 2; ++vertex) {
            nir_push_if(&b, odd);
            util_dynarray_foreach(&outputs, struct native_gs_strip_output, output)
               nir_copy_var(&b, output->output, output->previous[vertex ^ 1]);
            nir_push_else(&b, NULL);
            util_dynarray_foreach(&outputs, struct native_gs_strip_output, output)
               nir_copy_var(&b, output->output, output->previous[vertex]);
            nir_pop_if(&b, NULL);
            nir_emit_vertex(&b, 0);
         }
         util_dynarray_foreach(&outputs, struct native_gs_strip_output, output)
            nir_copy_var(&b, output->output, output->current);
         nir_emit_vertex(&b, 0);
         nir_end_primitive(&b, 0);
         nir_pop_if(&b, NULL);
         util_dynarray_foreach(&outputs, struct native_gs_strip_output, output) {
            nir_copy_var(&b, output->previous[0], output->previous[1]);
            nir_copy_var(&b, output->previous[1], output->current);
         }
         nir_store_var(&b, count, nir_iadd_imm(&b, index, 1), 1);
         nir_instr_remove(instr);
      }
   }
   util_dynarray_fini(&outputs);
   nir_progress(true, impl, nir_metadata_none);
}

struct native_geometry_segment {
   unsigned first_word, vertices;
   bool align_triangle_strip;
};

static bool lower_geometry_segment(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct native_geometry_segment *segment = data;
   switch (intr->intrinsic) {
   case nir_intrinsic_emit_vertex_with_counter: {
      b->cursor = nir_before_instr(&intr->instr);
      nir_def *first = nir_load_preamble(b, 1, 32, .base = segment->first_word);
      if (segment->align_triangle_strip) {
         /* Segment origins must be even relative to the start of each strip
          * to preserve the winding and provoking vertex of every triangle. */
         nir_def *strip_start = nir_iadd(b, intr->src[0].ssa, nir_ineg(b, intr->src[1].ssa));
         first = nir_iadd(b, first, nir_iand_imm(b, strip_start, 1));
      }
      nir_def *index = nir_iadd(b, intr->src[0].ssa, nir_ineg(b, first));
      nir_push_if(b, nir_ult_imm(b, index, segment->vertices));
      nir_emit_vertex(b, nir_intrinsic_stream_id(intr));
      nir_pop_if(b, NULL);
      break;
   }
   case nir_intrinsic_end_primitive_with_counter:
      b->cursor = nir_before_instr(&intr->instr);
      nir_end_primitive(b, nir_intrinsic_stream_id(intr));
      break;
   case nir_intrinsic_set_vertex_and_primitive_count:
      break;
   default:
      return false;
   }
   nir_instr_remove(&intr->instr);
   return true;
}

struct native_geometry_query {
   nir_variable *primitives;
   unsigned shared_word, vertices_per_primitive;
};

static bool lower_geometry_query(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct native_geometry_query *query = data;
   b->cursor = nir_before_instr(&intr->instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_emit_vertex_with_counter: {
      nir_def *complete = nir_uge_imm(b, intr->src[1].ssa, query->vertices_per_primitive - 1);
      nir_def *count = nir_iadd(b, nir_load_var(b, query->primitives), nir_b2i32(b, complete));
      nir_store_var(b, query->primitives, count, 1);
      nir_emit_vertex(b, nir_intrinsic_stream_id(intr));
      break;
   }
   case nir_intrinsic_end_primitive_with_counter:
      nir_end_primitive(b, nir_intrinsic_stream_id(intr));
      break;
   case nir_intrinsic_set_vertex_and_primitive_count: {
      nir_def *count = nir_load_var(b, query->primitives);
      nir_push_if(b, nir_ine_imm(b, count, 0));
      nir_def *addr = nir_load_preamble(b, 2, 32, .base = query->shared_word);
      nir_def *low = nir_channel(b, addr, 0);
      nir_def *high = nir_channel(b, addr, 1);
      nir_def *old = nir_global_atomic_pco(b, nir_vec3(b, low, high, count), .atomic_op = nir_atomic_op_iadd);
      /* GL queries can return 64 bits. Carry a wrap into the second word. */
      nir_push_if(b, nir_ult(b, nir_iadd(b, old, count), old));
      nir_def *carry_low = nir_iadd_imm(b, low, 4);
      nir_def *carry_high = nir_iadd(b, high, nir_b2i32(b, nir_ult(b, carry_low, low)));
      nir_global_atomic_pco(b, nir_vec3(b, carry_low, carry_high, nir_imm_int(b, 1)),
                            .atomic_op = nir_atomic_op_iadd);
      nir_pop_if(b, NULL);
      nir_pop_if(b, NULL);
      break;
   }
   default:
      return false;
   }
   nir_instr_remove(&intr->instr);
   return true;
}

static bool lower_fragment_layer(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_layer_id) {
      if (intr->intrinsic != nir_intrinsic_load_deref)
         return false;
      const nir_variable *var = nir_intrinsic_get_var(intr, 0);
      if (!var || var->data.mode != nir_var_shader_in || var->data.location != VARYING_SLOT_LAYER)
         return false;
   }

   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, nir_load_preamble(b, 1, 32, .base = 0));
   return true;
}

static bool clamp_fragment_depth_store(nir_builder *b, nir_intrinsic_instr *intr,
                                       UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_deref)
      return false;
   nir_variable *var = nir_intrinsic_get_var(intr, 0);
   if (!var || var->data.mode != nir_var_shader_out || var->data.location != FRAG_RESULT_DEPTH)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *range = nir_load_preamble(b, 2, 32, .base = 1);
   nir_def *depth = nir_fclamp(b, intr->src[1].ssa, nir_channel(b, range, 0), nir_channel(b, range, 1));
   nir_src_rewrite(&intr->src[1], depth);
   return true;
}

/* The ISP aligns the derivatives to the plane origin with nine guard bits
 * below its mantissa. Discarding low bits rounds towards negative infinity. */
static nir_def *align_depth_slope(nir_builder *b, nir_def *slope, nir_def *origin_exp)
{
   const unsigned sign = 0x80000000u;
   nir_def *magnitude = nir_iand_imm(b, slope, ~sign);
   nir_def *exponent = nir_umax(b, nir_ushr_imm(b, magnitude, 23), nir_imm_int(b, 1));
   nir_def *drop = nir_iadd_imm(b, nir_isub(b, origin_exp, exponent), -9);
   nir_def *count = nir_iclamp(b, drop, nir_imm_int(b, 0), nir_imm_int(b, 23));
   nir_def *mask = nir_iadd_imm(b, nir_ishl(b, nir_imm_int(b, 1), count), -1);
   nir_def *negative = nir_ilt_imm(b, slope, 0);
   nir_def *rounded = nir_iadd(b, slope, nir_bcsel(b, negative, mask, nir_imm_int(b, 0)));
   rounded = nir_iand(b, rounded, nir_inot(b, mask));

   /* When the whole significand falls below the alignment grid, a negative
    * nonzero slope rounds down to one negative grid step. */
   nir_def *step = nir_ishl_imm(b, nir_iadd_imm(b, origin_exp, -32), 23);
   nir_def *tiny = nir_bcsel(b, nir_iand(b, negative, nir_ine_imm(b, magnitude, 0)),
                            nir_ior_imm(b, step, sign), nir_imm_int(b, 0));
   return nir_bcsel(b, nir_ilt_imm(b, drop, 24), rounded, tiny);
}

/* Error-free sum residual for two binary32 operands, in either magnitude order. */
static nir_def *depth_sum_error(nir_builder *b, nir_def *x, nir_def *y, nir_def *sum)
{
   nir_def *y_hi = nir_fsub(b, sum, x);
   nir_def *x_hi = nir_fsub(b, sum, y_hi);
   return nir_fadd(b, nir_fsub(b, x, x_hi), nir_fsub(b, y, y_hi));
}

static nir_def *interpolate_isp_depth(nir_builder *b)
{
   nir_def *coeff = nir_load_fs_coeffs_pco(b, .component = 2,
      .io_semantics = (nir_io_semantics){ .location = VARYING_SLOT_POS, .num_slots = 1 });
   nir_def *xy = nir_load_tile_coord_pco(b, 2);
   nir_def *x = nir_channel(b, xy, 0), *y = nir_channel(b, xy, 1);
   nir_def *c = nir_channel(b, coeff, 2);
   nir_def *origin_exp = nir_iand_imm(b, nir_ushr_imm(b, c, 23), 0xff);
   nir_def *a = align_depth_slope(b, nir_channel(b, coeff, 0), origin_exp);
   nir_def *d = align_depth_slope(b, nir_channel(b, coeff, 1), origin_exp);

   /* Keep the low parts through the final addition, then truncate positive
    * depth like the ISP. A subsequent viewport clamp covers negative depth. */
   nir_def *ax = nir_fmul(b, a, x), *dy = nir_fmul(b, d, y);
   nir_def *product_error = nir_fadd(b, nir_ffma(b, a, x, nir_fneg(b, ax)),
                                     nir_ffma(b, d, y, nir_fneg(b, dy)));
   nir_def *delta = nir_fadd(b, ax, dy);
   nir_def *z = nir_fadd(b, c, delta);
   nir_def *tail = nir_fadd(b, depth_sum_error(b, c, delta, z),
                            nir_fadd(b, depth_sum_error(b, ax, dy, delta), product_error));
   nir_def *nearest = nir_fadd(b, z, tail);
   nir_def *error = depth_sum_error(b, z, tail, nearest);
   nir_def *lower = nir_iand(b, nir_flt_imm(b, error, 0), nir_fgt_imm(b, nearest, 0));
   return nir_bcsel(b, lower, nir_iadd_imm(b, nearest, -1), nearest);
}

static void native_lower_depth_clamp(nir_shader *frag, unsigned samples)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(frag);
   nir_shader_gather_info(frag, impl);
   if (!(frag->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_DEPTH))) {
      nir_builder b = nir_builder_at(nir_before_impl(impl));
      nir_variable *depth = nir_get_variable_with_location(frag, nir_var_shader_out,
                                                            FRAG_RESULT_DEPTH, glsl_float_type());
      nir_def *z;
      if (samples == 1) {
         b.fp_math_ctrl = nir_fp_exact;
         z = interpolate_isp_depth(&b);
      } else {
         z = nir_channel(&b, nir_load_frag_coord(&b), 2);
      }
      nir_store_var(&b, depth, z, 1);
   }
   nir_shader_intrinsics_pass(frag, clamp_fragment_depth_store, nir_metadata_control_flow, NULL);
}

struct native_varying_cache_entry {
   unsigned evaluation;
   uint32_t word;
};

struct native_varying_state {
   struct pvr_native_varying_constants *constants;
   struct native_varying_cache_entry (*cache)[4];
   unsigned defs, evaluation;
};

struct native_varying_evaluation {
   struct native_varying_state *state;
   unsigned remaining;
   unsigned float_controls;
   BITSET_DECLARE(used, PVR_NATIVE_VERTEX_CONSTANT_DWORDS);
};

/* Evaluate only a user output's uniform expression. Values shared with
 * gl_Position or another varying keep their original vertex instructions. */
static bool native_varying_value(nir_scalar scalar, struct native_varying_evaluation *eval,
                                 unsigned depth, nir_const_value *result)
{
   scalar = nir_scalar_chase_movs(scalar);
   if (scalar.def->bit_size != 32 || depth >= 32)
      return false;
   struct native_varying_state *state = eval->state;
   struct native_varying_cache_entry *entry = NULL;
   if (scalar.def->index < state->defs && scalar.comp < 4) {
      entry = &state->cache[scalar.def->index][scalar.comp];
      if (entry->evaluation == state->evaluation) {
         result->u32 = entry->word;
         return true;
      }
   }
   if (!eval->remaining)
      return false;
   --eval->remaining;
   if (nir_scalar_is_const(scalar)) {
      *result = nir_scalar_as_const_value(scalar);
   } else if (nir_scalar_is_intrinsic(scalar) &&
              nir_scalar_intrinsic_op(scalar) == nir_intrinsic_load_preamble) {
      unsigned base = nir_intrinsic_base(nir_def_as_intrinsic(scalar.def));
      if (base >= state->constants->count || scalar.comp >= state->constants->count - base)
         return false;
      unsigned word = base + scalar.comp;
      BITSET_SET(eval->used, word);
      result->u32 = state->constants->words[word];
   } else if (nir_scalar_is_alu(scalar)) {
      nir_alu_instr *alu = nir_scalar_as_alu(scalar);
      if (alu->fp_math_ctrl || (alu->op != nir_op_fadd && alu->op != nir_op_fmul &&
          alu->op != nir_op_ffma && alu->op != nir_op_fneg && alu->op != nir_op_frsq))
         return false;
      nir_const_value args[3];
      nir_const_value *sources[] = { &args[0], &args[1], &args[2] };
      for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++) {
         if (!native_varying_value(nir_scalar_chase_alu_src(scalar, i), eval, depth + 1, &args[i]))
            return false;
      }
      uint16_t poison = 0;
      nir_eval_const_opcode(alu->op, result, &poison, 1, 32, sources, eval->float_controls);
      if (poison)
         return false;
   } else {
      return false;
   }
   if (!isnormal(result->f32) && result->f32 != 0.0f)
      return false;
   if (entry) {
      entry->evaluation = state->evaluation;
      entry->word = result->u32;
   }
   return true;
}

static bool native_specialize_varying_store(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_deref)
      return false;
   nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
   if (deref->deref_type != nir_deref_type_var || !nir_deref_mode_is(deref, nir_var_shader_out))
      return false;
   nir_variable *var = deref->var;
   if (var->data.location < VARYING_SLOT_VAR0 || var->data.invariant || var->data.always_active_io ||
       (var->data.precision != GLSL_PRECISION_MEDIUM && var->data.precision != GLSL_PRECISION_LOW) ||
       glsl_get_base_type(var->type) != GLSL_TYPE_FLOAT)
      return false;
   nir_def *src = intr->src[1].ssa;
   if (src->bit_size != 32 || src->num_components > 4)
      return false;
   struct native_varying_state *state = data;
   nir_def *components[4] = {0};
   unsigned replaced = 0;
   b->cursor = nir_before_instr(&intr->instr);
   u_foreach_bit(c, nir_intrinsic_write_mask(intr)) {
      /* A lane owns its dependency mask. Every cached hit has already
       * recorded the uniform words it read during this evaluation. */
      state->evaluation++;
      struct native_varying_evaluation eval = {
         .state = state, .remaining = 256,
         .float_controls = b->shader->info.float_controls_execution_mode,
      };
      nir_const_value value;
      if (native_varying_value(nir_get_scalar(src, c), &eval, 0, &value) && !BITSET_IS_EMPTY(eval.used)) {
         components[c] = nir_build_imm(b, 1, 32, &value);
         BITSET_OR(state->constants->used, state->constants->used, eval.used);
         replaced++;
      }
   }
   if (!replaced)
      return false;
   for (unsigned c = 0; c < src->num_components; c++) {
      if (!components[c])
         components[c] = nir_channel(b, src, c);
   }
   nir_src_rewrite(&intr->src[1], nir_vec(b, components, src->num_components));
   return true;
}

/* Bound the work of ordered, single-primitive GS replay packets. Dynamic
 * upper bounds and nested loops retain the ordinary submission boundaries. */
static bool native_bounded_geometry_loops(nir_shader *shader)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   nir_metadata_require(impl, nir_metadata_loop_analysis, (nir_variable_mode)0, 0);
   uint64_t budget = 0;
   nir_foreach_block(block, impl) {
      nir_loop *loop = nir_block_get_following_loop(block);
      if (!loop)
         continue;
      if (!loop->info->limiting_terminator || !loop->info->max_trip_count ||
          loop->info->max_trip_count > 256)
         return false;
      for (nir_cf_node *node = loop->cf_node.parent; node; node = node->parent)
         if (node->type == nir_cf_node_loop)
            return false;
      budget += (uint64_t)loop->info->instr_cost * (1 + loop->info->max_trip_count);
   }
   return budget <= 65536;
}

static bool native_compile_graphics(pco_ctx *ctx, const nir_shader *vertex,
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
                             struct pvr_native_shader_resources *resources)
{
   *vs = *fs = NULL;
   if (gs)
      *gs = NULL;
   if (geometry && (!gs || geometry->info.stage != MESA_SHADER_GEOMETRY ||
       !geometry->info.gs.vertices_in ||
       geometry->info.gs.active_stream_mask & ~1 ||
       geometry->info.num_ssbos || geometry->info.num_images ||
       geometry->info.clip_distance_array_size > 8 || geometry->info.cull_distance_array_size))
      return false;
   if (!vertex || !fragment || vertex_constant_dwords > PVR_NATIVE_VERTEX_DEFAULT_DWORDS ||
       fragment_constant_dwords > PVR_NATIVE_FRAGMENT_DEFAULT_DWORDS ||
       vertex->info.stage != MESA_SHADER_VERTEX || fragment->info.stage != MESA_SHADER_FRAGMENT)
      return false;
   bool vertex_default_in_memory = vertex_constant_dwords > PVR_NATIVE_VERTEX_CONSTANT_DWORDS;
   bool fragment_default_in_memory = fragment_constant_dwords > PVR_NATIVE_FRAGMENT_CONSTANT_DWORDS;
   if (vertex_default_in_memory)
      vertex_constant_dwords = 0;
   if (fragment_default_in_memory)
      fragment_constant_dwords = 0;

   pco_data v = {0}, g = {0}, f = {0};
   v.common.native_texture_fetch = g.common.native_texture_fetch = f.common.native_texture_fetch = true;
   if (!geometry && !vertex->info.has_transform_feedback_varyings)
      v.vs.uniform_input_words = vertex_constant_dwords;
   memcpy(v.vs.attrib_formats, attributes, sizeof(v.vs.attrib_formats));
   f.fs.rasterization_samples = MAX2(color->samples, 1);
   f.fs.native_iterated_sampling = true;
   f.fs.z_replicate = ~0u;
   f.fs.static_state.alpha_to_coverage_known = true;
   f.fs.static_state.alpha_to_one_known = true;
   f.fs.static_state.sample_mask_known = true;
   f.fs.static_state.ignore_sample_mask_out = color->ignore_sample_mask_out;
   f.fs.static_state.sample_mask = color->samples > 1 ? color->sample_mask : UINT16_MAX;
   if (blend && color->samples > 1)
      f.fs.uses.alpha_to_coverage = blend->alpha_to_coverage;
   const nir_lower_blend_channel replace = {PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO};
   if (blend) {
      f.fs.blend_opts.logicop_enable = blend->logicop_enable;
      f.fs.blend_opts.logicop_func = blend->logicop_func;
   }
   unsigned color_slots = 0;
   for (unsigned i = 0; i < PVR_NATIVE_COLOR_ATTACHMENTS; i++) {
      enum pipe_format format = color->formats[i];
      if (format == PIPE_FORMAT_NONE)
         continue;
      native_fragment_output(&f.fs, color, i);
      color_slots = i + 1;
      nir_lower_blend_rt *options = &f.fs.blend_opts.rt[i];
      *options = (nir_lower_blend_rt){
         .format = format, .rgb = replace, .alpha = replace, .colormask = 0xf, .fuse_src_alpha = true,
      };
      if (!blend)
         continue;
      const struct pipe_rt_blend_state *rt = &blend->rt[blend->independent_blend_enable ? i : 0];
      const bool noop = blend->logicop_enable && blend->logicop_func == PIPE_LOGICOP_NOOP;
      options->colormask = noop ? 0 : rt->colormask;
      if (i == 0 && blend->advanced_blend_func) {
         options->advanced_blend = true;
         options->blend_mode = blend->advanced_blend_func;
         options->src_premultiplied = true;
         options->dst_premultiplied = true;
         options->overlap = PIPE_BLEND_OVERLAP_UNCORRELATED;
      } else if (rt->blend_enable && !blend->logicop_enable) {
         options->rgb = (nir_lower_blend_channel){
            rt->rgb_func, rt->rgb_src_factor, rt->rgb_dst_factor,
         };
         options->alpha = (nir_lower_blend_channel){
            rt->alpha_func, rt->alpha_src_factor, rt->alpha_dst_factor,
         };
      }
   }

   void *scratch = ralloc_context(NULL);
   nir_shader *vert = nir_shader_clone(scratch, vertex);
   nir_shader *geom = geometry ? nir_shader_clone(scratch, geometry) : NULL;
   nir_shader_compiler_options geometry_options;
   if (geom) {
      /* Scalarize bounded indirect output arrays before they turn into
       * wide, loop-carried register arrays. */
      geometry_options = *geom->options;
      geometry_options.max_unroll_iterations = MAX2(32, geometry_options.max_unroll_iterations);
      geom->options = &geometry_options;
      nir_remove_dead_variables(geom, nir_var_uniform, NULL);
      nir_foreach_variable_with_modes(var, geom, nir_var_uniform) {
         ralloc_free(scratch);
         return false;
      }
   }
   nir_shader *raster = geom ? geom : vert;
   pco_data *output = geom ? &g : &v;
   v.vs.writes_uvs_inputs = v.vs.omit_default_point_size = geom != NULL;
   nir_shader *frag = nir_shader_clone(scratch, fragment);
   if (!geom && !layered && !stipple && !points && !ordered_xfb)
      native_link_affine_components(vert, frag);
   if (geom)
      nir_lower_sysvals_to_varyings(frag, &(nir_lower_sysvals_to_varyings_options){.primitive_id = true});
   if (nir_shader_intrinsics_pass(frag, lower_fragment_layer, nir_metadata_control_flow, NULL)) {
      nir_opt_dce(frag);
      nir_remove_dead_variables(frag, nir_var_shader_in, NULL);
   }
   if (geom) {
      nir_variable *layer = nir_find_variable_with_location(geom, nir_var_shader_out, VARYING_SLOT_LAYER);
      if (layer && layered) {
         nir_builder b = nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(frag)));
         nir_variable *input = nir_create_variable_with_location(frag, nir_var_shader_in,
                                                                VARYING_SLOT_LAYER, layer->type);
         input->data.interpolation = INTERP_MODE_FLAT;
         nir_discard_if(&b, nir_ine(&b, nir_load_var(&b, input), nir_load_preamble(&b, 1, 32, .base = 0)));
      } else if (layer) {
         layer->data.mode = nir_var_shader_temp;
         layer->data.location = -1;
         nir_fixup_deref_modes(geom);
      }
   }
   if (depth_clamp)
      native_lower_depth_clamp(frag, f.fs.rasterization_samples);
   if (stipple)
      native_lower_polygon_stipple(frag, stipple);
   nir_remove_dead_variables(vert, nir_var_uniform, NULL);
   nir_remove_dead_variables(frag, nir_var_uniform, NULL);
   const nir_lower_tex_options gather_options = {.lower_tg4_offsets = true};
   nir_lower_tex(vert, &gather_options);
   nir_lower_tex(frag, &gather_options);
   native_lower_sampler_offsets(vert);
   native_lower_sampler_offsets(frag);
   struct pvr_native_texture_usage usage, arrays, gathers;
   if (!supported_resources(vert) || !supported_resources(frag) ||
       !native_textures(vert, &usage.vertex, &arrays.vertex, &gathers.vertex) ||
       !native_textures(frag, &usage.fragment, &arrays.fragment, &gathers.fragment)) {
      dump_failed_pair(vert, frag, vertex_constant_dwords, "resources");
      ralloc_free(scratch);
      return false;
   }
   pvr_native_lower_explicit_lod_crossover(vert, sampler_modes.lod_crossover.vertex & usage.vertex & ~arrays.vertex);
   pvr_native_lower_explicit_lod_crossover(frag, sampler_modes.lod_crossover.fragment & usage.fragment & ~arrays.fragment);
   if (shadow && shadow->scalar_rgb)
      NIR_PASS(_, frag, nir_shader_instructions_pass, native_fold_scalar_sample,
               nir_metadata_control_flow, (void *)&shadow->scalar_rgb);
   if (texture_alpha >= 0)
      NIR_PASS(_, frag, nir_shader_instructions_pass, native_fold_sample_alpha,
               nir_metadata_control_flow, &texture_alpha);
   if (single_level_filter)
      NIR_PASS(_, frag, nir_shader_instructions_pass, native_fold_texture_bias,
               nir_metadata_control_flow, &single_level_filter);
   NIR_PASS(_, vert, nir_shader_instructions_pass, native_lower_shadow,
            nir_metadata_control_flow, shadow ? (void *)shadow->vertex : NULL);
   NIR_PASS(_, frag, nir_shader_instructions_pass, native_lower_shadow,
            nir_metadata_control_flow, shadow ? (void *)shadow->fragment : NULL);
   if (!(vert->info.outputs_written & VARYING_BIT_POS)) {
      /* GLSL allows an undefined position. Supply a clipped vertex so that
       * the VDM can run shaders that only write images or buffers. */
      nir_builder b = nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(vert)));
      nir_variable *position = nir_get_variable_with_location(vert, nir_var_shader_out,
                                                               VARYING_SLOT_POS, glsl_vec4_type());
      nir_store_var(&b, position, nir_imm_vec4(&b, 2.0f, 0.0f, 0.0f, 1.0f), 0xf);
      vert->info.outputs_written |= VARYING_BIT_POS;
   }
   if (geom && !(geom->info.outputs_written & VARYING_BIT_POS)) {
      /* Emit a clipped position when the GS defines only stream outputs. */
      nir_function_impl *impl = nir_shader_get_entrypoint(geom);
      nir_variable *position = nir_get_variable_with_location(geom, nir_var_shader_out,
                                                               VARYING_SLOT_POS, glsl_vec4_type());
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic ||
                nir_instr_as_intrinsic(instr)->intrinsic != nir_intrinsic_emit_vertex)
               continue;
            b.cursor = nir_before_instr(instr);
            nir_store_var(&b, position, nir_imm_vec4(&b, 2.0f, 0.0f, 0.0f, 1.0f), 0xf);
         }
      }
      nir_progress(true, impl, nir_metadata_control_flow);
      geom->info.outputs_written |= VARYING_BIT_POS;
   }
   if (!clip_halfz) {
      if (!native_xfb_position(raster)) {
         ralloc_free(scratch);
         return false;
      }
      nir_lower_clip_halfz(raster);
   }
   if (color->samples <= 1)
      nir_lower_single_sampled(frag, &(nir_lower_single_sampled_options){0});
   nir_lower_fragcolor(frag, color_slots);
   nir_foreach_shader_out_variable(var, frag)
      if (var->data.location >= FRAG_RESULT_DATA0)
         var->data.driver_location = 0;
   nir_shader_gather_info(frag, nir_shader_get_entrypoint(frag));
   /* The generated RGBA source-over epilogue checks pixel overlap on
    * both the tile read and its final write. Independent covered lanes may
    * share an execution group when no shader operation requires helpers. */
   if (color_slots == 1 && color->samples <= 1 && blend && !blend->logicop_enable &&
       !blend->advanced_blend_func && !frag->info.fs.uses_fbfetch_output &&
       !frag->info.fs.uses_discard && !frag->info.writes_memory) {
      const nir_lower_blend_rt *rt = &f.fs.blend_opts.rt[0];
      bool rgba8 = rt->format == PIPE_FORMAT_R8G8B8A8_UNORM || rt->format == PIPE_FORMAT_B8G8R8A8_UNORM;
      f.fs.native_checked_rgba_blend = rgba8 && rt->colormask == 0xf && blend->rt[0].blend_enable &&
         rt->rgb.func == PIPE_BLEND_ADD && rt->alpha.func == PIPE_BLEND_ADD &&
         rt->rgb.src_factor == PIPE_BLENDFACTOR_SRC_ALPHA && rt->alpha.src_factor == PIPE_BLENDFACTOR_SRC_ALPHA &&
         rt->rgb.dst_factor == PIPE_BLENDFACTOR_INV_SRC_ALPHA && rt->alpha.dst_factor == PIPE_BLENDFACTOR_INV_SRC_ALPHA;
   }
   f.fs.native_pixel_merge_safe = native_pixel_merge_safe(frag);
   if (vertex_constant_dwords || vert->info.num_ubos)
      nir_opt_constant_folding(vert);
   if (fragment_constant_dwords || frag->info.num_ubos)
      nir_opt_constant_folding(frag);
   uint32_t vertex_ubos = native_ubo_mask(vert, vertex_default_in_memory);
   uint32_t fragment_ubos = native_ubo_mask(frag, fragment_default_in_memory);
   if (vertex_ubos == UINT32_MAX || fragment_ubos == UINT32_MAX) {
      dump_failed_pair(vert, frag, vertex_constant_dwords + fragment_constant_dwords, "UBO bindings");
      ralloc_free(scratch);
      return false;
   }
   unsigned vertex_ubo_base = usage.vertex ?
      align(vertex_constant_dwords, 4) + util_last_bit(usage.vertex) * PVR_NATIVE_TEXTURE_STATE_DWORDS :
      vertex_constant_dwords;
   struct native_constants vs_constants = {.dwords = vertex_constant_dwords, .valid = true,
                                          .default_in_memory = vertex_default_in_memory,
                                          .ubo_base = vertex_ubo_base, .ubos = vertex_ubos,
                                          .specialized = specialization ? &specialization->vertex : NULL};
   unsigned fragment_base = pvr_native_fragment_constant_base(util_last_bit(usage.fragment));
   struct native_constants fs_constants = {.dwords = fragment_constant_dwords,
                                          .base = fragment_base, .valid = true,
                                          .default_in_memory = fragment_default_in_memory,
                                          .ubo_base = fragment_base + fragment_constant_dwords,
                                          .ubos = fragment_ubos,
                                          .specialized = specialization ? &specialization->fragment : NULL};
   nir_shader_intrinsics_pass(vert, lower_constants, nir_metadata_none, &vs_constants);
   nir_shader_intrinsics_pass(frag, lower_constants, nir_metadata_none, &fs_constants);
   v.common.shareds = vertex_constant_dwords;
   if (!vs_constants.valid || !fs_constants.valid) {
      dump_failed_pair(vert, frag, vertex_constant_dwords + fragment_constant_dwords, "constant offsets");
      ralloc_free(scratch);
      return false;
   }
   if (ordered_xfb) {
      native_expand_xfb_triangles(geom);
      geom->info.gs.vertices_out = pvr_native_xfb_triangle_vertices(geom);
   }
   pco_preprocess_nir(ctx, vert);
   if (geom)
      pco_preprocess_nir(ctx, geom);
   pco_preprocess_nir(ctx, frag);
   if (flip_point_coord)
      nir_shader_intrinsics_pass(frag, native_flip_point_coord, nir_metadata_control_flow, NULL);
   f.fs.native_packed_color_blend = native_direct_color_blend(frag, &f.fs.blend_opts.rt[0]);
   if (points && !(raster->info.outputs_written & VARYING_BIT_PSIZ)) {
      /* The VDM point layout always includes the point size. */
      nir_function_impl *impl = nir_shader_get_entrypoint(raster);
      nir_builder b = nir_builder_at(nir_after_impl(impl));
      nir_variable *size = nir_create_variable_with_location(raster, nir_var_shader_out,
                                                             VARYING_SLOT_PSIZ, glsl_float_type());
      if (geom) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr_safe(instr, block) {
               if (instr->type == nir_instr_type_intrinsic &&
                   nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_emit_vertex) {
                  b.cursor = nir_before_instr(instr);
                  nir_store_var(&b, size, nir_imm_float(&b, 1.0f), 1);
               }
            }
         }
         nir_progress(true, impl, nir_metadata_control_flow);
      } else {
         nir_store_var(&b, size, nir_imm_float(&b, 1.0f), 1);
      }
      raster->info.outputs_written |= VARYING_BIT_PSIZ;
   }
   if (geom)
      pco_link_nir(ctx, vert, geom, &v, &g);
   if (!geom && !vert->info.has_transform_feedback_varyings && specialization && specialization->varyings) {
      nir_function_impl *impl = nir_shader_get_entrypoint(vert);
      nir_index_ssa_defs(impl);
      struct native_varying_state state = { .constants = specialization->varyings };
      if (impl->ssa_alloc <= 32768) {
         state.cache = rzalloc_size(scratch, impl->ssa_alloc * sizeof(*state.cache));
         if (state.cache)
            state.defs = impl->ssa_alloc;
      }
      nir_function_intrinsics_pass(impl, native_specialize_varying_store, nir_metadata_control_flow, &state);
   }
   pco_link_nir(ctx, raster, frag, output, &f);
   const uint64_t legacy = VARYING_BITS_COLOR | VARYING_BIT_FOGC | VARYING_BITS_TEX_ANY;
   nir_shader_gather_info(raster, nir_shader_get_entrypoint(raster));
   uint64_t unwritten = legacy & ~raster->info.outputs_written;
   if (nir_shader_intrinsics_pass(frag, lower_unwritten_legacy_input, nir_metadata_control_flow, &unwritten)) {
      nir_opt_dce(frag);
      nir_remove_dead_variables(frag, nir_var_shader_in, NULL);
   }
   pco_rev_link_nir(ctx, raster, frag);
   if (usage.vertex) {
      NIR_PASS(_, vert, nir_lower_tex, &(nir_lower_tex_options){.lower_invalid_implicit_lod = true});
   }
   /* Implicit samples in the vertex shader only have an explicit LOD now. */
   native_mark_zero_lod_bias(vert, sampler_modes.lod_bias.vertex);
   native_mark_zero_lod_bias(frag, sampler_modes.lod_bias.fragment);
   const unsigned vertex_array_base =
      vertex_ubo_base + util_bitcount(vertex_ubos) * PVR_NATIVE_UBO_DESCRIPTOR_DWORDS;
   const unsigned fragment_array_base = fragment_base + fragment_constant_dwords +
      util_bitcount(fragment_ubos) * PVR_NATIVE_UBO_DESCRIPTOR_DWORDS;
   const unsigned vertex_gather_base = align(vertex_array_base + util_bitcount(arrays.vertex), 4);
   const unsigned fragment_gather_base = align(fragment_array_base + util_bitcount(arrays.fragment), 4);
   const unsigned vertex_end = gathers.vertex ?
      vertex_gather_base + util_bitcount(gathers.vertex) * PVR_NATIVE_SAMPLER_STATE_DWORDS :
      vertex_array_base + util_bitcount(arrays.vertex);
   const unsigned fragment_end = gathers.fragment ?
      fragment_gather_base + util_bitcount(gathers.fragment) * PVR_NATIVE_SAMPLER_STATE_DWORDS :
      fragment_array_base + util_bitcount(arrays.fragment);
   bool vertex_ssbos = vert->info.num_ssbos != 0;
   bool fragment_ssbos = frag->info.num_ssbos != 0;
   bool vertex_images = vert->info.num_images != 0;
   bool fragment_images = frag->info.num_images != 0;
   uint32_t vertex_image_locations[PVR_NATIVE_IMAGES], fragment_image_locations[PVR_NATIVE_IMAGES];
   memset(vertex_image_locations, 0xff, sizeof(vertex_image_locations));
   memset(fragment_image_locations, 0xff, sizeof(fragment_image_locations));
   if (vertex_ssbos || vertex_images)
      v.common.shareds = vertex_end;
   if (fragment_ssbos || fragment_images)
      f.common.shareds = fragment_end;
   if (!native_setup_graphics_resources(vert, &v, vertex_image_locations) ||
       !native_setup_graphics_resources(frag, &f, fragment_image_locations)) {
      dump_failed_pair(vert, frag, vertex_constant_dwords + fragment_constant_dwords, "shader buffer bindings");
      ralloc_free(scratch);
      return false;
   }
   pco_lower_nir(ctx, vert, &v);
   if (v.vs.xfb_info)
      ralloc_steal(scratch, v.vs.xfb_info);
   if (!vertex_ssbos && !vertex_images)
      v.common.shareds = vertex_end;
   native_setup_point_sampler(&v);
   unsigned vertex_image_end = vertex_images ? v.common.shareds : 0;
   /* The VS spill descriptor precedes any GS common-store data. */
   reserve(&v.common.spill_info, &v.common.shareds, PVR_NATIVE_SPILL_DWORDS);
   if (vert->scratch_size)
      reserve(&v.common.scratch_info, &v.common.shareds, PVR_NATIVE_SPILL_DWORDS);
   uint32_t geometry_ubos = 0, geometry_textures = 0, geometry_arrays = 0, geometry_gathers = 0;
   unsigned geometry_texture_base = 0, geometry_array_base = 0, geometry_gather_base = 0;
   bool geometry_segmented = false;
   bool geometry_instanced = false;
   bool bounded_geometry_replay = false;
   if (geom) {
      geometry_instanced = geom->info.gs.invocations > 1;
      const unsigned geometry_limit = pvr_native_geometry_vertex_limit(geometry);
      geometry_segmented = geom->info.gs.vertices_out > geometry_limit;
      const bool triangle_strip = geom->info.gs.output_primitive == MESA_PRIM_TRIANGLE_STRIP;
      const bool align_strip = triangle_strip && geom->info.gs.uses_end_primitive;
      const unsigned chunk = pvr_native_geometry_segment_vertices(geometry, geometry_limit);
      /* A strip cut can shift the selected triangle window by one vertex. */
      const unsigned segment_vertices = align_strip && chunk + 1 > geometry_limit ? chunk - 2 : chunk;
      if ((geometry_segmented && (segment_vertices < nir_verts_in_output_prim(geom) ||
                                  geom->info.writes_memory)) ||
          ((geometry_segmented || geometry_instanced) && vert->info.writes_memory)) {
         ralloc_free(scratch);
         return false;
      }
      nir_lower_tex(geom, &gather_options);
      native_lower_sampler_offsets(geom);
      if (!native_textures(geom, &geometry_textures, &geometry_arrays, &geometry_gathers)) {
         ralloc_free(scratch);
         return false;
      }
      nir_shader_instructions_pass(geom, native_lower_shadow, nir_metadata_control_flow,
                                   shadow ? (void *)shadow->geometry : NULL);
      nir_lower_tex(geom, &(nir_lower_tex_options){.lower_invalid_implicit_lod = true});
      nir_opt_constant_folding(geom);
      geometry_ubos = native_ubo_mask(geom, true);
      if (geometry_ubos == UINT32_MAX) {
         ralloc_free(scratch);
         return false;
      }
      /* The VS and GS share a common store. Reserve a disjoint range for
       * GS descriptors after the VS data and any preloaded constants.
       */
      unsigned gs_base = v.common.shareds;
      gs_base += PCO_DEFAULT_LITERAL_DWORDS;
      geometry_texture_base = align(gs_base, 4);
      geometry_array_base = geometry_texture_base +
         util_last_bit(geometry_textures) * PVR_NATIVE_TEXTURE_STATE_DWORDS;
      geometry_gather_base = align(geometry_array_base + util_bitcount(geometry_arrays), 4);
      unsigned descriptor_base = gs_base;
      if (geometry_textures)
         descriptor_base = geometry_gathers ?
            geometry_gather_base + util_bitcount(geometry_gathers) * PVR_NATIVE_SAMPLER_STATE_DWORDS :
            geometry_array_base + util_bitcount(geometry_arrays);
      struct native_constants gs_constants = {
         .ubo_base = descriptor_base, .ubos = geometry_ubos,
         .valid = true, .default_in_memory = true,
      };
      nir_shader_intrinsics_pass(geom, lower_constants, nir_metadata_none, &gs_constants);
      if (!gs_constants.valid) {
         ralloc_free(scratch);
         return false;
      }
      unsigned next_word = descriptor_base + util_bitcount(geometry_ubos) * PVR_NATIVE_UBO_DESCRIPTOR_DWORDS;
      unsigned primitive_base_word = geometry_segmented || geometry_instanced ? next_word++ : UINT_MAX;
      unsigned invocation_word = geometry_instanced ? next_word++ : UINT_MAX;
      unsigned first_vertex_word = geometry_segmented ? next_word++ : UINT_MAX;
      unsigned query_word = geometry_query ? next_word : UINT_MAX;
      if (geometry_query)
         next_word += 2;
      g.common.shareds = next_word;
      reserve(&g.common.spill_info, &g.common.shareds, PVR_NATIVE_SPILL_DWORDS);
      pco_lower_nir(ctx, geom, &g);
      if (geometry_textures) {
         struct native_texture_layout layout = {
            .base = geometry_texture_base, .array_base = geometry_array_base,
            .gather_base = geometry_gather_base, .arrays = geometry_arrays, .gathers = geometry_gathers,
         };
         nir_shader_intrinsics_pass(geom, lower_texture_state, nir_metadata_control_flow, &layout);
      }
      if (!setup_geometry_io(vert, geom, &v, &g, primitive_base_word, invocation_word)) {
         ralloc_free(scratch);
         return false;
      }
      if (geometry_segmented) {
         const struct native_geometry_segment segment = {
            .first_word = first_vertex_word,
            .vertices = segment_vertices,
            .align_triangle_strip = align_strip,
         };
         nir_lower_gs_intrinsics(geom, align_strip ? nir_lower_gs_intrinsics_count_vertices_per_primitive : 0);
         nir_shader_intrinsics_pass(geom, lower_geometry_segment, nir_metadata_none, (void *)&segment);
      }
      if (geometry_query) {
         nir_lower_gs_intrinsics(geom, nir_lower_gs_intrinsics_count_vertices_per_primitive);
         nir_function_impl *impl = nir_shader_get_entrypoint(geom);
         struct native_geometry_query query = {
            .primitives = nir_local_variable_create(impl, glsl_uint_type(), "generated_primitives"),
            .shared_word = query_word,
            .vertices_per_primitive = geom->info.gs.output_primitive == MESA_PRIM_POINTS ? 1 :
                                      geom->info.gs.output_primitive == MESA_PRIM_LINE_STRIP ? 2 : 3,
         };
         nir_builder b = nir_builder_at(nir_before_impl(impl));
         nir_store_var(&b, query.primitives, nir_imm_int(&b, 0), 1);
         nir_shader_intrinsics_pass(geom, lower_geometry_query, nir_metadata_none, &query);
      }
      if (geometry_segmented || geometry_instanced)
         bounded_geometry_replay = native_bounded_geometry_loops(geom);
      pco_postprocess_nir(ctx, geom, &g);
      if (v.vs.vtxouts >= 32)
         native_rematerialize_geometry_inputs(geom);
      if (g.common.scratch)
         reserve(&g.common.scratch_info, &g.common.shareds, PVR_NATIVE_SPILL_DWORDS);
   }
   pco_lower_nir(ctx, frag, &f);
   native_setup_point_sampler(&f);
   unsigned fragment_image_end = fragment_images ? f.common.shareds : 0;
   if (!points || fixed_point_size > 0.0f)
      nir_shader_intrinsics_pass(raster, lower_native_point_size, nir_metadata_control_flow,
                                 points ? &fixed_point_size : NULL);
   if (!points) {
      nir_foreach_shader_out_variable_safe(var, raster) {
         if (var->data.location == VARYING_SLOT_PSIZ)
            exec_node_remove(&var->node);
      }
   }
   if (usage.vertex) {
      unsigned vertex_texture_base = align(vertex_constant_dwords, 4);
      struct native_texture_layout layout = {
         .base = vertex_texture_base, .arrays = arrays.vertex,
         .array_base = vertex_array_base, .gather_base = vertex_gather_base, .gathers = gathers.vertex,
      };
      nir_shader_intrinsics_pass(vert, lower_texture_state, nir_metadata_control_flow, &layout);
   }
   if (usage.fragment) {
      nir_opt_copy_prop(frag);
      if (normalized_samples) {
         if (specialization &&
             nir_shader_intrinsics_pass(frag, native_bound_normalized_sample,
                                        nir_metadata_control_flow, NULL)) {
            bool progress;
            do {
               progress = false;
               NIR_PASS(progress, frag, nir_opt_algebraic);
               NIR_PASS(progress, frag, nir_opt_constant_folding);
               NIR_PASS(progress, frag, nir_opt_copy_prop);
            } while (progress);
         }
         if (specialization) {
            NIR_PASS(_, frag, nir_shader_alu_pass, native_fold_sample_zero_guard,
                     nir_metadata_control_flow, NULL);
            nir_opt_copy_prop(frag);
            NIR_PASS(_, frag, nir_shader_alu_pass, native_fuse_piecewise_power,
                     nir_metadata_control_flow, NULL);
         }
         NIR_PASS(_, frag, nir_shader_alu_pass, native_drop_sample_saturation,
                  nir_metadata_control_flow, NULL);
      }
      nir_opt_dce(frag);
      nir_shader_intrinsics_pass(frag, native_trim_sample, nir_metadata_control_flow, NULL);
      struct native_texture_layout layout = {
         .base = PVR_NATIVE_TEXTURE_SHARED, .arrays = arrays.fragment,
         .array_base = fragment_array_base, .gather_base = fragment_gather_base, .gathers = gathers.fragment,
      };
      nir_shader_intrinsics_pass(frag, lower_texture_state, nir_metadata_control_flow, &layout);
      nir_opt_dce(frag);
   }
   pco_postprocess_nir(ctx, vert, &v);
   if (specialization && specialization->mesh_inputs &&
       nir_shader_intrinsics_pass(vert, native_replace_fixed_fetch, nir_metadata_control_flow,
                                  (void *)specialization->mesh_inputs)) {
      nir_opt_copy_prop(vert);
      nir_opt_dce(vert);
   }
   nir_shader *alternative = NULL;
   pco_postprocess_nir_with_alternative(ctx, frag, &f,
                                        specialization && usage.fragment ? &alternative : NULL);
   nir_shader_intrinsics_pass(frag, native_color_output_base, nir_metadata_control_flow, NULL);
   if (geom)
      geom->options = geometry->options;
   if (setup_io(vert, raster, frag, &v, output, &f)) {
      if (geom)
         v.common.vtxins++;
      if (!fragment_ssbos && !fragment_images) {
         /* The pixel program always transfers at least one shared word. */
         f.common.shareds = usage.fragment || fragment_constant_dwords || fragment_ubos ?
            fragment_end : (depth_clamp ? 3 : 1);
      }
      if (BITSET_TEST(frag->info.system_values_read, SYSTEM_VALUE_FRONT_FACE))
         reserve(&f.common.sys_vals[SYSTEM_VALUE_FRONT_FACE], &f.common.shareds, 1);
      if (f.fs.blend_consts_needed)
         reserve(&f.fs.blend_consts, &f.common.shareds, PVR_NATIVE_BLEND_CONSTANT_DWORDS);
      native_fragment_tiles(&f);
      reserve(&f.common.spill_info, &f.common.shareds, PVR_NATIVE_SPILL_DWORDS);
      if (frag->scratch_size)
         reserve(&f.common.scratch_info, &f.common.shareds, PVR_NATIVE_SPILL_DWORDS);
      if (preload_literals) {
         f.common.fs_literals.start = f.common.shareds;
         f.common.fs_literal_capacity = MIN2(PCO_MAX_FS_LITERAL_DWORDS, PVR_NATIVE_FRAGMENT_LITERAL_DWORDS);
         if (v.common.shareds < 128) {
            v.common.fs_literals.start = v.common.shareds;
            v.common.fs_literal_capacity = MIN2(PCO_DEFAULT_LITERAL_DWORDS, 128 - v.common.shareds);
         }
      }
      *vs = pco_compile_shader(ctx, vert, &v, scratch);
      if (geom)
         *gs = pco_compile_shader(ctx, geom, &g, scratch);
      *fs = pco_compile_shader(ctx, frag, &f, scratch);
      if (*fs && alternative && pco_shader_data(*fs)->common.temps >= 24) {
         pco_schedule_fragment_alternative(alternative);
         nir_shader_intrinsics_pass(alternative, native_color_output_base, nir_metadata_control_flow, NULL);
         pco_shader *scheduled = pco_compile_shader(ctx, alternative, &f, scratch);
         if (scheduled && pco_prefer_lower_pressure(*fs, scheduled)) {
            *fs = scheduled;
            frag = alternative;
         }
      }
   }
   bool ok = *vs && *fs && (!geom || *gs);
   if (ok) {
      if (resources) {
         *resources = (struct pvr_native_shader_resources){
            .textures = usage, .arrays = arrays, .gathers = gathers, .vertex_ubos = vertex_ubos,
            .depth_clamp = depth_clamp,
            .geometry_ubos = geometry_ubos, .geometry_segmented = geometry_segmented,
            .geometry_textures = geometry_textures, .geometry_arrays = geometry_arrays,
            .geometry_gathers = geometry_gathers, .geometry_texture_base = geometry_texture_base,
            .geometry_array_base = geometry_array_base, .geometry_gather_base = geometry_gather_base,
            .geometry_instanced = geometry_instanced, .bounded_geometry_replay = bounded_geometry_replay,
            .geometry_vertices = geom ? geom->info.gs.vertices_out : 0,
            .fragment_ubos = fragment_ubos,
            .vertex_ssbos = vertex_ssbos, .fragment_ssbos = fragment_ssbos,
            .vertex_image_end = vertex_image_end, .fragment_image_end = fragment_image_end,
         };
         memcpy(resources->vertex_images, vertex_image_locations, sizeof(vertex_image_locations));
         memcpy(resources->fragment_images, fragment_image_locations, sizeof(fragment_image_locations));
      }
      if (v.vs.xfb_info)
         ralloc_steal(*vs, v.vs.xfb_info);
      native_finish_graphics_stage(*vs, mem_ctx);
      native_finish_graphics_stage(*fs, mem_ctx);
      if (geom) {
         if (g.vs.xfb_info)
            ralloc_steal(*gs, g.vs.xfb_info);
         native_finish_graphics_stage(*gs, mem_ctx);
      }
   } else {
      dump_failed_pair(vert, frag, vertex_constant_dwords, "shader layout or code generation");
      *vs = *fs = NULL;
      if (gs)
         *gs = NULL;
   }
   ralloc_free(scratch);
   return ok;
}

struct native_graphics_compile_job {
   pco_ctx *ctx;
   const nir_shader *vertex, *geometry, *fragment;
   bool geometry_query, ordered_xfb, layered, depth_clamp;
   const enum pipe_format *attributes;
   unsigned vertex_constant_dwords, fragment_constant_dwords;
   const struct pipe_blend_state *blend;
   const struct pvr_native_color_layout *color;
   int texture_alpha;
   bool normalized_samples;
   struct pvr_native_sampler_modes sampler_modes;
   uint32_t single_level_filter;
   const struct pvr_native_shadow_state *shadow;
   bool clip_halfz, points, flip_point_coord;
   float fixed_point_size;
   const struct pipe_poly_stipple *stipple;
   const struct pvr_native_specialization *specialization;
   bool preload_literals;
   void *mem_ctx;
   pco_shader **vs, **gs, **fs;
   struct pvr_native_shader_resources *resources;
   bool result;
};

static void native_graphics_compile_job(void *data)
{
   struct native_graphics_compile_job *j = data;
   j->result = native_compile_graphics(j->ctx, j->vertex, j->geometry, j->fragment,
      j->geometry_query, j->ordered_xfb, j->layered, j->depth_clamp, j->attributes,
      j->vertex_constant_dwords, j->fragment_constant_dwords, j->blend, j->color,
      j->texture_alpha, j->normalized_samples, j->sampler_modes, j->single_level_filter,
      j->shadow, j->clip_halfz, j->points, j->flip_point_coord, j->fixed_point_size,
      j->stipple, j->specialization, j->preload_literals, j->mem_ctx, j->vs, j->gs,
      j->fs, j->resources);
}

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
                             struct pvr_native_shader_resources *resources)
{
   struct native_graphics_compile_job job = {
      .ctx = ctx, .vertex = vertex, .geometry = geometry, .fragment = fragment,
      .geometry_query = geometry_query, .ordered_xfb = ordered_xfb, .layered = layered,
      .depth_clamp = depth_clamp, .attributes = attributes,
      .vertex_constant_dwords = vertex_constant_dwords, .fragment_constant_dwords = fragment_constant_dwords,
      .blend = blend, .color = color, .texture_alpha = texture_alpha,
      .normalized_samples = normalized_samples, .sampler_modes = sampler_modes,
      .single_level_filter = single_level_filter, .shadow = shadow, .clip_halfz = clip_halfz,
      .points = points, .flip_point_coord = flip_point_coord, .fixed_point_size = fixed_point_size,
      .stipple = stipple, .specialization = specialization, .preload_literals = preload_literals,
      .mem_ctx = mem_ctx, .vs = vs, .gs = gs, .fs = fs, .resources = resources,
   };
   pco_run_on_compiler(ctx, native_graphics_compile_job, &job);
   return job.result;
}

bool pvr_native_compile_pair(pco_ctx *ctx, const nir_shader *vertex, const nir_shader *fragment,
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
                             struct pvr_native_shader_resources *resources)
{
   return pvr_native_compile_graphics(ctx, vertex, NULL, fragment, false, false, false, false, attributes,
      vertex_constant_dwords, fragment_constant_dwords, blend, color,
      texture_alpha, normalized_samples, sampler_modes, single_level_filter, shadow, clip_halfz, points,
      flip_point_coord, fixed_point_size, stipple, specialization, preload_literals,
      mem_ctx, vs, NULL, fs, resources);
}

pco_shader *
pvr_native_compile_shared_init(pco_ctx *ctx, const struct _pco_cs_data *shared,
                               unsigned usc_slots)
{
   pco_data data = {
      .cs.shmem = shared->shmem,
      .common.uses.usclib = true,
   };
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, pco_nir_options(),
                                                  "init compute shared memory");
   if (shared->zero_shmem)
      usclib_zero_init_wg_mem(&b, nir_imm_int(&b, shared->shmem.count));
   if (shared->zero_global_shmem) {
      for (unsigned i = 0; i < ARRAY_SIZE(shared->workgroup_size); i++)
         b.shader->info.workgroup_size[i] = shared->workgroup_size[i];
      nir_def *slot = pco_shared_spill_offset(&b, shared->global_shmem_bytes, usc_slots);
      nir_def *base = nir_load_preamble(&b, 2, 32, .base = shared->global_shmem_base);
      nir_def *address = nir_uadd64_32(&b, nir_channel(&b, base, 0), nir_channel(&b, base, 1), slot);
      nir_def *zero = nir_imm_zero(&b, 4, 32);
      nir_variable *index = nir_local_variable_create(b.impl, glsl_uint_type(), "shared_clear_offset");
      nir_store_var(&b, index, nir_imm_int(&b, 0), 1);
      nir_push_loop(&b);
      nir_def *offset = nir_load_var(&b, index);
      nir_break_if(&b, nir_uge_imm(&b, offset, shared->global_shmem_bytes));
      nir_def *addr = nir_uadd64_32(&b, nir_channel(&b, address, 0),
                                    nir_channel(&b, address, 1), offset);
      nir_store_global_2x32(&b, zero, addr, .write_mask = 0xf, .align_mul = 16);
      nir_store_var(&b, index, nir_iadd_imm(&b, offset, 16), 1);
      nir_pop_loop(&b, NULL);
   }
   nir_jump(&b, nir_jump_return);

   pco_preprocess_nir(ctx, b.shader);
   pco_lower_nir(ctx, b.shader, &data);
   pco_postprocess_nir(ctx, b.shader, &data);
   pco_shader *shader = pco_compile_shader(ctx, b.shader, &data, NULL);
   if (shader)
      ralloc_steal(shader, b.shader);
   else
      ralloc_free(b.shader);
   return shader;
}

pco_shader *
pvr_native_compile_compute(pco_ctx *ctx, const nir_shader *shader,
                            struct pvr_native_compute_resources *resources,
                            unsigned local_mem_dwords)
{
   if (!shader || shader->info.stage != MESA_SHADER_COMPUTE ||
       shader->info.workgroup_size_variable)
      return NULL;

   nir_shader *nir = nir_shader_clone(NULL, shader);
   if (!nir)
      return NULL;
   pco_binding_data *bindings =
      rzalloc_array(nir, pco_binding_data, native_compute_bindings);
   if (!bindings) {
      ralloc_free(nir);
      return NULL;
   }
   memset(resources, 0xff, sizeof(*resources));
   pco_data data = {.cs.local_mem_dwords = local_mem_dwords};
   data.common.desc_sets[0] = (pco_descriptor_set_data){
      .used = true, .bindings = bindings,
      .binding_count = native_compute_bindings,
   };
   data.common.robust_buffer_access = true;
   data.common.native_texture_fetch = true;
   struct native_compute_bindings state = {
      .data = &data, .bindings = bindings, .resources = resources, .valid = true,
   };

   nir_lower_tex(nir, &(nir_lower_tex_options){.lower_tg4_offsets = true, .lower_invalid_implicit_lod = true});
   native_lower_sampler_offsets(nir);
   if (!native_textures(nir, &resources->textures, &resources->arrays, &resources->gathers)) {
      ralloc_free(nir);
      return NULL;
   }
   pco_preprocess_nir(ctx, nir);
   nir_opt_constant_folding(nir);
   native_prepare_indexed_ubos(nir, &state);
   nir_shader_intrinsics_pass(nir, native_lower_compute_buffer, nir_metadata_control_flow, &state);
   nir_shader_intrinsics_pass(nir, native_lower_storage_image, nir_metadata_control_flow, &state);
   if (!state.valid) {
      ralloc_free(nir);
      return NULL;
   }

   pco_lower_nir(ctx, nir, &data);
   native_setup_point_sampler(&data);
   if (resources->textures) {
      unsigned slots = util_last_bit(resources->textures);
      data.common.shareds = ALIGN_POT(data.common.shareds, 4);
      resources->texture_base = data.common.shareds;
      resources->array_base = resources->texture_base + slots * PVR_NATIVE_TEXTURE_STATE_DWORDS;
      resources->compare_base = resources->array_base + util_bitcount(resources->arrays);
      data.common.shareds = resources->compare_base + 2 * slots;
      resources->gather_base = align(data.common.shareds, 4);
      if (resources->gathers)
         data.common.shareds = resources->gather_base + util_bitcount(resources->gathers) * PVR_NATIVE_SAMPLER_STATE_DWORDS;
      struct native_texture_layout textures = {
         .base = resources->texture_base, .array_base = resources->array_base,
         .arrays = resources->arrays, .compare_base = resources->compare_base, .compute = true,
         .gathers = resources->gathers, .gather_base = resources->gather_base,
      };
      nir_shader_intrinsics_pass(nir, lower_texture_state, nir_metadata_control_flow, &textures);
   }
   pco_postprocess_nir(ctx, nir, &data);
   if (BITSET_TEST(nir->info.system_values_read, SYSTEM_VALUE_LOCAL_INVOCATION_INDEX))
      reserve(&data.common.sys_vals[SYSTEM_VALUE_LOCAL_INVOCATION_INDEX], &data.common.vtxins, 1);
   static const gl_system_value coeff_sysvals[] = {SYSTEM_VALUE_WORKGROUP_ID, SYSTEM_VALUE_NUM_WORKGROUPS};
   for (unsigned i = 0; i < ARRAY_SIZE(coeff_sysvals); i++) {
      unsigned sysval = coeff_sysvals[i];
      if (BITSET_TEST(nir->info.system_values_read, sysval)) {
         data.common.coeffs = ALIGN_POT(data.common.coeffs, 2);
         reserve(&data.common.sys_vals[sysval], &data.common.coeffs, 3);
      }
   }
   reserve(&data.cs.shmem, &data.common.coeffs, DIV_ROUND_UP(nir->info.shared_size, 4));
   data.cs.zero_shmem = nir->info.zero_initialize_shared_memory;

   if (data.common.scratch)
      reserve(&data.common.scratch_info, &data.common.shareds, 3);

   if (data.common.shareds > PVR_NATIVE_COMPUTE_SHARED_DWORDS ||
       (local_mem_dwords && data.common.coeffs + data.common.shareds > local_mem_dwords)) {
      ralloc_free(nir);
      return NULL;
   }

   pco_shader *compiled = pco_compile_shader(ctx, nir, &data, NULL);
   if (compiled)
      ralloc_steal(compiled, nir);
   else
      ralloc_free(nir);
   return compiled;
}
