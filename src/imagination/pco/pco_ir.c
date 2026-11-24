/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/*
 * Copyright (c) 2026 Shawn Chain (Expej modifications)
 */

/**
 * \file pco_ir.c
 *
 * \brief PCO IR-specific functions.
 */

#include "pco.h"
#include "pco_builder.h"
#include "pco_internal.h"
#include "util/u_math.h"

#include <stdbool.h>
#include <stdio.h>
#include <string.h>

static bool direct_sample_state(pco_ref ref)
{
   return pco_ref_is_reg(ref) && pco_ref_get_reg_class(ref) == PCO_REG_CLASS_SHARED &&
          pco_ref_get_bits(ref) == 32 && pco_ref_get_chans(ref) == 4 &&
          !pco_ref_has_mods_set(ref) && pco_ref_get_reg_index(ref) <= 252 &&
          !(pco_ref_get_reg_index(ref) % 4);
}

static bool direct_coefficients(pco_ref ref)
{
   return pco_ref_is_reg(ref) && pco_ref_get_reg_class(ref) == PCO_REG_CLASS_COEFF &&
          pco_ref_get_bits(ref) == 32 && !pco_ref_has_mods_set(ref);
}

static const pco_instr *interpolated_component(pco_instr **defs, pco_ref ref,
                                               unsigned *component)
{
   while (pco_ref_is_ssa(ref) && !pco_ref_has_mods_set(ref) &&
          pco_ref_get_bits(ref) == 32 && *component < pco_ref_get_chans(ref)) {
      const pco_instr *def = defs[ref.val];
      if (!def || (pco_instr_has_exec_cnd(def) && pco_instr_mod_is_set(def, PCO_OP_MOD_EXEC_CND)))
         return NULL;
      switch (def->op) {
      case PCO_OP_DITRP:
         return def;
      case PCO_OP_COMP:
         if (!pco_ref_is_imm(def->src[1]))
            return NULL;
         *component += pco_ref_get_imm(def->src[1]);
         ref = def->src[0];
         break;
      case PCO_OP_VEC: {
         unsigned index = 0;
         for (; index < def->num_srcs; index++) {
            unsigned channels = pco_ref_get_chans(def->src[index]);
            if (*component < channels)
               break;
            *component -= channels;
         }
         if (index == def->num_srcs)
            return NULL;
         ref = def->src[index];
         break;
      }
      case PCO_OP_MOV:
         ref = def->src[0];
         break;
      default:
         return NULL;
      }
   }
   return NULL;
}

static pco_func *native_interpolation_func(pco_shader *shader, bool entry_only)
{
   if (shader->stage != MESA_SHADER_FRAGMENT || !shader->data.fs.native_iterated_sampling ||
       shader->data.fs.rasterization_samples != 1 ||
       !list_is_singular(&shader->funcs))
      return NULL;
   pco_func *func = pco_entrypoint(shader);
   if (list_is_empty(&func->body) || (!entry_only && !list_is_singular(&func->body)) ||
       pco_cf_node_head(&func->body)->type != PCO_CF_NODE_TYPE_BLOCK)
      return NULL;
   return func;
}

/* A pair of immutable SSA words needs to be packed only once. Restrict
 * reuse to the same basic block so its first definition dominates the read.
 */
static bool reuse_sample_xy(pco_instr **defs, pco_ref *coord,
                            const pco_instr **previous)
{
   if (!pco_ref_is_ssa(*coord) || pco_ref_has_mods_set(*coord))
      return false;

   const pco_instr *vec = defs[coord->val];
   if (!vec || vec->op != PCO_OP_VEC || vec->num_srcs != 2 ||
       !pco_refs_are_equal(*coord, vec->dest[0], true) ||
       pco_ref_get_bits(*coord) != 32 || pco_ref_get_chans(*coord) != 2 ||
       pco_instr_mod_is_set(vec, PCO_OP_MOD_EXEC_CND))
      return false;

   for (unsigned i = 0; i < 2; i++) {
      pco_ref src = vec->src[i];
      if (!pco_ref_is_ssa(src) || pco_ref_has_mods_set(src) ||
          pco_ref_get_bits(src) != 32 || pco_ref_get_chans(src) != 1)
         return false;
   }

   const pco_instr *first = *previous;
   if (first && pco_refs_are_equal(first->src[0], vec->src[0], false) &&
       pco_refs_are_equal(first->src[1], vec->src[1], false)) {
      if (coord->val == first->dest[0].val)
         return false;
      coord->val = first->dest[0].val;
      return true;
   }

   *previous = vec;
   return false;
}

/* Reuse packed coordinates or fuse direct interpolation into the read. */
static bool pco_fuse_iterated_sampling(pco_shader *shader)
{
   pco_func *func = native_interpolation_func(shader, true);
   if (!func)
      return false;

   pco_instr **defs = rzalloc_array(NULL, pco_instr *, func->next_ssa);
   const pco_instr *previous_xy = NULL;
   bool progress = false;
   /* Both interpolation and sampling precede any branch. The first block's
    * local SSA definitions also dominate every use considered for XY reuse. */
   pco_block *entry = pco_cf_node_as_block(pco_cf_node_head(&func->body));
   pco_foreach_instr_in_block_safe (sample, entry) {
      pco_foreach_instr_dest_ssa (dest, sample)
         defs[dest->val] = sample;
      if (sample->op != PCO_OP_SMP ||
          pco_instr_mod_is_set(sample, PCO_OP_MOD_EXEC_CND) ||
          pco_instr_get_atom(sample) || pco_instr_get_olchk(sample) || pco_instr_get_end(sample) ||
          pco_instr_get_dim(sample) != PCO_DIM_2D ||
          !pco_instr_get_fcnorm(sample) || pco_instr_get_proj(sample) ||
          pco_instr_get_nncoords(sample) || pco_instr_get_lod_mode(sample) != PCO_LOD_MODE_NORMAL ||
          pco_instr_get_pplod(sample) || pco_instr_get_tao(sample) || pco_instr_get_soo(sample) ||
          pco_instr_get_sno(sample) || pco_instr_get_wrt(sample) ||
          pco_instr_get_array(sample) || pco_instr_get_integer(sample) || pco_instr_get_f16(sample) ||
          pco_instr_get_sb_mode(sample) != PCO_SB_MODE_NONE ||
          pco_instr_get_mcu_cache_mode_ld(sample) != PCO_MCU_CACHE_MODE_LD_NORMAL ||
          pco_instr_get_schedswap(sample) != PCO_SCHEDSWAP_NONE || !pco_ref_is_null(sample->src[4]) ||
          !direct_sample_state(sample->src[1]) || !direct_sample_state(sample->src[3]) ||
          pco_ref_get_bits(sample->dest[0]) != 32 || pco_ref_has_mods_set(sample->dest[0]) ||
          pco_ref_get_chans(sample->src[2]) != 2)
         continue;

      progress |= reuse_sample_xy(defs, &sample->src[2], &previous_xy);
      unsigned x = 0, y = 1;
      const pco_instr *iter = interpolated_component(defs, sample->src[2], &x);
      if (!iter || interpolated_component(defs, sample->src[2], &y) != iter || y != x + 1 ||
          pco_instr_get_itr_mode(iter) != PCO_ITR_MODE_PIXEL ||
          pco_instr_get_f16(iter) || pco_instr_get_sat(iter) ||
          !direct_coefficients(iter->src[1]) || !direct_coefficients(iter->src[2]))
         continue;
      if (pco_ref_get_coeff(iter->src[1]) + x * 4 > 248 ||
          pco_ref_get_coeff(iter->src[2]) > 252)
         continue;
      pco_ref coeff = pco_ref_chans(pco_ref_offset(iter->src[1], x * 4), 8);

      pco_builder b = pco_builder_create(func, pco_cursor_before_instr(sample));
      pco_instr *fused = pco_itrsmp(&b, sample->dest[0], sample->src[0], coeff, iter->src[2],
                                   sample->src[1], sample->src[3], sample->src[5],
                                   .sched = PCO_SCHED_WDF);
      if (pco_ref_is_ssa(sample->dest[0]))
         defs[sample->dest[0].val] = fused;
      pco_instr_delete(sample);
      progress = true;
   }
   ralloc_free(defs);
   return progress;
}

/* Accept only scalar UBO and literal reads initialized by the draw's PDS. */
static bool pco_is_draw_uniform_word(const pco_common_data *data, pco_ref ref)
{
   if (!pco_ref_is_reg(ref) || pco_ref_get_reg_class(ref) != PCO_REG_CLASS_SHARED ||
       pco_ref_get_bits(ref) != 32 || pco_ref_get_chans(ref) != 1 ||
       !pco_ref_mods_are_equal(ref, pco_ref_null()))
      return false;

   const unsigned index = pco_ref_get_reg_index(ref);
   const pco_range literals = data->fs_literals;
   if (index >= literals.start && index - literals.start < literals.count)
      return true;

   for (unsigned i = 0; i < data->num_ubo_preloads; ++i) {
      const pco_ubo_preload *range = &data->ubo_preloads[i];
      if (index >= range->start && index - range->start < range->count)
         return true;
   }

   return false;
}

/* The descriptor PDS uploads each UBO range before launching the
 * secondary USC. Reuse a loaded word only when its sole reader is the
 * product that replaces it and no SHARED write exists in the main shader.
 */
static bool
can_overwrite_product_inputs(const pco_common_data *data, pco_block *block,
                             pco_instr *const *products, const pco_ref *inputs,
                             unsigned count)
{
   for (unsigned i = 0; i < count; ++i) {
      unsigned word = pco_ref_get_reg_index(inputs[i]);
      bool loaded = false;
      for (unsigned j = 0; j < data->num_ubo_preloads; ++j) {
         const pco_ubo_preload *range = &data->ubo_preloads[j];
         if (word >= range->start && word - range->start < range->count) {
            loaded = true;
            break;
         }
      }
      if (!loaded)
         return false;

      pco_foreach_instr_in_block (instr, block) {
         if (instr == products[i])
            continue;
         pco_foreach_instr_src (src, instr) {
            if ((pco_ref_is_reg(*src) || pco_ref_is_idx_reg(*src)) &&
                pco_ref_get_reg_class(*src) == PCO_REG_CLASS_SHARED &&
                ((pco_instr_has_rpt(instr) && pco_instr_get_rpt(instr) != 1) ||
                 pco_refs_are_overlapping_regs(*src, inputs[i])))
               return false;
         }
      }
   }
   return true;
}

static bool pco_extract_uniform_products(pco_shader *shader)
{
   enum { product_count = 3 };
   pco_common_data *data = &shader->data.common;
   const pco_fs_data *fs = &shader->data.fs;
   if (shader->stage != MESA_SHADER_FRAGMENT || shader->is_internal ||
       !data->num_ubo_preloads || data->shareds > 128 - product_count ||
       fs->rasterization_samples != 1 || fs->uses.phase_change ||
       shader->nir->info.float_controls_execution_mode ||
       !list_is_singular(&shader->funcs))
      return false;

   pco_func *entry = pco_entrypoint(shader);
   pco_block *block = pco_func_first_block(entry);
   if (!block || !list_is_singular(&entry->body))
      return false;

   pco_instr *products[product_count];
   unsigned count = 0;
   pco_foreach_instr_in_block (instr, block) {
      pco_foreach_instr_dest (dest, instr) {
         if ((pco_ref_is_reg(*dest) || pco_ref_is_idx_reg(*dest)) &&
             pco_ref_get_reg_class(*dest) == PCO_REG_CLASS_SHARED)
            return false;
      }

      if (instr->op != PCO_OP_FMUL || !pco_instr_has_default_exec(instr) ||
          pco_instr_get_rpt(instr) != 1 || pco_instr_get_olchk(instr) ||
          pco_instr_get_atom(instr) || pco_instr_get_end(instr) ||
          pco_instr_get_sat(instr) || !pco_ref_is_ssa(instr->dest[0]) ||
          pco_ref_get_chans(instr->dest[0]) != 1 ||
          pco_ref_get_bits(instr->dest[0]) != 32 ||
          !pco_is_draw_uniform_word(data, instr->src[0]) ||
          !pco_is_draw_uniform_word(data, instr->src[1]))
         continue;

      if (count == product_count)
         return false;
      products[count++] = instr;
   }
   if (count != product_count)
      return false;

   pco_ref shared;
   unsigned common_index[product_count];
   unsigned matched = 0;
   for (int slot = 1; slot >= 0; --slot) {
      shared = products[0]->src[slot];
      for (matched = 0; matched < count; ++matched) {
         if (pco_refs_are_equal(products[matched]->src[1], shared, true))
            common_index[matched] = 1;
         else if (pco_refs_are_equal(products[matched]->src[0], shared, true))
            common_index[matched] = 0;
         else
            break;
      }
      if (matched == count)
         break;
   }
   if (matched != count)
      return false;

   const bool shared_rhs = common_index[0] == 1 && common_index[1] == 1 &&
                           common_index[2] == 1;

   pco_ref inputs[product_count];
   for (unsigned i = 0; i < count; ++i)
      inputs[i] = products[i]->src[1 - common_index[i]];
   bool overwrite = can_overwrite_product_inputs(data, block, products,
                                                  inputs, count);

   /* Keep the optional comparison threshold in the same literal DMA.
    * Allocate it before the preamble's outputs so the ranges do not overlap.
    */
   pco_range *literals = &data->fs_literals;
   if (literals->count < PCO_DEFAULT_LITERAL_DWORDS &&
       literals->start + literals->count == data->shareds &&
       data->shareds < 128 - product_count) {
      data->fs_literal_values[literals->count++] = fui(0.9f);
      data->shareds++;
   }

   pco_shader *preamble = pco_shader_create(shader->ctx, shader->nir, shader);
   preamble->is_internal = true;
   pco_func *func = pco_func_create(preamble, PCO_FUNC_TYPE_ENTRYPOINT, 0);
   pco_block *preamble_block = pco_block_create(func);
   preamble_block->cf_node.parent = &func->cf_node;
   list_addtail(&preamble_block->cf_node.link, &func->body);
   pco_builder b = pco_builder_create(func, pco_cursor_after_block(preamble_block));
   pco_ref internal = pco_ref_hwreg(0, PCO_REG_CLASS_INTERN);
   pco_ref sources[product_count][2];
   pco_ref outputs[product_count];
   for (unsigned i = 0; i < count; ++i) {
      pco_instr *product = products[i];
      sources[i][0] = product->src[0];
      sources[i][1] = product->src[1];
      pco_ref dest = overwrite ? inputs[i] :
         pco_ref_hwreg(data->shareds++, PCO_REG_CLASS_SHARED);
      outputs[i] = dest;

      pco_foreach_instr_in_block (instr, block) {
         pco_foreach_instr_src_ssa (src, instr) {
            if (src->val == product->dest[0].val) {
               src->type = dest.type;
               src->reg_class = dest.reg_class;
               src->val = dest.val;
            }
         }
      }
      pco_instr_delete(product);
   }

   /* SHARED uses S0/S3 and INTL0 uses S1/S4. When the right operand
    * varies, copy each one in turn and keep both FP32 operand positions.
    */
   if (shared_rhs) {
      pco_mbyp(&b, internal, shared);
      pco_fmul_pair(&b, outputs[0], outputs[1],
                    sources[0][0], internal, sources[1][0], internal);
      pco_fmul(&b, outputs[2], sources[2][0], internal, .end = true);
   } else {
      for (unsigned i = 0; i < count; ++i) {
         pco_mbyp(&b, internal, sources[i][1]);
         pco_fmul(&b, outputs[i], sources[i][0], internal, .end = i + 1 == count);
      }
   }

   shader->uniform_preamble = preamble;
   return true;
}

static bool pco_is_coordinate_scale_literal(const pco_common_data *data, pco_ref ref)
{
   if (!pco_ref_is_reg(ref) || pco_ref_get_bits(ref) != 32 ||
       !pco_ref_is_scalar(ref) || !pco_ref_mods_are_equal(ref, pco_ref_null()))
      return false;
   if (pco_ref_get_reg_class(ref) == PCO_REG_CLASS_CONST)
      return true;
   const pco_range literals = data->fs_literals;
   return pco_ref_get_reg_class(ref) == PCO_REG_CLASS_SHARED &&
          ref.val >= literals.start && ref.val - literals.start < literals.count;
}

static pco_ref *coordinate_scale_use(pco_block *block, pco_instr *product)
{
   pco_instr *sum = NULL;
   pco_ref *use = NULL;
   pco_foreach_instr_in_block (i, block) {
      pco_foreach_instr_src_ssa (src, i) {
         if (src->val != product->dest[0].val)
            continue;
         if (use || i->op != PCO_OP_FADD || !pco_ref_is_ssa(i->dest[0]))
            return NULL;
         sum = i;
         use = src;
      }
   }
   if (!sum)
      return NULL;

   pco_foreach_instr_in_block (i, block) {
      if (i->op != PCO_OP_VEC || i->num_srcs != 2 || !pco_ref_is_ssa(i->dest[0]))
         continue;
      pco_foreach_instr_src_ssa (src, i) {
         if (src->val != sum->dest[0].val)
            continue;
         pco_foreach_instr_in_block (sample, block)
            if (sample->op == PCO_OP_SMP && pco_ref_is_ssa(sample->src[2]) &&
                sample->src[2].val == i->dest[0].val)
               return use;
      }
   }
   return NULL;
}

/* Preserve separately rounded arithmetic while moving two scales that
 * share the same preloaded coefficient out of the fragment program.
 */
static bool pco_extract_coordinate_scales(pco_shader *shader)
{
   enum { scale_count = 2 };
   pco_common_data *data = &shader->data.common;
   if (shader->stage != MESA_SHADER_FRAGMENT || shader->is_internal ||
       shader->uniform_preamble || !data->num_ubo_preloads ||
       data->shareds > 128 - scale_count || shader->data.fs.rasterization_samples != 1 ||
       shader->data.fs.uses.phase_change || shader->nir->info.float_controls_execution_mode ||
       pvr_get_packed_bvnc(shader->ctx->dev_info) != PVR_BVNC_PACK(36, 56, 104, 183) ||
       !list_is_singular(&shader->funcs))
      return false;

   pco_func *entry = pco_entrypoint(shader);
   pco_block *block = pco_func_first_block(entry);
   if (!block || entry->next_ssa > 1024 || !list_is_singular(&entry->body))
      return false;

   pco_instr *products[scale_count];
   pco_ref *uses[scale_count];
   unsigned count = 0;
   pco_foreach_instr_in_block (i, block) {
      pco_foreach_instr_dest (dest, i)
         if ((pco_ref_is_reg(*dest) || pco_ref_is_idx_reg(*dest)) &&
             pco_ref_get_reg_class(*dest) == PCO_REG_CLASS_SHARED)
            return false;
      if (i->op != PCO_OP_FMUL || !pco_instr_has_default_exec(i) ||
          pco_instr_get_rpt(i) != 1 || pco_instr_get_atom(i) ||
          pco_instr_get_end(i) || pco_instr_get_olchk(i) || pco_instr_get_sat(i) ||
          !pco_ref_is_ssa(i->dest[0]) || !pco_ref_is_scalar(i->dest[0]) ||
          pco_ref_get_bits(i->dest[0]) != 32 ||
          !pco_is_coordinate_scale_literal(data, i->src[0]) ||
          pco_is_coordinate_scale_literal(data, i->src[1]) ||
          !pco_is_draw_uniform_word(data, i->src[1]))
         continue;
      pco_ref *use = coordinate_scale_use(block, i);
      if (!use)
         continue;
      if (count == scale_count ||
          (count && !pco_refs_are_equal(i->src[1], products[0]->src[1], true)))
         return false;
      uses[count] = use;
      products[count++] = i;
   }
   if (count != scale_count)
      return false;

   pco_shader *preamble = pco_shader_create(shader->ctx, shader->nir, shader);
   preamble->is_internal = true;
   pco_func *func = pco_func_create(preamble, PCO_FUNC_TYPE_ENTRYPOINT, 0);
   pco_block *preamble_block = pco_block_create(func);
   preamble_block->cf_node.parent = &func->cf_node;
   list_addtail(&preamble_block->cf_node.link, &func->body);
   pco_builder b = pco_builder_create(func, pco_cursor_after_block(preamble_block));
   pco_ref internal = pco_ref_hwreg(0, PCO_REG_CLASS_INTERN);
   pco_mbyp(&b, internal, products[0]->src[1]);
   for (unsigned i = 0; i < count; ++i) {
      const pco_ref dest = pco_ref_hwreg(data->shareds++, PCO_REG_CLASS_SHARED);
      pco_fmul(&b, dest, products[i]->src[0], internal, .end = i + 1 == count);
      uses[i]->type = dest.type;
      uses[i]->reg_class = dest.reg_class;
      uses[i]->val = dest.val;
      pco_instr_delete(products[i]);
   }

   /* Plain FP32 addition is commutative. The shared bank is available
    * directly at S0, while placing it at S1 would require a TEMP copy.
    */
   pco_foreach_instr_in_block (i, block) {
      if (i->op != PCO_OP_FADD || !pco_ref_is_ssa(i->src[0]) ||
          pco_ref_get_bits(i->src[0]) != 32 || !pco_ref_is_scalar(i->src[0]) ||
          !pco_ref_is_reg(i->src[1]) || !pco_ref_is_scalar(i->src[1]) ||
          pco_ref_get_bits(i->src[1]) != 32 ||
          pco_ref_get_reg_class(i->src[1]) != PCO_REG_CLASS_SHARED ||
          pco_ref_has_mods_set(i->src[0]) || pco_ref_has_mods_set(i->src[1]))
         continue;
      pco_ref vary = i->src[0];
      i->src[0] = i->src[1];
      i->src[1] = vary;
   }
   shader->uniform_preamble = preamble;
   return true;
}

/* The PDS and both USC phases must agree on moved SHARED indices. */
static bool relocate_uniform_word(pco_ref *ref, unsigned start, unsigned end,
                                  unsigned limit, unsigned repeat, bool apply)
{
   if ((!pco_ref_is_reg(*ref) && !pco_ref_is_idx_reg(*ref)) ||
       pco_ref_get_reg_class(*ref) != PCO_REG_CLASS_SHARED)
      return true;

   if (pco_ref_is_idx_reg(*ref) || repeat != 1)
      return false;
   unsigned first = pco_ref_get_reg_index(*ref);
   unsigned words = pco_ref_get_chans(*ref);
   if (first < start)
      return words <= start - first;
   if (first < end || first >= limit || words != 1 || pco_ref_get_bits(*ref) != 32)
      return false;

   if (apply)
      ref->val -= end - start;
   return true;
}

static bool relocate_uniform_words(pco_shader *shader, unsigned start,
                                   unsigned end, unsigned limit, bool apply)
{
   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_instr_in_func (instr, func) {
         unsigned repeat = pco_instr_has_rpt(instr) ? pco_instr_get_rpt(instr) : 1;
         pco_foreach_instr_src (src, instr)
            if (!relocate_uniform_word(src, start, end, limit, repeat, apply))
               return false;
         pco_foreach_instr_dest (dest, instr)
            if (!relocate_uniform_word(dest, start, end, limit, repeat, apply))
               return false;
      }
   }
   return true;
}

static void compact_uniform_spill_reservation(pco_shader *shader)
{
   pco_common_data *data = &shader->data.common;
   pco_range spill = data->spill_info;
   pco_range *literals = &data->fs_literals;
   if (data->spilled_temps || data->scratch_info.count || !spill.count ||
       data->shareds != literals->start + literals->count)
      return;

   const unsigned end = spill.start + spill.count;
   unsigned next = end;
   for (unsigned i = 0; i < data->num_ubo_preloads; ++i) {
      const pco_ubo_preload *range = &data->ubo_preloads[i];
      if (range->start != next)
         return;
      next += range->count;
   }
   if (next != literals->start)
      return;

   pco_shader *preamble = shader->uniform_preamble;
   if (!relocate_uniform_words(shader, spill.start, end, data->shareds, false) ||
       !relocate_uniform_words(preamble, spill.start, end, data->shareds, false))
      return;

   relocate_uniform_words(shader, spill.start, end, data->shareds, true);
   relocate_uniform_words(preamble, spill.start, end, data->shareds, true);
   for (unsigned i = 0; i < data->num_ubo_preloads; ++i)
      data->ubo_preloads[i].start -= spill.count;
   literals->start -= spill.count;
   data->shareds -= spill.count;
   data->spill_info = (pco_range){ 0 };
}

static bool uniform_program_uses_range(pco_shader *shader, pco_range range)
{
   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_instr_in_func (instr, func) {
         pco_foreach_instr_src (src, instr) {
            if ((!pco_ref_is_reg(*src) && !pco_ref_is_idx_reg(*src)) ||
                pco_ref_get_reg_class(*src) != PCO_REG_CLASS_SHARED)
               continue;
            if (pco_ref_is_idx_reg(*src) || pco_ref_get_bits(*src) != 32 ||
                (pco_instr_has_rpt(instr) && pco_instr_get_rpt(instr) != 1))
               return true;
            unsigned first = pco_ref_get_reg_index(*src);
            if (first < range.start + range.count &&
                range.start < first + pco_ref_get_chans(*src))
               return true;
         }
      }
   }
   return false;
}

/* The UBO DOUTD still uses the command buffer's descriptor metadata.
 * The separate static descriptor DMA is only needed for USC readers.
 */
static void prune_uniform_descriptor_uploads(pco_shader *shader)
{
   pco_common_data *data = &shader->data.common;
   for (unsigned i = 0; i < data->num_ubo_preloads; ++i) {
      pco_descriptor_set_data *set =
         &data->desc_sets[data->ubo_preloads[i].desc_set];
      if (set->range.count && !set->dynamic_range.count &&
          !uniform_program_uses_range(shader, set->range) &&
          !uniform_program_uses_range(shader->uniform_preamble, set->range))
         set->range.count = 0;
   }
}

static pco_instr *local_ssa_definition(pco_instr *before, pco_ref ref)
{
   assert(pco_ref_is_ssa(ref));
   for (pco_instr *i = pco_prev_instr(before); i; i = pco_prev_instr(i)) {
      pco_foreach_instr_dest_ssa (dest, i)
         if (dest->val == ref.val)
            return i;
   }
   return NULL;
}

static bool is_interpolated_coord(pco_instr *alu, pco_ref src)
{
   pco_instr *comp = local_ssa_definition(alu, src);
   if (!comp || comp->op != PCO_OP_COMP || !pco_ref_is_ssa(comp->src[0]))
      return false;
   const pco_instr *iter = local_ssa_definition(comp, comp->src[0]);
   return iter && (iter->op == PCO_OP_DITR || iter->op == PCO_OP_DITRP);
}

/* Give each sample its own pair of coordinate definitions. Contiguous SSA
 * destinations can coalesce into the sample's input before allocation.
 */
static bool pco_rematerialize_sample_coordinates(pco_shader *shader)
{
   if (shader->stage != MESA_SHADER_FRAGMENT || shader->is_internal ||
       !list_is_singular(&shader->funcs) ||
       pvr_get_packed_bvnc(shader->ctx->dev_info) != PVR_BVNC_PACK(36, 56, 104, 183))
      return false;
   pco_func *func = pco_entrypoint(shader);
   if (func->next_ssa > 1024 || !list_is_singular(&func->body) ||
       pco_cf_node_head(&func->body)->type != PCO_CF_NODE_TYPE_BLOCK)
      return false;
   pco_block *block = pco_func_first_block(func);
   pco_foreach_instr_in_block (i, block) {
      pco_foreach_instr_dest (dest, i)
         if (pco_ref_is_idx_reg(*dest) ||
             (pco_ref_is_reg(*dest) && pco_ref_get_reg_class(*dest) == PCO_REG_CLASS_SHARED))
            return false;
   }

   bool progress = false;
   pco_foreach_instr_in_block (sample, block) {
      if (sample->op != PCO_OP_SMP || !pco_instr_has_default_exec(sample) ||
          pco_instr_get_dim(sample) != PCO_DIM_2D || !pco_instr_get_fcnorm(sample) ||
          !pco_ref_is_ssa(sample->src[2]))
         continue;

      pco_instr *vec = pco_prev_instr(sample);
      if (!vec || vec->op != PCO_OP_VEC || vec->num_srcs != 2 ||
          !pco_ref_is_ssa(vec->dest[0]) || vec->dest[0].val != sample->src[2].val)
         continue;
      pco_builder b = pco_builder_create(func, pco_cursor_before_instr(vec));
      pco_foreach_instr_src_ssa (coord, vec) {
         pco_instr *alu = local_ssa_definition(vec, *coord);
         if (!alu || alu->op != PCO_OP_FADD ||
             !pco_instr_has_default_exec(alu) || pco_instr_get_rpt(alu) != 1 ||
             pco_instr_get_atom(alu) || pco_instr_get_end(alu) || pco_instr_get_olchk(alu) ||
             pco_ref_get_bits(alu->dest[0]) != 32 || !pco_ref_is_scalar(alu->dest[0]))
            continue;

         bool safe = true;
         pco_foreach_instr_src (src, alu) {
            if (pco_ref_is_ssa(*src)) {
               safe &= is_interpolated_coord(alu, *src);
            } else {
               safe &= pco_ref_is_reg(*src) &&
                       (pco_ref_get_reg_class(*src) == PCO_REG_CLASS_SHARED ||
                        pco_ref_get_reg_class(*src) == PCO_REG_CLASS_CONST);
            }
         }
         if (!safe)
            continue;

         pco_instr *clone = pco_instr_create(func, 1, alu->num_srcs);
         clone->op = alu->op;
         memcpy(clone->mod, alu->mod, sizeof(clone->mod));
         memcpy(clone->src, alu->src, alu->num_srcs * sizeof(*alu->src));
         clone->dest[0] = pco_ref_new_ssa_clone(func, alu->dest[0]);
         coord->val = clone->dest[0].val;
         pco_builder_insert_instr(&b, clone);
         progress = true;
      }
   }
   return progress;
}

static bool pairable_texture_read(const pco_instr *i)
{
   return i->op == PCO_OP_SMP && pco_instr_has_default_exec(i) &&
          pco_ref_is_ssa(i->dest[0]) && pco_instr_get_dim(i) == PCO_DIM_2D &&
          pco_instr_get_fcnorm(i) && !pco_instr_get_atom(i) &&
          !pco_instr_get_olchk(i) && !pco_instr_get_end(i) &&
          !pco_instr_get_wrt(i) && !pco_instr_get_sno(i) &&
          pco_instr_get_sb_mode(i) == PCO_SB_MODE_NONE &&
          pco_instr_get_mcu_cache_mode_ld(i) == PCO_MCU_CACHE_MODE_LD_NORMAL;
}

static bool pure_sample_arithmetic(const pco_instr *i)
{
   switch (i->op) {
   case PCO_OP_MOV: case PCO_OP_MOVI32: case PCO_OP_COMP: case PCO_OP_VEC:
   case PCO_OP_FABS: case PCO_OP_FNEG: case PCO_OP_FADD:
   case PCO_OP_FMUL: case PCO_OP_FMAD:
      break;
   default:
      return false;
   }
   if (i->num_dests != 1 || !pco_ref_is_ssa(i->dest[0]) ||
       !pco_instr_has_default_exec(i) ||
       (pco_instr_has_atom(i) && pco_instr_get_atom(i)) ||
       (pco_instr_has_olchk(i) && pco_instr_get_olchk(i)) ||
       (pco_instr_has_end(i) && pco_instr_get_end(i)))
      return false;
   pco_foreach_instr_src (src, i) {
      if (!pco_ref_is_ssa(*src) && !pco_ref_is_imm(*src) &&
          !(pco_ref_is_reg(*src) && (pco_ref_get_reg_class(*src) == PCO_REG_CLASS_CONST ||
                                     pco_ref_get_reg_class(*src) == PCO_REG_CLASS_SHARED)))
         return false;
   }
   return true;
}

/* Expose two independent reads before RA assigns physical registers to their
 * coordinates and results. Pull only the second read's SSA dependencies past
 * the first result's consumers. The normal backend still allocates both DRCs
 * and checks physical hazards before delaying either wait. */
static bool pair_ssa_texture_reads(pco_shader *shader)
{
   enum { max_ssa = 4096, window = 32 };
   pco_func *func = native_interpolation_func(shader, false);
   if (!func || func->next_ssa > max_ssa)
      return false;

   pco_instr *first = NULL, *between[window];
   unsigned count = 0;
   bool progress = false;
   pco_foreach_instr_in_func_safe (i, func) {
      if (!pairable_texture_read(i)) {
         if (first && count < window && pure_sample_arithmetic(i))
            between[count++] = i;
         else
            first = NULL;
         continue;
      }
      if (first) {
         BITSET_DECLARE(needed, max_ssa);
         BITSET_ZERO(needed);
         pco_foreach_instr_src_ssa (src, i)
            BITSET_SET(needed, src->val);
         bool move[window];
         bool consumes_first = false;
         for (unsigned n = count; n-- > 0;) {
            pco_instr *alu = between[n];
            move[n] = BITSET_TEST(needed, alu->dest[0].val);
            pco_foreach_instr_src_ssa (src, alu) {
               if (move[n])
                  BITSET_SET(needed, src->val);
               else if (src->val == first->dest[0].val)
                  consumes_first = true;
            }
         }
         if (!BITSET_TEST(needed, first->dest[0].val)) {
            if (consumes_first) {
               pco_instr *after = first;
               for (unsigned n = 0; n < count; ++n) {
                  if (move[n]) {
                     list_del(&between[n]->link);
                     list_add(&between[n]->link, &after->link);
                     after = between[n];
                  }
               }
               list_del(&i->link);
               list_add(&i->link, &after->link);
               progress = true;
            }
            first = NULL;
            continue;
         }
      }
      first = i;
      count = 0;
   }
   return progress;
}

struct uniform_value {
   pco_instr *instruction;
   pco_ref secondary;
   bool exported;
};

static bool vertex_uniform_alu(const pco_instr *i, const struct uniform_value *values,
                               unsigned input_words)
{
   switch (i->op) {
   case PCO_OP_FADD:
   case PCO_OP_FMUL:
   case PCO_OP_FMAD:
   case PCO_OP_FRSQ:
      break;
   default:
      return false;
   }
   if (!pco_instr_has_default_exec(i) || pco_instr_get_rpt(i) != 1 ||
       pco_instr_get_end(i) || pco_instr_get_atom(i) || pco_instr_get_olchk(i) ||
       i->num_dests != 1 || !pco_ref_is_ssa(i->dest[0]) ||
       !pco_ref_is_scalar(i->dest[0]) || pco_ref_get_bits(i->dest[0]) != 32)
      return false;
   pco_foreach_instr_src (src, i) {
      if (!pco_ref_is_scalar(*src) || pco_ref_get_bits(*src) != 32)
         return false;
      if (pco_ref_is_ssa(*src) && values[src->val].instruction)
         continue;
      if (pco_ref_is_reg(*src) &&
          (pco_ref_get_reg_class(*src) == PCO_REG_CLASS_CONST ||
           (pco_ref_get_reg_class(*src) == PCO_REG_CLASS_SHARED && src->val < input_words)))
         continue;
      return false;
   }
   return true;
}

/* Keep the original USC operations and operand modifiers, including fused
 * operations and hardware reciprocal square root. Only the values crossing
 * into the per-vertex computation need new common-store words. */
static bool extract_vertex_uniform_math(pco_shader *shader)
{
   if (shader->stage != MESA_SHADER_VERTEX || shader->is_internal ||
       !shader->data.vs.uniform_input_words || !list_is_singular(&shader->funcs) ||
       pvr_get_packed_bvnc(shader->ctx->dev_info) != PVR_BVNC_PACK(36, 56, 104, 183))
      return false;
   pco_func *main = pco_entrypoint(shader);
   if (!list_is_singular(&main->body) || main->next_ssa > 2048 ||
       pco_cf_node_head(&main->body)->type != PCO_CF_NODE_TYPE_BLOCK)
      return false;
   pco_block *block = pco_func_first_block(main);
   struct uniform_value *values = rzalloc_array(NULL, struct uniform_value, main->next_ssa);
   if (!values)
      return false;
   unsigned operations = 0, outputs = 0;
   pco_foreach_instr_in_block (i, block) {
      pco_foreach_instr_dest (dest, i) {
         if (pco_ref_is_idx_reg(*dest) ||
             (pco_ref_is_reg(*dest) && pco_ref_get_reg_class(*dest) == PCO_REG_CLASS_SHARED))
            goto skip;
      }
      if (vertex_uniform_alu(i, values, shader->data.vs.uniform_input_words)) {
         values[i->dest[0].val].instruction = i;
         ++operations;
      } else {
         pco_foreach_instr_src_ssa (src, i) {
            struct uniform_value *value = &values[src->val];
            if (value->instruction && !value->exported) {
               value->exported = true;
               ++outputs;
            }
         }
      }
   }
   /* Bound secondary-program register pressure and reserve the finite
    * common store only when several scalar operations share each result. */
   unsigned first = shader->data.common.shareds;
   if (operations < 8 || operations > 64 || outputs == 0 ||
       operations < 2 * outputs || first + outputs > 128)
      goto skip;

   pco_shader *pre = pco_shader_create(shader->ctx, shader->nir, shader);
   if (!pre)
      goto skip;
   pre->is_internal = true;
   pre->data.vs.writes_uvs_inputs = true; /* No vertex emission from a secondary task. */
   pco_func *func = pco_func_create(pre, PCO_FUNC_TYPE_ENTRYPOINT, 0);
   pco_block *work = pco_block_create(func);
   work->cf_node.parent = &func->cf_node;
   list_addtail(&work->cf_node.link, &func->body);
   pco_builder b = pco_builder_create(func, pco_cursor_after_block(work));
   unsigned word = first;
   pco_foreach_instr_in_block (i, block) {
      if (i->num_dests != 1 || !pco_ref_is_ssa(i->dest[0]))
         continue;
      struct uniform_value *v = &values[i->dest[0].val];
      if (v->instruction != i)
         continue;
      pco_instr *copy = pco_instr_create(func, 1, i->num_srcs);
      copy->op = i->op;
      memcpy(copy->mod, i->mod, sizeof(copy->mod));
      memcpy(copy->src, i->src, i->num_srcs * sizeof(*i->src));
      pco_foreach_instr_src_ssa (src, copy)
         src->val = values[src->val].secondary.val;
      v->secondary = copy->dest[0] = pco_ref_new_ssa_clone(func, i->dest[0]);
      pco_builder_insert_instr(&b, copy);
      if (v->exported)
         pco_mov(&b, pco_ref_hwreg(word++, PCO_REG_CLASS_SHARED), v->secondary);
   }
   pco_pre_ra_legalize(pre);
   pco_ra(pre);
   if (pre->ra_failed || pre->data.common.spilled_temps || pre->data.common.temps > 32) {
      ralloc_free(pre);
      goto skip;
   }
   pco_post_ra_legalize(pre);
   pco_end(pre);

   word = first;
   pco_foreach_instr_in_block_safe (i, block) {
      if (i->num_dests != 1 || !pco_ref_is_ssa(i->dest[0]))
         continue;
      struct uniform_value *v = &values[i->dest[0].val];
      if (v->instruction != i)
         continue;
      if (v->exported) {
         pco_builder at = pco_builder_create(main, pco_cursor_before_instr(i));
         pco_mov(&at, i->dest[0], pco_ref_hwreg(word++, PCO_REG_CLASS_SHARED));
      }
      pco_instr_delete(i);
   }
   assert(word == first + outputs);
   shader->uniform_preamble = pre;
   shader->data.vs.uniform_results = (pco_range){.start = first, .count = outputs};
   shader->data.vs.uniform_preamble_temps = pre->data.common.temps;
   shader->data.common.shareds = word;
   ralloc_free(values);
   return true;

skip:
   ralloc_free(values);
   return false;
}

/**
 * \brief Runs passes on a PCO shader.
 *
 * \param[in] ctx PCO compiler context.
 * \param[in,out] shader PCO shader.
 */
bool pco_process_ir(pco_ctx *ctx, pco_shader *shader)
{
   pco_validate_shader(shader, "before passes");

   PCO_PASS(_, shader, pco_const_imms);
   PCO_PASS(_, shader, pco_opt);

   bool progress;
   do {
      progress = false;
      PCO_PASS(progress, shader, pco_dce);
   } while (progress);

   PCO_PASS(_, shader, pco_bool);
   PCO_PASS(_, shader, pco_cf);

   PCO_PASS(_, shader, pco_shrink_vecs);

   PCO_PASS(_, shader, pco_const_imms);
   PCO_PASS(_, shader, pco_opt_comp_only_vecs);
   PCO_PASS(_, shader, pco_opt);
   PCO_PASS(_, shader, pco_fuse_iterated_sampling);

   do {
      progress = false;
      PCO_PASS(progress, shader, pco_dce);
   } while (progress);

   /* TODO: schedule after RA instead as e.g. vecs may no longer be the first
    * time a drc result is used.
    */
   if (extract_vertex_uniform_math(shader)) {
      PCO_PASS(_, shader, pco_opt);
      PCO_PASS(_, shader, pco_dce);
   }
   PCO_PASS(_, shader, pco_extract_uniform_products);
   bool coordinate_scales = false;
   PCO_PASS(coordinate_scales, shader, pco_extract_coordinate_scales);
   if (coordinate_scales) {
      PCO_PASS(_, shader, pco_rematerialize_sample_coordinates);
      PCO_PASS(_, shader, pco_dce);
   }
   PCO_PASS(_, shader, pair_ssa_texture_reads);
   PCO_PASS(_, shader, pco_schedule);
   PCO_PASS(_, shader, pco_pre_ra_legalize);
   PCO_PASS(_, shader, pco_ra);
   if (shader->ra_failed)
      return false;
   PCO_PASS(_, shader, pco_post_ra_legalize);
   PCO_PASS(_, shader, pco_end);
   if (shader->uniform_preamble) {
      if (shader->stage == MESA_SHADER_FRAGMENT) {
         compact_uniform_spill_reservation(shader);
         prune_uniform_descriptor_uploads(shader);
      }
      pco_group_instrs(shader->uniform_preamble);
      if (pco_should_print_shader(shader))
         pco_print_shader(shader->uniform_preamble, stdout, "uniform product preamble");
   }
   PCO_PASS(_, shader, pco_group_instrs);

   pco_validate_shader(shader, "after passes");

   if (pco_should_print_shader(shader))
      pco_print_shader(shader, stdout, "after passes");
   return true;
}
