/* Copyright (c) 2026 Shawn Chain */
/* SPDX-License-Identifier: MIT */

/* Keep the original PCO grouping pass and schedule the wait on physical
 * registers, where both source and return spans of a request are known.
 */
#include "pco_internal.h"
#include "pco_builder.h"

#include <stddef.h>

static_assert(offsetof(pco_shader, funcs) == 40, "PCO shader ABI");
static_assert(offsetof(pco_func, body) == 80, "PCO function ABI");
static_assert(offsetof(pco_block, instrs) == 48, "PCO block ABI");
static_assert(offsetof(pco_instr, op) == 32 &&
              offsetof(pco_instr, dest) == 40 &&
              offsetof(pco_instr, src) == 56 &&
              offsetof(pco_instr, mod) == 80, "PCO instruction ABI");

bool __real_pco_group_instrs(pco_shader *shader);
bool __wrap_pco_group_instrs(pco_shader *shader);

static bool
is_disjoint_alu(pco_instr *instr, pco_instr *sample)
{
   switch (instr->op) {
   case PCO_OP_FADD:
   case PCO_OP_FMUL:
   case PCO_OP_FMAD:
   case PCO_OP_FRSQ:
   case PCO_OP_FRCP:
   case PCO_OP_MBYP:
      break;
   default:
      return false;
   }

   if (!pco_instr_has_default_exec(instr) || pco_instr_get_rpt(instr) != 1 ||
       pco_instr_get_olchk(instr) || pco_instr_get_end(instr) ||
       pco_instr_get_atom(instr) || instr->num_dests != 1)
      return false;

   pco_ref dest = instr->dest[0];
   if (!pco_ref_is_temp(dest) || pco_ref_get_chans(dest) != 1 ||
       pco_refs_are_overlapping_regs(dest, sample->dest[0]))
      return false;

   /* The sampler may still be using the coordinates and descriptor. */
   pco_foreach_instr_src (src, sample) {
      if (pco_ref_is_reg(*src) && pco_refs_are_overlapping_regs(dest, *src))
         return false;
   }

   pco_foreach_instr_src (src, instr) {
      if (!pco_ref_is_reg(*src) ||
          pco_refs_are_overlapping_regs(*src, sample->dest[0]))
         return false;
   }
   return true;
}

static void
overlap_cube_sample_wait(pco_block *block)
{
   pco_foreach_instr_in_block (sample, block) {
      if (sample->op != PCO_OP_SMP || !pco_instr_has_default_exec(sample) ||
          pco_instr_get_dim(sample) != PCO_DIM_3D ||
          !pco_instr_get_fcnorm(sample) || pco_instr_get_wrt(sample) ||
          pco_instr_get_sb_mode(sample) != PCO_SB_MODE_NONE ||
          pco_instr_get_schedswap(sample) != PCO_SCHEDSWAP_NONE ||
          pco_instr_get_atom(sample) || pco_instr_get_olchk(sample) ||
          pco_instr_get_end(sample) || sample->num_dests != 1 ||
          !pco_ref_is_temp(sample->dest[0]))
         continue;

      bool inputs_known = true;
      pco_foreach_instr_src (src, sample)
         inputs_known &= !pco_ref_is_idx_reg(*src);
      if (!inputs_known)
         continue;

      pco_instr *wait = pco_next_instr(sample);
      if (!wait || wait->parent_block != block || wait->op != PCO_OP_WDF ||
          !pco_refs_are_equal(wait->src[0], sample->src[0], false))
         continue;

      pco_instr *last = wait;
      for (unsigned i = 0; i < 24; i++) {
         pco_instr *next = pco_next_instr(last);
         if (!next || next->parent_block != block || !is_disjoint_alu(next, sample))
            break;
         last = next;
      }

      if (last != wait) {
         list_del(&wait->link);
         list_add(&wait->link, &last->link);
      }
   }
}

bool
__wrap_pco_group_instrs(pco_shader *shader)
{
   if (shader->stage == MESA_SHADER_FRAGMENT && !shader->is_internal &&
       list_is_singular(&shader->funcs) &&
       pvr_get_packed_bvnc(shader->ctx->dev_info) == PVR_BVNC_PACK(36, 56, 104, 183)) {
      pco_foreach_func_in_shader (func, shader) {
         /* Keep the original control flow and per-block execution masks. */
         pco_foreach_block_in_func (block, func)
            overlap_cube_sample_wait(block);
      }
   }
   return __real_pco_group_instrs(shader);
}
