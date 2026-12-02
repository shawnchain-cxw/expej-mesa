/*
 * Copyright © 2025 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/*
 * Copyright (c) 2026 Shawn Chain (Expej modifications)
 *
 * Conditional DITR pre-fence backport by Duncan Brawley.
 * Upstream commit 31e9a56fd56183cfb92191258ec81521a9fc41c8.
 */

/**
 * \file pco_legalize.c
 *
 * \brief PCO legalizing pass.
 */

#include "pco.h"
#include "pco_builder.h"
#include "pco_internal.h"
#include "util/macros.h"
#include "util/ralloc.h"
#include "util/u_debug.h"

#include <stdbool.h>

static inline bool ref_needs_olchk(pco_ref ref)
{
   if (!pco_ref_is_reg(ref))
      return false;

   switch (pco_ref_get_reg_class(ref)) {
   case PCO_REG_CLASS_PIXOUT:
      return true;

   case PCO_REG_CLASS_SPEC:
      return ref.val == PCO_SR_OUTPUT_PART ||
             (ref.val >= PCO_SR_TILED_LD_COMP0 &&
              ref.val <= PCO_SR_TILED_ST_COMP3) ||
             (ref.val >= PCO_SR_TILED_LD_COMP4 &&
              ref.val <= PCO_SR_TILED_ST_COMP7);

   default:
      break;
   }

   return false;
}

/**
 * \brief Insert a mov to legalize how a hardware register is referenced.
 *
 * \param[in,out] instr PCO instr.
 * \param[in,out] ref Reference to be legalized.
 * \param[in] needs_s124 Whether the mapping needs to use S{1,2,4}
 *                       rather than S{0,2,3}.
 * \return True if progress was made.
 */
static void insert_mov_ref(pco_instr *instr, pco_ref *ref, bool needs_s124)
{
   if (instr->op == PCO_OP_MBYP && needs_s124 && !pco_ref_has_mods_set(*ref)) {
      instr->op = PCO_OP_MOVS1;
      return;
   } else if (instr->op == PCO_OP_MOVS1 && !needs_s124) {
      instr->op = PCO_OP_MBYP;
      return;
   }

   assert(pco_ref_is_scalar(*ref));
   pco_ref new_ref = pco_ref_new_ssa(instr->parent_func,
                                     pco_ref_get_bits(*ref),
                                     pco_ref_get_chans(*ref));

   pco_ref_xfer_mods(&new_ref, ref, true);

   pco_builder b =
      pco_builder_create(instr->parent_func, pco_cursor_before_instr(instr));

   enum pco_exec_cnd exec_cnd = pco_instr_get_exec_cnd(instr);
   pco_instr *mov_instr;
   if (needs_s124)
      mov_instr = pco_movs1(&b, new_ref, *ref, .exec_cnd = exec_cnd);
   else
      mov_instr = pco_mbyp(&b, new_ref, *ref, .exec_cnd = exec_cnd);

   if (pco_instr_has_olchk(instr) && pco_instr_get_olchk(instr) &&
       ref_needs_olchk(*ref)) {
      assert(pco_instr_has_olchk(mov_instr));
      pco_instr_set_olchk(mov_instr, true);
      pco_instr_set_olchk(instr, false);
   }

   *ref = new_ref;
}

/**
 * \brief Try to legalize an instruction's hardware source mappings.
 *
 * \param[in,out] instr PCO instr.
 * \param[in] info PCO op info.
 * \return True if progress was made.
 */
static bool reuse_shared_source(pco_instr *instr, pco_ref *src);

static bool try_legalize_src_mappings(pco_instr *instr,
                                      const struct pco_op_info *info)
{
   bool progress = false;
   bool needs_s124;

   /* Check dests. */
   pco_foreach_instr_dest (pdest, instr) {
      unsigned dest_index = pdest - instr->dest;
      if (!info->dest_intrn_map[dest_index])
         continue;

      enum pco_io mapped_src = PCO_IO_S0 + info->dest_intrn_map[dest_index] - 1;

      if (ref_src_map_valid(*pdest, mapped_src, &needs_s124))
         continue;

      insert_mov_ref(instr, pdest, needs_s124);
      progress = true;
   }

   /* Check srcs. */
   pco_foreach_instr_src (psrc, instr) {
      unsigned src_index = psrc - instr->src;
      if (!info->src_intrn_map[src_index])
         continue;

      enum pco_io mapped_src = PCO_IO_S0 + info->src_intrn_map[src_index] - 1;

      if (ref_src_map_valid(*psrc, mapped_src, &needs_s124))
         continue;

      if (!reuse_shared_source(instr, psrc))
         insert_mov_ref(instr, psrc, needs_s124);
      progress = true;
   }

   return progress;
}

/* Backend-generated operations can lack NIR provenance. Grant a shader-wide
 * permission only if all potentially contributing arithmetic permits it.
 */
static bool shader_allows_source_bank_order(const pco_shader *shader)
{
   if (shader->is_internal || shader->is_grouped || shader->is_legalized ||
       !shader->nir || shader->nir->info.float_controls_execution_mode)
      return false;

   nir_foreach_function_with_impl (_, impl, shader->nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;

            nir_alu_instr *alu = nir_instr_as_alu(instr);
            switch (alu->op) {
            case nir_op_fadd:
            case nir_op_fsub:
            case nir_op_fmul:
            case nir_op_ffma:
               if (alu->fp_math_ctrl)
                  return false;
               break;
            default:
               break;
            }
         }
      }
   }

   return true;
}

static bool source_bank_order_ref(pco_ref ref)
{
   if (pco_ref_get_bits(ref) != 32 || pco_ref_get_chans(ref) != 1 ||
       pco_ref_is_idx_reg(ref))
      return false;

   if (pco_ref_is_ssa(ref))
      return true;
   if (!pco_ref_is_reg(ref))
      return false;

   switch (pco_ref_get_reg_class(ref)) {
   case PCO_REG_CLASS_TEMP:
   case PCO_REG_CLASS_SHARED:
   case PCO_REG_CLASS_CONST:
   case PCO_REG_CLASS_VTXIN:
   /* Reading a special register through either slot of the same
    * instruction returns the same value. */
   case PCO_REG_CLASS_SPEC:
      return true;
   default:
      return false;
   }
}

static bool source_bank_order_mods(pco_ref ref, uint64_t supported)
{
   if (ref.oneminus || ref.clamp || ref.elem)
      return false;

   return (!ref.abs || (supported & BITFIELD64_BIT(PCO_REF_MOD_ABS))) &&
          (!ref.neg || (supported & BITFIELD64_BIT(PCO_REF_MOD_NEG))) &&
          (!ref.flr || (supported & BITFIELD64_BIT(PCO_REF_MOD_FLR)));
}

/* Commute the same arithmetic node, without reassociation or contraction.
 * Both new slots must be legal and at least one old slot must need a MOV.
 * In particular, do not exchange NEG/FLR into the restricted FADD/FMUL S1.
 */
static bool try_source_bank_order(pco_instr *instr,
                                  const struct pco_op_info *info)
{
   if (instr->op != PCO_OP_FADD && instr->op != PCO_OP_FMUL &&
       instr->op != PCO_OP_FMAD)
      return false;

   if (instr->num_dests != 1 ||
       instr->num_srcs != (instr->op == PCO_OP_FMAD ? 3 : 2) ||
       !pco_ref_is_ssa(instr->dest[0]) ||
       pco_ref_get_bits(instr->dest[0]) != 32 ||
       pco_ref_get_chans(instr->dest[0]) != 1 ||
       pco_ref_has_mods_set(instr->dest[0]) ||
       pco_instr_get_rpt(instr) != 1 ||
       !pco_instr_has_default_exec(instr) || pco_instr_get_olchk(instr) ||
       pco_instr_get_atom(instr) || pco_instr_get_end(instr) ||
       (instr->op == PCO_OP_FMAD && pco_instr_get_lp(instr)) ||
       info->src_intrn_map[0] != 1 || info->src_intrn_map[1] != 2)
      return false;

   for (unsigned s = 0; s < instr->num_srcs; ++s) {
      if (!source_bank_order_ref(instr->src[s]) ||
          !source_bank_order_mods(instr->src[s], info->src_mods[s]))
         return false;
   }
   if (!source_bank_order_mods(instr->src[1], info->src_mods[0]) ||
       !source_bank_order_mods(instr->src[0], info->src_mods[1]))
      return false;

   enum pco_io slot0 = PCO_IO_S0 + info->src_intrn_map[0] - 1;
   enum pco_io slot1 = PCO_IO_S0 + info->src_intrn_map[1] - 1;
   bool needs_s124;
   if (ref_src_map_valid(instr->src[0], slot0, &needs_s124) &&
       ref_src_map_valid(instr->src[1], slot1, &needs_s124))
      return false;
   if (!ref_src_map_valid(instr->src[1], slot0, &needs_s124) ||
       !ref_src_map_valid(instr->src[0], slot1, &needs_s124))
      return false;

   pco_ref tmp = instr->src[0];
   instr->src[0] = instr->src[1];
   instr->src[1] = tmp;
   return true;
}

static inline bool xfer_op_mods(pco_instr *dest, pco_instr *src)
{
   bool all_xfered = true;

   for (enum pco_op_mod mod = PCO_OP_MOD_NONE + 1; mod < _PCO_OP_MOD_COUNT;
        ++mod) {
      bool dest_has_mod = pco_instr_has_mod(dest, mod);
      bool src_has_mod = pco_instr_has_mod(src, mod);

      if (!dest_has_mod && !src_has_mod)
         continue;

      if (dest_has_mod != src_has_mod) {
         all_xfered = false;
         continue;
      }

      pco_instr_set_mod(dest, mod, pco_instr_get_mod(src, mod));
   }

   return all_xfered;
}

/**
 * \brief Legalize fence pseudo instruction.
 *
 * \param[in,out] instr PCO instr.
 * \return True if progress was made.
 */
static bool legalize_fence(pco_instr *instr)
{
   pco_builder b =
      pco_builder_create(instr->parent_func, pco_cursor_before_instr(instr));

   pco_flush_p0(&b)->reuse_fence_id = instr->reuse_fence_id;
   pco_br_next(&b, .exec_cnd = PCO_EXEC_CND_E1_Z1)->reuse_fence_id = instr->reuse_fence_id;
   pco_br_next(&b, .exec_cnd = PCO_EXEC_CND_E1_Z0)->reuse_fence_id = instr->reuse_fence_id;

   pco_instr_delete(instr);

   return true;
}

static bool legalize_pseudo(pco_instr *instr)
{
   switch (instr->op) {
   case PCO_OP_FENCE:
      return legalize_fence(instr);

   case PCO_OP_MOV:
      if (pco_ref_is_reg(instr->src[0]) &&
          pco_ref_get_reg_class(instr->src[0]) == PCO_REG_CLASS_SPEC)
         instr->op = PCO_OP_MOVS1;
      else
         instr->op = PCO_OP_MBYP;

      return true;

   case PCO_OP_MOV_OFFSET: {
      pco_builder b =
         pco_builder_create(instr->parent_func, pco_cursor_before_instr(instr));

      pco_ref dest = instr->dest[0];
      pco_ref src = instr->src[0];
      pco_ref offset = instr->src[1];

      unsigned idx_reg_num = 0;
      pco_ref idx_reg =
         pco_ref_hwreg_idx(idx_reg_num, idx_reg_num, PCO_REG_CLASS_INDEX);

      pco_mbyp(&b, idx_reg, offset, .exec_cnd = pco_instr_get_exec_cnd(instr));

      if (pco_instr_get_offset_sd(instr) == PCO_OFFSET_SD_SRC)
         src = pco_ref_hwreg_idx_from(idx_reg_num, src);
      else
         dest = pco_ref_hwreg_idx_from(idx_reg_num, dest);

      pco_instr *mbyp = pco_mbyp(&b, dest, src);
      xfer_op_mods(mbyp, instr);

      pco_instr_delete(instr);

      return true;
   }

   case PCO_OP_OP_ATOMIC_OFFSET: {
      pco_builder b =
         pco_builder_create(instr->parent_func, pco_cursor_before_instr(instr));

      pco_ref dest = instr->dest[0];
      pco_ref shmem_dest = instr->dest[1];

      pco_ref shmem_src = instr->src[0];
      pco_ref value = instr->src[1];
      pco_ref value_swap = instr->src[2];
      pco_ref offset = instr->src[3];

      unsigned idx_reg_num = 0;
      pco_ref idx_reg =
         pco_ref_hwreg_idx(idx_reg_num, idx_reg_num, PCO_REG_CLASS_INDEX);

      pco_mbyp(&b, idx_reg, offset, .exec_cnd = pco_instr_get_exec_cnd(instr));

      shmem_dest = pco_ref_hwreg_idx_from(idx_reg_num, shmem_dest);
      shmem_src = pco_ref_hwreg_idx_from(idx_reg_num, shmem_src);

      pco_instr *repl;
      enum pco_atom_op atom_op = pco_instr_get_atom_op(instr);
      switch (atom_op) {
      case PCO_ATOM_OP_ADD:
         assert(pco_ref_is_null(value_swap));
         repl = pco_iadd32_atomic(&b,
                                  dest,
                                  shmem_dest,
                                  shmem_src,
                                  value,
                                  pco_ref_null(),
                                  .s = true);
         break;

      case PCO_ATOM_OP_XCHG:
         assert(pco_ref_is_null(value_swap));
         repl = pco_xchg_atomic(&b, dest, shmem_dest, shmem_src, value);
         break;

      case PCO_ATOM_OP_CMPXCHG:
         assert(!pco_ref_is_null(value_swap));
         repl = pco_cmpxchg_atomic(&b,
                                   dest,
                                   shmem_dest,
                                   shmem_src,
                                   value,
                                   value_swap,
                                   .tst_type_main = PCO_TST_TYPE_MAIN_U32);
         break;

      case PCO_ATOM_OP_UMIN:
         assert(pco_ref_is_null(value_swap));
         repl = pco_min_atomic(&b,
                               dest,
                               shmem_dest,
                               shmem_src,
                               value,
                               .tst_type_main = PCO_TST_TYPE_MAIN_U32);
         break;

      case PCO_ATOM_OP_IMIN:
         assert(pco_ref_is_null(value_swap));
         repl = pco_min_atomic(&b,
                               dest,
                               shmem_dest,
                               shmem_src,
                               value,
                               .tst_type_main = PCO_TST_TYPE_MAIN_S32);
         break;

      case PCO_ATOM_OP_UMAX:
         assert(pco_ref_is_null(value_swap));
         repl = pco_max_atomic(&b,
                               dest,
                               shmem_dest,
                               shmem_src,
                               value,
                               .tst_type_main = PCO_TST_TYPE_MAIN_U32);
         break;

      case PCO_ATOM_OP_IMAX:
         assert(pco_ref_is_null(value_swap));
         repl = pco_max_atomic(&b,
                               dest,
                               shmem_dest,
                               shmem_src,
                               value,
                               .tst_type_main = PCO_TST_TYPE_MAIN_S32);
         break;

      case PCO_ATOM_OP_AND:
         assert(pco_ref_is_null(value_swap));
         repl = pco_logical_atomic(&b,
                                   dest,
                                   shmem_dest,
                                   shmem_src,
                                   value,
                                   .logiop = PCO_LOGIOP_AND);
         break;

      case PCO_ATOM_OP_OR:
         assert(pco_ref_is_null(value_swap));
         repl = pco_logical_atomic(&b,
                                   dest,
                                   shmem_dest,
                                   shmem_src,
                                   value,
                                   .logiop = PCO_LOGIOP_OR);
         break;

      case PCO_ATOM_OP_XOR:
         assert(pco_ref_is_null(value_swap));
         repl = pco_logical_atomic(&b,
                                   dest,
                                   shmem_dest,
                                   shmem_src,
                                   value,
                                   .logiop = PCO_LOGIOP_XOR);
         break;

      default:
         UNREACHABLE("");
      }

      xfer_op_mods(repl, instr);

      pco_instr_delete(instr);

      return true;
   }

   default:
      break;
   }

   return false;
}

static bool try_legalize_large_hwreg_offsets(pco_instr *instr,
                                             const struct pco_op_info *info)
{
   unsigned large_hwreg_count = 0;
   pco_ref *large_hwregs[_PCO_OP_MAX_SRCS + _PCO_OP_MAX_DESTS] = { 0 };

   enum pco_reg_class hwreg_class = ~0;
   unsigned min_large_offset = ~0;
   ASSERTED unsigned max_large_offset = 0;

   /* Check dests. */
   pco_foreach_instr_dest_hwreg (pdest, instr) {
      if (pco_ref_get_reg_index(*pdest) < 256)
         continue;

      large_hwregs[large_hwreg_count++] = pdest;
      assert(hwreg_class == ~0 || hwreg_class == pco_ref_get_reg_class(*pdest));
      hwreg_class = pco_ref_get_reg_class(*pdest);

      min_large_offset = MIN2(min_large_offset, pco_ref_get_reg_index(*pdest));
      max_large_offset = MAX2(max_large_offset, pco_ref_get_reg_index(*pdest));
   }

   /* Check srcs. */
   pco_foreach_instr_src_hwreg (psrc, instr) {
      if (pco_ref_get_reg_index(*psrc) < 256)
         continue;

      large_hwregs[large_hwreg_count++] = psrc;
      assert(hwreg_class == ~0 || hwreg_class == pco_ref_get_reg_class(*psrc));
      hwreg_class = pco_ref_get_reg_class(*psrc);

      min_large_offset = MIN2(min_large_offset, pco_ref_get_reg_index(*psrc));
      max_large_offset = MAX2(max_large_offset, pco_ref_get_reg_index(*psrc));
   }

   if (!large_hwreg_count)
      return false;

   /* We'd need more than one indexed register to support this. */
   assert((max_large_offset - min_large_offset) < 256);

   pco_builder b =
      pco_builder_create(instr->parent_func, pco_cursor_before_instr(instr));

   /* Dynamic offsets use IDX0. Rebasing a static operand must leave a
    * dynamic address intact even when both operands feed the same sample.
    */
   unsigned idx_reg_num = 1;
   pco_ref idx_reg =
      pco_ref_hwreg_idx(idx_reg_num, idx_reg_num, PCO_REG_CLASS_INDEX);

   pco_ref imm = pco_ref_imm32(min_large_offset);
   pco_movi32(&b, idx_reg, imm, .exec_cnd = pco_instr_get_exec_cnd(instr));

   /* Remap the offset for each large hwreg and replace it with the indexed
    * register.
    */
   for (unsigned u = 0; u < large_hwreg_count; ++u) {
      *large_hwregs[u] = pco_ref_offset(*large_hwregs[u], -min_large_offset);
      *large_hwregs[u] = pco_ref_hwreg_idx_from(idx_reg_num, *large_hwregs[u]);
   }

   return true;
}

/**
 * \brief Check whether an iterator instruction requires a pre-fence.
 *
 * Reverse-iterates from the DITR/DITRP back to the previous fence pseudo-op
 * (or the start of the function) and returns true if any instruction in that
 * range uses a register that is also used by the iterator destination.
 *
 * \param[in] instr Iterator PCO instruction.
 * \return True if a pre-fence must be inserted before the instruction.
 */
static bool ditr_needs_pre_fence(pco_instr *instr)
{
   if (!debug_get_bool_option("PCO_DITR_PREFENCE_OPT", true))
      return true;

   pco_ref ditr_dest = instr->dest[0];

   pco_foreach_instr_in_func_from_rev (prev, instr) {
      if (prev->op == PCO_OP_FENCE)
         break;

      pco_foreach_instr_dest (pprev_dest, prev) {
         if (pco_ref_is_reg(*pprev_dest) || pco_ref_is_idx_reg(*pprev_dest))
            if (pco_refs_are_overlapping_regs(*pprev_dest, ditr_dest))
               return true;
      }

      pco_foreach_instr_src (pprev_src, prev) {
         if (pco_ref_is_reg(*pprev_src) || pco_ref_is_idx_reg(*pprev_src))
            if (pco_refs_are_overlapping_regs(*pprev_src, ditr_dest))
               return true;
      }
   }

   return false;
}

/**
 * \brief Insert pseudo fences around iterator instructions.
 *
 * The pre-fence is only inserted when necessary and
 * ensures no registers are shared with the iterator destination.
 * A post-fence is inserted unless the instruction already carries SCHEDWDF.
 *
 * \param[in,out] instr PCO instr.
 * \return True if progress was made.
 */
static bool try_legalize_ditr_fence(pco_instr *instr)
{
   if (instr->op != PCO_OP_DITR && instr->op != PCO_OP_DITRP &&
       instr->op != PCO_OP_ITRSMP)
      return false;

   bool progress = false;

   /* SCHEDWDF makes completion part of the interpolation instruction. The
    * separate WDF ordering fence is only needed for the explicit-wait form.
    */
   if (pco_instr_get_sched(instr) != PCO_SCHED_WDF) {
      pco_builder b =
         pco_builder_create(instr->parent_func, pco_cursor_after_instr(instr));
      pco_fence(&b);
      progress = true;
   }

   /* Data completion does not remove the destination-register reuse hazard. */
   if (ditr_needs_pre_fence(instr)) {
      pco_builder b =
         pco_builder_create(instr->parent_func, pco_cursor_before_instr(instr));
      pco_instr *fence = pco_fence(&b);
      if (instr->op == PCO_OP_ITRSMP && instr->index < UINT16_MAX &&
          pco_instr_get_sched(instr) == PCO_SCHED_WDF &&
          debug_get_bool_option("PCO_DITR_PREFENCE_OPT", true))
         fence->reuse_fence_id = instr->reuse_fence_id = instr->index + 1;
      progress = true;
   }

   return progress;
}

/**
 * \brief Try to legalizes an instruction.
 *
 * \param[in,out] instr PCO instr.
 * \return True if progress was made.
 */
static bool try_legalize(pco_instr *instr)
{
   const struct pco_op_info *info = &pco_op_info[instr->op];
   bool progress = false;

   progress |= try_legalize_large_hwreg_offsets(instr, info);
   progress |= try_legalize_ditr_fence(instr);

   return progress;
}

struct mirror_ssa {
   pco_instr *def;
   pco_instr *user;
   unsigned uses;
   bool affected;
};

static bool mirror_scalar_ssa(pco_ref value)
{
   return pco_ref_is_ssa(value) && !pco_ref_has_mods_set(value) &&
          pco_ref_get_bits(value) == 32 && pco_ref_get_chans(value) == 1;
}

static bool mirror_plain(const pco_instr *instr, uint64_t allowed_mods)
{
   if (instr->num_dests != 1 || !mirror_scalar_ssa(instr->dest[0]))
      return false;
   u_foreach_bit64 (mod, pco_op_info[instr->op].mods & ~allowed_mods) {
      if (pco_instr_mod_is_set(instr, mod))
         return false;
   }
   return true;
}

static bool mirror_fma(const pco_instr *pos, const pco_instr *neg)
{
   if (!pos || !neg || pos->op != PCO_OP_FMAD || neg->op != PCO_OP_FMAD ||
       !mirror_plain(pos, 0) || !mirror_plain(neg, 0))
      return false;

   /* Each product must have exactly one negated factor. All other source
    * modifiers are excluded so the sign is applied to the same value. */
   for (unsigned s = 0; s < 2; ++s) {
      pco_ref factor = neg->src[s];
      factor.neg = false;
      if (!mirror_scalar_ssa(pos->src[s]) ||
          !pco_refs_are_equal(pos->src[s], factor, true))
         return false;
   }
   return neg->src[0].neg != neg->src[1].neg;
}

static bool mirror_pure_consumer(const pco_instr *instr)
{
   uint64_t allowed_mods = 0;
   switch (instr->op) {
   case PCO_OP_FMUL:
   case PCO_OP_FMAD:
   case PCO_OP_FLOG:
   case PCO_OP_FEXP:
      break;
   case PCO_OP_MIN:
   case PCO_OP_MAX:
      if (pco_instr_get_tst_type_main(instr) != PCO_TST_TYPE_MAIN_F32)
         return false;
      allowed_mods = BITFIELD64_BIT(PCO_OP_MOD_TST_TYPE_MAIN);
      break;
   default:
      return false;
   }
   return mirror_plain(instr, allowed_mods);
}

/* Reuse a nearby bit-exact SHARED-to-SSA copy when arithmetic needs a
 * legal source bank. Stop at control flow, non-scalar operations and writes
 * outside SSA. Keeping the window short limits the extra SSA live range.
 */
static bool reuse_shared_source(pco_instr *instr, pco_ref *src)
{
   const pco_shader *shader = instr->parent_func->parent_shader;
   bool native = shader->data.common.native_texture_fetch;
   if (shader->stage != MESA_SHADER_FRAGMENT || shader->is_internal ||
       (instr->op != PCO_OP_FMUL &&
        !(native && (instr->op == PCO_OP_FADD || instr->op == PCO_OP_FMAD))) ||
       !mirror_plain(instr, 0) ||
       !pco_ref_is_reg(*src) || pco_ref_get_reg_class(*src) != PCO_REG_CLASS_SHARED ||
       pco_ref_get_bits(*src) != 32 || pco_ref_get_chans(*src) != 1 ||
       pco_ref_has_mods_set(*src))
      return false;

   unsigned budget = 6;
   for (pco_instr *prev = pco_prev_instr(instr);
        prev && prev->parent_block == instr->parent_block && budget--;
        prev = pco_prev_instr(prev)) {
      switch (prev->op) {
      case PCO_OP_MBYP:
         if (!mirror_plain(prev, 0))
            return false;
         if (pco_refs_are_equal(prev->src[0], *src, false)) {
            *src = prev->dest[0];
            return true;
         }
         break;

      case PCO_OP_FADD:
         if (!native || !mirror_plain(prev, 0))
            return false;
         break;

      case PCO_OP_FMUL:
      case PCO_OP_FMAD:
      case PCO_OP_MIN:
      case PCO_OP_MAX:
         if (!mirror_pure_consumer(prev))
            return false;
         break;

      default:
         return false;
      }
   }

   return false;
}

/* Propagate the possibly changed value through the entire straight-line
 * function. The only observable exit must be the comparison whose nonzero
 * arm is the guard mask. When the guard is false both select arms are zero. */
static bool mirror_uses_are_masked(struct mirror_ssa *ssa,
                                  pco_instr *neg,
                                  pco_instr *select)
{
   bool saw_select = false;
   for (pco_instr *instr = pco_next_instr(neg); instr;
        instr = pco_next_instr(instr)) {
      bool affected = false;
      pco_foreach_instr_src_ssa (src, instr)
         affected |= ssa[src->val].affected;
      if (!affected)
         continue;
      if (instr == select && !ssa[select->src[2].val].affected) {
         saw_select = true;
         continue;
      }
      if (!mirror_pure_consumer(instr))
         return false;
      ssa[instr->dest[0].val].affected = true;
   }
   return saw_select;
}

/* With the default FP mode, two mirrored FMA chains agree after sign inversion
 * except for NaNs and the sign of an exact zero. The strictly positive test
 * excludes both cases at the result, and the sign of any intermediate zero
 * can only affect another zero. Replace a pair of mirrored FMAs when the
 * original negative result is observed only under that test. */
static bool eliminate_masked_mirrored_fmas(pco_block *block)
{
   const uint64_t compare_mods = BITFIELD64_BIT(PCO_OP_MOD_TST_OP_MAIN) |
                                 BITFIELD64_BIT(PCO_OP_MOD_TST_TYPE_MAIN);
   pco_func *func = block->parent_func;
   struct mirror_ssa *ssa = rzalloc_array(NULL, struct mirror_ssa, func->next_ssa);
   if (!ssa)
      return false;

   bool progress = false;
   pco_foreach_instr_in_block (instr, block) {
      pco_foreach_instr_src_ssa (src, instr) {
         if (src->val >= func->next_ssa || !ssa[src->val].def)
            goto done;
         ssa[src->val].user = instr;
         ++ssa[src->val].uses;
      }
      pco_foreach_instr_dest_ssa (dest, instr) {
         if (dest->val >= func->next_ssa || ssa[dest->val].def)
            goto done;
         ssa[dest->val].def = instr;
      }
   }

   pco_foreach_instr_in_block (select, block) {
      if ((select->op != PCO_OP_BCMP_ZSEL_FALSE && select->op != PCO_OP_BCMP_ZSEL_TRUE) ||
          !mirror_plain(select, compare_mods) || !mirror_scalar_ssa(select->src[2]))
         continue;
      pco_instr *guard = ssa[select->src[2].val].def;
      if (guard->op != PCO_OP_BCMP || !mirror_plain(guard, compare_mods) ||
          pco_instr_get_tst_type_main(guard) != PCO_TST_TYPE_MAIN_F32 ||
          pco_instr_get_tst_op_main(guard) != PCO_TST_OP_MAIN_LESS ||
          !pco_refs_are_equal(guard->src[0], pco_zero, true) ||
          !mirror_scalar_ssa(guard->src[1]))
         continue;

      pco_instr *pos = ssa[guard->src[1].val].def;
      for (pco_instr *neg = pco_next_instr(pos); neg != guard;
           neg = pco_next_instr(neg)) {
         if (!mirror_fma(pos, neg) || !mirror_scalar_ssa(pos->src[2]) ||
             !mirror_scalar_ssa(neg->src[2]))
            continue;
         pco_instr *pos_prefix = ssa[pos->src[2].val].def;
         pco_instr *neg_prefix = ssa[neg->src[2].val].def;
         if (!mirror_fma(pos_prefix, neg_prefix) || ssa[neg->src[2].val].uses != 1)
            continue;
         pco_ref inverted = pos_prefix->src[2];
         if (!mirror_scalar_ssa(inverted))
            continue;
         inverted.neg = true;
         if (!pco_refs_are_equal(inverted, neg_prefix->src[2], true))
            continue;

         struct mirror_ssa *value = &ssa[neg->dest[0].val];
         pco_instr *consumer = value->user;
         if (value->uses != 1 || consumer->op != PCO_OP_FMUL ||
             !pco_refs_are_equal(consumer->src[0], neg->dest[0], true))
            continue;
         value->affected = true;
         if (!mirror_uses_are_masked(ssa, neg, select)) {
            for (unsigned i = 0; i < func->next_ssa; ++i)
               ssa[i].affected = false;
            continue;
         }

         consumer->src[0] = pos->dest[0];
         consumer->src[0].neg = true;
         pco_instr_delete(neg);
         pco_instr_delete(neg_prefix);
         progress = true;
         goto done;
      }
   }
done:
   ralloc_free(ssa);
   return progress;
}

static bool allow_default_fragment_fp(const pco_shader *shader)
{
   if (shader->stage != MESA_SHADER_FRAGMENT || shader->is_internal ||
       !shader->nir || shader->nir->info.float_controls_execution_mode)
      return false;
   nir_foreach_function_with_impl (_, impl, shader->nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            const nir_alu_instr *alu = nir_instr_as_alu(instr);
            if ((alu->op == nir_op_fadd || alu->op == nir_op_fsub ||
                 alu->op == nir_op_ffma) && alu->fp_math_ctrl)
               return false;
         }
      }
   }
   return true;
}

/* S1 cannot source SHARED directly. The multiply by +1 is exact, and
 * FMAD can source the original negated value in S1 and SHARED in S2.
 */
static bool legalize_negated_shared_add(pco_instr *instr)
{
   if (instr->op != PCO_OP_FADD || !pco_instr_has_default_exec(instr) ||
       pco_instr_get_rpt(instr) != 1 || pco_instr_get_sat(instr) ||
       pco_instr_get_end(instr) || pco_instr_get_atom(instr) ||
       pco_instr_get_olchk(instr))
      return false;
   pco_ref value = instr->src[0], shared = instr->src[1];
   if (!pco_ref_is_ssa(value) || !value.neg || !pco_ref_is_reg(shared) ||
       pco_ref_get_reg_class(shared) != PCO_REG_CLASS_SHARED ||
       pco_ref_get_bits(value) != 32 || pco_ref_get_bits(shared) != 32 ||
       pco_ref_get_chans(value) != 1 || pco_ref_get_chans(shared) != 1 ||
       pco_ref_has_mods_set(shared))
      return false;
   value.neg = false;
   if (pco_ref_has_mods_set(value))
      return false;
   pco_builder b = pco_builder_create(instr->parent_func, pco_cursor_before_instr(instr));
   pco_fmad(&b, instr->dest[0], pco_fone, instr->src[0], shared);
   pco_instr_delete(instr);
   return true;
}

/* Fuse an output-only saturating add of +0 into its SSA producer. The
 * existing FP gate excludes signed-zero and explicit rounding requirements.
 */
static bool fold_ssa_output_saturation(pco_instr *clamp, bool normalized_output)
{
   if (clamp->op != PCO_OP_FADD || !pco_instr_get_sat(clamp) ||
       !mirror_plain(clamp, BITFIELD64_BIT(PCO_OP_MOD_SAT)) ||
       !mirror_scalar_ssa(clamp->src[0]) ||
       !pco_refs_are_equal(clamp->src[1], pco_zero, true))
      return false;

   pco_ref value = clamp->src[0];
   pco_instr *producer = NULL;
   pco_instr *vec = NULL;
   pco_block *block = clamp->parent_block;
   pco_foreach_instr_in_block (instr, block) {
      if ((instr->op == PCO_OP_FMAD || (normalized_output &&
          (instr->op == PCO_OP_FMUL || instr->op == PCO_OP_FADD))) &&
          mirror_plain(instr, 0) && pco_refs_are_equal(instr->dest[0], value, true))
         producer = instr;

      pco_foreach_instr_src (src, instr) {
         if (!pco_ref_is_ssa(*src))
            continue;
         if (src->val == value.val && (instr != clamp || src != &clamp->src[0]))
            return false;
         if (!normalized_output && src->val == clamp->dest[0].val) {
            if (vec || instr->op != PCO_OP_VEC || pco_ref_has_mods_set(*src))
               return false;
            vec = instr;
         }
      }
   }
   /* In a normalized output shader the source of this clamp is dead after
    * the clamp. Its consumers can all use the producer's saturated result,
    * including the source factor shared by several blend channels. */
   if (normalized_output && producer) {
      producer->dest[0] = clamp->dest[0];
      pco_instr_set_sat(producer, true);
      pco_instr_delete(clamp);
      return true;
   }
   if (!producer || !vec || vec->num_dests != 1 ||
       !pco_ref_is_ssa(vec->dest[0]) || pco_ref_get_chans(vec->dest[0]) != 2)
      return false;

   pco_instr *pack = NULL;
   pco_foreach_instr_in_block (instr, block) {
      pco_foreach_instr_src (src, instr) {
         if (!pco_ref_is_ssa(*src) || src->val != vec->dest[0].val)
            continue;
         if (pack || instr->op != PCO_OP_PCK ||
             pco_instr_get_pck_fmt(instr) != PCO_PCK_FMT_F16F16 ||
             !pco_ref_is_reg(instr->dest[0]) ||
             pco_ref_get_reg_class(instr->dest[0]) != PCO_REG_CLASS_PIXOUT)
            return false;
         pack = instr;
      }
   }
   if (!pack)
      return false;

   producer->dest[0] = clamp->dest[0];
   pco_instr_set_sat(producer, true);
   pco_instr_delete(clamp);
   return true;
}

/**
 * \brief Legalizes instructions where additional restrictions apply.
 * This should be run after register allocation.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_pre_ra_legalize(pco_shader *shader)
{
   bool progress = false;

   assert(!shader->is_grouped);
   assert(!shader->is_legalized);

   const struct pco_op_info *info;
   bool default_fp = allow_default_fragment_fp(shader);
   bool order_sources = shader_allows_source_bank_order(shader);
   bool use_nir_commutation = shader->stage == MESA_SHADER_FRAGMENT &&
      shader->data.common.native_texture_fetch && !shader->is_internal && shader->nir &&
      !shader->nir->info.float_controls_execution_mode;

   pco_foreach_func_in_shader (func, shader) {
      if (order_sources && shader->stage == MESA_SHADER_FRAGMENT &&
          list_is_singular(&shader->funcs) && func->type == PCO_FUNC_TYPE_ENTRYPOINT &&
          !func->num_params && list_is_singular(&func->body) &&
          pco_cf_node_head(&func->body)->type == PCO_CF_NODE_TYPE_BLOCK) {
         pco_foreach_block_in_func (block, func)
            progress |= eliminate_masked_mirrored_fmas(block);
      }
      pco_foreach_instr_in_func_safe (instr, func) {
         if (default_fp && (legalize_negated_shared_add(instr) ||
             (func->type == PCO_FUNC_TYPE_ENTRYPOINT && !func->num_params &&
              list_is_singular(&func->body) &&
              fold_ssa_output_saturation(instr, shader->data.fs.output_formats[FRAG_RESULT_DATA0] ==
                                               PIPE_FORMAT_R8G8B8A8_UNORM)))) {
            progress = true;
            continue;
         }
         info = &pco_op_info[instr->op];
         if (info->type != PCO_OP_TYPE_PSEUDO) {
            if (order_sources || (use_nir_commutation && instr->can_commute_inputs))
               progress |= try_source_bank_order(instr, info);
            progress |= try_legalize_src_mappings(instr, info);
         }
      }
   }

   return progress;
}

/**
 * \brief Post-RA legalization pass.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_post_ra_legalize(pco_shader *shader)
{
   assert(!shader->is_grouped);
 
   bool progress = false;

   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_instr_in_func_safe (instr, func) {
         progress |= try_legalize(instr);   
      }
   }

   const struct pco_op_info *info;

   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_instr_in_func_safe (instr, func) {
         info = &pco_op_info[instr->op];
         if (info->type == PCO_OP_TYPE_PSEUDO) 
            progress |= legalize_pseudo(instr);       
      }
   }

   shader->is_legalized = true;
   return progress;
}
