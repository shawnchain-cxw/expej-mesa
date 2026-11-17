/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_group_instrs.c
 *
 * \brief PCO instruction grouping pass.
 */

#include "hwdef/rogue_hw_defs.h"
#include "pco.h"
#include "pco_builder.h"
#include "util/half_float.h"
#include "util/u_math.h"

#include <fenv.h>
#include <math.h>
#include "pco_map.h"
#include "util/bitscan.h"
#include "util/bitset.h"
#include "util/macros.h"
#include "util/ralloc.h"
#include "util/u_debug.h"

#include <stdbool.h>

/**
 * \brief Calculates the decode-assist value for an instruction group.
 *
 * \param[in] igrp PCO instruction group.
 * \return The decode-assist value.
 */
static inline unsigned calc_da(pco_igrp *igrp)
{
   unsigned da = igrp->enc.len.hdr;
   bool no_srcs_dests = !igrp->enc.len.lower_srcs &&
                        !igrp->enc.len.upper_srcs && !igrp->enc.len.dests;

   switch (igrp->hdr.alutype) {
   case PCO_ALUTYPE_MAIN:
   case PCO_ALUTYPE_BITWISE: {
      pco_foreach_phase_rev (p) {
         if (igrp->hdr.alutype == PCO_ALUTYPE_BITWISE || p > PCO_OP_PHASE_1)
            da += igrp->enc.len.instrs[p];
      }
      break;
   }

   case PCO_ALUTYPE_CONTROL:
      if (no_srcs_dests)
         return 0;

      da += igrp->enc.len.instrs[PCO_OP_PHASE_CTRL];
      break;

   default:
      UNREACHABLE("");
   }

   return da;
}

/**
 * \brief Calculates the lengths for an instruction group.
 *
 * \param[in,out] igrp PCO instruction group.
 * \param[in,out] offset_bytes The cumulative shader offset (in bytes).
 */
static inline void calc_lengths(pco_igrp *igrp, unsigned *offset_bytes)
{
   unsigned total_length = 0;

   igrp->enc.len.hdr = pco_igrp_hdr_bytes(igrp->variant.hdr);
   total_length += igrp->enc.len.hdr;

   igrp->enc.len.lower_srcs = pco_src_bytes(igrp->variant.lower_src);
   total_length += igrp->enc.len.lower_srcs;

   igrp->enc.len.upper_srcs = pco_src_bytes(igrp->variant.upper_src);
   total_length += igrp->enc.len.upper_srcs;

   igrp->enc.len.iss = pco_iss_bytes(igrp->variant.iss);
   total_length += igrp->enc.len.iss;

   igrp->enc.len.dests = pco_dst_bytes(igrp->variant.dest);
   total_length += igrp->enc.len.dests;

   pco_foreach_phase_in_igrp (igrp, phase) {
      switch (igrp->hdr.alutype) {
      case PCO_ALUTYPE_MAIN:
         if (phase == PCO_OP_PHASE_BACKEND) {
            igrp->enc.len.instrs[phase] =
               pco_backend_bytes(igrp->variant.instr[phase].backend);
         } else {
            igrp->enc.len.instrs[phase] =
               pco_main_bytes(igrp->variant.instr[phase].main);
         }
         break;

      case PCO_ALUTYPE_BITWISE:
         igrp->enc.len.instrs[phase] =
            pco_bitwise_bytes(igrp->variant.instr[phase].bitwise);
         break;

      case PCO_ALUTYPE_CONTROL:
         igrp->enc.len.instrs[phase] =
            pco_ctrl_bytes(igrp->variant.instr[phase].control);
         break;

      default:
         UNREACHABLE("");
      }

      total_length += igrp->enc.len.instrs[phase];
   }

   igrp->enc.len.word_padding = total_length % 2;
   total_length += igrp->enc.len.word_padding;

   igrp->enc.len.total = total_length;

   /* Set igrp header length and decode-assist. */
   igrp->hdr.length = igrp->enc.len.total / 2;
   igrp->hdr.da = calc_da(igrp);

   /* Set offset and update running offset byte count. */
   igrp->enc.offset = *offset_bytes;
   *offset_bytes += igrp->enc.len.total;
}

/**
 * \brief Calculates the alignment padding to be applied to
 *        the last instruction group in the shader.
 *
 * \param[in,out] last_igrp The last instruction group.
 * \param[in,out] offset_bytes The cumulative shader offset (in bytes).
 */
static inline void calc_align_padding(pco_igrp *last_igrp,
                                      unsigned *offset_bytes)
{
   /* We should never end up with a completely empty shader. */
   assert(last_igrp);

   unsigned total_align = last_igrp->enc.len.total % ROGUE_ICACHE_ALIGN;
   unsigned offset_align = last_igrp->enc.offset % ROGUE_ICACHE_ALIGN;

   if (total_align) {
      unsigned padding = ROGUE_ICACHE_ALIGN - total_align;
      *offset_bytes += padding;

      /* Pad the size of the last igrp. */
      last_igrp->enc.len.align_padding += padding;
      last_igrp->enc.len.total += padding;

      /* Update the last igrp header length. */
      last_igrp->hdr.length = last_igrp->enc.len.total / 2;
   }

   if (offset_align) {
      unsigned padding = ROGUE_ICACHE_ALIGN - offset_align;
      *offset_bytes += padding;

      /* Pad the size of the penultimate igrp. */
      pco_igrp *penultimate_igrp = pco_prev_igrp(last_igrp);

      /* If we only have one igrp then its offset will be zero. */
      assert(penultimate_igrp);

      penultimate_igrp->enc.len.align_padding += padding;
      penultimate_igrp->enc.len.total += padding;

      /* Update the penultimate igrp header length. */
      penultimate_igrp->hdr.length = penultimate_igrp->enc.len.total / 2;

      /* Update the offset of the last igrp. */
      last_igrp->enc.offset += padding;
   }
}

/**
 * \brief Converts a PCO instruction to an instruction group.
 *
 * \param[in] b PCO builder.
 * \param[in] instr PCO instruction.
 * \param[out] igrp PCO instruction group.
 * \param[in,out] offset_bytes The cumulative shader offset (in bytes).
 */
static bool can_bypass_copy_pair(const pco_instr *instr);

static void pco_instr_to_igrp(pco_builder *b,
                              pco_instr *instr,
                              pco_igrp *igrp,
                              unsigned *offset_bytes)
{
   /* Both original scalar writes remain in this group. One value uses P0's
    * MBYP and the other uses the existing external feedthrough. Preserve the
    * old two-ALU mapping for any form not covered by the physical guards.
    */
   bool copy_pair = can_bypass_copy_pair(instr);
   pco_ref second_source = pco_ref_null(), second_dest = pco_ref_null();
   if (copy_pair) {
      second_source = instr->src[1];
      second_dest = instr->dest[1];
      instr->op = PCO_OP_MBYP;
      instr->num_srcs = instr->num_dests = 1;
   }
   pco_map_igrp(igrp, instr);
   if (copy_pair) {
      assert(igrp->hdr.oporg == PCO_OPORG_P0 && !igrp->hdr.w1p);
      igrp->hdr.w1p = true;
      igrp->dests.w[1] = igrp->dests.w[0];
      igrp->dests.w[0] = second_dest;
      igrp->srcs.s[2] = second_source;
      igrp->iss.is[0] = pco_ref_io(PCO_IO_S2);
      igrp->iss.is[4] = pco_ref_io(PCO_IO_FTE);
      igrp->iss.is[5] = pco_ref_io(PCO_IO_FT0);
      igrp->variant.hdr = pco_igrp_hdr_variant(igrp);
      igrp->variant.lower_src = pco_igrp_src_variant(igrp, false);
      igrp->variant.upper_src = pco_igrp_src_variant(igrp, true);
      igrp->variant.iss = pco_igrp_iss_variant(igrp);
      igrp->variant.dest = pco_igrp_dest_variant(igrp);
   }
   calc_lengths(igrp, offset_bytes);
   pco_builder_insert_igrp(b, igrp);
}

/* Pair only already legal scalar instructions. No arithmetic is combined and
 * no source is reordered: each operation keeps its own SAT and rounding point.
 */
static bool is_pairable_scalar_alu(pco_instr *instr, unsigned phase)
{
   switch (instr->op) {
   case PCO_OP_FADD:
   case PCO_OP_FMUL:
      if (instr->num_srcs != 2)
         return false;
      break;

   case PCO_OP_FMAD:
      if (instr->num_srcs != 3 || pco_instr_get_lp(instr))
         return false;
      break;

   default:
      return false;
   }

   if (instr->num_dests != 1 ||
       pco_instr_get_rpt(instr) != 1 ||
       pco_instr_get_exec_cnd(instr) != PCO_EXEC_CND_E1_ZX ||
       pco_instr_get_olchk(instr) || pco_instr_get_atom(instr) ||
       pco_instr_get_end(instr))
      return false;

   pco_ref dest = instr->dest[0];
   if (!pco_ref_is_temp(dest) || pco_ref_get_chans(dest) != 1 ||
       pco_ref_get_bits(dest) != 32 || pco_ref_has_mods_set(dest))
      return false;

   for (unsigned s = 0; s < instr->num_srcs; ++s) {
      pco_ref src = instr->src[s];
      if (!pco_ref_is_reg(src) || pco_ref_get_chans(src) != 1 ||
          pco_ref_get_bits(src) != 32)
         return false;

      /* These direct banks contain ordinary values, unlike mutable SPEC state.
       * Slot legality must still be checked after moving the second operation
       * to phase 1, particularly a SHARED input at FMAD S2 -> S5.
       */
      enum pco_reg_class reg_class = pco_ref_get_reg_class(src);
      if (reg_class != PCO_REG_CLASS_TEMP && reg_class != PCO_REG_CLASS_CONST &&
          reg_class != PCO_REG_CLASS_SHARED && reg_class != PCO_REG_CLASS_VTXIN)
         return false;

      if (src.oneminus || src.clamp || src.elem ||
          (src.abs && !pco_instr_src_has_abs(instr, s)) ||
          (src.neg && !pco_instr_src_has_neg(instr, s)) ||
          (src.flr && !pco_instr_src_has_flr(instr, s)))
         return false;

      enum pco_io io = PCO_IO_S0 + 3 * phase + s;
      if (!ref_src_map_valid(src, io, NULL))
         return false;
   }

   return true;
}

/* Scalar physical-register reuse, after RA and before grouping. This keeps the
 * instruction sequence and every arithmetic/conversion operation unchanged.
 */
static unsigned reuse_pack_channels(pco_instr *instr)
{
   switch (pco_instr_get_pck_fmt(instr)) {
   case PCO_PCK_FMT_U8888:
   case PCO_PCK_FMT_S8888:
   case PCO_PCK_FMT_U1010102:
   case PCO_PCK_FMT_S1010102:
      return 4;
   case PCO_PCK_FMT_U111110:
   case PCO_PCK_FMT_S111110:
   case PCO_PCK_FMT_F111110:
      return 3;
   case PCO_PCK_FMT_U1616:
   case PCO_PCK_FMT_S1616:
   case PCO_PCK_FMT_F16F16:
      return 2;
   case PCO_PCK_FMT_U32:
   case PCO_PCK_FMT_S32:
   case PCO_PCK_FMT_F32:
      return 1;
   default:
      return 0;
   }
}

static bool is_reuse_tail_instr(pco_instr *instr)
{
   if (is_pairable_scalar_alu(instr, 0))
      return true;

   /* A packed pixel-output write has no hidden TEMP destination. It may end
    * the shader and retain OLCHK; neither is moved or modified by this pass.
    */
   return instr->op == PCO_OP_PCK && instr->num_dests == 1 &&
          instr->num_srcs == 1 && pco_ref_is_reg(instr->dest[0]) &&
          pco_ref_get_reg_class(instr->dest[0]) == PCO_REG_CLASS_PIXOUT &&
          pco_ref_get_chans(instr->dest[0]) == 1 &&
          pco_ref_get_bits(instr->dest[0]) == 32 &&
          !pco_ref_has_mods_set(instr->dest[0]) &&
          pco_instr_get_exec_cnd(instr) == PCO_EXEC_CND_E1_ZX &&
          !pco_instr_get_atom(instr) && pco_ref_is_temp(instr->src[0]) &&
          pco_ref_get_bits(instr->src[0]) == 32 &&
          !pco_ref_has_mods_set(instr->src[0]) &&
          reuse_pack_channels(instr) != 0 &&
          pco_ref_get_chans(instr->src[0]) == reuse_pack_channels(instr) &&
          pco_instr_get_rpt(instr) == reuse_pack_channels(instr);
}

/* In this first implementation every admitted TEMP span is explicit and
 * full-width. Reject modes with additional/packed/implicit result registers,
 * rather than shrinking the allocation based on an incomplete span model.
 */
static bool has_known_reuse_spans(pco_instr *instr)
{
   if (is_reuse_tail_instr(instr))
      return true;

   switch (instr->op) {
   case PCO_OP_WDF:
      /* O_WDF has no modifiers; its group map hardcodes cc = e1_zx. */
      return instr->num_dests == 0 && instr->num_srcs == 1 &&
             pco_ref_is_drc(instr->src[0]);

   case PCO_OP_MBYP:
   case PCO_OP_MOVI32:
      return instr->num_dests == 1 && instr->num_srcs == 1 &&
             pco_instr_get_rpt(instr) == 1 &&
             pco_ref_is_temp(instr->dest[0]) &&
             pco_ref_get_chans(instr->dest[0]) == 1 &&
             !pco_ref_has_mods_set(instr->dest[0]) &&
             pco_ref_get_chans(instr->src[0]) == 1;

   case PCO_OP_DITR:
   case PCO_OP_DITRP: {
      unsigned count_src = instr->op == PCO_OP_DITR ? 2 : 3;
      if (instr->num_dests != 1 || instr->num_srcs != count_src + 1 ||
          pco_instr_get_f16(instr) || !pco_ref_is_temp(instr->dest[0]) ||
          !pco_ref_is_drc(instr->src[0]) ||
          !pco_ref_is_imm(instr->src[count_src]))
         return false;
      unsigned chans = pco_ref_get_imm(instr->src[count_src]);
      if (!chans || chans > 4 || pco_ref_get_chans(instr->dest[0]) != chans)
         return false;
      for (unsigned s = 1; s < count_src; ++s) {
         if (!pco_ref_is_reg(instr->src[s]) ||
             pco_ref_get_reg_class(instr->src[s]) != PCO_REG_CLASS_COEFF)
            return false;
      }
      return true;
   }

   case PCO_OP_SMP: {
      if (instr->num_dests != 1 || instr->num_srcs != 6 ||
          pco_instr_get_f16(instr) || pco_instr_get_wrt(instr) ||
          pco_instr_get_sb_mode(instr) != PCO_SB_MODE_NONE ||
          pco_instr_get_proj(instr) || pco_instr_get_array(instr) ||
          pco_instr_get_lod_mode(instr) != PCO_LOD_MODE_NORMAL ||
          pco_instr_get_pplod(instr) || pco_instr_get_tao(instr) ||
          pco_instr_get_soo(instr) || pco_instr_get_sno(instr) ||
          !pco_ref_is_temp(instr->dest[0]) ||
          !pco_ref_is_drc(instr->src[0]) ||
          !pco_ref_is_imm(instr->src[5]) ||
          !pco_ref_is_null(instr->src[4]))
         return false;
      unsigned chans = pco_ref_get_imm(instr->src[5]);
      if (!chans || chans > 4 || pco_ref_get_chans(instr->dest[0]) != chans)
         return false;
      for (unsigned s = 1; s <= 3; s += 2) {
         if (!pco_ref_is_reg(instr->src[s]) ||
             pco_ref_get_reg_class(instr->src[s]) != PCO_REG_CLASS_SHARED ||
             pco_ref_get_chans(instr->src[s]) != 4)
            return false;
      }
      unsigned coords;
      switch (pco_instr_get_dim(instr)) {
      case PCO_DIM_1D: coords = 1; break;
      case PCO_DIM_2D: coords = 2; break;
      case PCO_DIM_3D: coords = 3; break;
      default: return false;
      }
      return pco_ref_is_temp(instr->src[2]) &&
             pco_ref_get_chans(instr->src[2]) == coords;
   }

   default:
      return false;
   }
}

static bool overlaps_temp(pco_ref ref, pco_ref temp)
{
   return pco_ref_is_temp(ref) && pco_refs_are_overlapping_regs(ref, temp);
}

static bool can_pair_scalar_alu(pco_instr *first, pco_instr *second);

/* Preserve every currently legal adjacent dual-ALU pair. Reuse can otherwise
 * introduce a physical WAR between two consumers sharing the same old value.
 * These stack copies are inspected only; no list links or real IR are changed.
 */
static bool reuse_preserves_pairing(pco_instr *producer, pco_ref replacement)
{
   pco_ref original = producer->dest[0];
   bool original_live = false;
   pco_instr *prev = NULL;
   pco_instr projected_prev;
   pco_ref prev_src[3], prev_dest[1];

   pco_foreach_instr_in_block (instr, producer->parent_block) {
      if (!is_pairable_scalar_alu(instr, 0)) {
         pco_foreach_instr_dest (dest, instr)
            if (overlaps_temp(*dest, original))
               original_live = false;
         prev = NULL;
         continue;
      }
      pco_instr projected = *instr;
      pco_ref src[3], dest[1];
      projected.src = src;
      projected.dest = dest;
      for (unsigned s = 0; s < instr->num_srcs; ++s) {
         src[s] = instr->src[s];
         if (original_live && overlaps_temp(src[s], original))
            src[s].val = replacement.val;
      }
      dest[0] = instr->dest[0];
      if (instr == producer) {
         dest[0].val = replacement.val;
         original_live = true;
      } else if (original_live && overlaps_temp(dest[0], original)) {
         original_live = false;
      }

      if (prev && can_pair_scalar_alu(prev, instr) &&
          !can_pair_scalar_alu(&projected_prev, &projected))
         return false;

      projected_prev = projected;
      projected_prev.src = prev_src;
      projected_prev.dest = prev_dest;
      for (unsigned s = 0; s < instr->num_srcs; ++s)
         prev_src[s] = src[s];
      prev_dest[0] = dest[0];
      prev = instr;
   }
   return true;
}

/* The old value of replacement must be dead at producer. The replacement
 * cannot be overwritten before the last use of producer's result. Only scalar
 * ALU uses may be rewritten: a component of a vector source cannot be renamed
 * independently without breaking the contiguous-register constraint.
 */
static bool can_reuse_scalar_temp(pco_instr *producer, pco_ref replacement,
                                  bool explicit_scalar_users)
{
   pco_ref original = producer->dest[0];
   if (!pco_ref_is_temp(replacement) ||
       pco_ref_get_chans(replacement) != 1 ||
       pco_ref_get_bits(replacement) != 32 || replacement.val == original.val)
      return false;

   bool original_live = true;
   bool replacement_written = false;
   bool used = false;
   for (pco_instr *instr = pco_next_instr(producer);
        instr && instr->parent_block == producer->parent_block;
        instr = pco_next_instr(instr)) {
      pco_foreach_instr_src (psrc, instr) {
         if (!replacement_written && overlaps_temp(*psrc, replacement))
            return false;

         if (!original_live || !overlaps_temp(*psrc, original))
            continue;

         if (replacement_written || (!explicit_scalar_users && !is_pairable_scalar_alu(instr, 0)) ||
             pco_ref_get_chans(*psrc) != 1 ||
             pco_ref_get_bits(*psrc) != 32)
            return false;
         used = true;
      }

      pco_foreach_instr_dest (pdest, instr) {
         if (overlaps_temp(*pdest, original))
            original_live = false;
         if (overlaps_temp(*pdest, replacement))
            replacement_written = true;
      }
   }

   return used && reuse_preserves_pairing(producer, replacement);
}

static void reuse_scalar_temp(pco_instr *producer, pco_ref replacement)
{
   pco_ref original = producer->dest[0];
   producer->dest[0].val = replacement.val;

   for (pco_instr *instr = pco_next_instr(producer);
        instr && instr->parent_block == producer->parent_block;
        instr = pco_next_instr(instr)) {
      pco_foreach_instr_src (psrc, instr) {
         if (overlaps_temp(*psrc, original))
            psrc->val = replacement.val;
      }

      /* Read/modify/write uses the old value before producing the new one. */
      bool overwritten = false;
      pco_foreach_instr_dest (dest, instr)
         overwritten |= overlaps_temp(*dest, original);
      if (overwritten)
         break;
   }
}

static bool reuse_scalar_temps_in_tail(pco_instr *first)
{
   bool progress = false;
   for (pco_instr *instr = first;
        instr && instr->parent_block == first->parent_block;
        instr = pco_next_instr(instr)) {
      if (!is_pairable_scalar_alu(instr, 0))
         continue;

      pco_foreach_instr_src (psrc, instr) {
         if (psrc->val >= instr->dest[0].val || !can_reuse_scalar_temp(instr, *psrc, false))
            continue;

         reuse_scalar_temp(instr, *psrc);
         progress = true;
         break;
      }
   }
   return progress;
}

/* A new value can reuse a register that its neighbor still reads. Keep the
 * ordinary dual-ALU alias rules and place the new value in an already
 * allocated, dead scalar register when that makes the pair legal. */
static bool reassign_pair_dest(pco_instr *first, pco_instr *second)
{
   if (!second || first->parent_block != second->parent_block ||
       first->op != second->op || !is_pairable_scalar_alu(first, 0) ||
       !is_pairable_scalar_alu(second, 1) ||
       pco_instr_get_sat(first) != pco_instr_get_sat(second))
      return false;
   bool aliases_read = false;
   pco_foreach_instr_src (src, first)
      aliases_read |= overlaps_temp(*src, second->dest[0]);
   if (!aliases_read || overlaps_temp(first->dest[0], second->dest[0]))
      return false;

   pco_ref dest = second->dest[0];
   pco_instr projected = *second;
   projected.dest = &dest;
   for (unsigned reg = 0; reg < first->parent_func->temps; ++reg) {
      dest.val = reg;
      if (can_pair_scalar_alu(first, &projected) && can_reuse_scalar_temp(second, dest, true)) {
         reuse_scalar_temp(second, dest);
         return true;
      }
   }
   return false;
}

static void reassign_block_pair_dests(pco_block *block)
{
   pco_instr *first = pco_first_instr(block);
   while (first && first->parent_block == block) {
      pco_instr *second = pco_next_instr(first);
      if (can_pair_scalar_alu(first, second) || reassign_pair_dest(first, second))
         first = pco_next_instr(second);
      else
         first = second;
   }
}

/* Restrict the first implementation to one entry block, no indexed register
 * accesses, no spill reservations, and a final pure ALU/pixel-pack tail entered
 * with no pending DRC operations. Thus no new lifetime crosses control flow,
 * output sources stay contiguous, and asynchronous reads cannot observe a
 * source TEMP being overwritten earlier than before.
 */
static void reuse_scalar_temps(pco_shader *shader)
{
   if (shader->is_internal || shader->data.common.spilled_temps ||
       !list_is_singular(&shader->funcs))
      return;

   pco_foreach_func_in_shader (func, shader) {
      if (func->num_params || !list_is_singular(&func->body))
         return;
      pco_cf_node *node = pco_cf_node_head(&func->body);
      if (node->type != PCO_CF_NODE_TYPE_BLOCK)
         return;

      pco_block *block = pco_cf_node_as_block(node);
      pco_instr *tail = NULL;
      unsigned pending_drcs = 0;
      pco_foreach_instr_in_block (instr, block) {
         if (!has_known_reuse_spans(instr))
            return;

         pco_foreach_instr_dest (pdest, instr) {
            if (pco_ref_is_idx_reg(*pdest) ||
                (pco_ref_is_reg(*pdest) && pco_ref_get_bits(*pdest) != 32))
               return;
         }
         pco_foreach_instr_src (psrc, instr) {
            if (pco_ref_is_idx_reg(*psrc) ||
                (pco_ref_is_reg(*psrc) && pco_ref_get_bits(*psrc) != 32))
               return;
            if (!pco_ref_is_drc(*psrc))
               continue;
            if (psrc->val >= 32)
               return;

            unsigned bit = 1U << psrc->val;
            if (instr->op == PCO_OP_WDF ||
                ((instr->op == PCO_OP_DITR || instr->op == PCO_OP_DITRP) &&
                 pco_instr_get_exec_cnd(instr) == PCO_EXEC_CND_E1_ZX &&
                 pco_instr_get_sched(instr) == PCO_SCHED_WDF))
               pending_drcs &= ~bit;
            else
               pending_drcs |= bit;
         }

         if (!is_reuse_tail_instr(instr) || pending_drcs)
            tail = NULL;
         else if (!tail)
            tail = instr;
      }

      if (!tail || !reuse_scalar_temps_in_tail(tail))
         return;

      unsigned temps = 0;
      pco_foreach_instr_in_block (instr, block) {
         pco_foreach_instr_dest (pdest, instr) {
            if (pco_ref_is_temp(*pdest))
               temps = MAX2(temps, pdest->val + pco_ref_get_chans(*pdest));
         }
         pco_foreach_instr_src (psrc, instr) {
            if (pco_ref_is_temp(*psrc))
               temps = MAX2(temps, psrc->val + pco_ref_get_chans(*psrc));
         }
      }
      assert(temps <= func->temps);
      func->temps = temps;
      shader->data.common.temps = temps;
   }
}

/* The broader pairing census still has no hidden accesses. Interpolation
 * is complete before any ordinary instruction, and every later TEMP span
 * is directly encoded, synchronous, and independent of P0. */
static bool scalar_pair_block_safe(pco_block *block)
{
   bool scalar_started = false;
   pco_foreach_instr_in_block (instr, block) {
      if (pco_instr_has_exec_cnd(instr) && !pco_instr_has_default_exec(instr))
         return false;
      if (instr->op == PCO_OP_DITR || instr->op == PCO_OP_DITRP) {
         if (scalar_started || pco_instr_get_sched(instr) != PCO_SCHED_WDF ||
             !has_known_reuse_spans(instr))
            return false;
      } else {
         scalar_started = true;
         if (!is_reuse_tail_instr(instr)) {
            switch (instr->op) {
            case PCO_OP_FRCP: case PCO_OP_FRSQ: case PCO_OP_FLOG: case PCO_OP_FEXP:
            case PCO_OP_MIN: case PCO_OP_MAX: case PCO_OP_MBYP:
            case PCO_OP_BCMP: case PCO_OP_BCMP_ZSEL_TRUE: case PCO_OP_BCMP_ZSEL_FALSE:
            case PCO_OP_BCSEL:
               if (instr->num_dests != 1 || !pco_ref_is_temp(instr->dest[0]) ||
                   pco_ref_get_chans(instr->dest[0]) != 1 || pco_instr_get_rpt(instr) != 1)
                  return false;
               break;
            default:
               return false;
            }
         }
      }
      pco_foreach_instr_src (ref, instr)
         if (pco_ref_is_pred(*ref) || pco_ref_is_idx_reg(*ref) ||
             (pco_ref_is_reg(*ref) && pco_ref_get_bits(*ref) != 32))
            return false;
      pco_foreach_instr_dest (ref, instr)
         if (pco_ref_is_pred(*ref) || pco_ref_is_idx_reg(*ref) ||
             (pco_ref_is_reg(*ref) && pco_ref_get_bits(*ref) != 32))
            return false;
   }
   return true;
}

/* These additional explicit spans are used only to prove an unread result
 * lane. They do not authorize moving any wait or instruction.
 */
static bool sample_alpha_span_known(pco_instr *instr)
{
   if (instr->num_dests != 1 || !pco_ref_is_temp(instr->dest[0]))
      return false;

   unsigned srcs;
   switch (instr->op) {
   case PCO_OP_MBYP: {
      unsigned rpt = pco_instr_get_rpt(instr);
      return instr->num_srcs == 1 && rpt >= 2 && rpt <= 4 &&
             pco_ref_is_reg(instr->src[0]) &&
             pco_ref_get_chans(instr->dest[0]) == rpt &&
             pco_ref_get_chans(instr->src[0]) == rpt &&
             !pco_ref_has_mods_set(instr->src[0]);
   }
   case PCO_OP_BCMP: srcs = 2; break;
   case PCO_OP_BCSEL: srcs = 3; break;
   case PCO_OP_LOGICAL: srcs = 4; break;
   default: return false;
   }

   if (instr->num_srcs != srcs || pco_instr_get_rpt(instr) != 1 ||
       pco_ref_get_chans(instr->dest[0]) != 1)
      return false;

   for (unsigned s = 0; s < srcs; ++s) {
      pco_ref ref = instr->src[s];
      if (instr->op == PCO_OP_LOGICAL && !(s & 1) && pco_ref_is_null(ref))
         continue;
      if (!pco_ref_is_reg(ref) || pco_ref_get_chans(ref) != 1)
         return false;
   }
   return true;
}

/* rogue_get_temps() caps the hardware allocation at 248 TEMP words. */
enum { SAMPLE_ALPHA_TEMP_LIMIT = 248 };

static bool sample_alpha_temp_valid(pco_ref ref, unsigned temps)
{
   if (!pco_ref_is_temp(ref))
      return true;
   unsigned base = pco_ref_get_reg_index(ref);
   return base < temps && pco_ref_get_chans(ref) <= temps - base;
}

static bool ordinary_tagged_sample(pco_instr *instr)
{
   /* The shared preflight already checks the full-word spans, DRC, ordinary
    * result mode and lack of extra addressing operands.
    */
   return instr->op == PCO_OP_SMP && pco_instr_get_dim(instr) == PCO_DIM_2D &&
          pco_instr_get_fcnorm(instr) && !pco_instr_get_integer(instr) &&
          !pco_instr_get_nncoords(instr) &&
          pco_ref_get_imm(instr->src[5]) == 4;
}

/* Admit a single fragment block whose DRC operations have already been drained
 * by the existing scheduler. Reuse the explicit full-width span model above;
 * unfamiliar opcodes, packed/implicit sample results, stores, spills, indexed
 * accesses and control flow retain the original scheduling.
 *
 * This preflight happens before any list mutation. In particular, a matching
 * SMP/WDF pair must not conceal an older outstanding operation on either DRC.
 */
static pco_block *checked_sample_wait_block(pco_shader *shader, bool alpha_proof)
{
   if (shader->is_internal || shader->stage != MESA_SHADER_FRAGMENT ||
       shader->data.common.spilled_temps || !list_is_singular(&shader->funcs))
      return NULL;

   pco_func *func = pco_entrypoint(shader);
   if (!func || func->num_params || !list_is_singular(&func->body))
      return NULL;
   pco_cf_node *node = pco_cf_node_head(&func->body);
   if (node->type != PCO_CF_NODE_TYPE_BLOCK)
      return NULL;
   pco_block *block = pco_cf_node_as_block(node);
   unsigned pending = 0;
   unsigned temps = func->temps;
   bool tagged = false;
   if (alpha_proof && temps > SAMPLE_ALPHA_TEMP_LIMIT)
      return NULL;

   pco_foreach_instr_in_block (instr, block) {
      if ((!has_known_reuse_spans(instr) &&
           !(alpha_proof && sample_alpha_span_known(instr))) ||
          (pco_instr_has_exec_cnd(instr) && !pco_instr_has_default_exec(instr)))
         return NULL;

      if (alpha_proof) {
         if ((pco_instr_has_atom(instr) && pco_instr_get_atom(instr)) ||
             (instr->op != PCO_OP_PCK &&
              ((pco_instr_has_olchk(instr) && pco_instr_get_olchk(instr)) ||
               (pco_instr_has_end(instr) && pco_instr_get_end(instr)))))
            return NULL;
         if (instr->omit_sample_alpha) {
            if (!ordinary_tagged_sample(instr))
               return NULL;
            tagged = true;
         }
      }

      pco_foreach_instr_dest (pdest, instr) {
         if (!pco_ref_is_reg(*pdest) || pco_ref_get_bits(*pdest) != 32 ||
             pco_ref_has_mods_set(*pdest) ||
             (alpha_proof && !sample_alpha_temp_valid(*pdest, temps)))
            return NULL;
      }
      unsigned drcs = 0, bit = 0;
      pco_foreach_instr_src (psrc, instr) {
         if (pco_ref_is_idx_reg(*psrc) ||
             (pco_ref_is_reg(*psrc) && pco_ref_get_bits(*psrc) != 32))
            return NULL;
         if (alpha_proof &&
             ((!pco_ref_is_reg(*psrc) && !pco_ref_is_null(*psrc) &&
               !pco_ref_is_imm(*psrc) && !pco_ref_is_drc(*psrc)) ||
              !sample_alpha_temp_valid(*psrc, temps)))
            return NULL;
         if (!pco_ref_is_drc(*psrc))
            continue;
         if (psrc->val >= _PCO_DRC_COUNT || pco_ref_has_mods_set(*psrc))
            return NULL;
         bit = 1U << psrc->val;
         ++drcs;
      }

      if (instr->op == PCO_OP_WDF) {
         if (drcs != 1 || pending != bit)
            return NULL;
         pending = 0;
      } else if (pending) {
         /* Require an immediate matching WDF in the input to this pass. */
         return NULL;
      } else if (instr->op == PCO_OP_DITR || instr->op == PCO_OP_DITRP) {
         if (drcs != 1 || pco_instr_get_sched(instr) != PCO_SCHED_WDF)
            return NULL;
      } else if (instr->op == PCO_OP_SMP) {
         if (drcs != 1 || pco_instr_get_olchk(instr) ||
             pco_instr_get_atom(instr) || pco_instr_get_end(instr) ||
             pco_instr_get_schedswap(instr) != PCO_SCHEDSWAP_NONE)
            return NULL;
         pco_foreach_instr_src (psrc, instr) {
            if (pco_ref_has_mods_set(*psrc))
               return NULL;
         }
         pending = bit;
      } else if (drcs) {
         return NULL;
      }
   }

   return pending || (alpha_proof && !tagged) ? NULL : block;
}

static pco_block *sample_wait_block(pco_shader *shader)
{
   return checked_sample_wait_block(shader, false);
}

/* The preflight establishes straight-line default execution, explicit
 * full-word TEMP spans and immediate matching waits. Inspect the live physical
 * version of the fourth word, not every later occurrence of its register
 * number. In reverse order: inspect the new result, kill writes, then add
 * reads (including an SMP that uses its own destination as coords).
 */
static void retain_unread_sample_alpha(pco_block *block)
{
   BITSET_DECLARE(live, SAMPLE_ALPHA_TEMP_LIMIT);
   BITSET_ZERO(live);
   pco_foreach_instr_in_block_rev (instr, block) {
      if (instr->omit_sample_alpha &&
          BITSET_TEST(live, pco_ref_get_reg_index(instr->dest[0]) + 3))
         instr->omit_sample_alpha = false;

      pco_foreach_instr_dest (dest, instr) {
         if (pco_ref_is_temp(*dest)) {
            unsigned base = pco_ref_get_reg_index(*dest);
            for (unsigned c = 0; c < pco_ref_get_chans(*dest); ++c)
               BITSET_CLEAR(live, base + c);
         }
      }
      pco_foreach_instr_src (src, instr) {
         if (pco_ref_is_temp(*src)) {
            unsigned base = pco_ref_get_reg_index(*src);
            for (unsigned c = 0; c < pco_ref_get_chans(*src); ++c)
               BITSET_SET(live, base + c);
         }
      }
   }
}

static pco_block *mark_unread_sample_alpha(pco_shader *shader)
{
   pco_block *block = checked_sample_wait_block(shader, true);
   if (block)
      retain_unread_sample_alpha(block);
   return block;
}

static void trim_unread_sample_alpha(pco_instr *instr)
{
   if (!instr->omit_sample_alpha)
      return;

   assert(ordinary_tagged_sample(instr));
   instr->omit_sample_alpha = false;
   /* Preserve the tested four-word shape of a request with SCHEDSWAP. */
   if (pco_instr_get_schedswap(instr) != PCO_SCHEDSWAP_NONE)
      return;

   instr->dest[0] = pco_ref_chans(instr->dest[0], 3);
   instr->src[5] = pco_ref_imm8(3);
}

/* Only ordinary scalar operations may run while the sample is pending. Keep
 * arithmetic, source modifiers, rounding and the order among these operations
 * intact. All memory, DRC, derivative, predicate, output and end/repeat/atomic
 * boundaries stop the window, including the next SMP even on a different DRC.
 */
static bool sample_wait_scalar(pco_instr *instr)
{
   if (is_pairable_scalar_alu(instr, 0))
      return true;
   if ((instr->op != PCO_OP_MBYP && instr->op != PCO_OP_MOVI32) ||
       !pco_instr_has_default_exec(instr) || pco_instr_get_rpt(instr) != 1 ||
       pco_instr_get_olchk(instr) || pco_instr_get_atom(instr) ||
       pco_instr_get_end(instr) || instr->num_dests != 1 || instr->num_srcs != 1)
      return false;

   pco_ref dest = instr->dest[0], src = instr->src[0];
   if (!pco_ref_is_temp(dest) || pco_ref_get_bits(dest) != 32 ||
       pco_ref_get_chans(dest) != 1 || pco_ref_has_mods_set(dest) ||
       pco_ref_get_bits(src) != 32 || pco_ref_get_chans(src) != 1)
      return false;
   if (instr->op == PCO_OP_MOVI32)
      return pco_ref_is_imm(src) && !pco_ref_has_mods_set(src);
   if (!pco_ref_is_reg(src) || src.oneminus || src.clamp || src.flr || src.elem)
      return false;
   enum pco_reg_class cls = pco_ref_get_reg_class(src);
   return cls == PCO_REG_CLASS_TEMP || cls == PCO_REG_CLASS_CONST ||
          cls == PCO_REG_CLASS_SHARED || cls == PCO_REG_CLASS_VTXIN;
}

static bool independent_of_sample(pco_instr *instr, const pco_instr *sample)
{
   /* Pending sample writes must not race with any group read or write. */
   pco_foreach_instr_dest (dest, instr) {
      if (pco_refs_are_overlapping_regs(*dest, sample->dest[0]))
         return false;
      /* Keep the complete sample input spans intact until its WDF. */
      pco_foreach_instr_src (src, sample) {
         if (pco_ref_is_reg(*src) && pco_refs_are_overlapping_regs(*dest, *src))
            return false;
      }
   }
   pco_foreach_instr_src (src, instr) {
      if (pco_ref_is_reg(*src) &&
          pco_refs_are_overlapping_regs(*src, sample->dest[0]))
         return false;
   }
   return true;
}

/* One request on each DRC, with no cross-request physical RAW/WAR/WAW.
 * Protect all inputs until both original waits have completed; do not assume
 * that sample coordinates/descriptors have been latched when the SMP issues.
 */
static bool independent_sample_pair(const pco_instr *first, const pco_instr *second)
{
   if (pco_refs_are_overlapping_regs(first->dest[0], second->dest[0]))
      return false;
   pco_foreach_instr_src (src, first) {
      if (pco_ref_is_reg(*src) &&
          pco_refs_are_overlapping_regs(second->dest[0], *src))
         return false;
   }
   pco_foreach_instr_src (src, second) {
      if (pco_ref_is_reg(*src) &&
          pco_refs_are_overlapping_regs(first->dest[0], *src))
         return false;
   }
   return true;
}

static pco_block *schedule_sample_waits(pco_shader *shader, bool *paired)
{
   *paired = false;
   pco_block *block = sample_wait_block(shader);
   if (!block)
      return NULL;

   pco_instr *sample = pco_first_instr(block);
   while (sample && sample->parent_block == block) {
      if (sample->op != PCO_OP_SMP) {
         sample = pco_next_instr(sample);
         continue;
      }
      pco_instr *wait = pco_next_instr(sample);
      assert(wait && wait->op == PCO_OP_WDF);
      assert(pco_refs_are_equal(wait->src[0], sample->src[0], false));
      pco_instr *last = wait;
      pco_instr *next = pco_next_instr(last);
      /* Bound compile work; keep the original wait and DRC assignment. */
      for (unsigned n = 0; n < 32 && next && next->parent_block == block; ++n) {
         if (!sample_wait_scalar(next) || !independent_of_sample(next, sample))
            break;
         last = next;
         next = pco_next_instr(next);
      }
      if (next && next->parent_block == block && next->op == PCO_OP_SMP &&
          independent_sample_pair(sample, next)) {
         pco_instr *second_wait = pco_next_instr(next);
         assert(second_wait && second_wait->op == PCO_OP_WDF);
         assert(pco_refs_are_equal(second_wait->src[0], next->src[0], false));
         /* The whole-block preflight established no older request on either
          * DRC and an immediate matching wait after each original SMP. Issue
          * the second request on the other DRC, then retain both waits before
          * allowing any consumer, register reuse, third request or output.
          */
         enum pco_drc other = pco_ref_get_drc(sample->src[0]) == PCO_DRC_0 ?
                                PCO_DRC_1 : PCO_DRC_0;
         next->src[0] = pco_ref_drc(other);
         second_wait->src[0] = pco_ref_drc(other);
         list_del(&wait->link);
         list_add(&wait->link, &next->link);
         *paired = true;
         /* Both counters are drained before processing another candidate.
          * Skipping the paired SMP also avoids treating the newly inserted
          * first wait as its original matching wait.
          */
         sample = pco_next_instr(second_wait);
         continue;
      }
      if (last != wait) {
         list_del(&wait->link);
         list_add(&wait->link, &last->link);
      }
      sample = pco_next_instr(sample);
   }

   return block;
}

static bool can_pair_scalar_alu(pco_instr *first, pco_instr *second)
{
   if (!second || first->parent_block != second->parent_block ||
       first->op != second->op || !is_pairable_scalar_alu(first, 0) ||
       !is_pairable_scalar_alu(second, 1) ||
       pco_instr_get_sat(first) != pco_instr_get_sat(second))
      return false;

   /* Check physical aliases after RA. In particular, a dead source of first
    * may have been reused as second's destination (WAR).
    */
   if (pco_refs_are_overlapping_regs(first->dest[0], second->dest[0]))
      return false;

   for (unsigned s = 0; s < first->num_srcs; ++s) {
      if (pco_refs_are_overlapping_regs(first->dest[0], second->src[s]) ||
          pco_refs_are_overlapping_regs(second->dest[0], first->src[s]))
         return false;
   }

   return true;
}

/* The selection remains in the same execution mask as the immediately
 * preceding ALU. No predicate is written, no control/derivative/helper policy
 * changes, and the original arithmetic operation stays in P0 unchanged.
 */
static bool select_value_ref(pco_ref ref)
{
   if (!pco_ref_is_reg(ref) || pco_ref_get_bits(ref) != 32 ||
       pco_ref_get_chans(ref) != 1 || pco_ref_has_mods_set(ref))
      return false;

   enum pco_reg_class cls = pco_ref_get_reg_class(ref);
   return cls == PCO_REG_CLASS_TEMP || cls == PCO_REG_CLASS_CONST ||
          cls == PCO_REG_CLASS_SHARED || cls == PCO_REG_CLASS_VTXIN;
}

static bool is_plain_bcsel(pco_instr *instr)
{
   if (!instr || instr->op != PCO_OP_BCSEL || instr->num_srcs != 3 ||
       instr->num_dests != 1 || !pco_ref_is_temp(instr->dest[0]) ||
       !select_value_ref(instr->dest[0]))
      return false;
   u_foreach_bit64 (mod, pco_op_info[instr->op].mods) {
      if (pco_instr_mod_is_set(instr, mod))
         return false;
   }
   for (unsigned s = 0; s < 3; ++s) {
      if (!select_value_ref(instr->src[s]))
         return false;
   }
   return true;
}

/* If the select writes another register, removing the intermediate ALU write
 * requires its old result to be dead. Inspect only the existing fully modelled
 * synchronous scalar/output tail, and reject anything opaque or conditional.
 */
static bool select_raw_result_dead(pco_instr *select, pco_ref raw)
{
   if (pco_refs_are_equal(select->dest[0], raw, true))
      return true;

   for (pco_instr *instr = pco_next_instr(select);
        instr && instr->parent_block == select->parent_block;
        instr = pco_next_instr(instr)) {
      if (!is_reuse_tail_instr(instr) &&
          instr->op != PCO_OP_MBYP && instr->op != PCO_OP_MOVI32)
         return false;
      if (!has_known_reuse_spans(instr) ||
          (pco_instr_has_exec_cnd(instr) &&
           pco_instr_get_exec_cnd(instr) != PCO_EXEC_CND_E1_ZX) ||
          (pco_instr_has_atom(instr) && pco_instr_get_atom(instr)))
         return false;

      pco_foreach_instr_src (src, instr) {
         if (overlaps_temp(*src, raw))
            return false;
      }
      pco_foreach_instr_dest (dest, instr) {
         if (!overlaps_temp(*dest, raw))
            continue;
         return pco_refs_are_equal(*dest, raw, true) &&
                (!pco_instr_has_rpt(instr) || pco_instr_get_rpt(instr) == 1) &&
                !pco_ref_has_mods_set(*dest);
      }
   }
   return true;
}

static bool can_pack_alu_select(pco_instr *alu, pco_instr *select,
                                bool preserve_dual, unsigned *arm)
{
   if (!is_pairable_scalar_alu(alu, 0) || !is_plain_bcsel(select) ||
       alu->parent_block != select->parent_block)
      return false;

   pco_instr *prev = pco_prev_instr(alu);
   if (preserve_dual && prev && prev->parent_block == alu->parent_block &&
       can_pair_scalar_alu(prev, alu))
      return false;

   pco_ref raw = alu->dest[0];
   bool first = pco_refs_are_equal(select->src[1], raw, true);
   bool second = pco_refs_are_equal(select->src[2], raw, true);
   if (first == second || overlaps_temp(select->src[0], raw))
      return false;
   *arm = first ? 1 : 2;
   pco_ref other = select->src[3 - *arm];
   if (overlaps_temp(other, raw) ||
       !ref_src_map_valid(other, PCO_IO_S3, NULL) ||
       !ref_src_map_valid(select->src[0], PCO_IO_S4, NULL))
      return false;

   return select_raw_result_dead(select, raw);
}

static void pack_scalar_alu_selects(pco_block *block, bool preserve_dual)
{
   pco_func *func = block->parent_func;
   pco_shader *shader = func->parent_shader;
   if (shader->is_internal || shader->data.common.spilled_temps ||
       !list_is_singular(&shader->funcs) ||
       func->type != PCO_FUNC_TYPE_ENTRYPOINT || func->num_params ||
       !list_is_singular(&func->body) ||
       pco_cf_node_head(&func->body)->type != PCO_CF_NODE_TYPE_BLOCK)
      return;

   for (pco_instr *alu = pco_first_instr(block);
        alu && alu->parent_block == block;) {
      pco_instr *select = pco_next_instr(alu);
      unsigned arm;
      if (!can_pack_alu_select(alu, select, preserve_dual, &arm)) {
         alu = select;
         continue;
      }
      pco_instr *next = pco_next_instr(select);
      unsigned n = alu->num_srcs;
      pco_instr *pair = pco_instr_create(func, 1, n + 2);
      switch (alu->op) {
      case PCO_OP_FADD:
         pair->op = arm == 1 ? PCO_OP_FADD_BCSEL : PCO_OP_FADD_BCSEL_REV;
         break;
      case PCO_OP_FMUL:
         pair->op = arm == 1 ? PCO_OP_FMUL_BCSEL : PCO_OP_FMUL_BCSEL_REV;
         break;
      case PCO_OP_FMAD:
         pair->op = arm == 1 ? PCO_OP_FMAD_BCSEL : PCO_OP_FMAD_BCSEL_REV;
         break;
      default: UNREACHABLE("unpairable ALU/select");
      }
      pair->dest[0] = select->dest[0];
      for (unsigned s = 0; s < n; ++s)
         pair->src[s] = alu->src[s];
      pair->src[n] = select->src[3 - arm];
      pair->src[n + 1] = select->src[0];
      pco_instr_set_sat(pair, pco_instr_get_sat(alu));
      pco_builder b = pco_builder_create(func, pco_cursor_before_instr(alu));
      pco_builder_insert_instr(&b, pair);
      pco_instr_delete(alu);
      pco_instr_delete(select);
      alu = next;
   }
}

static enum pco_op mixed_scalar_pair_op(enum pco_op first, enum pco_op second);

static void pair_scalar_alu(pco_instr *first, pco_instr *second)
{
   pco_instr *pair =
      pco_instr_create(first->parent_func, 2, first->num_srcs + second->num_srcs);
   if (first->op != second->op) {
      pair->op = mixed_scalar_pair_op(first->op, second->op);
   } else {
      switch (first->op) {
      case PCO_OP_FADD: pair->op = PCO_OP_FADD_PAIR; break;
      case PCO_OP_FMUL: pair->op = PCO_OP_FMUL_PAIR; break;
      case PCO_OP_FMAD: pair->op = PCO_OP_FMAD_PAIR; break;
      default: UNREACHABLE("unpairable ALU opcode");
      }
   }

   pair->dest[0] = first->dest[0];
   pair->dest[1] = second->dest[0];
   for (unsigned s = 0; s < first->num_srcs; ++s)
      pair->src[s] = first->src[s];
   for (unsigned s = 0; s < second->num_srcs; ++s)
      pair->src[first->num_srcs + s] = second->src[s];
   pco_instr_set_sat(pair, pco_instr_get_sat(first));

   pco_builder b =
      pco_builder_create(first->parent_func, pco_cursor_before_instr(first));
   pco_builder_insert_instr(&b, pair);
   pco_instr_delete(first);
   pco_instr_delete(second);
}

static void pair_scalar_alu_in_block(pco_block *block)
{
   pco_instr *first = pco_first_instr(block);
   while (first && first->parent_block == block) {
      pco_instr *second = pco_next_instr(first);
      if (!can_pair_scalar_alu(first, second)) {
         first = second;
         continue;
      }

      /* Save the continuation before deleting either instruction. A safe
       * foreach would cache second, which is deleted by this transformation.
       */
      pco_instr *next = pco_next_instr(second);
      pair_scalar_alu(first, second);
      first = next;
   }
}

/* Preserve all existing homogeneous pairs. Among the remaining adjacent
 * scalars, allow different floating-point ALU opcodes to share phases 0/1.
 * No instruction moves past another instruction, async operation or barrier.
 */
static bool can_pair_mixed_scalar_alu(pco_instr *first, pco_instr *second)
{
   if (!second || first->parent_block != second->parent_block ||
       first->op == second->op || !is_pairable_scalar_alu(first, 0) ||
       !is_pairable_scalar_alu(second, 1) ||
       pco_instr_get_sat(first) != pco_instr_get_sat(second))
      return false;

   if (pco_refs_are_overlapping_regs(first->dest[0], second->dest[0]))
      return false;

   /* Different opcodes can have different arities. Check all physical source
    * ranges, including FMAD's third source, in both directions.
    */
   for (unsigned s = 0; s < second->num_srcs; ++s) {
      if (pco_refs_are_overlapping_regs(first->dest[0], second->src[s]))
         return false;
   }
   for (unsigned s = 0; s < first->num_srcs; ++s) {
      if (pco_refs_are_overlapping_regs(second->dest[0], first->src[s]))
         return false;
   }
   return true;
}

static enum pco_op mixed_scalar_pair_op(enum pco_op first, enum pco_op second)
{
   switch (first) {
   case PCO_OP_FADD:
      switch (second) {
      case PCO_OP_FMUL: return PCO_OP_FADD_FMUL_PAIR;
      case PCO_OP_FMAD: return PCO_OP_FADD_FMAD_PAIR;
      default: UNREACHABLE("invalid second mixed scalar opcode");
      }
   case PCO_OP_FMUL:
      switch (second) {
      case PCO_OP_FADD: return PCO_OP_FMUL_FADD_PAIR;
      case PCO_OP_FMAD: return PCO_OP_FMUL_FMAD_PAIR;
      default: UNREACHABLE("invalid second mixed scalar opcode");
      }
   case PCO_OP_FMAD:
      switch (second) {
      case PCO_OP_FADD: return PCO_OP_FMAD_FADD_PAIR;
      case PCO_OP_FMUL: return PCO_OP_FMAD_FMUL_PAIR;
      default: UNREACHABLE("invalid second mixed scalar opcode");
      }
   default: UNREACHABLE("invalid first mixed scalar opcode");
   }
}

static void pair_mixed_scalar_alu_in_block(pco_block *block)
{
   pco_instr *first = pco_first_instr(block);
   while (first && first->parent_block == block) {
      pco_instr *second = pco_next_instr(first);
      pco_instr *phase0 = first, *phase1 = second;
      if (!can_pair_mixed_scalar_alu(first, second)) {
         if (!second || !can_pair_mixed_scalar_alu(second, first)) {
            first = second;
            continue;
         }
         /* The dependency checks are symmetric. An otherwise independent
          * operation may require P0 because its source bank cannot use S4/S5.
          */
         phase0 = second;
         phase1 = first;
      }

      pco_instr *next = pco_next_instr(second);
      pair_scalar_alu(phase0, phase1);
      first = next;
   }
}

/* A bounded post-RA schedule: A, COPY, B -> COPY, A, B. Only A moves.
 * COPY remains before B, including when B consumes the copied value. Existing
 * homogeneous/mixed pairs and ALU/select packing run first. Arithmetic, refs,
 * modifiers and per-instruction FP rounding points remain unchanged.
 */
static bool is_plain_alu_gap_copy(pco_instr *copy)
{
   if (!copy || copy->op != PCO_OP_MBYP || copy->num_dests != 1 ||
       copy->num_srcs != 1)
      return false;
   u_foreach_bit64 (mod, pco_op_info[copy->op].mods) {
      if (pco_instr_mod_is_set(copy, mod))
         return false;
   }
   pco_ref dest = copy->dest[0], src = copy->src[0];
   if (!pco_ref_is_temp(dest) || pco_ref_get_bits(dest) != 32 ||
       pco_ref_get_chans(dest) != 1 || pco_ref_has_mods_set(dest) ||
       !pco_ref_is_reg(src) || pco_ref_get_bits(src) != 32 ||
       pco_ref_get_chans(src) != 1 || pco_ref_has_mods_set(src))
      return false;
   return pco_ref_get_reg_class(src) == PCO_REG_CLASS_TEMP ||
          pco_ref_get_reg_class(src) == PCO_REG_CLASS_SHARED;
}

static bool copy_sink_prefix_drained(pco_instr *first)
{
   unsigned pending = 0;
   pco_foreach_instr_in_block (instr, first->parent_block) {
      if (instr == first)
         return !pending;
      unsigned drcs = 0;
      pco_foreach_instr_src (src, instr) {
         if (!pco_ref_is_drc(*src))
            continue;
         if (src->val >= _PCO_DRC_COUNT || pco_ref_has_mods_set(*src))
            return false;
         drcs |= 1U << src->val;
      }
      if (!drcs)
         continue;
      if (!pco_instr_has_default_exec(instr))
         return false;
      switch (instr->op) {
      case PCO_OP_WDF:
         pending &= ~drcs;
         break;
      case PCO_OP_DITR:
      case PCO_OP_DITRP:
         if (pco_instr_get_sched(instr) == PCO_SCHED_WDF) {
            pending &= ~drcs;
            break;
         }
         FALLTHROUGH;
      case PCO_OP_SMP:
         if (pending & drcs)
            return false;
         pending |= drcs;
         break;
      default:
         return false;
      }
   }
   return false;
}

static bool can_pair_any_scalar_alu(pco_instr *first, pco_instr *second)
{
   return first && second &&
          (can_pair_scalar_alu(first, second) ||
           can_pair_mixed_scalar_alu(first, second));
}

static bool can_sink_alu_across_copy(pco_instr *first,
                                     pco_instr *copy,
                                     pco_instr *second)
{
   if (!first || !copy || !second || !first->parent_block ||
       first->parent_block != copy->parent_block ||
       first->parent_block != second->parent_block ||
       pco_next_instr(first) != copy || pco_next_instr(copy) != second ||
       !is_plain_alu_gap_copy(copy) || !can_pair_any_scalar_alu(first, second))
      return false;

   pco_func *func = first->parent_func;
   pco_shader *shader = func->parent_shader;
   if (shader->is_internal || shader->stage != MESA_SHADER_FRAGMENT ||
       shader->data.common.spilled_temps ||
       !list_is_singular(&shader->funcs) ||
       func->type != PCO_FUNC_TYPE_ENTRYPOINT || func->num_params ||
       !list_is_singular(&func->body) ||
       pco_cf_node_head(&func->body) != &first->parent_block->cf_node ||
       !copy_sink_prefix_drained(first))
      return false;

   /* The admitted SHARED bank must be read-only in this function, including
    * indexed writes that could address the source. No application data read.
    */
   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_dest (dest, instr) {
         if ((pco_ref_is_reg(*dest) || pco_ref_is_idx_reg(*dest)) &&
             pco_ref_get_reg_class(*dest) == PCO_REG_CLASS_SHARED)
            return false;
      }
   }

   /* Never steal a component of an existing pair or ALU/select opportunity,
    * even if this helper is called before the normal priority passes.
    */
   pco_instr *prev = pco_prev_instr(first), *next = pco_next_instr(second);
   unsigned arm;
   if (can_pair_any_scalar_alu(prev, first) ||
       can_pair_any_scalar_alu(second, next) ||
       (next && can_pack_alu_select(second, next, true, &arm)))
      return false;

   /* These are precisely the edges changed by moving A below COPY. B stays
    * after COPY. A/B independence and phase-bank legality were checked above.
    */
   if (pco_refs_are_overlapping_regs(first->dest[0], copy->dest[0]) ||
       pco_refs_are_overlapping_regs(first->dest[0], copy->src[0]))
      return false;
   pco_foreach_instr_src (src, first) {
      if (pco_refs_are_overlapping_regs(copy->dest[0], *src))
         return false;
   }
   return true;
}

static bool sink_scalar_alu_across_copy_in_block(pco_block *block)
{
   bool progress = false;
   pco_instr *first = pco_first_instr(block);
   while (first && first->parent_block == block) {
      pco_instr *copy = pco_next_instr(first);
      pco_instr *second = copy ? pco_next_instr(copy) : NULL;
      if (!can_sink_alu_across_copy(first, copy, second)) {
         first = copy;
         continue;
      }
      pco_instr *next = pco_next_instr(second);
      list_del(&first->link);
      list_add(&first->link, &copy->link);
      progress = true;
      first = next;
   }
   return progress;
}


/* Fold terminal scalar or complete paired outputs. All plans are checked
 * against the original physical layout before any reference or modifier changes.
 */
#define OUTPUT_SAT_WINDOW 64

static bool output_sat_fp_allowed(const pco_shader *shader)
{
   if (shader->stage != MESA_SHADER_FRAGMENT || shader->is_internal ||
       shader->is_grouped || !shader->is_legalized || !shader->nir ||
       shader->nir->info.float_controls_execution_mode ||
       shader->data.common.spilled_temps || !list_is_singular(&shader->funcs))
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
            default: break;
            }
         }
      }
   }
   return true;
}

static bool output_sat_temp(pco_ref ref, unsigned chans)
{
   return pco_ref_is_temp(ref) && !pco_ref_is_idx_reg(ref) &&
          pco_ref_get_bits(ref) == 32 && pco_ref_get_chans(ref) == chans &&
          !pco_ref_has_mods_set(ref);
}

static bool output_sat_pair_arity(enum pco_op op, unsigned n[2])
{
   switch (op) {
   case PCO_OP_FADD_PAIR:
   case PCO_OP_FMUL_PAIR:
   case PCO_OP_FADD_FMUL_PAIR:
   case PCO_OP_FMUL_FADD_PAIR: n[0] = 2; n[1] = 2; return true;
   case PCO_OP_FMAD_PAIR: n[0] = 3; n[1] = 3; return true;
   case PCO_OP_FADD_FMAD_PAIR:
   case PCO_OP_FMUL_FMAD_PAIR: n[0] = 2; n[1] = 3; return true;
   case PCO_OP_FMAD_FADD_PAIR:
   case PCO_OP_FMAD_FMUL_PAIR: n[0] = 3; n[1] = 2; return true;
   default: return false;
   }
}

static bool output_sat_default_mods(const pco_instr *instr, bool sat, bool pack)
{
   u_foreach_bit64 (mod, pco_op_info[instr->op].mods) {
      if ((sat && mod == PCO_OP_MOD_SAT) ||
          (pack && (mod == PCO_OP_MOD_PCK_FMT || mod == PCO_OP_MOD_RPT ||
                    mod == PCO_OP_MOD_OLCHK || mod == PCO_OP_MOD_END ||
                    mod == PCO_OP_MOD_ROUNDZERO || mod == PCO_OP_MOD_SCALE)))
         continue;
      if (pco_instr_mod_is_set(instr, mod))
         return false;
   }
   return true;
}

static bool output_sat_pair(const pco_instr *instr)
{
   unsigned n[2];
   if (!output_sat_pair_arity(instr->op, n) || instr->num_dests != 2 ||
       instr->num_srcs != n[0] + n[1] ||
       !output_sat_default_mods(instr, true, false))
      return false;
   for (unsigned d = 0; d < 2; ++d) {
      if (!output_sat_temp(instr->dest[d], 1))
         return false;
   }
   pco_foreach_instr_src (src, instr) {
      if (!pco_ref_is_reg(*src) || pco_ref_is_idx_reg(*src) ||
          pco_ref_get_bits(*src) != 32 || pco_ref_get_chans(*src) != 1 ||
          src->elem || src->clamp || src->oneminus)
         return false;
      enum pco_reg_class cls = pco_ref_get_reg_class(*src);
      if (cls != PCO_REG_CLASS_TEMP && cls != PCO_REG_CLASS_SHARED &&
          cls != PCO_REG_CLASS_CONST && cls != PCO_REG_CLASS_VTXIN)
         return false;
   }
   return !pco_refs_are_overlapping_regs(instr->dest[0], instr->dest[1]);
}

static bool output_sat_plain_clamp(const pco_instr *instr)
{
   return instr->op == PCO_OP_FADD_PAIR && output_sat_pair(instr) &&
          pco_instr_get_sat(instr) &&
          output_sat_temp(instr->src[0], 1) && output_sat_temp(instr->src[2], 1) &&
          pco_refs_are_equal(instr->src[1], pco_zero, true) &&
          pco_refs_are_equal(instr->src[3], pco_zero, true);
}

static bool output_sat_pack(const pco_instr *instr)
{
   return instr->op == PCO_OP_PCK && instr->num_dests == 1 &&
          instr->num_srcs == 1 && output_sat_temp(instr->src[0], 2) &&
          pco_ref_is_reg(instr->dest[0]) && !pco_ref_is_idx_reg(instr->dest[0]) &&
          pco_ref_get_reg_class(instr->dest[0]) == PCO_REG_CLASS_PIXOUT &&
          pco_ref_get_bits(instr->dest[0]) == 32 &&
          pco_ref_get_chans(instr->dest[0]) == 1 &&
          !pco_ref_has_mods_set(instr->dest[0]) &&
          pco_instr_get_pck_fmt(instr) == PCO_PCK_FMT_F16F16 &&
          pco_instr_get_rpt(instr) == 2 &&
          output_sat_default_mods(instr, false, true);
}

/* A narrow pure output window: no FT, predicates, indexed registers, async,
 * derivative, control or memory operations. Output writes remain in place.
 */
static bool output_sat_window_instr(const pco_instr *instr)
{
   if (output_sat_pair(instr) || output_sat_pack(instr))
      return true;
   if (instr->op != PCO_OP_FADD && instr->op != PCO_OP_FMUL &&
       instr->op != PCO_OP_FMAD && instr->op != PCO_OP_MOV &&
       instr->op != PCO_OP_MBYP)
      return false;
   if (instr->num_dests != 1 || !output_sat_temp(instr->dest[0], 1) ||
       !output_sat_default_mods(instr, true, false) ||
       (instr->op == PCO_OP_FMAD && pco_instr_get_lp(instr)))
      return false;
   pco_foreach_instr_src (src, instr) {
      if (!pco_ref_is_reg(*src) || pco_ref_is_idx_reg(*src) ||
          pco_ref_get_bits(*src) != 32 || pco_ref_get_chans(*src) != 1 ||
          src->elem || src->clamp || src->oneminus)
         return false;
      enum pco_reg_class cls = pco_ref_get_reg_class(*src);
      if (cls != PCO_REG_CLASS_TEMP && cls != PCO_REG_CLASS_SHARED &&
          cls != PCO_REG_CLASS_CONST && cls != PCO_REG_CLASS_VTXIN)
         return false;
   }
   return true;
}

static bool output_sat_reads(const pco_instr *instr, pco_ref ref)
{
   pco_foreach_instr_src (src, instr) {
      if (pco_refs_are_overlapping_regs(*src, ref))
         return true;
   }
   return false;
}

static bool output_sat_writes(const pco_instr *instr, pco_ref ref)
{
   pco_foreach_instr_dest (dest, instr) {
      if (pco_refs_are_overlapping_regs(*dest, ref))
         return true;
   }
   return false;
}

static pco_instr *output_sat_previous_write(pco_instr *at, pco_ref ref)
{
   pco_instr *instr = pco_prev_instr(at);
   for (unsigned n = 0; n < OUTPUT_SAT_WINDOW && instr &&
                        instr->parent_block == at->parent_block; ++n) {
      if (!output_sat_window_instr(instr))
         return NULL;
      if (output_sat_writes(instr, ref))
         return instr;
      instr = pco_prev_instr(instr);
   }
   return NULL;
}

/* Follow this physical definition, not the register name after its next write.
 * A producer's own reads precede its write and are deliberately not examined.
 */
static bool output_sat_only_use(pco_instr *writer, pco_ref value,
                                pco_instr *user, unsigned src_index)
{
   unsigned reads = 0;
   pco_instr *instr = pco_next_instr(writer);
   for (unsigned n = 0; n < OUTPUT_SAT_WINDOW; ++n) {
      if (!instr || instr->parent_block != writer->parent_block)
         return reads == 1;
      if (!output_sat_window_instr(instr))
         return false;
      pco_foreach_instr_src (src, instr) {
         if (!pco_refs_are_overlapping_regs(*src, value))
            continue;
         if (instr != user || (unsigned)(src - instr->src) != src_index)
            return false;
         ++reads;
      }
      if (output_sat_writes(instr, value))
         return reads == 1;
      instr = pco_next_instr(instr);
   }
   return false;
}

static bool output_sat_clear_until(pco_instr *producer, pco_instr *pack,
                                   pco_instr *clamp, pco_ref value,
                                   bool forbid_early_reads)
{
   bool before_clamp = true;
   pco_instr *instr = pco_next_instr(producer);
   for (unsigned n = 0; n < OUTPUT_SAT_WINDOW && instr &&
                        instr->parent_block == producer->parent_block; ++n) {
      if (instr == pack)
         return true;
      if (!output_sat_window_instr(instr))
         return false;
      if (instr == clamp) {
         before_clamp = false;
      } else if (output_sat_writes(instr, value) ||
                 (forbid_early_reads && before_clamp && output_sat_reads(instr, value))) {
         return false;
      }
      instr = pco_next_instr(instr);
   }
   return false;
}

static bool output_sat_pair_dests_valid(pco_instr *pair, const pco_ref dest[2])
{
   unsigned n[2];
   if (!output_sat_pair_arity(pair->op, n) ||
       pco_refs_are_overlapping_regs(dest[0], dest[1]))
      return false;
   for (unsigned s = 0; s < n[1]; ++s) {
      if (pco_refs_are_overlapping_regs(dest[0], pair->src[n[0] + s]))
         return false;
   }
   for (unsigned s = 0; s < n[0]; ++s) {
      if (pco_refs_are_overlapping_regs(dest[1], pair->src[s]))
         return false;
   }
   return true;
}

static bool output_sat_try_pack(pco_instr *pack)
{
   if (!output_sat_pack(pack))
      return false;
   pco_ref lane[2] = { pco_ref_chans(pack->src[0], 1),
                       pco_ref_offset(pco_ref_chans(pack->src[0], 1), 1) };
   pco_instr *clamp = output_sat_previous_write(pack, lane[0]);
   if (!clamp || clamp != output_sat_previous_write(pack, lane[1]) ||
       !output_sat_plain_clamp(clamp))
      return false;
   unsigned c[2];
   for (unsigned l = 0; l < 2; ++l) {
      c[l] = pco_refs_are_equal(clamp->dest[0], lane[l], true) ? 0 : 1;
      if (!pco_refs_are_equal(clamp->dest[c[l]], lane[l], true))
         return false;
   }
   if (c[0] == c[1])
      return false;
   pco_ref value[2] = {clamp->src[2 * c[0]], clamp->src[2 * c[1]]};
   pco_instr *producer = output_sat_previous_write(clamp, value[0]);
   if (!producer || producer != output_sat_previous_write(clamp, value[1]) ||
       !output_sat_pair(producer) || pco_instr_get_sat(producer))
      return false;
   unsigned d[2];
   for (unsigned l = 0; l < 2; ++l) {
      d[l] = pco_refs_are_equal(producer->dest[0], value[l], true) ? 0 : 1;
      if (!pco_refs_are_equal(producer->dest[d[l]], value[l], true) ||
          !output_sat_only_use(producer, value[l], clamp, 2 * c[l]) ||
          !output_sat_only_use(clamp, lane[l], pack, 0))
         return false;
   }
   if (d[0] == d[1])
      return false;

   /* First keep the original producer destinations and retain channel order.
    * Otherwise use the existing FSAT destinations, provided no earlier value
    * or other phase is clobbered. Same-phase read-modify-write remains legal.
    */
   pco_ref source = pack->src[0];
   source.val = value[0].val;
   bool keep = value[1].val == value[0].val + 1 &&
               ref_src_map_valid(source, PCO_IO_S2, NULL) &&
               output_sat_clear_until(producer, pack, clamp, value[0], false) &&
               output_sat_clear_until(producer, pack, clamp, value[1], false);
   pco_ref dest[2] = {producer->dest[0], producer->dest[1]};
   if (!keep) {
      dest[d[0]] = lane[0];
      dest[d[1]] = lane[1];
      if (!output_sat_pair_dests_valid(producer, dest) ||
          !output_sat_clear_until(producer, pack, clamp, lane[0], true) ||
          !output_sat_clear_until(producer, pack, clamp, lane[1], true))
         return false;
   }

   /* Whole-plan commit: no allocation, instruction move, format change, or
    * half-pair SAT. The single original clamp group is now redundant.
    */
   pco_instr_set_sat(producer, true);
   if (keep)
      pack->src[0] = source;
   else {
      producer->dest[0] = dest[0];
      producer->dest[1] = dest[1];
   }
   pco_instr_delete(clamp);
   return true;
}

/* The other lane of an output pack may be a constant or already saturated.
 * Fold an independently clamped scalar without splitting an existing pair or
 * changing a physical register. The same default-FP gate applies to both forms.
 */
static bool output_sat_try_scalar_pack(pco_instr *pack)
{
   pco_instr *producers[2] = {0}, *clamps[2] = {0};
   for (unsigned l = 0; l < 2; ++l) {
      pco_ref lane = pco_ref_offset(pco_ref_chans(pack->src[0], 1), l);
      pco_instr *clamp = output_sat_previous_write(pack, lane);
      if (!clamp || clamp->op != PCO_OP_FADD || clamp->num_dests != 1 ||
          clamp->num_srcs != 2 || !output_sat_window_instr(clamp) ||
          !pco_instr_get_sat(clamp) ||
          !pco_refs_are_equal(clamp->dest[0], lane, true) ||
          !pco_refs_are_equal(clamp->src[0], lane, true) ||
          !pco_refs_are_equal(clamp->src[1], pco_zero, true))
         continue;

      pco_instr *producer = output_sat_previous_write(clamp, lane);
      if (!producer || (producer->op != PCO_OP_FADD &&
                        producer->op != PCO_OP_FMUL &&
                        producer->op != PCO_OP_FMAD) ||
          producer->num_dests != 1 ||
          producer->num_srcs != (producer->op == PCO_OP_FMAD ? 3 : 2) ||
          !output_sat_window_instr(producer) || pco_instr_get_sat(producer) ||
          !pco_refs_are_equal(producer->dest[0], lane, true) ||
          !output_sat_only_use(producer, lane, clamp, 0) ||
          !output_sat_only_use(clamp, lane, pack, 0))
         continue;
      producers[l] = producer;
      clamps[l] = clamp;
   }

   /* Plans use distinct single-word destinations. No source, destination,
    * group pairing, pack position or format changes; remove only each clamp.
    */
   bool progress = false;
   for (unsigned l = 0; l < 2; ++l) {
      if (!producers[l])
         continue;
      pco_instr_set_sat(producers[l], true);
      pco_instr_delete(clamps[l]);
      progress = true;
   }
   return progress;
}

/* One prefix census tracks both DRCs. A narrow whitelist makes unknown
 * asynchronous, fixed-register, indexed and control paths keep their code.
 */
static bool output_sat_prefix_step(const pco_instr *instr, unsigned *pending)
{
   unsigned unused[2];
   if (!output_sat_pair_arity(instr->op, unused)) {
      switch (instr->op) {
      case PCO_OP_FADD: case PCO_OP_FMUL: case PCO_OP_FMAD:
      case PCO_OP_MOV: case PCO_OP_MBYP:
      case PCO_OP_FRCP: case PCO_OP_FRSQ: case PCO_OP_FLOG: case PCO_OP_FEXP:
      case PCO_OP_MIN: case PCO_OP_MAX:
      case PCO_OP_BCMP: case PCO_OP_SCMP: case PCO_OP_BCSEL:
      case PCO_OP_BCMP_ZSEL_TRUE: case PCO_OP_BCMP_ZSEL_FALSE:
      case PCO_OP_LOGICAL: case PCO_OP_PCK: case PCO_OP_UNPCK:
      case PCO_OP_DITR: case PCO_OP_DITRP: case PCO_OP_SMP: case PCO_OP_WDF:
         break;
      default: return false;
      }
   }
   if (pco_op_info[instr->op].has_target_cf_node ||
       !list_is_empty(&instr->phi_srcs))
      return false;
   pco_foreach_instr_dest (dest, instr) {
      if (!pco_ref_is_reg(*dest) || pco_ref_is_idx_reg(*dest) ||
          pco_ref_get_bits(*dest) != 32 ||
          (pco_ref_get_reg_class(*dest) != PCO_REG_CLASS_TEMP &&
           pco_ref_get_reg_class(*dest) != PCO_REG_CLASS_PIXOUT))
         return false;
   }
   unsigned drcs = 0;
   pco_foreach_instr_src (src, instr) {
      if (pco_ref_is_idx_reg(*src) ||
          (pco_ref_is_reg(*src) && pco_ref_get_bits(*src) != 32))
         return false;
      if (pco_ref_is_reg(*src)) {
         enum pco_reg_class cls = pco_ref_get_reg_class(*src);
         if (cls != PCO_REG_CLASS_TEMP && cls != PCO_REG_CLASS_SHARED &&
             cls != PCO_REG_CLASS_CONST && cls != PCO_REG_CLASS_VTXIN &&
             cls != PCO_REG_CLASS_COEFF && cls != PCO_REG_CLASS_PIXOUT)
            return false;
      }
      if (pco_ref_is_drc(*src)) {
         if (src->val >= _PCO_DRC_COUNT || pco_ref_has_mods_set(*src))
            return false;
         drcs |= 1U << src->val;
      } else if (!pco_ref_is_reg(*src) && !pco_ref_is_imm(*src) &&
                 !pco_ref_is_null(*src)) {
         return false;
      }
   }
   bool async = instr->op == PCO_OP_SMP || instr->op == PCO_OP_DITR ||
                instr->op == PCO_OP_DITRP || instr->op == PCO_OP_WDF;
   if (async && (!instr->num_srcs || !pco_ref_is_drc(instr->src[0]) ||
                 drcs != (1U << instr->src[0].val)))
      return false;
   if (!drcs)
      return true;
   if (!pco_instr_has_default_exec(instr))
      return false;
   switch (instr->op) {
   case PCO_OP_WDF: *pending &= ~drcs; return true;
   case PCO_OP_DITR:
   case PCO_OP_DITRP:
      if (pco_instr_get_sched(instr) == PCO_SCHED_WDF) {
         *pending &= ~drcs;
         return true;
      }
      FALLTHROUGH;
   case PCO_OP_SMP:
      if (*pending & drcs)
         return false;
      *pending |= drcs;
      return true;
   default: return false;
   }
}

static bool fold_output_sat_in_block(pco_shader *shader, pco_block *block)
{
   pco_func *func = block->parent_func;
   if (func->type != PCO_FUNC_TYPE_ENTRYPOINT || func->num_params ||
       !list_is_singular(&func->body) ||
       pco_cf_node_head(&func->body) != &block->cf_node ||
       !output_sat_fp_allowed(shader))
      return false;
   bool progress = false;
   unsigned pending = 0;
   pco_foreach_instr_in_block (instr, block) {
      if (!output_sat_prefix_step(instr, &pending))
         break;
      if (!pending && output_sat_pack(instr)) {
         progress |= output_sat_try_pack(instr);
         progress |= output_sat_try_scalar_pack(instr);
      }
   }
   return progress;
}

static bool is_packable_sample_coord_copy(pco_instr *copy, enum pco_io slot)
{
   /* S0 and S3 each have a single-source form with an 11-bit index.
    * W0 and W1 also both have an 11-bit dual-destination form.
    */
   return is_plain_alu_gap_copy(copy) && pco_ref_is_temp(copy->src[0]) &&
          ref_src_map_valid(copy->src[0], slot, NULL) &&
          pco_map_reg_index_bits(copy->src[0]) <= 11 &&
          pco_map_reg_index_bits(copy->dest[0]) <= 11;
}

static bool can_pack_sample_coord_copies(pco_instr *sample, pco_instr *first,
                                         pco_instr *second)
{
   if (sample->op != PCO_OP_SMP || !has_known_reuse_spans(sample) ||
       pco_instr_get_dim(sample) != PCO_DIM_2D ||
       pco_instr_get_nncoords(sample) || pco_instr_get_integer(sample) ||
       !pco_instr_has_default_exec(sample) || pco_instr_get_end(sample) ||
       pco_instr_get_olchk(sample) || pco_instr_get_atom(sample) ||
       pco_instr_get_schedswap(sample) != PCO_SCHEDSWAP_NONE ||
       !is_packable_sample_coord_copy(first, PCO_IO_S0) ||
       !is_packable_sample_coord_copy(second, PCO_IO_S3) ||
       first->parent_block != sample->parent_block ||
       second->parent_block != sample->parent_block ||
       pco_next_instr(first) != second || pco_next_instr(second) != sample)
      return false;

   pco_ref coords = sample->src[2];
   pco_ref first_dest = first->dest[0], second_dest = second->dest[0];
   return pco_ref_get_bits(coords) == 32 && !pco_ref_has_mods_set(coords) &&
          pco_refs_are_overlapping_regs(first_dest, coords) &&
          pco_refs_are_overlapping_regs(second_dest, coords) &&
          !pco_refs_are_overlapping_regs(first_dest, second_dest) &&
          !pco_refs_are_overlapping_regs(first_dest, second->src[0]) &&
          !pco_refs_are_overlapping_regs(second_dest, first->src[0]);
}

/* Keep the forwarded input intact until its own WDF. Until then, the old
 * coordinate writes must also be unobservable under the sample result span.
 */
static bool sample_coord_forward_window(pco_instr *sample, pco_ref coords,
                                        const pco_instr *other_pending)
{
   pco_ref result = sample->dest[0];
   unsigned own = 1U << pco_ref_get_drc(sample->src[0]);
   unsigned pending = own;
   if (other_pending) {
      if (!independent_sample_pair(other_pending, sample) ||
          pco_refs_are_overlapping_regs(coords, other_pending->dest[0]))
         return false;
      pending |= 1U << pco_ref_get_drc(other_pending->src[0]);
   }

   pco_instr *instr = pco_next_instr(sample);
   for (unsigned n = 0; n < 64 && instr &&
                        instr->parent_block == sample->parent_block;
        ++n, instr = pco_next_instr(instr)) {
      if (instr->op == PCO_OP_SMP || instr->op == PCO_OP_WDF) {
         if (!has_known_reuse_spans(instr) || instr->src[0].val >= _PCO_DRC_COUNT ||
             pco_ref_has_mods_set(instr->src[0]))
            return false;
         unsigned bit = 1U << pco_ref_get_drc(instr->src[0]);
         if (instr->op == PCO_OP_WDF) {
            if (!(pending & bit))
               return false;
            if (bit == own)
               return true;
            pending &= ~bit;
            continue;
         }
         if ((pending & bit) || !pco_instr_has_default_exec(instr) ||
             pco_instr_get_olchk(instr) || pco_instr_get_atom(instr) ||
             pco_instr_get_end(instr) ||
             pco_instr_get_schedswap(instr) != PCO_SCHEDSWAP_NONE)
            return false;
         pending |= bit;
      } else if (!sample_wait_scalar(instr) && !output_sat_pair(instr)) {
         return false;
      }

      if (output_sat_writes(instr, coords) || output_sat_writes(instr, result))
         return false;
      pco_foreach_instr_src (src, instr) {
         if (pco_ref_is_reg(*src) && pco_refs_are_overlapping_regs(*src, result))
            return false;
      }
   }
   return false;
}

static bool try_forward_sample_coords(pco_instr *sample, pco_instr *first,
                                     pco_instr *second,
                                     const pco_instr *other_pending)
{
   pco_ref old_coords = sample->src[2], result = sample->dest[0];
   unsigned old_base = pco_ref_get_temp(old_coords);
   unsigned result_base = pco_ref_get_temp(result);
   /* The original two coordinate writes are dead after the complete result
    * arrives. Both the copies and the admitted SMP have default execution.
    */
   if (pco_ref_get_bits(result) != 32 || pco_ref_has_mods_set(result) ||
       old_base < result_base ||
       old_base + 2 > result_base + pco_ref_get_chans(result))
      return false;

   bool first_is_low = pco_ref_get_temp(first->dest[0]) == old_base;
   pco_instr *low = first_is_low ? first : second;
   pco_instr *high = first_is_low ? second : first;
   pco_ref coords = old_coords;
   coords.val = pco_ref_get_temp(low->src[0]);
   if (pco_ref_get_temp(high->src[0]) != coords.val + 1 ||
       !ref_src_map_valid(coords, PCO_IO_S1, NULL) ||
       pco_map_reg_index_bits(coords) > pco_map_reg_index_bits(old_coords) ||
       pco_refs_are_overlapping_regs(coords, result) ||
       !sample_coord_forward_window(sample, coords, other_pending))
      return false;

   sample->src[2] = coords;
   /* Preserve the covering write if the removed copies used the alpha slot. */
   if (old_base + 2 > result_base + 3)
      sample->omit_sample_alpha = false;
   return true;
}

/* Use the already validated sample schedule. Two adjacent copies have the
 * same pending requests. Forward a complete coordinate when possible and
 * otherwise form the original copy pair. Neither changes the sample schedule.
 */
static void pack_sample_coord_copies(pco_block *block)
{
   const pco_instr *pending[_PCO_DRC_COUNT] = {0};
   pco_foreach_instr_in_block (sample, block) {
      if (sample->op != PCO_OP_SMP && sample->op != PCO_OP_WDF)
         continue;

      enum pco_drc drc = pco_ref_get_drc(sample->src[0]);
      if (sample->op == PCO_OP_WDF) {
         pending[drc] = NULL;
         continue;
      }
      enum pco_drc other = drc == PCO_DRC_0 ? PCO_DRC_1 : PCO_DRC_0;
      bool counter_free = !pending[drc];
      pending[drc] = sample;

      pco_instr *second = pco_prev_instr(sample);
      pco_instr *first = pco_prev_instr(second);
      if (!can_pack_sample_coord_copies(sample, first, second))
         continue;

      if (!counter_free || !try_forward_sample_coords(sample, first, second, pending[other])) {
         pco_builder b =
            pco_builder_create(sample->parent_func, pco_cursor_before_instr(first));
         pco_mbyp2(&b, first->dest[0], second->dest[0], first->src[0], second->src[0]);
      }
      pco_instr_delete(first);
      pco_instr_delete(second);
   }
}

/* Sink waits from the already-validated sample schedule after all ALU pairing
 * and other physical rewrites. Each candidate is an entire group. The first
 * wait of an adjacent pair stops at the second wait, and we visit it only once.
 */
static bool is_sample_schedswap_prep(pco_instr *instr);

static void schedule_late_sample_waits_impl(pco_block *block, bool coordinate_only)
{
   pco_instr *pending[_PCO_DRC_COUNT] = {0};

   pco_foreach_instr_in_block (instr, block) {
      if (instr->op == PCO_OP_SMP) {
         enum pco_drc drc = pco_ref_get_drc(instr->src[0]);
         assert(!pending[drc]);
         pending[drc] = instr;
         continue;
      }
      if (instr->op != PCO_OP_WDF)
         continue;

      enum pco_drc drc = pco_ref_get_drc(instr->src[0]);
      enum pco_drc other = drc == PCO_DRC_0 ? PCO_DRC_1 : PCO_DRC_0;
      pco_instr *sample = pending[drc];
      assert(sample);

      /* The final traversal only opens windows blocked by a paired copy.
       * All other waits keep the result of the original scheduling pass.
       */
      if (coordinate_only) {
         pco_instr *next = pco_next_instr(instr);
         if (!next || next->parent_block != block || next->op != PCO_OP_MBYP2) {
            pending[drc] = NULL;
            continue;
         }
      }

      pco_instr *last = instr;
      for (unsigned n = 0; n < 32; ++n) {
         pco_instr *next = pco_next_instr(last);
         if (!next || next->parent_block != block)
            break;

         if (next->op == PCO_OP_SMP) {
            if (pco_ref_get_drc(next->src[0]) != other || pending[other] ||
                !independent_sample_pair(sample, next))
               break;
            pending[other] = next;
         } else {
            bool scalar = next->op != PCO_OP_MOVI32 && sample_wait_scalar(next);
            bool coordinate = coordinate_only && next->op == PCO_OP_MBYP2 &&
                              is_sample_schedswap_prep(next);
            if ((!scalar && !output_sat_pair(next) && !coordinate) ||
                !independent_of_sample(next, sample) ||
                (pending[other] && !independent_of_sample(next, pending[other])))
               break;
         }
         last = next;
      }

      pending[drc] = NULL;
      if (last != instr) {
         list_del(&instr->link);
         list_add(&instr->link, &last->link);
         /* Resume after the relocated wait. Any crossed SMP was recorded
          * above and remains pending on its own counter.
          */
      }
   }
}

static void schedule_late_sample_waits(pco_block *block)
{
   schedule_late_sample_waits_impl(block, false);
}

static bool is_sample_schedswap_prep(pco_instr *instr)
{
   if (instr->op != PCO_OP_MBYP2)
      return sample_wait_scalar(instr) || output_sat_pair(instr);

   return instr->num_dests == 2 && instr->num_srcs == 2 &&
          output_sat_default_mods(instr, false, false) &&
          output_sat_temp(instr->src[0], 1) && output_sat_temp(instr->src[1], 1) &&
          output_sat_temp(instr->dest[0], 1) && output_sat_temp(instr->dest[1], 1);
}

/* Full physical RAW/WAR/WAW, using each complete selected result span. */
static bool ready_issue_commutes(const pco_instr *a, const pco_instr *b)
{
   pco_foreach_instr_dest (dest, a) {
      pco_foreach_instr_dest (other, b) {
         if (pco_refs_are_overlapping_regs(*dest, *other))
            return false;
      }
      pco_foreach_instr_src (src, b) {
         if (pco_ref_is_reg(*src) &&
             pco_refs_are_overlapping_regs(*dest, *src))
            return false;
      }
   }
   pco_foreach_instr_dest (dest, b) {
      pco_foreach_instr_src (src, a) {
         if (pco_ref_is_reg(*src) &&
             pco_refs_are_overlapping_regs(*dest, *src))
            return false;
      }
   }
   return true;
}

static bool ready_issue_pure(pco_instr *instr)
{
   if (!is_sample_schedswap_prep(instr) || instr->op == PCO_OP_MOVI32)
      return false;
   pco_foreach_instr_src (src, instr) {
      if (!pco_ref_is_reg(*src) || pco_ref_is_idx_reg(*src))
         return false;
   }
   return true;
}

/* A ready first lane may release registers needed by the next request while
 * the second lane still needs the pending request. Split only if a complete
 * dependency-closed issue window can actually move before the existing wait.
 * No IR changes occur until the entire transaction has been checked.
 */
static pco_instr *try_ready_sample_issue(pco_instr *wait, pco_instr *pending)
{
   pco_block *block = wait->parent_block;
   pco_instr *pair = pco_next_instr(wait);
   if (!pair || pair->parent_block != block ||
       pair->op != PCO_OP_FADD_PAIR || !output_sat_pair(pair) ||
       !output_sat_default_mods(pair, false, false))
      return NULL;
   pco_foreach_instr_src (src, pair) {
      if (!output_sat_temp(*src, 1) || pco_map_reg_index_bits(*src) > 8)
         return NULL;
   }
   pco_foreach_instr_dest (dest, pair) {
      if (pco_map_reg_index_bits(*dest) > 8)
         return NULL;
   }

   pco_instr ready = *pair, late = *pair;
   ready.op = late.op = PCO_OP_FADD;
   memset(ready.mod, 0, sizeof(ready.mod));
   memset(late.mod, 0, sizeof(late.mod));
   pco_instr_set_rpt(&ready, 1);
   pco_instr_set_rpt(&late, 1);
   ready.num_dests = late.num_dests = 1;
   ready.num_srcs = late.num_srcs = 2;
   late.dest = pair->dest + 1;
   late.src = pair->src + 2;
   if (!is_pairable_scalar_alu(&ready, 0) ||
       !is_pairable_scalar_alu(&late, 0) ||
       !ready_issue_commutes(&ready, &late) ||
       !independent_of_sample(&ready, pending) ||
       independent_of_sample(&late, pending))
      return NULL;

   pco_instr *window[16];
   bool move[16] = {0};
   unsigned count = 0;
   pco_instr *next = pco_next_instr(pair), *sample = NULL;
   while (next && next->parent_block == block && count < ARRAY_SIZE(window)) {
      window[count++] = next;
      if (next->op == PCO_OP_SMP) {
         sample = next;
         break;
      }
      if (!ready_issue_pure(next))
         return NULL;
      next = pco_next_instr(next);
   }
   if (!sample || !has_known_reuse_spans(sample) ||
       pco_instr_get_dim(sample) != PCO_DIM_2D ||
       !pco_instr_get_fcnorm(sample) || pco_instr_get_integer(sample) ||
       pco_instr_get_nncoords(sample) ||
       (pco_ref_get_imm(sample->src[5]) != 3 &&
        pco_ref_get_imm(sample->src[5]) != 4) ||
       !pco_instr_has_default_exec(sample) || pco_instr_get_atom(sample) ||
       pco_instr_get_olchk(sample) || pco_instr_get_end(sample) ||
       pco_ref_get_drc(sample->src[0]) == pco_ref_get_drc(wait->src[0]) ||
       !independent_sample_pair(pending, sample))
      return NULL;

   /* A predecessor which cannot commute with any selected successor must
    * accompany it. The original order of selected instructions is retained.
    */
   move[count - 1] = true;
   for (int i = count - 2; i >= 0; --i) {
      for (unsigned j = i + 1; j < count; ++j) {
         if (move[j] && !ready_issue_commutes(window[i], window[j]))
            move[i] = true;
      }
   }
   for (unsigned i = 0; i < count; ++i) {
      if (!move[i])
         continue;
      if (!ready_issue_commutes(&late, window[i]) ||
          (window[i] != sample && !independent_of_sample(window[i], pending)))
         return NULL;
   }

   pco_builder b = pco_builder_create(block->parent_func,
                                     pco_cursor_before_instr(wait));
   pco_instr *last = pco_fadd(&b, ready.dest[0], ready.src[0], ready.src[1]);
   for (unsigned i = 0; i < count; ++i) {
      if (move[i]) {
         list_del(&window[i]->link);
         list_add(&window[i]->link, &last->link);
         last = window[i];
      }
   }
   b = pco_builder_create(block->parent_func, pco_cursor_before_instr(pair));
   pco_fadd(&b, late.dest[0], late.src[0], late.src[1]);
   pco_instr_delete(pair);
   return sample;
}

static void schedule_ready_sample_issues(pco_block *block)
{
   pco_instr *pending[_PCO_DRC_COUNT] = {0};
   pco_foreach_instr_in_block (instr, block) {
      if (instr->op != PCO_OP_SMP && instr->op != PCO_OP_WDF)
         continue;
      enum pco_drc drc = pco_ref_get_drc(instr->src[0]);
      if (instr->op == PCO_OP_SMP) {
         assert(!pending[drc]);
         pending[drc] = instr;
         continue;
      }
      assert(pending[drc]);
      enum pco_drc other = drc == PCO_DRC_0 ? PCO_DRC_1 : PCO_DRC_0;
      if (!pending[other])
         pending[other] = try_ready_sample_issue(instr, pending[drc]);
      pending[drc] = NULL;
   }
}

/* This pass renames a drained-to-drained suffix, not individual fence bits.
 * Prove the original request/wait pairing and physical lifetimes first.
 */
static bool free_counter_sample(pco_instr *instr)
{
   bool ordinary = instr->op == PCO_OP_SMP && has_known_reuse_spans(instr) &&
          pco_instr_get_dim(instr) == PCO_DIM_2D &&
          pco_instr_get_fcnorm(instr) && !pco_instr_get_integer(instr) &&
          !pco_instr_get_nncoords(instr) &&
          (pco_ref_get_imm(instr->src[5]) == 3 ||
           pco_ref_get_imm(instr->src[5]) == 4) &&
          pco_instr_has_default_exec(instr) && !pco_instr_get_atom(instr) &&
          !pco_instr_get_olchk(instr) && !pco_instr_get_end(instr) &&
          pco_instr_get_schedswap(instr) == PCO_SCHEDSWAP_NONE &&
          instr->src[0].val <= PCO_DRC_1 &&
          !pco_ref_has_mods_set(instr->src[0]);
   if (!ordinary || !output_sat_temp(instr->dest[0],
                                      pco_ref_get_imm(instr->src[5])))
      return false;
   for (unsigned s = 1; s <= 3; ++s) {
      if (pco_ref_is_idx_reg(instr->src[s]) ||
          pco_ref_get_bits(instr->src[s]) != 32 ||
          pco_ref_has_mods_set(instr->src[s]))
         return false;
   }
   return true;
}

static bool free_counter_pure(pco_instr *instr)
{
   if (!ready_issue_pure(instr))
      return false;
   pco_foreach_instr_dest (dest, instr) {
      if (!output_sat_temp(*dest, 1))
         return false;
   }
   return true;
}

static bool free_counter_suffix(pco_instr *first)
{
   pco_instr *active[_PCO_DRC_COUNT] = {0};
   for (pco_instr *i = first; i && i->parent_block == first->parent_block;
        i = pco_next_instr(i)) {
      if (i->op == PCO_OP_WDF) {
         if (!has_known_reuse_spans(i) || i->src[0].val > PCO_DRC_1 ||
             pco_ref_has_mods_set(i->src[0]) || !active[i->src[0].val])
            return false;
         active[i->src[0].val] = NULL;
         continue;
      }
      if (i->op == PCO_OP_SMP) {
         if (!free_counter_sample(i) || active[i->src[0].val])
            return false;
      } else {
         pco_foreach_instr_src (src, i) {
            if (pco_ref_is_drc(*src))
               return false;
         }
         if (!free_counter_pure(i) &&
             ((active[0] || active[1]) || !is_reuse_tail_instr(i)))
            return false;
      }
      for (unsigned d = 0; d < _PCO_DRC_COUNT; ++d) {
         if (active[d] && !independent_of_sample(i, active[d]))
            return false;
      }
      if (i->op == PCO_OP_SMP)
         active[i->src[0].val] = i;
   }
   return !active[0] && !active[1];
}

static bool free_counter_split(pco_instr *pair, pco_instr lane[2])
{
   if (pair->op != PCO_OP_FADD_PAIR || !output_sat_pair(pair) ||
       !output_sat_default_mods(pair, false, false))
      return false;
   pco_foreach_instr_src (src, pair) {
      enum pco_reg_class cls = pco_ref_get_reg_class(*src);
      if (pco_ref_has_mods_set(*src) || pco_map_reg_index_bits(*src) > 8 ||
          (cls != PCO_REG_CLASS_TEMP && cls != PCO_REG_CLASS_SHARED))
         return false;
   }
   for (unsigned n = 0; n < 2; ++n) {
      if (pco_map_reg_index_bits(pair->dest[n]) > 8)
         return false;
      lane[n] = *pair;
      lane[n].op = PCO_OP_FADD;
      memset(lane[n].mod, 0, sizeof(lane[n].mod));
      pco_instr_set_rpt(&lane[n], 1);
      lane[n].num_srcs = 2;
      lane[n].num_dests = 1;
      lane[n].src = pair->src + n * 2;
      lane[n].dest = pair->dest + n;
      if (!is_pairable_scalar_alu(&lane[n], 0))
         return false;
   }
   return ready_issue_commutes(&lane[0], &lane[1]);
}

/* Expand one mixed-ready pair inside a bounded pure window. Backward closure
 * moves every physical predecessor needed by the next request. A whole-suffix
 * DRC permutation preserves each request's own wait after moving the first
 * request to the free counter. No mutation is made before all proofs succeed.
 */
static bool free_counter_reads_result(const pco_instr *instr,
                                      const pco_instr *pending)
{
   pco_foreach_instr_src (src, instr) {
      if (pco_ref_is_reg(*src) &&
          pco_refs_are_overlapping_regs(*src, pending->dest[0]))
         return true;
   }
   return false;
}

static pco_instr *try_free_counter_issue(pco_instr *wait, pco_instr *pending)
{
   if (wait->op != PCO_OP_WDF || !has_known_reuse_spans(wait) ||
       wait->src[0].val > PCO_DRC_1 || pco_ref_has_mods_set(wait->src[0]) ||
       !free_counter_sample(pending) ||
       !pco_refs_are_equal(wait->src[0], pending->src[0], false))
      return NULL;
   pco_instr *window[17], *pair = NULL, *sample = NULL;
   pco_instr lane[2];
   bool move[17] = {0};
   unsigned count = 0, ready = 0, pair_at = 0;
   pco_instr *next = pco_next_instr(wait);
   for (unsigned n = 0; n < 16 && next &&
                        next->parent_block == wait->parent_block;
        ++n, next = pco_next_instr(next)) {
      if (next->op == PCO_OP_SMP) {
         window[count++] = sample = next;
         break;
      }
      if (!free_counter_pure(next))
         return NULL;
      if (!pair && free_counter_split(next, lane)) {
         bool first = independent_of_sample(&lane[0], pending);
         bool second = independent_of_sample(&lane[1], pending);
         /* Keep independently computable arithmetic paired when only its
          * writeback location is busy. Split only a true result consumer;
          * write-only hazards need a different allocation/cost treatment.
          */
         if (first != second &&
             free_counter_reads_result(&lane[first ? 1 : 0], pending)) {
            pair = next;
            ready = first ? 0 : 1;
            pair_at = count;
            window[count++] = &lane[0];
            window[count++] = &lane[1];
            continue;
         }
      }
      window[count++] = next;
   }
   if (!pair || !sample || !free_counter_sample(pending) ||
       !free_counter_sample(sample) ||
       pco_ref_get_drc(sample->src[0]) != pco_ref_get_drc(wait->src[0]) ||
       !independent_sample_pair(pending, sample) || !free_counter_suffix(sample))
      return NULL;
   move[count - 1] = true;
   for (int i = count - 2; i >= 0; --i) {
      for (unsigned j = i + 1; j < count; ++j) {
         if (move[j] && !ready_issue_commutes(window[i], window[j]))
            move[i] = true;
      }
   }
   if (!move[pair_at + ready] || move[pair_at + (ready ^ 1)])
      return NULL;
   for (unsigned i = 0; i < count; ++i) {
      if (move[i] && !independent_of_sample(window[i], pending))
         return NULL;
   }

   /* The original wait drains the only prefix request. Everything from the
    * next SMP onward had a verified empty-entry/empty-exit pairing, so swap
    * both counter names across the entire suffix, including every WDF.
    */
   for (pco_instr *i = sample; i && i->parent_block == wait->parent_block;
        i = pco_next_instr(i)) {
      if (i->op == PCO_OP_SMP || i->op == PCO_OP_WDF)
         i->src[0] = pco_ref_drc(pco_ref_get_drc(i->src[0]) ^ 1);
   }
   pco_builder b;
   for (unsigned i = 0; i < count; ++i) {
      if (!move[i])
         continue;
      if (window[i] == &lane[ready]) {
         b = pco_builder_create(wait->parent_block->parent_func,
                                pco_cursor_before_instr(wait));
         pco_fadd(&b, lane[ready].dest[0], lane[ready].src[0], lane[ready].src[1]);
      } else {
         list_del(&window[i]->link);
         list_add(&window[i]->link, wait->link.prev);
      }
   }
   pco_instr *late = &lane[ready ^ 1];
   b = pco_builder_create(wait->parent_block->parent_func,
                          pco_cursor_before_instr(pair));
   pco_fadd(&b, late->dest[0], late->src[0], late->src[1]);
   pco_instr_delete(pair);
   return sample;
}

static void schedule_free_counter_issues(pco_block *block)
{
   pco_instr *pending[_PCO_DRC_COUNT] = {0};
   pco_foreach_instr_in_block (instr, block) {
      if (instr->op != PCO_OP_SMP && instr->op != PCO_OP_WDF)
         continue;
      enum pco_drc drc = pco_ref_get_drc(instr->src[0]);
      if (instr->op == PCO_OP_SMP) {
         assert(!pending[drc]);
         pending[drc] = instr;
      } else {
         assert(pending[drc]);
         enum pco_drc other = drc == PCO_DRC_0 ? PCO_DRC_1 : PCO_DRC_0;
         if (!pending[other])
            pending[other] = try_free_counter_issue(instr, pending[drc]);
         pending[drc] = NULL;
      }
   }
}

static bool is_sample_schedswap_mode(const pco_instr *sample)
{
   return pco_instr_get_dim(sample) == PCO_DIM_2D &&
          pco_instr_get_fcnorm(sample) && !pco_instr_get_nncoords(sample) &&
          !pco_instr_get_integer(sample) &&
          pco_instr_get_mcu_cache_mode_ld(sample) == PCO_MCU_CACHE_MODE_LD_NORMAL;
}

static bool is_matching_sample_wait(pco_instr *wait, const pco_instr *sample)
{
   return wait && wait->parent_block == sample->parent_block &&
          wait->op == PCO_OP_WDF && has_known_reuse_spans(wait) &&
          pco_refs_are_equal(wait->src[0], sample->src[0], false);
}

/* Preserve both original waits. Only the second issue of a drained-to-drained
 * sample pair gets the hint, after all other physical rewrites are complete.
 */
static void set_paired_sample_schedswap(pco_block *block)
{
   const pco_instr *pending[2] = {0};
   pco_foreach_instr_in_block (instr, block) {
      if (instr->op == PCO_OP_DITR || instr->op == PCO_OP_DITRP) {
         if (pending[0] || pending[1] || !has_known_reuse_spans(instr) ||
             instr->src[0].val > PCO_DRC_1 || pco_ref_has_mods_set(instr->src[0]) ||
             !pco_instr_has_default_exec(instr) ||
             pco_instr_get_sched(instr) != PCO_SCHED_WDF)
            return;
         continue;
      }
      if (instr->op != PCO_OP_SMP && instr->op != PCO_OP_WDF) {
         if (!is_sample_schedswap_prep(instr) ||
             (pending[0] && !independent_of_sample(instr, pending[0])) ||
             (pending[1] && !independent_of_sample(instr, pending[1])))
            return;
         continue;
      }
      if (!has_known_reuse_spans(instr) || instr->src[0].val > PCO_DRC_1 ||
          pco_ref_has_mods_set(instr->src[0]))
         return;

      enum pco_drc drc = pco_ref_get_drc(instr->src[0]);
      if (instr->op == PCO_OP_WDF) {
         if (!pending[drc])
            return;
         pending[drc] = NULL;
         continue;
      }
      if (pending[drc] || !pco_instr_has_default_exec(instr) ||
          pco_instr_get_olchk(instr) || pco_instr_get_atom(instr) ||
          pco_instr_get_end(instr) ||
          pco_instr_get_schedswap(instr) != PCO_SCHEDSWAP_NONE)
         return;

      enum pco_drc other = drc == PCO_DRC_0 ? PCO_DRC_1 : PCO_DRC_0;
      const pco_instr *first = pending[other];
      if (first) {
         pco_instr *first_wait = pco_next_instr(instr);
         pco_instr *second_wait = pco_next_instr(first_wait);
         pco_instr *after_waits = pco_next_instr(second_wait);
         if (!is_matching_sample_wait(first_wait, first) ||
             !is_matching_sample_wait(second_wait, instr) ||
             (after_waits && after_waits->parent_block == block &&
              after_waits->op == PCO_OP_WDF))
            return;

         if (is_sample_schedswap_mode(first) &&
             is_sample_schedswap_mode(instr) && independent_sample_pair(first, instr))
            pco_instr_set_schedswap(instr, PCO_SCHEDSWAP_SWAP);
      }
      pending[drc] = instr;
   }
}


/**
 * \brief Groups PCO instructions into instruction groups.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
static bool can_bypass_copy_refs(const pco_ref dest[2], const pco_ref src[2])
{
   for (unsigned i = 0; i < 2; ++i) {
      if (!output_sat_temp(dest[i], 1) || !select_value_ref(src[i]) ||
          !ref_src_map_valid(src[i], i ? PCO_IO_S2 : PCO_IO_S0, NULL) ||
          pco_map_reg_index_bits(src[i]) > 11 || pco_map_reg_index_bits(dest[i]) > 11)
         return false;
   }
   return !pco_refs_are_overlapping_regs(dest[0], dest[1]) &&
          !pco_refs_are_overlapping_regs(dest[0], src[1]) &&
          !pco_refs_are_overlapping_regs(dest[1], src[0]);
}

static bool can_bypass_copy_pair(const pco_instr *instr)
{
   if (instr->op != PCO_OP_MBYP2 || instr->num_dests != 2 ||
       instr->num_srcs != 2)
      return false;
   u_foreach_bit64 (mod, pco_op_info[instr->op].mods) {
      if (pco_instr_mod_is_set(instr, mod))
         return false;
   }
   return can_bypass_copy_refs(instr->dest, instr->src);
}

/* Both halves of the existing output pack may be staged by independent raw
 * copies. Issue the copies together with the same writeback and lane order. */
static void pair_output_copies(pco_block *block)
{
   pco_foreach_instr_in_block (pack, block) {
      if (!output_sat_pack(pack))
         continue;
      pco_instr *second = pco_prev_instr(pack);
      /* Another packed color word may be emitted first. The paired
       * copies stay in place ahead of both output writes. */
      if (second && second->parent_block == block && output_sat_pack(second))
         second = pco_prev_instr(second);
      pco_instr *first = pco_prev_instr(second);
      if (!first || first->parent_block != block ||
          first->op != PCO_OP_MBYP || second->op != PCO_OP_MBYP ||
          !output_sat_default_mods(first, false, false) ||
          !output_sat_default_mods(second, false, false))
         continue;

      pco_ref dest[2] = { first->dest[0], second->dest[0] };
      pco_ref src[2] = { first->src[0], second->src[0] };
      if (!can_bypass_copy_refs(dest, src) ||
          !pco_refs_are_overlapping_regs(dest[0], pack->src[0]) ||
          !pco_refs_are_overlapping_regs(dest[1], pack->src[0]))
         continue;

      pco_builder b = pco_builder_create(block->parent_func, pco_cursor_before_instr(first));
      pco_mbyp2(&b, dest[0], dest[1], src[0], src[1]);
      pco_instr_delete(first);
      pco_instr_delete(second);
   }
}

/* Keep a scalar arithmetic result inside its group when its sole use is an
 * F32 comparison followed by a zero-arm bit selection. Arithmetic is neither
 * reassociated nor contracted: the original operation executes in P0, the
 * other comparison input is bypassed in P1, and TST/PCK/MOVC execute in P2.
 * Only a small synchronous physical-register window may be crossed.
 */
static bool alu_zsel_compare(pco_instr *instr, bool zero_select)
{
   if (zero_select ? (instr->op != PCO_OP_BCMP_ZSEL_TRUE &&
                      instr->op != PCO_OP_BCMP_ZSEL_FALSE) :
                     instr->op != PCO_OP_BCMP)
      return false;
   if (instr->num_dests != 1 || instr->num_srcs != (zero_select ? 3 : 2) ||
       !output_sat_temp(instr->dest[0], 1) ||
       pco_instr_get_tst_type_main(instr) != PCO_TST_TYPE_MAIN_F32)
      return false;
   switch (pco_instr_get_tst_op_main(instr)) {
   case PCO_TST_OP_MAIN_EQUAL: case PCO_TST_OP_MAIN_NOTEQUAL:
   case PCO_TST_OP_MAIN_LESS: case PCO_TST_OP_MAIN_LEQUAL:
   case PCO_TST_OP_MAIN_GREATER: case PCO_TST_OP_MAIN_GEQUAL:
      break;
   default: return false;
   }
   u_foreach_bit64 (mod, pco_op_info[instr->op].mods) {
      if (mod != PCO_OP_MOD_TST_OP_MAIN && mod != PCO_OP_MOD_TST_TYPE_MAIN &&
          pco_instr_mod_is_set(instr, mod))
         return false;
   }
   pco_foreach_instr_src (src, instr) {
      if (!select_value_ref(*src) || pco_ref_is_idx_reg(*src))
         return false;
   }
   return true;
}

static bool alu_zsel_crossable(pco_instr *instr)
{
   if (is_pairable_scalar_alu(instr, 0))
      return output_sat_default_mods(instr, false, false);
   if (is_plain_bcsel(instr) || alu_zsel_compare(instr, false) ||
       alu_zsel_compare(instr, true))
      return true;
   return instr->op == PCO_OP_MBYP && instr->num_dests == 1 &&
          instr->num_srcs == 1 && output_sat_temp(instr->dest[0], 1) &&
          select_value_ref(instr->src[0]) &&
          output_sat_default_mods(instr, false, false);
}

static enum pco_tst_op_main alu_zsel_swap(enum pco_tst_op_main op)
{
   /* Operand exchange, not predicate complement: unordered/NaN stays
    * unordered, and the chosen zero arm does not change.
    */
   switch (op) {
   case PCO_TST_OP_MAIN_LESS: return PCO_TST_OP_MAIN_GREATER;
   case PCO_TST_OP_MAIN_LEQUAL: return PCO_TST_OP_MAIN_GEQUAL;
   case PCO_TST_OP_MAIN_GREATER: return PCO_TST_OP_MAIN_LESS;
   case PCO_TST_OP_MAIN_GEQUAL: return PCO_TST_OP_MAIN_LEQUAL;
   case PCO_TST_OP_MAIN_EQUAL: case PCO_TST_OP_MAIN_NOTEQUAL: return op;
   default: UNREACHABLE("unsupported comparison");
   }
}

static pco_instr *try_pack_alu_zsel(pco_instr *alu)
{
   if (!is_pairable_scalar_alu(alu, 0) ||
       !output_sat_default_mods(alu, false, false) ||
       !output_sat_temp(alu->dest[0], 1) ||
       pco_map_reg_index_bits(alu->dest[0]) > 11)
      return NULL;
   for (unsigned s = 0; s < alu->num_srcs; ++s) {
      if (pco_ref_is_idx_reg(alu->src[s]) ||
          pco_map_reg_index_bits(alu->src[s]) > (s == 1 ? 8 : 11))
         return NULL;
   }
   pco_instr *select = pco_next_instr(alu);
   for (unsigned gap = 0; select && select->parent_block == alu->parent_block;
        ++gap, select = pco_next_instr(select)) {
      if (alu_zsel_compare(select, true)) {
         pco_ref raw = alu->dest[0];
         bool left = pco_refs_are_equal(select->src[0], raw, true);
         bool right = pco_refs_are_equal(select->src[1], raw, true);
         if (left != right) {
            pco_ref other = select->src[left ? 1 : 0];
            if (overlaps_temp(select->src[2], raw) ||
                !ref_src_map_valid(other, PCO_IO_S3, NULL) ||
                !ref_src_map_valid(select->src[2], PCO_IO_S4, NULL) ||
                pco_map_reg_index_bits(other) > 11 ||
                pco_map_reg_index_bits(select->src[2]) > 8 ||
                pco_map_reg_index_bits(select->dest[0]) > 11 ||
                !select_raw_result_dead(select, raw))
               return NULL;
            unsigned n = alu->num_srcs;
            bool zero_true = select->op == PCO_OP_BCMP_ZSEL_TRUE;
            enum pco_tst_op_main cmp = pco_instr_get_tst_op_main(select);
            pco_instr *pair = pco_instr_create(alu->parent_func, 1, n + 2);
            switch (alu->op) {
            case PCO_OP_FADD:
               pair->op = zero_true ? PCO_OP_FADD_ZSEL_TRUE : PCO_OP_FADD_ZSEL_FALSE;
               break;
            case PCO_OP_FMUL:
               pair->op = zero_true ? PCO_OP_FMUL_ZSEL_TRUE : PCO_OP_FMUL_ZSEL_FALSE;
               break;
            case PCO_OP_FMAD:
               pair->op = zero_true ? PCO_OP_FMAD_ZSEL_TRUE : PCO_OP_FMAD_ZSEL_FALSE;
               break;
            default: UNREACHABLE("unpairable arithmetic");
            }
            pair->dest[0] = select->dest[0];
            for (unsigned s = 0; s < n; ++s)
               pair->src[s] = alu->src[s];
            pair->src[n] = other;
            pair->src[n + 1] = select->src[2];
            pco_instr_set_tst_op_main(pair, left ? cmp : alu_zsel_swap(cmp));
            pco_builder b = pco_builder_create(alu->parent_func,
                                              pco_cursor_before_instr(select));
            pco_builder_insert_instr(&b, pair);
            pco_instr_delete(alu);
            pco_instr_delete(select);
            return pair;
         }
      }
      if (gap == 4 || !alu_zsel_crossable(select) ||
          !ready_issue_commutes(alu, select))
         break;
   }
   return NULL;
}

static void pack_alu_zero_selects(pco_block *block)
{
   pco_func *func = block->parent_func;
   if (!output_sat_fp_allowed(func->parent_shader) ||
       func->type != PCO_FUNC_TYPE_ENTRYPOINT || func->num_params ||
       !list_is_singular(&func->body) ||
       pco_cf_node_head(&func->body)->type != PCO_CF_NODE_TYPE_BLOCK)
      return;
   unsigned pending = 0;
   for (pco_instr *instr = pco_first_instr(block);
        instr && instr->parent_block == block;) {
      if (!pending) {
         pco_instr *pair = try_pack_alu_zsel(instr);
         if (pair) {
            instr = pco_next_instr(pair);
            continue;
         }
      }
      if (!output_sat_prefix_step(instr, &pending))
         break;
      instr = pco_next_instr(instr);
   }
}

/* A MIN/MAX may move only across known synchronous scalar operations.
 * All refs are direct and their complete physical spans are checked below.
 * SFUs, memory, asynchronous requests/waits and control remain barriers.
 */
static bool alu_minmax_plain(const pco_instr *instr)
{
   if ((instr->op != PCO_OP_MIN && instr->op != PCO_OP_MAX) ||
       instr->num_srcs != 2 || instr->num_dests != 1 ||
       !output_sat_temp(instr->dest[0], 1) ||
       pco_map_reg_index_bits(instr->dest[0]) > 11 ||
       pco_instr_get_tst_type_main(instr) != PCO_TST_TYPE_MAIN_F32 ||
       !output_sat_default_mods(instr, false, false))
      return false;
   pco_foreach_instr_src (src, instr) {
      if (!select_value_ref(*src) || pco_ref_is_idx_reg(*src))
         return false;
   }
   return true;
}

static bool alu_minmax_crossable(pco_instr *instr)
{
   if (pco_op_info[instr->op].has_target_cf_node ||
       !list_is_empty(&instr->phi_srcs))
      return false;
   if (is_pairable_scalar_alu(instr, 0))
      return output_sat_default_mods(instr, false, false);
   if (output_sat_pair(instr) || alu_minmax_plain(instr))
      return true;
   return instr->op == PCO_OP_MBYP && instr->num_dests == 1 &&
          instr->num_srcs == 1 && output_sat_temp(instr->dest[0], 1) &&
          select_value_ref(instr->src[0]) &&
          !pco_ref_is_idx_reg(instr->src[0]) &&
          output_sat_default_mods(instr, false, false);
}

/* Hoist a MIN/MAX consumer to its arithmetic producer; never move the
 * producer, whose operands may be overwritten by the intervening code.
 * Retain both original writes when they address different registers.
 * The adjacent case uses exactly the existing FT0/FT1/TST/MOVC mapping.
 */
static pco_instr *try_pack_alu_minmax(pco_instr *alu)
{
   if (!is_pairable_scalar_alu(alu, 0) ||
       !output_sat_default_mods(alu, false, false) ||
       !output_sat_temp(alu->dest[0], 1) ||
       pco_map_reg_index_bits(alu->dest[0]) > 11)
      return NULL;
   for (unsigned s = 0; s < alu->num_srcs; ++s) {
      if (pco_ref_is_idx_reg(alu->src[s]) ||
          pco_map_reg_index_bits(alu->src[s]) > (s == 1 ? 8 : 11))
         return NULL;
   }
   pco_ref raw = alu->dest[0];
   pco_instr *select = pco_next_instr(alu);
   bool left = false, right = false;
   /* Bound search cost without using shader identities or input values. */
   for (unsigned gap = 0; ; ++gap, select = pco_next_instr(select)) {
      if (!select || select->parent_block != alu->parent_block)
         return NULL;
      if (alu_minmax_plain(select)) {
         left = pco_refs_are_equal(select->src[0], raw, true);
         right = pco_refs_are_equal(select->src[1], raw, true);
         if (left != right)
            break;
      }
      if (gap == 8 || !alu_minmax_crossable(select))
         return NULL;
   }
   /* Hoisting the consumer must preserve every RAW/WAR/WAW relation. This
    * also proves that its raw input is still the original producer value,
    * its other input was already available, and no old destination use is
    * clobbered. The producer and every crossed instruction stay in order.
    */
   for (pco_instr *cross = pco_next_instr(alu); cross != select;
        cross = pco_next_instr(cross)) {
      if (!ready_issue_commutes(select, cross))
         return NULL;
   }
   pco_ref other = select->src[left ? 1 : 0];
   if (!ref_src_map_valid(other, PCO_IO_S3, NULL) ||
       pco_map_reg_index_bits(other) > 11)
      return NULL;
   bool keep = !pco_refs_are_equal(select->dest[0], raw, true);
   unsigned n = alu->num_srcs;
   pco_instr *pair = pco_instr_create(alu->parent_func, keep ? 2 : 1, n + 1);
   switch (alu->op) {
   case PCO_OP_FADD:
      pair->op = right ? (keep ? PCO_OP_FADD_MINMAX_RIGHT_KEEP : PCO_OP_FADD_MINMAX_RIGHT)
                       : (keep ? PCO_OP_FADD_MINMAX_LEFT_KEEP : PCO_OP_FADD_MINMAX_LEFT);
      break;
   case PCO_OP_FMUL:
      pair->op = right ? (keep ? PCO_OP_FMUL_MINMAX_RIGHT_KEEP : PCO_OP_FMUL_MINMAX_RIGHT)
                       : (keep ? PCO_OP_FMUL_MINMAX_LEFT_KEEP : PCO_OP_FMUL_MINMAX_LEFT);
      break;
   case PCO_OP_FMAD:
      pair->op = right ? (keep ? PCO_OP_FMAD_MINMAX_RIGHT_KEEP : PCO_OP_FMAD_MINMAX_RIGHT)
                       : (keep ? PCO_OP_FMAD_MINMAX_LEFT_KEEP : PCO_OP_FMAD_MINMAX_LEFT);
      break;
   default: UNREACHABLE("unpairable arithmetic");
   }
   pair->dest[0] = select->dest[0];
   if (keep)
      pair->dest[1] = raw;
   for (unsigned s = 0; s < n; ++s)
      pair->src[s] = alu->src[s];
   pair->src[n] = other;
   enum pco_tst_op_main cmp = select->op == PCO_OP_MIN ?
      PCO_TST_OP_MAIN_LESS : PCO_TST_OP_MAIN_GREATER;
   /* Exchanging operands keeps unordered false and preserves which operand
    * is returned on ties; complementing the predicate would not do so.
    */
   pco_instr_set_tst_op_main(pair, right ? alu_zsel_swap(cmp) : cmp);
   pco_builder b = pco_builder_create(alu->parent_func,
                                     pco_cursor_before_instr(alu));
   pco_builder_insert_instr(&b, pair);
   pco_instr_delete(alu);
   pco_instr_delete(select);
   return pair;
}

static bool alu_minmax_prefix_step(pco_instr *instr, unsigned *pending)
{
   /* The preceding zero-select pass produces only synchronous direct scalar
    * operations; their source, destination and header checks already passed.
    */
   switch (instr->op) {
   case PCO_OP_FADD_ZSEL_TRUE: case PCO_OP_FADD_ZSEL_FALSE:
   case PCO_OP_FMUL_ZSEL_TRUE: case PCO_OP_FMUL_ZSEL_FALSE:
   case PCO_OP_FMAD_ZSEL_TRUE: case PCO_OP_FMAD_ZSEL_FALSE:
      return true;
   default: return output_sat_prefix_step(instr, pending);
   }
}

static void pack_alu_minmax(pco_block *block)
{
   pco_func *func = block->parent_func;
   if (!output_sat_fp_allowed(func->parent_shader) ||
       func->type != PCO_FUNC_TYPE_ENTRYPOINT || func->num_params ||
       !list_is_singular(&func->body) ||
       pco_cf_node_head(&func->body)->type != PCO_CF_NODE_TYPE_BLOCK)
      return;
   unsigned pending = 0;
   for (pco_instr *instr = pco_first_instr(block);
        instr && instr->parent_block == block;) {
      if (!pending) {
         pco_instr *pair = try_pack_alu_minmax(instr);
         if (pair) {
            instr = pco_next_instr(pair);
            continue;
         }
      }
      if (!alu_minmax_prefix_step(instr, &pending))
         break;
      instr = pco_next_instr(instr);
   }
}

static bool scalar_pair_window_step(pco_instr *instr)
{
   if (alu_zsel_crossable(instr) || output_sat_pair(instr))
      return true;
   return instr->op == PCO_OP_FRSQ && instr->num_dests == 1 &&
          instr->num_srcs == 1 && output_sat_temp(instr->dest[0], 1) &&
          select_value_ref(instr->src[0]) &&
          output_sat_default_mods(instr, false, false);
}

static bool mixed_pair_window_step(pco_instr *instr)
{
   /* These compound scalar selects were just validated and formed by
    * pack_alu_zero_selects, with explicit, synchronous scalar spans.
    */
   switch (instr->op) {
   case PCO_OP_FADD_ZSEL_TRUE: case PCO_OP_FADD_ZSEL_FALSE:
   case PCO_OP_FMUL_ZSEL_TRUE: case PCO_OP_FMUL_ZSEL_FALSE:
   case PCO_OP_FMAD_ZSEL_TRUE: case PCO_OP_FMAD_ZSEL_FALSE:
      return true;
   default:
      return scalar_pair_window_step(instr);
   }
}

/* Complete at most one pair after the adjacent and compare/select passes.
 * Hoisting a direct scalar changes neither FP operations nor existing groups.
 * If its destination is busy, use only unused words in the last allocated
 * TEMP quantum and check the complete physical span of every crossed group.
 */
static void pair_across_scalar_window(pco_block *block, bool mixed)
{
   pco_func *func = block->parent_func;
   pco_shader *shader = func->parent_shader;
   unsigned temps = func->temps;
   if (temps != shader->data.common.temps || !output_sat_fp_allowed(shader))
      return;
   unsigned allocated = MIN2(ALIGN_POT(temps, ROGUE_USRM_GRANULARITY_IN_REGISTERS),
                             rogue_get_temps(shader->ctx->dev_info));

   pco_foreach_instr_in_block (anchor, block) {
      if (!is_pairable_scalar_alu(anchor, mixed ? 0 : 1))
         continue;
      pco_instr *later = pco_next_instr(anchor);
      for (unsigned gap = 0; later && gap <= 8;
           ++gap, later = pco_next_instr(later)) {
         if (later->parent_block != block ||
             !(mixed ? mixed_pair_window_step(later) : scalar_pair_window_step(later)))
            break;
         if (!gap || ((later->op != anchor->op) != mixed))
            continue;

         pco_ref dest = later->dest[0];
         pco_instr projected = *later;
         projected.dest = &dest;
         for (unsigned slot = temps; ; ++slot) {
            if (slot != temps)
               dest.val = slot - 1;
            bool later_first = can_pair_any_scalar_alu(&projected, anchor);
            bool legal = later_first || (mixed && can_pair_mixed_scalar_alu(anchor, &projected));
            for (pco_instr *cross = pco_next_instr(anchor); legal && cross != later;
                 cross = pco_next_instr(cross))
               legal = ready_issue_commutes(&projected, cross);

            if (legal && (slot == temps || can_reuse_scalar_temp(later, dest, true))) {
               if (slot != temps) {
                  reuse_scalar_temp(later, dest);
                  func->temps = shader->data.common.temps = slot;
               }
               list_del(&later->link);
               list_add(&later->link, anchor->link.prev);
               pair_scalar_alu(later_first ? later : anchor,
                               later_first ? anchor : later);
               return;
            }
            if (slot >= allocated)
               break;
         }
      }
   }
}

/* Replace a temporary multiply result by its Boolean test when the only
 * consumers are the comparison and then an in-place Boolean select.
 * Both arithmetic operations still issue together. The FMA keeps its
 * writeback and the F32 test observes the same multiply result in FT0.
 */
static void fold_dual_alu_compare(pco_block *block)
{
   pco_func *func = block->parent_func;
   pco_shader *shader = func->parent_shader;
   if (!output_sat_fp_allowed(shader))
      return;
   const pco_common_data *common = &shader->data.common;

   pco_foreach_instr_in_block (pair, block) {
      if (pair->op != PCO_OP_FMAD_FMUL_PAIR || !output_sat_pair(pair) ||
          pco_instr_get_sat(pair))
         continue;
      pco_ref raw = pair->dest[1];
      pco_instr *cmp = pco_next_instr(pair);
      unsigned gap = 0;
      for (; cmp && cmp->parent_block == block && gap <= 8;
           ++gap, cmp = pco_next_instr(cmp)) {
         if (!scalar_pair_window_step(cmp))
            break;
         bool accesses_raw = output_sat_reads(cmp, raw);
         pco_foreach_instr_dest (dest, cmp)
            accesses_raw |= overlaps_temp(*dest, raw);
         if (accesses_raw)
            break;
      }
      if (gap > 8 || !cmp || cmp->parent_block != block || !alu_zsel_compare(cmp, false))
         continue;

      bool left = pco_refs_are_equal(cmp->src[0], raw, true);
      if (left == pco_refs_are_equal(cmp->src[1], raw, true))
         continue;
      pco_ref threshold = cmp->src[left ? 1 : 0];
      if (pco_ref_get_reg_class(threshold) != PCO_REG_CLASS_SHARED ||
          threshold.val < common->fs_literals.start)
         continue;
      unsigned literal = threshold.val - common->fs_literals.start;
      if (literal >= common->fs_literals.count)
         continue;
      uint32_t exp = common->fs_literal_values[literal] & 0x7f800000;
      if (!exp || exp == 0x7f800000)
         continue;

      pco_instr *select = pco_next_instr(cmp);
      pco_ref flag = cmp->dest[0];
      if (!is_plain_bcsel(select) || select->parent_block != block ||
          !pco_refs_are_equal(select->src[0], flag, true) ||
          !pco_refs_are_equal(select->dest[0], flag, true) ||
          overlaps_temp(select->src[1], flag) || overlaps_temp(select->src[2], flag) ||
          !can_reuse_scalar_temp(cmp, raw, true))
         continue;

      /* The multiply moves to P0, leaving S2 free for the threshold.
       * P1 takes the three original FMA operands in their original order.
       */
      pco_ref src[] = { pair->src[3], pair->src[4], pair->src[0],
                        pair->src[1], pair->src[2], threshold };
      const enum pco_io io[] = { PCO_IO_S0, PCO_IO_S1, PCO_IO_S3,
                                 PCO_IO_S4, PCO_IO_S5, PCO_IO_S2 };
      bool encodable = true;
      for (unsigned s = 0; s < ARRAY_SIZE(src); ++s)
         encodable &= select_value_ref(src[s]) &&
                      ref_src_map_valid(src[s], io[s], NULL) &&
                      pco_map_reg_index_bits(src[s]) <=
                         (io[s] == PCO_IO_S1 || io[s] >= PCO_IO_S4 ? 8 : 11);
      if (!encodable)
         continue;

      enum pco_tst_op_main op = pco_instr_get_tst_op_main(cmp);
      pco_instr *folded = pco_instr_create(func, 2, ARRAY_SIZE(src));
      folded->op = PCO_OP_FMUL_FMAD_TEST_PAIR;
      folded->dest[0] = pair->dest[0];
      folded->dest[1] = raw;
      for (unsigned s = 0; s < ARRAY_SIZE(src); ++s)
         folded->src[s] = src[s];
      pco_instr_set_tst_op_main(folded, left ? op : alu_zsel_swap(op));
      pco_builder b = pco_builder_create(func, pco_cursor_before_instr(pair));
      pco_builder_insert_instr(&b, folded);
      reuse_scalar_temp(cmp, raw);
      pco_instr_delete(cmp);
      pco_instr_delete(pair);
      return;
   }
}

/* In a straight-line shader with an unused P0, a comparison can predicate
 * the log/multiply/exp that feeds a masked threshold. If the comparison is
 * false, either arm of the final select returns the same +0 bits. The final
 * select overwrites the only temporary modified by the predicated chain.
 */
static void predicate_masked_sfu(pco_block *block)
{
   pco_func *func = block->parent_func;
   if (!output_sat_fp_allowed(func->parent_shader) ||
       func->type != PCO_FUNC_TYPE_ENTRYPOINT || func->num_params ||
       !list_is_singular(&func->body) ||
       pco_cf_node_head(&func->body)->type != PCO_CF_NODE_TYPE_BLOCK)
      return;

   pco_foreach_instr_in_block (instr, block) {
      if (pco_op_info[instr->op].has_target_cf_node ||
          instr->op == PCO_OP_FLUSH_P0 ||
          (pco_instr_has_exec_cnd(instr) && !pco_instr_has_default_exec(instr)))
         return;
      pco_foreach_instr_src (src, instr)
         if (pco_ref_is_pred(*src))
            return;
      pco_foreach_instr_dest (dest, instr)
         if (pco_ref_is_pred(*dest))
            return;
   }

   unsigned pending = 0;
   pco_foreach_instr_in_block (log, block) {
      bool uses_drc = false;
      pco_foreach_instr_src (src, log)
         uses_drc |= pco_ref_is_drc(*src);
      if (uses_drc && !output_sat_prefix_step(log, &pending))
         return;
      if (pending || log->op != PCO_OP_FLOG ||
          !output_sat_default_mods(log, false, false) ||
          !output_sat_temp(log->dest[0], 1) ||
          !pco_refs_are_equal(log->dest[0], log->src[0], true))
         continue;

      pco_ref value = log->dest[0];
      pco_instr *mul = pco_next_instr(log);
      if (!mul || mul->op != PCO_OP_FMUL ||
          !output_sat_default_mods(mul, false, false) ||
          !pco_refs_are_equal(mul->dest[0], value, true) ||
          !select_value_ref(mul->src[0]) || !select_value_ref(mul->src[1]) ||
          (!pco_refs_are_equal(mul->src[0], value, true) &&
           !pco_refs_are_equal(mul->src[1], value, true)))
         continue;

      pco_instr *exp = pco_next_instr(mul);
      if (!exp || exp->op != PCO_OP_FEXP ||
          !output_sat_default_mods(exp, false, false) ||
          !pco_refs_are_equal(exp->dest[0], value, true) ||
          !pco_refs_are_equal(exp->src[0], value, true))
         continue;

      pco_instr *mask = pco_next_instr(exp);
      if (!mask || !alu_zsel_compare(mask, false) ||
          !ready_issue_commutes(mask, log) || !ready_issue_commutes(mask, mul) ||
          !ready_issue_commutes(mask, exp))
         continue;

      pco_instr *select = pco_next_instr(mask);
      if (!select ||
          (select->op != PCO_OP_FMUL_ZSEL_FALSE &&
           select->op != PCO_OP_FMUL_ZSEL_TRUE) ||
          !pco_refs_are_equal(select->dest[0], value, true) ||
          !pco_refs_are_equal(select->src[3], mask->dest[0], true) ||
          (!pco_refs_are_equal(select->src[0], value, true) &&
           !pco_refs_are_equal(select->src[1], value, true)))
         continue;

      pco_builder b = pco_builder_create(func, pco_cursor_before_instr(log));
      pco_bcmp_p0(&b,
                  mask->dest[0],
                  pco_p0,
                  mask->src[0],
                  mask->src[1],
                  .tst_op_main = pco_instr_get_tst_op_main(mask),
                  .tst_type_main = pco_instr_get_tst_type_main(mask));
      pco_instr_delete(mask);
      pco_instr_set_exec_cnd(log, PCO_EXEC_CND_E1_Z1);
      pco_instr_set_exec_cnd(mul, PCO_EXEC_CND_E1_Z1);
      pco_instr_set_exec_cnd(exp, PCO_EXEC_CND_E1_Z1);
      return;
   }
}

static bool initial_pixel_ditrp(pco_instr *instr)
{
   if (!instr || instr->op != PCO_OP_DITRP ||
       !has_known_reuse_spans(instr) || !pco_instr_has_default_exec(instr) ||
       pco_instr_get_itr_mode(instr) != PCO_ITR_MODE_PIXEL ||
       pco_instr_get_sched(instr) != PCO_SCHED_WDF || pco_instr_get_sat(instr))
      return false;

   unsigned count = pco_ref_get_imm(instr->src[3]);
   return output_sat_temp(instr->dest[0], count) &&
          pco_ref_get_bits(instr->src[1]) == 32 &&
          !pco_ref_has_mods_set(instr->src[1]) &&
          pco_ref_get_chans(instr->src[1]) == 4 * count &&
          pco_ref_get_bits(instr->src[2]) == 32 &&
          !pco_ref_has_mods_set(instr->src[2]) &&
          pco_ref_get_chans(instr->src[2]) == 4;
}

/* Combine adjacent perspective interpolations at entry. At this point the
 * assigned coefficient and destination spans are known, and there is no
 * earlier operation whose result would require the first wait.
 */
static void merge_initial_pixel_ditrp(pco_block *block)
{
   pco_func *func = block->parent_func;
   pco_shader *shader = func->parent_shader;
   if (shader->stage != MESA_SHADER_FRAGMENT || shader->is_internal ||
       func->type != PCO_FUNC_TYPE_ENTRYPOINT || func->num_params ||
       !list_is_singular(&func->body))
      return;

   pco_instr *first = pco_first_instr(block);
   if (!initial_pixel_ditrp(first))
      return;
   pco_instr *second = pco_next_instr(first);
   if (!initial_pixel_ditrp(second) ||
       !pco_refs_are_equal(first->src[0], second->src[0], true) ||
       !pco_refs_are_equal(first->src[2], second->src[2], true))
      return;

   unsigned count = pco_ref_get_imm(first->src[3]);
   if (pco_ref_get_temp(second->dest[0]) !=
          pco_ref_get_temp(first->dest[0]) + count ||
       pco_ref_get_coeff(second->src[1]) !=
          pco_ref_get_coeff(first->src[1]) + 4 * count)
      return;

   count += pco_ref_get_imm(second->src[3]);
   first->dest[0] = pco_ref_chans(first->dest[0], count);
   first->src[1] = pco_ref_chans(first->src[1], 4 * count);
   first->src[3] = pco_ref_val16(count);
   pco_instr_delete(second);
}

static bool internal_temp_span(pco_ref ref, unsigned limit)
{
   return pco_ref_is_temp(ref) &&
          pco_ref_get_temp(ref) + pco_ref_get_chans(ref) > limit;
}

static bool internal_temp_alias(pco_ref ref)
{
   return pco_ref_is_idx_reg(ref) ||
          (pco_ref_is_reg(ref) &&
           pco_map_reg_bank(ref) == PCO_REGBANK_SPECIAL &&
           pco_map_reg_index(ref) <= PCO_SR_INTL1 &&
           pco_map_reg_index(ref) + pco_ref_get_chans(ref) > PCO_SR_INTL0);
}

static bool internal_temp_group_safe(pco_igrp *group, unsigned limit)
{
   if (group->hdr.alutype == PCO_ALUTYPE_CONTROL) {
      const pco_instr *itr = group->instrs[PCO_OP_PHASE_CTRL];
      return (itr->op == PCO_OP_DITR || itr->op == PCO_OP_DITRP) &&
             pco_instr_get_sched(itr) == PCO_SCHED_WDF &&
             !pco_instr_get_f16(itr) &&
             !internal_temp_span(itr->dest[0], limit);
   }

   if (group->hdr.alutype != PCO_ALUTYPE_MAIN || group->hdr.atom)
      return false;

   pco_foreach_phase_in_igrp (group, phase) {
      pco_instr *instr = group->instrs[phase];
      switch (instr->op) {
      case PCO_OP_FADD: case PCO_OP_FMUL: case PCO_OP_FMAD: case PCO_OP_MBYP:
      case PCO_OP_FRCP: case PCO_OP_FRSQ: case PCO_OP_FLOG: case PCO_OP_FEXP:
      case PCO_OP_MIN: case PCO_OP_MAX: case PCO_OP_TST: case PCO_OP_PCK:
      case PCO_OP_MOVC:
         break;
      default:
         return false;
      }

      /* All accesses to a promoted value must go through the explicit
       * source/destination slots, never a directly encoded operand.
       */
      pco_foreach_instr_src (ref, instr) {
         if (internal_temp_alias(*ref) || internal_temp_span(*ref, limit))
            return false;
      }
      pco_foreach_instr_dest (ref, instr) {
         if (internal_temp_alias(*ref) || internal_temp_span(*ref, limit))
            return false;
      }
   }

   return true;
}

static void recalculate_group_layout(pco_block *block, unsigned *offset_bytes)
{
   *offset_bytes = pco_first_igrp(block)->enc.offset;
   pco_foreach_igrp_in_block (group, block) {
      group->variant.hdr = pco_igrp_hdr_variant(group);
      group->variant.lower_src = pco_igrp_src_variant(group, false);
      group->variant.upper_src = pco_igrp_src_variant(group, true);
      group->variant.dest = pco_igrp_dest_variant(group);
      calc_lengths(group, offset_bytes);
   }
}

static uint64_t group_temp_mask(const pco_ref *refs, unsigned count)
{
   uint64_t mask = 0;
   for (unsigned i = 0; i < count; ++i) {
      if (pco_ref_is_temp(refs[i]))
         mask |= BITFIELD64_RANGE(refs[i].val, pco_ref_get_chans(refs[i]));
   }
   return mask;
}

static bool mask_slice_group(pco_igrp *group, unsigned temps)
{
   if (group->hdr.alutype != PCO_ALUTYPE_MAIN ||
       group->hdr.cc != PCO_CC_E1_ZX ||
       !internal_temp_group_safe(group, temps))
      return false;

   for (unsigned s = 0; s < ARRAY_SIZE(group->srcs.s); ++s)
      if (internal_temp_alias(group->srcs.s[s]) ||
          internal_temp_span(group->srcs.s[s], temps))
         return false;

   for (unsigned d = 0; d < ARRAY_SIZE(group->dests.w); ++d)
      if (internal_temp_alias(group->dests.w[d]) ||
          internal_temp_span(group->dests.w[d], temps))
         return false;

   return true;
}

static bool mask_prefix_group(pco_igrp *group, unsigned temps)
{
   if (!mask_slice_group(group, temps) || group->hdr.rpt != 1 ||
       group->hdr.end || group->hdr.olchk)
      return false;
   for (unsigned d = 0; d < ARRAY_SIZE(group->dests.w); ++d)
      if (!pco_ref_is_null(group->dests.w[d]) &&
          !output_sat_temp(group->dests.w[d], 1))
         return false;
   pco_foreach_phase_in_igrp (group, phase) {
      pco_instr *instr = group->instrs[phase];
      pco_foreach_instr_src (src, instr)
         if (pco_ref_is_pred(*src))
            return false;
      pco_foreach_instr_dest (dest, instr)
         if (pco_ref_is_pred(*dest))
            return false;
   }
   return true;
}

/* Extend an already proven masked power chain to its independent prefix.
 * On masked lanes the select still writes +0. No value written by the
 * skipped prefix may be live beyond the select.
 */
static void extend_masked_sfu_slice(pco_igrp *cmp, unsigned *offset_bytes)
{
   if (!cmp)
      return;

   pco_block *block = cmp->parent_block;
   unsigned temps = cmp->parent_func->temps;
   if (!temps || temps > 64 || !output_sat_temp(cmp->dests.w[0], 1) ||
       cmp->dests.w[0].val >= temps)
      return;

   /* The comparison marker is emitted only by predicate_masked_sfu,
    * with three power groups followed by the fused zero-select.
    */
   pco_igrp *chain = pco_next_igrp(cmp);
   pco_igrp *select = pco_next_igrp(pco_next_igrp(pco_next_igrp(chain)));
   pco_ref mask = cmp->dests.w[0];
   if (!pco_refs_are_equal(select->srcs.s[4], mask, true))
      return;

   uint64_t overwritten = 0;
   uint64_t live = 0;
   for (pco_igrp *group = pco_next_igrp(select); group;
        group = pco_next_igrp(group)) {
      if (!mask_slice_group(group, temps))
         return;
      live |= group_temp_mask(group->srcs.s, ARRAY_SIZE(group->srcs.s)) &
              ~overwritten;
      overwritten |= group_temp_mask(group->dests.w, ARRAY_SIZE(group->dests.w));
   }

   uint64_t old_mask = BITFIELD64_BIT(mask.val);
   uint64_t select_reads = group_temp_mask(select->srcs.s, 4);
   if ((live | select_reads) & old_mask)
      return;

   uint64_t select_writes =
      group_temp_mask(select->dests.w, ARRAY_SIZE(select->dests.w));
   uint64_t cmp_reads = group_temp_mask(cmp->srcs.s, ARRAY_SIZE(cmp->srcs.s));
   uint64_t busy = live | cmp_reads | select_reads | select_writes;
   for (pco_igrp *group = chain; group != select; group = pco_next_igrp(group)) {
      busy |= group_temp_mask(group->srcs.s, ARRAY_SIZE(group->srcs.s));
      busy |= group_temp_mask(group->dests.w, ARRAY_SIZE(group->dests.w));
   }
   pco_igrp *start = cmp;
   unsigned scratch = mask.val;

   pco_igrp *group = pco_prev_igrp(cmp);
   for (unsigned crossed = 0; group && crossed < 12;
        ++crossed, group = pco_prev_igrp(group)) {
      if (!mask_prefix_group(group, temps))
         break;
      uint64_t writes =
         group_temp_mask(group->dests.w, ARRAY_SIZE(group->dests.w));
      if (writes & (cmp_reads | (live & ~select_writes)))
         break;
      busy |= writes | group_temp_mask(group->srcs.s, ARRAY_SIZE(group->srcs.s));
      uint64_t free = BITFIELD64_MASK(temps) & ~busy;
      if (free) {
         start = group;
         scratch = u_bit_scan64(&free);
      }
   }

   if (start == cmp)
      return;
   unsigned start_offset = pco_first_igrp(block)->enc.offset;
   cmp->dests.w[0].val = scratch;
   select->srcs.s[4].val = scratch;
   list_del(&cmp->link);
   list_addtail(&cmp->link, &start->link);
   for (group = start; group != chain; group = pco_next_igrp(group))
      group->hdr.cc = PCO_CC_E1_Z1;
   pco_first_igrp(block)->enc.offset = start_offset;
   unsigned index = 0;
   pco_foreach_igrp_in_block (ordered, block)
      ordered->index = index++;
   recalculate_group_layout(block, offset_bytes);
}

static bool group_io_is(pco_ref ref, enum pco_io io)
{
   return pco_ref_is_io(ref) && pco_ref_get_io(ref) == io;
}

static pco_ref group_source_reg(const pco_igrp *group, pco_ref ref)
{
   if (pco_ref_is_io(ref) && pco_ref_get_io(ref) >= PCO_IO_IS0 &&
       pco_ref_get_io(ref) <= PCO_IO_IS5)
      ref = group->iss.is[pco_ref_get_io(ref) - PCO_IO_IS0];
   if (group_io_is(ref, PCO_IO_FTE))
      ref = group->iss.is[0];
   if (pco_ref_is_io(ref) && pco_ref_get_io(ref) >= PCO_IO_S0 &&
       pco_ref_get_io(ref) <= PCO_IO_S5)
      ref = group->srcs.s[pco_ref_get_io(ref) - PCO_IO_S0];
   return ref;
}

static bool movc_writes_full_word(const pco_instr *instr)
{
   /* The MOVC encoder maps an unspecified element mask to all four bytes. */
   return instr && instr->op == PCO_OP_MOVC &&
          (!instr->dest[0].elem || instr->dest[0].elem == 0xf);
}

/* Reuse the slot for two adjacent adds feeding another reciprocal square
 * root. The first add still reads the previous TEMP value, and FRSQ
 * restores the final result to that TEMP.
 */
static pco_igrp *promote_following_length_accumulator(pco_igrp *group, unsigned temps,
                                                      pco_ref internal)
{
   for (; group; group = pco_next_igrp(group)) {
      pco_igrp *add[2] = { group, pco_next_igrp(group) };
      pco_ref accum = group->dests.w[0];
      if (!output_sat_temp(accum, 1))
         continue;

      bool valid = true;
      for (unsigned n = 0; n < ARRAY_SIZE(add); ++n) {
         pco_igrp *step = add[n];
         if (!step || !mask_prefix_group(step, temps) ||
             step->hdr.oporg != PCO_OPORG_P0 ||
             !pco_ref_is_null(step->dests.w[1]) ||
             !pco_refs_are_equal(step->dests.w[0], accum, true) ||
             !pco_refs_are_equal(step->srcs.s[2], accum, true) ||
             !group_io_is(step->iss.is[4], PCO_IO_FT0) ||
             !step->instrs[PCO_OP_PHASE_0] ||
             step->instrs[PCO_OP_PHASE_0]->op != PCO_OP_FMAD ||
             pco_instr_get_lp(step->instrs[PCO_OP_PHASE_0])) {
            valid = false;
            break;
         }
         for (unsigned s = 0; s < ARRAY_SIZE(step->srcs.s); ++s)
            if (s != 2 && overlaps_temp(step->srcs.s[s], accum))
               valid = false;
      }
      if (!valid)
         continue;

      pco_igrp *rsq = pco_next_igrp(add[1]);
      if (!rsq || !mask_prefix_group(rsq, temps) ||
          rsq->hdr.oporg != PCO_OPORG_P0 ||
          !pco_ref_is_null(rsq->dests.w[1]) ||
          !pco_refs_are_equal(rsq->dests.w[0], accum, true) ||
          !pco_refs_are_equal(rsq->srcs.s[0], accum, true) ||
          !rsq->instrs[PCO_OP_PHASE_0] ||
          !group_io_is(rsq->instrs[PCO_OP_PHASE_0]->dest[0], PCO_IO_W0) ||
          rsq->instrs[PCO_OP_PHASE_0]->op != PCO_OP_FRSQ ||
          (group_temp_mask(rsq->srcs.s + 1, ARRAY_SIZE(rsq->srcs.s) - 1) &
           BITFIELD64_BIT(accum.val)))
         continue;

      add[0]->dests.w[0] = internal;
      add[1]->srcs.s[2] = internal;
      add[1]->dests.w[0] = internal;
      rsq->srcs.s[0] = internal;
      return rsq;
   }
   return NULL;
}

/* Keep the reciprocal in INTL0 through two consumer groups when they
 * execute on the same lanes and the original TEMP is dead afterward.
 */
static void forward_short_internal_rsq(pco_igrp *rsq, unsigned temps,
                                         pco_ref internal)
{
   pco_ref result = rsq->dests.w[0];
   if (!group_io_is(rsq->instrs[PCO_OP_PHASE_0]->dest[0], PCO_IO_W0))
      return;

   pco_igrp *first = pco_next_igrp(rsq);
   pco_igrp *last = first ? pco_next_igrp(first) : NULL;
   if (!last || !mask_prefix_group(first, temps) ||
       !mask_prefix_group(last, temps) ||
       overlaps_temp(first->dests.w[0], result) ||
       overlaps_temp(first->dests.w[1], result) ||
       overlaps_temp(last->dests.w[0], result) ||
       !last->hdr.w1p || !group_io_is(last->iss.is[5], PCO_IO_FT1))
      return;

   if (!pco_refs_are_equal(last->dests.w[1], result, true)) {
      if (overlaps_temp(last->dests.w[1], result))
         return;
      uint64_t bit = BITFIELD64_BIT(result.val);
      for (pco_igrp *group = pco_next_igrp(last); group; group = pco_next_igrp(group))
         if (group_temp_mask(group->srcs.s, ARRAY_SIZE(group->srcs.s)) & bit)
            return;
   }

   pco_igrp *users[] = { first, last };
   for (unsigned n = 0; n < ARRAY_SIZE(users); ++n) {
      pco_igrp *user = users[n];
      if (user->hdr.oporg != PCO_OPORG_P0_P1)
         return;
      const pco_instr *p0 = user->instrs[PCO_OP_PHASE_0];
      const pco_instr *p1 = user->instrs[PCO_OP_PHASE_1];
      if (!p0 || (p0->op != PCO_OP_FMUL && p0->op != PCO_OP_FMAD) ||
          !p1 || p1->op != PCO_OP_FMUL)
         return;

      unsigned reads = 0;
      for (unsigned s = 0; s < ARRAY_SIZE(user->srcs.s); ++s) {
         if (!overlaps_temp(user->srcs.s[s], result))
            continue;
         if (!pco_refs_are_equal(user->srcs.s[s], result, true) ||
             (s != 0 && s != 1 && s != 3 && s != 4))
            return;
         ++reads;
      }
      if (!reads)
         return;
   }

   rsq->dests.w[0] = internal;
   for (unsigned n = 0; n < ARRAY_SIZE(users); ++n) {
      pco_igrp *user = users[n];
      for (unsigned s = 0; s < ARRAY_SIZE(user->srcs.s); ++s)
         if (pco_refs_are_equal(user->srcs.s[s], result, true))
            user->srcs.s[s] = internal;
   }
}

static bool predicate_clamped_mask_select(pco_igrp *select, pco_ref mask,
                                          unsigned temps);
static void add_movc_writeback(pco_igrp *group, pco_instr *move,
                               pco_ref dest, pco_ref on_true, pco_ref on_false);

static bool power_positive_literal(const pco_common_data *common, pco_ref value)
{
   if (!pco_ref_is_reg(value) || pco_ref_is_idx_reg(value) ||
       pco_ref_get_reg_class(value) != PCO_REG_CLASS_SHARED ||
       pco_ref_get_bits(value) != 32 || pco_ref_get_chans(value) != 1 ||
       pco_ref_has_mods_set(value) || value.val < common->fs_literals.start)
      return false;
   unsigned i = value.val - common->fs_literals.start;
   if (i >= common->fs_literals.count)
      return false;
   uint32_t bits = common->fs_literal_values[i];
   uint32_t exponent = bits & 0x7f800000;
   return !(bits & 0x80000000) && exponent && exponent != 0x7f800000;
}

/* Skip pow(+0, positive) on lanes where the producer clamps to zero.
 * The only consumer is an ordered positive threshold that overwrites
 * the value. Unordered input and either signed zero also fail that test.
 */
static void narrow_positive_power_mask(pco_igrp *log, pco_igrp *mul, pco_igrp *exp,
                                       unsigned mul_slot, unsigned temps,
                                       pco_igrp *clamp_select)
{
   pco_igrp *clamp = pco_prev_igrp(log);
   pco_igrp *select = pco_next_igrp(exp);
   pco_func *func = log->parent_func;
   pco_ref value = log->dests.w[0];
   if (!clamp || !select || !output_sat_fp_allowed(func->parent_shader) ||
       !power_positive_literal(&func->parent_shader->data.common,
                               mul->srcs.s[1 - mul_slot]) ||
       clamp->hdr.oporg != PCO_OPORG_P0_P1_P2 || clamp->hdr.cc != PCO_CC_E1_Z1 ||
       clamp->hdr.rpt != 1 || clamp->hdr.end || clamp->hdr.olchk ||
       !internal_temp_group_safe(clamp, temps) ||
       !pco_refs_are_equal(clamp->dests.w[0], value, true) ||
       !pco_ref_is_null(clamp->dests.w[1]) ||
       !pco_refs_are_equal(clamp->srcs.s[3], pco_zero, true) ||
       clamp->instrs[PCO_OP_PHASE_2_PCK])
      return;

   const pco_instr *multiply = mul->instrs[PCO_OP_PHASE_0];
   if (pco_instr_get_sat(multiply) ||
       pco_ref_has_mods_set(log->instrs[PCO_OP_PHASE_0]->src[0]) ||
       pco_ref_has_mods_set(multiply->src[0]) || pco_ref_has_mods_set(multiply->src[1]) ||
       pco_ref_has_mods_set(exp->instrs[PCO_OP_PHASE_0]->src[0]))
      return;

   const pco_instr *fma = clamp->instrs[PCO_OP_PHASE_0];
   const pco_instr *zero = clamp->instrs[PCO_OP_PHASE_1];
   pco_instr *test = clamp->instrs[PCO_OP_PHASE_2_TST];
   pco_instr *move = clamp->instrs[PCO_OP_PHASE_2_MOV];
   if (!fma || fma->op != PCO_OP_FMAD || !zero || zero->op != PCO_OP_MBYP ||
       !group_io_is(zero->src[0], PCO_IO_S3) || pco_ref_has_mods_set(zero->src[0]) ||
       !test || test->op != PCO_OP_TST || !pco_ref_is_null(test->dest[1]) ||
       pco_instr_get_tst_type_main(test) != PCO_TST_TYPE_MAIN_F32 ||
       pco_instr_get_tst_op_main(test) != PCO_TST_OP_MAIN_LESS ||
       !group_io_is(test->src[0], PCO_IO_IS1) || !group_io_is(test->src[1], PCO_IO_IS2) ||
       !group_io_is(clamp->iss.is[1], PCO_IO_FT0) ||
       !group_io_is(clamp->iss.is[2], PCO_IO_FT1) ||
       !movc_writes_full_word(move) || !group_io_is(move->src[1], PCO_IO_FT1) ||
       !group_io_is(move->src[2], PCO_IO_IS4) ||
       !group_io_is(clamp->iss.is[4], PCO_IO_FT0))
      return;

   const pco_instr *final_mul = select->instrs[PCO_OP_PHASE_0];
   const pco_instr *threshold = select->instrs[PCO_OP_PHASE_1];
   const pco_instr *cmp = select->instrs[PCO_OP_PHASE_2_TST];
   const pco_instr *final_move = select->instrs[PCO_OP_PHASE_2_MOV];
   const pco_instr *pack = select->instrs[PCO_OP_PHASE_2_PCK];
   if (!mask_prefix_group(select, temps) ||
       select->hdr.oporg != PCO_OPORG_P0_P1_P2 ||
       !pco_refs_are_equal(select->dests.w[0], value, true) ||
       !pco_ref_is_null(select->dests.w[1]) ||
       !pco_refs_are_equal(select->srcs.s[1], value, true) ||
       !pco_refs_are_equal(select->srcs.s[3], pco_ref_hwreg(75, PCO_REG_CLASS_CONST), true) ||
       !final_mul || final_mul->op != PCO_OP_FMUL || pco_instr_get_sat(final_mul) ||
       pco_ref_has_mods_set(final_mul->src[0]) || pco_ref_has_mods_set(final_mul->src[1]) ||
       !threshold || threshold->op != PCO_OP_MBYP ||
       !group_io_is(threshold->src[0], PCO_IO_S3) || pco_ref_has_mods_set(threshold->src[0]) ||
       !cmp || cmp->op != PCO_OP_TST ||
       pco_instr_get_tst_type_main(cmp) != PCO_TST_TYPE_MAIN_F32 ||
       pco_instr_get_tst_op_main(cmp) != PCO_TST_OP_MAIN_GREATER ||
       !group_io_is(cmp->src[0], PCO_IO_IS1) || !group_io_is(cmp->src[1], PCO_IO_IS2) ||
       !group_io_is(select->iss.is[1], PCO_IO_FT0) ||
       !group_io_is(select->iss.is[2], PCO_IO_FT1) ||
       !pack || pack->op != PCO_OP_PCK || pco_instr_get_pck_fmt(pack) != PCO_PCK_FMT_ZERO ||
       !movc_writes_full_word(final_move) ||
       !group_io_is(final_move->src[1], PCO_IO_FTE) ||
       !group_io_is(final_move->src[2], PCO_IO_IS4) ||
       !group_io_is(select->iss.is[4], PCO_IO_FT2))
      return;
   for (unsigned s = 0; s < ARRAY_SIZE(select->srcs.s); ++s)
      if (s != 1 && overlaps_temp(select->srcs.s[s], value))
         return;

   for (pco_igrp *group = pco_next_igrp(select); group; group = pco_next_igrp(group)) {
      if (!mask_slice_group(group, temps))
         return;
      pco_foreach_phase_in_igrp (group, phase) {
         pco_instr *instr = group->instrs[phase];
         pco_foreach_instr_src (src, instr)
            if (pco_ref_is_pred(*src))
               return;
      }
   }

   pco_instr_set_tst_op_main(test, PCO_TST_OP_MAIN_GREATER);
   test->dest[1] = pco_p0;
   move->src[1] = pco_ref_io(PCO_IO_FT0);
   clamp->iss.is[4] = pco_ref_io(PCO_IO_FT1);

   /* The earlier clamp already wrote +0 for lanes outside its P0.
    * Clear its mask on the newly disabled lanes as well. The terminal
    * compare can then write only for lanes still selected by P0.
    */
   pco_ref mask = select->srcs.s[4];
   if (select == clamp_select && output_sat_temp(mask, 1) &&
       !overlaps_temp(mask, value) &&
       pco_ref_is_null(clamp->srcs.s[4]) &&
       pco_ref_is_null(clamp->iss.is[0]) && pco_ref_is_null(clamp->iss.is[5]) &&
       pco_ref_is_null(move->dest[1]) &&
       ref_src_map_valid(mask, PCO_IO_S4, NULL) &&
       pco_map_reg_index_bits(mask) <= 8 &&
       predicate_clamped_mask_select(select, mask, temps)) {
      clamp->srcs.s[4] = mask;
      clamp->iss.is[0] = pco_ref_io(PCO_IO_S4);
      add_movc_writeback(clamp, move, mask, pco_ref_io(PCO_IO_FTE),
                         pco_ref_io(PCO_IO_FT1));
   }

   clamp->variant.instr[PCO_OP_PHASE_2_TST].main = pco_tst_variant(test);
   clamp->variant.instr[PCO_OP_PHASE_2_MOV].main = pco_movc_variant(move);
   clamp->variant.iss = pco_igrp_iss_variant(clamp);
}

/* Forward the intermediates of a predicated log/multiply/exp chain.
 * All three groups execute under the same P0. FEXP keeps the original
 * writeback, including the untouched TEMP value on masked lanes.
 */
static bool group_writes_predicate(pco_igrp *group);

/* Keep the masked reflected-dot partial sum in the existing internal
 * slot. The final compare consumes it before the logarithm reuses it.
 */
static void forward_reflected_dot_accumulator(pco_igrp *log,
                                              pco_igrp *select,
                                              pco_ref internal,
                                              unsigned temps)
{
   pco_igrp *clamp = pco_prev_igrp(log);
   pco_igrp *add = clamp ? pco_prev_igrp(clamp) : NULL;
   pco_igrp *product = add ? pco_prev_igrp(add) : NULL;
   if (!product || !select || select->hdr.cc != PCO_CC_E1_Z1 ||
       clamp->hdr.oporg != PCO_OPORG_P0_P1_P2 ||
       add->hdr.oporg != PCO_OPORG_P0 ||
       product->hdr.oporg != PCO_OPORG_P0_P1 ||
       !ref_src_map_valid(internal, PCO_IO_S2, NULL))
      return;

   pco_ref accum = product->dests.w[1];
   if (!output_sat_temp(accum, 1) ||
       !pco_refs_are_equal(add->dests.w[0], accum, true) ||
       !group_io_is(product->iss.is[5], PCO_IO_FT1) ||
       !group_io_is(add->iss.is[4], PCO_IO_FT0))
      return;

   pco_igrp *steps[] = { product, add, clamp };
   for (unsigned i = 0; i < ARRAY_SIZE(steps); ++i) {
      pco_igrp *group = steps[i];
      if (group->hdr.cc != PCO_CC_E1_Z1 || group->hdr.rpt != 1 ||
          group->hdr.end || group->hdr.olchk ||
          !internal_temp_group_safe(group, temps))
         return;
      const pco_instr *op = group->instrs[i ? PCO_OP_PHASE_0 : PCO_OP_PHASE_1];
      if (!op || op->op != (i ? PCO_OP_FMAD : PCO_OP_FMUL) ||
          (i && (!group_io_is(op->src[2], PCO_IO_S2) ||
                 !pco_refs_are_equal(group->srcs.s[2], accum, true))))
         return;
      for (unsigned s = 0; s < ARRAY_SIZE(group->srcs.s); ++s)
         if (internal_temp_alias(group->srcs.s[s]) ||
             (i && s != 2 && overlaps_temp(group->srcs.s[s], accum)))
            return;
      for (unsigned w = 0; w < ARRAY_SIZE(group->dests.w); ++w)
         if (internal_temp_alias(group->dests.w[w]) ||
             ((i > 1 || w != (i == 0)) &&
              overlaps_temp(group->dests.w[w], accum)))
            return;
   }
   const pco_instr *test = clamp->instrs[PCO_OP_PHASE_2_TST];
   if (!test || test->op != PCO_OP_TST ||
       !pco_refs_are_equal(test->dest[1], pco_p0, true) ||
       group_writes_predicate(product) || group_writes_predicate(add))
      return;

   for (pco_igrp *group = log; group; group = pco_next_igrp(group)) {
      if (!internal_temp_group_safe(group, temps))
         return;
      for (unsigned s = 0; s < ARRAY_SIZE(group->srcs.s); ++s)
         if (pco_ref_is_idx_reg(group->srcs.s[s]) ||
             overlaps_temp(group->srcs.s[s], accum))
            return;
   }

   product->dests.w[1] = internal;
   add->srcs.s[2] = internal;
   add->dests.w[0] = internal;
   clamp->srcs.s[2] = internal;
}

/* Keep the reflection scale in INTL0 until the paired dot product
 * overwrites that slot. All later reads are on lanes initialized by
 * that product, even after the subsequent P0 tests narrow the mask.
 */
static void forward_reflection_scale(pco_igrp *select, unsigned temps,
                                     pco_ref internal)
{
   pco_igrp *exp = select ? pco_prev_igrp(select) : NULL;
   pco_igrp *power = exp ? pco_prev_igrp(exp) : NULL;
   pco_igrp *log = power ? pco_prev_igrp(power) : NULL;
   if (!log || !log->instrs[PCO_OP_PHASE_0] ||
       log->instrs[PCO_OP_PHASE_0]->op != PCO_OP_FLOG ||
       !exp->instrs[PCO_OP_PHASE_0] ||
       exp->instrs[PCO_OP_PHASE_0]->op != PCO_OP_FEXP)
      return;

   pco_igrp *clamp = pco_prev_igrp(log);
   pco_igrp *add = clamp ? pco_prev_igrp(clamp) : NULL;
   pco_igrp *dot = add ? pco_prev_igrp(add) : NULL;
   pco_igrp *reflect = dot ? pco_prev_igrp(dot) : NULL;
   if (!reflect || !pco_refs_are_equal(dot->dests.w[1], internal, true) ||
       !ref_src_map_valid(internal, PCO_IO_S1, NULL) ||
       !ref_src_map_valid(internal, PCO_IO_S4, NULL))
      return;

   pco_ref scale = dot->srcs.s[1];
   if (!output_sat_temp(scale, 1) ||
       !pco_refs_are_equal(reflect->srcs.s[1], scale, true) ||
       !pco_refs_are_equal(reflect->srcs.s[4], scale, true))
      return;

   pco_igrp *producer = reflect;
   for (unsigned n = 0; n < 4; ++n) {
      producer = pco_prev_igrp(producer);
      if (!producer || !mask_prefix_group(producer, temps) ||
          group_writes_predicate(producer))
         return;
      if (pco_refs_are_equal(producer->dests.w[0], scale, true))
         break;
   }
   const pco_instr *mul = producer->instrs[PCO_OP_PHASE_0];
   if (!pco_refs_are_equal(producer->dests.w[0], scale, true) ||
       !group_io_is(producer->iss.is[4], PCO_IO_FT0) ||
       !mul || mul->op != PCO_OP_FMUL)
      return;

   bool from_dot = false;
   bool same_lanes = true;
   for (pco_igrp *group = producer; group; group = pco_next_igrp(group)) {
      if (!internal_temp_group_safe(group, temps) ||
          (group->hdr.cc != PCO_CC_E1_ZX && group->hdr.cc != PCO_CC_E1_Z1))
         return;
      if (from_dot && group->hdr.cc == PCO_CC_E1_ZX && group_writes_predicate(group))
         same_lanes = false;

      for (unsigned s = 0; s < ARRAY_SIZE(group->srcs.s); ++s) {
         pco_ref ref = group->srcs.s[s];
         bool replaces_scale = (s == 1 && (group == reflect || group == dot)) ||
                               (s == 4 && group == reflect);
         if (pco_ref_is_idx_reg(ref) ||
             (!replaces_scale && overlaps_temp(ref, scale)) ||
             (internal_temp_alias(ref) && (!from_dot || !same_lanes ||
                                          group->hdr.cc != PCO_CC_E1_Z1)))
            return;
      }
      for (unsigned w = 0; w < ARRAY_SIZE(group->dests.w); ++w) {
         pco_ref ref = group->dests.w[w];
         if (pco_ref_is_idx_reg(ref) ||
             ((group != producer || w != 0) && overlaps_temp(ref, scale)) ||
             (!from_dot && group != dot && internal_temp_alias(ref)))
            return;
      }
      if (group == dot) {
         if (group->hdr.cc != PCO_CC_E1_Z1 || group_writes_predicate(group))
            return;
         from_dot = true;
      } else if (!from_dot && group_writes_predicate(group)) {
         return;
      }
   }

   producer->dests.w[0] = internal;
   reflect->srcs.s[1] = internal;
   reflect->srcs.s[4] = internal;
   dot->srcs.s[1] = internal;
}

/* The narrowed clamp can write its single SFU input directly to the
 * internal slot. FEXP restores the original TEMP before its only use.
 */
static void forward_clamp_to_log(pco_igrp *log, pco_igrp *select,
                                 pco_ref value, pco_ref internal, unsigned temps)
{
   pco_igrp *clamp = pco_prev_igrp(log);
   if (!select || select->hdr.cc != PCO_CC_E1_Z1 || !clamp ||
       clamp->hdr.cc != PCO_CC_E1_Z1 || clamp->hdr.rpt != 1 ||
       clamp->hdr.end || clamp->hdr.olchk ||
       clamp->hdr.oporg != PCO_OPORG_P0_P1_P2 ||
       !pco_refs_are_equal(clamp->dests.w[0], value, true) ||
       !pco_refs_are_equal(clamp->dests.w[1], select->dests.w[0], true) ||
       !pco_refs_are_equal(log->srcs.s[0], value, true) ||
       !ref_src_map_valid(internal, PCO_IO_S0, NULL))
      return;
   const pco_instr *test = clamp->instrs[PCO_OP_PHASE_2_TST];
   const pco_instr *move = clamp->instrs[PCO_OP_PHASE_2_MOV];
   if (!test || test->op != PCO_OP_TST ||
       !pco_refs_are_equal(test->dest[1], pco_p0, true) ||
       !movc_writes_full_word(move))
      return;
   for (pco_igrp *g = pco_next_igrp(select); g; g = pco_next_igrp(g)) {
      if (!mask_slice_group(g, temps))
         return;
      for (unsigned s = 0; s < ARRAY_SIZE(g->srcs.s); ++s)
         if (overlaps_temp(g->srcs.s[s], value))
            return;
   }

   clamp->dests.w[0] = internal;
   log->srcs.s[0] = internal;
}

static void forward_predicated_power(pco_igrp *group, unsigned temps,
                                     pco_ref internal, pco_igrp *clamp_select)
{
   for (; group; group = pco_next_igrp(group)) {
      pco_igrp *mul = pco_next_igrp(group);
      pco_igrp *exp = mul ? pco_next_igrp(mul) : NULL;
      if (!exp)
         return;
      pco_igrp *chain[] = { group, mul, exp };
      const enum pco_op ops[] = { PCO_OP_FLOG, PCO_OP_FMUL, PCO_OP_FEXP };
      pco_ref value = group->dests.w[0];
      if (!output_sat_temp(value, 1))
         continue;

      bool valid = true;
      unsigned mul_slot = 0;
      for (unsigned n = 0; n < ARRAY_SIZE(chain); ++n) {
         pco_igrp *step = chain[n];
         const pco_instr *op = step->instrs[PCO_OP_PHASE_0];
         if (step->hdr.alutype != PCO_ALUTYPE_MAIN ||
             step->hdr.oporg != PCO_OPORG_P0 || step->hdr.cc != PCO_CC_E1_Z1 ||
             step->hdr.rpt != 1 || step->hdr.end || step->hdr.olchk ||
             !internal_temp_group_safe(step, temps) || !op || op->op != ops[n] ||
             !pco_ref_is_null(step->dests.w[1]) ||
             !pco_refs_are_equal(step->dests.w[0], value, true) ||
             (n == 1 ? !group_io_is(step->iss.is[4], PCO_IO_FT0) :
                       !group_io_is(op->dest[0], PCO_IO_W0))) {
            valid = false;
            break;
         }

         unsigned slot = n == 1 && !pco_refs_are_equal(step->srcs.s[0], value, true);
         if (!pco_refs_are_equal(step->srcs.s[slot], value, true)) {
            valid = false;
            break;
         }
         for (unsigned s = 0; s < ARRAY_SIZE(step->srcs.s); ++s)
            if (s != slot && overlaps_temp(step->srcs.s[s], value))
               valid = false;
         if (n == 1)
            mul_slot = slot;
      }
      if (!valid)
         continue;

      narrow_positive_power_mask(group, mul, exp, mul_slot, temps, clamp_select);
      if (pco_next_igrp(exp) == clamp_select) {
         forward_reflected_dot_accumulator(group, clamp_select, internal, temps);
         forward_clamp_to_log(group, clamp_select, value, internal, temps);
      }
      group->dests.w[0] = internal;
      mul->srcs.s[mul_slot] = internal;
      mul->dests.w[0] = internal;
      exp->srcs.s[0] = internal;
      return;
   }
}

/* Reuse the internal slot for a P1 length accumulator. The middle
 * group's compare may select the other writeback but always sends FT1
 * to the accumulator. The reciprocal restores the original TEMP.
 */
static void promote_p1_length_accumulator(pco_igrp *first, unsigned temps,
                                          pco_ref internal)
{
   for (; first; first = pco_next_igrp(first)) {
      pco_igrp *middle = pco_next_igrp(first);
      pco_igrp *last = middle ? pco_next_igrp(middle) : NULL;
      pco_igrp *rsq = last ? pco_next_igrp(last) : NULL;
      if (!rsq)
         return;
      if (!mask_prefix_group(first, temps) || !mask_prefix_group(middle, temps) ||
          !mask_prefix_group(last, temps) || !mask_prefix_group(rsq, temps) ||
          first->hdr.oporg != PCO_OPORG_P0_P1 ||
          middle->hdr.oporg != PCO_OPORG_P0_P1_P2 ||
          last->hdr.oporg != PCO_OPORG_P0_P1 || rsq->hdr.oporg != PCO_OPORG_P0)
         continue;

      pco_ref value = first->dests.w[1];
      if (!output_sat_temp(value, 1) ||
          !pco_refs_are_equal(middle->dests.w[0], value, true) ||
          !pco_refs_are_equal(last->dests.w[1], value, true) ||
          !pco_refs_are_equal(rsq->dests.w[0], value, true) ||
          !pco_refs_are_equal(middle->srcs.s[5], value, true) ||
          !pco_refs_are_equal(last->srcs.s[5], value, true) ||
          !pco_refs_are_equal(rsq->srcs.s[0], value, true) ||
          !group_io_is(first->iss.is[5], PCO_IO_FT1) ||
          !group_io_is(last->iss.is[5], PCO_IO_FT1))
         continue;

      const pco_instr *mul = first->instrs[PCO_OP_PHASE_1];
      const pco_instr *add1 = middle->instrs[PCO_OP_PHASE_1];
      const pco_instr *add2 = last->instrs[PCO_OP_PHASE_1];
      const pco_instr *move = middle->instrs[PCO_OP_PHASE_2_MOV];
      const pco_instr *reciprocal = rsq->instrs[PCO_OP_PHASE_0];
      if (!mul || mul->op != PCO_OP_FMUL || !add1 || add1->op != PCO_OP_FMAD ||
          !add2 || add2->op != PCO_OP_FMAD ||
          !group_io_is(add1->src[2], PCO_IO_S5) ||
          !group_io_is(add2->src[2], PCO_IO_S5) ||
          !reciprocal || reciprocal->op != PCO_OP_FRSQ ||
          !group_io_is(reciprocal->dest[0], PCO_IO_W0) ||
          !movc_writes_full_word(move) ||
          !group_io_is(move->dest[0], PCO_IO_W0) ||
          !group_io_is(move->src[1], PCO_IO_FT1) ||
          !group_io_is(move->src[2], PCO_IO_IS4) ||
          !group_io_is(middle->iss.is[4], PCO_IO_FT1))
         continue;

      pco_igrp *chain[] = { first, middle, last, rsq };
      const unsigned input[] = { ARRAY_SIZE(first->srcs.s), 5, 5, 0 };
      const unsigned write[] = { 1, 0, 1, 0 };
      bool exclusive = true;
      for (unsigned n = 0; n < ARRAY_SIZE(chain); ++n) {
         for (unsigned s = 0; s < ARRAY_SIZE(chain[n]->srcs.s); ++s)
            if (s != input[n] && overlaps_temp(chain[n]->srcs.s[s], value))
               exclusive = false;
         if (overlaps_temp(chain[n]->dests.w[1 - write[n]], value))
            exclusive = false;
      }
      if (!exclusive)
         continue;

      first->dests.w[1] = internal;
      middle->srcs.s[5] = internal;
      middle->dests.w[0] = internal;
      last->srcs.s[5] = internal;
      last->dests.w[1] = internal;
      rsq->srcs.s[0] = internal;
      forward_short_internal_rsq(rsq, temps, internal);
      return;
   }
}

static bool group_writes_predicate(pco_igrp *group)
{
   pco_foreach_phase_in_igrp (group, phase) {
      pco_instr *instr = group->instrs[phase];
      pco_foreach_instr_dest (dest, instr)
         if (pco_ref_is_pred(*dest))
            return true;
   }
   return false;
}

static void attach_phase1_mul(pco_igrp *group, pco_ref dest,
                              pco_ref a, pco_ref b)
{
   pco_instr *mul = pco_fmul_(group->parent_func, pco_ref_io(PCO_IO_FT1),
                              pco_ref_io(PCO_IO_S3), pco_ref_io(PCO_IO_S4));
   mul->phase = PCO_OP_PHASE_1;
   mul->parent_igrp = group;
   ralloc_steal(group, mul);
   group->instrs[PCO_OP_PHASE_1] = mul;
   group->variant.instr[PCO_OP_PHASE_1].main = pco_fmul_variant(mul);
   group->srcs.s[3] = a;
   group->srcs.s[4] = b;
   group->dests.w[1] = dest;
   group->hdr.w1p = true;
   group->iss.is[5] = pco_ref_io(PCO_IO_FT1);
   group->variant.iss = pco_igrp_iss_variant(group);
}

static bool plain_phase_mul(pco_instr *mul, enum pco_io a, enum pco_io b,
                            enum pco_io result)
{
   return mul && mul->op == PCO_OP_FMUL && !pco_instr_get_sat(mul) &&
          group_io_is(mul->src[0], a) && group_io_is(mul->src[1], b) &&
          group_io_is(mul->dest[0], result) &&
          !pco_ref_has_mods_set(mul->src[0]) && !pco_ref_has_mods_set(mul->src[1]);
}

static bool plain_phase_fma(pco_instr *op, enum pco_io a, enum pco_io b,
                            enum pco_io c, enum pco_io result)
{
   return op && op->op == PCO_OP_FMAD && !pco_instr_get_lp(op) &&
          !pco_instr_get_sat(op) && group_io_is(op->src[0], a) &&
          group_io_is(op->src[1], b) && group_io_is(op->src[2], c) &&
          group_io_is(op->dest[0], result) && !pco_ref_has_mods_set(op->src[0]) &&
          !pco_ref_has_mods_set(op->src[1]) && !pco_ref_has_mods_set(op->src[2]);
}

static void attach_phase1_length_add(pco_igrp *group, pco_ref value, pco_ref input)
{
   pco_instr *op = pco_fmad_(group->parent_func, pco_ref_io(PCO_IO_FT1),
                             pco_ref_io(PCO_IO_S3), pco_ref_io(PCO_IO_S4),
                             pco_ref_io(PCO_IO_S5));
   op->phase = PCO_OP_PHASE_1;
   op->parent_igrp = group;
   ralloc_steal(group, op);
   group->instrs[PCO_OP_PHASE_1] = op;
   group->variant.instr[PCO_OP_PHASE_1].main = pco_fmad_variant(op);
   group->srcs.s[3] = input;
   group->srcs.s[4] = input;
   group->srcs.s[5] = value;
   group->dests.w[1] = value;
   group->hdr.w1p = true;
   group->iss.is[5] = pco_ref_io(PCO_IO_FT1);
   group->variant.iss = pco_igrp_iss_variant(group);
}

static bool empty_phase1_accumulator(pco_igrp *group, pco_ref carry)
{
   return group && group->hdr.oporg == PCO_OPORG_P0 &&
          group->hdr.cc == PCO_CC_E1_ZX && group->hdr.rpt == 1 &&
          !group->hdr.end && !group->hdr.olchk &&
          pco_refs_are_equal(group->dests.w[0], carry, true) &&
          plain_phase_fma(group->instrs[PCO_OP_PHASE_0],
                          PCO_IO_S0, PCO_IO_S1, PCO_IO_S2, PCO_IO_FT0);
}

/* Move the independent length calculation to three available P1 slots.
 * This leaves the two remaining threshold computations independent and
 * pairable, with their original comparison inputs and destinations.
 */
static void schedule_view_length_earlier(pco_igrp *clamp, pco_igrp *sum,
                                         pco_ref scratch, pco_ref carry)
{
   pco_igrp *finish = pco_next_igrp(sum);
   pco_igrp *rsq = finish ? pco_next_igrp(finish) : NULL;
   if (!rsq || finish->hdr.oporg != PCO_OPORG_P0_P1 ||
       finish->hdr.cc != PCO_CC_E1_ZX || finish->hdr.rpt != 1 ||
       rsq->hdr.oporg != PCO_OPORG_P0 || rsq->hdr.cc != PCO_CC_E1_ZX ||
       rsq->hdr.rpt != 1 || !rsq->instrs[PCO_OP_PHASE_0] ||
       rsq->instrs[PCO_OP_PHASE_0]->op != PCO_OP_FRSQ ||
       !pco_refs_are_equal(rsq->srcs.s[0], carry, true) ||
       !pco_refs_are_equal(finish->dests.w[1], carry, true) ||
       !pco_refs_are_equal(finish->srcs.s[5], carry, true) ||
       !pco_refs_are_equal(finish->srcs.s[2], sum->srcs.s[2], true) ||
       !pco_refs_are_equal(sum->srcs.s[5], scratch, true) ||
       !group_io_is(sum->iss.is[0], PCO_IO_S2) ||
       !group_io_is(sum->iss.is[1], PCO_IO_FT0) ||
       !group_io_is(sum->iss.is[2], PCO_IO_FTE) ||
       !group_io_is(sum->iss.is[4], PCO_IO_FT1) ||
       !group_io_is(sum->iss.is[5], PCO_IO_FT2) ||
       !plain_phase_fma(finish->instrs[PCO_OP_PHASE_0],
                        PCO_IO_S0, PCO_IO_S1, PCO_IO_S2, PCO_IO_FT0) ||
       !plain_phase_fma(finish->instrs[PCO_OP_PHASE_1],
                        PCO_IO_S3, PCO_IO_S4, PCO_IO_S5, PCO_IO_FT1) ||
       !plain_phase_fma(sum->instrs[PCO_OP_PHASE_1],
                        PCO_IO_S3, PCO_IO_S4, PCO_IO_S5, PCO_IO_FT1) ||
       !plain_phase_mul(sum->instrs[PCO_OP_PHASE_0], PCO_IO_S0, PCO_IO_S1, PCO_IO_FT0))
      return;

   pco_instr *select = sum->instrs[PCO_OP_PHASE_2_MOV];
   pco_instr *compare = sum->instrs[PCO_OP_PHASE_2_TST];
   if (!movc_writes_full_word(select) || !group_io_is(select->dest[0], PCO_IO_W0) ||
       !group_io_is(select->src[1], PCO_IO_FT1) ||
       !group_io_is(select->src[2], PCO_IO_IS4) ||
       !compare || compare->op != PCO_OP_TST ||
       pco_instr_get_tst_type_main(compare) != PCO_TST_TYPE_MAIN_F32 ||
       pco_instr_get_tst_op_main(compare) != PCO_TST_OP_MAIN_GEQUAL ||
       !group_io_is(compare->src[0], PCO_IO_IS1) ||
       !group_io_is(compare->src[1], PCO_IO_IS2))
      return;

   pco_ref inputs[] = { clamp->srcs.s[3], sum->srcs.s[3], finish->srcs.s[3] };
   pco_igrp *old_steps[] = { clamp, sum, finish };
   for (unsigned i = 0; i < ARRAY_SIZE(inputs); ++i)
      if (!output_sat_temp(inputs[i], 1) ||
          !pco_refs_are_equal(inputs[i], old_steps[i]->srcs.s[4], true))
         return;

   pco_igrp *a = pco_prev_igrp(clamp);
   pco_igrp *b = NULL;
   for (unsigned n = 0; a && n < 10; ++n, a = pco_prev_igrp(a)) {
      pco_igrp *next = pco_next_igrp(a);
      pco_igrp *reciprocal = next ? pco_next_igrp(next) : NULL;
      if (empty_phase1_accumulator(a, carry) && empty_phase1_accumulator(next, carry) &&
          pco_refs_are_equal(next->srcs.s[2], carry, true) &&
          reciprocal && reciprocal->hdr.oporg == PCO_OPORG_P0 &&
          reciprocal->instrs[PCO_OP_PHASE_0] &&
          reciprocal->instrs[PCO_OP_PHASE_0]->op == PCO_OP_FRSQ &&
          pco_refs_are_equal(reciprocal->srcs.s[0], carry, true)) {
         b = next;
         break;
      }
   }
   if (!b)
      return;

   uint64_t scratch_bit = BITFIELD64_BIT(scratch.val);
   uint64_t protected = scratch_bit | group_temp_mask(inputs, ARRAY_SIZE(inputs));
   for (pco_igrp *g = a; g != clamp; g = pco_next_igrp(g)) {
      if ((group_temp_mask(g->dests.w, ARRAY_SIZE(g->dests.w)) & protected) ||
          (group_temp_mask(g->srcs.s, ARRAY_SIZE(g->srcs.s)) & scratch_bit))
         return;
   }
   pco_ref scale = sum->srcs.s[0];
   pco_ref dot = sum->srcs.s[1];
   pco_ref threshold = finish->dests.w[0];
   pco_ref flag = sum->dests.w[1];
   for (unsigned i = 0; i < 3; ++i)
      if (internal_temp_alias(finish->srcs.s[i]))
         return;
   if (!output_sat_temp(threshold, 1) || overlaps_temp(threshold, scratch) ||
       overlaps_temp(threshold, scale) || overlaps_temp(threshold, dot) ||
       overlaps_temp(threshold, flag) ||
       !ref_src_map_valid(scale, PCO_IO_S3, NULL) ||
       !ref_src_map_valid(dot, PCO_IO_S4, NULL) ||
       (group_temp_mask(clamp->dests.w, 1) & protected) ||
       (group_temp_mask(sum->dests.w, ARRAY_SIZE(sum->dests.w)) &
        (protected | group_temp_mask(finish->srcs.s, 3))) ||
       (group_temp_mask(finish->srcs.s, ARRAY_SIZE(finish->srcs.s)) & scratch_bit))
      return;

   a->hdr.oporg = PCO_OPORG_P0_P1;
   attach_phase1_mul(a, scratch, inputs[0], inputs[0]);
   b->hdr.oporg = PCO_OPORG_P0_P1;
   attach_phase1_length_add(b, scratch, inputs[1]);
   ralloc_free(clamp->instrs[PCO_OP_PHASE_1]);
   attach_phase1_length_add(clamp, scratch, inputs[2]);

   pco_instr *zero = pco_pck_(clamp->parent_func, pco_ref_io(PCO_IO_FT2),
                             pco_ref_null(), .pck_fmt = PCO_PCK_FMT_ZERO);
   zero->phase = PCO_OP_PHASE_2_PCK;
   zero->parent_igrp = clamp;
   ralloc_steal(clamp, zero);
   clamp->instrs[PCO_OP_PHASE_2_PCK] = zero;
   clamp->variant.instr[PCO_OP_PHASE_2_PCK].main = pco_pck_variant(zero);
   pco_instr *clamp_test = clamp->instrs[PCO_OP_PHASE_2_TST];
   pco_instr_set_phase2end(clamp_test, false);
   clamp->variant.instr[PCO_OP_PHASE_2_TST].main = pco_tst_variant(clamp_test);
   clamp->iss.is[0] = pco_ref_null();
   clamp->iss.is[4] = pco_ref_io(PCO_IO_FT2);
   clamp->variant.iss = pco_igrp_iss_variant(clamp);

   ralloc_free(sum->instrs[PCO_OP_PHASE_0]);
   pco_instr *outline = finish->instrs[PCO_OP_PHASE_0];
   ralloc_steal(sum, outline);
   outline->parent_igrp = sum;
   sum->instrs[PCO_OP_PHASE_0] = outline;
   sum->variant.instr[PCO_OP_PHASE_0] = finish->variant.instr[PCO_OP_PHASE_0];
   for (unsigned s = 0; s < 3; ++s)
      sum->srcs.s[s] = finish->srcs.s[s];

   ralloc_free(sum->instrs[PCO_OP_PHASE_1]);
   attach_phase1_mul(sum, flag, scale, dot);
   sum->dests.w[0] = threshold;
   sum->srcs.s[5] = pco_ref_null();
   /* IS1 can read FTE and IS2 can read FT1. Swap the ordered
    * comparison along with the inputs to keep its result identical.
    */
   sum->iss.is[1] = pco_ref_io(PCO_IO_FTE);
   sum->iss.is[2] = pco_ref_io(PCO_IO_FT1);
   pco_instr_set_tst_op_main(compare, PCO_TST_OP_MAIN_LEQUAL);
   sum->variant.instr[PCO_OP_PHASE_2_TST].main = pco_tst_variant(compare);
   sum->iss.is[4] = pco_ref_io(PCO_IO_FT0);
   sum->iss.is[5] = pco_ref_io(PCO_IO_FT2);
   select->src[1] = pco_ref_io(PCO_IO_FT0);
   sum->variant.instr[PCO_OP_PHASE_2_MOV].main = pco_movc_variant(select);
   sum->variant.iss = pco_igrp_iss_variant(sum);

   rsq->srcs.s[0] = scratch;
   list_del(&finish->link);
   ralloc_free(finish);
}

/* The preceding FMA can issue the independent scale. The clamp tests
 * against implicit zero, freeing P1 for the square. Reuse the just-dead
 * raw TEMP for that square until the next group consumes it.
 */
static void fold_length_products_into_clamp(pco_igrp *clamp, pco_ref scratch)
{
   pco_igrp *previous = pco_prev_igrp(clamp);
   pco_igrp *products = pco_next_igrp(clamp);
   pco_igrp *sum = products ? pco_next_igrp(products) : NULL;
   if (!previous || !sum || previous->hdr.oporg != PCO_OPORG_P0 ||
       products->hdr.oporg != PCO_OPORG_P0_P1 ||
       sum->hdr.oporg != PCO_OPORG_P0_P1_P2 ||
       sum->hdr.cc != PCO_CC_E1_ZX || sum->hdr.rpt != 1 ||
       products->hdr.cc != PCO_CC_E1_ZX || products->hdr.rpt != 1 ||
       products->hdr.end || products->hdr.olchk ||
       !pco_ref_is_null(previous->dests.w[1]) ||
       !pco_ref_is_null(previous->srcs.s[3]) || !pco_ref_is_null(previous->srcs.s[4]) ||
       !pco_ref_is_null(previous->srcs.s[5]) || !pco_ref_is_null(previous->iss.is[5]) ||
       !pco_ref_is_null(clamp->srcs.s[4]) || !pco_ref_is_null(clamp->srcs.s[5]) ||
       !pco_ref_is_null(clamp->iss.is[0]) || clamp->instrs[PCO_OP_PHASE_2_PCK])
      return;

   pco_ref scale = products->dests.w[0];
   pco_ref constant = products->srcs.s[0];
   pco_ref carry = products->dests.w[1];
   const pco_instr *add = sum->instrs[PCO_OP_PHASE_1];
   if (!output_sat_temp(scale, 1) ||
       !pco_refs_are_equal(scale, products->srcs.s[1], true) ||
       !pco_ref_is_reg(constant) || pco_ref_is_idx_reg(constant) ||
       (pco_ref_get_reg_class(constant) != PCO_REG_CLASS_CONST &&
        pco_ref_get_reg_class(constant) != PCO_REG_CLASS_SHARED) ||
       !ref_src_map_valid(constant, PCO_IO_S3, NULL) ||
       !pco_refs_are_equal(carry, clamp->srcs.s[2], true) ||
       !internal_temp_alias(carry) || !add || add->op != PCO_OP_FMAD ||
       !group_io_is(add->src[2], PCO_IO_S5) ||
       !pco_refs_are_equal(carry, sum->srcs.s[5], true) ||
       !pco_refs_are_equal(carry, sum->dests.w[0], true) ||
       !group_io_is(products->iss.is[4], PCO_IO_FT0) ||
       !group_io_is(products->iss.is[5], PCO_IO_FT1) ||
       !plain_phase_mul(products->instrs[PCO_OP_PHASE_0], PCO_IO_S0, PCO_IO_S1, PCO_IO_FT0) ||
       !plain_phase_mul(products->instrs[PCO_OP_PHASE_1], PCO_IO_S3, PCO_IO_S4, PCO_IO_FT1) ||
       overlaps_temp(products->srcs.s[3], scale) ||
       overlaps_temp(products->srcs.s[4], scale))
      return;

   uint64_t scale_bit = BITFIELD64_BIT(scale.val);
   pco_igrp *crossed[] = { previous, clamp };
   for (unsigned i = 0; i < ARRAY_SIZE(crossed); ++i) {
      pco_igrp *group = crossed[i];
      uint64_t reads = group_temp_mask(group->srcs.s, ARRAY_SIZE(group->srcs.s));
      uint64_t writes = group_temp_mask(group->dests.w, ARRAY_SIZE(group->dests.w));
      if ((reads | writes) & scale_bit)
         return;
   }
   for (unsigned s = 0; s < 5; ++s)
      if (internal_temp_alias(sum->srcs.s[s]))
         return;

   pco_instr *test = clamp->instrs[PCO_OP_PHASE_2_TST];
   pco_instr *move = clamp->instrs[PCO_OP_PHASE_2_MOV];
   if (!pco_instr_get_phase2end(test))
      return;

   previous->hdr.oporg = PCO_OPORG_P0_P1;
   attach_phase1_mul(previous, scale, constant, scale);

   ralloc_free(clamp->instrs[PCO_OP_PHASE_1]);
   attach_phase1_mul(clamp, scratch, products->srcs.s[3], products->srcs.s[4]);
   clamp->srcs.s[5] = pco_zero;
   clamp->iss.is[0] = pco_ref_io(PCO_IO_S5);
   clamp->iss.is[2] = pco_ref_null();
   clamp->iss.is[4] = pco_ref_io(PCO_IO_FTE);
   test->src[1] = pco_ref_null();
   pco_instr_set_tst_op_main(test, PCO_TST_OP_MAIN_GZERO);
   clamp->variant.instr[PCO_OP_PHASE_2_TST].main = pco_tst_variant(test);
   add_movc_writeback(clamp, move, scratch, pco_ref_io(PCO_IO_FT1),
                      pco_ref_io(PCO_IO_FT1));
   clamp->variant.instr[PCO_OP_PHASE_2_MOV].main = pco_movc_variant(move);
   sum->srcs.s[5] = scratch;

   pco_block *block = products->parent_block;
   list_del(&products->link);
   ralloc_free(products);
   schedule_view_length_earlier(clamp, sum, scratch, carry);
   unsigned index = 0;
   pco_foreach_igrp_in_block (group, block)
      group->index = index++;
}

/* The clamp and the raw dot have the same bits under P0. The raw
 * dot can be dropped when its sole multiply only feeds that P0.
 */
static void reuse_positive_dot_for_masked_product(pco_igrp *clamp, pco_ref raw)
{
   pco_ref positive = clamp->dests.w[0];
   pco_instr *move = clamp->instrs[PCO_OP_PHASE_2_MOV];
   const pco_instr *test = clamp->instrs[PCO_OP_PHASE_2_TST];
   const pco_instr *zero = clamp->instrs[PCO_OP_PHASE_1];
   if (!output_sat_temp(positive, 1) || overlaps_temp(positive, raw) ||
       !movc_writes_full_word(move) ||
       !group_io_is(move->dest[0], PCO_IO_W0) ||
       !group_io_is(move->src[1], PCO_IO_FT0) ||
       !group_io_is(move->src[2], PCO_IO_IS4) ||
       !group_io_is(clamp->iss.is[4], PCO_IO_FT1) ||
       !test || test->op != PCO_OP_TST ||
       pco_instr_get_tst_type_main(test) != PCO_TST_TYPE_MAIN_F32 ||
       pco_instr_get_tst_op_main(test) != PCO_TST_OP_MAIN_GREATER ||
       !pco_refs_are_equal(test->dest[1], pco_p0, true) ||
       !group_io_is(test->src[0], PCO_IO_IS1) ||
       !group_io_is(test->src[1], PCO_IO_IS2) ||
       !group_io_is(clamp->iss.is[1], PCO_IO_FT0) ||
       !group_io_is(clamp->iss.is[2], PCO_IO_FT1) ||
       !zero || zero->op != PCO_OP_MBYP ||
       !group_io_is(zero->src[0], PCO_IO_S3) || pco_ref_has_mods_set(zero->src[0]) ||
       !pco_refs_are_equal(clamp->srcs.s[3], pco_zero, true))
      return;

   uint64_t raw_bit = BITFIELD64_BIT(raw.val);
   uint64_t positive_bit = BITFIELD64_BIT(positive.val);
   pco_igrp *product = NULL;
   unsigned raw_slot = 0;
   for (pco_igrp *group = pco_next_igrp(clamp); group; group = pco_next_igrp(group)) {
      uint64_t reads = group_temp_mask(group->srcs.s, ARRAY_SIZE(group->srcs.s));
      uint64_t writes = group_temp_mask(group->dests.w, ARRAY_SIZE(group->dests.w));
      if (reads & raw_bit) {
         if (product)
            return;
         for (unsigned s = 0; s < ARRAY_SIZE(group->srcs.s); ++s) {
            if (!overlaps_temp(group->srcs.s[s], raw))
               continue;
            if (product || s > 1 || !pco_refs_are_equal(group->srcs.s[s], raw, true))
               return;
            product = group;
            raw_slot = s;
         }
      }
      if (!product && ((writes & positive_bit) || group_writes_predicate(group)))
         return;
      /* Keep scanning for further reads even if a later write might kill raw. */
   }
   if (!product || product->hdr.cc != PCO_CC_E1_ZX || product->hdr.rpt != 1 ||
       (product->hdr.oporg != PCO_OPORG_P0 && product->hdr.oporg != PCO_OPORG_P0_P1) ||
       !group_io_is(product->iss.is[4], PCO_IO_FT0) ||
       !product->instrs[PCO_OP_PHASE_0] ||
       product->instrs[PCO_OP_PHASE_0]->op != PCO_OP_FMUL)
      return;

   pco_ref scratch = product->dests.w[0];
   if (!output_sat_temp(scratch, 1) || overlaps_temp(scratch, positive) ||
       overlaps_temp(scratch, raw) || overlaps_temp(product->dests.w[1], scratch))
      return;
   uint64_t scratch_bit = BITFIELD64_BIT(scratch.val);
   bool original_predicate = !group_writes_predicate(product);
   bool has_consumer = false;
   for (pco_igrp *group = pco_next_igrp(product); group; group = pco_next_igrp(group)) {
      uint64_t reads = group_temp_mask(group->srcs.s, ARRAY_SIZE(group->srcs.s));
      uint64_t writes = group_temp_mask(group->dests.w, ARRAY_SIZE(group->dests.w));
      if ((writes & scratch_bit) || ((reads & scratch_bit) &&
          (!original_predicate || group->hdr.cc != PCO_CC_E1_Z1)))
         return;
      has_consumer |= (reads & scratch_bit) != 0;
      original_predicate &= !group_writes_predicate(group);
   }
   if (!has_consumer || !ref_src_map_valid(positive, PCO_IO_S0 + raw_slot, NULL))
      return;

   product->srcs.s[raw_slot] = positive;
   move->dest[1] = pco_ref_null();
   move->src[3] = pco_ref_null();
   move->src[4] = pco_ref_null();
   clamp->iss.is[5] = pco_ref_null();
   clamp->dests.w[1] = pco_ref_null();
   clamp->hdr.w1p = false;
   clamp->variant.instr[PCO_OP_PHASE_2_MOV].main = pco_movc_variant(move);
   clamp->variant.iss = pco_igrp_iss_variant(clamp);
   fold_length_products_into_clamp(clamp, raw);
}

/* Keep the first two dot-product results internal if the last FMA
 * unconditionally restores the raw value through its second writeback.
 */
static void forward_dot_to_clamp(pco_igrp *first, unsigned temps, pco_ref internal)
{
   for (; first; first = pco_next_igrp(first)) {
      pco_igrp *add = pco_next_igrp(first);
      pco_igrp *last = add ? pco_next_igrp(add) : NULL;
      if (!last)
         return;
      if (!mask_prefix_group(first, temps) || !mask_prefix_group(add, temps) ||
          !mask_slice_group(last, temps) || last->hdr.rpt != 1 ||
          last->hdr.end || last->hdr.olchk ||
          first->hdr.oporg != PCO_OPORG_P0_P1 || add->hdr.oporg != PCO_OPORG_P0 ||
          last->hdr.oporg != PCO_OPORG_P0_P1_P2 ||
          !group_io_is(first->iss.is[5], PCO_IO_FT1) ||
          !group_io_is(add->iss.is[4], PCO_IO_FT0))
         continue;

      pco_ref value = first->dests.w[1];
      const pco_instr *mul = first->instrs[PCO_OP_PHASE_1];
      const pco_instr *fma = add->instrs[PCO_OP_PHASE_0];
      const pco_instr *clamp_fma = last->instrs[PCO_OP_PHASE_0];
      const pco_instr *move = last->instrs[PCO_OP_PHASE_2_MOV];
      if (!output_sat_temp(value, 1) || !mul || mul->op != PCO_OP_FMUL ||
          !fma || fma->op != PCO_OP_FMAD || !clamp_fma || clamp_fma->op != PCO_OP_FMAD ||
          !pco_refs_are_equal(add->dests.w[0], value, true) ||
          !pco_refs_are_equal(last->dests.w[1], value, true) ||
          !pco_refs_are_equal(add->srcs.s[2], value, true) ||
          !pco_refs_are_equal(last->srcs.s[2], value, true) ||
          !move || move->op != PCO_OP_MOVC ||
          !group_io_is(move->dest[1], PCO_IO_W1) ||
          (move->dest[1].elem && move->dest[1].elem != 0xf) ||
          !group_io_is(move->src[3], PCO_IO_FT0) ||
          !group_io_is(move->src[4], PCO_IO_IS5) ||
          !group_io_is(last->iss.is[5], PCO_IO_FT0) ||
          overlaps_temp(first->dests.w[0], value) ||
          overlaps_temp(last->dests.w[0], value))
         continue;

      uint64_t bit = BITFIELD64_BIT(value.val);
      if (group_temp_mask(first->srcs.s, ARRAY_SIZE(first->srcs.s)) & bit)
         continue;
      bool exclusive = true;
      for (unsigned s = 0; s < ARRAY_SIZE(add->srcs.s); ++s)
         if (s != 2 && (overlaps_temp(add->srcs.s[s], value) ||
                        overlaps_temp(last->srcs.s[s], value)))
            exclusive = false;
      if (!exclusive)
         continue;

      first->dests.w[1] = internal;
      add->srcs.s[2] = internal;
      add->dests.w[0] = internal;
      last->srcs.s[2] = internal;
      reuse_positive_dot_for_masked_product(last, value);
      return;
   }
}

/* Move a short reciprocal to INTL0 and put the independent product in
 * its vacated TEMP. The final pair restores both original destinations.
 */
static void rotate_reciprocal_dot_slots(pco_igrp *rsq, unsigned temps,
                                       pco_ref internal)
{
   pco_ref recip = rsq->dests.w[0];
   if (!output_sat_temp(recip, 1) || !ref_src_map_valid(recip, PCO_IO_S2, NULL) ||
       !ref_src_map_valid(internal, PCO_IO_S1, NULL) ||
       !ref_src_map_valid(internal, PCO_IO_S4, NULL))
      return;

   pco_igrp *steps[3];
   static const unsigned reciprocal_reads[] = {
      BITFIELD_BIT(1) | BITFIELD_BIT(4), BITFIELD_BIT(1), BITFIELD_BIT(4)
   };
   pco_igrp *group = rsq;
   for (unsigned i = 0; i < ARRAY_SIZE(steps); ++i) {
      group = pco_next_igrp(group);
      if (!group || !internal_temp_group_safe(group, temps) ||
          group->hdr.cc != PCO_CC_E1_ZX || group->hdr.rpt != 1 ||
          group->hdr.end || group->hdr.olchk ||
          group->hdr.oporg != PCO_OPORG_P0_P1 ||
          !group->hdr.w0p || !group->hdr.w1p)
         return;
      const pco_instr *p0 = group->instrs[PCO_OP_PHASE_0];
      const pco_instr *p1 = group->instrs[PCO_OP_PHASE_1];
      if (!p0 || !p1 || p0->op != (i < 2 ? PCO_OP_FMUL : PCO_OP_FMAD) ||
          p1->op != PCO_OP_FMUL ||
          !group_io_is(group->iss.is[4], PCO_IO_FT0) ||
          !group_io_is(group->iss.is[5], PCO_IO_FT1))
         return;

      for (unsigned s = 0; s < ARRAY_SIZE(group->srcs.s); ++s) {
         pco_ref ref = group->srcs.s[s];
         if ((reciprocal_reads[i] & BITFIELD_BIT(s)) ?
             !pco_refs_are_equal(ref, recip, true) : overlaps_temp(ref, recip))
            return;
         if ((i == 2 && s == 2) ?
             !pco_refs_are_equal(ref, internal, true) : internal_temp_alias(ref))
            return;
      }
      for (unsigned w = 0; w < ARRAY_SIZE(group->dests.w); ++w) {
         pco_ref ref = group->dests.w[w];
         if ((i == 2 && w == 1) ?
             !pco_refs_are_equal(ref, recip, true) : overlaps_temp(ref, recip))
            return;
         if (((i == 1 && w == 1) || (i == 2 && w == 0)) ?
             !pco_refs_are_equal(ref, internal, true) : internal_temp_alias(ref))
            return;
      }
      steps[i] = group;
   }

   rsq->dests.w[0] = internal;
   steps[0]->srcs.s[1] = internal;
   steps[0]->srcs.s[4] = internal;
   steps[1]->srcs.s[1] = internal;
   steps[1]->dests.w[1] = recip;
   steps[2]->srcs.s[2] = recip;
   steps[2]->srcs.s[4] = internal;
}

/* Issue two independent scalar operations immediately after the RSQ.
 * The dependent products still read the reciprocal before INTL0 is reused.
 */
static void fill_initial_rsq_latency_slot(pco_igrp *rsq, unsigned temps,
                                          pco_ref internal)
{
   pco_igrp *products = pco_next_igrp(rsq);
   pco_igrp *prep = products ? pco_next_igrp(products) : NULL;
   pco_igrp *partial = prep ? pco_next_igrp(prep) : NULL;
   if (!partial || !pco_refs_are_equal(rsq->dests.w[0], internal, true))
      return;

   pco_igrp *steps[] = { products, prep, partial };
   for (unsigned i = 0; i < ARRAY_SIZE(steps); ++i) {
      pco_igrp *group = steps[i];
      if (!internal_temp_group_safe(group, temps) ||
          group->hdr.cc != PCO_CC_E1_ZX || group->hdr.rpt != 1 ||
          group->hdr.end || group->hdr.olchk ||
          group->hdr.oporg != PCO_OPORG_P0_P1 ||
          !group->hdr.w0p || !group->hdr.w1p ||
          !group_io_is(group->iss.is[4], PCO_IO_FT0) ||
          !group_io_is(group->iss.is[5], PCO_IO_FT1))
         return;
      const pco_instr *p0 = group->instrs[PCO_OP_PHASE_0];
      const pco_instr *p1 = group->instrs[PCO_OP_PHASE_1];
      if (!p0 || !p1 || p0->op != (i ? PCO_OP_FMAD : PCO_OP_FMUL) ||
          p1->op != PCO_OP_FMUL || !group_io_is(p1->src[0], PCO_IO_S3) ||
          !group_io_is(p1->src[1], PCO_IO_S4) ||
          !pco_ref_is_null(group->srcs.s[5]) ||
          !output_sat_temp(group->dests.w[1], 1))
         return;
      for (unsigned s = 0; s < ARRAY_SIZE(group->srcs.s); ++s) {
         bool reads_rsq = (!i && (s == 1 || s == 4)) || (i == 1 && s == 4);
         pco_ref ref = group->srcs.s[s];
         if (reads_rsq) {
            if (!pco_refs_are_equal(ref, internal, true))
               return;
         } else if (!pco_ref_is_null(ref) &&
                    (!pco_ref_is_reg(ref) ||
                     (pco_ref_get_reg_class(ref) != PCO_REG_CLASS_TEMP &&
                      pco_ref_get_reg_class(ref) != PCO_REG_CLASS_SHARED &&
                      pco_ref_get_reg_class(ref) != PCO_REG_CLASS_CONST))) {
            return;
         }
      }
      if (i == 2 ? !pco_refs_are_equal(group->dests.w[0], internal, true) :
                   !output_sat_temp(group->dests.w[0], 1))
         return;
   }

   uint64_t products_reads = group_temp_mask(products->srcs.s, 5);
   uint64_t products_writes = group_temp_mask(products->dests.w, 2);
   uint64_t prep_reads = group_temp_mask(prep->srcs.s, 3);
   uint64_t prep_writes = group_temp_mask(prep->dests.w, 1);
   uint64_t square_reads = group_temp_mask(&partial->srcs.s[3], 2);
   uint64_t square_writes = group_temp_mask(&partial->dests.w[1], 1);
   uint64_t delayed_reads = group_temp_mask(&prep->srcs.s[3], 2);
   uint64_t delayed_writes = group_temp_mask(&prep->dests.w[1], 1);
   uint64_t partial_reads = group_temp_mask(partial->srcs.s, 3);
   if ((products_writes & (prep_reads | square_reads | prep_writes | square_writes)) ||
       (products_reads & (prep_writes | square_writes)) ||
       (prep_writes & (square_reads | square_writes)) ||
       (prep_reads & square_writes) ||
       (delayed_writes & (square_reads | square_writes | partial_reads)) ||
       (delayed_reads & square_writes))
      return;

   pco_instr *delayed = prep->instrs[PCO_OP_PHASE_1];
   pco_instr *square = partial->instrs[PCO_OP_PHASE_1];
   prep->instrs[PCO_OP_PHASE_1] = square;
   partial->instrs[PCO_OP_PHASE_1] = delayed;
   square->parent_igrp = prep;
   delayed->parent_igrp = partial;
   ralloc_steal(prep, square);
   ralloc_steal(partial, delayed);
   SWAP(prep->variant.instr[PCO_OP_PHASE_1], partial->variant.instr[PCO_OP_PHASE_1]);
   SWAP(prep->enc.len.instrs[PCO_OP_PHASE_1], partial->enc.len.instrs[PCO_OP_PHASE_1]);
   SWAP(prep->srcs.s[3], partial->srcs.s[3]);
   SWAP(prep->srcs.s[4], partial->srcs.s[4]);
   SWAP(prep->dests.w[1], partial->dests.w[1]);
   list_del(&prep->link);
   list_addtail(&prep->link, &products->link);
   SWAP(prep->index, products->index);
}

/* Move only the synchronous product/add/add input of an initial reciprocal
 * square root to INTL0. The FRSQ writes the original TEMP, so no internal
 * value crosses interpolation, a control edge, or the rest of the shader.
 */
static void promote_initial_length_accumulator(pco_igrp *last, pco_igrp *clamp_select,
                                              unsigned *offset_bytes)
{
   pco_func *func = last->parent_func;
   pco_common_data *common = &func->parent_shader->data.common;
   unsigned temps = func->temps;
   if (!temps || temps > 64 || common->interns || common->spilled_temps)
      return;
   pco_block *block = last->parent_block;
   pco_igrp *first = pco_first_igrp(block);
   if (first->hdr.alutype != PCO_ALUTYPE_CONTROL ||
       !internal_temp_group_safe(first, temps))
      return;
   first = pco_next_igrp(first);
   if (!first || !mask_prefix_group(first, temps))
      return;
   pco_ref accum = first->dests.w[0];
   if (!output_sat_temp(accum, 1))
      return;
   uint64_t bit = BITFIELD64_BIT(accum.val);

   pco_igrp *steps[3];
   pco_igrp *group = first;
   for (unsigned n = 0; n < ARRAY_SIZE(steps); ++n, group = pco_next_igrp(group)) {
      if (!group || !mask_prefix_group(group, temps) ||
          (group->hdr.oporg != PCO_OPORG_P0 && group->hdr.oporg != PCO_OPORG_P0_P1) ||
          !pco_refs_are_equal(group->dests.w[0], accum, true) ||
          overlaps_temp(group->dests.w[1], accum) ||
          !group_io_is(group->iss.is[4], PCO_IO_FT0))
         return;
      const pco_instr *op = group->instrs[PCO_OP_PHASE_0];
      if (!op || op->op != (n ? PCO_OP_FMAD : PCO_OP_FMUL) ||
          (n && (pco_instr_get_lp(op) ||
                 !pco_refs_are_equal(group->srcs.s[2], accum, true))))
         return;
      for (unsigned s = 0; s < ARRAY_SIZE(group->srcs.s); ++s)
         if (!(n && s == 2) && overlaps_temp(group->srcs.s[s], accum))
            return;
      steps[n] = group;
   }

   if (!group || !mask_prefix_group(group, temps) ||
       group->hdr.oporg != PCO_OPORG_P0 ||
       !pco_ref_is_null(group->dests.w[1]) ||
       !pco_refs_are_equal(group->dests.w[0], accum, true) ||
       !pco_refs_are_equal(group->srcs.s[0], accum, true) ||
       !group->instrs[PCO_OP_PHASE_0] || group->instrs[PCO_OP_PHASE_0]->op != PCO_OP_FRSQ)
      return;
   if (group_temp_mask(group->srcs.s + 1, ARRAY_SIZE(group->srcs.s) - 1) & bit)
      return;

   /* Ensure no instruction in this block already uses an internal slot. */
   pco_foreach_igrp_in_block (check, block) {
      if (!internal_temp_group_safe(check, temps))
         return;
      for (unsigned s = 0; s < ARRAY_SIZE(check->srcs.s); ++s)
         if (internal_temp_alias(check->srcs.s[s]))
            return;
      for (unsigned d = 0; d < ARRAY_SIZE(check->dests.w); ++d)
         if (internal_temp_alias(check->dests.w[d]))
            return;
   }

   pco_ref internal = pco_ref_hwreg(0, PCO_REG_CLASS_INTERN);
   for (unsigned n = 0; n < ARRAY_SIZE(steps); ++n) {
      steps[n]->dests.w[0] = internal;
      if (n)
         steps[n]->srcs.s[2] = internal;
   }
   group->srcs.s[0] = internal;
   pco_igrp *next_rsq =
      promote_following_length_accumulator(pco_next_igrp(group), temps, internal);
   forward_short_internal_rsq(group, temps, internal);
   forward_predicated_power(pco_next_igrp(group), temps, internal, clamp_select);
   promote_p1_length_accumulator(pco_next_igrp(group), temps, internal);
   forward_dot_to_clamp(pco_next_igrp(group), temps, internal);
   forward_reflection_scale(clamp_select, temps, internal);
   if (next_rsq)
      rotate_reciprocal_dot_slots(next_rsq, temps, internal);
   fill_initial_rsq_latency_slot(group, temps, internal);
   common->interns = 1;
   recalculate_group_layout(block, offset_bytes);
}

static bool terminal_f16_pack(pco_igrp *group, unsigned temps)
{
   if (!group || !mask_slice_group(group, temps) || group->hdr.rpt != 2)
      return false;
   const pco_instr *pack = group->instrs[PCO_OP_PHASE_2_PCK];
   return pack && pack->op == PCO_OP_PCK &&
          pco_instr_get_pck_fmt(pack) == PCO_PCK_FMT_F16F16;
}

static void add_movc_writeback(pco_igrp *group, pco_instr *move,
                               pco_ref dest, pco_ref on_true, pco_ref on_false)
{
   move->dest[1] = pco_ref_io(PCO_IO_W1);
   move->src[3] = on_true;
   move->src[4] = pco_ref_io(PCO_IO_IS5);
   group->iss.is[5] = on_false;
   group->dests.w[1] = dest;
   group->hdr.w1p = true;
   group->variant.iss = pco_igrp_iss_variant(group);
}

/* Give each of the two adjacent color selections a second writeback.
 * One repeats its exact selected bits and one supplies the existing +1.
 * This removes the paired copy immediately before the final output packs.
 */
static void fold_terminal_color_copy(pco_igrp *last, unsigned *offset_bytes)
{
   unsigned temps = last->parent_func->temps;
   if (!temps || temps > 64 || !terminal_f16_pack(last, temps))
      return;
   pco_igrp *pack = pco_prev_igrp(last);
   if (!terminal_f16_pack(pack, temps))
      return;
   pco_igrp *copy = pco_prev_igrp(pack);
   if (!copy || !mask_prefix_group(copy, temps) ||
       copy->hdr.oporg != PCO_OPORG_P0 || !copy->hdr.w0p || !copy->hdr.w1p ||
       !pco_refs_are_equal(copy->srcs.s[2], pco_fone, true) ||
       !group_io_is(copy->iss.is[0], PCO_IO_S2) ||
       !group_io_is(copy->iss.is[4], PCO_IO_FTE) ||
       !group_io_is(copy->iss.is[5], PCO_IO_FT0))
      return;
   const pco_instr *bypass = copy->instrs[PCO_OP_PHASE_0];
   if (!bypass || bypass->op != PCO_OP_MBYP ||
       !group_io_is(bypass->dest[0], PCO_IO_FT0) ||
       !group_io_is(bypass->src[0], PCO_IO_S0) ||
       pco_ref_has_mods_set(bypass->src[0]))
      return;

   pco_igrp *late = pco_prev_igrp(copy);
   pco_igrp *early = late ? pco_prev_igrp(late) : NULL;
   if (!early || !mask_prefix_group(early, temps) ||
       !mask_prefix_group(late, temps) || early->hdr.w1p || late->hdr.w1p ||
       !early->hdr.w0p || !late->hdr.w0p ||
       !pco_ref_is_null(early->iss.is[5]) || !pco_ref_is_null(late->iss.is[5]) ||
       !pco_refs_are_equal(early->dests.w[0], copy->srcs.s[0], true) ||
       late->instrs[PCO_OP_PHASE_2_PCK])
      return;
   pco_instr *early_move = early->instrs[PCO_OP_PHASE_2_MOV];
   pco_instr *late_move = late->instrs[PCO_OP_PHASE_2_MOV];
   pco_instr *late_test = late->instrs[PCO_OP_PHASE_2_TST];
   if (!movc_writes_full_word(early_move) || !movc_writes_full_word(late_move) ||
       !late_test || late_test->op != PCO_OP_TST ||
       !group_io_is(early_move->dest[0], PCO_IO_W0) ||
       !group_io_is(late_move->dest[0], PCO_IO_W0) ||
       !group_io_is(early_move->src[2], PCO_IO_IS4) ||
       group_io_is(late_move->src[1], PCO_IO_FT2) ||
       group_io_is(late->iss.is[4], PCO_IO_FT2))
      return;

   pco_ref one = copy->dests.w[0];
   pco_ref duplicate = copy->dests.w[1];
   if (!output_sat_temp(one, 1) || !output_sat_temp(duplicate, 1) ||
       overlaps_temp(one, duplicate))
      return;
   uint64_t writes = BITFIELD64_BIT(one.val) | BITFIELD64_BIT(duplicate.val);
   for (pco_igrp *group = early; group != copy; group = pco_next_igrp(group)) {
      if ((group_temp_mask(group->srcs.s, ARRAY_SIZE(group->srcs.s)) |
           group_temp_mask(group->dests.w, ARRAY_SIZE(group->dests.w))) & writes)
         return;
   }

   add_movc_writeback(early, early_move, duplicate, early_move->src[1], early->iss.is[4]);
   pco_ref ft2 = pco_ref_io(PCO_IO_FT2);
   pco_instr *constant = pco_pck_(late->parent_func, ft2, pco_ref_null(),
                                 .pck_fmt = PCO_PCK_FMT_ONE);
   constant->phase = PCO_OP_PHASE_2_PCK;
   constant->parent_igrp = late;
   ralloc_steal(late, constant);
   late->instrs[PCO_OP_PHASE_2_PCK] = constant;
   late->variant.instr[PCO_OP_PHASE_2_PCK].main = pco_pck_variant(constant);
   /* Match existing TST/PCK/MOVC groups, with PCK active in phase 2. */
   pco_instr_set_phase2end(late_test, false);
   late->variant.instr[PCO_OP_PHASE_2_TST].main = pco_tst_variant(late_test);
   add_movc_writeback(late, late_move, one, ft2, ft2);
   pco_block *block = copy->parent_block;
   list_del(&copy->link);
   ralloc_free(copy);
   unsigned index = 0;
   pco_foreach_igrp_in_block (group, block)
      group->index = index++;
   recalculate_group_layout(block, offset_bytes);
}

/* Every use of the selected result must interpret it as a scalar Boolean. */
static bool only_used_for_zero_test(pco_igrp *select, unsigned temps)
{
   pco_ref value = select->dests.w[0];
   if (!output_sat_temp(value, 1))
      return false;
   for (pco_igrp *group = pco_next_igrp(select); group; group = pco_next_igrp(group)) {
      if (!mask_slice_group(group, temps))
         return false;
      bool tested = false;
      pco_foreach_phase_in_igrp (group, phase) {
         pco_instr *instr = group->instrs[phase];
         pco_foreach_instr_src (src, instr) {
            if (!overlaps_temp(group_source_reg(group, *src), value))
               continue;
            if (instr->op != PCO_OP_TST || src != instr->src ||
                pco_ref_has_mods_set(*src) ||
                pco_instr_get_tst_type_main(instr) != PCO_TST_TYPE_MAIN_U32 ||
                pco_instr_get_tst_op_main(instr) != PCO_TST_OP_MAIN_ZERO ||
                !pco_ref_is_null(instr->src[1]))
               return false;
            tested = true;
         }
      }
      /* Reject an input slot whose use the routing above did not explain. */
      if ((group_temp_mask(group->srcs.s, ARRAY_SIZE(group->srcs.s)) &
           BITFIELD64_BIT(value.val)) && !tested)
         return false;
      if (group_temp_mask(group->dests.w, ARRAY_SIZE(group->dests.w)) &
          BITFIELD64_BIT(value.val))
         break;
   }
   return true;
}

/* The clamp's result is already +0 when P0 is false. Keeping the final
 * mask in that register lets those lanes skip the multiply and comparison.
 * This also requires that the old destination only feeds exact zero tests.
 */
static bool predicate_clamped_mask_select(pco_igrp *select, pco_ref mask,
                                          unsigned temps)
{
   pco_ref old = select->dests.w[0];
   const pco_instr *mul = select->instrs[PCO_OP_PHASE_0];
   const pco_instr *bypass = select->instrs[PCO_OP_PHASE_1];
   const pco_instr *test = select->instrs[PCO_OP_PHASE_2_TST];
   if (overlaps_temp(old, mask) || select->hdr.end || select->hdr.olchk ||
       !mul || mul->op != PCO_OP_FMUL || !bypass || bypass->op != PCO_OP_MBYP ||
       !test || test->op != PCO_OP_TST || !pco_ref_is_null(test->dest[1]))
      return false;

   uint64_t mask_bit = BITFIELD64_BIT(mask.val);
   uint64_t old_bit = BITFIELD64_BIT(old.val);
   bool old_live = true;
   for (pco_igrp *group = pco_next_igrp(select); group; group = pco_next_igrp(group)) {
      if (!mask_slice_group(group, temps))
         return false;
      uint64_t writes = group_temp_mask(group->dests.w, ARRAY_SIZE(group->dests.w));
      uint64_t reads = group_temp_mask(group->srcs.s, ARRAY_SIZE(group->srcs.s));
      if ((reads | writes) & mask_bit)
         return false;
      if (!old_live)
         continue;
      for (unsigned s = 0; s < ARRAY_SIZE(group->srcs.s); ++s) {
         pco_ref src = group->srcs.s[s];
         if (overlaps_temp(src, old) &&
             (pco_ref_has_mods_set(src) || !pco_refs_are_equal(src, old, true)))
            return false;
      }
      old_live = !(writes & old_bit);
   }

   select->hdr.cc = PCO_CC_E1_Z1;
   select->dests.w[0] = mask;
   for (pco_igrp *group = pco_next_igrp(select); group; group = pco_next_igrp(group)) {
      for (unsigned s = 0; s < ARRAY_SIZE(group->srcs.s); ++s)
         if (pco_refs_are_equal(group->srcs.s[s], old, true))
            group->srcs.s[s] = mask;
      if (group_temp_mask(group->dests.w, ARRAY_SIZE(group->dests.w)) & old_bit)
         break;
   }
   return true;
}

/* MAX(+0,x) can supply both the existing clamp value and the same predicate
 * as an ordered 0<x test. Its positive result is interchangeable with the
 * comparison mask only along a chain of zero selections and Boolean tests. */
static pco_igrp *reuse_clamp_predicate(pco_igrp *cmp, unsigned *offset_bytes)
{
   if (!cmp)
      return NULL;
   unsigned temps = cmp->parent_func->temps;
   pco_ref mask = cmp->dests.w[0], raw = cmp->srcs.s[3];
   if (!temps || temps > 64 || !output_sat_temp(mask, 1) ||
       !output_sat_temp(raw, 1) || mask.val >= temps || raw.val >= temps ||
       !pco_refs_are_equal(cmp->srcs.s[0], pco_zero, true))
      return NULL;
   const pco_instr *test = cmp->instrs[PCO_OP_PHASE_2_TST];
   if (!test || test->op != PCO_OP_TST ||
       pco_instr_get_tst_type_main(test) != PCO_TST_TYPE_MAIN_F32 ||
       pco_instr_get_tst_op_main(test) != PCO_TST_OP_MAIN_LESS)
      return NULL;

   uint64_t mask_bit = BITFIELD64_BIT(mask.val);
   pco_igrp *select = NULL;
   for (pco_igrp *group = pco_next_igrp(cmp); group; group = pco_next_igrp(group)) {
      if (!internal_temp_group_safe(group, temps))
         return NULL;
      for (unsigned i = 0; i < ARRAY_SIZE(group->srcs.s); ++i)
         if (internal_temp_alias(group->srcs.s[i]) || internal_temp_span(group->srcs.s[i], temps))
            return NULL;
      for (unsigned i = 0; i < ARRAY_SIZE(group->dests.w); ++i)
         if (internal_temp_alias(group->dests.w[i]) || internal_temp_span(group->dests.w[i], temps))
            return NULL;
      uint64_t reads = group_temp_mask(group->srcs.s, ARRAY_SIZE(group->srcs.s));
      if (reads & mask_bit) {
         if (select || !pco_refs_are_equal(group->srcs.s[4], mask, true) ||
             (group_temp_mask(group->srcs.s, 4) & mask_bit) ||
             overlaps_temp(group->srcs.s[5], mask))
            return NULL;
         select = group;
      }
      if (group_temp_mask(group->dests.w, ARRAY_SIZE(group->dests.w)) & mask_bit)
         break;
   }
   if (!select || !mask_slice_group(select, temps) || select->hdr.rpt != 1 ||
       !pco_ref_is_null(select->dests.w[1]))
      return NULL;
   pco_instr *zero = select->instrs[PCO_OP_PHASE_2_PCK];
   pco_instr *move = select->instrs[PCO_OP_PHASE_2_MOV];
   if (!zero || zero->op != PCO_OP_PCK || pco_instr_get_pck_fmt(zero) != PCO_PCK_FMT_ZERO ||
       !movc_writes_full_word(move) ||
       !group_io_is(select->iss.is[0], PCO_IO_S4) ||
       !group_io_is(select->iss.is[4], PCO_IO_FT2) ||
       !group_io_is(move->src[1], PCO_IO_FTE) || !group_io_is(move->src[2], PCO_IO_IS4) ||
       !only_used_for_zero_test(select, temps))
      return NULL;
   pco_foreach_phase_in_igrp (select, phase) {
      pco_instr *instr = select->instrs[phase];
      pco_foreach_instr_src (src, instr)
         if (overlaps_temp(group_source_reg(select, *src), mask) &&
             (instr != move || src != &move->src[1]))
            return NULL;
   }

   uint64_t guarded = mask_bit | BITFIELD64_BIT(raw.val);
   for (pco_igrp *group = pco_prev_igrp(cmp); group; group = pco_prev_igrp(group)) {
      if (!mask_prefix_group(group, temps))
         return NULL;
      if (!(group_temp_mask(group->dests.w, ARRAY_SIZE(group->dests.w)) & guarded))
         continue;
      pco_instr *clamp = group->instrs[PCO_OP_PHASE_2_TST];
      pco_instr *write = group->instrs[PCO_OP_PHASE_2_MOV];
      if (!pco_refs_are_equal(group->dests.w[0], mask, true) ||
          !pco_refs_are_equal(group->dests.w[1], raw, true) ||
          !pco_refs_are_equal(group->srcs.s[3], pco_zero, true) ||
          !clamp || clamp->op != PCO_OP_TST || !pco_ref_is_null(clamp->dest[1]) ||
          pco_instr_get_tst_type_main(clamp) != PCO_TST_TYPE_MAIN_F32 ||
          pco_instr_get_tst_op_main(clamp) != PCO_TST_OP_MAIN_GREATER ||
          !group_io_is(clamp->src[0], PCO_IO_IS1) || !group_io_is(clamp->src[1], PCO_IO_IS2) ||
          !group_io_is(group->iss.is[1], PCO_IO_FT0) || !group_io_is(group->iss.is[2], PCO_IO_FT1) ||
          !group_io_is(group->iss.is[4], PCO_IO_FT1) || !group_io_is(group->iss.is[5], PCO_IO_FT0) ||
          !movc_writes_full_word(write) ||
          !group_io_is(write->src[1], PCO_IO_FT0) ||
          !group_io_is(write->src[2], PCO_IO_IS4) || !group_io_is(write->src[3], PCO_IO_FT0) ||
          !group_io_is(write->src[4], PCO_IO_IS5))
         return NULL;
      pco_instr *bypass = group->instrs[PCO_OP_PHASE_1];
      if (!bypass || bypass->op != PCO_OP_MBYP ||
          !group_io_is(bypass->src[0], PCO_IO_S3) || pco_ref_has_mods_set(bypass->src[0]))
         return NULL;

      clamp->dest[1] = pco_p0;
      pco_block *block = cmp->parent_block;
      list_del(&cmp->link);
      ralloc_free(cmp);
      unsigned index = 0;
      pco_foreach_igrp_in_block (ordered, block)
         ordered->index = index++;
      recalculate_group_layout(block, offset_bytes);
      return select;
   }
   return NULL;
}

static bool terminal_half_pair(pco_igrp *pack, pco_ref lo, pco_ref hi,
                               unsigned temps)
{
   return terminal_f16_pack(pack, temps) && pack->hdr.olchk &&
          pack->hdr.oporg == PCO_OPORG_P2 && pack->hdr.w0p && !pack->hdr.w1p &&
          output_sat_temp(lo, 1) && output_sat_temp(hi, 1) &&
          lo.val + 1 == hi.val &&
          pco_refs_are_equal(pack->srcs.s[2], pco_ref_chans(lo, 2), true) &&
          group_io_is(pack->iss.is[0], PCO_IO_S2) &&
          group_io_is(pack->iss.is[3], PCO_IO_FTE) &&
          group_io_is(pack->iss.is[4], PCO_IO_FT2) &&
          pco_ref_is_reg(pack->dests.w[0]) &&
          pco_ref_get_reg_class(pack->dests.w[0]) == PCO_REG_CLASS_PIXOUT;
}

static bool terminal_zero_test(pco_instr *test)
{
   return test && test->op == PCO_OP_TST &&
          pco_instr_get_tst_type_main(test) == PCO_TST_TYPE_MAIN_U32 &&
          pco_instr_get_tst_op_main(test) == PCO_TST_OP_MAIN_ZERO &&
          group_io_is(test->src[0], PCO_IO_IS1) &&
          pco_ref_is_null(test->src[1]) && pco_ref_is_null(test->dest[1]);
}

/* The terminal threshold is already gated by the positive power mask.
 * Updating P0 there gives the final color predicate. The earlier full
 * write supplies base green when the final FMA is skipped.
 */
static void predicate_packed_green(pco_igrp *select, pco_igrp *green,
                                   unsigned temps)
{
   pco_instr *threshold = select->instrs[PCO_OP_PHASE_2_TST];
   pco_instr *fma = green->instrs[PCO_OP_PHASE_0];
   pco_instr *bypass = green->instrs[PCO_OP_PHASE_1];
   pco_instr *move = green->instrs[PCO_OP_PHASE_2_MOV];
   pco_ref base = green->srcs.s[1];
   pco_ref output = green->dests.w[0];
   if (!threshold || threshold->op != PCO_OP_TST ||
       !pco_ref_is_null(threshold->dest[1]) ||
       !fma || fma->op != PCO_OP_FMAD ||
       !group_io_is(fma->dest[0], PCO_IO_FT0) ||
       !group_io_is(fma->src[1], PCO_IO_S1) ||
       !bypass || bypass->op != PCO_OP_MBYP ||
       !group_io_is(bypass->src[0], PCO_IO_S3) ||
       pco_ref_has_mods_set(bypass->src[0]) ||
       !pco_refs_are_equal(green->srcs.s[3], base, true) ||
       !output_sat_temp(base, 1) || overlaps_temp(base, output) ||
       !group_io_is(green->iss.is[4], PCO_IO_FT0) ||
       !movc_writes_full_word(move) ||
       !group_io_is(move->src[1], PCO_IO_FT1) ||
       !group_io_is(move->src[2], PCO_IO_IS4))
      return;

   pco_igrp *producer = NULL;
   uint64_t base_bit = BITFIELD64_BIT(base.val);
   uint64_t output_bit = BITFIELD64_BIT(output.val);
   unsigned crossed = 0;
   for (pco_igrp *group = select; group && crossed++ < 12;
        group = pco_prev_igrp(group)) {
      if (group->hdr.alutype != PCO_ALUTYPE_MAIN ||
          !internal_temp_group_safe(group, temps))
         return;
      for (unsigned s = 0; s < ARRAY_SIZE(group->srcs.s); ++s)
         if (pco_ref_is_idx_reg(group->srcs.s[s]))
            return;
      for (unsigned w = 0; w < ARRAY_SIZE(group->dests.w); ++w)
         if (pco_ref_is_idx_reg(group->dests.w[w]))
            return;

      uint64_t reads = group_temp_mask(group->srcs.s, ARRAY_SIZE(group->srcs.s));
      uint64_t writes = group_temp_mask(group->dests.w, ARRAY_SIZE(group->dests.w));
      if ((reads | writes) & output_bit)
         return;
      if (writes & base_bit) {
         if (!mask_prefix_group(group, temps) ||
             !pco_refs_are_equal(group->dests.w[0], base, true) ||
             !pco_ref_is_null(group->dests.w[1]) ||
             !movc_writes_full_word(group->instrs[PCO_OP_PHASE_2_MOV]))
            return;
         producer = group;
         break;
      }
      if (reads & base_bit)
         return;
   }
   if (!producer)
      return;

   pco_igrp *rg = pco_next_igrp(green);
   pco_igrp *ba = rg ? pco_next_igrp(rg) : NULL;
   if (!ba || pco_next_igrp(ba) ||
       (group_temp_mask(rg->srcs.s, ARRAY_SIZE(rg->srcs.s)) & base_bit) ||
       (group_temp_mask(ba->srcs.s, ARRAY_SIZE(ba->srcs.s)) & base_bit))
      return;

   producer->dests.w[0] = output;
   threshold->dest[1] = pco_p0;
   select->variant.instr[PCO_OP_PHASE_2_TST].main = pco_tst_variant(threshold);
   green->hdr.oporg = PCO_OPORG_P0;
   green->hdr.cc = PCO_CC_E1_Z1;
   green->srcs.s[1] = output;
   green->srcs.s[3] = pco_ref_null();
   green->srcs.s[4] = pco_ref_null();
   green->iss.is[0] = pco_ref_null();
   green->iss.is[1] = pco_ref_null();
   const enum pco_op_phase removed[] = {
      PCO_OP_PHASE_1, PCO_OP_PHASE_2_TST, PCO_OP_PHASE_2_MOV,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(removed); ++i) {
      enum pco_op_phase phase = removed[i];
      ralloc_free(green->instrs[phase]);
      green->instrs[phase] = NULL;
      green->enc.len.instrs[phase] = 0;
   }
   green->variant.iss = pco_igrp_iss_variant(green);
}

/* If R and B use the same literal zero-select and A is one, select
 * the packed BA word directly. The preceding masked threshold can
 * leave the exact selected R value in its existing mask register.
 */
static pco_igrp *fold_packed_blue_alpha(pco_igrp *last, pco_igrp *select,
                                       unsigned *offset_bytes)
{
   if (!select || select->hdr.cc != PCO_CC_E1_Z1 ||
       select->hdr.oporg != PCO_OPORG_P0_P1_P2 || select->hdr.rpt != 1 ||
       select->hdr.olchk || select->hdr.end || select->hdr.w1p ||
       fegetround() != FE_TONEAREST)
      return NULL;

   pco_func *func = last->parent_func;
   pco_shader *shader = func->parent_shader;
   unsigned temps = func->temps;
   if (!output_sat_fp_allowed(shader) || !temps || temps > 64 ||
       !only_used_for_zero_test(select, temps))
      return NULL;

   pco_ref mask = select->dests.w[0];
   pco_igrp *red = pco_next_igrp(select);
   pco_igrp *green = red ? pco_next_igrp(red) : NULL;
   pco_igrp *rg = green ? pco_next_igrp(green) : NULL;
   if (!rg || pco_next_igrp(rg) != last ||
       !mask_prefix_group(red, temps) || !mask_prefix_group(green, temps) ||
       red->hdr.oporg != PCO_OPORG_P0_P1_P2 ||
       green->hdr.oporg != PCO_OPORG_P0_P1_P2 ||
       !red->hdr.w0p || !red->hdr.w1p || !green->hdr.w0p || !green->hdr.w1p ||
       rg->hdr.end || !last->hdr.end ||
       !terminal_half_pair(rg, red->dests.w[0], green->dests.w[0], temps) ||
       !terminal_half_pair(last, red->dests.w[1], green->dests.w[1], temps) ||
       pco_refs_are_equal(rg->dests.w[0], last->dests.w[0], true))
      return NULL;

   pco_instr *threshold = select->instrs[PCO_OP_PHASE_2_TST];
   pco_instr *select_move = select->instrs[PCO_OP_PHASE_2_MOV];
   if (!threshold || threshold->op != PCO_OP_TST ||
       !pco_ref_is_null(threshold->dest[1]) ||
       !group_io_is(select->iss.is[0], PCO_IO_S4) ||
       !group_io_is(select->iss.is[1], PCO_IO_FT0) ||
       !group_io_is(select->iss.is[2], PCO_IO_FT1) ||
       !pco_refs_are_equal(select->srcs.s[4], mask, true) ||
       !movc_writes_full_word(select_move) ||
       !group_io_is(select_move->src[1], PCO_IO_FTE) ||
       !group_io_is(select_move->src[2], PCO_IO_IS4))
      return NULL;

   const pco_instr *red_on = red->instrs[PCO_OP_PHASE_0];
   const pco_instr *red_off = red->instrs[PCO_OP_PHASE_1];
   pco_instr *red_move = red->instrs[PCO_OP_PHASE_2_MOV];
   pco_instr *green_test = green->instrs[PCO_OP_PHASE_2_TST];
   pco_instr *green_move = green->instrs[PCO_OP_PHASE_2_MOV];
   pco_instr *one = green->instrs[PCO_OP_PHASE_2_PCK];
   if (!terminal_zero_test(red->instrs[PCO_OP_PHASE_2_TST]) ||
       !terminal_zero_test(green_test) ||
       !pco_refs_are_equal(red->srcs.s[1], mask, true) ||
       !pco_refs_are_equal(green->srcs.s[4], mask, true) ||
       !group_io_is(red->iss.is[0], PCO_IO_S1) ||
       !group_io_is(green->iss.is[0], PCO_IO_S4) ||
       !group_io_is(red->iss.is[1], PCO_IO_FTE) ||
       !group_io_is(green->iss.is[1], PCO_IO_FTE) ||
       !group_io_is(red->iss.is[4], PCO_IO_FT0) ||
       !group_io_is(red->iss.is[5], PCO_IO_FT0) ||
       !group_io_is(green->iss.is[5], PCO_IO_FT2) ||
       !red_on || red_on->op != PCO_OP_MBYP ||
       !group_io_is(red_on->src[0], PCO_IO_S0) ||
       pco_ref_has_mods_set(red_on->src[0]) ||
       !red_off || red_off->op != PCO_OP_MBYP ||
       !group_io_is(red_off->src[0], PCO_IO_S3) ||
       pco_ref_has_mods_set(red_off->src[0]) ||
       !pco_refs_are_equal(red->srcs.s[3], pco_zero, true) ||
       !movc_writes_full_word(red_move) || !movc_writes_full_word(green_move) ||
       !group_io_is(red_move->src[1], PCO_IO_FT1) ||
       !group_io_is(red_move->src[2], PCO_IO_IS4) ||
       !group_io_is(red_move->src[3], PCO_IO_FT1) ||
       !group_io_is(red_move->src[4], PCO_IO_IS5) ||
       !group_io_is(green_move->src[3], PCO_IO_FT2) ||
       !group_io_is(green_move->src[4], PCO_IO_IS5) ||
       !one || one->op != PCO_OP_PCK || pco_instr_get_pck_fmt(one) != PCO_PCK_FMT_ONE)
      return NULL;

   uint64_t red_output = BITFIELD64_BIT(red->dests.w[0].val);
   if (mask.val + 1 >= temps ||
       (group_temp_mask(green->srcs.s, ARRAY_SIZE(green->srcs.s)) &
        (red_output | BITFIELD64_BIT(mask.val + 1))) ||
       overlaps_temp(green->dests.w[0], mask))
      return NULL;
   pco_ref green_temp = pco_ref_hwreg(mask.val + 1, PCO_REG_CLASS_TEMP);

   pco_common_data *common = &shader->data.common;
   pco_ref literal = red->srcs.s[0];
   if (!power_positive_literal(common, literal) ||
       common->shareds != common->fs_literals.start + common->fs_literals.count ||
       common->fs_literals.count >= MIN2(common->fs_literal_capacity, PCO_MAX_FS_LITERAL_DWORDS))
      return NULL;
   uint32_t color = common->fs_literal_values[literal.val - common->fs_literals.start];
   if (color < 0x38800000 || color > 0x3f800000)
      return NULL;
   pco_ref packed_on = pco_ref_hwreg(common->shareds, PCO_REG_CLASS_SHARED);
   /* This constant register holds half(1) in the high half and zero below. */
   pco_ref packed_off = pco_ref_hwreg(81, PCO_REG_CLASS_CONST);
   if (!ref_src_map_valid(packed_on, PCO_IO_S0, NULL) ||
       !ref_src_map_valid(packed_off, PCO_IO_S3, NULL) ||
       !pco_ref_is_null(select->srcs.s[2]) ||
       !ref_src_map_valid(literal, PCO_IO_S2, NULL))
      return NULL;

   common->fs_literal_values[common->fs_literals.count++] =
      0x3c000000 | _mesa_float_to_half(uif(color));
   ++common->shareds;
   select->srcs.s[2] = literal;
   select->srcs.s[4] = pco_ref_null();
   select->iss.is[0] = pco_ref_io(PCO_IO_S2);
   select->variant.iss = pco_igrp_iss_variant(select);

   red->srcs.s[0] = packed_on;
   red->srcs.s[3] = packed_off;
   red->dests.w[0] = last->dests.w[0];
   red->dests.w[1] = pco_ref_null();
   red->hdr.olchk = true;
   red->hdr.end = true;
   red->hdr.w1p = false;
   red->iss.is[5] = pco_ref_null();
   red_move->dest[1] = pco_ref_null();
   red_move->src[3] = pco_ref_null();
   red_move->src[4] = pco_ref_null();
   red->variant.instr[PCO_OP_PHASE_2_MOV].main = pco_movc_variant(red_move);
   red->variant.iss = pco_igrp_iss_variant(red);

   green->dests.w[0] = green_temp;
   green->hdr.w1p = false;
   green->dests.w[1] = pco_ref_null();
   green->iss.is[5] = pco_ref_null();
   green_move->dest[1] = pco_ref_null();
   green_move->src[3] = pco_ref_null();
   green_move->src[4] = pco_ref_null();
   green->instrs[PCO_OP_PHASE_2_PCK] = NULL;
   /* Decode assist sums phase lengths, including a removed phase. */
   green->enc.len.instrs[PCO_OP_PHASE_2_PCK] = 0;
   green->variant.instr[PCO_OP_PHASE_2_MOV].main = pco_movc_variant(green_move);
   ralloc_free(one);
   pco_instr_set_phase2end(green_test, true);
   green->variant.instr[PCO_OP_PHASE_2_TST].main = pco_tst_variant(green_test);
   green->variant.iss = pco_igrp_iss_variant(green);

   pco_block *block = last->parent_block;
   rg->srcs.s[2] = pco_ref_chans(mask, 2);
   list_del(&red->link);
   list_addtail(&red->link, &last->link);
   list_del(&last->link);
   ralloc_free(last);
   predicate_packed_green(select, green, temps);
   unsigned index = 0;
   pco_foreach_igrp_in_block (group, block)
      group->index = index++;
   recalculate_group_layout(block, offset_bytes);
   return red;
}

static unsigned read_parity_cost(uint64_t reads)
{
   const uint64_t even = UINT64_C(0x5555555555555555);
   unsigned a = util_bitcount64(reads & even);
   unsigned b = util_bitcount64(reads & ~even);
   return a * (a ? a - 1 : 0) + b * (b ? b - 1 : 0);
}

/* Try one physical TEMP color swap within the existing allocation.
 * Balance simultaneous scalar reads by index parity. Preserve every
 * interpolation and repeated operand span and all instruction order.
 */
static void balance_scalar_read_parity(pco_block *block, unsigned temps)
{
   uint64_t fixed = 0;
   uint64_t used = 0;
   unsigned groups = 0;
   pco_foreach_igrp_in_block (group, block) {
      if (++groups > 128)
         return;
      if (group->hdr.alutype == PCO_ALUTYPE_CONTROL) {
         const pco_instr *itr = group->instrs[PCO_OP_PHASE_CTRL];
         fixed |= group_temp_mask(&itr->dest[0], 1);
         continue;
      }
      const pco_ref *sets[] = { group->srcs.s, group->dests.w };
      const unsigned count[] = { ARRAY_SIZE(group->srcs.s), ARRAY_SIZE(group->dests.w) };
      for (unsigned set = 0; set < ARRAY_SIZE(sets); ++set) {
         for (unsigned i = 0; i < count[set]; ++i) {
            pco_ref ref = sets[set][i];
            if (!pco_ref_is_temp(ref))
               continue;
            unsigned span = MAX2(pco_ref_get_chans(ref), group->hdr.rpt);
            if (span > temps || ref.val > temps - span)
               return;
            uint64_t bits = BITFIELD64_RANGE(ref.val, span);
            used |= bits;
            if (span > 1 || pco_ref_get_bits(ref) != 32)
               fixed |= bits;
         }
      }
   }

   int best = 0;
   unsigned first = 0, second = 0;
   uint64_t movable = used & ~fixed;
   u_foreach_bit64 (a, movable & UINT64_C(0x5555555555555555)) {
      u_foreach_bit64 (b, movable & UINT64_C(0xaaaaaaaaaaaaaaaa)) {
         uint64_t pair = BITFIELD64_BIT(a) | BITFIELD64_BIT(b);
         int benefit = 0;
         pco_foreach_igrp_in_block (group, block) {
            if (group->hdr.alutype != PCO_ALUTYPE_MAIN || group->hdr.rpt != 1 ||
                (group->hdr.oporg != PCO_OPORG_P0_P1 &&
                 group->hdr.oporg != PCO_OPORG_P0_P1_P2))
               continue;
            uint64_t reads = group_temp_mask(group->srcs.s, ARRAY_SIZE(group->srcs.s));
            if ((reads & pair) && (reads & pair) != pair)
               benefit += (int)read_parity_cost(reads) - (int)read_parity_cost(reads ^ pair);
         }
         if (benefit > best) {
            best = benefit;
            first = a;
            second = b;
         }
      }
   }
   if (!best)
      return;

   pco_foreach_igrp_in_block (group, block) {
      if (group->hdr.alutype != PCO_ALUTYPE_MAIN)
         continue;
      pco_ref *sets[] = { group->srcs.s, group->dests.w };
      const unsigned count[] = { ARRAY_SIZE(group->srcs.s), ARRAY_SIZE(group->dests.w) };
      for (unsigned set = 0; set < ARRAY_SIZE(sets); ++set)
         for (unsigned i = 0; i < count[set]; ++i) {
            pco_ref *ref = &sets[set][i];
            if (!pco_ref_is_temp(*ref))
               continue;
            if (ref->val == first)
               ref->val = second;
            else if (ref->val == second)
               ref->val = first;
         }
   }
}

/* Issue a ready reciprocal before the independent scalar selection
 * immediately preceding it. The selection can then cover SFU latency.
 */
static void advance_ready_rsq(pco_block *block, unsigned temps)
{
   pco_ref internal = pco_ref_hwreg(0, PCO_REG_CLASS_INTERN);
   pco_foreach_igrp_in_block (rsq, block) {
      const pco_instr *op = rsq->instrs[PCO_OP_PHASE_0];
      if (!op || op->op != PCO_OP_FRSQ || rsq->hdr.oporg != PCO_OPORG_P0 ||
          rsq->hdr.cc != PCO_CC_E1_ZX || rsq->hdr.rpt != 1 ||
          rsq->hdr.atom || rsq->hdr.end || rsq->hdr.olchk ||
          !group_io_is(op->src[0], PCO_IO_S0) ||
          !group_io_is(op->dest[0], PCO_IO_W0) ||
          !pco_refs_are_equal(rsq->dests.w[0], internal, true) ||
          !pco_ref_is_null(rsq->dests.w[1]) ||
          !output_sat_temp(rsq->srcs.s[0], 1))
         continue;

      pco_igrp *select = pco_prev_igrp(rsq);
      pco_igrp *consumer = pco_next_igrp(rsq);
      if (!select || !consumer || !mask_prefix_group(select, temps) ||
          select->hdr.oporg != PCO_OPORG_P0_P1_P2 ||
          !select->instrs[PCO_OP_PHASE_2_TST] ||
          !movc_writes_full_word(select->instrs[PCO_OP_PHASE_2_MOV]) ||
          overlaps_temp(select->dests.w[0], rsq->srcs.s[0]) ||
          overlaps_temp(select->dests.w[1], rsq->srcs.s[0]))
         continue;

      bool uses_reciprocal = false;
      for (unsigned s = 0; s < ARRAY_SIZE(consumer->srcs.s); ++s)
         uses_reciprocal |= pco_refs_are_equal(consumer->srcs.s[s], internal, true);
      if (!uses_reciprocal)
         continue;

      list_del(&rsq->link);
      list_addtail(&rsq->link, &select->link);
      SWAP(rsq->index, select->index);
      return;
   }
}

/* Copy a plain shared word in the unused P1 slot of the preceding FMA.
 * The copy and the FMA write separate TEMP words, and neither reads the
 * other's result.
 */
static bool pair_shared_copy(pco_block *block, unsigned temps)
{
   if (!temps || temps > 64)
      return false;

   pco_foreach_igrp_in_block (fma, block) {
      if (fma->hdr.oporg != PCO_OPORG_P0 || fma->hdr.w1p ||
          !mask_prefix_group(fma, temps) ||
          !plain_phase_fma(fma->instrs[PCO_OP_PHASE_0],
                           PCO_IO_S0, PCO_IO_S1, PCO_IO_S2, PCO_IO_FT0) ||
          !group_io_is(fma->iss.is[4], PCO_IO_FT0) ||
          !pco_ref_is_null(fma->iss.is[5]))
         continue;

      pco_igrp *copy = pco_next_igrp(fma);
      if (!copy || copy->parent_block != block || copy->hdr.oporg != PCO_OPORG_P0 ||
          !copy->hdr.w0p || copy->hdr.w1p || !mask_prefix_group(copy, temps))
         continue;

      const pco_instr *op = copy->instrs[PCO_OP_PHASE_0];
      pco_ref src = copy->srcs.s[0], dest = copy->dests.w[0];
      if (!op || op->op != PCO_OP_MBYP ||
          !group_io_is(op->src[0], PCO_IO_S0) ||
          !group_io_is(op->dest[0], PCO_IO_FT0) ||
          !group_io_is(copy->iss.is[4], PCO_IO_FT0) ||
          pco_ref_has_mods_set(op->src[0]) ||
          !pco_ref_is_reg(src) || pco_ref_get_reg_class(src) != PCO_REG_CLASS_SHARED ||
          !pco_ref_is_scalar(src) || pco_ref_get_bits(src) != 32 ||
          !ref_src_map_valid(src, PCO_IO_S3, NULL) ||
          !output_sat_temp(dest, 1) ||
          !output_sat_temp(fma->dests.w[0], 1) ||
          overlaps_temp(fma->dests.w[0], dest) ||
          (group_temp_mask(fma->srcs.s, ARRAY_SIZE(fma->srcs.s)) & BITFIELD64_BIT(dest.val)))
         continue;

      pco_instr *bypass = pco_mbyp_(fma->parent_func, pco_ref_io(PCO_IO_FT1),
                                  pco_ref_io(PCO_IO_S3));
      bypass->phase = PCO_OP_PHASE_1;
      bypass->parent_igrp = fma;
      ralloc_steal(fma, bypass);
      fma->instrs[PCO_OP_PHASE_1] = bypass;
      fma->variant.instr[PCO_OP_PHASE_1].main = pco_mbyp_variant(bypass);
      fma->srcs.s[3] = src;
      fma->dests.w[1] = dest;
      fma->hdr.oporg = PCO_OPORG_P0_P1;
      fma->hdr.w1p = true;
      fma->iss.is[5] = pco_ref_io(PCO_IO_FT1);
      fma->variant.iss = pco_igrp_iss_variant(fma);
      list_del(&copy->link);
      ralloc_free(copy);
      unsigned index = 0;
      pco_foreach_igrp_in_block (group, block)
         group->index = index++;
      return true;
   }
   return false;
}

/* Put the existing alpha +1 copy in the spare phase of the preceding
 * saturated color FMA, keeping both TEMP writebacks.
 */
static bool pair_terminal_alpha_copy(pco_block *block, unsigned temps)
{
   if (!temps || temps > 64)
      return false;

   pco_foreach_igrp_in_block (fma, block) {
      const pco_instr *color = fma->instrs[PCO_OP_PHASE_0];
      if (fma->hdr.oporg != PCO_OPORG_P0 || fma->hdr.w1p ||
          !mask_prefix_group(fma, temps) ||
          !color || color->op != PCO_OP_FMAD || !pco_instr_get_sat(color) ||
          pco_instr_get_lp(color) ||
          !group_io_is(color->src[0], PCO_IO_S0) ||
          !group_io_is(color->src[1], PCO_IO_S1) ||
          !group_io_is(color->src[2], PCO_IO_S2) ||
          !group_io_is(color->dest[0], PCO_IO_FT0) ||
          !group_io_is(fma->iss.is[4], PCO_IO_FT0) ||
          !pco_ref_is_null(fma->iss.is[5]))
         continue;

      pco_igrp *copy = pco_next_igrp(fma);
      if (!copy || copy->parent_block != block || copy->hdr.oporg != PCO_OPORG_P0 ||
          !copy->hdr.w0p || copy->hdr.w1p || !mask_prefix_group(copy, temps))
         continue;

      pco_igrp *rg = pco_next_igrp(copy);
      pco_igrp *ba = pco_next_igrp(rg);
      if (!terminal_f16_pack(rg, temps) || !terminal_f16_pack(ba, temps) || !ba->hdr.end ||
          !pco_refs_are_equal(ba->srcs.s[2], pco_ref_chans(fma->dests.w[0], 2), true))
         continue;

      const pco_instr *op = copy->instrs[PCO_OP_PHASE_0];
      pco_ref src = copy->srcs.s[0], dest = copy->dests.w[0];
      if (!op || op->op != PCO_OP_MBYP ||
          !group_io_is(op->src[0], PCO_IO_S0) ||
          !group_io_is(op->dest[0], PCO_IO_FT0) ||
          !group_io_is(copy->iss.is[4], PCO_IO_FT0) ||
          pco_ref_has_mods_set(op->src[0]) ||
          !pco_refs_are_equal(src, pco_fone, true) ||
          dest.val != fma->dests.w[0].val + 1 ||
          !ref_src_map_valid(src, PCO_IO_S3, NULL) ||
          !output_sat_temp(dest, 1) ||
          !output_sat_temp(fma->dests.w[0], 1) ||
          overlaps_temp(fma->dests.w[0], dest) ||
          (group_temp_mask(fma->srcs.s, ARRAY_SIZE(fma->srcs.s)) & BITFIELD64_BIT(dest.val)))
         continue;

      pco_instr *bypass = pco_mbyp_(fma->parent_func, pco_ref_io(PCO_IO_FT1),
                                  pco_ref_io(PCO_IO_S3));
      bypass->phase = PCO_OP_PHASE_1;
      bypass->parent_igrp = fma;
      ralloc_steal(fma, bypass);
      fma->instrs[PCO_OP_PHASE_1] = bypass;
      fma->variant.instr[PCO_OP_PHASE_1].main = pco_mbyp_variant(bypass);
      fma->srcs.s[3] = src;
      fma->dests.w[1] = dest;
      fma->hdr.oporg = PCO_OPORG_P0_P1;
      fma->hdr.w1p = true;
      fma->iss.is[5] = pco_ref_io(PCO_IO_FT1);
      fma->variant.iss = pco_igrp_iss_variant(fma);
      list_del(&copy->link);
      ralloc_free(copy);
      unsigned index = 0;
      pco_foreach_igrp_in_block (group, block)
         group->index = index++;
      return true;
   }
   return false;
}

/* Keep P1's original result and fold the following in-place max(x, +0)
 * into the spare P2 slots. The ordered zero test reads FT0, and PCK
 * supplies the same +0 without consuming the other arithmetic slot.
 */
static bool fold_clamp_into_paired_fma(pco_block *block, unsigned temps)
{
   if (!temps || temps > 64)
      return false;

   pco_foreach_igrp_in_block (fma, block) {
      if (fma->hdr.oporg != PCO_OPORG_P0_P1 || !fma->hdr.w0p || !fma->hdr.w1p ||
          !mask_prefix_group(fma, temps) ||
          !plain_phase_fma(fma->instrs[PCO_OP_PHASE_0],
                           PCO_IO_S0, PCO_IO_S1, PCO_IO_S2, PCO_IO_FT0) ||
          !group_io_is(fma->iss.is[4], PCO_IO_FT0) ||
          !group_io_is(fma->iss.is[5], PCO_IO_FT1) ||
          !pco_ref_is_null(fma->iss.is[1]) || !pco_ref_is_null(fma->iss.is[2]) ||
          !output_sat_temp(fma->dests.w[0], 1) ||
          overlaps_temp(fma->dests.w[0], fma->dests.w[1]))
         continue;

      pco_igrp *clamp = pco_next_igrp(fma);
      if (!clamp || clamp->parent_block != block || !mask_prefix_group(clamp, temps) ||
          clamp->hdr.oporg != PCO_OPORG_P0_P1_P2 || !clamp->hdr.w0p || clamp->hdr.w1p ||
          !pco_refs_are_equal(clamp->dests.w[0], fma->dests.w[0], true) ||
          !pco_refs_are_equal(clamp->srcs.s[0], fma->dests.w[0], true) ||
          !pco_refs_are_equal(clamp->srcs.s[3], pco_zero, true) ||
          !group_io_is(clamp->iss.is[1], PCO_IO_FT0) ||
          !group_io_is(clamp->iss.is[2], PCO_IO_FT1) ||
          !group_io_is(clamp->iss.is[4], PCO_IO_FT1) ||
          clamp->instrs[PCO_OP_PHASE_2_PCK])
         continue;

      const pco_instr *raw = clamp->instrs[PCO_OP_PHASE_0];
      const pco_instr *zero = clamp->instrs[PCO_OP_PHASE_1];
      pco_instr *test = clamp->instrs[PCO_OP_PHASE_2_TST];
      pco_instr *move = clamp->instrs[PCO_OP_PHASE_2_MOV];
      if (!raw || raw->op != PCO_OP_MBYP || !group_io_is(raw->src[0], PCO_IO_S0) ||
          !group_io_is(raw->dest[0], PCO_IO_FT0) || pco_ref_has_mods_set(raw->src[0]) ||
          !zero || zero->op != PCO_OP_MBYP || !group_io_is(zero->src[0], PCO_IO_S3) ||
          !group_io_is(zero->dest[0], PCO_IO_FT1) || pco_ref_has_mods_set(zero->src[0]) ||
          !test || test->op != PCO_OP_TST || !pco_ref_is_null(test->dest[1]) ||
          pco_instr_get_tst_type_main(test) != PCO_TST_TYPE_MAIN_F32 ||
          pco_instr_get_tst_op_main(test) != PCO_TST_OP_MAIN_GREATER ||
          !group_io_is(test->src[0], PCO_IO_IS1) || !group_io_is(test->src[1], PCO_IO_IS2) ||
          pco_ref_has_mods_set(test->src[0]) || pco_ref_has_mods_set(test->src[1]) ||
          !movc_writes_full_word(move) || !group_io_is(move->dest[0], PCO_IO_W0) ||
          !pco_ref_is_null(move->dest[1]) ||
          !group_io_is(move->src[0], PCO_IO_FTT) || !group_io_is(move->src[1], PCO_IO_FT0) ||
          !group_io_is(move->src[2], PCO_IO_IS4))
         continue;

      pco_instr *pack = pco_pck_(fma->parent_func, pco_ref_io(PCO_IO_FT2),
                                pco_ref_null(), .pck_fmt = PCO_PCK_FMT_ZERO);
      pack->phase = PCO_OP_PHASE_2_PCK;
      pack->parent_igrp = fma;
      ralloc_steal(fma, pack);
      ralloc_steal(fma, test);
      ralloc_steal(fma, move);
      test->parent_igrp = fma;
      move->parent_igrp = fma;
      fma->instrs[PCO_OP_PHASE_2_TST] = test;
      fma->instrs[PCO_OP_PHASE_2_PCK] = pack;
      fma->instrs[PCO_OP_PHASE_2_MOV] = move;

      pco_instr_set_tst_op_main(test, PCO_TST_OP_MAIN_GZERO);
      pco_instr_set_phase2end(test, false);
      test->src[1] = pco_ref_null();
      fma->iss.is[1] = pco_ref_io(PCO_IO_FT0);
      fma->iss.is[4] = pco_ref_io(PCO_IO_FT2);
      fma->hdr.oporg = PCO_OPORG_P0_P1_P2;
      fma->variant.instr[PCO_OP_PHASE_2_TST].main = pco_tst_variant(test);
      fma->variant.instr[PCO_OP_PHASE_2_PCK].main = pco_pck_variant(pack);
      /* Once MOVC is present, route the P1 result explicitly through its
       * second writeback on both sides of the comparison. */
      pco_ref ft1 = pco_ref_io(PCO_IO_FT1);
      add_movc_writeback(fma, move, fma->dests.w[1], ft1, ft1);
      fma->variant.instr[PCO_OP_PHASE_2_MOV].main = pco_movc_variant(move);

      list_del(&clamp->link);
      ralloc_free(clamp);
      unsigned index = 0;
      pco_foreach_igrp_in_block (group, block)
         group->index = index++;
      return true;
   }
   return false;
}

static bool packed_zero_ft2(pco_igrp *g)
{
   const pco_instr *pck = g->instrs[PCO_OP_PHASE_2_PCK];
   return pck && pck->op == PCO_OP_PCK &&
          pco_instr_get_pck_fmt(pck) == PCO_PCK_FMT_ZERO &&
          group_io_is(pck->dest[0], PCO_IO_FT2);
}

static bool packed_mask_writeback(pco_igrp *g, enum pco_io yes)
{
   const pco_instr *mov = g->instrs[PCO_OP_PHASE_2_MOV];
   return movc_writes_full_word(mov) &&
          group_io_is(mov->src[1], yes) && group_io_is(mov->src[2], PCO_IO_IS4) &&
          group_io_is(g->iss.is[4], PCO_IO_FT2) && packed_zero_ft2(g);
}

static bool packed_p0_write(pco_igrp *g)
{
   const pco_instr *test = g->instrs[PCO_OP_PHASE_2_TST];
   return test && test->op == PCO_OP_TST &&
          pco_refs_are_equal(test->dest[1], pco_p0, true);
}

/* The initial diffuse clamp initializes masked lanes to +0. The
 * narrowed clamp also clears lanes that will skip the terminal test.
 */
static bool packed_zero_or_spec_mask(pco_igrp *select, pco_igrp *clamp,
                                     pco_ref mask, pco_ref spec)
{
   const pco_instr *mov = clamp->instrs[PCO_OP_PHASE_2_MOV];
   const pco_instr *zero = clamp->instrs[PCO_OP_PHASE_1];
   if (select->hdr.cc != PCO_CC_E1_Z1 || !packed_p0_write(select) ||
       !packed_mask_writeback(select, PCO_IO_FTE) ||
       !group_io_is(select->iss.is[0], PCO_IO_S2) ||
       !pco_refs_are_equal(select->srcs.s[2], spec, true) ||
       clamp->hdr.cc != PCO_CC_E1_Z1 || !packed_p0_write(clamp) ||
       !pco_refs_are_equal(clamp->dests.w[1], mask, true) ||
       !pco_refs_are_equal(clamp->srcs.s[4], mask, true) ||
       !group_io_is(clamp->iss.is[0], PCO_IO_S4) ||
       !group_io_is(clamp->iss.is[5], PCO_IO_FT1) ||
       !movc_writes_full_word(mov) ||
       !group_io_is(mov->src[3], PCO_IO_FTE) ||
       !group_io_is(mov->src[4], PCO_IO_IS5) ||
       !zero || zero->op != PCO_OP_MBYP || !group_io_is(zero->dest[0], PCO_IO_FT1) ||
       !group_io_is(zero->src[0], PCO_IO_S3) || pco_ref_has_mods_set(zero->src[0]) ||
       !pco_refs_are_equal(clamp->srcs.s[3], pco_zero, true))
      return false;

   uint64_t bit = BITFIELD64_BIT(mask.val);
   for (pco_igrp *g = pco_next_igrp(clamp); g != select; g = pco_next_igrp(g))
      if (g->hdr.cc != PCO_CC_E1_Z1 || group_writes_predicate(g) ||
          (group_temp_mask(g->dests.w, ARRAY_SIZE(g->dests.w)) & bit))
         return false;

   for (pco_igrp *g = pco_prev_igrp(clamp); g; g = pco_prev_igrp(g)) {
      if (!group_writes_predicate(g) &&
          !(group_temp_mask(g->dests.w, ARRAY_SIZE(g->dests.w)) & bit))
         continue;
      const pco_instr *test = g->instrs[PCO_OP_PHASE_2_TST];
      return g->hdr.cc == PCO_CC_E1_ZX && packed_p0_write(g) &&
             pco_refs_are_equal(g->dests.w[0], mask, true) &&
             !overlaps_temp(g->dests.w[1], mask) &&
             packed_mask_writeback(g, PCO_IO_FT0) &&
             pco_instr_get_tst_type_main(test) == PCO_TST_TYPE_MAIN_F32 &&
             pco_instr_get_tst_op_main(test) == PCO_TST_OP_MAIN_GZERO &&
             group_io_is(g->iss.is[1], PCO_IO_FT0) &&
             group_io_is(test->src[0], PCO_IO_IS1) &&
             pco_ref_is_null(test->src[1]);
   }
   return false;
}

static bool packed_literal_bypass(const pco_instr *op, enum pco_io src,
                                  enum pco_io dst)
{
   return op && op->op == PCO_OP_MBYP && group_io_is(op->src[0], src) &&
          !pco_ref_has_mods_set(op->src[0]) && group_io_is(op->dest[0], dst);
}

static void attach_packed_phase1_fma(pco_igrp *g, pco_ref dest,
                                     pco_ref a, pco_ref b, pco_ref c)
{
   pco_instr *fma = pco_fmad_(g->parent_func, pco_ref_io(PCO_IO_FT1),
                             pco_ref_io(PCO_IO_S3), pco_ref_io(PCO_IO_S4),
                             pco_ref_io(PCO_IO_S5));
   fma->phase = PCO_OP_PHASE_1;
   fma->parent_igrp = g;
   ralloc_steal(g, fma);
   g->instrs[PCO_OP_PHASE_1] = fma;
   g->variant.instr[PCO_OP_PHASE_1].main = pco_fmad_variant(fma);
   g->hdr.oporg = PCO_OPORG_P0_P1;
   g->hdr.w1p = true;
   g->srcs.s[3] = a;
   g->srcs.s[4] = b;
   g->srcs.s[5] = c;
   g->dests.w[1] = dest;
   g->iss.is[5] = pco_ref_io(PCO_IO_FT1);
   g->variant.iss = pco_igrp_iss_variant(g);
}

/* Initialize the mask at the last unconditional color selection, using
 * its existing zero pack. The reflection slice then only writes its dot.
 */
static bool initialize_mask_before_reflection(pco_igrp *clamp, pco_ref mask)
{
   const uint64_t bit = BITFIELD64_BIT(mask.val);
   const unsigned temps = clamp->parent_func->temps;
   for (pco_igrp *group = pco_prev_igrp(clamp); group; group = pco_prev_igrp(group)) {
      if ((group_temp_mask(group->srcs.s, ARRAY_SIZE(group->srcs.s)) |
           group_temp_mask(group->dests.w, ARRAY_SIZE(group->dests.w))) & bit)
         return false;
      pco_foreach_instr_in_igrp (op, group) {
         pco_foreach_instr_src (src, op)
            if (overlaps_temp(*src, mask))
               return false;
         pco_foreach_instr_dest (dst, op)
            if (overlaps_temp(*dst, mask))
               return false;
      }
      if (group->hdr.cc == PCO_CC_E1_Z1 && !group_writes_predicate(group))
         continue;

      pco_instr *move = group->instrs[PCO_OP_PHASE_2_MOV];
      if (!mask_prefix_group(group, temps) || group->hdr.oporg != PCO_OPORG_P0_P1_P2 ||
          !packed_zero_ft2(group) || !movc_writes_full_word(move) ||
          !pco_ref_is_null(move->dest[1]) || !pco_ref_is_null(group->dests.w[1]) ||
          !pco_ref_is_null(group->iss.is[5]) || group->hdr.w1p)
         return false;

      pco_ref zero = pco_ref_io(PCO_IO_FT2);
      add_movc_writeback(group, move, mask, zero, zero);
      group->variant.instr[PCO_OP_PHASE_2_MOV].main = pco_movc_variant(move);
      return true;
   }
   return false;
}

/* The final threshold overwrites the mask wherever this test succeeds.
 * Everywhere else the mask must be zero. Forward the two phase results
 * directly and leave the ordered positive test in P2.
 */
static void simplify_packed_mask_clamp(pco_igrp *clamp, pco_igrp *select, pco_ref mask)
{
   pco_instr *test = clamp->instrs[PCO_OP_PHASE_2_TST];
   pco_instr *move = clamp->instrs[PCO_OP_PHASE_2_MOV];
   pco_ref internal = pco_ref_hwreg(0, PCO_REG_CLASS_INTERN);
   if (clamp->hdr.oporg != PCO_OPORG_P0_P1_P2 ||
       !pco_refs_are_equal(clamp->dests.w[0], internal, true) ||
       !test || test->op != PCO_OP_TST ||
       pco_instr_get_tst_type_main(test) != PCO_TST_TYPE_MAIN_F32 ||
       pco_instr_get_tst_op_main(test) != PCO_TST_OP_MAIN_GREATER ||
       !group_io_is(test->src[0], PCO_IO_IS1) ||
       !group_io_is(test->src[1], PCO_IO_IS2) ||
       !group_io_is(clamp->iss.is[1], PCO_IO_FT0) ||
       !group_io_is(clamp->iss.is[2], PCO_IO_FT1) ||
       !move || !group_io_is(move->src[1], PCO_IO_FT0) ||
       !group_io_is(move->src[2], PCO_IO_IS4) ||
       !group_io_is(clamp->iss.is[4], PCO_IO_FT1))
      return;

   for (pco_igrp *group = pco_next_igrp(clamp); group; group = pco_next_igrp(group)) {
      if (group_temp_mask(group->srcs.s, ARRAY_SIZE(group->srcs.s)) & BITFIELD64_BIT(mask.val))
         return;
      pco_foreach_instr_in_igrp (op, group)
         pco_foreach_instr_src (src, op)
            if (overlaps_temp(*src, mask))
               return;
      if (group == select)
         break;
   }

   clamp->srcs.s[4] = pco_ref_null();
   clamp->iss.is[0] = pco_ref_null();
   clamp->iss.is[2] = pco_ref_null();
   clamp->iss.is[4] = pco_ref_io(PCO_IO_FT0);
   clamp->variant.iss = pco_igrp_iss_variant(clamp);
   test->src[1] = pco_ref_null();
   pco_instr_set_tst_op_main(test, PCO_TST_OP_MAIN_GZERO);
   pco_instr_set_phase2end(test, true);
   clamp->variant.instr[PCO_OP_PHASE_2_TST].main = pco_tst_variant(test);
   clamp->instrs[PCO_OP_PHASE_2_MOV] = NULL;
   clamp->enc.len.instrs[PCO_OP_PHASE_2_MOV] = 0;
   ralloc_free(move);

   if (initialize_mask_before_reflection(clamp, mask)) {
      pco_instr *zero = clamp->instrs[PCO_OP_PHASE_1];
      clamp->instrs[PCO_OP_PHASE_1] = NULL;
      clamp->enc.len.instrs[PCO_OP_PHASE_1] = 0;
      ralloc_free(zero);
      clamp->srcs.s[3] = pco_ref_null();
      clamp->iss.is[5] = pco_ref_null();
      clamp->variant.iss = pco_igrp_iss_variant(clamp);
      clamp->hdr.oporg = PCO_OPORG_P0_P2;
      clamp->hdr.w1p = false;
      clamp->dests.w[1] = pco_ref_null();
   }
}

/* A completed, spill-free fragment does not need the reserved spill
 * upload. Reuse that tail range when the following words are all literals.
 */
static void compact_literal_pool_after_ra(pco_block *block, pco_common_data *common)
{
   const unsigned start = common->fs_literals.start;
   const unsigned count = common->fs_literals.count;
   const unsigned removed = common->spill_info.count;
   if (common->spilled_temps || !removed || !count ||
       common->spill_info.start + removed != start ||
       common->shareds != start + count)
      return;

   pco_foreach_igrp_in_block (group, block) {
      for (unsigned s = 0; s < ARRAY_SIZE(group->srcs.s); ++s) {
         pco_ref src = group->srcs.s[s];
         if (pco_ref_is_idx_reg(src))
            return;
         if (!pco_ref_is_reg(src) || pco_ref_get_reg_class(src) != PCO_REG_CLASS_SHARED)
            continue;
         if (group->hdr.rpt != 1 || pco_ref_get_bits(src) != 32 ||
             src.val < start || src.val >= start + count ||
             pco_ref_get_chans(src) > start + count - src.val)
            return;
         src.val -= removed;
         if (!ref_src_map_valid(src, PCO_IO_S0 + s, NULL))
            return;
      }
      for (unsigned w = 0; w < ARRAY_SIZE(group->dests.w); ++w) {
         pco_ref dst = group->dests.w[w];
         if (pco_ref_is_idx_reg(dst) ||
             (pco_ref_is_reg(dst) && pco_ref_get_reg_class(dst) == PCO_REG_CLASS_SHARED))
            return;
      }
      pco_foreach_instr_in_igrp (op, group) {
         pco_foreach_instr_src (src, op)
            if (pco_ref_is_idx_reg(*src) ||
                (pco_ref_is_reg(*src) && pco_ref_get_reg_class(*src) == PCO_REG_CLASS_SHARED))
               return;
         pco_foreach_instr_dest (dst, op)
            if (pco_ref_is_idx_reg(*dst) ||
                (pco_ref_is_reg(*dst) && pco_ref_get_reg_class(*dst) == PCO_REG_CLASS_SHARED))
               return;
      }
   }

   pco_foreach_igrp_in_block (group, block) {
      for (unsigned s = 0; s < ARRAY_SIZE(group->srcs.s); ++s) {
         pco_ref *src = &group->srcs.s[s];
         if (pco_ref_is_reg(*src) && pco_ref_get_reg_class(*src) == PCO_REG_CLASS_SHARED)
            src->val -= removed;
      }
   }
   common->fs_literals.start -= removed;
   common->shareds -= removed;
   common->spill_info = (pco_range){0};
}

/* A literal can be replaced only when all its accesses use this port. */
static bool packed_literal_exclusive(pco_igrp *user, unsigned slot)
{
   pco_ref literal = user->srcs.s[slot];
   pco_foreach_igrp_in_block (group, user->parent_block) {
      for (unsigned s = 0; s < ARRAY_SIZE(group->srcs.s); ++s) {
         pco_ref src = group->srcs.s[s];
         if (group == user && s == slot)
            continue;
         if (pco_ref_is_reg(src) && pco_ref_get_reg_class(src) == PCO_REG_CLASS_SHARED &&
             src.val <= literal.val && literal.val - src.val < pco_ref_get_chans(src))
            return false;
      }
      pco_foreach_instr_in_igrp (op, group)
         pco_foreach_instr_src (src, op)
            if (pco_ref_is_reg(*src) &&
                pco_ref_get_reg_class(*src) == PCO_REG_CLASS_SHARED &&
                src->val <= literal.val && literal.val - src->val < pco_ref_get_chans(*src))
               return false;
   }
   return true;
}

/* Run the existing scalar arithmetic in P1. P0 can then use a shared
 * addend in S2 for the new FMA.
 */
static void pair_packed_polynomial(pco_igrp *group, pco_ref dest,
                                    pco_ref a, pco_ref b, pco_ref c)
{
   pco_instr *old = group->instrs[PCO_OP_PHASE_0];
   ralloc_free(group->instrs[PCO_OP_PHASE_1]);
   old->phase = PCO_OP_PHASE_1;
   old->dest[0] = pco_ref_io(PCO_IO_FT1);
   pco_foreach_instr_src (src, old)
      src->val += PCO_IO_S3 - PCO_IO_S0;
   group->instrs[PCO_OP_PHASE_1] = old;
   group->variant.instr[PCO_OP_PHASE_1].main =
      old->op == PCO_OP_FMAD ? pco_fmad_variant(old) : pco_fmul_variant(old);

   pco_instr *fma = pco_fmad_(group->parent_func, pco_ref_io(PCO_IO_FT0),
                             pco_ref_io(PCO_IO_S0), pco_ref_io(PCO_IO_S1),
                             pco_ref_io(PCO_IO_S2));
   fma->phase = PCO_OP_PHASE_0;
   fma->parent_igrp = group;
   ralloc_steal(group, fma);
   group->instrs[PCO_OP_PHASE_0] = fma;
   group->variant.instr[PCO_OP_PHASE_0].main = pco_fmad_variant(fma);

   for (unsigned s = 0; s < 3; ++s)
      group->srcs.s[s + 3] = group->srcs.s[s];
   group->srcs.s[0] = a;
   group->srcs.s[1] = b;
   group->srcs.s[2] = c;
   group->dests.w[1] = group->dests.w[0];
   group->dests.w[0] = dest;
   group->hdr.oporg = PCO_OPORG_P0_P1;
   group->hdr.w1p = true;
   group->iss.is[5] = pco_ref_io(PCO_IO_FT1);
   group->variant.iss = pco_igrp_iss_variant(group);
}

/* These finite color choices admit an exact packed RG blend in the
 * final dual FMA. Verify all six words before replacing the FP16 pack.
 */
static bool fold_prepacked_rg(pco_igrp *coef, pco_igrp *choice, pco_igrp *select,
                               pco_igrp *green, pco_igrp *rg, uint32_t packed_ba,
                               float green_scale, pco_common_data *common)
{
   pco_igrp *exp = pco_prev_igrp(select);
   pco_igrp *mul = exp ? pco_prev_igrp(exp) : NULL;
   pco_instr *pack = rg->instrs[PCO_OP_PHASE_2_PCK];
   pco_ref shade_a = choice->srcs.s[0], shade_b = choice->srcs.s[3];
   pco_ref spec = select->srcs.s[2], base = coef->srcs.s[4];
   pco_ref scratch = coef->dests.w[1], k1_ref = coef->srcs.s[3];
   if (!mul || !pack || pco_instr_get_roundzero(pack) || pco_instr_get_scale(pack) ||
       mul->hdr.oporg != PCO_OPORG_P0 || mul->hdr.cc != PCO_CC_E1_Z1 ||
       mul->hdr.rpt != 1 || !pco_ref_is_null(mul->dests.w[1]) ||
       !plain_phase_mul(mul->instrs[PCO_OP_PHASE_0], PCO_IO_S0, PCO_IO_S1, PCO_IO_FT0) ||
       !group_io_is(mul->iss.is[4], PCO_IO_FT0) ||
       !packed_literal_exclusive(choice, 0) || !packed_literal_exclusive(choice, 3) ||
       !packed_literal_exclusive(select, 2) ||
       common->fs_literals.count + 2 > MIN2(common->fs_literal_capacity, PCO_MAX_FS_LITERAL_DWORDS))
      return false;

   pco_ref k2_ref = pco_ref_hwreg(common->shareds, PCO_REG_CLASS_SHARED);
   pco_ref k3_ref = pco_ref_hwreg(common->shareds + 1, PCO_REG_CLASS_SHARED);
   pco_igrp *groups[] = {coef, mul};
   for (unsigned n = 0; n < ARRAY_SIZE(groups); ++n)
      for (unsigned s = 0; s < 3; ++s)
         if (!pco_ref_is_null(groups[n]->srcs.s[s]) &&
             !ref_src_map_valid(groups[n]->srcs.s[s], PCO_IO_S3 + s, NULL))
            return false;
   if (!ref_src_map_valid(k1_ref, PCO_IO_S0, NULL) ||
       !ref_src_map_valid(scratch, PCO_IO_S0, NULL) ||
       !ref_src_map_valid(base, PCO_IO_S1, NULL) ||
       !ref_src_map_valid(k2_ref, PCO_IO_S2, NULL) ||
       !ref_src_map_valid(k3_ref, PCO_IO_S2, NULL))
      return false;

   unsigned start = common->fs_literals.start;
   uint32_t *pool = common->fs_literal_values;
   float spec_value = uif(pool[spec.val - start]);
   float colors[] = {0.0f, uif(pool[shade_a.val - start]), uif(pool[shade_b.val - start])};
   float mask = uif(0x3f00fa6a), k1 = uif(0xd4779972);
   float k2 = uif(0x4a94f431), k3 = uif(0x38f950bb), ba_scale = uif(0x37e0355e);
   uint32_t off[ARRAY_SIZE(colors)];
   uint16_t red = _mesa_float_to_half(spec_value);
   for (unsigned n = 0; n < ARRAY_SIZE(colors); ++n) {
      off[n] = (uint32_t)_mesa_float_to_half(colors[n]) << 16;
      uint32_t on = ((uint32_t)_mesa_float_to_half(fmaf(green_scale, colors[n], spec_value)) << 16) | red;
      float x = uif(off[n]), t = fmaf(k1, x, k2);
      float w = fmaf(t, x, k3);
      if (!isfinite(t) || !isfinite(w) ||
          fui(fmaf(mask, w, x)) != on ||
          fui(fmaf(0.0f, w, x)) != off[n] ||
          fui(fmaf(0.0f, t, x)) != off[n])
         return false;
   }

   float bias = uif(0x3c000000);
   if (fui(fmaf(ba_scale, mask, bias)) != packed_ba)
      return false;

   pool[shade_a.val - start] = off[1];
   pool[shade_b.val - start] = off[2];
   pool[spec.val - start] = fui(mask);
   pool[k1_ref.val - start] = fui(k1);
   pool[green->srcs.s[0].val - start] = fui(ba_scale);
   pool[common->fs_literals.count++] = fui(k2);
   pool[common->fs_literals.count++] = fui(k3);
   common->shareds += 2;

   pair_packed_polynomial(coef, scratch, k1_ref, base, k2_ref);
   pair_packed_polynomial(mul, scratch, scratch, base, k3_ref);
   green->dests.w[1] = rg->dests.w[0];
   return true;
}

/* Form the packed BA word and the selected green together. A spare
 * phase computes the green coefficient for lanes that can take specular.
 * In all other lanes the zero mask preserves the original base green.
 */
static pco_igrp *fuse_packed_color_arithmetic(pco_igrp *ba, pco_igrp *select)
{
   pco_func *func = ba->parent_func;
   unsigned temps = func->temps;
   pco_common_data *common = &func->parent_shader->data.common;
   if (!select || !temps || temps > 64 || fegetround() != FE_TONEAREST ||
       common->shareds != common->fs_literals.start + common->fs_literals.count ||
       common->fs_literals.count >= MIN2(common->fs_literal_capacity, PCO_MAX_FS_LITERAL_DWORDS))
      return ba;

   pco_igrp *green = pco_next_igrp(select);
   pco_igrp *rg = green ? pco_next_igrp(green) : NULL;
   pco_igrp *clamp = select;
   for (unsigned i = 0; clamp && i < 4; ++i)
      clamp = pco_prev_igrp(clamp);
   pco_igrp *coef = clamp ? pco_prev_igrp(clamp) : NULL;
   if (!rg || !coef || pco_next_igrp(rg) != ba || !ba->hdr.end || !ba->hdr.olchk ||
       ba->hdr.oporg != PCO_OPORG_P0_P1_P2 || ba->hdr.cc != PCO_CC_E1_ZX ||
       ba->hdr.rpt != 1 || !pco_ref_is_null(ba->dests.w[1]) ||
       !terminal_zero_test(ba->instrs[PCO_OP_PHASE_2_TST]) ||
       !group_io_is(ba->iss.is[0], PCO_IO_S1) ||
       !group_io_is(ba->iss.is[1], PCO_IO_FTE) ||
       !group_io_is(ba->iss.is[4], PCO_IO_FT0) ||
       !packed_literal_bypass(ba->instrs[PCO_OP_PHASE_0], PCO_IO_S0, PCO_IO_FT0) ||
       !packed_literal_bypass(ba->instrs[PCO_OP_PHASE_1], PCO_IO_S3, PCO_IO_FT1))
      return ba;

   pco_ref mask = select->dests.w[0], g = green->dests.w[0], spec = green->srcs.s[2];
   pco_ref gscale = green->srcs.s[0], packed_on = ba->srcs.s[0];
   pco_ref packed_off = pco_ref_hwreg(81, PCO_REG_CLASS_CONST);
   pco_instr *bmov = ba->instrs[PCO_OP_PHASE_2_MOV];
   if (!terminal_half_pair(rg, mask, g, temps) || rg->hdr.end ||
       !pco_refs_are_equal(mask, ba->srcs.s[1], true) ||
       !pco_refs_are_equal(g, green->srcs.s[1], true) ||
       !pco_refs_are_equal(packed_off, ba->srcs.s[3], true) ||
       !movc_writes_full_word(bmov) ||
       !group_io_is(bmov->src[1], PCO_IO_FT1) ||
       !group_io_is(bmov->src[2], PCO_IO_IS4) ||
       green->hdr.oporg != PCO_OPORG_P0 || green->hdr.cc != PCO_CC_E1_Z1 ||
       green->hdr.rpt != 1 || green->hdr.end || green->hdr.olchk ||
       !plain_phase_fma(green->instrs[PCO_OP_PHASE_0],
                         PCO_IO_S0, PCO_IO_S1, PCO_IO_S2, PCO_IO_FT0) ||
       !power_positive_literal(common, spec) || !power_positive_literal(common, gscale) ||
       !power_positive_literal(common, packed_on) ||
       coef->hdr.oporg != PCO_OPORG_P0 || coef->hdr.cc != PCO_CC_E1_Z1 ||
       coef->hdr.rpt != 1 || coef->hdr.end || coef->hdr.olchk ||
       !pco_ref_is_null(coef->dests.w[1]) ||
       !coef->instrs[PCO_OP_PHASE_0] || coef->instrs[PCO_OP_PHASE_0]->op != PCO_OP_FMAD ||
       !group_io_is(coef->iss.is[4], PCO_IO_FT0) ||
       !packed_zero_or_spec_mask(select, clamp, mask, spec))
      return ba;

   uint64_t gbit = BITFIELD64_BIT(g.val);
   pco_igrp *base = pco_prev_igrp(coef);
   for (; base; base = pco_prev_igrp(base))
      if (group_temp_mask(base->dests.w, ARRAY_SIZE(base->dests.w)) & gbit)
         break;
   pco_igrp *choice = base ? pco_prev_igrp(base) : NULL;
   const pco_instr *bsel = base ? base->instrs[PCO_OP_PHASE_2_MOV] : NULL;
   if (!choice || !mask_prefix_group(base, temps) || !mask_prefix_group(choice, temps) ||
       !pco_refs_are_equal(base->dests.w[0], g, true) ||
       !movc_writes_full_word(bsel) || !packed_zero_ft2(base) ||
       !group_io_is(bsel->src[1], PCO_IO_FT2) || !group_io_is(bsel->src[2], PCO_IO_IS4) ||
       !group_io_is(base->iss.is[4], PCO_IO_FTE) ||
       !group_io_is(base->iss.is[0], PCO_IO_S4) ||
       !pco_refs_are_equal(base->srcs.s[4], choice->dests.w[0], true) ||
       !packed_literal_bypass(choice->instrs[PCO_OP_PHASE_0], PCO_IO_S0, PCO_IO_FT0) ||
       !packed_literal_bypass(choice->instrs[PCO_OP_PHASE_1], PCO_IO_S3, PCO_IO_FT1))
      return ba;

   pco_ref lo = choice->srcs.s[0], hi = choice->srcs.s[3], flag = choice->srcs.s[1];
   pco_instr *cmov = choice->instrs[PCO_OP_PHASE_2_MOV];
   if (!power_positive_literal(common, lo) || !power_positive_literal(common, hi) ||
       !output_sat_temp(flag, 1) || overlaps_temp(flag, g) || overlaps_temp(flag, mask) ||
       overlaps_temp(choice->dests.w[0], flag) || overlaps_temp(choice->dests.w[1], flag) ||
       !movc_writes_full_word(cmov) ||
       !group_io_is(cmov->src[1], PCO_IO_FT1) ||
       !group_io_is(cmov->src[2], PCO_IO_IS4) ||
       !group_io_is(choice->iss.is[4], PCO_IO_FT0))
      return ba;

   uint64_t flag_bit = BITFIELD64_BIT(flag.val);
   pco_igrp *flag_init = pco_prev_igrp(choice);
   for (; flag_init; flag_init = pco_prev_igrp(flag_init))
      if (group_temp_mask(flag_init->dests.w, ARRAY_SIZE(flag_init->dests.w)) & flag_bit)
         break;
   const pco_instr *fm = flag_init ? flag_init->instrs[PCO_OP_PHASE_2_MOV] : NULL;
   if (!flag_init || !mask_prefix_group(flag_init, temps) ||
       !pco_refs_are_equal(flag_init->dests.w[1], flag, true) ||
       !movc_writes_full_word(fm) || !packed_zero_ft2(flag_init) ||
       !group_io_is(fm->src[3], PCO_IO_FTE) || !group_io_is(fm->src[4], PCO_IO_IS5) ||
       !group_io_is(flag_init->iss.is[5], PCO_IO_FT2) ||
       !group_io_is(flag_init->iss.is[0], PCO_IO_S2) ||
       !power_positive_literal(common, flag_init->srcs.s[2]))
      return ba;

   pco_foreach_igrp_in_block (gcheck, ba->parent_block) {
      if (!internal_temp_group_safe(gcheck, temps))
         return ba;
      for (unsigned s = 0; s < ARRAY_SIZE(gcheck->srcs.s); ++s) {
         pco_ref src = gcheck->srcs.s[s];
         if (pco_ref_is_idx_reg(src) ||
             (gcheck != ba && pco_ref_is_reg(src) &&
              pco_ref_get_reg_class(src) == PCO_REG_CLASS_SHARED &&
              src.val <= packed_on.val && packed_on.val - src.val < pco_ref_get_chans(src)))
            return ba;
      }
      for (unsigned w = 0; w < ARRAY_SIZE(gcheck->dests.w); ++w)
         if (pco_ref_is_idx_reg(gcheck->dests.w[w]))
            return ba;
      if (gcheck != ba) {
         pco_foreach_instr_in_igrp (op, gcheck)
            pco_foreach_instr_src (ref, op)
               if (pco_ref_is_reg(*ref) &&
                   pco_ref_get_reg_class(*ref) == PCO_REG_CLASS_SHARED &&
                   ref->val <= packed_on.val && packed_on.val - ref->val < pco_ref_get_chans(*ref))
                  return ba;
      }
   }
   for (pco_igrp *q = base; q; q = pco_next_igrp(q)) {
      if ((group_temp_mask(q->srcs.s, ARRAY_SIZE(q->srcs.s)) |
           group_temp_mask(q->dests.w, ARRAY_SIZE(q->dests.w))) & flag_bit)
         return ba;
      if (q != base && q != green &&
          (group_temp_mask(q->dests.w, ARRAY_SIZE(q->dests.w)) & gbit))
         return ba;
   }

   unsigned start = common->fs_literals.start;
   const uint32_t *pool = common->fs_literal_values;
   float s = uif(pool[spec.val - start]), a = uif(pool[gscale.val - start]);
   float k = (a - 1.0f) / s;
   float base_values[] = { 0.0f, uif(pool[lo.val - start]), uif(pool[hi.val - start]) };
   for (unsigned i = 0; i < ARRAY_SIZE(base_values); ++i) {
      float c = base_values[i], weight = fmaf(k, c, 1.0f);
      if (!isfinite(weight) || fui(fmaf(s, weight, c)) != fui(fmaf(a, c, s)) ||
          fui(fmaf(0.0f, weight, c)) != fui(c))
         return ba;
   }
   uint32_t packed = pool[packed_on.val - start];
   float bias = uif(0x3c000000), m = (uif(packed) - bias) / s;
   pco_ref weight_scale = pco_ref_hwreg(common->shareds, PCO_REG_CLASS_SHARED);
   pco_ref one = pco_ref_hwreg(64, PCO_REG_CLASS_CONST);
   if (!isnormal(k) || !isnormal(m) ||
       fui(fmaf(m, s, bias)) != packed || fui(fmaf(m, 0.0f, bias)) != 0x3c000000 ||
       !ref_src_map_valid(weight_scale, PCO_IO_S3, NULL) ||
       !ref_src_map_valid(g, PCO_IO_S4, NULL) || !ref_src_map_valid(one, PCO_IO_S5, NULL) ||
       !ref_src_map_valid(packed_off, PCO_IO_S2, NULL) ||
       !ref_src_map_valid(mask, PCO_IO_S3, NULL) || !ref_src_map_valid(flag, PCO_IO_S4, NULL) ||
       !ref_src_map_valid(g, PCO_IO_S5, NULL))
      return ba;

   common->fs_literal_values[packed_on.val - start] = fui(m);
   common->fs_literal_values[common->fs_literals.count++] = fui(k);
   ++common->shareds;
   attach_packed_phase1_fma(coef, flag, weight_scale, g, one);

   green->hdr.cc = PCO_CC_E1_ZX;
   green->hdr.olchk = true;
   green->srcs.s[0] = packed_on;
   green->srcs.s[1] = mask;
   green->srcs.s[2] = packed_off;
   green->dests.w[0] = ba->dests.w[0];
   attach_packed_phase1_fma(green, g, mask, flag, g);
   simplify_packed_mask_clamp(clamp, select, mask);
   bool prepacked = fold_prepacked_rg(coef, choice, select, green, rg, packed, a, common);
   list_del(&ba->link);
   ralloc_free(ba);
   if (prepacked) {
      list_del(&rg->link);
      ralloc_free(rg);
      compact_literal_pool_after_ra(green->parent_block, common);
      green->hdr.end = true;
      return green;
   }
   rg->hdr.end = true;
   return rg;
}

bool pco_group_instrs(pco_shader *shader)
{
   pco_builder b;
   pco_igrp *igrp = NULL;
   unsigned offset_bytes = 0;
   bool dual_alu = debug_get_bool_option("PCO_DUAL_ALU", true);

   assert(!shader->is_grouped);

   if (debug_get_bool_option("PCO_SCALAR_TEMP_REUSE", true))
      reuse_scalar_temps(shader);

   pco_block *alpha_block = mark_unread_sample_alpha(shader);
   bool paired_sample_waits;
   pco_block *sample_waits_block = schedule_sample_waits(shader, &paired_sample_waits);

   pco_foreach_func_in_shader (func, shader) {
      /* TODO: double check that *start* alignment is satisfied by
       * calc_align_padding when having multiple functions?
       */
      pco_igrp *masked_cmp = NULL;
      pco_foreach_block_in_func (block, func) {
         bool scalar_pair_block =
            dual_alu && shader->stage == MESA_SHADER_FRAGMENT && !shader->is_internal &&
            !shader->data.common.spilled_temps && !func->num_params &&
            list_is_singular(&shader->funcs) && list_is_singular(&func->body) &&
            scalar_pair_block_safe(block);
         if (scalar_pair_block)
            reassign_block_pair_dests(block);
         pack_scalar_alu_selects(block, dual_alu);
         if (dual_alu)
            pair_scalar_alu_in_block(block);
         if (dual_alu && shader->stage == MESA_SHADER_FRAGMENT &&
             !shader->is_internal) {
            pair_mixed_scalar_alu_in_block(block);
            if (sink_scalar_alu_across_copy_in_block(block)) {
               pair_scalar_alu_in_block(block);
               pair_mixed_scalar_alu_in_block(block);
            }
         }

         PCO_PASS(_, shader, fold_output_sat_in_block, block);
         if (block == sample_waits_block) {
            pack_sample_coord_copies(block);
            if (paired_sample_waits)
               schedule_late_sample_waits(block);
            set_paired_sample_schedswap(block);
            /* Preserve the already chosen hints and both original fences.
             * Moving only a wait across independent coordinate preparation
             * lets a free counter issue before waiting for the other one.
             */
            if (paired_sample_waits)
               schedule_late_sample_waits_impl(block, true);
         }

         /* Recheck physical uses while every sample still writes its
          * full span. Earlier scheduling and coordinate proofs saw that span.
          */
         if (block == alpha_block) {
            retain_unread_sample_alpha(block);
            /* Use the already-proven actual return spans for subsequent
             * scheduling. No new channel omissions are introduced here.
             */
            pco_foreach_instr_in_block (instr, block)
               trim_unread_sample_alpha(instr);
         }
         if (block == sample_waits_block && paired_sample_waits)
            schedule_ready_sample_issues(block);
         if (block == sample_waits_block && paired_sample_waits)
            schedule_free_counter_issues(block);

         pack_alu_zero_selects(block);
         pack_alu_minmax(block);
         if (scalar_pair_block) {
            pair_across_scalar_window(block, false);
            fold_dual_alu_compare(block);
            pair_across_scalar_window(block, true);
         }
         predicate_masked_sfu(block);
         if (shader->stage == MESA_SHADER_FRAGMENT && !shader->is_internal)
            pair_output_copies(block);
         merge_initial_pixel_ditrp(block);

         b = pco_builder_create(func, pco_cursor_before_block(block));
         pco_foreach_instr_in_block_safe (instr, block) {
            igrp = pco_igrp_create(func);
            if (instr->op == PCO_OP_BCMP_P0)
               masked_cmp = igrp;
            pco_instr_to_igrp(&b, instr, igrp, &offset_bytes);
         }
      }

      /* Ensure the final instruction group has a total size and offset
       * that are a multiple of the icache alignment.
       */
      extend_masked_sfu_slice(masked_cmp, &offset_bytes);
      pco_igrp *clamp_select = reuse_clamp_predicate(masked_cmp, &offset_bytes);
      if (shader->stage == MESA_SHADER_FRAGMENT && !shader->is_internal &&
          list_is_singular(&shader->funcs) && list_is_singular(&func->body)) {
         fold_terminal_color_copy(igrp, &offset_bytes);
         promote_initial_length_accumulator(igrp, clamp_select, &offset_bytes);
         pco_igrp *packed = fold_packed_blue_alpha(igrp, clamp_select, &offset_bytes);
         if (packed) {
            igrp = packed;
            balance_scalar_read_parity(igrp->parent_block, func->temps);
            advance_ready_rsq(igrp->parent_block, func->temps);
            igrp = fuse_packed_color_arithmetic(igrp, clamp_select);
            recalculate_group_layout(igrp->parent_block, &offset_bytes);
         } else {
            pco_block *block = igrp->parent_block;
            bool changed = pair_shared_copy(block, func->temps);
            changed |= fold_clamp_into_paired_fma(block, func->temps);
            changed |= pair_terminal_alpha_copy(block, func->temps);
            if (changed)
               recalculate_group_layout(block, &offset_bytes);
         }
      }
      calc_align_padding(igrp, &offset_bytes);
   }

   shader->is_grouped = true;
   return true;
}
