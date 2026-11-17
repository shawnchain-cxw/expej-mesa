/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/*
 * Copyright (c) 2026 Shawn Chain (Expej modifications)
 */

/**
 * \file pco_const_imms.c
 *
 * \brief PCO constant immediates lowering pass.
 */

#include "pco.h"
#include "pco_builder.h"
#include "pco_internal.h"
#include "util/macros.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

/** Mapping of constant register values and their indices. */
struct const_reg_def {
   uint32_t val;
   uint8_t idx;
   bool flr : 1;
   bool neg : 1;
};

/** Constant register values (sorted for bsearch). */
static const struct const_reg_def const_reg_defs[] = {
   { 0x00000000, 0, false, false }, /* */
   { 0x00000001, 1, false, false }, /* */
   { 0x00000002, 2, false, false }, /* */
   { 0x00000003, 3, false, false }, /* */
   { 0x00000004, 4, false, false }, /* */
   { 0x00000005, 5, false, false }, /* */
   { 0x00000006, 6, false, false }, /* */
   { 0x00000007, 7, false, false }, /* */
   { 0x00000008, 8, false, false }, /* */
   { 0x00000009, 9, false, false }, /* */
   { 0x0000000a, 10, false, false }, /* */
   { 0x0000000b, 11, false, false }, /* */
   { 0x0000000c, 12, false, false }, /* */
   { 0x0000000d, 13, false, false }, /* */
   { 0x0000000e, 14, false, false }, /* */
   { 0x0000000f, 15, false, false }, /* */
   { 0x00000010, 16, false, false }, /* */
   { 0x00000011, 17, false, false }, /* */
   { 0x00000012, 18, false, false }, /* */
   { 0x00000013, 19, false, false }, /* */
   { 0x00000014, 20, false, false }, /* */
   { 0x00000015, 21, false, false }, /* */
   { 0x00000016, 22, false, false }, /* */
   { 0x00000017, 23, false, false }, /* */
   { 0x00000018, 24, false, false }, /* */
   { 0x00000019, 25, false, false }, /* */
   { 0x0000001a, 26, false, false }, /* */
   { 0x0000001b, 27, false, false }, /* */
   { 0x0000001c, 28, false, false }, /* */
   { 0x0000001d, 29, false, false }, /* */
   { 0x0000001e, 30, false, false }, /* */
   { 0x0000001f, 31, false, false }, /* */
   { 0x0000007f, 147, false, false }, /* */
   { 0x37800000, 134, false, false }, /* */
   { 0x38000000, 135, false, false }, /* */
   { 0x38800000, 88, false, false }, /* */
   { 0x39000000, 87, false, false }, /* */
   { 0x39800000, 86, false, false }, /* */
   { 0x3a000000, 85, false, false }, /* */
   { 0x3a800000, 84, false, false }, /* */
   { 0x3b000000, 83, false, false }, /* */
   { 0x3b4d2e1c, 136, false, false }, /* */
   { 0x3b800000, 82, false, false }, /* */
   { 0x3c000000, 81, false, false }, /* */
   { 0x3c800000, 80, false, false }, /* */
   { 0x3d000000, 79, false, false }, /* */
   { 0x3d25aee6, 156, false, false }, /* */
   { 0x3d6147ae, 140, false, false }, /* */
   { 0x3d800000, 78, false, false }, /* */
   { 0x3d9e8391, 157, false, false }, /* */
   { 0x3e000000, 77, false, false }, /* */
   { 0x3e2aaaab, 153, false, false }, /* */
   { 0x3e800000, 76, false, false }, /* */
   { 0x3e9a209b, 145, false, false }, /* */
   { 0x3ea2f983, 128, false, false }, /* */
   { 0x3eaaaaab, 152, false, false }, /* */
   { 0x3ebc5ab2, 90, false, false }, /* */
   { 0x3ed55555, 138, false, false }, /* */
   { 0x3f000000, 75, false, false }, /* */
   { 0x3f22f983, 129, false, false }, /* */
   { 0x3f317218, 146, false, false }, /* */
   { 0x3f3504f3, 92, false, false }, /* */
   { 0x3f490fdb, 93, false, false }, /* */
   { 0x3f72a76f, 158, false, false }, /* */
   { 0x3f800000, 64, false, false }, /* */
   { 0x3f860a92, 151, false, false }, /* */
   { 0x3f870a3d, 139, false, false }, /* */
   { 0x3fa2f983, 130, false, false }, /* */
   { 0x3fb504f3, 91, false, false }, /* */
   { 0x3fb8aa3b, 155, false, false }, /* */
   { 0x3fc90fdb, 94, false, false }, /* */
   { 0x40000000, 65, false, false }, /* */
   { 0x4019999a, 159, false, false }, /* */
   { 0x402df854, 89, false, false }, /* */
   { 0x40490fdb, 95, false, false }, /* */
   { 0x40549a78, 154, false, false }, /* */
   { 0x40800000, 66, false, false }, /* */
   { 0x40c90fdb, 131, false, false }, /* */
   { 0x41000000, 67, false, false }, /* */
   { 0x41490fdb, 132, false, false }, /* */
   { 0x414eb852, 137, false, false }, /* */
   { 0x41800000, 68, false, false }, /* */
   { 0x41c90fdb, 133, false, false }, /* */
   { 0x42000000, 69, false, false }, /* */
   { 0x42800000, 70, false, false }, /* */
   { 0x43000000, 71, false, false }, /* */
   { 0x43800000, 72, false, false }, /* */
   { 0x44000000, 73, false, false }, /* */
   { 0x44800000, 74, false, false }, /* */
   { 0x4b000000, 149, false, false }, /* */
   { 0x4b800000, 150, false, false }, /* */
   { 0x7f7fffff, 148, false, false }, /* */
   { 0x7f800000, 142, false, false }, /* */
   { 0x7fff7fff, 144, false, false }, /* */
   { 0x80000000, 141, false, false }, /* */
   { 0xffffffff, 143, false, false }, /* */
};

/**
 * \brief Comparison function for bsearch() to support rogue_const_reg_def.
 *
 * \param[in] lhs The left hand side of the comparison.
 * \param[in] rhs The right hand side of the comparison.
 * \return 0 if (lhs == rhs), -1 if (lhs < rhs), 1 if (lhs > rhs).
 */
static int constreg_cmp(const void *lhs, const void *rhs)
{
   const struct const_reg_def *l = lhs;
   const struct const_reg_def *r = rhs;

   if (l->val < r->val)
      return -1;
   else if (l->val > r->val)
      return 1;

   return 0;
}

/**
 * \brief Looks up an immediate in constant registers.
 *
 * \param[in] imm The immediate to lookup.
 * \return A pointer to the constant register definition,
 *         or NULL if no constant register was found.
 */
inline static const struct const_reg_def *constreg_lookup(uint32_t imm)
{
   return bsearch(&(struct const_reg_def){ .val = imm },
                  const_reg_defs,
                  ARRAY_SIZE(const_reg_defs),
                  sizeof(*const_reg_defs),
                  constreg_cmp);
}

/* Reject any ordinary or indexed SHARED write before changing the shader.
 * The driver reserves an appended pool range, but an indexed store could still
 * address that range. Application-side effects and function order do not prove
 * the absence of such stores.
 */
static bool fs_literal_shareds_read_only(pco_shader *shader)
{
   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_instr_in_func (instr, func) {
         pco_foreach_instr_dest (pdest, instr) {
            if ((pco_ref_is_reg(*pdest) || pco_ref_is_idx_reg(*pdest)) &&
                pco_ref_get_reg_class(*pdest) == PCO_REG_CLASS_SHARED)
               return false;
         }
      }
   }
   return true;
}

/* The driver-approved fragment pool preserves the exact 32-bit FP literal,
 * including NaN payload, signed zero and subnormal encodings. No arithmetic.
 */
static bool preload_fs_literal(pco_shader *shader, pco_instr *instr)
{
   pco_common_data *common = &shader->data.common;
   if (!common->fs_literal_capacity || shader->is_internal ||
       shader->stage != MESA_SHADER_FRAGMENT || shader->is_grouped ||
       shader->is_legalized || instr->op != PCO_OP_MOVI32 ||
       instr->num_dests != 1 || instr->num_srcs != 1 ||
       !pco_instr_has_default_exec(instr) || pco_instr_get_rpt(instr) != 1 ||
       pco_instr_get_olchk(instr) || pco_instr_get_atom(instr) ||
       pco_instr_get_end(instr) || !pco_ref_is_ssa(instr->dest[0]) ||
       pco_ref_get_bits(instr->dest[0]) != 32 ||
       pco_ref_get_dtype(instr->dest[0]) != PCO_DTYPE_FLOAT ||
       pco_ref_get_chans(instr->dest[0]) != 1 ||
       pco_ref_has_mods_set(instr->dest[0]) ||
       !pco_ref_is_imm(instr->src[0]) ||
       pco_ref_get_bits(instr->src[0]) != 32 ||
       pco_ref_get_dtype(instr->src[0]) != PCO_DTYPE_FLOAT ||
       pco_ref_get_chans(instr->src[0]) != 1 ||
       pco_ref_has_mods_set(instr->src[0]))
      return false;

   assert(common->fs_literal_capacity <= PCO_MAX_FS_LITERAL_DWORDS);
   assert(common->fs_literals.count <= common->fs_literal_capacity);
   assert(common->shareds == common->fs_literals.start + common->fs_literals.count);

   uint32_t bits = pco_ref_get_imm(instr->src[0]);
   unsigned index;
   for (index = 0; index < common->fs_literals.count; ++index) {
      if (common->fs_literal_values[index] == bits)
         break;
   }
   if (index == common->fs_literals.count) {
      if (index == common->fs_literal_capacity)
         return false;
      common->fs_literal_values[index] = bits;
      ++common->fs_literals.count;
      ++common->shareds;
   }

   pco_builder b =
      pco_builder_create(instr->parent_func, pco_cursor_before_instr(instr));
   pco_mov(&b, instr->dest[0],
           pco_ref_hwreg(common->fs_literals.start + index, PCO_REG_CLASS_SHARED));
   pco_instr_delete(instr);
   return true;
}

/* Both FMA multiplicands encode source negation even when the bank
 * legalizer commutes them. Leave other uses on the literal path.
 */
static bool fold_negated_constant(pco_instr *mov, bool *progress)
{
   pco_ref dest = mov->dest[0];
   pco_ref imm = mov->src[0];
   if (!pco_ref_is_ssa(dest) || pco_ref_get_dtype(dest) != PCO_DTYPE_FLOAT ||
       pco_ref_get_bits(dest) != 32 || pco_ref_get_chans(dest) != 1 ||
       pco_ref_has_mods_set(dest) || pco_ref_has_mods_set(imm) ||
       !pco_instr_has_default_exec(mov) || pco_instr_get_rpt(mov) != 1 ||
       pco_instr_get_olchk(mov) || pco_instr_get_atom(mov) || pco_instr_get_end(mov))
      return false;

   uint32_t bits = pco_ref_get_imm(imm);
   uint32_t magnitude = bits & 0x7fffffff;
   if (bits == magnitude || magnitude < 0x00800000 || magnitude >= 0x7f800000)
      return false;

   const struct const_reg_def *constant = constreg_lookup(magnitude);
   if (!constant || constant->flr || constant->neg)
      return false;

   pco_ref neg = pco_ref_neg(pco_ref_hwreg(constant->idx, PCO_REG_CLASS_CONST));
   bool needs_literal = false;
   pco_foreach_instr_in_func (instr, mov->parent_func) {
      pco_foreach_instr_src_ssa (src, instr) {
         if (src->val != dest.val)
            continue;
         if (instr->op != PCO_OP_FMAD || src - instr->src >= 2 ||
             pco_instr_get_lp(instr) ||
             pco_instr_get_rpt(instr) != 1 || !pco_refs_are_equal(*src, dest, true)) {
            needs_literal = true;
            continue;
         }
         *src = neg;
         *progress = true;
      }
   }
   if (needs_literal)
      return false;

   pco_instr_delete(mov);
   *progress = true;
   return true;
}

/** Convert immediates to hardware constants or approved immutable SHAREDs. */
bool pco_const_imms(pco_shader *shader)
{
   bool progress = false;
   const bool allow_fs_pool = shader->data.common.fs_literal_capacity &&
                              fs_literal_shareds_read_only(shader);

   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_instr_in_func_safe (instr, func) {
         if (instr->op != PCO_OP_MOVI32)
            continue;

         const struct const_reg_def *const_reg_def =
            constreg_lookup(pco_ref_get_imm(instr->src[0]));

         if (!const_reg_def) {
            if (allow_fs_pool && fold_negated_constant(instr, &progress))
               continue;
            if (allow_fs_pool)
               progress |= preload_fs_literal(shader, instr);
            continue;
         }

         pco_builder b =
            pco_builder_create(func, pco_cursor_before_instr(instr));

         pco_ref dest = instr->dest[0];
         pco_ref const_reg =
            pco_ref_hwreg(const_reg_def->idx, PCO_REG_CLASS_CONST);

         if (!const_reg_def->flr && !const_reg_def->neg) {
            pco_mov(&b, dest, const_reg);
         } else if (!const_reg_def->flr && const_reg_def->neg) {
            pco_fneg(&b, dest, const_reg);
         } else if (const_reg_def->flr && !const_reg_def->neg) {
            pco_fflr(&b, dest, const_reg);
         } else {
            /* TODO: use floor and neg mods when support for > 1 is added. */
            const_reg = pco_ref_flr(const_reg);
            const_reg = pco_ref_neg(const_reg);

            pco_fadd(&b, dest, const_reg, pco_zero);
         }

         pco_instr_delete(instr);
         progress = true;
      }
   }

   return progress;
}
