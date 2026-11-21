/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/*
 * Copyright (c) 2026 Shawn Chain (Expej modifications)
 */

/**
 * \file pco_opt.c
 *
 * \brief PCO optimization passes.
 */

#include "pco.h"
#include "pco_builder.h"
#include "pco_map.h"
#include "util/bitscan.h"
#include "util/bitset.h"
#include "util/macros.h"
#include "util/ralloc.h"
#include "util/u_debug.h"
#include "util/u_dynarray.h"

#include <assert.h>
#include <stdbool.h>
#include <limits.h>
#include <string.h>

/** Source use. */
struct pco_use {
   pco_instr *instr;
   pco_ref *psrc;
};

/** Shared optimization context. */
struct pco_opt_ctx {
   void *mem_ctx;
   struct util_dynarray mods;
};

/**
 * \brief Prepares modifiers and their users for propagation.
 *
 * Instructions with commutative sources may use a modifier in the source which
 * can't have said modifier applied to it, e.g. fadd can have {abs,neg,flr} set
 * in src0, but src1 only supports abs.
 *
 * \param[in,out] shader PCO shader.
 * \param[in,out] ctx Shared optimization context.
 * \return True if any instructions were modified.
 */
static inline bool pco_opt_prep_mods(pco_shader *shader,
                                     struct pco_opt_ctx *ctx)
{
   bool progress = false;

   util_dynarray_init(&ctx->mods, ctx->mem_ctx);

   /* TODO: support for more modifiers/ops. */
   /* TODO: support cases where > 1 modifier can be applied (e.g. .abs.neg),
    * and where modifiers might need to be applied on more than one source.
    */
   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_instr_in_func_safe (mod, func) {
         if (mod->op != PCO_OP_FNEG && mod->op != PCO_OP_FABS &&
             mod->op != PCO_OP_FFLR)
            continue;

         pco_foreach_instr_in_func_from (instr, mod) {
            if (instr->op != PCO_OP_FADD && instr->op != PCO_OP_FMUL)
               continue;

            pco_ref *match_src = NULL;
            pco_ref *other_src = NULL;
            pco_foreach_instr_src (psrc, instr) {
               if (!pco_ref_is_ssa(*psrc) || psrc->val != mod->dest[0].val)
                  other_src = psrc;
               else
                  match_src = psrc;
            }

            /* Instruction doesn't use the mod. */
            if (!match_src)
               continue;

            /* Mod used in *both* sources; swapping would do nothing. */
            if (!other_src)
               continue;

            unsigned match_src_index = match_src - instr->src;
            unsigned other_src_index = other_src - instr->src;

            bool match_has_mod = false;
            bool other_has_mod = false;

            switch (mod->op) {
            case PCO_OP_FNEG:
               match_has_mod = pco_instr_src_has_neg(instr, match_src_index);
               other_has_mod = pco_instr_src_has_neg(instr, other_src_index);
               break;

            case PCO_OP_FABS:
               match_has_mod = pco_instr_src_has_abs(instr, match_src_index);
               other_has_mod = pco_instr_src_has_abs(instr, other_src_index);
               break;

            case PCO_OP_FFLR:
               match_has_mod = pco_instr_src_has_flr(instr, match_src_index);
               other_has_mod = pco_instr_src_has_flr(instr, other_src_index);
               break;

            default:
               UNREACHABLE("");
            }

            /* Source can already have the mod set. */
            if (match_has_mod)
               continue;

            /* Other source can't have the mod set either. */
            if (!other_has_mod)
               continue;

            /* Swap the sources. */
            pco_ref tmp = *match_src;
            *match_src = *other_src;
            *other_src = tmp;

            progress = true;
         }

         /* Rewrite the mod op to a mov. */
         pco_ref src = mod->src[0];
         switch (mod->op) {
         case PCO_OP_FNEG:
            src = pco_ref_neg(src);
            break;

         case PCO_OP_FABS:
            src = pco_ref_abs(src);
            break;

         case PCO_OP_FFLR:
            src = pco_ref_flr(src);
            break;

         default:
            UNREACHABLE("");
         }

         pco_builder b = pco_builder_create(func, pco_cursor_before_instr(mod));
         pco_instr *mov = pco_mov(&b, mod->dest[0], src);
         util_dynarray_append(&ctx->mods, mov);
         pco_instr_delete(mod);

         progress = true;
      }
   }

   return progress;
}

/**
 * \brief Lowers modifiers to hardware instructions.
 *
 * \param[in,out] shader PCO shader.
 * \param[in,out] ctx Shared optimization context.
 * \return True if any instructions were modified.
 */
static inline bool pco_opt_lower_mods(pco_shader *shader,
                                      struct pco_opt_ctx *ctx)
{
   bool progress = false;

   util_dynarray_foreach (&ctx->mods, pco_instr *, pmod) {
      pco_instr *mod = *pmod;

      pco_builder b =
         pco_builder_create(mod->parent_func, pco_cursor_before_instr(mod));

      if (mod->src[0].flr)
         pco_fadd(&b, mod->dest[0], mod->src[0], pco_zero);
      else
         pco_mbyp(&b, mod->dest[0], mod->src[0]);

      pco_instr_delete(mod);

      progress = true;
   }

   return progress;
}

/**
 * \brief Checks if an instruction can be back-propagated.
 *
 * \param[in] to Instruction being back-propagated to.
 * \param[in] from Instruction being back-propagated from.
 * \return True if from can be back-propagated.
 */
static inline bool can_back_prop_instr(const pco_instr *to,
                                       const pco_instr *from)
{
   const struct pco_op_info *info = &pco_op_info[from->op];

   /* Ensure any op mods set in from can also be set in to. */
   u_foreach_bit64 (mod, info->mods) {
      if (pco_instr_has_mod(from, mod) && pco_instr_mod_is_set(from, mod) &&
          !pco_instr_has_mod(to, mod))
         return false;
   }

   return true;
}

/**
 * \brief Transfers any op mods that have been set.
 *
 * \param[in] to Instruction receiving the op mods.
 * \param[in] from Instruction providing the op mods.
 */
static inline void xfer_set_op_mods(pco_instr *to, const pco_instr *from)
{
   const struct pco_op_info *info = &pco_op_info[from->op];

   /* Transfer set op mods. */
   u_foreach_bit64 (mod, info->mods) {
      if (pco_instr_has_mod(from, mod) && pco_instr_mod_is_set(from, mod)) {
         assert(pco_instr_has_mod(to, mod));
         pco_instr_set_mod(to, mod, pco_instr_get_mod(from, mod));
      }
   }
}

/**
 * \brief Tries to back-propagate an instruction.
 *
 * \param[in] uses Global list of uses.
 * \param[in] instr Instruction to try and back-propagate.
 * \return True if back-propagation was successful.
 */
static inline bool try_back_prop_instr(struct pco_use *uses, pco_instr *instr)
{
   pco_ref *pdest_to = &instr->dest[0];
   if (instr->num_dests != 1 || !pco_ref_is_ssa(*pdest_to))
      return false;

   struct pco_use *use = &uses[pdest_to->val];
   if (!use->instr)
      return false;

   /* TODO: allow propagating instructions which can have their dest/op
    * modifiers set to perform the same operations as use source modifiers.
    *
    * Make sure to check in can_back_prop_instr when implementing this.
    * We're fine for now since mov has no settable dest mods.
    */
   if (use->instr->op != PCO_OP_MOV || pco_ref_has_mods_set(*use->psrc))
      return false;

   if (!can_back_prop_instr(instr, use->instr))
      return false;

   pco_ref *pdest_from = &use->instr->dest[0];

   if (pco_ref_is_idx_reg(*pdest_from))
      return false;

   if (pco_ref_is_reg(*pdest_from) &&
       pco_ref_get_reg_class(*pdest_from) == PCO_REG_CLASS_PIXOUT) {
      return false;

      bool has_isp_fb = false;

      pco_foreach_instr_in_func_from_rev (rev_instr, use->instr) {
         if (rev_instr == instr)
            break;

         if (rev_instr->op == PCO_OP_ALPHAF || rev_instr->op == PCO_OP_DEPTHF) {
            has_isp_fb = true;
            break;
         }
      }

      if (has_isp_fb)
         return false;

      /* Don't move pixout regs into instructions that already use them. */
      pco_foreach_instr_src (psrc, instr) {
         if (pco_ref_is_reg(*psrc) &&
             pco_ref_get_reg_class(*psrc) == PCO_REG_CLASS_PIXOUT) {
            return false;
         }
      }
   }

   assert(pco_ref_get_bits(*pdest_from) == pco_ref_get_bits(*pdest_to));
   assert(pco_ref_get_chans(*pdest_from) == pco_ref_get_chans(*pdest_to));
   assert(!pco_ref_has_mods_set(*pdest_from) &&
          !pco_ref_has_mods_set(*pdest_to));

   /* Propagate the destination and the set op mods. */
   /* TODO: types? */
   *pdest_to = *pdest_from;
   xfer_set_op_mods(instr, use->instr);
   pco_instr_delete(use->instr);

   return true;
}

/**
 * \brief Instruction back-propagation pass.
 *
 * \param[in,out] shader PCO shader.
 * \return True if any back-propagations were performed.
 */
static inline bool pco_opt_back_prop(pco_shader *shader)
{
   bool progress = false;
   struct pco_use *uses;
   BITSET_WORD *multi_uses;

   pco_foreach_func_in_shader_rev (func, shader) {
      uses = rzalloc_array_size(NULL, sizeof(*uses), func->next_ssa);
      multi_uses = rzalloc_array_size(uses,
                                      sizeof(*multi_uses),
                                      BITSET_WORDS(func->next_ssa));

      pco_foreach_instr_in_func_safe_rev (instr, func) {
         pco_foreach_instr_src_ssa (psrc, instr) {
            if (BITSET_TEST(multi_uses, psrc->val) || uses[psrc->val].instr) {
               BITSET_SET(multi_uses, psrc->val);
               uses[psrc->val].instr = NULL;
               continue;
            }

            uses[psrc->val] = (struct pco_use){
               .instr = instr,
               .psrc = psrc,
            };
         }

         progress |= try_back_prop_instr(uses, instr);
      }

      ralloc_free(uses);
   }

   return progress;
}

/**
 * \brief Checks if a source can be forward-propagated.
 *
 * \param[in] to_instr Instruction being forward-propagated to.
 * \param[in] to Source being forward-propagated to.
 * \param[in] move Instruction defining the source.
 * \return True if from can be forward-propagated.
 */
static inline bool can_fwd_prop_src(const pco_instr *to_instr,
                                    const pco_ref *to,
                                    pco_instr *move)
{
   const pco_ref *from = &move->src[0];
   /* Check sizes. */
   if (pco_ref_get_bits(*from) != pco_ref_get_bits(*to))
      return false;

   if (pco_ref_get_chans(*from) != pco_ref_get_chans(*to))
      return false;

   /* The floor modifier cannot encode floor(abs(x)) or floor(-x). */
   if ((to->flr && (from->abs || from->neg)) ||
       (to->abs && from->flr))
      return false;

   /* See if the modifiers can be propagated. */
   unsigned to_src_index = to - to_instr->src;
   if (pco_ref_has_mods_set(*from)) {
      if (from->oneminus && !pco_instr_src_has_oneminus(to_instr, to_src_index))
         return false;
      if (from->clamp && !pco_instr_src_has_clamp(to_instr, to_src_index))
         return false;
      if (from->flr && !pco_instr_src_has_flr(to_instr, to_src_index))
         return false;
      if (from->abs && !pco_instr_src_has_abs(to_instr, to_src_index))
         return false;
      if (from->neg && !pco_instr_src_has_neg(to_instr, to_src_index))
         return false;
      if (from->elem && !pco_instr_src_has_elem(to_instr, to_src_index))
         return false;
   }

   /* TODO: Also need to consider whether the source can be represented in the
    * propagated instruction.
    *  Or, a legalize pass to insert movs; probably better since
    * feature/arch-agnostic.
    */

   /* The original index value may be overwritten before the use. */
   if (pco_ref_is_idx_reg(*from))
      return false;

   if (pco_ref_is_reg(*from) && pco_ref_get_reg_class(*from) == PCO_REG_CLASS_PIXOUT) {
      /* A normalized RGBA8 unpack also reads one packed word when it
       * produces four channels. Forward only to the adjacent unpack and
       * carry the pixel-read ordering check along with the operand.
       */
      const pco_shader *shader = move->parent_func->parent_shader;
      u_foreach_bit64 (mod, pco_op_info[move->op].mods) {
         if (mod != PCO_OP_MOD_OLCHK && pco_instr_mod_is_set(move, mod))
            return false;
      }
      if (shader->stage != MESA_SHADER_FRAGMENT || !shader->data.fs.native_iterated_sampling ||
          to_instr->op != PCO_OP_UNPCK || pco_next_instr(move) != to_instr ||
          move->parent_block != to_instr->parent_block ||
          !pco_instr_has_default_exec(to_instr) || pco_instr_get_atom(to_instr) ||
          pco_ref_get_bits(*from) != 32 || !pco_ref_is_scalar(*from) ||
          pco_ref_has_mods_set(*from) || pco_ref_has_mods_set(*to))
         return false;

      unsigned repeat = pco_instr_get_rpt(to_instr);
      return repeat == 1 || (repeat == 4 && pco_instr_get_pck_fmt(to_instr) == PCO_PCK_FMT_U8888 &&
                             pco_instr_get_scale(to_instr));
   }

   return true;
}

/* Constant-register lowering and copy propagation can expose equal select
 * arms after NIR has finished optimizing. This is a bitwise selection, not
 * floating-point arithmetic: keep distinct values/modifiers (including signed
 * zero and NaN payloads) distinct. Limit the rewrite to plain scalar SSA and
 * immutable constant-register values so the resulting MOV can use the existing
 * forward propagation rules without extending a mutable register read.
 */
static bool try_fold_same_arm_bcsel(pco_instr *instr)
{
   if (instr->op != PCO_OP_BCSEL || instr->num_dests != 1 ||
       instr->num_srcs != 3 || !pco_ref_is_ssa(instr->dest[0]) ||
       !pco_ref_is_scalar(instr->dest[0]) ||
       pco_ref_get_bits(instr->dest[0]) != 32 ||
       pco_ref_has_mods_set(instr->dest[0]) ||
       !pco_ref_is_scalar(instr->src[1]) ||
       pco_ref_get_bits(instr->src[1]) != 32 ||
       pco_ref_has_mods_set(instr->src[1]) ||
       !pco_refs_are_equal(instr->src[1], instr->src[2], false))
      return false;

   if (!pco_ref_is_ssa(instr->src[1]) &&
       !(pco_ref_is_reg(instr->src[1]) &&
         pco_ref_get_reg_class(instr->src[1]) == PCO_REG_CLASS_CONST))
      return false;

   u_foreach_bit64 (mod, pco_op_info[instr->op].mods) {
      if (pco_instr_mod_is_set(instr, mod))
         return false;
   }

   /* BCSEL and MOV have the same operation-modifier set. Mutating in place
    * keeps the SSA definition table valid for subsequent users in this pass.
    */
   instr->op = PCO_OP_MOV;
   instr->num_srcs = 1;
   instr->src[0] = instr->src[1];
   return true;
}

/**
 * \brief Tries to forward-propagate an instruction.
 *
 * \param[in] writes Global list of writes.
 * \param[in] instr Instruction to try and forward-propagate.
 * \return True if forward-propagation was successful.
 */
static inline bool try_fwd_prop_instr(pco_instr **writes, pco_instr *instr)
{
   bool progress = false;

   pco_foreach_instr_src_ssa (psrc, instr) {
      pco_instr *parent_instr = writes[psrc->val];

      if (!parent_instr || parent_instr->op != PCO_OP_MOV)
         continue;

      if (!can_fwd_prop_src(instr, psrc, parent_instr))
         continue;

      /* Propagate the source. */
      pco_ref repl = parent_instr->src[0];
      if (psrc->flr)
         repl = pco_ref_flr(repl);
      else if (psrc->abs)
         repl = pco_ref_abs(repl);

      repl.neg ^= psrc->neg;

      /* TODO: types? */
      *psrc = repl;

      if (pco_instr_has_olchk(parent_instr) &&
          pco_instr_get_olchk(parent_instr)) {
         assert(pco_instr_has_olchk(instr));
         pco_instr_set_olchk(instr, true);
      }

      progress = true;
   }

   progress |= try_fold_same_arm_bcsel(instr);
   return progress;
}

/**
 * \brief Instruction forward-propagation pass.
 *
 * \param[in,out] shader PCO shader.
 * \return True if any forward-propagations were performed.
 */
static inline bool pco_opt_fwd_prop(pco_shader *shader)
{
   bool progress = false;
   pco_instr **writes;

   pco_foreach_func_in_shader (func, shader) {
      writes = rzalloc_array_size(NULL, sizeof(*writes), func->next_ssa);

      pco_foreach_instr_in_func (instr, func) {
         pco_foreach_instr_dest_ssa (pdest, instr) {
            writes[pdest->val] = instr;
         }

         progress |= try_fwd_prop_instr(writes, instr);
      }

      ralloc_free(writes);
   }

   return progress;
}

/**
 * \brief Pass to propagate comp instructions referencing hw registers.
 *
 * \param[in,out] shader PCO shader.
 * \return True if any hw reg propagations were performed.
 */
static inline bool pco_opt_prop_hw_comps(pco_shader *shader)
{
   bool progress = false;
   pco_foreach_func_in_shader (func, shader) {
      pco_ref *replacements = rzalloc_array(NULL, pco_ref, func->next_ssa);
      if (!replacements)
         continue;

      pco_foreach_instr_in_func_safe (instr, func) {
         pco_foreach_instr_src_ssa (src, instr) {
            pco_ref replacement = replacements[src->val];
            if (pco_ref_is_null(replacement))
               continue;

            if (src->flr)
               replacement = pco_ref_flr(replacement);
            else if (src->abs)
               replacement = pco_ref_abs(replacement);

            replacement.neg ^= src->neg;
            *src = replacement;
            progress = true;
         }

         if (instr->op != PCO_OP_COMP)
            continue;

         pco_ref vec_src = instr->src[0];
         if (pco_ref_is_ssa(vec_src))
            continue;

         pco_ref dest = instr->dest[0];
         assert(pco_ref_is_ssa(dest));

         unsigned offset = pco_ref_get_imm(instr->src[1]);

         /* Construct a replacement scalar reference. */
         pco_ref repl = vec_src;
         repl = pco_ref_chans(repl, 1);
         repl = pco_ref_offset(repl, offset);

         replacements[dest.val] = repl;

         pco_instr_delete(instr);
      }

      ralloc_free(replacements);
   }

   return progress;
}

/* A scalar fsat is lowered to fadd.sat x, +0. Do not fold arithmetic,
 * predication, source modifiers, output writes or a change in precision.
 */
static bool is_plain_fsat(const pco_instr *instr, const pco_ref *psrc)
{
   if (instr->op != PCO_OP_FADD || instr->num_dests != 1 ||
       instr->num_srcs != 2 || psrc != &instr->src[0] ||
       !pco_instr_get_sat(instr) || !pco_ref_is_ssa(instr->dest[0]) ||
       !pco_ref_is_scalar(instr->dest[0]) ||
       pco_ref_get_bits(instr->dest[0]) != 32 ||
       pco_ref_has_mods_set(instr->dest[0]) ||
       !pco_ref_is_scalar(*psrc) || pco_ref_get_bits(*psrc) != 32 ||
       pco_ref_has_mods_set(*psrc) ||
       !pco_refs_are_equal(instr->src[1], pco_zero, true))
      return false;

   u_foreach_bit64 (mod, pco_op_info[instr->op].mods) {
      if (mod != PCO_OP_MOD_SAT && pco_instr_mod_is_set(instr, mod))
         return false;
   }

   return true;
}

/* Check every read, including repeated reads and unused component extracts.
 * Only an unmodified scalar COMP may lie between the iteration and fsat.
 * The caller has excluded control flow and phi sources, so all reads are
 * represented by the ordinary instruction source arrays scanned here.
 */
static bool collect_ditr_fsats(pco_func *func,
                              pco_ref ref,
                              bool allow_comp,
                              struct util_dynarray *fsats)
{
   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_src_ssa (psrc, instr) {
         if (psrc->val != ref.val)
            continue;

         if (!pco_refs_are_equal(*psrc, ref, true))
            return false;

         if (allow_comp && instr->op == PCO_OP_COMP &&
             instr->num_dests == 1 && instr->num_srcs == 2 &&
             psrc == &instr->src[0] &&
             pco_ref_is_imm(instr->src[1]) &&
             !pco_ref_has_mods_set(instr->src[1]) &&
             pco_ref_get_imm(instr->src[1]) < pco_ref_get_chans(ref) &&
             pco_ref_is_ssa(instr->dest[0]) &&
             pco_ref_is_scalar(instr->dest[0]) &&
             pco_ref_get_bits(instr->dest[0]) == 32 &&
             !pco_ref_has_mods_set(instr->dest[0])) {
            if (!collect_ditr_fsats(func, instr->dest[0], false, fsats))
               return false;
         } else if (is_plain_fsat(instr, psrc)) {
            util_dynarray_append(fsats, instr);
         } else {
            return false;
         }
      }
   }

   return true;
}

static bool has_simple_ssa_uses(pco_func *func)
{
   if (pco_func_first_if(func) || pco_func_first_loop(func))
      return false;

   unsigned num_blocks = 0;
   pco_foreach_block_in_func (block, func) {
      if (++num_blocks > 1)
         return false;
   }

   pco_foreach_instr_in_func (instr, func) {
      /* phi_srcs and target_cf_node share storage. */
      if (pco_op_info[instr->op].has_target_cf_node ||
          !list_is_empty(&instr->phi_srcs))
         return false;
   }

   return true;
}

/* Formats whose complete packed value occupies one 32-bit output register.
 * Do not coalesce partial packs or formats with special mask semantics.
 */
static unsigned full_word_pack_channels(enum pco_pck_fmt fmt)
{
   switch (fmt) {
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

/* A single-use pack can write pixel output at the original output MOV.
 * Sink only the pure conversion: output ordering and OLCHK remain at the
 * output write, and only SSA input reads move across intervening code.
 */
static bool pco_opt_packed_pixout(pco_shader *shader)
{
   if (!debug_get_bool_option("PCO_PACKED_PIXOUT", true) ||
       shader->stage != MESA_SHADER_FRAGMENT)
      return false;

   bool progress = false;
   pco_foreach_func_in_shader (func, shader) {
      if (!has_simple_ssa_uses(func))
         continue;

      pco_instr **writes = rzalloc_array_size(NULL, sizeof(*writes), func->next_ssa);
      unsigned *uses = rzalloc_array_size(writes, sizeof(*uses), func->next_ssa);

      pco_foreach_instr_in_func (instr, func) {
         pco_foreach_instr_dest_ssa (pdest, instr)
            writes[pdest->val] = instr;

         pco_foreach_instr_src_ssa (psrc, instr)
            uses[psrc->val] = MIN2(uses[psrc->val] + 1, 2);
      }

      pco_foreach_instr_in_func_safe (mov, func) {
         if (mov->op != PCO_OP_MOV || mov->num_dests != 1 ||
             mov->num_srcs != 1 || !pco_ref_is_reg(mov->dest[0]) ||
             pco_ref_get_reg_class(mov->dest[0]) != PCO_REG_CLASS_PIXOUT ||
             !pco_ref_is_scalar(mov->dest[0]) ||
             pco_ref_get_bits(mov->dest[0]) != 32 ||
             pco_ref_has_mods_set(mov->dest[0]) ||
             !pco_ref_is_ssa(mov->src[0]) ||
             !pco_ref_is_scalar(mov->src[0]) ||
             pco_ref_get_bits(mov->src[0]) != 32 ||
             pco_ref_has_mods_set(mov->src[0]) ||
             pco_instr_get_rpt(mov) != 1 ||
             pco_instr_mod_is_set(mov, PCO_OP_MOD_EXEC_CND) ||
             pco_instr_mod_is_set(mov, PCO_OP_MOD_ATOM) ||
             pco_instr_mod_is_set(mov, PCO_OP_MOD_END) ||
             uses[mov->src[0].val] != 1)
            continue;

         pco_instr *pck = writes[mov->src[0].val];
         if (!pck || pck->op != PCO_OP_PCK || pck->num_dests != 1 ||
             pck->num_srcs != 1 || pck->parent_block != mov->parent_block ||
             !pco_refs_are_equal(pck->dest[0], mov->src[0], true) ||
             !pco_ref_is_ssa(pck->src[0]) ||
             pco_ref_get_bits(pck->src[0]) != 32 ||
             pco_ref_has_mods_set(pck->src[0]) ||
             pco_instr_mod_is_set(pck, PCO_OP_MOD_EXEC_CND) ||
             pco_instr_mod_is_set(pck, PCO_OP_MOD_OLCHK) ||
             pco_instr_mod_is_set(pck, PCO_OP_MOD_ATOM) ||
             pco_instr_mod_is_set(pck, PCO_OP_MOD_END))
            continue;

         unsigned chans = full_word_pack_channels(pco_instr_get_pck_fmt(pck));
         if (!chans || pco_instr_get_rpt(pck) != chans ||
             pco_ref_get_chans(pck->src[0]) != chans)
            continue;

         /* Preserve PCK's repeat, format, scale and rounding. In particular,
          * the scalar MOV's repeat must not replace the pack repeat count.
          */
         pck->dest[0] = mov->dest[0];
         pco_instr_set_olchk(pck, pco_instr_get_olchk(mov));

         pco_builder b = pco_builder_create(func, pco_cursor_before_instr(mov));
         list_del(&pck->link);
         pco_builder_insert_instr(&b, pck);
         pco_instr_delete(mov);
         progress = true;
      }

      ralloc_free(writes);
   }

   return progress;
}

/* DITR saturation affects the entire destination vector. It is legal only
 * when every use of every live component requests that same saturation.
 */
static bool pco_opt_fold_ditr_sat(pco_shader *shader)
{
   if (!debug_get_bool_option("PCO_DITR_SAT_FOLD", true))
      return false;

   /* Leave explicit floating-point execution modes untouched until their
    * denormal, rounding and signed-zero requirements are validated too.
    */
   if (shader->nir && shader->nir->info.float_controls_execution_mode)
      return false;

   bool progress = false;
   pco_foreach_func_in_shader (func, shader) {
      if (!has_simple_ssa_uses(func))
         continue;

      pco_foreach_instr_in_func (itr, func) {
         if ((itr->op != PCO_OP_DITR && itr->op != PCO_OP_DITRP) ||
             itr->num_dests != 1 || !pco_ref_is_ssa(itr->dest[0]) ||
             pco_ref_get_bits(itr->dest[0]) != 32 ||
             pco_ref_has_mods_set(itr->dest[0]) ||
             pco_instr_get_f16(itr) || pco_instr_get_sat(itr) ||
             pco_instr_mod_is_set(itr, PCO_OP_MOD_EXEC_CND))
            continue;

         struct util_dynarray fsats;
         util_dynarray_init(&fsats, NULL);
         bool can_fold = collect_ditr_fsats(func, itr->dest[0], true, &fsats);
         if (can_fold && util_dynarray_num_elements(&fsats, pco_instr *)) {
            pco_instr_set_sat(itr, true);
            util_dynarray_foreach (&fsats, pco_instr *, pfsat) {
               pco_instr *fsat = *pfsat;
               pco_builder b =
                  pco_builder_create(func, pco_cursor_before_instr(fsat));
               pco_mov(&b, fsat->dest[0], fsat->src[0]);
               pco_instr_delete(fsat);
            }
            progress = true;
         }
         util_dynarray_fini(&fsats);
      }
   }

   return progress;
}

/* Rebuilding consecutive components of a single SSA vector only creates a
 * view of that vector. Express that view as a subvector COMP, which RA already
 * supports, instead of requiring it to materialize a second vector with MOVs.
 */
static bool pco_opt_contiguous_comp_vecs(pco_shader *shader)
{
   if (!debug_get_bool_option("PCO_CONTIGUOUS_COMP_VECS", true))
      return false;

   bool progress = false;
   pco_foreach_func_in_shader (func, shader) {
      if (!has_simple_ssa_uses(func))
         continue;

      pco_instr **writes = rzalloc_array_size(NULL, sizeof(*writes), func->next_ssa);
      pco_foreach_instr_in_func_safe (vec, func) {
         pco_foreach_instr_dest_ssa (pdest, vec)
            writes[pdest->val] = vec;

         if (vec->op != PCO_OP_VEC || vec->num_dests != 1 ||
             vec->num_srcs < 2 || !pco_ref_is_ssa(vec->dest[0]) ||
             pco_ref_get_bits(vec->dest[0]) != 32 ||
             pco_ref_get_chans(vec->dest[0]) != vec->num_srcs ||
             pco_ref_has_mods_set(vec->dest[0]) ||
             pco_instr_mod_is_set(vec, PCO_OP_MOD_EXEC_CND))
            continue;

         pco_ref origin = pco_ref_null();
         unsigned first = 0;
         bool contiguous = true;
         for (unsigned s = 0; s < vec->num_srcs; ++s) {
            pco_ref src = vec->src[s];
            if (!pco_ref_is_ssa(src) || !pco_ref_is_scalar(src) ||
                pco_ref_get_bits(src) != 32 || pco_ref_has_mods_set(src)) {
               contiguous = false;
               break;
            }

            pco_instr *comp = writes[src.val];
            if (!comp || comp->op != PCO_OP_COMP ||
                comp->num_dests != 1 || comp->num_srcs != 2 ||
                !pco_refs_are_equal(comp->dest[0], src, true) ||
                !pco_ref_is_ssa(comp->src[0]) ||
                pco_ref_get_bits(comp->src[0]) != 32 ||
                pco_ref_has_mods_set(comp->src[0]) ||
                !pco_ref_is_imm(comp->src[1]) ||
                pco_ref_has_mods_set(comp->src[1]) ||
                pco_ref_get_imm(comp->src[1]) >=
                   pco_ref_get_chans(comp->src[0])) {
               contiguous = false;
               break;
            }

            unsigned offset = pco_ref_get_imm(comp->src[1]);
            if (!s) {
               origin = comp->src[0];
               first = offset;
            } else if (!pco_refs_are_equal(origin, comp->src[0], true) ||
                       offset != first + s) {
               contiguous = false;
               break;
            }
         }

         if (!contiguous ||
             first + vec->num_srcs > pco_ref_get_chans(origin))
            continue;

         pco_builder b = pco_builder_create(func, pco_cursor_before_instr(vec));
         pco_instr *comp =
            pco_comp(&b, vec->dest[0], origin, pco_ref_val16(first));
         writes[vec->dest[0].val] = comp;
         pco_instr_delete(vec);
         progress = true;
      }
      ralloc_free(writes);
   }

   return progress;
}

/* A BCMP materializes exactly 0 or 0xffffffff. When its sole use selects one
 * all-zero arm (or ANDs that mask with arbitrary bits), retain the original
 * comparison in the final group's TST and choose FT2=zero versus FTE. No
 * predicate inversion, numeric min/max rewrite, or cross-group FTT is used.
 */
struct compare_zero_info {
   pco_instr *def;
   unsigned uses, epoch, position;
};

static bool shader_writes_shared_regs(pco_shader *shader);

static bool compare_zero_value(pco_ref ref, bool allow_mods)
{
   if (!pco_ref_is_scalar(ref) || pco_ref_get_bits(ref) != 32 ||
       ref.oneminus || ref.clamp || ref.flr || ref.elem ||
       (!allow_mods && pco_ref_has_mods_set(ref)))
      return false;
   return pco_ref_is_ssa(ref) ||
          (pco_ref_is_reg(ref) &&
           (pco_ref_get_reg_class(ref) == PCO_REG_CLASS_CONST ||
            pco_ref_get_reg_class(ref) == PCO_REG_CLASS_SHARED));
}

static bool compare_zero_plain_dest(pco_instr *instr)
{
   return instr->num_dests == 1 && pco_ref_is_ssa(instr->dest[0]) &&
          compare_zero_value(instr->dest[0], false);
}

static bool compare_zero_default_mods(pco_instr *instr, uint64_t allowed)
{
   u_foreach_bit64 (mod, pco_op_info[instr->op].mods) {
      if (!(allowed & (UINT64_C(1) << mod)) && pco_instr_mod_is_set(instr, mod))
         return false;
   }
   return true;
}

static bool compare_zero_bcmp(pco_instr *instr)
{
   if (instr->op != PCO_OP_BCMP || instr->num_srcs != 2 ||
       !compare_zero_plain_dest(instr) ||
       !compare_zero_default_mods(instr, (UINT64_C(1) << PCO_OP_MOD_TST_OP_MAIN) |
                                          (UINT64_C(1) << PCO_OP_MOD_TST_TYPE_MAIN)))
      return false;
   enum pco_tst_type_main type = pco_instr_get_tst_type_main(instr);
   if (type != PCO_TST_TYPE_MAIN_F32 && type != PCO_TST_TYPE_MAIN_U32 &&
       type != PCO_TST_TYPE_MAIN_S32)
      return false;
   switch (pco_instr_get_tst_op_main(instr)) {
   case PCO_TST_OP_MAIN_EQUAL:
   case PCO_TST_OP_MAIN_GREATER:
   case PCO_TST_OP_MAIN_GEQUAL:
   case PCO_TST_OP_MAIN_NOTEQUAL:
   case PCO_TST_OP_MAIN_LESS:
   case PCO_TST_OP_MAIN_LEQUAL:
      break;
   default:
      return false;
   }
   return compare_zero_value(instr->src[0], true) &&
          compare_zero_value(instr->src[1], true);
}

/* A compare can be delayed only across these explicitly pure SSA operations.
 * Any fixed destination, async/derivative/control instruction, FT reference,
 * non-default execution mask, or other operation starts a new epoch.
 */
static bool compare_zero_motion_instr(pco_instr *instr)
{
   if (!compare_zero_plain_dest(instr))
      return false;
   if (instr->op == PCO_OP_BCMP)
      return compare_zero_bcmp(instr);
   uint64_t allowed = 0;
   unsigned sources;
   switch (instr->op) {
   case PCO_OP_BCSEL: sources = 3; break;
   case PCO_OP_MIN:
   case PCO_OP_MAX:
      sources = 2;
      allowed = BITFIELD64_BIT(PCO_OP_MOD_TST_TYPE_MAIN);
      break;
   case PCO_OP_SCMP:
      if (!instr->parent_func->parent_shader->data.common.native_texture_fetch)
         return false;
      sources = 2;
      allowed = UINT64_C(1) << PCO_OP_MOD_TST_OP_MAIN;
      break;
   case PCO_OP_FADD:
   case PCO_OP_FMUL:
      sources = 2;
      allowed = UINT64_C(1) << PCO_OP_MOD_SAT;
      break;
   case PCO_OP_FMAD:
      if (pco_instr_get_lp(instr))
         return false;
      sources = 3;
      allowed = UINT64_C(1) << PCO_OP_MOD_SAT;
      break;
   case PCO_OP_LOGICAL:
      sources = 4;
      allowed = UINT64_C(1) << PCO_OP_MOD_LOGIOP;
      break;
   default:
      return false;
   }
   if (instr->num_srcs != sources || !compare_zero_default_mods(instr, allowed))
      return false;
   for (unsigned s = 0; s < sources; ++s) {
      if (instr->op == PCO_OP_LOGICAL && (s == 0 || s == 2)) {
         if (!pco_ref_is_null(instr->src[s]) || pco_ref_has_mods_set(instr->src[s]))
            return false;
      } else if (!compare_zero_value(instr->src[s], false)) {
         return false;
      }
   }
   return true;
}

/* Require a route that needs no extra legalization copy. SSA becomes TEMP;
 * the arbitrary other arm is the restricted S1/FTE port, not a fourth latch.
 */
static bool compare_zero_route(pco_ref ref, enum pco_io slot)
{
   if (pco_ref_is_ssa(ref)) {
      ref.type = PCO_REF_TYPE_REG;
      ref.reg_class = PCO_REG_CLASS_TEMP;
      ref.val = 0;
   }
   return ref_src_map_valid(ref, slot, NULL);
}

static bool compare_zero_preserve_alu_select(pco_instr *select, pco_ref other)
{
   pco_instr *previous = pco_prev_instr(select);
   if (!previous || previous->parent_block != select->parent_block ||
       previous->num_dests != 1 ||
       !pco_refs_are_equal(previous->dest[0], other, true))
      return false;
   return previous->op == PCO_OP_FADD || previous->op == PCO_OP_FMUL ||
          previous->op == PCO_OP_FMAD;
}

/* Test the original comparison mask and exchange the two values. XNOR with
 * zero complements all bits. This is logical negation only for full masks
 * (BCMP yields exactly zero or all ones). Keep the comparison and its
 * unordered FP behavior intact. Only the unused bitwise operation goes away.
 */
static bool bypass_complemented_compare(pco_instr *select, struct compare_zero_info *info)
{
   pco_ref inverted = select->src[0];
   if (!pco_ref_is_ssa(inverted) || !compare_zero_value(inverted, false) || info[inverted.val].uses != 1)
      return false;
   pco_instr *invert = info[inverted.val].def;
   if (!invert || invert->op != PCO_OP_LOGICAL || !compare_zero_motion_instr(invert) ||
       pco_instr_get_logiop(invert) != PCO_LOGIOP_XNOR)
      return false;

   pco_ref mask = invert->src[1];
   if (pco_refs_are_equal(mask, pco_zero, true))
      mask = invert->src[3];
   else if (!pco_refs_are_equal(invert->src[3], pco_zero, true))
      return false;
   if (!pco_ref_is_ssa(mask) || !compare_zero_value(mask, false) ||
       !info[mask.val].def || !compare_zero_bcmp(info[mask.val].def))
      return false;

   select->src[0] = mask;
   SWAP(select->src[1], select->src[2]);
   /* The single use in invert moves to select, preserving the mask's census. */
   info[inverted.val].def = NULL;
   info[inverted.val].uses = 0;
   pco_instr_delete(invert);
   return true;
}

/* One F32 TST can feed both destinations of MOVC. Use the same predicate
 * for both words, including unordered inputs. The second port simply swaps
 * +0.0 and +1.0. Only cross unconditional, side-effect-free SSA operations.
 */
static bool pair_complementary_scmp(pco_instr *inverse, struct compare_zero_info *info)
{
   if (inverse->op != PCO_OP_BCMP_ZSEL_TRUE ||
       pco_instr_get_tst_type_main(inverse) != PCO_TST_TYPE_MAIN_F32 ||
       !pco_refs_are_equal(inverse->src[2], pco_fone, true))
      return false;

   enum pco_tst_op_main test = pco_instr_get_tst_op_main(inverse);
   for (unsigned direction = 0; direction < 2; ++direction) {
      pco_instr *other = inverse;
      for (unsigned distance = 0; distance < 16; ++distance) {
         other = direction ? pco_next_instr(other) : pco_prev_instr(other);
         if (!other || other->parent_block != inverse->parent_block)
            break;
         /* These combined comparisons were only just built from the checked
          * scalar operations. Neither has an implicit predicate destination.
          */
         if (other->op == PCO_OP_SCMP_COMPLEMENTS ||
             other->op == PCO_OP_BCMP_ZSEL_TRUE || other->op == PCO_OP_BCMP_ZSEL_FALSE)
            continue;
         if (!compare_zero_motion_instr(other))
            break;
         if (other->op != PCO_OP_SCMP || pco_instr_get_tst_op_main(other) != test ||
             !pco_refs_are_equal(other->src[0], inverse->src[0], true) ||
             !pco_refs_are_equal(other->src[1], inverse->src[1], true))
            continue;

         pco_builder b = pco_builder_create(inverse->parent_func,
                            pco_cursor_before_instr(direction ? inverse : other));
         pco_instr *pair = pco_scmp_complements(&b, other->dest[0], inverse->dest[0],
                                                other->src[0], other->src[1],
                                                .tst_op_main = test);
         info[other->dest[0].val].def = pair;
         info[inverse->dest[0].val].def = pair;
         pco_instr_delete(other);
         pco_instr_delete(inverse);
         return true;
      }
   }
   return false;
}

static bool is_positive_float_boolean(pco_ref value, struct compare_zero_info *info)
{
   if (pco_refs_are_equal(value, pco_fone, true) ||
       pco_refs_are_equal(value, pco_zero, true))
      return true;
   if (!pco_ref_is_ssa(value))
      return false;
   pco_instr *def = info[value.val].def;
   return def && (def->op == PCO_OP_SCMP_COMPLEMENTS ||
                  (def->op == PCO_OP_SCMP && compare_zero_motion_instr(def)));
}

static bool pair_scalar_extrema(pco_instr *first, struct compare_zero_info *info)
{
   if (!compare_zero_motion_instr(first))
      return false;
   enum pco_tst_type_main type = pco_instr_get_tst_type_main(first);
   if (type != PCO_TST_TYPE_MAIN_F32 && type != PCO_TST_TYPE_MAIN_S32 &&
       type != PCO_TST_TYPE_MAIN_U32)
      return false;

   /* min(a,b) and max(b,a) both test a < b, including on unordered
    * inputs. Same-order floats choose b for BOTH results on a tie or NaN.
    * Only swap that fallback when equal values must have identical bits
    * and unordered comparisons are impossible.
    */
   bool same_order_safe = type != PCO_TST_TYPE_MAIN_F32 ||
      (is_positive_float_boolean(first->src[0], info) &&
       is_positive_float_boolean(first->src[1], info));
   pco_instr *next = first;
   for (unsigned distance = 0; distance < 16; ++distance) {
      next = pco_next_instr(next);
      if (!next || next->parent_block != first->parent_block)
         break;
      if (next->op == PCO_OP_MINMAX || next->op == PCO_OP_SCMP_COMPLEMENTS)
         continue;
      if (!compare_zero_motion_instr(next))
         break;
      if (next->op != (first->op == PCO_OP_MIN ? PCO_OP_MAX : PCO_OP_MIN) ||
          pco_instr_get_tst_type_main(next) != type)
         continue;

      bool reversed = pco_refs_are_equal(first->src[0], next->src[1], true) &&
                      pco_refs_are_equal(first->src[1], next->src[0], true);
      bool same = pco_refs_are_equal(first->src[0], next->src[0], true) &&
                  pco_refs_are_equal(first->src[1], next->src[1], true);
      if (!reversed && !(same_order_safe && same))
         continue;

      pco_instr *lo = first->op == PCO_OP_MIN ? first : next;
      pco_instr *hi = first->op == PCO_OP_MAX ? first : next;
      pco_builder b = pco_builder_create(first->parent_func, pco_cursor_before_instr(first));
      pco_instr *pair = pco_minmax(&b, lo->dest[0], hi->dest[0], lo->src[0], lo->src[1],
                                   .tst_type_main = type);
      info[lo->dest[0].val].def = pair;
      info[hi->dest[0].val].def = pair;
      pco_instr_delete(first);
      pco_instr_delete(next);
      return true;
   }
   return false;
}

static bool fold_compare_zero_select_in_block(pco_block *block, bool include_and)
{
   pco_func *func = block->parent_func;
   pco_shader *shader = func->parent_shader;
   if (shader->is_internal || shader->stage != MESA_SHADER_FRAGMENT ||
       shader->data.common.spilled_temps ||
       (shader->nir && shader->nir->info.float_controls_execution_mode) ||
       !list_is_singular(&shader->funcs) ||
       func->type != PCO_FUNC_TYPE_ENTRYPOINT || func->num_params ||
       !list_is_singular(&func->body) ||
       pco_cf_node_head(&func->body) != &block->cf_node ||
       !has_simple_ssa_uses(func) || shader_writes_shared_regs(shader))
      return false;

   struct compare_zero_info *info =
      rzalloc_array(NULL, struct compare_zero_info, func->next_ssa);
   if (!info)
      return false;
   unsigned epoch = 0, position = 0;
   bool progress = false;
   /* One linear census; source use counts include every source slot. Reject
    * malformed IDs/duplicate definitions before any instruction is changed.
    */
   pco_foreach_instr_in_block (instr, block) {
      if (epoch == UINT_MAX || position == UINT_MAX)
         goto done;
      ++position;
      if (!compare_zero_motion_instr(instr))
         ++epoch;
      pco_foreach_instr_dest_ssa (dest, instr) {
         if (dest->val >= func->next_ssa || info[dest->val].def)
            goto done;
         info[dest->val].def = instr;
         info[dest->val].epoch = epoch;
         info[dest->val].position = position;
      }
      pco_foreach_instr_src_ssa (src, instr) {
         if (src->val >= func->next_ssa)
            goto done;
         info[src->val].uses = MIN2(info[src->val].uses + 1, 2);
      }
   }

   pco_foreach_instr_in_block (user, block) {
      if (!compare_zero_motion_instr(user))
         continue;
      pco_ref mask = pco_ref_null(), other = pco_ref_null();
      bool zero_true = false;
      if (user->op == PCO_OP_BCSEL) {
         if (shader->data.common.native_texture_fetch)
            progress |= bypass_complemented_compare(user, info);
         bool a = pco_refs_are_equal(user->src[1], pco_zero, true);
         bool b = pco_refs_are_equal(user->src[2], pco_zero, true);
         if (a == b)
            continue;
         mask = user->src[0];
         other = user->src[a ? 2 : 1];
         zero_true = a;
         if (compare_zero_preserve_alu_select(user, other))
            continue;
      } else if (include_and && user->op == PCO_OP_LOGICAL &&
                 pco_instr_get_logiop(user) == PCO_LOGIOP_AND) {
         /* Prefer the later operand's producer when both are masks. A SCMP
          * float 0/1 is never a full-bit mask and is deliberately excluded.
          */
         for (unsigned k = 0; k < 2; ++k) {
            unsigned s = k ? 1 : 3;
            pco_ref candidate = user->src[s];
            if (!pco_ref_is_ssa(candidate) || info[candidate.val].uses != 1 ||
                !info[candidate.val].def || !compare_zero_bcmp(info[candidate.val].def))
               continue;
            mask = candidate;
            other = user->src[4 - s];
            break;
         }
      } else {
         continue;
      }
      if (!pco_ref_is_ssa(mask) || !compare_zero_value(mask, false) ||
          !compare_zero_value(other, false) || info[mask.val].uses != 1)
         continue;
      pco_instr *cmp = info[mask.val].def;
      struct compare_zero_info *input = &info[mask.val];
      struct compare_zero_info *output = &info[user->dest[0].val];
      if (!cmp || !compare_zero_bcmp(cmp) || cmp->parent_block != block ||
          !pco_refs_are_equal(cmp->dest[0], mask, true) ||
          input->epoch != output->epoch || input->position >= output->position ||
          !compare_zero_route(cmp->src[0], PCO_IO_S0) ||
          !compare_zero_route(cmp->src[1], PCO_IO_S3) ||
          !compare_zero_route(other, PCO_IO_S1))
         continue;

      /* No allocation or SSA renumbering in the rewrite. BCSEL has three
       * source slots and LOGICAL has four, enough for the three live values.
       * The new op and BCMP have exactly the same modifier layout.
       */
      pco_ref left = cmp->src[0], right = cmp->src[1];
      user->op = zero_true ? PCO_OP_BCMP_ZSEL_TRUE : PCO_OP_BCMP_ZSEL_FALSE;
      user->num_srcs = 3;
      user->src[0] = left;
      user->src[1] = right;
      user->src[2] = other;
      memcpy(user->mod, cmp->mod, sizeof(user->mod));
      input->def = NULL;
      input->uses = 0;
      pco_instr_delete(cmp);
      progress = true;
   }
   if (shader->data.common.native_texture_fetch) {
      for (unsigned id = 0; id < func->next_ssa; id++) {
         if (info[id].def && info[id].def->op == PCO_OP_BCMP_ZSEL_TRUE)
            progress |= pair_complementary_scmp(info[id].def, info);
      }
      for (unsigned id = 0; id < func->next_ssa; id++) {
         pco_instr *def = info[id].def;
         if (def && (def->op == PCO_OP_MIN || def->op == PCO_OP_MAX))
            progress |= pair_scalar_extrema(def, info);
      }
   }
done:
   ralloc_free(info);
   return progress;
}

static bool pco_opt_fold_compare_zero_selects(pco_shader *shader)
{
   bool progress = false;
   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_block_in_func (block, func)
         progress |= fold_compare_zero_select_in_block(block, true);
   }
   return progress;
}

/**
 * \brief Performs shader optimizations.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_opt(pco_shader *shader)
{
   bool progress = false;
   struct pco_opt_ctx ctx = { .mem_ctx = ralloc_context(NULL) };

   PCO_PASS(progress, shader, pco_opt_prep_mods, &ctx);
   PCO_PASS(progress, shader, pco_opt_back_prop);
   PCO_PASS(progress, shader, pco_opt_fwd_prop);

   bool sat_progress = false;
   PCO_PASS(sat_progress, shader, pco_opt_fold_ditr_sat);
   if (sat_progress) {
      progress = true;
      PCO_PASS(progress, shader, pco_opt_fwd_prop);
   }

   PCO_PASS(progress, shader, pco_opt_contiguous_comp_vecs);

   /* TODO: Track whether there are any comp instructions referencing hw
    * registers resulting from the previous passes, and only run
    * pco_opt_prop_hw_comps if this is the case.
    */

   PCO_PASS(progress, shader, pco_opt_prop_hw_comps);

   PCO_PASS(progress, shader, pco_opt_lower_mods, &ctx);
   PCO_PASS(progress, shader, pco_opt_packed_pixout);
   PCO_PASS(progress, shader, pco_opt_fold_compare_zero_selects);
   ralloc_free(ctx.mem_ctx);
   return progress;
}

/**
 * \brief Checks whether an instruction has side-effects.
 *
 * \param[in] instr Instruction to check.
 * \return True if the instruction has side-effects.
 */
static inline bool instr_has_side_effects(pco_instr *instr)
{
   /* Atomic instructions. */
   if (pco_instr_has_atom(instr) && pco_instr_get_atom(instr))
      return true;

   switch (instr->op) {
   case PCO_OP_ATOMIC:
   case PCO_OP_FDSX:
   case PCO_OP_FDSY:

   /* TODO: we don't really want to mark this as having side-effects, but
    * idfwdf does smp without using the results.
    */
   case PCO_OP_SMP:

   case PCO_OP_IADD32_ATOMIC:
   case PCO_OP_XCHG_ATOMIC:
   case PCO_OP_CMPXCHG_ATOMIC:
   case PCO_OP_MIN_ATOMIC:
   case PCO_OP_MAX_ATOMIC:
   case PCO_OP_LOGICAL_ATOMIC:

   case PCO_OP_OP_ATOMIC_OFFSET:

      return true;

   default:
      break;
   }

   /* TODO:
    * - gradient
    * - conditional
    * - sample writes (+ set the destination pointer to point to the write data)
    * - others
    */
   return false;
}

/**
 * \brief Performs DCE.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_dce(pco_shader *shader)
{
   bool progress = false;
   BITSET_WORD *ssa_used;
   BITSET_WORD *vreg_used;

   pco_foreach_func_in_shader (func, shader) {
      ssa_used = rzalloc_array_size(NULL,
                                    sizeof(*ssa_used),
                                    BITSET_WORDS(func->next_ssa));

      vreg_used = rzalloc_array_size(NULL,
                                     sizeof(*vreg_used),
                                     BITSET_WORDS(func->next_vreg));

      /* Collect used SSA/vreg sources. */
      pco_foreach_instr_in_func (instr, func) {
         pco_foreach_instr_src_vreg_ssa (psrc, instr) {
            if (pco_ref_is_ssa(*psrc))
               BITSET_SET(ssa_used, psrc->val);
            else
               BITSET_SET(vreg_used, psrc->val);
         }
      }

      pco_foreach_vreg_ssa_if_in_func (pif, func) {
         if (pco_ref_is_ssa(pif->cond))
            BITSET_SET(ssa_used, pif->cond.val);
         else
            BITSET_SET(vreg_used, pif->cond.val);
      }

      /* Remove instructions with unused SSA/vreg destinations (if they also
       * have no side-effects).
       */
      pco_foreach_instr_in_func_safe (instr, func) {
         bool has_dce_dests = false;
         bool dests_used = false;

         pco_foreach_instr_dest_vreg_ssa (pdest, instr) {
            has_dce_dests = true;
            if (pco_ref_is_ssa(*pdest))
               dests_used |= BITSET_TEST(ssa_used, pdest->val);
            else
               dests_used |= BITSET_TEST(vreg_used, pdest->val);
         }

         if (has_dce_dests && !dests_used && !instr_has_side_effects(instr)) {
            pco_instr_delete(instr);
            progress = true;
         }
      }

      ralloc_free(vreg_used);
      ralloc_free(ssa_used);
   }

   return progress;
}

static inline bool only_uncollated_elems(pco_instr *vec)
{
   pco_foreach_instr_src (psrc, vec) {
      if (pco_ref_get_chans(*psrc) > 1)
         return false;
   }

   return true;
}

/**
 * \brief Shrinks vectors with unused components.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_shrink_vecs(pco_shader *shader)
{
   bool progress = false;
   const bool shrink_collated =
      debug_get_bool_option("PCO_SHRINK_COLLATED_VECS", true);

   pco_foreach_func_in_shader (func, shader) {
      unsigned *used_chans = rzalloc_array(NULL, unsigned, func->next_ssa);
      unsigned *shrunk_chans = rzalloc_array(NULL, unsigned, func->next_ssa);
      if (!used_chans || !shrunk_chans) {
         ralloc_free(used_chans);
         ralloc_free(shrunk_chans);
         continue;
      }

      /* Collect uses before changing any vector so earlier producers still
       * account for the original operands of later vectors.
       */
      pco_foreach_instr_in_func (instr, func) {
         pco_foreach_instr_src_ssa (src, instr) {
            unsigned count = pco_ref_get_chans(*src);
            if (instr->op == PCO_OP_COMP)
               count = pco_ref_get_imm(instr->src[1]) +
                       pco_ref_get_chans(instr->dest[0]);

            used_chans[src->val] = MAX2(used_chans[src->val], count);
         }
      }

      pco_foreach_instr_in_func (vec, func) {
         if (vec->op != PCO_OP_VEC)
            continue;

         if (!shrink_collated && !only_uncollated_elems(vec))
            continue;

         pco_ref *pdest = &vec->dest[0];
         unsigned chans_used = MAX2(used_chans[pdest->val], 1);
         unsigned chans = pco_ref_get_chans(*pdest);
         assert(chans_used <= chans);

         /* Whole vec used, skip. */
         if (chans_used == chans)
            continue;

         /* Keep complete source vectors covering the used prefix. Shrinking
          * an individual source could make RA coalesce its full producer into
          * a smaller destination, so only drop whole trailing sources.
          */
         unsigned num_srcs = 0;
         unsigned kept_chans = 0;
         while (kept_chans < chans_used) {
            assert(num_srcs < vec->num_srcs);
            kept_chans += pco_ref_get_chans(vec->src[num_srcs++]);
         }

         if (kept_chans == chans)
            continue;

         /* Update the vec. */
         vec->num_srcs = num_srcs;
         *pdest = pco_ref_chans(*pdest, kept_chans);
         shrunk_chans[pdest->val] = kept_chans;
         progress = true;
      }

      /* COMP reads only its result range but may still carry the old source
       * vector width in its reference.
       */
      pco_foreach_instr_in_func (instr, func) {
         if (instr->op != PCO_OP_COMP || !pco_ref_is_ssa(instr->src[0]))
            continue;

         pco_ref *src = &instr->src[0];
         unsigned count = shrunk_chans[src->val];
         if (count && count < pco_ref_get_chans(*src))
            *src = pco_ref_chans(*src, count);
      }

      ralloc_free(shrunk_chans);
      ralloc_free(used_chans);
   }

   return progress;
}

/* SHARED is read/write, including indexed preamble and DMA destinations.
 * Only treat it as immutable when no instruction in the entire shader can
 * write that register bank. This also excludes writes by another instance
 * executing the same shader, not just writes between a VEC and its COMP.
 */
static bool shader_writes_shared_regs(pco_shader *shader)
{
   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_instr_in_func (instr, func) {
         pco_foreach_instr_dest (pdest, instr) {
            if ((pco_ref_is_reg(*pdest) || pco_ref_is_idx_reg(*pdest)) &&
                pco_ref_get_reg_class(*pdest) == PCO_REG_CLASS_SHARED)
               return true;
         }
      }
   }

   return false;
}

static bool vec_has_immutable_scalar_sources(pco_instr *vec,
                                             bool shared_read_only)
{
   pco_foreach_instr_src (psrc, vec) {
      if (!pco_ref_is_scalar(*psrc) || pco_ref_get_bits(*psrc) != 32 ||
          pco_ref_has_mods_set(*psrc))
         return false;

      if (pco_ref_is_ssa(*psrc))
         continue;

      /* Do not move reads of temporary, vertex-input, coefficient, special
       * or indexed registers from VEC construction to the later extraction.
       */
      if (!pco_ref_is_reg(*psrc))
         return false;

      enum pco_reg_class reg_class = pco_ref_get_reg_class(*psrc);
      if (reg_class != PCO_REG_CLASS_CONST &&
          !(reg_class == PCO_REG_CLASS_SHARED && shared_read_only))
         return false;
   }

   return true;
}

bool pco_opt_comp_only_vecs(pco_shader *shader)
{
   bool progress = false;
   const bool relaxed = debug_get_bool_option("PCO_RELAXED_COMP_VECS", true);
   const bool shared_read_only = !shader_writes_shared_regs(shader);

   pco_foreach_func_in_shader (func, shader) {
      /* Reject untracked phi/control-flow uses, even if the instruction
       * source arrays would otherwise appear to contain only COMPs.
       */
      if (!has_simple_ssa_uses(func))
         continue;

      pco_foreach_instr_in_func (vec, func) {
         if (vec->op != PCO_OP_VEC || vec->num_dests != 1 ||
             !pco_ref_is_ssa(vec->dest[0]) ||
             pco_ref_get_bits(vec->dest[0]) != 32 ||
             pco_ref_get_chans(vec->dest[0]) != vec->num_srcs ||
             pco_ref_has_mods_set(vec->dest[0]) ||
             pco_instr_mod_is_set(vec, PCO_OP_MOD_EXEC_CND))
            continue;

         /* The replacement must read the value captured by the VEC. Scalar
          * SSA values and proven immutable hardware sources preserve this
          * snapshot even when COMP reads only a subset or repeats an offset.
          */
         if (!vec_has_immutable_scalar_sources(vec, shared_read_only))
            continue;

         bool used_by_noncomps = false;
         pco_ref dest = vec->dest[0];

         struct util_dynarray comps = UTIL_DYNARRAY_INIT;

         pco_foreach_instr_in_func (instr, func) {
            pco_foreach_instr_src_ssa (psrc, instr) {
               if (psrc->val != dest.val)
                  continue;

               /* Validate every actual use, not just the number of COMP
                * instructions. Whole-vector, modified and subvector uses
                * must keep the original construction.
                */
               if (instr->op != PCO_OP_COMP || instr->num_dests != 1 ||
                   instr->num_srcs != 2 || psrc != &instr->src[0] ||
                   !pco_refs_are_equal(*psrc, dest, true) ||
                   !pco_ref_is_ssa(instr->dest[0]) ||
                   !pco_ref_is_scalar(instr->dest[0]) ||
                   pco_ref_get_bits(instr->dest[0]) != 32 ||
                   pco_ref_has_mods_set(instr->dest[0]) ||
                   !pco_ref_is_imm(instr->src[1]) ||
                   pco_ref_has_mods_set(instr->src[1]) ||
                   pco_ref_get_imm(instr->src[1]) >= vec->num_srcs) {
                  used_by_noncomps = true;
                  break;
               }

               util_dynarray_append(&comps, instr);
            }

            if (used_by_noncomps)
               break;
         }

         if (used_by_noncomps) {
            util_dynarray_fini(&comps);
            continue;
         }

         unsigned num_comps = util_dynarray_num_elements(&comps, pco_instr *);
         if (!num_comps || (!relaxed && vec->num_srcs != num_comps)) {
            util_dynarray_fini(&comps);
            continue;
         }

         util_dynarray_foreach (&comps, pco_instr *, _comp) {
            pco_instr *comp = *_comp;
            pco_ref dest = comp->dest[0];
            assert(pco_ref_is_ssa(dest));

            unsigned offset = pco_ref_get_imm(comp->src[1]);
            assert(offset < vec->num_srcs);

            pco_builder b =
               pco_builder_create(func, pco_cursor_before_instr(comp));
            pco_mov(&b, comp->dest[0], vec->src[offset]);

            pco_instr_delete(comp);
         }

         util_dynarray_fini(&comps);
         progress = true;
      }
   }

   return progress;
}
