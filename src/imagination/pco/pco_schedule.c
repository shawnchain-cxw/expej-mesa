/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/*
 * Copyright (c) 2026 Shawn Chain (Expej modifications)
 */

/**
 * \file pco_schedule.c
 *
 * \brief PCO instruction scheduling pass.
 */

#include "pco.h"
#include "pco_builder.h"
#include "pco_internal.h"
#include "pco_map.h"
#include "util/ralloc.h"
#include "util/macros.h"
#include "util/u_debug.h"
#include <stdlib.h>
#include <string.h>

#include <stdbool.h>
#include <limits.h>
#include <stdio.h>

/* Direct immutable inputs are safe only because every instruction in the
 * window has an SSA destination. Indexed, special and mutable banks stop it.
 */
static bool vertex_output_source(pco_ref ref, unsigned next_ssa)
{
   if (pco_ref_is_ssa(ref))
      return ref.val < next_ssa;
   if (pco_ref_is_imm(ref))
      return true;
   if (!pco_ref_is_reg(ref))
      return false;

   enum pco_reg_class cls = pco_ref_get_reg_class(ref);
   return cls == PCO_REG_CLASS_CONST || cls == PCO_REG_CLASS_SHARED ||
          cls == PCO_REG_CLASS_VTXIN;
}

static bool vertex_output_preparation(pco_instr *instr)
{
   return instr->op == PCO_OP_VEC || instr->op == PCO_OP_COMP ||
          instr->op == PCO_OP_MOV || instr->op == PCO_OP_MBYP ||
          instr->op == PCO_OP_MOVI32;
}

/* A deliberately small, side-effect-free SSA window. No operation, source
 * modifier, floating-point control or rounding point is changed by scheduling.
 */
static bool vertex_output_window(pco_instr *instr, unsigned next_ssa)
{
   if (!pco_instr_has_default_exec(instr) ||
       (pco_instr_has_olchk(instr) && pco_instr_get_olchk(instr)) ||
       (pco_instr_has_atom(instr) && pco_instr_get_atom(instr)) ||
       (pco_instr_has_end(instr) && pco_instr_get_end(instr)) ||
       (pco_instr_has_rpt(instr) && pco_instr_get_rpt(instr) != 1) ||
       instr->num_dests != 1)
      return false;

   pco_ref dest = instr->dest[0];
   if (!pco_ref_is_ssa(dest) || dest.val >= next_ssa ||
       pco_ref_get_bits(dest) != 32 || pco_ref_has_mods_set(dest))
      return false;

   unsigned srcs;
   switch (instr->op) {
   case PCO_OP_FADD:
   case PCO_OP_FMUL:
      srcs = 2;
      break;
   case PCO_OP_FMAD:
      if (pco_instr_get_lp(instr))
         return false;
      srcs = 3;
      break;
   case PCO_OP_MOV:
   case PCO_OP_MBYP:
   case PCO_OP_MOVI32:
      srcs = 1;
      break;
   case PCO_OP_VEC:
      if (!instr->num_srcs || instr->num_srcs > 16 ||
          pco_ref_get_chans(dest) != instr->num_srcs)
         return false;
      srcs = instr->num_srcs;
      break;
   case PCO_OP_COMP:
      if (instr->num_srcs != 2 || pco_ref_get_chans(dest) != 1 ||
          !pco_ref_is_ssa(instr->src[0]) ||
          !vertex_output_source(instr->src[0], next_ssa) ||
          pco_ref_get_bits(instr->src[0]) != 32 ||
          !pco_ref_is_imm(instr->src[1]) ||
          pco_ref_has_mods_set(instr->src[1]) ||
          pco_ref_get_imm(instr->src[1]) >= pco_ref_get_chans(instr->src[0]))
         return false;
      return true;
   default:
      return false;
   }

   if (instr->num_srcs != srcs ||
       (instr->op != PCO_OP_VEC && pco_ref_get_chans(dest) != 1))
      return false;

   pco_foreach_instr_src (psrc, instr) {
      if (!vertex_output_source(*psrc, next_ssa) ||
          pco_ref_get_bits(*psrc) != 32 || pco_ref_get_chans(*psrc) != 1)
         return false;
   }
   return true;
}

static bool is_early_vertex_output(pco_instr *instr, unsigned next_ssa)
{
   if (instr->op != PCO_OP_UVSW_WRITE || instr->num_dests ||
       instr->num_srcs != 2 || !pco_instr_has_default_exec(instr))
      return false;

   unsigned rpt = pco_instr_get_rpt(instr);
   return rpt >= 1 && rpt <= 16 && pco_ref_is_ssa(instr->src[0]) &&
          instr->src[0].val < next_ssa &&
          pco_ref_get_bits(instr->src[0]) == 32 &&
          pco_ref_get_chans(instr->src[0]) == rpt &&
          !pco_ref_has_mods_set(instr->src[0]) &&
          pco_ref_is_imm(instr->src[1]) &&
          !pco_ref_has_mods_set(instr->src[1]);
}

/* Keep every UVSW write in its original output order, and keep the final
 * write in place for pco_end's write/emit/endtask fusion. Moving only independent
 * work after an earlier write lets RA release its inputs before that work.
 */
static bool schedule_early_vertex_outputs(pco_shader *shader)
{
   if (shader->stage != MESA_SHADER_VERTEX || shader->is_internal ||
       shader->is_grouped || shader->is_legalized ||
       !list_is_singular(&shader->funcs))
      return false;

   bool progress = false;
   pco_foreach_func_in_shader (func, shader) {
      if (func->type != PCO_FUNC_TYPE_ENTRYPOINT || func->num_params ||
          !list_is_singular(&func->body))
         return false;
      pco_cf_node *node = pco_cf_node_head(&func->body);
      if (node->type != PCO_CF_NODE_TYPE_BLOCK)
         return false;
      pco_block *block = pco_cf_node_as_block(node);
      pco_instr *last_write = NULL;
      pco_foreach_instr_in_block (instr, block) {
         if (instr->op == PCO_OP_UVSW_WRITE)
            last_write = instr;
      }
      if (!last_write || !func->next_ssa)
         return false;

      bool *needed = calloc(func->next_ssa, sizeof(*needed));
      if (!needed)
         return false;

      pco_instr *instr = pco_first_instr(block);
      while (instr && instr->parent_block == block) {
         /* Sunk instructions contain no output, so the original successor is
          * still the next possible target even after relinking the window.
          */
         pco_instr *next = pco_next_instr(instr);
         if (instr == last_write ||
             !is_early_vertex_output(instr, func->next_ssa)) {
            instr = next;
            continue;
         }

         memset(needed, 0, func->next_ssa * sizeof(*needed));
         needed[instr->src[0].val] = true;
         pco_instr *prev = pco_prev_instr(instr);
         /* Bound compile work per output, without assuming any shader shape. */
         for (unsigned n = 0; n < 256 && prev && prev->parent_block == block;
              ++n) {
            pco_instr *before = pco_prev_instr(prev);
            if (!vertex_output_window(prev, func->next_ssa))
               break;
            unsigned dest = prev->dest[0].val;
            if (needed[dest]) {
               /* Do not reschedule arithmetic needed by this output. Its
                * latest definition is already the earliest legal boundary.
                */
               if (!vertex_output_preparation(prev))
                  break;
               needed[dest] = false;
               pco_foreach_instr_src (psrc, prev) {
                  if (pco_ref_is_ssa(*psrc))
                     needed[psrc->val] = true;
               }
            } else {
               /* Backwards traversal plus insertion immediately after the
                * write preserves the order of every sunk instruction.
                */
               list_del(&prev->link);
               list_add(&prev->link, &instr->link);
               progress = true;
            }
            prev = before;
         }
         instr = next;
      }
      free(needed);
   }
   return progress;
}

/* Bound the ready-list candidate search, independently of application/shader names.
 * Longer pure regions retain their original schedule. The pressure limit is
 * measured from the original region, not a fixed hardware occupancy guess.
 */
#define PURE_SCHEDULE_MAX 64U
#define PURE_SCHEDULE_VALUES (4U * PURE_SCHEDULE_MAX)
#define PURE_SCHEDULE_BEAM 1U

struct pure_schedule_node {
   pco_instr *instr;
   unsigned dest, src[3], height;
   bool phase[2], pair_alu;
   uint64_t pred_mask;
};

struct pure_schedule_value {
   unsigned ssa, uses, group, weight;
   bool defined, outside;
};

/* COMP values share the original vector allocation in pco_ra_func. Killing
 * one component cannot release that vector while another component is live.
 */
struct pure_schedule_storage {
   unsigned root, width, last_use;
};

struct pure_schedule_state {
   unsigned uses[PURE_SCHEDULE_VALUES];
   unsigned members[PURE_SCHEDULE_VALUES];
   bool live[PURE_SCHEDULE_VALUES];
   unsigned count, peak, external_work;
};

struct pure_schedule_path {
   struct pure_schedule_state state;
   uint64_t issued;
   unsigned order[PURE_SCHEDULE_MAX];
   unsigned groups, bound, critical, critical_sum, alus_left;
};

struct pure_schedule_workspace {
   struct pure_schedule_node nodes[PURE_SCHEDULE_MAX];
   struct pure_schedule_value values[PURE_SCHEDULE_VALUES];
   struct pure_schedule_state initial, state, trial;
   struct pure_schedule_path paths[2][PURE_SCHEDULE_BEAM];
   unsigned expanded;
};

static bool is_pure_schedule_alu(pco_instr *instr)
{
   unsigned sources;
   switch (instr->op) {
   case PCO_OP_FADD:
   case PCO_OP_FMUL: sources = 2; break;
   case PCO_OP_FMAD:
      if (pco_instr_get_lp(instr))
         return false;
      sources = 3;
      break;
   case PCO_OP_FRCP:
   case PCO_OP_FRSQ: sources = 1; break;
   default: return false;
   }
   if (instr->num_dests != 1 || instr->num_srcs != sources ||
       !pco_ref_is_ssa(instr->dest[0]) ||
       pco_ref_get_bits(instr->dest[0]) != 32 ||
       pco_ref_get_chans(instr->dest[0]) != 1 ||
       pco_ref_has_mods_set(instr->dest[0]))
      return false;
   u_foreach_bit64 (mod, pco_op_info[instr->op].mods) {
      if (mod != PCO_OP_MOD_SAT && pco_instr_mod_is_set(instr, mod))
         return false;
   }
   pco_foreach_instr_src (src, instr) {
      unsigned s = src - instr->src;
      if (pco_ref_get_bits(*src) != 32 || pco_ref_get_chans(*src) != 1 ||
          src->oneminus || src->clamp || src->elem ||
          (src->neg && !pco_instr_src_has_neg(instr, s)) ||
          (src->abs && !pco_instr_src_has_abs(instr, s)) ||
          (src->flr && !pco_instr_src_has_flr(instr, s)))
         return false;
      if (pco_ref_is_ssa(*src))
         continue;
      if (!pco_ref_is_reg(*src) ||
          (pco_ref_get_reg_class(*src) != PCO_REG_CLASS_CONST &&
           pco_ref_get_reg_class(*src) != PCO_REG_CLASS_SHARED))
         return false;
   }
   return true;
}

static unsigned pure_schedule_value(struct pure_schedule_value *values,
                                    unsigned *count, unsigned ssa)
{
   for (unsigned i = 0; i < *count; ++i) {
      if (values[i].ssa == ssa)
         return i;
   }
   assert(*count < PURE_SCHEDULE_VALUES);
   values[*count].ssa = ssa;
   return (*count)++;
}

/* This only estimates a future pair. SSA will become TEMP, while fixed
 * CONST/SHARED banks already have their real phase restrictions. Actual RA
 * aliases remain the responsibility of the unchanged post-RA guards.
 */
static bool pure_schedule_phase(pco_instr *instr, unsigned phase)
{
   if (instr->op != PCO_OP_FADD && instr->op != PCO_OP_FMUL &&
       instr->op != PCO_OP_FMAD)
      return false;
   pco_foreach_instr_src (src, instr) {
      pco_ref projected = *src;
      if (pco_ref_is_ssa(projected)) {
         projected.type = PCO_REF_TYPE_REG;
         projected.reg_class = PCO_REG_CLASS_TEMP;
         projected.val = 0;
      }
      unsigned slot = 3 * phase + (src - instr->src);
      if (!ref_src_map_valid(projected, PCO_IO_S0 + slot, NULL))
         return false;
   }
   return true;
}

static bool pure_schedule_pair(struct pure_schedule_node *nodes,
                               unsigned a, unsigned b)
{
   return !(nodes[a].pred_mask & (UINT64_C(1) << b)) &&
          !(nodes[b].pred_mask & (UINT64_C(1) << a)) &&
          nodes[a].phase[0] && nodes[b].phase[1] &&
          pco_instr_get_sat(nodes[a].instr) == pco_instr_get_sat(nodes[b].instr);
}

/* Match the existing homogeneous-first, then mixed, post-RA policy without
 * treating a formed pair as two still-available scalar instructions.
 */
static unsigned pure_schedule_groups(struct pure_schedule_node *nodes,
                                     const unsigned *order, unsigned count)
{
   bool paired[PURE_SCHEDULE_MAX] = {0};
   unsigned groups = count;
   for (unsigned pass = 0; pass < 2; ++pass) {
      for (unsigned k = 0; k + 1 < count; ++k) {
         unsigned a = order[k], b = order[k + 1];
         if (paired[k] || paired[k + 1] ||
             (nodes[a].instr->op == nodes[b].instr->op) != (pass == 0) ||
             !pure_schedule_pair(nodes, a, b))
            continue;
         paired[k] = paired[k + 1] = true;
         --groups;
      }
   }
   return groups;
}

static void pure_schedule_emit(struct pure_schedule_state *state,
                               struct pure_schedule_node *node,
                               struct pure_schedule_value *values)
{
   for (unsigned s = 0; s < node->instr->num_srcs; ++s) {
      unsigned v = node->src[s];
      if (v == UINT_MAX)
         continue;
      assert(state->uses[v]);
      if (!values[v].defined)
         state->external_work -= values[v].weight;
      if (!--state->uses[v] && !values[v].outside) {
         assert(state->live[v]);
         state->live[v] = false;
         unsigned group = values[v].group;
         assert(state->members[group]);
         if (!--state->members[group])
            state->count -= values[v].weight;
      }
   }
   unsigned v = node->dest;
   assert(!state->live[v]);
   if (state->uses[v] || values[v].outside) {
      state->live[v] = true;
      if (!state->members[values[v].group]++)
         state->count += values[v].weight;
   }
   state->peak = MAX2(state->peak, state->count);
}

struct pure_schedule_undo {
   unsigned count, peak, external_work, num_values, num_groups;
   unsigned value[4], uses[4], group[4], members[4];
   bool live[4];
};

/* At most three sources and one destination change. Journal those entries
 * instead of copying the whole pressure state for every candidate expansion.
 */
static void pure_schedule_save(struct pure_schedule_undo *undo,
                               struct pure_schedule_state *state,
                               struct pure_schedule_node *node,
                               struct pure_schedule_value *values)
{
   undo->count = state->count;
   undo->peak = state->peak;
   undo->external_work = state->external_work;
   undo->num_values = undo->num_groups = 0;
   for (unsigned s = 0; s <= node->instr->num_srcs; ++s) {
      unsigned v = s == node->instr->num_srcs ? node->dest : node->src[s];
      if (v == UINT_MAX)
         continue;
      bool seen = false;
      for (unsigned i = 0; i < undo->num_values; ++i)
         seen |= undo->value[i] == v;
      if (seen)
         continue;
      unsigned i = undo->num_values++;
      undo->value[i] = v;
      undo->uses[i] = state->uses[v];
      undo->live[i] = state->live[v];
      unsigned g = values[v].group;
      seen = false;
      for (unsigned j = 0; j < undo->num_groups; ++j)
         seen |= undo->group[j] == g;
      if (seen)
         continue;
      i = undo->num_groups++;
      undo->group[i] = g;
      undo->members[i] = state->members[g];
   }
}

static void pure_schedule_restore(struct pure_schedule_state *state,
                                  struct pure_schedule_undo *undo)
{
   state->count = undo->count;
   state->peak = undo->peak;
   state->external_work = undo->external_work;
   for (unsigned i = 0; i < undo->num_values; ++i) {
      unsigned v = undo->value[i];
      state->uses[v] = undo->uses[i];
      state->live[v] = undo->live[i];
   }
   for (unsigned i = 0; i < undo->num_groups; ++i)
      state->members[undo->group[i]] = undo->members[i];
}

struct pure_schedule_key {
   uint64_t issued;
   unsigned groups, bound, critical, critical_sum, alus_left;
   unsigned live, peak, external_work;
};

static bool pure_schedule_key_better(const struct pure_schedule_key *key,
                                     const unsigned *order,
                                     const struct pure_schedule_path *other,
                                     unsigned used)
{
#define COMPARE_ASC(a, b) do { if ((a) != (b)) return (a) < (b); } while (0)
   COMPARE_ASC(key->bound, other->bound);
   COMPARE_ASC(key->live, other->state.count);
   COMPARE_ASC(key->external_work, other->state.external_work);
   COMPARE_ASC(key->critical, other->critical);
   COMPARE_ASC(key->critical_sum, other->critical_sum);
   COMPARE_ASC(key->groups, other->groups);
   COMPARE_ASC(key->peak, other->state.peak);
   for (unsigned i = 0; i < used; ++i)
      COMPARE_ASC(order[i], other->order[i]);
#undef COMPARE_ASC
   return false;
}

static void pure_schedule_keep(struct pure_schedule_path *next, unsigned *num_next,
                               const struct pure_schedule_key *key,
                               const unsigned *order, unsigned used,
                               const struct pure_schedule_state *state)
{
   /* Merge equivalent completed-node sets with the same two-node tail. This
    * is a bounded heuristic, not a claim of optimal scheduling completeness.
    */
   for (unsigned i = 0; i < *num_next; ++i) {
      bool same = next[i].issued == key->issued;
      for (unsigned j = used > 2 ? used - 2 : 0; j < used; ++j)
         same &= next[i].order[j] == order[j];
      if (!same)
         continue;
      if (!pure_schedule_key_better(key, order, &next[i], used))
         return;
      memmove(&next[i], &next[i + 1], (*num_next - i - 1) * sizeof(*next));
      --*num_next;
      break;
   }
   unsigned at = 0;
   while (at < *num_next &&
          !pure_schedule_key_better(key, order, &next[at], used))
      ++at;
   if (at == PURE_SCHEDULE_BEAM)
      return;
   if (*num_next < PURE_SCHEDULE_BEAM)
      ++*num_next;
   memmove(&next[at + 1], &next[at], (*num_next - at - 1) * sizeof(*next));
   struct pure_schedule_path *out = &next[at];
   out->state = *state;
   out->issued = key->issued;
   memcpy(out->order, order, used * sizeof(*order));
   out->groups = key->groups;
   out->bound = key->bound;
   out->critical = key->critical;
   out->critical_sum = key->critical_sum;
   out->alus_left = key->alus_left;
}

static void pure_schedule_search(struct pure_schedule_workspace *workspace,
                                 unsigned count, unsigned budget,
                                 unsigned old_groups, unsigned *best_groups,
                                 unsigned *best_peak, unsigned *best_order,
                                 bool pin_last)
{
   struct pure_schedule_node *nodes = workspace->nodes;
   struct pure_schedule_value *values = workspace->values;
   struct pure_schedule_path *front = workspace->paths[0];
   struct pure_schedule_path *next = workspace->paths[1];
   front[0].state = workspace->initial;
   front[0].issued = 0;
   front[0].groups = 0;
   unsigned num_front = 1, alus = 0, height_sum = 0;
   for (unsigned i = 0; i < count; ++i) {
      alus += nodes[i].pair_alu;
      height_sum += nodes[i].height;
   }
   /* No same-operation schedule can beat this two-slot lower bound. */
   if (old_groups == (alus + 1) / 2 + count - alus)
      return;
   front[0].alus_left = alus;
   front[0].critical_sum = height_sum;
   for (unsigned used = 0; used < count; ++used) {
      unsigned num_next = 0;
      for (unsigned p = 0; p < num_front; ++p) {
         struct pure_schedule_path *path = &front[p];
         unsigned histogram[PURE_SCHEDULE_MAX + 1] = {0}, critical = 0;
         for (unsigned i = 0; i < count; ++i) {
            if (!(path->issued & (UINT64_C(1) << i))) {
               ++histogram[nodes[i].height];
               critical = MAX2(critical, nodes[i].height);
            }
         }
         workspace->trial = path->state;
         for (unsigned a = 0; a < count; ++a) {
            if (pin_last && a + 1 == count && used + 1 < count)
               continue;
            uint64_t bit = UINT64_C(1) << a;
            if ((path->issued & bit) || (nodes[a].pred_mask & ~path->issued))
               continue;
            ++workspace->expanded;
            struct pure_schedule_undo undo;
            pure_schedule_save(&undo, &workspace->trial, &nodes[a], values);
            pure_schedule_emit(&workspace->trial, &nodes[a], values);
            if (workspace->trial.peak <= budget) {
               path->order[used] = a;
               unsigned remaining = count - used - 1;
               unsigned left = path->alus_left - nodes[a].pair_alu;
               unsigned groups = pure_schedule_groups(nodes, path->order, used + 1);
               unsigned tail_height = critical;
               while (tail_height &&
                      (!histogram[tail_height] ||
                       (nodes[a].height == tail_height && histogram[tail_height] == 1)))
                  --tail_height;
               struct pure_schedule_key key = {
                  .issued = path->issued | bit,
                  .groups = groups,
                  /* Ranking estimate only: a future node may pair across
                   * this prefix boundary. Never prune against old_groups
                   * using this value or claim optimality from it.
                   */
                  .bound = groups + (left + 1) / 2 + remaining - left,
                  .critical = tail_height,
                  .critical_sum = path->critical_sum - nodes[a].height,
                  .alus_left = left,
                  .live = workspace->trial.count,
                  .peak = workspace->trial.peak,
                  .external_work = workspace->trial.external_work,
               };
               pure_schedule_keep(next, &num_next, &key, path->order, used + 1,
                                  &workspace->trial);
            }
            pure_schedule_restore(&workspace->trial, &undo);
         }
      }
      if (!num_next)
         return;
      struct pure_schedule_path *swap = front;
      front = next; next = swap; num_front = num_next;
   }
   for (unsigned p = 0; p < num_front; ++p) {
      struct pure_schedule_path *path = &front[p];
      if (path->groups < *best_groups ||
          (path->groups == *best_groups && path->groups < old_groups &&
           path->state.peak < *best_peak)) {
         *best_groups = path->groups;
         *best_peak = path->state.peak;
         memcpy(best_order, path->order, count * sizeof(*best_order));
      }
   }
}

static bool pure_schedule_region(pco_instr **instrs, unsigned count,
                                 const struct pure_schedule_storage *storage,
                                 unsigned end_position,
                                 struct pure_schedule_workspace *workspace)
{
   if (count < 3 || count > PURE_SCHEDULE_MAX)
      return false;
   /* Reset only this region's active metadata, not the whole beam array.
    * Retained paths are fully overwritten on insertion; unused path slots
    * are never read. This keeps many tiny regions inexpensive.
    */
   memset(workspace->nodes, 0, count * sizeof(*workspace->nodes));
   memset(workspace->values, 0, 4 * count * sizeof(*workspace->values));
   memset(&workspace->initial, 0, sizeof(workspace->initial));
   workspace->expanded = 0;
   struct pure_schedule_node *nodes = workspace->nodes;
   struct pure_schedule_value *values = workspace->values;
   struct pure_schedule_state *initial = &workspace->initial;
   struct pure_schedule_state *state = &workspace->state;
   unsigned value_count = 0;
   bool progress = false;
   for (unsigned i = 0; i < count; ++i) {
      nodes[i].instr = instrs[i];
      nodes[i].height = 1;
      nodes[i].phase[0] = pure_schedule_phase(instrs[i], 0);
      nodes[i].phase[1] = pure_schedule_phase(instrs[i], 1);
      nodes[i].pair_alu = instrs[i]->op == PCO_OP_FADD ||
                          instrs[i]->op == PCO_OP_FMUL || instrs[i]->op == PCO_OP_FMAD;
      nodes[i].dest = pure_schedule_value(values, &value_count, instrs[i]->dest[0].val);
      if (values[nodes[i].dest].defined)
         goto done;
      values[nodes[i].dest].defined = true;
   }
   for (unsigned i = 0; i < count; ++i) {
      for (unsigned s = 0; s < instrs[i]->num_srcs; ++s) {
         nodes[i].src[s] = UINT_MAX;
         if (!pco_ref_is_ssa(instrs[i]->src[s]))
            continue;
         unsigned v = pure_schedule_value(values, &value_count, instrs[i]->src[s].val);
         nodes[i].src[s] = v;
         ++values[v].uses;
         for (unsigned j = 0; j < count; ++j) {
            if (nodes[j].dest != v)
               continue;
            if (j >= i)
               goto done;
            nodes[i].pred_mask |= UINT64_C(1) << j;
         }
      }
   }
   /* Region outputs and outside inputs still used after this region stay
    * live. Untouched values spanning the whole region add the same constant
    * to both schedules, so are immaterial to the comparison.
    */
   for (unsigned v = 0; v < value_count; ++v) {
      unsigned root = storage[values[v].ssa].root;
      values[v].group = v;
      values[v].weight = storage[root].width;
      values[v].outside = storage[root].last_use > end_position;
      for (unsigned u = 0; u < v; ++u) {
         if (storage[values[u].ssa].root == root) {
            values[v].group = values[u].group;
            break;
         }
      }
   }
   for (unsigned v = 0; v < value_count; ++v) {
      initial->uses[v] = values[v].uses;
      if (!values[v].defined)
         initial->external_work += values[v].weight * values[v].uses;
      initial->live[v] = !values[v].defined;
      if (initial->live[v] && !initial->members[values[v].group]++)
         initial->count += values[v].weight;
   }
   initial->peak = initial->count;
   unsigned old_order[PURE_SCHEDULE_MAX], best_order[PURE_SCHEDULE_MAX];
   for (unsigned i = 0; i < count; ++i)
      old_order[i] = best_order[i] = i;
   *state = *initial;
   for (unsigned i = 0; i < count; ++i)
      pure_schedule_emit(state, &nodes[i], values);
   unsigned budget = state->peak, best_peak = budget;
   unsigned old_groups = pure_schedule_groups(nodes, old_order, count);
   unsigned best_groups = old_groups;
   for (int i = count - 1; i >= 0; --i) {
      for (unsigned j = i + 1; j < count; ++j) {
         if (nodes[j].pred_mask & (UINT64_C(1) << i))
            nodes[i].height = MAX2(nodes[i].height, nodes[j].height + 1);
      }
   }
   /* Preserve an existing tail producer immediately consumed by BCSEL, so
    * the later ALU/select packing keeps its original opportunity.
    */
   pco_instr *next = pco_next_instr(instrs[count - 1]);
   bool pin_last = next && next->parent_block == instrs[0]->parent_block &&
                   next->op == PCO_OP_BCSEL && next->num_srcs == 3 &&
                   nodes[count - 1].pair_alu &&
                   ((pco_ref_is_ssa(next->src[1]) &&
                     next->src[1].val == instrs[count - 1]->dest[0].val) ||
                    (pco_ref_is_ssa(next->src[2]) &&
                     next->src[2].val == instrs[count - 1]->dest[0].val));
   pure_schedule_search(workspace, count, budget, old_groups,
                        &best_groups, &best_peak, best_order, pin_last);
   if (pco_should_print_shader_pass(instrs[0]->parent_func->parent_shader))
      fprintf(stderr, "PCO_SSA_SCHEDULE nodes=%u cap=%u beam=%u expanded=%u workspace=%zu old_groups=%u new_groups=%u old_peak=%u new_peak=%u\n",
              count, PURE_SCHEDULE_MAX, PURE_SCHEDULE_BEAM, workspace->expanded,
              sizeof(*workspace), old_groups, best_groups, budget, best_peak);
   if (best_groups >= old_groups)
      goto done;
   pco_instr *anchor = pco_prev_instr(instrs[0]);
   struct list_head *cursor = anchor ? &anchor->link : &instrs[0]->parent_block->instrs;
   for (unsigned i = 0; i < count; ++i) {
      pco_instr *instr = instrs[best_order[i]];
      list_del(&instr->link);
      list_add(&instr->link, cursor);
      cursor = &instr->link;
   }
   progress = true;
done:
   return progress;
}

static bool schedule_pure_alu_block(pco_block *block)
{
   pco_func *func = block->parent_func;
   pco_shader *shader = func->parent_shader;
   if (shader->is_internal || shader->stage != MESA_SHADER_FRAGMENT ||
       shader->data.common.spilled_temps ||
       (shader->nir && shader->nir->info.float_controls_execution_mode) ||
       !list_is_singular(&shader->funcs) ||
       func->type != PCO_FUNC_TYPE_ENTRYPOINT || func->num_params ||
       !list_is_singular(&func->body) ||
       pco_cf_node_head(&func->body) != &block->cf_node)
      return false;
   unsigned position = 0;
   pco_foreach_instr_in_block (instr, block) {
      if (position == UINT_MAX)
         return false;
      ++position;
      if (pco_op_info[instr->op].has_target_cf_node ||
          !list_is_empty(&instr->phi_srcs))
         return false;
      pco_foreach_instr_src (src, instr) {
         if (pco_ref_is_ssa(*src) && src->val >= func->next_ssa)
            return false;
      }
      pco_foreach_instr_dest (dest, instr) {
         if (pco_ref_is_ssa(*dest) && dest->val >= func->next_ssa)
            return false;
      }
   }
   /* Allocate every work buffer before changing any list. A single linear
    * last-use census avoids rescanning a long block for every short region.
    * As in the existing RA/optimizer, SSA IDs index a next_ssa-sized array.
    * Allocation failure leaves the entire block in its original order.
    */
   void *ctx = ralloc_context(NULL);
   if (!ctx)
      return false;
   struct pure_schedule_storage *storage =
      rzalloc_array(ctx, struct pure_schedule_storage, func->next_ssa);
   struct pure_schedule_workspace *workspace =
      rzalloc(ctx, struct pure_schedule_workspace);
   if (!storage || !workspace) {
      ralloc_free(ctx);
      return false;
   }
   for (unsigned v = 0; v < func->next_ssa; ++v) {
      storage[v].root = v;
      storage[v].width = 1;
   }
   pco_foreach_instr_in_block (instr, block) {
      pco_foreach_instr_dest (dest, instr) {
         if (pco_ref_is_ssa(*dest))
            storage[dest->val].width = pco_ref_get_chans(*dest);
      }
   }
   pco_foreach_instr_in_block (instr, block) {
      if (instr->op != PCO_OP_COMP)
         continue;
      if (instr->num_dests != 1 || instr->num_srcs != 2 ||
          !pco_ref_is_ssa(instr->dest[0]) ||
          !pco_ref_is_ssa(instr->src[0]) ||
          !pco_ref_is_imm(instr->src[1]) ||
          pco_ref_get_bits(instr->dest[0]) != 32 ||
          pco_ref_get_bits(instr->src[0]) != 32 ||
          pco_ref_get_chans(instr->dest[0]) != 1 ||
          pco_ref_has_mods_set(instr->dest[0]) ||
          pco_ref_has_mods_set(instr->src[0]) ||
          pco_ref_has_mods_set(instr->src[1]) ||
          pco_ref_get_imm(instr->src[1]) >= pco_ref_get_chans(instr->src[0])) {
         ralloc_free(ctx);
         return false;
      }
      storage[instr->dest[0].val].root = storage[instr->src[0].val].root;
   }
   position = 0;
   pco_foreach_instr_in_block (instr, block) {
      ++position;
      pco_foreach_instr_src (src, instr) {
         if (pco_ref_is_ssa(*src))
            storage[storage[src->val].root].last_use = position;
      }
   }
   bool progress = false;
   position = 0;
   pco_instr *instr = pco_first_instr(block);
   while (instr && instr->parent_block == block) {
      if (!is_pure_schedule_alu(instr)) {
         ++position;
         instr = pco_next_instr(instr);
         continue;
      }
      pco_instr *region[PURE_SCHEDULE_MAX];
      unsigned count = 0;
      while (instr && instr->parent_block == block && is_pure_schedule_alu(instr)) {
         if (count < PURE_SCHEDULE_MAX)
            region[count] = instr;
         if (count <= PURE_SCHEDULE_MAX)
            ++count;
         ++position;
         instr = pco_next_instr(instr);
      }
      if (count <= PURE_SCHEDULE_MAX)
         progress |= pure_schedule_region(region, count, storage, position, workspace);
   }
   ralloc_free(ctx);
   return progress;
}


/**
 * \brief Schedules instructions and inserts waits.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_schedule(pco_shader *shader)
{
   bool progress = false;
   pco_builder b;

   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_instr_in_func_safe (instr, func) {
         if (instr->op == PCO_OP_WDF || instr->op == PCO_OP_IDF)
            continue;

         /* The enhanced interpolation instruction waits for its own DRC when
          * SCHEDWDF is set; an additional explicit WDF would be redundant.
          */
         if ((instr->op == PCO_OP_DITR || instr->op == PCO_OP_DITRP ||
              instr->op == PCO_OP_ITRSMP) &&
             pco_instr_get_sched(instr) == PCO_SCHED_WDF)
            continue;

         pco_foreach_instr_src (psrc, instr) {
            if (!pco_ref_is_drc(*psrc))
               continue;

            b = pco_builder_create(func, pco_cursor_after_instr(instr));

            if ((instr->op == PCO_OP_ST32 || instr->op == PCO_OP_ST32_REGBL) &&
                pco_instr_get_idf(instr)) {
               pco_ref addr = pco_ref_chans(instr->src[3], 2);
               pco_idf(&b, *psrc, addr);
               pco_instr_set_idf(instr, false);
            }

            pco_wdf(&b, *psrc);

            progress = true;
            break;
         }
      }
   }

   if (debug_get_bool_option("PCO_EARLY_VERTEX_OUTPUTS", true))
      progress |= schedule_early_vertex_outputs(shader);

   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_block_in_func (block, func) {
         progress |= schedule_pure_alu_block(block);
      }
   }
   return progress;
}
