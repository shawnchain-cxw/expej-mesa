/* Copyright (c) 2026 Shawn Chain */
/*
 * Copyright © 2025 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_nir_io.c
 *
 * \brief PCO NIR I/O lowering pass.
 */

#include "hwdef/rogue_hw_defs.h"
#include "nir.h"
#include "nir_builder.h"
#include "pco.h"
#include "pco_builder.h"
#include "pco_internal.h"
#include "util/macros.h"

#include <assert.h>
#include <stdbool.h>
#include <stdio.h>

/**
 * \brief Lowers an I/O instruction.
 *
 * \param[in] b NIR builder.
 * \param[in] instr NIR instruction.
 * \param[in] cb_data User callback data.
 * \return The replacement/lowered def.
 */
static nir_def *lower_io(nir_builder *b, nir_instr *instr, UNUSED void *cb_data)
{
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   b->cursor = nir_before_instr(instr);

   ASSERTED unsigned base = nir_intrinsic_base(intr);
   assert(!base);

   nir_src *offset_src;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_push_constant:
   case nir_intrinsic_load_shared:
   case nir_intrinsic_shared_atomic:
   case nir_intrinsic_shared_atomic_swap:
      offset_src = &intr->src[0];
      break;

   case nir_intrinsic_store_shared:
      offset_src = &intr->src[1];
      break;

   default:
      UNREACHABLE("");
   }

   /* Byte offset to DWORD offset. */
   nir_src_rewrite(offset_src, nir_ushr_imm(b, offset_src->ssa, 2));

   return NIR_LOWER_INSTR_PROGRESS;
}

/**
 * \brief Filters I/O instructions that need lowering.
 *
 * \param[in] instr NIR instruction.
 * \param[in] cb_data User callback data.
 * \return True if the instruction matches the filter.
 */
static bool is_lowerable_io(const nir_instr *instr, UNUSED const void *cb_data)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_load_push_constant:
   case nir_intrinsic_load_shared:
   case nir_intrinsic_store_shared:
   case nir_intrinsic_shared_atomic:
   case nir_intrinsic_shared_atomic_swap:
      return true;

   default:
      break;
   }

   return false;
}

/**
 * \brief I/O lowering pass.
 *
 * \param[in,out] shader NIR shader.
 * \return True if the pass made progress.
 */
bool pco_nir_lower_io(nir_shader *shader)
{
   bool progress = false;

   progress |=
      nir_shader_lower_instructions(shader, is_lowerable_io, lower_io, NULL);

   return progress;
}

/* The CDM isolates multi-slot workgroups on a cluster when spilling. A
 * workgroup that fits in one slot can use a separate allocation per slot.
 */
nir_def *pco_shared_spill_offset(nir_builder *b, unsigned stride, unsigned usc_slots)
{
   const uint16_t *size = b->shader->info.workgroup_size;
   nir_def *index = nir_load_cluster_num_pco(b);
   if (size[0] * size[1] * size[2] <= ROGUE_MAX_INSTANCES_PER_TASK) {
      index = nir_imul_imm(b, index, usc_slots);
      index = nir_iadd(b, index, nir_load_slot_num_pco(b));
   }
   return nir_imul_imm(b, index, stride);
}

struct shared_spill {
   unsigned base;
   unsigned usc_slots;
};

static bool lower_shared_io_to_global(nir_builder *b, nir_intrinsic_instr *intr,
                                      void *cb_data)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_shared:
   case nir_intrinsic_store_shared:
   case nir_intrinsic_shared_atomic:
   case nir_intrinsic_shared_atomic_swap:
      break;
   default:
      return false;
   }

   const struct shared_spill *spill = cb_data;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *offset = nir_get_io_offset_src(intr)->ssa;
   offset = nir_iadd_imm(b, offset, nir_intrinsic_base(intr));
   nir_def *slot = pco_shared_spill_offset(b, b->shader->info.shared_size,
                                          spill->usc_slots);
   nir_def *base = nir_load_preamble(b, 2, 32, .base = spill->base);
   nir_def *addr = nir_uadd64_32(b, nir_channel(b, base, 0), nir_channel(b, base, 1),
                                 nir_iadd(b, slot, offset));
   nir_def *result = NULL;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_shared:
      result = nir_load_global_2x32(b, intr->def.num_components, intr->def.bit_size,
                                     addr, .access = nir_intrinsic_access(intr),
                                     .align_mul = nir_intrinsic_align_mul(intr),
                                     .align_offset = nir_intrinsic_align_offset(intr));
      break;
   case nir_intrinsic_store_shared:
      nir_store_global_2x32(b, intr->src[0].ssa, addr,
                             .write_mask = nir_intrinsic_write_mask(intr),
                             .access = nir_intrinsic_access(intr),
                             .align_mul = nir_intrinsic_align_mul(intr),
                             .align_offset = nir_intrinsic_align_offset(intr));
      break;
   case nir_intrinsic_shared_atomic:
      result = nir_global_atomic_2x32(b, intr->def.bit_size, addr, intr->src[1].ssa,
                                      .atomic_op = nir_intrinsic_atomic_op(intr));
      break;
   case nir_intrinsic_shared_atomic_swap:
      result = nir_global_atomic_swap_2x32(b, intr->def.bit_size, addr,
                                           intr->src[1].ssa, intr->src[2].ssa,
                                           .atomic_op = nir_intrinsic_atomic_op(intr));
      break;
   default:
      UNREACHABLE("Invalid shared memory instruction");
   }

   if (result)
      nir_def_replace(&intr->def, result);
   else
      nir_instr_remove(&intr->instr);
   return true;
}

bool pco_nir_lower_shared_io_to_global(nir_shader *shader, unsigned base,
                                      unsigned usc_slots)
{
   struct shared_spill spill = {.base = base, .usc_slots = usc_slots};
   return nir_shader_intrinsics_pass(shader, lower_shared_io_to_global,
                                     nir_metadata_control_flow, &spill);
}
