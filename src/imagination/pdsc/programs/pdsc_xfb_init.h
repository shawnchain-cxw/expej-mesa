/*
 * Copyright © 2026 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/*
 * Copyright (c) 2026 Shawn Chain (Expej modifications)
 *
 * Transform feedback backport from Mesa merge request !44385.
 * Upstream contributions in this file by Ashish Chauhan.
 */

#include "common/pvr_iface.h"
#include "pdsc/pdsc.h"
#include "pdsc/pdsc_internal.h"
#include "pvr_limits.h"
#include "util/macros.h"

#include <stdint.h>
#include <stdio.h>

static inline pdsc_program *pdsc_xfb_init_gen(void *mem_ctx,
                                              enum pdsc_feature features)
{
   pdsc_program *p = pdsc_program_create(mem_ctx, features, "xfb_init");

   pdsc_ref so_ptemps64[PVR_XFB_MAX_PTEMPS_SETS];
   char buf[64];

   ALLOC_CONST64(p, ptemps, PVR_XFB_INIT_PATCH_ID_PTEMP_LD_COUNT);

   /* Allocate the ptemp buffers */
   for (uint32_t i = 0; i < ARRAY_SIZE(so_ptemps64); i++) {
      snprintf(buf, sizeof(buf), "so_ptemps64_%u", i * 2);
      so_ptemps64[i] = pdsc_decl_ptemp64(p, buf, i * 2, true);
   }

   ALLOC_TEMP64(p, izero);
   pdsc_limm(p, pdsc_ref_lo32(izero), pdsc_ref_imm(0));
   pdsc_limm(p, pdsc_ref_hi32(izero), pdsc_ref_imm(0));

   ALLOC_TEMP64(p, tzero);
   pdsc_limm(p, pdsc_ref_lo32(tzero), pdsc_ref_imm(0));
   pdsc_limm(p, pdsc_ref_hi32(tzero), pdsc_ref_imm(0));

   ALLOC_TEMP64(p, temp_result);

   ALLOC_TEMP64(p, align_sel);
   ALLOC_VAL_CONST64(p, const_one, 1);
   ALLOC_TEMP64_ARRAY(p, counter_buffer, 2);
   const pdsc_ref counter_words[] = {
      pdsc_ref_lo32(pdsc_ref_elem64(counter_buffer, 0)),
      pdsc_ref_hi32(pdsc_ref_elem64(counter_buffer, 0)),
      pdsc_ref_lo32(pdsc_ref_elem64(counter_buffer, 1)),
      pdsc_ref_hi32(pdsc_ref_elem64(counter_buffer, 1)),
   };
   ALLOC_TEMP32_ARRAY(p, st_buffer, PVR_XFB_MAX_BUFFERS);

   /* Load ptemps per buffer */
   for (uint32_t i = 0;
        i < ARRAY_SIZE(so_ptemps64) / PVR_XFB_PTEMP_ENTRIES_PER_VARYING;
        i++) {
      pdsc_cmp(p, izero, ptemps, .cop = PDSC_COP_LT);
      pdsc_setc(p, PDSC_PRED_P0);
      pdsc_ld(p,
              so_ptemps64[i * PVR_XFB_PTEMP_ENTRIES_PER_VARYING],
              PVR_XFB_INIT_REF_ID_PTEMPS_LD_DEST_0 + i,
              PVR_XFB_INIT_PATCH_ID_PTEMP_LD_SRC0_0 + i,
              false,
              .mods.cc = true);

      pdsc_add64(p, izero, izero, const_one, .cc = true);
   }
   pdsc_wdf(p);

   pdsc_stmc(p, PDSC_SOMASK_GLOBAL);
   for (uint32_t i = 0; i < PVR_XFB_MAX_BUFFERS; i++) {
      const pdsc_ref counter = pdsc_ref_elem32(st_buffer, i);
      pdsc_limm(p, counter, pdsc_ref_imm(0));

      pdsc_instr_t cmp = pdsc_cmp(p, tzero, pdsc_ref_null(),
                                 .cop = PDSC_COP_NE);
      pdsc_setc(p, PDSC_PRED_P0);
      pdsc_instr_t ld = pdsc_ld(
         p, counter_buffer,
         PVR_XFB_INIT_REF_ID_COUNTER_BUFFER_LD_DEST + i,
         PVR_XFB_INIT_PATCH_ID_COUNTER_BUFFER_LD_SRC0 + i,
         false, .mods.cc = true);
      pdsc_src_set(p, cmp, 1, pdsc_src_get(p, ld, 0));
      pdsc_wdf(p);

      pdsc_ref dword = pdsc_alloc_const64(
         p, NULL, PDSC_TYPE_IMM,
         PVR_XFB_INIT_PATCH_ID_COUNTER_BUFFER_DWORD_SELECT + i);
      pdsc_mov64(p, align_sel, dword);
      for (uint32_t j = 0; j < ARRAY_SIZE(counter_words); j++) {
         pdsc_cmp(p, align_sel, pdsc_ref_imm(j), .cop = PDSC_COP_EQ);
         pdsc_setc(p, PDSC_PRED_P0);
         pdsc_mov32(p, counter, counter_words[j], .cc = true);
      }

      /* The first ptemps slots correspond to actual stream-out groups. */
      const pdsc_ref ptemp =
         so_ptemps64[i * PVR_XFB_PTEMP_ENTRIES_PER_VARYING];
      pdsc_mov32(p, pdsc_ref_lo32(izero), pdsc_ref_imm(i));
      pdsc_cmp(p, izero, ptemps, .cop = PDSC_COP_LT);
      pdsc_setc(p, PDSC_PRED_P0);
      pdsc_mov32(p, pdsc_ref_lo32(temp_result), counter, .cc = true);
      pdsc_mov32(p, pdsc_ref_hi32(temp_result), pdsc_ref_imm(0), .cc = true);
      pdsc_add64(p, temp_result, temp_result, ptemp, .cc = true);
      pdsc_mov64(p, ptemp, temp_result, .cc = true);
   }

   pdsc_st(p, pdsc_ref_elem32(st_buffer, 0),
           PVR_XFB_INIT_REF_ID_COUNTER_BUFFER_ST_SRC0,
           PVR_XFB_INIT_PATCH_ID_COUNTER_BUFFER_ST_SRC0, false);
   pdsc_wdf(p);

   pdsc_halt(p);

   return p;
}
