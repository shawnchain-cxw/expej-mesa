/* Copyright (c) 2026 Shawn Chain */
/*
 * SPDX-License-Identifier: MIT
 *
 * Launch the shared Mesa poly tessellator on the native compute queue.
 */
#include "libcl.h"
#include "poly/cl/tessellator.h"

static inline uint
tess_patch_id(void)
{
   uint group = nir_load_coeff_pco(1, 0);
   uint local_index = nir_load_vtxin_pco(1, 0) & 31;
   return group * 32 + local_index;
}

KERNEL(32)
cs_tess_isoline_common(constant struct poly_tess_params *params,
                       enum poly_tess_mode mode__2)
{
   uint patch = tess_patch_id();
   if (patch < params->nr_patches)
      poly_tess_isoline_process(params, patch, mode__2, true);
}

KERNEL(32)
cs_tess_tri_common(constant struct poly_tess_params *params,
                   enum poly_tess_mode mode__2)
{
   uint patch = tess_patch_id();
   if (patch < params->nr_patches)
      poly_tess_tri_process(params, patch, mode__2, true);
}

KERNEL(32)
cs_tess_quad_common(constant struct poly_tess_params *params,
                    enum poly_tess_mode mode__2)
{
   uint patch = tess_patch_id();
   if (patch < params->nr_patches)
      poly_tess_quad_process(params, patch, mode__2, true);
}

KERNEL(32)
cs_tess_prefix_common(constant struct poly_tess_params *params)
{
   /* A single invocation owns the in-place scan. The tessellator consumes
    * these offsets after the CDM job completes. */
   if ((nir_load_vtxin_pco(1, 0) & 31) != 0)
      return;

   uint total = 0;
   for (uint i = 0; i < params->nr_patches; ++i) {
      total += params->counts[i];
      params->counts[i] = total;
   }
}
