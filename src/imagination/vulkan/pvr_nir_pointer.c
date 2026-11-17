/* Copyright (c) 2026 Shawn Chain */
/* SPDX-License-Identifier: MIT */

#include "compiler/nir/nir_builder.h"

nir_def *__real_nir_build_addr_ieq(nir_builder *b,
                                  nir_def *a,
                                  nir_def *c,
                                  nir_address_format format);

nir_def *__wrap_nir_build_addr_ieq(nir_builder *b,
                                  nir_def *a,
                                  nir_def *c,
                                  nir_address_format format);

nir_def *
__wrap_nir_build_addr_ieq(nir_builder *b,
                         nir_def *a,
                         nir_def *c,
                         nir_address_format format)
{
   if (format == nir_address_format_64bit_bounded_global) {
      /* PVR variable storage pointers carry buffer bounds for access checks.
       * Overlapping descriptors can refer to the same address even when
       * their base addresses or bounds differ.
       */
      return nir_ieq_imm(b, nir_build_addr_isub(b, a, c, format), 0);
   }

   return __real_nir_build_addr_ieq(b, a, c, format);
}
