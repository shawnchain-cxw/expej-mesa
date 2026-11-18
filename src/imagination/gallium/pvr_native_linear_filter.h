/* Copyright (c) 2026 Shawn Chain */
/* SPDX-License-Identifier: MIT */
#ifndef PVR_NATIVE_LINEAR_FILTER_H
#define PVR_NATIVE_LINEAR_FILTER_H

#include <math.h>

struct pvr_native_filter_tap {
   double offset;
   double weight;
};

/* Fold constant linear samples onto the underlying texels, then pack adjacent
 * texels into new linear samples. Offsets and phase are in texels, where
 * integral coordinates denote texel centers. The caller must prove that the
 * phase is constant on the sampling axis and that reassociation is allowed.
 * The sampler must use linear filtering at one mip level and apply its address
 * mode to individual texels, including at the edges.
 *
 * The output must have room for count taps and must not alias the input.
 * Return zero if the footprint is unsupported or cannot reduce sample count.
 */
static inline unsigned
pvr_native_pack_linear_filter(const struct pvr_native_filter_tap *input,
                              unsigned count, double phase,
                              struct pvr_native_filter_tap *output)
{
   enum { radius_limit = 64 };
   double weights[2 * radius_limit + 1] = { 0 };
   int first = radius_limit, last = -radius_limit;

   if (!(phase >= 0.0 && phase < 1.0) || count < 2)
      return 0;

   for (unsigned i = 0; i < count; i++) {
      double position = phase + input[i].offset;
      if (!(position >= -radius_limit && position < radius_limit) ||
          !isfinite(input[i].weight))
         return 0;

      int texel = (int)floor(position);
      double fraction = position - texel;
      weights[texel + radius_limit] += (1.0 - fraction) * input[i].weight;
      weights[texel + 1 + radius_limit] += fraction * input[i].weight;
      if (texel < first)
         first = texel;
      if (texel + 1 > last)
         last = texel + 1;
   }

   unsigned packed = 0;
   for (int texel = first; texel <= last; texel++) {
      double weight = weights[texel + radius_limit];
      if (weight == 0.0)
         continue;

      double next = texel < last ? weights[texel + 1 + radius_limit] : 0.0;
      double offset = texel - phase;
      if ((weight > 0.0 && next > 0.0) || (weight < 0.0 && next < 0.0)) {
         weight += next;
         offset += next / weight;
         texel++;
      }

      if (packed == count - 1 || !isfinite(weight))
         return 0;
      output[packed++] = (struct pvr_native_filter_tap){ offset, weight };
   }
   return packed;
}

#endif
