/* SPDX-License-Identifier: MIT */
/* Copyright (c) 2026 Shawn Chain */

#include "main/mtypes.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "state_tracker/st_context.h"

#include <stdint.h>
#include <string.h>

#define PVR_BLIT_CLIP_PARAMS                                             \
   struct gl_context *ctx, const struct gl_framebuffer *read_fb,          \
   const struct gl_framebuffer *draw_fb,                                 \
   GLint *src_x0, GLint *src_y0, GLint *src_x1, GLint *src_y1,             \
   GLint *dst_x0, GLint *dst_y0, GLint *dst_x1, GLint *dst_y1

GLboolean __real__mesa_clip_blit(PVR_BLIT_CLIP_PARAMS);
GLboolean __wrap__mesa_clip_blit(PVR_BLIT_CLIP_PARAMS);

static int64_t
first_projected_sample(int64_t src0, int64_t src1, int64_t dst0, int64_t dst1,
                       int64_t source_edge, int64_t first, int64_t end)
{
   const int64_t span = src1 - src0;
   const int64_t denominator = 2 * (dst1 - dst0);
   const __int128 bound = (__int128)(source_edge - src0) * denominator;

   while (first < end) {
      int64_t middle = first + (end - first) / 2;
      const __int128 offset = (__int128)(2 * (middle - dst0) + 1) * span;
      if (span < 0 ? offset < bound : offset >= bound)
         end = middle;
      else
         first = middle + 1;
   }
   return first;
}

static bool
clip_sample_axis(GLint src0, GLint src1, unsigned src_extent,
                 GLint *dst0, GLint *dst1, GLint clip_min, GLint clip_max)
{
   if (src0 == src1 || *dst0 == *dst1 || !src_extent)
      return false;

   const bool reverse = *dst0 > *dst1;
   const int64_t lo = MIN2(*dst0, *dst1);
   const int64_t hi = MAX2(*dst0, *dst1);
   int64_t first = MAX2(lo, clip_min);
   int64_t end = MIN2(hi, clip_max);
   if (end <= first)
      return false;

   if (reverse)
      SWAP(src0, src1);
   if (MIN2(src0, src1) < 0 || (int64_t)MAX2(src0, src1) > src_extent) {
      const bool descending = src0 > src1;
      first = first_projected_sample(src0, src1, lo, hi,
                                    descending ? src_extent : 0, first, end);
      end = first_projected_sample(src0, src1, lo, hi,
                                    descending ? 0 : src_extent, first, end);
   }

   *dst0 = reverse ? end : first;
   *dst1 = reverse ? first : end;
   return first < end;
}

GLboolean
__wrap__mesa_clip_blit(PVR_BLIT_CLIP_PARAMS)
{
   struct pipe_screen *screen = st_context(ctx)->pipe->screen;
   if (!screen->get_device_vendor ||
       strcmp(screen->get_device_vendor(screen), "Imagination Technologies"))
      return __real__mesa_clip_blit(ctx, read_fb, draw_fb, src_x0, src_y0,
                                    src_x1, src_y1, dst_x0, dst_y0,
                                    dst_x1, dst_y1);

   /* The state tracker uses these destination bounds as a Gallium scissor.
    * The blit boxes keep their original mapping for filtering.
    */
   return clip_sample_axis(*src_x0, *src_x1, read_fb->Width, dst_x0, dst_x1,
                           draw_fb->_Xmin, draw_fb->_Xmax) &&
          clip_sample_axis(*src_y0, *src_y1, read_fb->Height, dst_y0, dst_y1,
                           draw_fb->_Ymin, draw_fb->_Ymax);
}
