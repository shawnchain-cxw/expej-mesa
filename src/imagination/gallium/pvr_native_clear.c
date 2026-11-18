/* Copyright (c) 2026 Shawn Chain */
/* SPDX-License-Identifier: MIT */
#include "pvr_native_clear.h"
#include "pvr_native_render.h"
#include "util/format/u_format.h"

#include <string.h>

void pvr_native_upload_clear_program(void *pds, void *usc)
{
   /* PDS: DOUTW copies two PBE state dwords, DOUTU runs the USC task. */
   static const uint8_t pds_code[PVR_NATIVE_EOT_PDS_BYTES] = {
      0x01, 0x01, 0x04, 0xf0, 0x02, 0x00, 0x00, 0xf4,
   };
   /* USC: emit the color output with the state supplied by the PDS task. */
   static const uint8_t usc_code[PVR_NATIVE_EOT_USC_BYTES] = {
      0x48, 0xa0, 0x80, 0xc2, 0x80, 0x40, 0x80, 0x01,
      0x88, 0x00, 0x00, 0xff, 0xf2, 0xff, 0xff, 0xff,
   };
   memcpy(pds, pds_code, sizeof(pds_code));
   memcpy(usc, usc_code, sizeof(usc_code));
}

bool pvr_native_encode_clear(uint32_t stream[PVR_NATIVE_TRANSFER_WORDS],
                            uint32_t eot_data[PVR_NATIVE_CLEAR_PDS_WORDS],
                            const struct pvr_native_color_surface *surface, const uint32_t *color,
                            unsigned x, unsigned y, unsigned rect_width, unsigned rect_height,
                            unsigned pds_data_offset, unsigned pds_code_offset,
                            unsigned usc_offset)
{
   unsigned width = surface->width, height = surface->height, pitch_bytes = surface->pitch;
   uint64_t address = surface->address;
   unsigned cpp = util_format_get_blocksize(surface->format);
   if (!width || width > 8192 || !height || height > 8192 ||
       x >= width || !rect_width || rect_width > width - x ||
       y >= height || !rect_height || rect_height > height - y ||
       !address || address >= (UINT64_C(1) << 40) || (address & 3) ||
       (surface->depth && (surface->depth > 2048 || surface->slice >= surface->depth || pitch_bytes || surface->fbc)) ||
       !pvr_native_fbc_layout_supported(surface->fbc, width, height, pitch_bytes) ||
       (surface->fbc == PVR_NATIVE_FBC_16X4 && (((x | rect_width) & 15) || ((y | rect_height) & 3))) ||
       (pitch_bytes && (pitch_bytes < width * cpp || (pitch_bytes & 63) || pitch_bytes > 8192 * cpp)) ||
       ((pds_data_offset | pds_code_offset | usc_offset) & 15))
      return false;

   memset(stream, 0, PVR_NATIVE_TRANSFER_WORDS * sizeof(*stream));
   stream[0] = PVR_NATIVE_TRANSFER_WORDS * sizeof(*stream); /* KMD_STREAM_HDR */
   pvr_native_pbe_layout(&stream[10], surface, x, y, rect_width, rect_height);
   unsigned color_dwords = pvr_native_color_dwords(surface->format);
   if (color_dwords > PVR_NATIVE_COLOR_OUTPUT_DWORDS)
      return false;
   stream[29] = 0x7ff8 | (color_dwords > 2); /* CR_USC_PIXEL_OUTPUT_CTRL: two or four registers. */
   if (color)
      memcpy(&stream[PVR_NATIVE_CLEAR_COLOR_WORD], color, color_dwords * sizeof(*color));
   /* Rasterize the tiles intersecting the rectangle. PBE clips the stores to
    * exact pixel bounds, including when a rectangle starts inside a tile.
    */
   unsigned end_x = x + rect_width, end_y = y + rect_height;
   unsigned tile_x = x / 16, tile_y = y / 16;
   unsigned tiles_w = (end_x + 15) / 16 - tile_x;
   unsigned tiles_h = (end_y + 15) / 16 - tile_y;
   stream[34] = (tiles_w << 16) | tiles_h; /* CR_ISP_MTILE_SIZE */
   stream[35] = (tile_x << 16) | tile_y; /* CR_ISP_RENDER_ORIGIN */
   stream[36] = 0x00025000; /* CR_ISP_CTL: transfer rasterization */
   stream[38] = 0x00000202; /* CR_EVENT_PIXEL_PDS_INFO */
   stream[39] = pds_code_offset;
   stream[40] = pds_data_offset;
   stream[41] = 3; /* CR_ISP_RENDER: fast 2D, no background object or shader. */
   stream[43] = (end_y - 1) << 16 | (end_x - 1); /* CR_FRAG_SCREEN */

   memset(eot_data, 0, PVR_NATIVE_CLEAR_PDS_WORDS * sizeof(*eot_data));
   eot_data[0] = usc_offset;
   /* PBE STATE_WORD0/1: target address in four-byte units, U8 packing. */
   eot_data[2] = (uint32_t)(address >> 2);
   eot_data[3] = pvr_native_pbe_state_word1(address, surface->format);
   eot_data[4] = 0x90000002; /* DMA two state dwords before running end-of-tile USC. */
   return true;
}
