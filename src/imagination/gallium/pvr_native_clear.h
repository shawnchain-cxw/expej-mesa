/* Copyright (c) 2026 Shawn Chain */
/* SPDX-License-Identifier: MIT */
#ifndef PVR_NATIVE_CLEAR_H
#define PVR_NATIVE_CLEAR_H

#include <stdbool.h>
#include <stdint.h>

struct pvr_native_color_surface;

/* Full color clear for a single-sampled RGBA8 render target. */
enum {
   PVR_NATIVE_TRANSFER_WORDS = 44,
   PVR_NATIVE_CLEAR_COLOR_WORD = 30,
   PVR_NATIVE_CLEAR_PDS_WORDS = 8,
   PVR_NATIVE_EOT_PDS_BYTES = 8,
   PVR_NATIVE_EOT_USC_BYTES = 16,
};

/* BXM-4-64 single-target end-of-tile programs used by the clear. */
void pvr_native_upload_clear_program(void *pds, void *usc);

bool pvr_native_encode_clear(uint32_t stream[PVR_NATIVE_TRANSFER_WORDS],
                            uint32_t eot_data[PVR_NATIVE_CLEAR_PDS_WORDS],
                            const struct pvr_native_color_surface *surface, const uint32_t *color,
                            unsigned x, unsigned y, unsigned rect_width, unsigned rect_height,
                            unsigned pds_data_offset, unsigned pds_code_offset,
                            unsigned usc_offset);

#endif
