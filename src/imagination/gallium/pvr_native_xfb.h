/* Copyright (c) 2026 Shawn Chain */
/* SPDX-License-Identifier: MIT */
#ifndef PVR_NATIVE_XFB_H
#define PVR_NATIVE_XFB_H

#include "pco/pco_data.h"
#include "pipe/p_state.h"

struct pvr_native_xfb_buffer {
   uint64_t base, limit, counter;
};

struct pvr_native_xfb_state {
   struct pvr_native_xfb_buffer buffers[PIPE_MAX_SO_BUFFERS];
   uint64_t scratch_address, query_address;
   void *scratch;
   const pco_vs_data *vs;
   unsigned vertices_per_primitive;
   bool rasterize;
};

struct pvr_native_xfb_scratch {
   _Alignas(16) uint64_t persistent[PIPE_MAX_SO_BUFFERS][4];
   _Alignas(16) uint32_t start_offsets[PIPE_MAX_SO_BUFFERS];
};

struct pvr_native_xfb_packets {
   uint32_t begin[4], draw[3], end[4];
};

bool pvr_native_encode_xfb(struct pvr_native_xfb_packets *packets,
                           void *pds, size_t pds_capacity, uint32_t pds_offset,
                           const struct pvr_native_xfb_state *state);

#endif
