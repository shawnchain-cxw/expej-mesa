/*
 * Copyright © 2026 Imagination Technologies Ltd.
 * SPDX-License-Identifier: MIT
 */

/*
 * Copyright (c) 2026 Shawn Chain (Expej modifications)
 *
 * Gallium transform feedback built on the backport of Mesa merge request
 * !44385.
 */
#include "pvr_native_xfb.h"

#include "pdsc/pdsc_isa_pack.h"
#include "pdsc/pdsc_precomp_programs.h"
#include "pdsc/programs/pdsc_xfb_init.h"
#include "pdsc/programs/pdsc_xfb_main.h"
#include "util/bitscan.h"
#include "util/ralloc.h"

#define __pvr_address_type uint64_t
#define __pvr_get_address(address) (address)
#define __pvr_make_address(address) (address)
#include "csbgen/rogue/ppp.h"
#undef __pvr_make_address
#undef __pvr_get_address
#undef __pvr_address_type

struct xfb_varyings {
   struct pdsc_stm_src2 dma[PVR_XFB_MAX_TOTAL_VARYINGS];
   uint32_t count[PIPE_MAX_SO_BUFFERS], binding[PIPE_MAX_SO_BUFFERS];
   unsigned groups, total;
};

static bool xfb_collect_varyings(struct xfb_varyings *varyings, const pco_vs_data *vs)
{
   const nir_xfb_info *info = vs->xfb_info;
   for (unsigned buffer = 0; buffer < PIPE_MAX_SO_BUFFERS; buffer++) {
      unsigned first = varyings->total;
      for (unsigned i = 0; i < info->output_count; i++) {
         const nir_xfb_output_info *out = &info->outputs[i];
         if (out->buffer != buffer)
            continue;
         const pco_range range = vs->varyings[out->location];
         unsigned mask = out->component_mask;
         unsigned offset = out->offset / sizeof(uint32_t);
         while (mask) {
            int start, count;
            u_bit_scan_consecutive_range(&mask, &start, &count);
            unsigned input = range.start + start;
            if (start + count > range.count || input + count > 128 ||
                offset + count > info->buffers[buffer].stride / sizeof(uint32_t))
               return false;

            struct pdsc_stm_src2 *previous = varyings->total > first ?
                &varyings->dma[varyings->total - 1] : NULL;
            if (previous && previous->vioff + previous->dmasize == input &&
                previous->vooff + previous->dmasize == offset &&
                previous->dmasize + count <= 16) {
               previous->dmasize += count;
            } else {
               if (varyings->total == ARRAY_SIZE(varyings->dma))
                  return false;
               varyings->dma[varyings->total++] = (struct pdsc_stm_src2){
                  .vioff = input, .dmasize = count, .vooff = offset,
               };
            }
            offset += count;
         }
      }
      if (varyings->total != first) {
         varyings->binding[varyings->groups] = buffer;
         varyings->count[varyings->groups++] = varyings->total - first;
      }
   }
   return varyings->total > 0;
}

static uint64_t xfb_load(const pdsc_program *program, unsigned ref, uint64_t address, unsigned count)
{
   struct pdsc_ld64_src0 load = {
      .slcmode = PDSC_SLC_MODE_LD_CACHED,
      .cmode = PDSC_CMODE_LD_CACHED,
      .dest = pdsc_load_ref(program, ref), .count8 = count, .srcadd = address,
   };
   return pdsc_ld64_src0_pack(program, &load);
}

static uint64_t xfb_store(const pdsc_program *program, unsigned ref, uint64_t address, unsigned count)
{
   struct pdsc_st32_src0 store = {
      .slcmode = PDSC_SLC_MODE_ST_WRITE_THROUGH,
      .cmode = PDSC_CMODE_ST_WRITE_THROUGH,
      .src = pdsc_load_ref(program, ref), .count4 = count, .dstadd = address,
   };
   return pdsc_st32_src0_pack(program, &store);
}

static void xfb_patch_init(pdsc_program *program, const struct xfb_varyings *varyings,
                           const struct pvr_native_xfb_state *state, uint64_t *last_primitive_cursors)
{
   struct pvr_native_xfb_scratch *scratch = state->scratch;
   const uint64_t base = state->scratch_address;
   const uint64_t start_offsets = base + offsetof(struct pvr_native_xfb_scratch, start_offsets);
   pdsc_patch patches[2 + 3 * PIPE_MAX_SO_BUFFERS] = {
      {PVR_XFB_INIT_PATCH_ID_PTEMP_LD_COUNT, varyings->groups},
      {PVR_XFB_INIT_PATCH_ID_COUNTER_BUFFER_ST_SRC0,
       xfb_store(program, PVR_XFB_INIT_REF_ID_COUNTER_BUFFER_ST_SRC0,
                 start_offsets, PIPE_MAX_SO_BUFFERS)},
   };
   for (unsigned i = 0; i < PIPE_MAX_SO_BUFFERS; i++) {
      bool active = i < varyings->groups;
      unsigned binding = varyings->binding[i];
      const struct pvr_native_xfb_buffer *buffer = &state->buffers[binding];
      uint64_t counter = active ? buffer->counter : 0;
      uint64_t src = base + offsetof(struct pvr_native_xfb_scratch, persistent[i]);
      patches[2 + 3 * i] = (pdsc_patch){
         PVR_XFB_INIT_PATCH_ID_PTEMP_LD_SRC0_0 + i,
         active ? xfb_load(program, PVR_XFB_INIT_REF_ID_PTEMPS_LD_DEST_0 + i, src, 3) : 0,
      };
      patches[3 + 3 * i] = (pdsc_patch){
         PVR_XFB_INIT_PATCH_ID_COUNTER_BUFFER_LD_SRC0 + i,
         counter ? xfb_load(program, PVR_XFB_INIT_REF_ID_COUNTER_BUFFER_LD_DEST + i,
                            counter & ~UINT64_C(15), 2) : 0,
      };
      patches[4 + 3 * i] = (pdsc_patch){
         PVR_XFB_INIT_PATCH_ID_COUNTER_BUFFER_DWORD_SELECT + i,
         counter ? (counter & 15) / sizeof(uint32_t) : 4,
      };
      if (!active)
         continue;

      unsigned temp = i * PVR_XFB_PTEMP_ENTRIES_PER_VARYING * 2;
      struct pdsc_stm_src0 address = {
         .ptemp_address = pdsc_ref_ptemp64(temp),
         .ptemp_prim_needed_written = pdsc_ref_ptemp64(temp + 2),
         .address = buffer->base,
      };
      struct pdsc_stm_src3 limit = {
         .primtype = state->vertices_per_primitive,
         .vosize = state->vs->xfb_info->buffers[binding].stride / sizeof(uint32_t),
         .limit = buffer->limit,
      };
      scratch->persistent[i][0] = pdsc_stm_src0_pack(program, &address);
      const uint64_t bytes = buffer->limit - buffer->base;
      const unsigned primitive_bytes = state->vertices_per_primitive *
                                       state->vs->xfb_info->buffers[binding].stride;
      /* Keep SRC0's register selectors identical on both sides of the
       * comparison. The cursor itself occupies the low 40 bits. */
      last_primitive_cursors[i] = bytes < primitive_bytes ? 0 :
         scratch->persistent[i][0] + (bytes - primitive_bytes);
      scratch->persistent[i][1] = 0;
      scratch->persistent[i][2] = pdsc_stm_src3_pack(program, &limit);
   }
   pdsc_patch_program(program, ARRAY_SIZE(patches), patches, NULL);
}

static void xfb_patch_end(pdsc_program *program, const struct xfb_varyings *varyings,
                          const struct pvr_native_xfb_state *state)
{
   uint64_t start_offsets = state->scratch_address + offsetof(struct pvr_native_xfb_scratch, start_offsets);
   pdsc_patch patches[3 + 2 * PIPE_MAX_SO_BUFFERS] = {
      {PVR_XFB_END_PATCH_ID_COUNTER_BUFFER_LD_SRC0,
       xfb_load(program, PVR_XFB_END_REF_ID_COUNTER_BUFFER_LD_DEST, start_offsets, PIPE_MAX_SO_BUFFERS / 2)},
      {PVR_XFB_END_PATCH_ID_QUERY_RESULT_LD_SRC0,
       state->query_address ? xfb_load(program, PVR_XFB_END_REF_ID_QUERY_RESULT_LD_DEST,
                                        state->query_address, 1) : 0},
      {PVR_XFB_END_PATCH_ID_QUERY_RESULT_ST_SRC0,
       state->query_address ? xfb_store(program, PVR_XFB_END_REF_ID_QUERY_RESULT_ST_SRC0,
                                         state->query_address, 2) : 0},
   };
   for (unsigned i = 0; i < PIPE_MAX_SO_BUFFERS; i++) {
      unsigned binding = varyings->binding[i];
      uint64_t counter = i < varyings->groups ? state->buffers[binding].counter : 0;
      patches[3 + 2 * i] = (pdsc_patch){
         PVR_XFB_END_PATCH_ID_COUNTER_BUFFER_STRIDE_0 + i,
         counter ? state->vs->xfb_info->buffers[binding].stride * state->vertices_per_primitive : 0,
      };
      patches[4 + 2 * i] = (pdsc_patch){
         PVR_XFB_END_PATCH_ID_COUNTER_BUFFER_ST_SRC0 + i,
         counter ? xfb_store(program, PVR_XFB_END_REF_ID_COUNTER_BUFFER_ST_SRC0 + i, counter, 1) : 0,
      };
   }
   pdsc_patch_program(program, ARRAY_SIZE(patches), patches, NULL);
}

static bool xfb_upload_program(const pdsc_program *program, uint8_t *pds, size_t capacity,
                               size_t *cursor, uint32_t base, uint32_t packet[3],
                               bool sync, bool rasterize)
{
   size_t data_size = pdsc_program_data_size(program);
   size_t code_offset = align(data_size, ROGUE_TA_STATE_STREAM_OUT1_PDS_DATA_SIZE_UNIT_SIZE);
   size_t code_size = pdsc_program_code_size(program);
   unsigned data_units = code_offset / ROGUE_TA_STATE_STREAM_OUT1_PDS_DATA_SIZE_UNIT_SIZE;
   unsigned temp_units = DIV_ROUND_UP(pdsc_program_temps_used(program) * sizeof(uint32_t),
                                     ROGUE_TA_STATE_STREAM_OUT1_PDS_TEMP_SIZE_UNIT_SIZE);
   if (*cursor + code_offset + code_size > capacity ||
       data_units > BITFIELD_MASK(6) ||
       temp_units > BITFIELD_MASK(4))
      return false;

   memcpy(pds + *cursor, pdsc_program_data(program), data_size);
   memset(pds + *cursor + data_size, 0, code_offset - data_size);
   memcpy(pds + *cursor + code_offset, pdsc_program_code(program), code_size);
   struct ROGUE_TA_STATE_STREAM_OUT0 out0 = {
      .stream0_mem_output = !sync, .stream0_ta_output = !sync && rasterize,
   };
   struct ROGUE_TA_STATE_STREAM_OUT1 out1 = {
      .sync = sync, .pds_data_size = data_units, .pds_temp_size = temp_units,
   };
   struct ROGUE_TA_STATE_STREAM_OUT2 out2 = {
      .pds_data_addr = base + *cursor,
   };
   ROGUE_TA_STATE_STREAM_OUT0_pack(packet, &out0);
   ROGUE_TA_STATE_STREAM_OUT1_pack(packet + 1, &out1);
   ROGUE_TA_STATE_STREAM_OUT2_pack(packet + 2, &out2);
   *cursor = align(*cursor + code_offset + code_size, 64);
   return true;
}

bool pvr_native_encode_xfb(struct pvr_native_xfb_packets *packets,
                           void *pds, size_t capacity, uint32_t base,
                           const struct pvr_native_xfb_state *state)
{
   struct xfb_varyings varyings = {0};
   if (!xfb_collect_varyings(&varyings, state->vs))
      return false;

   void *mem = ralloc_context(NULL);
   if (!mem)
      return false;
   pdsc_program *init = pdsc_precomp_xfb_init_variant(mem, 0);
   pdsc_program *end = pdsc_precomp_xfb_end_variant(mem, 0);
   pdsc_finalize_program(init);
   pdsc_finalize_program(end);
   uint64_t last_primitive_cursors[PIPE_MAX_SO_BUFFERS];
   xfb_patch_init(init, &varyings, state, last_primitive_cursors);
   pdsc_program *main = pdsc_xfb_main_runtime_gen(mem, 0, varyings.groups, varyings.count,
                                                  last_primitive_cursors);
   pdsc_patch_xfb_main(main, NULL, varyings.total, varyings.dma);
   xfb_patch_end(end, &varyings, state);

   struct ROGUE_TA_STATE_HEADER header = {
      .pres_stream_out_size = true, .pres_stream_out_program = true,
   };
   ROGUE_TA_STATE_HEADER_pack(packets->begin, &header);
   packets->end[0] = packets->begin[0];

   size_t cursor = 0;
   bool ok = xfb_upload_program(init, pds, capacity, &cursor, base, packets->begin + 1, true, false) &&
             xfb_upload_program(main, pds, capacity, &cursor, base, packets->draw, false, state->rasterize) &&
             xfb_upload_program(end, pds, capacity, &cursor, base, packets->end + 1, true, false);
   ralloc_free(mem);
   return ok;
}
