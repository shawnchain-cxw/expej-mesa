/* Copyright (c) 2026 Shawn Chain */
/* SPDX-License-Identifier: MIT */
#include "pvr_native_render.h"
#include "pvr_native_xfb.h"
#include "pvr_pds.h"
#include "pvr_rogue_pds_encode.h"
#include "pipe/p_state.h"
#include "util/format/u_format.h"
#include <assert.h>
#include <math.h>
#include <stddef.h>
#include <string.h>

#define __pvr_address_type uint64_t
#define __pvr_get_address(address) (address)
#define __pvr_make_address(address) (address)
#include "csbgen/rogue/cr.h"
#include "csbgen/rogue/pbestate.h"
#include "csbgen/rogue/ppp.h"
#undef __pvr_make_address
#undef __pvr_get_address
#undef __pvr_address_type

enum { z_store_enable = 1u << 19, s_store_enable = 1u << 18, force_z_store = 1u << 2,
       z_load_enable = 1u << 15, s_load_enable = 1u << 14, force_z_load = 1u << 1 };

static bool valid_dma(uint64_t address, unsigned dwords)
{
   return dwords && dwords <= 0xfff && address && !(address & 3) &&
          address <= (UINT64_C(1) << 40) - dwords * sizeof(uint32_t);
}

static uint32_t float_bits(float value)
{
   uint32_t bits;
   memcpy(&bits, &value, sizeof(bits));
   return bits;
}

static unsigned varying_components(const struct pvr_native_varying_layout *layout)
{
   return layout->smooth + layout->flat + layout->noperspective;
}

static unsigned varying_coefficients(const struct pvr_native_varying_layout *layout)
{
   return varying_components(layout) + layout->z + layout->w + 2 * layout->point_coords;
}

static unsigned varying_data_units(const struct pvr_native_varying_layout *layout)
{
   unsigned iterators = layout->z + layout->w + layout->point_coords +
                        (layout->smooth + 3) / 4 + (layout->flat + 3) / 4 +
                        (layout->noperspective + 3) / 4;
   return (iterators + 1) / 2;
}

static int native_pbe_packmode(enum pipe_format format)
{
   static const uint8_t modes[PIPE_FORMAT_COUNT] = {
#define PBE(pipe, mode) [PIPE_FORMAT_##pipe] = ROGUE_PBESTATE_PACKMODE_##mode + 1
      PBE(R8_UNORM, U8), PBE(R8_UINT, U8), PBE(R8_SINT, S8),
      PBE(R8G8_UNORM, U8U8), PBE(R8G8_UINT, U8U8), PBE(R8G8_SINT, S8S8),
      PBE(R8_SNORM, S8), PBE(R8G8_SNORM, S8S8), PBE(R8G8B8A8_SNORM, S8S8S8S8),
      PBE(R8G8B8A8_UNORM, U8U8U8U8), PBE(B8G8R8A8_UNORM, U8U8U8U8),
      PBE(R8G8B8X8_UNORM, U8U8U8U8), PBE(B8G8R8X8_UNORM, U8U8U8U8),
      PBE(B5G6R5_UNORM, R5G6B5), PBE(B5G5R5A1_UNORM, A1R5G5B5),
      PBE(B4G4R4A4_UNORM, A4R4G4B4),
      PBE(R8G8B8A8_SRGB, U8U8U8U8), PBE(B8G8R8A8_SRGB, U8U8U8U8),
      PBE(R8G8B8A8_UINT, U8U8U8U8), PBE(R8G8B8A8_SINT, S8S8S8S8),
      PBE(R10G10B10A2_UNORM, A2R10B10G10), PBE(R10G10B10A2_UINT, U32),
      PBE(R16_UNORM, U16), PBE(R16_UINT, U16), PBE(R16_SINT, S16), PBE(R16_FLOAT, F16),
      PBE(R16G16_UNORM, U16U16), PBE(R16G16B16A16_UNORM, U16U16U16U16),
      PBE(R16_SNORM, S16), PBE(R16G16_SNORM, S16S16), PBE(R16G16B16A16_SNORM, S16S16S16S16),
      PBE(R16G16_UINT, U16U16), PBE(R16G16_SINT, S16S16), PBE(R16G16_FLOAT, F16F16),
      PBE(R16G16B16A16_UINT, U16U16U16U16), PBE(R16G16B16A16_SINT, S16S16S16S16),
      PBE(R16G16B16A16_FLOAT, F16F16F16F16),
      PBE(R32_UINT, U32), PBE(R32_SINT, S32), PBE(R32_FLOAT, F32),
      PBE(R32G32_UINT, U32U32), PBE(R32G32_SINT, S32S32), PBE(R32G32_FLOAT, F32F32),
      PBE(R32G32B32_FLOAT, F32F32F32),
      PBE(R32G32B32_UINT, U32U32U32), PBE(R32G32B32_SINT, S32S32S32),
      PBE(R32G32B32A32_UINT, U32U32U32U32), PBE(R32G32B32A32_SINT, S32S32S32S32),
      PBE(R32G32B32A32_FLOAT, F32F32F32F32),
      PBE(R11G11B10_FLOAT, F10F11F11),
#undef PBE
   };
   return (unsigned)format < ARRAY_SIZE(modes) ? modes[format] - 1 : -1;
}

bool pvr_native_render_format_supported(enum pipe_format format)
{
   return native_pbe_packmode(format) >= 0;
}

bool pvr_native_color_uses_half(enum pipe_format format)
{
   return util_format_is_srgb(format) || format == PIPE_FORMAT_R11G11B10_FLOAT ||
          format == PIPE_FORMAT_R10G10B10A2_UNORM || format == PIPE_FORMAT_R16_FLOAT ||
          format == PIPE_FORMAT_R16G16_FLOAT || format == PIPE_FORMAT_R16G16B16A16_FLOAT;
}

unsigned pvr_native_color_dwords(enum pipe_format format)
{
   unsigned bytes = pvr_native_color_uses_half(format) ?
      2 * util_format_get_nr_components(format) : util_format_get_blocksize(format);
   return DIV_ROUND_UP(bytes, sizeof(uint32_t));
}

void pvr_native_pbe_layout(uint32_t words[4], const struct pvr_native_color_surface *color,
                           unsigned clip_x, unsigned clip_y, unsigned clip_width, unsigned clip_height)
{
   bool bgra = util_format_linear(color->format) == PIPE_FORMAT_B8G8R8A8_UNORM ||
               color->format == PIPE_FORMAT_B8G8R8X8_UNORM ||
               color->format == PIPE_FORMAT_B5G6R5_UNORM ||
               color->format == PIPE_FORMAT_B4G4R4A4_UNORM ||
               color->format == PIPE_FORMAT_B5G5R5A1_UNORM;
   words[0] = (bgra ? PVR_NATIVE_PBE_BGRA : PVR_NATIVE_PBE_RGBA) |
              (util_format_is_srgb(color->format) ? 1u << 4 : 0) | /* PBE gamma conversion. */
              (color->fbc ? 1u << 3 : 0) |
              (color->fbc == PVR_NATIVE_FBC_16X4 ? 1u << 2 : 0) |
              (clip_x << 6); /* PBE minclip_x */
   words[1] = 0x02000000;
   words[2] = clip_y + clip_height - 1;
   words[3] = (clip_y << 14) | (clip_x + clip_width - 1);
   if (color->pitch) {
      unsigned pixels = color->pitch / util_format_get_blocksize(color->format);
      words[1] |= ((pixels - 1) / 2) << 2;
   } else {
      unsigned width = color->width, height = color->height;
      unsigned log_x = width > 1 ? 32 - __builtin_clz(width - 1) : 0;
      unsigned log_y = height > 1 ? 32 - __builtin_clz(height - 1) : 0;
      unsigned layout = color->depth ? ROGUE_PBESTATE_MEMLAYOUT_TWIDDLE_3D : ROGUE_PBESTATE_MEMLAYOUT_TWIDDLE_2D;
      words[1] |= layout | ((((1u << log_x) - 1) / 2) << 2);
      if (color->depth) {
         unsigned log_z = color->depth > 1 ? 32 - __builtin_clz(color->depth - 1) : 0;
         words[1] |= log_z << 20;
         words[2] |= color->slice << 14;
      }
      words[2] |= log_y << 28;
      words[3] |= log_x << 28;
   }
}

void pvr_native_clip_draw_writeback(struct pvr_native_draw_streams *streams,
                                    const struct pvr_native_color_surface *color,
                                    const struct pipe_scissor_state *clip)
{
   pvr_native_pbe_layout(&streams->fragment[14], color, clip->minx, clip->miny,
                         clip->maxx - clip->minx, clip->maxy - clip->miny);
   memcpy(&streams->partial_fragment[14], &streams->fragment[14], 4 * sizeof(uint32_t));
}

static uint32_t native_pbe_state_word1(uint64_t address, enum pipe_format format,
                                       unsigned mrt, unsigned source)
{
   /* Release the tile partition even when there is no color store. */
   struct ROGUE_PBESTATE_STATE_WORD1 state = {
      .address_high = address,
      .emptytile = !address,
      .mrt_index = mrt,
      .source_pos = source,
      .source_format = address && !pvr_native_color_uses_half(format) ?
         ROGUE_PBESTATE_SOURCE_FORMAT_8_PER_CHANNEL : ROGUE_PBESTATE_SOURCE_FORMAT_F16_PER_CHANNEL,
      .norm = address && !util_format_is_pure_integer(format) && !util_format_is_float(format),
      .packmode = address ? native_pbe_packmode(format) : ROGUE_PBESTATE_PACKMODE_U8U8U8U8,
   };
   uint32_t word;
   ROGUE_PBESTATE_STATE_WORD1_pack(&word, &state);
   return word;
}

uint32_t pvr_native_pbe_state_word1(uint64_t address, enum pipe_format format)
{
   return native_pbe_state_word1(address, format, 0, 0);
}

bool pvr_native_encode_render_eot(uint8_t usc[PVR_NATIVE_RENDER_EOT_BYTES],
                                   uint32_t task[PVR_NATIVE_RENDER_EOT_DATA_WORDS],
                                   uint64_t target, enum pipe_format format, uint32_t usc_offset)
{
   if (target >= (UINT64_C(1) << 40) || (target & 3) ||
       !usc_offset || (usc_offset & 3))
      return false;

   /* BXM: two MOV-immediate groups into r0/r1, then EMITPIX with FREEP. */
   static const uint8_t emit[PVR_NATIVE_RENDER_EOT_BYTES] = {
      0x86, 0x92, 0x40, 0x13, 0, 0, 0, 0, 0x00, 0x00, 0x40, 0xff,
      0x86, 0x92, 0x40, 0x13, 0, 0, 0, 0, 0x00, 0x00, 0x41, 0xff,
      0x48, 0xa0, 0x80, 0xc2, 0xc1, 0x40, 0x00, 0x40, 0x00, 0x00, 0xf3, 0xff,
   };
   uint32_t pbe_lo = (uint32_t)(target >> 2);
   uint32_t pbe_hi = pvr_native_pbe_state_word1(target, format);
   memcpy(usc, emit, sizeof(emit));
   memcpy(usc + 4, &pbe_hi, sizeof(pbe_hi));
   memcpy(usc + 16, &pbe_lo, sizeof(pbe_lo));
   /* The kernel's static pixel-event PDS program reads the DOUTU task. */
   task[0] = usc_offset;
   task[1] = 0x8; /* One unit of four USC temporaries. */
   task[2] = task[3] = 0;
   return true;
}

static bool native_encode_mrt_eot(void *code, uint32_t task[PVR_NATIVE_RENDER_EOT_DATA_WORDS],
                                   const struct pvr_native_draw_info *info)
{
   const struct pvr_native_eot_template *program = info->mrt_eot;
   memcpy(code, program->binary, program->size);
   unsigned mrt = 0;
   for (unsigned slot = 0; slot < PVR_NATIVE_COLOR_ATTACHMENTS; slot++) {
      const struct pvr_native_color_surface *color = &info->colors[slot];
      if (!color->address)
         continue;
      if (color->address >= (UINT64_C(1) << 40) || (color->address & 3))
         return false;
      uint32_t state[2] = {
         (uint32_t)(color->address >> 2),
         native_pbe_state_word1(color->address, color->format, mrt, info->color_layout->offsets[slot]),
      };
      for (unsigned i = 0; i < ARRAY_SIZE(state); i++)
         memcpy((uint8_t *)code + program->offsets[mrt][i], &state[i], sizeof(state[i]));
      mrt++;
   }
   task[0] = info->eot_usc;
   task[1] = ((program->temps + 3) / 4) << 3;
   task[2] = task[3] = 0;
   return true;
}

unsigned pvr_native_encode_ppp(struct pvr_native_ppp *ppp, unsigned width, unsigned height,
                                uint32_t shader, uint32_t uniform_code, uint32_t uniform_data,
                                uint32_t varying_data, const struct pvr_native_varying_layout *layout)
{
   unsigned components = varying_components(layout);
   unsigned coefficients = varying_coefficients(layout);
   if (!width || width > 8192 || !height || height > 8192 ||
       !shader || !uniform_code || !uniform_data ||
       ((shader | uniform_code | uniform_data | varying_data) & 15) ||
       components > PVR_NATIVE_SMOOTH_COMPONENTS ||
       (varying_data != 0) != (coefficients != 0))
      return 0;

   uint32_t x = float_bits(width * 0.5f), y = float_bits(height * 0.5f);
   *ppp = (struct pvr_native_ppp){
      .draw = {
         0x007f0e67, /* TA_STATE_HEADER: ISP, PDS, viewport, outputs and stream out. */
         0x00050000, /* ISPCTL: front and back, scissor enabled. */
         0x002e0f00, /* ISPA: depth write disabled and compare always. */
         0x0e000000, /* ISPB: stencil disabled. */
         0,          /* ISPDBSC: scissor entry zero. */
         shader, uniform_code,
         0x00800000, /* PDS_SIZEINFO1: one uniform data unit. */
         0x00804000, /* PDS_SIZEINFO2: one shared unit, triangle merge disabled. */
         uniform_data,
         0x80000000 | ((width + 15) / 16 - 1), (height + 15) / 16 - 1,
         x, x, y, y, 0, 0x3f800000,
         float_bits(1.0e-13f), /* W clamp. */
         4u << 24, /* OUTPUT_SEL: XYZW. */
         0, 0, 0,  /* No varyings. */
         0x6a0,    /* PPP_CTRL: triangle output, clip, W clamp and no culling. */
         0,        /* Stream out disabled. */
      },
      .terminate = {1u << 25, (((width + 31) / 32 - 1) << 18) | ((height + 31) / 32 - 1), 0},
      .scissor = {width, height},
   };
   if (!coefficients)
      return PVR_NATIVE_PPP_WORDS - 1;

   /* PDS varying base precedes the uniform-data base. Each interpolated
    * component occupies four coefficient registers.
    */
   const unsigned usc_varying_size =
      DIV_ROUND_UP(coefficients * 4, ROGUE_TA_STATE_PDS_SIZEINFO1_USC_VARYINGSIZE_UNIT_SIZE);
   memmove(&ppp->draw[10], &ppp->draw[9], 16 * sizeof(uint32_t));
   ppp->draw[0] |= 1u << 7;
   ppp->draw[7] |= (varying_data_units(layout) << 10) | (usc_varying_size << 4) | 1;
   ppp->draw[9] = varying_data;
   ppp->draw[20] = ((4 + components) << 24) | ((uint32_t)layout->w << 16) |
                   ((uint32_t)layout->z << 21);
   ppp->draw[21] = layout->smooth | (layout->flat << 8) | (layout->noperspective << 16);
   return PVR_NATIVE_PPP_WORDS;
}

bool pvr_native_encode_varying(struct pvr_native_varying *varying,
                               const struct pvr_native_varying_layout *layout)
{
   if (!varying_coefficients(layout) || varying_components(layout) > PVR_NATIVE_SMOOTH_COMPONENTS ||
       layout->provoking_vertex > 2)
      return false;
   unsigned position_iterators = layout->z + layout->w;
   *varying = (struct pvr_native_varying){0};
   uint32_t *code = varying->words + varying_data_units(layout) * 4;
   unsigned iterator = 0;

   /* The hardware provides reciprocal W before Z; the compiler allocates
    * their coefficient registers in Z, W order.
    */
   for (; iterator < position_iterators; ++iterator) {
      unsigned offset = layout->z && layout->w && !iterator ? 2 : 0;
      varying->words[iterator * 2] = 0x03000000 | (offset << 8) | offset;
      varying->words[iterator * 2 + 1] = iterator << 22;
      code[iterator] = 0xf0000004 | (iterator << 8);
   }
   if (layout->point_coords) {
      /* The point sprite supplies U and V without consuming vertex outputs. */
      varying->words[iterator * 2] = 0x03840000;
      varying->words[iterator * 2 + 1] = position_iterators << 22;
      code[iterator] = 0xf0000004 | (iterator << 8);
      iterator++;
   }
   const struct {
      unsigned components;
      uint32_t control;
   } modes[] = {
      {layout->smooth, 0x03010000}, /* Gouraud, perspective */
      {layout->flat, layout->provoking_vertex << 24},
      {layout->noperspective, 0x03000000}, /* Gouraud, linear */
   };
   unsigned coefficient = position_iterators + 2 * layout->point_coords;
   unsigned offset = 2 * position_iterators;
   for (unsigned mode = 0; mode < sizeof(modes) / sizeof(modes[0]); ++mode) {
      for (unsigned remaining = modes[mode].components; remaining; ++iterator) {
         unsigned count = remaining > 4 ? 4 : remaining;
         varying->words[iterator * 2] =
            modes[mode].control | ((count - 1) << 18) | (offset << 8) | offset;
         varying->words[iterator * 2 + 1] = coefficient << 22;
         code[iterator] = 0xf0000004 | (iterator << 8);
         coefficient += count;
         offset += 2 * count;
         remaining -= count;
      }
   }
   varying->words[iterator * 2 - 1] |= 1u << 31;
   code[iterator - 1] |= 1u << 26;
   return true;
}

bool pvr_native_encode_vertex_fetch(struct pvr_native_vertex_fetch *fetch,
                                     const struct pvr_native_vertex_stream *streams, unsigned stream_count,
                                     uint32_t usc_offset,
                                     unsigned usc_temps)
{
   if (stream_count > PVR_NATIVE_VERTEX_STREAMS ||
       !usc_offset || (usc_offset & 3) || usc_temps > 63 * 4)
      return false;

   fetch->code_dwords = stream_count + 2;
   fetch->data_dwords = stream_count ? stream_count * 8 : 2;
   fetch->temps = 2;
   memset(fetch->data, 0, align(fetch->data_dwords, 4) * sizeof(uint32_t));
   fetch->data[0] = usc_offset;
   fetch->data[1] = ((usc_temps + 3) / 4) << 3;
   unsigned dest = 0;
   for (unsigned i = 0; i < stream_count; i++) {
      const struct pvr_native_vertex_stream *stream = &streams[i];
      if (!valid_dma(stream->address, stream->dwords) ||
          stream->dwords > PVR_NATIVE_VERTEX_INPUT_DWORDS - dest || (stream->stride & 3))
         return false;
      const unsigned stride = i ? i * 8 : 3;
      const unsigned base = i ? i * 8 + 2 : 4;
      const unsigned control = base + 2;
      fetch->data[stride] = stream->stride;
      fetch->data[base] = (uint32_t)stream->address;
      fetch->data[base + 1] = (uint32_t)(stream->address >> 32);
      fetch->data[control] = (dest << 13) | stream->dwords;
      if (i + 1 == stream_count)
         fetch->data[control] |= 1u << 31;
      /* DDMAD: vertex index times stride, plus the stream base.
       * A zero stride fetches the same attribute for every vertex.
       */
      fetch->code[i] = 0xe0000000 | (stride << 18) | ((base / 2) << 6) | (control / 2);
      dest += stream->dwords;
   }
   fetch->code[stream_count] = 0xfc000002; /* DOUTU starts the shader using c0. */
   fetch->code[stream_count + 1] = 0xd3000000; /* HALT covers an inactive lane. */
   return true;
}

static bool pvr_native_encode_instanced_fetch(struct pvr_native_vertex_fetch *fetch,
                                               const struct pvr_native_draw_info *draw)
{
   struct pvr_pds_vertex_dma dmas[PVR_NATIVE_VERTEX_STREAMS];
   unsigned dest = 0;
   for (unsigned i = 0; i < draw->stream_count; i++) {
      const struct pvr_native_vertex_stream *stream = &draw->streams[i];
      if (!valid_dma(stream->address, stream->dwords))
         return false;
      dmas[i] = (struct pvr_pds_vertex_dma){
         .binding_index = i,
         .destination = dest,
         .size_in_dwords = stream->dwords,
         .attrib_size_in_bytes = stream->dwords * sizeof(uint32_t),
         .stride = stream->stride,
         .flags = stream->divisor ? PVR_PDS_VERTEX_DMA_FLAGS_INSTANCE_RATE : 0,
         .divisor = MAX2(stream->divisor, 1),
      };
      dest += stream->dwords;
   }

   struct pvr_pds_vertex_primary_program_input input = {
      .dma_list = dmas, .dma_count = draw->stream_count,
      .robust_zero_address = draw->robust_vertex_fetch ? draw->vertex_zero_address : 0,
   };
   if (draw->vertex_id_register >= 0) {
      input.flags |= PVR_PDS_VERTEX_FLAGS_VERTEX_ID_REQUIRED;
      input.vertex_id_register = draw->vertex_id_register;
   }
   if (draw->instance_id_register >= 0) {
      input.flags |= PVR_PDS_VERTEX_FLAGS_INSTANCE_ID_REQUIRED;
      if (draw->draw_instance)
         input.flags |= PVR_PDS_VERTEX_FLAGS_BASE_INSTANCE_VARIANT;
      input.instance_id_register = draw->instance_id_register;
   }
   if (draw->geometry) {
      input.flags |= PVR_PDS_VERTEX_FLAGS_UVS_INDEX_REQUIRED;
      input.uvs_index_register = draw->geometry->vs_uvs_index;
   }
   pvr_pds_setup_doutu(&input.usc_task_control, 0, draw->vertex_temps,
                       PVR_ROGUE_PDSINST_DOUT_FIELDS_DOUTU_SAMPLE_RATE_INSTANCE, false);

   /* Include the bounds and zero-address constants for robust DMA. */
   uint8_t entries[PVR_NATIVE_VERTEX_STREAMS *
                   (sizeof(struct pvr_const_map_entry_robust_vertex_attribute_address) +
                    sizeof(struct pvr_const_map_entry_vertex_attribute_stride) +
                    sizeof(struct pvr_pds_const_map_entry_vertex_attr_ddmadt_oob_buffer_size) +
                    4 * sizeof(struct pvr_const_map_entry_literal32)) +
                   9 * sizeof(struct pvr_const_map_entry_literal32) +
                   sizeof(struct pvr_const_map_entry_base_instance) +
                   sizeof(struct pvr_const_map_entry_doutu_address)];
   struct pvr_pds_info info = {
      .entries = (struct pvr_const_map_entry *)entries,
      .entries_size_in_bytes = sizeof(entries),
   };
   pvr_pds_generate_vertex_primary_program(&input, NULL, &info, draw->robust_vertex_fetch, draw->device);
   if (info.code_size_in_dwords > ARRAY_SIZE(fetch->code) ||
       info.data_size_in_dwords > ARRAY_SIZE(fetch->data))
      return false;
   pvr_pds_generate_vertex_primary_program(&input, fetch->code, &info, draw->robust_vertex_fetch, draw->device);
   memset(fetch->data, 0, align(info.data_size_in_dwords, 4) * sizeof(uint32_t));

   const uint8_t *next = entries;
   for (unsigned i = 0; i < info.entry_count; i++) {
      const struct pvr_const_map_entry *entry = (const void *)next;
      uint32_t *constant = fetch->data + entry->const_offset;
      switch (entry->type) {
      case PVR_PDS_CONST_MAP_ENTRY_TYPE_BASE_INSTANCE:
         *constant = draw->draw_instance;
         next += sizeof(struct pvr_const_map_entry_base_instance);
         break;
      case PVR_PDS_CONST_MAP_ENTRY_TYPE_LITERAL32: {
         const struct pvr_const_map_entry_literal32 *literal = (const void *)next;
         *constant = literal->literal_value;
         next += sizeof(*literal);
         break;
      }
      case PVR_PDS_CONST_MAP_ENTRY_TYPE_DOUTU_ADDRESS: {
         const struct pvr_const_map_entry_doutu_address *doutu = (const void *)next;
         uint64_t address = 0;
         pvr_set_usc_execution_address64(&address, draw->vertex_usc);
         address |= doutu->doutu_control;
         memcpy(constant, &address, sizeof(address));
         next += sizeof(*doutu);
         break;
      }
      case PVR_PDS_CONST_MAP_ENTRY_TYPE_VERTEX_ATTRIBUTE_ADDRESS: {
         const struct pvr_const_map_entry_vertex_attribute_address *attrib = (const void *)next;
         uint64_t address = draw->streams[attrib->binding_index].address + attrib->offset;
         memcpy(constant, &address, sizeof(address));
         next += sizeof(*attrib);
         break;
      }
      case PVR_PDS_CONST_MAP_ENTRY_TYPE_VERTEX_ATTRIBUTE_STRIDE: {
         const struct pvr_const_map_entry_vertex_attribute_stride *attrib = (const void *)next;
         *constant = draw->streams[attrib->binding_index].stride;
         next += sizeof(*attrib);
         break;
      }
      case PVR_PDS_CONST_MAP_ENTRY_TYPE_ROBUST_VERTEX_ATTRIBUTE_ADDRESS: {
         const struct pvr_const_map_entry_robust_vertex_attribute_address *attrib = (const void *)next;
         uint64_t address = draw->streams[attrib->binding_index].address;
         memcpy(constant, &address, sizeof(address));
         next += sizeof(*attrib);
         break;
      }
      case PVR_PDS_CONST_MAP_ENTRY_TYPE_VERTEX_ATTR_DDMADT_OOB_BUFFER_SIZE: {
         const struct pvr_pds_const_map_entry_vertex_attr_ddmadt_oob_buffer_size *bounds = (const void *)next;
         const struct pvr_native_vertex_stream *stream = &draw->streams[bounds->binding_index];
         /* The fallback reads the zero buffer with index zero. */
         const unsigned size = MAX2(stream->size, stream->dwords * 4);
         *constant = (PVR_ROGUE_PDSINST_DDMAD_FIELDS_SRC3_TEST_EN |
                      ((uint64_t)size << PVR_ROGUE_PDSINST_DDMAD_FIELDS_SRC3_MSIZE_SHIFT)) >> 32;
         next += sizeof(*bounds);
         break;
      }
      default:
         return false;
      }
   }
   fetch->data_dwords = info.data_size_in_dwords;
   fetch->code_dwords = info.code_size_in_dwords;
   fetch->temps = info.temps_required;
   return true;
}

bool pvr_native_encode_vdm_indices(uint32_t *draw, uint64_t terminate_ppp,
                                  uint32_t vertex_count, uint64_t indices, unsigned index_size,
                                  int32_t index_bias, enum pvr_native_topology topology, uint32_t instance_count,
                                  unsigned *tail)
{
   unsigned min_vertices = pvr_native_min_vertices(topology);
   if (!valid_dma(terminate_ppp, 3) || !min_vertices || !instance_count ||
       vertex_count < min_vertices || (topology == PVR_NATIVE_TRI_LIST && vertex_count % 3) ||
       (topology == PVR_NATIVE_LINE_LIST && vertex_count % 2) ||
       (!indices && index_size) ||
       (indices && ((index_size != 1 && index_size != 2 && index_size != 4) ||
                    (indices & (index_size - 1)) ||
                    indices > (UINT64_C(1) << 40) - (uint64_t)vertex_count * index_size)))
      return false;

   draw[0] = 0x68000000 | (topology << 8); /* INDEX_LIST: explicit count. */
   unsigned word = 1;
   if (indices) {
      unsigned encoding = index_size >> 1;
      draw[0] |= (1u << 28) | (encoding << 17) | (uint32_t)(indices >> 32);
      draw[word++] = (uint32_t)indices;
   }
   draw[word++] = vertex_count;
   if (instance_count > 1) {
      draw[0] |= 1u << 26;
      draw[word++] = instance_count - 1;
   }
   if (index_bias) {
      draw[0] |= 1u << 25;
      draw[word++] = (uint32_t)index_bias;
   }
   *tail = word;
   draw[word++] = (3u << 8) | (uint32_t)(terminate_ppp >> 32);
   draw[word++] = (uint32_t)terminate_ppp;
   draw[word] = 0xc0000000; /* STREAM_TERMINATE */
   return true;
}

unsigned pvr_native_encode_geometry_pds(struct pvr_native_geometry_pds *pds,
                                        uint32_t usc_offset, unsigned usc_temps,
                                        unsigned vertex_dwords, unsigned vertices,
                                        bool primitive_id)
{
   if (!usc_offset || (usc_offset & 3) || !vertex_dwords || vertex_dwords > UINT8_MAX ||
       vertices < 1 || vertices > 6 || vertices == 5 ||
       DIV_ROUND_UP(usc_temps, 4) > PVR_ROGUE_PDSINST_DOUT_FIELDS_DOUTU_TEMPS_MASK)
      return 0;

   struct pvr_pds_usc_task_control task;
   pvr_pds_setup_doutu(&task, usc_offset, usc_temps,
                      PVR_ROGUE_PDSINST_DOUT_FIELDS_DOUTU_SAMPLE_RATE_INSTANCE, false);

   *pds = (struct pvr_native_geometry_pds){0};
   pds->data[0] = (uint32_t)task.src0;
   pds->data[1] = (uint32_t)(task.src0 >> 32);
   const bool power_of_two_stride = util_is_power_of_two_nonzero(vertex_dwords);
   const unsigned mask_base = power_of_two_stride ? 2 : 6;
   if (!power_of_two_stride)
      pds->data[4] = vertex_dwords;
   for (unsigned i = 0; i < MIN2(vertices, 4); i++)
      pds->data[mask_base + i] = (uint32_t)UINT8_MAX << (8 * i);

   unsigned next_data = mask_base + MIN2(vertices, 4);
   unsigned next_code = 0;
   if (primitive_id) {
      /* Primitive assembly places the ID in the upper dword of t0.64. */
      pds->data[next_data] = PVR_ROGUE_PDSINST_DOUT_FIELDS_DOUTW_SRC1_BSIZE_UPPER;
      pds->code[next_code++] = pvr_pds_inst_encode_dout(
         0, 0, next_data++, PVR_ROGUE_PDSINST_REGS64_TEMP64_LOWER,
         PVR_ROGUE_PDSINST_DSTDOUT_DOUTW);
   }

   const unsigned address_temp = 10;
   const unsigned temp32 = PVR_ROGUE_PDSINST_REGS32_TEMP32_LOWER;
   const unsigned temp64 = PVR_ROGUE_PDSINST_REGS64_TEMP64_LOWER;
   for (unsigned i = 0; i < vertices; i++) {
      /* VDM packs four UVS indices per input word, beginning at t2. */
      const unsigned lane = i % 4;
      const int shift = (power_of_two_stride ? util_logbase2(vertex_dwords) : 0) - 8 * (int)lane;
      pds->code[next_code++] = pvr_pds_inst_encode_sftlp32(
         1, 0, PVR_ROGUE_PDSINST_LOP_AND, 2 + i / 4, mask_base + lane,
         shift & 0x3f, address_temp);
      if (!power_of_two_stride) {
         pds->code[next_code++] = pvr_rogue_inst_encode_mad(
            0, 0, 0, 4, temp32 + address_temp, 1, address_temp / 2);
      }
      pds->data[next_data] = (i + primitive_id) << PVR_ROGUE_PDSINST_DOUT_FIELDS_DOUTW_SRC1_AO_SHIFT;
      if (i + 1 == vertices)
         pds->data[next_data] |= PVR_ROGUE_PDSINST_DOUT_FIELDS_DOUTW_SRC1_LAST_EN;
      pds->code[next_code++] = pvr_pds_inst_encode_dout(
         0, 0, next_data++, temp64 + address_temp / 2, PVR_ROGUE_PDSINST_DSTDOUT_DOUTW);
   }

   pds->code[next_code++] = pvr_pds_inst_encode_dout(
      1, 1, 0, 0, PVR_ROGUE_PDSINST_DSTDOUT_DOUTU);
   pds->code[next_code] = pvr_pds_inst_encode_halt(0);
   return DIV_ROUND_UP(next_data, 4);
}

bool pvr_native_encode_vdm_draw(uint32_t draw[PVR_NATIVE_VDM_DRAW_WORDS],
                                uint64_t ppp, unsigned ppp_words, uint64_t terminate_ppp,
                                uint32_t fetch_code, uint32_t fetch_data, unsigned fetch_dwords, unsigned fetch_temps,
                                unsigned vertex_inputs,
                                unsigned vertex_outputs, uint32_t vertex_count, uint64_t indices,
                                unsigned index_size, int32_t index_bias, enum pvr_native_topology topology,
                                uint32_t instance_count, const uint32_t *cut_index,
                                const uint32_t geometry_state[PVR_NATIVE_VDM_GS_WORDS],
                                unsigned geometry_vs_common_units, unsigned *tail)
{
   const unsigned state_words = 7 + (cut_index != NULL) +
                                (geometry_state ? PVR_NATIVE_VDM_GS_WORDS : 0);
   if (!ppp_words || ppp_words > 255 || !valid_dma(ppp, ppp_words) ||
       !fetch_code || !fetch_data || (fetch_code & 15) || (fetch_data & 15) ||
       !fetch_dwords || fetch_dwords > PVR_NATIVE_VERTEX_STREAMS * 8 ||
       fetch_temps > 15 * 4 || vertex_inputs > PVR_NATIVE_VERTEX_INPUT_DWORDS + 2 + (geometry_state != NULL) || vertex_outputs < 4 ||
       vertex_outputs > 4 + PVR_NATIVE_SMOOTH_COMPONENTS + 8 + (topology == PVR_NATIVE_POINT_LIST) ||
       !pvr_native_encode_vdm_indices(draw + state_words, terminate_ppp, vertex_count, indices,
                                      index_size, index_bias, topology, instance_count, tail))
      return false;

   draw[0] = (ppp_words << 8) | (uint32_t)(ppp >> 32);
   draw[1] = (uint32_t)ppp;
   /* BXM-4-64 reserves five more dwords per rasterized vertex in the UVS. */
   unsigned cam = vertex_outputs < 9 ? 31 : vertex_outputs < 15 ? 15 : vertex_outputs < 23 ? 11 : 7;
   unsigned instances = 4;
   if (vertex_outputs < 15)
      instances = 16;
   else if (vertex_outputs < 23)
      instances = 12;
   else if (vertex_outputs < 39)
      instances = 8;
   if (geometry_state) {
      /* The GS path uses a 64-entry CAM and shares the geometry
       * allocation limit instead of using the VS-only task limit. */
      cam = 63;
      instances = 0;
   }
   draw[2] = 0x4c000000 | (cam << 7);
   unsigned word = 3;
   if (cut_index) {
      draw[2] |= (1u << 28) | (1u << 5); /* VDM_STATE0: cut index present and enabled. */
      draw[word++] = *cut_index;
   }
   draw[word++] = fetch_data;
   draw[word++] = fetch_code;
   draw[word++] = vertex_outputs;
   draw[word++] = (instances << 25) | (((fetch_temps + 3) / 4) << 6) |
                  (((vertex_inputs + 3) / 4) << 10) | ((fetch_dwords + 3) / 4);
   if (geometry_state) {
      draw[word - 1] |= geometry_vs_common_units << 16;
      draw[2] |= (1u << 23) | (1u << 3) | (2u << 1); /* GS and last provoking vertex. */
      memcpy(draw + word, geometry_state, PVR_NATIVE_VDM_GS_WORDS * sizeof(*draw));
   }
   *tail += state_words;
   return true;
}

bool pvr_native_encode_shared_upload(struct pvr_native_shared_upload *upload,
                                     uint32_t code_offset, uint32_t data_offset,
                                     uint64_t vertex, unsigned vertex_dwords,
                                     uint64_t fragment, unsigned fragment_dwords)
{
   if (!valid_dma(vertex, vertex_dwords) ||
       (fragment_dwords ? !valid_dma(fragment, fragment_dwords) : fragment != 0) ||
       vertex_dwords + fragment_dwords > 0x1ff * 16 ||
       !code_offset || !data_offset || (code_offset & 15) || (data_offset & 15))
      return false;

   *upload = (struct pvr_native_shared_upload){
      /* PDS_STATE: all USCs, common-store units of 16 dwords, two data units. */
      .vdm = {0x20000002 | (((vertex_dwords + fragment_dwords + 15) / 16) << 16),
              data_offset, code_offset},
      /* DOUTD c0/c4 and c1/c5. The second DMA terminates the program. */
      .code = {0xf0040000, 0xf4050100},
      .data = {(uint32_t)vertex, (uint32_t)(vertex >> 32),
               (uint32_t)fragment, (uint32_t)(fragment >> 32),
               0x10000000 | vertex_dwords,
               0x90000000 | (vertex_dwords << 13) | fragment_dwords},
   };
   if (!fragment_dwords) {
      upload->vdm[0] -= 1; /* One data unit for a single DOUTD. */
      upload->code[0] = 0xf4020000;
      upload->code[1] = 0;
      upload->data[2] = 0x90000000 | vertex_dwords;
      upload->data[4] = upload->data[5] = 0;
   }
   return true;
}

bool pvr_native_encode_pixel_program(struct pvr_native_pixel_program *program,
                                       uint32_t usc_offset, unsigned usc_temps,
                                       uint64_t uniforms, unsigned uniform_dwords)
{
   if (!usc_offset || (usc_offset & 3) || usc_temps > 63 * 4 ||
       !valid_dma(uniforms, uniform_dwords))
      return false;
   *program = (struct pvr_native_pixel_program){
      .shader = {usc_offset, ((usc_temps + 3) / 4) << 3, [8] = 0xf4000002},
      .uniform_code = {0xf4020000, 0xd3000000},
      .uniform_data = {(uint32_t)uniforms, (uint32_t)(uniforms >> 32), 0x90000000 | uniform_dwords},
   };
   return true;
}

void pvr_native_upload_background_shader(void *usc)
{
   /* Move packed RGBA from sh0 to po0 for untouched pixels. */
   static const uint8_t code[] = {
      0x38, 0x8a, 0x80, 0x87, 0x80, 0x08, 0x00, 0x00,
      0x00, 0x20, 0xf3, 0xff, 0xff, 0xff, 0xff, 0xff,
   };
   memcpy(usc, code, sizeof(code));
}

bool pvr_native_encode_geometry(uint32_t stream[PVR_NATIVE_GEOMETRY_WORDS],
                                uint64_t vdm, uint64_t border_table,
                                unsigned region_stride, unsigned shared_dwords)
{
   const unsigned max_shared_dwords = 0x1ff * 16;
   if (!vdm || !border_table || (vdm & 3) || (border_table & 3) ||
       vdm >= (UINT64_C(1) << 40) || border_table >= (UINT64_C(1) << 40) ||
       shared_dwords > max_shared_dwords || region_stride / 4096 > 0x7ff)
      return false;

   stream[0] = PVR_NATIVE_GEOMETRY_WORDS * sizeof(*stream); /* KMD_STREAM_HDR */
   stream[1] = 0;
   stream[2] = (uint32_t)vdm; /* CR_VDM_CTRL_STREAM_BASE */
   stream[3] = (uint32_t)(vdm >> 32);
   stream[4] = (uint32_t)(border_table >> 2); /* CR_TPU_BORDER_COLOUR_TABLE_VDM */
   stream[5] = (uint32_t)(border_table >> 34);
   stream[6] = 0x202; /* CR_PPP_CTRL.wclampen and .fixed_point_format */
   stream[7] = (1u << 17) | (region_stride / 4096); /* CR_TE_PSG.completeonterminate */
   stream[8] = (1u << 29) | (((shared_dwords + 15) / 16) << 16); /* VDMCTRL_PDS_STATE0 */
   stream[9] = 0; /* KMD_STREAM_VIEW_IDX */
   return true;
}

static unsigned depth_extent(unsigned size)
{
   unsigned extent = 32; /* Two 16-pixel tiles for the ISP depth extent. */
   while (extent < size)
      extent *= 2;
   return extent;
}

uint32_t pvr_native_depth_size(enum pipe_format format, unsigned width, unsigned height)
{
   if (!width || width > 8192 || !height || height > 8192)
      return 0;
   return depth_extent(width) * depth_extent(height) * util_format_get_blocksize(format);
}

bool pvr_native_encode_fragment_zs(uint32_t stream[PVR_NATIVE_FRAGMENT_WORDS],
                                   uint64_t address, unsigned width, unsigned height, unsigned samples,
                                   enum pipe_format format, uint64_t clear, bool load, bool compressed)
{
   bool separate_stencil = format == PIPE_FORMAT_S8_UINT;
   bool packed = pvr_native_zs_packed(format);
   bool floating = pvr_native_zs_float(format);
   uint32_t size = pvr_native_depth_size(format, width, height) * samples;
   if (!size || !address || (address & 63) ||
       address > (UINT64_C(1) << 40) - size)
      return false;

   uint64_t x = depth_extent(width) / 16 * (samples == 4 ? 2 : 1) - 1;
   uint64_t y = depth_extent(height) / 16 * (samples > 1 ? 2 : 1) - 1;
   /* A clear initializes the background. Subsequent jobs load the surface. */
   uint64_t zls = (y << 27) | (1u << 17) | (1u << 13) | (x << 3) | force_z_store;
   if (compressed) {
      if (format != PIPE_FORMAT_Z24X8_UNORM || samples != 1 || (address & 255))
         return false;
      /* FB_STOREEN and FB_LOADEN select the encoding for enabled transfers,
       * including depth loads following a partial render. */
      zls |= BITFIELD_BIT(22) | BITFIELD_BIT(21);
   }
   if (separate_stencil || packed) {
      zls |= s_store_enable;
      if (load)
         zls |= s_load_enable | force_z_load;
      stream[12] = (uint32_t)address | separate_stencil; /* CR_ISP_STENCIL_LOAD_BASE.enable */
      stream[13] = (uint32_t)(address >> 32);
      unsigned shift = separate_stencil ? 0 : floating ? 32 : 24;
      stream[86] = (stream[86] & ~0xffu) | ((clear >> shift) & 0xff);
   }
   if (!separate_stencil) {
      enum ROGUE_CR_ZLS_FORMAT_TYPE zls_format = format == PIPE_FORMAT_Z16_UNORM ?
         ROGUE_CR_ZLS_FORMAT_TYPE_16BITINT : !floating ? ROGUE_CR_ZLS_FORMAT_TYPE_24BITINT :
         packed ? ROGUE_CR_ZLS_FORMAT_TYPE_F64Z : ROGUE_CR_ZLS_FORMAT_TYPE_F32Z;
      zls |= (zls_format << 25) | (zls_format << 23) | z_store_enable;
      if (load)
         zls |= z_load_enable | force_z_load;
      stream[10] = (uint32_t)address;
      stream[11] = (uint32_t)(address >> 32);
      stream[85] = floating ? (uint32_t)clear : clear & 0xffffffu;
      if (!floating)
         stream[88] |= 1u << 20; /* Integer depth bias. */
   }
   stream[8] = (uint32_t)zls;
   stream[9] = (uint32_t)(zls >> 32);
   stream[88] |= 1u << 17; /* Process empty tiles for attachment initialization. */
   stream[93] = size; /* zls_stride */
   return true;
}

void pvr_native_discard_fragment_zs(uint32_t stream[PVR_NATIVE_FRAGMENT_WORDS])
{
   stream[8] &= ~(z_store_enable | s_store_enable | force_z_store);
}

bool pvr_native_encode_fragment(uint32_t stream[PVR_NATIVE_FRAGMENT_WORDS],
                                const struct pvr_native_fragment_info *info)
{
   if (!info->scissor_table || !info->border_table ||
       (info->scissor_table & 3) || (info->border_table & 3) ||
       (info->depth_bias_table && !valid_dma(info->depth_bias_table, 3)) ||
       info->scissor_table >= (UINT64_C(1) << 40) || info->border_table >= (UINT64_C(1) << 40) ||
       !info->width || info->width > 8192 || !info->height || info->height > 8192 ||
       info->color_dwords > PVR_NATIVE_COLOR_OUTPUT_DWORDS || (info->eot_data_offset & 15))
      return false;
   memset(stream, 0, PVR_NATIVE_FRAGMENT_WORDS * sizeof(*stream));
   stream[0] = PVR_NATIVE_FRAGMENT_WORDS * sizeof(*stream); /* KMD_STREAM_HDR */
   stream[2] = (uint32_t)info->scissor_table;
   stream[3] = (uint32_t)(info->scissor_table >> 32);
   stream[4] = (uint32_t)info->depth_bias_table;
   stream[5] = (uint32_t)(info->depth_bias_table >> 32);
   stream[6] = (uint32_t)info->visibility; /* CR_ISP_OCLQRY_BASE */
   stream[7] = (uint32_t)(info->visibility >> 32);
   if (!info->depth_only) {
      unsigned mrt = 0;
      for (unsigned i = 0; i < PVR_NATIVE_COLOR_ATTACHMENTS; i++) {
         const struct pvr_native_color_surface *color = &info->colors[i];
         if (!color->address)
            continue;
         unsigned cpp = util_format_get_blocksize(color->format);
         if (color->width < info->width || color->width > 8192 ||
             color->height < info->height || color->height > 8192 ||
             (color->depth && (color->depth > 2048 || color->slice >= color->depth || color->pitch || color->fbc)) ||
             !pvr_native_fbc_layout_supported(color->fbc, color->width, color->height, color->pitch) ||
             (color->pitch && (color->pitch < color->width * cpp ||
                               color->pitch > 8192 * cpp || (color->pitch & 63))))
            return false;
         pvr_native_pbe_layout(&stream[14 + 6 * mrt++], color, 0, 0, info->width, info->height);
      }
   }
   stream[62] = (uint32_t)(info->border_table >> 2);
   stream[63] = (uint32_t)(info->border_table >> 34);
   memcpy(&stream[64], info->background, sizeof(info->background));
   memcpy(&stream[70], info->partial_background, sizeof(info->partial_background));
   stream[84] = 0x7ff8 | (info->color_dwords > 2 ? ROGUE_CR_PIXEL_WIDTH_4REGISTERS :
                                                   ROGUE_CR_PIXEL_WIDTH_2REGISTERS);
   stream[85] = 0x3f800000; /* CR_ISP_BGOBJDEPTH: 1.0f. */
   stream[86] = 0x3ff; /* CR_ISP_BGOBJVALS: enablebgtag, mask and unused stencil byte. */
   unsigned samples = MAX2(info->samples, 1);
   stream[87] = util_logbase2(samples); /* CR_ISP_AA.mode */
   stream[88] = 0x15000; /* CR_ISP_CTL: sample position and BXM tile limit. */
   if (!info->preserve_empty_tiles)
      stream[88] |= 1u << 17; /* Process empty tiles for attachment initialization. */
   unsigned tile_group_rows = ((info->height + 15) / 16) / 2;
   /* BRN72168 and BRN72463 prohibit skipping header initialization on
    * certain narrow targets.
    */
   if (info->width > 32 || (!(tile_group_rows & 1) && tile_group_rows > 2))
      stream[88] |= 1u << 31;
   if (info->depth && !pvr_native_encode_fragment_zs(stream, info->depth, info->depth_width,
                                                     info->depth_height, samples, info->depth_format,
                                                     info->depth_clear, info->load_depth, info->compressed_depth))
      return false;
   stream[89] = 0x201; /* CR_EVENT_PIXEL_PDS_INFO: one constant and shared unit. */
   stream[91] = info->eot_data_offset;
   return true;
}

int pvr_native_tpu_format(enum pipe_format format)
{
   /* Rogue TEXSTATE_FORMAT values from csbgen/rogue/texstate.xml. Store
    * index + 1 so the zero-initialized entries remain unsupported.
    */
   static const uint8_t formats[PIPE_FORMAT_COUNT] = {
      [PIPE_FORMAT_R8_UNORM] = 0 + 1,
      [PIPE_FORMAT_R8_SNORM] = 1 + 1,
      [PIPE_FORMAT_B4G4R4A4_UNORM] = 2 + 1,
      [PIPE_FORMAT_B5G5R5A1_UNORM] = 4 + 1,
      [PIPE_FORMAT_B5G6R5_UNORM] = 5 + 1,
      [PIPE_FORMAT_R8G8_UNORM] = 7 + 1,
      [PIPE_FORMAT_R8G8_SNORM] = 8 + 1,
      [PIPE_FORMAT_R16_UNORM] = 9 + 1,
      [PIPE_FORMAT_R16_SNORM] = 10 + 1,
      [PIPE_FORMAT_R16_FLOAT] = 11 + 1,
      [PIPE_FORMAT_R8G8B8A8_UNORM] = 12 + 1,
      [PIPE_FORMAT_B8G8R8A8_UNORM] = 12 + 1,
      [PIPE_FORMAT_R8G8B8X8_UNORM] = 12 + 1,
      [PIPE_FORMAT_B8G8R8X8_UNORM] = 12 + 1,
      [PIPE_FORMAT_R8G8B8A8_SRGB] = 12 + 1,
      [PIPE_FORMAT_B8G8R8A8_SRGB] = 12 + 1,
      [PIPE_FORMAT_R8G8B8A8_SNORM] = 13 + 1,
      [PIPE_FORMAT_R10G10B10A2_UNORM] = 14 + 1,
      [PIPE_FORMAT_R16G16_UNORM] = 15 + 1,
      [PIPE_FORMAT_R16G16_SNORM] = 16 + 1,
      [PIPE_FORMAT_R16G16_FLOAT] = 17 + 1,
      [PIPE_FORMAT_R32_FLOAT] = 18 + 1,
      [PIPE_FORMAT_Z32_FLOAT] = 18 + 1,
      [PIPE_FORMAT_Z16_UNORM] = 9 + 1,
      [PIPE_FORMAT_Z24X8_UNORM] = 21 + 1,
      [PIPE_FORMAT_Z32_FLOAT_S8X24_UINT] = 38 + 1,
      [PIPE_FORMAT_X24S8_UINT] = 23 + 1,
      [PIPE_FORMAT_X32_S8X24_UINT] = 39 + 1,
      [PIPE_FORMAT_S8_UINT] = 0 + 1,
      [PIPE_FORMAT_R9G9B9E5_FLOAT] = 26 + 1,
      [PIPE_FORMAT_R16G16B16A16_FLOAT] = 28 + 1,
      [PIPE_FORMAT_R16G16B16A16_UNORM] = 29 + 1,
      [PIPE_FORMAT_R16G16B16A16_SNORM] = 30 + 1,
      [PIPE_FORMAT_R32G32_FLOAT] = 34 + 1,
      [PIPE_FORMAT_R32G32B32A32_FLOAT] = 61 + 1,
      [PIPE_FORMAT_R32G32B32_FLOAT] = 64 + 1,
      [PIPE_FORMAT_R32G32B32_UINT] = 65 + 1,
      [PIPE_FORMAT_R32G32B32_SINT] = 66 + 1,
      [PIPE_FORMAT_R11G11B10_FLOAT] = 88 + 1,
      [PIPE_FORMAT_R8_UINT] = 0 + 1,
      [PIPE_FORMAT_R8_SINT] = 1 + 1,
      [PIPE_FORMAT_R8G8_UINT] = 7 + 1,
      [PIPE_FORMAT_R8G8_SINT] = 8 + 1,
      [PIPE_FORMAT_R8G8B8A8_UINT] = 12 + 1,
      [PIPE_FORMAT_R8G8B8A8_SINT] = 13 + 1,
      [PIPE_FORMAT_R10G10B10A2_UINT] = 14 + 1,
      [PIPE_FORMAT_R16_UINT] = 9 + 1,
      [PIPE_FORMAT_R16_SINT] = 10 + 1,
      [PIPE_FORMAT_R16G16_UINT] = 15 + 1,
      [PIPE_FORMAT_R16G16_SINT] = 16 + 1,
      [PIPE_FORMAT_R16G16B16A16_UINT] = 29 + 1,
      [PIPE_FORMAT_R16G16B16A16_SINT] = 30 + 1,
      [PIPE_FORMAT_R32_UINT] = 24 + 1,
      [PIPE_FORMAT_R32_SINT] = 25 + 1,
      [PIPE_FORMAT_R32G32_UINT] = 35 + 1,
      [PIPE_FORMAT_R32G32_SINT] = 36 + 1,
      [PIPE_FORMAT_R32G32B32A32_UINT] = 62 + 1,
      [PIPE_FORMAT_R32G32B32A32_SINT] = 63 + 1,
   };
   return (unsigned)format < ARRAY_SIZE(formats) ? formats[format] - 1 : -1;
}

bool pvr_native_encode_texture(uint32_t state[PVR_NATIVE_TEXTURE_STATE_DWORDS],
                                const struct pvr_native_texture_info *info)
{
   uint64_t address = info->address;
   unsigned width = info->width, height = info->height, pitch = info->pitch;
   int format = pvr_native_tpu_format(info->format);
   if (format < 0)
      return false;
   unsigned cpp = util_format_get_blocksize(info->format);
   if (!address || (address & 3) || address >= (UINT64_C(1) << 40) ||
       !width || width > 16384 || !height || height > 16384 ||
       !info->levels || info->levels > 15 || info->base_level > 15 ||
       (info->one_dimensional && (!info->twiddled || height != 1 || info->cube || info->depth_slices)) ||
       (info->depth_slices && (!info->twiddled || info->depth_slices > 2048 || info->cube || info->fbc)) ||
       (info->array_layers && (!info->twiddled || info->array_layers > PVR_NATIVE_TEXTURE_ARRAY_LAYERS ||
                              info->depth_slices || info->fbc)) ||
       (info->cube && (!info->twiddled || width != height || info->fbc)) ||
       (info->fbc && (cpp != 4 || (info->mipmapped && info->fbc != PVR_NATIVE_FBC_8X8) ||
                      !pvr_native_fbc_layout_supported(info->fbc, width, height, pitch) ||
                      info->twiddled != (info->fbc == PVR_NATIVE_FBC_8X8))) ||
       (!info->twiddled && ((pitch & 3) || pitch % cpp || pitch / cpp < width || pitch / cpp > 32768 ||
                            info->mipmapped || info->base_level || info->levels != 1)) ||
       info->wrap_s > 5 || info->wrap_t > 5 || info->wrap_r > 5 || info->border_index > 63 ||
       info->lod_bias < -4095 || info->lod_bias > 4096 ||
       info->min_lod > info->max_lod || info->max_lod > 959)
      return false;

   /* TEXSTATE_IMAGE_WORD0: 1D, 2D, 3D, CUBE or STRIDE. */
   unsigned type = 4;
   if (info->twiddled)
      type = info->one_dimensional ? 0 : info->depth_slices ? 2 : info->cube ? 3 : 1;
   uint64_t image = type | ((uint64_t)util_format_is_srgb(info->format) << 3) |
                    ((uint64_t)util_logbase2(MAX2(info->samples, 1)) << 62) |
                    ((uint64_t)format << 27) | ((uint64_t)(width - 1) << 34) |
                    ((uint64_t)(height - 1) << 48);
   for (unsigned i = 0; i < 4; i++) {
      if (info->swizzle[i] > 5)
         return false;
      image |= info->swizzle[i] << (14 - 3 * i);
   }
   uint64_t layout = (address << 14) | (UINT64_C(1) << 59);
   if (info->fbc)
      layout |= (uint64_t)(info->fbc == PVR_NATIVE_FBC_16X4 ? 3 : 2) << 54;
   if (info->twiddled)
      layout |= ((uint64_t)info->base_level << 60) | ((uint64_t)info->mipmapped << 15) | info->levels;
   else
      layout |= (UINT64_C(1) << 60) | (pitch / cpp - 1);
   if (info->depth_slices)
      layout |= (info->depth_slices - 1) << 4;
   if (info->array_layers)
      layout |= (info->array_layers - 1) << 4;
   /* ANISOCTL encodes disabled, 2x, 4x, 8x and 16x as log2 of the ratio. */
   unsigned anisotropy = util_logbase2(CLAMP(info->max_anisotropy, 1, 16));
   /* SAMPLER_WORD0.DADJUST encodes signed 5.8 LOD bias around 4095. */
   uint64_t sampler = (4095 + info->lod_bias) |
                      ((uint64_t)info->min_lod << 13) | ((uint64_t)info->max_lod << 23) |
                      ((uint64_t)anisotropy << 33) | ((uint64_t)info->mag_linear << 36) | ((uint64_t)info->min_linear << 38) |
                      ((uint64_t)info->mip_linear << 40) | ((uint64_t)info->wrap_s << 41) |
                      ((uint64_t)info->wrap_t << 44) | ((uint64_t)info->unnormalized << 49) |
                      ((uint64_t)info->border_index << 50) | ((uint64_t)info->wrap_r << 56);
   /* SAMPLER_WORD1.cemedge_dontfilter follows the Gallium cube mode. */
   const uint32_t words[] = {image, image >> 32, layout, layout >> 32, sampler, sampler >> 32,
                             0, (uint32_t)info->nonseamless_cube << 31};
   memcpy(state, words, sizeof(words));
   return true;
}

/* Upload the vertex shared registers of one draw: DMA the constants, and
 * when uniform products are precomputed, run their preamble before vertex
 * shading. Writes the PDS program to the draw's PDS page and its three VDM
 * PDS-state words to vdm. */
bool pvr_native_encode_vertex_upload(struct pvr_native_draw_pds *pds, uint32_t pds_offset,
                                     uint64_t constants, unsigned constant_dwords,
                                     unsigned uniform_results, uint32_t preamble,
                                     unsigned preamble_temps, uint32_t vdm[3])
{
   struct pvr_native_shared_upload upload;
   if (uniform_results >= constant_dwords ||
       !pvr_native_encode_shared_upload(&upload,
          pds_offset + offsetof(struct pvr_native_draw_pds, shared_code),
          pds_offset + offsetof(struct pvr_native_draw_pds, shared_data),
          constants, constant_dwords - uniform_results, 0, 0))
      return false;
   if (preamble) {
      struct pvr_pds_usc_task_control task;
      pvr_pds_setup_doutu(&task, preamble, preamble_temps,
                          PVR_ROGUE_PDSINST_DOUT_FIELDS_DOUTU_SAMPLE_RATE_INSTANCE, false);
      /* Allocate the full common store. DMA the inputs, then launch one
       * secondary task per USC to produce the remainder before vertex shading. */
      upload.vdm[0] = 0x20000002 | (DIV_ROUND_UP(constant_dwords, 16) << 16) |
                      (DIV_ROUND_UP(preamble_temps, 4) << 10);
      upload.data[4] = (uint32_t)task.src0;
      upload.data[5] = (uint32_t)(task.src0 >> 32);
      upload.code[0] = pvr_pds_inst_encode_dout(0, 0, 2, 0, PVR_ROGUE_PDSINST_DSTDOUT_DOUTD);
      upload.code[1] = pvr_pds_inst_encode_dout(0, 1, 0, 2, PVR_ROGUE_PDSINST_DSTDOUT_DOUTU);
   }
   memcpy(pds->shared_code, upload.code, sizeof(upload.code));
   memcpy(pds->shared_data, upload.data, sizeof(upload.data));
   memcpy(vdm, upload.vdm, sizeof(upload.vdm));
   return true;
}

bool pvr_native_prepare_draw(struct pvr_native_draw_memory *mem, struct pvr_native_draw_pds *pds,
                              void *background_code, uint8_t *eot_code,
                              struct pvr_native_draw_streams *streams,
                              const struct pvr_native_draw_info *info)
{
   const struct pvr_native_geometry_program *geometry = info->geometry;
   const enum pvr_native_topology raster_topology =
      geometry ? geometry->output_topology : info->topology;
   const unsigned raster_outputs = geometry ? geometry->output_dwords : info->vertex_outputs;
   if (!info->state || (info->state & 3) || info->state > (UINT64_C(1) << 40) - sizeof(*mem) ||
       !info->pds_offset || (info->pds_offset & 15) ||
       info->pds_offset > UINT32_MAX - sizeof(*pds) ||
       raster_outputs != 4 + varying_components(&info->varying) +
                         __builtin_popcount(info->clip_planes) +
                         (raster_topology == PVR_NATIVE_POINT_LIST) ||
       (geometry && raster_topology != PVR_NATIVE_POINT_LIST &&
        raster_topology != PVR_NATIVE_LINE_STRIP && raster_topology != PVR_NATIVE_TRI_STRIP) ||
       info->texture_slots > PVR_NATIVE_SAMPLERS || (!!info->texture_slots != !!info->texture) ||
       info->fragment_constant_dwords > PVR_NATIVE_FRAGMENT_STATE_DWORDS ||
       info->fragment_literal_dwords > PVR_NATIVE_FRAGMENT_LITERAL_DWORDS ||
       info->fragment_spill_dwords > PVR_NATIVE_SPILL_DWORDS ||
       info->fragment_scratch_dwords > PVR_NATIVE_SPILL_DWORDS ||
       (info->depth_state && info->depth_state->compare > 7) ||
       (!!info->fragment_constant_dwords != !!info->fragment_constants) ||
       (!!info->fragment_literal_dwords != !!info->fragment_literals))
      return false;

   struct pvr_native_vertex_fetch fetch;
   unsigned constant_base = pvr_native_fragment_constant_base(info->texture_slots);
   unsigned literal_offset = info->texture || info->fragment_constant_dwords ?
                                constant_base + info->fragment_constant_dwords :
                                (info->depth_range ? 3 : 1);
   unsigned front_face_offset = literal_offset;
   literal_offset += info->reads_front_face;
   unsigned blend_offset = literal_offset;
   if (info->blend_constants)
      literal_offset += PVR_NATIVE_BLEND_CONSTANT_DWORDS;
   unsigned tile_dwords = 2 * info->color_layout->tile_count;
   unsigned tile_offset = tile_dwords ? ALIGN_POT(literal_offset, 2) : literal_offset;
   /* Match the compiler's shared-register layout even when spill slots are reserved but unused. */
   unsigned spill_offset = tile_offset + tile_dwords;
   unsigned scratch_offset = spill_offset + info->fragment_spill_dwords;
   literal_offset = scratch_offset + info->fragment_scratch_dwords;
   unsigned fragment_dwords = literal_offset + info->fragment_literal_dwords;
   bool extended_fetch = geometry || info->robust_vertex_fetch ||
                         info->vertex_id_register >= 0 || info->instance_id_register >= 0;
   unsigned vertex_inputs = (geometry != NULL) + (info->vertex_id_register >= 0) +
                            (info->instance_id_register >= 0);
   for (unsigned i = 0; i < info->stream_count; i++) {
      vertex_inputs += info->streams[i].dwords;
      extended_fetch |= info->streams[i].divisor != 0;
   }
   bool fetch_ok = extended_fetch ? pvr_native_encode_instanced_fetch(&fetch, info) :
      pvr_native_encode_vertex_fetch(&fetch, info->streams, info->stream_count,
                                      info->vertex_usc, info->vertex_temps);
   if (!fetch_ok || info->vertex_inputs != vertex_inputs ||
       !pvr_native_encode_pixel_program(&pds->pixel, info->fragment_usc, info->fragment_temps,
                                          info->state + offsetof(struct pvr_native_draw_memory, fragment_shared),
                                          fragment_dwords))
      return false;
   if (info->sample_rate_full)
      pds->pixel.shader[1] |= PVR_ROGUE_PDSINST_DOUT_FIELDS_DOUTU_SAMPLE_RATE_FULL <<
                             (PVR_ROGUE_PDSINST_DOUT_FIELDS_DOUTU_SRC0_SAMPLE_RATE_SHIFT - 32);
   memcpy(pds->fetch_code, fetch.code, fetch.code_dwords * sizeof(uint32_t));
   memcpy(pds->fetch_data, fetch.data, align(fetch.data_dwords, 4) * sizeof(uint32_t));
   memset(mem->fragment_shared, 0, fragment_dwords * sizeof(uint32_t));
   mem->fragment_shared[0] = info->framebuffer_layer;
   if (info->depth_range)
      memcpy(mem->fragment_shared + 1, info->depth_range, 2 * sizeof(float));
   if (info->texture)
      memcpy(mem->fragment_shared + PVR_NATIVE_TEXTURE_SHARED, info->texture,
             info->texture_slots * PVR_NATIVE_TEXTURE_STATE_DWORDS * sizeof(uint32_t));
   if (info->fragment_constant_dwords)
      memcpy(mem->fragment_shared + constant_base, info->fragment_constants,
             info->fragment_constant_dwords * sizeof(uint32_t));
   if (info->reads_front_face)
      mem->fragment_shared[front_face_offset] = info->front_face_op;
   if (info->blend_constants)
      memcpy(mem->fragment_shared + blend_offset, info->blend_constants,
             PVR_NATIVE_BLEND_CONSTANT_DWORDS * sizeof(float));
   if (tile_dwords)
      memcpy(mem->fragment_shared + tile_offset, info->tile_addresses, tile_dwords * sizeof(uint32_t));
   if (info->fragment_spill_dwords)
      memcpy(mem->fragment_shared + spill_offset, info->fragment_spill,
             info->fragment_spill_dwords * sizeof(uint32_t));
   if (info->fragment_scratch_dwords)
      memcpy(mem->fragment_shared + scratch_offset, info->fragment_scratch,
             info->fragment_scratch_dwords * sizeof(uint32_t));
   if (info->fragment_literal_dwords)
      memcpy(mem->fragment_shared + literal_offset, info->fragment_literals,
             info->fragment_literal_dwords * sizeof(uint32_t));
   /* Build the commands in cached memory because several words are edited
    * after they are first written. Copy them once they are complete. */
   uint32_t commands[ARRAY_SIZE(mem->vdm)];
   uint32_t *vdm = commands;
   if (info->constant_dwords && !info->reuse_vertex_constants) {
      if (!pvr_native_encode_vertex_upload(pds, info->pds_offset, info->vertex_constants,
                                           info->constant_dwords, info->vertex_uniform_results,
                                           info->vertex_preamble, info->vertex_preamble_temps, vdm))
         return false;
      vdm += 3;
   }

   uint32_t varying = 0;
   bool has_varying = varying_coefficients(&info->varying) != 0;
   if (has_varying) {
      /* The encoder edits earlier words. Reading them back from the
       * write-combined GPU mapping would stall on every draw. */
      struct pvr_native_varying program;
      if (!pvr_native_encode_varying(&program, &info->varying))
         return false;
      if (info->depth_range && info->depth_bias && info->varying.z)
         program.words[0] |= 1u << 27; /* DOUTI_SRC.depthbias for Z. */
      pds->varying = program;
      varying = info->pds_offset + offsetof(struct pvr_native_draw_pds, varying);
   }
   const uint32_t pixel = info->pds_offset + offsetof(struct pvr_native_draw_pds, pixel);
   /* Edit the packet in cached CPU memory before writing the GPU mapping. */
   struct pvr_native_ppp ppp;
   unsigned ppp_words = pvr_native_encode_ppp(&ppp, info->width, info->height, pixel,
      pixel + offsetof(struct pvr_native_pixel_program, uniform_code),
      pixel + offsetof(struct pvr_native_pixel_program, uniform_data), varying,
      &info->varying);
   if (!ppp_words)
      return false;
   if (info->scissor)
      memcpy(ppp.scissor, info->scissor, sizeof(ppp.scissor));
   assert(info->scissor_index <= UINT16_MAX);
   ppp.draw[4] = info->scissor_index; /* ISPDBSC.scindex, dbindex stays zero. */
   ppp.draw[8] = (ppp.draw[8] & 0x007fffff) | (((fragment_dwords + 15) / 16) << 23);
   if (info->depth_state || (info->depth && !info->stencil_state)) {
      /* A standalone draw with no explicit state defaults to LESS and writes. */
      const struct pvr_native_depth_state *depth = info->depth_state;
      ppp.draw[2] = 0x00000f00 | ((depth ? depth->compare : 1u) << 17) |
                    ((uint32_t)(depth && !depth->write) << 21);
   }
   if (info->depth_bias) {
      mem->depth_bias = *info->depth_bias;
      ppp.draw[1] |= 1u << 17; /* ISPCTL.dbenable, depth-bias entry zero. */
   }
   assert(info->isp_user_pass < 16);
   ppp.draw[1] |= (uint32_t)info->isp_user_pass << 22; /* ISPCTL.upass */
   if (info->visibility)
      ppp.draw[1] |= 1u << 15; /* ISPCTL.vistest, counter zero. */
   /* OUTPUT_SEL describes the full vertex, including outputs that do not
    * consume fragment coefficients. Clip distances follow point size.
    */
   const unsigned outputs = 19 + has_varying;
   ppp.draw[outputs] = (ppp.draw[outputs] & 0xffffff) |
                       (raster_outputs << 24) | info->clip_planes;
   if (raster_topology == PVR_NATIVE_POINT_LIST) {
      ppp.draw[2] |= 4u << 28; /* ISPA: SPRITE_01UV. */
      ppp.draw[outputs] |= 1u << 18;
   }
   if (info->skip_fragment)
      ppp.draw[1] |= 1u << 21; /* ISPCTL.tagwritedisable */
   if (info->depth_feedback)
      ppp.draw[2] |= 5u << 24; /* ISPA: depth feedback from the fragment shader. */
   else if (info->punch_through)
      ppp.draw[2] |= 2u << 24; /* Shader coverage feedback takes precedence over blending. */
   else if (info->reads_color)
      ppp.draw[2] |= 1u << 24; /* ISPA: translucent pass reads tile color. */
   if (info->triangle_merge)
      ppp.draw[8] &= ~(1u << 14);
   if (info->viewport) {
      const struct pvr_native_viewport *vp = info->viewport;
      if (vp->cull > 2)
         return false;
      unsigned extra = has_varying;
      for (unsigned i = 0; i < 3; i++) {
         if (!isfinite(vp->scale[i]) || !isfinite(vp->translate[i]))
            return false;
         ppp.draw[12 + extra + i * 2] = float_bits(vp->translate[i]);
         ppp.draw[13 + extra + i * 2] = float_bits(vp->scale[i]);
      }
      ppp.draw[23 + extra] = 0x2a0 | (vp->depth_clip ? 1u << 10 : 0) | vp->cull;
      if (pvr_native_is_line(raster_topology)) {
         if (!isfinite(vp->line_width) || vp->line_width <= 0.0f)
            return false;
         float line_width = vp->line_width < 16.0f ? vp->line_width : 16.0f;
         unsigned width = (unsigned)(line_width * 16.0f + 0.5f);
         /* ISPA object type and the 4.4 fixed-point width (biased by one). */
         ppp.draw[2] = (ppp.draw[2] & ~0xff00u) | ((width ? width - 1 : 0) << 8) | (1u << 28);
         if (vp->bresenham_lines)
            ppp.draw[23 + extra] |= 1u << 15;
      }
   }
   if (info->varying.flat) {
      const unsigned control = 23 + has_varying;
      ppp.draw[control] = (ppp.draw[control] & ~(3u << 7)) |
                          ((info->varying.provoking_vertex + 1) << 7);
   }
   if (geometry) {
      const unsigned control = 23 + has_varying;
      const unsigned topology = raster_topology == PVR_NATIVE_TRI_STRIP ? 2 :
                                raster_topology == PVR_NATIVE_LINE_STRIP ? 1 : 0;
      ppp.draw[control] |= topology << 13; /* STATE_PPP_CTRL.gs_output_topology */
   }
   if (info->stencil_state) {
      const struct pvr_native_stencil_state *face = info->stencil_state;
      ppp.draw[2] |= face[0].reference;
      ppp.draw[3] = face[0].control;
      if (pvr_native_is_triangle(raster_topology) &&
          (face[0].control != face[1].control || face[0].reference != face[1].reference)) {
         memmove(&ppp.draw[6], &ppp.draw[4], (ppp_words - 4) * sizeof(ppp.draw[0]));
         ppp.draw[0] |= (1u << 3) | (1u << 4); /* Back-face ISPA/ISPB. */
         ppp.draw[1] |= 1u << 19; /* ISPCTL.two_sided. */
         ppp.draw[4] = (ppp.draw[2] & ~0xffu) | face[1].reference;
         ppp.draw[5] = face[1].control;
         ppp_words += 2;
      }
   }
   if (info->xfb) {
      /* The ordinary draw ends with STREAM_OUT0. Add the program's size
       * and address, then schedule the init state before the indexed draw. */
      ppp.draw[0] |= 1u << 23;
      memcpy(&ppp.draw[ppp_words - 1], info->xfb->draw, sizeof(info->xfb->draw));
      ppp_words += 2;
      memcpy(mem->xfb_begin, info->xfb->begin, sizeof(mem->xfb_begin));
      uint64_t begin = info->state + offsetof(struct pvr_native_draw_memory, xfb_begin);
      *vdm++ = (ARRAY_SIZE(mem->xfb_begin) << 8) | (uint32_t)(begin >> 32);
      *vdm++ = (uint32_t)begin;
   }
   mem->ppp = ppp;
   uint32_t geometry_state[PVR_NATIVE_VDM_GS_WORDS];
   if (geometry) {
      unsigned data_units = pvr_native_encode_geometry_pds(
         &pds->geometry, geometry->usc_offset, geometry->usc_temps, info->vertex_outputs,
         geometry->input_vertices, geometry->primitive_id);
      if (!data_units)
         return false;
      geometry_state[0] = info->pds_offset + offsetof(struct pvr_native_draw_pds, geometry.data);
      geometry_state[1] = info->pds_offset + offsetof(struct pvr_native_draw_pds, geometry.code);
      geometry_state[2] = geometry->output_config;
      unsigned usc_input_units = DIV_ROUND_UP(geometry->input_vertices + geometry->primitive_id, 4);
      /* The PDS uses t0..t10, in 16-byte units. */
      geometry_state[3] = geometry->state_flags | data_units | (3u << 6) | (usc_input_units << 10);
   }
   unsigned tail;
   if (!pvr_native_encode_vdm_draw(vdm, info->state, ppp_words,
       info->state + offsetof(struct pvr_native_ppp, terminate),
       info->pds_offset + offsetof(struct pvr_native_draw_pds, fetch_code),
       info->pds_offset + offsetof(struct pvr_native_draw_pds, fetch_data),
       fetch.data_dwords, fetch.temps, info->vertex_inputs, info->vertex_outputs,
       info->index_split.first_count ? info->index_split.first_count : info->vertex_count, info->indices,
       info->index_size, info->index_bias, info->topology, info->instance_count,
       info->primitive_restart ? &info->restart_index : NULL,
       geometry ? geometry_state : NULL, geometry ? geometry->vs_common_units : 0, &tail))
      return false;
   if (info->varying.flat)
      vdm[2] |= info->varying.provoking_vertex << 1; /* VDM_STATE0.flatshade_control */
   streams->vertex_state_words = 0;
   if (!geometry && !extended_fetch && !info->primitive_restart && !info->index_split.first_count &&
       !info->xfb) {
      memcpy(streams->vertex_state, vdm + 2, sizeof(streams->vertex_state));
      streams->vertex_state_words = ARRAY_SIZE(streams->vertex_state);
   }
   if (info->index_split.first_count) {
      unsigned first = info->index_split.first_count, second_tail;
      assert(first < info->vertex_count && !info->geometry && !info->xfb && !info->primitive_restart &&
             info->topology == PVR_NATIVE_TRI_LIST && info->instance_count == 1 &&
             !info->index_bias && info->index_size == sizeof(uint16_t));
      if (!pvr_native_encode_vdm_indices(vdm + tail, info->state + offsetof(struct pvr_native_ppp, terminate),
                                         info->vertex_count - first, info->indices + (uint64_t)first * sizeof(uint16_t),
                                         sizeof(uint16_t), info->index_split.second_base, info->topology, 1, &second_tail))
         return false;
      tail += second_tail;
   }
   if (info->xfb) {
      if (!(info->xfb->draw[0] & 1))
         vdm[2] |= 1u << 6; /* VDM_STATE0: one UVS scratch dword without TA output. */
      memcpy(mem->xfb_end, info->xfb->end, sizeof(mem->xfb_end));
      uint64_t end = info->state + offsetof(struct pvr_native_draw_memory, xfb_end);
      /* Move the normal termination after the XFB end sync state. */
      memmove(vdm + tail + 2, vdm + tail, 3 * sizeof(*vdm));
      vdm[tail++] = (ARRAY_SIZE(mem->xfb_end) << 8) | (uint32_t)(end >> 32);
      vdm[tail++] = (uint32_t)end;
   }
   const unsigned tail_word = vdm - commands + tail;
   assert(tail_word + 3 <= ARRAY_SIZE(commands));
   memcpy(mem->vdm, commands, (tail_word + 3) * sizeof(*commands));
   streams->vdm_tail = &mem->vdm[tail_word];

   if (!pvr_native_encode_geometry(streams->geometry,
      info->state + offsetof(struct pvr_native_draw_memory, vdm), info->border, 0,
      info->constant_dwords > fragment_dwords ? info->constant_dwords : fragment_dwords))
      return false;
   /* Linked draws use the first draw's background and EOT programs. */
   if (info->continues_render)
      return true;

   unsigned background_dwords = info->background_texture ? info->background_dwords : 1;
   if (background_dwords > ARRAY_SIZE(mem->background) || info->background_temps > 15 * 4 ||
       !pvr_native_encode_pixel_program(&pds->background, info->background_usc, info->background_temps,
                                          info->state + offsetof(struct pvr_native_draw_memory, background),
                                          background_dwords))
      return false;
   if (info->mrt_eot) {
      if (!native_encode_mrt_eot(eot_code, pds->eot, info))
         return false;
   } else {
      const struct pvr_native_color_surface *color = &info->colors[0];
      for (unsigned i = 1; !color->address && i < PVR_NATIVE_COLOR_ATTACHMENTS; i++)
         color = &info->colors[i];
      if (!pvr_native_encode_render_eot(eot_code, pds->eot, info->depth_only ? 0 : color->address,
                                        color->format, info->eot_usc))
         return false;
   }
   if (info->background_texture && info->samples > 1)
      pds->background.shader[1] |= PVR_ROGUE_PDSINST_DOUT_FIELDS_DOUTU_SAMPLE_RATE_FULL <<
                                  (PVR_ROGUE_PDSINST_DOUT_FIELDS_DOUTU_SRC0_SAMPLE_RATE_SHIFT - 32);
   if (info->background_texture) {
      memcpy(mem->background, info->background_texture, background_dwords * sizeof(mem->background[0]));
   } else {
      pvr_native_upload_background_shader(background_code);
      memcpy(mem->background, info->clear_color, sizeof(info->clear_color));
   }
   uint32_t background = info->pds_offset + offsetof(struct pvr_native_draw_pds, background);
   struct pvr_native_fragment_info fragment = {
      .scissor_table = info->scissor_table ? info->scissor_table :
         info->state + offsetof(struct pvr_native_ppp, scissor),
      .border_table = info->border,
      .depth_bias_table = info->depth_bias ?
         info->state + offsetof(struct pvr_native_draw_memory, depth_bias) : 0,
      .depth = info->depth, .depth_clear = info->clear_depth,
      .depth_format = info->depth_format,
      .visibility = info->visibility,
      .load_depth = info->load_depth,
      .compressed_depth = info->compressed_depth,
      .preserve_empty_tiles = info->background_texture && !info->depth,
      .depth_only = info->depth_only,
      .colors = info->colors,
      .color_dwords = info->color_layout->dwords,
      .width = info->width, .height = info->height, .samples = info->samples,
      .depth_width = info->depth_width, .depth_height = info->depth_height,
      .eot_data_offset = info->pds_offset + offsetof(struct pvr_native_draw_pds, eot),
      .background = {
         background, background + offsetof(struct pvr_native_pixel_program, uniform_code), 0,
         background + offsetof(struct pvr_native_pixel_program, uniform_data),
         0x10000 | ((info->background_temps + 3) / 4),
         ((background_dwords + 15) / 16) << 23,
      },
   };
   memcpy(fragment.partial_background, fragment.background, sizeof(fragment.background));
   if (!pvr_native_encode_fragment(streams->partial_fragment, &fragment))
      return false;
   if (info->z_only_render)
      streams->partial_fragment[8] |= PVR_NATIVE_ZLS_ONLY_RENDER;
   memcpy(streams->fragment, streams->partial_fragment, sizeof(streams->fragment));
   if (!info->background_texture) {
      /* A constant clear can initialize the tile output directly.
       * A load still needs the background texture program.
       */
      memcpy(&streams->fragment[76], info->clear_color, sizeof(info->clear_color));
      streams->fragment[86] &= ~(1u << 9); /* CR_ISP_BGOBJVALS.enablebgtag */
   }
   return true;
}
