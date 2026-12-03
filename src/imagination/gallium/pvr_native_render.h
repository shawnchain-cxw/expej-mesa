/* Copyright (c) 2026 Shawn Chain */
/* SPDX-License-Identifier: MIT */
#ifndef PVR_NATIVE_RENDER_H
#define PVR_NATIVE_RENDER_H

#include <stdbool.h>
#include "mesa/main/config.h"
#include <stdint.h>
#include "util/format/u_formats.h"

enum { PVR_NATIVE_GEOMETRY_WORDS = 10, PVR_NATIVE_FRAGMENT_WORDS = 96,
       PVR_NATIVE_VDM_GS_WORDS = 4,
       PVR_NATIVE_VDM_DRAW_WORDS = 16 + PVR_NATIVE_VDM_GS_WORDS,
       PVR_NATIVE_PPP_WORDS = 26,
       /* The last stream's DDMAD control uses constant pair 62 of 64. */
       PVR_NATIVE_VERTEX_STREAMS = 16,
       PVR_NATIVE_VERTEX_INPUT_DWORDS = 4 * PVR_NATIVE_VERTEX_STREAMS,
       PVR_NATIVE_VERTEX_FETCH_CODE_DWORDS = 8 * PVR_NATIVE_VERTEX_STREAMS + 8,
       PVR_NATIVE_VERTEX_FETCH_DATA_DWORDS = 8 * PVR_NATIVE_VERTEX_STREAMS + 4,
       PVR_NATIVE_SMOOTH_COMPONENTS = 128,
       /* Three built-in iterators and up to two partially filled groups. */
       PVR_NATIVE_MAX_ITERATORS = PVR_NATIVE_SMOOTH_COMPONENTS / 4 + 5,
       PVR_NATIVE_RENDER_EOT_BYTES = 36, PVR_NATIVE_RENDER_EOT_DATA_WORDS = 4 };
enum { PVR_NATIVE_PBE_RGBA = 0x68800000, PVR_NATIVE_PBE_BGRA = 0x60a00000 };
enum { PVR_NATIVE_ZLS_ONLY_RENDER = 1u };
enum {
   PVR_NATIVE_TEXTURE_SHARED = 4,
   PVR_NATIVE_SAMPLER_SHARED = 8,
   PVR_NATIVE_TEXTURE_SHARED_DWORDS = 12,
   PVR_NATIVE_TEXTURE_STATE_DWORDS = PVR_NATIVE_TEXTURE_SHARED_DWORDS - PVR_NATIVE_TEXTURE_SHARED,
   PVR_NATIVE_SAMPLER_STATE_DWORDS = PVR_NATIVE_TEXTURE_SHARED_DWORDS - PVR_NATIVE_SAMPLER_SHARED,
   PVR_NATIVE_BACKGROUND_DWORDS = PVR_NATIVE_TEXTURE_STATE_DWORDS + 3,
   /* The fragment firmware stream carries eight PBE emit states. */
   PVR_NATIVE_COLOR_ATTACHMENTS = 8,
   PVR_NATIVE_COLOR_OUTPUT_DWORDS = 4,
   PVR_NATIVE_TILE_BUFFERS = PVR_NATIVE_COLOR_ATTACHMENTS - 1,
   PVR_NATIVE_TILE_ADDRESS_DWORDS = 2 * PVR_NATIVE_TILE_BUFFERS,
   PVR_NATIVE_SAMPLERS = 16,
   PVR_NATIVE_TEXTURE_ARRAY_LAYERS = 256,
   PVR_NATIVE_VERTEX_CONSTANT_DWORDS = 512 + 4 * MAX_CLIP_PLANES + 4,
   PVR_NATIVE_FRAGMENT_CONSTANT_DWORDS = 256,
   PVR_NATIVE_VERTEX_DEFAULT_DWORDS = 1024 + 4 * MAX_CLIP_PLANES + 4,
   PVR_NATIVE_FRAGMENT_DEFAULT_DWORDS = 1024 + 4,
   PVR_NATIVE_UBO_COUNT = 12,
   PVR_NATIVE_SSBO_COUNT = 16,
   PVR_NATIVE_SSBO_DWORDS = PVR_NATIVE_SSBO_COUNT * 4,
   PVR_NATIVE_IMAGES = 8,
   PVR_NATIVE_IMAGE_DWORDS = 8,
   PVR_NATIVE_IMAGE_STATE_DWORDS = PVR_NATIVE_IMAGES * PVR_NATIVE_IMAGE_DWORDS + 4 + 3,
   PVR_NATIVE_UBO_MAX_BYTES = 16384,
   PVR_NATIVE_UBO_DESCRIPTOR_DWORDS = 3,
   PVR_NATIVE_UBO_DWORDS = (1 + PVR_NATIVE_UBO_COUNT) * PVR_NATIVE_UBO_DESCRIPTOR_DWORDS,
   PVR_NATIVE_BLEND_CONSTANT_DWORDS = 4,
   PVR_NATIVE_FRAGMENT_LITERAL_DWORDS = 32,
   PVR_NATIVE_SPILL_DWORDS = 3,
   PVR_NATIVE_FRAGMENT_STATE_DWORDS = PVR_NATIVE_FRAGMENT_CONSTANT_DWORDS + PVR_NATIVE_UBO_DWORDS +
      PVR_NATIVE_SAMPLERS * (1 + PVR_NATIVE_SAMPLER_STATE_DWORDS) +
      PVR_NATIVE_SSBO_DWORDS + PVR_NATIVE_IMAGE_STATE_DWORDS + 6,
   PVR_NATIVE_FRAGMENT_SHARED_MAX = PVR_NATIVE_TEXTURE_SHARED +
                                   PVR_NATIVE_SAMPLERS * PVR_NATIVE_TEXTURE_STATE_DWORDS +
                                   PVR_NATIVE_FRAGMENT_STATE_DWORDS +
                                   PVR_NATIVE_BLEND_CONSTANT_DWORDS + PVR_NATIVE_FRAGMENT_LITERAL_DWORDS + 1 +
                                   PVR_NATIVE_TILE_ADDRESS_DWORDS + 1 + 2 * PVR_NATIVE_SPILL_DWORDS,
};

static inline unsigned pvr_native_fragment_constant_base(unsigned texture_slots)
{
   return PVR_NATIVE_TEXTURE_SHARED + (texture_slots ? texture_slots : 1) * PVR_NATIVE_TEXTURE_STATE_DWORDS;
}

/* Twiddled allocations round up each dimension to a power of two. A
 * compression block must fit in that allocation. The TPU dimensions and PBE
 * clip still describe the logical image, including partial edge blocks.
 */
static inline bool pvr_native_fbc_extent_supported(unsigned width, unsigned height)
{
   return width > 4 && height > 4;
}

enum pvr_native_fbc_layout {
   PVR_NATIVE_FBC_NONE,
   PVR_NATIVE_FBC_8X8,
   PVR_NATIVE_FBC_16X4,
};

static inline bool pvr_native_fbc_layout_supported(enum pvr_native_fbc_layout fbc,
                                                   unsigned width, unsigned height, unsigned pitch)
{
   if (fbc == PVR_NATIVE_FBC_16X4)
      return width && height && !(width & 15) && !(height & 3) && pitch == width * 4;
   return fbc == PVR_NATIVE_FBC_NONE || (!pitch && pvr_native_fbc_extent_supported(width, height));
}

struct pvr_native_color_surface {
   uint64_t address;
   enum pipe_format format;
   unsigned width, height, pitch, depth, slice, samples;
   enum pvr_native_fbc_layout fbc;
};

struct pvr_native_color_layout {
   enum pipe_format formats[PVR_NATIVE_COLOR_ATTACHMENTS];
   unsigned offsets[PVR_NATIVE_COLOR_ATTACHMENTS];
   unsigned dwords, tile_mask, tile_count, samples, sample_mask;
   bool ignore_sample_mask_out;
};

struct pvr_native_eot_template {
   const void *binary;
   unsigned size, temps;
   unsigned offsets[PVR_NATIVE_COLOR_ATTACHMENTS][2];
};

static inline uint32_t pvr_native_eot_marker(unsigned attachment, unsigned word)
{
   return UINT32_C(0xa9cde431) + attachment * UINT32_C(0x1021) + word * UINT32_C(0x2ba7);
}

/* A zero pitch selects a twiddled surface with power-of-two physical extents. */
void pvr_native_pbe_layout(uint32_t words[4], const struct pvr_native_color_surface *color,
                           unsigned clip_x, unsigned clip_y, unsigned clip_width, unsigned clip_height);
uint32_t pvr_native_pbe_state_word1(uint64_t address, enum pipe_format format);
bool pvr_native_render_format_supported(enum pipe_format format);
bool pvr_native_color_uses_half(enum pipe_format format);
unsigned pvr_native_color_dwords(enum pipe_format format);

struct pvr_native_texture_info {
   uint64_t address;
   enum pipe_format format;
   unsigned width, height, depth_slices, array_layers, pitch, base_level, levels, samples;
   unsigned swizzle[4], wrap_s, wrap_t, wrap_r, min_lod, max_lod, border_index;
   unsigned max_anisotropy;
   int lod_bias;
   bool one_dimensional, nonseamless_cube;
   enum pvr_native_fbc_layout fbc;
   bool twiddled, mipmapped, cube, unnormalized, min_linear, mag_linear, mip_linear;
};

/* Rogue texture format index, or -1 for an unsupported sampler format. */
int pvr_native_tpu_format(enum pipe_format format);

/* Color or depth texture and sampler descriptors. */
bool pvr_native_encode_texture(uint32_t state[PVR_NATIVE_TEXTURE_STATE_DWORDS],
                                const struct pvr_native_texture_info *info);

/* Emit a color tile, or release the tile without writeback for target zero. */
bool pvr_native_encode_render_eot(uint8_t usc[PVR_NATIVE_RENDER_EOT_BYTES],
                                   uint32_t task[PVR_NATIVE_RENDER_EOT_DATA_WORDS],
                                   uint64_t target, enum pipe_format format, uint32_t usc_offset);

struct pvr_native_ppp {
   uint32_t draw[PVR_NATIVE_PPP_WORDS + 4]; /* Optional stencil and stream-out words. */
   uint32_t terminate[3];
   uint32_t scissor[2];
};

struct pvr_native_varying_layout {
   unsigned smooth, flat, noperspective;
   unsigned provoking_vertex;
   bool z, w, point_coords;
};

/* Full-target viewport and optional varyings. Returns the draw word count. */
unsigned pvr_native_encode_ppp(struct pvr_native_ppp *ppp, unsigned width, unsigned height,
                                uint32_t shader, uint32_t uniform_code, uint32_t uniform_data,
                                uint32_t varying_data, const struct pvr_native_varying_layout *layout);

struct pvr_native_varying {
   /* Two dwords per iterator, rounded to a data unit, then one instruction each. */
   uint32_t words[4 * ((PVR_NATIVE_MAX_ITERATORS + 1) / 2) + PVR_NATIVE_MAX_ITERATORS];
};

/* Coefficient setup for built-ins and grouped F32 interpolation modes. */
bool pvr_native_encode_varying(struct pvr_native_varying *varying,
                               const struct pvr_native_varying_layout *layout);

struct pvr_native_vertex_fetch {
   uint32_t code[PVR_NATIVE_VERTEX_FETCH_CODE_DWORDS];
   uint32_t data[PVR_NATIVE_VERTEX_FETCH_DATA_DWORDS];
   unsigned code_dwords, data_dwords, temps;
};

struct pvr_native_vertex_stream {
   uint64_t address;
   uint16_t stride, dwords;
   uint32_t divisor;
   uint32_t size;
};

/* PDS fetches one or more ranges of 32-bit vertex components in shader order. */
bool pvr_native_encode_vertex_fetch(struct pvr_native_vertex_fetch *fetch,
                                     const struct pvr_native_vertex_stream *streams, unsigned stream_count,
                                     uint32_t usc_offset,
                                     unsigned usc_temps);

enum pvr_native_topology {
   PVR_NATIVE_INVALID = -1,
   PVR_NATIVE_POINT_LIST = 0,
   PVR_NATIVE_LINE_LIST = 1,
   PVR_NATIVE_LINE_LIST_ADJ = 2,
   PVR_NATIVE_LINE_STRIP = 3,
   PVR_NATIVE_LINE_STRIP_ADJ = 4,
   PVR_NATIVE_LINE_LOOP = 5,
   PVR_NATIVE_TRI_LIST = 6,
   PVR_NATIVE_TRI_LIST_ADJ = 7,
   PVR_NATIVE_TRI_STRIP = 9,
   PVR_NATIVE_TRI_STRIP_ADJ = 10,
   PVR_NATIVE_TRI_FAN = 11,
};

static inline bool pvr_native_is_line(enum pvr_native_topology topology)
{
   return topology == PVR_NATIVE_LINE_LIST || topology == PVR_NATIVE_LINE_STRIP ||
          topology == PVR_NATIVE_LINE_LOOP || topology == PVR_NATIVE_LINE_LIST_ADJ ||
          topology == PVR_NATIVE_LINE_STRIP_ADJ;
}

static inline bool pvr_native_is_triangle(enum pvr_native_topology topology)
{
   return topology == PVR_NATIVE_TRI_LIST || topology == PVR_NATIVE_TRI_STRIP ||
          topology == PVR_NATIVE_TRI_FAN;
}

static inline unsigned pvr_native_min_vertices(enum pvr_native_topology topology)
{
   if (topology == PVR_NATIVE_POINT_LIST)
      return 1;
   if (topology == PVR_NATIVE_LINE_LIST_ADJ || topology == PVR_NATIVE_LINE_STRIP_ADJ)
      return 4;
   if (topology == PVR_NATIVE_TRI_LIST_ADJ || topology == PVR_NATIVE_TRI_STRIP_ADJ)
      return 6;
   if (pvr_native_is_line(topology))
      return 2;
   return pvr_native_is_triangle(topology) ? 3 : 0;
}

struct pvr_native_geometry_program {
   uint32_t usc_offset;
   unsigned usc_temps, input_vertices, output_dwords, vs_uvs_index;
   bool primitive_id;
   enum pvr_native_topology output_topology;
   /* The VDM geometry output configuration and high state bits are
    * supplied by the geometry pipeline, separately from the PDS sizes. */
   uint32_t output_config;
   uint32_t state_flags;
   unsigned vs_common_units;
};

struct pvr_native_geometry_pds {
   _Alignas(16) uint32_t data[20];
   _Alignas(16) uint32_t code[24];
};

/* Returns the PDS data size in 16-byte units, or zero for invalid inputs. */
unsigned pvr_native_encode_geometry_pds(struct pvr_native_geometry_pds *pds,
                                        uint32_t usc_offset, unsigned usc_temps,
                                        unsigned vertex_dwords, unsigned vertices,
                                        bool primitive_id);

/* BXM-4-64 draw with an optional index buffer and geometry state. */
bool pvr_native_encode_vdm_draw(uint32_t draw[PVR_NATIVE_VDM_DRAW_WORDS],
                                uint64_t ppp, unsigned ppp_words, uint64_t terminate_ppp,
                                uint32_t fetch_code, uint32_t fetch_data, unsigned fetch_dwords, unsigned fetch_temps,
                                unsigned vertex_inputs,
                                unsigned vertex_outputs, uint32_t vertex_count, uint64_t indices,
                                unsigned index_size, int32_t index_bias, enum pvr_native_topology topology,
                                uint32_t instance_count, const uint32_t *cut_index,
                                const uint32_t geometry_state[PVR_NATIVE_VDM_GS_WORDS],
                                unsigned geometry_vs_common_units, unsigned *tail);

/* Emit a draw using vertex and PPP state already set in this VDM stream. */
bool pvr_native_encode_vdm_indices(uint32_t *draw, uint64_t terminate_ppp,
                                  uint32_t vertex_count, uint64_t indices, unsigned index_size,
                                  int32_t index_bias, enum pvr_native_topology topology, uint32_t instance_count,
                                  unsigned *tail);

struct pvr_native_shared_upload {
   uint32_t vdm[3];
   uint32_t code[2];
   uint32_t data[8];
};

/* Load the vertex range and an optional fragment range into USC common store. */
bool pvr_native_encode_shared_upload(struct pvr_native_shared_upload *upload,
                                     uint32_t code_offset, uint32_t data_offset,
                                     uint64_t vertex, unsigned vertex_dwords,
                                     uint64_t fragment, unsigned fragment_dwords);

struct pvr_native_pixel_program {
   uint32_t shader[12];
   uint32_t uniform_code[4];
   uint32_t uniform_data[4];
};

/* Set up a pixel USC task and its shared-register DMA. */
bool pvr_native_encode_pixel_program(struct pvr_native_pixel_program *program,
                                       uint32_t usc_offset, unsigned usc_temps,
                                       uint64_t uniforms, unsigned uniform_dwords);
void pvr_native_upload_background_shader(void *usc);

struct pvr_native_fragment_info {
   uint64_t scissor_table;
   uint64_t depth_bias_table;
   uint64_t visibility;
   uint64_t border_table;
   uint64_t depth;
   unsigned width, height, depth_width, depth_height, samples;
   const struct pvr_native_color_surface *colors;
   unsigned color_dwords;
   uint64_t depth_clear;
   enum pipe_format depth_format;
   bool load_depth, compressed_depth, preserve_empty_tiles, depth_only;
   unsigned eot_data_offset;
   /* Packed CR_PDS_BGRND{0,1,3} register values for the two load programs. */
   uint32_t background[6];
   uint32_t partial_background[6];
};

struct pvr_native_depth_bias {
   float constant_factor, slope_factor, clamp;
};

/* TPU texture and sampler state each start on a 128-bit boundary. */
enum { PVR_NATIVE_MRT_BACKGROUND_STRIDE = (PVR_NATIVE_BACKGROUND_DWORDS + 3) & ~3 };

struct pvr_native_draw_memory {
   struct pvr_native_ppp ppp;
   struct pvr_native_depth_bias depth_bias;
   union {
      struct {
         /* A second indexed list uses header, address, count and base vertex. */
         uint32_t vdm[7 + PVR_NATIVE_VDM_DRAW_WORDS + 4];
         uint32_t xfb_begin[4], xfb_end[4];
         uint32_t fragment_shared[PVR_NATIVE_FRAGMENT_SHARED_MAX];
         uint32_t background[PVR_NATIVE_MRT_BACKGROUND_STRIDE * PVR_NATIVE_COLOR_ATTACHMENTS +
                             PVR_NATIVE_TILE_ADDRESS_DWORDS];
      };
      /* A draw inheriting all PPP and PDS state needs only index lists. */
      uint32_t index_lists[128];
   };
};

struct pvr_native_draw_pds {
   _Alignas(16) uint32_t fetch_code[PVR_NATIVE_VERTEX_FETCH_CODE_DWORDS];
   _Alignas(16) uint32_t fetch_data[PVR_NATIVE_VERTEX_FETCH_DATA_DWORDS];
   _Alignas(16) uint32_t shared_code[4], shared_data[8];
   _Alignas(16) struct pvr_native_pixel_program pixel, background;
   _Alignas(16) uint32_t eot[PVR_NATIVE_RENDER_EOT_DATA_WORDS];
   _Alignas(16) struct pvr_native_varying varying;
   struct pvr_native_geometry_pds geometry;
};

struct pvr_native_viewport {
   float scale[3], translate[3];
   unsigned cull;
   bool depth_clip;
   float line_width;
   bool bresenham_lines;
};

struct pvr_native_depth_state {
   unsigned compare;
   bool write;
};

struct pvr_native_stencil_state {
   uint32_t control;
   uint8_t reference;
};

struct pvr_device_info;
struct pvr_native_xfb_packets;

struct pvr_native_index_split {
   unsigned first_count, second_base;
};

struct pvr_native_draw_info {
   const struct pvr_native_xfb_packets *xfb;
   const struct pvr_native_geometry_program *geometry;
   const struct pvr_device_info *device;
   uint64_t state, vertex_constants, border, depth;
   uint64_t visibility, scissor_table, vertex_zero_address;
   uint64_t indices;
   unsigned index_size;
   int32_t index_bias;
   struct pvr_native_index_split index_split;
   bool primitive_restart;
   uint32_t restart_index;
   unsigned width, height, vertex_count, instance_count, depth_width, depth_height, samples;
   const struct pvr_native_color_surface *colors;
   const struct pvr_native_color_layout *color_layout;
   const uint32_t *tile_addresses;
   const struct pvr_native_eot_template *mrt_eot;
   enum pvr_native_topology topology;
   struct pvr_native_vertex_stream streams[PVR_NATIVE_VERTEX_STREAMS];
   unsigned stream_count;
   bool robust_vertex_fetch;
   unsigned vertex_inputs, vertex_outputs, vertex_temps, fragment_temps;
   int vertex_id_register, instance_id_register;
   unsigned draw_instance;
   unsigned constant_dwords;
   struct pvr_native_varying_layout varying;
   uint8_t clip_planes;
   unsigned fragment_constant_dwords, fragment_literal_dwords, fragment_spill_dwords, fragment_scratch_dwords;
   unsigned framebuffer_layer;
   uint32_t fragment_spill[PVR_NATIVE_SPILL_DWORDS];
   uint32_t pds_offset, vertex_usc, fragment_usc, background_usc, eot_usc;
   uint32_t vertex_preamble, vertex_preamble_temps, vertex_uniform_results;
   uint32_t clear_color[PVR_NATIVE_COLOR_OUTPUT_DWORDS];
   uint64_t clear_depth;
   enum pipe_format depth_format;
   bool triangle_merge, load_depth, compressed_depth, packed_zs, reads_color;
   const float *depth_range;
   uint8_t isp_user_pass;
   bool punch_through, depth_feedback, skip_fragment, depth_only, z_only_render, sample_rate_full;
   bool reads_front_face;
   unsigned front_face_op;
   bool reuse_vertex_constants;
   bool continues_render;
   const struct pvr_native_viewport *viewport;
   const struct pvr_native_depth_state *depth_state;
   const struct pvr_native_stencil_state *stencil_state;
   const struct pvr_native_depth_bias *depth_bias;
   const uint32_t *scissor;
   unsigned scissor_index;
   const uint32_t *texture;
   unsigned texture_slots;
   const uint32_t *background_texture;
   unsigned background_temps, background_dwords;
   const void *fragment_constants;
   const float *blend_constants;
   const uint32_t *fragment_literals;
   uint32_t fragment_scratch[PVR_NATIVE_SPILL_DWORDS];
};

struct pvr_native_draw_streams {
   _Alignas(8) uint32_t geometry[PVR_NATIVE_GEOMETRY_WORDS];
   _Alignas(8) uint32_t fragment[PVR_NATIVE_FRAGMENT_WORDS];
   _Alignas(8) uint32_t partial_fragment[PVR_NATIVE_FRAGMENT_WORDS];
   uint32_t *vdm_tail;
   /* VDM_STATE words of an ordinary fetch, which a later draw with other
    * vertex buffers of the same layout can repeat with its own fetch
    * program. Zero words when the draw needs more state. */
   uint32_t vertex_state[5];
   unsigned vertex_state_words;
};

/* One fresh color attachment with a clear, followed by a triangle list. */
struct pipe_scissor_state;

void pvr_native_clip_draw_writeback(struct pvr_native_draw_streams *streams,
                                    const struct pvr_native_color_surface *color,
                                    const struct pipe_scissor_state *clip);

bool pvr_native_encode_vertex_upload(struct pvr_native_draw_pds *pds, uint32_t pds_offset,
                                     uint64_t constants, unsigned constant_dwords,
                                     unsigned uniform_results, uint32_t preamble,
                                     unsigned preamble_temps, uint32_t vdm[3]);
bool pvr_native_prepare_draw(struct pvr_native_draw_memory *mem, struct pvr_native_draw_pds *pds,
                              void *background_code, uint8_t *eot_code,
                              struct pvr_native_draw_streams *streams,
                              const struct pvr_native_draw_info *info);

/* Storage size for BXM-4-64 twiddled X8D24, or zero for unsupported dimensions. */
static inline bool pvr_native_zs_packed(enum pipe_format format)
{
   return format == PIPE_FORMAT_Z24_UNORM_S8_UINT || format == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT;
}

static inline bool pvr_native_zs_float(enum pipe_format format)
{
   return format == PIPE_FORMAT_Z32_FLOAT || format == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT;
}

uint32_t pvr_native_depth_size(enum pipe_format format, unsigned width, unsigned height);
bool pvr_native_encode_fragment_zs(uint32_t stream[PVR_NATIVE_FRAGMENT_WORDS],
                                   uint64_t address, unsigned width, unsigned height, unsigned samples,
                                   enum pipe_format format, uint64_t clear, bool load, bool compressed);

/* BXM-4-64 geometry firmware header for a single completed render. */
bool pvr_native_encode_geometry(uint32_t stream[PVR_NATIVE_GEOMETRY_WORDS],
                                uint64_t vdm, uint64_t border_table,
                                unsigned region_stride, unsigned shared_dwords);

/* BXM-4-64, single-sampled linear RGBA8 with no depth/stencil attachment. */
void pvr_native_discard_fragment_zs(uint32_t stream[PVR_NATIVE_FRAGMENT_WORDS]);
bool pvr_native_encode_fragment(uint32_t stream[PVR_NATIVE_FRAGMENT_WORDS],
                                const struct pvr_native_fragment_info *info);

#endif
