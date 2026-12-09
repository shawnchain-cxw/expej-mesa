/* SPDX-License-Identifier: MIT */

/* Copyright (c) 2026 Shawn Chain (Expej modifications) */
#include <sys/syscall.h>
#include "util/u_threaded_context.h"
#include "pvr_native_screen.h"

#include "../expej_version.h"

#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "util/build_id.h"
#include "util/blob.h"
#include "util/disk_cache.h"
#include "util/format/u_format.h"
#include "util/hash_table.h"
#include "util/list.h"
#include "util/os_misc.h"
#include "util/os_time.h"
#include "util/shader_stats.h"
#include "util/u_draw.h"
#include "util/u_inlines.h"
#include "util/u_prim_restart.h"
#include "util/u_viewport.h"
#include "util/u_thread.h"
#include "util/u_queue.h"
#include "util/vma.h"

#include "pvr_native_cdm.h"
#include "pvr_native_clear.h"
#include "pvr_native_drm.h"
#include "pvr_native_nir.h"
#include "pvr_native_filter_draw.h"
#include "pvr_native_point_filter.h"
#include "pvr_native_tess_nir.h"
#include "pvr_native_render.h"
#include "pvr_native_xfb.h"
#include "common/pvr_device_info.h"
#include "common/pvr_iface.h"
#include "common/pvr_limits.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_serialize.h"
#include "hwdef/rogue_hw_utils.h"
#include "pco/pco_common.h"
#include "pco/pco_data.h"
#include "pco_uscgen_programs.h"
#include "poly/tessellator.h"
#include "poly/geometry.h"

#ifdef HAVE_POWERVR
#include "draw/draw_pipe.h"
#include "drm-uapi/drm_fourcc.h"
#include "frontend/winsys_handle.h"
#include "indices/u_primconvert.h"
#include "nir/nir_draw_helpers.h"
#include "renderonly/renderonly.h"
#include "tgsi/tgsi_from_mesa.h"
#include "nir/tgsi_to_nir.h"
#include "util/u_dynarray.h"
#include "util/u_prim.h"
#include "util/u_screen.h"
#include "util/u_surface.h"
#include "util/u_transfer.h"
#include "util/u_upload_mgr.h"
#include <linux/dma-buf.h>
#include <linux/sync_file.h>
#endif

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <stdatomic.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

enum { page_size = 4096, render_command_stride = 2 * page_size,
       program_offset = 0x2000, data_offset = 0x40 };
enum { mip_data_offset = 0x100, mip_shader_offset = 0x100,
       max_mip_transfers = 13 };
enum { copy_program_offset = program_offset + page_size, mip_program_offset = copy_program_offset + page_size };
enum { native_texture_3d_levels = 10 };
enum { native_border_table_bytes = 256 * 1024 };
#ifdef HAVE_POWERVR
/* PowerVR DRM ABI: V13 direct lossless 16x4, one plane with a leading header. */
#define PVR_FORMAT_MOD_FBCDC_16X4_V13 UINT64_C(0x920000000000001c)
#endif
enum {
   native_hw_prims = BITFIELD_BIT(MESA_PRIM_POINTS) | BITFIELD_BIT(MESA_PRIM_LINES) |
                     BITFIELD_BIT(MESA_PRIM_LINE_LOOP) | BITFIELD_BIT(MESA_PRIM_LINE_STRIP) |
                     BITFIELD_BIT(MESA_PRIM_TRIANGLES) | BITFIELD_BIT(MESA_PRIM_TRIANGLE_STRIP) |
                     BITFIELD_BIT(MESA_PRIM_TRIANGLE_FAN),
   native_restart_prims = BITFIELD_BIT(MESA_PRIM_POINTS) | BITFIELD_BIT(MESA_PRIM_LINE_STRIP) |
                          BITFIELD_BIT(MESA_PRIM_TRIANGLE_STRIP) |
                          BITFIELD_BIT(MESA_PRIM_TRIANGLE_FAN),
   native_legacy_prims = BITFIELD_BIT(MESA_PRIM_QUADS) | BITFIELD_BIT(MESA_PRIM_QUAD_STRIP) |
                         BITFIELD_BIT(MESA_PRIM_POLYGON) | BITFIELD_BIT(MESA_PRIM_TRIANGLE_STRIP_ADJACENCY),
   native_split_restart_prims = BITFIELD_BIT(MESA_PRIM_LINE_LOOP) |
                                BITFIELD_BIT(MESA_PRIM_QUAD_STRIP) |
                                BITFIELD_BIT(MESA_PRIM_POLYGON) |
                                BITFIELD_BIT(MESA_PRIM_LINES_ADJACENCY) |
                                BITFIELD_BIT(MESA_PRIM_LINE_STRIP_ADJACENCY) |
                                BITFIELD_BIT(MESA_PRIM_TRIANGLE_STRIP_ADJACENCY),
};

_Static_assert(sizeof(struct pvr_native_draw_memory) + 63 +
               (PVR_NATIVE_VERTEX_CONSTANT_DWORDS +
                PVR_NATIVE_SAMPLERS * PVR_NATIVE_TEXTURE_STATE_DWORDS +
                PVR_NATIVE_UBO_DWORDS + PVR_NATIVE_SAMPLERS +
                PCO_DEFAULT_LITERAL_DWORDS) * sizeof(uint32_t) <= render_command_stride,
               "Native draw state and vertex shared data must fit in one command slot");

enum {
   render_pds = 0x40000, render_usc = 0x40000, context_programs = 0x30000,
   shader_slot = 16384, usc_slot_size = 2 * shader_slot,
   background_usc_size = shader_slot, eot_usc_size = page_size,
   tile_program_stride = background_usc_size + eot_usc_size,
   full_render_slots = 2, full_render_draws = 256,
   /* Keep 32 fence lifetimes while fitting medium batches in a single
    * slot. Splitting a batch can require reloading its attachments. */
   short_render_slots = 30, short_render_draws = 40,
   client_slot_draws = 150,
   client_slot_count = full_render_slots + short_render_slots * short_render_draws / client_slot_draws,
   render_slots = full_render_slots + short_render_slots,
   render_draws = full_render_slots * full_render_draws + short_render_slots * short_render_draws,
   local_draws_per_slot = 8,
   shared_command_draws = render_draws - render_slots * local_draws_per_slot,
   tile_program_offset = render_draws * usc_slot_size,
   usc_cache_offset = tile_program_offset + render_slots * tile_program_stride, usc_cache_slots = 64,
   large_usc_offset = 0x5000000,
   large_usc_slot_size = 1024 * 1024,
   scissor_offset = render_draws * render_command_stride,
   batch_draw_limit = page_size / (2 * sizeof(uint32_t)),
   rt_slot_size = 8 * 1024 * 1024,
   render_va_size = 216 * 1024 * 1024,
};

static_assert(render_usc + usc_cache_offset + usc_cache_slots * shader_slot <= large_usc_offset,
              "The draw USC arena must end before the large shader arena.");

static_assert(batch_draw_limit - local_draws_per_slot <= shared_command_draws,
              "A batch must fit in the command arena.");
static_assert(render_slots <= UINT8_MAX, "Command owners are byte-sized render slot IDs.");

struct native_render_target {
   struct pvr_native_rt rt;
   unsigned width, height, samples, index;
   uint64_t last_used;
   bool cropped;
};

struct native_draw_state_key {
   uint32_t vertex_usc, fragment_usc, vertex_temps, fragment_temps;
   uint32_t vertex_inputs, vertex_outputs, stream_count, varying_layout;
   uint32_t vertex_constants, fragment_constants, fragment_literals, texture_slots;
   uint32_t width, height, topology, cull, depth_compare, flags, scissor_index;
   uint32_t stencil_control[2], stencil_references, restart_index;
   uint32_t scale[3], translate[3];
};

struct native_draw_state {
   struct native_draw_state_key key;
   struct pvr_native_vertex_stream streams[PVR_NATIVE_VERTEX_STREAMS];
   uint32_t fragment[PVR_NATIVE_FRAGMENT_SHARED_MAX];
   uint64_t terminate_ppp;
};

enum { native_snapshot_max_regions = 12,
       native_snapshot_vertex_stride = ALIGN_POT(native_snapshot_max_regions * 6 * 2 * sizeof(float), 64) };

struct native_damage_regions {
   struct pipe_scissor_state boxes[native_snapshot_max_regions];
   unsigned count;
   bool full;
};

struct native_render_batch {
   struct pvr_native_draw_streams streams;
   struct native_draw_state draw_state;
   struct native_context *ctx;
   struct native_resource *colors[PVR_NATIVE_COLOR_ATTACHMENTS], *depth;
   struct native_depth_slice *depth_slice;
   uint32_t *tail;
   unsigned index_room, inherited_draws, inherited_vertex_limit;
   uint64_t inherited_state, inherited_resources;
   struct pipe_scissor_state color_writeback, snapshot_damage;
   /* Valid only for a private mip base initialized by a full color clear. */
   struct pipe_scissor_state mip_draw;
   uint32_t *mip_terminate, *color_terminate;
   /* Union of all draws in a color-only batch that keeps the old contents.
    * Empty if any draw could not be bounded. */
   struct pipe_scissor_state draw_bounds;
   struct native_damage_regions snapshot_regions;
   bool snapshot_initializes, snapshot_copy, defines_opaque_alpha;
   uint32_t scissor[2];
   unsigned scissor_index;
   struct pvr_native_depth_bias depth_bias;
   uint32_t vertex_constants[PVR_NATIVE_VERTEX_CONSTANT_DWORDS];
   uint32_t vertex_textures[PVR_NATIVE_SAMPLERS][PVR_NATIVE_TEXTURE_STATE_DWORDS];
   uint32_t vertex_ubos[PVR_NATIVE_UBO_DWORDS];
   uint32_t vertex_array_strides[PVR_NATIVE_SAMPLERS];
   uint32_t vertex_literals[PCO_DEFAULT_LITERAL_DWORDS];
   uint32_t flags;
   unsigned count, vertex_constant_dwords, vertex_texture_slots;
   unsigned vertex_literal_dwords, vertex_ubo_dwords, vertex_array_count;
   uint32_t vertex_gather_mask;
   /* A later draw that changes only the vertex default uniforms can reuse
    * the last full draw's state with a new shared register upload. */
   struct {
      uint64_t generation, constant_changes;
      const struct pvr_native_constant_stage *known;
      uint64_t resources, buffer_changes;
      uint32_t preamble, spill[3], scratch[3];
      unsigned uniform_dwords, shareds, uniform_results, preamble_temps, literal_start, vertex_limit;
      unsigned spill_start, scratch_start;
      bool has_spill, has_scratch;
      bool ready;
      /* Other vertex buffers with the same stream layout need only a new
       * fetch program and the recorded VDM state with its address. */
      struct pvr_native_vertex_stream streams[PVR_NATIVE_VERTEX_STREAMS];
      uint32_t vertex_state[5], vertex_usc;
      unsigned stream_count, vertex_temps;
      bool fetch_ready;
   } vertex_upload;
   uint32_t vertex_state[5];
   bool vertex_state_valid;
   bool reads_color, samples_depth, punch_through, depth_feedback, depth_bias_enabled;
   bool writes_zs;
   bool can_order_tile_passes;
   uint8_t isp_user_pass;
   bool fragment_accesses_buffers, external_shader_writes, geometry_can_overlap;
   bool external_fragment_only;
#ifdef HAVE_POWERVR
   struct native_shared_bo *shared_reads[PVR_NATIVE_MAX_RENDER_WAITS];
   unsigned shared_read_count;
#endif
};

/* A cached program records the last submission that drew with it. The
 * generation changes whenever its slot is refilled, which invalidates
 * offsets remembered by compiled pairs.
 */
struct native_usc_cache_entry {
   uint32_t hash, size, generation, slot;
   uint64_t serial;
};

struct native_usc_ref {
   uint32_t offset, generation;
};

enum native_priority {
   NATIVE_PRIORITY_NORMAL,
   NATIVE_PRIORITY_LOW,
   NATIVE_PRIORITY_HIGH,
   NATIVE_PRIORITY_COUNT,
};

static const int32_t native_priority_value[NATIVE_PRIORITY_COUNT] = {
   [NATIVE_PRIORITY_NORMAL] = DRM_PVR_CTX_PRIORITY_NORMAL,
   [NATIVE_PRIORITY_LOW] = DRM_PVR_CTX_PRIORITY_LOW,
   [NATIVE_PRIORITY_HIGH] = DRM_PVR_CTX_PRIORITY_HIGH,
};

struct native_render_slot {
   uint32_t geometry_sync, fragment_sync;
   uint64_t serial;
   unsigned large_usc_used, first_command, command_count;
   enum native_priority priority;
   bool busy, geometry_pending, fragment_accesses_buffers, external_shader_writes;
};

struct native_render {
   struct pvr_native_render_static static_bo;
   struct pvr_native_render_context contexts[NATIVE_PRIORITY_COUNT];
   struct pvr_native_free_list global;
   struct native_render_target targets[24], *target;
   struct native_render_batch batch;
   struct native_render_slot slots[render_slots];
   struct native_usc_cache_entry usc_cache[usc_cache_slots];
   struct pvr_native_bo commands, border, pds, usc, large_usc, tiles;
   size_t tile_stride;
   pco_shader *color_load[2][PIPE_FORMAT_COUNT];
   pco_shader *ms_color_load[2][PIPE_FORMAT_COUNT];
   pco_shader *mrt_load;
   struct pvr_native_color_layout mrt_load_layout;
   unsigned mrt_load_volume_mask;
   struct {
      pco_shader *shader;
      struct pvr_native_eot_template program;
   } mrt_eot[PVR_NATIVE_COLOR_ATTACHMENTS + 1][PVR_NATIVE_TILE_BUFFERS + 1];
   uint64_t va, contexts_va, rt_start, rt_sequence, submit_serial;
   unsigned next_slot, slot_count, command_cursor;
   uint8_t command_owner[shared_command_draws];
   struct native_render_target overlap_target;
   /* The cropped size wanted by recent batches, and the datasets made for such sizes. */
   unsigned crop_width, crop_height, crop_uses, crop_targets;
   bool crop_failed;
};

struct native_vertex_cache {
   struct pvr_native_bo bo;
   uint64_t invariant_words;
   uint32_t first_vertex[PVR_NATIVE_VERTEX_INPUT_DWORDS];
   struct pvr_native_vertex_stream streams[PVR_NATIVE_VERTEX_STREAMS];
   struct pvr_native_vertex_stream output[4];
   uint64_t revisions[PVR_NATIVE_VERTEX_STREAMS];
   size_t index_offset;
   struct pvr_native_index_split split;
   unsigned count, vertices, index_size, output_count;
   struct native_cull_mesh *cull;
   unsigned unique, bounds_word;
   bool bounds_ready;
   struct native_position_box {
      float lo[3], hi[3];
   } bounds[64];
   bool packed, allow_split;
};

struct native_indexed_draw {
   uint64_t address;
   unsigned size, vertex_count, min_index;
   int32_t bias;
   bool private_buffer, primitive_restart;
   uint32_t restart_index;
};

struct native_index_range {
   uint64_t revision;
   uint32_t offset, count, size, min, max, restart_index;
   bool primitive_restart;
};

/* Draws whose keys share a set can all stay cached. */
enum { native_index_range_ways = 4 };

/* A texture without an exported fence still belongs to the current
 * batch, or must be held until a later submission or a full drain. */
enum {
   native_retire_unfenced = -2,
   native_retire_ready = -1,
   native_cached_texture_min = 4 * 1024 * 1024,
   native_cached_texture_max = 64 * 1024 * 1024,
   native_texture_cache_max = 352 * 1024 * 1024,
   native_texture_retire_slots = 16,
   native_buffer_retire_slots = 48,
   native_retire_buffer_max = 64 * 1024,
};

struct native_texture_clear {
   struct util_queue_fence done;
   void *map;
   size_t size;
   int fence_fd;
   bool zeroed;
};

struct native_retired_texture {
   struct pvr_native_bo bo;
   struct native_texture_clear *clear;
   int fence_fd;
   int64_t reuse_until;
};

struct native_color_snapshot_key {
   uint64_t source_revision;
   uint32_t texture[PVR_NATIVE_TEXTURE_STATE_DWORDS];
   struct pipe_viewport_state viewport;
   float clip[2][4], uv[2][4];
   unsigned vs_size, fs_size;
   uint8_t vs[384], fs[384];
};

enum { native_constant_source_block = 4 };

struct native_constant_tile {
   uint32_t rgba, uniform;
};

struct native_constant_run {
   uint32_t rgba;
   unsigned right;
};

struct native_snapshot_classifier {
   pco_shader *shader;
   struct pvr_native_compute_resources resources;
   struct pvr_native_bo map;
   struct native_constant_run *runs;
   unsigned width, height;
   uint64_t generation;
   bool valid;
};


struct native_color_snapshot {
   struct native_resource *owner;
   struct pvr_native_bo bo;
   struct native_color_snapshot_key key;
   unsigned compression_header;
   /* Physical pixels can differ from the cached image inside this box. */
   struct pipe_scissor_state dirty;
   struct native_damage_regions regions;
   uint64_t storage_revision, generation;
   struct native_snapshot_classifier classifier;
   struct native_constant_filter_pass *constant_pass;
   struct native_snapshot_coverage *coverage;
   bool active, valid;
};

struct native_snapshot_copy {
   struct native_color_snapshot_key key;
   struct pipe_scissor_state source_dirty;
   uint64_t storage_revision;
};

struct native_channel_cache {
   struct native_resource *image;
   uint64_t revisions[2], addresses[2], observed[2];
};

struct native_screen {
   struct pipe_screen base;
   struct slab_parent_pool transfer_pool; /* For threaded contexts. */
   /* pvr_native_submit_serial() when the device was last seen idle. */
   uint64_t idle_submit_serial;
   /* CPUs with the highest capacity when capacities differ, else 0. */
   uint32_t fast_cpus;
   bool idle_seen;
   struct util_vma_heap general, visibility;
   struct pvr_native_bo pds, usc, copy_pds, copy_usc, mip_pds, mip_usc, color_scratch;
   struct native_color_snapshot snapshot;
   struct {
      struct pvr_native_bo bo;
      int fence_fd;
   } idle_upload[4];
   struct native_retired_texture retired_textures[native_texture_retire_slots +
                                                  native_buffer_retire_slots];
   size_t cached_texture_bytes, texture_cache_limit;
   struct util_queue texture_clear_queue;
   struct drm_pvr_heap heaps[DRM_PVR_HEAP_COUNT];
   struct pvr_device_info info;
   struct nir_shader_compiler_options nir_options;
   pco_ctx *compiler;
   struct disk_cache *disk_cache;
   struct native_render render;
   struct native_transfer *idle_buffer_transfer;
   uint64_t next_vertex_map, submitted_vertex_map;
   struct pvr_native_cdm cdm[NATIVE_PRIORITY_COUNT];
   uint64_t compute_context_va[NATIVE_PRIORITY_COUNT];
   struct pvr_native_bo compute_commands, compute_shader, compute_shared_spill;
   struct pvr_native_bo compute_private;
   struct native_spill_buffer {
      struct pvr_native_bo bo;
      unsigned stride;
   } vertex_spill, geometry_spill, fragment_spill,
     vertex_scratch, geometry_scratch, fragment_scratch;
   unsigned compute_local_mem_dwords;
   uint64_t compute_va;
   uint32_t compute_sync;
   uint32_t timestamp_tail;
   struct pvr_native_bo idle_timestamp_page;
   struct native_vertex_cache vertex_cache;
   struct pvr_native_bo culled_indices[render_slots];
   uint64_t cull_upload[render_slots], cull_serial;
   struct native_index_range index_ranges[1024];
   uint64_t resource_revision;
   /* Revision of the color buffer whose reservation holds the completion
    * of the last render batch as a write fence. Zero if there is none. */
   uint64_t published_color_revision;
   struct native_channel_cache channel_cache;
   struct native_box_cache {
      struct pvr_native_bo bo;
      struct native_box_key {
         uint64_t revision, program;
         struct pvr_point_box box;
         uint8_t wrap[2], swizzle[4];
      } key, observed;
      unsigned uses, header;
   } box_cache;
   struct native_filter_cache {
      struct pvr_native_bo bo;
      uint64_t revision, address, observed;
      unsigned header;
   } filter_cache;
   int fd;
   uint32_t vm, transfer, sync;
   uint32_t signaled_sync;
   unsigned mip_shader_temps[2], copy_shader_temps[PVR_COPY_AFFINE + 1];
   unsigned copy_shader_offset[PVR_COPY_AFFINE + 1];
   bool fixed_mip_unavailable;
   unsigned resolve_temps[2];
   struct {
      uint32_t sync;
      bool pending;
      bool private_mip_after_render;
   } copy_slots[8];
   unsigned copy_next;
   bool copy_is_tail, unpublished_writes;
   bool order_next_render_after_tail;
   enum pipe_format resolve_format[2];
   mtx_t mutex;
   bool lost, mip_shader_ready[2];
#ifdef HAVE_POWERVR
   struct renderonly *ro;
   struct list_head shared_bos;
   bool can_publish_syncobj;
#endif
   _Alignas(16) uint32_t mip_scratch[8192];
};

#ifdef HAVE_POWERVR
struct native_shared_bo {
   struct list_head link;
   struct pvr_native_bo bo;
   unsigned refs;
   int dma_fd;
   bool explicit_flush_exported, implicit_flush_required;
};
#endif

struct native_depth_slice {
   size_t shadow_offset;
   uint64_t clear_value;
   uint64_t stored_clear, stored_revision;
   struct pipe_scissor_state stored_draw;
   bool valid, pending_clear, shadow_dirty;
};

struct native_resource {
   /* threaded_resource starts with the pipe_resource. */
   union {
      struct pipe_resource base;
      struct threaded_resource tres;
   };
   struct native_snapshot_copy *snapshot_copy;
   struct pvr_native_bo scalar_image;
   uint64_t scalar_revision;
   struct pvr_native_bo bo;
   unsigned stride;
   size_t image_layer_stride;
   size_t compression_header;
   size_t depth_header;
   struct native_depth_slice depth_zero, *depth_slices;
   struct pipe_scissor_state damage;
   struct pipe_scissor_state mip_base_box, mip_chain_box;
   uint64_t mip_base_revision, mip_chain_revision, mip_store_revision;
   uint32_t mip_chain_clear;
   unsigned mip_chain_last, mip_chain_fixed_from;
   uint64_t revision, opaque_alpha_revision, cpu_vertex_revision;
   uint32_t opaque_alpha_levels;
   uint32_t clear_color[PVR_NATIVE_COLOR_OUTPUT_DWORDS];
   unsigned write_maps, texture_maps;
   bool pristine_clear, pending_clear, stream_upload, twiddled, depth_texture, scanout_fbc;
   bool legacy_linear_scanout, compress_on_clear;
   bool gpu_accessed, depth_compressed;
   /* Set once the GPU may write this buffer, and never cleared. Its mapping
    * may then be out of date when a draw is recorded. */
   bool gpu_write_binding;
#ifdef HAVE_POWERVR
   struct renderonly_scanout *scanout;
   bool creating_scanout;
   struct native_shared_bo *shared;
#endif
};

struct native_transfer {
   union {
      struct pipe_transfer base;
      struct threaded_transfer ttr;
   };
   uint32_t *linear;
   struct pipe_resource *staging;
   bool staging_dirty, tracks_texture_map, regional_fbc;
};

struct native_vertex_elements {
   enum pipe_format formats[VERT_ATTRIB_MAX];
   struct {
      unsigned buffer, offset, stride, dwords, divisor;
   } attrs[PVR_NATIVE_VERTEX_STREAMS];
   unsigned count, dwords;
   bool has_instance_attributes;
};

static const struct native_vertex_elements native_empty_elements;

struct native_uniforms {
   struct pipe_resource *buffer;
   unsigned offset, dwords;
   uint32_t values[PVR_NATIVE_VERTEX_CONSTANT_DWORDS];
};

struct native_uniform_buffer {
   struct pipe_resource *buffer;
   unsigned offset, size;
};

struct native_compute_state {
   pco_shader *shader, *shared_init;
   struct pvr_native_compute_resources resources;
};

/* These generated stages bake draw layout into NIR. Key the cached copy by
 * the complete lowered representation, including XFB and shader metadata. */
enum native_tess_stage { native_tess_vs, native_tess_cs, native_tess_tes, native_tess_stage_count };
struct native_tess_stage_entry {
   struct blob key;
   nir_shader *nir;
   struct native_compute_state compute;
   bool has_memory_effects;
};

struct native_tess_mesh_key {
   uint32_t levels[6];
   uint8_t domain, partitioning, points, ccw;
};

struct native_tess_mesh {
   struct native_tess_mesh_key key;
   unsigned count;
   struct pipe_resource *coords, *offsets, *indices;
};

struct native_shader_pair {
   pco_shader *vs, *gs, *fs;
   uint32_t vs_hash, fs_hash;
   struct native_usc_ref vs_usc, fs_usc;
   bool has_loops, bounded_geometry_replay;
   struct pvr_point_box box;
   bool samples_box_sums;
   const struct pvr_native_dynamic_filter *dynamic_filter;
   struct pvr_native_shader_resources resources;
};

struct native_recurring_material {
   uint32_t words[32];
   unsigned observations, hash;
   struct native_shader_pair pair;
};

/* A material may animate a few uniforms while its remaining transform stays
 * fixed. Keep one partial variant, with exact bit checks on every baked word. */
struct native_partial_material {
   struct native_recurring_material material;
   uint32_t fixed;
};

struct native_shader_variant {
   const nir_shader *vs, *gs, *fs;
   struct native_compute_state *compute;
   struct native_uniform_buffer compute_ubos[PVR_NATIVE_UBO_COUNT + 1];
   struct native_uniform_buffer compute_ssbos[PVR_NATIVE_SSBO_COUNT];
   struct native_uniform_buffer tcs_ssbos[PVR_NATIVE_TESS_INPUT_INDEX];
   struct native_uniform_buffer tes_ssbos[PVR_NATIVE_TESS_OFFSETS];
   struct pipe_image_view compute_images[PVR_NATIVE_IMAGES];
   const struct native_vertex_elements *elements;
   const struct pipe_blend_state *blend;
   enum pipe_format color_formats[PVR_NATIVE_COLOR_ATTACHMENTS];
   unsigned vertex_dwords, fragment_dwords;
   int texture_alpha;
   struct pvr_native_sampler_modes sampler_modes;
   uint32_t single_level_filter;
   struct pvr_native_shadow_state shadow;
   bool halfz, points, flip_point_coord, stippled, normalized_samples, geometry_query, ordered_xfb, layered, depth_clamp;
   float fixed_point_size;
   struct pvr_native_filter_draw_key filter;
   struct native_shader_pair compiled, specialized, refined, mesh_pair, varying_pair;
   const struct native_shader_pair *mesh_parent;
   struct pvr_native_vertex_constants mesh_inputs;
   struct pvr_native_varying_constants varying_constants;
   bool varying_attempted;
   struct pvr_native_specialization specialization;
   BITSET_DECLARE(refined_fragment_words, PVR_NATIVE_FRAGMENT_CONSTANT_DWORDS);
   unsigned uniform_observations, specialization_attempts;
   unsigned fragment_refinement_draws;
   struct native_shader_pair stable_fragment_pair;
   uint32_t stable_fragment_words[PVR_NATIVE_FRAGMENT_CONSTANT_DWORDS];
   unsigned stable_fragment_draws;
   struct native_recurring_material *recurring[4];
   struct native_partial_material *partial_material;
   unsigned samples, sample_mask;
   bool ignore_sample_mask_out;
};

struct native_sampler_bindings {
   const struct pipe_sampler_state *samplers[PVR_NATIVE_SAMPLERS];
   struct pipe_sampler_view *textures[PVR_NATIVE_SAMPLERS];
   uint32_t lod_crossover;
   uint32_t unbounded_samples;
   /* Slots known to have no texture. A clear bit only means that the slot
    * has to be checked, so zero-initialized bindings are always valid. */
   uint32_t empty_textures;
};

#define native_foreach_texture(i, bindings) \
   u_foreach_bit(i, ~(bindings)->empty_textures & BITFIELD_MASK(PVR_NATIVE_SAMPLERS))

struct native_query {
   struct threaded_query tq; /* Must be first, see u_threaded_context.h. */
   struct pvr_native_bo counters;
   struct pipe_resource *xfb_counters;
   uint64_t primitives;
   uint32_t samples;
   unsigned xfb_mask, xfb_room;
   unsigned xfb_start[PIPE_MAX_SO_BUFFERS], xfb_step[PIPE_MAX_SO_BUFFERS];
   enum pipe_query_type type;
   uint32_t timestamp_sync;
   bool complete;
   bool timestamp_read;
};

struct native_color_slice {
   unsigned level, layer, layers;
   enum pipe_format format;
};

struct native_stream_output_target {
   struct pipe_stream_output_target base;
   struct pipe_resource *counter;
   unsigned stride;
};

struct native_fragment_state {
   nir_shader *original, *packed;
   unsigned rgb, red;
   unsigned point_unit;
   uint64_t filter_id;
   bool attempted, needs_opaque;
};

struct native_context {
   struct pipe_context base;
   enum native_priority priority;
#ifdef HAVE_POWERVR
   struct primconvert_context *primconvert, *gs_primconvert;
#endif
   uint64_t draw_generation, vertex_constant_changes, vertex_buffer_changes;
   bool unfilled_back_face, smooth_line;
   bool present_flushed;
   struct native_query *query, *primitives_generated, *primitives_emitted;
   struct pvr_native_bo occlusion_counter;
   struct native_query *render_predicate;
   bool render_predicate_inverted;
   struct pipe_stream_output_target *xfb_targets[PIPE_MAX_SO_BUFFERS];
   unsigned xfb_count, xfb_vertices;
   bool queries_enabled;
   struct pipe_resource *color[PVR_NATIVE_COLOR_ATTACHMENTS], *depth, *vertices[PVR_NATIVE_VERTEX_STREAMS];
   struct pipe_resource *depth_only_color;
   struct native_color_slice color_slice[PVR_NATIVE_COLOR_ATTACHMENTS];
   unsigned depth_level, depth_layer, depth_layers;
   unsigned framebuffer_width, framebuffer_height, framebuffer_layers, framebuffer_layer;
   struct native_context *mip_blit;
   unsigned vertex_offset[PVR_NATIVE_VERTEX_STREAMS];
   const struct native_vertex_elements *elements;
   const struct pipe_depth_stencil_alpha_state *dsa;
   const struct pipe_rasterizer_state *rasterizer;
   const struct pipe_blend_state *blend;
   struct pipe_blend_color blend_color;
   struct pipe_stencil_ref stencil_ref;
   struct native_sampler_bindings vertex_samplers, geometry_samplers, fragment_samplers, compute_samplers;
   struct native_sampler_bindings tcs_samplers, tes_samplers;
   struct pipe_viewport_state viewport;
   struct pipe_scissor_state scissor;
   struct pipe_poly_stipple polygon_stipple;
   bool has_viewport, invalid_viewport;
   uint32_t sample_mask;
   unsigned min_samples;
   const nir_shader *vs, *gs, *fs, *tcs, *tes;
   struct native_fragment_state *fragment_state;
   unsigned patch_vertices;
   struct native_uniform_buffer tcs_ubos[PVR_NATIVE_UBO_COUNT + 1];
   struct native_uniform_buffer tes_ubos[PVR_NATIVE_UBO_COUNT + 1];
   struct native_compute_state *compute;
   struct native_uniform_buffer compute_ubos[PVR_NATIVE_UBO_COUNT + 1];
   struct native_uniform_buffer vertex_ssbos[PVR_NATIVE_SSBO_COUNT];
   struct native_uniform_buffer fragment_ssbos[PVR_NATIVE_SSBO_COUNT];
   struct native_uniform_buffer compute_ssbos[PVR_NATIVE_SSBO_COUNT];
   struct native_uniform_buffer tcs_ssbos[PVR_NATIVE_TESS_INPUT_INDEX];
   struct native_uniform_buffer tes_ssbos[PVR_NATIVE_TESS_OFFSETS];
   struct pipe_image_view vertex_images[PVR_NATIVE_IMAGES], fragment_images[PVR_NATIVE_IMAGES];
   struct pipe_image_view compute_images[PVR_NATIVE_IMAGES];
   /* Keep common render-state working sets resident across frames. */
   struct native_tess_stage_entry tess_stages[native_tess_stage_count][4];
   unsigned tess_next[native_tess_stage_count];
   struct native_tess_mesh tess_meshes[8];
   unsigned tess_mesh_next;
   nir_shader *tess_capture_fs;
   struct native_shader_variant *variants[48];
   struct native_uniforms vertex_uniforms, geometry_uniforms, fragment_uniforms;
   struct native_uniform_buffer vertex_ubos[PVR_NATIVE_UBO_COUNT];
   struct native_uniform_buffer geometry_ubos[PVR_NATIVE_UBO_COUNT];
   struct native_uniform_buffer fragment_ubos[PVR_NATIVE_UBO_COUNT];
};

struct native_snapshot_coverage {
   struct native_context ctx;
   struct native_resource vertex;
};

static bool native_materialize_clear(struct native_screen *screen, struct native_resource *target);
static enum pipe_format native_color_output_format(enum pipe_format format);
static unsigned native_sampler_swizzle(enum pipe_format format, unsigned component);
static bool native_submit_draws_locked(struct native_screen *screen);
static uint32_t native_render_tail_sync(const struct native_screen *screen);
static bool native_finish_draws_locked(struct native_screen *screen);
static bool native_wait_vertex_buffers_locked(struct native_screen *screen);
static void native_flush(struct pipe_context *base, struct pipe_fence_handle **fence, unsigned flags);
static bool native_copy_color(struct pipe_context *base, struct pipe_resource *dst, struct pipe_resource *src);
static bool native_compute_free_buffer(struct native_screen *screen, struct pvr_native_bo *bo);
static bool native_copy_color_region(struct native_screen *screen, struct native_resource *dst,
                                       struct native_resource *src, const struct pipe_box *box);
static bool native_transfer_fbc_region(struct pipe_context *ctx, struct native_transfer *map,
                                       struct native_resource *image, const struct pipe_box *box, bool write);
static bool native_compute_decompress(struct pipe_context *base, struct native_resource *image);
static bool native_make_depth_plain_locked(struct native_screen *screen, struct native_resource *res);
#ifdef HAVE_POWERVR
static bool native_make_export_linear_locked(struct native_screen *screen, struct native_resource *res);
static bool native_fbc_modifier_resource(const struct native_screen *screen, const struct pipe_resource *templ);
#endif
static struct native_resource native_mip_color_view(struct native_resource *res, unsigned level);
static int native_transfer_mips_locked(struct native_screen *screen, struct native_resource *res,
                                       unsigned first, unsigned last, unsigned fixed_from);
static bool native_blit_mipmap(struct pipe_context *base, struct native_resource *res,
                              unsigned first_level, unsigned last_level);

static int native_export_sync_file(struct native_screen *screen, uint32_t handle)
{
   struct drm_syncobj_handle sync_file = {
      .handle = handle,
      .flags = DRM_SYNCOBJ_HANDLE_TO_FD_FLAGS_EXPORT_SYNC_FILE,
   };
   return pvr_native_ioctl(screen->fd, DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, &sync_file) ? -1 : sync_file.fd;
}

#ifdef HAVE_POWERVR
/* Add a completion fence to a DMA-BUF reservation without creating a sync
 * file. The caller publishes through a sync file when this returns false.
 */
static bool native_publish_syncobj(struct native_screen *screen, int dma_fd,
                                   uint32_t completion, unsigned access)
{
   if (!screen->can_publish_syncobj || dma_fd < 0 || !completion)
      return false;

   struct drm_pvr_ioctl_publish_syncobj_args args = {
      .dma_buf_fd = dma_fd,
      .syncobj = completion,
      .flags = access,
   };
   return !pvr_native_ioctl(screen->fd, DRM_IOCTL_PVR_PUBLISH_SYNCOBJ, &args);
}
#endif

static bool native_upload_ready(int fence_fd)
{
   if (fence_fd < 0)
      return true;

   struct pollfd fence = {.fd = fence_fd, .events = POLLIN};
   return poll(&fence, 1, 0) == 1 && (fence.revents & POLLIN) &&
          !(fence.revents & (POLLERR | POLLNVAL));
}

static uint64_t native_image_address(struct native_resource *res)
{
   res->gpu_accessed = true;
   return res->bo.address + (res->depth_compressed ? res->depth_header : res->compression_header);
}

static bool native_owns_resource(const struct pipe_screen *screen, const struct pipe_resource *resource)
{
   struct pipe_screen *owner = resource->screen;
   return owner == screen || (owner->get_driver_pipe_screen && owner->get_driver_pipe_screen(owner) == screen);
}

#define NATIVE_GPU_NAME "PowerVR BXM-4-64"

static const char *native_get_name(struct pipe_screen *screen)
{
   return EXPEJ_GL_RENDERER;
}

static const char *native_get_vendor(struct pipe_screen *screen)
{
   return "Mesa";
}

static const char *native_get_device_vendor(struct pipe_screen *screen)
{
   return "Imagination Technologies";
}

static int native_get_screen_fd(struct pipe_screen *base)
{
   return ((struct native_screen *)base)->fd;
}

static bool native_texture_is_array(enum pipe_texture_target target)
{
   return target == PIPE_TEXTURE_1D_ARRAY || target == PIPE_TEXTURE_2D_ARRAY ||
          target == PIPE_TEXTURE_CUBE_ARRAY;
}

static bool native_vertex_format_supported(enum pipe_format format)
{
   /* Vertex DMA fetches whole words. PCO unpacks integer channels from
    * those words and supplies the missing components in the vertex shader.
    */
   switch (format) {
   case PIPE_FORMAT_R8G8B8A8_UINT:
   case PIPE_FORMAT_R8G8B8A8_SINT:
   case PIPE_FORMAT_R16G16_UINT:
   case PIPE_FORMAT_R16G16_SINT:
   case PIPE_FORMAT_R16G16B16A16_UINT:
   case PIPE_FORMAT_R16G16B16A16_SINT:
   case PIPE_FORMAT_B8G8R8A8_UNORM:
      return true;
   default:
      break;
   }

   const unsigned bytes = util_format_get_blocksize(format);
   const unsigned components = util_format_get_nr_components(format);
   if (bytes == 4 && components == 4 &&
       util_format_get_component_bits(format, UTIL_FORMAT_COLORSPACE_RGB, 0) == 10)
      return true;

   return (util_format_is_float(format) || util_format_is_pure_integer(format)) &&
          bytes == components * sizeof(uint32_t);
}

static bool
native_compute_image_format(enum pipe_format format)
{
   switch (format) {
   case PIPE_FORMAT_R8G8B8A8_UNORM:
   case PIPE_FORMAT_R8G8B8A8_SNORM:
   case PIPE_FORMAT_R8G8B8A8_UINT:
   case PIPE_FORMAT_R8G8B8A8_SINT:
   case PIPE_FORMAT_R16G16B16A16_FLOAT:
   case PIPE_FORMAT_R16G16B16A16_UINT:
   case PIPE_FORMAT_R16G16B16A16_SINT:
   case PIPE_FORMAT_R32G32B32A32_FLOAT:
   case PIPE_FORMAT_R32G32B32A32_UINT:
   case PIPE_FORMAT_R32G32B32A32_SINT:
   case PIPE_FORMAT_R32_FLOAT:
   case PIPE_FORMAT_R32_UINT:
   case PIPE_FORMAT_R32_SINT:
      return true;
   default:
      return false;
   }
}

enum {
   native_texel_buffer_alignment = 16,
   native_texel_buffer_width = 8192,
   native_texel_buffer_elements = 65536,
};

static bool native_shareable_color_format(enum pipe_format format)
{
   switch (format) {
   case PIPE_FORMAT_R8G8B8A8_UNORM:
   case PIPE_FORMAT_B8G8R8A8_UNORM:
   case PIPE_FORMAT_R8G8B8X8_UNORM:
   case PIPE_FORMAT_B8G8R8X8_UNORM:
   case PIPE_FORMAT_R16G16B16A16_FLOAT:
      return true;
   default:
      return false;
   }
}

static bool native_is_format_supported(struct pipe_screen *screen, enum pipe_format format,
                                        enum pipe_texture_target target, unsigned samples,
                                        unsigned storage_samples, unsigned bind)
{
   samples = MAX2(samples, 1);
   storage_samples = MAX2(storage_samples, 1);
   if (format == PIPE_FORMAT_NONE && target == PIPE_TEXTURE_2D && bind == PIPE_BIND_RENDER_TARGET)
      return samples == storage_samples && (samples == 1 || samples == 2 || samples == 4);
   if (samples > 1 || storage_samples > 1) {
      if (samples != storage_samples || (samples != 2 && samples != 4) ||
          (target != PIPE_TEXTURE_2D && target != PIPE_TEXTURE_2D_ARRAY))
         return false;
      if (format == PIPE_FORMAT_X24S8_UINT || format == PIPE_FORMAT_X32_S8X24_UINT)
         return bind == PIPE_BIND_SAMPLER_VIEW;
      if (format == PIPE_FORMAT_S8_UINT || format == PIPE_FORMAT_Z24X8_UNORM ||
          format == PIPE_FORMAT_Z16_UNORM ||
          pvr_native_zs_packed(format) || pvr_native_zs_float(format))
         return !(bind & ~(PIPE_BIND_DEPTH_STENCIL | PIPE_BIND_SAMPLER_VIEW));
      return pvr_native_render_format_supported(format) && pvr_native_tpu_format(format) >= 0 &&
             !(bind & ~(PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_BLENDABLE));
   }
   if (target == PIPE_BUFFER) {
      if (bind == PIPE_BIND_SAMPLER_VIEW)
         return pvr_native_tpu_format(format) >= 0 && !util_format_is_depth_or_stencil(format);
      if (bind == PIPE_BIND_SHADER_IMAGE)
         return native_compute_image_format(format);
      bool valid = format == PIPE_FORMAT_NONE || format == PIPE_FORMAT_R8_UNORM;
      if (format != PIPE_FORMAT_NONE && bind == PIPE_BIND_VERTEX_BUFFER)
         valid = native_vertex_format_supported(format);
      return valid && samples <= 1 && storage_samples <= 1 &&
             !(bind & ~(PIPE_BIND_VERTEX_BUFFER | PIPE_BIND_INDEX_BUFFER |
                        PIPE_BIND_CONSTANT_BUFFER | PIPE_BIND_VERTEX_STATE | PIPE_BIND_STREAM_OUTPUT |
                        PIPE_BIND_SHADER_BUFFER | PIPE_BIND_COMMAND_ARGS_BUFFER));
   }
   if (format == PIPE_FORMAT_X24S8_UINT || format == PIPE_FORMAT_X32_S8X24_UINT)
      return samples <= 1 && storage_samples <= 1 && bind == PIPE_BIND_SAMPLER_VIEW &&
             (target == PIPE_TEXTURE_2D || target == PIPE_TEXTURE_CUBE || native_texture_is_array(target));
   if (format == PIPE_FORMAT_S8_UINT)
      return samples <= 1 && storage_samples <= 1 &&
             (target == PIPE_TEXTURE_2D || target == PIPE_TEXTURE_CUBE || native_texture_is_array(target)) &&
             !(bind & ~(PIPE_BIND_DEPTH_STENCIL | PIPE_BIND_SAMPLER_VIEW));
   if (format == PIPE_FORMAT_Z16_UNORM || format == PIPE_FORMAT_Z24X8_UNORM || pvr_native_zs_packed(format) || pvr_native_zs_float(format))
      return samples <= 1 && storage_samples <= 1 &&
             (target == PIPE_TEXTURE_2D || target == PIPE_TEXTURE_RECT || target == PIPE_TEXTURE_1D ||
              target == PIPE_TEXTURE_CUBE || native_texture_is_array(target)) &&
             !(bind & ~(PIPE_BIND_DEPTH_STENCIL | PIPE_BIND_SAMPLER_VIEW));
   if (samples > 1 || storage_samples > 1 || pvr_native_tpu_format(format) < 0)
      return false;
   if (bind & PIPE_BIND_SHADER_IMAGE) {
      if (target == PIPE_TEXTURE_1D || !native_compute_image_format(format))
         return false;
      bind &= ~PIPE_BIND_SHADER_IMAGE;
   }
   unsigned render = pvr_native_render_format_supported(format) ?
      PIPE_BIND_RENDER_TARGET | PIPE_BIND_BLENDABLE : 0;
   if (target == PIPE_TEXTURE_CUBE || target == PIPE_TEXTURE_1D || native_texture_is_array(target))
      return !(bind & ~(PIPE_BIND_SAMPLER_VIEW | render));
   if (target == PIPE_TEXTURE_3D)
      return !(bind & ~(PIPE_BIND_SAMPLER_VIEW | render));
   if (target != PIPE_TEXTURE_2D && target != PIPE_TEXTURE_RECT)
      return false;
   unsigned supported = PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_LINEAR | render;
   if (native_shareable_color_format(format))
      supported |= PIPE_BIND_DISPLAY_TARGET | PIPE_BIND_SCANOUT | PIPE_BIND_SHARED;
   return !(bind & ~supported);
}

static size_t native_mip_layout(const struct pipe_resource *texture, unsigned level,
                                unsigned *side)
{
   unsigned width = util_next_power_of_two(texture->width0);
   unsigned height = util_next_power_of_two(texture->height0);
   unsigned depth = util_next_power_of_two(texture->depth0);
   unsigned alignment = texture->target == PIPE_TEXTURE_3D ? 4 : 1;
   unsigned cpp = util_format_get_blocksize(texture->format);
   size_t offset = 0;
   for (unsigned i = 0; i < level; i++) {
      offset += (size_t)align(width, alignment) * align(height, alignment) * align(depth, alignment) * cpp;
      width = u_minify(width, 1);
      height = u_minify(height, 1);
      depth = u_minify(depth, 1);
   }
   if (side) {
      /* The mip starts at its reserved offset, but the TPU and PBE
       * twiddle its texels using the rounded extent of that mip. */
      unsigned level_width = util_next_power_of_two(u_minify(texture->width0, level));
      unsigned level_height = util_next_power_of_two(u_minify(texture->height0, level));
      *side = MIN2(level_width, level_height);
   }
   return offset;
}

static size_t native_image_offset(const struct native_resource *res, unsigned level, unsigned layer)
{
   if (level && res->compression_header && res->base.last_level) {
      unsigned w = util_next_power_of_two(res->base.width0);
      unsigned h = util_next_power_of_two(res->base.height0);
      size_t offset = 0;
      for (unsigned i = 0; i < level; i++) {
         size_t body = (size_t)w * h * 4;
         /* The TPU advances using reserved dimensions, even for NPOT
          * levels whose logical extent falls below a compression block. */
         offset += MIN2(w, h) >= 8 ? body + MAX2(body / 32, 128) : align(body, 128);
         w = u_minify(w, 1);
         h = u_minify(h, 1);
      }
      return offset;
   }
   return layer * res->image_layer_stride + (level ? native_mip_layout(&res->base, level, NULL) : 0);
}

static enum pvr_native_fbc_layout native_fbc_layout(const struct native_resource *res)
{
   if (res->scanout_fbc)
      return PVR_NATIVE_FBC_16X4;
   return res->compression_header || res->depth_compressed ? PVR_NATIVE_FBC_8X8 : PVR_NATIVE_FBC_NONE;
}

static struct pvr_native_color_surface native_color_surface(struct native_resource *res,
                                                            struct native_color_slice slice)
{
   bool volume = res->base.target == PIPE_TEXTURE_3D;
   unsigned width = u_minify(res->base.width0, slice.level);
   unsigned height = u_minify(res->base.height0, slice.level);
   return (struct pvr_native_color_surface){
      .address = native_image_address(res) + native_image_offset(res, slice.level, slice.layer),
      .samples = MAX2(res->base.nr_samples, 1),
      .format = slice.format ? slice.format : res->base.format,
      .width = width, .height = height,
      .pitch = res->stride,
      .depth = volume ? u_minify(res->base.depth0, slice.level) : 0,
      .slice = volume ? slice.layer : 0,
      .fbc = res->base.last_level && MIN2(width, height) < 8 ? PVR_NATIVE_FBC_NONE : native_fbc_layout(res),
   };
}

static unsigned native_spread_bits(unsigned x)
{
   x = (x | (x << 8)) & 0x00ff00ff;
   x = (x | (x << 4)) & 0x0f0f0f0f;
   x = (x | (x << 2)) & 0x33333333;
   return (x | (x << 1)) & 0x55555555;
}

static unsigned native_twiddled_index(unsigned x, unsigned y, unsigned side)
{
   unsigned mask = side - 1;
   unsigned block = (x | y) >> util_logbase2(side);
   return block * side * side + (native_spread_bits(x & mask) << 1) + native_spread_bits(y & mask);
}

static unsigned native_zs_side(const struct pipe_resource *res)
{
   return MAX2(32, util_next_power_of_two(MIN2(res->width0, res->height0)));
}

static struct native_depth_slice *native_depth_slice(struct native_resource *res, unsigned level, unsigned layer)
{
   return res->depth_slices ? &res->depth_slices[layer * (res->base.last_level + 1) + level] : &res->depth_zero;
}

/* TPU mips have compact extents; the ISP requires at least two depth tiles. */
static void native_copy_depth_shadow(struct native_resource *res, unsigned level, unsigned layer, bool to_shadow)
{
   struct native_depth_slice *slice = native_depth_slice(res, level, layer);
   if (to_shadow)
      slice->stored_revision = 0;
   if (!slice->shadow_offset)
      return;

   unsigned width = u_minify(res->base.width0, level);
   unsigned height = u_minify(res->base.height0, level);
   unsigned side = util_next_power_of_two(MIN2(width, height));
   unsigned shadow_side = MAX2(side, 32);
   unsigned cpp = MAX2(res->base.nr_samples, 1) * util_format_get_blocksize(res->base.format);
   uint8_t *compact = (uint8_t *)res->bo.map + native_image_offset(res, level, layer);
   uint8_t *shadow = (uint8_t *)res->bo.map + slice->shadow_offset;
   for (unsigned y = 0; y < height; y++) {
      for (unsigned x = 0; x < width; x++) {
         unsigned a = native_twiddled_index(x, y, side);
         unsigned b = native_twiddled_index(x, y, shadow_side);
         if (to_shadow)
            memcpy(shadow + b * cpp, compact + a * cpp, cpp);
         else
            memcpy(compact + a * cpp, shadow + b * cpp, cpp);
      }
   }
   slice->shadow_dirty = false;
}

static bool native_resolve_depth_slice(struct native_screen *screen, struct native_resource *res,
                                       unsigned level, unsigned layer)
{
   struct native_depth_slice *slice = native_depth_slice(res, level, layer);
   if (!slice->pending_clear && !slice->shadow_dirty)
      return true;
   if (!native_finish_draws_locked(screen))
      return false;
   if (slice->pending_clear) {
      /* A full pending clear supersedes every pixel of a compressed image. */
      if (res->depth_compressed) {
         res->depth_compressed = false;
         slice->stored_revision = 0;
      }
      size_t offset = native_image_offset(res, level, layer);
      uint8_t *map = (uint8_t *)res->bo.map + offset;
      size_t bytes = res->depth_texture ?
         MAX2(res->base.nr_samples, 1) *
         (native_mip_layout(&res->base, level + 1, NULL) - native_mip_layout(&res->base, level, NULL)) :
         res->bo.size;
      if (res->base.format == PIPE_FORMAT_S8_UINT) {
         memset(map, slice->clear_value, bytes);
      } else {
         if (res->base.format == PIPE_FORMAT_Z16_UNORM) {
            uint16_t *pixels = (void *)map;
            for (size_t i = 0; i < bytes / sizeof(*pixels); i++)
               pixels[i] = slice->clear_value;
         } else if (res->base.format == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT) {
            uint64_t *pixels = (void *)map;
            for (size_t i = 0; i < bytes / sizeof(*pixels); i++)
               pixels[i] = slice->clear_value;
         } else {
            uint32_t *pixels = (void *)map;
            for (size_t i = 0; i < bytes / sizeof(*pixels); i++)
               pixels[i] = slice->clear_value;
         }
      }
      native_copy_depth_shadow(res, level, layer, true);
      slice->pending_clear = false;
      slice->valid = true;
   } else if (slice->shadow_dirty) {
      native_copy_depth_shadow(res, level, layer, false);
   }
   return true;
}

static bool native_resolve_depth_range(struct native_screen *screen, struct native_resource *res,
                                       unsigned first_level, unsigned last_level,
                                       unsigned first_layer, unsigned last_layer)
{
   for (unsigned layer = first_layer; layer <= last_layer; layer++)
      for (unsigned level = first_level; level <= last_level; level++)
         if (!native_resolve_depth_slice(screen, res, level, layer))
            return false;
   return true;
}

/* Volume images twiddle their 4x4x4 blocks in Y, X, Z bit order. Inside
 * each block, four 2D-twiddled slices follow one another in Z order.
 */
static unsigned native_volume_index(unsigned x, unsigned y, unsigned z,
                                    unsigned width, unsigned height, unsigned depth)
{
   unsigned index = (z & 3) << 4 | native_spread_bits(x & 3) << 1 | native_spread_bits(y & 3);
   unsigned bit = 6;
   for (unsigned i = 2; ((width | height | depth) >> i) > 1; i++) {
      if ((height >> i) > 1)
         index |= ((y >> i) & 1) << bit++;
      if ((width >> i) > 1)
         index |= ((x >> i) & 1) << bit++;
      if ((depth >> i) > 1)
         index |= ((z >> i) & 1) << bit++;
   }
   return index;
}

/* Walk the X bits of the Morton address within each square. This keeps
 * the 32-bit stores on a fixed-size copy and spreads the row and initial
 * column once per run instead of recomputing them for every texel. */
static void native_twiddle_store_32(uint8_t *tiled, const uint8_t *linear, unsigned stride,
                                    const struct pipe_box *box, unsigned side)
{
   const unsigned mask = side - 1;
   const unsigned column_bits = native_spread_bits(mask) << 1;
   const unsigned end_x = box->x + box->width;
   const unsigned end_y = box->y + box->height;
   for (unsigned y = box->y; y < end_y; y++) {
      const uint8_t *src = linear + (size_t)(y - box->y) * stride;
      const unsigned row = (y & ~mask) * side + native_spread_bits(y & mask);
      for (unsigned x = box->x; x < end_x;) {
         const unsigned block = x & ~mask;
         const unsigned end = MIN2(end_x, block + side);
         uint8_t *dst = tiled + 4 * (block * side + row);
         unsigned column = native_spread_bits(x & mask) << 1;
         for (; x < end; x++, src += 4) {
            memcpy(dst + 4 * column, src, 4);
            column = (column - column_bits) & column_bits;
         }
      }
   }
}

static void native_blit_zs_pixel(enum pipe_format dst_format, enum pipe_format src_format,
                                 uint8_t *dst, const uint8_t *src, unsigned mask);

static void native_twiddle_transfer(struct native_resource *texture,
                                    struct native_transfer *transfer, const struct pipe_box *box,
                                    bool store)
{
   const struct pipe_box *mapped = &transfer->base.box;
   unsigned side;
   size_t offset = native_mip_layout(&texture->base, transfer->base.level, &side);
   const bool zs = util_format_is_depth_or_stencil(texture->base.format);
   if (zs && !texture->depth_texture)
      side = native_zs_side(&texture->base);
   unsigned mask = side - 1;
   unsigned side_log = util_logbase2(side);
   bool volume = texture->base.target == PIPE_TEXTURE_3D;
   unsigned level = transfer->base.level;
   unsigned width = util_next_power_of_two(u_minify(texture->base.width0, level));
   unsigned height = util_next_power_of_two(u_minify(texture->base.height0, level));
   unsigned depth = util_next_power_of_two(u_minify(texture->base.depth0, level));
   unsigned cpp = util_format_get_blocksize(texture->base.format);
   unsigned samples = MAX2(texture->base.nr_storage_samples, 1);
   assert(samples == 1 || (!volume && (store || zs)));
   const unsigned aspect = transfer->base.usage &
      (PIPE_MAP_DEPTH_ONLY | PIPE_MAP_STENCIL_ONLY);
   const unsigned zs_mask = aspect == PIPE_MAP_DEPTH_ONLY ? PIPE_MASK_Z :
                            aspect == PIPE_MAP_STENCIL_ONLY ? PIPE_MASK_S : 0;
   if (store && !zs && !volume && cpp == 4 && samples == 1) {
      for (unsigned z = box->z; z < box->z + box->depth; z++) {
         uint8_t *tiled = (uint8_t *)texture->bo.map + z * texture->image_layer_stride + offset;
         const uint8_t *linear = (const uint8_t *)transfer->linear +
            (z - mapped->z) * transfer->base.layer_stride +
            (box->y - mapped->y) * transfer->base.stride + (box->x - mapped->x) * cpp;
         native_twiddle_store_32(tiled, linear, transfer->base.stride, box, side);
      }
      return;
   }
   unsigned end_x = box->x + box->width, end_y = box->y + box->height;
   unsigned end_z = box->z + box->depth;
   for (unsigned z = box->z; z < end_z; z++) {
      uint8_t *tiled = (uint8_t *)texture->bo.map + z * texture->image_layer_stride + offset;
      uint8_t *layer = (uint8_t *)transfer->linear + (z - mapped->z) * transfer->base.layer_stride;
      for (unsigned y = box->y; y < end_y; y++) {
         uint8_t *linear = layer + (y - mapped->y) * transfer->base.stride + (box->x - mapped->x) * cpp;
         unsigned row = native_spread_bits(y & mask);
         for (unsigned x = box->x; x < end_x; x++, linear += cpp) {
            unsigned block = (x | y) >> side_log;
            unsigned index = volume ? native_volume_index(x, y, z, width, height, depth) :
               (block << (2 * side_log)) | (native_spread_bits(x & mask) << 1) | row;
            uint8_t *pixel = tiled + (size_t)index * samples * cpp;
            if (!store) {
               memcpy(linear, pixel, cpp);
               continue;
            }
            for (unsigned sample = 0; sample < samples; sample++) {
               uint8_t *dst = pixel + sample * cpp;
               if (zs && samples > 1 && zs_mask)
                  native_blit_zs_pixel(texture->base.format, texture->base.format, dst, linear, zs_mask);
               else
                  memcpy(dst, linear, cpp);
            }
         }
      }
   }
   if (store && zs) {
      for (unsigned layer = box->z; layer < end_z; layer++) {
         native_copy_depth_shadow(texture, level, layer, true);
         native_depth_slice(texture, level, layer)->valid = true;
      }
   }
}

/* Only keep a bounded amount of private texture storage alive. Shared
 * resources still retire through their existing ownership path. */
static bool native_can_retire_texture(const struct native_resource *res)
{
   const struct pipe_resource *resource = &res->base;
   return resource->target == PIPE_TEXTURE_2D && !resource->last_level &&
          resource->bind == (PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW) &&
          resource->nr_samples <= 1 && resource->nr_storage_samples <= 1 &&
          (res->twiddled || (resource->flags == PIPE_RESOURCE_FLAG_TEXTURING_MORE_LIKELY &&
                             !res->scanout_fbc && res->bo.map)) &&
          !res->compression_header && res->bo.size <= 4 * 1024 * 1024;
}

static bool native_can_cache_texture(const struct native_resource *res, size_t size)
{
   const struct pipe_resource *resource = &res->base;
   const unsigned color = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW;
   const unsigned depth = PIPE_BIND_DEPTH_STENCIL;
   /* Retirement checks for shared handles and waits for the last GPU use.
    * Its worker clears the entire CPU-mapped BO, including any 16x4 header.
    * After that only the allocation size matters to its next owner. */
   bool reusable_layout = (!res->scanout_fbc && !res->compression_header) ||
                          (res->legacy_linear_scanout && res->scanout_fbc &&
                           resource->bind == color && res->bo.map);
   return resource->target == PIPE_TEXTURE_2D && !resource->last_level &&
          resource->nr_samples <= 1 && resource->nr_storage_samples <= 1 &&
          reusable_layout && size >= native_cached_texture_min && size <= native_cached_texture_max &&
          (resource->bind == color ||
           (!res->depth_texture && (resource->bind == depth ||
                                    resource->bind == (depth | PIPE_BIND_SAMPLER_VIEW))));
}

static void native_clear_idle_texture(void *data, void *unused, int thread_index)
{
   struct native_texture_clear *clear = data;
   if (clear->fence_fd >= 0) {
      struct pollfd fence = {.fd = clear->fence_fd, .events = POLLIN};
      if (poll(&fence, 1, 1000) != 1 || !(fence.revents & POLLIN) ||
          (fence.revents & (POLLERR | POLLNVAL)))
         return;
   }
   memset(clear->map, 0, clear->size);
   atomic_thread_fence(memory_order_release);
   clear->zeroed = true;
}

static void native_queue_texture_clear_locked(struct native_screen *screen,
                                               struct native_retired_texture *retired)
{
   if (!retired->reuse_until || retired->clear)
      return;
   struct native_texture_clear *clear = malloc(sizeof(*clear));
   if (!clear)
      return;
   *clear = (struct native_texture_clear){
      .map = retired->bo.map, .size = retired->bo.size, .fence_fd = retired->fence_fd,
   };
   util_queue_fence_init(&clear->done);
   retired->clear = clear;
   util_queue_add_job(&screen->texture_clear_queue, clear, &clear->done,
                      native_clear_idle_texture, NULL, sizeof(*clear));
}

static void native_free_texture_clear(struct native_texture_clear *clear)
{
   if (clear) {
      util_queue_fence_destroy(&clear->done);
      free(clear);
   }
}

static bool native_retired_texture_ready(const struct native_retired_texture *retired)
{
   if (!retired->bo.handle || retired->fence_fd == native_retire_unfenced ||
       (retired->clear && !util_queue_fence_is_signalled(&retired->clear->done)))
      return false;
   return native_upload_ready(retired->fence_fd);
}

static void native_drop_retired_texture_locked(struct native_screen *screen,
                                                struct native_retired_texture *retired)
{
   uint64_t address = retired->bo.address;
   size_t size = retired->bo.size;
   if (pvr_native_bo_destroy(screen->fd, screen->vm, &retired->bo)) {
      screen->lost = true;
      return;
   }
   if (retired->reuse_until)
      screen->cached_texture_bytes -= size;
   if (retired->fence_fd >= 0)
      close(retired->fence_fd);
   native_free_texture_clear(retired->clear);
   *retired = (struct native_retired_texture){0};
   util_vma_heap_free(&screen->general, address, size);
}

static void native_reap_textures_locked(struct native_screen *screen)
{
   int64_t now = os_time_get_nano();
   for (unsigned i = 0; i < ARRAY_SIZE(screen->retired_textures) && !screen->lost; i++) {
      struct native_retired_texture *retired = &screen->retired_textures[i];
      if (retired->reuse_until <= now && native_retired_texture_ready(retired))
         native_drop_retired_texture_locked(screen, retired);
   }
}

static void native_take_cached_texture_locked(struct native_screen *screen,
                                              struct native_resource *res, size_t size)
{
   if (screen->lost || !native_can_cache_texture(res, size))
      return;
   for (unsigned i = 0; i < native_texture_retire_slots; i++) {
      struct native_retired_texture *retired = &screen->retired_textures[i];
      if (!retired->reuse_until || retired->bo.size != size ||
          !native_retired_texture_ready(retired))
         continue;
      atomic_thread_fence(memory_order_acquire);
      if (!retired->clear || !retired->clear->zeroed)
         continue;
      res->bo = retired->bo;
      screen->cached_texture_bytes -= size;
      if (retired->fence_fd >= 0)
         close(retired->fence_fd);
      native_free_texture_clear(retired->clear);
      *retired = (struct native_retired_texture){0};
      return;
   }
}

static bool native_retire_resource_locked(struct native_screen *screen, struct native_resource *res)
{
   const struct pipe_resource *resource = &res->base;
   const unsigned vertex_input = PIPE_BIND_VERTEX_BUFFER | PIPE_BIND_INDEX_BUFFER;
   bool buffer = resource->target == PIPE_BUFFER && (resource->bind & vertex_input) &&
                 !(resource->bind & ~vertex_input) && !res->stream_upload &&
                 res->bo.size <= native_retire_buffer_max;
   bool cache = res->bo.map && native_can_cache_texture(res, res->bo.size);
   if ((!buffer && !cache && !native_can_retire_texture(res)) || screen->lost)
      return false;
#ifdef HAVE_POWERVR
   if (res->shared || res->scanout)
      return false;
#endif

   native_reap_textures_locked(screen);
   if (screen->lost)
      return false;
   if (cache && (res->bo.size > screen->texture_cache_limit - screen->cached_texture_bytes ||
                 (!util_queue_is_initialized(&screen->texture_clear_queue) &&
                  !util_queue_init(&screen->texture_clear_queue, "pvr-zero",
                                   native_texture_retire_slots, 1,
                                   UTIL_QUEUE_INIT_RESIZE_IF_FULL, NULL))))
      return false;
   /* A draw can still use the BO's VA after the last Gallium reference
    * drops. Keep the mapping until the submission chain completes.
    * Separate slots bound the memory held by transient vertex inputs.
    */
   unsigned first = buffer ? native_texture_retire_slots : 0;
   unsigned end = buffer ? ARRAY_SIZE(screen->retired_textures) : native_texture_retire_slots;
   for (unsigned i = first; i < end; i++) {
      struct native_retired_texture *retired = &screen->retired_textures[i];
      if (retired->bo.handle)
         continue;
      int fence_fd = native_retire_unfenced;
      if (!screen->render.batch.count) {
         uint32_t tail = native_render_tail_sync(screen);
         fence_fd = tail ? native_export_sync_file(screen, tail) : native_retire_ready;
         if (tail && fence_fd < 0)
            return false;
      }
      *retired = (struct native_retired_texture){
         .bo = res->bo,
         .fence_fd = fence_fd,
         .reuse_until = cache ? os_time_get_nano() + 8000000000LL : 0,
      };
      if (cache) {
         screen->cached_texture_bytes += res->bo.size;
         if (fence_fd != native_retire_unfenced)
            native_queue_texture_clear_locked(screen, retired);
      }
      return true;
   }
   return false;
}

static void native_fence_retired_textures_locked(struct native_screen *screen, uint32_t completion)
{
   for (unsigned i = 0; i < ARRAY_SIZE(screen->retired_textures); i++) {
      struct native_retired_texture *retired = &screen->retired_textures[i];
      if (retired->bo.handle && retired->fence_fd == native_retire_unfenced) {
         int fd = native_export_sync_file(screen, completion);
         if (fd >= 0) {
            retired->fence_fd = fd;
            native_queue_texture_clear_locked(screen, retired);
         }
      }
   }
}

static int native_create_resource_bo_locked(struct native_screen *screen,
                                             struct pvr_native_bo *bo, size_t size, uint64_t flags)
{
   uint64_t address = screen->lost ? 0 : util_vma_heap_alloc(&screen->general, size, page_size);
   if (!address)
      return -ENOMEM;
   int ret = pvr_native_bo_create(screen->fd, screen->vm, address, size, flags, bo);
   if (ret)
      util_vma_heap_free(&screen->general, address, size);
   return ret;
}

enum native_allocation_layout { native_implicit, native_explicit_linear, native_explicit_fbc };

/* Every resource can be passed through a threaded context. Marking it
 * shared keeps the threaded context from replacing its storage: maps of a
 * busy buffer synchronize instead of reallocating it.
 */
static void native_boost_thread(bool driver_thread);

static void native_threaded_resource_init(struct native_resource *res)
{
   threaded_resource_init(&res->base, false);
   res->tres.is_shared = true;
}

static struct pipe_resource *native_resource_alloc(struct pipe_screen *base,
                       const struct pipe_resource *templ, enum native_allocation_layout layout)
{
   struct native_screen *screen = (struct native_screen *)base;
   bool scanout_fbc = layout == native_explicit_fbc;
   bool buffer = templ->target == PIPE_BUFFER;
   unsigned samples = MAX2(templ->nr_storage_samples, 1);
   bool cube = templ->target == PIPE_TEXTURE_CUBE || templ->target == PIPE_TEXTURE_CUBE_ARRAY;
   bool array = native_texture_is_array(templ->target);
   bool volume = templ->target == PIPE_TEXTURE_3D;
   bool line = templ->target == PIPE_TEXTURE_1D || templ->target == PIPE_TEXTURE_1D_ARRAY;
   bool depth = templ->format == PIPE_FORMAT_Z16_UNORM || templ->format == PIPE_FORMAT_Z24X8_UNORM ||
                pvr_native_zs_float(templ->format);
   bool stencil = templ->format == PIPE_FORMAT_S8_UINT;
   bool packed_zs = pvr_native_zs_packed(templ->format);
   unsigned cpp = buffer ? 1 : util_format_get_blocksize(templ->format);
   unsigned allowed_flags = buffer ? PIPE_RESOURCE_FLAG_MAP_PERSISTENT | PIPE_RESOURCE_FLAG_MAP_COHERENT |
                                     PIPE_RESOURCE_FLAG_SINGLE_THREAD_USE :
                                     PIPE_RESOURCE_FLAG_TEXTURING_MORE_LIKELY;
   unsigned bind = templ->bind;
   /* Mesa adds SAMPLER_VIEW to renderbuffer allocations. A depth-only
    * renderbuffer can be allocated without exposing depth sampling.
    */
   if ((depth || stencil || packed_zs) && (bind & PIPE_BIND_DEPTH_STENCIL) &&
       !(templ->flags & PIPE_RESOURCE_FLAG_TEXTURING_MORE_LIKELY))
      bind &= ~PIPE_BIND_SAMPLER_VIEW;
   bool depth_texture = (depth || stencil || packed_zs) &&
                        ((bind & PIPE_BIND_SAMPLER_VIEW) || cube || array || line || templ->last_level);
   /* Buffer storage is untyped, including Gallium's R8_UNORM allocation
    * template. Vertex-format queries describe the hardware fetch layout.
    */
   enum pipe_format allocation_format = buffer && templ->format == PIPE_FORMAT_R8_UNORM ?
      PIPE_FORMAT_NONE : templ->format;
   /* An sRGB texture can be attached through its linear render view. */
   if (!buffer && (bind & PIPE_BIND_RENDER_TARGET) && util_format_is_srgb(templ->format) &&
       pvr_native_tpu_format(templ->format) >= 0)
      allocation_format = util_format_linear(templ->format);
   /* GL pixel pack and unpack buffers use these bind hints, but the
    * storage is linear bytes and their transfers use the buffer map path.
    * Keep typed format queries and sampler views restricted separately.
    */
   unsigned allocation_bind = buffer ?
      bind & ~(PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_SHADER_IMAGE) : bind;
   if (!native_is_format_supported(base, allocation_format, templ->target, templ->nr_samples,
                                   templ->nr_storage_samples, allocation_bind) ||
       (array ? !templ->array_size || templ->array_size > PVR_NATIVE_TEXTURE_ARRAY_LAYERS :
                templ->array_size != (cube ? 6 : 1)) ||
       (volume ? !templ->depth0 || MAX3(templ->width0, templ->height0, templ->depth0) >
                  (1u << (native_texture_3d_levels - 1)) : templ->depth0 != 1) ||
       (line && templ->height0 != 1) ||
       (cube && (templ->width0 != templ->height0 || templ->array_size % 6)) ||
       (templ->flags & ~allowed_flags) || !templ->width0 || !templ->height0 ||
       (buffer ? (templ->height0 != 1 || templ->width0 > INT_MAX) :
                 (templ->width0 > 8192 || templ->height0 > 8192)))
      return NULL;
   if (samples > 1 && templ->last_level)
      return NULL;
   if (templ->last_level &&
       (buffer || !(bind & PIPE_BIND_SAMPLER_VIEW) ||
        (bind & (PIPE_BIND_DISPLAY_TARGET | PIPE_BIND_SCANOUT | PIPE_BIND_SHARED | PIPE_BIND_LINEAR)) ||
        templ->last_level > util_logbase2(MAX3(templ->width0, templ->height0, templ->depth0))))
      return NULL;

   struct native_resource *res = calloc(1, sizeof(*res));
   if (!res)
      return NULL;
   res->base = *templ;
   res->scanout_fbc = scanout_fbc;
   res->depth_texture = depth_texture;
   res->base.screen = base;
   res->base.next = NULL;
   pipe_reference_init(&res->base.reference, 1);
   unsigned external = PIPE_BIND_DISPLAY_TARGET | PIPE_BIND_SCANOUT | PIPE_BIND_SHARED | PIPE_BIND_LINEAR;
   unsigned private_color = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW;
   res->twiddled = samples > 1 || depth_texture || cube || array || volume || line || templ->last_level ||
                  (!depth && !buffer && (bind & private_color) == private_color &&
                   !(bind & external));
   /* The stride descriptor counts whole texels. Aligning only the byte
    * count can split a 96-bit texel at the end of a row.
    */
   const unsigned texels_per_alignment = 64u >> __builtin_ctz(cpp | 64u);
   const unsigned linear_stride = buffer ? templ->width0 : align(templ->width0, texels_per_alignment) * cpp;
   if (res->twiddled && templ->target == PIPE_TEXTURE_2D && samples == 1 &&
       templ->nr_samples <= 1 && cpp == 4 && !templ->last_level &&
       !depth && !stencil && !packed_zs && !(bind & PIPE_BIND_SHADER_IMAGE) &&
       (templ->flags & PIPE_RESOURCE_FLAG_TEXTURING_MORE_LIKELY)) {
      /* These textures already skip FBC. Use the supported strided layout
       * when rounding both axes to powers of two would waste substantial
       * backing storage. Keep tiled layouts for small or nearly full images.
       */
      size_t tiled_size = native_mip_layout(templ, 1, NULL);
      size_t linear_size = align((size_t)linear_stride * templ->height0, page_size);
      /* Strided sampled textures can retire behind the same render fence
       * as tiled images, including when a full CPU upload changes size. */
      if (linear_size + MAX2(tiled_size / 8, 64 * 1024) <= tiled_size)
         res->twiddled = false;
   }
   res->stride = depth || stencil || packed_zs || res->twiddled ? 0 : linear_stride;
   size_t size = (depth || stencil || packed_zs) && !depth_texture ?
      align((size_t)samples * pvr_native_depth_size(templ->format, templ->width0, templ->height0), page_size) :
      res->twiddled ? align(samples * native_mip_layout(templ, templ->last_level + 1, NULL), page_size) :
      align((size_t)res->stride * templ->height0, page_size);
   res->twiddled |= depth || stencil || packed_zs;
   if (scanout_fbc) {
      const size_t body = (size_t)res->stride * templ->height0;
      res->compression_header = align(body / 32, 256);
      size = align(body + res->compression_header, page_size);
      res->pending_clear = res->pristine_clear = true;
   }
   if (cube) {
      /* The TPU advances between page-aligned faces as if a full mip
       * chain were present whenever the descriptor enables mipmaps.
       */
      unsigned levels = templ->last_level ?
         util_logbase2(util_next_power_of_two(templ->width0)) + 1 : 1;
      size = align(native_mip_layout(templ, levels, NULL), page_size);
   }
   /* The sampler switches to raw texels when either logical dimension
    * falls below one complete block. Both layouts share one allocation. */
   bool compressed_mips = templ->target == PIPE_TEXTURE_2D && templ->last_level &&
      templ->format == PIPE_FORMAT_R8G8B8A8_UNORM && (bind & private_color) == private_color &&
      !(bind & (external | PIPE_BIND_SHADER_IMAGE)) && samples == 1 &&
      !(templ->flags & (PIPE_RESOURCE_FLAG_MAP_PERSISTENT | PIPE_RESOURCE_FLAG_MAP_COHERENT)) &&
      MIN2(templ->width0, templ->height0) >= 8 &&
      pvr_get_packed_bvnc(&screen->info) == PVR_BVNC_PACK(36, 56, 104, 183);
   /* Keep small CPU-updated images cheap to map. Larger, already-twiddled
    * sampler images with ordinary GPU usage can use the same lossless
    * block layout as render targets without changing their texture order. */
   /* Uploading to FBC requires a separate render and a fence. Avoid that
    * conversion when padding the tiled sampler allocation costs more than
    * one eighth of its body. Direct tiled uploads can retire asynchronously. */
   const uint64_t sampled_bytes = (uint64_t)templ->width0 * templ->height0 * cpp;
   bool compress_sampled_color = templ->target == PIPE_TEXTURE_2D &&
      bind == private_color && templ->flags == PIPE_RESOURCE_FLAG_TEXTURING_MORE_LIKELY &&
      (templ->usage == PIPE_USAGE_DEFAULT || templ->usage == PIPE_USAGE_IMMUTABLE) &&
      size >= 128 * 1024 && size <= 4 * 1024 * 1024 &&
      sampled_bytes >= size - size / 8;
   bool compress_rgbx = compress_sampled_color &&
      (templ->format == PIPE_FORMAT_R8G8B8X8_UNORM || templ->format == PIPE_FORMAT_B8G8R8X8_UNORM);
   if (array || cube) {
      res->image_layer_stride = size;
      /* The shader's layer offset is calculated in a 32-bit register. */
      if (size > UINT32_MAX / templ->array_size) {
         free(res);
         return NULL;
      }
      size *= templ->array_size;
   } else if (compressed_mips) {
      size_t base_body = native_mip_layout(templ, 1, NULL);
      res->compression_header = align(base_body / 32, page_size);
      size = align(res->compression_header + native_image_offset(res, templ->last_level + 1, 0), page_size);
      res->pending_clear = res->pristine_clear = true;
   } else if (templ->target == PIPE_TEXTURE_2D && !templ->last_level &&
              templ->format == PIPE_FORMAT_Z24X8_UNORM && samples == 1 &&
              (bind & PIPE_BIND_DEPTH_STENCIL) && !(bind & (external | PIPE_BIND_SHADER_IMAGE)) &&
              MIN2(templ->width0, templ->height0) >= 32 &&
              pvr_native_fbc_extent_supported(templ->width0, templ->height0) &&
              pvr_get_packed_bvnc(&screen->info) == PVR_BVNC_PACK(36, 56, 104, 183)) {
      /* Keep ordinary storage until a full clear makes the previous
       * contents disposable. Both layouts live in the same private BO. */
      res->depth_header = align(size / 32, page_size);
      size += res->depth_header;
   } else if (!scanout_fbc && !volume &&
       (compress_rgbx || templ->format == PIPE_FORMAT_R8G8B8A8_UNORM || templ->format == PIPE_FORMAT_B8G8R8A8_UNORM) &&
       (!(templ->flags & PIPE_RESOURCE_FLAG_TEXTURING_MORE_LIKELY) || compress_sampled_color) &&
       !(bind & PIPE_BIND_SHADER_IMAGE) &&
       samples == 1 && res->twiddled && !templ->last_level &&
       pvr_native_fbc_extent_supported(templ->width0, templ->height0) &&
       PVR_HAS_FEATURE(&screen->info, tpu_image_state_v2) &&
       PVR_GET_FEATURE_VALUE(&screen->info, fbcdc_algorithm, 0) == 50) {
      res->compression_header = align(size / 32, page_size);
      size += res->compression_header;
      res->pending_clear = res->pristine_clear = true;
   } else if (!buffer && !templ->last_level && (bind & PIPE_BIND_RENDER_TARGET) && !(bind & external)) {
      /* Fresh private shmem has a known zero background before any write. */
      res->pristine_clear = true;
   }
   if (depth_texture) {
      unsigned slices = (templ->last_level + 1) * templ->array_size;
      if (slices > 1) {
         res->depth_slices = calloc(slices, sizeof(*res->depth_slices));
         if (!res->depth_slices) {
            free(res);
            return NULL;
         }
      }
      if (bind & PIPE_BIND_DEPTH_STENCIL) {
         for (unsigned layer = 0; layer < templ->array_size; layer++) {
            for (unsigned level = 0; level <= templ->last_level; level++) {
               unsigned width = u_minify(templ->width0, level);
               unsigned height = u_minify(templ->height0, level);
               if (width < 32 || height < 32 || (native_image_offset(res, level, layer) & 63)) {
                  native_depth_slice(res, level, layer)->shadow_offset = size;
                  size += samples * pvr_native_depth_size(templ->format, width, height);
               }
            }
         }
      }
   }
#ifdef HAVE_POWERVR
   /* Keep strided GL textures directly mappable. Reserve the 16x4 header
    * for large private images; a full GPU clear can then start compressed
    * storage without allocating, copying or exposing a new layout.
    */
   if (layout == native_implicit && !res->twiddled && !res->compression_header &&
       bind == private_color && templ->flags == PIPE_RESOURCE_FLAG_TEXTURING_MORE_LIKELY &&
       size >= 4 * 1024 * 1024 && native_fbc_modifier_resource(screen, templ)) {
      res->compress_on_clear = true;
      size += align((size_t)res->stride * templ->height0 / 32, 256);
   }
#endif
   size = align(size, page_size);
   res->stream_upload = buffer && templ->usage == PIPE_USAGE_STREAM &&
                        (templ->flags & PIPE_RESOURCE_FLAG_SINGLE_THREAD_USE) && size <= 8 * 1024 * 1024;
   mtx_lock(&screen->mutex);
   if (!buffer && !screen->lost)
      native_reap_textures_locked(screen);
   native_take_cached_texture_locked(screen, res, size);
   if (res->stream_upload && !screen->lost) {
      for (unsigned i = 0; i < ARRAY_SIZE(screen->idle_upload); i++) {
         struct pvr_native_bo *bo = &screen->idle_upload[i].bo;
         int fence_fd = screen->idle_upload[i].fence_fd;
         if (bo->handle && bo->size == size && native_upload_ready(fence_fd)) {
            if (fence_fd >= 0)
               close(fence_fd);
            res->bo = *bo;
            *bo = (struct pvr_native_bo){0};
            break;
         }
      }
   }
   int ret = 0;
   if (!res->bo.handle) {
      uint64_t flags = res->compression_header && !scanout_fbc ? 0 : DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS;
      ret = native_create_resource_bo_locked(screen, &res->bo, size, flags);
   }
   if (!ret)
      res->revision = ++screen->resource_revision;
   mtx_unlock(&screen->mutex);
   if (ret) {
      free(res->depth_slices);
      free(res);
      return NULL;
   }
#ifdef HAVE_POWERVR
   if (screen->ro && (scanout_fbc || (templ->bind & PIPE_BIND_SCANOUT))) {
      /* The internal PRIME export establishes the KMS handle. */
      res->creating_scanout = true;
      res->scanout = renderonly_scanout_for_resource(&res->base, screen->ro, NULL);
      res->creating_scanout = false;
      if (!res->scanout) {
         struct pipe_resource *resource = &res->base;
         pipe_resource_reference(&resource, NULL);
         return NULL;
      }
   }
#endif
   native_threaded_resource_init(res);
   return &res->base;
}

static struct pipe_resource *native_resource_create(struct pipe_screen *base,
                                                     const struct pipe_resource *templ)
{
#ifdef HAVE_POWERVR
   struct native_screen *screen = (struct native_screen *)base;
   if (!screen->ro && (templ->bind & PIPE_BIND_SCANOUT) &&
       (templ->bind & PIPE_BIND_RENDER_TARGET) && native_fbc_modifier_resource(screen, templ)) {
      struct pipe_resource *resource = native_resource_alloc(base, templ, native_explicit_fbc);
      if (resource) {
         ((struct native_resource *)resource)->legacy_linear_scanout = true;
         return resource;
      }
   }
#endif
   return native_resource_alloc(base, templ, native_implicit);
}

#ifdef HAVE_POWERVR
static bool native_fbc_modifier_format(enum pipe_format format)
{
   return format == PIPE_FORMAT_B8G8R8A8_UNORM || format == PIPE_FORMAT_R8G8B8A8_UNORM ||
          format == PIPE_FORMAT_B8G8R8X8_UNORM || format == PIPE_FORMAT_R8G8B8X8_UNORM;
}

static bool native_fbc_modifier_supported(const struct native_screen *screen, enum pipe_format format)
{
   return native_fbc_modifier_format(format) &&
          pvr_get_packed_bvnc(&screen->info) == PVR_BVNC_PACK(36, 56, 104, 183) &&
          PVR_HAS_FEATURE(&screen->info, tpu_image_state_v2) &&
          PVR_GET_FEATURE_VALUE(&screen->info, fbcdc_algorithm, 0) == 50;
}

static bool native_fbc_modifier_resource(const struct native_screen *screen,
                                         const struct pipe_resource *templ)
{
   return native_fbc_modifier_supported(screen, templ->format) &&
          templ->target == PIPE_TEXTURE_2D && !templ->last_level && templ->array_size == 1 &&
          templ->depth0 == 1 && templ->nr_samples <= 1 && templ->nr_storage_samples <= 1 &&
          !(templ->bind & (PIPE_BIND_LINEAR | PIPE_BIND_CURSOR | PIPE_BIND_SHADER_IMAGE)) &&
          pvr_native_fbc_layout_supported(PVR_NATIVE_FBC_16X4, templ->width0, templ->height0, templ->width0 * 4);
}

static bool native_is_dmabuf_modifier_supported(struct pipe_screen *base, uint64_t modifier,
                                               enum pipe_format format, bool *external_only)
{
   if (external_only)
      *external_only = false;
   return (modifier == DRM_FORMAT_MOD_LINEAR && native_shareable_color_format(format)) ||
          (modifier == PVR_FORMAT_MOD_FBCDC_16X4_V13 &&
           native_fbc_modifier_supported((struct native_screen *)base, format));
}

static void native_query_dmabuf_modifiers(struct pipe_screen *base, enum pipe_format format,
                                         int max, uint64_t *modifiers,
                                         unsigned *external_only, int *count)
{
   const uint64_t supported[] = {PVR_FORMAT_MOD_FBCDC_16X4_V13, DRM_FORMAT_MOD_LINEAR};
   *count = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(supported); i++) {
      if (!native_is_dmabuf_modifier_supported(base, supported[i], format, NULL))
         continue;
      if (max) {
         modifiers[*count] = supported[i];
         if (external_only)
            external_only[*count] = 0;
      }
      if (++*count == max)
         break;
   }
}

static struct pipe_resource *native_resource_create_with_modifiers(struct pipe_screen *base,
                                                                    const struct pipe_resource *templ,
                                                                    const uint64_t *modifiers, int count)
{
   struct native_screen *screen = (struct native_screen *)base;
   bool fbc = false, linear = false;
   for (int i = 0; i < count; i++) {
      fbc |= modifiers[i] == PVR_FORMAT_MOD_FBCDC_16X4_V13;
      linear |= modifiers[i] == DRM_FORMAT_MOD_LINEAR;
   }
   /* Render-node scanout allocations can pass through external DMA-BUF
    * consumers that carry modifiers through signed EGL attributes.
    * Use the negotiated linear layout for these explicit scanout requests. */
   if (linear && !screen->ro && (templ->bind & PIPE_BIND_SCANOUT))
      return native_resource_alloc(base, templ, native_explicit_linear);

   if (fbc && native_fbc_modifier_resource(screen, templ)) {
      /* Keep negotiated buffers exportable even when legacy GBM does not
       * pass GBM_BO_USE_SCANOUT to the modifier allocator. */
      struct pipe_resource share = *templ;
      share.bind |= PIPE_BIND_SHARED;
      struct pipe_resource *res = native_resource_alloc(base, &share, native_explicit_fbc);
      if (res)
         return res;
   }
   return linear ? native_resource_alloc(base, templ, native_explicit_linear) : NULL;
}
#endif

static void native_set_damage_region(struct pipe_screen *base, struct pipe_resource *resource,
                                     unsigned nrects, const struct pipe_box *rects)
{
   struct native_screen *screen = (struct native_screen *)base;
   struct native_resource *res = (struct native_resource *)resource;
   struct pipe_scissor_state damage = {0};
   int64_t width = resource->width0, height = resource->height0;

   for (unsigned i = 0; i < nrects; i++) {
      const struct pipe_box *rect = &rects[i];
      int64_t x0 = MAX2(rect->x, 0);
      int64_t y0 = MAX2(height - ((int64_t)rect->y + rect->height), 0);
      int64_t x1 = MIN2((int64_t)rect->x + rect->width, width);
      int64_t y1 = MIN2(height - rect->y, height);
      if (x0 >= x1 || y0 >= y1)
         continue;
      damage.minx = damage.maxx ? MIN2(damage.minx, x0) : x0;
      damage.miny = damage.maxx ? MIN2(damage.miny, y0) : y0;
      damage.maxx = MAX2(damage.maxx, x1);
      damage.maxy = MAX2(damage.maxy, y1);
   }

   mtx_lock(&screen->mutex);
   res->damage = damage;
   mtx_unlock(&screen->mutex);
}

static void native_resource_destroy(struct pipe_screen *base, struct pipe_resource *resource)
{
   struct native_screen *screen = (struct native_screen *)base;
   struct native_resource *res = (struct native_resource *)resource;
   threaded_resource_deinit(resource);
   const uint64_t address = res->bo.address;
   const size_t size = res->bo.size;
#ifdef HAVE_POWERVR
   if (res->scanout)
      renderonly_scanout_destroy(res->scanout, screen->ro);
#endif
   mtx_lock(&screen->mutex);
   if (res->scalar_image.handle) {
      native_finish_draws_locked(screen);
      if (!native_compute_free_buffer(screen, &res->scalar_image))
         screen->lost = true;
   }
   free(res->snapshot_copy);
   if (screen->snapshot.owner == res) {
      screen->snapshot.owner = NULL;
      screen->snapshot.active = screen->snapshot.valid = false;
   }
   if (native_retire_resource_locked(screen, res)) {
      mtx_unlock(&screen->mutex);
      free(res->depth_slices);
      free(res);
      return;
   }

   bool private_upload = res->stream_upload;
#ifdef HAVE_POWERVR
   private_upload = private_upload && !res->shared && !res->scanout;
#endif
   /* Keep the BO and its VA alive while previously submitted GPU jobs
    * still reference it. Reuse is gated by the exported completion fence.
    */
   if (private_upload && !screen->lost) {
      for (unsigned i = 0; i < ARRAY_SIZE(screen->idle_upload); i++) {
         if (screen->idle_upload[i].bo.handle)
            continue;
         if (!native_submit_draws_locked(screen))
            break;
         uint32_t tail = native_render_tail_sync(screen);
         int fd = tail ? native_export_sync_file(screen, tail) : -1;
         if (tail && fd < 0)
            break;
         screen->idle_upload[i].bo = res->bo;
         screen->idle_upload[i].fence_fd = fd;
         mtx_unlock(&screen->mutex);
         free(res);
         return;
      }
   }
   native_finish_draws_locked(screen);
#ifdef HAVE_POWERVR
   if (res->shared) {
      struct native_shared_bo *shared = res->shared;
      if (--shared->refs) {
         mtx_unlock(&screen->mutex);
         free(res);
         return;
      }
      list_del(&shared->link);
      if (shared->dma_fd >= 0)
         close(shared->dma_fd);
      free(shared);
   }
#endif
   if (!pvr_native_bo_destroy(screen->fd, screen->vm, &res->bo))
      util_vma_heap_free(&screen->general, address, size);
   else
      screen->lost = true;
   mtx_unlock(&screen->mutex);
   free(res->depth_slices);
   free(res);
}

#ifdef HAVE_POWERVR
static struct native_shared_bo *native_share_bo(struct native_screen *screen,
                                                const struct pvr_native_bo *bo,
                                                int dma_fd)
{
   struct native_shared_bo *shared = malloc(sizeof(*shared));
   if (!shared)
      return NULL;
   *shared = (struct native_shared_bo){.bo = *bo, .refs = 1, .dma_fd = dma_fd};
   list_add(&shared->link, &screen->shared_bos);
   return shared;
}

static struct native_shared_bo *native_lookup_shared_bo(struct native_screen *screen,
                                                         uint32_t handle)
{
   list_for_each_entry(struct native_shared_bo, shared, &screen->shared_bos, link) {
      if (shared->bo.handle == handle)
         return shared;
   }
   return NULL;
}

static struct native_shared_bo *native_import_bo(struct native_screen *screen,
                                                 int dma_fd, size_t size)
{
   int owned_fd = fcntl(dma_fd, F_DUPFD_CLOEXEC, 0);
   if (owned_fd < 0)
      return NULL;
   struct drm_prime_handle prime = {.fd = dma_fd};
   if (pvr_native_ioctl(screen->fd, DRM_IOCTL_PRIME_FD_TO_HANDLE, &prime)) {
      close(owned_fd);
      return NULL;
   }

   /* PRIME returns the existing GEM handle when the same buffer is imported
    * again, including a buffer exported from this screen. */
   struct native_shared_bo *shared = native_lookup_shared_bo(screen, prime.handle);
   if (shared) {
      shared->refs++;
      if (shared->dma_fd < 0)
         shared->dma_fd = owned_fd;
      else
         close(owned_fd);
      return shared;
   }

   struct pvr_native_bo bo = {.handle = prime.handle, .size = size};
   uint64_t address = util_vma_heap_alloc(&screen->general, size, page_size);
   if (address) {
      struct drm_pvr_ioctl_vm_map_args map = {
         .vm_context_handle = screen->vm, .device_addr = address,
         .handle = bo.handle, .size = size,
      };
      if (!pvr_native_ioctl(screen->fd, DRM_IOCTL_PVR_VM_MAP, &map)) {
         bo.address = address;
         void *mapping = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, owned_fd, 0);
         if (mapping != MAP_FAILED) {
            bo.map = mapping;
            shared = native_share_bo(screen, &bo, owned_fd);
            if (shared)
               return shared;
         }
      }
   }

   if (pvr_native_bo_destroy(screen->fd, screen->vm, &bo))
      screen->lost = true;
   else if (address)
      util_vma_heap_free(&screen->general, address, size);
   close(owned_fd);
   return NULL;
}

static struct pipe_resource *native_resource_from_handle(struct pipe_screen *base,
                                                          const struct pipe_resource *templ,
                                                          struct winsys_handle *handle,
                                                          unsigned usage)
{
   struct native_screen *screen = (struct native_screen *)base;
   bool scanout_fbc = handle->modifier == PVR_FORMAT_MOD_FBCDC_16X4_V13;
   if (!native_shareable_color_format(templ->format) ||
       handle->type != WINSYS_HANDLE_TYPE_FD || handle->plane || handle->offset ||
       (scanout_fbc ? !native_fbc_modifier_resource(screen, templ) || handle->stride != templ->width0 * 4 :
        handle->modifier != DRM_FORMAT_MOD_LINEAR && handle->modifier != DRM_FORMAT_MOD_INVALID) ||
       templ->target != PIPE_TEXTURE_2D || templ->last_level || templ->next ||
       templ->array_size != 1 || templ->depth0 != 1 || !templ->width0 || !templ->height0 ||
       templ->width0 > 8192 || templ->height0 > 8192 ||
       handle->stride < util_format_get_stride(templ->format, templ->width0) ||
       handle->stride % util_format_get_blocksize(templ->format) ||
       !native_is_format_supported(base, templ->format, templ->target, templ->nr_samples,
                                   templ->nr_storage_samples, templ->bind))
      return NULL;

   int fd = (int)handle->handle;
   size_t body = (size_t)handle->stride * templ->height0;
   size_t header = scanout_fbc ? align(body / 32, 256) : 0;
   off_t length = lseek(fd, 0, SEEK_END);
   if (length <= 0 || lseek(fd, 0, SEEK_SET) < 0 || (uint64_t)length > SIZE_MAX ||
       (length & (page_size - 1)) || (uint64_t)length < body + header)
      return NULL;

   struct native_resource *res = calloc(1, sizeof(*res));
   if (!res)
      return NULL;
   mtx_lock(&screen->mutex);
   if (!screen->lost)
      res->shared = native_import_bo(screen, fd, length);
   /* Imported BOs already have an external owner. A later export with
    * explicit flush cannot change the existing sharing contract.
    */
   if (res->shared)
      res->shared->implicit_flush_required = true;
   mtx_unlock(&screen->mutex);
   if (!res->shared) {
      free(res);
      return NULL;
   }
   res->bo = res->shared->bo;
   res->base = *templ;
   res->base.screen = base;
   res->stride = handle->stride;
   res->scanout_fbc = scanout_fbc;
   res->compression_header = header;
   pipe_reference_init(&res->base.reference, 1);
   if (screen->ro)
      res->scanout = renderonly_create_gpu_import_for_resource(&res->base, screen->ro, NULL);
   native_threaded_resource_init(res);
   return &res->base;
}

static bool native_wait_shared_fd(int fd, short events)
{
   if (fd < 0)
      return true;
   struct pollfd poll_fd = {.fd = fd, .events = events};
   int ret;
   do {
      ret = poll(&poll_fd, 1, 1000);
   } while (ret < 0 && errno == EINTR);
   return ret == 1 && (poll_fd.revents & events) &&
          !(poll_fd.revents & (POLLERR | POLLHUP | POLLNVAL));
}

static bool native_wait_shared(const struct native_resource *res, short events)
{
   return !res->shared || native_wait_shared_fd(res->shared->dma_fd, events);
}

static bool native_resource_get_handle(struct pipe_screen *base, struct pipe_context *ctx,
                                         struct pipe_resource *resource, struct winsys_handle *handle,
                                         unsigned usage)
{
   struct native_screen *screen = (struct native_screen *)base;
   struct native_resource *res = (struct native_resource *)resource;
   if (handle->plane || res->twiddled ||
       (handle->type != WINSYS_HANDLE_TYPE_FD && handle->type != WINSYS_HANDLE_TYPE_KMS) ||
       !native_shareable_color_format(resource->format))
      return false;
   mtx_lock(&screen->mutex);
   bool ok = native_finish_draws_locked(screen) && native_make_export_linear_locked(screen, res);
   if (ok && (res->pending_clear || (screen->snapshot.active && screen->snapshot.owner == res)))
      ok = native_materialize_clear(screen, res) && native_finish_draws_locked(screen);
   if (ok && !res->shared) {
      res->shared = native_share_bo(screen, &res->bo, -1);
      ok = res->shared != NULL;
   }
   if (ok) {
      handle->stride = res->stride;
      handle->offset = 0;
      handle->modifier = res->scanout_fbc ? PVR_FORMAT_MOD_FBCDC_16X4_V13 : DRM_FORMAT_MOD_LINEAR;
      if (handle->type == WINSYS_HANDLE_TYPE_FD) {
         struct drm_prime_handle prime = {.handle = res->bo.handle, .flags = DRM_CLOEXEC | DRM_RDWR};
         ok = !pvr_native_ioctl(screen->fd, DRM_IOCTL_PRIME_HANDLE_TO_FD, &prime);
         if (ok) {
            handle->handle = prime.fd;
            /* The caller owns the exported fd. Retain an independent
             * reference for importing dependencies and publishing writes
             * from the first render after export. If duplication fails
             * the existing flush path still waits for completion. */
            if (res->shared->dma_fd < 0)
               res->shared->dma_fd = fcntl(prime.fd, F_DUPFD_CLOEXEC, 0);
         }
      } else if (screen->ro) {
         ok = res->scanout && renderonly_get_handle(res->scanout, handle);
      } else {
         handle->handle = res->bo.handle;
      }
      if (ok && !res->creating_scanout) {
         if (usage & PIPE_HANDLE_USAGE_EXPLICIT_FLUSH)
            res->shared->explicit_flush_exported = true;
         else
            res->shared->implicit_flush_required = true;
      }
   }
   mtx_unlock(&screen->mutex);
   return ok;
}

static bool native_resource_get_param(struct pipe_screen *base, struct pipe_context *ctx,
                                      struct pipe_resource *resource, unsigned plane,
                                      unsigned layer, unsigned level, enum pipe_resource_param param,
                                      unsigned usage, uint64_t *value)
{
   const struct native_resource *res = (const struct native_resource *)resource;
   if (plane || layer || level || !res->stride)
      return false;
   switch (param) {
   case PIPE_RESOURCE_PARAM_STRIDE: *value = res->stride; return true;
   case PIPE_RESOURCE_PARAM_OFFSET: *value = 0; return true;
   case PIPE_RESOURCE_PARAM_MODIFIER:
      *value = !res->legacy_linear_scanout && res->scanout_fbc ?
         PVR_FORMAT_MOD_FBCDC_16X4_V13 : DRM_FORMAT_MOD_LINEAR;
      return true;
   case PIPE_RESOURCE_PARAM_NPLANES: *value = 1; return true;
   default: return false;
   }
}
#endif

static bool native_can_replace_texture_storage(const struct native_resource *res)
{
#ifdef HAVE_POWERVR
   if (res->shared || res->scanout)
      return false;
#endif
   /* Small private twiddled images already have fence-backed retirement.
    * A complete discard upload can fill fresh storage while reads of
    * the original backing finish.
    */
   return res->bo.map && (native_can_retire_texture(res) ||
          (!res->twiddled &&
           res->base.bind == (PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW) &&
           native_can_cache_texture(res, res->bo.size)));
}

static bool native_replace_resource_storage_locked(struct native_screen *screen,
                                                    struct native_resource *res)
{
   if ((res->base.target != PIPE_BUFFER &&
        res->bo.size > screen->texture_cache_limit - screen->cached_texture_bytes) ||
       !native_submit_draws_locked(screen))
      return false;

   uint32_t tail = native_render_tail_sync(screen);
   if (!tail)
      return false;
   int fd = native_export_sync_file(screen, tail);
   if (fd < 0)
      return false;
   bool idle = native_upload_ready(fd);
   close(fd);
   if (idle)
      return false;

   /* The submitted jobs have captured the old VA. A full discard upload
    * can use different backing while those jobs retain the old BO. */
   const struct pvr_native_bo original = res->bo;
   native_reap_textures_locked(screen);
   native_take_cached_texture_locked(screen, res, original.size);
   struct pvr_native_bo fresh = res->bo;
   res->bo = original;
   if (fresh.handle == original.handle &&
       native_create_resource_bo_locked(screen, &fresh, original.size, DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS))
      return false;

   if (!native_retire_resource_locked(screen, res)) {
      uint64_t address = fresh.address;
      if (pvr_native_bo_destroy(screen->fd, screen->vm, &fresh))
         screen->lost = true;
      else
         util_vma_heap_free(&screen->general, address, original.size);
      return false;
   }
   res->bo = fresh;
   res->pending_clear = false;
   res->pristine_clear = false;
   res->gpu_accessed = false;
   return true;
}

static bool native_tracks_uploaded_alpha(const struct native_resource *res)
{
#ifdef HAVE_POWERVR
   if (res->shared || res->scanout)
      return false;
#endif
   return res->base.target == PIPE_TEXTURE_2D && res->twiddled &&
          (!res->compression_header || res->base.last_level) && res->base.nr_samples <= 1 &&
          res->base.nr_storage_samples <= 1 &&
          (res->base.bind & PIPE_BIND_SAMPLER_VIEW) &&
          !(res->base.bind & (PIPE_BIND_SHADER_IMAGE | PIPE_BIND_SHARED | PIPE_BIND_SCANOUT)) &&
          (res->base.format == PIPE_FORMAT_R8G8B8A8_UNORM ||
           res->base.format == PIPE_FORMAT_B8G8R8A8_UNORM);
}

static uint32_t native_opaque_alpha_levels(const struct native_resource *res)
{
   return res->opaque_alpha_revision && res->opaque_alpha_revision == res->revision ?
          res->opaque_alpha_levels : 0;
}

/* Called under the screen lock when a write's set of mip levels is known. */
static void native_record_alpha_write(struct native_screen *screen,
                                      struct native_resource *res, uint32_t overwritten,
                                      uint32_t opaque)
{
   res->opaque_alpha_levels = (native_opaque_alpha_levels(res) & ~overwritten) | opaque;
   res->revision = ++screen->resource_revision;
   res->opaque_alpha_revision = res->opaque_alpha_levels ? res->revision : 0;
}

static void native_record_alpha_mips(struct native_screen *screen,
                                    struct native_resource *res, unsigned first,
                                    unsigned last, bool complete)
{
   if (!native_tracks_uploaded_alpha(res))
      return;

   uint32_t overwritten = BITFIELD_RANGE(first + 1, last - first);
   bool opaque = complete && (native_opaque_alpha_levels(res) & BITFIELD_BIT(first));
   native_record_alpha_write(screen, res, overwritten, opaque ? overwritten : 0);
}

/* The transfer rasterizer operates on 16x16 tiles. Copy complete tiles
 * at the edges so adjacent compressed blocks retain their previous pixels. */
static struct pipe_box native_staging_tiles(const struct pipe_resource *image,
                                            const struct pipe_box *box)
{
   unsigned x = box->x & ~15u, y = box->y & ~15u;
   return (struct pipe_box){.x = x, .y = y, .depth = 1,
      .width = MIN2(align(box->x + box->width, 16), image->width0) - x,
      .height = MIN2(align(box->y + box->height, 16), image->height0) - y};
}

static void *native_texture_map(struct pipe_context *ctx, struct pipe_resource *resource,
                                unsigned level, unsigned usage, const struct pipe_box *box,
                                struct pipe_transfer **out_transfer)
{
   *out_transfer = NULL;
   if (level > resource->last_level)
      return NULL;
   bool depth = util_format_is_depth_or_stencil(resource->format);
   bool multisample = resource->nr_samples > 1;
   bool resolve = multisample && !depth && (usage & PIPE_MAP_READ_WRITE) == PIPE_MAP_READ;
   bool replicate = multisample && (usage & PIPE_MAP_READ_WRITE) == PIPE_MAP_WRITE;
   if (multisample &&
       ((usage & (PIPE_MAP_DIRECTLY | PIPE_MAP_DONTBLOCK)) ||
        (!depth && (!pvr_native_render_format_supported(resource->format) ||
                    (resolve && resource->target != PIPE_TEXTURE_2D) ||
                    (!resolve && !replicate)))))
      return NULL;
   unsigned width = u_minify(resource->width0, level);
   unsigned height = u_minify(resource->height0, level);
   struct native_resource *res = (struct native_resource *)resource;
   if (!native_owns_resource(ctx->screen, resource) || (depth && !res->bo.map) ||
       box->x < 0 || box->y < 0 || box->z < 0 ||
       box->depth <= 0 || box->width <= 0 || box->height <= 0 ||
       (uint64_t)box->z + box->depth > util_num_layers(resource, level) ||
       (uint64_t)box->x + box->width > width || (uint64_t)box->y + box->height > height)
      return NULL;
   if (resource->last_level && res->compression_header && !native_compute_decompress(ctx, res))
      return NULL;
   struct native_screen *screen = (struct native_screen *)ctx->screen;
   bool buffer = resource->target == PIPE_BUFFER;
   struct native_transfer *mapping = buffer ? p_atomic_xchg(&screen->idle_buffer_transfer, NULL) : NULL;
   if (mapping)
      *mapping = (struct native_transfer){0};
   else
      mapping = calloc(1, sizeof(*mapping));
   if (!mapping)
      return NULL;
   /* Allocate the CPU staging before the full-discard path can replace
    * the backing BO. A failed map must leave the old contents intact.
    */
   if (res->twiddled && !res->compression_header && !resolve) {
      size_t bytes = (size_t)box->width * util_format_get_blocksize(resource->format) *
                     box->height * box->depth;
      mapping->linear = malloc(bytes);
      if (!mapping->linear) {
         free(mapping);
         return NULL;
      }
   }
   mtx_lock(&screen->mutex);
   res->compress_on_clear = false;
   /* The GPU only reads private vertex and index buffers. A CPU read
    * can share the contents with pending draws without submitting them.
    */
   const unsigned vertex_input = PIPE_BIND_VERTEX_BUFFER | PIPE_BIND_INDEX_BUFFER;
   bool vertex_buffer = resource->target == PIPE_BUFFER &&
                        (resource->bind & vertex_input) && !(resource->bind & ~vertex_input) &&
                        !(resource->flags & (PIPE_RESOURCE_FLAG_MAP_PERSISTENT | PIPE_RESOURCE_FLAG_MAP_COHERENT));
   /* The retirement queue already keeps submitted vertex/index addresses
    * valid until the fragment fence. Only private, bounded BOs can be
    * renamed while the GPU is still consuming the previous storage. */
   bool rename_buffer = vertex_buffer && res->bo.map && !res->stream_upload &&
                        res->bo.size <= native_retire_buffer_max;
#ifdef HAVE_POWERVR
   rename_buffer &= !res->shared && !res->scanout;
#endif
   bool vertex_read = (usage & PIPE_MAP_READ_WRITE) == PIPE_MAP_READ &&
                      (resource->bind & vertex_input) && !(resource->bind & ~vertex_input);
   bool concurrent_buffer_map = resource->target == PIPE_BUFFER &&
                                ((usage & PIPE_MAP_UNSYNCHRONIZED) || vertex_read);
   /* A full upload into private storage that has never been addressed by
    * a GPU job cannot conflict with the current batch or its predecessors. */
   bool full_upload = (usage & PIPE_MAP_READ_WRITE) == PIPE_MAP_WRITE &&
      (usage & (PIPE_MAP_DISCARD_RANGE | PIPE_MAP_DISCARD_WHOLE_RESOURCE)) &&
      !(usage & PIPE_MAP_FLUSH_EXPLICIT) &&
      !box->x && !box->y && box->width == width && box->height == height;
   bool direct_texture = native_can_replace_texture_storage(res);
   bool first_texture_upload = full_upload && !res->pending_clear && !res->gpu_accessed &&
      ((direct_texture && !res->texture_maps) ||
       (resource->target == PIPE_TEXTURE_2D && !resource->last_level &&
        resource->bind == (PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW) &&
        res->twiddled && !res->compression_header));
   bool rename = rename_buffer || (direct_texture && !first_texture_upload);
   bool replaced = !screen->lost && rename && full_upload &&
      !(usage & (PIPE_MAP_UNSYNCHRONIZED | PIPE_MAP_PERSISTENT | PIPE_MAP_COHERENT |
                 TC_TRANSFER_MAP_NO_INVALIDATE)) &&
      !res->texture_maps && !res->write_maps &&
      native_replace_resource_storage_locked(screen, res);
   bool ready = !screen->lost;
   if (ready && !concurrent_buffer_map && !first_texture_upload && !replaced) {
      if (vertex_buffer && (usage & PIPE_MAP_WRITE) &&
          (screen->render.batch.count == 1 ||
           (!screen->render.batch.count && screen->submitted_vertex_map == res->bo.address))) {
         /* A synchronous map ended the last single-draw batch, or confirmed
          * a previously predicted boundary. Let its next reader start early. */
         screen->next_vertex_map = res->bo.address;
         screen->submitted_vertex_map = 0;
      }
      ready = vertex_buffer && (usage & PIPE_MAP_WRITE) ?
         native_wait_vertex_buffers_locked(screen) : native_finish_draws_locked(screen);
   }
#ifdef HAVE_POWERVR
   ready = ready && native_wait_shared(res, usage & PIPE_MAP_WRITE ? POLLOUT : POLLIN);
   /* Keep a CPU mapping valid if another context later exports the image. */
   if (ready && res->legacy_linear_scanout)
      ready = native_make_export_linear_locked(screen, res);
#endif
   if (ready && screen->snapshot.active && screen->snapshot.owner == res)
      ready = native_materialize_clear(screen, res);
   ready = ready && (!depth || native_make_depth_plain_locked(screen, res));
   ready = ready && (depth ? native_resolve_depth_range(screen, res, level, level,
                                                        box->z, box->z + box->depth - 1) :
                     res->compression_header || native_materialize_clear(screen, res));
   if (ready && (usage & PIPE_MAP_WRITE)) {
      res->pristine_clear = false;
      if (native_tracks_uploaded_alpha(res) && !replaced)
         native_record_alpha_write(screen, res, BITFIELD_BIT(level), 0);
      else if (resource->target != PIPE_BUFFER)
         res->revision = ++screen->resource_revision;
   }
   const bool snapshot_storage = resource->target == PIPE_TEXTURE_2D &&
      resource->bind == (PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW) &&
      resource->nr_samples <= 1 && !res->twiddled && !res->compression_header &&
      !res->scanout_fbc && res->bo.map;
   if (ready && (direct_texture || snapshot_storage || rename_buffer)) {
      res->texture_maps++;
      mapping->tracks_texture_map = true;
   }
   if (ready && buffer && (usage & PIPE_MAP_WRITE)) {
      /* Linear buffers need no staging after the wait. Publish the write
       * generation and pin its backing before another context can draw. */
      res->revision = ++screen->resource_revision;
      if (!box->x && box->width == resource->width0 && !(usage & PIPE_MAP_FLUSH_EXPLICIT))
         res->cpu_vertex_revision = res->revision;
      res->write_maps++;
   }
   mtx_unlock(&screen->mutex);
   if (!ready) {
      free(mapping->linear);
      free(mapping);
      return NULL;
   }
   struct pipe_transfer *transfer = &mapping->base;
   transfer->usage = usage;
   transfer->level = level;
   transfer->box = *box;
   if (resolve || (res->scanout_fbc && !(usage & PIPE_MAP_WRITE))) {
      /* Resolve or decompress only the mapped rectangle. Keep the original
       * resource in the transfer, and retain staging until unmap.
       */
      struct pipe_resource temp = {
         .target = PIPE_TEXTURE_2D, .format = resource->format,
         .width0 = box->width, .height0 = box->height, .depth0 = 1, .array_size = 1,
         .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_LINEAR,
      };
      mapping->staging = native_resource_create(ctx->screen, &temp);
      struct native_resource *linear = (struct native_resource *)mapping->staging;
      if (!linear || !native_copy_color_region(screen, linear, res, box)) {
         pipe_resource_reference(&mapping->staging, NULL);
         free(mapping);
         return NULL;
      }
      transfer->stride = linear->stride;
      transfer->layer_stride = linear->stride * box->height;
      pipe_resource_reference(&transfer->resource, resource);
      *out_transfer = transfer;
      return linear->bo.map;
   }
   if (res->compression_header && !res->scanout_fbc && res->twiddled &&
       resource->target == PIPE_TEXTURE_2D && !resource->last_level && !multisample &&
       (box->width != width || box->height != height || (usage & PIPE_MAP_FLUSH_EXPLICIT))) {
      struct pipe_box tiles = native_staging_tiles(resource, box);
      struct pipe_resource temp = {
         .target = PIPE_TEXTURE_2D, .format = resource->format,
         .width0 = tiles.width, .height0 = tiles.height, .depth0 = 1, .array_size = 1,
         .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_LINEAR,
      };
      mapping->staging = native_resource_create(ctx->screen, &temp);
      transfer->stride = box->width * util_format_get_blocksize(resource->format);
      transfer->layer_stride = transfer->stride * box->height;
      mapping->linear = malloc(transfer->layer_stride);
      bool preserve = (usage & PIPE_MAP_READ) ||
                      !(usage & (PIPE_MAP_DISCARD_RANGE | PIPE_MAP_DISCARD_WHOLE_RESOURCE));
      if (!mapping->staging || !mapping->linear ||
          (preserve && !native_transfer_fbc_region(ctx, mapping, res, box, false))) {
         pipe_resource_reference(&mapping->staging, NULL);
         free(mapping->linear);
         free(mapping);
         return NULL;
      }
      mapping->regional_fbc = true;
      pipe_resource_reference(&transfer->resource, resource);
      *out_transfer = transfer;
      return mapping->linear;
   }
   if (res->compression_header) {
      struct pipe_resource temp = {
         .target = PIPE_TEXTURE_2D, .format = resource->format, .width0 = width, .height0 = height,
         .depth0 = 1, .array_size = 1, .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_LINEAR,
      };
      mapping->staging = native_resource_create(ctx->screen, &temp);
      bool overwrite = (usage & PIPE_MAP_WRITE) && !(usage & PIPE_MAP_READ) &&
                       !box->x && !box->y && box->width == width && box->height == height &&
                       !(usage & PIPE_MAP_FLUSH_EXPLICIT) &&
                       (usage & (PIPE_MAP_DISCARD_RANGE | PIPE_MAP_DISCARD_WHOLE_RESOURCE));
      if (!mapping->staging || (!overwrite && !native_copy_color(ctx, mapping->staging, resource))) {
         pipe_resource_reference(&mapping->staging, NULL);
         free(mapping);
         return NULL;
      }
      struct native_resource *linear = (struct native_resource *)mapping->staging;
      uint8_t *pixels = (uint8_t *)linear->bo.map + box->y * linear->stride + box->x * 4;
      if (usage & PIPE_MAP_FLUSH_EXPLICIT) {
         transfer->stride = box->width * 4;
         transfer->layer_stride = transfer->stride * box->height;
         mapping->linear = malloc(transfer->layer_stride);
         if (!mapping->linear) {
            pipe_resource_reference(&mapping->staging, NULL);
            free(mapping);
            return NULL;
         }
         if ((usage & PIPE_MAP_READ) || !(usage & (PIPE_MAP_DISCARD_RANGE | PIPE_MAP_DISCARD_WHOLE_RESOURCE))) {
            for (int row = 0; row < box->height; row++)
               memcpy((uint8_t *)mapping->linear + row * transfer->stride,
                      pixels + row * linear->stride, transfer->stride);
         }
         pixels = (uint8_t *)mapping->linear;
      } else {
         transfer->stride = linear->stride;
         transfer->layer_stride = linear->stride * height;
      }
      pipe_resource_reference(&transfer->resource, resource);
      *out_transfer = transfer;
      return pixels;
   }
   unsigned cpp = resource->target == PIPE_BUFFER ? 1 : util_format_get_blocksize(resource->format);
   transfer->stride = res->twiddled ? box->width * cpp : res->stride;
   transfer->layer_stride = transfer->stride * (res->twiddled ? box->height : height);
   if (res->twiddled) {
      assert(mapping->linear);
      /* A write-only MSAA mapping supplies one new value per pixel.
       * Unmap or explicit flush replicates it across the samples.
       */
      if (!replicate &&
          ((usage & PIPE_MAP_READ) || !(usage & (PIPE_MAP_DISCARD_RANGE | PIPE_MAP_DISCARD_WHOLE_RESOURCE))))
         native_twiddle_transfer(res, mapping, box, false);
   }
   pipe_resource_reference(&transfer->resource, resource);
   *out_transfer = transfer;
   if (mapping->linear)
      return mapping->linear;
   return (uint8_t *)res->bo.map + box->y * res->stride + box->x * cpp;
}

static bool native_full_upload_has_opaque_alpha(const struct native_transfer *mapping)
{
   const struct pipe_transfer *transfer = &mapping->base;
   const struct pipe_box *box = &transfer->box;
   if (box->x || box->y || box->z || box->depth != 1 ||
       box->width != u_minify(transfer->resource->width0, transfer->level) ||
       box->height != u_minify(transfer->resource->height0, transfer->level))
      return false;

   for (unsigned y = 0; y < box->height; y++) {
      const uint8_t *row = (const uint8_t *)mapping->linear + (size_t)y * transfer->stride;
      for (unsigned x = 0; x < box->width; x++)
         if (row[4 * x + 3] != UINT8_MAX)
            return false;
   }
   return true;
}

static void native_store_staged_texture(struct pipe_context *ctx, struct native_transfer *mapping,
                                        const struct pipe_box *box, bool complete)
{
   struct native_screen *screen = (struct native_screen *)ctx->screen;
   struct native_resource *res = (struct native_resource *)mapping->base.resource;

   mtx_lock(&screen->mutex);
   native_twiddle_transfer(res, mapping, box, true);
   if (native_tracks_uploaded_alpha(res)) {
      uint32_t level = BITFIELD_BIT(mapping->base.level);
      bool opaque = complete && native_full_upload_has_opaque_alpha(mapping);
      native_record_alpha_write(screen, res, level, opaque ? level : 0);
   }
   mtx_unlock(&screen->mutex);
}

static void native_texture_unmap(struct pipe_context *ctx, struct pipe_transfer *transfer)
{
   struct native_transfer *mapping = (struct native_transfer *)transfer;
   if (mapping->regional_fbc) {
      if ((transfer->usage & PIPE_MAP_WRITE) && !(transfer->usage & PIPE_MAP_FLUSH_EXPLICIT))
         native_transfer_fbc_region(ctx, mapping, (struct native_resource *)transfer->resource,
                                    &transfer->box, true);
      pipe_resource_reference(&mapping->staging, NULL);
   } else if (mapping->staging) {
      if ((transfer->usage & PIPE_MAP_WRITE) &&
          (!(transfer->usage & PIPE_MAP_FLUSH_EXPLICIT) || mapping->staging_dirty))
         native_copy_color(ctx, transfer->resource, mapping->staging);
      pipe_resource_reference(&mapping->staging, NULL);
   } else if (mapping->linear && (transfer->usage & PIPE_MAP_WRITE) && !(transfer->usage & PIPE_MAP_FLUSH_EXPLICIT)) {
      native_store_staged_texture(ctx, mapping, &transfer->box, true);
   }
   struct native_screen *screen = (struct native_screen *)ctx->screen;
   bool buffer = transfer->resource->target == PIPE_BUFFER;
   bool buffer_write = buffer && (transfer->usage & PIPE_MAP_WRITE);
   if (buffer_write || mapping->tracks_texture_map) {
      struct native_resource *res = (struct native_resource *)transfer->resource;
      mtx_lock(&screen->mutex);
      if (buffer_write)
         res->write_maps--;
      if (mapping->tracks_texture_map)
         res->texture_maps--;
      mtx_unlock(&screen->mutex);
   }
   free(mapping->linear);
   pipe_resource_reference(&transfer->resource, NULL);
   /* The usual consecutive maps can share one descriptor. Overlapping
    * maps and other contexts still receive independently owned storage. */
   if (buffer && !p_atomic_cmpxchg_ptr(&screen->idle_buffer_transfer, NULL, mapping))
      return;
   free(transfer);
}

static void native_transfer_flush_region(struct pipe_context *ctx, struct pipe_transfer *transfer,
                                          const struct pipe_box *region)
{
   struct native_transfer *mapping = (struct native_transfer *)transfer;
   const struct pipe_box *mapped = &transfer->box;
   if (!mapping->linear || !(transfer->usage & PIPE_MAP_WRITE) ||
       region->x < 0 || region->y < 0 || region->z < 0 ||
       region->width <= 0 || region->height <= 0 || region->depth <= 0 ||
       region->width > mapped->width - region->x || region->height > mapped->height - region->y ||
       region->depth > mapped->depth - region->z)
      return;
   struct pipe_box box = *region;
   box.x += mapped->x;
   box.y += mapped->y;
   box.z += mapped->z;
   if (mapping->regional_fbc) {
      native_transfer_fbc_region(ctx, mapping, (struct native_resource *)transfer->resource, &box, true);
   } else if (mapping->staging) {
      struct native_resource *staging = (struct native_resource *)mapping->staging;
      uint8_t *dst = (uint8_t *)staging->bo.map + box.y * staging->stride + box.x * 4;
      const uint8_t *src = (const uint8_t *)mapping->linear + region->y * transfer->stride + region->x * 4;
      for (int row = 0; row < region->height; row++)
         memcpy(dst + row * staging->stride, src + row * transfer->stride, region->width * 4);
      mapping->staging_dirty = true;
   } else {
      native_store_staged_texture(ctx, mapping, &box, false);
   }
}

static bool native_blit_rgba8(enum pipe_format format)
{
   return format == PIPE_FORMAT_R8G8B8A8_UNORM || format == PIPE_FORMAT_B8G8R8A8_UNORM;
}

/* Find the first destination pixel whose center maps at or past a source
 * edge. The source box is normalized and flipping is handled by the caller.
 */
static int native_blit_project_edge(int edge, int src_start, int src_extent, int dst_extent)
{
   int64_t delta = (int64_t)edge - src_start;
   if (delta <= 0)
      return 0;
   if (delta >= src_extent)
      return dst_extent;

   int64_t num = 2 * delta * dst_extent - src_extent;
   int64_t den = 2LL * src_extent;
   return (MAX2(num, 0) + den - 1) / den;
}

static bool native_blit_clip_axis(int dst_start, int dst_extent, int dst_limit,
                                  int src_start, int src_extent, int src_limit, bool flip,
                                  unsigned scissor_start, unsigned scissor_end,
                                  int *clip_start, int *clip_extent)
{
   int first = native_blit_project_edge(0, src_start, src_extent, dst_extent);
   int end = native_blit_project_edge(src_limit, src_start, src_extent, dst_extent);
   int64_t start = (int64_t)dst_start + (flip ? dst_extent - end : first);
   int64_t stop = (int64_t)dst_start + (flip ? dst_extent - first : end);

   start = MAX2(start, scissor_start);
   stop = MIN3(stop, dst_limit, scissor_end);
   if (stop <= start)
      return false;
   *clip_start = start;
   *clip_extent = stop - start;
   return true;
}

static int native_try_transfer_copy(struct pipe_context *ctx, const struct pipe_blit_info *blit,
                                    const struct pipe_box *source, bool flip_x, bool flip_y);

static void native_resource_copy_region(struct pipe_context *ctx, struct pipe_resource *dst,
                                         unsigned dst_level, unsigned dstx, unsigned dsty, unsigned dstz,
                                         struct pipe_resource *src, unsigned src_level,
                                         const struct pipe_box *source)
{
   bool buffer = src->target == PIPE_BUFFER;
   if (buffer != (dst->target == PIPE_BUFFER) ||
       !native_owns_resource(ctx->screen, src) || !native_owns_resource(ctx->screen, dst))
      return;
   unsigned cpp = buffer ? 1 : util_format_get_blocksize(src->format);
   if (!buffer && (cpp != util_format_get_blocksize(dst->format) ||
                   util_format_is_compressed(src->format) || util_format_is_compressed(dst->format)))
      return;
   const struct pipe_box target = {
      .x = dstx, .y = dsty, .z = dstz,
      .width = source->width, .height = source->height, .depth = source->depth,
   };
   if (!buffer && src->format == dst->format && native_blit_rgba8(src->format)) {
      const struct pipe_blit_info blit = {
         .src = {.resource = src, .level = src_level, .box = *source, .format = src->format},
         .dst = {.resource = dst, .level = dst_level, .box = target, .format = dst->format},
         .mask = PIPE_MASK_RGBA, .filter = PIPE_TEX_FILTER_NEAREST,
      };
      int result = native_try_transfer_copy(ctx, &blit, source, false, false);
      if (result != -ENOTSUP)
         return;
   }

   struct pipe_transfer *from, *to;
   /* Stream upload buffers are written by the CPU and only read by the GPU,
    * so their contents are final once mapped: a staging upload (such as a
    * threaded context's buffer update) need not wait for the GPU. */
   const unsigned read = buffer && ((struct native_resource *)src)->stream_upload ?
                         PIPE_MAP_READ | PIPE_MAP_UNSYNCHRONIZED : PIPE_MAP_READ;
   const uint8_t *input = native_texture_map(ctx, src, src_level, read, source, &from);
   if (!input)
      return;
   uint8_t *output = native_texture_map(ctx, dst, dst_level, PIPE_MAP_WRITE | PIPE_MAP_DISCARD_RANGE, &target, &to);
   if (output) {
      size_t bytes = (size_t)source->width * cpp;
      /* Gallium copy regions do not overlap. Preserve the texels' bits even
       * when the source and destination interpret the channels differently. */
      for (unsigned z = 0; z < (unsigned)source->depth; z++) {
         for (unsigned y = 0; y < (unsigned)source->height; y++)
            memcpy(output + z * (size_t)to->layer_stride + y * (size_t)to->stride,
                   input + z * (size_t)from->layer_stride + y * (size_t)from->stride, bytes);
      }
      native_texture_unmap(ctx, to);
   }
   native_texture_unmap(ctx, from);
}

static bool native_blit_z24(enum pipe_format format)
{
   return format == PIPE_FORMAT_Z24X8_UNORM || format == PIPE_FORMAT_Z24_UNORM_S8_UINT;
}

struct native_copy_transfer_data {
   _Alignas(16) struct pvr_native_pixel_program pixel;
   _Alignas(16) uint32_t shared[PVR_NATIVE_TEXTURE_STATE_DWORDS + 4];
   _Alignas(16) uint32_t eot[PVR_NATIVE_CLEAR_PDS_WORDS];
};

static int native_submit_transfer_job(struct native_screen *screen, struct drm_pvr_job *job)
{
   struct drm_pvr_ioctl_submit_jobs_args submit = {.jobs = DRM_PVR_OBJ_ARRAY(1, job)};
   atomic_thread_fence(memory_order_release);
   return pvr_native_ioctl(screen->fd, DRM_IOCTL_PVR_SUBMIT_JOBS, &submit);
}

static int native_wait_transfer_sync(struct native_screen *screen, uint32_t handle)
{
   struct timespec now;
   if (clock_gettime(CLOCK_MONOTONIC, &now))
      return -errno;

   struct drm_syncobj_wait wait = {
      .handles = (uintptr_t)&handle, .count_handles = 1,
      .timeout_nsec = (int64_t)now.tv_sec * 1000000000 + now.tv_nsec + 2000000000,
   };
   int ret = pvr_native_ioctl(screen->fd, DRM_IOCTL_SYNCOBJ_WAIT, &wait);
   atomic_thread_fence(memory_order_acquire);
   return ret;
}

static int native_submit_transfer_locked(struct native_screen *screen, struct drm_pvr_job *job)
{
   int ret = native_submit_transfer_job(screen, job);
   return ret ? ret : native_wait_transfer_sync(screen, screen->sync);
}

static unsigned native_last_render_slot(const struct native_render *render)
{
   unsigned count = render->slot_count ? render->slot_count : render_slots;
   return (render->next_slot + count - 1) % count;
}

static unsigned native_last_copy_slot(const struct native_screen *screen)
{
   return (screen->copy_next + ARRAY_SIZE(screen->copy_slots) - 1) % ARRAY_SIZE(screen->copy_slots);
}

static uint32_t native_render_tail_sync(const struct native_screen *screen)
{
   if (screen->timestamp_tail)
      return screen->timestamp_tail;
   if (screen->copy_is_tail)
      return screen->copy_slots[native_last_copy_slot(screen)].sync;

   const struct native_render *render = &screen->render;
   const struct native_render_slot *previous = &render->slots[native_last_render_slot(render)];
   return previous->busy ? previous->fragment_sync : 0;
}

/* True when no earlier render is still executing on the GPU. */
static bool native_gpu_idle(const struct native_screen *screen)
{
   uint32_t tail = native_render_tail_sync(screen);
   if (!tail)
      return true;
   struct drm_syncobj_wait wait = {
      .handles = (uintptr_t)&tail, .count_handles = 1, .timeout_nsec = 0,
   };
   return !pvr_native_ioctl(screen->fd, DRM_IOCTL_SYNCOBJ_WAIT, &wait);
}

static void native_clear_timestamp_tail(struct native_screen *screen)
{
   if (!screen->timestamp_tail)
      return;
   pvr_native_ioctl(screen->fd, DRM_IOCTL_SYNCOBJ_DESTROY,
                    &(struct drm_syncobj_destroy){.handle = screen->timestamp_tail});
   screen->timestamp_tail = 0;
}

static void native_retire_render_tail(struct native_screen *screen)
{
   native_clear_timestamp_tail(screen);
   screen->order_next_render_after_tail = false;
   /* A copy can finish while a later render batch is still being built.
    * Only a full drain can release entries without an exported fence. */
   if (!screen->lost && !screen->render.batch.count) {
      for (unsigned i = 0; i < ARRAY_SIZE(screen->retired_textures); i++) {
         struct native_retired_texture *retired = &screen->retired_textures[i];
         if (retired->bo.handle && retired->fence_fd == native_retire_unfenced) {
            retired->fence_fd = native_retire_ready;
            native_queue_texture_clear_locked(screen, retired);
         }
      }
   }
   for (unsigned i = 0; i < ARRAY_SIZE(screen->render.slots); i++)
      screen->render.slots[i].busy = false;
   for (unsigned i = 0; i < ARRAY_SIZE(screen->copy_slots); i++)
      screen->copy_slots[i].pending = false;
   screen->copy_is_tail = false;
   screen->unpublished_writes = false;
}

static bool native_wait_copy_slot(struct native_screen *screen, unsigned slot)
{
   if (!screen->copy_slots[slot].pending)
      return true;
   if (native_wait_transfer_sync(screen, screen->copy_slots[slot].sync)) {
      screen->lost = true;
      return false;
   }
   if (!screen->timestamp_tail && screen->copy_is_tail && slot == native_last_copy_slot(screen))
      native_retire_render_tail(screen);
   else
      screen->copy_slots[slot].pending = false;
   return true;
}

static void native_destroy_copy_slots(struct native_screen *screen)
{
   for (unsigned i = 0; i < ARRAY_SIZE(screen->copy_slots); i++) {
      if (screen->copy_slots[i].sync)
         pvr_native_ioctl(screen->fd, DRM_IOCTL_SYNCOBJ_DESTROY,
                          &(struct drm_syncobj_destroy){.handle = screen->copy_slots[i].sync});
      screen->copy_slots[i].sync = 0;
   }
}

#ifdef HAVE_POWERVR
static bool native_import_shared_access(struct native_screen *screen, const struct native_shared_bo *shared,
                                        unsigned access, uint32_t *handle);

static bool native_publish_copy_read(struct native_screen *screen, const struct native_resource *src,
                                     uint32_t completion)
{
   if (!src->shared)
      return true;
   if (src->shared->dma_fd < 0)
      return false;
   if (native_publish_syncobj(screen, src->shared->dma_fd, completion, DMA_BUF_SYNC_READ))
      return true;

   struct drm_syncobj_handle sync_file = {
      .handle = completion,
      .flags = DRM_SYNCOBJ_HANDLE_TO_FD_FLAGS_EXPORT_SYNC_FILE,
   };
   if (pvr_native_ioctl(screen->fd, DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, &sync_file))
      return false;

   struct dma_buf_import_sync_file import = {.flags = DMA_BUF_SYNC_READ, .fd = sync_file.fd};
   int ret = pvr_native_ioctl(src->shared->dma_fd, DMA_BUF_IOCTL_IMPORT_SYNC_FILE, &import);
   close(sync_file.fd);
   return ret == 0;
}
#endif

static bool native_prepare_copy_program(struct native_screen *screen)
{
   if (screen->copy_usc.handle)
      return true;

   pco_shader *shader = pvr_native_compile_color_copy(screen->compiler, PVR_COPY_AFFINE);
   if (!shader || !pco_shader_binary_size(shader) || pco_shader_binary_size(shader) > page_size / 2) {
      ralloc_free(shader);
      return false;
   }

   const uint64_t pds = screen->heaps[DRM_PVR_HEAP_PDS_CODE_DATA].base + copy_program_offset;
   const uint64_t usc = screen->heaps[DRM_PVR_HEAP_USC_CODE].base + copy_program_offset;
   const uint64_t flags = DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS;
   if (pvr_native_bo_create(screen->fd, screen->vm, pds, page_size, flags, &screen->copy_pds) ||
       pvr_native_bo_create(screen->fd, screen->vm, usc, page_size, flags, &screen->copy_usc))
      goto fail;
   for (unsigned i = 0; i < ARRAY_SIZE(screen->copy_slots); i++) {
      struct drm_syncobj_create sync = {0};
      if (pvr_native_ioctl(screen->fd, DRM_IOCTL_SYNCOBJ_CREATE, &sync))
         goto fail;
      screen->copy_slots[i].sync = sync.handle;
   }
   memcpy(screen->copy_usc.map, pco_shader_binary_data(shader), pco_shader_binary_size(shader));
   screen->copy_shader_temps[PVR_COPY_AFFINE] = pco_shader_data(shader)->common.temps;
   unsigned next = ALIGN_POT(pco_shader_binary_size(shader), 64);
   ralloc_free(shader);
   /* Keep the resolve programs in the second half. An optional program
    * which does not fit simply leaves its copies on the affine path. */
   for (unsigned mode = PVR_COPY_DIRECT; mode < PVR_COPY_AFFINE; mode++) {
      shader = pvr_native_compile_color_copy(screen->compiler, mode);
      unsigned bytes = shader ? pco_shader_binary_size(shader) : 0;
      if (bytes && next + bytes <= page_size / 2) {
         memcpy((uint8_t *)screen->copy_usc.map + next, pco_shader_binary_data(shader), bytes);
         screen->copy_shader_offset[mode] = next;
         screen->copy_shader_temps[mode] = pco_shader_data(shader)->common.temps;
         next += ALIGN_POT(bytes, 64);
      }
      ralloc_free(shader);
   }
   return true;

fail:
   native_destroy_copy_slots(screen);
   pvr_native_bo_destroy(screen->fd, screen->vm, &screen->copy_usc);
   pvr_native_bo_destroy(screen->fd, screen->vm, &screen->copy_pds);
   ralloc_free(shader);
   return false;
}

static bool
native_prepare_resolve_program(struct native_screen *screen, enum pipe_format format,
                                unsigned samples, uint32_t *usc, unsigned *temps)
{
   unsigned index = util_logbase2(samples) - 1;
   unsigned offset = page_size / 2 + index * page_size / 4;
   if (screen->resolve_format[index] != format) {
      pco_shader *shader = pvr_native_compile_color_resolve(screen->compiler, format, samples);
      unsigned size = shader ? pco_shader_binary_size(shader) : 0;
      if (!size || size > page_size / 4) {
         ralloc_free(shader);
         return false;
      }
      /* Earlier slots can still be using the old resolve shader. */
      if (!native_wait_copy_slot(screen, native_last_copy_slot(screen))) {
         ralloc_free(shader);
         return false;
      }
      memcpy((uint8_t *)screen->copy_usc.map + offset, pco_shader_binary_data(shader), size);
      screen->resolve_temps[index] = pco_shader_data(shader)->common.temps;
      screen->resolve_format[index] = format;
      ralloc_free(shader);
   }
   *usc = copy_program_offset + offset;
   *temps = screen->resolve_temps[index];
   return true;
}

static int native_transfer_copy_locked(struct native_screen *screen, struct native_resource *dst,
                                       struct native_resource *src, const struct pipe_box *source,
                                       const struct pipe_box *target, const struct pipe_box *clip,
                                       bool flip_x, bool flip_y, bool linear,
                                       enum pipe_format src_format, enum pipe_format dst_format,
                                       const uint8_t swizzle[4])
{
   if (screen->lost)
      return -EIO;
   unsigned samples = MAX2(src->base.nr_samples, 1);
   if ((src->pending_clear && samples == 1) || !native_prepare_copy_program(screen))
      return -ENOTSUP;
   if (!native_materialize_clear(screen, src))
      return -EIO;

   enum pvr_native_copy_coords mode = PVR_COPY_AFFINE;
   if (samples == 1 && !flip_x && source->x == target->x && source->width == target->width &&
       source->height == target->height && (flip_y || source->y == target->y)) {
      enum pvr_native_copy_coords unit = flip_y ? PVR_COPY_FLIP_Y : PVR_COPY_DIRECT;
      if (screen->copy_shader_offset[unit])
         mode = unit;
   }
   uint32_t usc = copy_program_offset + screen->copy_shader_offset[mode];
   unsigned temps = screen->copy_shader_temps[mode];
   if (samples > 1 && !native_prepare_resolve_program(screen, native_color_output_format(dst_format),
                                                     samples, &usc, &temps))
      return screen->lost ? -EIO : -ENOTSUP;

   static_assert(sizeof(struct native_copy_transfer_data) * ARRAY_SIZE(screen->copy_slots) <= page_size,
                 "Copy transfer slots must fit in one PDS page");
   const unsigned slot = screen->copy_next;
   if (!native_wait_copy_slot(screen, slot))
      return -EIO;
   struct native_copy_transfer_data *data = (struct native_copy_transfer_data *)screen->copy_pds.map + slot;
   const unsigned offset = slot * sizeof(*data);
   const unsigned pds_offset = copy_program_offset + offset;
   const uint64_t shared = screen->copy_pds.address + offset +
                           offsetof(struct native_copy_transfer_data, shared);
   struct pvr_native_texture_info texture = {
      .address = native_image_address(src) + native_image_offset(src, 0, source->z),
      .format = src_format, .width = src->base.width0, .height = src->base.height0,
      .levels = 1, .pitch = src->stride, .twiddled = src->twiddled, .samples = samples,
      .fbc = native_fbc_layout(src),
      .swizzle = {native_sampler_swizzle(src_format, PIPE_SWIZZLE_X),
                  native_sampler_swizzle(src_format, PIPE_SWIZZLE_Y),
                  native_sampler_swizzle(src_format, PIPE_SWIZZLE_Z),
                  native_sampler_swizzle(src_format, PIPE_SWIZZLE_W)},
      .wrap_s = 2, .wrap_t = 2, .unnormalized = samples == 1,
      .min_linear = linear, .mag_linear = linear,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(texture.swizzle); i++) {
      if (swizzle && swizzle[i] > PIPE_SWIZZLE_W)
         texture.swizzle[i] = swizzle[i];
      if (texture.swizzle[i] == PIPE_SWIZZLE_0 || texture.swizzle[i] == PIPE_SWIZZLE_1)
         texture.swizzle[i] ^= 1;
   }
   struct pvr_native_color_surface surface =
      native_color_surface(dst, (struct native_color_slice){.layer = target->z, .format = dst_format});
   _Alignas(8) uint32_t stream[PVR_NATIVE_TRANSFER_WORDS];
   if (!pvr_native_encode_texture(data->shared, &texture) ||
       !pvr_native_encode_pixel_program(&data->pixel, usc, temps,
                                        shared, ARRAY_SIZE(data->shared)) ||
       !pvr_native_encode_clear(stream, data->eot, &surface, NULL,
                                 clip->x, clip->y, clip->width, clip->height,
                                 pds_offset + offsetof(struct native_copy_transfer_data, eot),
                                 program_offset, program_offset))
      return -ENOTSUP;

   /* Map absolute destination pixel centers to the source rectangle.
    * The texture sampler clamps and filters against the source image edges.
    */
   float scale_x = (float)source->width / target->width;
   float scale_y = (float)source->height / target->height;
   if (flip_x)
      scale_x = -scale_x;
   if (flip_y)
      scale_y = -scale_y;
   data->shared[8] = fui(scale_x);
   data->shared[9] = fui(scale_y);
   data->shared[10] = fui(source->x + (flip_x ? source->width : 0) - target->x * scale_x);
   data->shared[11] = fui(source->y + (flip_y ? source->height : 0) - target->y * scale_y);
   if (mode == PVR_COPY_FLIP_Y)
      data->shared[8] = data->shared[11];
   stream[2] = pds_offset;
   stream[3] = pds_offset + offsetof(struct pvr_native_pixel_program, uniform_code);
   stream[5] = pds_offset + offsetof(struct pvr_native_pixel_program, uniform_data);
   stream[6] = 0x10001; /* CR_ISP_BGOBJVALS: texture state and one PDS temporary unit. */
   stream[7] = 0x800000; /* One USC shared unit. */
   stream[28] = 0x200; /* Enable the background shader. */

   bool full = !clip->x && !clip->y && (unsigned)clip->width == surface.width &&
               (unsigned)clip->height == surface.height;
   if ((!full && !native_materialize_clear(screen, dst)) || !native_submit_draws_locked(screen))
      return -EIO;
#ifdef HAVE_POWERVR
   /* Locally exported buffers can have a shared record before an import
    * supplies a DMA-BUF fd. Keep a reference so other users can see our fence.
    */
   if (src->shared && src->shared->dma_fd < 0) {
      struct drm_prime_handle prime = {
         .handle = src->bo.handle, .flags = DRM_CLOEXEC | DRM_RDWR,
      };
      if (!pvr_native_ioctl(screen->fd, DRM_IOCTL_PRIME_HANDLE_TO_FD, &prime))
         src->shared->dma_fd = prime.fd;
   }
#endif

   const uint32_t dependency = native_render_tail_sync(screen);
   const uint32_t completion = screen->copy_slots[slot].sync;
   uint32_t external = 0;
#ifdef HAVE_POWERVR
   if (src->shared && src->shared->dma_fd >= 0 &&
       !native_import_shared_access(screen, src->shared, DMA_BUF_SYNC_READ, &external))
      return -EIO;
#endif
   struct drm_pvr_sync_op sync[3];
   unsigned count = 0;
   if (dependency)
      sync[count++] = (struct drm_pvr_sync_op){.handle = dependency, .flags = DRM_PVR_SYNC_OP_FLAG_WAIT};
   if (external)
      sync[count++] = (struct drm_pvr_sync_op){.handle = external, .flags = DRM_PVR_SYNC_OP_FLAG_WAIT};
   sync[count++] = (struct drm_pvr_sync_op){.handle = completion, .flags = DRM_PVR_SYNC_OP_FLAG_SIGNAL};
   struct drm_pvr_job job = {
      .type = DRM_PVR_JOB_TYPE_TRANSFER_FRAG, .context_handle = screen->transfer,
      .flags = DRM_PVR_SUBMIT_JOB_TRANSFER_CMD_SINGLE_CORE,
      .cmd_stream_len = sizeof(stream), .cmd_stream = (uintptr_t)stream,
      .sync_ops = DRM_PVR_OBJ_ARRAY(count, sync),
   };
   int ret = native_submit_transfer_job(screen, &job);
   if (external)
      pvr_native_ioctl(screen->fd, DRM_IOCTL_SYNCOBJ_DESTROY,
                       &(struct drm_syncobj_destroy){.handle = external});
   if (ret) {
      screen->lost = true;
      return -EIO;
   }

   native_clear_timestamp_tail(screen);
   screen->copy_slots[slot].pending = true;
   screen->copy_slots[slot].private_mip_after_render = false;
   screen->copy_next = (slot + 1) % ARRAY_SIZE(screen->copy_slots);
   screen->copy_is_tail = true;
#ifdef HAVE_POWERVR
   screen->unpublished_writes |= dst->shared != NULL;
#endif
   if (screen->snapshot.owner == dst)
      screen->snapshot.active = false;
   if (native_tracks_uploaded_alpha(dst)) {
      /* The submit above has resolved any queued source writes. Match the
       * physical view formats, and use only fully covered destinations.
       */
      bool opaque = full && !swizzle && !src->pending_clear &&
                    src_format == src->base.format && dst_format == dst->base.format &&
                    src_format == dst_format && native_tracks_uploaded_alpha(src) &&
                    (native_opaque_alpha_levels(src) & BITFIELD_BIT(0));
      native_record_alpha_write(screen, dst, BITFIELD_BIT(0),
                                opaque ? BITFIELD_BIT(0) : 0);
   } else {
      dst->revision = ++screen->resource_revision;
   }
   dst->pending_clear = false;
   dst->pristine_clear = false;
#ifdef HAVE_POWERVR
   /* A different DMA-BUF consumer must see the pending read before reuse. */
   if (!native_publish_copy_read(screen, src, completion) && !native_wait_copy_slot(screen, slot))
      return -EIO;
#endif
   return 0;
}

static bool native_copy_color_region(struct native_screen *screen, struct native_resource *dst,
                                       struct native_resource *src, const struct pipe_box *box)
{
   const struct pipe_box target = {.width = box->width, .height = box->height, .depth = 1};
   mtx_lock(&screen->mutex);
   bool copied = native_finish_draws_locked(screen) &&
                 native_materialize_clear(screen, src) &&
#ifdef HAVE_POWERVR
                 native_wait_shared(dst, POLLOUT) &&
#endif
                 native_transfer_copy_locked(screen, dst, src, box, &target, &target,
                                             false, false, false, src->base.format, dst->base.format, NULL) == 0 &&
                 native_finish_draws_locked(screen);
   mtx_unlock(&screen->mutex);
   return copied;
}

/* Keep the resource's GPU address and FBC layout stable across CPU maps.
 * Read fresh edge pixels at writeback, under the same lock as the store. Two
 * disjoint maps or explicit flushes may touch the same compression block. */
static bool native_transfer_fbc_region(struct pipe_context *ctx, struct native_transfer *map,
                                       struct native_resource *image, const struct pipe_box *box, bool write)
{
   struct native_screen *screen = (struct native_screen *)ctx->screen;
   struct native_resource *staging = (struct native_resource *)map->staging;
   struct pipe_box tiles = native_staging_tiles(&image->base, box);
   const struct pipe_box local = {.width = tiles.width, .height = tiles.height, .depth = 1};
   const struct pipe_box *mapped = &map->base.box;
   unsigned cpp = util_format_get_blocksize(image->base.format);
   uint8_t *cpu = (uint8_t *)map->linear + (box->y - mapped->y) * map->base.stride +
                  (box->x - mapped->x) * cpp;
   uint8_t *pixels = (uint8_t *)staging->bo.map + (box->y - tiles.y) * staging->stride +
                     (box->x - tiles.x) * cpp;
   enum pipe_format fmt = image->base.format;
   bool entire_tiles = box->width == tiles.width && box->height == tiles.height;
   mtx_lock(&screen->mutex);
   bool ok = native_finish_draws_locked(screen) && native_materialize_clear(screen, image);
   if (ok && (!write || !entire_tiles))
      ok = !native_transfer_copy_locked(screen, staging, image, &tiles, &local, &local,
                                        false, false, false, fmt, fmt, NULL) &&
           native_finish_draws_locked(screen);
   if (ok) {
      for (int row = 0; row < box->height; row++) {
         uint8_t *staging_row = pixels + (size_t)row * staging->stride;
         uint8_t *cpu_row = cpu + (size_t)row * map->base.stride;
         if (write)
            memcpy(staging_row, cpu_row, box->width * cpp);
         else
            memcpy(cpu_row, staging_row, box->width * cpp);
      }
      if (write)
         ok = !native_transfer_copy_locked(screen, image, staging, &local, &tiles, &tiles,
                                           false, false, false, fmt, fmt, NULL) &&
              native_finish_draws_locked(screen);
   }
   if (!ok && write)
      screen->lost = true;
   mtx_unlock(&screen->mutex);
   return ok;
}

static int native_try_transfer_copy(struct pipe_context *ctx, const struct pipe_blit_info *blit,
                                    const struct pipe_box *source, bool flip_x, bool flip_y)
{
   struct native_screen *screen = (struct native_screen *)ctx->screen;
   struct native_resource *src = (struct native_resource *)blit->src.resource;
   struct native_resource *dst = (struct native_resource *)blit->dst.resource;
   const struct pipe_box *target = &blit->dst.box;
   const unsigned external = PIPE_BIND_SHARED | PIPE_BIND_SCANOUT | PIPE_BIND_DISPLAY_TARGET;
   const bool resolve = src->base.nr_samples > 1;
   const bool scaled = source->width != target->width || source->height != target->height;
   const bool full = !target->x && !target->y && target->width == dst->base.width0 &&
                     target->height == dst->base.height0 && !blit->scissor_enable;
   const bool present_resolve = resolve && full && dst->base.target == PIPE_TEXTURE_2D;
   const bool src_2d = src->base.target == PIPE_TEXTURE_2D ||
                       (resolve && src->base.target == PIPE_TEXTURE_2D_ARRAY);
   const bool dst_2d = dst->base.target == PIPE_TEXTURE_2D ||
                       (resolve && dst->base.target == PIPE_TEXTURE_2D_ARRAY);
   if (pvr_get_packed_bvnc(&screen->info) != PVR_BVNC_PACK(36, 56, 104, 183) ||
       blit->src.level || blit->dst.level || !src_2d || !dst_2d ||
       source->z < 0 || target->z < 0 ||
       source->z + (int64_t)source->depth > src->base.array_size ||
       target->z + (int64_t)target->depth > dst->base.array_size ||
       dst->base.nr_samples > 1 || dst->base.nr_storage_samples > 1 ||
       (resolve ? (scaled || (src->base.nr_samples != 2 && src->base.nr_samples != 4)) :
                  (src->base.nr_storage_samples > 1 || (dst->compression_header && (!full || scaled)))) ||
       (scaled && blit->filter != PIPE_TEX_FILTER_NEAREST && blit->filter != PIPE_TEX_FILTER_LINEAR) ||
       (src->compression_header && !src->scanout_fbc) ||
       (!present_resolve && (dst->base.bind & external)) ||
       !(dst->base.bind & PIPE_BIND_RENDER_TARGET) || src->bo.handle == dst->bo.handle)
      return -ENOTSUP;
#ifdef HAVE_POWERVR
   if (dst->shared && !present_resolve)
      return -ENOTSUP;
#endif

   /* Clip the stores only. Recomputing the texture mapping from the
    * clipped rectangles would change the original sampling positions.
    */
   const struct pipe_scissor_state scissor = blit->scissor_enable ? blit->scissor :
      (struct pipe_scissor_state){.maxx = dst->base.width0, .maxy = dst->base.height0};
   struct pipe_box clip = *target;
   if (!native_blit_clip_axis(target->x, target->width, dst->base.width0,
                              source->x, source->width, src->base.width0, flip_x,
                              scissor.minx, scissor.maxx, &clip.x, &clip.width) ||
       !native_blit_clip_axis(target->y, target->height, dst->base.height0,
                              source->y, source->height, src->base.height0, flip_y,
                              scissor.miny, scissor.maxy, &clip.y, &clip.height))
      return 0;

   /* Source clipping can make a nominally full blit a partial write. Keep
    * existing compressed blocks intact in that case. The transfer encoder
    * checks the block alignment of the resulting PBE store. */
   if (!resolve && dst->compression_header &&
       (clip.x || clip.y || clip.width != target->width || clip.height != target->height))
      return -ENOTSUP;

   mtx_lock(&screen->mutex);
   int ret = 0;
#ifdef HAVE_POWERVR
   if (!native_wait_shared(dst, POLLOUT))
      ret = -EIO;
#endif
   /* Each array layer is a separate two-dimensional TPU and PBE image. */
   struct pipe_box src_layer = *source, dst_layer = *target;
   for (int layer = 0; !ret && layer < target->depth; layer++) {
      src_layer.z = source->z + layer;
      dst_layer.z = target->z + layer;
      ret = native_transfer_copy_locked(screen, dst, src, &src_layer, &dst_layer, &clip, flip_x, flip_y,
                                       scaled && blit->filter == PIPE_TEX_FILTER_LINEAR,
                                       blit->src.format, blit->dst.format, blit->swizzle_enable ? blit->swizzle : NULL);
   }
#ifdef HAVE_POWERVR
   /* A shared drawable may have been exported with implicit sync. Make the
    * resolve visible before returning it to another owner. */
   if (!ret && dst->shared && dst->shared->implicit_flush_required &&
       !native_wait_copy_slot(screen, native_last_copy_slot(screen)))
      ret = -EIO;
#endif
   mtx_unlock(&screen->mutex);
   return ret;
}

static bool native_copy_blit(struct pipe_context *ctx, const struct pipe_blit_info *blit)
{
   struct pipe_resource *src = blit->src.resource, *dst = blit->dst.resource;
   struct pipe_box source = blit->src.box;
   const struct pipe_box *target = &blit->dst.box;
   bool flip_x = source.width < 0, flip_y = source.height < 0;
   int64_t width = flip_x ? -(int64_t)source.width : source.width;
   int64_t height = flip_y ? -(int64_t)source.height : source.height;
   bool scaled = width != target->width || height != target->height;
   if (!src || !dst || !native_owns_resource(ctx->screen, src) ||
       !native_owns_resource(ctx->screen, dst) || src->target == PIPE_BUFFER || dst->target == PIPE_BUFFER ||
       util_format_linear(blit->src.format) != util_format_linear(src->format) ||
       util_format_linear(blit->dst.format) != util_format_linear(dst->format) ||
       target->width <= 0 || target->height <= 0 || target->depth <= 0 ||
       width <= 0 || width > INT_MAX || height <= 0 || height > INT_MAX ||
       source.depth != target->depth || (flip_x && source.x - width < INT_MIN) ||
       (flip_y && source.y - height < INT_MIN) ||
       blit->alpha_blend ||
       blit->num_window_rectangles || blit->dst_sample)
      return false;

   const bool resolve = src->nr_samples > 1 && dst->nr_samples <= 1 &&
                        util_format_is_pure_uint(blit->src.format) == util_format_is_pure_uint(blit->dst.format) &&
                        util_format_is_pure_sint(blit->src.format) == util_format_is_pure_sint(blit->dst.format) &&
                        !util_format_is_depth_or_stencil(blit->src.format) &&
                        pvr_native_tpu_format(blit->src.format) >= 0 &&
                        pvr_native_render_format_supported(blit->dst.format) &&
                        (blit->mask & util_format_colormask(util_format_description(blit->dst.format))) ==
                           util_format_colormask(util_format_description(blit->dst.format));
   const bool opaque_src = src->format == PIPE_FORMAT_R8G8B8X8_UNORM ||
                           src->format == PIPE_FORMAT_B8G8R8X8_UNORM;
   const bool opaque_copy = opaque_src && src->nr_samples <= 1 &&
                            native_blit_rgba8(dst->format) && blit->mask == PIPE_MASK_RGBA;
   const bool color = resolve || (src->format == blit->src.format && dst->format == blit->dst.format &&
                                  native_blit_rgba8(src->format) && native_blit_rgba8(dst->format) &&
                                  blit->mask == PIPE_MASK_RGBA);
   const bool depth = native_blit_z24(src->format) && native_blit_z24(dst->format) &&
                      blit->mask && !(blit->mask & ~(PIPE_MASK_Z | PIPE_MASK_S)) &&
                      (!(blit->mask & PIPE_MASK_S) ||
                       (src->format == PIPE_FORMAT_Z24_UNORM_S8_UINT &&
                        dst->format == PIPE_FORMAT_Z24_UNORM_S8_UINT));
   /* A blit from an RGB framebuffer can explicitly request opaque alpha.
    * The RGBX texture view already applies this swizzle in the GPU copy. */
   if (blit->swizzle_enable) {
      for (unsigned i = 0; i < 4; i++)
         if (blit->swizzle[i] != i &&
             (!resolve || (blit->swizzle[i] != PIPE_SWIZZLE_0 && blit->swizzle[i] != PIPE_SWIZZLE_1)) &&
             !(opaque_copy && i == 3 && blit->swizzle[i] == PIPE_SWIZZLE_1))
            return false;
   }
   if (!(color || opaque_copy || (depth && !scaled)))
      return false;

   if (flip_x)
      source.x -= width;
   if (flip_y)
      source.y -= height;
   source.width = width;
   source.height = height;
   if (color || opaque_copy) {
      int ret = native_try_transfer_copy(ctx, blit, &source, flip_x, flip_y);
      if (ret != -ENOTSUP)
         return ret == 0;
      /* The transfer shader supplies opaque alpha through the texture swizzle.
       * The raw CPU copy below would copy the unused X byte into alpha. */
      if (opaque_copy || resolve || scaled)
         return false;
   }
   if (blit->scissor_enable)
      return false;
   struct pipe_transfer *from, *to;
   const uint8_t *input = native_texture_map(ctx, src, blit->src.level, PIPE_MAP_READ, &source, &from);
   if (!input)
      return false;
   const size_t row_bytes = (size_t)target->width * sizeof(uint32_t);
   size_t row_stride = from->stride, layer_stride = from->layer_stride;
   uint8_t *snapshot = NULL;
   if (((struct native_resource *)src)->bo.handle == ((struct native_resource *)dst)->bo.handle) {
      /* Even different resource wrappers can share one BO. Take the source
       * snapshot before mapping the destination, including for reversed copies.
       */
      snapshot = malloc(row_bytes * target->height * target->depth);
      if (!snapshot) {
         native_texture_unmap(ctx, from);
         return false;
      }
      for (int z = 0; z < target->depth; z++) {
         for (int y = 0; y < target->height; y++)
            memcpy(snapshot + (z * (size_t)target->height + y) * row_bytes,
                   input + z * layer_stride + y * row_stride, row_bytes);
      }
      native_texture_unmap(ctx, from);
      from = NULL;
      input = snapshot;
      row_stride = row_bytes;
      layer_stride = row_bytes * target->height;
   }

   const uint32_t bits = depth ?
      ((blit->mask & PIPE_MASK_Z ? 0x00ffffffu : 0) |
       (blit->mask & PIPE_MASK_S ? 0xff000000u : 0)) : UINT32_MAX;
   unsigned usage = PIPE_MAP_WRITE | (bits == UINT32_MAX ? PIPE_MAP_DISCARD_RANGE : PIPE_MAP_READ);
   uint8_t *output = native_texture_map(ctx, dst, blit->dst.level, usage, target, &to);
   if (output) {
      const bool swap = color && src->format != dst->format;
      for (int z = 0; z < target->depth; z++) {
         for (int y = 0; y < target->height; y++) {
            unsigned sy = flip_y ? target->height - 1 - y : y;
            const uint32_t *src_row = (const void *)(input + z * layer_stride + sy * row_stride);
            uint32_t *dst_row = (void *)(output + z * (size_t)to->layer_stride + y * (size_t)to->stride);
            if (!flip_x && !swap && bits == UINT32_MAX) {
               memcpy(dst_row, src_row, row_bytes);
               continue;
            }
            for (int x = 0; x < target->width; x++) {
               uint32_t pixel = src_row[flip_x ? target->width - 1 - x : x];
               if (swap)
                  pixel = (pixel & 0xff00ff00u) | ((pixel & 0x00ff0000u) >> 16) | ((pixel & 0xffu) << 16);
               dst_row[x] = bits == UINT32_MAX ? pixel : (dst_row[x] & ~bits) | (pixel & bits);
            }
         }
      }
      native_texture_unmap(ctx, to);
   }
   if (from)
      native_texture_unmap(ctx, from);
   free(snapshot);
   return output != NULL;
}

static union pipe_color_union native_blit_sample_xy(enum pipe_format format, const uint8_t *src,
                                                      size_t stride, unsigned cpp,
                                                      unsigned x, unsigned y, unsigned next_x, unsigned next_y,
                                                      float fx, float fy)
{
   union pipe_color_union color = {0};
   const uint8_t *pixel = src + y * stride + x * cpp;
   util_format_unpack_rgba(format, &color, pixel, 1);
   if (fx || fy) {
      float right[4], below[4], diagonal[4];
      util_format_unpack_rgba(format, right, src + y * stride + next_x * cpp, 1);
      util_format_unpack_rgba(format, below, src + next_y * stride + x * cpp, 1);
      util_format_unpack_rgba(format, diagonal, src + next_y * stride + next_x * cpp, 1);
      for (unsigned c = 0; c < 4; c++) {
         float top = color.f[c] + fx * (right[c] - color.f[c]);
         float bottom = below[c] + fx * (diagonal[c] - below[c]);
         color.f[c] = top + fy * (bottom - top);
      }
   }
   return color;
}

static void native_blit_color_pixel(const struct pipe_blit_info *blit, uint8_t *dst,
                                    const uint8_t *src, const uint8_t *next_slice,
                                    size_t stride, unsigned cpp,
                                    unsigned x, unsigned y, unsigned next_x, unsigned next_y,
                                    float fx, float fy, float fz)
{
   union pipe_color_union color = native_blit_sample_xy(blit->src.format, src, stride, cpp,
                                                       x, y, next_x, next_y, fx, fy);
   if (fz) {
      union pipe_color_union next = native_blit_sample_xy(blit->src.format, next_slice, stride, cpp,
                                                         x, y, next_x, next_y, fx, fy);
      for (unsigned c = 0; c < 4; c++)
         color.f[c] += fz * (next.f[c] - color.f[c]);
   }
   if (blit->swizzle_enable) {
      union pipe_color_union sampled = color;
      bool integer = util_format_is_pure_integer(blit->src.format);
      for (unsigned c = 0; c < 4; c++) {
         unsigned swizzle = blit->swizzle[c];
         if (swizzle <= PIPE_SWIZZLE_W)
            color.ui[c] = sampled.ui[swizzle];
         else
            color.ui[c] = swizzle == PIPE_SWIZZLE_1 ? (integer ? 1 : fui(1.0f)) : 0;
      }
   }
   if (blit->mask != PIPE_MASK_RGBA) {
      union pipe_color_union previous;
      util_format_unpack_rgba(blit->dst.format, &previous, dst, 1);
      for (unsigned c = 0; c < 4; c++)
         if (!(blit->mask & (PIPE_MASK_R << c)))
            color.ui[c] = previous.ui[c];
   }
   util_format_pack_rgba(blit->dst.format, dst, &color, 1);
}

static void native_blit_zs_pixel(enum pipe_format dst_format, enum pipe_format src_format,
                                 uint8_t *dst, const uint8_t *src, unsigned mask)
{
   if (mask & PIPE_MASK_Z) {
      if (pvr_native_zs_float(dst_format) || pvr_native_zs_float(src_format)) {
         float depth;
         util_format_unpack_z_float(src_format, &depth, src, 1);
         util_format_pack_z_float(dst_format, dst, &depth, 1);
      } else {
         uint32_t depth;
         util_format_unpack_z_32unorm(src_format, &depth, src, 1);
         util_format_pack_z_32unorm(dst_format, dst, &depth, 1);
      }
   }
   if (mask & PIPE_MASK_S) {
      uint8_t stencil;
      util_format_unpack_s_8uint(src_format, &stencil, src, 1);
      util_format_pack_s_8uint(dst_format, dst, &stencil, 1);
   }
}

/* Handle conversions and resampling outside the native transfer fast path. */
static bool native_blit_mapped(struct pipe_context *ctx, const struct pipe_blit_info *blit)
{
   struct pipe_resource *src = blit->src.resource, *dst = blit->dst.resource;
   const struct pipe_box *source = &blit->src.box, *target = &blit->dst.box;
   if (!src || !dst || !native_owns_resource(ctx->screen, src) || !native_owns_resource(ctx->screen, dst) ||
       src->target == PIPE_BUFFER || dst->target == PIPE_BUFFER || src->nr_samples > 1 || dst->nr_samples > 1 ||
       blit->src.level > src->last_level || blit->dst.level > dst->last_level ||
       !source->width || !source->height || source->depth <= 0 || target->depth <= 0 ||
       target->width <= 0 || target->height <= 0 || blit->num_window_rectangles || blit->dst_sample ||
       blit->alpha_blend || !blit->mask)
      return false;

   bool color = !(blit->mask & ~PIPE_MASK_RGBA);
   bool linear = blit->filter == PIPE_TEX_FILTER_LINEAR;
   bool volume = src->target == PIPE_TEXTURE_3D && dst->target == PIPE_TEXTURE_3D;
   if (source->depth != target->depth && (!color || !volume))
      return false;
   enum pipe_format src_format = color ? blit->src.format : src->format;
   enum pipe_format dst_format = color ? blit->dst.format : dst->format;
   unsigned src_cpp = util_format_get_blocksize(src_format);
   unsigned dst_cpp = util_format_get_blocksize(dst_format);
   if (color) {
      if (util_format_is_depth_or_stencil(src_format) || util_format_is_depth_or_stencil(dst_format) ||
          util_format_is_compressed(src_format) || util_format_is_compressed(dst_format) ||
          util_format_is_pure_uint(src_format) != util_format_is_pure_uint(dst_format) ||
          util_format_is_pure_sint(src_format) != util_format_is_pure_sint(dst_format) ||
          (linear && util_format_is_pure_integer(src_format)) ||
          src_cpp != util_format_get_blocksize(src->format) || dst_cpp != util_format_get_blocksize(dst->format) ||
          !util_format_unpack_description(src_format)->unpack_rgba ||
          !util_format_unpack_description(dst_format)->unpack_rgba)
         return false;
   } else {
      const struct util_format_description *src_desc = util_format_description(src_format);
      const struct util_format_description *dst_desc = util_format_description(dst_format);
      if (linear || (blit->mask & ~(PIPE_MASK_Z | PIPE_MASK_S)) ||
          ((blit->mask & PIPE_MASK_Z) && (!util_format_has_depth(src_desc) || !util_format_has_depth(dst_desc))) ||
          ((blit->mask & PIPE_MASK_S) && (!util_format_has_stencil(src_desc) || !util_format_has_stencil(dst_desc))))
         return false;
   }

   int sw = u_minify(src->width0, blit->src.level), sh = u_minify(src->height0, blit->src.level);
   int dw = u_minify(dst->width0, blit->dst.level), dh = u_minify(dst->height0, blit->dst.level);
   int left = MAX2(target->x, 0), top = MAX2(target->y, 0);
   int right = MIN2((int64_t)target->x + target->width, dw);
   int bottom = MIN2((int64_t)target->y + target->height, dh);
   if (blit->scissor_enable) {
      left = MAX2(left, (int)blit->scissor.minx);
      top = MAX2(top, (int)blit->scissor.miny);
      right = MIN2(right, (int)blit->scissor.maxx);
      bottom = MIN2(bottom, (int)blit->scissor.maxy);
   }
   if (left >= right || top >= bottom)
      return true;

   int64_t sx_end = (int64_t)source->x + source->width;
   int64_t sy_end = (int64_t)source->y + source->height;
   int sx_min = CLAMP(MIN2(source->x, sx_end) - linear, 0, sw);
   int sy_min = CLAMP(MIN2(source->y, sy_end) - linear, 0, sh);
   int sx_max = CLAMP(MAX2(source->x, sx_end) + linear, 0, sw);
   int sy_max = CLAMP(MAX2(source->y, sy_end) + linear, 0, sh);
   if (sx_min >= sx_max || sy_min >= sy_max)
      return true;

   const struct pipe_box from_box = {
      .x = sx_min, .y = sy_min, .z = source->z,
      .width = sx_max - sx_min, .height = sy_max - sy_min, .depth = source->depth,
   };
   const struct pipe_box to_box = {
      .x = left, .y = top, .z = target->z,
      .width = right - left, .height = bottom - top, .depth = target->depth,
   };
   struct pipe_transfer *from, *to;
   const uint8_t *input = native_texture_map(ctx, src, blit->src.level, PIPE_MAP_READ, &from_box, &from);
   if (!input)
      return false;
   size_t stride = from->stride;
   size_t slice_stride = from->layer_stride;
   uint8_t *snapshot = NULL;
   if (((struct native_resource *)src)->bo.handle == ((struct native_resource *)dst)->bo.handle) {
      size_t row_bytes = from_box.width * src_cpp;
      size_t slice_bytes = row_bytes * from_box.height;
      snapshot = malloc(slice_bytes * from_box.depth);
      if (!snapshot) {
         native_texture_unmap(ctx, from);
         return false;
      }
      for (int z = 0; z < from_box.depth; z++)
         for (int y = 0; y < from_box.height; y++)
            memcpy(snapshot + z * slice_bytes + y * row_bytes, input + z * slice_stride + y * stride, row_bytes);
      native_texture_unmap(ctx, from);
      from = NULL;
      input = snapshot;
      stride = row_bytes;
      slice_stride = slice_bytes;
   }

   uint8_t *output = native_texture_map(ctx, dst, blit->dst.level, PIPE_MAP_READ_WRITE, &to_box, &to);
   if (output) {
      double dx = (double)source->width / target->width, dy = (double)source->height / target->height;
      double dz = (double)source->depth / target->depth;
      for (int z = 0; z < target->depth; z++) {
         double sz = (z + 0.5) * dz - (linear && volume ? 0.5 : 0.0);
         int iz = floor(sz);
         const uint8_t *slice = input + CLAMP(iz, 0, source->depth - 1) * slice_stride;
         const uint8_t *next_slice = input + CLAMP(iz + 1, 0, source->depth - 1) * slice_stride;
         float fz = linear && volume ? sz - iz : 0.0f;
         for (int y = top; y < bottom; y++) {
            double sy = source->y + (y - (double)target->y + 0.5) * dy;
            if (sy < 0 || sy >= sh)
               continue;
            sy -= linear ? 0.5 : 0.0;
            int iy = floor(sy);
            unsigned y0 = CLAMP(iy, sy_min, sy_max - 1) - sy_min;
            unsigned y1 = CLAMP(iy + 1, sy_min, sy_max - 1) - sy_min;
            uint8_t *row = output + z * to->layer_stride + (y - top) * to->stride;
            for (int x = left; x < right; x++) {
               double sx = source->x + (x - (double)target->x + 0.5) * dx;
               if (sx < 0 || sx >= sw)
                  continue;
               sx -= linear ? 0.5 : 0.0;
               int ix = floor(sx);
               unsigned x0 = CLAMP(ix, sx_min, sx_max - 1) - sx_min;
               unsigned x1 = CLAMP(ix + 1, sx_min, sx_max - 1) - sx_min;
               uint8_t *pixel = row + (x - left) * dst_cpp;
               const uint8_t *sample = slice + y0 * stride + x0 * src_cpp;
               if (!color) {
                  native_blit_zs_pixel(dst_format, src_format, pixel, sample, blit->mask);
               } else if (!linear && src_format == dst_format &&
                          blit->mask == PIPE_MASK_RGBA && !blit->swizzle_enable) {
                  memcpy(pixel, sample, src_cpp);
               } else {
                  native_blit_color_pixel(blit, pixel, slice, next_slice, stride, src_cpp, x0, y0, x1, y1,
                                           linear ? sx - ix : 0.0f, linear ? sy - iy : 0.0f, fz);
               }
            }
         }
      }
      native_texture_unmap(ctx, to);
   }
   if (from)
      native_texture_unmap(ctx, from);
   free(snapshot);
   return output != NULL;
}

static unsigned native_depth_twiddle_side(const struct native_resource *res, unsigned level)
{
   if (!res->depth_texture)
      return native_zs_side(&res->base);
   return util_next_power_of_two(MIN2(u_minify(res->base.width0, level),
                                      u_minify(res->base.height0, level)));
}

static bool native_blit_multisample_zs(struct pipe_context *ctx, const struct pipe_blit_info *blit)
{
   const struct pipe_resource *src = blit->src.resource, *dst = blit->dst.resource;
   const struct pipe_box *from = &blit->src.box, *to = &blit->dst.box;
   unsigned src_level = blit->src.level, dst_level = blit->dst.level;
   if (!src || !dst || (src->nr_samples <= 1 && dst->nr_samples <= 1) ||
       !native_owns_resource(ctx->screen, src) || !native_owns_resource(ctx->screen, dst) ||
       !util_format_is_depth_or_stencil(src->format) || !util_format_is_depth_or_stencil(dst->format) ||
       !blit->mask || (blit->mask & ~PIPE_MASK_ZS) ||
       src_level > src->last_level || dst_level > dst->last_level ||
       !from->width || !from->height || from->depth <= 0 ||
       to->width <= 0 || to->height <= 0 || to->depth != from->depth ||
       from->z < 0 || to->z < 0 || from->z + (int64_t)from->depth > src->array_size ||
       to->z + (int64_t)to->depth > dst->array_size ||
       blit->filter != PIPE_TEX_FILTER_NEAREST || blit->num_window_rectangles ||
       blit->alpha_blend || blit->swizzle_enable)
      return false;

   const struct util_format_description *src_desc = util_format_description(src->format);
   const struct util_format_description *dst_desc = util_format_description(dst->format);
   if (((blit->mask & PIPE_MASK_Z) &&
        (!util_format_has_depth(src_desc) || !util_format_has_depth(dst_desc))) ||
       ((blit->mask & PIPE_MASK_S) &&
        (!util_format_has_stencil(src_desc) || !util_format_has_stencil(dst_desc))))
      return false;

   unsigned src_samples = MAX2(src->nr_storage_samples, 1);
   unsigned dst_samples = MAX2(dst->nr_storage_samples, 1);
   if ((src_samples > 1 && dst_samples > 1 && src_samples != dst_samples) ||
       blit->dst_sample > dst_samples)
      return false;

   int sw = u_minify(src->width0, src_level), sh = u_minify(src->height0, src_level);
   int dw = u_minify(dst->width0, dst_level), dh = u_minify(dst->height0, dst_level);
   int left = MAX2(to->x, 0), top = MAX2(to->y, 0);
   int right = MIN2(to->x + (int64_t)to->width, dw);
   int bottom = MIN2(to->y + (int64_t)to->height, dh);
   if (blit->scissor_enable) {
      left = MAX2(left, (int)blit->scissor.minx);
      top = MAX2(top, (int)blit->scissor.miny);
      right = MIN2(right, (int)blit->scissor.maxx);
      bottom = MIN2(bottom, (int)blit->scissor.maxy);
   }
   if (left >= right || top >= bottom)
      return true;

   int64_t x_end = from->x + (int64_t)from->width;
   int64_t y_end = from->y + (int64_t)from->height;
   int x0 = CLAMP(MIN2(from->x, x_end), 0, sw);
   int x1 = CLAMP(MAX2(from->x, x_end), 0, sw);
   int y0 = CLAMP(MIN2(from->y, y_end), 0, sh);
   int y1 = CLAMP(MAX2(from->y, y_end), 0, sh);
   if (x0 >= x1 || y0 >= y1)
      return true;

   struct native_screen *screen = (struct native_screen *)ctx->screen;
   struct native_resource *source = (struct native_resource *)src;
   struct native_resource *target = (struct native_resource *)dst;
   unsigned src_cpp = util_format_get_blocksize(src->format);
   unsigned dst_cpp = util_format_get_blocksize(dst->format);
   unsigned src_stride = src_samples * src_cpp;
   unsigned dst_stride = dst_samples * dst_cpp;
   unsigned src_side = native_depth_twiddle_side(source, src_level);
   unsigned dst_side = native_depth_twiddle_side(target, dst_level);
   size_t row_bytes = (size_t)(x1 - x0) * src_stride;
   size_t layer_bytes = (y1 - y0) * row_bytes;
   bool alias = source->bo.handle == target->bo.handle;
   if (alias && layer_bytes > SIZE_MAX / from->depth)
      return false;
   uint8_t *snapshot = alias ? malloc(from->depth * layer_bytes) : NULL;
   if (alias && !snapshot)
      return false;

   mtx_lock(&screen->mutex);
   bool ready = source->bo.map && target->bo.map && native_finish_draws_locked(screen) &&
                native_make_depth_plain_locked(screen, source) && native_make_depth_plain_locked(screen, target) &&
                native_resolve_depth_range(screen, source, src_level, src_level,
                                           from->z, from->z + from->depth - 1) &&
                native_resolve_depth_range(screen, target, dst_level, dst_level,
                                           to->z, to->z + to->depth - 1);
   if (!ready)
      goto finish;

   /* Read all aliased source layers before changing any destination samples. */
   if (snapshot) {
      for (int z = 0; z < from->depth; z++) {
         const uint8_t *input = (const uint8_t *)source->bo.map +
            native_image_offset(source, src_level, from->z + z);
         uint8_t *copy = snapshot + z * layer_bytes;
         for (int y = y0; y < y1; y++)
            for (int x = x0; x < x1; x++)
               memcpy(copy + (y - y0) * row_bytes + (x - x0) * src_stride,
                      input + (size_t)native_twiddled_index(x, y, src_side) * src_stride,
                      src_stride);
      }
   }

   unsigned first_sample = blit->dst_sample ? blit->dst_sample - 1 : 0;
   unsigned end_sample = blit->dst_sample || blit->sample0_only ? first_sample + 1 : dst_samples;
   double dx = (double)from->width / to->width, dy = (double)from->height / to->height;
   for (int z = 0; z < to->depth; z++) {
      const uint8_t *input = (const uint8_t *)source->bo.map +
         native_image_offset(source, src_level, from->z + z);
      uint8_t *output = (uint8_t *)target->bo.map +
         native_image_offset(target, dst_level, to->z + z);
      for (int y = top; y < bottom; y++) {
         double sy = from->y + (y - (double)to->y + 0.5) * dy;
         if (sy < y0 || sy >= y1)
            continue;
         for (int x = left; x < right; x++) {
            double sx = from->x + (x - (double)to->x + 0.5) * dx;
            if (sx < x0 || sx >= x1)
               continue;
            const uint8_t *sample = snapshot ?
               snapshot + z * layer_bytes + ((int)sy - y0) * row_bytes + ((int)sx - x0) * src_stride :
               input + (size_t)native_twiddled_index(sx, sy, src_side) * src_stride;
            uint8_t *pixel = output + (size_t)native_twiddled_index(x, y, dst_side) * dst_stride;
            for (unsigned s = first_sample; s < end_sample; s++) {
               unsigned from_sample = !blit->sample0_only && src_samples == dst_samples ? s : 0;
               native_blit_zs_pixel(dst->format, src->format, pixel + s * dst_cpp,
                                    sample + from_sample * src_cpp, blit->mask);
            }
         }
      }
      native_copy_depth_shadow(target, dst_level, to->z + z, true);
      native_depth_slice(target, dst_level, to->z + z)->valid = true;
   }

finish:
   mtx_unlock(&screen->mutex);
   free(snapshot);
   return ready;
}

static bool native_render_condition_passes(const struct native_context *ctx)
{
   /* EndQuery waits for the final render before marking the counter ready.
    * A whole-query predicate is valid for the by-region modes as well. */
   const struct native_query *query = ctx->render_predicate;
   return !query || !query->complete ||
          (query->samples != 0) != ctx->render_predicate_inverted;
}

static void native_blit(struct pipe_context *ctx, const struct pipe_blit_info *blit)
{
   if (blit->render_condition_enable &&
       !native_render_condition_passes((struct native_context *)ctx))
      return;

   const struct pipe_resource *src = blit->src.resource, *dst = blit->dst.resource;
   /* A newly allocated multisample drawable inherits the single-sample
    * drawable contents. A pixel-rate copy replicates color to every sample. */
   bool expand = src && dst && src->nr_samples <= 1 &&
                 (dst->nr_samples == 2 || dst->nr_samples == 4) &&
                 src->format == dst->format && src->target == PIPE_TEXTURE_2D &&
                 dst->target == PIPE_TEXTURE_2D && !blit->src.level && !blit->dst.level &&
                 !blit->alpha_blend && !blit->scissor_enable && !blit->num_window_rectangles &&
                 !blit->swizzle_enable && !blit->dst_sample && blit->mask == PIPE_MASK_RGBA &&
                 (native_blit_rgba8(src->format) || src->format == PIPE_FORMAT_R8G8B8X8_UNORM ||
                  src->format == PIPE_FORMAT_B8G8R8X8_UNORM) &&
                 blit->src.format == src->format && blit->dst.format == dst->format &&
                 src->width0 == dst->width0 && src->height0 == dst->height0 &&
                 blit->filter == PIPE_TEX_FILTER_NEAREST &&
                 !blit->src.box.x && !blit->src.box.y && !blit->src.box.z &&
                 !blit->dst.box.x && !blit->dst.box.y && !blit->dst.box.z &&
                 blit->src.box.depth == 1 && blit->dst.box.depth == 1 &&
                 blit->src.box.width == src->width0 && blit->src.box.height == src->height0 &&
                 blit->dst.box.width == dst->width0 && blit->dst.box.height == dst->height0;
   if ((expand && native_copy_color(ctx, blit->dst.resource, blit->src.resource)) ||
       native_blit_multisample_zs(ctx, blit) || native_copy_blit(ctx, blit) ||
       native_blit_mapped(ctx, blit))
      return;
   struct native_screen *screen = (struct native_screen *)ctx->screen;
   mtx_lock(&screen->mutex);
   screen->lost = true;
   mtx_unlock(&screen->mutex);
   fprintf(stderr, "PowerVR native blit rejected: %s/%s %ux%u samples %u target %u layer %d -> "
           "%s/%s %ux%u samples %u target %u layer %d mask %x swizzle %u\n",
           util_format_short_name(src->format), util_format_short_name(blit->src.format),
           src->width0, src->height0, src->nr_samples, src->target, blit->src.box.z,
           util_format_short_name(dst->format), util_format_short_name(blit->dst.format),
           dst->width0, dst->height0, dst->nr_samples, dst->target, blit->dst.box.z, blit->mask,
           blit->swizzle_enable);
}

static uint32_t native_average_rgba8_quad(const uint32_t *pixel)
{
   const uint32_t even = 0x00ff00ffu;
   uint32_t rb = (pixel[0] & even) + (pixel[1] & even) +
                 (pixel[2] & even) + (pixel[3] & even);
   uint32_t ga = ((pixel[0] >> 8) & even) + ((pixel[1] >> 8) & even) +
                 ((pixel[2] >> 8) & even) + ((pixel[3] >> 8) & even);
   return (((rb + 0x00020002u) >> 2) & even) |
          (((ga + 0x00020002u) << 6) & ~even);
}

/* A 2x2 texel block is consecutive in Morton order. Dropping its two
 * low address bits gives the destination index. Walk complete tiles
 * in address order to keep source and destination accesses contiguous.
 */
static void native_mipmap_morton_rgba8(const uint32_t *src, uint32_t *dst,
                                      unsigned side, unsigned width, unsigned height)
{
   enum { tile = 8 };
   unsigned dst_width = width / 2, dst_height = height / 2;
   unsigned tiled_width = dst_width & ~(tile - 1), tiled_height = dst_height & ~(tile - 1);

   for (unsigned y = 0; y < tiled_height; y += tile) {
      for (unsigned x = 0; x < tiled_width; x += tile) {
         unsigned index = native_twiddled_index(x, y, side);
#if defined(__aarch64__) && defined(__ARM_NEON)
         for (unsigned i = index; i < index + tile * tile; i += 4) {
            uint32x4x4_t quad = vld4q_u32(src + i * 4);
            uint8x16_t a = vreinterpretq_u8_u32(quad.val[0]);
            uint8x16_t b = vreinterpretq_u8_u32(quad.val[1]);
            uint8x16_t c = vreinterpretq_u8_u32(quad.val[2]);
            uint8x16_t d = vreinterpretq_u8_u32(quad.val[3]);
            uint16x8_t low = vaddq_u16(vaddl_u8(vget_low_u8(a), vget_low_u8(b)),
                                      vaddl_u8(vget_low_u8(c), vget_low_u8(d)));
            uint16x8_t high = vaddq_u16(vaddl_high_u8(a, b), vaddl_high_u8(c, d));
            vst1q_u8((uint8_t *)(dst + i),
                     vcombine_u8(vrshrn_n_u16(low, 2), vrshrn_n_u16(high, 2)));
         }
#else
         for (unsigned i = index; i < index + tile * tile; i++)
            dst[i] = native_average_rgba8_quad(src + i * 4);
#endif
      }
   }
   for (unsigned y = 0; y < dst_height; y++) {
      unsigned first = y < tiled_height ? tiled_width : 0;
      for (unsigned x = first; x < dst_width; x++) {
         unsigned index = native_twiddled_index(x, y, side);
         dst[index] = native_average_rgba8_quad(src + index * 4);
      }
   }
}

/* Sample at each destination texel center, matching the linear blit
 * used by Gallium's mipmap fallback. Odd extents do not reduce to a box
 * filter: the source position advances by a fractional number of texels.
 */
static unsigned native_mipmap_coordinate(unsigned pixel, unsigned source, unsigned target)
{
   return ((uint64_t)(2 * pixel + 1) * source * 128 + target / 2) / target - 128;
}

static void native_filter_rgba8(uint8_t *dst, const uint8_t *tl, const uint8_t *tr,
                                const uint8_t *bl, const uint8_t *br, unsigned fx, unsigned fy)
{
   for (unsigned c = 0; c < 4; c++) {
      unsigned lo = tl[c] * (256 - fx) + tr[c] * fx;
      unsigned hi = bl[c] * (256 - fx) + br[c] * fx;
      dst[c] = (lo * (256 - fy) + hi * fy + 32768) >> 16;
   }
}

/* The last levels can be odd rectangles or one texel wide. Their sample
 * centers and Morton strides follow the same rules as the larger levels.
 */
static void native_mipmap_mapped_level(const struct pipe_resource *texture, unsigned level,
                                       uint8_t *range, size_t range_offset)
{
   unsigned w = u_minify(texture->width0, level - 1);
   unsigned h = u_minify(texture->height0, level - 1);
   unsigned src_side, dst_side;
   const uint8_t *src = range + (native_mip_layout(texture, level - 1, &src_side) - range_offset);
   uint8_t *dst = range + (native_mip_layout(texture, level, &dst_side) - range_offset);
   if (!((w | h) & 1)) {
      native_mipmap_morton_rgba8((const uint32_t *)src, (uint32_t *)dst, dst_side, w, h);
      return;
   }

   unsigned dw = u_minify(w, 1), dh = u_minify(h, 1);
   /* The X and Y bits of a rectangular Morton address are disjoint.
    * Reuse the same horizontal filter positions across all rows.
    */
   struct { unsigned left, right, dst, weight; } columns[32];
   for (unsigned first = 0; first < dw; first += ARRAY_SIZE(columns)) {
      unsigned count = MIN2(dw - first, ARRAY_SIZE(columns));
      for (unsigned i = 0; i < count; i++) {
         unsigned x = first + i;
         unsigned sx = native_mipmap_coordinate(x, w, dw);
         unsigned left = sx >> 8, right = MIN2(left + 1, w - 1);
         columns[i].left = native_twiddled_index(left, 0, src_side);
         columns[i].right = native_twiddled_index(right, 0, src_side);
         columns[i].dst = native_twiddled_index(x, 0, dst_side);
         columns[i].weight = sx & 255;
      }
      for (unsigned y = 0; y < dh; y++) {
         unsigned sy = native_mipmap_coordinate(y, h, dh);
         unsigned top = sy >> 8, bottom = MIN2(top + 1, h - 1);
         const uint8_t *row0 = src + 4 * native_twiddled_index(0, top, src_side);
         const uint8_t *row1 = src + 4 * native_twiddled_index(0, bottom, src_side);
         uint8_t *out = dst + 4 * native_twiddled_index(0, y, dst_side);
         for (unsigned i = 0; i < count; i++) {
            native_filter_rgba8(out + 4 * columns[i].dst,
                                row0 + 4 * columns[i].left, row0 + 4 * columns[i].right,
                                row1 + 4 * columns[i].left, row1 + 4 * columns[i].right,
                                columns[i].weight, sy & 255);
         }
      }
   }
}

/* Keep intermediate levels in cacheable CPU memory. Copying the whole
 * bounded span also preserves the padding in irregular twiddled layouts.
 */
static void native_mipmap_mapped_tail(struct native_screen *screen, struct native_resource *res,
                                      unsigned base, unsigned last, unsigned layer)
{
   const struct pipe_resource *texture = &res->base;
   uint8_t *image = (uint8_t *)res->bo.map + layer * res->image_layer_stride;
   size_t start = native_mip_layout(texture, base, NULL);
   size_t end = native_mip_layout(texture, last + 1, NULL);
   uint8_t *range = image + start;
   size_t dest = native_mip_layout(texture, base + 1, NULL);
   if (end - start <= sizeof(screen->mip_scratch)) {
      /* Full power-of-two levels have no Morton padding to preserve. */
      bool dense = util_is_power_of_two_nonzero(texture->width0) &&
                   util_is_power_of_two_nonzero(texture->height0);
      memcpy(screen->mip_scratch, range, (dense ? dest : end) - start);
      range = (uint8_t *)screen->mip_scratch;
   }
   for (unsigned level = base + 1; level <= last; level++)
      native_mipmap_mapped_level(texture, level, range, start);
   if (range == (uint8_t *)screen->mip_scratch)
      memcpy(image + dest, range + (dest - start), end - dest);
}

static bool native_generate_layer_mipmap(struct pipe_context *ctx, struct pipe_resource *texture,
                                         unsigned base, unsigned last, unsigned layer)
{
   bool depth = texture->format == PIPE_FORMAT_Z24X8_UNORM;
   for (unsigned level = base + 1; level <= last; level++) {
      unsigned width = u_minify(texture->width0, level - 1);
      unsigned height = u_minify(texture->height0, level - 1);
      unsigned dst_width = u_minify(width, 1), dst_height = u_minify(height, 1);
      struct native_resource *res = (struct native_resource *)texture;
      if (!depth && res->twiddled && res->bo.map && !res->compression_header &&
          !((width | height) & 1)) {
         struct native_screen *screen = (struct native_screen *)ctx->screen;
         mtx_lock(&screen->mutex);
         bool ready = native_finish_draws_locked(screen) && native_materialize_clear(screen, res);
         if (ready) {
            uint8_t *image = (uint8_t *)res->bo.map + layer * res->image_layer_stride;
            native_mipmap_mapped_level(texture, level, image, 0);
            native_record_alpha_mips(screen, res, level - 1, level, true);
            res->pristine_clear = false;
         }
         mtx_unlock(&screen->mutex);
         if (!ready)
            return false;
         continue;
      }
      const struct pipe_box source = {.z = layer, .width = width, .height = height, .depth = 1};
      const struct pipe_box target = {.z = layer, .width = dst_width, .height = dst_height, .depth = 1};
      struct pipe_transfer *from, *to;
      const uint8_t *input = native_texture_map(ctx, texture, level - 1, PIPE_MAP_READ, &source, &from);
      if (!input)
         return false;
      uint8_t *output = native_texture_map(ctx, texture, level, PIPE_MAP_WRITE | PIPE_MAP_DISCARD_RANGE, &target, &to);
      if (!output) {
         native_texture_unmap(ctx, from);
         return false;
      }
      for (unsigned y = 0; y < dst_height; y++) {
         unsigned y0 = y * height / dst_height, y1 = (y + 1) * height / dst_height;
         unsigned sy = native_mipmap_coordinate(y, height, dst_height);
         const uint8_t *top = input + (sy >> 8) * from->stride;
         const uint8_t *bottom = input + MIN2((sy >> 8) + 1, height - 1) * from->stride;
         unsigned fy = sy & 255;

         for (unsigned x = 0; x < dst_width; x++) {
            unsigned x0 = x * width / dst_width, x1 = (x + 1) * width / dst_width;
            if (depth) {
               unsigned count = (x1 - x0) * (y1 - y0);
               uint32_t sum = 0;
               for (unsigned iy = y0; iy < y1; iy++) {
                  const uint32_t *row = (const uint32_t *)(input + iy * from->stride);
                  for (unsigned ix = x0; ix < x1; ix++)
                     sum += row[ix] & 0xffffff;
               }
               uint32_t *row = (uint32_t *)(output + y * to->stride);
               row[x] = (sum + count / 2) / count;
               continue;
            }
            unsigned sx = native_mipmap_coordinate(x, width, dst_width);
            unsigned left = (sx >> 8) * 4, right = MIN2((sx >> 8) + 1, width - 1) * 4;
            unsigned fx = sx & 255;
            uint8_t *texel = output + y * to->stride + x * 4;
            native_filter_rgba8(texel, top + left, top + right, bottom + left, bottom + right, fx, fy);
         }
      }
      native_texture_unmap(ctx, to);
      native_texture_unmap(ctx, from);
   }
   return true;
}

static bool native_can_generate_mipmap(struct pipe_screen *screen,
                                       const struct pipe_resource *texture,
                                       enum pipe_format format, unsigned base, unsigned last,
                                       unsigned first_layer, unsigned last_layer)
{
   return native_owns_resource(screen, texture) &&
          (texture->target == PIPE_TEXTURE_1D || texture->target == PIPE_TEXTURE_2D ||
           texture->target == PIPE_TEXTURE_CUBE || native_texture_is_array(texture->target)) &&
          texture->format == format && (native_blit_rgba8(format) ||
             format == PIPE_FORMAT_Z24X8_UNORM || format == PIPE_FORMAT_Z24_UNORM_S8_UINT) &&
          first_layer <= last_layer && last_layer < texture->array_size &&
          base < last && last <= texture->last_level;
}

static bool native_generate_mipmap(struct pipe_context *ctx, struct pipe_resource *texture,
                                   enum pipe_format format, unsigned base, unsigned last,
                                   unsigned first_layer, unsigned last_layer)
{
   if (!native_can_generate_mipmap(ctx->screen, texture, format, base, last,
                                   first_layer, last_layer))
      return false;
   struct native_resource *res = (struct native_resource *)texture;
   if (texture->target == PIPE_TEXTURE_2D && (texture->bind & PIPE_BIND_RENDER_TARGET) &&
       texture->format != PIPE_FORMAT_Z24X8_UNORM && res->twiddled) {
      unsigned gpu_last = base;
      unsigned transfer_last = last;
      /* A transfer descriptor costs more than the final few RGBA8 quads.
       * Materialize small private mip levels under one synchronization.
       */
      bool mapped_private = (res->bo.map || res->compression_header) && native_blit_rgba8(format) &&
         !(texture->bind & (PIPE_BIND_SHARED | PIPE_BIND_SCANOUT | PIPE_BIND_SHADER_IMAGE)) &&
         !(texture->flags & (PIPE_RESOURCE_FLAG_MAP_PERSISTENT | PIPE_RESOURCE_FLAG_MAP_COHERENT));
#ifdef HAVE_POWERVR
      mapped_private = mapped_private && !res->shared && !res->scanout;
#endif
      struct native_screen *screen = (struct native_screen *)ctx->screen;
      size_t tail_end = mapped_private ? native_mip_layout(texture, last + 1, NULL) : 0;
      while (mapped_private && transfer_last > base) {
         unsigned w = u_minify(texture->width0, transfer_last - 1);
         unsigned h = u_minify(texture->height0, transfer_last - 1);
         if (MAX2(w, h) > 32) {
            /* Keep hardware rounding for exact 2x2 reductions above the
             * small-tail cutoff. Batch bounded fractional reductions.
             */
            if (!((w | h) & 1))
               break;
            size_t start = native_mip_layout(texture, transfer_last - 1, NULL);
            if (tail_end - start > sizeof(screen->mip_scratch))
               break;
         }
         transfer_last--;
      }
      for (unsigned level = base + 1; level <= transfer_last; level++) {
         if (native_image_offset(res, level, 0) & 63)
            break;
         gpu_last = level;
      }
      /* Keep the small mapped reduction's byte results, while letting the
       * CPU build the consuming draw before the transfer queue finishes. */
      if (mapped_private && !res->texture_maps && gpu_last > base &&
          gpu_last == transfer_last && transfer_last < last) {
         mtx_lock(&screen->mutex);
         int transfer = native_transfer_mips_locked(screen, res, base, last, transfer_last);
         if (transfer != -ENOTSUP) {
            if (transfer)
               screen->lost = true;
            bool bounded = !transfer && !base && res->mip_base_revision == res->revision;
            native_record_alpha_mips(screen, res, base, last, !transfer);
            if (bounded) {
               res->mip_base_revision = res->mip_chain_revision = res->revision;
               res->mip_chain_box = res->mip_base_box;
               res->mip_chain_clear = res->clear_color[0];
               res->mip_chain_last = last;
               res->mip_chain_fixed_from = transfer_last;
            }
            res->pristine_clear = false;
         }
         mtx_unlock(&screen->mutex);
         if (transfer != -ENOTSUP)
            return !transfer;
      }
      if (gpu_last > base) {
         if (!native_blit_mipmap(ctx, res, base, gpu_last))
            return false;
         if (gpu_last == last)
            return true;
         base = gpu_last;
      }
      if (base == transfer_last && base < last) {
         if (res->compression_header && !native_compute_decompress(ctx, res))
            return false;
         mtx_lock(&screen->mutex);
         bool ready = native_finish_draws_locked(screen) && native_materialize_clear(screen, res);
         if (ready) {
            native_mipmap_mapped_tail(screen, res, base, last, first_layer);
            native_record_alpha_mips(screen, res, base, last, true);
            res->pristine_clear = false;
         }
         mtx_unlock(&screen->mutex);
         return ready;
      }
   }
   for (unsigned layer = first_layer; layer <= last_layer; layer++) {
      if (!native_generate_layer_mipmap(ctx, texture, base, last, layer))
         return false;
   }
   return true;
}

static bool native_color_attachment_supported(struct pipe_screen *screen,
                                               const struct pipe_framebuffer_state *fb,
                                               const struct pipe_surface *surface)
{
   const struct pipe_resource *color = surface->texture;
   return color && native_owns_resource(screen, color) &&
          (color->bind & PIPE_BIND_RENDER_TARGET) &&
          pvr_native_render_format_supported(surface->format) &&
          (surface->format == color->format || surface->format == util_format_linear(color->format)) &&
          surface->level <= color->last_level &&
          surface->first_layer <= surface->last_layer &&
          surface->last_layer < util_num_layers(color, surface->level) &&
          (!surface->nr_samples || surface->nr_samples == color->nr_samples) && fb->width <= u_minify(color->width0, surface->level) &&
          fb->height <= u_minify(color->height0, surface->level);
}

static void native_set_framebuffer(struct pipe_context *base, const struct pipe_framebuffer_state *fb)
{
   ((struct native_context *)base)->draw_generation++;
   struct native_context *ctx = (struct native_context *)base;
   struct pipe_resource *colors[PVR_NATIVE_COLOR_ATTACHMENTS] = {0};
   struct native_color_slice slices[PVR_NATIVE_COLOR_ATTACHMENTS] = {{0}};
   const struct pipe_surface *zs = &fb->zsbuf;
   struct pipe_resource *depth = zs->texture;
   bool supported_depth = !depth || (native_owns_resource(base->screen, depth) &&
      util_format_is_depth_or_stencil(depth->format) &&
      (depth->bind & PIPE_BIND_DEPTH_STENCIL) && zs->format == depth->format &&
      zs->level <= depth->last_level && zs->first_layer <= zs->last_layer &&
      zs->last_layer < util_num_layers(depth, zs->level) &&
      (!zs->nr_samples || zs->nr_samples == depth->nr_samples) &&
      fb->width <= u_minify(depth->width0, zs->level) && fb->height <= u_minify(depth->height0, zs->level));
   /* The DRI frontend supplies a separate single-sample drawable here and
    * explicitly resolves into it when flushing or swapping. Render into the
    * multisample attachments as usual.
    */
   bool supported = supported_depth && fb->width && fb->height && !fb->viewmask &&
                    !fb->pls_enabled && fb->layers <= PVR_NATIVE_TEXTURE_ARRAY_LAYERS &&
                    fb->samples <= 4 &&
                    fb->nr_cbufs <= ARRAY_SIZE(colors);
   unsigned depth_layers = depth && supported_depth ? zs->last_layer - zs->first_layer + 1 : 0;
   unsigned layers = depth_layers;
   bool have_color = false;
   for (unsigned i = 0; supported && i < fb->nr_cbufs; i++) {
      const struct pipe_surface *surface = &fb->cbufs[i];
      if (!surface->texture)
         continue;
      supported = native_color_attachment_supported(base->screen, fb, surface);
      if (!supported)
         break;
      colors[i] = surface->texture;
      unsigned color_layers = surface->last_layer - surface->first_layer + 1;
      slices[i] = (struct native_color_slice){.level = surface->level, .layer = surface->first_layer,
                                             .layers = color_layers, .format = surface->format};
      layers = layers ? MIN2(layers, color_layers) : color_layers;
      have_color = true;
   }
   if (supported && !have_color) {
      /* The EOT task skips this color store. The raster extent is the
       * framebuffer size, and the scratch surface supplies its sample count. */
      unsigned samples = MAX2(depth ? depth->nr_samples : fb->samples, 1);
      if (!ctx->depth_only_color || ctx->depth_only_color->nr_samples != samples) {
         struct pipe_resource templ = {
            .target = PIPE_TEXTURE_2D, .format = PIPE_FORMAT_R8G8B8A8_UNORM,
            .width0 = 1, .height0 = 1, .depth0 = 1, .array_size = 1,
            .bind = PIPE_BIND_RENDER_TARGET,
            .nr_samples = samples, .nr_storage_samples = samples,
         };
         pipe_resource_reference(&ctx->depth_only_color, NULL);
         ctx->depth_only_color = native_resource_create(base->screen, &templ);
      }
      colors[0] = ctx->depth_only_color;
      layers = layers ? layers : MAX2(fb->layers, 1);
      supported = colors[0] != NULL;
   }
   if (!supported) {
      memset(colors, 0, sizeof(colors));
      memset(slices, 0, sizeof(slices));
      depth = NULL;
      layers = depth_layers = 0;
   }
   unsigned depth_level = depth ? zs->level : 0;
   unsigned depth_layer = depth ? zs->first_layer : 0;
   bool changed = depth != ctx->depth || depth_level != ctx->depth_level || depth_layer != ctx->depth_layer ||
                  depth_layers != ctx->depth_layers || layers != ctx->framebuffer_layers ||
                  fb->width != ctx->framebuffer_width || fb->height != ctx->framebuffer_height;
   for (unsigned i = 0; i < ARRAY_SIZE(colors); i++) {
      changed |= colors[i] != ctx->color[i] || slices[i].level != ctx->color_slice[i].level ||
                 slices[i].layer != ctx->color_slice[i].layer || slices[i].layers != ctx->color_slice[i].layers ||
                 slices[i].format != ctx->color_slice[i].format;
   }
   if (changed) {
      struct native_screen *screen = (struct native_screen *)base->screen;
      const unsigned external = PIPE_BIND_SHARED | PIPE_BIND_SCANOUT | PIPE_BIND_DISPLAY_TARGET;
      mtx_lock(&screen->mutex);
      if (native_submit_draws_locked(screen)) {
         for (unsigned i = 0; i < ARRAY_SIZE(ctx->color); i++) {
            struct pipe_resource *color = ctx->color[i];
            if (!color || !(color->bind & external))
               continue;
            struct native_resource *target = (struct native_resource *)color;
#ifdef HAVE_POWERVR
            /* Explicit-flush exports are synchronized by flush_resource before
             * external access. Keep the clear deferred across a framebuffer bind.
             */
            if ((!target->shared && !target->scanout) ||
                (target->shared && target->shared->explicit_flush_exported &&
                 !target->shared->implicit_flush_required))
               continue;
#endif
            native_materialize_clear(screen, target);
         }
      }
      mtx_unlock(&screen->mutex);
   }
   for (unsigned i = 0; i < ARRAY_SIZE(colors); i++)
      pipe_resource_reference(&ctx->color[i], colors[i]);
   memcpy(ctx->color_slice, slices, sizeof(slices));
   ctx->depth_level = depth_level;
   ctx->depth_layer = depth_layer;
   ctx->depth_layers = depth_layers;
   ctx->framebuffer_layers = layers;
   ctx->framebuffer_width = fb->width;
   ctx->framebuffer_height = fb->height;
   pipe_resource_reference(&ctx->depth, depth);
}

static int native_clear_locked(struct native_screen *screen, struct native_resource *color,
                               struct native_color_slice slice, const uint32_t *rgba,
                               unsigned clear_width, unsigned clear_height)
{
   _Alignas(8) uint32_t stream[PVR_NATIVE_TRANSFER_WORDS];
   uint32_t *eot_data = (uint32_t *)((uint8_t *)screen->pds.map + data_offset);
   size_t offset = native_image_offset(color, slice.level, slice.layer);
   struct pvr_native_color_surface surface = native_color_surface(color, slice);
   /* An R8 mip chain can end with a single byte at a non-dword offset. */
   if (surface.address & 3) {
      if (surface.format != PIPE_FORMAT_R8_UNORM || surface.width != 1 || surface.height != 1 || !color->bo.map)
         return -EINVAL;
      ((uint8_t *)color->bo.map)[offset] = rgba[0];
      return 0;
   }
   if (!pvr_native_encode_clear(stream, eot_data, &surface, rgba, 0, 0, clear_width, clear_height,
                                program_offset + data_offset, program_offset, program_offset))
      return -EINVAL;

   struct drm_pvr_sync_op signal = { .handle = screen->sync, .flags = DRM_PVR_SYNC_OP_FLAG_SIGNAL };
   struct drm_pvr_job job = {
      .type = DRM_PVR_JOB_TYPE_TRANSFER_FRAG, .context_handle = screen->transfer,
      .flags = DRM_PVR_SUBMIT_JOB_TRANSFER_CMD_SINGLE_CORE,
      .cmd_stream_len = sizeof(stream), .cmd_stream = (uintptr_t)stream,
      .sync_ops = DRM_PVR_OBJ_ARRAY(1, &signal),
   };
   return native_submit_transfer_locked(screen, &job);
}

static bool native_materialize_clear(struct native_screen *screen, struct native_resource *target)
{
   if (!target)
      return true;
   struct native_color_snapshot *snapshot = &screen->snapshot;
   if (snapshot->active && snapshot->owner == target) {
      struct native_resource backing = *target;
      backing.bo = snapshot->bo;
      backing.compression_header = snapshot->compression_header;
      if (backing.compression_header) {
         backing.twiddled = true;
         backing.stride = 0;
      }
      backing.pending_clear = backing.pristine_clear = false;
      const struct pipe_box box = {
         .width = target->base.width0, .height = target->base.height0, .depth = 1,
      };
      snapshot->active = false;
      if (native_transfer_copy_locked(screen, target, &backing, &box, &box, &box,
                                      false, false, false, backing.base.format,
                                      target->base.format, NULL)) {
         snapshot->active = true;
         return false;
      }
      snapshot->dirty = (struct pipe_scissor_state){0};
      snapshot->regions = (struct native_damage_regions){0};
      snapshot->storage_revision = target->revision;
      return native_finish_draws_locked(screen);
   }
   if (!target->pending_clear)
      return true;
   if (!native_finish_draws_locked(screen))
      return false;
   if (!target->pending_clear)
      return true;
   if (target->base.nr_samples > 1) {
      unsigned cpp = util_format_get_blocksize(target->base.format);
      if (!native_finish_draws_locked(screen) || !target->bo.map || !cpp || cpp > sizeof(target->clear_color))
         return false;
      uint32_t value[PVR_NATIVE_COLOR_OUTPUT_DWORDS];
      memcpy(value, target->clear_color, sizeof(value));
      if (target->base.format == PIPE_FORMAT_B8G8R8A8_UNORM)
         value[0] = (value[0] & UINT32_C(0xff00ff00)) |
                    ((value[0] & UINT32_C(0x000000ff)) << 16) |
                    ((value[0] & UINT32_C(0x00ff0000)) >> 16);
      uint8_t *pixels = target->bo.map;
      for (size_t offset = 0; offset + cpp <= target->bo.size; offset += cpp)
         memcpy(pixels + offset, value, cpp);
      target->pending_clear = target->pristine_clear = false;
      return true;
   }
   if (snapshot->owner == target)
      snapshot->storage_revision = 0;
   if (target->snapshot_copy)
      target->snapshot_copy->storage_revision = 0;
   screen->lost = native_clear_locked(screen, target, (struct native_color_slice){0},
                                     target->clear_color, target->base.width0, target->base.height0) != 0;
   target->pending_clear = false;
   if (target->base.last_level)
      target->pristine_clear = false;
   return !screen->lost;
}

struct pipe_fence_handle {
   struct pipe_reference reference;
   int fd;
   const struct native_screen *producer;
};

static struct pipe_fence_handle completed_fence = { .fd = -1 };

static void native_fence_reference(struct pipe_screen *base, struct pipe_fence_handle **dst,
                                    struct pipe_fence_handle *src)
{
   struct pipe_fence_handle *old = *dst;
   if (pipe_reference(old && old != &completed_fence ? &old->reference : NULL,
                      src && src != &completed_fence ? &src->reference : NULL)) {
      close(old->fd);
      free(old);
   }
   *dst = src;
}

#ifdef HAVE_POWERVR
static int native_fence_get_fd(struct pipe_screen *base, struct pipe_fence_handle *fence)
{
   if (!fence)
      return -1;
   if (fence == &completed_fence) {
      struct native_screen *screen = (struct native_screen *)base;
      return native_export_sync_file(screen, screen->signaled_sync);
   }
   return fcntl(fence->fd, F_DUPFD_CLOEXEC, 0);
}

static void native_create_fence_fd(struct pipe_context *base, struct pipe_fence_handle **out,
                                  int fd, enum pipe_fd_type type)
{
   if (!out)
      return;
   native_fence_reference(base->screen, out, NULL);
   if (type != PIPE_FD_TYPE_NATIVE_SYNC ||
       pvr_native_ioctl(fd, SYNC_IOC_FILE_INFO, &(struct sync_file_info){0}))
      return;

   struct pipe_fence_handle *fence = malloc(sizeof(*fence));
   if (!fence)
      return;
   fence->fd = fcntl(fd, F_DUPFD_CLOEXEC, 0);
   if (fence->fd < 0) {
      free(fence);
      return;
   }
   fence->producer = NULL;
   pipe_reference_init(&fence->reference, 1);
   *out = fence;
}
#endif

static bool native_fence_finish(struct pipe_screen *base, struct pipe_context *ctx,
                                 struct pipe_fence_handle *fence, uint64_t timeout)
{
   if (!fence || fence == &completed_fence)
      return true;

   struct pollfd poll_fd = { .fd = fence->fd, .events = POLLIN };
   int64_t deadline = os_time_get_absolute_timeout(timeout);
   int ret;
   do {
      int64_t remaining = deadline == OS_TIMEOUT_INFINITE ? 0 : MAX2(deadline - os_time_get_nano(), 0);
      struct timespec ts = { .tv_sec = remaining / 1000000000, .tv_nsec = remaining % 1000000000 };
      ret = ppoll(&poll_fd, 1, deadline == OS_TIMEOUT_INFINITE ? NULL : &ts, NULL);
   } while (ret < 0 && errno == EINTR);
   return ret == 1 && (poll_fd.revents & POLLIN) && !(poll_fd.revents & (POLLERR | POLLNVAL));
}

static void native_fence_server_sync(struct pipe_context *base, struct pipe_fence_handle *fence,
                                      uint64_t value)
{
   if (!fence || fence == &completed_fence)
      return;

   struct native_screen *screen = (struct native_screen *)base->screen;
   if (fence->producer == screen) {
      /* Locally created fences snapshot submitted work in this screen's
       * ordered chain. Flush the preceding batch at the wait boundary and
       * prevent later geometry from bypassing the fragment dependency.
       * Copies and timestamp jobs already consume the full tail. */
      mtx_lock(&screen->mutex);
      bool ordered = native_submit_draws_locked(screen);
      if (ordered)
         screen->order_next_render_after_tail = native_render_tail_sync(screen) != 0;
      mtx_unlock(&screen->mutex);
      if (ordered)
         return;
   }

   if (!native_fence_finish(base->screen, base, fence, OS_TIMEOUT_INFINITE)) {
      mtx_lock(&screen->mutex);
      screen->lost = true;
      mtx_unlock(&screen->mutex);
   }
}

static bool native_single_color(const struct native_context *ctx, unsigned bind)
{
   if (!ctx->color[0] || !(ctx->color[0]->bind & bind))
      return false;

   for (unsigned i = 1; i < ARRAY_SIZE(ctx->color); i++)
      if (ctx->color[i])
         return false;
   return true;
}

/* The GL fence carries a snapshot of the completion fence for this render.
 * Keep general flushes synchronous until all exported resources have their
 * GPU write fences published to consumers.
 */
static struct pipe_fence_handle *
native_flush_scanout_fence(struct native_screen *screen, struct native_context *ctx)
{
   struct native_render_batch *batch = &screen->render.batch;
   struct native_resource *color = (struct native_resource *)ctx->color[0];
   if (!batch->count || batch->ctx != ctx || batch->colors[0] != color || color->pending_clear)
      return NULL;

   struct pipe_fence_handle *fence = malloc(sizeof(*fence));
   if (!fence)
      return NULL;
   uint32_t tail = native_submit_draws_locked(screen) ? native_render_tail_sync(screen) : 0;
   if (!tail || (fence->fd = native_export_sync_file(screen, tail)) < 0) {
      free(fence);
      return NULL;
   }

   fence->producer = screen;
   pipe_reference_init(&fence->reference, 1);
   return fence;
}

#ifdef HAVE_POWERVR
static bool
native_publish_present_write(struct native_screen *screen, struct native_resource *target, int fence_fd)
{
   if (!target->shared)
      return false;

   int dma_fd = target->shared->dma_fd;
   if (dma_fd < 0) {
      struct drm_prime_handle prime = {
         .handle = target->bo.handle, .flags = DRM_CLOEXEC | DRM_RDWR,
      };
      if (pvr_native_ioctl(screen->fd, DRM_IOCTL_PRIME_HANDLE_TO_FD, &prime))
         return false;
      dma_fd = target->shared->dma_fd = prime.fd;
   }

   struct dma_buf_import_sync_file import = {.flags = DMA_BUF_SYNC_WRITE, .fd = fence_fd};
   return !pvr_native_ioctl(dma_fd, DMA_BUF_IOCTL_IMPORT_SYNC_FILE, &import);
}
#endif

static bool
native_flush_resource_for_present(struct pipe_context *base, struct pipe_resource *resource,
                                  bool implicit_sync, int *out_fd)
{
   struct native_context *ctx = (struct native_context *)base;
   struct native_screen *screen = (struct native_screen *)base->screen;
   unsigned bind = PIPE_BIND_SCANOUT | (implicit_sync ? PIPE_BIND_SHARED : 0);
   if (ctx->color[0] != resource || !native_single_color(ctx, bind) ||
       !native_owns_resource(base->screen, resource))
      return false;

   struct native_resource *target = (struct native_resource *)resource;
   int fd = -1;
   mtx_lock(&screen->mutex);
   bool ready = native_submit_draws_locked(screen) && !target->pending_clear;
#ifdef HAVE_POWERVR
   bool publish = implicit_sync && target->shared;
   /* The submission has already published this fence for the buffer.
    * Every later write gives the buffer a new revision. Keep publishing
    * the whole chain when a copy or a timestamp follows the render. */
   if (publish && !screen->copy_is_tail && !screen->timestamp_tail &&
       screen->published_color_revision &&
       screen->published_color_revision == target->revision)
      publish = false;
   if (ready && publish && !out_fd &&
       native_publish_syncobj(screen, target->shared->dma_fd, native_render_tail_sync(screen),
                              DMA_BUF_SYNC_WRITE))
      publish = false;
#else
   bool publish = false;
   ready &= !implicit_sync;
#endif
   if (ready && (out_fd || publish)) {
      uint32_t tail = native_render_tail_sync(screen);
      if (tail)
         fd = native_export_sync_file(screen, tail);
      ready = fd >= 0;
   }
#ifdef HAVE_POWERVR
   if (ready && publish)
      ready = native_publish_present_write(screen, target, fd);
#endif
   if (ready && out_fd)
      *out_fd = fd;
   else if (fd >= 0)
      close(fd);
   ctx->present_flushed = ready;
   mtx_unlock(&screen->mutex);
   return ready;
}

static void native_flush(struct pipe_context *base, struct pipe_fence_handle **fence, unsigned flags)
{
   struct native_context *ctx = (struct native_context *)base;
   if (ctx->present_flushed) {
      ctx->present_flushed = false;
      if ((flags & PIPE_FLUSH_END_OF_FRAME) && !fence)
         return;
   }
   struct native_screen *screen = (struct native_screen *)base->screen;
   mtx_lock(&screen->mutex);
#ifdef HAVE_POWERVR
   if (fence && !(flags & ~(PIPE_FLUSH_DEFERRED | PIPE_FLUSH_FENCE_FD)) &&
       native_submit_draws_locked(screen)) {
      /* A fence may cover clears that have not been materialized yet. */
      bool needs_clear = false;
      for (unsigned i = 0; i < ARRAY_SIZE(ctx->color); i++) {
         const struct native_resource *color = (const struct native_resource *)ctx->color[i];
         needs_clear |= color && color->pending_clear;
      }
      if (!needs_clear) {
         uint32_t tail = native_render_tail_sync(screen);
         struct pipe_fence_handle *pending = tail ? malloc(sizeof(*pending)) : &completed_fence;
         if (tail && pending) {
            pending->fd = native_export_sync_file(screen, tail);
            if (pending->fd < 0) {
               free(pending);
               pending = NULL;
            } else {
               pending->producer = screen;
               pipe_reference_init(&pending->reference, 1);
            }
         }
         if (pending) {
            mtx_unlock(&screen->mutex);
            native_fence_reference(base->screen, fence, NULL);
            *fence = pending;
            return;
         }
      }
   }
#endif
   if (fence && !(flags & ~PIPE_FLUSH_DEFERRED) && native_single_color(ctx, PIPE_BIND_SCANOUT)) {
      struct pipe_fence_handle *pending = native_flush_scanout_fence(screen, ctx);
      if (pending) {
         mtx_unlock(&screen->mutex);
         native_fence_reference(base->screen, fence, NULL);
         *fence = pending;
         return;
      }
   }
#ifdef HAVE_POWERVR
   if (!fence && !(flags & ~PIPE_FLUSH_ASYNC) && native_submit_draws_locked(screen) &&
       !screen->unpublished_writes) {
      bool needs_clear = false;
      for (unsigned i = 0; i < ARRAY_SIZE(ctx->color); i++) {
         const struct native_resource *color = (const struct native_resource *)ctx->color[i];
         needs_clear |= color && color->pending_clear;
      }
      if (!needs_clear) {
         /* Screen-local jobs share an ordered chain. Exported attachments
          * either published their write fence or require the drain below. */
         mtx_unlock(&screen->mutex);
         return;
      }
   }
#endif
   bool complete = native_finish_draws_locked(screen);
   for (unsigned i = 0; complete && i < ARRAY_SIZE(ctx->color); i++)
      complete = native_materialize_clear(screen, (struct native_resource *)ctx->color[i]);
   mtx_unlock(&screen->mutex);
   if (fence)
      native_fence_reference(base->screen, fence, complete ? &completed_fence : NULL);
}

static void native_flush_resource(struct pipe_context *base, struct pipe_resource *resource)
{
   struct native_screen *screen = (struct native_screen *)base->screen;
   if (resource && native_owns_resource(base->screen, resource)) {
      mtx_lock(&screen->mutex);
      struct native_resource *res = (struct native_resource *)resource;
      if (native_finish_draws_locked(screen)) {
         if (util_format_is_depth_or_stencil(resource->format))
            native_resolve_depth_range(screen, res, 0, resource->last_level, 0, resource->array_size - 1);
         else
            native_materialize_clear(screen, res);
      }
      mtx_unlock(&screen->mutex);
   }
}

static void native_render_fini(struct native_screen *screen)
{
   struct native_render *render = &screen->render;
   if (!render->va)
      return;
   int fd = screen->fd;
   uint32_t vm = screen->vm;
   for (unsigned i = 0; i < ARRAY_SIZE(render->contexts); ++i)
      pvr_native_render_context_destroy(fd, vm, &render->contexts[i]);
   for (unsigned i = 0; i < ARRAY_SIZE(render->targets); i++)
      pvr_native_rt_destroy(fd, vm, &render->targets[i].rt);
   pvr_native_rt_destroy(fd, vm, &render->overlap_target.rt);
   pvr_native_free_list_destroy(fd, vm, &render->global);
   for (unsigned i = 0; i < ARRAY_SIZE(render->slots); i++) {
      const struct native_render_slot *slot = &render->slots[i];
      if (slot->geometry_sync)
         pvr_native_ioctl(fd, DRM_IOCTL_SYNCOBJ_DESTROY,
                          &(struct drm_syncobj_destroy){.handle = slot->geometry_sync});
      if (slot->fragment_sync)
         pvr_native_ioctl(fd, DRM_IOCTL_SYNCOBJ_DESTROY,
                          &(struct drm_syncobj_destroy){.handle = slot->fragment_sync});
   }
   pvr_native_bo_destroy(fd, vm, &render->large_usc);
   pvr_native_bo_destroy(fd, vm, &render->usc);
   for (unsigned i = 0; i < ARRAY_SIZE(render->color_load); i++) {
      for (unsigned f = 0; f < PIPE_FORMAT_COUNT; f++) {
         ralloc_free(render->color_load[i][f]);
         ralloc_free(render->ms_color_load[i][f]);
      }
   }
   ralloc_free(render->mrt_load);
   for (unsigned i = 0; i < ARRAY_SIZE(render->mrt_eot); i++)
      for (unsigned j = 0; j < ARRAY_SIZE(render->mrt_eot[i]); j++)
         ralloc_free(render->mrt_eot[i][j].shader);
   if (render->tiles.handle) {
      uint64_t address = render->tiles.address;
      size_t size = render->tiles.size;
      pvr_native_bo_destroy(fd, vm, &render->tiles);
      util_vma_heap_free(&screen->general, address, size);
   }
   pvr_native_bo_destroy(fd, vm, &render->pds);
   pvr_native_bo_destroy(fd, vm, &render->border);
   pvr_native_bo_destroy(fd, vm, &render->commands);
   pvr_native_render_static_destroy(fd, vm, &render->static_bo);
   util_vma_heap_free(&screen->general, render->va, render_va_size);
   *render = (struct native_render){0};
}

static bool native_render_init(struct native_screen *screen)
{
   struct native_render *render = &screen->render;
   if (render->contexts[NATIVE_PRIORITY_NORMAL].handle)
      return true;

   /* Submission fences and scissor tables have independent lifetimes from
    * the variable-size command ranges assigned to them. */
   render->slot_count = render_slots;
#ifdef HAVE_POWERVR
   if (!screen->ro)
      render->slot_count = client_slot_count;
#endif
   render->va = util_vma_heap_alloc(&screen->general, render_va_size, page_size);
   if (!render->va)
      return false;

   const uint64_t pds = screen->heaps[DRM_PVR_HEAP_PDS_CODE_DATA].base;
   const uint64_t usc = screen->heaps[DRM_PVR_HEAP_USC_CODE].base;
   const uint64_t flags = DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS;
   /* One read-only zero page follows the mutable texture border table. */
   const unsigned border_size = native_border_table_bytes + page_size;
   const unsigned pds_size = render_draws * page_size;
   const unsigned commands_size = scissor_offset + render_slots * page_size;
   int fd = screen->fd;
   uint32_t vm = screen->vm;
   if (pvr_native_render_static_create(fd, vm, screen->heaps, &render->static_bo) ||
       pvr_native_bo_create(fd, vm, render->va, commands_size, flags, &render->commands) ||
       pvr_native_bo_create(fd, vm, render->va + commands_size, border_size, flags, &render->border) ||
       pvr_native_bo_create(fd, vm, pds + render_pds, pds_size, flags, &render->pds) ||
       pvr_native_bo_create(fd, vm, usc + render_usc, usc_cache_offset + usc_cache_slots * shader_slot,
                            flags, &render->usc))
      goto fail;
   memset(render->border.map, 0, border_size);

   uint64_t next = render->va + commands_size + border_size;
   render->contexts_va = next;
   const pco_precomp_data *store = (const pco_precomp_data *)pco_usclib_common[CS_STORE_SR_1024_COMMON];
   const pco_precomp_data *load = (const pco_precomp_data *)pco_usclib_common[CS_LOAD_SR_256_COMMON];
   if (store->temps <= 8 || store->temps > 12 || load->temps <= 8 || load->temps > 12 ||
       pvr_native_render_context_create(fd, vm, DRM_PVR_CTX_PRIORITY_NORMAL, next,
                                        pds, context_programs, usc, context_programs,
                                        store->binary, store->size_dwords * sizeof(uint32_t),
                                        load->binary, load->size_dwords * sizeof(uint32_t), &render->contexts[NATIVE_PRIORITY_NORMAL]))
      goto fail;
   next += NATIVE_PRIORITY_COUNT * 3 * page_size;
   if (pvr_native_free_list_create(fd, vm, &next, 512, 65536, 256, 13, &render->global))
      goto fail;
   render->rt_start = next;

   for (unsigned i = 0; i < render->slot_count; i++) {
      struct drm_syncobj_create geometry = {0}, fragment = {0};
      if (pvr_native_ioctl(fd, DRM_IOCTL_SYNCOBJ_CREATE, &geometry))
         goto fail;
      render->slots[i].geometry_sync = geometry.handle;
      if (pvr_native_ioctl(fd, DRM_IOCTL_SYNCOBJ_CREATE, &fragment))
         goto fail;
      render->slots[i].fragment_sync = fragment.handle;
   }
   return true;

fail:
   native_render_fini(screen);
   return false;
}

static bool native_priority_render_init(struct native_screen *screen, enum native_priority priority)
{
   struct native_render *render = &screen->render;
   struct pvr_native_render_context *ctx = &render->contexts[priority];
   if (ctx->handle)
      return true;

   /* Per-priority firmware state uses the reserved area before the draw
    * rings. Normal keeps the existing placement at 0x30000. */
   const unsigned offset = priority * 0x10000;
   const uint64_t general = render->contexts_va + priority * 3 * page_size;
   const pco_precomp_data *store = (const pco_precomp_data *)pco_usclib_common[CS_STORE_SR_1024_COMMON];
   const pco_precomp_data *load = (const pco_precomp_data *)pco_usclib_common[CS_LOAD_SR_256_COMMON];
   return !pvr_native_render_context_create(screen->fd, screen->vm, native_priority_value[priority], general,
      screen->heaps[DRM_PVR_HEAP_PDS_CODE_DATA].base, offset,
      screen->heaps[DRM_PVR_HEAP_USC_CODE].base, offset,
      store->binary, store->size_dwords * sizeof(uint32_t),
      load->binary, load->size_dwords * sizeof(uint32_t), ctx);
}

static bool native_render_target(struct native_screen *screen, unsigned width, unsigned height, unsigned samples)
{
   struct native_render *render = &screen->render;
   struct native_render_target *target = render->target;
   if (target && target->width == width && target->height == height && target->samples == samples)
      return true;

   /* The viewport can change the HWRT dimensions without rebinding the
    * framebuffer. Submit queued draws with their original dataset. */
   if (!native_submit_draws_locked(screen))
      return false;

   unsigned oldest = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(render->targets); i++) {
      target = &render->targets[i];
      if (target->width == width && target->height == height && target->samples == samples) {
         target->last_used = ++render->rt_sequence;
         render->target = target;
         return true;
      }
      if (target->last_used < render->targets[oldest].last_used)
         oldest = i;
   }

   target = &render->targets[oldest];
   uint64_t next = render->rt_start + oldest * rt_slot_size;
   uint64_t limit = next + rt_slot_size;
   if (limit > render->va + render_va_size ||
       (target->rt.handle && !native_finish_draws_locked(screen)) ||
       pvr_native_rt_destroy(screen->fd, screen->vm, &target->rt))
      return false;
   if (target->cropped) {
      /* Let another cropped size take its place. */
      target->cropped = false;
      render->crop_targets--;
   }
   if (pvr_native_rt_create(screen->fd, screen->vm, &next, limit, width, height, samples, 32,
                             &render->global, &target->rt))
      return false;
   target->width = width;
   target->height = height;
   target->samples = samples;
   target->index = 0;
   target->last_used = ++render->rt_sequence;
   render->target = target;
   return true;
}

/* Give sustained private depth batches another pair of tiler data slots.
 * Each submission still uses its original fragment context and attachment
 * ordering. Allocate at most one extra dataset per render screen.
 */
static struct native_render_target *
native_overlapping_render_target(struct native_screen *screen, unsigned draws,
                                 uint32_t dependency)
{
   struct native_render *render = &screen->render;
   struct native_render_target *primary = render->target;
#ifdef HAVE_POWERVR
   const struct native_render_batch *batch = &render->batch;
   if (screen->ro || dependency || !batch->geometry_can_overlap ||
       batch->external_shader_writes || draws < 96 || primary->samples != 1 ||
       !batch->depth || batch->depth->shared || !batch->colors[0] ||
       batch->colors[0]->shared)
      return primary;

   struct native_render_target *extra = &render->overlap_target;
   if (!extra->width) {
      extra->width = primary->width;
      extra->height = primary->height;
      uint64_t next = render->rt_start + ARRAY_SIZE(render->targets) * rt_slot_size;
      uint64_t limit = next + rt_slot_size;
      if (limit <= render->va + render_va_size)
         pvr_native_rt_create(screen->fd, screen->vm, &next, limit,
                              extra->width, extra->height, 1, 32,
                              &render->global, &extra->rt);
   }

   if (extra->rt.handle && (primary->index & 2) &&
       extra->width == primary->width && extra->height == primary->height)
      return extra;
#endif
   return primary;
}

/* The hardware clears and walks the region headers of the whole dataset, also
 * for tiles that a tiler limit leaves empty. A batch that only draws inside
 * known bounds, and keeps all other tiles, can use any smaller dataset that
 * covers those bounds. The origin stays the same, so no coordinates change.
 * Reuse the smallest one that fits. If it is much larger than the rounded
 * bounds, make a closer one once the same size was wanted several times in a
 * row. Only free slots are used here, because replacing a dataset has to wait
 * for the GPU. The normal lookup can replace it later.
 */
static struct native_render_target *
native_cropped_render_target(struct native_screen *screen, struct native_render_target *primary,
                             const struct pipe_scissor_state *bounds)
{
   const unsigned small_screen_limit = 4096, size_step = 128, min_uses = 8, max_targets = 8;
   struct native_render *render = &screen->render;

   /* The coordinate format depends on the size of the dataset (BRN70165). */
   if (!bounds->maxx || primary != render->target || primary->samples != 1 ||
       primary->width > small_screen_limit || primary->height > small_screen_limit)
      return primary;

   const unsigned width = MIN2(ALIGN_POT(bounds->maxx, size_step), primary->width);
   const unsigned height = MIN2(ALIGN_POT(bounds->maxy, size_step), primary->height);
   const unsigned area_limit = primary->width * primary->height / 4 * 3;
   if (width * height > area_limit)
      return primary;

   struct native_render_target *best = NULL;
   unsigned best_area = area_limit, free_slot = ARRAY_SIZE(render->targets);
   for (unsigned i = 0; i < ARRAY_SIZE(render->targets); i++) {
      struct native_render_target *target = &render->targets[i];
      const unsigned area = target->width * target->height;
      if (!target->rt.handle) {
         free_slot = MIN2(free_slot, i);
      } else if (target->samples == 1 && target->width >= width && target->height >= height &&
                 target->width <= primary->width && target->height <= primary->height &&
                 area <= best_area) {
         best = target;
         best_area = area;
      }
   }

   if (!best || best_area / 5 * 4 > width * height) {
      if (render->crop_width != width || render->crop_height != height) {
         render->crop_width = width;
         render->crop_height = height;
         render->crop_uses = 0;
      }
      if (!render->crop_failed && render->crop_targets < max_targets &&
          free_slot < ARRAY_SIZE(render->targets) && ++render->crop_uses >= min_uses) {
         struct native_render_target *target = &render->targets[free_slot];
         uint64_t next = render->rt_start + free_slot * rt_slot_size;
         const uint64_t limit = next + rt_slot_size;
         render->crop_uses = 0;
         if (limit > render->va + render_va_size ||
             pvr_native_rt_create(screen->fd, screen->vm, &next, limit, width, height, 1, 32,
                                  &render->global, &target->rt)) {
            /* Do not try again for each batch. */
            render->crop_failed = true;
         } else {
            render->crop_targets++;
            target->width = width;
            target->height = height;
            target->samples = 1;
            target->index = 0;
            target->cropped = true;
            best = target;
         }
      }
   }
   if (!best)
      return primary;
   best->last_used = ++render->rt_sequence;
   return best;
}

static void native_free_shader_pair(struct native_shader_pair *pair)
{
   ralloc_free(pair->vs);
   ralloc_free(pair->gs);
   ralloc_free(pair->fs);
   *pair = (struct native_shader_pair){0};
}

static void native_free_mesh_pairs(struct native_shader_variant *variant)
{
   native_free_shader_pair(&variant->varying_pair);
   native_free_shader_pair(&variant->mesh_pair);
   variant->varying_attempted = false;
   variant->mesh_parent = NULL;
}

static void native_free_fragment_pairs(struct native_shader_variant *variant)
{
   native_free_shader_pair(&variant->stable_fragment_pair);
   if (variant->partial_material) {
      native_free_shader_pair(&variant->partial_material->material.pair);
      free(variant->partial_material);
      variant->partial_material = NULL;
   }
   for (unsigned i = 0; i < ARRAY_SIZE(variant->recurring); i++) {
      struct native_recurring_material *entry = variant->recurring[i];
      if (entry) {
         native_free_shader_pair(&entry->pair);
         free(entry);
         variant->recurring[i] = NULL;
      }
   }
}

enum { native_fragment_refinement_window = 8 };

static bool native_observe_refined_fragment(struct native_shader_variant *variant,
                                            const uint32_t *words, unsigned count)
{
   struct pvr_native_constant_stage *stage = &variant->specialization.fragment;
   if (!variant->fragment_refinement_draws) {
      BITSET_ZERO(variant->refined_fragment_words);
      for (unsigned i = 0; i < count; i++) {
         if (!stage->known[i]) {
            stage->words[i] = words[i];
            BITSET_SET(variant->refined_fragment_words, i);
         }
      }
   } else {
      for (unsigned i = 0; i < count; i++) {
         if (stage->words[i] != words[i])
            BITSET_CLEAR(variant->refined_fragment_words, i);
      }
   }

   return ++variant->fragment_refinement_draws == native_fragment_refinement_window &&
          !BITSET_IS_EMPTY(variant->refined_fragment_words);
}

/* Destroy only variants that reference a deleted state. Keep the LRU
 * dense because lookup stops at the first unoccupied entry. A null
 * argument invalidates the entire context cache. */
static void native_discard_shader_variants(struct native_context *ctx, const void *state)
{
   unsigned kept = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(ctx->variants) && ctx->variants[i]; i++) {
      struct native_shader_variant *variant = ctx->variants[i];
      if (!state || state == variant->vs || state == variant->gs || state == variant->fs ||
          state == variant->elements || state == variant->blend) {
         native_free_shader_pair(&variant->compiled);
         native_free_mesh_pairs(variant);
         variant->mesh_parent = NULL;
         native_free_shader_pair(&variant->specialized);
         native_free_shader_pair(&variant->refined);
         native_free_fragment_pairs(variant);
         free(variant);
      } else {
         ctx->variants[kept++] = variant;
      }
   }
   memset(ctx->variants + kept, 0, sizeof(ctx->variants) - kept * sizeof(ctx->variants[0]));
}

static struct pipe_stream_output_target *
native_create_stream_output_target(struct pipe_context *base, struct pipe_resource *buffer,
                                    unsigned offset, unsigned size)
{
   if (!native_owns_resource(base->screen, buffer) || buffer->target != PIPE_BUFFER ||
       (offset & 3) || offset > buffer->width0 || size > buffer->width0 - offset)
      return NULL;

   struct native_stream_output_target *target = calloc(1, sizeof(*target));
   if (!target)
      return NULL;
   target->counter = pipe_buffer_create(base->screen, PIPE_BIND_STREAM_OUTPUT,
                                         PIPE_USAGE_DEFAULT, 16);
   if (!target->counter) {
      free(target);
      return NULL;
   }
   pipe_reference_init(&target->base.reference, 1);
   pipe_resource_reference(&target->base.buffer, buffer);
   p_atomic_set(&((struct native_resource *)buffer)->gpu_write_binding, true);
   target->base.context = base;
   target->base.buffer_offset = offset;
   target->base.buffer_size = size;
   memset(((struct native_resource *)target->counter)->bo.map, 0, 16);
   return &target->base;
}

static void native_destroy_stream_output_target(struct pipe_context *base,
                                                 struct pipe_stream_output_target *target)
{
   struct native_stream_output_target *output = (struct native_stream_output_target *)target;
   pipe_resource_reference(&output->counter, NULL);
   pipe_resource_reference(&target->buffer, NULL);
   free(output);
}

/* A stream query can span several bindings and primitive modes. The hardware
 * tally includes primitives presented after a binding fills. Account at the
 * boundaries where Gallium already needs the resolved write cursors.
 */
static void native_finish_emitted_range(struct native_context *ctx)
{
   struct native_query *q = ctx->primitives_emitted;
   if (!q || !q->xfb_mask)
      return;
   uint32_t *stats = ((struct native_resource *)q->xfb_counters)->bo.map;
   unsigned written = MIN2(stats[0], q->xfb_room);
   q->primitives += written;
   if (written != stats[0]) {
      u_foreach_bit(i, q->xfb_mask) {
         struct native_stream_output_target *target = (struct native_stream_output_target *)ctx->xfb_targets[i];
         uint32_t *cursor = ((struct native_resource *)target->counter)->bo.map;
         *cursor = q->xfb_start[i] + written * q->xfb_step[i];
      }
   }
   stats[0] = stats[1] = 0;
   q->xfb_mask = 0;
}

static bool native_prepare_emitted_range(struct native_screen *screen, struct native_context *ctx,
                                          const nir_xfb_info *xfb)
{
   struct native_query *q = ctx->primitives_emitted;
   unsigned steps[PIPE_MAX_SO_BUFFERS] = {0};
   u_foreach_bit(i, xfb->buffers_written) {
      steps[i] = xfb->buffers[i].stride * ctx->xfb_vertices;
      if (!ctx->xfb_targets[i] || !steps[i])
         return false;
   }
   if (q->xfb_mask == xfb->buffers_written && !memcmp(steps, q->xfb_step, sizeof(steps)))
      return true;
   if (!native_finish_draws_locked(screen))
      return false;
   native_finish_emitted_range(ctx);
   q->xfb_room = UINT_MAX;
   u_foreach_bit(i, xfb->buffers_written) {
      struct native_stream_output_target *target = (struct native_stream_output_target *)ctx->xfb_targets[i];
      uint32_t *cursor = ((struct native_resource *)target->counter)->bo.map;
      unsigned start = MIN2(*cursor, target->base.buffer_size);
      q->xfb_start[i] = start;
      q->xfb_room = MIN2(q->xfb_room, (target->base.buffer_size - start) / steps[i]);
   }
   memcpy(q->xfb_step, steps, sizeof(steps));
   q->xfb_mask = xfb->buffers_written;
   return true;
}

static void native_set_stream_output_targets(struct pipe_context *base, unsigned count,
                                              struct pipe_stream_output_target **targets,
                                              const unsigned *offsets, enum mesa_prim mode)
{
   ((struct native_context *)base)->draw_generation++;
   struct native_context *ctx = (struct native_context *)base;
   struct native_screen *screen = (struct native_screen *)base->screen;
   assert(count <= ARRAY_SIZE(ctx->xfb_targets));

   /* A counter can still be in use by the TA. Complete the queued render
    * before resetting a counter or making a captured buffer available. */
   mtx_lock(&screen->mutex);
   bool ready = native_finish_draws_locked(screen);
   if (ready) {
      native_finish_emitted_range(ctx);
      for (unsigned i = 0; i < count; i++) {
         struct native_stream_output_target *output = (struct native_stream_output_target *)targets[i];
         if (output && offsets[i] != UINT_MAX)
            *(uint32_t *)((struct native_resource *)output->counter)->bo.map = offsets[i];
      }
   }
   mtx_unlock(&screen->mutex);
   for (unsigned i = 0; i < ARRAY_SIZE(ctx->xfb_targets); i++)
      pipe_so_target_reference(&ctx->xfb_targets[i], i < count ? targets[i] : NULL);

   ctx->xfb_count = count;
   ctx->xfb_vertices = mode == MESA_PRIM_POINTS ? 1 : mode == MESA_PRIM_LINES ? 2 : 3;
}

static uint32_t native_stream_output_offset(struct pipe_stream_output_target *target)
{
   struct native_stream_output_target *output = (struct native_stream_output_target *)target;
   struct native_screen *screen = (struct native_screen *)target->context->screen;
   mtx_lock(&screen->mutex);
   uint32_t offset = native_finish_draws_locked(screen) ?
      *(uint32_t *)((struct native_resource *)output->counter)->bo.map : 0;
   mtx_unlock(&screen->mutex);
   return offset;
}

static void *native_create_shader(struct pipe_context *base, const struct pipe_shader_state *state)
{
   if (state->type != PIPE_SHADER_IR_NIR)
      return NULL;
   nir_shader *shader = state->ir.nir;
   if (shader->info.stage == MESA_SHADER_VERTEX) {
      bool remapped = false;
      nir_foreach_shader_in_variable(var, shader) {
         if (var->data.driver_location >= PVR_NATIVE_VERTEX_STREAMS) {
            ralloc_free(shader);
            return NULL;
         }
         /* Gallium supplies vertex elements in driver location order. */
         const unsigned location = VERT_ATTRIB_GENERIC0 + var->data.driver_location;
         remapped |= var->data.location != location;
         var->data.location = location;
      }
      if (remapped)
         nir_shader_gather_info(shader, nir_shader_get_entrypoint(shader));
   }
   if (shader->info.stage == MESA_SHADER_GEOMETRY && shader->info.gs.vertices_out > 16) {
      /* Tighten a loose declared bound when Mesa can prove the emitted
       * vertex count. Keep the original shader and its control flow.
       */
      nir_shader *count = nir_shader_clone(NULL, shader);
      struct native_screen *screen = (struct native_screen *)base->screen;
      mtx_lock(&screen->mutex);
      pco_preprocess_nir(screen->compiler, count);
      mtx_unlock(&screen->mutex);
      unsigned vertices = 0;
      bool bounded = true;
      nir_function_impl *impl = nir_shader_get_entrypoint(count);
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic ||
                nir_instr_as_intrinsic(instr)->intrinsic != nir_intrinsic_emit_vertex)
               continue;
            for (const nir_cf_node *node = block->cf_node.parent; node; node = node->parent)
               bounded &= node->type != nir_cf_node_loop;
            vertices++;
         }
      }
      if (bounded)
         shader->info.gs.vertices_out = MIN2(shader->info.gs.vertices_out, vertices);
      ralloc_free(count);
   }
   return shader;
}

static void native_bind_vs(struct pipe_context *base, void *shader)
{
   ((struct native_context *)base)->draw_generation++;
   ((struct native_context *)base)->vs = shader;
}

static void native_bind_gs(struct pipe_context *base, void *shader)
{
   ((struct native_context *)base)->draw_generation++;
   ((struct native_context *)base)->gs = shader;
}

static void *native_create_fs(struct pipe_context *base, const struct pipe_shader_state *state)
{
   nir_shader *nir = native_create_shader(base, state);
   if (!nir)
      return NULL;
   struct native_fragment_state *fs = rzalloc(nir, struct native_fragment_state);
   if (!fs) {
      ralloc_free(nir);
      return NULL;
   }
   fs->original = nir;
   fs->point_unit = pvr_point_sampler(nir);
   return fs;
}

static void native_bind_fs(struct pipe_context *base, void *state)
{
   ((struct native_context *)base)->draw_generation++;
   struct native_context *ctx = (struct native_context *)base;
   struct native_fragment_state *fs = state;
   ctx->fragment_state = fs;
   ctx->fs = fs ? fs->original : NULL;
}

static void native_bind_tcs(struct pipe_context *base, void *shader)
{
   ((struct native_context *)base)->draw_generation++;
   ((struct native_context *)base)->tcs = shader;
}

static void native_bind_tes(struct pipe_context *base, void *shader)
{
   ((struct native_context *)base)->draw_generation++;
   ((struct native_context *)base)->tes = shader;
}

static void native_set_patch_vertices(struct pipe_context *base, uint8_t vertices)
{
   ((struct native_context *)base)->draw_generation++;
   ((struct native_context *)base)->patch_vertices = vertices;
}

static void native_delete_shader(struct pipe_context *base, void *shader)
{
   struct native_context *ctx = (struct native_context *)base;
   if (ctx->vs == shader)
      native_bind_vs(base, NULL);
   if (ctx->gs == shader)
      native_bind_gs(base, NULL);
   if (ctx->fs == shader)
      native_bind_fs(base, NULL);
   if (ctx->tcs == shader)
      native_bind_tcs(base, NULL);
   if (ctx->tes == shader)
      native_bind_tes(base, NULL);
   native_discard_shader_variants(ctx, shader);
   ralloc_free(shader);
}

static void native_delete_fs(struct pipe_context *base, void *state)
{
   struct native_fragment_state *fs = state;
   if (fs->packed)
      native_discard_shader_variants((struct native_context *)base, fs->packed);
   native_delete_shader(base, fs->original);
}

static void *native_create_elements(struct pipe_context *base, unsigned count, const struct pipe_vertex_element *ve)
{
   if (!count || count > PVR_NATIVE_VERTEX_STREAMS)
      return NULL;
   struct native_vertex_elements *state = calloc(1, sizeof(*state));
   if (!state)
      return NULL;
   state->count = count;
   for (unsigned i = 0; i < count; i++) {
      enum pipe_format format = ve[i].src_format;
      unsigned components = util_format_get_nr_components(format);
      if (ve[i].vertex_buffer_index >= PVR_NATIVE_VERTEX_STREAMS || ve[i].dual_slot ||
          ((ve[i].src_offset | ve[i].src_stride) & 3) || ve[i].src_stride > 2048 ||
          !native_vertex_format_supported(format) || !components) {
         free(state);
         return NULL;
      }
      state->formats[VERT_ATTRIB_GENERIC0 + i] = format;
      state->attrs[i].buffer = ve[i].vertex_buffer_index;
      state->attrs[i].offset = ve[i].src_offset;
      state->attrs[i].stride = ve[i].src_stride;
      state->attrs[i].dwords = util_format_get_blocksize(format) / sizeof(uint32_t);
      state->attrs[i].divisor = ve[i].instance_divisor;
      state->has_instance_attributes |= ve[i].instance_divisor && ve[i].src_stride;
      state->dwords += state->attrs[i].dwords;
   }
   if (state->dwords > PVR_NATIVE_VERTEX_INPUT_DWORDS) {
      free(state);
      return NULL;
   }
   return state;
}

static void native_bind_elements(struct pipe_context *base, void *elements)
{
   ((struct native_context *)base)->draw_generation++;
   ((struct native_context *)base)->elements = elements;
}

static void native_delete_elements(struct pipe_context *base, void *elements)
{
   struct native_context *ctx = (struct native_context *)base;
   if (ctx->elements == elements)
      native_bind_elements(base, NULL);
   native_discard_shader_variants(ctx, elements);
   free(elements);
}

static void native_set_vertex_buffers(struct pipe_context *base, unsigned count, const struct pipe_vertex_buffer *vb)
{
   ((struct native_context *)base)->draw_generation++;
   struct native_context *ctx = (struct native_context *)base;
   ctx->vertex_buffer_changes++;
   for (unsigned i = 0; i < PVR_NATIVE_VERTEX_STREAMS; i++) {
      struct pipe_resource *vertices = count <= PVR_NATIVE_VERTEX_STREAMS && i < count &&
         vb && !vb[i].is_user_buffer ? vb[i].buffer.resource : NULL;
      if (vertices && (!native_owns_resource(base->screen, vertices) || vertices->target != PIPE_BUFFER))
         vertices = NULL;
      pipe_resource_reference(&ctx->vertices[i], vertices);
      ctx->vertex_offset[i] = vertices ? vb[i].buffer_offset : 0;
   }
}

static void *native_create_dsa(struct pipe_context *base, const struct pipe_depth_stencil_alpha_state *state)
{
   if (state->alpha_enabled || state->depth_bounds_test)
      return NULL;
   struct pipe_depth_stencil_alpha_state *copy = malloc(sizeof(*copy));
   if (copy)
      *copy = *state;
   return copy;
}

static void native_bind_dsa(struct pipe_context *base, void *dsa)
{
   ((struct native_context *)base)->draw_generation++;
   ((struct native_context *)base)->dsa = dsa;
}

static void native_delete_dsa(struct pipe_context *base, void *dsa)
{
   struct native_context *ctx = (struct native_context *)base;
   if (ctx->dsa == dsa)
      ctx->dsa = NULL;
   free(dsa);
}

static void *native_create_rasterizer(struct pipe_context *base, const struct pipe_rasterizer_state *state)
{
   if (state->poly_smooth ||
       state->conservative_raster_mode ||
       state->depth_clip_near != state->depth_clip_far)
      return NULL;
   struct pipe_rasterizer_state *copy = malloc(sizeof(*copy));
   if (copy)
      *copy = *state;
   return copy;
}

static bool native_halfz(const struct pipe_rasterizer_state *rasterizer)
{
   return !rasterizer || rasterizer->clip_halfz;
}

static void native_bind_rasterizer(struct pipe_context *base, void *state)
{
   ((struct native_context *)base)->draw_generation++;
   ((struct native_context *)base)->rasterizer = state;
}

static void native_delete_rasterizer(struct pipe_context *base, void *state)
{
   struct native_context *ctx = (struct native_context *)base;
   if (ctx->rasterizer == state)
      native_bind_rasterizer(base, NULL);
   free(state);
}

static void native_set_viewport(struct pipe_context *base, unsigned start, unsigned count,
                                 const struct pipe_viewport_state *viewport)
{
   ((struct native_context *)base)->draw_generation++;
   struct native_context *ctx = (struct native_context *)base;
   ctx->invalid_viewport = start || count != 1 ||
      viewport->swizzle_x != PIPE_VIEWPORT_SWIZZLE_POSITIVE_X ||
      viewport->swizzle_y != PIPE_VIEWPORT_SWIZZLE_POSITIVE_Y ||
      viewport->swizzle_z != PIPE_VIEWPORT_SWIZZLE_POSITIVE_Z ||
      viewport->swizzle_w != PIPE_VIEWPORT_SWIZZLE_POSITIVE_W;
   ctx->has_viewport = !ctx->invalid_viewport;
   if (ctx->has_viewport)
      ctx->viewport = *viewport;
}

static void native_set_scissor(struct pipe_context *base, unsigned start, unsigned count,
                               const struct pipe_scissor_state *scissor)
{
   ((struct native_context *)base)->draw_generation++;
   if (!start && count == 1)
      ((struct native_context *)base)->scissor = *scissor;
}

static void *native_create_blend(struct pipe_context *base, const struct pipe_blend_state *state)
{
   struct pipe_blend_state *copy = malloc(sizeof(*copy));
   if (copy)
      *copy = *state;
   return copy;
}

static void native_bind_blend(struct pipe_context *base, void *state)
{
   ((struct native_context *)base)->draw_generation++;
   ((struct native_context *)base)->blend = state;
}

static void native_delete_blend(struct pipe_context *base, void *state)
{
   struct native_context *ctx = (struct native_context *)base;
   if (ctx->blend == state)
      native_bind_blend(base, NULL);
   native_discard_shader_variants(ctx, state);
   free(state);
}

static void native_set_blend_color(struct pipe_context *base, const struct pipe_blend_color *color)
{
   ((struct native_context *)base)->draw_generation++;
   ((struct native_context *)base)->blend_color = *color;
}

static void native_set_stencil_ref(struct pipe_context *base, const struct pipe_stencil_ref ref)
{
   ((struct native_context *)base)->draw_generation++;
   ((struct native_context *)base)->stencil_ref = ref;
}

static void native_set_polygon_stipple(struct pipe_context *base, const struct pipe_poly_stipple *stipple)
{
   ((struct native_context *)base)->draw_generation++;
   struct native_context *ctx = (struct native_context *)base;
   if (memcmp(&ctx->polygon_stipple, stipple, sizeof(*stipple))) {
      ctx->polygon_stipple = *stipple;
      native_discard_shader_variants(ctx, NULL);
   }
}

static void
native_get_sample_position(struct pipe_context *base, unsigned samples, unsigned index, float *xy)
{
   unsigned count = MAX2(samples, 1);
   assert(index < count);
   uint32_t position = pco_native_packed_sample_positions(count) >> (8 * index);
   xy[0] = (position & 0xf) / 16.0f;
   xy[1] = ((position >> 4) & 0xf) / 16.0f;
}

static void native_set_sample_mask(struct pipe_context *base, unsigned mask)
{
   ((struct native_context *)base)->draw_generation++;
   ((struct native_context *)base)->sample_mask = mask;
}

static void native_set_min_samples(struct pipe_context *base, unsigned min_samples)
{
   ((struct native_context *)base)->draw_generation++;
   ((struct native_context *)base)->min_samples = min_samples;
}

static void
native_bind_buffer(struct pipe_context *base, struct native_uniform_buffer *binding,
                   struct pipe_resource *resource, unsigned offset, unsigned size)
{
   bool valid = resource && native_owns_resource(base->screen, resource) &&
                resource->target == PIPE_BUFFER && !(offset & 3) &&
                offset <= resource->width0 && size <= resource->width0 - offset;
   pipe_resource_reference(&binding->buffer, valid ? resource : NULL);
   binding->offset = valid ? offset : 0;
   binding->size = valid ? size : 0;
}

static void native_set_constants(struct pipe_context *base, mesa_shader_stage shader, unsigned index,
                                  const struct pipe_constant_buffer *buf)
{
   ((struct native_context *)base)->draw_generation++;
   struct native_context *ctx = (struct native_context *)base;
   if (shader == MESA_SHADER_VERTEX && !index)
      ctx->vertex_constant_changes++;
   if (index > PVR_NATIVE_UBO_COUNT)
      return;
   struct native_uniform_buffer *stage_buffers =
      shader == MESA_SHADER_COMPUTE ? ctx->compute_ubos :
      shader == MESA_SHADER_TESS_CTRL ? ctx->tcs_ubos :
      shader == MESA_SHADER_TESS_EVAL ? ctx->tes_ubos : NULL;
   if (stage_buffers) {
      struct pipe_resource *buffer = buf ? buf->buffer : NULL;
      struct pipe_resource *upload = NULL;
      unsigned offset = buf ? buf->buffer_offset : 0;
      unsigned size = buf ? buf->buffer_size : 0;
#ifdef HAVE_POWERVR
      if (!buffer && size && buf->user_buffer) {
         u_upload_data_ref(base->const_uploader, 0, size, 4, buf->user_buffer, &offset, &upload);
         u_upload_unmap(base->const_uploader);
         buffer = upload;
      }
#endif
      native_bind_buffer(base, &stage_buffers[index], buffer, offset, size);
      pipe_resource_reference(&upload, NULL);
      return;
   }
   if (shader != MESA_SHADER_VERTEX && shader != MESA_SHADER_GEOMETRY && shader != MESA_SHADER_FRAGMENT)
      return;
   if (index) {
      struct native_uniform_buffer *buffers = shader == MESA_SHADER_VERTEX ? ctx->vertex_ubos :
         shader == MESA_SHADER_GEOMETRY ? ctx->geometry_ubos : ctx->fragment_ubos;
      struct native_uniform_buffer *binding = &buffers[index - 1];
      native_bind_buffer(base, binding, buf ? buf->buffer : NULL,
                         buf ? buf->buffer_offset : 0, buf ? buf->buffer_size : 0);
      return;
   }
   struct native_uniforms *uniforms = shader == MESA_SHADER_VERTEX ? &ctx->vertex_uniforms :
      shader == MESA_SHADER_GEOMETRY ? &ctx->geometry_uniforms : &ctx->fragment_uniforms;
   unsigned max_dwords = shader == MESA_SHADER_FRAGMENT ? PVR_NATIVE_FRAGMENT_DEFAULT_DWORDS :
                                                          PVR_NATIVE_VERTEX_DEFAULT_DWORDS;
   unsigned inline_dwords = shader == MESA_SHADER_VERTEX ? PVR_NATIVE_VERTEX_CONSTANT_DWORDS :
                            shader == MESA_SHADER_FRAGMENT ? PVR_NATIVE_FRAGMENT_CONSTANT_DWORDS : 0;
   unsigned size = buf ? buf->buffer_size : 0;
   struct pipe_resource *buffer = buf ? buf->buffer : NULL;
   bool valid = !size || (size <= max_dwords * sizeof(uint32_t) && !(size & 3) &&
      (buffer ? (native_owns_resource(base->screen, buffer) && buffer->target == PIPE_BUFFER &&
                  buf->buffer_offset <= buffer->width0 && size <= buffer->width0 - buf->buffer_offset) :
                buf->user_buffer != NULL));
   /* Treat an invalid binding as unbound. Shader validation still
    * rejects reads from it, and draws that do not use it can proceed.
    */
   if (!valid)
      size = 0;
   unsigned offset = size ? buf->buffer_offset : 0;
   struct pipe_resource *upload = NULL;
#ifdef HAVE_POWERVR
   if (size > inline_dwords * sizeof(uint32_t) && !buffer) {
      u_upload_data_ref(base->const_uploader, 0, size, sizeof(uint32_t),
                        buf->user_buffer, &offset, &upload);
      u_upload_unmap(base->const_uploader);
      buffer = upload;
      if (!upload)
         size = 0;
   }
#else
   if (size > inline_dwords * sizeof(uint32_t) && !buffer)
      size = 0;
#endif
   uniforms->dwords = size / 4;
   uniforms->offset = size ? offset : 0;
   pipe_resource_reference(&uniforms->buffer, size ? buffer : NULL);
   pipe_resource_reference(&upload, NULL);
   if (size && !buffer)
      memcpy(uniforms->values, buf->user_buffer, size);
}

static const void *native_uniform_data(const struct native_uniforms *uniforms)
{
   if (!uniforms->dwords)
      return NULL;
   const struct native_resource *res = (const struct native_resource *)uniforms->buffer;
   return res ? (const uint8_t *)res->bo.map + uniforms->offset : (const void *)uniforms->values;
}

static uint64_t native_uniform_address(const struct native_uniforms *uniforms,
                                        unsigned inline_dwords, uint64_t inline_address)
{
   if (uniforms->dwords == inline_dwords)
      return inline_address;
   const struct native_resource *resource = (const struct native_resource *)uniforms->buffer;
   return resource->bo.address + uniforms->offset;
}

static bool native_write_ubo_descriptors(const struct native_uniform_buffer *buffers,
                                          uint32_t mask, uint64_t default_address, unsigned default_bytes,
                                          uint32_t *words)
{
   if (mask & 1) {
      words[0] = (uint32_t)default_address;
      words[1] = default_address >> 32;
      words[2] = default_bytes;
      words += PVR_NATIVE_UBO_DESCRIPTOR_DWORDS;
   }
   mask >>= 1;
   u_foreach_bit(slot, mask) {
      const struct native_uniform_buffer *binding = &buffers[slot];
      const struct native_resource *resource = (const struct native_resource *)binding->buffer;
#ifdef HAVE_POWERVR
      if (resource && !native_wait_shared(resource, POLLIN))
         return false;
#endif
      uint64_t address = resource ? resource->bo.address + binding->offset : 0;
      words[0] = (uint32_t)address;
      words[1] = address >> 32;
      words[2] = binding->size;
      words += PVR_NATIVE_UBO_DESCRIPTOR_DWORDS;
   }
   return true;
}

static bool native_observe_uniforms(struct pvr_native_constant_stage *stage, const uint32_t *words,
                                    unsigned count, bool first, bool full_specialization)
{
   bool any = false;
   for (unsigned i = 0; i < count; i++) {
      if (first) {
         stage->words[i] = words[i];
         /* Small integer loop bounds can turn dynamic control flow into straight-line code. */
         uint32_t magnitude = words[i] & UINT32_C(0x7fffffff);
         stage->known[i] = full_specialization ||
                           words[i] <= pco_nir_options()->max_unroll_iterations ||
                           magnitude == 0 || magnitude == UINT32_C(0x3f800000);
      } else {
         stage->known[i] &= words[i] == stage->words[i];
      }
      any |= stage->known[i];
   }
   return any;
}

static bool native_uniforms_match(const struct pvr_native_constant_stage *stage,
                                  const uint32_t *words, unsigned count)
{
   unsigned i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
   /* A block of 16 words matches if every known word is equal. */
   const uint8_t *known = (const uint8_t *)stage->known;
   for (; i + 16 <= count; i += 16) {
      uint32x4_t equal[4];
      for (unsigned j = 0; j < ARRAY_SIZE(equal); j++)
         equal[j] = vceqq_u32(vld1q_u32(&stage->words[i + 4 * j]), vld1q_u32(&words[i + 4 * j]));
      const uint16x8_t low = vcombine_u16(vmovn_u32(equal[0]), vmovn_u32(equal[1]));
      const uint16x8_t high = vcombine_u16(vmovn_u32(equal[2]), vmovn_u32(equal[3]));
      const uint8x16_t same = vcombine_u8(vmovn_u16(low), vmovn_u16(high));
      if (vmaxvq_u8(vbicq_u8(vld1q_u8(&known[i]), same)))
         return false;
   }
#endif
   for (; i < count; i++) {
      if (stage->known[i] && stage->words[i] != words[i])
         return false;
   }
   return true;
}

static void *native_create_sampler(struct pipe_context *base, const struct pipe_sampler_state *state)
{
   struct pipe_sampler_state *sampler = malloc(sizeof(*sampler));
   if (sampler)
      *sampler = *state;
   return sampler;
}

static struct native_sampler_bindings *
native_samplers_for_stage(struct native_context *ctx, mesa_shader_stage stage)
{
   switch (stage) {
   case MESA_SHADER_VERTEX: return &ctx->vertex_samplers;
   case MESA_SHADER_TESS_CTRL: return &ctx->tcs_samplers;
   case MESA_SHADER_TESS_EVAL: return &ctx->tes_samplers;
   case MESA_SHADER_GEOMETRY: return &ctx->geometry_samplers;
   case MESA_SHADER_FRAGMENT: return &ctx->fragment_samplers;
   case MESA_SHADER_COMPUTE: return &ctx->compute_samplers;
   default: return NULL;
   }
}

static void native_bind_samplers(struct pipe_context *base, mesa_shader_stage stage,
                                 unsigned start, unsigned count, void **samplers)
{
   ((struct native_context *)base)->draw_generation++;
   struct native_context *ctx = (struct native_context *)base;
   struct native_sampler_bindings *bindings = native_samplers_for_stage(ctx, stage);
   if (!bindings || start > PVR_NATIVE_SAMPLERS || count > PVR_NATIVE_SAMPLERS - start)
      return;
   for (unsigned i = 0; i < count; i++) {
      unsigned slot = start + i;
      const struct pipe_sampler_state *sampler = samplers ? samplers[i] : NULL;
      bindings->samplers[slot] = sampler;
      bool crossover = sampler && sampler->legacy_lod_crossover && !sampler->compare_mode &&
                       sampler->mag_img_filter == PIPE_TEX_FILTER_LINEAR &&
                       sampler->min_img_filter == PIPE_TEX_FILTER_NEAREST &&
                       sampler->min_mip_filter != PIPE_TEX_MIPFILTER_NONE;
      bindings->lod_crossover = (bindings->lod_crossover & ~BITFIELD_BIT(slot)) |
                                ((uint32_t)crossover << slot);
   }
}

static void native_delete_sampler(struct pipe_context *base, void *sampler)
{
   struct native_context *ctx = (struct native_context *)base;
   for (unsigned i = 0; i < PVR_NATIVE_SAMPLERS; i++) {
      if (ctx->vertex_samplers.samplers[i] == sampler)
         native_bind_samplers(base, MESA_SHADER_VERTEX, i, 1, NULL);
      if (ctx->tcs_samplers.samplers[i] == sampler)
         native_bind_samplers(base, MESA_SHADER_TESS_CTRL, i, 1, NULL);
      if (ctx->tes_samplers.samplers[i] == sampler)
         native_bind_samplers(base, MESA_SHADER_TESS_EVAL, i, 1, NULL);
      if (ctx->fragment_samplers.samplers[i] == sampler)
         native_bind_samplers(base, MESA_SHADER_FRAGMENT, i, 1, NULL);
      if (ctx->compute_samplers.samplers[i] == sampler)
         native_bind_samplers(base, MESA_SHADER_COMPUTE, i, 1, NULL);
   }
   free(sampler);
}

static unsigned native_sampler_swizzle(enum pipe_format format, unsigned component)
{
   /* Map logical view channels to the TPU's physical channels. */
   if (component > PIPE_SWIZZLE_W || util_format_is_depth_or_stencil(format))
      return component;
   return util_format_description(format)->swizzle[component];
}

static unsigned native_texel_buffer_count(const struct pipe_resource *resource,
                                         enum pipe_format format, unsigned offset, unsigned size)
{
   if (offset & (native_texel_buffer_alignment - 1) || offset > resource->width0)
      return 0;
   unsigned cpp = util_format_get_blocksize(format);
   return MIN2(MIN2(size, resource->width0 - offset) / cpp, native_texel_buffer_elements);
}

static struct pipe_sampler_view *native_create_sampler_view(struct pipe_context *base,
                                                              struct pipe_resource *texture,
                                                              const struct pipe_sampler_view *templ)
{
   /* X11 pixmaps with no alpha can use the same storage as ARGB pixmaps. */
   bool opaque_view = (templ->format == PIPE_FORMAT_B8G8R8X8_UNORM &&
                       texture->format == PIPE_FORMAT_B8G8R8A8_UNORM) ||
                      (templ->format == PIPE_FORMAT_R8G8B8X8_UNORM &&
                       texture->format == PIPE_FORMAT_R8G8B8A8_UNORM);
   bool stencil_view = (texture->format == PIPE_FORMAT_Z24_UNORM_S8_UINT && templ->format == PIPE_FORMAT_X24S8_UINT) ||
                       (texture->format == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT && templ->format == PIPE_FORMAT_X32_S8X24_UINT) ||
                       (texture->format == PIPE_FORMAT_S8_UINT && templ->format == PIPE_FORMAT_S8_UINT);
   bool packed_depth_view = (texture->format == PIPE_FORMAT_Z24_UNORM_S8_UINT &&
                             templ->format == PIPE_FORMAT_Z24X8_UNORM) ||
                            (texture->format == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT &&
                             templ->format == PIPE_FORMAT_Z32_FLOAT);
   bool depth_view = templ->format == PIPE_FORMAT_Z16_UNORM || templ->format == PIPE_FORMAT_Z24X8_UNORM ||
                     templ->format == PIPE_FORMAT_Z24_UNORM_S8_UINT ||
                     pvr_native_zs_float(templ->format);
   bool srgb_view = util_format_linear(templ->format) == util_format_linear(texture->format);
   bool array = native_texture_is_array(texture->target);
   bool cube_face = texture->target == PIPE_TEXTURE_CUBE && templ->target == PIPE_TEXTURE_2D &&
                    templ->u.tex.first_layer == templ->u.tex.last_layer;
   bool valid_layers = array || cube_face ?
      templ->u.tex.first_layer <= templ->u.tex.last_layer && templ->u.tex.last_layer < texture->array_size :
      !templ->u.tex.first_layer &&
      (templ->u.tex.last_layer == texture->array_size - 1 ||
       (texture->target == PIPE_TEXTURE_3D && templ->u.tex.last_layer == texture->depth0 - 1));
   if (templ->target == PIPE_TEXTURE_CUBE_ARRAY && valid_layers)
      valid_layers = templ->u.tex.first_layer % 6 == 0 && (templ->u.tex.last_layer + 1) % 6 == 0;
   if (!native_owns_resource(base->screen, texture) || (templ->target != texture->target && !cube_face))
      return NULL;
   if (texture->target == PIPE_BUFFER) {
      if (pvr_native_tpu_format(templ->format) < 0 ||
          !native_texel_buffer_count(texture, templ->format, templ->u.buf.offset, templ->u.buf.size))
         return NULL;
   } else if ((texture->target != PIPE_TEXTURE_1D && texture->target != PIPE_TEXTURE_2D &&
        texture->target != PIPE_TEXTURE_RECT && texture->target != PIPE_TEXTURE_3D &&
        texture->target != PIPE_TEXTURE_CUBE && !array) ||
       (!opaque_view && !packed_depth_view && !stencil_view && !srgb_view) ||
       (depth_view || stencil_view ? (!((struct native_resource *)texture)->depth_texture ||
                     !((struct native_resource *)texture)->bo.map) :
                     pvr_native_tpu_format(templ->format) < 0) ||
       templ->is_tex2d_from_buf || templ->u.tex.first_level > templ->u.tex.last_level ||
       templ->u.tex.last_level > texture->last_level || !valid_layers)
      return NULL;
   struct pipe_sampler_view *view = malloc(sizeof(*view));
   if (!view)
      return NULL;
   *view = *templ;
   if (depth_view && texture->format == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT)
      view->format = PIPE_FORMAT_Z32_FLOAT_S8X24_UINT;
   else if (templ->format == PIPE_FORMAT_Z24_UNORM_S8_UINT)
      view->format = PIPE_FORMAT_Z24X8_UNORM;
   view->context = base;
   view->texture = NULL;
   pipe_reference_init(&view->reference, 1);
   pipe_resource_reference(&view->texture, texture);
   return view;
}

static void native_sampler_view_destroy(struct pipe_context *base, struct pipe_sampler_view *view)
{
   pipe_resource_reference(&view->texture, NULL);
   free(view);
}

static void native_set_sampler_views(struct pipe_context *base, mesa_shader_stage stage,
                                      unsigned start, unsigned count, unsigned trailing,
                                      struct pipe_sampler_view **views)
{
   ((struct native_context *)base)->draw_generation++;
   struct native_context *ctx = (struct native_context *)base;
   struct native_sampler_bindings *bindings = native_samplers_for_stage(ctx, stage);
   if (!bindings || start > PVR_NATIVE_SAMPLERS || count > PVR_NATIVE_SAMPLERS - start)
      return;
   unsigned end = MIN2(PVR_NATIVE_SAMPLERS, start + count + trailing);
   for (unsigned i = start; i < end; i++) {
      struct pipe_sampler_view *view = i < start + count && views ? views[i - start] : NULL;
      pipe_sampler_view_reference(&bindings->textures[i], view);
      if (view)
         bindings->empty_textures &= ~BITFIELD_BIT(i);
      else
         bindings->empty_textures |= BITFIELD_BIT(i);
      bindings->unbounded_samples &= ~BITFIELD_BIT(i);
      if (view && !util_format_is_unorm(view->format))
         bindings->unbounded_samples |= BITFIELD_BIT(i);
   }
}

static unsigned native_wrap(unsigned wrap)
{
   switch (wrap) {
   case PIPE_TEX_WRAP_REPEAT: return 0;
   case PIPE_TEX_WRAP_MIRROR_REPEAT: return 1;
   case PIPE_TEX_WRAP_CLAMP_TO_EDGE: return 2;
   case PIPE_TEX_WRAP_CLAMP_TO_BORDER: return 4;
   case PIPE_TEX_WRAP_CLAMP: return 5;
   default: return UINT_MAX;
   }
}

static bool native_sampler_border(struct native_screen *screen, const struct pipe_sampler_view *view,
                                  const struct pipe_sampler_state *sampler, unsigned index)
{
   /* Each entry has 128 uncompressed and 128 compressed 16-byte values.
    * The descriptor uses X8U24 or U8U8U8U8 and ordinary color data,
    * including FBCDC surfaces, uses the uncompressed format section.
    */
   bool depth = view->format == PIPE_FORMAT_Z24X8_UNORM || pvr_native_zs_float(view->format);
   int format_index = pvr_native_tpu_format(view->format);
   if (format_index < 0)
      return false;
   uint8_t *entry = (uint8_t *)screen->render.border.map + (index * 256 + format_index) * 16;
   uint32_t packed[4] = {0};
   union pipe_color_union color = sampler->border_color;
   if (depth) {
      util_format_pack_z_float(view->format, packed, color.f, 1);
   } else if (util_format_has_stencil(util_format_description(view->format))) {
      /* The sampled stencil component occupies a different byte in each
       * packed depth/stencil layout. Border colors use that same layout. */
      const uint8_t stencil = MIN2(color.ui[0], UINT8_MAX);
      util_format_pack_s_8uint(view->format, packed, &stencil, 1);
   } else {
      enum pipe_format format = util_format_linear(view->format);
      if (format == PIPE_FORMAT_Z16_UNORM)
         format = PIPE_FORMAT_R16_UNORM;
      if (format == PIPE_FORMAT_B8G8R8X8_UNORM)
         format = PIPE_FORMAT_B8G8R8A8_UNORM;
      if (format == PIPE_FORMAT_R8G8B8X8_UNORM)
         format = PIPE_FORMAT_R8G8B8A8_UNORM;
      util_format_pack_rgba(format, packed, &color, 1);
   }
   if (!memcmp(entry, packed, sizeof(packed)))
      return true;
   /* Earlier draws may still be using this stage and slot's border entry. */
   if (!native_finish_draws_locked(screen))
      return false;
   memcpy(entry, packed, sizeof(packed));
   return true;
}

static bool native_texel_buffer_state(const struct native_resource *buffer, enum pipe_format format,
                                       unsigned offset, unsigned count, const unsigned swizzle[4],
                                       uint32_t state[PVR_NATIVE_TEXTURE_STATE_DWORDS])
{
   if (!count)
      return false;
   const struct pvr_native_texture_info info = {
      .address = buffer->bo.address + offset,
      .format = format,
      .width = native_texel_buffer_width, .height = DIV_ROUND_UP(count, native_texel_buffer_width),
      .pitch = native_texel_buffer_width * util_format_get_blocksize(format),
      .levels = 1, .wrap_s = 2, .wrap_t = 2,
      .swizzle = {swizzle[0], swizzle[1], swizzle[2], swizzle[3]},
   };
   return pvr_native_encode_texture(state, &info);
}

static void native_filtered_texture_locked(struct native_screen *screen, struct native_resource *src,
                                           struct pvr_native_texture_info *info);

/* Shader specialization and the TPU descriptor must observe the same
 * immutable upload. Pending attachment writes and external views can
 * change the texels without passing through an ordinary CPU upload. */
static bool native_scalar_view(const struct native_screen *screen, const struct native_context *ctx,
                               const struct pipe_sampler_view *view, const struct pipe_sampler_state *sampler)
{
   if (!view || !sampler || !ctx->vs || !ctx->fs || ctx->gs || ctx->tcs || ctx->tes ||
       ctx->vs->info.writes_memory || ctx->fs->info.writes_memory ||
       sampler->compare_mode || (native_wrap(sampler->wrap_s) & 4) || (native_wrap(sampler->wrap_t) & 4) ||
       view->target != PIPE_TEXTURE_2D || view->is_tex2d_from_buf || view->u.tex.first_level ||
       view->u.tex.last_level || view->u.tex.first_layer || view->u.tex.last_layer)
      return false;
   const struct native_resource *tex = (const struct native_resource *)view->texture;
   if (!tex->scalar_revision || tex->scalar_revision != tex->revision || !tex->compression_header ||
       view->format != tex->base.format || tex->pending_clear || tex->texture_maps || tex->write_maps ||
       (screen->snapshot.active && screen->snapshot.owner == tex))
      return false;
#ifdef HAVE_POWERVR
   if (tex->shared || tex->scanout)
      return false;
#endif
   for (unsigned i = 0; i < ARRAY_SIZE(screen->render.batch.colors); i++)
      if (screen->render.batch.colors[i] == tex || ctx->color[i] == view->texture)
         return false;
   return true;
}

static bool native_texture_state(struct native_screen *screen, const struct native_context *ctx,
                                  const struct native_sampler_bindings *bindings, unsigned slot,
                                  uint32_t state[PVR_NATIVE_TEXTURE_STATE_DWORDS], bool weighted)
{
   const struct pipe_sampler_state *sampler = bindings->samplers[slot];
   const struct pipe_sampler_view *view = bindings->textures[slot];
   bool compute = bindings == &ctx->compute_samplers || bindings == &ctx->tcs_samplers;
   if (!view)
      return false;
   if (view->target == PIPE_BUFFER) {
      unsigned swizzle[] = {view->swizzle_r, view->swizzle_g, view->swizzle_b, view->swizzle_a};
      for (unsigned i = 0; i < ARRAY_SIZE(swizzle); i++) {
         swizzle[i] = native_sampler_swizzle(view->format, swizzle[i]);
         if (swizzle[i] == PIPE_SWIZZLE_0 || swizzle[i] == PIPE_SWIZZLE_1)
            swizzle[i] ^= 1;
      }
      unsigned count = native_texel_buffer_count(view->texture, view->format, view->u.buf.offset, view->u.buf.size);
      return native_texel_buffer_state((const struct native_resource *)view->texture, view->format,
                                       view->u.buf.offset, count, swizzle, state);
   }
   const struct pipe_sampler_state multisample_sampler = {
      .wrap_s = PIPE_TEX_WRAP_CLAMP_TO_EDGE, .wrap_t = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
      .min_mip_filter = PIPE_TEX_MIPFILTER_NONE,
   };
   if (view->texture->nr_samples > 1)
      sampler = &multisample_sampler;
   if (!sampler ||
       (!compute && view->texture == ctx->depth && ctx->dsa && ctx->dsa->depth_enabled) ||
       sampler->min_mip_filter > PIPE_TEX_MIPFILTER_NONE ||
       (sampler->compare_mode && view->format != PIPE_FORMAT_Z16_UNORM &&
        view->format != PIPE_FORMAT_Z24X8_UNORM && !pvr_native_zs_float(view->format)) ||
       !isfinite(sampler->lod_bias) ||
       sampler->reduction_mode ||
       (sampler->unnormalized_coords && view->target != PIPE_TEXTURE_RECT &&
        (view->texture->last_level || sampler->min_mip_filter != PIPE_TEX_MIPFILTER_NONE ||
         view->target != PIPE_TEXTURE_2D || sampler->wrap_s != PIPE_TEX_WRAP_CLAMP_TO_EDGE ||
         sampler->wrap_t != PIPE_TEX_WRAP_CLAMP_TO_EDGE ||
         sampler->min_img_filter != sampler->mag_img_filter)))
      return false;
   for (unsigned i = 0; i < ARRAY_SIZE(ctx->color); i++)
      if (!compute && view->texture == ctx->color[i])
         return false;
   struct native_resource *tex = (struct native_resource *)view->texture;
   if (tex->depth_compressed && (view->format != tex->base.format || view->target != PIPE_TEXTURE_2D) &&
       !native_make_depth_plain_locked(screen, tex))
      return false;
   if (util_format_is_depth_or_stencil(view->format) &&
       !native_resolve_depth_range(screen, tex, view->u.tex.first_level, view->u.tex.last_level,
                                  view->u.tex.first_layer, view->u.tex.last_layer))
      return false;
   bool snapshot = screen->snapshot.active && screen->snapshot.owner == tex && !compute;
   unsigned compression_header = snapshot ? screen->snapshot.compression_header : 0;
   if (compression_header && (view->format != tex->base.format || view->target != PIPE_TEXTURE_2D)) {
      /* Preserve alternate texture views through the original strided image. */
      if (!native_materialize_clear(screen, tex))
         return false;
      snapshot = false;
      compression_header = 0;
   }
   bool array = native_texture_is_array(view->target);
   bool cube_array = view->target == PIPE_TEXTURE_CUBE_ARRAY;
   bool cube = view->target == PIPE_TEXTURE_CUBE || cube_array;
   unsigned layers = array ? view->u.tex.last_layer - view->u.tex.first_layer + 1 : 0;
   bool one_dimensional = view->target == PIPE_TEXTURE_1D || view->target == PIPE_TEXTURE_1D_ARRAY;
#ifdef HAVE_POWERVR
   /* Raster draws acquire shared texture dependencies at submission. */
   if (compute && !native_wait_shared(tex, POLLIN))
      return false;
#endif
   unsigned last = view->u.tex.last_level - view->u.tex.first_level;
   /* A single accessible mip still uses the minification image filter when
    * shrinking. Allow a positive LOD below the nearest-mip transition. */
   const bool base_only = !last || sampler->min_mip_filter == PIPE_TEX_MIPFILTER_NONE;
   float lod_limit = base_only ? 0.25f : (float)last;
   float max_lod = CLAMP(sampler->max_lod, 0.0f, lod_limit);
   float min_lod = CLAMP(sampler->min_lod, 0, max_lod);
   bool cube_face = tex->base.target == PIPE_TEXTURE_CUBE && view->target == PIPE_TEXTURE_2D;
   size_t layer_offset = array || cube_face ? view->u.tex.first_layer * tex->image_layer_stride : 0;
   struct pvr_native_texture_info info = {
      .address = (snapshot ? screen->snapshot.bo.address + compression_header :
                            native_image_address(tex)) + layer_offset,
      .format = view->format,
      .width = tex->base.width0, .height = tex->base.height0,
      .pitch = compression_header ? 0 : tex->stride,
      .depth_slices = tex->base.target == PIPE_TEXTURE_3D ? tex->base.depth0 : 0,
      .samples = MAX2(tex->base.nr_samples, 1),
      .array_layers = cube_array ? layers / 6 : layers,
      .one_dimensional = one_dimensional,
      .base_level = view->u.tex.first_level, .levels = last + 1,
      .swizzle = {view->swizzle_r, view->swizzle_g, view->swizzle_b, view->swizzle_a},
      .wrap_s = native_wrap(sampler->wrap_s),
      .wrap_t = one_dimensional ? 0 : native_wrap(sampler->wrap_t),
      .wrap_r = tex->base.target == PIPE_TEXTURE_3D ? native_wrap(sampler->wrap_r) : 0,
      .min_lod = (unsigned)(min_lod * 64 + 0.5f), .max_lod = (unsigned)(max_lod * 64 + 0.5f),
      .max_anisotropy = sampler->max_anisotropy,
      .lod_bias = util_signed_fixed(CLAMP(sampler->lod_bias, -4095.0f / 256, 16.0f), 8),
      .twiddled = tex->twiddled || compression_header, .mipmapped = tex->base.last_level != 0,
      .cube = cube,
      .nonseamless_cube = cube && !sampler->seamless_cube_map,
      .fbc = compression_header ? PVR_NATIVE_FBC_8X8 : native_fbc_layout(tex),
      .unnormalized = sampler->unnormalized_coords,
      .min_linear = sampler->min_img_filter == PIPE_TEX_FILTER_LINEAR,
      .mag_linear = sampler->mag_img_filter == PIPE_TEX_FILTER_LINEAR,
      .mip_linear = !base_only && sampler->min_mip_filter == PIPE_TEX_MIPFILTER_LINEAR,
   };
   /* The TPU has an unsigned LOD range. A negative upper bound always
    * magnifies the base level, independently of the incoming derivatives. */
   if (sampler->max_lod < 0) {
      info.min_linear = info.mag_linear;
      info.mip_linear = false;
   }
   if (sampler->compare_mode) {
      /* A single depth texel is compared before applying the view swizzle. */
      info.swizzle[0] = PIPE_SWIZZLE_X;
      info.min_linear = info.mag_linear = info.mip_linear = false;
   }
   if ((info.wrap_s | info.wrap_t | info.wrap_r) & 4) {
      info.border_index = 1 + slot +
         (compute ? 2 * PVR_NATIVE_SAMPLERS :
          bindings == &ctx->fragment_samplers ? PVR_NATIVE_SAMPLERS :
          bindings == &ctx->geometry_samplers ? 3 * PVR_NATIVE_SAMPLERS : 0);
      if (!native_sampler_border(screen, view, sampler, info.border_index))
         return false;
   }
   for (unsigned i = 0; i < ARRAY_SIZE(info.swizzle); i++) {
      info.swizzle[i] = native_sampler_swizzle(view->format, info.swizzle[i]);
      if (info.swizzle[i] == PIPE_SWIZZLE_0 || info.swizzle[i] == PIPE_SWIZZLE_1)
         info.swizzle[i] ^= 1; /* Hardware encodes constant one before zero. */
   }
   if (!weighted && !snapshot && bindings == &ctx->fragment_samplers &&
       native_scalar_view(screen, ctx, view, sampler)) {
      info.address = tex->scalar_image.address;
      info.format = PIPE_FORMAT_R8_UNORM;
      info.pitch = 0;
      info.fbc = PVR_NATIVE_FBC_NONE;
      info.twiddled = true;
      for (unsigned i = 0; i < ARRAY_SIZE(info.swizzle); ++i)
         if (info.swizzle[i] <= PIPE_SWIZZLE_Z)
            info.swizzle[i] = PIPE_SWIZZLE_X;
   }
   if (weighted && !snapshot && view->format == tex->base.format)
      native_filtered_texture_locked(screen, tex, &info);
   return pvr_native_encode_texture(state, &info) &&
          (util_format_is_depth_or_stencil(view->format) || snapshot || native_materialize_clear(screen, tex));
}

static void native_gather_sampler(uint32_t *out, const uint32_t *texture_state)
{
   const unsigned offset = PVR_NATIVE_SAMPLER_SHARED - PVR_NATIVE_TEXTURE_SHARED;
   memcpy(out, texture_state + offset, PVR_NATIVE_SAMPLER_STATE_DWORDS * sizeof(*out));
   /* Rogue RAW mode returns four neighbors when both filters are linear. */
   out[1] = (out[1] & ~BITFIELD_RANGE(4, 5)) | BITFIELD_BIT(4) | BITFIELD_BIT(6);
}

static bool native_texture_metadata(const struct native_sampler_bindings *bindings,
                                          uint32_t mask, uint32_t *strides)
{
   u_foreach_bit(slot, mask) {
      const struct pipe_sampler_view *view = bindings->textures[slot];
      if (!view)
         return false;
      const struct native_resource *resource = (const struct native_resource *)view->texture;
      if (view->target == PIPE_BUFFER)
         *strides++ = native_texel_buffer_count(&resource->base, view->format, view->u.buf.offset, view->u.buf.size);
      else if (native_texture_is_array(view->target))
         *strides++ = resource->image_layer_stride;
      else
         return false;
   }
   return true;
}

static unsigned native_vertex_streams(const struct native_context *ctx,
                                       const struct pipe_draw_start_count_bias *draw,
                                       unsigned instances, unsigned start_instance, unsigned draw_instance,
                                       uint64_t zero_address, bool *robust_fetch,
                                       struct pvr_native_vertex_stream streams[PVR_NATIVE_VERTEX_STREAMS],
                                       const struct native_resource *owners[PVR_NATIVE_VERTEX_STREAMS])
{
   const struct native_vertex_elements *ve = ctx->elements;
   unsigned count = 0;
   unsigned last_buffer = PVR_NATIVE_VERTEX_STREAMS;
   for (unsigned i = 0; i < ve->count; i++) {
      unsigned buffer = ve->attrs[i].buffer;
      const struct native_resource *res = (const struct native_resource *)ctx->vertices[buffer];
      if (!res)
         return 0;
      unsigned stride = ve->attrs[i].stride;
      unsigned dwords = ve->attrs[i].dwords;
      unsigned divisor = stride ? ve->attrs[i].divisor : 0;
      uint64_t first_index = divisor ? start_instance : draw->start;
      unsigned last_relative_index = divisor ? (instances - 1) / divisor : draw->count - 1;
      /* Each replay is a single hardware instance. Resolve its logical
       * instance-rate attribute before the PDS starts its counter at zero. */
      bool replay_attribute = divisor && draw_instance;
      if (replay_attribute) {
         assert(instances == 1);
         first_index += draw_instance / divisor;
      }
      uint64_t first = (uint64_t)ctx->vertex_offset[buffer] + ve->attrs[i].offset + (uint64_t)first_index * stride;
      uint64_t end = first + (uint64_t)last_relative_index * stride + dwords * 4;
      if (end > res->base.width0 && !zero_address)
         return 0;
      unsigned size = first < res->base.width0 ? res->base.width0 - first : 0;
      uint64_t address = size >= dwords * 4 ? res->bo.address + first : zero_address;
      if (replay_attribute)
         stride = divisor = 0;
      if (size < dwords * 4) {
         /* No complete attribute is available at any index. */
         size = dwords * 4;
         stride = divisor = 0;
      }
      *robust_fetch |= end > res->base.width0;
      if (!zero_address && buffer == last_buffer && streams[count - 1].stride == stride &&
          streams[count - 1].divisor == divisor &&
          streams[count - 1].address + streams[count - 1].dwords * 4 == address &&
          (streams[count - 1].dwords + dwords) * 4 <= stride)
         streams[count - 1].dwords += dwords;
      else {
         owners[count] = res;
         streams[count++] = (struct pvr_native_vertex_stream){address, stride, dwords, divisor, size};
      }
      last_buffer = buffer;
   }
   return count;
}

/* Only bitwise-identical vertices are coalesced. Index order keeps the
 * original primitive order and the original provoking vertex.
 */
static unsigned native_index_repeated_vertices(uint8_t *packed, unsigned vertices,
                                               unsigned stride, uint32_t *indices)
{
   unsigned slots = util_next_power_of_two(vertices * 2);
   uint32_t *table = calloc(slots, sizeof(*table));
   if (!table)
      return vertices;
   unsigned unique = 0;
   for (unsigned v = 0; v < vertices; v++) {
      const uint8_t *src = packed + v * stride;
      unsigned slot = _mesa_hash_data(src, stride) & (slots - 1);
      while (table[slot] && memcmp(src, packed + (table[slot] - 1) * stride, stride))
         slot = (slot + 1) & (slots - 1);
      if (!table[slot]) {
         table[slot] = v + 1;
         indices[v] = unique++;
      } else {
         indices[v] = indices[table[slot] - 1];
      }
   }
   free(table);
   unsigned index_size = unique <= UINT16_MAX + 1u ? sizeof(uint16_t) : sizeof(*indices);
   if (unique > vertices * 3 / 4 ||
       align((size_t)unique * stride, 64) + (size_t)vertices * index_size >= (size_t)vertices * stride)
      return vertices;
   for (unsigned v = 0, next = 0; next < unique; v++) {
      if (indices[v] == next) {
         memmove(packed + next * stride, packed + v * stride, stride);
         next++;
      }
   }
   return unique;
}

/* Limit the working set of a long indexed stream. When an old vertex is
 * reused far from its original storage, emit an identical nearby copy.
 * Index positions, primitive order, and provoking vertices are unchanged. */
static unsigned
native_localize_vertex_fetch(uint8_t *packed, unsigned unique, unsigned vertices,
                             unsigned stride, uint32_t *indices, bool allow_split)
{
   if (unique >= vertices || unique >= UINT16_MAX + 1u ||
       (size_t)unique * stride < 256 * 1024 || unique > vertices / 2)
      return unique;
   uint32_t *last = malloc((size_t)unique * sizeof(*last));
   if (!last)
      return unique;
   const unsigned segment = UINT16_MAX + 1u;
   unsigned distance = MAX2(64u, (allow_split ? 24 : 96) * 1024 / stride);
   unsigned total;
   do {
      /* Immediately before crossing the segment boundary a triangle may
       * reference two earlier vertices. Reserve the entire reuse window
       * in the second base range, including these two index positions. */
      unsigned limit = allow_split ?
         MIN3(unique * 4, vertices - vertices / 4, 2 * segment - distance - 3) :
         MIN2(unique * 2, segment);
      memset(last, 0xff, (size_t)unique * sizeof(*last));
      total = 0;
      for (unsigned v = 0; v < vertices && total <= limit; v++) {
         unsigned id = indices[v];
         if (last[id] == UINT32_MAX || total - last[id] > distance)
            last[id] = total++;
      }
      if (total <= limit)
         break;
      distance *= 2;
   } while (distance < unique);
   if (distance >= unique || total < unique + unique / 8) {
      free(last);
      return unique;
   }

   uint8_t *local = malloc((size_t)total * stride);
   if (!local) {
      free(last);
      return unique;
   }
   memset(last, 0xff, (size_t)unique * sizeof(*last));
   unsigned next = 0;
   for (unsigned v = 0; v < vertices; v++) {
      unsigned id = indices[v];
      if (last[id] == UINT32_MAX || next - last[id] > distance) {
         memcpy(local + (size_t)next * stride, packed + (size_t)id * stride, stride);
         last[id] = next++;
      }
      indices[v] = last[id];
   }
   assert(next == total);
   memcpy(packed, local, (size_t)total * stride);
   free(local);
   free(last);
   return total;
}

/* A zero stride lets PDS fetch one value for every invocation. Prove
 * constant components across the entire deduplicated mesh, preserving raw
 * bits and the original register order for every vertex format. */
static size_t native_vertex_storage_layout(struct native_vertex_cache *cache,
                                           const uint32_t *packed, unsigned vertices,
                                           unsigned words, bool indexed)
{
   uint64_t constant = 0;
   if (indexed && vertices >= 1024 && words <= 64) {
      for (unsigned w = 0; w < words; w++) {
         unsigned v = 1;
         while (v < vertices && packed[v * words + w] == packed[w])
            v++;
         if (v == vertices)
            constant |= BITFIELD64_BIT(w);
      }
   }
   cache->invariant_words = constant;
   if (constant)
      memcpy(cache->first_vertex, packed, words * sizeof(uint32_t));
   size_t size = 0;
   cache->output_count = 0;
   if (constant && util_bitcount64(constant) * 2 >= words) {
      for (unsigned start = 0; start < words;) {
         bool fixed = constant & BITFIELD64_BIT(start);
         unsigned end = start + 1;
         while (end < words && !!(constant & BITFIELD64_BIT(end)) == fixed)
            end++;
         if (cache->output_count == ARRAY_SIZE(cache->output))
            break;
         unsigned len = end - start;
         size = align(size, 64);
         cache->output[cache->output_count++] = (struct pvr_native_vertex_stream){
            .address = size, .stride = fixed ? 0 : len * 4, .dwords = len,
         };
         size += (size_t)len * 4 * (fixed ? 1 : vertices);
         if (end == words)
            return size;
         start = end;
      }
   }
   cache->output_count = 1;
   cache->output[0] = (struct pvr_native_vertex_stream){.stride = words * 4, .dwords = words};
   return (size_t)vertices * words * 4;
}

/* The deduplicator numbers vertices on first use. Keep whole triangles in
 * order and use a second base only when its entire suffix fits in 16 bits. */
static struct pvr_native_index_split
native_split_triangle_indices(const uint32_t *indices, unsigned count)
{
   unsigned first = 0;
   while (first < count && indices[first] <= UINT16_MAX)
      first++;
   first -= first % 3;
   if (!first || first == count)
      return (struct pvr_native_index_split){0};
   uint32_t low = UINT32_MAX, high = 0;
   for (unsigned i = first; i < count; i++) {
      low = MIN2(low, indices[i]);
      high = MAX2(high, indices[i]);
      if (high - low > UINT16_MAX)
         return (struct pvr_native_index_split){0};
   }
   return (struct pvr_native_index_split){.first_count = first, .second_base = low};
}

static bool native_upload_packed_vertices(struct native_screen *screen, unsigned vertices,
                                          unsigned stride, unsigned count,
                                          const struct pvr_native_vertex_stream *streams,
                                          const struct native_resource *const *owners)
{
   struct native_vertex_cache *cache = &screen->vertex_cache;
   const size_t size = (size_t)vertices * stride;
   uint8_t *packed = malloc(size + vertices * sizeof(uint32_t));
   if (!packed)
      return false;

   unsigned offset = 0;
   for (unsigned i = 0; i < count; i++) {
      const struct native_resource *res = owners[i];
      const uint8_t *src = (const uint8_t *)res->bo.map + (streams[i].address - res->bo.address);
      unsigned bytes = streams[i].dwords * 4;
      for (unsigned v = 0; v < vertices; v++)
         memcpy(packed + offset + v * stride, src + v * (size_t)streams[i].stride, bytes);
      offset += bytes;
   }

   uint32_t *indices = (uint32_t *)(packed + size);
   unsigned unique = native_index_repeated_vertices(packed, vertices, stride, indices);
   unique = native_localize_vertex_fetch(packed, unique, vertices, stride, indices,
                                         cache->allow_split && vertices % 3 == 0);
   cache->unique = unique;
   cache->split = (struct pvr_native_index_split){0};
   cache->invariant_words = 0;
   if (count == 1 && unique == vertices) {
      cache->output_count = 0;
      cache->index_size = 0;
      cache->index_offset = 0;
      free(packed);
      return true;
   }
   size_t vertex_bytes = native_vertex_storage_layout(cache, (const uint32_t *)packed,
                                                       unique, stride / 4, unique < vertices);
   size_t index_offset = unique < vertices ? align(vertex_bytes, 64) : 0;
   unsigned index_size = unique <= UINT16_MAX + 1u ? sizeof(uint16_t) : sizeof(*indices);
   if (cache->allow_split && index_offset && index_size == sizeof(uint32_t) && vertices % 3 == 0) {
      cache->split = native_split_triangle_indices(indices, vertices);
      if (cache->split.first_count)
         index_size = sizeof(uint16_t);
   }
   size_t index_bytes = (size_t)vertices * index_size;
   size_t bytes = align(index_offset ? index_offset + index_bytes : size, page_size);
   bool ok = true;
   if (!cache->bo.map || cache->bo.size < bytes) {
      uint64_t old_address = cache->bo.address;
      size_t old_size = cache->bo.size;
      ok = !pvr_native_bo_destroy(screen->fd, screen->vm, &cache->bo);
      if (ok) {
         if (old_address)
            util_vma_heap_free(&screen->general, old_address, old_size);
         uint64_t address = util_vma_heap_alloc(&screen->general, bytes, page_size);
         ok = address && !pvr_native_bo_create(screen->fd, screen->vm, address, bytes,
                                               DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS, &cache->bo);
         if (address && !ok)
            util_vma_heap_free(&screen->general, address, bytes);
      }
   }
   if (ok) {
      unsigned source_offset = 0;
      for (unsigned i = 0; i < cache->output_count; i++) {
         struct pvr_native_vertex_stream *stream = &cache->output[i];
         uint8_t *dst = (uint8_t *)cache->bo.map + stream->address;
         unsigned len = stream->dwords * 4;
         if (stream->stride == stride) {
            memcpy(dst, packed, vertex_bytes);
         } else {
            unsigned entries = stream->stride ? unique : 1;
            for (unsigned v = 0; v < entries; v++)
               memcpy(dst + (size_t)v * len, packed + (size_t)v * stride + source_offset, len);
         }
         source_offset += len;
         stream->address += cache->bo.address;
      }
      if (index_offset) {
         uint8_t *dst = (uint8_t *)cache->bo.map + index_offset;
         if (index_size == sizeof(uint16_t)) {
            uint16_t *short_indices = (uint16_t *)dst;
            unsigned first = cache->split.first_count ? cache->split.first_count : vertices;
            for (unsigned v = 0; v < first; v++)
               short_indices[v] = indices[v];
            for (unsigned v = first; v < vertices; v++)
               short_indices[v] = indices[v] - cache->split.second_base;
         } else {
            memcpy(dst, indices, index_bytes);
         }
      }
      cache->index_offset = index_offset;
      cache->index_size = index_offset ? index_size : 0;
   }
   free(packed);
   return ok;
}

/* Export takes the screen lock and drains pending draws before exposing a
 * resource. A private buffer therefore cannot acquire a foreign producer
 * while a batch using its current storage is being assembled. */
static bool native_private_buffer(const struct native_resource *res)
{
   if (!res || res->base.target != PIPE_BUFFER ||
       (res->base.bind & (PIPE_BIND_SHARED | PIPE_BIND_SCANOUT | PIPE_BIND_DISPLAY_TARGET)))
      return false;
#ifdef HAVE_POWERVR
   if (res->shared || res->scanout)
      return false;
#endif
   return true;
}

static bool native_stable_buffer(const struct native_resource *res)
{
   return (res->base.usage == PIPE_USAGE_IMMUTABLE || res->base.usage == PIPE_USAGE_DEFAULT) &&
          !(res->base.flags & (PIPE_RESOURCE_FLAG_MAP_PERSISTENT | PIPE_RESOURCE_FLAG_MAP_COHERENT)) &&
          !(res->base.bind & (PIPE_BIND_SHARED | PIPE_BIND_SCANOUT)) && !res->write_maps;
}

static void native_vertex_constants(const struct native_vertex_cache *cache,
                                    const struct native_vertex_elements *ve,
                                    unsigned vertices, unsigned count,
                                    const struct pvr_native_vertex_stream *streams,
                                    const struct native_resource *const *owners,
                                    struct pvr_native_vertex_constants *out)
{
   if (!cache->packed || !cache->invariant_words || vertices != cache->vertices ||
       count != cache->count)
      return;
   for (unsigned i = 0; i < count; i++) {
      if (!native_stable_buffer(owners[i]) || owners[i]->revision != cache->revisions[i] ||
          streams[i].address != cache->streams[i].address ||
          streams[i].stride != cache->streams[i].stride || streams[i].dwords != cache->streams[i].dwords)
         return;
#ifdef HAVE_POWERVR
      if (owners[i]->shared || owners[i]->scanout)
         return;
#endif
   }
   unsigned word = 0;
   for (unsigned i = 0; i < ve->count; i++) {
      unsigned n = ve->attrs[i].dwords;
      enum pipe_format fmt = ve->formats[VERT_ATTRIB_GENERIC0 + i];
      unsigned fixed = (cache->invariant_words >> word) & BITFIELD_MASK(n);
      if (fixed &&
          (fmt == PIPE_FORMAT_R32_FLOAT || fmt == PIPE_FORMAT_R32G32_FLOAT ||
           fmt == PIPE_FORMAT_R32G32B32_FLOAT || fmt == PIPE_FORMAT_R32G32B32A32_FLOAT)) {
         out->mask |= BITFIELD_BIT(i);
         /* Float vertex fetch supplies missing channels as (0,0,0,1). */
         out->components[i] = fixed | (0xf & ~BITFIELD_MASK(n));
         for (unsigned c = 0; c < n; c++)
            if (fixed & BITFIELD_BIT(c))
               out->value[i][c] = cache->first_vertex[word + c];
         if (n < 4)
            out->value[i][3] = fui(1.0f);
      }
      word += n;
   }
}

static unsigned native_pack_vertex_streams(struct native_screen *screen, unsigned vertices,
                                           unsigned dwords, unsigned count,
                                           struct pvr_native_vertex_stream *streams,
                                           const struct native_resource *const *owners,
                                           uint64_t *indices, unsigned *index_size,
                                           struct pvr_native_index_split *split)
{
   enum { max_pack_bytes = 32 * 1024 * 1024 };
   size_t size = (size_t)vertices * dwords * 4;
   if (!count || vertices < 64 || size > max_pack_bytes)
      return count;
   struct native_vertex_cache *cache = &screen->vertex_cache;
   bool match = cache->count == count && cache->vertices == vertices && cache->allow_split == !!split;
   for (unsigned i = 0; i < count; i++) {
      const struct native_resource *res = owners[i];
      if (!native_stable_buffer(res))
         return count;
      match &= cache->revisions[i] == res->revision &&
               cache->streams[i].address == streams[i].address &&
               cache->streams[i].stride == streams[i].stride &&
               cache->streams[i].dwords == streams[i].dwords;
   }
   if (!match) {
      free(cache->cull);
      cache->cull = NULL;
      cache->bounds_ready = false;
      cache->count = count;
      cache->vertices = vertices;
      cache->allow_split = !!split;
      cache->packed = false;
      for (unsigned i = 0; i < count; i++) {
         cache->streams[i] = streams[i];
         cache->revisions[i] = owners[i]->revision;
      }
      return count;
   }
   /* Pack stable streams only after observing a repeated draw. A mapped
    * write changes the revision before Gallium can use the data again.
    */
   if (!cache->packed) {
      /* Immutable cache hits are safe while older draws run. Updating the
       * packed BO must wait until all of its queued readers retire. */
      if (!native_finish_draws_locked(screen))
         return count;
      cache->packed = native_upload_packed_vertices(screen, vertices, dwords * 4, count, streams, owners);
      if (!cache->packed)
         return count;
   }
   if (cache->index_size) {
      *indices = cache->bo.address + cache->index_offset;
      *index_size = cache->index_size;
      if (split)
         *split = cache->split;
   } else if (!cache->output_count) {
      return count;
   }
   memcpy(streams, cache->output, cache->output_count * sizeof(*streams));
   return cache->output_count;
}

static bool native_draw_failure(const char *reason)
{
   fprintf(stderr, "PowerVR native draw rejected: %s\n", reason);
   return false;
}

static bool native_shader_layout(struct native_shader_pair *pair,
                                  const struct native_vertex_elements *ve,
                                  unsigned vertex_dwords, unsigned fragment_dwords)
{
   const pco_data *vs = pco_shader_data(pair->vs);
   const pco_data *fs = pco_shader_data(pair->fs);
   const pco_data *raster = pair->gs ? pco_shader_data(pair->gs) : vs;
   unsigned varyings = raster->vs.f32_smooth + raster->vs.f32_flat + raster->vs.f32_npc;
   unsigned vsize = pco_shader_binary_size(pair->vs);
   unsigned fsize = pco_shader_binary_size(pair->fs);
   unsigned gsize = pco_shader_binary_size(pair->gs);
   const struct pvr_native_shader_resources *resources = &pair->resources;
   unsigned fragment_ubo_dwords = util_bitcount(resources->fragment_ubos) * PVR_NATIVE_UBO_DESCRIPTOR_DWORDS;
   unsigned shared = resources->textures.fragment || fragment_dwords || fragment_ubo_dwords ||
                     resources->fragment_ssbos || resources->fragment_image_end ?
      pvr_native_fragment_constant_base(util_last_bit(resources->textures.fragment)) +
      fragment_dwords + fragment_ubo_dwords + util_bitcount(resources->arrays.fragment) :
      (resources->depth_clamp ? 3 : 1);
   unsigned vertex_shared = resources->textures.vertex ? align(vertex_dwords, 4) +
      util_last_bit(resources->textures.vertex) * PVR_NATIVE_TEXTURE_STATE_DWORDS : vertex_dwords;
   vertex_shared += util_bitcount(resources->vertex_ubos) * PVR_NATIVE_UBO_DESCRIPTOR_DWORDS;
   vertex_shared += util_bitcount(resources->arrays.vertex);
   if (resources->gathers.vertex)
      vertex_shared = align(vertex_shared, 4) +
         util_bitcount(resources->gathers.vertex) * PVR_NATIVE_SAMPLER_STATE_DWORDS;
   if (resources->gathers.fragment)
      shared = align(shared, 4) +
         util_bitcount(resources->gathers.fragment) * PVR_NATIVE_SAMPLER_STATE_DWORDS;
   if (resources->vertex_ssbos)
      vertex_shared = align(vertex_shared, 4) + PVR_NATIVE_SSBO_DWORDS;
   if (resources->fragment_ssbos)
      shared = align(shared, 4) + PVR_NATIVE_SSBO_DWORDS;
   if (resources->vertex_image_end)
      vertex_shared = resources->vertex_image_end;
   if (resources->fragment_image_end)
      shared = resources->fragment_image_end;
   const pco_range front_face = fs->common.sys_vals[SYSTEM_VALUE_FRONT_FACE];
   if (front_face.count) {
      if (front_face.count != 1 || front_face.start != shared)
         return false;
      shared++;
   }
   if (fs->fs.blend_consts.count) {
      if (fs->fs.blend_consts.start != shared ||
          fs->fs.blend_consts.count != PVR_NATIVE_BLEND_CONSTANT_DWORDS)
         return false;
      shared += PVR_NATIVE_BLEND_CONSTANT_DWORDS;
   }
   if (fs->fs.tile_buffers.count) {
      shared = ALIGN_POT(shared, 2);
      if (fs->fs.tile_buffers.start != shared || fs->fs.tile_buffers.count > PVR_NATIVE_TILE_ADDRESS_DWORDS)
         return false;
      shared += fs->fs.tile_buffers.count;
   }
   const pco_range spill = fs->common.spill_info;
   if (spill.count) {
      if (spill.count != PVR_NATIVE_SPILL_DWORDS || spill.start != shared)
         return false;
      shared += spill.count;
   }
   const pco_range fragment_scratch = fs->common.scratch_info;
   if (fragment_scratch.count) {
      if (fragment_scratch.count != PVR_NATIVE_SPILL_DWORDS || fragment_scratch.start != shared)
         return false;
      shared += fragment_scratch.count;
   }
   const pco_range literals = fs->common.fs_literals;
   const pco_range vertex_spill = vs->common.spill_info;
   if (vertex_spill.count) {
      if (vertex_spill.count != PVR_NATIVE_SPILL_DWORDS || vertex_spill.start != vertex_shared)
         return false;
      vertex_shared += vertex_spill.count;
   }
   const pco_range vertex_scratch = vs->common.scratch_info;
   if (vertex_scratch.count) {
      if (vertex_scratch.count != PVR_NATIVE_SPILL_DWORDS || vertex_scratch.start != vertex_shared)
         return false;
      vertex_shared += vertex_scratch.count;
   }
   const pco_range vertex_literals = vs->common.fs_literals;
   if (!vsize || vsize > large_usc_slot_size || !fsize || fsize > large_usc_slot_size ||
       (pair->gs && (!gsize || gsize > large_usc_slot_size)) ||
       vs->common.vtxins != ve->dwords + (pair->gs != NULL) +
                                         vs->common.sys_vals[SYSTEM_VALUE_VERTEX_ID].count +
                                         vs->common.sys_vals[SYSTEM_VALUE_INSTANCE_ID].count ||
       vertex_literals.count > PCO_DEFAULT_LITERAL_DWORDS ||
       (vertex_literals.count && vertex_literals.start != vertex_shared) ||
       (vs->vs.uniform_results.count &&
        vs->vs.uniform_results.start != vertex_shared + vertex_literals.count) ||
       vs->common.shareds != vertex_shared + vertex_literals.count + vs->vs.uniform_results.count ||
       literals.count > PVR_NATIVE_FRAGMENT_LITERAL_DWORDS || (literals.count && literals.start != shared) ||
       fs->common.shareds != shared + literals.count ||
       varyings > PVR_NATIVE_SMOOTH_COMPONENTS ||
       fs->common.coeffs != (varyings + fs->fs.uses.z + fs->fs.uses.w + 2 * fs->fs.uses.pntc) * 4) {
      if (debug_get_bool_option("PVR_NATIVE_DUMP_NIR", false))
         fprintf(stderr, "PowerVR shader layout: code %u/%u bytes, shared %u/%u expected %u/%u, "
                 "vertex inputs %u expected %u, varying components %u coefficients %u\n",
                 vsize, fsize, vs->common.shareds, fs->common.shareds,
                 vertex_shared + vertex_literals.count, shared + literals.count,
                 vs->common.vtxins, ve->dwords, varyings, fs->common.coeffs);
      return false;
   }
   unsigned offset = 0;
   for (unsigned i = 0; i < ve->count; i++) {
      unsigned slot = VERT_ATTRIB_GENERIC0 + i;
      unsigned count = ve->attrs[i].dwords;
      if (vs->vs.attribs[slot].start != offset || vs->vs.attribs[slot].count != count)
         return false;
      offset += count;
   }
   pair->has_loops = pco_get_pvr_stats(pair->vs).rogue.loop_count ||
                     (pair->gs && pco_get_pvr_stats(pair->gs).rogue.loop_count) ||
                     pco_get_pvr_stats(pair->fs).rogue.loop_count;
   pair->bounded_geometry_replay = pair->has_loops && pair->resources.bounded_geometry_replay &&
      !pco_get_pvr_stats(pair->vs).rogue.loop_count && !pco_get_pvr_stats(pair->fs).rogue.loop_count;
   pair->vs_hash = _mesa_hash_data(pco_shader_binary_data(pair->vs), vsize);
   pair->fs_hash = _mesa_hash_data(pco_shader_binary_data(pair->fs), fsize);
   return true;
}

static struct native_shader_variant *native_shader_variant(struct native_context *ctx,
                                                            bool halfz, bool points, bool flip_point_coord, bool stippled,
                                                            bool geometry_query, bool ordered_xfb, bool layered, bool depth_clamp,
                                                            float fixed_point_size, unsigned vd, unsigned fd,
                                                            const struct pvr_native_color_layout *color,
                                                            int texture_alpha, bool normalized_samples,
                                                            struct pvr_native_sampler_modes sampler_modes,
                                                            uint32_t single_level_filter,
                                                            const struct pvr_native_shadow_state *shadow,
                                                            struct pvr_native_filter_draw_key filter)
{
   unsigned index = 0;
   struct native_shader_variant *variant = NULL;
   for (; index < ARRAY_SIZE(ctx->variants); index++) {
      variant = ctx->variants[index];
      if (!variant || (variant->vs == ctx->vs && variant->gs == ctx->gs && variant->fs == ctx->fs &&
          variant->elements == ctx->elements && variant->blend == ctx->blend &&
          !memcmp(variant->color_formats, color->formats, sizeof(variant->color_formats)) &&
          variant->samples == color->samples && variant->sample_mask == color->sample_mask &&
          variant->ignore_sample_mask_out == color->ignore_sample_mask_out &&
          variant->vertex_dwords == vd && variant->fragment_dwords == fd &&
          variant->texture_alpha == texture_alpha && variant->normalized_samples == normalized_samples &&
          !memcmp(&variant->sampler_modes, &sampler_modes, sizeof(sampler_modes)) &&
          variant->single_level_filter == single_level_filter &&
          !memcmp(&variant->shadow, shadow, sizeof(*shadow)) &&
          variant->halfz == halfz && variant->points == points &&
          variant->geometry_query == geometry_query && variant->ordered_xfb == ordered_xfb &&
          variant->layered == layered &&
          variant->depth_clamp == depth_clamp &&
          variant->flip_point_coord == flip_point_coord && variant->stippled == stippled &&
          variant->fixed_point_size == fixed_point_size &&
          variant->filter.varying == filter.varying &&
          variant->filter.point_unit == filter.point_unit &&
          variant->filter.box_mode == filter.box_mode &&
          variant->filter.render_only == filter.render_only &&
          variant->filter.extent[0] == filter.extent[0] &&
          variant->filter.extent[1] == filter.extent[1]))
         break;
   }
   if (index == ARRAY_SIZE(ctx->variants)) {
      variant = ctx->variants[--index];
      native_free_shader_pair(&variant->compiled);
      native_free_mesh_pairs(variant);
      variant->mesh_parent = NULL;
      native_free_shader_pair(&variant->specialized);
      native_free_shader_pair(&variant->refined);
      native_free_fragment_pairs(variant);
   } else if (!variant) {
      variant = malloc(sizeof(*variant));
      if (!variant)
         return NULL;
   } else {
      goto promote;
   }
   *variant = (struct native_shader_variant){
      .vs = ctx->vs, .gs = ctx->gs, .fs = ctx->fs, .elements = ctx->elements, .blend = ctx->blend,
      .vertex_dwords = vd, .fragment_dwords = fd, .halfz = halfz, .points = points,
      .flip_point_coord = flip_point_coord, .stippled = stippled, .fixed_point_size = fixed_point_size, .texture_alpha = texture_alpha,
      .normalized_samples = normalized_samples, .geometry_query = geometry_query,
      .ordered_xfb = ordered_xfb, .layered = layered,
      .sampler_modes = sampler_modes, .single_level_filter = single_level_filter, .shadow = *shadow, .depth_clamp = depth_clamp,
      .samples = color->samples, .sample_mask = color->sample_mask, .filter = filter,
      .ignore_sample_mask_out = color->ignore_sample_mask_out,
   };
   memcpy(variant->color_formats, color->formats, sizeof(variant->color_formats));

promote:
   memmove(&ctx->variants[1], &ctx->variants[0], index * sizeof(variant));
   return ctx->variants[0] = variant;
}

/* Whether the pair last selected for this variant is selected again for
 * other vertex default uniform values, with no observation of vertex values
 * still pending. A specialized pair stays selected while the new values
 * match its known vertex words, which *known then points to. */
static bool native_pair_vertex_constraint(const struct native_context *ctx,
                                          const struct native_shader_pair *pair,
                                          const struct pvr_native_constant_stage **known)
{
   const struct native_shader_variant *variant = ctx->variants[0];
   *known = NULL;
   if (!variant)
      return false;
   if (pair == &variant->compiled)
      return variant->uniform_observations >= 3 && !variant->specialized.vs;
   if (pair != &variant->specialized && pair != &variant->refined)
      return false;
   *known = &variant->specialization.vertex;
   return true;
}

static void native_shadow_key(const struct native_sampler_bindings *bindings,
                              uint16_t key[PVR_NATIVE_SAMPLERS])
{
   native_foreach_texture(i, bindings) {
      const struct pipe_sampler_state *sampler = bindings->samplers[i];
      const struct pipe_sampler_view *view = bindings->textures[i];
      if (sampler && sampler->compare_mode && view)
         key[i] = sampler->compare_func | view->swizzle_r << 3 | view->swizzle_g << 6 |
                  view->swizzle_b << 9 | view->swizzle_a << 12 |
                  (pvr_native_zs_float(view->format) << 15);
   }
}

/* Read the bindings directly, since internal draws replace them as a whole.
 * Unused samplers keep their bit, so rebinding them cannot add a variant. */
static uint32_t native_lod_bias_mask(const struct native_sampler_bindings *bindings,
                                     const nir_shader *shader)
{
   uint32_t mask = UINT32_MAX;
   if (!shader)
      return mask;
   u_foreach_bit(i, shader->info.samplers_used[0] & BITFIELD_MASK(PVR_NATIVE_SAMPLERS)) {
      const struct pipe_sampler_state *sampler = bindings->samplers[i];
      if (sampler && sampler->lod_bias == 0.0f)
         mask &= ~BITFIELD_BIT(i);
   }
   return mask;
}

static uint32_t native_single_level_filter_mask(const struct native_sampler_bindings *bindings)
{
   uint32_t mask = 0;
   native_foreach_texture(i, bindings) {
      const struct pipe_sampler_view *view = bindings->textures[i];
      const struct pipe_sampler_state *sampler = bindings->samplers[i];
      if (!view || !sampler || view->target != PIPE_TEXTURE_2D || view->is_tex2d_from_buf ||
          view->texture->target != PIPE_TEXTURE_2D || view->texture->nr_samples > 1 ||
          view->u.tex.first_level != view->u.tex.last_level ||
          !util_format_is_unorm(view->format) ||
          sampler->min_mip_filter != PIPE_TEX_MIPFILTER_NONE ||
          sampler->min_img_filter != sampler->mag_img_filter ||
          (sampler->min_img_filter != PIPE_TEX_FILTER_NEAREST &&
           sampler->min_img_filter != PIPE_TEX_FILTER_LINEAR) ||
          sampler->max_anisotropy > 1 || sampler->compare_mode || sampler->unnormalized_coords)
         continue;

      mask |= BITFIELD_BIT(i);
   }
   return mask;
}

static bool native_alpha_without_border(enum pipe_tex_wrap wrap)
{
   return wrap == PIPE_TEX_WRAP_CLAMP_TO_EDGE ||
          wrap == PIPE_TEX_WRAP_REPEAT || wrap == PIPE_TEX_WRAP_MIRROR_REPEAT;
}

static bool native_samples_opaque_alpha(const struct pipe_sampler_view *view,
                                        const struct pipe_sampler_state *sampler)
{
   const struct native_resource *res = (const struct native_resource *)view->texture;
   if (res->texture_maps || res->pending_clear ||
       view->format != res->base.format || view->swizzle_a != PIPE_SWIZZLE_W ||
       view->target != PIPE_TEXTURE_2D || view->is_tex2d_from_buf ||
       view->u.tex.first_level > view->u.tex.last_level ||
       view->u.tex.last_level > res->base.last_level ||
       view->u.tex.first_layer || view->u.tex.last_layer ||
       !sampler || sampler->compare_mode ||
       !native_alpha_without_border(sampler->wrap_s) ||
       !native_alpha_without_border(sampler->wrap_t))
      return false;
#ifdef HAVE_POWERVR
   if (res->shared || res->scanout)
      return false;
#endif
   unsigned levels = BITFIELD_RANGE(view->u.tex.first_level,
                                    view->u.tex.last_level - view->u.tex.first_level + 1);
   return (native_opaque_alpha_levels(res) & levels) == levels;
}

static struct native_shader_pair *native_select_shader_pair(struct native_screen *screen,
                                                                  struct native_context *ctx,
                                                                  bool halfz, enum pvr_native_topology topology, bool depth_clamp,
                                                                  const struct pvr_native_color_layout *color,
                                                                  const uint32_t *vertex,
                                                                  const uint32_t *fragment,
                                                                  struct pvr_native_filter_draw_key filter)
{
   const struct native_vertex_elements *ve = ctx->elements ? ctx->elements : &native_empty_elements;
   unsigned vd = ctx->vertex_uniforms.dwords, fd = ctx->fragment_uniforms.dwords;
   unsigned inline_vd = vd <= PVR_NATIVE_VERTEX_CONSTANT_DWORDS ? vd : 0;
   unsigned inline_fd = fd <= PVR_NATIVE_FRAGMENT_CONSTANT_DWORDS ? fd : 0;
   int texture_alpha = -1;
   bool normalized_samples = !ctx->fragment_samplers.unbounded_samples;
   const struct pipe_sampler_view *texture = ctx->fragment_samplers.textures[0];
   if (texture) {
      unsigned alpha = native_sampler_swizzle(texture->format, texture->swizzle_a);
      if (alpha == PIPE_SWIZZLE_0 || alpha == PIPE_SWIZZLE_1)
         texture_alpha = alpha == PIPE_SWIZZLE_1;
      /* A shader image store could change the sampled texels within this
       * draw. Inspecting the preceding resource revision alone is not enough.
       */
      else if (!ctx->gs && !ctx->tcs && !ctx->tes &&
               !ctx->vs->info.writes_memory && !ctx->fs->info.writes_memory &&
               native_samples_opaque_alpha(texture, ctx->fragment_samplers.samplers[0]))
         texture_alpha = 1;
   }
   const uint32_t single_level_filter = native_single_level_filter_mask(&ctx->fragment_samplers);
   const struct pvr_native_sampler_modes sampler_modes = {
      .lod_crossover = {ctx->vertex_samplers.lod_crossover, ctx->fragment_samplers.lod_crossover},
      .lod_bias = {native_lod_bias_mask(&ctx->vertex_samplers, ctx->vs),
                   native_lod_bias_mask(&ctx->fragment_samplers, ctx->fs)},
   };
   struct pvr_native_shadow_state shadow = {0};
   if (!filter.point_unit && !filter.varying) {
      u_foreach_bit(slot, ctx->fs->info.textures_used[0] & BITFIELD_MASK(PVR_NATIVE_SAMPLERS)) {
         const struct pipe_sampler_view *view = ctx->fragment_samplers.textures[slot];
         if (native_scalar_view(screen, ctx, view, ctx->fragment_samplers.samplers[slot]) &&
             view->swizzle_r <= PIPE_SWIZZLE_Z && view->swizzle_g <= PIPE_SWIZZLE_Z &&
             view->swizzle_b <= PIPE_SWIZZLE_Z)
            shadow.scalar_rgb |= BITFIELD_BIT(slot);
      }
   }
   native_shadow_key(&ctx->vertex_samplers, shadow.vertex);
   if (ctx->gs)
      native_shadow_key(&ctx->geometry_samplers, shadow.geometry);
   native_shadow_key(&ctx->fragment_samplers, shadow.fragment);
   const struct pipe_rasterizer_state *rast = ctx->rasterizer;
   const bool points = topology == PVR_NATIVE_POINT_LIST;
   const bool flip_point_coord = points && rast &&
                                 rast->sprite_coord_mode == PIPE_SPRITE_COORD_LOWER_LEFT;
   const struct pipe_poly_stipple *stipple = rast && rast->poly_stipple_enable &&
      pvr_native_is_triangle(topology) ? &ctx->polygon_stipple : NULL;
   float fixed_point_size = 0.0f;
   if (points && (!rast || !rast->point_size_per_vertex))
      fixed_point_size = rast ? CLAMP(rast->point_size, PVR_POINT_SIZE_RANGE_MIN,
                                      PVR_POINT_SIZE_RANGE_MAX) : PVR_POINT_SIZE_RANGE_MIN;
   bool geometry_query = ctx->gs && ctx->queries_enabled && ctx->primitives_generated;
   bool ordered_xfb = ctx->gs && ctx->xfb_count && ctx->gs->xfb_info &&
      ctx->gs->info.gs.output_primitive == MESA_PRIM_TRIANGLE_STRIP &&
      ctx->gs->info.gs.vertices_out > 3 &&
      pvr_native_xfb_triangle_vertices(ctx->gs) <= pvr_native_geometry_vertex_limit(ctx->gs) &&
      (!rast || !rast->flatshade_first);

   bool layered = ctx->framebuffer_layers > 1;
   struct native_shader_variant *variant = native_shader_variant(ctx, halfz, points, flip_point_coord, stipple != NULL,
      geometry_query, ordered_xfb, layered, depth_clamp, fixed_point_size, vd, fd, color, texture_alpha, normalized_samples, sampler_modes, single_level_filter, &shadow, filter);
   if (!variant)
      return NULL;
   if (!variant->compiled.vs && filter.varying) {
      nir_shader *packed = nir_shader_clone(NULL, ctx->fs);
      struct pvr_native_dynamic_filter dynamic;
      nir_opt_constant_folding(packed);
      nir_opt_copy_prop(packed);
      if (pvr_native_filter_pack_fragment(packed, filter, &dynamic)) {
         unsigned words = 2 * dynamic.outputs;
         nir_opt_dce(packed);
         if (pvr_native_compile_graphics(screen->compiler, ctx->vs, NULL, packed, false, false, false,
                                         depth_clamp, ve->formats, vd, words, ctx->blend, color,
                                         texture_alpha, normalized_samples, sampler_modes, single_level_filter, &shadow,
                                         halfz, points, flip_point_coord, fixed_point_size, stipple,
                                         NULL, true, NULL, &variant->compiled.vs, &variant->compiled.gs,
                                         &variant->compiled.fs, &variant->compiled.resources) &&
             native_shader_layout(&variant->compiled, ve, inline_vd, words)) {
            struct pvr_native_dynamic_filter *saved =
               ralloc(variant->compiled.fs, struct pvr_native_dynamic_filter);
            if (saved) {
               *saved = dynamic;
               variant->compiled.dynamic_filter = saved;
            }
         }
         if (!variant->compiled.dynamic_filter)
            native_free_shader_pair(&variant->compiled);
      }
      ralloc_free(packed);
   }
   if (!variant->compiled.vs && filter.point_unit) {
      nir_shader *packed = nir_shader_clone(NULL, ctx->fs);
      nir_opt_constant_folding(packed);
      nir_opt_copy_prop(packed);
      nir_opt_cse(packed);
      nir_opt_dce(packed);
      if (pvr_point_filter(packed, filter.extent, filter.box_mode, filter.render_only, &variant->compiled.box) &&
          (!pvr_native_compile_graphics(screen->compiler, ctx->vs, ctx->gs, packed, geometry_query,
                                       ordered_xfb, layered, depth_clamp, ve->formats, vd, fd, ctx->blend,
                                       color, filter.box_mode ? -1 : texture_alpha,
                                       !filter.box_mode && normalized_samples, sampler_modes,
                                       single_level_filter, &shadow, halfz, points, flip_point_coord,
                                       fixed_point_size, stipple, NULL, true, NULL, &variant->compiled.vs,
                                       &variant->compiled.gs, &variant->compiled.fs, &variant->compiled.resources) ||
           !native_shader_layout(&variant->compiled, ve, inline_vd, inline_fd)))
         native_free_shader_pair(&variant->compiled);
      variant->compiled.samples_box_sums = variant->compiled.vs && filter.box_mode;
      ralloc_free(packed);
   }
   if (!variant->compiled.vs &&
       (!pvr_native_compile_graphics(screen->compiler, ctx->vs, ctx->gs, ctx->fs, geometry_query, ordered_xfb, layered, depth_clamp, ve->formats, vd, fd, ctx->blend, color,
                                 texture_alpha, normalized_samples, sampler_modes, single_level_filter, &shadow, halfz, points, flip_point_coord,
                                 fixed_point_size, stipple,
                                 NULL, true, NULL, &variant->compiled.vs, &variant->compiled.gs, &variant->compiled.fs,
                                 &variant->compiled.resources) ||
        !native_shader_layout(&variant->compiled, ve, inline_vd, inline_fd))) {
      native_free_shader_pair(&variant->compiled);
      return NULL;
   }
   if (variant->compiled.samples_box_sums || ctx->gs || depth_clamp || (!inline_vd && !inline_fd))
      return &variant->compiled;

   /* Large fragment programs can hide constant arithmetic and branches
    * behind stable parameters. Keep the cheap small-literal heuristic for
    * other stages and programs. Every inlined word is checked at draw time.
    */
   unsigned generic_fragment_bytes = pco_shader_binary_size(variant->compiled.fs);
   /* Textured fragment programs can spend substantial time on per-pixel
    * arithmetic around sampling even when their binaries are smaller. */
   unsigned specialization_threshold = variant->compiled.resources.textures.fragment ? 1024 : 2048;
   /* Even a short procedural colour shader can repeat the same uniform
    * arithmetic on every fragment. Observe small constant blocks using the
    * same exact draw-time value checks and code-size test as large shaders. */
   if (!vd && !variant->compiled.resources.textures.fragment && inline_fd && inline_fd <= 16)
      specialization_threshold = 96;
   bool specialize_expensive_fragment = generic_fragment_bytes >= specialization_threshold;
   struct pvr_native_specialization *spec = &variant->specialization;
   struct pvr_native_specialization refinement;
   struct native_shader_pair *pair = &variant->specialized;
   unsigned fragment_byte_limit = generic_fragment_bytes;
   if (variant->specialized.vs) {
      bool vertex_match = native_uniforms_match(&spec->vertex, vertex, inline_vd);
      bool fragment_match = native_uniforms_match(&spec->fragment, fragment, inline_fd);
      if (vertex_match && fragment_match) {
         if (variant->refined.vs) {
            unsigned i;
            BITSET_FOREACH_SET(i, variant->refined_fragment_words, inline_fd) {
               if (spec->fragment.words[i] != fragment[i])
                  return &variant->specialized;
            }
            return &variant->refined;
         }

         /* Uniforms discarded during initial observation can settle later.
          * Give a large specialized program one more bounded observation
          * window, keeping the first variant as a fallback for changes. */
         if (!specialize_expensive_fragment || !inline_fd ||
             variant->fragment_refinement_draws >= native_fragment_refinement_window)
            return &variant->specialized;
         fragment_byte_limit = pco_shader_binary_size(variant->specialized.fs);
         if (fragment_byte_limit < specialization_threshold ||
             !native_observe_refined_fragment(variant, fragment, inline_fd))
            return &variant->specialized;

         refinement = *spec;
         unsigned i;
         BITSET_FOREACH_SET(i, variant->refined_fragment_words, inline_fd)
            refinement.fragment.known[i] = true;
         spec = &refinement;
         pair = &variant->refined;
      } else {
         native_free_shader_pair(&variant->refined);
         native_free_mesh_pairs(variant);
         native_free_shader_pair(&variant->specialized);
         variant->fragment_refinement_draws = 0;
         /* Keep surviving values for the bounded retry. */
         if (variant->specialization_attempts < 3) {
            native_observe_uniforms(&spec->vertex, vertex, inline_vd, false, false);
            native_observe_uniforms(&spec->fragment, fragment, inline_fd, false, specialize_expensive_fragment);
            variant->uniform_observations = 1;
         }
      }
   }
   if (pair == &variant->specialized) {
      if (variant->uniform_observations >= 3)
         return &variant->compiled;
      bool first = variant->uniform_observations == 0;
      bool useful_vs = native_observe_uniforms(&spec->vertex, vertex, inline_vd, first, false);
      bool useful_fs = native_observe_uniforms(&spec->fragment, fragment, inline_fd, first, specialize_expensive_fragment);
      if (++variant->uniform_observations != 3 || !(useful_vs || useful_fs))
         return &variant->compiled;
      variant->specialization_attempts++;
   }
   if (pvr_native_compile_pair(screen->compiler, ctx->vs, ctx->fs, ve->formats, vd, fd, ctx->blend, color,
                               texture_alpha, normalized_samples, sampler_modes, single_level_filter, &shadow, halfz, points, flip_point_coord,
                               fixed_point_size, stipple,
                               spec, true, NULL, &pair->vs, &pair->fs, &pair->resources) &&
       native_shader_layout(pair, ve, inline_vd, inline_fd) &&
       (!specialize_expensive_fragment || pco_shader_binary_size(pair->fs) < fragment_byte_limit))
      return pair;
   native_free_shader_pair(pair);
   return variant->specialized.vs ? &variant->specialized : &variant->compiled;
}

static struct native_shader_pair *
native_compile_material_pair(struct native_screen *screen, struct native_context *ctx,
                             struct native_shader_pair *parent, struct native_shader_pair *pair,
                             const struct pvr_native_color_layout *color, unsigned fd,
                             const struct pvr_native_specialization *spec)
{
   struct native_shader_variant *variant = ctx->variants[0];
   unsigned vd = variant->vertex_dwords;
   if (pvr_native_compile_pair(screen->compiler, ctx->vs, ctx->fs, ctx->elements->formats,
                               vd, fd, ctx->blend, color, variant->texture_alpha,
                               variant->normalized_samples, variant->sampler_modes,
                               variant->single_level_filter, &variant->shadow, variant->halfz,
                               false, false, 0, NULL, spec, true, NULL,
                               &pair->vs, &pair->fs, &pair->resources) &&
       native_shader_layout(pair, ctx->elements,
                            vd <= PVR_NATIVE_VERTEX_CONSTANT_DWORDS ? vd : 0, fd) &&
       pco_shader_binary_size(pair->fs) < pco_shader_binary_size(parent->fs))
      return pair;

   native_free_shader_pair(pair);
   return parent;
}

/* Only consider near matches against an observed complete material. A change
 * outside the fixed set immediately falls back to a regular program. At most
 * one additional program is compiled for a linked variant's lifetime. */
static struct native_shader_pair *
native_partial_material_pair(struct native_screen *screen, struct native_context *ctx,
                             struct native_shader_pair *parent,
                             const struct pvr_native_color_layout *color,
                             const uint32_t *fragment, unsigned fd)
{
   struct native_shader_variant *variant = ctx->variants[0];
   struct native_partial_material *partial = variant->partial_material;
   if (!partial) {
      if (fd < 4)
         return parent;
      for (unsigned slot = 0; slot < ARRAY_SIZE(variant->recurring); slot++) {
         const struct native_recurring_material *anchor = variant->recurring[slot];
         if (!anchor || anchor->observations < 2)
            continue;
         uint32_t changed = 0;
         for (unsigned i = 0; i < fd; i++)
            if (anchor->words[i] != fragment[i])
               changed |= BITFIELD_BIT(i);
         if (!changed || util_bitcount(changed) > fd / 4)
            continue;
         partial = calloc(1, sizeof(*partial));
         if (!partial)
            return parent;
         partial->fixed = BITFIELD_MASK(fd) & ~changed;
         memcpy(partial->material.words, fragment, fd * sizeof(*fragment));
         variant->partial_material = partial;
         break;
      }
      if (!partial)
         return parent;
   }
   u_foreach_bit(i, partial->fixed) {
      if (partial->material.words[i] != fragment[i])
         return parent;
   }
   struct native_shader_pair *pair = &partial->material.pair;
   if (partial->material.observations == 3)
      return pair->fs && pco_shader_binary_size(pair->fs) < pco_shader_binary_size(parent->fs) ? pair : parent;
   if (++partial->material.observations < 3)
      return parent;
   struct pvr_native_specialization spec = {0};
   u_foreach_bit(i, partial->fixed) {
      spec.fragment.known[i] = true;
      spec.fragment.words[i] = fragment[i];
   }
   return native_compile_material_pair(screen, ctx, parent, pair, color, fd, &spec);
}

/* A large fragment program can use the same material for many draws after
 * its original observation window. Cache one fragment-only specialization.
 * Vertex uniforms remain dynamic and changes in any fragment word select
 * the ordinary linked pair. Bound the extra compile to one per variant.
 */
static struct native_shader_pair *
native_stable_fragment_pair(struct native_screen *screen, struct native_context *ctx,
                            struct native_shader_pair *parent,
                            const struct pvr_native_color_layout *color,
                            const uint32_t *fragment, unsigned fd, uint64_t raster_pixels)
{
   struct native_shader_variant *variant = ctx->variants[0];
   unsigned warmup = 8;
   if (!ctx->elements || !fd || variant->gs || ctx->tcs || ctx->tes || variant->points ||
       variant->depth_clamp || variant->stippled || variant->layered ||
       variant->filter.point_unit || variant->filter.varying ||
       parent == &variant->mesh_pair || parent == &variant->varying_pair)
      return parent;

   /* Compiling another linked pair in a draw is only worthwhile when there
    * is substantial fragment work to amortize it. Use the clipped raster
    * area and the currently selected program rather than framebuffer size.
    */
   unsigned parent_bytes = pco_shader_binary_size(parent->fs);
   struct native_shader_pair *pair = &variant->stable_fragment_pair;
   unsigned *observations = &variant->stable_fragment_draws;
   uint32_t *words = variant->stable_fragment_words;
   size_t bytes = fd * sizeof(*fragment);
   if (parent_bytes < 2048) {
      /* A small texture program can still repeat uniform-only arithmetic
       * over millions of fragments. Alternate material values get separate
       * observations. Compile at most once per slot and verify every word
       * (including bits of floating-point values) before selecting it. */
      if (parent_bytes < 256 || raster_pixels < (1u << 20) ||
          !parent->resources.textures.fragment ||
          fd > ARRAY_SIZE(((struct native_recurring_material *)0)->words))
         return parent;
      const unsigned hash = _mesa_hash_data(fragment, bytes);
      unsigned slot = 0;
      warmup = 4;
      struct native_shader_pair *fallback = parent;
      for (unsigned i = 0; i < ARRAY_SIZE(variant->recurring); ++i) {
         const struct native_recurring_material *candidate = variant->recurring[i];
         if (!candidate ||
             (candidate->hash == hash && !memcmp(candidate->words, fragment, bytes))) {
            slot = i;
            break;
         }
         if (candidate->observations < variant->recurring[slot]->observations)
            slot = i;
      }
      struct native_recurring_material *entry = variant->recurring[slot];
      if (!entry || entry->observations < warmup || entry->hash != hash ||
          memcmp(entry->words, fragment, bytes))
         fallback = native_partial_material_pair(screen, ctx, parent, color, fragment, fd);
      if (!entry) {
         entry = calloc(1, sizeof(*entry));
         if (!entry)
            return parent;
         variant->recurring[slot] = entry;
      }
      /* Keep finished programs and negative compile results. Only an
       * observation that has not reached its compile threshold can yield
       * its slot to a previously unseen material. */
      if (entry->observations == warmup &&
          (entry->hash != hash || memcmp(entry->words, fragment, bytes)))
         return fallback;
      entry->hash = hash;
      if (entry->observations < warmup)
         parent = fallback;
      pair = &entry->pair;
      words = entry->words;
      observations = &entry->observations;
   } else if (raster_pixels * parent_bytes < (UINT64_C(1) << 32)) {
      return parent;
   }
   bool matches = *observations && !memcmp(words, fragment, bytes);
   if (*observations == warmup)
      return matches && pair->fs &&
             pco_shader_binary_size(pair->fs) < pco_shader_binary_size(parent->fs) ? pair : parent;
   if (!matches) {
      memcpy(words, fragment, bytes);
      *observations = 1;
      return parent;
   }
   if (++*observations < warmup)
      return parent;

   struct pvr_native_specialization spec = {0};
   native_observe_uniforms(&spec.fragment, fragment, fd, true, true);
   return native_compile_material_pair(screen, ctx, parent, pair, color, fd, &spec);
}

/* Keep uniform observation on the canonical variant. A fixed-input pair
 * may only replace the exact uniform specialization selected for this draw.
 * Cache one proven mesh key and leave other meshes on the ordinary path.
 */
static unsigned native_vertex_main_bytes(pco_shader *shader)
{
   unsigned preamble = pco_shader_data(shader)->vs.uniform_preamble_offset;
   return preamble ? preamble : pco_shader_binary_size(shader);
}

static struct native_shader_pair *
native_select_mesh_pair(struct native_screen *screen, struct native_context *ctx,
                        struct native_shader_pair *parent,
                        const struct pvr_native_color_layout *color,
                        const struct pvr_native_vertex_constants *inputs,
                        const uint32_t *vertex_words)
{
   struct native_shader_variant *variant = ctx->variants[0];
   if (!inputs->mask || (parent != &variant->specialized && parent != &variant->refined))
      return parent;
   unsigned vd = variant->vertex_dwords, fd = variant->fragment_dwords;
   unsigned inline_vd = vd <= PVR_NATIVE_VERTEX_CONSTANT_DWORDS ? vd : 0;
   unsigned inline_fd = fd <= PVR_NATIVE_FRAGMENT_CONSTANT_DWORDS ? fd : 0;
   bool refine = variant->mesh_parent == parent;
   struct native_shader_pair *fallback = parent;
   struct native_shader_pair *pair = &variant->mesh_pair;
   struct pvr_native_varying_constants *varyings = &variant->varying_constants;
   if (refine) {
      if (!pair->vs || memcmp(inputs, &variant->mesh_inputs, sizeof(*inputs)))
         return parent;
      fallback = pair;
      pair = &variant->varying_pair;
      if (variant->varying_attempted) {
         if (!pair->vs)
            return fallback;
         unsigned word;
         BITSET_FOREACH_SET(word, varyings->used, inline_vd) {
            if (vertex_words[word] != varyings->words[word])
               return fallback;
         }
         return pair;
      }
      variant->varying_attempted = true;
      if (!inline_vd || !pco_shader_data(fallback->vs)->vs.uniform_results.count)
         return fallback;
      BITSET_ZERO(varyings->used);
      varyings->count = inline_vd;
      memcpy(varyings->words, vertex_words, inline_vd * sizeof(*vertex_words));
   } else {
      if (variant->mesh_parent == &variant->refined)
         return parent;
      native_free_mesh_pairs(variant);
      variant->mesh_parent = parent;
      variant->mesh_inputs = *inputs;
   }
   nir_shader *vertex = pvr_native_inline_vertex_inputs(ctx->vs, inputs);
   if (!vertex)
      return fallback;
   struct pvr_native_specialization spec = variant->specialization;
   spec.mesh_inputs = inputs;
   spec.varyings = refine ? varyings : NULL;
   if (parent == &variant->refined) {
      unsigned i;
      BITSET_FOREACH_SET(i, variant->refined_fragment_words, inline_fd)
         spec.fragment.known[i] = true;
   }
   bool ok = pvr_native_compile_pair(screen->compiler, vertex, ctx->fs, ctx->elements->formats,
                                     vd, fd, ctx->blend, color, variant->texture_alpha,
                                     variant->normalized_samples, variant->sampler_modes,
                                     variant->single_level_filter, &variant->shadow, variant->halfz,
                                     false, false, 0.0f, NULL, &spec, true, NULL,
                                     &pair->vs, &pair->fs, &pair->resources);
   ralloc_free(vertex);
   if (ok && native_shader_layout(pair, ctx->elements, inline_vd, inline_fd)) {
      if (refine) {
         if (!BITSET_IS_EMPTY(varyings->used) &&
             pco_shader_data(pair->fs)->common.coeffs < pco_shader_data(fallback->fs)->common.coeffs)
            return pair;
      } else if (native_vertex_main_bytes(pair->vs) < native_vertex_main_bytes(parent->vs) &&
                 pco_shader_binary_size(pair->fs) <= pco_shader_binary_size(parent->fs)) {
         return pair;
      }
   }
   native_free_shader_pair(pair);
   return fallback;
}

/* A cached program may be replaced once no queued draw can read it: its
 * last submission has either been waited for, or its render slot has been
 * reused, which waits for the previous fence first. Draws recorded into the
 * unsubmitted batch use the current serial and are never evicted.
 */
static bool native_usc_entry_idle(const struct native_render *render,
                                  const struct native_usc_cache_entry *entry)
{
   const struct native_render_slot *slot = &render->slots[entry->slot];
   return entry->serial < render->submit_serial && (!slot->busy || slot->serial != entry->serial);
}

static unsigned native_upload_shader(struct native_render *render, pco_shader *shader,
                                      uint32_t hash, struct native_usc_ref *ref, unsigned draw_offset)
{
   if (ref->offset) {
      struct native_usc_cache_entry *entry =
         &render->usc_cache[(ref->offset - render_usc - usc_cache_offset) / shader_slot];
      if (entry->generation == ref->generation) {
         entry->serial = render->submit_serial;
         entry->slot = render->next_slot;
         return ref->offset;
      }
      ref->offset = 0;
   }

   const void *binary = pco_shader_binary_data(shader);
   unsigned size = pco_shader_binary_size(shader);
   uint8_t *code = render->usc.map;
   struct native_usc_cache_entry *victim = NULL;
   unsigned victim_index = 0;
   for (unsigned probe = 0; probe < 4; probe++) {
      unsigned index = (hash + probe) % ARRAY_SIZE(render->usc_cache);
      struct native_usc_cache_entry *entry = &render->usc_cache[index];
      unsigned offset = usc_cache_offset + index * shader_slot;
      if (entry->size && entry->hash == hash && entry->size == size &&
          !memcmp(code + offset, binary, size)) {
         victim = entry;
         victim_index = index;
         break;
      }
      if (!entry->size) {
         if (!victim || victim->size) {
            victim = entry;
            victim_index = index;
         }
      } else if ((!victim || (victim->size && entry->serial < victim->serial)) &&
                 native_usc_entry_idle(render, entry)) {
         victim = entry;
         victim_index = index;
      }
   }
   if (!victim) {
      memcpy(code + draw_offset, binary, size);
      return render_usc + draw_offset;
   }
   unsigned offset = usc_cache_offset + victim_index * shader_slot;
   if (!(victim->size && victim->hash == hash && victim->size == size &&
         !memcmp(code + offset, binary, size))) {
      memcpy(code + offset, binary, size);
      victim->hash = hash;
      victim->size = size;
      victim->generation++;
   }
   victim->serial = render->submit_serial;
   victim->slot = render->next_slot;
   *ref = (struct native_usc_ref){render_usc + offset, victim->generation};
   return ref->offset;
}

static unsigned native_upload_large_shader(struct native_render *render, pco_shader *shader)
{
   struct native_render_slot *slot = &render->slots[render->next_slot];
   unsigned offset = render->next_slot * large_usc_slot_size + slot->large_usc_used;
   unsigned size = pco_shader_binary_size(shader);
   memcpy((uint8_t *)render->large_usc.map + offset, pco_shader_binary_data(shader), size);
   slot->large_usc_used += ALIGN_POT(size, 64);
   return large_usc_offset + offset;
}

static enum pipe_format native_color_output_format(enum pipe_format format)
{
   switch (format) {
   case PIPE_FORMAT_B8G8R8A8_UNORM: return PIPE_FORMAT_R8G8B8A8_UNORM;
   case PIPE_FORMAT_B8G8R8A8_SRGB: return PIPE_FORMAT_R8G8B8A8_SRGB;
   case PIPE_FORMAT_B8G8R8X8_UNORM: return PIPE_FORMAT_R8G8B8X8_UNORM;
   default: return format;
   }
}

static bool native_color_load_state(const struct pvr_native_color_surface *color,
                                    uint32_t state[PVR_NATIVE_BACKGROUND_DWORDS])
{
   enum pipe_format format = color->format;
   bool volume = color->depth != 0;
   struct pvr_native_texture_info image = {
      .address = color->address, .format = format, .samples = color->samples,
      .width = color->width, .height = color->height, .depth_slices = color->depth,
      .pitch = color->pitch, .levels = 1,
      .twiddled = !color->pitch, .fbc = color->fbc,
      .wrap_s = 2, .wrap_t = 2, .wrap_r = volume ? 2 : 0, .unnormalized = !volume && color->samples <= 1,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(image.swizzle); i++) {
      unsigned channel = native_sampler_swizzle(format, i);
      image.swizzle[i] = channel >= PIPE_SWIZZLE_0 ? channel ^ 1 : channel;
   }
   if (!pvr_native_encode_texture(state, &image)) {
      fprintf(stderr, "PowerVR native color load descriptor rejected: %s %ux%ux%u, pitch %u\n",
              util_format_name(format), color->width, color->height, color->depth, color->pitch);
      return false;
   }
   if (volume) {
      state[PVR_NATIVE_TEXTURE_STATE_DWORDS] = fui(1.0f / color->width);
      state[PVR_NATIVE_TEXTURE_STATE_DWORDS + 1] = fui(1.0f / color->height);
      state[PVR_NATIVE_TEXTURE_STATE_DWORDS + 2] = fui((color->slice + 0.5f) / color->depth);
   }
   return true;
}

static bool native_upload_background(pco_shader *program, void *code, unsigned *temps)
{
   if (!program || !pco_shader_binary_size(program) || pco_shader_binary_size(program) > background_usc_size) {
      fprintf(stderr, "PowerVR background program size %u, slot size %u\n",
              program ? (unsigned)pco_shader_binary_size(program) : 0, background_usc_size);
      return false;
   }
   memcpy(code, pco_shader_binary_data(program), pco_shader_binary_size(program));
   *temps = pco_shader_data(program)->common.temps;
   return true;
}

static bool native_prepare_color_load(struct native_screen *screen, const struct pvr_native_color_surface *color,
                                      void *code, unsigned *temps, uint32_t state[PVR_NATIVE_BACKGROUND_DWORDS])
{
   bool volume = color->depth != 0;
   enum pipe_format output_format = native_color_output_format(color->format);
   pco_shader **program = color->samples > 1 ?
      &screen->render.ms_color_load[util_logbase2(color->samples) - 1][output_format] :
      &screen->render.color_load[volume][output_format];
   if (!*program) {
      *program = color->samples > 1 ?
         pvr_native_compile_color_ms_load(screen->compiler, output_format, color->samples) :
         pvr_native_compile_color_load(screen->compiler, output_format, volume);
   }
   return native_color_load_state(color, state) && native_upload_background(*program, code, temps);
}

static bool
native_prepare_tiles(struct native_screen *screen, const struct pvr_native_color_layout *layout,
                     uint64_t addresses[PVR_NATIVE_TILE_BUFFERS])
{
   if (!layout->tile_count)
      return true;

   struct native_render *render = &screen->render;
   if (!render->tiles.handle) {
      struct drm_pvr_dev_query_runtime_info runtime;
      struct drm_pvr_ioctl_dev_query_args query = {
         .type = DRM_PVR_DEV_QUERY_RUNTIME_INFO_GET, .pointer = (uintptr_t)&runtime, .size = sizeof(runtime),
      };
      if (pvr_native_ioctl(screen->fd, DRM_IOCTL_PVR_DEV_QUERY, &query) ||
          !runtime.common_store_partition_space_size)
         return false;
      unsigned clusters = PVR_GET_FEATURE_VALUE(&screen->info, num_clusters, 1);
      if (!PVR_HAS_FEATURE(&screen->info, tile_per_usc))
         clusters = util_next_power_of_two(clusters);
      /* All physical partitions, with space for each addressable core. */
      size_t dwords = (size_t)runtime.common_store_partition_space_size *
                      clusters * rogue_get_max_num_cores(&screen->info);
      size_t stride = ALIGN_POT(dwords * sizeof(uint32_t), page_size);
      size_t bytes = stride * PVR_NATIVE_TILE_BUFFERS;
      uint64_t va = util_vma_heap_alloc(&screen->general, bytes, page_size);
      if (!va)
         return false;
      if (pvr_native_bo_create(screen->fd, screen->vm, va, bytes, 0, &render->tiles)) {
         util_vma_heap_free(&screen->general, va, bytes);
         return false;
      }
      render->tile_stride = stride;
   }
   for (unsigned i = 0; i < layout->tile_count; i++)
      addresses[i] = render->tiles.address + i * render->tile_stride;
   return true;
}

static bool native_prepare_mrt_load(struct native_screen *screen, const struct pvr_native_color_surface *colors,
                                    const struct pvr_native_color_layout *layout, const uint64_t *tile_addresses,
                                    void *code, unsigned *temps, uint32_t *state, unsigned *dwords)
{
   unsigned volume_mask = 0;
   for (unsigned i = 0; i < PVR_NATIVE_COLOR_ATTACHMENTS; i++) {
      if (!colors[i].address)
         continue;
      unsigned base = i * PVR_NATIVE_MRT_BACKGROUND_STRIDE;
      if (!native_color_load_state(&colors[i], state + base))
         return false;
      if (colors[i].depth)
         volume_mask |= BITFIELD_BIT(i);
      *dwords = base + (colors[i].depth ? PVR_NATIVE_BACKGROUND_DWORDS : PVR_NATIVE_TEXTURE_STATE_DWORDS);
   }
   struct native_render *render = &screen->render;
   if (!render->mrt_load || render->mrt_load_volume_mask != volume_mask ||
       memcmp(&render->mrt_load_layout, layout, sizeof(*layout))) {
      ralloc_free(render->mrt_load);
      render->mrt_load = pvr_native_compile_mrt_load(screen->compiler, layout, volume_mask);
      render->mrt_load_volume_mask = volume_mask;
      render->mrt_load_layout = *layout;
   }
   if (layout->tile_count) {
      unsigned base = ALIGN_POT(*dwords, 2);
      memcpy(state + base, tile_addresses, layout->tile_count * sizeof(uint64_t));
      *dwords = base + 2 * layout->tile_count;
   }
   return native_upload_background(render->mrt_load, code, temps);
}

static const struct pvr_native_eot_template *native_prepare_mrt_eot(struct native_screen *screen, unsigned count,
                                                                        unsigned spill_count,
                                                                        const uint64_t *addresses)
{
   struct native_render *render = &screen->render;
   struct pvr_native_eot_template *program = &render->mrt_eot[count][spill_count].program;
   if (program->binary)
      return program;
   pco_shader *shader = pvr_native_compile_mrt_eot(screen->compiler, &screen->info,
                                                  count, spill_count, addresses);
   unsigned size = shader ? pco_shader_binary_size(shader) : 0;
   if (!size || size > eot_usc_size) {
      ralloc_free(shader);
      return NULL;
   }
   const uint8_t *binary = pco_shader_binary_data(shader);
   /* The compiler encodes the PBE state as MOV immediates. Locate these
    * once and replace them with the actual addresses at each render. */
   for (unsigned i = 0; i < count; i++) {
      for (unsigned dword = 0; dword < 2; dword++) {
         uint32_t marker = pvr_native_eot_marker(i, dword);
         const uint8_t *word = memmem(binary, size, &marker, sizeof(marker));
         if (!word || memmem(word + sizeof(marker), binary + size - word - sizeof(marker), &marker, sizeof(marker))) {
            ralloc_free(shader);
            return NULL;
         }
         program->offsets[i][dword] = word - binary;
      }
   }
   render->mrt_eot[count][spill_count].shader = shader;
   program->binary = binary;
   program->size = size;
   program->temps = pco_shader_data(shader)->common.temps;
   return program;
}

static bool native_wait_render_slot(struct native_screen *screen, struct native_render_slot *slot)
{
   if (!slot->busy)
      return true;
   struct timespec now;
   if (clock_gettime(CLOCK_MONOTONIC, &now)) {
      screen->lost = true;
      return native_draw_failure("monotonic clock");
   }
   struct drm_syncobj_wait wait = {
      .handles = (uintptr_t)&slot->fragment_sync, .count_handles = 1,
      .timeout_nsec = ((int64_t)now.tv_sec + 2) * 1000000000 + now.tv_nsec,
   };
   int ret = pvr_native_ioctl(screen->fd, DRM_IOCTL_SYNCOBJ_WAIT, &wait);
   atomic_thread_fence(memory_order_acquire);
   slot->busy = ret != 0;
   screen->lost |= ret != 0;
   return ret == 0 || native_draw_failure("fragment completion");
}

#ifdef HAVE_POWERVR
static bool native_import_shared_access(struct native_screen *screen, const struct native_shared_bo *shared,
                                        unsigned access, uint32_t *handle)
{
   /* An idle reservation has no fence to wait for. Polling checks the same
    * readers and writers without creating a sync file. A busy or failed
    * result takes the ordinary path below. */
   const short events = access == DMA_BUF_SYNC_WRITE ? POLLOUT : POLLIN;
   struct pollfd reservation = {.fd = shared->dma_fd, .events = events};
   if (poll(&reservation, 1, 0) == 1 && (reservation.revents & events) &&
       !(reservation.revents & (POLLERR | POLLHUP | POLLNVAL)))
      return true;

   struct dma_buf_export_sync_file exported = {.flags = access, .fd = -1};
   if (!pvr_native_ioctl(shared->dma_fd, DMA_BUF_IOCTL_EXPORT_SYNC_FILE, &exported)) {
      /* Signaled snapshots need no dependency. */
      bool ready = native_upload_ready(exported.fd);
      if (!ready) {
         struct drm_syncobj_create create = {0};
         if (!pvr_native_ioctl(screen->fd, DRM_IOCTL_SYNCOBJ_CREATE, &create)) {
            struct drm_syncobj_handle import = {
               .handle = create.handle, .fd = exported.fd,
               .flags = DRM_SYNCOBJ_FD_TO_HANDLE_FLAGS_IMPORT_SYNC_FILE,
            };
            if (!pvr_native_ioctl(screen->fd, DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE, &import)) {
               *handle = create.handle;
               ready = true;
            } else {
               pvr_native_ioctl(screen->fd, DRM_IOCTL_SYNCOBJ_DESTROY,
                                &(struct drm_syncobj_destroy){.handle = create.handle});
            }
         }
      }
      close(exported.fd);
      if (ready)
         return true;
   }

   /* Preserve the original synchronization on import failure. */
   return native_wait_shared_fd(shared->dma_fd, access == DMA_BUF_SYNC_WRITE ? POLLOUT : POLLIN);
}

static struct native_shared_bo *native_shared_color_writer(const struct native_resource *color)
{
   if (!color || !color->shared || color->shared->dma_fd < 0)
      return NULL;

   /* Linear exported color attachments use the same DMA-BUF reservation
    * ordering as compressed scanout. Restrict this to the whole BO.
    */
   if (!color->scanout_fbc &&
       (color->twiddled || color->base.target != PIPE_TEXTURE_2D ||
        color->base.last_level || color->base.array_size != 1 ||
        color->base.nr_samples > 1 || color->base.nr_storage_samples > 1 ||
        !native_shareable_color_format(color->base.format)))
      return NULL;

   return color->shared;
}

static bool native_publish_shared_access(struct native_screen *screen, struct native_render_batch *batch,
                                         struct native_shared_bo *writer, uint32_t completion)
{
   if (!batch->shared_read_count && !writer)
      return true;

   bool direct = true;
   for (unsigned i = 0; direct && i < batch->shared_read_count; i++)
      direct = native_publish_syncobj(screen, batch->shared_reads[i]->dma_fd, completion,
                                      DMA_BUF_SYNC_READ);
   if (direct && (!writer || native_publish_syncobj(screen, writer->dma_fd, completion,
                                                    DMA_BUF_SYNC_WRITE)))
      return true;

   /* Publish everything again with one sync file if any buffer could not
    * take the fence directly. Adding the same fence twice has no effect. */
   int fd = native_export_sync_file(screen, completion);
   if (fd < 0)
      return false;

   struct dma_buf_import_sync_file import = {.flags = DMA_BUF_SYNC_READ, .fd = fd};
   bool published = true;
   for (unsigned i = 0; i < batch->shared_read_count; i++)
      published &= !pvr_native_ioctl(batch->shared_reads[i]->dma_fd, DMA_BUF_IOCTL_IMPORT_SYNC_FILE, &import);
   if (writer) {
      import.flags = DMA_BUF_SYNC_WRITE;
      published &= !pvr_native_ioctl(writer->dma_fd, DMA_BUF_IOCTL_IMPORT_SYNC_FILE, &import);
   }
   close(fd);
   return published;
}
#endif

static struct pipe_scissor_state
native_damage_union(struct pipe_scissor_state a, struct pipe_scissor_state b)
{
   if (!a.maxx)
      return b;
   if (!b.maxx)
      return a;
   return (struct pipe_scissor_state){
      MIN2(a.minx, b.minx), MIN2(a.miny, b.miny),
      MAX2(a.maxx, b.maxx), MAX2(a.maxy, b.maxy),
   };
}

static bool native_rect_contains(struct pipe_scissor_state box, struct pipe_scissor_state other)
{
   return box.minx <= other.minx && box.miny <= other.miny &&
          box.maxx >= other.maxx && box.maxy >= other.maxy;
}

static void native_damage_add(struct native_damage_regions *regions, struct pipe_scissor_state box)
{
   if (regions->full)
      return;
   for (unsigned i = 0; i < regions->count; i++) {
      if (native_rect_contains(regions->boxes[i], box))
         return;
      if (native_rect_contains(box, regions->boxes[i]))
         regions->boxes[i--] = regions->boxes[--regions->count];
   }
   if (regions->count == ARRAY_SIZE(regions->boxes))
      regions->full = true;
   else
      regions->boxes[regions->count++] = box;
}

static bool native_submit_draws_locked(struct native_screen *screen)
{
   struct native_render *render = &screen->render;
   struct native_render_batch *batch = &render->batch;
   if (!batch->count)
      return !screen->lost;
   unsigned draw_count = batch->count;
   batch->count = 0;
   if (screen->lost)
      return false;

   struct native_color_snapshot *snapshot = &screen->snapshot;
   struct pipe_scissor_state store = batch->color_writeback;
   const struct native_resource *first_color = batch->colors[0];
   struct native_depth_slice *zs = batch->depth_slice;
   /* A read-only test against a deferred clear leaves the attachment
    * uniformly clear. Keep that value for the next job. Partial renders
    * retain their normal backing store for tile spills. */
   bool keep_zs_clear = zs && zs->pending_clear && !batch->writes_zs &&
      !batch->external_shader_writes && !batch->depth->texture_maps && !zs->shadow_offset &&
      !(batch->depth->base.bind & (PIPE_BIND_SHARED | PIPE_BIND_SCANOUT |
                                   PIPE_BIND_DISPLAY_TARGET | PIPE_BIND_SHADER_IMAGE));
#ifdef HAVE_POWERVR
   keep_zs_clear = keep_zs_clear && !batch->depth->shared;
#endif
   if (keep_zs_clear)
      pvr_native_discard_fragment_zs(batch->streams.fragment);
   bool depth_only = (batch->streams.fragment[8] & PVR_NATIVE_ZLS_ONLY_RENDER) &&
                     first_color == (struct native_resource *)batch->ctx->depth_only_color;
   bool track_depth = zs && zs->pending_clear && batch->depth &&
      !zs->shadow_offset && !batch->depth->texture_maps &&
      !(batch->depth->base.bind & (PIPE_BIND_SHARED | PIPE_BIND_SCANOUT | PIPE_BIND_DISPLAY_TARGET |
                                   PIPE_BIND_SHADER_IMAGE)) && batch->mip_draw.maxx &&
      (depth_only || (first_color->base.width0 == batch->depth->base.width0 &&
                      first_color->base.height0 == batch->depth->base.height0)) &&
      (batch->streams.fragment[8] & BITFIELD_BIT(2)) && !batch->external_shader_writes;
   struct pipe_scissor_state tiler_clip = {0}, crop_bounds = {0};
   bool prior_depth_clear = track_depth && zs->stored_revision &&
                            zs->stored_revision == batch->depth->revision &&
                            zs->stored_clear == zs->clear_value;
   if (depth_only && prior_depth_clear)
      tiler_clip = native_damage_union(zs->stored_draw, batch->mip_draw);
   if (!depth_only && batch->mip_draw.maxx && !batch->external_shader_writes &&
       first_color->mip_store_revision && first_color->mip_store_revision == first_color->revision) {
      /* The preceding full clear reused the color already in memory outside
       * the previous draw. Cover both draws, including tiles to erase. The
       * PBE color clip is independent of the depth/stencil store. */
      store = native_damage_union(first_color->mip_base_box, batch->mip_draw);
      store.minx &= ~15u;
      store.miny &= ~15u;
      store.maxx = MIN2(ALIGN_POT(store.maxx, 16), first_color->base.width0);
      store.maxy = MIN2(ALIGN_POT(store.maxy, 16), first_color->base.height0);
      if (!zs || prior_depth_clear)
         tiler_clip = zs ? native_damage_union(store, zs->stored_draw) : store;
   }
   uint32_t *terminate = batch->mip_terminate;
   if (!tiler_clip.maxx && batch->color_terminate && !batch->depth && !batch->external_shader_writes &&
       !(batch->streams.fragment[88] & BITFIELD_BIT(17)) &&
       !(batch->streams.partial_fragment[88] & BITFIELD_BIT(17))) {
      /* Empty tiles already have their final contents. Include the old
       * footprint when this batch also restores the source snapshot. */
      if (batch->snapshot_copy)
         tiler_clip = store;
      else if (snapshot->valid && snapshot->owner == first_color && batch->snapshot_damage.maxx)
         tiler_clip = batch->snapshot_initializes ?
            native_damage_union(snapshot->dirty, batch->snapshot_damage) : batch->snapshot_damage;
      else if (!batch->snapshot_initializes && !(snapshot->valid && snapshot->owner == first_color))
         tiler_clip = crop_bounds = batch->draw_bounds;
      terminate = batch->color_terminate;
   }
   if (tiler_clip.maxx) {
      /* The TA termination coordinates are in 32px blocks. */
      assert(terminate && terminate[0] == BITFIELD_BIT(25));
      terminate[1] = (((tiler_clip.maxx - 1u) / 32) << 18) | ((tiler_clip.miny / 32u) << 9) |
                     ((tiler_clip.maxy - 1u) / 32);
      terminate[2] = (tiler_clip.minx / 32u) << 23;
   }
   if (batch->snapshot_initializes && batch->snapshot_damage.maxx &&
       snapshot->valid && snapshot->owner == batch->colors[0] &&
       snapshot->storage_revision == snapshot->owner->revision &&
       !batch->external_shader_writes && !batch->depth) {
      const struct native_resource *owner = snapshot->owner;
      store = native_damage_union(snapshot->dirty, batch->snapshot_damage);
      /* Preserve whole ISP tiles at a partial render or at the store boundary. */
      store.minx &= ~15u;
      store.miny &= ~15u;
      store.maxx = MIN2(ALIGN_POT(store.maxx, 16), owner->base.width0);
      store.maxy = MIN2(ALIGN_POT(store.maxy, 16), owner->base.height0);
      if (!store.minx && !store.miny &&
          store.maxx == owner->base.width0 && store.maxy == owner->base.height0)
         store = (struct pipe_scissor_state){0};
   }
   if (store.maxx) {
      struct pvr_native_color_surface color = native_color_surface(batch->colors[0],
                                                                   batch->ctx->color_slice[0]);
      pvr_native_clip_draw_writeback(&batch->streams, &color, &store);
   }

   const struct pvr_native_draw_streams *commands = &batch->streams;
   /* For short color-only batches, prefer one shared fragment command
    * over a separate PR command. Both streams must include identical
    * attachment loads, stores and snapshot reload state.
    */
   /* A destination read in the pixel shader still uses tile-local color
    * when pixel merging is disabled. The command comparison includes its
    * actual attachment load and partial-render restore state. */
   if (draw_count <= 3 && !batch->depth && !batch->flags &&
       !batch->external_shader_writes && batch->geometry_can_overlap &&
       !memcmp(commands->fragment, commands->partial_fragment, sizeof(commands->fragment)))
      batch->flags |= DRM_PVR_SUBMIT_JOB_FRAG_CMD_DISABLE_PIXELMERGE;
   const struct pvr_native_fw_stream jobs[] = {
      {commands->geometry, sizeof(commands->geometry)},
      {commands->partial_fragment, sizeof(commands->partial_fragment)},
      {commands->fragment, sizeof(commands->fragment)},
   };
   struct native_render_slot *slot = &render->slots[render->next_slot];
   uint32_t waits[PVR_NATIVE_MAX_RENDER_WAITS];
   unsigned wait_count = 0;
   bool ready = true;
#ifdef HAVE_POWERVR
   struct native_shared_bo *writer = native_shared_color_writer(batch->colors[0]);
   screen->unpublished_writes |= batch->external_shader_writes ||
                                 (batch->depth && batch->depth->shared);
   for (unsigned i = 0; i < ARRAY_SIZE(batch->colors); i++) {
      const struct native_resource *color = batch->colors[i];
      if (color && color->shared && color->shared != writer)
         screen->unpublished_writes = true;
   }
   for (unsigned i = 0; i < batch->shared_read_count && ready; i++) {
      uint32_t handle = 0;
      if (batch->shared_reads[i] == writer)
         continue;
      ready = native_import_shared_access(screen, batch->shared_reads[i], DMA_BUF_SYNC_READ, &handle);
      if (handle)
         waits[wait_count++] = handle;
   }
   if (writer && ready) {
      uint32_t handle = 0;
      ready = wait_count < ARRAY_SIZE(waits) ?
         native_import_shared_access(screen, writer, DMA_BUF_SYNC_WRITE, &handle) :
         native_wait_shared_fd(writer->dma_fd, POLLOUT);
      if (handle)
         waits[wait_count++] = handle;
   }
#endif
   enum native_priority priority = batch->ctx->priority;
   const struct native_render_slot *previous = &render->slots[native_last_render_slot(render)];
   uint32_t dependency = native_render_tail_sync(screen);
   /* A context's fragment queue keeps raster and attachment writes ordered.
    * The KMD also tracks each HWRT data slot in its reservation object.
    * Geometry that only reads ordinary buffers can get ahead of the prior
    * fragment job if it cannot read that job's writes. Keep the full chain
    * across transfer, timestamp and priority boundaries. */
   uint32_t fragment_wait = 0;
   if (dependency && !screen->timestamp_tail &&
       !screen->order_next_render_after_tail &&
       previous->priority == priority && batch->geometry_can_overlap &&
       !previous->external_shader_writes) {
      if (!screen->copy_is_tail) {
         dependency = 0;
      } else if (screen->copy_slots[native_last_copy_slot(screen)].private_mip_after_render) {
         /* A private texture reduction can only affect the raster side of
          * this batch. Both partial and final raster jobs need its writes. */
         fragment_wait = dependency;
         dependency = 0;
      }
   }
   struct native_render_target *target = native_overlapping_render_target(screen, draw_count + batch->inherited_draws, dependency);
   if (!batch->inherited_draws)
      target = native_cropped_render_target(screen, target, &crop_bounds);
   /* The overlap dataset shares its slot index with the primary one. */
   struct native_render_target *indexed = target == &render->overlap_target ? render->target : target;
   ready = ready && native_priority_render_init(screen, priority);
   int ret = ready ? pvr_native_render_submit_after(screen->fd, render->contexts[priority].handle,
      (struct drm_pvr_hwrt_data_ref){.set_handle = target->rt.handle,
                                   .data_index = indexed->index & 1},
      jobs, batch->flags, slot->geometry_sync, slot->fragment_sync,
      dependency, fragment_wait, waits, wait_count, batch->external_fragment_only) : -EIO;
   for (unsigned i = 0; i < wait_count; i++)
      pvr_native_ioctl(screen->fd, DRM_IOCTL_SYNCOBJ_DESTROY,
                       &(struct drm_syncobj_destroy){.handle = waits[i]});
#ifdef HAVE_POWERVR
   bool published = ret || native_publish_shared_access(screen, batch, writer, slot->fragment_sync);
   batch->shared_read_count = 0;
   screen->published_color_revision = 0;
#endif
   if (ret) {
      screen->lost = true;
      return native_draw_failure("DRM submission");
   }
   native_fence_retired_textures_locked(screen, slot->fragment_sync);
   native_clear_timestamp_tail(screen);
   screen->order_next_render_after_tail = false;
   screen->copy_is_tail = false;
   slot->first_command = render->command_cursor;
   slot->command_count = draw_count - MIN2(draw_count, local_draws_per_slot);
   unsigned before_wrap = MIN2(slot->command_count, shared_command_draws - slot->first_command);
   memset(render->command_owner + slot->first_command, render->next_slot, before_wrap);
   memset(render->command_owner, render->next_slot, slot->command_count - before_wrap);
   render->command_cursor = (slot->first_command + slot->command_count) % shared_command_draws;
   slot->busy = slot->geometry_pending = true;
   slot->serial = render->submit_serial++;
   slot->priority = priority;
   slot->fragment_accesses_buffers = batch->fragment_accesses_buffers;
   slot->external_shader_writes = batch->external_shader_writes;
   slot->large_usc_used = 0;
   /* CPU command storage is reusable after its own fragment fence. */
   render->next_slot = (render->next_slot + 1) % render->slot_count;
   indexed->index = (indexed->index + 1) & 3;
   for (unsigned i = 0; i < ARRAY_SIZE(batch->colors); i++) {
      struct native_resource *color = batch->colors[i];
      if (color) {
         bool track = snapshot->valid && snapshot->owner == color;
         if (track) {
            if (i || !batch->snapshot_damage.maxx || batch->external_shader_writes ||
                (!batch->snapshot_initializes && snapshot->storage_revision != color->revision)) {
               snapshot->dirty = (struct pipe_scissor_state){
                  0, 0, color->base.width0, color->base.height0,
               };
               snapshot->regions = (struct native_damage_regions){.full = true};
            } else if (batch->snapshot_initializes) {
               snapshot->dirty = batch->snapshot_damage;
               snapshot->regions = batch->snapshot_regions;
            } else {
               snapshot->dirty = native_damage_union(snapshot->dirty, batch->snapshot_damage);
               if (batch->snapshot_regions.full)
                  snapshot->regions.full = true;
               else
                  for (unsigned region = 0; region < batch->snapshot_regions.count; region++)
                     native_damage_add(&snapshot->regions, batch->snapshot_regions.boxes[region]);
            }
         }
         color->pristine_clear = false;
         color->pending_clear = false;
         bool keep_chain = color->mip_chain_revision == color->revision;
         color->revision = ++screen->resource_revision;
#ifdef HAVE_POWERVR
         if (!i && writer && published)
            screen->published_color_revision = color->revision;
#endif
         if (!i && !depth_only && batch->mip_draw.maxx && !batch->external_shader_writes) {
            color->mip_base_box = batch->mip_draw;
            color->mip_base_revision = color->revision;
            if (keep_chain)
               color->mip_chain_revision = color->revision;
         }
         if (!i && batch->defines_opaque_alpha && !batch->external_shader_writes) {
            color->opaque_alpha_revision = color->revision;
            color->opaque_alpha_levels = BITFIELD_BIT(0);
         }
         if (track)
            snapshot->storage_revision = color->revision;
         if (batch->snapshot_copy && i == 0)
            color->snapshot_copy->storage_revision = color->revision;
      }
   }
   if (batch->depth_slice && !keep_zs_clear) {
      zs->stored_revision = track_depth ? batch->depth->revision : 0;
      if (track_depth) {
         zs->stored_clear = zs->clear_value;
         zs->stored_draw = batch->mip_draw;
      }
      batch->depth_slice->pending_clear = false;
      batch->depth_slice->valid = true;
      batch->depth_slice->shadow_dirty = batch->depth_slice->shadow_offset != 0;
   }
#ifdef HAVE_POWERVR
   if (!published && !native_wait_render_slot(screen, slot))
      return false;
#endif
   return true;
}

static void native_invalidate_resource(struct pipe_context *base, struct pipe_resource *resource)
{
   if (!native_owns_resource(base->screen, resource) ||
       !(resource->bind & PIPE_BIND_DEPTH_STENCIL) ||
       (resource->bind & (PIPE_BIND_SHARED | PIPE_BIND_SCANOUT | PIPE_BIND_DISPLAY_TARGET)) ||
       resource->last_level || resource->array_size != 1 ||
       !util_format_is_depth_or_stencil(resource->format))
      return;

   struct native_resource *res = (struct native_resource *)resource;
   struct native_screen *screen = (struct native_screen *)base->screen;
   struct native_render_batch *batch = &screen->render.batch;
   mtx_lock(&screen->mutex);
#ifdef HAVE_POWERVR
   if (res->shared) {
      mtx_unlock(&screen->mutex);
      return;
   }
#endif
   if (batch->count && batch->depth == res) {
      /* Partial renders still use the backing store to preserve tests
       * across tile memory spills. Only the final job can omit its store. */
      pvr_native_discard_fragment_zs(batch->streams.fragment);
      native_submit_draws_locked(screen);
   }
   struct native_depth_slice *slice = native_depth_slice(res, 0, 0);
   slice->stored_revision = 0;
   slice->valid = false;
   slice->pending_clear = false;
   slice->shadow_dirty = false;
   mtx_unlock(&screen->mutex);
}

static bool native_wait_vertex_buffers_locked(struct native_screen *screen)
{
   struct native_render *render = &screen->render;
   if (!native_submit_draws_locked(screen))
      return false;

   /* Gallium's bind flags describe the initial GL use. A buffer can be
    * rebound as a UBO or SSBO, so keep the fragment wait whenever any
    * outstanding fragment program could access a buffer. Transfer and
    * compute work cannot asynchronously access these vertex buffers.
    */
   for (unsigned i = 0; i < ARRAY_SIZE(render->slots); i++) {
      if (render->slots[i].busy && render->slots[i].fragment_accesses_buffers)
         return native_finish_draws_locked(screen);
   }

   struct native_render_slot *slot = &render->slots[native_last_render_slot(render)];
   if (!slot->busy || !slot->geometry_pending)
      return true;
   if (native_wait_transfer_sync(screen, slot->geometry_sync)) {
      screen->lost = true;
      return native_draw_failure("geometry completion");
   }
   /* The submission chain orders all earlier geometry before this job. */
   slot->geometry_pending = false;
   return true;
}

static bool native_finish_draws_locked(struct native_screen *screen)
{
   struct native_render *render = &screen->render;
   bool submitted = native_submit_draws_locked(screen);
   if (screen->timestamp_tail) {
      if (native_wait_transfer_sync(screen, screen->timestamp_tail)) {
         screen->lost = true;
         return false;
      }
      native_retire_render_tail(screen);
      return submitted;
   }
   if (screen->copy_is_tail)
      return native_wait_copy_slot(screen, native_last_copy_slot(screen)) && submitted;
   if (!native_wait_render_slot(screen, &render->slots[native_last_render_slot(render)]))
      return false;
   /* The last render also covers earlier copy and render jobs. */
   native_retire_render_tail(screen);
   return submitted;
}

enum {
   /* Place compute after the expanded draw arenas and preserve the
    * original compute shader span before the large graphics shaders. */
   compute_pds_offset = 0x800000,
   compute_usc_offset = 0x4000000,
   compute_shader_bytes = 128 * 1024,
   compute_shader_offset = compute_usc_offset + PVR_NATIVE_CDM_USC_BYTES,
   compute_shader_limit = large_usc_offset - compute_shader_offset,
};

static bool
native_compute_free_buffer(struct native_screen *screen, struct pvr_native_bo *bo)
{
   uint64_t address = bo->address;
   size_t size = bo->size;
   if (pvr_native_bo_destroy(screen->fd, screen->vm, bo))
      return false;
   if (address)
      util_vma_heap_free(&screen->general, address, size);
   return true;
}

#ifdef HAVE_POWERVR
/* A legacy handle always describes a linear image. Until the first export
 * the private color buffer can use lossless compression. Move the contents
 * once, before a consumer can retain a reference to the backing BO. */
static bool
native_make_export_linear_locked(struct native_screen *screen, struct native_resource *res)
{
   if (!res->legacy_linear_scanout || !res->scanout_fbc)
      return true;
   assert(!res->shared && !res->scanout && res->scanout_fbc);
   if (!res->pending_clear || (screen->snapshot.active && screen->snapshot.owner == res)) {
      struct native_resource plain = { .base = res->base, .stride = res->stride };
      size_t size = align((size_t)res->stride * res->base.height0, page_size);
      if (native_create_resource_bo_locked(screen, &plain.bo, size, DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS))
         return false;
      const struct pipe_box box = { .width = res->base.width0, .height = res->base.height0, .depth = 1 };
      bool ok = native_materialize_clear(screen, res) &&
                !native_transfer_copy_locked(screen, &plain, res, &box, &box, &box,
                                             false, false, false, res->base.format, res->base.format, NULL) &&
                native_finish_draws_locked(screen);
      if (ok) {
         struct pvr_native_bo old = res->bo;
         res->bo = plain.bo;
         plain.bo = old;
      }
      if (!native_compute_free_buffer(screen, &plain.bo))
         screen->lost = true;
      if (!ok)
         return false;
   }
   res->scanout_fbc = false;
   res->compression_header = 0;
   res->revision = ++screen->resource_revision;
   return !screen->lost;
}
#endif

/* Materialize the original bytes before CPU access. An RGBA8 fetch of the
 * four stored bytes avoids converting X8U24 to float and rounding it back.
 * Only publish the replacement after its transfer fence has signalled. */
static bool
native_make_depth_plain_locked(struct native_screen *screen, struct native_resource *res)
{
   if (!res->depth_compressed)
      return true;
   if (!native_finish_draws_locked(screen))
      return false;
   if (res->depth_zero.pending_clear)
      return native_resolve_depth_slice(screen, res, 0, 0);

   struct native_resource plain = { .base = res->base, .twiddled = true };
   plain.base.format = PIPE_FORMAT_R8G8B8A8_UNORM;
   size_t size = res->bo.size - res->depth_header;
   if (native_create_resource_bo_locked(screen, &plain.bo, size, DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS))
      return false;
   const struct pipe_box box = {
      .width = res->base.width0, .height = res->base.height0, .depth = 1,
   };
   bool ok = !native_transfer_copy_locked(screen, &plain, res, &box, &box, &box,
                                          false, false, false, plain.base.format, plain.base.format, NULL) &&
             native_finish_draws_locked(screen);
   if (ok) {
      struct pvr_native_bo old = res->bo;
      res->bo = plain.bo;
      plain.bo = old;
      res->depth_compressed = false;
      res->depth_header = 0;
      res->depth_zero.stored_revision = 0;
      res->revision = ++screen->resource_revision;
   }
   return native_compute_free_buffer(screen, &plain.bo) && ok;
}

static void
native_compute_fini(struct native_screen *screen)
{
   if (screen->compute_sync) {
      pvr_native_ioctl(screen->fd, DRM_IOCTL_SYNCOBJ_DESTROY,
                        &(struct drm_syncobj_destroy){.handle = screen->compute_sync});
      screen->compute_sync = 0;
   }
   for (unsigned i = 0; i < ARRAY_SIZE(screen->cdm); ++i) {
      pvr_native_cdm_destroy(screen->fd, screen->vm, &screen->cdm[i]);
      if (screen->compute_context_va[i]) {
         util_vma_heap_free(&screen->general, screen->compute_context_va[i], page_size);
         screen->compute_context_va[i] = 0;
      }
   }
   pvr_native_bo_destroy(screen->fd, screen->vm, &screen->compute_commands);
   pvr_native_bo_destroy(screen->fd, screen->vm, &screen->compute_shader);
   native_compute_free_buffer(screen, &screen->compute_shared_spill);
   native_compute_free_buffer(screen, &screen->compute_private);
   if (screen->compute_va) {
      util_vma_heap_free(&screen->general, screen->compute_va, 2 * page_size);
      screen->compute_va = 0;
   }
}

static bool
native_compute_init(struct native_screen *screen)
{
   if (screen->cdm[NATIVE_PRIORITY_NORMAL].handle)
      return true;
   STATIC_ASSERT(compute_pds_offset >= render_pds + render_draws * page_size);
   STATIC_ASSERT(compute_usc_offset >= render_usc + usc_cache_offset + usc_cache_slots * shader_slot);
   STATIC_ASSERT(large_usc_offset >= compute_usc_offset + PVR_NATIVE_CDM_USC_BYTES + compute_shader_bytes);
   const struct drm_pvr_heap *pds = &screen->heaps[DRM_PVR_HEAP_PDS_CODE_DATA];
   const struct drm_pvr_heap *usc = &screen->heaps[DRM_PVR_HEAP_USC_CODE];
   unsigned resume_size = rogue_get_cdm_context_resume_buffer_size(&screen->info);
   if (pds->size < compute_pds_offset + PVR_NATIVE_CDM_PDS_BYTES ||
       usc->size < compute_usc_offset + PVR_NATIVE_CDM_USC_BYTES + compute_shader_bytes ||
       resume_size > page_size || !native_render_init(screen)) {
      fprintf(stderr, "PowerVR native compute heap bounds or static allocation rejected\n");
      return false;
   }

   screen->compute_va = util_vma_heap_alloc(&screen->general, 2 * page_size, page_size);
   if (!screen->compute_va)
      return false;
   const uint64_t flags = DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS;
   const int fd = screen->fd;
   const uint32_t vm = screen->vm;
   struct drm_syncobj_create sync = {0};
   int ret = pvr_native_cdm_create(fd, vm, DRM_PVR_CTX_PRIORITY_NORMAL, &screen->info, screen->compute_va,
                                   pds->base, compute_pds_offset, usc->base, compute_usc_offset,
                                   &screen->cdm[NATIVE_PRIORITY_NORMAL]);
   if (!ret)
      ret = pvr_native_bo_create(fd, vm, screen->compute_va + page_size, page_size, flags,
                                  &screen->compute_commands);
   if (!ret)
      ret = pvr_native_bo_create(fd, vm, usc->base + compute_usc_offset + PVR_NATIVE_CDM_USC_BYTES,
                                  compute_shader_bytes, flags, &screen->compute_shader);
   if (!ret)
      ret = pvr_native_ioctl(fd, DRM_IOCTL_SYNCOBJ_CREATE, &sync);
   if (ret) {
      fprintf(stderr, "PowerVR native compute initialization failed: %s\n", strerror(-ret));
      native_compute_fini(screen);
      return false;
   }
   screen->compute_sync = sync.handle;
   return true;
}

static bool
native_priority_compute_init(struct native_screen *screen, enum native_priority priority)
{
   if (!native_compute_init(screen))
      return false;
   struct pvr_native_cdm *cdm = &screen->cdm[priority];
   if (cdm->handle)
      return true;

   const struct drm_pvr_heap *pds = &screen->heaps[DRM_PVR_HEAP_PDS_CODE_DATA];
   const struct drm_pvr_heap *usc = &screen->heaps[DRM_PVR_HEAP_USC_CODE];
   /* Reserve nonoverlapping context programs; all priorities use the same
    * command and shader BO under the screen lock. */
   const unsigned pds_offset = compute_pds_offset + priority * 0x10000;
   const unsigned usc_offset = compute_usc_offset - priority * PVR_NATIVE_CDM_USC_BYTES;
   STATIC_ASSERT(0x10000 >= PVR_NATIVE_CDM_PDS_BYTES);
   STATIC_ASSERT(compute_usc_offset - (NATIVE_PRIORITY_COUNT - 1) * PVR_NATIVE_CDM_USC_BYTES >=
                 render_usc + usc_cache_offset + usc_cache_slots * shader_slot);
   if (pds->size < pds_offset + PVR_NATIVE_CDM_PDS_BYTES)
      return false;
   uint64_t address = util_vma_heap_alloc(&screen->general, page_size, page_size);
   if (!address)
      return false;
   if (pvr_native_cdm_create(screen->fd, screen->vm, native_priority_value[priority], &screen->info,
                             address, pds->base, pds_offset, usc->base, usc_offset, cdm)) {
      util_vma_heap_free(&screen->general, address, page_size);
      return false;
   }
   screen->compute_context_va[priority] = address;
   return true;
}

static void *
native_create_compute_state(struct pipe_context *base, const struct pipe_compute_state *state)
{
   nir_shader *nir;
   if (state->ir_type == PIPE_SHADER_IR_NIR) {
      nir = (void *)state->prog;
#ifdef HAVE_POWERVR
   } else if (state->ir_type == PIPE_SHADER_IR_TGSI) {
      nir = tgsi_to_nir(state->prog, base->screen, false);
#endif
   } else {
      return NULL;
   }
   if (!nir)
      return NULL;

   struct native_screen *screen = (struct native_screen *)base->screen;
   struct native_compute_state *cs = calloc(1, sizeof(*cs));
   if (!cs) {
      ralloc_free(nir);
      return NULL;
   }
   mtx_lock(&screen->mutex);
   cs->shader = pvr_native_compile_compute(screen->compiler, nir, &cs->resources,
                                            screen->compute_local_mem_dwords);
   const pco_data *data = cs->shader ? pco_shader_data(cs->shader) : NULL;
   bool needs_init = data && (data->cs.zero_shmem || data->cs.zero_global_shmem);
   if (needs_init) {
      unsigned slots = PVR_GET_FEATURE_VALUE(&screen->info, usc_slots, 1);
      cs->shared_init = pvr_native_compile_shared_init(screen->compiler, &data->cs, slots);
   }
   mtx_unlock(&screen->mutex);
   ralloc_free(nir);
   if (!data || (needs_init && !cs->shared_init)) {
      ralloc_free(cs->shader);
      free(cs);
      return NULL;
   }
   return cs;
}

static void
native_bind_compute_state(struct pipe_context *base, void *state)
{
   struct native_context *ctx = (struct native_context *)base;
   ctx->compute = state;
}

static void
native_delete_compute_state(struct pipe_context *base, void *state)
{
   struct native_compute_state *cs = state;
   if (cs) {
      ralloc_free(cs->shared_init);
      ralloc_free(cs->shader);
      free(cs);
   }
}

static void
native_set_shader_buffers(struct pipe_context *base, mesa_shader_stage stage, unsigned first,
                          unsigned count, const struct pipe_shader_buffer *buffers, unsigned writable)
{
   struct native_context *ctx = (struct native_context *)base;
   struct native_uniform_buffer *slots =
      stage == MESA_SHADER_VERTEX ? ctx->vertex_ssbos :
      stage == MESA_SHADER_TESS_CTRL ? ctx->tcs_ssbos :
      stage == MESA_SHADER_TESS_EVAL ? ctx->tes_ssbos :
      stage == MESA_SHADER_FRAGMENT ? ctx->fragment_ssbos :
      stage == MESA_SHADER_COMPUTE ? ctx->compute_ssbos : NULL;
   unsigned limit = stage == MESA_SHADER_TESS_CTRL ? ARRAY_SIZE(ctx->tcs_ssbos) :
      stage == MESA_SHADER_TESS_EVAL ? ARRAY_SIZE(ctx->tes_ssbos) : PVR_NATIVE_SSBO_COUNT;
   if (!slots || first >= limit)
      return;
   count = MIN2(count, limit - first);
   for (unsigned i = 0; i < count; i++) {
      const struct pipe_shader_buffer *buffer = buffers ? &buffers[i] : NULL;
      if (buffer && buffer->buffer && native_owns_resource(base->screen, buffer->buffer))
         p_atomic_set(&((struct native_resource *)buffer->buffer)->gpu_write_binding, true);
      native_bind_buffer(base, &slots[first + i], buffer ? buffer->buffer : NULL,
                         buffer ? buffer->buffer_offset : 0, buffer ? buffer->buffer_size : 0);
   }
}

static void
native_set_shader_images(struct pipe_context *base, mesa_shader_stage stage, unsigned first,
                         unsigned count, unsigned unbind, const struct pipe_image_view *views)
{
   struct native_context *ctx = (struct native_context *)base;
   struct pipe_image_view *slots =
      stage == MESA_SHADER_VERTEX ? ctx->vertex_images :
      stage == MESA_SHADER_FRAGMENT ? ctx->fragment_images :
      stage == MESA_SHADER_COMPUTE ? ctx->compute_images : NULL;
   if (!slots || first >= PVR_NATIVE_IMAGES)
      return;
   count = MIN2(count, PVR_NATIVE_IMAGES - first);
   unbind = MIN2(unbind, PVR_NATIVE_IMAGES - first - count);
   for (unsigned i = 0; i < count + unbind; i++) {
      const struct pipe_image_view *view = views && i < count ? &views[i] : NULL;
      struct pipe_image_view *dest = &slots[first + i];
      struct pipe_resource *texture = view ? view->resource : NULL;
      bool valid = texture && native_owns_resource(base->screen, texture) &&
                   native_compute_image_format(view->format);
      if (valid && texture->target == PIPE_BUFFER)
         p_atomic_set(&((struct native_resource *)texture)->gpu_write_binding, true);
      if (valid && stage != MESA_SHADER_COMPUTE)
         valid = native_compute_decompress(base, (struct native_resource *)texture);
      pipe_resource_reference(&dest->resource, valid ? texture : NULL);
      *dest = valid ? *view : (struct pipe_image_view){0};
   }
}

static bool
native_write_images(struct native_screen *screen, const struct pipe_image_view views[PVR_NATIVE_IMAGES],
                    const uint32_t locations[PVR_NATIVE_IMAGES], pco_range point_sampler,
                    uint32_t *shared, unsigned base)
{
   if (point_sampler.count) {
      uint32_t *sampler = shared + (point_sampler.start - base);
      sampler[0] = 4095; /* DADJUST zero. */
      sampler[1] = (2 << 9) | (2 << 12) | (2 << 24); /* Clamp to edge. */
   }

   for (unsigned i = 0; i < PVR_NATIVE_IMAGES; i++) {
      if (locations[i] == UINT32_MAX)
         continue;
      assert(locations[i] >= base);
      unsigned slot = locations[i] - base;
      const struct pipe_image_view *view = &views[i];
      struct native_resource *res = (struct native_resource *)view->resource;
      if (!res) {
         memset(shared + slot, 0, (4 + PCO_IMAGE_META_COUNT) * sizeof(uint32_t));
         continue;
      }
      if (res->compression_header)
         return false;
      if (res->base.target == PIPE_BUFFER) {
         unsigned count = native_texel_buffer_count(&res->base, view->format, view->u.buf.offset, view->u.buf.size);
         uint32_t words[PVR_NATIVE_TEXTURE_STATE_DWORDS];
         const unsigned swizzle[] = {PIPE_SWIZZLE_X, PIPE_SWIZZLE_Y, PIPE_SWIZZLE_Z, PIPE_SWIZZLE_W};
         if (!native_texel_buffer_state(res, view->format, view->u.buf.offset, count, swizzle, words))
            return false;
         memcpy(shared + slot, words, 4 * sizeof(uint32_t));
         shared[slot + 4 + PCO_IMAGE_META_BUFFER_ELEMS] = count;
         continue;
      }
      if (view->u.tex.level > res->base.last_level ||
          util_format_get_blocksize(view->format) != util_format_get_blocksize(res->base.format) ||
          !native_materialize_clear(screen, res))
         return false;

      /* A graphics image view can write a renderable texture even when
       * PIPE_BIND_SHADER_IMAGE was absent from the allocation hints. */
      if (view->access & PIPE_IMAGE_ACCESS_WRITE)
         res->revision = ++screen->resource_revision;

      unsigned level = view->u.tex.level;
      unsigned first = view->u.tex.first_layer;
      unsigned layers = view->u.tex.last_layer - first + 1;
      bool volume = res->base.target == PIPE_TEXTURE_3D;
      bool slice = volume && view->u.tex.is_2d_view_of_3d;
      unsigned depth = volume ? u_minify(res->base.depth0, level) : 0;
      if (!layers || (volume ? view->u.tex.last_layer >= depth ||
                              (slice ? layers != 1 : first || layers != depth) :
                              view->u.tex.last_layer >= res->base.array_size))
         return false;

      uint32_t words[PVR_NATIVE_TEXTURE_STATE_DWORDS];
      struct pvr_native_texture_info tex = {
         .address = native_image_address(res) + native_image_offset(res, level, volume ? 0 : first),
         .format = view->format,
         .width = u_minify(res->base.width0, level), .height = u_minify(res->base.height0, level),
         .depth_slices = depth, .array_layers = !volume && layers > 1 ? layers : 0,
         .pitch = res->stride, .levels = 1, .twiddled = res->twiddled,
         .swizzle = {PIPE_SWIZZLE_X, PIPE_SWIZZLE_Y, PIPE_SWIZZLE_Z, PIPE_SWIZZLE_W},
      };
      for (unsigned c = 0; c < ARRAY_SIZE(tex.swizzle); c++) {
         unsigned channel = native_sampler_swizzle(view->format, c);
         tex.swizzle[c] = channel >= PIPE_SWIZZLE_0 ? channel ^ 1 : channel;
      }
      if (!pvr_native_encode_texture(words, &tex))
         return false;

      unsigned pack = PVR_PCK_FORMAT_INVALID;
      bool scale, roundzero, split;
      enum pco_pck_format pck = pco_pipe_to_pck_format(view->format, &scale, &roundzero, &split);
      if (pck != (enum pco_pck_format)~0) {
         pack = pck | (scale << PVR_PCK_INFO_SCALE_OFFSET) |
                (split << PVR_PCK_INFO_SPLIT_OFFSET) | (roundzero << PVR_PCK_INFO_ROUNDZERO_OFFSET);
      }
      memcpy(shared + slot, words, 4 * sizeof(uint32_t));
      uint32_t *meta = shared + slot + 4;
      meta[PCO_IMAGE_META_2D_LAYOUT] = 0;
      if (!volume && (view->format == PIPE_FORMAT_R32_UINT || view->format == PIPE_FORMAT_R32_SINT)) {
         unsigned side = util_next_power_of_two(MIN2(tex.width, tex.height));
         meta[PCO_IMAGE_META_2D_LAYOUT] = tex.twiddled ? 0u - side : tex.pitch;
      }
      meta[PCO_IMAGE_META_LAYER_SIZE] = res->image_layer_stride;
      meta[PCO_IMAGE_META_Z_SLICE] = slice ? first + 1 : 0;
      meta[PCO_IMAGE_META_PCK_INFO] = pack | PCO_IMAGE_META_NATIVE_BOUND;
   }
   return true;
}

static bool
native_compute_write_textures(struct native_screen *screen, const struct native_context *ctx,
                              const struct native_sampler_bindings *bind,
                              const struct pvr_native_compute_resources *resources, uint32_t *shared)
{
   if (!resources->textures)
      return true;
   if (!native_texture_metadata(bind, resources->arrays, shared + resources->array_base))
      return false;
   u_foreach_bit(i, resources->textures) {
      uint32_t *state = shared + resources->texture_base + i * PVR_NATIVE_TEXTURE_STATE_DWORDS;
      if (!native_texture_state(screen, ctx, bind, i, state, false))
         return false;
      if (resources->gathers & BITFIELD_BIT(i)) {
         unsigned rank = util_bitcount(resources->gathers & BITFIELD_MASK(i));
         native_gather_sampler(shared + resources->gather_base + rank * PVR_NATIVE_SAMPLER_STATE_DWORDS, state);
      }
      unsigned meta = resources->compare_base + 2 * i;
      shared[meta] = bind->samplers[i] ? bind->samplers[i]->compare_func : PIPE_FUNC_ALWAYS;
      enum pipe_format format = bind->textures[i]->format;
      shared[meta + 1] = (format == PIPE_FORMAT_Z16_UNORM || format == PIPE_FORMAT_Z24X8_UNORM) ?
         BITFIELD_BIT(8) : 0;
   }
   return true;
}

static void native_write_buffer_descriptor(uint32_t *desc, const struct native_uniform_buffer *binding)
{
   const struct native_resource *res = (const struct native_resource *)binding->buffer;
   uint64_t address = res ? res->bo.address + binding->offset : 0;
   desc[0] = address;
   desc[1] = address >> 32;
   desc[2] = binding->size;
   desc[3] = 0;
}

static void
native_compute_write_buffers(uint32_t *words, const uint32_t *locations,
                             const struct native_uniform_buffer *buffers, unsigned count)
{
   for (unsigned i = 0; i < count; i++) {
      if (locations[i] == UINT32_MAX)
         continue;
      native_write_buffer_descriptor(words + locations[i], &buffers[i]);
   }
}

static bool
native_compute_reserve_buffer(struct native_screen *screen, struct pvr_native_bo *bo,
                              size_t bytes)
{
   if (bo->handle && bo->address && bo->size >= bytes)
      return true;
   if (!native_compute_free_buffer(screen, bo))
      return false;

   uint64_t address = util_vma_heap_alloc(&screen->general, bytes, page_size);
   if (!address)
      return false;
   if (pvr_native_bo_create(screen->fd, screen->vm, address, bytes,
                            DRM_PVR_BO_BYPASS_DEVICE_CACHE, bo)) {
      util_vma_heap_free(&screen->general, address, bytes);
      return false;
   }
   return true;
}

static bool
native_compute_prepare_shared_spill(struct native_screen *screen, const pco_cs_data *cs)
{
   const unsigned *size = cs->workgroup_size;
   const unsigned threads = size[0] * size[1] * size[2];
   unsigned slots = PVR_GET_FEATURE_VALUE(&screen->info, num_clusters, 1);
   if (threads <= ROGUE_MAX_INSTANCES_PER_TASK)
      slots *= PVR_GET_FEATURE_VALUE(&screen->info, usc_slots, 1);
   const size_t bytes = ALIGN_POT((size_t)cs->global_shmem_bytes * slots, page_size);
   return native_compute_reserve_buffer(screen, &screen->compute_shared_spill, bytes);
}

static bool
native_compute_prepare_private(struct native_screen *screen, const pco_common_data *common,
                               uint32_t *descriptors)
{
   if (!common->scratch)
      return true;

   /* LOCAL_ADDR_INST_NUM selects a distinct block for every resident invocation. */
   const unsigned scratch_bytes = ALIGN_POT(common->scratch, sizeof(uint32_t));
   const size_t instances = rogue_get_total_instance_count(&screen->info);
   const size_t bytes = ALIGN_POT(scratch_bytes * instances, page_size);
   if (!native_compute_reserve_buffer(screen, &screen->compute_private, bytes))
      return false;

   uint64_t address = screen->compute_private.address;
   uint32_t *desc = descriptors + common->scratch_info.start;
   desc[0] = address;
   desc[1] = address >> 32;
   desc[2] = scratch_bytes;
   return true;
}

struct compute_commands {
   uint32_t stream[64];
   uint32_t descriptors[PVR_NATIVE_COMPUTE_SHARED_DWORDS];
   _Alignas(64) uint8_t flush_store[128];
   uint32_t flush_shared[8];
};
static_assert(sizeof(struct compute_commands) <= page_size, "compute commands must fit in one page");

static bool
native_compute_upload(struct native_screen *screen, const void *binary, unsigned size,
                      pco_shader *shared_init)
{
   unsigned shared_init_offset = ALIGN_POT(size, 64);
   unsigned shared_init_size = shared_init ? pco_shader_binary_size(shared_init) : 0;
   if (!size || size > compute_shader_limit || shared_init_offset > compute_shader_limit ||
       shared_init_size > compute_shader_limit - shared_init_offset)
      return false;

   unsigned shader_bytes = shared_init_offset + shared_init_size;
   if (!screen->compute_shader.map || shader_bytes > screen->compute_shader.size) {
      const struct drm_pvr_heap *heap = &screen->heaps[DRM_PVR_HEAP_USC_CODE];
      unsigned bytes = ALIGN_POT(shader_bytes, page_size);
      if (heap->size < compute_shader_offset + bytes ||
          pvr_native_bo_destroy(screen->fd, screen->vm, &screen->compute_shader) ||
          pvr_native_bo_create(screen->fd, screen->vm, heap->base + compute_shader_offset, bytes,
                               DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS, &screen->compute_shader)) {
         fprintf(stderr, "PowerVR native compute shader upload allocation failed (%u bytes)\n", bytes);
         return false;
      }
   }

   memcpy(screen->compute_shader.map, binary, size);
   if (shared_init_size)
      memcpy((uint8_t *)screen->compute_shader.map + shared_init_offset,
             pco_shader_binary_data(shared_init), shared_init_size);
   return true;
}

static bool
native_compute_execute(struct native_screen *screen, enum native_priority priority, const pco_data *data,
                       const unsigned grid[3], uint64_t indirect,
                       uint32_t shared_init_usc, unsigned shared_init_temps)
{
   struct compute_commands *commands = screen->compute_commands.map;
   const uint64_t address = screen->compute_commands.address;
   const struct pvr_native_cdm *cdm = &screen->cdm[priority];
   if (!pvr_native_cdm_encode(cdm, &screen->info, data, compute_shader_offset,
                              shared_init_usc, shared_init_temps, grid, indirect,
                              address + offsetof(struct compute_commands, descriptors),
                              address + offsetof(struct compute_commands, flush_store),
                              commands->flush_shared, commands->stream)) {
      fprintf(stderr, "PowerVR native compute command encoding failed\n");
      return false;
   }

   int ret = pvr_native_cdm_submit(screen->fd, &screen->info, cdm, address,
                                   screen->render.border.address, MAX2(data->common.shareds, 8),
                                   0, screen->compute_sync);
   if (!ret)
      ret = native_wait_transfer_sync(screen, screen->compute_sync);
   if (ret) {
      fprintf(stderr, "PowerVR native compute job failed: %s\n", strerror(-ret));
      screen->lost = true;
      return false;
   }
   return true;
}

static bool
native_tessellator_execute(struct native_screen *screen, enum native_priority priority,
                           unsigned id, uint64_t address, unsigned patches)
{
   const pco_precomp_data *program = (const pco_precomp_data *)pco_usclib_common[id];
   const unsigned workgroup_size = ROGUE_MAX_INSTANCES_PER_TASK;
   const unsigned grid[3] = { DIV_ROUND_UP(patches, workgroup_size), 1, 1 };
   pco_data data = {
      .cs.workgroup_size = { workgroup_size, 1, 1 },
      .common = {
         .temps = program->temps,
         .vtxins = MAX2(1, program->vtxins),
         .coeffs = MAX2(1, program->coeffs),
         .shareds = program->shareds,
         .scratch = program->scratch_dwords * sizeof(uint32_t),
         .scratch_info = { .start = program->scratch_base },
         .sys_vals = {
            [SYSTEM_VALUE_LOCAL_INVOCATION_INDEX] = { .count = 1 },
            [SYSTEM_VALUE_WORKGROUP_ID] = { .count = 1 },
         },
      },
   };

   struct compute_commands *commands = screen->compute_commands.map;
   memset(commands->descriptors, 0, sizeof(commands->descriptors));
   memcpy(commands->descriptors, &address, sizeof(address));
   return native_compute_upload(screen, program->binary, program->size_dwords * sizeof(uint32_t), NULL) &&
          native_compute_prepare_private(screen, &data.common, commands->descriptors) &&
          native_compute_execute(screen, priority, &data, grid, 0, 0, 0);
}

uint64_t
pvr_native_tess_buffer_address(struct pipe_context *ctx, struct pipe_resource *buffer)
{
   if (!buffer || !native_owns_resource(ctx->screen, buffer) || buffer->target != PIPE_BUFFER)
      return 0;
   return ((const struct native_resource *)buffer)->bo.address;
}

bool
pvr_native_run_tessellator(struct pipe_context *base, enum tess_primitive_mode domain,
                          bool emit, struct pipe_resource *params, unsigned patches)
{
   if (!patches)
      return true;
   uint64_t address = pvr_native_tess_buffer_address(base, params);
   if (!address || params->width0 < sizeof(struct poly_tess_params))
      return false;

   enum poly_tess_mode mode = emit ? POLY_TESS_MODE_WITH_COUNTS : POLY_TESS_MODE_COUNT;
   unsigned id;
   switch (domain) {
   case TESS_PRIMITIVE_ISOLINES: id = CS_TESS_ISOLINE_COMMON(mode); break;
   case TESS_PRIMITIVE_TRIANGLES: id = CS_TESS_TRI_COMMON(mode); break;
   case TESS_PRIMITIVE_QUADS: id = CS_TESS_QUAD_COMMON(mode); break;
   default: return false;
   }

   struct native_screen *screen = (struct native_screen *)base->screen;
   mtx_lock(&screen->mutex);
   enum native_priority priority = ((const struct native_context *)base)->priority;
   bool ok = !screen->lost && native_finish_draws_locked(screen) && native_priority_compute_init(screen, priority) &&
             native_tessellator_execute(screen, priority, id, address, patches);
   mtx_unlock(&screen->mutex);
   return ok;
}

static void
native_launch_grid(struct pipe_context *base, const struct pipe_grid_info *grid)
{
   struct native_context *ctx = (struct native_context *)base;
   struct native_screen *screen = (struct native_screen *)base->screen;
   struct native_compute_state *cs = ctx->compute;
   if (!cs || grid->variable_shared_mem) {
      fprintf(stderr, "PowerVR native compute grid has no shader or uses variable shared memory\n");
      return;
   }
   const pco_data *data = pco_shader_data(cs->shader);
   for (unsigned i = 0; i < 3; i++) {
      if (grid->block[i] != data->cs.workgroup_size[i]) {
         fprintf(stderr, "PowerVR native compute block size %u differs from shader size %u at axis %u\n",
                 grid->block[i], data->cs.workgroup_size[i], i);
         return;
      }
      if (!grid->indirect && !grid->grid[i])
         return;
   }
   for (unsigned i = 0; i < ARRAY_SIZE(ctx->compute_images); i++) {
      struct native_resource *image = (struct native_resource *)ctx->compute_images[i].resource;
      if (cs->resources.image[i] != UINT32_MAX && image && !native_compute_decompress(base, image))
         return;
   }

   uint64_t indirect = 0;
   if (grid->indirect) {
      struct pipe_resource *buf = grid->indirect;
      unsigned offset = grid->indirect_offset;
      if (!native_owns_resource(base->screen, buf) || buf->target != PIPE_BUFFER ||
          offset > buf->width0 || 12 > buf->width0 - offset || (offset & 3))
         return;
      indirect = ((const struct native_resource *)buf)->bo.address + offset;
   }

   mtx_lock(&screen->mutex);
   if (screen->lost || !native_finish_draws_locked(screen) || !native_priority_compute_init(screen, ctx->priority))
      goto done;

   unsigned size = pco_shader_binary_size(cs->shader);
   if (!native_compute_upload(screen, pco_shader_binary_data(cs->shader), size, cs->shared_init))
      goto done;

   struct compute_commands *commands = screen->compute_commands.map;
   memset(commands->descriptors, 0, sizeof(commands->descriptors));
   if (!native_compute_prepare_private(screen, &data->common, commands->descriptors)) {
      fprintf(stderr, "PowerVR native compute private buffer allocation failed\n");
      goto done;
   }
   if (data->cs.global_shmem_bytes) {
      if (!native_compute_prepare_shared_spill(screen, &data->cs)) {
         fprintf(stderr, "PowerVR native compute shared spill allocation failed\n");
         goto done;
      }
      const unsigned slot = data->cs.global_shmem_base;
      assert(slot + 1 < ARRAY_SIZE(commands->descriptors));
      commands->descriptors[slot] = screen->compute_shared_spill.address;
      commands->descriptors[slot + 1] = screen->compute_shared_spill.address >> 32;
   }
   if (!native_write_images(screen, ctx->compute_images, cs->resources.image,
                            data->common.point_sampler, commands->descriptors, 0) ||
       !native_compute_write_textures(screen, ctx, &ctx->compute_samplers, &cs->resources,
                                      commands->descriptors) ||
       !native_finish_draws_locked(screen)) {
      fprintf(stderr, "PowerVR native compute image descriptors or pending render rejected\n");
      goto done;
   }
   native_compute_write_buffers(commands->descriptors, cs->resources.ubo,
                                ctx->compute_ubos, ARRAY_SIZE(ctx->compute_ubos));
   native_compute_write_buffers(commands->descriptors, cs->resources.ssbo,
                                ctx->compute_ssbos, ARRAY_SIZE(ctx->compute_ssbos));
   uint32_t shared_init_usc = 0;
   unsigned shared_init_temps = 0;
   if (cs->shared_init) {
      shared_init_usc = compute_shader_offset + ALIGN_POT(size, 64);
      shared_init_temps = pco_shader_data(cs->shared_init)->common.temps;
   }
   if (!native_compute_execute(screen, ctx->priority, data, grid->grid, indirect,
                               shared_init_usc, shared_init_temps))
      goto done;

   for (unsigned i = 0; i < ARRAY_SIZE(ctx->compute_images); i++) {
      struct native_resource *res = (struct native_resource *)ctx->compute_images[i].resource;
      if (res && cs->resources.image[i] != UINT32_MAX) {
         res->pristine_clear = false;
         res->pending_clear = false;
         res->revision = ++screen->resource_revision;
      }
   }
   for (unsigned i = 0; i < ARRAY_SIZE(ctx->compute_ssbos); i++) {
      struct native_resource *res = (struct native_resource *)ctx->compute_ssbos[i].buffer;
      if (res && cs->resources.ssbo[i] != UINT32_MAX)
         res->revision = ++screen->resource_revision;
   }

done:
   mtx_unlock(&screen->mutex);
}

static void
native_memory_barrier(struct pipe_context *base, unsigned flags)
{
   struct native_screen *screen = (struct native_screen *)base->screen;
   mtx_lock(&screen->mutex);
   native_finish_draws_locked(screen);
   mtx_unlock(&screen->mutex);
}

static struct native_query **native_query_binding(struct native_context *ctx,
                                                   const struct native_query *query)
{
   if (query->type == PIPE_QUERY_PRIMITIVES_GENERATED)
      return &ctx->primitives_generated;
   if (query->type == PIPE_QUERY_PRIMITIVES_EMITTED)
      return &ctx->primitives_emitted;
   return &ctx->query;
}

static uint64_t native_get_timestamp(struct pipe_screen *base)
{
   struct native_screen *screen = (struct native_screen *)base;
   uint64_t now = 0;
   struct drm_pvr_ioctl_dev_query_args args = {
      .type = DRM_PVR_DEV_QUERY_TIMESTAMP, .size = sizeof(now), .pointer = (uintptr_t)&now,
   };
   return pvr_native_ioctl(screen->fd, DRM_IOCTL_PVR_DEV_QUERY, &args) ? 0 : now;
}

static bool native_submit_timestamp(struct native_context *ctx, struct native_query *query)
{
   struct native_screen *screen = (struct native_screen *)ctx->base.screen;
   if (!native_submit_draws_locked(screen) || !native_priority_compute_init(screen, ctx->priority))
      return false;
   for (unsigned i = 0; i < ARRAY_SIZE(ctx->color); i++) {
      if (!native_materialize_clear(screen, (struct native_resource *)ctx->color[i]))
         return false;
   }

   struct drm_syncobj_create tail = {0};
   if (pvr_native_ioctl(screen->fd, DRM_IOCTL_SYNCOBJ_CREATE, &tail))
      return false;
   const uint32_t stream[2] __attribute__((aligned(8))) = {query->counters.handle, 0};
   const uint32_t previous = native_render_tail_sync(screen);
   struct drm_pvr_sync_op syncs[] = {
      {.handle = previous},
      {.handle = query->timestamp_sync, .flags = DRM_PVR_SYNC_OP_FLAG_SIGNAL},
      {.handle = tail.handle, .flags = DRM_PVR_SYNC_OP_FLAG_SIGNAL},
   };
   struct drm_pvr_job job = {
      .type = DRM_PVR_JOB_TYPE_COMPUTE, .context_handle = screen->cdm[ctx->priority].handle,
      .flags = DRM_PVR_SUBMIT_JOB_COMPUTE_CMD_TIMESTAMP,
      .cmd_stream_len = sizeof(stream), .cmd_stream = (uintptr_t)stream,
      .sync_ops = DRM_PVR_OBJ_ARRAY(previous ? 3 : 2, &syncs[previous ? 0 : 1]),
   };
   struct drm_pvr_ioctl_submit_jobs_args args = {.jobs = DRM_PVR_OBJ_ARRAY(1, &job)};
   int ret = pvr_native_ioctl(screen->fd, DRM_IOCTL_PVR_SUBMIT_JOBS, &args);
   if (ret) {
      pvr_native_ioctl(screen->fd, DRM_IOCTL_SYNCOBJ_DESTROY,
                       &(struct drm_syncobj_destroy){.handle = tail.handle});
      fprintf(stderr, "PowerVR native timestamp submission failed: %s\n", strerror(-ret));
      return false;
   }
   native_clear_timestamp_tail(screen);
   screen->timestamp_tail = tail.handle;
   return true;
}

static struct pipe_query *native_create_query(struct pipe_context *base, unsigned type, unsigned index)
{
   struct native_screen *screen = (struct native_screen *)base->screen;
   bool generated = type == PIPE_QUERY_PRIMITIVES_GENERATED;
   bool emitted = type == PIPE_QUERY_PRIMITIVES_EMITTED;
   bool timestamp = type == PIPE_QUERY_TIMESTAMP && screen->base.caps.query_timestamp;
   bool occlusion = type == PIPE_QUERY_OCCLUSION_COUNTER || type == PIPE_QUERY_OCCLUSION_PREDICATE ||
                    type == PIPE_QUERY_OCCLUSION_PREDICATE_CONSERVATIVE;
   if (index || (!generated && !emitted && !timestamp &&
                 (!occlusion || !screen->heaps[DRM_PVR_HEAP_VIS_TEST].size)))
      return NULL;
   struct native_query *query = calloc(1, sizeof(*query));
   if (!query)
      return NULL;
   query->type = type;
   if (timestamp) {
      struct drm_syncobj_create sync = {0};
      mtx_lock(&screen->mutex);
      query->counters = screen->idle_timestamp_page;
      screen->idle_timestamp_page = (struct pvr_native_bo){0};
      bool ok = query->counters.handle ||
                !native_create_resource_bo_locked(screen, &query->counters, page_size,
                                                  DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS);
      if (ok) {
         *(uint64_t *)query->counters.map = 0;
         ok = !pvr_native_ioctl(screen->fd, DRM_IOCTL_SYNCOBJ_CREATE, &sync);
         if (!ok)
            native_compute_free_buffer(screen, &query->counters);
      }
      mtx_unlock(&screen->mutex);
      if (!ok) {
         free(query);
         return NULL;
      }
      query->timestamp_sync = sync.handle;
      return (struct pipe_query *)query;
   }
   if (generated || emitted) {
      query->xfb_counters = pipe_buffer_create(base->screen, PIPE_BIND_STREAM_OUTPUT,
                                                PIPE_USAGE_DEFAULT, 16);
      if (query->xfb_counters)
         return (struct pipe_query *)query;
      free(query);
      return NULL;
   }
   struct native_context *ctx = (struct native_context *)base;
   mtx_lock(&screen->mutex);
   bool ok = ctx->occlusion_counter.map != NULL;
   if (!ok) {
      uint64_t address = util_vma_heap_alloc(&screen->visibility, page_size, page_size);
      ok = address && !pvr_native_bo_create(screen->fd, screen->vm, address, page_size,
         DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS, &ctx->occlusion_counter);
      if (address && !ok)
         util_vma_heap_free(&screen->visibility, address, page_size);
   }
   mtx_unlock(&screen->mutex);
   if (!ok) {
      free(query);
      return NULL;
   }
   return (struct pipe_query *)query;
}

static bool native_begin_query(struct pipe_context *base, struct pipe_query *q)
{
   struct native_context *ctx = (struct native_context *)base;
   struct native_screen *screen = (struct native_screen *)base->screen;
   struct native_query *query = (struct native_query *)q;
   mtx_lock(&screen->mutex);
   struct native_query **binding = native_query_binding(ctx, query);
   bool ok = !*binding && native_submit_draws_locked(screen);
   if (ok) {
      if (query->xfb_counters)
         memset(((struct native_resource *)query->xfb_counters)->bo.map, 0, 16);
      else if (query->timestamp_sync)
         *(uint32_t *)query->counters.map = 0;
      else if (binding == &ctx->query)
         *(uint32_t *)ctx->occlusion_counter.map = 0;
      query->primitives = 0;
      query->complete = false;
      *binding = query;
   }
   mtx_unlock(&screen->mutex);
   return ok;
}

static bool native_end_query(struct pipe_context *base, struct pipe_query *q)
{
   struct native_context *ctx = (struct native_context *)base;
   struct native_screen *screen = (struct native_screen *)base->screen;
   struct native_query *query = (struct native_query *)q;
   mtx_lock(&screen->mutex);
   struct native_query **binding = native_query_binding(ctx, query);
   if (query->timestamp_sync) {
      query->timestamp_read = false;
      bool ok = native_submit_timestamp(ctx, query);
      query->complete = ok;
      mtx_unlock(&screen->mutex);
      return ok;
   }
   bool ok = *binding == query && native_finish_draws_locked(screen);
   /* The final render has retired. Save its count before another query in
    * this context reuses the hardware slot. */
   if (ok && binding == &ctx->query)
      query->samples = *(const uint32_t *)ctx->occlusion_counter.map;
   if (ok && query->type == PIPE_QUERY_PRIMITIVES_EMITTED)
      native_finish_emitted_range(ctx);
   if (*binding == query)
      *binding = NULL;
   query->complete = ok;
   mtx_unlock(&screen->mutex);
   return ok;
}

static bool native_get_query_result(struct pipe_context *base, struct pipe_query *q, bool wait,
                                    union pipe_query_result *result)
{
   struct native_query *query = (struct native_query *)q;
   if (!query->complete)
      return false;
   if (query->timestamp_sync) {
      struct native_screen *screen = (struct native_screen *)base->screen;
      struct drm_syncobj_wait sync = {
         .handles = (uintptr_t)&query->timestamp_sync, .count_handles = 1,
         .timeout_nsec = wait ? os_time_get_nano() + 2000000000 : 0,
      };
      if (pvr_native_ioctl(screen->fd, DRM_IOCTL_SYNCOBJ_WAIT, &sync))
         return false;
      atomic_thread_fence(memory_order_acquire);
      result->u64 = *(const uint64_t *)query->counters.map;
      query->timestamp_read = true;
      return result->u64 != 0;
   }
   if (query->type == PIPE_QUERY_PRIMITIVES_GENERATED) {
      result->u64 = query->primitives +
                    *(uint64_t *)((struct native_resource *)query->xfb_counters)->bo.map;
      return true;
   }
   if (query->type == PIPE_QUERY_PRIMITIVES_EMITTED) {
      result->u64 = query->primitives;
      return true;
   }
   if (query->type == PIPE_QUERY_OCCLUSION_COUNTER)
      result->u64 = query->samples;
   else
      result->b = query->samples != 0;
   return true;
}

static void native_set_active_query_state(struct pipe_context *base, bool enable)
{
   ((struct native_context *)base)->draw_generation++;
   struct native_context *ctx = (struct native_context *)base;
   struct native_screen *screen = (struct native_screen *)base->screen;
   mtx_lock(&screen->mutex);
   if (ctx->queries_enabled != enable && (ctx->query || ctx->primitives_emitted || ctx->primitives_generated)) {
      if (ctx->primitives_emitted && ctx->primitives_emitted->xfb_mask) {
         if (native_finish_draws_locked(screen))
            native_finish_emitted_range(ctx);
      } else {
         native_submit_draws_locked(screen);
      }
   }
   ctx->queries_enabled = enable;
   mtx_unlock(&screen->mutex);
}

static void native_set_render_condition(struct pipe_context *base, struct pipe_query *query,
                                        bool inverted, enum pipe_render_cond_flag mode)
{
   ((struct native_context *)base)->draw_generation++;
   struct native_context *ctx = (struct native_context *)base;
   ctx->render_predicate = (struct native_query *)query;
   ctx->render_predicate_inverted = inverted;
}

static void native_destroy_query(struct pipe_context *base, struct pipe_query *q)
{
   struct native_context *ctx = (struct native_context *)base;
   struct native_screen *screen = (struct native_screen *)base->screen;
   struct native_query *query = (struct native_query *)q;
   if (ctx->render_predicate == query)
      ctx->render_predicate = NULL;
   if (*native_query_binding(ctx, query) == query)
      native_end_query(base, q);
   if (query->timestamp_sync) {
      mtx_lock(&screen->mutex);
      pvr_native_ioctl(screen->fd, DRM_IOCTL_SYNCOBJ_DESTROY,
                       &(struct drm_syncobj_destroy){.handle = query->timestamp_sync});
      /* A successful result wait covers the last GPU write. Leave pending
       * queries on the normal destruction path without waiting for them. */
      if (query->timestamp_read && !screen->idle_timestamp_page.handle)
         screen->idle_timestamp_page = query->counters;
      else
         native_compute_free_buffer(screen, &query->counters);
      mtx_unlock(&screen->mutex);
   }
   pipe_resource_reference(&query->xfb_counters, NULL);
   free(query);
}

static bool native_samples_attachment(const struct native_sampler_bindings *bindings,
                                      const struct native_render_batch *batch)
{
   native_foreach_texture(i, bindings) {
      const struct pipe_sampler_view *view = bindings->textures[i];
      if (!view)
         continue;
      if (batch->depth && view->texture == &batch->depth->base)
         return true;
      for (unsigned c = 0; c < ARRAY_SIZE(batch->colors); c++)
         if (batch->colors[c] && view->texture == &batch->colors[c]->base)
            return true;
   }
   return false;
}

static struct pvr_native_stencil_state native_stencil_face(const struct pipe_stencil_state *state,
                                                            uint8_t reference)
{
   /* Gallium puts INVERT after the wrap operations, unlike Rogue. */
   static const uint8_t op[] = {
      [PIPE_STENCIL_OP_KEEP] = 0, [PIPE_STENCIL_OP_ZERO] = 1,
      [PIPE_STENCIL_OP_REPLACE] = 2, [PIPE_STENCIL_OP_INCR] = 3,
      [PIPE_STENCIL_OP_DECR] = 4, [PIPE_STENCIL_OP_INVERT] = 5,
      [PIPE_STENCIL_OP_INCR_WRAP] = 6, [PIPE_STENCIL_OP_DECR_WRAP] = 7,
   };
   return (struct pvr_native_stencil_state) {
      .control = (state->func << 25) | (op[state->fail_op] << 22) |
                 (op[state->zfail_op] << 19) | (op[state->zpass_op] << 16) |
                 (state->valuemask << 8) | state->writemask,
      .reference = reference,
   };
}

/* Primitive types whose draws can append index lists to the same encoded
 * state. Line width and Bresenham rasterization are part of that state. */
static bool native_inheritable_topology(enum pvr_native_topology topology)
{
   return pvr_native_is_triangle(topology) || topology == PVR_NATIVE_LINE_LIST ||
          topology == PVR_NATIVE_LINE_STRIP;
}

static bool native_prepare_draw(struct native_render_batch *batch,
                                struct pvr_native_draw_memory *mem, struct pvr_native_draw_pds *pds,
                                void *background_code, uint8_t *eot_code,
                                struct pvr_native_draw_streams *commands,
                                const struct pvr_native_draw_info *info,
                                uint32_t index_list[8], unsigned *index_words)
{
   struct native_draw_state *state = &batch->draw_state;
   if (info->index_split.first_count || info->xfb || info->geometry || info->framebuffer_layer || info->fragment_spill[2] || info->depth_range ||
       info->fragment_scratch_dwords ||
       (pvr_native_is_line(info->topology) && !native_inheritable_topology(info->topology)) ||
       (!info->indices && !native_inheritable_topology(info->topology))) {
      state->terminate_ppp = 0;
      return pvr_native_prepare_draw(mem, pds, background_code, eot_code, commands, info);
   }

   const struct pvr_native_viewport *viewport = info->viewport;
   const struct pvr_native_stencil_state *stencil = info->stencil_state;
   const struct native_draw_state_key key = {
      .vertex_usc = info->vertex_usc, .fragment_usc = info->fragment_usc,
      .vertex_temps = info->vertex_temps, .fragment_temps = info->fragment_temps,
      .vertex_inputs = info->vertex_inputs, .vertex_outputs = info->vertex_outputs,
      .stream_count = info->stream_count,
      .varying_layout = info->varying.smooth | (info->varying.flat << 8) |
                        (info->varying.noperspective << 16) | (info->varying.provoking_vertex << 24),
      .vertex_constants = info->constant_dwords, .fragment_constants = info->fragment_constant_dwords,
      .fragment_literals = info->fragment_literal_dwords | (info->fragment_spill_dwords << 16),
      .texture_slots = info->texture_slots,
      .width = info->width, .height = info->height, .topology = info->topology, .cull = viewport->cull,
      .depth_compare = info->depth_state ? info->depth_state->compare : 0,
      .scissor_index = info->scissor_index,
      .stencil_control = {stencil ? stencil[0].control : 0, stencil ? stencil[1].control : 0},
      .stencil_references = stencil ? stencil[0].reference | (stencil[1].reference << 8) : 0,
      .restart_index = info->restart_index,
      .flags = (info->depth != 0) | ((info->depth_state && info->depth_state->write) << 1) |
               (info->triangle_merge << 2) |
               (info->reads_color << 3) | (info->punch_through << 4) | (info->varying.w << 5) |
               (viewport->depth_clip << 6) | ((info->blend_constants != NULL) << 7) |
               (info->skip_fragment << 8) | (info->varying.z << 9) |
               (info->reads_front_face << 10) | (info->front_face_op << 11) |
               (info->varying.point_coords << 13) | ((info->depth_bias != NULL) << 14) |
               ((stencil != NULL) << 15) | ((info->visibility != 0) << 16) | (info->depth_feedback << 17) |
               (info->clip_planes << 18) | (info->primitive_restart << 26) | (info->sample_rate_full << 27) |
               ((uint32_t)info->isp_user_pass << 28),
      .scale = {fui(viewport->scale[0]), fui(viewport->scale[1]), fui(viewport->scale[2])},
      .translate = {fui(viewport->translate[0]), fui(viewport->translate[1]), fui(viewport->translate[2])},
   };
   const void *values[] = {info->texture, info->fragment_constants, info->fragment_literals, info->blend_constants};
   const unsigned words[] = {info->texture_slots * PVR_NATIVE_TEXTURE_STATE_DWORDS,
                             info->fragment_constant_dwords, info->fragment_literal_dwords,
                             info->blend_constants ? PVR_NATIVE_BLEND_CONSTANT_DWORDS : 0};
   const size_t stream_bytes = info->stream_count * sizeof(info->streams[0]);
   bool same = info->continues_render && state->terminate_ppp &&
               (!info->constant_dwords || info->reuse_vertex_constants) &&
               !memcmp(&key, &state->key, sizeof(key)) &&
               !memcmp(info->streams, state->streams, stream_bytes);
   unsigned offset = 0;
   for (unsigned i = 0; same && i < ARRAY_SIZE(values); ++i) {
      if (words[i] && memcmp(values[i], state->fragment + offset, words[i] * sizeof(uint32_t)))
         same = false;
      offset += words[i];
   }
   if (same) {
      /* The preceding PPP, shared data and fetch program stay live in this
       * render slot until its fragment fence. Only the index list varies.
       */
      unsigned tail;
      if (!pvr_native_encode_vdm_indices(index_list, state->terminate_ppp, info->vertex_count,
                                         info->indices, info->index_size, info->index_bias,
                                         info->topology, info->instance_count, &tail))
         return false;
      *index_words = tail + 3;
      assert(*index_words <= 8);
      commands->geometry[8] = batch->streams.geometry[8];
      return true;
   }

   if (!pvr_native_prepare_draw(mem, pds, background_code, eot_code, commands, info))
      return false;
   state->key = key;
   memcpy(state->streams, info->streams, stream_bytes);
   offset = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(values); ++i) {
      if (words[i])
         memcpy(state->fragment + offset, values[i], words[i] * sizeof(uint32_t));
      offset += words[i];
   }
   state->terminate_ppp = info->state + offsetof(struct pvr_native_ppp, terminate);
   return true;
}

static bool
native_prepare_graphics_spill(struct native_screen *screen, struct native_spill_buffer *spill,
                              unsigned bytes)
{
   unsigned stride = ALIGN_POT(bytes, sizeof(uint32_t));
   if (stride <= spill->stride)
      return true;

   const size_t instances = rogue_get_total_instance_count(&screen->info);
   /* Keep the resident-invocation layout stable while earlier draws run. */
   if (!native_finish_draws_locked(screen) ||
       !native_compute_reserve_buffer(screen, &spill->bo, ALIGN_POT(stride * instances, page_size)))
      return false;

   spill->stride = stride;
   return true;
}

static void
native_write_private_buffer(uint32_t *words, const struct native_spill_buffer *buffer, bool enabled)
{
   const uint64_t address = enabled ? buffer->bo.address : 0;
   words[0] = address;
   words[1] = address >> 32;
   words[2] = enabled ? buffer->stride : 0;
}

/* Evaluate the limited set of float vertex expressions needed for a
 * sampling-grid proof. Only read bytes from private, fully CPU-written
 * buffers at the same revision. Unknown producers fall back immediately. */
static bool
native_grid_value(const struct native_context *ctx, nir_scalar s, uint64_t vertex,
                  unsigned depth, float *value)
{
   s = nir_scalar_chase_movs(s);
   if (!depth || s.def->bit_size != 32)
      return false;
   if (nir_scalar_is_const(s)) {
      *value = nir_scalar_as_float(s);
      return isfinite(*value);
   }
   if (nir_scalar_is_alu(s)) {
      nir_alu_instr *alu = nir_scalar_as_alu(s);
      if (alu->op != nir_op_fadd && alu->op != nir_op_fmul && alu->op != nir_op_ffma)
         return false;
      float a, b, c;
      if (!native_grid_value(ctx, nir_scalar_chase_alu_src(s, 0), vertex, depth - 1, &a) ||
          !native_grid_value(ctx, nir_scalar_chase_alu_src(s, 1), vertex, depth - 1, &b))
         return false;
      if (alu->op == nir_op_ffma) {
         if (!native_grid_value(ctx, nir_scalar_chase_alu_src(s, 2), vertex, depth - 1, &c))
            return false;
         *value = fmaf(a, b, c);
      } else {
         *value = alu->op == nir_op_fadd ? a + b : a * b;
      }
      return fabsf(*value) <= 2.0f;
   }
   const nir_variable *input = pvr_native_filter_input(s, s.comp);
   const struct native_vertex_elements *ve = ctx->elements;
   if (!input || input->data.location < VERT_ATTRIB_GENERIC0 ||
       input->data.location >= VERT_ATTRIB_GENERIC0 + ve->count)
      return false;
   unsigned elem = input->data.location - VERT_ATTRIB_GENERIC0;
   enum pipe_format fmt = ve->formats[input->data.location];
   if ((fmt != PIPE_FORMAT_R32G32_FLOAT && fmt != PIPE_FORMAT_R32G32B32_FLOAT &&
        fmt != PIPE_FORMAT_R32G32B32A32_FLOAT) || s.comp >= util_format_get_nr_components(fmt) ||
       ve->attrs[elem].divisor)
      return false;
   unsigned vb = ve->attrs[elem].buffer;
   const struct native_resource *res = (const struct native_resource *)ctx->vertices[vb];
   if (!res || !native_stable_buffer(res) || !res->bo.map ||
       !res->cpu_vertex_revision || res->cpu_vertex_revision != res->revision ||
       (res->base.bind & ~(PIPE_BIND_VERTEX_BUFFER | PIPE_BIND_INDEX_BUFFER | PIPE_BIND_CONSTANT_BUFFER)))
      return false;
#ifdef HAVE_POWERVR
   if (res->shared || res->scanout)
      return false;
#endif
   uint64_t offset = (uint64_t)ctx->vertex_offset[vb] + ve->attrs[elem].offset +
                     vertex * ve->attrs[elem].stride + s.comp * sizeof(float);
   if (offset + sizeof(float) > res->base.width0)
      return false;
   memcpy(value, (const uint8_t *)res->bo.map + offset, sizeof(*value));
   return fabsf(*value) <= 2.0f;
}

/* If each triangle maps whole screen pixels to whole texels at unit slope
 * and constant W, the fragment texcoords land on centers throughout it.
 * Bound the triangle conditioning and require integral vertex positions so
 * subpixel rasterization cannot shift the interpolation across a texel. */
static bool
native_point_centers(const struct native_context *ctx, const struct pipe_draw_start_count_bias *draw,
                     enum pvr_native_topology topology, const struct pipe_draw_info *info,
                     const struct native_indexed_draw *indexed, const unsigned extent[2])
{
   if (indexed || !info || info->instance_count != 1 || !ctx->elements || !ctx->has_viewport ||
       !ctx->rasterizer || !ctx->rasterizer->half_pixel_center || ctx->rasterizer->force_persample_interp ||
       ctx->rasterizer->poly_smooth || ctx->rasterizer->conservative_raster_mode ||
       ctx->rasterizer->fill_front != PIPE_POLYGON_MODE_FILL || ctx->rasterizer->fill_back != PIPE_POLYGON_MODE_FILL ||
       topology != PVR_NATIVE_TRI_LIST || !draw->count || draw->count > 48 || draw->count % 3 ||
       ctx->vs->info.vs.window_space_position || ctx->vs->info.clip_distance_array_size ||
       ctx->vs->info.cull_distance_array_size || ctx->vs->info.writes_memory)
      return false;
   const nir_variable *varying = NULL;
   nir_foreach_shader_in_variable(var, ctx->fs) {
      if (varying || var->data.location < VARYING_SLOT_VAR0 || var->data.location_frac ||
          var->data.compact || var->data.sample || var->data.centroid || var->data.interpolation == INTERP_MODE_FLAT)
         return false;
      varying = var;
   }
   const nir_intrinsic_instr *pos = pvr_native_filter_output(ctx->vs, VARYING_SLOT_POS);
   const nir_intrinsic_instr *uv = varying ? pvr_native_filter_output(ctx->vs, varying->data.location) : NULL;
   if (!pos || !uv || pos->src[1].ssa->num_components != 4 || uv->src[1].ssa->num_components < 2)
      return false;
   nir_scalar w = nir_scalar_resolved(pos->src[1].ssa, 3);
   if (!nir_scalar_is_const(w) || nir_scalar_as_float(w) != 1.0)
      return false;
   for (unsigned tri = 0; tri < draw->count; tri += 3) {
      double win[2][3], texel[2][3];
      for (unsigned v = 0; v < 3; v++) {
         uint64_t index = (uint64_t)draw->start + tri + v;
         float z;
         if (!native_grid_value(ctx, nir_get_scalar(pos->src[1].ssa, 2), index, 5, &z) || z < 0 || z > 1)
            return false;
         for (unsigned axis = 0; axis < 2; axis++) {
            float clip, tex;
            if (!native_grid_value(ctx, nir_get_scalar(pos->src[1].ssa, axis), index, 5, &clip) ||
                !native_grid_value(ctx, nir_get_scalar(uv->src[1].ssa, axis), index, 5, &tex) ||
                fabsf(clip) > 1 || tex < 0 || tex > 1)
               return false;
            win[axis][v] = (double)clip * ctx->viewport.scale[axis] + ctx->viewport.translate[axis];
            texel[axis][v] = (double)tex * extent[axis];
            if (win[axis][v] != nearbyint(win[axis][v]) || fabs(win[axis][v]) > 2048)
               return false;
         }
      }
      double ax = win[0][1] - win[0][0], ay = win[1][1] - win[1][0];
      double bx = win[0][2] - win[0][0], by = win[1][2] - win[1][0];
      double span = MAX4(fabs(ax), fabs(ay), fabs(bx), fabs(by));
      if (span < 1 || 16 * fabs(ax * by - ay * bx) < span * span)
         return false;
      for (unsigned axis = 0; axis < 2; axis++) {
         bool match = false;
         for (int direction = -1; direction <= 1; direction += 2) {
            double bias = nearbyint(texel[axis][0] - direction * win[axis][0]);
            bool aligned = true;
            for (unsigned v = 0; v < 3; v++)
               aligned &= fabs(texel[axis][v] - (direction * win[axis][v] + bias)) <= 1.0 / 4096.0;
            match |= aligned;
         }
         if (!match)
            return false;
      }
   }
   return true;
}

static bool
native_filter_read_vec2(const struct native_context *ctx, const struct pipe_draw_start_count_bias *draw,
                        unsigned location, float vec[2][4])
{
   const struct native_vertex_elements *ve = ctx->elements;
   if (location < VERT_ATTRIB_GENERIC0 || location >= VERT_ATTRIB_GENERIC0 + ve->count ||
       ve->formats[location] != PIPE_FORMAT_R32G32_FLOAT)
      return false;

   unsigned elem = location - VERT_ATTRIB_GENERIC0;
   unsigned vb = ve->attrs[elem].buffer;
   const struct native_resource *vertices = (const struct native_resource *)ctx->vertices[vb];
   unsigned stride = ve->attrs[elem].stride;
   const unsigned read_only_binds = PIPE_BIND_VERTEX_BUFFER | PIPE_BIND_INDEX_BUFFER | PIPE_BIND_CONSTANT_BUFFER;
   if (!vertices || !vertices->stream_upload || !vertices->bo.map || !stride || ve->attrs[elem].divisor ||
       !(vertices->base.bind & PIPE_BIND_VERTEX_BUFFER) || (vertices->base.bind & ~read_only_binds))
      return false;
#ifdef HAVE_POWERVR
   if (vertices->shared || vertices->scanout)
      return false;
#endif

   uint64_t offset = (uint64_t)ctx->vertex_offset[vb] + ve->attrs[elem].offset +
                     (uint64_t)draw->start * stride;
   if (offset + 3ull * stride + 2 * sizeof(float) > vertices->base.width0)
      return false;

   const uint8_t *start = (const uint8_t *)vertices->bo.map + offset;
   for (unsigned i = 0; i < 4; i++) {
      float xy[2];
      memcpy(xy, start + i * stride, sizeof(xy));
      vec[0][i] = xy[0];
      vec[1][i] = xy[1];
   }
   return true;
}

/* CPU-written upload BOs are already mapped. Prove the grid from the actual
 * four vertices instead of trying to infer phase from texture dimensions. */
static struct pvr_native_filter_draw_key
native_filter_key(const struct native_context *ctx, const struct pipe_draw_start_count_bias *draw,
                  enum pvr_native_topology topology, const struct pipe_draw_info *info,
                  const struct native_indexed_draw *indexed, unsigned samples, double phase[2])
{
   struct pvr_native_filter_draw_key key = {0};
   if (indexed || !info || info->instance_count != 1 || draw->count != 4 ||
       topology != PVR_NATIVE_TRI_STRIP || samples != 1 || !ctx->has_viewport || !ctx->elements ||
       ctx->gs || ctx->tcs || ctx->tes || !ctx->rasterizer || !ctx->rasterizer->half_pixel_center ||
       ctx->rasterizer->force_persample_interp || ctx->vertex_uniforms.dwords || ctx->fragment_uniforms.dwords)
      return key;

   const struct pipe_sampler_view *view = ctx->fragment_samplers.textures[0];
   const struct pipe_sampler_state *sampler = ctx->fragment_samplers.samplers[0];
   if (!view || !sampler || view->target != PIPE_TEXTURE_2D || view->is_tex2d_from_buf ||
       view->u.tex.first_level != view->u.tex.last_level || view->texture->nr_samples > 1 ||
       sampler->reduction_mode != PIPE_TEX_REDUCTION_WEIGHTED_AVERAGE ||
       sampler->min_img_filter != PIPE_TEX_FILTER_LINEAR || sampler->mag_img_filter != PIPE_TEX_FILTER_LINEAR ||
       sampler->min_mip_filter != PIPE_TEX_MIPFILTER_NONE || sampler->compare_mode || sampler->unnormalized_coords ||
       sampler->max_anisotropy > 1 || sampler->wrap_s != PIPE_TEX_WRAP_CLAMP_TO_EDGE ||
       sampler->wrap_t != PIPE_TEX_WRAP_CLAMP_TO_EDGE || !util_format_is_unorm(view->format) ||
       util_format_is_srgb(view->format) || util_format_is_depth_or_stencil(view->format))
      return key;

   const nir_variable *varying = NULL;
   nir_foreach_shader_in_variable(var, ctx->fs) {
      if (varying || var->data.location < VARYING_SLOT_VAR0 || var->data.location_frac ||
          var->data.sample || var->data.centroid || var->data.interpolation == INTERP_MODE_FLAT)
         return key;
      varying = var;
   }

   unsigned position_attr, uv_attr;
   float clip[2][4], uv[2][4];
   if (!varying || !pvr_native_filter_vertex_attributes(ctx->vs, varying->data.location,
                                                        &position_attr, &uv_attr) ||
       !native_filter_read_vec2(ctx, draw, position_attr, clip) ||
       !native_filter_read_vec2(ctx, draw, uv_attr, uv))
      return key;

   unsigned extent[2] = { u_minify(view->texture->width0, view->u.tex.first_level),
                          u_minify(view->texture->height0, view->u.tex.first_level) };
   for (unsigned axis = 0; axis < 2; axis++) {
      for (unsigned i = 0; i < 4; i++) {
         if (!(clip[axis][i] >= -1.0f && clip[axis][i] <= 1.0f) ||
             !(uv[axis][i] >= 0.0f && uv[axis][i] <= 1.0f))
            return (struct pvr_native_filter_draw_key){0};
      }
      if (pvr_native_filter_grid_axis(clip[axis], uv[axis], ctx->viewport.scale[axis],
                                      ctx->viewport.translate[axis], extent[axis], &phase[axis]))
         key.extent[axis] = extent[axis];
   }
   if (key.extent[0] || key.extent[1])
      key.varying = varying->data.location;
   return key;
}

/* A single strip which overwrites the whole attachment does not need its
 * old tile color. Check the private vertex data as well as shader coverage. */
static bool
native_overwrites_color(const struct native_context *ctx,
                        const struct pipe_draw_start_count_bias *draw,
                        unsigned width, unsigned height)
{
   const struct pipe_rasterizer_state *rast = ctx->rasterizer;
   const struct pipe_blend_state *blend = ctx->blend;
   if (!rast || !ctx->has_viewport || !ctx->elements || !ctx->vs || !ctx->fs ||
       !blend || blend->rt[0].blend_enable || blend->rt[0].colormask != PIPE_MASK_RGBA ||
       blend->logicop_enable || blend->advanced_blend_func || blend->alpha_to_coverage ||
       (ctx->dsa && ctx->dsa->alpha_enabled) || ctx->gs || ctx->tes || ctx->tcs ||
       ctx->vs->info.vs.window_space_position || ctx->vs->info.clip_distance_array_size ||
       ctx->vs->info.cull_distance_array_size ||
       (ctx->vs->info.outputs_written & (VARYING_BIT_VIEWPORT | VARYING_BIT_LAYER)) ||
       rast->clip_plane_enable ||
       rast->poly_smooth || rast->poly_stipple_enable || rast->conservative_raster_mode ||
       rast->fill_front != PIPE_POLYGON_MODE_FILL || rast->fill_back != PIPE_POLYGON_MODE_FILL ||
       (ctx->fs->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_SAMPLE_MASK)))
      return false;
   const nir_intrinsic_instr *out = pvr_native_filter_output(ctx->fs, FRAG_RESULT_DATA0);
   if (!out)
      out = pvr_native_filter_output(ctx->fs, FRAG_RESULT_COLOR);
   const nir_intrinsic_instr *pos = pvr_native_filter_output(ctx->vs, VARYING_SLOT_POS);
   if (!out || out->src[1].ssa->num_components != 4 || !pos || pos->src[1].ssa->num_components != 4)
      return false;
   nir_scalar z = nir_scalar_resolved(pos->src[1].ssa, 2);
   nir_scalar w = nir_scalar_resolved(pos->src[1].ssa, 3);
   if (!nir_scalar_is_const(z) || nir_scalar_as_float(z) != 0.0f ||
       !nir_scalar_is_const(w) || nir_scalar_as_float(w) != 1.0f)
      return false;
   const nir_variable *input = pvr_native_filter_forwarded_vec2(pos->src[1].ssa);
   float clip[2][4], span[2];
   if (!input || !native_filter_read_vec2(ctx, draw, input->data.location, clip))
      return false;
   for (unsigned axis = 0; axis < 2; axis++) {
      unsigned edge = axis + 1;
      for (unsigned v = 0; v < 4; v++)
         if ((clip[axis][v] != -1.0f && clip[axis][v] != 1.0f) ||
             clip[axis][v] != clip[axis][v & edge])
            return false;
      float a = clip[axis][0] * ctx->viewport.scale[axis] + ctx->viewport.translate[axis];
      float b = clip[axis][edge] * ctx->viewport.scale[axis] + ctx->viewport.translate[axis];
      if (MIN2(a, b) != 0.0f || MAX2(a, b) != (axis ? height : width))
         return false;
      span[axis] = b - a;
   }
   bool front = ((span[0] * span[1]) < 0) == rast->front_ccw;
   return !(rast->cull_face & (front ? PIPE_FACE_FRONT : PIPE_FACE_BACK));
}

/* Reuse the actual RGBA8 result of an opaque, fully covering texture draw.
 * The same source generation, geometry, sampler state and programs must
 * match before making that snapshot the attachment's logical contents.
 */
static bool
native_full_color_key(struct native_context *ctx,
                      const struct pipe_draw_start_count_bias *draw,
                    const struct native_shader_pair *pair,
                    struct pvr_native_filter_draw_key filter,
                    const uint32_t texture[PVR_NATIVE_TEXTURE_STATE_DWORDS],
                    struct native_color_snapshot_key *key)
{
   const struct pipe_sampler_view *view = ctx->fragment_samplers.textures[0];
   const struct pipe_rasterizer_state *rast = ctx->rasterizer;
   const struct pipe_blend_state *blend = ctx->blend;
   if (!rast ||
       ctx->vs->info.vs.window_space_position || ctx->vs->info.clip_distance_array_size ||
       ctx->vs->info.cull_distance_array_size || ctx->vs->info.writes_memory ||
       rast->scissor || rast->poly_smooth || rast->poly_stipple_enable || rast->clip_plane_enable ||
       rast->conservative_raster_mode || rast->fill_front != PIPE_POLYGON_MODE_FILL ||
       rast->fill_back != PIPE_POLYGON_MODE_FILL || (ctx->dsa && ctx->dsa->alpha_enabled) ||
       (blend && (blend->logicop_enable || blend->advanced_blend_func || blend->alpha_to_one ||
                  blend->rt[0].colormask != PIPE_MASK_RGBA)))
      return false;

   if (blend && blend->rt[0].blend_enable) {
      const struct pipe_rt_blend_state *rt = &blend->rt[0];
      if (native_sampler_swizzle(view->format, view->swizzle_a) != PIPE_SWIZZLE_1 ||
          rt->rgb_func != PIPE_BLEND_ADD || rt->alpha_func != PIPE_BLEND_ADD ||
          rt->rgb_src_factor != PIPE_BLENDFACTOR_SRC_ALPHA ||
          rt->alpha_src_factor != PIPE_BLENDFACTOR_SRC_ALPHA ||
          rt->rgb_dst_factor != PIPE_BLENDFACTOR_INV_SRC_ALPHA ||
          rt->alpha_dst_factor != PIPE_BLENDFACTOR_INV_SRC_ALPHA)
         return false;
   }
   const nir_intrinsic_instr *pos = pvr_native_filter_output(ctx->vs, VARYING_SLOT_POS);
   if (!pos)
      return false;
   nir_scalar z = nir_scalar_resolved(pos->src[1].ssa, 2);
   if (!nir_scalar_is_const(z) || nir_scalar_as_float(z) != 0.0)
      return false;
   unsigned position, coordinate;
   if (!pvr_native_filter_direct_sample(ctx->fs, filter.varying) ||
       !pvr_native_filter_vertex_attributes(ctx->vs, filter.varying, &position, &coordinate) ||
       !native_filter_read_vec2(ctx, draw, position, key->clip) ||
       !native_filter_read_vec2(ctx, draw, coordinate, key->uv))
      return false;

   float windows[2][4];
   for (unsigned axis = 0; axis < 2; axis++) {
      unsigned edge = axis + 1;
      float extent = filter.extent[axis];
      for (unsigned i = 0; i < 4; i++) {
         float clip = key->clip[axis][i], uv = key->uv[axis][i];
         windows[axis][i] = clip * ctx->viewport.scale[axis] + ctx->viewport.translate[axis];
         if ((clip != -1.0f && clip != 1.0f) || (uv != 0.0f && uv != 1.0f) ||
             clip != key->clip[axis][i & edge] || uv != key->uv[axis][i & edge])
            return false;
      }
      if (MIN2(windows[axis][0], windows[axis][edge]) != 0.0f ||
          MAX2(windows[axis][0], windows[axis][edge]) != extent)
         return false;
   }
   bool ccw = (windows[0][1] - windows[0][0]) * (windows[1][2] - windows[1][0]) < 0;
   bool front = ccw == rast->front_ccw;
   if (rast->cull_face & (front ? PIPE_FACE_FRONT : PIPE_FACE_BACK))
      return false;
   key->vs_size = pco_shader_binary_size(pair->vs);
   key->fs_size = pco_shader_binary_size(pair->fs);
   if (key->vs_size > sizeof(key->vs) || key->fs_size > sizeof(key->fs))
      return false;
   memcpy(key->texture, texture, sizeof(key->texture));
   key->viewport = ctx->viewport;
   memcpy(key->vs, pco_shader_binary_data(pair->vs), key->vs_size);
   memcpy(key->fs, pco_shader_binary_data(pair->fs), key->fs_size);
   return true;
}

static bool
native_snapshot_key(struct native_screen *screen, struct native_context *ctx,
                    struct native_resource *target, const struct pipe_draw_start_count_bias *draw,
                    const struct native_shader_pair *pair,
                    struct pvr_native_filter_draw_key filter,
                    const uint32_t texture[PVR_NATIVE_TEXTURE_STATE_DWORDS],
                    struct native_color_snapshot_key *key)
{
   const struct pipe_sampler_view *view = ctx->fragment_samplers.textures[0];
   const struct pipe_rasterizer_state *rast = ctx->rasterizer;
   const unsigned private_bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW;
   if (!view || !rast || !filter.extent[0] || !filter.extent[1] ||
       !target->pristine_clear || target->base.bind != private_bind ||
       target->base.target != PIPE_TEXTURE_2D || target->base.last_level ||
       (target->twiddled ? !target->compression_header : !target->bo.map) ||
       target->texture_maps || !native_blit_rgba8(target->base.format) ||
       target->bo.size < 128 * 1024 || target->bo.size - target->compression_header > 4 * 1024 * 1024)
      return false;

   const struct native_resource *source = (const struct native_resource *)view->texture;
   if (source == target || source->base.bind != private_bind || source->twiddled ||
       source->base.target != PIPE_TEXTURE_2D || source->base.last_level ||
       !source->bo.map || source->texture_maps || source->pending_clear || !source->revision ||
       (screen->snapshot.active && screen->snapshot.owner == source) ||
       view->u.tex.first_level || view->u.tex.first_layer ||
       filter.extent[0] != target->base.width0 || filter.extent[1] != target->base.height0)
      return false;
#ifdef HAVE_POWERVR
   if (target->shared || target->scanout || source->shared || source->scanout)
      return false;
#endif
   if (!native_full_color_key(ctx, draw, pair, filter, texture, key))
      return false;
   key->source_revision = source->revision;
   return true;
}

/* The proven full overwrite allows replacing the storage without a copy.
 * Wait for older reads before releasing the linear allocation. */
static bool
native_compress_snapshot_target(struct native_screen *screen, struct native_resource *target)
{
   if (target->twiddled ||
       (target->base.format != PIPE_FORMAT_R8G8B8A8_UNORM &&
        target->base.format != PIPE_FORMAT_B8G8R8A8_UNORM) ||
       !pvr_native_fbc_extent_supported(target->base.width0, target->base.height0) ||
       !PVR_HAS_FEATURE(&screen->info, tpu_image_state_v2) ||
       PVR_GET_FEATURE_VALUE(&screen->info, fbcdc_algorithm, 0) != 50)
      return true;

   size_t body = align(native_mip_layout(&target->base, 1, NULL), page_size);
   if (body > 4 * 1024 * 1024)
      return true;
   size_t header = align(body / 32, page_size);
   struct pvr_native_bo packed = {0};
   if (native_create_resource_bo_locked(screen, &packed, body + header, 0))
      return true;
   if (!native_finish_draws_locked(screen)) {
      native_compute_free_buffer(screen, &packed);
      return false;
   }
   native_compute_free_buffer(screen, &target->bo);
   target->bo = packed;
   target->stride = 0;
   target->twiddled = true;
   target->compression_header = header;
   return true;
}

static bool
native_snapshot_copy_key(struct native_screen *screen, struct native_context *ctx,
                         struct native_resource *target, const struct pipe_draw_start_count_bias *draw,
                         const struct native_shader_pair *pair, struct pvr_native_filter_draw_key filter,
                         const uint32_t texture[PVR_NATIVE_TEXTURE_STATE_DWORDS],
                         struct native_color_snapshot_key *key, bool flipped[2])
{
   const struct native_color_snapshot *snapshot = &screen->snapshot;
   const struct pipe_sampler_view *view = ctx->fragment_samplers.textures[0];
   const struct native_resource *source = view ? (const struct native_resource *)view->texture : NULL;
   const unsigned private_bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW;
   if (!source || source != snapshot->owner || source == target ||
       !snapshot->valid || snapshot->active || !snapshot->generation ||
       snapshot->storage_revision != source->revision ||
       source->pending_clear || source->texture_maps || target->texture_maps ||
       view->format != source->base.format || view->u.tex.first_level || view->u.tex.first_layer ||
       view->target != PIPE_TEXTURE_2D || target->base.target != PIPE_TEXTURE_2D ||
       target->base.last_level || target->base.array_size != 1 ||
       (target->base.bind != private_bind && !target->legacy_linear_scanout) ||
       !native_blit_rgba8(target->base.format) ||
       (ctx->blend && ctx->blend->rt[0].blend_enable) ||
       filter.extent[0] != target->base.width0 || filter.extent[1] != target->base.height0)
      return false;
#ifdef HAVE_POWERVR
   if (source->shared || source->scanout || target->shared || target->scanout)
      return false;
#endif
   if (!native_full_color_key(ctx, draw, pair, filter, texture, key))
      return false;
   /* Keep the original sampler and channel conversion. Map the damage to
    * the destination in the same orientation as the actual full quad. */
   for (unsigned axis = 0; axis < 2; axis++) {
      for (unsigned v = 0; v < 4; v++) {
         float xy = key->clip[axis][v] * ctx->viewport.scale[axis] + ctx->viewport.translate[axis];
         float uv = key->uv[axis][v];
         if (!v)
            flipped[axis] = xy != uv * filter.extent[axis];
         if (xy != (flipped[axis] ? 1.0f - uv : uv) * filter.extent[axis])
            return false;
      }
   }
   key->source_revision = snapshot->generation;
   return true;
}

/* Filled triangles can only modify tiles intersecting their window-space
 * vertex bounds. Read the private upload already used by vertex fetch. */
static bool
native_snapshot_draw_damage(const struct native_context *ctx, const struct pipe_draw_start_count_bias *draw,
                       enum pvr_native_topology topology, const struct pipe_draw_info *info,
                       const struct native_indexed_draw *indexed, const unsigned min[2],
                       const unsigned max[2], struct pipe_scissor_state *clip)
{
   const struct pipe_rasterizer_state *rast = ctx->rasterizer;
   if (indexed || !info || info->instance_count != 1 || draw->count != 4 ||
       topology != PVR_NATIVE_TRI_STRIP || ctx->gs || ctx->tcs || ctx->tes ||
       !ctx->has_viewport || !ctx->elements || !rast || rast->rasterizer_discard ||
       rast->fill_front != PIPE_POLYGON_MODE_FILL || rast->fill_back != PIPE_POLYGON_MODE_FILL ||
       rast->conservative_raster_mode != PIPE_CONSERVATIVE_RASTER_OFF)
      return false;

   const nir_intrinsic_instr *pos = pvr_native_filter_output(ctx->vs, VARYING_SLOT_POS);
   if (!pos || pos->src[1].ssa->num_components != 4)
      return false;
   nir_scalar w = nir_scalar_resolved(pos->src[1].ssa, 3);
   if (!nir_scalar_is_const(w) || nir_scalar_as_float(w) != 1.0f)
      return false;

   const nir_variable *input = pvr_native_filter_forwarded_vec2(pos->src[1].ssa);
   float position[2][4];
   if (!input || !native_filter_read_vec2(ctx, draw, input->data.location, position))
      return false;

   unsigned lo[2], hi[2];
   for (unsigned axis = 0; axis < 2; axis++) {
      double low = INFINITY, high = -INFINITY;
      for (unsigned v = 0; v < 4; v++) {
         float ndc = position[axis][v];
         if (!(ndc >= -1.0f && ndc <= 1.0f))
            return false;
         double window = (double)ndc * ctx->viewport.scale[axis] + ctx->viewport.translate[axis];
         if (!isfinite(window))
            return false;
         low = MIN2(low, window);
         high = MAX2(high, window);
      }
      /* Cover viewport and hardware subpixel rounding at each edge. */
      lo[axis] = CLAMP(floor(low) - 1.0, min[axis], max[axis]);
      hi[axis] = CLAMP(ceil(high) + 1.0, min[axis], max[axis]);
      if (lo[axis] >= hi[axis])
         return false;
   }
   *clip = (struct pipe_scissor_state){lo[0],lo[1],hi[0],hi[1]};
   return true;
}

/* A masked clear is often expressed as a draw by state trackers. A complete
 * alpha write to a private texture makes later samples' alpha constant until
 * its storage revision changes.
 */
static bool
native_draw_defines_opaque_alpha(const struct native_context *ctx,
                                 const struct native_resource *color,
                                 const struct pipe_draw_start_count_bias *draw,
                                 const uint32_t *fragment, unsigned fragment_dwords)
{
   const struct pipe_rasterizer_state *rast = ctx->rasterizer;
   const struct pipe_blend_state *blend = ctx->blend;
   const struct native_vertex_elements *ve = ctx->elements;
   if (!blend || blend->rt[0].colormask != PIPE_MASK_A || blend->rt[0].blend_enable ||
       blend->logicop_enable || blend->alpha_to_coverage || blend->alpha_to_one ||
       blend->advanced_blend_func || !ctx->vs->info.internal || !ctx->fs->info.internal ||
       ctx->vs->num_outputs != 1 || ctx->fs->num_outputs != 1 ||
       ctx->vs->info.writes_memory || ctx->fs->info.writes_memory ||
       ctx->vs->info.vs.window_space_position || ctx->vs->info.clip_distance_array_size ||
       ctx->vs->info.cull_distance_array_size || !ctx->has_viewport || !rast || !ve ||
       rast->cull_face || rast->scissor || rast->poly_smooth || rast->poly_stipple_enable ||
       rast->clip_plane_enable || rast->conservative_raster_mode ||
       rast->fill_front != PIPE_POLYGON_MODE_FILL || rast->fill_back != PIPE_POLYGON_MODE_FILL ||
       (ctx->dsa && ctx->dsa->alpha_enabled) ||
       color->base.bind != (PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW) ||
       color->base.target != PIPE_TEXTURE_2D || color->base.last_level ||
       color->base.array_size != 1 || color->texture_maps || color->damage.maxx ||
       color->base.format != ctx->color_slice[0].format ||
       !native_blit_rgba8(color->base.format))
      return false;

#ifdef HAVE_POWERVR
   if (color->shared || color->scanout)
      return false;
#endif

   const nir_intrinsic_instr *store = pvr_native_filter_output(ctx->fs, FRAG_RESULT_COLOR);
   const nir_intrinsic_instr *pos = pvr_native_filter_output(ctx->vs, VARYING_SLOT_POS);
   if (!store || !pos || fragment_dwords < 4 || fragment[3] != fui(1.0f) ||
       !ctx->fs->info.first_ubo_is_default_ubo)
      return false;

   nir_def *output = store->src[1].ssa;
   nir_instr *source = nir_def_instr(output);
   if (output->num_components != 4 || output->bit_size != 32 ||
       source->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_instr *load = nir_instr_as_intrinsic(source);
   if (load->intrinsic != nir_intrinsic_load_ubo || !nir_src_is_const(load->src[0]) ||
       !nir_src_is_const(load->src[1]) || nir_src_as_uint(load->src[0]) ||
       nir_src_as_uint(load->src[1]))
      return false;

   nir_def *position = pos->src[1].ssa;
   if (position->num_components != 4)
      return false;
   const nir_variable *input = pvr_native_filter_forwarded_vec2(position);
   if (!input || pvr_native_filter_input(nir_get_scalar(position, 2), 2) != input ||
       pvr_native_filter_input(nir_get_scalar(position, 3), 3) != input ||
       input->data.location < VERT_ATTRIB_GENERIC0 ||
       input->data.location >= VERT_ATTRIB_GENERIC0 + ve->count)
      return false;

   const enum pipe_format format = ve->formats[input->data.location];
   if (format != PIPE_FORMAT_R32G32B32_FLOAT && format != PIPE_FORMAT_R32G32B32A32_FLOAT)
      return false;

   const unsigned components = format == PIPE_FORMAT_R32G32B32_FLOAT ? 3 : 4;
   const size_t vertex_bytes = components * sizeof(float);
   const unsigned elem = input->data.location - VERT_ATTRIB_GENERIC0;
   const unsigned vb = ve->attrs[elem].buffer;
   const size_t stride = ve->attrs[elem].stride;
   const struct native_resource *vertices = (const struct native_resource *)ctx->vertices[vb];
   const unsigned read_only = PIPE_BIND_VERTEX_BUFFER | PIPE_BIND_INDEX_BUFFER | PIPE_BIND_CONSTANT_BUFFER;
   /* The single-thread stream uploader keeps its mapping open while a
    * draw uses a populated range. These buffers have no GPU writers.
    */
   if (!vertices || !vertices->stream_upload || !vertices->bo.map || !stride ||
       ve->attrs[elem].divisor || !(vertices->base.bind & PIPE_BIND_VERTEX_BUFFER) ||
       (vertices->base.bind & ~read_only))
      return false;
#ifdef HAVE_POWERVR
   if (vertices->shared || vertices->scanout)
      return false;
#endif
   uint64_t offset = (uint64_t)ctx->vertex_offset[vb] + ve->attrs[elem].offset +
                     (uint64_t)draw->start * stride;
   if (offset + 3 * stride + vertex_bytes > vertices->base.width0)
      return false;

   unsigned corners = 0, previous = 0;
   for (unsigned i = 0; i < 4; ++i) {
      /* A three-component vertex format supplies W = 1. */
      float vertex[4] = {0.0f, 0.0f, 0.0f, 1.0f};
      memcpy(vertex, (const uint8_t *)vertices->bo.map + offset + i * stride, vertex_bytes);
      if ((vertex[0] != -1.0f && vertex[0] != 1.0f) ||
          (vertex[1] != -1.0f && vertex[1] != 1.0f) ||
          !(vertex[2] >= 0.0f && vertex[2] <= 1.0f) || vertex[3] != 1.0f)
         return false;
      const unsigned corner = (vertex[0] > 0.0f) | ((vertex[1] > 0.0f) << 1);
      if ((corners & BITFIELD_BIT(corner)) || (i && (previous ^ corner) == 3))
         return false;
      corners |= BITFIELD_BIT(corner);
      previous = corner;
   }

   return fabsf(ctx->viewport.scale[0]) == color->base.width0 * 0.5f &&
          fabsf(ctx->viewport.scale[1]) == color->base.height0 * 0.5f &&
          ctx->viewport.translate[0] == color->base.width0 * 0.5f &&
          ctx->viewport.translate[1] == color->base.height0 * 0.5f;
}

/* Keep CPU uploads and ordinary reads in their original layout. A stable,
 * repeatedly filtered image can amortize one transfer into a private TFBC
 * copy. The source remains authoritative across maps, copies and rendering. */
static void
native_filtered_texture_locked(struct native_screen *screen, struct native_resource *src,
                               struct pvr_native_texture_info *info)
{
   if (!src->revision || src->twiddled || src->compression_header || src->pending_clear ||
       src->texture_maps || !src->bo.map || src->base.target != PIPE_TEXTURE_2D ||
       src->base.flags != PIPE_RESOURCE_FLAG_TEXTURING_MORE_LIKELY || src->base.last_level ||
       src->base.nr_samples > 1 || src->base.bind != (PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET) ||
       (src->base.format != PIPE_FORMAT_R8G8B8X8_UNORM && src->base.format != PIPE_FORMAT_B8G8R8X8_UNORM) ||
       !pvr_native_fbc_extent_supported(src->base.width0, src->base.height0))
      return;
#ifdef HAVE_POWERVR
   if (src->shared || src->scanout)
      return;
#endif
   struct native_filter_cache *cache = &screen->filter_cache;
   if (cache->revision != src->revision || cache->address != src->bo.address) {
      if (cache->observed != src->revision) {
         cache->observed = src->revision;
         return;
      }
      if (screen->render.batch.count || !PVR_HAS_FEATURE(&screen->info, tpu_image_state_v2) ||
          PVR_GET_FEATURE_VALUE(&screen->info, fbcdc_algorithm, 0) != 50)
         return;
      size_t body = align(native_mip_layout(&src->base, 1, NULL), page_size);
      size_t header = align(body / 32, page_size);
      if (!body || body > 4 * 1024 * 1024 || !native_finish_draws_locked(screen))
         return;
      if (cache->bo.size < body + header) {
         struct pvr_native_bo next = {0};
         if (native_create_resource_bo_locked(screen, &next, body + header, 0))
            return;
         if (!native_compute_free_buffer(screen, &cache->bo))
            screen->lost = true;
         cache->bo = next;
      }
      struct native_resource target = {
         .base = src->base, .bo = cache->bo, .twiddled = true, .compression_header = header,
      };
      const struct pipe_box box = {.width = src->base.width0, .height = src->base.height0, .depth = 1};
      cache->revision = 0;
      if (native_transfer_copy_locked(screen, &target, src, &box, &box, &box, false, false, false,
                                      src->base.format, src->base.format, NULL) ||
          !native_finish_draws_locked(screen))
         return;
      cache->revision = src->revision;
      cache->address = src->bo.address;
      cache->header = header;
   }
   info->address = cache->bo.address + cache->header;
   info->pitch = 0;
   info->twiddled = true;
   info->fbc = PVR_NATIVE_FBC_8X8;
}

/* Integer box sums are separable. Keep one row of vertical sums and slide
 * the horizontal window over it. This also handles kernels wider than a
 * dimension and arbitrary signed origins without reading outside the image. */
static unsigned box_index(int i, int size, unsigned wrap)
{
   if ((unsigned)i < (unsigned)size)
      return i;
   if (wrap == PIPE_TEX_WRAP_CLAMP_TO_EDGE)
      return CLAMP(i, 0, size - 1);
   return ((i % size) + size) % size;
}

static bool native_fill_box_sums(const struct native_resource *src, const struct native_box_key *key,
                                 uint8_t *destination, unsigned pitch)
{
   const struct pvr_point_box *box = &key->box;
   const unsigned width = src->base.width0, height = src->base.height0;
   const uint8_t *pixels = src->bo.map;
   const unsigned shift = util_logbase2_ceil(box->width * box->height);
   const bool single_plane = box->store_scale != 0.0f;
   uint8_t values[PVR_POINT_MAX_READS * 255 + 1];
   if (single_plane) {
      for (unsigned i = 0; i <= 255 * box->width * box->height; i++) {
         float product = i * box->store_scale;
         values[i] = MIN2(255.0, floor(product * 255.0 + 0.5));
      }
   }
   uint8_t *low = single_plane ? NULL : destination + (size_t)pitch * height;
   uint16_t (*columns)[4] = calloc(width, sizeof(*columns));
   if (!columns)
      return false;
   for (unsigned j = 0; j < box->height; ++j) {
      unsigned row = box_index(box->top + (int)j, height, key->wrap[1]);
      const uint8_t *add = pixels + row * src->stride;
      for (unsigned x = 0; x < width; ++x)
         for (unsigned c = 0; c < 4; ++c)
            columns[x][c] += add[4 * x + c];
   }
   for (unsigned y = 0; y < height; ++y) {
      unsigned sum[6] = {0, 0, 0, 0, 0, 255 * box->width * box->height};
      for (unsigned j = 0; j < box->width; ++j) {
         unsigned x = box_index(box->left + (int)j, width, key->wrap[0]);
         for (unsigned c = 0; c < 4; ++c)
            sum[c] += columns[x][c];
      }
      for (unsigned x = 0; x < width; ++x) {
         unsigned left = box_index((int)x + box->left, width, key->wrap[0]);
         unsigned right = box_index((int)(x + box->width) + box->left, width, key->wrap[0]);
         for (unsigned c = 0; c < 4; ++c) {
            unsigned value = sum[key->swizzle[c]];
            if (single_plane) {
               destination[4 * x + c] = values[value];
            } else {
               destination[4 * x + c] = value >> shift;
               low[4 * x + c] = value & BITFIELD_MASK(shift);
            }
         }
         for (unsigned c = 0; c < 4; ++c)
            sum[c] = sum[c] - columns[left][c] + columns[right][c];
      }
      destination += pitch;
      if (low)
         low += pitch;
      unsigned top = box_index((int)y + box->top, height, key->wrap[1]);
      unsigned bottom = box_index((int)(y + box->height) + box->top, height, key->wrap[1]);
      const uint8_t *drop = pixels + top * src->stride, *add = pixels + bottom * src->stride;
      for (unsigned x = 0; x < width; ++x)
         for (unsigned c = 0; c < 4; ++c)
            columns[x][c] += (int)add[4 * x + c] - drop[4 * x + c];
   }
   free(columns);
   return true;
}

static bool native_same_box_key(const struct native_box_key *a, const struct native_box_key *b)
{
   return a->revision == b->revision && a->program == b->program &&
          a->box.left == b->box.left && a->box.top == b->box.top &&
          a->box.width == b->box.width && a->box.height == b->box.height &&
          a->box.store_scale == b->box.store_scale && a->box.render_color == b->box.render_color &&
          !memcmp(a->wrap, b->wrap, sizeof(a->wrap)) &&
          !memcmp(a->swizzle, b->swizzle, sizeof(a->swizzle));
}

static bool native_box_texture_locked(struct native_screen *screen, const struct native_context *ctx,
                                      unsigned slot, const struct pvr_point_box *box, uint32_t *texture,
                                      struct native_box_key *prepare)
{
   const struct pipe_sampler_view *view = ctx->fragment_samplers.textures[slot];
   const struct pipe_sampler_state *sampler = ctx->fragment_samplers.samplers[slot];
   const struct native_resource *src = (const struct native_resource *)view->texture;
   if (!native_owns_resource(&screen->base, &src->base) ||
       !src->revision || src->pending_clear || src->texture_maps || src->write_maps ||
       ctx->vs->info.writes_memory || view->format != src->base.format || src->base.last_level ||
       src->base.depth0 != 1 || src->base.array_size != 1 || src->base.nr_storage_samples > 1 ||
       (src->base.bind & ~(PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET)) ||
       (src->base.flags & (PIPE_RESOURCE_FLAG_MAP_PERSISTENT | PIPE_RESOURCE_FLAG_MAP_COHERENT)) ||
       (screen->snapshot.active && screen->snapshot.owner == src) || ctx->depth == &src->base)
      return false;
#ifdef HAVE_POWERVR
   if (src->shared || src->scanout)
      return false;
#endif
   for (unsigned i = 0; i < ARRAY_SIZE(ctx->color); ++i)
      if (ctx->color[i] == &src->base || (screen->render.batch.count && screen->render.batch.colors[i] == src))
         return false;
   unsigned width = src->base.width0, height = src->base.height0;
   bool single_plane = box->store_scale != 0.0f || box->render_color;
   unsigned pitch = align(width * 4, 64), plane_height = single_plane ? height : 2 * height;
   if (plane_height > 2048 || !pvr_native_fbc_extent_supported(width, plane_height) ||
       !PVR_HAS_FEATURE(&screen->info, tpu_image_state_v2) ||
       PVR_GET_FEATURE_VALUE(&screen->info, fbcdc_algorithm, 0) != 50)
      return false;
   if (!box->render_color &&
       (src->twiddled || src->compression_header || !src->bo.map ||
        src->stride < width * 4 || (size_t)src->stride * height > src->bo.size))
      return false;
   if (box->render_color && !ctx->fragment_state->filter_id)
      ctx->fragment_state->filter_id = ++screen->resource_revision;
   const struct native_box_key key = {
      .program = box->render_color ? ctx->fragment_state->filter_id : 0,
      .revision = src->revision, .box = *box, .wrap = {sampler->wrap_s, sampler->wrap_t},
      .swizzle = {native_sampler_swizzle(view->format, view->swizzle_r),
                  native_sampler_swizzle(view->format, view->swizzle_g),
                  native_sampler_swizzle(view->format, view->swizzle_b),
                  native_sampler_swizzle(view->format, view->swizzle_a)},
   };
   struct native_box_cache *cache = &screen->box_cache;
   if (!native_same_box_key(&cache->key, &key)) {
      if (!native_same_box_key(&cache->observed, &key)) {
         cache->observed = key;
         cache->uses = 0;
      }
      if (cache->uses < 3) {
         ++cache->uses;
         return false;
      }
      if (box->render_color) {
         /* Try once per stable key, including unsupported internal draws. */
         if (cache->uses == 3) {
            ++cache->uses;
            *prepare = key;
         }
         return false;
      }
      if (screen->render.batch.count || !native_finish_draws_locked(screen))
         return false;
      /* Transfer the two independent byte planes as ordinary RGBA8. The
       * integer sampler can read the exact same physical bits losslessly. */
      struct native_resource upload = {
         .base = {.target = PIPE_TEXTURE_2D, .format = PIPE_FORMAT_R8G8B8A8_UNORM,
                  .width0 = width, .height0 = plane_height, .depth0 = 1, .array_size = 1},
         .stride = pitch,
      };
      size_t body = align(native_mip_layout(&upload.base, 1, NULL), page_size);
      if (!body || body > 8 * 1024 * 1024)
         return false;
      unsigned header = align(body / 32, page_size);
      if (native_create_resource_bo_locked(screen, &upload.bo, align((size_t)pitch * plane_height, page_size),
                                           DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS))
         return false;
      bool ok = upload.bo.map && native_fill_box_sums(src, &key, upload.bo.map, pitch);
      if (ok && cache->bo.size < body + header) {
         struct pvr_native_bo next = {0};
         ok = !native_create_resource_bo_locked(screen, &next, body + header, 0);
         if (ok) {
            if (!native_compute_free_buffer(screen, &cache->bo))
               screen->lost = true;
            cache->bo = next;
         }
      }
      if (ok) {
         struct native_resource target = {
            .base = upload.base, .bo = cache->bo, .twiddled = true, .compression_header = header,
         };
         const struct pipe_box region = {.width = width, .height = plane_height, .depth = 1};
         cache->key.revision = 0;
         ok = !native_transfer_copy_locked(screen, &target, &upload, &region, &region, &region, false,
                                           false, false, upload.base.format, upload.base.format, NULL) &&
              native_finish_draws_locked(screen);
      }
      native_compute_free_buffer(screen, &upload.bo);
      if (!ok)
         return false;
      cache->header = header;
      cache->key = key;
   }
   const struct pvr_native_texture_info info = {
      .address = cache->bo.address + cache->header, .width = width, .height = plane_height,
      .levels = 1, .samples = 1,
      .format = single_plane ? PIPE_FORMAT_R8G8B8A8_UNORM : PIPE_FORMAT_R8G8B8A8_UINT,
      .twiddled = true, .fbc = PVR_NATIVE_FBC_8X8,
      .swizzle = {0, 1, 2, 3}, .wrap_s = native_wrap(sampler->wrap_s), .wrap_t = native_wrap(sampler->wrap_t),
   };
   return pvr_native_encode_texture(texture, &info);
}

static bool channel_wrap(unsigned wrap)
{
   return wrap == PIPE_TEX_WRAP_REPEAT || wrap == PIPE_TEX_WRAP_CLAMP_TO_EDGE ||
          wrap == PIPE_TEX_WRAP_MIRROR_REPEAT;
}

static bool channel_source(const struct native_screen *screen, const struct native_context *ctx,
                           const struct pipe_sampler_view *view)
{
   if (!view || view->target != PIPE_TEXTURE_2D || !view->texture ||
       view->texture->target != PIPE_TEXTURE_2D || view->format != view->texture->format ||
       (view->format != PIPE_FORMAT_R8G8B8A8_UNORM && view->format != PIPE_FORMAT_R8G8B8X8_UNORM) ||
       view->u.tex.first_level || view->u.tex.last_level != view->texture->last_level ||
       view->u.tex.first_layer || view->u.tex.last_layer)
      return false;
   const struct native_resource *res = (const struct native_resource *)view->texture;
   if (!native_owns_resource(&screen->base, &res->base) || !res->twiddled || res->compression_header ||
       res->pending_clear || res->texture_maps || res->write_maps || !res->bo.map || !res->revision ||
       res->base.nr_samples > 1 || res->base.nr_storage_samples > 1 || res->base.array_size != 1 ||
       res->base.depth0 != 1 || !(res->base.bind & PIPE_BIND_SAMPLER_VIEW) ||
       (res->base.bind & ~(PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET)) ||
       (res->base.flags & (PIPE_RESOURCE_FLAG_MAP_PERSISTENT | PIPE_RESOURCE_FLAG_MAP_COHERENT)) ||
       (screen->snapshot.active && screen->snapshot.owner == res) || ctx->depth == &res->base)
      return false;
#ifdef HAVE_POWERVR
   if (res->shared || res->scanout)
      return false;
#endif
   for (unsigned i = 0; i < ARRAY_SIZE(ctx->color); ++i) {
      if (ctx->color[i] == &res->base ||
          (screen->render.batch.count && screen->render.batch.colors[i] == res))
         return false;
   }
   return true;
}

/* Screen-local storage is private and bounded. Source revisions are unique
 * across resources and writes. Drain prior GPU readers and writers before
 * replacing a cached image. A changing pair uses the original bindings. */
static struct native_resource *
native_channel_image_locked(struct native_screen *screen, struct native_context *ctx,
                            const struct native_fragment_state *fs)
{
   const struct native_sampler_bindings *bindings = &ctx->fragment_samplers;
   const struct pipe_sampler_view *rgb = bindings->textures[fs->rgb];
   const struct pipe_sampler_view *red = bindings->textures[fs->red];
   const struct pipe_sampler_state *a = bindings->samplers[fs->rgb];
   const struct pipe_sampler_state *b = bindings->samplers[fs->red];
   if (!a || !b || (a != b && memcmp(a, b, sizeof(*a))) || a->compare_mode ||
       a->unnormalized_coords || a->max_anisotropy > 1 || !channel_wrap(a->wrap_s) ||
       !channel_wrap(a->wrap_t) || !channel_source(screen, ctx, rgb) ||
       !channel_source(screen, ctx, red) || rgb->texture == red->texture ||
       (fs->needs_opaque && native_sampler_swizzle(rgb->format, rgb->swizzle_a) != PIPE_SWIZZLE_1) ||
       rgb->swizzle_r != PIPE_SWIZZLE_X || rgb->swizzle_g != PIPE_SWIZZLE_Y ||
       rgb->swizzle_b != PIPE_SWIZZLE_Z || red->swizzle_r != PIPE_SWIZZLE_X ||
       rgb->texture->width0 != red->texture->width0 || rgb->texture->height0 != red->texture->height0 ||
       rgb->texture->last_level != red->texture->last_level)
      return NULL;

   const struct native_resource *x = (const struct native_resource *)rgb->texture;
   const struct native_resource *y = (const struct native_resource *)red->texture;
   struct native_channel_cache *cache = &screen->channel_cache;
   if (cache->revisions[0] == x->revision && cache->revisions[1] == y->revision &&
       cache->addresses[0] == x->bo.address && cache->addresses[1] == y->bo.address)
      return cache->image;
   /* Populate the first entry immediately, so stable shader specialization
    * also starts on the first draw. Require reuse before replacing it. */
   if (cache->image &&
       (cache->observed[0] != x->revision || cache->observed[1] != y->revision)) {
      cache->observed[0] = x->revision;
      cache->observed[1] = y->revision;
      return NULL;
   }

   size_t bytes = native_mip_layout(&x->base, x->base.last_level + 1, NULL);
   if (!bytes || bytes > 4 * 1024 * 1024 || bytes > x->bo.size || bytes > y->bo.size ||
       !native_finish_draws_locked(screen))
      return NULL;
   if (!cache->image) {
      cache->image = calloc(1, sizeof(*cache->image));
      if (!cache->image)
         return NULL;
   }
   struct native_resource *image = cache->image;
   if (image->bo.size < bytes) {
      struct pvr_native_bo replacement = {0};
      if (native_create_resource_bo_locked(screen, &replacement, align(bytes, page_size),
                                           DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS))
         return NULL;
      native_compute_free_buffer(screen, &image->bo);
      image->bo = replacement;
   }
   if (!image->bo.map)
      return NULL;
   image->base = (struct pipe_resource){
      .screen = &screen->base, .target = PIPE_TEXTURE_2D, .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .bind = PIPE_BIND_SAMPLER_VIEW, .width0 = x->base.width0, .height0 = x->base.height0,
      .depth0 = 1, .array_size = 1, .last_level = x->base.last_level,
   };
   image->twiddled = true;
   image->image_layer_stride = x->image_layer_stride;
   const uint32_t *color = x->bo.map, *scalar = y->bo.map;
   uint32_t *packed = image->bo.map;
   for (size_t i = 0; i < bytes / sizeof(*packed); ++i)
      packed[i] = (color[i] & 0xffffffu) | (scalar[i] << 24);
   image->revision = ++screen->resource_revision;
   cache->revisions[0] = x->revision;
   cache->revisions[1] = y->revision;
   cache->addresses[0] = x->bo.address;
   cache->addresses[1] = y->bo.address;
   return image;
}

#include "pvr_native_mesh_bounds.h"
#include "pvr_native_view_cull.h"

static void native_render_filter_locked(struct native_screen *screen, struct native_context *ctx,
                                        unsigned slot, const struct native_box_key *key);

static bool native_draw_locked(struct native_screen *screen, struct native_context *ctx,
                               const uint64_t *scratch,
                               const struct pipe_draw_start_count_bias *draw,
                               enum pvr_native_topology topology,
                               const struct native_indexed_draw *indexed, const struct pipe_draw_info *draw_info,
                               unsigned gs_primitive_base, unsigned gs_invocation, unsigned gs_first_vertex,
                               unsigned draw_instance);

#include "pvr_native_constant_filter.h"

static bool
native_cover_constant_filter(struct native_screen *screen, struct native_context *ctx,
                             const struct pipe_draw_start_count_bias *draw,
                             struct pvr_native_filter_draw_key filter, const uint32_t *fragment, unsigned words,
                             const unsigned min[2], const unsigned max[2],
                             unsigned width, unsigned height, const struct native_resource *target)
{
   struct native_color_snapshot *snapshot = &screen->snapshot;
   const struct pipe_sampler_view *view = ctx->fragment_samplers.textures[0];
   const struct pipe_rasterizer_state *rast = ctx->rasterizer;
   const struct pipe_blend_state *blend = ctx->blend;
   if (!view || !rast || !words || words % 2 || !snapshot->valid || !snapshot->owner ||
       target == snapshot->owner ||
       view->texture != &snapshot->owner->base || view->format != view->texture->format ||
       view->u.tex.first_level || view->u.tex.first_layer || view->u.tex.last_layer ||
       view->swizzle_r != PIPE_SWIZZLE_X || view->swizzle_g != PIPE_SWIZZLE_Y ||
       view->swizzle_b != PIPE_SWIZZLE_Z ||
       (!snapshot->active && (snapshot->regions.full ||
                              snapshot->storage_revision != snapshot->owner->revision)) ||
       rast->poly_smooth || rast->poly_stipple_enable ||
       rast->clip_plane_enable || rast->conservative_raster_mode ||
       rast->fill_front != PIPE_POLYGON_MODE_FILL || rast->fill_back != PIPE_POLYGON_MODE_FILL ||
       ctx->vs->info.writes_memory || ctx->vs->info.vs.window_space_position ||
       ctx->vs->info.clip_distance_array_size || ctx->vs->info.cull_distance_array_size ||
       ctx->fs->info.writes_memory || ctx->fs->info.fs.uses_discard ||
       util_bitcount64(ctx->fs->info.outputs_written) != 1 ||
       (ctx->dsa && ctx->dsa->alpha_enabled) ||
       (ctx->queries_enabled && (ctx->query || ctx->primitives_generated || ctx->primitives_emitted)) ||
       (blend && (blend->logicop_enable || blend->advanced_blend_func || blend->alpha_to_coverage ||
                  blend->rt[0].blend_enable || blend->rt[0].colormask != PIPE_MASK_RGBA)))
      return true;

   const nir_intrinsic_instr *output = pvr_native_filter_output(ctx->fs, FRAG_RESULT_DATA0);
   if (!output)
      output = pvr_native_filter_output(ctx->fs, FRAG_RESULT_COLOR);
   if (!output || output->src[1].ssa->num_components != 4)
      return true;
   nir_def *color = output->src[1].ssa;
   for (unsigned c = 0; c < 3; c++) {
      if (nir_scalar_is_const(nir_scalar_resolved(color, c)))
         return true;
   }
   nir_scalar alpha = nir_scalar_resolved(color, 3);
   if (!nir_scalar_is_const(alpha) || nir_scalar_as_float(alpha) != 1.0f)
      return true;

   /* Only take the fast path when all weights are nonnegative, all taps
    * fit in the classified halo, and constant RGBA8 survives rounding. */
   double weight = 0;
   unsigned halo = 2;
   for (unsigned i = 0; i < words; i += 2) {
      double offset = uif(fragment[i]) * filter.extent[0];
      float tap = uif(fragment[i + 1]);
      if (!(fabs(offset) <= MAX2(filter.extent[0], filter.extent[1]) && tap >= 0))
         return true;
      halo = MAX2(halo, (unsigned)ceil(fabs(offset)) + 2);
      weight += tap;
   }
   if (fabs(weight - 1.0) > 1.0 / 1024)
      return true;

   double origin[2];
   int direction[2];
   struct pipe_scissor_state box;
   if (!native_constant_filter_geometry(ctx, draw, filter, min, max, origin, direction, &box))
      return true;

   native_classify_snapshot_locked(screen, snapshot);
   if (screen->lost)
      return false;
   if (!snapshot->classifier.valid || screen->render.batch.count != 1)
      return true;

   struct native_constant_filter_rect rects[native_constant_max_rects];
   unsigned count = native_constant_filter_rects(snapshot, &box, origin, direction, halo, rects);
   if (!count)
      return true;

   struct native_constant_filter_pass *pass = snapshot->constant_pass;
   if (!pass)
      snapshot->constant_pass = pass = native_constant_filter_pass_create(screen);
   if (!pass)
      return true;

   struct native_render *render = &screen->render;
   unsigned slot = render->next_slot;
   if (!native_wait_render_slot(screen, &render->slots[slot]))
      return false;
   struct native_context *fill = &pass->ctx;
   fill->color[0] = ctx->color[0];
   fill->color_slice[0] = ctx->color_slice[0];
   fill->framebuffer_width = width;
   fill->framebuffer_height = height;
   fill->priority = ctx->priority;
   fill->blend = blend;
   fill->viewport = (struct pipe_viewport_state){
      .scale = {width * 0.5f, height * 0.5f, 1},
      .translate = {width * 0.5f, height * 0.5f, 0},
   };
   fill->vertex_offset[0] = slot * native_constant_vertex_stride;
   struct native_constant_filter_vertex *vertices =
      (void *)((uint8_t *)pass->vertex.bo.map + fill->vertex_offset[0]);
   const struct pipe_draw_start_count_bias mesh = {
      .count = native_constant_filter_vertices(vertices, rects, count, width, height),
   };

   /* The ISP removes hidden opaque fragments within one user pass. The
    * original geometry still supplies all interpolation along boundaries. */
   render->batch.ctx = fill;
   bool drawn = native_draw_locked(screen, fill, NULL, &mesh, PVR_NATIVE_TRI_LIST,
                                   NULL, NULL, 0, 0, 0, 0);
   if (render->batch.ctx == fill)
      render->batch.ctx = ctx;
   return drawn;
}

struct native_geometry_replays {
   unsigned ordinal, segments, stride, remaining, consumed;
};

/* One original primitive, multiple invocation/segment parameters. Keep
 * the verified PPP, index tuple, fetch and USC programs for every replay.
 * Each launch still gets an independent shared-register upload. All new
 * command and parameter storage belongs to the first draw's fence slot. */
static unsigned
native_extend_geometry_replay(uint8_t *mem, uint8_t *pds,
                              const struct pvr_native_draw_info *info,
                              struct pvr_native_draw_streams *commands,
                              const struct pvr_native_shader_resources *resources,
                              unsigned parameter_word, const struct native_geometry_replays *range,
                              unsigned draw_budget)
{
   const struct pvr_native_draw_memory *base = (const void *)mem;
   const struct pvr_native_draw_pds *programs = (const void *)pds;
   const unsigned command_words = commands->vdm_tail - base->vdm;
   const unsigned shared_bytes = info->constant_dwords * sizeof(uint32_t);
   const unsigned shared_stride = ALIGN_POT(shared_bytes, 16);
   const unsigned base_shared = info->vertex_constants - info->state;
   const unsigned start = ALIGN_POT(base_shared + shared_bytes, 16);
   const unsigned pds_start = ALIGN_POT(sizeof(*programs), 16);
   const unsigned command_bytes = command_words * sizeof(uint32_t);
   if (start + 3 * sizeof(uint32_t) >= render_command_stride || draw_budget < 2)
      return 1;

   unsigned extra = MIN2(range->remaining, draw_budget) - 1;
   extra = MIN2(extra, (page_size - pds_start) / 16);
   extra = MIN2(extra, (render_command_stride - start - 3 * sizeof(uint32_t)) /
                       (shared_stride + command_bytes));
   if (!extra)
      return 1;
   unsigned stream_offset = start + extra * shared_stride;
   uint32_t *next = (void *)(mem + stream_offset);
   const uint64_t stream_address = info->state + stream_offset;
   for (unsigned i = 0; i < extra; ++i) {
      unsigned offset = start + i * shared_stride;
      unsigned ordinal = range->ordinal + 1 + i;
      uint32_t *shared = (void *)(mem + offset);
      memcpy(shared, mem + base_shared, shared_bytes);
      unsigned word = parameter_word;
      if (resources->geometry_instanced)
         shared[word++] = ordinal / range->segments;
      if (resources->geometry_segmented)
         shared[word] = (ordinal % range->segments) * range->stride;

      /* A single DOUTD reads four PDS data words, aligned to 16 bytes. */
      unsigned descriptor = pds_start + i * 16;
      uint32_t *dma = (void *)(pds + descriptor);
      memcpy(dma, programs->shared_data, 16);
      uint64_t shared_address = info->state + offset;
      dma[0] = shared_address;
      dma[1] = shared_address >> 32;
      memcpy(next, base->vdm, command_bytes);
      next[1] = info->pds_offset + descriptor;
      next += command_words;
   }
   memcpy(next, commands->vdm_tail, 3 * sizeof(*next));
   commands->vdm_tail[0] = 0x80000000 | (uint32_t)(stream_address >> 32);
   commands->vdm_tail[1] = stream_address;
   commands->vdm_tail = next;
   return extra + 1;
}

/* The command slot of the batch's next draw, waiting for an older render
 * that still owns it in the shared ring. UINT_MAX on a wait failure. */
static unsigned native_batch_command_slot(struct native_screen *screen, unsigned ordinal)
{
   struct native_render *render = &screen->render;
   if (ordinal < local_draws_per_slot)
      return shared_command_draws + render->next_slot * local_draws_per_slot + ordinal;
   unsigned slot = (render->command_cursor + ordinal - local_draws_per_slot) % shared_command_draws;
   struct native_render_slot *owner = &render->slots[render->command_owner[slot]];
   if (owner->busy &&
       (slot + shared_command_draws - owner->first_command) % shared_command_draws < owner->command_count &&
       !native_wait_render_slot(screen, owner))
      return UINT_MAX;
   return slot;
}

/* Continue the batch's VDM stream in the index list area of a command slot. */
static void native_link_index_lists(struct native_render_batch *batch, struct native_render *render,
                                    unsigned slot)
{
   struct pvr_native_draw_memory *memory =
      (void *)((uint8_t *)render->commands.map + slot * render_command_stride);
   const uint64_t link = render->commands.address + slot * render_command_stride +
                         offsetof(struct pvr_native_draw_memory, index_lists);
   batch->tail[0] = 0x80000000 | (uint32_t)(link >> 32); /* VDM STREAM_LINK */
   batch->tail[1] = (uint32_t)link;
   batch->tail = memory->index_lists;
   batch->index_room = ARRAY_SIZE(memory->index_lists);
}

/* Fragment textures that a later draw can sample through the same encoded
 * state: no buffer or imported texture, and none is an attachment of the
 * batch, which would need ordering between the draws. */
static bool native_inheritable_fragment_textures(const struct native_context *ctx,
                                                 const struct native_render_batch *batch,
                                                 uint32_t slots)
{
   u_foreach_bit(slot, slots) {
      const struct pipe_sampler_view *view = ctx->fragment_samplers.textures[slot];
      if (!view || view->target == PIPE_BUFFER || !view->texture)
         return false;
      const struct native_resource *texture = (const struct native_resource *)view->texture;
#ifdef HAVE_POWERVR
      if (texture->shared)
         return false;
#endif
      if (texture == batch->depth || texture == (const struct native_resource *)ctx->depth)
         return false;
      for (unsigned i = 0; i < ARRAY_SIZE(batch->colors); i++) {
         if (texture == batch->colors[i] || view->texture == ctx->color[i])
            return false;
      }
   }
   return true;
}

static bool native_emit_draw_locked(struct native_screen *screen, struct native_context *ctx,
                               const uint64_t *scratch,
                               const struct pipe_draw_start_count_bias *draw,
                               enum pvr_native_topology topology,
                               const struct native_indexed_draw *indexed, const struct pipe_draw_info *draw_info,
                               unsigned gs_primitive_base, unsigned gs_invocation, unsigned gs_first_vertex,
                               unsigned draw_instance, bool *compile_failed, struct native_geometry_replays *replays)
{
   const struct native_vertex_elements *ve = ctx->elements ? ctx->elements : &native_empty_elements;
   enum pvr_native_topology raster_topology = topology;
   if (ctx->gs) {
      switch (ctx->gs->info.gs.output_primitive) {
      case MESA_PRIM_POINTS: raster_topology = PVR_NATIVE_POINT_LIST; break;
      case MESA_PRIM_LINE_STRIP: raster_topology = PVR_NATIVE_LINE_STRIP; break;
      case MESA_PRIM_TRIANGLE_STRIP: raster_topology = PVR_NATIVE_TRI_STRIP; break;
      default: return native_draw_failure("unsupported geometry output topology");
      }
   }
   struct native_resource *depth = (struct native_resource *)ctx->depth;
   bool stencil_only = depth && depth->base.format == PIPE_FORMAT_S8_UINT;
   bool packed_zs = depth && pvr_native_zs_packed(depth->base.format);
   bool discard = ctx->rasterizer && ctx->rasterizer->rasterizer_discard;
   struct native_query *geometry_query = ctx->gs && ctx->queries_enabled ? ctx->primitives_generated : NULL;
   bool pre_raster_work = ctx->xfb_count || geometry_query || (ctx->vs && ctx->vs->info.writes_memory) ||
                          (ctx->gs && ctx->gs->info.writes_memory);
   bool depth_test = !discard && depth && !stencil_only && ctx->dsa && ctx->dsa->depth_enabled;
   bool stencil_test = !discard && (stencil_only || packed_zs) && ctx->dsa && ctx->dsa->stencil[0].enabled;
   bool zs_test = depth_test || stencil_test;
   const struct pipe_blend_state *blend = ctx->blend;
   struct native_render *render = &screen->render;
   struct native_render_batch *batch = &render->batch;
   /* A run of indexed draws can reuse the last fully validated fetch, PPP
    * and shader state. Append to its owned command range under the same
    * lock. Resource revisions and graphics bindings invalidate the proof. */
   if (indexed && batch->count && batch->ctx == ctx && !scratch && draw_info &&
       indexed->vertex_count <= batch->inherited_vertex_limit &&
       ctx->draw_generation == batch->inherited_state &&
       screen->resource_revision == batch->inherited_resources &&
       batch->count + batch->inherited_draws + 1 < batch_draw_limit &&
       topology == batch->draw_state.key.topology && !indexed->primitive_restart &&
       draw_info->instance_count == 1 && !draw_info->start_instance && !draw_instance &&
       !(ctx->queries_enabled && (ctx->query || ctx->primitives_generated || ctx->primitives_emitted))) {
      if (batch->index_room < 8) {
         /* The last list is full, or the draw's own commands ended the stream. */
         unsigned slot = native_batch_command_slot(screen, batch->count);
         if (slot == UINT_MAX)
            return false;
         native_link_index_lists(batch, render, slot);
         batch->count++;
      }
      unsigned words;
      if (!pvr_native_encode_vdm_indices(batch->tail, batch->draw_state.terminate_ppp,
                                         draw->count, indexed->address, indexed->size, indexed->bias,
                                         topology, 1, &words))
         return false;
      batch->tail += words;
      batch->index_room -= words;
      batch->inherited_draws++;
      batch->external_fragment_only &= indexed->private_buffer;
      return true;
   }
   /* Since the last draw that set up inheritance, only the vertex default
    * uniforms or the vertex buffers changed. Write the new uniforms and a
    * fetch program for the new buffers in a new command slot, then append
    * their PDS and VDM state and the index list. The PPP and fragment state
    * of the previous draw stay current, as for an inherited draw. */
   const uint64_t constant_delta = ctx->vertex_constant_changes - batch->vertex_upload.constant_changes;
   const uint64_t buffer_delta = ctx->vertex_buffer_changes - batch->vertex_upload.buffer_changes;
   if (batch->count && batch->ctx == ctx && !scratch && draw_info &&
       (constant_delta || buffer_delta || !indexed) &&
       (batch->vertex_upload.ready || batch->vertex_upload.fetch_ready) &&
       ctx->draw_generation - batch->vertex_upload.generation == constant_delta + buffer_delta &&
       (!constant_delta || batch->vertex_upload.ready) &&
       screen->resource_revision == batch->vertex_upload.resources &&
       (!constant_delta ||
        (!ctx->vertex_uniforms.buffer && ctx->vertex_uniforms.dwords == batch->vertex_upload.uniform_dwords &&
         (!batch->vertex_upload.known ||
          native_uniforms_match(batch->vertex_upload.known, native_uniform_data(&ctx->vertex_uniforms),
                                batch->vertex_upload.uniform_dwords)))) &&
       batch->count + batch->inherited_draws + 1 < batch_draw_limit &&
       topology == batch->draw_state.key.topology && (!indexed || !indexed->primitive_restart) &&
       draw_info->instance_count == 1 && !draw_info->start_instance && !draw_instance &&
       !(ctx->queries_enabled && (ctx->query || ctx->primitives_generated || ctx->primitives_emitted))) {
      struct pvr_native_vertex_stream streams[PVR_NATIVE_VERTEX_STREAMS];
      const unsigned stream_count = batch->vertex_upload.stream_count;
      const unsigned vertex_count = indexed ? indexed->vertex_count : draw->count;
      unsigned limit = batch->vertex_upload.vertex_limit;
      /* A non-indexed draw starts its streams at its first vertex. */
      bool fetch = buffer_delta != 0;
      if (buffer_delta || !indexed) {
         /* The same layout reads other buffers. Bound them as at arming. */
         const struct native_resource *owners[PVR_NATIVE_VERTEX_STREAMS];
         const struct pipe_draw_start_count_bias range = indexed ?
            (struct pipe_draw_start_count_bias){.count = indexed->vertex_count} : *draw;
         bool robust = false;
         unsigned count = native_vertex_streams(ctx, &range, 1, 0, 0, 0, &robust, streams, owners);
         limit = count == stream_count && !robust ? UINT_MAX : 0;
         for (unsigned i = 0; limit && i < count; i++) {
            const struct pvr_native_vertex_stream *now = &streams[i];
            const struct pvr_native_vertex_stream *before = &batch->vertex_upload.streams[i];
            if (!native_stable_buffer(owners[i]) || now->stride != before->stride ||
                now->dwords != before->dwords || now->divisor || before->divisor ||
                now->size < now->dwords * 4)
               limit = 0;
            else if (now->stride)
               limit = MIN2(limit, 1 + (now->size - now->dwords * 4) / now->stride);
            fetch |= now->address != before->address;
         }
         if (fetch && !batch->vertex_upload.fetch_ready)
            limit = 0;
      }
      if (limit && vertex_count <= limit && draw->count) {
         uint32_t words[3 + ARRAY_SIZE(batch->vertex_state) + 8];
         unsigned used = 0, slot = UINT_MAX;
         const unsigned uniform_bytes = batch->vertex_upload.uniform_dwords * sizeof(uint32_t);
         const void *uniforms = native_uniform_data(&ctx->vertex_uniforms);
         if (constant_delta || fetch) {
            slot = native_batch_command_slot(screen, batch->count);
            if (slot == UINT_MAX)
               return false;
         }
         const uint64_t state = render->commands.address + slot * render_command_stride;
         const uint32_t pds_offset = render_pds + slot * page_size;
         struct pvr_native_draw_memory *memory =
            (void *)((uint8_t *)render->commands.map + slot * render_command_stride);
         struct pvr_native_draw_pds *pds = (void *)((uint8_t *)render->pds.map + slot * page_size);
         if (constant_delta) {
            const unsigned const_offset = ALIGN_POT(sizeof(struct pvr_native_draw_memory), 64);
            uint8_t *constants = (uint8_t *)memory + const_offset;
            memcpy(constants, uniforms, uniform_bytes);
            if (batch->vertex_literal_dwords)
               memcpy(constants + batch->vertex_upload.literal_start * sizeof(uint32_t), batch->vertex_literals,
                      batch->vertex_literal_dwords * sizeof(uint32_t));
            if (batch->vertex_upload.has_spill)
               memcpy(constants + batch->vertex_upload.spill_start * sizeof(uint32_t),
                      batch->vertex_upload.spill, sizeof(batch->vertex_upload.spill));
            if (batch->vertex_upload.has_scratch)
               memcpy(constants + batch->vertex_upload.scratch_start * sizeof(uint32_t),
                      batch->vertex_upload.scratch, sizeof(batch->vertex_upload.scratch));
            if (!pvr_native_encode_vertex_upload(pds, pds_offset, state + const_offset,
                                                 batch->vertex_upload.shareds,
                                                 batch->vertex_upload.uniform_results,
                                                 batch->vertex_upload.preamble,
                                                 batch->vertex_upload.preamble_temps, words))
               return false;
            used = 3;
         }
         if (fetch) {
            struct pvr_native_vertex_fetch program;
            if (!pvr_native_encode_vertex_fetch(&program, streams, stream_count,
                                                batch->vertex_upload.vertex_usc,
                                                batch->vertex_upload.vertex_temps))
               return false;
            memcpy(pds->fetch_code, program.code, program.code_dwords * sizeof(uint32_t));
            memcpy(pds->fetch_data, program.data, align(program.data_dwords, 4) * sizeof(uint32_t));
            /* VDM_STATE0, fetch data and code, outputs and allocation sizes. */
            uint32_t *vertex_state = words + used;
            memcpy(vertex_state, batch->vertex_upload.vertex_state, sizeof(batch->vertex_upload.vertex_state));
            vertex_state[1] = pds_offset + offsetof(struct pvr_native_draw_pds, fetch_data);
            vertex_state[2] = pds_offset + offsetof(struct pvr_native_draw_pds, fetch_code);
            used += ARRAY_SIZE(batch->vertex_upload.vertex_state);
         }
         unsigned tail;
         if (!pvr_native_encode_vdm_indices(words + used, batch->draw_state.terminate_ppp, draw->count,
                                            indexed ? indexed->address : 0, indexed ? indexed->size : 0,
                                            indexed ? indexed->bias : 0, topology, 1, &tail))
            return false;
         /* The new words end with the PPP terminate and stream terminate. */
         used += tail;
         if (batch->index_room < used + 3) {
            if (slot == UINT_MAX) {
               slot = native_batch_command_slot(screen, batch->count);
               if (slot == UINT_MAX)
                  return false;
            }
            native_link_index_lists(batch, render, slot);
         }
         memcpy(batch->tail, words, (used + 3) * sizeof(*batch->tail));
         batch->tail += used;
         batch->index_room -= used;
         if (constant_delta)
            memcpy(batch->vertex_constants, uniforms, uniform_bytes);
         if (fetch) {
            memcpy(batch->vertex_upload.streams, streams, stream_count * sizeof(*streams));
            memcpy(batch->draw_state.streams, streams, stream_count * sizeof(*streams));
         }
         if (buffer_delta || !indexed) {
            batch->vertex_upload.vertex_limit = limit;
            batch->external_fragment_only = false;
         } else {
            batch->external_fragment_only &= indexed->private_buffer;
         }
         batch->vertex_upload.generation = ctx->draw_generation;
         batch->vertex_upload.constant_changes = ctx->vertex_constant_changes;
         batch->vertex_upload.buffer_changes = ctx->vertex_buffer_changes;
         /* Later identical indexed draws append to this index list. */
         batch->inherited_vertex_limit = limit;
         batch->inherited_state = ctx->draw_generation;
         batch->inherited_resources = batch->vertex_upload.resources;
         if (slot != UINT_MAX)
            batch->count++;
         else
            batch->inherited_draws++;
         return true;
      }
   }
   batch->inherited_vertex_limit = 0;
   const struct pipe_rasterizer_state *rast = ctx->rasterizer;
   struct native_resource *targets[PVR_NATIVE_COLOR_ATTACHMENTS] = {0};
   struct pvr_native_color_surface surfaces[PVR_NATIVE_COLOR_ATTACHMENTS] = {{0}};
   struct pvr_native_color_layout color_layout = {0};
   unsigned primary = 0, color_count = 0;
   bool color_writes = !blend;
   for (unsigned i = 0; i < ARRAY_SIZE(targets); i++) {
      if (!ctx->color[i])
         continue;
      if (!color_count++)
         primary = i;
      if (blend)
         color_writes |= blend->rt[blend->independent_blend_enable ? i : 0].colormask != 0;
      struct native_resource *target = (struct native_resource *)ctx->color[i];
      targets[i] = target;
      surfaces[i] = native_color_surface(target, ctx->color_slice[i]);
      if (scratch && scratch[i])
         surfaces[i].address = scratch[i];
      color_layout.formats[i] = native_color_output_format(surfaces[i].format);
      unsigned dwords = pvr_native_color_dwords(surfaces[i].format);
      if (color_layout.tile_count || color_layout.dwords + dwords > PVR_NATIVE_COLOR_OUTPUT_DWORDS) {
         color_layout.tile_mask |= BITFIELD_BIT(i);
         color_layout.tile_count++;
         color_layout.dwords = PVR_NATIVE_COLOR_OUTPUT_DWORDS;
      } else {
         color_layout.offsets[i] = color_layout.dwords;
         color_layout.dwords += dwords;
      }
#ifdef HAVE_POWERVR
      if ((i != 0 || !native_shared_color_writer(target)) && !native_wait_shared(target, POLLOUT))
         return native_draw_failure("shared color attachment fence");
#endif
   }
   if (!color_count)
      return true;
   struct native_resource *color = targets[primary];
   const struct pvr_native_color_surface *surface = &surfaces[primary];
   unsigned width = ctx->framebuffer_width ? ctx->framebuffer_width : surface->width;
   unsigned height = ctx->framebuffer_height ? ctx->framebuffer_height : surface->height;
   unsigned samples = MAX2(color->base.nr_samples, 1);
   unsigned sample_mask = ctx->sample_mask & BITFIELD_MASK(samples);
   if (!sample_mask) {
      if (!pre_raster_work)
         return true;
      discard = true;
      depth_test = stencil_test = zs_test = false;
   }
   color_layout.samples = samples;
   color_layout.ignore_sample_mask_out =
      (samples == 1 || !rast || !rast->multisample) && ctx->fs &&
      (ctx->fs->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_SAMPLE_MASK));
   color_layout.sample_mask = sample_mask == BITFIELD_MASK(samples) ? UINT16_MAX : sample_mask;
   unsigned depth_width = zs_test ? u_minify(depth->base.width0, ctx->depth_level) : 0;
   unsigned depth_height = zs_test ? u_minify(depth->base.height0, ctx->depth_level) : 0;
   unsigned min[2] = {0, 0};
   unsigned max[2] = {width, height};
   if (!discard && ctx->has_viewport) {
      /* Clip rasterized coverage to the viewport. The TA may keep line
       * endpoints in its guard band so a wide line can still cover pixels
       * inside the viewport when its centerline lies outside.
       */
      for (unsigned i = 0; i < ARRAY_SIZE(min); ++i) {
         float extent = fabsf(ctx->viewport.scale[i]);
         float center = ctx->viewport.translate[i];
         if (!isfinite(extent) || !isfinite(center))
            return native_draw_failure("viewport");
         min[i] = CLAMP(floorf(center - extent), 0.0f, (float)max[i]);
         max[i] = CLAMP(ceilf(center + extent), 0.0f, (float)max[i]);
      }
   }
   if (!discard && rast && rast->scissor) {
      const struct pipe_scissor_state *rect = &ctx->scissor;
      min[0] = MAX2(min[0], rect->minx);
      min[1] = MAX2(min[1], rect->miny);
      max[0] = MIN2(max[0], rect->maxx);
      max[1] = MIN2(max[1], rect->maxy);
   }
   if (min[0] >= max[0] || min[1] >= max[1]) {
      if (!pre_raster_work)
         return true;
      discard = true;
      depth_test = stencil_test = zs_test = false;
      min[0] = min[1] = 0;
      max[0] = width;
      max[1] = height;
   }
   uint32_t scissor[2] = {(min[0] << 16) | max[0], (min[1] << 16) | max[1]};
   bool depth_bias_enabled = depth_test && rast && rast->offset_tri && pvr_native_is_triangle(raster_topology);
   struct pvr_native_depth_bias depth_bias = {0};
   if (depth_bias_enabled) {
      /* Floating-point depth bias is exponent-scaled by the ISP. D24 uses
       * an integer ZLS format with a constant 24-bit depth resolution. */
      bool scaled_by_isp = pvr_native_zs_float(depth->base.format);
      float units = depth->base.format == PIPE_FORMAT_Z16_UNORM ? 0x1p-15f : 0x1p-23f;
      depth_bias.constant_factor = rast->offset_units *
         (rast->offset_units_unscaled || scaled_by_isp ? 1.0f : units);
      depth_bias.slope_factor = rast->offset_scale;
      depth_bias.clamp = rast->offset_clamp;
   }
   if (batch->count && (batch->ctx != ctx ||
                        (batch->depth && batch->depth != depth) ||
                        (depth_bias_enabled && (!batch->depth_bias_enabled ||
                         memcmp(&batch->depth_bias, &depth_bias, sizeof(depth_bias)))) ||
                        (depth_test && batch->samples_depth) ||
                        batch->count + batch->inherited_draws == batch_draw_limit ||
                        native_samples_attachment(&ctx->vertex_samplers, batch) ||
                        native_samples_attachment(&ctx->geometry_samplers, batch) ||
                        native_samples_attachment(&ctx->fragment_samplers, batch)) &&
       !native_submit_draws_locked(screen))
      return false;
   /* A deferred clear belongs to the entire attachment. A render with a
    * smaller effective extent must preserve its value outside the draw. */
   for (unsigned i = 0; i < ARRAY_SIZE(targets); i++) {
      if (targets[i] && (color_count > 1 || width != surfaces[i].width || height != surfaces[i].height ||
                         (targets[i]->pending_clear && targets[i]->base.last_level &&
                          (ctx->color_slice[i].level || surfaces[i].format != targets[i]->base.format)) ||
                         (samples > 1 && !native_blit_rgba8(surfaces[i].format))) &&
          !native_materialize_clear(screen, targets[i]))
         return false;
   }
   if (zs_test && (width != depth_width || height != depth_height) &&
       native_depth_slice(depth, ctx->depth_level, ctx->depth_layer)->pending_clear &&
       !native_resolve_depth_slice(screen, depth, ctx->depth_level, ctx->depth_layer))
      return false;
   if (!ctx->vs || !ctx->fs || (!ve->count && ctx->vs->info.inputs_read))
      return native_draw_failure("vertex elements or shader state");
   if (blend && blend->alpha_to_one)
      return native_draw_failure("blend state");
   if (ctx->invalid_viewport)
      return native_draw_failure("viewport");
   struct pvr_native_vertex_stream vertex_streams[PVR_NATIVE_VERTEX_STREAMS];
   const struct native_resource *owners[PVR_NATIVE_VERTEX_STREAMS];
   bool replay = ctx->gs && (ctx->gs->info.gs.invocations > 1 ||
      ctx->gs->info.gs.vertices_out > pvr_native_geometry_vertex_limit(ctx->gs));
   unsigned instances = draw_info && !replay ? draw_info->instance_count : 1;
   unsigned start_instance = draw_info ? draw_info->start_instance : 0;
   bool needs_vertex_id = BITSET_TEST(ctx->vs->info.system_values_read, SYSTEM_VALUE_VERTEX_ID);
   int32_t index_bias = indexed ? indexed->bias : 0;
   struct pipe_draw_start_count_bias range = indexed ?
      (struct pipe_draw_start_count_bias){.count = indexed->vertex_count} : *draw;
   if (!indexed && needs_vertex_id && draw->start) {
      /* VDM adds firstVertex to both the fetch index and gl_VertexID. */
      if (draw->start > INT32_MAX || draw->count > UINT_MAX - draw->start)
         return native_draw_failure("vertex offset");
      index_bias = draw->start;
      range.start = 0;
      range.count = draw->start + draw->count;
   }
   bool robust_vertex_fetch = false;
   unsigned stream_count = ve->count ?
      native_vertex_streams(ctx, &range, instances, start_instance, draw_instance, 0, &robust_vertex_fetch,
                            vertex_streams, owners) : 0;
   const unsigned input_stream_count = stream_count;
   unsigned tiling_width = width, tiling_height = height;
   if (!discard && ctx->has_viewport && PVR_HAS_QUIRK(&screen->info, 70165) &&
       PVR_HAS_FEATURE(&screen->info, screen_size8K)) {
      /* BRN70165: A small attachment can be drawn through a viewport
       * wider or taller than 4K. Select the large screen coordinate
       * range with the HWRT extent. Keep the scissor, termination
       * extent and attachment stores bounded by the real framebuffer. */
      const unsigned small_screen_limit = 4096;
      const float small_viewport_scale = small_screen_limit * 0.5f;
      if (fabsf(ctx->viewport.scale[0]) > small_viewport_scale)
         tiling_width = MAX2(width, small_screen_limit + 1);
      if (fabsf(ctx->viewport.scale[1]) > small_viewport_scale)
         tiling_height = MAX2(height, small_screen_limit + 1);
   }
   if (!native_render_init(screen) ||
       !native_render_target(screen, tiling_width, tiling_height, samples))
      return native_draw_failure("vertex streams or render target");
   const uint64_t zero_address = render->border.address + native_border_table_bytes;
   if (ve->count && !stream_count && PVR_HAS_FEATURE(&screen->info, pds_ddmadt))
      stream_count = native_vertex_streams(ctx, &range, instances, start_instance, draw_instance,
                                           zero_address, &robust_vertex_fetch,
                                           vertex_streams, owners);
   if (ve->count && !stream_count)
      return native_draw_failure("vertex streams");
   bool halfz = native_halfz(ctx->rasterizer);
   unsigned vertex_dwords = ctx->vertex_uniforms.dwords;
   unsigned fragment_dwords = ctx->fragment_uniforms.dwords;
   if (vertex_dwords > PVR_NATIVE_VERTEX_CONSTANT_DWORDS)
      vertex_dwords = 0;
   if (fragment_dwords > PVR_NATIVE_FRAGMENT_CONSTANT_DWORDS)
      fragment_dwords = 0;
   uint32_t vertex[PVR_NATIVE_VERTEX_CONSTANT_DWORDS];
   uint32_t fragment[PVR_NATIVE_FRAGMENT_STATE_DWORDS];
   if (vertex_dwords)
      memcpy(vertex, native_uniform_data(&ctx->vertex_uniforms), vertex_dwords * 4);
   if (fragment_dwords)
      memcpy(fragment, native_uniform_data(&ctx->fragment_uniforms), fragment_dwords * 4);
   float depth_range[2] = {0.0f, 1.0f};
   if (ctx->has_viewport && rast && rast->depth_clamp)
      util_viewport_zmin_zmax(&ctx->viewport, halfz, &depth_range[0], &depth_range[1]);
   /* Either bias term can move the depth outside the window range. */
   const bool clamp_bias = depth_bias_enabled &&
                           (depth_bias.slope_factor != 0.0f || depth_bias.constant_factor != 0.0f) &&
                           pvr_native_zs_float(depth->base.format) &&
                           !ctx->fs->info.fs.early_fragment_tests &&
                           !(ctx->fs->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_DEPTH));
   const bool depth_clamp = clamp_bias || (depth_test &&
                            (depth_range[0] != 0.0f || depth_range[1] != 1.0f));
   double phase[2] = {0};
   const struct pvr_native_filter_draw_key filter =
      native_filter_key(ctx, draw, topology, draw_info, indexed, samples, phase);
   struct pvr_native_filter_draw_key shader_filter = filter;
   if (!filter.varying && ctx->fragment_state && ctx->fs == ctx->fragment_state->original &&
       ctx->fragment_state->point_unit && ctx->fragment_state->point_unit <= PVR_NATIVE_SAMPLERS &&
       !ctx->gs && !ctx->tcs && !ctx->tes && samples == 1 &&
       pvr_get_packed_bvnc(&screen->info) == PVR_BVNC_PACK(36, 56, 104, 183)) {
      unsigned slot = ctx->fragment_state->point_unit - 1;
      const struct pipe_sampler_view *view = ctx->fragment_samplers.textures[slot];
      const struct pipe_sampler_state *s = ctx->fragment_samplers.samplers[slot];
      if (view && s && view->target == PIPE_TEXTURE_2D && view->texture->target == PIPE_TEXTURE_2D &&
          !view->is_tex2d_from_buf && !view->u.tex.first_level && !view->u.tex.last_level &&
          view->texture->nr_samples <= 1 &&
          (view->format == PIPE_FORMAT_R8G8B8A8_UNORM || view->format == PIPE_FORMAT_R8G8B8X8_UNORM ||
           view->format == PIPE_FORMAT_B8G8R8A8_UNORM || view->format == PIPE_FORMAT_B8G8R8X8_UNORM) &&
          MAX2(view->texture->width0, view->texture->height0) <= 2048 &&
          s->min_img_filter == PIPE_TEX_FILTER_NEAREST && s->mag_img_filter == PIPE_TEX_FILTER_NEAREST &&
          s->min_mip_filter == PIPE_TEX_MIPFILTER_NONE && !s->compare_mode && !s->unnormalized_coords &&
          s->max_anisotropy <= 1 && s->reduction_mode == PIPE_TEX_REDUCTION_WEIGHTED_AVERAGE &&
          channel_wrap(s->wrap_s) && channel_wrap(s->wrap_t)) {
         const unsigned extent[] = {view->texture->width0, view->texture->height0};
         if (native_point_centers(ctx, draw, topology, draw_info, indexed, extent)) {
            shader_filter.point_unit = slot + 1;
            shader_filter.render_only = s->wrap_s == PIPE_TEX_WRAP_MIRROR_REPEAT ||
                                        s->wrap_t == PIPE_TEX_WRAP_MIRROR_REPEAT;
            memcpy(shader_filter.extent, extent, sizeof(extent));
         }
      }
   }
   struct native_shader_pair *pair = native_select_shader_pair(screen, ctx, halfz, raster_topology,
                                                              depth_clamp, &color_layout,
                                                              vertex, fragment, shader_filter);
   uint32_t summed_texture[PVR_NATIVE_TEXTURE_STATE_DWORDS];
   bool use_box = false;
   struct native_box_key prepare = {0};
   struct pvr_point_box box = pair ? pair->box : (struct pvr_point_box){0};
   /* This path stores the same byte as the terminal USC U8888 pack. Keep
    * unrounded sums for blending, coverage and higher precision targets. */
   const struct pipe_blend_state *blend_state = ctx->blend;
   if (color_count != 1 || primary != 0 || samples != 1 ||
       color_layout.formats[0] != PIPE_FORMAT_R8G8B8A8_UNORM ||
       util_format_is_srgb(surfaces[0].format) || (ctx->dsa && ctx->dsa->alpha_enabled) ||
       (blend_state && (blend_state->rt[0].blend_enable || blend_state->logicop_enable ||
                        blend_state->advanced_blend_func || blend_state->alpha_to_coverage ||
                        blend_state->alpha_to_one))) {
      box.render_color = false;
      box.store_scale = 0.0f;
   }
   if (shader_filter.point_unit && (box.width || box.render_color) &&
       native_box_texture_locked(screen, ctx, shader_filter.point_unit - 1, &box, summed_texture, &prepare)) {
      struct pvr_native_filter_draw_key summed = shader_filter;
      summed.box_mode = box.render_color ? PVR_FILTER_RENDERED : box.store_scale ? PVR_BOX_UNORM8 : PVR_BOX_SUMS;
      struct native_shader_pair *alternate = native_select_shader_pair(screen, ctx, halfz, raster_topology,
                                                                       depth_clamp, &color_layout,
                                                                       vertex, fragment, summed);
      if (alternate && alternate->samples_box_sums) {
         pair = alternate;
         use_box = true;
      } else {
         pair = native_select_shader_pair(screen, ctx, halfz, raster_topology, depth_clamp,
                                          &color_layout, vertex, fragment, shader_filter);
      }
   }
   if (pair && pair->dynamic_filter) {
      const struct pvr_native_dynamic_filter *dynamic = pair->dynamic_filter;
      struct pvr_native_filter_tap taps[PVR_NATIVE_DYNAMIC_FILTER_TAPS];
      unsigned count = pvr_native_pack_linear_filter(dynamic->taps, dynamic->count,
                                                      phase[dynamic->axis], taps);
      if (!count || count > dynamic->outputs) {
         pair = native_select_shader_pair(screen, ctx, halfz, raster_topology,
                                          depth_clamp, &color_layout, vertex, fragment,
                                          (struct pvr_native_filter_draw_key){0});
      } else {
         fragment_dwords = 2 * dynamic->outputs;
         memset(fragment, 0, fragment_dwords * sizeof(fragment[0]));
         for (unsigned i = 0; i < count; i++) {
            fragment[2 * i] = fui((float)(taps[i].offset / dynamic->extent));
            fragment[2 * i + 1] = fui((float)taps[i].weight);
         }
      }
   }
   if (!pair) {
      *compile_failed = true;
      return native_draw_failure("shader compilation or layout");
   }
   if (!use_box && !indexed && !robust_vertex_fetch && !batch->count && stream_count && !needs_vertex_id &&
       !ctx->gs && !ctx->tcs && !ctx->tes && !ve->has_instance_attributes && !ctx->xfb_count &&
       !ctx->vs->info.writes_memory && !depth_clamp && !ctx->variants[0]->stippled &&
       !ctx->variants[0]->layered && topology == PVR_NATIVE_TRI_LIST && raster_topology == topology) {
      struct pvr_native_vertex_constants inputs = {0};
      native_vertex_constants(&screen->vertex_cache, ve, draw->count, stream_count,
                              vertex_streams, owners, &inputs);
      pair = native_select_mesh_pair(screen, ctx, pair, &color_layout, &inputs, vertex);
   }
   if (!use_box && !discard && !pair->dynamic_filter && !pair->samples_box_sums) {
      uint64_t raster_pixels = (uint64_t)(max[0] - min[0]) * (max[1] - min[1]);
      pair = native_stable_fragment_pair(screen, ctx, pair, &color_layout, fragment,
                                         fragment_dwords, raster_pixels);
   }
   /* The cost of retained shader loops can depend on runtime data.
    * Submit each such draw separately to bound cumulative job runtime.
    */
   const bool group_replay = pair->bounded_geometry_replay && replay && !pre_raster_work &&
                             !ctx->fs->info.writes_memory && !(ctx->queries_enabled && ctx->query);
   const bool isolate_draw = pair->has_loops && !group_replay;
   if ((isolate_draw || (group_replay && !gs_invocation && !gs_first_vertex)) &&
       !native_submit_draws_locked(screen))
      return false;
   const struct pvr_native_shader_resources *resources = &pair->resources;
   uint32_t vertex_ubos[PVR_NATIVE_UBO_DWORDS];
   unsigned vertex_ubo_dwords = util_bitcount(resources->vertex_ubos) * PVR_NATIVE_UBO_DESCRIPTOR_DWORDS;
   unsigned fragment_ubo_dwords = util_bitcount(resources->fragment_ubos) * PVR_NATIVE_UBO_DESCRIPTOR_DWORDS;
   const pco_data *vs = pco_shader_data(pair->vs);
   const pco_data *fs = pco_shader_data(pair->fs);
   const pco_data *raster = pair->gs ? pco_shader_data(pair->gs) : vs;
   if (!native_prepare_graphics_spill(screen, &screen->vertex_spill,
                                       vs->common.spilled_temps * sizeof(uint32_t)) ||
       !native_prepare_graphics_spill(screen, &screen->fragment_spill,
                                       fs->common.spilled_temps * sizeof(uint32_t)) ||
       !native_prepare_graphics_spill(screen, &screen->vertex_scratch, vs->common.scratch) ||
       !native_prepare_graphics_spill(screen, &screen->fragment_scratch, fs->common.scratch) ||
       (pair->gs &&
        (!native_prepare_graphics_spill(screen, &screen->geometry_spill,
                                        raster->common.spilled_temps * sizeof(uint32_t)) ||
         !native_prepare_graphics_spill(screen, &screen->geometry_scratch, raster->common.scratch))))
      return native_draw_failure("shader private storage");
   const pco_vs_data *xfb_output = &raster->vs;
   bool capture = ctx->xfb_count && xfb_output->xfb_info;
   if (capture && ctx->queries_enabled && ctx->primitives_emitted &&
       !native_prepare_emitted_range(screen, ctx, xfb_output->xfb_info))
      return false;
   if (discard && !capture && !geometry_query && !ctx->vs->info.writes_memory &&
       (!ctx->gs || !ctx->gs->info.writes_memory))
      return true;
   bool reads_color = !discard && fs->fs.uses.fbfetch;
   bool depth_feedback = !discard && fs->fs.uses.depth_feedback && !fs->fs.uses.early_frag;
   bool punch_through = !discard && fs->fs.uses.discard && !depth_feedback;
   /* The ISP schedules successive user passes in order within each tile,
    * for every primitive type: the pass number is part of each draw's ISP
    * control word. Keep the old render boundary for feedback, visibility
    * and side effects, and start a fresh job before the four-bit pass
    * number wraps. */
   bool can_order_tile_passes = samples == 1 && color_count == 1 && !depth_feedback &&
      (!reads_color || (!punch_through && ctx->blend && ctx->blend->rt[0].blend_enable)) &&
      !stencil_test && !(ctx->query && ctx->queries_enabled) && !pre_raster_work && !discard &&
      !fs->common.uses.side_effects && !fs->common.uses.atomics;
   /* Opaque primitives may run before translucent ones within an ISP
    * pass. Advance the pass before a later opaque draw can overwrite
    * a destination read by earlier blending. */
   bool next_tile_pass = (batch->reads_color && !reads_color) ||
                         batch->punch_through != punch_through;
   if (batch->count && (batch->depth_feedback != depth_feedback ||
                        (next_tile_pass &&
                         (!can_order_tile_passes || !batch->can_order_tile_passes ||
                          batch->isp_user_pass == 15))) &&
       !native_submit_draws_locked(screen))
      return false;

#ifdef HAVE_POWERVR
   struct native_shared_bo *shared_reads[3 * PVR_NATIVE_SAMPLERS];
   unsigned shared_read_count = 0;
#endif
   bool samples_depth = false;
   uint32_t vertex_textures[PVR_NATIVE_SAMPLERS][PVR_NATIVE_TEXTURE_STATE_DWORDS] = {{0}};
   u_foreach_bit(slot, resources->textures.vertex) {
      if (!native_texture_state(screen, ctx, &ctx->vertex_samplers, slot, vertex_textures[slot], false))
         return native_draw_failure("vertex texture view or sampler state");
      const struct pipe_sampler_view *view = ctx->vertex_samplers.textures[slot];
      samples_depth |= view->texture == ctx->depth;
#ifdef HAVE_POWERVR
      const struct native_resource *texture = (const struct native_resource *)view->texture;
      if (view->target != PIPE_BUFFER && texture->shared && texture->shared->dma_fd >= 0)
         shared_reads[shared_read_count++] = texture->shared;
#endif
   }
   uint32_t geometry_textures[PVR_NATIVE_SAMPLERS][PVR_NATIVE_TEXTURE_STATE_DWORDS] = {{0}};
   u_foreach_bit(slot, resources->geometry_textures) {
      if (!native_texture_state(screen, ctx, &ctx->geometry_samplers, slot, geometry_textures[slot], false))
         return native_draw_failure("geometry texture view or sampler state");
      const struct pipe_sampler_view *view = ctx->geometry_samplers.textures[slot];
      samples_depth |= view->texture == ctx->depth;
#ifdef HAVE_POWERVR
      const struct native_resource *texture = (const struct native_resource *)view->texture;
      if (view->target != PIPE_BUFFER && texture->shared && texture->shared->dma_fd >= 0)
         shared_reads[shared_read_count++] = texture->shared;
#endif
   }
#ifdef HAVE_POWERVR
   if (shared_read_count > ARRAY_SIZE(batch->shared_reads))
      return native_draw_failure("shared geometry texture count");
#endif
   uint32_t textures[PVR_NATIVE_SAMPLERS][PVR_NATIVE_TEXTURE_STATE_DWORDS] = {{0}};
   bool sample_ignores_lod = true;
   bool fragment_accesses_buffers = resources->fragment_ubos || resources->fragment_ssbos ||
                                    resources->fragment_image_end ||
                                    ctx->fragment_uniforms.dwords > PVR_NATIVE_FRAGMENT_CONSTANT_DWORDS;
   u_foreach_bit(slot, resources->textures.fragment) {
      if (use_box && shader_filter.point_unit == slot + 1)
         memcpy(textures[slot], summed_texture, sizeof(summed_texture));
      else if (!native_texture_state(screen, ctx, &ctx->fragment_samplers, slot, textures[slot],
                                shader_filter.point_unit == slot + 1))
         return native_draw_failure("texture view or sampler state");
      const struct pipe_sampler_view *view = ctx->fragment_samplers.textures[slot];
      samples_depth |= view->texture == ctx->depth;
#ifdef HAVE_POWERVR
      const struct native_resource *texture = (const struct native_resource *)view->texture;
      if (view->target != PIPE_BUFFER && texture->shared && texture->shared->dma_fd >= 0)
         shared_reads[shared_read_count++] = texture->shared;
#endif
      /* Buffer and multisample fetches use fixed descriptors without LOD. */
      fragment_accesses_buffers |= view->target == PIPE_BUFFER;
      if (view->target == PIPE_BUFFER || view->texture->nr_samples > 1)
         continue;
      const struct pipe_sampler_state *sampler = ctx->fragment_samplers.samplers[slot];
      sample_ignores_lod &= sampler->min_mip_filter == PIPE_TEX_MIPFILTER_NONE &&
                           sampler->min_img_filter == sampler->mag_img_filter &&
                           sampler->max_anisotropy <= 1;
   }

#ifdef HAVE_POWERVR
   if (shared_read_count > ARRAY_SIZE(batch->shared_reads))
      return native_draw_failure("shared draw texture count");
#endif
   struct native_color_snapshot *snapshot = &screen->snapshot;
   bool capture_snapshot = false;
   const bool snapshot_coverage = snapshot->coverage && ctx == &snapshot->coverage->ctx;
   bool restore_snapshot = snapshot_coverage;
   bool snapshot_copy = false;
   struct pipe_scissor_state copy_store = {0};
   if (!batch->count && !pre_raster_work && !scratch && !zs_test && !discard &&
       primary == 0 && color_count == 1 && samples == 1 && !color->damage.maxx &&
       width == surface->width && height == surface->height &&
       surface->format == color->base.format && ctx->color[0] == &color->base &&
       !ctx->color_slice[0].level && !ctx->color_slice[0].layer &&
       !ctx->framebuffer_layer && resources->textures.fragment == 1 &&
       !(ctx->queries_enabled && (ctx->query || ctx->primitives_generated || ctx->primitives_emitted))) {
      struct native_color_snapshot_key key = {0};
      if (!pair->dynamic_filter &&
          native_snapshot_key(screen, ctx, color, draw, pair, filter, textures[0], &key)) {
         if (snapshot->owner == color && snapshot->valid &&
             !memcmp(&key, &snapshot->key, sizeof(key))) {
            color->pending_clear = color->pristine_clear = false;
            bool storage_known = snapshot->storage_revision == color->revision;
            color->revision = ++screen->resource_revision;
            if (storage_known)
               snapshot->storage_revision = color->revision;
            snapshot->active = true;
            return true;
         }
         const size_t capacity = 4 * 1024 * 1024;
         if (!snapshot->bo.handle)
            native_create_resource_bo_locked(screen, &snapshot->bo, capacity + capacity / 32, 0);
         if (snapshot->bo.handle && (!snapshot->active || snapshot->owner == color ||
             native_materialize_clear(screen, snapshot->owner))) {
            if (!native_compress_snapshot_target(screen, color))
               return native_draw_failure("snapshot target compression");
            surfaces[0] = native_color_surface(color, ctx->color_slice[0]);
            snapshot->owner = color;
            snapshot->key = key;
            snapshot->storage_revision = 0;
            snapshot->active = snapshot->valid = false;
            snapshot->compression_header = 0;
            if ((surface->format == PIPE_FORMAT_R8G8B8A8_UNORM ||
                 surface->format == PIPE_FORMAT_B8G8R8A8_UNORM) &&
                pvr_native_fbc_extent_supported(width, height) &&
                PVR_HAS_FEATURE(&screen->info, tpu_image_state_v2) &&
                PVR_GET_FEATURE_VALUE(&screen->info, fbcdc_algorithm, 0) == 50) {
               size_t body = align(native_mip_layout(&color->base, 1, NULL), page_size);
               size_t header = align(body / 32, page_size);
               if (body + header <= snapshot->bo.size) {
                  snapshot->compression_header = header;
                  surfaces[0].pitch = 0;
                  surfaces[0].fbc = PVR_NATIVE_FBC_8X8;
               }
            }
            surfaces[0].address = snapshot->bo.address + snapshot->compression_header;
            capture_snapshot = true;
         }
      }
      bool flipped[2];
      bool track_copy = !capture_snapshot && !pair->dynamic_filter &&
         native_snapshot_copy_key(screen, ctx, color, draw, pair, filter, textures[0], &key, flipped);
      if (track_copy && !color->snapshot_copy)
         color->snapshot_copy = calloc(1, sizeof(*color->snapshot_copy));
      if (track_copy && color->snapshot_copy) {
         struct native_snapshot_copy *copy = color->snapshot_copy;
         struct pipe_scissor_state dirty = snapshot->dirty;
         if (dirty.maxx) {
            if (flipped[0]) {
               unsigned old_min = dirty.minx;
               dirty.minx = width - dirty.maxx;
               dirty.maxx = width - old_min;
            }
            if (flipped[1]) {
               unsigned old_min = dirty.miny;
               dirty.miny = height - dirty.maxy;
               dirty.maxy = height - old_min;
            }
         }
         if (copy->storage_revision == color->revision &&
             !memcmp(&key, &copy->key, sizeof(key))) {
            struct pipe_scissor_state box = native_damage_union(copy->source_dirty, dirty);
            if (box.maxx) {
               /* A one-to-one linear sampler can reach a neighboring texel.
                * Add a margin, then align the store to whole ISP/FBC blocks. */
               copy_store = (struct pipe_scissor_state){
                  box.minx > 2 ? (box.minx - 2) & ~15u : 0,
                  box.miny > 2 ? (box.miny - 2) & ~15u : 0,
                  MIN2(ALIGN_POT(box.maxx + 2, 16), width),
                  MIN2(ALIGN_POT(box.maxy + 2, 16), height),
               };
               if (!copy_store.minx && !copy_store.miny &&
                   copy_store.maxx == width && copy_store.maxy == height)
                  copy_store.maxx = 0;
            }
         }
         if (copy_store.maxx) {
            scissor[0] = (copy_store.minx << 16) | copy_store.maxx;
            scissor[1] = (copy_store.miny << 16) | copy_store.maxy;
            /* The aligned rectangle is completely overwritten. A constant
             * background avoids reading compressed color for pixels the
             * draw replaces. PBE keeps all pixels outside the rectangle. */
            color->pending_clear = false;
            color->pristine_clear = true;
         }
         snapshot_copy = true;
         copy->key = key;
         copy->source_dirty = dirty;
         copy->storage_revision = 0;
      }
      restore_snapshot = snapshot->active && snapshot->owner == color && !capture_snapshot;
   }
   for (unsigned i = 0; !restore_snapshot && i < ARRAY_SIZE(targets); i++) {
      if (snapshot->active && snapshot->owner == targets[i] &&
          !native_materialize_clear(screen, targets[i]))
         return false;
   }

   bool private_inputs = !indexed || indexed->private_buffer;
   for (unsigned i = 0; private_inputs && i < stream_count; i++)
      private_inputs = native_private_buffer(owners[i]);
   if (ctx->vertex_uniforms.buffer)
      private_inputs &= native_private_buffer((const struct native_resource *)ctx->vertex_uniforms.buffer);
   uint64_t indices = indexed ? indexed->address : 0;
   unsigned index_size = indexed ? indexed->size : 0;
   struct pvr_native_index_split split = {0};
   bool can_cull = false;
   /* Packing rewrites vertex indices and operates on per-vertex streams. */
   if (stream_count && !robust_vertex_fetch && !batch->count && !indexed &&
       !needs_vertex_id && !ve->has_instance_attributes &&
       topology == PVR_NATIVE_TRI_LIST && !vs->common.uses.side_effects) {
      bool allow_split = instances == 1 && !capture && !pair->gs && !ctx->tes &&
                         !(ctx->queries_enabled && (ctx->query || ctx->primitives_generated || ctx->primitives_emitted)) &&
                         (!ctx->fs || (!(ctx->fs->info.inputs_read & VARYING_BIT_PRIMITIVE_ID) &&
                          !BITSET_TEST(ctx->fs->info.system_values_read, SYSTEM_VALUE_PRIMITIVE_ID)));
      stream_count = native_pack_vertex_streams(screen, draw->count, ve->dwords, stream_count,
                                                vertex_streams, owners, &indices, &index_size,
                                                allow_split ? &split : NULL);
      can_cull = allow_split && !ctx->tcs && !ctx->gs && !discard &&
                 samples == 1 && index_size == 2 &&
                 !ctx->vs->info.writes_memory && !fs->common.uses.side_effects && !fs->common.uses.atomics;
   }
   unsigned vertex_bytes = pco_shader_binary_size(pair->vs);
   unsigned fragment_bytes = pco_shader_binary_size(pair->fs);
   bool large_vertex = vertex_bytes > shader_slot;
   bool large_fragment = fragment_bytes > shader_slot;
   unsigned geometry_bytes = pco_shader_binary_size(pair->gs);
   if (large_vertex || large_fragment || geometry_bytes) {
      unsigned needed = (large_vertex ? ALIGN_POT(vertex_bytes, 64) : 0) +
                        (large_fragment ? ALIGN_POT(fragment_bytes, 64) : 0) + ALIGN_POT(geometry_bytes, 64);
      if (needed > large_usc_slot_size)
         return native_draw_failure("large shader upload size");
      if (!render->large_usc.map) {
         const struct drm_pvr_heap *heap = &screen->heaps[DRM_PVR_HEAP_USC_CODE];
         const size_t bytes = render_slots * large_usc_slot_size;
         if (heap->size < large_usc_offset + bytes ||
             pvr_native_bo_create(screen->fd, screen->vm, heap->base + large_usc_offset, bytes,
                                  DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS, &render->large_usc))
            return native_draw_failure("large shader allocation");
      }
      if (batch->count && render->slots[render->next_slot].large_usc_used + needed > large_usc_slot_size &&
          !native_submit_draws_locked(screen))
         return false;
   }
#ifdef HAVE_POWERVR
   if (batch->count && batch->shared_read_count + shared_read_count > ARRAY_SIZE(batch->shared_reads) &&
       !native_submit_draws_locked(screen))
      return false;
#endif
   /* Prepare in host memory while the GPU still owns the render slot.
    * With nothing executing, the culling work would only delay the GPU,
    * which culls back faces itself. */
   struct native_cull_view *cull = can_cull && !batch->count && !native_gpu_idle(screen) ?
      native_prepare_packed_cull(screen, ctx, draw->count, indices) : NULL;
   if (!native_wait_render_slot(screen, &render->slots[render->next_slot]))
      return false;
   if (!batch->count)
      render->slots[render->next_slot].large_usc_used = 0;
   const uint64_t packed_indices = indices;
   unsigned submitted_vertices = cull ?
      native_upload_packed_cull(screen, cull, draw->count, &indices, &split) : draw->count;
   /* Each fragment stream points at its slot's scissor table. The draw's
    * PPP state selects its entry while adjacent equal rectangles share one.
    */
   bool new_scissor = !batch->count || memcmp(batch->scissor, scissor, sizeof(scissor));
   unsigned scissor_index = batch->count ? batch->scissor_index + new_scissor : 0;
   unsigned table_offset = scissor_offset + render->next_slot * page_size;
   /* Reuse the same command and shader pages for the first draws of each
    * fence slot. Its fragment fence was waited above. Longer linked streams
    * continue in the shared ring and must wait for each record's owner. */
   unsigned slot;
   if (batch->count < local_draws_per_slot) {
      slot = shared_command_draws + render->next_slot * local_draws_per_slot + batch->count;
   } else {
      slot = (render->command_cursor + batch->count - local_draws_per_slot) % shared_command_draws;
      struct native_render_slot *owner = &render->slots[render->command_owner[slot]];
      if (owner->busy &&
          (slot + shared_command_draws - owner->first_command) % shared_command_draws < owner->command_count &&
          !native_wait_render_slot(screen, owner))
         return false;
   }
   uint64_t state = render->commands.address + slot * render_command_stride;
   /* A render batch shares the first draw's background and end-of-tile
    * programs. Its slot is reusable only after its fragment fence. */
   unsigned tile_offset = tile_program_offset + render->next_slot * tile_program_stride;
   uint8_t *tile_code = (uint8_t *)render->usc.map + tile_offset;
   uint8_t *mem = (uint8_t *)render->commands.map + slot * render_command_stride;
   uint8_t *pds = (uint8_t *)render->pds.map + slot * page_size;
   unsigned pds_offset = render_pds + slot * page_size;
   struct pvr_native_xfb_packets xfb_packets;
   if (capture) {
      const size_t scratch_offset = render_command_stride - sizeof(struct pvr_native_xfb_scratch);
      const size_t pds_start = ALIGN_POT(sizeof(struct pvr_native_draw_pds), 64);
      static_assert(ALIGN_POT(sizeof(struct pvr_native_draw_memory), 64) +
                    (PVR_NATIVE_VERTEX_CONSTANT_DWORDS + PVR_NATIVE_SAMPLERS * PVR_NATIVE_TEXTURE_STATE_DWORDS +
                     PVR_NATIVE_UBO_DWORDS + PVR_NATIVE_SAMPLERS * (1 + PVR_NATIVE_SAMPLER_STATE_DWORDS) +
                  PVR_NATIVE_SSBO_DWORDS + PVR_NATIVE_IMAGE_STATE_DWORDS + 6 + 2 * PVR_NATIVE_SPILL_DWORDS +
                     PCO_DEFAULT_LITERAL_DWORDS) *
                     sizeof(uint32_t) <= render_command_stride - sizeof(struct pvr_native_xfb_scratch),
                     "Vertex constants and stream-out scratch must fit in the command slot.");
      struct pvr_native_xfb_state xfb = {
         .scratch_address = state + scratch_offset, .scratch = mem + scratch_offset,
         .vs = xfb_output, .vertices_per_primitive = ctx->xfb_vertices, .rasterize = !discard,
      };
      if (ctx->queries_enabled && ctx->primitives_emitted) {
         const struct native_resource *stats =
            (const struct native_resource *)ctx->primitives_emitted->xfb_counters;
         xfb.query_address = stats->bo.address;
      }
      u_foreach_bit(i, xfb_output->xfb_info->buffers_written) {
         struct native_stream_output_target *target = (struct native_stream_output_target *)ctx->xfb_targets[i];
         if (!target)
            return native_draw_failure("missing stream-output target");
         struct native_resource *buffer = (struct native_resource *)target->base.buffer;
         uint64_t base = buffer->bo.address + target->base.buffer_offset;
         xfb.buffers[i] = (struct pvr_native_xfb_buffer){
            .base = base,
            .limit = base + (target->base.buffer_size & ~3u),
            .counter = ((struct native_resource *)target->counter)->bo.address,
         };
      }
      if (!pvr_native_encode_xfb(&xfb_packets, pds + pds_start, page_size - pds_start,
                                  pds_offset + pds_start, &xfb))
         return native_draw_failure("stream-output command encoding");
   }
   uint64_t tile_addresses[PVR_NATIVE_TILE_BUFFERS] = {0};
   if (!native_prepare_tiles(screen, &color_layout, tile_addresses))
      return native_draw_failure("tile buffer allocation");
   uint32_t color_load[PVR_NATIVE_MRT_BACKGROUND_STRIDE * PVR_NATIVE_COLOR_ATTACHMENTS +
                       PVR_NATIVE_TILE_ADDRESS_DWORDS] = {0};
   unsigned background_temps = 0;
   unsigned background_dwords = surface->depth ? PVR_NATIVE_BACKGROUND_DWORDS : PVR_NATIVE_TEXTURE_STATE_DWORDS;
   bool depth_only = ctx->color[primary] == ctx->depth_only_color;
   bool z_only_render = depth_only && depth_test && !reads_color && !fs->fs.uses.discard &&
                        !fs->fs.uses.depth_feedback && !fs->common.uses.side_effects &&
                        !fs->common.uses.atomics && !fs->common.uses.ia_sampler;
   bool load_color = !batch->count && !depth_only &&
                     (color_count > 1 || !color->pristine_clear || pvr_native_color_uses_half(surface->format));
   bool overwrite_color = load_color && !reads_color && !zs_test && !discard && !pre_raster_work &&
       !fs->fs.uses.discard && !fs->fs.uses.depth_feedback && !fs->common.uses.side_effects &&
       !fs->common.uses.atomics && !fs->common.uses.ia_sampler && !restore_snapshot &&
       !scratch && !indexed && !robust_vertex_fetch && draw_info && draw_info->instance_count == 1 &&
       draw->count == 4 && topology == PVR_NATIVE_TRI_STRIP && samples == 1 &&
       primary == 0 && color_count == 1 && native_blit_rgba8(surface->format) &&
       !color->damage.maxx && width == surface->width && height == surface->height &&
       scissor[0] == width && scissor[1] == height &&
       native_overwrites_color(ctx, draw, width, height);
   if (overwrite_color)
      load_color = false;
   const struct pvr_native_eot_template *mrt_eot = NULL;
   if (!batch->count && color_count > 1) {
      mrt_eot = native_prepare_mrt_eot(screen, color_count, color_layout.tile_count, tile_addresses);
      if (!mrt_eot)
         return native_draw_failure("multi-attachment end of tile");
   }
   if (load_color && color_count > 1) {
      if (!native_prepare_mrt_load(screen, surfaces, &color_layout, tile_addresses, tile_code,
                                               &background_temps, color_load, &background_dwords))
         return native_draw_failure("multi-attachment load or end of tile");
   } else if (load_color) {
      struct pvr_native_color_surface background = *surface;
      if (restore_snapshot) {
         background.address = snapshot->bo.address + snapshot->compression_header;
         if (snapshot->compression_header) {
            background.pitch = 0;
            background.fbc = PVR_NATIVE_FBC_8X8;
         }
      }
      if (!native_prepare_color_load(screen, &background, tile_code,
                                     &background_temps, color_load))
         return native_draw_failure("color load operation");
   }
   unsigned vertex_usc = large_vertex ? native_upload_large_shader(render, pair->vs) :
      native_upload_shader(render, pair->vs, pair->vs_hash,
                           &pair->vs_usc, slot * usc_slot_size);
   unsigned fragment_usc = large_fragment ? native_upload_large_shader(render, pair->fs) :
      native_upload_shader(render, pair->fs, pair->fs_hash,
                           &pair->fs_usc, slot * usc_slot_size + shader_slot);
   const unsigned const_offset = ALIGN_POT(sizeof(struct pvr_native_draw_memory), 64);
   static_assert(ALIGN_POT(sizeof(struct pvr_native_draw_memory), 64) +
                 (PVR_NATIVE_VERTEX_CONSTANT_DWORDS + PVR_NATIVE_SAMPLERS * PVR_NATIVE_TEXTURE_STATE_DWORDS +
                  PVR_NATIVE_UBO_DWORDS + PVR_NATIVE_SAMPLERS * (1 + PVR_NATIVE_SAMPLER_STATE_DWORDS) +
                  PVR_NATIVE_SSBO_DWORDS + PVR_NATIVE_IMAGE_STATE_DWORDS + 6 + 2 * PVR_NATIVE_SPILL_DWORDS +
                     PCO_DEFAULT_LITERAL_DWORDS) *
                  sizeof(uint32_t) <= render_command_stride,
                 "Vertex constants must fit in the draw command slot.");
   const unsigned vertex_texture_slots = util_last_bit(resources->textures.vertex);
   const size_t vertex_texture_bytes = vertex_texture_slots * sizeof(vertex_textures[0]);
   const unsigned fragment_texture_slots = util_last_bit(resources->textures.fragment);
   uint64_t fragment_constant_address = state + offsetof(struct pvr_native_draw_memory, fragment_shared) +
      pvr_native_fragment_constant_base(fragment_texture_slots) * sizeof(uint32_t);
   uint64_t vertex_uniform_address = native_uniform_address(&ctx->vertex_uniforms, vertex_dwords,
                                                            state + const_offset);
   uint64_t fragment_uniform_address = pair->dynamic_filter ? fragment_constant_address :
      native_uniform_address(&ctx->fragment_uniforms, fragment_dwords, fragment_constant_address);
   if (!native_write_ubo_descriptors(ctx->vertex_ubos, resources->vertex_ubos,
                                     vertex_uniform_address, ctx->vertex_uniforms.dwords * sizeof(uint32_t),
                                     vertex_ubos) ||
       !native_write_ubo_descriptors(ctx->fragment_ubos, resources->fragment_ubos,
                                     fragment_uniform_address, ctx->fragment_uniforms.dwords * sizeof(uint32_t),
                                     fragment + fragment_dwords))
      return native_draw_failure("uniform buffer fence");
   fragment_dwords += fragment_ubo_dwords;
   uint32_t vertex_array_strides[PVR_NATIVE_SAMPLERS];
   unsigned vertex_array_count = util_bitcount(resources->arrays.vertex);
   unsigned fragment_array_count = util_bitcount(resources->arrays.fragment);
   if (!native_texture_metadata(&ctx->vertex_samplers, resources->arrays.vertex, vertex_array_strides) ||
       !native_texture_metadata(&ctx->fragment_samplers, resources->arrays.fragment,
                                     fragment + fragment_dwords))
      return native_draw_failure("texture array layers");
   fragment_dwords += fragment_array_count;
   if (resources->gathers.fragment) {
      unsigned gather_base = align(fragment_dwords, 4);
      memset(fragment + fragment_dwords, 0, (gather_base - fragment_dwords) * sizeof(uint32_t));
      fragment_dwords = gather_base;
      u_foreach_bit(i, resources->gathers.fragment) {
         native_gather_sampler(fragment + fragment_dwords, textures[i]);
         fragment_dwords += PVR_NATIVE_SAMPLER_STATE_DWORDS;
      }
   }
   if (resources->fragment_ssbos) {
      unsigned base = align(fragment_dwords, 4);
      memset(fragment + fragment_dwords, 0, (base - fragment_dwords) * sizeof(uint32_t));
      for (unsigned i = 0; i < PVR_NATIVE_SSBO_COUNT; i++)
         native_write_buffer_descriptor(fragment + base + 4 * i, &ctx->fragment_ssbos[i]);
      fragment_dwords = base + PVR_NATIVE_SSBO_DWORDS;
   }
   if (resources->fragment_image_end) {
      unsigned base = pvr_native_fragment_constant_base(fragment_texture_slots);
      unsigned end = resources->fragment_image_end - base;
      assert(end >= fragment_dwords && end <= ARRAY_SIZE(fragment));
      memset(fragment + fragment_dwords, 0, (end - fragment_dwords) * sizeof(uint32_t));
      if (!native_write_images(screen, ctx->fragment_images, resources->fragment_images,
                               fs->common.point_sampler, fragment, base))
         return native_draw_failure("fragment image state");
      fragment_dwords = end;
   }
   const unsigned vertex_ubo_base = vertex_texture_slots ?
      align(vertex_dwords, 4) + vertex_texture_bytes / sizeof(uint32_t) : vertex_dwords;
   const size_t vertex_ubo_bytes = vertex_ubo_dwords * sizeof(uint32_t);
   const size_t vertex_array_bytes = vertex_array_count * sizeof(uint32_t);
   const pco_range vertex_literals = vs->common.fs_literals;
   const size_t vertex_literal_bytes = vertex_literals.count * sizeof(uint32_t);
   /* Compare cached CPU data rather than reading back from the command BO. */
   bool reuse_vertex_constants = !vs->vs.uniform_results.count && batch->count && vs->common.shareds && !resources->geometry_ubos &&
      !vs->common.spilled_temps && !vs->common.scratch && !geometry_query &&
      !resources->geometry_segmented && !resources->geometry_instanced && !resources->geometry_textures &&
      !resources->vertex_ssbos && !resources->vertex_image_end &&
      batch->vertex_constant_dwords == vertex_dwords && batch->vertex_texture_slots == vertex_texture_slots &&
      batch->vertex_ubo_dwords == vertex_ubo_dwords &&
      batch->vertex_array_count == vertex_array_count &&
      batch->vertex_gather_mask == resources->gathers.vertex &&
      batch->vertex_literal_dwords == vertex_literals.count &&
      !memcmp(batch->vertex_constants, vertex, vertex_dwords * sizeof(uint32_t)) &&
      !memcmp(batch->vertex_textures, vertex_textures, vertex_texture_bytes) &&
      !memcmp(batch->vertex_ubos, vertex_ubos, vertex_ubo_bytes) &&
      !memcmp(batch->vertex_array_strides, vertex_array_strides, vertex_array_bytes) &&
      !memcmp(batch->vertex_literals, vs->common.fs_literal_values, vertex_literal_bytes);
   if (!reuse_vertex_constants && vertex_dwords) {
      memcpy(mem + const_offset, vertex, vertex_dwords * 4);
      memcpy(batch->vertex_constants, vertex, vertex_dwords * 4);
   }
   if (!reuse_vertex_constants && vertex_texture_slots) {
      unsigned vertex_texture_base = align(vertex_dwords, 4);
      memset(mem + const_offset + vertex_dwords * 4, 0, (vertex_texture_base - vertex_dwords) * 4);
      memcpy(mem + const_offset + vertex_texture_base * 4, vertex_textures, vertex_texture_bytes);
      memcpy(batch->vertex_textures, vertex_textures, vertex_texture_bytes);
   }
   if (!reuse_vertex_constants && vertex_ubo_bytes) {
      memcpy(mem + const_offset + vertex_ubo_base * sizeof(uint32_t), vertex_ubos, vertex_ubo_bytes);
      memcpy(batch->vertex_ubos, vertex_ubos, vertex_ubo_bytes);
   }
   if (!reuse_vertex_constants && vertex_array_bytes) {
      memcpy(mem + const_offset + vertex_ubo_base * sizeof(uint32_t) + vertex_ubo_bytes,
             vertex_array_strides, vertex_array_bytes);
      memcpy(batch->vertex_array_strides, vertex_array_strides, vertex_array_bytes);
   }
   if (!reuse_vertex_constants && resources->gathers.vertex) {
      unsigned end = vertex_ubo_base + vertex_ubo_dwords + vertex_array_count;
      unsigned gather_base = align(end, 4);
      uint32_t *words = (uint32_t *)(mem + const_offset);
      memset(words + end, 0, (gather_base - end) * sizeof(*words));
      u_foreach_bit(i, resources->gathers.vertex) {
         native_gather_sampler(words + gather_base, vertex_textures[i]);
         gather_base += PVR_NATIVE_SAMPLER_STATE_DWORDS;
      }
   }
   if (resources->vertex_ssbos) {
      unsigned end = vertex_ubo_base + vertex_ubo_dwords + vertex_array_count;
      if (resources->gathers.vertex)
         end = align(end, 4) + util_bitcount(resources->gathers.vertex) * PVR_NATIVE_SAMPLER_STATE_DWORDS;
      unsigned base = align(end, 4);
      uint32_t *words = (uint32_t *)(mem + const_offset);
      memset(words + end, 0, (base - end) * sizeof(*words));
      for (unsigned i = 0; i < PVR_NATIVE_SSBO_COUNT; i++)
         native_write_buffer_descriptor(words + base + 4 * i, &ctx->vertex_ssbos[i]);
   }
   if (resources->vertex_image_end) {
      unsigned end = vertex_ubo_base + vertex_ubo_dwords + vertex_array_count;
      if (resources->gathers.vertex)
         end = align(end, 4) + util_bitcount(resources->gathers.vertex) * PVR_NATIVE_SAMPLER_STATE_DWORDS;
      if (resources->vertex_ssbos)
         end = align(end, 4) + PVR_NATIVE_SSBO_DWORDS;
      uint32_t *words = (uint32_t *)(mem + const_offset);
      assert(resources->vertex_image_end >= end);
      memset(words + end, 0, (resources->vertex_image_end - end) * sizeof(uint32_t));
      if (!native_write_images(screen, ctx->vertex_images, resources->vertex_images,
                               vs->common.point_sampler, words, 0))
         return native_draw_failure("vertex image state");
   }
   uint32_t *vertex_shared = (uint32_t *)(mem + const_offset);
   if (!reuse_vertex_constants && vs->common.spill_info.count)
      native_write_private_buffer(vertex_shared + vs->common.spill_info.start,
                                  &screen->vertex_spill, vs->common.spilled_temps != 0);
   if (vs->common.scratch_info.count)
      native_write_private_buffer(vertex_shared + vs->common.scratch_info.start,
                                  &screen->vertex_scratch, vs->common.scratch != 0);
   if (!reuse_vertex_constants && vertex_literal_bytes) {
      memcpy(mem + const_offset + vertex_literals.start * sizeof(uint32_t),
             vs->common.fs_literal_values, vertex_literal_bytes);
      memcpy(batch->vertex_literals, vs->common.fs_literal_values, vertex_literal_bytes);
   }
   unsigned vertex_shared_dwords = vs->common.shareds;
   bool geometry_replay = resources->geometry_segmented || resources->geometry_instanced;
   if (pair->gs) {
      unsigned descriptor_dwords = util_bitcount(resources->geometry_ubos) * PVR_NATIVE_UBO_DESCRIPTOR_DWORDS;
      unsigned gs_dwords = descriptor_dwords + geometry_replay +
                           resources->geometry_instanced + resources->geometry_segmented + 2 * !!geometry_query;
      const unsigned first_gs_word = resources->geometry_textures ?
         resources->geometry_texture_base : raster->common.spill_info.start - gs_dwords;
      if (raster->common.spill_info.start < vertex_shared_dwords + gs_dwords || first_gs_word < vertex_shared_dwords ||
          raster->common.shareds > 0x1ff * 16 ||
          const_offset + raster->common.shareds * sizeof(uint32_t) > render_command_stride)
         return native_draw_failure("geometry uniform layout");
      unsigned gs_base = raster->common.spill_info.start - gs_dwords;
      uint32_t *shared = (uint32_t *)(mem + const_offset);
      memset(shared + vertex_shared_dwords, 0, (gs_base - vertex_shared_dwords) * sizeof(uint32_t));
      if (resources->geometry_textures) {
         unsigned texture_slots = util_last_bit(resources->geometry_textures);
         memcpy(shared + resources->geometry_texture_base, geometry_textures,
                texture_slots * sizeof(geometry_textures[0]));
         if (!native_texture_metadata(&ctx->geometry_samplers, resources->geometry_arrays,
                                      shared + resources->geometry_array_base))
            return native_draw_failure("geometry texture array layers");
         unsigned gather_word = resources->geometry_gather_base;
         u_foreach_bit(slot, resources->geometry_gathers) {
            native_gather_sampler(shared + gather_word, geometry_textures[slot]);
            gather_word += PVR_NATIVE_SAMPLER_STATE_DWORDS;
         }
      }
      const struct native_uniforms *uniforms = &ctx->geometry_uniforms;
      uint64_t uniform_address = native_uniform_address(uniforms, 0, 0);
      if (!native_write_ubo_descriptors(ctx->geometry_ubos, resources->geometry_ubos,
                                        uniform_address, uniforms->dwords * sizeof(uint32_t),
                                        shared + gs_base))
         return native_draw_failure("geometry uniform buffer fence");
      unsigned next_word = gs_base + descriptor_dwords;
      if (geometry_replay)
         shared[next_word++] = gs_primitive_base;
      if (resources->geometry_instanced)
         shared[next_word++] = gs_invocation;
      if (resources->geometry_segmented)
         shared[next_word++] = gs_first_vertex;
      if (geometry_query) {
         uint64_t address = ((const struct native_resource *)geometry_query->xfb_counters)->bo.address;
         shared[next_word++] = address;
         shared[next_word++] = address >> 32;
      }
      assert(next_word == raster->common.spill_info.start);
      native_write_private_buffer(shared + raster->common.spill_info.start,
                                  &screen->geometry_spill, raster->common.spilled_temps != 0);
      if (raster->common.scratch_info.count)
         native_write_private_buffer(shared + raster->common.scratch_info.start,
                                     &screen->geometry_scratch, raster->common.scratch != 0);
      vertex_shared_dwords = raster->common.shareds;
   }
   struct pvr_native_viewport viewport = {
      .scale = {width * 0.5f, height * 0.5f, 1}, .translate = {width * 0.5f, height * 0.5f, 0},
      .depth_clip = !rast || rast->depth_clip_near,
      .line_width = rast ? rast->line_width : 1.0f,
      .bresenham_lines = !ctx->gs && (!rast || !rast->line_rectangular),
   };
   if (ctx->has_viewport) {
      memcpy(viewport.scale, ctx->viewport.scale, sizeof(viewport.scale));
      memcpy(viewport.translate, ctx->viewport.translate, sizeof(viewport.translate));
      if (!halfz) {
         viewport.translate[2] -= viewport.scale[2];
         viewport.scale[2] *= 2;
      }
   }
   if (rast && rast->cull_face && pvr_native_is_triangle(raster_topology))
      viewport.cull = (rast->front_ccw ^ (rast->cull_face == PIPE_FACE_FRONT)) ? 1 : 2;
   unsigned provoking_vertex = 0;
   if (raster->vs.f32_flat &&
       (pvr_native_is_triangle(raster_topology) || pvr_native_is_line(raster_topology))) {
      if (!rast || !rast->flatshade_first)
         provoking_vertex = 2;
      else if (raster_topology == PVR_NATIVE_TRI_FAN)
         provoking_vertex = 1;
   }
   unsigned front_face_op = PCO_FRONT_FACE_OP_TRUE;
   if (pvr_native_is_triangle(raster_topology) && !ctx->smooth_line)
      front_face_op = rast && rast->front_ccw ? PCO_FRONT_FACE_OP_SWAP : PCO_FRONT_FACE_OP_NOP;
   else if (ctx->unfilled_back_face)
      front_face_op = PCO_FRONT_FACE_OP_FALSE;
   /* Gallium and Rogue use the same ordering for the eight compare modes. */
   const struct pvr_native_depth_state depth_state = {
      .compare = depth_test ? ctx->dsa->depth_func : PIPE_FUNC_ALWAYS,
      .write = depth_test && ctx->dsa->depth_writemask,
   };
   struct pvr_native_stencil_state stencil[2];
   if (stencil_test) {
      stencil[0] = native_stencil_face(&ctx->dsa->stencil[0], ctx->stencil_ref.ref_value[0]);
      stencil[1] = ctx->dsa->stencil[1].enabled && !ctx->smooth_line ?
         native_stencil_face(&ctx->dsa->stencil[1], ctx->stencil_ref.ref_value[1]) : stencil[0];
      if (ctx->unfilled_back_face && !pvr_native_is_triangle(raster_topology))
         stencil[0] = stencil[1];
      if (rast && rast->front_ccw && pvr_native_is_triangle(raster_topology)) {
         struct pvr_native_stencil_state front = stencil[0];
         stencil[0] = stencil[1];
         stencil[1] = front;
      }
   }
   struct native_depth_slice *depth_slice = zs_test ? native_depth_slice(depth, ctx->depth_level,
                                                                          ctx->depth_layer) : NULL;
   size_t depth_offset = !depth_slice ? 0 : depth_slice->shadow_offset ?
      depth_slice->shadow_offset : native_image_offset(depth, ctx->depth_level, ctx->depth_layer);
   struct pvr_native_geometry_program gs;
   if (pair->gs) {
      const unsigned input_vertices = ctx->gs->info.gs.vertices_in;
      const unsigned input_bytes = input_vertices * vs->vs.vtxouts * sizeof(uint32_t);
      const unsigned input_slots = MIN3(32, 64 / input_vertices, 4096 / input_bytes);
      unsigned output_vertices = MAX2(1, resources->geometry_vertices);
      if (resources->geometry_segmented) {
         const unsigned limit = pvr_native_geometry_vertex_limit(ctx->gs);
         output_vertices = pvr_native_geometry_segment_vertices(ctx->gs, limit);
         if (raster_topology == PVR_NATIVE_TRI_STRIP && ctx->gs->info.gs.uses_end_primitive)
            output_vertices += output_vertices < limit ? 1 : -1;
      }
      /* Geometry tasks share the 2304-byte output allocation budget.
       * Each output vertex uses five dwords in addition to shader outputs.
       */
      const unsigned output_bytes = output_vertices * (raster->vs.vtxouts + 5) * 4;
      if (output_bytes > PVR_NATIVE_GS_OUTPUT_BYTES)
         return native_draw_failure("geometry output allocation");
      const unsigned task_slots = raster_topology == PVR_NATIVE_LINE_STRIP && input_vertices > 1 ?
                                  1 : ALIGN_POT(PVR_NATIVE_GS_OUTPUT_BYTES / output_bytes, 4);
      gs = (struct pvr_native_geometry_program){
         .usc_offset = native_upload_large_shader(render, pair->gs),
         .usc_temps = raster->common.temps,
         .vs_uvs_index = vs->common.vtxins - 1,
         .input_vertices = input_vertices,
         .primitive_id = raster->common.vtxins > input_vertices,
         .output_topology = raster_topology,
         .vs_common_units = DIV_ROUND_UP(input_slots * input_bytes, 64),
         .output_dwords = raster->vs.vtxouts,
         .output_config = raster->vs.vtxouts | (output_vertices << 8) | ((input_slots % 32) << 23),
         .state_flags = (task_slots < 32 ? task_slots : 0) << 25,
      };
   }
   struct pvr_native_draw_info info = {
      .device = &screen->info,
      .geometry = pair->gs ? &gs : NULL,
      .state = state,
      .xfb = capture ? &xfb_packets : NULL,
      .visibility = !discard && ctx->query && ctx->queries_enabled ? ctx->occlusion_counter.address : 0,
      .indices = indices,
      .index_size = index_size,
      .index_split = split,
      .index_bias = index_bias,
      .primitive_restart = indexed && indexed->primitive_restart,
      .restart_index = indexed ? indexed->restart_index : 0,
      .topology = topology,
      .vertex_constants = state + const_offset,
      .colors = surfaces, .color_layout = &color_layout, .mrt_eot = mrt_eot,
      .tile_addresses = (const void *)tile_addresses,
      .depth = depth_slice ? native_image_address(depth) + depth_offset : 0,
      .compressed_depth = depth_slice && depth->depth_compressed,
      .depth_format = zs_test ? depth->base.format : PIPE_FORMAT_NONE,
      .clear_depth = depth_slice ? depth_slice->clear_value : 0,
      .depth_state = depth_test || (zs_test && packed_zs) ? &depth_state : NULL,
      .packed_zs = packed_zs && zs_test,
      .stencil_state = stencil_test ? stencil : NULL,
      .depth_bias = depth_bias_enabled ? &depth_bias : NULL,
      .scissor_table = render->commands.address + table_offset,
      .scissor_index = scissor_index,
      /* A first draw can initialize an attachment with undefined contents. */
      .load_depth = depth_slice && depth_slice->valid && !depth_slice->pending_clear,
      .reads_color = reads_color,
      .isp_user_pass = batch->count ? batch->isp_user_pass + next_tile_pass : 0,
      .punch_through = punch_through,
      .depth_feedback = depth_feedback,
      .depth_range = depth_clamp ? depth_range : NULL,
      /* With every output masked, an opaque ISP tag would replace the
       * previous tile color even though the fragment program has no stores. */
      .skip_fragment = discard || ((!color_writes ||
                       (blend && blend->logicop_enable && blend->logicop_func == PIPE_LOGICOP_NOOP)) &&
                       !fs->fs.uses.discard && !fs->fs.uses.depth_feedback &&
                       !fs->fs.uses.alpha_to_coverage &&
                       (color_layout.ignore_sample_mask_out ||
                        !(ctx->fs->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_SAMPLE_MASK))) &&
                       !fs->common.uses.side_effects && !fs->common.uses.atomics),
      .depth_only = depth_only,
      .z_only_render = z_only_render,
      .triangle_merge = topology == PVR_NATIVE_TRI_LIST && depth_state.write && !depth_bias_enabled &&
                        (depth_state.compare == PIPE_FUNC_LESS || depth_state.compare == PIPE_FUNC_LEQUAL) &&
                        !fs->fs.uses.discard && !fs->fs.uses.depth_feedback &&
                        !fs->fs.uses.fbfetch && !fs->common.uses.side_effects,
      .border = render->border.address, .width = width, .height = height, .samples = samples,
      /* Attachmentless draws still test per-sample coverage in the ISP.
       * Pixel-rate fragment shading suffices without per-sample shader state. */
      .sample_rate_full = samples > 1 &&
                          (!depth_only || zs_test || ctx->min_samples > 1 ||
                           fs->fs.uses.sample_shading ||
                           fs->fs.uses.alpha_to_coverage || fs->fs.uses.depth_feedback || fs->fs.uses.fbfetch ||
                           BITSET_TEST(ctx->fs->info.system_values_read, SYSTEM_VALUE_SAMPLE_ID) ||
                           BITSET_TEST(ctx->fs->info.system_values_read, SYSTEM_VALUE_SAMPLE_POS) ||
                           BITSET_TEST(ctx->fs->info.system_values_read, SYSTEM_VALUE_SAMPLE_MASK_IN) ||
                           (ctx->fs->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_SAMPLE_MASK)) ||
                           fs->common.uses.side_effects || fs->common.uses.atomics ||
                           sample_mask != BITFIELD_MASK(samples)),
      .depth_width = depth_width, .depth_height = depth_height,
      .vertex_count = submitted_vertices, .stream_count = stream_count,
      .robust_vertex_fetch = robust_vertex_fetch,
      .vertex_zero_address = zero_address,
      .instance_count = instances, .draw_instance = draw_instance,
      .vertex_inputs = vs->common.vtxins, .vertex_outputs = vs->vs.vtxouts,
      .vertex_id_register = vs->common.sys_vals[SYSTEM_VALUE_VERTEX_ID].count ?
         (int)vs->common.sys_vals[SYSTEM_VALUE_VERTEX_ID].start : -1,
      .instance_id_register = vs->common.sys_vals[SYSTEM_VALUE_INSTANCE_ID].count ?
         (int)vs->common.sys_vals[SYSTEM_VALUE_INSTANCE_ID].start : -1,
      .vertex_temps = vs->common.temps, .fragment_temps = fs->common.temps,
      .constant_dwords = vertex_shared_dwords,
      .vertex_uniform_results = vs->vs.uniform_results.count,
      .vertex_preamble = vs->vs.uniform_results.count ? vertex_usc + vs->vs.uniform_preamble_offset : 0,
      .vertex_preamble_temps = vs->vs.uniform_preamble_temps,
      .varying = {
         .smooth = raster->vs.f32_smooth, .flat = raster->vs.f32_flat, .noperspective = raster->vs.f32_npc,
         .provoking_vertex = provoking_vertex,
         .z = fs->fs.uses.z, .w = fs->fs.uses.w, .point_coords = fs->fs.uses.pntc,
      },
      .clip_planes = BITFIELD_MASK(raster->vs.clip_count),
      .reuse_vertex_constants = reuse_vertex_constants,
      .continues_render = batch->count != 0,
      .reads_front_face = fs->common.sys_vals[SYSTEM_VALUE_FRONT_FACE].count != 0,
      .front_face_op = fs->common.sys_vals[SYSTEM_VALUE_FRONT_FACE].count ? front_face_op : 0,
      .framebuffer_layer = ctx->framebuffer_layer,
      .fragment_constant_dwords = fragment_dwords,
      .fragment_constants = fragment_dwords ? fragment : NULL,
      .blend_constants = fs->fs.blend_consts.count ? ctx->blend_color.color : NULL,
      .fragment_spill_dwords = fs->common.spill_info.count,
      .fragment_scratch_dwords = fs->common.scratch_info.count,
      .fragment_literal_dwords = fs->common.fs_literals.count,
      .fragment_literals = fs->common.fs_literals.count ? fs->common.fs_literal_values : NULL,
      .pds_offset = pds_offset, .vertex_usc = vertex_usc, .fragment_usc = fragment_usc,
      .background_usc = render_usc + tile_offset, .eot_usc = render_usc + tile_offset + background_usc_size,

      .viewport = &viewport,
      .texture = resources->textures.fragment ? textures[0] : NULL,
      .texture_slots = fragment_texture_slots,
      .background_texture = load_color ? color_load : NULL,
      .background_temps = background_temps,
      .background_dwords = background_dwords,
   };
   memcpy(info.clear_color, color->clear_color, sizeof(info.clear_color));
   if (info.visibility)
      info.triangle_merge = false;
   memcpy(info.streams, vertex_streams, stream_count * sizeof(*vertex_streams));
   struct pvr_native_draw_streams commands;
   native_write_private_buffer(info.fragment_spill, &screen->fragment_spill, fs->common.spilled_temps != 0);
   native_write_private_buffer(info.fragment_scratch, &screen->fragment_scratch, fs->common.scratch != 0);
   uint32_t index_list[8];
   unsigned index_words = 0;
   if (!native_prepare_draw(batch, (void *)mem, (void *)pds, tile_code,
                             tile_code + background_usc_size, &commands, &info, index_list, &index_words))
      return native_draw_failure("command encoding");
   /* A reused encoding leaves the recorded VDM state current. */
   if (!index_words) {
      batch->vertex_state_valid = commands.vertex_state_words == ARRAY_SIZE(batch->vertex_state);
      if (batch->vertex_state_valid)
         memcpy(batch->vertex_state, commands.vertex_state, sizeof(batch->vertex_state));
   }
   if (replays && group_replay && !reads_color && !depth_feedback && !discard &&
       !info.vertex_preamble && !info.vertex_uniform_results && !info.xfb &&
       !info.reuse_vertex_constants && !capture_snapshot && !snapshot_copy && !restore_snapshot) {
      unsigned used = batch->count ? batch->count + batch->inherited_draws : 0;
      unsigned word = raster->common.spill_info.start - resources->geometry_instanced -
                      resources->geometry_segmented;
      replays->consumed = native_extend_geometry_replay(mem, pds, &info, &commands, resources,
                                                        word, replays, 32 - MIN2(used, 32));
   }
   /* Both paths initialize the same tile registers. A full overwrite
    * makes the initial color unobservable, so retain the ordinary partial
    * render program for the final kick as well. The KMD can then share
    * the command while preserving the distinct completion signals. */
   if (overwrite_color || copy_store.maxx)
      memcpy(commands.fragment, commands.partial_fragment, sizeof(commands.fragment));
   if (copy_store.maxx) {
      commands.fragment[88] &= ~BITFIELD_BIT(17);
      commands.partial_fragment[88] &= ~BITFIELD_BIT(17);
   }
   if (restore_snapshot) {
      /* First tile loads read the cached image. After a partial render the
       * reload program reads the tile that was stored to the real target. */
      const unsigned reload_data = offsetof(struct pvr_native_draw_memory, background) +
                                   PVR_NATIVE_TEXTURE_STATE_DWORDS * sizeof(uint32_t);
      const unsigned reload_pds = ALIGN_POT(sizeof(struct pvr_native_draw_pds), 16);
      static_assert(sizeof(((struct pvr_native_draw_memory *)0)->background) >=
                    2 * PVR_NATIVE_TEXTURE_STATE_DWORDS * sizeof(uint32_t),
                    "Snapshot load and reload descriptors must fit in the draw slot.");
      static_assert(ALIGN_POT(sizeof(struct pvr_native_draw_pds), 16) +
                    sizeof(struct pvr_native_pixel_program) <= page_size,
                    "Snapshot reload PDS program must fit in the draw slot.");
      struct pvr_native_pixel_program *reload = (void *)(pds + reload_pds);
      if (!native_color_load_state(surface, (void *)(mem + reload_data)) ||
          !pvr_native_encode_pixel_program(reload, info.background_usc, background_temps,
                                          state + reload_data, PVR_NATIVE_TEXTURE_STATE_DWORDS))
         return native_draw_failure("snapshot tile reload");
      for (unsigned partial = 0; partial < 2; partial++) {
         uint32_t *stream = partial ? commands.partial_fragment : commands.fragment;
         stream[70] = pds_offset + reload_pds;
         stream[71] = stream[70] + offsetof(struct pvr_native_pixel_program, uniform_code);
         stream[73] = stream[70] + offsetof(struct pvr_native_pixel_program, uniform_data);
         if (snapshot_coverage)
            stream[88] &= ~BITFIELD_BIT(17);
         else
            stream[88] |= BITFIELD_BIT(17);
      }
      snapshot->active = false;
   }
   bool checked_blend = !depth_test && fs->fs.native_checked_rgba_blend &&
      pvr_get_packed_bvnc(&screen->info) == PVR_BVNC_PACK(36, 56, 104, 183);
   bool pixel_merge = sample_ignores_lod && fs->fs.native_pixel_merge_safe &&
                      (!fs->fs.uses.discard || punch_through) && !fs->fs.uses.depth_feedback &&
                      (!fs->fs.uses.fbfetch || checked_blend) && !fs->common.uses.side_effects &&
                      !fs->common.uses.atomics && !fs->common.uses.ia_sampler;
   uint32_t flags = (depth_test || info.packed_zs ? DRM_PVR_SUBMIT_JOB_FRAG_CMD_DEPTHBUFFER : 0) |
                    (stencil_test || info.packed_zs ? DRM_PVR_SUBMIT_JOB_FRAG_CMD_STENCILBUFFER : 0);
   if (!pixel_merge || stencil_test || color_layout.tile_count || samples > 1)
      flags |= DRM_PVR_SUBMIT_JOB_FRAG_CMD_DISABLE_PIXELMERGE;
   if (info.visibility)
      flags |= DRM_PVR_SUBMIT_JOB_FRAG_CMD_GET_VIS_RESULTS | DRM_PVR_SUBMIT_JOB_FRAG_CMD_DISABLE_PIXELMERGE;
   batch->mip_draw = (struct pipe_scissor_state){0};
   bool track_color_bounds = color->pending_clear && color->base.last_level &&
      native_tracks_uploaded_alpha(color) && !ctx->color_slice[0].level &&
      ctx->color_slice[0].format == color->base.format &&
      width == color->base.width0 && height == color->base.height0;
   bool track_depth_bounds = z_only_render && depth_slice && depth_slice->pending_clear &&
      !depth_slice->shadow_offset && depth && !depth->base.last_level && depth->base.array_size == 1 &&
      !ctx->vs->info.vs.window_space_position &&
      !(ctx->vs->info.outputs_written & (VARYING_BIT_VIEWPORT | VARYING_BIT_LAYER)) &&
      !ctx->depth_layer && !ctx->depth_level && width == depth->base.width0 &&
      height == depth->base.height0;
   if (!batch->count && !load_color && !restore_snapshot && !snapshot_copy && !scratch &&
       color_count == 1 && !primary && (track_color_bounds || track_depth_bounds) && !discard && !capture &&
       samples == 1 && !ctx->gs && !ctx->tes && !ctx->tcs && instances == 1 &&
       topology == PVR_NATIVE_TRI_LIST && !indexed &&
       rast && rast->fill_front == PIPE_POLYGON_MODE_FILL && rast->fill_back == PIPE_POLYGON_MODE_FILL &&
       !rast->conservative_raster_mode &&
       !ve->has_instance_attributes && !fs->common.uses.side_effects &&
       !fs->common.uses.atomics) {
      if (!native_projected_damage(screen->vertex_cache.cull, cull, &viewport,
                                   width, height, &batch->mip_draw))
         native_mesh_pixel_bounds(&screen->vertex_cache,ctx,&viewport,packed_indices,draw->count,
                                  width,height,&batch->mip_draw);
      batch->mip_terminate = ((struct pvr_native_draw_memory *)mem)->ppp.terminate;
   }
   if (batch->count) {
      /* Depth comparison and writes are per draw. The fragment job only
       * needs the attachment once a draw in the batch enables depth. */
      if (zs_test && !batch->depth) {
         if (!pvr_native_encode_fragment_zs(batch->streams.fragment, info.depth, depth_width,
                                            depth_height, samples, info.depth_format, info.clear_depth, info.load_depth,
                                            info.compressed_depth) ||
             !pvr_native_encode_fragment_zs(batch->streams.partial_fragment, info.depth, depth_width,
                                            depth_height, samples, info.depth_format, info.clear_depth, info.load_depth,
                                            info.compressed_depth))
            return native_draw_failure("depth/stencil attachment promotion");
         batch->depth = depth;
         batch->depth_slice = depth_slice;
      }
      if (!z_only_render) {
         batch->streams.fragment[8] &= ~PVR_NATIVE_ZLS_ONLY_RENDER;
         batch->streams.partial_fragment[8] &= ~PVR_NATIVE_ZLS_ONLY_RENDER;
      }
      /* Put adjacent inherited-state index lists in one sequential stream.
       * Previous draws stay terminated until all validation has succeeded. */
      bool append = index_words && index_words <= batch->index_room;
      if (!append) {
         uint64_t vdm = state + offsetof(struct pvr_native_draw_memory, vdm);
         batch->tail[0] = 0x80000000 | (uint32_t)(vdm >> 32); /* VDM STREAM_LINK */
         batch->tail[1] = (uint32_t)vdm;
         batch->index_room = 0;
      }
      if (index_words) {
         uint32_t *dst = batch->tail;
         if (!append) {
            struct pvr_native_draw_memory *slot_memory = (void *)mem;
            dst = slot_memory->index_lists;
            batch->index_room = ARRAY_SIZE(slot_memory->index_lists);
         }
         memcpy(dst, index_list, index_words * sizeof(*dst));
         commands.vdm_tail = dst + index_words - 3;
         batch->index_room -= index_words - 3;
      }
      batch->streams.geometry[8] = MAX2(batch->streams.geometry[8], commands.geometry[8]);
      batch->flags |= flags;
      batch->reads_color = reads_color;
      batch->samples_depth |= samples_depth;
   } else {
      batch->index_room = 0;
      batch->inherited_draws = 0;
      batch->streams = commands;
      batch->snapshot_initializes = restore_snapshot;
      batch->snapshot_copy = snapshot_copy;
      batch->snapshot_damage = (struct pipe_scissor_state){0};
      batch->snapshot_regions = (struct native_damage_regions){0};
      batch->color_writeback = copy_store;
      if (color->damage.maxx && load_color && !depth_only && !zs_test && !scratch &&
          color_count == 1 && primary == 0 && samples == 1 &&
          color->base.target == PIPE_TEXTURE_2D && !ctx->color_slice[0].level &&
          !ctx->color_slice[0].layer && width == surface->width && height == surface->height) {
         /* Preserve entire tiles, including compression blocks at the damage boundary. */
         const struct pipe_scissor_state *damage = &color->damage;
         struct pipe_scissor_state clip = {
            .minx = damage->minx & ~15u,
            .miny = damage->miny & ~15u,
            .maxx = MIN2(ALIGN_POT(damage->maxx, 16), width),
            .maxy = MIN2(ALIGN_POT(damage->maxy, 16), height),
         };
         if (clip.minx || clip.miny || clip.maxx != width || clip.maxy != height)
            batch->color_writeback = clip;
      }
      batch->ctx = ctx;
      memcpy(batch->colors, targets, sizeof(targets));
      batch->depth = zs_test ? depth : NULL;
      batch->depth_slice = depth_slice;
      batch->depth_bias = depth_bias;
      batch->depth_bias_enabled = depth_bias_enabled;
      batch->reads_color = reads_color;
      batch->depth_feedback = info.depth_feedback;
      batch->samples_depth = samples_depth;
      batch->flags = flags;
   }
   batch->writes_zs = (batch->count && batch->writes_zs) || depth_state.write || stencil_test;
   /* Tiles without primitives keep their contents and are not processed, so
    * the tiler may skip tiles outside all draws. Combined draws and prepared
    * filters can add primitives that this draw does not describe. */
   struct pipe_scissor_state draw_bounds = {0};
   if ((batch->count ? batch->draw_bounds.maxx != 0 : load_color) && batch->count < 16 &&
       color_count == 1 && !primary && samples == 1 && !zs_test && !depth_only && !discard &&
       !scratch && !pre_raster_work && !ctx->framebuffer_layer && !capture && !snapshot_copy &&
       !restore_snapshot && !capture_snapshot && !replays && !prepare.program && !pair->dynamic_filter &&
       native_small_draw_bounds(ctx, draw, topology, draw_info, indexed, &viewport, min, max, &draw_bounds) &&
       batch->count)
      draw_bounds = native_damage_union(batch->draw_bounds, draw_bounds);
   batch->draw_bounds = draw_bounds;
   if (!snapshot_coverage && snapshot->valid && snapshot->owner == targets[0]) {
      struct pipe_scissor_state damage;
      if (color_count != 1 || primary != 0 || samples != 1 ||
          (!load_color && !batch->count) || surface->format != color->base.format ||
          color->damage.maxx || depth_only || zs_test || discard ||
          ctx->framebuffer_layer || scratch || pre_raster_work ||
          !native_snapshot_draw_damage(ctx, draw, topology, draw_info, indexed, min, max, &damage)) {
         damage = (struct pipe_scissor_state){0, 0, color->base.width0, color->base.height0};
      }
      batch->snapshot_damage = native_damage_union(batch->snapshot_damage, damage);
      native_damage_add(&batch->snapshot_regions, damage);
   }

   /* The client confines rendering to the damage it reported. Disable
    * the color-only optimization if the batch gains a Z/S attachment. */
   if (zs_test)
      batch->color_writeback.maxx = 0;
   if (new_scissor) {
      uint8_t *table = (uint8_t *)render->commands.map + table_offset;
      memcpy(table + scissor_index * sizeof(scissor), scissor, sizeof(scissor));
      memcpy(batch->scissor, scissor, sizeof(scissor));
      batch->scissor_index = scissor_index;
   }
   batch->can_order_tile_passes = can_order_tile_passes && (!batch->count || batch->can_order_tile_passes);
   batch->punch_through = punch_through;
   batch->isp_user_pass = info.isp_user_pass;
   batch->tail = commands.vdm_tail;
   batch->color_terminate = !indexed && !index_words ?
      ((struct pvr_native_draw_memory *)mem)->ppp.terminate : NULL;
   batch->vertex_constant_dwords = vertex_dwords;
   batch->vertex_texture_slots = vertex_texture_slots;
   batch->vertex_ubo_dwords = vertex_ubo_dwords;
   batch->vertex_array_count = vertex_array_count;
   batch->vertex_gather_mask = resources->gathers.vertex;
   batch->vertex_literal_dwords = vertex_literals.count;
   batch->fragment_accesses_buffers = (batch->count && batch->fragment_accesses_buffers) ||
                                      fragment_accesses_buffers;
#ifdef HAVE_POWERVR
   for (unsigned i = 0; i < shared_read_count; i++) {
      unsigned j = 0;
      while (j < batch->shared_read_count && batch->shared_reads[j] != shared_reads[i])
         j++;
      if (j == batch->shared_read_count)
         batch->shared_reads[batch->shared_read_count++] = shared_reads[i];
   }
#endif
   batch->external_shader_writes = (batch->count && batch->external_shader_writes) ||
                                   capture || geometry_query || resources->vertex_ssbos || resources->fragment_ssbos ||
                                   resources->vertex_image_end || resources->fragment_image_end;
   batch->geometry_can_overlap = (!batch->count || batch->geometry_can_overlap) &&
                                 !pre_raster_work && !ctx->gs && !resources->textures.vertex &&
                                 !resources->vertex_ssbos && !resources->vertex_image_end;
   /* Packing a nonindexed draw can produce indices only together with a
    * complete private copy of all vertex streams. Culling may replace the
    * index list with another driver-owned buffer in the same render slot. */
   batch->external_fragment_only = (!batch->count || batch->external_fragment_only) &&
                                   batch->geometry_can_overlap && (private_inputs || (!indexed && packed_indices)) &&
                                   !ctx->tes && !ctx->tcs && !resources->vertex_ubos &&
                                   !capture && !geometry_query && !vs->common.uses.side_effects &&
                                   !vs->common.uses.atomics && !ctx->vs->info.writes_memory;
   batch->defines_opaque_alpha =
      color_count == 1 && !primary && !discard && !depth_only && !zs_test &&
      !pre_raster_work && !scratch && samples == 1 && !ctx->gs && !ctx->tcs && !ctx->tes &&
      !ctx->framebuffer_layer && !ctx->color_slice[0].level && !ctx->color_slice[0].layer &&
      !fs->fs.uses.discard && !fs->common.uses.side_effects &&
      !batch->color_writeback.maxx && !indexed && instances == 1 && draw->count == 4 &&
      topology == PVR_NATIVE_TRI_FAN && !min[0] && !min[1] &&
      max[0] == color->base.width0 && max[1] == color->base.height0 &&
      native_draw_defines_opaque_alpha(ctx, color, draw, fragment, fragment_dwords);
   /* Limit inheritance to direct, private fetch streams with inline shader
    * state. The bound is derived from the full resident attribute ranges,
    * so every index still receives the ordinary bounds and bias checks. */
   batch->vertex_upload.ready = batch->vertex_upload.fetch_ready = false;
   /* A non-indexed draw whose vertices were not repacked has no index list. */
   if ((indexed ? !indexed->primitive_restart : !info.indices) && !scratch &&
       !robust_vertex_fetch && stream_count && !ve->has_instance_attributes &&
       !pre_raster_work && !ctx->gs && !ctx->tcs && !ctx->tes && !ctx->framebuffer_layer &&
       instances == 1 && !start_instance && !draw_instance && !pair->has_loops &&
       !pair->dynamic_filter && !filter.varying && !shader_filter.point_unit && !use_box &&
       !ctx->vs->info.num_textures && !resources->textures.vertex &&
       native_inheritable_fragment_textures(ctx, batch, resources->textures.fragment) &&
       !resources->vertex_ubos && !resources->fragment_ubos && !batch->external_shader_writes &&
       !ctx->vertex_uniforms.buffer && !ctx->fragment_uniforms.buffer &&
       !info.visibility && !discard && !capture_snapshot && !snapshot_copy &&
       !snapshot->valid && !needs_vertex_id &&
       color_count == 1 && !primary && !color->damage.maxx && !batch->mip_draw.maxx &&
       native_inheritable_topology(topology) && !batch->defines_opaque_alpha &&
       !screen->lost) {
      unsigned limit = UINT_MAX;
      for (unsigned i = 0; i < stream_count; i++) {
         const struct pvr_native_vertex_stream *stream = &vertex_streams[i];
         if (!native_stable_buffer(owners[i]) || stream->size < stream->dwords * 4) {
            limit = 0;
            break;
         }
         if (stream->stride)
            limit = MIN2(limit, 1 + (stream->size - stream->dwords * 4) / stream->stride);
      }
#ifdef HAVE_POWERVR
      if ((color->shared && !native_shared_color_writer(color)) || (depth && depth->shared))
         limit = 0;
#endif
      if (batch->draw_state.terminate_ppp) {
         batch->inherited_vertex_limit = limit;
         batch->inherited_state = ctx->draw_generation;
         batch->inherited_resources = screen->resource_revision;
      }
      /* The vertex shared registers hold only the default uniforms, the
       * literals and the values derived from them by the preamble. The
       * encoder recorded this draw's PPP state for later index lists. */
      batch->vertex_upload.ready = limit && batch->draw_state.terminate_ppp && !use_box && vertex_dwords &&
         vertex_dwords == ctx->vertex_uniforms.dwords && !vertex_texture_slots && !vertex_ubo_dwords &&
         !vertex_array_count && !resources->gathers.vertex && !resources->vertex_ssbos &&
         !resources->vertex_image_end && !pair->gs && batch->vertex_literal_dwords == vertex_literals.count &&
         native_pair_vertex_constraint(ctx, pair, &batch->vertex_upload.known);
      batch->vertex_upload.generation = ctx->draw_generation;
      batch->vertex_upload.constant_changes = ctx->vertex_constant_changes;
      batch->vertex_upload.uniform_dwords = vertex_dwords;
      batch->vertex_upload.shareds = vertex_shared_dwords;
      batch->vertex_upload.uniform_results = vs->vs.uniform_results.count;
      batch->vertex_upload.preamble = info.vertex_preamble;
      batch->vertex_upload.preamble_temps = info.vertex_preamble_temps;
      batch->vertex_upload.literal_start = vertex_literals.start;
      batch->vertex_upload.vertex_limit = limit;
      batch->vertex_upload.resources = screen->resource_revision;
      /* The private buffers are only replaced by a full draw. */
      batch->vertex_upload.has_spill = vs->common.spill_info.count != 0;
      batch->vertex_upload.spill_start = vs->common.spill_info.start;
      native_write_private_buffer(batch->vertex_upload.spill, &screen->vertex_spill,
                                  vs->common.spilled_temps != 0);
      batch->vertex_upload.has_scratch = vs->common.scratch_info.count != 0;
      batch->vertex_upload.scratch_start = vs->common.scratch_info.start;
      native_write_private_buffer(batch->vertex_upload.scratch, &screen->vertex_scratch,
                                  vs->common.scratch != 0);
      /* The fetch program reads only the direct, non-instanced streams. */
      batch->vertex_upload.fetch_ready = limit && batch->draw_state.terminate_ppp && !use_box &&
         !pair->gs && !resources->vertex_ssbos && !resources->vertex_image_end &&
         batch->vertex_state_valid;
      batch->vertex_upload.buffer_changes = ctx->vertex_buffer_changes;
      memcpy(batch->vertex_upload.streams, vertex_streams, stream_count * sizeof(*vertex_streams));
      batch->vertex_upload.stream_count = stream_count;
      batch->vertex_upload.vertex_usc = vertex_usc;
      batch->vertex_upload.vertex_temps = info.vertex_temps;
      memcpy(batch->vertex_upload.vertex_state, batch->vertex_state, sizeof(batch->vertex_state));
   }
   if (replays)
      batch->inherited_draws += replays->consumed - 1;
   batch->count++;
   if (capture) {
      u_foreach_bit(i, xfb_output->xfb_info->buffers_written) {
         struct native_stream_output_target *target = (struct native_stream_output_target *)ctx->xfb_targets[i];
         target->stride = xfb_output->xfb_info->buffers[i].stride;
         ((struct native_resource *)target->base.buffer)->revision = ++screen->resource_revision;
      }
   }
   if (capture_snapshot) {
      if (!native_submit_draws_locked(screen))
         return false;
      snapshot->active = snapshot->valid = true;
      snapshot->generation = ++screen->resource_revision;
   }
   if (prepare.program)
      native_render_filter_locked(screen, ctx, shader_filter.point_unit - 1, &prepare);
   uint64_t map_hint = screen->next_vertex_map;
   screen->next_vertex_map = screen->submitted_vertex_map = 0;
   if (batch->count == 1 && pair->dynamic_filter && pair->dynamic_filter->axis == 0 &&
       !indexed && draw->count == 4 && topology == PVR_NATIVE_TRI_STRIP && instances == 1 &&
       !start_instance && !draw_instance && !ctx->gs && !ctx->tcs && !ctx->tes &&
       filter.extent[0] && filter.extent[1] && !pair->has_loops && !reads_color &&
       !pre_raster_work && !zs_test && !discard && !scratch && !ctx->depth &&
       !ctx->framebuffer_layer && ctx->framebuffer_layers <= 1 && !info.visibility &&
       color_count == 1 && !primary && samples == 1 && !ctx->color_slice[0].level &&
       !ctx->color_slice[0].layer && surface->width == width && surface->height == height &&
       !batch->external_shader_writes && !color->damage.maxx &&
       !(color->base.bind & (PIPE_BIND_SHARED | PIPE_BIND_SCANOUT | PIPE_BIND_DISPLAY_TARGET)) &&
       (surface->format == PIPE_FORMAT_R8G8B8A8_UNORM || surface->format == PIPE_FORMAT_B8G8R8A8_UNORM) &&
       !native_cover_constant_filter(screen, ctx, draw, filter, fragment, fragment_dwords,
                                     min, max, width, height, color))
      return false;
   if (map_hint && batch->count == 1 && !capture_snapshot && !snapshot_copy && !prepare.program) {
      for (unsigned i = 0; i < input_stream_count; ++i) {
         if (owners[i] && owners[i]->bo.address == map_hint) {
            screen->submitted_vertex_map = map_hint;
            break;
         }
      }
   }
   return !screen->lost && ((!isolate_draw && (!group_replay || batch->count + batch->inherited_draws < 32) &&
                             !snapshot_copy && !screen->submitted_vertex_map) ||
                            native_submit_draws_locked(screen));
}

static bool native_draw_locked(struct native_screen *screen, struct native_context *ctx,
                               const uint64_t *scratch,
                               const struct pipe_draw_start_count_bias *draw,
                               enum pvr_native_topology topology,
                               const struct native_indexed_draw *indexed, const struct pipe_draw_info *draw_info,
                               unsigned gs_primitive_base, unsigned gs_invocation, unsigned gs_first_vertex,
                               unsigned draw_instance)
{
   struct native_fragment_state *fs = ctx->fragment_state;
   struct native_resource *image = NULL;
   if (fs && ctx->fs == fs->original && ctx->vs && !ctx->gs && !ctx->tcs && !ctx->tes &&
       !ctx->vs->info.writes_memory && !ctx->fs->info.writes_memory &&
       fs->original->info.num_textures >= 2) {
      if (!fs->attempted) {
         fs->attempted = true;
         uint32_t opaque_views = 0;
         for (unsigned i = 0; i < PVR_NATIVE_SAMPLERS; ++i) {
            const struct pipe_sampler_view *view = ctx->fragment_samplers.textures[i];
            if (view && native_sampler_swizzle(view->format, view->swizzle_a) == PIPE_SWIZZLE_1)
               opaque_views |= BITFIELD_BIT(i);
         }
         fs->packed = pvr_native_pack_sample_channels(fs->original, opaque_views,
                                                       &fs->rgb, &fs->red, &fs->needs_opaque);
         if (fs->packed)
            ralloc_steal(fs, fs->packed);
      }
      if (fs->packed)
         image = native_channel_image_locked(screen, ctx, fs);
   }
   bool failed = false;
   struct pipe_sampler_view view;
   struct pipe_sampler_view *original = NULL;
   if (image) {
      original = ctx->fragment_samplers.textures[fs->rgb];
      view = *original;
      view.texture = &image->base;
      view.format = PIPE_FORMAT_R8G8B8A8_UNORM;
      view.swizzle_a = PIPE_SWIZZLE_W;
      ctx->fragment_samplers.textures[fs->rgb] = &view;
      ctx->fs = fs->packed;
   }
   bool ok = native_emit_draw_locked(screen, ctx, scratch, draw, topology, indexed, draw_info,
                                     gs_primitive_base, gs_invocation, gs_first_vertex,
                                     draw_instance, &failed, NULL);
   if (image) {
      ctx->fs = fs->original;
      ctx->fragment_samplers.textures[fs->rgb] = original;
      if (failed)
         ok = native_emit_draw_locked(screen, ctx, scratch, draw, topology, indexed, draw_info,
                                      gs_primitive_base, gs_invocation, gs_first_vertex,
                                      draw_instance, &failed, NULL);
   }
   return ok;
}

/* Bin the tiles whose physical contents still differ from the snapshot.
 * The coverage draw has no color writes. The normal attachment background
 * program loads the cached pixels before any application fragments run. */
static bool
native_add_snapshot_coverage(struct native_screen *screen, struct native_context *ctx)
{
   struct native_color_snapshot *snapshot = &screen->snapshot;
   struct native_render_batch *batch = &screen->render.batch;
   const struct native_resource *target = snapshot->owner;
   const struct pipe_scissor_state *dirty = &snapshot->dirty;
   if (!snapshot->active || !dirty->maxx || batch->count ||
       !target || ctx->color[0] != &target->base || ctx->framebuffer_layers > 1 ||
       ctx->color_slice[0].level || ctx->color_slice[0].layer ||
       ctx->framebuffer_width != target->base.width0 ||
       ctx->framebuffer_height != target->base.height0 ||
       ctx->color_slice[0].format != target->base.format || target->damage.maxx ||
       snapshot->storage_revision != target->revision ||
       ctx->gs || ctx->tcs || ctx->tes || ctx->xfb_count ||
       (ctx->dsa && (ctx->dsa->depth_enabled || ctx->dsa->stencil[0].enabled)) ||
       (ctx->queries_enabled && (ctx->query || ctx->primitives_generated || ctx->primitives_emitted)))
      return true;
   for (unsigned i = 1; i < ARRAY_SIZE(ctx->color); i++)
      if (ctx->color[i])
         return true;

   struct pipe_scissor_state boxes[native_snapshot_max_regions];
   unsigned count = snapshot->regions.full ? 1 : snapshot->regions.count;
   if (!count)
      return true;
   unsigned width = target->base.width0, height = target->base.height0;
   uint64_t area = 0;
   for (unsigned i = 0; i < count; i++) {
      struct pipe_scissor_state box = snapshot->regions.full ? *dirty : snapshot->regions.boxes[i];
      box.minx &= ~15u;
      box.miny &= ~15u;
      box.maxx = MIN2(ALIGN_POT(box.maxx, 16), width);
      box.maxy = MIN2(ALIGN_POT(box.maxy, 16), height);
      boxes[i] = box;
      area += (uint64_t)(box.maxx - box.minx) * (box.maxy - box.miny);
   }
   if (area * 4 >= (uint64_t)width * height * 3)
      return true;

   if (!snapshot->coverage) {
      struct native_snapshot_coverage *coverage = calloc(1, sizeof(*coverage));
      if (!coverage)
         return true;
      size_t bytes = align(native_snapshot_vertex_stride * render_slots, page_size);
      if (native_create_resource_bo_locked(screen, &coverage->vertex.bo, bytes,
                                           DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS)) {
         free(coverage);
         return true;
      }
      coverage->vertex.base.width0 = bytes;
      coverage->vertex.base.target = PIPE_BUFFER;
      coverage->vertex.base.bind = PIPE_BIND_VERTEX_BUFFER;

      nir_builder vs = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, pco_nir_options(), "PowerVR snapshot coverage vertex");
      nir_variable *in = nir_create_variable_with_location(
         vs.shader, nir_var_shader_in, VERT_ATTRIB_GENERIC0, glsl_vec2_type());
      nir_variable *out = nir_create_variable_with_location(
         vs.shader, nir_var_shader_out, VARYING_SLOT_POS, glsl_vec4_type());
      nir_def *xy = nir_load_var(&vs, in);
      nir_store_var(&vs, out, nir_vec4(&vs, nir_channel(&vs, xy, 0), nir_channel(&vs, xy, 1),
                                       nir_imm_float(&vs, 0), nir_imm_float(&vs, 1)), 0xf);

      nir_builder fs = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, pco_nir_options(), "PowerVR snapshot coverage fragment");
      out = nir_create_variable_with_location(
         fs.shader, nir_var_shader_out, FRAG_RESULT_DATA0, glsl_vec4_type());
      nir_store_var(&fs, out, nir_imm_vec4(&fs, 0, 0, 0, 0), 0xf);

      static const struct native_vertex_elements elements = {
         .formats = {[VERT_ATTRIB_GENERIC0] = PIPE_FORMAT_R32G32_FLOAT},
         .attrs = {{.stride = 8, .dwords = 2}}, .count = 1, .dwords = 2,
      };
      static const struct pipe_blend_state no_writes = {0};
      coverage->ctx = (struct native_context){
         .sample_mask = UINT32_MAX, .has_viewport = true, .blend = &no_writes,
         .vertices = {&coverage->vertex.base}, .elements = &elements,
         .vs = vs.shader, .fs = fs.shader,
      };
      snapshot->coverage = coverage;
   }

   struct native_context *coverage = &snapshot->coverage->ctx;
   coverage->color[0] = ctx->color[0];
   coverage->color_slice[0] = ctx->color_slice[0];
   coverage->framebuffer_width = ctx->framebuffer_width;
   coverage->framebuffer_height = ctx->framebuffer_height;
   coverage->priority = ctx->priority;
   unsigned slot = screen->render.next_slot;
   if (!native_wait_render_slot(screen, &screen->render.slots[slot]))
      return false;
   coverage->vertex_offset[0] = slot * native_snapshot_vertex_stride;
   float *positions = (void *)((uint8_t *)snapshot->coverage->vertex.bo.map + coverage->vertex_offset[0]);
   float sx = 2.0f / width, sy = 2.0f / height;
   for (unsigned i = 0; i < count; i++) {
      const struct pipe_scissor_state *box = &boxes[i];
      float x0 = box->minx * sx - 1.0f, x1 = box->maxx * sx - 1.0f;
      float y0 = box->miny * sy - 1.0f, y1 = box->maxy * sy - 1.0f;
      const float rect[] = {x0,y0, x1,y0, x0,y1, x0,y1, x1,y0, x1,y1};
      memcpy(positions + 12 * i, rect, sizeof(rect));
   }
   coverage->viewport = (struct pipe_viewport_state){
      .scale = {width * 0.5f, height * 0.5f, 1},
      .translate = {width * 0.5f, height * 0.5f, 0},
   };
   const struct pipe_draw_start_count_bias rectangles = {.count = 6 * count};
   if (!native_draw_locked(screen, coverage, NULL, &rectangles, PVR_NATIVE_TRI_LIST,
                            NULL, NULL, 0, 0, 0, 0))
      return false;
   /* Keep the next real draw in the same VDM stream and render context. */
   assert(batch->count && batch->ctx == coverage);
   batch->ctx = ctx;
   return true;
}

static bool native_draw_layer_locked(struct native_screen *screen, struct native_context *ctx,
                                       const struct pipe_draw_start_count_bias *draw,
                                       enum pvr_native_topology topology,
                                       const struct native_indexed_draw *indexed, const struct pipe_draw_info *draw_info)
{
   uint8_t *pixels[PVR_NATIVE_COLOR_ATTACHMENTS] = {0};
   bool unaligned = false;
   for (unsigned i = 0; i < ARRAY_SIZE(ctx->color); i++) {
      struct pipe_resource *target = ctx->color[i];
      if (!target)
         continue;
      struct native_resource *color = (struct native_resource *)target;
      struct native_color_slice slice = ctx->color_slice[i];
      size_t offset = native_image_offset(color, slice.level, slice.layer);
      if (!(offset & 3))
         continue;
      /* Keep the TPU's compact mip chain intact when the PBE cannot
       * address the last byte of an R8 texture directly. */
      if (target->format != PIPE_FORMAT_R8_UNORM || u_minify(target->width0, slice.level) != 1 ||
          u_minify(target->height0, slice.level) != 1 || !color->bo.map)
         return false;
      pixels[i] = (uint8_t *)color->bo.map + offset;
      unaligned = true;
   }
   const bool segmented = ctx->gs &&
      ctx->gs->info.gs.vertices_out > pvr_native_geometry_vertex_limit(ctx->gs);
   if (ctx->gs && (segmented || ctx->gs->info.gs.invocations > 1)) {
      /* A non-segmented invocation runs the user GS once, so its query
       * contribution is unique. Overlapping segments would double-count. */
      if (ctx->xfb_count || unaligned || (segmented && ctx->queries_enabled && ctx->primitives_generated) ||
          (topology != PVR_NATIVE_POINT_LIST && topology != PVR_NATIVE_LINE_LIST &&
           topology != PVR_NATIVE_LINE_LIST_ADJ && topology != PVR_NATIVE_TRI_LIST &&
           topology != PVR_NATIVE_TRI_LIST_ADJ) || (indexed && indexed->primitive_restart) ||
          (!indexed && draw->count > UINT_MAX - draw->start))
         return native_draw_failure("segmented geometry draw");
      const unsigned vertices = ctx->gs->info.gs.vertices_out;
      const unsigned overlap = mesa_vertices_per_prim(ctx->gs->info.gs.output_primitive) - 1;
      const unsigned limit = pvr_native_geometry_vertex_limit(ctx->gs);
      unsigned chunk = pvr_native_geometry_segment_vertices(ctx->gs, limit);
      if (overlap == 2 && ctx->gs->info.gs.uses_end_primitive && chunk == limit)
         chunk -= 2;
      if (segmented && chunk <= overlap)
         return native_draw_failure("geometry segment output allocation");
      const unsigned stride = segmented ? chunk - overlap : 1;
      const unsigned last = segmented ? vertices - overlap : 1;
      const unsigned invocations = MAX2(1, ctx->gs->info.gs.invocations);
      struct pipe_draw_start_count_bias one = *draw;
      one.count = pvr_native_min_vertices(topology);
      struct native_indexed_draw index;
      if (indexed)
         index = *indexed;
      unsigned instances = draw_info ? draw_info->instance_count : 1;
      for (unsigned instance = 0; instance < instances; ++instance) {
         for (unsigned first_input = 0; first_input <= draw->count - one.count; first_input += one.count) {
            if (indexed)
               index.address = indexed->address + (uint64_t)first_input * indexed->size;
            else
               one.start = draw->start + first_input;
            const unsigned segments = DIV_ROUND_UP(last, stride);
            const unsigned total = invocations * segments;
            for (unsigned ordinal = 0; ordinal < total;) {
               struct native_geometry_replays replays = {
                  .ordinal = ordinal, .segments = segments, .stride = stride,
                  .remaining = total - ordinal, .consumed = 1,
               };
               bool failed = false;
               if (!native_emit_draw_locked(screen, ctx, NULL, &one, topology, indexed ? &index : NULL,
                                            draw_info, first_input / one.count, ordinal / segments,
                                            (ordinal % segments) * stride, instance, &failed, &replays))
                  return false;
               ordinal += replays.consumed;
            }
         }
      }
      /* Submit the final group before an unrelated API draw can join it. */
      return native_submit_draws_locked(screen);
   }
   if (!unaligned)
      return native_add_snapshot_coverage(screen, ctx) &&
             native_draw_locked(screen, ctx, NULL, draw, topology, indexed, draw_info, 0, 0, 0, 0);
   if (!native_finish_draws_locked(screen))
      return false;

   struct pvr_native_bo *scratch = &screen->color_scratch;
   if (!scratch->handle) {
      uint64_t va = util_vma_heap_alloc(&screen->general, page_size, page_size);
      if (!va)
         return false;
      if (pvr_native_bo_create(screen->fd, screen->vm, va, page_size,
                               DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS, scratch)) {
         util_vma_heap_free(&screen->general, va, page_size);
         return false;
      }
   }
   uint64_t addresses[PVR_NATIVE_COLOR_ATTACHMENTS] = {0};
   uint8_t *scratch_bytes = scratch->map;
   for (unsigned i = 0; i < ARRAY_SIZE(pixels); i++) {
      if (pixels[i]) {
         addresses[i] = scratch->address + i * 4;
         scratch_bytes[i * 4] = *pixels[i];
      }
   }
   bool drawn = native_draw_locked(screen, ctx, addresses, draw, topology, indexed, draw_info, 0, 0, 0, 0);
   if (!native_finish_draws_locked(screen) || !drawn)
      return false;
   for (unsigned i = 0; i < ARRAY_SIZE(pixels); i++)
      if (pixels[i])
         *pixels[i] = scratch_bytes[i * 4];
   return true;
}

static bool native_draw_targets_locked(struct native_screen *screen, struct native_context *ctx,
                                       const struct pipe_draw_start_count_bias *draw,
                                       enum pvr_native_topology topology,
                                       const struct native_indexed_draw *indexed, const struct pipe_draw_info *draw_info)
{
   /* A layered attachment without a layer output receives only layer zero. */
   if (ctx->framebuffer_layers <= 1 || !ctx->gs ||
       !(ctx->gs->info.outputs_written & VARYING_BIT_LAYER) ||
       (ctx->rasterizer && ctx->rasterizer->rasterizer_discard))
      return native_draw_layer_locked(screen, ctx, draw, topology, indexed, draw_info);

   if (ctx->vs->info.writes_memory || ctx->gs->info.writes_memory)
      return native_draw_failure("layered draw with pre-raster writes");

   unsigned xfb_count = ctx->xfb_count;
   struct native_query *generated = ctx->primitives_generated;
   bool ok = true;
   for (unsigned layer = 0; layer < ctx->framebuffer_layers && ok; ++layer) {
      ctx->framebuffer_layer = layer;
      ok = native_draw_layer_locked(screen, ctx, draw, topology, indexed, draw_info) &&
           native_submit_draws_locked(screen);
      /* The original pre-raster work contributes to the queries and stream
       * output once, regardless of the number of attachment layers. */
      ctx->xfb_count = 0;
      ctx->primitives_generated = NULL;
      for (unsigned i = 0; i < ARRAY_SIZE(ctx->color); ++i)
         ctx->color_slice[i].layer += ctx->color_slice[i].layers != 0;
      ctx->depth_layer += ctx->depth != NULL;
   }
   for (unsigned i = 0; i < ARRAY_SIZE(ctx->color); ++i)
      if (ctx->color_slice[i].layers)
         ctx->color_slice[i].layer -= ctx->framebuffer_layer + 1;
   if (ctx->depth)
      ctx->depth_layer -= ctx->framebuffer_layer + 1;
   ctx->framebuffer_layer = 0;
   ctx->xfb_count = xfb_count;
   ctx->primitives_generated = generated;
   return ok;
}

static const struct native_vertex_elements native_blit_elements = {
   .formats = {[VERT_ATTRIB_GENERIC0] = PIPE_FORMAT_R32G32_FLOAT},
   .attrs = {{.stride = 8, .dwords = 2}}, .count = 1, .dwords = 2,
};

static nir_shader *native_filter_vertex(int varying, enum glsl_interp_mode interpolation)
{
   nir_builder vs = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, pco_nir_options(), "PowerVR copy vertex");
   nir_variable *input = nir_create_variable_with_location(vs.shader, nir_var_shader_in,
                                                          VERT_ATTRIB_GENERIC0, glsl_vec2_type());
   nir_variable *position = nir_create_variable_with_location(vs.shader, nir_var_shader_out,
                                                             VARYING_SLOT_POS, glsl_vec4_type());
   nir_def *xy = nir_load_var(&vs, input);
   nir_store_var(&vs, position, nir_vec4(&vs, nir_channel(&vs, xy, 0), nir_channel(&vs, xy, 1),
                                        nir_imm_float(&vs, 0), nir_imm_float(&vs, 1)), 0xf);

   if (varying >= 0) {
      nir_variable *coords_out = nir_create_variable_with_location(vs.shader, nir_var_shader_out,
                                                                   varying, glsl_vec2_type());
      coords_out->data.interpolation = interpolation;
      nir_store_var(&vs, coords_out, nir_fadd_imm(&vs, nir_fmul_imm(&vs, xy, 0.5f), 0.5f), 3);
   }
   return vs.shader;
}

/* Evaluate the original sample expression on the GPU, including its original
 * floating-point operations and terminal pack. The cache lives in texture
 * coordinates, independent of the later draw's geometry and orientation. */
static void native_render_filter_locked(struct native_screen *screen, struct native_context *ctx,
                                        unsigned slot, const struct native_box_key *key)
{
   const struct pipe_sampler_view *view = ctx->fragment_samplers.textures[slot];
   const struct native_resource *source = (struct native_resource *)view->texture;
   struct native_box_cache *cache = &screen->box_cache;
   const nir_variable *varying = NULL;
   nir_foreach_shader_in_variable(input, ctx->fs)
      varying = input;
   if (!varying || varying->type != glsl_vec2_type() ||
       !native_finish_draws_locked(screen) || source->revision != key->revision)
      return;
   unsigned w = source->base.width0, h = source->base.height0;
   struct native_resource dst = {
      .base = {.screen = &screen->base, .target = PIPE_TEXTURE_2D, .format = PIPE_FORMAT_R8G8B8A8_UNORM,
               .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW, .width0 = w, .height0 = h,
               .depth0 = 1, .array_size = 1},
      .twiddled = true, .pristine_clear = true,
   };
   size_t body = align(native_mip_layout(&dst.base, 1, NULL), page_size);
   if (!body || body > 8 * 1024 * 1024)
      return;
   dst.compression_header = align(body / 32, page_size);
   size_t bytes = body + dst.compression_header;
   struct native_context *copy = calloc(1, sizeof(*copy));
   if (!copy)
      return;
   static const float triangle[] = {-1, -1, 3, -1, -1, 3};
   struct native_resource vertex = {
      .base = {.target = PIPE_BUFFER, .width0 = sizeof(triangle), .bind = PIPE_BIND_VERTEX_BUFFER},
   };
   if (native_create_resource_bo_locked(screen, &vertex.bo, page_size, DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS))
      goto out;
   if (cache->bo.size < bytes) {
      struct pvr_native_bo next = {0};
      if (native_create_resource_bo_locked(screen, &next, bytes, 0))
         goto out;
      native_compute_free_buffer(screen, &cache->bo);
      cache->bo = next;
   }
   dst.bo = cache->bo;
   cache->key.revision = 0;
   memcpy(vertex.bo.map, triangle, sizeof(triangle));
   copy->priority = ctx->priority;
   copy->vs = native_filter_vertex(varying->data.location, varying->data.interpolation);
   copy->fs = ctx->fs;
   copy->sample_mask = UINT32_MAX;
   copy->elements = &native_blit_elements;
   copy->vertices[0] = &vertex.base;
   copy->color[0] = &dst.base;
   copy->fragment_samplers = ctx->fragment_samplers;
   bool drew = native_draw_locked(screen, copy, NULL, &(struct pipe_draw_start_count_bias){.count = 3},
                                  PVR_NATIVE_TRI_LIST, NULL, NULL, 0, 0, 0, 0);
   if (native_finish_draws_locked(screen) && drew) {
      cache->key = *key;
      cache->header = dst.compression_header;
   }
   native_discard_shader_variants(copy, NULL);
   ralloc_free((void *)copy->vs);
out:
   native_compute_free_buffer(screen, &vertex.bo);
   free(copy);
}

static bool native_color_blit_init(struct pipe_context *base, struct native_context *copy, bool pixel_coordinates)
{
   static const float positions[] = {-1, -1, 3, -1, -1, 3};
   const struct pipe_resource buffer = {
      .target = PIPE_BUFFER, .format = PIPE_FORMAT_R8_UNORM, .width0 = sizeof(positions),
      .height0 = 1, .depth0 = 1, .array_size = 1, .bind = PIPE_BIND_VERTEX_BUFFER,
   };
   struct pipe_resource *vertex = native_resource_create(base->screen, &buffer);
   if (!vertex)
      return false;
   memcpy(((struct native_resource *)vertex)->bo.map, positions, sizeof(positions));

   nir_shader *vertex_shader = native_filter_vertex(pixel_coordinates ? -1 : VARYING_SLOT_VAR0, INTERP_MODE_SMOOTH);
   nir_builder fs = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, pco_nir_options(), "PowerVR copy fragment");
   nir_variable *output = nir_create_variable_with_location(fs.shader, nir_var_shader_out,
                                                           FRAG_RESULT_DATA0, glsl_vec4_type());
   nir_def *coords;
   if (pixel_coordinates) {
      nir_variable *frag_pos = nir_create_variable_with_location(fs.shader, nir_var_shader_in,
                                                                 VARYING_SLOT_POS, glsl_vec4_type());
      nir_def *scale = nir_load_ubo(&fs, 2, 32, nir_imm_int(&fs, 0), nir_imm_int(&fs, 0),
                                    .align_mul = 4, .range = 8);
      fs.shader->info.num_ubos = 1;
      coords = nir_fmul(&fs, nir_trim_vector(&fs, nir_load_var(&fs, frag_pos), 2), scale);
   } else {
      nir_variable *coords_in = nir_create_variable_with_location(fs.shader, nir_var_shader_in,
                                                                  VARYING_SLOT_VAR0, glsl_vec2_type());
      coords_in->data.interpolation = INTERP_MODE_SMOOTH;
      coords = nir_load_var(&fs, coords_in);
   }
   nir_tex_instr *sample = nir_tex_instr_create(fs.shader, 1);
   sample->op = nir_texop_tex;
   sample->sampler_dim = GLSL_SAMPLER_DIM_2D;
   sample->dest_type = nir_type_float32;
   sample->coord_components = 2;
   sample->src[0] = (nir_tex_src){.src_type = nir_tex_src_coord, .src = nir_src_for_ssa(coords)};
   nir_def_init(&sample->instr, &sample->def, 4, 32);
   nir_builder_instr_insert(&fs, &sample->instr);
   nir_store_var(&fs, output, &sample->def, 0xf);

   *copy = (struct native_context){
      .sample_mask = UINT32_MAX,
      .vertices = {vertex}, .elements = &native_blit_elements,
      .vs = vertex_shader, .fs = fs.shader,
   };
   return true;
}

static void native_color_blit_fini(struct native_context *copy)
{
   native_discard_shader_variants(copy, NULL);
   ralloc_free((void *)copy->fs);
   ralloc_free((void *)copy->vs);
   pipe_resource_reference(&copy->vertices[0], NULL);
}

static bool native_color_blit_locked(struct native_screen *screen, struct native_context *copy,
                                     struct pipe_resource *dst, struct pipe_resource *src,
                                     bool linear)
{
   const struct pipe_sampler_state sampler = {
      .wrap_s = PIPE_TEX_WRAP_CLAMP_TO_EDGE, .wrap_t = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
      .min_mip_filter = PIPE_TEX_MIPFILTER_NONE,
      .min_img_filter = linear ? PIPE_TEX_FILTER_LINEAR : PIPE_TEX_FILTER_NEAREST,
      .mag_img_filter = linear ? PIPE_TEX_FILTER_LINEAR : PIPE_TEX_FILTER_NEAREST,
      .unnormalized_coords = linear,
   };
   struct pipe_sampler_view view = {
      .texture = src, .format = src->format, .target = PIPE_TEXTURE_2D,
      .swizzle_r = PIPE_SWIZZLE_X, .swizzle_g = PIPE_SWIZZLE_Y,
      .swizzle_b = PIPE_SWIZZLE_Z, .swizzle_a = PIPE_SWIZZLE_W,
   };
   copy->color[0] = dst;
   if (linear) {
      copy->fragment_uniforms.dwords = 2;
      copy->fragment_uniforms.values[0] = fui((float)src->width0 / dst->width0);
      copy->fragment_uniforms.values[1] = fui((float)src->height0 / dst->height0);
   }
   copy->fragment_samplers = (struct native_sampler_bindings){
      .samplers = {&sampler}, .textures = {&view},
   };
   ((struct native_resource *)dst)->pristine_clear = true;
   return native_draw_locked(screen, copy, NULL,
                             &(struct pipe_draw_start_count_bias){.count = 3},
                             PVR_NATIVE_TRI_LIST, NULL, NULL, 0, 0, 0, 0) &&
          native_submit_draws_locked(screen);
}

/* A completed private linear-to-RGBX copy provides all three logical
 * channels. Keep a compact sampler image only if every texel proves equal.
 * Published views are immutable; later writes use the original storage. */
static void native_cache_scalar_upload(struct native_screen *screen, struct native_resource *dst,
                                       const struct native_resource *src)
{
   if (dst->scalar_image.handle || !dst->compression_header || !src->bo.map ||
       src->twiddled || src->compression_header || src->pending_clear || src->write_maps ||
       dst->base.target != PIPE_TEXTURE_2D || src->base.target != PIPE_TEXTURE_2D ||
       dst->base.last_level || src->base.last_level || dst->base.nr_samples > 1 ||
       src->base.nr_samples > 1 || src->base.format != dst->base.format ||
       dst->base.flags != PIPE_RESOURCE_FLAG_TEXTURING_MORE_LIKELY ||
       dst->base.bind != (PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW) ||
       (!native_blit_rgba8(dst->base.format) && dst->base.format != PIPE_FORMAT_R8G8B8X8_UNORM &&
        dst->base.format != PIPE_FORMAT_B8G8R8X8_UNORM))
      return;
#ifdef HAVE_POWERVR
   if (dst->shared || dst->scanout || src->shared || src->scanout)
      return;
#endif
   unsigned w = dst->base.width0, h = dst->base.height0;
   if (w < 32 || h < 32 || !util_is_power_of_two_nonzero(w) || !util_is_power_of_two_nonzero(h) ||
       (uint64_t)w * h > 1024 * 1024 || src->stride < w * 4)
      return;
   bool rgbx = !native_blit_rgba8(dst->base.format);
   bool gray = rgbx, opaque = true;
   for (unsigned y = 0; y < h && (gray || opaque); y++) {
      const uint8_t *row = (const uint8_t *)src->bo.map + (size_t)y * src->stride;
      for (unsigned x = 0; x < w; x++, row += 4) {
         gray &= row[0] == row[1] && row[0] == row[2];
         opaque &= rgbx || row[3] == 255;
      }
      if (rgbx && !gray)
         break;
   }
   if (!gray) {
      /* Opaque full-color sample images can use an ordinary native tiled
       * backing without a compression-header lookup. This initial upload
       * has finished all GPU work; retain a single authoritative image. */
      if (!opaque)
         return;
      struct pvr_native_bo tiled = {0};
      if (native_create_resource_bo_locked(screen, &tiled, align(4u * w * h, page_size),
                                           DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS))
         return;
      const struct pipe_box rect = {.width = w, .height = h, .depth = 1};
      native_twiddle_store_32(tiled.map, src->bo.map, src->stride, &rect, MIN2(w, h));
      struct pvr_native_bo previous = dst->bo;
      dst->bo = tiled;
      dst->compression_header = 0;
      dst->twiddled = true;
      dst->stride = 0;
      dst->pristine_clear = dst->pending_clear = false;
      dst->revision = ++screen->resource_revision;
      if (!native_compute_free_buffer(screen, &previous))
         screen->lost = true;
      return;
   }
   if (native_create_resource_bo_locked(screen, &dst->scalar_image, align(w * h, page_size),
                                        DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS))
      return;
   uint8_t *image = dst->scalar_image.map;
   for (unsigned y = 0; y < h; y++) {
      const uint8_t *row = (const uint8_t *)src->bo.map + (size_t)y * src->stride;
      for (unsigned x = 0; x < w; x++)
         image[native_twiddled_index(x, y, MIN2(w, h))] = row[4 * x];
   }
   dst->scalar_revision = dst->revision;
}

static bool native_copy_color(struct pipe_context *base, struct pipe_resource *dst, struct pipe_resource *src)
{
   if (dst == src || !native_owns_resource(base->screen, dst) || !native_owns_resource(base->screen, src) ||
       dst->width0 != src->width0 || dst->height0 != src->height0)
      return false;

   struct native_resource *source = (struct native_resource *)src;
   struct native_resource *target = (struct native_resource *)dst;
   struct native_screen *screen = (struct native_screen *)base->screen;
   if ((source->scanout_fbc || target->scanout_fbc) && dst->nr_samples <= 1) {
      const struct pipe_box box = {.width = src->width0, .height = src->height0, .depth = 1};
      return native_copy_color_region(screen, target, source, &box);
   }

   struct native_context copy;
   if (!native_color_blit_init(base, &copy, false))
      return false;
   mtx_lock(&screen->mutex);
   bool copied = native_finish_draws_locked(screen) &&
                 native_color_blit_locked(screen, &copy, dst, src, false) &&
                 native_finish_draws_locked(screen);
   if (copied)
      native_cache_scalar_upload(screen, target, source);
   screen->lost = !copied;
   mtx_unlock(&screen->mutex);
   native_color_blit_fini(&copy);
   return copied;
}

/* FBCDC textures can become storage images after allocation. Serialize the
 * layout change with queued rendering and keep the resource identity stable.
 */
static bool
native_compute_decompress(struct pipe_context *base, struct native_resource *image)
{
   struct native_screen *screen = (struct native_screen *)base->screen;
   mtx_lock(&screen->mutex);
#ifdef HAVE_POWERVR
   if (image->legacy_linear_scanout && image->scanout_fbc) {
      bool ok = native_finish_draws_locked(screen) && native_make_export_linear_locked(screen, image);
      mtx_unlock(&screen->mutex);
      return ok;
   }
#endif
   bool compressed = image->compression_header != 0;
   mtx_unlock(&screen->mutex);
   if (!compressed)
      return true;
   if (image->scanout_fbc)
      return false;

   const struct pipe_resource tmpl = {
      .target = PIPE_TEXTURE_2D, .format = image->base.format,
      .width0 = image->base.width0, .height0 = image->base.height0, .depth0 = 1, .array_size = 1,
      .last_level = image->base.last_level,
      .bind = PIPE_BIND_SHADER_IMAGE | PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW,
   };
   struct pipe_resource *storage = native_resource_create(base->screen, &tmpl);
   if (!storage)
      return false;
   struct native_context copy;
   bool ok = native_color_blit_init(base, &copy, false);
   if (ok) {
      mtx_lock(&screen->mutex);
      if (image->compression_header) {
         ok = native_finish_draws_locked(screen) && native_materialize_clear(screen, image);
         if (!image->base.last_level && ok)
            ok = native_color_blit_locked(screen, &copy, storage, &image->base, false);
         else if (ok) {
            for (unsigned level = 0; ok && level <= image->base.last_level; level++) {
               struct native_resource src = native_mip_color_view(image, level);
               struct native_resource dst = native_mip_color_view((struct native_resource *)storage, level);
               ok = native_color_blit_locked(screen, &copy, &dst.base, &src.base, false);
            }
            copy.color[0] = NULL;
            copy.fragment_samplers = (struct native_sampler_bindings){0};
         }
         ok = native_finish_draws_locked(screen) && ok;
         if (ok) {
            struct native_resource *plain = (struct native_resource *)storage;
            struct pvr_native_bo previous = image->bo;
            image->bo = plain->bo;
            plain->bo = previous;
            plain->compression_header = image->compression_header;
            image->compression_header = 0;
            image->pending_clear = image->pristine_clear = false;
            image->revision = ++screen->resource_revision;
         }
      }
      mtx_unlock(&screen->mutex);
      native_color_blit_fini(&copy);
   }
   pipe_resource_reference(&storage, NULL);
   return ok;
}

static struct native_resource native_mip_color_view(struct native_resource *res, unsigned level)
{
   struct native_resource view = *res;
   view.base.width0 = u_minify(res->base.width0, level);
   view.base.height0 = u_minify(res->base.height0, level);
   view.base.last_level = 0;
   view.opaque_alpha_revision = 0;
   view.opaque_alpha_levels = 0;
   view.bo.address += native_image_offset(res, level, 0);
   if (res->base.last_level && MIN2(view.base.width0, view.base.height0) < 8) {
      view.bo.address += view.compression_header;
      view.compression_header = 0;
   }
   view.pending_clear = view.pristine_clear = false;
   return view;
}

struct native_mip_transfer_data {
   _Alignas(16) struct pvr_native_pixel_program pixel;
   _Alignas(16) uint32_t shared[PVR_NATIVE_TEXTURE_STATE_DWORDS + 4];
   _Alignas(16) uint32_t eot[PVR_NATIVE_CLEAR_PDS_WORDS];
};

static int native_transfer_mips_locked(struct native_screen *screen, struct native_resource *res,
                                       unsigned first, unsigned last, unsigned fixed_from)
{
   static_assert(mip_data_offset + max_mip_transfers * sizeof(struct native_mip_transfer_data) <= page_size,
                 "Mipmap transfer data must fit in the transfer PDS page");
   if (pvr_get_packed_bvnc(&screen->info) != PVR_BVNC_PACK(36, 56, 104, 183) ||
       first >= last || last - first > max_mip_transfers)
      return -ENOTSUP;

   bool async = fixed_from < last;
   const unsigned shader_offset[] = {program_offset + mip_shader_offset, mip_program_offset};
   const uint64_t cpu_map = DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS;
   if (async && screen->fixed_mip_unavailable)
      return -ENOTSUP;
   for (unsigned mode = 0; mode <= (unsigned)async; mode++) {
      if (screen->mip_shader_ready[mode])
         continue;
      pco_shader *shader = pvr_native_compile_color_scale(screen->compiler, mode);
      unsigned bytes = pco_shader_binary_size(shader);
      /* Priority-specific context programs start at 0x10000. A generated
       * fragment program need not fit beside the fast clear on its page. */
      unsigned limit = mode ? 0x10000 - mip_program_offset : page_size - mip_shader_offset;
      if (!bytes || bytes > limit || pco_shader_data(shader)->common.spilled_temps ||
          pco_shader_data(shader)->common.scratch) {
         ralloc_free(shader);
         if (mode)
            screen->fixed_mip_unavailable = true;
         return -ENOTSUP;
      }
      void *dst = (uint8_t *)screen->usc.map + mip_shader_offset;
      if (mode) {
         const struct drm_pvr_heap *heap = &screen->heaps[DRM_PVR_HEAP_USC_CODE];
         size_t size = align(bytes, page_size);
         if (heap->size < mip_program_offset + size ||
             pvr_native_bo_create(screen->fd, screen->vm, heap->base + mip_program_offset,
                                  size, cpu_map, &screen->mip_usc)) {
            ralloc_free(shader);
            return -ENOTSUP;
         }
         dst = screen->mip_usc.map;
      }
      memcpy(dst, pco_shader_binary_data(shader), bytes);
      screen->mip_shader_temps[mode] = pco_shader_data(shader)->common.temps;
      ralloc_free(shader);
      screen->mip_shader_ready[mode] = true;
   }

   unsigned slot = screen->copy_next;
   unsigned descriptor_offset = mip_data_offset, pds_base = program_offset;
   const struct pvr_native_bo *descriptor_bo = &screen->pds;
   if (async) {
      if (!native_prepare_copy_program(screen))
         return -ENOTSUP;
      if (!screen->mip_pds.handle) {
         const struct drm_pvr_heap *heap = &screen->heaps[DRM_PVR_HEAP_PDS_CODE_DATA];
         const size_t size = ARRAY_SIZE(screen->copy_slots) * page_size;
         static_assert(mip_program_offset + ARRAY_SIZE(screen->copy_slots) * page_size <= 0x10000,
                       "Mipmap descriptors must precede context programs");
         if (heap->size < mip_program_offset + size ||
             pvr_native_bo_create(screen->fd, screen->vm, heap->base + mip_program_offset,
                                  size, cpu_map, &screen->mip_pds))
            return -ENOTSUP;
      }
      if (!native_wait_copy_slot(screen, slot))
         return -EIO;
      pds_base = mip_program_offset;
      descriptor_offset = slot * page_size;
      descriptor_bo = &screen->mip_pds;
   }
   struct native_mip_transfer_data *data = (void *)((uint8_t *)descriptor_bo->map + descriptor_offset);
   if (!native_submit_draws_locked(screen) || !native_materialize_clear(screen, res))
      return -EIO;
   /* Outside the union of both draw bounds, successive full clears leave
    * identical texels throughout the previous chain. Restrict the transfer
    * only while the entire recorded generation and filtering rules match. */
   bool bounded = async && !first && native_tracks_uploaded_alpha(res) &&
      res->mip_base_revision == res->revision && res->mip_chain_revision == res->revision &&
      res->mip_chain_last >= last && res->mip_chain_fixed_from == fixed_from &&
      res->mip_chain_clear == res->clear_color[0];
   struct pipe_scissor_state box = native_damage_union(res->mip_base_box,res->mip_chain_box);
   _Alignas(8) uint32_t streams[max_mip_transfers][PVR_NATIVE_TRANSFER_WORDS];
   struct drm_pvr_sync_op sync[2];
   struct drm_pvr_job jobs[max_mip_transfers];
   unsigned count = last - first;
   bool bgra = res->base.format == PIPE_FORMAT_B8G8R8A8_UNORM;
   for (unsigned i = 0; i < count; i++) {
      struct native_resource src = native_mip_color_view(res, first + i);
      bool fixed = first + i >= fixed_from;
      struct native_resource dst = native_mip_color_view(res, first + i + 1);
      unsigned x = 0, y = 0, w = dst.base.width0, h = dst.base.height0;
      if (bounded) {
         /* Expand for both bilinear taps and conservatively round outward. */
         unsigned sw = src.base.width0, sh = src.base.height0;
         x = box.minx > 2 ? (box.minx - 2) * w / sw : 0;
         y = box.miny > 2 ? (box.miny - 2) * h / sh : 0;
         unsigned end_x = MIN2(w,DIV_ROUND_UP((box.maxx + 2) * w,sw) + 1);
         unsigned end_y = MIN2(h,DIV_ROUND_UP((box.maxy + 2) * h,sh) + 1);
         box = (struct pipe_scissor_state){x,y,end_x,end_y};
         /* The PBE replaces a complete compressed block. Regenerate the
          * unchanged neighbors at its edges using their actual samples. */
         if (dst.compression_header) {
            x &= ~7u;
            y &= ~7u;
            end_x = MIN2(w, ALIGN_POT(end_x, 8));
            end_y = MIN2(h, ALIGN_POT(end_y, 8));
         }
         w = end_x - x;
         h = end_y - y;
      }
      struct pvr_native_color_surface surface = native_color_surface(&dst, (struct native_color_slice){0});
      unsigned offset = descriptor_offset + i * sizeof(*data);
      unsigned pds = pds_base + offset;
      uint64_t shared = descriptor_bo->address + offset + offsetof(struct native_mip_transfer_data, shared);
      const struct pvr_native_texture_info texture = {
         .address = native_image_address(&src), .format = src.base.format, .fbc = native_fbc_layout(&src),
         .width = src.base.width0, .height = src.base.height0,
         .levels = 1, .swizzle = {bgra ? 2 : 0, 1, bgra ? 0 : 2, 3},
         .twiddled = true, .wrap_s = 2, .wrap_t = 2, .min_linear = !fixed,
         .mag_linear = !fixed, .unnormalized = true,
      };
      uint32_t *stream = streams[i];
      if (!pvr_native_encode_texture(data[i].shared, &texture) ||
          !pvr_native_encode_pixel_program(&data[i].pixel, shader_offset[fixed],
                                          screen->mip_shader_temps[fixed], shared,
                                          PVR_NATIVE_TEXTURE_STATE_DWORDS + (fixed ? 4 : 2)) ||
          !pvr_native_encode_clear(stream, data[i].eot, &surface, NULL, x, y, w, h,
                                   pds + offsetof(struct native_mip_transfer_data, eot),
                                   program_offset, program_offset))
         return -ENOTSUP;
      if (fixed) {
         data[i].shared[8] = src.base.width0;
         data[i].shared[9] = src.base.height0;
         data[i].shared[10] = dst.base.width0;
         data[i].shared[11] = dst.base.height0;
      } else {
         data[i].shared[8] = fui((float)src.base.width0 / dst.base.width0);
         data[i].shared[9] = fui((float)src.base.height0 / dst.base.height0);
      }
      stream[2] = pds;
      stream[3] = pds + offsetof(struct pvr_native_pixel_program, uniform_code);
      stream[5] = pds + offsetof(struct pvr_native_pixel_program, uniform_data);
      stream[6] = 0x10001; /* One texture state and one PDS temporary unit. */
      stream[7] = 0x800000; /* One USC shared unit. */
      stream[28] = 0x200; /* Enable the background shader. */

      jobs[i] = (struct drm_pvr_job){
         .type = DRM_PVR_JOB_TYPE_TRANSFER_FRAG, .context_handle = screen->transfer,
         .flags = DRM_PVR_SUBMIT_JOB_TRANSFER_CMD_SINGLE_CORE, .cmd_stream_len = sizeof(streams[i]),
         .cmd_stream = (uintptr_t)stream, .sync_ops = DRM_PVR_OBJ_ARRAY(0, sync),
      };
   }

   /* Firmware synchronizes transfer kicks on a single context in submission
    * order. Only the first mip needs the preceding render, and the last mip
    * completes all writes before the CPU reads the mapped tail.
    */
   uint32_t dependency = native_render_tail_sync(screen);
   uint32_t completion = async ? screen->copy_slots[slot].sync : screen->sync;
   sync[1] = (struct drm_pvr_sync_op){.handle = completion, .flags = DRM_PVR_SYNC_OP_FLAG_SIGNAL};
   jobs[count - 1].sync_ops = (struct drm_pvr_obj_array)DRM_PVR_OBJ_ARRAY(1, &sync[1]);
   if (dependency) {
      sync[0] = (struct drm_pvr_sync_op){.handle = dependency, .flags = DRM_PVR_SYNC_OP_FLAG_WAIT};
      jobs[0].sync_ops = (struct drm_pvr_obj_array)DRM_PVR_OBJ_ARRAY(count == 1 ? 2 : 1, sync);
   }
   struct timespec now;
   if (clock_gettime(CLOCK_MONOTONIC, &now))
      return -errno;
   struct drm_pvr_ioctl_submit_jobs_args submit = {.jobs = DRM_PVR_OBJ_ARRAY(count, jobs)};
   atomic_thread_fence(memory_order_release);
   int ret = pvr_native_ioctl(screen->fd, DRM_IOCTL_PVR_SUBMIT_JOBS, &submit);
   if (ret)
      return ret;
   if (async) {
      res->gpu_accessed = true;
      screen->copy_slots[slot].private_mip_after_render =
         dependency && !screen->copy_is_tail && !screen->timestamp_tail &&
         !screen->order_next_render_after_tail;
      native_clear_timestamp_tail(screen);
      screen->copy_slots[slot].pending = true;
      screen->copy_next = (slot + 1) % ARRAY_SIZE(screen->copy_slots);
      screen->copy_is_tail = true;
      return 0;
   }
   struct drm_syncobj_wait wait = {
      .handles = (uintptr_t)&screen->sync, .count_handles = 1,
      .timeout_nsec = ((int64_t)now.tv_sec + 2) * 1000000000 + now.tv_nsec,
   };
   ret = pvr_native_ioctl(screen->fd, DRM_IOCTL_SYNCOBJ_WAIT, &wait);
   atomic_thread_fence(memory_order_acquire);
   /* The transfer chain's last fence also retires the preceding work. */
   if (!ret)
      native_retire_render_tail(screen);
   return ret;
}

static bool native_blit_mipmap(struct pipe_context *base, struct native_resource *res,
                              unsigned first_level, unsigned last_level)
{
   struct native_context *ctx = (struct native_context *)base;
   struct native_screen *screen = (struct native_screen *)base->screen;
   mtx_lock(&screen->mutex);
   int transfer = native_transfer_mips_locked(screen, res, first_level, last_level, last_level);
   if (transfer != -ENOTSUP) {
      if (transfer)
         screen->lost = true;
      native_record_alpha_mips(screen, res, first_level, last_level, !transfer);
   }
   mtx_unlock(&screen->mutex);
   if (transfer != -ENOTSUP)
      return !transfer;

   if (!ctx->mip_blit) {
      struct native_context *copy = malloc(sizeof(*copy));
      if (!copy)
         return false;
      if (!native_color_blit_init(base, copy, true)) {
         free(copy);
         return false;
      }
      ctx->mip_blit = copy;
   }
   struct native_context *copy = ctx->mip_blit;
   mtx_lock(&screen->mutex);
   bool ok = native_submit_draws_locked(screen) && native_materialize_clear(screen, res);
   for (unsigned level = first_level; ok && level < last_level; level++) {
      struct native_resource src = native_mip_color_view(res, level);
      struct native_resource dst = native_mip_color_view(res, level + 1);
      ok = native_color_blit_locked(screen, copy, &dst.base, &src.base, true);
   }
   copy->color[0] = NULL;
   copy->fragment_samplers = (struct native_sampler_bindings){0};
   native_record_alpha_mips(screen, res, first_level, last_level, ok && !screen->lost);
   mtx_unlock(&screen->mutex);
   return ok && !screen->lost;
}

static bool native_index_range(struct native_screen *screen, const struct pipe_resource *resource, uint64_t offset,
                               const struct pipe_draw_info *info, const struct pipe_draw_start_count_bias *draw,
                               struct native_indexed_draw *indexed)
{
   const struct native_resource *buffer = (const struct native_resource *)resource;
   const unsigned size = info->index_size;
   const bool restart = info->primitive_restart &&
      info->restart_index <= util_prim_restart_index_from_size(size);
   const uint32_t restart_index = restart ? info->restart_index : 0;
   uint64_t bytes = (uint64_t)draw->count * size;
   if (!resource || resource->target != PIPE_BUFFER || offset > resource->width0 ||
       bytes > resource->width0 - offset || !buffer->bo.map)
      return false;

   struct native_index_range *set = NULL, *cached = NULL;
   if (native_stable_buffer(buffer)) {
      const uint32_t key[] = {(uint32_t)buffer->revision, (uint32_t)(buffer->revision >> 32),
                              (uint32_t)offset, draw->count, size, restart, restart_index};
      const unsigned sets = ARRAY_SIZE(screen->index_ranges) / native_index_range_ways;
      set = &screen->index_ranges[_mesa_hash_data(key, sizeof(key)) % sets * native_index_range_ways];
      for (unsigned i = 0; i < native_index_range_ways && !cached; i++) {
         if (set[i].revision == buffer->revision && set[i].offset == offset &&
             set[i].count == draw->count && set[i].size == size &&
             set[i].primitive_restart == restart && set[i].restart_index == restart_index)
            cached = &set[i];
      }
   }
   unsigned min = UINT_MAX, max = 0;
   if (cached) {
      min = cached->min;
      max = cached->max;
   } else {
      const uint8_t *data = (const uint8_t *)buffer->bo.map + offset;
      for (unsigned i = 0; i < draw->count; i++, data += size) {
         unsigned index;
         if (size == 1) {
            index = *data;
         } else if (size == 2) {
            uint16_t value;
            memcpy(&value, data, sizeof(value));
            index = value;
         } else {
            memcpy(&index, data, sizeof(index));
         }
         if (restart && index == restart_index)
            continue;
         min = MIN2(min, index);
         max = MAX2(max, index);
      }
      if (set) {
         /* Replace the oldest entry. */
         memmove(set + 1, set, (native_index_range_ways - 1) * sizeof(*set));
         set[0] = (struct native_index_range){
            .revision = buffer->revision, .offset = offset, .count = draw->count,
            .size = size, .min = min, .max = max, .restart_index = restart_index,
            .primitive_restart = restart,
         };
      }
   }
   if (min > max) {
      /* An index buffer containing only restart tokens has no vertices. */
      indexed->vertex_count = 0;
      return true;
   }
   const uint32_t bias = draw->index_bias;
   uint32_t first = min + bias, last = max + bias;
   if (first > last) {
      /* Base vertex arithmetic uses uint32_t. A range crossing the wrap
       * point has to be measured after adding the bias to each index.
       */
      const uint8_t *data = (const uint8_t *)buffer->bo.map + offset;
      first = UINT_MAX;
      last = 0;
      for (unsigned i = 0; i < draw->count; i++, data += size) {
         uint32_t index = 0;
         memcpy(&index, data, size);
         if (restart && index == restart_index)
            continue;
         index += bias;
         first = MIN2(first, index);
         last = MAX2(last, index);
      }
   }
   if (last == UINT_MAX)
      return false;
   *indexed = (struct native_indexed_draw){
      .address = buffer->bo.address + offset,
      .private_buffer = native_private_buffer(buffer),
      .size = size, .bias = draw->index_bias,
      .primitive_restart = restart, .restart_index = restart_index,
      .vertex_count = last + 1,
      .min_index = first - bias,
   };
   return true;
}

#ifdef HAVE_POWERVR
struct native_unfilled_run {
   enum pvr_native_topology topology;
   unsigned start, count;
   bool back_face, offset_depth;
};

struct native_unfilled_stage {
   struct draw_stage base;
   struct util_dynarray vertices, runs;
   unsigned slots[PVR_NATIVE_VERTEX_STREAMS];
   unsigned attrs;
   const struct pipe_viewport_state *viewport;
   float smooth_half_width;
   bool polygon, front_ccw, flatshade_first, offset_point, offset_line, line_stipple, failed;
};

static void native_window_to_clip(const struct pipe_viewport_state *viewport,
                                  const float window[4], float clip[4])
{
   clip[3] = 1.0f / window[3];
   for (unsigned axis = 0; axis < 3; axis++) {
      if (viewport->scale[axis] != 0)
         clip[axis] = (window[axis] - viewport->translate[axis]) * clip[3] /
                      viewport->scale[axis];
   }
}

static void native_unfilled_emit(struct draw_stage *base, struct prim_header *prim,
                                 enum pvr_native_topology topology, unsigned count)
{
   struct native_unfilled_stage *stage = (struct native_unfilled_stage *)base;
   if (stage->failed)
      return;
   unsigned stride = stage->attrs * 4 * sizeof(float);
   unsigned start = stage->vertices.size / stride;
   float (*out)[4] = util_dynarray_grow_bytes(&stage->vertices, count, stride);
   bool back_face = stage->polygon && !(stage->front_ccw ? prim->det < 0 : prim->det > 0);
   struct native_unfilled_run *run = stage->runs.size ?
      util_dynarray_top_ptr(&stage->runs, struct native_unfilled_run) : NULL;
   if (!run || run->topology != topology || run->back_face != back_face) {
      run = util_dynarray_grow(&stage->runs, struct native_unfilled_run, 1);
      if (run) {
         *run = (struct native_unfilled_run){
            .topology = topology, .start = start, .back_face = back_face,
            .offset_depth = topology == PVR_NATIVE_POINT_LIST ? stage->offset_point :
                            topology == PVR_NATIVE_LINE_LIST && stage->offset_line,
         };
      }
   }
   if (!out || !run) {
      stage->failed = true;
      return;
   }
   run->count += count;
   for (unsigned i = 0; i < count; i++) {
      const struct vertex_header *vertex = prim->v[i];
      memcpy(out[0], vertex->clip_pos, sizeof(out[0]));
      if (stage->line_stipple && topology == PVR_NATIVE_LINE_LIST) {
         /* Draw's stipple stage interpolates segment endpoints after the
          * viewport transform. Recover clip coordinates for the GPU draw.
          */
         native_window_to_clip(stage->viewport, vertex->data[stage->slots[0]], out[0]);
      }
      if (run->offset_depth) {
         /* Draw already clipped this primitive and applied the bias in window
          * coordinates. Submit Z with an identity depth viewport so bias may
          * move it outside the original depth range without re-clipping it.
          */
         out[0][2] = vertex->data[stage->slots[0]][2] * out[0][3];
      }
      for (unsigned attr = 1; attr < stage->attrs; attr++)
         memcpy(out[attr], vertex->data[stage->slots[attr]], sizeof(out[attr]));
      out += stage->attrs;
   }
}

static void native_unfilled_point(struct draw_stage *stage, struct prim_header *prim)
{
   native_unfilled_emit(stage, prim, PVR_NATIVE_POINT_LIST, 1);
}

static void native_smooth_line(struct native_unfilled_stage *stage, struct prim_header *prim)
{
   if (stage->failed)
      return;
   const float *from = prim->v[0]->data[stage->slots[0]];
   const float *to = prim->v[1]->data[stage->slots[0]];
   const float length = hypotf(to[0] - from[0], to[1] - from[1]);
   if (!(length > 0.0f) || !isfinite(length))
      return;
   const float dx = (to[0] - from[0]) / length;
   const float dy = (to[1] - from[1]) / length;
   const float width = stage->smooth_half_width;
   const float half_length = length * 0.5f + 0.5f;

   /* An AA line is a quad extended half a pixel past each endpoint.
    * Gallium's fragment lowering consumes its signed edge distances.
    */
   /* Both triangles use the original line's provoking endpoint. */
   const unsigned first[] = {1, 0, 2, 1, 2, 3};
   const unsigned last[] = {1, 0, 2, 3, 1, 2};
   const unsigned *order = stage->flatshade_first ? first : last;
   const unsigned vertices = ARRAY_SIZE(first);
   const unsigned stride = stage->attrs * 4 * sizeof(float);
   struct native_unfilled_run *run = stage->runs.size ?
      util_dynarray_top_ptr(&stage->runs, struct native_unfilled_run) : NULL;
   if (!run) {
      run = util_dynarray_grow(&stage->runs, struct native_unfilled_run, 1);
      if (run)
         *run = (struct native_unfilled_run){.topology = PVR_NATIVE_TRI_LIST};
   }
   float (*out)[4] = util_dynarray_grow_bytes(&stage->vertices, vertices, stride);
   if (!run || !out) {
      stage->failed = true;
      return;
   }
   run->count += vertices;
   for (unsigned i = 0; i < vertices; i++) {
      const unsigned corner = order[i];
      const struct vertex_header *vertex = prim->v[corner / 2];
      float window[4];
      memcpy(window, vertex->data[stage->slots[0]], sizeof(window));
      const float end = corner >= 2 ? 1.0f : -1.0f;
      const float side = corner & 1 ? 1.0f : -1.0f;
      window[0] += end * 0.5f * dx + side * width * dy;
      window[1] += end * 0.5f * dy - side * width * dx;
      memcpy(out[0], vertex->clip_pos, sizeof(out[0]));
      native_window_to_clip(stage->viewport, window, out[0]);
      for (unsigned attr = 1; attr + 1 < stage->attrs; attr++)
         memcpy(out[attr], vertex->data[stage->slots[attr]], sizeof(out[attr]));
      const float edge[4] = {side * width, width, end * half_length, half_length};
      memcpy(out[stage->attrs - 1], edge, sizeof(edge));
      out += stage->attrs;
   }
}

static void native_unfilled_line(struct draw_stage *stage, struct prim_header *prim)
{
   struct native_unfilled_stage *raster = (struct native_unfilled_stage *)stage;
   if (raster->smooth_half_width)
      native_smooth_line(raster, prim);
   else
      native_unfilled_emit(stage, prim, PVR_NATIVE_LINE_LIST, 2);
}

static void native_unfilled_triangle(struct draw_stage *stage, struct prim_header *prim)
{
   native_unfilled_emit(stage, prim, PVR_NATIVE_TRI_LIST, 3);
}

static void native_unfilled_flush(struct draw_stage *stage, unsigned flags) {}
static void native_unfilled_noop(struct draw_stage *stage) {}

static nir_shader *native_unfilled_passthrough(struct native_unfilled_stage *stage,
                                               const nir_shader *vs, nir_variable *line_coverage)
{
   const uint64_t varyings = VARYING_BIT_POS | VARYING_BIT_PSIZ | VARYING_BITS_COLOR |
                             VARYING_BIT_FOGC | VARYING_BITS_TEX_ANY |
                             BITFIELD64_RANGE(VARYING_SLOT_VAR0, MAX_VARYING);
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, pco_nir_options(),
                                                    "PowerVR unfilled vertex");
   u_foreach_bit64(slot, vs->info.outputs_written & varyings) {
      if (line_coverage && slot == line_coverage->data.location)
         continue;
      unsigned name, index;
      tgsi_get_gl_varying_semantic(slot, true, &name, &index);
      int draw_slot = draw_find_shader_output(stage->base.draw, name, index);
      if (draw_slot < 0 || stage->attrs >= PVR_NATIVE_VERTEX_STREAMS) {
         ralloc_free(b.shader);
         return NULL;
      }
      unsigned attr = stage->attrs++;
      stage->slots[attr] = draw_slot;
      const glsl_type *type = slot == VARYING_SLOT_PSIZ ? glsl_float_type() : glsl_vec4_type();
      nir_variable *input = nir_create_variable_with_location(b.shader, nir_var_shader_in,
         VERT_ATTRIB_GENERIC0 + attr, type);
      nir_variable *output = nir_create_variable_with_location(b.shader, nir_var_shader_out,
         slot, type);
      nir_store_var(&b, output, nir_load_var(&b, input), slot == VARYING_SLOT_PSIZ ? 1 : 0xf);
   }
   if (line_coverage) {
      if (stage->attrs >= PVR_NATIVE_VERTEX_STREAMS ||
          line_coverage->data.location >= VARYING_SLOT_VAR0 + MAX_VARYING) {
         ralloc_free(b.shader);
         return NULL;
      }
      line_coverage->data.interpolation = INTERP_MODE_NOPERSPECTIVE;
      nir_variable *input = nir_create_variable_with_location(b.shader, nir_var_shader_in,
         VERT_ATTRIB_GENERIC0 + stage->attrs++, glsl_vec4_type());
      nir_variable *output = nir_create_variable_with_location(b.shader, nir_var_shader_out,
         line_coverage->data.location, glsl_vec4_type());
      output->data.interpolation = INTERP_MODE_NOPERSPECTIVE;
      nir_store_var(&b, output, nir_load_var(&b, input), 0xf);
   }
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

struct native_unfilled_texture {
   struct pipe_transfer *transfer;
   uint8_t *mip_storage;
};

/* Gallivm needs linear rows and a single base address for the whole view.
 * The transfer path already resolves depth and framebuffer compression and
 * untwiddles all faces or slices. Keep a single level mapped directly.
 */
static bool native_unfilled_map_texture(struct pipe_context *ctx, struct draw_context *software,
                                       unsigned slot, struct pipe_sampler_view *view,
                                       struct native_unfilled_texture *mapping)
{
   struct pipe_resource *texture = view->texture;
   const unsigned first = view->u.tex.first_level;
   const unsigned last = view->u.tex.last_level;
   uint32_t row[PIPE_MAX_TEXTURE_LEVELS] = {0};
   uint32_t layer[PIPE_MAX_TEXTURE_LEVELS] = {0};
   uint32_t offset[PIPE_MAX_TEXTURE_LEVELS] = {0};
   size_t size = 0;

   if (first != last) {
      for (unsigned level = first; level <= last; level++) {
         row[level] = util_format_get_stride(texture->format, u_minify(texture->width0, level));
         layer[level] = row[level] * util_format_get_nblocksy(texture->format, u_minify(texture->height0, level));
         uint64_t bytes = (uint64_t)layer[level] * util_num_layers(texture, level);
         if (bytes > UINT32_MAX - size)
            return false;
         offset[level] = size;
         size += bytes;
      }
      mapping->mip_storage = malloc(size);
      if (!mapping->mip_storage)
         return false;
   }

   const void *base = mapping->mip_storage;
   for (unsigned level = first; level <= last; level++) {
      struct pipe_box box = {
         .width = u_minify(texture->width0, level), .height = u_minify(texture->height0, level),
         .depth = util_num_layers(texture, level),
      };
      struct pipe_transfer *transfer;
      const void *data = native_texture_map(ctx, texture, level, PIPE_MAP_READ, &box, &transfer);
      if (!data)
         return false;
      if (first == last) {
         row[level] = transfer->stride;
         layer[level] = transfer->layer_stride;
         mapping->transfer = transfer;
         base = data;
      } else {
         util_copy_box(mapping->mip_storage + offset[level], texture->format,
                       row[level], layer[level], 0, 0, 0, box.width, box.height, box.depth,
                       data, transfer->stride, transfer->layer_stride, 0, 0, 0);
         native_texture_unmap(ctx, transfer);
      }
   }

   unsigned depth = texture->target == PIPE_TEXTURE_CUBE ? texture->array_size : texture->depth0;
   draw_set_mapped_texture(software, MESA_SHADER_VERTEX, slot, texture->width0, texture->height0,
                           depth, first, last, texture->nr_samples, 0, base, row, layer, offset);
   return true;
}

static bool native_unfilled_bind_textures(struct native_context *ctx, struct draw_context *software,
                                         struct native_unfilled_texture mapping[PVR_NATIVE_SAMPLERS])
{
   if (BITSET_IS_EMPTY(ctx->vs->info.textures_used))
      return true;
   if (!software->llvm)
      return false;

   struct native_sampler_bindings *bindings = &ctx->vertex_samplers;
   struct pipe_sampler_state *samplers[PVR_NATIVE_SAMPLERS];
   for (unsigned i = 0; i < PVR_NATIVE_SAMPLERS; i++) {
      samplers[i] = (struct pipe_sampler_state *)bindings->samplers[i];
      if (BITSET_TEST(ctx->vs->info.textures_used, i) && bindings->textures[i] &&
          !native_unfilled_map_texture(&ctx->base, software, i, bindings->textures[i], &mapping[i]))
         return false;
   }
   software->honor_nonseamless_cube_wrap = true;
   draw_set_sampler_views(software, MESA_SHADER_VERTEX, bindings->textures, PVR_NATIVE_SAMPLERS);
   draw_set_samplers(software, MESA_SHADER_VERTEX, samplers, PVR_NATIVE_SAMPLERS);
   return true;
}

static bool native_draw_unfilled(struct native_context *ctx, const struct pipe_draw_info *info,
                                  unsigned drawid, const struct pipe_draw_start_count_bias *draw)
{
   struct native_screen *screen = (struct native_screen *)ctx->base.screen;
   if (!ctx->vs || !ctx->fs || (!ctx->elements && ctx->vs->info.inputs_read) ||
       !ctx->has_viewport)
      return false;

   struct pipe_vertex_buffer vb[PVR_NATIVE_VERTEX_STREAMS] = {{0}};
   struct pipe_vertex_element ve[PVR_NATIVE_VERTEX_STREAMS] = {{0}};
   const struct native_vertex_elements *original_elements = ctx->elements;
   const struct native_vertex_elements *elements = original_elements ? original_elements : &native_empty_elements;
   for (unsigned i = 0; i < elements->count; i++) {
      unsigned buf = elements->attrs[i].buffer;
      if (!ctx->vertices[buf])
         return false;
      vb[buf].buffer_offset = ctx->vertex_offset[buf];
      vb[buf].buffer.resource = ctx->vertices[buf];
      ve[i] = (struct pipe_vertex_element){
         .src_offset = elements->attrs[i].offset, .src_stride = elements->attrs[i].stride,
         .vertex_buffer_index = buf, .src_format = elements->formats[VERT_ATTRIB_GENERIC0 + i],
         .instance_divisor = elements->attrs[i].divisor,
      };
   }
   const void *indices = NULL;
   uint64_t index_bytes = (uint64_t)info->index_size * (draw->start + (uint64_t)draw->count);
   if (info->index_size) {
      if (index_bytes > UINT_MAX)
         return false;
      if (info->has_user_indices) {
         indices = info->index.user;
      } else if (info->index.resource && native_owns_resource(ctx->base.screen, info->index.resource) &&
                 index_bytes <= info->index.resource->width0) {
         indices = ((const struct native_resource *)info->index.resource)->bo.map;
      }
      if (!indices)
         return false;
   }
   struct draw_context *software = draw_create(&ctx->base);
   if (!software)
      return false;
   const struct pipe_rasterizer_state *original_rasterizer = ctx->rasterizer;
   struct pipe_rasterizer_state rasterizer = *original_rasterizer;
   const bool smooth_line = u_reduced_prim(info->mode) == MESA_PRIM_LINES &&
                            rasterizer.line_smooth && !rasterizer.multisample;
   /* The hardware still offsets filled faces in mixed polygon modes. */
   rasterizer.offset_tri = false;
   struct native_unfilled_stage stage = {
      .base = {
         .draw = software, .name = "PowerVR unfilled rasterizer",
         .point = native_unfilled_point, .line = native_unfilled_line, .tri = native_unfilled_triangle,
         .flush = native_unfilled_flush, .reset_stipple_counter = native_unfilled_noop,
         .destroy = native_unfilled_noop,
      },
      .viewport = &ctx->viewport,
      .polygon = u_reduced_prim(info->mode) == MESA_PRIM_TRIANGLES,
      .front_ccw = rasterizer.front_ccw,
      .flatshade_first = rasterizer.flatshade_first,
      .line_stipple = rasterizer.line_stipple_enable,
      .smooth_half_width = smooth_line ? MAX2(1.0f, rasterizer.line_width * 0.5f + 0.5f) : 0.0f,
      .offset_point = rasterizer.offset_point,
      .offset_line = rasterizer.offset_line,
   };
   util_dynarray_init(&stage.vertices, NULL);
   util_dynarray_init(&stage.runs, NULL);
   draw_set_rasterize_stage(software, &stage.base);
   nir_shader *vertex = nir_shader_clone(NULL, ctx->vs);
   pvr_native_lower_explicit_lod_crossover(vertex, ctx->vertex_samplers.lod_crossover);
   struct pipe_shader_state vs_state = {.type = PIPE_SHADER_IR_NIR, .ir.nir = vertex};
   struct pipe_shader_state fs_state = {.type = PIPE_SHADER_IR_NIR, .ir.nir = (nir_shader *)ctx->fs};
   struct draw_vertex_shader *vs = draw_create_vertex_shader(software, &vs_state);
   struct draw_fragment_shader *fs = draw_create_fragment_shader(software, &fs_state);
   nir_shader *passthrough = NULL;
   nir_shader *smooth_fs = NULL;
   nir_variable *line_coverage = NULL;
   struct native_unfilled_texture textures[PVR_NATIVE_SAMPLERS] = {{0}};
   bool ok = vs && fs;
   if (!ok)
      goto done;
   draw_bind_vertex_shader(software, vs);
   draw_bind_fragment_shader(software, fs);
   if (smooth_line) {
      int varying;
      smooth_fs = nir_shader_clone(NULL, ctx->fs);
      nir_lower_aaline_fs(smooth_fs, &varying, NULL, NULL);
      line_coverage = nir_find_variable_with_location(smooth_fs, nir_var_shader_in,
                                                       VARYING_SLOT_VAR0 + varying);
      if (!line_coverage) {
         ok = false;
         goto done;
      }
   }
   passthrough = native_unfilled_passthrough(&stage, ctx->vs, line_coverage);
   if (!passthrough || !stage.attrs) {
      ok = false;
      goto done;
   }
   draw_set_zs_format(software, PIPE_FORMAT_Z24X8_UNORM);
   draw_set_rasterizer_state(software, &rasterizer, NULL);
   draw_set_viewport_states(software, 0, 1, &ctx->viewport);
   draw_wide_line_threshold(software, PVR_LINE_WIDTH_MAX);
   draw_enable_point_sprites(software, false);
   draw_set_vertex_elements(software, elements->count, ve);
   draw_set_vertex_buffers(software, PVR_NATIVE_VERTEX_STREAMS, vb);
   for (unsigned i = 0; i < PVR_NATIVE_VERTEX_STREAMS; i++) {
      const struct native_resource *res = (const struct native_resource *)ctx->vertices[i];
      if (res)
         draw_set_mapped_vertex_buffer(software, i, res->bo.map, res->base.width0);
   }
   draw_set_indexes(software, indices, info->index_size, index_bytes);
   draw_set_constant_buffer_stride(software, sizeof(uint32_t));
   draw_set_mapped_constant_buffer(software, MESA_SHADER_VERTEX, 0,
      native_uniform_data(&ctx->vertex_uniforms), ctx->vertex_uniforms.dwords * sizeof(uint32_t));
   for (unsigned i = 0; i < PVR_NATIVE_UBO_COUNT; i++) {
      const struct native_uniform_buffer *binding = &ctx->vertex_ubos[i];
      const struct native_resource *resource = (const struct native_resource *)binding->buffer;
      if (resource)
         draw_set_mapped_constant_buffer(software, MESA_SHADER_VERTEX, i + 1,
            (const uint8_t *)resource->bo.map + binding->offset, binding->size);
   }
   if (!native_unfilled_bind_textures(ctx, software, textures)) {
      ok = false;
      goto done;
   }
   draw_vbo(software, info, drawid, NULL, draw, 1, 0);
   draw_flush(software);
   if (stage.failed || !stage.vertices.size) {
      ok = !stage.failed;
      goto done;
   }

   struct pipe_resource templ = {
      .target = PIPE_BUFFER, .format = PIPE_FORMAT_R8_UNORM, .bind = PIPE_BIND_VERTEX_BUFFER,
      .width0 = stage.vertices.size, .height0 = 1, .depth0 = 1, .array_size = 1,
   };
   struct pipe_resource *vertices = native_resource_create(ctx->base.screen, &templ);
   if (!vertices) {
      ok = false;
      goto done;
   }
   memcpy(((struct native_resource *)vertices)->bo.map, stage.vertices.data, stage.vertices.size);
   unsigned stride = stage.attrs * 4 * sizeof(float);
   struct native_vertex_elements passthrough_elements = {.count = stage.attrs};
   for (unsigned i = 0; i < stage.attrs; i++) {
      unsigned dwords = nir_find_variable_with_location(passthrough, nir_var_shader_in,
         VERT_ATTRIB_GENERIC0 + i)->type == glsl_float_type() ? 1 : 4;
      passthrough_elements.formats[VERT_ATTRIB_GENERIC0 + i] =
         dwords == 1 ? PIPE_FORMAT_R32_FLOAT : PIPE_FORMAT_R32G32B32A32_FLOAT;
      passthrough_elements.attrs[i].offset = i * 4 * sizeof(float);
      passthrough_elements.attrs[i].stride = stride;
      passthrough_elements.attrs[i].dwords = dwords;
      passthrough_elements.dwords += dwords;
   }
   const nir_shader *original_vs = ctx->vs;
   const nir_shader *original_fs = ctx->fs;
   struct pipe_resource *original_vb = ctx->vertices[0];
   unsigned original_offset = ctx->vertex_offset[0];
   unsigned original_uniforms = ctx->vertex_uniforms.dwords;
   struct pipe_viewport_state original_viewport = ctx->viewport;
   struct pipe_rasterizer_state window_rasterizer = *original_rasterizer;
   window_rasterizer.clip_halfz = true;
   struct pipe_rasterizer_state line_rasterizer = *original_rasterizer;
   line_rasterizer.cull_face = PIPE_FACE_NONE;
   line_rasterizer.offset_tri = false;
   line_rasterizer.poly_stipple_enable = false;
   mtx_lock(&screen->mutex);
   ctx->vs = passthrough;
   ctx->smooth_line = smooth_line;
   if (smooth_line)
      ctx->fs = smooth_fs;
   ctx->vertices[0] = vertices;
   ctx->vertex_offset[0] = 0;
   ctx->elements = &passthrough_elements;
   ctx->vertex_uniforms.dwords = 0;
   util_dynarray_foreach(&stage.runs, struct native_unfilled_run, run) {
      ctx->unfilled_back_face = run->back_face;
      ctx->rasterizer = smooth_line ? &line_rasterizer :
                        run->offset_depth ? &window_rasterizer : original_rasterizer;
      ctx->viewport.scale[2] = run->offset_depth ? 1.0f : original_viewport.scale[2];
      ctx->viewport.translate[2] = run->offset_depth ? 0.0f : original_viewport.translate[2];
      if (!native_draw_targets_locked(screen, ctx,
            &(struct pipe_draw_start_count_bias){.start = run->start, .count = run->count},
            run->topology, NULL, NULL)) {
         ok = false;
         break;
      }
   }
   ctx->viewport = original_viewport;
   ctx->rasterizer = original_rasterizer;
   ctx->unfilled_back_face = false;
   ctx->vertex_uniforms.dwords = original_uniforms;
   ctx->elements = original_elements;
   ctx->vertex_offset[0] = original_offset;
   ctx->vertices[0] = original_vb;
   ctx->vs = original_vs;
   ctx->fs = original_fs;
   ctx->smooth_line = false;
   native_discard_shader_variants(ctx, NULL);
   mtx_unlock(&screen->mutex);
   pipe_resource_reference(&vertices, NULL);

done:
   draw_bind_vertex_shader(software, NULL);
   draw_bind_fragment_shader(software, NULL);
   if (vs)
      draw_delete_vertex_shader(software, vs);
   if (fs)
      draw_delete_fragment_shader(software, fs);
   draw_destroy(software);
   for (unsigned i = 0; i < PVR_NATIVE_SAMPLERS; i++) {
      if (textures[i].transfer)
         native_texture_unmap(&ctx->base, textures[i].transfer);
      free(textures[i].mip_storage);
   }
   ralloc_free(passthrough);
   ralloc_free(smooth_fs);
   util_dynarray_fini(&stage.vertices);
   util_dynarray_fini(&stage.runs);
   return ok;
}
#endif

static uint64_t native_generated_primitives(const struct pipe_draw_info *info,
                                              const struct pipe_draw_start_count_bias *draw,
                                              const struct pipe_resource *index_resource, uint64_t offset)
{
   unsigned size = info->index_size;
   if (!size || !info->primitive_restart || info->restart_index > util_prim_restart_index_from_size(size))
      return u_decomposed_prims_for_vertices(info->mode, draw->count);

   const struct native_resource *buffer = (const struct native_resource *)index_resource;
   const uint8_t *map = (const uint8_t *)buffer->bo.map + offset;
   uint64_t primitives = 0;
   unsigned start = 0;
   for (unsigned i = 0; i < draw->count; i++, map += size) {
      unsigned index = 0;
      memcpy(&index, map, size);
      if (index == info->restart_index) {
         primitives += u_decomposed_prims_for_vertices(info->mode, i - start);
         start = i + 1;
      }
   }
   return primitives + u_decomposed_prims_for_vertices(info->mode, draw->count - start);
}

static void
native_draw_indirect(struct pipe_context *base, const struct pipe_draw_info *info,
                     unsigned drawid, const struct pipe_draw_indirect_info *indirect)
{
   const struct pipe_resource *arguments = indirect->buffer;
   unsigned bytes = (info->index_size ? 5 : 4) * sizeof(uint32_t);
   struct pipe_draw_indirect_info command = *indirect;
   if (!command.draw_count || !native_owns_resource(base->screen, arguments) ||
       arguments->target != PIPE_BUFFER || (command.offset & 3) ||
       command.offset > arguments->width0)
      return;
   if (!command.stride)
      command.stride = bytes;
   uint64_t span = (uint64_t)(command.draw_count - 1) * command.stride + bytes;
   if (command.stride < bytes || (command.stride & 3) || span > arguments->width0 - command.offset)
      return;

   if (command.indirect_draw_count) {
      struct pipe_resource *count = command.indirect_draw_count;
      unsigned offset = command.indirect_draw_count_offset;
      if (!native_owns_resource(base->screen, count) || count->target != PIPE_BUFFER ||
          (offset & 3) || offset > count->width0 || sizeof(uint32_t) > count->width0 - offset)
         return;
      struct pipe_transfer *mapping;
      const uint32_t *value = pipe_buffer_map_range(base, count, offset, sizeof(*value), PIPE_MAP_READ, &mapping);
      if (!value)
         return;
      command.draw_count = MIN2(*value, command.draw_count);
      pipe_buffer_unmap(base, mapping);
      command.indirect_draw_count = NULL;
   }

   unsigned draws = 0;
   struct u_indirect_params *params = util_draw_indirect_read(base, info, &command, &draws);
   if (!params)
      return;
   for (unsigned i = 0; i < draws; i++)
      base->draw_vbo(base, &params[i].info, drawid + i, NULL, &params[i].draw, 1);
   free(params);
}

/* Bound the intermediate buffers by the GL tessellation level limit. */
enum { native_max_tess_indices = 64 * 64 * 6 };

static struct pipe_resource *
native_tess_buffer(struct pipe_context *base, unsigned bind, uint64_t bytes)
{
   if (!bytes || bytes > INT_MAX)
      return NULL;
   return pipe_buffer_create(base->screen, bind, PIPE_USAGE_DEFAULT, bytes);
}

static struct native_uniform_buffer
native_tess_binding(struct pipe_resource *buffer)
{
   return (struct native_uniform_buffer){ .buffer = buffer, .size = buffer->width0 };
}

static void
native_free_tess_stage(struct native_tess_stage_entry *entry)
{
   ralloc_free(entry->compute.shader);
   ralloc_free(entry->nir);
   blob_finish(&entry->key);
   memset(entry, 0, sizeof(*entry));
}

static struct native_tess_stage_entry *
native_intern_tess_stage(struct native_context *ctx, enum native_tess_stage stage, nir_shader *nir)
{
   if (!nir)
      return NULL;

   struct blob key;
   blob_init(&key);
   nir_serialize(&key, nir, true);
   if (key.out_of_memory) {
      blob_finish(&key);
      ralloc_free(nir);
      return NULL;
   }

   const unsigned capacity = ARRAY_SIZE(ctx->tess_stages[stage]);
   for (unsigned i = 0; i < capacity; ++i) {
      struct native_tess_stage_entry *entry = &ctx->tess_stages[stage][i];
      if (entry->nir && entry->key.size == key.size &&
          !memcmp(entry->key.data, key.data, key.size)) {
         blob_finish(&key);
         ralloc_free(nir);
         return entry;
      }
   }

   struct native_tess_stage_entry *entry = &ctx->tess_stages[stage][ctx->tess_next[stage]];
   ctx->tess_next[stage] = (ctx->tess_next[stage] + 1) % capacity;
   if (entry->nir) {
      native_discard_shader_variants(ctx, entry->nir);
      native_free_tess_stage(entry);
   }
   entry->nir = nir;
   entry->key = key;
   if (stage == native_tess_tes) {
      /* writes_memory also includes linked transform feedback outputs, which
       * only affect memory while a target is active. Track other effects. */
      nir_foreach_function_impl(impl, nir) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (nir_intrinsic_writes_external_memory(intr) ||
                   (nir_intrinsic_has_access(intr) && (nir_intrinsic_access(intr) & ACCESS_VOLATILE)))
                  entry->has_memory_effects = true;
            }
         }
      }
   }
   return entry;
}

static bool
native_tess_control_locked(struct native_screen *screen, struct native_context *ctx,
                           struct native_tess_stage_entry *entry, unsigned patches, unsigned instances, struct pipe_resource *vertices,
                           struct pipe_resource *data,
                           const struct native_uniform_buffer *indices)
{
   struct native_compute_state *cs = &entry->compute;
   if (!cs->shader)
      cs->shader = pvr_native_compile_compute(screen->compiler, entry->nir, &cs->resources,
                                              screen->compute_local_mem_dwords);
   pco_shader *shader = cs->shader;
   if (!shader)
      return false;
   const pco_data *compiled = pco_shader_data(shader);
   const unsigned grid[] = { patches, instances, 1 };
   struct native_uniform_buffer buffers[PVR_NATIVE_SSBO_COUNT] = {
      [PVR_NATIVE_TESS_INPUT_INDEX] = *indices,
      [PVR_NATIVE_TESS_VERTEX] = native_tess_binding(vertices),
      [PVR_NATIVE_TESS_DATA] = native_tess_binding(data),
   };
   memcpy(buffers, ctx->tcs_ssbos, sizeof(ctx->tcs_ssbos));
   struct compute_commands *cmd = screen->compute_commands.map;
   memset(cmd->descriptors, 0, sizeof(cmd->descriptors));
   native_compute_write_buffers(cmd->descriptors, cs->resources.ubo, ctx->tcs_ubos,
                                ARRAY_SIZE(ctx->tcs_ubos));
   native_compute_write_buffers(cmd->descriptors, cs->resources.ssbo, buffers, ARRAY_SIZE(buffers));
   bool ok = !compiled->cs.zero_shmem && !compiled->cs.global_shmem_bytes &&
      native_compute_write_textures(screen, ctx, &ctx->tcs_samplers, &cs->resources, cmd->descriptors) &&
      native_finish_draws_locked(screen) &&
      native_compute_prepare_private(screen, &compiled->common, cmd->descriptors) &&
      native_compute_upload(screen, pco_shader_binary_data(shader), pco_shader_binary_size(shader), NULL) &&
      native_compute_execute(screen, ctx->priority, compiled, grid, 0, 0, 0);
   if (ok) {
      for (unsigned i = 0; i < ARRAY_SIZE(ctx->tcs_ssbos); ++i) {
         struct native_resource *res = (struct native_resource *)ctx->tcs_ssbos[i].buffer;
         if (res && cs->resources.ssbo[i] != UINT32_MAX)
            res->revision = ++screen->resource_revision;
      }
   }
   return ok;
}

static enum poly_tess_partitioning
native_tess_spacing(unsigned spacing)
{
   switch (spacing) {
   case TESS_SPACING_FRACTIONAL_EVEN: return POLY_TESS_PARTITIONING_FRACTIONAL_EVEN;
   case TESS_SPACING_FRACTIONAL_ODD: return POLY_TESS_PARTITIONING_FRACTIONAL_ODD;
   default: return POLY_TESS_PARTITIONING_INTEGER;
   }
}

static unsigned
native_tess_program(enum tess_primitive_mode domain, enum poly_tess_mode mode)
{
   switch (domain) {
   case TESS_PRIMITIVE_ISOLINES: return CS_TESS_ISOLINE_COMMON(mode);
   case TESS_PRIMITIVE_TRIANGLES: return CS_TESS_TRI_COMMON(mode);
   case TESS_PRIMITIVE_QUADS: return CS_TESS_QUAD_COMMON(mode);
   default: return PCO_USCLIB_NUM_PROGRAMS;
   }
}

static bool
native_draw_patches(struct native_context *ctx, const struct pipe_draw_info *info,
                     const struct pipe_draw_start_count_bias *draw)
{
   struct pipe_context *base = &ctx->base;
   struct native_screen *screen = (struct native_screen *)base->screen;
   if (!ctx->vs || !ctx->tcs || !ctx->tes || !ctx->fs ||
       !ctx->patch_vertices || ctx->patch_vertices > PVR_NATIVE_TESS_MAX_PATCH_VERTICES ||
       (info->index_size && info->primitive_restart) ||
       ctx->vs->info.num_ssbos ||
       ctx->tcs->info.num_images || ctx->tes->info.num_images)
      return native_draw_failure("unsupported tessellation state");
   const unsigned out_vertices = ctx->tcs->info.tess.tcs_vertices_out;
   const unsigned patches_per_instance = draw->count / ctx->patch_vertices;
   const unsigned instances = info->instance_count;
   if (!patches_per_instance)
      return true;
   if (!out_vertices || out_vertices > PVR_NATIVE_TESS_MAX_PATCH_VERTICES ||
       (uint64_t)patches_per_instance * instances > UINT_MAX / POLY_TES_PATCH_ID_STRIDE ||
       (uint64_t)patches_per_instance * instances > UINT_MAX / native_max_tess_indices ||
       draw->count > UINT_MAX - draw->start)
      return false;

   const unsigned patches = patches_per_instance * instances;
   const bool instanced = instances > 1;
   const enum tess_primitive_mode domain = ctx->tes->info.tess._primitive_mode;
   unsigned count_program = native_tess_program(domain, POLY_TESS_MODE_COUNT);
   unsigned emit_program = native_tess_program(domain, POLY_TESS_MODE_WITH_COUNTS);
   if (count_program == PCO_USCLIB_NUM_PROGRAMS)
      return false;
   const bool points = ctx->tes->info.tess.point_mode;
   const enum pvr_native_topology topology = points ? PVR_NATIVE_POINT_LIST :
      domain == TESS_PRIMITIVE_ISOLINES ? PVR_NATIVE_LINE_LIST : PVR_NATIVE_TRI_LIST;
   const unsigned patch_words = PVR_NATIVE_TESS_PATCH_WORDS + out_vertices * PVR_NATIVE_TESS_VERTEX_WORDS;
   struct pipe_draw_start_count_bias input = { .start = draw->start,
      .count = patches_per_instance * ctx->patch_vertices, .index_bias = draw->index_bias };
   unsigned first_vertex = draw->start;
   unsigned capture_vertices = input.count;
   unsigned index_offset = 0;
   struct native_indexed_draw input_index = {0};
   struct native_uniform_buffer input_indices = {0};
   struct pipe_resource *index_upload = NULL;
   if (info->index_size) {
      unsigned size = info->index_size;
      uint64_t bytes = (uint64_t)input.count * size;
      uint64_t offset = (uint64_t)input.start * size;
      if ((size != 1 && size != 2 && size != 4) || bytes > INT_MAX - 4)
         return false;

      struct pipe_resource *resource = info->has_user_indices ? NULL : info->index.resource;
#ifdef HAVE_POWERVR
      if (info->has_user_indices && info->index.user) {
         unsigned uploaded_offset = 0;
         u_upload_data_ref(base->stream_uploader, 0, bytes, 4,
                           (const uint8_t *)info->index.user + offset, &uploaded_offset, &index_upload);
         u_upload_unmap(base->stream_uploader);
         resource = index_upload;
         offset = uploaded_offset;
      }
#endif

      mtx_lock(&screen->mutex);
      bool valid = resource && native_owns_resource(base->screen, resource) &&
                   native_finish_draws_locked(screen) &&
                   native_index_range(screen, resource, offset, info, &input, &input_index);
      mtx_unlock(&screen->mutex);
      if (!valid || !input_index.vertex_count) {
         pipe_resource_reference(&index_upload, NULL);
         return false;
      }

      first_vertex = input_index.min_index + (uint32_t)input_index.bias;
      capture_vertices = input_index.vertex_count - first_vertex;
      index_offset = offset & 3;
      /* Buffer BOs are page-aligned, including padding after the last index. */
      input_indices = (struct native_uniform_buffer){
         .buffer = resource, .offset = offset - index_offset,
         .size = ALIGN_POT(bytes + index_offset, 4),
      };
      input.start = 0;
   }

   enum { vertex_data, patch_data, params_data, counts_data, coord_data, offset_data, index_data };
   struct pipe_resource *buffers[] = {
      [vertex_data] = native_tess_buffer(base, PIPE_BIND_SHADER_BUFFER,
         (uint64_t)capture_vertices * instances * PVR_NATIVE_TESS_VERTEX_WORDS * 4),
      [patch_data] = native_tess_buffer(base, PIPE_BIND_SHADER_BUFFER, (uint64_t)patches * patch_words * 4),
      [params_data] = native_tess_buffer(base, PIPE_BIND_SHADER_BUFFER, sizeof(struct poly_tess_params)),
      [counts_data] = native_tess_buffer(base, PIPE_BIND_SHADER_BUFFER, (uint64_t)patches * 4),
      [coord_data] = NULL, [offset_data] = NULL, [index_data] = NULL,
   };
   bool ok = false;
   bool generated_mesh = false;
   unsigned total = 0;
   struct native_tess_mesh_key mesh_key = {0};
   if (!buffers[vertex_data] || !buffers[patch_data] || !buffers[params_data] || !buffers[counts_data])
      goto cleanup;

   struct native_resource *params_res = (struct native_resource *)buffers[params_data];
   struct poly_tess_params *params = params_res->bo.map;
   *params = (struct poly_tess_params){
      .tcs_buffer = pvr_native_tess_buffer_address(base, buffers[patch_data]),
      .counts = pvr_native_tess_buffer_address(base, buffers[counts_data]),
      .tcs_stride_el = patch_words,
      .nr_patches = patches,
      .partitioning = native_tess_spacing(ctx->tes->info.tess.spacing),
      .points_mode = points,
      /* The poly index order is counterclockwise in GL domain coordinates. */
      .ccw = !ctx->tes->info.tess.ccw,
   };

   const nir_shader *original_vs = ctx->vs, *original_gs = ctx->gs, *original_fs = ctx->fs;
   const struct native_vertex_elements *original_elements = ctx->elements;
   const struct native_uniforms original_vertex_uniforms = ctx->vertex_uniforms;
   const struct native_uniforms original_fragment_uniforms = ctx->fragment_uniforms;
   const struct native_sampler_bindings original_vertex_samplers = ctx->vertex_samplers;
   struct native_uniform_buffer original_vertex_ubos[PVR_NATIVE_UBO_COUNT];
   struct native_uniform_buffer original_vertex_ssbos[PVR_NATIVE_SSBO_COUNT];
   memcpy(original_vertex_ubos, ctx->vertex_ubos, sizeof(original_vertex_ubos));
   memcpy(original_vertex_ssbos, ctx->vertex_ssbos, sizeof(original_vertex_ssbos));

   mtx_lock(&screen->mutex);
   if (screen->lost || !native_finish_draws_locked(screen) || !native_priority_compute_init(screen, ctx->priority)) {
      mtx_unlock(&screen->mutex);
      goto cleanup;
   }
   struct native_tess_stage_entry *capture = native_intern_tess_stage(ctx, native_tess_vs,
      pvr_native_tess_capture(ctx->vs, first_vertex, instanced ? capture_vertices : 0));
   struct native_tess_stage_entry *control = native_intern_tess_stage(ctx, native_tess_cs,
      pvr_native_tess_control(ctx->tcs, ctx->patch_vertices, info->index_size,
                              index_offset, input_index.min_index, instanced ? patches_per_instance : 0,
                              instanced ? capture_vertices : 0));
   struct native_tess_stage_entry *evaluate = native_intern_tess_stage(ctx, native_tess_tes,
      pvr_native_tess_evaluate(ctx->tes, out_vertices, instanced ? patches_per_instance : 0));
   if (!ctx->tess_capture_fs) {
      nir_builder empty = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, pco_nir_options(),
                                                         "tessellation vertex capture");
      ctx->tess_capture_fs = empty.shader;
   }
   if (!capture || !control || !evaluate || !ctx->tess_capture_fs) {
      mtx_unlock(&screen->mutex);
      goto cleanup;
   }
   struct pipe_rasterizer_state capture_rasterizer = ctx->rasterizer ?
      *ctx->rasterizer : (struct pipe_rasterizer_state){0};
   const struct pipe_rasterizer_state *original_rasterizer = ctx->rasterizer;
   capture_rasterizer.rasterizer_discard = true;
   ctx->rasterizer = &capture_rasterizer;
   ctx->vs = capture->nir;
   ctx->gs = NULL;
   ctx->fs = ctx->tess_capture_fs;
   ctx->fragment_uniforms = (struct native_uniforms){0};
   ctx->vertex_ssbos[PVR_NATIVE_TESS_VERTEX] = native_tess_binding(buffers[vertex_data]);
   bool captured = native_draw_targets_locked(screen, ctx, &input, PVR_NATIVE_POINT_LIST,
                                                info->index_size ? &input_index : NULL, info);
   bool capture_complete = native_finish_draws_locked(screen);
   ctx->rasterizer = original_rasterizer;
   ctx->vs = original_vs;
   ctx->gs = original_gs;
   ctx->fs = original_fs;
   ctx->fragment_uniforms = original_fragment_uniforms;
   memcpy(ctx->vertex_ssbos, original_vertex_ssbos, sizeof(original_vertex_ssbos));
   if (!captured || !capture_complete ||
       !native_tess_control_locked(screen, ctx, control, patches_per_instance, instances, buffers[vertex_data],
                                   buffers[patch_data], &input_indices)) {
      mtx_unlock(&screen->mutex);
      goto cleanup;
   }

   /* For patch zero, the poly tessellator only consumes the six levels and
    * primitive modes. TCS writes have completed. Application patch outputs
    * stay in the fresh patch buffer and are read by the TES on every draw. */
   struct native_tess_mesh *cached = NULL;
   if (patches == 1) {
      const struct native_resource *patch = (const struct native_resource *)buffers[patch_data];
      memcpy(mesh_key.levels, patch->bo.map, sizeof(mesh_key.levels));
      mesh_key.domain = domain;
      mesh_key.partitioning = params->partitioning;
      mesh_key.points = params->points_mode;
      mesh_key.ccw = params->ccw;
      for (unsigned i = 0; i < ARRAY_SIZE(ctx->tess_meshes); ++i) {
         struct native_tess_mesh *mesh = &ctx->tess_meshes[i];
         if (mesh->indices && !memcmp(&mesh->key, &mesh_key, sizeof(mesh_key))) {
            cached = mesh;
            break;
         }
      }
   }
   if (cached) {
      total = cached->count;
   } else {
      if (!native_tessellator_execute(screen, ctx->priority, count_program, params_res->bo.address, patches) ||
          (patches > 1 && !native_tessellator_execute(screen, ctx->priority, CS_TESS_PREFIX_COMMON,
                                                       params_res->bo.address, 1))) {
         mtx_unlock(&screen->mutex);
         goto cleanup;
      }
      const uint32_t *counts = ((const struct native_resource *)buffers[counts_data])->bo.map;
      total = counts[patches - 1];
   }
   if (total > patches * native_max_tess_indices ||
       (topology == PVR_NATIVE_TRI_LIST && total % 3) ||
       (topology == PVR_NATIVE_LINE_LIST && total % 2)) {
      mtx_unlock(&screen->mutex);
      goto cleanup;
   }
   bool discard = original_rasterizer && original_rasterizer->rasterizer_discard;
   if (discard && !ctx->gs && !ctx->xfb_count && !evaluate->has_memory_effects) {
      if (ctx->queries_enabled && ctx->primitives_generated)
         ctx->primitives_generated->primitives += total / pvr_native_min_vertices(topology);
      mtx_unlock(&screen->mutex);
      ok = true;
      goto cleanup;
   }
   if (!total) {
      mtx_unlock(&screen->mutex);
      ok = true;
      goto cleanup;
   }
   if (cached) {
      pipe_resource_reference(&buffers[coord_data], cached->coords);
      pipe_resource_reference(&buffers[offset_data], cached->offsets);
      pipe_resource_reference(&buffers[index_data], cached->indices);
      goto evaluate_mesh;
   }
   mtx_unlock(&screen->mutex);
   buffers[coord_data] = native_tess_buffer(base, PIPE_BIND_SHADER_BUFFER, (uint64_t)total * 8);
   buffers[offset_data] = native_tess_buffer(base, PIPE_BIND_SHADER_BUFFER, (uint64_t)patches * 4);
   buffers[index_data] = native_tess_buffer(base, PIPE_BIND_INDEX_BUFFER | PIPE_BIND_SHADER_BUFFER,
                                            (uint64_t)total * 4);
   mtx_lock(&screen->mutex);
   if (!buffers[coord_data] || !buffers[offset_data] || !buffers[index_data] ||
       screen->lost || !native_finish_draws_locked(screen))
      goto finish;

   params->patch_coord_buffer = pvr_native_tess_buffer_address(base, buffers[coord_data]);
   params->coord_allocs = pvr_native_tess_buffer_address(base, buffers[offset_data]);
   params->index_buffer = pvr_native_tess_buffer_address(base, buffers[index_data]);
   if (!native_tessellator_execute(screen, ctx->priority, emit_program, params_res->bo.address, patches))
      goto finish;
   generated_mesh = patches == 1;

evaluate_mesh:
   ctx->vs = evaluate->nir;
   if (discard) {
      ctx->fs = ctx->tess_capture_fs;
      ctx->fragment_uniforms = (struct native_uniforms){0};
   }
   ctx->elements = NULL;
   ctx->vertex_samplers = ctx->tes_samplers;
   const struct native_uniform_buffer *defaults = &ctx->tes_ubos[0];
   ctx->vertex_uniforms = (struct native_uniforms){
      .buffer = defaults->buffer, .offset = defaults->offset, .dwords = defaults->size / 4,
   };
   memcpy(ctx->vertex_ubos, ctx->tes_ubos + 1, sizeof(ctx->vertex_ubos));
   memcpy(ctx->vertex_ssbos, ctx->tes_ssbos, sizeof(ctx->tes_ssbos));
   ctx->vertex_ssbos[PVR_NATIVE_TESS_DATA] = native_tess_binding(buffers[patch_data]);
   ctx->vertex_ssbos[PVR_NATIVE_TESS_COORDS] = native_tess_binding(buffers[coord_data]);
   ctx->vertex_ssbos[PVR_NATIVE_TESS_OFFSETS] = native_tess_binding(buffers[offset_data]);
   const struct native_indexed_draw index = {
      .address = pvr_native_tess_buffer_address(base, buffers[index_data]),
      .size = 4, .vertex_count = patches * POLY_TES_PATCH_ID_STRIDE,
   };
   const struct pipe_draw_start_count_bias output = { .count = total };
   bool rendered = native_draw_targets_locked(screen, ctx, &output, topology, &index, NULL);
   ok = native_finish_draws_locked(screen) && rendered;
   if (ok) {
      if (!ctx->gs && ctx->queries_enabled && ctx->primitives_generated)
         ctx->primitives_generated->primitives += total / pvr_native_min_vertices(topology);
      for (unsigned i = 0; i < ARRAY_SIZE(ctx->tes_ssbos); ++i) {
         struct native_resource *res = (struct native_resource *)ctx->tes_ssbos[i].buffer;
         if (res)
            res->revision = ++screen->resource_revision;
      }
   }
   ctx->vs = original_vs;
   ctx->elements = original_elements;
   ctx->fs = original_fs;
   ctx->fragment_uniforms = original_fragment_uniforms;
   ctx->vertex_uniforms = original_vertex_uniforms;
   ctx->vertex_samplers = original_vertex_samplers;
   memcpy(ctx->vertex_ubos, original_vertex_ubos, sizeof(original_vertex_ubos));
   memcpy(ctx->vertex_ssbos, original_vertex_ssbos, sizeof(original_vertex_ssbos));

finish:
   mtx_unlock(&screen->mutex);

cleanup:
   if (ok && generated_mesh) {
      struct native_tess_mesh *mesh = &ctx->tess_meshes[ctx->tess_mesh_next];
      ctx->tess_mesh_next = (ctx->tess_mesh_next + 1) % ARRAY_SIZE(ctx->tess_meshes);
      mesh->key = mesh_key;
      mesh->count = total;
      pipe_resource_reference(&mesh->coords, buffers[coord_data]);
      pipe_resource_reference(&mesh->offsets, buffers[offset_data]);
      pipe_resource_reference(&mesh->indices, buffers[index_data]);
   }
   pipe_resource_reference(&index_upload, NULL);
   for (unsigned i = 0; i < ARRAY_SIZE(buffers); ++i)
      pipe_resource_reference(&buffers[i], NULL);
   return ok;
}

static void native_draw(struct pipe_context *base, const struct pipe_draw_info *info, unsigned drawid,
                         const struct pipe_draw_indirect_info *indirect,
                         const struct pipe_draw_start_count_bias *draws, unsigned count)
{
   native_boost_thread(true); /* The driver thread of a threaded context. */
   struct native_context *ctx = (struct native_context *)base;
   if (!native_render_condition_passes(ctx))
      return;

   struct native_screen *screen = (struct native_screen *)base->screen;
   if (indirect && indirect->buffer && !indirect->count_from_stream_output) {
      native_draw_indirect(base, info, drawid, indirect);
      return;
   }
   if (count > 1 && !indirect) {
      util_draw_multi(base, info, drawid, indirect, draws, count);
      return;
   }
   if (!count || (!draws->count && (!indirect || !indirect->count_from_stream_output)) ||
       !info->instance_count)
      return;
   /* A geometry shader that can emit no vertices has no raster or stream
    * output. The input stages still run when they can write memory.
    */
   if (ctx->gs && !ctx->gs->info.gs.vertices_out && !ctx->gs->info.writes_memory &&
       (!ctx->vs || !ctx->vs->info.writes_memory) &&
       (info->mode != MESA_PRIM_PATCHES ||
        ((!ctx->tcs || !ctx->tcs->info.writes_memory) &&
         (!ctx->tes || !ctx->tes->info.writes_memory))))
      return;
   if (info->mode == MESA_PRIM_PATCHES) {
      if (count == 1 && !indirect && !native_draw_patches(ctx, info, draws))
         native_draw_failure("patch pipeline");
      return;
   }
   struct native_query *generated = ctx->queries_enabled ? ctx->primitives_generated : NULL;
   bool discard = ctx->rasterizer && ctx->rasterizer->rasterizer_discard;
   bool run_vertex = ctx->xfb_count || (ctx->vs && ctx->vs->info.writes_memory) ||
                     (ctx->gs && (ctx->gs->info.writes_memory || generated));
   if (discard && !run_vertex && !generated)
      return;
#ifdef HAVE_POWERVR
   /* Keep each loop, strip or polygon intact through primitive conversion. */
   bool large_fan = info->mode == MESA_PRIM_TRIANGLE_FAN && draws->count > UINT16_MAX;
   if (!indirect && info->primitive_restart &&
       (large_fan || (BITFIELD_BIT(info->mode) & native_split_restart_prims))) {
      util_draw_vbo_without_prim_restart(base, info, drawid, NULL, draws);
      return;
   }
   const enum mesa_prim reduced = u_reduced_prim(info->mode);
   const struct pipe_rasterizer_state *rast = ctx->rasterizer;
   const bool unfilled = rast && reduced == MESA_PRIM_TRIANGLES &&
      (rast->fill_front != PIPE_POLYGON_MODE_FILL || rast->fill_back != PIPE_POLYGON_MODE_FILL);
   const bool software_lines = rast && reduced == MESA_PRIM_LINES &&
      (rast->line_stipple_enable || (rast->line_smooth && !rast->multisample));
   if (!ctx->gs && !ctx->xfb_count && !indirect && (unfilled || software_lines)) {
      if (!native_draw_unfilled(ctx, info, drawid, draws))
         native_draw_failure("draw primitive expansion");
      return;
   }
   /* Replayed geometry work takes independent input primitives so that
    * each segment can retain its original primitive ID. */
   const unsigned lists = BITFIELD_BIT(MESA_PRIM_POINTS) | BITFIELD_BIT(MESA_PRIM_LINES) |
      BITFIELD_BIT(MESA_PRIM_TRIANGLES) | BITFIELD_BIT(MESA_PRIM_LINES_ADJACENCY) |
      BITFIELD_BIT(MESA_PRIM_TRIANGLES_ADJACENCY);
   bool replay = ctx->gs && (ctx->gs->info.gs.invocations > 1 ||
      ctx->gs->info.gs.vertices_out > pvr_native_geometry_vertex_limit(ctx->gs));
   if (replay && !(lists & BITFIELD_BIT(info->mode))) {
      if (!ctx->gs_primconvert)
         ctx->gs_primconvert = util_primconvert_create(base, lists);
      if (ctx->gs_primconvert) {
         util_primconvert_save_flatshade_first(ctx->gs_primconvert, ctx->rasterizer && ctx->rasterizer->flatshade_first);
         util_primconvert_draw_vbo(ctx->gs_primconvert, info, drawid, indirect, draws, count);
      }
      return;
   }
   /* Keep the fan anchor in generated triangle-list indices when a fan
    * exceeds a 16-bit vertex range.
    */
   if (large_fan || (BITFIELD_BIT(info->mode) & native_legacy_prims)) {
      if (!ctx->primconvert)
         ctx->primconvert = util_primconvert_create(base, (native_hw_prims &
                                                   ~BITFIELD_BIT(MESA_PRIM_TRIANGLE_FAN)) |
                                                   BITFIELD_BIT(MESA_PRIM_TRIANGLES_ADJACENCY));
      if (ctx->primconvert) {
         util_primconvert_save_flatshade_first(ctx->primconvert, ctx->rasterizer && ctx->rasterizer->flatshade_first);
         util_primconvert_draw_vbo(ctx->primconvert, info, drawid, indirect, draws, count);
      }
      return;
   }
#endif
   enum pvr_native_topology topology = PVR_NATIVE_INVALID;
   switch (info->mode) {
   case MESA_PRIM_POINTS: topology = PVR_NATIVE_POINT_LIST; break;
   case MESA_PRIM_LINES: topology = PVR_NATIVE_LINE_LIST; break;
   case MESA_PRIM_LINE_STRIP: topology = PVR_NATIVE_LINE_STRIP; break;
   case MESA_PRIM_LINE_LOOP: topology = PVR_NATIVE_LINE_LOOP; break;
   case MESA_PRIM_TRIANGLES: topology = PVR_NATIVE_TRI_LIST; break;
   case MESA_PRIM_TRIANGLE_STRIP: topology = PVR_NATIVE_TRI_STRIP; break;
   case MESA_PRIM_TRIANGLE_FAN: topology = PVR_NATIVE_TRI_FAN; break;
   case MESA_PRIM_LINES_ADJACENCY: topology = PVR_NATIVE_LINE_LIST_ADJ; break;
   case MESA_PRIM_LINE_STRIP_ADJACENCY: topology = PVR_NATIVE_LINE_STRIP_ADJ; break;
   case MESA_PRIM_TRIANGLES_ADJACENCY: topology = PVR_NATIVE_TRI_LIST_ADJ; break;
   case MESA_PRIM_TRIANGLE_STRIP_ADJACENCY: topology = PVR_NATIVE_TRI_STRIP_ADJ; break;
   default: break;
   }
   struct pipe_draw_start_count_bias draw = draws[0];
   if (indirect && indirect->count_from_stream_output && !indirect->buffer && count == 1) {
      struct native_stream_output_target *target =
         (struct native_stream_output_target *)indirect->count_from_stream_output;
      if (!target->stride)
         return;
      draw.count = native_stream_output_offset(&target->base) / target->stride;
      indirect = NULL;
   }
   const unsigned min_vertices = pvr_native_min_vertices(topology);
   if (min_vertices && draw.count < min_vertices)
      return;
   bool cull_all = !ctx->gs && pvr_native_is_triangle(topology) && ctx->rasterizer &&
                   ctx->rasterizer->cull_face == PIPE_FACE_FRONT_AND_BACK;
   if (cull_all && !run_vertex && !generated)
      return;
   if (topology == PVR_NATIVE_TRI_LIST)
      draw.count -= draw.count % 3;
   if (topology == PVR_NATIVE_LINE_LIST || topology == PVR_NATIVE_LINE_LIST_ADJ ||
       topology == PVR_NATIVE_TRI_LIST_ADJ)
      draw.count -= draw.count % min_vertices;
   bool valid = count == 1 && !indirect && min_vertices;
   struct native_indexed_draw indexed;
   struct pipe_resource *upload = NULL;
   const struct pipe_resource *index_resource = NULL;
   unsigned size = info->index_size;
   uint64_t offset = (uint64_t)draw.start * size;
   if (valid && size) {
      index_resource = info->has_user_indices ? NULL : info->index.resource;
      valid = (size == 1 || size == 2 || size == 4) &&
              (!info->primitive_restart || (BITFIELD_BIT(info->mode) & native_restart_prims));
#ifdef HAVE_POWERVR
      uint64_t bytes = (uint64_t)draw.count * size;
      if (valid && info->has_user_indices && info->index.user && bytes <= UINT_MAX) {
         unsigned uploaded_offset = 0;
         u_upload_data_ref(base->stream_uploader, 0, bytes, 4,
                           (const uint8_t *)info->index.user + offset, &uploaded_offset, &upload);
         u_upload_unmap(base->stream_uploader);
         offset = uploaded_offset;
         index_resource = upload;
      }
#endif
      valid = valid && index_resource && native_owns_resource(base->screen, index_resource);
   }
   mtx_lock(&screen->mutex);
   if (valid && size && !screen->lost)
      valid = native_index_range(screen, index_resource, offset, info, &draw, &indexed);
   if (!screen->lost) {
      /* A rejected draw has not linked its commands into the batch.
       * Submission and completion failures mark the screen lost themselves.
       */
      if (valid) {
         if (generated && !ctx->gs)
            generated->primitives += info->instance_count *
               native_generated_primitives(info, &draw, index_resource, offset);
         if ((!size || indexed.vertex_count) && (!(discard || cull_all) || run_vertex))
            native_draw_targets_locked(screen, ctx, &draw, topology, size ? &indexed : NULL, info);
      } else {
         native_draw_failure("draw parameters");
      }
   }
   mtx_unlock(&screen->mutex);
   pipe_resource_reference(&upload, NULL);
}

static uint32_t native_depth_clear_bits(enum pipe_format format, double depth)
{
   if (pvr_native_zs_float(format))
      return fui((float)depth);
   unsigned max_depth = format == PIPE_FORMAT_Z16_UNORM ? UINT16_MAX : BITFIELD_MASK(24);
   return (uint32_t)(depth * max_depth + 0.5);
}

static void native_clear_zs_region(struct native_resource *zs, unsigned level, unsigned layer,
                                   unsigned width, unsigned height, unsigned buffers, uint8_t stencil_mask,
                                   const struct pipe_scissor_state *scissor, double depth, unsigned stencil)
{
   unsigned surface_width = u_minify(zs->base.width0, level);
   unsigned surface_height = u_minify(zs->base.height0, level);
   unsigned side = MAX2(32, util_next_power_of_two(MIN2(surface_width, surface_height)));
   unsigned x0 = scissor ? scissor->minx : 0, y0 = scissor ? scissor->miny : 0;
   unsigned x1 = scissor ? MIN2(scissor->maxx, width) : width;
   unsigned y1 = scissor ? MIN2(scissor->maxy, height) : height;
   bool floating = pvr_native_zs_float(zs->base.format);
   unsigned cpp = util_format_get_blocksize(zs->base.format);
   unsigned depth_bits = floating ? 32 : zs->base.format == PIPE_FORMAT_Z16_UNORM ? 16 : 24;
   unsigned stencil_shift = cpp == 1 ? 0 : depth_bits;
   uint64_t mask = (buffers & PIPE_CLEAR_DEPTH ? BITFIELD64_MASK(depth_bits) : 0) |
                   (buffers & PIPE_CLEAR_STENCIL ? (uint64_t)stencil_mask << stencil_shift : 0);
   uint64_t value = (buffers & PIPE_CLEAR_DEPTH ? native_depth_clear_bits(zs->base.format, depth) : 0) |
                    ((uint64_t)(stencil & 0xff) << stencil_shift);
   value &= mask;
   struct native_depth_slice *slice = native_depth_slice(zs, level, layer);
   size_t offset = slice->shadow_offset ? slice->shadow_offset : native_image_offset(zs, level, layer);
   uint8_t *pixels = (uint8_t *)zs->bo.map + offset;
   /* Each aligned 8x8 rectangle occupies consecutive Morton addresses,
    * including all samples of each texel. Work in storage order so a masked
    * clear can read and write whole vectors while preserving the other aspect.
    */
   const unsigned tile = ((x0 | y0 | x1 | y1) & 7) ? 1 : 8;
   const unsigned samples = MAX2(zs->base.nr_samples, 1);
   const unsigned count = tile * tile * samples;
   for (unsigned y = y0; y < y1; y += tile) {
      for (unsigned x = x0; x < x1; x += tile) {
         unsigned index = native_twiddled_index(x, y, side) * samples;
         if (cpp == 8) {
            uint64_t *p = (uint64_t *)pixels + index;
            for (unsigned i = 0; i < count; i++)
               p[i] = (p[i] & ~mask) | value;
         } else if (cpp == 4) {
            uint32_t *p = (uint32_t *)pixels + index;
            for (unsigned i = 0; i < count; i++)
               p[i] = (p[i] & ~(uint32_t)mask) | (uint32_t)value;
         } else if (cpp == 2) {
            uint16_t *p = (uint16_t *)pixels + index;
            for (unsigned i = 0; i < count; i++)
               p[i] = (p[i] & ~(uint16_t)mask) | (uint16_t)value;
         } else {
            uint8_t *p = pixels + index;
            for (unsigned i = 0; i < count; i++)
               p[i] = (p[i] & ~(uint8_t)mask) | (uint8_t)value;
         }
      }
   }
   slice->stored_revision = 0;
   slice->valid = true;
   slice->shadow_dirty = slice->shadow_offset != 0;
}

/* The recorded clear value describes level zero in the resource's native
 * format. Other levels keep their own data when the base clear is consumed.
 */
static bool native_can_defer_mip_clear(const struct native_resource *res,
                                       struct native_color_slice slice)
{
   if (res->base.target != PIPE_TEXTURE_2D || slice.level || slice.layer ||
       slice.format != res->base.format || !native_blit_rgba8(slice.format) ||
       res->base.nr_samples > 1 || !res->twiddled ||
       (res->base.bind & (PIPE_BIND_SHARED | PIPE_BIND_SCANOUT | PIPE_BIND_DISPLAY_TARGET |
                          PIPE_BIND_SHADER_IMAGE)) ||
       (res->base.flags & (PIPE_RESOURCE_FLAG_MAP_PERSISTENT | PIPE_RESOURCE_FLAG_MAP_COHERENT)))
      return false;
#ifdef HAVE_POWERVR
   if (res->shared || res->scanout)
      return false;
#endif
   return true;
}

static void native_clear(struct pipe_context *base, unsigned buffers, uint32_t mask, uint8_t stencil_mask,
                         const struct pipe_scissor_state *scissor, const union pipe_color_union *color,
                         double depth, unsigned stencil)
{
   struct native_context *ctx = (struct native_context *)base;
   struct native_screen *screen = (struct native_screen *)base->screen;
   if (!buffers || !native_render_condition_passes(ctx))
      return;
   mtx_lock(&screen->mutex);
   if (native_submit_draws_locked(screen)) {
      struct native_resource *zs = (struct native_resource *)ctx->depth;
      unsigned depth_level = ctx->depth_level;
      bool packed_zs = zs && pvr_native_zs_packed(zs->base.format);
      unsigned width = ctx->framebuffer_width, height = ctx->framebuffer_height;
      const unsigned color_bits = (PIPE_CLEAR_COLOR0 << PVR_NATIVE_COLOR_ATTACHMENTS) - PIPE_CLEAR_COLOR0;
      screen->lost = (buffers & ~(color_bits | PIPE_CLEAR_DEPTH | PIPE_CLEAR_STENCIL)) ||
                     (scissor && (buffers & color_bits)) ||
                     ((buffers & PIPE_CLEAR_DEPTH) && (!zs || zs->base.format == PIPE_FORMAT_S8_UINT ||
                                                       !(depth >= 0.0 && depth <= 1.0))) ||
                     ((buffers & PIPE_CLEAR_STENCIL) && !packed_zs &&
                      (!zs || zs->base.format != PIPE_FORMAT_S8_UINT || stencil_mask != 0xff));
      if (!screen->lost) {
         for (unsigned i = 0; i < ARRAY_SIZE(ctx->color); i++) {
            if (!(buffers & (PIPE_CLEAR_COLOR0 << i)))
               continue;
            struct native_resource *target = (struct native_resource *)ctx->color[i];
            struct native_color_slice slice = ctx->color_slice[i];
            if (!target) {
               screen->lost = true;
               break;
            }
            unsigned channels = util_format_colormask(util_format_description(slice.format));
            if (((mask >> (i * 4)) & channels) != channels) {
               screen->lost = true;
               break;
            }
            bool clipped = width != u_minify(target->base.width0, slice.level) ||
                           height != u_minify(target->base.height0, slice.level);
#ifdef HAVE_POWERVR
            if (target->compress_on_clear && !clipped && !scissor &&
                !target->gpu_accessed && !target->shared && !target->scanout &&
                !target->texture_maps && !target->write_maps) {
               target->compress_on_clear = false;
               target->scanout_fbc = target->legacy_linear_scanout = true;
               target->compression_header = align((size_t)target->stride * height / 32, 256);
            }
#endif
            const bool snapshot_storage_known = screen->snapshot.owner == target &&
               screen->snapshot.storage_revision == target->revision;
            const bool copy_storage_known = target->snapshot_copy &&
               target->snapshot_copy->storage_revision == target->revision;
            const bool known_mips = target->mip_chain_revision == target->revision;
            const bool known_base = target->mip_base_revision &&
                                    target->mip_base_revision == target->revision;
            target->revision = ++screen->resource_revision;
            if (screen->snapshot.owner == target && !clipped)
               screen->snapshot.active = false;
            uint32_t rgba[PVR_NATIVE_COLOR_OUTPUT_DWORDS] = {0};
            if (target->base.nr_samples > 1 &&
                (target->base.array_size > 1 || clipped || !native_blit_rgba8(slice.format))) {
               util_format_pack_rgba(slice.format, rgba, color, 1);
               if (target->base.array_size == 1 && !clipped &&
                   slice.format == target->base.format && slice.format != PIPE_FORMAT_B8G8R8A8_UNORM) {
                  memcpy(target->clear_color, rgba, sizeof(rgba));
                  target->pending_clear = target->pristine_clear = true;
                  continue;
               }

               /* The transfer clear is single-sampled. Store each sample of
                * just the selected layers and preserve other texels. */
               if (!native_materialize_clear(screen, target) ||
                   !native_finish_draws_locked(screen) || !target->bo.map) {
                  screen->lost = true;
                  break;
               }
               unsigned side;
               native_mip_layout(&target->base, slice.level, &side);
               const unsigned cpp = util_format_get_blocksize(slice.format);
               for (unsigned layer = slice.layer; layer < slice.layer + slice.layers; layer++) {
                  uint8_t *pixels = (uint8_t *)target->bo.map +
                     native_image_offset(target, slice.level, layer);
                  for (unsigned y = 0; y < height; y++) {
                     for (unsigned x = 0; x < width; x++) {
                        unsigned index = native_twiddled_index(x, y, side) * target->base.nr_samples;
                        for (unsigned sample = 0; sample < target->base.nr_samples; sample++)
                           memcpy(pixels + (index + sample) * cpp, rgba, cpp);
                     }
                  }
               }
               target->pending_clear = target->pristine_clear = false;
               continue;
            }
            enum pipe_format format = native_color_output_format(ctx->color_slice[i].format);
            bool half = pvr_native_color_uses_half(format);
            float clamped[4];
            const void *value = color;
            if (util_format_is_srgb(format)) {
               for (unsigned channel = 0; channel < ARRAY_SIZE(clamped); channel++)
                  clamped[channel] = CLAMP(color->f[channel], 0.0f, 1.0f);
               value = clamped;
            }
            if (half) {
               static const enum pipe_format accum[] = {
                  PIPE_FORMAT_NONE, PIPE_FORMAT_R16_FLOAT, PIPE_FORMAT_R16G16_FLOAT,
                  PIPE_FORMAT_R16G16B16A16_FLOAT, PIPE_FORMAT_R16G16B16A16_FLOAT,
               };
               format = accum[util_format_get_nr_components(format)];
            }
            if (format == PIPE_FORMAT_B5G6R5_UNORM || format == PIPE_FORMAT_R8G8B8X8_UNORM)
               format = PIPE_FORMAT_R8G8B8_UNORM;
            else if (format == PIPE_FORMAT_B4G4R4A4_UNORM || format == PIPE_FORMAT_B5G5R5A1_UNORM)
               format = PIPE_FORMAT_R8G8B8A8_UNORM;
            util_format_pack_rgba(format, rgba, value, 1);
            /* Store half-float output and sRGB views with their own PBE state.
             * A later attachment can use a linear view of the same bytes. */
            if (half || pvr_native_color_dwords(format) > 1 || clipped ||
                util_format_is_srgb(target->base.format) || target->base.target == PIPE_TEXTURE_3D ||
                (target->base.last_level && !native_can_defer_mip_clear(target, slice)) ||
                target->base.array_size > 1) {
               screen->lost = !native_finish_draws_locked(screen) ||
                              ((clipped || (target->base.last_level && target->pending_clear)) &&
                               !native_materialize_clear(screen, target));
               const unsigned last = slice.layer + MAX2(slice.layers, 1);
               for (; !screen->lost && slice.layer < last; ++slice.layer)
                  screen->lost = native_clear_locked(screen, target, slice, rgba, width, height) != 0;
               if (screen->lost)
                  break;
               target->pristine_clear = false;
               continue;
            }
            if (known_base && !slice.level && !clipped && !scissor &&
                slice.format == target->base.format && target->clear_color[0] == rgba[0])
               target->mip_store_revision = target->revision;
            memcpy(target->clear_color, rgba, sizeof(rgba));
            target->pending_clear = target->pristine_clear = true;
            if (known_mips && !slice.level && !clipped && !scissor &&
                target->mip_chain_clear == rgba[0])
               target->mip_chain_revision = target->revision;
            if (snapshot_storage_known)
               screen->snapshot.storage_revision = target->revision;
            if (copy_storage_known)
               target->snapshot_copy->storage_revision = target->revision;
         }
      }
      const unsigned zs_bits = PIPE_CLEAR_DEPTH | PIPE_CLEAR_STENCIL;
      for (unsigned layer = 0; !screen->lost && (buffers & zs_bits) && layer < ctx->depth_layers; ++layer) {
         unsigned depth_layer = ctx->depth_layer + layer;
         struct native_depth_slice *depth_slice = native_depth_slice(zs, depth_level, depth_layer);
         bool clipped = width != u_minify(zs->base.width0, depth_level) ||
                        height != u_minify(zs->base.height0, depth_level);
         if (clipped || scissor || (packed_zs && ((buffers & zs_bits) != zs_bits || stencil_mask != 0xff))) {
            if (native_finish_draws_locked(screen) && native_make_depth_plain_locked(screen, zs) &&
                (!depth_slice->pending_clear || native_resolve_depth_slice(screen, zs, depth_level, depth_layer)))
               native_clear_zs_region(zs, depth_level, depth_layer, width, height, buffers, stencil_mask,
                                      scissor, depth, stencil);
         } else if (packed_zs) {
            /* The next Z/S job can clear both aspects without loading the
             * surface. A CPU map or partial clear resolves the value first.
             */
            unsigned shift = pvr_native_zs_float(zs->base.format) ? 32 : 24;
            depth_slice->clear_value = native_depth_clear_bits(zs->base.format, depth) |
                                       ((uint64_t)(stencil & 0xff) << shift);
            depth_slice->pending_clear = true;
         } else {
            depth_slice->clear_value = buffers & PIPE_CLEAR_DEPTH ?
               native_depth_clear_bits(zs->base.format, depth) : stencil & 0xff;
            depth_slice->pending_clear = true;
            if (zs->depth_header && !zs->depth_compressed && !zs->texture_maps &&
                (!zs->depth_texture || (ctx->color[0] == ctx->depth_only_color && !ctx->color[1]))) {
               depth_slice->stored_revision = 0;
               zs->depth_compressed = true;
            }
         }
      }
   }
   mtx_unlock(&screen->mutex);
}

static enum pipe_reset_status native_get_reset_status(struct pipe_context *base)
{
   struct native_screen *screen = (struct native_screen *)base->screen;
   mtx_lock(&screen->mutex);
   bool lost = screen->lost;
   mtx_unlock(&screen->mutex);
   return lost ? PIPE_UNKNOWN_CONTEXT_RESET : PIPE_NO_RESET;
}

static void native_context_destroy(struct pipe_context *base)
{
   struct native_context *ctx = (struct native_context *)base;
   native_flush(base, NULL, 0);
   if (ctx->occlusion_counter.handle) {
      struct native_screen *screen = (struct native_screen *)base->screen;
      mtx_lock(&screen->mutex);
      uint64_t address = ctx->occlusion_counter.address;
      if (ctx->query)
         native_finish_draws_locked(screen);
      pvr_native_bo_destroy(screen->fd, screen->vm, &ctx->occlusion_counter);
      util_vma_heap_free(&screen->visibility, address, page_size);
      mtx_unlock(&screen->mutex);
   }
   if (ctx->mip_blit) {
      native_color_blit_fini(ctx->mip_blit);
      free(ctx->mip_blit);
   }
   for (unsigned i = 0; i < ARRAY_SIZE(ctx->color); i++)
      pipe_resource_reference(&ctx->color[i], NULL);
   pipe_resource_reference(&ctx->depth_only_color, NULL);
   pipe_resource_reference(&ctx->depth, NULL);
   for (unsigned i = 0; i < PVR_NATIVE_VERTEX_STREAMS; i++)
      pipe_resource_reference(&ctx->vertices[i], NULL);
   pipe_resource_reference(&ctx->vertex_uniforms.buffer, NULL);
   pipe_resource_reference(&ctx->geometry_uniforms.buffer, NULL);
   for (unsigned i = 0; i < ARRAY_SIZE(ctx->tcs_ubos); ++i) {
      pipe_resource_reference(&ctx->tcs_ubos[i].buffer, NULL);
      pipe_resource_reference(&ctx->tes_ubos[i].buffer, NULL);
   }
   pipe_resource_reference(&ctx->fragment_uniforms.buffer, NULL);
   for (unsigned i = 0; i < ARRAY_SIZE(ctx->xfb_targets); i++)
      pipe_so_target_reference(&ctx->xfb_targets[i], NULL);
   for (unsigned i = 0; i < PVR_NATIVE_UBO_COUNT; i++) {
      pipe_resource_reference(&ctx->vertex_ubos[i].buffer, NULL);
      pipe_resource_reference(&ctx->geometry_ubos[i].buffer, NULL);
      pipe_resource_reference(&ctx->fragment_ubos[i].buffer, NULL);
   }
   for (unsigned i = 0; i < PVR_NATIVE_SAMPLERS; i++) {
      pipe_sampler_view_reference(&ctx->vertex_samplers.textures[i], NULL);
      pipe_sampler_view_reference(&ctx->tcs_samplers.textures[i], NULL);
      pipe_sampler_view_reference(&ctx->tes_samplers.textures[i], NULL);
      pipe_sampler_view_reference(&ctx->geometry_samplers.textures[i], NULL);
      pipe_sampler_view_reference(&ctx->fragment_samplers.textures[i], NULL);
      pipe_sampler_view_reference(&ctx->compute_samplers.textures[i], NULL);
   }
   for (unsigned i = 0; i < ARRAY_SIZE(ctx->compute_ubos); i++)
      pipe_resource_reference(&ctx->compute_ubos[i].buffer, NULL);
   for (unsigned i = 0; i < PVR_NATIVE_SSBO_COUNT; i++) {
      pipe_resource_reference(&ctx->vertex_ssbos[i].buffer, NULL);
      pipe_resource_reference(&ctx->fragment_ssbos[i].buffer, NULL);
      pipe_resource_reference(&ctx->compute_ssbos[i].buffer, NULL);
   }
   for (unsigned i = 0; i < ARRAY_SIZE(ctx->tcs_ssbos); ++i)
      pipe_resource_reference(&ctx->tcs_ssbos[i].buffer, NULL);
   for (unsigned i = 0; i < ARRAY_SIZE(ctx->tes_ssbos); ++i)
      pipe_resource_reference(&ctx->tes_ssbos[i].buffer, NULL);
   for (unsigned i = 0; i < PVR_NATIVE_IMAGES; i++) {
      pipe_resource_reference(&ctx->vertex_images[i].resource, NULL);
      pipe_resource_reference(&ctx->fragment_images[i].resource, NULL);
      pipe_resource_reference(&ctx->compute_images[i].resource, NULL);
   }
   native_discard_shader_variants(ctx, NULL);
   for (unsigned stage = 0; stage < native_tess_stage_count; ++stage)
      for (unsigned i = 0; i < ARRAY_SIZE(ctx->tess_stages[stage]); ++i)
         native_free_tess_stage(&ctx->tess_stages[stage][i]);
   ralloc_free(ctx->tess_capture_fs);
   for (unsigned i = 0; i < ARRAY_SIZE(ctx->tess_meshes); ++i) {
      pipe_resource_reference(&ctx->tess_meshes[i].coords, NULL);
      pipe_resource_reference(&ctx->tess_meshes[i].offsets, NULL);
      pipe_resource_reference(&ctx->tess_meshes[i].indices, NULL);
   }
#ifdef HAVE_POWERVR
   if (ctx->primconvert)
      util_primconvert_destroy(ctx->primconvert);
   if (ctx->gs_primconvert)
      util_primconvert_destroy(ctx->gs_primconvert);
   u_upload_destroy(base->stream_uploader);
#endif
   free(ctx);
}

/* Ask the scheduler to keep a GL rendering thread on a CPU and at a
 * frequency that can serve it: a utilization clamp minimum (uclamp) of
 * PVR_UCLAMP_MIN, 512 of 1024 by default, 0 to leave threads alone; the
 * driver thread of a threaded context uses PVR_UCLAMP_DRIVER_MIN, which
 * defaults to PVR_UCLAMP_MIN. Applied once per thread (the first call on a
 * thread decides its role); kernels without CONFIG_UCLAMP_TASK reject the
 * call and nothing changes.
 */
static void native_boost_thread(bool driver_thread)
{
#ifdef SYS_sched_setattr
   static __thread bool done;
   if (done)
      return;
   done = true;
   static int application = -1, driver = -1;
   if (application < 0) {
      application = MIN2(debug_get_num_option("PVR_UCLAMP_MIN", 512), 1024);
      driver = MIN2(debug_get_num_option("PVR_UCLAMP_DRIVER_MIN", application), 1024);
   }
   const int value = driver_thread ? driver : application;
   if (!value)
      return;
   struct {
      uint32_t size, sched_policy;
      uint64_t sched_flags;
      int32_t sched_nice;
      uint32_t sched_priority;
      uint64_t sched_runtime, sched_deadline, sched_period;
      uint32_t sched_util_min, sched_util_max;
   } attr = {
      .size = sizeof(attr),
      /* SCHED_FLAG_KEEP_POLICY | SCHED_FLAG_KEEP_PARAMS | SCHED_FLAG_UTIL_CLAMP_MIN */
      .sched_flags = 0x08 | 0x10 | 0x20,
      .sched_util_min = value,
   };
   syscall(SYS_sched_setattr, 0, &attr, 0);
#endif
}

/* Resources are marked shared in native_threaded_resource_init(), so the
 * threaded context never replaces buffer storage. */
static void native_replace_buffer_storage(struct pipe_context *ctx, struct pipe_resource *dst,
                                          struct pipe_resource *src, unsigned num_rebinds,
                                          uint32_t rebind_mask, uint32_t delete_buffer_id)
{
   UNREACHABLE("threaded context replaced the storage of a shared buffer");
}

/* A threaded context asks this before it maps a buffer that none of its
 * unflushed batches reference. Unsubmitted draws and unfinished GPU jobs
 * may use any buffer, so only an idle device reports the buffer idle; the
 * threaded context can then map it without waiting for its driver thread.
 * Other processes may still use shared or scanout buffers.
 */
static bool native_is_resource_busy(struct pipe_screen *base, struct pipe_resource *resource,
                                    unsigned usage)
{
   struct native_screen *screen = (struct native_screen *)base;
#ifdef HAVE_POWERVR
   const struct native_resource *res = (const struct native_resource *)resource;
   if (res->shared || res->scanout)
      return true;
#endif
   mtx_lock(&screen->mutex);
   /* A finished job stays finished: skip the query until the next submission. */
   const uint64_t serial = pvr_native_submit_serial();
   bool busy = false;
   if (screen->lost) {
      busy = false;
   } else if (screen->render.batch.count) {
      busy = true;
   } else if (!screen->idle_seen || screen->idle_submit_serial != serial) {
      busy = !native_gpu_idle(screen);
      screen->idle_seen = !busy;
      screen->idle_submit_serial = serial;
   }
   mtx_unlock(&screen->mutex);
   return busy;
}

/* The mask of the CPUs with the highest cpu_capacity, if the CPUs differ
 * (big.LITTLE); 0 if they are all alike or capacities are not reported.
 */
static uint32_t native_fast_cpus(void)
{
   unsigned capacity[32], count = 0, highest = 0;
   for (; count < ARRAY_SIZE(capacity); count++) {
      char path[64];
      snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%u/cpu_capacity", count);
      FILE *file = fopen(path, "r");
      if (!file)
         break;
      if (fscanf(file, "%u", &capacity[count]) != 1)
         capacity[count] = 0;
      fclose(file);
      highest = MAX2(highest, capacity[count]);
   }
   uint32_t mask = 0;
   for (unsigned cpu = 0; cpu < count; cpu++) {
      if (capacity[cpu] == highest)
         mask |= 1u << cpu;
   }
   return highest && mask != BITFIELD_MASK(count) ? mask : 0;
}

static struct pipe_context *native_context_create(struct pipe_screen *base, void *priv, unsigned flags)
{
   native_boost_thread(false);
   struct native_context *ctx = calloc(1, sizeof(*ctx));
   if (!ctx)
      return NULL;
   memset(&ctx->polygon_stipple, 0xff, sizeof(ctx->polygon_stipple));
   struct native_sampler_bindings *const stages[] = {
      &ctx->vertex_samplers, &ctx->tcs_samplers, &ctx->tes_samplers,
      &ctx->geometry_samplers, &ctx->fragment_samplers, &ctx->compute_samplers,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(stages); i++)
      stages[i]->empty_textures = BITFIELD_MASK(PVR_NATIVE_SAMPLERS);
   ctx->base.screen = base;
   ctx->base.priv = priv;
   if ((flags & PIPE_CONTEXT_HIGH_PRIORITY) && (base->caps.context_priority_mask & PIPE_CONTEXT_PRIORITY_HIGH))
      ctx->priority = NATIVE_PRIORITY_HIGH;
   else if (flags & PIPE_CONTEXT_LOW_PRIORITY)
      ctx->priority = NATIVE_PRIORITY_LOW;
   ctx->base.destroy = native_context_destroy;
   ctx->sample_mask = UINT32_MAX;
   ctx->base.set_framebuffer_state = native_set_framebuffer;
   ctx->base.clear = native_clear;
   ctx->base.flush = native_flush;
   ctx->base.fence_server_sync = native_fence_server_sync;
#ifdef HAVE_POWERVR
   if (((struct native_screen *)base)->signaled_sync)
      ctx->base.create_fence_fd = native_create_fence_fd;
#endif
   ctx->queries_enabled = true;
   ctx->base.create_query = native_create_query;
   ctx->base.begin_query = native_begin_query;
   ctx->base.end_query = native_end_query;
   ctx->base.get_query_result = native_get_query_result;
   ctx->base.destroy_query = native_destroy_query;
   ctx->base.set_active_query_state = native_set_active_query_state;
   ctx->base.render_condition = native_set_render_condition;
   ctx->base.flush_resource = native_flush_resource;
   ctx->base.invalidate_resource = native_invalidate_resource;
   ctx->base.flush_resource_for_present = native_flush_resource_for_present;
   ctx->base.draw_vbo = native_draw;
   ctx->base.create_stream_output_target = native_create_stream_output_target;
   ctx->base.stream_output_target_destroy = native_destroy_stream_output_target;
   ctx->base.set_stream_output_targets = native_set_stream_output_targets;
   ctx->base.stream_output_target_offset = native_stream_output_offset;
   ctx->base.create_vs_state = native_create_shader;
   ctx->base.create_fs_state = native_create_fs;
   ctx->base.create_gs_state = native_create_shader;
   ctx->base.create_tcs_state = native_create_shader;
   ctx->base.create_tes_state = native_create_shader;
   ctx->base.bind_tcs_state = native_bind_tcs;
   ctx->base.bind_tes_state = native_bind_tes;
   ctx->base.delete_tcs_state = native_delete_shader;
   ctx->base.delete_tes_state = native_delete_shader;
   ctx->base.set_patch_vertices = native_set_patch_vertices;
   ctx->patch_vertices = 3;
   ctx->base.bind_vs_state = native_bind_vs;
   ctx->base.bind_fs_state = native_bind_fs;
   ctx->base.bind_gs_state = native_bind_gs;
   ctx->base.delete_vs_state = native_delete_shader;
   ctx->base.delete_fs_state = native_delete_fs;
   ctx->base.delete_gs_state = native_delete_shader;
   ctx->base.create_vertex_elements_state = native_create_elements;
   ctx->base.bind_vertex_elements_state = native_bind_elements;
   ctx->base.delete_vertex_elements_state = native_delete_elements;
   ctx->base.set_vertex_buffers = native_set_vertex_buffers;
   ctx->base.create_depth_stencil_alpha_state = native_create_dsa;
   ctx->base.bind_depth_stencil_alpha_state = native_bind_dsa;
   ctx->base.delete_depth_stencil_alpha_state = native_delete_dsa;
   ctx->base.create_rasterizer_state = native_create_rasterizer;
   ctx->base.bind_rasterizer_state = native_bind_rasterizer;
   ctx->base.delete_rasterizer_state = native_delete_rasterizer;
   ctx->base.set_viewport_states = native_set_viewport;
   ctx->base.set_scissor_states = native_set_scissor;
   ctx->base.create_blend_state = native_create_blend;
   ctx->base.bind_blend_state = native_bind_blend;
   ctx->base.delete_blend_state = native_delete_blend;
   ctx->base.set_blend_color = native_set_blend_color;
   ctx->base.set_stencil_ref = native_set_stencil_ref;
   ctx->base.set_polygon_stipple = native_set_polygon_stipple;
   ctx->base.set_sample_mask = native_set_sample_mask;
   ctx->base.set_min_samples = native_set_min_samples;
   ctx->base.get_sample_position = native_get_sample_position;
   ctx->base.set_constant_buffer = native_set_constants;
   ctx->base.set_shader_buffers = native_set_shader_buffers;
   ctx->base.set_shader_images = native_set_shader_images;
   ctx->base.create_compute_state = native_create_compute_state;
   ctx->base.bind_compute_state = native_bind_compute_state;
   ctx->base.delete_compute_state = native_delete_compute_state;
   ctx->base.launch_grid = native_launch_grid;
   ctx->base.memory_barrier = native_memory_barrier;
   ctx->base.texture_barrier = native_memory_barrier;
   ctx->base.create_sampler_state = native_create_sampler;
   ctx->base.bind_sampler_states = native_bind_samplers;
   ctx->base.delete_sampler_state = native_delete_sampler;
   ctx->base.create_sampler_view = native_create_sampler_view;
   ctx->base.sampler_view_destroy = native_sampler_view_destroy;
   ctx->base.sampler_view_release = u_default_sampler_view_release;
   ctx->base.set_sampler_views = native_set_sampler_views;
   ctx->base.buffer_map = native_texture_map;
   ctx->base.buffer_unmap = native_texture_unmap;
   ctx->base.texture_map = native_texture_map;
   ctx->base.texture_unmap = native_texture_unmap;
   ctx->base.transfer_flush_region = native_transfer_flush_region;
   ctx->base.resource_copy_region = native_resource_copy_region;
   ctx->base.blit = native_blit;
   ctx->base.generate_mipmap = native_generate_mipmap;
   ctx->base.resource_release = u_default_resource_release;
   ctx->base.get_device_reset_status = native_get_reset_status;
#ifdef HAVE_POWERVR
   ctx->base.stream_uploader = u_upload_create_default(&ctx->base);
   if (!ctx->base.stream_uploader) {
      free(ctx);
      return NULL;
   }
   ctx->base.const_uploader = ctx->base.stream_uploader;
   ctx->base.buffer_subdata = u_default_buffer_subdata;
   ctx->base.texture_subdata = u_default_texture_subdata;
#endif
   /* Experimental: run the driver in a threaded context (PVR_THREADED=1). */
   struct native_screen *screen = (struct native_screen *)base;
   if (!(flags & PIPE_CONTEXT_COMPUTE_ONLY) && debug_get_bool_option("PVR_THREADED", false)) {
      struct pipe_context *threaded =
         threaded_context_create(&ctx->base, &screen->transfer_pool, native_replace_buffer_storage,
                                 &(struct threaded_context_options){
                                    .is_resource_busy = native_is_resource_busy,
                                    .can_generate_mipmap = native_can_generate_mipmap,
                                    .direct_buffer_subdata = true,
                                 }, NULL);
      /* The driver thread does this driver's CPU work for the application
       * thread. On CPUs of different capacity, keep it on the fastest ones,
       * where it can keep up; the scheduler still chooses among them.
       */
      if (threaded && threaded != &ctx->base && screen->fast_cpus &&
          debug_get_bool_option("PVR_TC_FAST_CPUS", true))
         util_set_thread_affinity(threaded_context(threaded)->queue.threads[0],
                                  &screen->fast_cpus, NULL, 32);
      return threaded;
   }
   return &ctx->base;
}

static void native_screen_destroy(struct pipe_screen *base)
{
   struct native_screen *screen = (struct native_screen *)base;
   native_finish_draws_locked(screen);
   native_compute_fini(screen);
   slab_destroy_parent(&screen->transfer_pool);
   free(screen->idle_buffer_transfer);
   native_compute_free_buffer(screen, &screen->idle_timestamp_page);
   native_compute_free_buffer(screen, &screen->box_cache.bo);
   native_compute_free_buffer(screen, &screen->filter_cache.bo);
   if (screen->channel_cache.image) {
      native_compute_free_buffer(screen, &screen->channel_cache.image->bo);
      free(screen->channel_cache.image);
   }
   native_compute_free_buffer(screen, &screen->vertex_spill.bo);
   native_compute_free_buffer(screen, &screen->fragment_spill.bo);
   native_compute_free_buffer(screen, &screen->geometry_spill.bo);
   native_compute_free_buffer(screen, &screen->vertex_scratch.bo);
   native_compute_free_buffer(screen, &screen->geometry_scratch.bo);
   native_compute_free_buffer(screen, &screen->fragment_scratch.bo);
   native_render_fini(screen);
   struct native_snapshot_classifier *classifier = &screen->snapshot.classifier;
   native_compute_free_buffer(screen, &classifier->map);
   ralloc_free(classifier->shader);
   free(classifier->runs);
   struct native_constant_filter_pass *pass = screen->snapshot.constant_pass;
   if (pass) {
      native_discard_shader_variants(&pass->ctx, NULL);
      ralloc_free((void *)pass->ctx.vs);
      ralloc_free((void *)pass->ctx.fs);
      pvr_native_bo_destroy(screen->fd, screen->vm, &pass->vertex.bo);
      free(pass);
   }
   struct native_snapshot_coverage *coverage = screen->snapshot.coverage;
   if (coverage) {
      native_discard_shader_variants(&coverage->ctx, NULL);
      ralloc_free((void *)coverage->ctx.vs);
      ralloc_free((void *)coverage->ctx.fs);
      pvr_native_bo_destroy(screen->fd, screen->vm, &coverage->vertex.bo);
      free(coverage);
   }
   ralloc_free(screen->compiler);
   disk_cache_destroy(screen->disk_cache);
   if (screen->transfer)
      pvr_native_ioctl(screen->fd, DRM_IOCTL_PVR_DESTROY_CONTEXT,
                       &(struct drm_pvr_ioctl_destroy_context_args){.handle = screen->transfer});
   if (screen->sync)
      pvr_native_ioctl(screen->fd, DRM_IOCTL_SYNCOBJ_DESTROY,
                       &(struct drm_syncobj_destroy){.handle = screen->sync});
   if (screen->signaled_sync)
      pvr_native_ioctl(screen->fd, DRM_IOCTL_SYNCOBJ_DESTROY,
                       &(struct drm_syncobj_destroy){.handle = screen->signaled_sync});
   native_destroy_copy_slots(screen);
   pvr_native_bo_destroy(screen->fd, screen->vm, &screen->pds);
   pvr_native_bo_destroy(screen->fd, screen->vm, &screen->usc);
   pvr_native_bo_destroy(screen->fd, screen->vm, &screen->copy_pds);
   pvr_native_bo_destroy(screen->fd, screen->vm, &screen->copy_usc);
   pvr_native_bo_destroy(screen->fd, screen->vm, &screen->mip_pds);
   pvr_native_bo_destroy(screen->fd, screen->vm, &screen->mip_usc);
   pvr_native_bo_destroy(screen->fd, screen->vm, &screen->color_scratch);
   pvr_native_bo_destroy(screen->fd, screen->vm, &screen->snapshot.bo);
   for (unsigned i = 0; i < ARRAY_SIZE(screen->idle_upload); i++) {
      if (screen->idle_upload[i].bo.handle && screen->idle_upload[i].fence_fd >= 0)
         close(screen->idle_upload[i].fence_fd);
      pvr_native_bo_destroy(screen->fd, screen->vm, &screen->idle_upload[i].bo);
   }
   if (util_queue_is_initialized(&screen->texture_clear_queue))
      util_queue_destroy(&screen->texture_clear_queue);
   for (unsigned i = 0; i < ARRAY_SIZE(screen->retired_textures); i++) {
      struct native_retired_texture *retired = &screen->retired_textures[i];
      if (retired->bo.handle) {
         native_free_texture_clear(retired->clear);
         if (retired->fence_fd >= 0)
            close(retired->fence_fd);
         pvr_native_bo_destroy(screen->fd, screen->vm, &retired->bo);
      }
   }
   free(screen->vertex_cache.cull);
   for (unsigned i = 0; i < ARRAY_SIZE(screen->culled_indices); i++)
      pvr_native_bo_destroy(screen->fd, screen->vm, &screen->culled_indices[i]);
   pvr_native_bo_destroy(screen->fd, screen->vm, &screen->vertex_cache.bo);
   if (screen->vm)
      pvr_native_ioctl(screen->fd, DRM_IOCTL_PVR_DESTROY_VM_CONTEXT,
                       &(struct drm_pvr_ioctl_destroy_vm_context_args){.handle = screen->vm});
   util_vma_heap_finish(&screen->general);
   if (screen->heaps[DRM_PVR_HEAP_VIS_TEST].size)
      util_vma_heap_finish(&screen->visibility);
   mtx_destroy(&screen->mutex);
#ifdef HAVE_POWERVR
   if (screen->ro)
      screen->ro->destroy(screen->ro);
#endif
   close(screen->fd);
   free(screen);
}

static struct disk_cache *
native_get_disk_shader_cache(struct pipe_screen *base)
{
   return ((struct native_screen *)base)->disk_cache;
}

struct pipe_screen *pvr_native_create_screen(int fd)
{
   struct drm_pvr_dev_query_gpu_info gpu;
   struct drm_pvr_heap heaps[DRM_PVR_HEAP_COUNT] = {0};
   if (pvr_native_drm_info(fd, &gpu, heaps) || gpu.gpu_id != UINT64_C(0x00240038006800b7))
      return NULL;
   for (unsigned i = DRM_PVR_HEAP_GENERAL; i <= DRM_PVR_HEAP_USC_CODE; i++) {
      if (heaps[i].page_size_log2 != 12 || heaps[i].size < program_offset + page_size)
         return NULL;
   }
   struct native_screen *screen = calloc(1, sizeof(*screen));
   if (!screen)
      return NULL;
   screen->fd = fcntl(fd, F_DUPFD_CLOEXEC, 0);
   if (screen->fd < 0 || mtx_init(&screen->mutex, mtx_plain) != thrd_success) {
      if (screen->fd >= 0)
         close(screen->fd);
      free(screen);
      return NULL;
   }
   uint64_t physical_memory;
   if (os_get_total_physical_memory(&physical_memory))
      screen->texture_cache_limit = MIN2(physical_memory / 32, native_texture_cache_max);
   const struct drm_pvr_heap *general = &heaps[DRM_PVR_HEAP_GENERAL];
   util_vma_heap_init(&screen->general, general->base + page_size, general->size - page_size);
#ifdef HAVE_POWERVR
   list_inithead(&screen->shared_bos);
   struct drm_pvr_ioctl_dev_query_args publish_query = {
      .type = DRM_PVR_DEV_QUERY_EXPEJ_PUBLISH_SYNCOBJ,
   };
   screen->can_publish_syncobj =
      !pvr_native_ioctl(screen->fd, DRM_IOCTL_PVR_DEV_QUERY, &publish_query);
#endif
   memcpy(screen->heaps, heaps, sizeof(heaps));
   const struct drm_pvr_heap *visibility = &heaps[DRM_PVR_HEAP_VIS_TEST];
   if (visibility->size)
      util_vma_heap_init(&screen->visibility, visibility->base + page_size, visibility->size - page_size);
   if (pvr_device_info_init(&screen->info, gpu.gpu_id))
      goto fail;
   struct drm_pvr_dev_query_runtime_info runtime = {0};
   struct drm_pvr_ioctl_dev_query_args query = {
      .type = DRM_PVR_DEV_QUERY_RUNTIME_INFO_GET, .pointer = (uintptr_t)&runtime, .size = sizeof(runtime),
   };
   if (!pvr_native_ioctl(screen->fd, DRM_IOCTL_PVR_DEV_QUERY, &query))
      screen->compute_local_mem_dwords = runtime.cdm_max_local_mem_size_regs;
   screen->compiler = pco_ctx_create(&screen->info, NULL);
   if (!screen->compiler)
      goto fail;
   pco_ctx_enable_compile_queue(screen->compiler);
   pco_ctx_setup_usclib(screen->compiler, pco_usclib_0_nir, sizeof(pco_usclib_0_nir));

   struct drm_pvr_ioctl_create_vm_context_args vm = {0};
   if (pvr_native_ioctl(screen->fd, DRM_IOCTL_PVR_CREATE_VM_CONTEXT, &vm))
      goto fail;
   screen->vm = vm.handle;
   struct drm_pvr_ioctl_create_context_args transfer = {
      .type = DRM_PVR_CTX_TYPE_TRANSFER_FRAG, .priority = DRM_PVR_CTX_PRIORITY_NORMAL,
      .vm_context_handle = screen->vm,
   };
   if (pvr_native_ioctl(screen->fd, DRM_IOCTL_PVR_CREATE_CONTEXT, &transfer))
      goto fail;
   screen->transfer = transfer.handle;
   struct drm_syncobj_create sync = {0};
   if (pvr_native_ioctl(screen->fd, DRM_IOCTL_SYNCOBJ_CREATE, &sync))
      goto fail;
   screen->sync = sync.handle;

   uint64_t pds = heaps[DRM_PVR_HEAP_PDS_CODE_DATA].base + program_offset;
   uint64_t usc = heaps[DRM_PVR_HEAP_USC_CODE].base + program_offset;
   uint64_t flags = DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS;
   if (pvr_native_bo_create(screen->fd, screen->vm, pds, page_size, flags, &screen->pds) ||
       pvr_native_bo_create(screen->fd, screen->vm, usc, page_size, flags, &screen->usc))
      goto fail;
   pvr_native_upload_clear_program(screen->pds.map, screen->usc.map);

   slab_create_parent(&screen->transfer_pool, sizeof(struct native_transfer), 16);
   screen->fast_cpus = native_fast_cpus();
   screen->base.destroy = native_screen_destroy;
   screen->base.get_name = native_get_name;
#if HAVE_BUILD_ID && defined(ENABLE_SHADER_CACHE)
   const struct build_id_note *build = build_id_find_nhdr_for_addr(pvr_native_create_screen);
   if (build && build_id_length(build) == BUILD_ID_EXPECTED_HASH_LENGTH) {
      char id[2 * BUILD_ID_EXPECTED_HASH_LENGTH + 1];
      _mesa_sha1_format(id, build_id_data(build));
      screen->disk_cache = disk_cache_create(NATIVE_GPU_NAME " (native)", id, 0);
      screen->base.get_disk_shader_cache = native_get_disk_shader_cache;
   }
#endif
   screen->base.get_vendor = native_get_vendor;
   screen->base.get_device_vendor = native_get_device_vendor;
   screen->base.get_screen_fd = native_get_screen_fd;
   screen->base.is_format_supported = native_is_format_supported;
   screen->base.resource_create = native_resource_create;
   screen->base.resource_destroy = native_resource_destroy;
   screen->base.set_damage_region = native_set_damage_region;
   screen->base.context_create = native_context_create;
   screen->base.fence_reference = native_fence_reference;
   screen->base.fence_finish = native_fence_finish;
#ifdef HAVE_POWERVR
   struct drm_syncobj_create signaled = {.flags = DRM_SYNCOBJ_CREATE_SIGNALED};
   if (!pvr_native_ioctl(screen->fd, DRM_IOCTL_SYNCOBJ_CREATE, &signaled)) {
      screen->signaled_sync = signaled.handle;
      screen->base.fence_get_fd = native_fence_get_fd;
   }
   screen->base.resource_from_handle = native_resource_from_handle;
   screen->base.resource_get_handle = native_resource_get_handle;
   screen->base.resource_get_param = native_resource_get_param;
   screen->base.resource_create_with_modifiers = native_resource_create_with_modifiers;
   screen->base.query_dmabuf_modifiers = native_query_dmabuf_modifiers;
   screen->base.is_dmabuf_modifier_supported = native_is_dmabuf_modifier_supported;
   u_init_pipe_screen_caps(&screen->base, 0);
   struct pipe_caps *caps = (struct pipe_caps *)&screen->base.caps;
   caps->accelerated = true;
   caps->context_priority_mask = PIPE_CONTEXT_PRIORITY_LOW | PIPE_CONTEXT_PRIORITY_MEDIUM;
   /* Probe the actual KMD privilege policy on this file. EGL masks requests
    * the driver cannot honour and reports the priority applied at creation. */
   transfer.priority = DRM_PVR_CTX_PRIORITY_HIGH;
   if (!pvr_native_ioctl(screen->fd, DRM_IOCTL_PVR_CREATE_CONTEXT, &transfer)) {
      pvr_native_ioctl(screen->fd, DRM_IOCTL_PVR_DESTROY_CONTEXT,
                       &(struct drm_pvr_ioctl_destroy_context_args){.handle = transfer.handle});
      caps->context_priority_mask |= PIPE_CONTEXT_PRIORITY_HIGH;
   }
   caps->device_reset_status_query = true;
   /* Robust vertex fetch does not bound the size of a draw submitted for
    * attributes outside their buffers. Keep caller-side validation active. */
   caps->robust_buffer_access_behavior = false;

   caps->image_store_formatted = true;
   caps->anisotropic_filter = true;
   caps->max_texture_anisotropy = 16.0f;
   caps->native_fence_fd = screen->signaled_sync != 0;
   caps->draw_indirect = true;
   caps->max_texture_gather_components = 4;
   caps->texture_gather_offsets = true;
   caps->min_texture_gather_offset = -8;
   caps->max_texture_gather_offset = 7;
   caps->framebuffer_no_attachment = true;
   caps->texture_multisample = true;
   caps->sample_shading = true;
   caps->shader_sample_variables = true;
   caps->texture_buffer_objects = true;
   caps->cube_map_array = true;
   caps->copy_between_compressed_and_plain_formats = true;
   caps->texture_buffer_offset_alignment = native_texel_buffer_alignment;
   caps->max_texel_buffer_elements = native_texel_buffer_elements;
   caps->compute = true;
   caps->shader_buffer_offset_alignment = sizeof(uint32_t);
   caps->max_shader_buffer_size = INT_MAX;
   caps->occlusion_query = visibility->size != 0;
   caps->conditional_render = caps->occlusion_query;
   /* Keep polygon boundaries available to the unfilled draw stage. */
   caps->supported_prim_modes = native_hw_prims | native_legacy_prims |
                                BITFIELD_BIT(MESA_PRIM_PATCHES);
   caps->supported_prim_modes_with_restart = native_restart_prims | native_split_restart_prims;
   caps->primitive_restart = true;
   caps->primitive_restart_fixed_index = true;
   caps->vs_instanceid = true;
   caps->vertex_element_instance_divisor = true;
   /* Alpha testing uses the state tracker's shader lowering. */
   caps->alpha_test = false;
   caps->clip_planes = 0;
   caps->flatshade = false;
   caps->quads_follow_provoking_vertex_convention = true;
   caps->two_sided_color = false;
   caps->texture_shadow_map = true;
   caps->texture_swizzle = true;
   caps->seamless_cube_map = true;
   caps->texture_half_float_linear = true;
   caps->fragment_shader_texture_lod = true;
   caps->dest_surface_srgb_control = true;
   caps->mixed_framebuffer_sizes = true;
   caps->npot_textures = true;
   caps->blend_equation_separate = true;
   caps->blend_equation_advanced = true;
   caps->indep_blend_enable = true;
   caps->indep_blend_func = true;
   /* NIR combines the two shader outputs for the first color target. */
   caps->max_dual_source_render_targets = 1;
   caps->max_texture_2d_size = 8192;
   caps->max_texture_lod_bias = 4095.0f / 256;
   caps->max_texture_3d_levels = native_texture_3d_levels;
   caps->max_texture_cube_levels = 14;
   caps->max_texture_array_layers = PVR_NATIVE_TEXTURE_ARRAY_LAYERS;
   caps->max_render_targets = PVR_NATIVE_COLOR_ATTACHMENTS;
   caps->glsl_feature_level = 330;
   caps->glsl_feature_level_compatibility = 150;
   caps->query_timestamp = native_get_timestamp(&screen->base) != 0;
   if (caps->query_timestamp)
      screen->base.get_timestamp = native_get_timestamp;
   /* The vertex export carries unclamped FP32 values. The state tracker
    * lowers optional legacy color clamping into the shaders. */
   caps->vertex_color_unclamped = true;
   caps->essl_feature_level = 320;
   caps->glsl_tess_levels_as_inputs = true;
   caps->max_shader_patch_varyings = MAX_VARYING;
   caps->max_stream_output_buffers = PIPE_MAX_SO_BUFFERS;
   caps->max_stream_output_separate_components = 4;
   caps->max_stream_output_interleaved_components = 64;
   caps->stream_output_pause_resume = true;
   caps->stream_output_interleave_buffers = true;
   caps->max_viewports = 1;
   caps->max_varyings = 16;
   caps->min_point_size = PVR_POINT_SIZE_RANGE_MIN;
   caps->max_point_size = PVR_POINT_SIZE_RANGE_MAX;
   caps->point_size_granularity = PVR_POINT_SIZE_GRANULARITY;
   caps->min_line_width = PVR_LINE_WIDTH_MIN;
   caps->max_line_width = PVR_LINE_WIDTH_MAX;
   caps->min_line_width_aa = PVR_LINE_WIDTH_MIN;
   caps->max_line_width_aa = PVR_LINE_WIDTH_MAX;
   caps->line_width_granularity = PVR_LINE_WIDTH_GRANULARITY;
   caps->texture_transfer_modes = PIPE_TEXTURE_TRANSFER_DEFAULT;
   caps->generate_mipmap = true;
   caps->mixed_color_depth_bits = true;
   caps->fs_coord_origin_upper_left = true;
   caps->fs_coord_pixel_center_half_integer = true;
   caps->fs_face_is_integer_sysval = true;
   caps->clip_halfz = true;
   caps->depth_clip_disable = true;
   caps->vertex_input_alignment = PIPE_VERTEX_INPUT_ALIGNMENT_4BYTE;
   caps->max_vertex_buffers = PVR_NATIVE_VERTEX_STREAMS;
   caps->prefer_immutable_client_vertex_buffers = true;
   caps->max_vertex_attrib_stride = 2048;
   caps->max_constant_buffer_size = PVR_NATIVE_UBO_MAX_BYTES;
   caps->constant_buffer_offset_alignment = sizeof(uint32_t);
   screen->nir_options = *pco_nir_options();
   /* The TCS backend addresses its patch storage by vertex and output slot.
    * Keep both indices through linking and program interface reflection.
    */
   screen->nir_options.support_indirect_outputs |= BITFIELD_BIT(MESA_SHADER_TESS_CTRL);
   /* Preserve both color sources through I/O vectorization before blending. */
   screen->nir_options.io_options |= nir_io_use_frag_result_dual_src_blend;
   screen->nir_options.lower_uniforms_to_ubo = true;
   screen->nir_options.lower_ffract = false;
   screen->base.nir_options[MESA_SHADER_VERTEX] = &screen->nir_options;
   screen->base.nir_options[MESA_SHADER_FRAGMENT] = &screen->nir_options;
   screen->base.nir_options[MESA_SHADER_COMPUTE] = &screen->nir_options;
   screen->base.nir_options[MESA_SHADER_TESS_CTRL] = &screen->nir_options;
   screen->base.nir_options[MESA_SHADER_TESS_EVAL] = &screen->nir_options;
   struct pipe_compute_caps *compute = (struct pipe_compute_caps *)&screen->base.compute_caps;
   *compute = (struct pipe_compute_caps){
      .address_bits = 40, .grid_dimension = 3,
      .max_grid_size = {65535, 65535, 65535}, .max_block_size = {128, 128, 64},
      .max_threads_per_block = 128, .max_local_size = 16 * 1024,
   };
   struct pipe_shader_caps *cs = (struct pipe_shader_caps *)&screen->base.shader_caps[MESA_SHADER_COMPUTE];
   *cs = (struct pipe_shader_caps){
      .max_instructions = 8192, .max_alu_instructions = 8192,
      .max_temps = 248, .max_const_buffer0_size = PVR_NATIVE_UBO_MAX_BYTES,
      .max_const_buffers = PVR_NATIVE_UBO_COUNT + 1,
      .max_shader_buffers = PVR_NATIVE_SSBO_COUNT,
      .max_shader_images = PVR_NATIVE_IMAGES,
      .max_texture_samplers = PVR_NATIVE_SAMPLERS, .max_sampler_views = PVR_NATIVE_SAMPLERS,
      .indirect_const_addr = true, .integers = true,
      .supported_irs = (1 << PIPE_SHADER_IR_NIR) | (1 << PIPE_SHADER_IR_TGSI),
   };
   struct pipe_shader_caps *vs = (struct pipe_shader_caps *)&screen->base.shader_caps[MESA_SHADER_VERTEX];
   struct pipe_shader_caps *fs = (struct pipe_shader_caps *)&screen->base.shader_caps[MESA_SHADER_FRAGMENT];
   *vs = (struct pipe_shader_caps){
      .max_instructions = 8192, .max_alu_instructions = 8192,
      .max_tex_instructions = 8192, .max_tex_indirections = 8192,
      .max_texture_samplers = PVR_NATIVE_SAMPLERS,
      .max_sampler_views = PVR_NATIVE_SAMPLERS,
      .max_shader_buffers = PVR_NATIVE_SSBO_COUNT,
      .max_shader_images = PVR_NATIVE_IMAGES,
      .max_inputs = PVR_NATIVE_VERTEX_STREAMS,
      .max_outputs = 17, .max_temps = 248,
      .max_const_buffer0_size = PVR_NATIVE_VERTEX_DEFAULT_DWORDS * sizeof(uint32_t),
      .max_const_buffers = 1 + PVR_NATIVE_UBO_COUNT,
      .indirect_const_addr = true,
      .supported_irs = 1 << PIPE_SHADER_IR_NIR, .integers = true,
   };
   screen->base.nir_options[MESA_SHADER_GEOMETRY] = &screen->nir_options;
   struct pipe_shader_caps *gs = (struct pipe_shader_caps *)&screen->base.shader_caps[MESA_SHADER_GEOMETRY];
   *gs = *vs;
   gs->max_outputs = PVR_NATIVE_SMOOTH_COMPONENTS / 4;
   gs->max_shader_buffers = 0;
   gs->max_shader_images = 0;
   caps->max_geometry_output_vertices = 256;
   caps->max_geometry_total_output_components = 1024;
   caps->max_gs_invocations = 32;
   *fs = (struct pipe_shader_caps){
      .max_instructions = 8192, .max_alu_instructions = 8192,
      .max_tex_instructions = 8192, .max_tex_indirections = 8192,
      .max_texture_samplers = PVR_NATIVE_SAMPLERS,
      .max_sampler_views = PVR_NATIVE_SAMPLERS,
      .max_shader_buffers = PVR_NATIVE_SSBO_COUNT,
      .max_shader_images = PVR_NATIVE_IMAGES,
      .max_const_buffer0_size = PVR_NATIVE_FRAGMENT_DEFAULT_DWORDS * sizeof(uint32_t),
      .max_const_buffers = 1 + PVR_NATIVE_UBO_COUNT,
      .indirect_const_addr = true,
      .max_inputs = PVR_NATIVE_SMOOTH_COMPONENTS / 4, .max_outputs = 1, .max_temps = 248,
      .supported_irs = 1 << PIPE_SHADER_IR_NIR, .integers = true,
   };
   struct pipe_shader_caps *tcs = (struct pipe_shader_caps *)&screen->base.shader_caps[MESA_SHADER_TESS_CTRL];
   struct pipe_shader_caps *tes = (struct pipe_shader_caps *)&screen->base.shader_caps[MESA_SHADER_TESS_EVAL];
   *tcs = *tes = *vs;
   tcs->max_inputs = tes->max_inputs = 32;
   tcs->max_outputs = tes->max_outputs = 32;
   tcs->max_shader_buffers = PVR_NATIVE_TESS_INPUT_INDEX;
   tes->max_shader_buffers = PVR_NATIVE_TESS_OFFSETS;
   tcs->max_shader_images = tes->max_shader_images = 0;

#endif
   return &screen->base;

fail:
   native_screen_destroy(&screen->base);
   return NULL;
}

#ifdef HAVE_POWERVR
struct pipe_screen *pvr_native_create_screen_renderonly(int fd, struct renderonly *ro)
{
   struct pipe_screen *base = pvr_native_create_screen(fd);
   if (base)
      ((struct native_screen *)base)->ro = ro;
   return base;
}
#endif
