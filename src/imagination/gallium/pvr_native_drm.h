/* SPDX-License-Identifier: MIT */
/* Copyright (c) 2026 Shawn Chain */
#ifndef PVR_NATIVE_DRM_H
#define PVR_NATIVE_DRM_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "drm-uapi/pvr_drm.h"

struct pvr_native_bo {
   uint64_t address;
   size_t size;
   uint32_t handle;
   void *map;
};

struct pvr_native_fw_stream {
   const void *data;
   uint32_t bytes;
};

struct pvr_native_free_list {
   struct pvr_native_bo bo;
   uint32_t handle, max_pages;
};

struct pvr_native_rt {
   struct pvr_native_free_list local;
   struct pvr_native_bo vheap, tpc, mlist, regions;
   uint32_t handle;
};

struct pvr_native_render_context {
   struct pvr_native_bo general, pds, usc;
   uint32_t handle;
};

struct pvr_native_render_static {
   struct pvr_native_bo general, pds, usc;
};

/* Return zero or a negative errno. The caller owns the render FD and VM. */
int pvr_native_ioctl(int fd, unsigned long request, void *data);
/* Counts job submissions through pvr_native_ioctl() in this process. */
uint64_t pvr_native_submit_serial(void);
int pvr_native_drm_info(int fd, struct drm_pvr_dev_query_gpu_info *gpu,
                        struct drm_pvr_heap heaps[DRM_PVR_HEAP_COUNT]);
int pvr_native_bo_create(int fd, uint32_t vm, uint64_t address, size_t size,
                         uint64_t flags, struct pvr_native_bo *bo);
int pvr_native_bo_destroy(int fd, uint32_t vm, struct pvr_native_bo *bo);
int pvr_native_free_list_create(int fd, uint32_t vm, uint64_t *next_address,
                                uint32_t initial, uint32_t maximum,
                                uint32_t grow, uint32_t threshold,
                                struct pvr_native_free_list *list);
int pvr_native_free_list_destroy(int fd, uint32_t vm, struct pvr_native_free_list *list);

/* Single layer, BXM-4-64 simple parameter format version 2. The caller
 * reserves a nonoverlapping interval in the General heap and owns global.
 */
int pvr_native_rt_create(int fd, uint32_t vm, uint64_t *next_address, uint64_t address_limit,
                         unsigned width, unsigned height, unsigned samples, uint32_t local_pages,
                         const struct pvr_native_free_list *global, struct pvr_native_rt *rt);
int pvr_native_rt_destroy(int fd, uint32_t vm, struct pvr_native_rt *rt);

/* BXM-4-64 two-slot context state, with PCO shared-store and restore shaders.
 * The caller reserves 3 pages in General, 12 in PDS and one in USC.
 */
int pvr_native_render_context_create(int fd, uint32_t vm, int32_t priority, uint64_t general,
                                     uint64_t pds_base, uint32_t pds_offset,
                                     uint64_t usc_base, uint32_t usc_offset,
                                     const void *store, size_t store_size,
                                     const void *load, size_t load_size,
                                     struct pvr_native_render_context *ctx);
int pvr_native_render_context_destroy(int fd, uint32_t vm, struct pvr_native_render_context *ctx);

/* Device static areas for the pixel-event program, VDM sync and MCU fence. */
int pvr_native_render_static_create(int fd, uint32_t vm, const struct drm_pvr_heap heaps[DRM_PVR_HEAP_COUNT],
                                    struct pvr_native_render_static *data);
int pvr_native_render_static_destroy(int fd, uint32_t vm, struct pvr_native_render_static *data);

/* Submit one complete geometry/partial-render/fragment group. The caller
 * holds the context, dataset and buffers until the completion sync signals.
 */
int pvr_native_render_submit(int fd, uint32_t context, struct drm_pvr_hwrt_data_ref target,
                             const struct pvr_native_fw_stream streams[3], uint32_t fragment_flags,
                             uint32_t geometry_sync, uint32_t completion_sync);
enum { PVR_NATIVE_MAX_RENDER_WAITS = 32 };

int pvr_native_render_submit_after(int fd, uint32_t context, struct drm_pvr_hwrt_data_ref target,
                                   const struct pvr_native_fw_stream streams[3], uint32_t fragment_flags,
                                   uint32_t geometry_sync, uint32_t completion_sync, uint32_t previous_render,
                                   uint32_t fragment_wait, const uint32_t *external_waits, unsigned wait_count,
                                   bool external_fragment_only);

#endif
