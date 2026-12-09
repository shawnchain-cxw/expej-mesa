/* SPDX-License-Identifier: MIT */
/* Copyright (c) 2026 Shawn Chain */
#define _POSIX_C_SOURCE 200809L
#include "pvr_native_drm.h"

#include <errno.h>
#include <stdatomic.h>
#include <sys/ioctl.h>
#include <sys/mman.h>

static _Atomic uint64_t submit_serial;

int pvr_native_ioctl(int fd, unsigned long request, void *data)
{
   int ret;
   do {
      ret = ioctl(fd, request, data);
   } while (ret < 0 && errno == EINTR);
   if (request == DRM_IOCTL_PVR_SUBMIT_JOBS)
      atomic_fetch_add_explicit(&submit_serial, 1, memory_order_release);
   return ret < 0 ? -errno : 0;
}

uint64_t pvr_native_submit_serial(void)
{
   return atomic_load_explicit(&submit_serial, memory_order_acquire);
}

static uint64_t ceil_div(uint64_t value, uint64_t divisor)
{
   return (value + divisor - 1) / divisor;
}

static uint64_t align_up(uint64_t value, uint64_t alignment)
{
   return ceil_div(value, alignment) * alignment;
}

int pvr_native_drm_info(int fd, struct drm_pvr_dev_query_gpu_info *gpu,
                        struct drm_pvr_heap heaps[DRM_PVR_HEAP_COUNT])
{
   struct drm_pvr_ioctl_dev_query_args info = {
      .type = DRM_PVR_DEV_QUERY_GPU_INFO_GET,
      .size = sizeof(*gpu), .pointer = (uintptr_t)gpu,
   };
   int ret = pvr_native_ioctl(fd, DRM_IOCTL_PVR_DEV_QUERY, &info);
   if (ret)
      return ret;

   struct drm_pvr_dev_query_heap_info heap_query = {
      .heaps = DRM_PVR_OBJ_ARRAY(DRM_PVR_HEAP_COUNT, heaps),
   };
   info = (struct drm_pvr_ioctl_dev_query_args){
      .type = DRM_PVR_DEV_QUERY_HEAP_INFO_GET,
      .size = sizeof(heap_query), .pointer = (uintptr_t)&heap_query,
   };
   return pvr_native_ioctl(fd, DRM_IOCTL_PVR_DEV_QUERY, &info);
}

int pvr_native_bo_destroy(int fd, uint32_t vm, struct pvr_native_bo *bo)
{
   if (!bo->handle)
      return 0;

   if (bo->map) {
      if (munmap(bo->map, bo->size))
         return -errno;
      bo->map = NULL;
   }
   if (bo->address) {
      struct drm_pvr_ioctl_vm_unmap_args unmap = {
         .vm_context_handle = vm, .device_addr = bo->address, .size = bo->size,
      };
      int ret = pvr_native_ioctl(fd, DRM_IOCTL_PVR_VM_UNMAP, &unmap);
      if (ret)
         return ret;
      bo->address = 0;
   }
   struct drm_gem_close gem = { .handle = bo->handle };
   int ret = pvr_native_ioctl(fd, DRM_IOCTL_GEM_CLOSE, &gem);
   if (!ret)
      *bo = (struct pvr_native_bo){0};
   return ret;
}

int pvr_native_bo_create(int fd, uint32_t vm, uint64_t address, size_t size,
                         uint64_t flags, struct pvr_native_bo *bo)
{
   *bo = (struct pvr_native_bo){ .size = size };
   struct drm_pvr_ioctl_create_bo_args create = { .size = size, .flags = flags };
   int ret = pvr_native_ioctl(fd, DRM_IOCTL_PVR_CREATE_BO, &create);
   if (ret)
      return ret;
   bo->handle = create.handle;

   struct drm_pvr_ioctl_vm_map_args map = {
      .vm_context_handle = vm, .device_addr = address, .handle = bo->handle, .size = size,
   };
   ret = pvr_native_ioctl(fd, DRM_IOCTL_PVR_VM_MAP, &map);
   if (ret)
      goto error;
   bo->address = address;

   if (flags & DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS) {
      struct drm_pvr_ioctl_get_bo_mmap_offset_args offset = { .handle = bo->handle };
      ret = pvr_native_ioctl(fd, DRM_IOCTL_PVR_GET_BO_MMAP_OFFSET, &offset);
      if (ret)
         goto error;
      void *cpu = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, offset.offset);
      if (cpu == MAP_FAILED) {
         ret = -errno;
         goto error;
      }
      bo->map = cpu;
   }
   return 0;

error:
   pvr_native_bo_destroy(fd, vm, bo);
   return ret;
}

int pvr_native_free_list_create(int fd, uint32_t vm, uint64_t *next_address,
                                uint32_t initial, uint32_t maximum,
                                uint32_t grow, uint32_t threshold,
                                struct pvr_native_free_list *list)
{
   *list = (struct pvr_native_free_list){0};
   if (!initial || !maximum || initial > maximum || grow > maximum ||
       (grow ? initial == maximum : initial != maximum) ||
       ((initial | maximum | grow) & 3) || threshold > 100)
      return -EINVAL;

   size_t size = align_up((uint64_t)maximum * sizeof(uint32_t), 4096);
   uint64_t address = *next_address;
   int ret = pvr_native_bo_create(fd, vm, address, size,
      DRM_PVR_BO_BYPASS_DEVICE_CACHE | DRM_PVR_BO_PM_FW_PROTECT, &list->bo);
   if (ret)
      return ret;
   struct drm_pvr_ioctl_create_free_list_args args = {
      .free_list_gpu_addr = address, .initial_num_pages = initial, .max_num_pages = maximum,
      .grow_num_pages = grow, .grow_threshold = threshold, .vm_context_handle = vm,
   };
   ret = pvr_native_ioctl(fd, DRM_IOCTL_PVR_CREATE_FREE_LIST, &args);
   if (ret) {
      pvr_native_bo_destroy(fd, vm, &list->bo);
      return ret;
   }
   list->handle = args.handle;
   list->max_pages = maximum;
   *next_address += size;
   return 0;
}

int pvr_native_free_list_destroy(int fd, uint32_t vm, struct pvr_native_free_list *list)
{
   if (list->handle) {
      struct drm_pvr_ioctl_destroy_free_list_args args = {.handle = list->handle};
      int ret = pvr_native_ioctl(fd, DRM_IOCTL_PVR_DESTROY_FREE_LIST, &args);
      if (ret)
         return ret;
      list->handle = 0;
   }
   return pvr_native_bo_destroy(fd, vm, &list->bo);
}

int pvr_native_rt_destroy(int fd, uint32_t vm, struct pvr_native_rt *rt)
{
   if (rt->handle) {
      struct drm_pvr_ioctl_destroy_hwrt_dataset_args args = {.handle = rt->handle};
      int ret = pvr_native_ioctl(fd, DRM_IOCTL_PVR_DESTROY_HWRT_DATASET, &args);
      if (ret)
         return ret;
      rt->handle = 0;
   }
   struct pvr_native_bo *buffers[] = {&rt->regions, &rt->mlist, &rt->tpc, &rt->vheap};
   for (unsigned i = 0; i < sizeof(buffers) / sizeof(buffers[0]); i++) {
      int ret = pvr_native_bo_destroy(fd, vm, buffers[i]);
      if (ret)
         return ret;
   }
   return pvr_native_free_list_destroy(fd, vm, &rt->local);
}

int pvr_native_rt_create(int fd, uint32_t vm, uint64_t *next_address, uint64_t address_limit,
                         unsigned width, unsigned height, unsigned samples, uint32_t local_pages,
                         const struct pvr_native_free_list *global, struct pvr_native_rt *rt)
{
   *rt = (struct pvr_native_rt){0};
   if (!global->handle || !local_pages || !width || width > 8192 || !height || height > 8192 ||
       (samples != 1 && samples != 2 && samples != 4) || !*next_address || (*next_address & 4095) || *next_address >= address_limit)
      return -EINVAL;

   /* Four macrotiles per axis, each rounded to an even number of 16x16 tiles. */
   unsigned tile_x = ceil_div(width, 128) * 8 * (samples == 4 ? 2 : 1);
   unsigned tile_y = ceil_div(height, 128) * 8 * (samples > 1 ? 2 : 1);
   unsigned tpc_side = 1;
   while (tpc_side < tile_x || tpc_side < tile_y)
      tpc_side *= 2;
   uint32_t tpc_size = tpc_side * tpc_side / 4 * 8;
   uint32_t region_count = tile_x * tile_y / 4;
   uint32_t region_stride = align_up(region_count * 6, 64);

   uint64_t pages = (uint64_t)global->max_pages + local_pages;
   uint64_t pte = ceil_div(pages, 512);
   uint64_t pde = ceil_div(pte, 512);
   uint64_t pce = ceil_div(pde, 1024);
   uint32_t mlist_stride = align_up((pte + pde + pce) * 2 * 4, 4096);
   uint64_t local_size = align_up((uint64_t)local_pages * sizeof(uint32_t), 4096);
   const size_t sizes[] = {4096, align_up(tpc_size, 4096), mlist_stride * 2, align_up(region_stride * 2, 4096)};
   const uint64_t total = local_size + sizes[0] + sizes[1] + sizes[2] + sizes[3];
   if (total > address_limit - *next_address)
      return -ENOSPC;

   uint64_t address = *next_address;
   int ret = pvr_native_free_list_create(fd, vm, &address, local_pages, local_pages, 0, 0, &rt->local);
   if (ret)
      return ret;
   struct pvr_native_bo *buffers[] = {&rt->vheap, &rt->tpc, &rt->mlist, &rt->regions};
   for (unsigned i = 0; i < sizeof(buffers) / sizeof(buffers[0]); i++) {
      uint64_t flags = DRM_PVR_BO_BYPASS_DEVICE_CACHE;
      if (buffers[i] == &rt->mlist)
         flags |= DRM_PVR_BO_PM_FW_PROTECT;
      ret = pvr_native_bo_create(fd, vm, address, sizes[i], flags, buffers[i]);
      if (ret)
         goto error;
      address += sizes[i];
   }

   struct drm_pvr_ioctl_create_hwrt_dataset_args args = {
      .geom_data_args = {.tpc_dev_addr = rt->tpc.address, .tpc_size = tpc_size,
                         .vheap_table_dev_addr = rt->vheap.address},
      .free_list_handles = {[PVR_DRM_HWRT_FREE_LIST_LOCAL] = rt->local.handle,
                            [PVR_DRM_HWRT_FREE_LIST_GLOBAL] = global->handle},
      .width = width, .height = height, .samples = samples, .layers = 1,
      .region_header_size = region_count,
   };
   for (unsigned i = 0; i < 2; i++) {
      args.rt_data_args[i].pm_mlist_dev_addr = rt->mlist.address + i * mlist_stride;
      args.rt_data_args[i].region_header_dev_addr = rt->regions.address + i * region_stride;
   }
   ret = pvr_native_ioctl(fd, DRM_IOCTL_PVR_CREATE_HWRT_DATASET, &args);
   if (ret)
      goto error;
   rt->handle = args.handle;
   *next_address = address;
   return 0;

error:
   pvr_native_rt_destroy(fd, vm, rt);
   return ret;
}

int pvr_native_render_submit_after(int fd, uint32_t context, struct drm_pvr_hwrt_data_ref target,
                                   const struct pvr_native_fw_stream streams[3], uint32_t fragment_flags,
                                   uint32_t geometry_sync, uint32_t completion_sync, uint32_t previous_render,
                                   uint32_t fragment_wait, const uint32_t *external_waits, unsigned wait_count,
                                   bool external_fragment_only)
{
   if (wait_count > PVR_NATIVE_MAX_RENDER_WAITS || !context || !target.set_handle || target.data_index > 1 ||
       !geometry_sync || !completion_sync || geometry_sync == completion_sync ||
       (previous_render && (previous_render == geometry_sync || previous_render == completion_sync)) ||
       (fragment_flags & (~DRM_PVR_SUBMIT_JOB_FRAG_CMD_FLAGS_MASK | DRM_PVR_SUBMIT_JOB_FRAG_CMD_PARTIAL_RENDER)))
      return -EINVAL;

   struct drm_pvr_sync_op geom_syncs[PVR_NATIVE_MAX_RENDER_WAITS + 2];
   unsigned geom_count = 0;
   if (previous_render)
      geom_syncs[geom_count++] = (struct drm_pvr_sync_op){
         .handle = previous_render, .flags = DRM_PVR_SYNC_OP_FLAG_WAIT,
      };
   struct drm_pvr_sync_op raster_syncs[PVR_NATIVE_MAX_RENDER_WAITS + 3];
   unsigned raster_count = 0;
   raster_syncs[raster_count++] = (struct drm_pvr_sync_op){
      .handle = geometry_sync, .flags = DRM_PVR_SYNC_OP_FLAG_WAIT,
   };
   if (fragment_wait)
      raster_syncs[raster_count++] = (struct drm_pvr_sync_op){
         .handle = fragment_wait, .flags = DRM_PVR_SYNC_OP_FLAG_WAIT,
      };
   for (unsigned i = 0; i < wait_count; i++) {
      const struct drm_pvr_sync_op wait = {
         .handle = external_waits[i], .flags = DRM_PVR_SYNC_OP_FLAG_WAIT,
      };
      if (external_fragment_only)
         raster_syncs[raster_count++] = wait;
      else
         geom_syncs[geom_count++] = wait;
   }
   geom_syncs[geom_count++] = (struct drm_pvr_sync_op){
      .handle = geometry_sync, .flags = DRM_PVR_SYNC_OP_FLAG_SIGNAL,
   };
   /* Partial and final rendering both access the attachments. The final
    * fragment job inherits geometry ordering from its partial render. */
   raster_syncs[raster_count] = (struct drm_pvr_sync_op){
      .handle = completion_sync, .flags = DRM_PVR_SYNC_OP_FLAG_SIGNAL,
   };
   struct drm_pvr_obj_array syncs[] = {
      DRM_PVR_OBJ_ARRAY(geom_count, geom_syncs),
      DRM_PVR_OBJ_ARRAY(raster_count, raster_syncs),
      DRM_PVR_OBJ_ARRAY(raster_count, &raster_syncs[1]),
   };
   const uint32_t flags[] = {
      DRM_PVR_SUBMIT_JOB_GEOM_CMD_FIRST | DRM_PVR_SUBMIT_JOB_GEOM_CMD_LAST,
      fragment_flags | DRM_PVR_SUBMIT_JOB_FRAG_CMD_PARTIAL_RENDER |
         DRM_PVR_SUBMIT_JOB_FRAG_CMD_DISABLE_PIXELMERGE,
      fragment_flags,
   };
   struct drm_pvr_job jobs[3];
   for (unsigned i = 0; i < 3; i++) {
      if (!streams[i].data || ((uintptr_t)streams[i].data & 7) || streams[i].bytes < 8)
         return -EINVAL;
      jobs[i] = (struct drm_pvr_job){
         .type = i ? DRM_PVR_JOB_TYPE_FRAGMENT : DRM_PVR_JOB_TYPE_GEOMETRY,
         .context_handle = context, .hwrt = target, .flags = flags[i],
         .cmd_stream = (uintptr_t)streams[i].data, .cmd_stream_len = streams[i].bytes,
         .sync_ops = syncs[i],
      };
   }
   struct drm_pvr_ioctl_submit_jobs_args args = { .jobs = DRM_PVR_OBJ_ARRAY(3, jobs) };
   atomic_thread_fence(memory_order_release);
   return pvr_native_ioctl(fd, DRM_IOCTL_PVR_SUBMIT_JOBS, &args);
}

int pvr_native_render_submit(int fd, uint32_t context, struct drm_pvr_hwrt_data_ref target,
                             const struct pvr_native_fw_stream streams[3], uint32_t fragment_flags,
                             uint32_t geometry_sync, uint32_t completion_sync)
{
   return pvr_native_render_submit_after(fd, context, target, streams, fragment_flags,
                                         geometry_sync, completion_sync, 0, 0, NULL, 0, false);
}
