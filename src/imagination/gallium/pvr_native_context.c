/* Copyright (c) 2026 Shawn Chain */
/* SPDX-License-Identifier: MIT */
#include "pvr_native_drm.h"

#include <errno.h>
#include <string.h>

enum {
   page_size = 4096,
   pds_slot_size = 0x180,
   pds_shared_scratch_size = 5 * page_size,
   usc_load_offset = 0x800,
};

int pvr_native_render_static_destroy(int fd, uint32_t vm, struct pvr_native_render_static *data)
{
   int usc = pvr_native_bo_destroy(fd, vm, &data->usc);
   int pds = pvr_native_bo_destroy(fd, vm, &data->pds);
   int general = pvr_native_bo_destroy(fd, vm, &data->general);
   return usc ? usc : (pds ? pds : general);
}

int pvr_native_render_static_create(int fd, uint32_t vm, const struct drm_pvr_heap heaps[DRM_PVR_HEAP_COUNT],
                                    struct pvr_native_render_static *data)
{
   *data = (struct pvr_native_render_static){0};
   struct drm_pvr_static_data_area areas[16] = {0};
   struct drm_pvr_dev_query_static_data_areas query = { .static_data_areas = DRM_PVR_OBJ_ARRAY(16, areas) };
   struct drm_pvr_ioctl_dev_query_args args = {
      .type = DRM_PVR_DEV_QUERY_STATIC_DATA_AREAS_GET,
      .size = sizeof(query), .pointer = (uintptr_t)&query,
   };
   int ret = pvr_native_ioctl(fd, DRM_IOCTL_PVR_DEV_QUERY, &args);
   if (ret)
      return ret;
   if (query.static_data_areas.count > 16)
      return -EINVAL;

   unsigned found = 0;
   for (unsigned i = 0; i < query.static_data_areas.count; i++) {
      const struct drm_pvr_static_data_area *area = &areas[i];
      if (!area->size)
         continue;
      /* This is the static layout of the supported BXM-4-64 firmware. */
      if (area->area_usage == DRM_PVR_STATIC_DATA_AREA_FENCE &&
          area->location_heap_id == DRM_PVR_HEAP_GENERAL &&
          area->offset <= page_size && area->size <= page_size - area->offset)
         found |= 1;
      if (area->area_usage == DRM_PVR_STATIC_DATA_AREA_EOT &&
          area->location_heap_id == DRM_PVR_HEAP_PDS_CODE_DATA && area->offset == 0x80 && area->size >= 4)
         found |= 2;
      if (area->area_usage == DRM_PVR_STATIC_DATA_AREA_VDM_SYNC) {
         if (area->location_heap_id == DRM_PVR_HEAP_PDS_CODE_DATA && area->offset == 0 && area->size >= 0x24)
            found |= 4;
         if (area->location_heap_id == DRM_PVR_HEAP_USC_CODE && area->offset == 0 && area->size >= 8)
            found |= 8;
      }
   }
   if (found != 15)
      return -EOPNOTSUPP;

   struct pvr_native_bo *bo[] = { &data->general, &data->pds, &data->usc };
   for (unsigned i = 0; i < 3; i++) {
      ret = pvr_native_bo_create(fd, vm, heaps[i].base, page_size,
                                 DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS, bo[i]);
      if (ret)
         goto fail;
      memset(bo[i]->map, 0, page_size);
   }
   uint32_t *pds = data->pds.map;
   pds[0x20 / 4] = 0xf4000002; /* VDM sync DOUTU after 32 bytes of task data. */
   pds[0x80 / 4] = 0xf4000002; /* Pixel event DOUTU. */
   const uint32_t sync_usc[] = {0x580a044, 0xff000000}; /* End a no-op vertex task. */
   memcpy(data->usc.map, sync_usc, sizeof(sync_usc));
   return 0;

fail:
   pvr_native_render_static_destroy(fd, vm, data);
   return ret;
}

static void encode_persistent_temps(uint32_t *store, uint32_t *load, uint64_t scratch)
{
   /* Store 15+15+2 dwords and load 6+6+4 pairs into persistent temporaries.
    * Bits 0..39 of each descriptor hold the scratch address.
    */
   const unsigned store_control[] = {0x80f, 0xbcf, 0xf82};
   const unsigned load_control[] = {0x80c, 0xb0c, 0xe08};
   for (unsigned i = 0; i < 3; i++) {
      uint64_t dst = scratch + i * 60;
      uint64_t src = scratch + i * 48;
      store[i * 2] = (uint32_t)dst;
      store[i * 2 + 1] = (store_control[i] << 8) | (uint32_t)(dst >> 32);
      load[i * 2] = (uint32_t)src;
      load[i * 2 + 1] = (load_control[i] << 8) | (uint32_t)(src >> 32);
   }
   static const uint32_t store_code[] = {0xd0800000, 0xd0800001, 0xd0800002, 0xd1000000, 0xd3000000};
   static const uint32_t load_code[] = {0xd3800010, 0xd0000000, 0xd0000001, 0xd0000002, 0xd1000000, 0xd3000000};
   memcpy(store + 8, store_code, sizeof(store_code));
   memcpy(load + 8, load_code, sizeof(load_code));
}

static void encode_shared_state(uint32_t *data, uint64_t scratch, uint32_t usc_offset)
{
   const uint64_t shared_data = scratch + 48;
   const uint32_t state[16] = {
      (uint32_t)(scratch >> 32), (uint32_t)scratch, 2, 0,
      (uint32_t)(shared_data >> 32), (uint32_t)shared_data, 0x80004002, 0,
      usc_offset, 0x18, /* Three units of four USC temporaries. */
   };
   memcpy(data, state, sizeof(state));
   static const uint32_t code[] = {0xf0020001, 0xf0060201, 0xf4000402}; /* DOUTW, DOUTW, DOUTU. */
   memcpy(data + 16, code, sizeof(code));
}

int pvr_native_render_context_destroy(int fd, uint32_t vm, struct pvr_native_render_context *ctx)
{
   if (ctx->handle) {
      struct drm_pvr_ioctl_destroy_context_args args = { .handle = ctx->handle };
      int ret = pvr_native_ioctl(fd, DRM_IOCTL_PVR_DESTROY_CONTEXT, &args);
      if (ret)
         return ret;
      ctx->handle = 0;
   }
   int usc = pvr_native_bo_destroy(fd, vm, &ctx->usc);
   int pds = pvr_native_bo_destroy(fd, vm, &ctx->pds);
   int general = pvr_native_bo_destroy(fd, vm, &ctx->general);
   return usc ? usc : (pds ? pds : general);
}

int pvr_native_render_context_create(int fd, uint32_t vm, int32_t priority, uint64_t general,
                                     uint64_t pds_base, uint32_t pds_offset,
                                     uint64_t usc_base, uint32_t usc_offset,
                                     const void *store, size_t store_size,
                                     const void *load, size_t load_size,
                                     struct pvr_native_render_context *ctx)
{
   *ctx = (struct pvr_native_render_context){0};
   const size_t pds_size = 2 * page_size + 2 * pds_shared_scratch_size;
   const uint64_t address_limit = UINT64_C(1) << 40;
   if (!general || !pds_offset || !usc_offset || ((general | pds_base | pds_offset |
       usc_base | usc_offset) & (page_size - 1)) || !store || !load ||
       !store_size || store_size > usc_load_offset || !load_size ||
       load_size > page_size - usc_load_offset ||
       pds_offset > UINT32_MAX - pds_size || usc_offset > UINT32_MAX - page_size ||
       general > address_limit - 3 * page_size || pds_base > address_limit - pds_offset - pds_size ||
       usc_base > address_limit - usc_offset - page_size)
      return -EINVAL;

   const uint64_t flags = DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS;
   int ret = pvr_native_bo_create(fd, vm, general, 3 * page_size,
                                  flags | DRM_PVR_BO_BYPASS_DEVICE_CACHE, &ctx->general);
   if (ret)
      goto fail;
   ret = pvr_native_bo_create(fd, vm, pds_base + pds_offset, pds_size, flags, &ctx->pds);
   if (ret)
      goto fail;
   ret = pvr_native_bo_create(fd, vm, usc_base + usc_offset, page_size, flags, &ctx->usc);
   if (ret)
      goto fail;
   memcpy(ctx->usc.map, store, store_size);
   memcpy((uint8_t *)ctx->usc.map + usc_load_offset, load, load_size);
   memset(ctx->pds.map, 0, 2 * page_size);

   uint64_t state[24] = {sizeof(state), general + page_size, 0, general + 2 * page_size};
   for (unsigned i = 0; i < 2; i++) {
      uint32_t offset = i * pds_slot_size;
      uint32_t *pds = (uint32_t *)((uint8_t *)ctx->pds.map + offset);
      uint64_t pt = ctx->pds.address + page_size + i * 128;
      uint64_t shared = ctx->pds.address + 2 * page_size + i * pds_shared_scratch_size;
      encode_persistent_temps(pds, pds + 0x40 / 4, pt);
      encode_shared_state(pds + 0x80 / 4, shared, usc_offset);
      encode_shared_state(pds + 0x100 / 4, shared, usc_offset + usc_load_offset);

      uint64_t base = pds_offset + offset;
      uint64_t *task = state + 4 + 10 * i;
      task[0] = ((base + 0x85) << 32) | 0x22001004; /* Store shared state to memory. */
      task[1] = base + 0xc0;
      task[2] = (base << 32) | 0x420;               /* Store persistent temps. */
      task[5] = ((base + 0x105) << 32) | 0x20001004;
      task[6] = base + 0x140;
      task[7] = ((base + 0x40) << 32) | 0x420;
   }

   struct drm_pvr_ioctl_create_context_args args = {
      .type = DRM_PVR_CTX_TYPE_RENDER, .priority = priority,
      .static_context_state = (uintptr_t)state, .static_context_state_len = sizeof(state),
      .vm_context_handle = vm, .callstack_addr = general,
   };
   ret = pvr_native_ioctl(fd, DRM_IOCTL_PVR_CREATE_CONTEXT, &args);
   if (ret)
      goto fail;
   ctx->handle = args.handle;
   return 0;

fail:
   pvr_native_render_context_destroy(fd, vm, ctx);
   return ret;
}
