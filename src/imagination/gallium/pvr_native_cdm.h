/* Copyright (c) 2026 Shawn Chain */
/* SPDX-License-Identifier: MIT */
#ifndef PVR_NATIVE_CDM_H
#define PVR_NATIVE_CDM_H

#include <stdbool.h>

#include "pvr_native_drm.h"

struct pvr_device_info;
struct _pco_data;

struct pvr_native_cdm {
   struct pvr_native_bo resume, pds, usc;
   uint32_t handle;
   unsigned load_data_dwords;
   uint32_t pds_offset, flush_usc;
   unsigned flush_temps;
};

enum {
   PVR_NATIVE_CDM_PDS_BYTES = 12 * 4096,
   PVR_NATIVE_CDM_USC_BYTES = 4096,
};

struct pvr_native_cdm_kernel {
   uint32_t data_offset, code_offset;
   unsigned data_dwords, pds_temps, shared_dwords, unified_dwords;
   unsigned groups[3], local_size, max_instances;
   uint64_t indirect;
   bool all_uscs, common_shared, usc_dependency, fence;
};

/* Heap offsets are relative to the KMD's PDS/USC execution bases. */
int pvr_native_cdm_create(int fd, uint32_t vm, int32_t priority,
                       const struct pvr_device_info *info,
                          uint64_t resume, uint64_t pds_base, uint32_t pds_offset,
                          uint64_t usc_base, uint32_t usc_offset,
                          struct pvr_native_cdm *cdm);
int pvr_native_cdm_destroy(int fd, uint32_t vm, struct pvr_native_cdm *cdm);

bool pvr_native_cdm_encode(const struct pvr_native_cdm *cdm,
                           const struct pvr_device_info *info,
                           const struct _pco_data *data, uint32_t shader_usc,
                           uint32_t shared_init_usc, unsigned shared_init_temps,
                           const unsigned grid[3], uint64_t indirect,
                           uint64_t descriptor_addr, uint64_t flush_addr,
                           uint32_t *flush_shared, uint32_t *commands);
int pvr_native_cdm_submit(int fd, const struct pvr_device_info *info,
                          const struct pvr_native_cdm *cdm, uint64_t stream, uint64_t border,
                          unsigned shared_dwords, uint32_t wait_sync, uint32_t signal_sync);

#endif
