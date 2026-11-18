/* Copyright (c) 2026 Shawn Chain */
/* SPDX-License-Identifier: MIT */
#include <errno.h>
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>

#include "pvr_native_cdm.h"
#include "common/pvr_device_info.h"
#include "common/pvr_iface.h"
#include "drm-uapi/drm.h"
#include "pco/pco_data.h"
#include "pvr_native_render.h"
#include "pco_uscgen_programs.h"
#include "pvr_pds.h"
#include "util/macros.h"

#define __pvr_address_type uint64_t
#define __pvr_get_address(address) (address)
#define __pvr_make_address(address) (address)
#include "csbgen/rogue/cdm.h"
#include "csbgen/rogue/cr.h"
#include "csbgen/rogue/kmd_stream.h"
#include "csbgen/rogue/texstate.h"

#include "csbgen/rogue/vdm.h"
#undef __pvr_make_address
#undef __pvr_get_address
#undef __pvr_address_type
#include "hwdef/rogue_hw_utils.h"

enum {
   page_bytes = 4096,
   pds_slot_bytes = 384,
   state_unified_units = 64 / ROGUE_VDMCTRL_PDS_STATE0_USC_UNIFIED_SIZE_UNIT_SIZE,
   scratch_bytes = ALIGN_POT(ROGUE_LLS_USC_SHARED_REGS_BUFFER_SIZE +
                             ROGUE_LLS_SHARED_REGS_RESERVE_SIZE, 64),
};

struct cdm_pds_program {
   uint32_t data_offset, code_offset;
   unsigned data_dwords;
};

static struct cdm_pds_program
cdm_context_program(const struct pvr_device_info *info, uint32_t *map, uint32_t offset,
                    uint64_t scratch, uint32_t usc, unsigned temps, bool load)
{
   struct pvr_pds_shared_storing_program program = {
      .cc_enable = PVR_HAS_ENHANCEMENT(info, 35421),
      .doutw_control = {
         .dest_store = PDS_UNIFIED_STORE,
         .num_const64 = 2,
         .doutw_data = {scratch, scratch + ROGUE_LLS_SHARED_REGS_RESERVE_SIZE},
      },
   };
   pvr_pds_setup_doutu(&program.usc_task.usc_task_control, usc, temps,
                       PVR_ROGUE_PDSINST_DOUT_FIELDS_DOUTU_SAMPLE_RATE_INSTANCE, false);
   bool sw_barrier = load && PVR_NEED_SW_COMPUTE_PDS_BARRIER(info);
   if (sw_barrier)
      pvr_pds_generate_compute_shared_loading_program(&program, map, PDS_GENERATE_DATA_SEGMENT, info);
   else
      pvr_pds_generate_shared_storing_program(&program, map, PDS_GENERATE_DATA_SEGMENT, info);
   unsigned data_bytes = program.data_size * sizeof(uint32_t);
   unsigned code_bytes = ALIGN_POT(data_bytes, ROGUE_CR_CDM_CONTEXT_PDS0_CODE_ADDR_ALIGNMENT);
   uint32_t *code = map + code_bytes / sizeof(uint32_t);
   code = pvr_pds_generate_compute_barrier_conditional(code, PDS_GENERATE_CODE_SEGMENT);
   if (sw_barrier)
      code = pvr_pds_generate_compute_shared_loading_program(&program, code, PDS_GENERATE_CODE_SEGMENT, info);
   else
      code = pvr_pds_generate_shared_storing_program(&program, code, PDS_GENERATE_CODE_SEGMENT, info);
   assert((size_t)(code - map) * sizeof(uint32_t) <= pds_slot_bytes);
   return (struct cdm_pds_program){offset, offset + code_bytes, data_bytes / sizeof(uint32_t)};
}

static struct cdm_pds_program
cdm_context_terminate(const struct pvr_device_info *info, uint32_t *map, uint32_t offset)
{
   struct pvr_pds_fence_program program = {0};
   pvr_pds_generate_fence_terminate_program(&program, map, PDS_GENERATE_DATA_SEGMENT, info);
   unsigned data_dwords = program.data_size;
   unsigned code_bytes = ALIGN_POT(data_dwords * sizeof(uint32_t),
                                   ROGUE_CR_CDM_TERMINATE_PDS_CODE_ADDR_ALIGNMENT);
   ASSERTED uint32_t *end =
      pvr_pds_generate_fence_terminate_program(&program, map + code_bytes / sizeof(uint32_t),
                                               PDS_GENERATE_CODE_SEGMENT, info);
   assert((size_t)(end - map) * sizeof(uint32_t) <= pds_slot_bytes);
   return (struct cdm_pds_program){offset, offset + code_bytes, data_dwords};
}

int
pvr_native_cdm_destroy(int fd, uint32_t vm, struct pvr_native_cdm *cdm)
{
   if (cdm->handle) {
      struct drm_pvr_ioctl_destroy_context_args args = {.handle = cdm->handle};
      int ret = pvr_native_ioctl(fd, DRM_IOCTL_PVR_DESTROY_CONTEXT, &args);
      if (ret)
         return ret;
      cdm->handle = 0;
   }
   int usc = pvr_native_bo_destroy(fd, vm, &cdm->usc);
   int pds = pvr_native_bo_destroy(fd, vm, &cdm->pds);
   int resume = pvr_native_bo_destroy(fd, vm, &cdm->resume);
   return usc ? usc : (pds ? pds : resume);
}

int
pvr_native_cdm_create(int fd, uint32_t vm, int32_t priority,
                       const struct pvr_device_info *info,
                       uint64_t resume, uint64_t pds_base, uint32_t pds_offset,
                       uint64_t usc_base, uint32_t usc_offset,
                       struct pvr_native_cdm *cdm)
{
   STATIC_ASSERT(9 * pds_slot_bytes <= page_bytes);
   STATIC_ASSERT(page_bytes + 2 * scratch_bytes <= PVR_NATIVE_CDM_PDS_BYTES);
   if (!PVR_HAS_FEATURE(info, compute) ||
       PVR_HAS_QUIRK(info, 62269))
      return -EOPNOTSUPP;

   unsigned resume_bytes = ALIGN_POT(rogue_get_cdm_context_resume_buffer_size(info), page_bytes);
   const uint64_t flags = DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS;
   int ret = pvr_native_bo_create(fd, vm, resume, resume_bytes,
                                  flags | DRM_PVR_BO_BYPASS_DEVICE_CACHE, &cdm->resume);
   if (ret)
      return ret;
   ret = pvr_native_bo_create(fd, vm, pds_base + pds_offset, PVR_NATIVE_CDM_PDS_BYTES, flags, &cdm->pds);
   if (ret)
      goto fail;
   ret = pvr_native_bo_create(fd, vm, usc_base + usc_offset, PVR_NATIVE_CDM_USC_BYTES, flags, &cdm->usc);
   if (ret)
      goto fail;

   const pco_precomp_data *store = (const pco_precomp_data *)pco_usclib_common[CS_STORE_SR_1024_COMMON];
   const pco_precomp_data *load = (const pco_precomp_data *)pco_usclib_common[CS_LOAD_SR_256_COMMON];
   const unsigned store_bytes = store->size_dwords * sizeof(uint32_t);
   const unsigned load_bytes = load->size_dwords * sizeof(uint32_t);
   const unsigned load_offset = ALIGN_POT(store_bytes, pvr_get_slc_cache_line_size(info));
   const pco_precomp_data *flush = (const pco_precomp_data *)pco_usclib_common[CS_IDFWDF_COMMON];
   const unsigned flush_offset = ALIGN_POT(load_offset + load_bytes, pvr_get_slc_cache_line_size(info));
   const unsigned flush_bytes = flush->size_dwords * sizeof(uint32_t);
   if (flush_offset + flush_bytes > cdm->usc.size) {
      ret = -E2BIG;
      goto fail;
   }
   memcpy(cdm->usc.map, store->binary, store_bytes);
   memcpy((uint8_t *)cdm->usc.map + load_offset, load->binary, load_bytes);
   memcpy((uint8_t *)cdm->usc.map + flush_offset, flush->binary, flush_bytes);
   cdm->pds_offset = pds_offset;
   cdm->flush_usc = usc_offset + flush_offset;
   cdm->flush_temps = flush->temps;
   memset(cdm->pds.map, 0, PVR_NATIVE_CDM_PDS_BYTES);
   memset(cdm->resume.map, 0, resume_bytes);

   uint64_t state[8] = {sizeof(state)};
   struct cdm_pds_program saved[2], restored[2];
   uint8_t *map = cdm->pds.map;
   for (unsigned i = 0; i < ARRAY_SIZE(saved); i++) {
      unsigned slot = 2 * i * pds_slot_bytes;
      uint64_t scratch = cdm->pds.address + page_bytes + i * scratch_bytes;
      saved[i] = cdm_context_program(info, (uint32_t *)(map + slot), pds_offset + slot,
                                      scratch, usc_offset, store->temps, false);
      slot += pds_slot_bytes;
      restored[i] = cdm_context_program(info, (uint32_t *)(map + slot), pds_offset + slot,
                                         scratch, usc_offset + load_offset, load->temps, true);
      ROGUE_CR_CDM_CONTEXT_PDS0_pack(&state[i ? 6 : 1], &(struct ROGUE_CR_CDM_CONTEXT_PDS0){
         .data_addr = saved[i].data_offset, .code_addr = saved[i].code_offset,
      });
      ROGUE_CR_CDM_CONTEXT_LOAD_PDS0_pack(&state[i ? 7 : 5], &(struct ROGUE_CR_CDM_CONTEXT_LOAD_PDS0){
         .data_addr = restored[i].data_offset, .code_addr = restored[i].code_offset,
      });
   }
   cdm->load_data_dwords = restored[0].data_dwords;
   ROGUE_CR_CDM_CONTEXT_PDS1_pack(&state[2], &(struct ROGUE_CR_CDM_CONTEXT_PDS1){
      .pds_seq_dep = true, .target = true, .unified_size = state_unified_units, .fence = true,
      .data_size = saved[0].data_dwords * sizeof(uint32_t) / ROGUE_CR_CDM_CONTEXT_PDS1_DATA_SIZE_UNIT_SIZE,
   });
   const unsigned terminate_slot = 4 * pds_slot_bytes;
   struct cdm_pds_program terminate =
      cdm_context_terminate(info, (uint32_t *)(map + terminate_slot), pds_offset + terminate_slot);
   ROGUE_CR_CDM_TERMINATE_PDS_pack(&state[3], &(struct ROGUE_CR_CDM_TERMINATE_PDS){
      .data_addr = terminate.data_offset, .code_addr = terminate.code_offset,
   });
   ROGUE_CR_CDM_TERMINATE_PDS1_pack(&state[4], &(struct ROGUE_CR_CDM_TERMINATE_PDS1){
      .pds_seq_dep = true, .target = !PVR_HAS_FEATURE(info, compute_morton_capable),
      .common_shared = true, .fence = true,
      .data_size = terminate.data_dwords * sizeof(uint32_t) / ROGUE_CR_CDM_CONTEXT_PDS1_DATA_SIZE_UNIT_SIZE,
   });

   struct drm_pvr_ioctl_create_context_args args = {
      .type = DRM_PVR_CTX_TYPE_COMPUTE,
      .priority = priority,
      .vm_context_handle = vm,
      .static_context_state = (uintptr_t)state,
      .static_context_state_len = sizeof(state),
   };
   ret = pvr_native_ioctl(fd, DRM_IOCTL_PVR_CREATE_CONTEXT, &args);
   if (ret)
      goto fail;
   cdm->handle = args.handle;
   return 0;

fail:
   pvr_native_cdm_destroy(fd, vm, cdm);
   return ret;
}

static uint32_t *
cdm_emit_kernel(uint32_t *words, const struct pvr_native_cdm_kernel *kernel)
{
   ROGUE_CDMCTRL_KERNEL0_pack(words++, &(struct ROGUE_CDMCTRL_KERNEL0){
      .block_type = ROGUE_CDMCTRL_BLOCK_TYPE_COMPUTE_KERNEL,
      .indirect_present = kernel->indirect != 0,
      .usc_common_size = DIV_ROUND_UP(kernel->shared_dwords * 4, ROGUE_CDMCTRL_KERNEL0_USC_COMMON_SIZE_UNIT_SIZE),
      .usc_unified_size = DIV_ROUND_UP(kernel->unified_dwords * 4, ROGUE_CDMCTRL_KERNEL0_USC_UNIFIED_SIZE_UNIT_SIZE),
      .pds_temp_size = DIV_ROUND_UP(kernel->pds_temps * 4, ROGUE_CDMCTRL_KERNEL0_PDS_TEMP_SIZE_UNIT_SIZE),
      .pds_data_size = DIV_ROUND_UP(kernel->data_dwords * 4, ROGUE_CDMCTRL_KERNEL0_PDS_DATA_SIZE_UNIT_SIZE),
      .usc_target = kernel->all_uscs ? ROGUE_CDMCTRL_USC_TARGET_ALL : ROGUE_CDMCTRL_USC_TARGET_ANY,
      .fence = kernel->fence,
   });
   ROGUE_CDMCTRL_KERNEL1_pack(words++, &(struct ROGUE_CDMCTRL_KERNEL1){
      .data_addr = kernel->data_offset, .usc_common_shared = kernel->common_shared,
      .sd_type = kernel->usc_dependency ? ROGUE_CDMCTRL_SD_TYPE_USC :
                 kernel->fence ? ROGUE_CDMCTRL_SD_TYPE_PDS : ROGUE_CDMCTRL_SD_TYPE_NONE,
   });
   ROGUE_CDMCTRL_KERNEL2_pack(words++, &(struct ROGUE_CDMCTRL_KERNEL2){.code_addr = kernel->code_offset});
   if (kernel->indirect) {
      ROGUE_CDMCTRL_KERNEL6_pack(words++, &(struct ROGUE_CDMCTRL_KERNEL6){.indirect_addrmsb = kernel->indirect});
      ROGUE_CDMCTRL_KERNEL7_pack(words++, &(struct ROGUE_CDMCTRL_KERNEL7){.indirect_addrlsb = kernel->indirect});
   } else {
      ROGUE_CDMCTRL_KERNEL3_pack(words++, &(struct ROGUE_CDMCTRL_KERNEL3){.workgroup_x = kernel->groups[0] - 1});
      ROGUE_CDMCTRL_KERNEL4_pack(words++, &(struct ROGUE_CDMCTRL_KERNEL4){.workgroup_y = kernel->groups[1] - 1});
      ROGUE_CDMCTRL_KERNEL5_pack(words++, &(struct ROGUE_CDMCTRL_KERNEL5){.workgroup_z = kernel->groups[2] - 1});
   }
   ROGUE_CDMCTRL_KERNEL8_pack(words++, &(struct ROGUE_CDMCTRL_KERNEL8){
      .workgroup_size_x = kernel->local_size - 1,
      .max_instances = kernel->max_instances % ROGUE_MAX_INSTANCES_PER_TASK,
   });
   return words;
}


int
pvr_native_cdm_submit(int fd, const struct pvr_device_info *info, const struct pvr_native_cdm *cdm,
                       uint64_t stream, uint64_t border, unsigned shared_dwords,
                       uint32_t wait_sync, uint32_t signal_sync)
{
   uint32_t words[16] __attribute__((aligned(8))) = {0};
   uint32_t *word = words + 2;
   ROGUE_CR_TPU_BORDER_COLOUR_TABLE_CDM_pack(word, &(struct ROGUE_CR_TPU_BORDER_COLOUR_TABLE_CDM){
      .border_colour_table_address = border,
   });
   word += 2;
   ROGUE_CR_CDM_CTRL_STREAM_BASE_pack(word, &(struct ROGUE_CR_CDM_CTRL_STREAM_BASE){.addr = stream});
   word += 2;
   ROGUE_CR_CDM_CONTEXT_STATE_BASE_pack(word, &(struct ROGUE_CR_CDM_CONTEXT_STATE_BASE){
      .addr = cdm->resume.address,
   });
   word += 2;
   ROGUE_CR_CDM_CONTEXT_PDS1_pack(word++, &(struct ROGUE_CR_CDM_CONTEXT_PDS1){
      .unified_size = state_unified_units, .common_shared = true,
      .common_size = DIV_ROUND_UP(shared_dwords * 4, ROGUE_CR_CDM_CONTEXT_PDS1_COMMON_SIZE_UNIT_SIZE),
      .data_size = cdm->load_data_dwords * 4 / ROGUE_CR_CDM_CONTEXT_PDS1_DATA_SIZE_UNIT_SIZE,
   });
   if (PVR_HAS_FEATURE(info, compute_morton_capable))
      word++;
   if (PVR_HAS_FEATURE(info, cluster_grouping))
      word++;
   if (PVR_HAS_FEATURE(info, tpu_dm_global_registers))
      word++;
   if (PVR_HAS_FEATURE(info, gpu_multicore_support))
      word++;
   words[0] = (word - words) * sizeof(uint32_t);
   if (PVR_HAS_QUIRK(info, 49927)) {
      ROGUE_KMD_STREAM_EXTHDR_COMPUTE0_pack(word++, &(struct ROGUE_KMD_STREAM_EXTHDR_COMPUTE0){
         .has_brn49927 = true,
      });
      ROGUE_CR_TPU_pack(word++, &(struct ROGUE_CR_TPU){.tag_cem_4k_face_packing = true});
   }

   struct drm_pvr_sync_op syncs[] = {
      {.handle = wait_sync},
      {.handle = signal_sync, .flags = DRM_PVR_SYNC_OP_FLAG_SIGNAL},
   };
   struct drm_pvr_job job = {
      .type = DRM_PVR_JOB_TYPE_COMPUTE,
      .context_handle = cdm->handle,
      .flags = DRM_PVR_SUBMIT_JOB_COMPUTE_CMD_SINGLE_CORE,
      .cmd_stream = (uintptr_t)words,
      .cmd_stream_len = (word - words) * sizeof(uint32_t),
      .sync_ops = DRM_PVR_OBJ_ARRAY(wait_sync ? 2 : 1, &syncs[wait_sync ? 0 : 1]),
   };
   struct drm_pvr_ioctl_submit_jobs_args args = {.jobs = DRM_PVR_OBJ_ARRAY(1, &job)};
   atomic_thread_fence(memory_order_release);
   return pvr_native_ioctl(fd, DRM_IOCTL_PVR_SUBMIT_JOBS, &args);
}

static bool
cdm_shader_task(const struct pvr_native_cdm *cdm, const struct pvr_device_info *info,
                 struct pvr_pds_compute_shader_program *program, unsigned slot,
                 struct pvr_native_cdm_kernel *kernel)
{
   pvr_pds_compute_shader(program, NULL, PDS_GENERATE_SIZES, info);
   unsigned data_bytes = ALIGN_POT(program->data_size * sizeof(uint32_t), 16);
   if (data_bytes + program->code_size * sizeof(uint32_t) > pds_slot_bytes) {
      fprintf(stderr, "PowerVR native compute PDS program exceeds slot (%u, %u, %u)\n",
              slot, data_bytes, program->code_size);
      return false;
   }

   unsigned start = slot * pds_slot_bytes;
   uint32_t *map = (uint32_t *)((uint8_t *)cdm->pds.map + start);
   memset(map, 0, pds_slot_bytes);
   pvr_pds_compute_shader(program, map + data_bytes / sizeof(uint32_t), PDS_GENERATE_CODE_SEGMENT, info);
   pvr_pds_compute_shader(program, map, PDS_GENERATE_DATA_SEGMENT, info);
   kernel->pds_temps = program->temps_used;
   kernel->data_dwords = data_bytes / sizeof(uint32_t);
   kernel->data_offset = cdm->pds_offset + start;
   kernel->code_offset = kernel->data_offset + data_bytes;
   return true;
}

static bool
cdm_flush_task(const struct pvr_native_cdm *cdm, const struct pvr_device_info *info,
                uint64_t scratch, uint64_t shared, uint32_t *words,
                struct pvr_native_cdm_kernel *kernel)
{
   uint32_t state[PVR_NATIVE_TEXTURE_STATE_DWORDS];
   const struct pvr_native_texture_info tex = {
      .address = scratch,
      .format = PIPE_FORMAT_R32G32B32A32_FLOAT,
      .width = PVR_IDFWDF_TEX_WIDTH, .height = PVR_IDFWDF_TEX_HEIGHT,
      .pitch = PVR_IDFWDF_TEX_STRIDE * 16, .levels = 1,
      .swizzle = {PIPE_SWIZZLE_X, PIPE_SWIZZLE_Y, PIPE_SWIZZLE_Z, PIPE_SWIZZLE_W},
      .wrap_s = ROGUE_TEXSTATE_ADDRMODE_CLAMP_TO_EDGE, .wrap_t = ROGUE_TEXSTATE_ADDRMODE_CLAMP_TO_EDGE,
   };
   if (!pvr_native_encode_texture(state, &tex))
      return false;

   memcpy(words, state, _PVR_IDFWDF_DATA_COUNT * sizeof(uint32_t));
   words[PVR_IDFWDF_DATA_ADDR_LO] = scratch;
   words[PVR_IDFWDF_DATA_ADDR_HI] = scratch >> 32;

   struct pvr_pds_vertex_shader_sa_program program = {
      .kick_usc = true, .clear_pds_barrier = PVR_NEED_SW_COMPUTE_PDS_BARRIER(info),
   };
   program.num_dma_kicks = pvr_pds_encode_dma_burst(program.dma_control, program.dma_address,
                                                    0, _PVR_IDFWDF_DATA_COUNT, shared, false, info);
   pvr_pds_setup_doutu(&program.usc_task_control, cdm->flush_usc, cdm->flush_temps,
                       PVR_ROGUE_PDSINST_DOUT_FIELDS_DOUTU_SAMPLE_RATE_INSTANCE, false);
   pvr_pds_vertex_shader_sa(&program, NULL, PDS_GENERATE_SIZES, info);
   unsigned data_bytes = ALIGN_POT(program.data_size * sizeof(uint32_t), 16);
   if (data_bytes + program.code_size * sizeof(uint32_t) > pds_slot_bytes)
      return false;
   unsigned start = 8 * pds_slot_bytes;
   uint32_t *map = (uint32_t *)((uint8_t *)cdm->pds.map + start);
   memset(map, 0, pds_slot_bytes);
   pvr_pds_vertex_shader_sa(&program, map, PDS_GENERATE_DATA_SEGMENT, info);
   pvr_pds_vertex_shader_sa(&program, map + data_bytes / sizeof(uint32_t), PDS_GENERATE_CODE_SEGMENT, info);
   *kernel = (struct pvr_native_cdm_kernel){
      .data_offset = cdm->pds_offset + start, .code_offset = cdm->pds_offset + start + data_bytes,
      .data_dwords = data_bytes / sizeof(uint32_t), .shared_dwords = _PVR_IDFWDF_DATA_COUNT,
      .groups = {1, 1, 1}, .local_size = 1, .max_instances = 1,
      .common_shared = true, .all_uscs = true, .usc_dependency = true,
   };
   return true;
}

bool
pvr_native_cdm_encode(const struct pvr_native_cdm *cdm, const struct pvr_device_info *info,
                       const pco_data *data, uint32_t shader_usc,
                       uint32_t shared_init_usc, unsigned shared_init_temps,
                       const unsigned grid[3], uint64_t indirect,
                       uint64_t descriptor_addr, uint64_t flush_addr,
                       uint32_t *flush_shared, uint32_t *commands)
{
   unsigned shareds = data->common.shareds;
   unsigned local_size = data->cs.workgroup_size[0] * data->cs.workgroup_size[1] * data->cs.workgroup_size[2];
   local_size = ALIGN_POT(local_size, ROGUE_MAX_INSTANCES_PER_TASK);
   if (shareds) {
      unsigned start = 5 * pds_slot_bytes;
      struct pvr_native_shared_upload upload;
      struct pvr_native_cdm_kernel shared = {
         .data_offset = cdm->pds_offset + start, .code_offset = cdm->pds_offset + start + 32,
         .data_dwords = 4, .shared_dwords = shareds, .groups = {1, 1, 1}, .local_size = 1,
         .max_instances = 1, .common_shared = true, .all_uscs = true,
      };
      if (!pvr_native_encode_shared_upload(&upload, shared.code_offset, shared.data_offset,
                                            descriptor_addr, shareds, 0, 0)) {
         fprintf(stderr, "PowerVR native compute shared upload rejected (%u dwords)\n", shareds);
         return false;
      }
      uint8_t *map = (uint8_t *)cdm->pds.map + start;
      memcpy(map, upload.data, sizeof(upload.data));
      memcpy(map + 32, upload.code, sizeof(upload.code));
      commands = cdm_emit_kernel(commands, &shared);
   }

   struct pvr_pds_compute_shader_program program;
   pvr_pds_compute_shader_program_init(&program);
   const pco_range *sysvals = data->common.sys_vals;
   if (sysvals[SYSTEM_VALUE_LOCAL_INVOCATION_INDEX].count)
      program.local_input_regs[0] = sysvals[SYSTEM_VALUE_LOCAL_INVOCATION_INDEX].start;
   for (unsigned i = 0; i < 3; i++) {
      if (i < sysvals[SYSTEM_VALUE_WORKGROUP_ID].count)
         program.work_group_input_regs[i] = sysvals[SYSTEM_VALUE_WORKGROUP_ID].start + i;
      if (i < sysvals[SYSTEM_VALUE_NUM_WORKGROUPS].count)
         program.num_work_groups_regs[i] = sysvals[SYSTEM_VALUE_NUM_WORKGROUPS].start + i;
   }
   program.flattened_work_groups = true;
   program.kick_usc = true;
   pvr_pds_setup_doutu(&program.usc_task_control, shader_usc, data->common.temps,
                       PVR_ROGUE_PDSINST_DOUT_FIELDS_DOUTU_SAMPLE_RATE_INSTANCE, false);
   if (shared_init_usc) {
      program.has_coefficient_update_task = true;
      pvr_pds_setup_doutu(&program.usc_task_control_coeff_update, shared_init_usc, shared_init_temps,
                          PVR_ROGUE_PDSINST_DOUT_FIELDS_DOUTU_SAMPLE_RATE_INSTANCE, false);
   }

   struct pvr_native_cdm_kernel user = {
      .groups = {grid[0], grid[1], grid[2]}, .indirect = indirect, .local_size = local_size,
      .max_instances = ROGUE_MAX_INSTANCES_PER_TASK, .unified_dwords = data->common.vtxins,
      .shared_dwords = data->common.coeffs + shareds, .usc_dependency = shareds != 0,
   };
   if (data->cs.global_shmem_bytes && local_size > ROGUE_MAX_INSTANCES_PER_TASK) {
      /* Reserve the common store for one multi-slot workgroup per cluster,
       * so simultaneously resident workgroups never alias the spill buffer.
       */
      user.shared_dwords = data->cs.local_mem_dwords;
   }
   if (!cdm_shader_task(cdm, info, &program, 6, &user))
      return false;
   if (sysvals[SYSTEM_VALUE_NUM_WORKGROUPS].count) {
      uint32_t *pds = (uint32_t *)((uint8_t *)cdm->pds.map + 6 * pds_slot_bytes);
      unsigned start = program.num_workgroups_constant_offset_in_dwords[0];
      memcpy(pds + start, grid, sizeof(user.groups));
      if (indirect) {
         unsigned addr = program.num_workgroups_indirect_src;
         pds[addr] = indirect;
         pds[addr + 1] = indirect >> 32;
         pds[program.num_workgroups_indirect_src_dma] |= 3 << PVR_ROGUE_PDSINST_DOUT_FIELDS_DOUTD_SRC1_BSIZE_SHIFT;
      }
   }
   commands = cdm_emit_kernel(commands, &user);

   struct pvr_native_cdm_kernel fence = {
      .groups = {1, 1, 1}, .local_size = 1, .max_instances = 1,
      .fence = true, .common_shared = true,
   };
   pvr_pds_compute_shader_program_init(&program);
   program.fence = true;
   program.clear_pds_barrier = true;
   if (!cdm_shader_task(cdm, info, &program, 7, &fence))
      return false;
   commands = cdm_emit_kernel(commands, &fence);

   /* Finish memory stores and texture writes before exporting the job fence. */
   struct pvr_native_cdm_kernel flush;
   if (!cdm_flush_task(cdm, info, flush_addr, flush_addr + 128, flush_shared, &flush)) {
      fprintf(stderr, "PowerVR native compute cache flush encoding failed\n");
      return false;
   }
   commands = cdm_emit_kernel(commands, &flush);
   commands = cdm_emit_kernel(commands, &fence);
   ROGUE_CDMCTRL_STREAM_TERMINATE_pack(commands, &(struct ROGUE_CDMCTRL_STREAM_TERMINATE){
      .block_type = ROGUE_CDMCTRL_BLOCK_TYPE_STREAM_TERMINATE,
   });
   return true;
}
