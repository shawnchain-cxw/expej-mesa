/*
 * Copyright © 2022 Imagination Technologies Ltd.
 *
 * based on intel anv code:
 * Copyright © 2015 Intel Corporation
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

/*
 * Copyright (c) 2026 Shawn Chain (Expej modifications)
 */

#include "pvr_wsi.h"

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <vulkan/vulkan.h>
#include <xf86drm.h>

#include "pvr_device.h"
#include "pvr_entrypoints.h"
#include "pvr_image.h"
#include "pvr_instance.h"
#include "pvr_physical_device.h"
#include "pvr_queue.h"

#include "util/u_atomic.h"
#include "vk_object.h"
#include "vk_instance.h"
#include "vk_format.h"
#include "vk_drm_syncobj.h"
#include "vk_fence.h"
#include "vk_semaphore.h"
#include "vk_sync_dummy.h"
#include "util/u_sync_provider.h"
#include "wsi_common.h"
#include "wsi_common_entrypoints.h"
#include "wsi_common_private.h"

static PFN_vkVoidFunction pvr_wsi_proc_addr(VkPhysicalDevice physicalDevice,
                                            const char *pName)
{
   VK_FROM_HANDLE(pvr_physical_device, pdevice, physicalDevice);

   return vk_instance_get_proc_addr_unchecked(&pdevice->instance->vk, pName);
}

static bool pvr_can_present_on_device(VkPhysicalDevice pdevice, int fd)
{
   drmDevicePtr device;
   if (drmGetDevice2(fd, 0, &device) != 0)
      return false;
   /* Allow on-device presentation for all devices with bus type PLATFORM.
    * Other device types such as PCI or USB should use the PRIME blit path. */
   bool match = device->bustype == DRM_BUS_PLATFORM;

   drmFreeDevice(&device);

   return match;
}

VkResult pvr_wsi_init(struct pvr_physical_device *pdevice)
{
   VkResult result;

   result = wsi_device_init(&pdevice->wsi_device,
                            pvr_physical_device_to_handle(pdevice),
                            pvr_wsi_proc_addr,
                            &pdevice->vk.instance->alloc,
                            pdevice->ws->display_fd,
                            NULL,
                            &(struct wsi_device_options){ .sw_device = false });
   if (result != VK_SUCCESS)
      return result;

   pdevice->wsi_device.supports_modifiers = true;
   pdevice->wsi_device.headless_private_images =
      pvr_device_has_fbc(&pdevice->dev_info);
   pdevice->wsi_device.can_present_on_device = pvr_can_present_on_device;
   pdevice->vk.wsi_device = &pdevice->wsi_device;

   return VK_SUCCESS;
}

void pvr_wsi_finish(struct pvr_physical_device *pdevice)
{
   pdevice->vk.wsi_device = NULL;
   wsi_device_finish(&pdevice->wsi_device, &pdevice->vk.instance->alloc);
}

/* When one of the two timeline points is complete, the other point can
 * be copied into the destination syncobj without creating any sync files.
 * An image discarded by the compositor can have a release point before its
 * rendering completes, so both timelines have to be checked.
 */
static VkResult
pvr_wsi_create_acquire_sync(struct vk_device *device,
                            const struct wsi_swapchain *swapchain,
                            const struct wsi_image *image,
                            enum vk_sync_features features,
                            const struct vk_sync_type *type,
                            int pending,
                            struct vk_sync *permanent,
                            struct vk_sync **temporary)
{
   if (pending == WSI_ES_COUNT)
      return wsi_create_sync_for_image_syncobj(swapchain, image, features,
                                               temporary);

   /* Preserve the temporary import path for shareable or imported payloads.
    * Plain binary syncobjs already owned by the caller can be signaled or
    * receive a snapshot of the timeline directly.
    */
   struct vk_sync *dst = permanent;
   const bool reusable = permanent->type == type && !permanent->flags;
   if (reusable && pending < 0) {
      /* The rendering and display points have both completed. The runtime
       * can consume the private semaphore or wait on the fence immediately.
       */
      *temporary = &vk_sync_dummy_signaled;
      return VK_SUCCESS;
   }

   if (!reusable) {
      VkResult result = vk_sync_create(device, type, VK_SYNC_IS_SHAREABLE,
                                       pending < 0 ? 1 : 0, temporary);
      if (result != VK_SUCCESS || pending < 0)
         return result;
      dst = *temporary;
   }

   const struct wsi_image_explicit_sync_timeline *timeline =
      &image->explicit_sync[pending];
   if (device->sync->transfer(device->sync, vk_sync_as_drm_syncobj(dst)->syncobj,
                              0, timeline->handle, timeline->timeline, 0)) {
      if (!reusable) {
         vk_sync_destroy(device, *temporary);
         *temporary = NULL;
      }
      return wsi_create_sync_for_image_syncobj(swapchain, image, features,
                                               temporary);
   }

   return VK_SUCCESS;
}

VkResult pvr_AcquireNextImage2KHR(VkDevice _device,
                                 const VkAcquireNextImageInfoKHR *info,
                                 uint32_t *image_index)
{
   VK_FROM_HANDLE(pvr_device, pdevice, _device);
   VK_FROM_HANDLE(wsi_swapchain, swapchain, info->swapchain);
   struct vk_device *device = &pdevice->vk;
   const struct wsi_device *wsi = &pdevice->pdevice->wsi_device;
   const struct vk_sync_type *const *types = device->physical->supported_sync_types;
   const struct vk_sync_type *type = types ? types[0] : NULL;
   const enum vk_sync_features required = VK_SYNC_FEATURE_CPU_WAIT |
                                          VK_SYNC_FEATURE_GPU_WAIT;
   if (!swapchain->image_info.explicit_sync || !type ||
       !vk_sync_type_is_drm_syncobj(type) || (required & ~type->features) ||
       !device->sync->query || !device->sync->transfer)
      return wsi_common_acquire_next_image2(wsi, _device, info, image_index);

   VkResult result = swapchain->acquire_next_image(swapchain, info, image_index);
   if (result != VK_SUCCESS && result != VK_SUBOPTIMAL_KHR)
      return result;

   struct wsi_image *image = swapchain->get_wsi_image(swapchain, *image_index);
   image->acquired = true;

   int pending = -1;
   if (image->explicit_sync[WSI_ES_RELEASE].timeline) {
      uint32_t handles[WSI_ES_COUNT] = {
         image->explicit_sync[WSI_ES_ACQUIRE].handle,
         image->explicit_sync[WSI_ES_RELEASE].handle,
      };
      uint64_t points[WSI_ES_COUNT] = {0};
      if (device->sync->query(device->sync, handles, points, WSI_ES_COUNT, 0)) {
         pending = WSI_ES_COUNT;
      } else {
         for (int i = 0; i < WSI_ES_COUNT; i++) {
            if (points[i] < image->explicit_sync[i].timeline)
               pending = pending < 0 ? i : WSI_ES_COUNT;
         }
      }
   }

   if (info->semaphore != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(vk_semaphore, semaphore, info->semaphore);
      vk_semaphore_reset_temporary(device, semaphore);
      VkResult signal = pvr_wsi_create_acquire_sync(
         device, swapchain, image, VK_SYNC_FEATURE_GPU_WAIT, type, pending,
         &semaphore->permanent, &semaphore->temporary);
      if (signal != VK_SUCCESS)
         return signal;
   }

   if (info->fence != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(vk_fence, fence, info->fence);
      vk_fence_reset_temporary(device, fence);
      VkResult signal = pvr_wsi_create_acquire_sync(
         device, swapchain, image, VK_SYNC_FEATURE_CPU_WAIT, type, pending,
         &fence->permanent, &fence->temporary);
      if (signal != VK_SUCCESS)
         return signal;
   }

   /* The no-blit, unordered present path signals the private throttle fence
    * and the acquire timeline from the same semaphore payloads. If both
    * timeline points are complete, the next present's wait on that private
    * fence can return immediately. The WSI still resets and reuses it.
    */
   if (pending < 0 && device->copy_sync_payloads &&
       !wsi->disable_unordered_submits && !swapchain->present_timing.active &&
       swapchain->blit.type == WSI_SWAPCHAIN_NO_BLIT) {
      VK_FROM_HANDLE(vk_fence, throttle, swapchain->fences[*image_index]);
      if (throttle && !throttle->temporary)
         throttle->temporary = &vk_sync_dummy_signaled;
   }

   if (wsi->set_memory_ownership)
      wsi->set_memory_ownership(_device, image->memory, true);
   return result;
}

VkResult pvr_AcquireNextImageKHR(VkDevice device,
                                VkSwapchainKHR swapchain,
                                uint64_t timeout,
                                VkSemaphore semaphore,
                                VkFence fence,
                                uint32_t *image_index)
{
   const VkAcquireNextImageInfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_ACQUIRE_NEXT_IMAGE_INFO_KHR,
      .swapchain = swapchain,
      .timeout = timeout,
      .semaphore = semaphore,
      .fence = fence,
      .deviceMask = 1,
   };
   return pvr_AcquireNextImage2KHR(device, &info, image_index);
}

VkResult
pvr_CreateSwapchainKHR(VkDevice device,
                       const VkSwapchainCreateInfoKHR *info,
                       const VkAllocationCallbacks *allocator,
                       VkSwapchainKHR *swapchain)
{
   ICD_FROM_HANDLE(VkIcdSurfaceBase, surface, info->surface);
   if (surface->platform != VK_ICD_WSI_PLATFORM_WAYLAND ||
       info->presentMode != VK_PRESENT_MODE_MAILBOX_KHR ||
       info->minImageCount >= 48 || info->imageArrayLayers != 1 ||
       vk_find_struct_const(info->pNext, SWAPCHAIN_PRESENT_MODES_CREATE_INFO_KHR))
      return wsi_CreateSwapchainKHR(device, info, allocator, swapchain);

   /* Keep additional allocations available while the compositor owns its
    * current and pending buffers. The FIFO image count still controls latency.
    */
   const unsigned cpp = vk_format_get_blocksize(info->imageFormat);
   const uint64_t pixels = (uint64_t)info->imageExtent.width * info->imageExtent.height;
   if (!pixels || !cpp)
      return wsi_CreateSwapchainKHR(device, info, allocator, swapchain);

   /* Account for the linear compression header and reserve room for stride
    * and allocation alignment. Limit growth for larger surfaces.
    */
   const uint64_t body = pixels * cpp;
   const uint64_t allocation = align64(body + body / 32, 4096);
   const uint32_t image_budget = MIN2(48, (96ull << 20) / allocation);
   if (image_budget <= info->minImageCount)
      return wsi_CreateSwapchainKHR(device, info, allocator, swapchain);

   VkSwapchainCreateInfoKHR with_slack = *info;
   with_slack.minImageCount = image_budget;
   return wsi_CreateSwapchainKHR(device, &with_slack, allocator, swapchain);
}

VkResult pvr_QueuePresentKHR(VkQueue _queue,
                             const VkPresentInfoKHR *pPresentInfo)
{
   VK_FROM_HANDLE(pvr_queue, queue, _queue);
   /* A direct present can wait on acquire without submitting rendering.
    * Give the WSI copy helper a kernel payload so it consumes the temporary
    * state as it does for regular present wait semaphores.
    */
   struct vk_device *device = &queue->device->vk;
   for (uint32_t i = 0; i < pPresentInfo->waitSemaphoreCount; i++) {
      VK_FROM_HANDLE(vk_semaphore, semaphore, pPresentInfo->pWaitSemaphores[i]);
      if (semaphore->temporary != &vk_sync_dummy_signaled)
         continue;
      struct vk_sync *signaled;
      VkResult alloc = vk_sync_create(device, semaphore->permanent.type,
                                       0, 1, &signaled);
      if (alloc != VK_SUCCESS)
         return alloc;
      semaphore->temporary = signaled;
   }

   VkResult result = wsi_common_queue_present(&queue->device->pdevice->wsi_device,
                                     &queue->vk,
                                     pPresentInfo);
   if (result != VK_SUCCESS)
      return result;

   p_atomic_inc(&queue->device->global_queue_present_count);

   return VK_SUCCESS;
}
