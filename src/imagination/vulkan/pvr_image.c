/*
 * Copyright © 2022 Imagination Technologies Ltd.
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

#include "pvr_image.h"

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "drm-uapi/drm_fourcc.h"
#include "pvr_buffer.h"
#include "pvr_debug.h"
#include "pvr_device.h"
#include "pvr_device_info.h"
#include "pvr_entrypoints.h"
#include "pvr_formats.h"
#include "pvr_macros.h"
#include "pvr_physical_device.h"
#include "pvr_tex_state.h"
#include "util/macros.h"
#include "util/u_math.h"
#include "vk_format.h"
#include "vk_image.h"
#include "vk_internal_exts.h"
#include "vk_log.h"
#include "vk_object.h"
#include "vk_util.h"
#include "wsi_common.h"

static void pvr_image_init_memlayout(struct pvr_image *image)
{
   switch (image->vk.tiling) {
   default:
      UNREACHABLE("bad VkImageTiling");
   case VK_IMAGE_TILING_OPTIMAL:
      if (image->vk.wsi_legacy_scanout ||
          vk_format_get_ycbcr_info(image->vk.format))
         image->memlayout = PVR_MEMLAYOUT_LINEAR;
      else if (image->vk.image_type == VK_IMAGE_TYPE_3D)
         image->memlayout = PVR_MEMLAYOUT_3DTWIDDLED;
      else
         image->memlayout = PVR_MEMLAYOUT_TWIDDLED;
      break;
   case VK_IMAGE_TILING_LINEAR:
      image->memlayout = PVR_MEMLAYOUT_LINEAR;
      break;
   case VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT:
      image->memlayout = PVR_MEMLAYOUT_LINEAR;
      break;
   }
}

static void pvr_image_plane_init_physical_extent(
   struct pvr_image *image,
   const VkImageCreateInfo *pCreateInfo,
   unsigned pbe_stride_align,
   const struct vk_format_ycbcr_info *ycbcr_info,
   uint8_t i)
{
   struct pvr_image_plane *plane = &image->planes[i];
   /* clang-format off */
   if (image->vk.mip_levels > 1 ||
      image->memlayout == PVR_MEMLAYOUT_TWIDDLED ||
      image->memlayout == PVR_MEMLAYOUT_3DTWIDDLED) {
      /* clang-format on */
      plane->physical_extent.width =
         util_next_power_of_two(image->vk.extent.width);
      plane->physical_extent.height =
         util_next_power_of_two(image->vk.extent.height);
      plane->physical_extent.depth =
         util_next_power_of_two(image->vk.extent.depth);
   } else {
      assert(image->memlayout == PVR_MEMLAYOUT_LINEAR);
      plane->physical_extent = image->vk.extent;

      /* Align the image for being rendered to (written by the PBE). */
      if (image->fbc == PVR_FBC_16X4)
         pbe_stride_align = MAX2(pbe_stride_align, pvr_fbc_block_width(image->fbc));
      plane->physical_extent.width =
         align(plane->physical_extent.width, pbe_stride_align);

      if (image->vk.tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) {
         const VkImageDrmFormatModifierExplicitCreateInfoEXT *explicit_mod =
            vk_find_struct_const(
               pCreateInfo->pNext,
               IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT);
         if (explicit_mod) {
            const uint32_t bpp =
              vk_format_get_blocksize(image->vk.format);
            plane->physical_extent.width =
              explicit_mod->pPlaneLayouts[i].rowPitch / bpp;
         }
      }
   }

   if (ycbcr_info) {
      plane->physical_extent.width /=
         ycbcr_info->planes[i].denominator_scales[0];
      plane->physical_extent.height /=
         ycbcr_info->planes[i].denominator_scales[1];
   }
}

static void pvr_image_init_physical_extent(struct pvr_image *image,
                                           const VkImageCreateInfo *pCreateInfo,
                                           unsigned pbe_stride_align)
{
   assert(image->memlayout != PVR_MEMLAYOUT_UNDEFINED);

   const struct vk_format_ycbcr_info *ycbcr_info =
      vk_format_get_ycbcr_info(image->vk.format);

   for (uint8_t plane = 0; plane < image->plane_count; plane++) {
      pvr_image_plane_init_physical_extent(image,
                                           pCreateInfo,
                                           pbe_stride_align,
                                           ycbcr_info,
                                           plane);
   }
}

static void pvr_image_plane_setup_mip_levels(struct pvr_image *image, uint8_t i)
{
   struct pvr_image_plane *plane = &image->planes[i];
   VkFormat plane_format = vk_format_get_plane_format(image->vk.format, i);

   const uint32_t extent_alignment =
      image->vk.image_type == VK_IMAGE_TYPE_3D ? 4 : 1;
   const unsigned int cpp = vk_format_get_blocksize(plane_format);
   VkExtent3D extent =
      vk_image_extent_to_elements(&image->vk, plane->physical_extent);

   assert(image->vk.mip_levels <= ARRAY_SIZE(plane->mip_levels));

   plane->layer_size = 0;

   for (uint32_t i = 0; i < image->vk.mip_levels; i++) {
      struct pvr_mip_level *mip_level = &plane->mip_levels[i];

      mip_level->pitch = cpp * align(extent.width, extent_alignment);
      mip_level->height_pitch = align(extent.height, extent_alignment);
      mip_level->size = image->vk.samples * mip_level->pitch *
                        mip_level->height_pitch *
                        align(extent.depth, extent_alignment);
      mip_level->offset = plane->layer_size;

      plane->layer_size += mip_level->size;

      extent.height = u_minify(extent.height, 1);
      extent.width = u_minify(extent.width, 1);
      extent.depth = u_minify(extent.depth, 1);
   }

   if (image->vk.mip_levels > 1) {
      /* The hw calculates layer strides as if a full mip chain up until 1x1x1
       * were present so we need to account for that in the `layer_size`.
       */
      while (extent.height != 1 || extent.width != 1 || extent.depth != 1) {
         const uint32_t height_pitch = align(extent.height, extent_alignment);
         const uint32_t pitch = cpp * align(extent.width, extent_alignment);

         plane->layer_size += image->vk.samples * pitch * height_pitch *
                              align(extent.depth, extent_alignment);

         extent.height = u_minify(extent.height, 1);
         extent.width = u_minify(extent.width, 1);
         extent.depth = u_minify(extent.depth, 1);
      }
   }

   /* TODO: It might be useful to store the alignment in the image so it can be
    * checked (via an assert?) when setting
    * RGX_CR_TPU_TAG_CEM_4K_FACE_PACKING_EN, assuming this is where the
    * requirement comes from.
    */
   if (image->vk.array_layers > 1)
      plane->layer_size = align64(plane->layer_size, image->alignment);

   plane->size = plane->layer_size * image->vk.array_layers;
}

static void pvr_image_setup_mip_levels(struct pvr_image *image)
{
   VkDeviceSize offset = 0;
   for (uint8_t plane = 0; plane < image->plane_count; plane++) {
      pvr_image_plane_setup_mip_levels(image, plane);

      offset = align(offset, image->alignment);
      image->planes[plane].offset = offset;
      offset += image->planes[plane].size;
   }

   image->total_size = offset;
}

static unsigned get_pbe_stride_align(const struct pvr_device_info *dev_info);

static bool pvr_image_view_formats_may_fbc(const VkImageCreateInfo *info);

static VkResult pvr_pick_modifier(const struct pvr_device_info *dev_info,
                                  const VkImageCreateInfo *info,
                                  unsigned stride_align,
                                  uint64_t *modifier)
{
   const VkImageDrmFormatModifierListCreateInfoEXT *list =
      vk_find_struct_const(info->pNext, IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT);
   const VkImageDrmFormatModifierExplicitCreateInfoEXT *explicit_mod =
      vk_find_struct_const(info->pNext, IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT);
   const bool can_compress =
      pvr_fbc_modifier_supported(dev_info, info->format) &&
      info->imageType == VK_IMAGE_TYPE_2D &&
      info->extent.width % 16 == 0 && info->extent.width % stride_align == 0 &&
      info->extent.height % 4 == 0 &&
      info->samples == VK_SAMPLE_COUNT_1_BIT &&
      info->mipLevels == 1 && info->arrayLayers == 1 &&
      !(info->usage & ~PVR_FBC_MODIFIER_USAGE) &&
      !(info->flags & ~PVR_FBC_MODIFIER_FLAGS) &&
      pvr_image_view_formats_may_fbc(info);

   *modifier = DRM_FORMAT_MOD_INVALID;
   if (list) {
      for (uint32_t i = 0; i < list->drmFormatModifierCount; i++) {
         const uint64_t candidate = list->pDrmFormatModifiers[i];
         if (candidate == PVR_FORMAT_MOD_FBCDC_16X4_V13 && can_compress) {
            *modifier = candidate;
            break;
         }
         if (candidate == DRM_FORMAT_MOD_LINEAR)
            *modifier = candidate;
      }
   }

   if (explicit_mod) {
      const VkSubresourceLayout *plane = explicit_mod->pPlaneLayouts;
      const uint64_t candidate = explicit_mod->drmFormatModifier;
      const bool fbc = candidate == PVR_FORMAT_MOD_FBCDC_16X4_V13;
      const uint32_t bpp = vk_format_get_blocksize(info->format);
      const VkDeviceSize pitch = (VkDeviceSize)info->extent.width * bpp;

      if (candidate != DRM_FORMAT_MOD_LINEAR && !(fbc && can_compress))
         return VK_ERROR_FORMAT_NOT_SUPPORTED;

      if (explicit_mod->drmFormatModifierPlaneCount != 1 || plane->offset ||
          plane->rowPitch < pitch || plane->rowPitch % (bpp * stride_align) ||
          (fbc && plane->rowPitch != pitch))
         return VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT;

      *modifier = candidate;
   }

   return *modifier == DRM_FORMAT_MOD_INVALID ?
      VK_ERROR_FORMAT_NOT_SUPPORTED : VK_SUCCESS;
}

VkResult pvr_CreateImage(VkDevice _device,
                         const VkImageCreateInfo *pCreateInfo,
                         const VkAllocationCallbacks *pAllocator,
                         VkImage *pImage)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   struct pvr_image *image;

   if (wsi_common_is_swapchain_image(pCreateInfo)) {
      return wsi_common_create_swapchain_image(&device->pdevice->wsi_device,
                                               pCreateInfo,
                                               pImage);
   }

   image =
      vk_image_create(&device->vk, pCreateInfo, pAllocator, sizeof(*image));
   if (!image)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   VkResult result = pvr_image_init(device, pCreateInfo, image);
   if (result != VK_SUCCESS) {
      vk_image_destroy(&device->vk, pAllocator, &image->vk);
      return vk_error(device, result);
   }

   *pImage = pvr_image_to_handle(image);

   return VK_SUCCESS;
}

void pvr_DestroyImage(VkDevice _device,
                      VkImage _image,
                      const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_image, image, _image);

   if (!image)
      return;

   pvr_image_fini(device, image);
   vk_image_destroy(&device->vk, pAllocator, &image->vk);
}

/* Whether all the formats the image may be viewed with (it may only be viewed
 * with its own format unless it is mutable) differ from its format at most in
 * being sRGB, which TFBC data does not depend on.
 */
static bool pvr_image_view_formats_may_fbc(const VkImageCreateInfo *pCreateInfo)
{
   if (!(pCreateInfo->flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT))
      return true;

   const VkImageFormatListCreateInfo *format_list =
      vk_find_struct_const(pCreateInfo->pNext, IMAGE_FORMAT_LIST_CREATE_INFO);
   if (!format_list || !format_list->viewFormatCount)
      return false;

   const enum pipe_format format =
      util_format_linear(vk_format_to_pipe_format(pCreateInfo->format));
   for (uint32_t i = 0; i < format_list->viewFormatCount; i++) {
      const VkFormat view_format = format_list->pViewFormats[i];
      if (util_format_linear(vk_format_to_pipe_format(view_format)) != format)
         return false;
   }

   return true;
}

bool pvr_device_has_fbc(const struct pvr_device_info *dev_info)
{
   return PVR_HAS_FEATURE(dev_info, tpu_image_state_v2) &&
          PVR_GET_FEATURE_VALUE(dev_info, fbcdc_algorithm, 0) == 50;
}

bool pvr_device_supports_fbc(const struct pvr_device_info *dev_info)
{
   return !PVR_IS_DEBUG_SET(NO_FBC) && pvr_device_has_fbc(dev_info);
}

bool pvr_fbc_modifier_supported(const struct pvr_device_info *dev_info,
                                VkFormat format)
{
   return pvr_get_packed_bvnc(dev_info) == PVR_BVNC_PACK(36, 56, 104, 183) &&
          pvr_device_supports_fbc(dev_info) && pvr_image_format_may_fbc(format);
}

VkResult pvr_image_init(struct pvr_device *device,
                    const VkImageCreateInfo *pCreateInfo,
                    struct pvr_image *image)
{
   const struct pvr_device_info *dev_info = &device->pdevice->dev_info;
   const unsigned pbe_stride_align = get_pbe_stride_align(dev_info);

   image->plane_count = vk_format_get_plane_count(image->vk.format);
   image->alignment = device->pdevice->ws->page_size;

   if (pCreateInfo->tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) {
      VkResult result = pvr_pick_modifier(dev_info, pCreateInfo, pbe_stride_align,
                                          &image->vk.drm_format_mod);
      if (result != VK_SUCCESS)
         return result;
   }

   pvr_image_init_memlayout(image);

   /* Lossless TFBC for plain colour targets: the PBE compresses blocks in
    * place and the TPU decompresses them. Writers other than the PBE (host
    * copies, storage, ...) can't keep the headers in step, hence the usage
    * limit; transfers write through the PBE.
    */
   VkImageCreateFlags fbc_flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
   const struct wsi_image_create_info *wsi =
      vk_find_struct_const(pCreateInfo->pNext, WSI_IMAGE_CREATE_INFO_MESA);

   /* Swapchain aliases inherit the same create info and backing memory. */
   if (wsi && wsi->headless_private)
      fbc_flags |= VK_IMAGE_CREATE_ALIAS_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;

   const bool can_compress = pvr_device_supports_fbc(dev_info) &&
                image->memlayout == PVR_MEMLAYOUT_TWIDDLED &&
                image->vk.extent.width >= 8 &&
                image->vk.extent.height >= 8 &&
                image->vk.image_type == VK_IMAGE_TYPE_2D &&
                image->vk.samples == VK_SAMPLE_COUNT_1_BIT &&
                image->vk.mip_levels == 1 && image->vk.array_layers == 1 &&
                image->plane_count == 1 &&
                !(pCreateInfo->flags & ~fbc_flags) &&
                pvr_image_view_formats_may_fbc(pCreateInfo) &&
                !image->vk.external_handle_types &&
                (pCreateInfo->usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) &&
                !(pCreateInfo->usage & ~PVR_FBC_MODIFIER_USAGE) &&
                pvr_image_format_may_fbc(image->vk.format);
   if (image->vk.drm_format_mod == PVR_FORMAT_MOD_FBCDC_16X4_V13)
      image->fbc = PVR_FBC_16X4;
   else
      image->fbc = can_compress ? PVR_FBC_8X8 : PVR_FBC_NONE;

   pvr_image_init_physical_extent(image, pCreateInfo, pbe_stride_align);
   pvr_image_setup_mip_levels(image);

   if (image->fbc) {
      /* 8 header bytes per 256-byte block of 32bpp data. */
      const VkDeviceSize alignment =
         image->fbc == PVR_FBC_16X4 ? 256 : image->alignment;
      image->fbc_header_size = align64(image->total_size / 32, alignment);
      image->total_size += image->fbc_header_size;
   }

   return VK_SUCCESS;
}

void pvr_image_fini(struct pvr_device *device, struct pvr_image *image)
{
   if (image->vma)
      pvr_unbind_memory(device, image->vma);
}

/* clang-format off */
/* Consider a 4 page buffer object.
 *   _________________________________________
 *  |         |          |         |          |
 *  |_________|__________|_________|__________|
 *                  |
 *                  \__ offset (0.5 page size)
 *
 *                  |___size(2 pages)____|
 *
 *            |__VMA size required (3 pages)__|
 *
 *                  |
 *                  \__ returned dev_addr = vma + offset % page_size
 *
 *   VMA size = align(size + offset % page_size, page_size);
 *
 *   Note: the above handling is currently divided between generic
 *   driver code and winsys layer. Given are the details of how this is
 *   being handled.
 *   * As winsys vma allocation interface does not have offset information,
 *     it can not calculate the extra size needed to adjust for the unaligned
 *     offset. So generic code is responsible for allocating a VMA that has
 *     extra space to deal with the above scenario.
 *   * Remaining work of mapping the vma to bo is done by vma_map interface,
 *     as it contains offset information, we don't need to do any adjustments
 *     in the generic code for this part.
 *
 *  TODO: Look into merging heap_alloc and vma_map into single interface.
 */
/* clang-format on */

VkResult pvr_BindImageMemory2(VkDevice _device,
                              uint32_t bindInfoCount,
                              const VkBindImageMemoryInfo *pBindInfos)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VkResult overall_result = VK_SUCCESS;

   for (uint32_t i = 0; i < bindInfoCount; i++) {
      VK_FROM_HANDLE(pvr_device_memory, mem, pBindInfos[i].memory);
      VK_FROM_HANDLE(pvr_image, image, pBindInfos[i].image);
      VkDeviceSize offset = pBindInfos[i].memoryOffset;
      VkResult result;

#if defined(PVR_USE_WSI_PLATFORM)
      const VkBindImageMemorySwapchainInfoKHR *swapchain_info =
         vk_find_struct_const(pBindInfos[i].pNext,
                              BIND_IMAGE_MEMORY_SWAPCHAIN_INFO_KHR);

      if (swapchain_info && swapchain_info->swapchain != VK_NULL_HANDLE) {
         VkDeviceMemory _swapchain_memory =
            wsi_common_get_memory(swapchain_info->swapchain,
                                  swapchain_info->imageIndex);
         VK_FROM_HANDLE(pvr_device_memory, swapchain_memory, _swapchain_memory);

         mem = swapchain_memory;
         offset = 0;
      }
#endif

      result = pvr_bind_memory(device,
                               mem,
                               offset,
                               image->total_size,
                               image->alignment,
                               &image->vma,
                               &image->dev_addr);
      if (result == VK_SUCCESS && image->fbc)
         image->dev_addr =
            PVR_DEV_ADDR_OFFSET(image->dev_addr, image->fbc_header_size);
      const VkBindMemoryStatusKHR *status =
         vk_find_struct_const(pBindInfos[i].pNext, BIND_MEMORY_STATUS_KHR);
      if (status)
         *status->pResult = result;

      if (result != VK_SUCCESS && overall_result == VK_SUCCESS)
         overall_result = result;
   }

   return overall_result;
}

void pvr_get_image_subresource_layout(const struct pvr_image *image,
                                      const VkImageSubresource *subresource,
                                      VkSubresourceLayout *layout)
{
   const struct pvr_image_plane *plane =
      pvr_plane_from_aspect_const(image, subresource->aspectMask);
   const struct pvr_mip_level *mip_level =
      &plane->mip_levels[subresource->mipLevel];

   layout->offset = plane->offset +
                    subresource->arrayLayer * plane->layer_size +
                    mip_level->offset;
   layout->rowPitch = mip_level->pitch;
   layout->depthPitch = mip_level->pitch * mip_level->height_pitch;
   layout->arrayPitch = plane->layer_size;
   layout->size = mip_level->size;
   if (image->fbc == PVR_FBC_16X4 &&
       subresource->aspectMask == VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT)
      layout->size = image->total_size;
}

void pvr_GetImageSubresourceLayout(VkDevice device,
                                   VkImage _image,
                                   const VkImageSubresource *subresource,
                                   VkSubresourceLayout *layout)
{
   VK_FROM_HANDLE(pvr_image, image, _image);

   pvr_get_image_subresource_layout(image, subresource, layout);
}

void pvr_GetImageSubresourceLayout2KHR(VkDevice device,
                                        VkImage image,
                                        const VkImageSubresource2KHR *pSubresource,
                                        VkSubresourceLayout2KHR *pLayout)
{
   pvr_GetImageSubresourceLayout(device, image, &pSubresource->imageSubresource,
                                 &pLayout->subresourceLayout);
}

void pvr_GetDeviceImageSubresourceLayoutKHR(
   VkDevice _device,
   const VkDeviceImageSubresourceInfoKHR *pInfo,
   VkSubresourceLayout2KHR *pLayout)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   struct pvr_image image = { 0 };

   vk_image_init(&device->vk, &image.vk, pInfo->pCreateInfo);
   if (pvr_image_init(device, pInfo->pCreateInfo, &image) == VK_SUCCESS) {
      pvr_get_image_subresource_layout(&image, &pInfo->pSubresource->imageSubresource,
                                       &pLayout->subresourceLayout);
      pvr_image_fini(device, &image);
   } else {
      pLayout->subresourceLayout = (VkSubresourceLayout){0};
   }
   vk_image_finish(&image.vk);
}

/* Leave this at the very end, to avoid leakage of HW-defs here */
#define PVR_BUILD_ARCH_ROGUE
#include "pvr_csb.h"

static unsigned get_pbe_stride_align(const struct pvr_device_info *dev_info)
{
   return PVR_HAS_FEATURE(dev_info, pbe_stride_align_1pixel)
             ? 1
             : ROGUE_PBESTATE_REG_WORD0_LINESTRIDE_UNIT_SIZE;
}
