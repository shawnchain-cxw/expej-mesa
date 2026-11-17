/*
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 */

/*
 * Copyright (c) 2026 Shawn Chain (Expej modifications)
 */

#include <stdlib.h>
#include <string.h>
#include "vk_descriptors.h"
#include "vk_alloc.h"
#include "vk_common_entrypoints.h"
#include "util/macros.h"

struct binding_with_flags {
   VkDescriptorSetLayoutBinding binding;
   VkDescriptorBindingFlags flags;
};

static int
binding_compare(const void* av, const void *bv)
{
   const struct binding_with_flags *a = (const struct binding_with_flags*)av;
   const struct binding_with_flags *b = (const struct binding_with_flags*)bv;
 
   return (a->binding.binding < b->binding.binding) ? -1 :
          (a->binding.binding > b->binding.binding) ? 1 : 0;
}
 
VkResult
vk_create_sorted_bindings_alloc(
   const VkDescriptorSetLayoutBinding *bindings, unsigned count,
   VkDescriptorSetLayoutBinding **sorted_bindings,
   const VkDescriptorSetLayoutBindingFlagsCreateInfo *binding_flags_info,
   VkDescriptorBindingFlags **sorted_binding_flags,
   const VkAllocationCallbacks *alloc)
{
   *sorted_bindings = NULL;
   if (sorted_binding_flags)
      *sorted_binding_flags = NULL;
   if (!count)
      return VK_SUCCESS;

   const bool has_flags = binding_flags_info && binding_flags_info->bindingCount;
   assert(!has_flags || (sorted_binding_flags && binding_flags_info->bindingCount == count));

   VkDescriptorSetLayoutBinding *sorted =
      vk_alloc(alloc, count * sizeof(*sorted), _Alignof(VkDescriptorSetLayoutBinding),
               VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
   if (!sorted)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   VkDescriptorBindingFlags *flags = NULL;
   if (has_flags) {
      flags = vk_alloc(alloc, count * sizeof(*flags), _Alignof(VkDescriptorBindingFlags),
                       VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
      if (!flags)
         goto fail;
   }

   struct binding_with_flags *bwfs =
      vk_alloc(alloc, count * sizeof(*bwfs), _Alignof(struct binding_with_flags),
               VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
   if (!bwfs)
      goto fail;

   for (unsigned i = 0; i < count; i++) {
      bwfs[i].binding = bindings[i];
      bwfs[i].flags = has_flags ? binding_flags_info->pBindingFlags[i] : 0;
   }

   qsort(bwfs, count, sizeof(*bwfs), binding_compare);

   for (unsigned i = 0; i < count; i++) {
      sorted[i] = bwfs[i].binding;
      if (flags)
         flags[i] = bwfs[i].flags;
   }

   vk_free(alloc, bwfs);
   *sorted_bindings = sorted;
   if (sorted_binding_flags)
      *sorted_binding_flags = flags;
   return VK_SUCCESS;

fail:
   vk_free(alloc, flags);
   vk_free(alloc, sorted);
   return VK_ERROR_OUT_OF_HOST_MEMORY;
}

VkResult
vk_create_sorted_bindings(const VkDescriptorSetLayoutBinding *bindings, unsigned count,
                          VkDescriptorSetLayoutBinding **sorted_bindings,
                          const VkDescriptorSetLayoutBindingFlagsCreateInfo *binding_flags_info,
                          VkDescriptorBindingFlags **sorted_binding_flags)
{
   return vk_create_sorted_bindings_alloc(bindings, count, sorted_bindings,
                                         binding_flags_info, sorted_binding_flags,
                                         vk_default_allocator());
}

/*
 * For drivers that don't have mutable state in buffers, images, image views, or
 * samplers, there's no need to save/restore anything to get the same
 * descriptor back as long as the user uses the same GPU virtual address. In
 * this case, the following EXT_descriptor_buffer functions are trivial.
 */
VKAPI_ATTR VkResult VKAPI_CALL
vk_common_GetBufferOpaqueCaptureDescriptorDataEXT(VkDevice device,
                                                  const VkBufferCaptureDescriptorDataInfoEXT *pInfo,
                                                  void *pData)
{
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
vk_common_GetImageOpaqueCaptureDescriptorDataEXT(VkDevice device,
                                                 const VkImageCaptureDescriptorDataInfoEXT *pInfo,
                                                 void *pData)
{
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
vk_common_GetImageViewOpaqueCaptureDescriptorDataEXT(VkDevice device,
                                                     const VkImageViewCaptureDescriptorDataInfoEXT *pInfo,
                                                     void *pData)
{
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
vk_common_GetSamplerOpaqueCaptureDescriptorDataEXT(VkDevice _device,
                                                   const VkSamplerCaptureDescriptorDataInfoEXT *pInfo,
                                                   void *pData)
{
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
vk_common_GetAccelerationStructureOpaqueCaptureDescriptorDataEXT(VkDevice device,
                                                                 const VkAccelerationStructureCaptureDescriptorDataInfoEXT *pInfo,
                                                                 void *pData)
{
   return VK_SUCCESS;
}
