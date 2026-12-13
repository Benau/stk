#include "ge_vulkan_driver.hpp"

#include "ge_compressor_bptc_bc7.hpp"
#include "ge_main.hpp"
#include "ge_material_manager.hpp"
#include "ge_spm.hpp"
#include "ge_spm_buffer.hpp"

#include "ge_vulkan_2d_renderer.hpp"
#include "ge_vulkan_attachment_texture.hpp"
#include "ge_vulkan_camera_scene_node.hpp"
#include "ge_vulkan_command_loader.hpp"
#include "ge_vulkan_deferred_fbo.hpp"
#include "ge_vulkan_deferred_fbo_split.hpp"
#include "ge_vulkan_draw_call.hpp"
#include "ge_vulkan_dynamic_buffer.hpp"
#include "ge_vulkan_dynamic_spm_buffer.hpp"
#include "ge_vulkan_features.hpp"
#include "ge_vulkan_final_chain.hpp"
#include "ge_vulkan_hiz_depth.hpp"
#include "ge_vulkan_mesh_cache.hpp"
#include "ge_vulkan_rt_scene.hpp"
#include "ge_vulkan_scene_manager.hpp"
#include "ge_vulkan_screenshot.hpp"
#include "ge_vulkan_target_group.hpp"
#include "ge_vulkan_shader_manager.hpp"
#include "ge_vulkan_shadow_fbo.hpp"
#include "ge_vulkan_skybox_renderer.hpp"
#include "ge_vulkan_texture_descriptor.hpp"

#include "mini_glm.hpp"

#include "ISceneManager.h"
#include "IrrlichtDevice.h"

#ifdef _IRR_COMPILE_WITH_VULKAN_
#include "SDL_vulkan.h"
#ifdef ANDROID
#include "SDL_system.h"
#include <jni.h>
#endif
#include <algorithm>
#include <atomic>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include "../source/Irrlicht/os.h"

extern "C" int enableRayQuery();

extern "C" VKAPI_ATTR VkBool32 VKAPI_CALL debug_callback(
    VkDebugUtilsMessageSeverityFlagBitsEXT message_severity,
    VkDebugUtilsMessageTypeFlagsEXT message_type,
    const VkDebugUtilsMessengerCallbackDataEXT* callback_data,
    void* user_data)
{
    const char* msg_ptr = callback_data->pMessageIdName;
    if (!msg_ptr)
        return VK_FALSE;
    std::string msg = msg_ptr;
    msg += " ";
    msg += callback_data->pMessage;
    if (msg.find("OutputNotConsumed") != std::string::npos ||
        msg.find("BestPractices-PushConstants") != std::string::npos ||
        msg.find("TransitionUndefinedToReadOnly") != std::string::npos)
        return VK_FALSE;

    GE::GELogLevel level = GE::GLL_INFO;
    switch (message_severity)
    {
    case VK_DEBUG_UTILS_MESSAGE_SEVERITY_VERBOSE_BIT_EXT:
        level = GE::GLL_VERBOSE;
        break;
    case VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT:
        level = GE::GLL_INFO;
        break;
    case VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT:
        level = GE::GLL_WARNING;
        break;
    case VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT:
        level = GE::GLL_ERROR;
        break;
    }
    GE::logMessage(level, msg.c_str());
    return VK_FALSE;
};

#if !defined(__APPLE__) || defined(DLOPEN_MOLTENVK)
struct GE_VK_UserPointer
{
    VkInstance instance;
    VkDevice device;
    PFN_vkGetDeviceProcAddr get_device_proc_addr;
    PFN_vkGetInstanceProcAddr get_instance_proc_addr;
};

extern "C" PFN_vkVoidFunction loader(void* user_ptr, const char* name)
{
    VkInstance instance = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    PFN_vkGetDeviceProcAddr get_device_proc_addr = NULL;
    PFN_vkGetInstanceProcAddr get_instance_proc_addr = NULL;

    if (user_ptr)
    {
        instance = ((GE_VK_UserPointer*)user_ptr)->instance;
        device = ((GE_VK_UserPointer*)user_ptr)->device;
        get_device_proc_addr =
            ((GE_VK_UserPointer*)user_ptr)->get_device_proc_addr;
        get_instance_proc_addr =
            ((GE_VK_UserPointer*)user_ptr)->get_instance_proc_addr;
    }

    if (get_instance_proc_addr == NULL)
    {
        get_instance_proc_addr =
            (PFN_vkGetInstanceProcAddr)SDL_Vulkan_GetVkGetInstanceProcAddr();
        if (user_ptr)
        {
            ((GE_VK_UserPointer*)user_ptr)->get_instance_proc_addr =
                get_instance_proc_addr;
        }
    }

    // From vulkan.c glad2 with loader enabled
    static std::set<std::string> device_function =
    {{
        "vkAcquireFullScreenExclusiveModeEXT",
        "vkAcquireNextImage2KHR",
        "vkAcquireNextImageKHR",
        "vkAcquirePerformanceConfigurationINTEL",
        "vkAcquireProfilingLockKHR",
        "vkAllocateCommandBuffers",
        "vkAllocateDescriptorSets",
        "vkAllocateMemory",
        "vkBeginCommandBuffer",
        "vkBindAccelerationStructureMemoryKHR",
        "vkBindAccelerationStructureMemoryNV",
        "vkBindBufferMemory",
        "vkBindBufferMemory2",
        "vkBindBufferMemory2KHR",
        "vkBindImageMemory",
        "vkBindImageMemory2",
        "vkBindImageMemory2KHR",
        "vkBuildAccelerationStructureKHR",
        "vkCmdBeginConditionalRenderingEXT",
        "vkCmdBeginDebugUtilsLabelEXT",
        "vkCmdBeginQuery",
        "vkCmdBeginQueryIndexedEXT",
        "vkCmdBeginRendering",
        "vkCmdBeginRenderingKHR",
        "vkCmdBeginRenderPass",
        "vkCmdBeginRenderPass2",
        "vkCmdBeginRenderPass2KHR",
        "vkCmdBeginTransformFeedbackEXT",
        "vkCmdBindDescriptorSets",
        "vkCmdBindIndexBuffer",
        "vkCmdBindPipeline",
        "vkCmdBindPipelineShaderGroupNV",
        "vkCmdBindShadingRateImageNV",
        "vkCmdBindTransformFeedbackBuffersEXT",
        "vkCmdBindVertexBuffers",
        "vkCmdBindVertexBuffers2EXT",
        "vkCmdBlitImage",
        "vkCmdBuildAccelerationStructureIndirectKHR",
        "vkCmdBuildAccelerationStructureKHR",
        "vkCmdBuildAccelerationStructureNV",
        "vkCmdClearAttachments",
        "vkCmdClearColorImage",
        "vkCmdClearDepthStencilImage",
        "vkCmdCopyAccelerationStructureKHR",
        "vkCmdCopyAccelerationStructureNV",
        "vkCmdCopyAccelerationStructureToMemoryKHR",
        "vkCmdCopyBuffer",
        "vkCmdCopyBufferToImage",
        "vkCmdCopyImage",
        "vkCmdCopyImageToBuffer",
        "vkCmdCopyMemoryToAccelerationStructureKHR",
        "vkCmdCopyQueryPoolResults",
        "vkCmdDebugMarkerBeginEXT",
        "vkCmdDebugMarkerEndEXT",
        "vkCmdDebugMarkerInsertEXT",
        "vkCmdDispatch",
        "vkCmdDispatchBase",
        "vkCmdDispatchBaseKHR",
        "vkCmdDispatchIndirect",
        "vkCmdDraw",
        "vkCmdDrawIndexed",
        "vkCmdDrawIndexedIndirect",
        "vkCmdDrawIndexedIndirectCount",
        "vkCmdDrawIndexedIndirectCountAMD",
        "vkCmdDrawIndexedIndirectCountKHR",
        "vkCmdDrawIndirect",
        "vkCmdDrawIndirectByteCountEXT",
        "vkCmdDrawIndirectCount",
        "vkCmdDrawIndirectCountAMD",
        "vkCmdDrawIndirectCountKHR",
        "vkCmdDrawMeshTasksIndirectCountNV",
        "vkCmdDrawMeshTasksIndirectNV",
        "vkCmdDrawMeshTasksNV",
        "vkCmdEndConditionalRenderingEXT",
        "vkCmdEndDebugUtilsLabelEXT",
        "vkCmdEndQuery",
        "vkCmdEndQueryIndexedEXT",
        "vkCmdEndRendering",
        "vkCmdEndRenderingKHR",
        "vkCmdEndRenderPass",
        "vkCmdEndRenderPass2",
        "vkCmdEndRenderPass2KHR",
        "vkCmdEndTransformFeedbackEXT",
        "vkCmdExecuteCommands",
        "vkCmdExecuteGeneratedCommandsNV",
        "vkCmdFillBuffer",
        "vkCmdInsertDebugUtilsLabelEXT",
        "vkCmdNextSubpass",
        "vkCmdNextSubpass2",
        "vkCmdNextSubpass2KHR",
        "vkCmdPipelineBarrier",
        "vkCmdPreprocessGeneratedCommandsNV",
        "vkCmdPushConstants",
        "vkCmdPushDescriptorSetKHR",
        "vkCmdPushDescriptorSetWithTemplateKHR",
        "vkCmdResetEvent",
        "vkCmdResetQueryPool",
        "vkCmdResolveImage",
        "vkCmdSetBlendConstants",
        "vkCmdSetCheckpointNV",
        "vkCmdSetCoarseSampleOrderNV",
        "vkCmdSetCullModeEXT",
        "vkCmdSetDepthBias",
        "vkCmdSetDepthBounds",
        "vkCmdSetDepthBoundsTestEnableEXT",
        "vkCmdSetDepthCompareOpEXT",
        "vkCmdSetDepthTestEnableEXT",
        "vkCmdSetDepthWriteEnableEXT",
        "vkCmdSetDeviceMask",
        "vkCmdSetDeviceMaskKHR",
        "vkCmdSetDiscardRectangleEXT",
        "vkCmdSetEvent",
        "vkCmdSetExclusiveScissorNV",
        "vkCmdSetFrontFaceEXT",
        "vkCmdSetLineStippleEXT",
        "vkCmdSetLineWidth",
        "vkCmdSetPerformanceMarkerINTEL",
        "vkCmdSetPerformanceOverrideINTEL",
        "vkCmdSetPerformanceStreamMarkerINTEL",
        "vkCmdSetPrimitiveTopologyEXT",
        "vkCmdSetRenderingAttachmentLocations",
        "vkCmdSetRenderingAttachmentLocationsKHR",
        "vkCmdSetRenderingInputAttachmentIndices",
        "vkCmdSetRenderingInputAttachmentIndicesKHR",
        "vkCmdSetSampleLocationsEXT",
        "vkCmdSetScissor",
        "vkCmdSetScissorWithCountEXT",
        "vkCmdSetStencilCompareMask",
        "vkCmdSetStencilOpEXT",
        "vkCmdSetStencilReference",
        "vkCmdSetStencilTestEnableEXT",
        "vkCmdSetStencilWriteMask",
        "vkCmdSetViewport",
        "vkCmdSetViewportShadingRatePaletteNV",
        "vkCmdSetViewportWScalingNV",
        "vkCmdSetViewportWithCountEXT",
        "vkCmdTraceRaysIndirectKHR",
        "vkCmdTraceRaysKHR",
        "vkCmdTraceRaysNV",
        "vkCmdUpdateBuffer",
        "vkCmdWaitEvents",
        "vkCmdWriteAccelerationStructuresPropertiesKHR",
        "vkCmdWriteAccelerationStructuresPropertiesNV",
        "vkCmdWriteBufferMarkerAMD",
        "vkCmdWriteTimestamp",
        "vkCompileDeferredNV",
        "vkCopyAccelerationStructureKHR",
        "vkCopyAccelerationStructureToMemoryKHR",
        "vkCopyMemoryToAccelerationStructureKHR",
        "vkCreateAccelerationStructureKHR",
        "vkCreateAccelerationStructureNV",
        "vkCreateBuffer",
        "vkCreateBufferView",
        "vkCreateCommandPool",
        "vkCreateComputePipelines",
        "vkCreateDeferredOperationKHR",
        "vkCreateDescriptorPool",
        "vkCreateDescriptorSetLayout",
        "vkCreateDescriptorUpdateTemplate",
        "vkCreateDescriptorUpdateTemplateKHR",
        "vkCreateEvent",
        "vkCreateFence",
        "vkCreateFramebuffer",
        "vkCreateGraphicsPipelines",
        "vkCreateImage",
        "vkCreateImageView",
        "vkCreateIndirectCommandsLayoutNV",
        "vkCreatePipelineCache",
        "vkCreatePipelineLayout",
        "vkCreatePrivateDataSlotEXT",
        "vkCreateQueryPool",
        "vkCreateRayTracingPipelinesKHR",
        "vkCreateRayTracingPipelinesNV",
        "vkCreateRenderPass",
        "vkCreateRenderPass2",
        "vkCreateRenderPass2KHR",
        "vkCreateSampler",
        "vkCreateSamplerYcbcrConversion",
        "vkCreateSamplerYcbcrConversionKHR",
        "vkCreateSemaphore",
        "vkCreateShaderModule",
        "vkCreateSharedSwapchainsKHR",
        "vkCreateSwapchainKHR",
        "vkCreateValidationCacheEXT",
        "vkDebugMarkerSetObjectNameEXT",
        "vkDebugMarkerSetObjectTagEXT",
        "vkDeferredOperationJoinKHR",
        "vkDestroyAccelerationStructureKHR",
        "vkDestroyAccelerationStructureNV",
        "vkDestroyBuffer",
        "vkDestroyBufferView",
        "vkDestroyCommandPool",
        "vkDestroyDeferredOperationKHR",
        "vkDestroyDescriptorPool",
        "vkDestroyDescriptorSetLayout",
        "vkDestroyDescriptorUpdateTemplate",
        "vkDestroyDescriptorUpdateTemplateKHR",
        "vkDestroyDevice",
        "vkDestroyEvent",
        "vkDestroyFence",
        "vkDestroyFramebuffer",
        "vkDestroyImage",
        "vkDestroyImageView",
        "vkDestroyIndirectCommandsLayoutNV",
        "vkDestroyPipeline",
        "vkDestroyPipelineCache",
        "vkDestroyPipelineLayout",
        "vkDestroyPrivateDataSlotEXT",
        "vkDestroyQueryPool",
        "vkDestroyRenderPass",
        "vkDestroySampler",
        "vkDestroySamplerYcbcrConversion",
        "vkDestroySamplerYcbcrConversionKHR",
        "vkDestroySemaphore",
        "vkDestroyShaderModule",
        "vkDestroySwapchainKHR",
        "vkDestroyValidationCacheEXT",
        "vkDeviceWaitIdle",
        "vkDisplayPowerControlEXT",
        "vkEndCommandBuffer",
        "vkFlushMappedMemoryRanges",
        "vkFreeCommandBuffers",
        "vkFreeDescriptorSets",
        "vkFreeMemory",
        "vkGetAccelerationStructureDeviceAddressKHR",
        "vkGetAccelerationStructureHandleNV",
        "vkGetAccelerationStructureMemoryRequirementsKHR",
        "vkGetAccelerationStructureMemoryRequirementsNV",
        "vkGetAndroidHardwareBufferPropertiesANDROID",
        "vkGetBufferDeviceAddress",
        "vkGetBufferDeviceAddressEXT",
        "vkGetBufferDeviceAddressKHR",
        "vkGetBufferMemoryRequirements",
        "vkGetBufferMemoryRequirements2",
        "vkGetBufferMemoryRequirements2KHR",
        "vkGetBufferOpaqueCaptureAddress",
        "vkGetBufferOpaqueCaptureAddressKHR",
        "vkGetCalibratedTimestampsEXT",
        "vkGetDeferredOperationMaxConcurrencyKHR",
        "vkGetDeferredOperationResultKHR",
        "vkGetDescriptorSetLayoutSupport",
        "vkGetDescriptorSetLayoutSupportKHR",
        "vkGetDeviceAccelerationStructureCompatibilityKHR",
        "vkGetDeviceGroupPeerMemoryFeatures",
        "vkGetDeviceGroupPeerMemoryFeaturesKHR",
        "vkGetDeviceGroupPresentCapabilitiesKHR",
        "vkGetDeviceGroupSurfacePresentModes2EXT",
        "vkGetDeviceGroupSurfacePresentModesKHR",
        "vkGetDeviceMemoryCommitment",
        "vkGetDeviceMemoryOpaqueCaptureAddress",
        "vkGetDeviceMemoryOpaqueCaptureAddressKHR",
        "vkGetDeviceProcAddr",
        "vkGetDeviceQueue",
        "vkGetDeviceQueue2",
        "vkGetEventStatus",
        "vkGetFenceFdKHR",
        "vkGetFenceStatus",
        "vkGetFenceWin32HandleKHR",
        "vkGetGeneratedCommandsMemoryRequirementsNV",
        "vkGetImageDrmFormatModifierPropertiesEXT",
        "vkGetImageMemoryRequirements",
        "vkGetImageMemoryRequirements2",
        "vkGetImageMemoryRequirements2KHR",
        "vkGetImageSparseMemoryRequirements",
        "vkGetImageSparseMemoryRequirements2",
        "vkGetImageSparseMemoryRequirements2KHR",
        "vkGetImageSubresourceLayout",
        "vkGetImageViewAddressNVX",
        "vkGetImageViewHandleNVX",
        "vkGetMemoryAndroidHardwareBufferANDROID",
        "vkGetMemoryFdKHR",
        "vkGetMemoryFdPropertiesKHR",
        "vkGetMemoryHostPointerPropertiesEXT",
        "vkGetMemoryWin32HandleKHR",
        "vkGetMemoryWin32HandleNV",
        "vkGetMemoryWin32HandlePropertiesKHR",
        "vkGetPastPresentationTimingGOOGLE",
        "vkGetPerformanceParameterINTEL",
        "vkGetPipelineCacheData",
        "vkGetPipelineExecutableInternalRepresentationsKHR",
        "vkGetPipelineExecutablePropertiesKHR",
        "vkGetPipelineExecutableStatisticsKHR",
        "vkGetPrivateDataEXT",
        "vkGetQueryPoolResults",
        "vkGetQueueCheckpointDataNV",
        "vkGetRayTracingCaptureReplayShaderGroupHandlesKHR",
        "vkGetRayTracingShaderGroupHandlesKHR",
        "vkGetRayTracingShaderGroupHandlesNV",
        "vkGetRefreshCycleDurationGOOGLE",
        "vkGetRenderAreaGranularity",
        "vkGetSemaphoreCounterValue",
        "vkGetSemaphoreCounterValueKHR",
        "vkGetSemaphoreFdKHR",
        "vkGetSemaphoreWin32HandleKHR",
        "vkGetShaderInfoAMD",
        "vkGetSwapchainCounterEXT",
        "vkGetSwapchainImagesKHR",
        "vkGetSwapchainStatusKHR",
        "vkGetValidationCacheDataEXT",
        "vkImportFenceFdKHR",
        "vkImportFenceWin32HandleKHR",
        "vkImportSemaphoreFdKHR",
        "vkImportSemaphoreWin32HandleKHR",
        "vkInitializePerformanceApiINTEL",
        "vkInvalidateMappedMemoryRanges",
        "vkMapMemory",
        "vkMergePipelineCaches",
        "vkMergeValidationCachesEXT",
        "vkQueueBeginDebugUtilsLabelEXT",
        "vkQueueBindSparse",
        "vkQueueEndDebugUtilsLabelEXT",
        "vkQueueInsertDebugUtilsLabelEXT",
        "vkQueuePresentKHR",
        "vkQueueSetPerformanceConfigurationINTEL",
        "vkQueueSubmit",
        "vkQueueWaitIdle",
        "vkRegisterDeviceEventEXT",
        "vkRegisterDisplayEventEXT",
        "vkReleaseFullScreenExclusiveModeEXT",
        "vkReleasePerformanceConfigurationINTEL",
        "vkReleaseProfilingLockKHR",
        "vkResetCommandBuffer",
        "vkResetCommandPool",
        "vkResetDescriptorPool",
        "vkResetEvent",
        "vkResetFences",
        "vkResetQueryPool",
        "vkResetQueryPoolEXT",
        "vkSetDebugUtilsObjectNameEXT",
        "vkSetDebugUtilsObjectTagEXT",
        "vkSetEvent",
        "vkSetHdrMetadataEXT",
        "vkSetLocalDimmingAMD",
        "vkSetPrivateDataEXT",
        "vkSignalSemaphore",
        "vkSignalSemaphoreKHR",
        "vkTrimCommandPool",
        "vkTrimCommandPoolKHR",
        "vkUninitializePerformanceApiINTEL",
        "vkUnmapMemory",
        "vkUpdateDescriptorSetWithTemplate",
        "vkUpdateDescriptorSetWithTemplateKHR",
        "vkUpdateDescriptorSets",
        "vkWaitForFences",
        "vkWaitSemaphores",
        "vkWaitSemaphoresKHR",
        "vkWriteAccelerationStructuresPropertiesKHR",
    }};
    /* Exists as a workaround for:
     * https://github.com/KhronosGroup/Vulkan-LoaderAndValidationLayers/issues/2323
     *
     * `vkGetDeviceProcAddr` does not return NULL for non-device functions.
     */
    if (!get_device_proc_addr && instance)
    {
        get_device_proc_addr = (PFN_vkGetDeviceProcAddr)
            get_instance_proc_addr(instance, "vkGetDeviceProcAddr");
        if (user_ptr)
        {
            ((GE_VK_UserPointer*)user_ptr)->get_device_proc_addr =
                get_device_proc_addr;
        }
    }
    if (device && get_device_proc_addr &&
        device_function.find(name) != device_function.end())
    {
        PFN_vkVoidFunction ret = get_device_proc_addr(device, name);
        if (ret)
            return ret;
    }

    // Workaround for android vulkan driver return NULL function pointer with
    // non-NULL instance
    // See https://www.khronos.org/registry/vulkan/specs/1.2-extensions/man/html/vkGetInstanceProcAddr.html
    // Also slient the warnings when loading with NULL instance in android
    if (strcmp(name, "vkGetInstanceProcAddr") == 0)
        return (PFN_vkVoidFunction)get_instance_proc_addr;
    static std::set<std::string> instance_function =
    {{
        "vkEnumerateInstanceVersion",
        "vkEnumerateInstanceExtensionProperties",
        "vkEnumerateInstanceLayerProperties",
        "vkCreateInstance",
    }};
    if (instance_function.find(name) != instance_function.end())
        return get_instance_proc_addr(NULL, name);
    else if (instance == VK_NULL_HANDLE &&
        instance_function.find(name) == instance_function.end())
        return NULL;
    return get_instance_proc_addr(instance, name);
}   // loader
#endif

namespace GE
{
bool g_debug_print = false;

GEVulkanDriver::GEVulkanDriver(const SIrrlichtCreationParameters& params,
                               io::IFileSystem* io, SDL_Window* window,
                               IrrlichtDevice* device)
              : CNullDriver(io, core::dimension2d<u32>(0, 0)),
                m_params(params), m_render_thread(std::this_thread::get_id()),
                m_irrlicht_device(device),
                m_depth_texture(NULL), m_skybox_renderer(NULL),
                m_mesh_texture_descriptor(NULL), m_rt_scene(NULL), m_final_chain(NULL),
                m_rtt_texture(NULL),
                m_prev_rtt_texture(NULL), m_separate_rtt_texture(NULL),
                m_billboard_quad(NULL), m_current_buffer_idx(0)
{
    m_vk.reset(new VK());
    m_physical_device = VK_NULL_HANDLE;
    m_present_queue = VK_NULL_HANDLE;
    m_graphics_family = m_present_family = 0;
    m_graphics_queue_count = 0;
    m_properties = {};
    m_features = {};

    m_current_frame = 0;
    m_frame_number = 0;
    m_image_index = 0;
    m_current_semaphore = 0;
    m_clear_color = video::SColor(0);
    m_rtt_clear_color = m_clear_color;
    m_white_texture = NULL;
    m_transparent_texture = NULL;
    m_pre_rotation_matrix = core::matrix4(core::matrix4::EM4CONST_IDENTITY);

    m_disable_wait_idle = false;
    m_swap_chain_transfer_src = false;
    m_screenshot = NULL;
    m_fog_enabled = false;
    m_god_rays_enabled = false;
    m_god_rays_radius = 20.0f;
    m_window_ready.store(true);
    m_rendering_paused = false;

    createInstance(window);

#if !defined(__APPLE__) || defined(DLOPEN_MOLTENVK)
    GE_VK_UserPointer user_ptr = {};
    user_ptr.instance = m_vk->instance;
    if (gladLoadVulkanUserPtr(NULL,
        (GLADuserptrloadfunc)loader, &user_ptr) == 0)
    {
        throw std::runtime_error("gladLoadVulkanUserPtr failed "
            "with non-NULL instance");
    }
#endif

    VkDebugUtilsMessengerCreateInfoEXT debug_create_info = {};
    debug_create_info.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
    debug_create_info.messageSeverity =
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT;
    debug_create_info.messageType =
        VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
    debug_create_info.pfnUserCallback = debug_callback;
    if (g_debug_print && vkCreateDebugUtilsMessengerEXT)
    {
        vkCreateDebugUtilsMessengerEXT(m_vk->instance, &debug_create_info,
            NULL, &m_vk->debug);
    }

    if (SDL_Vulkan_CreateSurface(window, m_vk->instance, &m_vk->surface) == SDL_FALSE)
        throw std::runtime_error("SDL_Vulkan_CreateSurface failed");

    m_device_extensions.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
    findPhysicalDevice();
    vkGetPhysicalDeviceProperties(m_physical_device, &m_properties);

#if defined(__APPLE__)
    // Debug usage only
    MVKPhysicalDeviceMetalFeatures mvk_features = {};
    size_t mvk_features_size = sizeof(MVKPhysicalDeviceMetalFeatures);
    vkGetPhysicalDeviceMetalFeaturesMVK(m_physical_device, &mvk_features, &mvk_features_size);
#endif

    GEVulkanFeatures::init(this);
    createDevice();

#if !defined(__APPLE__) || defined(DLOPEN_MOLTENVK)
    user_ptr.device = m_vk->device;
    if (gladLoadVulkanUserPtr(m_physical_device,
        (GLADuserptrloadfunc)loader, &user_ptr) == 0)
    {
        throw std::runtime_error("gladLoadVulkanUserPtr failed with "
            "non-NULL instance and non-NULL m_physical_device");
    }
#endif

    VmaAllocatorCreateInfo allocator_create_info = {};
    allocator_create_info.physicalDevice = m_physical_device;
    allocator_create_info.device = m_vk->device;
    allocator_create_info.instance = m_vk->instance;
    if (GEVulkanFeatures::supportsRayQuery())
    {
        // Buffers of acceleration structure inputs need their device address
        allocator_create_info.flags |=
            VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
        allocator_create_info.vulkanApiVersion = VK_API_VERSION_1_2;
    }

#if !defined(__APPLE__) || defined(DLOPEN_MOLTENVK)
    VmaVulkanFunctions vulkan_functions = {};
    vulkan_functions.vkGetInstanceProcAddr = vkGetInstanceProcAddr;
    vulkan_functions.vkGetDeviceProcAddr = vkGetDeviceProcAddr;
    allocator_create_info.pVulkanFunctions = &vulkan_functions;
#endif
    if (vmaCreateAllocator(&allocator_create_info, &m_vk->allocator) !=
        VK_SUCCESS)
    {
        throw std::runtime_error("vmaCreateAllocator failed");
    }

    refreshDeferredSplit();
    createSamplers();
    try
    {
        // For deferred split fbo, which glow outline maybe needed
        GEVulkanCommandLoader::init(this);
        m_screenshot = new GEVulkanScreenShot(this);
        GEVulkanShaderManager::init(this);
        // Bloom pipeline needs texture compression for bloom blend texture
        GECompressorBasisUniversal::init();
        // For createUnicolorTextures
        GE::setVideoDriver(this);
        createUnicolorTextures();
        m_mesh_texture_descriptor = new GEVulkanTextureDescriptor(
            GEVulkanShaderManager::getSamplerSize(),
            GEVulkanShaderManager::getMeshTextureLayer(),
            GEVulkanFeatures::supportsBindMeshTexturesAtOnce(), 0,
            GEVulkanFeatures::needsRTMeshTextureMirror());
        if (GEVulkanFeatures::supportsRayQuery())
            m_rt_scene = new GEVulkanRTScene(this);
        // Before createSwapChain: the deferred split fbo creates the low res
        // effects, whose pipeline layout borrows the environment descriptor
        // set layout of it (the volumetric light scattering reads the shadow
        // map with it)
        m_skybox_renderer = new GEVulkanSkyBoxRenderer();
    }
    catch (std::exception& e)
    {
        GEVulkanShaderManager::destroy();
        GEVulkanCommandLoader::destroy();
        if (m_white_texture)
            m_white_texture->drop();
        if (m_transparent_texture)
            m_transparent_texture->drop();
        throw std::runtime_error(std::string(
            "GEVulkanDriver constructor failed: ") + e.what());
    }
    createSwapChain();
    createSyncObjects();
    createRenderPass();
    createFramebuffers();

    os::Printer::log("Vulkan version", getVulkanVersionString().c_str());
    os::Printer::log("Vulkan vendor", getVendorInfo().c_str());
    os::Printer::log("Vulkan renderer", m_properties.deviceName);
    os::Printer::log("Vulkan driver version", getDriverVersionString().c_str());
    for (const char* ext : m_device_extensions)
        os::Printer::log("Vulkan enabled extension", ext);

    try
    {
        createCommandBuffers();
        GEVulkan2dRenderer::init(this);
        GEMaterialManager::init();
        GEVulkanFeatures::printStats();
        VkFormatProperties format_props = {};
        vkGetPhysicalDeviceFormatProperties(m_physical_device,
            VK_FORMAT_D32_SFLOAT, &format_props);
        if ((format_props.optimalTilingFeatures &
            VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) !=
            VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT)
        {
            os::Printer::log("Vulkan reverse-z",
                "broken due to the absence of D32_SFLOAT support");
        }
        if (m_features.depthClamp == VK_FALSE ||
            m_features.depthBiasClamp == VK_FALSE)
        {
            os::Printer::log("Vulkan shadow",
                "broken due to missing depth clamp");
        }
    }
    catch (std::exception& e)
    {
        destroyVulkan();
        throw std::runtime_error(std::string(
            "GEVulkanDriver constructor failed: ") + e.what());
    }
    // Only now the driver can handle the window being destroyed
    setSurfaceListener(this);
}   // GEVulkanDriver

// ----------------------------------------------------------------------------
GEVulkanDriver::~GEVulkanDriver()
{
    setSurfaceListener(NULL);
}   // ~GEVulkanDriver

// ----------------------------------------------------------------------------
void GEVulkanDriver::destroyVulkan()
{
    // Before anything is destroyed, the UI thread may still be in a call of
    // the listener, which removing it waits for
    setSurfaceListener(NULL);
    if (m_depth_texture)
    {
        m_depth_texture->drop();
        m_depth_texture = NULL;
    }
    if (m_rtt_texture && m_rtt_texture != m_separate_rtt_texture)
    {
        m_rtt_texture->drop();
        m_rtt_texture = NULL;
    }
    delete m_final_chain;
    m_final_chain = NULL;
    if (m_white_texture)
    {
        m_white_texture->drop();
        m_white_texture = NULL;
    }
    if (m_transparent_texture)
    {
        m_transparent_texture->drop();
        m_transparent_texture = NULL;
    }
    removeBillboardQuad();

    if (m_irrlicht_device->getSceneManager())
    {
        m_irrlicht_device->getSceneManager()->clear();
        static_cast<GEVulkanSceneManager*>(
            m_irrlicht_device->getSceneManager())->resetDrawCalls();
        if (m_irrlicht_device->getSceneManager()->getActiveCamera())
            m_irrlicht_device->getSceneManager()->setActiveCamera(NULL);
        if (m_irrlicht_device->getSceneManager()->getMeshCache())
            getVulkanMeshCache()->destroy();
    }

    // Before the texture descriptor, it holds slots of it
    delete m_rt_scene;
    m_rt_scene = NULL;
    delete m_mesh_texture_descriptor;
    delete m_skybox_renderer;
    GEVulkan2dRenderer::destroy();
    GEVulkanShaderManager::destroy();

    // Before the threads which save the screenshots are joined (the
    // allocator outlives them)
    delete m_screenshot;
    m_screenshot = NULL;
    GEVulkanCommandLoader::destroy();
    for (std::mutex* m : m_graphics_queue_mutexes)
        delete m;
    m_graphics_queue_mutexes.clear();

    delete m_vk.get();
    m_vk.release();
}   // destroyVulkan

// ----------------------------------------------------------------------------
void GEVulkanDriver::addScreenShot(const std::string& path,
                                   std::function<void(bool)> callback)
{
    if (m_screenshot)
        m_screenshot->add(path, callback);
    else if (callback)
        callback(false);
}   // addScreenShot

// ----------------------------------------------------------------------------
void GEVulkanDriver::removeBillboardQuad()
{
    if (m_billboard_quad)
    {
        if (m_irrlicht_device->getSceneManager())
            getVulkanMeshCache()->removeMesh(m_billboard_quad);
        m_billboard_quad = NULL;
    }
}   // removeBillboardQuad

// ----------------------------------------------------------------------------
void GEVulkanDriver::createUnicolorTextures()
{
    constexpr unsigned size = 2;
    std::array<uint8_t, size * size * 4> data;
    data.fill(255);
    video::IImage* img = createImageFromData(video::ECF_A8R8G8B8,
        core::dimension2d<u32>(size, size), data.data(),
        /*ownForeignMemory*/true, /*deleteMemory*/false);
    m_white_texture = new GEVulkanTexture(img, "unicolor_white");
    data.fill(0);
    img = createImageFromData(video::ECF_A8R8G8B8,
        core::dimension2d<u32>(size, size), data.data(),
        /*ownForeignMemory*/true, /*deleteMemory*/false);
    m_transparent_texture = new GEVulkanTexture(img, "unicolor_transparent");
}   // createUnicolorTextures

// ----------------------------------------------------------------------------
void GEVulkanDriver::createInstance(SDL_Window* window)
{
#if !defined(__APPLE__) || defined(DLOPEN_MOLTENVK)
    if (gladLoadVulkanUserPtr(NULL, (GLADuserptrloadfunc)loader, NULL) == 0)
    {
        throw std::runtime_error("gladLoadVulkanUserPtr failed 1st time");
    }
#endif

    unsigned int count = 0;
    if (!SDL_Vulkan_GetInstanceExtensions(window, &count, NULL))
        throw std::runtime_error("SDL_Vulkan_GetInstanceExtensions failed with NULL extensions");
    std::vector<const char*> extensions(count, NULL);
    if (!SDL_Vulkan_GetInstanceExtensions(window, &count, extensions.data()))
        throw std::runtime_error("SDL_Vulkan_GetInstanceExtensions failed with extensions vector");

    uint32_t vk_version = 0;
    bool vulkan_1_1 = false;
#if !defined(__APPLE__) || defined(DLOPEN_MOLTENVK)
    PFN_vkEnumerateInstanceVersion e_ver = (PFN_vkEnumerateInstanceVersion)
        vkGetInstanceProcAddr(NULL, "vkEnumerateInstanceVersion");
    vulkan_1_1 = (e_ver && e_ver(&vk_version) == VK_SUCCESS &&
        vk_version >= VK_API_VERSION_1_1);
#else
    vulkan_1_1 = (vkEnumerateInstanceVersion(&vk_version) == VK_SUCCESS &&
        vk_version >= VK_API_VERSION_1_1);
#endif

    if (vk_version < VK_API_VERSION_1_1)
    {
        uint32_t extension_count;
        vkEnumerateInstanceExtensionProperties(NULL, &extension_count, NULL);

        std::vector<VkExtensionProperties> instance_extensions(extension_count);
        vkEnumerateInstanceExtensionProperties(NULL, &extension_count,
            &instance_extensions[0]);
        for (auto& ext : instance_extensions)
        {
            if (strcmp(ext.extensionName,
                VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME) == 0)
            {
                extensions.push_back(
                    VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME);
                break;
            }
        }
    }

    uint32_t layer_count = 0;
    vkEnumerateInstanceLayerProperties(&layer_count, NULL);
    std::vector<VkLayerProperties> available_layers(layer_count);
    vkEnumerateInstanceLayerProperties(&layer_count, available_layers.data());

    std::vector<const char*> enabled_validation_layers;
    void* next_chain = NULL;

#ifdef ENABLE_VALIDATION
    g_debug_print = true;
    for (VkLayerProperties& prop : available_layers)
    {
        if (strcmp(prop.layerName, "VK_LAYER_KHRONOS_validation") == 0)
            enabled_validation_layers.push_back("VK_LAYER_KHRONOS_validation");
    }

    VkValidationFeaturesEXT validation_features = {};
    validation_features.sType = VK_STRUCTURE_TYPE_VALIDATION_FEATURES_EXT;
    std::array<VkValidationFeatureEnableEXT, 3> enabled_validation_features =
        {
            VK_VALIDATION_FEATURE_ENABLE_BEST_PRACTICES_EXT,
            VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT,
            VK_VALIDATION_FEATURE_ENABLE_DEBUG_PRINTF_EXT
        };
    validation_features.pEnabledValidationFeatures =
        enabled_validation_features.data();
    validation_features.enabledValidationFeatureCount =
        enabled_validation_features.size();

    next_chain = &validation_features;
    extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
#endif

#if defined(__APPLE__)
    // We need these to persist until after vkCreateInstance
    static VkLayerSettingsCreateInfoEXT layer_settings_create_info = {};
    static VkBool32 setting_false = VK_FALSE;
    static VkBool32 setting_true = VK_TRUE;

    static std::vector<VkLayerSettingEXT> settings(3);
    settings[0].pLayerName = "MoltenVK";
    settings[0].pSettingName = "MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS";
    settings[0].type = VK_LAYER_SETTING_TYPE_BOOL32_EXT;
    settings[0].pValues = enableRayQuery() ? &setting_true : &setting_false;
    settings[0].valueCount = 1;
    settings[1] = settings[0];
    settings[1].pSettingName = "MVK_CONFIG_FULL_IMAGE_VIEW_SWIZZLE";
    settings[1].pValues = &setting_true;
    settings[2] = settings[0];
    settings[2].pSettingName = "MVK_CONFIG_ENABLE_EXPERIMENTAL_RAY_TRACING";
    settings[2].pValues = enableRayQuery() ? &setting_true : &setting_false;
#ifdef MVK_SHADER_DUMP
    // HOME is the app's sandbox root on iOS.
    const char* home = std::getenv("HOME");
    if (home != NULL && home[0] != '\0')
    {
        // Keep both the string and the pointer passed to Vulkan alive.
        static std::string shader_dump_dir;
        static const char* shader_dump_dir_value = NULL;

        shader_dump_dir = home;
        shader_dump_dir += "/Documents/MVKShaderDump";
        shader_dump_dir_value = shader_dump_dir.c_str();

        if (settings.size() < 4)
            settings.resize(4);

        settings[3] = settings[0];
        settings[3].pSettingName = "MVK_CONFIG_SHADER_DUMP_DIR";
        settings[3].type = VK_LAYER_SETTING_TYPE_STRING_EXT;
        settings[3].pValues = &shader_dump_dir_value;
        settings[3].valueCount = 1;
    }
#endif

    layer_settings_create_info.sType = VK_STRUCTURE_TYPE_LAYER_SETTINGS_CREATE_INFO_EXT;
    layer_settings_create_info.settingCount = settings.size();
    layer_settings_create_info.pSettings = settings.data();
    layer_settings_create_info.pNext = next_chain;
    next_chain = &layer_settings_create_info;
    extensions.push_back(VK_EXT_LAYER_SETTINGS_EXTENSION_NAME);
#endif

    VkApplicationInfo app_info = {};
    if (vulkan_1_1)
    {
        // From https://www.khronos.org/registry/vulkan/specs/1.3-extensions/man/html/VkApplicationInfo.html
        // Implementations that support Vulkan 1.1 or later must not return VK_ERROR_INCOMPATIBLE_DRIVER for any value of apiVersion.
        app_info.apiVersion = VK_API_VERSION_1_4;
    }
    VkInstanceCreateInfo create_info = {};
    create_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    create_info.enabledExtensionCount = extensions.size();
    create_info.ppEnabledExtensionNames = extensions.data();
    create_info.pNext = next_chain;
    create_info.pApplicationInfo = &app_info;
    create_info.enabledLayerCount = enabled_validation_layers.size();
    create_info.ppEnabledLayerNames = enabled_validation_layers.data();
    VkResult result = vkCreateInstance(&create_info, NULL, &m_vk->instance);
    if (result != VK_SUCCESS)
        throw std::runtime_error("vkCreateInstance failed");
}   // createInstance

// ----------------------------------------------------------------------------
void GEVulkanDriver::findPhysicalDevice()
{
    uint32_t device_count = 0;
    vkEnumeratePhysicalDevices(m_vk->instance, &device_count, NULL);

    if (device_count < 1)
        throw std::runtime_error("findPhysicalDevice has < 1 device_count");

    std::vector<VkPhysicalDevice> devices(device_count);
    vkEnumeratePhysicalDevices(m_vk->instance, &device_count, &devices[0]);

    for (VkPhysicalDevice& device : devices)
    {
        uint32_t graphics_family = 0;
        uint32_t present_family = 0;
        unsigned graphics_queue_count = 0;

        bool success = findQueueFamilies(device, &graphics_family,
            &graphics_queue_count, &present_family);

        if (!success)
            continue;

        success = checkDeviceExtensions(device);

        if (!success)
            continue;

        VkSurfaceCapabilitiesKHR surface_capabilities;
        std::vector<VkSurfaceFormatKHR> surface_formats;
        std::vector<VkPresentModeKHR> present_modes;

        success = updateSurfaceInformation(device, &surface_capabilities,
            &surface_formats, &present_modes);

        if (!success)
            continue;

        vkGetPhysicalDeviceFeatures(device, &m_features);
        m_graphics_family = graphics_family;
        m_graphics_queue_count = graphics_queue_count;
        m_present_family = present_family;
        m_surface_capabilities = surface_capabilities;
        m_surface_formats = surface_formats;
        m_present_modes = present_modes;
        m_physical_device = device;
        break;
    }

    if (m_physical_device == VK_NULL_HANDLE)
        throw std::runtime_error("findPhysicalDevice m_physical_device is VK_NULL_HANDLE");
}   // findPhysicalDevice

// ----------------------------------------------------------------------------
bool GEVulkanDriver::checkDeviceExtensions(VkPhysicalDevice device)
{
    uint32_t extension_count;
    vkEnumerateDeviceExtensionProperties(device, NULL, &extension_count, NULL);

    std::vector<VkExtensionProperties> extensions(extension_count);
    vkEnumerateDeviceExtensionProperties(device, NULL, &extension_count,
        &extensions[0]);

    VkPhysicalDeviceProperties properties = {};
    vkGetPhysicalDeviceProperties(device, &properties);
    for (auto& ext : extensions)
    {
        if (properties.apiVersion < VK_API_VERSION_1_2 &&
            strcmp(ext.extensionName,
            VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME) == 0)
        {
            m_device_extensions.push_back(
                VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME);
        }
        else if (properties.apiVersion < VK_API_VERSION_1_1 &&
            strcmp(ext.extensionName,
            VK_KHR_SHADER_DRAW_PARAMETERS_EXTENSION_NAME) == 0)
        {
            m_device_extensions.push_back(
                VK_KHR_SHADER_DRAW_PARAMETERS_EXTENSION_NAME);
        }
        else if (properties.apiVersion < VK_API_VERSION_1_3 &&
            strcmp(ext.extensionName,
            VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME) == 0)
        {
            m_device_extensions.push_back(
                VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME);
        }
        else if (properties.apiVersion < VK_API_VERSION_1_4 &&
            strcmp(ext.extensionName,
            VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME) == 0)
        {
            m_device_extensions.push_back(
                VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME);
        }
    }

    std::set<std::string> required_extensions(m_device_extensions.begin(),
        m_device_extensions.end());

    for (VkExtensionProperties& extension : extensions)
        required_extensions.erase(extension.extensionName);

    return required_extensions.empty();
}   // checkDeviceExtensions

// ----------------------------------------------------------------------------
bool GEVulkanDriver::updateSurfaceInformation(VkPhysicalDevice device,
                                              VkSurfaceCapabilitiesKHR* surface_capabilities,
                                              std::vector<VkSurfaceFormatKHR>* surface_formats,
                                              std::vector<VkPresentModeKHR>* present_modes)
{
    uint32_t format_count;
    vkGetPhysicalDeviceSurfaceFormatsKHR(device, m_vk->surface, &format_count, NULL);

    if (format_count < 1)
        return false;

    uint32_t mode_count;
    vkGetPhysicalDeviceSurfacePresentModesKHR(device, m_vk->surface, &mode_count, NULL);

    if (mode_count < 1)
        return false;

    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(device, m_vk->surface, surface_capabilities);

    (*surface_formats).resize(format_count);
    vkGetPhysicalDeviceSurfaceFormatsKHR(device, m_vk->surface, &format_count,
        &(*surface_formats)[0]);

    (*present_modes).resize(mode_count);
    vkGetPhysicalDeviceSurfacePresentModesKHR(device, m_vk->surface, &mode_count,
        &(*present_modes)[0]);

    return true;
}   // updateSurfaceInformation

// ----------------------------------------------------------------------------
bool GEVulkanDriver::findQueueFamilies(VkPhysicalDevice device,
                                       uint32_t* graphics_family,
                                       unsigned* graphics_queue_count,
                                       uint32_t* present_family)
{
    uint32_t queue_family_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(device, &queue_family_count, NULL);
    if (queue_family_count == 0)
        return false;

    std::vector<VkQueueFamilyProperties> queue_families(queue_family_count);
    vkGetPhysicalDeviceQueueFamilyProperties(device, &queue_family_count,
        &queue_families[0]);

    bool found_graphics_family = false;
    bool found_present_family = false;

    for (unsigned int i = 0; i < queue_families.size(); i++)
    {
        if (queue_families[i].queueCount > 0 &&
            queue_families[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)
        {
            *graphics_family = i;
            *graphics_queue_count = queue_families[i].queueCount;
            found_graphics_family = true;
            break;
        }
    }

    for (unsigned int i = 0; i < queue_families.size(); i++)
    {
        VkBool32 present_support = false;
        vkGetPhysicalDeviceSurfaceSupportKHR(device, i, m_vk->surface, &present_support);

        if (queue_families[i].queueCount > 0 && present_support)
        {
            *present_family = i;
            found_present_family = true;
            break;
        }
    }

    return found_graphics_family && found_present_family;
}   // findQueueFamilies

// ----------------------------------------------------------------------------
void GEVulkanDriver::createDevice()
{
    std::vector<VkDeviceQueueCreateInfo> queue_create_infos;
    std::vector<float> queue_priority;
    queue_priority.resize(m_graphics_queue_count, 1.0f);

    VkDeviceQueueCreateInfo queue_create_info = {};
    queue_create_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queue_create_info.queueFamilyIndex = m_graphics_family;
    queue_create_info.queueCount = m_graphics_queue_count;
    queue_create_info.pQueuePriorities = queue_priority.data();
    queue_create_infos.push_back(queue_create_info);

    if (m_present_family != m_graphics_family)
    {
        queue_create_info.queueFamilyIndex = m_present_family;
        queue_create_info.queueCount = 1;
        queue_create_infos.push_back(queue_create_info);
    }

    VkPhysicalDeviceFeatures device_features = {};
    device_features.shaderSampledImageArrayDynamicIndexing =
        GEVulkanFeatures::supportsDescriptorIndexing();
    device_features.multiDrawIndirect =
        GEVulkanFeatures::supportsMultiDrawIndirect();
    device_features.drawIndirectFirstInstance =
        GEVulkanFeatures::supportsDrawIndirectFirstInstance();

    VkPhysicalDeviceDescriptorIndexingFeatures descriptor_indexing_features = {};
    descriptor_indexing_features.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES;
    descriptor_indexing_features.shaderSampledImageArrayNonUniformIndexing =
        GEVulkanFeatures::supportsDescriptorIndexing();
    descriptor_indexing_features.runtimeDescriptorArray =
        GEVulkanFeatures::supportsDescriptorIndexing();
    descriptor_indexing_features.descriptorBindingPartiallyBound =
        GEVulkanFeatures::supportsPartiallyBound();

    VkPhysicalDeviceShaderDrawParametersFeatures shader_draw = {};
    shader_draw.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DRAW_PARAMETERS_FEATURES;
    shader_draw.shaderDrawParameters =
        GEVulkanFeatures::supportsShaderDrawParameters();
    descriptor_indexing_features.pNext = &shader_draw;

    VkPhysicalDeviceDynamicRenderingFeatures dynamic_rendering_features = {};
    dynamic_rendering_features.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES;
    dynamic_rendering_features.dynamicRendering =
        GEVulkanFeatures::supportsDynamicRendering();
    shader_draw.pNext = &dynamic_rendering_features;

    VkPhysicalDeviceDynamicRenderingLocalReadFeaturesKHR
        dynamic_rendering_local_read_features = {};
    dynamic_rendering_local_read_features.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_LOCAL_READ_FEATURES_KHR;
    dynamic_rendering_local_read_features.dynamicRenderingLocalRead =
        GEVulkanFeatures::supportsDynamicRenderingLocalRead();
    dynamic_rendering_features.pNext = &dynamic_rendering_local_read_features;

    // Ray query, buffer device address is needed for the acceleration
    // structure build inputs and the hit shading
    VkPhysicalDeviceBufferDeviceAddressFeatures buffer_device_address = {};
    buffer_device_address.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
    VkPhysicalDeviceAccelerationStructureFeaturesKHR as_features = {};
    as_features.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
    VkPhysicalDeviceRayQueryFeaturesKHR ray_query_features = {};
    ray_query_features.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;
    if (GEVulkanFeatures::supportsRayQuery())
    {
        buffer_device_address.bufferDeviceAddress = VK_TRUE;
        as_features.accelerationStructure = VK_TRUE;
        ray_query_features.rayQuery = VK_TRUE;
        dynamic_rendering_local_read_features.pNext = &buffer_device_address;
        buffer_device_address.pNext = &as_features;
        as_features.pNext = &ray_query_features;
        m_device_extensions.push_back(
            VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
        m_device_extensions.push_back(VK_KHR_RAY_QUERY_EXTENSION_NAME);
        m_device_extensions.push_back(
            VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
    }

    if (m_features.samplerAnisotropy == VK_TRUE)
        device_features.samplerAnisotropy = VK_TRUE;
    if (m_features.depthClamp == VK_TRUE)
        device_features.depthClamp = VK_TRUE;
    if (m_features.depthBiasClamp == VK_TRUE)
        device_features.depthBiasClamp = VK_TRUE;

    VkDeviceCreateInfo create_info = {};
    create_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    create_info.queueCreateInfoCount = queue_create_infos.size();
    create_info.pQueueCreateInfos = &queue_create_infos[0];
    create_info.pEnabledFeatures = &device_features;
    create_info.enabledExtensionCount = m_device_extensions.size();
    create_info.ppEnabledExtensionNames = &m_device_extensions[0];
    create_info.enabledLayerCount = 0;
    create_info.pNext = &descriptor_indexing_features;

    VkResult result = vkCreateDevice(m_physical_device, &create_info, NULL, &m_vk->device);

    if (result != VK_SUCCESS)
        throw std::runtime_error("vkCreateDevice failed");

    m_graphics_queue.resize(m_graphics_queue_count);
    for (unsigned i = 0; i < m_graphics_queue_count; i++)
    {
        vkGetDeviceQueue(m_vk->device, m_graphics_family, i,
            &m_graphics_queue[i]);
        m_graphics_queue_mutexes.push_back(new std::mutex());
    }

    if (m_present_family != m_graphics_family)
        vkGetDeviceQueue(m_vk->device, m_present_family, 0, &m_present_queue);

    VkPipelineCacheCreateInfo cache_info = {};
    cache_info.sType =
        VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
    cache_info.initialDataSize = 0;
    cache_info.pInitialData = NULL;
    if (vkCreatePipelineCache(m_vk->device, &cache_info, NULL,
        &m_vk->pipeline_cache) != VK_SUCCESS)
    {
        throw std::runtime_error("vkCreatePipelineCache failed");
    }
}   // createDevice

// ----------------------------------------------------------------------------
std::unique_lock<std::mutex> GEVulkanDriver::getGraphicsQueue(VkQueue* queue) const
{
    if (m_graphics_queue_count == 0)
        throw std::runtime_error("No graphics queue created");
    if (m_graphics_queue_count == 1 ||
        std::this_thread::get_id() == m_render_thread)
    {
        *queue = m_graphics_queue[0];
        return std::unique_lock<std::mutex>(*m_graphics_queue_mutexes[0]);
    }
    while (true)
    {
        for (unsigned i = 0; i < m_graphics_queue_count; i++)
        {
            std::unique_lock<std::mutex> lock(*m_graphics_queue_mutexes[i],
                std::defer_lock);
            if (lock.try_lock())
            {
                *queue = m_graphics_queue[i];
                return lock;
            }
        }
    }
}   // getGraphicsQueue

// ----------------------------------------------------------------------------
std::string GEVulkanDriver::getVulkanVersionString() const
{
    std::stringstream vk_version;
    vk_version << VK_VERSION_MAJOR(m_properties.apiVersion) << "." <<
        VK_VERSION_MINOR(m_properties.apiVersion) << "." <<
        VK_VERSION_PATCH(m_properties.apiVersion);
    return vk_version.str();
}   // getVulkanVersionString

// ----------------------------------------------------------------------------
std::string GEVulkanDriver::getDriverVersionString() const
{
#ifdef WIN32
    bool is_win = true;
#else
    bool is_win = false;
#endif

    std::stringstream driver_version;
    // Following https://github.com/SaschaWillems/vulkan.gpuinfo.org/blob/master/includes/functions.php
    if (m_properties.vendorID == 0x10DE)
    {
        // NVIDIA
        driver_version << ((m_properties.driverVersion >> 22) & 0x3ff) << "." <<
            ((m_properties.driverVersion >> 14) & 0xff) << "." <<
            ((m_properties.driverVersion >> 6) & 0xff) << "." <<
            (m_properties.driverVersion & 0x3f);
    }
    else if (m_properties.vendorID == 0x8086 && is_win)
    {
        // Intel on Windows
        driver_version << (m_properties.driverVersion >> 14) << "." <<
            (m_properties.driverVersion & 0x3fff);
    }
    else
    {
        // Use Vulkan version conventions if vendor mapping is not available
        driver_version << VK_VERSION_MAJOR(m_properties.driverVersion) << "." <<
            VK_VERSION_MINOR(m_properties.driverVersion) << "." <<
            VK_VERSION_PATCH(m_properties.driverVersion);
    }
    return driver_version.str();
}   // getDriverVersionString

// ----------------------------------------------------------------------------
void GEVulkanDriver::createSwapChain()
{
    VkSurfaceFormatKHR surface_format = m_surface_formats[0];

    if (m_surface_formats.size() == 1 &&
        m_surface_formats[0].format == VK_FORMAT_UNDEFINED)
    {
        surface_format =
        {
            VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR
        };
    }
    else
    {
        for (VkSurfaceFormatKHR& available_format : m_surface_formats)
        {
            if (available_format.format == VK_FORMAT_B8G8R8A8_UNORM &&
                available_format.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR)
            {
                surface_format = available_format;
                break;
            }
        }
    }

    VkPresentModeKHR present_mode = VK_PRESENT_MODE_FIFO_KHR;
    if (m_params.SwapInterval == 0)
    {
        // Workaround for https://gitlab.freedesktop.org/mesa/mesa/-/issues/5516
        bool ignore_mailbox_mode = false;
#ifdef __LINUX__
        const char* video_driver = SDL_GetCurrentVideoDriver();
        if (video_driver && strcmp(video_driver, "x11") == 0)
            ignore_mailbox_mode = true;
#endif
        if (!ignore_mailbox_mode)
        {
            for (VkPresentModeKHR& available_mode : m_present_modes)
            {
                if (available_mode == VK_PRESENT_MODE_MAILBOX_KHR)
                {
                    present_mode = available_mode;
                    goto found_mode;
                }
            }
        }
        for (VkPresentModeKHR& available_mode : m_present_modes)
        {
            if (available_mode == VK_PRESENT_MODE_IMMEDIATE_KHR)
            {
                present_mode = available_mode;
                goto found_mode;
            }
        }
        for (VkPresentModeKHR& available_mode : m_present_modes)
        {
            if (available_mode == VK_PRESENT_MODE_FIFO_RELAXED_KHR)
            {
                present_mode = available_mode;
                goto found_mode;
            }
        }
    }
found_mode:

    // Try to get triple buffering by default
    // https://vulkan-tutorial.com/Drawing_a_triangle/Presentation/Swap_chain
    uint32_t swap_chain_images_count = m_surface_capabilities.minImageCount + 1;
    if (m_surface_capabilities.maxImageCount > 0 &&
        swap_chain_images_count > m_surface_capabilities.maxImageCount)
    {
        swap_chain_images_count = m_surface_capabilities.maxImageCount;
    }

    int w = 0, h = 0;
    SDL_Vulkan_GetDrawableSize(m_params.m_sdl_window, &w, &h);
    VkExtent2D max_extent = m_surface_capabilities.maxImageExtent;
    VkExtent2D min_extent = m_surface_capabilities.minImageExtent;
    VkExtent2D actual_extent =
    {
        std::max(
            std::min((unsigned)w, max_extent.width), min_extent.width),
        std::max(
            std::min((unsigned)h, max_extent.height), min_extent.height)
    };

    // 0xFFFFFFFF means the surface size is decided by the swapchain, and 0
    // means the surface is currently not presentable (minimized)
    const VkExtent2D surface_extent = m_surface_capabilities.currentExtent;
    const bool surface_extent_valid =
        surface_extent.width != std::numeric_limits<uint32_t>::max() &&
        surface_extent.height != std::numeric_limits<uint32_t>::max() &&
        surface_extent.width != 0 && surface_extent.height != 0;
#if defined(__APPLE__)
    // MoltenVK stores the correctly rounded, high-dpi screen size in
    // currentExtent using half-to-even rounding
    actual_extent = m_surface_capabilities.currentExtent;
#elif defined(ANDROID)
    // The size SDL reports can lag behind (or differ from) the real size of
    // the surface, for example on foldables or in multi-window mode. The
    // surface itself knows best, currentExtent is in the current display
    // orientation, so it's swapped below (like before) when pre-rotating
    // https://developer.android.com/games/optimize/vulkan-prerotation
    if (surface_extent_valid)
    {
        actual_extent =
        {
            std::max(std::min(surface_extent.width, max_extent.width),
                min_extent.width),
            std::max(std::min(surface_extent.height, max_extent.height),
                min_extent.height)
        };
    }
#endif

    VkSwapchainCreateInfoKHR create_info = {};
    create_info.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    create_info.surface = m_vk->surface;
    create_info.minImageCount = swap_chain_images_count;
    create_info.imageFormat = surface_format.format;
    create_info.imageColorSpace = surface_format.colorSpace;
    create_info.imageExtent = actual_extent;
    create_info.imageArrayLayers = 1;
    create_info.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    // For screenshots (GEVulkanScreenShot), if the surface allows it
    m_swap_chain_transfer_src = (m_surface_capabilities.supportedUsageFlags &
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT) != 0;
    if (m_swap_chain_transfer_src)
        create_info.imageUsage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;

    uint32_t queueFamilyIndices[] = { m_graphics_family, m_present_family };
    if (m_graphics_family != m_present_family)
    {
        create_info.imageSharingMode = VK_SHARING_MODE_CONCURRENT;
        create_info.queueFamilyIndexCount = 2;
        create_info.pQueueFamilyIndices = queueFamilyIndices;
    }
    else
    {
        create_info.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    }

    if (m_surface_capabilities.currentTransform != VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR)
    {
        if (m_surface_capabilities.currentTransform == VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR ||
            m_surface_capabilities.currentTransform == VK_SURFACE_TRANSFORM_ROTATE_180_BIT_KHR ||
            m_surface_capabilities.currentTransform == VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR)
        {
            os::Printer::log("Vulkan preTransform", "using pre-rotation matrix");
        }
        else
        {
            m_surface_capabilities.currentTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
            os::Printer::log("Vulkan preTransform", "forcing identity, may affect performance");
        }
    }
    create_info.preTransform = m_surface_capabilities.currentTransform;
    create_info.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    if ((m_surface_capabilities.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR) == 0)
        create_info.compositeAlpha = VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR;
    create_info.presentMode = present_mode;
    create_info.clipped = VK_TRUE;
    create_info.oldSwapchain = VK_NULL_HANDLE;

    m_swap_chain_extent = actual_extent;
    // The window (not rotated), the game sees another screen if it's
    // overridden (the eye of VR glasses)
    WindowSize.Width = m_swap_chain_extent.width;
    WindowSize.Height = m_swap_chain_extent.height;
    applyStereoLimits();
    ScreenSize = (ScreenSizeOverride.Width > 0 && ScreenSizeOverride.Height > 0 &&
        m_stereo_active.m_mode == GSM_SIDE_BY_SIDE) ?
        ScreenSizeOverride : WindowSize;
    m_clip = getFullscreenClip();
    setViewPort(core::recti(0, 0, ScreenSize.Width, ScreenSize.Height));
    initPreRotationMatrix();
    if (m_surface_capabilities.currentTransform == VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR ||
        m_surface_capabilities.currentTransform == VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR)
    {
        std::swap(create_info.imageExtent.width, create_info.imageExtent.height);
        std::swap(m_swap_chain_extent.width, m_swap_chain_extent.height);
    }

    VkResult result = vkCreateSwapchainKHR(m_vk->device, &create_info, NULL,
        &m_vk->swap_chain);

    if (result != VK_SUCCESS)
        throw std::runtime_error("vkCreateSwapchainKHR failed");

    vkGetSwapchainImagesKHR(m_vk->device, m_vk->swap_chain, &swap_chain_images_count, NULL);
    m_vk->swap_chain_images.resize(swap_chain_images_count);
    vkGetSwapchainImagesKHR(m_vk->device, m_vk->swap_chain, &swap_chain_images_count,
        &m_vk->swap_chain_images[0]);

    m_swap_chain_image_format = surface_format.format;
    for (unsigned int i = 0; i < m_vk->swap_chain_images.size(); i++)
    {
        VkImageViewCreateInfo create_info = {};
        create_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        create_info.image = m_vk->swap_chain_images[i];
        create_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
        create_info.format = m_swap_chain_image_format;
        create_info.components.r = VK_COMPONENT_SWIZZLE_IDENTITY;
        create_info.components.g = VK_COMPONENT_SWIZZLE_IDENTITY;
        create_info.components.b = VK_COMPONENT_SWIZZLE_IDENTITY;
        create_info.components.a = VK_COMPONENT_SWIZZLE_IDENTITY;
        create_info.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        create_info.subresourceRange.baseMipLevel = 0;
        create_info.subresourceRange.levelCount = 1;
        create_info.subresourceRange.baseArrayLayer = 0;
        create_info.subresourceRange.layerCount = 1;

        VkImageView swap_chain_image_view = VK_NULL_HANDLE;
        VkResult result = vkCreateImageView(m_vk->device, &create_info, NULL,
            &swap_chain_image_view);

        if (result != VK_SUCCESS)
            throw std::runtime_error("vkCreateImageView failed");
        m_vk->swap_chain_image_views.push_back(swap_chain_image_view);
    }

    const float scale = getGEConfig()->m_render_scale;
    bool auto_deferred = getGEConfig()->m_pbr &&
        getGEConfig()->m_auto_deferred_type != GADT_DISABLED;
    bool deferred_split = getGEConfig()->m_deferred_split != 0;
    bool needs_deferred = auto_deferred || deferred_split;
    // The stages of the final chain (depth of field, anti-aliasing) are
    // applied to the final image of a FBO (compute shaders can't write the
    // swapchain image and the GUI is drawn over it), so the scene is rendered
    // to one (not to the swapchain image) even without render scaling and
    // deferred rendering
    m_final_pass_handles.clear();
    for (const GEFinalPassInfo& info : getEnabledFinalPasses())
        m_final_pass_handles.push_back(info.m_handle);
    const bool final_chain = isFinalChainEnabled();
    // The views of the eyes are composed from the render target (not the
    // swapchain image), which is as big as all of them
    const bool stereo = m_stereo_active.m_mode != GSM_OFF;
    if (scale != 1.0f || needs_deferred || final_chain || stereo)
    {
        core::dimension2du screen_size = getStereoTargetSize();
        screen_size.Width *= scale;
        screen_size.Height *= scale;
        bool swapchain_output = scale == 1.0f && !final_chain && !stereo;
        core::dimension2du orig_ss = core::dimension2du(
            m_swap_chain_extent.width, m_swap_chain_extent.height);
        m_rtt_texture = deferred_split ?
            new GEVulkanDeferredFBOSplit(this,
            swapchain_output ? orig_ss : screen_size, swapchain_output) :
            auto_deferred ?
            new GEVulkanDeferredFBO(this,
            swapchain_output ? orig_ss : screen_size, swapchain_output) :
            new GEVulkanFBOTexture(this, screen_size);
        m_rtt_texture->createRTT();
        if (final_chain)
        {
            delete m_final_chain;
            m_final_chain = new GEVulkanFinalChain(this, screen_size);
            m_final_chain->initTarget(m_rtt_texture, true/*main_target*/);
        }
    }
    else
    {
        m_depth_texture = GEVulkanAttachmentTexture::createDepthTexture(this,
            core::dimension2du(m_swap_chain_extent.width,
            m_swap_chain_extent.height));
    }
}   // createSwapChain

// ----------------------------------------------------------------------------
void GEVulkanDriver::createSyncObjects()
{
    VkSemaphoreCreateInfo semaphore_info = {};
    semaphore_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;

    VkFenceCreateInfo fence_info = {};
    fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    fence_info.flags = VK_FENCE_CREATE_SIGNALED_BIT;

    // The swapchain can be recreated with a different image count
    m_current_semaphore = 0;

    for (unsigned int i = 0; i < m_vk->swap_chain_images.size(); i++)
    {
        // Semaphores are per swapchain image:
        // image_available_semaphores are used for acquiring and indexed by
        // m_current_semaphore (the image index is not known before acquiring),
        // render_finished_semaphores are signaled by the submit and waited by
        // the presentation, so they must be indexed by the acquired image
        // index (m_image_index), because only re-acquiring the same image
        // guarantees that the previous presentation of it has finished with
        // the semaphore. Images are not necessarily acquired in order (for
        // example mailbox present mode), so a round-robin counter is not
        // enough for them.
        // See https://github.com/SaschaWillems/Vulkan/commit/64ba09900257ef0971c8ac0013a5f6448f51a45b
        // and https://docs.vulkan.org/guide/latest/swapchain_semaphore_reuse.html
        VkSemaphore image_available_semaphore;
        VkResult result = vkCreateSemaphore(m_vk->device, &semaphore_info, NULL,
            &image_available_semaphore);

        if (result != VK_SUCCESS)
        {
            throw std::runtime_error(
                "vkCreateSemaphore on image_available_semaphore failed");
        }

        VkSemaphore render_finished_semaphore;
        result = vkCreateSemaphore(m_vk->device, &semaphore_info, NULL,
            &render_finished_semaphore);

        if (result != VK_SUCCESS)
        {
            throw std::runtime_error(
                "vkCreateSemaphore on render_finished_semaphore failed");
        }
        m_vk->image_available_semaphores.push_back(image_available_semaphore);
        m_vk->render_finished_semaphores.push_back(render_finished_semaphore);
    }

    for (unsigned int i = 0; i < getMaxFrameInFlight(); i++)
    {
        VkFence in_flight_fence;
        VkResult result = vkCreateFence(m_vk->device, &fence_info, NULL,
            &in_flight_fence);

        if (result != VK_SUCCESS)
            throw std::runtime_error("vkCreateFence failed");

        m_vk->in_flight_fences.push_back(in_flight_fence);
    }
}   // createSyncObjects

// ----------------------------------------------------------------------------
void GEVulkanDriver::createCommandBuffers()
{
    m_vk->command_pools.resize(getMaxFrameInFlight());
    m_vk->command_buffers.resize(getMaxFrameInFlight());
    for (unsigned i = 0; i < getMaxFrameInFlight(); i++)
    {
        VkCommandPoolCreateInfo pool_info = {};
        pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pool_info.queueFamilyIndex = m_graphics_family;
        VkResult result = vkCreateCommandPool(m_vk->device, &pool_info,
            NULL, &m_vk->command_pools[i]);
        if (result != VK_SUCCESS)
            throw std::runtime_error("vkCreateCommandPool failed");

        VkCommandBufferAllocateInfo alloc_info = {};
        alloc_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        alloc_info.commandPool = m_vk->command_pools[i];
        alloc_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        alloc_info.commandBufferCount = 1;

        result = vkAllocateCommandBuffers(m_vk->device, &alloc_info,
            &m_vk->command_buffers[i]);
        if (result != VK_SUCCESS)
            throw std::runtime_error("vkAllocateCommandBuffers failed");
    }
}   // createCommandBuffers

// ----------------------------------------------------------------------------
void GEVulkanDriver::createSamplers()
{
    VkSampler sampler = VK_NULL_HANDLE;
    bool supported_anisotropy = m_features.samplerAnisotropy == VK_TRUE;
    // GVS_NEAREST
    VkSamplerCreateInfo sampler_info = {};
    sampler_info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sampler_info.magFilter = VK_FILTER_NEAREST;
    sampler_info.minFilter = VK_FILTER_NEAREST;
    sampler_info.maxLod = VK_LOD_CLAMP_NONE;
    sampler_info.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sampler_info.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sampler_info.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sampler_info.anisotropyEnable = supported_anisotropy;
    sampler_info.maxAnisotropy = 1.0;
    sampler_info.borderColor = VK_BORDER_COLOR_INT_OPAQUE_BLACK;
    sampler_info.unnormalizedCoordinates = VK_FALSE;
    sampler_info.compareEnable = VK_FALSE;
    sampler_info.compareOp = VK_COMPARE_OP_ALWAYS;
    sampler_info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    VkResult result = vkCreateSampler(m_vk->device, &sampler_info, NULL,
        &sampler);

    if (result != VK_SUCCESS)
        throw std::runtime_error("vkCreateSampler failed for GVS_NEAREST");
    m_vk->samplers[GVS_NEAREST] = sampler;

    // GVS_SKYBOX
    sampler_info.anisotropyEnable = false;
    sampler_info.magFilter = VK_FILTER_LINEAR;
    sampler_info.minFilter = VK_FILTER_LINEAR;
    sampler_info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    sampler_info.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampler_info.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampler_info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    result = vkCreateSampler(m_vk->device, &sampler_info, NULL,
        &sampler);

    if (result != VK_SUCCESS)
        throw std::runtime_error("vkCreateSampler failed for GVS_SKYBOX");
    m_vk->samplers[GVS_SKYBOX] = sampler;

    const float max_aniso = m_properties.limits.maxSamplerAnisotropy;
    // GVS_3D_MESH_MIPMAP_2
    sampler_info.anisotropyEnable = supported_anisotropy;
    sampler_info.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sampler_info.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sampler_info.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sampler_info.maxAnisotropy = std::min(2.0f, max_aniso);
    result = vkCreateSampler(m_vk->device, &sampler_info, NULL,
        &sampler);

    if (result != VK_SUCCESS)
    {
        throw std::runtime_error(
            "vkCreateSampler failed for GVS_3D_MESH_MIPMAP_2");
    }
    m_vk->samplers[GVS_3D_MESH_MIPMAP_2] = sampler;

    // GVS_3D_MESH_MIPMAP_4
    sampler_info.maxAnisotropy = std::min(4.0f, max_aniso);
    result = vkCreateSampler(m_vk->device, &sampler_info, NULL,
        &sampler);

    if (result != VK_SUCCESS)
    {
        throw std::runtime_error(
            "vkCreateSampler failed for GVS_3D_MESH_MIPMAP_4");
    }
    m_vk->samplers[GVS_3D_MESH_MIPMAP_4] = sampler;

    // GVS_3D_MESH_MIPMAP_16
    sampler_info.maxAnisotropy = std::min(16.0f, max_aniso);
    result = vkCreateSampler(m_vk->device, &sampler_info, NULL,
        &sampler);

    if (result != VK_SUCCESS)
    {
        throw std::runtime_error(
            "vkCreateSampler failed for GVS_3D_MESH_MIPMAP_16");
    }
    m_vk->samplers[GVS_3D_MESH_MIPMAP_16] = sampler;

    // GVS_2D_RENDER
    sampler_info.magFilter = VK_FILTER_LINEAR;
    sampler_info.minFilter = VK_FILTER_LINEAR;
    // Avoid artifacts when resizing down the screen
    sampler_info.maxLod = 0.25f;
    sampler_info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sampler_info.maxAnisotropy = 1.0f;
    result = vkCreateSampler(m_vk->device, &sampler_info, NULL,
        &sampler);

    if (result != VK_SUCCESS)
        throw std::runtime_error("vkCreateSampler failed for GVS_2D_RENDER");
    m_vk->samplers[GVS_2D_RENDER] = sampler;

    sampler_info.anisotropyEnable = false;
    sampler_info.maxLod = VK_LOD_CLAMP_NONE;
    sampler_info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    sampler_info.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampler_info.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampler_info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampler_info.compareEnable = VK_TRUE;
    sampler_info.compareOp = VK_COMPARE_OP_GREATER_OR_EQUAL;
    result = vkCreateSampler(m_vk->device, &sampler_info, NULL,
        &sampler);

    if (result != VK_SUCCESS)
        throw std::runtime_error("vkCreateSampler failed for GVS_SHADOW");
    m_vk->samplers[GVS_SHADOW] = sampler;

    sampler_info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sampler_info.compareOp = VK_COMPARE_OP_LESS;
    sampler_info.borderColor = VK_BORDER_COLOR_INT_OPAQUE_WHITE;
    result = vkCreateSampler(m_vk->device, &sampler_info, NULL,
        &sampler);

    if (result != VK_SUCCESS)
        throw std::runtime_error("vkCreateSampler failed for GVS_SHADOW_MAP");
    m_vk->samplers[GVS_SHADOW_MAP] = sampler;
}   // createSamplers

// ----------------------------------------------------------------------------
void GEVulkanDriver::createRenderPass()
{
    if (m_rtt_texture && m_rtt_texture->useSwapChainOutput())
        return;

    VkAttachmentDescription color_attachment = {};
    color_attachment.format = m_swap_chain_image_format;
    color_attachment.samples = VK_SAMPLE_COUNT_1_BIT;
    color_attachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    color_attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    color_attachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    color_attachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    color_attachment.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    color_attachment.finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;

    VkAttachmentReference color_attachment_ref = {};
    color_attachment_ref.attachment = 0;
    color_attachment_ref.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

    VkAttachmentDescription depth_attachment = {};
    if (m_depth_texture)
        depth_attachment.format = m_depth_texture->getInternalFormat();
    depth_attachment.samples = VK_SAMPLE_COUNT_1_BIT;
    depth_attachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    depth_attachment.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    depth_attachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    depth_attachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    depth_attachment.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    depth_attachment.finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

    VkAttachmentReference depth_attachment_ref = {};
    depth_attachment_ref.attachment = 1;
    depth_attachment_ref.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

    VkSubpassDescription subpass = {};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 1;
    subpass.pColorAttachments = &color_attachment_ref;
    if (m_depth_texture)
        subpass.pDepthStencilAttachment = &depth_attachment_ref;

    VkSubpassDependency dependency = {};
    dependency.srcSubpass = VK_SUBPASS_EXTERNAL;
    dependency.dstSubpass = 0;
    dependency.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    if (m_depth_texture)
        dependency.srcStageMask |= VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    if (m_depth_texture)
        dependency.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    else
        dependency.srcAccessMask = 0;
    dependency.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    if (m_depth_texture)
        dependency.dstStageMask |= VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
    dependency.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    if (m_depth_texture)
        dependency.dstAccessMask |= VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

    std::vector<VkAttachmentDescription> attachments =
        {
            color_attachment,
        };
    if (m_depth_texture)
        attachments.push_back(depth_attachment);
    VkRenderPassCreateInfo render_pass_info = {};
    render_pass_info.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    render_pass_info.attachmentCount = (uint32_t)(attachments.size());
    render_pass_info.pAttachments = &attachments[0];
    render_pass_info.subpassCount = 1;
    render_pass_info.pSubpasses = &subpass;
    render_pass_info.dependencyCount = 1;
    render_pass_info.pDependencies = &dependency;

    VkResult result = vkCreateRenderPass(m_vk->device, &render_pass_info, NULL,
        &m_vk->render_pass);

    if (result != VK_SUCCESS)
        throw std::runtime_error("vkCreateRenderPass failed");
}   // createRenderPass

// ----------------------------------------------------------------------------
void GEVulkanDriver::createFramebuffers()
{
    if (m_rtt_texture && m_rtt_texture->useSwapChainOutput())
        return;

    const std::vector<VkImageView>& image_views = m_vk->swap_chain_image_views;
    for (unsigned int i = 0; i < image_views.size(); i++)
    {
        std::vector<VkImageView> attachments =
        {
            image_views[i]
        };
        if (m_depth_texture)
        {
            attachments.push_back(
                (VkImageView)m_depth_texture->getTextureHandler());
        }
        VkFramebufferCreateInfo framebuffer_info = {};
        framebuffer_info.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        framebuffer_info.renderPass = m_vk->render_pass;
        framebuffer_info.attachmentCount = (uint32_t)(attachments.size());
        framebuffer_info.pAttachments = &attachments[0];
        framebuffer_info.width = m_swap_chain_extent.width;
        framebuffer_info.height = m_swap_chain_extent.height;
        framebuffer_info.layers = 1;

        VkFramebuffer swap_chain_framebuffer = VK_NULL_HANDLE;
        VkResult result = vkCreateFramebuffer(m_vk->device, &framebuffer_info,
            NULL, &swap_chain_framebuffer);
        if (result != VK_SUCCESS)
            throw std::runtime_error("vkCreateFramebuffer failed");

        m_vk->swap_chain_framebuffers.push_back(swap_chain_framebuffer);
    }
}   // createFramebuffers


// ----------------------------------------------------------------------------
bool GEVulkanDriver::createBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                                  VmaAllocationCreateInfo& alloc_create_info,
                                  VkBuffer& buffer,
                                  VmaAllocation& buffer_allocation)
{
    VkBufferCreateInfo buffer_info = {};
    buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buffer_info.size = size;
    buffer_info.usage = usage;
    buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    return vmaCreateBuffer(m_vk->allocator,
        &buffer_info, &alloc_create_info, &buffer, &buffer_allocation, NULL) ==
        VK_SUCCESS;
}   // createBuffer

// ----------------------------------------------------------------------------
void GEVulkanDriver::copyBuffer(VkBuffer src_buffer, VkBuffer dst_buffer,
                                VkDeviceSize size)
{
    VkCommandBuffer command_buffer = GEVulkanCommandLoader::beginSingleTimeCommands();

    VkBufferCopy copy_region = {};
    copy_region.size = size;
    vkCmdCopyBuffer(command_buffer, src_buffer, dst_buffer, 1, &copy_region);

    GEVulkanCommandLoader::endSingleTimeCommands(command_buffer);
}   // copyBuffer

// ----------------------------------------------------------------------------
void GEVulkanDriver::OnResize(const core::dimension2d<u32>& size)
{
    m_params.WindowSize = size;
    CNullDriver::OnResize(size);
    std::lock_guard<std::timed_mutex> lock(m_window_mutex);
    // Created with the new size when rendering resumes
    if (updateWindowState())
    {
        destroySwapChainRelated(false/*handle_surface*/);
        createSwapChainRelated(false/*handle_surface*/);
    }
}   // OnResize

// ----------------------------------------------------------------------------
bool GEVulkanDriver::beginScene(bool backBuffer, bool zBuffer, SColor color,
                                const SExposedVideoData& videoData,
                                core::rect<s32>* sourceRect)
{
    GEMaterialManager::update();
    if (m_billboard_quad == NULL && m_irrlicht_device->getSceneManager() &&
        m_irrlicht_device->getSceneManager()->getMeshCache())
        createBillboardQuad();

    bool rendering = false;
    {
        std::lock_guard<std::timed_mutex> lock(m_window_mutex);
        rendering = updateWindowState();
    }
    if (!rendering ||
        !video::CNullDriver::beginScene(backBuffer, zBuffer, color, videoData,
        sourceRect))
        return false;

    for (GEVulkanDynamicSPMBuffer* buffer : m_dynamic_spm_buffers)
        buffer->updateVertexIndexBuffer(m_current_buffer_idx);

    m_clear_color = color;
    PrimitivesDrawn = 0;
    m_frame_number++;

    if (m_rtt_texture && !m_rtt_texture->useSwapChainOutput())
    {
        if (m_stereo_active.m_mode != GSM_OFF)
            queueStereoComposition();
        else
        {
            draw2DImage(m_rtt_texture,core::recti(0, 0,
                ScreenSize.Width, ScreenSize.Height),
                core::recti(0, 0,
                m_rtt_texture->getSize().Width,
                m_rtt_texture->getSize().Height));
        }
    }
    return true;
}   // beginScene

// ----------------------------------------------------------------------------
/** The target is rejected if the views of the eyes don't fit in it. */
void GEVulkanDriver::applyStereoLimits()
{
    m_stereo_active = m_stereo_wanted;
    m_anaglyph_stacked = false;
    if (m_stereo_active.m_mode == GSM_OFF)
        return;
    const unsigned max_size =
        m_properties.limits.maxImageDimension2D;
    const float scale = getGEConfig()->m_render_scale;
    auto fits = [&]()
    {
        const core::dimension2du target = getStereoTargetSize();
        return target.Width * scale <= max_size &&
            target.Height * scale <= max_size;
    };
    if (fits())
        return;
    if (m_stereo_active.m_mode == GSM_ANAGLYPH)
    {
        // The other direction may fit (a window is usually wider than tall)
        m_anaglyph_stacked = true;
        if (fits())
            return;
        m_anaglyph_stacked = false;
    }
    const core::dimension2du target = getStereoTargetSize();
    logMessage(GLL_WARNING, "Stereo 3D needs a render target of %ux%u"
        ", the maximum is %u, so it's disabled",
        (unsigned)(target.Width * scale), (unsigned)(target.Height * scale),
        max_size);
    m_stereo_active = GEStereoConfig();
}   // applyStereoLimits

// ----------------------------------------------------------------------------
void GEVulkanDriver::setStereo(const GEStereoConfig& config)
{
    if (config == m_stereo_wanted)
        return;
    const bool mode_changed = config.m_mode != m_stereo_wanted.m_mode;
    m_stereo_wanted = config;
    if (mode_changed)
    {
        // Another size of the render target
        updateDriver(true/*scale_changed*/);
    }
    else if (m_stereo_active.m_mode == m_stereo_wanted.m_mode)
    {
        // The same render target
        m_stereo_active = m_stereo_wanted;
    }
}   // setStereo

// ----------------------------------------------------------------------------
core::dimension2du GEVulkanDriver::getStereoTargetSize() const
{
    core::dimension2du size = WindowSize;
    if (m_stereo_active.m_mode == GSM_ANAGLYPH)
    {
        if (m_anaglyph_stacked)
            size.Height *= 2;
        else
            size.Width *= 2;
    }
    return size;
}   // getStereoTargetSize

// ----------------------------------------------------------------------------
bool GEVulkanDriver::getStereoGuiRect(int eye, core::rect<s32>* rect) const
{
    if (m_stereo_active.m_mode != GSM_SIDE_BY_SIDE || eye < 0 || eye > 1)
        return false;
    *rect = m_stereo_active.m_eye_rects[eye];
    return rect->getWidth() > 0 && rect->getHeight() > 0;
}   // getStereoGuiRect

// ----------------------------------------------------------------------------
core::rect<s32> GEVulkanDriver::getStereoEyeRect(int eye) const
{
    if (m_stereo_active.m_mode == GSM_ANAGLYPH)
    {
        const s32 w = (s32)WindowSize.Width;
        const s32 h = (s32)WindowSize.Height;
        if (m_anaglyph_stacked)
            return core::rect<s32>(0, eye == 0 ? 0 : h, w, eye == 0 ? h : h * 2);
        return core::rect<s32>(eye == 0 ? 0 : w, 0, eye == 0 ? w : w * 2, h);
    }
    if (m_stereo_active.m_mode == GSM_SIDE_BY_SIDE)
        return m_stereo_active.m_eye_rects[eye == 0 ? 0 : 1];
    return core::rect<s32>(0, 0, WindowSize.Width, WindowSize.Height);
}   // getStereoEyeRect

// ----------------------------------------------------------------------------
core::rect<s32> GEVulkanDriver::getStereoViewport(
                    const core::rect<s32>& game_viewport, int eye) const
{
    if (m_stereo_active.m_mode == GSM_OFF || ScreenSize.Width == 0 ||
        ScreenSize.Height == 0)
        return game_viewport;
    const core::rect<s32> eye_rect = getStereoEyeRect(eye);
    // From the screen of the game to the rectangle of the eye (the same size
    // as the screen of the game, except for the squeezed side by side), the
    // sides are rounded the same way so views never leave holes
    const long long ew = eye_rect.getWidth();
    const long long eh = eye_rect.getHeight();
    const long long sw = ScreenSize.Width;
    const long long sh = ScreenSize.Height;
    return core::rect<s32>(
        eye_rect.UpperLeftCorner.X + (s32)(game_viewport.UpperLeftCorner.X * ew / sw),
        eye_rect.UpperLeftCorner.Y + (s32)(game_viewport.UpperLeftCorner.Y * eh / sh),
        eye_rect.UpperLeftCorner.X + (s32)(game_viewport.LowerRightCorner.X * ew / sw),
        eye_rect.UpperLeftCorner.Y + (s32)(game_viewport.LowerRightCorner.Y * eh / sh));
}   // getStereoViewport

// ----------------------------------------------------------------------------
void GEVulkanDriver::setActiveCameraViewport(const core::rect<s32>& viewport)
{
    if (m_irrlicht_device->getSceneManager() &&
        m_irrlicht_device->getSceneManager()->getActiveCamera())
    {
        GEVulkanCameraSceneNode* cam = static_cast<GEVulkanCameraSceneNode*>
            (m_irrlicht_device->getSceneManager()->getActiveCamera());
        cam->setViewPort(viewport);
    }
}   // setActiveCameraViewport

// ----------------------------------------------------------------------------
void GEVulkanDriver::setScreenSizeOverride(const core::dimension2du& size)
{
    // Not CNullDriver's: it makes the swapchain again with OnResize, but the
    // render target is the size of the window, so only the screen of the game
    // changes
    if (size == ScreenSizeOverride)
        return;
    ScreenSizeOverride = size;
    const bool valid = size.Width > 0 && size.Height > 0 &&
        m_stereo_active.m_mode == GSM_SIDE_BY_SIDE;
    const core::dimension2du screen = valid ? size : WindowSize;
    if (screen == ScreenSize || screen.Width == 0 || screen.Height == 0)
        return;
    if (ViewPort.getWidth() == (s32)ScreenSize.Width &&
        ViewPort.getHeight() == (s32)ScreenSize.Height)
        ViewPort = core::rect<s32>(0, 0, screen.Width, screen.Height);
    ScreenSize = screen;
    m_clip = getFullscreenClip();
}   // setScreenSizeOverride

// ----------------------------------------------------------------------------
/** Queues the images of the eyes which are drawn before everything else
 *  (the gui) to the swapchain image. */
void GEVulkanDriver::queueStereoComposition()
{
    const core::dimension2du target = getStereoTargetSize();
    const core::dimension2du tex = m_rtt_texture->getSize();
    if (target.Width == 0 || target.Height == 0)
        return;
    // From the target without the render scale to the texture
    auto to_source = [&](const core::rect<s32>& r)
    {
        return core::rect<s32>(
            (s32)((long long)r.UpperLeftCorner.X * tex.Width / target.Width),
            (s32)((long long)r.UpperLeftCorner.Y * tex.Height / target.Height),
            (s32)((long long)r.LowerRightCorner.X * tex.Width / target.Width),
            (s32)((long long)r.LowerRightCorner.Y * tex.Height /
            target.Height));
    };
    const core::rect<s32> window(0, 0, WindowSize.Width, WindowSize.Height);
    for (int eye = 0; eye < 2; eye++)
    {
        const core::rect<s32> source = to_source(getStereoEyeRect(eye));
        if (m_stereo_active.m_mode == GSM_ANAGLYPH)
        {
            // Every eye writes only its own channels: the first one (all
            // channels but the ones of the other eye) replaces the image, the
            // other one is added to it
            const video::SColor color = m_stereo_active.m_green_magenta ?
                (eye == 0 ? video::SColor(255, 0, 255, 0) :
                video::SColor(255, 255, 0, 255)) :
                (eye == 0 ? video::SColor(255, 255, 0, 0) :
                video::SColor(255, 0, 255, 255));
            GEVulkan2dRenderer::addCompositionImage(m_rtt_texture, window,
                source, color, eye == 1/*additive*/, window);
        }
        else
        {
            const core::rect<s32>& dest = m_stereo_active.m_eye_rects[eye];
            GEVulkan2dRenderer::addCompositionImage(m_rtt_texture, dest,
                source, video::SColor(255, 255, 255, 255),
                false/*additive*/, dest);
        }
    }
    GEVulkan2dRenderer::endComposition();
}   // queueStereoComposition

// ----------------------------------------------------------------------------
bool GEVulkanDriver::endScene()
{
    // The draw calls of drawAll() are used in buildCommandBuffers, they must be
    // cleared in all the cases (including early return)
    struct EndFrameGuard
    {
        GEVulkanDriver* m_driver;
        ~EndFrameGuard()
        {
            static_cast<GEVulkanSceneManager*>(m_driver->m_irrlicht_device
                ->getSceneManager())->endFrame(m_driver);
        }
    } end_frame_guard = { this };
    // Held until the frame is presented, see m_window_mutex
    std::lock_guard<std::timed_mutex> window_lock(m_window_mutex);
    if (!updateWindowState())
    {
        GEVulkan2dRenderer::clear();
        return false;
    }

    GEVulkanSceneManager* sm = static_cast<GEVulkanSceneManager*>(
        m_irrlicht_device->getSceneManager());
    bool in_game = false;
    // The positions of all cameras (splitscreen has many) drawn in the game
    // target
    std::vector<irr::core::vector3df> rt_cameras;
    for (GEVulkanTargetGroup* g : sm->getFrameGroups())
    {
        if (g->m_target == m_rtt_texture)
        {
            in_game = true;
            for (unsigned i = 0; i < g->m_used; i++)
            {
                rt_cameras.push_back(
                    g->m_dcs[i].second->getAbsolutePosition());
            }
            break;
        }
    }
    if (in_game && GEVulkanDeferredFBOSplit::needsRT() && m_rt_scene)
    {
        // Geometries with alpha tested materials are only in a scene which
        // was built with the setting on
        if (m_rt_scene->isReady() && m_rt_scene->getBuiltAlphatest() !=
            getGEConfig()->m_ray_tracing.m_alphatest)
            m_rt_scene->clear();
        if (!m_rt_scene->isReady())
            m_rt_scene->build(sm->getRootSceneNode(), *sm->getStaticScene());
        else
        {
            // Writes the GERTGeometry and the instances directly into the host
            // buffers of this frame, so it must be before the fence is waited
            // like GEVulkanDrawCall::generate (a build writes all buffers).
            // Animated UVs also update when dynamic objects are disabled.
            m_rt_scene->update(sm->getRootSceneNode(), *sm->getStaticScene(),
                rt_cameras);
        }
    }

    if (m_final_chain)
    {
        // Which stages of the final chain run in this frame decides which
        // image of the targets is sampled (GEVulkanFBOTexture::getImageView),
        // so it has to be known before the descriptors are updated. The same
        // targets and draw calls as buildCommandBuffers
        static const std::vector<std::pair<GEVulkanDrawCall*,
            GEVulkanCamera*> > no_draw_calls;
        bool main_prepared = false;
        for (GEVulkanTargetGroup* g : sm->getFrameGroups())
        {
            if (!g->m_target)
                continue;
            if (g->m_target == m_rtt_texture)
            {
                m_final_chain->prepare(g->m_target, g->m_dcs);
                main_prepared = true;
            }
            else if (!g->m_observer.expired())
                m_final_chain->prepare(g->m_target, g->m_dcs);
        }
        // The main target is rendered (and the chain runs) also without draw
        // calls
        if (!main_prepared && m_rtt_texture)
            m_final_chain->prepare(m_rtt_texture, no_draw_calls);
    }

    GEVulkan2dRenderer::updateTextureDescriptor();
    m_mesh_texture_descriptor->updateDescriptor();
    const auto recreate_swap_chain = [this](bool handle_surface)
    {
        destroySwapChainRelated(handle_surface);
        try
        {
            createSwapChainRelated(handle_surface);
        }
        catch (std::exception&)
        {
            // Swapchain creation can fail while minimized
            destroySwapChainRelated(handle_surface);
        }
    };
    if (m_vk->in_flight_fences.empty() || vkWaitForFences(m_vk->device, 1,
        &m_vk->in_flight_fences[m_current_frame], VK_TRUE, 2000000000) ==
        VK_TIMEOUT)
    {
        // Attempt to restore after out focus in gnome fullscreen
        video::CNullDriver::endScene();
        GEVulkan2dRenderer::clear();
        recreate_swap_chain(false/*handle_surface*/);
        return true;
    }

    // The copies of the screenshots of this frame in flight are complete
    if (m_screenshot)
        m_screenshot->handleFrame(m_current_frame);
    VkFence fence = m_vk->in_flight_fences[m_current_frame];
    vkResetCommandPool(m_vk->device, m_vk->command_pools[m_current_frame], 0);

    VkSemaphore semaphore = m_vk->image_available_semaphores[m_current_semaphore];
    // Not forever, m_window_mutex is held and the UI thread of Android may be
    // waiting for it, a timeout only skips this frame
    // Unfortunately android has no support for limited timeout yet
    VkResult result = vkAcquireNextImageKHR(m_vk->device, m_vk->swap_chain,
        std::numeric_limits<uint64_t>::max(), semaphore, VK_NULL_HANDLE,
        &m_image_index);

    if (result != VK_SUCCESS && result != VK_SUBOPTIMAL_KHR)
    {
        video::CNullDriver::endScene();
        GEVulkan2dRenderer::clear();
        if (result == VK_ERROR_OUT_OF_DATE_KHR ||
            result == VK_ERROR_SURFACE_LOST_KHR)
            recreate_swap_chain(result == VK_ERROR_SURFACE_LOST_KHR);
        return false;
    }
    // SUBOPTIMAL still acquires an image and signals the semaphore, so it must
    // be submitted/presented before its semaphore and swapchain are replaced.
    const bool acquire_suboptimal = result == VK_SUBOPTIMAL_KHR;

    buildCommandBuffers();
    // Reset only after a successful acquisition. Otherwise this fence would
    // never be signaled by a queue submission, causing the next frame to wait
    // for the full timeout before attempting recovery.
    vkResetFences(m_vk->device, 1, &fence);

    VkSemaphore wait_semaphores[] = {m_vk->image_available_semaphores[m_current_semaphore]};
    VkPipelineStageFlags wait_stages[] = {VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT};
    VkSemaphore signal_semaphores[] = {m_vk->render_finished_semaphores[m_image_index]};

    VkSubmitInfo submit_info = {};
    submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit_info.waitSemaphoreCount = 1;
    submit_info.pWaitSemaphores = wait_semaphores;
    submit_info.pWaitDstStageMask = wait_stages;
    submit_info.commandBufferCount = 1;
    submit_info.pCommandBuffers = &m_vk->command_buffers[m_current_frame];
    submit_info.signalSemaphoreCount = 1;
    submit_info.pSignalSemaphores = signal_semaphores;

    VkQueue queue = VK_NULL_HANDLE;
    std::unique_lock<std::mutex> ul = getGraphicsQueue(&queue);
    result = vkQueueSubmit(queue, 1, &submit_info,
        m_vk->in_flight_fences[m_current_frame]);
    ul.unlock();

    if (result != VK_SUCCESS)
        throw std::runtime_error("vkQueueSubmit failed");

    VkSemaphore semaphores[] =
    {
        m_vk->render_finished_semaphores[m_image_index]
    };
    VkSwapchainKHR swap_chains[] =
    {
        m_vk->swap_chain
    };

    VkPresentInfoKHR present_info = {};
    present_info.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
    present_info.waitSemaphoreCount = 1;
    present_info.pWaitSemaphores = semaphores;
    present_info.swapchainCount = 1;
    present_info.pSwapchains = swap_chains;
    present_info.pImageIndices = &m_image_index;

    m_current_frame = (m_current_frame + 1) % getMaxFrameInFlight();
    m_current_buffer_idx =
        (m_current_buffer_idx + 1) % (getMaxFrameInFlight() + 1);
    m_current_semaphore = (m_current_semaphore + 1) %
        m_vk->swap_chain_images.size();

    if (m_present_queue)
        result = vkQueuePresentKHR(m_present_queue, &present_info);
    else
    {
        VkQueue present_queue = VK_NULL_HANDLE;
        std::unique_lock<std::mutex> ul = getGraphicsQueue(&present_queue);
        result = vkQueuePresentKHR(present_queue, &present_info);
        ul.unlock();
    }
    const bool end_scene_result = video::CNullDriver::endScene();
    if (result == VK_ERROR_SURFACE_LOST_KHR)
    {
        recreate_swap_chain(true/*handle_surface*/);
        return false;
    }
    if (result == VK_ERROR_OUT_OF_DATE_KHR || result == VK_SUBOPTIMAL_KHR ||
        (acquire_suboptimal && result == VK_SUCCESS))
    {
        recreate_swap_chain(false/*handle_surface*/);
        return false;
    }

    return end_scene_result && result == VK_SUCCESS;
}   // endScene

// ----------------------------------------------------------------------------
void GEVulkanDriver::draw2DVertexPrimitiveList(const void* vertices,
                                               u32 vertexCount,
                                               const void* indexList,
                                               u32 primitiveCount,
                                               E_VERTEX_TYPE vType,
                                               scene::E_PRIMITIVE_TYPE pType,
                                               E_INDEX_TYPE iType)
{
    const GEVulkanTexture* texture =
        dynamic_cast<const GEVulkanTexture*>(Material.getTexture(0));
    if (!texture)
        return;
    if (vType != EVT_STANDARD || iType != EIT_16BIT)
        return;
    if (pType == irr::scene::EPT_TRIANGLES)
    {
        S3DVertex* v = (S3DVertex*)vertices;
        u16* i = (u16*)indexList;
        GEVulkan2dRenderer::addVerticesIndices(v, vertexCount, i,
            primitiveCount, texture);
    }
    else if (pType == irr::scene::EPT_TRIANGLE_FAN)
    {
        std::vector<uint16_t> new_idx;
        uint16_t* idx = (uint16_t*)indexList;
        for (unsigned i = 0; i < primitiveCount; i++)
        {
            new_idx.push_back(idx[0]);
            new_idx.push_back(idx[i + 1]);
            new_idx.push_back(idx[i + 2]);
        }
        S3DVertex* v = (S3DVertex*)vertices;
        GEVulkan2dRenderer::addVerticesIndices(v, vertexCount, new_idx.data(),
            primitiveCount, texture);
    }
}   // draw2DVertexPrimitiveList

// ----------------------------------------------------------------------------
void GEVulkanDriver::draw2DImage(const video::ITexture* tex,
                                 const core::position2d<s32>& destPos,
                                 const core::rect<s32>& sourceRect,
                                 const core::rect<s32>* clipRect,
                                 SColor color, bool useAlphaChannelOfTexture)
{
    const GEVulkanTexture* texture = dynamic_cast<const GEVulkanTexture*>(tex);
    if (!texture)
        return;

    if (!sourceRect.isValid())
        return;

    core::position2d<s32> targetPos = destPos;
    core::position2d<s32> sourcePos = sourceRect.UpperLeftCorner;
    // This needs to be signed as it may go negative.
    core::dimension2d<s32> sourceSize(sourceRect.getSize());

    if (clipRect)
    {
        if (targetPos.X < clipRect->UpperLeftCorner.X)
        {
            sourceSize.Width += targetPos.X - clipRect->UpperLeftCorner.X;
            if (sourceSize.Width <= 0)
                return;

            sourcePos.X -= targetPos.X - clipRect->UpperLeftCorner.X;
            targetPos.X = clipRect->UpperLeftCorner.X;
        }

        if (targetPos.X + (s32)sourceSize.Width > clipRect->LowerRightCorner.X)
        {
            sourceSize.Width -= (targetPos.X + sourceSize.Width) - clipRect->LowerRightCorner.X;
            if (sourceSize.Width <= 0)
                return;
        }

        if (targetPos.Y < clipRect->UpperLeftCorner.Y)
        {
            sourceSize.Height += targetPos.Y - clipRect->UpperLeftCorner.Y;
            if (sourceSize.Height <= 0)
                return;

            sourcePos.Y -= targetPos.Y - clipRect->UpperLeftCorner.Y;
            targetPos.Y = clipRect->UpperLeftCorner.Y;
        }

        if (targetPos.Y + (s32)sourceSize.Height > clipRect->LowerRightCorner.Y)
        {
            sourceSize.Height -= (targetPos.Y + sourceSize.Height) - clipRect->LowerRightCorner.Y;
            if (sourceSize.Height <= 0)
                return;
        }
    }

    // clip these coordinates

    if (targetPos.X<0)
    {
        sourceSize.Width += targetPos.X;
        if (sourceSize.Width <= 0)
            return;

        sourcePos.X -= targetPos.X;
        targetPos.X = 0;
    }

    const core::dimension2d<u32>& renderTargetSize = getCurrentRenderTargetSize();

    if (targetPos.X + sourceSize.Width > (s32)renderTargetSize.Width)
    {
        sourceSize.Width -= (targetPos.X + sourceSize.Width) - renderTargetSize.Width;
        if (sourceSize.Width <= 0)
            return;
    }

    if (targetPos.Y<0)
    {
        sourceSize.Height += targetPos.Y;
        if (sourceSize.Height <= 0)
            return;

        sourcePos.Y -= targetPos.Y;
        targetPos.Y = 0;
    }

    if (targetPos.Y + sourceSize.Height > (s32)renderTargetSize.Height)
    {
        sourceSize.Height -= (targetPos.Y + sourceSize.Height) - renderTargetSize.Height;
        if (sourceSize.Height <= 0)
            return;
    }

    // ok, we've clipped everything.
    // now draw it.

    core::rect<f32> tcoords;
    tcoords.UpperLeftCorner.X = (((f32)sourcePos.X)) / texture->getSize().Width ;
    tcoords.UpperLeftCorner.Y = (((f32)sourcePos.Y)) / texture->getSize().Height;
    tcoords.LowerRightCorner.X = tcoords.UpperLeftCorner.X + ((f32)(sourceSize.Width) / texture->getSize().Width);
    tcoords.LowerRightCorner.Y = tcoords.UpperLeftCorner.Y + ((f32)(sourceSize.Height) / texture->getSize().Height);

    const core::rect<s32> poss(targetPos, sourceSize);

    S3DVertex vtx[4];
    vtx[0] = S3DVertex((f32)poss.UpperLeftCorner.X, (f32)poss.UpperLeftCorner.Y, 0.0f,
            0.0f, 0.0f, 0.0f, color,
            tcoords.UpperLeftCorner.X, tcoords.UpperLeftCorner.Y);
    vtx[1] = S3DVertex((f32)poss.LowerRightCorner.X, (f32)poss.UpperLeftCorner.Y, 0.0f,
            0.0f, 0.0f, 0.0f, color,
            tcoords.LowerRightCorner.X, tcoords.UpperLeftCorner.Y);
    vtx[2] = S3DVertex((f32)poss.LowerRightCorner.X, (f32)poss.LowerRightCorner.Y, 0.0f,
            0.0f, 0.0f, 0.0f, color,
            tcoords.LowerRightCorner.X, tcoords.LowerRightCorner.Y);
    vtx[3] = S3DVertex((f32)poss.UpperLeftCorner.X, (f32)poss.LowerRightCorner.Y, 0.0f,
            0.0f, 0.0f, 0.0f, color,
            tcoords.UpperLeftCorner.X, tcoords.LowerRightCorner.Y);

    u16 indices[6] = {0,1,2,0,2,3};

    if (clipRect)
        enableScissorTest(*clipRect);
    GEVulkan2dRenderer::addVerticesIndices(&vtx[0], 4, &indices[0], 2, texture);
    if (clipRect)
        disableScissorTest();
}   // draw2DImage

// ----------------------------------------------------------------------------
void GEVulkanDriver::draw2DImage(const video::ITexture* tex,
                                 const core::rect<s32>& destRect,
                                 const core::rect<s32>& sourceRect,
                                 const core::rect<s32>* clipRect,
                                 const video::SColor* const colors,
                                 bool useAlphaChannelOfTexture)
{
    const GEVulkanTexture* texture = dynamic_cast<const GEVulkanTexture*>(tex);
    if (!texture)
        return;

    const core::dimension2d<u32>& ss = texture->getSize();
    core::rect<f32> tcoords;
    tcoords.UpperLeftCorner.X = (f32)sourceRect.UpperLeftCorner.X / (f32)ss.Width;
    tcoords.UpperLeftCorner.Y = (f32)sourceRect.UpperLeftCorner.Y / (f32)ss.Height;
    tcoords.LowerRightCorner.X = (f32)sourceRect.LowerRightCorner.X / (f32)ss.Width;
    tcoords.LowerRightCorner.Y = (f32)sourceRect.LowerRightCorner.Y / (f32)ss.Height;

    const core::dimension2d<u32>& renderTargetSize = getCurrentRenderTargetSize();

    const video::SColor temp[4] =
    {
        0xFFFFFFFF,
        0xFFFFFFFF,
        0xFFFFFFFF,
        0xFFFFFFFF
    };

    const video::SColor* const useColor = colors ? colors : temp;

    S3DVertex vtx[4];
    vtx[0] = S3DVertex((f32)destRect.UpperLeftCorner.X, (f32)destRect.UpperLeftCorner.Y, 0.0f,
            0.0f, 0.0f, 0.0f, useColor[0],
            tcoords.UpperLeftCorner.X, tcoords.UpperLeftCorner.Y);
    vtx[1] = S3DVertex((f32)destRect.LowerRightCorner.X, (f32)destRect.UpperLeftCorner.Y, 0.0f,
            0.0f, 0.0f, 0.0f, useColor[3],
            tcoords.LowerRightCorner.X, tcoords.UpperLeftCorner.Y);
    vtx[2] = S3DVertex((f32)destRect.LowerRightCorner.X, (f32)destRect.LowerRightCorner.Y, 0.0f,
            0.0f, 0.0f, 0.0f, useColor[2],
            tcoords.LowerRightCorner.X, tcoords.LowerRightCorner.Y);
    vtx[3] = S3DVertex((f32)destRect.UpperLeftCorner.X, (f32)destRect.LowerRightCorner.Y, 0.0f,
            0.0f, 0.0f, 0.0f, useColor[1],
            tcoords.UpperLeftCorner.X, tcoords.LowerRightCorner.Y);

    u16 indices[6] = {0,1,2,0,2,3};

    if (clipRect)
        enableScissorTest(*clipRect);
    GEVulkan2dRenderer::addVerticesIndices(&vtx[0], 4, &indices[0], 2, texture);
    if (clipRect)
        disableScissorTest();
}   // draw2DImage

// ----------------------------------------------------------------------------
void GEVulkanDriver::draw2DImageBatch(const video::ITexture* tex,
                          const core::array<core::position2d<s32> >& positions,
                          const core::array<core::rect<s32> >& sourceRects,
                          const core::rect<s32>* clipRect, SColor color,
                          bool useAlphaChannelOfTexture)
{
    const GEVulkanTexture* texture = dynamic_cast<const GEVulkanTexture*>(tex);
    if (!texture)
        return;

    const irr::u32 drawCount = core::min_<u32>(positions.size(), sourceRects.size());

    core::array<S3DVertex> vtx(drawCount * 4);
    core::array<u16> indices(drawCount * 6);

    for(u32 i = 0;i < drawCount;i++)
    {
        core::position2d<s32> targetPos = positions[i];
        core::position2d<s32> sourcePos = sourceRects[i].UpperLeftCorner;
        // This needs to be signed as it may go negative.
        core::dimension2d<s32> sourceSize(sourceRects[i].getSize());

        if (clipRect)
        {
            if (targetPos.X < clipRect->UpperLeftCorner.X)
            {
                sourceSize.Width += targetPos.X - clipRect->UpperLeftCorner.X;
                if (sourceSize.Width <= 0)
                    continue;

                sourcePos.X -= targetPos.X - clipRect->UpperLeftCorner.X;
                targetPos.X = clipRect->UpperLeftCorner.X;
            }

            if (targetPos.X + (s32)sourceSize.Width > clipRect->LowerRightCorner.X)
            {
                sourceSize.Width -= (targetPos.X + sourceSize.Width) - clipRect->LowerRightCorner.X;
                if (sourceSize.Width <= 0)
                    continue;
            }

            if (targetPos.Y < clipRect->UpperLeftCorner.Y)
            {
                sourceSize.Height += targetPos.Y - clipRect->UpperLeftCorner.Y;
                if (sourceSize.Height <= 0)
                    continue;

                sourcePos.Y -= targetPos.Y - clipRect->UpperLeftCorner.Y;
                targetPos.Y = clipRect->UpperLeftCorner.Y;
            }

            if (targetPos.Y + (s32)sourceSize.Height > clipRect->LowerRightCorner.Y)
            {
                sourceSize.Height -= (targetPos.Y + sourceSize.Height) - clipRect->LowerRightCorner.Y;
                if (sourceSize.Height <= 0)
                    continue;
            }
        }

        // clip these coordinates

        if (targetPos.X<0)
        {
            sourceSize.Width += targetPos.X;
            if (sourceSize.Width <= 0)
                continue;

            sourcePos.X -= targetPos.X;
            targetPos.X = 0;
        }

        const core::dimension2d<u32>& renderTargetSize = getCurrentRenderTargetSize();

        if (targetPos.X + sourceSize.Width > (s32)renderTargetSize.Width)
        {
            sourceSize.Width -= (targetPos.X + sourceSize.Width) - renderTargetSize.Width;
            if (sourceSize.Width <= 0)
                continue;
        }

        if (targetPos.Y<0)
        {
            sourceSize.Height += targetPos.Y;
            if (sourceSize.Height <= 0)
                continue;

            sourcePos.Y -= targetPos.Y;
            targetPos.Y = 0;
        }

        if (targetPos.Y + sourceSize.Height > (s32)renderTargetSize.Height)
        {
            sourceSize.Height -= (targetPos.Y + sourceSize.Height) - renderTargetSize.Height;
            if (sourceSize.Height <= 0)
                continue;
        }

        // ok, we've clipped everything.
        // now draw it.

        core::rect<f32> tcoords;
        tcoords.UpperLeftCorner.X = (((f32)sourcePos.X)) / texture->getSize().Width ;
        tcoords.UpperLeftCorner.Y = (((f32)sourcePos.Y)) / texture->getSize().Height;
        tcoords.LowerRightCorner.X = tcoords.UpperLeftCorner.X + ((f32)(sourceSize.Width) / texture->getSize().Width);
        tcoords.LowerRightCorner.Y = tcoords.UpperLeftCorner.Y + ((f32)(sourceSize.Height) / texture->getSize().Height);

        const core::rect<s32> poss(targetPos, sourceSize);

        vtx.push_back(S3DVertex((f32)poss.UpperLeftCorner.X, (f32)poss.UpperLeftCorner.Y, 0.0f,
                0.0f, 0.0f, 0.0f, color,
                tcoords.UpperLeftCorner.X, tcoords.UpperLeftCorner.Y));
        vtx.push_back(S3DVertex((f32)poss.LowerRightCorner.X, (f32)poss.UpperLeftCorner.Y, 0.0f,
                0.0f, 0.0f, 0.0f, color,
                tcoords.LowerRightCorner.X, tcoords.UpperLeftCorner.Y));
        vtx.push_back(S3DVertex((f32)poss.LowerRightCorner.X, (f32)poss.LowerRightCorner.Y, 0.0f,
                0.0f, 0.0f, 0.0f, color,
                tcoords.LowerRightCorner.X, tcoords.LowerRightCorner.Y));
        vtx.push_back(S3DVertex((f32)poss.UpperLeftCorner.X, (f32)poss.LowerRightCorner.Y, 0.0f,
                0.0f, 0.0f, 0.0f, color,
                tcoords.UpperLeftCorner.X, tcoords.LowerRightCorner.Y));

        const u32 curPos = vtx.size()-4;
        indices.push_back(0+curPos);
        indices.push_back(1+curPos);
        indices.push_back(2+curPos);

        indices.push_back(0+curPos);
        indices.push_back(2+curPos);
        indices.push_back(3+curPos);
    }

    if (vtx.size())
    {
        if (clipRect)
            enableScissorTest(*clipRect);
        GEVulkan2dRenderer::addVerticesIndices(vtx.pointer(), vtx.size(),
            indices.pointer(), indices.size() / 3, texture);
        if (clipRect)
            disableScissorTest();
    }
}   // draw2DImageBatch

// ----------------------------------------------------------------------------
void GEVulkanDriver::setViewPort(const core::rect<s32>& area)
{
    core::rect<s32> vp = area;
    core::rect<s32> rendert(0,0, getCurrentRenderTargetSize().Width, getCurrentRenderTargetSize().Height);
    vp.clipAgainst(rendert);
    if (vp.getHeight() > 0 && vp.getWidth() > 0)
    {
        ViewPort = vp;
        if (m_irrlicht_device->getSceneManager() &&
            m_irrlicht_device->getSceneManager()->getActiveCamera())
        {
            GEVulkanCameraSceneNode* cam = static_cast<GEVulkanCameraSceneNode*>
                (m_irrlicht_device->getSceneManager()->getActiveCamera());
            cam->setViewPort(area);
        }
    }
}   // setViewPort

// ----------------------------------------------------------------------------
void GEVulkanDriver::getRotatedRect2D(VkRect2D* rect)
{
    // https://developer.android.com/games/optimize/vulkan-prerotation
    if (m_surface_capabilities.currentTransform == VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR)
    {
        VkRect2D ret =
        {
            (int)(m_swap_chain_extent.width - rect->extent.height - rect->offset.y),
            rect->offset.x,
            rect->extent.height,
            rect->extent.width
        };
        *rect = ret;
    }
    else if (m_surface_capabilities.currentTransform == VK_SURFACE_TRANSFORM_ROTATE_180_BIT_KHR)
    {
        VkRect2D ret =
        {
            (int)(m_swap_chain_extent.width - rect->extent.width - rect->offset.x),
            (int)(m_swap_chain_extent.height - rect->extent.height - rect->offset.y),
            rect->extent.width,
            rect->extent.height
        };
        *rect = ret;
    }
    else if (m_surface_capabilities.currentTransform == VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR)
    {
        VkRect2D ret =
        {
            rect->offset.y,
            (int)(m_swap_chain_extent.height - rect->extent.width - rect->offset.x),
            rect->extent.height,
            rect->extent.width
        };
        *rect = ret;
    }
}   // getRotatedRect2D

// ----------------------------------------------------------------------------
void GEVulkanDriver::getRotatedViewport(VkViewport* vp, bool handle_rtt)
{
    if (handle_rtt && m_rtt_texture && !m_rtt_texture->useSwapChainOutput())
        return;

    VkRect2D rect;
    rect.offset.x = vp->x;
    rect.offset.y = vp->y;
    rect.extent.width = vp->width;
    rect.extent.height = vp->height;
    getRotatedRect2D(&rect);
    vp->x = rect.offset.x;
    vp->y = rect.offset.y;
    vp->width = rect.extent.width;
    vp->height = rect.extent.height;
}   // getRotatedViewport

// ----------------------------------------------------------------------------
void GEVulkanDriver::initPreRotationMatrix()
{
    // The swapchain is recreated (not the driver), so the matrix of the previous
    // transform must not survive if the transform is now identity
    m_pre_rotation_matrix = core::matrix4(core::matrix4::EM4CONST_IDENTITY);
    const double pi = 3.14159265358979323846;
    if (m_surface_capabilities.currentTransform == VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR)
        m_pre_rotation_matrix.setRotationAxisRadians(90.0 * pi / 180., core::vector3df(0.0f, 0.0f, 1.0f));
    else if (m_surface_capabilities.currentTransform == VK_SURFACE_TRANSFORM_ROTATE_180_BIT_KHR)
        m_pre_rotation_matrix.setRotationAxisRadians(180.0 * pi / 180., core::vector3df(0.0f, 0.0f, 1.0f));
    else if (m_surface_capabilities.currentTransform == VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR)
        m_pre_rotation_matrix.setRotationAxisRadians(270.0 * pi / 180., core::vector3df(0.0f, 0.0f, 1.0f));
}   // initPreRotationMatrix

// ----------------------------------------------------------------------------
/** Pauses or resumes the rendering (destroys or creates the swap chain and
 *  the surface) according to the window and the pause requests, the caller
 *  holds m_window_mutex. When the window is gone, the resuming is retried at
 *  every frame until a new window is ready, so no focus or lifecycle event
 *  is needed for that (some of them are not sent in every case, like the
 *  focus when the screen is turned off and on again with a keyguard).
 *  \return True if rendering is possible. */
bool GEVulkanDriver::updateWindowState()
{
    const bool pause = !m_window_ready.load();
    if (pause && !m_rendering_paused)
    {
        destroySwapChainRelated(true/*handle_surface*/);
        m_rendering_paused = true;
    }
    else if (!pause && m_rendering_paused)
    {
        try
        {
            createSwapChainRelated(true/*handle_surface*/);
            m_rendering_paused = false;
        }
        catch (std::exception& e)
        {
            // Tried again in the next frame
            GE::logMessage(GLL_WARNING, "GEVulkanDriver: cannot resume "
                "rendering: %s", e.what());
            destroySwapChainRelated(true/*handle_surface*/);
        }
    }
    return !m_rendering_paused;
}   // updateWindowState

// ----------------------------------------------------------------------------
/** Called by the thread which owns the window (the UI thread of Android)
 *  when it is created or destroyed. When destroyed it returns only when the
 *  rendering thread no longer uses the swap chain and surface of the window,
 *  which it destroys in its next frame (the window must stay valid until
 *  this returns, the destruction itself may happen later). */
void GEVulkanDriver::setWindowReady(bool ready)
{
    std::unique_lock<std::timed_mutex> lock(m_window_mutex,
        std::chrono::seconds(2));
    // A rendering thread stuck that long would make Android kill the app
    // as not responding, mark it anyway
    if (!lock.owns_lock())
    {
        GE::logMessage(GLL_WARNING, "GEVulkanDriver: window state changed "
            "without waiting for the rendering thread");
    }
    m_window_ready.store(ready);
}   // setWindowReady

// ----------------------------------------------------------------------------
/** Tells the activity which driver to notify when the surface of the window
 *  is created or destroyed (on Android the UI thread owns the window, SDL
 *  doesn't tell a Vulkan application in time), NULL to stop. The activity
 *  has a static method setSurfaceListener(long) for it, other activities
 *  without one are ignored. */
void GEVulkanDriver::setSurfaceListener(GEVulkanDriver* listener)
{
#ifdef ANDROID
    JNIEnv* env = (JNIEnv*)SDL_AndroidGetJNIEnv();
    jobject activity = (jobject)SDL_AndroidGetActivity();
    if (env == NULL || activity == NULL)
        return;
    jclass clazz = env->GetObjectClass(activity);
    jmethodID method = env->GetStaticMethodID(clazz, "setSurfaceListener",
        "(J)V");
    if (method != NULL)
    {
        env->CallStaticVoidMethod(clazz, method,
            (jlong)reinterpret_cast<intptr_t>(listener));
    }
    if (env->ExceptionCheck())
        env->ExceptionClear();
    env->DeleteLocalRef(clazz);
    env->DeleteLocalRef(activity);
#endif
}   // setSurfaceListener

// ----------------------------------------------------------------------------
void GEVulkanDriver::destroySwapChainRelated(bool handle_surface)
{
    waitIdle();
    if (m_depth_texture)
    {
        m_depth_texture->drop();
        m_depth_texture = NULL;
    }
    if (m_rtt_texture)
    {
        m_rtt_texture->drop();
        m_rtt_texture = NULL;
    }
    delete m_final_chain;
    m_final_chain = NULL;
    for (VkFramebuffer& framebuffer : m_vk->swap_chain_framebuffers)
        vkDestroyFramebuffer(m_vk->device, framebuffer, NULL);
    m_vk->swap_chain_framebuffers.clear();
    if (m_vk->render_pass != VK_NULL_HANDLE)
        vkDestroyRenderPass(m_vk->device, m_vk->render_pass, NULL);
    m_vk->render_pass = VK_NULL_HANDLE;
    for (VkSemaphore& semaphore : m_vk->image_available_semaphores)
        vkDestroySemaphore(m_vk->device, semaphore, NULL);
    m_vk->image_available_semaphores.clear();
    for (VkSemaphore& semaphore : m_vk->render_finished_semaphores)
        vkDestroySemaphore(m_vk->device, semaphore, NULL);
    m_vk->render_finished_semaphores.clear();
    for (VkFence& fence : m_vk->in_flight_fences)
        vkDestroyFence(m_vk->device, fence, NULL);
    m_vk->in_flight_fences.clear();
    for (VkImageView& image_view : m_vk->swap_chain_image_views)
        vkDestroyImageView(m_vk->device, image_view, NULL);
    m_vk->swap_chain_image_views.clear();
    if (m_vk->swap_chain != VK_NULL_HANDLE)
        vkDestroySwapchainKHR(m_vk->device, m_vk->swap_chain, NULL);
    m_vk->swap_chain = VK_NULL_HANDLE;
    if (handle_surface)
    {
        if (m_vk->surface != VK_NULL_HANDLE)
            vkDestroySurfaceKHR(m_vk->instance, m_vk->surface, NULL);
        m_vk->surface = VK_NULL_HANDLE;
    }
}   // destroySwapChainRelated

// ----------------------------------------------------------------------------
void GEVulkanDriver::createSwapChainRelated(bool handle_surface)
{
    waitIdle();
    if (handle_surface)
    {
        if (SDL_Vulkan_CreateSurface(m_params.m_sdl_window, m_vk->instance, &m_vk->surface) == SDL_FALSE)
            throw std::runtime_error("SDL_Vulkan_CreateSurface failed");
    }
    updateSurfaceInformation(m_physical_device, &m_surface_capabilities,
        &m_surface_formats, &m_present_modes);
    createSwapChain();
    createSyncObjects();
    createRenderPass();
    createFramebuffers();
}   // createSwapChainRelated

// ----------------------------------------------------------------------------
void GEVulkanDriver::waitIdle(bool flush_command_loader)
{
    if (m_disable_wait_idle)
        return;
    // Host access to all VkQueue objects created from device must be externally synchronized
    for (std::mutex* m : m_graphics_queue_mutexes)
        m->lock();
    vkDeviceWaitIdle(m_vk->device);
    for (std::mutex* m : m_graphics_queue_mutexes)
        m->unlock();

    if (flush_command_loader)
        GEVulkanCommandLoader::waitIdle();
}   // waitIdle

// ----------------------------------------------------------------------------
GEVulkanMeshCache* GEVulkanDriver::getVulkanMeshCache() const
{
    return static_cast<GEVulkanMeshCache*>
        (m_irrlicht_device->getSceneManager()->getMeshCache());
}   // getVulkanMeshCache

// ----------------------------------------------------------------------------
void GEVulkanDriver::buildCommandBuffers()
{
    if (m_separate_rtt_texture)
    {
        GE::logMessage(GLL_WARNING,
            "setRenderTarget(NULL) is not called before endScene");
        setRenderTarget(NULL, false, false, video::SColor(0));
    }
    GEVulkanSceneManager* sm = static_cast<GEVulkanSceneManager*>(
        m_irrlicht_device->getSceneManager());
    // Draw calls of separate render targets are rendered first (in the order of
    // drawAll), then the ones of the default framebuffer (the last one)
    std::vector<GEVulkanTargetGroup*> render_groups;
    render_groups.reserve(sm->getFrameGroups().size());
    GEVulkanTargetGroup* default_group = NULL;
    for (GEVulkanTargetGroup* g : sm->getFrameGroups())
    {
        if (g->m_target == m_rtt_texture)
            default_group = g;
        else if (g->m_target && !g->m_observer.expired())
            render_groups.push_back(g);
        // Otherwise the target is deleted before endScene or it's not the
        // default one anymore, nothing to render
    }
    // The first rtt_group_count of render_groups are the separate targets
    const size_t rtt_group_count = render_groups.size();
    if (default_group)
        render_groups.push_back(default_group);

    VkCommandBufferBeginInfo begin_info = {};
    begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

    VkResult result = vkBeginCommandBuffer(getCurrentCommandBuffer(),
        &begin_info);
    if (result != VK_SUCCESS)
        return;

    GEVulkan2dRenderer::uploadTrisBuffers();
    bool has_indirect = false;
    for (GEVulkanTargetGroup* g : render_groups)
    {
        for (auto& p : g->m_dcs)
        {
            p.second->collectUBO(this, p.first);
            p.first->uploadDynamicData(this, has_indirect);
            GEVulkanShadowFBO* sfbo = p.first->getShadowFBO();
            if (sfbo)
                sfbo->uploadDynamicData(getCurrentCommandBuffer(), has_indirect);
        }
    }
    insertBufferBarrier(getCurrentCommandBuffer(), has_indirect);
    for (GEVulkanTargetGroup* g : render_groups)
    {
        for (auto& p : g->m_dcs)
        {
            // Culls the static scene of the view, outside any render pass
            if (p.first->hasStaticBatches())
                p.first->dispatchStaticBatches(getCurrentCommandBuffer(),
                    p.second);
            GEVulkanShadowFBO* sfbo = p.first->getShadowFBO();
            if (sfbo)
            {
                sfbo->dispatchStaticBatches(getCurrentCommandBuffer(),
                    p.second);
                sfbo->render(getCurrentCommandBuffer(), p.second);
            }
        }
    }
    // The TLAS of the ray traced reflection (the new BLAS and the dynamic
    // instances), it's outside any render pass
    if (m_rt_scene)
        m_rt_scene->buildTopLevel(getCurrentCommandBuffer());

    // Clear values and render pass info of the current m_rtt_texture
    auto fill_render_pass_info = [this](VkRenderPassBeginInfo& info,
        std::vector<VkClearValue>& clear_values, const video::SColor& color)
    {
        clear_values.resize(2);
        video::SColorf cf(color);
        clear_values[0].color =
        {
            cf.getRed(), cf.getGreen(), cf.getBlue(), cf.getAlpha()
        };
        clear_values[1].depthStencil = {0.0f, 0};
        if (m_rtt_texture)
        {
            unsigned count =
                m_rtt_texture->getZeroClearCountForPass(GVDFP_HDR);
            VkClearValue zero;
            zero.color = {0, 0, 0, 0};
            for (unsigned c = 0; c < count; c++)
                clear_values.push_back(zero);
            // The output attachment which is the last one in
            // GEVulkanDeferredFBO (render pass attachments are cleared too)
            if (m_rtt_texture->isDeferredFBO())
                clear_values.push_back(zero);
        }
        info = {};
        info.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        info.clearValueCount = (uint32_t)(clear_values.size());
        info.pClearValues = &clear_values[0];
        info.renderArea.offset = {0, 0};
        if (m_rtt_texture)
        {
            info.renderPass = m_rtt_texture->getRTTRenderPass();
            if (m_rtt_texture->useSwapChainOutput() &&
                m_rtt_texture->getRTTRenderPassCount() == 1)
            {
                info.framebuffer =
                    m_rtt_texture->getRTTFramebuffer(getCurrentImageIndex());
            }
            else
                info.framebuffer = m_rtt_texture->getRTTFramebuffer(0);
            info.renderArea.extent = { m_rtt_texture->getSize().Width,
                m_rtt_texture->getSize().Height };
        }
        else
        {
            info.renderPass = getRenderPass();
            info.framebuffer =
                getSwapChainFramebuffers()[getCurrentImageIndex()];
            info.renderArea.extent = getSwapChainExtent();
        }
    };

    if (rtt_group_count != 0)
    {
        // Frames in flight may still sample the targets (written below), so
        // wait for them, and wait for the targets (in fragment shader when
        // rendering the default framebuffer)
        VkMemoryBarrier barrier = {};
        barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        vkCmdPipelineBarrier(getCurrentCommandBuffer(),
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &barrier, 0, NULL, 0,
            NULL);
    }
    for (size_t group_id = 0; group_id < rtt_group_count; group_id++)
    {
        GEVulkanTargetGroup* g = render_groups[group_id];
        // Same state as when setRenderTarget was called before drawAll, which
        // is used by all the rendering code
        struct SeparateRTTScope
        {
            GEVulkanDriver* m_driver;
            GEVulkanFBOTexture* m_rtt;
            GEVulkanFBOTexture* m_prev;
            GEVulkanFBOTexture* m_separate;
            video::SColor m_clear_color;
            SeparateRTTScope(GEVulkanDriver* d, GEVulkanTargetGroup* g)
            {
                m_driver = d;
                m_rtt = d->m_rtt_texture;
                m_prev = d->m_prev_rtt_texture;
                m_separate = d->m_separate_rtt_texture;
                m_clear_color = d->m_rtt_clear_color;
                d->m_prev_rtt_texture = d->m_rtt_texture;
                d->m_rtt_texture = d->m_separate_rtt_texture = g->m_target;
                d->m_rtt_clear_color = g->m_clear_color;
            }
            ~SeparateRTTScope()
            {
                m_driver->m_rtt_texture = m_rtt;
                m_driver->m_prev_rtt_texture = m_prev;
                m_driver->m_separate_rtt_texture = m_separate;
                m_driver->m_rtt_clear_color = m_clear_color;
            }
        } scope(this, g);

        std::vector<VkClearValue> clear_values;
        VkRenderPassBeginInfo render_pass_info;
        fill_render_pass_info(render_pass_info, clear_values,
            m_rtt_clear_color);
        // GEVulkanDeferredFBOSplit::render() begins all render passes by
        // itself, the last one is left open for both deferred FBO classes
        if (!m_rtt_texture->isSplit())
        {
            vkCmdBeginRenderPass(getCurrentCommandBuffer(), &render_pass_info,
                VK_SUBPASS_CONTENTS_INLINE);
        }
        renderDrawCalls(g->m_dcs, getCurrentCommandBuffer());
        vkCmdEndRenderPass(getCurrentCommandBuffer());
        if (m_final_chain)
        {
            m_final_chain->render(getCurrentCommandBuffer(), g->m_target,
                g->m_dcs);
        }
    }
    if (rtt_group_count != 0)
    {
        VkMemoryBarrier barrier = {};
        barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
            VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(getCurrentCommandBuffer(),
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
            VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, NULL, 0,
            NULL);
    }

    std::vector<VkClearValue> clear_values;
    VkRenderPassBeginInfo render_pass_info;
    fill_render_pass_info(render_pass_info, clear_values, getClearColor());

    // GEVulkanDeferredFBOSplit::render() begins all render passes of its own,
    // the last one is left open the same way, so the rest is the same
    if (!m_rtt_texture || !m_rtt_texture->isSplit())
    {
        vkCmdBeginRenderPass(getCurrentCommandBuffer(), &render_pass_info,
            VK_SUBPASS_CONTENTS_INLINE);
    }

    static const std::vector<std::pair<GEVulkanDrawCall*, GEVulkanCamera*> >
        no_draw_calls;
    renderDrawCalls(default_group ? default_group->m_dcs : no_draw_calls,
        getCurrentCommandBuffer());

    if (m_rtt_texture && !m_rtt_texture->useSwapChainOutput())
    {
        vkCmdEndRenderPass(getCurrentCommandBuffer());
        // Depth of field and anti-aliasing of the final image, before the 2D
        // renderer samples it
        if (m_final_chain)
        {
            m_final_chain->render(getCurrentCommandBuffer(), m_rtt_texture,
                default_group ? default_group->m_dcs : no_draw_calls);
        }
        // No depth buffer in main framebuffer if RTT is used
        render_pass_info.clearValueCount = 1;
        // Around the images of the eyes (they don't cover the window)
        if (m_stereo_active.m_mode == GSM_SIDE_BY_SIDE)
            clear_values[0].color = { 0.0f, 0.0f, 0.0f, 1.0f };
        render_pass_info.renderPass = getRenderPass();
        render_pass_info.framebuffer =
            getSwapChainFramebuffers()[getCurrentImageIndex()];
        render_pass_info.renderArea.extent = getSwapChainExtent();
        vkCmdBeginRenderPass(getCurrentCommandBuffer(), &render_pass_info,
            VK_SUBPASS_CONTENTS_INLINE);
    }

    GEVulkan2dRenderer::render();

    vkCmdEndRenderPass(getCurrentCommandBuffer());
    // The swapchain image is complete (in the present layout)
    if (m_screenshot)
    {
        m_screenshot->record(getCurrentCommandBuffer(),
            m_vk->swap_chain_images[m_image_index], m_current_frame);
    }
    vkEndCommandBuffer(getCurrentCommandBuffer());
}   // buildCommandBuffers

// ----------------------------------------------------------------------------
void GEVulkanDriver::renderDrawCalls(
 const std::vector<std::pair<GEVulkanDrawCall*, GEVulkanCamera*> >& p,
                                                           VkCommandBuffer cmd)
{
    bool rebind_base_vertex = true;
    const bool bind_mesh_textures =
        GEVulkanFeatures::supportsBindMeshTexturesAtOnce();
    if (m_rtt_texture && m_rtt_texture->isDeferredFBO())
    {
        // Virtual dispatch: GEVulkanDeferredFBO::render() is the 3 subpasses
        // of one render pass (already begun by the caller), and
        // GEVulkanDeferredFBOSplit::render() begins a render pass per stage
        // by itself
        static_cast<GEVulkanDeferredFBO*>(m_rtt_texture)->render(cmd, p);
    }
    else
    {
        for (auto& q : p)
        {
            if (bind_mesh_textures)
                q.first->bindAllMaterials(cmd);
            else
                rebind_base_vertex = true;
            q.first->updateDataDescriptorSets(this, q.second);
            q.first->prepareViewport(this, q.second->getViewPort(), cmd);
            if (q.first->doDepthOnlyRenderingFirst())
            {
                q.first->renderPipeline(this, cmd, GVPT_DEPTH,
                    rebind_base_vertex);
            }
            q.first->renderPipeline(this, cmd, GVPT_SOLID, rebind_base_vertex);
            if (q.first->renderSkyBox(this, cmd))
            {
                if (bind_mesh_textures)
                    q.first->bindAllMaterials(cmd);
                else
                    rebind_base_vertex = true;
            }
            q.first->renderPipeline(this, cmd, GVPT_GHOST_DEPTH,
                rebind_base_vertex);
            q.first->renderPipeline(this, cmd, GVPT_TRANSPARENT,
                rebind_base_vertex);
            q.first->renderPipeline(this, cmd, GVPT_BUBBLE,
                rebind_base_vertex);
            PrimitivesDrawn += q.first->getPolyCount();
        }
    }
}   // renderDrawCalls

// ----------------------------------------------------------------------------
VkFormat GEVulkanDriver::findSupportedFormat(const std::vector<VkFormat>& candidates,
                                             VkImageTiling tiling,
                                             VkFormatFeatureFlags features)
{
    for (VkFormat format : candidates)
    {
        VkFormatProperties props;
        vkGetPhysicalDeviceFormatProperties(m_physical_device, format, &props);
        if (tiling == VK_IMAGE_TILING_LINEAR &&
            (props.linearTilingFeatures & features) == features)
            return format;
        else if (tiling == VK_IMAGE_TILING_OPTIMAL &&
            (props.optimalTilingFeatures & features) == features)
            return format;
    }
    throw std::runtime_error("failed to find supported format!");
}   // findSupportedFormat

// ----------------------------------------------------------------------------
ITexture* GEVulkanDriver::addRenderTargetTexture(const core::dimension2d<u32>& size,
    const io::path& name, const ECOLOR_FORMAT format,
    const bool useStencil)
{
    struct OffscreenRTTScope
    {
        OffscreenRTTScope()  { GEVulkanDeferredFBO::setCreatingOffscreenRTT(true); }
        ~OffscreenRTTScope() { GEVulkanDeferredFBO::setCreatingOffscreenRTT(false); }
    } scope;
    bool auto_deferred = getGEConfig()->m_pbr &&
        getGEConfig()->m_auto_deferred_type != GADT_DISABLED;
    GEVulkanFBOTexture* rtt = getGEConfig()->m_deferred_split != 0 ?
        new GEVulkanDeferredFBOSplit(this, size, false/*swapchain_output*/) :
        auto_deferred ?
        new GEVulkanDeferredFBO(this, size, false/*swapchain_output*/) :
        new GEVulkanFBOTexture(this, size);
    rtt->createRTT();
    // Anti-aliasing after the rendering of it, if there is a chain which can
    // (the depth of field is only for the main FBO)
    if (m_final_chain)
        m_final_chain->initTarget(rtt, false/*main_target*/);
    return rtt;
}   // addRenderTargetTexture

// ----------------------------------------------------------------------------
bool GEVulkanDriver::setRenderTarget(video::ITexture* texture,
                                     bool clearBackBuffer, bool clearZBuffer,
                                     SColor color)
{
    // Using a separate render target: setRenderTarget(texture), drawAll() (can
    // be called several times, one for each camera / viewport) and then
    // setRenderTarget(NULL) before endScene, the draw calls (made in drawAll)
    // are rendered to the target in endScene (see buildCommandBuffers), so the
    // target must not be deleted before it
    GEVulkanFBOTexture* new_rtt = dynamic_cast<GEVulkanFBOTexture*>(texture);
    if (m_separate_rtt_texture == new_rtt)
        return true;
    GEVulkanCameraSceneNode* cam = NULL;
    if (m_irrlicht_device->getSceneManager() &&
        m_irrlicht_device->getSceneManager()->getActiveCamera())
    {
        cam = static_cast<GEVulkanCameraSceneNode*>(
            m_irrlicht_device->getSceneManager()->getActiveCamera());
    }
    m_separate_rtt_texture = new_rtt;
    if (m_separate_rtt_texture)
    {
        m_rtt_clear_color = color;
        m_prev_rtt_texture = m_rtt_texture;
        m_rtt_texture = m_separate_rtt_texture;
        // Same as other drivers, the viewport is the whole target
        m_prev_viewport = ViewPort;
        ViewPort = core::rect<s32>(0, 0, m_rtt_texture->getSize().Width,
            m_rtt_texture->getSize().Height);
    }
    else
    {
        m_rtt_texture = m_prev_rtt_texture;
        m_prev_rtt_texture = NULL;
        ViewPort = m_prev_viewport;
    }
    if (cam)
        cam->setViewPort(ViewPort);
    return true;
}   // setRenderTarget

// ----------------------------------------------------------------------------
void GEVulkanDriver::updateDriver(bool scale_changed, bool pbr_changed,
                                  bool ibl_changed)
{
    waitIdle();
    setDisableWaitIdle(true);
    const unsigned prev_deferred_split = getGEConfig()->m_deferred_split;
    refreshDeferredSplit();
    // Different FBO class (and SPLIT in shaders) if changed
    const bool deferred_split_changed =
        prev_deferred_split != getGEConfig()->m_deferred_split;
    // A pass was enabled or disabled (the game decides it, see
    // GEFinalPassInfo::m_enabled): the scene is rendered to a FBO and has the
    // chain only if there is a pass, and the depth is kept for the passes
    // which need it
    std::vector<unsigned> final_pass_handles;
    for (const GEFinalPassInfo& info : getEnabledFinalPasses())
        final_pass_handles.push_back(info.m_handle);
    const bool final_pass_changed = final_pass_handles != m_final_pass_handles;
    const bool recreate_swapchain = scale_changed || pbr_changed ||
        deferred_split_changed || final_pass_changed;
    if (recreate_swapchain)
        destroySwapChainRelated(false/*handle_surface*/);
    bool reload_split_shader =
        (prev_deferred_split == 0 && getGEConfig()->m_deferred_split != 0) ||
        (prev_deferred_split != 0 && getGEConfig()->m_deferred_split == 0);
    if (pbr_changed || reload_split_shader)
        GEVulkanShaderManager::reloadShaders(pbr_changed, reload_split_shader);
    if (pbr_changed)
    {
        GEVulkanSampler sampler = m_mesh_texture_descriptor->getSamplerUse();
        // The texture slots are reset, the scene has to be built again
        clearRTScene();
        delete m_mesh_texture_descriptor;
        m_mesh_texture_descriptor = new GEVulkanTextureDescriptor(
            GEVulkanShaderManager::getSamplerSize(),
            GEVulkanShaderManager::getMeshTextureLayer(),
            GEVulkanFeatures::supportsBindMeshTexturesAtOnce(), 0,
            GEVulkanFeatures::needsRTMeshTextureMirror());
        m_mesh_texture_descriptor->setSamplerUse(sampler);
        GEVulkanMeshCache* mc = getVulkanMeshCache();
        if (!GEVulkanFeatures::supportsBaseVertexRendering())
        {
            for (unsigned i = 0; i < mc->getMeshCount(); i++)
            {
                scene::IAnimatedMesh* mesh = mc->getMeshByIndex(i);
                if (mesh->getMeshType() != scene::EAMT_SPM)
                    continue;
                for (unsigned j = 0; j < mesh->getMeshBufferCount(); j++)
                {
                    GESPMBuffer* mb = static_cast<GESPMBuffer*>(
                        mesh->getMeshBuffer(j));
                    mb->destroyVertexIndexBuffer();
                    mb->createVertexIndexBuffer();
                }
            }
        }
        else
            mc->meshCacheChanged();
        for (GEVulkanDynamicSPMBuffer* buffer : m_dynamic_spm_buffers)
            buffer->setDirtyOffset(0, irr::scene::EBT_VERTEX);
    }
    if (pbr_changed || ibl_changed)
        m_skybox_renderer->reset();
    if (recreate_swapchain)
    {
        // Created with the new settings when rendering resumes
        std::lock_guard<std::timed_mutex> lock(m_window_mutex);
        if (!m_rendering_paused)
            createSwapChainRelated(false/*handle_surface*/);
    }
    static_cast<GEVulkanSceneManager*>(
        m_irrlicht_device->getSceneManager())->resetDrawCalls();
    if (recreate_swapchain)
    {
        GEVulkan2dRenderer::destroy();
        GEVulkan2dRenderer::init(this);
    }
    setDisableWaitIdle(false);
}   // updateDriver

// ----------------------------------------------------------------------------
void GEVulkanDriver::reloadShaders()
{
    waitIdle();
    setDisableWaitIdle(true);
    if (getGEConfig()->m_deferred_split != 0)
        destroySwapChainRelated(false/*handle_surface*/);
    GEVulkanShaderManager::loadAllShaders();
    if (m_rt_scene && GEVulkanFeatures::supportsRayQuery())
    {
        delete m_rt_scene;
        m_rt_scene = new GEVulkanRTScene(this);
    }
    if (getGEConfig()->m_deferred_split != 0)
    {
        std::lock_guard<std::timed_mutex> lock(m_window_mutex);
        if (!m_rendering_paused)
            createSwapChainRelated(false/*handle_surface*/);
    }
    static_cast<GEVulkanSceneManager*>(
        m_irrlicht_device->getSceneManager())->resetDrawCalls();
    GEVulkan2dRenderer::destroy();
    GEVulkan2dRenderer::init(this);
    setDisableWaitIdle(false);
}   // reloadShaders

// ----------------------------------------------------------------------------
void GEVulkanDriver::createBillboardQuad()
{
    m_billboard_quad = new GESPM();
    GESPMBuffer* buffer = new GESPMBuffer();
    /* Vertices are:
    (-1, 1, 0) 2--1 (1, 1, 0)
               |\ |
               | \|
   (-1, -1, 0) 3--0 (1, -1, 0)
               */
    short one_hf = 15360;
    video::S3DVertexSkinnedMesh sp;
    sp.m_position = core::vector3df(1, -1, 0);
    sp.m_normal = MiniGLM::compressVector3(core::vector3df(0, 0, 1));
    sp.m_color = video::SColor((uint32_t)-1);
    sp.m_all_uvs[0] = 15360;
    sp.m_all_uvs[1] = 15360;
    buffer->getVerticesVector().push_back(sp);

    sp.m_position = core::vector3df(1, 1, 0);
    sp.m_all_uvs[0] = one_hf;
    sp.m_all_uvs[1] = 0;
    buffer->getVerticesVector().push_back(sp);

    sp.m_position = core::vector3df(-1, 1, 0);
    sp.m_all_uvs[0] = 0;
    sp.m_all_uvs[1] = 0;
    buffer->getVerticesVector().push_back(sp);

    sp.m_position = core::vector3df(-1, -1, 0);
    sp.m_all_uvs[0] = 0;
    sp.m_all_uvs[1] = one_hf;
    buffer->getVerticesVector().push_back(sp);

    buffer->getIndicesVector().push_back(2);
    buffer->getIndicesVector().push_back(1);
    buffer->getIndicesVector().push_back(0);
    buffer->getIndicesVector().push_back(2);
    buffer->getIndicesVector().push_back(0);
    buffer->getIndicesVector().push_back(3);
    buffer->recalculateBoundingBox();
    m_billboard_quad->addMeshBuffer(buffer);
    m_billboard_quad->finalize();

    std::stringstream oss;
    oss << (uint64_t)m_billboard_quad;
    getVulkanMeshCache()->addMesh(oss.str().c_str(), m_billboard_quad);
    m_billboard_quad->drop();
}   // createBillboardQuad

// ----------------------------------------------------------------------------
void GEVulkanDriver::insertBufferBarrier(VkCommandBuffer cmd,
                                         bool has_indirect)
{
    // https://github.com/google/filament/pull/3814
    // Need both vertex and fragment bit
    // The compute shader of light scattering reads the camera and light data
    VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    if (!GEVulkanDynamicBuffer::supportsHostTransfer())
    {
        VkMemoryBarrier barrier = {};
        barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT |
            VK_ACCESS_UNIFORM_READ_BIT;
        if (has_indirect)
        {
            barrier.dstAccessMask |= VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
            dst_stage |= VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT;
        }

        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, dst_stage, 0,
            1, &barrier, 0, NULL, 0, NULL);
    }
}   // insertBufferBarrier

// ----------------------------------------------------------------------------
void GEVulkanDriver::clearRTScene()
{
    if (m_rt_scene)
        m_rt_scene->clear();
}   // clearRTScene

}

namespace irr
{
namespace video
{
    IVideoDriver* createVulkanDriver(const SIrrlichtCreationParameters& params,
                                     io::IFileSystem* io, SDL_Window* window,
                                     IrrlichtDevice* device)
    {
        return new GE::GEVulkanDriver(params, io, window, device);
    }   // createVulkanDriver
}
}

#ifdef ANDROID
// The native methods of the activity which the UI thread calls when the
// surface of the window is created or destroyed, with the listener given to
// it in GEVulkanDriver::setSurfaceListener (the activity holds a lock around
// these calls and setSurfaceListener, so the driver is always alive here)
extern "C" JNIEXPORT void JNICALL surfaceCreatedJNI(JNIEnv* env, jclass cls,
                                                    jlong listener)
{
    reinterpret_cast<GE::GEVulkanDriver*>(listener)->setWindowReady(true);
}   // surfaceCreatedJNI

// ----------------------------------------------------------------------------
extern "C" JNIEXPORT void JNICALL surfaceDestroyedJNI(JNIEnv* env, jclass cls,
                                                      jlong listener)
{
    reinterpret_cast<GE::GEVulkanDriver*>(listener)->setWindowReady(false);
}   // surfaceDestroyedJNI

#endif

#endif
