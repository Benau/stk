#include "ge_vulkan_stereo_composer.hpp"

#include "ge_main.hpp"
#include "ge_vulkan_driver.hpp"
#include "ge_vulkan_fbo_texture.hpp"
#include "ge_vulkan_shader_manager.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>

#include "matrix4.h"
#include "rect.h"

namespace GE
{
using namespace irr;
// ----------------------------------------------------------------------------
GEVulkanStereoComposer::GEVulkanStereoComposer(GEVulkanDriver* vk)
{
    m_vk = vk;
    m_descriptor_set_layout = VK_NULL_HANDLE;
    m_descriptor_pool = VK_NULL_HANDLE;
    m_pipeline_layout = VK_NULL_HANDLE;
    m_pipeline = VK_NULL_HANDLE;
    try
    {
        createDescriptors();
        createPipeline();
    }
    catch (std::exception&)
    {
        // The destructor is not called if the constructor throws
        destroy();
        throw;
    }
}   // GEVulkanStereoComposer

// ----------------------------------------------------------------------------
GEVulkanStereoComposer::~GEVulkanStereoComposer()
{
    destroy();
}   // ~GEVulkanStereoComposer

// ----------------------------------------------------------------------------
void GEVulkanStereoComposer::destroy()
{
    VkDevice device = m_vk->getDevice();
    if (m_pipeline != VK_NULL_HANDLE)
        vkDestroyPipeline(device, m_pipeline, NULL);
    if (m_pipeline_layout != VK_NULL_HANDLE)
        vkDestroyPipelineLayout(device, m_pipeline_layout, NULL);
    // Frees its sets too
    if (m_descriptor_pool != VK_NULL_HANDLE)
        vkDestroyDescriptorPool(device, m_descriptor_pool, NULL);
    if (m_descriptor_set_layout != VK_NULL_HANDLE)
        vkDestroyDescriptorSetLayout(device, m_descriptor_set_layout, NULL);
    m_pipeline = VK_NULL_HANDLE;
    m_pipeline_layout = VK_NULL_HANDLE;
    m_descriptor_pool = VK_NULL_HANDLE;
    m_descriptor_set_layout = VK_NULL_HANDLE;
}   // destroy

// ----------------------------------------------------------------------------
void GEVulkanStereoComposer::createDescriptors()
{
    VkDevice device = m_vk->getDevice();
    const unsigned frames = GEVulkanDriver::getMaxFrameInFlight();

    VkDescriptorSetLayoutBinding binding = {};
    binding.binding = 0;
    binding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    binding.descriptorCount = 1;
    binding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    VkDescriptorSetLayoutCreateInfo layout_info = {};
    layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layout_info.bindingCount = 1;
    layout_info.pBindings = &binding;
    if (vkCreateDescriptorSetLayout(device, &layout_info, NULL,
        &m_descriptor_set_layout) != VK_SUCCESS)
    {
        throw std::runtime_error("vkCreateDescriptorSetLayout failed for "
            "GEVulkanStereoComposer");
    }

    VkDescriptorPoolSize size = {};
    size.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    size.descriptorCount = frames;
    VkDescriptorPoolCreateInfo pool_info = {};
    pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool_info.poolSizeCount = 1;
    pool_info.pPoolSizes = &size;
    pool_info.maxSets = frames;
    if (vkCreateDescriptorPool(device, &pool_info, NULL,
        &m_descriptor_pool) != VK_SUCCESS)
    {
        throw std::runtime_error("vkCreateDescriptorPool failed for "
            "GEVulkanStereoComposer");
    }

    std::vector<VkDescriptorSetLayout> layouts(frames, m_descriptor_set_layout);
    VkDescriptorSetAllocateInfo alloc_info = {};
    alloc_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    alloc_info.descriptorPool = m_descriptor_pool;
    alloc_info.descriptorSetCount = frames;
    alloc_info.pSetLayouts = layouts.data();
    m_descriptor_sets.resize(frames, VK_NULL_HANDLE);
    if (vkAllocateDescriptorSets(device, &alloc_info,
        m_descriptor_sets.data()) != VK_SUCCESS)
    {
        throw std::runtime_error("vkAllocateDescriptorSets failed for "
            "GEVulkanStereoComposer");
    }
    m_written_views.assign(frames, VK_NULL_HANDLE);
}   // createDescriptors

// ----------------------------------------------------------------------------
void GEVulkanStereoComposer::createPipeline()
{
    VkDevice device = m_vk->getDevice();

    // The pre-rotation for the vertex shader, the rest is for the fragment
    // shader (see stereo_compose.vert and stereo_compose.frag)
    std::array<VkPushConstantRange, 2> ranges = {};
    ranges[0].stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
    ranges[0].offset = 0;
    ranges[0].size = 4 * sizeof(float);
    ranges[1].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    ranges[1].offset = 4 * sizeof(float);
    ranges[1].size = 8 * sizeof(float) + sizeof(int32_t);

    VkPipelineLayoutCreateInfo layout_info = {};
    layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layout_info.setLayoutCount = 1;
    layout_info.pSetLayouts = &m_descriptor_set_layout;
    layout_info.pushConstantRangeCount = (uint32_t)ranges.size();
    layout_info.pPushConstantRanges = ranges.data();
    if (vkCreatePipelineLayout(device, &layout_info, NULL,
        &m_pipeline_layout) != VK_SUCCESS)
        throw std::runtime_error("vkCreatePipelineLayout failed for "
            "GEVulkanStereoComposer");

    std::array<VkPipelineShaderStageCreateInfo, 2> stages = {};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = GEVulkanShaderManager::getShader("stereo_compose.vert");
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = GEVulkanShaderManager::getShader("stereo_compose.frag");
    stages[1].pName = "main";

    // The quad is made by the vertex shader
    VkPipelineVertexInputStateCreateInfo vertex_input = {};
    vertex_input.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;

    VkPipelineInputAssemblyStateCreateInfo input_assembly = {};
    input_assembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    input_assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;

    // Both are dynamic
    VkViewport viewport = {};
    viewport.width = (float)m_vk->getSwapChainExtent().width;
    viewport.height = (float)m_vk->getSwapChainExtent().height;
    viewport.maxDepth = 1.0f;
    VkRect2D scissor = {};
    scissor.extent = m_vk->getSwapChainExtent();
    VkPipelineViewportStateCreateInfo viewport_state = {};
    viewport_state.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    viewport_state.viewportCount = 1;
    viewport_state.pViewports = &viewport;
    viewport_state.scissorCount = 1;
    viewport_state.pScissors = &scissor;

    VkPipelineRasterizationStateCreateInfo rasterizer = {};
    rasterizer.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rasterizer.polygonMode = VK_POLYGON_MODE_FILL;
    rasterizer.lineWidth = 1.0f;
    rasterizer.cullMode = VK_CULL_MODE_NONE;
    rasterizer.frontFace = VK_FRONT_FACE_CLOCKWISE;

    VkPipelineMultisampleStateCreateInfo multisampling = {};
    multisampling.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    multisampling.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo depth_stencil = {};
    depth_stencil.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;

    // The image replaces what is there, no blending
    VkPipelineColorBlendAttachmentState blend_attachment = {};
    blend_attachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT |
        VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT |
        VK_COLOR_COMPONENT_A_BIT;
    blend_attachment.blendEnable = VK_FALSE;
    VkPipelineColorBlendStateCreateInfo color_blending = {};
    color_blending.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    color_blending.attachmentCount = 1;
    color_blending.pAttachments = &blend_attachment;

    std::array<VkDynamicState, 2> dynamic_states =
    {
        VK_DYNAMIC_STATE_SCISSOR,
        VK_DYNAMIC_STATE_VIEWPORT
    };
    VkPipelineDynamicStateCreateInfo dynamic_state = {};
    dynamic_state.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dynamic_state.dynamicStateCount = (uint32_t)dynamic_states.size();
    dynamic_state.pDynamicStates = dynamic_states.data();

    VkGraphicsPipelineCreateInfo pipeline_info = {};
    pipeline_info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    pipeline_info.stageCount = (uint32_t)stages.size();
    pipeline_info.pStages = stages.data();
    pipeline_info.pVertexInputState = &vertex_input;
    pipeline_info.pInputAssemblyState = &input_assembly;
    pipeline_info.pViewportState = &viewport_state;
    pipeline_info.pRasterizationState = &rasterizer;
    pipeline_info.pMultisampleState = &multisampling;
    pipeline_info.pDepthStencilState = &depth_stencil;
    pipeline_info.pColorBlendState = &color_blending;
    pipeline_info.pDynamicState = &dynamic_state;
    pipeline_info.layout = m_pipeline_layout;
    // The stereo output never renders the scene to the swapchain image, so
    // this is always the render pass of the 2D renderer too (the first
    // subpass)
    pipeline_info.renderPass = m_vk->getRenderPass();
    pipeline_info.subpass = 0;
    pipeline_info.basePipelineHandle = VK_NULL_HANDLE;
    if (vkCreateGraphicsPipelines(device, m_vk->getPipelineCache(), 1,
        &pipeline_info, NULL, &m_pipeline) != VK_SUCCESS)
    {
        m_pipeline = VK_NULL_HANDLE;
        throw std::runtime_error("vkCreateGraphicsPipelines failed for "
            "GEVulkanStereoComposer");
    }
}   // createPipeline

// ----------------------------------------------------------------------------
/** Draws one image in a rectangle of the window (in pixels, before the
 *  pre-rotation of the surface). */
void GEVulkanStereoComposer::draw(VkCommandBuffer cmd, int x0, int y0, int x1,
                                  int y1, const float* rect_left,
                                  const float* rect_right, int mode)
{
    if (x1 <= x0 || y1 <= y0)
        return;
    VkViewport vp = {};
    vp.x = (float)x0;
    vp.y = (float)y0;
    vp.width = (float)(x1 - x0);
    vp.height = (float)(y1 - y0);
    vp.minDepth = 0.0f;
    vp.maxDepth = 1.0f;
    m_vk->getRotatedViewport(&vp, false/*handle_rtt*/);
    vkCmdSetViewport(cmd, 0, 1, &vp);

    // The image is not clipped by the window, only the scissor is
    const core::dimension2du& window = m_vk->getLogicalWindowSize();
    const int sx0 = std::max(x0, 0);
    const int sy0 = std::max(y0, 0);
    const int sx1 = std::min(x1, (int)window.Width);
    const int sy1 = std::min(y1, (int)window.Height);
    if (sx1 <= sx0 || sy1 <= sy0)
        return;
    VkRect2D scissor;
    scissor.offset.x = sx0;
    scissor.offset.y = sy0;
    scissor.extent.width = (uint32_t)(sx1 - sx0);
    scissor.extent.height = (uint32_t)(sy1 - sy0);
    m_vk->getRotatedRect2D(&scissor);
    vkCmdSetScissor(cmd, 0, 1, &scissor);

    struct FragmentConstants
    {
        float m_rect_left[4];
        float m_rect_right[4];
        int32_t m_mode;
    } constants;
    std::copy(rect_left, rect_left + 4, constants.m_rect_left);
    std::copy(rect_right, rect_right + 4, constants.m_rect_right);
    constants.m_mode = mode;
    vkCmdPushConstants(cmd, m_pipeline_layout, VK_SHADER_STAGE_FRAGMENT_BIT,
        4 * sizeof(float), sizeof(constants), &constants);
    vkCmdDraw(cmd, 4, 1, 0, 0);
}   // draw

// ----------------------------------------------------------------------------
void GEVulkanStereoComposer::render(VkCommandBuffer cmd,
                                    GEVulkanFBOTexture* source)
{
    const GEStereoConfig& config = m_vk->getStereoConfig();
    if (config.m_mode == GSM_OFF || !source)
        return;
    const core::dimension2du target = m_vk->getStereoTargetSize();
    const core::dimension2du& window = m_vk->getLogicalWindowSize();
    if (target.Width == 0 || target.Height == 0 || window.Width == 0 ||
        window.Height == 0)
        return;

    // The view can be the result of the final chain, which is not always the
    // same image, so the set of this frame is written when it's not the one
    // it has
    const unsigned frame = m_vk->getCurrentFrame();
    VkImageView view = source->getImageView();
    if (view == VK_NULL_HANDLE)
        return;
    if (m_written_views[frame] != view)
    {
        VkDescriptorImageInfo image_info = {};
        image_info.sampler = m_vk->getSampler(GVS_2D_RENDER);
        image_info.imageView = view;
        image_info.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        VkWriteDescriptorSet write = {};
        write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write.dstSet = m_descriptor_sets[frame];
        write.dstBinding = 0;
        write.descriptorCount = 1;
        write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        write.pImageInfo = &image_info;
        vkUpdateDescriptorSets(m_vk->getDevice(), 1, &write, 0, NULL);
        m_written_views[frame] = view;
    }

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
        m_pipeline_layout, 0, 1, &m_descriptor_sets[frame], 0, NULL);
    // The pre-rotation of the surface (the 2D renderer rotates its vertices
    // with the same matrix)
    const irr::f32* m = m_vk->getPreRotationMatrix().pointer();
    const float rotation[4] = { m[0], m[1], m[4], m[5] };
    vkCmdPushConstants(cmd, m_pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT, 0,
        sizeof(rotation), rotation);

    // The place of a view in the render target without the render scale, in
    // texture coordinates
    auto to_uv = [&](const core::rect<s32>& r, float* uv)
    {
        uv[0] = (float)r.UpperLeftCorner.X / (float)target.Width;
        uv[1] = (float)r.UpperLeftCorner.Y / (float)target.Height;
        uv[2] = (float)r.LowerRightCorner.X / (float)target.Width;
        uv[3] = (float)r.LowerRightCorner.Y / (float)target.Height;
    };
    float left[4], right[4];
    to_uv(m_vk->getStereoEyeRect(0), left);
    to_uv(m_vk->getStereoEyeRect(1), right);

    if (config.m_mode == GSM_ANAGLYPH)
    {
        // The eyes are the whole window, the channels of both are mixed
        draw(cmd, 0, 0, (int)window.Width, (int)window.Height, left, right,
            config.m_green_magenta ? 2 : 1);
    }
    else
    {
        // Every eye is a rectangle of the window
        for (int eye = 0; eye < 2; eye++)
        {
            const core::rect<s32>& dest = config.m_eye_rects[eye];
            draw(cmd, dest.UpperLeftCorner.X, dest.UpperLeftCorner.Y,
                dest.LowerRightCorner.X, dest.LowerRightCorner.Y,
                eye == 0 ? left : right, right, 0);
        }
    }
}   // render

}
