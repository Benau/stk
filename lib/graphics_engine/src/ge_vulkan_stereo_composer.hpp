#ifndef HEADER_GE_VULKAN_STEREO_COMPOSER_HPP
#define HEADER_GE_VULKAN_STEREO_COMPOSER_HPP

#include "vulkan_wrapper.h"

#include <vector>

namespace GE
{
class GEVulkanDriver;
class GEVulkanFBOTexture;

/** Composes the views of the eyes of the stereo output (anaglyph 3D, side by
 *  side) from the main render target to the swapchain image. It's recorded in
 *  the render pass of the swapchain before the 2D renderer, which draws the
 *  gui over it, so the 2D renderer knows nothing about the stereo output
 *  except for the viewports where it draws the gui. */
class GEVulkanStereoComposer
{
private:
    GEVulkanDriver* m_vk;

    VkDescriptorSetLayout m_descriptor_set_layout;

    VkDescriptorPool m_descriptor_pool;

    // One per frame in flight, the view of the render target can change
    // (the result of the final chain), so it's written when it's used
    std::vector<VkDescriptorSet> m_descriptor_sets;

    std::vector<VkImageView> m_written_views;

    VkPipelineLayout m_pipeline_layout;

    VkPipeline m_pipeline;
    // ------------------------------------------------------------------------
    void destroy();
    // ------------------------------------------------------------------------
    void createDescriptors();
    // ------------------------------------------------------------------------
    void createPipeline();
    // ------------------------------------------------------------------------
    void draw(VkCommandBuffer cmd, int x0, int y0, int x1, int y1,
              const float* rect_left, const float* rect_right, int mode);

public:
    // ------------------------------------------------------------------------
    GEVulkanStereoComposer(GEVulkanDriver* vk);
    // ------------------------------------------------------------------------
    ~GEVulkanStereoComposer();
    // ------------------------------------------------------------------------
    /** Draws the views of the eyes of the render target to the swapchain
     *  image, the render pass of the swapchain has to be active. */
    void render(VkCommandBuffer cmd, GEVulkanFBOTexture* source);
};   // GEVulkanStereoComposer

}

#endif
