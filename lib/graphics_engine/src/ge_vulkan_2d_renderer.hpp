#ifndef HEADER_GE_VULKAN_2D_RENDERER_HPP
#define HEADER_GE_VULKAN_2D_RENDERER_HPP

#include "vulkan_wrapper.h"

#include "ITexture.h"
#include "S3DVertex.h"
#include "rect.h"

namespace GE
{
class GEVulkanDriver;
namespace GEVulkan2dRenderer
{
// ----------------------------------------------------------------------------
void init(GEVulkanDriver*);
// ----------------------------------------------------------------------------
void destroy();
// ----------------------------------------------------------------------------
void createPipelineLayout();
// ----------------------------------------------------------------------------
void createGraphicsPipeline();
// ----------------------------------------------------------------------------
void createTrisBuffers();
// ----------------------------------------------------------------------------
void uploadTrisBuffers();
// ----------------------------------------------------------------------------
/** Draws the queue in the viewport of the screen of the game. */
void render();
// ----------------------------------------------------------------------------
/** Draws the queue in a viewport (the rectangle of the window), eye_rect is
 *  not NULL if it's where the screen of the game is drawn in the window (one
 *  eye of the side by side stereo output), so the clip rectangles are moved
 *  and scaled to it. The queue is kept (call clear() after the last view). */
void render(VkViewport viewport, const irr::core::recti* eye_rect);
// ----------------------------------------------------------------------------
void clear();
// ----------------------------------------------------------------------------
void addVerticesIndices(irr::video::S3DVertex* vertices,
                        unsigned vertices_count, uint16_t* indices,
                        unsigned indices_count,
                        const irr::video::ITexture* t);
// ----------------------------------------------------------------------------
void updateTextureDescriptor();
};   // GEVulkanRenderer

}

#endif
