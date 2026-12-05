#ifndef HEADER_GE_VULKAN_2D_RENDERER_HPP
#define HEADER_GE_VULKAN_2D_RENDERER_HPP

#include "vulkan_wrapper.h"

#include "ITexture.h"
#include "S3DVertex.h"
#include "SColor.h"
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
void createGraphicsPipeline(bool additive, VkPipeline* pipeline);
// ----------------------------------------------------------------------------
void createTrisBuffers();
// ----------------------------------------------------------------------------
void uploadTrisBuffers();
// ----------------------------------------------------------------------------
void render();
// ----------------------------------------------------------------------------
void clear();
// ----------------------------------------------------------------------------
void addVerticesIndices(irr::video::S3DVertex* vertices,
                        unsigned vertices_count, uint16_t* indices,
                        unsigned indices_count,
                        const irr::video::ITexture* t);
// ----------------------------------------------------------------------------
/** An image of the stereo output in the window (in pixels, from the upper left
 *  corner), the composition images have to be added before everything else,
 *  and ended with endComposition(). They are drawn once, in the whole window,
 *  the rest is drawn once for every eye in the side by side mode.
 *  \param additive Add the image to what is there instead of replacing it. */
void addCompositionImage(const irr::video::ITexture* t,
                         const irr::core::recti& dest,
                         const irr::core::recti& source,
                         irr::video::SColor color, bool additive,
                         const irr::core::recti& clip);
// ----------------------------------------------------------------------------
void endComposition();
// ----------------------------------------------------------------------------
void updateTextureDescriptor();
};   // GEVulkanRenderer

}

#endif
