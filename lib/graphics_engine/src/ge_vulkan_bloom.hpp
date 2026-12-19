#ifndef HEADER_GE_VULKAN_BLOOM_HPP
#define HEADER_GE_VULKAN_BLOOM_HPP

#include "ge_vulkan_post_processing.hpp"

namespace GE
{

// The areas (x0, y0, x1, y1, x1 and y1 are exclusive, all zero if there is
// nothing) which tonemap pass (deferred_convert_color.frag) of a viewport
// needs, it's pushed to it as it is
struct GEVulkanBloomRects
{
    // In the pixels of the FBO
    int32_t m_viewport[4];
    // Of getImageView() (the first level, half size)
    int32_t m_blur[4];
    // Of getWideImageView() (the widest of the blur which is always the same
    // level, eighth size)
    int32_t m_wide[4];
};

// Bloom of the finished hdr color, owned by GEVulkanDeferredFBOSplit (there is
// only one for all the viewports of it, so splitscreen shares the images and
// the pipeline). Unlike the glow outline and light scattering it needs the
// final hdr color (lit geometry, sky, fog, glow and scattering all together),
// so it runs between the lighting and the tonemap pass, all compute shaders so
// it doesn't need any graphics pipeline or render pass of its own. The
// bandwidth of memory is what it's made for (see "Bandwidth-Efficient
// Rendering", ARM, SIGGRAPH 2015):
//
// The levels of every viewport are the pixels which are entirely inside of the
// rect of it (see GEVulkanPostProcessing::innerHalfRect), so no pixel is shared
// by two viewports: the dispatches of all viewports of a level run together,
// with one barrier between levels, not between viewports, and no sample ever
// reads outside of the rect of its viewport.
class GEVulkanBloom : public GEVulkanPostProcessing
{
public:
    // The first level is half the size of the FBO, every one is half of the
    // previous one
    static const unsigned MAX_LEVELS = 8;
    static const unsigned WIDE_LEVEL = 2;
private:
    std::array<GEVulkanAttachmentTexture*, MAX_LEVELS> m_levels;

    VkDescriptorSetLayout m_layout;

    VkDescriptorPool m_pool;

    // 0: hdr -> [0], [1, MAX_LEVELS - 1]: [i - 1] -> [i] (downscale),
    // [MAX_LEVELS, 2 * MAX_LEVELS - 2]: [i - MAX_LEVELS + 1] ->
    // [i - MAX_LEVELS] (upscale, it blends with what's in it)
    std::array<VkDescriptorSet, 2 * MAX_LEVELS - 1> m_sets;

    BlurPipelines m_blur_pipelines;

    // The viewports which have valid bloom of this frame, and the area of the
    // first level which it's in (x0, y0, x1, y1)
    std::vector<std::pair<const GEVulkanDrawCall*, GEVulkanBloomRects> >
        m_active;
    // ------------------------------------------------------------------------
    void destroy();
    // ------------------------------------------------------------------------
    void createDescriptors(GEVulkanAttachmentTexture* hdr);
public:
    // ------------------------------------------------------------------------
    // The hdr is the one of the lighting pass, which is in shader read only
    // layout after it
    GEVulkanBloom(GEVulkanDriver* vk,
                  const irr::core::dimension2d<irr::u32>& size,
                  GEVulkanAttachmentTexture* hdr);
    // ------------------------------------------------------------------------
    ~GEVulkanBloom();
    // ------------------------------------------------------------------------
    // Renders the bloom of the draw calls which are going to be tonemapped,
    // after the lighting render pass and before the tonemap one (must be
    // outside of render pass). Returns false if none of them has any, nothing
    // is done then
    virtual bool render(VkCommandBuffer cmd,
                        const std::vector<std::pair<GEVulkanDrawCall*,
                        GEVulkanCamera*> >& p);
    // ------------------------------------------------------------------------
    // Sampled by the tonemap pass in general layout
    VkImageView getImageView() const;
    // ------------------------------------------------------------------------
    // Same, the level of WIDE_LEVEL
    VkImageView getWideImageView() const;
    // ------------------------------------------------------------------------
    // The areas of the draw call which was rendered by the last render(), and
    // false if it has nothing, so the data of it is stale
    bool getRects(const GEVulkanDrawCall* dc, GEVulkanBloomRects* out) const;
};   // GEVulkanBloom

}

#endif
