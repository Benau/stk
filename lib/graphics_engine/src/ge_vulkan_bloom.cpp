#include "ge_vulkan_bloom.hpp"

#include "ge_vulkan_attachment_texture.hpp"
#include "ge_vulkan_camera_scene_node.hpp"
#include "ge_vulkan_draw_call.hpp"
#include "ge_vulkan_driver.hpp"
#include "ge_vulkan_features.hpp"

#include <algorithm>
#include <cmath>

namespace GE
{
namespace
{
// ----------------------------------------------------------------------------
float bloomBlend(unsigned mip, unsigned levels)
{
    const float intensity = 0.15f;
    const float boost = 0.7f;
    const float curvature = 0.95f;
    const float frequency = float(mip) / float(levels - 1);
    const float response = 1.0f - std::pow(1.0f - frequency, 1.0f / (1.0f - curvature));
    return intensity + (1.0f - intensity) * boost * response;
}
}   // anonymous namespace

// ----------------------------------------------------------------------------
GEVulkanBloom::GEVulkanBloom(GEVulkanDriver* vk,
                             const irr::core::dimension2d<irr::u32>& size,
                             GEVulkanAttachmentTexture* hdr)
             : GEVulkanPostProcessing(vk, size), m_layout(VK_NULL_HANDLE),
               m_pool(VK_NULL_HANDLE)
{
    m_sets.fill(VK_NULL_HANDLE);
    m_levels.fill(NULL);
    try
    {
        // Same as the light scattering: no alpha is needed and the values are
        // never negative
        VkFormat format = VK_FORMAT_R16G16B16A16_SFLOAT;
        if (GEVulkanFeatures::supportsShaderStorageImageExtendedFormats())
            format = VK_FORMAT_B10G11R11_UFLOAT_PACK32;
        const VkImageUsageFlags usage =
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        irr::core::dimension2d<irr::u32> level_size = size;
        for (GEVulkanAttachmentTexture*& t : m_levels)
        {
            level_size = halfSize(level_size);
            t = new GEVulkanAttachmentTexture(vk, level_size, format, usage,
                VK_IMAGE_ASPECT_COLOR_BIT);
        }

        // The images stay in general layout forever
        initializeGeneralImages(m_levels.data(), m_levels.size());
        createDescriptors(hdr);
        createBlurPipelines("blur_hdr_add.comp", m_layout,
            blurModeBit(BM_BLOOM_PREFILTER) | blurModeBit(BM_BLOOM_DOWN) |
            blurModeBit(BM_UP_ADD),
            &m_blur_pipelines);
    }
    catch (...)
    {
        destroy();
        throw;
    }
}   // GEVulkanBloom

// ----------------------------------------------------------------------------
GEVulkanBloom::~GEVulkanBloom()
{
    destroy();
}   // ~GEVulkanBloom

// ----------------------------------------------------------------------------
void GEVulkanBloom::destroy()
{
    VkDevice device = m_vk->getDevice();
    destroyBlurPipelines(&m_blur_pipelines);
    // Descriptor sets are freed with their pool
    if (m_pool != VK_NULL_HANDLE)
        vkDestroyDescriptorPool(device, m_pool, NULL);
    if (m_layout != VK_NULL_HANDLE)
        vkDestroyDescriptorSetLayout(device, m_layout, NULL);
    for (GEVulkanAttachmentTexture* t : m_levels)
        delete t;
}   // destroy

// ----------------------------------------------------------------------------
VkImageView GEVulkanBloom::getImageView() const
{
    return (VkImageView)m_levels[0]->getTextureHandler();
}   // getImageView

// ----------------------------------------------------------------------------
VkImageView GEVulkanBloom::getWideImageView() const
{
    return (VkImageView)m_levels[WIDE_LEVEL]->getTextureHandler();
}   // getWideImageView

// ----------------------------------------------------------------------------
bool GEVulkanBloom::getRects(const GEVulkanDrawCall* dc,
                             GEVulkanBloomRects* out) const
{
    for (auto& p : m_active)
    {
        if (p.first == dc)
        {
            *out = p.second;
            return true;
        }
    }
    return false;
}   // getRects

// ----------------------------------------------------------------------------
void GEVulkanBloom::createDescriptors(GEVulkanAttachmentTexture* hdr)
{
    createImageDescriptorSetLayout(&m_layout, true);
    createImageDescriptorPool(m_sets.size(), &m_pool, true);
    allocateImageDescriptorSets(m_pool, m_layout, m_sets.size(), m_sets.data());
    // Linear for the filters of the blur
    VkSampler sampler = m_vk->getSampler(GVS_SKYBOX);
    // The finished hdr color, and then the level to the first one
    writeImageDescriptorSet(m_sets[0], (VkImageView)hdr->getTextureHandler(),
        sampler, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        (VkImageView)m_levels[0]->getTextureHandler(),
        VK_IMAGE_LAYOUT_GENERAL, true);
    for (unsigned i = 1; i < MAX_LEVELS; i++)
    {
        // Downscale
        writeImageDescriptorSet(m_sets[i],
            (VkImageView)m_levels[i - 1]->getTextureHandler(), sampler,
            VK_IMAGE_LAYOUT_GENERAL,
            (VkImageView)m_levels[i]->getTextureHandler(),
            VK_IMAGE_LAYOUT_GENERAL, true);
        // Upscale
        writeImageDescriptorSet(m_sets[MAX_LEVELS + i - 1],
            (VkImageView)m_levels[i]->getTextureHandler(), sampler,
            VK_IMAGE_LAYOUT_GENERAL,
            (VkImageView)m_levels[i - 1]->getTextureHandler(),
            VK_IMAGE_LAYOUT_GENERAL, true);
    }
}   // createDescriptors

// ----------------------------------------------------------------------------
bool GEVulkanBloom::render(VkCommandBuffer cmd,
    const std::vector<std::pair<GEVulkanDrawCall*,
    GEVulkanCamera*> >& p)
{
    m_active.clear();

    struct Item
    {
        Viewport m_viewport;
        // The number of levels this viewport uses
        unsigned m_levels;
        // [0] is the rect of the viewport, [i + 1] is the rect of level i
        std::array<std::array<int32_t, 4>, MAX_LEVELS + 1> m_rects;
    };
    std::vector<Item> items;
    unsigned max_levels = 0;
    for (auto& q : p)
    {
        // Same as the tonemap pass, which is the one using the bloom
        if (!q.first->hasDeferredOutput())
            continue;
        Item item;
        if (!getViewport(q.first, q.second, &item.m_viewport))
            continue;
        item.m_rects[0] = item.m_viewport.m_rect;
        for (unsigned i = 1; i < item.m_rects.size(); i++)
            item.m_rects[i] = innerHalfRect(item.m_rects[i - 1]);
        // A viewport which is too small to have a single pixel at half size
        if (isEmptyRect(item.m_rects[1]))
            continue;

        item.m_levels = MAX_LEVELS;
        while (item.m_levels > 1 && isEmptyRect(item.m_rects[item.m_levels]))
            --item.m_levels;
        max_levels = std::max(max_levels, item.m_levels);
        items.push_back(item);
    }
    if (items.empty())
        return false;

    // hdr was written by the lighting pass, and what the last frame read or
    // wrote of the images (the tonemap pass, and this) has to be finished
    {
        VkMemoryBarrier barrier = {};
        barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT |
            VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd,
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, NULL, 0,
            NULL);
    }

    VkPipeline bound = VK_NULL_HANDLE;
    // Every level is dispatched for all the viewports, and then there is a
    // barrier (their areas never overlap)
    // 1. Downscale of hdr to the first level
    for (const Item& item : items)
    {
        dispatchBlur(cmd, m_blur_pipelines, &bound, m_sets[0], BM_BLOOM_PREFILTER,
            item.m_rects[0], item.m_rects[1], 1.0f);
    }
    // 2. The rest of the levels, each one is half of the previous one
    for (unsigned level = 1; level < max_levels; level++)
    {
        computeToComputeBarrier(cmd, 0);
        for (const Item& item : items)
        {
            if (item.m_levels <= level)
                continue;
            dispatchBlur(cmd, m_blur_pipelines, &bound, m_sets[level], BM_BLOOM_DOWN,
                item.m_rects[level], item.m_rects[level + 1], 1.0f);
        }
    }
    // 3. Back up to the first level, from the smallest one of every viewport
    for (int level = (int)max_levels - 2; level >= 0; level--)
    {
        computeToComputeBarrier(cmd, 0);
        for (const Item& item : items)
        {
            if (item.m_levels <= (unsigned)level + 1)
                continue;
            dispatchBlur(cmd, m_blur_pipelines, &bound,
                m_sets[MAX_LEVELS + level], BM_UP_ADD,
                item.m_rects[level + 2], item.m_rects[level + 1],
                1.0f, bloomBlend(level + 1, item.m_levels));
        }
    }

    // 4. The first level is sampled by the tonemap pass
    {
        VkMemoryBarrier barrier = {};
        barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 1, &barrier, 0, NULL, 0,
            NULL);
    }
    // hdr is read by the compute shader (execution dependency only), the next
    // frame writes it again in the lighting pass, which comes after its
    // g-buffer
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
        VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0, 0, NULL, 0, NULL, 0,
        NULL);

    for (const Item& item : items)
    {
        GEVulkanBloomRects r = {};
        for (unsigned i = 0; i < 4; i++)
        {
            r.m_viewport[i] = item.m_rects[0][i];
            r.m_blur[i] = item.m_rects[1][i];
            // Empty (all zero) if the viewport is too small for it
            if (item.m_levels > WIDE_LEVEL)
                r.m_wide[i] = item.m_rects[WIDE_LEVEL + 1][i];
        }
        m_active.push_back({ item.m_viewport.m_draw_call, r });
    }
    return true;
}   // render

}
