#include "ge_vulkan_deferred_fbo_split.hpp"

#include "ge_main.hpp"
#include "ge_vulkan_attachment_texture.hpp"
#include "ge_vulkan_bloom.hpp"
#include "ge_vulkan_camera_scene_node.hpp"
#include "ge_vulkan_draw_call.hpp"
#include "ge_vulkan_driver.hpp"
#include "ge_vulkan_features.hpp"
#include "ge_vulkan_glow_outline.hpp"
#include "ge_vulkan_hiz_depth.hpp"
#include "ge_vulkan_god_rays.hpp"
#include "ge_vulkan_light_scatter.hpp"
#include "ge_vulkan_skybox_renderer.hpp"
#include "ge_vulkan_rt_shadow.hpp"
#include "ge_vulkan_solid_reflection.hpp"
#include "ge_vulkan_specular_gi.hpp"
#include "ge_vulkan_surfel_gi.hpp"
#include "ge_vulkan_ssao.hpp"

#include <array>
#include <cassert>
#include <stdexcept>
#include <string>
#include <vector>

namespace GE
{
namespace
{
// ----------------------------------------------------------------------------
// Order of the render passes (and of their framebuffers, except that the last
// pass has one framebuffer per swapchain image if it renders to the swapchain
// directly, which are put from its index) in m_rtt_render_pass
enum GEVulkanDeferredSplitPass : unsigned
{
    GVDSP_GBUFFER = 0,
    GVDSP_LIGHTING,
    GVDSP_TONEMAP,
    GVDSP_DISPLACE_MASK,
    GVDSP_DISPLACE_COLOR,
    GVDSP_COUNT,
};

// ----------------------------------------------------------------------------
VkAttachmentDescription makeAttachment(VkFormat format,
                                       VkAttachmentLoadOp load_op,
                                       VkAttachmentStoreOp store_op,
                                       VkImageLayout initial_layout,
                                       VkImageLayout final_layout)
{
    VkAttachmentDescription desc = {};
    desc.format = format;
    desc.samples = VK_SAMPLE_COUNT_1_BIT;
    desc.loadOp = load_op;
    desc.storeOp = store_op;
    desc.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    desc.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    desc.initialLayout = initial_layout;
    desc.finalLayout = final_layout;
    return desc;
}   // makeAttachment

// ----------------------------------------------------------------------------
// Dependencies between render passes are not framebuffer-local (no
// VK_DEPENDENCY_BY_REGION_BIT), the next pass is a different render pass
VkSubpassDependency makeExternalDependency(VkPipelineStageFlags src_stage,
                                           VkPipelineStageFlags dst_stage,
                                           VkAccessFlags src_access,
                                           VkAccessFlags dst_access,
                                           bool from_external = true)
{
    VkSubpassDependency dependency = {};
    dependency.srcSubpass = from_external ? VK_SUBPASS_EXTERNAL : 0;
    dependency.dstSubpass = from_external ? 0 : VK_SUBPASS_EXTERNAL;
    dependency.srcStageMask = src_stage;
    dependency.dstStageMask = dst_stage;
    dependency.srcAccessMask = src_access;
    dependency.dstAccessMask = dst_access;
    dependency.dependencyFlags = 0;
    return dependency;
}   // makeExternalDependency

// ----------------------------------------------------------------------------
VkRenderPass createRenderPass(VkDevice device,
                              const std::vector<VkAttachmentDescription>& desc,
                              const VkSubpassDescription& subpass,
                              const std::vector<VkSubpassDependency>& deps,
                              const char* name)
{
    VkRenderPassCreateInfo render_pass_info = {};
    render_pass_info.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    render_pass_info.attachmentCount = desc.size();
    render_pass_info.pAttachments = desc.data();
    render_pass_info.subpassCount = 1;
    render_pass_info.pSubpasses = &subpass;
    render_pass_info.dependencyCount = deps.size();
    render_pass_info.pDependencies = deps.data();

    VkRenderPass render_pass = VK_NULL_HANDLE;
    if (vkCreateRenderPass(device, &render_pass_info, NULL,
        &render_pass) != VK_SUCCESS)
    {
        throw std::runtime_error(std::string("vkCreateRenderPass failed for ") +
            name + " in GEVulkanDeferredFBOSplit");
    }
    return render_pass;
}   // createRenderPass

// ----------------------------------------------------------------------------
VkFramebuffer createFramebuffer(VkDevice device, VkRenderPass render_pass,
                                const std::vector<VkImageView>& views,
                                const core::dimension2d<u32>& size,
                                const char* name)
{
    VkFramebufferCreateInfo framebuffer_info = {};
    framebuffer_info.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    framebuffer_info.renderPass = render_pass;
    framebuffer_info.attachmentCount = views.size();
    framebuffer_info.pAttachments = views.data();
    framebuffer_info.width = size.Width;
    framebuffer_info.height = size.Height;
    framebuffer_info.layers = 1;

    VkFramebuffer framebuffer = VK_NULL_HANDLE;
    if (vkCreateFramebuffer(device, &framebuffer_info, NULL,
        &framebuffer) != VK_SUCCESS)
    {
        throw std::runtime_error(std::string("vkCreateFramebuffer failed for ")
            + name + " in GEVulkanDeferredFBOSplit");
    }
    return framebuffer;
}   // createFramebuffer

// ----------------------------------------------------------------------------
// Allocates one descriptor set with count combined image samplers (binding 0
// to count - 1) in the given slot
void createSamplerDescriptor(GEVulkanDriver* vk, unsigned count,
                             VkDescriptorSetLayout* layout,
                             VkDescriptorPool* pool, VkDescriptorSet* set,
                             const VkDescriptorImageInfo* image_infos,
                             const char* name,
                             const GEVulkanSolidReflection* trace_output =
                             NULL)
{
    // The bindings of the screen space trace after the samplers, copies of
    // the ones of the set of the reflection
    std::vector<std::pair<uint32_t, VkDescriptorType> > trace_bindings;
    if (trace_output)
        trace_bindings = trace_output->getTraceOutputBindings();
    std::vector<VkDescriptorSetLayoutBinding> bindings(count);
    for (unsigned i = 0; i < count; i++)
    {
        bindings[i] = {};
        bindings[i].binding = i;
        bindings[i].descriptorCount = 1;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[i].pImmutableSamplers = NULL;
        // The g-buffer is also read by the compute shaders of the trace of
        // GEVulkanSolidReflection
        bindings[i].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT |
            VK_SHADER_STAGE_COMPUTE_BIT;
    }
    for (unsigned i = 0; i < trace_bindings.size(); i++)
    {
        VkDescriptorSetLayoutBinding binding = {};
        binding.binding = count + i;
        binding.descriptorCount = 1;
        binding.descriptorType = trace_bindings[i].second;
        binding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        bindings.push_back(binding);
    }

    VkDescriptorSetLayoutCreateInfo setinfo = {};
    setinfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    setinfo.pBindings = bindings.data();
    setinfo.bindingCount = bindings.size();
    if (vkCreateDescriptorSetLayout(vk->getDevice(), &setinfo, NULL,
        layout) != VK_SUCCESS)
    {
        throw std::runtime_error(std::string("vkCreateDescriptorSetLayout "
            "failed for ") + name + " in GEVulkanDeferredFBOSplit");
    }

    std::vector<VkDescriptorPoolSize> pool_sizes(1);
    pool_sizes[0].type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    pool_sizes[0].descriptorCount = count;
    for (auto& b : trace_bindings)
    {
        VkDescriptorPoolSize size = {};
        size.type = b.second;
        size.descriptorCount = 1;
        pool_sizes.push_back(size);
    }

    VkDescriptorPoolCreateInfo pool_info = {};
    pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool_info.maxSets = 1;
    pool_info.poolSizeCount = pool_sizes.size();
    pool_info.pPoolSizes = pool_sizes.data();
    if (vkCreateDescriptorPool(vk->getDevice(), &pool_info, NULL,
        pool) != VK_SUCCESS)
    {
        throw std::runtime_error(std::string("vkCreateDescriptorPool failed "
            "for ") + name + " in GEVulkanDeferredFBOSplit");
    }

    VkDescriptorSetAllocateInfo alloc_info = {};
    alloc_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    alloc_info.descriptorPool = *pool;
    alloc_info.descriptorSetCount = 1;
    alloc_info.pSetLayouts = layout;
    if (vkAllocateDescriptorSets(vk->getDevice(), &alloc_info, set) !=
        VK_SUCCESS)
    {
        throw std::runtime_error(std::string("vkAllocateDescriptorSets failed "
            "for ") + name + " in GEVulkanDeferredFBOSplit");
    }

    VkWriteDescriptorSet write_descriptor_set = {};
    write_descriptor_set.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write_descriptor_set.dstBinding = 0;
    write_descriptor_set.dstArrayElement = 0;
    write_descriptor_set.descriptorType =
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    write_descriptor_set.descriptorCount = count;
    write_descriptor_set.dstSet = *set;
    write_descriptor_set.pImageInfo = image_infos;
    std::vector<VkCopyDescriptorSet> copies(trace_bindings.size());
    for (unsigned i = 0; i < copies.size(); i++)
    {
        copies[i] = {};
        copies[i].sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET;
        copies[i].srcSet = *trace_output->getTraceOutputSet();
        copies[i].srcBinding = trace_bindings[i].first;
        copies[i].dstSet = *set;
        copies[i].dstBinding = count + i;
        copies[i].descriptorCount = 1;
    }
    vkUpdateDescriptorSets(vk->getDevice(), 1, &write_descriptor_set,
        copies.size(), copies.data());
}   // createSamplerDescriptor
}   // anonymous namespace

// ----------------------------------------------------------------------------
// True when solid materials reflect the previous frame, the tonemap result
// must then be kept as a texture instead of written directly to the swapchain
// (enforced by resolveSwapchainOutput())
bool GEVulkanDeferredFBOSplit::needsSolidSSR()
{
    return getGEConfig()->m_pbr && isSolidSSR();
}   // needsSolidSSR

// ----------------------------------------------------------------------------
bool GEVulkanDeferredFBOSplit::needsRT()
{
    return getGEConfig()->m_pbr && isRayTracing();
}   // needsRT

// ----------------------------------------------------------------------------
bool GEVulkanDeferredFBOSplit::resolveSwapchainOutput(GEVulkanDriver* vk,
                                            const core::dimension2d<u32>& size,
                                            bool swapchain_output)
{
    if (!swapchain_output)
        return false;
    core::dimension2du screensize = vk->getCurrentRenderTargetSize();
    if (needsSolidSSR() && screensize == size &&
        getGEConfig()->m_auto_deferred_type != GADT_DISPLACE)
        return false;
    return swapchain_output;
}   // resolveSwapchainOutput

// ----------------------------------------------------------------------------
GEVulkanDeferredFBOSplit::GEVulkanDeferredFBOSplit(GEVulkanDriver* vk,
                                          const core::dimension2d<u32>& size,
                                          bool swapchain_output)
                        : GEVulkanDeferredFBO(vk, size,
                          resolveSwapchainOutput(vk, size, swapchain_output)),
                          m_bloom_blend_texture(NULL),
                          m_solid_ssr(needsSolidSSR()),
                          m_solid_ssr_ready(false)
{
    // GEVulkanDeferredFBO creates attachments with sampled usage and no input
    // attachment descriptors if m_deferred_split != 0, which is expected
    // to be true if this class is used (see GEVulkanDriver)
    assert(getGEConfig()->m_deferred_split != 0);
    bool supports_compute = GEVulkanFeatures::supportsComputeInMainQueue();
    // Before the descriptor of the g-buffer, which has the result of it (the
    // lighting pass samples it)
    // Also before the descriptor of the g-buffer (it's sampled by the lighting
    // pass), inactive if it can't be used
    {
        const bool rt_shadow = supports_compute && needsRT();
        try
        {
            m_rt_shadow.reset(new GEVulkanRTShadow(vk, getSize(),
                m_depth_texture, m_attachments[GVDFT_NORMAL],
                getRTShadowType() != GST_NONE));
        }
        catch (const std::exception& e)
        {
            if (!rt_shadow)
                throw;
            GE::logMessage(GE::GLL_ERROR,
                "Failed to initialize ray traced shadow: %s", e.what());
            m_rt_shadow.reset(new GEVulkanRTShadow(vk, getSize(),
                m_depth_texture, m_attachments[GVDFT_NORMAL], false));
        }
    }
    // Also before the descriptor of the g-buffer (it's sampled by the lighting
    // pass)
    if (supports_compute && isSurfelGI())
    {
        try
        {
            VkFormat format = vk->findSupportedFormat({ VK_FORMAT_R8G8_UNORM,
                VK_FORMAT_R8G8B8A8_UNORM }, VK_IMAGE_TILING_OPTIMAL,
                VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT);
            m_attachments[GVDFT_VERTEX_NORMAL] = new GEVulkanAttachmentTexture(vk,
                getSize(), format, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                VK_IMAGE_ASPECT_COLOR_BIT);
            m_surfel_gi.reset(new GEVulkanSurfelGI(vk, getSize(),
                m_depth_texture, m_attachments[GVDFT_VERTEX_NORMAL]));
        }
        catch (const std::exception& e)
        {
            GE::logMessage(GE::GLL_ERROR,
                "Failed to initialize global illumination: %s", e.what());
            m_surfel_gi.reset();
            if (m_attachments[GVDFT_VERTEX_NORMAL])
                m_attachments[GVDFT_VERTEX_NORMAL]->drop();
            m_attachments[GVDFT_VERTEX_NORMAL] = NULL;
        }
    }
    if (supports_compute && getGEConfig()->m_ssao)
    {
        try
        {
            m_ssao.reset(new GEVulkanSSAO(vk, getSize(), m_depth_texture,
                m_attachments[GVDFT_NORMAL], m_attachments[GVDFT_HDR],
                m_attachments[GVDFT_COLOR], m_surfel_gi ? m_surfel_gi->getContactView() : VK_NULL_HANDLE));
        }
        catch (const std::exception& e)
        {
            GE::logMessage(GE::GLL_ERROR, "Failed to initialize ambient occlusion: %s", e.what());
            m_ssao.reset();
        }
    }
    // Also before the descriptor of the g-buffer (it's sampled by the lighting
    // pass), which reflection is traced is decided every frame. Only created if
    // the solid materials reflect something (ray tracing alone, for the
    // shadows or the bubbles, doesn't need it)
    const bool solid_rt = isSolidRayTracing();
    if (supports_compute && (m_solid_ssr || solid_rt))
    {
        try
        {
            if (getGEConfig()->m_stochastic_reflection)
            {
                m_solid_reflection.reset(new GEVulkanSpecularGI(vk,
                    getSize(), m_depth_texture, m_attachments[GVDFT_NORMAL],
                    m_solid_ssr, solid_rt, hasSurfelGI()));
            }
            else
            {
                m_solid_reflection.reset(new GEVulkanSolidReflection(vk,
                    getSize(), m_depth_texture, m_attachments[GVDFT_NORMAL],
                    m_solid_ssr, solid_rt));
            }
        }
        catch (const std::exception& e)
        {
            GE::logMessage(GE::GLL_ERROR,
                "Failed to initialize solid reflection: %s", e.what());
            m_solid_reflection.reset();
        }
    }
    initSplitGBufferDescriptor(vk);
    if (supports_compute && getGEConfig()->m_glow_outline)
    {
        try
        {
            m_glow_outline.reset(new GEVulkanGlowOutline(vk, getSize(),
                m_depth_texture));
        }
        catch (const std::exception& e)
        {
            GE::logMessage(GE::GLL_ERROR,
                "Failed to initialize glow outline: %s", e.what());
            m_glow_outline.reset();
        }
    }
    if (supports_compute && getGEConfig()->m_light_scatter)
    {
        try
        {
            m_light_scatter.reset(new GEVulkanLightScatter(vk, getSize(),
                m_depth_texture));
        }
        catch (const std::exception& e)
        {
            GE::logMessage(GE::GLL_ERROR,
                "Failed to initialize light scattering: %s", e.what());
            m_light_scatter.reset();
        }
    }
    if (supports_compute && getGEConfig()->m_god_rays)
    {
        try
        {
            m_god_rays.reset(new GEVulkanGodRays(vk, getSize(),
                m_depth_texture));
        }
        catch (const std::exception& e)
        {
            GE::logMessage(GE::GLL_ERROR,
                "Failed to initialize god rays: %s", e.what());
            m_god_rays.reset();
        }
    }
    if (supports_compute && getGEConfig()->m_bloom)
    {
        try
        {
            m_bloom.reset(new GEVulkanBloom(vk, getSize(),
                m_attachments[GVDFT_HDR]));
        }
        catch (const std::exception& e)
        {
            GE::logMessage(GE::GLL_ERROR,
                "Failed to initialize bloom: %s", e.what());
            m_bloom.reset();
        }
    }
    if (m_glow_outline || m_light_scatter || m_god_rays)
        initLightingCompositeDescriptor(vk);
    // After the bloom, which is in it
    initSplitConvertColorDescriptor(vk);
}   // GEVulkanDeferredFBOSplit

// ----------------------------------------------------------------------------
GEVulkanDeferredFBOSplit::~GEVulkanDeferredFBOSplit()
{
    // They have descriptor sets with the images of this FBO
    m_hiz_depth.clear();
    if (m_bloom_blend_texture)
        m_bloom_blend_texture->drop();
}   // ~GEVulkanDeferredFBOSplit

// ----------------------------------------------------------------------------
void GEVulkanDeferredFBOSplit::initLightingCompositeDescriptor(
                                                            GEVulkanDriver* vk)
{
    // The ones which don't exist are still bound with a transparent texture,
    // they are not used (specialization constants of lighting_composite.frag)
    // but a descriptor which was never written is a validation error
    VkImageView unused = VK_NULL_HANDLE;
    if (vk->getTransparentTexture())
        unused = (VkImageView)vk->getTransparentTexture()->getTextureHandler();
    std::array<VkDescriptorImageInfo, 4> image_infos = {};
    for (VkDescriptorImageInfo& info : image_infos)
    {
        info.sampler = vk->getSampler(GVS_SKYBOX);
        info.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        info.imageView = unused;
    }
    // Original glow color is fetched
    image_infos[0].sampler = vk->getSampler(GVS_NEAREST);
    if (m_glow_outline)
    {
        image_infos[0].imageView = m_glow_outline->getColorImageView();
        image_infos[1].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        image_infos[1].imageView = m_glow_outline->getBlurImageView();
    }
    if (m_light_scatter)
    {
        image_infos[2].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        image_infos[2].imageView = m_light_scatter->getImageView();
    }
    if (m_god_rays)
    {
        image_infos[3].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        image_infos[3].imageView = m_god_rays->getImageView();
    }
    createSamplerDescriptor(vk, image_infos.size(),
        &m_descriptor_layout[GVDFP_LIGHTING_COMPOSITE],
        &m_descriptor_pool[GVDFP_LIGHTING_COMPOSITE],
        &m_descriptor_set[GVDFP_LIGHTING_COMPOSITE],
        image_infos.data(), "GVDFP_LIGHTING_COMPOSITE");
}   // initLightingCompositeDescriptor

// ----------------------------------------------------------------------------
bool GEVulkanDeferredFBOSplit::hasSpecularGI() const
{
    return m_solid_reflection && m_solid_reflection->isSpecularGI();
}   // hasSpecularGI

// ----------------------------------------------------------------------------
float GEVulkanDeferredFBOSplit::getRTShadowScale() const
{
    return m_rt_shadow ? m_rt_shadow->getScale() : 1.0f;
}   // getRTShadowScale

// ----------------------------------------------------------------------------
void GEVulkanDeferredFBOSplit::initSplitGBufferDescriptor(GEVulkanDriver* vk)
{
    // Same bindings as the input attachments in deferred_pbr.frag and
    // deferred_pointlight.frag: 0 = color, 1 = normal (with pbr data), 2 = depth
    // and 3 = ambient occlusion (only deferred_pbr.frag, a transparent texture
    // which is not used if there is none, specialization constant u_ssao), 4 =
    // the array of the visibility of the ray traced shadows (only
    // deferred_pbr.frag, specialization constant u_rt_shadow_type, a dummy one
    // if it's not used) and 5 = the irradiance of the global illumination (only
    // deferred_pbr.frag, specialization constant u_surfel_gi, a transparent
    // texture which is not used if there is none) and 6 = the reflection of the
    // glossy solid materials (only deferred_pbr.frag, specialization constant
    // u_solid_reflection_image, the same if there is none). With the screen
    // space trace of it, 7 and 8 are its output and list (see
    // solid_reflection_ssr.comp, its pipeline has no other set for them), and
    // 9 the length of the rays with the stochastic one (see
    // specular_gi_ssr.comp)
    std::array<VkDescriptorImageInfo, 7> image_infos = {};
    image_infos[0].sampler = vk->getSampler(GVS_NEAREST);
    image_infos[0].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    image_infos[0].imageView =
        (VkImageView)m_attachments[GVDFT_COLOR]->getTextureHandler();
    image_infos[1].sampler = vk->getSampler(GVS_NEAREST);
    image_infos[1].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    image_infos[1].imageView =
        (VkImageView)m_attachments[GVDFT_NORMAL]->getTextureHandler();
    image_infos[2].sampler = vk->getSampler(GVS_NEAREST);
    // The lighting pass also uses the depth as its read only depth attachment
    image_infos[2].imageLayout =
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    image_infos[2].imageView =
        (VkImageView)m_depth_texture->getTextureHandler();
    image_infos[3].sampler = vk->getSampler(GVS_NEAREST);
    if (m_ssao)
    {
        image_infos[3].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        image_infos[3].imageView = m_ssao->getImageView();
    }
    else
    {
        image_infos[3].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        if (vk->getTransparentTexture())
        {
            image_infos[3].imageView =
                (VkImageView)vk->getTransparentTexture()->getTextureHandler();
        }
    }
    image_infos[4].sampler = vk->getSampler(GVS_NEAREST);
    image_infos[4].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    image_infos[4].imageView = m_rt_shadow->getImageView();
    image_infos[5].sampler = vk->getSampler(GVS_NEAREST);
    if (m_surfel_gi)
    {
        image_infos[5].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        image_infos[5].imageView = m_surfel_gi->getImageView();
    }
    else
    {
        image_infos[5].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        if (vk->getTransparentTexture())
        {
            image_infos[5].imageView =
                (VkImageView)vk->getTransparentTexture()->getTextureHandler();
        }
    }
    image_infos[6].sampler = vk->getSampler(GVS_NEAREST);
    if (m_solid_reflection)
    {
        image_infos[6].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        image_infos[6].imageView = m_solid_reflection->getImageView();
    }
    else
    {
        image_infos[6].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        if (vk->getTransparentTexture())
        {
            image_infos[6].imageView =
                (VkImageView)vk->getTransparentTexture()->getTextureHandler();
        }
    }
    createSamplerDescriptor(vk, image_infos.size(),
        &m_descriptor_layout[GVDFP_HDR], &m_descriptor_pool[GVDFP_HDR],
        &m_descriptor_set[GVDFP_HDR], image_infos.data(), "GVDFP_HDR",
        m_solid_reflection && m_solid_ssr ? m_solid_reflection.get() : NULL);
}   // initSplitGBufferDescriptor

// ----------------------------------------------------------------------------
void GEVulkanDeferredFBOSplit::initSplitConvertColorDescriptor(
                                                            GEVulkanDriver* vk)
{
    std::array<VkDescriptorImageInfo, 5> image_infos = {};
    image_infos[0].sampler = vk->getSampler(GVS_NEAREST);
    image_infos[0].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    image_infos[0].imageView =
        (VkImageView)m_attachments[GVDFT_HDR]->getTextureHandler();
    // Linear for the upscale of the bloom. Without bloom it's a transparent
    // texture, which is not used (specialization constant of
    // deferred_convert_color.frag) but a descriptor which was never written is
    // a validation error
    image_infos[1].sampler = vk->getSampler(GVS_SKYBOX);
    if (m_bloom)
    {
        image_infos[1].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        image_infos[1].imageView = m_bloom->getImageView();
    }
    else
    {
        image_infos[1].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        if (vk->getTransparentTexture())
        {
            image_infos[1].imageView =
                (VkImageView)vk->getTransparentTexture()->getTextureHandler();
        }
    }
    // The widest level of the bloom, and the blend texture which is multiplied
    // by it (both transparent if they are not used, same as above)
    VkImageView unused = VK_NULL_HANDLE;
    if (vk->getTransparentTexture())
        unused = (VkImageView)vk->getTransparentTexture()->getTextureHandler();
    for (unsigned i = 2; i < image_infos.size(); i++)
    {
        image_infos[i].sampler = vk->getSampler(GVS_SKYBOX);
        image_infos[i].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        image_infos[i].imageView = unused;
    }
    if (m_bloom)
    {
        image_infos[2].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        image_infos[2].imageView = m_bloom->getWideImageView();
        const std::string& path = getGEConfig()->m_bloom_blend_texture;
        if (!path.empty())
        {
            m_bloom_blend_texture = new GEVulkanTexture(path);
            if (m_bloom_blend_texture &&
                m_bloom_blend_texture->loadingFailed())
            {
                m_bloom_blend_texture->drop();
                m_bloom_blend_texture = NULL;
            }
        }
        if (m_bloom_blend_texture)
        {
            // The transparent one is returned if it's not loaded, so it's not
            // used then
            VkImageView view =
                (VkImageView)m_bloom_blend_texture->getTextureHandler();
            if (view != unused)
                image_infos[3].imageView = view;
        }
    }
    image_infos[4].sampler = vk->getSampler(GVS_SKYBOX);
    image_infos[4].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    if (m_ssao)
    {
        image_infos[4].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        image_infos[4].imageView = m_ssao->getSSILImageView();
    }
    else
        image_infos[4].imageView = unused;
    createSamplerDescriptor(vk, image_infos.size(),
        &m_descriptor_layout[GVDFP_CONVERT_COLOR],
        &m_descriptor_pool[GVDFP_CONVERT_COLOR],
        &m_descriptor_set[GVDFP_CONVERT_COLOR], image_infos.data(),
        "GVDFP_CONVERT_COLOR");
}   // initSplitConvertColorDescriptor

// ----------------------------------------------------------------------------
void GEVulkanDeferredFBOSplit::createRTT()
{
    if (!useSwapChainOutput())
        createOutputImage();

    VkDevice device = m_vk->getDevice();
    const bool has_displace = getAttachment<GVDFT_DISPLACE_COLOR>() != NULL;
    // Without displace, solid SSR samples this FBO's output image next frame,
    // so initialize the history descriptor here because there is no displace-
    // color pass to initialize it
    if (m_solid_ssr && !has_displace)
        initDisplaceDescriptor(m_vk);
    // Without displace the tonemap pass is the last pass, and it renders to
    // the swapchain image directly (so 2D can keep drawing in it)
    const bool swapchain_last = useSwapChainOutput() && !has_displace;
    const VkFormat color_format =
        m_attachments[GVDFT_COLOR]->getInternalFormat();
    const VkFormat normal_format =
        m_attachments[GVDFT_NORMAL]->getInternalFormat();
    const VkFormat hdr_format = m_attachments[GVDFT_HDR]->getInternalFormat();
    const VkFormat depth_format = m_depth_texture->getInternalFormat();

    m_rtt_render_pass.resize(GVDSP_TONEMAP + 1, VK_NULL_HANDLE);
    m_rtt_frame_buffer.resize(GVDSP_TONEMAP, VK_NULL_HANDLE);

    // GVDSP_GBUFFER: color + normal (mixed with pbr data) + depth
    {
        std::vector<VkAttachmentDescription> desc =
        {
            makeAttachment(color_format, VK_ATTACHMENT_LOAD_OP_CLEAR,
                VK_ATTACHMENT_STORE_OP_STORE, VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
            makeAttachment(normal_format, VK_ATTACHMENT_LOAD_OP_CLEAR,
                VK_ATTACHMENT_STORE_OP_STORE, VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
            // Sampled and used as read only depth attachment by lighting
            makeAttachment(depth_format, VK_ATTACHMENT_LOAD_OP_CLEAR,
                VK_ATTACHMENT_STORE_OP_STORE, VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL)
        };
        std::vector<VkAttachmentReference> color_references =
            {
                { 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL },
                { 1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL }
            };
        std::vector<VkImageView> views = {
            (VkImageView)m_attachments[GVDFT_COLOR]->getTextureHandler(),
            (VkImageView)m_attachments[GVDFT_NORMAL]->getTextureHandler(),
            (VkImageView)m_depth_texture->getTextureHandler() };
        if (m_attachments[GVDFT_VERTEX_NORMAL])
        {
            auto* normals = m_attachments[GVDFT_VERTEX_NORMAL];
            desc.push_back(makeAttachment(normals->getInternalFormat(), VK_ATTACHMENT_LOAD_OP_CLEAR,
                VK_ATTACHMENT_STORE_OP_STORE, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL));
            color_references.push_back({ 3, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL });
            views.push_back((VkImageView)normals->getTextureHandler());
        }
        VkAttachmentReference depth_reference =
            { 2, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
        VkSubpassDescription subpass = {};
        subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        subpass.colorAttachmentCount = color_references.size();
        subpass.pColorAttachments = color_references.data();
        subpass.pDepthStencilAttachment = &depth_reference;

        // Wait for whatever read or wrote these images last frame (sampled
        // by lighting / tonemap / displace, depth read by hiz generation)
        std::vector<VkSubpassDependency> deps =
        {
            // GBUFFER -> External
            makeExternalDependency(
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
                VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT,
                false /* from_external */),
        };
        if (!has_displace || m_keep_depth)
        {
            deps.push_back(makeExternalDependency(
                (m_keep_depth ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT : 0) |
                VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                (m_keep_depth ? VK_ACCESS_SHADER_WRITE_BIT : 0) |
                VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT));
        };

        m_rtt_render_pass[GVDSP_GBUFFER] = createRenderPass(device, desc,
            subpass, deps, "GVDSP_GBUFFER");

        m_rtt_frame_buffer[GVDSP_GBUFFER] = createFramebuffer(device,
            m_rtt_render_pass[GVDSP_GBUFFER], views, getSize(), "GVDSP_GBUFFER");
    }

    // GVDSP_LIGHTING: hdr, depth is only read (depth test of point lights and
    // skybox, and the depth sampled in shader)
    {
        std::vector<VkAttachmentDescription> desc =
        {
            makeAttachment(hdr_format, VK_ATTACHMENT_LOAD_OP_CLEAR,
                VK_ATTACHMENT_STORE_OP_STORE, VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
            makeAttachment(depth_format, VK_ATTACHMENT_LOAD_OP_LOAD,
                VK_ATTACHMENT_STORE_OP_STORE,
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL)
        };
        VkAttachmentReference color_reference =
            { 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
        VkAttachmentReference depth_reference =
            { 1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL };
        VkSubpassDescription subpass = {};
        subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        subpass.colorAttachmentCount = 1;
        subpass.pColorAttachments = &color_reference;
        subpass.pDepthStencilAttachment = &depth_reference;

        m_rtt_render_pass[GVDSP_LIGHTING] = createRenderPass(device, desc,
            subpass, {}, "GVDSP_LIGHTING");

        m_rtt_frame_buffer[GVDSP_LIGHTING] = createFramebuffer(device,
            m_rtt_render_pass[GVDSP_LIGHTING],
            {
                (VkImageView)m_attachments[GVDFT_HDR]->getTextureHandler(),
                (VkImageView)m_depth_texture->getTextureHandler()
            }, getSize(), "GVDSP_LIGHTING");
    }

    // GVDSP_TONEMAP: output (swapchain format if it's the swapchain image,
    // the displace color texture if there is displace, or the texture of this
    // FBO), depth is writable again for ghost / transparent
    {
        const VkFormat output_format = swapchain_last ?
            m_vk->getSwapChainImageFormat() : has_displace ?
            m_attachments[GVDFT_DISPLACE_COLOR]->getInternalFormat() :
            getInternalFormat();
        std::vector<VkAttachmentDescription> desc =
        {
            makeAttachment(output_format, VK_ATTACHMENT_LOAD_OP_CLEAR,
                VK_ATTACHMENT_STORE_OP_STORE, VK_IMAGE_LAYOUT_UNDEFINED,
                swapchain_last ? VK_IMAGE_LAYOUT_PRESENT_SRC_KHR :
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
            // Displace passes after this one load the depth again, and the
            // depth of field of the final chain samples it after the last
            // pass (m_keep_depth), with the same layout
            makeAttachment(depth_format, VK_ATTACHMENT_LOAD_OP_LOAD,
                has_displace || m_keep_depth ? VK_ATTACHMENT_STORE_OP_STORE :
                VK_ATTACHMENT_STORE_OP_DONT_CARE,
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                has_displace || m_keep_depth ?
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL :
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
        };
        VkAttachmentReference color_reference =
            { 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
        VkAttachmentReference depth_reference =
            { 1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
        VkSubpassDescription subpass = {};
        subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        subpass.colorAttachmentCount = 1;
        subpass.pColorAttachments = &color_reference;
        subpass.pDepthStencilAttachment = &depth_reference;

        // hdr written -> sampled, the depth was only read by lighting
        // The output was sampled by the lighting pass (the reflection of the
        // previous frame) before it's rendered again
        std::vector<VkSubpassDependency> deps =
        {
            makeExternalDependency(
                VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
                (m_solid_ssr ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT : 0),
                VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT)
        };
        if (swapchain_last)
        {
            // The swapchain output needs to wait for the swapchain image to be
            // acquired.
            deps.push_back(makeExternalDependency(
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0,
                VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT));
        }
        if (has_displace)
        {
            deps.push_back(makeExternalDependency(
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
                VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT,
                false/*from_external*/));
        }
        m_rtt_render_pass[GVDSP_TONEMAP] = createRenderPass(device, desc,
            subpass, deps, "GVDSP_TONEMAP");

        // One framebuffer per swapchain image if it's the last pass writing
        // to it, see GEVulkanDeferredSplitPass
        auto& sciv = m_vk->getSwapChainImageViews();
        const unsigned count = swapchain_last ? sciv.size() : 1;
        for (unsigned i = 0; i < count; i++)
        {
            VkImageView output_view;
            if (swapchain_last)
                output_view = sciv[i];
            else if (has_displace)
            {
                output_view = (VkImageView)
                    getAttachment<GVDFT_DISPLACE_COLOR>()->getTextureHandler();
            }
            else
                output_view = (VkImageView)getTextureHandler();
            m_rtt_frame_buffer.push_back(createFramebuffer(device,
                m_rtt_render_pass[GVDSP_TONEMAP],
                {
                    output_view,
                    (VkImageView)m_depth_texture->getTextureHandler()
                }, getSize(), "GVDSP_TONEMAP"));
        }
    }

    // Always rendered if there is displace support in this FBO, which is
    // decided when it's created, same as GEVulkanDeferredFBO
    if (has_displace)
        createDisplacePasses(GVDSP_DISPLACE_MASK, GVDSP_DISPLACE_COLOR);
}   // createRTT

// ----------------------------------------------------------------------------
VkBuffer GEVulkanDeferredFBOSplit::getSurfelGIProbeField() const
{
    return m_surfel_gi ? m_surfel_gi->getProbeField() : VK_NULL_HANDLE;
}

void GEVulkanDeferredFBOSplit::prepareSurfelGI(const std::vector<std::pair<GEVulkanDrawCall*, GEVulkanCamera*> >& views)
{
    if (m_surfel_gi)
        m_surfel_gi->prepareProbeField(views);
}

void GEVulkanDeferredFBOSplit::beginPass(VkCommandBuffer cmd, unsigned pass,
                                         unsigned framebuffer,
                                         uint32_t clear_count,
                                         const VkClearValue* clears) const
{
    VkRenderPassBeginInfo render_pass_info = {};
    render_pass_info.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    render_pass_info.renderPass = getRTTRenderPass(pass);
    render_pass_info.framebuffer = getRTTFramebuffer(framebuffer);
    render_pass_info.renderArea.offset = {0, 0};
    render_pass_info.renderArea.extent = { getSize().Width, getSize().Height };
    render_pass_info.clearValueCount = clear_count;
    render_pass_info.pClearValues = clears;
    vkCmdBeginRenderPass(cmd, &render_pass_info, VK_SUBPASS_CONTENTS_INLINE);
}   // beginPass

// ----------------------------------------------------------------------------
void GEVulkanDeferredFBOSplit::render(VkCommandBuffer cmd,
    const std::vector<std::pair<GEVulkanDrawCall*,
    GEVulkanCamera*> >& p)
{
    bool rebind_base_vertex = true;
    const bool bind_mesh_textures =
        GEVulkanFeatures::supportsBindMeshTexturesAtOnce();
    bool multiple_viewports = p.size() > 1;
    const bool has_displace_fbo = getAttachment<GVDFT_DISPLACE_COLOR>() != NULL;
    const bool swapchain_last = useSwapChainOutput() && !has_displace_fbo;
    const unsigned image_index = m_vk->getCurrentImageIndex();

    // 1. g-buffer
    {
        std::array<VkClearValue, 4> clears = {};
        clears[2].depthStencil = {0.0f, 0};
        beginPass(cmd, GVDSP_GBUFFER, GVDSP_GBUFFER, m_attachments[GVDFT_VERTEX_NORMAL] ? 4 : 3,
            clears.data());
        for (auto& q : p)
        {
            if (bind_mesh_textures)
                q.first->bindAllMaterials(cmd);
            else
                rebind_base_vertex = true;
            q.first->updateDataDescriptorSets(m_vk, q.second, getSurfelGIProbeField());
            q.first->prepareViewport(m_vk, q.second->getViewPort(), cmd);
            if (q.first->doDepthOnlyRenderingFirst())
            {
                q.first->renderPipeline(m_vk, cmd, GVPT_DEPTH,
                    rebind_base_vertex);
            }
            q.first->renderPipeline(m_vk, cmd, GVPT_SOLID, rebind_base_vertex);
            m_vk->getPrimitivesDrawn() += q.first->getPolyCount();
        }
        vkCmdEndRenderPass(cmd);
    }
    // The depth is complete, the lighting and displace pass trace it
    VkCommandBuffer lighting = m_vk->finishGBuffer(cmd);
    if (cmd != lighting)
    {
        cmd = lighting;
        rebind_base_vertex = true;
        multiple_viewports = true;
    }
    generateHiZ(cmd, has_displace_fbo, p);
    // Nothing is traced in the first frame, there is no output of the
    // previous one
    const bool solid_ssr = m_solid_ssr && m_solid_ssr_ready;

    // 2. glow outline of the meshes (a render pass with the depth of the
    // g-buffer and the blur of it), all viewports at once
    const bool has_glow_outline = m_glow_outline &&
        m_glow_outline->render(cmd, p);
    // And light scattering of the lights in the fog (compute shaders only)
    const bool has_light_scatter = m_light_scatter &&
        m_light_scatter->render(cmd, p);
    // And the light shafts of the sun (compute shaders only)
    const bool has_god_rays = m_god_rays && m_god_rays->render(cmd, p);
    // And the visibility of the ray traced shadows (the sun)
    if (m_rt_shadow)
        m_rt_shadow->render(cmd, p);
    // And the diffuse global illumination of the surfels
    if (m_surfel_gi)
        m_surfel_gi->render(cmd, p);
    if (m_ssao)
        m_ssao->render(cmd, p);
    // And the reflection of the glossy solid materials, the screen space one
    // (if the output of the previous frame is there) or the ray traced one
    if (m_solid_reflection)
    {
        const bool solid_rt = !solid_ssr && isSolidRayTracing();
        m_solid_reflection->render(cmd, solid_rt, solid_ssr, p);
    }

    // 3. lighting, the background is the clear color of hdr
    {
        video::SColorf cf(m_vk->getSeparateRTTTexture() == this ?
            m_vk->getRTTClearColor() : m_vk->getClearColor());
        VkClearValue clear = {};
        clear.color = { cf.getRed(), cf.getGreen(), cf.getBlue(), cf.getAlpha() };
        beginPass(cmd, GVDSP_LIGHTING, GVDSP_LIGHTING, 1, &clear);
        for (auto& q : p)
        {
            if (multiple_viewports)
                q.first->prepareViewport(m_vk, q.second->getViewPort(), cmd);
            q.first->renderDeferredLighting(m_vk, cmd,
                m_solid_reflection && m_solid_reflection->isTraced(q.first));
            q.first->renderSkyBox(m_vk, cmd);
            // Above everything which is lit, the glow outline is not over the
            // meshes
            if (has_glow_outline || has_light_scatter || has_god_rays)
            {
                q.first->renderLightingComposite(m_vk, cmd, has_glow_outline,
                    has_light_scatter, has_god_rays);
            }
        }
        vkCmdEndRenderPass(cmd);
    }

    // 3b. Screen-space indirect diffuse light from the lit HDR buffer. It is
    // generated outside the render pass and consumed by tonemapping.
    if (m_ssao)
        m_ssao->renderIndirect(cmd, p, hasSurfelGI() && hasSpecularGI());

    // 4. bloom of the finished hdr (compute shaders only)
    const bool has_bloom = m_bloom && m_bloom->render(cmd, p);

    // 5. tonemap (and the bloom is added to hdr), then ghost and transparent
    // materials
    {
        VkClearValue clear = {};
        beginPass(cmd, GVDSP_TONEMAP,
            swapchain_last ? GVDSP_TONEMAP + image_index : GVDSP_TONEMAP, 1,
            &clear);
        for (auto& q : p)
        {
            if (multiple_viewports)
                q.first->prepareViewport(m_vk, q.second->getViewPort(), cmd);
            GEVulkanBloomRects bloom_rects = {};
            if (!has_bloom || !m_bloom->getRects(q.first, &bloom_rects))
            {
                const VkViewport vp = q.first->getRenderViewport(m_vk, q.second->getViewPort());
                bloom_rects.m_viewport[0] = int32_t(vp.x);
                bloom_rects.m_viewport[1] = int32_t(vp.y);
                bloom_rects.m_viewport[2] = int32_t(vp.x) + int32_t(vp.width);
                bloom_rects.m_viewport[3] = int32_t(vp.y) + int32_t(vp.height);
            }
            q.first->renderDeferredConvertColor(m_vk, cmd, &bloom_rects);
            if (bind_mesh_textures)
                q.first->bindAllMaterials(cmd);
            else
                rebind_base_vertex = true;
            q.first->renderPipeline(m_vk, cmd, GVPT_GHOST_DEPTH,
                rebind_base_vertex);
            q.first->renderPipeline(m_vk, cmd, GVPT_TRANSPARENT,
                rebind_base_vertex);
            q.first->renderPipeline(m_vk, cmd, GVPT_BUBBLE,
                rebind_base_vertex);
        }
    }
    // The pass leaves the output in shader read only layout, the lighting pass
    // of the next frame samples it
    m_solid_ssr_ready = m_solid_ssr;
    // The last pass is left open
    if (!has_displace_fbo)
        return;
    vkCmdEndRenderPass(cmd);

    // 6. displace, the mask is skipped if no material uses it, but the color
    // pass is always rendered (a copy of the tonemap output then)
    bool has_displace = false;
    for (auto& q : p)
    {
        if (q.first->hasDisplaceMaterial())
        {
            has_displace = true;
            break;
        }
    }
    std::array<VkClearValue, GVDFT_COUNT> zeros = {};
    if (has_displace)
    {
        beginPass(cmd, GVDSP_DISPLACE_MASK, GVDSP_DISPLACE_MASK,
            getZeroClearCountForPass(GVDFP_DISPLACE_MASK), zeros.data());
        for (auto& q : p)
        {
            if (multiple_viewports)
                q.first->prepareViewport(m_vk, q.second->getViewPort(), cmd);
            if (bind_mesh_textures)
                q.first->bindAllMaterials(cmd);
            else
                rebind_base_vertex = true;
            q.first->renderPipeline(m_vk, cmd, GVPT_DISPLACE_MASK,
                rebind_base_vertex);
        }
        vkCmdEndRenderPass(cmd);
    }
    beginPass(cmd, GVDSP_DISPLACE_COLOR, useSwapChainOutput() ?
        GVDSP_DISPLACE_COLOR + image_index : GVDSP_DISPLACE_COLOR,
        getZeroClearCountForPass(GVDFP_DISPLACE_COLOR), zeros.data());
    for (auto& q : p)
    {
        if (multiple_viewports)
            q.first->prepareViewport(m_vk, q.second->getViewPort(), cmd);
        q.first->renderDisplaceColor(m_vk, cmd, has_displace);
        if (has_displace)
        {
            if (bind_mesh_textures)
                q.first->bindAllMaterials(cmd);
            else
                rebind_base_vertex = true;
            q.first->renderPipeline(m_vk, cmd, GVPT_DISPLACE_COLOR,
                rebind_base_vertex);
        }
    }
}   // render

// ----------------------------------------------------------------------------
void GEVulkanDeferredFBOSplit::generateHiZ(VkCommandBuffer cmd,
    bool has_displace_fbo,
    const std::vector<std::pair<GEVulkanDrawCall*,
    GEVulkanCamera*> >& p)
{
    if (!GEVulkanHiZDepth::isEnabled(has_displace_fbo))
    {
        for (auto& q : p)
            q.first->setHiZDepth(NULL);
        return;
    }
    // The g-buffer pass only makes its attachments visible for the depth
    // test of the next passes, and compute shaders read the depth
    VkMemoryBarrier barrier = {};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
        VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 1, &barrier, 0, NULL, 0,
        NULL);

    if (m_hiz_depth.size() < p.size())
        m_hiz_depth.resize(p.size());
    for (unsigned i = 0; i < p.size(); i++)
    {
        if (!m_hiz_depth[i])
            m_hiz_depth[i].reset(new GEVulkanHiZDepth(m_vk));
        GEVulkanHiZDepth* hiz = m_hiz_depth[i].get();
        try
        {
            hiz->prepare(p[i].second);
        }
        catch (std::exception& e)
        {
            GE::logMessage(GE::GLL_ERROR,
                "Failed to prepare hiz depth: %s", e.what());
            p[i].first->setHiZDepth(NULL);
            continue;
        }
        if (hiz->isReady())
        {
            hiz->generate(cmd);
            p[i].first->setHiZDepth(hiz);
        }
        else
            p[i].first->setHiZDepth(NULL);
    }
}   // generateHiZ

// ----------------------------------------------------------------------------
VkRenderPass GEVulkanDeferredFBOSplit::getRenderPassForPipeline(
                                               unsigned pipeline_type) const
{
    switch (pipeline_type)
    {
    case GVPT_GLOW_OUTLINE:
        return m_glow_outline ? m_glow_outline->getRenderPass() :
            VK_NULL_HANDLE;
    case GVPT_DEFERRED_LIGHTING:
    case GVPT_SKYBOX:
    case GVPT_LIGHTING_COMPOSITE:
        return getRTTRenderPass(GVDSP_LIGHTING);
    case GVPT_DEFERRED_CONVERT_COLOR:
    case GVPT_GHOST_DEPTH:
    case GVPT_TRANSPARENT:
    case GVPT_BUBBLE:
        return getRTTRenderPass(GVDSP_TONEMAP);
    case GVPT_DISPLACE_MASK:
        return getRTTRenderPass(GVDSP_DISPLACE_MASK);
    case GVPT_DISPLACE_COLOR:
        return getRTTRenderPass(GVDSP_DISPLACE_COLOR);
    case GVPT_DEPTH:
    case GVPT_SOLID:
    default:
        return getRTTRenderPass(GVDSP_GBUFFER);
    }
}   // getRenderPassForPipeline

// ----------------------------------------------------------------------------
std::vector<VkDescriptorSetLayout>
    GEVulkanDeferredFBOSplit::getAllDescriptorSetLayouts(
    VkDescriptorSetLayout data_layout, unsigned id) const
{
    if (id == GVDFP_SOLID_SSR)
    {
        // The reflection of the solid materials needs the g-buffer (normal
        // with the gloss, depth) of the lighting pass instead of the
        // environment map, so the layout of the displace pass (the output of
        // the previous frame and the depth, HiZ depth) is not extended
        return
            {
                getDescriptorSetLayout(id),
                data_layout,
                m_vk->getRTTTexture()->getDescriptorSetLayout(GVDFP_HDR),
                m_vk->getSkyBoxRenderer()->getEnvDescriptorSetLayout()
            };
    }
    return GEVulkanDeferredFBO::getAllDescriptorSetLayouts(data_layout, id);
}   // getAllDescriptorSetLayouts

}
