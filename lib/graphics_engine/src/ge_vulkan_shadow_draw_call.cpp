#include "ge_vulkan_shadow_draw_call.hpp"

#include "ge_culling_tool.hpp"
#include "ge_material_manager.hpp"
#include "ge_render_info.hpp"
#include "ge_spm_buffer.hpp"
#include "ge_vulkan_camera_scene_node.hpp"
#include "ge_vulkan_driver.hpp"
#include "ge_vulkan_features.hpp"
#include "ge_vulkan_shadow_fbo.hpp"
#include "ge_vulkan_skybox_renderer.hpp"
#include "ge_vulkan_static_draw_batches.hpp"

#include "mini_glm.hpp"
#include "ISceneNode.h"

namespace GE
{
// ----------------------------------------------------------------------------
GEVulkanShadowDrawCall::GEVulkanShadowDrawCall(GEVulkanShadowFBO* sfbo,
                                               GEVulkanShadowCameraCascade cc)
                      : GEVulkanDrawCall(), m_sfbo(sfbo), m_cascade(cc),
                        m_render_state(true)
{
}   // GEVulkanShadowDrawCall

// ----------------------------------------------------------------------------
void GEVulkanShadowDrawCall::prepareShadow(unsigned layer)
{
    reset();
    setRenderState(true);
    m_culling_tool->initShadow(m_sfbo, layer);
    if (m_data_layout == VK_NULL_HANDLE)
    {
        createVulkanData();
        initNonPBRFallbackMaterials();
    }
}   // prepareShadow

// ----------------------------------------------------------------------------
bool GEVulkanShadowDrawCall::isSmallForFarShadow(
                                           const irr::scene::ISceneNode* node)
{
    return node->getBoundingBox().getArea() < 20.0f;
}   // isSmallForFarShadow

// ----------------------------------------------------------------------------
GEVulkanStaticDrawBatches* GEVulkanShadowDrawCall::createStaticBatches(
                    const std::shared_ptr<GEVulkanStaticDrawSource>& source)
{
    return new GEVulkanStaticShadowBatches(source, m_data_layout,
        m_cascade >= GVSCC_FAR);
}   // createStaticBatches

// ----------------------------------------------------------------------------
bool GEVulkanShadowDrawCall::skip(irr::scene::ISceneNode* node) const
{
    // Skip small objects for far shadows
    if (m_cascade >= GVSCC_FAR && isSmallForFarShadow(node))
        return true;
    return false;
}   // skip

// ----------------------------------------------------------------------------
VkRenderPass GEVulkanShadowDrawCall::getRenderPassForPipelineCreation(
                                                            GEVulkanDriver* vk,
                                                     GEVulkanPipelineType type)
{
    return m_sfbo->getRTTRenderPass();
}   // getRenderPassForPipelineCreation

// ----------------------------------------------------------------------------
uint32_t GEVulkanShadowDrawCall::getSubpassForPipelineCreation(
                                                            GEVulkanDriver* vk,
                                                     GEVulkanPipelineType type)
{
    // Dynamic rendering has no subpasses; pipelines are created with
    // subpass index 0 and a null render pass.
    if (GEVulkanFeatures::supportsDynamicRendering())
        return 0;
    return (uint32_t)m_cascade;
}   // getSubpassForPipelineCreation

// ----------------------------------------------------------------------------
bool GEVulkanShadowDrawCall::ignoreMaterial(
                                          irr::video::E_MATERIAL_TYPE mt) const
{
    return GEMaterialManager::getMaterial(mt)->isTransparent();
}   // ignoreMaterial

// ----------------------------------------------------------------------------
void GEVulkanShadowDrawCall::generateDynamicSPM(GEVulkanDriver* vk)
{
    GEVulkanDrawCall::generateDynamicSPM(vk);
    for (auto& p : getMasterDrawCall()->getRenderedDynamicSPM())
    {
        if (GEMaterialManager::getMaterial(p.first)->isTransparent())
            continue;
        for (auto& q : p.second)
        {
            if (!q.first->isDynamic())
                m_rendered_dspm[p.first][q.first] = q.second;
        }
    }
}   // generateDynamicSPM

// ----------------------------------------------------------------------------
const GEVulkanDrawCall* GEVulkanShadowDrawCall::getMasterDrawCall() const
{
    return m_sfbo->getMasterDrawCall();
}   // getMasterDrawCall

}
