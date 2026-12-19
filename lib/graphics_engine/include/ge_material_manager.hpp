#ifndef HEADER_GE_MATERIAL_MANAGER_HPP
#define HEADER_GE_MATERIAL_MANAGER_HPP

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <EMaterialTypes.h>

namespace GE
{

enum class GEVertexDeformation { Rigid, Wind, Skin, Unsupported };

struct GEMaterial
{
    std::string m_vertex_shader;
    std::string m_skinning_vertex_shader;
    std::string m_fragment_shader;
    std::string m_depth_only_fragment_shader;
    std::function<void(uint32_t*, void**)> m_push_constants;
    // Fallback material used when PBR is disabled
    std::string m_nonpbr_fallback;
    bool m_alphablend;
    bool m_additive;
    bool m_backface_culling;
    bool m_depth_test;
    bool m_depth_write;
    std::vector<bool> m_srgb_settings;
    // ------------------------------------------------------------------------
    GEMaterial()
    {
        m_alphablend = false;
        m_additive = false;
        m_backface_culling = true;
        m_depth_test = true;
        m_depth_write = true;
        m_srgb_settings =
            { true, true, false, false, false, false, false, false };
    }
    // ------------------------------------------------------------------------
    bool texturelessDepth() const
    {
        return m_depth_only_fragment_shader.empty() ||
            m_depth_only_fragment_shader == "depth_only.frag";
    }
    // ------------------------------------------------------------------------
    bool isTransparent() const { return m_alphablend || m_additive; }

    GEVertexDeformation getVertexDeformation(bool skinned) const
    {
        const auto& shader = skinned ? m_skinning_vertex_shader : m_vertex_shader;
        if (shader == "spm.vert") return GEVertexDeformation::Rigid;
        if (shader == "grass.vert") return GEVertexDeformation::Wind;
        if (shader == "spm_skinning.vert") return GEVertexDeformation::Skin;
        return GEVertexDeformation::Unsupported;
    }
};   // GEMaterial

namespace GEMaterialManager
{
// ----------------------------------------------------------------------------
extern std::vector<std::pair<std::string, std::shared_ptr<const GEMaterial> > >
                                                                   g_materials;
// ----------------------------------------------------------------------------
void init();
// ----------------------------------------------------------------------------
void update();
// ----------------------------------------------------------------------------
// The wind (animated by update()) which the push constants of the grass shader
// have, 3 floats
void getWindDirection(float* out);
// ----------------------------------------------------------------------------
irr::video::E_MATERIAL_TYPE getIrrMaterialType(const std::string& shader_name);
// ----------------------------------------------------------------------------
const std::string& getShader(irr::video::E_MATERIAL_TYPE mt);
// ----------------------------------------------------------------------------
const GEMaterial* getMaterial(irr::video::E_MATERIAL_TYPE mt);
// ----------------------------------------------------------------------------
const GEMaterial* getMaterial(const std::string& shader_name);

};   // GEMaterialManager

}

#endif
