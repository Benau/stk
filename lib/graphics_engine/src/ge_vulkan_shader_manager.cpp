#include "ge_vulkan_shader_manager.hpp"

#include "ge_main.hpp"
#include "ge_spin_lock.hpp"
#include "ge_vulkan_command_loader.hpp"
#include "ge_vulkan_driver.hpp"
#include "ge_vulkan_features.hpp"
#include "ge_vulkan_light_handler.hpp"
#include "ge_vulkan_omni_shadow_fbo.hpp"

#include <iomanip>
#include <algorithm>
#include <array>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <stdexcept>
#include <utility>

#include "IFileSystem.h"

namespace GE
{
namespace GEVulkanShaderManager
{
// ============================================================================
enum GEVulkanShaderReloadType : unsigned
{
    GVSRT_MESH_SHADER = 0,
    GVSRT_DEFERRED_SPLIT,
    GVSRT_COUNT
};

GEVulkanDriver* g_vk = NULL;
irr::io::IFileSystem* g_file_system = NULL;

std::string g_predefines = "";

uint32_t g_mesh_texture_layer = 2;

uint32_t g_sampler_size = 512;

struct ShaderHolder
{
    GESpinLock m_lock;
    std::vector<uint32_t> m_spirv;
    VkShaderModule m_shader_module;
    ShaderHolder() : m_shader_module(VK_NULL_HANDLE) {}
    ~ShaderHolder()
    {
        m_lock.lock();
        m_lock.unlock();
        if (g_vk && m_shader_module != VK_NULL_HANDLE)
            vkDestroyShaderModule(g_vk->getDevice(), m_shader_module, NULL);
    }
};

std::map<std::string, std::unique_ptr<ShaderHolder> > g_shaders;

GESpinLock g_reload_lock;

using ReloadData = std::pair<shaderc_shader_kind, std::string>;
std::array<std::vector<ReloadData>, GVSRT_COUNT> g_shader_reload_groups;
}   // GEVulkanShaderManager

// ============================================================================
#ifndef DISABLE_SHADERC
shaderc_include_result* showError(const std::string& message)
{
    shaderc_include_result* result = new shaderc_include_result;
    std::string* content = new std::string(message);

    result->source_name = "";
    result->source_name_length = 0;
    result->content = content->c_str();
    result->content_length = content->size();
    result->user_data = content;
    return result;
}   // showError
#endif

// ============================================================================
namespace Private
{
void updatePredefines()
{
    using namespace GEVulkanShaderManager;
    std::ostringstream oss;
    oss << "#version 450\n";
    if (getGEConfig()->m_pbr)
    {
        oss << "#define PBR_ENABLED 1\n";
        g_mesh_texture_layer = 8;
    }
    else
        g_mesh_texture_layer = 2;
    oss << "#define SAMPLER_SIZE " << g_sampler_size << "\n";
    oss << "#define TOTAL_MESH_TEXTURE_LAYER " << g_mesh_texture_layer << "\n";
    oss << "#define MAX_RENDERING_LIGHT " << GEVulkanLightHandler::getMaxRenderingLights() << "\n";
    oss << "#define OMNI_FACES_PER_LIGHT " << OMNI_FACES_PER_LIGHT << "\n";
    oss << "#define OMNI_LIGHTS_PER_BUCKET " << OMNI_LIGHTS_PER_BUCKET << "\n";
    oss << "#define SUN_CASCADES " << GVSCC_COUNT << "\n";
    // Where the shader blends a cascade with the next one: (near of the next,
    // far of the cascade)
    oss << "#define SUN_BLEND_RANGES ";
    oss << std::fixed << std::setprecision(1);
    for (unsigned i = 1; i < GVSCC_COUNT; i++)
    {
        oss << (i > 1 ? ", " : "") << "vec2(" <<
            GEVulkanShadowFBO::getSplitNear((GEVulkanShadowCameraCascade)i) <<
            ", " <<
            GEVulkanShadowFBO::getSplitFar((GEVulkanShadowCameraCascade)(i - 1)) <<
            ")";
    }
    oss << "\n";
    oss.unsetf(std::ios::floatfield);
    oss << std::setprecision(6);
    if (GEVulkanFeatures::supportsBindTexturesAtOnce())
        oss << "#define BIND_TEXTURES_AT_ONCE\n";
    if (GEVulkanFeatures::supportsBindMeshTexturesAtOnce())
        oss << "#define BIND_MESH_TEXTURES_AT_ONCE\n";
    if (GEVulkanFeatures::supportsRayQuery())
        oss << "#define RAY_QUERY_ENABLED\n";

    if (GEVulkanFeatures::supportsDescriptorIndexing())
    {
        oss << "#extension GL_EXT_nonuniform_qualifier : enable\n";
        oss << "#define GE_SAMPLE_TEX_INDEX nonuniformEXT\n";
    }
    else
        oss << "#define GE_SAMPLE_TEX_INDEX int\n";
    if (GEVulkanFeatures::supportsShaderStorageImageExtendedFormats())
        oss << "#define SHADER_STORAGE_IMAGE_EXTENDED_FORMATS\n";
    if (GEVulkanFeatures::supportsShaderDrawParameters())
        oss << "#define SHADER_DRAW_PARAMETERS\n";
    if (!GEVulkanFeatures::supportsA2B10G10R10SnormVertex())
        oss << "#define UNORM_PACKED_NORMAL\n";
    // Deferred render passes are split, no input attachments at all
    if (getGEConfig()->m_deferred_split != 0)
        oss << "#define SPLIT\n";

    if (GEVulkanFeatures::isTiledGPU())
        oss << "#define TILED_GPU\n";
    if (GEVulkanFeatures::supportsSubgroupBallot())
        oss << "#define SUBGROUP_BALLOT\n";
    g_predefines = oss.str();
}   // updatePredefines

// ----------------------------------------------------------------------------
std::vector<uint32_t> compileShader(shaderc_shader_kind kind,
                                    const std::string& name,
                                    bool set_reload_data)
{
#ifdef DISABLE_SHADERC
    return std::vector<uint32_t>();
#else
    std::string shader_fullpath = getShaderFolder() + name;
    irr::io::IReadFile* r = irr::io::createReadFile(shader_fullpath.c_str());
    if (!r)
    {
        throw std::runtime_error(std::string("File ") + shader_fullpath +
            " is missing");
    }

    std::string shader_data;
    shader_data.resize(r->getSize());
    int nb_read = 0;
    if ((nb_read = r->read(&shader_data[0], r->getSize())) != r->getSize())
    {
        r->drop();
        throw std::runtime_error(
            std::string("File ") + name + " failed to be read");
    }
    r->drop();
    // The ray traced shaders are only used when ray query is supported, they
    // need the mesh textures as a runtime array which can't be compiled
    // without descriptor indexing (V3DV, lavapipe...), so skip them instead
    // of logging their errors at each start, getShader() reports them missing
    // if they are ever used. Ray query support doesn't change after the
    // device is created.
    if (!GEVulkanFeatures::supportsRayQuery() &&
        shader_data.find("#extension GL_EXT_ray_query") != std::string::npos)
        return std::vector<uint32_t>();
    using namespace GEVulkanShaderManager;
    if (set_reload_data)
    {
        g_reload_lock.lock();
        if (shader_data.find("subpassInput") != std::string::npos)
        {
            g_shader_reload_groups[GVSRT_DEFERRED_SPLIT].emplace_back(kind,
                name);
        }
        else if (shader_data.find("PBR_ENABLED") != std::string::npos ||
            shader_data.find("utils/sample_mesh_texture.glsl") !=
            std::string::npos)
        {
            g_shader_reload_groups[GVSRT_MESH_SHADER].emplace_back(kind, name);
        }
        g_reload_lock.unlock();
    }
    // The keywords of ray query (rayQueryEXT) need GLSL 4.60
    const std::string version_450 = "#version 450";
    if (shader_data.find("GL_EXT_ray_query") != std::string::npos &&
        g_predefines.compare(0, version_450.size(), version_450) == 0)
    {
        shader_data = "#version 460" +
            g_predefines.substr(version_450.size()) + shader_data;
    }
    else
        shader_data = g_predefines + shader_data;

    struct ShadercResources
    {
        shaderc_compiler_t compiler;
        shaderc_compile_options_t options;
        shaderc_compilation_result_t result;

        ShadercResources()
        {
            compiler = shaderc_compiler_initialize();
            options = shaderc_compile_options_initialize();
            result = NULL;
        }

        ~ShadercResources()
        {
            if (result)
                shaderc_result_release(result);
            if (options)
                shaderc_compile_options_release(options);
            if (compiler)
                shaderc_compiler_release(compiler);
        }
    };

    ShadercResources res;
    // Ray query needs SPIR-V 1.4 (Vulkan 1.2), only for the shaders using it
    if (shader_data.find("GL_EXT_ray_query") != std::string::npos)
    {
        shaderc_compile_options_set_target_env(res.options,
            shaderc_target_env_vulkan, shaderc_env_version_vulkan_1_2);
    }
    // Subgroup operations need SPIR-V 1.3 (Vulkan 1.1), only for the shaders
    // using them when they are supported (else SUBGROUP_BALLOT isn't defined
    // and they don't)
    else if (GEVulkanFeatures::supportsSubgroupBallot() &&
        shader_data.find("GL_KHR_shader_subgroup") != std::string::npos)
    {
        shaderc_compile_options_set_target_env(res.options,
            shaderc_target_env_vulkan, shaderc_env_version_vulkan_1_1);
    }
    if (kind == shaderc_compute_shader && name.compare(0, 10, "surfel_gi_") == 0)
        shaderc_compile_options_set_optimization_level(res.options, shaderc_optimization_level_performance);
    struct FileIncluder
    {
        std::vector<std::string> m_shader_fullpath;
        std::vector<std::string> m_shader_data;
    };
    FileIncluder includer;
    shaderc_compile_options_set_include_callbacks(res.options,
        [](void* user_data, const char* requested_source, int type,
           const char* requesting_source, size_t include_depth)
           ->shaderc_include_result*
        {
            if (type != shaderc_include_type_relative)
                return showError("Only relative included supported");

            std::string path = requesting_source;
            size_t pos = path.find_last_of('/');
            if (pos == std::string::npos)
                pos = path.find_last_of('\\');
            if (pos == std::string::npos)
                return showError(std::string("Invalid path: ") + path);

            FileIncluder* includer = (FileIncluder*)user_data;
            includer->m_shader_fullpath.push_back(std::string());
            std::string& shader_fullpath = includer->m_shader_fullpath.back();
            shader_fullpath = path.substr(0, pos) + '/' + requested_source;
            irr::io::IReadFile* r =
                irr::io::createReadFile(shader_fullpath.c_str());
            if (!r)
            {
                return showError(std::string("Include file ") +
                    shader_fullpath + " is missing");
            }

            includer->m_shader_data.push_back(std::string());
            std::string& shader_data = includer->m_shader_data.back();
            shader_data.resize(r->getSize());
            int nb_read = 0;
            if ((nb_read = r->read(&shader_data[0], r->getSize())) !=
                r->getSize())
            {
                r->drop();
                return showError(std::string("Include file ") +
                    requested_source + " failed to be read");
            }
            r->drop();

            shaderc_include_result* result = new shaderc_include_result;
            result->source_name = shader_fullpath.c_str();
            result->source_name_length = shader_fullpath.size();
            result->content = shader_data.c_str();
            result->content_length = shader_data.size();
            result->user_data = NULL;

            return result;
        },
        [](void* user_data, shaderc_include_result* include_result)
        {
            delete static_cast<std::string*>(include_result->user_data);
            delete include_result;
        }, &includer);

    res.result = shaderc_compile_into_spv(res.compiler,
        shader_data.c_str(), shader_data.size(), kind, shader_fullpath.c_str(),
        "main", res.options);
    shaderc_compilation_status status =
        shaderc_result_get_compilation_status(res.result);
    if (status != shaderc_compilation_status_success)
        throw std::runtime_error(shaderc_result_get_error_message(res.result));

    const uint32_t* byte_code =
        (const uint32_t*)shaderc_result_get_bytes(res.result);
    size_t byte_code_size = shaderc_result_get_length(res.result);
    std::vector<uint32_t> spirv(
        byte_code, byte_code + byte_code_size / sizeof(uint32_t));
    return spirv;
#endif
}   // compileShader
}   // namespace Private

// ============================================================================
void GEVulkanShaderManager::init(GEVulkanDriver* vk)
{
    g_vk = vk;
    g_file_system = vk->getFileSystem();
    loadAllShaders();
}   // init

// ----------------------------------------------------------------------------
void GEVulkanShaderManager::destroy()
{
    g_shaders.clear();
    g_vk = NULL;
    g_file_system = NULL;
}   // destroy

// ----------------------------------------------------------------------------
void GEVulkanShaderManager::loadAllShaders(const std::string& match_filename)
{
#ifndef DISABLE_SHADERC
    Private::updatePredefines();
    irr::io::IFileList* files = g_file_system->createFileList(
        getShaderFolder().c_str());
    for (unsigned i = 0; i < files->getFileCount(); i++)
    {
        if (files->isDirectory(i))
            continue;
        std::string filename = files->getFileName(i).c_str();
        if (!match_filename.empty() &&
            filename.find(match_filename) == std::string::npos)
            continue;
        std::string ext = filename.substr(filename.find_last_of(".") + 1);
        shaderc_shader_kind kind;
        if (ext == "vert")
            kind = shaderc_vertex_shader;
        else if (ext == "frag")
            kind = shaderc_fragment_shader;
        else if (ext == "comp")
            kind = shaderc_compute_shader;
        else if (ext == "tesc")
            kind = shaderc_tess_control_shader;
        else if (ext == "tese")
            kind = shaderc_tess_evaluation_shader;
        else
            continue;
        // Reuse the holder when reloading, so a shader failed to compile
        // (typo...) keeps its previous working version instead of being gone
        auto& slot = g_shaders[filename];
        if (!slot)
            slot = std::unique_ptr<ShaderHolder>(new ShaderHolder);
        auto holder = slot.get();
        holder->m_lock.lock();
        GEVulkanCommandLoader::addMultiThreadingCommand(
            [holder, kind, filename]()
            {
                try
                {
                    std::vector<uint32_t> spirv = Private::compileShader(kind,
                        filename, true/*set_reload_data*/);
                    // Pipelines already created from the old module retain
                    // their shader code, so the module can be destroyed here
                    if (holder->m_shader_module != VK_NULL_HANDLE)
                    {
                        vkDestroyShaderModule(g_vk->getDevice(),
                            holder->m_shader_module, NULL);
                        holder->m_shader_module = VK_NULL_HANDLE;
                    }
                    holder->m_spirv.swap(spirv);
                }
                catch (std::exception& e)
                {
                    GE::logMessage(GE::GLL_ERROR, "%s", e.what());
                    if (holder->m_shader_module != VK_NULL_HANDLE ||
                        !holder->m_spirv.empty())
                    {
                        GE::logMessage(GE::GLL_ERROR,
                            "Keeping the previous version of %s",
                            filename.c_str());
                    }
                }
                holder->m_lock.unlock();
            });
    }
    files->drop();
#endif
}   // loadAllShaders

// ----------------------------------------------------------------------------
unsigned GEVulkanShaderManager::getSamplerSize()
{
    return g_sampler_size;
}   // getSamplerSize

// ----------------------------------------------------------------------------
unsigned GEVulkanShaderManager::getMeshTextureLayer()
{
    return g_mesh_texture_layer;
}   // getMeshTextureLayer

// ----------------------------------------------------------------------------
VkShaderModule GEVulkanShaderManager::getShader(const std::string& filename)
{
    if (g_shaders.empty())
    {
        throw std::runtime_error(
            "No vulkan shaders compiled, perhaps shaderc is not enabled.");
    }

    auto it = g_shaders.find(filename);
    if (it == g_shaders.end())
    {
        throw std::runtime_error(
            std::string("Missing shader ") + filename);
    }

    ShaderHolder* holder = it->second.get();
    holder->m_lock.lock();
    if (holder->m_shader_module == VK_NULL_HANDLE)
    {
        if (holder->m_spirv.empty())
        {
            holder->m_lock.unlock();
            throw std::runtime_error(
                std::string("Missing shader ") + filename);
        }

        VkShaderModuleCreateInfo create_info = {};
        create_info.sType =
            VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        create_info.pNext = NULL;
        create_info.codeSize =
            holder->m_spirv.size() * sizeof(uint32_t);
        create_info.pCode = holder->m_spirv.data();

        if (vkCreateShaderModule(g_vk->getDevice(), &create_info,
            NULL, &holder->m_shader_module) != VK_SUCCESS)
        {
            holder->m_lock.unlock();

            throw std::runtime_error(
                std::string("vkCreateShaderModule failed for ") +
                filename);
        }

        // The SPIR-V is no longer needed after module creation.
        std::vector<uint32_t>().swap(holder->m_spirv);
    }

    VkShaderModule shader_module = holder->m_shader_module;
    holder->m_lock.unlock();
    return shader_module;
}   // getShader

// ----------------------------------------------------------------------------
void GEVulkanShaderManager::reloadShaders(bool pbr_changed,
                                          bool deferred_split_changed)
{
#ifndef DISABLE_SHADERC
    if (!pbr_changed && !deferred_split_changed)
        return;

    Private::updatePredefines();
    for (unsigned i = GVSRT_MESH_SHADER; i < GVSRT_COUNT; i++)
    {
        if (i == GVSRT_MESH_SHADER && !pbr_changed)
            continue;
        if (i == GVSRT_DEFERRED_SPLIT && !deferred_split_changed)
            continue;
        auto& shaders = GEVulkanShaderManager::g_shader_reload_groups[i];
        for (auto& p : shaders)
        {
            const shaderc_shader_kind kind = p.first;
            const std::string filename = p.second;
            ShaderHolder* holder = g_shaders.at(p.second).get();
            holder->m_lock.lock();
            GEVulkanCommandLoader::addMultiThreadingCommand(
                [holder, kind, filename]()
                {
                    try
                    {
                        std::vector<uint32_t> spirv = Private::compileShader(
                                kind, filename, false/*set_reload_data*/);

                        // Pipelines already created from the old module
                        // retain their shader code, so the module itself
                        // can be destroyed here.
                        if (holder->m_shader_module != VK_NULL_HANDLE)
                        {
                            vkDestroyShaderModule(g_vk->getDevice(),
                                holder->m_shader_module, NULL);
                            holder->m_shader_module = VK_NULL_HANDLE;
                        }
                        holder->m_spirv.swap(spirv);
                    }
                    catch (std::exception& e)
                    {
                        GE::logMessage(GE::GLL_ERROR, "%s", e.what());
                    }
                    holder->m_lock.unlock();
                });
        }
    }
#endif
}   // reloadShaders

}
