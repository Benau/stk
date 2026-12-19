#ifndef HEADER_GE_VULKAN_RT_SCENE_HPP
#define HEADER_GE_VULKAN_RT_SCENE_HPP

#include "ge_vma.hpp"
#include "vulkan_wrapper.h"
#include "vector3d.h"

namespace irr { namespace scene { class ISceneNode; } }

#include <cstdint>
#include <map>
#include <memory>
#include <unordered_map>
#include <vector>

namespace irr
{
    namespace scene { class IMesh; class ISceneNode; }
}

namespace GE
{
class GEVulkanDriver;
class GEVulkanStaticSceneManager;
class GEVulkanDynamicBuffer;
class GEVulkanMeshCache;
class GESPMBuffer;

// Shading of a ray hit, shared with RT_SHADING_* in the ray traced shaders
enum GERTShadingType : uint32_t
{
    GRTST_SOLID = 0,
    GRTST_NORMALMAP = 1,
    GRTST_DECAL = 2,
    GRTST_SPLATTING = 3,
    GRTST_ALPHATEST = 4,
    GRTST_UNLIT = 5,
    GRTST_GRASS = 6,
};

// Vertex of the ray traced scene (world space, 32 bytes), the same layout as
// the vertex of the mesh cache (S3DVertexSkinnedMesh without the joints and
// weights), so the shaders read the vertices of the baked and skinned
// geometries and the ones of the mesh cache the same way. The position is read
// by the acceleration structure build so it must be the first 3 floats
struct GERTVertex
{
    float m_position[3];
    // A2B10G10R10 snorm, x is the lowest bits
    uint32_t m_normal;
    // SColor of the vertex (ARGB)
    uint32_t m_color;
    // 2 half floats, same layout as packHalf2x16
    uint32_t m_uv;
    // The second uv (decal and splatting maps), same layout as m_uv
    uint32_t m_uv_two;
    // Same layout as m_normal, w is the sign of the bitangent
    uint32_t m_tangent;
};

// Per geometry data of the acceleration structure, indexed by the geometry
// index of a ray hit. Offsets are in units of GERTVertex and uint32_t.
struct GERTGeometry
{
    uint32_t m_vertex_offset;
    uint32_t m_index_offset;
    // Slot of the mesh texture descriptor, layers are at
    // m_material_id * TOTAL_MESH_TEXTURE_LAYER
    uint32_t m_material_id;
    // GERTShadingType
    uint32_t m_shading_type;
    float m_uv_shift[2];
    float m_hue;
    // SColor of the custom vertex color of the render info
    uint32_t m_vertex_color;
    // GERTGeometryFlag
    uint32_t m_flags;
    uint32_t m_owner;
    uint32_t m_surfel_gi_vertex_color;
    uint32_t m_deformed_position_word = UINT32_MAX;
    alignas(16) float m_transform[3][4];
    uint32_t m_surfel_gi_uv_bounds[4];
    // xyz: world bounds min, w: GI influence weight in [0, 1] (attenuated for fast movers/rotators)
    alignas(16) float m_bounds_min[4];
    alignas(16) float m_bounds_max[4];
    alignas(16) float m_draw_rotation[4];
};
static_assert(sizeof(GERTGeometry) == 160, "RT geometry shader stride");

// Mask of the instances of the TLAS, the static BLAS and the instances of the
// dynamic nodes have their own bit, so a ray can see only the static scene
// (the global illumination of GEVulkanSurfelGI), the other passes use 0xFF.
// Same as RT_MASK_* of utils/rt_scene.glsl
enum GERTInstanceMask : uint32_t
{
    GRTIM_STATIC = 1,
    GRTIM_DYNAMIC = 2
};

enum GERTGeometryFlag : uint32_t
{
    // The vertices are in the mesh cache of the driver (m_vertex_offset is a
    // vertex index of GEVulkanMeshCache), not in the data buffer
    GRTGF_CACHE_VERTEX = 1,
    // The indices are 16 bit ones in the mesh cache (m_index_offset is a
    // 16 bit index from the start of the mesh cache buffer)
    GRTGF_CACHE_INDEX = 2,
    GRTGF_STATIC = 4,
    // Low swaying ground grass (tufts or track-wide vertical blade strips)
    GRTGF_GROUND_GRASS = 8
};

// All the static nodes (those with GRTT_STATIC in the render info of the
// materials) are joined into a single bottom level acceleration structure of
// world space triangles, which is shared by all cameras. The scene should be
// built after the nodes are added and cleared before the scene is cleared.
//
// The nodes with the grass material (grass.vert moves the vertices by the wind)
// are never in the static BLAS. If GERayTracingConfig::m_grass and
// GERayTracingConfig::m_dynamic_objects are true (the grass is found every frame
// by the same walk of the dynamic nodes) every node with any GRTT_ type but
// GRTT_NONE is a TLAS instance of the BLAS of its mesh, which has the vertices in
// the model space, moved by the wind in the model space like grass.vert does
// (grass_wind.glsl). A compute shader (grass_rt.comp) writes the positions of
// the unique grass meshes into the data buffer once a frame and the BLAS of each
// is updated (refit), all the nodes using a mesh share them, so the number of
// instances is not related to the vertices. The instances with the same mesh and
// the same material share their GERTGeometry
//
// If GERayTracingConfig::m_dynamic_objects is true (and the mesh cache of the
// driver is used, GEVulkanFeatures::supportsBaseVertexRendering), the nodes with
// GRTT_DYNAMIC (and no skinning) are found every frame (update), each unique
// mesh of them has its own BLAS in the model space, which is built from the
// vertices and indices of the mesh cache (no copy of them, the shader reads
// them there too). It's created once when it's first seen, and destroyed some
// frames after the last node using it is gone, so a node which is added,
// removed or uses another mesh by setMesh only changes the instances. Every
// node is an instance of it in the TLAS with its transform. The TLAS is built
// every frame the instances changed. When the mesh cache is created again (a
// mesh is added or removed) all of them are created again, as the offsets and
// the buffer are new
//
// The nodes with GRTT_DYNAMIC and skinning (animated meshes) are all joined in
// a single BLAS of world space triangles with a geometry for each of their
// mesh buffers (so a duplicated mesh is animated separately), which is a TLAS
// instance too. Every frame the joint matrices of the nodes are written to a
// buffer of the scene (GEVulkanAnimatedMeshSceneNode::getSkinningMatrices,
// like the raster pass does for its draw call), a compute shader
// (skin_rt.comp) skins the bind pose vertices of the mesh cache with them, and
// the BLAS is updated (refit). If the set of the geometries changes, a new BLAS
// is created and built instead
class GEVulkanRTScene
{
public:
    enum
    {
        // Instances of a TLAS, the first one is the static BLAS
        MAX_INSTANCES = 2048,
        // GERTGeometry of all the dynamic instances of a frame, after the
        // ones of the static BLAS
        MAX_DYNAMIC_GEOMETRIES = 2048,
        // The skinned (world space) vertices of the skinned BLAS (and of the
        // one it replaces for some frames) and the positions of the BLAS of the
        // grass meshes, after the data of the static BLAS in the data buffer
        SKIN_DATA_BYTES = 4 * 1024 * 1024,
        // Joint matrices of all the skinned nodes of a frame
        MAX_SKINNING_MATRICES = 1024
    };
private:
    GEVulkanDriver* m_vk;

    // Vertices (GERTVertex) followed by indices (uint32_t) of all geometries
    VkBuffer m_data_buffer;

    VmaAllocation m_data_memory;

    VkDeviceSize m_surfel_gi_material_offset;

    // Where the (mutable) GERTGeometry of a geometry comes from, the order is
    // the one of the geometries of the BLAS
    struct GeometrySource
    {
        // Grabbed, so it's valid until clear()
        irr::scene::ISceneNode* m_node;
        unsigned m_material_index;
    };

    std::vector<GeometrySource> m_geometry_sources;

    std::vector<irr::scene::ISceneNode*> m_static_material_nodes;

    // GERTGeometry array, one host visible buffer per getCurrentBufferIdx()
    // (frames in flight + 1) so it's written directly without any barrier or
    // fence, like the ObjectData of GEVulkanDrawCall::generate
    std::unique_ptr<GEVulkanDynamicBuffer> m_geometry_data;

    // Set 0 of the ray traced pass: the TLAS, the data buffer and the geometry
    // buffer (see solid_reflection_rt.comp), one for each buffer of
    // m_geometry_data and updated after the scene is built
    VkDescriptorSetLayout m_descriptor_layout;

    VkDescriptorPool m_descriptor_pool;

    std::vector<VkDescriptorSet> m_descriptor_sets;

    struct StaticPart
    {
        uint32_t m_first, m_count;
        VkTransformMatrixKHR m_transform;
        VkBuffer m_buffer;
        VmaAllocation m_memory;
        VkAccelerationStructureKHR m_handle;
    };
    std::vector<StaticPart> m_static_parts;
    std::vector<VkAccelerationStructureInstanceKHR> m_static_instances;
    bool partitionStaticMeshes(std::vector<GERTVertex>& vertices,
        std::vector<uint32_t>& indices, std::vector<GERTGeometry>& infos,
        std::vector<std::pair<uint32_t, uint32_t> >& counts);

    // The top level acceleration structure of a buffer index (frames in
    // flight + 1 of them, same as m_geometry_data), with the host visible
    // buffer of its VkAccelerationStructureInstanceKHR array which is written
    // directly (never read) before the fence is waited, so a frame never
    // touches what the gpu is still reading
    struct GrassBLAS;

    struct TopLevel
    {
        VkBuffer m_instance_buffer;
        VmaAllocation m_instance_memory;
        void* m_instance_mapped;
        VkBuffer m_tlas_buffer;
        VmaAllocation m_tlas_memory;
        VkAccelerationStructureKHR m_tlas;
        // Scratch of the builds recorded for this index (the TLAS and the
        // new BLAS), grown when needed
        VkBuffer m_scratch_buffer;
        VmaAllocation m_scratch_memory;
        VkDeviceSize m_scratch_size;
        VkDeviceAddress m_scratch_address;
        // Instances written to m_instance_buffer
        uint32_t m_instance_count;
        uint32_t m_active_geometries = 0;
        // Only static BLAS instances are in the instance buffer.
        bool m_instance_static;
        // The TLAS has to be built again with the instance buffer
        bool m_dirty;
        // GEVulkanMeshCache::getUpdateCount of the mesh cache buffer in the
        // descriptor set of this index
        uint64_t m_cache_version;
        // What skin_rt.comp does for this index (the skinned BLAS is updated)
        struct SkinDispatch
        {
            // Same as the absolute transformation of the node
            float m_world[16];
            float m_rotation[4];
            // The first joint matrix of the node in m_skinning_data
            int m_skinning_offset;
        };
        bool m_skin_active;
        std::vector<SkinDispatch> m_skin_dispatches;
        // The BLAS of the grass meshes used by the instances of this index,
        // they are skinned (wind) and updated before the TLAS is built
        std::vector<GrassBLAS*> m_grass_updates;
        // ------------------------------------------------------------------
        TopLevel()
        {
            m_scratch_buffer = VK_NULL_HANDLE;
            m_scratch_memory = VK_NULL_HANDLE;
            m_scratch_size = 0;
            m_scratch_address = 0;
            m_instance_count = 1;
            m_instance_static = true;
            m_dirty = false;
            m_cache_version = 0;
            m_skin_active = false;
            m_instance_buffer = VK_NULL_HANDLE;
            m_instance_memory = VK_NULL_HANDLE;
            m_instance_mapped = NULL;
            m_tlas_buffer = VK_NULL_HANDLE;
            m_tlas_memory = VK_NULL_HANDLE;
            m_tlas = VK_NULL_HANDLE;
        }
    };

    std::vector<TopLevel> m_top_levels;

    // Number of instances the instance buffers and the TLAS can hold
    uint32_t m_instance_capacity;

    // The scratch size of building a TLAS with m_instance_capacity instances
    VkDeviceSize m_tlas_scratch_size;

    // Model space BLAS of a mesh, only the geometries (mesh buffers) in
    // m_buffer_mask are in it, the same mesh used with other materials is
    // another one. The mesh is not grabbed, they are all destroyed when the
    // mesh cache changes (which is when a mesh is gone)
    struct MeshKey
    {
        irr::scene::IMesh* m_mesh;
        uint64_t m_buffer_mask;
        bool operator<(const MeshKey& o) const
        {
            return m_mesh != o.m_mesh ? m_mesh < o.m_mesh :
                m_buffer_mask < o.m_buffer_mask;
        }
    };

    struct MeshBLAS
    {
        // The baked fields (offsets in the mesh cache, shading type and flags)
        // of each geometry
        std::vector<GERTGeometry> m_infos;
        std::vector<VkAccelerationStructureGeometryKHR> m_as_geometries;
        std::vector<VkAccelerationStructureBuildRangeInfoKHR> m_as_ranges;
        VkDeviceSize m_build_scratch_size;
        VkBuffer m_blas_buffer;
        VmaAllocation m_blas_memory;
        VkAccelerationStructureKHR m_blas;
        VkDeviceAddress m_address;
        uint64_t m_last_used_frame;
        // ------------------------------------------------------------------
        MeshBLAS()
        {
            m_build_scratch_size = 0;
            m_blas_buffer = VK_NULL_HANDLE;
            m_blas_memory = VK_NULL_HANDLE;
            m_blas = VK_NULL_HANDLE;
            m_address = 0;
            m_last_used_frame = 0;
        }
    };

    std::map<MeshKey, std::unique_ptr<MeshBLAS> > m_mesh_blas;

    // The skinned geometries of a frame in a single BLAS. The set is a list of
    // mesh buffers (the same one can be in it many times, for many nodes), a
    // different list is another set
    struct SkinSet
    {
        // Not grabbed, a mesh is not gone without the mesh cache changed
        std::vector<GESPMBuffer*> m_buffers;
        // The baked fields (offsets, shading type, flags) of each geometry
        std::vector<GERTGeometry> m_infos;
        // Of each geometry: the first word in the mesh cache of the bind pose
        // vertices (position, normal, color, uv) and of the joints and
        // weights, the first word in the data buffer of the output vertices
        // (GERTVertex), and the vertex count
        std::vector<uint32_t> m_source_words;
        std::vector<uint32_t> m_skin_words;
        std::vector<uint32_t> m_dst_words;
        std::vector<uint32_t> m_vertex_counts;
        std::vector<VkAccelerationStructureGeometryKHR> m_as_geometries;
        std::vector<VkAccelerationStructureBuildRangeInfoKHR> m_as_ranges;
        VkDeviceSize m_scratch_size;
        VmaVirtualAllocation m_allocation;
        VkBuffer m_blas_buffer;
        VmaAllocation m_blas_memory;
        VkAccelerationStructureKHR m_blas;
        VkDeviceAddress m_address;
        // Built once, then updated
        bool m_built;
        uint64_t m_last_used_frame;
        // ------------------------------------------------------------------
        SkinSet()
        {
            m_scratch_size = 0;
            m_allocation = VK_NULL_HANDLE;
            m_blas_buffer = VK_NULL_HANDLE;
            m_blas_memory = VK_NULL_HANDLE;
            m_blas = VK_NULL_HANDLE;
            m_address = 0;
            m_built = false;
            m_last_used_frame = 0;
        }
    };

    std::unique_ptr<SkinSet> m_skin_set;

    // Model space BLAS of the mesh with the grass material, only the geometries
    // (mesh buffers) in m_buffer_mask are in it (same key as MeshBLAS). The
    // positions of the vertices are the output of grass_rt.comp (3 words, the
    // wind is applied) in the data buffer, the rest of the vertex and the
    // indices are the ones of the mesh cache, so it's updated every frame it's
    // used. The mesh is not grabbed, they are all destroyed when the mesh cache
    // changes
    struct GrassBLAS
    {
        // The baked fields (offsets in the mesh cache, shading type and flags)
        // of each geometry
        std::vector<GERTGeometry> m_infos;
        std::vector<VkAccelerationStructureGeometryKHR> m_as_geometries;
        std::vector<VkAccelerationStructureBuildRangeInfoKHR> m_as_ranges;
        // Of each geometry: the first word of the vertices in the mesh cache,
        // the first word of the output positions in the data buffer, and the
        // vertex count
        std::vector<uint32_t> m_source_words;
        std::vector<uint32_t> m_dst_words;
        std::vector<uint32_t> m_vertex_counts;
        // The bigger of the build and the update
        VkDeviceSize m_scratch_size;
        VmaVirtualAllocation m_allocation;
        VkBuffer m_blas_buffer;
        VmaAllocation m_blas_memory;
        VkAccelerationStructureKHR m_blas;
        VkDeviceAddress m_address;
        // Built once, then updated
        bool m_built;
        uint64_t m_last_used_frame;
        // The frame it's in the list of the updates of a TopLevel
        uint64_t m_listed_frame;
        // ------------------------------------------------------------------
        GrassBLAS()
        {
            m_scratch_size = 0;
            m_allocation = VK_NULL_HANDLE;
            m_blas_buffer = VK_NULL_HANDLE;
            m_blas_memory = VK_NULL_HANDLE;
            m_blas = VK_NULL_HANDLE;
            m_address = 0;
            m_built = false;
            m_last_used_frame = 0;
            m_listed_frame = 0;
        }
    };

    std::map<MeshKey, std::unique_ptr<GrassBLAS> > m_grass_blas;

    // Compute pipeline of grass_rt.comp, it uses the descriptor sets and the
    // pipeline layout of the skin one (see createGrassPipeline)
    VkPipeline m_grass_pipeline;

    bool m_grass_pipeline_failed;

    // Replaced sets, destroyed when the frames which can use them are done
    std::vector<std::unique_ptr<SkinSet> > m_retired_skin_sets;

    // The output vertices of the sets, after the static data in the data buffer
    VkDeviceSize m_skin_region_offset;

    VmaVirtualBlock m_skin_block;

    // The joint matrices of the skinned nodes, one host buffer for each buffer
    // index (written directly, like the geometries), the first matrix is the
    // identity as in the one of the draw calls (a joint with a negative index)
    std::unique_ptr<GEVulkanDynamicBuffer> m_skinning_data;

    // The buffers of the last set which can't be created, not to try it
    // again every frame
    std::vector<GESPMBuffer*> m_skin_failed_buffers;

    // Compute pipeline of skin_rt.comp, created when it's first needed
    VkDescriptorSetLayout m_skin_layout;

    VkDescriptorPool m_skin_pool;

    // One for each buffer index (the skinning matrices buffer changes)
    std::vector<VkDescriptorSet> m_skin_descriptor_sets;

    VkPipelineLayout m_skin_pipeline_layout;

    VkPipeline m_skin_pipeline;

    bool m_skin_pipeline_failed;

    // Created but not built (in the next buildTopLevel)
    std::vector<MeshBLAS*> m_pending_blas;

    // GEVulkanMeshCache::getUpdateCount of the mesh cache the BLAS were
    // created with
    uint64_t m_cache_version;

    struct DynamicMotionState
    {
        float m_center[3];
        float m_rotation[4];
        float m_gi_influence;
        uint64_t m_last_frame;
    };
    std::unordered_map<uint32_t, DynamicMotionState> m_dynamic_motion;
    uint64_t m_last_update_ms;

    uint64_t m_frame_counter;

    bool m_warned_dynamic_limit;
    // See getBuiltAlphatest()
    bool m_built_alphatest;

    uint32_t m_geometry_count;

    uint32_t m_triangle_count;

    // Incremented every time the static BLAS is built
    uint32_t m_build_count;

    // ------------------------------------------------------------------------
    // buffer_size is the size of the buffer if it's more than size (the rest is
    // not written)
    bool createDeviceBuffer(const void* data, VkDeviceSize size,
                            VkBufferUsageFlags usage, VkBuffer& buffer,
                            VmaAllocation& memory, VkDeviceSize buffer_size = 0);
    // ------------------------------------------------------------------------
    VkDeviceAddress getAddress(VkBuffer buffer) const;
    // ------------------------------------------------------------------------
    bool createAccelerationStructure(VkAccelerationStructureTypeKHR type,
        VkDeviceSize size, VkBuffer& buffer, VmaAllocation& memory,
        VkAccelerationStructureKHR& as);
    // ------------------------------------------------------------------------
    bool createScratchBuffer(VkDeviceSize size, VkBuffer& buffer,
        VmaAllocation& memory, VkDeviceAddress& aligned_address);
    // ------------------------------------------------------------------------
    // Keep infos (after all offsets are final) and write it to all buffers
    bool createGeometryData(const std::vector<GERTGeometry>& infos);
    // ------------------------------------------------------------------------
    void setupTopLevelBuild(const TopLevel& top_level,
        VkAccelerationStructureGeometryKHR& geometry,
        VkAccelerationStructureBuildGeometryInfoKHR& info) const;
    // ------------------------------------------------------------------------
    MeshBLAS* getMeshBLAS(irr::scene::IMesh* mesh, uint64_t buffer_mask,
                          const std::vector<unsigned>& buffer_indices,
                          const std::vector<uint32_t>& shading_types,
                          GEVulkanMeshCache* mesh_cache);
    // ------------------------------------------------------------------------
    // The mesh cache buffer, or the data buffer which is not read (if there is
    // no mesh cache buffer) for the descriptor set
    VkBuffer getMeshCacheDescriptorBuffer(GEVulkanMeshCache* mesh_cache) const;
    // ------------------------------------------------------------------------
    void writeMeshCacheDescriptor(unsigned buffer_idx,
                                  GEVulkanMeshCache* mesh_cache);
    // ------------------------------------------------------------------------
    void destroyMeshBLAS(MeshBLAS* blas);
    // ------------------------------------------------------------------------
    void destroyUnusedMeshBLAS();
    // ------------------------------------------------------------------------
    bool createSkinPipeline();
    // ------------------------------------------------------------------------
    // Needs the skin pipeline and the skinning data (their set and layout)
    bool createGrassPipeline();
    // ------------------------------------------------------------------------
    // A BLAS which can't be created is also kept (without m_blas), so it's not
    // tried every frame
    GrassBLAS* getGrassBLAS(irr::scene::IMesh* mesh, uint64_t buffer_mask,
                            const std::vector<unsigned>& buffer_indices,
                            GEVulkanMeshCache* mesh_cache);
    // ------------------------------------------------------------------------
    // The device must not use it
    void destroyGrassBLAS(GrassBLAS* blas);
    // ------------------------------------------------------------------------
    // Returns NULL if it can't be created
    std::unique_ptr<SkinSet> createSkinSet(
        const std::vector<GESPMBuffer*>& buffers,
        const std::vector<uint32_t>& shading_types,
        GEVulkanMeshCache* mesh_cache);
    // ------------------------------------------------------------------------
    // The buffer of the joint matrices and its descriptors of the compute
    // shader
    bool createSkinningData();
    // ------------------------------------------------------------------------
    void destroySkinSet(SkinSet* set);
    // ------------------------------------------------------------------------
    void updateDynamicMotion(GERTGeometry& info, float dt, bool snap);
    // ------------------------------------------------------------------------
    void updateDescriptorSet();
    // ------------------------------------------------------------------------
    bool buildAccelerationStructures(
        const std::vector<VkAccelerationStructureGeometryKHR>& geometries,
        const std::vector<VkAccelerationStructureBuildRangeInfoKHR>& ranges);
    // ------------------------------------------------------------------------
    // The instance of the static BLAS (identity, world space triangles, custom
    // index 0 which is the first GERTGeometry of the BLAS)
    VkAccelerationStructureInstanceKHR getStaticInstance(const StaticPart& part) const;
public:
    // ------------------------------------------------------------------------
    GEVulkanRTScene(GEVulkanDriver* vk);
    // ------------------------------------------------------------------------
    ~GEVulkanRTScene();
    // ------------------------------------------------------------------------
    // Collect the static nodes under root and build the scene, it waits for
    // the device so call it when loading, returns true if something was built
    bool build(irr::scene::ISceneNode* root,
               const GEVulkanStaticSceneManager& statics);
    // ------------------------------------------------------------------------
    // Wait for the device and destroy everything
    void clear();
    // ------------------------------------------------------------------------
    // The m_alphatest of GERayTracingConfig when it was built, it has to be
    // built again (clear() then build()) if it's changed
    bool getBuiltAlphatest() const                { return m_built_alphatest; }
    // ------------------------------------------------------------------------
    bool isReady() const
    {
        return !m_top_levels.empty() &&
            m_top_levels[0].m_tlas != VK_NULL_HANDLE;
    }
    // ------------------------------------------------------------------------
    uint32_t getActiveGeometries(unsigned buffer_idx) const
                       { return m_top_levels[buffer_idx].m_active_geometries; }
    VkAccelerationStructureKHR getTLAS(unsigned buffer_idx) const
                                    { return m_top_levels[buffer_idx].m_tlas; }
    // ------------------------------------------------------------------------
    VkDescriptorSetLayout getDescriptorSetLayout() const
                                                { return m_descriptor_layout; }
    // ------------------------------------------------------------------------
    // Valid to bind if isReady(), buffer_idx is GEVulkanDriver::
    // getCurrentBufferIdx() of the frame (update() writes that buffer)
    const VkDescriptorSet* getDescriptorSet(unsigned buffer_idx) const
                                     { return &m_descriptor_sets[buffer_idx]; }
    // ------------------------------------------------------------------------
    VkBuffer getDataBuffer() const                    { return m_data_buffer; }
    // ------------------------------------------------------------------------
    // Once per frame in GEVulkanDriver::endScene before the fence is waited
    // (like GEVulkanDrawCall::generate, so the buffers of
    // GEVulkanDriver::getCurrentBufferIdx() are not used by the gpu), writes
    // directly into the mapped host buffers of this frame:
    // - all GERTGeometry, with the uv shift (texture matrix), hue and custom
    //   vertex color refreshed from the materials of the nodes, so animated
    //   textures and color changes are seen in the reflection
    // - the instances (the static BLAS, one for each node with GRTT_DYNAMIC
    //   found under root, and the skinned BLAS), the BLAS of new meshes and
    //   a new skinned BLAS are created (not built, see buildTopLevel)
    // - the joint matrices of the skinned nodes
    // Static materials are refreshed even when dynamic objects are disabled.
    // cameras are the absolute positions of the cameras of the frame
    void update(irr::scene::ISceneNode* root,
                const GEVulkanStaticSceneManager& statics,
                const std::vector<irr::core::vector3df>& cameras);
    // ------------------------------------------------------------------------
    // Record the skinning and the update of the skinned BLAS, the builds of the
    // new BLAS and the TLAS of the current buffer index if its instances
    // changed in update, outside any render pass and before the ray tracing
    // pass. The TLAS is visible to the fragment shaders after it
    void buildTopLevel(VkCommandBuffer cmd, bool async = false);
    bool needsTopLevel(unsigned index) const { return isReady() && m_top_levels[index].m_dirty; }
    // ------------------------------------------------------------------------
    uint32_t getGeometryCount() const              { return m_geometry_count; }
    // ------------------------------------------------------------------------
    uint32_t getTriangleCount() const              { return m_triangle_count; }
    // ------------------------------------------------------------------------
    // Changes every time the static BLAS is built (a new track), so what is
    // attached to the static scene (the surfels) can be reset
    uint32_t getBuildCount() const                    { return m_build_count; }
};   // GEVulkanRTScene

}

#endif
