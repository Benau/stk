#ifndef HEADER_GE_VULKAN_SCENE_MANAGER_HPP
#define HEADER_GE_VULKAN_SCENE_MANAGER_HPP

#include "../source/Irrlicht/CSceneManager.h"
#include <memory>
#include <vector>

namespace GE
{
class GEVulkanCamera;
class GEVulkanCameraSceneNode;
class GEVulkanDrawCall;
class GEVulkanDriver;
class GEVulkanStaticSceneManager;
enum GEAutoDeferredType : unsigned;

struct GEVulkanDrawEntry;
struct GEVulkanTargetGroup;

class GEVulkanSceneManager : public irr::scene::CSceneManager
{
    friend class GEVulkanStaticSceneManager;
private:
    unsigned m_pointlight_count, m_spotlight_count, m_displace_count;

    std::vector<std::unique_ptr<GEVulkanTargetGroup> > m_groups;

    // Groups which are used in this frame, in the order of the first drawAll()
    std::vector<GEVulkanTargetGroup*> m_frame_groups;

    GEVulkanTargetGroup* m_current_group;

    GEVulkanDrawEntry* m_current_entry;

    // The time of the animations when it's not the current one, so all the
    // drawAll of a frame (the eyes of the stereo output) show the same pose
    bool m_has_animation_time;
    irr::u32 m_animation_time;
    std::unique_ptr<GEVulkanStaticSceneManager> m_static_scene;

    // ------------------------------------------------------------------------
    GEVulkanDrawEntry* acquireEntry(GEVulkanDriver* vk);
    // ------------------------------------------------------------------------
    void resetDetectDeferred()
    {
        m_pointlight_count = m_spotlight_count = m_displace_count = 0;
    }
    // ------------------------------------------------------------------------
    GEAutoDeferredType getDetectDeferredResult() const;
    // ------------------------------------------------------------------------
    void detectDeferred(irr::scene::ISceneNode* node);
public:
    // ------------------------------------------------------------------------
    GEVulkanSceneManager(irr::video::IVideoDriver* driver,
                         irr::io::IFileSystem* fs,
                         irr::gui::ICursorControl* cursor_control,
                         irr::gui::IGUIEnvironment* gui_environment);
    // ------------------------------------------------------------------------
    ~GEVulkanSceneManager();
    // ------------------------------------------------------------------------
    /** Every drawAll animates the nodes with this time (milliseconds, same
     *  clock as os::Timer::getTime()) until useCurrentAnimationTime(): an
     *  animation moves by the time since the last animation of the node, so
     *  with the current time the second view of a frame would be later than
     *  the first one. */
    void setAnimationTime(irr::u32 time_ms)
    {
        m_has_animation_time = true;
        m_animation_time = time_ms;
    }
    // ------------------------------------------------------------------------
    void useCurrentAnimationTime() { m_has_animation_time = false; }
    // ------------------------------------------------------------------------
    void splitStaticScene(bool gpu_draws);
    // ------------------------------------------------------------------------
    void releaseStaticScene();
    // ------------------------------------------------------------------------
    void makeNodeDynamic(irr::scene::ISceneNode* node);
    // ------------------------------------------------------------------------
    GEVulkanStaticSceneManager* getStaticScene() const
                                               { return m_static_scene.get(); }
    // ------------------------------------------------------------------------
    virtual irr::scene::ICameraSceneNode* addCameraSceneNode(
        irr::scene::ISceneNode* parent = 0,
        const irr::core::vector3df& position = irr::core::vector3df(0, 0, 0),
        const irr::core::vector3df& lookat = irr::core::vector3df(0, 0, 100),
        irr::s32 id = -1, bool make_active = true);
    // ------------------------------------------------------------------------
    virtual irr::scene::IAnimatedMeshSceneNode* addAnimatedMeshSceneNode(
        irr::scene::IAnimatedMesh* mesh, irr::scene::ISceneNode* parent = NULL,
        irr::s32 id = -1,
        const irr::core::vector3df& position = irr::core::vector3df(0, 0, 0),
        const irr::core::vector3df& rotation = irr::core::vector3df(0, 0, 0),
        const irr::core::vector3df& scale = irr::core::vector3df(1.0f, 1.0f, 1.0f),
        bool alsoAddIfMeshPointerZero = false);
    // ------------------------------------------------------------------------
    virtual irr::scene::IMeshSceneNode* addMeshSceneNode(irr::scene::IMesh* mesh,
        irr::scene::ISceneNode* parent = NULL, irr::s32 id = -1,
        const irr::core::vector3df& position = irr::core::vector3df(0, 0, 0),
        const irr::core::vector3df& rotation = irr::core::vector3df(0, 0, 0),
        const irr::core::vector3df& scale = irr::core::vector3df(1.0f, 1.0f, 1.0f),
        bool alsoAddIfMeshPointerZero = false);
    // ------------------------------------------------------------------------
    virtual void clear();
    // ------------------------------------------------------------------------
    virtual void drawAll(irr::u32 flags = 0xFFFFFFFF);
    // ------------------------------------------------------------------------
    virtual irr::u32 registerNodeForRendering(irr::scene::ISceneNode* node,
        irr::scene::E_SCENE_NODE_RENDER_PASS pass = irr::scene::ESNRP_AUTOMATIC);
    // ------------------------------------------------------------------------
    // Check if the (GEConfig) deferred type should be changed by the nodes of
    // the scene, it's called when a camera is created
    void detectAutoDeferred();
    // ------------------------------------------------------------------------
    // Groups which have draw calls in the current frame, GEVulkanDriver
    // renders them (the group of the default framebuffer is the last one) in
    // buildCommandBuffers
    std::vector<GEVulkanTargetGroup*>& getFrameGroups()
                                                     { return m_frame_groups; }
    // ------------------------------------------------------------------------
    // Called at the end of every frame by GEVulkanDriver, groups which are not
    // used for long or have deleted targets will be removed
    void endFrame(GEVulkanDriver* vk);
    // ------------------------------------------------------------------------
    // Destroy all draw calls, they will be created again when needed
    void resetDrawCalls();
    // ------------------------------------------------------------------------
    irr::scene::ILightSceneNode* getSunNode(irr::scene::ISceneNode* node);
    // ------------------------------------------------------------------------
    irr::scene::ISceneNode* getSkyBoxNode(irr::scene::ISceneNode* node);
    // ------------------------------------------------------------------------
    GEVulkanDrawCall* getActiveDrawCall() const;
    // ------------------------------------------------------------------------
    void initPipelineCache();
};   // GEVulkanSceneManager

}

#endif
