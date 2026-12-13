#ifndef __VULKAN_DRIVER_INCLUDED__
#define __VULKAN_DRIVER_INCLUDED__

#include "IrrCompileConfig.h"

#ifdef _IRR_COMPILE_WITH_VULKAN_

#include "vulkan_wrapper.h"
#include "ge_vma.hpp"
#include "SDL_video.h"

#include "../source/Irrlicht/CNullDriver.h"
#include "SIrrCreationParameters.h"
#include "SColor.h"
#include <array>
#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

using namespace irr;
using namespace video;

namespace GE
{
    class GESPM;
    class GEVulkanAttachmentTexture;
    class GEVulkanCamera;
    class GEVulkanCameraSceneNode;
    class GEVulkanDrawCall;
    class GEVulkanDynamicSPMBuffer;
    struct GEVulkanTargetGroup;
    class GEVulkanFBOTexture;
    class GEVulkanFinalChain;
    class GEVulkanStereoComposer;
    class GEVulkanMeshCache;
    class GEVulkanRTScene;
    class GEVulkanScreenShot;
    class GEVulkanSkyBoxRenderer;
    class GEVulkanTextureDescriptor;
    enum GEVulkanSampler : unsigned
    {
        GVS_MIN = 0,
        GVS_NEAREST = GVS_MIN,
        GVS_SKYBOX,
        GVS_3D_MESH_MIPMAP_2,
        GVS_3D_MESH_MIPMAP_4,
        GVS_3D_MESH_MIPMAP_16,
        GVS_2D_RENDER,
        GVS_SHADOW,
        GVS_SHADOW_MAP,
        GVS_COUNT,
    };
    /** How the driver shows more than one view of the same camera (anaglyph
     *  3D and side by side for VR glasses). The views of the eyes are rendered
     *  to different places of the main render target like the views of
     *  a splitscreen, so the render target is as big as all of them
     *  (getStereoTargetSize()), and the driver composes them in the
     *  swapchain image. */
    enum GEStereoMode : unsigned
    {
        GSM_OFF = 0,
        // Every eye is the whole window, the colors of the eyes are mixed
        GSM_ANAGLYPH,
        // Every eye is a rectangle of the window, the gui is drawn into both
        GSM_SIDE_BY_SIDE
    };

    struct GEStereoConfig
    {
        GEStereoMode m_mode = GSM_OFF;
        // Anaglyph only: green-magenta instead of red-cyan
        bool m_green_magenta = false;
        // Side by side only: where the image of every eye is in the window,
        // the origin is the upper left corner, the same rectangles are the
        // place of the views of the eyes in the render target. Anaglyph
        // doesn't use it (the eyes are the whole window)
        core::rect<s32> m_eye_rects[2];
        bool operator==(const GEStereoConfig& o) const
        {
            return m_mode == o.m_mode && m_green_magenta == o.m_green_magenta &&
                (m_mode != GSM_SIDE_BY_SIDE || (m_eye_rects[0] ==
                o.m_eye_rects[0] && m_eye_rects[1] == o.m_eye_rects[1]));
        }
        bool operator!=(const GEStereoConfig& o) const { return !(*this == o); }
    };

    class GEVulkanDriver : public video::CNullDriver
    {
    public:

        //! constructor
        GEVulkanDriver(const SIrrlichtCreationParameters& params, io::IFileSystem* io, SDL_Window* window,
                       IrrlichtDevice* device);

        //! destructor
        virtual ~GEVulkanDriver();

        //! applications must call this method before performing any rendering. returns false if failed.
        virtual bool beginScene(bool backBuffer=true, bool zBuffer=true,
                SColor color=SColor(255,0,0,0),
                const SExposedVideoData& videoData=SExposedVideoData(),
                core::rect<s32>* sourceRect=0);

        //! applications must call this method after performing any rendering. returns false if failed.
        virtual bool endScene();

        //! queries the features of the driver, returns true if feature is available
        virtual bool queryFeature(E_VIDEO_DRIVER_FEATURE feature) const  { return true; }

        //! sets transformation
        virtual void setTransform(E_TRANSFORMATION_STATE state, const core::matrix4& mat) {}

        //! sets a material
        virtual void setMaterial(const SMaterial& material) { Material = material; }

        //! sets a render target
        virtual bool setRenderTarget(video::ITexture* texture,
            bool clearBackBuffer=true, bool clearZBuffer=true,
            SColor color=video::SColor(0,0,0,0));

        //! Sets multiple render targets
        virtual bool setRenderTarget(const core::array<video::IRenderTarget>& texture,
            bool clearBackBuffer=true, bool clearZBuffer=true,
            SColor color=video::SColor(0,0,0,0)) { return true; }

        //! sets a viewport
        virtual void setViewPort(const core::rect<s32>& area);

        //! updates hardware buffer if needed
        virtual bool updateHardwareBuffer(SHWBufferLink *HWBuffer) { return false; }

        //! Create hardware buffer from mesh
        virtual SHWBufferLink *createHardwareBuffer(const scene::IMeshBuffer* mb) { return NULL; }

        //! Delete hardware buffer (only some drivers can)
        virtual void deleteHardwareBuffer(SHWBufferLink *HWBuffer) {}

        //! Draw hardware buffer
        virtual void drawHardwareBuffer(SHWBufferLink *HWBuffer) {}

        //! Create occlusion query.
        /** Use node for identification and mesh for occlusion test. */
        virtual void addOcclusionQuery(scene::ISceneNode* node,
                const scene::IMesh* mesh=0) {}

        //! Remove occlusion query.
        virtual void removeOcclusionQuery(scene::ISceneNode* node) {}

        //! Run occlusion query. Draws mesh stored in query.
        /** If the mesh shall not be rendered visible, use
        overrideMaterial to disable the color and depth buffer. */
        virtual void runOcclusionQuery(scene::ISceneNode* node, bool visible=false) {}

        //! Update occlusion query. Retrieves results from GPU.
        /** If the query shall not block, set the flag to false.
        Update might not occur in this case, though */
        virtual void updateOcclusionQuery(scene::ISceneNode* node, bool block=true) {}

        //! Return query result.
        /** Return value is the number of visible pixels/fragments.
        The value is a safe approximation, i.e. can be larger then the
        actual value of pixels. */
        virtual u32 getOcclusionQueryResult(scene::ISceneNode* node) const { return 0; }

        //! draws a vertex primitive list
        virtual void drawVertexPrimitiveList(const void* vertices, u32 vertexCount,
                const void* indexList, u32 primitiveCount,
                E_VERTEX_TYPE vType, scene::E_PRIMITIVE_TYPE pType,
                E_INDEX_TYPE iType) {}

        //! draws a vertex primitive list in 2d
        virtual void draw2DVertexPrimitiveList(const void* vertices, u32 vertexCount,
                const void* indexList, u32 primitiveCount,
                E_VERTEX_TYPE vType, scene::E_PRIMITIVE_TYPE pType,
                E_INDEX_TYPE iType);

        //! draws an 2d image, using a color (if color is other then Color(255,255,255,255)) and the alpha channel of the texture if wanted.
        virtual void draw2DImage(const video::ITexture* texture, const core::position2d<s32>& destPos,
            const core::rect<s32>& sourceRect, const core::rect<s32>* clipRect = 0,
            SColor color=SColor(255,255,255,255), bool useAlphaChannelOfTexture=false);

        //! Draws a part of the texture into the rectangle.
        virtual void draw2DImage(const video::ITexture* texture, const core::rect<s32>& destRect,
            const core::rect<s32>& sourceRect, const core::rect<s32>* clipRect = 0,
            const video::SColor* const colors=0, bool useAlphaChannelOfTexture=false);

        //! Draws a set of 2d images, using a color and the alpha channel of the texture.
        virtual void draw2DImageBatch(const video::ITexture* texture,
                const core::array<core::position2d<s32> >& positions,
                const core::array<core::rect<s32> >& sourceRects,
                const core::rect<s32>* clipRect=0,
                SColor color=SColor(255,255,255,255),
                bool useAlphaChannelOfTexture=false);

        //!Draws an 2d rectangle with a gradient.
        virtual void draw2DRectangle(const core::rect<s32>& pos,
            SColor colorLeftUp, SColor colorRightUp, SColor colorLeftDown, SColor colorRightDown,
            const core::rect<s32>* clip)
        {
            SColor color[4] = { colorLeftUp, colorLeftDown, colorRightDown, colorRightUp };
            draw2DImage(m_white_texture, pos, core::recti(0, 0, 2, 2), clip, color, true);
        }

        //! Draws a 2d line.
        virtual void draw2DLine(const core::position2d<s32>& start,
                    const core::position2d<s32>& end,
                    SColor color=SColor(255,255,255,255)) {}

        //! Draws a pixel.
        virtual void drawPixel(u32 x, u32 y, const SColor & color) {}

        //! Draws a 3d line.
        virtual void draw3DLine(const core::vector3df& start,
            const core::vector3df& end, SColor color = SColor(255,255,255,255)) {}

        //! \return Returns the name of the video driver. Example: In case of the DIRECT3D8
        //! driver, it would return "Direct3D8.1".
        virtual const wchar_t* getName() const { return L""; }

        //! deletes all dynamic lights there are
        virtual void deleteAllDynamicLights() {}

        //! adds a dynamic light, returning an index to the light
        //! \param light: the light data to use to create the light
        //! \return An index to the light, or -1 if an error occurs
        virtual s32 addDynamicLight(const SLight& light) { return -1; }

        //! Turns a dynamic light on or off
        //! \param lightIndex: the index returned by addDynamicLight
        //! \param turnOn: true to turn the light on, false to turn it off
        virtual void turnLightOn(s32 lightIndex, bool turnOn) {}

        //! returns the maximal amount of dynamic lights the device can handle
        virtual u32 getMaximalDynamicLightAmount() const { return (u32)-1; }

        //! Sets the dynamic ambient light color. The default color is
        //! (0,0,0,0) which means it is dark.
        //! \param color: New color of the ambient light.
        virtual void setAmbientLight(const SColorf& color) { CNullDriver::setAmbientLight(color); }

        //! Draws a shadow volume into the stencil buffer.
        virtual void drawStencilShadowVolume(const core::array<core::vector3df>& triangles, bool zfail=true, u32 debugDataVisible=0) {}

        //! Fills the stencil shadow with color.
        virtual void drawStencilShadow(bool clearStencilBuffer=false,
            video::SColor leftUpEdge = video::SColor(0,0,0,0),
            video::SColor rightUpEdge = video::SColor(0,0,0,0),
            video::SColor leftDownEdge = video::SColor(0,0,0,0),
            video::SColor rightDownEdge = video::SColor(0,0,0,0)) {}

        //! Returns the maximum amount of primitives (mostly vertices) which
        //! the device is able to render with one drawIndexedTriangleList
        //! call.
        virtual u32 getMaximalPrimitiveCount() const { return (u32)-1; }

        //! Enables or disables a texture creation flag.
        virtual void setTextureCreationFlag(E_TEXTURE_CREATION_FLAG flag, bool enabled) {}

        //! Sets the fog mode, which also enables the fog. GE only uses the
        //! color, start (the density of the exponential fog of the deferred
        //! lighting and light scattering is derived from it, same as the
        //! OpenGL renderer of STK), end (transparent materials) and density,
        //! which is the maximum amount of fog (transparent materials) here as
        //! the fog type is always linear. It's read every frame so it can be
        //! changed at any time, see GEVulkanLightHandler::prepare
        virtual void setFog(SColor color, E_FOG_TYPE fogType, f32 start,
            f32 end, f32 density, bool pixelFog, bool rangeFog)
        {
            CNullDriver::setFog(color, fogType, start, end, density, pixelFog,
                rangeFog);
            m_fog_enabled = true;
        }

        //! Fog is disabled by default and until setFog is called
        void setFogEnabled(bool val)                   { m_fog_enabled = val; }

        bool isFogEnabled() const                     { return m_fog_enabled; }

        //! Sun of the light shafts (god rays, GEConfig::m_god_rays) of the
        //! current track: the position in world space and the radius of the
        //! sun, the color is multiplied by the opacity (linear). They are
        //! read every frame by the draw calls and it's disabled by default
        //! and until the next call of setGodRays (enabled = false removes it)
        void setGodRays(bool enabled, const core::vector3df& position = {},
                        float radius = 20.0f,
                        const core::vector3df& color = {1.0f, 1.0f, 1.0f},
                        float opacity = 1.0f)
        {
            m_god_rays_enabled = enabled;
            m_god_rays_position = position;
            m_god_rays_radius = radius;
            m_god_rays_color = color * opacity;
        }

        bool isGodRaysEnabled() const            { return m_god_rays_enabled; }

        const core::vector3df& getGodRaysPosition() const
                                                { return m_god_rays_position; }

        float getGodRaysRadius() const            { return m_god_rays_radius; }

        //! Already multiplied by the opacity
        const core::vector3df& getGodRaysColor() const
                                                   { return m_god_rays_color; }

        //! Only used by the internal engine. Used to notify the driver that
        //! the window was resized.
        virtual void OnResize(const core::dimension2d<u32>& size);

        //! Returns type of video driver
        virtual E_DRIVER_TYPE getDriverType() const { return video::EDT_VULKAN; }

        //! Returns the transformation set by setTransform
        virtual const core::matrix4& getTransform(E_TRANSFORMATION_STATE state) const
        {
            static core::matrix4 unused;
            return unused;
        }

        //! Creates a render target texture.
        virtual ITexture* addRenderTargetTexture(const core::dimension2d<u32>& size,
                const io::path& name, const ECOLOR_FORMAT format = ECF_UNKNOWN, const bool useStencil = false);

        //! Clears the ZBuffer.
        virtual void clearZBuffer() {}

        //! Returns an image created from the last rendered frame.
        virtual IImage* createScreenShot(video::ECOLOR_FORMAT format=video::ECF_UNKNOWN, video::E_RENDER_TARGET target=video::ERT_FRAME_BUFFER) { return NULL; }

        // The image of a frame can only be read after the gpu rendered it,
        // which createScreenShot would have to wait for: the next frame which
        // is presented is saved to path (png) without stalling, callback is
        // called by the main thread in a later frame with true if it was
        // written (see GEVulkanScreenShot)
        void addScreenShot(const std::string& path,
                           std::function<void(bool)> callback);

        //! Set/unset a clipping plane.
        virtual bool setClipPlane(u32 index, const core::plane3df& plane, bool enable=false) { return true; }

        //! Enable/disable a clipping plane.
        virtual void enableClipPlane(u32 index, bool enable) {}

        //! Returns the graphics card vendor name.
        virtual core::stringc getVendorInfo()
        {
            switch (m_properties.vendorID)
            {
                case 0x1002: return "AMD";
                case 0x1010: return "ImgTec";
                case 0x106B: return "Apple";
                case 0x10DE: return "NVIDIA";
                case 0x13B5: return "ARM";
                case 0x14e4: return "Broadcom";
                case 0x5143: return "Qualcomm";
                case 0x8086: return "INTEL";
                // llvmpipe
                case 0x10005: return "Mesa";
                default: return "Unknown";
            }
        }

        //! Enable the 2d override material
        virtual void enableMaterial2D(bool enable=true) {}

        //! Check if the driver was recently reset.
        virtual bool checkDriverReset() { return false; }

        //! Get the current color format of the color buffer
        /** \return Color format of the color buffer. */
        virtual ECOLOR_FORMAT getColorFormat() const { return ECF_A8R8G8B8; }

        //! Returns the maximum texture size supported.
        virtual core::dimension2du getMaxTextureSize() const { return core::dimension2du(16384, 16384); }

        virtual void enableScissorTest(const core::rect<s32>& r) { m_clip = r; }
        core::rect<s32> getFullscreenClip() const
        {
            return core::rect<s32>(0, 0, ScreenSize.Width, ScreenSize.Height);
        }
        virtual void disableScissorTest()      { m_clip = getFullscreenClip(); }
        virtual const core::dimension2d<u32>& getCurrentRenderTargetSize() const { return ScreenSize; }
        VkSampler getSampler(GEVulkanSampler s) const
        {
            if (s >= GVS_COUNT)
                return VK_NULL_HANDLE;
            return m_vk->samplers[s];
        }
        VkDevice getDevice() const { return m_vk->device; }
        void destroyVulkan();
        bool createBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                          VmaAllocationCreateInfo& alloc_create_info,
                          VkBuffer& buffer, VmaAllocation& buffer_allocation);
        VkPhysicalDevice getPhysicalDevice() const { return m_physical_device; }
        const VkPhysicalDeviceFeatures& getPhysicalDeviceFeatures() const
                                                          { return m_features; }
        const VkPhysicalDeviceProperties& getPhysicalDeviceProperties() const
                                                        { return m_properties; }
        VkExtent2D getSwapChainExtent() const    { return m_swap_chain_extent; }
        // --------------------------------------------------------------------
        /** Changes the stereo output, call it between two frames (not between
         *  beginScene and endScene). The swapchain related objects are made
         *  again if the render target has to be another one. The driver may
         *  not use the mode (the target would be too big), see
         *  getStereoConfig() for what is used. */
        void setStereo(const GEStereoConfig& config);
        // --------------------------------------------------------------------
        /** The stereo output which is really used. */
        const GEStereoConfig& getStereoConfig() const
                                                       { return m_stereo_active; }
        // --------------------------------------------------------------------
        bool isStereoEnabled() const { return m_stereo_active.m_mode != GSM_OFF; }
        // --------------------------------------------------------------------
        /** The eye (0 or 1) of the next drawAll, so a camera keeps the history
         *  (the previous matrix, for the motion blur) of every eye. */
        void setStereoEye(int eye)                  { m_stereo_eye = eye == 0 ? 0 : 1; }
        int getStereoEye() const                             { return m_stereo_eye; }
        // --------------------------------------------------------------------
        /** The size of the window (the swapchain image, not rotated). */
        const core::dimension2du& getLogicalWindowSize() const
                                                          { return WindowSize; }
        // --------------------------------------------------------------------
        /** The size of the render target without the render scale, the views
         *  of the eyes are in it. */
        core::dimension2du getStereoTargetSize() const;
        // --------------------------------------------------------------------
        /** The rectangle (in the render target without the render scale) of
         *  the view of an eye for a view of the game (a camera) in the screen
         *  of the game, it's the same as the one of the game with the stereo
         *  output turned off if it's not enabled.
         *  \param eye 0 for the left eye, 1 for the right eye. */
        core::rect<s32> getStereoViewport(const core::rect<s32>& game_viewport,
                                          int eye) const;
        // --------------------------------------------------------------------
        /** Sets the view of the active camera directly, without clipping it to
         *  the screen of the game (the view of an eye can be out of it). The
         *  rectangle is the one of getStereoViewport(). */
        void setActiveCameraViewport(const core::rect<s32>& viewport);
        // --------------------------------------------------------------------
        virtual void setScreenSizeOverride(const core::dimension2du& size);
        // --------------------------------------------------------------------
        /** The rectangle of the window where an eye is drawn (also with the
         *  squeezed mode: the gui is scaled to it), only for side by side. */
        bool getStereoGuiRect(int eye, core::rect<s32>* rect) const;
        // --------------------------------------------------------------------
        /** The place of the view of the whole screen of an eye in the render
         *  target (without the render scale). */
        core::rect<s32> getStereoEyeRect(int eye) const;
        size_t getSwapChainImagesCount() const
                                      { return m_vk->swap_chain_images.size(); }
        VkRenderPass getRenderPass() const         { return m_vk->render_pass; }
        void copyBuffer(VkBuffer src_buffer, VkBuffer dst_buffer, VkDeviceSize size);
        VkCommandBuffer getCurrentCommandBuffer()
                              { return m_vk->command_buffers[m_current_frame]; }
        std::vector<VkImage>& getSwapChainImages()
                                             { return m_vk->swap_chain_images; }
        std::vector<VkImageView>& getSwapChainImageViews()
                                        { return m_vk->swap_chain_image_views; }
        VkFormat getSwapChainImageFormat() { return m_swap_chain_image_format; }
        bool isSwapChainTransferSrc() const
                                           { return m_swap_chain_transfer_src; }
        VkSurfaceTransformFlagBitsKHR getSurfaceTransform() const
                             { return m_surface_capabilities.currentTransform; }
        std::vector<VkFramebuffer>& getSwapChainFramebuffers()
                                       { return m_vk->swap_chain_framebuffers; }

        unsigned int getCurrentFrame() const         { return m_current_frame; }
        // ---------------------------------------------------------------------
        // Counts the frames (beginScene()), it's the frame of the draw calls
        // of drawAll() before the next one
        uint64_t getFrameNumber() const               { return m_frame_number; }
        unsigned int getCurrentImageIndex() const      { return m_image_index; }
        constexpr static unsigned getMaxFrameInFlight()            { return 2; }
        video::SColor getClearColor() const            { return m_clear_color; }
        video::SColor getRTTClearColor() const     { return m_rtt_clear_color; }
        const core::rect<s32>& getCurrentClip() const         { return m_clip; }
        video::ITexture* getWhiteTexture() const     { return m_white_texture; }
        video::ITexture* getTransparentTexture() const
                                               { return m_transparent_texture; }
        void getRotatedRect2D(VkRect2D* rect);
        void getRotatedViewport(VkViewport* vp, bool handle_rtt);
        const core::matrix4& getPreRotationMatrix()
                                               { return m_pre_rotation_matrix; }
        // Only iOS uses pause / unpause rendering and it won't recreate the
        // surface to prevent memory leaking
        virtual void pauseRendering()
        {
            setWindowReady(false);
            m_rendering_paused = true;
            waitIdle();
        }
        virtual void unpauseRendering()
        {
            setWindowReady(true);
            m_rendering_paused = false;
        }
        void setWindowReady(bool ready);
        void updateSwapInterval(int value)
        {
            if (m_params.SwapInterval == value)
                return;
            m_params.SwapInterval = value;
            std::lock_guard<std::timed_mutex> lock(m_window_mutex);
            // Created with the new interval when rendering resumes
            if (m_rendering_paused)
                return;
            destroySwapChainRelated(false/*handle_surface*/);
            createSwapChainRelated(false/*handle_surface*/);
        }
        void updateDriver(bool scale_changed = true, bool pbr_changed = false,
                          bool ibl_changed = false);
        void reloadShaders();
        uint32_t getGraphicsFamily() const         { return m_graphics_family; }
        unsigned getGraphicsQueueCount() const
                                              { return m_graphics_queue_count; }
        std::unique_lock<std::mutex> getGraphicsQueue(VkQueue* queue) const;
        void waitIdle(bool flush_command_loader = false);
        void setDisableWaitIdle(bool val)         { m_disable_wait_idle = val; }
        IrrlichtDevice* getIrrlichtDevice() const  { return m_irrlicht_device; }
        GEVulkanAttachmentTexture* getDepthTexture() const
                                                     { return m_depth_texture; }
        VkFormat findSupportedFormat(const std::vector<VkFormat>& candidates,
                                     VkImageTiling tiling,
                                     VkFormatFeatureFlags features);
        VmaAllocator getVmaAllocator() const         { return m_vk->allocator; }
        VkPipelineCache getPipelineCache() const
                                                { return m_vk->pipeline_cache; }
        GEVulkanMeshCache* getVulkanMeshCache() const;
        GEVulkanSkyBoxRenderer* getSkyBoxRenderer() const
                                                   { return m_skybox_renderer; }
        // NULL if ray query is not supported
        GEVulkanRTScene* getRTScene() const               { return m_rt_scene; }
        GEVulkanTextureDescriptor* getMeshTextureDescriptor() const
                                           { return m_mesh_texture_descriptor; }
        GEVulkanFBOTexture* getRTTTexture() const      { return m_rtt_texture; }
        GEVulkanFBOTexture* getSeparateRTTTexture() const
                                              { return m_separate_rtt_texture; }
        // The default framebuffer one (also when a separate one is set)
        GEVulkanFBOTexture* getDefaultRTTTexture() const
        {
            return m_separate_rtt_texture ? m_prev_rtt_texture : m_rtt_texture;
        }
        SDL_Window* getSDLWindow() const       { return m_params.m_sdl_window; }
        GESPM* getBillboardQuad() const             { return m_billboard_quad; }
        void removeBillboardQuad();
        int getCurrentBufferIdx() const         { return m_current_buffer_idx; }
        void addDynamicSPMBuffer(GEVulkanDynamicSPMBuffer* buffer)
                                       { m_dynamic_spm_buffers.insert(buffer); }
        void removeDynamicSPMBuffer(GEVulkanDynamicSPMBuffer* buffer)
                                        { m_dynamic_spm_buffers.erase(buffer); }
        void renderDrawCalls(const std::vector<std::pair<GEVulkanDrawCall*, GEVulkanCamera*> >& p,
                             VkCommandBuffer cmd);
        void insertBufferBarrier(VkCommandBuffer cmd, bool has_indirect);
        void clearRTScene();
        u32& getPrimitivesDrawn() { return PrimitivesDrawn; }
    private:
        struct SwapChainSupportDetails
        {
            VkSurfaceCapabilitiesKHR capabilities;
            std::vector<VkSurfaceFormatKHR> formats;
            std::vector<VkPresentModeKHR> presentModes;
        };

        //! returns a device dependent texture from a software surface (IImage)
        //! THIS METHOD HAS TO BE OVERRIDDEN BY DERIVED DRIVERS WITH OWN TEXTURES
        virtual video::ITexture* createDeviceDependentTexture(IImage* surface, const io::path& name, void* mipmapData=0) { return NULL; }

        //! Adds a new material renderer to the VideoDriver, based on a high level shading
        //! language.
        virtual s32 addHighLevelShaderMaterial(
            const c8* vertexShaderProgram,
            const c8* vertexShaderEntryPointName,
            E_VERTEX_SHADER_TYPE vsCompileTarget,
            const c8* pixelShaderProgram,
            const c8* pixelShaderEntryPointName,
            E_PIXEL_SHADER_TYPE psCompileTarget,
            const c8* geometryShaderProgram,
            const c8* geometryShaderEntryPointName = "main",
            E_GEOMETRY_SHADER_TYPE gsCompileTarget = EGST_GS_4_0,
            scene::E_PRIMITIVE_TYPE inType = scene::EPT_TRIANGLES,
            scene::E_PRIMITIVE_TYPE outType = scene::EPT_TRIANGLE_STRIP,
            u32 verticesOut = 0,
            IShaderConstantSetCallBack* callback = 0,
            E_MATERIAL_TYPE baseMaterial = video::EMT_SOLID,
            s32 userData = 0,
            E_GPU_SHADING_LANGUAGE shadingLang = EGSL_DEFAULT) { return 0; }

        SIrrlichtCreationParameters m_params;
        SMaterial Material;
        // RAII to auto cleanup
        struct VK
        {
            VkInstance instance;
            VkDebugUtilsMessengerEXT debug;
            VkSurfaceKHR surface;
            VkDevice device;
            VkPipelineCache pipeline_cache;
            VmaAllocator allocator;
            VkSwapchainKHR swap_chain;
            std::vector<VkImage> swap_chain_images;
            std::vector<VkImageView> swap_chain_image_views;
            std::vector<VkSemaphore> image_available_semaphores;
            std::vector<VkSemaphore> render_finished_semaphores;
            std::vector<VkFence> in_flight_fences;
            std::vector<VkCommandPool> command_pools;
            std::vector<VkCommandBuffer> command_buffers;
            std::array<VkSampler, GVS_COUNT> samplers;
            VkRenderPass render_pass;
            std::vector<VkFramebuffer> swap_chain_framebuffers;
            VK()
            {
                instance = VK_NULL_HANDLE;
                debug = VK_NULL_HANDLE;
                surface = VK_NULL_HANDLE;
                device = VK_NULL_HANDLE;
                pipeline_cache = VK_NULL_HANDLE;
                allocator = VK_NULL_HANDLE;
                swap_chain = VK_NULL_HANDLE;
                samplers = {{}};
                render_pass = VK_NULL_HANDLE;
            }
            ~VK()
            {
                for (unsigned i = 0; i < command_buffers.size(); i++)
                {
                    vkFreeCommandBuffers(device, command_pools[i], 1,
                        &command_buffers[i]);
                    vkDestroyCommandPool(device, command_pools[i], NULL);
                }
                for (VkFramebuffer& framebuffer : swap_chain_framebuffers)
                    vkDestroyFramebuffer(device, framebuffer, NULL);
                if (render_pass != VK_NULL_HANDLE)
                    vkDestroyRenderPass(device, render_pass, NULL);
                if (device != VK_NULL_HANDLE)
                {
                    for (unsigned i = 0; i < GVS_COUNT; i++)
                        vkDestroySampler(device, samplers[i], NULL);
                }
                for (VkSemaphore& semaphore : image_available_semaphores)
                    vkDestroySemaphore(device, semaphore, NULL);
                for (VkSemaphore& semaphore : render_finished_semaphores)
                    vkDestroySemaphore(device, semaphore, NULL);
                for (VkFence& fence : in_flight_fences)
                    vkDestroyFence(device, fence, NULL);
                for (VkImageView& image_view : swap_chain_image_views)
                    vkDestroyImageView(device, image_view, NULL);
                if (swap_chain != VK_NULL_HANDLE)
                    vkDestroySwapchainKHR(device, swap_chain, NULL);
                if (allocator != VK_NULL_HANDLE)
                    vmaDestroyAllocator(allocator);
                if (pipeline_cache != VK_NULL_HANDLE)
                    vkDestroyPipelineCache(device, pipeline_cache, NULL);
                if (device != VK_NULL_HANDLE)
                    vkDestroyDevice(device, NULL);
                if (surface != VK_NULL_HANDLE)
                    vkDestroySurfaceKHR(instance, surface, NULL);
                bool has_vk_destroy_dum = true;
#ifdef GLAD_VULKAN
                has_vk_destroy_dum = vkDestroyDebugUtilsMessengerEXT != NULL;
#endif
                if (has_vk_destroy_dum && debug != VK_NULL_HANDLE)
                     vkDestroyDebugUtilsMessengerEXT(instance, debug, NULL);
                if (instance != VK_NULL_HANDLE)
                    vkDestroyInstance(instance, NULL);
            }
        };
        std::unique_ptr<VK> m_vk;
        VkFormat m_swap_chain_image_format;
        // The swapchain images can be copied (for GEVulkanScreenShot)
        bool m_swap_chain_transfer_src;
        GEVulkanScreenShot* m_screenshot;
        VkExtent2D m_swap_chain_extent;
        VkPhysicalDevice m_physical_device;
        std::vector<const char*> m_device_extensions;
        VkSurfaceCapabilitiesKHR m_surface_capabilities;
        std::vector<VkSurfaceFormatKHR> m_surface_formats;
        std::vector<VkPresentModeKHR> m_present_modes;
        std::vector<VkQueue> m_graphics_queue;
        VkQueue m_present_queue;
        mutable std::vector<std::mutex*> m_graphics_queue_mutexes;
        const std::thread::id m_render_thread;

        uint32_t m_graphics_family;
        uint32_t m_present_family;
        unsigned m_graphics_queue_count;
        VkPhysicalDeviceProperties m_properties;
        VkPhysicalDeviceFeatures m_features;

        unsigned int m_current_frame;

        uint64_t m_frame_number;

        // The handles of the final passes (GEFinalPassInfo::m_handle) which
        // the swapchain (and its final chain, if any) was created with
        std::vector<unsigned> m_final_pass_handles;
        uint32_t m_image_index;
        unsigned int m_current_semaphore;
        video::SColor m_clear_color, m_rtt_clear_color;
        // What the user wants and what is used (the render target of the eyes
        // may be too big)
        GEStereoConfig m_stereo_wanted;
        GEStereoConfig m_stereo_active;
        int m_stereo_eye = 0;
        // The images of the eyes of the anaglyph are above each other instead
        // of next to each other (the width of the target would be too big)
        bool m_anaglyph_stacked = false;
        void applyStereoLimits();
        core::rect<s32> m_clip;
        core::matrix4 m_pre_rotation_matrix;

        video::ITexture* m_white_texture;
        video::ITexture* m_transparent_texture;

        bool m_disable_wait_idle;

        // The window of the surface can be destroyed by another thread (the
        // UI thread of Android) at any time, it waits for this mutex first.
        // The rendering thread holds it whenever it uses the swap chain or
        // the surface, so the window can't go away in the middle.
        std::timed_mutex m_window_mutex;
        // False after the window is destroyed until a new one is created,
        // the swap chain and surface must not be used (or created) then.
        std::atomic_bool m_window_ready;
        // The swap chain and surface are destroyed, either explicitly by
        // pauseRendering or because the window was destroyed
        bool m_rendering_paused;

        bool m_fog_enabled;

        bool m_god_rays_enabled;
        core::vector3df m_god_rays_position;
        float m_god_rays_radius;
        core::vector3df m_god_rays_color;

        IrrlichtDevice* m_irrlicht_device;
        GEVulkanAttachmentTexture* m_depth_texture;
        GEVulkanSkyBoxRenderer* m_skybox_renderer;
        GEVulkanTextureDescriptor* m_mesh_texture_descriptor;

        GEVulkanRTScene* m_rt_scene;
        // Anti-aliasing (and the other stages after the rendering of the
        // FBOs), NULL if there is none, see GEVulkanFinalChain
        GEVulkanFinalChain* m_final_chain;
        // Composes the views of the eyes to the swapchain image, NULL if the
        // stereo output is off (made when the command buffer is built, it
        // needs the render pass)
        GEVulkanStereoComposer* m_stereo_composer;
        GEVulkanFBOTexture* m_rtt_texture;
        GEVulkanFBOTexture* m_prev_rtt_texture;
        GEVulkanFBOTexture* m_separate_rtt_texture;

        core::rect<s32> m_prev_viewport;

        GESPM* m_billboard_quad;
        int m_current_buffer_idx;
        std::set<GEVulkanDynamicSPMBuffer*> m_dynamic_spm_buffers;

        void createInstance(SDL_Window* window);
        void findPhysicalDevice();
        bool checkDeviceExtensions(VkPhysicalDevice device);
        bool findQueueFamilies(VkPhysicalDevice device, uint32_t* graphics_family, unsigned* graphics_queue_count, uint32_t* present_family);
        bool updateSurfaceInformation(VkPhysicalDevice device,
                                      VkSurfaceCapabilitiesKHR* surface_capabilities,
                                      std::vector<VkSurfaceFormatKHR>* surface_formats,
                                      std::vector<VkPresentModeKHR>* present_modes);
        void createDevice();
        void createSwapChain();
        void createSyncObjects();
        void createCommandBuffers();
        void createSamplers();
        void createRenderPass();
        void createFramebuffers();
        void createUnicolorTextures();
        void initPreRotationMatrix();
        std::string getVulkanVersionString() const;
        std::string getDriverVersionString() const;
        void destroySwapChainRelated(bool handle_surface);
        void createSwapChainRelated(bool handle_surface);
        bool updateWindowState();
        void setSurfaceListener(GEVulkanDriver* listener);
        void buildCommandBuffers();
        void createBillboardQuad();
    };

}

#endif // _IRR_COMPILE_WITH_VULKAN_
#endif // __VULKAN_DRIVER_INCLUDED__

