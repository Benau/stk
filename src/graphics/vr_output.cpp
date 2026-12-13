//  SuperTuxKart - a fun racing game with go-kart
//  Copyright (C) 2026 SuperTuxKart-Team
//
//  This program is free software; you can redistribute it and/or
//  modify it under the terms of the GNU General Public License
//  as published by the Free Software Foundation; either version 3
//  of the License, or (at your option) any later version.
//
//  This program is distributed in the hope that it will be useful,
//  but WITHOUT ANY WARRANTY; without even the implied warranty of
//  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
//  GNU General Public License for more details.
//
//  You should have received a copy of the GNU General Public License
//  along with this program; if not, write to the Free Software
//  Foundation, Inc., 59 Temple Place - Suite 330, Boston, MA  02111-1307, USA.

#ifndef SERVER_ONLY

#include "graphics/vr_output.hpp"

#include "config/user_config.hpp"
#include "graphics/central_settings.hpp"
#include "graphics/irr_driver.hpp"
#include "utils/log.hpp"

#include <ge_main.hpp>
#include <ge_vulkan_driver.hpp>
#include <IVideoDriver.h>
#include <SDL.h>
#include <algorithm>
#include <cmath>

// ----------------------------------------------------------------------------
VROutput::VROutput()
{
    m_fbo[0] = m_fbo[1] = 0;
    m_color[0] = m_color[1] = 0;
    m_depth_stencil = 0;
    m_width = m_height = 0;
    m_window_fbo = 0;
    m_eye_active = false;
}   // VROutput

// ----------------------------------------------------------------------------
VROutput::~VROutput()
{
    // The GL context may be gone already
}   // ~VROutput

// ----------------------------------------------------------------------------
VROutput* VROutput::get()
{
    static VROutput vr_output;
    return &vr_output;
}   // get

// ----------------------------------------------------------------------------
bool VROutput::isEnabled()
{
    if (UserConfigParams::m_vr_mode <= 0)
        return false;
    GE::GEVulkanDriver* gevk = GE::getVKDriver();
    if (gevk)
    {
        // The driver may not be able to make the render target of the eyes
        return gevk->getStereoConfig().m_mode == GE::GSM_SIDE_BY_SIDE;
    }
    return CVS->isGLSL() && CVS->isDeferredEnabled();
}   // isEnabled

// ----------------------------------------------------------------------------
void VROutput::updateStereo()
{
    GE::GEVulkanDriver* gevk = GE::getVKDriver();
    if (!gevk)
        return;
    GE::GEStereoConfig config;
    const irr::core::dimension2du& window = gevk->getLogicalWindowSize();
    if (UserConfigParams::m_vr_mode > 0 && window.Width > 0 &&
        window.Height > 0)
    {
        config.m_mode = GE::GSM_SIDE_BY_SIDE;
        const Layout layout = computeLayout((int)window.Width,
            (int)window.Height);
        // The layout has the lower left corner as origin
        const int top = (int)window.Height - (layout.m_y + layout.m_height);
        for (int eye = 0; eye < 2; eye++)
        {
            config.m_eye_rects[eye] = irr::core::recti(layout.m_x[eye], top,
                layout.m_x[eye] + layout.m_width, top + layout.m_height);
        }
    }
    else if (UserConfigParams::m_anaglyph_mode > 0)
    {
        config.m_mode = GE::GSM_ANAGLYPH;
        config.m_green_magenta = UserConfigParams::m_anaglyph_mode == 2;
    }
    gevk->setStereo(config);
}   // updateStereo

// ----------------------------------------------------------------------------
bool VROutput::getWindowSize(int* width, int* height)
{
    GE::GEVulkanDriver* gevk = GE::getVKDriver();
    if (gevk)
    {
        const irr::core::dimension2du& size = gevk->getLogicalWindowSize();
        if (size.Width == 0 || size.Height == 0)
            return false;
        *width = (int)size.Width;
        *height = (int)size.Height;
        return true;
    }
    SDL_Window* window = SDL_GL_GetCurrentWindow();
    if (window == NULL)
        return false;
    int w = 0, h = 0;
    SDL_GL_GetDrawableSize(window, &w, &h);
    if (w <= 0 || h <= 0)
        return false;
    *width = w;
    *height = h;
    return true;
}   // getWindowSize

// ----------------------------------------------------------------------------
VROutput::Layout VROutput::computeLayout(int window_width, int window_height)
{
    // The image of an eye is in its half of the window, the offsets make the
    // free place on the sides smaller (it can't be smaller than 30% of the
    // half), and the size of the image is a part of what is left. Both of
    // the sizes are changed, so the proportions are not kept
    // They are only for glasses (mode 1): 3D TVs split the window in two
    // halves and make the image of every eye from one of them, so these
    // would only make black borders and move the depth of the picture
    const bool glasses = UserConfigParams::m_vr_mode == 1;
    const int half_w = window_width / 2;
    const float scale = !glasses ? 1.0f : std::max(0.3f,
        std::min(1.0f, (float)UserConfigParams::m_vr_scale));
    const float offset_x = !glasses ? 0.0f : std::max(-0.35f,
        std::min(0.35f, (float)UserConfigParams::m_vr_offset_x)) * (float)half_w;
    const float offset_y = !glasses ? 0.0f : std::max(-0.35f,
        std::min(0.35f, (float)UserConfigParams::m_vr_offset_y)) *
        (float)window_height;

    Layout layout;
    layout.m_width = std::max(1, (int)(((float)half_w -
        2.0f * std::fabs(offset_x)) * scale + 0.5f));
    layout.m_height = std::max(1, (int)(((float)window_height -
        2.0f * std::fabs(offset_y)) * scale + 0.5f));
    // The origin is the lower left corner, a positive offset moves down
    const float center_y = (float)window_height * 0.5f - offset_y;
    layout.m_y = (int)(center_y - (float)layout.m_height * 0.5f + 0.5f);
    // Positive moves the images towards the middle of the window
    const float left_center = (float)half_w * 0.5f + offset_x;
    const float right_center = (float)(window_width - half_w) +
        (float)half_w * 0.5f - offset_x;
    layout.m_x[0] = (int)(left_center - (float)layout.m_width * 0.5f + 0.5f);
    layout.m_x[1] = (int)(right_center - (float)layout.m_width * 0.5f + 0.5f);
    return layout;
}   // computeLayout

// ----------------------------------------------------------------------------
void VROutput::mapPosition(irr::s32* x, irr::s32* y)
{
    if (!isEnabled())
        return;
    int win_w = 0, win_h = 0;
    if (!getWindowSize(&win_w, &win_h))
        return;
    // The device scales the positions to the screen of the driver (the size
    // of an eye with the real proportions), they are in the window again here
    const irr::core::dimension2du screen =
        irr_driver->getVideoDriver()->getScreenSize();
    if (screen.Width == 0 || screen.Height == 0)
        return;
    const int window_x = (int)((long long)*x * win_w / screen.Width);
    const int window_y = (int)((long long)*y * win_h / screen.Height);

    const Layout layout = computeLayout(win_w, win_h);
    // The eye of the half of the window which is touched, and its position
    // from the upper left corner (the layout has the lower left corner)
    const int eye = window_x < win_w / 2 ? 0 : 1;
    const int top = win_h - (layout.m_y + layout.m_height);
    const int rel_x = std::max(0, std::min(layout.m_width - 1,
                                           window_x - layout.m_x[eye]));
    const int rel_y = std::max(0, std::min(layout.m_height - 1,
                                           window_y - top));
    if (UserConfigParams::m_vr_mode == 1)
    {
        // The screen of the game is the image of the eye
        *x = rel_x;
        *y = rel_y;
    }
    else
    {
        // The screen of the game is the window, the image is squeezed
        *x = (int)((long long)rel_x * win_w / layout.m_width);
        *y = (int)((long long)rel_y * win_h / layout.m_height);
    }
}   // mapPosition

// ----------------------------------------------------------------------------
irr::core::dimension2du VROutput::getScreenSize(int* window_width,
                                                int* window_height)
{
    if (window_width != NULL)
        *window_width = 0;
    if (window_height != NULL)
        *window_height = 0;
    if (!isEnabled() || UserConfigParams::m_vr_mode != 1)
        return irr::core::dimension2du(0, 0);
    int w = 0, h = 0;
    if (!getWindowSize(&w, &h))
        return irr::core::dimension2du(0, 0);
    if (window_width != NULL)
        *window_width = w;
    if (window_height != NULL)
        *window_height = h;
    const Layout layout = computeLayout(w, h);
    return irr::core::dimension2du(layout.m_width, layout.m_height);
}   // getScreenSize

// ----------------------------------------------------------------------------
void VROutput::destroy()
{
    for (unsigned i = 0; i < 2; i++)
    {
        if (m_fbo[i] != 0)
            glDeleteFramebuffers(1, &m_fbo[i]);
        if (m_color[i] != 0)
            glDeleteTextures(1, &m_color[i]);
        m_fbo[i] = m_color[i] = 0;
    }
    if (m_depth_stencil != 0)
        glDeleteRenderbuffers(1, &m_depth_stencil);
    m_depth_stencil = 0;
    m_width = m_height = 0;
}   // destroy

// ----------------------------------------------------------------------------
void VROutput::forgetResources()
{
    m_fbo[0] = m_fbo[1] = 0;
    m_color[0] = m_color[1] = 0;
    m_depth_stencil = 0;
    m_width = m_height = 0;
    m_window_fbo = 0;
    m_eye_active = false;
}   // forgetResources

// ----------------------------------------------------------------------------
bool VROutput::prepare(unsigned width, unsigned height)
{
    if (width == 0 || height == 0)
        return false;
    if (m_fbo[0] != 0 && m_width == width && m_height == height)
        return true;

    destroy();
    glGenRenderbuffers(1, &m_depth_stencil);
    glBindRenderbuffer(GL_RENDERBUFFER, m_depth_stencil);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH24_STENCIL8, width, height);
    glBindRenderbuffer(GL_RENDERBUFFER, 0);

    bool ok = true;
    for (unsigned i = 0; i < 2; i++)
    {
        glGenTextures(1, &m_color[i]);
        glBindTexture(GL_TEXTURE_2D, m_color[i]);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, width, height, 0, GL_RGBA,
            GL_UNSIGNED_BYTE, NULL);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glBindTexture(GL_TEXTURE_2D, 0);

        glGenFramebuffers(1, &m_fbo[i]);
        glBindFramebuffer(GL_FRAMEBUFFER, m_fbo[i]);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
            GL_TEXTURE_2D, m_color[i], 0);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT,
            GL_RENDERBUFFER, m_depth_stencil);
        if (glCheckFramebufferStatus(GL_FRAMEBUFFER) !=
            GL_FRAMEBUFFER_COMPLETE)
            ok = false;
    }
    glBindFramebuffer(GL_FRAMEBUFFER, irr_driver->getDefaultFramebuffer());
    if (!ok)
    {
        Log::error("VROutput", "Can't create the framebuffers of the eyes.");
        destroy();
        return false;
    }
    m_width = width;
    m_height = height;
    return true;
}   // prepare

// ----------------------------------------------------------------------------
void VROutput::beginEye(int eye)
{
    if (!m_eye_active)
    {
        m_window_fbo = irr_driver->getDefaultFramebuffer();
        m_eye_active = true;
    }
    // Everything which draws to the window uses this
    irr_driver->redirectDefaultFramebuffer(m_fbo[eye]);
    glBindFramebuffer(GL_FRAMEBUFFER, m_fbo[eye]);
    glViewport(0, 0, m_width, m_height);
    glDisable(GL_SCISSOR_TEST);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glDepthMask(GL_TRUE);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
}   // beginEye

// ----------------------------------------------------------------------------
void VROutput::endEyes()
{
    if (!m_eye_active)
        return;
    irr_driver->clearDefaultFramebufferRedirect();
    glBindFramebuffer(GL_FRAMEBUFFER, m_window_fbo);
    m_eye_active = false;
}   // endEyes

// ----------------------------------------------------------------------------
bool VROutput::beginGui()
{
    // With Vulkan the driver draws the gui for both eyes
    if (!isEnabled() || irr_driver == NULL || GE::getVKDriver())
        return false;
    irr::video::IVideoDriver* driver = irr_driver->getVideoDriver();
    if (driver == NULL)
        return false;

    // Loading screens can be drawn before the game has the size of the eye
    // for the first time (it's done while the window is updated)
    driver->setScreenSizeOverride(getScreenSize());
    const irr::core::dimension2du size = driver->getCurrentRenderTargetSize();
    VROutput* vr_output = get();
    if (!vr_output->prepare(size.Width, size.Height))
        return false;
    vr_output->beginEye(0);
    return true;
}   // beginGui

// ----------------------------------------------------------------------------
void VROutput::endGui()
{
    VROutput* vr_output = get();
    vr_output->endEyes();
    // The same image in both halves
    vr_output->present(true/*left_only*/);
}   // endGui

// ----------------------------------------------------------------------------
void VROutput::present(bool left_only)
{
    if (m_fbo[0] == 0)
        return;

    // The size of the window, which is not the size of the game with the real
    // proportions
    int win_w = (int)m_width;
    int win_h = (int)m_height;
    getWindowSize(&win_w, &win_h);

    // Where the images of the eyes are, the same as the size of the screen
    // of the game (see getScreenSize()) with the real proportions, then it's
    // a copy, otherwise (squeezed eyes) it's scaled with filtering
    const Layout layout = computeLayout(win_w, win_h);
    const int w = (int)m_width;
    const int h = (int)m_height;
    const GLenum filter = layout.m_width == w && layout.m_height == h ?
        GL_NEAREST : GL_LINEAR;

    glDisable(GL_SCISSOR_TEST);
    glDisable(GL_BLEND);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, m_window_fbo);
    glViewport(0, 0, win_w, win_h);
    // Everything around the eyes is black
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    glEnable(GL_SCISSOR_TEST);
    for (int eye = 0; eye < 2; eye++)
    {
        // An image never gets out of its half of the window
        glScissor(eye == 0 ? 0 : win_w - win_w / 2, 0, win_w / 2, win_h);
        glBindFramebuffer(GL_READ_FRAMEBUFFER, m_fbo[left_only ? 0 : eye]);
        glBlitFramebuffer(0, 0, w, h, layout.m_x[eye], layout.m_y,
            layout.m_x[eye] + layout.m_width, layout.m_y + layout.m_height,
            GL_COLOR_BUFFER_BIT, filter);
    }
    glDisable(GL_SCISSOR_TEST);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
    glBindFramebuffer(GL_FRAMEBUFFER, m_window_fbo);
}   // present

#endif   // !SERVER_ONLY
