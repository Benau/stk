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

#ifndef HEADER_VR_OUTPUT_HPP
#define HEADER_VR_OUTPUT_HPP

#ifndef SERVER_ONLY

#include "graphics/gl_headers.hpp"

#include <dimension2d.h>
#include <IEventReceiver.h>

/** Output for VR glasses. With Vulkan the stereo output is done by GE (see
 *  GEVulkanDriver::setStereo), this class only gives it the layout of the
 *  eyes (updateStereo()), the rest of the description is for OpenGL.
 *
 *  OpenGL: the whole frame (3D scene, HUD and
 *  menus) is drawn once for each eye to its own framebuffer, which the game
 *  uses as the framebuffer of the window while it's drawn. Then both of them
 *  are shown next to each other, the left eye in the left half of the window
 *  and the right eye in the right half. There are two modes (vr_mode):
 *  - 1: the game sees a screen which is exactly the size of the image of an
 *    eye (see getScreenSize(): a half of the window, smaller with the size
 *    and the offsets of the options of the user config, black around it), so
 *    the gui, the HUD and the camera of the game use its proportions and the
 *    eye is copied without scaling.
 *  - 2: the game sees the whole window, and every eye is squeezed to the size
 *    of its image (the half side by side 3D format of 3D TVs and the glasses
 *    which stretch it back). */
class VROutput
{
private:
    GLuint m_fbo[2];

    GLuint m_color[2];

    /** Shared by both eyes, they are never drawn at the same time. */
    GLuint m_depth_stencil;

    unsigned m_width;

    unsigned m_height;

    /** The framebuffer of the window while an eye is drawn. */
    unsigned m_window_fbo;

    bool m_eye_active;
    // ------------------------------------------------------------------------
    VROutput();
    // ------------------------------------------------------------------------
    ~VROutput();
    // ------------------------------------------------------------------------
    static bool getWindowSize(int* width, int* height);
    // ------------------------------------------------------------------------
    void destroy();

public:
    // ------------------------------------------------------------------------
    /** The place of the images of the eyes in the window. */
    struct Layout
    {
        /** The size of the image of an eye. */
        int m_width;
        int m_height;
        /** The position of the left corner of the image of both eyes, the
         *  origin is the lower left corner of the window. */
        int m_x[2];
        int m_y;
    };
    // ------------------------------------------------------------------------
    /** From the options of the user config (size and offsets of the eyes). */
    static Layout computeLayout(int window_width, int window_height);
    // ------------------------------------------------------------------------
    /** Vulkan only: gives GE the stereo output of the options of the user
     *  config (anaglyph 3D, side by side), call it once per frame before the
     *  size of the screen of the game is asked. */
    static void updateStereo();
    // ------------------------------------------------------------------------
    static VROutput* get();
    // ------------------------------------------------------------------------
    /** True if the VR output is enabled and can be used. */
    static bool isEnabled();
    // ------------------------------------------------------------------------
    /** The positions of the mouse and of the touches (events and cursor) are
     *  scaled by the device to the screen of the game, but with VR glasses the
     *  images of the eyes are in the window: this changes them to the
     *  position in the screen of the game, for the eye of the half of the
     *  window which is touched (both of them show the same gui). Positions
     *  which are not in the image (black) are moved to its edge. Does nothing
     *  if the VR output is not enabled. */
    static void mapPosition(irr::s32* x, irr::s32* y);
    // ------------------------------------------------------------------------
    /** The size of the screen which the game sees if it's not the window
     *  (every eye has the real proportions): the size of the image of an eye.
     *  It's 0 if the game sees the window.
     *  \param window_width, window_height If not NULL, the size of the
     *         window (0 if it's unknown). */
    static irr::core::dimension2du getScreenSize(int* window_width = NULL,
                                                 int* window_height = NULL);
    // ------------------------------------------------------------------------
    /** The GL objects are forgotten without being deleted: it has to be
     *  called when the GL context is gone (the device is recreated), because
     *  deleting them in a new context could delete other objects with the
     *  same ids. They are made again when they are needed. */
    void forgetResources();
    // ------------------------------------------------------------------------
    /** Creates the framebuffers of the eyes, or creates them again if the size
     *  of the window is changed.
     *  \return False if the framebuffers can't be made. */
    bool prepare(unsigned width, unsigned height);
    // ------------------------------------------------------------------------
    /** Everything is drawn to the framebuffer of the eye (cleared) until
     *  endEyes().
     *  \param eye 0 for the left eye, 1 for the right eye. */
    void beginEye(int eye);
    // ------------------------------------------------------------------------
    /** The window is the framebuffer of the game again. */
    void endEyes();
    // ------------------------------------------------------------------------
    /** For the code which only draws the gui (loading screens, ...) between
     *  beginScene() and endScene(): it starts to draw to the framebuffer of an
     *  eye, with the size of the screen of the game. Call endGui() after the
     *  drawing if it returns true (the VR output is enabled), then the gui
     *  is shown in both halves of the window. */
    static bool beginGui();
    // ------------------------------------------------------------------------
    static void endGui();
    // ------------------------------------------------------------------------
    /** Shows the eyes in the window. Call it after endEyes().
     *  \param left_only True to show the image of the left eye in both
     *         halves (for what is not 3D, like the menus). */
    void present(bool left_only = false);
};   // VROutput

#else   // SERVER_ONLY

#include <IEventReceiver.h>

/** Nothing is shown by the server. */
class VROutput
{
public:
    static bool isEnabled() { return false; }
    static void mapPosition(irr::s32* x, irr::s32* y) {}
    static void updateStereo() {}
    static VROutput* get() { static VROutput vr_output; return &vr_output; }
    void forgetResources() {}
    static bool beginGui() { return false; }
    static void endGui() {}
};   // VROutput

#endif   // !SERVER_ONLY
#endif
