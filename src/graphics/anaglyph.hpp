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

#ifndef HEADER_ANAGLYPH_HPP
#define HEADER_ANAGLYPH_HPP

#ifndef SERVER_ONLY

#include "config/user_config.hpp"
#include "graphics/vr_gyroscope.hpp"

#include <ICameraSceneNode.h>
#include <vector3d.h>

#include <algorithm>

/** Helpers of the anaglyph 3D rendering which are the same for the OpenGL and
 *  the Vulkan renderer: every camera is rendered twice, from a left and from a
 *  right eye. The eyes are made by moving the camera sideways and turning it
 *  to a point on its original view axis (toe-in). */
namespace Anaglyph
{
    /** The original camera, to be able to restore it after the eyes. */
    struct SavedCamera
    {
        irr::core::vector3df m_relative_position;
        irr::core::vector3df m_absolute_position;
        irr::core::vector3df m_target;
        irr::core::vector3df m_up;
        // --------------------------------------------------------------------
        explicit SavedCamera(irr::scene::ICameraSceneNode* camnode)
        {
            // The game moves the camera with setPosition, but the absolute
            // position (which the eyes are made from) is only updated when the
            // scene is animated, so it would be the one of the last frame
            // (the view following the kart one frame late, which looks like
            // stuttering)
            camnode->updateAbsolutePosition();
            m_relative_position = camnode->getPosition();
            m_absolute_position = camnode->getAbsolutePosition();
            m_target = camnode->getTarget();
            m_up = camnode->getUpVector();
        }   // SavedCamera
    };   // SavedCamera

    // ------------------------------------------------------------------------
    /** Moves the camera to an eye, the view matrix is made from the position
     *  and the target of the camera when it's rendered.
     *  \param eye 0 for the left eye, 1 for the right eye. */
    inline void setEye(irr::scene::ICameraSceneNode* camnode,
                       const SavedCamera& original, int eye)
    {
        irr::core::vector3df forward = original.m_target -
                                       original.m_absolute_position;
        if (forward.getLengthSQ() < 0.0001f)
            return;
        forward.normalize();
        // The original up vector: the camera was changed by the other eye
        irr::core::vector3df right = original.m_up.crossProduct(forward);
        if (right.getLengthSQ() < 0.0001f)
            return;
        right.normalize();

        // With the gyroscope of the phone (VR glasses) the view is turned
        // like the head of the player before the eyes are moved apart
        if (VRGyroscope::isEnabled())
        {
            // The up vector of the camera is not always perpendicular
            irr::core::vector3df up = forward.crossProduct(right);
            up.normalize();
            VRGyroscope::applyToView(forward, up);
            camnode->setUpVector(up);
            right = up.crossProduct(forward);
            right.normalize();
        }

        const float half_sep = (float)UserConfigParams::m_anaglyph_separation
                             * 0.5f;
        const float conv = std::max(
                         (float)UserConfigParams::m_anaglyph_convergence, 0.1f);
        camnode->setPosition(original.m_absolute_position +
                             right * (eye == 0 ? -half_sep : half_sep));
        camnode->updateAbsolutePosition();
        camnode->setTarget(original.m_absolute_position + forward * conv);
    }   // setEye

    // ------------------------------------------------------------------------
    /** Puts the camera back where it was before the eyes. */
    inline void restoreCamera(irr::scene::ICameraSceneNode* camnode,
                              const SavedCamera& original)
    {
        camnode->setPosition(original.m_relative_position);
        camnode->updateAbsolutePosition();
        camnode->setUpVector(original.m_up);
        camnode->setTarget(original.m_target);
    }   // restoreCamera
}   // namespace Anaglyph

#endif   // !SERVER_ONLY
#endif
