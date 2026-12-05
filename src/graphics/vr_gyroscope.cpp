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

#include "graphics/vr_gyroscope.hpp"

#include "config/user_config.hpp"
#include "graphics/irr_driver.hpp"
#include "graphics/vr_output.hpp"
#include "utils/time.hpp"

#include <IrrlichtDevice.h>

#include <algorithm>
#include <cmath>

#ifdef ANDROID
#include <SDL.h>
#endif

namespace VRGyroscope
{
#ifdef ANDROID
namespace
{
    // The orientation of the phone, as columns: how the right, up and back
    // (towards the player) axes of the phone are now, written in the axes
    // they had at the last recenter(). The frame is right-handed.
    float g_head[3][3] = { {1, 0, 0}, {0, 1, 0}, {0, 0, 1} };
    uint64_t g_last_time = 0;
    bool g_was_enabled = false;

    // Gyroscope noise and bias are below this (rad/s), ignoring it stops the
    // view from drifting slowly when the phone doesn't move
    const float DEAD_ZONE = 0.005f;

    // --------------------------------------------------------------------
    void orthonormalize()
    {
        // Gram-Schmidt on the columns, the integration is not exact
        for (int c = 0; c < 3; c++)
        {
            for (int p = 0; p < c; p++)
            {
                float dot = 0.0f;
                for (int r = 0; r < 3; r++)
                    dot += g_head[r][c] * g_head[r][p];
                for (int r = 0; r < 3; r++)
                    g_head[r][c] -= dot * g_head[r][p];
            }
            float len = 0.0f;
            for (int r = 0; r < 3; r++)
                len += g_head[r][c] * g_head[r][c];
            len = std::sqrt(len);
            if (len < 0.0001f)
            {
                g_head[0][0] = g_head[1][1] = g_head[2][2] = 1.0f;
                g_head[0][1] = g_head[0][2] = g_head[1][0] = 0.0f;
                g_head[1][2] = g_head[2][0] = g_head[2][1] = 0.0f;
                return;
            }
            for (int r = 0; r < 3; r++)
                g_head[r][c] /= len;
        }
    }   // orthonormalize

    // --------------------------------------------------------------------
    /** Turns the head by a rotation vector in the axes of the phone itself
     *  (right, up, back), the length is the angle in radians, rotating
     *  counterclockwise when looking at the vector from its tip. */
    void rotateBy(float wx, float wy, float wz)
    {
        const float angle = std::sqrt(wx * wx + wy * wy + wz * wz);
        if (angle < 1e-6f)
            return;
        const float ax = wx / angle, ay = wy / angle, az = wz / angle;
        const float s = std::sin(angle), c = std::cos(angle), t = 1.0f - c;
        // Rodrigues' rotation formula
        const float d[3][3] =
        {
            { t*ax*ax + c,    t*ax*ay - s*az, t*ax*az + s*ay },
            { t*ax*ay + s*az, t*ay*ay + c,    t*ay*az - s*ax },
            { t*ax*az - s*ay, t*ay*az + s*ax, t*az*az + c    }
        };
        float res[3][3];
        for (int r = 0; r < 3; r++)
            for (int col = 0; col < 3; col++)
                res[r][col] = g_head[r][0] * d[0][col] +
                              g_head[r][1] * d[1][col] +
                              g_head[r][2] * d[2][col];
        std::copy(&res[0][0], &res[0][0] + 9, &g_head[0][0]);
        orthonormalize();
    }   // rotateBy
}   // anonymous namespace

// ----------------------------------------------------------------------------
bool isAvailable()
{
    irr::IrrlichtDevice* device = irr_driver ? irr_driver->getDevice() : NULL;
    return device != NULL && device->isGyroscopeAvailable();
}   // isAvailable

// ----------------------------------------------------------------------------
bool isEnabled()
{
    // Only for VR glasses (side by side), not for the 3D TV mode
    return UserConfigParams::m_vr_mode == 1 && UserConfigParams::m_vr_gyro &&
           isAvailable() && VROutput::isEnabled();
}   // isEnabled

// ----------------------------------------------------------------------------
void update()
{
    const bool enabled = isEnabled();
    irr::IrrlichtDevice* device = irr_driver->getDevice();
    if (enabled && !device->isGyroscopeActive())
    {
        device->activateGyroscope(1.0f / 60);
    }
    if (enabled && !g_was_enabled)
        recenter();
    g_was_enabled = enabled;
}   // update

// ----------------------------------------------------------------------------
void recenter()
{
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++)
            g_head[r][c] = r == c ? 1.0f : 0.0f;
    g_last_time = 0;
}   // recenter

// ----------------------------------------------------------------------------
bool onEvent(const irr::SEvent& event)
{
    if (event.EventType != irr::EET_GYROSCOPE_EVENT || !isEnabled())
        return false;

    const uint64_t now = StkTime::getMonoTimeMs();
    float dt = g_last_time == 0 ? 0.0f : (float)(now - g_last_time) / 1000.0f;
    g_last_time = now;
    // After a pause the first value is not valid for such a long time
    if (dt > 0.1f)
        dt = 0.0f;

    // The values are in the axes of the phone in its natural (portrait)
    // orientation: x to the right, y to the top, z out of the screen. They
    // are turned to the axes of the screen as it is now: right, up, back.
    const float gx = (float)event.GyroscopeEvent.X;
    const float gy = (float)event.GyroscopeEvent.Y;
    const float gz = (float)event.GyroscopeEvent.Z;
    float right, up;
    switch (SDL_GetDisplayOrientation(0))
    {
    case SDL_ORIENTATION_LANDSCAPE:         right = -gy; up =  gx; break;
    case SDL_ORIENTATION_LANDSCAPE_FLIPPED: right =  gy; up = -gx; break;
    case SDL_ORIENTATION_PORTRAIT_FLIPPED:  right = -gx; up = -gy; break;
    default:                                right =  gx; up =  gy; break;
    }
    float back = gz;
    if (std::fabs(right) < DEAD_ZONE) right = 0.0f;
    if (std::fabs(up) < DEAD_ZONE)    up = 0.0f;
    if (std::fabs(back) < DEAD_ZONE)  back = 0.0f;

    rotateBy(right * dt, up * dt, back * dt);
    return true;
}   // onEvent

// ----------------------------------------------------------------------------
void applyToView(irr::core::vector3df& forward, irr::core::vector3df& up)
{
    if (!isEnabled())
        return;
    // The basis of the view of the camera, in the same order as the head
    irr::core::vector3df right = up.crossProduct(forward);
    if (right.getLengthSQ() < 0.0001f)
        return;
    right.normalize();
    const irr::core::vector3df back = -forward;

    // Where the view direction (-back) and the up of the phone are now
    const irr::core::vector3df new_forward =
        -(right * g_head[0][2] + up * g_head[1][2] + back * g_head[2][2]);
    const irr::core::vector3df new_up =
        right * g_head[0][1] + up * g_head[1][1] + back * g_head[2][1];
    forward = new_forward;
    up = new_up;
    forward.normalize();
    up.normalize();
}   // applyToView

#else   // !ANDROID
bool isAvailable() { return false; }
bool isEnabled() { return false; }
void update() {}
void recenter() {}
bool onEvent(const irr::SEvent& event) { return false; }
void applyToView(irr::core::vector3df& forward, irr::core::vector3df& up) {}
#endif
}   // namespace VRGyroscope
