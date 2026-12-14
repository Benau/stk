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
#include "graphics/camera/camera.hpp"
#include "guiengine/modaldialog.hpp"
#include "karts/abstract_kart.hpp"
#include "modes/world.hpp"
#include "states_screens/state_manager.hpp"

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
    // The level frame: right, up (the gravity) and back of the player as
    // columns, written in the axes of the last recenter(). Its forward is the
    // direction of the view at recenter() without the part along the gravity,
    // so only the yaw depends on the start. The gravity is also used to keep
    // the horizon straight (the gyroscope alone drifts). It is not known
    // until the first value of the accelerometer.
    float g_level[3][3] = { {1, 0, 0}, {0, 1, 0}, {0, 0, 1} };
    bool g_has_gravity = false;

    uint64_t g_last_gyro_ts = 0, g_last_gyro_wall = 0;
    uint64_t g_last_accel_ts = 0, g_last_accel_wall = 0;
    // Orientation of the screen the head is measured with, -1 if not known
    int g_orientation = -1;
    // The camera is not turned in menus, after the finish...
    bool g_inactive = true;
    bool g_was_enabled = false;

    // Gyroscope noise and bias are below this (rad/s), ignoring it stops the
    // view from drifting slowly when the phone doesn't move
    const float DEAD_ZONE = 0.005f;
    // How fast the gravity of the accelerometer corrects the head (1/s)
    const float GRAVITY_GAIN = 0.5f;
    // The accelerometer is only used if the phone is not shaken (m/s^2)
    const float GRAVITY_MIN = 7.0f, GRAVITY_MAX = 12.5f;

    // --------------------------------------------------------------------
    void setIdentity(float m[3][3])
    {
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++)
                m[r][c] = r == c ? 1.0f : 0.0f;
    }   // setIdentity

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
                setIdentity(g_head);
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

    // --------------------------------------------------------------------
    /** Sets the level frame from the direction of the gravity (up). */
    void updateLevelFrame(const float* u)
    {
        // The view at recenter() is (0, 0, -1), without the part along the
        // gravity. When it's (almost) the gravity, because the phone points
        // up or down, any direction perpendicular to it will do.
        float f[3] = { 0.0f, 0.0f, -1.0f };
        const float dot = f[2] * u[2];
        for (int i = 0; i < 3; i++)
            f[i] -= dot * u[i];
        float len = std::sqrt(f[0] * f[0] + f[1] * f[1] + f[2] * f[2]);
        if (len < 0.2f)
        {
            // up x (1, 0, 0)
            f[0] = 0.0f; f[1] = u[2]; f[2] = -u[1];
            len = std::sqrt(f[1] * f[1] + f[2] * f[2]);
        }
        // right = up x back
        const float b[3] = { -f[0] / len, -f[1] / len, -f[2] / len };
        const float r[3] = { u[1] * b[2] - u[2] * b[1],
                             u[2] * b[0] - u[0] * b[2],
                             u[0] * b[1] - u[1] * b[0] };
        for (int i = 0; i < 3; i++)
        {
            g_level[i][0] = r[i];
            g_level[i][1] = u[i];
            g_level[i][2] = b[i];
        }
    }   // updateLevelFrame

    // --------------------------------------------------------------------
    /** Seconds since the previous measurement of a sensor. Many events can
     *  be handled in the same frame when the framerate is low, so the time
     *  of the measurement is used and not the time of handling the event. */
    float sampleTime(uint64_t timestamp, uint64_t& last_timestamp,
                     uint64_t& last_wall, float nominal)
    {
        const uint64_t wall = StkTime::getMonoTimeMs();
        float dt;
        if (timestamp != 0)
        {
            dt = (last_timestamp == 0 || timestamp < last_timestamp) ? 0.0f :
                 (float)((double)(timestamp - last_timestamp) * 1e-6);
        }
        else
        {
            // No time from the system, use the usual rate of the sensor
            dt = (last_wall == 0 || wall - last_wall > 500) ? 0.0f : nominal;
        }
        last_timestamp = timestamp;
        last_wall = wall;
        // A long pause (the app was in background...) is not a rotation
        return dt > 0.5f ? 0.0f : dt;
    }   // sampleTime

    // --------------------------------------------------------------------
    /** Values of a sensor in the axes of the device in its natural
     *  orientation (x to the right, y to the top, z out of the screen) to
     *  the axes of the screen as it is now: right, up, back. */
    int toScreenAxes(float x, float y, float z, float* right, float* up,
                     float* back)
    {
        const int orientation = (int)SDL_GetDisplayOrientation(0);
        switch (orientation)
        {
        case SDL_ORIENTATION_LANDSCAPE:         *right = -y; *up =  x; break;
        case SDL_ORIENTATION_LANDSCAPE_FLIPPED: *right =  y; *up = -x; break;
        case SDL_ORIENTATION_PORTRAIT_FLIPPED:  *right = -x; *up = -y; break;
        default:                                *right =  x; *up =  y; break;
        }
        *back = z;
        return orientation;
    }   // toScreenAxes

    // --------------------------------------------------------------------
    /** True if the camera of the player can be turned: in the race, but not
     *  in a menu or in the animation after the finish. */
    bool isRaceViewActive()
    {
        World* world = World::getWorld();
        if (world == NULL || StateManager::get() == NULL ||
            StateManager::get()->getGameState() != GUIEngine::GAME ||
            GUIEngine::ModalDialog::isADialogActive())
            return false;
        // Already on during the intro and the countdown, so the view is
        // not reset when the race starts. Off when the race is over.
        if (world->getPhase() > WorldStatus::RACE_PHASE)
            return false;
        Camera* camera = Camera::getActiveCamera();
        if (camera == NULL || camera->getKart() == NULL ||
            camera->getKart()->hasFinishedRace())
            return false;
        return true;
    }   // isRaceViewActive

    // --------------------------------------------------------------------
    /** Updates if the view is used. The view is straight again every time
     *  it starts to be used, because the phone could be moved meanwhile.
     *  \return True if the view can be turned now. */
    bool updateActive()
    {
        if (!isRaceViewActive())
        {
            g_inactive = true;
            return false;
        }
        if (g_inactive)
        {
            recenter();
            g_inactive = false;
        }
        return true;
    }   // updateActive
}   // anonymous namespace

// ----------------------------------------------------------------------------
bool isAvailable()
{
    irr::IrrlichtDevice* device = irr_driver ? irr_driver->getDevice() : NULL;
    // The accelerometer keeps the horizon of the gyroscope straight
    return device != NULL && device->isGyroscopeAvailable() &&
           device->isAccelerometerAvailable();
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
    if (enabled)
    {
        if (!device->isGyroscopeActive())
            device->activateGyroscope(1.0f / 60);
        if (!device->isAccelerometerActive())
            device->activateAccelerometer(1.0f / 60);
        updateActive();
    }
    if (enabled && !g_was_enabled)
        recenter();
    g_was_enabled = enabled;
}   // update

// ----------------------------------------------------------------------------
void recenter()
{
    setIdentity(g_head);
    setIdentity(g_level);
    g_has_gravity = false;
    g_last_gyro_ts = g_last_gyro_wall = 0;
    g_last_accel_ts = g_last_accel_wall = 0;
    g_orientation = -1;
}   // recenter

// ----------------------------------------------------------------------------
bool onEvent(const irr::SEvent& event)
{
    const bool gyro = event.EventType == irr::EET_GYROSCOPE_EVENT;
    const bool accel = event.EventType == irr::EET_ACCELEROMETER_EVENT;
    if ((!gyro && !accel) || !isEnabled())
        return false;
    // The events are not used for anything else in this mode (the phone is
    // on the head), but they are ignored when the view can't be turned
    if (!updateActive())
        return true;

    float right, up, back;
    int orientation;
    if (gyro)
    {
        orientation = toScreenAxes((float)event.GyroscopeEvent.X,
            (float)event.GyroscopeEvent.Y, (float)event.GyroscopeEvent.Z,
            &right, &up, &back);
    }
    else
    {
        orientation = toScreenAxes((float)event.AccelerometerEvent.X,
            (float)event.AccelerometerEvent.Y,
            (float)event.AccelerometerEvent.Z, &right, &up, &back);
    }
    // The axes are not the same anymore, the head is not known
    if (g_orientation != -1 && g_orientation != orientation)
        recenter();
    g_orientation = orientation;

    if (gyro)
    {
        const float dt = sampleTime(event.GyroscopeEvent.Timestamp,
                                    g_last_gyro_ts, g_last_gyro_wall,
                                    1.0f / 60);
        if (std::fabs(right) < DEAD_ZONE) right = 0.0f;
        if (std::fabs(up) < DEAD_ZONE)    up = 0.0f;
        if (std::fabs(back) < DEAD_ZONE)  back = 0.0f;
        rotateBy(right * dt, up * dt, back * dt);
        return true;
    }

    // Accelerometer: it measures the gravity (up) when the phone is not
    // shaken. It can't know where the player looks, but it keeps the pitch
    // and the roll of the head correct.
    const float dt = sampleTime(event.AccelerometerEvent.Timestamp,
                                g_last_accel_ts, g_last_accel_wall,
                                1.0f / 50);
    const float len = std::sqrt(right * right + up * up + back * back);
    if (len < GRAVITY_MIN || len > GRAVITY_MAX)
        return true;
    const float m[3] = { right / len, up / len, back / len };

    if (!g_has_gravity)
    {
        // The gravity in the axes of the last recenter()
        float gravity[3];
        for (int i = 0; i < 3; i++)
            gravity[i] = g_head[i][0] * m[0] + g_head[i][1] * m[1] +
                         g_head[i][2] * m[2];
        updateLevelFrame(gravity);
        g_has_gravity = true;
        return true;
    }
    if (dt <= 0.0f)
        return true;

    // Where the gravity should be in the axes of the phone
    float p[3];
    for (int j = 0; j < 3; j++)
        p[j] = g_head[0][j] * g_level[0][1] + g_head[1][j] * g_level[1][1] +
               g_head[2][j] * g_level[2][1];
    // Turns the head so the expected gravity goes closer to the measured one
    // (it's perpendicular to the gravity, so it never changes the yaw)
    const float k = std::min(0.2f, GRAVITY_GAIN * dt);
    rotateBy(k * (m[1] * p[2] - m[2] * p[1]),
             k * (m[2] * p[0] - m[0] * p[2]),
             k * (m[0] * p[1] - m[1] * p[0]));
    return true;
}   // onEvent

// ----------------------------------------------------------------------------
void applyToView(irr::core::vector3df& forward, irr::core::vector3df& up)
{
    if (!isEnabled() || !updateActive())
        return;
    // The basis of the view of the camera, in the same order as the head
    irr::core::vector3df right = up.crossProduct(forward);
    if (right.getLengthSQ() < 0.0001f)
        return;
    right.normalize();
    const irr::core::vector3df back = -forward;

    // The head in the level frame (the pitch and the roll are the real ones,
    // even if the phone was tilted when the race started)
    float m[3][3];
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++)
            m[r][c] = g_level[0][r] * g_head[0][c] +
                      g_level[1][r] * g_head[1][c] +
                      g_level[2][r] * g_head[2][c];

    // Where the view direction (-back) and the up of the phone are now
    const irr::core::vector3df new_forward =
        -(right * m[0][2] + up * m[1][2] + back * m[2][2]);
    const irr::core::vector3df new_up =
        right * m[0][1] + up * m[1][1] + back * m[2][1];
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
