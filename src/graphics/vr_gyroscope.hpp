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

#ifndef HEADER_VR_GYROSCOPE_HPP
#define HEADER_VR_GYROSCOPE_HPP

#include <IEventReceiver.h>
#include <vector3d.h>

/** Turns the camera with the gyroscope of the phone (Android only) when it's
 *  used in VR glasses (see VROutput). The rotation of the phone since the
 *  last recenter() is applied on top of the normal view of the camera. */
namespace VRGyroscope
{
    /** True if the option is on, the VR glasses mode is used and the device
     *  has a gyroscope (always false when it's not Android). */
    bool isEnabled();
    /** True if the device can use the gyroscope for the camera. */
    bool isAvailable();
    /** Call once per frame: opens or closes the sensor when needed. */
    void update();
    /** The current direction of the phone is the straight view again. */
    void recenter();
    /** Uses the gyroscope events to turn the head, and the accelerometer
     *  events (gravity) to keep the horizon of it straight. Other events are
     *  ignored. The head is straight again every time the camera starts to
     *  be turned (after a menu...) and it's not turned after
     *  the player finished.
     *  \return True if the event belongs to the camera and nothing else
     *  (steering of the touch controls) should use it. */
    bool onEvent(const irr::SEvent& event);
    /** Turns a view with the rotation of the phone.
     *  \param forward Normalized direction of the view.
     *  \param up      Normalized up vector, perpendicular to forward.
     *  Both are changed. */
    void applyToView(irr::core::vector3df& forward,
                     irr::core::vector3df& up);
}   // namespace VRGyroscope

#endif
