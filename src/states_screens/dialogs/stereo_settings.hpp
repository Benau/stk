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

#ifndef HEADER_STEREO_SETTINGS_HPP
#define HEADER_STEREO_SETTINGS_HPP

#include "guiengine/modaldialog.hpp"

/**
 * \brief Dialog that allows the player to change the stereo 3D options (anaglyph 3D
 * and side by side for VR glasses)
 * \ingroup states_screens
 */
class StereoSettingsDialog : public GUIEngine::ModalDialog
{
private:
    /** True if the renderer can make the stereo 3D (OpenGL advanced
     *  pipeline or Vulkan), otherwise the options are kept as they are. */
    bool m_supported;

public:
    StereoSettingsDialog(const float percentWidth,
                           const float percentHeight);
    ~StereoSettingsDialog();

    virtual void beforeAddingWidgets();

    /** Enables the options which are used by the selected mode. */
    void updateActivation();

    GUIEngine::EventPropagation processEvent(const std::string& eventSource);
};

#endif
