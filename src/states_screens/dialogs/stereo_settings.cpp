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

#include "states_screens/dialogs/stereo_settings.hpp"

#include "config/user_config.hpp"
#include "graphics/central_settings.hpp"
#include "graphics/vr_gyroscope.hpp"
#include "guiengine/widgets/check_box_widget.hpp"
#include "guiengine/widgets/label_widget.hpp"
#include "guiengine/widgets/ribbon_widget.hpp"
#include "guiengine/widgets/spinner_widget.hpp"
#include "states_screens/state_manager.hpp"
#include "utils/string_utils.hpp"
#include "utils/translation.hpp"

#include <ge_main.hpp>
#include <ge_vulkan_driver.hpp>

#include <algorithm>
#include <cmath>

using namespace GUIEngine;
using namespace irr;

// The values of anaglyph_separation and anaglyph_convergence of the user config
static const float DEFAULT_SEPARATION = 0.2f;
static const float DEFAULT_CONVERGENCE = 6.0f;

// The size and the offsets of the images of the eyes with VR glasses are
// percentages in the gauges
static const int DEFAULT_VR_SCALE = 95;
static const int DEFAULT_VR_OFFSET_X = 5;

// The values of the mode spinner
enum StereoMode
{
    MODE_OFF = 0,
    MODE_ANAGLYPH_RED_CYAN,      // anaglyph_mode 1
    MODE_ANAGLYPH_GREEN_MAGENTA, // anaglyph_mode 2
    MODE_SIDE_BY_SIDE,           // vr_mode 1
    MODE_SIDE_BY_SIDE_SQUEEZED   // vr_mode 2
};

// -----------------------------------------------------------------------------
/** The percentage of a fraction of the user config, in the range of a gauge. */
static int percent(float fraction, int min, int max)
{
    return std::max(min, std::min(max, (int)std::lround(fraction * 100.0f)));
}   // percent

// -----------------------------------------------------------------------------
/** The mode of the spinner for the options of the user config. */
static int getModeIndex()
{
    if (UserConfigParams::m_vr_mode == 1)
        return MODE_SIDE_BY_SIDE;
    if (UserConfigParams::m_vr_mode > 1)
        return MODE_SIDE_BY_SIDE_SQUEEZED;
    if (UserConfigParams::m_anaglyph_mode == 1)
        return MODE_ANAGLYPH_RED_CYAN;
    if (UserConfigParams::m_anaglyph_mode == 2)
        return MODE_ANAGLYPH_GREEN_MAGENTA;
    return MODE_OFF;
}   // getModeIndex

// -----------------------------------------------------------------------------
/** Sets the options of the user config of a mode of the spinner. */
static void setModeIndex(int mode)
{
    UserConfigParams::m_vr_mode = mode == MODE_SIDE_BY_SIDE ? 1 :
        mode == MODE_SIDE_BY_SIDE_SQUEEZED ? 2 : 0;
    UserConfigParams::m_anaglyph_mode =
        mode == MODE_ANAGLYPH_RED_CYAN ? 1 :
        mode == MODE_ANAGLYPH_GREEN_MAGENTA ? 2 : 0;
}   // setModeIndex

// -----------------------------------------------------------------------------

StereoSettingsDialog::StereoSettingsDialog(const float w, const float h)
                      : ModalDialog(w, h)
{
    m_supported = false;
#ifndef SERVER_ONLY
    // The OpenGL advanced pipeline, or Vulkan (the driver may still not use
    // a mode, if its render target would be too big)
    m_supported = GE::getVKDriver() != NULL ||
                  (CVS->isGLSL() && CVS->isDeferredEnabled());
#endif
    loadFromFile("stereo_settings.stkgui");
    updateActivation();
}   // StereoSettingsDialog

// -----------------------------------------------------------------------------

StereoSettingsDialog::~StereoSettingsDialog()
{
}   // ~StereoSettingsDialog

// -----------------------------------------------------------------------------

void StereoSettingsDialog::beforeAddingWidgets()
{
    SpinnerWidget* mode = getWidget<SpinnerWidget>("stereo_mode");
    mode->clearLabels();
    //I18N: In the stereo 3D settings, the stereo 3D is turned off
    mode->addLabel(_("Off"));
    //I18N: In the stereo 3D settings, anaglyph 3D for red-cyan glasses
    mode->addLabel(_("Anaglyph red-cyan"));
    //I18N: In the stereo 3D settings, anaglyph 3D for green-magenta glasses
    mode->addLabel(_("Anaglyph green-magenta"));
    //I18N: In the stereo 3D settings, one image for each eye next to each other
    mode->addLabel(_("Side by side (VR glasses)"));
    //I18N: In the stereo 3D settings, the images of the eyes are squeezed to half of the width
    mode->addLabel(_("Side by side, squeezed (3D TV)"));
    mode->setValue(getModeIndex());

    // Negative separation swaps the eyes, so it's a checkbox and a distance
    const float separation = UserConfigParams::m_anaglyph_separation;
    SpinnerWidget* sep = getWidget<SpinnerWidget>("stereo_separation");
    sep->setRange(0.0f, 1.0f, 0.01f);
    sep->setFloatValue(std::fabs(separation));
    getWidget<CheckBoxWidget>("stereo_swap_eyes")->setState(separation < 0.0f);

    SpinnerWidget* conv = getWidget<SpinnerWidget>("stereo_convergence");
    conv->setRange(0.5f, 30.0f, 0.5f);
    conv->setFloatValue(UserConfigParams::m_anaglyph_convergence);

    SpinnerWidget* vr_scale = getWidget<SpinnerWidget>("stereo_vr_scale");
    vr_scale->setRange(30, 100);
    vr_scale->setValue(percent(UserConfigParams::m_vr_scale, 30, 100));
    SpinnerWidget* vr_x = getWidget<SpinnerWidget>("stereo_vr_offset_x");
    vr_x->setRange(-35, 35);
    vr_x->setValue(percent(UserConfigParams::m_vr_offset_x, -35, 35));
    SpinnerWidget* vr_y = getWidget<SpinnerWidget>("stereo_vr_offset_y");
    vr_y->setRange(-35, 35);
    vr_y->setValue(percent(UserConfigParams::m_vr_offset_y, -35, 35));

    getWidget<CheckBoxWidget>("stereo_vr_gyro")
        ->setState(UserConfigParams::m_vr_gyro);
}   // beforeAddingWidgets

// -----------------------------------------------------------------------------

void StereoSettingsDialog::updateActivation()
{
    SpinnerWidget* mode = getWidget<SpinnerWidget>("stereo_mode");
    mode->setActive(m_supported);
    const bool on = m_supported && mode->getValue() > 0;
    getWidget<SpinnerWidget>("stereo_separation")->setActive(on);
    getWidget<CheckBoxWidget>("stereo_swap_eyes")->setActive(on);
    getWidget<SpinnerWidget>("stereo_convergence")->setActive(on);
    // The size and the place of the images of the eyes are only for VR
    // glasses, a 3D TV makes the image of every eye from its half of the window
    const bool vr = on && mode->getValue() >= MODE_SIDE_BY_SIDE;
    const bool glasses = on && mode->getValue() == MODE_SIDE_BY_SIDE;
    getWidget<SpinnerWidget>("stereo_vr_scale")->setActive(glasses);
    getWidget<SpinnerWidget>("stereo_vr_offset_x")->setActive(glasses);
    getWidget<SpinnerWidget>("stereo_vr_offset_y")->setActive(glasses);
    // Only on Android phones which have a gyroscope
    getWidget<CheckBoxWidget>("stereo_vr_gyro")
        ->setActive(glasses && VRGyroscope::isAvailable());
    // One message for everything (the dialog can't be laid out again, so the
    // place of it stays when it's empty)
    LabelWidget* note = getWidget<LabelWidget>("stereo_note");
    if (!m_supported)
    {
        note->setText(_("Stereo 3D needs the OpenGL renderer with advanced pipeline, or Vulkan."),
                      false);
    }
    else if (vr)
    {
        note->setText(_("In VR mode a gamepad or a keyboard is needed to play."),
                      false);
    }
    else
    {
        note->setText(L"", false);
    }
}   // updateActivation

// -----------------------------------------------------------------------------

GUIEngine::EventPropagation StereoSettingsDialog::processEvent(
                                                const std::string& eventSource)
{
    if (eventSource == "stereo_mode")
    {
        updateActivation();
    }
    else if (eventSource == "buttons")
    {
        const std::string& selection = getWidget<RibbonWidget>("buttons")->
                                    getSelectionIDString(PLAYER_ID_GAME_MASTER);
        if (selection == "apply")
        {
            // Without support the options are kept as they are
            if (m_supported)
            {
                setModeIndex(getWidget<SpinnerWidget>("stereo_mode")->getValue());
                float separation = getWidget<SpinnerWidget>(
                    "stereo_separation")->getFloatValue();
                if (getWidget<CheckBoxWidget>("stereo_swap_eyes")->getState())
                    separation = -separation;
                UserConfigParams::m_anaglyph_separation = separation;
                UserConfigParams::m_anaglyph_convergence =
                    getWidget<SpinnerWidget>("stereo_convergence")
                    ->getFloatValue();
                UserConfigParams::m_vr_scale = 0.01f *
                    getWidget<SpinnerWidget>("stereo_vr_scale")->getValue();
                UserConfigParams::m_vr_offset_x = 0.01f *
                    getWidget<SpinnerWidget>("stereo_vr_offset_x")->getValue();
                UserConfigParams::m_vr_offset_y = 0.01f *
                    getWidget<SpinnerWidget>("stereo_vr_offset_y")->getValue();
                UserConfigParams::m_vr_gyro =
                    getWidget<CheckBoxWidget>("stereo_vr_gyro")->getState();
                user_config->saveConfig();
            }
            ModalDialog::dismiss();
            return GUIEngine::EVENT_BLOCK;
        }
        else if (selection == "reset")
        {
            // The mode is kept, only the options of it are reset
            getWidget<SpinnerWidget>("stereo_separation")
                ->setFloatValue(DEFAULT_SEPARATION);
            getWidget<CheckBoxWidget>("stereo_swap_eyes")->setState(false);
            getWidget<SpinnerWidget>("stereo_convergence")
                ->setFloatValue(DEFAULT_CONVERGENCE);
            getWidget<SpinnerWidget>("stereo_vr_scale")
                ->setValue(DEFAULT_VR_SCALE);
            getWidget<SpinnerWidget>("stereo_vr_offset_x")
                ->setValue(DEFAULT_VR_OFFSET_X);
            getWidget<SpinnerWidget>("stereo_vr_offset_y")->setValue(0);
            getWidget<CheckBoxWidget>("stereo_vr_gyro")->setState(false);
            return GUIEngine::EVENT_BLOCK;
        }
        else if (selection == "cancel")
        {
            ModalDialog::dismiss();
            return GUIEngine::EVENT_BLOCK;
        }
    }
    return GUIEngine::EVENT_LET;
}   // processEvent
