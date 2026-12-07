//  SuperTuxKart - a fun racing game with go-kart
//  Copyright (C) 2013-2015 Glenn De Jonghe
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

#include "states_screens/online/networking_lobby.hpp"

#include <cmath>
#include <algorithm>
#include <string>

#include "addons/addons_manager.hpp"
#include "config/user_config.hpp"
#include "config/player_manager.hpp"
#include "font/font_manager.hpp"
#include "graphics/irr_driver.hpp"
#include "guiengine/CGUISpriteBank.hpp"
#include "guiengine/emoji_keyboard.hpp"
#include "guiengine/event_handler.hpp"
#include "guiengine/scalable_font.hpp"
#include "guiengine/scroll_swipe.hpp"
#include "guiengine/widgets/CGUIEditBox.hpp"
#include "guiengine/widgets/button_widget.hpp"
#include "guiengine/widgets/icon_button_widget.hpp"
#include "guiengine/widgets/label_widget.hpp"
#include "guiengine/widgets/list_widget.hpp"
#include "guiengine/widgets/ribbon_widget.hpp"
#include "input/device_manager.hpp"
#include "input/input_manager.hpp"
#include "io/file_manager.hpp"
#include "network/game_setup.hpp"
#include "network/race_event_manager.hpp"
#include "network/network_config.hpp"
#include "network/network_string.hpp"
#include "network/protocols/connect_to_server.hpp"
#include "network/protocols/game_protocol.hpp"
#include "network/protocols/client_lobby.hpp"
#include "network/server.hpp"
#include "network/stk_host.hpp"
#include "network/network_timer_synchronizer.hpp"
#include "online/link_helper.hpp"
#include "online/chat_translation.hpp"
#include "states_screens/dialogs/addons_pack.hpp"
#include "states_screens/dialogs/splitscreen_player_dialog.hpp"
#include "states_screens/dialogs/network_player_dialog.hpp"
#include "states_screens/dialogs/server_configuration_dialog.hpp"
#include "states_screens/state_manager.hpp"
#include "tracks/track.hpp"
#include "utils/log.hpp"
#include "utils/string_utils.hpp"
#include "utils/translation.hpp"

#include <IGUIEnvironment.h>
#include <IGUIStaticText.h>
#include <IGUIScrollBar.h>

using namespace Online;
using namespace GUIEngine;

static const core::stringw& translationGlobe()
{
    static const core::stringw globe = StringUtils::utf32ToWide(U"\U0001F310\uFE0F");
    return globe;
}

static const std::u32string translation_suffix = U" \U0001F310\uFE0F";

NetworkingLobby::TranslatableMessage::TranslatableMessage() : show_translation(false)
{
}

/** This is the lobby screen that is shown on all clients, but not on the
 *  server. It shows currently connected clients, and allows the 'master'
 *  client (i.e. the stk instance that created the server) to control the
 *  server. This especially means that it can initialise the actual start
 *  of the racing.
 *  This class is responsible for creating the ActivePlayers data structure
 *  for all local players (the ActivePlayer maps device to player, i.e.
 *  controls which device is used by which player). Note that a server
 *  does not create an instance of this class and will create the ActivePlayer
 *  data structure in LobbyProtocol::loadWorld().
 */
// ----------------------------------------------------------------------------
NetworkingLobby::NetworkingLobby() : Screen("online/networking_lobby.stkgui"),
    m_translation_ready(false), m_translate_button(NULL)
{
    m_header_text_width = 0;

    m_back_widget = NULL;
    //I18N: In the networking lobby
    m_header_text = _("Lobby");
    m_header = NULL;
    m_text_bubble = NULL;
    m_timeout_message = NULL;
    m_start_button = NULL;
    m_player_list = NULL;
    m_chat_box = NULL;
    m_send_button = NULL;
    m_icon_bank = NULL;
    m_swipe = NULL;
    m_reload_server_info = false;
    m_addon_install = NULL;
    
    // Chat scrollbar initialization
    m_chat_scrollbar = NULL;
    m_chat_text = NULL;
    m_chat_scroll_pos = 0;
    m_chat_auto_scroll = true;

    // Allows one to update chat and counter even if dialog window is opened
    setUpdateInBackground(true);
}   // NetworkingLobby

// ----------------------------------------------------------------------------

void NetworkingLobby::loadedFromFile()
{
    m_header = getWidget<LabelWidget>("lobby-text");
    assert(m_header != NULL);

    m_back_widget = getWidget<IconButtonWidget>("back");
    assert(m_back_widget != NULL);

    m_start_button = getWidget<IconButtonWidget>("start");
    assert(m_start_button!= NULL);

    m_config_button = getWidget<IconButtonWidget>("config");
    assert(m_config_button!= NULL);

    m_text_bubble = getWidget<LabelWidget>("text");
    assert(m_text_bubble != NULL);

    m_timeout_message = getWidget<LabelWidget>("timeout-message");
    assert(m_timeout_message != NULL);

    m_chat_box = getWidget<TextBoxWidget>("chat");
    assert(m_chat_box != NULL);

    m_send_button = getWidget<ButtonWidget>("send");
    assert(m_send_button != NULL);
    m_translate_button = getWidget<ButtonWidget>("translate-draft");

    m_emoji_button = getWidget<ButtonWidget>("emoji");
    assert(m_emoji_button != NULL);

    m_icon_bank = new irr::gui::STKModifiedSpriteBank(GUIEngine::getGUIEnv());
    video::ITexture* icon_1 = irr_driver->getTexture
        (file_manager->getAsset(FileManager::GUI_ICON, "crown.png"));
    video::ITexture* icon_2 = irr_driver->getTexture
        (file_manager->getAsset(FileManager::GUI_ICON, "difficulty_medium.png"));
    video::ITexture* icon_3 = irr_driver->getTexture
        (file_manager->getAsset(FileManager::GUI_ICON, "main_help.png"));
    video::ITexture* icon_4 = irr_driver->getTexture
        (file_manager->getAsset(FileManager::GUI_ICON, "hourglass.png"));
    video::ITexture* icon_5 = irr_driver->getTexture
        (file_manager->getAsset(FileManager::GUI_ICON, "green_check.png"));
    m_config_texture = irr_driver->getTexture
        (file_manager->getAsset(FileManager::GUI_ICON, "main_options.png"));
    m_spectate_texture = irr_driver->getTexture
        (file_manager->getAsset(FileManager::GUI_ICON, "screen_other.png"));
    video::ITexture* icon_6 = irr_driver->getTexture
        (file_manager->getAsset(FileManager::GUI_ICON, "robot.png"));
    m_addon_texture = irr_driver->getTexture
        (file_manager->getAsset(FileManager::GUI_ICON, "package-update.png"));
    m_icon_bank->addTextureAsSprite(icon_1);
    m_icon_bank->addTextureAsSprite(icon_2);
    m_icon_bank->addTextureAsSprite(icon_3);
    m_icon_bank->addTextureAsSprite(icon_4);
    m_icon_bank->addTextureAsSprite(icon_5);
    m_icon_bank->addTextureAsSprite(m_spectate_texture);
    m_icon_bank->addTextureAsSprite(icon_6);

    m_icon_bank->setScale(1.0f / 96.0f);
    m_icon_bank->setTargetIconSize(128, 128);
}   // loadedFromFile

// ---------------------------------------------------------------------------
void NetworkingLobby::beforeAddingWidget()
{
} // beforeAddingWidget

// ----------------------------------------------------------------------------
/** This function is a callback from the parent class, and is called each time
 *  this screen is shown to initialise the screen. This class is responsible
 *  for creating the active players and binding them to the right device.
 */
void NetworkingLobby::init()
{
    Screen::init();

    m_player_list = getWidget<ListWidget>("players");
    assert(m_player_list!= NULL);

    m_server_configurable = false;
    m_player_names.clear();
    m_has_auto_start_in_server = false;
    m_client_live_joinable = false;
    m_assigned_players = false;
    m_addon_install = NULL;
    m_ping_update_timer = 0;
    m_start_timeout = std::numeric_limits<float>::max();
    m_cur_starting_timer = std::numeric_limits<int64_t>::max();
    m_min_start_game_players = 0;
    m_timeout_message->setVisible(false);

    m_start_text = _("Start race");
    //I18N: In the networking lobby, ready button is to allow player to tell
    //server that he is ready for next game for owner less server
    m_ready_text = _("Ready");
    //I18N: Live join is displayed in networking lobby to allow players
    //to join the current started in-progress game
    m_live_join_text = _("Live join");
    //I18N: In networking lobby to configuration server settings
    m_configuration_text = _("Configuration");
    //I18N: Spectate is displayed in networking lobby to allow players
    //to join the current started in-progress game
    m_spectate_text = _("Spectate");
    m_install_addon_text = _("Install addon");

    setHeader(m_header_text);
    m_start_button->setVisible(false);
    m_config_button->setVisible(false);
    m_state = LS_CONNECTING;
    m_chat_box->setVisible(false);
    m_chat_box->setActive(false);
    m_chat_box->setTextBoxType(TBT_CAP_SENTENCES);
    m_send_button->setVisible(false);
    m_send_button->setActive(false);
    // Unicode enter arrow
    m_send_button->setText(L"\u21B2");
    m_translate_button->setText(translationGlobe());
    m_translate_button->setTooltip(_("Translate your draft into the last translated message’s language"));
    updateTranslateButton();
    m_emoji_button->setVisible(false);
    m_emoji_button->setActive(false);
    // Unicode smile emoji
    m_emoji_button->setText(L"\u263A");

    // Connect to server now if we have saved players and not disconnected
    if (!LobbyProtocol::get<LobbyProtocol>() &&
        !NetworkConfig::get()->getNetworkPlayers().empty())
        std::make_shared<ConnectToServer>(m_joined_server)->requestStart();

    if (NetworkConfig::get()->getNetworkPlayers().empty())
    {
        m_state = LS_ADD_PLAYERS;
    }
    else if (NetworkConfig::get()->isClient())
    {
        m_chat_box->clearListeners();
        if (UserConfigParams::m_lobby_chat)
        {
            m_chat_box->addListener(this);
            m_chat_box->setText("");
            m_chat_box->setVisible(true);
            m_chat_box->setActive(true);
            m_send_button->setVisible(true);
            m_send_button->setActive(true);
            m_emoji_button->setVisible(true);
            m_emoji_button->setActive(true);
            beginTranslationProbe();
        }
        else
        {
            m_chat_box->setText(
                _("Chat is disabled, enable in options menu."));
            m_chat_box->setVisible(true);
            m_chat_box->setActive(false);
            m_send_button->setVisible(true);
            m_send_button->setActive(false);
            m_emoji_button->setVisible(true);
            m_emoji_button->setActive(false);
        }
        if (auto cl = LobbyProtocol::get<ClientLobby>())
        {
            if (cl->isLobbyReady())
                updatePlayers();
        }
    }
#ifndef SERVER_ONLY
    gui::IGUIStaticText* st =
        m_text_bubble->getIrrlichtElement<gui::IGUIStaticText>();
    m_chat_text = GUIEngine::getGUIEnv()->addStaticText(L"", core::recti(),
        false, false, st);
    m_chat_text->setSubElement(true);
    m_chat_text->setUseGlyphLayoutsOnly(true);
    m_chat_text->setVisible(false);

    initChatScrollbar();
    m_chat_auto_scroll = true;
    rewrapChatHistory();
    updateServerInfos();

    delete m_swipe;
    m_swipe = NULL;
    if (m_chat_scrollbar)
    {
        m_swipe = new ScrollSwipe(GUIEngine::getGUIEnv(), st, ScrollSwipe::VERTICAL);
        m_swipe->setScrollBar(m_chat_scrollbar);
        m_swipe->setScrollFactor(-1.0f);
    }

    NetworkingLobby* lobby = this;
    st->setMouseCallback([lobby](gui::IGUIStaticText* text, SEvent::SMouseInput mouse)->bool
    {
        // Handle mouse wheel scrolling
        if (mouse.Event == EMIE_MOUSE_WHEEL)
        {
            if (lobby->m_chat_scrollbar && lobby->m_chat_scrollbar->isVisible() &&
                lobby->m_text_bubble)
            {
                irr::SEvent scroll_event;
                scroll_event.EventType = irr::EET_MOUSE_INPUT_EVENT;
                scroll_event.MouseInput = mouse;
                lobby->handleChatScrollEvent(scroll_event);
                return true;
            }
            return false;
        }
        
        ScrollSwipe* swipe = lobby->m_swipe;
        if (swipe && lobby->m_chat_scrollbar && lobby->m_chat_scrollbar->isVisible())
        {
            if (mouse.Event == EMIE_MOUSE_MOVED && !mouse.isLeftPressed())
            {
                EventHandler::get()->releaseMouse(text);
                swipe->cancelSwipe();
            }

            SEvent ev;
            ev.EventType = EET_MOUSE_INPUT_EVENT;
            ev.MouseInput = mouse;

            if (swipe->onEvent(ev))
            {
                if (mouse.Event == EMIE_LMOUSE_LEFT_UP)
                    EventHandler::get()->releaseMouse(text);
                return true;
            }
            if (mouse.Event == EMIE_LMOUSE_PRESSED_DOWN)
            {
                EventHandler::get()->captureMouse(text);
                return true;
            }
        }

        if (mouse.Event == EMIE_LMOUSE_LEFT_UP)
        {
            EventHandler::get()->releaseMouse(text);
            if (lobby->m_chat_text->isVisible())
                text = lobby->m_chat_text;
            if (!text->isPointInside(core::position2di(mouse.X, mouse.Y)))
                return false;

            std::shared_ptr<std::u32string> s;
            int glyph_idx = -1;
            int cluster = text->getCluster(mouse.X, mouse.Y, &s, &glyph_idx);
            if (cluster < 0 || !s || (size_t)cluster >= s->size())
                return false;
            const auto message = lobby->m_chat_messages.find(s);
            const bool has_action = lobby->m_translation_ready &&
                message != lobby->m_chat_messages.end();
            if (has_action && (size_t)cluster > s->size() - translation_suffix.size())
            {
                lobby->translateMessage(s);
                return true;
            }
            const std::vector<gui::GlyphLayout>& gls = text->getGlyphLayouts();
            int start_cluster = -1;
            const std::u32string ia = U"/installaddon ";
            std::u32string url = gui::extractURLFromGlyphLayouts(gls,
                glyph_idx, &start_cluster);
            if (url.empty())
                goto handle_player_message_copy;
            if ((unsigned)start_cluster >= ia.size() &&
                s->substr(start_cluster - (int)ia.size(), ia.size()) == ia)
            {
                AddonsPack::install(StringUtils::utf32ToUtf8(url));
            }
            else
            {
                Online::LinkHelper::openURL(StringUtils::utf32ToUtf8(url));
            }
            return true;
handle_player_message_copy:
            if (message != lobby->m_chat_messages.end())
            {
                const auto& entry = message->second;
                GUIEngine::getGUIEnv()->getOSOperator()->copyToClipboard(
                    StringUtils::wideToUtf8(entry.show_translation ? entry.translated :
                        entry.original).c_str());
                return true;
            }
            size_t start = s->substr(0, cluster).rfind(U'\n');
            size_t end = s->substr(cluster, s->size()).find(U'\n');
            if (start == std::string::npos)
                start = 0;
            else
                start += 1; // Skip newline character
            if (end == std::string::npos)
                end = s->size();
            else
                end += cluster - start;

            std::u32string substr = s->substr(start, end);
            int local_pos = cluster - (int)start;
            if ((size_t)local_pos > substr.size())
                return false;
            for (auto& p : NetworkingLobby::getInstance()->m_player_names)
            {
                size_t colon = substr.substr(0, local_pos).rfind(U": ");
                if (colon == std::string::npos)
                    continue;
                std::u32string player_name = substr.substr(0, colon);
                if (player_name.empty())
                    continue;
                int padding = 2;
                // RTL handling
                if (player_name[0] == 0x200F || player_name[0] == 0x200E)
                {
                    player_name = player_name.substr(1, player_name.size() - 1);
                    padding++;
                }
                if (StringUtils::wideToUtf32(p.second.m_user_name)
                    .find(player_name) != std::string::npos)
                {
                    GUIEngine::getGUIEnv()->getOSOperator()->copyToClipboard(
                        StringUtils::utf32ToUtf8(
                        substr.substr(player_name.size() + padding)).c_str());
                    return true;
                }
            }
            GUIEngine::getGUIEnv()->getOSOperator()->copyToClipboard(
                StringUtils::utf32ToUtf8(substr).c_str());
            return true;
        }
        return false;
    });
#endif
}   // init

// ----------------------------------------------------------------------------
void NetworkingLobby::addMoreServerInfo(core::stringw info, bool player_chat)
{
#ifndef SERVER_ONLY
    TranslatableMessage message;
    if (player_chat && !(UserConfigParams::m_chat_translation_url == "") &&
        info.findFirst(L'\n') < 0 && info.findFirst(L'\r') < 0)
    {
        const int separator = info.find(L": ");
        const unsigned body = separator + 2u;
        if (separator > 0 && body < info.size())
        {
            message.prefix = info.subString(0, body);
            message.original = info.subString(body, info.size() - body);
            if (m_translation_ready)
                info += StringUtils::utf32ToWide(translation_suffix);
        }
    }
    std::vector<GlyphLayout> cur_info;
    auto paragraph = shapeChatParagraph(info, cur_info);
    if (paragraph && !message.original.empty())
        m_chat_messages.emplace(paragraph, std::move(message));
    const size_t start = m_server_info_full.size();
    m_server_info_full.insert(m_server_info_full.end(), cur_info.begin(), cur_info.end());
    gui::GlyphLayout new_line = { 0 };
    new_line.flags = gui::GLF_NEWLINE;
    m_server_info_full.push_back(new_line);
    indexChatLines(start);
    if (m_chat_scrollbar)
        m_chat_auto_scroll = isChatAtBottom();
    updateServerInfos();
#endif
}   // addMoreServerInfo

// ----------------------------------------------------------------------------
#ifndef SERVER_ONLY
NetworkingLobby::Paragraph NetworkingLobby::shapeChatParagraph(const core::stringw& info,
    std::vector<GlyphLayout>& cur_info)
{
    font_manager->initGlyphLayouts(info, cur_info, gui::SF_DISABLE_CACHE |
        gui::SF_ENABLE_CLUSTER_TEST);

    // Highlight addon name from /installaddon
    std::set<int> addon_names;
    const std::u32string ia = U"/installaddon ";
    size_t pos = 0;
    std::shared_ptr<std::u32string> orig_str;
    for (gui::GlyphLayout& gl : cur_info)
    {
        orig_str = gl.orig_string;
        if (orig_str)
            break;
    }
    if (!orig_str)
        goto break_glyph_layouts;

    pos = orig_str->find(ia, 0);
    while (pos != std::u32string::npos)
    {
        size_t newline_pos = orig_str->find(U'\n', pos + ia.size());
        size_t space_pos = orig_str->find(U' ', pos + ia.size());
        size_t end_pos = std::u32string::npos;
        if (newline_pos != std::u32string::npos ||
            space_pos != std::u32string::npos)
        {
            if (space_pos > newline_pos)
                end_pos = newline_pos;
            else
                end_pos = space_pos;
        }
        else
            end_pos = orig_str->size();
        std::u32string name = orig_str->substr(pos + ia.size(),
            end_pos - pos - ia.size());
        if (name.rfind(U"https://", 0) == 0 ||
            name.rfind(U"http://", 0) == 0)
        {
            pos = orig_str->find(ia, pos + ia.size());
            continue;
        }
        for (size_t p = pos + ia.size(); p < end_pos; p++)
            addon_names.insert((int)p);
        pos = orig_str->find(ia, pos + ia.size());
    }

    for (gui::GlyphLayout& gl : cur_info)
    {
        for (int c : gl.cluster)
        {
            if (addon_names.find(c) != addon_names.end())
            {
                gl.flags |= gui::GLF_URL;
                continue;
            }
        }
    }

break_glyph_layouts:
    gui::IGUIFont* font = GUIEngine::getFont();
    gui::breakGlyphLayouts(cur_info, getChatTextWidth(),
        font->getInverseShaping(), font->getScale());
    
    return orig_str;
}   // shapeChatParagraph
#endif

// ----------------------------------------------------------------------------
void NetworkingLobby::reshapeMessages(const Paragraph& only)
{
#ifndef SERVER_ONLY
    if (m_chat_messages.empty())
        return;
    std::vector<GlyphLayout> history;
    history.reserve(m_server_info_full.size());
    auto glyph = m_server_info_full.begin();
    while (glyph != m_server_info_full.end())
    {
        const auto paragraph = glyph->orig_string;
        auto found = m_chat_messages.find(paragraph);
        if (!paragraph || found == m_chat_messages.end() || (only && paragraph != only))
        {
            history.push_back(std::move(*glyph++));
            continue;
        }
        auto message = std::move(found->second);
        m_chat_messages.erase(found);
        core::stringw text = message.prefix + message.original;
        if (message.show_translation)
        {
            auto prefix = message.prefix;
            prefix.removeChars(L"\u200e\u200f");
            text = core::stringw(L"\u2068") + prefix + L"\u2069" + message.translated;
        }
        if (m_translation_ready)
            text += StringUtils::utf32ToWide(translation_suffix);
        std::vector<GlyphLayout> replacement;
        auto shaped = shapeChatParagraph(text, replacement);
        if (message.show_translation)
        {
            for (auto& layout : replacement)
                layout.flags &= ~gui::GLF_URL;
        }
        if (shaped)
            m_chat_messages.emplace(shaped, std::move(message));
        history.insert(history.end(), replacement.begin(), replacement.end());
        do { ++glyph; } while (glyph != m_server_info_full.end() &&
            (glyph->orig_string == paragraph || (glyph->flags & gui::GLF_BREAKTEXT_NEWLINE)));
    }
    m_server_info_full.swap(history);
    m_chat_line_ends.clear();
    indexChatLines(0);
    updateServerInfos();
#endif
}   // reshapeMessages

// ----------------------------------------------------------------------------
void NetworkingLobby::beginTranslationProbe()
{
#ifndef SERVER_ONLY
    if (!ChatTranslationRequest::isConfigured())
    {
        if (!(UserConfigParams::m_chat_translation_url == ""))
            Log::info("ChatTranslation", "Disabled: check internet permission, URL and API key configuration.");
        return;
    }
    m_ui_target = ChatTranslationRequest::targetForLocale(translations->getCurrentLanguageTag());
    m_translation_request = std::make_shared<ChatTranslationRequest>(
        ChatTranslationRequest::PROBE, "Hello", m_ui_target);
    m_translation_request->queue();
#endif
}   // beginTranslationProbe

// ----------------------------------------------------------------------------
void NetworkingLobby::stopTranslation()
{
    if (m_translation_request)
        m_translation_request->cancel();
    m_translation_request.reset();
    m_pending_paragraph.reset();
    m_pending_draft = L"";
    m_ui_target.clear();
    m_reply_language.clear();
    if (m_translation_ready)
    {
        m_translation_ready = false;
        reshapeMessages();
    }
    updateTranslateButton();
}   // stopTranslation

// ----------------------------------------------------------------------------
void NetworkingLobby::updateTranslation()
{
#ifndef SERVER_ONLY
    if (!m_translation_request || !m_translation_request->isDone())
        return;
    auto request = std::move(m_translation_request);
    core::stringw result;
    std::string detected;
    if (!request->readTranslation(&result, &detected))
    {
        Log::info("ChatTranslation", "%s failed for target '%s' (HTTP %ld); hiding translation controls.",
            request->m_type == ChatTranslationRequest::PROBE ? "Probe" : "Translation",
            request->m_type == ChatTranslationRequest::DRAFT ? m_reply_language.c_str() : m_ui_target.c_str(),
            request->getHTTPStatus());
        stopTranslation();
        return;
    }
    switch (request->m_type)
    {
    case ChatTranslationRequest::PROBE:
        Log::info("ChatTranslation", "Probe succeeded for target '%s'; enabling translation controls.",
            m_ui_target.c_str());
        m_translation_ready = true;
        reshapeMessages();
        break;
    case ChatTranslationRequest::DRAFT:
        if (!m_pending_draft.empty() && m_chat_box->getText() == m_pending_draft)
            m_chat_box->setText(result);
        m_pending_draft = L"";
        break;
    case ChatTranslationRequest::MESSAGE:
        {
            auto found = m_chat_messages.find(m_pending_paragraph);
            if (found != m_chat_messages.end())
            {
                found->second.translated = result;
                found->second.language = m_reply_language = detected;
                found->second.show_translation = true;
                reshapeMessages(m_pending_paragraph);
            }
            m_pending_paragraph.reset();
        }
        break;
    }
    updateTranslateButton();
#endif
}   // updateTranslation

// ----------------------------------------------------------------------------
void NetworkingLobby::translateMessage(const Paragraph& paragraph)
{
    if (!m_translation_ready || m_translation_request)
        return;
    auto found = m_chat_messages.find(paragraph);
    if (found == m_chat_messages.end())
        return;
    auto& message = found->second;
    if (!message.translated.empty())
    {
        message.show_translation = !message.show_translation;
        if (message.show_translation)
            m_reply_language = message.language;
        reshapeMessages(paragraph);
        updateTranslateButton();
        return;
    }
    m_pending_paragraph = paragraph;
    m_translation_request = std::make_shared<ChatTranslationRequest>(ChatTranslationRequest::MESSAGE,
        StringUtils::wideToUtf8(message.original), m_ui_target);
    m_translation_request->queue();
    updateTranslateButton();
}   // translateMessage

// ----------------------------------------------------------------------------
void NetworkingLobby::updateTranslateButton()
{
    const bool show = m_translation_ready;
    const std::string width = show ? "10%" : "0";
    const std::string swidth = show ? "1%" : "0";
    if (m_translate_button->m_properties[PROP_WIDTH] != width)
    {
        m_translate_button->m_properties[PROP_WIDTH] = width;
        Widget* tds = getWidget("translate-draft-spacer");
        assert(tds != NULL);
        tds->m_properties[PROP_WIDTH] = swidth;
        calculateLayout();
        m_chat_box->moveIrrlichtElement();
        m_translate_button->moveIrrlichtElement();
        tds->moveIrrlichtElement();
        m_send_button->moveIrrlichtElement();
        m_emoji_button->moveIrrlichtElement();
    }
    m_translate_button->setVisible(show);
    m_translate_button->setActive(show && !m_reply_language.empty() && !m_translation_request);
}   // updateTranslateButton

// ----------------------------------------------------------------------------
void NetworkingLobby::translateDraft()
{
    if (!m_translation_ready || m_translation_request || m_reply_language.empty())
        return;
    m_pending_draft = m_chat_box->getText();
    if (m_pending_draft.empty())
        return;
    m_translation_request = std::make_shared<ChatTranslationRequest>(ChatTranslationRequest::DRAFT,
        StringUtils::wideToUtf8(m_pending_draft), m_reply_language);
    m_translation_request->queue();
    updateTranslateButton();
    m_chat_box->setFocusForPlayer(PLAYER_ID_GAME_MASTER);
}   // translateDraft

// ----------------------------------------------------------------------------
void NetworkingLobby::onTextUpdated()
{
    if (!m_pending_draft.empty() && m_chat_box->getText() != m_pending_draft)
        m_pending_draft = L"";
}   // onTextUpdated

// ----------------------------------------------------------------------------
void NetworkingLobby::onResize()
{
    Screen::onResize();
    
    // Preserve relative scroll position
    float relative_pos = 0.0f;
    if (m_chat_scrollbar && m_chat_scrollbar->getMax() > 0)
    {
        relative_pos = (float)m_chat_scroll_pos / (float)m_chat_scrollbar->getMax();
    }
    
    rewrapChatHistory();
    
    // Update scrollbar with new dimensions
    updateChatScrollbar();
    
    // Restore relative scroll position
    if (m_chat_scrollbar && !m_chat_auto_scroll)
    {
        m_chat_scroll_pos = (s32)(relative_pos * m_chat_scrollbar->getMax());
        m_chat_scrollbar->setPos(m_chat_scroll_pos);
    }
    
    // Update scrollbar position
    if (m_chat_scrollbar && m_text_bubble && m_text_bubble->getIrrlichtElement())
    {
        irr::core::rect<s32> text_rect = m_text_bubble->getIrrlichtElement()->getAbsolutePosition();
        s32 scrollbar_width = getChatScrollbarWidth();
        
        irr::core::rect<s32> scrollbar_rect(
            text_rect.LowerRightCorner.X - scrollbar_width,
            text_rect.UpperLeftCorner.Y,
            text_rect.LowerRightCorner.X,
            text_rect.LowerRightCorner.Y
        );
        m_chat_scrollbar->setRelativePosition(scrollbar_rect);
    }
    
    updateChatText(true);

    int header_text_width =
        GUIEngine::getTitleFont()->getDimension(m_header_text.c_str()).Width;
    if ((m_header->m_w < header_text_width && m_header->getScrollSpeed() == 0.0f) ||
        (m_header->m_w >= header_text_width && m_header->getScrollSpeed() != 0.0f))
    {
        m_header->getIrrlichtElement()->remove();
        GUIEngine::getGUIEnv()->getRootGUIElement()->setChildEnd(m_back_widget->getIrrlichtElement());
        m_header->setScrollSpeed(m_header->m_w < header_text_width ? 0.5f: 0.0f);
        m_header->add();
        m_header->setText(m_header_text, true);
        GUIEngine::getGUIEnv()->getRootGUIElement()->setChildEnd(NULL);
    }
    m_header_text_width = header_text_width;
}   // onResize

// ----------------------------------------------------------------------------
void NetworkingLobby::updateServerInfos()
{
#ifndef SERVER_ONLY
    if (GUIEngine::getCurrentScreen() != this || !m_chat_text)
        return;

    updateChatScrollbar();
    m_text_bubble->setText(L"", false);
    m_chat_text->setVisible(true);
    updateChatText(true);
#endif
}   // updateServerInfos

// ----------------------------------------------------------------------------
s32 NetworkingLobby::getChatScrollbarWidth() const
{
    irr::gui::IGUISkin* skin = GUIEngine::getGUIEnv()->getSkin();
    return skin ? skin->getSize(irr::gui::EGDS_SCROLLBAR_SIZE) : 20;
}   // getChatScrollbarWidth

// ----------------------------------------------------------------------------
s32 NetworkingLobby::getChatTextWidth() const
{
    return std::max(1,
        m_text_bubble->getDimension().Width - getChatScrollbarWidth());
}   // getChatTextWidth

// ----------------------------------------------------------------------------
void NetworkingLobby::indexChatLines(size_t start)
{
    for (size_t index = start; index < m_server_info_full.size(); index++)
    {
        if (m_server_info_full[index].flags & gui::GLF_NEWLINE)
            m_chat_line_ends.push_back(index);
    }
}   // indexChatLines

// ----------------------------------------------------------------------------
void NetworkingLobby::rewrapChatHistory()
{
#ifndef SERVER_ONLY
    gui::IGUIFont* font = GUIEngine::getFont();
    gui::breakGlyphLayouts(m_server_info_full, getChatTextWidth(),
        font->getInverseShaping(), font->getScale());
    m_chat_line_ends.clear();
    indexChatLines(0);
#endif
}   // rewrapChatHistory

// ----------------------------------------------------------------------------
void NetworkingLobby::updateChatText(bool refresh_glyphs)
{
#ifndef SERVER_ONLY
    if (!m_chat_text || !m_chat_text->isVisible())
        return;
    gui::IGUIFont* font = m_chat_text->getActiveFont();
    const s32 line_height = font->getHeightPerLine();
    const s32 height = m_text_bubble->getDimension().Height;
    if (line_height <= 0 || height <= 0 || m_chat_line_ends.empty())
    {
        m_chat_text->clearGlyphLayouts();
        return;
    }
    const size_t first = m_chat_scroll_pos / line_height;
    const size_t viewport_lines = (height + line_height - 1) / line_height;
    const size_t count = std::min(viewport_lines + 1,
        m_chat_line_ends.size() - first);
    if (refresh_glyphs)
    {
        const size_t begin = first == 0 ? 0 : m_chat_line_ends[first - 1] + 1;
        const size_t end = m_chat_line_ends[first + count - 1];
        std::vector<gui::GlyphLayout> visible(m_server_info_full.begin() + begin,
            m_server_info_full.begin() + end);
        m_chat_text->setGlyphLayouts(visible);
    }
    const s32 top = -(m_chat_scroll_pos % line_height);
    const float natural_line_height = font->getFaceFontMaxHeight() * font->getScale();
    const s32 content_height = (s32)std::ceil(count * natural_line_height);
    m_chat_text->setRelativePosition(core::recti(0, top, getChatTextWidth(),
        top + content_height));
#endif
}   // updateChatText

// ----------------------------------------------------------------------------
void NetworkingLobby::onUpdate(float delta)
{
    if (m_swipe)
        m_swipe->updateScrollCoasting();

    m_addon_install = NULL;
    if (NetworkConfig::get()->isServer() || !STKHost::existHost())
        return;

    updateTranslation();

    if (m_header->getText() != m_header_text)
    {
        m_header_text_width =
            GUIEngine::getTitleFont()->getDimension(m_header_text.c_str()).Width;
        m_header->getIrrlichtElement()->remove();
        if (m_header_text_width > m_header->m_w)
        {
            m_header->setScrollSpeed(0.5f);
            m_header->add();
            m_header->setText(m_header_text, true);
        }
        else
        {
            m_header->setScrollSpeed(0);
            m_header->add();
            m_header->setText(m_header_text, true);
        }
        // Make sure server name is not clickable for URL
        m_header->getIrrlichtElement<IGUIStaticText>()->setMouseCallback(nullptr);
    }

    if (m_header_text_width > m_header->m_w)
    {
        m_header->update(delta);
        if (m_header->scrolledOff())
            m_header->setText(m_header->getText(), true);
    }

    if (m_reload_server_info)
    {
        m_reload_server_info = false;
        updateServerInfos();
    }
    
    // Check if scrollbar position changed
    if (m_chat_scrollbar && m_chat_scrollbar->isVisible())
    {
        s32 current_pos = m_chat_scrollbar->getPos();
        if (current_pos != m_chat_scroll_pos)
            updateChatScrollPosition();
    }

    if (m_has_auto_start_in_server)
    {
        m_start_button->setLabel(m_ready_text);
    }
    else
        m_start_button->setLabel(m_start_text);

    m_start_button->setVisible(false);

    m_config_button->setLabel(m_configuration_text);
    m_config_button->setVisible(false);
    m_config_button->setImage(m_config_texture);
    m_client_live_joinable = false;

    if (m_player_list && StkTime::getMonoTimeMs() > m_ping_update_timer)
    {
        m_ping_update_timer = StkTime::getMonoTimeMs() + 2000;
        updatePlayerPings();
    }

    auto cl = LobbyProtocol::get<ClientLobby>();
    if (cl && UserConfigParams::m_lobby_chat)
    {
        if (cl->serverEnabledChat() && !m_send_button->isActivated())
        {
            m_chat_box->setActive(true);
            m_send_button->setActive(true);
            m_emoji_button->setActive(true);
        }
        else if (!cl->serverEnabledChat() && m_send_button->isActivated())
        {
            m_chat_box->setActive(false);
            m_send_button->setActive(false);
            m_emoji_button->setActive(false);
        }
    }
    if (cl && cl->isWaitingForGame())
    {
        m_start_button->setVisible(false);
        m_timeout_message->setVisible(true);
        auto progress = cl->getGameStartedProgress();
        core::stringw msg;
        core::stringw current_track;
        Track* t = cl->getPlayingTrack();
        if (t)
            current_track = t->getName();
        std::string missing_addon_track_id;
        // Show addon identity so player can install it live in lobby
        if (current_track.empty())
        {
            std::string track_id = cl->getPlayingTrackIdent();
            if (StringUtils::startsWith(track_id, "addon_"))
            {
                missing_addon_track_id = track_id.substr(6).c_str();
                current_track = missing_addon_track_id.c_str();
            }
        }
        if (progress.first != std::numeric_limits<uint32_t>::max())
        {
            if (!current_track.empty())
            {
                //I18N: In the networking lobby, show when player is required to
                //wait before the current game finish with remaining time,
                //showing the current track name inside bracket
                msg = _("Please wait for the current game's (%s) end, "
                    "estimated remaining time: %s.", current_track,
                    StringUtils::timeToString((float)progress.first).c_str());
            }
            else
            {
                //I18N: In the networking lobby, show when player is required
                //to wait before the current game finish with remaining time
                msg = _("Please wait for the current game's end, "
                    "estimated remaining time: %s.",
                    StringUtils::timeToString((float)progress.first).c_str());
            }
        }
        else if (progress.second != std::numeric_limits<uint32_t>::max())
        {
            if (!current_track.empty())
            {
                //I18N: In the networking lobby, show when player is required
                //to wait before the current game finish with progress in
                //percent, showing the current track name inside bracket
                msg = _("Please wait for the current game's (%s) end, "
                    "estimated progress: %s%.", current_track,
                    progress.second);
            }
            else
            {
                //I18N: In the networking lobby, show when player is required
                //to wait before the current game finish with progress in
                //percent
                msg = _("Please wait for the current game's end, "
                    "estimated progress: %d%.", progress.second);
            }
        }
        else
        {
            //I18N: In the networking lobby, show when player is required to
            //wait before the current game finish
            msg = _("Please wait for the current game's end.");
        }

        // You can live join or spectator if u have the current play track
        // and network timer is synchronized, and no game protocols exist
        bool no_gep = !RaceEventManager::get() ||
            RaceEventManager::get()->protocolStopped();
        bool no_gp = GameProtocol::emptyInstance();
        if (t &&
            STKHost::get()->getNetworkTimerSynchronizer()->isSynchronised() &&
            cl->isServerLiveJoinable() && no_gep && no_gp)
        {
            m_client_live_joinable = true;
        }
        else
            m_client_live_joinable = false;

        m_timeout_message->setText(msg, false);
        m_cur_starting_timer = std::numeric_limits<int64_t>::max();
#ifndef SERVER_ONLY
        if (!GUIEngine::ModalDialog::isADialogActive() &&
            !ScreenKeyboard::isActive())
        {
            m_addon_install = addons_manager->getAddon(
                Addon::createAddonId(missing_addon_track_id));
            if (m_addon_install)
            {
                m_config_button->setLabel(m_install_addon_text);
                m_config_button->setImage(m_addon_texture);
                m_config_button->setVisible(true);
                return;
            }
        }
#endif

        if (m_client_live_joinable)
        {
            if (RaceManager::get()->supportsLiveJoining())
            {
                m_start_button->setVisible(true);
                m_start_button->setLabel(m_live_join_text);
            }
            else
                m_start_button->setVisible(false);
            m_config_button->setLabel(m_spectate_text);
            m_config_button->setImage(m_spectate_texture);
            m_config_button->setVisible(true);
        }
        return;
    }

    if (m_has_auto_start_in_server && m_player_list)
    {
        m_timeout_message->setVisible(true);
        unsigned cur_player = m_player_list->getItemCount();
        if (cur_player >= m_min_start_game_players &&
            m_cur_starting_timer == std::numeric_limits<int64_t>::max())
        {
            m_cur_starting_timer = (int64_t)StkTime::getMonoTimeMs() +
                (int64_t)(m_start_timeout * 1000.0);
        }
        else if (cur_player < m_min_start_game_players)
        {
            m_cur_starting_timer = std::numeric_limits<int64_t>::max();
            //I18N: In the networking lobby, display the number of players
            //required to start a game for owner-less server
            core::stringw msg =
                _P("Game will start if there is more than %i player.",
               "Game will start if there are more than %i players.",
               /* to pick the plural form */       (int)(m_min_start_game_players - 1),
               /* to insert in the final string */ (int)(m_min_start_game_players - 1));
            m_timeout_message->setText(msg, false);
        }

        if (m_cur_starting_timer != std::numeric_limits<int64_t>::max())
        {
            int64_t remain = (m_cur_starting_timer -
                (int64_t)StkTime::getMonoTimeMs()) / 1000;
            if (remain < 0)
                remain = 0;
            //I18N: In the networking lobby, display the starting timeout
            //for owner-less server to begin a game
            core::stringw msg = _P("Starting after %i second, "
                "or once everyone has pressed the 'Ready' button.",
                "Starting after %i seconds, "
                "or once everyone has pressed the 'Ready' button.",
                /* to pick the plural form */       (int)remain,
                /* to insert in the final string */ (int)remain);
            m_timeout_message->setText(msg, false);
        }
    }
    else
    {
        m_timeout_message->setVisible(false);
    }

    if (m_state == LS_ADD_PLAYERS)
    {
        if (m_chat_text)
            m_chat_text->setVisible(false);
        m_text_bubble->setText(_("Everyone:\nPress the 'Select' button to "
                                          "join the game"), false);
        m_start_button->setVisible(false);
        if (!GUIEngine::ModalDialog::isADialogActive())
        {
            input_manager->getDeviceManager()->setAssignMode(DETECT_NEW);
            input_manager->getDeviceManager()->mapFireToSelect(true);
        }
        return;
    }

    m_start_button->setVisible(false);
    if (!cl || !cl->isLobbyReady())
    {
        if (m_chat_text)
            m_chat_text->setVisible(false);
        core::stringw connect_msg;
        if (m_joined_server)
        {
            connect_msg = StringUtils::loadingDots(
                _("Connecting to server %s", m_joined_server->getName()));
        }
        else
        {
            connect_msg =
                StringUtils::loadingDots(_("Finding a quick play server"));
        }
        m_text_bubble->setText(connect_msg, false);
        m_start_button->setVisible(false);
    }

    m_config_button->setVisible(STKHost::get()->isAuthorisedToControl() &&
        m_server_configurable);

    if (STKHost::get()->isAuthorisedToControl() ||
        (m_has_auto_start_in_server &&
        m_cur_starting_timer != std::numeric_limits<int64_t>::max()))
    {
        m_start_button->setVisible(true);
    }

}   // onUpdate

// ----------------------------------------------------------------------------
void NetworkingLobby::updatePlayerPings()
{
    auto peer_pings = STKHost::get()->getPeerPings();
    for (auto& p : m_player_names)
    {
        core::stringw name_with_ping = p.second.m_user_name;
        const core::stringw& flag = StringUtils::getCountryFlag(
            p.second.m_country_code);
        if (!flag.empty())
        {
            name_with_ping += L" ";
            name_with_ping += flag;
        }
        auto host_online_ids = StringUtils::splitToUInt(p.first, '_');
        if (host_online_ids.size() != 3)
            continue;
        unsigned ping = 0;
        uint32_t host_id = host_online_ids[0];
        if (peer_pings.find(host_id) != peer_pings.end())
            ping = peer_pings.at(host_id);
        if (ping != 0)
        {
            name_with_ping = StringUtils::insertValues(L"%s (%dms)",
                name_with_ping, ping);
        }
        else
            continue;
        int id = m_player_list->getItemID(p.first);
        if (id != -1)
        {
            m_player_list->renameItem(id, name_with_ping, p.second.m_icon_id);
            // Don't show chosen team color for spectator
            if (p.second.isSpectator())
                m_player_list->markItemRed(id, false/*red*/);
            else if (p.second.m_kart_team == KART_TEAM_RED)
                m_player_list->markItemRed(id);
            else if (p.second.m_kart_team == KART_TEAM_BLUE)
                m_player_list->markItemBlue(id);
        }
    }
}   // updatePlayerPings

// ----------------------------------------------------------------------------
bool NetworkingLobby::onEnterPressed(const irr::core::stringw& text)
{
    m_pending_draft = L"";
    if (auto cl = LobbyProtocol::get<ClientLobby>())
    {
        if (!text.empty())
        {
            if (text[0] == L'/' && text.size() > 1)
            {
                std::string cmd = StringUtils::wideToUtf8(text);
                cl->handleClientCommand(cmd.erase(0, 1));
            }
            else
                cl->sendChat(text, KART_TEAM_NONE);
            scrollChatToBottom();
        }
    }
    return true;
}   // onEnterPressed

// ----------------------------------------------------------------------------
void NetworkingLobby::eventCallback(Widget* widget, const std::string& name,
                                    const int playerID)
{
    if (name == m_back_widget->m_properties[PROP_ID])
    {
        StateManager::get()->escapePressed();
        return;
    }
    else if (name == m_player_list->m_properties[GUIEngine::PROP_ID])
    {
        auto host_online_local_ids = StringUtils::splitToUInt
            (m_player_list->getSelectionInternalName(), '_');
        if (host_online_local_ids.size() != 3)
        {
            return;
        }
        LobbyPlayer& lp =
            m_player_names.at(m_player_list->getSelectionInternalName());
        // For client server AI it doesn't make any sense to open the dialog
        // There is no way to kick or add handicap to them
        if (STKHost::get()->isClientServer() > 0 && lp.isAI())
            return;
        new NetworkPlayerDialog(host_online_local_ids[0],
            host_online_local_ids[1], host_online_local_ids[2],
            lp.m_user_name, lp.m_country_code, lp.m_kart_team != KART_TEAM_NONE,
            lp.m_handicap);
    }   // click on a user
    else if (name == m_send_button->m_properties[PROP_ID])
    {
        onEnterPressed(m_chat_box->getText());
        m_chat_box->setText("");
        m_chat_box->setFocusForPlayer(PLAYER_ID_GAME_MASTER);
    }   // send chat message
    else if (name == "translate-draft")
        translateDraft();
    else if (name == m_emoji_button->m_properties[PROP_ID] &&
        !ScreenKeyboard::isActive())
    {
        EmojiKeyboard* ek = new EmojiKeyboard(1.0f, 0.40f,
            m_chat_box->getIrrlichtElement<CGUIEditBox>());
        ek->init();
    }
    else if (name == m_start_button->m_properties[PROP_ID])
    {
        if (m_client_live_joinable)
        {
            auto cl = LobbyProtocol::get<ClientLobby>();
            if (cl)
                cl->startLiveJoinKartSelection();
        }
        else
        {
            // Send a message to the server to start
            NetworkString start(PROTOCOL_LOBBY_ROOM);
            start.addUInt8(LobbyProtocol::LE_REQUEST_BEGIN);
            STKHost::get()->sendToServer(&start, true);
        }
    }
    else if (name == m_config_button->m_properties[PROP_ID])
    {
#ifndef SERVER_ONLY
        if (m_addon_install)
        {
            AddonsPack::install(m_addon_install->getDirName());
            return;
        }
#endif
        auto cl = LobbyProtocol::get<ClientLobby>();
        if (m_client_live_joinable && cl)
        {
            NetworkString start(PROTOCOL_LOBBY_ROOM);
            start.setSynchronous(true);
            start.addUInt8(LobbyProtocol::LE_LIVE_JOIN)
                // is spectating
                .addUInt8(1);
            STKHost::get()->sendToServer(&start, true);
            return;
        }
        if (cl)
        {
            new ServerConfigurationDialog(
                RaceManager::get()->isSoccerMode() &&
                cl->getGameSetup()->isSoccerGoalTarget());
        }
    }
}   // eventCallback

// ----------------------------------------------------------------------------
void NetworkingLobby::unloaded()
{
    delete m_icon_bank;
    m_icon_bank = NULL;
}   // unloaded

// ----------------------------------------------------------------------------
void NetworkingLobby::tearDown()
{
    stopTranslation();
    if (m_state == LS_ADD_PLAYERS)
    {
        UserConfigParams::m_enable_network_splitscreen = false;
        NetworkConfig::get()->cleanNetworkPlayers();
        NetworkConfig::get()->addNetworkPlayer(
            input_manager->getDeviceManager()->getLatestUsedDevice(),
            PlayerManager::getCurrentPlayer(), HANDICAP_NONE);
        NetworkConfig::get()->doneAddingNetworkPlayers();
    }

    gui::IGUIStaticText* st =
        m_text_bubble->getIrrlichtElement<gui::IGUIStaticText>();

    EventHandler::get()->releaseMouse(st);
    delete m_swipe;
    m_swipe = NULL;

    st->setMouseCallback(nullptr);
    if (m_chat_text)
    {
        m_chat_text->remove();
        m_chat_text = NULL;
    }
    m_player_list = NULL;
    m_joined_server.reset();
    m_header_text = _("Lobby");
    if (m_header)
        m_header->setText(m_header_text, true);
    m_header_text_width = 0;
    
    // Cleanup scrollbar
    if (m_chat_scrollbar)
    {
        m_chat_scrollbar->remove();
        m_chat_scrollbar->drop();
        m_chat_scrollbar = NULL;
    }
    m_chat_scroll_pos = 0;
    m_chat_auto_scroll = true;
    
    // Server has a dummy network lobby too
    if (!NetworkConfig::get()->isClient())
        return;
    input_manager->getDeviceManager()->mapFireToSelect(false);
    if (!m_assigned_players)
        input_manager->getDeviceManager()->setAssignMode(NO_ASSIGN);
}   // tearDown

// ----------------------------------------------------------------------------
bool NetworkingLobby::onEscapePressed()
{
    if (NetworkConfig::get()->isAddingNetworkPlayers())
        NetworkConfig::get()->cleanNetworkPlayers();
    m_joined_server.reset();
    m_header_text = _("Lobby");
    m_header_text_width = 0;
    
    // Reset chat scroll on disconnect
    m_chat_messages.clear();
    m_server_info_full.clear();
    m_chat_line_ends.clear();
    m_chat_scroll_pos = 0;
    m_chat_auto_scroll = true;
    if (m_chat_scrollbar)
        m_chat_scrollbar->setPos(0);
    
    input_manager->getDeviceManager()->mapFireToSelect(false);
    input_manager->getDeviceManager()->setAssignMode(NO_ASSIGN);
    STKHost::get()->shutdown();
    return true; // close the screen
}   // onEscapePressed

// ----------------------------------------------------------------------------
void NetworkingLobby::updatePlayers()
{
    // In GUI-less server this function will be called without proper
    // initialisation
    if (!m_player_list)
        return;

    std::string selected_name = m_player_list->getSelectionInternalName();
    m_player_list->clear();
    m_player_names.clear();

    auto cl = LobbyProtocol::get<ClientLobby>();
    if (!cl)
        return;

    const auto& players = cl->getLobbyPlayers();
    if (players.empty())
        return;

    irr::gui::STKModifiedSpriteBank* icon_bank = m_icon_bank;
    for (unsigned i = 0; i < players.size(); i++)
    {
        const LobbyPlayer& player = players[i];
        if (icon_bank)
        {
            m_player_list->setIcons(icon_bank);
            icon_bank = NULL;
        }
        KartTeam cur_team = player.m_kart_team;
        const std::string internal_name =
            StringUtils::toString(player.m_host_id) + "_" +
            StringUtils::toString(player.m_online_id) + "_" +
            StringUtils::toString(player.m_local_player_id);
        core::stringw player_name = player.m_user_name;
        const core::stringw& flag = StringUtils::getCountryFlag(
            player.m_country_code);
        if (!flag.empty())
        {
            player_name += L" ";
            player_name += flag;
        }
        m_player_list->addItem(internal_name, player_name,
            player.m_icon_id);
        // Don't show chosen team color for spectator
        if (player.isSpectator())
            m_player_list->markItemRed(i, false/*red*/);
        else if (cur_team == KART_TEAM_RED)
            m_player_list->markItemRed(i);
        else if (cur_team == KART_TEAM_BLUE)
            m_player_list->markItemBlue(i);
        m_player_names[internal_name] = player;
    }
    updatePlayerPings();
    if (!selected_name.empty())
    {
        int id = m_player_list->getItemID(selected_name);
        if (id != -1)
            m_player_list->setSelectionID(id);
    }
}   // updatePlayers

// ----------------------------------------------------------------------------
void NetworkingLobby::openSplitscreenDialog(InputDevice* device)
{
    new SplitscreenPlayerDialog(device);
}   // openSplitscreenDialog

// ----------------------------------------------------------------------------
void NetworkingLobby::addSplitscreenPlayer(irr::core::stringw name)
{
    if (!m_player_list)
        return;
    m_player_list->setIcons(m_icon_bank);
    m_player_list->addItem(StringUtils::wideToUtf8(name), name, 1);
}   // addSplitscreenPlayer

// ----------------------------------------------------------------------------
void NetworkingLobby::finishAddingPlayers()
{
    m_state = LS_CONNECTING;
    std::make_shared<ConnectToServer>(m_joined_server)->requestStart();
    m_start_button->setVisible(false);
    m_chat_box->clearListeners();
    if (UserConfigParams::m_lobby_chat)
    {
        m_chat_box->addListener(this);
        m_chat_box->setVisible(true);
        m_chat_box->setActive(true);
        m_send_button->setVisible(true);
        m_send_button->setActive(true);
        m_emoji_button->setVisible(true);
        m_emoji_button->setActive(true);
    }
    else
    {
        m_chat_box->setText(_("Chat is disabled, enable in options menu."));
        m_chat_box->setVisible(true);
        m_chat_box->setActive(false);
        m_send_button->setVisible(true);
        m_send_button->setActive(false);
        m_emoji_button->setVisible(true);
        m_emoji_button->setActive(false);
    }
    if (UserConfigParams::m_lobby_chat)
        beginTranslationProbe();
}   // finishAddingPlayers

// ----------------------------------------------------------------------------
void NetworkingLobby::cleanAddedPlayers()
{
    if (!m_player_list)
        return;
    m_player_list->clear();
    m_player_names.clear();
}   // cleanAddedPlayers

// ----------------------------------------------------------------------------
void NetworkingLobby::initAutoStartTimer(bool grand_prix_started,
                                         unsigned min_players,
                                         float start_timeout,
                                         unsigned server_max_player)
{
    if (min_players == 0 || start_timeout == 0.0f)
        return;

    m_has_auto_start_in_server = true;
    m_min_start_game_players = grand_prix_started ? 0 : min_players;
    m_start_timeout = start_timeout;
}   // initAutoStartTimer

// ----------------------------------------------------------------------------
void NetworkingLobby::setStartingTimerTo(float t)
{
    m_cur_starting_timer =
        (int64_t)StkTime::getMonoTimeMs() + (int64_t)(t * 1000.0f);
}   // setStartingTimerTo

// ----------------------------------------------------------------------------
void NetworkingLobby::setJoinedServer(std::shared_ptr<Server> server)
{
    m_chat_messages.clear();
    m_reply_language.clear();
    if (m_translation_request && (m_translation_request->m_type == ChatTranslationRequest::MESSAGE ||
        m_translation_request->m_type == ChatTranslationRequest::DRAFT))
    {
        m_translation_request->cancel();
        m_translation_request.reset();
        m_pending_paragraph.reset();
        m_pending_draft = L"";
    }
    if (m_chat_text)
        updateTranslateButton();
    m_joined_server = server;
    m_chat_line_ends.clear();
    m_server_info_full.clear();
    m_header_text = _("Lobby");
    // Reset scroll position when joining new server
    m_chat_scroll_pos = 0;
    m_chat_auto_scroll = true;
    if (m_chat_scrollbar)
        m_chat_scrollbar->setPos(0);
}   // setJoinedServer

// ----------------------------------------------------------------------------
void NetworkingLobby::initChatScrollbar()
{
#ifndef SERVER_ONLY
    irr::core::rect<s32> text_rect = m_text_bubble->getIrrlichtElement()->getAbsolutePosition();
    s32 scrollbar_width = getChatScrollbarWidth();
    
    // Position scrollbar on the right side of text bubble
    irr::core::rect<s32> scrollbar_rect(
        text_rect.LowerRightCorner.X - scrollbar_width,
        text_rect.UpperLeftCorner.Y,
        text_rect.LowerRightCorner.X,
        text_rect.LowerRightCorner.Y
    );
    
    // Use a unique ID for the chat scrollbar so we can identify it in events
    const s32 CHAT_SCROLLBAR_ID = -1000;
    irr::gui::IGUIElement* parent = m_text_bubble->getIrrlichtElement()->getParent();
    if (!parent)
        return;
    
    m_chat_scrollbar = GUIEngine::getGUIEnv()->addScrollBar(false, scrollbar_rect,
        parent, CHAT_SCROLLBAR_ID);
    if (m_chat_scrollbar)
    {
        m_chat_scrollbar->grab();
        m_chat_scrollbar->setSubElement(true);
        m_chat_scrollbar->setTabStop(false);
        m_chat_scrollbar->setVisible(false);
        m_chat_scrollbar->setMax(0);
    }
#endif
}   // initChatScrollbar

// ----------------------------------------------------------------------------
void NetworkingLobby::updateChatScrollbar()
{
#ifndef SERVER_ONLY
    if (!m_chat_scrollbar || !m_text_bubble)
        return;
    
    gui::IGUIFont* font = GUIEngine::getFont();
    if (!font)
        return;
    
    const s32 visible_height = m_text_bubble->getDimension().Height;
    const s32 line_height = font->getHeightPerLine();
    const s32 total_height = (s32)m_chat_line_ends.size() * line_height;
    
    // Update scrollbar max and visibility
    s32 max_scroll = core::max_(0, total_height - visible_height);
    m_chat_scrollbar->setMax(max_scroll);
    if (m_chat_auto_scroll)
        m_chat_scrollbar->setPos(max_scroll);
    m_chat_scroll_pos = m_chat_scrollbar->getPos();
    
    if (max_scroll > 0)
    {
        m_chat_scrollbar->setVisible(true);
        m_chat_scrollbar->setSmallStep(line_height * 3);
        m_chat_scrollbar->setLargeStep((s32)(visible_height * 0.9f));
    }
    else
    {
        m_chat_scrollbar->setVisible(false);
    }
#endif
}   // updateChatScrollbar

// ----------------------------------------------------------------------------
void NetworkingLobby::updateChatScrollPosition()
{
#ifndef SERVER_ONLY
    if (!m_chat_scrollbar || !m_text_bubble)
        return;
    
    const s32 old_pos = m_chat_scroll_pos;
    m_chat_scroll_pos = m_chat_scrollbar->getPos();
    m_chat_auto_scroll = isChatAtBottom();
    const s32 line_height = GUIEngine::getFont()->getHeightPerLine();
    if (line_height > 0)
        updateChatText(old_pos / line_height != m_chat_scroll_pos / line_height);
#endif
}   // updateChatScrollPosition

// ----------------------------------------------------------------------------
bool NetworkingLobby::isChatAtBottom() const
{
    if (!m_chat_scrollbar)
        return true;
    
    s32 max_pos = m_chat_scrollbar->getMax();
    if (max_pos <= 0)
        return true;
    
    s32 current_pos = m_chat_scrollbar->getPos();
    // Consider at bottom if within 5 pixels of bottom
    return (max_pos - current_pos) <= 5;
}   // isChatAtBottom

// ----------------------------------------------------------------------------
void NetworkingLobby::scrollChatToBottom()
{
    if (m_chat_scrollbar)
    {
        m_chat_scrollbar->setPos(m_chat_scrollbar->getMax());
        updateChatScrollPosition();
    }
}   // scrollChatToBottom

// ----------------------------------------------------------------------------
bool NetworkingLobby::handleChatScrollEvent(const irr::SEvent& event)
{
#ifndef SERVER_ONLY
    if (!m_chat_scrollbar || !m_text_bubble)
        return false;
    
    irr::core::rect<s32> text_rect = m_text_bubble->getIrrlichtElement()->getAbsolutePosition();
    
    // Check if the mouse is over the chat area
    if (event.EventType == irr::EET_MOUSE_INPUT_EVENT)
    {
        irr::core::position2di mouse_pos(event.MouseInput.X, event.MouseInput.Y);
        
        if (text_rect.isPointInside(mouse_pos))
        {
            if (event.MouseInput.Event == irr::EMIE_MOUSE_WHEEL)
            {
                // Scroll with mouse wheel
                s32 line_height = GUIEngine::getFont()->getHeightPerLine();
                s32 scroll_delta = (s32)(event.MouseInput.Wheel * -line_height * 3);
                s32 new_pos = core::clamp(m_chat_scrollbar->getPos() + scroll_delta,
                    m_chat_scrollbar->getMin(), m_chat_scrollbar->getMax());
                m_chat_scrollbar->setPos(new_pos);
                updateChatScrollPosition();
                return true;
            }
        }
    }
    else if (event.EventType == irr::EET_GUI_EVENT)
    {
        if (event.GUIEvent.EventType == irr::gui::EGET_SCROLL_BAR_CHANGED)
        {
            if (event.GUIEvent.Caller == m_chat_scrollbar)
            {
                updateChatScrollPosition();
                return true;
            }
        }
    }
#endif
    return false;
}   // handleChatScrollEvent

// ----------------------------------------------------------------------------
/** Handle Page Up/Down events to scroll the chat
 * We don't check what is the currently focused element, as the chat is the
 * only thing in the screen for which paging input makes sense. This makes
 * it more convenient for players. */
void NetworkingLobby::handlePaging(bool page_up)
{
#ifndef SERVER_ONLY
    if (!m_chat_scrollbar || !m_chat_scrollbar->isVisible())
        return;
    s32 large_step = m_chat_scrollbar->getLargeStep();
    s32 new_pos = core::clamp((page_up) ? m_chat_scrollbar->getPos() - large_step :
                                          m_chat_scrollbar->getPos() + large_step,
                              m_chat_scrollbar->getMin(), m_chat_scrollbar->getMax());
    m_chat_scrollbar->setPos(new_pos);
    updateChatScrollPosition();
#endif
}   // handlePaging
