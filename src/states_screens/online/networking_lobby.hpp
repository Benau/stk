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

#ifndef HEADER_NETWORKING_LOBBY_HPP
#define HEADER_NETWORKING_LOBBY_HPP

#include "guiengine/screen.hpp"
#include "guiengine/widgets/text_box_widget.hpp"
#include "GlyphLayout.h"
#include <IGUIScrollBar.h>
#include <map>
#include <memory>
#include <utility>

class Addon;
class InputDevice;
class Server;
class ScrollSwipe;
enum KartTeam : int8_t;
struct LobbyPlayer;
namespace Online { class ChatTranslationRequest; }

namespace GUIEngine
{
    class ButtonWidget;
    class LabelWidget;
    class ListWidget;
    class IconButtonWidget;
    class TextBoxWidget;
}

namespace irr
{
    namespace gui
    {
        class IGUIStaticText;
        class STKModifiedSpriteBank;
    }
}

/**
  * \brief Handles the networking lobby
  * \ingroup states_screens
  */
class NetworkingLobby : public GUIEngine::Screen,
                        public GUIEngine::ScreenSingleton<NetworkingLobby>,
                        public GUIEngine::ITextBoxWidgetListener
{
private:
    enum LobbyState
    {
        LS_ADD_PLAYERS,
        LS_CONNECTING
    } m_state;

    friend class GUIEngine::ScreenSingleton<NetworkingLobby>;

    NetworkingLobby();

    uint64_t m_ping_update_timer;
    std::map<std::string, LobbyPlayer> m_player_names;
    std::shared_ptr<Server> m_joined_server;

    int m_header_text_width;
    
    // Chat scrollbar support
    irr::gui::IGUIScrollBar* m_chat_scrollbar;
    irr::gui::IGUIStaticText* m_chat_text;
    s32 m_chat_scroll_pos;
    bool m_chat_auto_scroll;
    std::vector<gui::GlyphLayout> m_server_info_full; // Full chat history (not trimmed)
    std::vector<size_t> m_chat_line_ends;

    struct TranslatableMessage
    {
        core::stringw prefix, original, translated;
        std::string language;
        bool show_translation;
        TranslatableMessage();
    };
    using Paragraph = std::shared_ptr<std::u32string>;
    std::map<Paragraph, TranslatableMessage> m_chat_messages;
    std::shared_ptr<Online::ChatTranslationRequest> m_translation_request;
    Paragraph m_pending_paragraph;
    core::stringw m_pending_draft;
    std::string m_ui_target, m_reply_language;
    bool m_translation_ready;
    GUIEngine::ButtonWidget* m_translate_button;

    void beginTranslationProbe();
    void updateTranslation();
    void stopTranslation();
    void updateTranslateButton();
    void translateDraft();
    void translateMessage(const Paragraph& paragraph);
    void reshapeMessages(const Paragraph& only = nullptr);
    Paragraph shapeChatParagraph(const core::stringw& text,
                                 std::vector<gui::GlyphLayout>& glyphs);

    core::stringw m_start_text, m_ready_text, m_live_join_text,
        m_configuration_text, m_spectate_text, m_install_addon_text,
        m_header_text;

    float m_start_timeout;
    int64_t m_cur_starting_timer;
    unsigned m_min_start_game_players;

    bool m_has_auto_start_in_server,
        m_server_configurable, m_client_live_joinable,
        m_reload_server_info, m_assigned_players;

    Addon* m_addon_install;
    video::ITexture* m_config_texture;
    video::ITexture* m_spectate_texture;
    video::ITexture* m_addon_texture;

    GUIEngine::IconButtonWidget* m_back_widget;
    GUIEngine::LabelWidget* m_header;
    GUIEngine::LabelWidget* m_text_bubble;
    GUIEngine::LabelWidget* m_timeout_message;
    GUIEngine::IconButtonWidget* m_start_button;
    GUIEngine::IconButtonWidget* m_config_button;
    GUIEngine::ListWidget* m_player_list;
    GUIEngine::TextBoxWidget* m_chat_box;
    GUIEngine::ButtonWidget* m_send_button;
    GUIEngine::ButtonWidget* m_emoji_button;

    irr::gui::STKModifiedSpriteBank* m_icon_bank;

    ScrollSwipe* m_swipe;

    /** \brief implement optional callback from parent class GUIEngine::Screen */
    virtual void unloaded() OVERRIDE;

    virtual void onTextUpdated() OVERRIDE;
    virtual bool onEnterPressed(const irr::core::stringw& text) OVERRIDE;
    void updatePlayerPings();
    s32 getChatTextWidth() const;
    void indexChatLines(size_t start);
    void rewrapChatHistory();
    void updateChatText(bool refresh_glyphs);

public:

    virtual void onUpdate(float delta) OVERRIDE;

    /** \brief implement callback from parent class GUIEngine::Screen */
    virtual void loadedFromFile() OVERRIDE;

    /** \brief implement callback from parent class GUIEngine::Screen */
    virtual void eventCallback(GUIEngine::Widget* widget, const std::string& name,
                               const int playerID) OVERRIDE;

    /** \brief implement callback from parent class GUIEngine::Screen */
    virtual void beforeAddingWidget() OVERRIDE;

    /** \brief implement callback from parent class GUIEngine::Screen */
    virtual void init() OVERRIDE;

    /** \brief implement callback from parent class GUIEngine::Screen */
    virtual void tearDown() OVERRIDE;

    /** \brief implement callback from parent class GUIEngine::Screen */
    virtual bool onEscapePressed() OVERRIDE;

    void finishAddingPlayers();
    void addMoreServerInfo(core::stringw info, bool player_chat = false);
    void setJoinedServer(std::shared_ptr<Server> server);
    void updateServerInfos();
    void updatePlayers();
    void openSplitscreenDialog(InputDevice* device);
    void addSplitscreenPlayer(irr::core::stringw name);
    void cleanAddedPlayers();
    void initAutoStartTimer(bool grand_prix_started, unsigned min_players,
                            float start_timeout, unsigned server_max_player);
    void setStartingTimerTo(float t);
    void toggleServerConfigButton(bool val)    { m_server_configurable = val; }
    void reloadServerInfos()                   { m_reload_server_info = true; }
    void setHeader(const core::stringw& header)     { m_header_text = header; }
    void setAssignedPlayers(bool val)             { m_assigned_players = val; }
    virtual void onResize() OVERRIDE;
    
    /** \brief Override to handle page up/down events */
    virtual void handlePaging(bool page_up) OVERRIDE;
    
    // Chat scrollbar functions
    s32 getChatScrollbarWidth() const;
    void initChatScrollbar();
    void updateChatScrollbar();
    void updateChatScrollPosition();
    bool isChatAtBottom() const;
    void scrollChatToBottom();
    bool handleChatScrollEvent(const irr::SEvent& event);
};   // class NetworkingLobby

#endif
