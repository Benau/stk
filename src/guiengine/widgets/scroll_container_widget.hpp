//  SuperTuxKart - a fun racing game with go-kart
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

#ifndef HEADER_SCROLL_CONTAINER_WIDGET_HPP
#define HEADER_SCROLL_CONTAINER_WIDGET_HPP

#include "guiengine/event_handler.hpp"
#include "guiengine/widget.hpp"

#include <utility>
#include <vector>

namespace irr { struct SEvent; namespace gui { class IGUIScrollBar; } }

namespace GUIEngine
{
    class ScrollContainerElement;
    class ScrollPane;

    /**
     * \brief A vertically scrolling container of widgets.
     *
     * XML: <scrollcontainer id="..." width=".." height=".." layout="vertical-row"> ... </scrollcontainer>
     *
     * The children are laid out by the normal layout manager in a virtual
     * area that is as tall as their content (the sum of their heights with
     * 'vertical-row', otherwise the lowest y + height), so give them explicit
     * heights (e.g. height="2f"); 'proportion' only gets what is left over.
     * A scrollbar appears when the content is taller than the container.
     *
     * Scrolling: mouse wheel, scrollbar, dragging (ScrollSwipe),
     * and automatically when keyboard/gamepad focus moves to a child.
     *
     * Children are clipped to the container (pushGUIClip in 2dutils.hpp), so
     * rows at the top and bottom are partially visible while scrolling.
     * Don't put <box>/<roundedbox> backgrounds inside, they don't scroll.
     *
     * \ingroup guiengine
     */
    class ScrollContainerWidget : public Widget
    {
        friend class ScrollContainerElement;

        int m_scroll;
        int m_content_height;
        Widget* m_last_focus;
        bool m_mouse_active;

        irr::gui::IGUIElement* m_inner;
        irr::gui::IGUIScrollBar* m_scrollbar;
        std::vector<std::pair<Widget*, ScrollPane*> > m_panes;

        int getScrollBarWidth() const;
        int getStep() const;
        int computeContentHeight() const;
        const Widget* findChildContaining(const Widget* w) const;
        void updateGeometry();

    public:
        ScrollContainerWidget();
        virtual ~ScrollContainerWidget();

        virtual void add();
        virtual void resize();
        virtual void elementRemoved();
        virtual void update(float delta);
        virtual bool getChildrenLayoutSize(int* width, int* height) const;
        virtual bool isScrollContainer() const { return true; }

        /** Scroll offset in pixels, 0 = top. */
        int  getScrollPosition() const { return m_scroll; }
        void setScrollPosition(int pos);
        int  getMaxScrollPosition() const;
        int  getContentHeight() const { return m_content_height; }

        /** Scrolls the minimum needed to fully show the direct child of this
         *  container that is, or contains, 'w'. */
        void scrollToWidget(Widget* w);

        /** Called by EventHandler::navigate() with the widget that
         *  findIDClosestWidget() chose ('id', or -1). It uses the layout
         *  positions, which do not fit the scrolled items (they are below the
         *  widgets under the container). Like in a list, up/down go through
         *  the items, and leave the container after the first/last one.
         *  Returns the ID of the widget to focus. */
        static int adjustNavigation(NavigationDirection nav,
                                    const Widget* from, int id);

        /** Called by the EventHandler before it dispatches a mouse event, so
         *  that a drag started on a child (button, label...) can scroll. */
        static bool peekMouseEvent(const irr::SEvent& event);
    };
}

#endif
