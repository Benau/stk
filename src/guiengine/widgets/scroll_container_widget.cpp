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


#include "guiengine/widgets/scroll_container_widget.hpp"

#include "graphics/2dutils.hpp"
#include "guiengine/engine.hpp"
#include "guiengine/event_handler.hpp"
#include "guiengine/scroll_swipe.hpp"
#include "states_screens/state_manager.hpp"

#include <algorithm>
#include <vector>

#include <IGUIElement.h>
#include <IGUIEnvironment.h>
#include <IGUIScrollBar.h>
#include <IGUISkin.h>

using namespace irr;
using namespace irr::gui;
using namespace irr::core;

namespace GUIEngine
{
// ============================================================================
/** Pass-through element that holds the content (or one direct child of it).
 *  It can never be hit by the mouse itself, and while 'culled' it neither
 *  draws its children nor lets them be hit (empty clip rectangle). */
class ScrollPane : public IGUIElement
{
    bool m_culled;
public:
    ScrollPane(IGUIEnvironment* env, IGUIElement* parent, const recti& r)
        : IGUIElement(EGUIET_ELEMENT, env, parent, -1, r), m_culled(false) {}

    virtual bool isPointInside(const position2d<s32>&) const { return false; }

    virtual void draw()
    {
        if (!m_culled)
            IGUIElement::draw();
    }

    virtual void updateAbsolutePosition()
    {
        recalculateAbsolutePosition(false);
        if (m_culled)
            AbsoluteClippingRect = recti(0, 0, 0, 0);
        for (core::list<IGUIElement*>::Iterator it = Children.begin();
             it != Children.end(); ++it)
            (*it)->updateAbsolutePosition();
    }

    void setCulled(bool culled)
    {
        if (culled == m_culled)
            return;
        m_culled = culled;
        updateAbsolutePosition();
    }
};   // ScrollPane

// ============================================================================
/** The irrlicht side: viewport, scrollbar, wheel and swipe handling (the
 *  scrolling logic mirrors CGUISTKListBox). */
class ScrollContainerElement;
static std::vector<ScrollContainerElement*> g_elements;

class ScrollContainerElement : public IGUIElement
{
    ScrollContainerWidget* m_widget;
    IGUIScrollBar* m_scrollbar;
    ScrollSwipe* m_swipe;
    bool m_pressed;
    /** A press happened on this container (or a child), a swipe may start. */
    bool m_tracking;
    /** The part of a wheel movement (touchpads) that is less than a pixel. */
    float m_wheel_rest;

    /** Scrolls by 'wheel' rows (positive is up). */
    void scrollByWheel(float wheel)
    {
        if (m_widget == NULL)
            return;
        m_wheel_rest += wheel * m_widget->getStep();
        const int pixels = (int)m_wheel_rest;
        m_wheel_rest -= pixels;
        m_widget->setScrollPosition(m_widget->getScrollPosition() - pixels);
        m_scrollbar->setPos(m_widget->getScrollPosition());
    }

    /** Stops capturing the mouse. Does not touch the swipe, a swipe that is
     *  released while moving must keep coasting. */
    void release()
    {
        if (EventHandler::get())
            EventHandler::get()->releaseMouse(this);
        m_pressed = false;
    }

    bool isMine(const IGUIElement* e) const
    {
        for (; e != NULL; e = e->getParent())
            if (e == this)
                return true;
        return false;
    }

public:
    ScrollContainerElement(IGUIEnvironment* env, IGUIElement* parent, s32 id,
                           const recti& r, ScrollContainerWidget* widget)
        : IGUIElement(EGUIET_ELEMENT, env, parent, id, r), m_widget(widget),
          m_pressed(false), m_tracking(false), m_wheel_rest(0.0f)
    {
        g_elements.push_back(this);
        m_scrollbar = env->addScrollBar(false, recti(0, 0, 1, 1), this, -1);
        m_scrollbar->grab();
        m_scrollbar->setSubElement(true);
        m_scrollbar->setTabStop(false);
        m_scrollbar->setVisible(false);
        m_scrollbar->setPos(0);

        m_swipe = new ScrollSwipe(env, this, ScrollSwipe::VERTICAL);
        m_swipe->setScrollBar(m_scrollbar);
        m_swipe->setScrollFactor(-1.0f);
        setTabStop(false);
    }

    virtual ~ScrollContainerElement()
    {
        g_elements.erase(std::remove(g_elements.begin(), g_elements.end(),
                                     this), g_elements.end());
        if (EventHandler::get())
            EventHandler::get()->releaseMouse(this);
        delete m_swipe;
        m_scrollbar->drop();
    }

    IGUIScrollBar* getScrollBar() const { return m_scrollbar; }
    ScrollContainerWidget* getWidget() const { return m_widget; }

    /** Called when the widget is deleted. The element can outlive it (an
     *  element that has the focus is kept alive by the environment even when
     *  removed from its parent), so forget the widget, and stop being
     *  reachable from the static list and the mouse capture. */
    void detachWidget()
    {
        m_widget = NULL;
        m_pressed = false;
        m_tracking = false;
        g_elements.erase(std::remove(g_elements.begin(), g_elements.end(),
                                     this), g_elements.end());
        if (EventHandler::get())
            EventHandler::get()->releaseMouse(this);
        // Release the focus so that the environment drops its reference
        grab();
        Environment->removeFocus(this);
        drop();
    }

    /** Called by the EventHandler for every mouse event *before* it is sent
     *  to the widgets. Most children (buttons, spinners, labels...) consume
     *  a press, so the container would never see the drag. Instead it watches
     *  the events, and takes over the mouse once the pointer moved far enough
     *  to be a swipe. It also scrolls with the mouse wheel when the mouse is
     *  over it. Returns true if the event was used. */
    bool peekMouse(const SEvent& event)
    {
        if (m_widget == NULL)
            return false;
        m_widget->m_mouse_active = true;
        if (!isVisible() || !isEnabled() || m_pressed)
            return false;
        const position2d<s32> pos(event.MouseInput.X, event.MouseInput.Y);
        switch (event.MouseInput.Event)
        {
        case EMIE_MOUSE_WHEEL:
        {
            // The environment sends the wheel to the focused element first,
            // which can be anything (e.g. the buttons of a dialog) and absorb
            // it, so scrolling would only work after a click inside. Instead
            // it scrolls what is under the mouse, whatever has the focus.
            IGUIElement* hit = Environment->getRootGUIElement()
                                          ->getElementFromPoint(pos);
            if (!isMine(hit))
                return false;
            scrollByWheel(event.MouseInput.Wheel);
            return true;
        }
        case EMIE_LMOUSE_PRESSED_DOWN:
        {
            // What is under the mouse (not the elements of a dialog on top
            // of this container, not our scrollbar)
            IGUIElement* hit = Environment->getRootGUIElement()
                                          ->getElementFromPoint(pos);
            m_tracking = isMine(hit) && !(hit && (hit == m_scrollbar ||
                                          m_scrollbar->isMyChild(hit)));
            if (m_tracking)
                m_swipe->onEvent(event);
            return false;
        }
        case EMIE_MOUSE_MOVED:
            if (m_tracking && m_swipe->onEvent(event))
            {
                // The swipe started: the pressed child must not stay pressed
                // nor get the click. A button un-presses on losing focus.
                IGUIElement* focus = Environment->getFocus();
                if (focus != NULL && focus != this && isMine(focus))
                    Environment->removeFocus(focus);
                EventHandler::get()->captureMouse(this);
                m_pressed = true;
                m_tracking = false;
                return true;
            }
            return false;
        case EMIE_LMOUSE_LEFT_UP:
            if (m_tracking)
            {
                m_tracking = false;
                m_swipe->onEvent(event);  // forgets the press, no swipe
            }
            return false;
        default:
            return false;
        }
    }

    /** Draws the content (and the scrollbar) clipped to the viewport: the
     *  skin and the fonts honor the clip pushed here, so rows at the edges
     *  are cut instead of overflowing. */
    virtual void draw()
    {
#ifndef SERVER_ONLY
        if (!IsVisible)
            return;
        m_swipe->updateScrollCoasting();
        pushGUIClip(AbsoluteClippingRect);
        IGUIElement::draw();
        popGUIClip();
#endif
    }

    virtual bool OnEvent(const SEvent& event)
    {
        if (m_widget == NULL || !isEnabled())
            return IGUIElement::OnEvent(event);

        if (event.EventType == EET_GUI_EVENT)
        {
            if (event.GUIEvent.EventType == EGET_SCROLL_BAR_CHANGED &&
                event.GUIEvent.Caller == m_scrollbar)
            {
                m_widget->setScrollPosition(m_scrollbar->getPos());
                return true;
            }
            if (event.GUIEvent.EventType == EGET_ELEMENT_FOCUS_LOST &&
                event.GUIEvent.Caller == this)
                release();
        }
        else if (event.EventType == EET_MOUSE_INPUT_EVENT)
        {
            if (event.MouseInput.Event == EMIE_MOUSE_MOVED &&
                !event.MouseInput.isLeftPressed() && m_pressed)
            {
                // button released while we did not see it
                m_swipe->cancelSwipe();
                release();
                return true;
            }
            if (m_swipe->onEvent(event))
            {
                if (event.MouseInput.Event == EMIE_LMOUSE_LEFT_UP)
                    release();
                m_pressed = false;
                return true;
            }
            switch (event.MouseInput.Event)
            {
            case EMIE_MOUSE_WHEEL:
                scrollByWheel(event.MouseInput.Wheel);
                return true;
            case EMIE_LMOUSE_PRESSED_DOWN:
                // Only reached when no child handled the press
                if (isPointInside(position2d<s32>(event.MouseInput.X,
                                                  event.MouseInput.Y)))
                {
                    EventHandler::get()->captureMouse(this);
                    m_pressed = true;
                    return true;
                }
                break;
            case EMIE_LMOUSE_LEFT_UP:
                if (m_pressed)
                {
                    release();
                    return true;
                }
                break;
            default:
                break;
            }
        }
        return IGUIElement::OnEvent(event);
    }
};   // ScrollContainerElement

// ============================================================================
bool ScrollContainerWidget::peekMouseEvent(const irr::SEvent& event)
{
    // (a copy: a swipe can not remove elements, but be safe)
    const std::vector<ScrollContainerElement*> elements = g_elements;
    for (unsigned int i = 0; i < elements.size(); i++)
        if (elements[i]->peekMouse(event))
            return true;
    return false;
}

// ----------------------------------------------------------------------------
static void setParentRecursively(Widget* w, IGUIElement* parent)
{
    w->setParent(parent);
    for (unsigned int i = 0; i < w->getChildren().size(); i++)
        setParentRecursively(w->getChildren().get(i), parent);
}

// ----------------------------------------------------------------------------
ScrollContainerWidget::ScrollContainerWidget() : Widget(WTYPE_DIV)
{
    m_scroll = 0;
    m_content_height = 0;
    m_last_focus = NULL;
    m_mouse_active = false;
    m_inner = NULL;
    m_scrollbar = NULL;
}

// ----------------------------------------------------------------------------
ScrollContainerWidget::~ScrollContainerWidget()
{
    GUIEngine::needsUpdate.remove(this);
    // (a copy: detaching modifies g_elements)
    const std::vector<ScrollContainerElement*> elements = g_elements;
    for (unsigned int i = 0; i < elements.size(); i++)
        if (elements[i]->getWidget() == this)
            elements[i]->detachWidget();
}

// ----------------------------------------------------------------------------
int ScrollContainerWidget::getScrollBarWidth() const
{
    return GUIEngine::getGUIEnv()->getSkin()->getSize(EGDS_SCROLLBAR_SIZE);
}

// ----------------------------------------------------------------------------
/** Scroll distance of a wheel notch / scrollbar arrow: one row. */
int ScrollContainerWidget::getStep() const
{
    if (m_children.size() > 0 && m_children[0].m_h > 0)
        return m_children[0].m_h;
    return std::max(1, GUIEngine::getFontHeight());
}

// ----------------------------------------------------------------------------
/** Height of the laid out children, from the top of this widget. */
int ScrollContainerWidget::computeContentHeight() const
{
    int bottom = m_y;
    for (unsigned int i = 0; i < m_children.size(); i++)
        bottom = std::max(bottom, m_children[i].m_y + m_children[i].m_h);
    return bottom - m_y;
}

// ----------------------------------------------------------------------------
/** Called by the layout manager *before* the children are laid out: the
 *  children get a virtual area as tall as their content (estimated from the
 *  sizes given in the XML file), and as wide as what the scrollbar leaves. */
bool ScrollContainerWidget::getChildrenLayoutSize(int* width, int* height) const
{
    const bool vertical = (m_properties.find(PROP_LAYOUT) != m_properties.end() &&
                           m_properties.find(PROP_LAYOUT)->second == "vertical-row");
    int content = 0;
    for (unsigned int i = 0; i < m_children.size(); i++)
    {
        const Widget& c = m_children[i];
        const int h = std::max(0, c.m_absolute_h);
        if (vertical)
            content += h;
        else
            content = std::max(content, std::max(0, c.m_absolute_y) + h);
    }
    *height = std::max(m_h, content);
    *width = (content > m_h) ? m_w - getScrollBarWidth() : m_w;
    return true;
}

// ----------------------------------------------------------------------------
void ScrollContainerWidget::add()
{
    Widget::add();
    IGUIEnvironment* env = GUIEngine::getGUIEnv();

    ScrollContainerElement* outer = new ScrollContainerElement(env,
        m_parent ? m_parent : env->getRootGUIElement(), getNewNoFocusID(),
        recti(m_x, m_y, m_x + m_w, m_y + m_h), this);
    outer->drop();
    m_element = outer;
    m_id = outer->getID();
    m_scrollbar = outer->getScrollBar();

    // Everything below 'outer' is positioned so that the children keep the
    // coordinates the layout manager gave them (relative to m_parent), only
    // shifted by the scroll offset, see updateGeometry().
    m_inner = new ScrollPane(env, outer, recti(0, 0, 1, 1));
    m_inner->drop();
    outer->bringToFront(m_scrollbar); // keep the scrollbar above the content

    m_panes.clear();
    for (unsigned int i = 0; i < m_children.size(); i++)
    {
        ScrollPane* pane = new ScrollPane(env, m_inner, recti(0, 0, 1, 1));
        pane->drop();
        m_panes.push_back(std::make_pair(&m_children[i], pane));
        // children are add()ed after this widget, and will use this parent
        setParentRecursively(&m_children[i], pane);
    }

    GUIEngine::needsUpdate.remove(this);
    GUIEngine::needsUpdate.push_back(this);

    m_content_height = computeContentHeight();
    updateGeometry();
    if (!m_is_visible)
        m_element->setVisible(false);
}   // add

// ----------------------------------------------------------------------------
void ScrollContainerWidget::resize()
{
    m_content_height = computeContentHeight();
    moveIrrlichtElement();
    updateGeometry();
}

// ----------------------------------------------------------------------------
void ScrollContainerWidget::elementRemoved()
{
    Widget::elementRemoved();
    GUIEngine::needsUpdate.remove(this);
    m_inner = NULL;
    m_scrollbar = NULL;
    m_panes.clear();
    m_last_focus = NULL;
}

// ----------------------------------------------------------------------------
int ScrollContainerWidget::getMaxScrollPosition() const
{
    return std::max(0, m_content_height - m_h);
}

// ----------------------------------------------------------------------------
void ScrollContainerWidget::setScrollPosition(int pos)
{
    m_scroll = std::max(0, std::min(pos, getMaxScrollPosition()));
    updateGeometry();
}

// ----------------------------------------------------------------------------
/** Moves the content, the scrollbar, and shows the children that fit. */
void ScrollContainerWidget::updateGeometry()
{
    if (m_element == NULL || m_inner == NULL)
        return;

    m_scroll = std::max(0, std::min(m_scroll, getMaxScrollPosition()));

    // Content origin = origin of m_parent, moved up by the scroll offset
    m_inner->setRelativePosition(recti(-m_x, -m_y - m_scroll, m_w,
                                       m_content_height - m_scroll));
    for (unsigned int i = 0; i < m_panes.size(); i++)
    {
        m_panes[i].second->setRelativePosition(recti(0, 0, m_x + m_w,
                                               m_y + m_content_height));
        const Widget* c = m_panes[i].first;
        const int top = c->m_y - m_y - m_scroll;
        const int bottom = top + c->m_h;
        // Whatever is (partly) in the viewport is drawn, clipped by draw().
        // The rest is skipped, which also saves drawing it.
        m_panes[i].second->setCulled(!(bottom > 0 && top < m_h));
    }

    const int sb = getScrollBarWidth();
    const bool overflow = m_content_height > m_h;
    m_scrollbar->setRelativePosition(recti(m_w - sb, 0, m_w, m_h));
    m_scrollbar->setVisible(overflow);
    m_scrollbar->setMin(0);
    m_scrollbar->setMax(getMaxScrollPosition());
    m_scrollbar->setSmallStep(getStep());
    m_scrollbar->setLargeStep(std::max(getStep(), m_h - getStep()));
    m_scrollbar->setPos(m_scroll);
}

// ----------------------------------------------------------------------------
const Widget* ScrollContainerWidget::findChildContaining(const Widget* w) const
{
    for (unsigned int i = 0; i < m_children.size(); i++)
    {
        const Widget* c = m_children.get(i);
        if (c == w)
            return c;
        // searches the whole subtree of c
        std::vector<const Widget*> todo(1, c);
        while (!todo.empty())
        {
            const Widget* cur = todo.back();
            todo.pop_back();
            if (cur == w)
                return c;
            for (unsigned int j = 0; j < cur->getChildren().size(); j++)
                todo.push_back(cur->getChildren().get(j));
        }
    }
    return NULL;
}

// ----------------------------------------------------------------------------
void ScrollContainerWidget::scrollToWidget(Widget* w)
{
    const Widget* c = findChildContaining(w);
    if (c == NULL)
        return;
    const int top = c->m_y - m_y;
    const int bottom = top + c->m_h;
    if (top < m_scroll)
        setScrollPosition(top);
    else if (bottom > m_scroll + m_h)
        setScrollPosition(bottom - m_h);
}

// ----------------------------------------------------------------------------
int ScrollContainerWidget::adjustNavigation(NavigationDirection nav,
                                            const Widget* from, int id)
{
    if (nav != NAV_UP && nav != NAV_DOWN)
        return id;

    const bool down = nav == NAV_DOWN;
    const Widget* to = GUIEngine::getWidget(id);

    for (ScrollContainerElement* e : g_elements)
    {
        const ScrollContainerWidget* c = e->getWidget();
        const bool from_in = c->findChildContaining(from) != NULL;

        if (!from_in && (to == NULL || c->findChildContaining(to) == NULL))
            continue;

        Widget* first = NULL;
        Widget* last = NULL;
        Widget* step = NULL;
        Widget* above = NULL;
        Widget* below = NULL;
        int first_id = -1;
        int last_id = -1;
        int step_id = -1;
        int above_id = -1;
        int below_id = -1;

        for (int i = 0; i < 1000; i++)
        {
            Widget* w = GUIEngine::getWidget(i);

            if (w == NULL || w == from || !Widget::isFocusableId(i) ||
                w->m_x < 0 || w->m_y < 0 || !w->isVisible() ||
                !w->isActivated() || (c->m_parent &&
                !c->m_parent->isMyChild(w->getIrrlichtElement())))
                continue;

            if (c->findChildContaining(w) != NULL)
            {
                if (!first || w->m_y < first->m_y)
                {
                    first = w;
                    first_id = i;
                }

                if (!last || w->m_y > last->m_y)
                {
                    last = w;
                    last_id = i;
                }

                if (down)
                {
                    if (w->m_y >= from->m_y + from->m_h &&
                        (!step || w->m_y < step->m_y))
                    {
                        step = w;
                        step_id = i;
                    }
                }
                else
                {
                    if (w->m_y + w->m_h <= from->m_y &&
                        (!step || w->m_y + w->m_h > step->m_y + step->m_h))
                    {
                        step = w;
                        step_id = i;
                    }
                }
            }
            else if (w->m_y >= c->m_y + c->m_h)
            {
                if (!below || w->m_y < below->m_y)
                {
                    below = w;
                    below_id = i;
                }
            }
            else if (w->m_y + w->m_h <= c->m_y)
            {
                if (!above || w->m_y > above->m_y)
                {
                    above = w;
                    above_id = i;
                }
            }
        }

        if (!from_in)
        {
            if (down)
            {
                if (first_id != -1)
                    return first_id;
            }
            else
            {
                if (last_id != -1)
                    return last_id;
            }

            return id;
        }

        if (step_id != -1)
            return step_id;

        if (down)
        {
            if (below_id != -1)
                return below_id;
            else if (above_id != -1)
                return above_id;
        }
        else
        {
            if (above_id != -1)
                return above_id;
            else if (below_id != -1)
                return below_id;
        }

        return id;
    }

    return id;
}   // adjustNavigation

// ----------------------------------------------------------------------------
void ScrollContainerWidget::update(float delta)
{
    Widget* focus = GUIEngine::getFocusForPlayer(PLAYER_ID_GAME_MASTER);
    const bool mouse = m_mouse_active;
    m_mouse_active = false;

    if (focus != m_last_focus)
    {
        m_last_focus = focus;

        if (focus != NULL && !mouse)
        {
            bool is_first = findChildContaining(focus) != NULL;
            bool is_last = is_first;

            for (int i = 0; i < 1000; i++)
            {
                const Widget* w = GUIEngine::getWidget(i);

                if (w == NULL || w == focus || !Widget::isFocusableId(i) ||
                    w->m_x < 0 || w->m_y < 0 || !w->isVisible() ||
                    !w->isActivated() || findChildContaining(w) == NULL)
                    continue;

                if (w->m_y < focus->m_y)
                    is_first = false;

                if (w->m_y > focus->m_y)
                    is_last = false;
            }

            if (is_first)
                setScrollPosition(0);
            else if (is_last)
                setScrollPosition(getMaxScrollPosition());

            scrollToWidget(focus);
        }
    }
}

}   // namespace GUIEngine
