use crate::{Action, App, DispatchPhase, Window};
use gpui_util::ResultExt;
use itertools::Either;
use std::any::TypeId;

impl App {
    /// Register a global handler at the end of the bubble phase. Handlers run newest first.
    /// With a window, each handler must call [`App::propagate`] to reach the next handler.
    /// Without a window, handlers continue until one calls [`App::stop_propagation`].
    pub fn on_action<A: Action>(
        &mut self,
        listener: impl Fn(&A, &mut Self) + 'static,
    ) -> &mut Self {
        self.global_action_listeners
            .entry(TypeId::of::<A>())
            .or_default()
            .push(Box::new(move |action, phase, cx| {
                if phase.bubble() {
                    listener(action.downcast_ref().unwrap(), cx);
                }
            }));
        self
    }

    /// Checks if the given action is bound in the current context, as defined by the app's current focus,
    /// the bindings in the element tree, and any global action listeners.
    pub fn is_action_available(&mut self, action: &dyn Action) -> bool {
        if let Some(window) = self.active_window()
            && let Ok(available) =
                window.update(self, |_, window, cx| window.is_action_available(action, cx))
        {
            return available;
        }

        self.has_global_action_listener(action)
    }

    pub(crate) fn has_global_action_listener(&self, action: &dyn Action) -> bool {
        self.global_action_listeners
            .contains_key(&action.as_any().type_id())
    }

    pub(crate) fn include_global_actions(&self, actions: &mut Vec<Box<dyn Action>>) {
        for action_type in self.global_action_listeners.keys() {
            if let Err(ix) = actions.binary_search_by_key(action_type, |a| a.as_any().type_id())
                && let Ok(action) = self.actions.build_action_type(action_type)
            {
                actions.insert(ix, action);
            }
        }
    }

    /// Dispatch an action to the currently active window or global action handlers.
    /// See [`crate::Action`] for more information on how actions work.
    pub fn dispatch_action(&mut self, action: &dyn Action) {
        // The platform can report a window as active until it is dropped, after it closed.
        if let Some(active_window) = self
            .active_window()
            .filter(|window| self.windows.contains_key(window.window_id()))
        {
            let action = action.boxed_clone();
            let dispatch = move |cx: &mut App| {
                if !cx.windows.contains_key(active_window.window_id()) {
                    cx.dispatch_action(action.as_ref());
                    return;
                }
                active_window
                    .update(cx, |_, window, cx| window.dispatch_action(action, cx))
                    .log_err();
            };
            // A window is taken out of `windows` while it is updated, as in its event listeners.
            if self
                .windows
                .get(active_window.window_id())
                .is_some_and(Option::is_none)
            {
                self.defer(dispatch);
            } else {
                dispatch(self);
            }
            return;
        }

        self.propagate();
        self.dispatch_global_action_phase(action, DispatchPhase::Capture, None);
        if self.is_propagating() {
            self.dispatch_global_action_phase(action, DispatchPhase::Bubble, None);
        }
    }

    pub(crate) fn dispatch_global_action_phase(
        &mut self,
        action: &dyn Action,
        phase: DispatchPhase,
        mut window: Option<&mut Window>,
    ) {
        let action_type = action.as_any().type_id();
        let Some(mut listeners) = self.global_action_listeners.remove(&action_type) else {
            return;
        };
        let ordered = match phase {
            DispatchPhase::Capture => Either::Left(listeners.iter()),
            DispatchPhase::Bubble => Either::Right(listeners.iter().rev()),
        };
        for listener in ordered {
            match window.as_deref_mut() {
                Some(window) => {
                    window.invoke_action_handler(action, phase, self, |action, phase, _, cx| {
                        listener(action, phase, cx);
                    })
                }
                None => listener(action.as_any(), phase, self),
            }
            if !self.is_propagating() {
                break;
            }
        }

        if let Some(registered_during_dispatch) = self.global_action_listeners.remove(&action_type)
        {
            listeners.extend(registered_during_dispatch);
        }
        self.global_action_listeners.insert(action_type, listeners);
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        self as gpui, Context, FocusHandle, InteractiveElement as _, IntoElement, Modifiers,
        MouseButton, ParentElement as _, Render, Styled as _, TestAppContext, Window, div, point,
        px,
    };
    use std::{cell::Cell, rc::Rc};

    actions!(app_actions_test, [Ping]);

    #[gpui::test]
    fn dispatch_action_reaches_global_listeners_when_the_active_window_closes(
        cx: &mut TestAppContext,
    ) {
        let pings = Rc::new(Cell::new(0));
        cx.update(|cx| {
            let pings = pings.clone();
            cx.on_action(move |_: &Ping, _| pings.set(pings.get() + 1));
        });
        let _other_window = cx.add_window(|_, _| gpui::Empty);

        let window = cx.add_window(|_, _| gpui::Empty);
        window
            .update(cx, |_, window, cx| {
                window.activate_window();
                window.remove_window();
                cx.dispatch_action(&Ping);
            })
            .unwrap();
        assert_eq!(pings.get(), 1);

        let window = cx.add_window(|_, _| gpui::Empty);
        let _subscription = cx.read(|cx| cx.on_window_closed(|cx, _| cx.dispatch_action(&Ping)));
        window
            .update(cx, |_, window, _| {
                window.activate_window();
                window.remove_window();
            })
            .unwrap();
        assert_eq!(pings.get(), 2);
    }

    #[gpui::test]
    fn dispatch_action_from_a_window_listener_reaches_the_window(cx: &mut TestAppContext) {
        struct View {
            focus_handle: FocusHandle,
            pings: Rc<Cell<usize>>,
        }

        impl Render for View {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let pings = self.pings.clone();
                div()
                    .track_focus(&self.focus_handle)
                    .size_full()
                    .on_action(move |_: &Ping, _, _| pings.set(pings.get() + 1))
                    .child(
                        div()
                            .size(px(50.))
                            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.dispatch_action(&Ping)),
                    )
            }
        }

        let pings = Rc::new(Cell::new(0));
        let (_, cx) = cx.add_window_view(|window, cx| {
            let focus_handle = cx.focus_handle();
            window.focus(&focus_handle, cx);
            View {
                focus_handle,
                pings: pings.clone(),
            }
        });
        cx.update(|window, _| window.activate_window());

        cx.simulate_mouse_down(
            point(px(10.), px(10.)),
            MouseButton::Left,
            Modifiers::none(),
        );

        assert_eq!(pings.get(), 1);
    }
}
