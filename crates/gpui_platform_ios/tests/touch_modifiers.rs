//! Opens a native window, which UIKit only allows on the main thread.

#[cfg(target_os = "ios")]
mod ios {
    use gpui::{
        DispatchEventResult, Empty, Modifiers, Platform, PlatformInput, PlatformWindow,
        WindowBounds, WindowHandle, WindowId, WindowKind, WindowParams,
    };
    use gpui_platform_ios::IosPlatform;
    use objc2::{
        DefinedClass, MainThreadMarker, MainThreadOnly, define_class, msg_send, rc::Retained,
    };
    use objc2_foundation::NSSet;
    use objc2_ui_kit::{UIEvent, UIKeyModifierFlags, UITouch, UIView};
    use raw_window_handle::RawWindowHandle;
    use std::{cell::RefCell, rc::Rc};

    define_class!(
        #[unsafe(super = UIEvent)]
        #[thread_kind = MainThreadOnly]
        #[name = "GPUIModifiedTestEvent"]
        #[ivars = UIKeyModifierFlags]
        struct ModifiedEvent;

        impl ModifiedEvent {
            #[unsafe(method(modifierFlags))]
            fn modifier_flags(&self) -> UIKeyModifierFlags {
                *self.ivars()
            }
        }
    );

    fn event(flags: UIKeyModifierFlags, main_thread: MainThreadMarker) -> Retained<ModifiedEvent> {
        let event = ModifiedEvent::alloc(main_thread).set_ivars(flags);
        // SAFETY: `UIEvent` is initialized with `init`.
        unsafe { msg_send![super(event), init] }
    }

    fn open_window(platform: &IosPlatform) -> Box<dyn PlatformWindow> {
        let handle = WindowHandle::<Empty>::new(WindowId::from(1));
        let params = WindowParams {
            window_bounds: WindowBounds::default(),
            titlebar: None,
            kind: WindowKind::Normal,
            is_movable: false,
            app_owns_titlebar_drag: false,
            is_resizable: false,
            is_minimizable: false,
            focus: true,
            show: true,
            icon: None,
            display_id: None,
            app_id: None,
            window_min_size: None,
        };
        platform
            .open_window(handle.into(), params)
            .expect("the simulator can open a window")
    }

    pub(super) fn touches_report_the_held_modifiers() {
        let main_thread = MainThreadMarker::new().expect("the test runs on the main thread");
        let platform = IosPlatform::new();
        let window = open_window(&platform);
        let changes = Rc::new(RefCell::new(Vec::new()));
        window.on_input(Box::new({
            let changes = changes.clone();
            move |input| {
                if let PlatformInput::ModifiersChanged(event) = input {
                    changes.borrow_mut().push(event.modifiers);
                }
                DispatchEventResult::default()
            }
        }));
        let RawWindowHandle::UiKit(handle) = window
            .window_handle()
            .expect("the window has a view")
            .as_raw()
        else {
            panic!("iOS windows have UIKit handles");
        };
        // SAFETY: The window owns its view and outlives this reference.
        let view = unsafe { handle.ui_view.cast::<UIView>().as_ref() };
        let touches = NSSet::from_retained_slice(&[UITouch::new(main_thread)]);

        let shift = event(UIKeyModifierFlags::Shift, main_thread);
        view.touchesBegan_withEvent(&touches, Some(&shift));
        view.touchesMoved_withEvent(&touches, Some(&shift));
        assert_eq!(window.modifiers(), Modifiers::shift());

        let released = event(UIKeyModifierFlags::empty(), main_thread);
        view.touchesEnded_withEvent(&touches, Some(&released));
        assert_eq!(window.modifiers(), Modifiers::none());
        assert_eq!(*changes.borrow(), [Modifiers::shift(), Modifiers::none()]);
    }
}

fn main() {
    #[cfg(target_os = "ios")]
    ios::touches_report_the_held_modifiers();
}
