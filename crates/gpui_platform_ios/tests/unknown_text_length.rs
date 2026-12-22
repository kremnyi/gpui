//! Types into a native window, which UIKit only allows on the main thread.

#[cfg(target_os = "ios")]
mod ios {
    use gpui::{
        App, Bounds, Empty, InputHandler, Pixels, Platform, PlatformInputHandler, PlatformWindow,
        Point, TestAppContext, UTF16Selection, Window, WindowBounds, WindowHandle, WindowId,
        WindowKind, WindowParams,
    };
    use gpui_platform_ios::IosPlatform;
    use objc2::{msg_send, rc::Retained};
    use objc2_foundation::NSString;
    use objc2_ui_kit::UIView;
    use raw_window_handle::RawWindowHandle;
    use std::{cell::RefCell, ops::Range, rc::Rc};

    /// Appends text and leaves `text_length_utf16` at its default.
    struct Input(Rc<RefCell<String>>);

    impl InputHandler for Input {
        fn selected_text_range(
            &mut self,
            _: bool,
            _: &mut Window,
            _: &mut App,
        ) -> Option<UTF16Selection> {
            let end = self.0.borrow().len();
            Some(UTF16Selection {
                range: end..end,
                reversed: false,
            })
        }

        fn marked_text_range(&mut self, _: &mut Window, _: &mut App) -> Option<Range<usize>> {
            None
        }

        fn text_for_range(
            &mut self,
            range: Range<usize>,
            _: &mut Option<Range<usize>>,
            _: &mut Window,
            _: &mut App,
        ) -> Option<String> {
            self.0.borrow().get(range).map(str::to_owned)
        }

        fn replace_text_in_range(
            &mut self,
            range: Option<Range<usize>>,
            text: &str,
            _: &mut Window,
            _: &mut App,
        ) {
            let mut content = self.0.borrow_mut();
            let end = content.len();
            content.replace_range(range.unwrap_or(end..end), text);
        }

        fn replace_and_mark_text_in_range(
            &mut self,
            _: Option<Range<usize>>,
            _: &str,
            _: Option<Range<usize>>,
            _: &mut Window,
            _: &mut App,
        ) {
        }

        fn unmark_text(&mut self, _: &mut Window, _: &mut App) {}

        fn bounds_for_range(
            &mut self,
            _: Range<usize>,
            _: &mut Window,
            _: &mut App,
        ) -> Option<Bounds<Pixels>> {
            None
        }

        fn character_index_for_point(
            &mut self,
            _: Point<Pixels>,
            _: &mut Window,
            _: &mut App,
        ) -> Option<usize> {
            None
        }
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

    fn text_input_view(window: &dyn PlatformWindow) -> Retained<UIView> {
        let RawWindowHandle::UiKit(handle) = window
            .window_handle()
            .expect("the window has a view")
            .as_raw()
        else {
            panic!("iOS windows have UIKit handles");
        };
        // SAFETY: The window owns its view and outlives this reference.
        let view = unsafe { handle.ui_view.cast::<UIView>().as_ref() };
        view.subviews()
            .firstObject()
            .expect("the window has a text input view")
    }

    pub(super) fn typing_works_without_a_known_text_length() {
        let mut cx = TestAppContext::single();
        let text = Rc::new(RefCell::new(String::new()));
        let handler = Box::new(Input(text.clone()));
        let handler = cx
            .add_empty_window()
            .update(|window, cx| PlatformInputHandler::new(window.to_async(cx), handler));
        let platform = IosPlatform::new();
        let mut window = open_window(&platform);
        window.set_input_handler(handler);
        window.show_soft_keyboard();

        let view = text_input_view(&*window);
        // SAFETY: `GPUITextInputView` implements these methods with these types.
        unsafe {
            let _: () = msg_send![&view, reconcileTextInput];
            assert!(view.isFirstResponder());
            let _: () = msg_send![&view, insertText: &*NSString::from_str("hi")];
            assert_eq!(*text.borrow(), "hi");
            let _: () = msg_send![&view, deleteBackward];
            assert_eq!(*text.borrow(), "h");
        }
    }
}

fn main() {
    #[cfg(target_os = "ios")]
    ios::typing_works_without_a_known_text_length();
}
