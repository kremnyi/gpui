//! Opens a native window, which UIKit only allows on the main thread.

#[cfg(target_os = "ios")]
mod ios {
    use gpui::{
        Empty, Platform, PlatformWindow, WindowBounds, WindowHandle, WindowId, WindowKind,
        WindowParams, px,
    };
    use gpui_platform_ios::IosPlatform;
    use objc2::{rc::Retained, runtime::AnyObject};
    use objc2_core_foundation::{CGPoint, CGRect, CGSize};
    use objc2_foundation::{NSDictionary, NSNotificationCenter, NSValue};
    use objc2_ui_kit::{
        NSValueUIGeometryExtensions, UIKeyboardFrameEndUserInfoKey,
        UIKeyboardWillChangeFrameNotification,
    };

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

    /// Announces a keyboard frame in screen coordinates, as UIKit does.
    fn move_keyboard(x: f32, y: f32, width: f32, height: f32) {
        let frame = CGRect::new(
            CGPoint::new(x.into(), y.into()),
            CGSize::new(width.into(), height.into()),
        );
        // SAFETY: UIKit's keyboard constants are immutable, the end frame key
        // maps to a rectangle value and the dictionary is only read.
        unsafe {
            let frame = NSValue::valueWithCGRect(frame);
            let user_info = NSDictionary::<_, AnyObject>::from_slices(
                &[UIKeyboardFrameEndUserInfoKey],
                &[frame.as_ref()],
            );
            let user_info: Retained<NSDictionary> = Retained::cast_unchecked(user_info);
            NSNotificationCenter::defaultCenter().postNotificationName_object_userInfo(
                UIKeyboardWillChangeFrameNotification,
                None,
                Some(&user_info),
            );
        }
    }

    pub(super) fn keyboard_inset_is_the_covered_part_of_the_window() {
        let platform = IosPlatform::new();
        let window = open_window(&platform);
        let size = window.content_size();
        let (width, height) = (f32::from(size.width), f32::from(size.height));

        move_keyboard(0., height - 300., width, 300.);
        assert_eq!(window.insets().ime.bottom, px(300.));

        // With a hardware keyboard only the shortcut bar stays on screen.
        move_keyboard(0., height - 55., width, 300.);
        assert_eq!(window.insets().ime.bottom, px(55.));

        // The floating iPad keyboard is not attached to the bottom edge.
        move_keyboard(20., 200., 320., 250.);
        assert_eq!(window.insets().ime.bottom, px(0.));

        move_keyboard(0., height, width, 300.);
        assert_eq!(window.insets().ime.bottom, px(0.));
    }
}

fn main() {
    #[cfg(target_os = "ios")]
    ios::keyboard_inset_is_the_covered_part_of_the_window();
}
