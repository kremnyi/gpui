//! Opens native windows, which UIKit only allows on the main thread.

#[cfg(target_os = "ios")]
mod ios {
    use gpui::{
        AnyWindowHandle, Empty, Platform, PlatformWindow, WindowBounds, WindowHandle, WindowId,
        WindowKind, WindowParams,
    };
    use gpui_platform_ios::IosPlatform;

    fn open_window(platform: &IosPlatform, id: u64) -> (AnyWindowHandle, Box<dyn PlatformWindow>) {
        let handle = AnyWindowHandle::from(WindowHandle::<Empty>::new(WindowId::from(id)));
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
        let window = platform
            .open_window(handle, params)
            .expect("the simulator can open a window");
        (handle, window)
    }

    pub(super) fn active_window_follows_the_key_window() {
        let platform = IosPlatform::new();
        assert_eq!(platform.active_window(), None);

        let (first, first_window) = open_window(&platform, 1);
        assert!(first_window.is_active());
        assert_eq!(platform.active_window(), Some(first));

        let (second, second_window) = open_window(&platform, 2);
        assert_eq!(platform.active_window(), Some(second));
        first_window.activate();
        assert_eq!(platform.active_window(), Some(first));

        drop(first_window);
        second_window.activate();
        assert_eq!(platform.active_window(), Some(second));
    }
}

fn main() {
    #[cfg(target_os = "ios")]
    ios::active_window_follows_the_key_window();
}
