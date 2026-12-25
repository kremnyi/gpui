use super::WindowsWindowInner;
use crate::util::logical_point;
use gpui::{PlatformInput, TouchEvent};
use std::rc::Rc;
use std::time::Instant;
use windows::Win32::{
    Foundation::HWND,
    Graphics::Gdi::ScreenToClient,
    UI::{
        Input::{KeyboardAndMouse::IsWindowEnabled, Pointer::*},
        WindowsAndMessaging::PT_TOUCH,
    },
};

impl WindowsWindowInner {
    pub(super) fn handle_touch(self: &Rc<Self>, handle: HWND, id: u32) -> Option<isize> {
        let mut sample = POINTER_TOUCH_INFO::default();
        // SAFETY: The current pointer message supplies the ID and the output lives through the call.
        if unsafe { GetPointerTouchInfo(id, &mut sample) }.is_err() {
            let (_, event) = self.state.touches.borrow_mut().cancel(id.into())?;
            self.dispatch_touch(event);
            return Some(0);
        }
        let mut info = sample.pointerInfo;
        // SAFETY: The message belongs to the live HWND and the point is writable.
        if !unsafe { IsWindowEnabled(handle) }.as_bool()
            || !unsafe { ScreenToClient(handle, &mut info.ptPixelLocation) }.as_bool()
        {
            info.pointerFlags |= POINTER_FLAG_CANCELED;
        }
        self.follow_touch(handle, info)
    }

    /// Follows a finger to a point in the client area. Windows turns other pointers into mouse
    /// messages.
    fn follow_touch(self: &Rc<Self>, handle: HWND, info: POINTER_INFO) -> Option<isize> {
        if info.pointerType != PT_TOUCH {
            return None;
        }
        let key = info.pointerId.into();
        let flags = info.pointerFlags;
        let time = info.dwTime;
        let position = logical_point(
            info.ptPixelLocation.x as f32,
            info.ptPixelLocation.y as f32,
            self.state.scale_factor.get(),
        );
        let mut touches = self.state.touches.borrow_mut();
        let mut tapped = false;
        let event = if flags.contains(POINTER_FLAG_CANCELED) {
            touches.cancel(key).map(|(_, event)| event)
        } else if flags.contains(POINTER_FLAG_DOWN) {
            Some(touches.down(key, (), position, time, Instant::now()))
        } else if flags.contains(POINTER_FLAG_UP) {
            tapped = touches.tapped(key, Some(position));
            touches
                .up(key, Some(position), time)
                .map(|(_, event)| event)
        } else {
            touches.moved(key, position, time).map(|(_, event)| event)
        };
        drop(touches);
        // The app takes a tap for a click, so it ends the composition as a press does.
        if tapped {
            self.end_composition_on_press(handle);
        }
        if let Some(event) = event {
            self.dispatch_touch(event);
        }
        Some(0)
    }

    /// Windows sends these messages while it handles calls of the app, which can be in the middle
    /// of an update, so the app hears of them later.
    pub(super) fn cancel_touch(self: &Rc<Self>, id: u32) {
        let finger = self.state.touches.borrow_mut().cancel(id.into());
        if let Some((_, event)) = finger {
            self.dispatch_touch_later(event);
        }
    }

    pub(super) fn cancel_touches(self: &Rc<Self>) {
        let fingers = self.state.touches.borrow_mut().cancel_all();
        for (_, event) in fingers {
            self.dispatch_touch_later(event);
        }
    }

    fn dispatch_touch(self: &Rc<Self>, event: TouchEvent) {
        if let Err(event) = self.try_dispatch_touch(event) {
            self.dispatch_touch_later(event);
        }
    }

    fn dispatch_touch_later(self: &Rc<Self>, event: TouchEvent) {
        let window = Rc::downgrade(self);
        self.resources
            .executor
            .spawn(async move {
                if let Some(window) = window.upgrade()
                    && window.try_dispatch_touch(event).is_err()
                {
                    log::error!("Lost a touch event while the window handled other input");
                }
            })
            .detach();
    }

    fn try_dispatch_touch(&self, event: TouchEvent) -> Result<(), TouchEvent> {
        if !self.is_registered() {
            return Ok(());
        }
        let input = &self.state.callbacks.input;
        if !input.is_some() {
            return Err(event);
        }
        input.with(|dispatch| dispatch(PlatformInput::Touch(event)));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{WindowsPlatform, window::tests::inspect_window_on};
    use gpui::{AsyncWindowContext, TouchPhase, WindowBounds, point, px};
    use std::{cell::RefCell, time::Duration};
    use windows::Win32::{
        Foundation::{LPARAM, POINT, WPARAM},
        UI::WindowsAndMessaging::{
            PT_MOUSE, PT_PEN, PT_TOUCHPAD, WM_ENABLE, WM_POINTERCAPTURECHANGED,
        },
    };

    /// A touch event, and whether the app was free to handle it.
    type Heard = Rc<RefCell<Vec<(TouchEvent, bool)>>>;

    fn sample(id: u32, flags: POINTER_FLAGS, time: u32) -> POINTER_INFO {
        POINTER_INFO {
            pointerId: id,
            pointerType: PT_TOUCH,
            pointerFlags: flags,
            ptPixelLocation: POINT { x: -18, y: 42 },
            dwTime: time,
            ..Default::default()
        }
    }

    fn with_window(
        test: impl AsyncFnOnce(&mut AsyncWindowContext, HWND, Rc<WindowsWindowInner>, Heard) + 'static,
    ) -> anyhow::Result<()> {
        let platform = Rc::new(WindowsPlatform::for_window_tests()?);
        inspect_window_on(
            platform.clone(),
            WindowBounds::Windowed,
            None,
            async move |cx, hwnd, _| {
                let inner = platform.window_for_test(hwnd).unwrap();
                let heard = Heard::default();
                let hears = heard.clone();
                let mut app = cx.clone();
                inner.state.callbacks.input.set(Box::new(move |event| {
                    if let PlatformInput::Touch(touch) = event {
                        let free = app.update(|_, _| ()).is_ok();
                        hears.borrow_mut().push((touch, free));
                    }
                    Default::default()
                }));
                test(cx, hwnd, inner, heard).await;
            },
        )
    }

    #[test]
    fn windows_touch_follows_contacts_in_logical_pixels_and_sample_time() -> anyhow::Result<()> {
        with_window(async |_, hwnd, inner, heard| {
            inner.state.scale_factor.set(1.5);
            let mut moved = sample(3, POINTER_FLAG_UPDATE, 5);
            moved.ptPixelLocation.y = 90;
            for info in [
                sample(3, POINTER_FLAG_DOWN, u32::MAX - 4),
                moved,
                sample(3, POINTER_FLAG_UP, 8),
                moved,
            ] {
                assert_eq!(inner.follow_touch(hwnd, info), Some(0));
            }
            let events: Vec<_> = heard.take().into_iter().map(|(event, _)| event).collect();
            let [down, moved, up] = events.as_slice() else {
                panic!("expected one touch, got {events:?}");
            };
            assert_eq!(
                [down.phase, moved.phase, up.phase],
                [TouchPhase::Started, TouchPhase::Moved, TouchPhase::Ended]
            );
            assert_eq!([moved.id, up.id], [down.id; 2]);
            assert_eq!(down.position, point(px(-12.), px(28.)));
            assert_eq!(moved.position, point(px(-12.), px(60.)));
            assert_eq!(up.position, down.position);
            let times = [down, moved, up].map(|event| event.timestamp.unwrap());
            assert_eq!(times[1] - times[0], Duration::from_millis(10));
            assert_eq!(times[2] - times[0], Duration::from_millis(13));
        })
    }

    #[test]
    fn windows_touch_leaves_other_pointers_alone() -> anyhow::Result<()> {
        with_window(async |_, hwnd, inner, heard| {
            for kind in [PT_MOUSE, PT_PEN, PT_TOUCHPAD] {
                let mut input = sample(1, POINTER_FLAG_DOWN, 0);
                input.pointerType = kind;
                assert_eq!(inner.follow_touch(hwnd, input), None);
            }
            assert!(heard.borrow().is_empty());
        })
    }

    #[test]
    fn windows_touch_cancellation_wins_over_release() -> anyhow::Result<()> {
        with_window(async |_, hwnd, inner, heard| {
            inner.follow_touch(hwnd, sample(3, POINTER_FLAG_DOWN, 0));
            inner.follow_touch(hwnd, sample(3, POINTER_FLAG_CANCELED | POINTER_FLAG_UP, 1));
            inner.follow_touch(hwnd, sample(3, POINTER_FLAG_UP, 2));
            let phases: Vec<_> = heard
                .borrow()
                .iter()
                .map(|(event, _)| event.phase)
                .collect();
            assert_eq!(phases, [TouchPhase::Started, TouchPhase::Cancelled]);
        })
    }

    #[test]
    fn windows_touch_lost_capture_and_dialog_cancel_once_after_the_update() -> anyhow::Result<()> {
        with_window(async |cx, hwnd, inner, heard| {
            for id in 1..=3 {
                inner.follow_touch(hwnd, sample(id, POINTER_FLAG_DOWN, 0));
            }
            let ids: Vec<_> = heard
                .take()
                .into_iter()
                .map(|(event, _)| event.id)
                .collect();
            for (message, wparam, cancelled) in [
                (WM_POINTERCAPTURECHANGED, 1, &ids[..1]),
                (WM_POINTERCAPTURECHANGED, 1, &[]),
                (WM_ENABLE, 1, &[]),
                (WM_ENABLE, 0, &ids[1..]),
                (WM_ENABLE, 0, &[]),
            ] {
                cx.update(|_, _| {
                    inner.handle_msg(hwnd, message, WPARAM(wparam), LPARAM(0));
                })
                .unwrap();
                cx.foreground_executor().spawn(async {}).await;
                let events: Vec<_> = heard
                    .take()
                    .into_iter()
                    .map(|(event, free)| (event.id, event.phase, free))
                    .collect();
                let expected: Vec<_> = cancelled
                    .iter()
                    .map(|id| (*id, TouchPhase::Cancelled, true))
                    .collect();
                assert_eq!(events, expected, "message {message:#x} {wparam}");
            }
        })
    }

    #[test]
    fn windows_touch_only_a_tap_ends_composition() -> anyhow::Result<()> {
        with_window(async |_, hwnd, inner, _| {
            for (id, x) in [(1, 120), (2, -18)] {
                inner.state.ime_composing.set(true);
                inner.follow_touch(hwnd, sample(id, POINTER_FLAG_DOWN, 0));
                assert!(inner.state.ime_composing.get());
                let mut up = sample(id, POINTER_FLAG_UP, 1);
                up.ptPixelLocation.x = x;
                inner.follow_touch(hwnd, up);
                assert_eq!(inner.state.ime_composing.get(), id == 1);
            }
        })
    }
}
