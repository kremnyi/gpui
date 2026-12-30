//! Input from a real X server. Only run by linux-window-tests.sh on a private Xvfb display.
use super::*;
use gpui::{
    Empty, FontId, GraphicalEnvironment, MouseButton, PlatformTextSystem as _, TextRenderingMode,
    TouchPhase, WindowBounds, WindowHandle, WindowKind,
};
use raw_window_handle::{HasWindowHandle as _, RawWindowHandle};
use std::{any::Any, cell::Cell, process::Command};

/// A client without an app, so a test decides when it handles its events.
pub(super) struct Display {
    event_loop: calloop::EventLoop<'static, ()>,
    pub(super) client: X11Connection,
    _receivers: Box<dyn Any>,
}

pub(super) struct TestWindow {
    pub(super) window: Box<dyn PlatformWindow>,
    pub(super) id: xproto::Window,
    is_hovered: Rc<Cell<bool>>,
    /// The input that the window got, oldest first.
    pub(super) input: Rc<RefCell<Vec<PlatformInput>>>,
}

impl TestWindow {
    /// The position of the last mouse move, in device pixels.
    fn last_move(&self) -> Option<Point<f32>> {
        self.input.borrow().iter().rev().find_map(|input| {
            let PlatformInput::MouseMove(event) = input else {
                return None;
            };
            let scale_factor = self.window.scale_factor();
            Some(event.position.map(|value| f32::from(value) * scale_factor))
        })
    }

    /// The names of the keys that went down and up.
    fn keys(&self) -> Vec<(&'static str, String)> {
        let input = self.input.borrow();
        let keys = input.iter().filter_map(|input| match input {
            PlatformInput::KeyDown(event) => Some(("down", event.keystroke.key.clone())),
            PlatformInput::KeyUp(event) => Some(("up", event.keystroke.key.clone())),
            _ => None,
        });
        keys.collect()
    }

    /// Whether Control was held, in each report of the modifiers.
    fn control_reports(&self) -> Vec<bool> {
        let input = self.input.borrow();
        let reports = input.iter().filter_map(|input| match input {
            PlatformInput::ModifiersChanged(event) => Some(event.modifiers.control),
            _ => None,
        });
        reports.collect()
    }
}

impl Display {
    pub(super) fn connect() -> Self {
        assert_eq!(
            std::env::var("GPUI_TEST_ISOLATED_DISPLAY").unwrap(),
            std::env::var("DISPLAY").unwrap()
        );
        let event_loop = calloop::EventLoop::try_new().unwrap();
        let (common, main, power) = LinuxCommon::new(event_loop.get_signal());
        let client = X11Connection::attach(
            event_loop.handle(),
            Rc::new(RefCell::new(common)),
            &GraphicalEnvironment::detect(),
        )
        .unwrap();
        Self {
            event_loop,
            client,
            _receivers: Box::new((main, power)),
        }
    }

    /// Shows a window at the top left of the screen.
    pub(super) fn open_window(&mut self, id: u64) -> TestWindow {
        self.open_window_of_kind(id, WindowKind::Normal)
    }

    /// A dialog belongs to the window that has the keyboard.
    fn open_window_of_kind(&mut self, id: u64, kind: WindowKind) -> TestWindow {
        let params = WindowParams {
            window_bounds: WindowBounds::Windowed(Bounds::new(
                Point::default(),
                gpui::size(px(100.), px(100.)),
            )),
            titlebar: None,
            kind,
            is_movable: true,
            app_owns_titlebar_drag: false,
            is_resizable: true,
            is_minimizable: true,
            focus: false,
            show: true,
            icon: None,
            display_id: None,
            app_id: None,
            window_min_size: None,
        };
        let handle = WindowHandle::<Empty>::new(id.into());
        let mut window = self.client.open_window(handle.into(), params).unwrap();
        let RawWindowHandle::Xcb(raw) = window.window_handle().unwrap().as_raw() else {
            panic!("expected an XCB window");
        };
        let id = raw.window.get();
        let is_hovered = Rc::new(Cell::new(false));
        window.on_hover_status_change(Box::new({
            let is_hovered = is_hovered.clone();
            move |value| is_hovered.set(value)
        }));
        let input = Rc::new(RefCell::new(Vec::new()));
        window.on_input(Box::new({
            let input = input.clone();
            move |event| {
                input.borrow_mut().push(event);
                gpui::DispatchEventResult::default()
            }
        }));
        window.map_window().unwrap();
        self.wait_until("the window is visible", || window.visibility().is_visible());
        TestWindow {
            window,
            id,
            is_hovered,
            input,
        }
    }

    /// Handles events until `done`, for five seconds at most.
    pub(super) fn wait_until(&mut self, what: &str, done: impl Fn() -> bool) {
        let xcb_connection = self.client.0.0.borrow().xcb_connection.clone();
        for _ in 0..500 {
            // Events that were read along with a reply don't wake the event loop.
            self.client.process_x11_events(&xcb_connection).unwrap();
            if done() {
                return;
            }
            self.event_loop
                .dispatch(Some(Duration::from_millis(10)), &mut ())
                .unwrap();
        }
        panic!("timed out waiting until {what}");
    }

    /// Handles the events that are there, and waits a moment for more.
    pub(super) fn handle_events(&mut self) {
        let xcb_connection = self.client.0.0.borrow().xcb_connection.clone();
        self.client.process_x11_events(&xcb_connection).unwrap();
        self.event_loop
            .dispatch(Some(Duration::from_millis(10)), &mut ())
            .unwrap();
    }
}

#[expect(
    clippy::disallowed_methods,
    reason = "the test has nothing else to do while xdotool runs"
)]
pub(super) fn xdotool(args: &[&str]) {
    let status = Command::new("xdotool").args(args).status().unwrap();
    assert!(status.success());
}

// A server whose RandR is older than 1.3 refuses to list its modes, as it does for a window that is
// gone.
#[test]
#[ignore = "requires a private display and input devices"]
fn isolated_display_windows_refresh_without_the_modes_of_the_monitors() {
    let mut display = Display::connect();
    let window = display.open_window(1);
    let mut state = display.client.0.0.borrow_mut();
    state.stop_refresh_loop(window.id);
    let destroy = state.xcb_connection.destroy_window(window.id).unwrap();
    destroy.check().unwrap();
    assert!(state.query_monitor_refresh_rates(window.id).is_err());

    state.monitor_refresh_rates.clear();
    state.windows.get_mut(&window.id).unwrap().refresh_state = None;
    state.update_refresh_loop(window.id);
    let refresh_state = &state.windows[&window.id].refresh_state;
    let sixty_hertz = Duration::from_micros(1_000_000 / 60);
    assert!(
        matches!(refresh_state, Some(RefreshState::PeriodicRefresh { refresh_rate, .. })
            if *refresh_rate == sixty_hertz)
    );
    drop(state);
}

// Programs that type text for the user change the keymap for each character, so it can change
// again while it is read. A keyboard that doesn't exist can't be read either.
#[test]
#[ignore = "requires a private display and input devices"]
fn isolated_display_keeps_the_keymap_when_a_new_one_cannot_be_read() {
    let mut display = Display::connect();
    let window = display.open_window(1);
    xdotool(&["windowfocus", &window.id.to_string()]);
    let state = display.client.0.0.clone();
    let keyboard = std::mem::replace(&mut state.borrow_mut().xkb_device_id, 100);
    display
        .client
        .handle_event(Event::XkbMapNotify(Default::default()));
    state.borrow_mut().xkb_device_id = keyboard;

    xdotool(&["key", "a"]);
    display.wait_until("the key arrives", || {
        window.input.borrow().iter().any(
            |input| matches!(input, PlatformInput::KeyDown(event) if event.keystroke.key == "a"),
        )
    });
}

// Reading the compose table would delay the first window, so it waits for a key that can use it.
#[test]
#[ignore = "requires a private display and input devices"]
fn isolated_display_first_key_can_be_a_dead_key() {
    let mut display = Display::connect();
    let window = display.open_window(1);
    let state = display.client.0.0.clone();
    assert!(state.borrow().compose_state.is_none());

    window
        .window
        .on_input(Box::new(|_| gpui::DispatchEventResult {
            propagate: true,
            default_prevented: false,
        }));
    xdotool(&["windowfocus", &window.id.to_string(), "key", "dead_acute"]);
    display.wait_until("the accent is pending", || {
        state.borrow().pre_edit_text.as_deref() == Some("´")
    });
    xdotool(&["key", "e"]);
    display.wait_until("the accent is used", || {
        state.borrow().pre_edit_text.is_none()
    });
    let state = state.borrow();
    let compose = state.compose_state.as_ref().expect("compose state");
    assert_eq!(compose.utf8().as_deref(), Some("é"));
}

#[test]
#[ignore = "requires a private display and input devices"]
fn isolated_display_a_consumed_dead_key_does_not_accent_the_next_letter() {
    let mut display = Display::connect();
    let window = display.open_window(1);
    let presses = Rc::new(RefCell::new(Vec::new()));
    window.window.on_input(Box::new({
        let presses = presses.clone();
        move |event| {
            let mut propagate = true;
            if let PlatformInput::KeyDown(event) = event {
                let mut presses = presses.borrow_mut();
                propagate = !presses.is_empty();
                presses.push(event.keystroke.key_char);
            }
            gpui::DispatchEventResult {
                propagate,
                default_prevented: false,
            }
        }
    }));
    xdotool(&[
        "windowfocus",
        &window.id.to_string(),
        "key",
        "dead_acute",
        "e",
    ]);
    display.wait_until("both presses arrive", || presses.borrow().len() >= 2);
    assert_eq!(*presses.borrow(), [None, Some("e".into())]);
}

// An app that keeps the keys that are down matches the release to the press by the name.
#[test]
#[ignore = "requires a private display and input devices"]
fn isolated_display_releases_a_key_by_the_name_of_its_press() {
    let mut display = Display::connect();
    let window = display.open_window(1);

    let id = window.id.to_string();
    xdotool(&["windowfocus", &id, "keydown", "shift", "keydown", "1"]);
    xdotool(&["keyup", "shift", "keyup", "1"]);
    display.wait_until("the key is up", || {
        window.keys().iter().any(|(kind, _)| *kind == "up")
    });
    let keys = [("down", "!".to_owned()), ("up", "!".to_owned())];
    assert_eq!(window.keys(), keys);
}

// A volume key takes the keyboard while it is down. A figure in a game must not run on when the
// user lets another key go meanwhile.
#[test]
#[ignore = "requires a private display and input devices"]
fn isolated_display_releases_the_keys_that_went_up_during_a_grab() {
    let mut display = Display::connect();
    let window = display.open_window(1);
    let desktop = OtherProgram::open_window(Bounds::new(point(600, 400), size(50, 50)));
    let (is_down, is_up) = (
        |key: &str| ("down", key.to_owned()),
        |key: &str| ("up", key.to_owned()),
    );

    let id = window.id.to_string();
    xdotool(&["windowfocus", &id, "keydown", "Right", "keydown", "space"]);
    display.wait_until("both keys are down", || {
        window.keys().contains(&is_down("space"))
    });
    desktop.grab_keyboard();
    xdotool(&["keyup", "Right"]);
    desktop.ungrab_keyboard();
    display.wait_until("one key is up", || window.keys().contains(&is_up("right")));
    assert!(!window.keys().contains(&is_up("space")));

    xdotool(&["keyup", "space"]);
    display.wait_until("the other key is up", || {
        window.keys().contains(&is_up("space"))
    });
    let releases = window
        .keys()
        .iter()
        .filter(|(kind, _)| *kind == "up")
        .count();
    assert_eq!(releases, 2);
}

// An app can show its shortcuts while Control is held.
#[test]
#[ignore = "requires a private display and input devices"]
fn isolated_display_window_without_the_keyboard_sees_modifiers_as_released() {
    let mut display = Display::connect();
    let (first, second) = (display.open_window(1), display.open_window(2));

    xdotool(&["windowfocus", &first.id.to_string(), "keydown", "ctrl"]);
    display.wait_until("the first window sees Control", || {
        first.control_reports().last() == Some(&true)
    });
    xdotool(&["windowfocus", &second.id.to_string()]);
    display.wait_until("the second window sees Control", || {
        second.control_reports().last() == Some(&true)
    });
    assert_eq!(first.control_reports().last(), Some(&false));
    assert_eq!(second.window.modifiers(), Modifiers::control());

    xdotool(&["keyup", "ctrl"]);
    display.wait_until("the second window sees the release", || {
        second.control_reports().last() == Some(&false)
    });

    // A dialog of the app can take the keyboard too. Until then, the release of a modifier must
    // not run a key binding behind the dialog.
    xdotool(&["keydown", "ctrl"]);
    display.wait_until("the second window sees Control again", || {
        second.control_reports().last() == Some(&true)
    });
    let dialog = display.open_window_of_kind(3, WindowKind::Dialog);
    xdotool(&["keyup", "ctrl"]);
    let client = display.client.0.clone();
    display.wait_until("the key is up", || {
        client.0.borrow().modifiers == Modifiers::default()
    });
    assert_eq!(second.control_reports().last(), Some(&true));
    xdotool(&["windowfocus", &dialog.id.to_string()]);
    display.wait_until("the second window hears of it", || {
        second.control_reports().last() == Some(&false)
    });
}

// Ctrl+W can close a window, and the user goes on with another shortcut.
#[test]
#[ignore = "requires a private display and input devices"]
fn isolated_display_window_after_a_closed_one_sees_held_modifiers() {
    let mut display = Display::connect();
    let (first, second) = (display.open_window(1), display.open_window(2));
    xdotool(&["windowfocus", &first.id.to_string(), "keydown", "ctrl"]);
    display.wait_until("the first window sees Control", || {
        first.control_reports().last() == Some(&true)
    });
    drop(first);
    xdotool(&["windowfocus", &second.id.to_string()]);
    display.wait_until("the second window sees Control", || {
        second.control_reports().last() == Some(&true)
    });
    xdotool(&["keyup", "ctrl"]);
}

#[test]
#[ignore = "requires a private display and input devices"]
fn isolated_display_modifiers_stay_held_when_the_pointer_enters_and_leaves() {
    let mut display = Display::connect();
    let window = display.open_window(1);
    let is_control_held = |input: &PlatformInput| match input {
        PlatformInput::ModifiersChanged(event) => Some(event.modifiers.control),
        PlatformInput::MouseMove(event) => Some(event.modifiers.control),
        PlatformInput::MouseExited(event) => Some(event.modifiers.control),
        _ => None,
    };
    let reports = || {
        let input = window.input.borrow();
        input.iter().filter_map(is_control_held).collect::<Vec<_>>()
    };

    xdotool(&["mousemove", "500", "300"]);
    xdotool(&["windowfocus", &window.id.to_string(), "keydown", "ctrl"]);
    display.wait_until("the window sees Control", || {
        reports().last() == Some(&true)
    });
    window.input.borrow_mut().clear();
    xdotool(&["mousemove", "50", "50"]);
    display.wait_until("the pointer enters", || window.is_hovered.get());
    xdotool(&["mousemove", "500", "300"]);
    display.wait_until("the pointer leaves", || !window.is_hovered.get());
    xdotool(&["keyup", "ctrl"]);
    let reports = reports();
    assert!(reports.len() >= 2, "{reports:?}");
    assert!(reports.iter().all(|held| *held), "{reports:?}");
}

#[test]
#[ignore = "requires a private display and input devices"]
fn isolated_display_handles_empty_pointer_masks() {
    let mut display = Display::connect();
    let window = display.open_window(1);
    window.input.borrow_mut().clear();
    let crossing = xinput::EnterEvent {
        event: window.id,
        mode: xinput::NotifyMode::NORMAL,
        ..Default::default()
    };
    display
        .client
        .handle_event(Event::XinputEnter(crossing.clone()));
    for (valuator_mask, expected_moves) in [(vec![], 1), (vec![1], 2)] {
        display
            .client
            .handle_event(Event::XinputMotion(xinput::MotionEvent {
                event: window.id,
                axisvalues: vec![xinput::Fp3232::default(); valuator_mask.len()],
                valuator_mask,
                ..Default::default()
            }));
        assert_eq!(window.input.borrow().len(), expected_moves);
    }
    display.client.handle_event(Event::XinputLeave(crossing));
    let input = window.input.borrow();
    let [
        PlatformInput::MouseMove(enter),
        PlatformInput::MouseMove(motion),
        PlatformInput::MouseExited(leave),
    ] = input.as_slice()
    else {
        panic!("expected an enter, one pointer move and an exit");
    };
    assert_eq!(enter.pressed_button, None);
    assert_eq!(motion.pressed_button, None);
    assert_eq!(leave.pressed_button, None);
}

// `hide_cursor_until_mouse_moves` hides the cursor while the user types.
#[test]
#[ignore = "requires a private display and input devices"]
fn isolated_display_keeps_the_cursor_hidden_while_scrolling() {
    let mut display = Display::connect();
    let window = display.open_window(1);
    xdotool(&["mousemove", "50", "50"]);
    display.wait_until("the pointer enters", || window.is_hovered.get());
    display.client.hide_cursor_until_mouse_moves();
    assert!(!display.client.is_cursor_visible());

    // The first two axes are those of the pointer. A wheel or a touchpad has more, which xdotool
    // can't move.
    for (axis, is_visible) in [(3, false), (0, true)] {
        let motion = xinput::MotionEvent {
            event: window.id,
            button_mask: vec![0],
            valuator_mask: vec![1 << axis],
            axisvalues: vec![xinput::Fp3232::default()],
            ..Default::default()
        };
        display.client.handle_event(Event::XinputMotion(motion));
        let state = display.client.is_cursor_visible();
        assert_eq!(state, is_visible, "axis {axis}");
    }
}

#[test]
#[ignore = "requires a private display and input devices"]
fn isolated_display_cancels_a_touchpad_scroll_whose_lift_is_lost() {
    let mut display = Display::connect();
    let window = display.open_window(1);
    let device = 2;
    let scroll_to = |integral| {
        let motion = xinput::MotionEvent {
            event: window.id,
            sourceid: device,
            button_mask: vec![0],
            valuator_mask: vec![1 << 3],
            axisvalues: vec![xinput::Fp3232 { integral, frac: 0 }],
            ..Default::default()
        };
        display.client.handle_event(Event::XinputMotion(motion));
    };
    let crossing = |mode| xinput::EnterEvent {
        event: window.id,
        mode,
        buttons: vec![0],
        ..Default::default()
    };
    let interruptions = [
        Event::FocusOut(xproto::FocusOutEvent {
            event: window.id,
            ..Default::default()
        }),
        Event::XinputLeave(crossing(xinput::NotifyMode::GRAB)),
        Event::XinputLeave(crossing(xinput::NotifyMode::NORMAL)),
        Event::XinputEnter(crossing(xinput::NotifyMode::PASSIVE_UNGRAB)),
        Event::XinputHierarchy(Default::default()),
        Event::XinputDeviceChanged(xinput::DeviceChangedEvent {
            response_type: 0,
            extension: 0,
            sequence: 0,
            length: 0,
            event_type: xinput::DEVICE_CHANGED_EVENT,
            deviceid: device,
            time: 0,
            sourceid: device,
            reason: xinput::ChangeReason::DEVICE_CHANGE,
            classes: Vec::new(),
        }),
    ];
    for interruption in interruptions {
        let name = format!("{interruption:?}");
        let axis = |number| ScrollAxisState {
            valuator_number: Some(number),
            multiplier: 1.,
            ..Default::default()
        };
        let touchpad = PointerDeviceState {
            touchpad: true,
            horizontal: axis(2),
            vertical: axis(3),
        };
        let mut state = display.client.0.0.borrow_mut();
        state.pointer_device_states.insert(device, touchpad);
        drop(state);
        window.input.borrow_mut().clear();
        scroll_to(0);
        scroll_to(1);
        display.client.handle_event(interruption);
        scroll_to(1);
        let input = window.input.borrow();
        let phases = input.iter().filter_map(|input| match input {
            PlatformInput::Scroll(scroll) => Some(scroll.touch_phase),
            _ => None,
        });
        assert_eq!(
            phases.collect::<Vec<_>>(),
            [TouchPhase::Moved, TouchPhase::Cancelled],
            "{name}"
        );
    }
}

// A container or a minimal desktop can lack a cursor theme. `.github/scripts/linux-window-tests.sh`
// runs this test on its own, with an `XCURSOR_PATH` that has none.
#[test]
#[ignore = "requires a private display and input devices"]
fn x11_has_cursors_without_a_theme() {
    use x11rb::protocol::xfixes::ConnectionExt as _;

    let mut display = Display::connect();
    let window = display.open_window(1);
    xdotool(&["mousemove", "50", "50"]);
    display.wait_until("the pointer enters", || window.is_hovered.get());
    let connection = display.client.0.0.borrow().xcb_connection.clone();
    let shown_cursor = || {
        connection.sync().unwrap();
        let image = connection.xfixes_get_cursor_image().unwrap().reply();
        image.unwrap().cursor_image
    };
    // The window has no cursor of its own yet, so this is the one of the desktop.
    let mut cursors = vec![shown_cursor()];
    for style in [
        CursorStyle::Arrow,
        CursorStyle::IBeam,
        CursorStyle::Crosshair,
        CursorStyle::OpenHand,
        CursorStyle::PointingHand,
        CursorStyle::ResizeLeft,
        CursorStyle::ResizeRight,
        CursorStyle::ResizeUp,
        CursorStyle::ResizeDown,
        CursorStyle::ResizeLeftRight,
        CursorStyle::ResizeUpDown,
        CursorStyle::ResizeUpLeftDownRight,
        CursorStyle::ResizeUpRightDownLeft,
    ] {
        display.client.set_cursor_style(style);
        let cursor = shown_cursor();
        assert!(!cursors.contains(&cursor), "{style:?}");
        cursors.push(cursor);
    }
}

/// The ID of the pointer that all mice move.
const CORE_POINTER: xinput::DeviceId = 2;

/// Another program, with a window that covers `area` of the screen.
struct OtherProgram {
    connection: XCBConnection,
    window: xproto::Window,
}

impl OtherProgram {
    fn open_window(area: Bounds<i32>) -> Self {
        let (connection, screen) = XCBConnection::connect(None).unwrap();
        let window = connection.generate_id().unwrap();
        connection
            .create_window(
                x11rb::COPY_DEPTH_FROM_PARENT,
                window,
                connection.setup().roots[screen].root,
                area.origin.x as i16,
                area.origin.y as i16,
                area.size.width as u16,
                area.size.height as u16,
                0,
                xproto::WindowClass::INPUT_OUTPUT,
                x11rb::COPY_FROM_PARENT,
                &xproto::CreateWindowAux::new().override_redirect(1),
            )
            .unwrap();
        connection.map_window(window).unwrap().check().unwrap();
        Self { connection, window }
    }

    fn atom(&self, name: &str) -> xproto::Atom {
        let cookie = self.connection.intern_atom(false, name.as_bytes()).unwrap();
        cookie.reply().unwrap().atom
    }

    fn focus(&self, window: xproto::Window) {
        let focus =
            self.connection
                .set_input_focus(xproto::InputFocus::NONE, window, x11rb::CURRENT_TIME);
        focus.unwrap().check().unwrap();
    }

    /// Becomes the desktop's settings manager.
    fn own_xsettings(&self) {
        let selection = self.atom("_XSETTINGS_S0");
        let owner =
            self.connection
                .set_selection_owner(self.window, selection, x11rb::CURRENT_TIME);
        owner.unwrap().check().unwrap();
    }

    fn set_window_scaling_factor(&self, factor: i32) {
        let factor = XSettingValue::Integer(factor);
        self.set_xsettings(&[(b"Gdk/WindowScalingFactor", factor)]);
    }

    fn set_xsettings(&self, settings: &[(&[u8], XSettingValue)]) {
        let property = self.atom("_XSETTINGS_SETTINGS");
        let data = tests::xsettings_test_data(true, settings);
        let change = self.connection.change_property8(
            xproto::PropMode::REPLACE,
            self.window,
            property,
            property,
            &data,
        );
        change.unwrap().check().unwrap();
    }

    /// Grabs the pointer like GTK 3 does for a menu.
    fn grab_pointer(&self) {
        let grab = self.connection.xinput_xi_grab_device(
            self.window,
            x11rb::CURRENT_TIME,
            x11rb::NONE,
            CORE_POINTER,
            xproto::GrabMode::ASYNC,
            xproto::GrabMode::ASYNC,
            xinput::GrabOwner::OWNER,
            &[u32::from(xinput::XIEventMask::BUTTON_PRESS)],
        );
        let status = grab.unwrap().reply().unwrap().status;
        assert_eq!(status, xproto::GrabStatus::SUCCESS);
    }

    fn ungrab_pointer(&self) {
        let ungrab = self
            .connection
            .xinput_xi_ungrab_device(x11rb::CURRENT_TIME, CORE_POINTER);
        ungrab.unwrap().check().unwrap();
    }

    /// Grabs the keyboard like a desktop does for its own shortcuts.
    fn grab_keyboard(&self) {
        let mode = xproto::GrabMode::ASYNC;
        let grab =
            self.connection
                .grab_keyboard(false, self.window, x11rb::CURRENT_TIME, mode, mode);
        let status = grab.unwrap().reply().unwrap().status;
        assert_eq!(status, xproto::GrabStatus::SUCCESS);
    }

    fn ungrab_keyboard(&self) {
        let ungrab = self.connection.ungrab_keyboard(x11rb::CURRENT_TIME);
        ungrab.unwrap().check().unwrap();
    }

    fn move_pointer(&self, x: i16, y: i16) {
        let root = self.connection.setup().roots[0].root;
        let warp = self
            .connection
            .warp_pointer(x11rb::NONE, root, 0, 0, 0, 0, x, y);
        warp.unwrap().check().unwrap();
    }
}

// Moving the pointer into a window also sends a motion event, but here only the windows move.
#[test]
#[ignore = "requires a private display and input devices"]
fn isolated_display_reports_a_pointer_that_a_window_appears_under() {
    let mut display = Display::connect();
    let window = display.open_window(1);
    let other = OtherProgram::open_window(Bounds::new(point(0, 0), size(500, 500)));
    other.move_pointer(70, 80);
    display.wait_until("the other window is in front", || !window.is_hovered.get());
    window.input.borrow_mut().clear();
    other
        .connection
        .destroy_window(other.window)
        .unwrap()
        .check()
        .unwrap();
    display.wait_until("the pointer is back", || window.is_hovered.get());
    assert_eq!(window.last_move(), Some(point(70., 80.)));
}

// The menu of a desktop panel can open from the keyboard, while the pointer is over another program.
#[test]
#[ignore = "requires a private display and input devices"]
fn isolated_display_ends_the_hover_when_the_pointer_leaves_during_a_grab() {
    let mut display = Display::connect();
    let window = display.open_window(1);
    let menu = OtherProgram::open_window(Bounds::new(point(600, 400), size(50, 50)));
    menu.move_pointer(50, 50);
    menu.focus(window.id);
    display.wait_until("the pointer enters", || window.is_hovered.get());
    let client = display.client.0.clone();
    let has_focus = || client.0.borrow().keyboard_focused_window == Some(window.id);
    display.wait_until("the window has the focus", has_focus);

    menu.grab_pointer();
    menu.focus(menu.window);
    display.wait_until("the menu has the focus", || !has_focus());
    menu.ungrab_pointer();
    display.wait_until("the pointer is still there", || window.is_hovered.get());

    menu.focus(window.id);
    display.wait_until("the window has the focus again", has_focus);
    xdotool(&["keydown", "ctrl"]);
    menu.grab_pointer();
    menu.move_pointer(610, 410);
    menu.ungrab_pointer();
    menu.focus(menu.window);
    display.wait_until("the hover ends", || !window.is_hovered.get());
    xdotool(&["keyup", "ctrl"]);
    // The window doesn't hear of the release.
    let input = window.input.borrow();
    let modifiers = input.iter().rev().find_map(|input| match input {
        PlatformInput::MouseExited(event) => Some(event.modifiers),
        _ => None,
    });
    assert_eq!(modifiers, Some(Modifiers::default()));
}

#[test]
#[ignore = "requires a private display and input devices"]
fn isolated_display_ends_the_press_when_the_window_is_moved_by_its_title_bar() {
    let mut display = Display::connect();
    let window = display.open_window(1);
    let manager = OtherProgram::open_window(Bounds::new(point(600, 400), size(50, 50)));
    let presses = || {
        let input = window.input.borrow();
        let presses = input.iter().filter_map(|input| match input {
            PlatformInput::MouseDown(event) => Some(("down", Some(event.button), event.position)),
            PlatformInput::MouseUp(event) => Some(("up", Some(event.button), event.position)),
            PlatformInput::MouseExited(event) => {
                Some(("exit", event.pressed_button, event.position))
            }
            _ => None,
        });
        presses.collect::<Vec<_>>()
    };
    let left = Some(MouseButton::Left);
    let inside = point(px(50.), px(50.));
    let outside = point(px(-1.), px(-1.));
    manager.move_pointer(50, 50);
    display.wait_until("the pointer enters", || window.is_hovered.get());

    // Leaving the window during a drag is not the end of it.
    xdotool(&["mousedown", "1", "mousemove", "300", "300"]);
    display.wait_until("the hover ends", || !window.is_hovered.get());
    xdotool(&["mousemove", "50", "50"]);
    display.wait_until("the pointer is back", || window.is_hovered.get());
    let exit = ("exit", left, point(px(300.), px(300.)));
    assert_eq!(presses(), [("down", left, inside), exit]);

    window.input.borrow_mut().clear();
    window.window.start_window_move();
    manager.grab_pointer();
    display.wait_until("the press ends", || !window.is_hovered.get());
    assert_eq!(presses(), [("up", left, outside), ("exit", None, inside)]);

    // The window has moved along with the pointer, so the pointer is where it was.
    window.input.borrow_mut().clear();
    xdotool(&["mouseup", "1"]);
    manager.ungrab_pointer();
    display.wait_until("the pointer is there again", || window.is_hovered.get());
    assert_eq!(window.last_move(), Some(point(50., 50.)));
    assert_eq!(presses(), []);
}

#[test]
#[ignore = "requires a private display and input devices"]
fn isolated_display_hears_the_releases_of_a_press_that_the_window_was_hidden_during() {
    let mut display = Display::connect();
    let window = display.open_window(1);
    let other = OtherProgram::open_window(Bounds::new(point(600, 400), size(50, 50)));
    let connection = display.client.0.0.borrow().xcb_connection.clone();
    let hide = |display: &mut Display| {
        connection.unmap_window(window.id).unwrap().check().unwrap();
        let client = display.client.0.0.clone();
        display.wait_until("the window is hidden", || {
            let client = client.borrow();
            !client.windows[&window.id].is_mapped && client.mouse_focused_window.is_none()
        });
        window.input.borrow_mut().clear();
    };
    let show = |display: &mut Display| {
        connection.map_window(window.id).unwrap().check().unwrap();
        let client = display.client.0.0.clone();
        display.wait_until("the window is back", || {
            client.borrow().windows[&window.id].is_mapped
        });
    };
    let settle = |display: &mut Display| (0..5).for_each(|_| display.handle_events());
    let presses = || {
        let input = window.input.borrow();
        let presses = input.iter().filter_map(|input| match input {
            PlatformInput::MouseDown(event) => Some(("down", event.button, event.position)),
            PlatformInput::MouseUp(event) => Some(("up", event.button, event.position)),
            _ => None,
        });
        presses.collect::<Vec<_>>()
    };
    let (left, right) = (MouseButton::Left, MouseButton::Right);
    let inside = point(px(50.), px(50.));
    let beside = point(px(620.), px(420.));

    // A press that has ended, and then a click and a drag in another program.
    other.move_pointer(50, 50);
    display.wait_until("the pointer enters", || window.is_hovered.get());
    xdotool(&["click", "1"]);
    display.wait_until("the click arrives", || presses().len() == 2);
    hide(&mut display);
    xdotool(&["mousemove", "620", "420", "click", "1", "mousedown", "1"]);
    xdotool(&["mousemove", "630", "430", "mouseup", "1"]);
    settle(&mut display);
    assert_eq!(presses(), []);

    // Each button ends its own press.
    other.move_pointer(50, 50);
    show(&mut display);
    display.wait_until("the pointer is back", || window.is_hovered.get());
    xdotool(&["mousedown", "1", "mousedown", "3"]);
    display.wait_until("both buttons are down", || presses().len() == 2);
    hide(&mut display);
    xdotool(&["click", "4", "mouseup", "3"]);
    display.wait_until("the right button is up", || !presses().is_empty());
    settle(&mut display);
    assert_eq!(presses(), [("up", right, inside)]);
    xdotool(&["mouseup", "1"]);
    display.wait_until("the left button is up", || presses().len() == 2);
    assert_eq!(presses(), [("up", right, inside), ("up", left, inside)]);

    // The window is back before the release, under the pointer or beside it.
    for (x, y, position) in [(50, 50, inside), (620, 420, beside)] {
        other.move_pointer(50, 50);
        show(&mut display);
        display.wait_until("the pointer is back", || window.is_hovered.get());
        xdotool(&["mousedown", "1"]);
        display.wait_until("the button is down", || !presses().is_empty());
        hide(&mut display);
        show(&mut display);
        other.move_pointer(x, y);
        settle(&mut display);
        xdotool(&["mouseup", "1"]);
        display.wait_until("the button is up", || !presses().is_empty());
        settle(&mut display);
        assert_eq!(presses(), [("up", left, position)]);
        hide(&mut display);
    }

    // The release comes before the client knows that the window is hidden.
    other.move_pointer(50, 50);
    show(&mut display);
    display.wait_until("the pointer is back", || window.is_hovered.get());
    xdotool(&["mousedown", "1"]);
    display.wait_until("the button is down", || !presses().is_empty());
    window.input.borrow_mut().clear();
    connection.unmap_window(window.id).unwrap().check().unwrap();
    xdotool(&["mouseup", "1"]);
    display.wait_until("the button is up", || !presses().is_empty());
    hide(&mut display);
    settle(&mut display);
    assert_eq!(presses(), []);

    // Another window is hidden during a drag out of this one.
    let popup = display.open_window(2);
    xdotool(&["windowmove", &popup.id.to_string(), "300", "300"]);
    other.move_pointer(50, 50);
    show(&mut display);
    display.wait_until("the pointer is back", || window.is_hovered.get());
    xdotool(&["mousedown", "1", "mousemove", "620", "420"]);
    display.wait_until("the hover ends", || !window.is_hovered.get());
    connection.unmap_window(popup.id).unwrap().check().unwrap();
    settle(&mut display);
    xdotool(&["mouseup", "1"]);
    display.wait_until("the button is up", || presses().len() > 1);
    settle(&mut display);
    assert_eq!(presses(), [("down", left, inside), ("up", left, beside)]);
    let popup_input = popup.input.borrow();
    assert!(
        !popup_input
            .iter()
            .any(|input| matches!(input, PlatformInput::MouseUp(_)))
    );
}

#[test]
#[ignore = "requires a private display and input devices"]
fn isolated_display_hears_other_programs_only_while_a_hidden_window_is_pressed() {
    let mut display = Display::connect();
    let window = display.open_window(1);
    let other = OtherProgram::open_window(Bounds::new(point(600, 400), size(50, 50)));
    let connection = display.client.0.0.borrow().xcb_connection.clone();
    let settle = |display: &mut Display| (0..5).for_each(|_| display.handle_events());
    let releases_heard = |display: &mut Display| {
        other.move_pointer(620, 420);
        settle(display);
        xdotool(&["click", "--repeat", "20", "--delay", "1", "4"]);
        xdotool(&["click", "--repeat", "5", "--delay", "1", "3"]);
        connection.sync().unwrap();
        std::iter::from_fn(|| connection.poll_for_event().unwrap())
            .filter(|event| matches!(event, Event::XinputRawButtonRelease(_)))
            .count()
    };
    let press_and_hide = |display: &mut Display| {
        other.move_pointer(50, 50);
        connection.map_window(window.id).unwrap().check().unwrap();
        display.wait_until("the pointer enters", || window.is_hovered.get());
        xdotool(&["mousedown", "1"]);
        settle(display);
        connection.unmap_window(window.id).unwrap().check().unwrap();
        display.wait_until("the window is hidden", || !window.is_hovered.get());
        settle(display);
    };
    assert_eq!(releases_heard(&mut display), 0);

    press_and_hide(&mut display);
    assert_eq!(releases_heard(&mut display), 25);
    xdotool(&["mouseup", "1"]);
    settle(&mut display);
    assert_eq!(releases_heard(&mut display), 0);

    // The window is back when the button goes up.
    press_and_hide(&mut display);
    other.move_pointer(50, 50);
    connection.map_window(window.id).unwrap().check().unwrap();
    display.wait_until("the pointer is back", || window.is_hovered.get());
    xdotool(&["mouseup", "1"]);
    settle(&mut display);
    assert_eq!(releases_heard(&mut display), 0);

    // Another window is pressed, and then the hidden one is closed.
    press_and_hide(&mut display);
    let second = display.open_window(2);
    other.move_pointer(50, 50);
    display.wait_until("the pointer enters", || second.is_hovered.get());
    xdotool(&["mousedown", "3"]);
    settle(&mut display);
    let client = display.client.0.0.clone();
    assert_eq!(client.borrow().window_hidden_during_press, None);
    xdotool(&["mouseup", "3", "mouseup", "1"]);
    settle(&mut display);
    assert_eq!(releases_heard(&mut display), 0);
    drop(second);

    press_and_hide(&mut display);
    drop(window);
    settle(&mut display);
    assert_eq!(releases_heard(&mut display), 0);
    assert_eq!(
        display
            .client
            .0
            .0
            .borrow()
            .click
            .clicks
            .held
            .pressed_button(),
        None
    );
    xdotool(&["mouseup", "1"]);
}

// The user can leave an overview of all windows with Escape. Then the window keeps the focus, and
// the pointer is wherever the user moved it.
#[test]
#[ignore = "requires a private display and input devices"]
fn isolated_display_ends_the_hover_when_the_pointer_leaves_during_an_overview() {
    let mut display = Display::connect();
    let window = display.open_window(1);
    let desktop = OtherProgram::open_window(Bounds::new(point(600, 400), size(50, 50)));
    desktop.move_pointer(50, 50);
    desktop.focus(window.id);
    display.wait_until("the pointer enters", || window.is_hovered.get());
    let client = display.client.0.clone();
    let has_focus = || client.0.borrow().keyboard_focused_window == Some(window.id);
    display.wait_until("the window has the focus", has_focus);

    // The shortcut that opens it is up again when the grab ends.
    xdotool(&["keydown", "super"]);
    display.wait_until("super is down", || client.0.borrow().modifiers.platform);
    desktop.grab_pointer();
    desktop.grab_keyboard();
    desktop.move_pointer(610, 410);
    xdotool(&["keyup", "super"]);
    desktop.ungrab_pointer();
    desktop.ungrab_keyboard();
    display.wait_until("the hover ends", || !window.is_hovered.get());
    assert!(has_focus());
    let input = window.input.borrow();
    let modifiers = input.iter().rev().find_map(|input| match input {
        PlatformInput::MouseExited(event) => Some(event.modifiers),
        _ => None,
    });
    assert_eq!(modifiers, Some(Modifiers::default()));
    assert_eq!(client.0.borrow().modifiers, Modifiers::default());
    drop(input);

    desktop.move_pointer(50, 50);
    display.wait_until("the pointer enters again", || window.is_hovered.get());
    desktop.grab_pointer();
    desktop.grab_keyboard();
    desktop.ungrab_keyboard();
    desktop.ungrab_pointer();
    xdotool(&["key", "a"]);
    display.wait_until("the key arrives", || {
        window.keys().contains(&("up", "a".to_owned()))
    });
    assert!(window.is_hovered.get());
}

#[test]
#[ignore = "requires a private display and input devices"]
fn isolated_display_reports_a_pointer_that_moved_during_a_grab() {
    let mut display = Display::connect();
    let window = display.open_window(1);
    let menu = OtherProgram::open_window(Bounds::new(point(600, 400), size(50, 50)));
    menu.move_pointer(50, 50);
    display.wait_until("the pointer enters", || window.is_hovered.get());

    menu.grab_pointer();
    menu.move_pointer(70, 50);
    menu.ungrab_pointer();
    let moved_to = |x, y| window.last_move() == Some(point(x, y));
    display.wait_until("the pointer is at its new place", || moved_to(70., 50.));

    // The mouse stays where it is, so a hover that a key press has hidden must not come back.
    window.input.borrow_mut().clear();
    menu.grab_pointer();
    menu.ungrab_pointer();
    menu.move_pointer(80, 50);
    display.wait_until("the pointer moves again", || moved_to(80., 50.));
    assert_eq!(window.input.borrow().len(), 1);
}

// Xfce changes only this setting for the window scaling.
#[test]
#[ignore = "requires a private display and input devices"]
fn isolated_display_follows_the_window_scaling_factor() {
    let mut display = Display::connect();
    let window = display.open_window(1);
    let initial_scale = window.window.scale_factor();
    let desktop = OtherProgram::open_window(Bounds::new(point(600, 400), size(50, 50)));
    desktop.own_xsettings();
    for factor in [2, 3] {
        desktop.set_window_scaling_factor(factor);
        display.wait_until("the scale has changed", || {
            window.window.scale_factor() == factor as f32
        });
    }

    let replacement = OtherProgram::open_window(Bounds::new(point(600, 400), size(50, 50)));
    replacement.set_window_scaling_factor(2);
    replacement.own_xsettings();
    display.wait_until("the new settings are in use", || {
        window.window.scale_factor() == 2.
    });

    let release = replacement.connection.set_selection_owner(
        x11rb::NONE,
        replacement.atom("_XSETTINGS_S0"),
        x11rb::CURRENT_TIME,
    );
    release.unwrap().check().unwrap();
    display.wait_until("the settings manager released the selection", || {
        window.window.scale_factor() == initial_scale
    });

    replacement.own_xsettings();
    display.wait_until("the settings manager restarted", || {
        window.window.scale_factor() == 2.
    });
    let destroy = replacement.connection.destroy_window(replacement.window);
    destroy.unwrap().check().unwrap();
    display.wait_until("the settings window was destroyed", || {
        window.window.scale_factor() == initial_scale
    });

    desktop.own_xsettings();
    display.wait_until("the first settings manager returned", || {
        window.window.scale_factor() == 3.
    });
    drop(desktop);
    display.wait_until("the settings manager disconnected", || {
        window.window.scale_factor() == initial_scale
    });
}

// A window manager without a desktop sets no scale, so it comes from the size of the monitor.
#[test]
#[ignore = "requires a private display and input devices"]
fn isolated_display_follows_the_scale_of_another_monitor() {
    let mut display = Display::connect();
    let window = display.open_window(1);
    let scale_factor = window.window.scale_factor();
    assert_ne!(scale_factor, 2.);
    let other = OtherProgram::open_window(Bounds::new(point(600, 400), size(50, 50)));
    let screen = &other.connection.setup().roots[0];
    let resources = other
        .connection
        .randr_get_screen_resources_current(screen.root)
        .unwrap();
    let name = other.atom("gpui-test-dense");
    let (width, height) = (screen.width_in_pixels, screen.height_in_pixels);
    let millimeters = |pixels: u16| (f32::from(pixels) * 25.4 / 192.).round() as u32;
    let monitor = randr::MonitorInfo {
        name,
        primary: true,
        width,
        height,
        width_in_millimeters: millimeters(width),
        height_in_millimeters: millimeters(height),
        outputs: resources.reply().unwrap().outputs,
        ..Default::default()
    };
    let set = other.connection.randr_set_monitor(screen.root, monitor);
    set.unwrap().check().unwrap();
    display.wait_until("the scale is that of the new monitor", || {
        window.window.scale_factor() == 2.
    });

    let delete = other.connection.randr_delete_monitor(screen.root, name);
    delete.unwrap().check().unwrap();
    display.wait_until("the scale is that of the old monitor", || {
        window.window.scale_factor() == scale_factor
    });
}

#[test]
#[ignore = "requires a private display and input devices"]
fn isolated_display_handles_the_last_of_the_queued_pointer_moves() {
    let mut display = Display::connect();
    let window = display.open_window(1);
    xdotool(&["mousemove", "10", "10"]);
    display.wait_until("the pointer enters", || window.is_hovered.get());
    let scale_factor = window.window.scale_factor();
    let inputs = Rc::new(RefCell::new(Vec::new()));
    window.window.on_input(Box::new({
        let inputs = inputs.clone();
        move |input| {
            let (kind, position) = match input {
                PlatformInput::MouseMove(event) => ("move", event.position),
                PlatformInput::MouseDown(event) => ("press", event.position),
                PlatformInput::MouseUp(event) => ("release", event.position),
                _ => return Default::default(),
            };
            let x = f32::from(position.x) * scale_factor;
            inputs.borrow_mut().push((kind, x.round() as i32));
            Default::default()
        }
    }));

    // All of this happens while the window is busy.
    let steps = "mousemove 20 50 mousemove 30 50 mousedown 1 mousemove 40 50 mousemove 50 50 \
                 mouseup 1 mousemove 60 50";
    xdotool(&steps.split_whitespace().collect::<Vec<_>>());
    display.wait_until("the pointer stops", || {
        inputs.borrow().last() == Some(&("move", 60))
    });
    let expected = [
        ("move", 30),
        ("press", 30),
        ("move", 50),
        ("release", 50),
        ("move", 60),
    ];
    assert_eq!(*inputs.borrow(), expected);
}

#[test]
#[ignore = "requires a private display and input devices"]
fn isolated_display_draws_while_the_pointer_keeps_moving() {
    const MOVES: usize = 100;
    let mut display = Display::connect();
    let window = display.open_window(1);
    xdotool(&["mousemove", "10", "10"]);
    display.wait_until("the pointer enters", || window.is_hovered.get());
    let moves = Rc::new(Cell::new(0));
    window.window.on_input(Box::new({
        let moves = moves.clone();
        move |input| {
            // The pointer moves on before the window has handled the last move.
            if matches!(input, PlatformInput::MouseMove(_)) && moves.get() < MOVES {
                moves.set(moves.get() + 1);
                xdotool(&["mousemove", "50", &(20 + moves.get() % 2).to_string()]);
            }
            Default::default()
        }
    }));
    let moves_before_frame = Rc::new(Cell::new(None));
    window.window.on_request_frame(Box::new({
        let moves_before_frame = moves_before_frame.clone();
        move |_| {
            moves_before_frame.set(moves_before_frame.get().or(Some(moves.get())));
        }
    }));

    xdotool(&["mousemove", "50", "50"]);
    window.window.schedule_frame();
    display.wait_until("a frame is drawn", || moves_before_frame.get().is_some());
    let moves_before_frame = moves_before_frame.get().unwrap();
    assert!(
        (1..MOVES).contains(&moves_before_frame),
        "{moves_before_frame} moves"
    );
}

/// A press of the left button, `time` milliseconds after the server started, `x` pixels from the
/// left.
fn press(window: xproto::Window, time: u32, x: i32) -> Event {
    Event::XinputButtonPress(xinput::ButtonPressEvent {
        event: window,
        detail: 1,
        time,
        event_x: x << 16,
        ..Default::default()
    })
}

// The events carry the times, so the test does not wait for any.
#[test]
#[ignore = "requires a private display and input devices"]
fn isolated_display_double_click_follows_the_settings_manager() {
    use XSettingValue::Integer;
    let manager = OtherProgram::open_window(Bounds::new(point(600, 400), size(50, 50)));
    manager.own_xsettings();
    manager.set_xsettings(&[
        (b"Net/DoubleClickTime", Integer(1000)),
        (b"Net/DoubleClickDistance", Integer(20)),
    ]);
    let mut display = Display::connect();
    let window = display.open_window(1);
    let click_counts = |display: &Display, presses: &[(u32, i32)]| {
        window.input.borrow_mut().clear();
        for &(time, x) in presses {
            display.client.handle_event(press(window.id, time, x));
        }
        let input = window.input.borrow();
        let counts = input.iter().filter_map(|input| match input {
            PlatformInput::MouseDown(event) => Some(event.click_count),
            _ => None,
        });
        counts.collect::<Vec<_>>()
    };
    // Late and far for the defaults, a double click for this desktop.
    assert_eq!(click_counts(&display, &[(0, 0), (800, 15)]), [1, 2]);

    manager.set_xsettings(&[
        (b"Net/DoubleClickTime", Integer(100)),
        (b"Net/DoubleClickDistance", Integer(2)),
    ]);
    let state = display.client.0.0.clone();
    display.wait_until("the client has the new settings", || {
        let interval = state.borrow().desktop_settings.double_click_interval;
        interval == Some(Duration::from_millis(100))
    });
    assert_eq!(click_counts(&display, &[(2000, 0), (2050, 15)]), [1, 1]);
    assert_eq!(click_counts(&display, &[(3000, 0), (3050, 1)]), [1, 2]);
    assert_eq!(click_counts(&display, &[(4000, 0), (4150, 1)]), [1, 1]);
}

// XFCE and MATE tell the programs about subpixels in their settings, not in the X resources.
#[test]
#[ignore = "requires a private display and input devices"]
fn isolated_display_text_follows_the_xft_settings_of_the_settings_manager() {
    use XSettingValue::{Integer, String};
    let manager = OtherProgram::open_window(Bounds::new(point(600, 400), size(50, 50)));
    manager.own_xsettings();
    manager.set_xsettings(&[(b"Xft/RGBA", String(b"none"))]);
    let mut display = Display::connect();
    let text_system = display
        .client
        .0
        .0
        .borrow()
        .common
        .borrow()
        .text_system
        .clone();
    let mode = || text_system.recommended_rendering_mode(FontId(0), px(14.));
    assert_eq!(mode(), TextRenderingMode::Grayscale);

    manager.set_xsettings(&[
        (b"Xft/RGBA", String(b"rgb")),
        (b"Xft/Antialias", Integer(1)),
    ]);
    display.wait_until("the text has subpixels", || {
        mode() == TextRenderingMode::Subpixel
    });
    manager.set_xsettings(&[
        (b"Xft/RGBA", String(b"rgb")),
        (b"Xft/Antialias", Integer(0)),
    ]);
    display.wait_until("the text has none", || {
        mode() == TextRenderingMode::Grayscale
    });
}

fn touch_event(
    kind: fn(xinput::TouchBeginEvent) -> Event,
    window: xproto::Window,
    (device, finger, time): (xinput::DeviceId, u32, u32),
    (x, y): (i32, i32),
) -> Event {
    kind(xinput::TouchBeginEvent {
        event: window,
        sourceid: device,
        detail: finger,
        time,
        event_x: x << 16,
        event_y: y << 16,
        ..Default::default()
    })
}

// The server sends the events of a touchscreen to a window that asked for them.
#[test]
#[ignore = "requires a private display and input devices"]
fn isolated_display_asks_for_the_touches_of_its_windows() {
    let mut display = Display::connect();
    let window = display.open_window(1);
    let xcb = display.client.0.0.borrow().xcb_connection.clone();
    let selected = xcb.xinput_xi_get_selected_events(window.id).unwrap();
    let masks = selected.reply().unwrap().masks;
    let touch = xinput::XIEventMask::TOUCH_BEGIN
        | xinput::XIEventMask::TOUCH_UPDATE
        | xinput::XIEventMask::TOUCH_END;
    let on_pointers = masks
        .iter()
        .find(|mask| mask.deviceid == XINPUT_ALL_DEVICE_GROUPS);
    assert!(
        on_pointers.is_some_and(|mask| mask.mask[0] & touch == touch),
        "{masks:?}"
    );
}

#[test]
#[ignore = "requires a private display and input devices"]
fn isolated_display_fingers_of_a_touchscreen_go_to_their_window() {
    const TOUCHSCREEN: xinput::DeviceId = 90;
    const TOUCHPAD: xinput::DeviceId = 91;
    let mut display = Display::connect();
    let window = display.open_window(1);
    let state = display.client.0.0.clone();
    state
        .borrow_mut()
        .touch_devices
        .extend([(TOUCHSCREEN, true), (TOUCHPAD, false)]);
    let send = |kind: fn(xinput::TouchBeginEvent) -> Event, finger, at| {
        let event = touch_event(kind, window.id, finger, at);
        display.client.handle_event(event);
    };
    let (begin, update, end) = (
        Event::XinputTouchBegin as fn(_) -> _,
        Event::XinputTouchUpdate as fn(_) -> _,
        Event::XinputTouchEnd as fn(_) -> _,
    );

    // A touchpad sends scrolls and pinches, and the server numbers its touches too.
    send(begin, (TOUCHPAD, 1, 10), (5, 5));
    send(begin, (TOUCHSCREEN, 1, 1000), (10, 20));
    send(update, (TOUCHPAD, 1, 1010), (6, 6));
    send(update, (TOUCHSCREEN, 1, 1016), (12, 26));
    send(end, (TOUCHSCREEN, 1, 1032), (14, 30));
    send(end, (TOUCHPAD, 1, 1040), (7, 7));

    let input = window.input.borrow();
    let touches: Vec<_> = input
        .iter()
        .filter_map(PlatformInput::touch_event)
        .collect();
    let scale_factor = window.window.scale_factor();
    let seen = touches.iter().map(|touch| {
        let at = touch.position.map(|value| f32::from(value) * scale_factor);
        (
            touch.phase,
            at,
            touch.timestamp.unwrap() - touches[0].timestamp.unwrap(),
        )
    });
    assert_eq!(
        seen.collect::<Vec<_>>(),
        [
            (
                TouchPhase::Started,
                point(10., 20.),
                Duration::from_millis(0)
            ),
            (
                TouchPhase::Moved,
                point(12., 26.),
                Duration::from_millis(16)
            ),
            (
                TouchPhase::Ended,
                point(14., 30.),
                Duration::from_millis(32)
            ),
        ]
    );
    assert!(touches.iter().all(|touch| touch.id == touches[0].id));
}

#[test]
#[ignore = "requires a private display and input devices"]
fn isolated_display_a_window_behind_a_dialog_gets_no_new_fingers_but_the_last_of_the_old() {
    const TOUCHSCREEN: xinput::DeviceId = 90;
    let mut display = Display::connect();
    let window = display.open_window(1);
    let client = display.client.0.0.clone();
    client.borrow_mut().touch_devices.insert(TOUCHSCREEN, true);
    xdotool(&["windowfocus", &window.id.to_string()]);
    display.wait_until("the window has the focus", || {
        client.borrow().keyboard_focused_window == Some(window.id)
    });
    let send = |display: &Display, kind: fn(_) -> Event, finger, at| {
        let event = touch_event(kind, window.id, (TOUCHSCREEN, finger, 1000), at);
        display.client.handle_event(event);
    };
    send(&display, Event::XinputTouchBegin, 1, (1, 2));

    // A dialog of the app takes the keyboard, and blocks the window.
    let _dialog = display.open_window_of_kind(2, WindowKind::Dialog);
    send(&display, Event::XinputTouchUpdate, 1, (3, 4));
    send(&display, Event::XinputTouchBegin, 2, (5, 6));
    send(&display, Event::XinputTouchEnd, 2, (5, 6));
    send(&display, Event::XinputTouchEnd, 1, (3, 4));

    let input = window.input.borrow();
    let touches = input.iter().filter_map(PlatformInput::touch_event);
    let phases: Vec<_> = touches.map(|touch| touch.phase).collect();
    assert_eq!(phases, [TouchPhase::Started, TouchPhase::Ended]);
}

// A device that is plugged in or out can change what its touches mean.
#[test]
#[ignore = "requires a private display and input devices"]
fn isolated_display_asks_again_which_devices_are_touchscreens_when_devices_come_and_go() {
    let display = Display::connect();
    let client = display.client.0.0.clone();
    client.borrow_mut().touch_devices.insert(90, true);
    display
        .client
        .handle_event(Event::XinputHierarchy(Default::default()));
    assert!(client.borrow().touch_devices.is_empty());
}

#[test]
#[ignore = "requires a private display and input devices"]
fn isolated_display_a_tap_ends_a_composition_and_a_pan_leaves_it() {
    const TOUCHSCREEN: xinput::DeviceId = 90;
    let mut display = Display::connect();
    let window = display.open_window(1);
    let state = display.client.0.0.clone();
    state.borrow_mut().touch_devices.insert(TOUCHSCREEN, true);
    state.borrow_mut().keyboard_focused_window = Some(window.id);
    state.borrow_mut().pre_edit_text = Some("´".to_owned());
    let send = |kind: fn(xinput::TouchBeginEvent) -> Event, time, at| {
        let event = touch_event(kind, window.id, (TOUCHSCREEN, 1, time), at);
        display.client.handle_event(event);
    };
    let (begin, update, end) = (
        Event::XinputTouchBegin as fn(_) -> _,
        Event::XinputTouchUpdate as fn(_) -> _,
        Event::XinputTouchEnd as fn(_) -> _,
    );

    // A finger that scrolls leaves the accent waiting for its letter, even if it comes back.
    send(begin, 10, (10, 20));
    send(update, 26, (10, 90));
    send(update, 42, (10, 20));
    send(end, 58, (10, 20));
    assert_eq!(state.borrow().pre_edit_text.as_deref(), Some("´"));

    // A tap puts it in the text, as a click does.
    send(begin, 100, (10, 20));
    send(end, 116, (12, 23));
    assert_eq!(state.borrow().pre_edit_text, None);
}
