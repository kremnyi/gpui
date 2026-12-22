//! Only run by linux-window-tests.sh on a private Xvfb or Sway display.
use super::{LinuxPlatform, display_mode_tests::run_app};
use async_process::Command;
use futures::{
    FutureExt, StreamExt,
    channel::{mpsc, oneshot},
};
use gpui::{
    AsyncApp, ClipboardItem, FocusHandle, Image, ImageFormat, MouseButton, Pixels, Point,
    ScrollDelta, ScrollSource, Window, WindowHandle, WindowOptions, WindowVisibility,
    WindowingModes, div, point, prelude::*, px,
};
use raw_window_handle::{HasWindowHandle, RawWindowHandle};
use std::{cell::Cell, rc::Rc, time::Duration};

mod compose;
#[cfg(feature = "x11")]
mod file_drop;

#[test]
#[ignore = "requires a private display and input devices"]
fn isolated_display_input_and_clipboard() {
    run_app(Rc::new(LinuxPlatform::new(WindowingModes::all())), |cx| {
        Box::pin(async move {
            let timeout = cx.background_executor().timer(Duration::from_secs(30));
            futures::select! {
                _ = exercise_display(cx).fuse() => {},
                _ = timeout.fuse() => panic!("timed out waiting for display events"),
            }
        })
    });
}

async fn exercise_display(cx: &mut AsyncApp) {
    // Neither --ignored nor the window manager opt-in authorizes global input.
    let compositor = cx.update(|cx| cx.compositor_name());
    let display = match compositor {
        "X11" => "DISPLAY",
        "Wayland" => "WAYLAND_DISPLAY",
        other => panic!("unexpected compositor {other}"),
    };
    assert_eq!(std::env::var("GPUI_TEST_COMPOSITOR").unwrap(), compositor);
    assert_eq!(
        std::env::var("GPUI_TEST_ISOLATED_DISPLAY").unwrap(),
        std::env::var(display).unwrap()
    );

    let (events, mut received) = mpsc::unbounded();
    let handle = open_window(cx, point(px(40.), px(40.)), move |focus| Probe {
        focus,
        events,
        copy: None,
    })
    .await;
    let image = Image::from_bytes(ImageFormat::PNG, PNG.to_vec());
    let mixed = ClipboardItem {
        entries: vec![image.clone().into(), TEXT.to_owned().into()],
    };
    let text_target = ("UTF8_STRING", TEXT.as_bytes());
    let image_target = ("image/png", PNG);
    for (item, targets) in [
        (ClipboardItem::new_string(TEXT.into()), &[text_target][..]),
        (ClipboardItem::new_image(&image), &[image_target][..]),
        (mixed, &[image_target, text_target][..]),
    ] {
        handle
            .update(cx, |probe, _, _| probe.copy = Some(item))
            .unwrap();
        press_keys(handle, &["F8"], cx).await;
        assert_eq!(received.next().await, Some(Event::Down("f8".into(), false)));
        assert_eq!(received.next().await, Some(Event::Up("f8".into())));
        for &(target, expected) in targets {
            assert_eq!(paste(compositor, target).await, expected);
        }
    }
    if compositor == "X11" {
        // TARGETS lists both names whenever it lists UTF8_STRING.
        for target in ["text/plain;charset=utf-8", "text/plain;charset=UTF-8"] {
            assert_eq!(paste(compositor, target).await, TEXT.as_bytes());
        }
        #[cfg(feature = "x11")]
        check_oversized_paste(cx).await;
        check_selection(cx);
        #[cfg(feature = "x11")]
        check_input_region(handle, cx);
        #[cfg(feature = "x11")]
        check_held_key(handle, &mut received, cx).await;
        #[cfg(feature = "x11")]
        check_incremental_paste(cx).await;
        check_pointer(handle, &mut received, cx).await;
        check_minimize_without_unmapping(cx).await;
        #[cfg(feature = "x11")]
        file_drop::check(cx).await;
    }
    handle
        .update(cx, |_, window, _| window.remove_window())
        .unwrap();
    compose::check(cx).await;
}

#[cfg(feature = "x11")]
fn check_input_region(handle: WindowHandle<Probe>, cx: &mut AsyncApp) {
    use x11rb::protocol::shape;

    let (connection, _) = x11rb::connect(None).unwrap();
    let id = x11_window(handle, cx).parse().unwrap();
    let input = || {
        shape::get_rectangles(&connection, id, shape::SK::INPUT)
            .unwrap()
            .reply()
            .unwrap()
            .rectangles
            .into_iter()
            .map(|r| (r.x, r.y, r.width, r.height))
            .collect::<Vec<_>>()
    };
    let original = input();
    handle
        .update(cx, |_, window, _| {
            let rect = gpui::Bounds::new(point(px(12.), px(8.)), gpui::size(px(80.), px(40.)));
            window.set_input_region(Some(&[rect]));
            let device = rect.to_device_pixels(window.scale_factor());
            assert_eq!(
                input(),
                [(
                    device.origin.x.0 as i16,
                    device.origin.y.0 as i16,
                    device.size.width.0 as u16,
                    device.size.height.0 as u16,
                )]
            );
            window.set_input_region(Some(&[]));
            assert!(input().is_empty());
            window.set_input_region(None);
            assert_eq!(input(), original);
        })
        .unwrap();
}

#[cfg(feature = "x11")]
async fn check_held_key(
    handle: WindowHandle<Probe>,
    events: &mut mpsc::UnboundedReceiver<Event>,
    cx: &mut AsyncApp,
) {
    use x11rb::protocol::xproto::{
        ConnectionExt as _, EventMask, InputFocus, KEY_PRESS_EVENT, KEY_RELEASE_EVENT,
        KeyPressEvent,
    };

    let id = x11_window(handle, cx);
    let xdotool = async |args: &[&str]| {
        let status = Command::new("xdotool").args(args).status().await.unwrap();
        assert!(status.success());
    };
    xdotool(&["windowfocus", &id, "keydown", "F8"]).await;
    assert_eq!(events.next().await, Some(Event::Down("f8".into(), false)));
    // The server repeats a key that stays down.
    assert_eq!(events.next().await, Some(Event::Down("f8".into(), true)));

    // Release it while nothing has the focus, so the window misses the release.
    let (connection, _) = x11rb::connect(None).unwrap();
    connection
        .set_input_focus(InputFocus::NONE, x11rb::NONE, x11rb::CURRENT_TIME)
        .unwrap()
        .check()
        .unwrap();
    xdotool(&["keyup", "F8"]).await;

    press_keys(handle, &["F8"], cx).await;
    let mut event = events.next().await;
    // Skip the repeats sent before the focus moved.
    while event == Some(Event::Down("f8".into(), true)) {
        event = events.next().await;
    }
    assert_eq!(event, Some(Event::Down("f8".into(), false)));
    assert_eq!(events.next().await, Some(Event::Up("f8".into())));

    // Queue both releases before yielding to the event loop. On Xvfb's US
    // keymap, 38 is A and 56 is B.
    let window = id.parse().unwrap();
    for (response_type, detail) in [
        (KEY_PRESS_EVENT, 38),
        (KEY_PRESS_EVENT, 56),
        (KEY_RELEASE_EVENT, 56),
        (KEY_RELEASE_EVENT, 38),
        (KEY_PRESS_EVENT, 56),
        (KEY_RELEASE_EVENT, 56),
    ] {
        let key = KeyPressEvent {
            response_type,
            detail,
            event: window,
            ..Default::default()
        };
        connection
            .send_event(false, window, EventMask::NO_EVENT, key)
            .unwrap()
            .check()
            .unwrap();
    }
    assert_eq!(events.next().await, Some(Event::Down("a".into(), false)));
    assert_eq!(events.next().await, Some(Event::Down("b".into(), false)));
    assert_eq!(events.next().await, Some(Event::Up("b".into())));
    assert_eq!(events.next().await, Some(Event::Up("a".into())));
    assert_eq!(events.next().await, Some(Event::Down("b".into(), false)));
    assert_eq!(events.next().await, Some(Event::Up("b".into())));
}

const TEXT: &str = "GPUI\n世界 🦀";
const PNG: &[u8] = include_bytes!("../../../../gpui/examples/image/app-icon.png");

// Ask a second client for the bytes, not GPUI's cached selection.
async fn paste(compositor: &str, target: &str) -> Vec<u8> {
    let output = if compositor == "Wayland" {
        Command::new("wl-paste")
            .args(["--no-newline", "--type", target])
            .output()
            .await
    } else {
        Command::new("xclip")
            .args(["-selection", "clipboard", "-out", "-target", target])
            .output()
            .await
    }
    .unwrap();
    assert!(
        output.status.success(),
        "{target}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
}

#[cfg(feature = "x11")]
async fn check_oversized_paste(cx: &mut AsyncApp) {
    use x11rb::connection::RequestConnection as _;

    let (connection, _) = x11rb::connect(None).unwrap();
    // Too long to be sent to another client in one request.
    let oversized = "a".repeat(connection.maximum_request_bytes());
    cx.update(|cx| cx.write_to_clipboard(ClipboardItem::new_string(oversized)));
    let output = Command::new("xclip")
        .args(["-selection", "clipboard", "-out", "-target", "UTF8_STRING"])
        .kill_on_drop(true)
        .output()
        .await
        .unwrap();
    assert!(!output.status.success());

    cx.update(|cx| cx.write_to_clipboard(ClipboardItem::new_string(TEXT.into())));
    assert_eq!(paste("X11", "UTF8_STRING").await, TEXT.as_bytes());
}

#[derive(Debug, PartialEq)]
enum Event {
    Down(String, bool),
    Up(String),
    Press(Point<i32>),
    Drag(Point<i32>, bool),
    Release(Point<i32>, bool),
    Scroll(Point<i32>, ScrollSource, Point<f32>),
    PreciseScroll,
}

// XInput reports fractional coordinates for xdotool's integer device pixels.
fn device_point(position: Point<Pixels>, scale: f32) -> Point<i32> {
    position.map(|v| (v.as_f32() * scale).round() as i32)
}

struct Probe {
    focus: FocusHandle,
    events: mpsc::UnboundedSender<Event>,
    copy: Option<ClipboardItem>,
}

impl Render for Probe {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .size_full()
            .track_focus(&self.focus)
            .on_key_down(cx.listener(|this, event: &gpui::KeyDownEvent, _, cx| {
                // Wayland needs a selection serial from a real input event.
                if let Some(item) = this.copy.take() {
                    cx.write_to_clipboard(item);
                }
                let _ = this
                    .events
                    .unbounded_send(Event::Down(event.keystroke.key.clone(), event.is_held));
                cx.stop_propagation();
            }))
            .on_key_up(cx.listener(|this, event: &gpui::KeyUpEvent, _, _| {
                let _ = this
                    .events
                    .unbounded_send(Event::Up(event.keystroke.key.clone()));
            }))
            .child(drag_target(self.events.clone()))
            .on_scroll(cx.listener(|this, event: &gpui::ScrollEvent, window, _| {
                let at = device_point(event.position, window.scale_factor());
                let _ = this.events.unbounded_send(match event.delta {
                    ScrollDelta::Lines(lines) => Event::Scroll(at, event.source, lines),
                    ScrollDelta::Pixels(_) => Event::PreciseScroll,
                });
            }))
    }
}

fn drag_target(events: mpsc::UnboundedSender<Event>) -> impl IntoElement {
    gpui::canvas(
        |bounds, window, _| window.insert_hitbox(bounds, gpui::HitboxBehavior::Normal),
        move |bounds, hitbox, window, _| {
            let presses = events.clone();
            window.on_mouse_event(move |event: &gpui::MouseDownEvent, phase, window, _| {
                if phase.bubble() && event.button == MouseButton::Left && hitbox.is_hovered(window)
                {
                    window.capture_pointer(hitbox.id);
                    let at = device_point(event.position, window.scale_factor());
                    let _ = presses.unbounded_send(Event::Press(at));
                }
            });
            let moves = events.clone();
            window.on_mouse_event(move |event: &gpui::MouseMoveEvent, phase, window, _| {
                if phase.bubble()
                    && event.pressed_button == Some(MouseButton::Left)
                    && !bounds.contains(&event.position)
                {
                    let _ = moves.unbounded_send(Event::Drag(
                        device_point(event.position, window.scale_factor()),
                        window.captured_hitbox().is_some(),
                    ));
                }
            });
            window.on_mouse_event(move |event: &gpui::MouseUpEvent, phase, window, _| {
                if phase.bubble() && event.button == MouseButton::Left {
                    let _ = events.unbounded_send(Event::Release(
                        device_point(event.position, window.scale_factor()),
                        window.captured_hitbox().is_some(),
                    ));
                }
            });
        },
    )
    .size(px(96.))
}

async fn open_window<V: Render + 'static>(
    cx: &mut AsyncApp,
    origin: Point<Pixels>,
    build: impl FnOnce(FocusHandle) -> V + 'static,
) -> WindowHandle<V> {
    let (send, ready) = oneshot::channel();
    let options = WindowOptions {
        app_id: Some("gpui-native-test".into()),
        window_bounds: Some(gpui::WindowBounds::Windowed(gpui::Bounds::new(
            origin,
            gpui::size(px(360.), px(240.)),
        ))),
        show: true,
        focus: true,
        ..Default::default()
    };
    let handle = cx
        .open_window(options, move |window, cx| {
            let focus = cx.focus_handle();
            focus.focus(window, cx);
            // Wait until the compositor has received the first buffer.
            window.on_next_frame(move |window, _| {
                window.on_next_frame(move |_, _| {
                    let _ = send.send(());
                });
            });
            cx.new(|_| build(focus))
        })
        .await
        .unwrap();
    ready.await.unwrap();
    handle
}

async fn check_pointer(
    handle: WindowHandle<Probe>,
    events: &mut mpsc::UnboundedReceiver<Event>,
    cx: &mut AsyncApp,
) {
    let scale = handle
        .update(cx, |_, window, _| window.scale_factor())
        .unwrap();
    let position = device_point(point(px(64.), px(80.)), scale);
    let end = device_point(point(px(160.), px(120.)), scale);
    let id = x11_window(handle, cx);
    let status = Command::new("xdotool")
        .args([
            "mousemove",
            "--window",
            &id,
            &position.x.to_string(),
            &position.y.to_string(),
        ])
        .args(["mousedown", "1"])
        .args([
            "mousemove",
            "--window",
            &id,
            &end.x.to_string(),
            &end.y.to_string(),
        ])
        .args(["mouseup", "1"])
        .args(["click", "4", "click", "5", "click", "6", "click", "7"])
        .args(["keydown", "shift", "click", "4", "click", "6", "click", "7"])
        .args(["keyup", "shift"])
        .status()
        .await
        .unwrap();
    assert!(status.success());
    assert_eq!(events.next().await, Some(Event::Press(position)));
    assert_eq!(events.next().await, Some(Event::Drag(end, true)));
    assert_eq!(events.next().await, Some(Event::Release(end, true)));
    assert!(
        handle
            .update(cx, |_, window, _| window.captured_hitbox().is_none())
            .unwrap()
    );
    let lines = super::SCROLL_LINES;
    for delta in [
        point(0., lines),
        point(0., -lines),
        point(lines, 0.),
        point(-lines, 0.),
        // With Shift held.
        point(lines, 0.),
        point(lines, 0.),
        point(-lines, 0.),
    ] {
        assert_eq!(
            events.next().await,
            Some(Event::Scroll(end, ScrollSource::Pointer, delta))
        );
    }
}

struct CountRenders(Rc<Cell<usize>>);

impl Render for CountRenders {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        self.0.set(self.0.get() + 1);
        div().size_full()
    }
}

// Simulate a compositing window manager that keeps minimized windows mapped.
async fn check_minimize_without_unmapping(cx: &mut AsyncApp) {
    use WindowVisibility::{Hidden, Visible};

    let renders = Rc::new(Cell::new(0));
    let handle = open_window(cx, point(px(440.), px(40.)), {
        let renders = renders.clone();
        move |_| CountRenders(renders)
    })
    .await;
    let id = x11_window(handle, cx);
    let (send, mut changes) = mpsc::unbounded();
    let _subscription = handle
        .update(cx, |_, window, _| {
            window.observe_window_visibility(move |state, _, _| {
                let _ = send.unbounded_send(state);
            })
        })
        .unwrap();

    let set_state = async |args: &[&str]| {
        let status = Command::new("xprop")
            .args(["-id", &id, "-f", "_NET_WM_STATE", "32a"])
            .args(args)
            .status()
            .await
            .unwrap();
        assert!(status.success());
    };
    set_state(&["-set", "_NET_WM_STATE", "_NET_WM_STATE_HIDDEN"]).await;
    assert_eq!(changes.next().await, Some(Hidden));

    let (send, next_frame) = oneshot::channel();
    handle
        .update(cx, |_, window, _| {
            window.on_next_frame(move |window, _| {
                let visibility = window.visibility();
                let before = renders.get();
                window.on_next_frame(move |_, _| {
                    let _ = send.send((visibility, before, renders.get()));
                });
            });
        })
        .unwrap();

    // Remapping sends Expose before the window manager clears the hidden state.
    let status = Command::new("xdotool")
        .args(["windowunmap", "--sync", &id, "windowmap", "--sync", &id])
        .status()
        .await
        .unwrap();
    assert!(status.success());

    // Wait for a later MapNotify on the same connection so GPUI processes
    // the Expose while still hidden. Keep the windows apart so neither is
    // obscured.
    let other = open_window(cx, point(px(440.), px(320.)), |_| gpui::EmptyView).await;
    assert!(changes.try_recv().is_err(), "remapping ended minimization");

    set_state(&["-remove", "_NET_WM_STATE"]).await;
    assert_eq!(changes.next().await, Some(Visible));
    let (visibility, before, after) = next_frame.await.unwrap();
    assert_eq!(visibility, Visible, "received a frame while minimized");
    assert!(after > before, "did not repaint after a hidden Expose");
    for window in [gpui::AnyWindowHandle::from(handle), other.into()] {
        window
            .update(cx, |_, window, _| window.remove_window())
            .unwrap();
    }
}

// Offer the clipboard in segments, as an owner does with data too large to send at once.
#[cfg(feature = "x11")]
async fn check_incremental_paste(cx: &mut AsyncApp) {
    use x11rb::{
        connection::Connection as _,
        protocol::{
            Event as XEvent,
            xproto::{
                AtomEnum, ChangeWindowAttributesAux, ConnectionExt as _, CreateWindowAux,
                EventMask, PropMode, Property, SELECTION_NOTIFY_EVENT, SelectionNotifyEvent,
                WindowClass,
            },
        },
        wrapper::ConnectionExt as _,
    };

    let (connection, screen) = x11rb::connect(None).unwrap();
    let window = connection.generate_id().unwrap();
    connection
        .create_window(
            0,
            window,
            connection.setup().roots[screen].root,
            0,
            0,
            1,
            1,
            0,
            WindowClass::INPUT_ONLY,
            0,
            &CreateWindowAux::new(),
        )
        .unwrap();
    let atom = |name: &str| {
        let cookie = connection.intern_atom(false, name.as_bytes()).unwrap();
        cookie.reply().unwrap().atom
    };
    let targets = atom("TARGETS");
    let text = atom("UTF8_STRING");
    let incr = atom("INCR");
    connection
        .set_selection_owner(window, atom("CLIPBOARD"), x11rb::CURRENT_TIME)
        .unwrap()
        .check()
        .unwrap();

    let owner = cx.background_executor().spawn(async move {
        let mut segments = [&b"first "[..], b"second", b""].into_iter();
        let mut transfer = None;
        loop {
            match connection.wait_for_event().unwrap() {
                XEvent::SelectionRequest(request) => {
                    let (requestor, property) = (request.requestor, request.property);
                    if request.target == targets {
                        connection
                            .change_property32(
                                PropMode::REPLACE,
                                requestor,
                                property,
                                AtomEnum::ATOM,
                                &[targets, text],
                            )
                            .unwrap();
                    } else {
                        // The requestor deletes the property to ask for each segment.
                        connection
                            .change_window_attributes(
                                requestor,
                                &ChangeWindowAttributesAux::new()
                                    .event_mask(EventMask::PROPERTY_CHANGE),
                            )
                            .unwrap();
                        connection
                            .change_property32(PropMode::REPLACE, requestor, property, incr, &[0])
                            .unwrap();
                        transfer = Some((requestor, property));
                    }
                    let notify = SelectionNotifyEvent {
                        response_type: SELECTION_NOTIFY_EVENT,
                        sequence: request.sequence,
                        time: request.time,
                        requestor,
                        selection: request.selection,
                        target: request.target,
                        property,
                    };
                    connection
                        .send_event(false, requestor, EventMask::NO_EVENT, notify)
                        .unwrap();
                }
                XEvent::PropertyNotify(event)
                    if event.state == Property::DELETE
                        && transfer == Some((event.window, event.atom)) =>
                {
                    let Some(segment) = segments.next() else {
                        break;
                    };
                    // The pause between segments is the behavior under test.
                    std::thread::sleep(Duration::from_millis(100));
                    // Wait for the server, so that closing cannot discard the last segment.
                    connection
                        .change_property8(
                            PropMode::REPLACE,
                            event.window,
                            event.atom,
                            text,
                            segment,
                        )
                        .unwrap()
                        .check()
                        .unwrap();
                    if segment.is_empty() {
                        break;
                    }
                }
                _ => {}
            }
            connection.flush().unwrap();
        }
    });

    let pasted = cx.update(|cx| cx.read_from_clipboard());
    assert_eq!(
        pasted.and_then(|item| item.text()).as_deref(),
        Some("first second")
    );
    owner.await;
}

fn x11_window<V: gpui::Render + 'static>(handle: WindowHandle<V>, cx: &mut AsyncApp) -> String {
    handle
        .update(cx, |_, window, _| {
            let RawWindowHandle::Xcb(raw) =
                HasWindowHandle::window_handle(window).unwrap().as_raw()
            else {
                panic!("expected an XCB window");
            };
            raw.window.to_string()
        })
        .unwrap()
}

async fn press_keys<V: gpui::Render + 'static>(
    handle: WindowHandle<V>,
    keys: &[&str],
    cx: &mut AsyncApp,
) {
    let status = if cx.update(|cx| cx.compositor_name() == "Wayland") {
        // A headless seat can have no keyboard until wtype creates one. Its
        // stdin command blocks after uploading the keymap. Close the pipe to
        // send keys only once the compositor has focused our window.
        let mut keyboard = Command::new("wtype")
            .arg("-")
            .args(keys.iter().flat_map(|key| ["-k", *key]))
            .stdin(std::process::Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let (send, focused) = futures::channel::oneshot::channel();
        let subscription = handle
            .update(cx, |_, window, cx| {
                if window.is_window_active() {
                    return None;
                }
                let mut send = Some(send);
                Some(cx.observe_window_activation(window, move |_, window, _| {
                    if window.is_window_active()
                        && let Some(send) = send.take()
                    {
                        let _ = send.send(());
                    }
                }))
            })
            .unwrap();
        if let Some(_subscription) = subscription {
            focused.await.unwrap();
        }
        drop(keyboard.stdin.take());
        keyboard.status().await
    } else {
        Command::new("xdotool")
            .args(["windowfocus", &x11_window(handle, cx), "key"])
            .args(keys)
            .status()
            .await
    };
    assert!(status.unwrap().success());
}

fn check_selection(cx: &AsyncApp) {
    cx.update(|cx| {
        let text = "héllo\n世界 🦀";
        for item in [
            ClipboardItem::new_string_with_json_metadata(text.into(), vec![3, 4]),
            // Same text, so a stale metadata hash would still match.
            ClipboardItem::new_string(text.into()),
            ClipboardItem::new_string(String::new()),
            ClipboardItem::new_string("replacement".into()),
        ] {
            cx.write_to_clipboard(item.clone());
            assert_eq!(cx.read_from_clipboard(), Some(item));
        }

        let image = Image::from_bytes(ImageFormat::PNG, PNG.to_vec());
        cx.write_to_clipboard(ClipboardItem::new_string("before".into()));
        cx.write_to_clipboard(ClipboardItem::new_image(&image));
        let result = cx.read_from_clipboard().expect("missing clipboard image");
        let [gpui::ClipboardEntry::Image(actual)] = result.entries() else {
            panic!("expected only an image");
        };
        assert_eq!(actual.format, image.format);
        assert!(actual.bytes().starts_with(image.bytes()));
        let after = ClipboardItem::new_string("after".into());
        cx.write_to_clipboard(after.clone());
        assert_eq!(cx.read_from_clipboard(), Some(after));

        let paths = ["/one file.txt", "/資料/two.txt"];
        let item = ClipboardItem {
            entries: vec![
                gpui::ClipboardEntry::ExternalPaths(gpui::ExternalPaths(
                    paths.iter().map(std::path::PathBuf::from).collect(),
                )),
                paths.join("\n").into(),
            ],
        };
        cx.write_to_clipboard(item.clone());
        assert_eq!(cx.read_from_clipboard(), Some(item));
    });
}

#[cfg(feature = "x11")]
mod x11b;
