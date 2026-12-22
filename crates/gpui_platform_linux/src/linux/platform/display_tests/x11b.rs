use super::super::{LinuxPlatform, display_mode_tests::run_app};
use gpui::{
    AsyncApp, Bounds, Window, WindowBounds, WindowHandle, WindowOptions, WindowingModes, div,
    point, prelude::*, px, size,
};
use raw_window_handle::{HasWindowHandle, RawWindowHandle};
use std::{process::Command, rc::Rc, time::Duration};
use x11rb::protocol::xproto::ConnectionExt as _;

struct Empty;
impl Render for Empty {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div().size_full()
    }
}

async fn open(cx: &mut AsyncApp, options: WindowOptions) -> WindowHandle<Empty> {
    cx.open_window(options, |_, cx| cx.new(|_| Empty))
        .await
        .unwrap()
}

async fn wait(cx: &mut AsyncApp) {
    cx.background_executor()
        .timer(Duration::from_millis(700))
        .await;
}

fn report(handle: WindowHandle<Empty>, label: &str, cx: &mut AsyncApp) {
    handle
        .update(cx, |_, window, _| {
            let RawWindowHandle::Xcb(raw) =
                HasWindowHandle::window_handle(window).unwrap().as_raw()
            else {
                panic!("not xcb");
            };
            let (connection, _) = x11rb::connect(None).unwrap();
            let map = connection
                .get_window_attributes(raw.window.get())
                .unwrap()
                .reply()
                .unwrap()
                .map_state;
            println!(
                "CHECK {label}: bounds={:?} window_bounds={:?} active={} maximized={} fullscreen={} map={:?}",
                window.bounds(),
                window.window_bounds(),
                window.is_window_active(),
                window.is_maximized(),
                window.is_fullscreen(),
                map,
            );
        })
        .unwrap();
}

#[test]
#[ignore = "temporary"]
fn x11b_checks() {
    run_app(Rc::new(LinuxPlatform::new(WindowingModes::all())), |cx| {
        Box::pin(async move {
            let rect = Bounds::new(point(px(60.), px(50.)), size(px(400.), px(300.)));
            let options = || WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(rect)),
                ..Default::default()
            };
            let first = open(cx, options()).await;
            wait(cx).await;
            report(first, "opened", cx);
            first.update(cx, |_, w, _| w.zoom_window()).unwrap();
            wait(cx).await;
            report(first, "after maximize", cx);
            first.update(cx, |_, w, _| w.zoom_window()).unwrap();
            wait(cx).await;
            report(first, "after unmaximize", cx);
            first.update(cx, |_, w, _| w.toggle_fullscreen()).unwrap();
            wait(cx).await;
            report(first, "after fullscreen", cx);
            first.update(cx, |_, w, _| w.toggle_fullscreen()).unwrap();
            wait(cx).await;
            report(first, "after leaving fullscreen", cx);

            let max = open(
                cx,
                WindowOptions {
                    window_bounds: Some(WindowBounds::Maximized(rect)),
                    ..Default::default()
                },
            )
            .await;
            wait(cx).await;
            report(max, "opened maximized", cx);
            max.update(cx, |_, w, _| w.remove_window()).unwrap();
            first.update(cx, |_, w, _| w.activate_window()).unwrap();
            wait(cx).await;

            let unfocused = open(
                cx,
                WindowOptions {
                    focus: false,
                    ..options()
                },
            )
            .await;
            wait(cx).await;
            report(first, "first, after opening focus=false", cx);
            report(unfocused, "focus=false", cx);
            unfocused.update(cx, |_, w, _| w.activate_window()).unwrap();
            wait(cx).await;
            report(unfocused, "focus=false after activate", cx);

            let hidden = open(
                cx,
                WindowOptions {
                    show: false,
                    ..options()
                },
            )
            .await;
            wait(cx).await;
            report(hidden, "show=false", cx);
            hidden.update(cx, |_, w, _| w.activate_window()).unwrap();
            wait(cx).await;
            report(hidden, "show=false after activate", cx);
        })
    });
}

#[test]
#[allow(clippy::disallowed_methods)]
fn x11b_driver() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");
    let script = r#"
set -x
sudo apt-get update -qq >/dev/null
sudo apt-get install -y -qq xvfb xauth openbox xdotool xclip x11-xkb-utils x11-utils >/dev/null
export LIBGL_ALWAYS_SOFTWARE=1 XDG_RUNTIME_DIR=$(mktemp -d)
checks() {
    timeout 900 cargo test --locked -p gpui_platform_linux --no-default-features --features x11 --lib x11b_checks -- --ignored --nocapture 2>&1 | grep -E "CHECK|panicked|test result|^error"
}
Xvfb :77 -screen 0 1024x768x24 -nolisten tcp -noreset &
sleep 2
export DISPLAY=:77
openbox --sm-disable &
sleep 3
echo "=== WITH FIX"; checks
base=$(git rev-parse HEAD~1)
git checkout -q $base -- crates/gpui_platform_linux/src/linux/x11
echo "=== WITHOUT FIX"; checks
git checkout -q HEAD -- crates/gpui_platform_linux/src/linux/x11
pkill openbox; pkill Xvfb
unset DISPLAY
echo "=== UPSTREAM WINDOW TESTS"
timeout 1200 bash .github/scripts/linux-window-tests.sh x11 2>&1 | grep -E "test result|panicked|FAIL|failed|^error|Running|timed out" 
echo "window tests exit ${PIPESTATUS[0]}"
"#;
    let output = Command::new("bash")
        .arg("-c")
        .arg(format!("exec 2>&1\n{script}"))
        .current_dir(root)
        .output()
        .unwrap();
    panic!("OUTPUT\n{}", String::from_utf8_lossy(&output.stdout));
}
