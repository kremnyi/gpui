use gpui::{
    CursorStyle, Modifiers, MouseButton, NavigationDirection, Pixels, Point, ScrollDelta, Size,
    TouchId, point, px,
};
use gpui_util::collections::FxHashMap;
use unicode_script::{Script, UnicodeScript};
use unicode_segmentation::UnicodeSegmentation;

#[derive(Default)]
pub(crate) struct TouchIds {
    next: u64,
    active: FxHashMap<i32, TouchId>,
}

impl TouchIds {
    pub(crate) fn start(&mut self, pointer_id: i32) -> Option<TouchId> {
        let next = self.next.checked_add(1)?;
        let touch_id = TouchId(self.next);
        self.next = next;
        self.active.insert(pointer_id, touch_id);
        Some(touch_id)
    }

    pub(crate) fn active(&self, pointer_id: i32) -> Option<TouchId> {
        self.active.get(&pointer_id).copied()
    }

    pub(crate) fn end(&mut self, pointer_id: i32) -> Option<TouchId> {
        self.active.remove(&pointer_id)
    }
}

/// `keyCode` of a key press that an input method is handling.
const INPUT_METHOD_KEY_CODE: u32 = 229;

/// Whether an input method has taken a key press, so that GPUI must not act on it too.
///
/// `isComposing` cannot tell: it is still false for the key that starts a composition, and
/// Safari clears it before the key that commits one.
pub(crate) fn input_method_handles_key(key_code: u32) -> bool {
    key_code == INPUT_METHOD_KEY_CODE
}

/// The text that a key with this DOM `key` value types. Named keys such as `Enter` are
/// longer than one character. A non-ASCII character that an input method is composing
/// with is left to the composition events.
pub(crate) fn key_char_from_dom_key(key: &str, key_code: u32) -> Option<String> {
    if key.is_ascii() {
        return (key.len() == 1).then(|| key.to_string());
    }
    (key_code != INPUT_METHOD_KEY_CODE && key.graphemes(true).next() == Some(key))
        .then(|| key.to_string())
}

/// Drops Shift from symbol keystrokes, as GPUI's Linux platform does.
pub(crate) fn keystroke_modifiers(key: &str, mut modifiers: Modifiers) -> Modifiers {
    // Browsers report the shifted character as the key (Shift+1 arrives as `!`),
    // so keeping Shift would produce `shift-!`, which never matches a `!`
    // binding. Shift stays on letters, where it distinguishes case, and on named
    // keys such as `tab` and `enter`.
    if modifiers.shift && key.chars().count() == 1 && key.to_lowercase() == key.to_uppercase() {
        modifiers.shift = false;
    }
    modifiers
}

/// Names a key by its US layout character when the active layout types another script, as
/// GPUI's other platforms do. Without this, `ctrl-c` arrives as `ctrl-с` on a Russian layout.
///
/// Latin letters such as `ö` keep their own name.
pub(crate) fn latin_key(key: String, code: &str, shift: bool) -> String {
    let mut characters = key.chars();
    let (Some(character), None) = (characters.next(), characters.next()) else {
        return key;
    };
    if !character.is_alphabetic()
        || matches!(
            character.script(),
            Script::Latin | Script::Common | Script::Inherited
        )
    {
        return key;
    }
    if let Some(letter) = code.strip_prefix("Key") {
        return letter.to_lowercase();
    }
    match (code, shift) {
        ("BracketLeft", false) => "[",
        ("BracketLeft", true) => "{",
        ("BracketRight", false) => "]",
        ("BracketRight", true) => "}",
        ("Semicolon", false) => ";",
        ("Semicolon", true) => ":",
        ("Quote", false) => "'",
        ("Quote", true) => "\"",
        ("Backquote", false) => "`",
        ("Backquote", true) => "~",
        ("Backslash", false) => "\\",
        ("Backslash", true) => "|",
        ("Comma", false) => ",",
        ("Comma", true) => "<",
        ("Period", false) => ".",
        ("Period", true) => ">",
        ("Slash", false) => "/",
        ("Slash", true) => "?",
        _ => return key,
    }
    .to_string()
}

/// Whether the key name of a keyboard event is not a keystroke by itself.
pub(crate) fn is_modifier_only_key(key: &str) -> bool {
    matches!(
        key,
        "control"
            | "alt"
            | "altgraph"
            | "fn"
            | "fnlock"
            | "numlock"
            | "scrolllock"
            | "shift"
            | "platform"
            | "capslock"
            | "compose"
            | "process"
    )
}

/// The CSS `cursor` value for a GPUI cursor style.
pub(crate) fn css_cursor(style: CursorStyle) -> &'static str {
    match style {
        CursorStyle::Arrow => "default",
        CursorStyle::IBeam => "text",
        CursorStyle::Crosshair => "crosshair",
        CursorStyle::ClosedHand => "grabbing",
        CursorStyle::OpenHand => "grab",
        CursorStyle::PointingHand => "pointer",
        CursorStyle::ResizeLeft | CursorStyle::ResizeRight | CursorStyle::ResizeLeftRight => {
            "ew-resize"
        }
        CursorStyle::ResizeUp | CursorStyle::ResizeDown | CursorStyle::ResizeUpDown => "ns-resize",
        CursorStyle::ResizeUpLeftDownRight => "nwse-resize",
        CursorStyle::ResizeUpRightDownLeft => "nesw-resize",
        CursorStyle::ResizeColumn => "col-resize",
        CursorStyle::ResizeRow => "row-resize",
        CursorStyle::IBeamCursorForVerticalLayout => "vertical-text",
        CursorStyle::OperationNotAllowed => "not-allowed",
        CursorStyle::DragLink => "alias",
        CursorStyle::DragCopy => "copy",
        CursorStyle::ContextualMenu => "context-menu",
    }
}

/// The scroll delta of a wheel event with this DOM `deltaMode` in a window of `page` size.
/// The DOM and GPUI scroll in opposite directions.
pub(crate) fn wheel_delta(
    delta_mode: u32,
    x: f64,
    y: f64,
    sideways: bool,
    page: Size<Pixels>,
) -> ScrollDelta {
    let (x, y) = if sideways && x == 0. { (y, x) } else { (x, y) };
    let (x, y) = (-x as f32, -y as f32);
    match delta_mode {
        1 => ScrollDelta::Lines(point(x, y)),
        // One screen at a time, a mouse setting on Windows.
        2 => ScrollDelta::Pixels(point(page.width * x, page.height * y)),
        _ => ScrollDelta::Pixels(point(px(x), px(y))),
    }
}

pub(crate) struct ClickState {
    last_button: MouseButton,
    last_position: Point<Pixels>,
    last_time: f64,
    pub(crate) current_count: usize,
}

impl Default for ClickState {
    fn default() -> Self {
        Self {
            last_button: MouseButton::Left,
            last_position: Point::default(),
            last_time: 0.0,
            current_count: 0,
        }
    }
}

impl ClickState {
    pub(crate) fn register_click(
        &mut self,
        button: MouseButton,
        position: Point<Pixels>,
        time: f64,
    ) -> usize {
        let distance = ((f32::from(position.x) - f32::from(self.last_position.x)).powi(2)
            + (f32::from(position.y) - f32::from(self.last_position.y)).powi(2))
        .sqrt();

        if button == self.last_button && (time - self.last_time) < 400.0 && distance < 5.0 {
            self.current_count += 1;
        } else {
            self.current_count = 1;
        }

        self.last_button = button;
        self.last_position = position;
        self.last_time = time;
        self.current_count
    }
}

pub(crate) fn dom_mouse_button_to_gpui(button: i16) -> MouseButton {
    match button {
        0 => MouseButton::Left,
        1 => MouseButton::Middle,
        2 => MouseButton::Right,
        3 => MouseButton::Navigate(NavigationDirection::Back),
        4 => MouseButton::Navigate(NavigationDirection::Forward),
        _ => MouseButton::Left,
    }
}

/// The button that a `pointermove` pressed or released, and the button held after it.
///
/// Browsers send `pointerdown` for the first button of a chord and `pointerup` for the
/// last one only. The other changes arrive as `pointermove` with a `button`.
pub(crate) fn chorded_button_change(
    button: i16,
    buttons: u16,
    held: Option<MouseButton>,
) -> Option<(MouseButton, bool, Option<MouseButton>)> {
    // `button` indices and the bits of `buttons` order middle and right differently.
    const BUTTONS: [(i16, u16); 5] = [(0, 1), (2, 2), (1, 4), (3, 8), (4, 16)];
    let (_, bit) = BUTTONS.into_iter().find(|(index, _)| *index == button)?;
    let is_down = |bit: u16| buttons & bit != 0;
    let held = BUTTONS
        .into_iter()
        .filter(|(_, bit)| is_down(*bit))
        .map(|(index, _)| dom_mouse_button_to_gpui(index))
        .fold(None, |first, button| {
            if held == Some(button) {
                held
            } else {
                first.or(Some(button))
            }
        });
    Some((dom_mouse_button_to_gpui(button), is_down(bit), held))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn browser_pointer_id_reuse_gets_a_new_touch_id() {
        let mut touch_ids = TouchIds::default();
        let first = touch_ids.start(7).expect("first touch id");
        let concurrent = touch_ids.start(8).expect("concurrent touch id");

        assert_ne!(first, concurrent);
        assert_eq!(touch_ids.active(7), Some(first));
        assert_eq!(touch_ids.end(7), Some(first));
        assert_eq!(touch_ids.active(7), None);

        let reused = touch_ids.start(7).expect("reused pointer touch id");
        assert_ne!(reused, first);
        assert_ne!(reused, concurrent);
    }

    #[test]
    fn non_ascii_keys_type_their_character() {
        let key_chars = [
            ("a", 65),
            ("é", 50),
            ("ф", 65),
            ("€", 69),
            // An input method is composing with this one.
            ("ㅎ", 229),
            ("Enter", 13),
        ]
        .map(|(key, key_code)| key_char_from_dom_key(key, key_code));

        assert_eq!(
            key_chars.each_ref().map(Option::as_deref),
            [Some("a"), Some("é"), Some("ф"), Some("€"), None, None]
        );
    }

    #[test]
    fn combining_keys_preserve_the_whole_character() {
        let key = "ḍ̇";
        assert_eq!(key_char_from_dom_key(key, 68).as_deref(), Some(key));
        assert_eq!(key_char_from_dom_key(key, 229), None);
        assert_eq!(key_char_from_dom_key("Dead", 0), None);
    }

    #[test]
    fn keys_of_an_input_method_are_left_to_it() {
        // macOS browsers name the key, such as `n` or `Enter`, but report this code.
        assert!(input_method_handles_key(229));
        for key_code in [8, 13, 27, 78] {
            assert!(!input_method_handles_key(key_code), "{key_code}");
        }
    }

    #[test]
    fn shift_is_dropped_only_from_symbol_keys() {
        let shift = Modifiers::shift();
        assert_eq!(keystroke_modifiers("!", shift), Modifiers::none());
        assert_eq!(keystroke_modifiers("?", shift), Modifiers::none());
        assert_eq!(keystroke_modifiers("a", shift), shift);
        assert_eq!(keystroke_modifiers("tab", shift), shift);
        let control_shift = Modifiers::control_shift();
        assert_eq!(
            keystroke_modifiers("!", control_shift),
            Modifiers::control()
        );
    }

    #[test]
    fn keys_of_other_scripts_are_named_by_the_us_layout() {
        for (key, code, shift, expected) in [
            ("с", "KeyC", false, "c"),
            ("ψ", "KeyC", false, "c"),
            ("ㅎ", "KeyG", false, "g"),
            ("б", "Comma", false, ","),
            ("б", "Comma", true, "<"),
            ("ö", "Semicolon", false, "ö"),
            ("a", "KeyQ", false, "a"),
            ("enter", "Enter", false, "enter"),
        ] {
            assert_eq!(latin_key(key.to_string(), code, shift), expected, "{key}");
        }
    }

    #[test]
    fn modifier_keys_are_not_keystrokes() {
        // DOM key names, lowercased as `dom_key_to_gpui_key` does.
        for key in [
            "Control",
            "Alt",
            "Shift",
            "CapsLock",
            "AltGraph",
            "Fn",
            "FnLock",
            "NumLock",
            "ScrollLock",
        ] {
            assert!(is_modifier_only_key(&key.to_lowercase()), "{key}");
        }
        for key in ["a", "enter", "@"] {
            assert!(!is_modifier_only_key(key), "{key}");
        }
    }

    #[test]
    fn diagonal_resize_cursors_follow_their_direction() {
        assert_eq!(
            css_cursor(CursorStyle::ResizeUpLeftDownRight),
            "nwse-resize"
        );
        assert_eq!(
            css_cursor(CursorStyle::ResizeUpRightDownLeft),
            "nesw-resize"
        );
    }

    #[test]
    fn a_click_with_another_button_starts_a_new_sequence() {
        let mut clicks = ClickState::default();
        let position = Point::default();
        let counts = [MouseButton::Right, MouseButton::Left, MouseButton::Left]
            .map(|button| clicks.register_click(button, position, 1_000.));
        assert_eq!(counts, [1, 1, 2]);
    }

    #[test]
    fn shift_turns_the_wheel_sideways() {
        let pixels =
            |x, y, shift| wheel_delta(0, x, y, shift, Size::default()).pixel_delta(px(20.));
        assert_eq!(pixels(0., 3., true), point(px(-3.), px(0.)));
        assert_eq!(pixels(0., 3., false), point(px(0.), px(-3.)));
        assert_eq!(pixels(1., 3., true), point(px(-1.), px(-3.)));
    }

    #[test]
    fn a_page_of_wheel_scrolling_is_the_window_size() {
        let page = gpui::size(px(800.), px(600.));
        let pixels = |mode| wheel_delta(mode, 0., 1., false, page).pixel_delta(px(20.));
        assert_eq!(pixels(0), point(px(0.), px(-1.)));
        assert_eq!(pixels(1), point(px(0.), px(-20.)));
        assert_eq!(pixels(2), point(px(0.), px(-600.)));
    }

    #[test]
    fn chorded_buttons_are_pressed_and_released() {
        let (left, right) = (MouseButton::Left, MouseButton::Right);
        assert_eq!(chorded_button_change(-1, 1, Some(left)), None);
        assert_eq!(
            chorded_button_change(2, 3, Some(left)),
            Some((right, true, Some(left)))
        );
        assert_eq!(
            chorded_button_change(0, 2, Some(left)),
            Some((left, false, Some(right)))
        );
    }
}
