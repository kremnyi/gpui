use gpui::{Modifiers, Pixels, ScrollDelta, Size, TouchId, point, px};
use gpui_util::collections::FxHashMap;
use unicode_script::{Script, UnicodeScript};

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

/// The scroll delta of a wheel event with this DOM `deltaMode` in a window of `page` size.
/// The DOM and GPUI scroll in opposite directions.
pub(crate) fn wheel_delta(delta_mode: u32, x: f64, y: f64, page: Size<Pixels>) -> ScrollDelta {
    let (x, y) = (-x as f32, -y as f32);
    match delta_mode {
        1 => ScrollDelta::Lines(point(x, y)),
        // One screen at a time, a mouse setting on Windows.
        2 => ScrollDelta::Pixels(point(page.width * x, page.height * y)),
        _ => ScrollDelta::Pixels(point(px(x), px(y))),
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
    let mut characters = key.chars();
    let character = characters.next()?;
    let types_text =
        characters.next().is_none() && (character.is_ascii() || key_code != INPUT_METHOD_KEY_CODE);
    types_text.then(|| key.to_string())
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
        "control" | "alt" | "altgraph" | "shift" | "platform" | "capslock" | "compose" | "process"
    )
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
    fn a_page_of_wheel_scrolling_is_the_window_size() {
        let page = gpui::size(px(800.), px(600.));
        let pixels = |delta_mode| wheel_delta(delta_mode, 0., 1., page).pixel_delta(px(20.));
        assert_eq!(pixels(0), point(px(0.), px(-1.)));
        assert_eq!(pixels(1), point(px(0.), px(-20.)));
        assert_eq!(pixels(2), point(px(0.), px(-600.)));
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
        for key in ["Control", "Alt", "Shift", "CapsLock", "AltGraph"] {
            assert!(is_modifier_only_key(&key.to_lowercase()), "{key}");
        }
        for key in ["a", "enter", "@"] {
            assert!(!is_modifier_only_key(key), "{key}");
        }
    }
}
