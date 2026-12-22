gpui_platform_web: Stop handling keys that an input method has taken.
The first letter of a composition was typed twice in macOS browsers, and Enter
to accept a candidate also ran the binding for `enter`.
