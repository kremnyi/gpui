gpui_platform_linux: `read_from_clipboard` and `read_from_primary` on Wayland return
an item that was written earlier in the same event, instead of the previous one.
