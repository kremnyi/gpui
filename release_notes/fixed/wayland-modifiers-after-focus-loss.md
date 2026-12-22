gpui_platform_linux: Stop treating modifier keys as held on Wayland after a window
loses the keyboard focus. After Alt-Tab, a scroll or click in the inactive window
was reported with Alt held.
