gpui_platform_linux: Ignore `Window::resize` for maximized and fullscreen Wayland windows, as on
Windows, and restore the size it set when the window leaves these states.
