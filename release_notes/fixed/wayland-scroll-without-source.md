gpui_platform_linux: Handle Wayland scroll events that do not name their source,
such as those from some virtual pointers. They were ignored at startup and after
the mouse wheel was used.
