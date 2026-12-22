gpui_platform_linux: Scale the mouse cursor on high-density Wayland outputs when `XCURSOR_SIZE`
is set and the compositor has no cursor-shape protocol. It was drawn too small.
