gpui_platform_linux: Follow a change of the display's scale at once on Wayland compositors that
only report the scale of outputs. The window kept the old scale until it moved to another display.
