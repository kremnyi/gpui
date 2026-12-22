gpui_platform_linux: Close the popups anchored to a Wayland popup before the popup itself.
Closing a menu while its submenu was open ended the connection to the compositor.
