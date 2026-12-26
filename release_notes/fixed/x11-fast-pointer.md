gpui_platform_linux: Keep drawing frames on X11 while a mouse with a high
polling rate moves, and handle only the last of the moves that queue up while
the app is busy.
