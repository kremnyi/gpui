gpui: Keep the app running when its last window closes while a window requested with `App::open_window` is still opening. The app quits if that window fails to open or its task is dropped.
