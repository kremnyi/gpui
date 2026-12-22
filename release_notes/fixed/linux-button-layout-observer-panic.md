gpui: Fix a panic on Linux when a button layout observer calls back into the
windowing system, for example through `App::active_window` or the clipboard.
