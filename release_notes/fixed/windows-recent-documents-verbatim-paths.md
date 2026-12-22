gpui_platform_windows: `App::add_recent_document` accepts paths that start with `\\?\`, as `canonicalize` returns them. Windows ignored them without an error.
