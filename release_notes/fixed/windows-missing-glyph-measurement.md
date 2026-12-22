gpui_platform_windows: Fix `TextSystem::advance`, `ch_advance` and `typographic_bounds`
returning the missing-glyph box for a character the font lacks, instead of an error.
