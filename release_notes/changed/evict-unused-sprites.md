gpui: Remove glyphs and SVG icons that are no longer shown from the sprite atlas
once 8 MB of new ones were added. Zoomed or animated text and icons left the tiles
of every past size in video memory until the scale factor changed.
