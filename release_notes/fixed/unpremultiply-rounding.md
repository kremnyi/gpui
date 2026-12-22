gpui: Round color channels of translucent SVG, emoji and offscreen render pixels
instead of truncating them, which could turn white into 254.
