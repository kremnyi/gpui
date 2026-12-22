gpui_renderer_wgpu: Return an error from `paint_custom` for bounds larger than
the viewport limit instead of failing every frame that draws them.
