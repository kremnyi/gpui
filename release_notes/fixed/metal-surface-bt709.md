gpui_renderer_metal: `surface()` converts BT.709 video, such as most HD video,
with its own color matrix. It was drawn with the BT.601 one, which shifted
reds and greens.
