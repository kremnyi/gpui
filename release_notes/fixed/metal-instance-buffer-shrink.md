gpui_renderer_metal: Release large instance buffers after 64 frames that need
at most a quarter of them. One complex frame used to keep up to 256 MiB per
frame in flight until the app quit.
