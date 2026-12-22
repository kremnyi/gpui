gpui_renderer_metal, gpui_renderer_d3d11: Oklab gradients convert their colors
with the sRGB transfer function, as on Linux and in CSS. Dark gradients were
too bright in the middle.
