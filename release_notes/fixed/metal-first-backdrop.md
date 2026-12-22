gpui_renderer_metal: Blur the first backdrop shown in a macOS window right
away. It stayed empty until the next redraw when its drawable was acquired in
advance.
