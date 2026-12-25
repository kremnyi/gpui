gpui: Custom implementations of `PlatformWindow::on_hit_test_window_control`
must now pass the point being tested in logical window coordinates to the
callback. A touchscreen can target a title-bar control without moving the mouse.
