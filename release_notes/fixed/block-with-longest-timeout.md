gpui: Fix a panic in `block_with_timeout` when the timeout is too long to add to the
current time, such as `Duration::MAX`.
