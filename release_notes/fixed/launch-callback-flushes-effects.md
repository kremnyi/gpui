gpui: Flush effects after the launch callback of `Application::run` and `Application::run_embedded`. Observers and deferred callbacks queued in it no longer wait for an unrelated update.
