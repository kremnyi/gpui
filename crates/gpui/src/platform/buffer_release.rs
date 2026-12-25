use crate::{ForegroundExecutor, Task};
use std::{cell::Cell, time::Duration};

thread_local! {
    static DELAY: Cell<Duration> = const { Cell::new(Duration::from_secs(30)) };
}

/// Gives the buffers of a hidden window back once nobody has needed them for 30 seconds. Windows
/// are often hidden only briefly, and new buffers cost time.
#[derive(Default)]
pub struct BufferRelease(Option<Task<()>>);

impl BufferRelease {
    /// Runs `release` 30 seconds after the last call, unless the window is `shown` then.
    pub fn keep_while(
        &mut self,
        shown: bool,
        executor: &ForegroundExecutor,
        release: impl Future<Output = ()> + 'static,
    ) {
        self.0 = (!shown).then(|| {
            let delay = executor.background_executor().timer(DELAY.get());
            executor.spawn(async move {
                delay.await;
                release.await;
            })
        });
    }

    /// Whether the window was hidden at the last call, also after its buffers are gone.
    pub fn is_hidden(&self) -> bool {
        self.0.is_some()
    }

    /// Replaces the 30 seconds on this thread.
    #[cfg(any(test, feature = "test-support"))]
    pub fn set_delay(delay: Duration) {
        DELAY.set(delay);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::rc::Rc;

    #[crate::test]
    fn a_hidden_window_keeps_its_buffers_for_30_seconds(cx: &mut crate::TestAppContext) {
        let released = Rc::new(Cell::new(0));
        let mut buffers = BufferRelease::default();
        let mut released_after = |shown, seconds| {
            let count = released.clone();
            buffers.keep_while(shown, cx.foreground_executor(), async move {
                count.set(count.get() + 1);
            });
            assert_eq!(buffers.is_hidden(), !shown);
            cx.executor().advance_clock(Duration::from_secs(seconds));
            cx.run_until_parked();
            released.get()
        };
        assert_eq!(released_after(false, 29), 0);
        assert_eq!(released_after(true, 60), 0);
        assert_eq!(released_after(false, 29), 0);
        assert_eq!(released_after(false, 29), 0);
        assert_eq!(released_after(false, 30), 1);
        assert_eq!(released_after(false, 60), 2);
    }
}
