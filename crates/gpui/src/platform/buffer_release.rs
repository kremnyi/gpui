use crate::{ForegroundExecutor, Task};
use std::time::Duration;

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static TEST_DELAY: std::cell::Cell<Option<Duration>> = const { std::cell::Cell::new(None) };
}

/// Gives the buffers of a hidden window back once nobody has needed them for 30 seconds. Windows
/// are often hidden only briefly, and new buffers cost time.
#[derive(Default)]
pub struct BufferRelease(Option<Task<()>>);

impl BufferRelease {
    /// Starts the 30 seconds anew before `release` runs, or keeps the buffers if the window is
    /// `shown`.
    pub fn keep_while(
        &mut self,
        shown: bool,
        executor: &ForegroundExecutor,
        release: impl Future<Output = ()> + 'static,
    ) {
        if shown {
            self.cancel();
            return;
        }
        let delay = executor.background_executor().timer(Self::delay());
        self.0 = Some(executor.spawn(async move {
            delay.await;
            release.await;
        }));
    }

    /// Keeps the buffers.
    pub fn cancel(&mut self) {
        self.0 = None;
    }

    /// Whether the window was hidden when it last asked, also after its buffers are gone.
    pub fn is_hidden(&self) -> bool {
        self.0.is_some()
    }

    /// Replaces the 30 seconds on this thread.
    #[cfg(any(test, feature = "test-support"))]
    #[doc(hidden)]
    pub fn set_test_delay(delay: Option<Duration>) {
        TEST_DELAY.set(delay);
    }

    fn delay() -> Duration {
        #[cfg(any(test, feature = "test-support"))]
        if let Some(delay) = TEST_DELAY.get() {
            return delay;
        }
        Duration::from_secs(30)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TestAppContext;
    use std::{cell::Cell, rc::Rc};

    #[crate::test]
    fn a_hidden_window_keeps_its_buffers_for_30_seconds(cx: &mut TestAppContext) {
        let executor = cx.foreground_executor().clone();
        let released = Rc::new(Cell::new(0));
        let mut buffers = BufferRelease::default();
        let mut keep_while = |shown| {
            let released = released.clone();
            buffers.keep_while(shown, &executor, async move {
                released.set(released.get() + 1);
            });
            buffers.is_hidden()
        };
        let mut after = |seconds| {
            cx.executor().advance_clock(Duration::from_secs(seconds));
            cx.run_until_parked();
            released.get()
        };

        assert!(!keep_while(true));
        assert_eq!(after(60), 0);

        assert!(keep_while(false));
        assert_eq!(after(29), 0);
        assert!(!keep_while(true));
        assert_eq!(after(60), 0);

        assert!(keep_while(false));
        assert_eq!(after(29), 0);
        assert!(keep_while(false));
        assert_eq!(after(29), 0);
        assert_eq!(after(1), 1);
        assert_eq!(after(60), 1);

        assert!(keep_while(false));
        assert_eq!(after(30), 2);

        keep_while(false);
        drop(buffers);
        assert_eq!(after(60), 2);
    }
}
