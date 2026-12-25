use calloop::{
    LoopHandle,
    timer::{TimeoutAction, Timer},
};
use std::{
    cell::{Cell, RefCell},
    rc::{Rc, Weak},
    time::Duration,
};

#[derive(Default)]
pub(super) struct GpuRecovery(Rc<Cell<bool>>);

impl GpuRecovery {
    pub(super) fn schedule<C: 'static, W: 'static>(
        &self,
        handle: &LoopHandle<'_, ()>,
        client: Weak<RefCell<C>>,
        windows: fn(&C) -> Vec<W>,
        wake: fn(&W),
    ) {
        self.arm(
            handle,
            Timer::from_duration(Duration::from_millis(350)),
            move || {
                let Some(client) = client.upgrade() else {
                    return;
                };
                let windows = windows(&client.borrow());
                for window in windows {
                    wake(&window);
                }
            },
        );
    }

    fn arm(
        &self,
        handle: &LoopHandle<'_, ()>,
        timer: Timer,
        mut wake_windows: impl FnMut() + 'static,
    ) {
        if self.0.replace(true) {
            return;
        }

        let pending = self.0.clone();
        if let Err(error) = handle.insert_source(timer, move |_, (), _| {
            pending.set(false);
            wake_windows();
            TimeoutAction::Drop
        }) {
            self.0.set(false);
            log::error!("Failed to schedule GPU recovery: {error}");
        }
    }

    pub(super) fn log_attempt_error(error: &anyhow::Error) {
        if !error
            .downcast_ref::<std::io::Error>()
            .is_some_and(|error| error.kind() == std::io::ErrorKind::WouldBlock)
        {
            log::warn!("GPU recovery failed: {error:#}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use calloop::EventLoop;

    #[test]
    fn two_windows_share_one_wake_and_a_retry_can_arm_another() {
        let mut event_loop = EventLoop::<()>::try_new().unwrap();
        let recovery = GpuRecovery::default();
        let wakes = Rc::new(Cell::new(0));

        for attempt in 1..=2 {
            for _ in 0..2 {
                let wakes = wakes.clone();
                recovery.arm(&event_loop.handle(), Timer::immediate(), move || {
                    wakes.set(wakes.get() + 1);
                });
            }
            assert_eq!(wakes.get(), attempt - 1);
            event_loop.dispatch(Some(Duration::ZERO), &mut ()).unwrap();
            assert_eq!(wakes.get(), attempt);
        }
    }
}
