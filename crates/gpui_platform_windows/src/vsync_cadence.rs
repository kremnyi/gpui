use std::time::Duration;

pub(crate) const DEFAULT_VSYNC_INTERVAL: Duration = Duration::from_nanos(16_666_667); // ~60 Hz
pub(crate) const VSYNC_INTERVAL_THRESHOLD: Duration = Duration::from_millis(1);
const MIN_REFRESH_INTERVAL: Duration = Duration::from_micros(1_000); // 1000 Hz cap
const MAX_REFRESH_INTERVAL: Duration = Duration::from_millis(100); // 10 Hz floor

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WaitDecision {
    NativeCallback,
    FallbackSleep(Duration),
}

pub(crate) trait WaitClock {
    fn now(&self) -> Duration;
    fn sleep(&self, duration: Duration);
}

pub(crate) fn duration_from_qpc(counts: u64, ticks_per_second: u64) -> Option<Duration> {
    if ticks_per_second == 0 {
        return None;
    }
    let nanos = (counts as u128).saturating_mul(1_000_000_000) / (ticks_per_second as u128);
    let nanos = nanos.min(u64::MAX as u128) as u64;
    Some(Duration::from_nanos(nanos))
}

#[derive(Clone, Debug)]
pub(crate) struct VSyncCadence {
    interval: Duration,
    next_deadline: Option<Duration>,
}

impl Default for VSyncCadence {
    fn default() -> Self {
        Self::new(DEFAULT_VSYNC_INTERVAL)
    }
}

impl VSyncCadence {
    pub(crate) fn new(interval: Duration) -> Self {
        Self {
            interval: clamp_interval(interval),
            next_deadline: None,
        }
    }

    #[cfg(test)]
    pub(crate) fn interval(&self) -> Duration {
        self.interval
    }

    pub(crate) fn set_interval(&mut self, interval: Duration) {
        let clamped = clamp_interval(interval);
        if clamped != self.interval {
            self.interval = clamped;
            self.next_deadline = None;
        }
    }

    /// Evaluates one compositor wait given an injected monotonic `now` timestamp
    /// and the elapsed duration spent inside the native wait call.
    pub(crate) fn on_wait_finished(
        &mut self,
        now: Duration,
        wait_succeeded: bool,
        elapsed: Duration,
    ) -> WaitDecision {
        if wait_succeeded && elapsed >= VSYNC_INTERVAL_THRESHOLD {
            self.next_deadline = Some(now.saturating_add(self.interval));
            return WaitDecision::NativeCallback;
        }

        // If the target deadline is still in the future (for instance, on the first
        // early return after a native callback), sleep until that deadline instead of
        // adding another full interval on top of it.
        let mut target = match self.next_deadline {
            None => now.saturating_sub(elapsed).saturating_add(self.interval),
            Some(prev) if prev > now => prev,
            Some(prev) if prev.saturating_add(self.interval) >= now => {
                prev.saturating_add(self.interval)
            }
            _ => now.saturating_add(self.interval),
        };
        let mut sleep = target.saturating_sub(now);
        // A wait that returns at the deadline would otherwise report a zero
        // sleep. The vsync thread would then poll the compositor in a tight loop.
        if sleep.is_zero() {
            target = now.saturating_add(self.interval);
            sleep = self.interval;
        }
        self.next_deadline = Some(target);
        WaitDecision::FallbackSleep(sleep)
    }
}

pub(crate) fn wait_for_cadence(
    cadence: &mut VSyncCadence,
    clock: &dyn WaitClock,
    wait_for_compositor: impl FnOnce() -> bool,
) -> WaitDecision {
    let start = clock.now();
    let wait_succeeded = wait_for_compositor();
    let now = clock.now();
    let elapsed = now.saturating_sub(start);
    match cadence.on_wait_finished(now, wait_succeeded, elapsed) {
        WaitDecision::NativeCallback => WaitDecision::NativeCallback,
        WaitDecision::FallbackSleep(sleep) => {
            clock.sleep(sleep);
            WaitDecision::FallbackSleep(sleep)
        }
    }
}

fn clamp_interval(interval: Duration) -> Duration {
    if interval < MIN_REFRESH_INTERVAL || interval > MAX_REFRESH_INTERVAL {
        DEFAULT_VSYNC_INTERVAL
    } else {
        interval
    }
}

#[cfg(test)]
pub(crate) struct FakeClock {
    now: std::cell::Cell<Duration>,
    sleeps: std::cell::RefCell<Vec<Duration>>,
    overshoot: Duration,
}

#[cfg(test)]
impl FakeClock {
    pub(crate) fn new() -> Self {
        Self {
            now: std::cell::Cell::new(Duration::ZERO),
            sleeps: std::cell::RefCell::new(Vec::new()),
            overshoot: Duration::ZERO,
        }
    }

    pub(crate) fn with_overshoot(overshoot: Duration) -> Self {
        Self {
            overshoot,
            ..Self::new()
        }
    }

    pub(crate) fn advance(&self, duration: Duration) {
        self.now.set(self.now.get().saturating_add(duration));
    }

    pub(crate) fn sleeps(&self) -> Vec<Duration> {
        self.sleeps.borrow().clone()
    }

    pub(crate) fn total_slept(&self) -> Duration {
        self.sleeps
            .borrow()
            .iter()
            .copied()
            .fold(Duration::ZERO, Duration::saturating_add)
    }
}

#[cfg(test)]
impl WaitClock for FakeClock {
    fn now(&self) -> Duration {
        self.now.get()
    }

    fn sleep(&self, duration: Duration) {
        self.sleeps.borrow_mut().push(duration);
        self.advance(duration.saturating_add(self.overshoot));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duration_from_qpc_handles_high_refresh_and_zero_frequency() {
        assert_eq!(duration_from_qpc(1, 0), None);
        assert_eq!(
            duration_from_qpc(1, 120),
            Some(Duration::from_nanos(8_333_333))
        );
        assert_eq!(
            duration_from_qpc(1, 60),
            Some(Duration::from_nanos(16_666_666))
        );
        assert_eq!(
            duration_from_qpc(100, 10_000_000),
            Some(Duration::from_micros(10))
        );
    }

    #[test]
    fn first_fallback_after_native_callback_sleeps_one_interval() {
        let interval = Duration::from_nanos(16_666_667);
        let mut cadence = VSyncCadence::new(interval);
        assert_eq!(
            cadence.on_wait_finished(Duration::from_millis(100), true, Duration::from_millis(16)),
            WaitDecision::NativeCallback
        );
        let fallback = cadence.on_wait_finished(
            Duration::from_micros(100_100),
            true,
            Duration::from_micros(100),
        );
        assert_eq!(
            fallback,
            WaitDecision::FallbackSleep(Duration::from_nanos(16_566_667))
        );
    }

    #[test]
    fn fallback_deadlines_do_not_drift_over_sixty_ticks() {
        let interval = Duration::from_nanos(16_666_667);
        let mut cadence = VSyncCadence::new(interval);
        let mut now = Duration::ZERO;

        for _ in 0..60 {
            let WaitDecision::FallbackSleep(sleep) =
                cadence.on_wait_finished(now, false, Duration::from_micros(300))
            else {
                panic!("expected FallbackSleep");
            };
            now = now + sleep + Duration::from_micros(1_200);
        }

        let expected = interval * 60;
        let drift = now.abs_diff(expected);
        assert!(
            drift <= Duration::from_millis(2),
            "expected drift <= 2ms, got {drift:?}"
        );
    }

    #[test]
    fn injected_clock_fallback_does_not_accumulate_sleep_overshoot() {
        let interval = Duration::from_nanos(16_666_667);
        let clock = FakeClock::with_overshoot(Duration::from_micros(1_200));
        let mut cadence = VSyncCadence::new(interval);

        for _ in 0..60 {
            let sleep = clock.sleeps().len();
            match wait_for_cadence(&mut cadence, &clock, || false) {
                WaitDecision::FallbackSleep(duration) => {
                    assert_eq!(clock.sleeps().get(sleep).copied(), Some(duration));
                }
                WaitDecision::NativeCallback => panic!("failed wait must use fallback timing"),
            }
        }

        let expected = interval * 60;
        let drift = clock.now().abs_diff(expected);
        assert!(
            drift <= Duration::from_millis(2),
            "expected drift <= 2ms, got {drift:?} at {:?}",
            clock.now()
        );
        assert!(clock.sleeps().iter().all(|sleep| !sleep.is_zero()));
    }

    #[test]
    fn identical_refresh_interval_keeps_the_deadline() {
        let interval = Duration::from_nanos(16_666_667);
        let mut cadence = VSyncCadence::new(interval);
        assert_eq!(
            cadence.on_wait_finished(Duration::ZERO, true, Duration::from_millis(16)),
            WaitDecision::NativeCallback
        );
        cadence.set_interval(interval);
        let fallback =
            cadence.on_wait_finished(Duration::from_micros(100), true, Duration::from_micros(100));
        assert_eq!(
            fallback,
            WaitDecision::FallbackSleep(Duration::from_nanos(16_566_667))
        );
    }

    #[test]
    fn monitor_refresh_change_resets_deadline_cadence() {
        let hz60 = Duration::from_nanos(16_666_667);
        let hz120 = Duration::from_nanos(8_333_333);
        let mut cadence = VSyncCadence::new(hz60);

        let d1 = cadence.on_wait_finished(Duration::ZERO, true, Duration::from_millis(16));
        assert_eq!(d1, WaitDecision::NativeCallback);

        cadence.set_interval(hz120);
        assert_eq!(cadence.interval(), hz120);
        let d2 = cadence.on_wait_finished(Duration::from_millis(20), false, Duration::ZERO);
        assert_eq!(d2, WaitDecision::FallbackSleep(hz120));
    }

    #[test]
    fn delayed_wait_resets_deadline_instead_of_burst_sleeping_zero() {
        let interval = Duration::from_nanos(8_333_333);
        let mut cadence = VSyncCadence::new(interval);
        let _ = cadence.on_wait_finished(Duration::ZERO, true, Duration::from_millis(8));
        let res = cadence.on_wait_finished(Duration::from_millis(200), false, Duration::ZERO);
        assert_eq!(res, WaitDecision::FallbackSleep(interval));
    }

    #[test]
    fn injected_clock_covers_native_fallback_failed_and_delayed_waits() {
        let interval = Duration::from_nanos(16_666_667);
        let clock = FakeClock::new();
        let mut cadence = VSyncCadence::new(interval);

        let native = wait_for_cadence(&mut cadence, &clock, || {
            clock.advance(Duration::from_millis(16));
            true
        });
        assert_eq!(native, WaitDecision::NativeCallback);
        assert!(clock.sleeps().is_empty());

        let early = wait_for_cadence(&mut cadence, &clock, || {
            clock.advance(Duration::from_micros(200));
            true
        });
        match early {
            WaitDecision::FallbackSleep(sleep) => {
                assert!(!sleep.is_zero());
                assert!(sleep <= interval);
            }
            WaitDecision::NativeCallback => panic!("early compositor return must use fallback"),
        }

        let failed = wait_for_cadence(&mut cadence, &clock, || {
            clock.advance(Duration::from_millis(16));
            false
        });
        match failed {
            WaitDecision::FallbackSleep(sleep) => assert!(!sleep.is_zero()),
            WaitDecision::NativeCallback => panic!("failed wait must not report a native callback"),
        }

        clock.advance(Duration::from_millis(200));
        let delayed = wait_for_cadence(&mut cadence, &clock, || false);
        assert_eq!(delayed, WaitDecision::FallbackSleep(interval));
        assert!(clock.sleeps().iter().all(|sleep| !sleep.is_zero()));
    }

    #[test]
    fn instant_failed_waits_park_for_a_full_interval() {
        let interval = Duration::from_nanos(8_333_333);
        let clock = FakeClock::new();
        let mut cadence = VSyncCadence::new(interval);

        for _ in 0..8 {
            let decision = wait_for_cadence(&mut cadence, &clock, || false);
            assert_eq!(decision, WaitDecision::FallbackSleep(interval));
        }

        assert_eq!(clock.sleeps(), vec![interval; 8]);
        assert_eq!(clock.now(), interval * 8);
        assert_eq!(clock.total_slept(), interval * 8);
    }

    #[test]
    fn failed_wait_after_threshold_still_uses_fallback_timing() {
        let interval = DEFAULT_VSYNC_INTERVAL;
        let clock = FakeClock::new();
        let mut cadence = VSyncCadence::new(interval);

        let decision = wait_for_cadence(&mut cadence, &clock, || {
            clock.advance(VSYNC_INTERVAL_THRESHOLD * 2);
            false
        });
        match decision {
            WaitDecision::FallbackSleep(sleep) => {
                assert_eq!(sleep, interval - VSYNC_INTERVAL_THRESHOLD * 2)
            }
            WaitDecision::NativeCallback => {
                panic!("a failed wait is fallback timing even after the threshold")
            }
        }
    }
}
