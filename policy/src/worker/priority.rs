// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Real-time thread scheduling priority helpers with explicit outcome reporting.

/// Default Linux `SCHED_FIFO` real-time priority for the `rt-50hz` control loop thread.
pub const RT_LOOP_FIFO_PRIORITY: i32 = 80;
/// Default Linux `SCHED_FIFO` real-time priority for the warmed `ort-worker` inference thread.
pub const ORT_WORKER_FIFO_PRIORITY: i32 = 75;
/// Fallback POSIX `nice` priority requested when Linux `SCHED_FIFO` attainment fails.
pub const NICE_FALLBACK_PRIORITY: i32 = -10;

/// Explicit scheduling outcome returned by [`boost_current_thread_rt_priority`].
///
/// Fixed-size `Copy` with zero heap allocations so callers can report and enforce
/// `SCHED_FIFO` attainment explicitly instead of silently falling back on production hardware.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RtPriorityOutcome {
    /// Attained Linux `SCHED_FIFO` at `priority`.
    SchedFifo { priority: i32 },
    /// `SCHED_FIFO` failed with `fifo_errno`; fell back to `nice` adjustment.
    NiceFallback { fifo_errno: i32, nice: i32 },
    /// Both `SCHED_FIFO` and `nice` adjustment failed (e.g., unprivileged `EPERM`).
    Unboosted { fifo_errno: i32, nice_errno: i32 },
    /// Non-Linux platform where `SCHED_FIFO` / `setpriority` is not applied.
    UnsupportedPlatform,
}

impl RtPriorityOutcome {
    /// Returns `true` iff the thread genuinely attained `SCHED_FIFO`.
    pub const fn is_sched_fifo(self) -> bool {
        matches!(self, Self::SchedFifo { .. })
    }

    /// Returns a stable, zero-allocation diagnostic label for this priority outcome.
    pub const fn label(self) -> &'static str {
        match self {
            Self::SchedFifo { .. } => "sched_fifo",
            Self::NiceFallback { .. } => "nice_fallback",
            Self::Unboosted { .. } => "unboosted",
            Self::UnsupportedPlatform => "unsupported_platform",
        }
    }
}

/// Requests Linux `SCHED_FIFO` at `fifo_priority` for the calling thread, falling back to
/// `setpriority(PRIO_PROCESS, 0, NICE_FALLBACK_PRIORITY)` only when `SCHED_FIFO` fails, and returns
/// the exact [`RtPriorityOutcome`] attained with zero heap allocations.
pub fn boost_current_thread_rt_priority(fifo_priority: i32) -> RtPriorityOutcome {
    #[cfg(target_os = "linux")]
    {
        let param = libc::sched_param {
            sched_priority: fifo_priority,
        };
        // SAFETY: `pthread_self()` returns the valid calling thread handle and `&param`
        // points to an initialized `libc::sched_param` value for the duration of the call.
        let rc =
            unsafe { libc::pthread_setschedparam(libc::pthread_self(), libc::SCHED_FIFO, &param) };
        if rc == 0 {
            return RtPriorityOutcome::SchedFifo {
                priority: fifo_priority,
            };
        }
        // SAFETY: `setpriority(PRIO_PROCESS, 0, NICE_FALLBACK_PRIORITY)` has no pointer arguments or
        // memory-aliasing preconditions and adjusts only the calling thread's nice value.
        let nice_rc = unsafe { libc::setpriority(libc::PRIO_PROCESS, 0, NICE_FALLBACK_PRIORITY) };
        if nice_rc == 0 {
            RtPriorityOutcome::NiceFallback {
                fifo_errno: rc,
                nice: NICE_FALLBACK_PRIORITY,
            }
        } else {
            let nice_errno = std::io::Error::last_os_error()
                .raw_os_error()
                .unwrap_or(libc::EPERM);
            RtPriorityOutcome::Unboosted {
                fifo_errno: rc,
                nice_errno,
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = fifo_priority;
        RtPriorityOutcome::UnsupportedPlatform
    }
}
