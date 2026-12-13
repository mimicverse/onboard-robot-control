// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

use super::*;

impl<B: Device> Core<B> {
    pub(crate) fn abandon_powered_handoff(
        &self,
        predecessor: &Owner,
        successor: u64,
        allow_resume: bool,
    ) -> io::Result<()> {
        let stop_mode = {
            let mut gate = self.gate.lock().unwrap();
            let owned = gate.powered_handoff.is_some_and(|reservation| {
                reservation.predecessor == predecessor.grant && reservation.successor == successor
            });
            if owned {
                gate.powered_handoff = None;
            }
            if owned
                && matches!(&gate.phase, Gate::Open(current) if current.same_generation(predecessor))
            {
                if allow_resume
                    && gate.admitting
                    && predecessor.live()
                    && predecessor
                        .scheduler
                        .as_ref()
                        .is_none_or(|stream| !stream.is_closed())
                {
                    if let Some(expiration) = &predecessor.expiration {
                        expiration.resume_device_io();
                    }
                    if let Some(stream) = &predecessor.scheduler {
                        stream.resume_from_handoff();
                    }
                    None
                } else {
                    if !allow_resume {
                        gate.reset_required = self.body_cancel_reset.is_configured();
                    }
                    self.close_gate(&mut gate.phase, predecessor, None, false);
                    Some(if allow_resume {
                        StopMode::Normal
                    } else {
                        StopMode::InterruptedHandoff {
                            candidate_successor: predecessor
                                .device
                                .and_then(|generation| generation.checked_add(1)),
                        }
                    })
                }
            } else {
                if let Gate::Closing {
                    owner,
                    successor: next,
                    ..
                } = &mut gate.phase
                    && owner.grant == predecessor.grant
                    && next.as_ref().is_some_and(|next| next.grant == successor)
                {
                    *next = None;
                }
                // Predecessor already transitioned out of Open (e.g. concurrent Release
                // or expiration); its own protection path owns fencing and settlement.
                None
            }
        };
        let Some(stop_mode) = stop_mode else {
            return Ok(());
        };
        let protection = self.protect(predecessor, false, Instant::now(), stop_mode);
        self.settle_protection(predecessor, protection, None)?;
        Ok(())
    }

    pub(crate) fn retry_release_commit(
        self: &Arc<Self>,
        source: &str,
        request: &Request,
        mut commit: impl FnMut(&Self, (&str, &Request)) -> io::Result<()> + Send + 'static,
    ) {
        let Request::Release { number, .. } = request else {
            unreachable!()
        };
        let key = (source.to_owned(), *number);
        let request = request.clone();
        self.retry_ledger_write(move |core| {
            commit(core, (&key.0, &request))?;
            core.releasing.lock().unwrap().remove(&key);
            Ok(())
        });
    }

    pub(crate) fn retry_ledger_write_here(
        &self,
        label: &str,
        commit: impl FnMut(&Self) -> io::Result<()>,
    ) -> bool {
        const DEFAULT_LEDGER_RECOVERY_BUDGET: Duration = Duration::from_secs(30);
        let budget = self
            .binding
            .config
            .protection_budget
            .saturating_mul(20)
            .max(DEFAULT_LEDGER_RECOVERY_BUDGET);
        self.retry_ledger_write_within(label, budget, commit)
    }

    pub(crate) fn retry_ledger_write_within(
        &self,
        label: &str,
        max_duration: Duration,
        mut commit: impl FnMut(&Self) -> io::Result<()>,
    ) -> bool {
        let deadline = Instant::now().checked_add(max_duration);
        let mut backoff = Duration::from_millis(5);
        while let Err(error) = commit(self) {
            let permanent = matches!(
                error.kind(),
                io::ErrorKind::InvalidInput
                    | io::ErrorKind::InvalidData
                    | io::ErrorKind::PermissionDenied
                    | io::ErrorKind::NotFound
            );
            let expired = deadline.is_some_and(|limit| Instant::now() >= limit);
            let shutting_down = self
                .gate
                .lock()
                .map(|gate| gate.shutting_down)
                .unwrap_or(true);
            if permanent || expired || shutting_down {
                if !shutting_down && let Ok(mut gate) = self.gate.lock() {
                    gate.storage_fault = true;
                    gate.close_admission();
                }
                eprintln!(
                    "control {label} reached terminal storage fault (permanent={permanent}, expired={expired}, shutting_down={shutting_down}): {error}"
                );
                return false;
            }
            let sleep_for = deadline
                .and_then(|limit| limit.checked_duration_since(Instant::now()))
                .map_or(backoff, |remaining| backoff.min(remaining));
            if !sleep_for.is_zero() {
                std::thread::sleep(sleep_for);
            }
            backoff = (backoff * 2).min(Duration::from_millis(50));
        }
        true
    }

    pub(crate) fn retry_ledger_write(
        self: &Arc<Self>,
        commit: impl FnMut(&Self) -> io::Result<()> + Send + 'static,
    ) {
        let core = Arc::clone(self);
        self.gate.lock().unwrap().operations += 1;
        self.spawn_worker(move || {
            let _operation = OperationInFlight(&core.gate);
            core.retry_ledger_write_here("ledger write", commit);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn storage_fault_closes_admission_and_reports_needs_settlement() {
        let mut gate = GateState::new(false);
        assert!(gate.admitting);
        assert!(!gate.storage_fault);
        gate.storage_fault = true;
        gate.close_admission();
        assert!(!gate.admitting);
        assert!(gate.storage_fault);
    }
}
