// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Hardware-free in-memory `JointControl` backend for packaged-crate verification.

use onboard_hardware_sdk::{
    Adoption, CommandBackend, Generation, HardwareBackend, Transaction, Transmission,
    joint::{
        AxisReceipt, Batch, Binding, Command as JointCommand, Control as JointControl, Feedback,
        Goal, Joint, Receipt as JointReceipt, Revocation as JointRevocation,
    },
};
use std::{
    collections::{BTreeMap, BTreeSet},
    io,
    num::NonZeroUsize,
    sync::{Arc, Mutex},
    time::Instant,
};

fn invalid(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, msg)
}

fn before(deadline: Instant) -> io::Result<()> {
    if Instant::now() > deadline {
        Err(io::ErrorKind::TimedOut.into())
    } else {
        Ok(())
    }
}

struct AxisState {
    id: u8,
    position_rad: f64,
    torque_enabled: bool,
    min_rad: f64,
    max_rad: f64,
}

struct SharedState {
    axes: Vec<AxisState>,
    active_generation: Option<u64>,
    active_scope: Vec<u8>,
}

#[derive(Clone)]
pub struct MockRevocation {
    shared: Arc<Mutex<SharedState>>,
}

impl JointRevocation for MockRevocation {
    fn revoke(&self, generation: Generation, deadline: Instant) -> io::Result<()> {
        before(deadline)?;
        let mut state = self.shared.lock().unwrap();
        if state.active_generation == Some(generation.get()) {
            let scope = std::mem::take(&mut state.active_scope);
            for axis in &mut state.axes {
                if scope.contains(&axis.id) {
                    axis.torque_enabled = false;
                }
            }
            state.active_generation = None;
        }
        Ok(())
    }

    fn revoke_all(&self, generation: Generation, deadline: Instant) -> io::Result<()> {
        before(deadline)?;
        let mut state = self.shared.lock().unwrap();
        if state.active_generation == Some(generation.get()) {
            for axis in &mut state.axes {
                axis.torque_enabled = false;
            }
            state.active_generation = None;
            state.active_scope.clear();
        }
        Ok(())
    }
}

struct Original {
    deadline: Instant,
    command: JointCommand,
    receipt: JointReceipt,
}

struct PreparedCycle {
    transaction: Transaction,
    deadline: Instant,
    context: Vec<u8>,
    batch: Arc<Batch>,
}

pub struct MockBody {
    binding: Arc<Binding>,
    shared: Arc<Mutex<SharedState>>,
    generation: u64,
    cycle: Option<PreparedCycle>,
    originals: BTreeMap<Transaction, Original>,
    retired_through: Option<u64>,
    capacity: usize,
}

impl MockBody {
    pub fn new(joints: &[(u8, &str, f64, f64)]) -> Self {
        let binding = Arc::new(Binding {
            joints: joints
                .iter()
                .map(|&(id, name, min_rad, max_rad)| Joint {
                    id,
                    name: name.to_owned(),
                    position_limits_rad: Some([min_rad, max_rad]),
                    identified: true,
                })
                .collect(),
        });
        let axes = joints
            .iter()
            .map(|&(id, _, min_rad, max_rad)| AxisState {
                id,
                position_rad: 0.0,
                torque_enabled: false,
                min_rad,
                max_rad,
            })
            .collect();
        Self {
            binding,
            shared: Arc::new(Mutex::new(SharedState {
                axes,
                active_generation: None,
                active_scope: Vec::new(),
            })),
            generation: 0,
            cycle: None,
            originals: BTreeMap::new(),
            retired_through: None,
            capacity: 256,
        }
    }

    fn validate_ids(&self, ids: &[u8]) -> io::Result<Vec<u8>> {
        let mut seen = BTreeSet::new();
        let mut out = Vec::with_capacity(ids.len());
        for &id in ids {
            if !seen.insert(id) || !self.binding.joints.iter().any(|j| j.id == id) {
                return Err(invalid("unknown or duplicate joint id"));
            }
            out.push(id);
        }
        Ok(out)
    }

    fn active_scope(&self, generation: u64) -> io::Result<Vec<u8>> {
        let state = self.shared.lock().unwrap();
        if state.active_generation == Some(generation) {
            Ok(state.active_scope.clone())
        } else {
            Err(io::ErrorKind::PermissionDenied.into())
        }
    }

    fn cycle_retired(&self, tx: Transaction) -> bool {
        tx.generation.get() == self.generation
            && self
                .retired_through
                .is_some_and(|through| tx.request.get() <= through)
    }

    fn sample_batch(&self, ids: Option<&[u8]>) -> Batch {
        let started_at = Instant::now();
        let state = self.shared.lock().unwrap();
        let samples = state
            .axes
            .iter()
            .map(|axis| {
                let include = ids.is_none_or(|set| set.contains(&axis.id));
                if include {
                    let now = Instant::now();
                    (
                        axis.id,
                        Ok(Feedback {
                            torque_enabled: axis.torque_enabled,
                            torque_verified_at: Some(now),
                            alarm: false,
                            first_observed_at: started_at,
                            last_observed_at: now,
                            position_rad: Some(axis.position_rad),
                            velocity_rad_per_s: Some(0.0),
                            current_a: None,
                            voltage_v: None,
                            temperature_c: None,
                            status_flags: None,
                        }),
                    )
                } else {
                    (
                        axis.id,
                        Err(onboard_hardware_sdk::joint::Fault {
                            kind: onboard_hardware_sdk::joint::FaultKind::NotSampled,
                            detail: "outside cycle scope".into(),
                        }),
                    )
                }
            })
            .collect();
        let finished_at = Instant::now();
        Batch {
            binding: Arc::clone(&self.binding),
            started_at,
            finished_at,
            samples,
            synchronized: true,
        }
    }
}

impl HardwareBackend for MockBody {
    type Capabilities = Binding;
    type Observation = Batch;

    fn capabilities(&self) -> &Self::Capabilities {
        &self.binding
    }

    fn read(&mut self, deadline: Instant) -> io::Result<Self::Observation> {
        before(deadline)?;
        Ok(self.sample_batch(None))
    }
}

impl CommandBackend for MockBody {
    type Command = JointCommand;
    type Receipt = JointReceipt;

    fn acquire(&mut self, deadline: Instant) -> io::Result<Generation> {
        let all: Vec<u8> = self.binding.joints.iter().map(|j| j.id).collect();
        self.acquire_joints(&all, deadline)
    }

    fn submit(
        &mut self,
        transaction: Transaction,
        command: Self::Command,
        deadline: Instant,
    ) -> io::Result<Self::Receipt> {
        self.submit_guarded(transaction, command, deadline, || Ok(()))
    }

    fn query(&mut self, transaction: Transaction) -> Option<&Self::Receipt> {
        self.originals.get(&transaction).map(|orig| &orig.receipt)
    }

    fn revoke(&mut self, generation: Generation, deadline: Instant) -> io::Result<()> {
        self.revocation().revoke(generation, deadline)
    }
}

impl JointControl for MockBody {
    type Revocation = MockRevocation;

    fn revocation(&self) -> Self::Revocation {
        MockRevocation {
            shared: Arc::clone(&self.shared),
        }
    }

    fn acquire_joints(&mut self, ids: &[u8], deadline: Instant) -> io::Result<Generation> {
        before(deadline)?;
        if ids.is_empty() {
            return Err(invalid("empty writer scope"));
        }
        let scope = self.validate_ids(ids)?;
        let mut state = self.shared.lock().unwrap();
        if state.active_generation.is_some() {
            return Err(io::ErrorKind::ResourceBusy.into());
        }
        self.generation += 1;
        self.retired_through = None;
        self.cycle = None;
        state.active_generation = Some(self.generation);
        state.active_scope = scope;
        Ok(Generation(self.generation))
    }

    fn require_receipt_capacity(
        &self,
        generation: Generation,
        count: NonZeroUsize,
        deadline: Instant,
    ) -> io::Result<()> {
        before(deadline)?;
        let _ = self.active_scope(generation.get())?;
        if self
            .cycle
            .as_ref()
            .is_some_and(|c| Instant::now() < c.deadline)
        {
            return Err(io::ErrorKind::WouldBlock.into());
        }
        if self.originals.len() + count.get() > self.capacity {
            return Err(io::ErrorKind::StorageFull.into());
        }
        Ok(())
    }

    fn read_cycle(
        &mut self,
        transaction: Transaction,
        context_only: &[u8],
        deadline: Instant,
    ) -> io::Result<Arc<Batch>> {
        if self.originals.contains_key(&transaction) || self.cycle_retired(transaction) {
            return Err(io::ErrorKind::AlreadyExists.into());
        }
        before(deadline)?;
        let scope = self.active_scope(transaction.generation.get())?;
        let context = self.validate_ids(context_only)?;
        if context.iter().any(|id| scope.contains(id)) {
            return Err(invalid("context overlaps writer scope"));
        }
        if let Some(cycle) = &self.cycle {
            if cycle.transaction == transaction {
                if cycle.deadline != deadline || cycle.context != context {
                    return Err(io::ErrorKind::AlreadyExists.into());
                }
                return Ok(Arc::clone(&cycle.batch));
            }
            if Instant::now() < cycle.deadline {
                return Err(io::ErrorKind::WouldBlock.into());
            }
        }
        let mut sampled = scope;
        sampled.extend_from_slice(&context);
        let batch = Arc::new(self.sample_batch(Some(&sampled)));
        self.cycle = Some(PreparedCycle {
            transaction,
            deadline,
            context,
            batch: Arc::clone(&batch),
        });
        Ok(batch)
    }

    fn discard_cycle(&mut self, transaction: Transaction) {
        if self
            .cycle
            .as_ref()
            .is_some_and(|c| c.transaction == transaction)
        {
            self.cycle = None;
        }
    }

    fn retire_cycle_receipt(&mut self, transaction: Transaction) -> io::Result<()> {
        let Some(orig) = self.originals.get(&transaction) else {
            return if self.cycle_retired(transaction) {
                Ok(())
            } else {
                Err(io::ErrorKind::NotFound.into())
            };
        };
        if !matches!(orig.command, JointCommand::Positions(_))
            || orig.receipt.axes.is_empty()
            || !orig.receipt.axes.iter().all(|axis| {
                matches!(
                    axis.adoption,
                    Adoption::Adopted | Adoption::AlreadySatisfied
                ) && axis.observed_at <= orig.deadline
            })
        {
            return Err(invalid("Only confirmed position cycle receipts can retire"));
        }
        let current = transaction.generation.get() == self.generation;
        let crossed_cycle = current
            && self.shared.lock().unwrap().active_generation == Some(transaction.generation.get())
            && self.cycle.as_ref().is_some_and(|c| {
                c.transaction.generation == transaction.generation
                    && c.transaction.request <= transaction.request
            });
        if crossed_cycle
            && self
                .cycle
                .as_ref()
                .is_some_and(|c| Instant::now() < c.deadline)
        {
            return Err(io::ErrorKind::WouldBlock.into());
        }
        if current {
            self.retired_through =
                Some(self.retired_through.map_or(transaction.request.get(), |w| {
                    w.max(transaction.request.get())
                }));
            if crossed_cycle {
                self.cycle = None;
            }
        }
        self.originals.remove(&transaction);
        Ok(())
    }

    fn submit_guarded<G>(
        &mut self,
        transaction: Transaction,
        mut command: JointCommand,
        deadline: Instant,
        guard: impl FnOnce() -> io::Result<G>,
    ) -> io::Result<JointReceipt> {
        if let JointCommand::Positions(goals) = &mut command {
            goals.sort_unstable_by_key(|g| g.id);
        }
        if let Some(orig) = self.originals.get(&transaction) {
            if orig.deadline != deadline || orig.command != command {
                return Err(io::ErrorKind::AlreadyExists.into());
            }
            return Ok(orig.receipt.clone());
        }
        if self.cycle_retired(transaction) {
            return Err(io::ErrorKind::AlreadyExists.into());
        }
        before(deadline)?;
        let scope = self.active_scope(transaction.generation.get())?;
        let cycle_ok = self
            .cycle
            .as_ref()
            .is_some_and(|c| c.transaction == transaction && c.deadline == deadline);
        if !cycle_ok {
            return Err(invalid("submission requires prepared cycle"));
        }
        let qualified = guard()?;
        self.cycle = None;
        drop(qualified);

        let now = Instant::now();
        let mut state = self.shared.lock().unwrap();
        if state.active_generation != Some(transaction.generation.get()) {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
        let mut axes = Vec::with_capacity(scope.len());
        match &command {
            JointCommand::HoldAndEnable => {
                for axis in &mut state.axes {
                    if scope.contains(&axis.id) {
                        axis.torque_enabled = true;
                        axes.push(AxisReceipt {
                            id: axis.id,
                            transmission: Transmission::Sent,
                            adoption: Adoption::Adopted,
                            observed_at: now,
                            evidence: "mock hold enabled".into(),
                        });
                    }
                }
            }
            JointCommand::Positions(goals) => {
                let by_id: BTreeMap<u8, &Goal> = goals.iter().map(|g| (g.id, g)).collect();
                for axis in &mut state.axes {
                    if !scope.contains(&axis.id) {
                        continue;
                    }
                    let goal = by_id
                        .get(&axis.id)
                        .ok_or_else(|| invalid("missing goal for scoped joint"))?;
                    if !(axis.min_rad..=axis.max_rad).contains(&goal.position_rad) {
                        axes.push(AxisReceipt {
                            id: axis.id,
                            transmission: Transmission::NotSent,
                            adoption: Adoption::NotAdopted,
                            observed_at: now,
                            evidence: "target exceeds joint limit".into(),
                        });
                        continue;
                    }
                    if axis.torque_enabled && (axis.position_rad - goal.position_rad).abs() <= 1e-9
                    {
                        axes.push(AxisReceipt {
                            id: axis.id,
                            transmission: Transmission::NotSent,
                            adoption: Adoption::AlreadySatisfied,
                            observed_at: now,
                            evidence: "already at target".into(),
                        });
                    } else {
                        axis.position_rad = goal.position_rad;
                        axes.push(AxisReceipt {
                            id: axis.id,
                            transmission: Transmission::Sent,
                            adoption: Adoption::Adopted,
                            observed_at: now,
                            evidence: "mock target adopted".into(),
                        });
                    }
                }
            }
        }
        let receipt = JointReceipt { transaction, axes };
        self.originals.insert(
            transaction,
            Original {
                deadline,
                command,
                receipt: receipt.clone(),
            },
        );
        Ok(receipt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onboard_hardware_sdk::RequestNumber;
    use std::time::Duration;

    fn tx(generation: Generation, number: u64) -> Transaction {
        Transaction {
            generation,
            request: RequestNumber(number),
        }
    }

    #[test]
    fn unconfirmed_or_late_position_receipts_cannot_retire_and_preserve_watermark() {
        let mut body = MockBody::new(&[(17, "shoulder", -0.25, 0.25)]);
        let deadline = || Instant::now() + Duration::from_secs(2);
        let generation = body.acquire(deadline()).unwrap();

        let hold_tx = tx(generation, 1);
        let hold_end = deadline();
        let _ = body.read_cycle(hold_tx, &[], hold_end).unwrap();
        let hold_rcpt = body
            .submit_guarded(hold_tx, JointCommand::HoldAndEnable, hold_end, || Ok(()))
            .unwrap();
        assert_eq!(hold_rcpt.axes[0].adoption, Adoption::Adopted);
        assert_eq!(
            body.retire_cycle_receipt(hold_tx).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
        assert!(body.query(hold_tx).is_some());
        assert_eq!(body.retired_through, None);

        // Skip request 2 and submit an out-of-limit Positions target on request 3
        // so MockBody records a NotSent / NotAdopted receipt.
        let skipped_tx = tx(generation, 2);
        let failed_tx = tx(generation, 3);
        let failed_end = deadline();
        let _ = body.read_cycle(failed_tx, &[], failed_end).unwrap();
        let failed_rcpt = body
            .submit_guarded(
                failed_tx,
                JointCommand::Positions(vec![Goal {
                    id: 17,
                    position_rad: 1.0,
                }]),
                failed_end,
                || Ok(()),
            )
            .unwrap();
        assert_eq!(failed_rcpt.axes[0].transmission, Transmission::NotSent);
        assert_eq!(failed_rcpt.axes[0].adoption, Adoption::NotAdopted);
        assert_eq!(
            body.retire_cycle_receipt(failed_tx).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
        assert_eq!(
            body.query(failed_tx).unwrap().axes[0].adoption,
            Adoption::NotAdopted
        );
        assert_eq!(body.retired_through, None);

        // Because retirement was rejected, skipped request 2 is NOT retired.
        let _ = body.read_cycle(skipped_tx, &[], deadline()).unwrap();
        body.discard_cycle(skipped_tx);

        // A confirmed-adoption receipt observed AFTER its deadline must also be rejected.
        let late_tx = tx(generation, 4);
        let late_end = deadline();
        let _ = body.read_cycle(late_tx, &[], late_end).unwrap();
        let _ = body
            .submit_guarded(
                late_tx,
                JointCommand::Positions(vec![Goal {
                    id: 17,
                    position_rad: 0.1,
                }]),
                late_end,
                || Ok(()),
            )
            .unwrap();
        body.originals.get_mut(&late_tx).unwrap().receipt.axes[0].observed_at =
            late_end + Duration::from_millis(1);
        assert_eq!(
            body.retire_cycle_receipt(late_tx).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
        assert!(body.query(late_tx).is_some());
        assert_eq!(body.retired_through, None);

        // Retiring a genuinely confirmed Positions receipt advances the watermark across
        // skipped numbers, preserves earlier unretired failure receipts, guards live crossed
        // prepared cycles with WouldBlock, and enforces post-revoke / post-takeover semantics.
        let skipped_before_ok = tx(generation, 5);
        let ok_tx = tx(generation, 6);
        let ok_end = deadline();
        let _ = body.read_cycle(ok_tx, &[], ok_end).unwrap();
        let ok_rcpt = body
            .submit_guarded(
                ok_tx,
                JointCommand::Positions(vec![Goal {
                    id: 17,
                    position_rad: 0.12,
                }]),
                ok_end,
                || Ok(()),
            )
            .unwrap();
        assert_eq!(ok_rcpt.axes[0].adoption, Adoption::Adopted);
        assert!(ok_rcpt.axes[0].observed_at <= ok_end);

        // Crossed live prepared cycle (req 5 <= req 6) blocks retirement with WouldBlock.
        let _ = body.read_cycle(skipped_before_ok, &[], deadline()).unwrap();
        assert_eq!(
            body.retire_cycle_receipt(ok_tx).unwrap_err().kind(),
            io::ErrorKind::WouldBlock
        );
        body.discard_cycle(skipped_before_ok);

        // Higher prepared cycle (req 7 > req 6) stays intact across retirement of req 6.
        let higher_tx = tx(generation, 7);
        let higher_end = deadline();
        let _ = body.read_cycle(higher_tx, &[], higher_end).unwrap();
        body.retire_cycle_receipt(ok_tx).unwrap();
        assert_eq!(body.retired_through, Some(6));
        assert!(body.query(ok_tx).is_none());
        assert!(body.query(failed_tx).is_some());
        assert_eq!(
            body.read_cycle(skipped_before_ok, &[], deadline())
                .unwrap_err()
                .kind(),
            io::ErrorKind::AlreadyExists
        );
        assert_eq!(
            body.submit_guarded(
                skipped_before_ok,
                JointCommand::Positions(vec![Goal {
                    id: 17,
                    position_rad: 0.12,
                }]),
                deadline(),
                || Ok(()),
            )
            .unwrap_err()
            .kind(),
            io::ErrorKind::AlreadyExists
        );
        let higher_rcpt = body
            .submit_guarded(
                higher_tx,
                JointCommand::Positions(vec![Goal {
                    id: 17,
                    position_rad: 0.14,
                }]),
                higher_end,
                || Ok(()),
            )
            .unwrap();
        assert_eq!(higher_rcpt.axes[0].adoption, Adoption::Adopted);

        // Post-revoke before takeover: retired/skipped numbers stay AlreadyExists; fresh
        // numbers above watermark fail generation gate (PermissionDenied).
        body.revoke(generation, deadline()).unwrap();
        assert_eq!(
            body.read_cycle(skipped_before_ok, &[], deadline())
                .unwrap_err()
                .kind(),
            io::ErrorKind::AlreadyExists
        );
        assert_eq!(
            body.submit_guarded(
                skipped_before_ok,
                JointCommand::Positions(vec![Goal {
                    id: 17,
                    position_rad: 0.12,
                }]),
                deadline(),
                || Ok(()),
            )
            .unwrap_err()
            .kind(),
            io::ErrorKind::AlreadyExists
        );
        body.retire_cycle_receipt(skipped_before_ok).unwrap();
        assert_eq!(
            body.read_cycle(tx(generation, 99), &[], deadline())
                .unwrap_err()
                .kind(),
            io::ErrorKind::PermissionDenied
        );

        // Post-takeover: watermark resets and stale generation returns PermissionDenied / NotFound.
        let next_gen = body.acquire(deadline()).unwrap();
        assert_ne!(next_gen, generation);
        assert_eq!(
            body.read_cycle(skipped_before_ok, &[], deadline())
                .unwrap_err()
                .kind(),
            io::ErrorKind::PermissionDenied
        );
        assert_eq!(
            body.retire_cycle_receipt(skipped_before_ok)
                .unwrap_err()
                .kind(),
            io::ErrorKind::NotFound
        );
    }
}
