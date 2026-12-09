// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Hardware-free in-memory `JointControl` backend for packaged-crate verification.

use onboard_hardware_sdk::{
    Adoption, CommandBackend, Generation, HardwareBackend, Transaction, Transmission,
    joint::{
        AxisReceipt, Batch, Binding, Feedback, Command as JointCommand, Control as JointControl, Receipt as JointReceipt,
        Revocation as JointRevocation, Goal, Joint,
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
                .is_some_and(|wm| tx.request.get() <= wm)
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
                            alarm: false,
                            first_observed_at: started_at,
                            last_observed_at: now,
                            position_rad: Some(axis.position_rad),
                            velocity_rad_per_s: Some(0.0),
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
        if !matches!(orig.command, JointCommand::Positions(_)) {
            return Err(invalid("only position receipts can retire"));
        }
        if transaction.generation.get() == self.generation && !self.cycle_retired(transaction) {
            self.retired_through = Some(transaction.request.get());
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
