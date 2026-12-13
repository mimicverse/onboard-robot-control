// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

use crate::{
    invalid,
    observation::Feed,
    operation_wait::{QueryLock, Readback, Waiters},
};
#[cfg(all(test, feature = "simulation"))]
use onboard_robot_control_sdk::BootTime;
use onboard_robot_control_sdk::{
    Command, Operation, OperationKind, Outcome, ReleaseTarget, Request, SimulationResetOutcome,
    WalkGrid,
};
use rusqlite::{Connection, OptionalExtension, TransactionBehavior, params};
use std::{
    collections::BTreeSet,
    fs::{File, OpenOptions},
    io,
    path::Path,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

const SCHEMA_VERSION: u32 = 1;
const PENDING_RELEASE_INDEX: &str = "pending_release_by_source";

pub(crate) enum Entry {
    New(u64),
    Known(Box<Outcome>),
}

pub(crate) struct OccupiedGrant {
    pub id: u64,
    pub source: String,
    pub request: Request,
    pub outcome: Outcome,
    pub generation_fenced: bool,
}

#[derive(Clone, Copy)]
pub(crate) struct GrantSettlement {
    pub id: u64,
    pub generation_fenced: bool,
}

pub(crate) struct Record {
    pub(crate) db: Mutex<Connection>,
    reader: QueryLock<Connection>,
    pending_releases: String,
    cancel_resets: bool,
    slot_writers: QueryLock<BTreeSet<u64>>,
    feed: Arc<Feed>,
    pub(crate) waiters: Waiters,
    _exclusive: File,
}

struct GrantRow {
    id: u64,
    outcome: Outcome,
    occupied: bool,
    fenced: bool,
}

impl GrantRow {
    fn retired_handoff(&self, simulation: bool) -> Option<Outcome> {
        if !simulation || self.occupied || !self.fenced {
            return None;
        }
        let device_generation = match &self.outcome {
            Outcome::ManualLocomotionGranted {
                device_generation, ..
            } => Some(*device_generation),
            Outcome::Closed {
                handed_back: false,
                device_generation,
                ..
            } => *device_generation,
            _ => return None,
        };
        Some(Outcome::Closed {
            grant: self.id,
            device_generation,
            handed_back: false,
            world_reset_verified: false,
            evidence: "original simulation world retired without confirmed handback".into(),
        })
    }
}

struct StoredOperation {
    id: i64,
    request: Vec<u8>,
    outcome: Vec<u8>,
}

const RESET_INTERRUPTED: &str = "original simulation reset was not confirmed before restart";
const HANDOFF_INTERRUPTED: &str = "interrupted during powered handoff recovery";

fn operation(db: &Connection, source: &str, op: Operation) -> io::Result<Option<StoredOperation>> {
    db.query_row(
        "SELECT id,request,outcome FROM operations WHERE source=? AND kind=? AND number=?",
        params![source, kind(op.kind), op.number.to_string()],
        |row| {
            Ok(StoredOperation {
                id: row.get(0)?,
                request: row.get(1)?,
                outcome: row.get(2)?,
            })
        },
    )
    .optional()
    .map_err(io::Error::other)
}

fn kind(kind: OperationKind) -> &'static str {
    match kind {
        OperationKind::Acquire => "acquire",
        OperationKind::Submit => "submit",
        OperationKind::Release => "release",
        OperationKind::Slot(_) => "submit",
    }
}

pub(super) enum RecordUse {
    Motion { cancel_resets: bool },
    Observation,
}

impl Record {
    pub fn open(path: &Path, feed: Arc<Feed>, purpose: RecordUse) -> io::Result<Self> {
        let exclusive = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)?;
        exclusive.try_lock().map_err(io::Error::other)?;
        let reader = Connection::open_with_flags(path, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)
            .map_err(io::Error::other)?;
        let version: u32 = reader
            .pragma_query_value(None, "user_version", |r| r.get(0))
            .map_err(io::Error::other)?;
        let new = version == 0
            && !reader
                .query_row("SELECT EXISTS(SELECT 1 FROM sqlite_schema)", [], |r| {
                    r.get::<_, bool>(0)
                })
                .map_err(io::Error::other)?;
        if !new && version != SCHEMA_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unsupported control ledger schema",
            ));
        }
        if !new
            && matches!(purpose, RecordUse::Observation)
            && reader
                .query_row(
                    "SELECT EXISTS(SELECT 1 FROM operations WHERE occupies=1)",
                    [],
                    |row| row.get::<_, bool>(0),
                )
                .map_err(io::Error::other)?
        {
            return Err(invalid(
                "observation-only Body cannot recover occupied control records",
            ));
        }
        let mut db = Connection::open(path).map_err(io::Error::other)?;
        db.execute_batch("PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL;")
            .map_err(io::Error::other)?;
        if new {
            let tx = db
                .transaction_with_behavior(TransactionBehavior::Immediate)
                .map_err(io::Error::other)?;
            tx.execute_batch(
                "CREATE TABLE operations(
                id INTEGER PRIMARY KEY AUTOINCREMENT, source TEXT NOT NULL,
                kind TEXT NOT NULL, number TEXT NOT NULL, request BLOB NOT NULL,
                outcome BLOB NOT NULL, occupies INTEGER NOT NULL DEFAULT 0,
                generation_fenced INTEGER NOT NULL DEFAULT 0,
                UNIQUE(source,kind,number));
            CREATE TABLE slots(
              operation INTEGER NOT NULL REFERENCES operations(id), offset INTEGER NOT NULL, outcome BLOB NOT NULL,
              PRIMARY KEY(operation,offset));",
            ).map_err(io::Error::other)?;
            tx.pragma_update(None, "user_version", SCHEMA_VERSION)
                .map_err(io::Error::other)?;
            tx.commit().map_err(io::Error::other)?;
        }
        let pending = serde_json::to_vec(&Outcome::Pending)?;
        let pending_blob: String = db
            .query_row("SELECT quote(?)", [&pending], |row| row.get(0))
            .map_err(io::Error::other)?;
        // SQLite needs the same literal predicate in the query and the partial index.
        let filter = format!("kind='release' AND outcome={pending_blob}");
        // Settlement work cannot depend on SQLite's estimates for retained history.
        let pending_releases = format!(
            "SELECT id,request FROM operations INDEXED BY {PENDING_RELEASE_INDEX} WHERE source=? AND {filter} ORDER BY number"
        );
        // Durable uncertain submissions already have their original identity in outcome.
        if matches!(purpose, RecordUse::Motion { .. }) {
            db.execute_batch(&format!(
                "CREATE INDEX IF NOT EXISTS {PENDING_RELEASE_INDEX} ON operations(source,number) WHERE {filter}"
            ))
            .map_err(io::Error::other)?;
            let tx = db
                .transaction_with_behavior(TransactionBehavior::Immediate)
                .map_err(io::Error::other)?;
            let occupied_ids: BTreeSet<u64> = {
                let mut stmt = tx
                    .prepare("SELECT id FROM operations WHERE occupies=1")
                    .map_err(io::Error::other)?;
                let rows = stmt
                    .query_map([], |row| row.get::<_, i64>(0))
                    .map_err(io::Error::other)?;
                let mut ids = BTreeSet::new();
                for row in rows {
                    ids.insert(
                        u64::try_from(row.map_err(io::Error::other)?).map_err(io::Error::other)?,
                    );
                }
                ids
            };
            let pending_acquires: Vec<(i64, Vec<u8>)> = {
                let mut stmt = tx
                    .prepare(
                        "SELECT id, request FROM operations WHERE kind='acquire' AND occupies=0 AND outcome=?",
                    )
                    .map_err(io::Error::other)?;
                let rows = stmt
                    .query_map(params![&pending], |row| {
                        Ok((row.get::<_, i64>(0)?, row.get::<_, Vec<u8>>(1)?))
                    })
                    .map_err(io::Error::other)?;
                rows.collect::<Result<Vec<_>, _>>()
                    .map_err(io::Error::other)?
            };
            let interrupted_before_dispatch =
                serde_json::to_vec(&Outcome::Denied("interrupted before dispatch".into()))?;
            let interrupted_handoff =
                serde_json::to_vec(&Outcome::Denied(HANDOFF_INTERRUPTED.into()))?;
            for (id, bytes) in pending_acquires {
                let outcome = match serde_json::from_slice::<Request>(&bytes) {
                    Ok(Request::AcquireManualLocomotionHandoff { predecessor, .. })
                        if occupied_ids.contains(&predecessor.grant) =>
                    {
                        &interrupted_handoff
                    }
                    _ => &interrupted_before_dispatch,
                };
                tx.execute(
                    "UPDATE operations SET outcome=? WHERE id=? AND occupies=0 AND outcome=?",
                    params![outcome, id, &pending],
                )
                .map_err(io::Error::other)?;
            }
            tx.execute(
                "UPDATE operations SET outcome=? WHERE kind='submit' AND occupies=0 AND outcome=?",
                params![&interrupted_before_dispatch, &pending],
            )
            .map_err(io::Error::other)?;
            tx.commit().map_err(io::Error::other)?;
        }
        let cancel_resets = matches!(
            purpose,
            RecordUse::Motion {
                cancel_resets: true
            }
        );
        if cancel_resets {
            // The replacement Plant cannot finish a pending cancellation from an old world.
            let tx = db.transaction().map_err(io::Error::other)?;
            let mut statement = tx
                .prepare("SELECT id, request FROM operations WHERE kind='release' AND outcome=?")
                .map_err(io::Error::other)?;
            let pending = statement
                .query_map([pending], |row| {
                    Ok((row.get::<_, i64>(0)?, row.get::<_, Vec<u8>>(1)?))
                })
                .map_err(io::Error::other)?
                .collect::<Result<Vec<_>, _>>()
                .map_err(io::Error::other)?;
            drop(statement);
            let interrupted = SimulationResetOutcome::Unconfirmed {
                reason: "simulation reset was not verified before restart".into(),
            };
            tx.execute(
                "UPDATE operations SET outcome=? WHERE kind='simulation_reset' AND outcome=?",
                params![
                    serde_json::to_vec(&interrupted)?,
                    serde_json::to_vec(&SimulationResetOutcome::Pending)?
                ],
            )
            .map_err(io::Error::other)?;
            let denied = serde_json::to_vec(&Outcome::Denied(RESET_INTERRUPTED.into()))?;
            for (id, request) in pending {
                if matches!(
                    serde_json::from_slice(&request)?,
                    Request::Release {
                        target: ReleaseTarget::CancelLocomotion(_),
                        ..
                    }
                ) {
                    tx.execute(
                        "UPDATE operations SET outcome=? WHERE id=?",
                        params![denied, id],
                    )
                    .map_err(io::Error::other)?;
                }
            }
            tx.commit().map_err(io::Error::other)?;
        }
        // The WAL writer stays open while sessions are served. The original
        // read-only connection never inherits the writer's retry interval.
        reader
            .busy_timeout(Duration::ZERO)
            .map_err(io::Error::other)?;
        Ok(Self {
            reader: QueryLock::new(reader)?,
            db: Mutex::new(db),
            pending_releases,
            cancel_resets,
            slot_writers: QueryLock::new(BTreeSet::new())?,
            feed,
            waiters: Waiters::new()?,
            _exclusive: exclusive,
        })
    }

    pub fn occupied(&self) -> io::Result<Vec<OccupiedGrant>> {
        let db = self.db.lock().unwrap();
        let mut stmt = db
            .prepare("SELECT id,source,request,outcome,generation_fenced FROM operations WHERE occupies=1")
            .map_err(io::Error::other)?;
        let mut rows = stmt.query([]).map_err(io::Error::other)?;
        let mut found = Vec::new();
        while let Some(row) = rows.next().map_err(io::Error::other)? {
            found.push(OccupiedGrant {
                id: u64::try_from(row.get::<_, i64>(0).map_err(io::Error::other)?)
                    .map_err(io::Error::other)?,
                source: row.get(1).map_err(io::Error::other)?,
                request: serde_json::from_slice(
                    &row.get::<_, Vec<u8>>(2).map_err(io::Error::other)?,
                )?,
                outcome: serde_json::from_slice(
                    &row.get::<_, Vec<u8>>(3).map_err(io::Error::other)?,
                )?,
                generation_fenced: row.get(4).map_err(io::Error::other)?,
            });
        }
        Ok(found)
    }

    pub fn unconfirmed_simulation_reset(
        &self,
        grant: &OccupiedGrant,
        generation: u64,
    ) -> io::Result<bool> {
        if !self.cancel_resets || !grant.generation_fenced {
            return Ok(false);
        }
        self.read(None, |db| {
            let mut statement = db
                .prepare("SELECT request,outcome FROM operations WHERE source=? AND kind='release'")
                .map_err(io::Error::other)?;
            let mut rows = statement.query([&grant.source]).map_err(io::Error::other)?;
            while let Some(row) = rows.next().map_err(io::Error::other)? {
                let request: Request =
                    serde_json::from_slice(&row.get::<_, Vec<u8>>(0).map_err(io::Error::other)?)?;
                if !matches!(request, Request::Release {
                    target: ReleaseTarget::CancelLocomotion(target), ..
                } if target == grant.id)
                {
                    continue;
                }
                let outcome =
                    serde_json::from_slice(&row.get::<_, Vec<u8>>(1).map_err(io::Error::other)?)?;
                if matches!(&outcome, Outcome::Denied(reason) if reason == RESET_INTERRUPTED)
                    || matches!(outcome, Outcome::Closed {
                        handed_back: false, device_generation: Some(value), ..
                    } if value == generation)
                {
                    return Ok(true);
                }
            }
            Ok(false)
        })
    }

    pub fn retire_simulation_occupancy(&self, grant: u64, cutoff: Instant) -> io::Result<bool> {
        let grant = i64::try_from(grant).map_err(io::Error::other)?;
        let mut db = self.db.lock().unwrap();
        let Some(budget) = cutoff.checked_duration_since(Instant::now()) else {
            return Ok(false);
        };
        let timeout_ms: i64 = db
            .query_row("PRAGMA busy_timeout", [], |row| row.get(0))
            .map_err(io::Error::other)?;
        let timeout = Duration::from_millis(u64::try_from(timeout_ms).map_err(io::Error::other)?);
        db.busy_timeout(budget.min(timeout))
            .map_err(io::Error::other)?;
        let result = (|| {
            let tx = db
                .transaction_with_behavior(TransactionBehavior::Immediate)
                .map_err(io::Error::other)?;
            if Instant::now() >= cutoff {
                return Ok(false);
            }
            let changed = tx.execute(
            "UPDATE operations SET occupies=0 WHERE id=? AND kind='acquire' AND occupies=1 AND generation_fenced=1",
            [grant],
            ).map_err(io::Error::other)?;
            if changed != 1 {
                return Err(io::Error::other("missing fenced simulation occupancy"));
            }
            if Instant::now() >= cutoff {
                return Ok(false);
            }
            tx.commit().map_err(io::Error::other)?;
            Ok(true)
        })();
        db.busy_timeout(timeout).map_err(io::Error::other)?;
        result
    }

    pub fn register(&self, source: &str, op: Operation, request: &Request) -> io::Result<Entry> {
        let body = serde_json::to_vec(request)?;
        let db = self.db.lock().unwrap();
        if let Some(stored) = operation(&db, source, op)? {
            drop(db);
            let outcome = if stored.request == body {
                self.project_plan(
                    stored.id,
                    Some(&stored.request),
                    serde_json::from_slice(&stored.outcome)?,
                    None,
                )?
            } else {
                Outcome::Conflict
            };
            return Ok(Entry::Known(Box::new(outcome)));
        }
        db.execute(
            "INSERT INTO operations(source,kind,number,request,outcome) VALUES(?,?,?,?,?)",
            params![
                source,
                kind(op.kind),
                op.number.to_string(),
                body,
                serde_json::to_vec(&Outcome::Pending)?
            ],
        )
        .map_err(io::Error::other)?;
        Ok(Entry::New(db.last_insert_rowid() as u64))
    }
    pub fn find(
        &self,
        source: &str,
        op: Operation,
        repeat: Option<&Request>,
    ) -> io::Result<Option<(u64, Outcome)>> {
        self.lookup(source, op, repeat, None)
    }

    pub(super) fn lookup(
        &self,
        source: &str,
        op: Operation,
        repeat: Option<&Request>,
        readback: Option<&Readback<'_>>,
    ) -> io::Result<Option<(u64, Outcome)>> {
        let (id, stored, outcome) = {
            let db = self.reader.read(readback)?;
            // A pending Release and its referenced acquisition must come from
            // one read snapshot, even if the writer commits during projection.
            let _snapshot = (op.kind == OperationKind::Release)
                .then(|| db.unchecked_transaction())
                .transpose()
                .map_err(io::Error::other)?;
            let Some(stored) = operation(&db, source, op)? else {
                return Ok(None);
            };
            let id = u64::try_from(stored.id).map_err(io::Error::other)?;
            if let Some(request) = repeat
                && stored.request != serde_json::to_vec(request)?
            {
                return Ok(Some((id, Outcome::Conflict)));
            }
            let outcome = serde_json::from_slice(&stored.outcome)?;
            if op.kind == OperationKind::Release {
                let outcome = if outcome == Outcome::Pending {
                    self.project_pending_release(
                        &db,
                        source,
                        &serde_json::from_slice(&stored.request)?,
                    )?
                } else {
                    outcome
                };
                return Ok(Some((id, outcome)));
            }
            (id, stored, outcome)
        };
        let outcome = self.project_plan(stored.id, Some(&stored.request), outcome, readback)?;
        Ok(Some((id, outcome)))
    }

    pub(crate) fn read<T>(
        &self,
        readback: Option<&Readback<'_>>,
        lookup: impl FnOnce(&Connection) -> io::Result<T>,
    ) -> io::Result<T> {
        let db = self.reader.read(readback)?;
        lookup(&db)
    }

    fn project_plan(
        &self,
        id: i64,
        request: Option<&[u8]>,
        outcome: Outcome,
        readback: Option<&Readback<'_>>,
    ) -> io::Result<Outcome> {
        let transition_grant = || -> io::Result<Option<u64>> {
            let Some(request) = request else {
                return Ok(None);
            };
            Ok(match serde_json::from_slice(request)? {
                Request::Submit {
                    grant,
                    command: Command::SelectTransition { .. },
                    ..
                } => Some(grant),
                _ => None,
            })
        };
        let (grant, manual) = match &outcome {
            Outcome::WalkPlanScheduled(grid) => (grid.grant, false),
            Outcome::ManualMotionUnconfirmed { grant, .. } => (*grant, true),
            Outcome::ManualMotionAdopted(_) => {
                let Some(grant) = transition_grant()? else {
                    return Ok(outcome);
                };
                (grant, false)
            }
            _ => return Ok(outcome),
        };
        if self.slot_writers.read(readback)?.contains(&grant) {
            return Ok(if manual { Outcome::Pending } else { outcome });
        }
        // The writer may have finished after the first read. Acquire its
        // durable terminal value before declaring closure unconfirmed.
        let stored: Vec<u8> = self.read(readback, |db| {
            db.query_row("SELECT outcome FROM operations WHERE id=?", [id], |row| {
                row.get(0)
            })
            .map_err(io::Error::other)
        })?;
        let current = serde_json::from_slice(&stored)?;
        Ok(match current {
            Outcome::WalkPlanScheduled(grid) => Outcome::WalkPlanUnconfirmed(grid),
            Outcome::ManualMotionAdopted(first) if transition_grant()?.is_some() => {
                Outcome::ManualMotionUnconfirmed {
                    grant,
                    first_adoption: Some(first),
                }
            }
            terminal => terminal,
        })
    }

    fn project_pending_release(
        &self,
        db: &Connection,
        source: &str,
        request: &Request,
    ) -> io::Result<Outcome> {
        if let Request::Release { target, .. } = request
            && !self.is_simulation_reset(target)
            && let Some(row) = Self::grant_row(db, source, target)?
        {
            if let Some(retired) = row.retired_handoff(self.cancel_resets) {
                return Ok(retired);
            }
            if matches!(
                row.outcome,
                Outcome::Closed {
                    handed_back: true,
                    ..
                } | Outcome::ManualLocomotionTransferred { .. }
                    | Outcome::Denied(_)
            ) {
                return Ok(row.outcome);
            }
        }
        Ok(Outcome::Pending)
    }

    fn is_simulation_reset(&self, target: &ReleaseTarget) -> bool {
        self.cancel_resets && matches!(target, ReleaseTarget::CancelLocomotion(_))
    }
    pub fn grant(
        &self,
        source: &str,
        target: &onboard_robot_control_sdk::ReleaseTarget,
    ) -> io::Result<Option<(u64, Outcome)>> {
        Ok(self
            .read(None, |db| Self::grant_row(db, source, target))?
            .map(|row| (row.id, row.outcome)))
    }

    /// A caller that has lost the gate can only report the original close.
    pub fn closed_or_pending(&self, source: &str, grant: u64) -> io::Result<Outcome> {
        let Some(row) = self.read(None, |db| {
            Self::grant_row(db, source, &ReleaseTarget::Grant(grant))
        })?
        else {
            return Ok(Outcome::NotFound);
        };
        Ok(row
            .retired_handoff(self.cancel_resets)
            .unwrap_or(match row.outcome {
                Outcome::Granted { .. } | Outcome::ManualLocomotionGranted { .. } => {
                    Outcome::Pending
                }
                outcome => outcome,
            }))
    }

    fn grant_row(
        db: &Connection,
        source: &str,
        target: &ReleaseTarget,
    ) -> io::Result<Option<GrantRow>> {
        use rusqlite::types::Value;
        let (sql, key) = match target {
            ReleaseTarget::Application(number) => (
                "SELECT id,outcome,occupies,generation_fenced FROM operations WHERE source=? AND kind='acquire' AND number=?",
                Value::Text(number.to_string()),
            ),
            ReleaseTarget::Grant(id) | ReleaseTarget::CancelLocomotion(id) => {
                let Ok(id) = i64::try_from(*id) else {
                    return Ok(None);
                };
                (
                    "SELECT id,outcome,occupies,generation_fenced FROM operations WHERE source=? AND kind='acquire' AND id=?",
                    Value::Integer(id),
                )
            }
        };
        // Occupancy and fencing qualify only the outcome in the same WAL snapshot.
        let stored = db
            .query_row(sql, params![source, key], |row| {
                Ok((
                    row.get::<_, i64>(0)?,
                    row.get::<_, Vec<u8>>(1)?,
                    row.get::<_, bool>(2)?,
                    row.get::<_, bool>(3)?,
                ))
            })
            .optional()
            .map_err(io::Error::other)?;
        stored
            .map(|(id, bytes, occupied, fenced)| {
                Ok(GrantRow {
                    id: u64::try_from(id).map_err(io::Error::other)?,
                    outcome: serde_json::from_slice(&bytes)?,
                    occupied,
                    fenced,
                })
            })
            .transpose()
    }

    pub fn grant_request(&self, source: &str, grant: u64) -> io::Result<Option<Request>> {
        let Ok(key) = i64::try_from(grant) else {
            return Ok(None);
        };
        let Some(bytes) = self
            .reader
            .lock()
            .unwrap()
            .query_row(
                "SELECT request FROM operations WHERE kind='acquire' AND source=? AND id=?",
                params![source, key],
                |row| row.get::<_, Vec<u8>>(0),
            )
            .optional()
            .map_err(io::Error::other)?
        else {
            return Ok(None);
        };
        Ok(Some(serde_json::from_slice(&bytes)?))
    }

    pub fn failed_cancel(&self, source: &str, grant: u64, generation: u64) -> io::Result<bool> {
        self.read(None, |db| {
            let mut query = db
                .prepare_cached(
                    "SELECT request,outcome FROM operations
                     WHERE source=? AND kind='release' ORDER BY id DESC",
                )
                .map_err(io::Error::other)?;
            let mut releases = query.query([source]).map_err(io::Error::other)?;
            while let Some(release) = releases.next().map_err(io::Error::other)? {
                let request: Vec<u8> = release.get(0).map_err(io::Error::other)?;
                if matches!(
                    serde_json::from_slice(&request)?,
                    Request::Release { target: ReleaseTarget::CancelLocomotion(id), .. } if id == grant
                ) {
                    let receipt: Vec<u8> = release.get(1).map_err(io::Error::other)?;
                    return Ok(matches!(
                        serde_json::from_slice(&receipt)?,
                        Outcome::Closed {
                            grant: id, device_generation: Some(device), handed_back: false, ..
                        } if id == grant && device == generation
                    ));
                }
            }
            Ok(false)
        })
    }

    /// Order the live gate reservation against withdrawal of the registered application.
    /// The selector only changes the gate; it does not perform storage or device I/O.
    pub fn select_unclaimed<T>(
        &self,
        grant: u64,
        select: impl FnOnce() -> T,
    ) -> io::Result<Option<T>> {
        let db = self.db.lock().unwrap();
        let pending: bool = db
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM operations WHERE id=? AND outcome=? AND occupies=0)",
                params![grant as i64, serde_json::to_vec(&Outcome::Pending)?],
                |row| row.get(0),
            )
            .map_err(io::Error::other)?;
        Ok(pending.then(select))
    }

    pub fn occupy(&self, grant: u64) -> io::Result<bool> {
        let changed = self
            .db
            .lock()
            .unwrap()
            .execute(
                "UPDATE operations SET occupies=1 WHERE id=? AND outcome=? AND occupies=0",
                params![grant as i64, serde_json::to_vec(&Outcome::Pending)?],
            )
            .map_err(io::Error::other)?;
        Ok(changed == 1)
    }

    pub(crate) fn write_powered_transfer(
        tx: &rusqlite::Transaction<'_>,
        receipt: &Outcome,
    ) -> io::Result<()> {
        let Outcome::ManualLocomotionTransferred {
            grant,
            successor_grant,
            ..
        } = receipt
        else {
            return Err(invalid("expected a powered transfer receipt"));
        };
        let grant = i64::try_from(*grant).map_err(io::Error::other)?;
        let successor_grant = i64::try_from(*successor_grant).map_err(io::Error::other)?;
        let bytes = serde_json::to_vec(receipt)?;
        let old = tx.execute(
            "UPDATE operations SET outcome=?,occupies=0,generation_fenced=1 WHERE id=? AND kind='acquire' AND occupies=1",
            params![bytes, grant],
        ).map_err(io::Error::other)?;
        if old == 0 {
            let committed = tx.query_row(
                "SELECT EXISTS(SELECT 1 FROM operations WHERE id=? AND kind='acquire' AND outcome=? AND occupies=0 AND generation_fenced=1)",
                params![grant, bytes], |row| row.get::<_, bool>(0),
            ).map_err(io::Error::other)?;
            return if committed {
                Ok(())
            } else {
                Err(invalid("powered handoff lost its predecessor receipt"))
            };
        }
        let new = tx.execute(
            "UPDATE operations SET occupies=1 WHERE id=? AND kind='acquire' AND outcome=? AND occupies=0",
            params![successor_grant, serde_json::to_vec(&Outcome::Pending)?],
        ).map_err(io::Error::other)?;
        if new != 1 {
            return Err(invalid("powered handoff lost its successor reservation"));
        }
        Ok(())
    }

    /// Return `true` when an `AcquireManualLocomotionHandoff` referencing
    /// `predecessor_grant` was interrupted during startup recovery while the
    /// predecessor still occupied the ledger (including if the host crashed
    /// between physical `retag()` and SQLite `transfer_powered_occupancy()`).
    pub(crate) fn has_interrupted_handoff(&self, predecessor_grant: u64) -> io::Result<bool> {
        let db = self.db.lock().unwrap();
        let denied = serde_json::to_vec(&Outcome::Denied(HANDOFF_INTERRUPTED.into()))?;
        let mut stmt = db
            .prepare(
                "SELECT request FROM operations WHERE kind='acquire' AND occupies=0 AND outcome=?",
            )
            .map_err(io::Error::other)?;
        let mut rows = stmt.query(params![&denied]).map_err(io::Error::other)?;
        while let Some(row) = rows.next().map_err(io::Error::other)? {
            let bytes: Vec<u8> = row.get(0).map_err(io::Error::other)?;
            if let Ok(Request::AcquireManualLocomotionHandoff { predecessor, .. }) =
                serde_json::from_slice::<Request>(&bytes)
                && predecessor.grant == predecessor_grant
            {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Recover the transferred successor generation from the predecessor's durable
    /// `ManualLocomotionTransferred` receipt if the host crashed between
    /// `transfer_powered_occupancy()` and `publish_grant()`.
    pub(crate) fn transferred_generation(
        &self,
        predecessor_grant: u64,
        successor_grant: u64,
    ) -> io::Result<Option<u64>> {
        let Ok(key) = i64::try_from(predecessor_grant) else {
            return Ok(None);
        };
        let db = self.db.lock().unwrap();
        let Some(bytes) = db
            .query_row(
                "SELECT outcome FROM operations WHERE id=? AND kind='acquire'",
                params![key],
                |row| row.get::<_, Vec<u8>>(0),
            )
            .optional()
            .map_err(io::Error::other)?
        else {
            return Ok(None);
        };
        Ok(match serde_json::from_slice::<Outcome>(&bytes)? {
            Outcome::ManualLocomotionTransferred {
                grant,
                successor_grant: recorded_successor,
                successor_generation,
                ..
            } if grant == predecessor_grant && recorded_successor == successor_grant => {
                Some(successor_generation)
            }
            _ => None,
        })
    }

    pub fn publish_grant(&self, grant: u64, outcome: &Outcome) -> io::Result<bool> {
        let changed = self
            .db
            .lock()
            .unwrap()
            .execute(
                "UPDATE operations SET outcome=? WHERE id=? AND occupies=1 AND outcome=?",
                params![
                    serde_json::to_vec(outcome)?,
                    grant as i64,
                    serde_json::to_vec(&Outcome::Pending)?
                ],
            )
            .map_err(io::Error::other)?;
        Ok(changed == 1)
    }
    pub fn finish_unclaimed(
        &self,
        grant: u64,
        outcome: &Outcome,
        before_settle: impl FnOnce() -> bool,
    ) -> io::Result<bool> {
        // Use the same DB -> gate order as select_unclaimed. A withdrawal
        // invalidates a reserved transfer before a new device tag can be committed.
        let db = self.db.lock().unwrap();
        if !before_settle() {
            return Ok(false);
        }
        let changed = db
            .execute(
                "UPDATE operations SET outcome=? WHERE id=? AND outcome=? AND occupies=0",
                params![
                    serde_json::to_vec(outcome)?,
                    grant as i64,
                    serde_json::to_vec(&Outcome::Pending)?
                ],
            )
            .map_err(io::Error::other)?;
        drop(db);
        if changed == 1 {
            self.waiters.changed();
        }
        Ok(changed == 1)
    }
    /// Publish a release and any physical handoff together before admitting a successor.
    /// During recovery, `preserve_grant_receipt` closes pending releases without
    /// replacing the previously recorded evidence or occupancy of the grant.
    pub fn settle(
        &self,
        release: Option<(&str, &Request)>,
        outcome: &Outcome,
        grant: Option<GrantSettlement>,
        preserve_grant_receipt: bool,
    ) -> io::Result<()> {
        if release.is_none() && grant.is_none() {
            return Ok(());
        }
        let mut db = self.db.lock().unwrap();
        self.commit_settlement(
            &mut db,
            release,
            outcome,
            grant,
            preserve_grant_receipt,
            None,
        )?;
        drop(db);
        self.waiters.changed();
        Ok(())
    }

    /// Select the current physical evidence in writer order, without holding the
    /// authority lock through a transaction or its commit.
    pub fn settle_current(
        &self,
        release: Option<(&str, &Request)>,
        transfer: Option<&Outcome>,
        select: impl FnOnce() -> (Arc<Outcome>, Option<GrantSettlement>),
        completed: impl FnOnce(&Arc<Outcome>, Option<bool>, bool, Option<(u64, u64)>),
    ) -> io::Result<Arc<Outcome>> {
        let mut db = self.db.lock().unwrap();
        let (outcome, grant) = select();
        if release.is_none() && grant.is_none() && transfer.is_none() {
            return Ok(outcome);
        }
        let stored_fence = grant.as_ref().map(|grant| grant.generation_fenced);
        let stored = self.commit_settlement(&mut db, release, &outcome, grant, false, transfer);
        // Advance the same grant in writer order after commit, before
        // another caller can select that evidence for a second update.
        completed(
            &outcome,
            stored_fence,
            stored.is_ok(),
            stored.as_ref().ok().copied().flatten(),
        );
        drop(db);
        if stored.is_ok() {
            self.waiters.changed();
        }
        stored.map(|_| outcome)
    }

    fn commit_settlement(
        &self,
        db: &mut Connection,
        release: Option<(&str, &Request)>,
        outcome: &Outcome,
        grant: Option<GrantSettlement>,
        preserve_grant_receipt: bool,
        transfer: Option<&Outcome>,
    ) -> io::Result<Option<(u64, u64)>> {
        // Acquire the writer before reading the grant so a competing writer
        // cannot turn a deferred read-to-write upgrade into an immediate BUSY.
        let tx = db
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(io::Error::other)?;
        // Release may protect the new physical generation before Acquire reaches
        // its ledger writer. Commit the same transfer and protection atomically.
        if let Some(receipt) = transfer {
            Self::write_powered_transfer(&tx, receipt)?;
        }
        let bytes = serde_json::to_vec(outcome)?;
        let observed = self.feed.receives_receipts();
        let mut releases = Vec::new();
        let mut cancelled = None;
        if let Some((source, request)) = release {
            let Request::Release { number, target } = request else {
                unreachable!()
            };
            let projected;
            let receipt = if outcome == &Outcome::Pending {
                projected = self.project_pending_release(&tx, source, request)?;
                &projected
            } else {
                outcome
            };
            cancelled = Self::confirmed_cancel(target, receipt);
            let request_bytes = serde_json::to_vec(request)?;
            let receipt_bytes = serde_json::to_vec(receipt)?;
            let updated = if self.is_simulation_reset(target) && *receipt != Outcome::Pending {
                tx.query_row(
                    "UPDATE operations SET outcome=? WHERE source=? AND kind='release' AND number=? AND request=? AND outcome=? RETURNING id",
                    params![&receipt_bytes, source, number.to_string(), &request_bytes, serde_json::to_vec(&Outcome::Pending)?],
                    |row| row.get(0),
                )
                .optional()
                .map_err(io::Error::other)?
            } else {
                None
            };
            let id = if let Some(id) = updated {
                id
            } else {
                tx.execute(
                    "INSERT INTO operations(source,kind,number,request,outcome) VALUES(?,'release',?,?,?)",
                    params![source, number.to_string(), request_bytes, receipt_bytes],
                ).map_err(io::Error::other)?;
                tx.last_insert_rowid()
            };
            if observed {
                releases.push(id);
            }
        }
        if outcome == &Outcome::Pending
            && let Some(GrantSettlement {
                id,
                generation_fenced: true,
            }) = &grant
        {
            // Keep a confirmed fence across restart, even if fresh stopped
            // evidence contended. Leave the original grant and releases open.
            tx.execute(
                "UPDATE operations SET generation_fenced=1 WHERE id=? AND occupies=1",
                [i64::try_from(*id).map_err(io::Error::other)?],
            )
            .map_err(io::Error::other)?;
        }
        if let Some(GrantSettlement {
            id,
            generation_fenced,
        }) = grant
            && outcome != &Outcome::Pending
        {
            let occupied = match outcome {
                Outcome::Closed { handed_back, .. } => !handed_back,
                Outcome::Denied(_) => false,
                _ => return Err(io::Error::other("invalid grant settlement")),
            };
            // A release already associated with this close keeps its first terminal result,
            // even when a later release obtains new physical handoff evidence.
            let (source, application): (String, String) = tx
                .query_row(
                    "SELECT source,number FROM operations WHERE id=? AND kind='acquire'",
                    [i64::try_from(id).map_err(io::Error::other)?],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )
                .map_err(io::Error::other)?;
            let application: u64 = application.parse().map_err(io::Error::other)?;
            let mut pending = tx
                .prepare_cached(&self.pending_releases)
                .map_err(io::Error::other)?;
            let pending_ids = pending
                .query_map([source], |r| {
                    Ok((r.get::<_, i64>(0)?, r.get::<_, Vec<u8>>(1)?))
                })
                .map_err(io::Error::other)?
                .collect::<Result<Vec<_>, _>>()
                .map_err(io::Error::other)?;
            for (release_id, body) in pending_ids {
                let Request::Release { target, .. } = serde_json::from_slice(&body)? else {
                    return Err(io::Error::other("invalid pending release record"));
                };
                if self.is_simulation_reset(&target) {
                    continue;
                }
                if target == ReleaseTarget::Grant(id)
                    || target == ReleaseTarget::CancelLocomotion(id)
                    || target == ReleaseTarget::Application(application)
                {
                    cancelled = cancelled.or_else(|| Self::confirmed_cancel(&target, outcome));
                    tx.execute(
                        "UPDATE operations SET outcome=? WHERE id=?",
                        params![bytes, release_id],
                    )
                    .map_err(io::Error::other)?;
                    if observed {
                        releases.push(release_id);
                    }
                }
            }
            if !preserve_grant_receipt {
                let n = tx
                    .execute(
                        "UPDATE operations SET outcome=?,occupies=?,generation_fenced=MAX(generation_fenced,?) WHERE id=?",
                        params![
                            bytes,
                            occupied,
                            generation_fenced,
                            i64::try_from(id).map_err(io::Error::other)?
                        ],
                    )
                    .map_err(io::Error::other)?;
                if n != 1 {
                    return Err(io::Error::other("missing original grant"));
                }
            }
        }
        tx.commit().map_err(io::Error::other)?;
        for release in releases {
            self.publish_saved(db, release, OperationKind::Release, None);
        }
        Ok(cancelled)
    }

    fn confirmed_cancel(target: &ReleaseTarget, outcome: &Outcome) -> Option<(u64, u64)> {
        match (target, outcome) {
            (
                ReleaseTarget::CancelLocomotion(target),
                Outcome::Closed {
                    grant,
                    device_generation: Some(generation),
                    handed_back: true,
                    ..
                },
            ) if target == grant => Some((*grant, *generation)),
            _ => None,
        }
    }
    pub fn begin_slots(&self, grant: u64) {
        self.slot_writers.lock().unwrap().insert(grant);
    }
    pub fn finish_slots(&self, grant: u64, changes_projection: bool) {
        let removed = self.slot_writers.lock().unwrap().remove(&grant);
        if removed && changes_projection {
            // Ending the writer exposes unconfirmed originals whose
            // terminal outcomes have not been committed.
            self.waiters.changed();
        }
    }
    pub fn slots_idle(&self) -> bool {
        self.slot_writers.lock().unwrap().is_empty()
    }
    pub fn save_slot(&self, operation: u64, offset: u32, outcome: &Outcome) -> io::Result<()> {
        let db = self.db.lock().unwrap();
        db.execute(
            "INSERT INTO slots(operation,offset,outcome) VALUES(?,?,?)",
            params![operation as i64, offset, serde_json::to_vec(outcome)?],
        )
        .map_err(io::Error::other)?;
        self.publish_saved(
            &db,
            operation as i64,
            OperationKind::Slot(offset),
            Some(outcome),
        );
        Ok(())
    }
    pub fn slot(&self, grant: u64, operation: u64, offset: u32) -> io::Result<Option<Outcome>> {
        // Sample the writer before the ledger. A writer that has already
        // finished cannot later commit an outcome absent from this lookup.
        let pending = self.slot_writers.lock().unwrap().contains(&grant);
        let data = self
            .reader
            .lock()
            .unwrap()
            .query_row(
                "SELECT outcome FROM slots WHERE operation=? AND offset=?",
                params![operation as i64, offset],
                |r| r.get::<_, Vec<u8>>(0),
            )
            .optional()
            .map_err(io::Error::other)?;
        match data {
            Some(bytes) => Ok(Some(serde_json::from_slice(&bytes)?)),
            None => Ok(pending.then_some(Outcome::Pending)),
        }
    }
    pub fn save_submission(&self, id: u64, outcome: &Outcome, finalized: bool) -> io::Result<()> {
        self.write_submission(id, outcome, finalized, serde_json::to_vec(outcome)?)
    }

    pub(super) fn save_manual_end(
        &self,
        id: u64,
        outcome: &Outcome,
        diagnostic: serde_json::Value,
    ) -> io::Result<()> {
        let mut stored = serde_json::to_value(outcome)?;
        let end = stored
            .get_mut("ManualMotionEnded")
            .and_then(serde_json::Value::as_object_mut)
            .ok_or_else(|| io::Error::other("cycle failure requires the original manual end"))?;
        // Keep the diagnostic on the same durable Submit row. Public Query
        // still decodes the outcome and exposes only its existing SDK fields.
        end.insert("cycle_failure".into(), diagnostic);
        self.write_submission(id, outcome, true, serde_json::to_vec(&stored)?)
    }

    fn write_submission(
        &self,
        id: u64,
        outcome: &Outcome,
        finalized: bool,
        encoded: Vec<u8>,
    ) -> io::Result<()> {
        let db = self.db.lock().unwrap();
        let id = i64::try_from(id).map_err(io::Error::other)?;
        if db
            .execute(
                "UPDATE operations SET outcome=? WHERE id=? AND kind='submit'",
                params![encoded, id],
            )
            .map_err(io::Error::other)?
            != 1
        {
            return Err(io::Error::other("missing original operation"));
        }
        if finalized {
            self.publish_saved(&db, id, OperationKind::Submit, Some(outcome));
        }
        drop(db);
        self.waiters.changed();
        Ok(())
    }

    pub fn publish_plan(
        &self,
        id: u64,
        unconfirmed: &Outcome,
        grid: WalkGrid,
    ) -> io::Result<Outcome> {
        let db = self.db.lock().unwrap();
        let id = i64::try_from(id).map_err(io::Error::other)?;
        let outcome = Outcome::WalkPlanScheduled(grid);
        let updated = db
            .execute(
                "UPDATE operations SET outcome=? WHERE id=? AND kind='submit' AND outcome=?",
                params![
                    serde_json::to_vec(&outcome)?,
                    id,
                    serde_json::to_vec(unconfirmed)?
                ],
            )
            .map_err(io::Error::other)?;
        if updated == 1 {
            self.publish_saved(&db, id, OperationKind::Submit, Some(&outcome));
            drop(db);
            self.waiters.changed();
            return self.project_plan(id, None, outcome, None);
        }
        // The slot writer may have finished before publication was persisted.
        let stored: Vec<u8> = db
            .query_row(
                "SELECT outcome FROM operations WHERE id=? AND kind='submit'",
                [id],
                |row| row.get(0),
            )
            .map_err(io::Error::other)?;
        let stored = serde_json::from_slice(&stored)?;
        match stored {
            Outcome::WalkPlanFinished { .. } => Ok(stored),
            _ => Err(io::Error::other("unexpected original Walk plan state")),
        }
    }

    fn publish_saved(
        &self,
        db: &Connection,
        id: i64,
        kind: OperationKind,
        known: Option<&Outcome>,
    ) {
        if !self.feed.receives_receipts() {
            return;
        }
        let event = db
            .query_row(
                "SELECT source,number,CASE WHEN ?2 THEN outcome END FROM operations WHERE id=?1",
                params![id, known.is_none()],
                |row| {
                    Ok((
                        row.get(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, Option<Vec<u8>>>(2)?,
                    ))
                },
            )
            .ok()
            .and_then(|(source, number, bytes)| {
                let outcome = known
                    .cloned()
                    .or_else(|| serde_json::from_slice(bytes.as_deref()?).ok())?;
                Some((
                    source,
                    Operation {
                        kind,
                        number: number.parse().ok()?,
                    },
                    outcome,
                ))
            });
        if !matches!(&event, Some((_, _, Outcome::Pending))) {
            self.feed.receipt(event);
        }
    }
}

#[cfg(all(test, feature = "simulation"))]
#[test]
fn successor_protection_and_powered_transfer_share_one_durable_occupancy() {
    use onboard_robot_control_sdk::LocomotionPredecessor;
    for transfer_first in [false, true] {
        for handed_back in [false, true] {
            let dir = std::env::temp_dir().join(format!(
                "rc-transfer-{}-{}-{transfer_first}-{handed_back}",
                std::process::id(),
                onboard_robot_control_sdk::monotonic_ns()
            ));
            std::fs::create_dir(&dir).unwrap();
            let record = Record::open(
                &dir.join("ledger"),
                Arc::new(Feed::new(0).unwrap()),
                RecordUse::Motion {
                    cancel_resets: true,
                },
            )
            .unwrap();
            let until = BootTime {
                boot: "test".into(),
                ns: 1000,
            };
            let register = |source, request| {
                let op = Operation {
                    kind: OperationKind::Acquire,
                    number: 2,
                };
                let Entry::New(id) = record.register(source, op, &request).unwrap() else {
                    panic!("Expected new application")
                };
                id
            };
            let old = register(
                "prior",
                Request::AcquireManualLocomotion {
                    number: 2,
                    binding: "world".into(),
                    modes: vec!["lower".into()],
                    resources: vec!["hip".into()],
                    until: until.clone(),
                },
            );
            assert!(record.occupy(old).unwrap());
            assert!(
                record
                    .publish_grant(
                        old,
                        &Outcome::ManualLocomotionGranted {
                            grant: old,
                            device_generation: 100,
                            binding: "world".into(),
                            mode: "lower".into(),
                            resources: vec!["hip".into()],
                        }
                    )
                    .unwrap()
            );
            let next = register(
                "receiver",
                Request::AcquireManualLocomotionHandoff {
                    number: 2,
                    binding: "world".into(),
                    modes: vec!["walk".into()],
                    resources: vec!["hip".into()],
                    until,
                    predecessor: LocomotionPredecessor {
                        grant: old,
                        device_generation: 100,
                    },
                },
            );
            let receipt = Outcome::ManualLocomotionTransferred {
                grant: old,
                device_generation: 100,
                successor_grant: next,
                successor_generation: 101,
            };
            let release = Request::Release {
                number: 3,
                target: ReleaseTarget::Application(2),
            };
            let closed = Outcome::Closed {
                grant: next,
                device_generation: Some(101),
                handed_back,
                world_reset_verified: false,
                evidence: "Measured stop".into(),
            };
            // The old owner was captured before the transfer. Its Release
            // is allowed to finish on either side of the durable exchange.
            let prior_op = Operation {
                kind: OperationKind::Release,
                number: 3,
            };
            let prior_release = || {
                let outcome = record.closed_or_pending("prior", old).unwrap();
                record
                    .settle(Some(("prior", &release)), &outcome, None, false)
                    .unwrap();
                outcome
            };
            if !transfer_first {
                assert_eq!(prior_release(), Outcome::Pending);
                assert_eq!(
                    record
                        .find("prior", prior_op, Some(&release))
                        .unwrap()
                        .unwrap()
                        .1,
                    Outcome::Pending
                );
            }
            {
                let db = record.db.lock().unwrap();
                db.execute_batch(
                    "CREATE TRIGGER fail_claim BEFORE UPDATE OF occupies ON operations
                     WHEN NEW.occupies=1 BEGIN SELECT RAISE(ABORT,'test writer failure'); END;",
                )
                .unwrap();
            }
            let settle_receiver = |expected_durable| {
                record.settle_current(
                    Some(("receiver", &release)),
                    Some(&receipt),
                    || {
                        (
                            Arc::new(closed.clone()),
                            Some(GrantSettlement {
                                id: next,
                                generation_fenced: true,
                            }),
                        )
                    },
                    |_, _, durable, _| assert_eq!(durable, expected_durable),
                )
            };
            assert!(record.transfer_powered_occupancy(&receipt).is_err());
            assert!(settle_receiver(false).is_err());
            assert!(
                record
                    .find("receiver", prior_op, Some(&release))
                    .unwrap()
                    .is_none()
            );
            assert_eq!(
                record
                    .occupied()
                    .unwrap()
                    .iter()
                    .map(|o| o.id)
                    .collect::<Vec<_>>(),
                [old]
            );
            assert_eq!(
                record
                    .grant("receiver", &ReleaseTarget::Application(2))
                    .unwrap(),
                Some((next, Outcome::Pending))
            );
            record
                .db
                .lock()
                .unwrap()
                .execute_batch("DROP TRIGGER fail_claim")
                .unwrap();
            if transfer_first {
                // A joiner may own the transfer receipt while the physical
                // protection still belongs to another worker.
                record
                    .settle_current(
                        None,
                        Some(&receipt),
                        || (Arc::new(Outcome::Pending), None),
                        |_, _, durable, _| assert!(durable),
                    )
                    .unwrap();
                assert_eq!(prior_release(), receipt);
                settle_receiver(true).unwrap();
            } else {
                let db = record.reader.lock().unwrap();
                let snapshot = db.unchecked_transaction().unwrap();
                let stored = operation(&snapshot, "prior", prior_op).unwrap().unwrap();
                assert_eq!(
                    serde_json::from_slice::<Outcome>(&stored.outcome).unwrap(),
                    Outcome::Pending
                );
                settle_receiver(true).unwrap();
                assert_eq!(
                    record
                        .project_pending_release(&snapshot, "prior", &release)
                        .unwrap(),
                    Outcome::Pending
                );
                snapshot.commit().unwrap();
            }
            let check = || {
                let original = ReleaseTarget::Application(2);
                assert_eq!(
                    record
                        .find("prior", prior_op, Some(&release))
                        .unwrap()
                        .unwrap()
                        .1,
                    receipt
                );
                assert_eq!(
                    record.grant("prior", &original).unwrap(),
                    Some((old, receipt.clone()))
                );
                assert_eq!(
                    record.grant("receiver", &original).unwrap(),
                    Some((next, closed.clone()))
                );
                let occupied: Vec<_> = record
                    .occupied()
                    .unwrap()
                    .iter()
                    .map(|row| row.id)
                    .collect();
                assert_eq!(occupied, if handed_back { vec![] } else { vec![next] });
                let op = Operation {
                    kind: OperationKind::Release,
                    number: 3,
                };
                assert_eq!(
                    record
                        .find("receiver", op, Some(&release))
                        .unwrap()
                        .unwrap()
                        .1,
                    closed
                );
            };
            check();
            record.transfer_powered_occupancy(&receipt).unwrap();
            check();
            assert_eq!(record.closed_or_pending("prior", old).unwrap(), receipt);
            if !handed_back {
                assert_eq!(record.closed_or_pending("receiver", next).unwrap(), closed);
                assert!(
                    record
                        .retire_simulation_occupancy(next, Instant::now() + Duration::from_secs(1))
                        .unwrap()
                );
                let retired = Outcome::Closed {
                    grant: next,
                    device_generation: Some(101),
                    handed_back: false,
                    world_reset_verified: false,
                    evidence: "original simulation world retired without confirmed handback".into(),
                };
                assert_eq!(record.closed_or_pending("receiver", next).unwrap(), retired);
                for (number, target) in [
                    (4, ReleaseTarget::Application(2)),
                    (5, ReleaseTarget::Grant(next)),
                ] {
                    let request = Request::Release { number, target };
                    record
                        .settle(Some(("receiver", &request)), &Outcome::Pending, None, false)
                        .unwrap();
                    let op = Operation {
                        kind: OperationKind::Release,
                        number,
                    };
                    assert_eq!(
                        record
                            .find("receiver", op, Some(&request))
                            .unwrap()
                            .unwrap()
                            .1,
                        retired
                    );
                }
                assert_eq!(
                    record.find("receiver", prior_op, None).unwrap().unwrap().1,
                    closed
                );
            }
            drop(record);
            std::fs::remove_dir_all(dir).unwrap();
        }
    }
}

#[cfg(all(test, feature = "simulation"))]
#[test]
fn simulation_reset_keeps_the_registered_pose_on_retry_conflict_and_restart() {
    let dir = std::env::temp_dir().join(format!(
        "rc-selected-pose-{}-{}",
        std::process::id(),
        onboard_robot_control_sdk::monotonic_ns()
    ));
    std::fs::create_dir(&dir).unwrap();
    let open = || {
        Record::open(
            &dir.join("ledger"),
            Arc::new(Feed::new(0).unwrap()),
            RecordUse::Motion {
                cancel_resets: true,
            },
        )
        .unwrap()
    };
    use crate::simulation_enabled::IdleResetEntry;
    use onboard_robot_control_sdk::{SimulationReset, SimulationResetTarget};
    let record = open();
    let mut request = SimulationReset {
        binding: "world".into(),
        number: 4,
        until: BootTime {
            boot: "test".into(),
            ns: 900,
        },
        target: Some(SimulationResetTarget {
            mode: "walk".into(),
            pose_sha256: "a".repeat(64),
        }),
    };
    let original = request.target.clone();
    let IdleResetEntry::New(id) = record
        .register_idle_reset("operator", &request, |_| Ok(()))
        .unwrap()
    else {
        panic!("Expected a new reset")
    };
    assert!(
        matches!(record.register_idle_reset("operator", &request, |_| panic!("Duplicate reset")).unwrap(),
        IdleResetEntry::Known(target, SimulationResetOutcome::Pending) if target == original)
    );
    request.target.as_mut().unwrap().pose_sha256 = "b".repeat(64);
    assert!(
        matches!(record.register_idle_reset("operator", &request, |_| panic!("Conflicting reset")).unwrap(),
        IdleResetEntry::Known(target, SimulationResetOutcome::Conflict) if target == original)
    );
    record
        .finish_idle_reset(id, &SimulationResetOutcome::Verified, None)
        .unwrap();
    request.number = 5;
    request.target = None;
    assert!(
        !serde_json::to_value(&request)
            .unwrap()
            .as_object()
            .unwrap()
            .contains_key("target")
    );
    let IdleResetEntry::New(old) = record
        .register_idle_reset("operator", &request, |_| Ok(()))
        .unwrap()
    else {
        panic!("Expected the default reset")
    };
    record
        .finish_idle_reset(old, &SimulationResetOutcome::Verified, None)
        .unwrap();
    drop(record);
    let record = open();
    assert_eq!(
        record.query_idle_reset("operator", 4).unwrap(),
        (original, SimulationResetOutcome::Verified)
    );
    assert_eq!(
        record.query_idle_reset("operator", 5).unwrap(),
        (None, SimulationResetOutcome::Verified)
    );
    assert_eq!(
        record.query_idle_reset("other", 4).unwrap(),
        (None, SimulationResetOutcome::NotFound)
    );
    drop(record);
    std::fs::remove_dir_all(dir).unwrap();
}
