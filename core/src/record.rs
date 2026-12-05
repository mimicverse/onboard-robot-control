// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

use crate::{
    observation::Feed,
    operation_wait::{QueryLock, Readback, Waiters},
};
use onboard_robot_control_sdk::{
    Command, Deadline, Kind, Operation, Outcome, ReleaseTarget, Request, WalkGrid,
};
use rusqlite::{Connection, OptionalExtension, TransactionBehavior, params};
use serde::Deserialize;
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
    db: Mutex<Connection>,
    reader: QueryLock<Connection>,
    pending_releases: String,
    cancel_resets: bool,
    slot_writers: QueryLock<BTreeSet<u64>>,
    feed: Arc<Feed>,
    pub(super) waiters: Waiters,
    _exclusive: File,
}

struct StoredOperation {
    id: i64,
    request: Vec<u8>,
    outcome: Vec<u8>,
}

const RESET_INTERRUPTED: &str = "original simulation reset was not confirmed before restart";

#[derive(Deserialize)]
enum RetiredAcquisition {
    AcquireLocomotion {
        number: u64,
        binding: String,
        modes: Vec<String>,
        resources: Vec<String>,
        until: Deadline,
    },
}

fn decode_grant_request(bytes: &[u8]) -> io::Result<Request> {
    let error = match serde_json::from_slice(bytes) {
        Ok(request) => return Ok(request),
        Err(error) => error,
    };
    // A durable grant from the retired sequence can still need same-scope
    // protection. Only ledger reads recover its original admission fields.
    let RetiredAcquisition::AcquireLocomotion {
        number,
        binding,
        modes,
        resources,
        until,
    } = serde_json::from_slice(bytes).map_err(|_| error)?;
    let mode = modes
        .into_iter()
        .next()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "recorded grant has no mode"))?;
    Ok(Request::Acquire {
        number,
        binding,
        mode,
        resources,
        until,
    })
}

#[cfg(test)]
#[test]
fn retired_sequence_is_readable_from_the_ledger_only() {
    let bytes = br#"{"AcquireLocomotion":{"number":3,"binding":"fixture","modes":["walk","descent","crawl","rise"],"resources":["hip","knee"],"until":{"boot":"boot","ns":20}}}"#;
    assert!(serde_json::from_slice::<Request>(bytes).is_err());
    assert!(matches!(decode_grant_request(bytes), Ok(Request::Acquire {
        number: 3, binding, mode, resources, until,
    }) if binding == "fixture" && mode == "walk" && resources == ["hip", "knee"]
        && until == (Deadline { boot: "boot".into(), ns: 20 })));
}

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

fn kind(kind: Kind) -> &'static str {
    match kind {
        Kind::Acquire => "acquire",
        Kind::Submit => "submit",
        Kind::Release => "release",
        Kind::Slot(_) => "submit",
    }
}

impl Record {
    pub fn open(path: &Path, feed: Arc<Feed>, cancel_resets: bool) -> io::Result<Self> {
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
        db.execute_batch(&format!(
            "CREATE INDEX IF NOT EXISTS {PENDING_RELEASE_INDEX} ON operations(source,number) WHERE {filter}"
        ))
        .map_err(io::Error::other)?;
        // Settlement work cannot depend on SQLite's estimates for retained history.
        let pending_releases = format!(
            "SELECT id,request FROM operations INDEXED BY {PENDING_RELEASE_INDEX} WHERE source=? AND {filter} ORDER BY number"
        );
        // Durable uncertain submissions already have their original identity in outcome.
        db.execute(
            "UPDATE operations SET outcome=? WHERE kind IN ('acquire','submit') AND occupies=0 AND outcome=?",
            params![
                serde_json::to_vec(&Outcome::Denied("interrupted before dispatch".into()))?,
                pending
            ],
        )
        .map_err(io::Error::other)?;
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
                request: decode_grant_request(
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

    pub fn retired_simulation_handoff(
        &self,
        source: &str,
        grant: u64,
        outcome: &Outcome,
        readback: Option<&Readback<'_>>,
    ) -> io::Result<Option<Outcome>> {
        if !self.cancel_resets {
            return Ok(None);
        }
        let device_generation = match outcome {
            Outcome::ManualLocomotionGranted {
                device_generation, ..
            } => Some(*device_generation),
            Outcome::Closed {
                handed_back: false,
                device_generation,
                ..
            } => *device_generation,
            _ => return Ok(None),
        };
        let id = i64::try_from(grant).map_err(io::Error::other)?;
        let retired: bool = self.read(readback, |db| {
            db.query_row(
                "SELECT EXISTS(SELECT 1 FROM operations WHERE id=? AND source=? AND kind='acquire' AND occupies=0 AND generation_fenced=1)",
                params![id, source],
                |row| row.get(0),
            ).map_err(io::Error::other)
        })?;
        Ok(retired.then_some(Outcome::Closed {
            grant,
            device_generation,
            handed_back: false,
            evidence: "original simulation world retired without confirmed handback".into(),
        }))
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
        let stored = self.read(readback, |db| operation(db, source, op))?;
        stored
            .map(|stored| {
                let id = u64::try_from(stored.id).map_err(io::Error::other)?;
                if let Some(request) = repeat
                    && stored.request != serde_json::to_vec(request)?
                {
                    return Ok((id, Outcome::Conflict));
                }
                let out = serde_json::from_slice(&stored.outcome)?;
                let out = if op.kind == Kind::Release && out == Outcome::Pending {
                    self.project_release(
                        source,
                        &serde_json::from_slice(&stored.request)?,
                        out,
                        readback,
                    )?
                } else {
                    self.project_plan(stored.id, Some(&stored.request), out, readback)?
                };
                Ok((id, out))
            })
            .transpose()
    }

    fn read<T>(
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

    fn project_release(
        &self,
        source: &str,
        request: &Request,
        outcome: Outcome,
        readback: Option<&Readback<'_>>,
    ) -> io::Result<Outcome> {
        if outcome == Outcome::Pending
            && let Request::Release { target, .. } = request
            && !self.is_simulation_reset(target)
            && let Some((grant, saved)) = self.lookup_grant(source, target, readback)?
        {
            if matches!(
                saved,
                Outcome::Closed {
                    handed_back: true,
                    ..
                } | Outcome::Denied(_)
            ) {
                return Ok(saved);
            }
            if let Some(retired) =
                self.retired_simulation_handoff(source, grant, &saved, readback)?
            {
                return Ok(retired);
            }
        }
        Ok(outcome)
    }

    fn is_simulation_reset(&self, target: &ReleaseTarget) -> bool {
        self.cancel_resets && matches!(target, ReleaseTarget::CancelLocomotion(_))
    }
    pub fn grant(
        &self,
        source: &str,
        target: &onboard_robot_control_sdk::ReleaseTarget,
    ) -> io::Result<Option<(u64, Outcome)>> {
        self.lookup_grant(source, target, None)
    }

    fn lookup_grant(
        &self,
        source: &str,
        target: &ReleaseTarget,
        readback: Option<&Readback<'_>>,
    ) -> io::Result<Option<(u64, Outcome)>> {
        match target {
            ReleaseTarget::Application(number) => self.lookup(
                source,
                Operation {
                    kind: Kind::Acquire,
                    number: *number,
                },
                None,
                readback,
            ),
            ReleaseTarget::Grant(id) | ReleaseTarget::CancelLocomotion(id) => {
                let Ok(key) = i64::try_from(*id) else {
                    return Ok(None);
                };
                let data = self.read(readback, |db| {
                    db.query_row(
                        "SELECT outcome FROM operations WHERE kind='acquire' AND source=? AND id=?",
                        params![source, key],
                        |row| row.get::<_, Vec<u8>>(0),
                    )
                    .optional()
                    .map_err(io::Error::other)
                })?;
                data.map(|d| Ok((*id, serde_json::from_slice(&d)?)))
                    .transpose()
            }
        }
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
        Ok(Some(decode_grant_request(&bytes)?))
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
    pub fn finish_unclaimed(&self, grant: u64, outcome: &Outcome) -> io::Result<bool> {
        let changed = self
            .db
            .lock()
            .unwrap()
            .execute(
                "UPDATE operations SET outcome=? WHERE id=? AND outcome=? AND occupies=0",
                params![
                    serde_json::to_vec(outcome)?,
                    grant as i64,
                    serde_json::to_vec(&Outcome::Pending)?
                ],
            )
            .map_err(io::Error::other)?;
        if changed == 1 {
            self.waiters.changed();
        }
        Ok(changed == 1)
    }
    /// Publish a release and any physical handoff together before admitting a successor.
    pub fn settle(
        &self,
        release: Option<(&str, &Request)>,
        outcome: &Outcome,
        grant: Option<GrantSettlement>,
    ) -> io::Result<()> {
        if release.is_none() && grant.is_none() {
            return Ok(());
        }
        let mut db = self.db.lock().unwrap();
        self.commit_settlement(&mut db, release, outcome, grant)?;
        drop(db);
        self.waiters.changed();
        Ok(())
    }

    /// Select the current physical evidence in writer order, without holding the
    /// authority lock through a transaction or its commit.
    pub fn settle_current(
        &self,
        release: Option<(&str, &Request)>,
        select: impl FnOnce() -> (Arc<Outcome>, Option<GrantSettlement>),
        completed: impl FnOnce(&Arc<Outcome>, Option<bool>, bool, Option<(u64, u64)>),
    ) -> io::Result<Arc<Outcome>> {
        let mut db = self.db.lock().unwrap();
        let (outcome, grant) = select();
        if release.is_none() && grant.is_none() {
            return Ok(outcome);
        }
        let stored_fence = grant.as_ref().map(|grant| grant.generation_fenced);
        let stored = self.commit_settlement(&mut db, release, &outcome, grant);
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
    ) -> io::Result<Option<(u64, u64)>> {
        // Acquire the writer before reading the grant so a competing writer
        // cannot turn a deferred read-to-write upgrade into an immediate BUSY.
        let tx = db
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(io::Error::other)?;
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
                projected = self.project_release(source, request, Outcome::Pending, None)?;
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
        tx.commit().map_err(io::Error::other)?;
        for release in releases {
            self.publish_saved(db, release, Kind::Release, None);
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
        self.publish_saved(&db, operation as i64, Kind::Slot(offset), Some(outcome));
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
            self.publish_saved(&db, id, Kind::Submit, Some(outcome));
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
            self.publish_saved(&db, id, Kind::Submit, Some(&outcome));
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

    fn publish_saved(&self, db: &Connection, id: i64, kind: Kind, known: Option<&Outcome>) {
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
