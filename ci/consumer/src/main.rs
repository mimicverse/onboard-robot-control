// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Packaged-crate integration verifier using an in-memory mock body.

mod mock_body;

use mock_body::MockBody;
use onboard_robot_control_core::{
    BodyBinding, BodyMode, BodyScope, BodyStopConfirmation, Core, DeviceBinding, JointRange,
    MissingCandidate, Mode, ModeScope, PolicyMode, PrefixEvidence, ReferenceInput, RunBinding,
    RunConfig, Source, SourceRole, TrackingMode, read_host_stop,
};
use onboard_robot_control_sdk::{BootTime, Client, Outcome, Request};
use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs, io,
    num::{NonZeroU32, NonZeroUsize},
    os::unix::net::UnixListener,
    path::{Path, PathBuf},
    process::Command,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::Duration,
};
use test_client::{Requirement, Tracking};

fn current_uid() -> io::Result<u32> {
    let status = fs::read_to_string("/proc/self/status")?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("Uid:") {
            let uid = rest
                .split_whitespace()
                .next()
                .ok_or_else(|| io::Error::other("missing uid"))?
                .parse::<u32>()
                .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?;
            return Ok(uid);
        }
    }
    Err(io::Error::other("Uid line missing from /proc/self/status"))
}

fn build_binding(uid: u32, joint: &str, id: u8, limit: f64, gain: f64) -> RunBinding {
    let mut joints = BTreeMap::new();
    joints.insert(
        joint.to_owned(),
        JointRange {
            device_id: id,
            min_rad: -limit,
            max_rad: limit,
        },
    );

    let modes = vec![
        Mode {
            name: "discrete".into(),
            priority: 1,
            preempts: BTreeSet::new(),
            scope: ModeScope::Body(BodyMode {
                scope: BodyScope::Body,
                tracking: None,
                synchronized_feedback: true,
            }),
        },
        Mode {
            name: "tracking".into(),
            priority: 2,
            preempts: BTreeSet::from(["discrete".into()]),
            scope: ModeScope::Body(BodyMode {
                scope: BodyScope::Body,
                tracking: Some(Box::new(TrackingMode {
                    policy: PolicyMode {
                        input: ReferenceInput::Positions,
                        evaluator: Arc::new(Tracking {
                            gain,
                            requirement: Requirement::Any,
                        }),
                        new_state: None,
                        snapshot_words: 0,
                        action_words: 0,
                        horizon: NonZeroUsize::new(1).unwrap(),
                        workers: NonZeroUsize::new(1).unwrap(),
                        submission_budget: Duration::from_millis(6),
                        prefix_evidence: PrefixEvidence::Adoption,
                        missing: MissingCandidate::Protect,
                    },
                    slots: NonZeroU32::new(4).unwrap(),
                    period: Duration::from_millis(20),
                    startup_timeout: Duration::from_secs(2),
                    cycle_budget: Duration::from_millis(14),
                })),
                synchronized_feedback: true,
            }),
        },
    ];

    let mut sources = BTreeMap::new();
    sources.insert(
        (uid, SourceRole::Independent),
        Source {
            identity: "packaged-verifier".into(),
            generation: 1,
            role: SourceRole::Independent,
            modes: BTreeSet::from(["discrete".into(), "tracking".into()]),
        },
    );

    RunBinding {
        config: RunConfig {
            identity: "fixture-binding".into(),
            device: DeviceBinding::Body(BodyBinding {
                locomotion_session: false,
                joints,
                max_feedback_age: Duration::from_millis(250),
                max_sample_span: Duration::from_millis(5),
                adoption_margin: Duration::from_millis(4),
                stopped_velocity_rad_per_s: 0.05,
                feedback_limit_margin_rad: 0.0,
                max_active_velocity_rad_per_s: None,
                max_tracking_error_rad: None,
                stop_confirmation: BodyStopConfirmation {
                    minimum_duration: Duration::from_millis(20),
                    max_sample_gap: Duration::from_millis(10),
                    cancel_settlement_max_wait: None,
                },
            }),
            sources,
            modes,
            observation_readers: 1,
            max_grant: Duration::from_secs(30),
            protection_budget: Duration::from_millis(400),
        },
        valid_for: Duration::from_secs(60),
        reclaim_after: Duration::from_secs(45),
    }
}

fn serve_core(
    dir: &Path,
    joint: &str,
    id: u8,
    limit: f64,
    gain: f64,
    work: impl FnOnce(&Path) -> io::Result<()>,
) -> io::Result<()> {
    let uid = current_uid()?;
    let ledger = dir.join("control.sqlite");
    let socket = dir.join("control.sock");
    let binding = build_binding(uid, joint, id, limit, gain);
    let joint_name = joint.to_owned();
    let core = Core::open_with(binding, &ledger, move || {
        Ok((
            MockBody::new(&[(id, &joint_name, -limit, limit)]),
            read_host_stop::<MockBody>,
        ))
    })?;
    let listener = UnixListener::bind(&socket)?;
    listener.set_nonblocking(true)?;
    let stop = Arc::new(AtomicBool::new(false));
    let stop_flag = Arc::clone(&stop);
    let server_core = Arc::clone(&core);
    let server = thread::spawn(move || {
        let mut sessions = Vec::new();
        while !stop_flag.load(Ordering::Acquire) {
            match listener.accept() {
                Ok((stream, _)) => {
                    let c = Arc::clone(&server_core);
                    sessions.push(thread::spawn(move || {
                        let _ = c.serve(stream, None);
                    }));
                }
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(2));
                }
                Err(_) => break,
            }
        }
        for handle in sessions {
            let _ = handle.join();
        }
    });

    let outcome = work(&socket);
    stop.store(true, Ordering::Release);
    server.join().unwrap();
    let _ = core.drain()?;
    outcome
}

fn verify_operator(socket: &Path, operator: &Path) -> io::Result<()> {
    let version = Command::new(operator).arg("--version").output()?;
    assert!(version.status.success(), "operator --version failed");

    let mut client = Client::connect(socket)?;
    let mode_out = client.call(&Request::QueryMode {
        binding: "fixture-binding".into(),
        mode: "discrete".into(),
    })?;
    assert!(
        matches!(mode_out, Outcome::Mode { .. }),
        "expected Mode outcome, got {mode_out:?}"
    );
    let granted = client.call(&Request::Acquire {
        number: 100,
        binding: "fixture-binding".into(),
        mode: "discrete".into(),
        resources: vec!["shoulder".into()],
        until: BootTime::after(Duration::from_secs(10))?,
    })?;
    let Outcome::Granted { grant, .. } = granted else {
        panic!("expected grant for operator check: {granted:?}");
    };

    let rel = Command::new(operator)
        .args([
            "--socket",
            socket.to_str().unwrap(),
            "release-grant",
            "200",
            &grant.to_string(),
        ])
        .output()?;
    assert!(
        rel.status.success(),
        "operator release-grant failed: {}",
        String::from_utf8_lossy(&rel.stderr)
    );
    let rel_json: serde_json::Value =
        serde_json::from_slice(&rel.stdout).map_err(io::Error::other)?;
    assert_eq!(rel_json["Closed"]["handed_back"], true, "{rel_json}");

    let query = Command::new(operator)
        .args(["--socket", socket.to_str().unwrap(), "query-release", "200"])
        .output()?;
    assert!(query.status.success(), "operator query-release failed");
    assert_eq!(query.stdout, rel.stdout);
    Ok(())
}

fn verify_packaged_crates() {
    // Confirm the packaged teaching, locomotion, and runtime crates construct cleanly.
    let _teaching = onboard_robot_control_teaching::Teaching;
    let _host = onboard_robot_control_runtime::RuntimeHost::command_line();
    assert!(!std::any::type_name::<onboard_robot_control_locomotion::Runtime>().is_empty());
}

fn main() -> io::Result<()> {
    verify_packaged_crates();
    let args: Vec<String> = env::args().collect();
    if args.len() != 3 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Usage: test-assembly WORK_DIR OPERATOR_BIN",
        ));
    }
    let work_dir = PathBuf::from(&args[1]);
    let operator = PathBuf::from(&args[2]);

    for (name, id, mode, limit, gain) in [
        ("shoulder", 17u8, "discrete", 0.25f64, 1.0f64),
        ("elbow", 23u8, "tracking", 0.25f64, 1.0f64),
        ("wrist", 51u8, "tracking", 0.25f64, 0.5f64),
    ] {
        let dir = work_dir.join(name);
        fs::create_dir_all(&dir)?;
        serve_core(&dir, name, id, limit, gain, |socket| {
            test_client::exercise(socket, name, mode, limit)
        })?;
    }

    let op_dir = work_dir.join("operator");
    fs::create_dir_all(&op_dir)?;
    serve_core(&op_dir, "shoulder", 17, 0.25, 1.0, |socket| {
        verify_operator(socket, &operator)
    })?;

    println!("Packaged Robot Control crates and operator CLI verified");
    Ok(())
}
