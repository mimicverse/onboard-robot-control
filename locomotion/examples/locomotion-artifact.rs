// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

use onboard_robot_control_locomotion::{
    ACTIONS, EntryGate, Joint, Runtime, SelfContainedTransition, TransitionDirection,
    TransitionLimits, TransitionSource,
};
use onboard_robot_control_sdk::ControlPolicy;
use serde::Deserialize;
use std::{
    env, fs,
    io::{self, Write},
    num::NonZeroUsize,
    path::{Path, PathBuf},
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Mapping {
    model_joint: String,
    body_joint: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Posture {
    reference: PathBuf,
    direction: TransitionDirection,
    limits: TransitionLimits,
}

fn usage() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        "usage: locomotion-artifact RUNTIME MODEL JOINTS THREADS export VERSION | check MANIFEST ENTRY | export-transition VERSION POSTURE | check-transition MANIFEST POSTURE | export-self-contained VERSION | check-self-contained MANIFEST ENTRY SOURCE",
    )
}

fn main() -> io::Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [runtime, model, joints, threads, action, value, extra @ ..] = args.as_slice() else {
        return Err(usage());
    };
    let threads = threads
        .to_str()
        .and_then(|count| count.parse::<NonZeroUsize>().ok())
        .ok_or_else(usage)?;
    let mappings: [Mapping; ACTIONS] = serde_json::from_slice(&fs::read(joints)?)?;
    let joints = mappings.each_ref().map(|mapping| Joint {
        model_joint: &mapping.model_joint,
        body_joint: &mapping.body_joint,
    });
    let model = Path::new(model);
    let runtime = Runtime::open(Path::new(runtime))?;
    let mut output = io::stdout().lock();
    match (action.to_str(), extra) {
        (Some("export"), []) => {
            let version = value.to_str().ok_or_else(usage)?;
            output.write_all(&runtime.export_manifest(model, version, &joints, threads)?)?;
            writeln!(output)
        }
        (Some("check"), [entry]) => {
            let entry: EntryGate = serde_json::from_slice(&fs::read(entry)?)?;
            let policy = runtime.load(model, Path::new(value), entry, &joints, threads)?;
            let digest = policy
                .model_sha256()
                .ok_or_else(|| io::Error::other("qualified Walk policy has no model digest"))?;
            writeln!(output, "{digest}")
        }
        (Some("export-self-contained"), []) => {
            let version = value.to_str().ok_or_else(usage)?;
            output
                .write_all(&runtime.export_self_contained_transition_manifest(
                    model, version, &joints, threads,
                )?)?;
            writeln!(output)
        }
        (Some("check-self-contained"), [entry, source]) => {
            let entry: EntryGate = serde_json::from_slice(&fs::read(entry)?)?;
            let source: SelfContainedTransition = serde_json::from_slice(&fs::read(source)?)?;
            let policy = runtime.load_self_contained_transition(
                model,
                Path::new(value),
                source,
                entry,
                &joints,
                threads,
            )?;
            let digest = policy
                .model_sha256()
                .ok_or_else(|| io::Error::other("qualified posture policy has no model digest"))?;
            writeln!(output, "{digest}")
        }
        (Some(action @ ("export-transition" | "check-transition")), [posture]) => {
            let posture: Posture = serde_json::from_slice(&fs::read(posture)?)?;
            let source = TransitionSource {
                reference: &posture.reference,
                direction: posture.direction,
                limits: posture.limits,
            };
            if action == "export-transition" {
                let version = value.to_str().ok_or_else(usage)?;
                output.write_all(
                    &runtime
                        .export_transition_manifest(model, version, source, &joints, threads)?,
                )?;
                writeln!(output)
            } else {
                let policy =
                    runtime.load_transition(model, Path::new(value), source, &joints, threads)?;
                let schedule = policy.transition_schedule().ok_or_else(usage)?;
                writeln!(
                    output,
                    "{}",
                    serde_json::json!({
                        "model_sha256": policy.model_sha256(),
                        "period_ns": schedule.period.as_nanos(),
                        "slots": schedule.slots,
                    })
                )
            }
        }
        _ => Err(usage()),
    }
}
