// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Live 6-model golden I/O parity, latency histogram, and steady-state RSS benchmark
//! against the 6 frozen ONNX policies via the preloaded warmed `InferenceWorker`
//! (`intra_threads = 1`).
//!
//! Configure via environment variables (no hardcoded developer paths in public repo):
//! - `ONBOARD_TEST_ORT_LIB`: path to pinned `libonnxruntime.so`
//! - `ONBOARD_TEST_POLICIES_DIR`: directory containing the 6 `.onnx` files + `transition-reference.json`

use onboard_robot_control_policy::{
    InferenceWorker, Joint, PolicyIoContract, PreloadedPolicySlot, ReferenceProgramSource,
    ReferenceTraversal, Runtime, SelfContainedProgram, SkillPolicy, WorkerSnapshotInput,
    WorkerStepOutput,
    test_fixtures::{
        SD_ACTION_ORDER as ACTION_JOINTS, SIX_FROZEN_MODEL_SPECS, build_frozen_contract,
        default_endpoint_settling, default_reference_limits, resolve_test_policies_dir,
        single_pose_entry_gate, walk_channel_specs,
    },
};
use onboard_robot_control_sdk::{
    BodyObservation, InferenceTag, JointFeedback, PolicyObservation, PolicyReference, Sample,
    SkillChannelValue, SkillInput, monotonic_ns,
};
use std::{env, fs, path::PathBuf, sync::Arc, time::Duration};

fn read_vm_rss_kib() -> Option<u64> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let num = rest.split_whitespace().next()?;
            return num.parse().ok();
        }
    }
    None
}

struct StaticFeedback {
    positions: [f64; 23],
    at_ns: u64,
}

impl JointFeedback for StaticFeedback {
    fn joint_count(&self) -> usize {
        23
    }

    fn sample(&self, index: usize) -> Option<Sample<'_>> {
        Some(Sample {
            joint: ACTION_JOINTS.get(index)?,
            position_rad: self.positions[index],
            velocity_rad_per_s: Some(0.0),
            first_observed_ns: self.at_ns,
            last_observed_ns: self.at_ns,
        })
    }
}

#[test]
fn six_frozen_models_cold_check_and_live_ort_parity_latency_rss_benchmark() {
    let require_bench = env::var("ONBOARD_REQUIRE_SIX_MODEL_BENCH")
        .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    let Some(policies_dir) = resolve_test_policies_dir() else {
        if require_bench {
            panic!(
                "6-model benchmark required (ONBOARD_REQUIRE_SIX_MODEL_BENCH=1) but ONBOARD_TEST_POLICIES_DIR is unset"
            );
        }
        eprintln!("Skipping 6-model benchmark: ONBOARD_TEST_POLICIES_DIR is not set");
        return;
    };
    let missing_file = SIX_FROZEN_MODEL_SPECS
        .iter()
        .map(|s| s.file)
        .chain(std::iter::once("transition-reference.json"))
        .find(|f| !policies_dir.join(f).is_file());
    if let Some(missing) = missing_file {
        panic!(
            "ONBOARD_TEST_POLICIES_DIR={} is missing required artifact {missing}",
            policies_dir.display()
        );
    }

    let contracts: Vec<(&str, &str, PolicyIoContract)> = SIX_FROZEN_MODEL_SPECS
        .iter()
        .map(|spec| {
            let contract = build_frozen_contract(&policies_dir.join(spec.file), spec)
                .expect("build frozen contract");
            (spec.name, spec.file, contract)
        })
        .collect();

    // Phase 1: Always run offline cold inline-tensor + SHA-256 + command_semantics check on all 6.
    let verified: Vec<_> = contracts
        .iter()
        .map(|(_, file, contract)| {
            let model = SkillPolicy::verify_onnx_file(&policies_dir.join(file), contract)
                .unwrap_or_else(|e| panic!("cold check failed for {file}: {e}"));
            assert_eq!(model.sha256(), contract.sha256);
            model
        })
        .collect();

    // Phase 2: Live ORT load, warmup, 6-model worker parity, latency histogram, and RSS stability.
    let Some(ort_lib) = env::var_os("ONBOARD_TEST_ORT_LIB")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
    else {
        if require_bench {
            panic!(
                "ONBOARD_REQUIRE_SIX_MODEL_BENCH=1 requires ONBOARD_TEST_ORT_LIB pointing to an existing ONNX Runtime shared library"
            );
        }
        eprintln!("ONBOARD_TEST_ORT_LIB not set; cold check passed for 6/6 models.");
        return;
    };
    assert!(
        ort_lib.is_file(),
        "ONBOARD_TEST_ORT_LIB does not exist or is not a file: {}",
        ort_lib.display()
    );
    let runtime = Runtime::open(&ort_lib).expect("open ONNX Runtime shared library");
    let joints: Vec<Joint<'_>> = ACTION_JOINTS
        .iter()
        .map(|j| Joint {
            model_joint: j,
            body_joint: j,
        })
        .collect();
    let channels = walk_channel_specs((-600, 600), 600, "m/s");
    let ref_path = policies_dir.join("transition-reference.json");
    let ref_limits = default_reference_limits(1.5);
    let settling = default_endpoint_settling();

    let p_bwalk = Arc::new(
        runtime
            .load_channel_policy_verified(
                &verified[0],
                &contracts[0].2,
                single_pose_entry_gate([0.0, 0.0, -1.0], 1.5),
                &channels,
                &joints,
            )
            .expect("load bipedal_walk"),
    );
    let p_qwalk = Arc::new(
        runtime
            .load_channel_policy_verified(
                &verified[1],
                &contracts[1].2,
                single_pose_entry_gate([0.52935875, 0.0, -0.84839808], 1.5),
                &channels,
                &joints,
            )
            .expect("load quadrupedal_walk"),
    );
    let p_b2q = Arc::new(
        runtime
            .load_reference_program_verified(
                &verified[2],
                &contracts[2].2,
                ReferenceProgramSource {
                    reference: &ref_path,
                    expected_motion_contract: "bipedal_to_quadrupedal_v1",
                    traversal: ReferenceTraversal::ForwardTrajectory,
                    limits: ref_limits,
                },
                None,
                &joints,
            )
            .expect("load bipedal_to_quadrupedal via quadrupedal_home alias"),
    );
    let p_q2b = Arc::new(
        runtime
            .load_reference_program_verified(
                &verified[3],
                &contracts[3].2,
                ReferenceProgramSource {
                    reference: &ref_path,
                    expected_motion_contract: "quadrupedal_to_bipedal_v1",
                    traversal: ReferenceTraversal::ReverseEndpointInterpolation,
                    limits: ref_limits,
                },
                None,
                &joints,
            )
            .expect("load quadrupedal_to_bipedal via quadrupedal_home alias"),
    );
    let mut p_prone_raw = runtime
        .load_self_contained_program_verified(
            &verified[4],
            &contracts[4].2,
            SelfContainedProgram {
                period: Duration::from_millis(20),
                tracking_angular_speed_rad_per_s: 5.0,
                target_projected_gravity: None,
                phase_ramp_duration: None,
            },
            single_pose_entry_gate([0.0, 0.0, -1.0], 1.5),
            &joints,
        )
        .expect("load prone_to_quadrupedal");
    p_prone_raw.bind_endpoint_hold(settling).unwrap();
    let p_prone = Arc::new(p_prone_raw);

    let mut p_supine_raw = runtime
        .load_self_contained_program_verified(
            &verified[5],
            &contracts[5].2,
            SelfContainedProgram {
                period: Duration::from_millis(20),
                tracking_angular_speed_rad_per_s: 5.0,
                target_projected_gravity: None,
                phase_ramp_duration: Some(Duration::from_secs(2)),
            },
            single_pose_entry_gate([0.0, 0.0, 1.0], 1.5),
            &joints,
        )
        .expect("load supine_to_quadrupedal");
    p_supine_raw.bind_endpoint_hold(settling).unwrap();
    let p_supine = Arc::new(p_supine_raw);

    let named_policies: [(&str, Arc<SkillPolicy>, bool); 6] = [
        ("bipedal_walk", Arc::clone(&p_bwalk), false),
        ("quadrupedal_walk", Arc::clone(&p_qwalk), false),
        ("bipedal_to_quadrupedal", Arc::clone(&p_b2q), true),
        ("quadrupedal_to_bipedal", Arc::clone(&p_q2b), true),
        ("prone_to_quadrupedal", Arc::clone(&p_prone), true),
        ("supine_to_quadrupedal", Arc::clone(&p_supine), true),
    ];

    let slots: Vec<Arc<dyn PreloadedPolicySlot>> = named_policies
        .iter()
        .map(|(_, p, _)| Arc::clone(p) as Arc<dyn PreloadedPolicySlot>)
        .collect();
    let worker = InferenceWorker::spawn(slots).expect("spawn preloaded warmed InferenceWorker");

    let rss_after_warmup_kib = read_vm_rss_kib().unwrap_or(0);
    let mut all_latencies_us = Vec::with_capacity(6 * 200);
    let skill_input = SkillInput {
        channels: vec![
            SkillChannelValue {
                channel_id: "vx".into(),
                value_ticks: 100,
            },
            SkillChannelValue {
                channel_id: "vy".into(),
                value_ticks: 0,
            },
            SkillChannelValue {
                channel_id: "wz".into(),
                value_ticks: 0,
            },
        ],
    };

    for (idx, (name, policy, is_timed)) in named_policies.iter().enumerate() {
        let mut state = policy.new_state();
        let mut snap = vec![0.0f64; policy.snapshot_words()];
        let mut prev_action = [0.0f64; 23];
        let mut prev_targets = [0.0f64; 23];
        let mut worker_pos = [0.0f64; 23];
        let mut worker_raw = [0.0f64; 23];
        let mut direct_pos = [0.0f64; 23];
        let mut direct_raw = [0.0f64; 23];
        let mut model_latencies_us = Vec::with_capacity(200);

        let init_grav = if *name == "supine_to_quadrupedal" {
            [0.0, 0.0, 1.0]
        } else if *name == "quadrupedal_walk" || *name == "quadrupedal_to_bipedal" {
            [0.52935875, 0.0, -0.84839808]
        } else {
            [0.0, 0.0, -1.0]
        };
        let end_grav = if *name == "prone_to_quadrupedal" || *name == "supine_to_quadrupedal" {
            [0.52935875, 0.0, -0.84839808]
        } else {
            init_grav
        };

        let base_ns = monotonic_ns();
        for step in 0..200u64 {
            let ts = base_ns + step * 20_000_000;
            let fb = StaticFeedback {
                positions: prev_targets,
                at_ns: ts,
            };
            let grav = if step >= 100 { end_grav } else { init_grav };
            let body = BodyObservation {
                angular_velocity_rad_per_s: [0.0; 3],
                projected_gravity: grav,
                orientation_wxyz: None,
                first_observed_ns: ts,
                last_observed_ns: ts,
            };
            let reference = if *is_timed {
                PolicyReference::TimedPolicy {
                    elapsed: Duration::from_millis(step * 20),
                }
            } else {
                PolicyReference::SkillInput(&skill_input)
            };
            let _stage = state
                .advance(
                    PolicyObservation {
                        sequence: step,
                        reference,
                        feedback: &fb,
                        body: Some(body),
                        previous_action: if step == 0 { None } else { Some(&prev_action) },
                        previous_targets_rad: &prev_targets,
                        cutoff_ns: 0,
                        deadline_ns: 0,
                    },
                    &mut snap,
                )
                .unwrap_or_else(|e| panic!("{name} step {step} advance failed: {e}"));

            let t_start = monotonic_ns();
            worker
                .submit_and_wait_rt(
                    WorkerSnapshotInput {
                        tag: InferenceTag {
                            generation: 1,
                            policy_idx: idx as u32,
                            slot: step,
                            submit_deadline_ns: t_start + 9_000_000,
                        },
                        snapshot: &snap,
                    },
                    WorkerStepOutput {
                        positions_rad: &mut worker_pos,
                        raw_action: &mut worker_raw,
                    },
                )
                .unwrap_or_else(|e| panic!("{name} step {step} worker failed: {e:?}"));
            let elapsed_us = (monotonic_ns().saturating_sub(t_start)) / 1_000;
            model_latencies_us.push(elapsed_us);
            all_latencies_us.push(elapsed_us);

            // Golden I/O parity check on tick 0, 50, 199: exact bit-for-bit equality vs direct evaluation.
            if step == 0 || step == 50 || step == 199 {
                policy
                    .evaluate_direct(&snap, 0, &mut direct_pos, &mut direct_raw)
                    .unwrap();
                assert_eq!(
                    worker_pos, direct_pos,
                    "{name} step {step} position parity drift"
                );
                assert_eq!(
                    worker_raw, direct_raw,
                    "{name} step {step} raw action parity drift"
                );
            }
            assert!(worker_pos.iter().all(|v| v.is_finite()));
            assert!(worker_raw.iter().all(|v| v.is_finite()));
            prev_action = worker_raw;
            prev_targets = worker_pos;
        }
        model_latencies_us.sort_unstable();
        let p50 = model_latencies_us[model_latencies_us.len() / 2];
        let p95 = model_latencies_us[(model_latencies_us.len() * 95) / 100];
        let p99 = model_latencies_us[(model_latencies_us.len() * 99) / 100];
        let max_us = *model_latencies_us.last().unwrap();
        eprintln!(
            "BENCH {name}: p50={p50}us p95={p95}us p99={p99}us max={max_us}us (n=200, budget=9000us)"
        );
        assert!(
            max_us < 9_000,
            "{name} max inference latency {max_us}us exceeded 9000us budget"
        );
    }

    let rss_after_bench_kib = read_vm_rss_kib().unwrap_or(0);
    let rss_delta_kib = rss_after_bench_kib.saturating_sub(rss_after_warmup_kib);
    all_latencies_us.sort_unstable();
    let overall_p50 = all_latencies_us[all_latencies_us.len() / 2];
    let overall_p99 = all_latencies_us[(all_latencies_us.len() * 99) / 100];
    let overall_max = *all_latencies_us.last().unwrap();
    eprintln!(
        "BENCH OVERALL (6 models x 200 ticks = 1200 inferences): p50={overall_p50}us p99={overall_p99}us max={overall_max}us | VmRSS warmup={rss_after_warmup_kib}KiB post={rss_after_bench_kib}KiB delta={rss_delta_kib}KiB"
    );
    assert!(
        rss_delta_kib <= 4096,
        "RSS grew unexpectedly during steady-state inference: {rss_delta_kib} KiB"
    );
}
