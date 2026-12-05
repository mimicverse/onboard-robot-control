// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

mod attitude;
mod fleet;
mod teaching;

use fleet::Hd1910Profile;
use onboard_board_control::hd1910::Fleet;
use onboard_robot_control_assembly as locomotion;
use onboard_robot_control_runtime::{
    FleetPolicySelection, FleetStopRead, FleetTrackingPolicy, ReferenceKind, read_host_stop,
};
use onboard_robot_control_sdk::{Client, Outcome, Request};
use serde::{Deserialize, Serialize};
use std::{borrow::Borrow, cell::RefCell, env, ffi::OsString, fs, io, path::Path};

#[derive(Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum PolicyProfile {
    Teaching { teaching: teaching::TeachingProfile },
    Locomotion(Box<locomotion::LocomotionProfile>),
}

fn locomotion_mode<'a, P: Borrow<PolicyProfile>>(
    tracking: &'a FleetTrackingPolicy<P>,
) -> Option<locomotion::LocomotionMode<'a>> {
    let PolicyProfile::Locomotion(profile) = tracking.policy.borrow() else {
        return None;
    };
    Some(locomotion::LocomotionMode {
        name: &tracking.name,
        period: tracking.period,
        slots: tracking.slots,
        profile,
    })
}

#[derive(Serialize)]
struct LivePolicy {
    binding: String,
    mode: String,
    model_sha256: String,
}

fn query_mode(args: &[OsString]) -> io::Result<()> {
    let usage = || io::Error::other("expected query-mode --socket PATH --binding NAME --mode NAME");
    let [socket_flag, socket, binding_flag, binding, mode_flag, mode] = args else {
        return Err(usage());
    };
    let socket = Path::new(socket);
    let (Some(binding), Some(mode)) = (binding.to_str(), mode.to_str()) else {
        return Err(usage());
    };
    if socket_flag != "--socket"
        || binding_flag != "--binding"
        || mode_flag != "--mode"
        || !socket.is_absolute()
        || binding.is_empty()
        || mode.is_empty()
    {
        return Err(usage());
    }
    let outcome = Client::connect(socket)?.call(&Request::QueryMode {
        binding: binding.into(),
        mode: mode.into(),
    })?;
    let Outcome::Mode {
        binding,
        mode,
        model_sha256: Some(model_sha256),
        ..
    } = outcome
    else {
        return Err(io::Error::other(format!(
            "Control did not return a loaded policy: {outcome:?}"
        )));
    };
    serde_json::to_writer(
        io::stdout().lock(),
        &LivePolicy {
            binding,
            mode,
            model_sha256,
        },
    )
    .map_err(io::Error::other)
}

fn qualify_board_policy(policy: &PolicyProfile) -> io::Result<()> {
    if let PolicyProfile::Locomotion(policy) = policy
        && policy.receiver_handoff_mode().is_some()
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Receiver handoff requires simulation mode actuation",
        ));
    }
    Ok(())
}

fn policy_probe(config: &Path, target: &str, check: bool) -> io::Result<()> {
    let FleetPolicySelection {
        binding,
        mode_index,
        control_socket,
        fleet,
        policy,
        peers,
        slots,
        period,
        policy_setup,
        protection,
    } = onboard_robot_control_runtime::fleet_policy::<
        Hd1910Profile,
        PolicyProfile,
        locomotion::Setup<attitude::Source>,
    >(&fs::read(config)?, target)?;
    qualify_board_policy(&policy)?;
    for peer in &peers {
        qualify_board_policy(&peer.policy)?;
    }
    let PolicyProfile::Locomotion(policy) = policy else {
        return Err(io::Error::other(
            "the selected mode has no locomotion policy",
        ));
    };
    let setup = policy_setup.ok_or_else(locomotion::missing_setup)?;
    if !check {
        policy.describe(&setup, &binding, target, &control_socket, mode_index);
        return Ok(());
    }
    let receipt_capacity = fleet.receipt_capacity();
    let hardware = serde_json::to_value(&fleet).map_err(io::Error::other)?;
    let (_, joints) = fleet.prepare()?;
    let peers = peers.iter().filter_map(locomotion_mode).collect::<Vec<_>>();
    let policy = locomotion::LocomotionMode {
        name: target,
        period,
        slots,
        profile: &policy,
    };
    locomotion::report_check(
        &binding,
        target,
        period,
        slots,
        receipt_capacity,
        policy.check(&peers, &setup, &joints, &protection, hardware)?,
    )
}

fn main() -> io::Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    if args == ["check-motion-evidence"] {
        return locomotion::motion_qualification::check(
            io::stdin().lock(),
            io::stdout().lock(),
            locomotion::motion_qualification::RuntimeTarget::LinuxAarch64,
        );
    }
    if let Some((action, arguments)) = args.split_first()
        && action == "query-mode"
    {
        return query_mode(arguments);
    }
    if let Some(action) = args.first().and_then(|arg| arg.to_str())
        && matches!(action, "check-policy" | "describe-policy")
    {
        let usage = || io::Error::other(format!("expected {action} --config PATH --mode NAME"));
        let [_, config_flag, config, mode_flag, mode] = args.as_slice() else {
            return Err(usage());
        };
        let mode = mode
            .to_str()
            .filter(|mode| !mode.is_empty() && config_flag == "--config" && mode_flag == "--mode")
            .ok_or_else(usage)?;
        return policy_probe(Path::new(config), mode, action == "check-policy");
    }
    let fleet_layout = RefCell::new(Vec::new());
    onboard_robot_control_runtime::RuntimeHost::command_line().run_fleet_with_mode_configuration(
        Hd1910Profile::validate_endpoints,
        |profile: Hd1910Profile, _, policies| {
            for policy in policies {
                qualify_board_policy(policy.policy)?;
            }
            let (fleet, joints) = profile.prepare()?;
            fleet_layout.replace(joints.clone());
            Ok((fleet, joints))
        },
        |fleet, startup| {
            Fleet::open(fleet, startup).map(|fleet| (fleet, read_host_stop as FleetStopRead<Fleet>))
        },
        |policy| match policy {
            PolicyProfile::Teaching { .. } => (ReferenceKind::Playback, false),
            PolicyProfile::Locomotion(policy) => (policy.reference_kind(), true),
        },
        |setup: Option<locomotion::Setup<attitude::Source>>, deadline, policies| {
            let walk_inputs = setup
                .map(|setup| {
                    setup.prepare(deadline, |source, tolerance| {
                        attitude::connect(source, tolerance, deadline)
                    })
                })
                .transpose()?;
            let layout = fleet_layout.take();
            let modes = policies
                .iter()
                .filter_map(locomotion_mode)
                .collect::<Vec<_>>();
            let mut loaded = walk_inputs
                .as_ref()
                .map(|inputs| inputs.load_modes(&modes, &layout, deadline))
                .transpose()?
                .unwrap_or_default();
            Ok(move |name: &str, profile: PolicyProfile| match profile {
                PolicyProfile::Teaching { teaching } => Ok(teaching.prepare()),
                PolicyProfile::Locomotion(policy) => {
                    let inputs = walk_inputs.as_ref().ok_or_else(locomotion::missing_setup)?;
                    let walk = loaded.remove(name).ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::InvalidInput,
                            "Locomotion mode was not loaded",
                        )
                    })?;
                    policy.prepare(inputs, walk)
                }
            })
        },
        (None, None),
    )
}
