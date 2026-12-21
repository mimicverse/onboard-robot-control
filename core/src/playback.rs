// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Pre-validated immutable playback trajectory bank with off-RT preparation
//! and zero-allocation 50 Hz RT interpolation.

use onboard_hardware_sdk::{hal_rt::MAX_BODY_JOINTS, release::ActiveRelease};
use onboard_robot_control_sdk::{MAX_PLAYBACK_WAYPOINTS, PlaybackWaypoint};
use sha2::{Digest, Sha256};
use std::sync::Arc;

#[inline]
fn canonical_f32_le(v: f32) -> [u8; 4] {
    (if v == 0.0 { 0.0f32 } else { v }).to_le_bytes()
}

fn compute_trajectory_digest(
    release: &PlaybackReleaseBinding,
    joint_mask: u32,
    kp_scale: f32,
    kd_scale: f32,
    waypoints: &[PlaybackWaypoint],
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"onboard-playback-trajectory-v1\0");
    h.update(release.platform_digest);
    h.update(release.approval_digest);
    h.update(release.catalog_generation.to_le_bytes());
    h.update(joint_mask.to_le_bytes());
    h.update(canonical_f32_le(kp_scale));
    h.update(canonical_f32_le(kd_scale));
    h.update((waypoints.len() as u64).to_le_bytes());
    for wp in waypoints {
        h.update(wp.elapsed_ms.to_le_bytes());
        h.update(wp.joint_mask.to_le_bytes());
        for j in 0..MAX_BODY_JOINTS {
            let pos = if ((wp.joint_mask >> j) & 1) != 0 {
                wp.positions_rad[j]
            } else {
                0.0
            };
            h.update(canonical_f32_le(pos));
        }
    }
    h.finalize().into()
}

/// Maximum preloaded immutable playback trajectories held simultaneously.
pub const MAX_PLAYBACK_HANDLES: usize = 8;

/// Immutable release and platform binding attached to a pre-validated playback trajectory.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PlaybackReleaseBinding {
    pub platform_digest: [u8; 32],
    pub approval_digest: [u8; 32],
    pub catalog_generation: u64,
}

impl PlaybackReleaseBinding {
    pub fn matches_active(&self, active: &ActiveRelease) -> bool {
        self.platform_digest != [0u8; 32]
            && self.platform_digest == active.platform_digest
            && self.approval_digest == active.approval_digest
            && self.catalog_generation == active.catalog_generation
    }
}

/// Immutable pre-validated playback trajectory constructed off-RT and interpolated on the RT loop
/// with zero heap allocations.
pub struct PlaybackTrajectory {
    pub handle_id: u64,
    pub release: PlaybackReleaseBinding,
    pub joint_mask: u32,
    pub kp_scale: f32,
    pub kd_scale: f32,
    pub trajectory_digest: [u8; 32],
    pub waypoints: Box<[PlaybackWaypoint]>,
}

impl PlaybackTrajectory {
    /// Validates and constructs an immutable playback trajectory strictly off the RT thread.
    pub fn prepare_off_rt(
        handle_id: u64,
        release: PlaybackReleaseBinding,
        waypoints: Vec<PlaybackWaypoint>,
        allowed_body_mask: u32,
        kp_scale: Option<f32>,
        kd_scale: Option<f32>,
    ) -> Result<Arc<Self>, &'static str> {
        let kp_scale = kp_scale.unwrap_or(1.0);
        let kd_scale = kd_scale.unwrap_or(1.0);
        if !kp_scale.is_finite() || kp_scale < 0.0 || !kd_scale.is_finite() || kd_scale < 0.0 {
            return Err("playback gain scales must be finite and non-negative");
        }
        if handle_id == 0 {
            return Err("playback handle id must be non-zero");
        }
        if allowed_body_mask == 0 {
            return Err("topology body mask must be non-zero");
        }
        if waypoints.is_empty() || waypoints.len() > MAX_PLAYBACK_WAYPOINTS {
            return Err("playback trajectory must contain 1 to 4096 waypoints");
        }
        let joint_mask = waypoints[0].joint_mask;
        let mut prev_ms = None;
        for wp in &waypoints {
            wp.validate()?;
            if (wp.joint_mask & !allowed_body_mask) != 0 {
                return Err("playback waypoint joint mask exceeds configured body joints");
            }
            if wp.joint_mask != joint_mask {
                return Err("playback waypoints must use the same joint mask");
            }
            if let Some(prev) = prev_ms
                && wp.elapsed_ms <= prev
            {
                return Err("playback waypoint timestamps must be strictly increasing");
            }
            prev_ms = Some(wp.elapsed_ms);
        }
        let trajectory_digest =
            compute_trajectory_digest(&release, joint_mask, kp_scale, kd_scale, &waypoints);
        Ok(Arc::new(Self {
            handle_id,
            release,
            joint_mask,
            kp_scale,
            kd_scale,
            trajectory_digest,
            waypoints: waypoints.into_boxed_slice(),
        }))
    }

    /// Interpolates joint targets at `elapsed_ms` with zero heap allocations.
    /// Returns `true` when the final waypoint has been reached.
    pub fn sample_rt(&self, elapsed_ms: u32, out_targets: &mut [f32; MAX_BODY_JOINTS]) -> bool {
        let Some((first, last)) = self.waypoints.first().zip(self.waypoints.last()) else {
            return true;
        };
        if elapsed_ms <= first.elapsed_ms {
            *out_targets = first.positions_rad;
            return elapsed_ms >= last.elapsed_ms;
        }
        if elapsed_ms >= last.elapsed_ms {
            *out_targets = last.positions_rad;
            return true;
        }
        for pair in self.waypoints.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            if elapsed_ms <= b.elapsed_ms {
                let span = (b.elapsed_ms - a.elapsed_ms).max(1) as f32;
                let alpha = (elapsed_ms - a.elapsed_ms) as f32 / span;
                for (j, dst) in out_targets.iter_mut().enumerate() {
                    *dst = a.positions_rad[j] + alpha * (b.positions_rad[j] - a.positions_rad[j]);
                }
                return false;
            }
        }
        *out_targets = last.positions_rad;
        true
    }
}

struct PreparedPlaybackSlot {
    boot_id: u128,
    trajectory: Arc<PlaybackTrajectory>,
}

/// Fixed-capacity bank of pre-validated immutable playback trajectories bound to `boot_id`.
pub struct PlaybackBank {
    #[cfg(any(test, feature = "test-support"))]
    next_handle_id: u64,
    slots: [Option<PreparedPlaybackSlot>; MAX_PLAYBACK_HANDLES],
    cursor: usize,
}

impl Default for PlaybackBank {
    fn default() -> Self {
        Self::new()
    }
}

impl PlaybackBank {
    pub fn new() -> Self {
        Self {
            #[cfg(any(test, feature = "test-support"))]
            next_handle_id: 1,
            slots: std::array::from_fn(|_| None),
            cursor: 0,
        }
    }

    #[cfg(any(test, feature = "test-support"))]
    pub const fn peek_next_handle_id(&self) -> u64 {
        self.next_handle_id
    }

    /// Installs an already-validated off-RT [`PlaybackTrajectory`] bound to `boot_id` into a fixed
    /// slot with zero heap allocation and zero heap deallocation on the RT thread.
    ///
    /// Any evicted trajectory is returned to the caller so `Drop` executes off-RT.
    pub fn insert_prepared_rt(
        &mut self,
        boot_id: u128,
        trajectory: Arc<PlaybackTrajectory>,
    ) -> Option<Arc<PlaybackTrajectory>> {
        #[cfg(any(test, feature = "test-support"))]
        {
            let next = trajectory.handle_id.saturating_add(1);
            if next > self.next_handle_id {
                self.next_handle_id = next;
            }
        }
        let slot_idx = self.cursor;
        self.cursor = (self.cursor + 1) % MAX_PLAYBACK_HANDLES;
        self.slots[slot_idx]
            .replace(PreparedPlaybackSlot {
                boot_id,
                trajectory,
            })
            .map(|evicted| evicted.trajectory)
    }

    /// Looks up a preloaded trajectory by `handle_id` with zero heap allocations.
    pub fn get_rt(&self, handle_id: u64) -> Option<&PlaybackTrajectory> {
        self.slots
            .iter()
            .flatten()
            .find(|slot| slot.trajectory.handle_id == handle_id)
            .map(|slot| slot.trajectory.as_ref())
    }

    /// Acquires `(prepared_boot_id, Arc<PlaybackTrajectory>)` for an active playback session via an
    /// atomic refcount increment (zero heap allocations).
    pub fn clone_handle_rt(&self, handle_id: u64) -> Option<(u128, Arc<PlaybackTrajectory>)> {
        self.slots
            .iter()
            .flatten()
            .find(|slot| slot.trajectory.handle_id == handle_id)
            .map(|slot| (slot.boot_id, Arc::clone(&slot.trajectory)))
    }
}
