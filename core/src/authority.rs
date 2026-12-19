// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Single active-motion owner ledger: `StartIntent` CAS, monotonic body & gimbal generations,
//! unified authority handover (`take_authority_rt`), and per-generation sequence watermarks.
//!
//! [`MotionPhase`] (`Idle` / `Active` / `Stopping` / `HoldSettled` / `Completed` / `Faulted`) is
//! the single source of truth for external write gating; every `StartIntent`, `Stop`, `Release`,
//! `TakeAuthority`, `TakeAuthorityAndExit`, idle E-Stop, and revocation strictly advances
//! `generation` and resets the writer session watermark.
//! All hot-path checks operate on fixed inline fields (`(0, 0, 0)` allocs).

use onboard_robot_control_sdk::{
    ControlErrorCode, GimbalCommandKind, GimbalControlSpec, MotionPhase, ResourceMask, StartIntent,
};

/// Zero-allocation rejection reason for admission, generation, and sequence checks.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AuthorityRejection {
    pub code: ControlErrorCode,
    pub message: &'static str,
}

impl AuthorityRejection {
    pub const fn new(code: ControlErrorCode, message: &'static str) -> Self {
        Self { code, message }
    }
}

const fn rej(code: ControlErrorCode, message: &'static str) -> AuthorityRejection {
    AuthorityRejection::new(code, message)
}

/// Strictly monotonic sequence watermark (`sequence >= 1`, `sequence > high_water`).
#[derive(Clone, Copy, Debug, Default)]
pub struct SequenceWatermark {
    high_water: u64,
}

impl SequenceWatermark {
    pub const fn new() -> Self {
        Self { high_water: 0 }
    }

    pub fn reset(&mut self) {
        self.high_water = 0;
    }

    /// Rejects `sequence == 0` as well as any duplicate or stale sequence. Zero allocations.
    pub fn accept(&mut self, sequence: u64) -> Result<(), AuthorityRejection> {
        if sequence == 0 || sequence <= self.high_water {
            return Err(rej(
                ControlErrorCode::SequenceViolation,
                "command sequence must be strictly increasing (>= 1)",
            ));
        }
        self.high_water = sequence;
        Ok(())
    }
}

/// Independent gimbal generation and sequence watermark session state.
///
/// Gimbal operational/stop lifecycle lives solely on `GimbalOperation`.
#[derive(Clone, Copy, Debug)]
pub struct GimbalAuthority {
    pub generation: u64,
    pub sequence_watermark: SequenceWatermark,
}

impl Default for GimbalAuthority {
    fn default() -> Self {
        Self::new()
    }
}

impl GimbalAuthority {
    pub const fn new() -> Self {
        Self {
            generation: 1,
            sequence_watermark: SequenceWatermark::new(),
        }
    }

    pub fn bump_generation_rt(&mut self) -> u64 {
        self.sequence_watermark.reset();
        self.generation = self.generation.saturating_add(1);
        self.generation
    }
}

/// Atomic authority handover result returned by [`AuthorityLedger::take_authority_rt`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AuthorityTakeover {
    pub authority_epoch: u64,
    pub generation: u64,
    pub gimbal_generation: u64,
}

/// Release-bound identity checked during atomic [`StartIntent`] CAS admission.
#[derive(Clone, Copy, Debug)]
pub struct AdmissionRelease {
    pub active_platform_digest: [u8; 32],
    pub active_approval_digest: [u8; 32],
    pub active_catalog_generation: u64,
}

/// Single active-motion owner ledger: `StartIntent` CAS, monotonic body & gimbal generations,
/// and per-generation sequence watermarks.
pub struct AuthorityLedger {
    boot_id: u128,
    authority_epoch: u64,
    generation: u64,
    sequence_watermark: SequenceWatermark,
    gimbal: GimbalAuthority,
}

impl AuthorityLedger {
    pub const fn new(boot_id: u128) -> Self {
        Self {
            boot_id,
            authority_epoch: 1,
            generation: 1,
            sequence_watermark: SequenceWatermark::new(),
            gimbal: GimbalAuthority::new(),
        }
    }

    pub const fn boot_id(&self) -> u128 {
        self.boot_id
    }

    pub const fn authority_epoch(&self) -> u64 {
        self.authority_epoch
    }

    pub fn bump_authority_epoch_rt(&mut self) -> u64 {
        self.authority_epoch = self.authority_epoch.saturating_add(1);
        self.authority_epoch
    }

    /// Atomic authority handover transaction: advances `authority_epoch`,
    /// body `generation`, and gimbal `generation`, resetting BOTH body and gimbal sequence
    /// watermarks so the new writer generation starts cleanly at `sequence = 1`.
    pub fn take_authority_rt(&mut self) -> AuthorityTakeover {
        self.authority_epoch = self.authority_epoch.saturating_add(1);
        self.generation = self.generation.saturating_add(1);
        self.sequence_watermark.reset();
        let gimbal_generation = self.gimbal.bump_generation_rt();
        AuthorityTakeover {
            authority_epoch: self.authority_epoch,
            generation: self.generation,
            gimbal_generation,
        }
    }

    pub fn check_expected_authority_epoch(&self, expected: u64) -> Result<(), AuthorityRejection> {
        if expected != 0 && expected == self.authority_epoch {
            Ok(())
        } else {
            Err(rej(
                ControlErrorCode::AuthorityEpochMismatch,
                "authority epoch mismatch",
            ))
        }
    }

    pub const fn generation(&self) -> u64 {
        self.generation
    }

    pub const fn gimbal(&self) -> &GimbalAuthority {
        &self.gimbal
    }

    pub fn gimbal_mut(&mut self) -> &mut GimbalAuthority {
        &mut self.gimbal
    }

    /// Validates an optional caller-supplied `expected_generation` CAS guard.
    pub fn check_expected_generation(
        &self,
        expected: Option<u64>,
        msg: &'static str,
    ) -> Result<(), AuthorityRejection> {
        if let Some(exp) = expected
            && exp != self.generation
        {
            return Err(rej(ControlErrorCode::StaleGeneration, msg));
        }
        Ok(())
    }

    /// Atomic body `StartIntent` CAS admission: enforces structural validity,
    /// mandatory `ResourceMask::BODY` scope, boot/generation CAS, and release digest parity.
    pub fn admit_start_intent(
        &mut self,
        intent: &StartIntent,
        release: AdmissionRelease,
    ) -> Result<u64, AuthorityRejection> {
        if intent.validate_structural().is_err() {
            return Err(rej(
                ControlErrorCode::InvalidRequest,
                "malformed start intent",
            ));
        }
        if !intent.scope.contains(ResourceMask::BODY) {
            return Err(rej(
                ControlErrorCode::InvalidRequest,
                "body start requires body resource scope",
            ));
        }
        if intent.expected_boot_id != self.boot_id {
            return Err(rej(ControlErrorCode::StaleGeneration, "boot id mismatch"));
        }
        if intent.expected_generation != self.generation {
            return Err(rej(
                ControlErrorCode::StaleGeneration,
                "generation mismatch",
            ));
        }
        if intent.platform_digest != release.active_platform_digest
            || intent.approval_digest != release.active_approval_digest
            || intent.catalog_generation != release.active_catalog_generation
        {
            return Err(rej(
                ControlErrorCode::ReleaseMismatch,
                "start intent does not match the active release",
            ));
        }
        self.generation = self.generation.saturating_add(1);
        self.sequence_watermark.reset();
        Ok(self.generation)
    }

    /// Pure (non-mutating) identity and generation verification for active (non-`Stop`) gimbal
    /// commands: enforces both `expected_gimbal_generation` and non-zero matching
    /// `expected_boot_id`.
    pub fn check_active_gimbal_identity(
        &self,
        expected_boot_id: u128,
        expected_gimbal_generation: u64,
    ) -> Result<(), AuthorityRejection> {
        if expected_gimbal_generation != self.gimbal.generation {
            return Err(rej(
                ControlErrorCode::StaleGeneration,
                "gimbal generation mismatch",
            ));
        }
        if expected_boot_id == 0 || expected_boot_id != self.boot_id {
            return Err(rej(
                ControlErrorCode::StaleGeneration,
                "gimbal boot id mismatch",
            ));
        }
        Ok(())
    }

    /// Pure (non-mutating) identity and generation verification for gimbal commands:
    /// always enforces `expected_gimbal_generation == current gimbal generation`, and enforces
    /// non-zero matching `expected_boot_id` for all non-`Stop` commands (`Stop` bypasses `boot_id`
    /// and safety gates).
    pub fn check_gimbal_command_identity(
        &self,
        spec: &GimbalControlSpec,
    ) -> Result<(), AuthorityRejection> {
        if spec.cmd == GimbalCommandKind::Stop {
            if spec.expected_gimbal_generation != self.gimbal.generation {
                return Err(rej(
                    ControlErrorCode::StaleGeneration,
                    "gimbal generation mismatch",
                ));
            }
            return Ok(());
        }
        self.check_active_gimbal_identity(spec.expected_boot_id, spec.expected_gimbal_generation)
    }

    /// Post-safety commit for a validated non-`Stop` gimbal command: advances the
    /// sequence watermark ONLY after all safety gates pass so rejected commands never consume
    /// sequence numbers.
    pub fn commit_gimbal_command_rt(&mut self, sequence: u64) -> Result<u64, AuthorityRejection> {
        self.gimbal.sequence_watermark.accept(sequence)?;
        Ok(self.gimbal.generation)
    }

    /// Single-owner validation and commit for active gimbal commands.
    pub fn admit_gimbal_command(
        &mut self,
        spec: &GimbalControlSpec,
    ) -> Result<u64, AuthorityRejection> {
        self.check_gimbal_command_identity(spec)?;
        self.commit_gimbal_command_rt(spec.sequence)
    }

    /// Validates an in-session input update (`UpdateManual` / `UpdatePolicyInput`) using
    /// [`MotionPhase`] as the single source of truth for external write gating.
    pub fn validate_input_update(
        &mut self,
        expected_boot_id: u128,
        generation: u64,
        sequence: u64,
        phase: MotionPhase,
    ) -> Result<(), AuthorityRejection> {
        if expected_boot_id == 0 || expected_boot_id != self.boot_id {
            return Err(rej(
                ControlErrorCode::StaleGeneration,
                "boot id mismatch on input update",
            ));
        }
        match phase {
            MotionPhase::Active => {
                if generation != self.generation {
                    return Err(rej(
                        ControlErrorCode::StaleGeneration,
                        "generation mismatch on input update",
                    ));
                }
                self.sequence_watermark.accept(sequence)
            }
            MotionPhase::Stopping | MotionPhase::HoldSettled | MotionPhase::Completed => Err(rej(
                ControlErrorCode::HoldSettledRevival,
                "external input writes are closed while motion is stopping, settled, or completed",
            )),
            MotionPhase::Idle | MotionPhase::Faulted => Err(rej(
                ControlErrorCode::StaleGeneration,
                "no active writable motion for input update",
            )),
        }
    }

    /// Bumps generation immediately (`Stop` / idle E-Stop) and resets the writer watermark
    /// so any in-flight `StartIntent` or stale input sequence is fenced fail-closed.
    pub fn bump_generation_rt(&mut self) -> u64 {
        self.sequence_watermark.reset();
        self.generation = self.generation.saturating_add(1);
        self.generation
    }

    /// Ends active body ownership completely, resets sequence watermark, and bumps `generation`.
    pub fn revoke_body_authority_rt(&mut self) -> u64 {
        self.bump_generation_rt()
    }
}
