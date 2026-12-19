// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! First-ingress frozen [`StartIntent`] CAS identity and subsystem [`ResourceMask`].
//!
//! Once authorized by a valid [`StartIntent`] CAS, motion remains active until explicit
//! `Stop` / `Release`, `E-Stop`, finite program completion, or safety/inference fault.

#[cfg(feature = "json-rpc")]
use serde::{Deserialize, Serialize};

/// Controlled subsystem resource scope bitmask.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[cfg_attr(feature = "json-rpc", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "json-rpc", serde(transparent))]
pub struct ResourceMask(pub u8);

impl ResourceMask {
    pub const NONE: Self = Self(0);
    pub const BODY: Self = Self(1 << 0);
    pub const GIMBAL: Self = Self(1 << 1);
    pub const ALL: Self = Self(Self::BODY.0 | Self::GIMBAL.0);

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    pub const fn is_valid(self) -> bool {
        (self.0 & !Self::ALL.0) == 0 && !self.is_empty()
    }

    pub const fn contains(self, required: Self) -> bool {
        (self.0 & required.0) == required.0
    }
}

/// Minimal CAS admission intent frozen at ingress before starting body motion.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[cfg_attr(feature = "json-rpc", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "json-rpc", serde(deny_unknown_fields))]
pub struct StartIntent {
    pub expected_boot_id: u128,
    pub expected_generation: u64,
    pub scope: ResourceMask,
    pub platform_digest: [u8; 32],
    pub approval_digest: [u8; 32],
    pub catalog_generation: u64,
}

impl StartIntent {
    pub fn validate_structural(&self) -> Result<(), &'static str> {
        if self.expected_boot_id == 0 {
            return Err("start intent requires a non-zero boot id");
        }
        if !self.scope.is_valid() {
            return Err("start intent requires a valid non-empty resource scope");
        }
        if !onboard_hardware_sdk::release::has_core_release_binding(
            &self.platform_digest,
            &self.approval_digest,
            self.catalog_generation,
        ) {
            return Err(
                "start intent requires non-zero release binding digests and catalog generation",
            );
        }
        Ok(())
    }
}
