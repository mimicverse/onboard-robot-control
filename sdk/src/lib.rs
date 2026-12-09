// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

//! Robot Control client and policy contracts. A connection never supplies its own identity.

mod policy;
mod protocol;
mod transport;

pub use policy::*;
pub use protocol::*;
pub use transport::*;
