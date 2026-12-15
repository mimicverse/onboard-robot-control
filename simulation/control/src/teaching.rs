// SPDX-FileCopyrightText: 2026 mimicverse.ai
// SPDX-License-Identifier: GPL-3.0-only

use onboard_robot_control_runtime::{BodyPolicy, PlaybackJoint};
use onboard_robot_control_teaching::Teaching;
use serde::{Deserialize, Deserializer, de};
use std::{
    collections::{BTreeMap, btree_map::Entry},
    fmt,
    time::Duration,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct TeachingProfile {
    #[serde(deserialize_with = "joint_bounds")]
    joints: BTreeMap<String, JointBounds>,
    submission_budget: Duration,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct JointBounds {
    max_velocity_rad_per_s: f64,
    max_tracking_error_rad: f64,
}

fn joint_bounds<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<BTreeMap<String, JointBounds>, D::Error> {
    struct UniqueJoints;

    impl<'de> de::Visitor<'de> for UniqueJoints {
        type Value = BTreeMap<String, JointBounds>;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("an object with one definition per Teaching joint")
        }

        fn visit_map<M: de::MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
            let mut joints = BTreeMap::new();
            while let Some((name, bounds)) = map.next_entry()? {
                match joints.entry(name) {
                    Entry::Vacant(entry) => {
                        entry.insert(bounds);
                    }
                    Entry::Occupied(entry) => {
                        return Err(de::Error::custom(format!(
                            "duplicate Teaching joint {:?}",
                            entry.key()
                        )));
                    }
                }
            }
            Ok(joints)
        }
    }

    deserializer.deserialize_map(UniqueJoints)
}

impl TeachingProfile {
    pub(crate) fn prepare(self) -> BodyPolicy {
        let joints = self.joints.into_iter().map(|(name, bounds)| {
            (
                name,
                PlaybackJoint {
                    max_velocity_rad_per_s: bounds.max_velocity_rad_per_s,
                    max_tracking_error_rad: bounds.max_tracking_error_rad,
                },
            )
        });
        BodyPolicy::playback(Teaching, joints.collect(), self.submission_budget)
    }
}
