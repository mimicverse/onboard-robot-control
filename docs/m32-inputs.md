<!--
SPDX-FileCopyrightText: 2026 mimicverse.ai
SPDX-License-Identifier: GPL-3.0-only
-->

# M3.2 mode inputs

The Linux simulation package installs the four selected ONNX models and their
manifests under `payload/models/<skill-id>/`. The shared posture reference is
`payload/models/transitions/reference.json`. For the matching distribution,
`m3.2-linux-policy-corresponding-source-cbc5c7f-60e10476.tar.gz` carries the
original inputs, projection scripts and `PROJECTIONS-SHA256SUMS`. Its
`source-manifest.json` identifies each deployment manifest.

| Skill ID | Display name | Control policy contract |
| --- | --- | --- |
| `bipedal_walk` | Bipedal Walk | Body velocity |
| `quadrupedal_walk` | Quadrupedal Walk | Body velocity |
| `bipedal_to_quadrupedal` | Bipedal to Quadrupedal Transition | Forward posture reference, checkpoint 449 |
| `quadrupedal_to_bipedal` | Quadrupedal to Bipedal Transition | Reverse posture reference, checkpoint 400 |

Use the digests for the installed projection when qualifying a mode. Onboard
binds the model, manifest, calibrated joint mapping and limits in the profile.
See [model and manifest qualification](walk-model.md).

Each approved Onboard mode records the actual selected input digests and the
device or simulation qualification. Gimbal following and teaching playback
use their own assembled inputs.
