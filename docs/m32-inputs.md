<!--
SPDX-FileCopyrightText: 2026 mimicverse.ai
SPDX-License-Identifier: GPL-3.0-only
-->

# M3.2 locomotion model inputs

## Walking policies

Both policies take a commanded body velocity.

- **Walk on two legs** uses `bipedal_walk`.
- **Walk on all fours** uses `quadrupedal_walk`.

## Posture transitions

The two policies follow one shared posture reference in opposite directions.

- **Lower onto all fours** uses `bipedal_to_quadrupedal` and follows the reference forward.
- **Rise onto two legs** uses `quadrupedal_to_bipedal` and follows it in reverse.

## Model files

Each skill’s ONNX model and manifest live in `payload/models/<skill-id>/`. Both transitions use `payload/models/transitions/reference.json`. Check [Onboard releases](https://github.com/mimicverse/onboard/releases/latest) for the files available for your version.

Pin the model and its manifest by SHA-256 in the target profile. The profile also fixes joint order, calibration and limits for that model. Gimbal following and teaching playback have their own inputs. See the [model contract](walk-model.md) for tensor order, units and validation.
