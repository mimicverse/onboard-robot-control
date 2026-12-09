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
- **Rise onto two legs** uses `quadrupedal_to_bipedal` and follows it in reverse. This transition is experimental. The robot can fall after rising, before bipedal walking takes over.

## Model files

Use the manifest for a specific version at [Onboard Releases](https://github.com/mimicverse/onboard/releases) to find and verify the matching inputs. Each skill's ONNX model and manifest live in `payload/models/<skill-id>/` in the assembled payload. Both transitions also use `payload/models/transitions/reference.json`.

Use the SHA-256 digests in the release manifest to verify each ONNX file, its model manifest and the shared transition reference. The target Profile selects those files. The loader checks the ONNX digest in each model manifest and the reference digest in each transition model's `transition_reference_sha256` metadata.

The target Profile binds the model joints to the calibrated body order, limits and execution settings. Gimbal following and teaching playback have their own inputs. See the [model contract](locomotion-model.md) for tensor order, units and validation.
