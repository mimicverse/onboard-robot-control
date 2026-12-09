#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 mimicverse.ai
# SPDX-License-Identifier: GPL-3.0-only

set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "$0")/.."
if (( $# )); then
    echo 'Usage: ci/check.sh' >&2
    exit 2
fi
source_changes=$(git status --porcelain)
if [[ -n $source_changes ]]; then
    echo 'Software verification requires a clean checkout.' >&2
    exit 2
fi
python3 ci/check_disclosure.py --repo .
hardware_sdk=$(ci/prepare.sh)
python3 ci/dependencies.py "$hardware_sdk"
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo clippy --workspace --all-features --all-targets --locked -- -D warnings
cargo test --workspace --locked
cargo test --workspace --all-features --locked
if python3 -B -c 'import mujoco, numpy' >/dev/null 2>&1; then
    python3 -B -m unittest simulation/mujoco/test_actuator.py
fi

scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
# Cargo identifies its temporary verification registry by path. Each candidate
# gets an isolated registry so repeated 0.1.0 development builds use these bytes.
cargo package --workspace --exclude onboard-robot-control-assembly \
    --locked --target-dir "$scratch/build"
python3 ci/dependencies.py --prepare-reference "$hardware_sdk" "$scratch/build/package" "$scratch"
python3 ci/dependencies.py --reference "$hardware_sdk" \
    "$scratch"/build/package/onboard-robot-control-runtime-*.crate "$scratch"
for package in sdk core runtime locomotion teaching operator; do
    cmp LICENSE "$scratch/packages/$package/LICENSE"
done
export CARGO_TARGET_DIR="$scratch/consumer-build"
(cd "$scratch" && cargo build --locked --offline)
operator="$CARGO_TARGET_DIR/release/onboard-robot-control-operator"
(cd "$scratch" && cargo build --release --locked --offline -p onboard-robot-control-operator)
mkdir -p "$scratch/work"
"$CARGO_TARGET_DIR/debug/test-assembly" "$scratch/work" "$operator"

publish=$(mktemp -d target/.check-output.XXXXXXXX)
trap 'rm -rf -- "$scratch" "$publish"' EXIT
mkdir "$publish/package" "$publish/verification"
cp "$scratch"/build/package/*.crate "$publish/package/"
cp "$operator" "$publish/verification/"

for directory in package verification; do
    if [[ -e target/$directory || -L target/$directory ]]; then
        mv -T -- "target/$directory" "$publish/previous-$directory"
    fi
    mv -T -- "$publish/$directory" "target/$directory"
done
