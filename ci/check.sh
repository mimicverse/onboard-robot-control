#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 mimicverse.ai
# SPDX-License-Identifier: GPL-3.0-only

set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "$0")/.."

if [[ -n ${PYTHON:-} ]]; then
    py=$PYTHON
elif command -v python3.12 >/dev/null 2>&1; then
    py=$(command -v python3.12)
else
    echo "Python 3.12 is required (set PYTHON or install python3.12)." >&2
    exit 1
fi

with_simulation=0
allow_dirty=0
while (( $# )); do
    case $1 in
        --with-simulation) with_simulation=1 ;;
        --allow-dirty) allow_dirty=1 ;;
        *)
            echo 'Usage: ci/check.sh [--with-simulation] [--allow-dirty]' >&2
            exit 2
            ;;
    esac
    shift
done

if (( ! allow_dirty )); then
    source_changes=$(git status --porcelain)
    if [[ -n $source_changes ]]; then
        echo 'Software verification requires a clean checkout.' >&2
        exit 2
    fi
fi

"$py" -B ci/check_disclosure.py --self-test-onnx --repo .
for script in ci/*.sh; do
    bash -n "$script"
done
if command -v shellcheck >/dev/null 2>&1; then
    shellcheck -x -P SCRIPTDIR ci/*.sh
elif [[ ${CI:-} == true ]]; then
    echo 'shellcheck is required in CI.' >&2
    exit 1
fi
"$py" -B -c 'import ast, pathlib, sys; [ast.parse(pathlib.Path(p).read_bytes(), p) for p in sys.argv[1:]]' \
    ci/*.py simulation/mujoco/*.py

hardware_sdk=$(PYTHON="$py" ci/prepare.sh)
"$py" -B ci/dependencies.py "$hardware_sdk"
rustfmt --edition 2024 --check ci/consumer/src/main.rs ci/consumer/src/mock_body.rs ci/consumer/client/src/lib.rs
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked --offline -- -D warnings
cargo clippy --workspace --all-features --all-targets --locked --offline -- -D warnings
cargo test --workspace --locked --offline
cargo test --workspace --all-features --locked --offline

sim_python=
for candidate in "${SIM_PYTHON:-}" "$py"; do
    if [[ -n $candidate ]] && command -v "$candidate" >/dev/null 2>&1 &&
        "$candidate" -B -c 'import mujoco, numpy' >/dev/null 2>&1; then
        sim_python=$candidate
        break
    fi
done
if [[ -n $sim_python ]]; then
    "$sim_python" -B -m unittest simulation/mujoco/test_actuator.py
elif (( with_simulation )) || [[ ${CI:-} == true ]]; then
    echo 'MuJoCo and NumPy are required to run simulation/mujoco/test_actuator.py.' >&2
    exit 1
else
    echo 'WARNING: skipping simulation/mujoco/test_actuator.py (mujoco/numpy unavailable).' >&2
fi

scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT

if (( with_simulation )); then
    sim_pyo3=${PYO3_PYTHON:-${sim_python:-$py}}
    cargo fmt --manifest-path simulation/control/Cargo.toml --all -- --check
    PYO3_PYTHON="$sim_pyo3" CARGO_TARGET_DIR="$scratch/sim-control-target" \
        cargo clippy --manifest-path simulation/control/Cargo.toml --all-targets --locked --offline -- -D warnings
    PYO3_PYTHON="$sim_pyo3" CARGO_TARGET_DIR="$scratch/sim-control-target" \
        cargo test --manifest-path simulation/control/Cargo.toml --all-targets --locked --offline
fi

# Cargo identifies its temporary verification registry by path. Each candidate
# gets an isolated registry so repeated development builds use these bytes.
package_flags=(--workspace --exclude onboard-robot-control-assembly --locked --target-dir "$scratch/build")
if (( allow_dirty )); then
    package_flags+=(--allow-dirty)
fi
cargo package "${package_flags[@]}"
"$py" -B ci/check_disclosure.py --artifact "$scratch/build/package"
"$py" -B ci/dependencies.py --prepare-reference "$hardware_sdk" "$scratch/build/package" "$scratch"
"$py" -B ci/dependencies.py --reference "$hardware_sdk" \
    "$scratch"/build/package/onboard-robot-control-runtime-*.crate "$scratch"
for package in sdk core runtime locomotion teaching operator; do
    cmp LICENSE "$scratch/packages/$package/LICENSE"
done
export CARGO_TARGET_DIR="$scratch/consumer-build"
(cd "$scratch" && cargo clippy --locked --offline --all-targets -- -D warnings)
(cd "$scratch" && cargo test --locked --offline -p test-assembly)
(cd "$scratch" && cargo build --locked --offline)
operator="$CARGO_TARGET_DIR/release/onboard-robot-control-operator"
(cd "$scratch" && cargo build --release --locked --offline -p onboard-robot-control-operator)
mkdir -p "$scratch/work"
"$CARGO_TARGET_DIR/debug/test-assembly" "$scratch/work" "$operator"

if (( allow_dirty )); then
    exit 0
fi

mkdir -p target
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
