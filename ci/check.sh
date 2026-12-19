#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 mimicverse.ai
# SPDX-License-Identifier: GPL-3.0-only

set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/.."

if [[ -n ${PYTHON:-} ]]; then
    py=$PYTHON
elif command -v python3.12 >/dev/null 2>&1; then
    py=$(command -v python3.12)
else
    py=$(command -v python3)
fi

grep -Ev '^(#|$)' ci/disclosure-tools.sha256 | sha256sum -c --quiet -
"$py" -B ci/check_disclosure.py --self-test-onnx --repo .
"$py" -B ci/check_code_hygiene.py --repo .
bash -n ci/check.sh
if command -v shellcheck >/dev/null 2>&1; then
    shellcheck -x -P SCRIPTDIR ci/check.sh
elif [[ ${CI:-} == true ]]; then
    echo "shellcheck is required in CI" >&2
    exit 1
fi
"$py" -B -c 'import ast, pathlib, sys; [ast.parse(pathlib.Path(p).read_bytes(), p) for p in sys.argv[1:]]' ci/*.py

cargo fmt --all -- --check
cargo clippy --workspace --all-targets --offline -- -D warnings -D dead_code -D unused_imports -D unreachable_code
cargo clippy -p onboard-robot-control-core --features test-support --all-targets --offline \
    -- -D warnings -D dead_code -D unused_imports -D unreachable_code
cargo clippy -p onboard-robot-control-sdk --no-default-features --all-targets --offline \
    -- -D warnings -D dead_code -D unused_imports -D unreachable_code
if cargo tree -p onboard-robot-control-sdk --no-default-features --offline | grep -qi serde; then
    echo "ERROR: onboard-robot-control-sdk --no-default-features pulled serde!" >&2
    exit 1
fi
cargo test --workspace --all-targets --offline
cargo test -p onboard-robot-control-sdk --no-default-features --offline

pkg_stage=$(mktemp -d)
trap 'rm -rf -- "$pkg_stage"' EXIT
cargo package -p onboard-robot-control-sdk -p onboard-robot-control-policy --locked --offline --no-verify --allow-dirty --target-dir "$pkg_stage/target"
"$py" -B ci/check_disclosure.py --artifact "$pkg_stage/target/package"
