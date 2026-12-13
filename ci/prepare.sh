#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 mimicverse.ai
# SPDX-License-Identifier: GPL-3.0-only
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "$0")/.."
if [[ -n ${PYTHON:-} ]]; then
  py="$PYTHON"
elif command -v python3.12 >/dev/null 2>&1; then
  py=$(command -v python3.12)
else
  echo "Python 3.12 is required (set PYTHON or install python3.12)." >&2
  exit 1
fi
exec "$py" -B ci/dependencies.py --prepare-sdk "$@"
