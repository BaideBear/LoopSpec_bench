#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/project_env.sh"
cd "$BENCH_PROJECT_ROOT"
.venvs/tools/bin/python scripts/dispatch_pending_wfd.py
