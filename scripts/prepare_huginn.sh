#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/project_env.sh"
cd "$BENCH_PROJECT_ROOT"
export HF_HUB_DISABLE_XET=1 HF_XET_CHUNK_CACHE_SIZE_BYTES=0
.venvs/tools/bin/python - <<'PY'
from bench.assets import download_models, record_model_sources, verify_models
from bench.common import ROOT
sources=ROOT/'local/preparation/huginn_model_sources.json'
record_model_sources(['huginn-3.5b'], sources)
download_models(ROOT/'models', ['huginn-3.5b'])
verify_models(ROOT/'models', ['huginn-3.5b'], sources)
PY
