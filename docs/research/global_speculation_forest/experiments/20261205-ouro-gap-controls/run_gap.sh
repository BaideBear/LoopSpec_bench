#!/usr/bin/env bash
set -euo pipefail
ROOT=/root/gs/forest-ouro-gap-17d
REPO=$ROOT/repo
PY=/root/gs/LoopSpec_runtime/.venvs/loopspec/bin/python
ASSETS=/root/gs/LoopSpec_runtime
COHORT=/root/gs/LoopSpec_runtime/data/loopspec_bench/cohort.json
FROZEN=/root/gs/huginn-middle12-remaining55-188c396/repo/docs/benchmarks/shared_a800_mixed64_20261202/frozen-plan.json.gz
PLAN=/root/gs/forest-ouro-gap-17d/repo/results/gap-plan.json.gz
EVIDENCE=/root/gs/huginn-middle12-remaining55-188c396/repo/docs/benchmarks/shared_a800_mixed64_20261202/evidence/a800-evidence-2026-12-03.tar.gz
export PATH=/root/gs/LoopSpec_runtime/.venvs/loopspec/bin:/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-13.0/compat
export XDG_CACHE_HOME=/root/gs/LoopSpec_runtime/cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$REPO/tests:$REPO
cd "$REPO"
$PY -m unittest test_ouro_gap_controls test_recurrent_readout_gap -q
for B in 1 16 64; do
  OUT=$REPO/results/gap-b$B
  $PY -u -m scripts.run_ouro_gap_controls --assets "$ASSETS" --cohort "$COHORT" --mixed64-plan "$FROZEN" --plan "$PLAN" --evidence "$EVIDENCE" --model ouro-1.4b --batch "$B" --output "$OUT" --input-only
  $PY -u -m scripts.run_ouro_gap_controls --assets "$ASSETS" --cohort "$COHORT" --mixed64-plan "$FROZEN" --plan "$PLAN" --evidence "$EVIDENCE" --model ouro-1.4b --batch "$B" --gpu 7 --output "$OUT"
done
