#!/usr/bin/env bash
# CANFAR GPU job (one GPU slice): the W1 smoke run and, if it passes, the pilot, in one session.
# The smoke run is run_ssl_wide_w1.sh end to end with short settings (SMOKE_STEPS steps, one
# seed, few injections, 4 predicted boxes, a coarse embedding grid, a random subset of the
# spec-z objects, and the read profile). It checks the real inputs (vault reads, zero points, zensus and photo-z columns) and measures
# the peak GPU memory and the throughput (with BATCH=auto, the training batch that fits the
# GPU, which the pilot then uses); its numbers are not results. The
# pilot then reuses what the smoke run left on this session's scratch (virtual environment,
# vault cache) and in its run directory (manifest, calibration, batch size), and skips the
# tests, so the second run starts at training. Every other variable of run_ssl_wide_w1.sh
# (FIELD, EXTERNAL, EXTRA, PROBES, ...) applies to both runs; OUT names the pilot's directory.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=/arc/projects/astroai/torchsky
SMOKE_OUT=${SMOKE_OUT:-$ROOT/onesky/v7/ssl_w1_smoke}
PILOT_OUT=${OUT:-$ROOT/onesky/v7/ssl_w1_pilot}
SMOKE_STEPS=${SMOKE_STEPS:-50}
export SCRATCH=${SCRATCH:-/scratch}
[ "$SMOKE_OUT" != "$PILOT_OUT" ] || { echo "SMOKE_OUT and OUT must differ"; exit 1; }
# The staged scripts are the ones stage_scripts.sh hashed (an upload can be partial).
if [ -f "$HERE/SHA256SUMS" ]; then
  (cd "$HERE" && sha256sum --quiet -c SHA256SUMS) \
    || { echo "staged scripts differ from SHA256SUMS: stage again"; exit 1; }
fi

echo "=== smoke run -> $SMOKE_OUT ($(date -u +%FT%TZ)) ==="
STEPS=$SMOKE_STEPS DEC_STEPS=$SMOKE_STEPS SEEDS=0 N_INJECT=${SMOKE_N_INJECT:-30} \
  PRED_MAX_BOXES=${SMOKE_PRED_MAX_BOXES:-4} PROFILE=${SMOKE_PROFILE:-1} \
  GRID_STEP=${SMOKE_GRID_STEP:-120} SPECZ_SAMPLE=${SMOKE_SPECZ_SAMPLE:-5000} \
  OUT=$SMOKE_OUT bash "$HERE/run_ssl_wide_w1.sh" \
  || { echo "smoke run failed: the pilot was not started"; exit 1; }
[ -f "$SMOKE_OUT/DONE" ] && [ -f "$SMOKE_OUT/batch.txt" ] \
  || { echo "smoke run left no DONE or batch.txt: the pilot was not started"; exit 1; }

echo "=== pilot -> $PILOT_OUT ($(date -u +%FT%TZ)) ==="
mkdir -p "$PILOT_OUT"
[ -d "$SMOKE_OUT/batch_fit" ] && cp -r "$SMOKE_OUT/batch_fit" "$PILOT_OUT/"
PY=${PY:-$SCRATCH/venvSSLW1/bin/python} REGION_FROM=$SMOKE_OUT \
  BATCH=$(cat "$SMOKE_OUT/batch.txt") TESTS=0 OUT=$PILOT_OUT bash "$HERE/run_ssl_wide_w1.sh"
