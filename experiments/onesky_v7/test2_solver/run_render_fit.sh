#!/usr/bin/env bash
# CANFAR job: render a saved SMACS stage-one fit on full detectors (data, model, variance, atoms)
# and write its metrics per exposure. Nothing is fitted but one level per exposure.
# Usage: run_render_fit.sh <checkpoint under onesky/v7> <output folder name> [fit record under onesky/v7]
# Inputs, scripts and outputs under /arc/projects/astroai/torchsky/ only.
set -uo pipefail

ROOT=/arc/projects/astroai/torchsky
CKPT="$ROOT/onesky/v7/$1"
OUT="$ROOT/onesky/v7/$2"
REC="${3:-}"
mkdir -p "$OUT" /scratch/job
exec > >(tee -a "$OUT/session.log") 2>&1

echo "start $(date -u +%FT%TZ) host=$(hostname) ckpt=$CKPT"
cp "$ROOT/onesky/scripts/v7/test2_v5"/*.py /scratch/job/
cp "$ROOT/onesky/scripts/v7/render_fit/render_saved_fit.py" /scratch/job/
cp "$0" "$OUT/run_render_fit.sh"
(cd /scratch/job && sha256sum ./*.py) > "$OUT/scripts.sha256"

export PIP_CACHE_DIR=/scratch/pip-cache TMPDIR=/scratch/tmp PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"
python3 -m venv /scratch/venvRender
/scratch/venvRender/bin/pip install -q "torch==2.14.0" --index-url https://download.pytorch.org/whl/cu126
/scratch/venvRender/bin/pip install -q "numpy>=2.0" scipy "torchfits>=1.3.3"
PY=/scratch/venvRender/bin/python
DEV=$("$PY" -c "import torch; print('cuda' if torch.cuda.is_available() else 'cpu')")
echo "device=$DEV"

EXTRA=()
if [ -n "$REC" ]; then EXTRA+=(--fit-record "$ROOT/onesky/v7/$REC"); fi
"$PY" -u /scratch/job/render_saved_fit.py \
  --splits-smacs "$ROOT/onesky/scripts/v7/protocol_v2/splits_v2_SMACS.json" \
  --psflib-dir "$ROOT/calib/psflib/v1" \
  --ckpt "$CKPT" \
  --out-dir "$OUT" \
  --device "$DEV" \
  --dump-auto "${EXTRA[@]}"
rc=$?
echo "rc=$rc end=$(date -u +%FT%TZ)"
if [ "$rc" = 0 ]; then echo "OK $(date -u +%FT%TZ)" > "$OUT/DONE"; else echo "FAILED rc=$rc" > "$OUT/FAILED"; fi
sleep 20
exit "$rc"
