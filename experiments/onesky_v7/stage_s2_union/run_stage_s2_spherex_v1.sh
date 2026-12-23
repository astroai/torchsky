#!/usr/bin/env bash
# CANFAR GPU Launcher for Stage S2 Real SMACS 0723 JWST Broadband + SPHEREx Level-2 LVF Joint Spectral Deblending.
# Strictly uses /arc/projects/astroai/torchsky/ for ALL inputs, scripts, and outputs.
set -uo pipefail

ROOT=/arc/projects/astroai/torchsky
SCRIPTS=$ROOT/onesky/scripts/v7/stage_s2_union
OUT=$ROOT/onesky/v7/stage_s2_spherex_real_v1
mkdir -p "$OUT" /scratch/job
exec > >(tee -a "$OUT/session.log") 2>&1

echo "start $(date -u +%FT%TZ) host=$(hostname)"
nvidia-smi -L || true

cp "$ROOT/onesky/scripts/v7/test2_v3"/*.py /scratch/job/
cp "$ROOT/onesky/scripts/v7/protocol_v2"/*.py /scratch/job/
cp "$ROOT/onesky/scripts/v7/test3_spectra"/*.py /scratch/job/
cp "$SCRIPTS"/*.py /scratch/job/
cp "$0" "$OUT/run_stage_s2_spherex_v1.sh"

export PIP_CACHE_DIR=/scratch/pip-cache TMPDIR=/scratch/tmp PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"

python3 -m venv /scratch/venvS2spx
/scratch/venvS2spx/bin/pip install -q "torch==2.14.0" --index-url https://download.pytorch.org/whl/cu126
/scratch/venvS2spx/bin/pip install -q "numpy>=2.0" scipy "torchfits>=1.3.3" "torchsky>=0.6.0"

/scratch/venvS2spx/bin/python -u /scratch/job/run_stage_s2_spherex_real.py \
  --splits "$ROOT/onesky/v7/audit_s2_v1/splits_s2_SMACS_UNION.json" \
  --psflib-dir "$ROOT/calib/psflib/v1" \
  --half-arcsec 16.0 \
  --max-bb-per-filter 3 \
  --max-spx-per-det 8 \
  --max-spx-tune-per-det 3 \
  --max-atoms 18 \
  --device cuda \
  --out "$OUT/stage_s2_spherex_real.json"
rc=$?

echo "rc=$rc end=$(date -u +%FT%TZ)"
if [ "$rc" = 0 ]; then
  echo "OK $(date -u +%FT%TZ)" > "$OUT/DONE"
  exit 0
fi
exit 1
