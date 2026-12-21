#!/usr/bin/env bash
# CANFAR Single-GPU Chained Launcher (v4) for Stage S2 Multi-Space Depth-Preservation ("Do No Harm"):
#   1. miri_depth    (NIRCam F277W + MIRI F1000W)
#   2. spitzer_depth (NIRCam F277W + 20x coarser Spitzer IRAC Ch1)
#   3. uvis_depth    (NIRCam F277W + 0.59um optical HST WFC3/UVIS F606W)
# Fixes vs v3 (caught by live v3 run!):
#   - register_exposures_xcorr physical 1.0" exclusion radius & strong-peak acceptance (registers MIRI -0.065" offset!)
#   - Fisher-weighted per-exposure zero-mean frame gauge using exp.wcs.pix_scale_arcsec (zero frame drag!)
#   - Exact centered odd point stamp & bounds in _local_stamp_approx (fixes 40x40 Spitzer IndexError!)
#   - PHTFLAM1/2 fallback + skip uncalibrated archival BUNIT=COUNTS HST files (loads 12 calibrated UVIS FLCs!)
# Strictly uses /arc/projects/astroai/torchsky/ for ALL inputs, scripts, and outputs.
set -uo pipefail

ROOT=/arc/projects/astroai/torchsky
PKG=$ROOT/onesky/scripts/v7/stage_s2_v4_pkg
OUT_BASE=$ROOT/onesky/v7/stage_s2_depth_v4
mkdir -p "$OUT_BASE" /scratch/job
exec > >(tee -a "$OUT_BASE/session.log") 2>&1

echo "start $(date -u +%FT%TZ) host=$(hostname)"
nvidia-smi -L || true

# Self-contained versioned package (never touches running test2_v3 / test2_v4 scripts!)
cp "$PKG"/*.py /scratch/job/
cp "$0" "$OUT_BASE/run_stage_s2_depth_v4.sh"

export PIP_CACHE_DIR=/scratch/pip-cache TMPDIR=/scratch/tmp PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"

python3 -m venv /scratch/venvS2v4
/scratch/venvS2v4/bin/pip install -q "torch==2.14.0" --index-url https://download.pytorch.org/whl/cu126
/scratch/venvS2v4/bin/pip install -q "numpy>=2.0" scipy "torchfits>=1.3.3" "torchsky>=0.6.0"
PY=/scratch/venvS2v4/bin/python
"$PY" -c "import torch, torchfits, torchsky; print('versions:', torch.__version__, 'torchfits:', torchfits.__version__, 'torchsky:', torchsky.__version__, 'gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"

SPLITS="$ROOT/onesky/v7/audit_s2_v1/splits_s2_SMACS_UNION.json"
PSFLIB="$ROOT/calib/psflib/v1"
RC_ALL=0

run_depth () {
  local MODE="$1" SHAL_INST="$2" SHAL_FILT="$3" HALF="$4"
  local OUT="$ROOT/onesky/v7/stage_s2_${MODE}_v4"
  mkdir -p "$OUT"
  echo "================================================================"
  echo "=== STAGE S2 v4 DEPTH PRESERVATION: $MODE ($SHAL_INST/$SHAL_FILT) $(date -u +%FT%TZ) ==="
  echo "================================================================"
  "$PY" -u /scratch/job/run_stage_s2_union.py \
    --splits "$SPLITS" \
    --psflib-dir "$PSFLIB" \
    --deep-inst NIRCAM \
    --deep-filter F277W \
    --shallow-inst "$SHAL_INST" \
    --shallow-filter "$SHAL_FILT" \
    --half-arcsec "$HALF" \
    --device cuda \
    --out "$OUT/depth_preservation_${MODE}.json"
  local rc=$?
  echo "=== $MODE rc=$rc $(date -u +%FT%TZ) ==="
  if [ "$rc" = 0 ]; then
    echo "OK $(date -u +%FT%TZ)" > "$OUT/DONE"
  else
    RC_ALL=1
  fi
}

run_depth miri_depth    MIRI         F1000W   24.0
run_depth spitzer_depth SPITZER_IRAC IRAC_CH1 24.0
run_depth uvis_depth    WFC3_UVIS    F606W    20.0

echo "ALL DONE rc=$RC_ALL end=$(date -u +%FT%TZ)"
if [ "$RC_ALL" = 0 ]; then
  echo "OK $(date -u +%FT%TZ)" > "$OUT_BASE/DONE"
  exit 0
fi
exit 1
