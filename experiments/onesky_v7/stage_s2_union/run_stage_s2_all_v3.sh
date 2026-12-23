#!/usr/bin/env bash
# CANFAR Single-GPU Chained Launcher (v3, PBB-accelerated via test2_v4!) for ALL 4 Stage S2 Experiments:
#   1. miri_depth    (NIRCam F277W + MIRI F1000W Depth-Preservation Gate)
#   2. spitzer_depth (NIRCam F277W + 20x coarser Spitzer IRAC Ch1 Depth-Preservation Gate)
#   3. uvis_depth    (NIRCam F277W + 0.59um optical HST WFC3/UVIS F606W Depth-Preservation Gate)
#   4. spherex_real  (JWST broadband + real SPHEREx D1-D6 LVF spectral deblending + unseen F200W
#                     + blind external cross-match against 273 NED MUSE/JWST spec-z!)
# Strictly uses /arc/projects/astroai/torchsky/ for ALL inputs, scripts, and outputs.
set -uo pipefail

ROOT=/arc/projects/astroai/torchsky
SCRIPTS=$ROOT/onesky/scripts/v7/stage_s2_union
OUT_BASE=$ROOT/onesky/v7/stage_s2_all_v3
mkdir -p "$OUT_BASE" /scratch/job
exec > >(tee -a "$OUT_BASE/session.log") 2>&1

echo "start $(date -u +%FT%TZ) host=$(hostname)"
nvidia-smi -L || true

# Pull PBB-accelerated test2_v4 + all required Stage S2 & S3 transitive dependencies
cp "$ROOT/onesky/scripts/v7/test2_v4"/*.py /scratch/job/
cp "$ROOT/onesky/scripts/v7/protocol_v2"/*.py /scratch/job/
cp "$ROOT/onesky/scripts/v7/test3_spectra"/*.py /scratch/job/
cp "$ROOT/onesky/scripts/v7/test6_measurement"/*.py /scratch/job/
cp "$ROOT/onesky/scripts/v7/test7_multi_instrument"/*.py /scratch/job/
cp "$SCRIPTS"/*.py /scratch/job/
cp "$0" "$OUT_BASE/run_stage_s2_all_v3.sh"

export PIP_CACHE_DIR=/scratch/pip-cache TMPDIR=/scratch/tmp PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"

python3 -m venv /scratch/venvS2v3
/scratch/venvS2v3/bin/pip install -q "torch==2.14.0" --index-url https://download.pytorch.org/whl/cu126
/scratch/venvS2v3/bin/pip install -q "numpy>=2.0" scipy "torchfits>=1.3.3" "torchsky>=0.6.0"
PY=/scratch/venvS2v3/bin/python
"$PY" -c "import torch, torchfits, torchsky; print('versions:', torch.__version__, 'torchfits:', torchfits.__version__, 'torchsky:', torchsky.__version__, 'gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"

SPLITS="$ROOT/onesky/v7/audit_s2_v1/splits_s2_SMACS_UNION.json"
PSFLIB="$ROOT/calib/psflib/v1"
TRUTH="$ROOT/data/smacs0723/union/truth/smacs0723_specz_ned_truth.json"

RC_ALL=0

run_depth () {
  local MODE="$1" SHAL_INST="$2" SHAL_FILT="$3" HALF="$4"
  local OUT="$ROOT/onesky/v7/stage_s2_${MODE}_v3"
  mkdir -p "$OUT"
  echo "================================================================"
  echo "=== STAGE S2 v3 DEPTH PRESERVATION: $MODE ($SHAL_INST/$SHAL_FILT) $(date -u +%FT%TZ) ==="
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

OUT_SPX="$ROOT/onesky/v7/stage_s2_spherex_real_v3"
mkdir -p "$OUT_SPX"
echo "================================================================"
echo "=== STAGE S2 v3 REAL JWST + SPHEREX LVF DEBLENDING $(date -u +%FT%TZ) ==="
echo "================================================================"
"$PY" -u /scratch/job/run_stage_s2_spherex_real.py \
  --splits "$SPLITS" \
  --psflib-dir "$PSFLIB" \
  --half-arcsec 16.0 \
  --max-bb-per-filter 3 \
  --max-spx-per-det 8 \
  --max-spx-tune-per-det 3 \
  --max-atoms 18 \
  --device cuda \
  --out "$OUT_SPX/stage_s2_spherex_real.json"
rc_spx=$?
echo "=== spherex_real rc=$rc_spx $(date -u +%FT%TZ) ==="
if [ "$rc_spx" = 0 ]; then
  if [ -f "$TRUTH" ]; then
    echo "=== BLIND EXTERNAL NED SPEC-Z SCORING ==="
    "$PY" -u /scratch/job/score_spherex_vs_specz.py \
      --fit "$OUT_SPX/stage_s2_spherex_real.json" \
      --truth "$TRUTH" \
      --out "$OUT_SPX/blind_specz_score.json" || true
  fi
  echo "OK $(date -u +%FT%TZ)" > "$OUT_SPX/DONE"
else
  RC_ALL=1
fi

echo "ALL DONE rc=$RC_ALL end=$(date -u +%FT%TZ)"
if [ "$RC_ALL" = 0 ]; then
  echo "OK $(date -u +%FT%TZ)" > "$OUT_BASE/DONE"
  exit 0
fi
exit 1
