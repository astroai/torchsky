#!/usr/bin/env bash
# CANFAR GPU Launcher v2 for Stage S2 Multi-Space Depth-Preservation ("Do No Harm") Runs.
# Strictly uses /arc/projects/astroai/torchsky/ for ALL inputs, scripts, and outputs.
# Fix vs v1: copies test6_measurement/*.py and test7_multi_instrument/*.py into /scratch/job/.
set -uo pipefail

MODE="${1:-miri_depth}"
ROOT=/arc/projects/astroai/torchsky
SCRIPTS=$ROOT/onesky/scripts/v7/stage_s2_union
OUT=$ROOT/onesky/v7/stage_s2_${MODE}_v2
mkdir -p "$OUT" /scratch/job
exec > >(tee -a "$OUT/session.log") 2>&1

echo "start $(date -u +%FT%TZ) host=$(hostname) mode=$MODE"
nvidia-smi -L || true

cp "$ROOT/onesky/scripts/v7/test2_v3"/*.py /scratch/job/
cp "$ROOT/onesky/scripts/v7/protocol_v2"/*.py /scratch/job/
cp "$ROOT/onesky/scripts/v7/test3_spectra"/*.py /scratch/job/
cp "$ROOT/onesky/scripts/v7/test6_measurement"/*.py /scratch/job/
cp "$ROOT/onesky/scripts/v7/test7_multi_instrument"/*.py /scratch/job/
cp "$SCRIPTS"/*.py /scratch/job/
cp "$0" "$OUT/run_stage_s2_gpu_v2.sh"

export PIP_CACHE_DIR=/scratch/pip-cache TMPDIR=/scratch/tmp PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"

python3 -m venv /scratch/venvS2gpu
/scratch/venvS2gpu/bin/pip install -q "torch==2.14.0" --index-url https://download.pytorch.org/whl/cu126
/scratch/venvS2gpu/bin/pip install -q "numpy>=2.0" scipy "torchfits>=1.3.3" "torchsky>=0.6.0"
/scratch/venvS2gpu/bin/python -c "import torch, torchfits, torchsky; print('versions:', torch.__version__, 'torchfits:', torchfits.__version__, 'torchsky:', torchsky.__version__, 'gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"

SPLITS="$ROOT/onesky/v7/audit_s2_v1/splits_s2_SMACS_UNION.json"
case "$MODE" in
  miri_depth)
    SHAL_INST="MIRI"; SHAL_FILT="F1000W"; HALF_ARCSEC="24.0"
    ;;
  spitzer_depth)
    SHAL_INST="SPITZER_IRAC"; SHAL_FILT="IRAC_CH1"; HALF_ARCSEC="24.0"
    ;;
  uvis_depth)
    SHAL_INST="WFC3_UVIS"; SHAL_FILT="F606W"; HALF_ARCSEC="20.0"
    ;;
  acs_depth)
    SHAL_INST="ACS_WFC"; SHAL_FILT="F814W"; HALF_ARCSEC="20.0"
    ;;
  *)
    echo "Unknown MODE=$MODE (expected miri_depth | spitzer_depth | uvis_depth | acs_depth)" >&2
    exit 2
    ;;
esac

/scratch/venvS2gpu/bin/python -u /scratch/job/run_stage_s2_union.py \
  --splits "$SPLITS" \
  --psflib-dir "$ROOT/calib/psflib/v1" \
  --deep-inst NIRCAM \
  --deep-filter F277W \
  --shallow-inst "$SHAL_INST" \
  --shallow-filter "$SHAL_FILT" \
  --half-arcsec "$HALF_ARCSEC" \
  --device cuda \
  --out "$OUT/depth_preservation_${MODE}.json"
rc=$?

echo "rc=$rc end=$(date -u +%FT%TZ)"
if [ "$rc" = 0 ]; then
  echo "OK $(date -u +%FT%TZ)" > "$OUT/DONE"
  exit 0
fi
exit 1
