#!/usr/bin/env bash
# CANFAR GPU Launcher for Test 2 (onesky.md §2.6, §11.1):
# Runs one Test 2 full-detector suite specified by SUITE (pure_noise | lmc_f277w | smacs_joint).
# Uses FreeFormFFTF6 (Test 1 winner), public torchfits APIs, and Protocol v2 (score_v2.py).
# Versioned under /arc/projects/ots/adass2026/scripts/onesky_v7/test2_v1/.
set -uo pipefail

SUITE="${1:-${ONESKY_SUITE:-pure_noise}}"
A=/arc/projects/ots/adass2026
SCRIPTS=$A/scripts/onesky_v7/test2_v1
OUT=$A/onesky_v7/test2_${SUITE}_v1
mkdir -p "$OUT" /scratch/job
exec > >(tee -a "$OUT/session.log") 2>&1

echo "start $(date -u +%FT%TZ) host=$(hostname) suite=$SUITE"
nvidia-smi -L || true
nvidia-smi > "$OUT/nvidia-smi.txt" 2>&1 || true

cp "$SCRIPTS"/*.py /scratch/job/
cp "$0" "$OUT/run_test2_gpu_v1.sh"

export PIP_CACHE_DIR=/scratch/pip-cache TMPDIR=/scratch/tmp PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"

python3 -m venv /scratch/venvT2
/scratch/venvT2/bin/pip install -q "torch==2.14.0" --index-url https://download.pytorch.org/whl/cu126
/scratch/venvT2/bin/pip install -q "numpy>=2.0" scipy matplotlib pytest "torchfits>=1.3.3"
/scratch/venvT2/bin/python -c "import torch, torchfits, numpy, scipy; print('versions:', torch.__version__, 'torchfits:', torchfits.__version__, 'cuda:', torch.version.cuda, 'gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"

echo "=== RUN TEST 2 SUITE: $SUITE ==="
/scratch/venvT2/bin/python -u /scratch/job/run_test2_detector.py \
  --suite "$SUITE" \
  --splits-lmc "$A/scripts/onesky_v7/protocol_v2/splits_v2_LMC.json" \
  --splits-smacs "$A/scripts/onesky_v7/protocol_v2/splits_v2_SMACS.json" \
  --psflib-dir "$A/psflib/v1" \
  --out-dir "$OUT" \
  --device cuda \
  --max-rounds 12 \
  --max-births-per-round 512
rc=$?

echo "rc=$rc end=$(date -u +%FT%TZ)"
if [ "$rc" = 0 ]; then
  echo "OK $(date -u +%FT%TZ)" > "$OUT/DONE"
  exit 0
fi
exit 1
