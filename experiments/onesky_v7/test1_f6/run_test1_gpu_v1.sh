#!/usr/bin/env bash
# CANFAR GPU Benchmark for Test 1 (onesky.md §2.4, §2.13, §11.1):
# Evaluates Candidate A (signed Gaussians) vs Candidate B (free-form tabulated + oversampled FFT
# + tiled overlap-add + Core+Wing) on full 2048x2048 NIRCam detectors (optical hex-pupil + real
# STPSF nircam_epsf.npz + Anderson WFC3/IR wfc3ir_epsf.npz + ground Moffat).
# Measures accuracy gates in fp64/fp32 and forward & transpose timing apart in us/pixel/round
# against the 3.0 us/pixel/round budget.
set -uo pipefail
A=/arc/projects/ots/adass2026
SCRIPTS=$A/scripts/onesky_v7/test1_v1
OUT=$A/onesky_v7/test1_f6_gpu_v1
mkdir -p "$OUT" /scratch/job
exec > >(tee -a "$OUT/session.log") 2>&1

echo "start $(date -u +%FT%TZ) host=$(hostname)"
nvidia-smi -L || true
nvidia-smi > "$OUT/nvidia-smi.txt" 2>&1 || true

cp "$SCRIPTS"/*.py /scratch/job/
cp "$0" "$OUT/run_test1_gpu_v1.sh"

export PIP_CACHE_DIR=/scratch/pip-cache TMPDIR=/scratch/tmp PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"

python3 -m venv /scratch/venvG
/scratch/venvG/bin/pip install -q "torch==2.14.0" --index-url https://download.pytorch.org/whl/cu126
/scratch/venvG/bin/pip install -q "numpy>=2.0" scipy pytest
/scratch/venvG/bin/python -c "import torch, numpy, scipy; print('versions:', torch.__version__, 'cuda:', torch.version.cuda, 'gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"

echo "=== RUN TEST 1 GATE SUITE ON CANFAR ==="
/scratch/venvG/bin/pytest /scratch/job/test_f6_gates.py -v
rc1=$?

echo "=== RUN TEST 1 FULL 2048x2048 GPU BENCHMARK ==="
/scratch/venvG/bin/python -u /scratch/job/bench_f6_test1.py \
  --mode gpu-full \
  --device cuda \
  --psflib-dir "$A/psflib/v1" \
  --out "$OUT/results_gpu_2048.json" \
  --md "$OUT/results_gpu_2048.md"
rc2=$?

echo "rc1=$rc1 rc2=$rc2 end=$(date -u +%FT%TZ)"
if [ "$rc1" = 0 ] && [ "$rc2" = 0 ]; then
  echo "OK $(date -u +%FT%TZ)" > "$OUT/DONE"
  exit 0
fi
exit 1
