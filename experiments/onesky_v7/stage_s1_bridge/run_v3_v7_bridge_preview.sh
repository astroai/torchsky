#!/usr/bin/env bash
# CANFAR Fast CPU Runner: Immediate Head-to-Head Protocol v2 Bridge on Saved SMACS Joint Static Seed 1 (5,120 atoms)
# vs Archived `onesky_v3` (`os4_smacs_ctrl` & `os4_smacs_full_p3`) on strictly held-out SMACS `tune` exposures.
# Strictly uses /arc/projects/astroai/torchsky/ for ALL inputs, scripts, and outputs.
set -uo pipefail

ROOT=/arc/projects/astroai/torchsky
OUT=$ROOT/onesky/v7/bridge_v3_vs_v7_smacs_static_seed1
mkdir -p "$OUT" /scratch/job
exec > >(tee -a "$OUT/session.log") 2>&1

echo "start $(date -u +%FT%TZ) host=$(hostname)"
cp "$ROOT/onesky/scripts/v7/test2_v3"/*.py /scratch/job/
cp "$ROOT/onesky/scripts/v7/protocol_v2"/*.py /scratch/job/
cp "$ROOT/onesky/scripts/v7/stage_s1_bridge"/*.py /scratch/job/
cp "$0" "$OUT/run_v3_v7_bridge_preview.sh"

export PIP_CACHE_DIR=/scratch/pip-cache TMPDIR=/scratch/tmp PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"

python3 -m venv /scratch/venvBridgeP
/scratch/venvBridgeP/bin/pip install -q "torch==2.14.0" --index-url https://download.pytorch.org/whl/cpu
/scratch/venvBridgeP/bin/pip install -q "numpy>=2.0" scipy "torchfits>=1.3.3"

V3_ARCH="$ROOT/onesky/archive/onesky_v3"
V7_CKPT="$ROOT/onesky/v7/test2_smacs_joint_v3/smacs_static_seed1.npz"

/scratch/venvBridgeP/bin/python -u /scratch/job/run_v3_v7_bridge.py \
  --suite smacs_joint \
  --splits "$ROOT/onesky/scripts/v7/protocol_v2/splits_v2_SMACS.json" \
  --psflib-dir "$ROOT/calib/psflib/v1" \
  --v3 "v3_ctrl=$V3_ARCH/os4_smacs_ctrl/xpred" \
  --v3 "v3_full_p3=$V3_ARCH/os4_smacs_full_p3/xpred" \
  --v7-ckpt "v7_static_s1=$V7_CKPT" \
  --allowed-split tune \
  --ref v3_ctrl \
  --device cpu \
  --out "$OUT/bridge_smacs_v3_vs_v7_static_s1.json" \
  --md "$OUT/BRIDGE_SMACS_V3_VS_V7_STATIC_S1.md"
rc=$?
echo "rc=$rc end=$(date -u +%FT%TZ)"
if [ "$rc" = 0 ]; then
  echo "OK $(date -u +%FT%TZ)" > "$OUT/DONE"
  exit 0
fi
exit 1
