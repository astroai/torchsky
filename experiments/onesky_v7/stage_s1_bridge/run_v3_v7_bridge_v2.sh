#!/usr/bin/env bash
# CANFAR Runner v2 for Stage S1 Protocol v2 Bridge: Head-to-Head `onesky_v3` vs `onesky_v7` on Identical Held-Out Pixels.
# Supports SUITE=(lmc_f277w|smacs_joint) and VER=(v4|v3, default v4).
# Strictly uses /arc/projects/astroai/torchsky/ for ALL inputs, scripts, and outputs.
set -uo pipefail

SUITE="${1:-lmc_f277w}"
VER="${2:-v4}"
ROOT=/arc/projects/astroai/torchsky
OUT=$ROOT/onesky/v7/bridge_v3_vs_v7_${SUITE}_${VER}
mkdir -p "$OUT" /scratch/job
exec > >(tee -a "$OUT/session.log") 2>&1

echo "start $(date -u +%FT%TZ) host=$(hostname) suite=$SUITE ver=$VER"
cp "$ROOT/onesky/scripts/v7/test2_${VER}"/*.py /scratch/job/
cp "$ROOT/onesky/scripts/v7/protocol_v2"/*.py /scratch/job/
cp "$ROOT/onesky/scripts/v7/stage_s1_bridge"/*.py /scratch/job/
cp "$0" "$OUT/run_v3_v7_bridge_v2.sh"

export PIP_CACHE_DIR=/scratch/pip-cache TMPDIR=/scratch/tmp PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"

python3 -m venv /scratch/venvBridge
/scratch/venvBridge/bin/pip install -q "torch==2.14.0" --index-url https://download.pytorch.org/whl/cpu
/scratch/venvBridge/bin/pip install -q "numpy>=2.0" scipy "torchfits>=1.3.3"

V3_ARCH="$ROOT/onesky/archive/onesky_v3"
V7_DIR="$ROOT/onesky/v7/test2_${SUITE}_${VER}"

if [ "$SUITE" = "lmc_f277w" ]; then
  /scratch/venvBridge/bin/python -u /scratch/job/run_v3_v7_bridge.py \
    --suite lmc_f277w \
    --splits "$ROOT/onesky/scripts/v7/protocol_v2/splits_v2_LMC.json" \
    --summary "$V7_DIR/lmc_f277w_summary.json" \
    --psflib-dir "$ROOT/calib/psflib/v1" \
    --v3 "v3_ctrl=$V3_ARCH/os4_lmc_ctrl/xpred" \
    --v3 "v3_full_p3=$V3_ARCH/os4_lmc_full_p3/xpred" \
    --v7-ckpt "v7_arm2a=$V7_DIR/lmc_arm2a_seed1.npz" \
    --v7-ckpt "v7_arm2b=$V7_DIR/lmc_arm2b_seed1.npz" \
    --allowed-split tune \
    --ref v3_ctrl \
    --device cpu \
    --out "$OUT/bridge_lmc_v3_vs_v7.json" \
    --md "$OUT/BRIDGE_LMC_V3_VS_V7.md"
elif [ "$SUITE" = "smacs_joint" ]; then
  /scratch/venvBridge/bin/python -u /scratch/job/run_v3_v7_bridge.py \
    --suite smacs_joint \
    --splits "$ROOT/onesky/scripts/v7/protocol_v2/splits_v2_SMACS.json" \
    --summary "$V7_DIR/smacs_joint_summary.json" \
    --psflib-dir "$ROOT/calib/psflib/v1" \
    --v3 "v3_ctrl=$V3_ARCH/os4_smacs_ctrl/xpred" \
    --v3 "v3_full_p3=$V3_ARCH/os4_smacs_full_p3/xpred" \
    --v7-ckpt "v7_static=$V7_DIR/smacs_static_seed1.npz" \
    --v7-ckpt "v7_motion=$V7_DIR/smacs_motion_seed1.npz" \
    --v7-ckpt "v7_arm2b=$V7_DIR/smacs_motion_arm2b.npz" \
    --allowed-split tune \
    --ref v3_ctrl \
    --device cpu \
    --out "$OUT/bridge_smacs_v3_vs_v7.json" \
    --md "$OUT/BRIDGE_SMACS_V3_VS_V7.md"
else
  echo "Unknown SUITE=$SUITE" >&2
  exit 2
fi
rc=$?
echo "rc=$rc end=$(date -u +%FT%TZ)"
if [ "$rc" = 0 ]; then
  echo "OK $(date -u +%FT%TZ)" > "$OUT/DONE"
  exit 0
fi
exit 1
