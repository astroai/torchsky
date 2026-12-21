#!/usr/bin/env bash
# CANFAR CPU job: score the saved SMACS static seed 1 of the present solver
# (onesky/v7/test2_smacs_joint_v4/smacs_static_seed1.npz) against the earlier fits, on the same
# held-out (`tune`) pixels as the first comparison (bridge_v3_vs_v7_smacs_static_seed1).
# The fit of the earlier solver is rendered again by the same code, in the same call, so that
# its row can be compared with the first table (a check of the path, not a new result).
# Scripts are the ones the fit ran with (onesky/scripts/v7/test2_v4). Nothing is fitted but
# one level per held-out exposure. The `untouched` set is not read.
# Inputs, scripts and outputs are under /arc/projects/astroai/torchsky/ only.
set -uo pipefail

ROOT=/arc/projects/astroai/torchsky
OUT=$ROOT/onesky/v7/bridge_v3_vs_v7_smacs_static_seed1_v4
mkdir -p "$OUT" /scratch/job
exec > >(tee -a "$OUT/session.log") 2>&1

echo "start $(date -u +%FT%TZ) host=$(hostname)"
cp "$ROOT/onesky/scripts/v7/test2_v4"/*.py /scratch/job/
cp "$ROOT/onesky/scripts/v7/protocol_v2"/*.py /scratch/job/
cp "$ROOT/onesky/scripts/v7/stage_s1_bridge"/*.py /scratch/job/
cp "$ROOT/onesky/scripts/v7/stage_s1_bridge_v4s1/bridge_dump_wrapper.py" /scratch/job/
cp "$0" "$OUT/run_bridge_smacs_v4s1.sh"
(cd /scratch/job && sha256sum ./*.py) > "$OUT/scripts.sha256"

export PIP_CACHE_DIR=/scratch/pip-cache TMPDIR=/scratch/tmp PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"

python3 -m venv /scratch/venvBridgeV4
/scratch/venvBridgeV4/bin/pip install -q "torch==2.14.0" --index-url https://download.pytorch.org/whl/cpu
/scratch/venvBridgeV4/bin/pip install -q "numpy>=2.0" scipy "torchfits>=1.3.3"
PY=/scratch/venvBridgeV4/bin/python

V3_ARCH="$ROOT/onesky/archive/onesky_v3"
CKPT_OLD="$ROOT/onesky/v7/test2_smacs_joint_v3/smacs_static_seed1.npz"
CKPT_NEW="$ROOT/onesky/v7/test2_smacs_joint_v4/smacs_static_seed1.npz"
sha256sum "$CKPT_OLD" "$CKPT_NEW"

COMMON=(
  --suite smacs_joint
  --splits "$ROOT/onesky/scripts/v7/protocol_v2/splits_v2_SMACS.json"
  --psflib-dir "$ROOT/calib/psflib/v1"
  --v3 "v3_ctrl=$V3_ARCH/os4_smacs_ctrl/xpred"
  --v3 "v3_full_p3=$V3_ARCH/os4_smacs_full_p3/xpred"
  --allowed-split tune
  --ref v3_ctrl
  --device cpu
)

echo "=== both saved fits on the same pixels ==="
BRIDGE_DUMP="$OUT/pixels_both.npz" "$PY" -u /scratch/job/bridge_dump_wrapper.py "${COMMON[@]}" \
  --v7-ckpt "v7_oldsolver_s1=$CKPT_OLD" \
  --v7-ckpt "v7_v4_s1=$CKPT_NEW" \
  --out "$OUT/bridge_smacs_v4s1_both.json" \
  --md "$OUT/BRIDGE_SMACS_V4S1_BOTH.md"
rc=$?
echo "rc_both=$rc"

if [ "$rc" != 0 ]; then
  echo "=== the call with both fits failed; the present-solver fit alone ==="
  BRIDGE_DUMP="$OUT/pixels_v4only.npz" "$PY" -u /scratch/job/bridge_dump_wrapper.py "${COMMON[@]}" \
    --v7-ckpt "v7_v4_s1=$CKPT_NEW" \
    --out "$OUT/bridge_smacs_v4s1_only.json" \
    --md "$OUT/BRIDGE_SMACS_V4S1_ONLY.md"
  rc=$?
  echo "rc_v4only=$rc"
fi

echo "rc=$rc end=$(date -u +%FT%TZ)"
if [ "$rc" = 0 ]; then
  echo "OK $(date -u +%FT%TZ)" > "$OUT/DONE"
  exit 0
fi
exit 1
