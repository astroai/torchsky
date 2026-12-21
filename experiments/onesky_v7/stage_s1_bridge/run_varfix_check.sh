#!/usr/bin/env bash
# CANFAR CPU job: the fix of the variance law (the sky's photon noise counted once) checked on
# real held-out pixels. The two saved SMACS fits (static seed 1 of each solver) are rendered and
# scored twice on the same held-out (`tune`) pixels as job uu6nkal6: once with the committed
# code ("head") and once with the fixed code ("fix"). No fit is run: the saved atoms were fitted
# under the old law and stay as they are; only the variance of the prediction changes.
# Inputs, scripts and outputs are under /arc/projects/astroai/torchsky/ only.
set -uo pipefail

ROOT=/arc/projects/astroai/torchsky
SRC=$ROOT/onesky/scripts/v7/varfix_check
OUT=$ROOT/onesky/v7/varfix_check_smacs_static_seed1
mkdir -p "$OUT"
exec > >(tee -a "$OUT/session.log") 2>&1

echo "start $(date -u +%FT%TZ) host=$(hostname)"
cp "$0" "$OUT/run_varfix_check.sh"

export PIP_CACHE_DIR=/scratch/pip-cache TMPDIR=/scratch/tmp PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"

python3 -m venv /scratch/venvVarfix
/scratch/venvVarfix/bin/pip install -q "torch==2.14.0" --index-url https://download.pytorch.org/whl/cpu
/scratch/venvVarfix/bin/pip install -q "numpy>=2.0" scipy "torchfits>=1.3.3"
PY=/scratch/venvVarfix/bin/python

V3_ARCH="$ROOT/onesky/archive/onesky_v3"
CKPT_OLD="$ROOT/onesky/v7/test2_smacs_joint_v3/smacs_static_seed1.npz"
CKPT_NEW="$ROOT/onesky/v7/test2_smacs_joint_v4/smacs_static_seed1.npz"
sha256sum "$CKPT_OLD" "$CKPT_NEW"

rc_all=0
for WHICH in head fix; do
  JOB=/scratch/job_$WHICH
  mkdir -p "$JOB" "$OUT/$WHICH"
  cp "$SRC/$WHICH"/*.py "$JOB/"
  (cd "$JOB" && sha256sum ./*.py) > "$OUT/$WHICH/scripts.sha256"
  echo "=== $WHICH ==="
  BRIDGE_DUMP="$OUT/$WHICH/pixels_both.npz" "$PY" -u "$JOB/bridge_dump_wrapper.py" \
    --suite smacs_joint \
    --splits "$ROOT/onesky/scripts/v7/protocol_v2/splits_v2_SMACS.json" \
    --psflib-dir "$ROOT/calib/psflib/v1" \
    --v3 "v3_ctrl=$V3_ARCH/os4_smacs_ctrl/xpred" \
    --v3 "v3_full_p3=$V3_ARCH/os4_smacs_full_p3/xpred" \
    --v7-ckpt "v7_oldsolver_s1=$CKPT_OLD" \
    --v7-ckpt "v7_v4_s1=$CKPT_NEW" \
    --allowed-split tune \
    --ref v3_ctrl \
    --device cpu \
    --out "$OUT/$WHICH/bridge_smacs_both.json" \
    --md "$OUT/$WHICH/BRIDGE_SMACS_BOTH.md"
  rc=$?
  echo "rc_$WHICH=$rc"
  [ "$rc" = 0 ] || rc_all=1
done

echo "rc=$rc_all end=$(date -u +%FT%TZ)"
if [ "$rc_all" = 0 ]; then
  echo "OK $(date -u +%FT%TZ)" > "$OUT/DONE"
  exit 0
fi
exit 1
