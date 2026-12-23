#!/usr/bin/env bash
# CANFAR GPU job: one SMACS fit (joint NIRCam F277W + WFC3 F160W, static, seed 1) with the two
# changes of 29 November 2026, then its held-out scores.
#   - the variance law counts the sky's photon noise once (stage1_solver.model_variance);
#   - births have no cap (section 2.6) and the fit is converged only on the criterion.
# Steps: 1. the fit (GPU), which saves the atoms and a record of the fit (certificate, per-round
# history, the shifts the fit gave its exposures); 2. the held-out comparison with the earlier
# fits on the same pixels as jobs uu6nkal6 and fdbfbkcg, held-out exposures placed by
# cross-correlation against a training exposure as before; 3. the same with the held-out
# exposures placed in the frame of the fit.
# Scripts: onesky/scripts/v7/test2_v5 (the working tree of torchsky-lab on 29 November, not yet
# committed). Inputs, scripts and outputs under /arc/projects/astroai/torchsky/ only.
set -uo pipefail

ROOT=/arc/projects/astroai/torchsky
SCRIPTS=$ROOT/onesky/scripts/v7/test2_v5
OUT=$ROOT/onesky/v7/test2_smacs_joint_v5_static1
mkdir -p "$OUT" /scratch/job
exec > >(tee -a "$OUT/session.log") 2>&1

echo "start $(date -u +%FT%TZ) host=$(hostname)"
nvidia-smi -L || true
nvidia-smi > "$OUT/nvidia-smi.txt" 2>&1 || true

cp "$SCRIPTS"/*.py /scratch/job/
cp "$0" "$OUT/run_test2_gpu_v5_static1.sh"
(cd /scratch/job && sha256sum ./*.py) > "$OUT/scripts.sha256"

export PIP_CACHE_DIR=/scratch/pip-cache TMPDIR=/scratch/tmp PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"

python3 -m venv /scratch/venvT2v5
/scratch/venvT2v5/bin/pip install -q "torch==2.14.0" --index-url https://download.pytorch.org/whl/cu126
/scratch/venvT2v5/bin/pip install -q "numpy>=2.0" scipy matplotlib pytest "torchfits>=1.3.3"
PY=/scratch/venvT2v5/bin/python
"$PY" -c "import torch, torchfits, numpy, scipy; print('versions:', torch.__version__, 'torchfits:', torchfits.__version__, 'scipy:', scipy.__version__, 'cuda:', torch.version.cuda, 'gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"

echo "=== 1. FIT: smacs_joint, static seed 1, no cap on births, 12 rounds at most ==="
"$PY" -u /scratch/job/run_test2_detector.py \
  --suite smacs_joint \
  --splits-lmc "$ROOT/onesky/scripts/v7/protocol_v2/splits_v2_LMC.json" \
  --splits-smacs "$ROOT/onesky/scripts/v7/protocol_v2/splits_v2_SMACS.json" \
  --psflib-dir "$ROOT/calib/psflib/v1" \
  --out-dir "$OUT" \
  --device cuda \
  --max-rounds 12 \
  --max-births-per-round -1 \
  --store-dtype float32 --enable-exposure-shift --allow-anisotropic-cov \
  --only-static-seed1
rc_fit=$?
echo "rc_fit=$rc_fit $(date -u +%FT%TZ)"

V3_ARCH="$ROOT/onesky/archive/onesky_v3"
CKPT_V4="$ROOT/onesky/v7/test2_smacs_joint_v4/smacs_static_seed1.npz"
CKPT_V5="$OUT/smacs_static_seed1.npz"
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

rc_a=1
rc_b=1
if [ -f "$CKPT_V5" ]; then
  sha256sum "$CKPT_V4" "$CKPT_V5"
  echo "=== 2. HELD-OUT SCORES, placement by cross-correlation (as in the earlier jobs) ==="
  mkdir -p "$OUT/bridge_xcorr"
  BRIDGE_DUMP="$OUT/bridge_xcorr/pixels.npz" "$PY" -u /scratch/job/bridge_dump_wrapper.py "${COMMON[@]}" \
    --v7-ckpt "v7_v4_s1=$CKPT_V4" \
    --v7-ckpt "v7_v5_s1=$CKPT_V5" \
    --out "$OUT/bridge_xcorr/bridge.json" \
    --md "$OUT/bridge_xcorr/BRIDGE.md"
  rc_a=$?
  echo "rc_bridge_xcorr=$rc_a $(date -u +%FT%TZ)"

  if [ -f "$OUT/smacs_static_seed1_fit.json" ]; then
    echo "=== 3. HELD-OUT SCORES, held-out exposures placed in the frame of the fit ==="
    mkdir -p "$OUT/bridge_fitframe"
    BRIDGE_DUMP="$OUT/bridge_fitframe/pixels.npz" "$PY" -u /scratch/job/bridge_dump_wrapper.py "${COMMON[@]}" \
      --summary "$OUT/smacs_static_seed1_fit.json" \
      --v7-ckpt "v7_v5_s1=$CKPT_V5" \
      --out "$OUT/bridge_fitframe/bridge.json" \
      --md "$OUT/bridge_fitframe/BRIDGE.md"
    rc_b=$?
    echo "rc_bridge_fitframe=$rc_b $(date -u +%FT%TZ)"
  else
    echo "no fit record: step 3 skipped"
  fi
else
  echo "no saved fit: steps 2 and 3 skipped"
fi

echo "rc_fit=$rc_fit rc_bridge_xcorr=$rc_a rc_bridge_fitframe=$rc_b end=$(date -u +%FT%TZ)"
if [ "$rc_fit" = 0 ] && [ "$rc_a" = 0 ]; then
  echo "OK fit=$rc_fit xcorr=$rc_a fitframe=$rc_b $(date -u +%FT%TZ)" > "$OUT/DONE"
  sleep 20  # let the last lines of the log reach storage before the container stops
  exit 0
fi
echo "FAILED fit=$rc_fit xcorr=$rc_a fitframe=$rc_b $(date -u +%FT%TZ)" > "$OUT/FAILED"
sleep 20
exit 1
