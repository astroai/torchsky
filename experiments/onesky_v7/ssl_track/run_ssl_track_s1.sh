#!/usr/bin/env bash
# CANFAR GPU job, self-supervised track phase S1 (not submitted).
# 1. the track's own tests (synthetic, CPU, about a minute) as a gate;
# 2. control: resampled inverse-variance coadd of every scored exposure (tune exposures with a
#    saved v3 prediction), written on the v3 windows;
# 3. first model: plain transformer, completion loss, early stopping on an inner slice of
#    train units; STEPS defaults to a pilot that measures throughput (windows per GPU-second,
#    sampler seconds) before a long run is chosen;
# 4. its predictions of the scored exposures, one .npz each;
# 5. bridge: v3 runs, the coadd and the model on identical pixels; deltas against the coadd,
#    SNR classes fixed on v3_ctrl.
# Context is train only, never the target's unit; untouched is not read. Inputs, scripts and
# outputs under /arc/projects/astroai/torchsky/ only.
set -uo pipefail

ROOT=/arc/projects/astroai/torchsky
SCRIPTS=${SCRIPTS:-$ROOT/onesky/scripts/v7/ssl_s1}
OUT=${OUT:-$ROOT/onesky/v7/ssl_s1_pilot}
STEPS=${STEPS:-2000}
SPLITS=$SCRIPTS/splits_v2_SMACS.json
V3_ARCH="$ROOT/onesky/archive/onesky_v3"
V3_CTRL="$V3_ARCH/os4_smacs_ctrl/xpred"
V3_FULL="$V3_ARCH/os4_smacs_full_p3/xpred"
mkdir -p "$OUT" /scratch/job
exec > >(tee -a "$OUT/session.log") 2>&1

echo "start $(date -u +%FT%TZ) host=$(hostname) steps=$STEPS"
nvidia-smi -L || true
nvidia-smi > "$OUT/nvidia-smi.txt" 2>&1 || true

cp "$SCRIPTS"/*.py /scratch/job/
cp "$0" "$OUT/run_ssl_track_s1.sh"
(cd /scratch/job && sha256sum ./*.py) > "$OUT/scripts.sha256"

export PIP_CACHE_DIR=/scratch/pip-cache TMPDIR=/scratch/tmp PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"
python3 -m venv /scratch/venvSSL1
/scratch/venvSSL1/bin/pip install -q "torch==2.14.0" --index-url https://download.pytorch.org/whl/cu126
/scratch/venvSSL1/bin/pip install -q "numpy>=2.0" scipy pytest "torchfits>=1.3.3" "torchsky>=0.6.0"
PY=/scratch/venvSSL1/bin/python
"$PY" -c "import torch, torchfits; print('torch', torch.__version__, 'torchfits', torchfits.__version__, 'gpu', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"

echo "=== 1. tests ==="
(cd /scratch/job && "$PY" -m pytest -q -p no:cacheprovider test_ssl_track.py) || { echo "tests failed"; exit 1; }

COMMON=(--splits "$SPLITS" --psflib-dir "$ROOT/calib/psflib/v1" --v3-xpred "$V3_CTRL" --score-split tune --device cuda)

echo "=== 2. coadd control ==="
"$PY" -u /scratch/job/run_ssl_track.py coadd "${COMMON[@]}" --out "$OUT/preds/coadd" || { echo "coadd failed"; exit 1; }

echo "=== 3. first model: plain, completion ==="
"$PY" -u /scratch/job/run_ssl_track.py train "${COMMON[@]}" --out "$OUT/plain_completion" \
  --objective completion --encoder plain --ladder T1 \
  --window 2.4 --token 0.126 --margin 0.4 \
  --dim 256 --depth 6 --heads 8 --latent-side 8 --dec-depth 2 \
  --steps "$STEPS" --batch-size 8 --lr 3e-4 --warmup 200 --eval-every 250 --patience 6 \
  --bf16 --workers 8 || { echo "train failed"; exit 1; }

echo "=== 4. predictions ==="
"$PY" -u /scratch/job/run_ssl_track.py predict "${COMMON[@]}" --ckpt "$OUT/plain_completion/model.pt" \
  --label ssl_plain --out "$OUT/preds/ssl_plain" --batch-size 16 || { echo "predict failed"; exit 1; }

echo "=== 5. bridge ==="
"$PY" -u /scratch/job/v3_v7_bridge.py \
  --v3 "v3_ctrl=$V3_CTRL" --v3 "v3_full_p3=$V3_FULL" \
  --v7 "coadd=$OUT/preds/coadd" --v7 "ssl_plain=$OUT/preds/ssl_plain" \
  --ref coadd --snr-ref v3_ctrl --splits "$SPLITS" \
  --out "$OUT/bridge_ssl_s1.json" --md "$OUT/BRIDGE_SSL_S1.md"
rc=$?
echo "rc=$rc end=$(date -u +%FT%TZ)"
[ "$rc" = 0 ] && echo "OK $(date -u +%FT%TZ)" > "$OUT/DONE"
exit "$rc"
