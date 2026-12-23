#!/usr/bin/env bash
# CANFAR GPU Launcher for Test 2 v2 (onesky.md §2.6, §11.1):
# Runs one Test 2 full-detector suite specified by SUITE (pure_noise | lmc_f277w | smacs_joint).
# Upgrades over v1:
#   - Multi-band SkyAtoms.active_mask (fixes K>1 partial-band-dropout removal loop)
#   - --store-dtype float32 (halves host RAM footprint for flexible CANFAR memory nodes)
#   - --enable-exposure-shift (joint sub-pixel per-exposure astrometric refinement during Slide)
#   - --allow-anisotropic-cov (exact SPD(2) elliptical covariance slide for galaxies & arcs)
#   - Isolated per-run WCS copies in _clone_exposures
# Versioned under /arc/projects/astroai/torchsky/onesky/scripts/v7/test2_v2/.
set -uo pipefail

SUITE="${1:-${ONESKY_SUITE:-pure_noise}}"
ROOT=/arc/projects/astroai/torchsky
SCRIPTS=$ROOT/onesky/scripts/v7/test2_v2
OUT=$ROOT/onesky/v7/test2_${SUITE}_v2
mkdir -p "$OUT" /scratch/job
exec > >(tee -a "$OUT/session.log") 2>&1

echo "start $(date -u +%FT%TZ) host=$(hostname) suite=$SUITE"
nvidia-smi -L || true
nvidia-smi > "$OUT/nvidia-smi.txt" 2>&1 || true

# Ensure Phase 1 data (calib/psflib, SMACS JWST+HST, LMC cal) is migrated under /arc/projects/astroai/torchsky/
if [ ! -f "$ROOT/onesky/logs/migrate_from_ots/CORE_READY" ] && [ -f "$ROOT/onesky/scripts/migrate_arc_to_astroai.sh" ]; then
  echo "=== Ensuring Phase 1 data migration into $ROOT ==="
  bash "$ROOT/onesky/scripts/migrate_arc_to_astroai.sh" --phase1-only || exit 1
fi

cp "$SCRIPTS"/*.py /scratch/job/
cp "$0" "$OUT/run_test2_gpu_v2.sh"

export PIP_CACHE_DIR=/scratch/pip-cache TMPDIR=/scratch/tmp PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"

python3 -m venv /scratch/venvT2v2
/scratch/venvT2v2/bin/pip install -q "torch==2.14.0" --index-url https://download.pytorch.org/whl/cu126
/scratch/venvT2v2/bin/pip install -q "numpy>=2.0" scipy matplotlib pytest "torchfits>=1.3.3"
/scratch/venvT2v2/bin/python -c "import torch, torchfits, numpy, scipy; print('versions:', torch.__version__, 'torchfits:', torchfits.__version__, 'cuda:', torch.version.cuda, 'gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"

EXTRA_FLAGS=(--store-dtype float32)
if [ "$SUITE" != "pure_noise" ]; then
  EXTRA_FLAGS+=(--enable-exposure-shift --allow-anisotropic-cov)
fi
if [ -n "${ONESKY_TILE_SIZE:-}" ]; then
  EXTRA_FLAGS+=(--tile-size "$ONESKY_TILE_SIZE")
fi

echo "=== RUN TEST 2 v2 SUITE: $SUITE (${EXTRA_FLAGS[*]}) ==="
/scratch/venvT2v2/bin/python -u /scratch/job/run_test2_detector.py \
  --suite "$SUITE" \
  --splits-lmc "$ROOT/onesky/scripts/v7/protocol_v2/splits_v2_LMC.json" \
  --splits-smacs "$ROOT/onesky/scripts/v7/protocol_v2/splits_v2_SMACS.json" \
  --psflib-dir "$ROOT/calib/psflib/v1" \
  --out-dir "$OUT" \
  --device cuda \
  --max-rounds 12 \
  --max-births-per-round 512 \
  "${EXTRA_FLAGS[@]}"
rc=$?

echo "rc=$rc end=$(date -u +%FT%TZ)"
if [ "$rc" = 0 ]; then
  echo "OK $(date -u +%FT%TZ)" > "$OUT/DONE"
  exit 0
fi
exit 1
