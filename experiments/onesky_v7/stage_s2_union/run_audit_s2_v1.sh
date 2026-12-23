#!/usr/bin/env bash
# Ready-to-run CANFAR CPU audit & split builder for Stage S2 (7 space instruments on SMACS 0723).
# Strictly uses /arc/projects/astroai/torchsky/ for ALL inputs, scripts, and outputs.
# Runs public torchfits + torchsky.WCS only (zero astropy.io.fits).
set -uo pipefail

ROOT=/arc/projects/astroai/torchsky
DATA=$ROOT/data/smacs0723
SCRIPTS=$ROOT/onesky/scripts/v7/stage_s2_union
OUT=$ROOT/onesky/v7/audit_s2_v1
mkdir -p "$OUT" /scratch/job
exec > >(tee -a "$OUT/session.log") 2>&1

echo "start $(date -u +%FT%TZ) host=$(hostname)"
# Ensure full data migration (including data/smacs0723/union) is complete before auditing
if [ ! -f "$ROOT/onesky/logs/migrate_from_ots/DONE" ] && [ -f "$ROOT/onesky/scripts/migrate_arc_to_astroai.sh" ]; then
  echo "=== Ensuring full data migration into $ROOT before Stage S2 audit ==="
  bash "$ROOT/onesky/scripts/migrate_arc_to_astroai.sh" || exit 1
fi
cp "$SCRIPTS"/*.py /scratch/job/
cp "$ROOT/onesky/scripts/v7/protocol_v2/make_splits_v2.py" /scratch/job/
cp "$0" "$OUT/run_audit_s2_v1.sh"

export PIP_CACHE_DIR=/scratch/pip-cache TMPDIR=/scratch/tmp PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"

python3 -m venv /scratch/venvS2
/scratch/venvS2/bin/pip install -q "torch==2.14.0" --index-url https://download.pytorch.org/whl/cpu
/scratch/venvS2/bin/pip install -q "numpy>=2.0" scipy "torchfits>=1.3.3" "torchsky>=0.6.0"
/scratch/venvS2/bin/python -c "import torch, torchfits, torchsky; print('versions:', torch.__version__, torchfits.__version__, torchsky.__version__)"

echo "=== STAGE S2 MULTI-SPACE HEADER AUDIT (SMACS 0723) ==="
/scratch/venvS2/bin/python -u /scratch/job/audit_headers_s2.py \
  --roots \
    "$DATA/jwst_cal/cal" \
    "$DATA/hst/raw" \
    "$DATA/union" \
  --ra0 110.8375 \
  --dec0 -73.4547 \
  --margin-arcmin 2.5 \
  --check-data \
  --out "$OUT/headers_s2_SMACS.json" \
  --md "$OUT/headers_s2_SMACS.md"
rc1=$?

echo "=== STAGE S2 PROTOCOL V2 SPLITS (LOCKING FROZEN DEEP JWST BENCHMARK) ==="
/scratch/venvS2/bin/python -u /scratch/job/make_splits_s2.py \
  --audit "$OUT/headers_s2_SMACS.json" \
  --lock-splits "$ROOT/onesky/scripts/v7/protocol_v2/splits_v2_SMACS.json" \
  --field SMACS_S2_UNION \
  --out "$OUT/splits_s2_SMACS_UNION.json"
rc2=$?

echo "rc1=$rc1 rc2=$rc2 end=$(date -u +%FT%TZ)"
if [ "$rc1" = 0 ] && [ "$rc2" = 0 ]; then
  echo "OK $(date -u +%FT%TZ)" > "$OUT/DONE"
  exit 0
fi
exit 1
