#!/usr/bin/env bash
# CANFAR CPU job (no GPU), track A scouting 2 (17 Dec 2026): what a SPHEREx-only fit at the NEP deep field needs.
# Why: scouting 1 (track_a_scout1) found NEP deep the best field for testing learned against frozen spectra on
# SPHEREx alone: 32,236 Level-2 files hold its centre (SMACS: 608; some may be reprocessings of one
# exposure) and zensus 20261019 has 12,905 good galaxy
# spec-z within 1 deg, z 0.1-1.5 (SMACS: four cluster members). JWST does not cover it, so the scene must come
# from a reference catalogue (ROADMAP_AND_HANDOFF.md 5.15).
# What (whole frames, not cutouts; catalogues are on /arc/projects/hats):
# (1) reference_catalog_inventory.py (minutes): the HATS catalogues on arc (Gaia, Legacy Surveys, Euclid,
# UNIONS, CatWISE ...) with their columns and rows near the centre, read only.
# (2) spherex_field_inventory.py --full: every L2 file holding the centre (IRSA TAP: obscore for the
# releases, spherex.artifact x spherex.plane for the file URLs and sizes, since obscore gives datalinks),
# the distinct exposures (newest version), counts at 0.5-2 deg offsets, two whole frames checked with the
# track A loader, then every distinct exposure as a whole frame (~3.5 deg across, ~66 MB) into
# data/nep/spherex_l2, from IRSA's public S3 copy (nasa-irsa-spherex; IBE as fallback), with a manifest: a spread subset of 600 over detectors and time first, then the rest round-robin;
# refused above MAX_GB (from IRSA's size metadata); files already there are kept, so a rerun resumes.
# Resubmitted 17 Dec: CANFAR ended the first job at ~20:35Z after 12,410 frames; the
# rerun keeps those (manifest rows with status ok) and fetches the rest. The inventory now also finds HATS
# collections and hats.properties catalogues (Euclid DR1 deep), which the first run missed.
# Writes frames under data/nep (never under /arc/projects/hats) and JSON/CSV/log under
# onesky/v7/track_a_scout2. Scripts: onesky/scripts/v7/track_a_scout2 (stage_s2_learned_scripts.sh).
set -uo pipefail

ROOT=/arc/projects/astroai/torchsky
SCRIPTS=$ROOT/onesky/scripts/v7/track_a_scout2
OUT=$ROOT/onesky/v7/track_a_scout2
DATA=$ROOT/data/nep/spherex_l2
MAX_GB=${MAX_GB:-2500}  # IRSA metadata, 17 Dec: 32,236 files at the centre x ~66 MB = 2.13 TB
RA=270.0
DEC=66.5607
mkdir -p "$OUT" /scratch/job
exec > >(tee -a "$OUT/session.log") 2>&1

echo "start $(date -u +%FT%TZ) host=$(hostname) cpus=$(nproc)"
cp "$SCRIPTS"/*.py /scratch/job/
cp "$0" "$OUT/"
(cd /scratch/job && sha256sum ./*.py) > "$OUT/scripts.sha256"

export PIP_CACHE_DIR=/scratch/pip-cache TMPDIR=/scratch/tmp PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"
python3 -m venv /scratch/venvScout2
/scratch/venvScout2/bin/pip install -q "torch==2.14.0" --index-url https://download.pytorch.org/whl/cpu
/scratch/venvScout2/bin/pip install -q "numpy>=2.0" scipy polars pyarrow "torchfits>=1.3.3" "torchsky>=0.6.0"
PY=/scratch/venvScout2/bin/python
"$PY" -c "import torch, torchfits, torchsky, polars; print('versions:', torch.__version__, torchfits.__version__, torchsky.__version__, polars.__version__)"

RC=0
echo "=== reference catalogues $(date -u +%FT%TZ) ==="
(cd /scratch/job && "$PY" -u reference_catalog_inventory.py --name NEP_deep --ra $RA --dec $DEC --radius 0.1 \
  --hats-roots /arc/projects/hats --irsa-like "" --sweep-urls "" \
  --out "$OUT/reference_catalog_inventory.json") || RC=1
echo "=== spherex inventory $(date -u +%FT%TZ) ==="
(cd /scratch/job && "$PY" -u spherex_field_inventory.py --name NEP_deep --ra $RA --dec $DEC --offsets 0.5,1,2 \
  --full --mirror s3 --check 2 --pilot all --first 600 --max-gb "$MAX_GB" --workers 10 --data-dir "$DATA" \
  --scratch /scratch/job/frame_check --out "$OUT/spherex_field_inventory.json") || RC=1
du -sh "$DATA" 2>/dev/null
echo "rc=$RC end=$(date -u +%FT%TZ)"
exit $RC
