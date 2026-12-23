#!/usr/bin/env bash
# CANFAR CPU job (no GPU), track A scouting 1 (16 Dec 2026), after run A2d.
# Why: the SMACS box has four spec-z galaxies, all cluster members at z = 0.39, so it cannot tell learned
# spectra from frozen ones; and A2d found the detector-6 (4.4-5.0 um) data broader than their model PSF by
# +14.6 arcsec^2 (ROADMAP_AND_HANDOFF.md 5.15).
# What: (1) zensus_field_counts.py: spec-z of the first published all-sky zensus release (20261019) around SMACS,
# the SPHEREx deep fields and other candidate fields, by quality, class and redshift, plus the SPHEREx L2
# images at each centre (IRSA TAP metadata); (2) spherex_psf_audit.py: the PSF the loader takes for every
# SMACS SPHEREx exposure (format, version, size per detector).
# Reads the catalogue partitions and SPHEREx cutouts in place; writes two JSON and a log under
# onesky/v7/track_a_scout1. Scripts: onesky/scripts/v7/track_a_scout1 (stage_s2_learned_scripts.sh).
set -uo pipefail

ROOT=/arc/projects/astroai/torchsky
SCRIPTS=$ROOT/onesky/scripts/v7/track_a_scout1
OUT=$ROOT/onesky/v7/track_a_scout1
SPLITS=$ROOT/onesky/v7/audit_s2_v1/splits_s2_SMACS_UNION.json
ZENSUS=/arc/projects/hats/zensus/20261019/zensus_20261019
mkdir -p "$OUT" /scratch/job
exec > >(tee -a "$OUT/session.log") 2>&1

echo "start $(date -u +%FT%TZ) host=$(hostname) cpus=$(nproc)"
[ -d "$ZENSUS/dataset" ] || { echo "missing $ZENSUS/dataset"; exit 1; }
cp "$SCRIPTS"/*.py /scratch/job/
cp "$0" "$OUT/"
(cd /scratch/job && sha256sum ./*.py) > "$OUT/scripts.sha256"

export PIP_CACHE_DIR=/scratch/pip-cache TMPDIR=/scratch/tmp PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"
python3 -m venv /scratch/venvScout1
/scratch/venvScout1/bin/pip install -q "torch==2.14.0" --index-url https://download.pytorch.org/whl/cpu
/scratch/venvScout1/bin/pip install -q "numpy>=2.0" scipy polars "torchfits>=1.3.3" "torchsky>=0.6.0"
PY=/scratch/venvScout1/bin/python
"$PY" -c "import torch, torchfits, torchsky, polars; print('versions:', torch.__version__, torchfits.__version__, torchsky.__version__, polars.__version__)"

RC=0
echo "=== zensus $(date -u +%FT%TZ) ==="
(cd /scratch/job && "$PY" -u zensus_field_counts.py --catalog "$ZENSUS" --radii 0.25,1,3,5 --irsa \
  --out "$OUT/zensus_field_counts.json") || RC=1
echo "=== psf audit $(date -u +%FT%TZ) ==="
(cd /scratch/job && "$PY" -u spherex_psf_audit.py --splits "$SPLITS" --out "$OUT/spherex_psf_audit.json") || RC=1
echo "rc=$RC end=$(date -u +%FT%TZ)"
exit $RC
