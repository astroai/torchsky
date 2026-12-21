#!/usr/bin/env bash
# Read-only CPU CANFAR header audit for One Sky Protocol v2 (SMACS + LMC)
# plus read-only inventory of PSFLib v1 shapes/metadata for Test 1 (F6).
# Uses public torchfits APIs only; writes outputs under /arc/projects/ots/adass2026/onesky_v7/header_audit_v1/.
set -uo pipefail
A=/arc/projects/ots/adass2026
SCRIPTS=$A/scripts/onesky_v7
OUT=$A/onesky_v7/header_audit_v1
mkdir -p "$OUT" /scratch/job
exec > >(tee -a "$OUT/session.log") 2>&1

echo "start $(date -u +%FT%TZ) host=$(hostname)"
cp "$SCRIPTS/audit_headers_v1.py" /scratch/job/audit_headers.py
cp "$0" "$OUT/run_header_audit_v1.sh"

export PIP_CACHE_DIR=/scratch/pip-cache TMPDIR=/scratch/tmp PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"

python3 -m venv /scratch/venvA
/scratch/venvA/bin/pip install -q "torch==2.14.0" --index-url https://download.pytorch.org/whl/cpu
/scratch/venvA/bin/pip install -q "numpy>=2.0" "torchfits>=1.3.3"
/scratch/venvA/bin/python -c "import torch, torchfits, numpy; print('versions:', torch.__version__, torchfits.__version__, numpy.__version__)"

echo "=== AUDIT SMACS (JWST NIRCam + HST WFC3/IR, 209 exposures) ==="
/scratch/venvA/bin/python -u /scratch/job/audit_headers.py \
  --splits "$A/scripts/onesky_v3/splits_SMACS_cross.json" \
  --check-data \
  --out "$OUT/headers_SMACS.json" \
  --md "$OUT/headers_SMACS.md"
rc1=$?

echo "=== AUDIT LMC (Full NIRCam 1032 exposures) ==="
/scratch/venvA/bin/python -u /scratch/job/audit_headers.py \
  --splits "$A/scripts/onesky_v3/splits_LMC_noodd.json" \
  --check-data \
  --out "$OUT/headers_LMC.json" \
  --md "$OUT/headers_LMC.md"
rc2=$?

echo "=== INVENTORY PSFLIB V1 & SAMPLE WCS / STPSF DATA ==="
/scratch/venvA/bin/python -u - <<'PY' > "$OUT/psflib_and_wcs_inventory.json"
import glob, json, os, numpy as np, torchfits

info = {}
for name in ("nircam_epsf.npz", "wfc3ir_epsf.npz"):
    p = f"/arc/projects/ots/adass2026/psflib/v1/{name}"
    if os.path.exists(p):
        z = np.load(p)
        info[name] = {k: {"shape": list(z[k].shape), "dtype": str(z[k].dtype), "sum_0": float(z[k][0].sum()), "max_0": float(z[k][0].max())} for k in sorted(z.files)}

info["stpsf_data_entries"] = sorted(os.listdir("/arc/projects/ots/adass2026/stpsf-data")) if os.path.isdir("/arc/projects/ots/adass2026/stpsf-data") else []

# Directory file counts vs split manifests
for label, pat in (
    ("jwst_smacs0723_cal", "/arc/projects/ots/torchsky-data/jwst_smacs0723/cal/*_cal.fits"),
    ("hst_smacs0723_raw", "/arc/projects/ots/torchsky-data/hst_smacs0723/raw/*_flt.fits"),
    ("lmc_1476_cal", "/arc/projects/ots/torchsky-data/aggregate/1476_nircam/*_cal.fits"),
    ("lmc_4447_cal", "/arc/projects/ots/torchsky-data/aggregate/4447_nircam/*_cal.fits"),
):
    info[label + "_count"] = len(glob.glob(pat))

# Dump sample F090W and F277W SCI header cards (WCS/distortion check)
sample_wcs = {}
for f in sorted(glob.glob("/arc/projects/ots/torchsky-data/jwst_smacs0723/cal/*_cal.fits")):
    h0 = dict(torchfits.read_header(f, 0))
    filt = str(h0.get("FILTER", "")).strip()
    det = str(h0.get("DETECTOR", "")).strip()
    key = f"{det}/{filt}"
    if filt in ("F090W", "F277W") and filt not in sample_wcs:
        h1 = dict(torchfits.read_header(f, "SCI"))
        sample_wcs[filt] = {
            "file": os.path.basename(f),
            "detector": det,
            "n_sci_cards": len(h1),
            "wcs_cards": {k: str(v) for k, v in h1.items() if any(k.startswith(p) for p in ("CTYPE","CRVAL","CRPIX","PC","CD","A_","B_","AP_","BP_","V2","V3","PA_","PIXAR","BUNIT","NAXIS"))},
        }
    if len(sample_wcs) == 2:
        break
info["sample_nircam_wcs"] = sample_wcs
print(json.dumps(info, indent=1))
PY
rc3=$?

echo "rc1=$rc1 rc2=$rc2 rc3=$rc3 end=$(date -u +%FT%TZ)"
if [ "$rc1" = 0 ] && [ "$rc2" = 0 ] && [ "$rc3" = 0 ]; then
  echo "OK $(date -u +%FT%TZ)" > "$OUT/DONE"
  exit 0
fi
exit 1
