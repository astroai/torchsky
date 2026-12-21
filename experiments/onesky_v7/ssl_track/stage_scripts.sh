#!/usr/bin/env bash
# Assemble the flat script directory the CANFAR launchers copy from (defaults
# /arc/projects/astroai/torchsky/onesky/scripts/v7/ssl_s1 and .../ssl_w1), from this checkout.
# Code only: no data. Where /arc is not mounted (a laptop), stage to a local directory and
# upload it, e.g. `vcp DEST/* arc:projects/astroai/torchsky/onesky/scripts/v7/ssl_w1/`.
# Usage: stage_scripts.sh DEST
set -euo pipefail
DEST=${1:?destination directory}
HERE=$(cd "$(dirname "$0")" && pwd)
V7=$(dirname "$HERE")
mkdir -p "$DEST"
for d in ssl_track stage_s2_union test7_multi_instrument test6_measurement test1_f6 test2_solver stage_s1_bridge protocol_v2; do
  for f in "$V7/$d"/*.py; do
    case "$(basename "$f")" in
      test_ssl_track.py|test_ssl_coadds.py|test_ssl_probes.py|test_ssl_values.py) ;;
      test_*) continue ;;
    esac
    cp "$f" "$DEST/"
  done
done
cp "$V7/protocol_v2/splits_v2_SMACS.json" "$HERE/run_ssl_track_s1.sh" "$HERE/run_ssl_wide_w1.sh" \
  "$HERE/run_ssl_wide_w1_smoke_pilot.sh" "$DEST/"
# sha256sum where it exists (Linux), shasum on macOS: the same output format.
if command -v sha256sum > /dev/null; then SHA=(sha256sum); else SHA=(shasum -a 256); fi
(cd "$DEST" && "${SHA[@]}" ./*.py ./*.json ./*.sh) > "$DEST/SHA256SUMS"
echo "staged $(ls "$DEST"/*.py | wc -l) modules in $DEST (commit $(git -C "$V7" rev-parse --short HEAD 2>/dev/null || echo unknown))"
