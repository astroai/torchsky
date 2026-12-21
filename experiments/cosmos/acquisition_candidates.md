# Bounded COSMOS acquisition candidates

[acquisition_candidates.json](acquisition_candidates.json) records four bounded
public MAST product queries selected from the existing all-program pilot census.
No proposal names or date cuts were imposed. Exactly one ACS/WFC F435W exposure
and one NIRCam F115W exposure are primary candidates for a later bounded transfer:

- `mast:HST/product/jdxf52o3q_flc.fits`: 168,217,920 advertised bytes.
- `mast:JWST/product/jw02514159001_03201_00002_nrcb1_cal.fits`: 117,576,000 advertised bytes.

Total primary size is **285,793,920 bytes**. Raw, native processing variants and
resampled references are separate entries; they are not independent exposures
and are not part of this two-file primary transfer total. No file was downloaded.
The manifest is metadata planning evidence, not verified calibration or science
readiness. It retains exact returned URIs/sizes, public rights, product lineage,
pipeline versions, parent footprints, submitted queries, UTC times and response
checksums. Size is the archive-advertised value, not an independently verified
content checksum or transferred byte count.

ACS parent 26256505 returned 110 rows, ACS parent 233289286 returned 80 rows,
and native NIRCam parent 198513786 returned 12 rows, all complete. Recent NIRCam
association 400697194 returned 2,000 of 8,070 reported rows at the four-page
cap and remains incomplete. Recent ACS/F606W and NIRCam/F210M lineage examples
are withheld pending individual child footprint and calibration review; the
capped association is not a complete census.

Recorded ACS 26256505, NIRCam 198513786 and recent NIRCam 400697194 parent
footprints contain the pilot center. ACS 233289286 does not contain the center,
but shares the point (150.121321, 2.21083 degrees), within the pilot cone, with
the native NIRCam footprint. Bounded checks of recorded metadata agreed between
the installed public `SphericalPolygon.contains` API and independent spherical
winding/gnomonic calculations. Import path and checkout identity are recorded.
The subject checkout is dirty: its HEAD commit identifies the base revision
and does not alone identify the current installed implementation. No immutable
source snapshot or benchmark identity is claimed.
This is not proof of child CCD coverage, detector gaps, actual image WCS or
science-quality pixels. The harness Pixi environment did not have a Torchsky
subject installed; the native metadata check used the existing Torchsky Pixi
test environment without package installation or path injection.

Frozen CFHT metadata supplies the CaHK.MP9303 pair `2241196o`/`2241196p` and
the broadband u.MP9302 alternative `1891408o`/`1891408p`. Each processed plane
explicitly names its raw plane in `provenance_inputs`, and both recorded plane
footprints contain the center. Actual artifact URIs, bytes, individual CCD
lineage and header calibration are unresolved. No new CADC census was queried.

[canfar_readiness.json](canfar_readiness.json) records the successful readiness
session supplied by the parent task, including the required `/opt/canfar/bin`
PATH entry. It describes infrastructure readiness and makes no calibration,
scientific-result or immutable-container-digest claim. This metadata task
launched no remote session or science job.

Full returned metadata is preserved in the ignored artifact
`.local-artifacts/cosmos/2026-10-13-acquisition-products.json`; the manifest
contains its exact path, bytes and SHA-256. The original pilot artifact and
its hash remain unchanged. The next gate is a bounded exact-byte transfer,
then Torchfits inspection of headers/SCI/DQ/ERR, detector footprints/gaps,
WCS, units, exposure timing, variance and calibration lineage before any
scientific fit or benchmark. No full suite or benchmark was run.
