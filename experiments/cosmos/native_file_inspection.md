# Two-file native detector inspection

[native_file_inspection.json](native_file_inspection.json) records exactly two
files retrieved from the persisted successful CANFAR transfer with local `vcp`.
Their recorded byte sizes and SHA-256 hashes match: ACS FLC 168,217,920 bytes,
NIRCam CAL 117,576,000 bytes, total 285,793,920 bytes. A missing old session is
not treated as failure of those persisted data. No other product was retrieved.
The earlier acquisition metadata snapshots retain their historical no-download
flags; this is a separate inspection record.

All FITS I/O used public Torchfits APIs in the core Pixi test environment.
Installed Torchfits/Torchsky paths and versions are recorded. The subject
checkout is dirty and its HEAD is not an immutable implementation identity.
Exact primary/extension header dictionaries and repeated cards are preserved
under the ignored artifact paths and hashes listed in the manifest. No custom
FITS parser, Astropy FITS I/O, or path injection was used.

ACS has two SCI/ERR/DQ groups, each 2048 by 4096 pixels; SCI and ERR are in
electrons, DQ is unitless. Headers identify ACS/WFC, F435W, a 2019-12-25
1186-second exposure, CALACS 10.4.1 and CRDS context hst_1328.pmap. The file
contains eight 32 by 64 distortion lookup arrays plus alternate headerlets and
a WCSCORR table. Repeated SCI metadata cards identify the embedded D2IMARR and
WCSDVARR EXTVERs. The active SIP/CD WCS uses those actual lookup arrays, read
through Torchfits and assigned to both native Torchsky and Astropy WCS objects.
Headerlets and WCSCORR are inventoried but were not reinterpreted.

The pilot center maps to **ACS SCI EXTVER 2 / CCDCHIP 1** at origin-zero
(2047.1442916, 1356.1620617), safely inside the array. It falls outside SCI
EXTVER 1 / CCDCHIP 2. Native/Astropy inverse checks around the inside-chip
point differ by at most 0.000060 pixels using Astropy defaults; the native
five-point pixel round trip differs by at most 0.000000119 pixels. These are
bounded coordinate checks, not an exhaustive upstream parity result.

NIRCam has SCI, ERR, DQ, AREA, VAR_POISSON, VAR_RNOISE and VAR_FLAT images,
all 2048 by 2048 pixels, plus an ASDF metadata table. Headers identify NRCB1,
F115W, FULL subarray, observation 2023-12-09, pipeline 3.0.0 and CRDS context
jwst_1584.pmap. SCI/ERR units are MJy/sr. Variance and DQ BUNIT cards are
absent and are recorded as missing, not assigned an independently certified
variance-unit interpretation. The recorded distortion, flat, area, photometric
and other CRDS reference names and pipeline step statuses are retained.

The same point maps to **NRCB1** at origin-zero (1886.6028916, 1167.2123811),
inside its array and recorded SCI S_REGION. Native and Astropy header-SIP
inverse checks differ by about 0.000000147 pixels. The FITS SIP is an
approximation to the authoritative ASDF/GWCS model, which was **not decoded
or evaluated**: `asdf` and `gwcs` are absent from this installed environment,
and no dependency installation was attempted. The file's ASDF metadata table
was inventoried through Torchfits only. See the official [JWST WCS description](https://jwst-docs.stsci.edu/jwst-science-calibration-pipeline/tips-and-tricks-for-working-with-the-jwst-pipeline)
and [science data overview](https://jwst-docs.stsci.edu/accessing-jwst-data/jwst-science-data-overview).

Only 5 by 5 crops at the in-chip locations were read for SCI/ERR/DQ and the
available area/variance images, 250 pixels total. Those samples are finite and
sampled DQ values are zero; this does not establish field-wide quality or a
valid science mask. Full science images, a fit and benchmarks were not run.

The actual files' active header WCS and SCI footprints support a shared pilot
point on ACS chip 1 and NIRCam NRCB1. Authoritative JWST GWCS, PSF evidence,
background/uncertainty and covariance semantics, calibrated flux consistency,
and scientific fit validation remain open gates. `training_ready` remains false.

The [bounded variance algebra addendum](native_variance_algebra.json) uses the
already saved NIRCam 5 by 5 crop, with no additional image reads. In Float64
comparison arithmetic, maximum absolute `ERR**2 - (VAR_POISSON + VAR_RNOISE +
VAR_FLAT)` discrepancy is 2.4752e-10 and maximum relative discrepancy is
1.9975e-7. Source Float32 machine epsilon is 1.1921e-7; these discrepancies are
consistent with Float32-level rounding. The installed public `pipeline_variance`
helper's Float32 result differs from the Float64 component sum by at most
7.9126e-11. No variance BUNIT is inferred, and no global covariance or science
calibration claim follows from this local algebra check.
