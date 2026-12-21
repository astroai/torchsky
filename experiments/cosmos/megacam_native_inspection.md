# Bounded MegaCam processed-u transfer and inspection

[megacam_native_transfer_2026-10-13.json](megacam_native_transfer_2026-10-13.json)
records one AstroAI headless job, session `ac9y3m2b`, run
`cosmos-megacam-native-20261013210921`, with 1 CPU, 4 GB and no GPU. Dry-run
parsing verified one replica, resources, environment, command and tab-encoded
runtime arguments before create. The worker used the documented
`/opt/canfar/bin` PATH, `PYTHONNOUSERSITE=1`, and unset `PYTHONPATH`.
No certificate verification bypass, environment installation, extra job,
raw/reference download or unrelated cleanup occurred.

The job retrieved exactly `cadc:CFHT/1891408p.fits.fz` with `cadcget -o`.
The persisted log records success at **2026-10-13T21:10:25Z** after verifying
**296,147,520 bytes** and archive MD5
`7bdf27af529f74d83fe205294d111118`. Downloaded SHA-256 is
`0016341399afa8608487bf9b868da22dc9609f3866ac8668d37a24043b11ce31`.
The durable file is
`arc:projects/ots/torchsky-runs/cosmos-megacam-native-20261013210921/1891408p.fits.fz`.
Its sole local retrieval to `/private/tmp/cosmos-megacam-inspection` matches all
three identities. Exact source/argv, dry-run output, log and checksum evidence
are preserved; success is based on persisted data rather than pod lifetime.

[megacam_native_inspection.json](megacam_native_inspection.json) records public
Torchfits header/HDU/shape reads and one 5 by 5 pixel subset under the core
Pixi test environment. Installed package paths/versions and dirty subject
identity are explicit. No custom FITS parser, Astropy FITS I/O or path injection
was used. Exact original compressed headers and repeated processing HISTORY
cards are retained in the ignored hashed artifacts.

The file contains a primary HDU and **40 CCD image extensions**, `ccd00` through
`ccd39`, each 4644 by 2112 pixels, Rice compressed. Active `DATASEC` is
`[33:2080,1:4612]`; the stored arrays also contain overscan/non-active pixels.
The compressed table's NAXIS1 differs from image width, so WCS geometry uses
the actual image shape from public Torchfits `read_shape`, with original headers
preserved unchanged.

Headers declare FK5/J2000, while the pilot archive point is ICRS. An explicit
Astropy reference frame conversion precedes both numeric WCS implementations.
Exactly **ccd22, HDU 23** contains the pilot point in its active DATASEC, at
origin-zero **(1018.42265695, 4200.33783935)**. Native/Astropy inverse differences
are at most 5.39e-10 pixels across the bounded CCD checks; the active CCD's
five-point corner/center native round trip is about 1.91e-10 pixels. This is
current header TAN geometry, not independent astrometric-catalog validation.

Primary metadata identifies MegaPrime/MegaCam, `u.MP9302`, a 600.089-second
OBJECT exposure from 2016-02-03, and Elixir processing. HISTORY records amplifier
splicing, bad-pixel masking, overscan, bias and flat-field operations; references
include `test.mask.0.40.00`, `15Bm09.bias.0.40.00` and
`15Bm09.flat.u3.40.01`. Photometric/color/extinction coefficients and per-amplifier
gain/read-noise values are retained as evidence, not independently certified
calibration.

**BUNIT is absent.** HISTORY describes ADU operations but does not certify the
current image's electron/flux response. This file supplies no separate ERR,
DQ, weight or variance extensions; the applied bad-pixel mask is an external
reference and the single finite 25-pixel crop does not establish a science mask.
Units, uncertainty/covariance, PSF, photometric response and independent
astrometry therefore remain open gates. `training_ready` is false. No full
image fit, benchmark or scientific scorecard was run; earlier metadata snapshots
retain their historical no-download flags.
