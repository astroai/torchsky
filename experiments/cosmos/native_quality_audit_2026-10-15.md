# Native detector quality audit — 15 October 2026

CANFAR headless session **j8wls5is** completed the targeted two-product audit
with 2 CPUs, 8 GB RAM and no GPU. The [full record](native_quality_audit_2026-10-15.json)
retains the submission, exact source/native/lock hashes, installed identities,
all statistics and limits. This is a product-quality inventory, not a solver or
scientific-performance benchmark. `training_ready=false` remains unchanged.

The exact frozen ACS FLC and NIRCam CAL inputs were checked again by size and
SHA256. Public Torchfits1.0.0 read 64-row tiles in a scratch-only Pixi0.81.0
environment with Python3.13.14 and CPU Torch2.13.0. The resolved lock, runner,
manifest, bootstrap and log are preserved under the ignored artifact directory.
The image tag is mutable; an actual container digest was not available.

- **ACS EXTVER1:** 8,388,608 SCI pixels; SCI/ERR all finite, ERR strictly positive.
  DQ is nonzero at 867,252 locations; 148,984 SCI values are negative.
- **ACS EXTVER2:** 8,388,608 SCI pixels; SCI/ERR all finite, ERR strictly positive.
  DQ is nonzero at 858,487 locations; 148,585 SCI values are negative.
- **NIRCam:** 4,194,304 SCI pixels; SCI/ERR and each VAR plane have 44,347 NaNs.
  DQ is nonzero at 303,419 locations. The 3,890,885 DQ-zero locations enter the
  separately named variance-algebra subset; DQ-zero is not a validated science
  mask. AREA is finite/positive everywhere, ranging from 0.9903529882 to
  1.0147429705.
- **NIRCam variance algebra:** over 4,149,957 finite locations, maximum relative
  `ERR²` versus the three-component sum is 3.63044e-7; maximum absolute discrepancy
  is 9.69923e-5. The DQ-zero subset has maximum absolute discrepancy 1.11597e-8
  and the same maximum relative discrepancy. These describe delivered Float32
  algebra, without a statistical coverage/covariance claim or acceptance cutoff.

Total inspected SCI locations: **20,971,520**. Negative calibrated SCI values
are reported, not clipped. Aggregate NaN/DQ-bit count equality is not proof of
pixelwise alignment; selection/censoring and instrument-specific DQ acceptance
remain to be verified. Native PSF/background, photometric calibration and
independent covariance/uncertainty validation remain open. These processed
products must not be relabeled as raw single-integrated-read observations.

The preceding runtime job chy2dh21 completed. An initial long inline audit
submission returned HTTP400 with no session created; the ordinary staged-script
retry was accepted and completed. Both submission records and the bounded local
two-row diagnostic are preserved. No unrelated session was changed or deleted.
