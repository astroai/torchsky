# MegaCam processed-u calibration investigation — 2026-10-14

The selected `1891408p` exposure has identifiable processed ADU semantics and
an applicable public static mask. A calibrated scientific likelihood remains
withheld: photometric transparency, source color, propagated uncertainty and
transient quality are unresolved. No stamp fit or training-readiness promotion
was performed.

This addendum preserves the [original inspection](megacam_native_inspection.md)
and its exact image identity. The machine-readable
[investigation](megacam_calibration_investigation.json) contains actual cards,
queries, UTC timestamps, response hashes, tiny calibration samples and limits.
Exact inbound artifacts and source documents are retained under ignored
`.local-artifacts/cosmos/2026-10-14-megacam-calibration/`.

## Verified units and photometric equation

`BUNIT` is absent. The actual history identifies Elixir, and the
[official CFHT processing description](https://www.cfht.hawaii.edu/Instruments/Imaging/Megacam/dataprocessing.html)
identifies its output DN as ADU. Public Torchfits decodes `BSCALE=1.31` and
`BZERO=42826.52`; those factors must not be applied again to returned pixels.
The previously read 25 Float32 science pixels agree with that encoding lattice
within the recorded rounding tolerance. Encoding does not establish a noise law.

The actual header specifies

`M = -2.5 log10(DN/600.089) + 25.121 - 0.232 (u_SNLS-g_SNLS)`.

This is the recorded zero point plus extinction at `AIRMASS=1.1`, with the
source color retained. It applies to measured object signal with appropriate
background handling, not to individual sky-containing crop pixels. The
[official calibration description](https://www.cfht.hawaii.edu/Instruments/Imaging/Megacam/megaprimecalibration.html)
explains the post-2015A SNLS reference and warns that zero points are supplied
even for non-photometric observations. The selected CAOM photometric/seeing/tau
fields are unset; `SKYFLUX=-9999` supplies no transparency evidence. No universal
AB-flux conversion or photometric-sky claim follows from these coefficients.

## Exact external references and actual pilot checks

CADC returned the three exact header references, each public by its release
metadata and each with 41 Parts (primary plus 40 CCDs):

- `cadc:CFHT/test.mask.0.40.00.fits.fz`: 11,384,640 bytes;
  archive MD5 `96603f9ba9a7fcd08242741e61e4b985`.
- `cadc:CFHT/15Bm09.bias.0.40.00.fits.fz`: 115,185,600 bytes;
  archive MD5 `5df31143b5c836997bcd79df6c461e05`.
- `cadc:CFHT/15Bm09.flat.u3.40.01.fits.fz`: 435,026,880 bytes;
  archive MD5 `cb1aa648bf2004f3ed9c8ad865bd6f1b`.

Only the small mask was fetched in full; its size and MD5 match, with SHA-256
`3d2b0c7ee24544f0416983a45201bdf382c31760ae2c9408475746d39679102a`.
Science history explicitly applies its `ccd22` extension. That mask has the
same 4644×2112 array shape: the pilot 5×5 at zero-based half-open
`[1016,4198,1021,4203]` is entirely 1, the sampled overscan is 0, and the sampled
active edge is 1. History describes multiplication by this binary mask.
Its detector-section headers are placeholders, so alignment is supported by
the named processing reference and array samples, not by a mask WCS.

The [documented CADC cutout service](https://www2.cadc.hia.nrc.gc.ca/en/doc/data/)
returned only flat CCD22 pixels `[23][1017:1021,4199:4203]` in FITS one-based
inclusive coordinates: 51,840 bytes. Flat detector identity/section match the
science CCD. Two requests returned identical 25 Float32 values, ranging from
0.7224001 to 0.7450001. Their file hashes differ, so each response identity is
recorded separately. This is not a verification of the complete flat's archive
checksum. The bias and complete flat were not downloaded.

The official processing description says flat correction updates CCD gain
keywords using a reference scale. The actual processed `GAINA=1.2478 e-/ADU`
times flat `FLATSCAL=1.3142920814` is consistent with the flat input header's
`GAINA=1.64`. This consistency is an inference, not verification of the raw
science gain. Actual `RDNOISEA=3` is explicitly commented as electrons.

## Remaining likelihood gates

The exact selected-observation query returned eight CAOM Artifact rows: raw
and processed FITS plus six previews/thumbnails. No attached uncertainty map
was found; the processed image itself has no ERR/DQ/weight/variance extension.
A wider initial name-pattern query timed out and remains incomplete. These
queries do not prove global absence of external uncertainty products.

The measured flat varies per pixel. Conditional detector algebra would
propagate photon and read noise through the local flat, rather than treating
the reference CCD gain as a complete variance map. That derivation also needs
a valid source-plus-sky expectation, calibrated input gain, detrend uncertainty,
covariance and encoding treatment. No variance or likelihood was computed.

The static mask closes only the applied static-mask check for these pixels.
Transient defects, cosmic rays, saturation handling, background, transparency,
SNLS source color, independent photometric/astrometric calibration and PSF
response remain open. Prior native/Astropy WCS agreement is header geometry
evidence; it does not certify independent astrometric accuracy.

The installed Torchfits path, editable Torchsky path, base commit and dirty
checkout flag are recorded. No environment installation, remote job, new
production module, full image read, fit or full suite occurred.
