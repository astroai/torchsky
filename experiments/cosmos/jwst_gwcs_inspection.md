# Authoritative NIRCam embedded GWCS inspection

The existing native NRCB1 CAL file's embedded authoritative GWCS graph is now
decoded and evaluated. This closes the earlier missing-ASDF/GWCS inspection
item for this exact file. It does not establish external astrometric truth,
calibration acceptance, or `training_ready`; that flag remains false.

The file is
`jw02514159001_03201_00002_nrcb1_cal.fits`, 117,576,000 bytes, SHA-256
`22c44845cd6d9e837e5b15907571663fe8a031da5e33e1461a9d4a25be8075f4`.
It is the already acquired 2023-12-09 NRCB1/F115W/FULL product, not a new
acquisition. Torchfits 1.0.0 public `open` and `table.read_torch(hdu=8,
columns=['ASDF_METADATA'])` read the headers/shape metadata and 65,555-byte
payload. The payload SHA-256 is
`4987fca3eb5d2522a242102b7841bdf672c5dfc9b3b1346ade284805f0b5623a`.
No science-image arrays, Astropy FITS reader, fitsio, or custom FITS parser were
used. Streaming byte hashing establishes identity, not calibration quality.

The core subject is explicitly installed in its existing Pixi test environment:
Torchsky 0.4.0.dev0 at `/Users/fabbros/src/astroai/torchsky/src/torchsky/__init__.py`,
HEAD `e0d023b362717b5cd3f1a63cb17ee48679a559cd`, dirty. Recorded source hashes
identify the WCS implementation used. No checkout was injected into `sys.path`.

An isolated `/private/tmp/torchsky-jwst-gwcs` Pixi comparator environment uses
Python 3.13.14, ASDF 5.4.0, GWCS 1.0.3, asdf-astropy 0.11.0, Astropy 8.0.1,
NumPy 2.5.4 and SciPy 1.18.1. Its manifest/lock are preserved. This uses the
official registered ASDF/GWCS extensions without installing the larger harness
`smacs` JWST/STPSF lane or changing core dependencies. No user-site installation
or CANFAR session was needed. `asdf.open` receives only the Torchfits-extracted
ASDF payload, with `lazy_load=True`, `strict_extension_check=True`, and
`validate_checksums=True`. Deserialization and graph evaluation emitted no ASDF
warnings. External `fits:SCI` array references remain unloaded.

The graph is `detector -> v2v3 -> v2v3vacorr -> world`; world is explicitly ICRS.
Detector inputs are origin-zero `(x,y)`, while image arrays are `(y,x)`. The
bounding box is `[-0.5,2047.5]` on both axes. Torchfits reports all seven image
extensions as 2048 by 2048, agreeing with lazy ASDF SCI shape metadata and FULL
subarray sizes. `model.array_shape` and `model.pixel_shape` are absent (`None`),
so callers cannot infer the image dimensions from those GWCS properties alone.

## Bounded geometry evidence

The pilot ICRS point `(150.116321,2.20583)` degrees numerically inverts to
`(1886.6028914355,1167.2123807653)` origin-zero pixels, inside the detector and
array. A 9 by 9 grid over pixel centers 0 through 2047 plus five points at the
pilot and +/-10 pixels evaluates to finite authoritative ICRS coordinates.
On these 86 points the native header-SIP approximation differs from the
authoritative graph by at most 0.0000129873 mas in local tangent distance.
Applying the native header-SIP inverse to authoritative sky coordinates differs
from the known detector inputs by at most 0.000000422169 pixels. The native
header-SIP internal round trip is at most 0.00000000556591 pixels. These are
numerical comparisons on this product, not independent archive-level astrometry.

The default GWCS inverse is an embedded approximate inverse polynomial:
its maximum 86-point forward/inverse round trip is 0.000547841 pixels. Passing
`tolerance` to `invert` does not refine an available model inverse. Explicit
`numerical_inverse(tolerance=1e-10,maxiter=100,quiet=False)` succeeds at the
pilot; default inverse there is `(1886.6028748087,1167.2124084072)`. On the
full bounded grid, explicit `numerical_inverse(tolerance=1e-6,maxiter=100,
quiet=False)` raises `NoConvergence`; exact slow-convergence indices are in
the machine-readable report. Earlier tighter/default-quiet probes produced
NaNs. No successful grid numerical-inverse precision is claimed.

## Real-data-discovered core repairs

Raw detector-to-V2/V3 sampling initially failed because its valid reflected
JWST parity produces a determinant near -0.000944271, while
`RegularGridTransform2D` required a positive determinant. The Newton/Jacobian
math supports either consistent sign. The guard now accepts uniformly positive
or uniformly negative sampled determinants above an absolute-magnitude floor,
and still rejects zero, small magnitude, and sign-changing folds. Composite
pose/residual calibration preserves the frozen table's parity; the exposure
affine correction remains orientation preserving. Physical V2/V3 signs are
preserved. A preliminary explicit reflected-chart experiment is retained in
the historical pre-repair record; the final runtime route uses the raw signed
V2/V3 coordinates directly.

The optional `freeze_live_gwcs` wrapper also passed `bounds` positionally to a
keyword-only sampler; it now forwards `detector_bounds=bounds`. Package tests
exercise its callable and `pixel_to_world_values` paths while mocking only the
optional-package availability boundary. The actual authoritative graph uses
the public callable sampler with a separate explicit comparator process; it
does not introduce an Astropy/GWCS production backend.

After repair, a 9 by 9 native bicubic table over a 64 by 64 pixel neighborhood
of the pilot passes the existing 0.01-mas p99 / 0.05-mas maximum gates using
256 independent random and 128 edge points. Maximum errors are 7.73096e-8 mas
(random) and 5.84041e-8 mas (edges). Five local inverse checks against actual
GWCS V2/V3 have maximum detector error 8.34432e-10 pixels; first/second
coordinate AD is finite. Only 81 table nodes plus those 384 validation points
were evaluated by this final sampler. Synthetic core regressions independently
check forward values, inverse round-trip gradients/Hessians, consistent-negative
maps and sign-changing/singular rejection in Float32/Float64. Sampled Jacobian
checks do not prove global injectivity between validation points.

## Remaining calibration/science gates

Embedded calibration metadata identifies pipeline 3.0.0, CRDS `jwst_1584.pmap`,
distortion `jwst_nircam_distortion_0233.asdf`, filter offset
`jwst_nircam_filteroffset_0006.asdf`, flat `jwst_nircam_flat_0719.fits`, area
`jwst_nircam_area_0212.fits`, and photometry `jwst_nircam_photom_0175.fits`.
The embedded detector1 log contains a CRDS error determining the best
`pars-darkcurrentstep` reference (no match found). Step statuses, photometric
conversion metadata, units, and exact reference names are preserved in the
artifact; the error is not silently discarded or resolved by this inspection.
SCI/ERR retain MJy/sr labels; absent variance-extension BUNIT cards are not
independently certified by model decoding. No CRDS reference reacquisition or
pipeline reprocessing, external astrometric truth, PSF/flux/background/UQ
acceptance, full-image fit, or training promotion was performed.

## Artifacts and checks

[jwst_gwcs_inspection.json](jwst_gwcs_inspection.json) records compact evidence
and SHA-256 identities for the exact optional environment manifest/lock,
extraction/evaluation/comparison scripts, extracted ASDF, header metadata,
full pointwise oracle results, and pre-repair comparison under the ignored
`.local-artifacts/cosmos/2026-10-14-jwst-gwcs/` directory. The scripts reproduce
the experiment from the existing local file and that explicit temporary
environment; restore the preserved bundle at its recorded temporary path
before rerunning.

Focused core checks:
`pixi run -e test -- pytest tests/test_wcs_detector_astrometry.py
tests/test_wcs_optional_extras.py tests/test_wcs_gwcs_sampling.py -q`:
31 passed, 1 unavailable-device skip. Configured `pixi run typecheck` passes
with zero errors and the existing root `__all__` warning. Explicit Pyright on
`detector_astrometry.py` and `gwcs_live.py` passes with zero errors/warnings.
The first whole-tree preflight found three unused imports in the parent's
in-progress positive-NLL test file; that separate work was preserved and the
final gate result is recorded in the core investigation trajectory. No full
suite or scientific benchmark was run.

Official references: [ASDF open API](https://www.asdf-format.org/projects/asdf/en/5.4.0/api/asdf.open.html),
[GWCS ASDF graph](https://gwcs.readthedocs.io/en/latest/gwcs/pure_asdf.html),
[JWST WCS description](https://jwst-docs.stsci.edu/jwst-science-calibration-pipeline/tips-and-tricks-for-working-with-the-jwst-pipeline).
