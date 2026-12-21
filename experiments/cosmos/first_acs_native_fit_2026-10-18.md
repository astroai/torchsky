# First ACS native-stamp engineering result — 18 October 2026

✓ One frozen real-data pass completed using installed Torchsky's native stamp
profiling and public Torchfits. All six predeclared compact candidates returned
successful bounded fits without bound hits. The Gaussian-plus-affine model
predicts excluded pixels better than a training-fit affine-only model for each
candidate. This establishes an executable real-data diagnostic, not calibrated
ACS PSF recovery, source identification, photometry, uncertainty coverage or SOTA.
`training_ready=false`; parent M0 and M1 scientific gates remain open.

## Frozen inputs and procedure

`jdxf52o3q_flc.fits`, ACS/WFC F435W, 2019-12-25, 1186 seconds; exact size
168,217,920 bytes and SHA-256
`5626479a26b03af878e939c511e07953fd3519c94cf52eabb8b92b32f8484311`.
Archive identifier: `mast:HST/product/jdxf52o3q_flc.fits`, ROOTNAME `jdxf52o3q`;
[MAST download](https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:HST%2Fproduct%2Fjdxf52o3q_flc.fits).
This URI can identify a later reprocessing: any retrieval must match the frozen
byte size and SHA-256 before it can replay this experiment. The CANFAR copy is
`/arc/projects/ots/torchsky-runs/cosmos-native-transfer-20261013182743/jdxf52o3q_flc.fits`.
SCI/ERR/DQ are selected by EXTNAME and EXTVER=2, with CCDCHIP=1 and delivered
SCI/ERR units ELECTRONS. A single 512×512 half-open detector ROI
`[1791,1100,2303,1612]` feeds six ranked 21×21 native stamps. No science image
resampling, finite-crop response normalization or stack/input double counting.

The frozen engineering mask is DQ==0 with finite SCI/ERR and positive ERR.
The fixed diagonal ERR² model is provisional. Pixels satisfying
`(global_x + 2*global_y) % 5 == 0` are excluded from proposal ranking and fitting.
The same predeclared training-only Gaussian score and strict local maxima select
all six candidates. No SNR threshold, after-fit reselection or real rerun.
Candidates are unconfirmed; compactness does not establish stellar identity.

The production integrated axis-aligned Gaussian is evaluated at continuous
centroids on native unit pixels. Signed Gaussian amplitude and affine background
are profiled with weighted QR. Four nonlinear centroid/log-width coordinates
use declared L-BFGS-B bounds and tolerances. The affine-only baseline is also
fit on training pixels only. Full protocol, exact executed source, all outcomes,
arrays, covariance limits, dependency identity and hashes are preserved locally.

## Per-candidate predictions

RMS is sqrt(mean((SCI−prediction)²/ERR²)), dimensionless, evaluated only on
excluded valid pixels. Δχ² is affine-only audit χ² minus Gaussian+affine audit
χ². Positive values describe better prediction under this working noise model;
they are not calibrated significances, degrees-of-freedom tests or p-values.

| Rank | Training / audit pixels | Model audit RMS | Affine-only audit RMS | Audit Δχ² |
| --- | --- | --- | --- | --- |
| 1 | 322 / 81 | 1.6854 | 3.1494 | 573.31 |
| 2 | 320 / 84 | 1.6051 | 3.2959 | 696.09 |
| 3 | 324 / 78 | 1.2054 | 1.8719 | 159.99 |
| 4 | 308 / 81 | 1.2735 | 1.5641 | 66.80 |
| 5 | 328 / 78 | 1.3342 | 1.6679 | 78.14 |
| 6 | 323 / 87 | 1.2615 | 1.4880 | 54.19 |

All optimizer status flags report success. Rank 2 stopped on relative function
tolerance with actual gradient infinity norm 1.6822e-7, above the 1e-7 gradient
tolerance; it is not reported as meeting that latter criterion. No bounds hit.
Ranks 3 and 5 share 90 stamp-footprint pixels; do not aggregate counts as
independent observations. Pixel splits within one CTE-corrected exposure are
not independent exposure- or population-level validation.

![Native ACS data, fitted Gaussian plus affine background and standardized residuals](../../.local-artifacts/cosmos/2026-10-18-first-acs-fit/montage.png)

Native detector x/y axes are zero-based pixels. Data/model color bars are
electrons, residual bars dimensionless; DQ-excluded pixels are gray. Data and
model share a scale within each row. Visible structure and audit RMS 1.21–1.69
expose model mismatch. Without confirmed stars, it cannot be attributed uniquely
to the PSF: extended/blended objects, background and noise may contribute.

## Verification and provenance

- Independent SciPy Gaussian-pixel integrals generated synthetic recovery data;
  centroid/width and signed linear parameters recovered within frozen tolerances.
- A large perturbation confined to synthetic audit SCI left proposals and all
  fitted parameters exactly unchanged.
- Independent SciPy ndtr responses on final real stamps differ by at most
  5.56e-17; independent whitened least-squares coefficients by at most 4.07e-11.
- Actual imports: installed editable Torchsky 0.4.0.dev0 and Torchfits 1.0.0;
  Python 3.13.14, Torch 2.13.0, NumPy 2.5.0, SciPy 1.18.0, Matplotlib 3.11.0.
  CPU Float64, one Torch thread. Input/source/protocol/Pixi lock hashes and dirty
  HEAD/import paths are in the JSON and immutable local artifact bundle. The
  recorded epsf hash and HEAD do not identify every file in a dirty checkout.
- No package installation, full suite, repeated full-detector scan, remote job
  or science comparator campaign was needed for this bounded experiment.

The exact first-run source remains frozen in the local bundle. The maintained
`first_acs_native_fit.py` CLI is a separate revision with explicit protocol/output
and synthetic-only execution; its separate checks do not rewrite first-run
provenance. Its initial staging-source lint found import-order violations from
setting plotting environment state before imports; the maintained revision
uses lazy plotting imports. Do not reinterpret lint as a science-fit failure.

Independent Luna review checked saved masks, residual/array identities, product
hashes, optimizer outcomes and stated limits without refitting. Its source-retention
condition is addressed by a separate post-run `source_snapshot.json`: the retained
`epsf.py` matches the first-run hash exactly, and a tar archive preserves `src/`,
`pyproject.toml`, `pixi.toml` and `pixi.lock`. This supplements, rather than changes,
the original manifest. It does not include built binaries, the installed environment
or the full FITS input, and is not a claim every source file was immutable at run time.

## What is missing next

1. Confirm a reference stellar sample (isolation, color, brightness and phase
   coverage), with independent sources/regions/exposures for calibration and
   audit. Retain nonstellar candidates as sky evidence, not as PSF stars.
2. Fit a supported empirical/spatial/chromatic response with wings and local
   additive structure; compare native predictions/photometry against appropriate
   Piff/PSFEx or ACS reference baselines. Test diffuse-flux retention and blends.
3. Validate DQ/censoring, CTE covariance and noise/calibration uncertainty.
   Gaussian amplitudes here are in delivered FLC electrons, not certified total
   stellar/incident flux; PAM/star-flat, color, wings and selection are unvalidated.
   Conditional linear covariance excludes nonlinear/selection/calibration errors.
4. Extend to independently predicted native exposures, then bounded HST–JWST–
   MegaCam field inference. JWST exact dark-input provenance is a separate noise/
   raw-physics gate; MegaCam needs variance/local-flat propagation, transient
   quality, transparency and color calibration. Neither blocked this ACS fit.
5. Freeze blind injection/holdout tests for field functionals, coverage,
   resolution and adding poorer exposures; then scale on CANFAR and broaden
   detection/segmentation/catalog comparisons. No arbitrary latent truth labels
   or unconditional distribution-free guarantees arise from this pixel split.

The existing legacy MPS band-grid bound issue is separately diagnosed as local
coordinate precision loss. This CPU native-stamp path does not use that grid;
repair requires stable coordinate semantics rather than widening tolerances.

See [compact frozen-result summary](first_acs_native_fit_2026-10-18.json),
[bounded protocol](first_acs_native_fit_protocol_2026-10-18.json), and the
local `.local-artifacts/cosmos/2026-10-18-first-acs-fit/` manifest for exact
first-run source/data/model/residual products. These products are local evidence;
remote durable archive publication is not claimed.
