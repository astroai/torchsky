# One Sky and Torchsky integration roadmap

**Private working plan · started 12 December 2026 · updated 13 December 2026**

The first deliverable is a single sky observed through two instruments. Use dithered views on two detectors, a variable star, a faint constant companion and diffuse light. Fit the scene on the training visits, freeze the instrument calibration, and ask whether we can predict unseen pixels and recover the primary's change in flux without moving light into its neighbour. Start with a known scene. Repeat with no input catalogue.

**Decision.** Keep developing the solver in this repository. Have it call an installed Torchsky through a small adapter. Move a primitive into Torchsky only when an independent reference and a second consumer can exercise it. Publish benchmark implementations and evidence separately through the harness. Keep private branch history out of the public repositories.

## Implementation snapshot · 13 December 2026

Lab `5f116b77` contains Torchsky `b1ff21c0` in its history. The working
changes below use an independently installed Torchsky built on that revision.
The starting points below remain historical references. Torchsky imports no private code.

- [x] The [native bridge](test2_solver/torchsky_bridge.py) shares one set of
  moving point and Gaussian sky nodes across instruments. Each visit binds
  its own WCS, detector footprint, pixel areas, spectral response, wavelength
  weights and mask. Apply charge transport to the illuminated scene before
  masking. A differentiable nonlinear WCS requires a tensor projector.
- [x] The [reference tests](test2_solver/test_torchsky_bridge.py) recover
  a variable primary, a fixed companion, an extended source and three
  visit backgrounds. They predict the fourth visit without fitting its
  pixels. Independent pixel integrals supply the truth. The small dense
  fit assumes known geometry, variability basis, spectral templates and
  fixed variances. It supports neither arbitrary nonlinear fitting nor
  blind calibration. It leaves the existing Stage One solver in place.
- [x] The [tile regression](test1_f6/test_tiled_support.py) includes light
  from a broad source centred 30.25 pixels outside the detector. Accounting
  for both source and optical support reduced maximum pixel error against
  analytic integration from 0.10150634 to 9.09e-7 or less. Forward and
  transpose use the same support. Measure memory for the widest intersecting
  source before scaling. Coarse Fourier interpolation remains approximate.
- [x] Torchsky now profiles signed `flux_modes` at fixed positions and
  supports `temporal_basis` during catalogue discovery. In the harness
  study `20261213_psf_nonnegative_visit_search`, rejecting negative sampled
  fluxes removed a false split and lost one 0.95 pixel companion. The
  fixed-position estimate remains signed. Calibrate the whole search on
  independent null fields before interpreting fitted uncertainties.
- [x] In `20261213_psf_period_search`, a fixed-position frequency scan
  profiles out the other star independently on each visit, then refits the
  selected variable using the full covariance and a constant neighbour.
  At 0.95 pixels the bright variable was selected in 31/32 grid injections
  and the faint variable in 13/32. The procedure flagged 6/128 constant
  pairs. Its null calculation assumes exact geometry and known independent
  Gaussian noise. Recalibrate after position search and PSF estimation.
- [x] The harness split audit quarantines 2023-03-03 from the frozen
  DECaPS-East inventory. The 792 remaining exposures are an upper bound.
  The two development `r` mosaics in `20261213_psf_decam_wing_transfer`
  test conditional prediction at radii 5 to 8 pixels on all 61 active CCDs.
  They cannot measure independent season transfer or total flux accuracy.

### Joint calibration and wing misspecification

The [calibration experiment](test2_solver/fit_response.py) fits six
training visits of two simulated instruments. Its [tests](test2_solver/test_fit_response.py)
predict one additional exposure per instrument using metadata alone.
A moving variable star, a second variable star and a Gaussian extended
source have shared flux parameters. Each training visit has a free
pedestal. The core width varies with instrument and focus. The fit
profiles the fluxes and pedestals at each trial PSF. The masked pixels,
rotation, plate scale and native count or surface-brightness units differ
between the two instruments. The held target is source signal, with no
estimated pedestal on the new visit.

For the Gaussian control, learning the widths reduced the largest held
component flux error from 28.05% to 0.99%. Carrying PSF uncertainty
increased the variance of the primary's temporal amplitude by 27.3%.
Finite differences of a separate analytic detector renderer checked the
full local covariance, including cross-terms.

The harder test places 23% of the light in a wing with 3.2 times the
core width. The table uses the larger error across both instruments.
Encircled energy is measured before pixel integration at radii 1, 2 and
4 pixels. All fits use the same noisy training data.

| Fitted PSF | Native signal relative L2 | Worst component flux | Worst encircled energy |
|---|---:|---:|---:|
| Gaussian with learned width | 6.30% | 19.91% | 13.81 percentage points |
| Learned wing fraction, width ratio fixed at 2.5 | 1.81% | 5.85% | 4.45 percentage points |
| Learned fraction and width ratio, starting at 2.5 | 1.44% | 5.02% | 2.90 percentage points |

The last fit inferred a ratio of 3.41 with local standard error 0.25.
Its wing fraction was 26.34%. Both point sources improved, but the
extended flux error rose from 4.33% to 5.02%. Treat that as an explicit
regression. One noise draw with known geometry and time functions cannot
establish coverage or separate diffuse structure from scattered light.
Keep the fixed-ratio control. Vary background structure, sampling and
wing scale independently before expanding the model family.

### Public implementation and the real-data control

Torchsky `fit_shared_response` calibrates signed response modes and
local scenes by weighted block QR and Gauss–Newton steps. Its inverse
information blocks include calibration uncertainty. The nonlinear
positive mixture and experiment schedule stay here in the lab.

In harness study `20261213_psf_joint_calibration`, 925 training pairs
constrained a joint correction to the Torchsky mesh model. The 301
separate pairs cover 61 active CCDs on each DECaPS-East development
visit. Median-centred repeat RMS changed from 46.55 to 46.42 mmag.
The 90th percentile worsened from 36.22 to 37.51 mmag. The original
Unit Huber fit gave 45.73 mmag RMS and Piff 45.84 mmag, a difference
consistent with zero under paired detector resampling. Keep all three
extreme repeat discrepancies in the score. The same stars dominate
the different profile measurements and show large aperture differences.

**Next decision.** Require improvement in both point-source recovery
and extended or diffuse flux before promoting a learned wing model.
Use additional nights to test the extreme repeat differences and to
distinguish variability from local measurement errors. Run the new
calibration on the training nights only. Freeze the relative scale
and the response before scoring additional visits.

### Reproduce the private checks

Run the bounded checks from the harness checkout with the sibling paths
shown here. Confirm the imported path points into the test environment.

```sh
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
pixi run -e test install-subject ../torchsky
pixi run -e test -- python -c 'import torchsky; print(torchsky.__file__)'
pixi run -e test -- python -m pytest -q -p no:cacheprovider \
  ../torchsky-lab/experiments/onesky_v7/test2_solver/test_torchsky_bridge.py \
  ../torchsky-lab/experiments/onesky_v7/test2_solver/test_fit_response.py \
  ../torchsky-lab/experiments/onesky_v7/test1_f6/test_tiled_support.py
```

**Next integration test.** Use two calibrated instruments with disjoint
bad pixels and a moving source crossing a chip edge. Run catalogue-free
discovery on one group of visits, select a time model on another and
predict a third group. Include a variable faint companion, both stars
constant, a transient, unresolved fluctuations and broad wings. Compare
against fixed positions and known periods so losses from detection,
frequency choice and response modelling remain distinguishable. Freeze
the thresholds before real-data evaluation. The longer checklist below
covers the additional requirements for each milestone.

## Starting points

| Snapshot | What to reuse |
|---|---|
| [Lab `onesky` at 67f6cf35](https://github.com/sfabbro/torchsky-lab/tree/67f6cf35416f7640802bb70eb4c81ad951e39996/experiments/onesky_v7) | [Scene and exposure solver](test2_solver/stage1_solver.py), [free-form renderer](test1_f6/candidate_b_freeform.py), [measurement records](test6_measurement/measure_record.py), [real-data bridge](stage_s1_bridge/v3_v7_bridge.py) and [joint spectrophotometry](stage_s2_union/spherex_joint_operator.py). The [handoff](ROADMAP_AND_HANDOFF.md) is a dated snapshot. |
| [Torchsky at 6115cb64](https://github.com/sfabbro/torchsky/tree/6115cb6422ea28437f4cc31f9ed9a2050c1ccb9b/src/torchsky) | [Scenes](https://github.com/sfabbro/torchsky/tree/6115cb6422ea28437f4cc31f9ed9a2050c1ccb9b/src/torchsky/scene), [response operators](https://github.com/sfabbro/torchsky/tree/6115cb6422ea28437f4cc31f9ed9a2050c1ccb9b/src/torchsky/map/operators), [crowded fits](https://github.com/sfabbro/torchsky/blob/6115cb6422ea28437f4cc31f9ed9a2050c1ccb9b/src/torchsky/catalogs/crowded.py) and [PSF conventions](https://github.com/sfabbro/torchsky/blob/6115cb6422ea28437f4cc31f9ed9a2050c1ccb9b/docs/models/psf-conventions.md). Gaussian pixel quadrature and `ts.psf.fit_star` have already landed in this fork. Use `fit_star` as the isolated Gaussian, fixed-variance control. |
| [Harness at 7d7167ca](https://github.com/sfabbro/torchsky-harness/tree/7d7167ca22f8d448b7cd485a2dcbb75867457a09) | [Experiment guide](https://github.com/sfabbro/torchsky-harness/blob/7d7167ca22f8d448b7cd485a2dcbb75867457a09/docs/psf-benchmarks.md), [comparison matrix](https://github.com/sfabbro/torchsky-harness/blob/7d7167ca22f8d448b7cd485a2dcbb75867457a09/campaigns/continuous_sky/psf_comparisons.toml) and frozen evidence. Historical runs retain their actual installed subject identities. |

### The failure to fix first

The [two-visit DECaPS-East study](https://github.com/sfabbro/torchsky-harness/blob/7d7167ca22f8d448b7cd485a2dcbb75867457a09/benchmarks/scorecards/20261212_psf_detector_response/README.md) used Source Extractor positions and 301 matched reserved stars across 61 active CCDs. It measured repeatability on selected bright sources. Absolute accuracy and catalogue completeness remain open.

| Measurement | Real repeat RMS, mmag | Real median absolute difference, mmag | Simulated blended primary RMS |
|---|---:|---:|---:|
| Piff shape | 45.841 | 10.176 | — |
| PSFEx shape | 47.015 | 11.057 | — |
| Torchsky Unit Huber | 45.729 | 10.941 | 6.16% |
| Same shape with leakage-constrained correction | 45.337 | 8.205 | 11.27% |
| Joint two-star fit when selected | 55.07 | 14.19 | 0.90% |

A static companion can contaminate both visits by almost the same amount. The fixed threshold used to select the two-star fit also flagged 271 of 512 isolated controls. Keep both extremes as regression cases. The next result must show recovery of variable and constant components, calibrated false detections and held pixels together. A general ranking remains open.

## Where the boundary goes

| Concern | Owner and next change |
|---|---|
| Sky | Use `SourceCatalogScene` and `GaussianItemScene` where their semantics agree with `SkyAtoms`. Keep stable source IDs, reference epochs, motion, exact points, intrinsic extent, spectra, time variability and diffuse fields on the sky side. The lab owns split, merge, birth and removal decisions. |
| Observation | Map `ExposureSpec` into the observation metadata consumed by `ObservationOperatorAdapter` and the native response path. Carry WCS, epoch and shutter, detector coordinates, passband, units, masks, calibration state and noise. Read arrays at the application boundary with Torchfits. Preserve raw provenance. |
| Instrument | Torchsky owns tensor operators, response evaluation, forward and derivative contracts. Lab adapters may choose implementations. Calibration belongs to a visit, detector or explicitly shared group. A kernel must be evaluable on a new scene without the training star list. |
| Inference | Keep the v7 optimization schedule, exploratory representations and checkpoint policy private. Reuse Torchsky nuisance projection, stellar flux solves and `fit_sky` where their linearizations agree. Add public primitives only when missing. |
| Evidence | The harness owns frozen public inputs, opt-in campaigns, comparator installation, matching, scoring and resource accounting. Run private arms inside the lab against the same input and output schema. Public runners must work with no private source, paths, artifacts or credentials. |

### Forward and fitting contract

For exposure $e$, pixel $p$ and sky direction $u$, let $S_\phi(u,\lambda,t)$ be spectral radiance, including point measures and diffuse emission. The optical response $K$ includes the distorted WCS and integration over the pixel footprint. $T$ carries throughput and the declared conversion to expected photoelectrons. For a detector with time-dependent charge collection, keep a sequence of incident increments.

$$
q_{epk}=\int_{t_k}^{t_{k+1}}\!dt\int d\lambda\int d\Omega\,
T_e(u,\lambda,t)K_{ep}(u,\lambda,t)
\left[S_\phi(u,\lambda,t)+B^{\rm sky}_e(u,\lambda,t)\right].
$$

$$
(\mu_e,h_{e+1})=D_{\theta_e}(\{q_{ek}\}_k,h_e)+ (b^{\rm electronic}_e,0).
$$

$D$ follows the instrument's actual collection, transfer and digitization order. $h$ carries only genuine persistence or trap history, keyed by sensor and physical time. Include upstream offsets at the stage where they arise. This equation shows an output offset. Calibrated images require the response remaining after each recorded pipeline correction. Avoid applying gain, flat, QE, area or pixel integration twice. A masked or cropped wing remains lost. Use unit source measures for integrated point flux, solid angles for diffuse radiance, and explicit wavelength weights for densities. Use the local WCS Jacobian only where comparison to full projection passes, especially at mosaic edges.

The observable response to a finite star on a nonlinear detector is $\mu_e(S+f\delta_u)-\mu_e(S)$. Sum simultaneous illumination before the nonlinear stages. Use $J_e^T v$ at the current state for derivatives. A linear, fixed operator can use its ordinary transpose. For radio visibilities use the complex measurement equation and its Hermitian adjoint. For count data use nonnegative rates and the appropriate Poisson or detector likelihood.

Minimize a specified data loss plus explicit penalties, $\sum_e -\log p(y_e\mid\mu_e,\theta_e)+R(\phi,\theta)$. Start with deterministic profiled optimization. Test likelihood ratios against null injections after the full search. For model-dependent Gaussian variance, include the log determinant for likelihood comparisons. Label any frozen-weight step as a local approximation. Carry `var0_level` and `var0_photon` from the lab's `model_variance` so sky shot noise enters once. Test below, at and above the reference level. Separate weight estimation from the noisy residuals being scored.

## Sequence of reviewable changes

### 0. Freeze the controls in the harness and lab

- [ ] Make a manifest with hashes of software, weights, source selection, raw products, calibration versions, masks, held regions, units and seeds. Include detector rosters, expected missing sensors, previous experiment use and the tool version for each comparator. Run a fresh, noneditable Torchsky installation and record its import path. Prevent the lab checkout's older `src/torchsky` from shadowing the installed build.
- [ ] Keep the [original inventory](https://github.com/sfabbro/torchsky-harness/blob/7d7167ca22f8d448b7cd485a2dcbb75867457a09/campaigns/continuous_sky/protocol/in/psf_decam_east_20261205.json.gz) unchanged. Its 1,707 `griz` visits comprise 709 training, 182 development and 816 nominal season-test exposures. The [pilot](https://github.com/sfabbro/torchsky-harness/blob/7d7167ca22f8d448b7cd485a2dcbb75867457a09/campaigns/continuous_sky/protocol/in/psf_decam_full_plane_pilot.json) inspected 975918, 975921, 975928, 1179801 and 1179803. The last two belong to `blind_2023` and were used for multiband calibration. Quarantine their entire night (2023-03-03, 24 visits) in a derived split. **At most 792 visits across 37 nights** remain before auditing other access, adaptation and failed processing. Keep 2021-03-21 in training or replay. Fail the blind runner if a quarantined night, a duplicate product hash or a tuning exposure appears in the scoring set.
- [ ] Keep separate tests for known sky on a new visit, new stars behind spatial buffers, a new field, a new detector and an unseen instrument. Hold all visits of the same object together when testing new sources. Define zero-shot and target-calibrated tracks separately. In the latter, allow only designated guide regions on the target visit, with neighbour and wing exclusion buffers. Report their pixel budget.
- [x] Reproduce one existing scorecard from its saved inputs. The signed temporal control and the archived wing replay reproduced their respective measurements. Resolve unexplained differences before fitting new models. Never replace the original result.

### 1. Build the smallest bridge in the lab

- [ ] Add `test2_solver/torchsky_bridge.py` and `test2_solver/test_torchsky_bridge.py` next to [the Stage One solver](test2_solver/stage1_solver.py). Keep `_atoms_to_detector` and `_render_exposure` as independent checks during migration. Map two bands and two dithered views of a shared point pair plus an extended Gaussian. Include unequal scales, background, a bad pixel, partial footprint and a source crossing a chip boundary. Use noiseless truth first. Extend to several training visits and an independent validation visit for recovery.
- [ ] Render once with `NativeQuadratureResponseOp`, once with a converged independent pixel integral and once through `FreeFormFFTF6`. Compare total and captured flux, centroids, moments, encircled energy and per-pixel residuals. Check $\langle Ax,y\rangle=\langle x,A^Ty\rangle$ and finite differences for flux, position, colour and kernel modes. Test stateful responses with directional derivatives and a finite companion injection.
- [ ] Require agreement with the precision and quadrature convergence budget recorded before fitting. An adjoint test alone cannot catch identical flux loss in both directions. Check source order, chunking and detector order. Reverse the processing order for memoryless exposures. For history-dependent cases preserve chronological state or provide the correct initial state per block.
- [x] Keep the first change private and runnable with no real data. If existing Torchsky interfaces suffice, the public package needs no change in this step.

### 2. Fit shared light and backgrounds before adding PSF capacity

- [ ] Start with known response and fixed positions. Solve jointly for constant neighbours, variable per-visit amplitudes, diffuse sky shared in celestial coordinates and allowed detector backgrounds. Then free centroids and motion. Finally discover sources from the whitened residuals across visits, validate proposals on independent training folds, and refit neighbours together. Keep a variability search for one-visit transients. Measure the selection function using empty regions and unresolved populations.
- [ ] Fix photometric scale, throughput normalization, PSF centroid versus WCS shift, and the additive sky zero point with standards or declared gauges. Carry unconstrained directions to the output. Protect extended structure, faint wings and surface-brightness fluctuations with separate injections. A constant sky and an arbitrary detector offset are degenerate without extra information.
- [ ] Compare joint nuisance projection, delayed residual sky updates after the stellar fit stabilizes, and the current mesh. Fit the update cadence on development nights. Compare sky-only, detected-neighbour, faint unresolved field and combined models at identical source lists. Include a control where the true PSF is known.
- [ ] Reuse the [measurement record](test6_measurement/measure_record.py) logic on small systems. At a common linearization let $z$ contain shared sky and calibration increments and $b_e$ contain exposure-private nuisance increments. For a normal system $H\Delta=g$, accumulate

$$
\bar H=\sum_e (H_{zz,e}-H_{zb,e}H_{bb,e}^{+}H_{bz,e}),\qquad
\bar g=\sum_e (g_{z,e}-H_{zb,e}H_{bb,e}^{+}g_{b,e}).
$$

Eliminate shared modes only after accumulation, with shared penalties counted once. Test against a dense joint solve including cross-covariances, rank loss, exposure permutations and correlated noise. Rebuild affected blocks on changes to support, variance, masks or the model. When noise couples visits, whiten jointly or carry the coupling in the shared system. At scale use sparse blocks or Jacobian products. A dense all-sky normal matrix is only a small-fixture oracle.

### 3. Compare three PSF families with the same scene and likelihood

| Family | What to fit | Critical control |
|---|---|---|
| Physical | Wavelength-dependent pupil and aberrations, atmosphere or AO, field distortion, motion during readout, filter and QE, charge collection, transfer, persistence and electronics as applicable. | Separate monochromatic checks and flats, gain, trail or overscan tests. Check flux accounting including edge and deferred charge. |
| Hybrid | Add smooth or learned residuals in the physical stage where the discrepancy appears. Constrain normalized optical modes separately from throughput, pointing and detector calibration. | Inject omitted effects one at a time. Check that a shape correction cannot silently replace sky, motion, gain or companion flux. |
| Empirical | Start from `EmpiricalNeuralPSF` on native pixels with shared and detector-dependent features, subpixel phase, time, position and local context. Compare an independent learned response to calibration stamps with optional spectrum and telemetry channels. | Train without an optical template or required source catalogue. Test missing metadata and new cameras. A normalized ePSF alone cannot model the nonlinear interaction of simultaneous sources. Test a separate learned scene-to-pixel response where needed. |

Vary calibration weights, recentring, outlier treatment, field basis and support independently before attributing a gain to a network. Match the archived Piff PixelGrid arm, then tune Piff and PSFEx on the same development budget. Use common stars and the same fitter to isolate shape errors. Run each package's own detection and fitting as a separate end-to-end result. Include oracle PSFs on simulation and mismatched PSFs on both synthetic and real injections.

Train across detectors, bands and visits, allowing persistent detector modes, focal-plane-wide exposure terms and local residuals. Compare training from scratch, a frozen shared model, and adaptation on equal-sized guide sets. Plot learning curves versus independent fields, visits and calibrated stars. Use Gaia DR4 spectra via TorchGaiaXP when available, with missing-spectrum, colour-only and shuffled-spectrum controls on the same stars. Include an ablation with all spectral inputs removed. Test passband integration and the [SPHEREx spatially varying response](stage_s2_union/spherex_joint_operator.py). Broadband training by itself cannot identify an arbitrary monochromatic kernel.

### 4. Scale after the reference fit passes

1. Compare sparse support pairs, the empirical rectangular pixel integral, untiled FFT and [tiled FFT](test1_f6/candidate_b_freeform.py) using the same incident scene. The current tile selector uses a centre and halo. Bound contributions using intrinsic extent, motion, distortion and PSF support. Send noncompact wings through a separate component with a measured truncation error. Assign each output pixel exactly once in both directions. Check bright off-tile sources and extended emission crossing seams.
2. On CANFAR use `/scratch` for decompression, batches and restartable work. Stream native detector blocks, reduce shared gradients or sufficient statistics once per iteration and checkpoint before moving to a new group. Test interruption, resumption and deterministic sample identity. Preserve compact per-CCD scores, provenance, timing samples and failure reasons in durable storage. Keep large data and weights outside Git.
3. Repeat the pilot as regression. Then use held development nights, all active CCDs and all available bands. Count missing detectors and failed fits in coverage. Show per-chip, focal-plane and sky-coordinate residual maps. Add matched overlapping HST, CFHT/MegaCam and DECam fields next. Propagate the same sky to each epoch, including proper motion, variability, colour gradients and uncertain inter-instrument calibration. Run leave-one-instrument-out predictions before allowing target adaptation.
4. Record CPU and available GPU cold start, calibration, rendering, fitting, scoring, I/O, peak memory, sources/s and pixels/s at stamp, detector and mosaic sizes. Log candidate pairs retained and accuracy at each size. Benchmark training cost and inference cost separately. Select the faster path only inside its measured domain.

### 5. Confirm science performance independently

Each row is a planned comparison. A package needs a reproducible, applicable run to count as covered. Use the existing harness matrix to distinguish PSF builders, propagators, extraction packages and downstream analyses. Mark missing dependencies, failed fits and unsupported tasks explicitly.

| Regime | Main controls or packages | Evidence required |
|---|---|---|
| Dense stellar fields, native ePSFs, wings | DAOPHOT/ALLFRAME, DoPHOT, DOLPHOT, crowdsource, Anderson-style ePSF, Photutils, Piff, PSFEx | Paired injected and blank images, forced and blind tracks, flux and position bias, variability recovery, completeness at matched false detections, uncertainty coverage by separation and contrast. |
| Full mosaics, galaxies, weak lensing, SBF | Piff, PSFEx, MCCD, WaveDiff, SourceXtractor++, AstroPhot, AutoProf, GalSim controls | Held pixels and wings, size and ellipticity residuals, spatial correlations, shear response, galaxy flux, radial profiles, SBF power and sky transfer. Score profile tools on their own outputs. |
| Space, AO, extreme AO and direct imaging | POPPY, HCIPy, P3, calibrated instrument models, pyKLIP where applicable | Off-axis and wide-field propagation, polychromatic encircled energy, Strehl, speckle residuals, companion throughput, contrast and astrometry at fixed false-alarm rate. |
| Trails and very low-photon video | TRIPPy, independent shutter integration, DanceCam-like bursts, shift-and-add and per-frame controls | Curved motion, time-dependent blur, missed frames, recovered light curves, localization, resolution, photon conservation and false peaks. Split whole bursts. |
| X-ray, UV counts, radio and polarization | [Lab count and visibility operators](test7_multi_instrument/multi_instrument_ops.py), [polarization](test7_multi_instrument/polarization_ops.py), calibrated mission and visibility references | Held count deviance, detection calibration, energy redistribution, off-axis response, complex visibility residuals, beam and polarization leakage. Preserve signed measurements where physical. |

### Promotion and rollback

- **Before the blind run**, freeze the primary metric, practical improvement and non-inferiority margins for each regime using its science budget. Record the search budget, rejection rules and minimum coverage. With too few independent nights or fields, report a pilot. Estimate paired intervals by resampling independent nights and fields with repeat stars kept together. Include tails and failure rates. Compare both on a common sample and with every attempted detection accounted for.
- **Promote** only when the paired interval clears the agreed improvement margin, guard metrics meet their tolerances and an independent field confirms the result. A gain on bright repeats cannot offset biased blends or shear. Keep faster implementations opt-in until accuracy and throughput are both documented. No universal performance claim follows from a single successful row.
- **Ship one reviewed change at a time.** A public change contains the minimal Torchsky primitive, compatibility path, tests for gradients, units and device parity, documentation and manifest updates. The harness consumes a newly installed build. The lab switches its adapter only after replay. Preserve old checkpoints and a versioned converter. On regression, revert the selection to the last validated implementation and retain the failed scorecard.
- **Keep private by default.** Leave the research scheduler, learned checkpoints, unrestricted training data, survey-specific loaders and unfinished experiments here. Export only explicitly reviewed, redistributable material. Recheck source identities and upstream changes at each handoff.

### How the first result determines the next change

| Observed failure | Next change |
|---|---|
| A known scene and fixed PSF disagree across renderers | Fix units, footprints, WCS projection, support or derivatives before training. |
| A known PSF fails on known positions | Check the background, noise, flux solve and unresolved population. |
| Forced recovery succeeds and blind recovery fails | Work on birth, removal, neighbour fitting and search calibration. |
| A true PSF succeeds and a fitted PSF fails at fixed topology | Compare PSF calibration weights and model families in step 3. |
| Photometry improves while residual shear, diffuse flux or false detections regress | Restrict the model to the validated regime and retain the prior default. |

**For the next review**, bring the split audit, a two-detector forward and derivative comparison, and a table of known-scene versus blind recovery on isolated and blended controls. That is enough to decide whether the next Torchsky change belongs in the response operator, the nuisance solve or catalogue discovery.
