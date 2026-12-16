# Learning and fitting astronomical point-spread functions with torchsky

Research and engineering plan · updated 12 December 2026

## Implementation priorities

1. **Identify where the science error enters.** For each regime, run the
   same fitter with the true response, an independently calibrated PSF and
   each candidate PSF. On real images, use withheld repeats and independent
   injections in place of unknown truth. Then let each package use its own
   extraction and selection. Report both the absolute science error and its
   paired change from the reference. If the true-PSF fit already fails,
   improve the scene, likelihood or search first.
2. **Close the measured gaps.** Score the frozen six-exposure MegaCam study
   on every active detector. Follow up with a calibration-selected comparison
   on a new night. Test the common galaxy fit with SourceXtractor++ and
   PSFEx, then transfer the selected models across DECaPS-East bands and
   seasons. Use the NIRCam masked-companion test for transfer to space.
   In parallel, use unresolved stellar populations to constrain sensitivity
   to missing wings, and rotate injected companions through observed AO
   cubes to measure astrometric, throughput and selection errors.
3. **Learn what transfers.** Fit a shared model across visits with separate
   instrument response, detector, time, bandpass and source-colour inputs.
   Compare physical, hybrid and data-only fits at equal calibration photon
   budgets. Hold out whole fields and instruments. Measure the gain from
   pretraining versus fitting afresh as the number of calibration stars
   decreases. Compare individual corrections with matched missing-effect
   simulations and test the residual model on unseen combinations.
   [Current comparisons and coverage](../torchsky-harness/docs/psf-benchmarks.md#benchmark-completion-criteria)

### Resolved-star experiments

The current F277W visit adaptation cut held-patch residual RMS by 9.6–10.8%
on three CANFAR exposures. The residuals still span 14–16 pipeline standard
errors. Treat this as progress in image prediction. Flux and astrometric
accuracy still need independent truth. [Visit-adaptation results](../torchsky-harness/docs/psf-benchmarks.md#adapt-the-epsf-using-separate-patches-on-the-target-exposure)

1. **Separate source error from PSF error.** Use the first two dithers to
   discover and fit a reference catalogue. Within a second visit, use dither
   A to refit that catalogue with fixed topology, first allowing fluxes and
   then both fluxes and positions to move. Compare a refit to A alone with
   a joint likelihood that retains the original dithers, whose unsaturated
   cores can constrain stars measured only in their wings at the new visit.
   Use the same calibrated PSF,
   pointing, gain, noise and masks for every prediction of dither B. Learn
   the exposure calibrations on patches disjoint from those scored in B.
   Compare the fitted scenes on B and measure residuals in calibrated pixel
   units as well as pipeline standard-error units. This identifies what
   a better scene buys before spending compute on a richer PSF.
   In the first matched runs, retaining the original unsaturated exposures
   prevented two large flux excursions and reduced standardized residual RMS
   by 36–41% on the two diagnostic dither pairs.
   [Dither-transfer measurements](../torchsky-harness/docs/psf-benchmarks.md#transfer-the-source-scene-to-a-separate-dither)
2. **Measure the quantities that drive science.** Add close-pair and faint
   companion injections on real backgrounds using an independently calibrated
   response. Score flux ratios, centroid bias, completeness, false detections,
   aperture flux, and interval coverage. Hold entire visits and stellar
   groups out. Use separate blank-sky measurements to test the likelihood
   and covariance. Preserve the pipeline-weighted endpoint alongside any
   alternative uncertainty model.
3. **Compare with specialist models on a second field.** Start with the M92
   F277W imaging from JWST program 1334. MAST observation `87622493` provides
   the NRCBLONG calibrated products `jw01334001001_02101_00001_nrcblong_cal.fits`
   and the matching `00002` and `00004` dithers used in the published
   DOLPHOT reduction. Reserve its anomalous third dither
   for a separately reported stress test. The nominal target lies between
   the two long-wave detectors in all three dithers. Use NRCBLONG for a
   same-detector transfer test and add WLM for the denser natural crowding
   regime. Run DOLPHOT on the same current
   calibrated exposures for catalogue recovery and PSF photometry. Keep the
   published reduction as a reproducibility reference. Use STPSF as an optical
   reference. Compare a spatial empirical ePSF, a physics-based PSF with a
   learned residual, and a data-only conditioned neural ePSF. Give paired
   methods the same calibration pixels, source policy and detector coverage.
   Use separate runs for supplied catalogues and blind discovery. Repeat in
   F356W to test how adding wavelengths changes the conclusions.
   [Verified M92 inputs](../torchsky-harness/campaigns/continuous_sky/protocol/in/psf_m92_f277w_inputs.json) · [JWST DOLPHOT artificial-star tests](https://arxiv.org/abs/2402.03504) · [MAST JWST resolved-star products](https://archive.stsci.edu/hlsp/jwststars) · [STPSF JWST instrument models](https://stpsf.readthedocs.io/en/latest/jwst.html)

   The first matched M92 runs on CANFAR used DOLPHOT 3.1 and a torchsky
   stationary spline. Raising the torchsky limit from five to twelve
   sources per patch increased half-pixel matches from 36 to 53. One
   patch acquired two extreme flux fits and dominated the reserved dither
   error. The training-pixel replay showed that the 174.5 Jy component
   was inferred from less than four parts per billion of its modeled
   light. The wide-wing DOLPHOT library removed the catastrophic fit on
   replay. An optional shared-scene PSF ensemble then lowered reserved
   RMS by 0.56% and recovered one fewer star among 12 with 3.5-pixel core
   masks. Keep the wide single response as the benchmark baseline. Use
   independently calibrated wing alternatives and stars outside the
   search stamp for the next scene fit. Follow with forced and blind
   injections on real backgrounds using STPSF and an empirical response.
   [M92 results and replay instructions](../torchsky-harness/docs/psf-benchmarks.md#compare-m92-f277w-with-dolphot)

   Adding outside neighbors with the wide PSF reduced reserved M92 RMS
   from 20.04 to 6.47 with fixed halo sources and 9.18 in the joint halo
   fit. Both improved all 12 patches. The two halo fits have different
   population budgets. Match those budgets and evaluate known injected
   fluxes and centroids before selecting the scene fit for calibration.
   [M92 halo comparison](../torchsky-harness/docs/psf-benchmarks.md#fit-outside-neighbors-on-the-same-m92-score-pixels)

   The first real-background injection run uses published STScI F277W
   optics and matched blind and forced DOLPHOT and torchsky fits on CANFAR.
   Joint halo recovered five of nine common unconfounded companions,
   compared with two for core-only and three for DOLPHOT. Fixed halo also
   recovered five and produced more unmatched changes from the controls.
   Keep joint halo as the blind baseline. Freeze its source budget and
   calibrate an operating point on independent scenes before testing a
   spatially varying learned residual.
   [Real-background injections](../torchsky-harness/docs/psf-benchmarks.md#inject-masked-blends-into-the-real-m92-backgrounds)

   The first field-transfer fit learns a positive, aperture-preserving
   F277W correction from two or five exposures of the LMC. The shared
   five-exposure correction slightly improves the standardized score
   on M92. The absolute pixel RMS increases slightly in the same run.
   On the 24 paired injections the unchanged wide library retained
   the lowest overall median absolute flux error. The five-exposure
   constrained spatial fit improved that statistic on the six masked-
   primary companions. Keep the wide library as the default. Use a new
   field to compare masked and unmasked recovery with a correction
   conditioned on independent visit calibration. The published optical control
   uses a representative A5 field point and wavefront. Add a detector-
   and observation-matched optical prediction when assessing the
   optical model itself.
   [Native PSF field transfer](../torchsky-harness/docs/psf-benchmarks.md#transfer-a-learned-native-psf-correction-from-lmc-to-m92)
4. **Scale the winning paths.** On CANFAR, compare training across many visits
   with separate fits at the same calibration-photon and compute budgets.
   Reserve a new instrument for transfer. Use the same native response
   contract for shear, AO telemetry, coronagraphs, trails, and low-photon
   video, with the separate acceptance metrics below. Increase scale after
   measuring numerical error, memory, and evaluation throughput.

## The first result worth building

Given a set of native exposures of a crowded field and the instrument calibration, infer the effective PSF (ePSF) jointly with the scene. A field with no isolated star and no input catalogue is a required pilot case. Predict withheld pixels at new subpixel phases and visits, and measure the flux ratio and separation of a blended pair. Return the predicted electrons or calibrated units, the fraction of light inside a requested aperture, and the uncertainty in both. Use independently identified stars for an absolute check wherever they exist. Carry the same test into short-exposure video where a faint star can contribute less than one detected source electron per frame.

Start with **JWST/NIRCam dithered stellar fields**. Develop the **seeing-limited wide-field branch** against CFHT/MegaCam or DECam during the same pilot. NIRCam tests diffraction, detector sampling and subpixel phase. The ground data test atmospheric chromaticity, PSF variation across many detectors and extended wings. The first archive-learning question is whether experience on other visits reduces the number of stars needed in a new visit at a fixed scientific error. That question has a measurable answer even if each instrument needs its own response model.

The first scientific question is which response properties the repeated pixels determine by themselves. Fit the same exposures with and without independent calibration. Ask whether the change in PSF between visits, the absolute fraction of a star's light in an aperture, and the flux ratio of a close pair are each recoverable. These three answers can differ on the same data.

## Where the current code gets us

Inspection used the torchsky working tree at base `30558b30` and the harness at base `11839f1`. These are the relevant starting points.

- **Native transport.** `NativeSpectralPixelResponse` already expresses a source- and wavelength-dependent response integrated over a detector footprint. `NativeQuadratureResponseOp` applies it to point-source flux or extended radiance with explicit measures, masks, an adjoint and optional sparse interactions. Implement the imaging response here first. The existing Gaussian pixel integral and `profile_native_star` are independent references for phase, flux, missed light and conditional Gaussian fitting. [Continuous response](src/torchsky/map/operators/continuous_response.py) · [Native star fitting](src/torchsky/map/operators/epsf.py)
- **Existing competitors.** Torchsky already has source-conditioned kernel mixtures, residual kernels, a chromatic field and a multiscale wing operator. The documented output-weighted low-rank path preserves a uniform interior sky but can change a point source's total flux. Use the source-conditioned path for precision photometry. Compare the wing approximation with dense transport on narrow spikes and ghosts as well as smooth halos. [PSF conventions](docs/models/psf-conventions.md) · [Learned kernels](src/torchsky/map/operators/learned_kernel.py) · [Chromatic field](src/torchsky/map/field/chromatic.py)
- **Chromatic exposure fitting.** The pivot baseline uses the same shape at every wavelength node. The experimental `chromatic` mode evaluates a kernel at each wavelength node in normal fitting and prediction. The `chromatic_spatial` mode also learns normalized corner kernels and weights them at each source position using the native WCS. These are representational capabilities whose in-band resolution and detector accuracy must be measured. [Exposure response](src/torchsky/map/exposure_fit/_response.py) · [Model and readout](docs/models/exposure_fit.md)
- **Detector statistics.** The core already distinguishes photon routing, charge mixing, gain and read noise. It includes a covariance action for a fixed linear detector and a Poisson–Gaussian likelihood under its stated assumptions. Its linear moments leave charge history and brighter-fatter open. An existing gated neural image residual can serve as an ablation. A physical charge-redistribution model needs separate calibration against flats and spots. [Detector moments](src/torchsky/map/operators/detector_response.py) · [Observation likelihoods](src/torchsky/map/operators/noise.py)
- **Real evidence to reuse.** In a November harness audit, a joint sky fit gave WFC3/IR F160W encircled energy of 0.896 at 0.13 arcsec against a handbook value of 0.494. This was one historical fit. It illustrates how predictive images can coexist with a badly biased absolute PSF. The harness also contains a detector-dependent NIRCam pupil prototype, LMC visit splits and later cross-instrument prediction machinery. Use those as controls and check pupil orientation independently. [Geometry audit](../torchsky-harness/campaigns/continuous_sky/docs/psf-geometry-audit.md) · [Pupil prototype](../torchsky-harness/campaigns/continuous_sky/scripts/pupil_psf.py) · [Cross-instrument protocol](../torchsky-harness/campaigns/continuous_sky/onesky_v3/README.md)

## What to predict

For incoherent direct imaging, define the single-photon response of pixel $p$ in exposure $e$ as $R_{ep}(u,\lambda,t)$, the probability that a photon entering the chosen collecting area from direction $u$ produces a primary detection there. In the single-electron regime the expected source-plus-sky photoelectrons are

$$
\mu^{\rm photo}_{ep}
= A_0\int_{t_0}^{t_1}dt\int d\lambda\int d\Omega\,
  L_\gamma(u,\lambda,t)\,R_{ep}(u,\lambda,t).
$$

Here $L_\gamma$ is incident photon radiance per unit time, area, solid angle and wavelength. $A_0$ is the reference collecting area. A point source contributes its spectral photon flux times a delta in solid angle. For incident energy flux density per wavelength, convert to photon flux density with $\lambda/(hc)$ in consistent units. For densities per frequency or energy include the change of spectral measure. One exposure can be queried with a line spectrum, a stellar spectrum or a galaxy whose spectrum varies across its image.

An imaging implementation can form $R_{ep}$ by integrating an optical intensity density over the detector pixel with spatially and spectrally varying sensitivity. Assign telescope losses, atmosphere, filter transmission, QE, intrapixel response, pixel area and shutter live time exactly once. If a supplied system curve already includes QE, carry that provenance. A flat constrains relative response under its illumination spectrum and geometry. Inferring monochromatic QE from it requires additional information. Record whether the input is raw reads, a slope, flat-corrected counts or calibrated surface brightness, together with all applied corrections and their effect on noise. [NIRCam flat calibration](https://jwst-docs.stsci.edu/jwst-near-infrared-camera/nircam-performance/nircam-flat-fields) · [STPSF detector conventions](https://stpsf.readthedocs.io/en/stable/jwst_detector_effects.html)

Expose three useful queries. **Monochromatic optical PSF** gives angular intensity density under a declared normalization. **Effective PSF** gives the already pixel-integrated response versus source position and subpixel phase, with an explicit spectral energy distribution (SED) or wavelength. **Exposure prediction** gives native data and a likelihood given the entire scene, background, detector state and product level. Report absolute throughput or its reference, retained aperture energy and lost or unmeasured wings. Cropping a bright star, masking its core or hitting a detector edge must preserve those losses. Returning a normalized shape for display should be an explicit query. [Anderson & King on effective PSFs](https://arxiv.org/abs/astro-ph/0006325)

For example, in the linear, time-stationary case with a spatially uniform passband, let $q(\lambda)$ be a point source's photon spectrum, $T(\lambda)$ the total detection efficiency and $h_p(u,\lambda)$ the fraction of detected light in pixel $p$. The broadband shape is $\int q T h_p\,d\lambda / \int q T\,d\lambda$ and the unnormalized numerator times collecting area and duration gives expected counts. A galaxy with a red bulge and a blue disk requires applying the response to each component's spectrum before the band integral. When QE varies across the footprint, use the full pixel response in the first equation.

### Response models to compare

1. **Empirical effective PSF.** Fit an oversampled detector-frame response directly from dithered stars. Use a continuous offset interpolant and smooth field dependence with per-detector and per-visit perturbations. Fit native pixels at their measured phases. A library ePSF already contains pixel integration. Estimate the outer curve of growth from larger apertures, bright stars and separate sky controls. This is the first science-capable implementation and the fallback when the pupil is unknown. [Empirical NIRCam PSFs](https://arxiv.org/abs/2209.06547) · [Wide-angle PSF measurement](https://doi.org/10.3847/1538-4357/ac32c6)
2. **Physical instrument model.** Start from a measured pupil and an optical path difference $W$ in metres. Its field is $A\exp(2\pi i W/\lambda)$. Propagate to the required plane, square the modulus, then integrate incoherent sources, wavelengths and exposure times. Allow field-dependent and dispersive optics where calibrated. Use measured OPDs, segment modes, focus, guiding and jitter where available. For ground data include differential chromatic refraction along the parallactic direction, wavelength-dependent seeing, ellipticity and exposure averaging. Add Fresnel planes, polarization or explicit time-dependent phase screens where the optical train or accuracy budget requires them. A local long-exposure transfer-function model is a testable speed approximation. [STPSF OPDs](https://stpsf.readthedocs.io/en/latest/available_opds.html) · [Differentiable optical calibration with dLux](https://arxiv.org/abs/2406.08703) · [Chromatic seeing and refraction](https://lsstdesc.org/chroma/)
3. **Physical model plus learned corrections.** Predict coefficients across detector position, wavelength, time and instrument state. Begin with splines or low-order fields. Compare those with a coordinate network and with an equally well-trained empirical model. Give each correction a physical location: OPD residual in the pupil, positive scattering wings in intensity, a constrained sensitivity correction at the pixel, or a conservative charge-transport term at the detector. Project wavefront residuals away from fitted physical modes on the illuminated pupil. Give unclassified residual structure a bounded empirical component with uncertainty. Promote a component when it improves held-out measurements and passes an independent test of the effect it represents. WaveDiff's in-focus wavefront result on simulations is a reason to test this formulation with independently measured OPDs. [WaveDiff wavefront recovery](https://doi.org/10.1051/0004-6361/202558730) · [Empirical autoencoder and spatial interpolation comparator](https://arxiv.org/abs/2602.15780)

4. **Directly learned observation operator.** Learn a continuous detector-frame single-photon response from repeated fields, with a persistent instrument component and a varying exposure component. Fit it once using native science pixels and nominal geometry, and again with independent calibration measurements and their uncertainties. Apply the same calibration choices to the empirical and hybrid fits wherever their required inputs allow. Preserve throughput, aperture losses and broad wings in both fits. The distinction from the empirical ePSF experiment is that a common extended scene with unknown morphology can supply the training signal. A trainable positive kernel already exists in the harness. Its SMACS reconstruction provides a concrete baseline and a check on how much light a flexible fit can assign to distant wings. [Existing learned NIRCam kernels](../torchsky-harness/campaigns/continuous_sky/onesky_v2/e2_learned/E2_LEARNED_REPORT.md)

### What repeated images can teach us without a catalogue

For noiseless, monochromatic images of a static scene on a common grid with shift-invariant kernels, the cross-convolution residual $y_1*h_2-y_2*h_1$ vanishes on valid support. Use it as a diagnostic in that limit. Any common convolution applied to both candidate kernels also preserves a zero residual. On different native grids, with masks, distinct bandpasses or spatially varying response, predict the same latent sky through each exposure's own operator. For a field with colour gradients even two perfectly measured broadband images can have different intrinsic morphologies. [Multichannel blind deconvolution and its recovery assumptions](https://arxiv.org/abs/2001.00613)

**A control with an exact answer.** In the discrete example below, a pair of adjacent sources is observed at two detector rolls. Both allocations of a common blur predict every pixel exactly. If an independently verified point source is available at the specified pixel phase, the models predict different central-pixel fractions for it. This control tests what an absolute calibration adds. It also distinguishes the assumption of point-like sources from the practical requirement to find an isolated star. Overlapping point sources may supply the former.

```python
import numpy as np
from scipy.signal import convolve2d

sky = np.array([[0, 3, 1, 0]], dtype=float)
a = np.array([1, 2, 1]) / 4
b = np.array([1, 6, 1]) / 8
common = np.outer(a, a)
for turns in (0, 1):
    psf = np.rot90(np.outer(a, b), turns)
    broad_psf = convolve2d(psf, common)
    np.testing.assert_array_equal(
        convolve2d(sky, broad_psf), convolve2d(convolve2d(sky, common), psf)
    )
    assert psf[1, 1] == 3 / 8 and broad_psf[2, 2] == 21 / 128
```

The paired-roll harness checks this ambiguity separately using its continuous ePSF, an off-grid blend and native detector pixels. Moving a blur shared by both axes from detector to sky gives identical pixels at 0° and 90°. Giving the two axes unequal blur weights makes the images disagree after the turn. The latter control establishes sensitivity to a detector-fixed asymmetry. [Native-pixel blur controls](../torchsky-harness/tests/test_psf_roll_fixture.py)

**Identify a science quantity.** For fixed Gaussian covariance and an unconstrained finite linear sky, profiling the sky measures the distance of the whitened data from the column space of the whitened forward matrix. A matrix that spans the entire measurement space gives zero residual for any data. For a local diagnostic, whiten the calibration derivatives and project out the tangent directions for the fitted sky, backgrounds, registration and other nuisance parameters. Perturb the weak directions, refit the nuisance parameters and measure how far a quantity such as aperture energy or binary flux ratio can move at comparable likelihood. Report the range from science pixels alone and the range after independent calibration. A local singular spectrum can miss distinct solutions; include the exact control above and multiple starting fits. For nonnegative fits at a boundary or photon-starved video, profile or sample the constrained, detector-appropriate likelihood. [Identifiability up to transformations](https://arxiv.org/abs/1501.06120)

### Flux dependence and history

Superpose the astronomical scene and incident background before the shared nonlinear detector. Model CCD brighter-fatter as accumulated charge changing the collection of subsequent electrons, with charge-conserving exchanges and explicit boundaries. Distinguish it from electronic nonlinearity, charge diffusion, interpixel capacitance, CTI, blooming and persistence. For infrared ramps include group timing, reset/history and read covariance when those reads are available. Bias, dark current, sky and post-read offsets enter at their respective stages. Select the effects by detector technology and data product. A calibrated slope can support an effective residual correction over its measured range. Raw ramps and illumination history carry information needed to identify a history law. [CCD brighter-fatter and flat-pair covariance](https://arxiv.org/abs/1402.0725) · [NIRCam detector performance](https://jwst-docs.stsci.edu/jwst-near-infrared-camera/nircam-instrumentation/nircam-detector-overview/nircam-detector-performance)

For the conditional mean mapping $M(s)$, the finite response to a source of flux $f$ is $M(s+f\delta_u)-M(s)$. Its infinitesimal counterpart is $J_M(s)\delta_u$. Both depend on the surrounding scene and detector state. A nearby bright neighbour can change the response to a faint source. Implement simulation or calibrated moments and likelihoods for the relevant stochastic process. In general $E[D(Q)]\ne D(E[Q])$ for nonlinear readout $D$ and random charge $Q$. Test the low-flux limit, two-source cross terms, charge conservation where applicable, saturation handling, spot width versus fluence and flat covariance versus illumination. Report which observations constrain each parameter.

## How fitting would work

1. **Anchor a physical scale.** Use instrument calibration from other fields, measured curves of growth, flux standards or independent wavefront information. When reference stars are available in the science field, propagate their astrometry to the exposure epoch, fit neighbours and retain spectra or photometric SED likelihoods. Deep and short exposures link faint cores, unsaturated bright cores and large-radius wings. Keep variable stars, unresolved binaries, blends, contaminants and selection effects in the data model or in audited exclusions. Gaia BP/RP constrains the optical interval it covers. Use CALSPEC or independent instrument-appropriate spectra beyond that support and propagate SED uncertainty. [Gaia BP/RP calibration](https://doi.org/10.1051/0004-6361/202243680) · [CALSPEC](https://www.stsci.edu/hst/instrumentation/reference-data-for-calibration-and-tools/astronomical-catalogs/calspec)
2. **Fit native exposures jointly.** Start with a fixed reference response. Solve for a common sky position and flux or SED per star, per-exposure WCS corrections, and background terms in the delivered units. Share positions across bands subject to motion and chromatic astrometry. Use variable projection for genuinely linear coefficients under a fixed Gaussian covariance. Use a suitable count, read-level or calibrated-product likelihood elsewhere. Solve overlapping sources together. Alternate with instrument parameters, then refine the joint solution and re-evaluate it on held-out visits. Introduce unrestricted morphology only after the point-source test passes.
3. **Measure identifiability.** Fix global pupil piston, anchor centroid versus pointing, and fix a flux-scale reference for throughput versus source flux. Dithers constrain sampling and intrapixel response, while an independent optical PSF or spot scan helps separate pixel response from optical blur. Constrain defocus and wavefront ambiguities with phase diversity or independent telemetry. Fit wings and sky jointly on wide fields. Fit charge parameters to flat pairs at several illumination levels and to stars at several fluxes. Inspect singular modes of the *noise-weighted response Jacobian after profiling source and background parameters*, repeat fits from distinct starts, and perturb weak modes. Report constrained combinations and upper limits. [Existing calibration diagnostics](src/torchsky/map/operators/calibration.py)
4. **Quantify uncertainty where it matters.** Propagate shared calibration uncertainty into flux, separation, shear or planet contrast using profiled curvature with nuisance cross terms, visit-level refits or samples of the calibrated response. Check difficult degeneracies against small explicit fits. Score predictive pixel intervals on real holdouts and science-parameter coverage on independent truth or injections. Keep residual noise, interpolation uncertainty and uncertainty in persistent calibration distinguishable. In a sparse field, return an archive estimate with its wider uncertainty and mark wavelengths or states outside calibrated support.

**A concrete chromatic degeneracy.** Suppose the central-pixel fractions at two wavelengths are 0.8 and 0.4. An alternative model assigns 0.6 at both. Every star with equal photon weights at the two wavelengths gives a central fraction of 0.6 under either model. A star with weights 0.2 and 0.8 gives 0.48 versus 0.60. More copies of the first star cannot resolve the discrepancy. Before adding spectral degrees of freedom, inspect the rank and conditioning of the calibrators' SED × transmission weights together with the spatial response derivatives. Hold out spectrally distinct stars, lines or narrow bands. Publish the supported resolution in wavelength and distinguish interpolation from extrapolation.

### Fit the scene before interpreting the residual sky

**Default estimator.** Use deterministic likelihood optimization for the
physical, hybrid and empirical models. Train a network to predict an initial
response or to share a response across fields. Refine it by profiling the
linear part of the native measurement model. Compare the time and accuracy
of the initial prediction, refinement and independent reference pipelines.

**Exploit the frames of the problem.** A star, galaxy, nebula or population
of unresolved sources follows the sky under dithers and rotations. Model its
spectrum, motion and permitted time variability. Airglow can share modes
across a focal plane within one exposure, with each filter, chip and pixel
seeing a different throughput. Build templates for scattered light from
bright objects even beyond the fitted tile. A fringe pattern, amplifier
offset or read history follows the detector. Fit amplitudes over the time
span supported by calibration data. Share fast changes between simultaneous
CCDs only when justified. Use repeated pointings to separate sky-fixed from
detector-fixed structure, and different fields to test persistent modes.
Pure repeats at one orientation can still leave these inseparable.

Include known contributions once at the correct stage of the forward model.
Subtract known additive terms only in the appropriate linear units and
preserve their shot noise. Carry uncertain calibrations as response columns
or nonlinear parameters. Record corrections already applied upstream.
Do not subtract extended astronomical emission as instrumental sky. A
uniform diffuse level and a free background offset need an external anchor
or a reported null mode. Independent large apertures and short exposures
help distinguish a wide PSF halo from diffuse light.

**Exact linear step, implemented.** For disjoint patches with fixed weights,
whiten the calibrated pixels $y_i$, local source columns $A_i$ and shared
background columns $B_i$ with the same square root of inverse variance.
Include every overlapping source in the local model. With $Q_i$ the thin QR
basis of $A_i$, define $R_i v=v-Q_i(Q_i^T v)$. Then

$$
\hat b=\arg\min_b\sum_i\|R_i y_i-(R_i B_i)b\|^2,\qquad
\hat f_i=\arg\min_f\|y_i-B_i\hat b-A_i f\|^2 .
$$

The background is measured on residuals. Projecting its templates as well
as the data accounts for the part that a provisional source fit absorbed.
This equals a simultaneous weighted least-squares fit and retains the
cross-source covariance induced by the shared sky. The current
[`profile_scene_background`](src/torchsky/map/operators/stellar_photometry.py)
uses diagonal weights, local QR and a stacked shared solve. Use separate
validation fluxes per epoch even when sharing calibration. Do not force
repeatability through shared test fluxes.

**Scaling and nonlinear work still to do.** Reduce projected blocks by QR
per tile, detector and visit, merging the small factors with their right
hand sides. For stars spanning tiles or many modes, keep the coupling
through sparse boundary columns or matrix-free products. Count each pixel
once. Check against the full solve on small overlapping scenes and
measure convergence as the halo support and simulation resolution grow.
Refit linear nuisance terms as PSF and positions move. For count, ramp,
correlated-noise or nonlinear response models evaluate the correct objective
at each step. A weighted linearized update alone does not solve those models.

| Regime | Separation to exploit | What must survive in validation |
| --- | --- | --- |
| Crowded mosaics, multiband and time series | Shared sky positions with proper motion, per-band fluxes, exposure illumination and detector modes. Search coherent residuals for neighbours before broadening the PSF. | Independent flux and position repeats, recovery at fixed false detections, variability and colours by CCD and crowding |
| Galaxy fields, weak lensing, long wings and surface brightness fluctuations | Fit extended sources and scattered light over wide areas. Preserve stellar fluctuation power and propagate PSF colour gradients. | Shear response, halo growth, low surface brightness profiles and fluctuation amplitude |
| Undersampled space imaging | Dither phase and roll versus pixel response, persistence and ramp history | Pixel phase errors, growth, astrometric bias and withheld reads |
| AO, extreme AO and exoplanets | Separate telemetry and pupil speckles from a sky companion under rotation and spectral diversity. Forward model subtraction. | Off-axis profile error, companion throughput, spectra and contrast at fixed false alarms |
| Moving objects and trails | Use stationary field sources plus a time-integrated track with shutter timing | Recovered motion, flux and endpoints without erasing the trail |
| DanceCam and photon-starved video | Share the scene over time. Allow frame-dependent response and background in a count and detector likelihood. | Burst reconstruction, recovered flux and false sources below one source electron per frame |
| X-ray and event data | Separate exposure-modulated sky from detector events in position, energy and time. Fit event intensities including the integral term. | Held event likelihood, localization, spectral flux and spurious detections |
| Radio interferometry | Fit complex visibilities with beam and gain terms and the measured sampling operator. Anchor unconstrained gain and sky modes. | Held baselines, dynamic range, astrometric and flux scale |

**First decision from the [DECaPS-East replay and controlled blends](../torchsky-harness/benchmarks/scorecards/20261211_decam_r_repeat/sky/README.md).**
Keep the mesh as a control. Neither a free local plane nor the additive
visit-plus-CCD correction improved the real two-visit mesh result. In
simulation a missed neighbour inflated an 8% wing to 17%. Jointly test
unknown source counts, wide wings, diffuse emission and detector residuals
on fresh dithered fields. Require independent flux recovery alongside pixel
prediction before adopting any sky model.

### How much does separating background from a PSF cost?

Specify what is incident sky and what is already in detector coordinates.
For incoherent imaging, write the expected incident photoelectron signal as

$$
m_{ep}=\int dt\,d\lambda\,d\Omega\;
H_{ep}(u,\lambda,t)\,[s(u,\lambda,t)+b(u,\lambda,t)] + k_{ep}.
$$

Here $H$ includes throughput, PSF and pixel integration. Use the spectrum
and angular distribution of each component. The term $k$ represents
additional charge delivered at that stage. Use a separate response for
stray light that takes a different optical path. Post-read electronics enter
later. With linear $H$, rendering the terms separately is exact.
An already observed background map needs its own transfer function when
reused between visits. Blurring an observed map a second time can also
bias the result. A flat sky is invariant only when the response integrates
to the same value over incident direction at each pixel. Unit flux from
each point source does not guarantee that property.

Quantify the error in the science estimator. Suppose a missing image
component $d$ remains after subtracting a proposed model. For whitened
source column $p$ and nuisance projector $R$ (other stars and fitted sky),
the conditional flux bias and variance in the fixed Gaussian problem are

$$
\Delta f=\frac{(Rp)^T d}{\|Rp\|^2},\qquad
\mathrm{Var}(\hat f)=\frac{1}{\|Rp\|^2}.
$$

For example, normalize a finite unit-sum PSF after adding $c$ of its flux
to each of $N$ pixels. The contaminated profile $p'=(p+c)/(1+Nc)$ gives
the exact identity $fp+b=f(1+Nc)p'+b-fc$. A free sky and flux produce
zero residual with the wrong flux. Check the PSF pedestal with independent
growth curves and compare calibration stars across backgrounds and
brightness. A single fitted zeropoint can hide a common multiplicative error.

The residual aligned with a star drives bias. Extra sky modes can reduce
the bias while destroying information about the star. For a nonlinear
detector use the full mean response $M$ including illumination history.
An isolated-source template misses
$M(s+b)-M(s)-M(b)+M(0)$ even if the sky-only exposure is known exactly.
Measure this mixed term against flux, position, growth and ellipticity.
For coronagraphic coherent fields, add complex amplitudes before forming
intensity where coherence requires it.

**Structured backgrounds.** [Patrón and Regier](https://arxiv.org/html/2612.12707v1)
learn diffuse structure with a fixed foreground simulator. Test how the
stellar population, undetected companions and diffuse structure constrain
each other. In the [controlled harness study](../torchsky-harness/benchmarks/scorecards/20261212_psf_structured_sky/README.md),
compare direct image modes and modes learned by subtracting an independent
foreground-plus-noise covariance. This moment calculation requires
independence and a representative simulator. The first synthetic test
favoured learning modes from training residuals after two bright-peak
subtractions. Faint flux RMS was 14.60%, compared with 32.69% after
foreground covariance subtraction and 12.19% with a known diffuse
pattern rendered through each PSF. The experiment assumed two training
stars and fixed dither geometry. Test correlated star formation
and extinction, miscalibrated halo light and saturation separately.
For transfer, learn sky-coordinate modes from disjoint fields and render
them through each trial response. Validate injections made before the fit
including near detected stars. Include withheld pixel error, diffuse-map
cross-power and spurious source rates on filaments. Keep the paper's
fixed-map injection task as a separate comparison.

**Signal discovery.** Fit the same nuisance model with and without each
source and compute $q_0=2(\ell_{\hat f\geq0}-\ell_{f=0})$ at the
respective maxima. Share nuisance constraints with independent control
measurements by adding their log likelihoods. For raw photon counts use
the Poisson term $\sum_p (n_p\log m_p-m_p)$ when appropriate. Include
read noise or event exposure where required. A background-subtracted count
is no longer Poisson. For Gaussian native stamps, the current search
profiles shared rendered templates, per-exposure offsets and source
fluxes. Set thresholds using the maximum over the actual search in null
patches. Repeat all adaptive fitting in these tests. A source at the
positivity boundary and a location undefined under the null invalidate a
generic chi-square conversion to catalogue significance.
[Profile likelihood](https://arxiv.org/abs/1007.1727) ·
[Search trials](https://arxiv.org/abs/1005.1891) ·
[Astronomical component tests](https://arxiv.org/abs/astro-ph/0201547)

**Implementation check.** [Torchsky's residual learner](src/torchsky/map/operators/background.py)
fits shared native modes from a stream of calibration patch stacks. It can
remove bright peaks without supplied positions, or accept residuals from a
separate scene fit. On fresh simulations with a varying number of training
stars the adaptive cutoff improved faint flux recovery. On real bright
DECam stars, fitting six extra modes learned from star-centred residuals
worsened repeat photometry. Keep the mesh as the measured baseline for
that sample. To distinguish diffuse sky from calibration error, compare
sky-coordinate patches against star-centred patches on separate dithered
fields. Include independent extended-source injections and a negative
control with only PSF errors.
[Results and scope](../torchsky-harness/benchmarks/scorecards/20261212_psf_residual_learning/README.md)

**Scheduled sky updates.** [The iterative fit](src/torchsky/map/operators/stellar_photometry.py)
can hold sky fixed while revising neighbouring fluxes. At scheduled
steps it estimates the sky correction after subtracting the provisional
scene. Stream those star-subtracted pixels into a new basis fit on
independent calibration patches. On two real visits, waiting three
steps helped relative to updating every step for the initial six modes.
It did not establish a gain over the original mesh in repeat RMS.
The [injection and repeat study](../torchsky-harness/benchmarks/scorecards/20261212_psf_sky_cadence/README.md)
found much less transfer of light from injected companions into target
fluxes with adaptive subtraction, yet worse tails in the unmodified
repeat errors. Next test continuously positioned neighbours jointly
supported by independent visits. Let their fluxes vary, hold the target
fluxes independent and calibrate candidate admission on the entire search.
Use disjoint fields to decide between a fixed schedule and one based
on measured changes to the fitted stellar light.

### Separating detected stars from unresolved light

The [joint search and flux fit](src/torchsky/catalogs/crowded.py)
accepts a fixed covariance
$C=N+H\mathrm{diag}(V)H^T+FF^T$. Here $V$ describes independent
sky-cell fluctuations below the detection limit. $H$ renders each cell
through every visit and $F$ carries calibrated residual correlations.
The mean diffuse field enters the forward model separately. Estimate the
mean, second moment and any detector covariance on disjoint data. If
empirical stacks contain the same photon noise and unresolved population,
use a convex combination of full covariance models to avoid double counting.
Profile the common fluxes and all deterministic sky components in this
metric. Changing the covariance also changes the normalization of the
likelihood. A smaller weighted residual alone cannot justify a new model.

In the [first paired tests](../torchsky-harness/benchmarks/scorecards/20261212_psf_unresolved/README.md)
a common population improved simulated source discovery and the physical
plus empirical model helped isolated galaxies on structured backgrounds.
On the real DECam field a variance estimated from star-centered residuals
increased repeat scatter. Use the mesh control until a predictor trained
off the evaluation stars improves both repeats and injection recovery.

For a multi-instrument model, train the PSF and the covariance predictors
against different evidence. Constrain the PSF's total light, centroid and
radial profile with calibration stars and injected sources. Constrain
shared sky fluctuations by cross-visit residuals and independently measured
detector noise. Hold out instruments and sky regions. Compare a physical
response, an empirical predictor and their combination at fixed discovery
completeness and false alarm rate. Only use specialist predictions as
training targets in regimes where the specialist passed these checks.
Validate the combined predictor on the scenes it discovers itself.

### Fitting an ePSF without isolated stars

**Use overlapping sky patches as the unit of calibration.** Model each patch as a set of point components with continuous positions plus an extended sky component. Render every contributor, including neighbouring sources outside the patch, through the trial spatially varying ePSF at its own subpixel phase and colour. Add the local sky and detector terms at their appropriate stages. Use patch halos for rendering and count each native pixel once in the likelihood. Detected objects can initialize this fit. The full pixel likelihood also admits a sparse point-source intensity grid as an initialization in a field with no input detections. Joint PSF/photometry estimation in blends and convolutional sparse estimation in crowded fields provide two independent comparators. [Magain et al.](https://arxiv.org/abs/astro-ph/0609600) · [Crowded-field convolutional dictionary learning](https://arxiv.org/abs/2101.01268)

1. **Find candidate point sources when useful.** Project the instrument-library ePSF into each native exposure and combine noise-weighted detection evidence in sky coordinates across fit exposures. Seed local maxima, including peaks that are individually insignificant in every exposure. An epoch-corrected external catalogue is optional. Fit each candidate with its neighbours, compare single-star, pair and extended-source fits, and check repeatability on disjoint measurements. Use the resulting evidence to weight its contribution to point-source calibration. Mask invalid pixels and model saturation or variability explicitly. Retain candidates across flux, colour, detector position and pixel phase. Candidates with little predicted neighbour light in the fitted core supply an isolated-star control. Distance to the nearest detection alone is a poor proxy for contamination.
2. **Update the scene and ePSF from the same native data.** At fixed ePSF, fit blend fluxes, positions, backgrounds and extended light jointly across visits. Search residuals coherently across exposures for missed companions, propose splits or merges, and refine source locations off any initialization grid. Then update the shared detector-frame ePSF coefficients using the predicted sum of all components on every retained pixel. Share source positions in sky coordinates and allow the ePSF to follow detector coordinates, wavelength and visit state. Refit the scene for each proposed PSF change or carry its uncertainty into the update. Held-out prediction controls the number of source and PSF degrees of freedom. Reuse the fixed-template group solver and its rank diagnostics as a baseline for the first step. Discovery and response updates are additional work. [Grouped native photometry](src/torchsky/catalogs/photometry.py) · [Parametric deblending](src/torchsky/catalogs/deblending.py)
3. **Let the data determine which PSF modes can move.** A close binary aligned the same way on the sky can mimic an elongated PSF in one image. Different telescope rolls rotate that binary relative to a detector-fixed aberration. Different blends elsewhere in the field constrain the same local PSF without sharing the binary's separation. Dithers improve subpixel sampling. A common blur shared by all exposures can still trade against unknown source morphology, and a uniform sky convolved by any unit-sum stationary kernel gives the same interior pixels. After fitting source, background and registration parameters, examine the remaining information on PSF width, centroid, wings and field variation. Update supported combinations. For the rest, carry forward the calibration uncertainty and mark what the new field actually measured. A galaxy-only or nearly blank field can use the calibrated response and still constrain relative changes where the data permit.
4. **Make isolation a controlled experiment.** On the same exposures compare an isolated-star ePSF, a joint field fit seeded by an external catalogue, a joint fit using only the pixels, and the fixed archive ePSF. Cross density, binary fraction, phase coverage and number of visits. Include a field with zero stars passing the isolation selection and a uniform-sky negative control. Freeze all choices before testing on disjoint visits and buffered sky regions. Score held-out pixels, encircled energy against an independent stellar reference, flux ratio and separation of independently injected blends, and uncertainty coverage. A fit that can only recover relative blur should report that result.

For unknown-count validation, freeze each PSF on independent calibration fields and allow the source list to be empty. Generate candidate catalogues on three native dithers, select among them on a fourth, and predict a fifth without refitting. Set the penalty for adding sources on development fields. Measure false detections in blank fields and apparent companions to asymmetric single stars separately, alongside missed secondaries, flux errors and centroid errors across separation and contrast. Report errors conditional on detection together with their matched-source counts.

## Learning from an archive

Separate persistent telescope, detector and filter parameters from epoch/maintenance state and fast exposure conditions. For a new instrument, supply its coordinate frames, pixel geometry, measurement family, bandpass, product level, available calibrations and missing-data indicators. Compare three fits on identical inputs: a fresh per-visit fit, a model learned across the instrument's history, and one pretrained across instruments with instrument-specific parameters. This isolates the value of cross-instrument transfer from the much easier gain due to having seen the same detector before.

Infer exposure state from disjoint calibration patches and optimize predictive likelihood on reserved regions or visits. Where stars are identifiable, include a star-set encoder as a comparator. Compare direct optimization with an encoder of native pixel patches, masks, coordinates and optional telemetry, followed by likelihood refinement. Expose prediction using the archive alone, blended pixels alone, selected stars, or the entire calibration field. Plot performance versus independent visits, total photons, crowding and available reference-star count, including zero. Permit the independent specialist to win for a detector. Retain shared parameters only where they help a reserved instrument or reduce its calibration requirement.

Build versioned exposure manifests with observation IDs, parent visits, source/sky-region IDs, calibration versions, masks, units, selection, SED provenance and telemetry availability. Partition before extracting patches or fitting templates. Reserve visits for time transfer, whole fields for sky transfer and whole instruments for adaptation. In repeated fields, separately report known-star/new-visit and new-star/new-field results. Prevent aliases, overlapping crops and repeated reductions from crossing blind splits. Stream detector cutouts and occasional large wing tiles, stratified by detector, S/N, colour, phase, crowding, brightness, seeing and epoch. Keep science targets and blind injections out of pretraining and model selection. At evaluation, run the frozen procedure, including any adaptation it normally performs on new data. Publish a checkpoint with its calibration lineage, supported domains and per-instrument validation.

## Science acceptance tests

**Unresolved populations and extended wings.** Estimate fluctuation flux
from the covariance shared by native dithers after removal of the smooth
scene. Fit possible PSF wings on separate stars. Evaluate galaxy flux,
size, colour and fluctuation flux under changes to the mask, sky, source
population, scattering radius and pupil orientation. Vary the smooth model
and contaminant corrections independently. Compare against a known-PSF
control and the FAST-SBF method on the same annuli. Require injection
coverage and cross-visit repeatability before interpreting distances.
[FAST-SBF](https://arxiv.org/abs/2510.20373) ·
[SBF uncertainty study](https://arxiv.org/abs/2403.14758)

**Extreme AO.** With SPHERE/ZIMPOL-like data, reserve stars over guide
distance, colour and observing time at matched telemetry access. Measure
core throughput, speckle residuals, halo anisotropy, photometry and
astrometry alongside Strehl. For a coronagraphic sequence, evaluate blind
detection at fixed false positives separately from continuous localization
and contrast estimation of the same candidate list. [PRIME on SPHERE/ZIMPOL](https://academic.oup.com/mnras/article/494/1/775/5815805)

| Use | Data and competitors | Deciding measurement |
|---|---|---|
| **Very low-photon video reconstruction** | Use calibrated stellar bursts and independently simulated photon arrivals. Compare registered stacking, lucky imaging, multi-frame blind deconvolution and DanceCam with the same input frames. | Recover faint binaries at a fixed false-source rate and recover injected variability amplitude versus timescale. Report flux and astrometric bias, uncertainty coverage and effective spatial and temporal resolution at a stated photon budget. [DanceCam](https://arxiv.org/abs/2405.05250) |
| **Weak lensing** | DECam or MegaCam single visits, reserved stars and independent image simulations with known shear and spatially varying galaxy SEDs. Run colour-aware DES Y6 Piff, PSFEx and an oracle-PSF simulation control through the same shear estimator and selection. | Second- and fourth-order moment residuals, size and ellipticity versus colour/flux, spatial residual correlations (ρ statistics), and the change in multiplicative and additive shear bias. Measure by galaxy size, colour and redshift bin. Apply each survey's PSF error allocation. [DES Y6 PSF analysis](https://arxiv.org/abs/2501.05781) · [Galaxy colour gradients](https://arxiv.org/abs/1211.5025) |
| **Crowded-field photometry and astrometry** | Calibrate on NIRCam LMC dithers and evaluate on independent resolved populations such as M92 or WLM. Use DOLPHOT and a spatially varying empirical ePSF with the same images. Run one comparison with a fixed source list and one with detection enabled. | Flux-ratio and centroid bias versus separation, contrast, pixel phase and background, completeness at fixed false detections, bright-neighbour bias, repeatability and uncertainty coverage. Inject with independently measured ePSFs and check real repeat visits and standards. [JWST DOLPHOT and artificial-star tests](https://arxiv.org/abs/2402.03504) |
| **AO reconstruction** | MUSE narrow-field spectral cubes and, where available, matched wavefront-sensor residuals, deformable-mirror commands, guide geometry, seeing and control timing. Begin with a long-exposure residual-phase structure function or power spectrum, field-dependent anisoplanatism and static non-common-path aberrations. Compare TipTorch and a telemetry reconstruction such as PRIME under matched inputs. | Predict stars withheld from the focal-plane fit across wavelength, off-axis distance and nights. Compare Strehl with a matched diffraction reference, core and halo encircled energy, PSF asymmetry and IFU-extracted flux. Report full, reduced and missing telemetry separately. [Telemetry reconstruction](https://opg.optica.org/josaa/abstract.cfm?uri=josaa-14-11-3057) · [TipTorch on MUSE-NFM](https://doi.org/10.1051/0004-6361/202557297) |
| **Direct exoplanet detection** | Use SPHERE pupil-tracking sequences or Exoplanet Imaging Data Challenge cubes with off-axis PSF calibration. Propagate the coherent stellar field through pupil, focal-plane mask and Lyot stop. Include quasi-static speckles, off-axis companion throughput, field rotation and spectral diversity. Compare KLIP forward modelling and PACO on the same sequences. | Blind planet recovery versus separation, contrast and spectrum at a fixed false-positive rate per searched field. Calibrate small-separation false alarms, algorithmic self-subtraction, recovered spectrum, astrometry and throughput. Inject before any subtraction or exposure-state fitting used in the search. [KLIP forward modelling](https://doi.org/10.3847/0004-637x/824/2/117) · [PACO](https://olivier-flasseur.github.io/int-conf-publication/2018-icip-autopaco/) · [Challenge protocol](https://exoplanet-imaging-challenge.github.io/metrics/) |
| **Trailed photometry and astrometry** | CFHT moving-object sequences with known tracking and ephemerides, real stationary-star controls, and independent injections. Substitute the object's trajectory into the response time integral. Include shutter weighting, differential tracking and, when supported, acceleration, changing brightness and field-dependent PSF along the path. Compare TRIPPy's trailed PSF fit and pill apertures. | Flux, mid-exposure position, along-/cross-track error, rate and detection completeness versus trail length in PSF widths, angle, background and crowding. In the uniform straight-line, constant-PSF limit recover the line-convolved PSF, and at zero relative rate recover the stationary star. [TRIPPy](https://doi.org/10.3847/0004-6256/151/6/158) |

For every comparison, freeze the incumbent version, input products, masks, calibrators, tuning budget, primary metric and tolerance before opening the blind set. Compare on identical measurements. Compute paired differences with intervals blocked by independent visit, field or sequence. Choose the scientific bias tolerance with the downstream analysis and size the blind sample to resolve it. A state-of-the-art claim requires improvement over the strongest evaluated specialist on the declared primary metric, acceptable bias and uncertainty in the difficult subgroups, and a stated operating cost. Report ties, losses and unsupported regimes separately for each task.

For a mosaic exposure, freeze the complete configured science-detector roster and the usable native area on each CCD. Match calibration and reserved stars across methods and keep separate metrics for each CCD, the edges of the focal plane, and residual correlations across CCD boundaries. Require coverage of every science CCD before interpreting the focal-plane aggregate. Evaluate galaxy shear with the full focal-plane masks and quality cuts. [MegaCam full-plane comparison](../torchsky-harness/docs/psf-benchmarks.md#evaluate-a-complete-megacam-focal-plane)

### Required software comparisons in torchsky-harness

The versioned harness inventory names each comparator, its source and the measurement it can make. Each science case has a primary test on blind predictions and a separate diagnostic test. A measured optical-kernel comparison can support a sampling claim; the weak-lensing, crowded-field, AO, planet, trail and video claims each require their own products. Missing predictions remain visible in the campaign report. [Comparator inventory](../torchsky-harness/campaigns/continuous_sky/psf_comparisons.toml) · [Running and scoring comparisons](../torchsky-harness/docs/psf-benchmarks.md)

| Science case | Required peer comparisons | Controlled experiment |
|---|---|---|
| Extragalactic and SBF | AstroPhot, AutoProf, SourceXtractor++, Piff, PSFEx, MCCD, WaveDiff and FAST-SBF on supported observables | Swap PSFs through a common galaxy fit. Compare AstroPhot joint fits and AutoProf forced isophotal profiles separately. Match native galaxy catalogues and compare masked SBF recovery with independent population simulations. |
| Stellar PSF and uncertainty | AstroPhot, AutoProf and HSTPSF (Stone et al.) | Evaluate calibration-star PSFs against native pixel fractions and encircled energy. For ACS/WFC F814W, compare posterior means, injected signal uncertainty and predictions of withheld pixels separately. |
| Weak lensing | Colour-aware Piff, PSFEx, MCCD, WaveDiff, RCA and the HSC autoencoder/GP method | Use the same downstream shear estimator on each matched comparison. Record the wavelength, colour and field range where each method can be evaluated. Measure known-shear response and residual star shapes on reserved sky. |
| Crowded fields | Standalone DAOPHOT/ALLSTAR, DoPHOT, Dolphin's DOLPHOT, crowdsource, AstroPhot, Photutils ePSF, ShOpt.jl, hst1pass/STDPSF, dithered empirical ePSFs, Magain joint fitting, convolutional dictionary learning and scarlet | Run supplied blends and zero-isolation fields separately. Keep optional IRAF DAOPHOT distinct. Use AstroPhot on supplied blend candidates. For discovery evaluate the full common search footprint at a frozen false-positive budget. Declare library priors, input source lists, detector and training stars. A tool that requires an unavailable input gets an explicit gap. |
| AO | TipTorch, PRIME/P3 and telemetry reconstruction following Véran et al. | Match access to guide-star, loop and science telemetry within each instrument and AO mode. Score withheld stars and diagnostics by telemetry tier. |
| Direct imaging | pyKLIP forward modelling and PACO | Freeze detection thresholds on development fields. Count false detections in blank search regions and score throughput, position and spectrum on independent injected companions. |
| Trails | TRIPPy's TSF fit and its pill aperture photometry | Give both the same allowed tracking information, ephemeris precision and shutter history. Keep injected and real sequences separate. Report when the centroid or motion estimator is shared. |
| Very low-photon video | DanceCam, a registered stack, lucky imaging and multi-frame blind deconvolution (torchmfbd) | Provide identical frames and acquisition time, record the selected fraction for lucky imaging, and score simulations and observed bursts with injections separately. Include targets below one source electron per frame. |

Run component comparisons on the product the reference actually provides. These include STPSF/WebbPSF, POPPY, TorchOptics, dLux and AMIGO for optical response, GalSim for throughput and charge transport, HCIPy for turbulence, λRCA for chromatic PSFs, PSFENT for interpolation and elderflower for extended wings. Use matched visibility, dirty-beam and Jones-matrix products for the radio packages, and matched event-response products for MARX, SAOTrace/ChaRT, SIXTE and Fermitools. Evaluate microscopy methods on their original calibration observables before investigating astronomy transfer. The inventory gives the software and required numeric channels for each comparison. GREAT10/GREAT3 and the Exoplanet Imaging Data Challenge supply validation designs or fixtures. Freeze exact asset identifiers and ground-truth access for each run. [Harness comparison definitions](../torchsky-harness/campaigns/continuous_sky/psf_comparisons.toml)

### Competing with a sampled PSF model

Use [Stone et al.](https://arxiv.org/abs/2511.19594) as a test of whether a
learned distribution of PSF shapes adds useful information when the data
are faint or the core is masked. Reproduce the scope of the released
[HSTPSF sampler](https://github.com/Ciela-Institute/HSTPSF) on HST ACS/WFC
F814W FLT cutouts first. Compare the posterior mean with an [AstroPhot
Moffat fit](https://astrophot.readthedocs.io/en/stable/tutorials/AdvancedPSFModels.html)
and a TorchSky empirical ePSF. Use [AutoProf's stellar stack](https://autoprof.readthedocs.io/en/stable/autoprof.pipeline_steps.html#autoprof.pipeline_steps.PSF.PSF_Image)
on fields with multiple calibration stars.

For TorchSky, learn a direct normalized ePSF from diverse calibration
fields and separately learn corrections to the physical model. Condition
on the available detector, wavelength, position and visit information.
Train on native pixel predictions with flux, position, neighbour and sky
terms fitted explicitly. Hold out instruments, visits and template families.
Use profile likelihood, propagated fit covariance or empirically calibrated
residual quantiles for uncertainty. Preserve correlations across sources
sharing a calibration. Evaluate signal and noisy prediction separately
using mean errors, coverage, interval width and a proper interval score.
Compare flux, centroid, morphology and calibration at matched compute and
the total cost at matched science accuracy. Include training, conditioning
and inference. The HST sampler is a comparator for its supported data.
TorchSky does not require a generative prior or posterior sampling.
[Comparison protocol](../torchsky-harness/docs/psf-benchmarks.md#stellar-psf-galaxy-profile-and-posterior-comparisons)

### Measurements as of 5 December 2026

The harness now has ten scored tracks out of 107. The CANFAR component comparison uses POPPY 1.2.1 and an independent direct Fourier sum on matched aperture, aberration and coronagraph fixtures. Both FFT implementations agree to floating-point precision for the sampled Fraunhofer problem. The paired plane-to-plane track compares torchsky's exact scalar angular-spectrum propagation with POPPY Fresnel. The high-angle simulated fields show errors of 29.6–46.8% of mean intensity for the quadratic Fresnel approximation, and torchsky matches the sampled exact reference to floating-point precision. Tiny Tim and OOPAO are registered for HST optics and atmospheric/AO simulation. The AO and exoplanet science tracks remain open. [Comparison inventory](../torchsky-harness/campaigns/continuous_sky/psf_comparisons.toml) · [Optical comparison](../torchsky-harness/docs/psf-benchmarks.md#compare-fraunhofer-propagation-with-poppy)

The GalSim chromatic control integrates a tabulated HST WFC3/IR F160W throughput for two simulated point sources and a compact emission-line galaxy. Torchsky's source and wavelength quadrature kept maximum pixel error below 1.3 × 10⁻⁹ electrons against the independent integral. On the emission-line fixture, GalSim's default wavelength sampling overestimated retained flux by 41.3%. Refining the samples while preserving the passband reduced this to 2.93 parts per million. This tests numerical integration with specified spectra, wavelength-dependent optics and finite detector support. Real shear and instrument transfer require held-out data. [Chromatic comparison](../torchsky-harness/docs/psf-benchmarks.md#integrate-a-chromatic-psf-through-a-measured-passband)

The wide-field CANFAR stress test measures errors from the angular coordinate convention and the quadratic Fresnel approximation against spherical geometry and exact scalar plane-wave propagation. Torchsky and POPPY agree on the common direction-cosine grid up to 30.63° off axis. Using that grid as angular coordinates produces a 0.256 arcsec position error at 1.12°. Using Fresnel propagation for the periodic two-wave fixture at 30.63° and 24 wavelengths gives a 61.65% RMS intensity error relative to the mean. [Wide-field comparison](../torchsky-harness/docs/psf-benchmarks.md#wide-field-and-high-angle-stress-tests)

The first CANFAR GPU scale run verified CPU/CUDA parity and measured forward and backward passes on one H100 NVL MIG 1g.12gb instance. It processed 96 coronagraphic wavefronts on 2048×2048 grids and a native transport case with 65,536 sources and 16 wavelength nodes. These workloads measure the coherent and native operators used within larger fits. [GPU scale results](../torchsky-harness/docs/psf-benchmarks.md#run-psf-scale-tests-on-canfar-gpus)

The finite-aperture test uses a direct scalar diffraction integral to check errors from the sampled grid as well as the propagation law. For its oblique compact aperture, the refined torchsky result has 0.0337% relative intensity error at the physical probe coordinates. POPPY's Fresnel result has 133.7% relative error at the same coordinates. The coarsest torchsky grid also fails for this aperture because the incident spatial frequency aliases. The exact propagation CUDA run passes independent intensity and gradient checks. [Finite-aperture comparison](../torchsky-harness/docs/psf-benchmarks.md#check-finite-aperture-convergence)

A first real NIRCam run learned one spline PSF from three patches in two F277W exposures with pixel-only source discovery. On a third dither from the same fitting visit, the learned model reduced native-pixel RMS in two patches and increased it in the third. The standardized residuals and the number of searches that hit the source cap show where the selected scene and fixed-response assumptions need further tests. Absolute calibration, uncertainty coverage, the blind visit and specialist comparison remain separate measurements. [Reproduction and evidence](../torchsky-harness/docs/psf-benchmarks.md#real-crowded-field-pilot-on-nircam)

The seven November tracks were measured on the installed torchsky 0.4.0 wheel. The paired roll study repeats one of those comparisons on an independent synthetic dataset. Photutils and torchsky both recovered a held-out binary within the preset tolerances after calibration on isolated stars. On four bright trail sequences with shared image-derived astrometry, mean signed flux bias was +0.179% for torchsky, +0.743% for a TRIPPy trailed-profile fit and +0.088% for its pill aperture. The small sample and known optical profile limit what we can infer for real moving objects. [Photutils isolated-star score](../torchsky-harness/benchmarks/scorecards/20261127_photutils_epsf.json) · [TRIPPy profile score](../torchsky-harness/benchmarks/scorecards/20261128_trails/score_trippy_tsf.json) · [TRIPPy aperture score](../torchsky-harness/benchmarks/scorecards/20261128_trails/score_trippy_pill.json)

In the zero-isolation experiment, all 12 calibration and eight evaluation fields contained a blended pair. Neither method received positions or fluxes. Both knew the count was two per field and recovered both components in every evaluation field. Torchsky learned an axis-aligned core and a circular halo jointly with the stars. Photutils learned an oversampled ePSF from iteratively neighbour-subtracted pixels. The injected core was rotated, which the torchsky pilot model could not represent. Under the shared downstream fitter, primary-centroid RMSE was 0.0604 px for torchsky and 0.0250 px for Photutils. Mean pixel RMS on the withheld fifth dither was 7.43 and 6.98 electrons respectively, with 7 electrons of injected noise. This motivates testing PSF orientation on new fields. A separate experiment below removes the source-count prior. Observed crowded fields remain open. [Paired blend results](../torchsky-harness/benchmarks/scorecards/20261128_crowded/scores.json) · [Calibration and recovery audit](../torchsky-harness/benchmarks/scorecards/20261128_crowded/execution.json)

On synthetic video at 0.35 source electrons per frame, the native-frame fit and registered stack each detected 12 of 12 injected sources. Lucky imaging detected 10 of 12. Across all 48 held-out fields, their false detections per field were 0.104, 0.167 and 0.104 respectively, above the 0.10 target used to set thresholds on development data. Those rates preclude a sensitivity ranking at the target false-positive rate. The DanceCam network, multi-frame blind deconvolution and real bursts remain outstanding comparisons. [Paired video scores](../torchsky-harness/benchmarks/scorecards/20261128_video/scores.json) · [Photon counts and blank-field detections](../torchsky-harness/benchmarks/scorecards/20261128_video/execution.json)

With unknown counts and positions, torchsky's rotated core calibration beat its axis-aligned calibration on development source recovery, 43 to 41. The frozen rotated model found 54 of 67 sources on 40 independent synthetic fields. Photutils found 55 with the same catalogue search. Both produced zero spurious detections and missed all ten faint secondaries with injected flux ratios 0.12–0.30. Two-source proposals existed in every faint-pair field, but their gains on the selection dither fell below the penalty needed to suppress false companions around asymmetric single stars on development data. On matched stars, centroid RMS was 0.111 px for torchsky and 0.100 px for Photutils. Separate exposures at different telescope rolls would test whether a candidate follows a detector-fixed lobe or a companion on the sky. [Unknown-count results](../torchsky-harness/benchmarks/scorecards/20261129_blind_crowded/scores.json) · [Search settings and split](../torchsky-harness/benchmarks/scorecards/20261129_blind_crowded/protocol.json)

On 64 fresh fields with five exposures per observing strategy, the roll experiment tested that ambiguity directly. The first three exposures were identical. Turning the detector 90° for catalogue selection and independent prediction raised faint-secondary recovery from 5/16 to 12/16 for both torchsky and Photutils at their separately frozen operating points. Both produced one spurious detection with the turn. The fixed-roll strategy exceeded the false-companion budget on asymmetric single stars (1/8), while the rotated strategy had 0/8. At the same per-source penalty the turn alone raised recovery to 6/16. The extra orientation allowed a less conservative penalty on the development fields. Mean withheld-image error increased for both methods, and their one-sigma flux intervals each covered only 41/104 matched stars at the rolled operating point. These measurements apply to a single detector model with known quarter turns and Gaussian sky noise. [Paired results](../torchsky-harness/benchmarks/scorecards/20261130_roll/scores.json) · [Common-penalty comparison](../torchsky-harness/benchmarks/scorecards/20261130_roll/execution.json)

For the real pilot, the archived LMC metadata already provide distinct orientations in both F277W and F356W. The fit exposures span visit orientations near 153°, 209°, 264° and 327° in PA_V3. The withheld visit is near 209°. Compare matched exposure counts and flux budgets with and without orientation diversity. Use each exposure's native WCS and pixel footprint for the non-quarter-turn geometry. Estimate PSF variation across visits before attributing a difference to roll. [LMC visit and orientation metadata](../torchsky-harness/campaigns/continuous_sky/protocol/out_splits_LMC.json)

On independent Sextans A F277W native pixels, both visit-trained corrections reduced the objective on 12 guide patches and increased held raw RMS by about 69% on 24 separate patches. The frozen five-exposure LMC correction reduced standardized RMS from 1.642 to 1.579 and increased raw RMS by 2.1%. For 24 injected companions with forced positions, the frozen correction improved the median absolute aperture flux error at the largest primary mask from 35.41% to 34.38%. The fixed DOLPHOT library had lower median error at the other three mask sizes and beat both visit-trained arms at every mask size. Keep the library as the crowded-field default. Treat the largest-mask gain as a single-visit result. The guide fits reached the coefficient bound, which motivates validating correction strength on separate guide groups before testing additional adaptation on another visit. [Sextans A protocol and results](../torchsky-harness/docs/psf-benchmarks.md#condition-the-transferred-psf-on-sextans-a-guide-stars)

Three-fold guide validation selected the frozen LMC correction in both the Sextans A replay and the independent NGC 2403 visit. In NGC 2403, the selected correction reduced held raw pixel RMS by 2.84%. An unrestricted local correction reduced the pooled RMS by 19.69%, but raw squared error improved in only four of 24 patches. Both corrections worsened median companion flux error at each of four tested mask sizes. Without masking, the error rose from 9.14% for the fixed library to 11.01% for the selected correction and 21.24% for the local one. Evaluate crowded-field model selection directly on flux and astrometry through independent blend injections and repeat-star measurements. Use held pixel prediction as a separate diagnostic. [Guide validation and NGC 2403 results](../torchsky-harness/docs/psf-benchmarks.md#choose-psf-correction-strength-on-independent-guide-patches)

Three-fold companion-flux validation retained the fixed DOLPHOT library on NGC 2403 and the fresh NGC 253 visit. It tested each candidate against the library on the same held guide patches, across four masks and two optical responses. The pixel-based rule picked the full LMC correction on NGC 2403 and 50% on NGC 253. On both visits, the pixel-selected candidate worsened median paired flux error in seven of eight evaluation strata. NGC 253's 24 evaluation pairs also showed that the slight gain at the largest mask under the nominal injected response reversed when the injection added orthogonal pointing jitter. Use the fixed library for this photometry fit. The science validation now measures forced flux recovery, with blind detection, astrometric recovery, and same-star repeatability still separate milestones. [Companion-flux validation](../torchsky-harness/docs/psf-benchmarks.md#choose-a-photometry-psf-using-held-guide-blends)

The six science lanes now include a matched Piff shear and reserved-star comparison, broadband data-only PSF learning from integrated star images, HCIPy and P3 AO controls, pyKLIP blind synthetic recovery, curved-trail fitting against TRIPPy, and guide-calibrated sub-electron burst blends. Piff gives lower absolute noiseless $m_1$ bias in both tested colour bins and pyKLIP ties on the declared blind recovery trial. Source-conditioned shutter integration evaluates an absolute detector PSF at each displaced source position, so the same operator can represent diffraction, measured field response and learned ePSFs along the path. The CANFAR CUDA measurement evaluates 127.4 million source–pixel–time terms with before-and-after flux and gradient checks. [Six science results](../torchsky-harness/docs/psf-benchmarks.md#matched-science-measurements-on-5-december) · [CANFAR scale tests](../torchsky-harness/docs/psf-benchmarks.md#run-psf-scale-tests-on-canfar-gpus)

The first real calibrated MegaCam mosaic comparison processed all 40 science CCDs on CANFAR. All five methods predicted all 1,026 held stars. Two common adaptive-moment failures left 1,024 measurable sources with at least 20 per CCD. The per-CCD Photutils ePSF beat the three torchsky variants on equal-CCD size RMS and median ellipticity error, so it sets the measured baseline for this real exposure. Model and selection changes need a separate development exposure and a fresh blind mosaic. The single-exposure measured star diagnostics do not calibrate cosmic shear. [MegaCam results](../torchsky-harness/docs/psf-benchmarks.md#evaluate-a-complete-megacam-focal-plane)

### DanceCam-style reconstruction at very low photon counts

DanceCam used a simulation-trained video-to-image network on short exposures of stellar fields, including M92 observed at 5.25 frames/s. Its 12-second windows are a useful reference condition. The torchsky experiment should vary the detected source electrons per frame, background electrons per pixel per frame, read noise, cadence and total observing time independently where physically possible. Include faint sources below one expected electron per source per frame. Record both the total field photons constraining atmospheric motion and the target photons available for photometry. [DanceCam paper](https://arxiv.org/abs/2405.05250) · [M92 observations and inference demo](https://dancecam.info/)

**Reconstruct two products.** First fit a common sky over a burst and a sequence of spatially varying short-exposure responses. Return the reconstructed sky at a stated effective resolution, fluxes, astrometry and uncertainty. Then allow source flux or position to vary and return light curves or time-binned images with the temporal response and covariance between overlapping windows. Use a stable ensemble across the field to constrain common motion or transparency. Test a transient at one position and a change in seeing across the field to check that the fit assigns each to the appropriate component.

**Fit the raw sequence.** Integrate the instantaneous response over each frame's actual shutter interval, including any row timing. Use atmospheric tip/tilt and a small number of field-dependent aberration modes evolving across frames, with a temporal covariance inferred from training sequences or telemetry. Start with a common PSF on a small patch, then test the spatial variation on withheld regions. Infer fast modes jointly from the whole field. As the photon budget falls, marginalize weakly constrained modes or estimate only a burst-averaged response and report its uncertainty. Calibrate camera gain, offsets and pixel-dependent read-noise distributions using darks and flats. Use Poisson counts for a counting detector within its linear regime, and a Poisson plus calibrated readout model for sCMOS. Include empty measurements in the likelihood. Predict raw frames from the reconstructed sky and seeing state so the network's sharp image has a test in the measurement domain.

**Run the comparison on equal input streams.** Compare a registered sum, lucky imaging with its selection fraction recorded, multi-frame blind deconvolution and the DanceCam network on the same photons and elapsed times. Include a known-PSF simulation control, blind injected binaries/flickers and blank-field false-source tests. Use C2PU/M92 if the native cube and detector calibration can be obtained, and an independent real burst from a different night or field. Split by night or contiguous burst *before* generating overlapping windows. When a whole time block is withheld, score its predictive likelihood with its unknown atmospheric state integrated out. On independent truth, measure flux and separation bias, astrometric error, completeness at a fixed false-source rate and recovered variability amplitude versus timescale. Report these against photon count and output cadence, alongside burst latency and memory. [DanceCam public inference code](https://github.com/DanceCam/dancelibpublic) · [Multi-frame blind deconvolution comparator](https://doi.org/10.1051/0004-6361/202555530)

## What “any wavelength” requires

Share geometry, spectral measures, calibration inference, provenance, uncertainty and matrix-free differentiation. Supply the response family appropriate to the observable.

- **UV through IR direct imaging and spectroscopy.** Reuse the single-photon imaging model within its validity range. For a spectrograph or IFU add dispersion, apertures or slicers, the line-spread function and cross-dispersion response. Predict native detector coordinates and fit unresolved lines or monochromatic calibrators. Support calibrated cubes with their reconstruction covariance as a separate entry point.
- **Far-IR, submillimetre and microwave scanning.** Predict detector time streams from band- and polarization-dependent beams, pointing history, temporal transfer function and correlated noise. Derive effective map beams with the actual scan and mapmaking weights. Start with a planet beam-map holdout and an independent scan direction. [Planck HFI time streams and beams](https://doi.org/10.1051/0004-6361/201525844)
- **Radio and millimetre interferometry.** Predict complex visibilities with baseline sampling, direction-dependent Jones beams, polarization, frequency and time averaging. With calibration held fixed, the image-domain dirty response to a point is $A^\dagger W A\delta_u$ under the stated weighting and image normalization. Its sidelobes may be signed. Test an ALMA or VLA calibrator, a polarized point-source injection, visibility residuals and dirty-beam parity against CASA or WSClean. [Full-sky radio measurement equation](https://arxiv.org/abs/1101.1764)
- **X-ray and gamma-ray events.** Predict the event rate over measured direction, energy, time and detector/event type using effective area, angular response, energy redistribution, exposure and background. Include the integral-rate term in the event likelihood. Add frame-level pile-up and grade migration for a relevant CCD. Validate off-axis Chandra encircled energy and spectral redistribution against calibration and MARX, then test a gamma-ray response on Fermi-LAT point sources. [Chandra MARX PSF validation](https://chandra-marx.github.io/tests/PSF.html) · [Fermi-LAT response functions](https://fermi.gsfc.nasa.gov/ssc/data/analysis/lat_irfs/irf_overview.html)

Each extension earns its own calibration support and comparison. The shared inference machinery can be exercised on an unfamiliar instrument as soon as its observable and calibration inputs are specified. A wavelength coordinate alone supplies neither a beam pattern nor an absolute sensitivity.

## Reference calculations and failure criteria

Use a float64 direct sum on a small field as the transport oracle. Separately recover the first dark ring at approximately $1.22\lambda/D$ for a uniform unobscured circular pupil in the Fraunhofer limit, the analytic pixel integral of a displaced Gaussian, and the linear-detector covariance under a known charge-mixing matrix. Reverse a roll and test an asymmetric spike in detector and sky coordinates. Test a line near a filter edge, a delta-function time exposure and zero motion. For a fixed linear response, compare forward/adjoint inner products. For a nonlinear detector, compare its Jacobian-vector and transpose-Jacobian products at two distinct illumination levels. A renderer and its own gradient can agree perfectly while sharing the same physical error, so retain the independent analytic and measured references.

Five existing tests passed in this checkout during plan preparation. They exercise a chromatic flux and centroid change, the single pixel-footprint integral, masked aperture loss, point-source flux under spatial variation, and photon routing before detector charge collection. These bound the starting implementation. The proposed models and science comparisons still require measurements. [Chromatic transport tests](tests/test_continuous_response.py) · [Native pixel tests](tests/test_native_epsf.py) · [PSF transport invariants](tests/test_psf_transport_invariants.py) · [Detector tests](tests/test_detector_response.py)

## Order of work and decisions

Use GPT-6.2 Sol at high reasoning for implementation and benchmark verification. The November crowded-field, trail and low-photon runs used this setting.

The real NIRCam pilot now has a frozen choice of 42 archived native exposures of the LMC, on detector NRCBLONG at F277W and F356W. Per filter, 14 exposures are available for fitting, four for model selection and three from a separate visit for evaluation. Field and stellar identity repeat. Verify the calibrated pixels, the footprint and the neighbour contamination at ingestion. Hold a second sky field out for the spatial-transfer claim. [Pilot manifest and exact product names](../torchsky-harness/campaigns/continuous_sky/protocol/in/psf_lmc_pilot.json)

**The first comparison.** Work within each filter first. Cross the choice of response model with the information supplied to it. Start with native pixels, their WCS, band and noise metadata. Add independent calibration stars or measured aperture curves, reserving a separate reference for scoring. On simulations also withhold or perturb a known calibration input, one at a time. Give matched fits the same scene family, source search, fitting pixels, validation budget and independent visits. Include an unrestricted-morphology fit as a separate test of the point-source assumption. Freeze the false-companion budget and science tolerances on development data. Report recovery versus contrast and separation, flux-ratio bias and interval coverage, independent aperture energy, and native-pixel prediction. Use independent injections on real backgrounds and real point-source measurements. A blind fit that predicts pixels and fails absolute calibration can still deliver a measured relative response. Advance to **COSMOS** for multi-instrument transfer once the one-detector comparison resolves those two products. Compare against fitting the new instrument from scratch at the same photon and compute budget, with independently measured colours or spectra for the chromatic test.

1. **Weeks 1–2, proposed pilot.** In `torchsky-harness`, freeze one NIRCam detector, dithered visits, a well-sampled set of phases and a pair of available filters. Build disjoint fit, development and blind star/visit lists. Record per-filter SED coverage, detector effects already applied, aperture convention and reference product versions. Reproduce the empirical library and STPSF measurements on common pixels. Inventory a ground control in parallel. The previously inspected MegaCam processed-`u` exposure has unresolved transparency, colour and variance calibration. Use it for engineering checks or select a documented ground dataset with adequate calibration. [LMC inputs](../torchsky-harness/campaigns/continuous_sky/protocol/in/lmc_1476_nircam.txt) · [MegaCam calibration investigation](../torchsky-harness/campaigns/cosmos/megacam_calibration_investigation.md)
2. **Weeks 3–4.** Fit the continuous empirical ePSF on native overlapping patches. Deliver the isolation, catalogue-seeded, and pixel-only comparison on a deliberately crowded field with a blind blend-recovery test. Compare a stationary Gaussian, the instrument library, the empirical model and the existing pivot-conditioned path. Report curves of growth, phase/position/colour residuals, and flux ratio and separation with paired uncertainties. If only a band-integrated ePSF is identified, release that capability with its measured SED range and retain the spectral test.
3. **Weeks 5–6.** Compare measured-pupil propagation, empirical ePSF and the hybrid on the same stars. Refine pupil sampling, native-pixel integration, wavelength nodes, time nodes, tail radius and field interpolation independently until changes fit a preallocated fraction of the relevant science error. A practical initial allocation is one tenth of the allowed bias for the *combined numerical approximation*, checked with joint refinement. Include a narrow spectral line, asymmetric spikes, an edge source and a field with steep PSF variation. Proceed to archive training when the best model passes absolute flux/phase/wing checks on independent visits and improves a science measurement or reduces its calibration requirement.
4. **Next milestone, two instruments.** Complete the seeing-limited pilot and a multi-visit crowded-field benchmark. Add detector nonlinearities where independent illumination sequences and repeat stars constrain them. Demonstrate blind transfer from many visits to a sparse visit at matched compute, then reserve a third instrument for an adaptation test. Increase data volume in measured steps. If pooling hurts, release the instrument-specific calibration and investigate the failed transfer.
5. **Specialist milestones.** Exercise shutter integration first on trails and then on a low-photon burst with a time-varying PSF. Deliver a photon-budget curve for blend recovery and a temporal response for injected variability before moving to survey video volumes. Run weak shear after absolute stellar shapes and chromaticity pass. Develop AO reconstruction with a telemetry-bearing dataset, then high contrast with a coronagraphic sequence and blind injections. Prototype one non-image family early enough to test interface assumptions, with radio visibilities as the first choice. Give each family the acceptance test above before claiming support.

**Ownership and scale.** Keep differentiable operators, response application, fitting primitives and small contracts in torchsky. Keep FITS/table I/O in torchfits at the boundary. Put archive recipes, reference software, expensive runs, model comparisons and scorecards in torchsky-harness. For compact transport the existing interaction graph evaluates $O(E N_\lambda)$ response values for $E$ contributing source–pixel pairs. Time quadrature multiplies the cost by its node count. Use a separate wide-wing calculation, share pupil evaluations across calibrated ranges and measure interpolation error. Keep the dense small-field reference. On small, medium and survey-sized workloads measure forward and backward throughput, peak memory, interaction count, cache reuse and uncertainty cost. Establish parity and tolerances on CPU, then check CUDA and MPS on the paths they support before advertising them.

**Deliverable of the pilot.** A versioned exposure manifest and blind split, matched native-pixel fits with the directly learned operator and an independent specialist, and a blind blend-recovery result from a field with zero isolated calibrators. Report the relative PSF between visits, absolute aperture energy and flux-ratio uncertainty before and after adding calibration. For each, record the independent check, measured coverage where truth is available and the range of values still consistent with the data. These results determine whether the next investment goes into better calibration data, missing physics or archive-scale learning.
