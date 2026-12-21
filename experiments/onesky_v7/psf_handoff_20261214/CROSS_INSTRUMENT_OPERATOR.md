# A two-camera test of one incident sky

**Private design for [task 2](NEXT_ROUND.md), 14 December 2026.** This is a proposed experiment. Detector overlap, passbands, usable exposures and standards still require a verified manifest.

**Question.** On one connected sky region, does including a second camera in the fit reduce error in held native pixels and recover injected pair separations in mas, relative stellar fluxes and diffuse aperture fluxes within their declared uncertainties? Compare to the same calibrated operator with the target camera's training data alone. Separately compare fixed, staged and joint calibration using identical input data. A prediction made with no target-camera training images answers a different question.

## 1. Decide whether a pilot is possible

The [WIRCam exposures](../../../../torchsky-harness/benchmarks/scorecards/20261213_psf_wircam_bulge/README.md) are inspected H data from 2015-05-05. The [B278 roster](../../../../torchsky-harness/campaigns/continuous_sky/protocol/in/psf_vircam_b278_20261213.csv) lists just two VIRCAM H templates, 2010-04-23 and 2015-09-08, each with 12 exposures. A sky position need not appear in all 12. The closer dates still differ by 126 days. A filter label, pointing centre or complete file count does not establish a common calibrated measurement.

1. Consume the versioned task 1 split unchanged. Check detector polygons with distortion and holes, live pixels after quality cuts, units, reduction history, variance support, epoch and shutter times, measured passbands, and the actual anchor graph by exposure and chip. Record masks and attempts on every active detector. For this bounded pilot use one connected overlap and at most four nonoverlapping science patches selected by a seeded sky lattice before looking at residuals. Preserve the complete exposure groups. This cannot establish mosaic performance.
2. Require training observations of the same sky from **both** cameras and a separate evaluation group for a joint prediction test. If allowed by the split, the 2015 pair minimizes propagation time for development. Only use 2010 for prediction if the training data or independent standards support extrapolation to that epoch. If the sole usable VIRCAM template is reserved, leave it intact. A WIRCam-only prediction into that template tests one-way prediction of the same sky. Without another group, use simulated truth or development injections and defer the joint blind test to a new group or the alternate field.
3. Keep calibration, selection, guide and science roles disjoint across matched source IDs, sky cells and all overlapping pixels. Guard for the fitted halo radius, motion, charge coupling, background footprints and uncertainty in registration. Trace calibration dependencies, including frames used for sky subtraction. Count unsupported attempts. Choose the family and freeze thresholds on development data. Never select on successful convergence in the held sample.

| Access at prediction | Allowed | Target science data |
|---|---|---|
| Metadata only | Fixed calibration products with audited provenance and a frozen law of measured exposure state | No fitting. Predict a calibrated mean or a predeclared background-insensitive contrast. |
| Guide assisted | Above plus disjoint target guide pixels for previously specified registration, PSF, throughput and foreground terms | No fitting. Propagate guide uncertainty. |
| Science refit | Explicit forced or blind remeasurement including target pixels | Score against injections or separate truth. Keep apart from both prediction experiments. |

If a new exposure needs a free translation, gain or pedestal, metadata alone cannot predict it. A header solution estimated from science stars also needs an explicit input label. For prediction, replace held science values by NaNs and verify identical predictions before restoring the data for scoring. Keep masks and independently supplied errors frozen. Audit any image-derived weights for leakage.

## 2. Smallest useful sky

Use a common east–north tangent plane in arcsec with declared origin and epoch \(t_0\). Write photon flux per collecting area, second and \(d\ell=d\ln\lambda\) as a measure on the plane,

\[
 X_t(dr,d\ell)=\left[\sum_s f_s S_s(\ell)\,\delta_{r_s(t)}(dr)
                  + D(r,\ell)\,d^2r\right]d\ell,\qquad
 r_s(t)=r_{s0}+\mu_s(t-t_0)+\varpi_s[P_s(t)-P_s(t_0)] .
\]

Use years, arcsec/year, arcsec and dimensionless parallax factors in one time convention. Here \(r_{s0}\) includes the parallax displacement at \(t_0\). A normalized extended profile can replace a delta. Begin with constant point sources, one close pair, shared diffuse basis functions and explicit neighbours beyond the patch. No sky term reads a camera label. Use a known point population to separate size from seeing.

**Colour.** Normalize each photon template to unit integral over a specified common wavelength domain. Start with one independently supplied shape per source or validated colour class, including a separately tested diffuse shape. Integrate it through each camera. Bound errors from plausible alternative spectra and transmission curves against the frozen flux and position budgets. A common template is conditional on that bound. Unknown curves or uncontrolled colour differences preclude a calibrated inter-camera flux prediction.

For a second shape, form \(R_{ek}=\int T_e(\ell)S_k(\ell)d\ell\) for the band-integrated test, then check the full native design including chromatic centroid and PSF. Permit two nonnegative template amplitudes only where their **training** columns remain distinguishable after nuisance projection and predictions meet the uncertainty budget. With two independent band rows and two coefficients per star, an unconstrained relative gain can trade against every stellar colour. In the interior this is just a redefinition of two band fluxes. Require a relative standard or independently known colours for that use. Otherwise score within-band ratios and shared morphology where supported. No free colour field per pixel. Test a chromatic displacement separately from a constant shift using stars of different known colours at different positions.

**Time.** Propagate independent motions and parallaxes with their covariance, or select a fixed cohort whose full displacement bound, including parallax, stays within the astrometric budget over every relevant epoch. For a static model include the expected displacement itself in that bound. A motion of 10 mas/year alone would give about 3.45 mas over 126 days. Record the selection and excluded fraction. With two epoch groups, a general proper motion per star can absorb a relative shift or low-order warp. There is no independent motion prediction at a third epoch without adequate training information. Do not infer parallax, variability and colour simultaneously from one epoch per camera. Use stable standards for gains. Keep variables in a flagged stress test, with an injected or externally specified time law. If propagation or constancy cannot be justified, report the affected contrasts as unsupported.

## 3. Render one exposure at a time

Take zero-based detector centres \((x,y)\), array indices \([y,x]\), and physical pixel footprints \(\Omega_i\). A linear pre-readout electron mean is

\[
 q_{ei}=d_{ei}+\int_{\rm open}dt\int (X_t+F_{et})(dr,d\ell)\,
 g_e A_e(r,\ell,t)
 \int_{\Omega_i} Q_e(v,\ell,t)
 K_e(v-u_e\,;\,u_e,\ell,t)\,d^2v .
\]

1. Propagate the sky, apply apparent direction, pointing and refraction, then the optical distortion and chip mapping to obtain \(u_e(r,\ell,t)\). Use the calibrated header for the terms it already includes. Start with residual \(u=v_0+a_e+(I+B_e)(W_e(r)-v_0)\) at detector pivot \(v_0\). Set \(B_e=0\) until the affine columns have support. Preserve the header parity. If comparing the [fixture](../test2_solver/fit_geometry.py), its residual acts **before** the header. For linear \(W(r)=Hr+o\), the equivalent detector linear part is \(HMH^{-1}\) for sky matrix \(M\), with translation \(Hb+(I-HMH^{-1})(o-v_0)\) for sky offset \(b\). Use exact composition for distorted headers.
2. \(F\) is incident foreground, \(A\) effective collecting area including upstream transmission, \(g\) a dimensionless relative throughput, \(Q\) landing-position electron yield, and \(d\) accumulated dark charge. Enter internal emission at its physical layer. Apply shutter, transmission, sensitivity, flat and unit conversions once. Evaluate field-dependent PSF coefficients at the source origin and sensitivity at the landing point. Integrate over subpixels, wavelength and shutter time. A native ePSF already includes pixel integration. Check unit flux and zero optical first moment before cropping. Preserve physical phase shifts, detector losses and off-patch illumination. Never normalize the clipped stamp.
3. Sum all contributions before detector coupling. For raw data use photon increments, state-dependent transport, saturation, readout, electronic gain and noise in the measured order. Include persistence or interpixel coupling only with calibration support. A nonlinear readout generally requires the expectation over counts and histories. For detrended native data use the documented residual response, uncertainty and masks. Do not undo unknown pipeline steps. Apply output offsets and any specified surface-brightness conversion, then the measurement mask. Use sky integration area once and divide by pixel solid angle only when required by the product. Exclude unmodelled contaminated support including affected neighbours.

Reuse [the bridge](../test2_solver/torchsky_bridge.py) for source measures and complete incident planes. The fixture's single wavelength is a placeholder for already integrated flux. For wavelength-dependent positions, bind separately at each wavelength and shutter node, accumulate the incident increments and observe only after coupling. Match \(d\ln\lambda\) weights to photon densities. Differentiate the actual field response, projection, area conversion and any detector law.

## 4. Fit and ask what the data identify

Keep the [staged](../../../../torchsky-harness/benchmarks/scorecards/20261214_shared_sky_native_operator/README.md) and [joint](../../../../torchsky-harness/benchmarks/scorecards/20261214_shared_sky_joint_operator/README.md) arms and a fixed reference. Joint calibration here updates shared calibration stars and response together. Record separately whether science training pixels update calibration. Start with a centred calibrated kernel and one scale or wing fraction per supported group. Compare constrained hybrid and independently trained empirical responses at matched access. Profile linear fluxes and additive planes by weighted QR at each nonlinear step with fixed covariance. Recompute the actual likelihood after each step. Active positivity constraints, signal-dependent variance and robust weights require their own fit and coverage tests.

Fix one frame and one relative flux normalization per connected component. Under \(r'=Mr+b\), compose the inverse into every projection, transform motions, parallax vectors, shapes, apertures and the metric, and push forward diffuse density with \(1/|\det M|\). Under \(f'=cf,\ D'=cD,\ g'=g/c\), transform all other upstream amplitudes sharing the scale, or set them to zero for the gauge fixture. Predicted counts and physical contrasts must be unchanged. An external absolute calibration breaks the corresponding gauge. With free motions test the common drift explicitly. Constrain any residual distortion against **all** fitted lower orders at the sampled anchors. A fixed convention cannot supply a missing angular scale, absolute flux or sky zero.

For the small float64 experiment stack live training rows once, including allowed calibration and guide rows. Let \(LL^T=C\) be their measured covariance, \(D_\theta\) a diagonal table of declared physical parameter steps, and \(J=L^{-1}\partial_\theta m\,D_\theta=[S\ N]\). Save parameter labels, units, scaling, unscaled spectrum, masks and split. Report the experiment alone and again with independent standard rows. Omit regularizers, damping, soft constraints and optimizer scaling from data rank.

\[
 S_\perp=S-U_N(U_N^T S),\qquad
 J=U_r\Sigma_rV_r^T,\qquad
 G=\partial_\theta h\,D_\theta .
\]

Use retained left singular vectors of \(N\) for \(U_N\). Save full right null bases, including missing singular values for wide matrices. Use the fixture tolerance \(\epsilon_{64}\max(m,n)\sigma_{\max}\) with the **unprojected** block scale for projected rank. Repeat with plausible unit changes and integration error. For each target block report the spectrum of \(S_\perp\), its null vectors and their compensating nuisance changes \(-N^+S v\). Profile registration against PSF shifts, intrinsic covariance against common blur, then diffuse modes against wings, unresolved neighbours and detector backgrounds. Include the remaining free columns each time. A tiny nonzero singular value still needs a likelihood profile and error budget.

For a contrast \(h\), including held pixel means, require \(G V_0=0\) within measured numerical precision for the full training null basis \(V_0\). Test finite alternatives too. Otherwise fail that contrast, even when training residuals vanish. In the regular fixed-noise case its local covariance is

\[
 \operatorname{Cov}(h)\simeq (G V_r\Sigma_r^{-1})(G V_r\Sigma_r^{-1})^T .
\]

Include calibration, guides, standards, foregrounds, neighbours, masks and selection in end-to-end resampling. For a held residual include fresh measurement noise and any shared calibration covariance. Refit every stage for robust objectives, learned templates, selection and boundary cases. Conditional stellar flux errors and inverse penalized curvature cannot certify coverage. Keep the existing fixture's refusal of rank-deficient blind predictions intact.

## 5. Implementation tests for Sol

Extend the [independent Gaussian integration fixture](../test2_solver/test_fit_geometry.py) locally. Keep six training visits and two unseen visits, changing only the degrees of freedom named in each test. Begin with isolated algebraic blocks so each null has a known cause. Then form the corresponding native columns and test the same observable with masks, rolls and blends. For each exact null show the annihilated Jacobian direction, two indistinguishable training solutions where a finite symmetry exists, one affected contrast and one surviving contrast. Run the control that restores information.

| Case | Construct and assert | Positive control |
|---|---|---|
| Reference and gains | Retain the free two-axis translation test. For constant stars release both camera log gains. Multiplying every stellar flux by the same factor and dividing both gains by it gives one scale null on connected support. | Change the reference exposure and flux unit. Transform the covariance as well as the parameters. Compare pixels, pair separations and flux ratios. |
| Disconnected or collinear anchors | Retain disjoint visible stars. After fixing camera A, B has zero relative translation rank and its free gain can absorb a rescaling of B-only stars. For point anchors on a line, the affine map perpendicular to that line remains undetermined. | One shared known-colour point constrains relative translation and gain in the restricted model. Three noncollinear shared points can give affine rank six. Check rank after masking. |
| Repeated phase | Along one axis add a displacement \(a+b\sin(2\pi x)\). All calibrators at phases \(1/4\) modulo a pixel give identical translation and phase columns. A held phase \(3/4\) depends on \(a-b\). | Sample both phases with the same translation. If translations are private per exposure, vary phases **within** each exposure. Repeated dithers alone need not cause this null. |
| Missing colour and motion | Use an achromatic kernel and proportional training passbands. Two spectral columns collapse to one, and a nonproportional held row is unsafe. At two epochs the differenced positions are \(\Delta t\,\mu_s+a\) per axis. | Supply independent colour information or two calibrated independent rows. Fix drift with independent motions or stationary anchors. Test a third epoch. |
| PSF shift versus registration | Translate a spatially constant pre-pixel PSF by \(d\) and registration by \(-d\). Both translation columns vanish after profiling their PSF counterparts. | Centre the continuous PSF and verify the combined centroid. An external optical reference is required to attribute the shift physically. |
| Common blur and single roll | Use only Gaussian extended sources and free Gaussian PSF covariances. Adding \(C\) to every intrinsic covariance and subtracting \(H_e C H_e^T\) from each PSF leaves images unchanged for linear Jacobians \(H_e\) and positive resulting covariances. | A known point restores the common size scale. Separately tie an anisotropic detector term across rolls. A quarter turn reverses a traceless quadrupole and leaves isotropic blur ambiguous for equal scales. |
| Wings versus diffuse emission | In a common angular frame convolve a base PSF with \(L_h=(1-h)\delta+hG\) and a compact source with \(L_d\) for the same broad normalized kernel \(G\). Exchanging \(h,d\) preserves every image. At \(h=d\) their derivatives coincide. | Fit an independent point with known zero halo through the same response and broad support. Check both solutions even away from equality, where the local Jacobian can have full rank. |
| Sky versus detector | In a uniform linear camera a diffuse constant and independent pedestals have identical span. In affine fields with free planes, sky gradients can disappear too. A fixed detector template coincident with the sky at one pointing is ambiguous. | A shifted or rotated exposure separates a structured detector pattern only if its projected column changes independently. Require an external sky zero for absolute diffuse flux. Test a bright source just outside the patch. |

The following small rank check runs from the lab root with an existing sibling harness environment. The first two designs have a safe training combination and an unsafe held combination. The last profiles an unknown relative log gain against two colour increments for stars with nominal fluxes 1 and 2.

```sh
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
pixi run --manifest-path ../torchsky-harness/pixi.toml --as-is -e test -- python - <<'PY'
import numpy as np

def check(rows, safe, unsafe, nuisance=None):
    a = np.array(rows, dtype=float)
    q = a if nuisance is None else a - nuisance @ np.linalg.pinv(nuisance) @ a
    _, s, vt = np.linalg.svd(q, full_matrices=True)
    tol = np.finfo(float).eps * max(a.shape) * np.linalg.norm(a, 2)
    assert np.count_nonzero(s > tol) == 1
    z = vt[1:].T
    assert np.linalg.norm(q @ z) <= 8 * tol
    assert np.linalg.norm(safe @ z) <= 8 * tol
    assert np.linalg.norm(unsafe @ z) > 0.1
    assert np.linalg.matrix_rank(np.vstack([q, unsafe])) == 2

check([[1, 1], [1, 1]], [1, 1], [1, -1])
check([[1, 2], [2, 4]], [1, 2], [1, 3])
check(np.eye(2), [2, -1], [1, 0], np.array([[1.], [2.]]))
PY
```

**Derivative and integration gates.** Preserve the fixture's original assertions, including affine rank six, fixed and translated baselines, analytic controls, and independently integrated held truth. Compare directional derivatives of the full mean, profiled residual and objective against centred differences over a step sweep. Include a nonzero residual, wavelength-dependent displacement, gain, area, wing and time terms. At smooth interior points retain the existing relative \(10^{-7}\) native derivative and \(2\times10^{-6}\) independent derivative checks for the original geometry case. Use absolute precision for nulls. Check the linear adjoint inner product, uniform illumination, zero flux, edge losses, invalid WCS and explicit rejection of empty support.

Refine sky, pixel, spectral, time and halo integration separately at fixed parameters. Then refit at finer resolution and vary solver tolerances at fixed resolution. On noiseless independent truth predict first-order bias from the whitened truth-minus-model discrepancy \(d\) as \(GJ^+d\). Require recovered contrasts to agree with that prediction within measured higher-order, integration and solve errors. Report maximum and tail errors in noise units and in each contrast. If errors consume the declared budget the fit is numerically unresolved. A falling objective is insufficient.

## 6. What to score and when to advance

Use the [science acceptance plan](../../../torchsky_psf_research_plan.md#science-acceptance-tests) and task 3 protocol. Generate independent truth on development copies before calibration and background estimation wherever possible. Repeat after calibration to isolate attenuation. Change the truth PSF and quadrature relative to the fit, include source shot noise where defined, and retain identical uninjected controls. Preserve assignment, masks, attempts and any injection-induced exclusions. Compare to a local empirical ePSF and applicable specialist at matched input access.

| Quantity | Independent measurement and limit |
|---|---|
| Native prediction | Pool squared held residuals divided by the same frozen variance per pixel and report RMS. Also report signed bias, spatial correlations and tails. If only a foreground-free contrast is supported, apply a fixed linear annihilator to both data and prediction and propagate its covariance. Label this separately. |
| Astrometry | Compare recovered pair vectors at a common epoch to injection truth or independent propagated standards in mas. Report both components, radial error and P90/P99. An absolute orientation and angular scale need external calibration. A centroid estimated with one candidate PSF is a proxy. |
| Photometry | Use injected companion-to-primary ratios, signed flux errors and same-band repeat differences. Report blend total separately if the split is unidentifiable. Use magnitudes only for positive pairs and retain failures. Absolute flux and inter-band colours require calibrated passbands and scale. |
| Diffuse light and halos | On the sky define an aperture-minus-annulus weight \(w\) orthogonal to constant and any unsupported gradient modes. Report \(w^T(\widehat D_{\rm injected}-\widehat D_{\rm base})/(w^TD_{\rm truth})\) at frozen scales with nonzero denominator. Test star-only leakage, encircled energy and off-field wings. Absolute sky and missing halo energy require independent support. |
| Detection and fluctuations | Separate forced measurements from blind completeness at a development-fixed false-positive rate per searched area. Claim fluctuation flux only with independent noise splits, a shared fluctuation covariance model, separate PSF and contaminant controls, and population injections. |

Retain the original 16-draw smoke test. In a separate small synthetic coverage study, preassign one scalar per science family and one joint region per draw. Use 256 independent draws of the full calibration and science realization with a frozen seed list. Compute 68% and 95% coverage counts and exact binomial intervals, signed standardized bias, RMS and catastrophic failures. At 95% the nominal binomial standard error is about 1.36 percentage points. Count missing intervals as failed coverage and show conditional counts too. Size any stronger claim to its required precision. For real data block paired differences by independent template, night or field. Four patch scores within one overlap are descriptive and cannot estimate survey-wide uncertainty.

**Decision.** Before opening any untouched group, freeze a primary comparison, each science tolerance in physical units, numerical error allocation, coverage margins, tail and failure limits, null calibration and cost budget. Absent science tolerances or adequate replication, label the result development only. Advance a gain only if supported predictions improve over the frozen control with a paired interval resolving the gain, while science bias, coverage, difficult subgroups and failure rates meet those limits. Save all attempts and support reasons by detector, role and method, plus rank spectra, uncertainty, seeds, input hashes, CPU/GPU time, memory and I/O. Report losses and unsupported contrasts even when pixel RMS improves. Keep cross-field response transfer a separate experiment.
