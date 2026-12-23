# Evaluation Protocol v2 (`onesky.md` §§2.3, 2.7, 2.17, 11.1)

Shared, catalogue-free scoring contract for multi-instrument, full-detector-and-wider One Sky evaluations.
Replaces protocol v1 (which held out exposures rather than visits, had only two sets, omitted header audits,
and lacked native data-space log-density scoring for counts and visibilities).

## Design Rules

1. **Read headers before building splits or scoring (`audit_headers.py`).**
   Every exposure's readout pattern, `NGROUPS`, `NINTS`, `EFFEXPTM`, `VISIT_ID`, `PA_V3`, `EXPSTART`, `BUNIT`,
   `PIXAR_SR`, `PHOTMJSR`, detector shape, and flagged-pixel fraction are read via public `torchfits` APIs
   (never `astropy.io.fits`). Mixed readout modes (such as 2-read vs 5-read ramps) and surface-brightness vs
   count units are recorded in the manifest before any split is drawn.

2. **Three disjoint sets + nested three-fold measurement split (`make_splits_v2.py`).**
   - `train`: joint fit of sky, instruments, latents, detector, and noise.
   - `tune`: hyperparameters never fitted on training data ($k_\sigma$, predictor trusts and bounds, model-error
     floor, amplitude penalties, number of latents).
   - `untouched`: final score and calibrated intervals, with the declared exchangeable unit.
   - **Exchangeable unit:** whole **visit** wherever a `(instrument, filter)` stratum has enough visits to
     populate all three sets ($\ge 5$ visits by default). Where a field has too few visits (e.g., SMACS NIRCam
     has 1 visit and 9 dither positions; LMC F090W has 3 visits), the unit falls back to `dither_position` and
     the split JSON explicitly flags `"unit_kind": "dither_position"` so visit-to-visit claims are never made
     from it.
   - **Readout stratification:** units are stratified by readout mode (`READPATT/NGROUPS`) so unflagged 2-read
     exposures cannot silently dominate the held-out set (as occurred in LMC v1, where 18 of 20 held-out
     exposures were 2-read).
   - **Nested measurement folds (`fold_A`, `fold_B`, `fold_C`)** partition `train` for `onesky.md` §2.17,
     assigning `fold_A` and `fold_B` to maximize roll (`PA_V3`) and dither separation so their spatial windows
     differ.

3. **One score for every kind of instrument, in its own data space (`score_v2.py`).**
   - `gaussian_image`: calibrated imaging/spectrograph pixels with model or protocol variance $V_i$.
   - `poisson_counts`: X-ray / far-UV event counts, scored by exact Poisson log-density and exact Poisson
     expected $\chi^2/N$ variance (never applying a Gaussian $\sigma$ rare-event cut).
   - `complex_visibility`: radio interferometer visibilities, supporting full $2\times 2$ real/imaginary
     covariance blocks (including the non-circular $\mathrm{Re}\,\mu^2, \mathrm{Im}\,\mu^2$ self-noise terms).
   - **Every table names its metric.** Primary metric: mean predictive log-density `mean_lpd` (nats/datum,
     higher is better) and paired `delta_lpd` against a named reference. Alongside it: reduced $\chi^2/N$ with
     its **model-derived** expectation $\mathbb{E}[\chi^2/N] \pm \mathrm{SD}(\chi^2/N)$ under the assumed $p_e$,
     pull NMAD, median squared pull, outlier fraction, error-model-free fractional residual RMS on bright classes,
     and disjoint-unit residual cross-power by angular frequency bin.

4. **Model/reference-defined brightness classes and rare-event quarantine.**
   - Brightness classes (`<1`, `1-5`, `5-20`, `20-50`, `50-200`, `>200`, `headline >= 5`) are defined strictly
     on one frozen common reference prediction (`m_ref`: official mosaic or frozen fit — never `data / err`).
   - On detectors whose $p_e$ carries a rare-event tail (e.g., 2-read cosmic-ray hits), pixels where data are
     bright above median ($> T\sigma_{\rm ref}$) and the frozen reference holds no light ($< F$ of data above
     median) are reported in a separate `rare_events` stratum per readout mode, with sensitivity checked across
     $(T, F)$.

5. **Bootstrap over exchangeable units and seed-range gate.**
   - 68% paired intervals are bootstrapped over the declared exchangeable unit (`visit` or flagged
     `dither_position`), never over pixels.
   - `summarize_seeds` reports the seed spread across $\ge 2$ fits and refuses to declare a difference when
     $|\Delta| \le \text{seed\_range}$.
