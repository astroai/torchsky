# PSF and OneSky handoff · 14 December 2026

**Private. Read this one page first.** The shared objective is accurate inference about the sky from native observations, from low-count video to wide-field mosaics. The immediate question is whether a common sky and a separately calibrated instrument can predict unseen pixels, positions, fluxes and diffuse light across visits. The latest archive experiments transfer corrections between **different fields**. They do not yet demonstrate a simultaneous fit of one real field through several cameras.

**The PSF programme has a standing goal of its own.** Develop state-of-the-art PSF modelling, building, application and fitting in Torchsky across wavelengths and observing regimes. Verify it in torchsky-harness with independent truth and strong applicable software, and track the evidence and remaining gaps by regime. [Full PSF programme goal](NEXT.md#standing-psf-programme-goal)

## Current next work

Use the [next-round plan](NEXT_ROUND.md) for the current work order and Sol/Astra assignments. Start with the actual common-footprint check and the identifiable two-instrument operator. The geometry fixture, renderer crossover, and same-detector real-data comparisons are now available as controls.

## Original starting sequence

1. In the private lab, extend [the small two-instrument fit](../test2_solver/fit_response.py) to jointly recover shared positions and relative geometry. Use independently integrated truth, known sky and geometry controls, different dithers, rolls, sampling, masks and wings. Verify the gauge and the rank of the profiled fit **before** adding neural capacity. [Model and first test](MODEL.md) and [ordered acceptance criteria](NEXT.md).
2. In the harness, reproduce the M92 renderer reversal on development data. Cross the renderer used to **learn** a correction with the renderer used to **apply** it. Refit positions iteratively and measure failures on every attempted star. Freeze the design before scoring new visits. Keep the previous result intact.
3. Only then scale to new nights and instruments. Test same-sky transfer separately from transfer of the instrument model between fields. Use CANFAR for large or real-data work. Full mosaics mean every active detector.

## What changes the decision

- **Geometry matters.** WIRCam H paired repeats improved from 43.00 to 35.67 mmag and from 0.08446 to 0.07792 pixel with relative calibration and pixel phase. The background-map choice moved stellar repeatability very little with a free local sky. These are same-night repeats.
- **Keep diffuse light and the tails in the score.** Protected WIRCam background estimates beat Nebuliser plus repeats at the median, 7.75 vs 8.66 ADU. They lose at P90 and P99. Ground-camera transfer helped JWST M92 median flux repeatability on bicubic templates, 21.00 → 11.89 mmag, and hurt on integrated templates, 11.19 → 23.27 mmag. Only 278 stars survived the strict comparison. One visit, now inspected.
- **No general win.** DECam r on 61 active chips gave 45.73 vs Piff 45.84 vs PSFEx 47.01 mmag RMS. The Piff comparison is inconclusive. Better pixels can coexist with worse science. The formal harness audit counts 22 scored tracks, 127 missing, zero invalid. No broad state-of-the-art claim is warranted.

## Read selectively

| Need | Open |
|---|---|
| Scientific results, losses, trial sizes and limits by regime | [Findings](EXPERIMENTS.md) |
| Sky, instrument, effective PSF, identifiability and methods already in code | [Model](MODEL.md) |
| Concrete next implementation and experiment gates | [Next](NEXT.md) |
| Working trees, paths, CANFAR and reproducible checks | [State](STATE.md) |
| Every saved PSF study in this date range | [94 entries](EVIDENCE.md) · [file hashes](files.sha256) |
| Which peers actually have paired products | [91 case–tool pairs](COMPARISONS.md) · [149 tracks](tracks.json) |

All three checkouts have uncommitted work. A clean clone loses important pieces. Keep the lab private, reusable primitives in Torchsky and comparators in torchsky-harness. Check current files and AGENTS.md. Preserve concurrent edits. The handoff itself schedules no jobs or pushes.

## Fresh-session prompt

> Resume the PSF and OneSky work from /Users/fabbros/src/astroai/torchsky-lab/experiments/onesky_v7/psf_handoff_20261214/START_HERE.md and follow NEXT_ROUND.md. Check the live trees and the existing geometry fixture. Preserve the frozen comparisons, keep the OneSky work private, and use the harness for reproducible held-out science scores. Start with the detector-footprint and identifiability tasks before planning a larger run.
