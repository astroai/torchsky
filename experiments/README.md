# Experiments

Research code under test. Nothing here is part of the `torchsky` package: it is
not installed, not in the sdist, not in the API manifest and not run by the main
test suite. Names and results may change without notice.

Work that proves itself is rebuilt as a module of `torchsky.experimental`, and
promoted from there (see `src/torchsky/experimental/__init__.py`).

## `onesky_v7`

One sky fitted to many exposures and instruments, with learned rest-frame
spectra, and a self-supervised track beside it.

| Directory | Contents | Rebuilt in torchsky |
|---|---|---|
| `protocol_v2` | Header audit, train/tune/untouched splits, scorer | |
| `test1_f6` | Free-form PSF renderer | `torchsky.experimental.render` |
| `test2_solver` | Stage One solver, torchsky bridge, geometry and response fits, identifiability | `torchsky.experimental.scene_fit` (solver only) |
| `test3_spectra` | Rest-frame spectra: frozen templates and learned, with spec-z anchors | |
| `test4_predictor`, `test5_depth_resolution`, `test6_measurement`, `test7_multi_instrument` | Cross-scale predictor, depth and resolution, measurement of record, interferometer / X-ray / polarization operators | |
| `stage_s1_bridge` | Scoring v3 and v7 fits on the same pixels | |
| `stage_s2_union` | SMACS 0723 and NEP runs: SPHEREx alone (track A), JWST + HST imaging (track B) | |
| `stage_s3_multiphysics` | SMACS 0723 from X-ray to millimetre | |
| `ssl_track` | Self-supervised encoders on wide-survey coadds | |

The modules import each other by file name, so keep the directories side by
side. The `run_*.sh` launchers are for CANFAR and expect data under `/arc`.
Tests that need local sample data look for it at the author's paths; most skip
without it.

Comments that cite `ROADMAP_AND_HANDOFF.md` or `psf_handoff_20261214` refer to
working notes that are not in this repository.

```bash
PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 pixi run -e test -- pytest -n 2 -q experiments/onesky_v7
```
