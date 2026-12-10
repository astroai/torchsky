# TASKS

Handoff log for work driven from the pixels-to-cosmo project (cosmodist,
torchsky, torchregress). Newest first.

## 2026-12-10: angular correlations and clustering redshifts

Done:

- `torchsky.catalogs.clustering`: `angular_pair_counts` (exact weighted pair
  counts in annuli from the zone index, chunked over the left sample, per
  region pair, differentiable in the weights, optional `theta^-p` pair
  weights), `angular_cross_correlation` (Davis-Peebles with randoms of the
  second sample), `angular_auto_correlation` (Landy-Szalay), exact
  leave-one-region-out jackknife, `clustering_redshift`
  (`w_ur / sqrt(dz w_rr)` per reference slice). Guide
  `docs/catalogs/clustering.md`, reference pages, API manifest, changelog.
- Why: cosmodist `plans/2026-12-10-darkglow-nz-everywhere.md` stage 2
  validates the DarkGlow redshift field away from labelled sources with
  clustering redshifts. Angular annuli only, so no fiducial cosmology enters
  (cosmodist AGENTS "Training signals and semi-supervision"). Stage 4 may use
  the weight gradients for a clustering loss.
- Checks: pair counts against a brute-force all-pairs oracle (weights,
  self pairs, separation weights, region pairs), estimators against their
  closed forms, jackknife against recomputation without each region, toy sky
  recovery of slice fractions; docs snippet, integrity, coverage, docstring
  and claims tests (197 passed); ruff default rules, ruff format, compileall;
  `scripts/api_manifest.py` and `scripts/gen_reference.py` regenerated.
  Pixi is not installed in the cloud session, so `pixi run ci-local`,
  `typecheck` and the strict docs build did not run (scratch venv instead).

Next:

- cosmodist stage 2 script: registry sources in held-out COSMOS patches by
  i bin against zensus spec-z slices, randoms from patch footprints and
  masks, shuffled-position null first.

Open questions: none.
