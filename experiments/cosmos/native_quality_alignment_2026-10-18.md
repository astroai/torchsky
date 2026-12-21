# Native detector quality alignment — 18 October 2026

CANFAR session **mo2vh35z** completed at **2026-10-18T15:48:47Z** (2 CPU,
8 GB, no GPU). The persisted success marker, full native file SHA-256 identities,
runner/bootstrap/bundle/manifest/transitive-lock hashes and every contingency
denominator were verified after retrieval. The complete machine report is
[native_quality_alignment_2026-10-18.json](native_quality_alignment_2026-10-18.json).

Public Torchfits streamed all **20,971,520 SCI pixel locations** in the same
frozen ACS FLC and NIRCam CAL products as the 15 October inventory. Exact
EXTVER groups, source BITPIX/BSCALE/BZERO and variance-plane layouts were checked.
Two local prefix rows per group and synthetic signed/unsigned DQ and two-tile
counterexamples passed before launch; full detector scans ran on CANFAR.

- ACS EXTVER 1 and 2 each contain 8,388,608 locations. SCI and ERR are finite,
  ERR is positive. Nonzero DQ counts are 867,252 and 858,487; neither chip has
  bit 0 set. No variance-component planes are supplied.
- NIRCam contains 4,194,304 locations. Its SCI, ERR and three variance planes
  have exactly the same **44,347 nonfinite pixels**, matching DQ bit 0
  pixel-for-pixel: both=44,347, condition-only=0, flag-only=0, neither=4,149,957,
  XOR=0 for each plane. This establishes actual alignment, not just equal totals.
- No finite ERR is nonpositive and no finite variance component is negative.
  There are 303,419 nonzero-DQ locations: **259,072 are finite locations carrying
  other flags**, so nonzero DQ cannot be treated as a synonym for nonfinite.

Joint quality-mask patterns and full 2x2 contingencies against DQ-any and every
source-width bit are preserved. All returned condition/flag denominators equal
the full detector count, including tiles where a given flag is absent. The
initial draft omitted such tiles for some bits; root review caught this before
launch, and the fixed two-tile regression passes.

The frozen environment is Python 3.13.14, CPU PyTorch 2.13.0 and Torchfits 1.0.0
under /scratch/src, using the exact previous Linux transitive lock and Pixi
0.81.0. The AstroAI base tag's registry ID was observed; an immutable running
container digest and CPU model were not available. No throughput claim is made.
No Torchsky subject build or source-path injection is needed for this data QA.

**training_ready=false.** This is descriptive bit-position alignment; it does
not establish a science keep/censoring policy, calibrated covariance or uncertainty,
actual DARK-noise parameters, PSF/background/flux accuracy, or science readiness.
MegaCam was not scanned. Processed FLC/CAL products do not validate the raw
single-integrated-read likelihood. Source and result artifacts are preserved in
the harness local-artifacts campaign directory and durable CANFAR project output.
