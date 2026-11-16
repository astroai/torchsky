# Changelog

All notable changes to torchsky are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `torchsky.spectral_operator` (experimental): a native per-pixel spectral
  operator on a B-spline in `u = ln(λ/Å)`. `knot_vector` builds a clamped
  knot vector from wavelength windows with target spacings in km/s, with
  neighbouring intervals bounded by `max_ratio`. `bspline_basis` and
  `evaluate_spline` give the sparse local basis and its exact derivatives,
  differentiable in the coefficients and in `u`; NaN coordinates raise under
  every out-of-domain policy. `pixel_response` describes a Gaussian LSF
  convolved with the pixel boxcar, truncated at `n_sigma = 6` and
  renormalised, with an optional pixel mask for ragged batches.
  `native_operator` returns the sparse operator `W` (`m = W c`, with `apply`
  and `adjoint`) for a spline shifted by the rapidity: closed-form on spans
  at least σ/4 long and six-node Gauss–Legendre on shorter ones, accurate
  to about 1e-11 for any σ ≥ 0 and knots finer than the pixels, one entry per
  pixel and basis function under the support. Its `covered` flag marks pixels
  whose support lies inside the knot domain under `outside="zero"`.
  `native_model` builds and applies it, differentiably in the coefficients,
  the rapidity and σ. `kernel_quadrature` and `apply_response` integrate other
  inputs that are smooth on σ-wide panels. `sigma_u_from_wdisp` converts SDSS
  `WDISP`. Coordinates must be float64, so MPS is not supported.
- `torchsky.redshift_scan` (experimental): `profile_scan` computes the profile
  `χ²` of a linear model `Σ a_km G_m(u) T_k(u − l Δu)` at every integer lag
  on a uniform `ln λ` grid. The normal equations come from zero-padded real
  FFT correlations for all lags at once, in float64, and `χ²` is evaluated
  about a reference fit (`"best-constant"`, `"per-lag"` or given
  coefficients) with batched Cholesky. Every lag scores the same pixels
  (`outside="raise"` or `"drop"`). A normal matrix that is not positive
  definite beyond its FFT round-off bound is refused unless `ridge > 0`, with
  `NotPositiveDefiniteError` (a `ValueError` carrying the failing lags).
  `direct_chi2` is the brute-force oracle; `local_minima` and
  `parabolic_minimum` find and refine minima. Only the `M·K` distinct
  correlations are computed, and the normal matrices are assembled, certified
  and factored in lag blocks (about 64 MiB each), so memory no longer grows
  as `lags × P²`. Forward substitution gives `χ²`; back-substitution runs only
  where coefficients are needed. A 16-template, 31k-lag scan takes about
  1.2 GB instead of 6.7 GB, with `χ²` equal to round-off.
- `native_operator(..., return_derivative=True)` also returns `∂m/∂ζ` from the
  same kernel moments (`NativeOperator.zeta_derivative`,
  `apply_zeta_derivative`), so a refinement step needs one build, not two.
- `native_operator(..., layout="band", max_width=None)` returns a
  `BandOperator`: the same values as the default COO layout (bitwise in
  float64; the default is unchanged), stored as `values [R, w]` with an int32
  `start` and `width` per row, `w` being the widest row of the call. Pure
  torch, so it runs under `TORCHSKY_DISABLE_CPP=1`. `apply` and
  `apply_zeta_derivative` gather each row's window; `adjoint(y, per_group=False,
  method="auto")` runs on the band without a transpose: a per-column
  `index_add_` (order-free where a spectrum's starts strictly increase, the
  build-time `strictly_increasing` flag), an output-stationary gather over each
  column's row range (deterministic everywhere, also where starts step back),
  or a flat `scatter` reference. Both are differentiable in their input and in
  the values, including through the checkpointed build. `to_csr()` returns the
  CSR of the COO layout (bitwise-equal products on CPU), `to_csr(padded=True)`
  a `w`-per-row view, and `keep_rows` drops unmodelled pixels. `max_width`
  refuses wider rows instead of clipping the LSF, `N_c ≥ 2³¹` is refused, and
  `band_width_bound(knots, response, *, zeta_total=None, degree=3)` counts each
  row's entries before building: exactly at a given `ζ`, and without `ζ` as a
  bound for every `ζ` (`⌊(Δ + 2nσ)/h⌋ + p + 2` for simple knots, plus the
  multiplicity of repeated interior knots), attained at WDISP 1.6–2.1 px.
  Non-finite inputs differ from the COO layout in one place: `apply` multiplies
  each row's padding slots (zero values) by the coefficients there, so a
  non-finite coefficient inside a row's window but outside its entries
  propagates; `adjoint` ignores pixels without entries (masked rows), as COO
  does.
  On 8 / 32 / 128 real BOSS coadds (47k coefficients, 4 CPU threads on a
  loaded host) `w` was 66 / 73 / 87, equal to the bound; a float32 band takes
  1.26–1.65 MB per coadd (`4w + 8` bytes per pixel) against 3.4–3.5 MB for
  CSR plus its transpose. The one-column band adjoint (13 / 87 / 196 ms) is
  slower than a cached transpose (1.6 / 8 / 24 ms) but needs no 0.15 / 0.8 /
  1.9 s transpose build, so the transpose pays off only after about 10–13
  adjoints per build; with 16 columns it pays off at once.

### Fixed

- `torchsky.spectral_operator`: the derivative of the operator with respect to
  the rapidity was wrong when a pixel edge fell exactly on a knot (the side of
  a tied piece was taken from its end, not its start). Values were unaffected.

## [0.5.0] - 2026-11-03

First stable release. Identical to 0.5.0rc2 apart from the version number;
the changes since 0.5.0rc1 are listed under 0.5.0rc2 below.

## [0.5.0rc2] - 2026-11-03

Second release candidate for 0.5.0. Changes since 0.5.0rc1:

### Added

- `cosmology.lookback_time` and `cosmology.age` (also as `FLRW` methods), and
  `HUBBLE_TIME_GYR`.
- `weighting="energy"` for `synthetic_photometry` and
  `synthetic_photometry_bands`; `vega_spectrum` and `vega_zero_point` from the
  packaged CALSPEC `alpha_lyr_stis_012` spectrum.
- G23, F19 and GCC09 extinction laws (`law="g23"`, `"f19"`, `"gcc09"`). They
  raise outside their calibrated wavelength and R_V ranges.
- `sphere.pixwin` computes the HEALPix pixel window (T and P) for any nside up
  to 8192 and l up to 4·nside, instead of shipping nside 8/16 tables.
- `torchsky.wcs.WCSHeaderWarning` for header interpretations that go beyond
  the literal `CTYPE`.
- API reference for `gaussian_nll` and `poisson_gaussian_nll`.
- Real-data examples: MaNGA IFU cube, Legacy Surveys multi-band field fit,
  Gaia forced photometry against Tractor; the distortions guide uses real
  HST SIP and DECam TPV headers.
- More real-data examples: JWST SMACS 0723 NIRCam coadd checked against the
  MAST mosaic; Legacy Surveys g/r/i/z on sparse HEALPix maps; a MaNGA cube
  rebuilt from fibre spectra; Gaia DR3 Pleiades proper motions in the
  Galactic frame; SFD dust at Gaia positions with G23; SDSS photometric
  redshifts with the experimental encoders; SDSS/GALEX/eFEDS footprint
  algebra with MOCs. TAP and SQL query snapshots are pinned by sha256.

### Changed

- WCS: SIP coefficients without a `-SIP` `CTYPE`, and ambiguous `TAN`+`PV`
  headers, raise `ValueError`. `TAN` with SCAMP `PVi_m` (m ≥ 5) is read as TPV
  with a `WCSHeaderWarning`.
- `observed_altaz` always applies precession; TT−UTC defaults to the built-in
  leap-second table and raises outside it.
- `coadd_healpix` integrates the exact image overlap for HEALPix cells coarser
  than the kernel support, so cells larger than the image no longer drop out.
- HEALPix mapmaking applies the FK5→ICRS frame bias, with
  `CelestialFrameBiasWarning`, instead of treating FK5 as ICRS.
- Planck power-spectrum example: apodised Galactic mask, monopole and dipole
  removal, w₂ normalisation.

### Fixed

- Integer `amin`/`amax` scatters on MPS (MOC normalisation, one-to-one
  crossmatch, connected components, response bit planes) no longer need 64-bit
  Metal atomics, which some Apple GPUs lack ("Failed to create pipeline state
  object"); they reduce in int32 when values fit and on the CPU otherwise.
- Without the compiled extension (and on MPS), `query_disc`, RING
  `query_polygon` and `SphericalPolygon.pixelize` no longer scan every sky
  pixel: a torch quadtree descent selects the same pixels as the native path
  in `O(boundary cells x depth + output)`. A 1.6-arcmin polygon at NSIDE 2^12
  took 38 s and now takes 0.02 s; NSIDE 2^16 takes 0.04 s. RING polygons whose
  centroid lies outside them also no longer scan the full sky with the
  extension.
- `SparseHealpixMap` with `nside_coverage` no longer allocates a dense
  lookup block of `(nside / nside_coverage)**2` values per covered coverage
  cell when that exceeds eight slots per stored pixel; such maps look values
  up by binary search on the sorted pixels. A sparse NSIDE 2^19 coadd needed
  6 GiB per map and ran out of memory on a 10.75 GiB GPU.
- IFU drizzle with `aperture_diameter_arcsec`: spaxels that a fibre misses or
  only touches got rounding-noise weights (~1e-16) that differed between CPU
  and CUDA and switched whole spaxels on or off. Overlap fractions within the
  computation's rounding bound (64 eps) are now zero.
- MPS: moving an MPS tensor to CPU float64/complex128 in one `.to(device,
  dtype)`, `torch.as_tensor` or `.to(other)` call returns zeros in PyTorch
  2.14. Every such conversion in torchsky now moves first and casts on the
  target device; a test keeps fused conversions out of `src/`.
- WCS: TPV `PV1_3`/`PV1_4` are no longer read as `LONPOLE`/`LATPOLE`; DECam
  fields were mirrored about `CRVAL`.
- `spectral_axis_from_header` and `SpectralReader.read_data_cube` read
  `CDi_i` and `PCi_i·CDELTi` and apply `-LOG`, `-F2W`, `-V2W` and grism
  codes through the WCS; unsupported codes raise. MaNGA cubes were truncated
  at 8184 Å instead of 10354 Å.
- `SkyConfig(mode="per_exposure")` works on images no larger than the mesh.
- `Passband.to("mps")` holds the curve in float32 instead of raising.
- `MOC.read_fits` reads IVOA MOC files without `EXTNAME='MOC'` (the table in
  the first extension with `ORDERING='NUNIQ'`, as CDS publishes them); time
  MOCs and non-ICRS coverage raise.
- `build_ifu_cube` and `plan_ifu_cube_response` are vectorised: the same plans
  as before, 780k MaNGA samples in about 10–80 s instead of 30–40 min.
- `IFUObservation.aperture_diameter_arcsec` gives fibre spectra exact circular
  footprints; `drizzle` without a footprint raises for samples with no
  neighbour in their own slice, instead of borrowing one from another slice.
- `IFUSliceWCS.to` works around a PyTorch 2.14 MPS bug where an MPS float32 to
  CPU float64 copy returns zeros.
- Scalar `R_V` and `E(B-V)` in `extinction.a_lambda` are built in the
  wavelength dtype, with no float32 round-trip.
- The Horsehead example draws the MOC boundary its caption describes.
- Coadd weights with interpolation kernels (bicubic, Lanczos, Catmull-Rom,
  Mitchell-Netravali) renormalise the kernel taps that fall off an input image,
  so a constant inverse-variance map keeps its value up to the edge. Lanczos3
  gave up to 1.2× the input inverse variance next to an edge (0.98 instead of
  0.81 in the maps overview), which also over-weighted that exposure in the
  mean. The fix covers `coadd`, `coadd_cube`, `coadd_healpix` and `blot`;
  `inverse_variance` stays the exact variance of the linear estimate.
- `exact_intersection`, `exact_union` and `exact_difference` on polygons, caps
  and multipolygons return a `SphericalBooleanRegion` instead of a
  `NativeApproximateSphericalRegion` whose `area()` raised.
  `SphericalBooleanRegion.area()` is the exact area of polygon combinations,
  clipped from the great-circle edges; caps, boxes and ellipses raise
  `ValueError`. `exact_area()` and native `to_exact` regions use it.
- `SphericalMultiPolygon.area()` counts overlapping members once; it summed
  them. `SphericalCap.area()` returns the analytic cap area.

## [0.5.0rc1] - 2026-11-03

First public release of torchsky: a torch-native astronomy stack for sky
coordinates, geometry, maps, observation operators, scenes, and field models.
FITS file and table I/O is provided by the separate
[`torchfits`](https://github.com/astroai/torchfits) package, a required
dependency.

### Supported lanes
- Python 3.12, 3.13 and 3.14 (full CI suite on each, plus macOS for 3.14).
- PyTorch 2.14; torchfits 1.3.1 or newer.
- CPU, CUDA 13 and newer (PyTorch `cu130`, validated on an NVIDIA H100), and
  Apple MPS.
- Linux x86_64 and macOS 14+ arm64 wheels.

### What torchsky provides
- **WCS** (`torchsky.wcs`): FITS WCS for celestial, spectral, and time axes with
  every standard projection, SIP, TPV, TNX/ZPX, paper-IV lookup tables, `-TAB`
  axes, exact Jacobians, footprints, and astrometric fitting; batched,
  differentiable, and device-aware.
- **Coordinates** (`torchsky.coords`): `CatalogState` with proper motion,
  parallax, radial velocity, and epochs; geometric frame conversion; observed
  place (ERFA Earth ephemeris, aberration, light deflection, refraction)
  through explicit `EarthOrientation` and `Site`.
- **Sphere** (`torchsky.sphere`): HEALPix pixelization (RING and NEST),
  queries that descend the quadtree, spherical regions, MOC and sparse maps,
  spherical harmonic transforms (scalar and spin) with `lmax` up to
  `3*nside-1`, and a healpy-shaped `torchsky.sphere.compat` namespace.
- **Catalogs** (`torchsky.catalogs`): sky-indexed cone search and crossmatch with
  `best1`, `best2`, `mutual`, `symmetric`, and `all` modes, per-row errors,
  `join_rows`, exact matching, self-matching groups, and multi-catalog
  matching, with exact pair-set parity with STILTS on Gaia DR3 x 2MASS x AllWISE.
- **Mapmaking** (`torchsky.map`): planned resampling and coaddition (Lanczos,
  bilinear, nearest, exact square drizzle), weights, masks, DQ and variance
  propagation, automatic memory-budget tiling, HEALPix maps, and IFU cubes
  (`coadd_cube`) with flux-conserving spectral rebinning.
- **Spectra and photometry**: spectral axes, relativistic Doppler shifts,
  passbands and synthetic photometry, dust extinction laws, and differentiable
  FLRW cosmology.
- **Scenes and fields** (`torchsky.scene`, `torchsky.field`): observation
  operators, source-catalog scenes, continuous field models, chromatic PSF
  fields, and fitting; the native response and likelihood layer is experimental.
- **ML and tooling**: `torchsky.transforms` and `torchsky.encoders`, the
  `torchsky` command line, and `torchsky.viz` all-sky figures
  (`plot_healpix_sky`, `plot_sky_grid`) on Mollweide, Aitoff, Hammer, and polar
  projections.
- The package ships `py.typed`.

### Highlights
- 135 JWST/NIRCam exposures (566 Mpix) coadded onto a 5025 x 5025 grid: Lanczos-3
  in 221 s on CPU and 65 s on a GPU slice; exact drizzle in 149 s on CPU and
  148 s on GPU. Drizzle output matches STScI drizzle to better than 2e-6 sigma.
- A 280-CCD CFHT/MegaCam tile coadd onto 10k x 10k pixels in 711 s on CPU and
  660 s on a GPU slice with automatic tiling and no out-of-memory failures.
- SIP forward, inverse, and Jacobian use nested Horner evaluation (JWST order-5
  SIP, 4 M points: distort 15x and Newton inverse 4x faster than a power stack).
- Observed place agrees with `erfa.atco13` to 0.012 mas.

Measurement environments and full tables are on the
[Performance highlights](../performance/highlights.md) page.

### Known limitations
- The native response/likelihood layer and `torchsky.map.solvers` are
  experimental and do not establish calibrated real-sky response.
- On a 5025 x 5025 grid, CPU Lanczos-3 is slower than SWarp; the GPU run is
  faster.
- MPS float32 cannot reach half a pixel on very fine WCS grids; a
  `PrecisionWarning` is raised.
- Resampling between FK5 (J2000) and ICRS emits `CelestialFrameBiasWarning`
  (about 20-30 mas); set `RADESYS = 'ICRS'` on headers solved against Gaia.
- Irregular spectral axes in `coadd_cube` use index-space interpolation with a
  recorded bias envelope.

torchsky continues the sky-geometry part of torchfits ≤ 0.3.1; see the torchfits changelog for earlier history.
