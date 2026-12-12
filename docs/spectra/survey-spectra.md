# Streaming survey spectra

Produce batches from a lazy archive reader or a partitioned source catalog.
Use a shared edge vector for sources on the same grid. For different native
grids, group packed rows by length and keep their original source identifiers.
Budget reader blocks, emitted tensors, transfers, and operation workspace.
Keep the outputs partitioned by the source selection and calibration release.

<!-- docs: run -->
```python
import torch

from torchsky.spectral_batch import SpectralBatch, iter_spectral_batches
from torchsky.spectral_response import plan_spectral_rebin

edges = torch.arange(5.)
block = SpectralBatch(torch.ones(10, 4), edges, source_ids=torch.arange(10))
plan = plan_spectral_rebin(edges, edges[::2], output_kind="integral")
total = 0
for batch in iter_spectral_batches([block], max_bytes=128, workspace_bytes_per_row=8):
    assert plan.apply(batch.values).sum().item() == 4 * batch.values.shape[0]
    total += batch.values.shape[0]
assert total == 10
```

For many medium-resolution spectra, group by arm, grid, and resolution
topology. Keep the observed data on its native grid for the likelihood. For
billions of low-resolution inputs, reuse the response across compatible
batches and write derived results incrementally. Partition cubes spatially
and use a spectral halo where line convolution needs neighbor channels.
Process very long echelle data by native order or line window. Each path can
reuse the same response, mask, and uncertainty contracts.

## Gaia spectra

Use the `gaia_xp` extra to evaluate the calibration basis from TorchGaiaXP.
[`read_gaia_xp_fits`](../reference/spectral-survey.md#torchsky.spectral_survey.read_gaia_xp_fits)
loads coefficient products with TorchFITS. Supply their data release and use
the applicable basis and covariance action. The in-memory adapters accept
native mean or epoch BP/RP representations and sampled RVS arrays. Preserve
source/transit identifiers, time scale, and spectral frame through downstream
joins and transformations. The bundled TorchGaiaXP 0.3.0 assets cover DR3.
Use the released DR4 schema and calibration assets to validate DR4 production
workflows. [Gaia DR4 mission summary](https://gaia.obspm.fr/la-mission/les-resultats/article/gaia-dr4-2-decembre-2026).

## SPHEREx spectral images

[`read_spherex_exposure`](../reference/spectral-survey.md#torchsky.spectral_survey.read_spherex_exposure)
reads DR1/QR3 spectral image MEFs and archive cutouts with TorchFITS. Supply the
matching `CWAVE` and `CBAND` calibration product for science-grade per-pixel
wavelength and bandwidth. The alternate `W` WCS in the image provides the
coarser visualization pair. Use the calibrated transmission curves with the
ePSF for a native image response. The raw zodiacal plane, flags, and variances
remain available to the model. [IRSA SPHEREx products](https://caltech-ipac.github.io/spherex-archive-documentation/spherex-data-products/).

Use `SpherexEPSF.nearest_zone` with the source position in full-frame detector
coordinates. In that zone, `SpherexEPSF.sample` interpolates the effective
response at native pixel-center offsets from the source. It preserves the
stamp normalization and can supply a spatial profile to a forced fit.
[IRSA ePSF tutorial](https://caltech-ipac.github.io/irsa-tutorials/spherex-psf/).

Given release-specific throughput, call `exposure.source_operator` with
source positions in the cutout, wavelength nodes, and integration weights.
The bandpass callable receives each node alongside the pixel CWAVE and CBAND,
all in Ångström. It supplies the calibrated response weights. The resulting
native observation operator maps sampled source spectra to the image pixels
and has a matching adjoint. Use the same source spectra with each registered
visit and retain the visit's own response, flags, variance, and background.
The compact ePSF support keeps source interactions local.

Run the [streaming example](../published-examples/stream_survey_spectra.py)
with `--spherex /path/to/exposure.fits --calibration /path/to/spectral-wcs.fits`
to inspect a local calibrated exposure. Add `--inject-sources` on a small
cutout to recover two overlapping artificial sources using a known
triangular control response.
