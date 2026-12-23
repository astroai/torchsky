# Native spectral responses and measurements

Use a fixed spectral response to predict what each instrument measured. Line
fitting can then use the observed pixels or channels with their masks and
noise. Apply a second, conservative response when you need a spectrum on a
shared grid or a standardized cube product.

## Coordinate geometry and values

FITS WCS gives physical coordinates for detector pixels, including fractional
pixels that bound channels. [Spectral axes](spectral-axes.md) explains how to
extract these grids. Keep increasing or decreasing edges in channel order.
An irregular cube can supply its own edges for each sightline while keeping
the `SpectralAxis` as the coordinate description. For a spatially coupled WCS,
evaluate the pixel-edge transform for each tile used in the analysis.

Point samples and bin values have distinct operations. Use
[`plan_spectral_interpolation`](../reference/spectral-response.md#torchsky.spectral_response.plan_spectral_interpolation)
to evaluate point samples, and
[`plan_spectral_rebin`](../reference/spectral-response.md#torchsky.spectral_response.plan_spectral_rebin)
for bin averages or integrals. For a nonlinear change of coordinate, provide
the target edges expressed in the input coordinate and keep the target bin
widths in their output units. For example, a finite wavelength bin at constant
\(F_\lambda\) conserves its integral when rebinned in frequency. An ordinate
such as Jy/beam can also be integrated against velocity to measure a radio line
in Jy/beam times velocity.

## Coverage and covariance

Apply and reuse a plan with one or more leading batch dimensions. Its adjoint
uses the same coefficients. Zero weights contribute zero, including outside
the range. Strict coverage requires all contributing samples to be usable.
Partial coverage returns the available integral contribution and its supported
fraction. Convert to a conditional estimate separately if that is the desired
measurement.

Retain the covariance action after splitting or smoothing measured channels.
One input can contribute to multiple outputs and correlate their errors.
With a noise covariance \(C\) and spectral response \(A\), the output operator
applies \(A C A^{\mathsf{T}}\). Diagonal inverse variance is computed directly
for independent inputs. With a general input covariance, use the propagated
action for downstream integrals or fits.

<!-- docs: run -->
```python
import torch

from torchsky.spectral_measure import integrate_spectral
from torchsky.spectral_response import plan_spectral_rebin

source = torch.tensor([0., 1., 2.])
target = torch.tensor([0., .5, 1.5, 2.])
plan = plan_spectral_rebin(source, target)
rebinned = plan.project(torch.tensor([2., 6.]), ivar=torch.tensor([1., .25]))
result = integrate_spectral(rebinned.values, target, covariance=rebinned.covariance)
assert result.value.item() == 8.0
assert result.variance is not None and result.variance.item() == 5.0
```

## Extraction, resolution, and fits

[`extract_aperture`](../reference/spectral-fit.md#torchsky.spectral_fit.extract_aperture)
accepts a detector array in cross-dispersion and dispersion order. A known
profile gives fixed Horne extraction with inverse-variance weighting. Use
[`fit_spectral_polynomial`](../reference/spectral-fit.md#torchsky.spectral_fit.fit_spectral_polynomial)
to fit trace positions, a dispersion solution, or a continuum in a local
coordinate. For line and template amplitudes, apply the native
[`plan_spectral_lsf`](../reference/spectral-response.md#torchsky.spectral_response.plan_spectral_lsf)
or an instrument resolution matrix to each template before fitting. A banded
plan stores only the tap coefficients and channel indices. Its apply and
adjoint also support complex samples with real coefficients. Use
`gaussian_line_profile` to integrate a normalized line in the actual bins,
including unresolved lines. Shared and per-row templates can be fitted in
batches. Check each fit's `solved` flag before using its coefficients.
Use `search_spectral_templates` to find the best candidate in a large native
template bank before a joint fit. It reports the amplitude, its sampling
variance, and the reduction in the weighted squared residual. Shared
template banks use chunked matrix products across data rows.

Use the `spectral_fit` extra for TorchRegress Huber fits and
[`fit_gaussian_line`](../reference/spectral-fit.md#torchsky.spectral_fit.fit_gaussian_line).
The single-line solver refines a bounded center and width on continuum-subtracted
native samples after applying the instrument response. With Gaussian noise it
profiles the signed line amplitude and reports its variance conditional on
the fitted center and width. Supply component offsets and relative strengths
to refine a tied blend or a radio hyperfine multiplet. Each component shares
the fitted width and contributes its supplied fraction of total line flux.
Fixed linear solves have an exact Torch
implementation. [Native spectroscopy example](../published-examples/native_spectroscopy.py).

Use [`spectral_moments`](../reference/spectral-measure.md#torchsky.spectral_measure.spectral_moments)
for line integrals, centroids and central variance. Choose `sampling="bin"`
for finite-bin moments and `sampling="center"` for discrete channel moments.
In a cube, whole-channel slabs keep native edges and aperture spectra apply
your spatial weights, including any needed solid-angle or beam conversion.
For a per-voxel line map the cube uses the diagonal noise product. For a
correlated aperture or sightline, carry the matrix-free covariance into the
requested integral.

RJ brightness conversion can keep signed Stokes samples. Planck brightness
temperature uses nonnegative radiance. With varying restoring beams, convert
or match the spatial response to the common physical resolution required by
the analysis before mixing channels. `GaussianBeam.matching_kernel` derives
one normalized broadening kernel per input beam from its covariance and a
local pixel Jacobian. For brightness in Jy/beam, express flux in surface
brightness during convolution and convert to the target beam afterward.
[Radio cube example](../published-examples/radio_spectral_cube.py).

## Devices

Construct responses on the same device as their inputs. Reuse shared plans
and group compatible rows to avoid repeated geometry work. Use float64
coordinates on CPU or CUDA where required by channel widths or velocity
accuracy. Float32 coordinates on MPS need a local reference or offsets when
absolute coordinates cannot resolve adjacent channels.
