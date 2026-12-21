"""Gaia native coefficient and sampled products for the survey boundary."""

from __future__ import annotations

import os
from dataclasses import dataclass
from importlib import import_module
from typing import Any, Literal

import torch
import torchfits
from torch import Tensor

from .device import _to, resolve_device


def _gaia_backend() -> Any:
    try:
        return import_module("torchgaiaxp")
    except ModuleNotFoundError as error:
        if error.name != "torchgaiaxp":
            raise
        raise ImportError("Gaia XP calibration requires torchgaiaxp>=0.3.0") from error


@dataclass(frozen=True, slots=True)
class GaiaXPProjection:
    """Externally calibrated XP samples in W m⁻² nm⁻¹ with correlated noise.

    The factor has shape ``(sources, samples, factors)`` and represents the
    sampling covariance as ``factor @ factor.mT``. NaN factor rows identify
    unsupported coordinates or unavailable uncertainty.
    """

    wavelength_nm: Tensor
    flux: Tensor
    valid: Tensor
    factor: Tensor | None

    def apply_covariance(self, values: Tensor) -> Tensor:
        """Apply the covariance matrix with unavailable rows and columns zeroed."""
        if self.factor is None:
            raise ValueError("XP coefficient uncertainties were unavailable")
        if values.shape != self.flux.shape or values.device != self.flux.device:
            raise ValueError(
                "values must match the shape and device of the projected flux"
            )
        if not values.is_floating_point():
            raise ValueError("covariance values must be floating point")
        known = torch.isfinite(self.factor).all(dim=-1)
        dtype = torch.promote_types(self.factor.dtype, values.dtype)
        factor = torch.where(known[..., None], self.factor, 0.0).to(dtype)
        values = torch.where(known, values, 0.0).to(dtype).unsqueeze(-1)
        return (factor @ (factor.mT @ values)).squeeze(-1)


@dataclass(frozen=True, slots=True)
class GaiaXPCoefficients:
    """Gaia mean XP in native BP/RP coefficient space.

    Tensors have shape ``(sources, 2, max_bases)`` with BP followed by RP.
    False entries of ``valid`` are padded, truncated, or from absent bands.
    The archive solution and basis identifiers are retained when supplied.
    """

    coefficients: Tensor
    valid: Tensor
    errors: Tensor | None
    correlations: Tensor | None
    source_id: Tensor | None
    solution_id: Tensor | None
    basis_function_id: Tensor | None
    n_parameters: Tensor | None
    n_relevant: Tensor | None
    release: str
    basis_type: str
    torchgaiaxp_version: str

    def _correlation(self) -> Tensor | None:
        if self.correlations is None:
            return None
        n_bases = self.coefficients.shape[-1]
        corr = _gaia_backend().unpack_correlations(self.correlations, n_bases)
        support = self.valid.unsqueeze(-1) & self.valid.unsqueeze(-2)
        return torch.where(support, corr, 0.0) + torch.diag_embed(
            (~self.valid).to(corr.dtype)
        )

    def coefficient_covariance(self) -> Tensor | None:
        """Return independent BP/RP blocks of formal coefficient covariance."""
        if self.errors is None:
            return None
        errors = torch.where(self.valid, self.errors, 0.0)
        errors = torch.where((errors >= 0) & torch.isfinite(errors), errors, torch.nan)
        corr = self._correlation()
        if corr is None:
            return torch.diag_embed(errors.square())
        support = self.valid.unsqueeze(-1) & self.valid.unsqueeze(-2)
        cov = errors.unsqueeze(-1) * corr * errors.unsqueeze(-2)
        return torch.where(support, cov, 0.0)

    def sample(
        self, wavelength_nm: Tensor, *, uncertainty: bool = True
    ) -> GaiaXPProjection:
        """Evaluate TorchGaiaXP's versioned absolute design on a shared grid."""
        resolve_device(None, self.coefficients, wavelength_nm)
        if (
            wavelength_nm.ndim != 1
            or wavelength_nm.numel() == 0
            or not wavelength_nm.is_floating_point()
        ):
            raise ValueError("wavelength_nm must be a nonempty real floating vector")
        if not bool((torch.isfinite(wavelength_nm) & (wavelength_nm > 0)).all()):
            raise ValueError("wavelength_nm must be finite and positive")
        backend = _gaia_backend()
        wave = wavelength_nm.to(self.coefficients.dtype)
        design = backend.XPDesign.absolute(
            wave, release=self.release, basis_type=self.basis_type
        )
        size = int(design.design.shape[-1])
        if bool(self.valid[..., size:].any()):
            raise ValueError(
                "active Gaia XP coefficients exceed the release calibration basis size"
            )

        def resize(vector: Tensor) -> Tensor:
            vector = vector[..., :size]
            return torch.nn.functional.pad(vector, (0, size - vector.shape[-1]))

        coefficients = resize(torch.where(self.valid, self.coefficients, 0.0))
        present = self.valid.any(dim=-1)
        coefficients = torch.where(present.unsqueeze(-1), coefficients, torch.nan)
        errors = corr = None
        if uncertainty and self.errors is not None:
            known = (
                (torch.isfinite(self.errors) & (self.errors >= 0)) | ~self.valid
            ).all(dim=-1)
            errors = resize(
                torch.where(self.valid & known[..., None], self.errors, 0.0)
            )
            native_corr = self._correlation()
            if native_corr is not None:
                known = known & torch.isfinite(native_corr).all(dim=(-2, -1))
                native_corr = native_corr[..., :size, :size]
                padding = size - native_corr.shape[-1]
                corr = torch.nn.functional.pad(
                    torch.nan_to_num(native_corr), (0, padding, 0, padding)
                )
                diagonal = (
                    torch.arange(size, device=corr.device) >= native_corr.shape[-1]
                ).to(corr.dtype)
                corr = corr + torch.diag(diagonal)
        spectra = backend.XPSpectra(
            coefficients=coefficients,
            errors=errors,
            correlations=corr,
            release=self.release,
            basis_type=self.basis_type,
        )
        evaluation = spectra.evaluate_design(design, factor=uncertainty)
        ranges = [backend.wl_range(band, release=self.release) for band in ("bp", "rp")]
        limits = wave.new_tensor(ranges)
        supported = (wave >= limits[:, :1]) & (wave <= limits[:, 1:])
        valid = (present[..., None] & supported).any(dim=-2)
        valid = valid & torch.isfinite(evaluation.flux)
        factor = evaluation.factor
        if factor is not None:
            known_samples = valid
            if errors is not None:
                known_samples = valid & (known | ~present).all(dim=-1)[:, None]
            factor = torch.where(known_samples[..., None], factor, torch.nan)
        return GaiaXPProjection(
            wave, torch.where(valid, evaluation.flux, torch.nan), valid, factor
        )


def adapt_gaia_xp(spectra: Any) -> GaiaXPCoefficients:
    """Adapt a TorchGaiaXP XPSpectra tensor batch while preserving its archive metadata."""
    backend = _gaia_backend()
    if not isinstance(spectra, backend.XPSpectra):
        raise TypeError("spectra must be a torchgaiaxp.XPSpectra batch")
    coef = spectra.coefficients
    if (
        coef.ndim != 3
        or coef.shape[1] != 2
        or coef.shape[2] < 1
        or not coef.is_floating_point()
    ):
        raise ValueError(
            "Gaia XP coefficients must have floating shape (sources, 2, bases)"
        )
    size = coef.shape[-1]
    count = spectra.n_parameters
    if count is None:
        count = torch.full(coef.shape[:2], size, dtype=torch.int64, device=coef.device)
    else:
        if (
            count.shape != coef.shape[:2]
            or count.is_floating_point()
            or count.is_complex()
        ):
            raise ValueError("n_parameters must be integer counts per source and band")
        if not bool(((count >= 0) & (count <= size)).all()):
            raise ValueError(
                "n_parameters must be within the stored Gaia XP basis width"
            )
    resolve_device(None, coef, count, spectra.errors, spectra.correlations)
    if spectra.truncation and spectra.n_relevant is not None:
        resolve_device(None, coef, spectra.n_relevant)
        if spectra.n_relevant.shape != coef.shape[:2]:
            raise ValueError("n_relevant must be supplied per source and band")
        count = torch.where(
            spectra.n_relevant > 0, count.minimum(spectra.n_relevant), count
        )
    valid = torch.arange(size, device=coef.device) < count.unsqueeze(-1)
    valid = valid & (torch.isfinite(coef) | ~valid).all(dim=-1, keepdim=True)
    if spectra.errors is not None and spectra.errors.shape != coef.shape:
        raise ValueError("Gaia XP coefficient errors must match the coefficients")
    return GaiaXPCoefficients(
        coef,
        valid,
        spectra.errors,
        spectra.correlations,
        spectra.source_id,
        spectra.solution_id,
        spectra.basis_function_id,
        spectra.n_parameters,
        spectra.n_relevant,
        spectra.release,
        spectra.basis_type,
        backend.__version__,
    )


def read_gaia_xp_fits(
    path: str | os.PathLike[str],
    *,
    release: str,
    hdu: int | str = 1,
    where: str | None = None,
    device: str | torch.device = "cpu",
) -> GaiaXPCoefficients:
    """Read a Gaia mean XP FITS table through TorchFITS and TorchGaiaXP.

    This delegates archive column and release interpretation to TorchGaiaXP's
    public FITS reader, which uses the required TorchFITS dependency. One file
    or row selection is materialized. Use ``adapt_gaia_xp`` for supplied
    batches from a streaming reader.
    """
    backend = _gaia_backend()
    reader = import_module("torchgaiaxp.io")
    path = os.fspath(path)
    batch = reader.read_fits(path, hdu=hdu, where=where)
    if batch.solution_id is not None:
        # TorchGaiaXP 0.3.0 routes this archive column through float64. The
        # original int64 column is required to distinguish adjacent IDs.
        header = torchfits.read_header(path, hdu)
        names = {
            name.lower(): name
            for index in range(1, int(header.get("TFIELDS", 0)) + 1)
            if (name := str(header[f"TTYPE{index}"]).strip())
        }
        id_columns = [names[key] for key in ("source_id", "solution_id")]
        raw_ids = torchfits.table.read(path, hdu=hdu, columns=id_columns, where=where)
        sources = raw_ids[id_columns[0]].to_numpy(zero_copy_only=False)
        solutions = raw_ids[id_columns[1]].to_numpy(zero_copy_only=False)
        if (
            sources.shape != batch.source_id.shape
            or not (sources == batch.source_id).all()
            or solutions.dtype.kind != "i"
        ):
            raise ValueError(
                "Gaia XP FITS identifiers must match the selected rows and use signed integers"
            )
        batch.solution_id = solutions
    torch_device = torch.device(device)
    dtype = torch.float32 if torch_device.type == "mps" else torch.float64
    return adapt_gaia_xp(
        backend.XPSpectra.from_batch(
            batch, device=torch_device, dtype=dtype, release=release
        )
    )


@dataclass(frozen=True, slots=True)
class GaiaSampledSpectra:
    """Sampled Gaia spectra with native coordinates and aligned archive metadata.

    Flux, coordinates, validity and optional marginal variance share a shape,
    with spectral samples on the trailing axis. The provided variance is the
    square of the archive's per-sample error. Any unknown inter-sample
    covariance remains unspecified.
    """

    coordinates: Tensor
    flux: Tensor
    variance: Tensor | None
    valid: Tensor
    release: str
    instrument: Literal["XP", "RVS"]
    coordinate_type: Literal["wavelength", "pseudo_wavelength"]
    coordinate_unit: str
    flux_unit: str
    spectral_frame: str | None
    source_id: Tensor | None
    solution_id: Tensor | None
    transit_id: Tensor | None = None
    time: Tensor | None = None
    time_scale: str | None = None
    ccd_proc_flags: Tensor | None = None
    ccd_info_flags: Tensor | None = None


def adapt_gaia_xp_epochs(
    epochs: Any,
    *,
    flux_unit: str,
    time_scale: str | None = None,
    solution_id: Tensor | None = None,
    exclude_proc_bits: int = 0,
) -> GaiaSampledSpectra:
    """Adapt backend XP epoch tensors on native pseudo-wavelengths.

    Coordinates follow TorchGaiaXP's shared, per-transit or per-band grid
    contract. Supply the actual archive flux unit and time scale. Processing
    flag bits are selected explicitly, with no processing bit rejection by
    default. Sample and quality masks supplied with the batch are retained.
    This adapter consumes normalized backend tensors and assumes no FITS or
    archive schema for unpublished products.
    """
    backend = _gaia_backend()
    if not isinstance(epochs, backend.XPEpochSpectra):
        raise TypeError("epochs must be a torchgaiaxp.XPEpochSpectra batch")
    if not flux_unit.strip() or (epochs.time is not None and not time_scale):
        raise ValueError(
            "supply the archive flux unit and time scale for epoch spectra"
        )
    if type(exclude_proc_bits) is not int or exclude_proc_bits < 0:
        raise ValueError("exclude_proc_bits must be a nonnegative integer bitmap")
    flux, grid, errors = epochs.flux, epochs.grid, epochs.errors
    if flux.ndim not in {2, 3} or (flux.ndim == 3 and flux.shape[1] != 2):
        raise ValueError(
            "epoch flux must have shape (transits, samples) or (transits, 2, samples)"
        )
    resolve_device(
        None, flux, grid, errors, epochs.source_id, epochs.time, epochs.transit_id
    )
    if flux.ndim == 3 and grid.ndim == 2:
        grid = grid.unsqueeze(-2)
    if grid.shape[-1:] != flux.shape[-1:]:
        raise ValueError("epoch grid and flux must have the same spectral length")
    grid = torch.broadcast_to(grid, flux.shape)
    valid = epochs.valid_mask(exclude_proc_bits=exclude_proc_bits) & torch.isfinite(
        grid
    )
    return GaiaSampledSpectra(
        grid,
        flux,
        None if errors is None else errors.square(),
        valid,
        epochs.release,
        "XP",
        "pseudo_wavelength",
        "pixel",
        flux_unit,
        None,
        epochs.source_id,
        solution_id,
        epochs.transit_id,
        epochs.time,
        time_scale,
        epochs.ccd_proc_flags,
        epochs.ccd_info_flags,
    )


def adapt_gaia_rvs(
    wavelength_nm: Tensor,
    flux: Tensor,
    errors: Tensor,
    *,
    release: str,
    spectral_frame: str,
    flux_unit: str,
    source_id: Tensor | None = None,
    solution_id: Tensor | None = None,
    transit_id: Tensor | None = None,
    time: Tensor | None = None,
    time_scale: str | None = None,
    mask: Tensor | None = None,
) -> GaiaSampledSpectra:
    """Adapt wavelength-calibrated RVS arrays without assuming an archive schema.

    One-dimensional or batched spectra accept a shared or per-row wavelength
    grid in nm. Grid coordinates increase along each row. Supply the reference
    frame, flux unit, and time scale accompanying the transit metadata.
    """
    resolve_device(
        None,
        wavelength_nm,
        flux,
        errors,
        source_id,
        solution_id,
        transit_id,
        time,
        mask,
    )
    if not all(tensor.is_floating_point() for tensor in (wavelength_nm, flux, errors)):
        raise ValueError("Gaia RVS coordinates, flux and errors must be floating point")
    if not 1 <= flux.ndim <= 2 or flux.numel() == 0 or flux.shape != errors.shape:
        raise ValueError(
            "Gaia RVS flux and errors must be matching nonempty 1D or 2D tensors"
        )
    if not (release.strip() and spectral_frame.strip() and flux_unit.strip()) or (
        time is not None and not time_scale
    ):
        raise ValueError(
            "RVS release, spectral frame, flux unit and applicable time scale are required"
        )
    if wavelength_nm.shape[-1:] != flux.shape[-1:]:
        raise ValueError("Gaia RVS grid and flux must have the same spectral length")
    wave = torch.broadcast_to(wavelength_nm, flux.shape)
    if not bool((torch.isfinite(wave) & (wave > 0)).all()) or not bool(
        (wave.diff(dim=-1) > 0).all()
    ):
        raise ValueError(
            "Gaia RVS wavelength rows must be finite, positive and ascending"
        )
    valid = torch.isfinite(flux) & torch.isfinite(errors) & (errors > 0)
    if mask is not None:
        if mask.dtype != torch.bool:
            raise ValueError("Gaia RVS mask must be Boolean")
        valid = valid & torch.broadcast_to(mask, flux.shape)
    return GaiaSampledSpectra(
        wave,
        flux,
        errors.square(),
        valid,
        release,
        "RVS",
        "wavelength",
        "nm",
        flux_unit,
        spectral_frame,
        source_id,
        solution_id,
        transit_id,
        time,
        time_scale,
    )


def read_gaia_dr3_rvs_fits(
    path: str | os.PathLike[str],
    *,
    source_id: int | None = None,
    solution_id: int | None = None,
    hdu: int | str = 1,
    device: str | torch.device = "cpu",
) -> GaiaSampledSpectra:
    """Read Gaia DR3 mean RVS flux and errors from a FITS spectral table.

    Accepts long-form Datalink samples with a wavelength column in nm and
    archive-style vector columns on the implicit 2401-sample grid. Datalink
    source and solution IDs supplied separately can be passed explicitly.
    """
    path = os.fspath(path)
    header = dict(torchfits.read_header(path, hdu))
    selected = []
    for i in range(1, int(header.get("TFIELDS", 0)) + 1):
        name = str(header.get(f"TTYPE{i}", "")).strip()
        label = name.lower()
        if label in {"source_id", "solution_id", "flux", "flux_error", "wavelength"}:
            selected.append(name)
        if label == "wavelength" and str(header.get(f"TUNIT{i}", "nm")).strip() != "nm":
            raise ValueError("Gaia DR3 RVS wavelength column must use nm")
    if not {"flux", "flux_error"}.issubset(name.lower() for name in selected):
        raise ValueError("Gaia RVS FITS table requires flux and flux_error columns")
    columns = {
        str(name).strip().lower(): value
        for name, value in torchfits.read(path, hdu, columns=selected).items()
    }
    flux, errors = columns["flux"], columns["flux_error"]
    if (
        not flux.is_floating_point()
        or not errors.is_floating_point()
        or flux.shape != errors.shape
    ):
        raise ValueError("Gaia RVS flux and error must have matching floating shapes")
    if not 1 <= flux.ndim <= 2 or flux.numel() == 0:
        raise ValueError(
            "Gaia RVS table requires nonempty scalar or vector flux columns"
        )
    wave = columns.get("wavelength")
    torch_device = torch.device(device)
    coord_dtype = torch.float32 if torch_device.type == "mps" else torch.float64
    if wave is None:
        if flux.ndim != 2 or flux.shape[-1] != 2401:
            raise ValueError(
                "implicit Gaia DR3 RVS wavelength grid requires 2401 samples per row"
            )
        wave = torch.linspace(
            846.0, 870.0, 2401, dtype=coord_dtype, device=torch_device
        )
    else:
        if not wave.is_floating_point():
            raise ValueError("Gaia RVS wavelength must contain floating nanometres")
        wave = _to(wave, dtype=coord_dtype, device=torch_device)
    dtype = (
        coord_dtype
        if torch_device.type == "mps"
        else torch.promote_types(flux.dtype, errors.dtype)
    )
    flux, errors = (
        _to(flux, dtype=dtype, device=torch_device),
        _to(errors, dtype=dtype, device=torch_device),
    )

    def identifier(name: str, supplied: int | None) -> Tensor | None:
        values = columns.get(name)
        count = flux.shape[0] if flux.ndim == 2 else 1
        if values is None:
            if supplied is None:
                return None
            return torch.full(
                (count,), supplied, dtype=torch.int64, device=torch_device
            )
        if values.is_floating_point() or values.is_complex():
            raise ValueError(f"Gaia RVS {name} must be integral")
        values = _to(values, dtype=torch.int64, device=torch_device).flatten()
        if flux.ndim == 1:
            if values.numel() == 0 or not bool((values == values[0]).all()):
                raise ValueError(
                    "long-form Gaia RVS FITS table must describe one source"
                )
            values = values[:1]
        if values.shape != (count,) or (
            supplied is not None and not bool((values == supplied).all())
        ):
            raise ValueError(f"Gaia RVS {name} disagrees with the spectral batch")
        return values

    return adapt_gaia_rvs(
        wave,
        flux,
        errors,
        release="dr3",
        spectral_frame="SOURCE",
        flux_unit="dimensionless",
        source_id=identifier("source_id", source_id),
        solution_id=identifier("solution_id", solution_id),
    )
