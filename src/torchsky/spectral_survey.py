"""Survey-level spectral product adapters using public TorchFITS I/O."""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, cast

import torch
import torchfits
from torch import Tensor

from ._gaia_spectral_survey import (
    GaiaSampledSpectra,
    GaiaXPCoefficients,
    GaiaXPProjection,
    adapt_gaia_rvs,
    adapt_gaia_xp,
    adapt_gaia_xp_epochs,
    read_gaia_dr3_rvs_fits,
    read_gaia_xp_fits,
)
from .device import _to
from .map.operators.continuous_response import NativeQuadratureResponseOp
from .wcs import WCS

__all__ = [
    "GaiaSampledSpectra",
    "GaiaXPCoefficients",
    "GaiaXPProjection",
    "SPHEREX_MOSAIC_REJECT_FLAGS",
    "SpherexEPSF",
    "SpherexExposure",
    "adapt_gaia_rvs",
    "adapt_gaia_xp",
    "adapt_gaia_xp_epochs",
    "read_gaia_dr3_rvs_fits",
    "read_gaia_xp_fits",
    "read_spherex_exposure",
]

# SPHEREx Explanatory Supplement v2.1, Section 3.4.3 and Table 16.
SPHEREX_MOSAIC_REJECT_FLAGS = sum(
    1 << bit
    for bit in (0, 2, 6, 7, 9, 10, 11, 14, 15, 17, 20, 22, 23, 24, 25, 26, 27, 28, 29)
)
_Window = tuple[int, int, int, int]
_BandpassCalibration = Callable[[Tensor, Tensor, Tensor], Tensor]


@dataclass(frozen=True, slots=True)
class SpherexEPSF:
    """Archive ePSF stamps in the image orientation at detector zone centers.

    The samples retain their archive normalization, with shape
    ``(zones, oversampled_y, oversampled_x)``. Zone centers are in zero-based
    full-frame image coordinates. An ePSF already includes the pixel
    response so its evaluation samples the effective model at detector pixel
    centers for each source phase.
    """

    stamps: Tensor
    centers_xy: Tensor
    oversampling_xy: tuple[int, int]
    header: Mapping[str, Any]

    def nearest_zone(self, detector_xy: Tensor) -> Tensor:
        """Select the nearest ePSF zone for each trailing coordinate pair."""
        if (
            detector_xy.shape[-1:] != (2,)
            or detector_xy.device != self.centers_xy.device
        ):
            raise ValueError(
                "detector_xy must contain (x, y) coordinates on the ePSF device"
            )
        if detector_xy.is_complex() or not bool(torch.isfinite(detector_xy).all()):
            raise ValueError("detector_xy must be finite and real")
        if (
            detector_xy.dtype == torch.float64
            and self.centers_xy.dtype != torch.float64
        ):
            centers = self.centers_xy.to(torch.float64)
        else:
            centers = self.centers_xy
        return ((centers - detector_xy.unsqueeze(-2)).square().sum(dim=-1)).argmin(-1)

    def sample(self, offset_xy: Tensor, *, zone: Tensor) -> Tensor:
        """Evaluate a selected ePSF at native (pixel center − source) offsets.

        Use the zone from :meth:`nearest_zone`, with both positions in the
        same image orientation. Interpolation is bilinear on the oversampled
        lattice. The response is zero outside the archive stamp support and
        retains its stored normalization. No second pixel integral is applied.
        Zone indices broadcast over the offsets.
        """
        if (
            offset_xy.shape[-1:] != (2,)
            or offset_xy.dtype not in {torch.float32, torch.float64}
            or offset_xy.device != self.stamps.device
        ):
            raise ValueError(
                "ePSF offsets require floating (x, y) pairs on the stamp device"
            )
        if zone.dtype != torch.int64 or zone.device != offset_xy.device:
            raise ValueError("ePSF zone indices must be int64 on the stamp device")
        zones = torch.broadcast_to(zone, offset_xy.shape[:-1])
        height, width = self.stamps.shape[-2:]
        ovs_x, ovs_y = self.oversampling_xy
        if min(height, width) < 2 or min(ovs_x, ovs_y) < 1:
            raise ValueError(
                "ePSF interpolation requires two samples per axis and positive oversampling"
            )
        half_size = offset_xy.new_tensor(((width - 1) / 2, (height - 1) / 2))
        scaled = offset_xy * offset_xy.new_tensor((ovs_x, ovs_y))
        covered = (scaled.abs() <= half_size).all(dim=-1)
        x, y = (torch.where(covered[..., None], scaled, 0) + half_size).unbind(-1)
        ix = x.floor().clamp(0, width - 2).to(torch.int64)
        iy = y.floor().clamp(0, height - 2).to(torch.int64)
        top_left = zones * (height * width) + iy * width + ix
        samples_flat = self.stamps.reshape(-1)

        def read(index: Tensor) -> Tensor:
            return (
                samples_flat.index_select(0, index.reshape(-1))
                .reshape(index.shape)
                .to(offset_xy.dtype)
            )

        fx, fy = x - ix, y - iy
        bottom = torch.lerp(read(top_left), read(top_left + 1), fx)
        top = torch.lerp(read(top_left + width), read(top_left + width + 1), fx)
        samples = torch.lerp(bottom, top, fy)
        return torch.where(covered, samples, 0)


@dataclass(frozen=True, slots=True)
class _SpherexPixelResponse:
    epsf: SpherexEPSF
    origin_xy: Tensor
    bandpass: _BandpassCalibration
    clip_negative_epsf: bool

    def __call__(
        self,
        detector_xy: Tensor,
        source_xy: Tensor,
        wavelength_angstrom: Tensor,
        *,
        detector_footprint: Tensor | None,
    ) -> Tensor:
        if detector_footprint is None:
            raise ValueError("SPHEREx response requires CWAVE and CBAND calibration")
        zones = self.epsf.nearest_zone(source_xy + self.origin_xy)
        spatial = self.epsf.sample(detector_xy - source_xy, zone=zones)
        if self.clip_negative_epsf:
            spatial = spatial.clamp_min(0)
        center, bandwidth = detector_footprint[:, None, None, :].unbind(-1)
        spectral = self.bandpass(wavelength_angstrom, center, bandwidth)
        if spectral.dtype != spatial.dtype or spectral.device != spatial.device:
            raise ValueError(
                "bandpass values must match the source coordinate dtype and device"
            )
        if not bool((torch.isfinite(spectral) & (spectral >= 0)).all()):
            raise ValueError("bandpass calibration must be finite and nonnegative")
        shape = torch.broadcast_shapes(spatial.shape, wavelength_angstrom.shape)
        return spatial * torch.broadcast_to(spectral, shape)


def _spherex_source_pairs(
    source_xy: Tensor, epsf: SpherexEPSF, valid: Tensor
) -> Tensor:
    height, width = valid.shape
    sy, sx = epsf.stamps.shape[-2:]
    ovs_x, ovs_y = epsf.oversampling_xy
    if min(sx, sy) < 2 or min(ovs_x, ovs_y) < 1:
        raise ValueError(
            "ePSF interpolation requires two samples per axis and positive oversampling"
        )
    radius_x, radius_y = (sx - 1) / (2 * ovs_x), (sy - 1) / (2 * ovs_y)
    radius = source_xy.new_tensor((radius_x, radius_y))
    y, x = torch.meshgrid(
        torch.arange(math.ceil(2 * radius_y) + 2, device=source_xy.device),
        torch.arange(math.ceil(2 * radius_x) + 2, device=source_xy.device),
        indexing="ij",
    )
    shifts = torch.stack((x.flatten(), y.flatten()), dim=-1)
    source = source_xy.detach()
    lower = (source - radius).floor()
    limits = source.new_tensor((width, height))
    corners = torch.minimum(lower.clamp_min(-max(sx, sy) - 1), limits).to(torch.int64)
    pixels = corners[:, None, :] + shifts
    px, py = pixels.unbind(-1)
    scaled = (pixels - source[:, None, :]) * source.new_tensor((ovs_x, ovs_y))
    half_stamp = source.new_tensor(((sx - 1) / 2, (sy - 1) / 2))
    supported = (
        (scaled.abs() <= half_stamp).all(-1)
        & (px >= 0)
        & (px < width)
        & (py >= 0)
        & (py < height)
    )
    linear = py * width + px
    kept = supported & valid.flatten()[linear.clamp(0, height * width - 1)]
    sources = torch.arange(source.shape[0], device=source.device)[:, None]
    return torch.stack((linear[kept], sources.expand_as(linear)[kept]), dim=-1)


@dataclass(frozen=True, slots=True)
class SpherexExposure:
    """One calibrated SPHEREx Level 2 detector image or a rectangular cutout.

    Image and ZODI are in MJy/sr, variance is in (MJy/sr)², and the optional
    science wavelength and bandwidth planes are in microns. The tensors use
    FITS image orientation and array order ``[y, x]``. The IMAGE plane still
    contains the zodiacal foreground. ``valid`` marks usable pixels.

    ``detector_origin_xy`` is the full-frame active pixel coordinate
    corresponding to array element ``[0, 0]``. The image header and both WCS
    objects accept returned-array pixel coordinates. The visualization WCS
    provides an approximate (wavelength, bandwidth) pair. CWAVE and CBAND
    give the archived center and bandwidth for science use. A full throughput
    model requires the corresponding transmission curve.
    """

    image: Tensor
    variance: Tensor
    flags: Tensor
    valid: Tensor
    header: Mapping[str, Any]
    primary_header: Mapping[str, Any]
    sky_wcs: WCS
    detector: int
    observation_id: str
    detector_origin_xy: tuple[int, int]
    image_path: str
    reject_flags: int
    zodi: Tensor | None
    epsf: SpherexEPSF | None
    wavelength_um: Tensor | None
    bandwidth_um: Tensor | None
    calibration_path: str | None
    calibration_header: Mapping[str, Any] | None
    visualization_wcs: WCS | None

    def source_operator(
        self,
        source_xy: Tensor,
        wavelength_angstrom: Tensor,
        wavelength_measure: Tensor,
        bandpass: _BandpassCalibration,
        *,
        clip_negative_epsf: bool = False,
    ) -> NativeQuadratureResponseOp:
        """Bind calibrated point-source spectra to this exposure's native pixels.

        Source positions are continuous zero-based pixels relative to the returned
        image. Wavelength nodes, measures, and source coordinates share a dtype
        and the exposure's device. The supplied bandpass callable receives
        broadcastable wavelength, pixel CWAVE, and pixel CBAND in Angstrom.
        Return nonnegative calibrated response weights at every query. The
        operator applies the supplied wavelength measures and the effective PSF.
        The caller supplies the radiometric normalization and background.

        The sparse interaction graph follows the calibrated stamp support and
        usable pixels. Rebuild it after changing the source coordinates. Set
        clip_negative_epsf to zero negative interpolated stamp values before
        physical transport. The other coefficients retain their normalization.
        """
        wave, width = self.wavelength_um, self.bandwidth_um
        if wave is None or width is None or self.epsf is None:
            raise ValueError(
                "source transport requires science wavelength calibration and ePSFs"
            )
        if (
            source_xy.ndim != 2
            or source_xy.shape[-1] != 2
            or source_xy.dtype not in {torch.float32, torch.float64}
            or source_xy.device != self.image.device
            or not bool(torch.isfinite(source_xy).all())
        ):
            raise ValueError(
                "source_xy must be finite [sources, 2] on the exposure's device"
            )
        y, x = torch.meshgrid(
            torch.arange(
                self.image.shape[0], dtype=source_xy.dtype, device=source_xy.device
            ),
            torch.arange(
                self.image.shape[1], dtype=source_xy.dtype, device=source_xy.device
            ),
            indexing="ij",
        )
        detector = torch.stack((x.flatten(), y.flatten()), dim=-1)
        calibration = torch.stack((wave.flatten(), width.flatten()), dim=-1).to(
            source_xy
        )
        mask = self.valid.flatten()
        footprint = torch.where(mask[:, None], calibration, 0) * 10_000
        pairs = _spherex_source_pairs(source_xy, self.epsf, self.valid)
        response = _SpherexPixelResponse(
            self.epsf,
            source_xy.new_tensor(self.detector_origin_xy),
            bandpass,
            clip_negative_epsf,
        )
        return NativeQuadratureResponseOp(
            response,
            source_xy,
            detector,
            wavelength_angstrom,
            source_xy.new_ones(source_xy.shape[0]),
            wavelength_measure,
            detector_footprint=footprint,
            mask=mask,
            interaction_pairs=pairs,
            interaction_support="SPHEREx ePSF stamp support and native valid pixels",
        )


def _shape(header: Mapping[str, Any], plane: str) -> tuple[int, int]:
    height, width = int(header.get("NAXIS2", 0)), int(header.get("NAXIS1", 0))
    if int(header.get("NAXIS", 0)) != 2 or min(height, width) < 1:
        raise ValueError(f"{plane} must be a nonempty 2D image")
    return height, width


def _unit(header: Mapping[str, Any], plane: str, unit: str) -> None:
    card = str(header.get("BUNIT", "")).replace(" ", "")
    if card != unit:
        raise ValueError(f"{plane} BUNIT must be {unit!r}, got {card!r}")


def _read_plane(
    path: str, name: str, shape: tuple[int, int], window: _Window, device: torch.device
) -> Tensor:
    x0, y0, x1, y1 = window
    if (x0, y0, x1, y1) == (0, 0, shape[1], shape[0]):
        image = torchfits.read(path, name)
    else:
        image = torchfits.read_subset(path, name, x0, y0, x1, y1)
    if not isinstance(image, Tensor) or image.shape != (y1 - y0, x1 - x0):
        raise ValueError(
            f"{name} data shape is incompatible with the requested pixel window"
        )
    if name == "FLAGS":
        if image.is_floating_point() or image.is_complex() or image.dtype == torch.bool:
            raise ValueError("FLAGS must contain integral pixel bitmaps")
        return _to(image, device, dtype=torch.int64)
    if not image.is_floating_point():
        raise ValueError(f"{name} must be a floating-point image")
    if device.type == "mps" and image.dtype == torch.float64:
        image = image.to(torch.float32)
    return image.to(device)


def _check_window(window: _Window, shape: tuple[int, int]) -> None:
    if len(window) != 4 or any(type(bound) is not int for bound in window):
        raise ValueError("window must be four integers (x0, y0, x1, y1)")
    x0, y0, x1, y1 = window
    height, width = shape
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError("pixel window must be nonempty and inside its parent image")


def _crop_header(header: Mapping[str, Any], window: _Window) -> dict[str, Any]:
    x0, y0, x1, y1 = window
    result = dict(header)
    result["NAXIS1"] = x1 - x0
    result["NAXIS2"] = y1 - y0
    for key in ("", "A", "W"):
        for axis, offset in ((1, x0), (2, y0)):
            card = f"CRPIX{axis}{key}"
            if card in result:
                result[card] = float(result[card]) - offset
    return result


def _detector_origin(header: dict[str, Any]) -> tuple[int, int]:
    if tuple(header.get(f"CTYPE{axis}A") for axis in (1, 2)) != ("LINEAR", "LINEAR"):
        raise ValueError(
            "SPHEREx IMAGE requires alternate A for active pixel coordinates"
        )
    detector_wcs = WCS(header, key="A")
    points = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=torch.float64)
    active = cast(Tensor, detector_wcs.pixel_to_world(points))
    origin = active[0].round()
    if not torch.equal(active, origin + points):
        raise ValueError(
            "alternate A must be an integer translation to active pixel coordinates"
        )
    return int(origin[0]), int(origin[1])


def _science_calibration(
    path: str,
    detector: int,
    orientation: str,
    origin_xy: tuple[int, int],
    height: int,
    width: int,
    device: torch.device,
) -> tuple[Tensor, Tensor, dict[str, Any]]:
    x0, y0 = origin_xy
    x1, y1 = x0 + width, y0 + height
    primary = dict(torchfits.read_header(path, 0))
    cwave = dict(torchfits.read_header(path, "CWAVE"))
    cband = dict(torchfits.read_header(path, "CBAND"))
    shape = _shape(cwave, "CWAVE")
    if _shape(cband, "CBAND") != shape:
        raise ValueError("CWAVE and CBAND must have matching detector shapes")
    for header, name in ((cwave, "CWAVE"), (cband, "CBAND")):
        _unit(header, name, "um")
        if int(header.get("DETECTOR", 0)) != detector:
            raise ValueError(f"{name} detector does not match the Level 2 exposure")
    calibration_orientation = (
        str(cwave.get("DETCOORD", primary.get("DETCOORD", ""))).strip().lower()
    )
    other_orientation = (
        str(cband.get("DETCOORD", primary.get("DETCOORD", ""))).strip().lower()
    )
    if (
        calibration_orientation not in {"sky", "detector"}
        or other_orientation != calibration_orientation
    ):
        raise ValueError(
            "CWAVE and CBAND must specify the same sky or detector orientation"
        )
    flip_x = detector >= 4 and orientation != calibration_orientation
    if flip_x:
        x0, x1 = shape[1] - x1, shape[1] - x0
    window = x0, y0, x1, y1
    _check_window(window, shape)
    center = _read_plane(path, "CWAVE", shape, window, device)
    bandwidth = _read_plane(path, "CBAND", shape, window, device)
    if flip_x:
        center, bandwidth = center.flip(-1), bandwidth.flip(-1)
    return center, bandwidth, primary


def _read_epsf(
    path: str, detector: int, orientation: str, device: torch.device
) -> SpherexEPSF:
    header = dict(torchfits.read_header(path, "EPSF"))
    if int(header.get("DETECTOR", 0)) != detector:
        raise ValueError("EPSF detector does not match the Level 2 exposure")
    if str(header.get("DETCOORD", "")).strip().lower() != orientation:
        raise ValueError("EPSF and IMAGE must have the same orientation")
    columns = torchfits.read(path, "EPSF", columns=["EPSF", "XCENTER", "YCENTER"])
    epsf_columns = [
        i
        for i in range(1, int(header["TFIELDS"]) + 1)
        if str(header[f"TTYPE{i}"]).strip().upper() == "EPSF"
    ]
    if len(epsf_columns) != 1:
        raise ValueError("EPSF table must contain one EPSF stamp column")
    shape = tuple(
        int(s)
        for s in str(header.get(f"TDIM{epsf_columns[0]}", "")).strip("()").split(",")
    )
    if len(shape) != 2 or min(shape) < 1:
        raise ValueError("EPSF stamp column requires a two-dimensional TDIM")
    ovs = int(header.get("OVSMPX", 0)), int(header.get("OVSMPY", 0))
    if min(ovs) < 1:
        raise ValueError("EPSF must declare positive x and y oversampling factors")
    centers = torch.stack((columns["XCENTER"], columns["YCENTER"]), dim=-1)
    stamps = columns["EPSF"]
    if (
        centers.ndim != 2
        or centers.shape[0] < 1
        or stamps.numel() != centers.shape[0] * math.prod(shape)
    ):
        raise ValueError("EPSF stamp and zone column shapes disagree")
    if not centers.is_floating_point() or not stamps.is_floating_point():
        raise ValueError("EPSF centers and stamps must be floating point")
    if not bool(torch.isfinite(centers).all()):
        raise ValueError("EPSF centers must be finite")
    if device.type == "mps":
        stamps, centers = stamps.float(), centers.float()
    return SpherexEPSF(
        stamps.reshape(-1, *reversed(shape)).to(device), centers.to(device), ovs, header
    )


def read_spherex_exposure(
    path: str | os.PathLike[str],
    *,
    calibration_path: str | os.PathLike[str] | None = None,
    window: _Window | None = None,
    reject_flags: int = 0,
    include_zodi: bool = True,
    include_epsf: bool = False,
    include_visualization: bool = True,
    device: str | torch.device = "cpu",
) -> SpherexExposure:
    """Read a DR1/QR3 spectral image MEF using public TorchFITS APIs.

    ``window=(x0, y0, x1, y1)`` is a zero-based, half-open rectangle relative
    to the provided file. The same interface works for an archive cutout or a
    full-frame exposure. Its bounds also restrict the image and calibration
    reads. The optional ``calibration_path`` must be the matching detector's
    standalone spectral WCS product with CWAVE and CBAND, in a declared
    orientation. Choose an archive calibration appropriate to the exposure.

    ``reject_flags`` is a caller-selected pixel bit mask. The archive Mosaic
    Tool policy is available as ``SPHEREX_MOSAIC_REJECT_FLAGS``. With the
    default, usability checks finiteness, positive variance, and, when
    supplied, the science wavelength and bandwidth. Raw bitmaps are retained.
    ZODI is loaded separately when present. The ePSFs can be requested for
    forward modeling. Science wavelength fields are populated only from the
    full-resolution calibration file.
    """
    if type(reject_flags) is not int or not 0 <= reject_flags < (1 << 32):
        raise ValueError("reject_flags must be an unsigned 32-bit bitmap")
    path = os.fspath(path)
    out_device = torch.device(device)
    with torchfits.open(path) as hdul:
        primary = dict(hdul[0].header)
        image_header = dict(hdul["IMAGE"].header)
        shape = _shape(image_header, "IMAGE")
        _unit(image_header, "IMAGE", "MJy/sr")
        detector = int(image_header.get("DETECTOR", 0))
        observation_id = str(image_header.get("OBSID", "")).strip()
        orientation = str(image_header.get("DETCOORD", "")).strip().lower()
        if not (
            1 <= detector <= 6 and observation_id and orientation in {"sky", "detector"}
        ):
            raise ValueError(
                "IMAGE requires DETECTOR, OBSID, and sky or detector DETCOORD"
            )
        if window is None:
            window = (0, 0, shape[1], shape[0])
        _check_window(window, shape)
        header = _crop_header(image_header, window)
        origin = _detector_origin(header)
        sky_wcs = WCS(header).to(out_device)
        visual = (
            WCS(header, key="W", tables=hdul).to(out_device)
            if include_visualization
            else None
        )
        variance_header = dict(hdul["VARIANCE"].header)
        _unit(variance_header, "VARIANCE", "MJy2/sr2")
        for name, plane_header in (
            ("VARIANCE", variance_header),
            ("FLAGS", hdul["FLAGS"].header),
        ):
            if _shape(plane_header, name) != shape:
                raise ValueError(f"{name} shape must match IMAGE")
        image = _read_plane(path, "IMAGE", shape, window, out_device)
        variance = _read_plane(path, "VARIANCE", shape, window, out_device)
        flags = _read_plane(path, "FLAGS", shape, window, out_device)
        zodi = None
        if include_zodi and "ZODI" in hdul:
            zodi_header = hdul["ZODI"].header
            _unit(zodi_header, "ZODI", "MJy/sr")
            if _shape(zodi_header, "ZODI") != shape:
                raise ValueError("ZODI shape must match IMAGE")
            zodi = _read_plane(path, "ZODI", shape, window, out_device)
    epsf = _read_epsf(path, detector, orientation, out_device) if include_epsf else None
    valid = (
        torch.isfinite(image)
        & torch.isfinite(variance)
        & (variance > 0)
        & ((flags & reject_flags) == 0)
    )
    center = bandwidth = None
    cal_header = None
    cal_path = None
    if calibration_path is not None:
        cal_path = os.fspath(calibration_path)
        height, width = image.shape
        center, bandwidth, cal_header = _science_calibration(
            cal_path, detector, orientation, origin, height, width, out_device
        )
        valid = (
            valid
            & torch.isfinite(center)
            & (center > 0)
            & torch.isfinite(bandwidth)
            & (bandwidth > 0)
        )
    return SpherexExposure(
        image,
        variance,
        flags,
        valid,
        header,
        primary,
        sky_wcs,
        detector,
        observation_id,
        origin,
        path,
        reject_flags,
        zodi,
        epsf,
        center,
        bandwidth,
        cal_path,
        cal_header,
        visual,
    )
