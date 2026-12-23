"""Coadd sources of the self-supervised track: wide-survey images read window by window.

A wide survey gives one coadd per band and sky patch, far larger than a window, so a coadd is
a lazy source (`ExposureView` reads it through `read_box`): pixels come from FITS through
`torchfits` subset readers. Every source returns flux per pixel in nJy (AB zero point 31.4),
a validity mask and the per-pixel variance in nJy^2.

Layouts say where the image, noise and mask live and how to read them:

- noise as `variance`, `inverse_variance` (an absolute weight map), `rms`, or
  `relative_weight` (a weight map known only up to a constant). A relative weight is put on
  an absolute scale by one factor per source, from the source's own pixels: the
  lower-half-MAD scale of y * sqrt(w), which faint sources barely touch (they sit on the
  upper side). The factor is recorded in the provenance.
- mask as named planes resolved from `MP_*` header cards (LSST-style pipelines such as HSC),
  or explicit bad bits, or none. Catalogue-derived planes (bright-star halos) are never in
  the defaults: the sample stays catalogue free.
- zero point given, read from header keys (`FLUXMAG0` counts as 2.5 log10 FLUXMAG0), or read
  from the persisted LSST `PhotoCalib` of an afw Exposure (HSC-SSP PDR3 coadds carry no
  zero-point card).

Vault files: a path `vos:...` (CLAUDS tiles in the CADC VOSpace vault) is fetched on first
use into a local cache (`SSL_VOS_CACHE`, on the job's scratch; `SSL_VOS_CACHE_GB` bounds it),
checked to be a whole FITS file, and read from there; records keep the vault path.

Staged inputs: files under the path prefixes of `SSL_STAGE` (comma-separated, e.g. `/arc/`)
are copied whole on first use into a local cache (`SSL_STAGE_DIR`, bounded by
`SSL_STAGE_GB`) and read from there; records keep the original path. Windows read many small
strided pieces of a file (512-pixel squares of a 48096-pixel-wide mosaic are 512 separate
row pieces), which a network filesystem serves one request at a time; a local copy serves
them at disk speed, while the whole-file copy is one sequential read.

Scale: a survey region holds thousands of coadds, so nothing is held per source. Readers are
opened on first use and kept in one per-process LRU pool (`SSL_COADD_MAX_READERS`); pixel
blocks live in one per-process cache with a byte budget (`SSL_COADD_CACHE_MB`). Blocks follow
the compression tiles: row-tiled planes (CFITSIO's default, used by HSC) are read in strips
of full rows, since any subset read decompresses whole rows anyway. Values that need pixels
or many header reads (zero point, mask bits, WCS cards, noise and weight scales) are measured
once by `calibrate_record` and stored in the record, so opening a calibrated source reads
nothing until a window needs pixels.

The geometry is a shared tangent plane per sky region (`TorchskyTangentWCS(header, ra0,
dec0)`), so windows from different surveys and patches line up exactly. Coadd noise is
correlated on the resampling kernel scale: absolute scores read as per-pixel likelihoods
are optimistic, while paired differences between methods on the same pixels stay valid.
"""

from __future__ import annotations

import faulthandler
import itertools
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np

_HERE = Path(__file__).resolve().parent
_S2 = _HERE.parent / "stage_s2_union"
if str(_S2) not in sys.path:
    sys.path.insert(0, str(_S2))

from ssl_geometry import ExposureMeta, ExposureView  # noqa: E402

AB_NJY_ZP = 31.4  # m_AB = 31.4 - 2.5 log10(f / nJy)

# No pixel of a survey coadd can hold more flux than a point source of AB magnitude -5 with
# all its light in that pixel: brighter in every optical and near-infrared band than any
# star (the brightest, Betelgeuse in K, is about AB -2.5) and than every planet but Venus
# at its brightest. A value beyond it is corrupt whatever its weight says: the UltraVISTA
# DR6 J and Y mosaics hold small blocks of pixels near +-1e26 nJy with ordinary weights
# (COSMOS, found 6 Dec 2026, where the cross-band control turned them into predictions of
# -5e25 nJy). Such pixels are invalid, like a masked or non-finite one.
PIXEL_FLUX_LIMIT_NJY = 10.0 ** (0.4 * (AB_NJY_ZP + 5.0))

NoiseKind = Literal["variance", "inverse_variance", "rms", "relative_weight"]

# Persisted LSST PhotoCalib: version 0 held maggies per count, later versions nJy per count.
_MAGGY_NJY = 3631e9
# Zero points outside this range mean a misread calibration, never a real coadd.
_ZP_RANGE = (15.0, 40.0)


@dataclass(frozen=True)
class CoaddLayout:
    """Where one product keeps its planes. HDUs are indices or EXTNAMEs; a plane read from
    a separate file names that file in the record (`noise_path`, `mask_path`)."""

    image_hdu: int | str = 0
    noise_hdu: int | str | None = None
    noise_kind: NoiseKind = "variance"
    mask_hdu: int | str | None = None
    # Mask planes by name, resolved through `MP_<NAME>` cards of the mask header. Required
    # planes fail closed when absent; optional ones are skipped and reported.
    mask_planes_required: tuple[str, ...] = ()
    mask_planes_optional: tuple[str, ...] = ()
    mask_bits: int | None = None  # explicit bad bits instead of named planes
    zero_point: float | None = None
    # "header": cards `zero_point_keys`; "photocalib": the afw Exposure's PhotoCalib table.
    zero_point_from: Literal["header", "photocalib"] = "header"
    zero_point_keys: tuple[str, ...] = ("MAGZERO", "MAGZP", "PHOTZP", "ZP", "FLUXMAG0")
    zero_point_hdu: int | str | None = None  # default: the image HDU, then the primary
    # PSF FWHM [arcsec] cards of the image header, used when the record gives no radius.
    psf_fwhm_keys: tuple[str, ...] = ("PSF_FWHM", "IQFINAL", "SEEING")
    # Token metadata carries the position inside the detector; on a coadd patch it means
    # nothing physical, so it is zeroed.
    detector_position: bool = False


# Layouts of the first products, checked against the /arc inventory of 30 Nov 2026.
LAYOUTS: dict[str, CoaddLayout] = {
    # HSC-SSP PDR3 coadd `calexp` (afw Exposure): IMAGE, MASK, VARIANCE extensions,
    # tile-compressed by rows; no zero-point card, the calibration is the persisted
    # PhotoCalib. Pixels with no data, bad, saturated, at an edge, suspect or NaN are
    # dropped. INTRP and CR are kept: on a coadd they flag a pixel where any input visit
    # was interpolated or hit, while the coadd value stays the mean of many visits. A
    # census of 30 COSMOS patches (6 Dec 2026) found them on 2-35 % of sky pixels and
    # 4-15 % of detected ones (i, z, y most); dropping them left only a third of the
    # spec-z objects' i, z and y apertures 90 % valid. BRIGHT_OBJECT is catalogue-based
    # and kept out; REJECTED, CLIPPED, SENSOR_EDGE and INEXACT_PSF (20-87 % of pixels)
    # are notes.
    "hsc_pdr3_calexp": CoaddLayout(
        image_hdu="IMAGE",
        noise_hdu="VARIANCE",
        noise_kind="variance",
        mask_hdu="MASK",
        mask_planes_required=("NO_DATA", "BAD", "SAT"),
        mask_planes_optional=("EDGE", "SUSPECT", "UNMASKEDNAN"),
        zero_point_from="photocalib",
    ),
    # Image plus an absolute inverse-variance map in a separate file.
    "image_ivar": CoaddLayout(noise_hdu=0, noise_kind="inverse_variance"),
    # Image plus a weight map known up to a constant (SWarp weights: CLAUDS, UltraVISTA).
    "image_relweight": CoaddLayout(noise_hdu=0, noise_kind="relative_weight"),
    # Image plus an rms map.
    "image_rms": CoaddLayout(noise_hdu=0, noise_kind="rms"),
}

# Keys of `CoaddRecord.calib`, written by `calibrate_record`.
# 2: HSC coadds keep INTRP and CR pixels (calibrations of version 1 drop them).
CALIB_VERSION = 2
CALIB_KEYS = (
    "version",
    "shape",
    "wcs_cards",
    "zero_point",
    "zero_point_source",
    "mask_bits",
    "mask_planes_missing",
    "block_hw",
    "weight_scale",
    "noise_scale_njy",
    "psf_r50_arcsec",
    "psf_r50_source",
)


@dataclass
class CoaddRecord:
    """One coadd image of one band on one sky patch, as listed in a manifest."""

    name: str
    survey: str
    band: str
    band_edges_um: tuple[float, float]
    unit: str  # exchangeable unit: survey|band|field (patches of one stack share it)
    image_path: str
    layout: str
    noise_path: str | None = None
    mask_path: str | None = None
    zero_point: float | None = None  # overrides the layout and headers
    psf_r50_arcsec: float | None = None
    epoch_yr: float = 0.0
    inner_box: tuple[int, int, int, int] | None = None  # (y0, y1, x0, x1) owned pixels
    extra: dict[str, Any] = field(default_factory=dict)
    # Fields of `CoaddLayout` replaced for this record (e.g. HDUs or bad bits of an index).
    layout_overrides: dict[str, Any] = field(default_factory=dict)
    # Values measured once by `calibrate_record` (keys `CALIB_KEYS`).
    calib: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        self.band_edges_um = tuple(float(v) for v in self.band_edges_um)  # type: ignore[assignment]
        if self.inner_box is not None:
            self.inner_box = tuple(int(v) for v in self.inner_box)  # type: ignore[assignment]

    def effective_layout(self) -> CoaddLayout:
        if self.layout not in LAYOUTS:
            raise ValueError(f"{self.name}: unknown layout {self.layout}")
        lay = LAYOUTS[self.layout]
        if not self.layout_overrides:
            return lay
        ov = {
            k: (tuple(v) if isinstance(v, list) else v)
            for k, v in self.layout_overrides.items()
        }
        return replace(lay, **ov)


def load_manifest(path: str | Path) -> list[CoaddRecord]:
    """Records from a JSON list or JSON-lines file of `CoaddRecord` fields."""
    p = Path(path)
    txt = p.read_text()
    rows = (
        json.loads(txt)
        if txt.lstrip().startswith("[")
        else [json.loads(line) for line in txt.splitlines() if line.strip()]
    )
    return [CoaddRecord(**r) for r in rows]


def write_manifest(path: str | Path, records: list[CoaddRecord]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps([asdict(r) for r in records], indent=1))
    return p


# -- files in the VOSpace vault -----------------------------------------------------------


VOS_TIMEOUT_S = float(os.environ.get("SSL_VOS_TIMEOUT_S", "900"))


def _default_vos_fetch(uri: str, dst: str) -> None:
    """Copy one vault file with the CADC client (the session's proxy certificate), in a
    child process stopped after `SSL_VOS_TIMEOUT_S` seconds: a stalled transfer would
    otherwise wait forever (the caller tries again)."""
    import importlib.util

    if importlib.util.find_spec("vos") is not None:
        cmd = [
            sys.executable,
            "-c",
            "import sys, vos; vos.Client().copy(sys.argv[1], sys.argv[2])",
            uri,
            dst,
        ]
    else:
        exe = shutil.which("vcp")
        if exe is None:
            raise RuntimeError(f"{uri}: no VOSpace client (pip install vos)")
        cmd = [exe, uri, dst]
    try:
        r = subprocess.run(
            cmd, capture_output=True, text=True, timeout=VOS_TIMEOUT_S, check=False
        )
    except subprocess.TimeoutExpired:
        raise TimeoutError(f"{uri}: no complete copy within {VOS_TIMEOUT_S:.0f} s")
    if r.returncode:
        raise RuntimeError(
            f"vault copy {uri}: exit {r.returncode}: {r.stderr.strip()[-400:]}"
        )


def describe_error(e: BaseException) -> str:
    """`Type: message`, also for exceptions whose `__str__` itself fails (the vos client
    wraps HTTP errors in one)."""
    try:
        msg = str(e)
    except Exception:
        msg = repr(getattr(e, "args", ()))
    return f"{type(e).__name__}: {msg}"


def check_fits_complete(path: str) -> None:
    """Fails unless `path` reads as a whole FITS file: a size in 2880-byte records, the
    last pixel of every image HDU and every table HDU readable. Vault listings misreport
    sizes, so a download is checked by its own structure."""
    import torchfits

    size = os.path.getsize(path)
    if size == 0 or size % 2880:
        raise ValueError(f"{path}: {size} bytes is not a whole number of FITS records")
    for i in range(torchfits.read_num_hdus(path)):
        if torchfits.read_hdu_type(path, i) != "IMAGE":
            torchfits.read(path, i)
            continue
        _, shape = torchfits.read_shape(path, i)
        if len(shape) == 2 and shape[0] > 0 and shape[1] > 0:
            H, W = int(shape[0]), int(shape[1])
            torchfits.read_subset(path, i, W - 1, H - 1, W, H)


class _VosCache:
    """Local copies of vault files (`vos:...`), fetched on first use.

    Copies land under `root` at the vault path, written to a temporary name and renamed once
    checked complete, under an exclusive lock per file so concurrent workers fetch once.
    The least recently used copies are deleted past `budget` bytes; a reader holding a
    deleted copy keeps it, a later open fetches it again. `fetch(uri, dst)` is the copy
    command (the CADC client by default). A failed or incomplete copy is tried again up to
    `attempts` times in all, after `backoff_s`, then twice that, and so on: the vault
    has transient HTTP errors and read timeouts.
    """

    def __init__(
        self,
        root: str,
        budget_bytes: int,
        fetch=None,
        *,
        attempts: int = 4,
        backoff_s: float = 30.0,
        check=None,
    ) -> None:
        self.root = root
        self.budget = int(budget_bytes)
        self.fetch = fetch or _default_vos_fetch
        self.check = check or check_fits_complete
        self.attempts = max(1, int(attempts))
        self.backoff_s = float(backoff_s)
        self.n_fetched = 0
        self.n_retries = 0
        self.bytes_fetched = 0
        self.seconds = 0.0

    def _dst(self, uri: str) -> str:
        rel = uri[len("vos:") :].lstrip("/")
        parts = [q for q in rel.split("/") if q not in ("", ".")]
        if not parts or ".." in parts:
            raise ValueError(f"{uri}: not a vault file path")
        root = os.path.abspath(self.root)
        if root.startswith("/arc/projects/ots"):
            raise ValueError("the vault cache must not live under /arc/projects/ots")
        return os.path.join(root, *parts)

    def local(self, uri: str, refresh: bool = False) -> str:
        import fcntl

        dst = self._dst(uri)
        if not refresh and os.path.exists(dst):
            os.utime(dst)
            return dst
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(dst + ".lock", "a") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            try:
                if os.path.exists(dst) and not refresh:
                    os.utime(dst)
                    return dst
                t0 = time.perf_counter()
                self._fetch_checked(uri, dst)
                self.seconds += time.perf_counter() - t0
                self.bytes_fetched += os.path.getsize(dst)
                self.n_fetched += 1
            finally:
                fcntl.flock(lk, fcntl.LOCK_UN)
        self._evict(keep=dst)
        return dst

    def _fetch_checked(self, uri: str, dst: str) -> None:
        tmp = f"{dst}.part.{os.getpid()}"
        errors = []
        for attempt in range(self.attempts):
            if attempt:
                self.n_retries += 1
                time.sleep(self.backoff_s * 2 ** (attempt - 1))
            try:
                self.fetch(uri, tmp)
                self.check(tmp)
                os.replace(tmp, dst)
                return
            except Exception as e:  # any vault or network error is tried again
                errors.append(describe_error(e))
            finally:
                if os.path.exists(tmp):
                    os.remove(tmp)
        raise RuntimeError(
            f"{uri}: vault copy failed {self.attempts} times: " + " | ".join(errors)
        )

    def _evict(self, keep: str) -> None:
        files = []
        for d, _, names in os.walk(self.root):
            for n in names:
                if n.endswith(".lock") or ".part." in n:
                    continue
                f = os.path.join(d, n)
                try:
                    st = os.stat(f)
                except FileNotFoundError:
                    continue
                files.append((st.st_mtime, st.st_size, f))
        total = sum(sz for _, sz, _ in files)
        for _, sz, f in sorted(files):
            if total <= self.budget:
                break
            if f == keep:
                continue
            try:
                os.remove(f)
                total -= sz
            except FileNotFoundError:
                pass


VOS = _VosCache(
    os.environ.get("SSL_VOS_CACHE")
    or os.path.join(tempfile.gettempdir(), "ssl_vos_cache"),
    int(float(os.environ.get("SSL_VOS_CACHE_GB", "64")) * 2**30),
)


class _StageCache(_VosCache):
    """Local copies of shared-filesystem files under `prefixes`, copied whole on first use
    (same locking, budget and retries as the vault cache). A copy is checked by its size
    against the source; the copy sits under `root` at the source's absolute path."""

    def __init__(
        self, root: str, budget_bytes: int, prefixes: Iterable[str], **kw: Any
    ) -> None:
        super().__init__(root, budget_bytes, _copy_whole, check=_no_check, **kw)
        self.prefixes = tuple(
            os.path.join(os.path.abspath(p), "") for p in prefixes if p.strip()
        )
        r = os.path.join(os.path.abspath(root), "")
        if self.prefixes and (r.startswith("/arc/") or r.startswith(self.prefixes)):
            raise ValueError(f"the stage cache {root} belongs on local scratch")

    def covers(self, path: str) -> bool:
        return (
            bool(self.prefixes)
            and not path.startswith("vos:")
            and os.path.abspath(path).startswith(self.prefixes)
        )

    def _dst(self, path: str) -> str:
        if not self.covers(path):
            raise ValueError(f"{path}: not under a staged prefix {self.prefixes}")
        return os.path.join(
            os.path.abspath(self.root), os.path.abspath(path).lstrip("/")
        )


def _copy_whole(src: str, dst: str) -> None:
    shutil.copyfile(src, dst)
    a, b = os.path.getsize(src), os.path.getsize(dst)
    if a != b:
        raise OSError(f"{src}: copied {b} of {a} bytes")


def _no_check(path: str) -> None:
    return None


STAGE = _StageCache(
    os.environ.get("SSL_STAGE_DIR") or os.path.join(tempfile.gettempdir(), "ssl_stage"),
    int(float(os.environ.get("SSL_STAGE_GB", "64")) * 2**30),
    os.environ.get("SSL_STAGE", "").split(","),
)


def local_path(path: str, refresh: bool = False) -> str:
    """A readable local path: vault files (`vos:...`) are fetched on first use, files
    under a staged prefix copied on first use, others read in place."""
    if path.startswith("vos:"):
        return VOS.local(path, refresh)
    if STAGE.covers(path):
        return STAGE.local(path, refresh)
    return path


def _on_local(path: str, fn):
    """`fn(local path)`, fetching the file again if its cached copy was evicted meanwhile."""
    try:
        return fn(local_path(path))
    except FileNotFoundError:
        if not (path.startswith("vos:") or STAGE.covers(path)):
            raise
        return fn(local_path(path, refresh=True))


_HDU_INDEX: dict[tuple[str, str], int] = {}


def hdu_index(path: str, hdu: int | str) -> int:
    """Index of `hdu` in `path`: an index as given; a name matched against each HDU's
    EXTNAME, HDUNAME or EXTTYPE, blanks stripped and case ignored, the first HDU that
    matches. The HSC PDR3 calexps (afw) label their planes only with EXTTYPE, which
    FITS name lookups (torchfits, CFITSIO) do not read; a miss names the HDUs seen and
    the headers that could not be read."""
    if not isinstance(hdu, str):
        return int(hdu)
    key = (path, hdu.strip().upper())
    i = _HDU_INDEX.get(key)
    if i is None:
        i = _on_local(path, lambda p: _find_hdu(p, key[1]))
        _HDU_INDEX[key] = i
    return i


def _find_hdu(path: str, name: str) -> int:
    import torchfits

    n = torchfits.read_num_hdus(path)
    seen: list[Any] = []
    errors: list[str] = []
    for i in range(n):
        try:
            h = {
                str(k).upper(): v
                for k, v in dict(torchfits.read_header(path, i)).items()
            }
        except Exception as e:  # reported below if no HDU matches
            errors.append(f"HDU {i}: {describe_error(e)}")
            continue
        names = [
            str(h[k]).strip().upper()
            for k in ("EXTNAME", "HDUNAME", "EXTTYPE")
            if h.get(k) not in (None, "")
        ]
        if name in names:
            return i
        seen.append(names[0] if names else None)
    raise ValueError(
        f"{path}: no HDU named {name!r} among {n} (names seen {seen[:12]};"
        f" unreadable headers {errors[:3]})"
    )


def _header(path: str, hdu: int | str) -> dict[str, Any]:
    import torchfits

    i = hdu_index(path, hdu)
    h = _on_local(path, lambda p: torchfits.read_header(p, i))
    return {str(k).upper(): v for k, v in dict(h).items()}


def _shape(path: str, hdu: int | str) -> tuple[int, ...]:
    import torchfits

    i = hdu_index(path, hdu)
    return tuple(
        int(v) for v in _on_local(path, lambda p: torchfits.read_shape(p, i))[1]
    )


def describe_fits(path: str) -> list[dict[str, Any]]:
    """HDU index, EXTNAME, shape, BITPIX and the mask planes (`MP_*`) of a FITS file."""
    import torchfits

    path = local_path(path)
    out = []
    for i in range(torchfits.read_num_hdus(path)):
        kind = torchfits.read_hdu_type(path, i)
        h = _header(path, i)
        row: dict[str, Any] = {
            "hdu": i,
            "kind": kind,
            "extname": h.get("EXTNAME"),
            "exttype": h.get("EXTTYPE"),
        }
        if kind == "IMAGE":
            bitpix, shape = torchfits.read_shape(path, i)
            row.update(
                shape=list(shape),
                bitpix=bitpix,
                mask_planes={
                    k[3:]: int(v) for k, v in h.items() if k.startswith("MP_")
                },
                tiles=_tiles(h),
            )
        else:
            row.update(ar_name=h.get("AR_NAME"), nrows=h.get("NAXIS2"))
        out.append(row)
    return out


# -- WCS cards ----------------------------------------------------------------------------

_WCS_KEY = re.compile(
    r"^(WCSAXES|CTYPE[12]|CUNIT[12]|CRVAL[12]|CRPIX[12]|CDELT[12]|CROTA[12]|CD[12]_[12]"
    r"|PC[12]_[12]|PV[12]_\d+|PS[12]_\d+|LONPOLE|LATPOLE|RADESYS|RADECSYS|EQUINOX"
    r"|[AB]P?_ORDER|[AB]P?_\d+_\d+|[AB]_DMAX)$"
)


def wcs_cards(header: dict[str, Any], shape: tuple[int, int]) -> dict[str, Any]:
    """The primary WCS cards of an image header, with NAXIS from the image shape.

    A tile-compressed HDU's header describes the table that stores the tiles (NAXIS1 is a
    row length in bytes), so the image size always comes from `shape`. Alternate WCSs
    (`CRVAL1A`, ...) and IRAF offsets (`LTV1`) are not part of the primary WCS.
    """
    out = {k: v for k, v in header.items() if _WCS_KEY.match(k)}
    out.update(NAXIS=2, NAXIS1=int(shape[1]), NAXIS2=int(shape[0]))
    return out


def _tiles(h: dict[str, Any]) -> list[int] | None:
    """Compression tile (rows, columns) of a tile-compressed image header, else None."""
    if not h.get("ZIMAGE"):
        return None
    return [int(h.get("ZTILE2", 1)), int(h.get("ZTILE1", h.get("ZNAXIS1", 0)))]


# -- zero points --------------------------------------------------------------------------


def _flag(
    cols: dict[str, Any], header: dict[str, Any], name: str, row: int
) -> bool | None:
    """An afw `Flag` field: its own column, or a bit of the packed `flags` column whose bits
    are named by `TFLAG<n>` cards (n from 1). None when it cannot be read."""
    if name in cols:
        return bool(np.asarray(cols[name]).reshape(-1)[row])
    if "flags" not in cols:
        return None
    names = {
        int(k[5:]): str(v).strip()
        for k, v in header.items()
        if k.startswith("TFLAG") and k[5:].isdigit()
    }
    bit = next((n - 1 for n, v in names.items() if v == name), None)
    if bit is None:
        return None
    f = np.asarray(cols["flags"])
    f = f.reshape(f.shape[0], -1) if f.ndim > 1 else f.reshape(-1, 1)
    if f.dtype == np.bool_:
        return bool(f[row, bit]) if bit < f.shape[1] else None
    if f.dtype == np.uint8:  # packed bits, most significant first (FITS `X`)
        byte, off = divmod(bit, 8)
        return bool((int(f[row, byte]) >> (7 - off)) & 1) if byte < f.shape[1] else None
    return None


def _column(cols: dict[str, Any], name: str, row: int) -> Any:
    return np.asarray(cols[name]).reshape(-1)[row]


def photocalib_zero_point(path: str) -> tuple[float, str]:
    """AB zero point of an afw Exposure from its persisted PhotoCalib.

    The primary header's `PHOTOCALIB_ID` names an archive object; the `ARCHIVE_INDEX`
    table (HDU `AR_HDU`, 1-based) gives its catalogue `cat.archive` (the HDU that many
    places after the index) and row. Without an id, the file must hold exactly one
    PhotoCalib row. The calibration must be spatially constant (`isConstant`); its mean
    c [nJy/count] gives zp = 31.4 - 2.5 log10 c. Version-0 tables held maggies per count;
    without a version column the unit is the one whose zero point is physical. Every
    ambiguity fails closed.
    """
    import torchfits

    path = local_path(path)
    h0 = _header(path, 0)
    n_hdu = torchfits.read_num_hdus(path)
    idx_hdu = int(h0["AR_HDU"]) - 1 if "AR_HDU" in h0 else None
    if idx_hdu is None:
        for i in range(1, n_hdu):
            if torchfits.read_hdu_type(path, i) == "BINARY_TABLE":
                h = _header(path, i)
                if "ARCHIVE_INDEX" in (h.get("EXTNAME"), h.get("EXTTYPE")):
                    idx_hdu = i
                    break
    where: tuple[int, int] | None = None  # (hdu, row)
    pid = h0.get("PHOTOCALIB_ID")
    if pid is not None and idx_hdu is not None:
        icols = torchfits.read(
            path, idx_hdu, columns=["id", "cat.archive", "cat.persistable", "row0"]
        )
        ids = np.asarray(icols["id"]).reshape(-1)
        part = np.asarray(icols["cat.persistable"]).reshape(-1)
        hit = np.flatnonzero((ids == int(pid)) & (part == 0))
        if hit.size != 1:
            raise ValueError(f"{path}: PHOTOCALIB_ID {pid} has {hit.size} index rows")
        k = int(hit[0])
        where = (
            idx_hdu + int(_column(icols, "cat.archive", k)),
            int(_column(icols, "row0", k)),
        )
    else:
        found = []
        for i in range(1, n_hdu):
            if torchfits.read_hdu_type(path, i) != "BINARY_TABLE":
                continue
            if "calibrationMean" in list(torchfits.read_colnames(path, i)):
                found.append(i)
        if len(found) != 1:
            raise ValueError(f"{path}: {len(found)} PhotoCalib tables and no id")
        where = (found[0], 0)
        if int(_header(path, found[0]).get("NAXIS2", 0)) != 1:
            raise ValueError(f"{path}: several PhotoCalib rows and no PHOTOCALIB_ID")
    hdu, row = where
    h = _header(path, hdu)
    if h.get("AR_NAME") not in (None, "PhotoCalib"):
        raise ValueError(f"{path}: HDU {hdu} holds {h.get('AR_NAME')}, not PhotoCalib")
    names = list(torchfits.read_colnames(path, hdu))
    cols = torchfits.read(
        path,
        hdu,
        columns=[
            c
            for c in ("calibrationMean", "isConstant", "flags", "version")
            if c in names
        ],
    )
    if "calibrationMean" not in cols:
        raise ValueError(f"{path}: HDU {hdu} has no calibrationMean")
    if _flag(cols, h, "isConstant", row) is not True:
        raise ValueError(f"{path}: PhotoCalib is not constant (or unreadable)")
    c = float(_column(cols, "calibrationMean", row))
    if not (math.isfinite(c) and c > 0):
        raise ValueError(f"{path}: invalid calibrationMean {c}")
    zp_njy = AB_NJY_ZP - 2.5 * math.log10(c)
    zp_maggy = AB_NJY_ZP - 2.5 * math.log10(c * _MAGGY_NJY)
    if "version" in cols:
        v = int(_column(cols, "version", row))
        zp, unit = (zp_maggy, "maggy") if v == 0 else (zp_njy, "nJy")
    else:
        ok = [
            (z, u)
            for z, u in ((zp_njy, "nJy"), (zp_maggy, "maggy"))
            if _ZP_RANGE[0] <= z <= _ZP_RANGE[1]
        ]
        if len(ok) != 1:
            raise ValueError(f"{path}: ambiguous PhotoCalib unit (c = {c})")
        zp, unit = ok[0]
    if not _ZP_RANGE[0] <= zp <= _ZP_RANGE[1]:
        raise ValueError(f"{path}: PhotoCalib zero point {zp} out of range")
    return zp, f"PhotoCalib[{hdu}:{row}]/{unit}"


def resolve_zero_point(rec: CoaddRecord, lay: CoaddLayout) -> tuple[float, str]:
    """AB zero point of the image and where it came from; fails closed when none is found."""
    if rec.zero_point is not None:
        return float(rec.zero_point), "record"
    if lay.zero_point is not None:
        return float(lay.zero_point), "layout"
    if lay.zero_point_from == "photocalib":
        return photocalib_zero_point(rec.image_path)
    hdus = (
        [lay.zero_point_hdu] if lay.zero_point_hdu is not None else [lay.image_hdu, 0]
    )
    for hdu in dict.fromkeys(hdus):
        h = _header(rec.image_path, hdu)
        for k in lay.zero_point_keys:
            if k in h and h[k] not in (None, ""):
                v = float(h[k])
                if k == "FLUXMAG0":
                    if not v > 0:
                        continue
                    return 2.5 * math.log10(v), f"{k}[{hdu}]"
                return v, f"{k}[{hdu}]"
    raise ValueError(
        f"{rec.name}: no zero point (record, layout or {lay.zero_point_keys})"
    )


def resolve_mask_bits(rec: CoaddRecord, lay: CoaddLayout) -> tuple[int, list[str]]:
    """Bad-bit mask and the optional planes that were absent."""
    if lay.mask_hdu is None:
        return 0, []
    if lay.mask_bits is not None:
        return int(lay.mask_bits), []
    h = _header(rec.mask_path or rec.image_path, lay.mask_hdu)
    planes = {k[3:]: int(v) for k, v in h.items() if k.startswith("MP_")}
    bits, missing = 0, []
    for name in lay.mask_planes_required:
        if name not in planes:
            raise ValueError(f"{rec.name}: mask plane {name} absent ({sorted(planes)})")
        bits |= 1 << planes[name]
    for name in lay.mask_planes_optional:
        if name in planes:
            bits |= 1 << planes[name]
        else:
            missing.append(name)
    return bits, missing


class MissingPsfSize(ValueError):
    """Neither the record nor the file header gives a PSF size."""


def resolve_psf_r50(rec: CoaddRecord, lay: CoaddLayout, header: dict[str, Any]):
    """PSF half-light radius [arcsec]: the record's, else FWHM / 2 from a header card
    (exact for a Gaussian). Fails closed when neither exists."""
    if rec.psf_r50_arcsec is not None:
        return float(rec.psf_r50_arcsec), str(rec.extra.get("psf_r50_source", "record"))
    for k in lay.psf_fwhm_keys:
        v = header.get(k)
        if v not in (None, "") and float(v) > 0:
            return 0.5 * float(v), f"{k}/2"
    raise MissingPsfSize(f"{rec.name}: no PSF size (record or {lay.psf_fwhm_keys})")


def fill_missing_psf(
    recs: list[CoaddRecord],
) -> tuple[list[CoaddRecord], list[tuple[CoaddRecord, str]], dict[str, int]]:
    """Calibrated records whose files carry no PSF size (`psf_r50_source == "missing"`)
    take the median radius of the records of their survey and band that do (some CLAUDS
    tiles lack the seeing cards; the radius feeds token metadata only). Returns the
    records, those with no such band median (with the reason), and the count filled per
    `survey|band`."""
    have: dict[str, list[float]] = {}
    for r in recs:
        if r.calib["psf_r50_source"] != "missing":
            have.setdefault(f"{r.survey}|{r.band}", []).append(
                r.calib["psf_r50_arcsec"]
            )
    out: list[CoaddRecord] = []
    failed: list[tuple[CoaddRecord, str]] = []
    filled: dict[str, int] = {}
    for r in recs:
        k = f"{r.survey}|{r.band}"
        if r.calib["psf_r50_source"] != "missing":
            out.append(r)
        elif k not in have:
            failed.append((r, f"{r.name}: no PSF size and no {k} file with one"))
        else:
            v = have[k]
            cal = {
                **r.calib,
                "psf_r50_arcsec": float(np.median(v)),
                "psf_r50_source": f"median of {len(v)} {k} files",
            }
            out.append(replace(r, calib=cal))
            filled[k] = filled.get(k, 0) + 1
    return out, failed, filled


# -- shared readers and block cache --------------------------------------------------------


class _ReaderPool:
    """Open torchfits subset readers, least recently used closed first, per process.

    A forked worker never uses its parent's handles: the pool restarts empty in a new
    process and leaves the parent's readers to the parent.
    """

    def __init__(self, max_open: int) -> None:
        self.max_open = max(1, int(max_open))
        self._open: OrderedDict[tuple[str, Any], Any] = OrderedDict()
        self._pid = os.getpid()
        self._lock = threading.Lock()
        self.n_opened = 0
        self.seconds_open = 0.0

    def get(self, path: str, hdu: int | str) -> Any:
        import torchfits

        i = hdu_index(path, hdu)
        with self._lock:
            if os.getpid() != self._pid:
                self._open, self._pid = OrderedDict(), os.getpid()
            key = (path, i)
            r = self._open.get(key)
            if r is not None:
                self._open.move_to_end(key)
                return r
            t0 = time.perf_counter()
            r = _on_local(path, lambda p: torchfits.open_subset_reader(p, i))
            self.seconds_open += time.perf_counter() - t0
            self._open[key] = r
            self.n_opened += 1
            self._trim()
            return r

    def _trim(self) -> None:
        while len(self._open) > self.max_open:
            _, old = self._open.popitem(last=False)
            old.close()

    def resize(self, max_open: int) -> None:
        with self._lock:
            self.max_open = max(1, int(max_open))
            self._trim()

    def drop(self, path: str) -> None:
        with self._lock:
            for key in [k for k in self._open if k[0] == path]:
                self._open.pop(key).close()


class _BlockCache:
    """Pixel blocks of all sources of a process, least recently used dropped first once
    their bytes exceed the budget."""

    def __init__(self, budget_bytes: int) -> None:
        self.budget = int(budget_bytes)
        self._d: OrderedDict[tuple, tuple[tuple[np.ndarray, ...], int]] = OrderedDict()
        self.nbytes = 0
        self.hits = self.misses = 0
        self._lock = threading.Lock()

    def get(self, key: tuple) -> tuple[np.ndarray, ...] | None:
        with self._lock:
            hit = self._d.get(key)
            if hit is None:
                self.misses += 1
                return None
            self.hits += 1
            self._d.move_to_end(key)
            return hit[0]

    def stats(self) -> dict[str, float]:
        n = self.hits + self.misses
        return {
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": self.hits / n if n else float("nan"),
            "mb": self.nbytes / 2**20,
        }

    def put(self, key: tuple, value: tuple[np.ndarray, ...]) -> None:
        n = sum(a.nbytes for a in value)
        with self._lock:
            if key in self._d:
                return
            self._d[key] = (value, n)
            self.nbytes += n
            while self.nbytes > self.budget and len(self._d) > 1:
                _, (_, m) = self._d.popitem(last=False)
                self.nbytes -= m

    def resize(self, budget_bytes: int) -> None:
        with self._lock:
            self.budget = int(budget_bytes)
            while self.nbytes > self.budget and len(self._d) > 1:
                _, (_, m) = self._d.popitem(last=False)
                self.nbytes -= m

    def drop_source(self, uid: int) -> None:
        with self._lock:
            for key in [k for k in self._d if k[0] == uid]:
                self.nbytes -= self._d.pop(key)[1]

    def clear(self) -> None:
        with self._lock:
            self._d.clear()
            self.nbytes = 0
            self.hits = self.misses = 0


READERS = _ReaderPool(int(os.environ.get("SSL_COADD_MAX_READERS", "64")))
BLOCKS = _BlockCache(int(float(os.environ.get("SSL_COADD_CACHE_MB", "1024")) * 2**20))
_UID = itertools.count()
# Plane reads of this process per survey: [reads, seconds, bytes].
READ_STATS: dict[str, list[float]] = {}


def read_stats() -> dict[str, Any]:
    """This process's read counters: plane reads per survey (count, seconds, MB), reader
    opens (their seconds include first-use copies), the block cache, vault and staged
    copies."""
    return {
        "planes": {
            k: {"reads": int(v[0]), "seconds": v[1], "mb": v[2] / 2**20}
            for k, v in sorted(READ_STATS.items())
        },
        "opens": {"n": READERS.n_opened, "seconds": READERS.seconds_open},
        "cache": BLOCKS.stats(),
        "vault": {
            "n": VOS.n_fetched,
            "gb": VOS.bytes_fetched / 2**30,
            "seconds": VOS.seconds,
        },
        "staged": {
            "n": STAGE.n_fetched,
            "gb": STAGE.bytes_fetched / 2**30,
            "seconds": STAGE.seconds,
        },
    }


def reset_read_stats() -> None:
    """Zero this process's read counters, so a forked worker counts only its own reads
    (the blocks it inherited stay cached)."""
    READ_STATS.clear()
    READERS.n_opened, READERS.seconds_open = 0, 0.0
    BLOCKS.hits = BLOCKS.misses = 0
    for c in (VOS, STAGE):
        c.n_fetched, c.bytes_fetched, c.seconds = 0, 0, 0.0


def merge_read_stats(sts: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """The sum of several processes' `read_stats()` (workers that each read their part)."""
    sts = list(sts)
    planes: dict[str, dict[str, float]] = {}
    for st in sts:
        for k, v in st["planes"].items():
            p = planes.setdefault(k, {"reads": 0, "seconds": 0.0, "mb": 0.0})
            for f in p:
                p[f] += v[f]
    hits = sum(st["cache"]["hits"] for st in sts)
    misses = sum(st["cache"]["misses"] for st in sts)
    out: dict[str, Any] = {
        "planes": dict(sorted(planes.items())),
        "opens": {
            "n": sum(st["opens"]["n"] for st in sts),
            "seconds": sum(st["opens"]["seconds"] for st in sts),
        },
        "cache": {
            "hits": hits,
            "misses": misses,
            "hit_rate": hits / (hits + misses) if hits + misses else float("nan"),
            "mb": sum(st["cache"]["mb"] for st in sts),
        },
    }
    for name in ("vault", "staged"):
        out[name] = {k: sum(st[name][k] for st in sts) for k in ("n", "gb", "seconds")}
    return out


def format_read_stats(st: dict[str, Any]) -> str:
    """One line of `read_stats()`."""
    planes = ", ".join(
        f"{k} {v['reads']} in {v['seconds']:.0f} s ({v['mb']:.0f} MB)"
        for k, v in st["planes"].items()
    )
    c, o = st["cache"], st["opens"]
    copies = "; ".join(
        f"{name} copies {st[name]['n']} ({st[name]['gb']:.1f} GB, {st[name]['seconds']:.0f} s)"
        for name in ("vault", "staged")
        if st[name]["n"]
    )
    return (
        f"plane reads: {planes or 'none'}; opens {o['n']} in {o['seconds']:.0f} s;"
        f" block cache hit rate {c['hit_rate']:.2f}" + (f"; {copies}" if copies else "")
    )


STALL_S = float(os.environ.get("SSL_STALL_S", "0"))
_BEAT = {"pid": 0, "t": 0.0}


def heartbeat() -> None:
    """Marks progress. With `SSL_STALL_S` > 0, a process that goes that long without
    progress writes the stack of every thread to stderr (once per stall), so a hung read
    or fetch shows where it waits. Only the process that armed it re-arms it: a forked
    worker must not touch the parent's watchdog thread, which it does not have."""
    if STALL_S <= 0:
        return
    pid = os.getpid()
    if _BEAT["pid"] == 0:
        _BEAT["pid"] = pid
    elif _BEAT["pid"] != pid:
        return
    t = time.monotonic()
    if t - _BEAT["t"] >= 1.0:  # re-arming starts a thread: at most once a second
        _BEAT["t"] = t
        faulthandler.dump_traceback_later(
            STALL_S, repeat=False, file=sys.__stderr__ or sys.stderr
        )


class FitsCoaddSource:
    """Lazy source of one coadd (the `ExposureView` lazy interface).

    `read_box(y0, y1, x0, x1)` returns (flux [nJy/pixel], valid mask, variance [nJy^2]).
    Reads go through blocks: `block` x `block` squares, or strips of `strip_rows` full
    rows when a plane is tile-compressed by rows. A record with `calib` opens without any
    file access; without it, everything is resolved from the files (and can be stored with
    `calibration()`).
    """

    surface_brightness = False
    var0_level = 0.0
    gain_inv = 0.0  # the variance planes already hold the source Poisson noise
    model_err_frac = 0.0
    var0_photon = 0.0

    def __init__(
        self,
        rec: CoaddRecord,
        *,
        ra0_deg: float,
        dec0_deg: float,
        block: int = 512,
        strip_rows: int = 128,
        noise_sample_blocks: int = 16,
        noise_sample_pixels: int = 1 << 21,
        require_psf: bool = True,
    ) -> None:
        from space_loaders import TorchskyTangentWCS

        self.rec = rec
        self.lay = lay = rec.effective_layout()
        if lay.noise_hdu is None:
            raise ValueError(f"{rec.name}: a coadd source needs a noise plane")
        self.uid = next(_UID)
        self._img = (rec.image_path, lay.image_hdu)
        self._noise = (rec.noise_path or rec.image_path, lay.noise_hdu)
        self._mask = (
            (rec.mask_path or rec.image_path, lay.mask_hdu)
            if lay.mask_hdu is not None
            else None
        )
        self.n_block_reads = 0
        cal = rec.calib
        if cal is not None:
            missing = [k for k in CALIB_KEYS if k not in cal]
            if missing or int(cal["version"]) != CALIB_VERSION:
                raise ValueError(
                    f"{rec.name}: calib lacks {missing} or has another version;"
                    " run the calibrate step again"
                )
            self.shape = (int(cal["shape"][0]), int(cal["shape"][1]))
            cards = dict(cal["wcs_cards"])
            self.zero_point = float(cal["zero_point"])
            self.zero_point_source = str(cal["zero_point_source"])
            if rec.zero_point is not None and float(rec.zero_point) != self.zero_point:
                raise ValueError(f"{rec.name}: record and calib zero points differ")
            self.mask_bits = int(cal["mask_bits"])
            self.mask_planes_missing = list(cal["mask_planes_missing"])
            self.block_hw = (int(cal["block_hw"][0]), int(cal["block_hw"][1]))
            self.weight_scale = float(cal["weight_scale"])
            self.noise_scale = float(cal["noise_scale_njy"])
            self.psf_r50_arcsec = float(cal["psf_r50_arcsec"])
            self.psf_r50_source = str(cal["psf_r50_source"])
            if not (math.isfinite(self.psf_r50_arcsec) and self.psf_r50_arcsec > 0):
                raise ValueError(f"{rec.name}: calib has no PSF size")
        else:
            shape = _shape(*self._img)
            if len(shape) != 2:
                raise ValueError(f"{rec.name}: image HDU is not 2-D: {shape}")
            self.shape = (int(shape[0]), int(shape[1]))
            hdr = _header(*self._img)
            cards = wcs_cards(hdr, self.shape)
            self.zero_point, self.zero_point_source = resolve_zero_point(rec, lay)
            self.mask_bits, self.mask_planes_missing = resolve_mask_bits(rec, lay)
            row_tiled = False
            for pl in (self._img, self._noise, self._mask):
                if pl is None:
                    continue
                if pl is not self._img:
                    s = _shape(*pl)
                    if s != self.shape:
                        raise ValueError(
                            f"{rec.name}: plane {pl[1]} shape {s} != {self.shape}"
                        )
                t = _tiles(hdr if pl is self._img else _header(*pl))
                row_tiled |= t is not None and t[1] >= self.shape[1]
            H, W = self.shape
            self.block_hw = (
                (min(int(strip_rows), H), W)
                if row_tiled
                else (min(int(block), H), min(int(block), W))
            )
            try:
                self.psf_r50_arcsec, self.psf_r50_source = resolve_psf_r50(
                    rec, lay, hdr
                )
            except MissingPsfSize:
                if require_psf:
                    raise
                self.psf_r50_arcsec, self.psf_r50_source = float("nan"), "missing"
            self.weight_scale = 1.0
            self.noise_scale = float("nan")
        self.wcs = TorchskyTangentWCS(cards, ra0_deg, dec0_deg, shape_hw=self.shape)
        self._wcs_cards = cards
        self.flux_scale = 10.0 ** (0.4 * (AB_NJY_ZP - self.zero_point))
        if cal is None:
            n = (noise_sample_blocks, noise_sample_pixels)
            if lay.noise_kind == "relative_weight":
                self.weight_scale = self._relative_weight_scale(*n)
            self.noise_scale = self._noise_scale(*n)
        self.epoch_yr = float(rec.epoch_yr)
        self.detector_position = lay.detector_position

    # -- pixels ---------------------------------------------------------------------------
    def _read_plane(self, pl: tuple[str, Any], y0: int, y1: int, x0: int, x1: int):
        r = READERS.get(*pl)
        t0 = time.perf_counter()
        out = r.read_subset(x0, y0, x1, y1).cpu().numpy()
        st = READ_STATS.setdefault(self.rec.survey, [0, 0.0, 0])
        st[0] += 1
        st[1] += time.perf_counter() - t0
        st[2] += out.nbytes
        heartbeat()
        return out

    def _raw_block(self, by: int, bx: int) -> tuple[np.ndarray, ...]:
        key = (self.uid, by, bx)
        hit = BLOCKS.get(key)
        if hit is not None:
            return hit
        H, W = self.shape
        bh, bw = self.block_hw
        y0, x0 = by * bh, bx * bw
        y1, x1 = min(y0 + bh, H), min(x0 + bw, W)
        img = self._read_plane(self._img, y0, y1, x0, x1).astype(np.float32)
        noise = self._read_plane(self._noise, y0, y1, x0, x1).astype(np.float32)
        if self._mask is not None and self.mask_bits:
            m = self._read_plane(self._mask, y0, y1, x0, x1).astype(np.int64)
            bad = (m & self.mask_bits) != 0
        else:
            bad = np.zeros(img.shape, dtype=bool)
        out = (img, noise, bad)
        BLOCKS.put(key, out)
        self.n_block_reads += 1
        return out

    def _to_variance(self, noise: np.ndarray) -> np.ndarray:
        k = self.lay.noise_kind
        with np.errstate(divide="ignore", invalid="ignore"):
            if k == "variance":
                v = noise
            elif k == "rms":
                v = noise * noise
            elif k == "inverse_variance":
                v = np.where(noise > 0, 1.0 / noise, np.inf)
            else:
                v = np.where(noise > 0, self.weight_scale / noise, np.inf)
        return v

    def read_raw(self, y0: int, y1: int, x0: int, x1: int) -> tuple[np.ndarray, ...]:
        """Image, noise plane and bad mask of a box, in file units (float64)."""
        bh, bw = self.block_hw
        img = np.empty((y1 - y0, x1 - x0))
        noise = np.empty((y1 - y0, x1 - x0))
        bad = np.empty((y1 - y0, x1 - x0), dtype=bool)
        for by in range(y0 // bh, (y1 - 1) // bh + 1):
            for bx in range(x0 // bw, (x1 - 1) // bw + 1):
                bi, bn, bb = self._raw_block(by, bx)
                ys, xs = by * bh, bx * bw
                sy0, sy1 = max(y0, ys), min(y1, ys + bi.shape[0])
                sx0, sx1 = max(x0, xs), min(x1, xs + bi.shape[1])
                dst = (slice(sy0 - y0, sy1 - y0), slice(sx0 - x0, sx1 - x0))
                src = (slice(sy0 - ys, sy1 - ys), slice(sx0 - xs, sx1 - xs))
                img[dst], noise[dst], bad[dst] = bi[src], bn[src], bb[src]
        return img, noise, bad

    def read_box(
        self, y0: int, y1: int, x0: int, x1: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        img, noise, bad = self.read_raw(y0, y1, x0, x1)
        f = self.flux_scale
        var = self._to_variance(noise) * (f * f)
        flux = img * f
        with np.errstate(invalid="ignore"):
            ok = (
                ~bad
                & (np.abs(flux) <= PIXEL_FLUX_LIMIT_NJY)
                & np.isfinite(var)
                & (var > 0)
            )
        return flux, ok, var

    # -- noise calibration ----------------------------------------------------------------
    def _sample_boxes(self, n: int, pixels: int) -> list[tuple[int, int, int, int]]:
        """Whole blocks spread evenly over the image (deterministic): at most n of them,
        and no more than needed for about `pixels` pixels."""
        H, W = self.shape
        bh, bw = self.block_hw
        ny, nx = -(-H // bh), -(-W // bw)
        k = max(1, min(int(n), ny * nx, -(-int(pixels) // (bh * bw))))
        idx = np.unique(np.linspace(0, ny * nx - 1, k).round().astype(int))
        out = []
        for i in idx:
            by, bx = divmod(int(i), nx)
            out.append((by * bh, min(by * bh + bh, H), bx * bw, min(bx * bw + bw, W)))
        return out

    def _relative_weight_scale(self, n: int, pixels: int) -> float:
        """Constant c with var = c / w, from the lower-half MAD of z = y sqrt(w)."""
        zs = []
        for y0, y1, x0, x1 in self._sample_boxes(n, pixels):
            img, w, bad = self.read_raw(y0, y1, x0, x1)
            ok = ~bad & np.isfinite(img) & np.isfinite(w) & (w > 0)
            zs.append(img[ok] * np.sqrt(w[ok]))
        z = np.concatenate(zs) if zs else np.empty(0)
        if z.size < 1000:
            raise ValueError(
                f"{self.rec.name}: too few valid pixels to scale the weights"
            )
        med = float(np.median(z))
        lo = med - z[z <= med]
        # For a Gaussian, the median of |z - med| over the lower half is 0.6745 sigma.
        sigma = float(np.median(lo)) / 0.6744897501960817
        if not (math.isfinite(sigma) and sigma > 0):
            raise ValueError(f"{self.rec.name}: invalid weight scale")
        return sigma * sigma

    def _noise_scale(self, n: int, pixels: int) -> float:
        vs = []
        for box in self._sample_boxes(n, pixels):
            _, ok, var = self.read_box(*box)
            vs.append(var[ok])
        v = np.concatenate(vs) if vs else np.empty(0)
        if v.size == 0:
            raise ValueError(f"{self.rec.name}: no valid pixel in the noise sample")
        return float(math.sqrt(np.median(v)))

    def calibration(self) -> dict[str, Any]:
        """The record's `calib`: everything needed to open this source without file access."""
        return {
            "version": CALIB_VERSION,
            "shape": list(self.shape),
            "wcs_cards": dict(self._wcs_cards),
            "zero_point": self.zero_point,
            "zero_point_source": self.zero_point_source,
            "mask_bits": self.mask_bits,
            "mask_planes_missing": list(self.mask_planes_missing),
            "block_hw": list(self.block_hw),
            "weight_scale": self.weight_scale,
            "noise_scale_njy": self.noise_scale,
            "psf_r50_arcsec": self.psf_r50_arcsec,
            "psf_r50_source": self.psf_r50_source,
        }

    def provenance(self) -> dict[str, Any]:
        return {
            "name": self.rec.name,
            "image_path": self.rec.image_path,
            "layout": self.rec.layout,
            "zero_point": self.zero_point,
            "zero_point_source": self.zero_point_source,
            "flux_scale_to_nJy": self.flux_scale,
            "mask_bits": self.mask_bits,
            "mask_planes_missing": self.mask_planes_missing,
            "weight_scale": self.weight_scale,
            "noise_scale_nJy": self.noise_scale,
            "psf_r50_source": self.psf_r50_source,
            "block_hw": list(self.block_hw),
        }

    def close(self) -> None:
        """Forget this source's cached blocks (shared readers stay with the pool)."""
        BLOCKS.drop_source(self.uid)


def calibrate_record(
    rec: CoaddRecord, *, ra0_deg: float, dec0_deg: float, **source_kw: Any
) -> CoaddRecord:
    """A copy of `rec` with `calib` measured from its files; `inner_box` follows the
    shape when the record names a patch border (`extra["patch_border"]`)."""
    src = FitsCoaddSource(
        replace(rec, calib=None), ra0_deg=ra0_deg, dec0_deg=dec0_deg, **source_kw
    )
    try:
        cal = src.calibration()
        # The stored cards must reproduce the full header's WCS.
        import torch
        from torchsky.wcs import WCS

        H, W = src.shape
        px = torch.tensor(
            [0.0, W - 1.0, 0.0, W - 1.0, 0.5 * (W - 1)], dtype=torch.float64
        )
        py = torch.tensor(
            [0.0, 0.0, H - 1.0, H - 1.0, 0.5 * (H - 1)], dtype=torch.float64
        )
        full = {**_header(*src._img), "NAXIS1": W, "NAXIS2": H}
        (ra1, de1), (ra2, de2) = (
            WCS(h).pixel_to_world(px, py) for h in (full, dict(cal["wcs_cards"]))
        )
        dra = torch.remainder(ra1 - ra2 + 180.0, 360.0) - 180.0
        d = max(float(dra.abs().max()), float((de1 - de2).abs().max()))
        if not d < 1e-9:
            raise ValueError(f"{rec.name}: WCS cards differ from the header by {d} deg")
    finally:
        src.close()
    inner = rec.inner_box
    border = rec.extra.get("patch_border")
    if border is not None:
        b_ = int(border)
        H, W = src.shape
        inner = (b_, H - b_, b_, W - b_)
    return replace(rec, calib=cal, inner_box=inner)


def variance_tracking(
    y: np.ndarray,
    ok: np.ndarray,
    v: np.ndarray,
    *,
    box: int = 15,
    clip: float = 5.0,
    background: float = 0.3,
) -> dict[str, float]:
    """How a variance plane follows its own image's noise, on background pixels.

    With d the difference from a local `box` mean, the slope s = Cov(dy, dv) / Var(dy) is
    1/g for a plane computed from the noisy data (v = a + y / g, as single-visit planes are
    and coadds inherit) and 0 for one computed from a smooth model. A fit weighted by 1 / v
    is then biased by -Cov(y, v) / E[v] per pixel (the harmonic-mean bias): about -s, i.e.
    -s / sigma in noise units, coherent over an aperture. Background pixels: a local mean
    within `background` sigma of zero, |dy| below `clip` sigma."""
    from scipy.ndimage import uniform_filter

    okf = ok.astype(np.float64)
    w = uniform_filter(okf, box, mode="constant")
    safe = np.maximum(w, 1e-12)
    my = uniform_filter(np.where(ok, y, 0.0), box, mode="constant") / safe
    mv = uniform_filter(np.where(ok, v, 0.0), box, mode="constant") / safe
    sig = float(np.sqrt(np.median(v[ok]))) if ok.any() else float("nan")
    dy, dv = y - my, v - mv
    bg = ok & (w > 0.95) & (np.abs(my) < background * sig) & (np.abs(dy) < clip * sig)
    n = int(bg.sum())
    if n < 100:
        return {
            "n": n,
            "slope": float("nan"),
            "sigma": sig,
            "bias_per_pixel": float("nan"),
        }
    a, b = dy[bg].astype(np.float64), dv[bg].astype(np.float64)
    slope = float((a * b).sum() / (a * a).sum())
    bias = -float((a * b).mean() / v[bg].mean())
    return {
        "n": n,
        "slope": slope,
        "sigma": sig,
        "bias_per_pixel": bias,
        "bias_over_sigma": bias / sig,
    }


def coadd_view(
    rec: CoaddRecord,
    *,
    ra0_deg: float,
    dec0_deg: float,
    split: str = "train",
    grid_step: int = 64,
    **source_kw: Any,
) -> ExposureView:
    src = FitsCoaddSource(rec, ra0_deg=ra0_deg, dec0_deg=dec0_deg, **source_kw)
    meta = ExposureMeta(
        name=rec.name,
        instrument=rec.survey,
        band=rec.band,
        band_edges_um=rec.band_edges_um,
        unit=rec.unit,
        split=split,
    )
    return ExposureView(src, meta, grid_step=grid_step)
