"""Region manifests of the wide-survey track, built from the products on /arc.

W1 starts with the HSC-SSP PDR3 Deep+UltraDeep fields. Inputs (inventory of 30 Nov 2026):

- HSC coadd patches: one flat directory (`/arc/projects/ots/pdr3_dud`, read only) of
  `calexp-HSC-<BAND>-<tract>-<x>%252C<y>.fits` (the comma is percent-encoded twice in the
  names). Patches are 4200 x 4200 pixels with a 100-pixel border shared with neighbours.
- CLAUDS u and u* tiles on the same tract/patch grid and the UltraVISTA DR6 mosaics, listed
  in an index parquet (`/arc/projects/astroai/ext/external_bands.parquet`) with columns
  source, kind (grid | native), band, tract, patch ("x,y"), image/noise paths and HDUs,
  noise_kind, njy_per_count, zero_point_ab, mask columns. CLAUDS paths point to the VOSpace
  vault (`vos:clauds/tilesv5/...`) and stay so: each tile is fetched on first use
  (`ssl_coadds.local_path`). `path_map` rewrites prefixes when a copy exists elsewhere.

Records carry what the files do not: band edges (nominal half-power edges, token metadata
only), the exchangeable unit (survey|band|field: patches of one stack share it, so the
same-band holdout never reads the stack it scores), the patch border, and for HSC a nominal
PSF size (PDR3 coadds carry their PSF only as a CoaddPsf archive object). SWarp weight maps
are scaled from the data (`image_relweight`) unless `trust_external_ivar` is set: the index
calls them inverse variances, which is recorded but not assumed. Everything measured from
pixels or headers is filled later by `ssl_coadds.calibrate_record`.
"""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass
from typing import Any, Iterable

from ssl_coadds import AB_NJY_ZP, CoaddRecord

PATCH_BORDER_PX = 100  # HSC skymap: 4000-pixel inner patches, 100-pixel borders


@dataclass(frozen=True)
class Field:
    name: str
    tracts: tuple[int, ...]
    # Tangent point of the region's plane. Any point near the field works; COSMOS uses the
    # UltraVISTA mosaic centre, the others approximate centres.
    ra0_deg: float
    dec0_deg: float
    radius_deg: float = (
        2.5  # native (non-grid) images must have their centre within this
    )


FIELDS: dict[str, Field] = {
    "COSMOS": Field(
        "COSMOS",
        (9569, 9570, 9571, 9572, 9812, 9813, 9814, 10054, 10055, 10056),
        150.116,
        2.201,
    ),
    "XMM-LSS": Field(
        "XMM-LSS", (8282, 8283, 8284, 8523, 8524, 8525, 8765, 8766, 8767), 35.7, -4.8
    ),
    "DEEP2-3": Field(
        "DEEP2-3",
        (9219, 9220, 9221, 9462, 9463, 9464, 9465, 9706, 9707, 9708),
        352.4,
        0.1,
    ),
    "ELAIS-N1": Field(
        "ELAIS-N1",
        (16984, 16985, 17129, 17130, 17131, 17270, 17271, 17272, 17406, 17407),
        242.8,
        54.9,
    ),
}

# Nominal half-power band edges [um]; they enter the tokens as log centre and log width.
BAND_EDGES_UM: dict[tuple[str, str], tuple[float, float]] = {
    ("HSC", "g"): (0.399, 0.552),
    ("HSC", "r"): (0.543, 0.698),
    ("HSC", "i"): (0.695, 0.846),
    ("HSC", "z"): (0.852, 0.935),
    ("HSC", "y"): (0.940, 1.060),
    ("CLAUDS", "u"): (0.334, 0.392),  # MegaCam u (MP9302)
    ("CLAUDS", "uS"): (0.338, 0.411),  # MegaCam u* (MP9301)
    ("UltraVISTA", "Y"): (0.973, 1.068),
    ("UltraVISTA", "J"): (1.170, 1.336),
    ("UltraVISTA", "H"): (1.485, 1.780),
    ("UltraVISTA", "Ks"): (1.990, 2.310),
}

# Nominal HSC PSF FWHM [arcsec] of the Deep/UltraDeep coadds, approximate medians; the radius
# feeds token metadata only. Override per band with `hsc_psf_fwhm`.
HSC_PSF_FWHM_NOMINAL = {"g": 0.79, "r": 0.75, "i": 0.62, "z": 0.68, "y": 0.70}

HSC_FILE = re.compile(
    r"^calexp-HSC-(?P<band>[A-Z0-9]+)-(?P<tract>\d+)-(?P<x>\d+)(?:%252C|%2C|,)(?P<y>\d+)\.fits$"
)


def hsc_records(
    hsc_dir: str,
    field: Field,
    *,
    bands: Iterable[str] = ("g", "r", "i", "z", "y"),
    hsc_psf_fwhm: dict[str, float] | None = None,
) -> list[CoaddRecord]:
    """One record per HSC coadd patch of the field's tracts and the given bands."""
    want = {b.lower() for b in bands}
    fwhm = {**HSC_PSF_FWHM_NOMINAL, **(hsc_psf_fwhm or {})}
    tracts = set(field.tracts)
    recs = []
    with os.scandir(hsc_dir) as it:
        names = sorted(e.name for e in it if e.is_file())
    for fn in names:
        m = HSC_FILE.match(fn)
        if m is None:
            continue
        band = m["band"].lower()
        tract, px, py = int(m["tract"]), int(m["x"]), int(m["y"])
        if band not in want or tract not in tracts:
            continue
        if ("HSC", band) not in BAND_EDGES_UM:
            raise ValueError(f"{fn}: no band edges for HSC {band}")
        nominal = band not in (hsc_psf_fwhm or {})
        recs.append(
            CoaddRecord(
                name=f"hsc_{band}_{tract}_{px}_{py}",
                survey="HSC",
                band=band,
                band_edges_um=BAND_EDGES_UM[("HSC", band)],
                unit=f"HSC|{band}|{field.name}",
                image_path=os.path.join(hsc_dir, fn),
                layout="hsc_pdr3_calexp",
                psf_r50_arcsec=0.5 * fwhm[band],
                extra={
                    "tract": tract,
                    "patch": f"{px},{py}",
                    "patch_border": PATCH_BORDER_PX,
                    "psf_r50_source": (
                        "nominal PDR3 D/UD FWHM / 2" if nominal else "given FWHM / 2"
                    ),
                    "band_edges_source": "nominal",
                },
            )
        )
    return recs


def _external_band(source: str, band: str, path: str) -> tuple[str, str]:
    """(survey, band) of an index row; fails closed on anything unrecognised."""
    text = f"{source} {band}".upper()
    if "CLAUDS" in text or "MEGA" in text:
        b = "uS" if re.search(r"U(STAR|\*|S)(?![A-Z0-9])", text) else "u"
        m = re.search(r"Mega-(uS|u)_", os.path.basename(path))
        if m is not None and m.group(1) != b:
            raise ValueError(f"{path}: band {band!r} disagrees with the file name")
        return "CLAUDS", b
    if "VISTA" in text:
        # The /arc index writes "UVISTA-H"; plain "H", "ULTRAVISTA_KS" or "VIRCAM-J" mean
        # the same band.
        b = re.sub(
            r"^(U(LTRA)?VISTA|VISTA|VIRCAM)[-_ ]*", "", str(band).strip().upper()
        )
        b = {"KS": "Ks", "K": "Ks"}.get(b, b)
        if ("UltraVISTA", b) not in BAND_EDGES_UM:
            raise ValueError(f"unknown UltraVISTA band {band!r}")
        m = re.search(r"UVISTA_([A-Za-z0-9]+)_", os.path.basename(path))
        if (
            m is not None
            and {"KS": "Ks"}.get(m.group(1).upper(), m.group(1).upper()) != b
        ):
            raise ValueError(f"{path}: band {band!r} disagrees with the file name")
        return "UltraVISTA", b
    raise ValueError(f"unknown external source {source!r} / band {band!r}")


def _cards(v: Any) -> dict[str, Any] | None:
    if v is None or (isinstance(v, float) and math.isnan(v)) or v == "":
        return None
    if isinstance(v, dict):
        return {str(k).upper(): x for k, x in v.items()}
    if isinstance(v, str):
        v = json.loads(v)
        return _cards(v)
    if isinstance(v, (list, tuple)):
        return {str(k).upper(): x for k, x in v}
    raise ValueError(f"unreadable wcs_cards of type {type(v).__name__}")


def _native_centre(row: dict[str, Any]) -> tuple[float, float]:
    import torch
    from torchsky.wcs import WCS

    cards = _cards(row.get("wcs_cards"))
    if cards is None or not row.get("nx") or not row.get("ny"):
        raise ValueError(f"{row.get('image')}: a native image needs wcs_cards, nx, ny")
    nx, ny = int(row["nx"]), int(row["ny"])
    cards.update(NAXIS=2, NAXIS1=nx, NAXIS2=ny)
    ra, dec = WCS(cards).pixel_to_world(
        torch.tensor([0.5 * (nx - 1)], dtype=torch.float64),
        torch.tensor([0.5 * (ny - 1)], dtype=torch.float64),
    )
    return float(ra[0]), float(dec[0])


def _sep_deg(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    a1, d1, a2, d2 = map(math.radians, (ra1, dec1, ra2, dec2))
    c = math.sin(d1) * math.sin(d2) + math.cos(d1) * math.cos(d2) * math.cos(a1 - a2)
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def map_path(path: str, path_map: dict[str, str]) -> str:
    for src, dst in path_map.items():
        if path.startswith(src):
            return dst.rstrip("/") + "/" + path[len(src) :].lstrip("/")
    return path


def _int_or_none(v: Any) -> int | None:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    return int(v)


def external_records(
    rows: list[dict[str, Any]],
    field: Field,
    *,
    surveys: Iterable[str] = ("CLAUDS", "UltraVISTA"),
    path_map: dict[str, str] | None = None,
    trust_external_ivar: bool = False,
) -> list[CoaddRecord]:
    """Records of the index rows that fall on the field: grid rows by tract, native rows by
    the distance of their centre to the field's tangent point."""
    keep = set(surveys)
    pm = path_map or {}
    tracts = set(field.tracts)
    recs = []
    # Every row's survey and band are read first, so one run lists every unreadable row.
    parsed, bad = [], []
    for row in rows:
        image = str(row["image"])
        try:
            parsed.append(
                (
                    row,
                    image,
                    *_external_band(str(row["source"]), str(row["band"]), image),
                )
            )
        except ValueError as e:
            bad.append(
                (
                    str(row.get("source")),
                    str(row.get("kind")),
                    str(row.get("band")),
                    str(e),
                )
            )
    if bad:
        kinds = sorted({b[:3] for b in bad})
        raise ValueError(
            f"{len(bad)} of {len(rows)} index rows unreadable; (source, kind, band) of those: "
            f"{kinds}; first errors: {[b[3] for b in bad[:5]]}"
        )
    for row, image, survey, band in parsed:
        if survey not in keep:
            continue
        kind = str(row.get("kind") or "")
        extra: dict[str, Any] = {
            "index_source": row["source"],
            "index_band": row["band"],
            "index_kind": kind,
            "index_noise_kind": row.get("noise_kind"),
            "band_edges_source": "nominal",
        }
        if kind == "grid":
            tract = _int_or_none(row.get("tract"))
            if tract is None or tract not in tracts:
                continue
            px, py = (int(t) for t in str(row["patch"]).replace("c", ",").split(","))
            name = f"{survey.lower()}_{band}_{tract}_{px}_{py}"
            extra.update(tract=tract, patch=f"{px},{py}", patch_border=PATCH_BORDER_PX)
        elif kind == "native":
            ra, dec = _native_centre(row)
            if _sep_deg(ra, dec, field.ra0_deg, field.dec0_deg) > field.radius_deg:
                continue
            name = f"{survey.lower()}_{band}_{row.get('tile_id') or 'mosaic'}"
        else:
            raise ValueError(f"{image}: unknown index kind {kind!r}")
        zp = row.get("zero_point_ab")
        k = row.get("njy_per_count")
        if zp is None and k is None:
            raise ValueError(f"{image}: the index gives no zero point")
        if zp is not None and k is not None:
            if abs(float(zp) - (AB_NJY_ZP - 2.5 * math.log10(float(k)))) > 1e-3:
                raise ValueError(f"{image}: zero_point_ab and njy_per_count disagree")
        zp = float(zp) if zp is not None else AB_NJY_ZP - 2.5 * math.log10(float(k))
        extra["zero_point_source"] = "index"
        ov: dict[str, Any] = {}
        ih, nh = _int_or_none(row.get("image_hdu")), _int_or_none(row.get("noise_hdu"))
        if ih not in (None, 0):
            ov["image_hdu"] = ih
        if nh not in (None, 0):
            ov["noise_hdu"] = nh
        mask = row.get("mask")
        if mask:
            bits = _int_or_none(row.get("mask_bad_bits"))
            if bits is None or bits < 0:
                raise ValueError(f"{image}: a mask without bad bits")
            ov.update(mask_hdu=_int_or_none(row.get("mask_hdu")) or 0, mask_bits=bits)
        if not row.get("noise"):
            raise ValueError(f"{image}: no noise plane in the index")
        layout = (
            "image_ivar"
            if trust_external_ivar and row.get("noise_kind") == "inverse_variance"
            else "image_relweight"
        )
        recs.append(
            CoaddRecord(
                name=name,
                survey=survey,
                band=band,
                band_edges_um=BAND_EDGES_UM[(survey, band)],
                unit=f"{survey}|{band}|{field.name}",
                image_path=map_path(image, pm),
                layout=layout,
                noise_path=map_path(str(row["noise"]), pm),
                mask_path=map_path(str(mask), pm) if mask else None,
                zero_point=zp,
                extra=extra,
                layout_overrides=ov,
            )
        )
    return recs


def read_index(path: str) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


def missing_files(recs: list[CoaddRecord]) -> list[str]:
    """Local files that do not exist. Vault paths (`vos:...`) are fetched on first use and
    not checked here; a failed fetch fails that coadd's calibration."""
    out = []
    for r in recs:
        for p in (r.image_path, r.noise_path, r.mask_path):
            if p and not p.startswith("vos:") and not os.path.exists(p):
                out.append(p)
    return out


def build_region(
    field: Field,
    *,
    hsc_dir: str | None,
    index_path: str | None,
    hsc_bands: Iterable[str] = ("g", "r", "i", "z", "y"),
    external_surveys: Iterable[str] = ("CLAUDS", "UltraVISTA"),
    path_map: dict[str, str] | None = None,
    trust_external_ivar: bool = False,
    hsc_psf_fwhm: dict[str, float] | None = None,
) -> tuple[dict[str, Any], list[CoaddRecord]]:
    recs: list[CoaddRecord] = []
    if hsc_dir:
        recs += hsc_records(hsc_dir, field, bands=hsc_bands, hsc_psf_fwhm=hsc_psf_fwhm)
    if index_path and list(external_surveys):
        recs += external_records(
            read_index(index_path),
            field,
            surveys=external_surveys,
            path_map=path_map,
            trust_external_ivar=trust_external_ivar,
        )
    names = [r.name for r in recs]
    if len(set(names)) != len(names):
        raise ValueError("duplicate record names")
    region = {
        "name": field.name,
        "ra0_deg": field.ra0_deg,
        "dec0_deg": field.dec0_deg,
        "inputs": {
            "hsc_dir": hsc_dir,
            "index": index_path,
            "path_map": path_map or {},
            "trust_external_ivar": trust_external_ivar,
        },
    }
    return region, recs


def summarize(recs: list[CoaddRecord]) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in recs:
        k = f"{r.survey}|{r.band}"
        out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items()))
