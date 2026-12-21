"""SPHEREx Level-2 images over a field, and a pilot set of cutouts there (One Sky v7 track A, scouting 2 for
the NEP deep field; ROADMAP_AND_HANDOFF.md 5.15).

1. Metadata (IRSA TAP, `spherex.obscore`): every image whose footprint holds the field centre, with its
   bandpass (detector), times, Level-2 version and access URL, written as a CSV for later fetch jobs; the
   distinct exposures (a QR3 or DR1 reprocessing supersedes the QR2 file of the same exposure); and the
   image counts at offsets of `--offsets` degrees, to see how the depth falls off. When obscore's URLs are not
   IBE URLs (the only ones the cutout service takes), the images come from `spherex.artifact` x
   `spherex.plane` as in IRSA's cutout tutorial.
2. Format check: `--check` whole Level-2 frames (`--full`, about 3.5 deg across, so one frame holds the
   field's spec-z disc) or cutouts of `--size` arcmin around the centre from IRSA's cutout service
   (`<access_url>?center=<ra>,<dec>&size=<size>arcmin`), to scratch: bytes, HDU names and shapes, and
   whether `space_loaders.load_spherex_exposure` reads them (PSF format, wavelength range, shape).
3. Fetch (`--pilot N` or `all`): N files of distinct exposures (newest version), spread evenly over the
   detectors and over time, to `--data-dir`; a spread subset of `--first` comes first and the rest follow
   round-robin over detectors, and files already there are kept, so an interrupted job resumes. Each file's
   URL, sha256 and size go to `manifest.csv` as it lands. It is refused when their size (ObsCore `access_estsize` for whole frames, else N times the mean checked size) exceeds
   `--max-gb`.
4. With `--zensus`, the zensus spec-z inside the cutout square (all, good, good galaxies).

Runs on CANFAR; the images stay there. Writes one JSON, the metadata CSV, and the pilot files.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import gzip
import hashlib
import io
import json
import math
import os
import re
import threading
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from typing import Any, Callable

import numpy as np

TAP = "https://irsa.ipac.caltech.edu/TAP/sync"
WANT_COLS = [
    "obs_id",
    "obs_publisher_did",
    "access_url",
    "access_estsize",
    "energy_bandpassname",
    "t_min",
    "t_max",
    "t_exptime",
    "em_min",
    "em_max",
    "calib_level",
    "dataproduct_type",
    "dataproduct_subtype",
    "obs_collection",
]
Fetch = Callable[[str, float], bytes]


def http_get(url: str, timeout: float = 120.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "torchsky-lab-scout/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def tap_query(
    query: str, fetch: Fetch = http_get, timeout: float = 300.0
) -> list[dict[str, str]]:
    """Rows of a synchronous ADQL query as dicts of strings; a VOTable error document raises."""
    url = (
        TAP
        + "?"
        + urllib.parse.urlencode(
            {"QUERY": query, "LANG": "ADQL", "FORMAT": "csv", "MAXREC": "5000000"}
        )
    )
    text = fetch(url, timeout).decode("utf-8", "replace")
    if text.lstrip().startswith("<"):
        msg = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text)).strip()
        raise RuntimeError(f"TAP error: {msg[:400]}")
    return list(csv.DictReader(io.StringIO(text)))


def obscore_columns(fetch: Fetch = http_get) -> list[str]:
    q = "SELECT TOP 1 * FROM spherex.obscore"
    url = (
        TAP
        + "?"
        + urllib.parse.urlencode({"QUERY": q, "LANG": "ADQL", "FORMAT": "csv"})
    )
    text = fetch(url, 120.0).decode("utf-8", "replace")
    if text.lstrip().startswith("<"):
        raise RuntimeError(f"TAP error: {text[:300]}")
    return next(csv.reader(io.StringIO(text)))


def images_at(
    ra: float, dec: float, cols: list[str], fetch: Fetch = http_get
) -> list[dict[str, str]]:
    q = (
        f"SELECT {', '.join(cols)} FROM spherex.obscore WHERE "
        f"CONTAINS(POINT('ICRS', {ra:.6f}, {dec:.6f}), s_region) = 1"
    )
    return tap_query(q, fetch)


def count_at(ra: float, dec: float, fetch: Fetch = http_get) -> int:
    q = (
        "SELECT COUNT(*) AS n FROM spherex.obscore WHERE "
        f"CONTAINS(POINT('ICRS', {ra:.6f}, {dec:.6f}), s_region) = 1"
    )
    rows = tap_query(q, fetch)
    return int(next(iter(rows[0].values()))) if rows else 0


def offset_point(
    ra: float, dec: float, d_east_deg: float, d_north_deg: float
) -> tuple[float, float]:
    """The point d_east, d_north degrees from (ra, dec) on the gnomonic tangent plane."""
    x, y = math.radians(d_east_deg), math.radians(d_north_deg)
    d0, a0 = math.radians(dec), math.radians(ra)
    den = math.cos(d0) - y * math.sin(d0)
    a = a0 + math.atan2(x, den)
    d = math.atan2(math.sin(d0) + y * math.cos(d0), math.hypot(x, den))
    return math.degrees(a) % 360.0, math.degrees(d)


def l2_version(text: str) -> int | None:
    m = re.search(r"l2b-v(\d+)", text or "")
    return int(m.group(1)) if m else None


def exposure_key(text: str) -> str:
    """The exposure a file belongs to, whatever its processing version: `level2_<week>_<...>_<det>`."""
    m = re.search(r"(level2_[^/?]*?)_spx_l2b-v\d+", text or "")
    return m.group(1) if m else (text or "")


def newest_per_exposure(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """One row per exposure: the highest Level-2 version (QR3 / DR1 reprocessings supersede QR2)."""
    best: dict[str, dict[str, str]] = {}
    for r in rows:
        k = exposure_key(r.get("access_url", "")) or r.get("obs_id", "")
        v = l2_version(r.get("access_url", "")) or -1
        if k not in best or v > (l2_version(best[k].get("access_url", "")) or -1):
            best[k] = r
    return list(best.values())


def artifact_rows(
    ra: float, dec: float, fetch: Fetch = http_get
) -> list[dict[str, str]]:
    """The FITS files from `spherex.artifact` x `spherex.plane` (as in IRSA's cutout tutorial): direct IBE
    URLs, with the file size in bytes when the artifact table has `content_length`. (`spherex.obscore`
    gives datalink documents, not files.)"""
    acols = {
        r["column_name"].lower()
        for r in tap_query(
            "SELECT column_name FROM TAP_SCHEMA.columns WHERE table_name = 'spherex.artifact'",
            fetch,
        )
    }
    size = ", a.content_length AS content_length" if "content_length" in acols else ""
    q = (
        "SELECT 'https://irsa.ipac.caltech.edu/' || a.uri AS access_url, p.energy_bandpassname, "
        f"p.time_bounds_lower AS t_min, p.planeid AS obs_id{size} FROM spherex.artifact a "
        "JOIN spherex.plane p ON a.planeid = p.planeid WHERE 1 = CONTAINS(POINT('ICRS', "
        f"{ra:.6f}, {dec:.6f}), p.poly)"
    )
    return [
        r
        for r in tap_query(q, fetch)
        if r["access_url"].split("?")[0].endswith(".fits")
    ]


S3_BASE = "https://nasa-irsa-spherex.s3.us-east-1.amazonaws.com/"


def mirror_urls(url: str, mirror: str) -> list[str]:
    """Where to fetch an IBE file from, in order: IRSA's public S3 copy (same key below
    `/ibe/data/spherex/`) then IBE, or IBE alone. Cutout URLs (with a query) go to IBE only."""
    key = url.split("/ibe/data/spherex/", 1)[1] if "/ibe/data/spherex/" in url else None
    if mirror == "s3" and key and "?" not in url:
        return [S3_BASE + key, url]
    return [url]


def is_level2(row: dict[str, str]) -> bool:
    cl = (row.get("calib_level") or "").strip()
    return cl in ("", "2")


def cutout_url(access_url: str, ra: float, dec: float, size_arcmin: float) -> str:
    sep = "&" if "?" in access_url else "?"
    return f"{access_url}{sep}center={ra:.6f},{dec:.6f}&size={size_arcmin:g}arcmin"


def local_name(access_url: str, size_arcmin: float) -> str:
    base = os.path.basename(urllib.parse.urlparse(access_url).path)
    stem = base[:-5] if base.endswith(".fits") else base
    return f"{stem}_cutout{size_arcmin:g}arcmin.fits"


def estsize_bytes(rows: list[dict[str, str]]) -> float | None:
    """Summed file size in bytes: `content_length` (bytes, from the artifact table) or ObsCore
    `access_estsize` (kbyte); None unless every row has one."""
    v = []
    for r in rows:
        b = _float(r.get("content_length"))
        if not (math.isfinite(b) and b > 0):
            b = _float(r.get("access_estsize")) * 1024.0
        v.append(b)
    if not v or not all(math.isfinite(x) and x > 0 for x in v):
        return None
    return float(sum(v))


def as_fits_bytes(data: bytes) -> bytes:
    """Gunzip if gzipped; refuse anything that is not a FITS file."""
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    if not data.startswith(b"SIMPLE"):
        head = data[:200].decode("latin-1", "replace")
        raise ValueError(f"not a FITS file ({len(data)} bytes): {head!r}")
    return data


def fetch_to(
    url: str | list[str], path: str, fetch: Fetch = http_get, tries: int = 4
) -> dict[str, Any]:
    """Download to path (atomic rename) with retries, trying each URL of a list in turn; returns bytes,
    sha256 and the URL that answered."""
    urls = [url] if isinstance(url, str) else list(url)
    err = None
    for i in range(tries):
        u = urls[i % len(urls)]
        try:
            data = as_fits_bytes(fetch(u, 300.0))
            tmp = path + ".part"
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, path)
            return {
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "source": u,
            }
        except Exception as exc:  # noqa: BLE001 (retried, then reported)
            err = f"{type(exc).__name__}: {exc}"[:300]
            time.sleep(2.0**i)
    raise RuntimeError(err)


def spread_selection(rows: list[dict[str, str]], n: int) -> list[dict[str, str]]:
    """n rows spread evenly over bandpasses (equal shares, the remainder to the largest groups) and, within a
    bandpass, evenly over start time. Deterministic."""
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        groups[r.get("energy_bandpassname", "")].append(r)
    if n <= 0 or not groups:
        return []
    names = sorted(groups, key=lambda g: (-len(groups[g]), g))
    share = {g: 0 for g in names}
    left = min(n, len(rows))
    while left > 0:
        open_ = [g for g in names if share[g] < len(groups[g])]
        if not open_:
            break
        each = max(1, left // len(open_))
        for g in open_:
            take = min(each, len(groups[g]) - share[g], left)
            share[g] += take
            left -= take
            if left == 0:
                break
    out = []
    for g in names:
        rs = sorted(
            groups[g], key=lambda r: (_float(r.get("t_min")), r.get("obs_id", ""))
        )
        k = share[g]
        if k:
            idx = np.unique(np.round(np.linspace(0, len(rs) - 1, k)).astype(int))
            out += [rs[i] for i in idx]
    return out


def _float(v: Any) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def fetch_order(rows: list[dict[str, str]], n: int, first: int) -> list[dict[str, str]]:
    """The n rows to fetch (spread over bandpasses and time), ordered so that a spread subset of `first`
    comes first and the rest follow round-robin over bandpasses: an interrupted fetch leaves a usable set."""
    sel = spread_selection(rows, n)
    head = spread_selection(sel, min(first, len(sel))) if first > 0 else []
    ids = {id(r) for r in head}
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in sorted(sel, key=lambda r: (_float(r.get("t_min")), r.get("obs_id", ""))):
        if id(r) not in ids:
            groups[r.get("energy_bandpassname", "")].append(r)
    tail = []
    queues = [groups[g] for g in sorted(groups)]
    while any(queues):
        for q in queues:
            if q:
                tail.append(q.pop(0))
    return head + tail


def summarise_rows(rows: list[dict[str, str]]) -> dict[str, Any]:
    by_band = Counter(r.get("energy_bandpassname", "") for r in rows)
    by_ver = Counter(
        str(l2_version(r.get("access_url", "") + r.get("obs_id", ""))) for r in rows
    )
    t = np.array([_float(r.get("t_min")) for r in rows])
    texp = np.array([_float(r.get("t_exptime")) for r in rows])
    kinds = Counter(
        "/".join(
            (r.get(k) or "")
            for k in ("dataproduct_type", "dataproduct_subtype", "calib_level")
        )
        for r in rows
    )
    hosts = Counter(urllib.parse.urlparse(r.get("access_url", "")).netloc for r in rows)
    ok_t = t[np.isfinite(t)]
    return {
        "n": len(rows),
        "per_bandpass": dict(sorted(by_band.items())),
        "per_l2_version": dict(sorted(by_ver.items())),
        "kinds": dict(kinds),
        "access_hosts": dict(hosts),
        "t_min_range_mjd": [float(ok_t.min()), float(ok_t.max())]
        if ok_t.size
        else None,
        "n_days": int(np.unique(np.floor(ok_t)).size) if ok_t.size else 0,
        "t_exptime_median_s": float(np.nanmedian(texp))
        if np.isfinite(texp).any()
        else None,
    }


def check_cutout(
    path: str, ra: float, dec: float, loader: Callable | None
) -> dict[str, Any]:
    """HDU names and shapes (torchfits), and what the track A loader makes of the file."""
    import torchfits

    from audit_headers_s2 import read_header_upper

    out: dict[str, Any] = {
        "file": os.path.basename(path),
        "bytes": os.path.getsize(path),
    }
    hdus = []
    for i in range(int(torchfits.read_num_hdus(path))):
        hdr = read_header_upper(path, i)
        hdus.append(
            {
                "i": i,
                "extname": str(torchfits.read_extname(path, i) or ""),
                "naxis": [
                    int(hdr.get(f"NAXIS{k}", 0))
                    for k in range(1, int(hdr.get("NAXIS", 0)) + 1)
                ],
            }
        )
    out["hdus"] = hdus
    if loader is not None:
        try:
            b = loader(path, ra0_deg=ra, dec0_deg=dec)
            e = b.exposure
            lam = np.asarray(b.lam_map_um, dtype=float)
            out["loader"] = {
                "shape": list(np.asarray(e.y).shape),
                "psf_format": b.psf_format,
                "detector": b.detector,
                "lam_um": [float(np.nanmin(lam)), float(np.nanmax(lam))]
                if lam.size
                else None,
                "good_frac": float(np.asarray(e.mask, dtype=float).mean()),
            }
        except Exception as exc:  # noqa: BLE001 (a format finding, not a job failure)
            out["loader"] = {"error": f"{type(exc).__name__}: {exc}"[:400]}
    return out


def zensus_in_box(
    catalog: str, ra: float, dec: float, size_arcmin: float, wspec_min: float
) -> dict[str, Any]:
    """Zensus rows inside the cutout square (tangent-plane box about the centre)."""
    import polars as pl

    from zensus_field_counts import (
        ang_sep_deg,
        catalog_partitions,
        disc_partition_files,
    )

    half = size_arcmin / 120.0
    files = disc_partition_files(
        catalog, catalog_partitions(catalog), ra, dec, half * math.sqrt(2) + 0.01
    )
    if not files:
        return {"n_rows": 0, "files": 0}
    df = (
        pl.scan_parquet(files)
        .select(["ra", "dec", "zspec", "wspec", "prob_str"])
        .collect()
    )
    r, d = df["ra"].to_numpy(), df["dec"].to_numpy()
    d0, a0 = math.radians(dec), math.radians(ra)
    dr, dd = np.radians(r) - a0, np.radians(d)
    cosc = math.sin(d0) * np.sin(dd) + math.cos(d0) * np.cos(dd) * np.cos(dr)
    xi = np.degrees(np.cos(dd) * np.sin(dr) / cosc)
    eta = np.degrees(
        (math.cos(d0) * np.sin(dd) - math.sin(d0) * np.cos(dd) * np.cos(dr)) / cosc
    )
    inside = (np.abs(xi) <= half) & (np.abs(eta) <= half) & (cosc > 0)
    z = df["zspec"].cast(float, strict=False).fill_null(float("nan")).to_numpy()
    w = df["wspec"].cast(float, strict=False).fill_null(float("nan")).to_numpy()
    ps = df["prob_str"].cast(float, strict=False).fill_null(float("nan")).to_numpy()
    good = inside & np.isfinite(z) & (w >= wspec_min)
    gal = good & ~(ps >= 0.5)
    zg = z[gal]
    return {
        "n_rows": int(inside.sum()),
        "n_spec": int((inside & np.isfinite(z)).sum()),
        "n_good": int(good.sum()),
        "n_good_gal": int(gal.sum()),
        "gal_z_quantiles": np.percentile(zg, [5, 25, 50, 75, 95]).tolist()
        if zg.size
        else None,
        "max_sep_deg": float(ang_sep_deg(r[inside], d[inside], ra, dec).max())
        if inside.any()
        else None,
    }


def main(
    argv: list[str] | None = None,
    fetch: Fetch = http_get,
    loader: Callable | None = None,
) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--name", default="NEP_deep")
    ap.add_argument("--ra", type=float, default=270.0)
    ap.add_argument("--dec", type=float, default=66.5607)
    ap.add_argument("--offsets", default="0.5,1.0,2.0")
    ap.add_argument("--size", type=float, default=10.0, help="cutout side, arcmin")
    ap.add_argument(
        "--full", action="store_true", help="whole Level-2 frames, not cutouts"
    )
    ap.add_argument(
        "--zensus-box",
        type=float,
        default=None,
        help="side of the square for the zensus count, arcmin (default: the cutout size; none with --full)",
    )
    ap.add_argument("--check", type=int, default=3)
    ap.add_argument("--pilot", default="0", help="number of files, or 'all'")
    ap.add_argument(
        "--first",
        type=int,
        default=600,
        help="fetch a subset of this many, spread over detectors and time, before the rest",
    )
    ap.add_argument("--max-gb", type=float, default=25.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument(
        "--mirror",
        choices=["s3", "irsa"],
        default="s3",
        help="whole frames from IRSA's public S3 copy first (IBE as fallback), or IBE only",
    )
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--scratch", default="/scratch/job/cutout_check")
    ap.add_argument("--zensus", default="")
    ap.add_argument("--wspec-min", type=float, default=0.9)
    ap.add_argument("--no-loader", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if loader is None and not a.no_loader:
        from space_loaders import load_spherex_exposure as loader  # noqa: N813

    out: dict[str, Any] = {
        "field": a.name,
        "ra": a.ra,
        "dec": a.dec,
        "size_arcmin": None if a.full else a.size,
        "full_frames": a.full,
    }

    def url_of(r: dict[str, str]) -> list[str]:
        u = (
            r["access_url"]
            if a.full
            else cutout_url(r["access_url"], a.ra, a.dec, a.size)
        )
        return mirror_urls(u, a.mirror)

    def name_of(r: dict[str, str]) -> str:
        if a.full:
            return os.path.basename(urllib.parse.urlparse(r["access_url"]).path)
        return local_name(r["access_url"], a.size)

    def save(o: dict[str, Any]) -> None:
        tmp = a.out + ".part"
        with open(tmp, "w") as f:
            json.dump(o, f, indent=1, default=str)
        os.replace(tmp, a.out)

    rc = 0
    t0 = time.perf_counter()
    cols_all = obscore_columns(fetch)
    cols = [c for c in WANT_COLS if c in cols_all]
    if "access_url" not in cols:
        raise RuntimeError(f"spherex.obscore has no access_url column: {cols_all}")
    out["obscore_columns"] = cols_all
    rows_all = images_at(a.ra, a.dec, cols, fetch)
    rows = [r for r in rows_all if is_level2(r)]
    n_count = count_at(a.ra, a.dec, fetch)
    out["n_count_query"] = n_count
    if len(rows_all) < n_count:
        # a truncated listing would silently drop exposures
        out["truncated"] = f"listed {len(rows_all)} of {n_count} rows"
        print(f"[spherex] WARNING {out['truncated']}", flush=True)
        rc = 1
    out["images_at_centre"] = summarise_rows(rows)
    out["images_at_centre"]["n_all_levels"] = len(rows_all)
    out["images_at_centre"]["per_collection"] = dict(
        Counter(r.get("obs_collection", "") for r in rows)
    )
    n_direct = sum(
        "/ibe/data/" in r.get("access_url", "")
        and r["access_url"].split("?")[0].endswith(".fits")
        for r in rows
    )
    out["metadata_source"] = "spherex.obscore"
    if rows and n_direct < len(rows):
        # obscore's access_url is a datalink document; the files (and the cutout service) are on IBE
        rows = artifact_rows(a.ra, a.dec, fetch)
        cols = list(rows[0].keys()) if rows else ["access_url"]
        out["metadata_source"] = (
            "spherex.artifact x spherex.plane (obscore gives datalinks)"
        )
        out["files_at_centre"] = summarise_rows(rows)
    newest = newest_per_exposure(rows)
    out["exposures_at_centre"] = summarise_rows(newest)
    est_all = estsize_bytes(newest)
    out["exposures_at_centre"]["estimated_gb_full_frames"] = (
        est_all / 1e9 if est_all else None
    )
    print(
        f"[spherex] {a.name}: {len(rows)} Level-2 images hold the centre ({len(rows_all)} rows), "
        f"{len(newest)} distinct exposures; "
        f"per bandpass {out['images_at_centre']['per_bandpass']}; versions "
        f"{out['images_at_centre']['per_l2_version']} ({time.perf_counter() - t0:.0f}s)",
        flush=True,
    )
    meta_csv = os.path.splitext(a.out)[0] + "_images.csv"
    with open(meta_csv, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        wr.writerows(rows)
    out["images_csv"] = meta_csv
    save(out)

    offs = {}
    for r_off in [float(x) for x in a.offsets.split(",") if x.strip()]:
        for lab, (de, dn) in {
            "E": (r_off, 0),
            "N": (0, r_off),
            "W": (-r_off, 0),
            "S": (0, -r_off),
        }.items():
            ra1, dec1 = offset_point(a.ra, a.dec, de, dn)
            try:
                offs[f"{r_off:g}{lab}"] = {
                    "ra": ra1,
                    "dec": dec1,
                    "n": count_at(ra1, dec1, fetch),
                }
            except Exception as exc:  # noqa: BLE001
                offs[f"{r_off:g}{lab}"] = {
                    "ra": ra1,
                    "dec": dec1,
                    "error": str(exc)[:200],
                }
    out["counts_at_offsets"] = offs
    print(
        "[spherex] images at offsets: "
        + ", ".join(f"{k} {v.get('n', 'err')}" for k, v in offs.items()),
        flush=True,
    )

    zbox = a.zensus_box if a.zensus_box is not None else (0.0 if a.full else a.size)
    if a.zensus and zbox > 0:
        try:
            out["zensus_in_box"] = zensus_in_box(
                a.zensus, a.ra, a.dec, zbox, a.wspec_min
            )
            out["zensus_in_box"]["side_arcmin"] = zbox
            print(f"[zensus] in the {zbox:g}' box: {out['zensus_in_box']}", flush=True)
        except Exception as exc:  # noqa: BLE001
            out["zensus_in_box"] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
            rc = 1

    checks = []
    if a.check > 0 and newest:
        os.makedirs(a.scratch, exist_ok=True)
        for r in spread_selection(newest, a.check):
            urls = url_of(r)
            url = urls[-1]
            path = os.path.join(a.scratch, name_of(r))
            try:
                got = fetch_to(urls, path, fetch)
                c = check_cutout(path, a.ra, a.dec, loader)
                c.update(got, url=url, bandpass=r.get("energy_bandpassname"))
            except Exception as exc:  # noqa: BLE001
                c = {"url": url, "error": f"{type(exc).__name__}: {exc}"[:400]}
                rc = 1
            checks.append(c)
            short = {k: v for k, v in c.items() if k not in ("hdus", "url", "source")}
            short["hdus"] = [
                f"{h['extname'] or h['i']}{h['naxis']}" for h in c.get("hdus", [])
            ]
            print(f"[check] {json.dumps(short, default=str)}", flush=True)
    out["checks"] = checks
    save(out)  # the checks survive a job stopped during the long fetch

    sizes = [c["bytes"] for c in checks if "bytes" in c]
    n_pilot = len(newest) if a.pilot.strip().lower() == "all" else int(a.pilot)
    if n_pilot > 0:
        pilot: dict[str, Any] = {"requested": a.pilot}
        sel = fetch_order(newest, n_pilot, a.first)
        est_meta = estsize_bytes(sel) if a.full else None
        est_check = len(sel) * (float(np.mean(sizes)) if sizes else float("nan"))
        est = (est_meta if est_meta is not None else est_check) / 1e9
        pilot.update(
            selected=len(sel),
            first=min(a.first, len(sel)),
            estimated_gb=est,
            estimated_gb_from_metadata=est_meta / 1e9 if est_meta else None,
            estimated_gb_from_checks=est_check / 1e9 if sizes else None,
        )
        print(f"[pilot] {len(sel)} files, about {est:.1f} GB", flush=True)
        if not sizes or not a.data_dir:
            pilot["skipped"] = "no checked file" if not sizes else "no --data-dir"
            rc = 1
        elif est > a.max_gb:
            pilot["skipped"] = f"estimated {est:.1f} GB exceeds --max-gb {a.max_gb:g}"
        else:
            os.makedirs(a.data_dir, exist_ok=True)
            t1 = time.perf_counter()
            man = os.path.join(a.data_dir, "manifest.csv")
            fields = [
                "file",
                "url",
                "obs_id",
                "bandpass",
                "t_min",
                "bytes",
                "sha256",
                "source",
                "status",
            ]
            done: dict[str, dict[str, str]] = {}
            if os.path.exists(man):
                with open(man, newline="") as f:
                    done = {
                        r["file"]: r
                        for r in csv.DictReader(f)
                        if r.get("status") == "ok"
                    }
            lock = threading.Lock()
            new_man = not os.path.exists(man)
            mf = open(man, "a", newline="")
            wr = csv.DictWriter(mf, fieldnames=fields)
            if new_man:
                wr.writeheader()

            def one(r: dict[str, str]) -> dict[str, Any]:
                urls = url_of(r)
                url = urls[-1]
                name = name_of(r)
                path = os.path.join(a.data_dir, name)
                rec = {
                    "file": name,
                    "url": url,
                    "obs_id": r.get("obs_id", ""),
                    "bandpass": r.get("energy_bandpassname", ""),
                    "t_min": r.get("t_min", ""),
                }
                if os.path.exists(path):
                    prev = done.get(name, {})
                    rec.update(
                        bytes=os.path.getsize(path),
                        sha256=prev.get("sha256", ""),
                        status="present",
                    )
                    return rec
                try:
                    rec.update(fetch_to(urls, path, fetch), status="ok")
                except Exception as exc:  # noqa: BLE001
                    rec.update(status=f"error: {exc}"[:300])
                with lock:
                    wr.writerow(rec)
                    mf.flush()
                return rec

            recs = []
            with cf.ThreadPoolExecutor(max(1, a.workers)) as ex:
                for i, rec in enumerate(ex.map(one, sel), 1):
                    recs.append(rec)
                    if i % 200 == 0 or i == len(sel):
                        gb = sum(int(x.get("bytes") or 0) for x in recs) / 1e9
                        dt = time.perf_counter() - t1
                        print(
                            f"[pilot] {i}/{len(sel)} files, {gb:.1f} GB, {dt:.0f}s",
                            flush=True,
                        )
            mf.close()
            st = Counter(
                "error" if str(x["status"]).startswith("error") else x["status"]
                for x in recs
            )
            pilot.update(
                status=dict(st),
                per_bandpass=dict(Counter(x["bandpass"] for x in recs)),
                gb=sum(int(x.get("bytes") or 0) for x in recs) / 1e9,
                seconds=time.perf_counter() - t1,
                manifest=man,
                data_dir=a.data_dir,
            )
            if st.get("error"):
                rc = 1
        out["pilot"] = pilot
        print(f"[pilot] {json.dumps(pilot)}", flush=True)

    save(out)
    print(
        f"[spherex] wrote {a.out} and {meta_csv} in {time.perf_counter() - t0:.0f}s",
        flush=True,
    )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
