"""How many zensus spectroscopic redshifts lie around candidate fields for the SPHEREx-alone test (One Sky v7
track A, scouting after run A2d; ROADMAP_AND_HANDOFF.md 5.15).

The SMACS box has four spec-z galaxies, all cluster members at z = 0.39, so it cannot tell learned spectra
from frozen ones: the next field needs many spec-z over a range of redshifts, and deep SPHEREx coverage. This
reads a published all-sky zensus HATS catalogue (only the partitions, at whatever orders it has, that touch each
field's largest disc), and prints, per field and radius: all rows, rows with a spec-z, those with a good
quality weight (`wspec >= --wspec-min`), how they split into stars and galaxies (`prob_str`), the galaxies'
redshift distribution, the surveys they come from (`ref`), and rows with a photo-z. Optionally (`--irsa`)
it also counts the SPHEREx Level-2 images whose footprint holds each field centre (IRSA TAP, metadata only).

Reads catalogue partitions in place on CANFAR; writes one JSON. No catalogue rows leave the session.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time
import urllib.parse
import urllib.request
from typing import Any

import numpy as np

FIELDS = {
    "SMACS0723": (110.8375, -73.4542),
    "SEP_deep": (90.0, -66.5607),
    "NEP_deep": (270.0, 66.5607),
    "EDF_North": (269.733, 66.018),
    "EDF_Fornax": (52.932, -28.088),
    "EDF_South": (61.241, -48.423),
    "COSMOS": (150.1191, 2.2058),
    "XMM_LSS": (35.7, -4.75),
}
Z_EDGES = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 7.0]
WANT = [
    "ra",
    "dec",
    "zspec",
    "zspec_err",
    "wspec",
    "zphot",
    "prob_gal",
    "prob_str",
    "ref",
]


def partition_files(catalog: str, order: int, npix: int) -> list[str]:
    """The parquet files of HATS partition (order, npix): `Dir=<10000 block>/Npix=<n>.parquet` or a folder."""
    base = os.path.join(catalog, "dataset", f"Norder={order}")
    d = (npix // 10000) * 10000
    out = glob.glob(os.path.join(base, f"Dir={d}", f"Npix={npix}.parquet"))
    out += glob.glob(os.path.join(base, f"Dir={d}", f"Npix={npix}", "*.parquet"))
    return sorted(out)


def catalog_partitions(catalog: str) -> list[tuple[int, int]]:
    """(order, npix) of every partition: `partition_info.csv` (Norder, Npix) when present, else the files."""
    info = os.path.join(catalog, "partition_info.csv")
    out: set[tuple[int, int]] = set()
    if os.path.exists(info):
        with open(info) as f:
            head = [h.strip() for h in f.readline().split(",")]
            io, ip = head.index("Norder"), head.index("Npix")
            for line in f:
                v = line.strip().split(",")
                if len(v) > max(io, ip) and v[io].strip().isdigit():
                    out.add((int(v[io]), int(v[ip])))
    else:
        for f in glob.glob(
            os.path.join(catalog, "dataset", "Norder=*", "Dir=*", "Npix=*")
        ):
            o = int(f.split("Norder=")[1].split(os.sep)[0])
            n = int(f.rsplit("Npix=", 1)[1].split(".")[0].split(os.sep)[0])
            out.add((o, n))
    return sorted(out)


def disc_partition_files(
    catalog: str, parts: list[tuple[int, int]], ra: float, dec: float, radius_deg: float
) -> list[str]:
    """Files of the partitions (any mix of orders) that overlap the disc."""
    files: list[str] = []
    for order in sorted({o for o, _ in parts}):
        hit = set(disc_pixels(order, ra, dec, radius_deg))
        files += [
            f
            for o, n in parts
            if o == order and n in hit
            for f in partition_files(catalog, o, n)
        ]
    return files


def disc_pixels(order: int, ra: float, dec: float, radius_deg: float) -> list[int]:
    """NESTED order-`order` pixels that overlap the disc (torchsky's healpy-compatible inclusive query)."""
    import torch
    from torchsky.sphere.healpix import query_disc

    th, ph = math.radians(90.0 - dec), math.radians(ra)
    vec = [math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)]
    pix = query_disc(
        2**order,
        torch.tensor(vec, dtype=torch.float64),
        math.radians(radius_deg),
        inclusive=True,
        nest=True,
    )
    return sorted(int(p) for p in pix.tolist())


def ang_sep_deg(
    ra1: np.ndarray, dec1: np.ndarray, ra0: float, dec0: float
) -> np.ndarray:
    r1, d1, r0, d0 = map(np.radians, (ra1, dec1, ra0, dec0))
    s = (
        np.sin((d1 - d0) / 2) ** 2
        + np.cos(d1) * np.cos(d0) * np.sin((r1 - r0) / 2) ** 2
    )
    return np.degrees(2 * np.arcsin(np.sqrt(np.clip(s, 0.0, 1.0))))


def _col(df: Any, name: str, n: int) -> np.ndarray:
    if name not in df.columns:
        return np.full(n, np.nan)
    return df[name].cast(float, strict=False).fill_null(float("nan")).to_numpy()


def field_stats(
    df: Any, sep: np.ndarray, radius: float, wspec_min: float
) -> dict[str, Any]:
    n = len(df)
    inside = sep <= radius
    zs, ws = _col(df, "zspec", n), _col(df, "wspec", n)
    pstr, zp = _col(df, "prob_str", n), _col(df, "zphot", n)
    has_z = inside & np.isfinite(zs)
    good = has_z & np.isfinite(ws) & (ws >= wspec_min)
    star = good & np.isfinite(pstr) & (pstr >= 0.5)
    gal = good & ~star
    zg = zs[gal]
    hist = (
        np.histogram(zg, bins=Z_EDGES)[0].tolist()
        if zg.size
        else [0] * (len(Z_EDGES) - 1)
    )
    refs: dict[str, int] = {}
    if "ref" in df.columns and gal.any():
        vc = (
            df.filter(gal)["ref"]
            .cast(str, strict=False)
            .value_counts(sort=True)
            .head(8)
        )
        refs = {str(r[0]): int(r[1]) for r in vc.iter_rows()}
    area = 2 * math.pi * (1 - math.cos(math.radians(radius))) * (180 / math.pi) ** 2
    return {
        "radius_deg": radius,
        "area_deg2": area,
        "n_rows": int(inside.sum()),
        "n_zspec": int(has_z.sum()),
        "n_zspec_good": int(good.sum()),
        "n_good_star": int(star.sum()),
        "n_good_gal": int(gal.sum()),
        "good_gal_per_deg2": float(gal.sum() / area),
        "gal_z_quantiles": np.percentile(zg, [5, 25, 50, 75, 95]).tolist()
        if zg.size
        else None,
        "gal_z_hist": {"edges": Z_EDGES, "counts": hist},
        "top_refs": refs,
        "n_zphot": int((inside & np.isfinite(zp)).sum()),
    }


def irsa_spherex_count(ra: float, dec: float, timeout: float = 90.0) -> dict[str, Any]:
    """SPHEREx Level-2 images whose footprint holds (ra, dec), per bandpass (IRSA TAP; best effort)."""
    q = (
        "SELECT energy_bandpassname, COUNT(*) AS n FROM spherex.obscore WHERE "
        f"CONTAINS(POINT('ICRS', {ra:.5f}, {dec:.5f}), s_region) = 1 GROUP BY energy_bandpassname"
    )
    url = "https://irsa.ipac.caltech.edu/TAP/sync?" + urllib.parse.urlencode(
        {"QUERY": q, "LANG": "ADQL", "FORMAT": "csv"}
    )
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            text = r.read().decode("utf-8", "replace")
    except Exception as exc:  # noqa: BLE001 (report, do not fail the scouting job)
        return {"error": f"{type(exc).__name__}: {exc}"[:300]}
    rows = [ln.split(",") for ln in text.strip().splitlines()[1:] if ln.strip()]
    per = {
        r[0].strip('"'): int(r[1])
        for r in rows
        if len(r) >= 2 and r[1].strip().isdigit()
    }
    return {"per_bandpass": per, "total": int(sum(per.values()))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--catalog", default="/arc/projects/hats/zensus/20261019/zensus_20261019"
    )
    ap.add_argument("--radii", default="0.25,1,3,5")
    ap.add_argument("--fields", default=",".join(FIELDS))
    ap.add_argument("--wspec-min", type=float, default=0.9)
    ap.add_argument("--irsa", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import polars as pl

    radii = [float(r) for r in a.radii.split(",")]
    out: dict[str, Any] = {
        "catalog": a.catalog,
        "wspec_min": a.wspec_min,
        "fields": {},
    }
    schema_shown = False
    parts = catalog_partitions(a.catalog)
    orders = sorted({o for o, _ in parts})
    print(
        f"[zensus] {a.catalog}: {len(parts)} partitions at orders {orders}", flush=True
    )
    out["partition_orders"] = orders
    for name in a.fields.split(","):
        ra0, dec0 = FIELDS[name]
        t0 = time.perf_counter()
        files = disc_partition_files(a.catalog, parts, ra0, dec0, max(radii))
        if not files:
            print(f"[zensus] {name}: no partition files in the disc", flush=True)
            out["fields"][name] = {"error": "no partition files"}
            continue
        schema = pl.read_parquet_schema(files[0])
        if not schema_shown:
            print(
                "[zensus] schema: " + ", ".join(f"{k}:{v}" for k, v in schema.items()),
                flush=True,
            )
            out["schema"] = {k: str(v) for k, v in schema.items()}
            schema_shown = True
        cols = [c for c in WANT if c in schema]
        df = pl.concat(
            [pl.read_parquet(f, columns=cols) for f in files], how="vertical_relaxed"
        )
        sep = ang_sep_deg(_col(df, "ra", len(df)), _col(df, "dec", len(df)), ra0, dec0)
        stats = [field_stats(df, sep, r, a.wspec_min) for r in radii]
        rec: dict[str, Any] = {
            "ra": ra0,
            "dec": dec0,
            "n_partitions": len(files),
            "radii": stats,
        }
        if a.irsa:
            rec["spherex_l2_images"] = irsa_spherex_count(ra0, dec0)
        out["fields"][name] = rec
        for s in stats:
            q = s["gal_z_quantiles"]
            print(
                f"[zensus] {name} r<{s['radius_deg']:g} deg ({s['area_deg2']:.3g} deg2): rows {s['n_rows']}, spec-z "
                f"{s['n_zspec']}, good {s['n_zspec_good']} (stars {s['n_good_star']}, galaxies {s['n_good_gal']}, "
                f"{s['good_gal_per_deg2']:.3g}/deg2); galaxy z 5/25/50/75/95% "
                + ("-" if q is None else "/".join(f"{v:.2f}" for v in q))
                + f"; z hist {s['gal_z_hist']['counts']}; photo-z {s['n_zphot']}; refs {s['top_refs']}",
                flush=True,
            )
        if a.irsa:
            print(
                f"[zensus] {name} SPHEREx L2 images at the centre: {rec['spherex_l2_images']}",
                flush=True,
            )
        print(
            f"[zensus] {name}: {len(files)} partitions read in {time.perf_counter() - t0:.0f}s",
            flush=True,
        )
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"[zensus] wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
