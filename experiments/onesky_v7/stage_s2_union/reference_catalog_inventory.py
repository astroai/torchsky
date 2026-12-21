"""Reference catalogues for a catalogue-seeded SPHEREx scene at a field (One Sky v7 track A, scouting 2 for the
NEP deep field; ROADMAP_AND_HANDOFF.md 5.15).

At SMACS the scene (positions, shapes, flux priors) came from JWST. A wide field needs a reference catalogue
instead, deeper than SPHEREx, with photometry that brackets 0.75-5 um. This reports, read only:

1. HATS catalogues under `--hats-roots`: every folder with a HATS `hats.properties` (or older `properties`) file
   of an object catalogue, and the primary table of every HATS collection (margin caches and indexes skipped), with its total rows, its columns, and the rows inside a disc of
   `--radius` degrees around the field (only the partitions touching the disc are read, ra/dec columns only).
2. `--list-roots`: the names one or two levels down (`<root>:<depth>`, default 2) under other roots (survey
   projects whose layout is not known yet), with a time limit per folder.
3. IRSA TAP tables whose names match `--irsa-like` (Euclid, WISE ...), with their rows in the disc.
4. Legacy Surveys sweep files covering the disc, from the public directory listings in `--sweep-urls` (names
   and sizes; no data).

Writes one JSON.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import os
import re
import time
from typing import Any

from spherex_field_inventory import Fetch, http_get, tap_query
from zensus_field_counts import ang_sep_deg, catalog_partitions, disc_partition_files

SKIP_DIRS = {"dataset", "margin", "index", ".ipynb_checkpoints", "__pycache__"}
RA_NAMES = ["ra", "right_ascension", "ra_obj", "raj2000", "ra_icrs", "ra_deg"]
DEC_NAMES = ["dec", "declination", "dec_obj", "dej2000", "dec_icrs", "dec_deg"]
SWEEP_RE = re.compile(r"sweep-(\d{3})([pm])(\d{3})-(\d{3})([pm])(\d{3})\.fits")


def read_properties(path: str) -> dict[str, str]:
    out = {}
    with open(path, errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


PROPERTY_FILES = (
    "hats.properties",
    "properties",
)  # current hats, then hats-import <= 0.5


def find_hats_catalogs(
    root: str, max_depth: int = 4, budget_s: float = 300.0
) -> list[dict[str, Any]]:
    """Object catalogues under root: folders holding a `dataset/` folder and a `hats.properties` (current hats)
    or `properties` (hats-import <= 0.5) file with dataproduct_type object or unset. A HATS collection
    (`collection.properties`) yields its primary table (`hats_primary_table_url`) only, with the collection's
    path; margin and index catalogues are skipped. Unreadable folders are kept as `error` entries."""
    found: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    stack = [(root, 0, None)]
    while stack:
        d, depth, collection = stack.pop()
        if time.perf_counter() - t0 > budget_s:
            found.append({"path": d, "error": "time budget exhausted"})
            break
        try:
            entries = list(os.scandir(d))
        except OSError as exc:
            found.append({"path": d, "error": str(exc)[:200]})
            continue
        names = {e.name for e in entries}
        if "collection.properties" in names:
            cprops = read_properties(os.path.join(d, "collection.properties"))
            primary = cprops.get("hats_primary_table_url", "").strip().strip("/")
            if not primary:
                found.append(
                    {"path": d, "error": "collection without hats_primary_table_url"}
                )
            else:
                stack.append((os.path.join(d, primary), depth + 1, d))
            continue
        pfile = next((n for n in PROPERTY_FILES if n in names), None)
        if pfile and "dataset" in names:
            props = read_properties(os.path.join(d, pfile))
            kind = props.get("dataproduct_type", "object").lower()
            if kind in ("object", "catalog", ""):
                rec: dict[str, Any] = {"path": d, "properties": props}
                if collection:
                    rec["collection"] = collection
                found.append(rec)
            continue
        if depth >= max_depth:
            continue
        for e in sorted(entries, key=lambda e: e.name, reverse=True):
            if (
                e.is_dir(follow_symlinks=False)
                and e.name not in SKIP_DIRS
                and not e.name.startswith("Norder=")
            ):
                stack.append((e.path, depth + 1, None))
    return found


def _first_partition_file(catalog: str) -> str | None:
    for o, n in catalog_partitions(catalog)[:50]:
        from zensus_field_counts import partition_files

        fs = partition_files(catalog, o, n)
        if fs:
            return fs[0]
    return None


def catalog_columns(catalog: str) -> list[str]:
    """Every column: the schema in `dataset/_common_metadata` when present, else the first partition's."""
    import polars as pl

    common = os.path.join(catalog, "dataset", "_common_metadata")
    if os.path.exists(common):
        try:
            import pyarrow.parquet as pq

            return list(pq.read_schema(common).names)
        except ImportError:
            return list(pl.read_parquet_schema(common).keys())
    f = _first_partition_file(catalog)
    return list(pl.read_parquet_schema(f).keys()) if f else []


def radec_names(
    cols: list[str], props: dict[str, str]
) -> tuple[str | None, str | None]:
    ra, dec = props.get("hats_col_ra"), props.get("hats_col_dec")
    low = {c.lower(): c for c in cols}
    if ra not in cols:
        ra = next((low[n] for n in RA_NAMES if n in low), None)
    if dec not in cols:
        dec = next((low[n] for n in DEC_NAMES if n in low), None)
    return ra, dec


def hats_disc_count(
    catalog: str, ra_col: str, dec_col: str, ra: float, dec: float, radius: float
) -> dict[str, Any]:
    import polars as pl

    files = disc_partition_files(catalog, catalog_partitions(catalog), ra, dec, radius)
    if not files:
        return {"n_disc": 0, "files": 0}
    df = pl.scan_parquet(files).select([ra_col, dec_col]).collect()
    sep = ang_sep_deg(
        df[ra_col].cast(float).to_numpy(), df[dec_col].cast(float).to_numpy(), ra, dec
    )
    n = int((sep <= radius).sum())
    return {
        "n_disc": n,
        "files": len(files),
        "per_arcmin2": n / (math.pi * (radius * 60.0) ** 2),
    }


def inventory_hats(
    roots: list[str], ra: float, dec: float, radius: float
) -> list[dict[str, Any]]:
    out = []
    for root in roots:
        if not os.path.isdir(root):
            out.append({"root": root, "error": "not a folder"})
            continue
        for c in find_hats_catalogs(root):
            rec: dict[str, Any] = {"path": c["path"]}
            if c.get("collection"):
                rec["collection"] = c["collection"]
            if "error" in c:
                rec["error"] = c["error"]
                out.append(rec)
                continue
            props = c["properties"]
            rec["nrows"] = props.get("hats_nrows") or props.get("total_rows")
            rec["title"] = (
                props.get("obs_title")
                or props.get("obs_collection")
                or os.path.basename(c["path"])
            )
            t0 = time.perf_counter()
            try:
                cols = catalog_columns(c["path"])
                rec["n_columns"], rec["columns"] = len(cols), cols
                ra_c, dec_c = radec_names(cols, props)
                rec["ra_dec_columns"] = [ra_c, dec_c]
                if ra_c and dec_c:
                    rec.update(hats_disc_count(c["path"], ra_c, dec_c, ra, dec, radius))
            except Exception as exc:  # noqa: BLE001 (report and go on)
                rec["error"] = f"{type(exc).__name__}: {exc}"[:300]
            rec["seconds"] = round(time.perf_counter() - t0, 1)
            print(
                f"[hats] {rec['path']}: rows {rec.get('nrows')}, {rec.get('n_columns')} columns, "
                f"{rec.get('n_disc', 'n/a')} in the disc {rec.get('error', '')}",
                flush=True,
            )
            out.append(rec)
    return out


def list_tree(
    root: str, depth: int = 2, timeout_s: float = 60.0, cap: int = 200
) -> dict[str, Any]:
    """Folder names `depth` levels under root; each listing runs in a thread with a time limit."""
    pool = cf.ThreadPoolExecutor(1)

    def ls(d: str) -> list[str] | str:
        fut = pool.submit(
            lambda: sorted(e.name + ("/" if e.is_dir() else "") for e in os.scandir(d))
        )
        try:
            return fut.result(timeout=timeout_s)
        except cf.TimeoutError:
            return f"timed out after {timeout_s:g}s"
        except OSError as exc:
            return str(exc)[:200]

    out: dict[str, Any] = {}
    top = ls(root)
    out[root] = top if isinstance(top, str) else top[:cap]
    if depth > 1 and isinstance(top, list):
        for name in top[:cap]:
            if name.endswith("/") and name[:-1] not in SKIP_DIRS:
                sub = ls(os.path.join(root, name[:-1]))
                out[os.path.join(root, name[:-1])] = (
                    sub if isinstance(sub, str) else sub[:cap]
                )
    pool.shutdown(wait=False, cancel_futures=True)
    return out


def irsa_tables(patterns: list[str], fetch: Fetch = http_get) -> list[dict[str, str]]:
    cond = " OR ".join(f"LOWER(table_name) LIKE '%{p.lower()}%'" for p in patterns)
    return tap_query(
        f"SELECT table_name, description FROM TAP_SCHEMA.tables WHERE {cond}", fetch
    )


def irsa_disc_count(
    table: str, ra: float, dec: float, radius: float, fetch: Fetch = http_get
) -> dict[str, Any]:
    cols = [
        r["column_name"]
        for r in tap_query(
            f"SELECT column_name FROM TAP_SCHEMA.columns WHERE table_name = '{table}'",
            fetch,
        )
    ]
    ra_c, dec_c = radec_names(cols, {})
    if not (ra_c and dec_c):
        return {"table": table, "n_columns": len(cols), "error": "no ra/dec columns"}
    q = (
        f"SELECT COUNT(*) AS n FROM {table} WHERE CONTAINS(POINT('ICRS', {ra_c}, {dec_c}), "
        f"CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {radius:.6f})) = 1"
    )
    rows = tap_query(q, fetch)
    n = int(next(iter(rows[0].values()))) if rows else 0
    return {
        "table": table,
        "n_columns": len(cols),
        "columns": cols[:300],
        "ra_dec_columns": [ra_c, dec_c],
        "n_disc": n,
    }


def sweep_box(name: str) -> tuple[float, float, float, float] | None:
    m = SWEEP_RE.search(name)
    if not m:
        return None
    r0, s0, d0, r1, s1, d1 = m.groups()
    return (
        float(r0),
        float(r1),
        (1 if s0 == "p" else -1) * float(d0),
        (1 if s1 == "p" else -1) * float(d1),
    )


def disc_bounds(
    ra: float, dec: float, radius: float
) -> tuple[float, float, float, float]:
    """RA/Dec bounds of a disc (RA span from the widest latitude), RA may wrap."""
    dmin, dmax = max(-90.0, dec - radius), min(90.0, dec + radius)
    c = min(math.cos(math.radians(dmin)), math.cos(math.radians(dmax)))
    dra = (
        180.0
        if c <= 1e-9 or radius >= 90 - abs(dec)
        else min(
            180.0, math.degrees(math.asin(min(1.0, math.sin(math.radians(radius)) / c)))
        )
    )
    return ra - dra, ra + dra, dmin, dmax


def sweeps_covering(
    names: list[str], ra: float, dec: float, radius: float
) -> list[str]:
    lo, hi, dmin, dmax = disc_bounds(ra, dec, radius)
    out = []
    for n in names:
        b = sweep_box(n)
        if b is None:
            continue
        r0, r1, d0, d1 = b
        if d1 < dmin or d0 > dmax:
            continue
        hit = any(r1 >= lo + s and r0 <= hi + s for s in (-360.0, 0.0, 360.0))
        if hit:
            out.append(n)
    return sorted(set(out))


def legacy_sweeps(
    url: str, ra: float, dec: float, radius: float, fetch: Fetch = http_get
) -> dict[str, Any]:
    html = fetch(url, 120.0).decode("utf-8", "replace")
    names = sorted({m.group(0) for m in SWEEP_RE.finditer(html)})
    hit = sweeps_covering(names, ra, dec, radius)
    sizes = {}
    for n in hit:
        m = re.search(re.escape(n) + r"</a>\s*[\d-]+\s+[\d:]+\s+([\d.]+[KMGT]?)", html)
        sizes[n] = m.group(1) if m else None
    return {"url": url, "n_files": len(names), "covering": hit, "sizes": sizes}


def main(argv: list[str] | None = None, fetch: Fetch = http_get) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--name", default="NEP_deep")
    ap.add_argument("--ra", type=float, default=270.0)
    ap.add_argument("--dec", type=float, default=66.5607)
    ap.add_argument("--radius", type=float, default=0.1)
    ap.add_argument("--hats-roots", default="/arc/projects/hats")
    ap.add_argument("--list-roots", default="")
    ap.add_argument("--irsa-like", default="euclid,wise,unwise")
    ap.add_argument(
        "--sweep-urls",
        default="https://portal.nersc.gov/cfs/cosmo/data/legacysurvey/dr9/north/sweep/9.0/",
    )
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out: dict[str, Any] = {
        "field": a.name,
        "ra": a.ra,
        "dec": a.dec,
        "radius_deg": a.radius,
    }
    t0 = time.perf_counter()
    roots = [r for r in a.hats_roots.split(",") if r]
    out["hats"] = inventory_hats(roots, a.ra, a.dec, a.radius)
    out["listings"] = {}
    for spec in [r for r in a.list_roots.split(",") if r]:
        r, _, depth = spec.partition(":")
        out["listings"].update(list_tree(r, depth=int(depth or 2)))
        print(f"[list] {r}: {json.dumps(out['listings'].get(r))[:400]}", flush=True)
    irsa: dict[str, Any] = {}
    patterns = [p for p in a.irsa_like.split(",") if p]
    try:
        if not patterns:
            raise LookupError("not asked (--irsa-like empty)")
        tabs = irsa_tables(patterns, fetch)
        irsa["tables"] = tabs
        counts = []
        for t in tabs[:20]:
            try:
                counts.append(
                    irsa_disc_count(t["table_name"], a.ra, a.dec, a.radius, fetch)
                )
            except Exception as exc:  # noqa: BLE001
                counts.append(
                    {
                        "table": t["table_name"],
                        "error": f"{type(exc).__name__}: {exc}"[:300],
                    }
                )
            c = counts[-1]
            print(
                f"[irsa] {c['table']}: {c.get('n_disc', c.get('error'))} in the disc",
                flush=True,
            )
        irsa["counts"] = counts
    except LookupError as exc:
        irsa["skipped"] = str(exc)
    except Exception as exc:  # noqa: BLE001
        irsa["error"] = f"{type(exc).__name__}: {exc}"[:300]
    out["irsa"] = irsa
    sweeps = []
    for u in [u for u in a.sweep_urls.split(",") if u]:
        try:
            sweeps.append(legacy_sweeps(u, a.ra, a.dec, a.radius, fetch))
        except Exception as exc:  # noqa: BLE001
            sweeps.append({"url": u, "error": f"{type(exc).__name__}: {exc}"[:300]})
        print(f"[sweeps] {json.dumps(sweeps[-1])[:500]}", flush=True)
    out["legacy_sweeps"] = sweeps
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1, default=str)
    print(f"[reference] wrote {a.out} in {time.perf_counter() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
