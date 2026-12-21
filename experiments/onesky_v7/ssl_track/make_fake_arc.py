"""A stand-in for the W1 inputs on /arc, from synthetic coadds, for dry runs of the launcher.

Writes, under DIR:
  pdr3_dud/calexp-HSC-{G,I}-9813-4%252C4.fits   HSC-like afw files (PhotoCalib zero point)
  vault/clauds/tilesv5/Mega-u_9813_4c4[.weight].fits   CLAUDS-like tile (read via PATH_MAP)
  ultravista/UVISTA_Ks_dr6[.weight].fits         UltraVISTA-like mosaic
  external_bands.parquet                          the external index, as on /arc
  specz.parquet                                   a table of the synthetic sources with a
                                                  redshift that follows their SED slope
  zensus/cosmos_field/merged_specz{,_holdout}/final  the same as zensus-like HATS catalogues
                                                  (with stars, low-quality rows and rows far
                                                  off the coadds), for ZENSUS_DIR
  clauds_pz/COSMOS-HSCpipe-Phosphoros.fits,       CLAUDS-like photo-z tables (FITS, with
  clauds_pz/COSMOS_11bands-SExtractor-Lephare.fits  background rows, missing sources and
                                                  -99 values), for CLAUDS_PZ_DIR

All patches sit at the COSMOS tangent point and are `--size` pixels on a side (large enough
for HEALPix cells at `NSIDE=8192` to hold train, stop and tune cells). `--extra-field XMM-LSS`
(repeatable) adds a field at its own tangent point (HSC g, i of its middle tract and a CLAUDS
u tile, other sources) for `EXTRA_FIELDS` or `UNSEEN_FIELDS`. Then, for example:

  python make_fake_arc.py /tmp/fake
  stage_scripts.sh /tmp/fake/scripts
  SCRIPTS=/tmp/fake/scripts OUT=/tmp/fake/out SCRATCH=/tmp/fake/scratch PY=$(which python) \\
    HSC_DIR=/tmp/fake/pdr3_dud INDEX=/tmp/fake/external_bands.parquet \\
    PATH_MAP="vos:clauds=/tmp/fake/vault/clauds" NSIDE=8192 STEPS=4 DEVICE=cpu TESTS=0 \\
    WORKERS=0 N_INJECT=20 GRID_STEP=30 SPECZ=/tmp/fake/specz.parquet bash run_ssl_wide_w1.sh
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
for _p in (_HERE, _HERE.parent / "stage_s2_union"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ssl_synth import SYNTH_COADD_BANDS, tan_header, write_synthetic_coadds  # noqa: E402
from ssl_wide_manifest import FIELDS  # noqa: E402


def make_fake_arc(
    out: str | Path,
    *,
    size: int = 1500,
    n_src: int = 400,
    seed: int = 0,
    extra_fields: tuple[str, ...] = (),
):
    import pyarrow as pa
    import pyarrow.parquet as pq

    out = Path(out)
    cos = FIELDS["COSMOS"]
    bands = tuple(replace(b, size_px=size) for b in SYNTH_COADD_BANDS)
    recs = write_synthetic_coadds(
        str(out / "synth"),
        seed=seed,
        n_src=n_src,
        ra0=cos.ra0_deg,
        dec0=cos.dec0_deg,
        bands=bands,
    )
    by = {r.band: r for r in recs}
    hsc = out / "pdr3_dud"
    hsc.mkdir(parents=True, exist_ok=True)
    for band in ("g", "i"):
        shutil.copy(
            by[band].image_path, hsc / f"calexp-HSC-{band.upper()}-9813-4%252C4.fits"
        )
    tiles = out / "vault" / "clauds" / "tilesv5"
    tiles.mkdir(parents=True, exist_ok=True)
    shutil.copy(by["u"].image_path, tiles / "Mega-u_9813_4c4.fits")
    shutil.copy(by["u"].noise_path, tiles / "Mega-u_9813_4c4.weight.fits")
    uv = out / "ultravista"
    uv.mkdir(exist_ok=True)
    shutil.copy(by["Ks"].image_path, uv / "UVISTA_Ks_dr6.fits")
    shutil.copy(by["Ks"].noise_path, uv / "UVISTA_Ks_dr6.weight.fits")
    ks = next(b for b in bands if b.band == "Ks")
    cards = tan_header(
        ks.size_px,
        ks.size_px,
        ks.pix_scale_arcsec,
        cos.ra0_deg,
        cos.dec0_deg,
        ks.rot_deg,
    )
    base = {
        "image_hdu": 0,
        "noise_hdu": 0,
        "noise_kind": "inverse_variance",
        "zero_point_ab": 30.0,
        "njy_per_count": 3.631,
        "mask": None,
        "mask_hdu": None,
        "mask_bad_bits": -1,
        "group": None,
        "tile_id": None,
        "wcs_cards": None,
        "nx": None,
        "ny": None,
    }
    rows = [
        {
            **base,
            "source": "CLAUDS-U",
            "kind": "grid",
            "band": "u",
            "tract": 9813,
            "patch": "4,4",
            "image": "vos:clauds/tilesv5/Mega-u_9813_4c4.fits",
            "noise": "vos:clauds/tilesv5/Mega-u_9813_4c4.weight.fits",
        },
        {
            **base,
            "source": "UltraVISTA",
            "kind": "native",
            "band": "UVISTA-Ks",  # as the /arc index writes it
            "tile_id": "dr6",
            "wcs_cards": json.dumps(cards),
            "nx": ks.size_px,
            "ny": ks.size_px,
            "image": str(uv / "UVISTA_Ks_dr6.fits"),
            "noise": str(uv / "UVISTA_Ks_dr6.weight.fits"),
        },
    ]
    for j, extra_field in enumerate(extra_fields):
        if extra_field == "COSMOS" or extra_field not in FIELDS:
            raise ValueError(f"extra field must be another known field: {extra_field}")
        fx = FIELDS[extra_field]
        tract = fx.tracts[len(fx.tracts) // 2]
        rx = write_synthetic_coadds(
            str(out / f"synth_{extra_field}"),
            seed=seed + 1 + j,
            n_src=n_src,
            ra0=fx.ra0_deg,
            dec0=fx.dec0_deg,
            bands=tuple(b for b in bands if b.band in ("g", "i", "u")),
        )
        bx = {r.band: r for r in rx}
        for band in ("g", "i"):
            shutil.copy(
                bx[band].image_path,
                hsc / f"calexp-HSC-{band.upper()}-{tract}-4%252C4.fits",
            )
        shutil.copy(bx["u"].image_path, tiles / f"Mega-u_{tract}_4c4.fits")
        shutil.copy(bx["u"].noise_path, tiles / f"Mega-u_{tract}_4c4.weight.fits")
        rows.append(
            {
                **rows[0],
                "tract": tract,
                "image": f"vos:clauds/tilesv5/Mega-u_{tract}_4c4.fits",
                "noise": f"vos:clauds/tilesv5/Mega-u_{tract}_4c4.weight.fits",
            }
        )
    pq.write_table(pa.Table.from_pylist(rows), out / "external_bands.parquet")
    src = np.genfromtxt(out / "synth" / "sources.csv", delimiter=",", names=True)
    z = np.maximum(0.05, 1.2 + 0.8 * src["beta"])
    pq.write_table(
        pa.table(
            {
                "id": src["id"].astype(np.int64),
                "ra": src["ra"],
                "dec": src["dec"],
                "z": z,
                "zflag": np.where(np.arange(len(z)) % 10 == 0, 1, 4),
            }
        ),
        out / "specz.parquet",
    )
    zensus = write_fake_zensus(out / "zensus", src, z, cos.ra0_deg, cos.dec0_deg)
    pz = write_fake_photoz(out / "clauds_pz", src, z)
    return {
        "zensus_dir": str(zensus),
        "clauds_pz_dir": str(pz),
        "hsc_dir": str(hsc),
        "index": str(out / "external_bands.parquet"),
        "path_map": f"vos:clauds={out / 'vault' / 'clauds'}",
        "specz": str(out / "specz.parquet"),
        "field_arcsec": size * min(b.pix_scale_arcsec for b in bands),
        "cell_arcsec_nside8192": 3600 * math.degrees(math.sqrt(math.pi / 3) / 8192),
    }


def write_fake_zensus(
    root: Path, src: np.ndarray, z: np.ndarray, ra0: float, dec0: float
) -> Path:
    """zensus-like HATS catalogues of COSMOS (`cosmos_field/merged_specz/final` and its
    holdout from other surveys) at order 8: the synthetic sources with a calibrated quality
    `wspec`, a few stars at z = 0, and rows 3 deg away that no coadd touches."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch
    from torchsky.sphere.healpix import ang2pix

    rng = np.random.default_rng(5)
    n = len(z)
    far_ra = np.full(20, ra0 + 3.0)
    far_dec = np.linspace(dec0 - 0.5, dec0 + 0.5, 20)
    sets = {
        "merged_specz": (
            np.r_[src["ra"], far_ra],
            np.r_[src["dec"], far_dec],
            np.r_[np.where(np.arange(n) % 17 == 0, 0.0, z), np.ones(20)],
            np.r_[np.where(np.arange(n) % 10 == 0, 0.5, 0.97), np.ones(20)],
        ),
        "merged_specz_holdout": (
            src["ra"][::3],
            src["dec"][::3],
            z[::3] + rng.normal(0.0, 0.002, len(z[::3])),
            np.full(len(z[::3]), 0.95),
        ),
    }
    for name, (ra, dec, zz, w) in sets.items():
        base = root / "cosmos_field" / name / "final"
        npix = ang2pix(
            256,
            torch.as_tensor(ra, dtype=torch.float64),
            torch.as_tensor(dec, dtype=torch.float64),
            nest=True,
            lonlat=True,
        ).numpy()
        for p in np.unique(npix):
            k = npix == p
            d = base / "dataset" / "Norder=8" / f"Dir={(p // 10000) * 10000}"
            d.mkdir(parents=True, exist_ok=True)
            pq.write_table(
                pa.table(
                    {
                        "ra": ra[k],
                        "dec": dec[k],
                        "zspec": zz[k],
                        "wspec": w[k],
                        "ref": np.asarray([name] * int(k.sum())),
                    }
                ),
                d / f"Npix={int(p)}.parquet",
            )
        (base / "properties").write_text(
            f"obs_collection={name}\nhats_col_ra=ra\nhats_col_dec=dec\nhats_order=8\n"
        )
    return root


def write_fake_photoz(root: Path, src: np.ndarray, z: np.ndarray) -> Path:
    """CLAUDS-like photo-z FITS tables of COSMOS: the synthetic sources (every 13th missing)
    moved by ~0.1", with point estimates scattered around z (the u+grizy set more widely, a
    few -99), their 68 % intervals, and unrelated background rows over the same area. Column
    names as in the release: Phosphoros ZPHOT, Z_LOW68, Z_HIGH68 (and _6B); LePhare Z_ML and
    Z_BEST with Z_ML68_LOW/HIGH and Z_BEST68_LOW/HIGH, and ZPHOT."""
    import torch
    import torchfits

    rng = np.random.default_rng(11)
    keep = np.flatnonzero(np.arange(len(z)) % 13 != 0)
    ra = src["ra"][keep] + rng.normal(0, 0.1 / 3600, len(keep))
    dec = src["dec"][keep] + rng.normal(0, 0.1 / 3600, len(keep))
    zt = z[keep]
    n_bg = 3 * len(z)
    ra = np.r_[ra, rng.uniform(src["ra"].min(), src["ra"].max(), n_bg)]
    dec = np.r_[dec, rng.uniform(src["dec"].min(), src["dec"].max(), n_bg)]
    zt = np.r_[zt, rng.uniform(0.1, 3.0, n_bg)]

    def photoz(scale: float, seed: int) -> tuple[np.ndarray, ...]:
        g = np.random.default_rng(seed)
        e = scale * (1 + zt)
        zp = np.clip(zt + g.normal(0, e), 0.0, None)
        zp[np.arange(len(zp)) % 23 == 0] = -99.0
        return zp, np.clip(zp - e, 0.0, None), zp + e

    root.mkdir(parents=True, exist_ok=True)
    ml = photoz(0.035, 3)
    files = {
        "COSMOS-HSCpipe-Phosphoros.fits": [
            (("ZPHOT", "Z_LOW68", "Z_HIGH68"), photoz(0.03, 1)),
            (("ZPHOT_6B", "Z_LOW68_6B", "Z_HIGH68_6B"), photoz(0.06, 2)),
        ],
        "COSMOS_11bands-SExtractor-Lephare.fits": [
            (("Z_ML", "Z_ML68_LOW", "Z_ML68_HIGH"), ml),
            (("Z_BEST", "Z_BEST68_LOW", "Z_BEST68_HIGH"), photoz(0.04, 4)),
            (("ZPHOT",), ml[:1]),
        ],
    }
    for name, sets in files.items():
        cols = {
            "RA": torch.from_numpy(ra),
            "DEC": torch.from_numpy(dec),
        }
        for names, arrays in sets:
            for c, x in zip(names, arrays):
                cols[c] = torch.from_numpy(x.astype(np.float32))
        torchfits.write(str(root / name), cols, overwrite=True)
    return root


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out")
    ap.add_argument("--size", type=int, default=1500)
    ap.add_argument("--n-src", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--extra-field", action="append", default=[], help="e.g. XMM-LSS (repeatable)"
    )
    a = ap.parse_args()
    print(
        json.dumps(
            make_fake_arc(
                a.out,
                size=a.size,
                n_src=a.n_src,
                seed=a.seed,
                extra_fields=tuple(a.extra_field),
            )
        )
    )
