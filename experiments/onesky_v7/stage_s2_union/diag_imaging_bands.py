"""Diagnose a band's free-flux misfit in the track B imaging fit (CPU, small text report).

b1.1 (16 Dec) found free-flux reduced chi2 of 1e5-1e6 in every WFC3/IR filter, against 2-800 in ACS and JWST.
For a few cutouts of each requested band this prints what separates a data/variance fault from a scene-model
one: the variance the fit uses against the empirical sky variance, the background-only reduced chi2, the
brightest pixel's S/N, the PSF basis (psflib or Gaussian stand-in), the registration shift to Stage One's
reference exposure, and the free-flux reduced chi2 of Stage One's atoms (from `--stage1`) with that PSF and with
the Gaussian stand-in.

  python diag_imaging_bands.py --splits splits_s2_SMACS_UNION.json --stage1 stage1.npz \
      --bands WFC3_IR:F160W WFC3_IR:F105W ACS_WFC:F814W --per-band 1
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
for _d in ("", "../protocol_v2", "../test1_f6", "../test2_solver", "../test3_spectra"):
    _p = str((_HERE / _d).resolve())
    if _p not in sys.path:
        sys.path.insert(0, _p)

from audit_headers_s2 import SMACS_DEC0_DEG, SMACS_RA0_DEG  # noqa: E402
from run_stage_s2_imaging_learned import (  # noqa: E402
    band_group,
    load_band,
    parse_band,
    register_to_reference,
)
from run_stage_s2_spherex_learned import (  # noqa: E402
    _STAGE1_KEYS,
    load_stage1,
    normal_eq_torch,
)
from run_stage_s2_spherex_real import load_s2_spherex_inputs  # noqa: E402
from space_loaders import FILTER_LAMBDA_UM, _diffraction_psf_basis  # noqa: E402


def free_rchi2(atoms, e, device):
    """Background-profiled free-flux reduced chi2 of the atoms on one exposure."""
    import torch

    eq = normal_eq_torch(
        atoms,
        e,
        torch.ones((atoms.n_atoms, 1), dtype=torch.float64),
        kind="broadband",
        device=device,
    )
    return eq.chi2_free / max(eq.dof_free, 1)


def worst_pixels(sp, e, y, ok, med, v0, top: float = 1e-3) -> str:
    """Share of the background-only chi2 in the `top` fraction of worst unmasked pixels, their S/N range,
    and the DQ bits those pixels carry in the original file (a bad pixel the loader's DQ mask misses shows
    here, as does an unflagged cosmic ray: DQ 0)."""
    import re

    import torchfits
    from space_loaders import read_header_upper

    pull2 = np.where(ok, (y - med) ** 2 / v0, 0.0)
    flat = pull2.ravel()
    n_top = max(1, int(top * ok.sum()))
    idx = np.argpartition(flat, -n_top)[-n_top:]
    share = float(flat[idx].sum() / max(flat.sum(), 1e-300))
    base = e.name.split("[")[0]
    chip = int(m.group(1)) if (m := re.search(r"\[SCI,(\d+)\]", e.name)) else 1
    box = re.findall(r"\[(\d+):(\d+),(\d+):(\d+)\]", e.name)
    rows = [
        r
        for r in sp.get("exposures", [])
        if os.path.basename(r["path"]) == base and int(r.get("chip_extver", 1)) == chip
    ]
    bits: dict[int, int] = {}
    if rows and box:
        path = rows[0]["path"]
        x0, _, y0, _ = (int(v) for v in box[-1])
        for i in range(1, int(torchfits.read_num_hdus(path))):
            if str(torchfits.read_extname(path, i) or "").strip().upper() != "DQ":
                continue
            if int(read_header_upper(path, i).get("EXTVER") or 1) != chip:
                continue
            dq = np.asarray(torchfits.read_tensor(path, i), np.int64)
            H, W = y.shape
            cut = dq[y0 : y0 + H, x0 : x0 + W].ravel()
            for v in cut[idx]:
                for b in range(16):
                    if int(v) >> b & 1:
                        bits[1 << b] = bits.get(1 << b, 0) + 1
                bits[0] = bits.get(0, 0) + int(v == 0)
            break
    s = np.sqrt(flat[idx])
    return (
        f"worst {n_top} px ({top:.0e}) hold {share:.3f} of the null chi2, |S/N| {s.min():.3g}-{s.max():.3g}; "
        f"their DQ bits {dict(sorted(bits.items()))} (0: DQ clean)"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--splits", required=True)
    ap.add_argument("--stage1", required=True, help="stage1.npz of the run")
    ap.add_argument(
        "--psflib-dir", default="/arc/projects/astroai/torchsky/calib/psflib/v1"
    )
    ap.add_argument("--bands", nargs="+", required=True)
    ap.add_argument("--per-band", type=int, default=1)
    ap.add_argument("--splits-order", nargs="+", default=["train", "tune", "untouched"])
    ap.add_argument("--half-arcsec", type=float, default=16.0)
    ap.add_argument("--bb-margin-arcsec", type=float, default=8.0)
    ap.add_argument("--max-bb-per-filter", type=int, default=3)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    sp = json.loads(Path(a.splits).read_text())
    psflib = a.psflib_dir if os.path.isdir(a.psflib_dir) else None
    _, stage1_exps, bb_f200, _, _ = load_s2_spherex_inputs(
        sp,
        ra0=SMACS_RA0_DEG,
        dec0=SMACS_DEC0_DEG,
        half_arcsec=a.half_arcsec,
        psflib=psflib,
        bb_margin_arcsec=a.bb_margin_arcsec,
        max_bb_per_filter=a.max_bb_per_filter,
        max_spx_per_det=0,
        max_spx_tune_per_det=0,
    )
    meta = json.loads(str(np.load(a.stage1)["meta"]))
    atoms, _, _, _ = load_stage1(a.stage1, stage1_exps + bb_f200, meta["key"])
    print(
        f"stage1 key {meta['key']}; {atoms.n_atoms} atoms; reference {stage1_exps[0].name}"
    )
    assert set(_STAGE1_KEYS) <= set(meta["key"])
    for b in a.bands:
        inst, filt = parse_band(b)
        got, skipped = load_band(
            sp,
            inst,
            filt,
            tuple(a.splits_order),
            a.per_band,
            ra0=SMACS_RA0_DEG,
            dec0=SMACS_DEC0_DEG,
            half_arcsec=a.half_arcsec + a.bb_margin_arcsec,
            psflib=psflib,
        )
        print(f"\n== {band_group(inst, filt)}: {len(got)} cutouts, skipped {skipped}")
        for e, split in got:
            ok = np.asarray(e.mask, bool)
            y = np.asarray(e.y, np.float64)
            v0 = np.asarray(e.var0, np.float64)
            med = float(np.median(y[ok]))
            mad = float(1.4826 * np.median(np.abs(y[ok] - med)))
            sky = ok & (y < med + 3 * mad)
            emp = float(np.var(y[sky]))
            v_med = float(np.median(v0[ok]))
            null = float(np.mean((y[ok] - med) ** 2 / v0[ok]))
            print(
                f'{e.name} [{split}] shape {y.shape} valid {ok.mean():.3f} pix {e.wcs.pix_scale_arcsec:.4f}" '
                f"psf {e.basis.name} (os {e.basis.oversample}, {e.basis.modes.shape[-1]} px) "
                f"| sky median {med:.4g} MAD-sigma {mad:.4g} sky var {emp:.4g} var0 {v_med:.4g} "
                f"(sky var / var0 {emp / max(v_med, 1e-300):.3g}) | null rchi2 {null:.4g} "
                f"| max S/N {float(((y[ok] - med) / np.sqrt(v0[ok])).max()):.4g} "
                f"| gain_inv {getattr(e, 'gain_inv', float('nan')):.4g}",
                flush=True,
            )
            print("  " + worst_pixels(sp, e, y, ok, med, v0), flush=True)
            kept, reps = register_to_reference(stage1_exps[0], [e], a.device)
            r = reps[0] if reps else {}
            print(
                f'  registration ok {r.get("ok")} dX {r.get("dX_arcsec", float("nan")):.3f}" '
                f'dY {r.get("dY_arcsec", float("nan")):.3f}" peak {r.get("peak", float("nan")):.3g} '
                f"ratio {r.get('ratio', float('nan')):.3g} edge {r.get('at_edge')}",
                flush=True,
            )
            if not kept:
                continue
            rc = free_rchi2(atoms, e, a.device)
            e.f6_op = None
            lam = FILTER_LAMBDA_UM.get(filt, 0.8)
            fwhm = max(1.028 * (lam * 1e-6 / 2.4) * 206264.806, 0.065)
            psf0 = e.basis
            e.basis = _diffraction_psf_basis(
                "gauss", fwhm_arcsec=fwhm, pix_scale_arcsec=e.wcs.pix_scale_arcsec, oversample=4,
                half_native=14,
            )  # fmt: skip
            rg = free_rchi2(atoms, e, a.device)
            e.f6_op, e.basis = None, psf0
            print(
                f'  free-flux rchi2 with its PSF {rc:.4g}; with a Gaussian FWHM {fwhm:.3f}" {rg:.4g}; '
                f"null/free {null / max(rc, 1e-300):.3g}",
                flush=True,
            )
    print("\ndone")


if __name__ == "__main__":
    main()
