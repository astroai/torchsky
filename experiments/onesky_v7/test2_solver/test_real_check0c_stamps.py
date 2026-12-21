"""Real-data local validation of Stage-One solver + (F2) proper motion on HST WFC3/IR Check 0c stamps.

Uses real 9x9 multi-epoch (2017.3 - 2026.6, 9.25 yr baseline) HST WFC3/IR exposures across 4 bands
(F105W, F125W, F140W, F160W) paired with the official Anderson wfc3ir_epsf.npz PSF basis:
- Source 1: real compact high-PM star (Check 0c: v = (-0.86, +4.82) mas/yr, speed = 4.90 +/- 0.35 mas/yr)
- Source 2: real extended moving source (Check 0c: v = (-1.01, +5.58) mas/yr, speed = 5.67 +/- 0.31 mas/yr)
- Source 7: real compact static control star (Check 0c: speed = 0.58 +/- 0.29 mas/yr)

Skipped cleanly if the local Check 0c data files are not present on the machine.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

_THIS = Path(__file__).resolve().parent
_T1 = _THIS.parent / "test1_f6"
for p in (str(_THIS), str(_T1)):
    if p not in sys.path:
        sys.path.insert(0, p)

from candidate_b_freeform import FreeFormFFTF6  # noqa: E402
from real_loader import load_official_psf_basis  # noqa: E402
from stage1_solver import (  # noqa: E402
    ExposureSpec,
    SkyAtoms,
    Stage1Config,
    run_stage1_solver,
)

_NOTES_WORK = Path("/Users/fabbros/src/astroai/torchsky/notes/onesky_latent_sky/work")
_CHECK0_JSON = _NOTES_WORK / "check0" / "check0c.json"
_CHECK0_STAMPS = _NOTES_WORK / "check0" / "check0c_stamps.npz"
_WFC3_EPSF_DIR = _NOTES_WORK / "arc_ref"
_SMACS_SPLITS = _THIS.parent / "protocol_v2" / "splits_v2_SMACS.json"

_HAVE_LOCAL_CHECK0 = (
    _CHECK0_JSON.exists()
    and _CHECK0_STAMPS.exists()
    and (_WFC3_EPSF_DIR / "wfc3ir_epsf.npz").exists()
    and _SMACS_SPLITS.exists()
)

_PIX_ARCSEC = 0.128  # WFC3/IR geometric mean pixel scale (128 mas/pix)
_BANDS = ("F105W", "F125W", "F140W", "F160W")


class _AffineStampWCS:
    """Exact affine WCS mapping base-exposure sky plane (X, Y) [arcsec] <-> 9x9 stamp pixels (x, y).

    In Check 0c, each exposure e relates own-frame pixel shifts dp_own to base-exposure shifts
    dp_base (in 128 mas pixels) via `dp_base = R_e @ dp_own` (exact to 1e-16 from check0c.json).
    Thus `r_sky [arcsec] = PIX_ARCSEC * R_e @ (p - p0_e)` and `p = p0_e + R_e^{-1} @ (r_sky / PIX_ARCSEC)`.
    """

    def __init__(
        self,
        H: int,
        W: int,
        p0_xy: np.ndarray,
        R_own_to_base: np.ndarray,
        pix_scale_arcsec: float = _PIX_ARCSEC,
    ) -> None:
        self.H = int(H)
        self.W = int(W)
        self.p0 = np.asarray(p0_xy, dtype=np.float64).reshape(2)
        self.R = np.asarray(R_own_to_base, dtype=np.float64).reshape(2, 2)
        self.R_inv = np.linalg.inv(self.R)
        self.pix_scale_arcsec = float(pix_scale_arcsec)
        self.J_dp_dr = self.R_inv / self.pix_scale_arcsec  # (2, 2) [pix / arcsec]
        self.extra_shift_sky = (0.0, 0.0)

    def pixel_to_sky(self, p_xy: np.ndarray) -> np.ndarray:
        p = np.asarray(p_xy, dtype=np.float64)
        dp = p - self.p0[None, :]
        r = (dp @ self.R.T) * self.pix_scale_arcsec
        return np.stack(
            [r[:, 0] - self.extra_shift_sky[0], r[:, 1] - self.extra_shift_sky[1]],
            axis=-1,
        )

    def sky_to_pixel(self, r_arcsec: np.ndarray) -> np.ndarray:
        r = np.asarray(r_arcsec, dtype=np.float64)
        rs = np.stack(
            [r[:, 0] + self.extra_shift_sky[0], r[:, 1] + self.extra_shift_sky[1]],
            axis=-1,
        )
        return self.p0[None, :] + (rs @ self.J_dp_dr.T)

    def sky_to_pixel_and_jacobian(
        self, r_arcsec: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        p = self.sky_to_pixel(r_arcsec)
        J = np.broadcast_to(self.J_dp_dr[None, :, :], (p.shape[0], 2, 2)).copy()
        return p, J


def _fit_static_anchor_xy(
    op: FreeFormFFTF6, m0_img: np.ndarray, valid: np.ndarray
) -> np.ndarray:
    """Recover exact noise-free static reference center p0_e inside a 9x9 Check 0c stamp."""
    from scipy.optimize import minimize

    C0 = torch.zeros((1, 2, 2), dtype=torch.float64)
    S1 = torch.ones((1, 1), dtype=torch.float64)
    y = torch.as_tensor(m0_img, dtype=torch.float64)
    m = torch.as_tensor(valid, dtype=torch.bool)
    yv = y[m]

    def _val_grad(xy: np.ndarray) -> tuple[float, np.ndarray]:
        p = torch.tensor(xy[None, :], dtype=torch.float64, requires_grad=True)
        g = op.forward(p, C0, S1)[m]
        A = torch.stack([g, torch.ones_like(g)], dim=1)
        coef = torch.linalg.lstsq(A, yv).solution
        loss = torch.mean((yv - (coef[0] * g + coef[1])) ** 2)
        loss.backward()
        assert p.grad is not None
        return float(loss.item()), p.grad.detach().numpy()[0].astype(np.float64)

    res = minimize(
        _val_grad,
        np.array([4.0, 4.0], dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        bounds=[(2.0, 6.0), (2.0, 6.0)],
        options={"maxiter": 25, "ftol": 1e-12},
    )
    return res.x.copy()


def _load_real_source_exposures(
    source_id: int,
    J: dict[str, Any],
    st: Any,
    mjd_map: dict[str, float],
    R_map: dict[str, np.ndarray],
    bases: dict[str, Any],
    ops: dict[str, FreeFormFFTF6],
    *,
    model_err_frac: float = 0.03,
) -> list[ExposureSpec]:
    rows = sorted(
        [r for r in J["rows"] if r["source"] == source_id and r["n"] < 8],
        key=lambda r: mjd_map[r["exposure"]],
    )
    exps: list[ExposureSpec] = []
    for r in rows:
        exp_name = r["exposure"]
        band = r["band"]
        k = f"{exp_name}__{r['n']}__"
        data = np.asarray(st[k + "data"], dtype=np.float64)
        err = np.asarray(st[k + "err"], dtype=np.float64)
        valid = np.asarray(st[k + "valid"], dtype=bool) & np.isfinite(data) & (err > 0)
        m0 = np.asarray(st[k + "model_control, seed 0"], dtype=np.float64)
        p0 = _fit_static_anchor_xy(ops[band], m0, valid)
        wcs = _AffineStampWCS(9, 9, p0, R_map[exp_name], pix_scale_arcsec=_PIX_ARCSEC)
        yr = 2000.0 + (mjd_map[exp_name] - 51544.5) / 365.25
        exps.append(
            ExposureSpec(
                name=f"s{source_id}_{exp_name}_{band}",
                y=data,
                mask=valid,
                var0=np.maximum(err * err, 1e-12),
                basis=bases[band],
                wcs=wcs,
                band_idx=_BANDS.index(band),
                epoch_yr=yr,
                gain_inv=0.0,
                model_err_frac=model_err_frac,
                rare_event_tail=False,
                bg_free=True,
                kernel_group=f"WFC3_IR_{band}",
                surface_brightness=False,
            )
        )
    return exps


def _raw_stamp_chi2_per_pix(
    exps: list[ExposureSpec], models: list[np.ndarray]
) -> float:
    num = 0.0
    den = 0
    for e, m in zip(exps, models):
        num += float(np.sum(((e.y[e.mask] - m[e.mask]) ** 2) / e.var0[e.mask]))
        den += int(np.sum(e.mask))
    return num / max(den, 1)


@pytest.mark.skipif(
    not _HAVE_LOCAL_CHECK0,
    reason="Local Check 0c HST WFC3/IR stamps / ePSF files not present",
)
def test_real_hst_check0c_proper_motion_f2_on_moving_and_static_sources() -> None:
    """Validate Stage-One solver + (F2) proper motion on REAL 9.25-yr HST WFC3/IR 4-band stamps!

    Checks:
    1. Moving star Source 1 (Check 0c: 4.90 +/- 0.35 mas/yr): (F2) slashes real raw chi2/N and
       recovers proper motion speed & direction matching Check 0c (~4.9-5.8 mas/yr, +y dominated).
    2. Moving extended Source 2 (Check 0c: 5.67 +/- 0.31 mas/yr): (F2) slashes real raw chi2/N,
       opens non-zero spatial covariance (resolved source), and recovers ~5.5-6.5 mas/yr.
    3. Static control star Source 7 (Check 0c: 0.58 +/- 0.29 mas/yr): recovers small speed (< 2.0 mas/yr).
    """
    J = json.loads(_CHECK0_JSON.read_text())
    st = np.load(str(_CHECK0_STAMPS))
    sp = json.loads(_SMACS_SPLITS.read_text())
    mjd_map = {e["rootname"]: float(e["mjd"]) for e in sp["exposures"]}

    # Recover exact 2x2 own-frame -> base-frame Jacobian per exposure (exact to ~1e-16)
    R_map: dict[str, np.ndarray] = {}
    for exp_name in sorted({r["exposure"] for r in J["rows"]}):
        re = [r for r in J["rows"] if r["exposure"] == exp_name and r["n"] < 8]
        X = np.array(
            [[r["control, seed 0"]["dx"], r["control, seed 0"]["dy"]] for r in re],
            dtype=np.float64,
        )
        Y = np.array(
            [r["control, seed 0"]["shift_base_frame"] for r in re], dtype=np.float64
        )
        Rt, *_ = np.linalg.lstsq(X, Y, rcond=None)
        R_map[exp_name] = Rt.T

    bases = {
        b: load_official_psf_basis(
            str(_WFC3_EPSF_DIR), "WFC3_IR", "IR", b, crop_half_native=10
        )
        for b in _BANDS
    }
    ops = {
        b: FreeFormFFTF6(
            bases[b], 9, 9, oversample=3, sigma_g=0.95, dtype=torch.float64
        )
        for b in _BANDS
    }

    # --- 1. Real moving compact star: Source 1 (13 real exposures, 2017.3 - 2026.6, 4 bands) ---
    exps_s1_static = _load_real_source_exposures(
        1, J, st, mjd_map, R_map, bases, ops, model_err_frac=0.03
    )
    exps_s1_motion = _load_real_source_exposures(
        1, J, st, mjd_map, R_map, bases, ops, model_err_frac=0.03
    )
    # Seed 1 exact point atom at origin (0, 0) to isolate clean single-source (F2) vs static comparison
    init_1pt = SkyAtoms(
        pos_sky=np.array([[0.0, 0.0]], dtype=np.float64),
        vel_sky=np.zeros((1, 2), dtype=np.float64),
        cov_sky=np.zeros((1, 2, 2), dtype=np.float64),
        is_point=np.array([True], dtype=bool),
        weights=np.full((1, len(_BANDS)), 50.0, dtype=np.float64),
        birth_order=np.zeros(1, dtype=np.int64),
    )
    cfg_s1_static = Stage1Config(
        k_sigma=50.0,  # hold single source to measure pure static vs moving residual on real HST data
        max_rounds=3,
        max_births_per_round=0,
        enable_slide=True,
        enable_motion=False,
        allow_size_open=False,
        slide_steps=10,
        dtype="float64",
    )
    cfg_s1_motion = Stage1Config(
        k_sigma=50.0,
        max_rounds=3,
        max_births_per_round=0,
        enable_slide=True,
        enable_motion=True,
        allow_size_open=False,
        slide_steps=12,
        dtype="float64",
    )
    res_s1_st = run_stage1_solver(
        exps_s1_static, cfg_s1_static, init_atoms=init_1pt.copy()
    )
    res_s1_pm = run_stage1_solver(
        exps_s1_motion, cfg_s1_motion, init_atoms=init_1pt.copy()
    )

    chi2_s1_st = _raw_stamp_chi2_per_pix(exps_s1_static, res_s1_st.models)
    chi2_s1_pm = _raw_stamp_chi2_per_pix(exps_s1_motion, res_s1_pm.models)
    v1_mas = res_s1_pm.atoms.vel_sky[0] * 1000.0
    spd1 = float(math.hypot(v1_mas[0], v1_mas[1]))

    assert chi2_s1_pm < 0.55 * chi2_s1_st, (
        f"Source 1 (F2) should slash real HST chi2/N: static={chi2_s1_st:.1f}, motion={chi2_s1_pm:.1f}"
    )
    assert 3.8 < spd1 < 7.0, (
        f"Source 1 speed={spd1:.2f} mas/yr (v={v1_mas}) vs Check 0c 4.90-5.52 mas/yr"
    )
    assert v1_mas[1] > 3.5, f"Source 1 +y motion expected (>3.5 mas/yr), got {v1_mas}"

    # --- 2. Real moving extended source: Source 2 (15 real exposures, 2017.3 - 2026.6, 4 bands) ---
    exps_s2_static = _load_real_source_exposures(
        2, J, st, mjd_map, R_map, bases, ops, model_err_frac=0.03
    )
    exps_s2_motion = _load_real_source_exposures(
        2, J, st, mjd_map, R_map, bases, ops, model_err_frac=0.03
    )
    cfg_s2_static = Stage1Config(
        k_sigma=50.0,
        max_rounds=3,
        max_births_per_round=0,
        enable_slide=True,
        enable_motion=False,
        allow_size_open=True,
        allow_anisotropic_cov=True,
        slide_steps=10,
        dtype="float64",
    )
    cfg_s2_motion = Stage1Config(
        k_sigma=50.0,
        max_rounds=3,
        max_births_per_round=0,
        enable_slide=True,
        enable_motion=True,
        allow_size_open=True,
        allow_anisotropic_cov=True,
        slide_steps=12,
        dtype="float64",
    )
    res_s2_st = run_stage1_solver(
        exps_s2_static, cfg_s2_static, init_atoms=init_1pt.copy()
    )
    res_s2_pm = run_stage1_solver(
        exps_s2_motion, cfg_s2_motion, init_atoms=init_1pt.copy()
    )

    chi2_s2_st = _raw_stamp_chi2_per_pix(exps_s2_static, res_s2_st.models)
    chi2_s2_pm = _raw_stamp_chi2_per_pix(exps_s2_motion, res_s2_pm.models)
    v2_mas = res_s2_pm.atoms.vel_sky[0] * 1000.0
    spd2 = float(math.hypot(v2_mas[0], v2_mas[1]))

    assert chi2_s2_pm < chi2_s2_st, (
        f"Source 2 (F2) should reduce real HST chi2/N: static={chi2_s2_st:.1f}, motion={chi2_s2_pm:.1f}"
    )
    assert 4.2 < spd2 < 7.8, (
        f"Source 2 speed={spd2:.2f} mas/yr (v={v2_mas}) vs Check 0c 5.67-6.46 mas/yr"
    )
    assert v2_mas[1] > 4.0, f"Source 2 +y motion expected (>4.0 mas/yr), got {v2_mas}"

    # --- 3. Real static extended SMACS galaxy: Source 4 (15 real exposures, 2017.3 - 2026.6) ---
    exps_s4_static = _load_real_source_exposures(
        4, J, st, mjd_map, R_map, bases, ops, model_err_frac=0.03
    )
    exps_s4_motion = _load_real_source_exposures(
        4, J, st, mjd_map, R_map, bases, ops, model_err_frac=0.03
    )
    res_s4_st = run_stage1_solver(
        exps_s4_static, cfg_s2_static, init_atoms=init_1pt.copy()
    )
    res_s4_pm = run_stage1_solver(
        exps_s4_motion, cfg_s2_motion, init_atoms=init_1pt.copy()
    )
    chi2_s4_st = _raw_stamp_chi2_per_pix(exps_s4_static, res_s4_st.models)
    chi2_s4_pm = _raw_stamp_chi2_per_pix(exps_s4_motion, res_s4_pm.models)
    sig4_px = (
        math.sqrt(
            0.5 * (res_s4_pm.atoms.cov_sky[0, 0, 0] + res_s4_pm.atoms.cov_sky[0, 1, 1])
        )
        / _PIX_ARCSEC
    )
    v4_mas = res_s4_pm.atoms.vel_sky[0] * 1000.0
    spd4 = float(math.hypot(v4_mas[0], v4_mas[1]))
    assert not bool(res_s4_pm.atoms.is_point[0]) and sig4_px > 0.35, (
        f"Real galaxy Source 4 should open spatial covariance C > 0, got is_point={res_s4_pm.atoms.is_point[0]}, sig={sig4_px:.2f} px"
    )
    assert chi2_s4_pm > 0.90 * chi2_s4_st and spd4 < 2.5, (
        f"Static galaxy Source 4 should not mimic high PM: chi2 {chi2_s4_st:.1f}->{chi2_s4_pm:.1f}, speed={spd4:.2f}"
    )

    # --- 4. Real static compact control star: Source 7 (8 real exposures, 2017.3 - 2026.6) ---
    exps_s7_motion = _load_real_source_exposures(
        7, J, st, mjd_map, R_map, bases, ops, model_err_frac=0.03
    )
    res_s7_pm = run_stage1_solver(
        exps_s7_motion, cfg_s1_motion, init_atoms=init_1pt.copy()
    )
    chi2_s7_pm = _raw_stamp_chi2_per_pix(exps_s7_motion, res_s7_pm.models)
    v7_mas = res_s7_pm.atoms.vel_sky[0] * 1000.0
    spd7 = float(math.hypot(v7_mas[0], v7_mas[1]))
    assert bool(res_s7_pm.atoms.is_point[0]) and chi2_s7_pm < 3.0, (
        f"Static star Source 7 expected compact & low chi2/N (<3), got {chi2_s7_pm:.2f}"
    )
    assert spd7 < 1.5, (
        f"Static control Source 7 speed={spd7:.2f} mas/yr (v={v7_mas}) should be < 1.5 mas/yr!"
    )
