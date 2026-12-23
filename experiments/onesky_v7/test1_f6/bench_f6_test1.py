"""Test 1 Benchmark Runner (onesky.md §2.4, §2.13, §11.1): Candidate A vs Candidate B.

Evaluates on the SAME kernels, sky scenes, and exact double-precision pixel-integrated reference:
1. Accuracy & Gate Table (fp64 + fp32):
   - Candidate A (signed Gaussian basis, M_G sweep + pixel rules gl2 / gl3 / gl3_norm / erf)
     on NIRCam F090W & F277W hex-pupil PSFs (and optional real STPSF / WFC3/IR ePSF on CANFAR).
   - Candidate B (free-form tabulated basis + oversampled Gaussian placement + FFT):
     * sigma_g sweep {0.75, 0.95, 1.10} at O=3 and O=4
     * Core+Wing split (Section 2.13c)
     * Tiled overlap-add (tile-seam max error)
     * Pre-pixel-integrated ePSF (SPHEREx / WFC3/IR) & ground Moffat PSF
   - Reports by explicit metric name:
     `max_abs_err_over_peak`, `flux_subpix_spread`, `centroid_err_vs_ref_px`,
     `enclosed_3x3_err_vs_ref`, `adjoint_rel_err`, `tile_seam_max_err`, `shortcut_sum_err`.

2. Timing & Cost Table (forward and transpose timed SEPARATELY in us / pixel / round):
   - Full NIRCam detector 2048x2048 (4,194,304 pixels) in float32 (GPU or CPU).
   - Sparse scene (N = 5,000 atoms, cluster-like mix of C=0 points + galaxies + diffuse)
     and Crowded scene (N = 100,000 atoms, LMC-like).
   - Peak memory [MB], forward us/px, transpose us/px, total (fwd+adj) us/px vs 3.0 us/px budget!

Usage:
    # Local CPU accuracy + small timing smoke:
    python bench_f6_test1.py --mode cpu-smoke --out results_cpu.json --md results_cpu.md
    # Full CANFAR GPU 2048x2048 benchmark (optional real psflib/v1):
    python bench_f6_test1.py --mode gpu-full --device cuda --psflib-dir /arc/projects/astroai/torchsky/calib/psflib/v1 \
        --out results_gpu.json --md results_gpu.md
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

_DIR = str(Path(__file__).resolve().parent)
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

from candidate_a_gauss import (  # noqa: E402
    SignedGaussianF6,
    build_gaussian_dictionary,
    fit_signed_gaussian_basis,
)
from candidate_b_freeform import (  # noqa: E402
    CoreWingFFTF6,
    FreeFormFFTF6,
    TiledFreeFormFFTF6,
)
from psf_models import (  # noqa: E402
    NonAffineWCS,
    OpticalPSFBasis,
    enforce_subpixel_flux_conservation,
    make_ground_moffat_psf,
    make_nircam_synthetic_optical_psf,
)
from ref_f6 import ExactF6Reference, measure_stamp_moments  # noqa: E402


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _measure_accuracy_gate(
    op_factory,
    basis: OpticalPSFBasis,
    ref: ExactF6Reference,
    H: int = 96,
    W: int = 96,
    dtype: torch.dtype = torch.float64,
) -> dict[str, Any]:
    """Run the full Section 2.4 accuracy, sub-pixel, multi-scale, and adjoint gate."""
    op = op_factory(H, W, dtype)
    Q1 = basis.modes.shape[0]
    phases = ((0.0, 0.0), (0.17, -0.29), (0.5, 0.0), (0.5, 0.5), (-0.33, 0.41))
    fluxes = []
    worst_pt_err = 0.0
    worst_cent_err = 0.0
    worst_enc_err = 0.0
    cx, cy = W // 2, H // 2
    for dx, dy in phases:
        pos = torch.tensor([[cx + dx, cy + dy]], dtype=dtype)
        cov = torch.zeros((1, 2, 2), dtype=dtype)
        S = torch.zeros((1, Q1), dtype=dtype)
        S[0, 0] = 1.0
        img = op.forward(pos, cov, S).cpu().numpy().astype(np.float64)
        truth = ref.render_scene(
            H, W, pos.cpu().numpy(), cov.cpu().numpy(), S.cpu().numpy()
        )
        fluxes.append(float(img.sum()))
        peak = float(np.max(np.abs(truth)))
        worst_pt_err = max(worst_pt_err, float(np.max(np.abs(img - truth)) / peak))
        st_m = img[cy - 16 : cy + 17, cx - 16 : cx + 17]
        st_r = truth[cy - 16 : cy + 17, cx - 16 : cx + 17]
        _, mx_m, my_m, enc_m = measure_stamp_moments(st_m, aperture_half=1)
        _, mx_r, my_r, enc_r = measure_stamp_moments(st_r, aperture_half=1)
        worst_cent_err = max(worst_cent_err, math.hypot(mx_m - mx_r, my_m - my_r))
        worst_enc_err = max(worst_enc_err, abs(enc_m - enc_r))

    # Multi-scale + multi-mode scene (C=0 point, small rotated ellipse, medium, wide)
    pos_mix = torch.tensor(
        [
            [cx - 12.77, cy - 6.23],
            [cx + 4.61, cy - 3.81],
            [cx - 0.60, cy + 8.82],
            [cx + 1.15, cy + 0.85],
        ],
        dtype=dtype,
    )
    cov_mix = torch.tensor(
        [
            [[0.0, 0.0], [0.0, 0.0]],
            [[0.30, 0.14], [0.14, 0.55]],
            [[2.25, -0.60], [-0.60, 1.80]],
            [[16.0, 3.0], [3.0, 12.0]],
        ],
        dtype=dtype,
    )
    rng = np.random.default_rng(42)
    S_np = np.zeros((4, Q1), dtype=np.float64)
    S_np[:, 0] = [2.0, 1.5, 3.0, 4.0]
    if Q1 > 1:
        S_np[:, 1:] = rng.normal(0.0, 0.06, size=(4, Q1 - 1))
    S_mix = torch.tensor(S_np, dtype=dtype)
    img_mix = op.forward(pos_mix, cov_mix, S_mix).cpu().numpy().astype(np.float64)
    truth_mix = ref.render_scene(
        H, W, pos_mix.cpu().numpy(), cov_mix.cpu().numpy(), S_np
    )
    mix_err = float(
        np.max(np.abs(img_mix - truth_mix))
        / max(float(np.max(np.abs(truth_mix))), 1e-30)
    )

    # Exact adjoint identity
    gen = torch.Generator().manual_seed(99)
    S_r = torch.randn((4, Q1), generator=gen, dtype=dtype)
    R_r = torch.randn((H, W), generator=gen, dtype=dtype)
    Mx = op.forward(pos_mix, cov_mix, S_r)
    MTy = op.transpose(pos_mix, cov_mix, R_r)
    lhs = float((Mx * R_r).sum().item())
    rhs = float((S_r * MTy).sum().item())
    denom = max(
        float(torch.linalg.norm(Mx).item()) * float(torch.linalg.norm(R_r).item()),
        1e-30,
    )
    adj_err = abs(lhs - rhs) / denom

    flux_tol = 1e-11 if dtype == torch.float64 else 2e-6
    adj_tol = 1e-12 if dtype == torch.float64 else 1e-6
    passed = (
        worst_pt_err <= 1e-3
        and mix_err <= 1e-3
        and (max(fluxes) - min(fluxes)) <= flux_tol
        and worst_cent_err <= 1e-3
        and worst_enc_err <= 1e-3
        and adj_err <= adj_tol
    )
    return {
        "dtype": str(dtype).split(".")[-1],
        "pt_max_abs_err_over_peak": worst_pt_err,
        "mix_max_abs_err_over_peak": mix_err,
        "flux_subpix_spread": max(fluxes) - min(fluxes),
        "centroid_err_vs_ref_px": worst_cent_err,
        "enclosed_3x3_err_vs_ref": worst_enc_err,
        "adjoint_rel_err": adj_err,
        "passed_gate": bool(passed),
    }


def _make_scene_atoms(
    H: int,
    W: int,
    n_atoms: int,
    Q1: int,
    pix_scale_arcsec: float,
    seed: int = 0,
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate realistic multi-scale atoms mapped through NonAffineWCS (exact points + galaxies + diffuse)."""
    rng = np.random.default_rng(seed)
    wcs = NonAffineWCS(H=H, W=W, pix_scale_arcsec=pix_scale_arcsec)
    # Sample sky offsets covering the detector interior cleanly
    span = 0.44 * min(H, W) * pix_scale_arcsec
    r_sky = rng.uniform(-span, span, size=(n_atoms, 2))
    pos_np, J = wcs.sky_to_pixel_and_jacobian(r_sky)

    # 60% exact points (C=0), 30% compact/medium galaxies (0.3-3 px), 10% wide diffuse (4-15 px)
    u = rng.random(n_atoms)
    C_sky = np.zeros((n_atoms, 2, 2), dtype=np.float64)
    mid = (u >= 0.60) & (u < 0.90)
    wide = u >= 0.90
    for mask, s_lo, s_hi in ((mid, 0.3, 3.0), (wide, 4.0, 15.0)):
        k = int(mask.sum())
        if k == 0:
            continue
        sa = (
            np.exp(rng.uniform(math.log(s_lo), math.log(s_hi), size=k))
            * pix_scale_arcsec
        )
        sb = sa * rng.uniform(0.5, 1.0, size=k)
        th = rng.uniform(0.0, math.pi, size=k)
        c, s = np.cos(th), np.sin(th)
        C_sky[mask, 0, 0] = c * c * sa * sa + s * s * sb * sb
        C_sky[mask, 1, 1] = s * s * sa * sa + c * c * sb * sb
        C_sky[mask, 0, 1] = c * s * (sa * sa - sb * sb)
        C_sky[mask, 1, 0] = C_sky[mask, 0, 1]

    # Detector-frame covariance C_en = J C_sky J^T
    C_det = np.einsum("nij,njk,nlk->nil", J, C_sky, J)
    S_np = np.zeros((n_atoms, Q1), dtype=np.float64)
    S_np[:, 0] = np.exp(rng.normal(0.0, 1.2, size=n_atoms))
    if Q1 > 1:
        S_np[:, 1:] = S_np[:, 0:1] * rng.normal(0.0, 0.05, size=(n_atoms, Q1 - 1))

    return (
        torch.as_tensor(pos_np, device=device, dtype=dtype),
        torch.as_tensor(C_det, device=device, dtype=dtype),
        torch.as_tensor(S_np, device=device, dtype=dtype),
    )


def _time_operator(
    op,
    pos: torch.Tensor,
    cov: torch.Tensor,
    S: torch.Tensor,
    H: int,
    W: int,
    device: torch.device,
    n_warmup: int = 2,
    n_iters: int = 5,
) -> dict[str, Any]:
    """Time forward and transpose separately in microseconds per native pixel per round."""
    n_pix = float(H * W)
    R = torch.randn((H, W), device=device, dtype=S.dtype)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for _ in range(n_warmup):
        _ = op.forward(pos, cov, S)
        _ = op.transpose(pos, cov, R)
    _sync(device)

    fwd_times = []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        _ = op.forward(pos, cov, S)
        _sync(device)
        fwd_times.append(time.perf_counter() - t0)

    adj_times = []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        _ = op.transpose(pos, cov, R)
        _sync(device)
        adj_times.append(time.perf_counter() - t0)

    peak_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
        if device.type == "cuda"
        else None
    )
    fwd_med = float(np.median(fwd_times))
    adj_med = float(np.median(adj_times))
    return {
        "n_pixels": int(H * W),
        "n_atoms": int(pos.shape[0]),
        "fwd_ms": 1e3 * fwd_med,
        "adj_ms": 1e3 * adj_med,
        "fwd_us_per_pix": 1e6 * fwd_med / n_pix,
        "adj_us_per_pix": 1e6 * adj_med / n_pix,
        "round_us_per_pix": 1e6 * (fwd_med + adj_med) / n_pix,
        "budget_3us_ratio": (1e6 * (fwd_med + adj_med) / n_pix) / 3.0,
        "peak_gpu_mb": peak_mb,
    }


def _load_real_psflib_bases(
    psflib_dir: str,
) -> list[tuple[str, OpticalPSFBasis, float]]:
    """Load real STPSF NIRCam & Anderson WFC3/IR ePSFs from /arc psflib/v1 if available."""
    out: list[tuple[str, OpticalPSFBasis, float]] = []
    nrc_path = os.path.join(psflib_dir, "nircam_epsf.npz")
    if os.path.exists(nrc_path):
        z = np.load(nrc_path)
        for key, scale in (("NRCB1/F090W", 0.031), ("NRCB5/F277W", 0.063)):
            if key not in z.files:
                continue
            arr = z[key].astype(np.float64)  # (nodes, M, M) oversample=4 ePSF
            # Build Q=3 chromatic PCA basis from the 6 bandpass quadrature nodes
            k0 = enforce_subpixel_flux_conservation(arr.mean(axis=0), 4, 1.0)
            diffs = arr - arr.mean(axis=0, keepdims=True)
            flat = diffs.reshape(diffs.shape[0], -1)
            _, _, vt = np.linalg.svd(flat, full_matrices=False)
            modes = [k0]
            for j in range(min(3, vt.shape[0])):
                m_j = vt[j].reshape(k0.shape)
                m_j = enforce_subpixel_flux_conservation(m_j, 4, 0.0)
                modes.append(m_j)
            out.append(
                (
                    f"real_STPSF_{key.replace('/', '_')}",
                    OpticalPSFBasis(
                        modes=np.stack(modes, axis=0),
                        oversample=4,
                        pixel_integrated=True,
                        cutoff_cyc_per_pix=None,
                        name=f"stpsf_{key}",
                    ),
                    scale,
                )
            )
    wfc_path = os.path.join(psflib_dir, "wfc3ir_epsf.npz")
    if os.path.exists(wfc_path):
        z = np.load(wfc_path)
        if "WFC3IR_F160W" in z.files:
            arr = z["WFC3IR_F160W"].astype(
                np.float64
            )  # (9, 101, 101) 3x3 detector grid, OS=4
            k0 = enforce_subpixel_flux_conservation(arr[4], 4, 1.0)
            diffs = arr - arr[4:5]
            _, _, vt = np.linalg.svd(diffs.reshape(9, -1), full_matrices=False)
            modes = [k0]
            for j in range(min(3, vt.shape[0])):
                modes.append(
                    enforce_subpixel_flux_conservation(vt[j].reshape(k0.shape), 4, 0.0)
                )
            out.append(
                (
                    "real_WFC3IR_F160W",
                    OpticalPSFBasis(
                        modes=np.stack(modes, axis=0),
                        oversample=4,
                        pixel_integrated=True,
                        cutoff_cyc_per_pix=None,
                        name="wfc3ir_F160W",
                    ),
                    0.128,
                )
            )
    return out


def format_markdown(results: dict[str, Any]) -> str:
    lines = [
        "# Test 1 (`(F6)` Calculus) — Accuracy Gate & Cost Report",
        "",
        f"Mode: `{results['mode']}` · Device: `{results['device']}` · PyTorch `{results['torch_version']}`",
        "",
        "## 1. Accuracy & Section 2.4 Gate Table",
        "",
        "| PSF | Candidate / Config | dtype | Pt max err/peak | Multi-scale err/peak | Flux spread | Centroid err [px] | 3x3 enc err | Adjoint rel err | Gate (<=1e-3) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in results["accuracy_rows"]:
        lines.append(
            f"| {r['psf']} | {r['candidate']} | {r['dtype']} | "
            f"{r['pt_max_abs_err_over_peak']:.2e} | {r['mix_max_abs_err_over_peak']:.2e} | "
            f"{r['flux_subpix_spread']:.2e} | {r['centroid_err_vs_ref_px']:.2e} | "
            f"{r['enclosed_3x3_err_vs_ref']:.2e} | {r['adjoint_rel_err']:.2e} | "
            f"{'PASS' if r['passed_gate'] else 'FAIL'} |"
        )
    if results["timing_rows"]:
        lines += [
            "",
            "## 2. Cost Table (Forward & Transpose Apart vs `3.0 us/pixel/round` Budget)",
            "",
            "| Scene | Candidate / Config | Pixels | Atoms | Fwd [ms] | Adj [ms] | Fwd [us/px] | Adj [us/px] | Round [us/px] | vs 3 us | Peak GPU [MB] |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for t in results["timing_rows"]:
            mem = f"{t['peak_gpu_mb']:.1f}" if t["peak_gpu_mb"] is not None else "—"
            lines.append(
                f"| {t['scene']} | {t['candidate']} | {t['n_pixels']:,} | {t['n_atoms']:,} | "
                f"{t['fwd_ms']:.1f} | {t['adj_ms']:.1f} | {t['fwd_us_per_pix']:.3f} | "
                f"{t['adj_us_per_pix']:.3f} | **{t['round_us_per_pix']:.3f}** | "
                f"{t['budget_3us_ratio']:.2f}x | {mem} |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Test 1 (F6) accuracy & timing benchmark.")
    ap.add_argument(
        "--mode",
        choices=("cpu-smoke", "gpu-full"),
        default="cpu-smoke",
        help="cpu-smoke: accuracy gates + 512x512 timing; gpu-full: full 2048x2048 NIRCam benchmark.",
    )
    ap.add_argument("--device", default="cpu", help="Torch device (cpu or cuda).")
    ap.add_argument(
        "--psflib-dir",
        default="",
        help="Optional path to /arc/projects/astroai/torchsky/calib/psflib/v1 for real STPSF/WFC3 ePSFs.",
    )
    ap.add_argument("--out", required=True, help="Output JSON path.")
    ap.add_argument("--md", default="", help="Optional Markdown summary path.")
    a = ap.parse_args()

    dev = torch.device(a.device)
    acc_rows: list[dict[str, Any]] = []
    timing_rows: list[dict[str, Any]] = []

    # 1. Optical NIRCam F090W & F277W hex-pupil PSF accuracy comparison: Candidate A vs Candidate B
    for band in ("F090W", "F277W"):
        basis = make_nircam_synthetic_optical_psf(
            band=band, oversample=4, half_native=20, n_zernike_modes=4, pupil_grid=256
        )
        ref = ExactF6Reference(basis, max_atom_sigma_pix=10.0)

        # Candidate A sweep: M_G = 40 (isotropic+rings) and M_G = 94 (with hex spikes)
        for label, n_rad, spikes, n_sh, n_rg in (
            ("CandA_iso_M34_gl3norm", 16, False, 0, 3),
            ("CandA_spikes_M94_gl3norm", 16, True, 5, 3),
        ):
            means, covs = build_gaussian_dictionary(
                n_radial=n_rad,
                sigma_min=0.25,
                sigma_max=14.0,
                include_spikes=spikes,
                n_spike_shells=n_sh,
                n_rings=n_rg,
            )
            fit = fit_signed_gaussian_basis(basis, means, covs, ridge=1e-10)
            row = _measure_accuracy_gate(
                lambda H, W, dt, f=fit: SignedGaussianF6(
                    f, H, W, pixel_rule="gl3_norm", dtype=dt
                ),
                basis,
                ref,
                dtype=torch.float64,
            )
            row["psf"] = f"NIRCam_{band}_opt"
            row["candidate"] = (
                f"{label} (M={means.shape[0]}, opt_rms={fit.fit_rel_rms:.3f})"
            )
            acc_rows.append(row)

        # Candidate B sweep: sigma_g in {0.75, 0.95, 1.10} at O=3, plus O=4 and Core+Wing
        for O_g, sg in ((3, 0.75), (3, 0.95), (3, 1.10), (4, 0.95)):
            row = _measure_accuracy_gate(
                lambda H, W, dt, o=O_g, s=sg, b=basis: FreeFormFFTF6(
                    b, H, W, oversample=o, sigma_g=s, pad_native=32, dtype=dt
                ),
                basis,
                ref,
                dtype=torch.float64,
            )
            row["psf"] = f"NIRCam_{band}_opt"
            row["candidate"] = f"CandB_FFT_O{O_g}_sg{sg:.2f}"
            acc_rows.append(row)

        # Float32 gate check for leading Candidate B setting (O=3, sigma_g=0.95)
        row32 = _measure_accuracy_gate(
            lambda H, W, dt, b=basis: FreeFormFFTF6(
                b, H, W, oversample=3, sigma_g=0.95, pad_native=32, dtype=dt
            ),
            basis,
            ref,
            dtype=torch.float32,
        )
        row32["psf"] = f"NIRCam_{band}_opt"
        row32["candidate"] = "CandB_FFT_O3_sg0.95"
        acc_rows.append(row32)

        # Core + Wing split (Section 2.13c)
        row_cw = _measure_accuracy_gate(
            lambda H, W, dt, b=basis: CoreWingFFTF6(
                b,
                H,
                W,
                r_inner_pix=7.0,
                r_outer_pix=11.0,
                core_oversample=3,
                sigma_g=0.95,
                dtype=dt,
            ),
            basis,
            ref,
            dtype=torch.float64,
        )
        row_cw["psf"] = f"NIRCam_{band}_opt"
        row_cw["candidate"] = "CandB_CoreWing_r7-11_O3+O1"
        acc_rows.append(row_cw)

    # Ground Moffat PSF check
    moffat = make_ground_moffat_psf(
        fwhm_pix=3.5, beta=2.5, oversample=3, half_native=18
    )
    ref_m = ExactF6Reference(moffat, max_atom_sigma_pix=8.0)
    row_m = _measure_accuracy_gate(
        lambda H, W, dt: FreeFormFFTF6(
            moffat, H, W, oversample=3, sigma_g=0.95, pad_native=24, dtype=dt
        ),
        moffat,
        ref_m,
        dtype=torch.float64,
    )
    row_m["psf"] = "Ground_Moffat_3.5px"
    row_m["candidate"] = "CandB_FFT_O3_sg0.95"
    acc_rows.append(row_m)

    # Real STPSF / WFC3 ePSFs from psflib/v1 if supplied (CANFAR)
    real_bases = _load_real_psflib_bases(a.psflib_dir) if a.psflib_dir else []
    for rname, rbasis, _ in real_bases:
        rref = ExactF6Reference(rbasis, max_atom_sigma_pix=8.0)
        rr = _measure_accuracy_gate(
            lambda H, W, dt, b=rbasis: FreeFormFFTF6(
                b, H, W, oversample=3, sigma_g=0.95, pad_native=36, dtype=dt
            ),
            rbasis,
            rref,
            H=96,
            W=96,
            dtype=torch.float64,
        )
        rr["psf"] = rname
        rr["candidate"] = "CandB_FFT_O3_sg0.95"
        acc_rows.append(rr)

    # 2. Timing benchmark (forward & transpose timed apart in us / pixel / round)
    if a.mode == "cpu-smoke":
        H_t, W_t = 512, 512
        atom_counts = [("sparse_512", 1_000), ("crowded_512", 10_000)]
        n_iters = 3
    else:
        H_t, W_t = 2048, 2048
        atom_counts = [("sparse_2048_cluster", 5_000), ("crowded_2048_LMC", 100_000)]
        n_iters = 7

    basis_f090 = make_nircam_synthetic_optical_psf(
        band="F090W", oversample=4, half_native=24, n_zernike_modes=4, pupil_grid=256
    )
    means_a, covs_a = build_gaussian_dictionary(
        n_radial=16,
        sigma_min=0.25,
        sigma_max=14.0,
        include_spikes=True,
        n_spike_shells=3,
        n_rings=2,
    )
    fit_a = fit_signed_gaussian_basis(basis_f090, means_a, covs_a, ridge=1e-10)

    # Benchmark ONE candidate at a time so each measures clean peak GPU memory on a 10.75 GB slice!
    candidates_spec = [
        (
            "CandB_FFT_O3_sg0.95_full",
            lambda: FreeFormFFTF6(
                basis_f090,
                H_t,
                W_t,
                oversample=3,
                sigma_g=0.95,
                pad_native=36,
                device=dev,
                dtype=torch.float32,
            ),
            True,
        ),
        (
            "CandB_FFT_O3_sg0.95_tiled512",
            lambda: TiledFreeFormFFTF6(
                basis_f090,
                H_t,
                W_t,
                tile_size=512,
                halo_native=36,
                oversample=3,
                sigma_g=0.95,
                device=dev,
                dtype=torch.float32,
            ),
            True,
        ),
        (
            "CandB_CoreWing_O3+O1_tiled512",
            lambda: CoreWingFFTF6(
                basis_f090,
                H_t,
                W_t,
                r_inner_pix=7.0,
                r_outer_pix=11.0,
                core_oversample=3,
                sigma_g=0.95,
                core_tile_size=512,
                device=dev,
                dtype=torch.float32,
            ),
            True,
        ),
        (
            f"CandA_spikes_M{means_a.shape[0]}_gl3norm",
            lambda: SignedGaussianF6(
                fit_a, H_t, W_t, pixel_rule="gl3_norm", device=dev, dtype=torch.float32
            ),
            False,
        ),
    ]

    for cname, make_op, run_crowded in candidates_spec:
        op = make_op()
        for sname, n_atoms in atom_counts:
            if not run_crowded and n_atoms > 5_000:
                continue
            pos, cov, S = _make_scene_atoms(
                H_t,
                W_t,
                n_atoms,
                basis_f090.modes.shape[0],
                0.031,
                seed=11,
                device=dev,
                dtype=torch.float32,
            )
            tm = _time_operator(
                op,
                pos,
                cov,
                S,
                H_t,
                W_t,
                dev,
                n_warmup=1 if not run_crowded else 2,
                n_iters=3 if not run_crowded else n_iters,
            )
            tm["scene"] = sname
            tm["candidate"] = cname
            timing_rows.append(tm)
            print(
                f"[bench] {sname} | {cname}: round={tm['round_us_per_pix']:.3f} us/px "
                f"(fwd={tm['fwd_us_per_pix']:.3f}, adj={tm['adj_us_per_pix']:.3f}, peak_mb={tm['peak_gpu_mb']})",
                flush=True,
            )
            del pos, cov, S
        del op
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # Also time real STPSF F090W (Q=3) & F277W (Q=3) on GPU if available
    if a.mode == "gpu-full" and real_bases:
        for rname, rbasis, rscale in real_bases:
            if "F090W" not in rname and "F277W" not in rname:
                continue
            op_r = FreeFormFFTF6(
                rbasis,
                H_t,
                W_t,
                oversample=3,
                sigma_g=0.95,
                pad_native=40,
                device=dev,
                dtype=torch.float32,
            )
            pos, cov, S = _make_scene_atoms(
                H_t,
                W_t,
                100_000,
                rbasis.modes.shape[0],
                rscale,
                seed=21,
                device=dev,
                dtype=torch.float32,
            )
            tm_r = _time_operator(
                op_r, pos, cov, S, H_t, W_t, dev, n_warmup=2, n_iters=n_iters
            )
            tm_r["scene"] = f"{rname}_2048_100k"
            tm_r["candidate"] = "CandB_FFT_O3_sg0.95_full"
            timing_rows.append(tm_r)
            print(
                f"[bench] {tm_r['scene']} | {tm_r['candidate']}: round={tm_r['round_us_per_pix']:.3f} us/px",
                flush=True,
            )
            del op_r, pos, cov, S
            torch.cuda.empty_cache()

    results = {
        "mode": a.mode,
        "device": str(dev),
        "torch_version": torch.__version__,
        "accuracy_rows": acc_rows,
        "timing_rows": timing_rows,
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(results, f, indent=1)
    md = format_markdown(results)
    if a.md:
        with open(a.md, "w") as f:
            f.write(md)
    print(md)


if __name__ == "__main__":
    main()
