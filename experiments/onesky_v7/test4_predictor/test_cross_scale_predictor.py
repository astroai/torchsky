"""Automated Test 4 suite (onesky.md §2.5, §11.1): Cross-scale predictor, trust curve & Form A vs B."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

_THIS = Path(__file__).resolve().parent
_T1 = _THIS.parent / "test1_f6"
_T2 = _THIS.parent / "test2_solver"
_T6 = _THIS.parent / "test6_measurement"
for p in (str(_THIS), str(_T1), str(_T2), str(_T6)):
    if p not in sys.path:
        sys.path.insert(0, p)

from cross_scale_predictor import (  # noqa: E402
    build_quadtree_content,
    compute_prior_odds_threshold_grid,
    compute_surprise_map,
    make_k_sigma_fn_from_grid,
    train_cross_scale_predictor,
)
from measure_record import (  # noqa: E402
    MarginalizedMeasurement,
    accumulate_imaging_fold,
)
from psf_models import make_gaussian_optical_psf  # noqa: E402
from stage1_solver import (  # noqa: E402
    ExposureSpec,
    LinearTangentWCS,
    SkyAtoms,
    Stage1Config,
    _render_exposure,
    run_stage1_solver,
)


def _sample_clustered_sky_tree(
    rng: np.random.Generator,
    bounds: tuple[float, float, float, float],
    max_order: int = 4,
    n_filaments: int = 6,
) -> SkyAtoms:
    """Generate a synthetic clustered sky (bright cores + aligned faint knots along filaments)."""
    xmin, xmax, ymin, ymax = bounds
    span = xmax - xmin
    pos_list: list[list[float]] = []
    w_list: list[float] = []
    cov_list: list[np.ndarray] = []
    is_pt: list[bool] = []

    for _ in range(n_filaments):
        x0 = rng.uniform(xmin + 0.15 * span, xmax - 0.15 * span)
        y0 = rng.uniform(ymin + 0.15 * span, ymax - 0.15 * span)
        ang = rng.uniform(0.0, math.pi)
        dx, dy = math.cos(ang), math.sin(ang)
        # Chain of 5 correlated knots along the filament (parent gradients predict children!)
        for j in range(-2, 3):
            px = np.clip(
                x0 + j * 0.08 * span * dx + rng.normal(0.0, 0.01 * span),
                xmin + 0.03 * span,
                xmax - 0.03 * span,
            )
            py = np.clip(
                y0 + j * 0.08 * span * dy + rng.normal(0.0, 0.01 * span),
                ymin + 0.03 * span,
                ymax - 0.03 * span,
            )
            flux = float(rng.uniform(40.0, 120.0) * math.exp(-0.35 * j * j))
            pos_list.append([float(px), float(py)])
            w_list.append(flux)
            cov_list.append(np.zeros((2, 2), dtype=np.float64))
            is_pt.append(True)

    return SkyAtoms(
        pos_sky=np.asarray(pos_list, dtype=np.float64),
        vel_sky=np.zeros((len(pos_list), 2), dtype=np.float64),
        cov_sky=np.asarray(cov_list, dtype=np.float64),
        is_point=np.asarray(is_pt, dtype=bool),
        weights=np.asarray(w_list, dtype=np.float64)[:, None],
        birth_order=np.zeros(len(pos_list), dtype=np.int64),
    )


def test_quadtree_conservation_and_predictor_training_beats_uniform() -> None:
    """Exact parent == sum(4 children) light conservation; shared predictor beats uniform on held-out sky."""
    bounds = (-1.6, 1.6, -1.6, 1.6)
    rng = np.random.default_rng(7)

    # Check exact conservation for mixed exact points + axis-aligned + rotated ellipses
    atoms = SkyAtoms(
        pos_sky=np.array([[-0.5, 0.2], [0.4, -0.3], [0.1, 0.5]]),
        vel_sky=np.zeros((3, 2)),
        cov_sky=np.array(
            [
                [[0.0, 0.0], [0.0, 0.0]],
                [[0.04, 0.0], [0.0, 0.02]],
                [[0.05, 0.02], [0.02, 0.03]],
            ]
        ),
        is_point=np.array([True, False, False]),
        weights=np.array([[100.0, 20.0], [150.0, 60.0], [80.0, 40.0]]),
        birth_order=np.zeros(3, dtype=np.int64),
    )
    tree = build_quadtree_content(atoms, bounds, max_order=4)
    for o in range(4):
        parent = tree.levels[o]
        child_sum = tree.levels[o + 1].reshape(1 << o, 2, 1 << o, 2, 2).sum(axis=(1, 3))
        assert np.max(np.abs(parent - child_sum)) < 1e-13
    # Total flux inside box matches sum of atom weights (all atoms well interior)
    assert np.allclose(tree.levels[0][0, 0], atoms.weights.sum(axis=0), rtol=1e-3)

    # Train shared predictor across orders 1..3 on 12 synthetic filament fields
    train_trees = [
        build_quadtree_content(
            _sample_clustered_sky_tree(rng, bounds), bounds, max_order=4
        )
        for _ in range(12)
    ]
    model, info = train_cross_scale_predictor(
        train_trees, orders=[1, 2, 3], steps=250, seed=1
    )
    assert info["nats_saved_per_flux"] > 0.15, f"predictor did not learn: {info}"

    # Verify held-out generalization across unseen skies AND scale invariance (exact sum == 1)
    val_tree = build_quadtree_content(
        _sample_clustered_sky_tree(rng, bounds), bounds, max_order=4
    )
    val_nll_sum = 0.0
    val_flux = 0.0
    for o in (1, 2, 3):
        p_g = val_tree.levels[o]
        c_g = val_tree.levels[o + 1]
        shares = model.predict_child_shares(p_g)
        # Exact simplex normalization: sum_{m'} P == 1 everywhere
        assert np.max(np.abs(shares.sum(axis=(2, 3, 4)) - 1.0)) < 1e-6
        ny, nx, _ = p_g.shape
        y_c = c_g.reshape(ny, 2, nx, 2, 1).transpose(0, 2, 1, 3, 4)
        val_nll_sum += float(-np.sum(y_c * np.log(np.maximum(shares, 1e-12))))
        val_flux += float(np.sum(y_c))
    val_nll = val_nll_sum / max(val_flux, 1e-12)
    assert val_nll < math.log(4.0) - 0.10, (
        f"held-out split NLL did not beat uniform: {val_nll:.3f}"
    )


def test_form_a_vs_form_b_bright_sibling_dilution_and_discovery() -> None:
    """Quantitatively settles §2.5 open question: Form A suppresses faint companions beside a bright star; Form B does not!"""

    # Construct a 4x4 parent grid (order 2 -> 8x8 child grid order 3) where parent cell (1,1)
    # holds a huge bright star (x_c = 1000, sigma_child = 1.0) in child (0,0) AND a real 5-sigma
    # faint companion predicted at P = 0.005 (x_bar = 5.0 * sigma_child!) in sibling child (0,1).
    # Create a deterministic predictor outputting P = [0.985, 0.005, 0.005, 0.005] on that cell.
    class _FixedPredictor:
        def predict_child_shares(self, parent_grid: np.ndarray) -> np.ndarray:
            ny, nx, K = parent_grid.shape
            out = np.full((ny, nx, 2, 2, K), 0.25 / K, dtype=np.float64)
            out[1, 1, 0, 0, 0] = 0.985
            out[1, 1, 0, 1, 0] = 0.005
            out[1, 1, 1, 0, 0] = 0.005
            out[1, 1, 1, 1, 0] = 0.005
            return out

    parent = np.zeros((4, 4, 1), dtype=np.float64)
    parent[1, 1, 0] = 1000.0  # bright core + faint companion inside same parent cell
    pred = _FixedPredictor()

    res_a = compute_prior_odds_threshold_grid(
        parent,
        pred,
        sigma_parent=2.0,
        sigma_child=1.0,
        k_sigma=5.0,
        trust=1.0,
        odds_form="share",
    )
    res_b = compute_prior_odds_threshold_grid(
        parent,
        pred,
        sigma_parent=2.0,
        sigma_child=1.0,
        k_sigma=5.0,
        trust=1.0,
        odds_form="light",
    )
    res_zero = compute_prior_odds_threshold_grid(
        parent,
        pred,
        sigma_parent=2.0,
        sigma_child=1.0,
        k_sigma=5.0,
        trust=0.0,
        odds_form="light",
    )

    # At trust=0, both are identically k_sigma=5.0 everywhere
    assert np.allclose(res_zero["k_tilde"], 5.0)

    # Sibling child (iy=2, ix=3) carries x_bar = 5.0 (5x local noise!)
    assert abs(res_b["continuation"][2, 3, 0] - 5.0) < 1e-12
    k_sib_a = float(res_a["k_tilde"][2, 3, 0])
    k_sib_b = float(res_b["k_tilde"][2, 3, 0])

    # Form A (share ratio P/P_0 = 0.005/0.25 = 0.02) INFLATES threshold to ~5.73 sigma (suppresses companion!)
    assert k_sib_a > 5.65, (
        f"expected Form A bright-sibling inflation, got {k_sib_a:.3f}"
    )
    # Form B (light vs noise: x_bar=5 > sigma=1) LOWERS threshold below 5.0 (helps detect companion!)
    assert k_sib_b < 4.75, f"expected Form B companion boost, got {k_sib_b:.3f}"

    # Dark empty cell far from bright star: neither form inflates false births below k_sigma!
    assert float(res_b["k_tilde"][0, 0, 0]) >= 5.0
    # Unexpected discovery bound: threshold never exceeds k_max = 6.2 anywhere!
    assert float(np.max(res_a["k_tilde"])) <= 6.2 + 1e-12
    assert float(np.max(res_b["k_tilde"])) <= 6.2 + 1e-12


def test_stage2_trust_improves_untouched_visits_preserves_discovery_and_measurement() -> (
    None
):
    """End-to-end Test 4: rising trust recovers faint predicted sources, keeps discovery, leaves Measurement of Record unbiased."""
    H, W = 48, 48
    pix_scale = 0.05
    bounds = (-1.2, 1.2, -1.2, 1.2)
    basis = make_gaussian_optical_psf(
        sigma_pix=0.95, oversample=4, half_native=6, with_modes=False
    )

    # True sky (for 3 exposures with var0=1, PSF sigma=0.95 -> sqrt(I_3exp) ~ 0.48):
    # - 1 bright anchor star at (-0.45, -0.45) [~36 sigma]
    # - 2 faint companion sources right in the predicted filament zone at (-0.15, -0.45) and (+0.15, -0.45)
    #   each at ~4.6 sigma in train visits (below Stage-1 k=5.0, above Stage-2 k_tilde ~ 4.1!)
    # - 1 UNEXPECTED discovery source in dark corner (+0.98, +0.98) [cell (7,7)] at ~9.5 sigma (> k_max = 6.2!)
    true_pos = np.array(
        [
            [-0.45, -0.45],
            [-0.15, -0.45],
            [0.15, -0.45],
            [0.98, 0.98],
        ],
        dtype=np.float64,
    )
    true_w = np.array([[75.0], [13.4], [9.8], [22.0]], dtype=np.float64)
    true_atoms = SkyAtoms(
        pos_sky=true_pos,
        vel_sky=np.zeros((4, 2)),
        cov_sky=np.zeros((4, 2, 2)),
        is_point=np.array([True, True, True, True]),
        weights=true_w,
        birth_order=np.zeros(4, dtype=np.int64),
    )

    cfg_gen = Stage1Config()

    def _make_visits(n_v: int, seed_offset: int) -> list[ExposureSpec]:
        r_loc = np.random.default_rng(2026 + seed_offset)
        out = []
        for i in range(n_v):
            wcs = LinearTangentWCS(
                H=H,
                W=W,
                pix_scale_arcsec=pix_scale,
                shift_pix=(0.2 * (i % 2), -0.15 * ((i // 2) % 2)),
            )
            var0 = np.full((H, W), 1.0, dtype=np.float64)
            mask = np.ones((H, W), dtype=bool)
            e = ExposureSpec(
                name=f"v_{seed_offset}_{i}",
                y=np.zeros((H, W)),
                mask=mask,
                var0=var0,
                basis=basis,
                wcs=wcs,
                band_idx=0,
                bg_free=False,
            )
            mu = _render_exposure(true_atoms, e, 0.0, cfg_gen)
            e.y = mu + r_loc.normal(scale=1.0, size=(H, W))
            out.append(e)
        return out

    train_exps = _make_visits(3, seed_offset=10)
    untouched_exps = _make_visits(4, seed_offset=200)

    # Stage 1 (trust = 0.0): k_sigma = 5.0 everywhere
    cfg_s1 = Stage1Config(
        k_sigma=5.0, max_rounds=6, trial_orders_pix=(2.0, 0.0), allow_size_open=False
    )
    res_t0 = run_stage1_solver(
        [
            ExposureSpec(
                e.name,
                e.y.copy(),
                e.mask.copy(),
                e.var0.copy(),
                e.basis,
                e.wcs,
                0,
                bg_free=False,
            )
            for e in train_exps
        ],
        cfg_s1,
    )

    # Build a predictor that strongly expects light along y ~ -0.45 (child row 1 of 4x4 -> 8x8)
    # and expects dark sky in the upper-right corner (+0.75, +0.75).
    class _FilamentPredictor:
        def predict_child_shares(self, parent_grid: np.ndarray) -> np.ndarray:
            ny, nx, K = parent_grid.shape
            out = np.full((ny, nx, 2, 2, K), 0.25 / K, dtype=np.float64)
            # In parent row 1 (y in [-0.6, 0.0]), concentrate light strongly into lower child row (y in [-0.6, -0.3])
            out[1, :, 0, :, 0] = 0.48
            out[1, :, 1, :, 0] = 0.02
            # In upper-right dark parent (3,3), keep low share (0.01) in discovery corner
            out[3, 3, 1, 1, 0] = 0.01
            out[3, 3, 0, 0, 0] = 0.97
            out[3, 3, 0, 1, 0] = 0.01
            out[3, 3, 1, 0, 0] = 0.01
            return out

    parent_grid = np.zeros((4, 4, 1), dtype=np.float64)
    parent_grid[1, :, 0] = 120.0  # filament ridge along y in [-0.6, 0.0]
    pred = _FilamentPredictor()
    grid_t1 = compute_prior_odds_threshold_grid(
        parent_grid,
        pred,
        sigma_parent=4.0,
        sigma_child=2.0,
        k_sigma=5.0,
        trust=1.0,
        k_min=3.2,
        k_max=6.2,
        odds_form="light",
    )
    k_fn = make_k_sigma_fn_from_grid(grid_t1["k_tilde"], bounds, default_k_sigma=5.0)
    cfg_s2 = Stage1Config(
        k_sigma=5.0,
        k_sigma_fn=k_fn,
        max_rounds=6,
        trial_orders_pix=(2.0, 0.0),
        allow_size_open=False,
    )
    res_t1 = run_stage1_solver(
        [
            ExposureSpec(
                e.name,
                e.y.copy(),
                e.mask.copy(),
                e.var0.copy(),
                e.basis,
                e.wcs,
                0,
                bg_free=False,
            )
            for e in train_exps
        ],
        cfg_s2,
    )

    # 1. Stage 2 (trust=1) detects BOTH faint filament sources that Stage 1 missed, AND still catches the unexpected discovery!
    assert res_t0.atoms.n_atoms == 2, (
        f"Stage 1 should see only bright + discovery (2), got {res_t0.atoms.n_atoms}"
    )
    assert res_t1.atoms.n_atoms >= 4, (
        f"Stage 2 should detect faint predicted sources + discovery (>=4), got {res_t1.atoms.n_atoms}"
    )
    # Verify unexpected discovery at (+0.98, +0.98) was NOT suppressed!
    d_disc = np.hypot(
        res_t1.atoms.pos_sky[:, 0] - 0.98, res_t1.atoms.pos_sky[:, 1] - 0.98
    )
    assert float(np.min(d_disc)) < 0.05

    # 2. Untouched-visit predictive 2*NLL strictly improves when trust rises from 0 -> 1!
    def _untouched_2nll(atoms: SkyAtoms) -> float:
        tot = 0.0
        for e in untouched_exps:
            mu = _render_exposure(atoms, e, 0.0, cfg_gen)
            tot += float(np.sum((e.y - mu) ** 2 / e.var0))
        return tot

    nll_t0 = _untouched_2nll(res_t0.atoms)
    nll_t1 = _untouched_2nll(res_t1.atoms)
    assert nll_t1 < nll_t0 - 15.0, (
        f"expected untouched-visit gain from trust=1: {nll_t0:.1f} -> {nll_t1:.1f}"
    )

    # 3. Surprise Map flags the unexpected discovery at (+0.75, +0.75) as the highest-surprise cell!
    tree_t1 = build_quadtree_content(res_t1.atoms, bounds, max_order=3)
    surp = compute_surprise_map(parent_grid, tree_t1.levels[3], pred)
    peak_y, peak_x = np.unravel_index(int(np.argmax(surp[:, :, 0])), (8, 8))
    assert (peak_y, peak_x) == (7, 7), (
        f"expected surprise peak at discovery cell (7,7), got ({peak_y},{peak_x})"
    )

    # 4. Measurement of Record invariance (§2.5): changing trust (0 vs 1) does NOT bias the linear
    #    measurement of untouched visits! Compare total light measured on untouched visits under both anchors.
    def _measure_total_light(anchor_atoms: SkyAtoms) -> float:
        rec = accumulate_imaging_fold(
            untouched_exps,
            anchor_atoms,
            np.zeros(len(untouched_exps), dtype=np.float64),
            bounds,
            n_side_report=1,
            cfg=cfg_gen,
        )
        meas = MarginalizedMeasurement(rec)
        est = meas.estimate_contrast(np.array([1.0]), name="total_light")
        assert est.determined and est.kept_share is not None and est.kept_share > 0.99
        assert est.estimate is not None
        # Total measured light = anchor cell light + residual delta
        anc_light = float(np.sum(anchor_atoms.weights))
        return anc_light + float(est.estimate)

    tot_meas_t0 = _measure_total_light(res_t0.atoms)
    tot_meas_t1 = _measure_total_light(res_t1.atoms)
    # Both Stage-1 and Stage-2 anchors yield the EXACT same linear Measurement of Record!
    assert abs(tot_meas_t1 - tot_meas_t0) < 2.5, (
        f"Measurement of Record drifted across trust=0 vs trust=1: {tot_meas_t0:.2f} vs {tot_meas_t1:.2f}"
    )
