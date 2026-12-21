"""Tests for the Stage S1 `onesky_v3` <-> `onesky_v7` Protocol v2 Bridge."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from v3_v7_bridge import (  # noqa: E402
    align_prediction_to_v3_window,
    format_bridge_markdown,
    load_v3_xpred,
    score_v3_vs_v7_protocol_v2,
)

SAMPLE_V3_NPZ = Path(
    "/Users/fabbros/src/astroai/torchsky/notes/onesky_latent_sky/work/s2_samples/sample_v3_xpred_iczgz5cdq.npz"
)


@pytest.mark.skipif(
    not SAMPLE_V3_NPZ.is_file(), reason="Real onesky_v3 sample npz not present"
)
def test_load_real_v3_xpred_sample_and_protocol_v2_score() -> None:
    """Load real saved `os4_smacs_ctrl/xpred/iczgz5cdq.npz` and verify exact Protocol v2 bridge."""
    rec = load_v3_xpred(SAMPLE_V3_NPZ)
    assert rec.instrument == "WFC3_IR"
    assert rec.band == "F140W"
    assert rec.shape == (245, 219)
    assert (rec.y0, rec.x0) == (394, 425)
    assert rec.valid.sum() > 20000
    assert np.all(np.isfinite(rec.data)) and np.all(np.isfinite(rec.model))

    # Build a full-detector 1014x1014 dummy v7 array placing a slightly improved mean inside [y0:y0+h, x0:x0+w]
    full_v7_mean = np.zeros((1014, 1014), dtype=np.float64)
    full_v7_var = np.ones((1014, 1014), dtype=np.float64)
    sy, sx = rec.slice_yx
    # Shrink residual slightly on valid pixels -> must strictly beat v3 in common_var mean_lpd!
    full_v7_mean[sy, sx] = rec.model + 0.15 * (rec.data - rec.model)
    full_v7_var[sy, sx] = rec.sigma * rec.sigma

    aligned = align_prediction_to_v3_window(full_v7_mean, full_v7_var, rec)
    assert aligned.mean.shape == rec.shape

    rep = score_v3_vs_v7_protocol_v2(
        {"os4_smacs_ctrl": {rec.rootname: rec}},
        {"onesky_v7": {rec.rootname: (full_v7_mean, full_v7_var)}},
        reference_method="os4_smacs_ctrl",
        n_boot=100,
    )
    assert rep["n_common_exposures"] == 1
    hl_com = rep["overall_common_var"]["classes_rare_quarantined"]["headline >=5"]
    assert hl_com["n_data"] > 0
    assert hl_com["methods"]["onesky_v7"]["delta_lpd_minus_ref"]["value"] > 0.0
    md = format_bridge_markdown(rep)
    assert "Native Predictive Variance" in md and "Common Protocol Variance" in md


def test_v3_v7_bridge_multi_visit_bootstrap_and_rare_quarantine(tmp_path: Path) -> None:
    """Verify exact window slicing, visit bootstrap CIs, rare-event quarantine, and both variance modes."""
    rng = np.random.default_rng(77)
    v3_dir = tmp_path / "v3_xpred"
    v3_dir.mkdir()
    v7_preds: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    readout_map: dict[str, tuple[str, bool]] = {}

    for i in range(6):
        root = f"exp_{i:02d}"
        H, W = 64, 64
        y0, x0, h, w = 12, 16, 32, 32
        yy, xx = np.mgrid[0:H, 0:W]
        true_full = 1.0 + 30.0 * np.exp(
            -0.5 * ((xx - 30.0) ** 2 + (yy - 28.0) ** 2) / 9.0
        )
        sigma_true = 0.5
        data_full = true_full + rng.normal(0.0, sigma_true, size=(H, W))
        # Inject one 40-sigma cosmic-ray hit on 2-read exposures
        is_2read = i % 2 == 0
        if is_2read:
            data_full[y0 + 5, x0 + 5] += 40.0 * sigma_true
        readout_map[root] = ("RAPID/g2" if is_2read else "BRIGHT1/g5", is_2read)

        # v3 model has a 10% core error; v7 model matches true_full closely
        v3_full = 1.0 + 27.0 * np.exp(
            -0.5 * ((xx - 30.0) ** 2 + (yy - 28.0) ** 2) / 9.0
        )
        v7_full = 1.0 + 29.8 * np.exp(
            -0.5 * ((xx - 30.0) ** 2 + (yy - 28.0) ** 2) / 9.0
        )

        np.savez(
            v3_dir / f"{root}.npz",
            data=data_full[y0 : y0 + h, x0 : x0 + w].astype(np.float32),
            err=np.full((h, w), sigma_true, dtype=np.float32),
            valid=np.ones((h, w), dtype=bool),
            model=v3_full[y0 : y0 + h, x0 : x0 + w].astype(np.float32),
            sigma=np.full((h, w), sigma_true, dtype=np.float32),
            band=np.array("F277W"),
            instrument=np.array("NIRCAM"),
            group=np.array(f"visit_{i}"),
            y0=np.int64(y0),
            x0=np.int64(x0),
        )
        v7_preds[root] = (v7_full, np.full((H, W), sigma_true * sigma_true))

    v3_loaded = {p.stem: load_v3_xpred(p) for p in sorted(v3_dir.glob("*.npz"))}
    rep = score_v3_vs_v7_protocol_v2(
        {"onesky_v3": v3_loaded},
        {"onesky_v7": v7_preds},
        reference_method="onesky_v3",
        readout_by_root=readout_map,
        unit_kind="visit",
        n_boot=200,
    )
    assert rep["n_common_exposures"] == 6
    # Cosmic rays on the 3 2-read exposures must be quarantined!
    assert rep["overall_native_var"]["rare_events_stratum"]["n_data"] == 3
    hl = rep["overall_common_var"]["classes_rare_quarantined"]["headline >=5"]
    dl = hl["methods"]["onesky_v7"]["delta_lpd_minus_ref"]
    assert dl["value"] > 0.1 and dl["lo"] is not None and dl["lo"] > 0.0
    assert "NIRCAM/F277W" in rep["by_instrument_band"]


def test_load_v7_atoms_checkpoint_and_kernel_matching(tmp_path: Path) -> None:
    """Verify `load_v7_atoms_checkpoint` and `_match_learned_h0` round-trip saved Test 2 checkpoints."""
    from run_v3_v7_bridge import _match_learned_h0, load_v7_atoms_checkpoint

    ckpt = tmp_path / "lmc_arm2b_seed1.npz"
    h0 = np.eye(7, dtype=np.float64)
    np.savez_compressed(
        str(ckpt),
        pos_sky=np.array([[0.1, -0.2], [0.5, 0.3]], dtype=np.float64),
        vel_sky=np.zeros((2, 2), dtype=np.float64),
        cov_sky=np.zeros((2, 2, 2), dtype=np.float64),
        is_point=np.array([True, False], dtype=bool),
        weights=np.array([[10.0], [25.0]], dtype=np.float64),
        birth_order=np.array([0, 1], dtype=np.int64),
        active_mask=np.array([[True], [True]], dtype=bool),
        bg=np.array([0.25], dtype=np.float64),
        h0_NIRCAM_NRCBLONG_F277W=h0,
    )
    atoms, lh0 = load_v7_atoms_checkpoint(ckpt)
    assert atoms.n_atoms == 2
    assert atoms.active_mask is not None and bool(atoms.active_mask[0, 0])
    matched = _match_learned_h0(lh0, "NIRCAM|NRCBLONG|F277W")
    assert matched is not None and "NIRCAM|NRCBLONG|F277W" in matched
    assert np.allclose(matched["NIRCAM|NRCBLONG|F277W"], h0)
