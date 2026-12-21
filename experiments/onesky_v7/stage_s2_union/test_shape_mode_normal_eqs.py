"""Shape-mode normal equations on the real renderer: parity with `normal_eq_torch`, zero-flux modes, the
size/shift bias they remove, and the per-filter merge on `ExposureNormalEq`."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_HERE = Path(__file__).resolve().parent
for _d in ("", "../protocol_v2", "../test1_f6", "../test2_solver", "../test3_spectra"):
    _p = str((_HERE / _d).resolve())
    if _p not in sys.path:
        sys.path.insert(0, _p)

from candidate_b_freeform import FreeFormFFTF6  # noqa: E402
from learned_rest_frame import profile_nuisance  # noqa: E402
from psf_models import make_gaussian_optical_psf  # noqa: E402
from run_stage_s2_spherex_learned import normal_eq_torch  # noqa: E402
from shape_mode_normal_eqs import atom_mode_columns, normal_eq_shape_modes  # noqa: E402
from stage1_solver import (  # noqa: E402
    ExposureSpec,
    LinearTangentWCS,
    SkyAtoms,
    _atoms_to_detector,
)

POS = np.array([[-3.0, 1.0], [2.5, -1.5], [0.5, 2.5], [4.0, 3.0], [-1.0, -3.5]])
SIG = np.array([0.5, 0.35, 0.6, 0.0, 0.4])


def _atoms(pos=POS, scale=None) -> SkyAtoms:
    n = len(pos)
    cov = np.zeros((n, 2, 2))
    for i, s in enumerate(SIG):
        cov[i] = np.diag([s * s, (0.7 * s) ** 2])
    if scale is not None:
        cov = cov * np.asarray(scale)[:, None, None]
    return SkyAtoms(
        pos_sky=pos,
        vel_sky=np.zeros((n, 2)),
        cov_sky=cov,
        is_point=SIG == 0,
        weights=np.ones((n, 1)),
        birth_order=np.zeros(n, np.int64),
    )


def _exposure(y, name="bb") -> ExposureSpec:
    return ExposureSpec(
        name=name,
        y=y,
        mask=np.ones(y.shape, bool),
        var0=np.full(y.shape, 1e-4),
        basis=make_gaussian_optical_psf(sigma_pix=1.0, oversample=4, half_native=5),
        wcs=LinearTangentWCS(H=y.shape[0], W=y.shape[1], pix_scale_arcsec=0.3),
        surface_brightness=False,
    )


def _render(atoms, e, f) -> np.ndarray:
    op = FreeFormFFTF6(e.basis, *e.y.shape, device="cpu")
    p, C, _, _ = _atoms_to_detector(atoms, e, 0.0)
    S1 = torch.zeros((1, op.Q1), dtype=torch.float64)
    S1[0, 0] = 1.0
    img = np.zeros(e.y.shape)
    for i in range(atoms.n_atoms):
        img += (
            f[i]
            * op.forward(
                torch.as_tensor(p[i : i + 1]), torch.as_tensor(C[i : i + 1]), S1
            ).numpy()
        )
    return img


def test_no_modes_is_the_dense_builder():
    rng = np.random.default_rng(3)
    atoms = _atoms()
    e = _exposure(rng.normal(0.5, 0.3, (48, 48)))
    e.mask = rng.uniform(size=(48, 48)) > 0.1
    t = torch.ones((atoms.n_atoms, 8), dtype=torch.float64)
    ref = normal_eq_torch(atoms, e, t, kind="broadband", device="cpu")
    new = normal_eq_shape_modes(
        atoms, e, t, kind="broadband", device="cpu", modes=(), tile=17
    )
    assert np.allclose(new.G, ref.G, rtol=1e-10, atol=1e-10 * np.abs(ref.G).max())
    assert np.allclose(new.b, ref.b, rtol=1e-10, atol=1e-10 * np.abs(ref.b).max())
    assert new.chi2_free == pytest.approx(ref.chi2_free, rel=1e-10)
    assert new.dof_free == ref.dof_free


def test_modes_carry_zero_flux():
    atoms = _atoms()
    e = _exposure(np.zeros((64, 64)))
    op = FreeFormFFTF6(e.basis, 64, 64, device="cpu")
    p, C, _, ff = _atoms_to_detector(atoms, e, 0.0)
    for i in range(atoms.n_atoms):
        base, modes = atom_mode_columns(
            op, p[i], C[i], ff[i], ("shift", "cov", "size2")
        )
        assert float(base.sum()) == pytest.approx(1.0, abs=1e-8)
        assert len(modes) == 6
        # each mode moves less than 1e-6 of the atom's unit flux (the renderer's own flux accuracy across
        # its pyramid levels), while it moves 0.06-16 % of the light around (steps scale with the size)
        for m in modes:
            assert abs(float(m.sum())) < 1e-6
            assert float(m.abs().sum()) > 1e-4


def test_modes_remove_the_shape_bias():
    """Data with other sizes (x0.5 to x2.25 in covariance) and a 0.3-pixel offset: the free fluxes are off by
    up to 30 % without modes; with shift, cov and size2 modes they are within 4 % and the fit's reduced chi2
    drops by more than 30x. Shift modes alone leave the fluxes unchanged (to 1e-4: odd modes of even
    profiles)."""
    rng = np.random.default_rng(5)
    f_true = np.array([100.0, 50.0, 80.0, 60.0, 40.0])
    truth = _atoms(POS + np.array([0.09, -0.06]), scale=[2.25, 0.5, 1.8, 1.0, 0.6])
    e = _exposure(np.zeros((48, 48)))
    e.y = _render(truth, e, f_true) + 2.0 + rng.normal(0, 1e-2, (48, 48))
    atoms = _atoms()
    t = torch.ones((atoms.n_atoms, 8), dtype=torch.float64)
    res = {}
    for modes in [(), ("shift",), ("shift", "cov", "size2")]:
        e.f6_op = None
        q = normal_eq_shape_modes(
            atoms, e, t, kind="broadband", device="cpu", modes=modes
        )
        res[modes] = (
            np.linalg.solve(q.G, q.b) / f_true - 1.0,
            q.chi2_free / q.dof_free,
        )
    b0, r0 = res[()]
    b1, r1 = res[("shift",)]
    b3, r3 = res[("shift", "cov", "size2")]
    assert np.abs(b0).max() > 0.2
    np.testing.assert_allclose(b1, b0, atol=1e-4)
    assert np.abs(b3).max() < 0.04
    assert r3 < r0 / 30.0


def test_filter_merge_on_exposure_normal_eqs():
    """Two exposures of one filter share their shape modes: one merged equation whose free-fit dof is the
    pixels less backgrounds, mode ranks and fluxes, and whose free fluxes sit closer to the truth than an
    exposure's own fit."""
    rng = np.random.default_rng(9)
    f_true = np.array([100.0, 50.0, 80.0, 60.0, 40.0])
    truth = _atoms(scale=[1.6, 0.7, 1.4, 1.0, 0.8])
    atoms = _atoms()
    t = torch.ones((atoms.n_atoms, 8), dtype=torch.float64)
    eqs = []
    for i in range(2):
        e = _exposure(np.zeros((48, 48)), name=f"F150W_{i}")
        e.y = _render(truth, e, f_true) + rng.normal(0, 3e-2, (48, 48))
        eqs.append(
            normal_eq_shape_modes(
                atoms,
                e,
                t,
                kind="broadband",
                device="cpu",
                group="F150W",
                modes=("cov",),
            )
        )
    (m,) = profile_nuisance(eqs)
    assert m.name == "F150W" and m.nuisance is not None
    nb = m.nuisance
    rank_d = int(np.linalg.matrix_rank(nb.G_dd, tol=1e-12 * np.abs(nb.G_dd).max()))
    assert m.dof_free == 2 * 48 * 48 - 2 - rank_d - atoms.n_atoms
    f_m = np.linalg.solve(m.G, m.b)
    f_0 = np.linalg.solve(eqs[0].G, eqs[0].b)
    assert np.abs(f_m / f_true - 1).mean() < np.abs(f_0 / f_true - 1).mean()


def test_gauss_newton_recentres_shapes():
    """Shapes far from the fitted ones (x0.3 to x4 in covariance, 0.3-pixel offset), two exposures of one
    filter: modes about the starting shapes leave biases up to 14 % at reduced chi2 19; three Gauss-Newton
    steps (`gauss_newton_shapes`) recover each covariance to 2 %, the fluxes to 0.5 % and reduced chi2 ~1.
    The point atom keeps C = 0."""
    from shape_mode_normal_eqs import gauss_newton_shapes

    rng = np.random.default_rng(5)
    f_true = np.array([100.0, 50.0, 80.0, 60.0, 40.0])
    truth = _atoms(POS + np.array([0.09, -0.06]), scale=[4.0, 0.3, 3.0, 1.0, 0.35])
    exps = []
    for i in range(2):
        e = _exposure(np.zeros((48, 48)), name=f"F150W_{i}")
        e.y = _render(truth, e, f_true) + 2.0 + rng.normal(0, 1e-2, (48, 48))
        exps.append(e)
    atoms = _atoms()
    t = torch.ones((atoms.n_atoms, 8), dtype=torch.float64)

    def merged(a):
        eqs = []
        for e in exps:
            e.f6_op = None
            eqs.append(
                normal_eq_shape_modes(
                    a, e, t, kind="broadband", device="cpu", group="F150W"
                )
            )
        (m,) = profile_nuisance(eqs)
        return eqs, np.linalg.solve(m.G, m.b) / f_true - 1.0, m.chi2_free / m.dof_free

    eqs, b0, r0 = merged(atoms)
    assert np.abs(b0).max() > 0.1 and r0 > 10.0
    for _ in range(3):
        atoms, info = gauss_newton_shapes(atoms, eqs)
        assert info["n_moved"] == atoms.n_atoms
        eqs, b, r = merged(atoms)
    assert np.abs(b).max() < 0.005
    assert r < 1.1
    tr_fit = np.trace(atoms.cov_sky, axis1=1, axis2=2)
    tr_true = np.trace(truth.cov_sky, axis1=1, axis2=2)
    ext = ~truth.is_point
    np.testing.assert_allclose(tr_fit[ext], tr_true[ext], rtol=0.02)
    assert np.all(atoms.cov_sky[truth.is_point] == 0.0)


def test_atoms_outside_the_cutout_get_no_column():
    """An atom that another exposure sees and this cutout does not. In the real v5 run (13 Dec) the renderer
    wrapped 75 % of one such atom's light back into a NIRCam cutout and the support check stopped the run;
    now it has an empty column and no modes, and an atom across the edge keeps its in-image part."""
    rng = np.random.default_rng(5)
    pos = np.vstack(
        [POS, [[30.0, 2.0], [-8.0, 0.5], [2.0, -45.0]]]
    )  # 100 px off, across the edge, 150 px off
    sig = np.concatenate([SIG, [0.4, 0.8, 0.0]])
    n = len(pos)
    cov = np.zeros((n, 2, 2))
    for i, s in enumerate(sig):
        cov[i] = np.diag([s * s, (0.7 * s) ** 2])
    atoms = SkyAtoms(
        pos_sky=pos,
        vel_sky=np.zeros((n, 2)),
        cov_sky=cov,
        is_point=sig == 0,
        weights=np.ones((n, 1)),
        birth_order=np.zeros(n, np.int64),
    )
    e = _exposure(rng.normal(0.5, 0.3, (48, 48)))
    t = torch.ones((n, 8), dtype=torch.float64)
    ref = normal_eq_torch(atoms, e, t, kind="broadband", device="cpu")
    new = normal_eq_shape_modes(
        atoms, e, t, kind="broadband", device="cpu", modes=(), tile=17
    )
    assert np.allclose(new.G, ref.G, rtol=1e-10, atol=1e-10 * np.abs(ref.G).max())
    for off in (5, 7):
        assert np.abs(ref.G[off]).max() == 0.0 and ref.b[off] == 0.0
    assert ref.G[6, 6] > 0.0
    m = normal_eq_shape_modes(atoms, e, t, kind="broadband", device="cpu", tile=17)
    assert m.support_leak_max < 1e-9
    nb = m.nuisance
    for off in (5, 7):
        assert np.abs(nb.G_ff[off]).max() == 0.0 and np.abs(nb.G_fd[off]).max() == 0.0
    assert np.isfinite(m.chi2_free) and np.all(np.isfinite(m.G))


def test_atoms_just_outside_the_cutout_pass_the_support_check():
    """Atoms in the renderer's padding, just outside this cutout, keep only round-off tails on it. Real v5.2
    (15 Dec) stopped when those tails were measured against the atom's own in-cutout energy, itself round-off
    (5e-2 "leak"; up to ~5 here); the check now measures against the atom's energy inside a cutout."""
    rng = np.random.default_rng(7)
    # (x in pixels from the cutout's left edge, sigma in pixels): 0.3"/px, cutout centre at the origin
    pad = [(-10.0, 1.0), (-14.0, 0.0), (-14.0, 0.5), (-18.0, 1.0), (-22.0, 2.0)]
    pos = np.vstack([POS, [[(x - 24.0) * 0.3, 0.6] for x, _ in pad]])
    sig = np.concatenate([SIG, [s * 0.3 for _, s in pad]])
    n = len(pos)
    cov = np.zeros((n, 2, 2))
    for i, s in enumerate(sig):
        cov[i] = np.diag([s * s, (0.7 * s) ** 2])
    atoms = SkyAtoms(
        pos_sky=pos,
        vel_sky=np.zeros((n, 2)),
        cov_sky=cov,
        is_point=sig == 0,
        weights=np.ones((n, 1)),
        birth_order=np.zeros(n, np.int64),
    )
    e = _exposure(rng.normal(0.5, 0.3, (48, 48)))
    t = torch.ones((n, 8), dtype=torch.float64)
    m = normal_eq_shape_modes(atoms, e, t, kind="broadband", device="cpu", tile=17)
    assert m.support_leak_max < 1e-9
    G = m.nuisance.G_ff
    inside = np.abs(np.diag(G)[: len(POS)]).min()
    assert np.abs(G[len(POS) :]).max() < 1e-12 * inside
    assert np.isfinite(m.chi2_free) and np.all(np.isfinite(m.G))


def test_coarse_level_ringing_of_a_sharp_hst_psf_passes_the_support_check():
    """Under a sharp HST ACS stand-in PSF (FWHM 0.065", 0.05"/px), atoms of 0.1-0.25" rendered on a coarse
    pyramid level ring at ~1e-4 of their amplitude outside the support box (energy up to ~4e-8): the renderer's
    own accuracy, not a ghost. Real B1 (16 Dec) stopped on such a 1.8e-9 "leak" against the former 1e-9."""
    from space_loaders import _diffraction_psf_basis

    H, W, pix = 200, 300, 0.05
    basis = _diffraction_psf_basis(
        "acs", fwhm_arcsec=0.065, pix_scale_arcsec=pix, oversample=4, half_native=14
    )
    rng = np.random.default_rng(0)
    e = ExposureSpec(
        name="acs",
        y=rng.normal(0, 1, (H, W)),
        mask=np.ones((H, W), bool),
        var0=np.ones((H, W)),
        basis=basis,
        wcs=LinearTangentWCS(H=H, W=W, pix_scale_arcsec=pix),
        surface_brightness=False,
    )
    sig = 0.25
    atoms = SkyAtoms(
        pos_sky=np.array([[0.0, (-(H / 2) + 10) * pix]]),
        vel_sky=np.zeros((1, 2)),
        cov_sky=np.diag([sig**2, (0.7 * sig) ** 2])[None],
        is_point=np.array([False]),
        weights=np.ones((1, 1)),
        birth_order=np.zeros(1, np.int64),
    )
    t = torch.ones((1, 8), dtype=torch.float64)
    m = normal_eq_shape_modes(atoms, e, t, kind="broadband", device="cpu")
    assert 1e-9 < m.support_leak_max < 1e-6
    with pytest.raises(ValueError, match="outside its support"):
        normal_eq_shape_modes(
            atoms, e, t, kind="broadband", device="cpu", leak_tol=1e-9
        )
