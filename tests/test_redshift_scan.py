"""FFT profile-likelihood scan against its brute-force float64 oracle."""

from __future__ import annotations

import math

import pytest
import torch

import torchsky
from torchsky import redshift_scan
from torchsky.redshift_scan import (
    ParabolicMinimum,
    ScanResult,
    direct_chi2,
    local_minima,
    parabolic_minimum,
    profile_scan,
)

pytestmark = pytest.mark.needs_float64

F64 = torch.float64
# SDSS coadd pixel: 1e-4 in log10(lambda).
DU = 1.0e-4 * math.log(10.0)
N_PIX = 1500
N_TEMPLATE = 2100
OFFSET = -300  # template sample j sits at data index j - 300 at lag 0
LAGS = (-250, 250)

# (centre in template samples, amplitude, sigma in samples)
LINES_A = [
    (420.0, -0.55, 4.0),
    (700.0, 0.8, 3.0),
    (980.0, -0.35, 6.0),
    (1250.0, 0.6, 3.5),
    (1530.0, -0.45, 5.0),
    (1800.0, 0.3, 4.0),
]
LINES_B = [
    (520.0, 0.5, 5.0),
    (860.0, -0.4, 4.0),
    (1400.0, 0.7, 3.0),
    (1700.0, -0.3, 6.0),
]


def _profile(x: torch.Tensor, lines: list[tuple[float, float, float]]) -> torch.Tensor:
    out = torch.zeros_like(x)
    for centre, amp, sig in lines:
        out = out + amp * torch.exp(-0.5 * ((x - centre) / sig) ** 2)
    return out


def _templates_at(x: torch.Tensor) -> torch.Tensor:
    """Three rest templates at fractional template positions ``x``: two
    positive line spectra and a Jacobian-like derivative of the first."""
    t0 = 1.0 + 0.2 * torch.sin(2.0 * math.pi * x / 700.0) + _profile(x, LINES_A)
    t1 = 0.6 + 0.1 * torch.cos(2.0 * math.pi * x / 900.0) + _profile(x, LINES_B)
    h = 1.0e-3
    plus = 0.2 * torch.sin(2.0 * math.pi * (x + h) / 700.0) + _profile(x + h, LINES_A)
    minus = 0.2 * torch.sin(2.0 * math.pi * (x - h) / 700.0) + _profile(x - h, LINES_A)
    t2 = 3.0 * (plus - minus) / (2.0 * h)
    return torch.stack([t0, t1, t2])


def _observed_basis(n_pix: int = N_PIX) -> torch.Tensor:
    """Legendre P0..P2 times a fixed telluric-like transmission factor."""
    x = torch.linspace(-1.0, 1.0, n_pix, dtype=F64)
    i = torch.arange(n_pix, dtype=F64)
    transmission = 1.0 - 0.5 * torch.exp(-0.5 * ((i - 800.0) / 15.0) ** 2)
    legendre = torch.stack([torch.ones_like(x), x, 0.5 * (3.0 * x * x - 1.0)])
    return (legendre * transmission).unsqueeze(0)


TRUE_COEF = torch.tensor(
    [[1.0, 0.08, -0.03], [0.35, -0.05, 0.0], [0.05, 0.0, 0.0]], dtype=F64
)


def _templates() -> torch.Tensor:
    return _templates_at(torch.arange(N_TEMPLATE, dtype=F64))


def _model(shift: float, coef: torch.Tensor = TRUE_COEF) -> torch.Tensor:
    """Noise-free data for a continuous shift in grid steps."""
    position = torch.arange(N_PIX, dtype=F64) - shift - OFFSET
    shifted = _templates_at(position)  # [K, N]
    return torch.einsum("km,mn,kn->n", coef, _observed_basis()[0], shifted)


def _noisy(
    shift: float, snr: float, batch: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    model = _model(shift)
    sigma = float(model.abs().mean()) / snr
    gen = torch.Generator().manual_seed(seed)
    flux = model + sigma * torch.randn(batch, N_PIX, generator=gen, dtype=F64)
    weight = torch.full((batch, N_PIX), sigma**-2, dtype=F64)
    return flux, weight


def _scan(flux, weight, **kwargs) -> ScanResult:
    kwargs.setdefault("du", DU)
    kwargs.setdefault("template_offset", OFFSET)
    return profile_scan(flux, weight, _templates(), _observed_basis(), LAGS, **kwargs)


def _direct(flux, weight, lags=LAGS, **kwargs) -> torch.Tensor:
    kwargs.setdefault("template_offset", OFFSET)
    return direct_chi2(flux, weight, _templates(), _observed_basis(), lags, **kwargs)


# ------------------------------------------------------------------ agreement


@pytest.mark.parametrize("reference", ["best-constant", "per-lag"])
@pytest.mark.parametrize("snr", [10.0, 100.0, 300.0])
def test_fft_matches_direct_float64(snr: float, reference: str) -> None:
    flux, weight = _noisy(shift=37.4, snr=snr, batch=2, seed=1)
    result = _scan(flux, weight, reference=reference)
    oracle = _direct(flux, weight)
    diff = (result.chi2 - oracle).abs()

    # Gate: |Δχ²| < 0.01 within ±5 lags of every local minimum.
    near = torch.zeros_like(result.minima)
    for b, i in torch.nonzero(result.minima).tolist():
        near[b, max(i - 5, 0) : i + 6] = True
    assert int(result.minima.sum()) >= 4
    assert float(diff[near].max()) < 0.01
    # Elsewhere: relative agreement.
    assert float((diff / oracle).max()) < 1e-9


def test_float64_gate_needs_reference_centring_only_for_cancellation() -> None:
    # The reference changes round-off only: every reference gives the same χ².
    flux, weight = _noisy(shift=-61.2, snr=300.0, batch=1, seed=2)
    a = _scan(flux, weight, reference="best-constant").chi2
    b = _scan(flux, weight, reference="per-lag").chi2
    c = _scan(flux, weight, reference=TRUE_COEF).chi2
    d = _scan(flux, weight, reference=torch.zeros(3, 3, dtype=F64)).chi2
    oracle = _direct(flux, weight)
    for value in (a, b, c, d):
        torch.testing.assert_close(value, oracle, rtol=1e-8, atol=0.01)


# ------------------------------------------------------------------- recovery


@pytest.mark.parametrize("shift", [23, -41, 0])
def test_integer_shift_recovered_with_sign(shift: int) -> None:
    flux = _model(float(shift)).unsqueeze(0)
    weight = torch.full_like(flux, 1.0e6)  # sigma = 1e-3 of a unit continuum
    result = _scan(flux, weight, return_coefficients=True)
    best = int(result.chi2.argmin())
    assert int(result.lags[best]) == shift
    assert float(result.zeta[best]) == pytest.approx(shift * DU, abs=0.0)
    # Noise-free: χ² at the true lag is round-off; the neighbours are not.
    assert float(result.chi2[0, best]) < 1e-12 * float((weight * flux**2).sum())
    # The Jacobian template absorbs part of a one-lag offset, not all of it.
    assert float(result.chi2[0, best - 1]) > 100.0
    assert float(result.chi2[0, best + 1]) > 100.0
    assert result.coefficients is not None
    torch.testing.assert_close(
        result.coefficients[0, best], TRUE_COEF, rtol=0, atol=1e-9
    )


def test_positive_lag_is_redshift() -> None:
    # A single emission line at template sample 1000 observed at data pixel
    # 1000 + OFFSET + 30 is a shift to larger u: lag +30, zeta > 0.
    templates = torch.zeros(1, N_TEMPLATE, dtype=F64)
    templates[0] = 1.0 + _profile(
        torch.arange(N_TEMPLATE, dtype=F64), [(1000.0, 1.0, 3.0)]
    )
    i = torch.arange(N_PIX, dtype=F64)
    flux = (1.0 + _profile(i, [(1000.0 + OFFSET + 30.0, 1.0, 3.0)])).unsqueeze(0)
    basis = torch.ones(1, 1, N_PIX, dtype=F64)
    result = profile_scan(
        flux,
        torch.ones_like(flux),
        templates,
        basis,
        LAGS,
        du=DU,
        template_offset=OFFSET,
    )
    best = int(result.chi2.argmin())
    assert int(result.lags[best]) == 30
    assert float(result.zeta[best]) > 0.0


@pytest.mark.parametrize("shift", [12.37, -7.71, 0.5])
def test_sub_lag_shift_recovered_by_parabola(shift: float) -> None:
    flux = _model(shift).unsqueeze(0)
    result = _scan(flux, torch.ones_like(flux))
    best = result.chi2.argmin(dim=-1)
    assert bool(result.minima[0, best[0]])
    vertex = parabolic_minimum(result.chi2, result.lags, best)
    assert isinstance(vertex, ParabolicMinimum)
    # Lines are 3-6 samples wide, so χ²(l) is close to a parabola within one
    # lag of its minimum; the 3-point vertex bias is far below 0.05 lag.
    assert float(vertex.lag[0]) == pytest.approx(shift, abs=0.05)
    assert float(vertex.curvature[0]) > 0.0
    assert float(vertex.chi2[0]) <= float(result.chi2[0, best[0]])


# --------------------------------------------------------------- edges, masks


def test_no_wraparound_at_the_lag_limits() -> None:
    # The template is exactly as long as the scan needs, with strong features
    # at both ends. A circular correlation would fold one end onto the other
    # at the extreme lags.
    lo, hi = -40, 60
    n_pix, offset = 500, 0
    n_template = n_pix + (hi - lo)
    j = torch.arange(n_template, dtype=F64)
    templates = torch.stack(
        [
            1.0
            + _profile(
                j, [(2.0, 5.0, 1.5), (n_template - 3.0, -4.0, 1.5), (300.0, 1.0, 4.0)]
            ),
            torch.cos(2.0 * math.pi * j / 97.0),
        ]
    )
    x = torch.linspace(-1.0, 1.0, n_pix, dtype=F64)
    basis = torch.stack([torch.ones_like(x), x]).unsqueeze(0)
    gen = torch.Generator().manual_seed(3)
    flux = 1.0 + 0.1 * torch.randn(2, n_pix, generator=gen, dtype=F64)
    weight = torch.ones_like(flux)
    # Shift the whole problem so the first scored pixel reads template sample 0
    # at the largest lag and the last reads the last sample at the smallest.
    offset = -hi
    result = profile_scan(
        flux, weight, templates, basis, (lo, hi), du=DU, template_offset=offset
    )
    oracle = direct_chi2(
        flux, weight, templates, basis, (lo, hi), template_offset=offset
    )
    torch.testing.assert_close(result.chi2, oracle, rtol=1e-11, atol=1e-9)
    assert int(result.n_pixels[0]) == n_pix
    # One more lag on either side leaves pixels uncovered.
    for lags in ((lo - 1, hi), (lo, hi + 1)):
        with pytest.raises(ValueError, match="no template sample"):
            profile_scan(
                flux, weight, templates, basis, lags, du=DU, template_offset=offset
            )


def test_masked_pixels_are_ignored() -> None:
    flux, weight = _noisy(shift=15.0, snr=50.0, batch=1, seed=4)
    weight[:, 300:340] = 0.0
    weight[:, 1100] = 0.0
    garbage = flux.clone()
    garbage[:, 300:340] = float("nan")
    garbage[:, 1100] = 1.0e30
    a = _scan(flux, weight).chi2
    b = _scan(garbage, weight).chi2
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    torch.testing.assert_close(a, _direct(garbage, weight), rtol=1e-10, atol=1e-6)
    assert int(_scan(flux, weight).n_pixels[0]) == N_PIX - 41


def test_outside_drop_scores_one_pixel_set_for_every_lag() -> None:
    flux, weight = _noisy(shift=5.0, snr=50.0, batch=1, seed=5)
    wide = (-400, 400)  # pixels near both ends lose their template sample
    with pytest.raises(ValueError, match="outside='drop'"):
        profile_scan(
            flux,
            weight,
            _templates(),
            _observed_basis(),
            wide,
            du=DU,
            template_offset=OFFSET,
        )
    result = profile_scan(
        flux,
        weight,
        _templates(),
        _observed_basis(),
        wide,
        du=DU,
        template_offset=OFFSET,
        outside="drop",
    )
    # Pixel i is covered at every lag iff 400 + OFFSET <= i <= -400 + OFFSET + 2099.
    assert (
        int(result.n_pixels[0]) == (-400 + OFFSET + N_TEMPLATE - 1) - (400 + OFFSET) + 1
    )
    oracle = _direct(flux, weight, lags=wide, outside="drop")
    torch.testing.assert_close(result.chi2, oracle, rtol=1e-9, atol=1e-6)


def test_object_without_scored_pixels_is_refused() -> None:
    flux, weight = _noisy(shift=0.0, snr=50.0, batch=2, seed=6)
    weight[1] = 0.0
    with pytest.raises(ValueError, match="no positive-weight pixel"):
        _scan(flux, weight)


# -------------------------------------------------------------- batch, blocks


def test_batch_matches_single_objects() -> None:
    flux, weight = _noisy(shift=-12.0, snr=100.0, batch=3, seed=7)
    weight[1, 200:260] = 0.0
    gen = torch.Generator().manual_seed(8)
    basis = _observed_basis().expand(3, -1, -1) * (
        1.0 + 0.05 * torch.rand(3, 1, 1, generator=gen, dtype=F64)
    )
    batched = profile_scan(
        flux,
        weight,
        _templates(),
        basis,
        LAGS,
        du=DU,
        template_offset=OFFSET,
        return_coefficients=True,
    )
    for b in range(3):
        single = profile_scan(
            flux[b : b + 1],
            weight[b : b + 1],
            _templates(),
            basis[b : b + 1],
            LAGS,
            du=DU,
            template_offset=OFFSET,
            return_coefficients=True,
        )
        torch.testing.assert_close(
            batched.chi2[b : b + 1], single.chi2, rtol=1e-12, atol=1e-8
        )
        assert batched.coefficients is not None and single.coefficients is not None
        torch.testing.assert_close(
            batched.coefficients[b : b + 1], single.coefficients, rtol=1e-9, atol=1e-12
        )


def test_shared_basis_broadcasts() -> None:
    flux, weight = _noisy(shift=3.0, snr=30.0, batch=2, seed=9)
    shared = _scan(flux, weight).chi2
    expanded = profile_scan(
        flux,
        weight,
        _templates(),
        _observed_basis().expand(2, -1, -1),
        LAGS,
        du=DU,
        template_offset=OFFSET,
    ).chi2
    torch.testing.assert_close(shared, expanded, rtol=0, atol=0)


def test_fft_blocking_does_not_change_results(monkeypatch: pytest.MonkeyPatch) -> None:
    flux, weight = _noisy(shift=8.0, snr=100.0, batch=2, seed=10)
    reference = _scan(flux, weight, return_coefficients=True)
    monkeypatch.setattr(redshift_scan, "_FFT_BLOCK_ELEMENTS", 1)
    blocked = _scan(flux, weight, return_coefficients=True)
    torch.testing.assert_close(blocked.chi2, reference.chi2, rtol=0, atol=0)
    torch.testing.assert_close(
        blocked.coefficients, reference.coefficients, rtol=0, atol=0
    )


@pytest.mark.parametrize("reference", ["best-constant", "per-lag", "tensor"])
def test_lag_blocking_does_not_change_results(
    monkeypatch: pytest.MonkeyPatch, reference: str
) -> None:
    # A is assembled, certified and factored per lag block; one block per lag
    # must give the single-block result to round-off.
    flux, weight = _noisy(shift=8.0, snr=100.0, batch=2, seed=10)
    ref = TRUE_COEF if reference == "tensor" else reference
    whole = _scan(flux, weight, reference=ref, return_coefficients=True)
    monkeypatch.setattr(redshift_scan, "_SOLVE_BLOCK_BYTES", 1)
    blocked = _scan(flux, weight, reference=ref, return_coefficients=True)
    torch.testing.assert_close(blocked.chi2, whole.chi2, rtol=1e-12, atol=1e-9)
    torch.testing.assert_close(
        blocked.coefficients, whole.coefficients, rtol=1e-9, atol=1e-12
    )
    if reference == "best-constant":
        torch.testing.assert_close(
            blocked.reference, whole.reference, rtol=1e-9, atol=1e-12
        )


def test_lag_blocking_reports_the_same_singular_lags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flux, weight = _noisy(shift=0.0, snr=50.0, batch=1, seed=13)
    partial = _templates().clone()
    partial[2] = 0.0
    partial[2, 1900:1950] = 1.0
    masks = []
    for block_bytes in (1 << 26, 9 * 9 * 8 * 7):  # one block; 7 lags per block
        monkeypatch.setattr(redshift_scan, "_SOLVE_BLOCK_BYTES", block_bytes)
        for reference in ("best-constant", "per-lag"):
            with pytest.raises(redshift_scan.NotPositiveDefiniteError) as caught:
                profile_scan(
                    flux,
                    weight,
                    partial,
                    _observed_basis(),
                    LAGS,
                    du=DU,
                    template_offset=OFFSET,
                    reference=reference,
                )
            masks.append(caught.value.mask)
    assert 0 < int(masks[0].sum()) < masks[0].numel()
    for mask in masks[1:]:
        assert torch.equal(mask, masks[0])


def test_distinct_correlations_build_a_symmetric_normal_matrix() -> None:
    # A_(km),(k'm') and A_(km'),(k'm) share one correlation; the assembled A
    # must equal the brute-force normal matrix entry by entry.
    flux, weight = _noisy(shift=3.0, snr=50.0, batch=2, seed=17)
    lags = torch.tensor([-250, -3, 0, 3, 250])
    eq = redshift_scan._normal_equations(
        flux, weight, _templates(), _observed_basis(), lags, OFFSET, "raise"
    )
    k, m = 3, 3
    assert eq.table.shape[-1] == (k * (k + 1) // 2) * (m * (m + 1) // 2)
    pixel = torch.arange(N_PIX)
    for col, lag in enumerate(lags.tolist()):
        shifted = _templates()[:, pixel - lag - OFFSET]
        design = (shifted[:, None, :] * _observed_basis()[0][None]).reshape(k * m, -1)
        exact = torch.einsum("bn,pn,qn->bpq", weight, design, design)
        torch.testing.assert_close(eq.A[:, col], exact, rtol=1e-11, atol=1e-6)
        torch.testing.assert_close(eq.A[:, col], eq.A[:, col].mT, rtol=0, atol=0)


def test_arbitrary_lag_subset_matches_full_scan() -> None:
    flux, weight = _noisy(shift=-20.0, snr=100.0, batch=1, seed=11)
    lags = torch.tensor([-250, -101, -20, -19, 7, 250])
    subset = profile_scan(
        flux,
        weight,
        _templates(),
        _observed_basis(),
        lags,
        du=DU,
        template_offset=OFFSET,
    )
    full = _scan(flux, weight)
    torch.testing.assert_close(
        subset.chi2, full.chi2[:, lags + 250], rtol=1e-12, atol=1e-8
    )


def test_coefficients_match_direct_least_squares() -> None:
    flux, weight = _noisy(shift=9.0, snr=100.0, batch=1, seed=12)
    result = _scan(flux, weight, return_coefficients=True)
    best = int(result.chi2.argmin())
    lag = int(result.lags[best])
    i = torch.arange(N_PIX)
    shifted = _templates()[:, i - lag - OFFSET]
    design = (shifted[:, None, :] * _observed_basis()[0][None]).reshape(9, N_PIX).T
    sw = weight[0].sqrt()
    coef = torch.linalg.lstsq(sw[:, None] * design, (sw * flux[0])[:, None]).solution
    assert result.coefficients is not None
    torch.testing.assert_close(
        result.coefficients[0, best].reshape(-1), coef[:, 0], rtol=1e-8, atol=1e-10
    )


# ------------------------------------------------------------- singular, ridge


def test_singular_normal_matrix_is_refused() -> None:
    flux, weight = _noisy(shift=0.0, snr=50.0, batch=1, seed=13)
    templates = _templates()
    duplicated = torch.cat([templates, templates[:1]])
    with pytest.raises(ValueError, match="not certifiably positive definite"):
        profile_scan(
            flux,
            weight,
            duplicated,
            _observed_basis(),
            LAGS,
            du=DU,
            template_offset=OFFSET,
        )
    zero = torch.cat([templates, torch.zeros(1, N_TEMPLATE, dtype=F64)])
    with pytest.raises(ValueError, match="not certifiably positive definite"):
        profile_scan(
            flux, weight, zero, _observed_basis(), LAGS, du=DU, template_offset=OFFSET
        )
    # Degenerate only at some lags: a template whose support is scored only
    # for part of the lag range.
    partial = templates.clone()
    partial[2] = 0.0
    partial[2, 1900:1950] = 1.0
    with pytest.raises(
        redshift_scan.NotPositiveDefiniteError,
        match="not certifiably positive definite",
    ) as caught:
        profile_scan(
            flux,
            weight,
            partial,
            _observed_basis(),
            LAGS,
            du=DU,
            template_offset=OFFSET,
        )
    # The typed error names the failing lags: some, not all, of the range.
    mask = caught.value.mask
    assert mask.shape == (1, caught.value.lags.numel())
    assert 0 < int(mask.sum()) < mask.numel()


def test_round_off_cannot_hide_an_exact_degeneracy() -> None:
    # T3 = 0.7 T0 + 1.3 T1 makes A exactly singular. FFT round-off leaves its
    # smallest eigenvalue at about ±1e-16 after equilibration, so a plain
    # Cholesky succeeds at some lags; certification against the round-off
    # bound refuses every one of them.
    flux, weight = _noisy(shift=0.0, snr=50.0, batch=1, seed=13)
    templates = _templates()
    dependent = torch.cat([templates, (0.7 * templates[0] + 1.3 * templates[1])[None]])
    lags = torch.arange(-250, 251)
    eq = redshift_scan._normal_equations(
        flux, weight, dependent, _observed_basis(), lags, OFFSET, "raise"
    )
    scale = eq.A.diagonal(dim1=-2, dim2=-1).rsqrt()
    _, info = torch.linalg.cholesky_ex(eq.A * scale[..., :, None] * scale[..., None, :])
    accepted = lags[(info == 0)[0]]
    assert accepted.numel() > 0
    for lag in accepted.tolist():
        with pytest.raises(ValueError, match="not certifiably positive definite"):
            profile_scan(
                flux,
                weight,
                dependent,
                _observed_basis(),
                torch.tensor([lag]),
                du=DU,
                template_offset=OFFSET,
            )


def test_ridge_regularises_and_matches_penalised_oracle() -> None:
    flux, weight = _noisy(shift=0.0, snr=50.0, batch=1, seed=14)
    templates = _templates()
    duplicated = torch.cat([templates, templates[:1]])
    ridge = 10.0
    result = profile_scan(
        flux,
        weight,
        duplicated,
        _observed_basis(),
        LAGS,
        du=DU,
        template_offset=OFFSET,
        ridge=ridge,
        return_coefficients=True,
    )
    oracle = direct_chi2(
        flux,
        weight,
        duplicated,
        _observed_basis(),
        LAGS,
        template_offset=OFFSET,
        ridge=ridge,
    )
    torch.testing.assert_close(result.chi2, oracle, rtol=1e-9, atol=1e-6)
    # The penalty splits the duplicated amplitude equally between the copies.
    assert result.coefficients is not None
    best = int(result.chi2.argmin())
    torch.testing.assert_close(
        result.coefficients[0, best, 0],
        result.coefficients[0, best, 3],
        rtol=1e-6,
        atol=1e-9,
    )
    # The ridge penalty only adds: χ²_ridge ≥ unregularised fit of the same data.
    plain = _scan(flux, weight).chi2
    assert bool((result.chi2 >= plain - 1e-6).all())


def _worst_bound_ratio(flux, weight, templates, basis, lags, offset) -> float:
    """Largest |A_fft − A_direct| / bound over all entries and lags."""
    eq = redshift_scan._normal_equations(
        flux, weight, templates, basis, lags, offset, "raise"
    )
    k, m = templates.shape[0], basis.shape[1]
    pixel = torch.arange(weight.shape[1])
    worst = 0.0
    for col, lag in enumerate(lags.tolist()):
        shifted = templates[:, pixel - lag - offset]
        design = (shifted[:, None, :] * basis[0][None]).reshape(k * m, -1)
        exact = torch.einsum("bn,pn,qn->bpq", weight, design, design)
        worst = max(worst, float(((eq.A[:, col] - exact).abs() / eq.error).max()))
    return worst


def test_fft_error_bound_covers_measured_round_off() -> None:
    # The certification threshold is the bound on the FFT round-off of A.
    # Measured errors must sit well inside it: on the smooth fixture at S/N
    # 300, and for spiky templates, sparse weights, and nine decades of range.
    flux, weight = _noisy(10.0, 300.0, 1, 16)
    smooth = _worst_bound_ratio(
        flux, weight, _templates(), _observed_basis(), torch.arange(-250, 251), OFFSET
    )
    gen = torch.Generator().manual_seed(15)
    n_pix, n_template = 1024, 1400
    templates = torch.zeros(3, n_template, dtype=F64)
    templates[0] = 1.0
    templates[1, ::97] = 1.0e3
    templates[2] = torch.randn(n_template, generator=gen, dtype=F64) * torch.logspace(
        -6, 3, n_template, dtype=F64
    )
    basis = torch.stack(
        [torch.ones(n_pix, dtype=F64), torch.linspace(-1.0, 1.0, n_pix, dtype=F64)]
    ).unsqueeze(0)
    weight = torch.rand(2, n_pix, generator=gen, dtype=F64) * torch.logspace(
        -4, 4, n_pix, dtype=F64
    )
    weight[:, ::3] = 0.0
    flux = torch.randn(2, n_pix, generator=gen, dtype=F64)
    spiky = _worst_bound_ratio(
        flux, weight, templates, basis, torch.arange(-150, 201), -200
    )
    assert smooth < 0.05
    assert spiky < 0.05


# ------------------------------------------------------------- minima helpers


def test_local_minima_rules() -> None:
    chi2 = torch.tensor(
        [
            [5.0, 3.0, 4.0, 2.0, 6.0],  # minima at 1 and 3
            [1.0, 2.0, 3.0, 4.0, 5.0],  # edge minimum only: none reported
            [5.0, 3.0, 3.0, 5.0, 6.0],  # plateau: first sample
            [5.0, 3.0, 3.0, 2.0, 4.0],  # plateau that keeps falling: not a minimum
        ],
        dtype=F64,
    )
    expected = torch.tensor(
        [
            [False, True, False, True, False],
            [False, False, False, False, False],
            [False, True, False, False, False],
            [False, False, False, True, False],
        ]
    )
    assert torch.equal(local_minima(chi2), expected)
    with pytest.raises(ValueError, match="NaN"):
        local_minima(torch.tensor([1.0, float("nan"), 2.0], dtype=F64))


def test_parabolic_minimum_is_exact_for_parabolas() -> None:
    lags = torch.tensor([-3, -1, 0, 2, 5, 9])
    x = lags.to(F64)
    chi2 = torch.stack([7.0 + 2.5 * (x - 0.3) ** 2, 1.0 + 0.5 * (x - 4.2) ** 2])
    index = torch.tensor([2, 4])
    vertex = parabolic_minimum(chi2, lags, index)
    torch.testing.assert_close(vertex.lag, torch.tensor([0.3, 4.2], dtype=F64))
    torch.testing.assert_close(vertex.chi2, torch.tensor([7.0, 1.0], dtype=F64))
    torch.testing.assert_close(vertex.curvature, torch.tensor([5.0, 1.0], dtype=F64))
    # A maximum or an end point is refused.
    with pytest.raises(ValueError, match="bracketed minimum"):
        parabolic_minimum(-chi2, lags, index)
    with pytest.raises(ValueError, match="interior"):
        parabolic_minimum(chi2, lags, torch.tensor([0, 4]))


# ----------------------------------------------------------------- validation


def test_inputs_fail_closed() -> None:
    flux, weight = _noisy(shift=0.0, snr=50.0, batch=1, seed=17)
    with pytest.raises(TypeError, match="float64"):
        _scan(flux.float(), weight)
    with pytest.raises(ValueError, match="strictly increasing"):
        profile_scan(
            flux,
            weight,
            _templates(),
            _observed_basis(),
            torch.tensor([1, 1]),
            du=DU,
            template_offset=OFFSET,
        )
    with pytest.raises(TypeError, match="int"):
        profile_scan(
            flux,
            weight,
            _templates(),
            _observed_basis(),
            torch.tensor([0.0, 1.0]),
            du=DU,
            template_offset=OFFSET,
        )
    bad = weight.clone()
    bad[0, 3] = -1.0
    with pytest.raises(ValueError, match="weight"):
        _scan(flux, bad)
    nan_flux = flux.clone()
    nan_flux[0, 3] = float("nan")
    with pytest.raises(ValueError, match="flux must be finite"):
        _scan(nan_flux, weight)
    with pytest.raises(ValueError, match="du"):
        _scan(flux, weight, du=0.0)
    with pytest.raises(ValueError, match="reference"):
        _scan(flux, weight, reference="mean")
    with pytest.raises(ValueError, match="reference must be"):
        _scan(flux, weight, reference=torch.zeros(2, 3, dtype=F64))
    with pytest.raises(ValueError, match="ridge"):
        _scan(flux, weight, ridge=-1.0)


def test_next_fast_len_is_minimal_and_five_smooth() -> None:
    def smooth(v: int) -> bool:
        for p in (2, 3, 5):
            while v % p == 0:
                v //= p
        return v == 1

    for n in range(1, 2000):
        got = redshift_scan._next_fast_len(n)
        assert got >= n and smooth(got)
        assert all(not smooth(v) for v in range(n, got))


def test_namespace_is_exposed() -> None:
    assert torchsky.redshift_scan is redshift_scan
    assert set(redshift_scan.__all__) == {
        "NotPositiveDefiniteError",
        "ParabolicMinimum",
        "ScanResult",
        "direct_chi2",
        "local_minima",
        "parabolic_minimum",
        "profile_scan",
    }
