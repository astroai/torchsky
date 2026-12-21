"""Blend-aware association (``associate(blends="pairs")``): solver, likelihood, fits."""

from __future__ import annotations

import itertools
import math

import pytest
import torch

from torchsky.catalogs import Astrometry, Catalog, associate, match_within
from torchsky.catalogs._blends import (
    _BlendGraph,
    blend_log_density,
    dimer_graph,
    edge_geometry,
)
from torchsky.catalogs._zones import unit_vectors
from torchsky.sphere import MOC

D = torch.float64
MAS = math.radians(1.0 / 3.6e6)


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _offset(lon, lat, de_mas, dn_mas):
    v = unit_vectors(lon, lat)
    lam, phi = torch.deg2rad(lon), torch.deg2rad(lat)
    e = torch.stack((-torch.sin(lam), torch.cos(lam), torch.zeros_like(lam)), -1)
    n = torch.stack(
        (
            -torch.sin(phi) * torch.cos(lam),
            -torch.sin(phi) * torch.sin(lam),
            torch.cos(phi),
        ),
        -1,
    )
    w = v + MAS * (de_mas[:, None] * e + dn_mas[:, None] * n)
    w = w / w.norm(dim=-1, keepdim=True)
    return torch.rad2deg(torch.atan2(w[:, 1], w[:, 0])) % 360.0, torch.rad2deg(
        torch.asin(w[:, 2].clamp(-1, 1))
    )


# ------------------------------------------------------------------- solver


def _graph(hyps, n_owner):
    """``_BlendGraph`` from ``[(owner, (members...), log_w)]``."""
    edges: dict = {}
    e1, e2, own = [], [], []
    for o, mem, _ in hyps:
        ids = [edges.setdefault((o, m), len(edges)) for m in mem]
        e1.append(ids[0])
        e2.append(ids[1] if len(ids) > 1 else -1)
        own.append(o)
    keys = list(edges)
    prims = sorted({m for _, m in keys})
    graph = _BlendGraph(
        torch.tensor(own),
        torch.tensor(e1),
        torch.tensor(e2),
        torch.tensor([o for o, _ in keys]),
        torch.tensor([prims.index(m) for _, m in keys]),
        n_owner,
        len(prims),
    )
    return graph, torch.tensor([h[2] for h in hyps], dtype=D)


def _brute(hyps, n_owner):
    """Exact hypothesis marginals and log Z: every owner picks background or
    one hypothesis, and no primary is used twice."""
    options = [
        [None] + [h for h, (o, _, _) in enumerate(hyps) if o == j]
        for j in range(n_owner)
    ]
    z = 0.0
    marg = [0.0] * len(hyps)
    for combo in itertools.product(*options):
        used = [m for h in combo if h is not None for m in hyps[h][1]]
        if len(used) != len(set(used)):
            continue
        w = math.exp(sum(hyps[h][2] for h in combo if h is not None))
        z += w
        for h in combo:
            if h is not None:
                marg[h] += w
    return torch.tensor(marg, dtype=D) / z, math.log(z)


def _tree_hyps(g, n_owner: int, scale: float):
    """The owner-primary graph is a forest: each owner reuses at most one
    earlier primary."""
    hyps, n_prim = [], 0
    for j in range(n_owner):
        cands = []
        if n_prim and float(torch.rand(1, generator=g)) < 0.7:
            cands.append(int(torch.randint(0, n_prim, (1,), generator=g)))
        for _ in range(int(torch.randint(1, 3, (1,), generator=g))):
            cands.append(n_prim)
            n_prim += 1
        for m in cands:
            hyps.append((j, (m,), float(torch.randn(1, generator=g, dtype=D) * scale)))
        for a, b in itertools.combinations(sorted(cands), 2):
            hyps.append(
                (j, (a, b), float(torch.randn(1, generator=g, dtype=D) * scale))
            )
    return hyps


def _loopy_hyps(g, n_owner: int, n_prim: int):
    hyps = []
    for j in range(n_owner):
        k = int(torch.randint(1, 4, (1,), generator=g))
        cands = torch.randperm(n_prim, generator=g)[:k].tolist()
        for m in cands:
            hyps.append((j, (m,), float(torch.randn(1, generator=g, dtype=D) * 2)))
        for a, b in itertools.combinations(sorted(cands), 2):
            if float(torch.rand(1, generator=g)) < 0.6:
                hyps.append(
                    (j, (a, b), float(torch.randn(1, generator=g, dtype=D) * 2))
                )
    return hyps


def test_blend_marginals_exact_on_trees_and_bounded_on_loops() -> None:
    g = _gen(51)
    for trial in range(120):
        n_owner = 1 + trial % 4
        # Large weights drive owner probabilities to 1 (the direct-sum path).
        hyps = _tree_hyps(g, n_owner, 12.0 if trial % 3 == 0 else 2.0)
        graph, lw = _graph(hyps, n_owner)
        x = graph.messages(lw, None)
        p_h, p_bg, p_e, p_free = graph.marginals(x, lw)
        ref, log_z = _brute(hyps, n_owner)
        assert float((p_h - ref).abs().max()) < 1e-10
        assert float(graph.log_partition(x, lw)) == pytest.approx(log_z, rel=1e-10)
        # Owners and primaries are normalised.
        owners = p_bg.index_add(0, graph.hyp_owner, p_h)
        torch.testing.assert_close(owners, torch.ones_like(owners))
        prim = p_free.index_add(0, graph.edge_primary, p_e)
        torch.testing.assert_close(prim, torch.ones_like(prim))
    worst = 0.0
    for _ in range(80):
        hyps = _loopy_hyps(g, 3, 5)
        graph, lw = _graph(hyps, 3)
        x = graph.messages(lw, None)
        p_h = graph.marginals(x, lw)[0]
        worst = max(worst, float((p_h - _brute(hyps, 3)[0]).abs().max()))
    # Dense loopy graphs are the Bethe approximation's hard case.
    assert worst < 0.15


def test_blend_gradient_matches_finite_differences() -> None:
    g = _gen(52)
    hyps = _loopy_hyps(g, 3, 5)
    graph, lw0 = _graph(hyps, 3)

    def f(lw):
        x = graph.messages(lw, None)
        p_h, p_bg, _, _ = graph.marginals(x, lw)
        return torch.cat((p_h, p_bg))

    lw = lw0.clone().requires_grad_(True)
    assert torch.autograd.gradcheck(f, (lw,), eps=1e-6, atol=1e-6, rtol=1e-4)


def test_prior_graph_is_the_monomer_dimer_partition_function() -> None:
    # A path and a triangle with a tail: dimers on primary pairs.
    for edges in ([(0, 1), (1, 2), (2, 3)], [(0, 1), (1, 2), (0, 2), (2, 3)]):
        g = _gen(53)
        lw = torch.randn(len(edges), generator=g, dtype=D)
        pairs = torch.tensor(edges)
        graph = dimer_graph(pairs[:, 0], pairs[:, 1])
        assert graph.dimer
        lwt = lw
        x = graph.messages(lwt, None)
        # The closed-form dimer sweep equals the general one.
        general, _ = _graph(
            [(d, e, float(lw[d])) for d, e in enumerate(edges)], len(edges)
        )
        assert not general.dimer
        xg = general.messages(lw, None)
        assert float(general.log_partition(xg, lw)) == pytest.approx(
            float(graph.log_partition(x, lwt)), rel=1e-9
        )
        exact = math.log(
            sum(
                math.exp(sum(float(lw[d]) for d in m))
                for r in range(len(edges) + 1)
                for m in itertools.combinations(range(len(edges)), r)
                if len({v for d in m for v in edges[d]}) == 2 * len(m)
            )
        )
        bethe = float(graph.log_partition(x, lwt))
        if len(edges) == 3:  # a path is a tree: exact
            assert bethe == pytest.approx(exact, rel=1e-10)
        else:
            assert abs(bethe - exact) < 0.05


# --------------------------------------------------------------- likelihood


def test_blend_density_matches_numerical_integration() -> None:
    g = _gen(54)
    p = 40
    ua = torch.randn(p, 2, generator=g, dtype=D) * 1500.0
    ub = torch.randn(p, 2, generator=g, dtype=D) * 1500.0
    a = 100.0 + 400.0 * torch.rand(p, generator=g, dtype=D)
    s = Astrometry.from_ellipse(
        a, 0.6 * a, 180.0 * torch.rand(p, generator=g, dtype=D)
    ).cov[:, :2, :2]
    zero = torch.zeros(p, 2, 2, dtype=D)
    nodes = torch.linspace(0.0, 1.0, 20001, dtype=D)

    def gauss(r, cov):
        inv = torch.linalg.inv(cov)
        q = (r[..., None, :] @ inv @ r[..., :, None])[..., 0, 0]
        return torch.exp(-0.5 * q) / (2 * math.pi * torch.sqrt(torch.linalg.det(cov)))

    # Uniform flux fraction, exact primaries: closed form against quadrature.
    log_b, d2, mean = blend_log_density(
        ua, ub, zero, zero, s, torch.full((p,), math.nan, dtype=D)
    )
    f = nodes[None, :, None]
    r = ub[:, None, :] + f * (ua - ub)[:, None, :]
    dens = gauss(r, s[:, None].expand(-1, nodes.numel(), -1, -1))
    integral = torch.trapezoid(dens, nodes, dim=1)
    torch.testing.assert_close(log_b, torch.log(integral), rtol=1e-6, atol=1e-6)
    post_mean = torch.trapezoid(dens * nodes, nodes, dim=1) / integral
    torch.testing.assert_close(mean, post_mean, rtol=1e-5, atol=1e-6)
    q = (r[..., None, :] @ torch.linalg.inv(s)[:, None] @ r[..., :, None])[..., 0, 0]
    torch.testing.assert_close(d2, q.amin(1), rtol=1e-6, atol=1e-6)
    # Given fraction: one Gaussian with the primaries' errors at that fraction.
    ca = Astrometry.from_errors(
        torch.full((p,), 30.0, dtype=D), torch.full((p,), 20.0, dtype=D)
    ).cov[:, :2, :2]
    frac = torch.rand(p, generator=g, dtype=D)
    log_f, d2_f, frac_out = blend_log_density(ua, ub, ca, 2 * ca, s, frac)
    fr = frac[:, None, None]
    cov = s + fr**2 * ca + (1 - fr) ** 2 * (2 * ca)
    centre = ub + frac[:, None] * (ua - ub)
    torch.testing.assert_close(log_f, torch.log(gauss(centre, cov)))
    torch.testing.assert_close(frac_out, frac)
    # Coincident primaries: the blend is a single Gaussian.
    log_c, _, mean_c = blend_log_density(
        ua, ua, zero, zero, s, torch.full((p,), math.nan, dtype=D)
    )
    torch.testing.assert_close(log_c, torch.log(gauss(ua, s)))
    torch.testing.assert_close(mean_c, torch.full((p,), 0.5, dtype=D))


def test_edge_geometry_is_the_log_map_at_the_secondary() -> None:
    # Near the pole the local bases of nearby points differ by large rotations.
    g = _gen(55)
    n = 50
    rlon = torch.rand(n, generator=g, dtype=D) * 360
    rlat = 90 - torch.rand(n, generator=g, dtype=D) * 0.01
    de = torch.randn(n, generator=g, dtype=D) * 3000.0
    dn = torch.randn(n, generator=g, dtype=D) * 3000.0
    # Exact exponential map at the secondary (unit vectors: no lon/lat round
    # trip, which loses precision at the pole).
    v = unit_vectors(rlon, rlat)
    lam, phi = torch.deg2rad(rlon), torch.deg2rad(rlat)
    east = torch.stack((-torch.sin(lam), torch.cos(lam), torch.zeros_like(lam)), -1)
    north = torch.stack(
        (
            -torch.sin(phi) * torch.cos(lam),
            -torch.sin(phi) * torch.sin(lam),
            torch.cos(phi),
        ),
        -1,
    )
    theta = MAS * torch.hypot(de, dn)[:, None]
    w = v * torch.cos(theta) + (de[:, None] * east + dn[:, None] * north) * (
        MAS * torch.sin(theta) / theta
    )
    lcov = torch.tensor([[25.0, 5.0], [5.0, 16.0]], dtype=D).expand(n, 2, 2)
    u, c = edge_geometry(w, v, lcov)
    torch.testing.assert_close(u, torch.stack((de, dn), -1), rtol=0, atol=1e-6)
    # The primary basis is rotated against the secondary's; transport keeps the
    # eigenvalues and turns the ellipse by the angle between the bases.
    torch.testing.assert_close(
        torch.linalg.eigvalsh(c), torch.linalg.eigvalsh(lcov), rtol=1e-12, atol=1e-9
    )


# ------------------------------------------------------------- associate


def _blend_scene(
    seed: int,
    n_left: int,
    *,
    density: float = 0.1,
    frac_det: float = 0.3,
    frac_blend: float = 0.3,
    blend_radius: float = 4.0,
    true_scale: float = 2.0,
):
    """Deep precise primaries (3 mas). A shallow secondary detects a fraction
    of them alone and, with probability ``frac_blend``, a detected primary
    together with a random neighbour within ``blend_radius``: one detection at
    the flux-weighted centroid. 5 % background; published errors (100-250
    mas) are ``true_scale`` too small. Returns the catalogues, the true
    members per secondary row (``[M, 2]``, ascending, ``-1`` padded), the
    footprint and the primaries' fluxes."""
    g = _gen(seed)
    side = math.sqrt(n_left / density) / 3600.0
    lon = 150 + torch.rand(n_left, generator=g, dtype=D) * side
    lat = 2 + torch.rand(n_left, generator=g, dtype=D) * side
    a = 0.35 * math.log(10)
    u = torch.rand(n_left, generator=g, dtype=D)
    mag = torch.log(math.exp(a * 12) + u * (math.exp(a * 18) - math.exp(a * 12))) / a
    flux = 10 ** (-0.4 * mag)
    n_det = int(frac_det * n_left)
    seeds = torch.randperm(n_left, generator=g)[:n_det]
    want_pair = torch.rand(n_det, generator=g) < frac_blend
    nb = match_within(lon, lat, lon, lat, blend_radius)
    li, rj = nb.left_index, nb.right_index
    li, rj = li[li != rj], rj[li != rj]
    start = torch.searchsorted(li, torch.arange(n_left))
    count = torch.bincount(li, minlength=n_left)
    used = torch.zeros(n_left, dtype=torch.bool)
    used[seeds] = True
    members = []
    for s, wp in zip(seeds.tolist(), want_pair.tolist()):
        partner = -1
        if wp and count[s] > 0:
            cand = int(
                rj[start[s] + int(torch.randint(0, int(count[s]), (1,), generator=g))]
            )
            if not used[cand]:
                partner = cand
                used[cand] = True
        members.append((s, partner))
    m = torch.tensor(members, dtype=torch.int64)
    xa = unit_vectors(lon[m[:, 0]], lat[m[:, 0]])
    pb = m[:, 1].clamp(min=0)
    xb = unit_vectors(lon[pb], lat[pb])
    fa = flux[m[:, 0]]
    fb = torch.where(m[:, 1] >= 0, flux[pb], torch.zeros_like(fa))
    c = (fa / (fa + fb))[:, None] * xa + (fb / (fa + fb))[:, None] * xb
    c = c / c.norm(dim=-1, keepdim=True)
    n_bg = n_det // 20
    clon = torch.cat(
        (
            torch.rad2deg(torch.atan2(c[:, 1], c[:, 0])) % 360,
            150 + torch.rand(n_bg, generator=g, dtype=D) * side,
        )
    )
    clat = torch.cat(
        (
            torch.rad2deg(torch.asin(c[:, 2])),
            2 + torch.rand(n_bg, generator=g, dtype=D) * side,
        )
    )
    truth = torch.cat((m, torch.full((n_bg, 2), -1, dtype=torch.int64)))
    perr = 100.0 + 150.0 * torch.rand(len(clon), generator=g, dtype=D)
    z = torch.randn(len(clon), 2, generator=g, dtype=D) * (true_scale * perr)[:, None]
    rlon, rlat = _offset(clon, clat, z[:, 0], z[:, 1])
    swap = (truth[:, 1] >= 0) & (truth[:, 1] < truth[:, 0])
    truth = torch.where(swap[:, None], truth.flip(-1), truth)
    lerr = torch.full((n_left,), 3.0, dtype=D)
    left = Catalog(
        lon=lon, lat=lat, epoch=2016.0, astrometry=Astrometry.from_errors(lerr, lerr)
    )
    right = Catalog(
        lon=rlon, lat=rlat, epoch=2016.0, astrometry=Astrometry.from_errors(perr, perr)
    )
    box = MOC.from_polygon(
        [150, 150 + side, 150 + side, 150], [2, 2, 2 + side, 2 + side], max_order=18
    )
    return left, right, truth, box, flux


def _state(res, n_right: int) -> torch.Tensor:
    if res.blend is not None:
        return res.blend.map_members
    st = torch.full((n_right, 2), -1, dtype=torch.int64)
    st[res.right_index[res.match], 0] = res.left_index[res.match]
    return st


def _membership(
    res, truth: torch.Tensor, n_left: int, thr: float
) -> tuple[float, float]:
    owner = torch.full((n_left,), -1, dtype=torch.int64)
    rows = torch.arange(truth.shape[0])
    for c in (0, 1):
        ok = truth[:, c] >= 0
        owner[truth[ok, c]] = rows[ok]
    correct = owner[res.left_index] == res.right_index
    claim = res.posterior >= thr
    hits = float((claim & correct).sum())
    return hits / int((owner >= 0).sum()), hits / max(int(claim.sum()), 1)


COMMON = dict(gate_pvalue=1e-4, max_radius_arcsec=15.0, completeness="em")


def test_blends_are_opt_in() -> None:
    left, right, _, box, _ = _blend_scene(56, 400)
    res = associate(left, right, right_footprint=box, **COMMON)
    assert res.blend is None
    for bad in (
        dict(blends="pairs"),  # no blend radius
        dict(blends="pairs", blend_radius_arcsec=4.0, exclusive=False),
        dict(blends="triples", blend_radius_arcsec=4.0),
        dict(
            blends="pairs",
            blend_radius_arcsec=4.0,
            blend_flux=-torch.ones(len(left), dtype=D),
        ),
        dict(
            blends="pairs", blend_radius_arcsec=4.0, blend_flux=torch.ones(3, dtype=D)
        ),
    ):
        with pytest.raises(ValueError):
            associate(left, right, right_footprint=box, **COMMON, **bad)


@pytest.mark.parametrize("completeness", ["em", 0.25])
def test_without_pair_sources_blends_equal_the_exclusive_model(completeness) -> None:
    left, right, _, box, _ = _blend_scene(57, 1500, frac_blend=0.0)
    kw = dict(COMMON, completeness=completeness, right_footprint=box, assign="none")
    ref = associate(left, right, **kw)
    # A blend radius below the primaries' spacing: no pair sources at all.
    res = associate(left, right, **kw, blends="pairs", blend_radius_arcsec=1e-6)
    assert res.blend is not None and res.blend.n_pair_sources == 0
    assert torch.equal(res.left_index, ref.left_index)
    assert torch.equal(res.right_index, ref.right_index)
    torch.testing.assert_close(res.posterior, ref.posterior, rtol=0, atol=1e-9)
    torch.testing.assert_close(res.p_none, ref.p_none, rtol=0, atol=1e-9)
    torch.testing.assert_close(res.log_lr, ref.log_lr)
    torch.testing.assert_close(res.d2, ref.d2)
    assert res.completeness == pytest.approx(ref.completeness, abs=1e-7)
    single = res.blend.p_single
    torch.testing.assert_close(single, res.posterior)  # every edge is a single
    p_bg = res.blend.p_background
    taken = torch.zeros(len(right), dtype=D).index_add(
        0, res.right_index, res.posterior
    )
    torch.testing.assert_close(p_bg + taken, torch.ones(len(right), dtype=D))


def test_no_injected_blends_fit_no_blends() -> None:
    left, right, _, box, _ = _blend_scene(58, 2000, frac_blend=0.0)
    kw = dict(COMMON, right_footprint=box, assign="none", calibrate="scale_floor")
    ref = associate(left, right, **kw)
    res = associate(left, right, **kw, blends="pairs", blend_radius_arcsec=4.0)
    assert res.blend is not None and res.blend.n_pair_sources > 1000
    assert res.blend.blend_rate < 1e-3
    assert float(res.blend.posterior.sum()) < 1.0
    assert abs(res.completeness - ref.completeness) < 0.01
    assert abs(res.right_scale - ref.right_scale) < 0.03


def test_blend_model_recovers_blends_and_the_error_scale() -> None:
    left, right, truth, box, flux = _blend_scene(59, 2500)
    n_left, n_right = len(left), len(right)
    kw = dict(COMMON, right_footprint=box, calibrate="scale_floor")
    excl = associate(left, right, **kw)
    blend = associate(left, right, **kw, blends="pairs", blend_radius_arcsec=4.0)
    known = associate(
        left, right, **kw, blends="pairs", blend_radius_arcsec=4.0, blend_flux=flux
    )
    is_blend = truth[:, 1] >= 0
    for res in (blend, known):
        assert res.blend is not None
        # The blended positions no longer inflate the error scale (true 2).
        assert abs(res.right_scale - 2.0) < abs(excl.right_scale - 2.0)
        assert abs(res.right_scale - 2.0) < 0.1
        # Blends are counted about right, and the secondary states improve.
        n_blends = int(is_blend.sum())
        assert abs(float(res.blend.posterior.sum()) - n_blends) < 0.25 * n_blends
        acc = (_state(res, n_right) == truth).all(-1).double()
        acc_excl = (_state(excl, n_right) == truth).all(-1).double()
        assert float(acc.mean()) > float(acc_excl.mean()) + 0.02
        assert float(acc[is_blend].mean()) > 0.15
        # More true members are confident, at the same purity.
        comp, pur = _membership(res, truth, n_left, 0.9)
        comp_x, pur_x = _membership(excl, truth, n_left, 0.9)
        assert comp > comp_x and pur > pur_x - 0.01
        # Every left row's probabilities sum to one; members are ordered.
        rows = res.p_none.index_add(0, res.left_index, res.posterior)
        torch.testing.assert_close(rows, torch.ones(n_left, dtype=D))
        mem = res.blend.members
        assert bool((mem[:, 0] < mem[:, 1]).all())
        # The selection uses each left row once.
        sel = res.left_index[res.match]
        assert sel.unique().numel() == sel.numel()
    # Known fluxes fix the centroid: fewer, sharper pair hypotheses.
    assert known.blend.right_index.numel() < blend.blend.right_index.numel()
    assert float(
        ((known.blend.flux_fraction >= 0) & (known.blend.flux_fraction <= 1)).all()
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_blends_run_on_device(device: str) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    # MPS has no float64; associate as a whole does not run there.
    left, right, truth, box, _ = _blend_scene(60, 600)
    kw = dict(COMMON, right_footprint=box, blends="pairs", blend_radius_arcsec=4.0)
    ref = associate(left, right, **kw)
    res = associate(left.to(device), right.to(device), **kw)
    assert res.posterior.device.type == device
    assert res.blend is not None and res.blend.map_members.device.type == device
    torch.testing.assert_close(res.posterior.cpu(), ref.posterior, rtol=1e-6, atol=1e-8)


# ------------------------------------------------------------ pair epochs


def _moving_scene(
    seed: int,
    n_left: int,
    *,
    density: float = 0.05,
    frac_det: float = 0.5,
    frac_blend: float = 0.4,
    blend_radius: float = 4.0,
    fast_frac: float = 0.2,
):
    """Gaia-like primaries at J2017.5 with proper motions (``fast_frac`` of them
    at 300 mas/yr, the rest ~30 mas/yr) and 0.1 mas errors. A CatWISE-like
    secondary observes each detection at its own epoch in 2012-2019: a
    primary alone or, with probability ``frac_blend``, blended with a
    neighbour within the blend radius at that epoch and at the median epoch,
    at the flux-weighted centroid; 5 % background; errors 100-200 mas.
    Returns the catalogues, the true members per secondary (``[M, 2]``,
    ascending, ``-1`` padded) and the footprint."""
    from torchsky.catalogs import propagate_astrometry
    from torchsky.catalogs._zones import separation_arcsec

    g = _gen(seed)
    side = math.sqrt(n_left / density) / 3600.0
    lon = 150 + torch.rand(n_left, generator=g, dtype=D) * side
    lat = 2 + torch.rand(n_left, generator=g, dtype=D) * side
    pm = 30.0 * torch.randn(n_left, 2, generator=g, dtype=D)
    fast = torch.rand(n_left, generator=g, dtype=D) < fast_frac
    ang = 2 * math.pi * torch.rand(n_left, generator=g, dtype=D)
    pm[fast] = 300.0 * torch.stack((torch.cos(ang), torch.sin(ang)), -1)[fast]
    cov = torch.full((n_left, 6, 6), math.nan, dtype=D)
    cov[:, :4, :4] = 0.01 * torch.eye(4, dtype=D)
    left = Catalog(
        lon=lon,
        lat=lat,
        epoch=2017.5,
        pm_lon_coslat_mas_yr=pm[:, 0],
        pm_lat_mas_yr=pm[:, 1],
        astrometry=Astrometry(cov),
    )
    a = 0.35 * math.log(10)
    u = torch.rand(n_left, generator=g, dtype=D)
    mag = torch.log(math.exp(a * 12) + u * (math.exp(a * 18) - math.exp(a * 12))) / a
    flux = 10 ** (-0.4 * mag)
    n_det = int(frac_det * n_left)
    n_bg = n_det // 20
    seeds = torch.randperm(n_left, generator=g)[:n_det]
    want_pair = torch.rand(n_det, generator=g) < frac_blend
    t = 2012.0 + 7.0 * torch.rand(n_det + n_bg, generator=g, dtype=D)
    t_med = torch.median(t)
    state = left.to_state()
    at_med, _ = propagate_astrometry(state, left.astrometry, t_med)
    nb = match_within(at_med.lon, at_med.lat, at_med.lon, at_med.lat, blend_radius)
    li, rj = nb.left_index, nb.right_index
    li, rj = li[li != rj], rj[li != rj]
    used = torch.zeros(n_left, dtype=torch.bool)
    used[seeds] = True
    members, centres = [], []
    for k, (s, wp) in enumerate(zip(seeds.tolist(), want_pair.tolist())):
        cand = rj[li == s]
        cand = cand[~used[cand]] if wp else cand[:0]
        rows = torch.cat((torch.tensor([s]), cand))
        sub = left.take(rows)
        at_t, _ = propagate_astrometry(sub.to_state(), sub.astrometry, t[k])
        x = unit_vectors(at_t.lon, at_t.lat)
        near = separation_arcsec(x[:1].expand_as(x), x) <= blend_radius
        near[0] = False
        partner = -1
        if bool(near.any()):
            pick = torch.nonzero(near, as_tuple=True)[0]
            p = int(pick[torch.randint(0, int(pick.numel()), (1,), generator=g)])
            partner = int(rows[p])
            used[partner] = True
            fa, fb = flux[s], flux[partner]
            c = (fa * x[0] + fb * x[p]) / (fa + fb)
        else:
            c = x[0]
        members.append(sorted((s, partner)) if partner >= 0 else (s, -1))
        centres.append(c / c.norm())
    c = torch.stack(centres)
    clon = torch.cat(
        (
            torch.rad2deg(torch.atan2(c[:, 1], c[:, 0])) % 360,
            150 + torch.rand(n_bg, generator=g, dtype=D) * side,
        )
    )
    clat = torch.cat(
        (
            torch.rad2deg(torch.asin(c[:, 2])),
            2 + torch.rand(n_bg, generator=g, dtype=D) * side,
        )
    )
    truth = torch.cat(
        (
            torch.tensor(members, dtype=torch.int64),
            torch.full((n_bg, 2), -1, dtype=torch.int64),
        )
    )
    perr = 100.0 + 100.0 * torch.rand(len(clon), generator=g, dtype=D)
    z = torch.randn(len(clon), 2, generator=g, dtype=D) * perr[:, None]
    rlon, rlat = _offset(clon, clat, z[:, 0], z[:, 1])
    right = Catalog(
        lon=rlon, lat=rlat, epoch=t, astrometry=Astrometry.from_errors(perr, perr)
    )
    pad = 10.0 / 3600.0
    box = MOC.from_polygon(
        [150 - pad, 150 + side + pad, 150 + side + pad, 150 - pad],
        [2 - pad, 2 - pad, 2 + side + pad, 2 + side + pad],
        max_order=18,
    )
    return left, right, truth, box


def _expected_hypotheses(left, right, box, *, radius: float, pvalue: float, cap: float):
    """Brute force over every (left, right) pair and every (right, left pair)
    triple, each evaluated at the right row's epoch: the single edges, the
    blend triples ``(j, a, b)``, the pair sources and the window each needs at
    the median epoch beyond the error gates (to show the drift is needed)."""
    from torchsky.catalogs import propagate_astrometry
    from torchsky.catalogs._zones import separation_arcsec
    from torchsky.catalogs.association import (
        _gather_state,
        _lambda_max,
        gate_k2,
        mahalanobis2,
        pair_frame,
    )

    k2 = gate_k2(pvalue)
    t = torch.as_tensor(right.epoch, dtype=D)
    t_med = torch.median(t)
    state, ast = left.to_state(), left.astrometry
    at_med, cov_med = propagate_astrometry(state, ast, t_med)
    lam = _lambda_max(cov_med)
    for t_end in (t.min(), t.max()):
        lam = torch.maximum(
            lam, _lambda_max(propagate_astrometry(state, ast, t_end)[1])
        )
    rcov = right.astrometry.position_cov()
    rl = (math.sqrt(k2) * torch.sqrt(lam) / 1000.0).clamp(max=cap)
    rr = (math.sqrt(k2) * torch.sqrt(_lambda_max(rcov)) / 1000.0).clamp(max=cap)
    in_l = box.contains(at_med.lon, at_med.lat)
    in_r = box.contains(right.lon, right.lat)
    x_med = unit_vectors(at_med.lon, at_med.lat)
    rx = unit_vectors(right.lon, right.lat)
    n_l, n_r = len(left), len(right)

    def at(rows, cols):
        moved, cov = propagate_astrometry(
            _gather_state(state, rows), ast.take(rows), t[cols]
        )
        return unit_vectors(moved.lon, moved.lat), cov

    ii = torch.arange(n_l).repeat_interleave(n_r)
    jj = torch.arange(n_r).repeat(n_l)
    xl, cl = at(ii, jj)
    delta, tl, tr, psi = pair_frame(xl, rx[jj])
    d2, _ = mahalanobis2(delta, tl @ cl @ tl.mT + tr @ rcov[jj] @ tr.mT)
    ok = (d2 <= k2) & (psi * 206264.80624709636 <= cap) & in_r[jj]
    singles = set(zip(ii[ok].tolist(), jj[ok].tolist()))
    sep_med = separation_arcsec(x_med[ii], rx[jj])
    single_beyond = bool((ok & (sep_med > rl[ii] + rr[jj])).any())

    a, b = torch.triu_indices(n_l, n_l, 1)
    keep = in_l[a] & in_l[b] & (separation_arcsec(x_med[a], x_med[b]) <= radius)
    a, b = a[keep], b[keep]
    cols = torch.nonzero(in_r, as_tuple=True)[0]
    A = a.repeat_interleave(cols.numel())
    B = b.repeat_interleave(cols.numel())
    J = cols.repeat(a.numel())
    xa, ca = at(A, J)
    xb, cb = at(B, J)
    ua, ca = edge_geometry(xa, rx[J], ca)
    ub, cb = edge_geometry(xb, rx[J], cb)
    frac = torch.full(J.shape, math.nan, dtype=D)
    _, q, _ = blend_log_density(ua, ub, ca, cb, rcov[J], frac)
    ok = (q <= k2) & (separation_arcsec(xa, xb) <= radius)
    triples = set(zip(J[ok].tolist(), A[ok].tolist(), B[ok].tolist()))
    mid = x_med[A] + x_med[B]
    mid = mid / mid.norm(dim=-1, keepdim=True)
    h = 0.5 * separation_arcsec(x_med[A], x_med[B])
    window = h + torch.maximum(rl[A], rl[B]) + rr[J]
    triple_beyond = bool((ok & (separation_arcsec(mid, rx[J]) > window)).any())
    return singles, triples, int(a.numel()), single_beyond, triple_beyond


def test_pair_epoch_blends_are_sound_against_brute_force() -> None:
    left, right, truth, box = _moving_scene(70, 220, frac_blend=0.6, fast_frac=0.4)
    res = associate(
        left,
        right,
        epoch="right",
        gate_pvalue=1e-3,
        max_radius_arcsec=15.0,
        completeness=0.5,
        right_footprint=box,
        blends="pairs",
        blend_radius_arcsec=4.0,
        assign="none",
    )
    singles, triples, n_dimers, single_beyond, triple_beyond = _expected_hypotheses(
        left, right, box, radius=4.0, pvalue=1e-3, cap=15.0
    )
    assert res.blend is not None
    got = set(
        zip(
            res.blend.right_index.tolist(),
            res.blend.members[:, 0].tolist(),
            res.blend.members[:, 1].tolist(),
        )
    )
    assert got == triples and len(triples) > 20
    edges = set(zip(res.left_index.tolist(), res.right_index.tolist()))
    members = {(a, j) for j, a, _ in triples} | {(b, j) for j, _, b in triples}
    assert edges == singles | members
    assert res.blend.n_pair_sources == n_dimers
    # The scene needs the drift: some hypotheses lie outside the error windows
    # at the median epoch.
    assert single_beyond and triple_beyond
    rows = res.p_none.index_add(0, res.left_index, res.posterior)
    torch.testing.assert_close(rows, torch.ones(len(left), dtype=D))


def test_pair_epochs_reduce_to_the_scalar_model() -> None:
    from torchsky.catalogs import MotionPrior

    left, right, _, box, _ = _blend_scene(62, 800)
    still = MotionPrior.constant((0.0, 0.0), torch.zeros(2, 2, dtype=D))
    kw = dict(
        COMMON,
        right_footprint=box,
        blends="pairs",
        blend_radius_arcsec=4.0,
        motion_prior=still,
        assign="none",
    )
    ref = associate(left, right, **kw)
    jitter = 2016.0 + 1e-9 * (torch.arange(len(right), dtype=D) % 3 - 1)
    shifted = Catalog(
        lon=right.lon, lat=right.lat, epoch=jitter, astrometry=right.astrometry
    )
    res = associate(left, shifted, **kw)
    assert ref.blend is not None and res.blend is not None
    assert torch.equal(res.left_index, ref.left_index)
    assert torch.equal(res.right_index, ref.right_index)
    assert torch.equal(res.blend.members, ref.blend.members)
    assert torch.equal(res.blend.right_index, ref.blend.right_index)
    assert res.blend.n_pair_sources == ref.blend.n_pair_sources
    torch.testing.assert_close(res.posterior, ref.posterior, rtol=0, atol=1e-9)
    torch.testing.assert_close(
        res.blend.posterior, ref.blend.posterior, rtol=0, atol=1e-9
    )
    assert res.blend.blend_rate == pytest.approx(ref.blend.blend_rate, rel=1e-6)
    assert res.completeness == pytest.approx(ref.completeness, abs=1e-8)


def test_pair_epoch_blends_recover_moving_blends() -> None:
    left, right, truth, box = _moving_scene(71, 2000)
    n_right = len(right)
    kw = dict(COMMON, right_footprint=box, blend_radius_arcsec=4.0)
    blend = associate(left, right, epoch="right", blends="pairs", **kw)
    excl = associate(left, right, epoch="right", **kw)
    still = associate(left, right, epoch=None, blends="pairs", **kw)
    is_blend = truth[:, 1] >= 0
    n_blends = int(is_blend.sum())
    assert blend.blend is not None
    assert abs(float(blend.blend.posterior.sum()) - n_blends) < 0.25 * n_blends
    acc = (_state(blend, n_right) == truth).all(-1).double()
    acc_excl = (_state(excl, n_right) == truth).all(-1).double()
    acc_still = (_state(still, n_right) == truth).all(-1).double()
    assert float(acc.mean()) > float(acc_excl.mean()) + 0.05
    assert float(acc.mean()) > float(acc_still.mean()) + 0.05
    assert float(acc[is_blend].mean()) > 0.5
    # A zero blend rate is the exclusive model, with pair epochs too.
    zero = associate(left, right, epoch="right", blends="pairs", blend_rate=0.0, **kw)
    assert zero.blend is not None and zero.blend.posterior.numel() == 0
    assert torch.equal(zero.left_index, excl.left_index)
    assert torch.equal(zero.right_index, excl.right_index)
    torch.testing.assert_close(zero.posterior, excl.posterior, rtol=0, atol=1e-9)


def test_fixed_blend_rate_is_held_and_zero_is_the_exclusive_model() -> None:
    left, right, _, box, _ = _blend_scene(63, 1000)
    kw = dict(COMMON, right_footprint=box, assign="none")
    pairs = dict(blends="pairs", blend_radius_arcsec=4.0)
    ref = associate(left, right, **kw)
    zero = associate(left, right, **kw, **pairs, blend_rate=0.0)
    assert zero.blend is not None and zero.blend.blend_rate == 0.0
    assert zero.blend.n_pair_sources > 0 and zero.blend.posterior.numel() == 0
    assert torch.equal(zero.left_index, ref.left_index)
    assert torch.equal(zero.right_index, ref.right_index)
    torch.testing.assert_close(zero.posterior, ref.posterior, rtol=0, atol=1e-9)
    torch.testing.assert_close(zero.p_none, ref.p_none, rtol=0, atol=1e-9)
    assert zero.completeness == pytest.approx(ref.completeness, abs=1e-7)
    # Held at the fitted value, the rest of the fit lands where it did.
    fitted = associate(left, right, **kw, **pairs)
    assert fitted.blend is not None
    eta = fitted.blend.blend_rate
    held = associate(left, right, **kw, **pairs, blend_rate=eta)
    assert held.blend is not None and held.blend.blend_rate == eta
    assert torch.equal(held.blend.members, fitted.blend.members)
    torch.testing.assert_close(
        held.blend.posterior, fitted.blend.posterior, rtol=0, atol=1e-4
    )
    mass = []
    for rate in (0.01, 0.1, 0.5):
        res = associate(left, right, **kw, **pairs, blend_rate=rate)
        assert res.blend is not None and res.blend.blend_rate == rate
        mass.append(float(res.blend.posterior.sum()))
    assert mass[0] < mass[1] < mass[2]


def test_blend_rate_is_validated() -> None:
    left, right, _, box, _ = _blend_scene(56, 300)
    kw = dict(COMMON, right_footprint=box)
    with pytest.raises(ValueError, match="needs blends"):
        associate(left, right, **kw, blend_rate=0.1)
    for bad in (-0.1, 1.0, math.nan, math.inf, True, "0.1"):
        with pytest.raises(ValueError, match="blend_rate"):
            associate(
                left, right, **kw, blends="pairs", blend_radius_arcsec=4.0,
                blend_rate=bad,
            )  # fmt: skip
