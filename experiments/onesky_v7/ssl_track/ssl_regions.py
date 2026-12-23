"""Sky-region splits of the self-supervised track for wide surveys.

With one coadd per band, holding out exposures is not possible; what is held out is sky.
HEALPix cells (NESTED, `nside`) are assigned to splits by a hash of the cell index, so a
cell's split never depends on which other cells a run happens to cover, and adding area
never reshuffles the existing splits.

A training window is usable only when every cell it can touch belongs to the training
split: the cells come from an inclusive disc query of radius equal to the window's
half-diagonal, which contains the whole square (on the gnomonic plane the angular distance
atan(rho) is below the plane distance rho). The inclusive query returns a superset of the
cells the disc overlaps, so the rule is exact and conservative; its oversampling keeps the
superset tight (`_fact`). Scored
pixels are selected per pixel by their own cell.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch

ARCSEC_PER_RAD = 180.0 * 3600.0 / math.pi


def tangent_to_radec(
    r_arcsec: np.ndarray, ra0_deg: float, dec0_deg: float
) -> tuple[np.ndarray, np.ndarray]:
    """Gnomonic plane offsets (N, 2) [arcsec] around (ra0, dec0) to (ra, dec) [deg]."""
    r = np.asarray(r_arcsec, dtype=np.float64).reshape(-1, 2)
    xi, eta = r[:, 0] / ARCSEC_PER_RAD, r[:, 1] / ARCSEC_PER_RAD
    ra_c, dec_c = math.radians(ra0_deg), math.radians(dec0_deg)
    rho = np.hypot(xi, eta)
    c = np.arctan(rho)
    sc, cc = np.sin(c), np.cos(c)
    sinc = np.where(rho > 1e-15, sc / np.where(rho > 1e-15, rho, 1.0), 1.0)
    dec = np.arcsin(
        np.clip(cc * math.sin(dec_c) + eta * sinc * math.cos(dec_c), -1.0, 1.0)
    )
    ra = ra_c + np.arctan2(
        xi * sinc, cc * math.cos(dec_c) - eta * sinc * math.sin(dec_c)
    )
    return np.degrees(ra) % 360.0, np.degrees(dec)


def radec_to_tangent(
    ra_deg: np.ndarray, dec_deg: np.ndarray, ra0_deg: float, dec0_deg: float
) -> np.ndarray:
    """(ra, dec) [deg] to gnomonic plane offsets (N, 2) [arcsec] around (ra0, dec0): the
    inverse of `tangent_to_radec`. Points 90 deg or more from the centre have no gnomonic
    image and come back NaN."""
    ra = np.radians(np.asarray(ra_deg, dtype=np.float64).ravel())
    dec = np.radians(np.asarray(dec_deg, dtype=np.float64).ravel())
    ra_c, dec_c = math.radians(ra0_deg), math.radians(dec0_deg)
    dra = ra - ra_c
    cosc = math.sin(dec_c) * np.sin(dec) + math.cos(dec_c) * np.cos(dec) * np.cos(dra)
    ok = cosc > 0
    den = np.where(ok, cosc, 1.0)
    xi = np.cos(dec) * np.sin(dra) / den
    eta = (
        math.cos(dec_c) * np.sin(dec) - math.sin(dec_c) * np.cos(dec) * np.cos(dra)
    ) / den
    out = np.stack([xi, eta], axis=-1) * ARCSEC_PER_RAD
    out[~ok] = np.nan
    return out


def _splitmix64(x: np.ndarray) -> np.ndarray:
    z = np.asarray(x, dtype=np.uint64) + np.uint64(0x9E3779B97F4A7C15)
    with np.errstate(over="ignore"):
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


@dataclass(frozen=True)
class SkySplit:
    """Assignment of HEALPix cells to named splits, on one region's tangent plane."""

    nside: int
    ra0_deg: float
    dec0_deg: float
    fractions: tuple[tuple[str, float], ...] = (
        ("train", 0.7),
        ("tune", 0.15),
        ("untouched", 0.15),
    )
    seed: int = 0

    def __post_init__(self) -> None:
        tot = sum(f for _, f in self.fractions)
        if abs(tot - 1.0) > 1e-9 or any(f < 0 for _, f in self.fractions):
            raise ValueError(f"split fractions must be >= 0 and sum to 1, got {tot}")
        if self.nside < 1 or self.nside & (self.nside - 1):
            raise ValueError("nside must be a power of two")

    @property
    def names(self) -> list[str]:
        return [n for n, _ in self.fractions]

    def split_index_of_cells(self, cells: np.ndarray) -> np.ndarray:
        """Index into `fractions` of each cell, from a 64-bit hash of (cell, nside, seed)."""
        c = np.asarray(cells, dtype=np.uint64)
        key = c ^ _splitmix64(
            np.uint64(self.nside) * np.uint64(1 << 20) + np.uint64(self.seed)
        )
        u = (_splitmix64(key) >> np.uint64(11)).astype(np.float64) / float(1 << 53)
        edges = np.cumsum([f for _, f in self.fractions])
        return np.minimum(np.searchsorted(edges, u, side="right"), len(edges) - 1)

    def cells_of_offsets(self, r_arcsec: np.ndarray) -> np.ndarray:
        from torchsky.sphere.healpix import ang2pix

        ra, dec = tangent_to_radec(r_arcsec, self.ra0_deg, self.dec0_deg)
        pix = ang2pix(
            self.nside,
            torch.as_tensor(ra, dtype=torch.float64),
            torch.as_tensor(dec, dtype=torch.float64),
            nest=True,
            lonlat=True,
        )
        return pix.cpu().numpy().astype(np.int64)

    def window_cells(self, centre: np.ndarray, half_arcsec: float) -> np.ndarray:
        """Every cell the sky square of half-side `half_arcsec` at `centre` can touch."""
        from torchsky.sphere.healpix import query_disc

        ra, dec = tangent_to_radec(
            np.asarray(centre)[None, :], self.ra0_deg, self.dec0_deg
        )
        a, d = math.radians(float(ra[0])), math.radians(float(dec[0]))
        vec = torch.tensor(
            [math.cos(d) * math.cos(a), math.cos(d) * math.sin(a), math.sin(d)],
            dtype=torch.float64,
        )
        radius = math.sqrt(2.0) * float(half_arcsec) / ARCSEC_PER_RAD
        got = query_disc(
            self.nside, vec, radius, inclusive=True, nest=True, fact=self._fact(radius)
        )
        cells = np.asarray(got.cpu().numpy(), dtype=np.int64)
        # The centre's own cell is always touched, whatever the query's padding rule.
        return np.union1d(cells, self.cells_of_offsets(np.asarray(centre)[None, :]))

    def _fact(self, radius_rad: float) -> int:
        """Oversampling of the inclusive query. With fact != 4 the query keeps every cell
        holding a fine pixel (nside * fact) whose centre lies within the radius plus the
        fine pixels' maximum radius: a superset of the cells the disc overlaps, which stays
        tight when the fine pixels are well below the disc radius (here <= radius / 2)."""
        from torchsky.sphere.healpix import nside2resol

        fact = 2
        while nside2resol(
            self.nside * fact
        ) > 0.5 * radius_rad and self.nside * fact * 2 <= (1 << 29):
            fact *= 2
        return fact if fact != 4 else 8

    def window_in_query(
        self, centre: np.ndarray, half_arcsec: float, split: str
    ) -> bool:
        """The reference rule, one window at a time: every cell of `window_cells` is in
        `split`. Its cost grows with the query's fine nside (about 5 to 40 ms a window);
        `windows_in` decides the same rule for many windows at once."""
        k = self.names.index(split)
        return bool(
            np.all(
                self.split_index_of_cells(self.window_cells(centre, half_arcsec)) == k
            )
        )

    def window_in(self, centre: np.ndarray, half_arcsec: float, split: str) -> bool:
        return bool(self.windows_in(np.asarray(centre)[None, :], half_arcsec, split)[0])

    def windows_in(
        self, centres: np.ndarray, half_arcsec: float, split: str, chunk: int = 4096
    ) -> np.ndarray:
        """`window_in_query` for many window centres (N, 2) at once, by the same rule.

        `window_cells` keeps the centre's own cell and the parent of every fine pixel
        (nside * fact) whose centre lies within r = radius + max_pixel_radius(fine) of the
        window centre (the inclusive query at the fine nside). A window is in the split
        when its own cell is and no fine pixel of a cell outside the split lies within r.
        That is decided by a descent of the NESTED tree from the 12 base pixels: a pixel
        is kept while its centre lies within r + max_pixel_radius(its nside) (no point
        of a pruned pixel, hence no fine centre, can lie within r), pixels of cells in
        the split are dropped at the cell level, and fine pixels are tested against r
        itself. Exact up to ties at r, a set of measure zero."""
        from torchsky.sphere.healpix import max_pixel_radius, pix2vec

        k = self.names.index(split)
        c = np.asarray(centres, dtype=np.float64).reshape(-1, 2)
        out = self.split_index_of_cells(self.cells_of_offsets(c)) == k
        if not out.any():
            return out
        radius = math.sqrt(2.0) * float(half_arcsec) / ARCSEC_PER_RAD
        fine = self.nside * self._fact(radius)
        r = min(math.pi, radius + max_pixel_radius(fine))
        ra, dec = tangent_to_radec(c, self.ra0_deg, self.dec0_deg)
        a, d = np.radians(ra), np.radians(dec)
        v = np.stack([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)], -1)
        todo = np.flatnonzero(out)
        for lo in range(0, todo.size, chunk):
            pt = np.repeat(todo[lo : lo + chunk], 12)
            pix = np.tile(np.arange(12, dtype=np.int64), min(chunk, todo.size - lo))
            ns = 1
            while pt.size:
                x, y, z = pix2vec(ns, torch.as_tensor(pix), nest=True)
                u = torch.stack([x, y, z], -1).to(torch.float64).numpy()
                dot = np.einsum("ij,ij->i", u, v[pt])
                if ns == fine:
                    out[pt[dot >= math.cos(r)]] = False
                    break
                keep = dot >= math.cos(min(math.pi, r + max_pixel_radius(ns)))
                pt, pix = pt[keep], pix[keep]
                if ns == self.nside:
                    bad = self.split_index_of_cells(pix) != k
                    pt, pix = pt[bad], pix[bad]
                pt = np.repeat(pt, 4)
                pix = (pix[:, None] * 4 + np.arange(4, dtype=np.int64)).ravel()
                ns *= 2
        return out

    def centre_ok(self, split: str) -> "SplitFilter":
        """Filter for `WindowSampler(centre_ok=...)`: windows wholly inside `split`."""
        return SplitFilter(self, split)

    def pixel_region(
        self, view, split: str
    ) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
        """Region function (iy, ix) -> bool: pixels of `view` whose own cell is in `split`."""
        k = self.names.index(split)

        def region(iy: np.ndarray, ix: np.ndarray) -> np.ndarray:
            iy, ix = np.asarray(iy), np.asarray(ix)
            cells = self.cells_of_offsets(view.pix_to_sky(iy.ravel(), ix.ravel()))
            return (self.split_index_of_cells(cells) == k).reshape(iy.shape)

        return region

    def describe(self) -> dict:
        return {
            "nside": self.nside,
            "ra0_deg": self.ra0_deg,
            "dec0_deg": self.dec0_deg,
            "fractions": [list(f) for f in self.fractions],
            "seed": self.seed,
            "cell_arcmin": math.degrees(math.sqrt(4 * math.pi / (12 * self.nside**2)))
            * 60,
        }


@dataclass(frozen=True)
class SplitFilter:
    """`centre_ok(centre, half) -> bool` of one split, with `many(centres, half)` for a
    batch of centres (used by `WindowSampler.usable_area`)."""

    sky: SkySplit
    split: str

    def __call__(self, centre: np.ndarray, half_arcsec: float) -> bool:
        return self.sky.window_in(centre, half_arcsec, self.split)

    def many(self, centres: np.ndarray, half_arcsec: float) -> np.ndarray:
        return self.sky.windows_in(centres, half_arcsec, self.split)
