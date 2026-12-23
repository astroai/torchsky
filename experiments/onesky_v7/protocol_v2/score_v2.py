"""Protocol v2 unified data-space scorer (onesky.md §§2.3, 2.7, 11.1, appendix A.13).

Supports three native instrument data spaces with one scoring contract:
- gaussian_image      : calibrated images/spectra with variance V_i (model or protocol),
                        model/reference-defined SNR bins, optional rare-event quarantine
                        (strictly using data + frozen common reference, never scored fit),
                        and disjoint-unit 2D residual cross-power.
- poisson_counts      : photon-counting / X-ray data, exact Poisson predictive log-density
                        and exact Poisson chi2/N expectation & spread (never applying a
                        Gaussian-sigma rare-event cut).
- complex_visibility  : radio interferometer visibilities with full 2x2 real/imag covariance
                        blocks (handling non-circular self-noise (P1*P2 +- Re mu^2)/(2m)).

Every reported table and dictionary names its metric explicitly, carries paired 68% bootstrap
intervals over the declared exchangeable unit (visit or flagged dither_position), and includes
a multi-seed spread check so no claim is made below the seed range.
"""

from __future__ import annotations

import collections
import dataclasses
import math
from typing import Any, Literal

import numpy as np
from scipy.special import gammaln

DataKind = Literal["gaussian_image", "poisson_counts", "complex_visibility"]

SNR_BINS: tuple[tuple[str, float, float], ...] = (
    ("<1", -math.inf, 1.0),
    ("1-5", 1.0, 5.0),
    ("5-20", 5.0, 20.0),
    ("20-50", 20.0, 50.0),
    ("50-200", 50.0, 200.0),
    (">200", 200.0, math.inf),
    ("headline >=5", 5.0, math.inf),
)

DEFAULT_RARE_RULES: tuple[tuple[float, float], ...] = (
    (20.0, 0.10),
    (50.0, 0.10),
    (10.0, 0.10),
    (5.0, 0.10),
    (20.0, 1.0 / 3.0),
)


@dataclasses.dataclass(frozen=True)
class ExposureDatum:
    """One held-out exposure (or visibility track / event grid) in native data space."""

    name: str
    unit_id: str  # exchangeable unit key (visit or flagged dither_position)
    unit_kind: str  # 'visit' or 'dither_position'
    instrument: str
    band: str
    data_kind: DataKind
    data: (
        np.ndarray
    )  # real array for image/counts; complex128 or (..., 2) real for visibility
    valid: np.ndarray  # bool mask, same shape as data
    ref_model: (
        np.ndarray
    )  # frozen common reference prediction (official mosaic or frozen baseline)
    ref_sigma: np.ndarray  # reference noise scale (for SNR binning & rare-event rule)
    ref_snr: np.ndarray | None = (
        None  # optional precomputed reference SNR map (never data/error)
    )
    readout_mode: str = "UNKNOWN"
    has_rare_tail: bool = (
        False  # True on detectors with unflagged cosmic rays / interference
    )


@dataclasses.dataclass(frozen=True)
class MethodPrediction:
    """One method's predictive distribution on one ExposureDatum."""

    mean: np.ndarray
    valid: np.ndarray | None = None
    # For gaussian_image: variance V_i (defaults to ref_sigma**2 if None).
    # For poisson_counts: unused (exact Poisson uses mean > 0).
    # For complex_visibility: (..., 2, 2) real covariance block [[V_rr, V_ri], [V_ri, V_ii]]
    #   or scalar/real array V_total representing circular variance V_total/2 per real & imag part.
    var: np.ndarray | None = None


def _bootstrap_ratio(
    num: np.ndarray,
    den: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 0,
) -> tuple[float | None, float | None]:
    g = len(den)
    if g < 3:
        return None, None
    idx = np.random.default_rng(seed).integers(0, g, size=(n_boot, g))
    d_sum = den[idx].sum(axis=1)
    vals = num[idx].sum(axis=1) / np.maximum(d_sum, 1e-30)
    return float(np.percentile(vals, 16)), float(np.percentile(vals, 84))


def detect_rare_events(
    datum: ExposureDatum,
    common_mask: np.ndarray,
    *,
    threshold_sigma: float = 20.0,
    ref_share_max: float = 0.10,
) -> np.ndarray:
    """Identify rare-event hits strictly from data + frozen common reference (never from scored fits).

    Always returns all-False on poisson_counts or when datum.has_rare_tail is False.
    """
    out = np.zeros_like(common_mask, dtype=bool)
    if (
        datum.data_kind == "poisson_counts"
        or not datum.has_rare_tail
        or not np.any(common_mask)
    ):
        return out
    if datum.data_kind == "complex_visibility":
        d_abs = np.abs(datum.data)
        r_abs = np.abs(datum.ref_model)
        sig = np.where(datum.ref_sigma > 0, datum.ref_sigma, np.inf)
        out = (
            common_mask
            & ((d_abs / sig) > threshold_sigma)
            & (r_abs < ref_share_max * d_abs)
        )
        return out

    d = np.asarray(datum.data, dtype=np.float64)
    r = np.asarray(datum.ref_model, dtype=np.float64)
    sig = np.asarray(datum.ref_sigma, dtype=np.float64)
    dd = d - float(np.median(d[common_mask]))
    rr = r - float(np.median(r[common_mask]))
    sgood = np.where(sig > 0, sig, np.inf)
    return common_mask & ((dd / sgood) > threshold_sigma) & (rr < ref_share_max * dd)


def _reference_snr(datum: ExposureDatum, common_mask: np.ndarray) -> np.ndarray:
    """Model/reference-defined SNR (never data/error)."""
    if datum.ref_snr is not None:
        return np.asarray(datum.ref_snr, dtype=np.float64)
    sig = np.where(datum.ref_sigma > 0, datum.ref_sigma, np.inf)
    if datum.data_kind == "complex_visibility":
        return np.abs(datum.ref_model) / sig
    if datum.data_kind == "poisson_counts":
        mu_ref = np.maximum(np.asarray(datum.ref_model, dtype=np.float64), 0.0)
        return np.sqrt(mu_ref)
    r = np.asarray(datum.ref_model, dtype=np.float64)
    med = float(np.median(r[common_mask])) if np.any(common_mask) else 0.0
    return (r - med) / sig


def _eval_pointwise(
    datum: ExposureDatum,
    pred: MethodPrediction,
    mask: np.ndarray,
) -> dict[str, np.ndarray | float]:
    """Compute per-datum log-predictive-density, squared pull, signed pull, and expected chi2 stats."""
    if datum.data_kind == "gaussian_image":
        y = np.asarray(datum.data, dtype=np.float64)[mask]
        mu = np.asarray(pred.mean, dtype=np.float64)[mask]
        if pred.var is not None:
            v = np.asarray(pred.var, dtype=np.float64)[mask]
        else:
            v = np.asarray(datum.ref_sigma, dtype=np.float64)[mask] ** 2
        v = np.maximum(v, 1e-30)
        z = (y - mu) / np.sqrt(v)
        z2 = z * z
        lpd = -0.5 * (np.log(2.0 * math.pi * v) + z2)
        # Under Gaussian core: E[z^2] = 1, Var[z^2] = 2, median(z^2) = 0.454936
        exp_chi2_sum = float(y.size)
        exp_chi2_var_sum = 2.0 * float(y.size)
        outlier = np.abs(z) > 5.0
        frac = np.divide(
            y - mu, mu, out=np.full_like(y, np.nan), where=np.abs(mu) > 1e-12
        )
        return {
            "lpd": lpd,
            "z2": z2,
            "z": z,
            "dof": float(y.size),
            "exp_chi2_sum": exp_chi2_sum,
            "exp_chi2_var_sum": exp_chi2_var_sum,
            "outlier": outlier,
            "frac": frac,
        }

    if datum.data_kind == "poisson_counts":
        y = np.asarray(datum.data, dtype=np.float64)[mask]
        mu = np.maximum(np.asarray(pred.mean, dtype=np.float64)[mask], 1e-12)
        lpd = y * np.log(mu) - mu - gammaln(y + 1.0)
        z = (y - mu) / np.sqrt(mu)
        z2 = z * z
        # Exact moments of Pearson chi2 term (Y-mu)^2/mu for Y ~ Poisson(mu):
        # E[(Y-mu)^2/mu] = 1; Var[(Y-mu)^2/mu] = 2 + 1/mu (excess kurtosis of Poisson = 1/mu).
        exp_chi2_sum = float(y.size)
        exp_chi2_var_sum = float(np.sum(2.0 + 1.0 / mu))
        # Exact tail outlier proxy: |y - mu| large AND Poisson log-prob very low
        outlier = lpd < math.log(3e-7)
        frac = np.divide(y - mu, mu, out=np.full_like(y, np.nan), where=mu > 1e-12)
        return {
            "lpd": lpd,
            "z2": z2,
            "z": z,
            "dof": float(y.size),
            "exp_chi2_sum": exp_chi2_sum,
            "exp_chi2_var_sum": exp_chi2_var_sum,
            "outlier": outlier,
            "frac": frac,
        }

    if datum.data_kind == "complex_visibility":
        y_c = np.asarray(datum.data, dtype=np.complex128)[mask]
        mu_c = np.asarray(pred.mean, dtype=np.complex128)[mask]
        dr = (y_c - mu_c).real
        di = (y_c - mu_c).imag
        n = y_c.size
        if (
            pred.var is not None
            and pred.var.ndim >= 2
            and pred.var.shape[-2:] == (2, 2)
        ):
            cov = np.asarray(pred.var, dtype=np.float64)[mask]  # (n, 2, 2)
            vrr = cov[:, 0, 0]
            vri = cov[:, 0, 1]
            vii = cov[:, 1, 1]
        else:
            v_tot = (
                np.asarray(pred.var, dtype=np.float64)[mask]
                if pred.var is not None
                else np.asarray(datum.ref_sigma, dtype=np.float64)[mask] ** 2
            )
            vrr = 0.5 * v_tot
            vii = 0.5 * v_tot
            vri = np.zeros_like(vrr)
        det = np.maximum(vrr * vii - vri * vri, 1e-30)
        q2 = (vii * dr * dr - 2.0 * vri * dr * di + vrr * di * di) / det
        # 2 real degrees of freedom per complex visibility
        lpd = -np.log(2.0 * math.pi) - 0.5 * np.log(det) - 0.5 * q2
        # Store per-real-dof chi2 contribution = q2 / 2 so mean(z2) has expectation 1.0
        # Exact Var[q2] = 4 for chi^2_2 -> Var[q2/2] = 1 per visibility, or dof=2n with sum(q2)
        z_eff = np.sqrt(np.maximum(q2, 0.0))
        outlier = q2 > 25.0  # >5 sigma in 2D chi^2
        abs_mu = np.abs(mu_c)
        frac = np.divide(
            np.abs(y_c - mu_c),
            abs_mu,
            out=np.full_like(abs_mu, np.nan),
            where=abs_mu > 1e-12,
        )
        return {
            "lpd": lpd,  # nats per complex visibility (2 real data)
            "z2": q2,  # sum over real dof = 2 * n
            "z": z_eff,
            "dof": float(2 * n),
            "exp_chi2_sum": float(2 * n),
            "exp_chi2_var_sum": float(4 * n),
            "outlier": outlier,
            "frac": frac,
        }

    raise ValueError(f"Unsupported data_kind: {datum.data_kind}")


def radial_cross_power(
    resid_a: np.ndarray,
    resid_b: np.ndarray,
    mask: np.ndarray,
    n_bins: int = 8,
) -> dict[str, Any]:
    """Azimuthally averaged 2D residual cross-power between two disjoint exposure/unit stacks.

    Measures whether unmodeled sky/instrument structure correlates across independent visits.
    Zero expectation for independent noise.
    """
    m = np.asarray(mask, dtype=bool)
    a = np.where(m, np.asarray(resid_a, dtype=np.float64), 0.0)
    b = np.where(m, np.asarray(resid_b, dtype=np.float64), 0.0)
    ny, nx = a.shape
    fa = np.fft.rfft2(a)
    fb = np.fft.rfft2(b)
    norm = max(float(m.sum()), 1.0)
    cp = (fa * np.conj(fb)).real / norm
    ky = np.fft.fftfreq(ny)[:, None]
    kx = np.fft.rfftfreq(nx)[None, :]
    kr = np.hypot(ky, kx)
    edges = np.linspace(0.0, float(kr.max()) + 1e-9, n_bins + 1)
    bins = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (kr >= lo) & (kr < hi) & (kr > 0)
        if not np.any(sel):
            continue
        bins.append(
            {
                "k_lo_cyc_per_pix": float(lo),
                "k_hi_cyc_per_pix": float(hi),
                "n_modes": int(sel.sum()),
                "cross_power_mean": float(cp[sel].mean()),
            }
        )
    return {"metric": "2d_residual_cross_power_per_valid_pixel", "bins": bins}


def score_exposures(
    data: list[ExposureDatum],
    predictions: dict[str, dict[str, MethodPrediction]],
    *,
    reference_method: str,
    rare_rule: tuple[float, float] = (20.0, 0.10),
    sensitivity_rules: tuple[tuple[float, float], ...] = DEFAULT_RARE_RULES,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Score multiple methods on identical valid pixels/data under Protocol v2.

    Args:
        data: list of ExposureDatum objects (same data_kind recommended per call).
        predictions: mapping method_label -> {exposure_name -> MethodPrediction}.
        reference_method: baseline method label for paired differences (delta_lpd, delta_chi2).
        rare_rule: (T, F) threshold for separating rare events on detectors with has_rare_tail=True.
    """
    methods = list(predictions.keys())
    if reference_method not in predictions:
        raise ValueError(
            f"reference_method {reference_method!r} not in predictions {methods}"
        )

    per_exp_records: list[dict[str, Any]] = []
    unit_kinds = sorted({d.unit_kind for d in data})

    for d in data:
        if any(d.name not in predictions[m] for m in methods):
            continue
        ok = (
            np.asarray(d.valid, dtype=bool)
            & np.isfinite(d.data)
            & np.isfinite(d.ref_model)
        )
        if d.data_kind != "poisson_counts":
            ok &= np.isfinite(d.ref_sigma) & (d.ref_sigma > 0)
        for m in methods:
            p = predictions[m][d.name]
            ok &= np.isfinite(p.mean)
            if p.valid is not None:
                ok &= np.asarray(p.valid, dtype=bool)
            if p.var is not None:
                ok &= np.all(
                    np.isfinite(p.var), axis=tuple(range(p.mean.ndim, p.var.ndim))
                )
        if not np.any(ok):
            continue

        snr = _reference_snr(d, ok)[ok]
        rare_main = detect_rare_events(
            d, ok, threshold_sigma=rare_rule[0], ref_share_max=rare_rule[1]
        )[ok]
        rare_sens = {
            f"{t:g}/{f:.2f}": detect_rare_events(
                d, ok, threshold_sigma=t, ref_share_max=f
            )[ok]
            for t, f in sensitivity_rules
        }
        evals = {m: _eval_pointwise(d, predictions[m][d.name], ok) for m in methods}
        per_exp_records.append(
            {
                "name": d.name,
                "unit_id": d.unit_id,
                "unit_kind": d.unit_kind,
                "instrument": d.instrument,
                "band": d.band,
                "data_kind": d.data_kind,
                "readout_mode": d.readout_mode,
                "has_rare_tail": d.has_rare_tail,
                "snr": snr,
                "rare": rare_main,
                "rare_sens": rare_sens,
                "evals": evals,
            }
        )

    if not per_exp_records:
        raise ValueError("No common valid exposures found across all methods.")

    units = sorted({r["unit_id"] for r in per_exp_records})
    uidx = {u: i for i, u in enumerate(units)}
    n_u = len(units)

    def _agg_subset(
        records: list[dict[str, Any]],
        selector_fn: Any,
    ) -> dict[str, Any]:
        # Per-unit sums for bootstrap
        lpd_num = {m: np.zeros(n_u) for m in methods}
        chi2_num = {m: np.zeros(n_u) for m in methods}
        n_dat = np.zeros(n_u)
        dof_den = np.zeros(n_u)
        exp_c2_sum = {m: 0.0 for m in methods}
        exp_c2_var = {m: 0.0 for m in methods}
        pulls_all = {m: [] for m in methods}
        z2_all = {m: [] for m in methods}
        out_cnt = {m: 0 for m in methods}
        frac_sq_sum = {m: 0.0 for m in methods}
        frac_cnt = {m: 0 for m in methods}

        for r in records:
            msk = selector_fn(r)
            cnt = int(msk.sum())
            if cnt == 0:
                continue
            gi = uidx[r["unit_id"]]
            dof_scale = 2.0 if r["data_kind"] == "complex_visibility" else 1.0
            n_dat[gi] += cnt
            dof_den[gi] += cnt * dof_scale
            for m in methods:
                ev = r["evals"][m]
                lpd_m = ev["lpd"][msk]
                z2_m = ev["z2"][msk]
                z_m = ev["z"][msk]
                lpd_num[m][gi] += float(lpd_m.sum())
                chi2_num[m][gi] += float(z2_m.sum())
                pulls_all[m].append(z_m)
                z2_all[m].append(z2_m / dof_scale)
                out_cnt[m] += int(ev["outlier"][msk].sum())
                fr = ev["frac"][msk]
                fin_fr = fr[np.isfinite(fr)]
                frac_sq_sum[m] += float(np.sum(fin_fr * fin_fr))
                frac_cnt[m] += int(fin_fr.size)

        # Compute exact expected chi2/dof variance directly from the subset predictions
        datum_by_name = {d.name: d for d in data}
        for r in records:
            msk = selector_fn(r)
            if not np.any(msk):
                continue
            d = datum_by_name[r["name"]]
            ok = (
                np.asarray(d.valid, dtype=bool)
                & np.isfinite(d.data)
                & np.isfinite(d.ref_model)
            )
            if d.data_kind != "poisson_counts":
                ok &= np.isfinite(d.ref_sigma) & (d.ref_sigma > 0)
            for m in methods:
                p = predictions[m][d.name]
                ok &= np.isfinite(p.mean)
                if p.valid is not None:
                    ok &= np.asarray(p.valid, dtype=bool)
                if p.var is not None:
                    ok &= np.all(
                        np.isfinite(p.var), axis=tuple(range(p.mean.ndim, p.var.ndim))
                    )
            cnt = int(msk.sum())
            for m in methods:
                if r["data_kind"] == "poisson_counts":
                    mu_sub = np.maximum(
                        np.asarray(predictions[m][d.name].mean, dtype=np.float64)[ok][
                            msk
                        ],
                        1e-12,
                    )
                    exp_c2_sum[m] += float(cnt)
                    exp_c2_var[m] += float(np.sum(2.0 + 1.0 / mu_sub))
                elif r["data_kind"] == "complex_visibility":
                    exp_c2_sum[m] += float(2 * cnt)
                    exp_c2_var[m] += float(4 * cnt)
                else:
                    exp_c2_sum[m] += float(cnt)
                    exp_c2_var[m] += float(2 * cnt)

        tot_n = int(n_dat.sum())
        tot_dof = float(dof_den.sum())
        if tot_n == 0:
            return {"n_data": 0, "n_dof": 0, "methods": {}}

        out_m: dict[str, Any] = {}
        for m in methods:
            mean_lpd = float(lpd_num[m].sum() / tot_n)
            lpd_lo, lpd_hi = _bootstrap_ratio(
                lpd_num[m], n_dat, n_boot=n_boot, seed=seed
            )
            red_chi2 = float(chi2_num[m].sum() / tot_dof)
            c2_lo, c2_hi = _bootstrap_ratio(
                chi2_num[m], dof_den, n_boot=n_boot, seed=seed
            )
            z_cat = np.concatenate(pulls_all[m])
            z2_cat = np.concatenate(z2_all[m])
            nmad = float(1.4826 * np.median(np.abs(z_cat - np.median(z_cat))))
            med_sq = float(np.median(z2_cat))
            exp_mean = exp_c2_sum[m] / tot_dof
            exp_sd = math.sqrt(exp_c2_var[m]) / tot_dof
            rec_m: dict[str, Any] = {
                "mean_lpd_nats_per_datum": {
                    "value": mean_lpd,
                    "lo": lpd_lo,
                    "hi": lpd_hi,
                },
                "reduced_chi2_per_dof": {"value": red_chi2, "lo": c2_lo, "hi": c2_hi},
                "expected_reduced_chi2_under_model": {"mean": exp_mean, "sd": exp_sd},
                "pull_nmad": nmad,
                "median_sq_pull": med_sq,
                "outlier_fraction": float(out_cnt[m] / tot_n),
                "frac_resid_rms": float(math.sqrt(frac_sq_sum[m] / frac_cnt[m]))
                if frac_cnt[m] > 0
                else None,
            }
            if m != reference_method:
                dlpd_num = lpd_num[m] - lpd_num[reference_method]
                dlpd = float(dlpd_num.sum() / tot_n)
                dl_lo, dl_hi = _bootstrap_ratio(
                    dlpd_num, n_dat, n_boot=n_boot, seed=seed
                )
                dc2_num = chi2_num[m] - chi2_num[reference_method]
                dc2 = float(dc2_num.sum() / tot_dof)
                dc_lo, dc_hi = _bootstrap_ratio(
                    dc2_num, dof_den, n_boot=n_boot, seed=seed
                )
                rec_m["delta_lpd_minus_ref"] = {"value": dlpd, "lo": dl_lo, "hi": dl_hi}
                rec_m["delta_reduced_chi2_minus_ref"] = {
                    "value": dc2,
                    "lo": dc_lo,
                    "hi": dc_hi,
                }
            out_m[m] = rec_m
        return {"n_data": tot_n, "n_dof": int(tot_dof), "methods": out_m}

    # Main brightness-class tables (rare events excluded, reported in their own stratum)
    classes_clean: dict[str, Any] = {}
    classes_all: dict[str, Any] = {}
    for label, lo, hi in SNR_BINS:
        classes_clean[label] = _agg_subset(
            per_exp_records,
            lambda r, lo=lo, hi=hi: (~r["rare"]) & (r["snr"] >= lo) & (r["snr"] < hi),
        )
        classes_all[label] = _agg_subset(
            per_exp_records,
            lambda r, lo=lo, hi=hi: (r["snr"] >= lo) & (r["snr"] < hi),
        )

    rare_stratum = _agg_subset(per_exp_records, lambda r: r["rare"])

    # Rare-event counts & chi2 shares per readout mode
    rare_by_readout: dict[str, Any] = {}
    by_rm = collections.defaultdict(list)
    for r in per_exp_records:
        by_rm[r["readout_mode"]].append(r)
    for rmode, recs in sorted(by_rm.items()):
        n_tot = sum(int(r["snr"].size) for r in recs)
        n_rare = sum(int(r["rare"].sum()) for r in recs)
        shares = {}
        for m in methods:
            tot_c2 = sum(float(r["evals"][m]["z2"].sum()) for r in recs)
            rare_c2 = sum(float(r["evals"][m]["z2"][r["rare"]].sum()) for r in recs)
            shares[m] = float(rare_c2 / max(tot_c2, 1e-30))
        rare_by_readout[rmode] = {
            "n_exposures": len(recs),
            "n_data": n_tot,
            "n_rare": n_rare,
            "rare_fraction": float(n_rare / max(n_tot, 1)),
            "rare_chi2_share": shares,
        }

    # Sensitivity of headline >=5 clean reduced chi2 across rare-event thresholds
    rare_sensitivity: dict[str, Any] = {}
    for t, f in sensitivity_rules:
        key = f"{t:g}/{f:.2f}"
        rare_sensitivity[key] = _agg_subset(
            per_exp_records,
            lambda r, key=key: (~r["rare_sens"][key]) & (r["snr"] >= 5.0),
        )

    return {
        "protocol": "v2",
        "reference_method": reference_method,
        "exchangeable_unit_kinds": unit_kinds,
        "n_units": n_u,
        "n_exposures": len(per_exp_records),
        "rare_rule": {"threshold_sigma": rare_rule[0], "ref_share_max": rare_rule[1]},
        "classes_rare_quarantined": classes_clean,
        "classes_unquarantined": classes_all,
        "rare_events_stratum": rare_stratum,
        "rare_by_readout_mode": rare_by_readout,
        "rare_rule_sensitivity_headline": rare_sensitivity,
    }


def summarize_seeds(
    seed_scores: list[dict[str, float]],
    *,
    baseline: str,
    higher_is_better: bool = True,
) -> dict[str, Any]:
    """Enforce the seed-range guard: refuse to claim a difference smaller than seed spread.

    Args:
        seed_scores: list of {method: scalar_metric} dicts, one per random seed.
        baseline: baseline method name.
    """
    if len(seed_scores) < 2:
        raise ValueError(
            "Protocol v2 requires at least 2 seeds to claim any difference between methods."
        )
    methods = sorted({m for s in seed_scores for m in s})
    base_vals = np.array([s[baseline] for s in seed_scores], dtype=np.float64)
    base_range = float(base_vals.max() - base_vals.min())
    out: dict[str, Any] = {
        "n_seeds": len(seed_scores),
        "baseline": baseline,
        "higher_is_better": higher_is_better,
        "baseline_mean": float(base_vals.mean()),
        "baseline_seed_range": base_range,
        "methods": {},
    }
    for m in methods:
        vals = np.array([s[m] for s in seed_scores], dtype=np.float64)
        s_range = float(vals.max() - vals.min())
        delta = float(vals.mean() - base_vals.mean())
        tol = max(base_range, s_range)
        if m == baseline:
            verdict = "baseline"
        elif abs(delta) <= tol:
            verdict = "within_seed_range"
        elif (delta > 0 and higher_is_better) or (delta < 0 and not higher_is_better):
            verdict = "better_above_seed_range"
        else:
            verdict = "worse_above_seed_range"
        out["methods"][m] = {
            "mean": float(vals.mean()),
            "seed_range": s_range,
            "delta_vs_baseline": delta,
            "verdict": verdict,
        }
    return out
