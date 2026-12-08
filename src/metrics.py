"""Out-of-sample risk, economic, fairness (bootstrap CI + exact p-values), and HV metrics."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy.stats import fisher_exact, ttest_ind
from sklearn.metrics import roc_auc_score

from src.objectives import QuantileProblem


def evaluate_scale_oos(
    prob: QuantileProblem,
    u: np.ndarray,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute exact out-of-sample AR, EWDR, RCV, AP, VP, 95% bootstrap CIs, and p-values."""
    assert prob.delta is not None and prob.u_star is not None
    y_thr = prob.quantile_to_score(u)
    s_star = prob.quantile_to_score(prob.u_star)

    grades = np.searchsorted(y_thr, prob.z_sorted, side="left")
    grades_star = np.searchsorted(s_star, prob.z_sorted, side="left")

    _, q_r = prob.notch_pds(u)
    pred_pd = q_r[grades]
    ar = float(2.0 * roc_auc_score(prob.default_sorted, pred_pd) - 1.0)

    limits = prob.delta[grades]
    limits_star = prob.delta[grades_star]
    total_credit = float(np.sum(limits))
    total_credit_star = float(np.sum(limits_star))
    ewdr = float(np.sum(limits * prob.default_sorted) / total_credit) if total_credit > 0 else np.nan
    rcv = float(total_credit / total_credit_star) if total_credit_star > 0 else np.nan

    f_mask = prob.sex_sorted == "F"
    m_mask = prob.sex_sorted == "M"

    lim_f = limits[f_mask]
    lim_m = limits[m_mask]
    acc_f = (lim_f > 0.0).astype(int)
    acc_m = (lim_m > 0.0).astype(int)

    rate_f = float(np.mean(acc_f))
    rate_m = float(np.mean(acc_m))
    mean_f = float(np.mean(lim_f))
    mean_m = float(np.mean(lim_m))

    ap = abs(rate_f / rate_m - 1.0) if rate_m > 0 else np.nan
    vp = abs(mean_f / mean_m - 1.0) if mean_m > 0 else np.nan

    table_2x2 = np.array(
        [
            [int(np.sum(acc_f)), int(len(acc_f) - np.sum(acc_f))],
            [int(np.sum(acc_m)), int(len(acc_m) - np.sum(acc_m))],
        ]
    )
    _, ap_pval = fisher_exact(table_2x2, alternative="two-sided")
    _, vp_pval = ttest_ind(lim_f, lim_m, equal_var=False)

    rng = np.random.default_rng(seed)
    n_f, n_m = len(lim_f), len(lim_m)
    ap_boot = np.empty(n_bootstrap, dtype=float)
    vp_boot = np.empty(n_bootstrap, dtype=float)
    chunk = 200

    for start in range(0, n_bootstrap, chunk):
        b = min(chunk, n_bootstrap - start)
        idx_f = rng.integers(0, n_f, size=(b, n_f))
        idx_m = rng.integers(0, n_m, size=(b, n_m))

        rf = np.mean(acc_f[idx_f], axis=1)
        rm = np.mean(acc_m[idx_m], axis=1)
        mf = np.mean(lim_f[idx_f], axis=1)
        mm = np.mean(lim_m[idx_m], axis=1)

        ap_boot[start : start + b] = np.abs(rf / np.maximum(rm, 1e-12) - 1.0)
        vp_boot[start : start + b] = np.abs(mf / np.maximum(mm, 1e-12) - 1.0)

    ap_ci_low, ap_ci_high = np.percentile(ap_boot, [2.5, 97.5])
    vp_ci_low, vp_ci_high = np.percentile(vp_boot, [2.5, 97.5])

    return {
        "iota": prob.iota(u),
        "sigma": prob.sigma(u),
        "AR": ar,
        "EWDR": ewdr,
        "RCV": rcv,
        "AP": float(ap),
        "AP_ci_low": float(ap_ci_low),
        "AP_ci_high": float(ap_ci_high),
        "AP_pval": float(ap_pval),
        "VP": float(vp),
        "VP_ci_low": float(vp_ci_low),
        "VP_ci_high": float(vp_ci_high),
        "VP_pval": float(vp_pval),
    }


def hypervolume_2d(
    iota_pts: np.ndarray,
    sigma_pts: np.ndarray,
    ref_iota: float,
    ref_sigma: float,
) -> float:
    """Exact 2D hypervolume dominated by (iota_pts, sigma_pts) w.r.t. nadir reference."""
    mask = (iota_pts <= ref_iota + 1e-12) & (sigma_pts <= ref_sigma + 1e-12)
    if not np.any(mask):
        return 0.0

    fi = np.asarray(iota_pts[mask], dtype=float)
    fs = np.asarray(sigma_pts[mask], dtype=float)
    order = np.lexsort((fs, fi))
    fi, fs = fi[order], fs[order]

    nd_i, nd_s = [], []
    best_s = np.inf
    for x, y in zip(fi, fs):
        if y < best_s:
            nd_i.append(x)
            nd_s.append(y)
            best_s = y

    hv = 0.0
    prev_s = ref_sigma
    for x, y in zip(nd_i, nd_s):
        hv += max(0.0, ref_iota - x) * max(0.0, prev_s - y)
        prev_s = y
    return float(hv)


def _lower_envelope(
    sigma_vals: np.ndarray, iota_vals: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Return strictly increasing sigma and non-increasing iota along the lower Pareto envelope."""
    order = np.lexsort((iota_vals, sigma_vals))
    sx = np.asarray(sigma_vals[order], dtype=float)
    ix = np.asarray(iota_vals[order], dtype=float)

    env_s, env_i = [], []
    best_i = np.inf
    for s, iv in zip(sx, ix):
        if iv < best_i - 1e-15:
            if env_s and abs(s - env_s[-1]) < 1e-15:
                env_i[-1] = iv
            else:
                env_s.append(s)
                env_i.append(iv)
            best_i = iv
    return np.array(env_s), np.array(env_i)


def frontier_iota_gap(
    iota_approx: np.ndarray,
    sigma_approx: np.ndarray,
    iota_exact: np.ndarray,
    sigma_exact: np.ndarray,
    n_eval: int = 101,
) -> Tuple[float, float]:
    """Max and mean iota gap evaluated on a uniform sigma grid over [0, max_sigma_exact]."""
    sx_ex, ix_ex = _lower_envelope(sigma_exact, iota_exact)
    sx_ap, ix_ap = _lower_envelope(sigma_approx, iota_approx)

    if len(sx_ex) < 2 or len(sx_ap) < 2:
        return np.nan, np.nan

    s_lo = max(sx_ex[0], sx_ap[0])
    s_hi = min(sx_ex[-1], sx_ap[-1])
    if s_hi <= s_lo:
        return np.nan, np.nan

    s_grid = np.linspace(s_lo, s_hi, n_eval)
    ix_ref = np.interp(s_grid, sx_ex, ix_ex)
    ix_hat = np.interp(s_grid, sx_ap, ix_ap)
    gaps = np.maximum(0.0, ix_hat - ix_ref)
    return float(np.max(gaps)), float(np.mean(gaps))
