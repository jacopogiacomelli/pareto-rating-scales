"""Exact DP solvers (Algorithms 1 & 2), weighted LASSO, soft-thresholding, and affine paths."""

from __future__ import annotations

import time
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize

from src.objectives import QuantileProblem


def build_quantile_grid(K: int, u_star: np.ndarray | None = None) -> np.ndarray:
    """Build quantile grid Xi_K in [0, 1] containing u_star coordinates."""
    base = np.linspace(0.0, 1.0, K + 1)
    if u_star is None:
        return base
    merged = np.sort(np.concatenate([base, np.asarray(u_star, dtype=float)]))
    keep = np.concatenate([[True], np.diff(merged) > 1e-9])
    grid = merged[keep]
    grid[0] = 0.0
    grid[-1] = 1.0
    return grid


def precompute_interval_costs(
    prob: QuantileProblem,
    xi: np.ndarray,
    N: int,
    include_sigma: bool = True,
) -> Tuple[np.ndarray, np.ndarray | None]:
    """Precompute O(1) interval cost matrices C_iota[j, k] and C_sigma[r, j, k]."""
    M = len(xi)
    Sp = prob.P_cum(xi)
    dh = xi[None, :] - xi[:, None]
    dP = Sp[None, :] - Sp[:, None]

    valid = dh > 1e-14
    q = np.zeros_like(dh)
    q[valid] = np.clip(dP[valid] / dh[valid], 1e-15, 1.0)

    C_iota = np.full((M, M), np.inf, dtype=float)
    C_iota[valid] = -(dP[valid] * np.log(q[valid])) / prob.p_bar

    if not include_sigma:
        return C_iota, None

    assert prob.delta is not None
    Sd1 = prob.D1_cum(xi)
    Sd2 = prob.D2_cum(xi)
    dD1 = Sd1[None, :] - Sd1[:, None]
    dD2 = Sd2[None, :] - Sd2[:, None]

    C_sigma = np.full((N, M, M), np.inf, dtype=float)
    for r in range(N):
        dr = prob.delta[r]
        cs = dD2 - 2.0 * dr * dD1 + (dr ** 2) * dh
        cs = np.maximum(0.0, cs)
        C_sigma[r, valid] = cs[valid]

    return C_iota, C_sigma


def _u_to_theta(u: np.ndarray) -> np.ndarray:
    h = np.diff(np.concatenate([[0.0], u, [1.0]]))
    h = np.maximum(h, 1e-12)
    return np.log(h[:-1] / h[-1])


def _theta_to_u(theta: np.ndarray) -> np.ndarray:
    logits = np.concatenate([theta, [0.0]])
    logits -= np.max(logits)
    w = np.exp(logits)
    w /= np.sum(w)
    return np.cumsum(w)[:-1]


def solve_scalarized_dp(
    prob: QuantileProblem,
    xi: np.ndarray,
    C_iota: np.ndarray,
    C_sigma: np.ndarray | None,
    N: int,
    lmbda: float,
    polish: bool = True,
) -> Dict[str, object]:
    """Algorithm 1: Exact O(N K^2) layered-DAG DP + optional Nelder-Mead polishing."""
    t0 = time.perf_counter()
    M = len(xi)
    K = M - 1

    V = np.full((N, M), np.inf, dtype=float)
    parent = np.full((N, M), -1, dtype=np.int32)

    k_end0 = K - N + 1
    if lmbda == 0.0 or C_sigma is None:
        V[0, 1 : k_end0 + 1] = C_iota[0, 1 : k_end0 + 1]
    elif lmbda == 1.0:
        V[0, 1 : k_end0 + 1] = C_sigma[0, 0, 1 : k_end0 + 1]
    else:
        V[0, 1 : k_end0 + 1] = (
            (1.0 - lmbda) * C_iota[0, 1 : k_end0 + 1]
            + lmbda * C_sigma[0, 0, 1 : k_end0 + 1]
        )
    parent[0, 1 : k_end0 + 1] = 0

    for r in range(1, N):
        k_min = K if r == N - 1 else r + 1
        k_max = K if r == N - 1 else K - N + r + 1
        j_min = r
        j_max = k_max - 1

        if lmbda == 0.0 or C_sigma is None:
            edge = C_iota[j_min : j_max + 1, k_min : k_max + 1]
        elif lmbda == 1.0:
            edge = C_sigma[r, j_min : j_max + 1, k_min : k_max + 1]
        else:
            edge = (
                (1.0 - lmbda) * C_iota[j_min : j_max + 1, k_min : k_max + 1]
                + lmbda * C_sigma[r, j_min : j_max + 1, k_min : k_max + 1]
            )

        cand = V[r - 1, j_min : j_max + 1, None] + edge
        best_rel = np.argmin(cand, axis=0)
        V[r, k_min : k_max + 1] = cand[best_rel, np.arange(k_max - k_min + 1)]
        parent[r, k_min : k_max + 1] = j_min + best_rel

    idx_path = np.empty(N - 1, dtype=np.int32)
    curr = K
    for r in range(N - 1, 0, -1):
        curr = int(parent[r, curr])
        idx_path[r - 1] = curr
    u_dp = xi[idx_path].copy()

    def scalar_obj(u_vec: np.ndarray) -> float:
        if lmbda == 0.0 or prob.delta is None:
            return prob.iota(u_vec)
        if lmbda == 1.0:
            return prob.sigma(u_vec)
        return (1.0 - lmbda) * prob.iota(u_vec) + lmbda * prob.sigma(u_vec)

    u_opt = u_dp
    dp_val = scalar_obj(u_dp)
    if polish and lmbda < 1.0:
        res = minimize(
            lambda th: scalar_obj(_theta_to_u(th)),
            _u_to_theta(u_dp),
            method="Nelder-Mead",
            options={"maxiter": 2000, "xatol": 1e-7, "fatol": 1e-10},
        )
        u_cand = _theta_to_u(res.x)
        if scalar_obj(u_cand) < dp_val:
            u_opt = u_cand

    runtime_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "u": u_opt,
        "u_dp": u_dp,
        "iota": prob.iota(u_opt),
        "sigma": prob.sigma(u_opt) if prob.delta is not None else 0.0,
        "runtime_ms": runtime_ms,
    }


def _prune_nondominated(
    iota_vals: np.ndarray,
    sigma_vals: np.ndarray,
    paths: np.ndarray,
    delta_tol: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keep non-dominated (iota, sigma) labels sorted by ascending iota."""
    order = np.lexsort((sigma_vals, iota_vals))
    fi = iota_vals[order]
    fs = sigma_vals[order]
    pa = paths[order]

    keep = np.zeros(len(fi), dtype=bool)
    best_s = np.inf
    eps = max(delta_tol, 1e-14)

    for idx in range(len(fi)):
        s_val = fs[idx]
        if s_val < best_s - eps or (idx == 0):
            keep[idx] = True
            best_s = s_val

    min_s_idx = int(np.argmin(fs))
    keep[min_s_idx] = True
    return fi[keep], fs[keep], pa[keep]


def flag_unsupported_points(
    iota_vals: np.ndarray, sigma_vals: np.ndarray, tol: float = 1e-11
) -> np.ndarray:
    """Identify non-convex (unsupported) Pareto points strictly above the lower convex hull."""
    n_pts = len(iota_vals)
    if n_pts <= 2:
        return np.zeros(n_pts, dtype=bool)

    order = np.argsort(iota_vals)
    pts_x = iota_vals[order]
    pts_y = sigma_vals[order]

    hull_idx: List[int] = []
    for i in range(n_pts):
        while len(hull_idx) >= 2:
            o = hull_idx[-2]
            a = hull_idx[-1]
            cross = (pts_x[a] - pts_x[o]) * (pts_y[i] - pts_y[o]) - (
                pts_y[a] - pts_y[o]
            ) * (pts_x[i] - pts_x[o])
            if cross <= 0.0:
                hull_idx.pop()
            else:
                break
        hull_idx.append(i)

    hx = pts_x[hull_idx]
    hy = pts_y[hull_idx]
    hull_y_interp = np.interp(pts_x, hx, hy)
    unsupported_sorted = (pts_y - hull_y_interp) > tol

    unsupported = np.zeros(n_pts, dtype=bool)
    unsupported[order] = unsupported_sorted
    return unsupported


def solve_pareto_dp(
    prob: QuantileProblem,
    xi: np.ndarray,
    C_iota: np.ndarray,
    C_sigma: np.ndarray,
    N: int,
    delta_tol: float = 0.0,
) -> Dict[str, object]:
    """Algorithm 2: Exact bi-objective Pareto DP on the layered quantile DAG."""
    t0 = time.perf_counter()
    M = len(xi)
    K = M - 1

    prev_layer: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for k in range(1, K - N + 2):
        prev_layer[k] = (
            np.array([C_iota[0, k]], dtype=float),
            np.array([C_sigma[0, 0, k]], dtype=float),
            np.empty((1, 0), dtype=np.int16),
        )

    for r in range(1, N):
        curr_layer: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        k_min = K if r == N - 1 else r + 1
        k_max = K if r == N - 1 else K - N + r + 1

        for k in range(k_min, k_max + 1):
            fi_list: List[np.ndarray] = []
            fs_list: List[np.ndarray] = []
            pa_list: List[np.ndarray] = []

            for j in range(r, k):
                if j not in prev_layer:
                    continue
                fi_prev, fs_prev, pa_prev = prev_layer[j]
                fi_list.append(fi_prev + C_iota[j, k])
                fs_list.append(fs_prev + C_sigma[r, j, k])
                j_col = np.full((len(fi_prev), 1), j, dtype=np.int16)
                pa_list.append(np.hstack([pa_prev, j_col]))

            cand_i = np.concatenate(fi_list)
            cand_s = np.concatenate(fs_list)
            cand_p = np.vstack(pa_list)
            curr_layer[k] = _prune_nondominated(cand_i, cand_s, cand_p, delta_tol=delta_tol)

        prev_layer = curr_layer

    fi_final, fs_final, paths_final = prev_layer[K]
    iota_exact = np.maximum(0.0, prob.C0 + fi_final)
    sigma_exact = np.maximum(0.0, fs_final)
    u_front = xi[paths_final]
    unsupported = flag_unsupported_points(iota_exact, sigma_exact)
    runtime_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "u_front": u_front,
        "iota": iota_exact,
        "sigma": sigma_exact,
        "is_unsupported": unsupported,
        "runtime_ms": runtime_ms,
    }


def solve_weighted_lasso(
    H_iota: np.ndarray,
    delta_i: np.ndarray,
    kappa: np.ndarray,
    mu: float,
    max_iter: int = 5000,
    tol: float = 1e-12,
) -> np.ndarray:
    """Exact cyclic coordinate descent for the weighted LASSO in Proposition 4."""
    nm1 = len(delta_i)
    if mu <= 0.0:
        return delta_i.copy()

    rhs = H_iota @ delta_i
    delta = np.zeros(nm1, dtype=float)
    diag = np.diag(H_iota)

    for _ in range(max_iter):
        max_change = 0.0
        for r in range(nm1):
            rho_r = rhs[r] - float(H_iota[r] @ delta - diag[r] * delta[r])
            thresh = mu * kappa[r]
            if abs(rho_r) <= thresh:
                new_val = 0.0
            else:
                new_val = np.sign(rho_r) * (abs(rho_r) - thresh) / diag[r]
            diff = abs(new_val - delta[r])
            if diff > max_change:
                max_change = diff
            delta[r] = new_val
        if max_change < tol:
            break

    return delta


def compute_local_approximations(
    prob: QuantileProblem,
    u_inf: np.ndarray,
    n_points: int = 61,
    lambdas: np.ndarray | None = None,
) -> Dict[str, Dict[str, object]]:
    """Compute coupled LASSO, diagonal soft-thresholding, and affine paths (Prop. 4)."""
    assert prob.u_star is not None and prob.kappa is not None
    u_star = prob.u_star
    kappa = prob.kappa
    delta_i = u_inf - u_star

    H_emp = prob.hessian_iota(u_inf)
    eigvals_emp = np.linalg.eigvalsh(H_emp)
    min_eig_emp = float(np.min(eigvals_emp))

    H_ana = prob.hessian_iota_analytical(u_inf)
    min_eig_ana = float(np.min(np.linalg.eigvalsh(H_ana)))

    if min_eig_emp <= 1e-9:
        H_pd = H_emp + (1e-6 - min_eig_emp) * np.eye(len(u_inf))
    else:
        H_pd = H_emp

    diag_d = np.maximum(np.diag(H_pd), 1e-9)
    mu_lock = float(np.max(np.abs(H_pd @ delta_i) / kappa))
    lambda_lock = mu_lock / (1.0 + mu_lock)

    # Log-spaced mu grid covering [1e-2 * natural_slope, mu_lock] plus locking plateau
    if lambdas is None:
        iota_star = prob.iota(u_star)
        iota_inf = prob.iota(u_inf)
        sigma_inf = prob.sigma(u_inf)
        natural_slope = max((iota_star - iota_inf) / max(sigma_inf, 1e-12), 1e-8)

        mu_hi = max(mu_lock, 1e-6)
        mu_lo = max(min(1e-2 * natural_slope, 1e-2 * mu_hi), 1e-10)

        n_tail = min(6, max(2, n_points // 10))
        n_log = max(n_points - n_tail - 2, 5)
        mu_act = np.geomspace(mu_lo, mu_hi, n_log)
        mu_lock_tail = np.linspace(mu_hi * 1.02, mu_hi * 1.30, n_tail)
        mu_grid = np.concatenate([[0.0], mu_act, mu_lock_tail])
        lam_grid = np.concatenate([mu_grid / (1.0 + mu_grid), [1.0]])
    else:
        lam_grid = np.asarray(lambdas, dtype=float)

    # 1. Coupled weighted LASSO
    t0 = time.perf_counter()
    u_lasso, i_lasso, s_lasso, feas_lasso = [], [], [], []
    for lam in lam_grid:
        if lam >= 1.0 - 1e-12:
            u_c = u_star.copy()
        else:
            mu = lam / (1.0 - lam)
            d_c = solve_weighted_lasso(H_pd, delta_i, kappa, mu)
            u_c = u_star + d_c
        is_feas = bool(np.all(np.diff(np.concatenate([[0.0], u_c, [1.0]])) > 1e-9))
        if not is_feas:
            u_c = np.sort(np.clip(u_c, 1e-6, 1.0 - 1e-6))
        u_lasso.append(u_c)
        i_lasso.append(prob.iota(u_c))
        s_lasso.append(prob.sigma(u_c))
        feas_lasso.append(is_feas)
    rt_lasso = (time.perf_counter() - t0) * 1000.0

    # 2. Diagonal soft-thresholding (Proposition 4b)
    t0 = time.perf_counter()
    u_soft, i_soft, s_soft = [], [], []
    for lam in lam_grid:
        if lam >= 1.0 - 1e-12:
            u_c = u_star.copy()
        else:
            mu = lam / (1.0 - lam)
            d_c = np.sign(delta_i) * np.maximum(0.0, np.abs(delta_i) - mu * kappa / diag_d)
            u_c = u_star + d_c
        if not np.all(np.diff(np.concatenate([[0.0], u_c, [1.0]])) > 1e-9):
            u_c = np.sort(np.clip(u_c, 1e-6, 1.0 - 1e-6))
        u_soft.append(u_c)
        i_soft.append(prob.iota(u_c))
        s_soft.append(prob.sigma(u_c))
    rt_soft = (time.perf_counter() - t0) * 1000.0

    # 3. Affine segment P_bar in quantile space
    t0 = time.perf_counter()
    alphas = np.linspace(0.0, 1.0, len(lam_grid))
    u_aff, i_aff, s_aff = [], [], []
    for alpha in alphas:
        u_c = (1.0 - alpha) * u_inf + alpha * u_star
        u_aff.append(u_c)
        i_aff.append(prob.iota(u_c))
        s_aff.append(prob.sigma(u_c))
    rt_aff = (time.perf_counter() - t0) * 1000.0

    # 4. Equal-frequency naive baseline (u_r = r/N)
    N = len(u_inf) + 1
    u_eq = np.linspace(0.0, 1.0, N + 1)[1:-1]

    return {
        "diagnostics": {
            "min_hessian_eigval_emp": min_eig_emp,
            "min_hessian_eigval_ana": min_eig_ana,
            "in_local_box": prob.is_in_local_box(u_inf),
            "mu_lock": mu_lock,
            "lambda_lock": lambda_lock,
            "lasso_all_feasible": bool(all(feas_lasso)),
        },
        "lambdas": lam_grid,
        "lasso": {
            "u": np.array(u_lasso),
            "iota": np.array(i_lasso),
            "sigma": np.array(s_lasso),
            "runtime_ms": rt_lasso,
        },
        "soft_threshold": {
            "u": np.array(u_soft),
            "iota": np.array(i_soft),
            "sigma": np.array(s_soft),
            "runtime_ms": rt_soft,
        },
        "affine": {
            "alphas": alphas,
            "u": np.array(u_aff),
            "iota": np.array(i_aff),
            "sigma": np.array(s_aff),
            "runtime_ms": rt_aff,
        },
        "equal_freq": {
            "u": u_eq,
            "iota": prob.iota(u_eq),
            "sigma": prob.sigma(u_eq),
        },
    }
