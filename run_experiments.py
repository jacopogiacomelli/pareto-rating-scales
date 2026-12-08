"""End-to-end reproducible experiment runner for Scientific Reports submission.

Outputs clean CSV files in ./results/ ready for R/tikzDevice plotting and LaTeX tables.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from sklearn.metrics import roc_auc_score

from src.data_models import (
    build_policy_actions_from_t0,
    fit_scoring_models,
    load_taiwan_dataset,
    score_population,
    simulate_population_drift,
    split_dataset,
)
from src.metrics import evaluate_scale_oos, frontier_iota_gap, hypervolume_2d
from src.objectives import QuantileProblem
from src.solvers import (
    build_quantile_grid,
    compute_local_approximations,
    precompute_interval_costs,
    solve_pareto_dp,
    solve_scalarized_dp,
)


def make_adaptive_lambda_grid(
    iota_star: float,
    iota_inf: float,
    sigma_inf: float,
    mu_lock: float | None = None,
    n_points: int = 61,
) -> np.ndarray:
    """Build lambda grid in [0, 1] scaled to the trade-off range and locking threshold."""
    if mu_lock is not None and np.isfinite(mu_lock) and mu_lock > 1e-12:
        natural_slope = max((iota_star - iota_inf) / max(sigma_inf, 1e-12), 1e-8)
        mu_hi = max(mu_lock, 1e-6)
        mu_lo = max(min(1e-2 * natural_slope, 1e-2 * mu_hi), 1e-10)
        n_tail = min(6, max(2, n_points // 10))
        n_log = max(n_points - n_tail - 2, 5)
        mu_act = np.geomspace(mu_lo, mu_hi, n_log)
        mu_tail = np.linspace(mu_hi * 1.02, mu_hi * 1.30, n_tail)
        mu_grid = np.concatenate([[0.0], mu_act, mu_tail])
        lambdas = np.concatenate([mu_grid / (1.0 + mu_grid), [1.0]])
    else:
        ratio = max((iota_star - iota_inf) / max(sigma_inf, 1e-12), 1e-6)
        t_grid = np.linspace(0.0, 1.0, n_points)
        lambdas = (t_grid * ratio) / ((1.0 - t_grid) + t_grid * ratio)
        lambdas[0] = 0.0
        lambdas[-1] = 1.0
    return lambdas


def _pareto_delta_tol(K_val: int, sigma_inf: float) -> float:
    """Grid-dependent dominance tolerance keeping Algorithm 2 fast on fine grids."""
    if K_val <= 100:
        return 0.0
    if K_val <= 250:
        return 2.0e-4 * sigma_inf
    return 5.0e-4 * sigma_inf


def run_all(
    data_path: Path,
    out_dir: Path,
    seed: int = 42,
    n_bootstrap: int = 1000,
    k_grid_bench: tuple[int, ...] = (100, 250, 500),
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    print("1. Loading dataset and training group-blind models (LR and GBDT)...")
    df = load_taiwan_dataset(data_path)
    df_train, df_t0, df_t1_raw = split_dataset(df, seed=seed)
    models = fit_scoring_models(df_train, df_t0, seed=seed)

    drift_regimes = {
        "moderate": -0.65,
        "severe": -2.00,
    }
    drifted_dfs = {
        name: simulate_population_drift(df_t1_raw, eta=eta, seed=seed + idx)
        for idx, (name, eta) in enumerate(drift_regimes.items(), start=1)
    }

    diagnostics: Dict[str, object] = {
        "n_total": len(df),
        "n_train": len(df_train),
        "n_t0": len(df_t0),
        "n_t1": len(df_t1_raw),
        "default_rate_t0": float(df_t0["target"].mean()),
        "drift_regimes_eta": drift_regimes,
        "default_rates_t1": {k: float(v["target"].mean()) for k, v in drifted_dfs.items()},
        "models": {},
    }

    fig2_density_rows: List[dict] = []
    fig2_quantile_rows: List[dict] = []
    fig3_frontier_rows: List[dict] = []
    fig3_traj_rows: List[dict] = []
    fig4_oos_rows: List[dict] = []
    table1_rows: List[dict] = []
    table2_rows: List[dict] = []

    N_main = 8
    K_main = 250 if 250 in k_grid_bench else k_grid_bench[0]
    key_sigma_rel_targets = [0.0, 0.025, 0.05, 0.10, 0.15, 0.25, 1.0]

    for model_name, (pipe, pa, pb) in models.items():
        print(f"\n=== Processing scoring model: {model_name} ===")
        pop_t0 = score_population(df_t0, pipe, pa, pb)
        ar_cont_t0 = float(2.0 * roc_auc_score(pop_t0.default, pop_t0.p) - 1.0)
        prob_t0 = QuantileProblem(pop_t0)

        model_diag: Dict[str, object] = {
            "platt_a": pa,
            "platt_b": pb,
            "continuous_AR_t0": ar_cont_t0,
            "regimes": {},
        }

        # Precompute t0 optimal semantic systems (s_star, delta) for N in {6, 8, 12}
        t0_systems: Dict[int, tuple[np.ndarray, np.ndarray]] = {}
        xi_t0 = build_quantile_grid(K_main)
        C_iota_t0, _ = precompute_interval_costs(prob_t0, xi_t0, N=12, include_sigma=False)
        for N_val in (6, 8, 12):
            res_t0 = solve_scalarized_dp(prob_t0, xi_t0, C_iota_t0, None, N=N_val, lmbda=0.0, polish=True)
            s_star_N = prob_t0.quantile_to_score(res_t0["u"])
            delta_N = build_policy_actions_from_t0(pop_t0, s_star_N)
            t0_systems[N_val] = (s_star_N, delta_N)

        for regime_name, df_t1 in drifted_dfs.items():
            print(f"  -- Drift regime: {regime_name} (default rate = {df_t1['target'].mean():.3%})")
            pop_t1 = score_population(df_t1, pipe, pa, pb)
            ar_cont_t1 = float(2.0 * roc_auc_score(pop_t1.default, pop_t1.p) - 1.0)

            s_star, delta = t0_systems[N_main]
            prob_t1 = QuantileProblem(pop_t1, s_star=s_star, delta=delta)
            xi_main = build_quantile_grid(K_main, prob_t1.u_star)
            C_iota_m, C_sigma_m = precompute_interval_costs(prob_t1, xi_main, N=N_main, include_sigma=True)

            # Solve extreme informative optimum u^i (lambda = 0)
            res_inf = solve_scalarized_dp(prob_t1, xi_main, C_iota_m, C_sigma_m, N=N_main, lmbda=0.0, polish=True)
            u_inf = res_inf["u"]
            iota_inf = float(res_inf["iota"])
            sigma_inf = float(res_inf["sigma"])
            iota_star = prob_t1.iota(prob_t1.u_star)

            # Export Figure 2 data (density shift + quantile curves)
            z_lo = float(min(np.percentile(pop_t0.z, 0.5), np.percentile(pop_t1.z, 0.5)))
            z_hi = float(max(np.percentile(pop_t0.z, 99.5), np.percentile(pop_t1.z, 99.5)))
            z_eval = np.linspace(z_lo, z_hi, 300)
            kde_t0 = gaussian_kde(pop_t0.z)(z_eval)
            kde_t1 = gaussian_kde(pop_t1.z)(z_eval)
            d_z = delta[np.searchsorted(s_star, z_eval, side="left")]
            for zv, r0, r1, dv in zip(z_eval, kde_t0, kde_t1, d_z):
                fig2_density_rows.append(
                    {
                        "model": model_name,
                        "drift_regime": regime_name,
                        "z": float(zv),
                        "rho_t0": float(r0),
                        "rho_t1": float(r1),
                        "d_s_star": float(dv),
                    }
                )

            u_eval = np.linspace(0.002, 0.998, 250)
            p_u_t0 = pop_t0.p_of_z(prob_t0.quantile_to_score(u_eval))
            p_u_t1 = pop_t1.p_of_z(prob_t1.quantile_to_score(u_eval))
            d_u_t1 = delta[np.searchsorted(prob_t1.u_star, u_eval, side="left")]
            for uv, p0v, p1v, duv in zip(u_eval, p_u_t0, p_u_t1, d_u_t1):
                fig2_quantile_rows.append(
                    {
                        "model": model_name,
                        "drift_regime": regime_name,
                        "u": float(uv),
                        "p_hat_t0": float(p0v),
                        "p_hat_t1": float(p1v),
                        "d_hat_u_star": float(duv),
                    }
                )

            # 1. Local approximations (Proposition 4) first to obtain natural mu_lock grid
            approx = compute_local_approximations(prob_t1, u_inf, n_points=61)
            lambdas = approx["lambdas"]

            # 2. Exact Bi-Objective Pareto DP (Algorithm 2) on K_main
            pareto_res = solve_pareto_dp(
                prob_t1,
                xi_main,
                C_iota_m,
                C_sigma_m,
                N=N_main,
                delta_tol=_pareto_delta_tol(K_main, sigma_inf),
            )
            pareto_u_arr = pareto_res["u_front"]
            pareto_i_arr = pareto_res["iota"]
            pareto_s_arr = pareto_res["sigma"]
            sigma_inf_pareto = float(np.max(pareto_s_arr))

            for idx_p in range(len(pareto_i_arr)):
                sr = float(pareto_s_arr[idx_p] / max(sigma_inf_pareto, 1e-12))
                fig3_frontier_rows.append(
                    {
                        "model": model_name,
                        "drift_regime": regime_name,
                        "method": "pareto_dp",
                        "param": np.nan,
                        "iota": float(pareto_i_arr[idx_p]),
                        "sigma": float(pareto_s_arr[idx_p]),
                        "sigma_rel": sr,
                        "is_unsupported": bool(pareto_res["is_unsupported"][idx_p]),
                    }
                )
                row_tp = {
                    "model": model_name,
                    "drift_regime": regime_name,
                    "method": "pareto_dp",
                    "lambda": np.nan,
                    "sigma_rel": sr,
                }
                y_cur = prob_t1.quantile_to_score(pareto_u_arr[idx_p])
                for idx_r in range(N_main - 1):
                    row_tp[f"u_{idx_r+1}"] = float(pareto_u_arr[idx_p, idx_r])
                    row_tp[f"y_{idx_r+1}"] = float(y_cur[idx_r])
                fig3_traj_rows.append(row_tp)

            # 3. Exact Scalarized DP + Nelder-Mead polishing (Algorithm 1)
            scal_u_list, scal_i_list, scal_s_list = [], [], []
            for lam in lambdas:
                r_s = solve_scalarized_dp(
                    prob_t1, xi_main, C_iota_m, C_sigma_m, N=N_main, lmbda=float(lam), polish=True
                )
                scal_u_list.append(r_s["u"])
                scal_i_list.append(r_s["iota"])
                scal_s_list.append(r_s["sigma"])
                sr = float(r_s["sigma"] / max(sigma_inf, 1e-12))
                fig3_frontier_rows.append(
                    {
                        "model": model_name,
                        "drift_regime": regime_name,
                        "method": "scalarized_dp",
                        "param": float(lam),
                        "iota": float(r_s["iota"]),
                        "sigma": float(r_s["sigma"]),
                        "sigma_rel": sr,
                        "is_unsupported": False,
                    }
                )
                row_traj = {
                    "model": model_name,
                    "drift_regime": regime_name,
                    "method": "scalarized_dp",
                    "lambda": float(lam),
                    "sigma_rel": sr,
                }
                y_cur = prob_t1.quantile_to_score(r_s["u"])
                for idx_r in range(N_main - 1):
                    row_traj[f"u_{idx_r+1}"] = float(r_s["u"][idx_r])
                    row_traj[f"y_{idx_r+1}"] = float(y_cur[idx_r])
                fig3_traj_rows.append(row_traj)

            scal_u_arr = np.array(scal_u_list)
            scal_s_arr = np.array(scal_s_list)

            # Export Local Approximations to Fig. 3 CSVs
            for m_key in ("lasso", "soft_threshold", "affine"):
                params = approx["affine"]["alphas"] if m_key == "affine" else lambdas
                for p_val, u_vec, iv, sv in zip(
                    params, approx[m_key]["u"], approx[m_key]["iota"], approx[m_key]["sigma"]
                ):
                    sr = float(sv / max(sigma_inf, 1e-12))
                    fig3_frontier_rows.append(
                        {
                            "model": model_name,
                            "drift_regime": regime_name,
                            "method": m_key,
                            "param": float(p_val),
                            "iota": float(iv),
                            "sigma": float(sv),
                            "sigma_rel": sr,
                            "is_unsupported": False,
                        }
                    )
                    row_t = {
                        "model": model_name,
                        "drift_regime": regime_name,
                        "method": m_key,
                        "lambda": float(p_val),
                        "sigma_rel": sr,
                    }
                    y_c = prob_t1.quantile_to_score(u_vec)
                    for idx_r in range(N_main - 1):
                        row_t[f"u_{idx_r+1}"] = float(u_vec[idx_r])
                        row_t[f"y_{idx_r+1}"] = float(y_c[idx_r])
                    fig3_traj_rows.append(row_t)

            eq = approx["equal_freq"]
            fig3_frontier_rows.append(
                {
                    "model": model_name,
                    "drift_regime": regime_name,
                    "method": "equal_freq",
                    "param": np.nan,
                    "iota": float(eq["iota"]),
                    "sigma": float(eq["sigma"]),
                    "sigma_rel": float(eq["sigma"] / max(sigma_inf, 1e-12)),
                    "is_unsupported": False,
                }
            )

            # 4. Out-of-sample evaluation (Figure 4 & Table 2)
            # Primary exact reference is pareto_dp (covers unsupported non-convex regions smoothly)
            eval_grid = np.linspace(0.0, 1.0, 21)
            for m_label, u_arr, s_arr, s_denom in (
                ("pareto_dp", pareto_u_arr, pareto_s_arr, sigma_inf_pareto),
                ("lasso", approx["lasso"]["u"], approx["lasso"]["sigma"], sigma_inf),
                ("affine", approx["affine"]["u"], approx["affine"]["sigma"], sigma_inf),
            ):
                s_rel_arr = s_arr / max(s_denom, 1e-12)
                used_indices = []
                for target_sr in eval_grid:
                    idx_near = int(np.argmin(np.abs(s_rel_arr - target_sr)))
                    if idx_near in used_indices:
                        continue
                    used_indices.append(idx_near)
                    oos = evaluate_scale_oos(prob_t1, u_arr[idx_near], n_bootstrap=n_bootstrap, seed=seed)
                    fig4_oos_rows.append(
                        {
                            "model": model_name,
                            "drift_regime": regime_name,
                            "method": m_label,
                            "sigma_rel": float(oos["sigma"] / max(s_denom, 1e-12)),
                            **oos,
                        }
                    )

            # Table 2: exact operating points closest to key sigma_rel targets
            for target_sr in key_sigma_rel_targets:
                for m_label, u_arr, s_arr, s_denom in (
                    ("pareto_dp", pareto_u_arr, pareto_s_arr, sigma_inf_pareto),
                    ("scalarized_dp", scal_u_arr, scal_s_arr, sigma_inf),
                    ("lasso", approx["lasso"]["u"], approx["lasso"]["sigma"], sigma_inf),
                    ("affine", approx["affine"]["u"], approx["affine"]["sigma"], sigma_inf),
                ):
                    s_rel_arr = s_arr / max(s_denom, 1e-12)
                    idx_near = int(np.argmin(np.abs(s_rel_arr - target_sr)))
                    oos = evaluate_scale_oos(prob_t1, u_arr[idx_near], n_bootstrap=n_bootstrap, seed=seed)
                    table2_rows.append(
                        {
                            "model": model_name,
                            "drift_regime": regime_name,
                            "method": m_label,
                            "target_sigma_rel": float(target_sr),
                            "actual_sigma_rel": float(oos["sigma"] / max(s_denom, 1e-12)),
                            **oos,
                        }
                    )

            # 5. Table 1: Fair apples-to-apples grid benchmark across N in {6, 8, 12} & K
            for N_val in (6, 8, 12):
                s_star_N, delta_N = t0_systems[N_val]
                prob_N = QuantileProblem(pop_t1, s_star=s_star_N, delta=delta_N)
                iota_star_N = prob_N.iota(prob_N.u_star)

                for K_val in k_grid_bench:
                    xi_K = build_quantile_grid(K_val, prob_N.u_star)
                    C_i_K, C_s_K = precompute_interval_costs(prob_N, xi_K, N=N_val, include_sigma=True)

                    r0_grid = solve_scalarized_dp(prob_N, xi_K, C_i_K, C_s_K, N=N_val, lmbda=0.0, polish=False)
                    sigma_inf_grid = float(r0_grid["sigma"])
                    iota_inf_grid = float(r0_grid["iota"])

                    d_tol = _pareto_delta_tol(K_val, sigma_inf_grid)
                    p_res = solve_pareto_dp(prob_N, xi_K, C_i_K, C_s_K, N=N_val, delta_tol=d_tol)

                    ref_iota = iota_star_N + 0.01 * max(iota_star_N - iota_inf_grid, 1e-6)
                    ref_sigma = max(sigma_inf_grid, float(np.max(p_res["sigma"]))) * 1.01
                    hv_p = hypervolume_2d(p_res["iota"], p_res["sigma"], ref_iota, ref_sigma)

                    table1_rows.append(
                        {
                            "model": model_name,
                            "drift_regime": regime_name,
                            "N": N_val,
                            "K": K_val,
                            "method": "pareto_dp",
                            "delta_tol_rel": d_tol / max(sigma_inf_grid, 1e-12),
                            "runtime_ms": float(p_res["runtime_ms"]),
                            "n_points": int(len(p_res["iota"])),
                            "n_unsupported": int(np.sum(p_res["is_unsupported"])),
                            "max_iota_gap": 0.0,
                            "mean_iota_gap": 0.0,
                            "hv_ratio": 1.0,
                        }
                    )

                    # Fair grid-level Scalarized DP (polish=False -> guaranteed hv_ratio <= 1.0)
                    lam_bench = make_adaptive_lambda_grid(iota_star_N, iota_inf_grid, sigma_inf_grid, n_points=31)
                    t_sc = time.perf_counter()
                    sc_i, sc_s = [], []
                    for lv in lam_bench:
                        rs = solve_scalarized_dp(prob_N, xi_K, C_i_K, C_s_K, N=N_val, lmbda=float(lv), polish=False)
                        sc_i.append(rs["iota"])
                        sc_s.append(rs["sigma"])
                    rt_sc = (time.perf_counter() - t_sc) * 1000.0
                    sc_i_arr, sc_s_arr = np.array(sc_i), np.array(sc_s)
                    hv_sc = hypervolume_2d(sc_i_arr, sc_s_arr, ref_iota, ref_sigma)
                    mg_sc, ag_sc = frontier_iota_gap(sc_i_arr, sc_s_arr, p_res["iota"], p_res["sigma"])

                    table1_rows.append(
                        {
                            "model": model_name,
                            "drift_regime": regime_name,
                            "N": N_val,
                            "K": K_val,
                            "method": "scalarized_dp_grid",
                            "delta_tol_rel": 0.0,
                            "runtime_ms": float(rt_sc),
                            "n_points": int(len(lam_bench)),
                            "n_unsupported": 0,
                            "max_iota_gap": mg_sc,
                            "mean_iota_gap": ag_sc,
                            "hv_ratio": float(hv_sc / hv_p) if hv_p > 0 else np.nan,
                        }
                    )

                    # At K = K_main, also benchmark continuous polishing & local approximations (Prop. 4)
                    if K_val == K_main:
                        r0_pol = solve_scalarized_dp(prob_N, xi_K, C_i_K, C_s_K, N=N_val, lmbda=0.0, polish=True)
                        ap_N = compute_local_approximations(prob_N, r0_pol["u"], n_points=31)
                        lam_pol = ap_N["lambdas"]

                        t_sp = time.perf_counter()
                        sp_i, sp_s = [], []
                        for lv in lam_pol:
                            rs = solve_scalarized_dp(prob_N, xi_K, C_i_K, C_s_K, N=N_val, lmbda=float(lv), polish=True)
                            sp_i.append(rs["iota"])
                            sp_s.append(rs["sigma"])
                        rt_sp = (time.perf_counter() - t_sp) * 1000.0
                        sp_i_arr, sp_s_arr = np.array(sp_i), np.array(sp_s)
                        hv_sp = hypervolume_2d(sp_i_arr, sp_s_arr, ref_iota, ref_sigma)
                        mg_sp, ag_sp = frontier_iota_gap(sp_i_arr, sp_s_arr, p_res["iota"], p_res["sigma"])

                        table1_rows.append(
                            {
                                "model": model_name,
                                "drift_regime": regime_name,
                                "N": N_val,
                                "K": K_val,
                                "method": "scalarized_dp_polished",
                                "delta_tol_rel": 0.0,
                                "runtime_ms": float(rt_sp),
                                "n_points": int(len(lam_pol)),
                                "n_unsupported": 0,
                                "max_iota_gap": mg_sp,
                                "mean_iota_gap": ag_sp,
                                "hv_ratio": float(hv_sp / hv_p) if hv_p > 0 else np.nan,
                            }
                        )

                        for mk in ("lasso", "soft_threshold", "affine"):
                            ap_i = ap_N[mk]["iota"]
                            ap_s = ap_N[mk]["sigma"]
                            mg, ag = frontier_iota_gap(ap_i, ap_s, p_res["iota"], p_res["sigma"])
                            hv_ap = hypervolume_2d(ap_i, ap_s, ref_iota, ref_sigma)
                            table1_rows.append(
                                {
                                    "model": model_name,
                                    "drift_regime": regime_name,
                                    "N": N_val,
                                    "K": K_val,
                                    "method": mk,
                                    "delta_tol_rel": np.nan,
                                    "runtime_ms": float(r0_pol["runtime_ms"] + ap_N[mk]["runtime_ms"]),
                                    "n_points": int(len(ap_i)),
                                    "n_unsupported": 0,
                                    "max_iota_gap": mg,
                                    "mean_iota_gap": ag,
                                    "hv_ratio": float(hv_ap / hv_p) if hv_p > 0 else np.nan,
                                }
                            )

            model_diag["regimes"][regime_name] = {
                "continuous_AR_t1": ar_cont_t1,
                "iota_s_star": float(iota_star),
                "iota_u_inf": float(iota_inf),
                "sigma_u_inf": float(sigma_inf),
                "u_star": prob_t1.u_star.tolist(),
                "u_inf": u_inf.tolist(),
                "delta": delta.tolist(),
                "kappa": prob_t1.kappa.tolist(),
                "pareto_dp_points": int(len(pareto_i_arr)),
                "pareto_dp_unsupported": int(np.sum(pareto_res["is_unsupported"])),
                **approx["diagnostics"],
            }

        diagnostics["models"][model_name] = model_diag

    pd.DataFrame(fig2_density_rows).to_csv(out_dir / "fig2_population_drift.csv", index=False)
    pd.DataFrame(fig2_quantile_rows).to_csv(out_dir / "fig2_quantile_curves.csv", index=False)
    pd.DataFrame(fig3_frontier_rows).to_csv(out_dir / "fig3_pareto_frontiers.csv", index=False)
    pd.DataFrame(fig3_traj_rows).to_csv(out_dir / "fig3_threshold_trajectories.csv", index=False)
    pd.DataFrame(fig4_oos_rows).to_csv(out_dir / "fig4_oos_metrics_along_frontier.csv", index=False)
    pd.DataFrame(table1_rows).to_csv(out_dir / "table1_computational_benchmark.csv", index=False)
    pd.DataFrame(table2_rows).to_csv(out_dir / "table2_key_operating_points.csv", index=False)

    with open(out_dir / "summary_diagnostics.json", "w", encoding="utf-8") as f:
        json.dump(diagnostics, f, indent=2)

    print(f"\nDone. All CSV outputs and diagnostics written to: {out_dir.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Pareto rating scale experiments.")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/default of credit card clients.xls"),
        help="Path to Taiwan Credit Card Default dataset (.xls, .xlsx, or .csv).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results"),
        help="Output directory for CSV files and diagnostics.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Global random seed.")
    parser.add_argument("--bootstrap", type=int, default=1000, help="Bootstrap replicates for AP/VP CIs.")
    args = parser.parse_args()

    run_all(data_path=args.data, out_dir=args.out, seed=args.seed, n_bootstrap=args.bootstrap)
