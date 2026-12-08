# Pareto-Optimal Rating Scales for Scoring-Based Decision Systems under Population Drift

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

Reference Python implementation and reproducible benchmark suite accompanying the manuscript:

> **Giacomelli, J.** *Pareto-optimal rating scales for scoring-based decision systems under population drift.*

## Overview

This repository provides deterministic algorithms and analytical approximations to update ordinal rating scales when the score distribution of an evaluated population shifts over time, balancing **Kullback-Leibler discretization fidelity** ($\hat{\iota}$) against **population-weighted policy misalignment** ($\hat{\sigma}$):

1. **Quantile-space exact $O(1)$ interval evaluation (`src/objectives.py`):** Exact empirical prefix-sum representation of informational cross-entropy and semantic policy misalignment, alongside tridiagonal finite-difference and analytical KDE Hessians (Propositions 1-2).
2. **Layered-DAG Dynamic Programming solvers (`src/solvers.py`):**
   - *Algorithm 1 (`solve_scalarized_dp`):* Exact $O(N K^2)$ single-objective / linear-scalarized dynamic programming with unconstrained simplex log-ratio Nelder-Mead continuous refinement.
   - *Algorithm 2 (`solve_pareto_dp`):* Bi-objective Pareto dynamic programming on the layered quantile DAG recovering both supported and non-convex (unsupported) discrete Pareto-optimal rating scales (Proposition 3).
   - *Local quadratic-$\ell_1$ approximations (`compute_local_approximations`):* Cyclic coordinate-descent solver for the coupled weighted LASSO, decoupled closed-form soft-thresholding, and quantile affine interpolation $\overline{\mathcal{P}}$ (Proposition 4).
3. **Group-blind credit-risk pipelines and drift simulation (`src/data_models.py`):** Stratified 50/25/25 split, group-blind Logistic Regression (LR) and Histogram Gradient Boosted Decision Trees (GBDT) excluding `SEX` and `LIMIT_BAL`, monotone Platt calibration, log-linear baseline credit-limit policy calibration, and controlled exponential-tilting covariate shifts.
4. **Out-of-sample risk, economic, and fairness auditing (`src/metrics.py`):** Ordinal Accuracy Ratio (`AR`), Exposure-Weighted Default Rate (`EWDR`), Relative Credit Volume (`RCV`), relative Acceptance Parity (`AP`) and Value Parity (`VP`) with 1,000 gender-stratified bootstrap confidence intervals, two-sided Fisher's exact tests, Welch's $t$-tests, and exact 2D dominated hypervolume (`HV`).

## Repository Structure

    pareto-rating-scales/
    ├── README.md
    ├── requirements.txt
    ├── LICENSE
    ├── run_experiments.py          # End-to-end experiment runner generating all CSVs & JSON diagnostics
    ├── src/
    │   ├── __init__.py
    │   ├── data_models.py          # Dataset loading, group-blind LR/GBDT models, covariate-shift tilting
    │   ├── objectives.py           # Quantile-space objectives, O(1) prefix sums, tridiagonal Hessians
    │   ├── solvers.py              # Algorithms 1 & 2 (layered-DAG DP) and Proposition 4 LASSO solvers
    │   └── metrics.py              # Out-of-sample risk/economic metrics, fairness bootstrap CIs, 2D HV
    ├── data/                       # Place UCI Taiwan Credit Card Default dataset here
    └── results/                    # Precomputed CSV outputs and summary_diagnostics.json

## Installation

Create a clean Python environment (Python 3.10 or newer recommended) and install the required packages:

    pip install -r requirements.txt

## Dataset Setup

Download the public **Default of Credit Card Clients** dataset from the UCI Machine Learning Repository:

- **Source:** Yeh, I.-C. (2009), UCI Machine Learning Repository, DOI: `10.24432/C55S3H` (https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients), licensed under CC BY 4.0.
- Place the file `default of credit card clients.xls` (or `.xlsx` / `.csv`) inside the `./data/` directory.

## Reproducing All Tables and Figure Datasets

Run the end-to-end experiment script from the repository root:

    python run_experiments.py --data "data/default of credit card clients.xls" --out results --seed 42 --bootstrap 1000

All random operations (stratified data splits, model training, covariate-shift resampling, and stratified bootstrap confidence intervals) use fixed deterministic seeds (`seed = 42`). Execution produces the following files inside `./results/`:

- `fig2_population_drift.csv` and `fig2_quantile_curves.csv` (Figure 2 score-space and quantile-space drift profiles)
- `fig3_pareto_frontiers.csv` (Figure 3 objective-space Pareto frontiers across all solvers)
- `fig3_threshold_trajectories.csv` (Figure 4 threshold trajectories in quantile and score coordinates)
- `fig4_oos_metrics_along_frontier.csv` (Figures 5-6 out-of-sample `AR`, `EWDR`, `AP`, and `VP` trajectories with 95% bootstrap CIs)
- `table1_computational_benchmark.csv` (Table 1 runtime and relative hypervolume benchmark across $N \in \{6, 8, 12\}$ and $K \in \{100, 250, 500\}$)
- `table2_key_operating_points.csv` (Table 2 out-of-sample performance, credit volume, and fairness audit at key operating points)
- `summary_diagnostics.json` (Model calibration parameters, Hessian eigenvalues, local-box checks, and threshold-locking thresholds $\lambda_{\mathrm{lock}}$)

## License

This software is released under the **MIT License** (see `LICENSE`).