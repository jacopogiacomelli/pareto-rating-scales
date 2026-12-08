"""Data loading, group-blind preprocessing, scoring models, and drift simulation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, SplineTransformer, StandardScaler


@dataclass
class PopulationData:
    """Container for an evaluated population (t0 or drifted t1)."""

    z: np.ndarray          # continuous risk score (higher = riskier)
    p: np.ndarray          # calibrated conditional PD p(z) in (0, 1)
    default: np.ndarray    # binary realized default indicator {0, 1}
    sex: np.ndarray        # exogenous gender label ('F' or 'M') for fairness audit
    limit_bal: np.ndarray  # historical credit limit (exogenous to F)
    platt_a: float         # slope a > 0 in p(z) = expit(a*z + b)
    platt_b: float         # intercept b in p(z) = expit(a*z + b)

    def p_of_z(self, z_val: np.ndarray) -> np.ndarray:
        return expit(self.platt_a * np.asarray(z_val, dtype=float) + self.platt_b)

    def dp_dz(self, z_val: np.ndarray) -> np.ndarray:
        pv = self.p_of_z(z_val)
        return self.platt_a * pv * (1.0 - pv)


def load_taiwan_dataset(data_path: str | Path) -> pd.DataFrame:
    """Load the UCI Taiwan Credit Card Default dataset (.xls, .xlsx, or .csv)."""
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. Download the Taiwan Credit Card Default "
            "dataset (DOI: 10.24432/C55S3H) and place it in ./data/."
        )

    suffix = path.suffix.lower()
    if suffix in {".xls", ".xlsx"}:
        raw = pd.read_excel(path, header=0)
        if "LIMIT_BAL" not in raw.columns:
            raw = pd.read_excel(path, header=1)
    else:
        raw = pd.read_csv(path)

    df = raw.copy()
    df.columns = [str(c).strip() for c in df.columns]

    # Harmonize target column name across UCI / Kaggle / custom CSV variants
    target_candidates = [
        "default payment next month",
        "default.payment.next.month",
        "default_payment_next_month",
        "target",
        "Y",
    ]
    target_col = next((c for c in target_candidates if c in df.columns), None)
    if target_col is None:
        raise ValueError(f"Could not locate target column in {list(df.columns)}")
    df = df.rename(columns={target_col: "target"})

    # Standardize known UCI anomaly codes in EDUCATION and MARRIAGE
    if "EDUCATION" in df.columns:
        df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4}).astype(int)
    if "MARRIAGE" in df.columns:
        df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3}).astype(int)

    # Ensure required exogenous audit columns exist
    for req in ("LIMIT_BAL", "SEX", "target"):
        if req not in df.columns:
            raise ValueError(f"Missing required column '{req}' in dataset.")

    df["target"] = df["target"].astype(int)
    df["SEX_LABEL"] = np.where(df["SEX"].astype(int) == 2, "F", "M")
    return df


def split_dataset(
    df: pd.DataFrame, seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified 50% train / 25% baseline (t0) / 25% evaluation (t1) split."""
    df_train, df_temp = train_test_split(
        df, test_size=0.50, stratify=df["target"], random_state=seed
    )
    df_t0, df_t1 = train_test_split(
        df_temp, test_size=0.50, stratify=df_temp["target"], random_state=seed
    )
    return (
        df_train.reset_index(drop=True),
        df_t0.reset_index(drop=True),
        df_t1.reset_index(drop=True),
    )


def get_feature_columns(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """Return raw numeric and categorical predictors, excluding ID, SEX, LIMIT_BAL, target."""
    excluded = {"ID", "SEX", "SEX_LABEL", "LIMIT_BAL", "target"}
    cat_cols = [c for c in ("EDUCATION", "MARRIAGE") if c in df.columns]
    num_cols = [c for c in df.columns if c not in excluded and c not in cat_cols]
    return num_cols, cat_cols


def _signed_log1p(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=float)
    return np.sign(a) * np.log1p(np.abs(a))


def _engineer_lr_features(X: pd.DataFrame) -> pd.DataFrame:
    """Standard textbook tabular feature encoding for linear credit scoring (no LIMIT_BAL, no SEX).

    1. Repayment status codes (PAY_0..PAY_6) are qualitative/ordinal states (-2: inactive,
       -1: paid in full, 0: revolving, >=1: months past due) with non-monotonic default rates.
       We cap rare severe tails (>=3 -> 3) so they can be properly one-hot encoded, and add
       standard delinquency summaries (count of delayed months, severe delays, max delay).
    2. Heavy-tailed monetary columns (BILL_AMT*, PAY_AMT*) are transformed via signed log1p,
       augmented with zero-payment/zero-bill indicators and log payment-to-bill ratios.
    """
    out = pd.DataFrame(index=X.index)

    pay_cols = [c for c in X.columns if c.startswith("PAY_") and not c.startswith("PAY_AMT")]
    bill_cols = [c for c in X.columns if c.startswith("BILL_AMT")]
    pamt_cols = [c for c in X.columns if c.startswith("PAY_AMT")]

    # Pass through demographics (EDUCATION, MARRIAGE, AGE) and any other non-monetary columns
    handled = set(pay_cols + bill_cols + pamt_cols)
    for col in X.columns:
        if col not in handled:
            out[col] = X[col].values

    # 1. Categorical-ready capped repayment status + delinquency summaries
    if pay_cols:
        pay_mat = X[pay_cols].to_numpy(dtype=float)
        for col in pay_cols:
            out[f"{col}_CAT"] = np.clip(X[col].to_numpy(dtype=int), -2, 3)
        out["N_DELAY_1"] = np.sum(pay_mat >= 1, axis=1).astype(float)
        out["N_DELAY_2"] = np.sum(pay_mat >= 2, axis=1).astype(float)
        out["N_REVOLVING"] = np.sum(pay_mat == 0, axis=1).astype(float)
        out["MAX_DELAY"] = np.clip(np.max(np.maximum(pay_mat, 0.0), axis=1), 0.0, 6.0)
        out["MEAN_DELAY_POS"] = np.mean(np.maximum(pay_mat, 0.0), axis=1)

    # 2. Signed-log monetary amounts + zero flags
    if bill_cols:
        bill_mat = X[bill_cols].to_numpy(dtype=float)
        for col in bill_cols:
            vals = X[col].to_numpy(dtype=float)
            out[f"{col}_SLOG"] = _signed_log1p(vals)
        out["N_ZERO_BILL"] = np.sum(bill_mat <= 0.0, axis=1).astype(float)
        out["TOTAL_BILL_SLOG"] = _signed_log1p(np.sum(np.maximum(bill_mat, 0.0), axis=1))
        if len(bill_cols) >= 2:
            out["BILL_TREND_SLOG"] = _signed_log1p(bill_mat[:, 0] - bill_mat[:, -1])

    if pamt_cols:
        pamt_mat = X[pamt_cols].to_numpy(dtype=float)
        for col in pamt_cols:
            vals = X[col].to_numpy(dtype=float)
            out[f"{col}_SLOG"] = _signed_log1p(vals)
            out[f"{col}_ZERO"] = (vals <= 0.0).astype(float)
        out["N_ZERO_PAY"] = np.sum(pamt_mat <= 0.0, axis=1).astype(float)
        out["TOTAL_PAY_SLOG"] = _signed_log1p(np.sum(np.maximum(pamt_mat, 0.0), axis=1))

    # 3. Payment-to-bill ratios (strictly independent of LIMIT_BAL)
    if bill_cols and pamt_cols:
        n_pairs = min(len(bill_cols), len(pamt_cols))
        for k in range(n_pairs):
            b_pos = np.maximum(X[bill_cols[k]].to_numpy(dtype=float), 0.0)
            p_pos = np.maximum(X[pamt_cols[k]].to_numpy(dtype=float), 0.0)
            out[f"LOG_PAY_BILL_RATIO_{k+1}"] = np.log1p(p_pos) - np.log1p(b_pos)
        tot_b = np.sum(np.maximum(X[bill_cols].to_numpy(dtype=float), 0.0), axis=1)
        tot_p = np.sum(np.maximum(X[pamt_cols].to_numpy(dtype=float), 0.0), axis=1)
        out["LOG_TOTAL_PAY_BILL_RATIO"] = np.log1p(tot_p) - np.log1p(tot_b)

    return out


def fit_scoring_models(
    df_train: pd.DataFrame,
    df_t0: pd.DataFrame,
    seed: int = 42,
) -> Dict[str, Tuple[Pipeline, float, float]]:
    """Train Logistic Regression (properly encoded) and GBDT on train set; Platt-calibrate on t0."""
    num_cols, cat_cols = get_feature_columns(df_train)
    feature_cols = num_cols + cat_cols

    X_train = df_train[feature_cols]
    y_train = df_train["target"].values
    X_t0 = df_t0[feature_cols]
    y_t0 = df_t0["target"].values

    # --- 1. Logistic Regression with standard textbook credit-scoring encoding ---
    sample_eng = _engineer_lr_features(X_train.iloc[:5])
    lr_cat_cols = [
        c for c in sample_eng.columns
        if c in ("EDUCATION", "MARRIAGE") or c.endswith("_CAT")
    ]
    lr_age_cols = [c for c in ("AGE",) if c in sample_eng.columns]
    lr_num_cols = [
        c for c in sample_eng.columns
        if c not in lr_cat_cols and c not in lr_age_cols
    ]

    lr_transformers = [
        ("num", StandardScaler(), lr_num_cols),
        (
            "cat",
            OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
            lr_cat_cols,
        ),
    ]
    if lr_age_cols:
        lr_transformers.append(
            (
                "age_spline",
                Pipeline(
                    [
                        ("spline", SplineTransformer(n_knots=4, degree=2, include_bias=False)),
                        ("scale", StandardScaler()),
                    ]
                ),
                lr_age_cols,
            )
        )

    lr_pipe = Pipeline(
        [
            ("eng", FunctionTransformer(_engineer_lr_features, validate=False)),
            ("prep", ColumnTransformer(transformers=lr_transformers)),
            (
                "clf",
                LogisticRegressionCV(
                    Cs=np.logspace(-3, 1, 13),
                    cv=5,
                    scoring="roc_auc",
                    max_iter=2000,
                    solver="lbfgs",
                    random_state=seed,
                ),
            ),
        ]
    )
    lr_pipe.fit(X_train, y_train)

    # --- 2. Gradient Boosted Decision Trees (natively handles raw ordinal/skewed predictors) ---
    gbdt_prep = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            (
                "cat",
                OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
                cat_cols,
            ),
        ]
    )
    gbdt_pipe = Pipeline(
        [
            ("prep", gbdt_prep),
            (
                "clf",
                HistGradientBoostingClassifier(
                    max_iter=200,
                    max_depth=5,
                    learning_rate=0.05,
                    min_samples_leaf=50,
                    l2_regularization=1.0,
                    random_state=seed,
                ),
            ),
        ]
    )
    gbdt_pipe.fit(X_train, y_train)

    # --- 3. Monotone C^1 Platt calibration on t0 for both models ---
    models: Dict[str, Tuple[Pipeline, float, float]] = {}
    for name, pipe in (("LR", lr_pipe), ("GBDT", gbdt_pipe)):
        z_t0 = pipe.decision_function(X_t0)
        platt = LogisticRegression(C=1e6, solver="lbfgs")
        platt.fit(z_t0.reshape(-1, 1), y_t0)
        a = float(platt.coef_[0, 0])
        b = float(platt.intercept_[0])
        if a <= 0.0:
            raise RuntimeError(f"Platt slope for {name} is non-positive: {a}")
        models[name] = (pipe, a, b)

    return models


def score_population(
    df: pd.DataFrame,
    pipe: Pipeline,
    platt_a: float,
    platt_b: float,
) -> PopulationData:
    """Apply a calibrated model to a DataFrame and return a PopulationData object."""
    num_cols, cat_cols = get_feature_columns(df)
    z = pipe.decision_function(df[num_cols + cat_cols]).astype(float)
    p = expit(platt_a * z + platt_b)
    return PopulationData(
        z=z,
        p=p,
        default=df["target"].values.astype(int),
        sex=df["SEX_LABEL"].values.astype(str),
        limit_bal=df["LIMIT_BAL"].values.astype(float),
        platt_a=platt_a,
        platt_b=platt_b,
    )


def simulate_population_drift(
    df_t1: pd.DataFrame,
    eta: float,
    seed: int = 42,
) -> pd.DataFrame:
    """Deterministic covariate-shift resampling driven by observable repayment & utilization stress.

    - eta > 0: cyclical deterioration (tilts toward delinquent / high-utilization accounts).
    - eta < 0: flight-to-quality / underwriting tightening (compresses portfolio into prime accounts).
    """
    if eta == 0.0:
        return df_t1.copy().reset_index(drop=True)

    pay_cols = [c for c in df_t1.columns if c.startswith("PAY_") and not c.startswith("PAY_AMT")]
    n_delay_6m = np.sum(df_t1[pay_cols].to_numpy(dtype=float) >= 1, axis=1)
    util = np.clip(
        df_t1["BILL_AMT1"].values / np.maximum(df_t1["LIMIT_BAL"].values, 1.0),
        0.0,
        2.0,
    )
    stress_index = 0.5 * n_delay_6m + 0.5 * util
    log_w = eta * (stress_index - np.mean(stress_index))
    log_w -= np.max(log_w)
    weights = np.exp(log_w)
    weights /= np.sum(weights)

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(df_t1), size=len(df_t1), replace=True, p=weights)
    return df_t1.iloc[idx].reset_index(drop=True)


def build_policy_actions_from_t0(
    pop_t0: PopulationData,
    s_star: np.ndarray,
) -> np.ndarray:
    """Construct smooth, strictly decreasing policy actions Delta on t0 with Delta_N = 0.

    Fits log(LIMIT_BAL) ~ alpha + beta * z (beta < 0) on t0, evaluates at each active
    notch conditional mean score z_bar_r (r=1..N-1), normalizes Delta_1 = 1.0, and
    enforces Delta_N = 0.0 (zero credit limit / rejection).
    """
    N = len(s_star) + 1
    grades = np.searchsorted(s_star, pop_t0.z, side="left")  # 0 .. N-1

    log_lim = np.log(np.maximum(pop_t0.limit_bal, 1.0))
    z_arr = pop_t0.z
    beta, alpha = np.polyfit(z_arr, log_lim, deg=1)
    if beta >= -1e-4:
        beta = -0.25

    z_means = np.zeros(N - 1, dtype=float)
    for r in range(N - 1):
        mask = grades == r
        if np.any(mask):
            z_means[r] = float(np.mean(z_arr[mask]))
        else:
            lo = s_star[r - 1] if r > 0 else float(np.min(z_arr))
            hi = s_star[r]
            z_means[r] = 0.5 * (lo + hi)

    raw_policy = np.exp(alpha + beta * z_means)
    delta_active = raw_policy / raw_policy[0]
    delta = np.concatenate([delta_active, [0.0]])
    return delta
