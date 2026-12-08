"""Quantile-space problem formulation, exact O(1) prefix-sum objectives, and Hessian."""

from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.stats import gaussian_kde

from src.data_models import PopulationData


class QuantileProblem:
    """Exact empirical quantile-space representation of (iota_hat, sigma_hat)."""

    def __init__(
        self,
        pop: PopulationData,
        s_star: np.ndarray | None = None,
        delta: np.ndarray | None = None,
    ) -> None:
        self.pop = pop
        self.n = len(pop.z)

        order = np.argsort(pop.z, kind="mergesort")
        self.z_sorted = pop.z[order]
        self.p_sorted = np.clip(pop.p[order], 1e-12, 1.0 - 1e-12)
        self.default_sorted = pop.default[order]
        self.sex_sorted = pop.sex[order]
        self.limit_sorted = pop.limit_bal[order]

        self.u_emp = np.linspace(0.0, 1.0, self.n + 1)
        self.S_p_emp = np.concatenate([[0.0], np.cumsum(self.p_sorted) / self.n])
        self.p_bar = float(self.S_p_emp[-1])
        self.C0 = float(
            np.mean(self.p_sorted * np.log(self.p_sorted)) / self.p_bar
        )

        # Smooth KDE kept as diagnostic check for Proposition 2 analytical Hessian
        self._kde = gaussian_kde(self.z_sorted)

        self.s_star: np.ndarray | None = None
        self.u_star: np.ndarray | None = None
        self.delta: np.ndarray | None = None
        self.kappa: np.ndarray | None = None
        self.N: int | None = None
        self._u_star_ext: np.ndarray | None = None
        self._S_d1_star: np.ndarray | None = None
        self._S_d2_star: np.ndarray | None = None

        if s_star is not None and delta is not None:
            self.set_semantic_system(s_star, delta)

    def set_semantic_system(self, s_star: np.ndarray, delta: np.ndarray) -> None:
        self.s_star = np.asarray(s_star, dtype=float)
        self.delta = np.asarray(delta, dtype=float)
        self.N = len(self.delta)
        if len(self.s_star) != self.N - 1:
            raise ValueError("len(s_star) must equal len(delta) - 1.")
        self.kappa = np.diff(self.delta) ** 2

        ranks = np.searchsorted(self.z_sorted, self.s_star, side="right") / self.n
        u_star = np.clip(ranks, 1.0 / self.n, 1.0 - 1.0 / self.n)
        for r in range(1, len(u_star)):
            if u_star[r] <= u_star[r - 1]:
                u_star[r] = min(1.0 - (len(u_star) - r) / self.n, u_star[r - 1] + 1e-6)
        self.u_star = u_star

        self._u_star_ext = np.concatenate([[0.0], self.u_star, [1.0]])
        widths = np.diff(self._u_star_ext)
        self._S_d1_star = np.concatenate([[0.0], np.cumsum(self.delta * widths)])
        self._S_d2_star = np.concatenate([[0.0], np.cumsum((self.delta ** 2) * widths)])

    def quantile_to_score(self, u: np.ndarray) -> np.ndarray:
        """Inverse empirical CDF F_rho^{-1}(u)."""
        u_arr = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
        return np.quantile(self.z_sorted, u_arr, method="linear")

    def score_to_quantile(self, y: np.ndarray) -> np.ndarray:
        """Empirical CDF F_rho(y)."""
        y_arr = np.asarray(y, dtype=float)
        return np.searchsorted(self.z_sorted, y_arr, side="right") / self.n

    def P_cum(self, u: np.ndarray) -> np.ndarray:
        """Exact integral int_0^u p_hat(t) dt."""
        return np.interp(np.asarray(u, dtype=float), self.u_emp, self.S_p_emp)

    def D1_cum(self, u: np.ndarray) -> np.ndarray:
        """Exact integral int_0^u d_hat(t | u_star) dt."""
        assert self._u_star_ext is not None and self._S_d1_star is not None
        return np.interp(np.asarray(u, dtype=float), self._u_star_ext, self._S_d1_star)

    def D2_cum(self, u: np.ndarray) -> np.ndarray:
        """Exact integral int_0^u d_hat(t | u_star)^2 dt."""
        assert self._u_star_ext is not None and self._S_d2_star is not None
        return np.interp(np.asarray(u, dtype=float), self._u_star_ext, self._S_d2_star)

    def notch_pds(self, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (widths h_r, conditional PDs q_r) for r=1..N."""
        u_ext = np.concatenate([[0.0], np.asarray(u, dtype=float), [1.0]])
        h = np.diff(u_ext)
        dP = np.diff(self.P_cum(u_ext))
        q = np.divide(dP, h, out=np.full_like(dP, self.p_bar), where=h > 1e-15)
        return h, np.clip(q, 1e-15, 1.0 - 1e-15)

    def iota(self, u: np.ndarray) -> float:
        """Exact KL divergence iota_hat(u) >= 0."""
        u_ext = np.concatenate([[0.0], np.asarray(u, dtype=float), [1.0]])
        h = np.diff(u_ext)
        if np.any(h <= 1e-14):
            return 1e6
        dP = np.diff(self.P_cum(u_ext))
        q = np.clip(dP / h, 1e-15, 1.0)
        ce = -float(np.sum(dP * np.log(q)))
        val = self.C0 + ce / self.p_bar
        return max(0.0, val)

    def sigma(self, u: np.ndarray) -> float:
        """Exact semantic misalignment loss sigma_hat(u | u_star) >= 0."""
        assert self.delta is not None
        u_ext = np.concatenate([[0.0], np.asarray(u, dtype=float), [1.0]])
        h = np.diff(u_ext)
        if np.any(h < -1e-14):
            return 1e6
        dD1 = np.diff(self.D1_cum(u_ext))
        dD2 = np.diff(self.D2_cum(u_ext))
        val = float(np.sum(dD2 - 2.0 * self.delta * dD1 + (self.delta ** 2) * h))
        return max(0.0, val)

    def is_in_local_box(self, u: np.ndarray, tol: float = 1e-12) -> bool:
        """Check whether u lies in the local box B(u_star) of Propositions 1 & 4."""
        assert self._u_star_ext is not None
        u_arr = np.asarray(u, dtype=float)
        lower = self._u_star_ext[:-2]
        upper = self._u_star_ext[2:]
        return bool(np.all((u_arr > lower + tol) & (u_arr < upper - tol)))

    def hessian_iota_analytical(self, u: np.ndarray) -> np.ndarray:
        """Analytical tridiagonal Hessian of Proposition 2 using KDE density estimate."""
        u_arr = np.asarray(u, dtype=float)
        nm1 = len(u_arr)
        N = nm1 + 1
        h, q = self.notch_pds(u_arr)

        z_thr = self.quantile_to_score(u_arr)
        p_thr = np.clip(self.pop.p_of_z(z_thr), 1e-12, 1.0 - 1e-12)
        rho_thr = np.maximum(self._kde.evaluate(z_thr), 1e-12)
        p_hat_prime = self.pop.dp_dz(z_thr) / rho_thr

        psi = p_hat_prime * np.log(q[1:] / q[:-1])
        tau = 1.0 / (q * h)

        a = np.zeros(N, dtype=float)
        b = np.zeros(N, dtype=float)
        a[1:] = q[1:] - p_thr
        b[:-1] = p_thr - q[:-1]

        H = np.zeros((nm1, nm1), dtype=float)
        for r in range(nm1):
            H[r, r] = psi[r] - tau[r + 1] * (a[r + 1] ** 2) - tau[r] * (b[r] ** 2)
        for r in range(nm1 - 1):
            off = -tau[r + 1] * a[r + 1] * b[r + 1]
            H[r, r + 1] = off
            H[r + 1, r] = off

        return H / self.p_bar

    def hessian_iota(self, u: np.ndarray, step: float | None = None) -> np.ndarray:
        """Tridiagonal empirical Hessian of iota_hat(u) consistent with P_cum(u).

        Evaluated via coordinate-wise central finite differences to smooth empirical
        sample jumps while strictly preserving u inside the open simplex U_N.
        """
        u_arr = np.asarray(u, dtype=float)
        nm1 = len(u_arr)
        h, _ = self.notch_pds(u_arr)

        base_eps = max(15.0 / self.n, 2.0e-3)
        eps_vec = np.array(
            [
                step if step is not None else min(base_eps, 0.25 * min(h[r], h[r + 1]))
                for r in range(nm1)
            ],
            dtype=float,
        )
        f0 = self.iota(u_arr)

        H = np.zeros((nm1, nm1), dtype=float)
        for r in range(nm1):
            e_r = np.zeros(nm1, dtype=float)
            e_r[r] = eps_vec[r]
            fp = self.iota(u_arr + e_r)
            fm = self.iota(u_arr - e_r)
            H[r, r] = (fp - 2.0 * f0 + fm) / (eps_vec[r] ** 2)

        for r in range(nm1 - 1):
            e_r = np.zeros(nm1, dtype=float)
            e_rp = np.zeros(nm1, dtype=float)
            e_r[r] = eps_vec[r]
            e_rp[r + 1] = eps_vec[r + 1]
            fpp = self.iota(u_arr + e_r + e_rp)
            fpm = self.iota(u_arr + e_r - e_rp)
            fmp = self.iota(u_arr - e_r + e_rp)
            fmm = self.iota(u_arr - e_r - e_rp)
            off = (fpp - fpm - fmp + fmm) / (4.0 * eps_vec[r] * eps_vec[r + 1])
            H[r, r + 1] = off
            H[r + 1, r] = off

        return 0.5 * (H + H.T)
