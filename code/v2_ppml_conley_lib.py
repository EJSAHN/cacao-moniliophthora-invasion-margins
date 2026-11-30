"""Frozen V2 Panel PPML + Weighted/Unweighted Two-Way FE-OLS + Exact Space-Time Conley HAC Library.

Implements:
1. Exact Poisson Pseudo-Maximum Likelihood (PPML) with Unit FE + Time FE via full-Hessian
   Newton-Raphson with backtracking line search, iterative all-zero FE separation pruning,
   and exact Frisch-Waugh concentrated score projection.
2. Exact Weighted / Unweighted Two-Way FE-OLS with identical concentrated score projection.
3. Exact Space-Time Conley Spatial-HAC Covariance (Bartlett spatial kernel at user cutoffs
   in km + Bartlett Newey-West temporal lag L, with spectral PSD floor and min-eigenvalue audit).
4. Exact Linear Contrast Inference (for P1-S4a joint pre-trend extrapolated average effects
   and dynamic period averages).
"""
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import linalg, stats


def _build_fe_design(unit_ids: np.ndarray, time_ids: np.ndarray):
    """Build full-rank Unit FE + Time FE design matrix D (dropping first time dummy for identification)."""
    u_uniq, u_inv = np.unique(unit_ids, return_inverse=True)
    t_uniq, t_inv = np.unique(time_ids, return_inverse=True)
    n = len(unit_ids)
    n_u = len(u_uniq)
    n_t = len(t_uniq)
    D = np.zeros((n, n_u + max(n_t - 1, 0)), dtype=float)
    D[np.arange(n), u_inv] = 1.0
    if n_t > 1:
        mask_t = t_inv > 0
        D[np.where(mask_t)[0], n_u + t_inv[mask_t] - 1] = 1.0
    return D, u_uniq, u_inv, t_uniq, t_inv


def _conley_spacetime_meat(
    U_scores: np.ndarray,
    u_idx: np.ndarray,
    t_idx: np.ndarray,
    n_units_all: int,
    n_times_all: int,
    dist_mat_all: np.ndarray,
    cutoff_km: float,
    nw_lag: int,
) -> Tuple[np.ndarray, float]:
    """Compute exact space-time Bartlett Conley HAC meat matrix (K x K) and raw min eigenvalue.

    U_scores : (n_obs, K) observation-level concentrated scores u_{it}
    u_idx    : (n_obs,) integer index into dist_mat_all (0..n_units_all-1)
    t_idx    : (n_obs,) integer consecutive calendar time offset (0..n_times_all-1)
    """
    K = U_scores.shape[1]
    # Tensor U_ten[t, i, k] (missing/dropped cells remain 0.0 -> zero contribution to meat!)
    U_ten = np.zeros((n_times_all, n_units_all, K), dtype=float)
    for obs_k in range(len(u_idx)):
        U_ten[t_idx[obs_k], u_idx[obs_k], :] += U_scores[obs_k, :]

    K_S = np.maximum(0.0, 1.0 - dist_mat_all / float(cutoff_km))
    meat = np.zeros((K, K), dtype=float)

    # Lag 0 (contemporaneous spatial covariance)
    for t in range(n_times_all):
        Ut = U_ten[t]  # (N, K)
        meat += Ut.T @ (K_S @ Ut)

    # Temporal Newey-West Bartlett lags 1..nw_lag combined with spatial Bartlett kernel
    for lag in range(1, int(nw_lag) + 1):
        w_t = 1.0 - lag / float(nw_lag + 1)
        for t in range(lag, n_times_all):
            Ut = U_ten[t]
            Ul = U_ten[t - lag]
            cross = Ut.T @ (K_S @ Ul)
            meat += w_t * (cross + cross.T)

    meat = 0.5 * (meat + meat.T)
    eigs, vecs = linalg.eigh(meat)
    min_eig_raw = float(np.min(eigs))
    meat_psd = (vecs * np.maximum(eigs, 0.0)) @ vecs.T
    meat_psd = 0.5 * (meat_psd + meat_psd.T)
    return meat_psd, min_eig_raw


def fit_ppml_fe_conley(
    df: pd.DataFrame,
    unit_col: str,
    time_col: str,
    y_col: str,
    x_cols: Sequence[str],
    dist_mat: np.ndarray,
    unit_order: Sequence,
    cutoff_kms: Sequence[float] = (50.0, 100.0, 150.0),
    nw_lag: int = 3,
    max_iter: int = 100,
    tol: float = 1e-10,
) -> Dict:
    """Fit exact unweighted/no-offset PPML with Unit FE + Time FE and Space-Time Conley SEs."""
    x_cols = list(x_cols)
    req = [unit_col, time_col, y_col] + x_cols
    work = df[req].dropna().copy()
    n_obs_input = int(len(work))
    if n_obs_input == 0:
        return {"converged": False, "error": "empty_input"}
    if (work[y_col].values < 0.0).any():
        raise ValueError("PPML outcome contains negative values!")

    # Iterative pruning of separated all-zero Unit FEs and Time FEs
    units_dropped = []
    years_dropped = []
    while True:
        u_sum = work.groupby(unit_col)[y_col].sum()
        bad_u = list(u_sum[u_sum <= 0.0].index)
        t_sum = work.groupby(time_col)[y_col].sum()
        bad_t = list(t_sum[t_sum <= 0.0].index)
        if not bad_u and not bad_t:
            break
        units_dropped.extend(bad_u)
        years_dropped.extend(bad_t)
        work = work[(~work[unit_col].isin(bad_u)) & (~work[time_col].isin(bad_t))].copy()
        if len(work) == 0:
            return {"converged": False, "error": "all_obs_pruned_zero_fe"}

    n_obs = int(len(work))
    n_zeros = int((work[y_col].values == 0.0).sum())
    y = work[y_col].values.astype(float)
    X = work[x_cols].values.astype(float)
    K = X.shape[1]

    D, u_uniq, u_inv, t_uniq, t_inv = _build_fe_design(work[unit_col].values, work[time_col].values)
    n_fe = D.shape[1]
    Z = np.hstack([D, X])  # (n_obs, n_fe + K)
    P = Z.shape[1]

    # Check design column rank before iterating
    rank_Z = int(np.linalg.matrix_rank(Z))
    if rank_Z < P:
        return {
            "converged": False,
            "error": f"rank_deficient_design_rank_{rank_Z}_lt_{P}",
            "n_obs_input": n_obs_input,
            "n_obs_used": n_obs,
        }

    # Initialize eta from log(unit_mean) so Newton starts near the optimum
    u_means = np.array([max(float(y[u_inv == k].mean()), 1e-3) for k in range(len(u_uniq))])
    theta = np.zeros(P, dtype=float)
    theta[: len(u_uniq)] = np.log(u_means)

    def _poisson_ll(th):
        eta = np.clip(Z @ th, -30.0, 30.0)
        mu = np.exp(eta)
        # Poisson pseudo log-likelihood up to additive constant: sum(y*eta - mu)
        return float(np.sum(y * eta - mu)), eta, mu

    ll, eta, mu = _poisson_ll(theta)
    converged = False
    grad_rel = float("inf")
    it_used = 0
    y_sum_tot = max(float(np.sum(y)), 1.0)

    for it in range(1, max_iter + 1):
        it_used = it
        resid = y - mu
        grad = Z.T @ resid
        grad_rel = float(np.max(np.abs(grad))) / y_sum_tot
        if grad_rel < tol and it > 1:
            converged = True
            break
        # Exact Fisher information / negative Hessian: H = Z^T diag(mu) Z
        ZW = Z * mu[:, None]
        H = Z.T @ ZW
        # Tiny ridge fallback only if numerically ill-conditioned
        try:
            step = linalg.solve(H, grad, assume_a="pos")
        except linalg.LinAlgError:
            step, *_ = linalg.lstsq(H + 1e-12 * np.eye(P), grad, lapack_driver="gelsy")

        # Backtracking Armijo line search ensuring monotone log-likelihood increase
        alpha_step = 1.0
        accepted = False
        for _ in range(25):
            th_new = theta + alpha_step * step
            ll_new, eta_new, mu_new = _poisson_ll(th_new)
            if np.isfinite(ll_new) and ll_new >= ll - 1e-10 * abs(ll):
                theta, ll, eta, mu = th_new, ll_new, eta_new, mu_new
                accepted = True
                break
            alpha_step *= 0.5
        if not accepted:
            break
        if float(np.max(np.abs(alpha_step * step))) < tol and grad_rel < 1e-7:
            converged = True
            break

    resid = y - mu
    grad = Z.T @ resid
    grad_rel = float(np.max(np.abs(grad))) / y_sum_tot
    if grad_rel < 1e-7:
        converged = True

    beta = theta[n_fe:].copy()
    alpha_fe = theta[: len(u_uniq)].copy()
    gamma_fe = np.concatenate([[0.0], theta[len(u_uniq) : n_fe]])

    # Exact Schur-complement / Frisch-Waugh concentrated score projection for beta
    # (Identical to H^{-1}_{beta,.} (Z^T diag(resid)), verified by unit tests!)
    DW = D * mu[:, None]
    DtWD = D.T @ DW
    DtWX = D.T @ (X * mu[:, None])
    gamma_proj = linalg.solve(DtWD, DtWX, assume_a="pos")
    X_tilde = X - D @ gamma_proj
    bread = linalg.inv(X_tilde.T @ (X_tilde * mu[:, None]))
    bread = 0.5 * (bread + bread.T)
    U_scores = X_tilde * resid[:, None]  # (n_obs, K)

    # Map units & consecutive calendar years for exact space-time Conley meat
    unit_to_idx = {u: idx for idx, u in enumerate(unit_order)}
    u_idx_obs = np.array([unit_to_idx[u] for u in work[unit_col].values], dtype=int)
    t_vals = work[time_col].values.astype(int)
    t_min = int(t_vals.min())
    t_max = int(t_vals.max())
    t_idx_obs = t_vals - t_min
    n_times_span = t_max - t_min + 1

    cov_by_cutoff = {}
    se_by_cutoff = {}
    p_by_cutoff = {}
    min_eig_by_cutoff = {}
    for ck in cutoff_kms:
        meat_psd, min_eig = _conley_spacetime_meat(
            U_scores, u_idx_obs, t_idx_obs, len(unit_order), n_times_span, dist_mat, ck, nw_lag
        )
        V = bread @ meat_psd @ bread
        V = 0.5 * (V + V.T)
        se = np.sqrt(np.maximum(np.diag(V), 1e-18))
        z_st = beta / se
        p_st = 2.0 * stats.norm.sf(np.abs(z_st))
        key = f"conley_{int(ck)}km_L{int(nw_lag)}"
        cov_by_cutoff[key] = V
        se_by_cutoff[key] = se
        p_by_cutoff[key] = p_st
        min_eig_by_cutoff[key] = min_eig

    return {
        "converged": bool(converged),
        "iterations": int(it_used),
        "max_rel_grad": float(grad_rel),
        "x_cols": x_cols,
        "beta": beta,
        "alpha_fe": dict(zip(u_uniq.tolist(), alpha_fe.tolist())),
        "gamma_fe": dict(zip(t_uniq.tolist(), gamma_fe.tolist())),
        "fitted_mu": mu,
        "eta_fe_only": D @ theta[:n_fe],
        "used_index": work.index.values,
        "used_units": work[unit_col].values,
        "used_years": t_vals,
        "n_obs_input": n_obs_input,
        "n_obs_used": n_obs,
        "n_obs_dropped_zero_fe": n_obs_input - n_obs,
        "n_zeros_used": n_zeros,
        "units_used": int(len(u_uniq)),
        "years_used": int(len(t_uniq)),
        "units_dropped_zero_fe": units_dropped,
        "years_dropped_zero_fe": years_dropped,
        "cov_by_cutoff": cov_by_cutoff,
        "se_by_cutoff": se_by_cutoff,
        "p_by_cutoff": p_by_cutoff,
        "min_eig_by_cutoff": min_eig_by_cutoff,
    }


def fit_fe_ols_conley(
    df: pd.DataFrame,
    unit_col: str,
    time_col: str,
    y_col: str,
    x_cols: Sequence[str],
    dist_mat: np.ndarray,
    unit_order: Sequence,
    weight_col: Optional[str] = None,
    cutoff_kms: Sequence[float] = (50.0, 100.0, 150.0),
    nw_lag: int = 3,
) -> Dict:
    """Fit exact Weighted or Unweighted Two-Way FE-OLS with Space-Time Conley Spatial-HAC SEs."""
    x_cols = list(x_cols)
    req = [unit_col, time_col, y_col] + x_cols + ([weight_col] if weight_col else [])
    work = df[req].dropna().copy()
    n_obs = int(len(work))
    if n_obs == 0:
        return {"converged": False, "error": "empty_input"}

    y = work[y_col].values.astype(float)
    X = work[x_cols].values.astype(float)
    w = work[weight_col].values.astype(float) if weight_col else np.ones(n_obs, dtype=float)
    if (w <= 0.0).any():
        work = work[w > 0.0].copy()
        n_obs = int(len(work))
        y = work[y_col].values.astype(float)
        X = work[x_cols].values.astype(float)
        w = work[weight_col].values.astype(float) if weight_col else np.ones(n_obs, dtype=float)
    w = w / float(np.mean(w))  # scale-invariant normalization for numerical conditioning

    D, u_uniq, u_inv, t_uniq, t_inv = _build_fe_design(work[unit_col].values, work[time_col].values)
    n_fe = D.shape[1]
    Z = np.hstack([D, X])
    P = Z.shape[1]

    rank_Z = int(np.linalg.matrix_rank(Z))
    if rank_Z < P:
        return {"converged": False, "error": f"rank_deficient_design_rank_{rank_Z}_lt_{P}", "n_obs_used": n_obs}

    ZW = Z * w[:, None]
    theta = linalg.solve(Z.T @ ZW, ZW.T @ y, assume_a="pos")
    resid = y - Z @ theta
    beta = theta[n_fe:].copy()

    # Exact weighted Frisch-Waugh concentrated score projection
    DW = D * w[:, None]
    gamma_proj = linalg.solve(D.T @ DW, D.T @ (X * w[:, None]), assume_a="pos")
    X_tilde = X - D @ gamma_proj
    bread = linalg.inv(X_tilde.T @ (X_tilde * w[:, None]))
    bread = 0.5 * (bread + bread.T)
    U_scores = X_tilde * (w * resid)[:, None]

    unit_to_idx = {u: idx for idx, u in enumerate(unit_order)}
    u_idx_obs = np.array([unit_to_idx[u] for u in work[unit_col].values], dtype=int)
    t_vals = work[time_col].values.astype(int)
    t_min = int(t_vals.min())
    t_max = int(t_vals.max())
    t_idx_obs = t_vals - t_min
    n_times_span = t_max - t_min + 1

    cov_by_cutoff = {}
    se_by_cutoff = {}
    p_by_cutoff = {}
    min_eig_by_cutoff = {}
    for ck in cutoff_kms:
        meat_psd, min_eig = _conley_spacetime_meat(
            U_scores, u_idx_obs, t_idx_obs, len(unit_order), n_times_span, dist_mat, ck, nw_lag
        )
        V = bread @ meat_psd @ bread
        V = 0.5 * (V + V.T)
        se = np.sqrt(np.maximum(np.diag(V), 1e-18))
        z_st = beta / se
        p_st = 2.0 * stats.norm.sf(np.abs(z_st))
        key = f"conley_{int(ck)}km_L{int(nw_lag)}"
        cov_by_cutoff[key] = V
        se_by_cutoff[key] = se
        p_by_cutoff[key] = p_st
        min_eig_by_cutoff[key] = min_eig

    return {
        "converged": True,
        "x_cols": x_cols,
        "beta": beta,
        "n_obs_used": n_obs,
        "units_used": int(len(u_uniq)),
        "years_used": int(len(t_uniq)),
        "cov_by_cutoff": cov_by_cutoff,
        "se_by_cutoff": se_by_cutoff,
        "p_by_cutoff": p_by_cutoff,
        "min_eig_by_cutoff": min_eig_by_cutoff,
    }


def linear_contrast_inference(beta: np.ndarray, V: np.ndarray, weights: np.ndarray) -> Dict:
    """Compute point estimate, SE, z-stat, two-sided p-value, and 95% CI for w^T beta."""
    w = np.asarray(weights, dtype=float)
    b = np.asarray(beta, dtype=float)
    est = float(np.dot(w, b))
    var = float(w @ V @ w)
    se = math.sqrt(max(var, 1e-18))
    z = est / se
    p = float(2.0 * stats.norm.sf(abs(z)))
    return {
        "est": est,
        "se": se,
        "z": float(z),
        "p_value": p,
        "ci_low": float(est - 1.959963984540054 * se),
        "ci_high": float(est + 1.959963984540054 * se),
        "pct_effect": float(100.0 * (math.exp(est) - 1.0)),
        "pct_ci_low": float(100.0 * (math.exp(est - 1.959963984540054 * se) - 1.0)),
        "pct_ci_high": float(100.0 * (math.exp(est + 1.959963984540054 * se) - 1.0)),
    }
