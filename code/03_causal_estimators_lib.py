"""Core causal inference, small-cluster inference, and sensitivity library.

Implements:
1. Sun & Abraham (2021) interaction-weighted (IW) event-study estimator with exact
   stratified delete-one-cluster jackknife (CR3J; MacKinnon, Nielsen & Webb 2023)
   variance valid for arbitrary cohort sizes including singleton cohorts (N_g = 1).
2. Callaway & Sant'Anna (2021) group-time ATT and dynamic event-study aggregation
   with exact treated-plus-control cluster influence functions and Webb 6-point bootstrap.
3. Triple-Difference (DDD) stacked 3-way FE (Country*Year + Country*Crop + Crop*Year)
   and within-unit crop-differential Sun-Abraham IW estimators.
4. Augmented Synthetic Control Method (ASCM; Ben-Michael, Feller & Rothstein 2021)
   with leave-one-pre-period-out CV ridge debiasing and in-space placebo RMSPE tests.
5. Studentized Webb (2023) 6-point Wild/Multiplier Cluster Bootstrap (B = 4,999).
6. Fisher Randomization Inference permuting the empirical staggered invasion-year vector.
7. Rambachan & Roth (2023) HonestDiD sensitivity (Delta^RM(Mbar) relative magnitudes
   and Delta^SD(M) smoothness breakdown values via exact linear programming + FLCI).
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import linalg, optimize, stats


def _safe_wald_pretrend_test(
    b_pre: np.ndarray,
    V_pre: np.ndarray,
    df2: int,
    rel_tol: float = 1e-10,
    null_contrast_tol: float = 1e-8,
) -> Dict:
    """Rank- and nullspace-aware joint Wald pre-trend test.

    If a nonzero mean contrast lies in the zero-variance nullspace of V_pre
    (e.g. rank-deficient V_pre where u' V_pre u = 0 but u' b_pre != 0),
    refuses to return a spurious p=1.0 and instead flags the test as untestable.
    """
    b_pre = np.asarray(b_pre, dtype=float)
    V_pre = np.asarray(V_pre, dtype=float)
    k = len(b_pre)
    if k == 0 or not np.all(np.isfinite(b_pre)) or not np.all(np.isfinite(V_pre)):
        return {
            "wald_stat": np.nan, "df1": 0, "df2": max(int(df2), 1),
            "p_f": np.nan, "p_chi2": np.nan,
            "singular_nullspace_nonzero": False, "nullspace_resid_norm": np.nan,
            "status": "no_valid_pre_periods",
        }
    V_sym = 0.5 * (V_pre + V_pre.T)
    eigvals, eigvecs = np.linalg.eigh(V_sym)
    max_eig = float(np.max(eigvals)) if len(eigvals) > 0 else 0.0
    tol = max(rel_tol, rel_tol * max(abs(max_eig), 1.0))
    pos_mask = eigvals > tol
    null_mask = ~pos_mask

    null_resid = 0.0
    if np.any(null_mask):
        U_null = eigvecs[:, null_mask]
        null_resid = float(np.linalg.norm(U_null.T @ b_pre))
    b_scale = max(1.0, float(np.linalg.norm(b_pre)))
    if np.any(null_mask) and null_resid > null_contrast_tol * b_scale:
        return {
            "wald_stat": np.nan, "df1": int(np.sum(pos_mask)), "df2": max(int(df2), 1),
            "p_f": np.nan, "p_chi2": np.nan,
            "singular_nullspace_nonzero": True, "nullspace_resid_norm": null_resid,
            "status": "singular_covariance_nonzero_nullspace_contrast",
        }

    rank = int(np.sum(pos_mask))
    if rank == 0:
        return {
            "wald_stat": np.nan, "df1": 0, "df2": max(int(df2), 1),
            "p_f": np.nan, "p_chi2": np.nan,
            "singular_nullspace_nonzero": False, "nullspace_resid_norm": null_resid,
            "status": "zero_covariance_matrix",
        }

    U_pos = eigvecs[:, pos_mask]
    proj = U_pos.T @ b_pre
    wald_stat = float(np.sum((proj ** 2) / eigvals[pos_mask]))
    df2_eff = max(int(df2), 1)
    p_chi2 = float(stats.chi2.sf(wald_stat, rank))
    p_f = float(stats.f.sf(wald_stat / rank, rank, df2_eff))
    return {
        "wald_stat": wald_stat, "df1": rank, "df2": df2_eff,
        "p_f": p_f, "p_chi2": p_chi2,
        "singular_nullspace_nonzero": False, "nullspace_resid_norm": null_resid,
        "status": "ok" if rank == k else "ok_rank_reduced_zero_nullspace_component",
    }


WEBB_6 = np.array([
    -math.sqrt(1.5),
    -1.0,
    -math.sqrt(0.5),
    math.sqrt(0.5),
    1.0,
    math.sqrt(1.5),
], dtype=float)


def _safe_cohort_int(cohorts_raw: np.ndarray, sentinel: int = -999999) -> Tuple[np.ndarray, np.ndarray]:
    is_tr = np.isfinite(cohorts_raw) & (cohorts_raw > 0)
    clean = np.where(is_tr, cohorts_raw, 0.0)
    cohort_int = np.where(is_tr, np.rint(clean).astype(int), sentinel)
    return is_tr, cohort_int


# ---------------------------------------------------------------------------
# Helpers: Exact Two-Way and Three-Way FE Demeaning (Alternating Projections)
# ---------------------------------------------------------------------------
def twoway_demean(
    mat: np.ndarray,
    unit_idx: np.ndarray,
    time_idx: np.ndarray,
    n_units: int,
    n_times: int,
    tol: float = 1e-11,
    max_iter: int = 400,
) -> np.ndarray:
    X = np.array(mat, dtype=float, copy=True)
    is_1d = X.ndim == 1
    if is_1d:
        X = X[:, None]
    u_counts = np.bincount(unit_idx, minlength=n_units).astype(float)
    t_counts = np.bincount(time_idx, minlength=n_times).astype(float)
    u_counts[u_counts == 0] = 1.0
    t_counts[t_counts == 0] = 1.0

    for _ in range(max_iter):
        u_sum = np.zeros((n_units, X.shape[1]), dtype=float)
        np.add.at(u_sum, unit_idx, X)
        u_mean = u_sum / u_counts[:, None]
        X -= u_mean[unit_idx]

        t_sum = np.zeros((n_times, X.shape[1]), dtype=float)
        np.add.at(t_sum, time_idx, X)
        t_mean = t_sum / t_counts[:, None]
        X -= t_mean[time_idx]

        if np.max(np.abs(t_mean)) < tol and np.max(np.abs(u_mean)) < tol:
            break
    return X[:, 0] if is_1d else X


def threeway_demean(
    mat: np.ndarray,
    g1_idx: np.ndarray,
    g2_idx: np.ndarray,
    g3_idx: np.ndarray,
    n1: int,
    n2: int,
    n3: int,
    tol: float = 1e-11,
    max_iter: int = 600,
) -> np.ndarray:
    X = np.array(mat, dtype=float, copy=True)
    is_1d = X.ndim == 1
    if is_1d:
        X = X[:, None]
    c1 = np.bincount(g1_idx, minlength=n1).astype(float)
    c2 = np.bincount(g2_idx, minlength=n2).astype(float)
    c3 = np.bincount(g3_idx, minlength=n3).astype(float)
    c1[c1 == 0] = 1.0
    c2[c2 == 0] = 1.0
    c3[c3 == 0] = 1.0

    for _ in range(max_iter):
        s1 = np.zeros((n1, X.shape[1]), dtype=float)
        np.add.at(s1, g1_idx, X)
        m1 = s1 / c1[:, None]
        X -= m1[g1_idx]

        s2 = np.zeros((n2, X.shape[1]), dtype=float)
        np.add.at(s2, g2_idx, X)
        m2 = s2 / c2[:, None]
        X -= m2[g2_idx]

        s3 = np.zeros((n3, X.shape[1]), dtype=float)
        np.add.at(s3, g3_idx, X)
        m3 = s3 / c3[:, None]
        X -= m3[g3_idx]

        if max(np.max(np.abs(m1)), np.max(np.abs(m2)), np.max(np.abs(m3))) < tol:
            break
    return X[:, 0] if is_1d else X


# ---------------------------------------------------------------------------
# Fast Point Estimator for Sun & Abraham (2021) IW (used for main & jackknife)
# ---------------------------------------------------------------------------
def _sun_abraham_point(
    work: pd.DataFrame,
    unit_col: str,
    time_col: str,
    outcome_col: str,
    cohort_col: str,
    event_times: List[int],
    ref_time: int,
    covariates: Sequence[str],
    bin_tails: bool = False,
) -> Tuple[np.ndarray, List[int], List[int]]:
    units, unit_idx = np.unique(work[unit_col].values, return_inverse=True)
    times, time_idx = np.unique(work[time_col].values, return_inverse=True)
    n_obs = len(work)
    n_units = len(units)
    n_times = len(times)

    is_treated, cohort_int = _safe_cohort_int(work[cohort_col].values)
    rel_raw = np.where(is_treated, work[time_col].values - cohort_int, -999999)

    # Identification guard: every treated cohort MUST have >= 1 observation at ref_time.
    # Drop unidentified cohorts consistently rather than letting minimum-norm QR invent anchored levels!
    treated_cohorts = sorted({int(g) for g, tr in zip(cohort_int, is_treated) if tr})
    ident_cohorts = {
        g for g in treated_cohorts
        if np.any(is_treated & (cohort_int == g) & (rel_raw == ref_time))
    }
    unident_cohorts = sorted(set(treated_cohorts) - ident_cohorts)
    if unident_cohorts:
        keep_mask = (~is_treated) | np.isin(cohort_int, list(ident_cohorts))
        work = work.loc[keep_mask]
        if len(work) == 0 or not ident_cohorts:
            return np.full(len(event_times), np.nan, dtype=float), [0] * len(event_times), [0] * len(event_times)
        units, unit_idx = np.unique(work[unit_col].values, return_inverse=True)
        times, time_idx = np.unique(work[time_col].values, return_inverse=True)
        n_obs = len(work)
        n_units = len(units)
        n_times = len(times)
        is_treated, cohort_int = _safe_cohort_int(work[cohort_col].values)
        rel_raw = np.where(is_treated, work[time_col].values - cohort_int, -999999)
    elif not ident_cohorts:
        return np.full(len(event_times), np.nan, dtype=float), [0] * len(event_times), [0] * len(event_times)

    e_min, e_max = min(event_times), max(event_times)
    # Default bin_tails=False: fully saturated cohort x relative-time specification
    # across ALL observed relative event times (strictly zero tail-bin contamination!).
    if bin_tails:
        rel_time = np.where(
            ~is_treated, -999999,
            np.where(rel_raw < e_min, e_min - 1, np.where(rel_raw > e_max, e_max + 1, rel_raw))
        )
    else:
        rel_time = np.where(~is_treated, -999999, rel_raw)

    gl_pairs = sorted({
        (int(g), int(l))
        for g, l, tr in zip(cohort_int, rel_time, is_treated)
        if tr and l != ref_time
    })
    pair_to_col = {pair: idx for idx, pair in enumerate(gl_pairs)}
    n_gl = len(gl_pairs)
    n_cov = len(covariates)

    X_raw = np.zeros((n_obs, n_gl + n_cov), dtype=float)
    for obs_i, (g, l, tr) in enumerate(zip(cohort_int, rel_time, is_treated)):
        if tr and l != ref_time:
            X_raw[obs_i, pair_to_col[(int(g), int(l))]] = 1.0
    if n_cov > 0:
        X_raw[:, n_gl:] = work[list(covariates)].values.astype(float)

    y_raw = work[outcome_col].values.astype(float)
    y_dm = twoway_demean(y_raw, unit_idx, time_idx, n_units, n_times)
    X_dm = twoway_demean(X_raw, unit_idx, time_idx, n_units, n_times)

    # Numerically stable QR-pivoted least squares (gelsy avoids MKL DGELSD SVD convergence failures)
    beta, _, _, _ = linalg.lstsq(X_dm, y_dm, cond=1e-10, lapack_driver="gelsy")

    gl_counts: Dict[Tuple[int, int], int] = {}
    for g, l, tr in zip(cohort_int, rel_time, is_treated):
        if tr:
            key = (int(g), int(l))
            gl_counts[key] = gl_counts.get(key, 0) + 1

    att_vec = np.full(len(event_times), np.nan, dtype=float)
    n_tr_list = []
    n_coh_list = []
    for row_i, ell in enumerate(event_times):
        if ell == ref_time:
            att_vec[row_i] = 0.0
            n_tr_list.append(sum(v for (g, l), v in gl_counts.items() if l == ell))
            n_coh_list.append(sum(1 for (g, l) in gl_counts if l == ell))
            continue
        active = [(g, gl_counts[(g, ell)]) for (g, l) in gl_pairs if l == ell and (g, ell) in gl_counts]
        tot_n = sum(cnt for _, cnt in active)
        n_tr_list.append(tot_n)
        n_coh_list.append(len(active))
        if tot_n > 0:
            att_vec[row_i] = sum((cnt / tot_n) * beta[pair_to_col[(g, ell)]] for g, cnt in active)

    return att_vec, n_tr_list, n_coh_list


def _stratified_jackknife_cov(
    full_est: np.ndarray,
    loo_mat: np.ndarray,
    is_treated_unit: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact stratified Delete-1-Cluster Jackknife covariance & unit-level influence matrix.

    For treated stratum (size K) and control stratum (size N_C):
      V_jack = ((K-1)/K) * sum_{i in T} (d_i - dbar_T)(d_i - dbar_T)'
             + ((N_C-1)/N_C) * sum_{j in C} (d_j - dbar_C)(d_j - dbar_C)'
    where d_u = full_est - loo_mat[u] (replacing NaN with 0 for dropped-window cells).
    Also returns exact unit-level score matrix Psi (shape N x P) such that
      sum_u Psi[u] = 0  and  Psi' Psi = V_jack!
    """
    N, P = loo_mat.shape
    Psi = np.zeros((N, P), dtype=float)
    for mask in (is_treated_unit, ~is_treated_unit):
        idx = np.where(mask)[0]
        M = len(idx)
        if M < 2:
            continue
        sub = loo_mat[idx].copy()
        # Handle occasional NaNs in a single LOO column (e.g., if only 1 unit observed at ell=+20)
        for p in range(P):
            col = sub[:, p]
            fin = np.isfinite(col)
            if np.sum(fin) < 2:
                continue
            mean_loo = float(np.mean(col[fin]))
            dev = np.where(fin, mean_loo - col, 0.0)
            m_eff = int(np.sum(fin))
            scale = math.sqrt((m_eff - 1.0) / m_eff)
            Psi[idx, p] = scale * dev
    V_jack = Psi.T @ Psi
    return V_jack, Psi


# ---------------------------------------------------------------------------
# 1. Sun & Abraham (2021) IW Event Study with Stratified CR3J & Fast WCB
# ---------------------------------------------------------------------------
def sun_abraham_event_study(
    df: pd.DataFrame,
    unit_col: str,
    time_col: str,
    outcome_col: str,
    cohort_col: str,
    event_min: int = -10,
    event_max: int = 20,
    ref_time: int = -1,
    covariates: Optional[Sequence[str]] = None,
    post_windows: Optional[Dict[str, Tuple[int, int]]] = None,
) -> Dict:
    """Sun & Abraham (2021) IW dynamic treatment effects with exact CR3J cluster covariance."""
    if post_windows is None:
        post_windows = {
            "post_0_5": (0, 5),
            "post_1_10": (1, 10),
            "post_1_15": (1, 15),
            "post_6_15": (6, 15),
            "post_11_20": (11, 20),
            "post_1_20": (1, 20),
        }

    covs = list(covariates or [])
    cols = [unit_col, time_col, outcome_col, cohort_col] + covs
    work = df[cols].dropna(subset=[unit_col, time_col, outcome_col] + covs).copy()
    work[time_col] = work[time_col].astype(int)

    event_times = list(range(event_min, event_max + 1))
    att_full, n_tr_list, n_coh_list = _sun_abraham_point(
        work, unit_col, time_col, outcome_col, cohort_col, event_times, ref_time, covs
    )

    units = sorted(work[unit_col].unique())
    n_units = len(units)
    unit_cohort_map = work.groupby(unit_col)[cohort_col].first().reindex(units).values
    is_tr_unit, _ = _safe_cohort_int(unit_cohort_map)
    n_treated = int(np.sum(is_tr_unit))
    n_control = int(n_units - n_treated)

    # Exact stratified Delete-1-Cluster Jackknife (CR3J) across all units!
    loo_mat = np.full((n_units, len(event_times)), np.nan, dtype=float)
    for u_i, u_val in enumerate(units):
        sub_df = work[work[unit_col] != u_val]
        att_u, _, _ = _sun_abraham_point(
            sub_df, unit_col, time_col, outcome_col, cohort_col, event_times, ref_time, covs
        )
        loo_mat[u_i, :] = att_u

    V_es, Psi_es = _stratified_jackknife_cov(att_full, loo_mat, is_tr_unit)

    df_t = max(n_treated - 1, 1)
    t_crit = float(stats.t.ppf(0.975, df_t))

    et_rows = []
    for row_i, ell in enumerate(event_times):
        est = float(att_full[row_i])
        if ell == ref_time:
            et_rows.append({
                "event_time": ell, "att": 0.0, "se": 0.0, "ci_low": 0.0, "ci_high": 0.0,
                "p_value": np.nan, "n_treated_units": n_tr_list[row_i], "n_cohorts": n_coh_list[row_i],
            })
            continue
        if not np.isfinite(est):
            et_rows.append({
                "event_time": ell, "att": np.nan, "se": np.nan, "ci_low": np.nan, "ci_high": np.nan,
                "p_value": np.nan, "n_treated_units": 0, "n_cohorts": 0,
            })
            continue
        se = math.sqrt(max(float(V_es[row_i, row_i]), 0.0))
        t_stat = est / se if se > 0 else np.nan
        pval = float(2.0 * stats.t.sf(abs(t_stat), df_t)) if np.isfinite(t_stat) else np.nan
        et_rows.append({
            "event_time": ell, "att": est, "se": se,
            "ci_low": est - t_crit * se, "ci_high": est + t_crit * se,
            "p_value": pval, "n_treated_units": n_tr_list[row_i], "n_cohorts": n_coh_list[row_i],
        })
    es_df = pd.DataFrame(et_rows)

    # Pre-trend joint Wald & F test (rank- and nullspace-aware!)
    pre_idx = [i for i, ell in enumerate(event_times) if ell < ref_time and np.isfinite(att_full[i])]
    if len(pre_idx) >= 1:
        b_pre = att_full[pre_idx]
        V_pre = V_es[np.ix_(pre_idx, pre_idx)]
        pre_test = _safe_wald_pretrend_test(b_pre, V_pre, max(n_units - 1, 1))
        wald_stat = pre_test["wald_stat"]
        pre_df = pre_test["df1"]
        pre_p_f = pre_test["p_f"]
        pre_p_chi2 = pre_test["p_chi2"]
    else:
        pre_test = _safe_wald_pretrend_test(np.array([]), np.zeros((0, 0)), max(n_units - 1, 1))
        wald_stat, pre_df, pre_p_f, pre_p_chi2 = np.nan, 0, np.nan, np.nan

    # Window summary ATTs + unit-level influence vector Psi_win (for exact Webb WCB!)
    window_summaries = {}
    window_psi = {}
    for wname, (w0, w1) in post_windows.items():
        w_idx = [
            i for i, ell in enumerate(event_times)
            if w0 <= ell <= w1 and ell != ref_time and np.isfinite(att_full[i])
        ]
        if not w_idx:
            window_summaries[wname] = {"att": np.nan, "se": np.nan, "p_value": np.nan}
            continue
        est = float(np.mean(att_full[w_idx]))
        psi_w = np.mean(Psi_es[:, w_idx], axis=1)
        window_psi[wname] = psi_w
        se = math.sqrt(max(float(np.sum(psi_w ** 2)), 0.0))
        t_stat = est / se if se > 0 else np.nan
        pval = float(2.0 * stats.t.sf(abs(t_stat), df_t)) if np.isfinite(t_stat) else np.nan
        window_summaries[wname] = {
            "att": est,
            "pct_change": 100.0 * (math.exp(est) - 1.0),
            "se": se,
            "t_stat": t_stat,
            "ci_low": est - t_crit * se,
            "ci_high": est + t_crit * se,
            "pct_ci_low": 100.0 * (math.exp(est - t_crit * se) - 1.0),
            "pct_ci_high": 100.0 * (math.exp(est + t_crit * se) - 1.0),
            "p_value": pval,
            "n_event_times": len(w_idx),
        }

    return {
        "event_study": es_df,
        "V_es": V_es,
        "Psi_es": Psi_es,
        "units": units,
        "is_treated_unit": is_tr_unit,
        "loo_mat": loo_mat,
        "event_times": event_times,
        "window_summaries": window_summaries,
        "window_psi": window_psi,
        "pre_trend_test": {
            **pre_test,
            "f_stat": (wald_stat / pre_df) if (pre_df > 0 and np.isfinite(wald_stat)) else np.nan,
        },
        "n_obs": len(work),
        "n_units": n_units,
        "n_treated_units": n_treated,
        "n_control_units": n_control,
    }


# ---------------------------------------------------------------------------
# 2. Studentized Webb (2023) 6-point Wild/Multiplier Cluster Bootstrap
# ---------------------------------------------------------------------------
def wild_cluster_bootstrap_from_psi(
    est_obs: float,
    psi_vec: np.ndarray,
    is_treated_unit: Optional[np.ndarray] = None,
    B: int = 4999,
    seed: int = 20261128,
) -> Dict:
    """Studentized Webb 6-point Wild/Score Cluster Bootstrap using unit-level influence scores.

    Valid for arbitrary cohort sizes (including singleton cohorts N_g = 1) because psi_vec
    captures exact between-treated-unit heterogeneity plus control-unit covariance.
    Computes:
      - Studentized bootstrap t-statistic distribution:
        t*_b = (sum_i w_{b,i} psi_i) / sqrt(sum_i (w_{b,i} psi_i - mean_stratum)^2)
      - Exact two-sided WCB p-value: (1 + #{|t*_b| >= |t_obs|}) / (B + 1)
      - Percentile and symmetric studentized 95% CIs.
    """
    rng = np.random.default_rng(seed)
    N = len(psi_vec)
    se_obs = math.sqrt(max(float(np.sum(psi_vec ** 2)), 1e-18))
    t_obs = est_obs / se_obs

    W = rng.choice(WEBB_6, size=(N, B))  # N x B
    # Weighted cluster scores under H0 (mean zero by construction within each stratum)
    S = psi_vec[:, None] * W  # N x B
    num_b = np.sum(S, axis=0)  # length B

    # Studentize by stratum-centered bootstrap SE (preserving treated & control stratum structure!)
    if is_treated_unit is not None and np.sum(is_treated_unit) >= 2 and np.sum(~is_treated_unit) >= 2:
        t_mask = is_treated_unit
        c_mask = ~is_treated_unit
        St = S[t_mask, :]
        Sc = S[c_mask, :]
        St_c = St - np.mean(St, axis=0, keepdims=True)
        Sc_c = Sc - np.mean(Sc, axis=0, keepdims=True)
        mt = St.shape[0]
        mc = Sc.shape[0]
        var_b = (mt / (mt - 1.0)) * np.sum(St_c ** 2, axis=0) + (mc / (mc - 1.0)) * np.sum(Sc_c ** 2, axis=0)
    else:
        S_c = S - np.mean(S, axis=0, keepdims=True)
        var_b = (N / max(N - 1.0, 1.0)) * np.sum(S_c ** 2, axis=0)

    se_b = np.sqrt(np.maximum(var_b, 1e-18))
    t_boot = num_b / se_b

    p_wcb = float((1 + np.sum(np.abs(t_boot) >= abs(t_obs))) / (B + 1))
    est_boot = est_obs + num_b
    se_boot = float(np.std(est_boot, ddof=1))
    ci_perc_lo, ci_perc_hi = np.percentile(est_boot, [2.5, 97.5])
    # Symmetric studentized CI
    t_crit_b = float(np.percentile(np.abs(t_boot), 95.0))
    ci_stud_lo = est_obs - t_crit_b * se_obs
    ci_stud_hi = est_obs + t_crit_b * se_obs

    return {
        "est": est_obs,
        "se_jack": se_obs,
        "t_obs": t_obs,
        "p_wcb": p_wcb,
        "se_boot": se_boot,
        "ci_low_perc": float(ci_perc_lo),
        "ci_high_perc": float(ci_perc_hi),
        "ci_low_stud": float(ci_stud_lo),
        "ci_high_stud": float(ci_stud_hi),
        "B": B,
    }


# ---------------------------------------------------------------------------
# 3. Callaway & Sant'Anna (2021) Group-Time ATT (Universal Base Period)
# ---------------------------------------------------------------------------
def callaway_santanna_event_study(
    df: pd.DataFrame,
    unit_col: str,
    time_col: str,
    outcome_col: str,
    cohort_col: str,
    control_group: str = "never_treated",
    event_min: int = -10,
    event_max: int = 20,
    n_boot: int = 1999,
    seed: int = 20261128,
) -> Dict:
    """Callaway & Sant'Anna (2021) ATT(g,t) with exact treated+control cluster influence function."""
    work = df[[unit_col, time_col, outcome_col, cohort_col]].dropna(subset=[unit_col, time_col, outcome_col]).copy()
    work[time_col] = work[time_col].astype(int)
    piv = work.pivot_table(index=unit_col, columns=time_col, values=outcome_col, aggfunc="mean")
    unit_cohort = work.groupby(unit_col)[cohort_col].first().reindex(piv.index)
    is_tr, cohorts = _safe_cohort_int(unit_cohort.values, sentinel=-1)
    unique_cohorts = sorted(set(int(c) for c in cohorts if c > 0))
    years = sorted(piv.columns.astype(int))
    Y_mat = piv[years].values  # N x T
    year_to_j = {y: j for j, y in enumerate(years)}
    N = Y_mat.shape[0]

    att_gt_rows = []
    # For each event time ell, collect unit-level treated tau_i and control influence
    es_rows = []
    psi_by_ell: Dict[int, np.ndarray] = {}

    rng = np.random.default_rng(seed)
    W_mult = rng.choice(WEBB_6, size=(N, n_boot))

    for ell in range(event_min, event_max + 1):
        if ell == -1:
            es_rows.append({
                "event_time": ell, "att": 0.0, "se": 0.0, "ci_low": 0.0, "ci_high": 0.0,
                "p_value": np.nan, "n_treated_units": int(np.sum(is_tr)), "n_cohorts": len(unique_cohorts),
            })
            continue

        tr_indices = []
        tr_taus = []
        ctrl_phi_accum = np.zeros(N, dtype=float)
        n_cohs_ell = 0

        for g in unique_cohorts:
            base_y = g - 1
            t = g + ell
            if base_y not in year_to_j or t not in year_to_j:
                continue
            jb = year_to_j[base_y]
            jt = year_to_j[t]
            g_mask = cohorts == g
            if control_group == "never_treated":
                c_mask = cohorts == -1
            else:
                c_mask = (cohorts == -1) | (cohorts > max(t, g))

            dy = Y_mat[:, jt] - Y_mat[:, jb]
            valid_g = g_mask & np.isfinite(dy)
            valid_c = c_mask & np.isfinite(dy)
            n_g = int(np.sum(valid_g))
            n_c = int(np.sum(valid_c))
            if n_g == 0 or n_c == 0:
                continue

            mu_c = float(np.mean(dy[valid_c]))
            mu_g = float(np.mean(dy[valid_g]))
            att_gt = mu_g - mu_c
            att_gt_rows.append({
                "cohort": g, "year": t, "event_time": ell,
                "att_gt": att_gt, "n_treated": n_g, "n_control": n_c,
            })
            n_cohs_ell += 1

            for idx_i in np.where(valid_g)[0]:
                tr_indices.append(int(idx_i))
                tr_taus.append(float(dy[idx_i] - mu_c))

            # Control unit influence contribution weighted by n_g
            ctrl_phi_accum[valid_c] -= n_g * (dy[valid_c] - mu_c) / n_c

        n_tr_ell = len(tr_indices)
        if n_tr_ell == 0:
            es_rows.append({
                "event_time": ell, "att": np.nan, "se": np.nan, "ci_low": np.nan, "ci_high": np.nan,
                "p_value": np.nan, "n_treated_units": 0, "n_cohorts": 0,
            })
            continue

        att_e = float(np.mean(tr_taus))
        # Exact unit-level influence vector capturing BOTH treated-unit heterogeneity (even for N_g=1!)
        # AND control-unit sampling variance!
        psi_e = ctrl_phi_accum / n_tr_ell
        # Finite-sample dof factor sqrt(n_tr / (n_tr - 1)) for treated stratum
        tr_scale = math.sqrt(n_tr_ell / max(n_tr_ell - 1.0, 1.0)) if n_tr_ell > 1 else 1.0
        for idx_i, tau_i in zip(tr_indices, tr_taus):
            psi_e[idx_i] += tr_scale * (tau_i - att_e) / n_tr_ell
        # Finite-sample dof factor for control stratum
        c_nz = (~is_tr) & (psi_e != 0)
        nc_eff = int(np.sum(c_nz))
        if nc_eff > 1:
            psi_e[c_nz] *= math.sqrt(nc_eff / (nc_eff - 1.0))

        psi_by_ell[ell] = psi_e
        se_e = math.sqrt(max(float(np.sum(psi_e ** 2)), 0.0))
        df_t = max(n_tr_ell - 1, 1)
        t_crit = float(stats.t.ppf(0.975, df_t))
        t_stat = att_e / se_e if se_e > 0 else np.nan
        pval = float(2.0 * stats.t.sf(abs(t_stat), df_t)) if np.isfinite(t_stat) else np.nan
        es_rows.append({
            "event_time": ell, "att": att_e, "se": se_e,
            "ci_low": att_e - t_crit * se_e, "ci_high": att_e + t_crit * se_e,
            "p_value": pval, "n_treated_units": n_tr_ell, "n_cohorts": n_cohs_ell,
        })

    es_df = pd.DataFrame(es_rows)
    windows = {}
    for wname, (w0, w1) in [("post_0_5", (0, 5)), ("post_1_10", (1, 10)), ("post_1_15", (1, 15)), ("post_6_15", (6, 15)), ("post_11_20", (11, 20)), ("post_1_20", (1, 20))]:
        ells = [e for e in range(w0, w1 + 1) if e in psi_by_ell]
        if not ells:
            windows[wname] = {"att": np.nan, "se": np.nan, "p_value": np.nan}
            continue
        est = float(es_df.loc[es_df["event_time"].isin(ells), "att"].mean())
        psi_w = np.mean([psi_by_ell[e] for e in ells], axis=0)
        se_w = math.sqrt(max(float(np.sum(psi_w ** 2)), 0.0))
        wcb = wild_cluster_bootstrap_from_psi(est, psi_w, is_tr, B=n_boot, seed=seed)
        df_t = max(int(np.sum(is_tr)) - 1, 1)
        t_crit = float(stats.t.ppf(0.975, df_t))
        t_stat = est / se_w if se_w > 0 else np.nan
        pval = float(2.0 * stats.t.sf(abs(t_stat), df_t)) if np.isfinite(t_stat) else np.nan
        windows[wname] = {
            "att": est,
            "pct_change": 100.0 * (math.exp(est) - 1.0),
            "se": se_w,
            "ci_low": est - t_crit * se_w,
            "ci_high": est + t_crit * se_w,
            "p_value": pval,
            "p_wcb": wcb["p_wcb"],
        }

    # Compute full joint event-study covariance matrix V_es and joint pre-trend Wald test
    all_ells = list(es_df["event_time"].astype(int))
    Psi_all = np.zeros((N, len(all_ells)), dtype=float)
    for col_i, ell in enumerate(all_ells):
        if ell in psi_by_ell:
            Psi_all[:, col_i] = psi_by_ell[ell]
    V_es = Psi_all.T @ Psi_all

    pre_ells_valid = [i for i, ell in enumerate(all_ells) if ell < -1 and ell in psi_by_ell and np.isfinite(es_df.iloc[i]["att"])]
    if pre_ells_valid:
        b_pre = es_df.iloc[pre_ells_valid]["att"].values.astype(float)
        V_pre = V_es[np.ix_(pre_ells_valid, pre_ells_valid)]
        pre_test = _safe_wald_pretrend_test(b_pre, V_pre, max(N - 1, 1))
    else:
        pre_test = _safe_wald_pretrend_test(np.array([]), np.zeros((0, 0)), max(N - 1, 1))

    return {
        "event_study": es_df,
        "att_gt": pd.DataFrame(att_gt_rows),
        "V_es": V_es,
        "Psi_es": Psi_all,
        "is_treated_unit": is_tr,
        "pre_trend_test": pre_test,
        "window_summaries": windows,
        "n_units": N,
        "n_treated_units": int(np.sum(is_tr)),
        "n_control_units": int(N - np.sum(is_tr)),
    }


# ---------------------------------------------------------------------------
# 4. Stacked 3-Way FE Triple-Difference (DDD) Sun-Abraham IW Estimator
# ---------------------------------------------------------------------------
def _triple_diff_point(
    work: pd.DataFrame,
    unit_col: str,
    time_col: str,
    crop_col: str,
    target_crop: str,
    outcome_col: str,
    cohort_col: str,
    event_times: List[int],
    ref_time: int,
    bin_tails: bool = False,
) -> Tuple[np.ndarray, List[int], List[int]]:
    ut_keys = work[unit_col].astype(str) + "__" + work[time_col].astype(str)
    uc_keys = work[unit_col].astype(str) + "__" + work[crop_col].astype(str)
    ct_keys = work[crop_col].astype(str) + "__" + work[time_col].astype(str)
    _, ut_idx = np.unique(ut_keys.values, return_inverse=True)
    _, uc_idx = np.unique(uc_keys.values, return_inverse=True)
    _, ct_idx = np.unique(ct_keys.values, return_inverse=True)
    n_ut = int(ut_idx.max() + 1)
    n_uc = int(uc_idx.max() + 1)
    n_ct = int(ct_idx.max() + 1)
    n_obs = len(work)

    is_target = (work[crop_col].values == target_crop)
    is_tr_unit, cohort_int = _safe_cohort_int(work[cohort_col].values)
    rel_raw = np.where(is_tr_unit, work[time_col].values - cohort_int, -999999)

    # Identification guard: every treated cohort MUST have >= 1 target-crop observation at ref_time
    treated_cohorts = sorted({int(g) for g, tr, tg in zip(cohort_int, is_tr_unit, is_target) if tr and tg})
    ident_cohorts = {
        g for g in treated_cohorts
        if np.any(is_tr_unit & is_target & (cohort_int == g) & (rel_raw == ref_time))
    }
    unident_cohorts = sorted(set(treated_cohorts) - ident_cohorts)
    if unident_cohorts:
        keep_mask = (~is_tr_unit) | np.isin(cohort_int, list(ident_cohorts))
        work = work.loc[keep_mask]
        if len(work) == 0 or not ident_cohorts:
            return np.full(len(event_times), np.nan, dtype=float), [0] * len(event_times), [0] * len(event_times)
        ut_keys = work[unit_col].astype(str) + "__" + work[time_col].astype(str)
        uc_keys = work[unit_col].astype(str) + "__" + work[crop_col].astype(str)
        ct_keys = work[crop_col].astype(str) + "__" + work[time_col].astype(str)
        _, ut_idx = np.unique(ut_keys.values, return_inverse=True)
        _, uc_idx = np.unique(uc_keys.values, return_inverse=True)
        _, ct_idx = np.unique(ct_keys.values, return_inverse=True)
        n_ut = int(ut_idx.max() + 1)
        n_uc = int(uc_idx.max() + 1)
        n_ct = int(ct_idx.max() + 1)
        n_obs = len(work)
        is_target = (work[crop_col].values == target_crop)
        is_tr_unit, cohort_int = _safe_cohort_int(work[cohort_col].values)
        rel_raw = np.where(is_tr_unit, work[time_col].values - cohort_int, -999999)
    elif not ident_cohorts:
        return np.full(len(event_times), np.nan, dtype=float), [0] * len(event_times), [0] * len(event_times)

    e_min, e_max = min(event_times), max(event_times)
    if bin_tails:
        rel_time = np.where(
            ~is_tr_unit, -999999,
            np.where(rel_raw < e_min, e_min - 1, np.where(rel_raw > e_max, e_max + 1, rel_raw))
        )
    else:
        rel_time = np.where(~is_tr_unit, -999999, rel_raw)

    gl_pairs = sorted({
        (int(g), int(l))
        for g, l, tr, tg in zip(cohort_int, rel_time, is_tr_unit, is_target)
        if tr and tg and l != ref_time
    })
    pair_to_col = {pair: idx for idx, pair in enumerate(gl_pairs)}
    n_gl = len(gl_pairs)

    X_raw = np.zeros((n_obs, n_gl), dtype=float)
    for obs_i, (g, l, tr, tg) in enumerate(zip(cohort_int, rel_time, is_tr_unit, is_target)):
        if tr and tg and l != ref_time:
            X_raw[obs_i, pair_to_col[(int(g), int(l))]] = 1.0

    y_raw = work[outcome_col].values.astype(float)
    y_dm = threeway_demean(y_raw, ut_idx, uc_idx, ct_idx, n_ut, n_uc, n_ct)
    X_dm = threeway_demean(X_raw, ut_idx, uc_idx, ct_idx, n_ut, n_uc, n_ct)

    beta, _, _, _ = linalg.lstsq(X_dm, y_dm, cond=1e-10, lapack_driver="gelsy")

    gl_counts: Dict[Tuple[int, int], int] = {}
    for g, l, tr, tg in zip(cohort_int, rel_time, is_tr_unit, is_target):
        if tr and tg:
            gl_counts[(int(g), int(l))] = gl_counts.get((int(g), int(l)), 0) + 1

    att_vec = np.full(len(event_times), np.nan, dtype=float)
    n_tr_list = []
    n_coh_list = []
    for row_i, ell in enumerate(event_times):
        if ell == ref_time:
            att_vec[row_i] = 0.0
            n_tr_list.append(sum(v for (g, l), v in gl_counts.items() if l == ell))
            n_coh_list.append(sum(1 for (g, l) in gl_counts if l == ell))
            continue
        active = [(g, gl_counts[(g, ell)]) for (g, l) in gl_pairs if l == ell and (g, ell) in gl_counts]
        tot_n = sum(cnt for _, cnt in active)
        n_tr_list.append(tot_n)
        n_coh_list.append(len(active))
        if tot_n > 0:
            att_vec[row_i] = sum((cnt / tot_n) * beta[pair_to_col[(g, ell)]] for g, cnt in active)
    return att_vec, n_tr_list, n_coh_list


def triple_diff_stacked_iw(
    df: pd.DataFrame,
    unit_col: str,
    time_col: str,
    crop_col: str,
    target_crop: str,
    outcome_col: str,
    cohort_col: str,
    event_min: int = -10,
    event_max: int = 20,
    ref_time: int = -1,
    post_windows: Optional[Dict[str, Tuple[int, int]]] = None,
) -> Dict:
    """Stacked 3-Way FE Triple-Difference Sun-Abraham IW with exact CR3J cluster covariance."""
    if post_windows is None:
        post_windows = {
            "post_0_5": (0, 5),
            "post_1_10": (1, 10),
            "post_1_15": (1, 15),
            "post_6_15": (6, 15),
            "post_11_20": (11, 20),
            "post_1_20": (1, 20),
        }

    work = df[[unit_col, time_col, crop_col, outcome_col, cohort_col]].dropna(
        subset=[unit_col, time_col, crop_col, outcome_col]
    ).copy()
    work[time_col] = work[time_col].astype(int)

    has_target = work[work[crop_col] == target_crop].groupby([unit_col, time_col]).size()
    has_placebo = work[work[crop_col] != target_crop].groupby([unit_col, time_col]).size()
    valid_ut = has_target.index.intersection(has_placebo.index)
    work = work.set_index([unit_col, time_col]).loc[valid_ut].reset_index()

    event_times = list(range(event_min, event_max + 1))
    att_full, n_tr_list, n_coh_list = _triple_diff_point(
        work, unit_col, time_col, crop_col, target_crop, outcome_col, cohort_col, event_times, ref_time
    )

    units = sorted(work[unit_col].unique())
    n_units = len(units)
    unit_cohort_map = work.groupby(unit_col)[cohort_col].first().reindex(units).values
    is_tr_unit, _ = _safe_cohort_int(unit_cohort_map)
    n_treated = int(np.sum(is_tr_unit))
    n_control = int(n_units - n_treated)

    loo_mat = np.full((n_units, len(event_times)), np.nan, dtype=float)
    for u_i, u_val in enumerate(units):
        sub_df = work[work[unit_col] != u_val]
        att_u, _, _ = _triple_diff_point(
            sub_df, unit_col, time_col, crop_col, target_crop, outcome_col, cohort_col, event_times, ref_time
        )
        loo_mat[u_i, :] = att_u

    V_es, Psi_es = _stratified_jackknife_cov(att_full, loo_mat, is_tr_unit)
    df_t = max(n_treated - 1, 1)
    t_crit = float(stats.t.ppf(0.975, df_t))

    et_rows = []
    for row_i, ell in enumerate(event_times):
        est = float(att_full[row_i])
        if ell == ref_time:
            et_rows.append({
                "event_time": ell, "att": 0.0, "se": 0.0, "ci_low": 0.0, "ci_high": 0.0,
                "p_value": np.nan, "n_treated_units": n_tr_list[row_i], "n_cohorts": n_coh_list[row_i],
            })
            continue
        if not np.isfinite(est):
            et_rows.append({
                "event_time": ell, "att": np.nan, "se": np.nan, "ci_low": np.nan, "ci_high": np.nan,
                "p_value": np.nan, "n_treated_units": 0, "n_cohorts": 0,
            })
            continue
        se = math.sqrt(max(float(V_es[row_i, row_i]), 0.0))
        t_stat = est / se if se > 0 else np.nan
        pval = float(2.0 * stats.t.sf(abs(t_stat), df_t)) if np.isfinite(t_stat) else np.nan
        et_rows.append({
            "event_time": ell, "att": est, "se": se,
            "ci_low": est - t_crit * se, "ci_high": est + t_crit * se,
            "p_value": pval, "n_treated_units": n_tr_list[row_i], "n_cohorts": n_coh_list[row_i],
        })
    es_df = pd.DataFrame(et_rows)

    pre_idx = [i for i, ell in enumerate(event_times) if ell < ref_time and np.isfinite(att_full[i])]
    if pre_idx:
        b_pre = att_full[pre_idx]
        V_pre = V_es[np.ix_(pre_idx, pre_idx)]
        pre_test = _safe_wald_pretrend_test(b_pre, V_pre, max(n_units - 1, 1))
        wald_stat = pre_test["wald_stat"]
        pre_df = pre_test["df1"]
        pre_p_f = pre_test["p_f"]
        pre_p_chi2 = pre_test["p_chi2"]
    else:
        pre_test = _safe_wald_pretrend_test(np.array([]), np.zeros((0, 0)), max(n_units - 1, 1))
        wald_stat, pre_df, pre_p_f, pre_p_chi2 = np.nan, 0, np.nan, np.nan

    window_summaries = {}
    window_psi = {}
    for wname, (w0, w1) in post_windows.items():
        w_idx = [i for i, ell in enumerate(event_times) if w0 <= ell <= w1 and ell != ref_time and np.isfinite(att_full[i])]
        if not w_idx:
            window_summaries[wname] = {"att": np.nan, "se": np.nan, "p_value": np.nan}
            continue
        est = float(np.mean(att_full[w_idx]))
        psi_w = np.mean(Psi_es[:, w_idx], axis=1)
        window_psi[wname] = psi_w
        se = math.sqrt(max(float(np.sum(psi_w ** 2)), 0.0))
        t_stat = est / se if se > 0 else np.nan
        pval = float(2.0 * stats.t.sf(abs(t_stat), df_t)) if np.isfinite(t_stat) else np.nan
        window_summaries[wname] = {
            "att": est,
            "pct_change": 100.0 * (math.exp(est) - 1.0),
            "se": se,
            "t_stat": t_stat,
            "ci_low": est - t_crit * se,
            "ci_high": est + t_crit * se,
            "pct_ci_low": 100.0 * (math.exp(est - t_crit * se) - 1.0),
            "pct_ci_high": 100.0 * (math.exp(est + t_crit * se) - 1.0),
            "p_value": pval,
            "n_event_times": len(w_idx),
        }

    return {
        "event_study": es_df,
        "V_es": V_es,
        "Psi_es": Psi_es,
        "units": units,
        "is_treated_unit": is_tr_unit,
        "loo_mat": loo_mat,
        "event_times": event_times,
        "window_summaries": window_summaries,
        "window_psi": window_psi,
        "pre_trend_test": pre_test,
        "n_obs": len(work),
        "n_units": n_units,
        "n_treated_units": n_treated,
        "n_control_units": n_control,
    }


# ---------------------------------------------------------------------------
# 5. Fisher Randomization Inference (Staggered Timing Permutation Test)
# ---------------------------------------------------------------------------
def fisher_randomization_inference(
    df: pd.DataFrame,
    unit_col: str,
    time_col: str,
    outcome_col: str,
    cohort_col: str,
    window: Tuple[int, int] = (1, 15),
    n_perm: int = 5000,
    seed: int = 20261128,
) -> Dict:
    work = df[[unit_col, time_col, outcome_col, cohort_col]].dropna(subset=[unit_col, time_col, outcome_col]).copy()
    work[time_col] = work[time_col].astype(int)
    units = sorted(work[unit_col].unique())
    years = sorted(work[time_col].unique())
    unit_cohorts = work.groupby(unit_col)[cohort_col].first().reindex(units).values
    piv = work.pivot_table(index=unit_col, columns=time_col, values=outcome_col, aggfunc="mean").reindex(index=units, columns=years)
    Y = piv.values
    year_to_j = {y: j for j, y in enumerate(years)}

    def _fast_cs_window_stat(coh_vec: np.ndarray) -> float:
        is_tr, c_int = _safe_cohort_int(coh_vec, sentinel=-1)
        ctrl_mask = ~is_tr
        tr_cohorts = np.unique(c_int[is_tr])
        ell_sums = {}
        ell_w = {}
        for g in tr_cohorts:
            if (g - 1) not in year_to_j:
                continue
            jb = year_to_j[g - 1]
            g_mask = is_tr & (c_int == g)
            for ell in range(window[0], window[1] + 1):
                t = g + ell
                if t not in year_to_j:
                    continue
                jt = year_to_j[t]
                dy = Y[:, jt] - Y[:, jb]
                vg = dy[g_mask]
                vg = vg[np.isfinite(vg)]
                vc = dy[ctrl_mask]
                vc = vc[np.isfinite(vc)]
                if len(vg) == 0 or len(vc) == 0:
                    continue
                att_gt = float(np.mean(vg) - np.mean(vc))
                ell_sums[ell] = ell_sums.get(ell, 0.0) + len(vg) * att_gt
                ell_w[ell] = ell_w.get(ell, 0) + len(vg)
        if not ell_w:
            return np.nan
        return float(np.mean([ell_sums[e] / ell_w[e] for e in ell_w]))

    obs_stat = _fast_cs_window_stat(unit_cohorts)
    rng = np.random.default_rng(seed)
    perm_stats = np.empty(n_perm, dtype=float)
    for b in range(n_perm):
        perm_coh = rng.permutation(unit_cohorts)
        perm_stats[b] = _fast_cs_window_stat(perm_coh)

    valid = perm_stats[np.isfinite(perm_stats)]
    p_two = float((1 + np.sum(np.abs(valid) >= abs(obs_stat))) / (len(valid) + 1))
    p_one_neg = float((1 + np.sum(valid <= obs_stat)) / (len(valid) + 1))
    return {
        "obs_stat": obs_stat,
        "perm_mean": float(np.mean(valid)),
        "perm_sd": float(np.std(valid, ddof=1)),
        "perm_q025": float(np.percentile(valid, 2.5)),
        "perm_q975": float(np.percentile(valid, 97.5)),
        "p_ri_two_sided": p_two,
        "p_ri_one_sided_neg": p_one_neg,
        "n_valid_perms": int(len(valid)),
    }


# ---------------------------------------------------------------------------
# 6. Rambachan & Roth (2023) HonestDiD Sensitivity (Exact LP + FLCI)
# ---------------------------------------------------------------------------
def honest_did_sensitivity(
    beta_es: np.ndarray,
    V_es: np.ndarray,
    event_times: Sequence[int],
    post_window: Tuple[int, int] = (1, 15),
    pre_window: Tuple[int, int] = (-10, -2),
    ref_time: int = -1,
    mbar_grid: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0),
    m_sd_grid: Sequence[float] = (0.0, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05),
    alpha: float = 0.05,
) -> Dict:
    et = list(event_times)
    et_to_i = {e: i for i, e in enumerate(et)}

    pre_ells = [e for e in range(pre_window[0], pre_window[1] + 1) if e in et_to_i and np.isfinite(beta_es[et_to_i[e]])]
    post_ells = [e for e in range(post_window[0], post_window[1] + 1) if e in et_to_i and np.isfinite(beta_es[et_to_i[e]])]
    t_min = min(pre_ells)
    t_max = max(post_ells)
    full_ells = list(range(t_min, t_max + 1))
    n_full = len(full_ells)
    f_idx = {e: i for i, e in enumerate(full_ells)}

    post_indices = [et_to_i[e] for e in post_ells]
    l_post = np.ones(len(post_indices), dtype=float) / len(post_indices)
    theta_hat = float(l_post @ beta_es[post_indices])
    se_theta = math.sqrt(max(float(l_post @ V_es[np.ix_(post_indices, post_indices)] @ l_post), 1e-18))

    pre_chain = pre_ells + [ref_time]
    pre_vals = [float(beta_es[et_to_i[e]]) if e != ref_time else 0.0 for e in pre_chain]
    pre_diffs = np.abs(np.diff(pre_vals))
    max_pre_diff = float(np.max(pre_diffs)) if len(pre_diffs) > 0 else 0.0

    # Exact pre-period first-difference operator D_pre so Sigma_dpre = D_pre @ V_es @ D_pre.T
    # rigorously captures BOTH pre-period variance AND cross-period pre-trend covariance!
    m_pre_d = max(len(pre_chain) - 1, 0)
    D_pre = np.zeros((m_pre_d, len(et)), dtype=float)
    for row_d, (a, b) in enumerate(zip(pre_chain[:-1], pre_chain[1:])):
        if a != ref_time:
            D_pre[row_d, et_to_i[a]] -= 1.0
        if b != ref_time:
            D_pre[row_d, et_to_i[b]] += 1.0
    if m_pre_d > 0:
        d_pre_vec = D_pre @ beta_es
        Sigma_dpre = D_pre @ V_es @ D_pre.T
        Sigma_dpre = 0.5 * (Sigma_dpre + Sigma_dpre.T)
        # Ensure numerical PSD for exact simultaneous quantile simulation
        eigvals, eigvecs = np.linalg.eigh(Sigma_dpre)
        Sigma_dpre_psd = (eigvecs * np.maximum(eigvals, 0.0)) @ eigvecs.T
        pre_diff_ses = [math.sqrt(max(float(Sigma_dpre[k, k]), 0.0)) for k in range(m_pre_d)]
        # Valid Rambachan & Roth (2023) two-step simultaneous confidence bound on max_r |Delta delta_r|:
        # Split alpha = alpha_1 + alpha_2 (alpha_1 = alpha/5, alpha_2 = 4*alpha/5).
        alpha_1 = alpha / 5.0
        alpha_2 = alpha - alpha_1
        rng_hd = np.random.default_rng(20261128)
        L_d = eigvecs * np.sqrt(np.maximum(eigvals, 0.0))
        Z_draws = rng_hd.standard_normal(size=(25000, m_pre_d))
        d_draws = d_pre_vec[None, :] + Z_draws @ L_d.T
        d_pre_joint_ub = float(np.quantile(np.max(np.abs(d_draws), axis=1), 1.0 - alpha_1))
    else:
        pre_diff_ses = []
        alpha_1 = alpha / 5.0
        alpha_2 = alpha - alpha_1
        d_pre_joint_ub = 0.0

    rms_pre_diff = float(np.sqrt(np.mean(pre_diffs ** 2))) if len(pre_diffs) > 0 else 0.0
    d_pre_conserv = d_pre_joint_ub

    c_bias = np.zeros(n_full, dtype=float)
    for e in post_ells:
        c_bias[f_idx[e]] = 1.0 / len(post_ells)

    z_alpha = float(stats.norm.ppf(1.0 - alpha / 2.0))
    z_alpha2 = float(stats.norm.ppf(1.0 - alpha_2 / 2.0))

    def folded_normal_cv(b_over_s: float, alph: float = 0.05) -> float:
        if b_over_s <= 1e-9:
            return float(stats.norm.ppf(1.0 - alph / 2.0))
        def err(c):
            return (stats.norm.cdf(c - b_over_s) - stats.norm.cdf(-c - b_over_s)) - (1.0 - alph)
        return float(optimize.brentq(err, 0.0, b_over_s + 10.0))

    mean_post_horizon = float(np.mean([e - ref_time for e in post_ells]))
    rm_rows = []
    for mbar in mbar_grid:
        # Primary RM inference: valid joint-covariance two-step CI incorporating V_pre AND V_post
        A_ub, b_ub = [], []
        for t in range(ref_time + 1, t_max + 1):
            row_p = np.zeros(n_full)
            row_p[f_idx[t]] = 1.0
            row_p[f_idx[t - 1]] = -1.0
            A_ub.append(row_p)
            b_ub.append(mbar * d_pre_joint_ub)
            A_ub.append(-row_p)
            b_ub.append(mbar * d_pre_joint_ub)
        A_eq = np.zeros((1, n_full))
        A_eq[0, f_idx[ref_time]] = 1.0
        res_max = optimize.linprog(-c_bias, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=np.array([0.0]), bounds=(None, None), method="highs")
        max_bias_joint = float(-res_max.fun)
        half_len_joint = folded_normal_cv(max_bias_joint / se_theta, alpha_2) * se_theta

        # Plug-in diagnostic ONLY (ignores pre-period variance V_pre; never primary)
        max_bias_plugin = mbar * max_pre_diff * mean_post_horizon
        half_len_plugin = folded_normal_cv(max_bias_plugin / se_theta, alpha) * se_theta
        rm_rows.append({
            "Mbar": float(mbar),
            "max_bias": max_bias_joint,
            "id_set_low": theta_hat - max_bias_joint,
            "id_set_high": theta_hat + max_bias_joint,
            "flci_low": theta_hat - half_len_joint,
            "flci_high": theta_hat + half_len_joint,
            "excludes_zero": bool((theta_hat + half_len_joint) < 0.0 or (theta_hat - half_len_joint) > 0.0),
            "plug_in_ignores_pre_var_low": theta_hat - half_len_plugin,
            "plug_in_ignores_pre_var_high": theta_hat + half_len_plugin,
        })

    def _flci_touch_zero(mbar_val: float, d_scale: float, alph_use: float) -> float:
        mb = mbar_val * d_scale * mean_post_horizon
        hl = folded_normal_cv(mb / se_theta, alph_use) * se_theta
        return abs(theta_hat) - hl

    if abs(theta_hat) <= z_alpha2 * se_theta or d_pre_joint_ub <= 1e-12:
        mbar_breakdown = 0.0 if abs(theta_hat) <= z_alpha2 * se_theta else float("inf")
    else:
        hi_j = 1.0
        while _flci_touch_zero(hi_j, d_pre_joint_ub, alpha_2) > 0 and hi_j < 1e4:
            hi_j *= 2.0
        mbar_breakdown = float(optimize.brentq(lambda m: _flci_touch_zero(m, d_pre_joint_ub, alpha_2), 0.0, hi_j))

    if abs(theta_hat) <= z_alpha * se_theta or max_pre_diff <= 1e-12:
        mbar_breakdown_plugin = 0.0 if abs(theta_hat) <= z_alpha * se_theta else float("inf")
    else:
        hi_p = 1.0
        while _flci_touch_zero(hi_p, max_pre_diff, alpha) > 0 and hi_p < 1e4:
            hi_p *= 2.0
        mbar_breakdown_plugin = float(optimize.brentq(lambda m: _flci_touch_zero(m, max_pre_diff, alpha), 0.0, hi_p))
    mbar_breakdown_cons = mbar_breakdown

    # Delta^SD(M): Smoothness restriction with linear trend extrapolated from pre-period
    pre_t = np.array([e - ref_time for e in pre_ells], dtype=float)
    pre_b = np.array([beta_es[et_to_i[e]] for e in pre_ells], dtype=float)
    w_slope = pre_t / np.sum(pre_t ** 2) if np.sum(pre_t ** 2) > 0 else np.zeros_like(pre_t)
    mean_post_t = float(np.mean([e - ref_time for e in post_ells]))
    theta_lin = theta_hat - mean_post_t * float(w_slope @ pre_b)
    c_lin = np.zeros(len(et), dtype=float)
    for idx_p in post_indices:
        c_lin[idx_p] += 1.0 / len(post_indices)
    for e_pre, ws in zip(pre_ells, w_slope):
        c_lin[et_to_i[e_pre]] -= mean_post_t * ws
    se_lin = math.sqrt(max(float(c_lin @ V_es @ c_lin), 1e-18))

    c_lin_full = np.zeros(n_full, dtype=float)
    for e in post_ells:
        c_lin_full[f_idx[e]] += 1.0 / len(post_ells)
    for e_pre, ws in zip(pre_ells, w_slope):
        c_lin_full[f_idx[e_pre]] -= mean_post_t * ws

    A_sd = []
    for k_i in range(1, n_full - 1):
        row = np.zeros(n_full)
        row[k_i - 1] = 1.0
        row[k_i] = -2.0
        row[k_i + 1] = 1.0
        A_sd.append(row)
        A_sd.append(-row)
    A_sd = np.array(A_sd)
    A_eq_sd = np.zeros((1, n_full))
    A_eq_sd[0, f_idx[ref_time]] = 1.0
    res_sd1 = optimize.linprog(
        -c_lin_full, A_ub=A_sd, b_ub=np.ones(len(A_sd)),
        A_eq=A_eq_sd, b_eq=np.array([0.0]), bounds=(None, None), method="highs"
    )
    unit_sd_bias = float(-res_sd1.fun) if res_sd1.success else np.nan

    sd_rows = []
    for m_sd in m_sd_grid:
        mb = m_sd * unit_sd_bias
        hl = folded_normal_cv(mb / se_lin, alpha) * se_lin
        sd_rows.append({
            "M_sd": float(m_sd),
            "theta_lin": theta_lin,
            "se_lin": se_lin,
            "max_bias": mb,
            "flci_low": theta_lin - hl,
            "flci_high": theta_lin + hl,
            "excludes_zero": bool((theta_lin + hl) < 0.0 or (theta_lin - hl) > 0.0),
        })

    if abs(theta_lin) <= z_alpha * se_lin or not np.isfinite(unit_sd_bias) or unit_sd_bias <= 1e-12:
        m_sd_breakdown = 0.0
    else:
        hi_m = 0.01
        while (abs(theta_lin) - folded_normal_cv(hi_m * unit_sd_bias / se_lin, alpha) * se_lin) > 0 and hi_m < 10.0:
            hi_m *= 2.0
        m_sd_breakdown = float(optimize.brentq(
            lambda m: abs(theta_lin) - folded_normal_cv(m * unit_sd_bias / se_lin, alpha) * se_lin, 0.0, hi_m
        ))

    return {
        "method_identity": "custom_python_bonferroni_two_step_not_official_RR",
        "theta_hat": theta_hat,
        "se_theta": se_theta,
        "max_pre_diff": max_pre_diff,
        "rms_pre_diff": rms_pre_diff,
        "d_pre_joint_ub": d_pre_joint_ub,
        "d_pre_conserv": d_pre_conserv,
        "mbar_breakdown": mbar_breakdown,
        "mbar_breakdown_plugin_ignores_pre_var": mbar_breakdown_plugin,
        "mbar_breakdown_conserv": mbar_breakdown_cons,
        "m_sd_breakdown": m_sd_breakdown,
        "theta_lin": theta_lin,
        "se_lin": se_lin,
        "relative_magnitudes": rm_rows,
        "smoothness_sd": sd_rows,
    }


def _find_rscript() -> Optional[str]:
    found = shutil.which("Rscript")
    if found:
        return found
    for cand in [
        r"C:\Program Files\R\R-4.4.1\bin\x64\Rscript.exe",
        r"C:\Program Files\R\R-4.4.2\bin\x64\Rscript.exe",
        r"C:\Program Files\R\R-4.4.0\bin\x64\Rscript.exe",
    ]:
        if os.path.exists(cand):
            return cand
    r_root = Path(r"C:\Program Files\R")
    if r_root.exists():
        matches = sorted(r_root.glob("R-*/bin/x64/Rscript.exe"), reverse=True)
        if matches:
            return str(matches[0])
    return None


def honest_did_official_r(
    beta_es: np.ndarray,
    V_es: np.ndarray,
    event_times: Sequence[int],
    post_window: Tuple[int, int] = (1, 15),
    pre_window: Tuple[int, int] = (-10, -2),
    ref_time: int = -1,
    mbar_grid: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0),
    m_sd_grid: Sequence[float] = (0.0, 0.005, 0.01, 0.02, 0.05),
    alpha: float = 0.05,
    method_rm: str = "C-LF",
    method_sd: str = "FLCI",
    rscript_path: Optional[str] = None,
    expected_version: Optional[str] = "0.2.8",
    support_post_window: Optional[Tuple[int, int]] = None,
    grid_points: int = 1000,
    grid_se_mult: float = 20.0,
    return_payload: bool = False,
) -> Dict:
    """Official CRAN Rambachan & Roth (2023) HonestDiD wrapper via Rscript bridge (V2.3 Amended).

    Preserves consecutive event-time spacing around ref_time:
    - Pre-periods: consecutive integers [pre_window[0], ..., ref_time - 1]
    - Post-periods: consecutive integers [ref_time + 1, ..., support_max] where support_max
      is support_post_window[1] if supplied (retaining post-target nuisance horizons at
      l_vec weight 0.0 for balanced-horizon contrasts!) else post_window[1].
    - Explicitly detects and flags RM grid-boundary censoring (row_status='grid_censored_unresolved')
      whenever returned lb or ub touches the finite search-grid limits [grid_lb, grid_ub].
    - Separates 'no grid point excludes zero' (None) from 'only Mbar=0/M=0 excludes zero' (0.0),
      and records directional sign ('negative' vs 'positive') of zero-excluding intervals.
    """
    import hashlib

    rscript = rscript_path or _find_rscript()
    bridge = Path(__file__).resolve().parent / "r_honestdid_bridge.R"
    if not rscript or not bridge.exists():
        raise RuntimeError(f"Official R HonestDiD unavailable (rscript={rscript}, bridge={bridge})")

    et = list(event_times)
    et_to_i = {int(e): i for i, e in enumerate(et)}
    pre_ells = list(range(pre_window[0], ref_time))
    supp_hi = int(support_post_window[1]) if support_post_window is not None else int(post_window[1])
    if supp_hi < int(post_window[1]):
        raise ValueError(f"support_post_window upper bound {supp_hi} < post_window upper bound {post_window[1]}")
    post_ells_full = list(range(ref_time + 1, supp_hi + 1))

    missing_pre = [e for e in pre_ells if e not in et_to_i or not np.isfinite(beta_es[et_to_i[e]])]
    missing_post = [e for e in post_ells_full if e not in et_to_i or not np.isfinite(beta_es[et_to_i[e]])]
    if missing_pre or missing_post:
        raise ValueError(
            f"Official HonestDiD requires consecutive finite pre/post event times; "
            f"missing pre={missing_pre}, missing post={missing_post}"
        )

    keep_ells = pre_ells + post_ells_full
    keep_idx = [et_to_i[e] for e in keep_ells]
    betahat = np.asarray(beta_es, dtype=float)[keep_idx]
    sigma = np.asarray(V_es, dtype=float)[np.ix_(keep_idx, keep_idx)]
    sigma = 0.5 * (sigma + sigma.T)

    # Target vector l_vec over consecutive post_ells_full (0 weight on ell=0 AND any post-target nuisance horizons!)
    target_mask = [post_window[0] <= e <= post_window[1] for e in post_ells_full]
    n_target = sum(target_mask)
    if n_target == 0:
        raise ValueError(f"No post periods inside post_window={post_window}")
    l_vec = [1.0 / n_target if m else 0.0 for m in target_mask]

    payload = {
        "betahat": betahat.tolist(),
        "sigma": sigma.tolist(),
        "numPrePeriods": len(pre_ells),
        "numPostPeriods": len(post_ells_full),
        "l_vec": l_vec,
        "Mbarvec": [float(m) for m in mbar_grid],
        "Mvec": [float(m) for m in m_sd_grid],
        "alpha": float(alpha),
        "method_rm": method_rm,
        "method_sd": method_sd,
        "gridPoints": int(grid_points),
        "grid_se_mult": float(grid_se_mult),
    }
    bridge_sha = hashlib.sha256(bridge.read_bytes()).hexdigest()
    input_sha256 = hashlib.sha256(
        (json.dumps(payload, sort_keys=True) + "|" + bridge_sha).encode("utf-8")
    ).hexdigest()

    with tempfile.TemporaryDirectory() as td:
        in_json = Path(td) / "in.json"
        out_json = Path(td) / "out.json"
        in_json.write_text(json.dumps(payload), encoding="utf-8")
        proc = subprocess.run(
            [rscript, "--vanilla", str(bridge), str(in_json), str(out_json)],
            capture_output=True, text=True, check=False,
        )
        if proc.returncode != 0 or not out_json.exists():
            raise RuntimeError(
                f"Official R HonestDiD bridge failed (rc={proc.returncode}): {proc.stderr.strip()}"
            )
        raw = json.loads(out_json.read_text(encoding="utf-8"))

    # Normalize RM and SD tables (handle single-row jsonlite dict vs list of dicts)
    def _as_list(obj):
        if obj is None:
            return []
        if isinstance(obj, list):
            return obj
        if isinstance(obj, dict):
            return [obj]
        return []

    grid_lb = raw.get("grid_lb")
    grid_ub = raw.get("grid_ub")
    grid_step = raw.get("grid_step")
    if grid_lb is None or grid_ub is None:
        # Backward compatibility for mocked R outputs in unit tests
        sigma_post = sigma[len(pre_ells):, len(pre_ells):]
        se_t = math.sqrt(max(float(np.dot(l_vec, sigma_post @ l_vec)), 1e-18))
        grid_lb = -grid_se_mult * se_t
        grid_ub = grid_se_mult * se_t
        grid_step = (grid_ub - grid_lb) / max(grid_points - 1, 1)
    else:
        grid_lb = float(grid_lb)
        grid_ub = float(grid_ub)
        grid_step = float(grid_step) if grid_step is not None else (grid_ub - grid_lb) / max(grid_points - 1, 1)
    boundary_tol = max(1.5 * grid_step, 1e-5)

    def _parse_ci_rows(raw_rows, key_name, default_method, default_delta, check_grid_boundary=False):
        parsed = []
        n_valid = 0
        n_invalid = 0
        n_censored = 0
        for r in _as_list(raw_rows):
            raw_lb = r.get("lb")
            raw_ub = r.get("ub")
            lb = float(raw_lb) if raw_lb is not None else np.nan
            ub = float(raw_ub) if raw_ub is not None else np.nan
            hits_lb = False
            hits_ub = False
            if np.isnan(lb) or np.isnan(ub):
                row_status = "missing_or_empty_ci"
                is_empty, is_unbounded, is_inverted, is_censored = True, False, False, False
                excl_zero = False
                excl_sign = "none"
                n_invalid += 1
            elif np.isinf(lb) or np.isinf(ub):
                row_status = "unbounded_ci"
                is_empty, is_unbounded, is_inverted, is_censored = False, True, (lb > ub), False
                excl_zero = False if is_inverted else bool(ub < 0.0 or lb > 0.0)
                excl_sign = "negative" if (excl_zero and ub < 0.0) else ("positive" if (excl_zero and lb > 0.0) else "none")
                n_invalid += 1
            elif lb > ub:
                row_status = "invalid_inverted_ci"
                is_empty, is_unbounded, is_inverted, is_censored = True, False, True, False
                excl_zero = False
                excl_sign = "none"
                n_invalid += 1
            else:
                if check_grid_boundary:
                    hits_lb = bool((lb - grid_lb) <= boundary_tol)
                    hits_ub = bool((grid_ub - ub) <= boundary_tol)
                is_censored = bool(hits_lb or hits_ub)
                is_empty, is_unbounded, is_inverted = False, False, False
                if is_censored:
                    row_status = "grid_censored_unresolved"
                    n_censored += 1
                    # Conservative: if censored on an endpoint that could cross zero, never claim excludes_zero
                    excl_zero = bool((ub < 0.0 and not hits_ub) or (lb > 0.0 and not hits_lb))
                    excl_sign = "negative" if (excl_zero and ub < 0.0) else ("positive" if (excl_zero and lb > 0.0) else "none")
                else:
                    row_status = "ok"
                    excl_zero = bool(ub < 0.0 or lb > 0.0)
                    excl_sign = "negative" if (excl_zero and ub < 0.0) else ("positive" if (excl_zero and lb > 0.0) else "none")
                    n_valid += 1
            parsed.append({
                key_name: float(r[key_name]),
                "ci_low": lb,
                "ci_high": ub,
                "row_status": row_status,
                "grid_censored": is_censored,
                "hits_grid_lb": hits_lb,
                "hits_grid_ub": hits_ub,
                "empty_ci": is_empty,
                "unbounded_ci": is_unbounded,
                "invalid_inverted_ci": is_inverted,
                "excludes_zero": excl_zero,
                "excludes_zero_sign": excl_sign,
                "method": r.get("method", default_method),
                "Delta": r.get("Delta", default_delta),
            })
        return parsed, n_valid, n_invalid, n_censored

    rm_rows, rm_n_valid, rm_n_invalid, rm_n_censored = _parse_ci_rows(
        raw.get("rm_results"), "Mbar", method_rm, "DeltaRM", check_grid_boundary=True
    )
    sd_rows, sd_n_valid, sd_n_invalid, sd_n_censored = _parse_ci_rows(
        raw.get("sd_results"), "M", method_sd, "DeltaSD", check_grid_boundary=False
    )

    got_ver = str(raw.get("honestdid_version", "unknown"))
    if expected_version is not None and got_ver != expected_version:
        raise RuntimeError(
            f"Official R HonestDiD version mismatch: got {got_ver}, expected pinned {expected_version}"
        )

    rm_err = raw.get("rm_error")
    sd_err = raw.get("sd_error")

    def _grid_status(err, rows, n_valid, n_invalid, n_censored, n_req):
        if n_req == 0:
            return "not_requested"
        if err:
            return "error"
        if len(rows) == 0 or (n_valid == 0 and n_censored == 0):
            if any(r.get("invalid_inverted_ci") for r in rows):
                return "invalid_inverted_ci"
            if any(r.get("unbounded_ci") for r in rows):
                return "unbounded_confidence_set"
            return "empty_confidence_set"
        if n_invalid > 0 or len(rows) < n_req:
            return "partial_grid_failure"
        if n_censored > 0:
            return "grid_censored_partial" if n_valid > 0 else "grid_censored_all"
        return "ok"

    rm_status = _grid_status(rm_err, rm_rows, rm_n_valid, rm_n_invalid, rm_n_censored, len(mbar_grid))
    sd_status = _grid_status(sd_err, sd_rows, sd_n_valid, sd_n_invalid, sd_n_censored, len(m_sd_grid))
    rm_usable = rm_status in ("ok", "partial_grid_failure", "grid_censored_partial", "grid_censored_all")
    sd_usable = sd_status in ("ok", "partial_grid_failure", "grid_censored_partial", "grid_censored_all")

    # Separate None (never excludes zero, even at Mbar=0/M=0!) from 0.0 (excludes zero ONLY at 0.0!),
    # and track negative vs any-sign zero exclusion cleanly.
    excl_rm_any = [r["Mbar"] for r in rm_rows if r["row_status"] == "ok" and r["excludes_zero"]]
    excl_rm_neg = [r["Mbar"] for r in rm_rows if r["row_status"] == "ok" and r["excludes_zero_sign"] == "negative"]
    excl_sd_any = [r["M"] for r in sd_rows if r["row_status"] == "ok" and r["excludes_zero"]]
    excl_sd_neg = [r["M"] for r in sd_rows if r["row_status"] == "ok" and r["excludes_zero_sign"] == "negative"]

    def _as_str_list(obj):
        """Warning-specific normalizer: preserves 0, 1 (auto_unbox scalar str), or multi warnings."""
        if obj is None:
            return []
        if isinstance(obj, str):
            return [obj] if obj.strip() else []
        if isinstance(obj, list):
            return [str(v) for v in obj if v is not None and str(v).strip()]
        return [str(obj)]

    rm_warns_norm = _as_str_list(raw.get("rm_warnings"))
    sd_warns_norm = _as_str_list(raw.get("sd_warnings"))
    sd_has_solver_warn = any(
        ("inaccurate" in w.lower()) or ("solver" in w.lower()) for w in sd_warns_norm
    )
    rm_has_open_warn = any("open" in w.lower() for w in rm_warns_norm)

    res_dict = {
        "method_identity": f"official_R_HonestDiD_v{got_ver}",
        "r_version": raw.get("r_version"),
        "honestdid_version": got_ver,
        "solver_versions": raw.get("solver_versions", {}),
        "session_platform": raw.get("session_platform"),
        "session_info_text": raw.get("session_info_text"),
        "input_sha256": input_sha256,
        "method_rm": method_rm,
        "method_sd": method_sd,
        "event_times_passed": keep_ells,
        "pre_event_times": pre_ells,
        "post_event_times": post_ells_full,
        "target_post_window": [int(post_window[0]), int(post_window[1])],
        "support_post_window": [int(post_ells_full[0]), int(post_ells_full[-1])],
        "l_vec": l_vec,
        "theta_hat": float(np.dot(l_vec, betahat[len(pre_ells):])),
        "grid_points": int(raw.get("grid_points", grid_points)),
        "grid_lb": round(grid_lb, 8),
        "grid_ub": round(grid_ub, 8),
        "grid_step": round(grid_step, 8),
        "relative_magnitudes": rm_rows,
        "smoothness_sd": sd_rows,
        "rm_status": rm_status,
        "sd_status": sd_status,
        "sd_has_solver_warning": sd_has_solver_warn,
        "rm_has_open_ci_warning": rm_has_open_warn,
        "rm_n_valid": rm_n_valid,
        "rm_n_grid_censored": rm_n_censored,
        "rm_n_invalid": rm_n_invalid,
        "sd_n_valid": sd_n_valid,
        "sd_n_grid_censored": sd_n_censored,
        "sd_n_invalid": sd_n_invalid,
        "mbar_max_grid_excluding_zero": (max(excl_rm_any) if excl_rm_any else None) if rm_usable else np.nan,
        "mbar_max_grid_excluding_zero_neg": (max(excl_rm_neg) if excl_rm_neg else None) if rm_usable else np.nan,
        "m_sd_max_grid_excluding_zero": (max(excl_sd_any) if excl_sd_any else None) if sd_usable else np.nan,
        "m_sd_max_grid_excluding_zero_neg": (max(excl_sd_neg) if excl_sd_neg else None) if sd_usable else np.nan,
        "rm_warnings": rm_warns_norm,
        "sd_warnings": sd_warns_norm,
        "r_stderr": proc.stderr.strip(),
        "rm_error": rm_err,
        "sd_error": sd_err,
    }
    if return_payload:
        res_dict["input_payload"] = payload
    return res_dict


# ---------------------------------------------------------------------------
# 7. Augmented Synthetic Control Method (ASCM; Ben-Michael et al. 2021)
# ---------------------------------------------------------------------------
def augmented_synthetic_control(
    panel_wide: pd.DataFrame,
    treated_unit: str,
    t0: int,
    donor_units: Sequence[str],
    pre_window: Tuple[int, int] = (-10, -1),
    post_window: Tuple[int, int] = (1, 15),
    ridge_lambdas: Sequence[float] = (0.01, 0.1, 0.5, 1.0, 5.0, 20.0, 100.0),
    fixed_donor_weights: Optional[Dict[str, float]] = None,
) -> Dict:
    pre_years = [y for y in range(t0 + pre_window[0], t0 + pre_window[1] + 1) if y in panel_wide.columns]
    post_years = [y for y in range(t0 + post_window[0], t0 + post_window[1] + 1) if y in panel_wide.columns]
    all_years = pre_years + post_years

    if treated_unit not in panel_wide.index or len(pre_years) < 4 or len(post_years) < 3:
        return {"error": "insufficient_coverage"}

    valid_donors = [
        d for d in donor_units
        if d in panel_wide.index and d != treated_unit
        and np.all(np.isfinite(panel_wide.loc[d, pre_years].values))
        and np.all(np.isfinite(panel_wide.loc[d, post_years].values))
    ]
    if fixed_donor_weights is not None:
        # Guardrail: NEVER silently drop a missing fixed-weight donor (which breaks weight sum & decomposition!)
        req_fixed = list(fixed_donor_weights.keys())
        missing_fixed = [d for d in req_fixed if d not in valid_donors]
        if missing_fixed:
            return {
                "error": "missing_fixed_weight_donors",
                "missing_donors": missing_fixed,
                "donors_requested": req_fixed,
                "donors_valid": valid_donors,
            }
        valid_donors = req_fixed
    y1_pre = panel_wide.loc[treated_unit, pre_years].values.astype(float)
    y1_post = panel_wide.loc[treated_unit, post_years].values.astype(float)
    if len(valid_donors) < 3 or not np.all(np.isfinite(y1_pre)):
        return {"error": "insufficient_donors_or_treated_pre"}

    def _fit_ascm_single(target_pre, target_post, D_pre, D_post, forced_w=None):
        t_mean = np.mean(target_pre)
        d_means = np.mean(D_pre, axis=1)
        x1 = target_pre - t_mean
        X0 = D_pre - d_means[:, None]
        Y0_post = D_post - d_means[:, None]
        J = X0.shape[0]

        if forced_w is not None:
            w_scm = np.asarray(forced_w, dtype=float)
            w_ascm = w_scm.copy()
            best_lam = np.nan
        else:
            def obj(w):
                diff = x1 - X0.T @ w
                return float(np.dot(diff, diff))

            def grad(w):
                diff = X0.T @ w - x1
                return 2.0 * (X0 @ diff)

            w0 = np.ones(J) / J
            res = optimize.minimize(
                obj, w0, jac=grad, method="SLSQP",
                bounds=[(0.0, 1.0)] * J,
                constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
                options={"ftol": 1e-12, "maxiter": 500},
            )
            w_scm = res.x

            best_lam = ridge_lambdas[0]
            best_cv = float("inf")
            T_pre = len(x1)
            for lam in ridge_lambdas:
                errs = []
                for hold_t in range(T_pre):
                    keep = [k for k in range(T_pre) if k != hold_t]
                    A = X0[:, keep]
                    y_tr = X0[:, hold_t]
                    M = A.T @ A + lam * np.eye(len(keep))
                    b = np.linalg.solve(M, A.T @ y_tr)
                    pred_gap = (x1[keep] - (w_scm @ A)) @ b
                    actual_gap = x1[hold_t] - float(w_scm @ y_tr)
                    errs.append((actual_gap - pred_gap) ** 2)
                mse = float(np.mean(errs))
                if mse < best_cv:
                    best_cv = mse
                    best_lam = lam

            imbalance = x1 - (X0.T @ w_scm)
            ridge_adj = X0 @ np.linalg.solve(X0.T @ X0 + best_lam * np.eye(T_pre), imbalance)
            w_ascm = w_scm + ridge_adj

        synth_pre = t_mean + (w_ascm @ X0)
        synth_post = t_mean + (w_ascm @ Y0_post)
        gap_pre = target_pre - synth_pre
        gap_post = target_post - synth_post
        pre_rmspe = math.sqrt(float(np.mean(gap_pre ** 2)))
        valid_post = np.isfinite(gap_post)
        post_rmspe = math.sqrt(float(np.mean(gap_post[valid_post] ** 2))) if np.any(valid_post) else np.nan
        ratio = post_rmspe / max(pre_rmspe, 1e-6)
        # Strictly average ALL requested post_years (fixing previous gap_post[1:] off-by-one bug!)
        return {
            "w_scm": w_scm, "w_ascm": w_ascm, "best_lam": best_lam,
            "synth_pre": synth_pre, "synth_post": synth_post,
            "gap_pre": gap_pre, "gap_post": gap_post,
            "pre_rmspe": pre_rmspe, "post_rmspe": post_rmspe, "rmspe_ratio": ratio,
            "mean_post_gap": float(np.nanmean(gap_post)),
        }

    D_pre = panel_wide.loc[valid_donors, pre_years].values.astype(float)
    D_post = panel_wide.loc[valid_donors, post_years].values.astype(float)
    forced_w_vec = None
    if fixed_donor_weights is not None:
        forced_w_vec = np.array([float(fixed_donor_weights[d]) for d in valid_donors], dtype=float)
    tr_res = _fit_ascm_single(y1_pre, y1_post, D_pre, D_post, forced_w=forced_w_vec)

    placebo_ratios = []
    placebo_gaps = []
    for idx_d in range(len(valid_donors)):
        other = [k for k in range(len(valid_donors)) if k != idx_d]
        p_res = _fit_ascm_single(D_pre[idx_d], D_post[idx_d], D_pre[other], D_post[other])
        placebo_ratios.append(p_res["rmspe_ratio"])
        placebo_gaps.append(p_res["mean_post_gap"])

    p_rmspe = float((1 + sum(r >= tr_res["rmspe_ratio"] for r in placebo_ratios)) / (len(placebo_ratios) + 1))
    p_gap_neg = float((1 + sum(g <= tr_res["mean_post_gap"] for g in placebo_gaps)) / (len(placebo_gaps) + 1))

    traj = pd.DataFrame({
        "year": all_years,
        "event_time": [y - t0 for y in all_years],
        "observed": np.concatenate([y1_pre, y1_post]),
        "synthetic": np.concatenate([tr_res["synth_pre"], tr_res["synth_post"]]),
        "gap": np.concatenate([tr_res["gap_pre"], tr_res["gap_post"]]),
    })
    return {
        "treated_unit": treated_unit,
        "t0": t0,
        "n_donors": len(valid_donors),
        "donors_used": list(valid_donors),
        "pre_years_used": list(pre_years),
        "post_years_used": list(post_years),
        "best_lambda": tr_res["best_lam"],
        "pre_rmspe": tr_res["pre_rmspe"],
        "post_rmspe": tr_res["post_rmspe"],
        "rmspe_ratio": tr_res["rmspe_ratio"],
        "mean_post_gap": tr_res["mean_post_gap"],
        "pct_post_gap": 100.0 * (math.exp(tr_res["mean_post_gap"]) - 1.0),
        "p_placebo_rmspe": p_rmspe,
        "p_placebo_neg_gap": p_gap_neg,
        "trajectory": traj,
        "donor_weights_all": {valid_donors[i]: float(tr_res["w_ascm"][i]) for i in range(len(valid_donors))},
        "top_donors": sorted(
            [(valid_donors[i], float(tr_res["w_ascm"][i])) for i in range(len(valid_donors))],
            key=lambda x: abs(x[1]),
            reverse=True,
        )[:6],
    }
