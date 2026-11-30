"""V2 Step 5 (Pre-1989 Exploratory Design-Choice Pilot — Zero Post-1988 Outcomes Used!):
1. Outcome-blind pre-1989 (year <= 1988) validation of Pereira (1996) Fig. 2 exposure table:
   - Distance vs mapped contour correlation, 1984-1988 baseline production shares across map
     coverage & zones, and Castro Alves 1984-1988 baseline completeness audit.
   - Pre-1989 (1974-1983 -> 1984-1988) geographic growth-gradient balance checks across candidate
     exposures (All-89 uses log((mean_84_88+1)/(mean_74_83+1)); positive-pre & in-map use exact log ratio).
2. Exploratory Log-Contrast Monte Carlo Pilot (M = 500) informing pre-execution design choice:
   - Fits cross-sectional OLS/WLS of simulated log-outcome period differences on exposure with
     spatial-only Bartlett Conley SEs (100 km primary; 150 km check).
   - IMPORTANT SCOPE NOTE: Does NOT simulate nonlinear PPML or panel space-time Newey-West lag-3 HAC,
     and therefore informs design selection rather than certifying PPML/HAC calibration.
   - Regime A: resampled 3-yr blocks of raw double-demeaned 1974-88 residuals E_raw.
   - Regime B: resampled 3-yr blocks of AMC-linearly-detrended 1974-88 residuals E_detrend.
   - Note on pair placebo pilot: uses 400 sampled centroid pairs (out of 955) for fast pilot comparison;
     the frozen V2 secondary placebo benchmark uses exhaustive enumeration of all 986 municipal SEAT pairs
     (saved in data/v2/bahia_placebo_seat_pairs_986.csv).

Panel filtering guardrail: reads the closed AMC file and immediately filters to year <= 1988 and deletes
the full frame before any calculation; zero post-1988 outcomes enter any statistic.
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
from _env import bootstrap_env

bootstrap_env()

import numpy as np
import pandas as pd
from scipy import stats

V2_DIR = ROOT / "data" / "v2"

# ---------------------------------------------------------------------------
# 1. Load Exposure Table & STRICTLY Pre-1989 (year <= 1988) Bahia Closed AMC Data
# ---------------------------------------------------------------------------
exp = pd.read_csv(V2_DIR / "bahia_pereira1996_amc_exposure.csv")
amc_full = pd.read_csv(V2_DIR / "brazil_ibge_amc_closed_1974_2000.csv.gz")

# HARD GUARDRAIL: IMMEDIATELY FILTER TO year <= 1988 AND DELETE FULL FRAME!
pre = amc_full[(amc_full["uf_name"] == "Bahia") & (amc_full["year"] <= 1988)].copy()
del amc_full
assert int(pre["year"].max()) == 1988, "FATAL: Post-1988 real outcomes leaked into simulation!"

est_codes = sorted(exp["amc_code"].astype(int).tolist())
assert len(est_codes) == 89
pre = pre[pre["amc_code"].isin(est_codes)].copy()

# Compute continuous early-mapped shares (strictly from map geometry, zero outcomes)
exp["early_share_Z0_Z3"] = exp["share_Z0"] + exp["share_Z1"] + exp["share_Z2"] + exp["share_Z3"]
exp["early_share_Z0_Z1"] = exp["share_Z0"] + exp["share_Z1"]
exp["in_map"] = exp["primary_zone_code"] <= 5

# 1984-1988 baseline production & completeness per AMC
b84_88 = pre[pre["year"].between(1984, 1988)].groupby("amc_code").agg(
    mean_prod_84_88_complete=("cacao_prod", "mean"),
    n_complete_84_88=("cacao_prod_complete", "sum"),
    mean_prod_84_88_obs=("cacao_prod_obs_sum", "mean"),
).reset_index()
b74_83 = pre[pre["year"].between(1974, 1983)].groupby("amc_code").agg(
    mean_prod_74_83_complete=("cacao_prod", "mean"),
    n_pos_74_83=("cacao_prod", lambda s: int((s > 0).sum())),
).reset_index()

exp_b = exp.merge(b84_88, on="amc_code", how="left").merge(b74_83, on="amc_code", how="left")
tot_ba_84_88 = float(exp_b["mean_prod_84_88_obs"].sum())

# Check pre-1989 incomplete AMCs in 1984-1988 baseline
incomp_base = exp_b[exp_b["n_complete_84_88"] < 5][["amc_code", "amc_name", "primary_zone_majority", "n_complete_84_88", "mean_prod_84_88_complete", "mean_prod_84_88_obs"]]

print("=== 1. OUTCOME-BLIND EXPOSURE VALIDATION (Pre-1989 Baseline Only) ===")
in_m = exp_b[exp_b["in_map"]].copy()
rho_dist_early, p_dist_early = stats.spearmanr(in_m["dist_min_foci_km"], in_m["early_share_Z0_Z3"])
rho_dist_zone, p_dist_zone = stats.spearmanr(in_m["dist_min_foci_km"], in_m["primary_zone_code"])
rho_uru_early, _ = stats.spearmanr(in_m["dist_urucuca_km"], in_m["early_share_Z0_Z3"])
print(f"  In-map (N={len(in_m)}): Spearman(dist_min_foci_km, early_share_Z0_Z3) = {rho_dist_early:+.3f} (P={p_dist_early:.2e})")
print(f"  In-map (N={len(in_m)}): Spearman(dist_min_foci_km, primary_zone_code) = {rho_dist_zone:+.3f} (P={p_dist_zone:.2e})")
print(f"  In-map (N={len(in_m)}): Spearman(dist_urucuca_km, early_share_Z0_Z3)  = {rho_uru_early:+.3f}")
print(f"  Incomplete 1984-88 baseline AMCs: {len(incomp_base)}")
for _, rr in incomp_base.iterrows():
    print(f"    - {rr['amc_name']} ({rr['primary_zone_majority']}): n_complete_84_88={int(rr['n_complete_84_88'])}/5, mean_complete={rr['mean_prod_84_88_complete']:.1f} t, mean_obs={rr['mean_prod_84_88_obs']:.1f} t")

zone_shares_84_88 = {}
print("\n  1984-1988 Baseline Production Share by Map Coverage & Primary Zone:")
for z, grp in exp_b.groupby("primary_zone_majority"):
    sh = 100.0 * float(grp["mean_prod_84_88_obs"].sum()) / tot_ba_84_88
    zone_shares_84_88[z] = {"n_amcs": int(len(grp)), "mean_tonnes_84_88": round(float(grp["mean_prod_84_88_obs"].sum()), 1), "pct_ba_84_88": round(sh, 2)}
    print(f"    {z:26s}: N={len(grp):2d} | {grp['mean_prod_84_88_obs'].sum():9.1f} t/yr ({sh:5.2f}%)")
in_map_pct = 100.0 * float(in_m["mean_prod_84_88_obs"].sum()) / tot_ba_84_88
print(f"  TOTAL INSIDE MAP COVERAGE (N={len(in_m)}): {in_map_pct:.2f}% of 1984-1988 Bahia production!")

# ---------------------------------------------------------------------------
# 2. Pre-1989 (1974-1983 -> 1984-1988) Spatial Pre-Trend Balance Audit
# ---------------------------------------------------------------------------
coords = exp.set_index("amc_code").loc[est_codes, ["centroid_x_km", "centroid_y_km"]].values
D_km = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)


def conley_ols_slope_and_p(x, y, D_mat, weights=None, cutoff_km=100.0):
    """Cross-sectional weighted/unweighted OLS of y on [1, x] with Bartlett Conley spatial SE."""
    n = len(y)
    w = np.ones(n, dtype=float) if weights is None else np.asarray(weights, dtype=float)
    X = np.column_stack([np.ones(n), x])
    WX = X * w[:, None]
    XtWX = X.T @ WX
    beta = np.linalg.solve(XtWX, WX.T @ y)
    resid = y - X @ beta
    u = WX * resid[:, None]
    K = np.maximum(0.0, 1.0 - D_mat / cutoff_km)
    meat = u.T @ K @ u
    ev, ec = np.linalg.eigh(0.5 * (meat + meat.T))
    meat_psd = (ec * np.maximum(ev, 0.0)) @ ec.T
    bread = np.linalg.inv(XtWX)
    V = bread @ meat_psd @ bread
    se = math.sqrt(max(float(V[1, 1]), 1e-18))
    t_stat = float(beta[1]) / se
    p_val = float(2.0 * stats.norm.sf(abs(t_stat)))
    return float(beta[1]), se, p_val


def ols_slope_batch(X_mat, y, weights=None):
    w = np.ones(len(y), dtype=float) / len(y) if weights is None else weights / np.sum(weights)
    y_bar = float(np.dot(w, y))
    dy = y - y_bar
    x_bar = X_mat @ w
    dX = X_mat - x_bar[:, None]
    num = dX @ (w * dy)
    den = (dX ** 2) @ w + 1e-18
    return num / den


exp_idx = exp_b.set_index("amc_code").loc[est_codes]
w_prod = exp_idx["mean_prod_84_88_obs"].values.astype(float)
w_prod = w_prod / np.sum(w_prod)
dist_real = exp_idx["dist_min_foci_km"].values.astype(float) / 100.0  # per 100 km
early_sh = exp_idx["early_share_Z0_Z3"].values.astype(float)
early_z01 = exp_idx["early_share_Z0_Z1"].values.astype(float)
in_map_mask = exp_idx["in_map"].values.astype(bool)
in_map_idx = np.where(in_map_mask)[0]
mature_mask = (exp_idx["mean_prod_74_83_complete"].fillna(0.0).values >= 500.0)
mature_idx = np.where(mature_mask)[0]

# Pre-period growth: log(mean_prod_84_88 / mean_prod_74_83)
# Check both positive-only log ratio and log((p+1)/(p0+1))
p74_83 = exp_idx["mean_prod_74_83_complete"].fillna(0.0).values
p84_88 = exp_idx["mean_prod_84_88_complete"].fillna(exp_idx["mean_prod_84_88_obs"]).values
pre_gr_all = np.log((p84_88 + 1.0) / (p74_83 + 1.0))
pos_pre_mask = (p74_83 > 0) & (p84_88 > 0)
pre_gr_pos = np.log(p84_88[pos_pre_mask] / p74_83[pos_pre_mask])

print("\n=== 2. PRE-1989 (1974-83 -> 1984-88) SPATIAL PRE-TREND BALANCE AUDIT ===")
balance_rows = {}
checks = [
    ("All_89_dist_per100km_unw", np.arange(89), dist_real, pre_gr_all, None),
    ("All_89_dist_per100km_prodW", np.arange(89), dist_real, pre_gr_all, w_prod),
    ("PosPre88_dist_per100km_unw", np.where(pos_pre_mask)[0], dist_real[pos_pre_mask], pre_gr_pos, None),
    ("Mature500t_dist_per100km_unw", mature_idx, dist_real[mature_idx], np.log(p84_88[mature_idx] / p74_83[mature_idx]), None),
    ("Mature500t_dist_per100km_prodW", mature_idx, dist_real[mature_idx], np.log(p84_88[mature_idx] / p74_83[mature_idx]), w_prod[mature_idx]),
    ("InMap36_dist_per100km_unw", in_map_idx, dist_real[in_map_idx], np.log(p84_88[in_map_idx] / p74_83[in_map_idx]), None),
    ("InMap36_dist_per100km_prodW", in_map_idx, dist_real[in_map_idx], np.log(p84_88[in_map_idx] / p74_83[in_map_idx]), w_prod[in_map_idx]),
    ("InMap36_early_Z0_Z3_unw", in_map_idx, early_sh[in_map_idx], np.log(p84_88[in_map_idx] / p74_83[in_map_idx]), None),
    ("InMap36_early_Z0_Z3_prodW", in_map_idx, early_sh[in_map_idx], np.log(p84_88[in_map_idx] / p74_83[in_map_idx]), w_prod[in_map_idx]),
    ("InMap36_early_Z0_Z1_prodW", in_map_idx, early_z01[in_map_idx], np.log(p84_88[in_map_idx] / p74_83[in_map_idx]), w_prod[in_map_idx]),
]
for name, idx, xv, yv, wv in checks:
    D_sub = D_km[np.ix_(idx, idx)]
    b, se, p = conley_ols_slope_and_p(xv, yv, D_sub, wv, cutoff_km=100.0)
    r_val = float(stats.pearsonr(xv, yv)[0])
    balance_rows[name] = {"n": int(len(idx)), "slope": round(b, 4), "conley100_se": round(se, 4), "conley100_p": round(p, 4), "pearson_r_unw": round(r_val, 4)}
    print(f"  {name:32s} (N={len(idx):2d}): slope={b:+.4f} (Conley100 SE={se:.4f}, P={p:.4f}) | r_unw={r_val:+.3f}")

# ---------------------------------------------------------------------------
# 3. Build Real 1974-1988 Bahia Residual Matrices:
#    (A) E_raw     = double-demeaned log(prod) (INCLUDES real 1974-88 frontier drift!)
#    (B) E_detrend = AMC-linear-detrended double-demeaned log(prod) (pure stationary spatial noise!)
# ---------------------------------------------------------------------------
piv_p = pre.pivot(index="amc_code", columns="year", values="cacao_prod").reindex(est_codes)
piv_p = piv_p.ffill(axis=1).bfill(axis=1).fillna(0.0)
Y_log = np.log(np.maximum(piv_p.values, 0.5))  # (89, 15)
E_raw = Y_log - Y_log.mean(axis=1, keepdims=True) - Y_log.mean(axis=0, keepdims=True) + Y_log.mean()

# Remove per-AMC linear time trend over t = 0..14 to isolate pure stationary spatial-temporal shocks
t_vec = np.arange(E_raw.shape[1], dtype=float)
t_c = t_vec - t_vec.mean()
amc_slopes = (E_raw @ t_c) / np.dot(t_c, t_c)
E_detrend = E_raw - np.outer(amc_slopes, t_c)
E_detrend = E_detrend - E_detrend.mean(axis=0, keepdims=True)

# Spatial placebo pair sets (80-140 km separation)
far_mask = (exp_idx["dist_urucuca_km"].values > 50.0) & (exp_idx["dist_camacan_km"].values > 50.0)
all_pairs, buf_pairs = [], []
for i in range(89):
    for j in range(i + 1, 89):
        if 80.0 <= D_km[i, j] <= 140.0:
            all_pairs.append((i, j))
            if far_mask[i] and far_mask[j]:
                buf_pairs.append((i, j))
rng_p = np.random.default_rng(20261129)
all_pairs_sub = [all_pairs[k] for k in rng_p.choice(len(all_pairs), size=400, replace=False)]
buf_pairs_sub = [buf_pairs[k] for k in rng_p.choice(len(buf_pairs), size=400, replace=False)]
D_pairs_all = np.array([np.minimum(D_km[:, i], D_km[:, j]) / 100.0 for i, j in all_pairs_sub])
D_pairs_buf = np.array([np.minimum(D_km[:, i], D_km[:, j]) / 100.0 for i, j in buf_pairs_sub])

# Synthetic biological arrival lag wave (outcome-blind, purely from Pereira map geometry)
zone_code_arr = exp_idx["primary_zone_code"].values
d_raw_km = exp_idx["dist_min_foci_km"].values
arrival_lag = np.where(
    zone_code_arr <= 1, 0.0,
    np.where(zone_code_arr <= 3, 1.5,
    np.where(zone_code_arr == 4, 2.5,
    np.where(zone_code_arr == 5, 3.5,
             np.clip(2.5 + np.maximum(d_raw_km - 50.0, 0.0) / 35.0, 3.0, 7.5))))
)

M_SIM = 500
T_BASE = 5
T_POST = 12


def run_mc_regime(E_mat, regime_name, seed):
    rng_sim = np.random.default_rng(seed)
    res_reg = {}
    spec_keys = [
        "All89_dist_90_95_unw_conley100",
        "All89_dist_90_95_prodW_conley100",
        "All89_dist_90_95_unw_placebo_centroid400",
        "All89_dist_90_95_prodW_placebo_centroid400",
        "All89_dist_90_95_unw_placebo_buf50_centroid400",
        "All89_dist_90_00_prodW_conley100",
        "InMap36_earlyZ03_90_95_unw_conley100",
        "InMap36_earlyZ03_90_95_prodW_conley100",
        "InMap36_earlyZ03_90_95_prodW_conley150",
        "InMap36_earlyZ03_90_00_prodW_conley100",
        "InMap36_dist_90_95_prodW_conley100",
        "InMap36_dist_90_00_prodW_conley100",
        "B1_InMap36_earlyZ03_90_91_prodW_conley100",
        "B1_InMap36_earlyZ03_90_92_prodW_conley100",
    ]
    D36 = D_km[np.ix_(in_map_idx, in_map_idx)]
    w36 = w_prod[in_map_idx]
    x36_early = early_sh[in_map_idx]
    x36_dist = dist_real[in_map_idx]

    for loss_pct in [0.0, -20.0, -30.0, -40.0, -50.0]:
        log_loss = math.log(1.0 + loss_pct / 100.0)
        S_wave = np.zeros((89, T_POST), dtype=float)
        for h in range(T_POST):
            eff_t = np.maximum(0.0, h - arrival_lag - 1.0)
            S_wave[:, h] = log_loss * np.minimum(eff_t / 3.0, 1.0)
        rej = {k: 0 for k in spec_keys}
        slopes = {k: [] for k in ["All89_dist_90_95_prodW", "InMap36_earlyZ03_90_95_prodW", "InMap36_dist_90_95_prodW", "B1_90_91_prodW"]}

        for _ in range(M_SIM):
            starts = rng_sim.integers(0, 13, size=6)
            cols = np.concatenate([np.arange(s, s + 3) for s in starts])[: (T_BASE + T_POST)]
            sim_E = E_mat[:, cols]
            base_y = sim_E[:, :T_BASE].mean(axis=1)
            post_y = sim_E[:, T_BASE:] + S_wave

            dy_90_00 = post_y[:, 1:].mean(axis=1) - base_y
            dy_90_95 = post_y[:, 1:7].mean(axis=1) - base_y
            dy_90_91 = post_y[:, 1:3].mean(axis=1) - base_y
            dy_90_92 = post_y[:, 1:4].mean(axis=1) - base_y

            # All 89 dist
            bu, _, pu = conley_ols_slope_and_p(dist_real, dy_90_95, D_km, None, 100.0)
            bw, _, pw = conley_ols_slope_and_p(dist_real, dy_90_95, D_km, w_prod, 100.0)
            _, _, pw00 = conley_ols_slope_and_p(dist_real, dy_90_00, D_km, w_prod, 100.0)
            slopes["All89_dist_90_95_prodW"].append(bw)
            if pu < 0.05: rej["All89_dist_90_95_unw_conley100"] += 1
            if pw < 0.05: rej["All89_dist_90_95_prodW_conley100"] += 1
            if pw00 < 0.05: rej["All89_dist_90_00_prodW_conley100"] += 1

            na_u = ols_slope_batch(D_pairs_all, dy_90_95, None)
            na_w = ols_slope_batch(D_pairs_all, dy_90_95, w_prod)
            nb_u = ols_slope_batch(D_pairs_buf, dy_90_95, None)
            if (1 + np.sum(np.abs(na_u) >= abs(bu))) / (len(na_u) + 1) < 0.05: rej["All89_dist_90_95_unw_placebo_centroid400"] += 1
            if (1 + np.sum(np.abs(na_w) >= abs(bw))) / (len(na_w) + 1) < 0.05: rej["All89_dist_90_95_prodW_placebo_centroid400"] += 1
            if (1 + np.sum(np.abs(nb_u) >= abs(bu))) / (len(nb_u) + 1) < 0.05: rej["All89_dist_90_95_unw_placebo_buf50_centroid400"] += 1

            # In-map 36 AMCs
            _, _, pm_u = conley_ols_slope_and_p(x36_early, dy_90_95[in_map_idx], D36, None, 100.0)
            bm_w, _, pm_w = conley_ols_slope_and_p(x36_early, dy_90_95[in_map_idx], D36, w36, 100.0)
            _, _, pm_w150 = conley_ols_slope_and_p(x36_early, dy_90_95[in_map_idx], D36, w36, 150.0)
            _, _, pm_w00 = conley_ols_slope_and_p(x36_early, dy_90_00[in_map_idx], D36, w36, 100.0)
            bd36, _, pd36 = conley_ols_slope_and_p(x36_dist, dy_90_95[in_map_idx], D36, w36, 100.0)
            _, _, pd36_00 = conley_ols_slope_and_p(x36_dist, dy_90_00[in_map_idx], D36, w36, 100.0)
            b91, _, p91 = conley_ols_slope_and_p(x36_early, dy_90_91[in_map_idx], D36, w36, 100.0)
            _, _, p92 = conley_ols_slope_and_p(x36_early, dy_90_92[in_map_idx], D36, w36, 100.0)

            slopes["InMap36_earlyZ03_90_95_prodW"].append(bm_w)
            slopes["InMap36_dist_90_95_prodW"].append(bd36)
            slopes["B1_90_91_prodW"].append(b91)
            if pm_u < 0.05: rej["InMap36_earlyZ03_90_95_unw_conley100"] += 1
            if pm_w < 0.05: rej["InMap36_earlyZ03_90_95_prodW_conley100"] += 1
            if pm_w150 < 0.05: rej["InMap36_earlyZ03_90_95_prodW_conley150"] += 1
            if pm_w00 < 0.05: rej["InMap36_earlyZ03_90_00_prodW_conley100"] += 1
            if pd36 < 0.05: rej["InMap36_dist_90_95_prodW_conley100"] += 1
            if pd36_00 < 0.05: rej["InMap36_dist_90_00_prodW_conley100"] += 1
            if p91 < 0.05: rej["B1_InMap36_earlyZ03_90_91_prodW_conley100"] += 1
            if p92 < 0.05: rej["B1_InMap36_earlyZ03_90_92_prodW_conley100"] += 1

        res_reg[f"loss_{int(loss_pct)}pct"] = {
            "rejection_rate_alpha05": {k: round(v / M_SIM, 3) for k, v in rej.items()},
            "mean_slope": {k: round(float(np.mean(v)), 4) for k, v in slopes.items()},
        }
    print(f"\n=== 3. MC SIZE (0%) & POWER (-20%..-50%) — {regime_name} (M={M_SIM}) ===")
    hdr = f"  {'Specification':42s} |  0%(Size) |  -20%  |  -30%  |  -40%  |  -50%"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for k in spec_keys:
        vals = [res_reg[f"loss_{lp}pct"]["rejection_rate_alpha05"][k] for lp in [0, -20, -30, -40, -50]]
        print(f"  {k:42s} |  {vals[0]:7.3f}  | {vals[1]:6.3f} | {vals[2]:6.3f} | {vals[3]:6.3f} | {vals[4]:6.3f}")
    return res_reg


regA = run_mc_regime(E_raw, "REGIME A: Resampled Raw 1974-88 Pre-Period Residual Blocks", seed=20261129)
regB = run_mc_regime(E_detrend, "REGIME B: Resampled AMC-Linearly-Detrended 1974-88 Residual Blocks", seed=20261130)

out_sim = {
    "simulation_scope_note": "Exploratory log-contrast OLS/WLS pilot with spatial-only Bartlett Conley SE (100/150 km) informing design selection; does NOT simulate PPML or space-time Newey-West lag-3 HAC.",
    "zero_post1988_outcomes_used_in_calculations": True,
    "max_real_year_used": 1988,
    "n_sim_worlds": M_SIM,
    "pilot_placebo_pair_note": "Centroid-pair pilot (400 sampled of 955); frozen V2 secondary placebo uses exhaustive 986 municipal seat pairs (data/v2/bahia_placebo_seat_pairs_986.csv).",
    "in_map_validation": {
        "n_in_map_amcs": int(len(in_m)),
        "pct_ba_1984_88_prod_in_map": round(in_map_pct, 2),
        "spearman_dist_vs_early_share_Z0_Z3": round(float(rho_dist_early), 4),
        "spearman_dist_vs_primary_zone_code": round(float(rho_dist_zone), 4),
        "incomplete_1984_88_baseline_amcs": incomp_base.to_dict(orient="records"),
    },
    "zone_1984_88_production_shares": zone_shares_84_88,
    "pre1989_geographic_growth_balance": {
        "all89_transform_note": "All_89 rows use log((mean_84_88+1)/(mean_74_83+1)); positive-pre, mature, and in-map rows use exact log(mean_84_88/mean_74_83).",
        "results": balance_rows,
    },
    "regime_A_resampled_raw_preperiod_blocks": regA,
    "regime_B_resampled_detrended_preperiod_blocks": regB,
}
(V2_DIR / "bahia_pre1989_power_simulation.json").write_text(json.dumps(out_sim, indent=2, allow_nan=False), encoding="utf-8")
print("\n[DONE] Saved data/v2/bahia_pre1989_power_simulation.json")
