"""V2 Step 5b (STRICTLY PRE-1989 — Zero Post-1988 Outcomes Used!):
Pre-1989 PPML + Space-Time Conley HAC (100 km, L=3) Pilot requested by Claude before executing V2.

Evaluates the EXACT frozen P1-Primary unweighted/no-offset PPML estimator + exact space-time
Conley 100 km (L=3) covariance on M = 250 resampled 27-year panels (1974-2000 structure:
10 early pre + 5 baseline + 1 yr-89 + 6 target 90-95 + 5 late 96-00) built from REAL 1974-1988
Bahia in-map (N=36) multiplicative Poisson residuals:
  - Regime A: Resampled 3-yr blocks of raw 1974-1988 multiplicative residuals Q_it / mu_hat_it
  - Regime B: Resampled 3-yr blocks of pre-1989 exposure-detrended multiplicative residuals
Evaluates BOTH P1-Primary (unadjusted PPML) and P1-S4a (joint pre-trend PPML) under:
  - No imposed pathogen wave (0%)
  - Imposed spread wave plateau loss (-30% and -50%)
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
import v2_ppml_conley_lib as ppml_lib

V2_DIR = ROOT / "data" / "v2"

exp = pd.read_csv(V2_DIR / "bahia_pereira1996_amc_exposure.csv")
amc_full = pd.read_csv(V2_DIR / "brazil_ibge_amc_closed_1974_2000.csv.gz")

# HARD GUARDRAIL: IMMEDIATELY FILTER TO year <= 1988 AND DELETE FULL FRAME!
pre = amc_full[(amc_full["uf_name"] == "Bahia") & (amc_full["year"] <= 1988)].copy()
del amc_full
assert int(pre["year"].max()) == 1988, "FATAL: post-1988 rows leaked!"

in_map = exp[exp["primary_zone_code"] <= 5].sort_values("amc_code").reset_index(drop=True)
assert len(in_map) == 36
codes_36 = in_map["amc_code"].astype(int).tolist()
early_36 = in_map["early_share_Z0_Z3"].values.astype(float)
coords_36 = in_map[["centroid_x_km", "centroid_y_km"]].values
D_36 = np.linalg.norm(coords_36[:, None, :] - coords_36[None, :, :], axis=2)

pre36 = pre[pre["amc_code"].isin(codes_36)].copy()
assert len(pre36) == 36 * 15 and int(pre36["cacao_prod_complete"].sum()) == 36 * 15

# Fit baseline 1974-1988 pure two-way PPML (alpha_i + gamma_t) to extract exact multiplicative residuals
pre36["dummy_zero"] = 0.0
# Use simple iterative proportional fitting (exact 2-way PPML with no x_cols: mu_it = a_i * g_t!)
piv_Q = pre36.pivot(index="amc_code", columns="year", values="cacao_prod").reindex(codes_36).values.astype(float)
assert np.all(np.isfinite(piv_Q)) and np.all(piv_Q >= 0.0)

a_i = piv_Q.mean(axis=1)
g_t = np.ones(15, dtype=float)
for _ in range(50):
    g_t = piv_Q.sum(axis=0) / np.maximum(a_i.sum(), 1e-12)
    g_t = g_t / np.mean(g_t)
    a_i = piv_Q.sum(axis=1) / np.maximum(g_t.sum(), 1e-12)
mu_base = np.outer(a_i, g_t)  # (36, 15)
# Multiplicative pre-1989 residual ratio R_raw (preserves exact real spatial + temporal shock structure & zeros!)
R_raw = piv_Q / np.maximum(mu_base, 1e-9)

# Also compute AMC-linearly-detrended multiplicative residuals (log-linear pre-trend removed per AMC)
t_vec = np.arange(15, dtype=float)
t_c = t_vec - t_vec.mean()
log_R = np.log(np.maximum(R_raw, 1e-3))
slopes_i = (log_R @ t_c) / np.dot(t_c, t_c)
R_detrend = R_raw * np.exp(-np.outer(slopes_i, t_c))
# Rescale each unit so mean multiplicative factor = 1.0
R_detrend = R_detrend / np.maximum(R_detrend.mean(axis=1, keepdims=True), 1e-9)

# Pre-1989 PPML exposure linear trend check directly on real 1974-1988 data!
pre36_m = pre36.merge(in_map[["amc_code", "early_share_Z0_Z3"]], on="amc_code")
pre36_m["x_trend"] = pre36_m["early_share_Z0_Z3"] * (pre36_m["year"] - 1988)
pre36_m["x_74_83"] = pre36_m["early_share_Z0_Z3"] * (pre36_m["year"] <= 1983).astype(float)
res_pre_trend = ppml_lib.fit_ppml_fe_conley(pre36_m, "amc_code", "year", "cacao_prod", ["x_trend"], D_36, codes_36, (100.0,), nw_lag=3)
res_pre_blk = ppml_lib.fit_ppml_fe_conley(pre36_m, "amc_code", "year", "cacao_prod", ["x_74_83"], D_36, codes_36, (100.0,), nw_lag=3)
print("=== REAL 1974-1988 IN-MAP (N=36) PPML PRE-TREND CHECK (ZERO POST-1988 DATA) ===")
print(f"  PPML linear trend (early_share * (t-1988)): beta={res_pre_trend['beta'][0]:+.4f}/yr (Conley100 L3 SE={res_pre_trend['se_by_cutoff']['conley_100km_L3'][0]:.4f}, P={res_pre_trend['p_by_cutoff']['conley_100km_L3'][0]:.4f})")
print(f"  PPML 1984-88 vs 1974-83 diff (-beta_74_83): {-res_pre_blk['beta'][0]:+.4f} (Conley100 L3 SE={res_pre_blk['se_by_cutoff']['conley_100km_L3'][0]:.4f}, P={res_pre_blk['p_by_cutoff']['conley_100km_L3'][0]:.4f})")

# Precompute synthetic biological arrival lag for imposed-wave comparison
zone_code = in_map["primary_zone_code"].values
arrival_lag = np.where(zone_code <= 1, 0.0, np.where(zone_code <= 3, 1.5, np.where(zone_code == 4, 2.5, 3.5)))

# Prebuild static 27-year design columns for N=36 x T=27 (1974..2000)
years_27 = np.arange(1974, 2001)
u_col = np.repeat(codes_36, 27)
t_col = np.tile(years_27, 36)
x_col = np.repeat(early_36, 27)
base_df = pd.DataFrame({
    "amc_code": u_col,
    "year": t_col,
    "x_74_83": x_col * (t_col <= 1983).astype(float),
    "x_89": x_col * (t_col == 1989).astype(float),
    "x_90_95": x_col * ((t_col >= 1990) & (t_col <= 1995)).astype(float),
    "x_96_00": x_col * (t_col >= 1996).astype(float),
    "x_trend": x_col * (t_col - 1988).astype(float),
})
for tau in range(1989, 2001):
    base_df[f"x_y{tau}"] = x_col * (t_col == tau).astype(float)

x_cols_p1 = ["x_74_83", "x_89", "x_90_95", "x_96_00"]
x_cols_s4a = ["x_trend"] + [f"x_y{tau}" for tau in range(1989, 2001)]
w_s4a_90_95 = np.zeros(len(x_cols_s4a))
for tau in range(1990, 1996):
    w_s4a_90_95[x_cols_s4a.index(f"x_y{tau}")] = 1.0 / 6.0

M_SIM = 250


def run_ppml_pilot(R_mat, label, seed):
    rng = np.random.default_rng(seed)
    res_out = {}
    for loss_pct in [0.0, -30.0, -50.0]:
        log_loss = math.log(1.0 + loss_pct / 100.0)
        wave_mult = np.ones((36, 27), dtype=float)
        for h in range(12):  # 1989..2000 (cols 15..26)
            eff_t = np.maximum(0.0, h - arrival_lag - 1.0)
            wave_mult[:, 15 + h] = np.exp(log_loss * np.minimum(eff_t / 3.0, 1.0))

        rej_p1_100 = rej_p1_50 = rej_p1_150 = rej_s4a_100 = 0
        betas_p1 = []
        betas_s4a = []
        conv_p1 = conv_s4a = 0
        for _ in range(M_SIM):
            # Sample nine 3-yr blocks -> 27 years
            starts = rng.integers(0, 13, size=9)
            cols = np.concatenate([np.arange(s, s + 3) for s in starts])[:27]
            Q_sim = (a_i[:, None] * R_mat[:, cols]) * wave_mult
            base_df["cacao_prod"] = Q_sim.ravel()

            r1 = ppml_lib.fit_ppml_fe_conley(
                base_df, "amc_code", "year", "cacao_prod", x_cols_p1, D_36, codes_36, (50.0, 100.0, 150.0), nw_lag=3
            )
            if r1["converged"]:
                conv_p1 += 1
                idx_9095 = 2
                betas_p1.append(float(r1["beta"][idx_9095]))
                if r1["p_by_cutoff"]["conley_50km_L3"][idx_9095] < 0.05: rej_p1_50 += 1
                if r1["p_by_cutoff"]["conley_100km_L3"][idx_9095] < 0.05: rej_p1_100 += 1
                if r1["p_by_cutoff"]["conley_150km_L3"][idx_9095] < 0.05: rej_p1_150 += 1

            r2 = ppml_lib.fit_ppml_fe_conley(
                base_df, "amc_code", "year", "cacao_prod", x_cols_s4a, D_36, codes_36, (100.0,), nw_lag=3
            )
            if r2["converged"]:
                conv_s4a += 1
                c2 = ppml_lib.linear_contrast_inference(r2["beta"], r2["cov_by_cutoff"]["conley_100km_L3"], w_s4a_90_95)
                betas_s4a.append(c2["est"])
                if c2["p_value"] < 0.05: rej_s4a_100 += 1

        res_out[f"loss_{int(loss_pct)}pct"] = {
            "converged_p1": conv_p1,
            "converged_s4a": conv_s4a,
            "P1_Primary_PPML_conley50_L3_rej": round(rej_p1_50 / max(conv_p1, 1), 3),
            "P1_Primary_PPML_conley100_L3_rej": round(rej_p1_100 / max(conv_p1, 1), 3),
            "P1_Primary_PPML_conley150_L3_rej": round(rej_p1_150 / max(conv_p1, 1), 3),
            "P1_S4a_JointTrend_PPML_conley100_L3_rej": round(rej_s4a_100 / max(conv_s4a, 1), 3),
            "mean_beta_p1": round(float(np.mean(betas_p1)), 4),
            "mean_beta_s4a": round(float(np.mean(betas_s4a)), 4),
        }
    print(f"\n=== PRE-1989 PPML + SPACE-TIME CONLEY (L=3) PILOT — {label} (M={M_SIM}) ===")
    for k, v in res_out.items():
        print(f"  {k:12s} | P1 Conley50/100/150={v['P1_Primary_PPML_conley50_L3_rej']:.3f}/{v['P1_Primary_PPML_conley100_L3_rej']:.3f}/{v['P1_Primary_PPML_conley150_L3_rej']:.3f} (mean b={v['mean_beta_p1']:+.4f}) | S4a Conley100={v['P1_S4a_JointTrend_PPML_conley100_L3_rej']:.3f} (mean b={v['mean_beta_s4a']:+.4f})")
    return res_out


regA_ppml = run_ppml_pilot(R_raw, "REGIME A (Resampled Raw 1974-88 Multiplicative Blocks)", seed=20261201)
regB_ppml = run_ppml_pilot(R_detrend, "REGIME B (Resampled Detrended 1974-88 Multiplicative Blocks)", seed=20261202)

payload = {
    "zero_post1988_outcomes_used_in_calculations": True,
    "max_real_year_used": 1988,
    "n_sim_worlds": M_SIM,
    "estimator_tested": "Exact frozen P1-Primary unweighted/no-offset PPML + P1-S4a joint pre-trend PPML + space-time Bartlett Conley HAC (L=3)",
    "real_1974_1988_inmap36_ppml_pretrend": {
        "linear_trend_per_yr_beta": round(float(res_pre_trend["beta"][0]), 5),
        "linear_trend_conley100_L3_se": round(float(res_pre_trend["se_by_cutoff"]["conley_100km_L3"][0]), 5),
        "linear_trend_conley100_L3_p": round(float(res_pre_trend["p_by_cutoff"]["conley_100km_L3"][0]), 5),
        "diff_84_88_minus_74_83_beta": round(float(-res_pre_blk["beta"][0]), 5),
        "diff_84_88_minus_74_83_conley100_L3_se": round(float(res_pre_blk["se_by_cutoff"]["conley_100km_L3"][0]), 5),
        "diff_84_88_minus_74_83_conley100_L3_p": round(float(res_pre_blk["p_by_cutoff"]["conley_100km_L3"][0]), 5),
    },
    "regime_A_raw_multiplicative_blocks": regA_ppml,
    "regime_B_detrended_multiplicative_blocks": regB_ppml,
}
(V2_DIR / "bahia_pre1989_ppml_pilot.json").write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
print("\n[DONE] Saved data/v2/bahia_pre1989_ppml_pilot.json")
