"""Frozen V2 Execution Script 1: Pillar 1 — Within-Bahia Historical Spread Analysis.

Executes EVERY pre-committed Pillar 1 specification in V2_PRE_EXECUTION_ANALYSIS_PLAN.md
in a single clean pass, reading exclusively from frozen data/v2/ foundation artifacts:
  - P1-Primary (Sole Inferential Primary): unweighted/no-offset PPML on N=36 in-map AMCs
    (early_share_Z0_Z3, 1990-1995 vs 1984-1988, Conley 100 km L=3 + 50/150 km)
  - P1-Corrob-OLS: 1984-88 prod-weighted & unweighted log FE-OLS + yearly dynamic ES (1974-2000, ref=1988)
    for both weighted log FE-OLS and yearly PPML + official CRAN HonestDiD 0.2.8
  - P1-S1 (1990-2000), P1-S2 (B1 1990-91 & 1990-92), P1-S3 (matched positive-area Q/A/Y_recomp + pre/post-1992 splits)
  - P1-S4a (exact joint pre-trend extrapolation + supplementary 2-step AMC trend),
    P1-S4b (36-AMC LOAO), P1-S4c (TPS warp + 200 shared rigid-shift draws on fixed 36 AMCs),
    P1-S4d (drop Itubera_AMC), P1-S4e (drop Camacan+Urucuca, Z0_Z1, earliest10, seat_zone, interior)
  - P1-S5 & P1-S6: All-Bahia N=89 distance gradient (PPML + FE-OLS, unadjusted & joint-detrended),
    consistent exhaustive seat-based spatial placebo (89 single seats + 986 seat pairs, exact count/N),
    Castro Alves D1/D2, and All-89 dynamic HonestDiD 0.2.8.
"""
import concurrent.futures
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
from _env import bootstrap_env

bootstrap_env()

import numpy as np
import pandas as pd
import v2_ppml_conley_lib as ppml_lib

_spec_cl = importlib.util.spec_from_file_location("causal_lib", ROOT / "code" / "03_causal_estimators_lib.py")
causal_lib = importlib.util.module_from_spec(_spec_cl)
_spec_cl.loader.exec_module(causal_lib)

V2_DIR = ROOT / "data" / "v2"
RES_DIR = ROOT / "results" / "v2"
RES_DIR.mkdir(parents=True, exist_ok=True)


def sanitize_json(obj):
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not math.isfinite(v) else v
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    return obj


def extract_coef_summary(res, col_name, primary_key="conley_100km_L3"):
    idx = res["x_cols"].index(col_name)
    b = float(res["beta"][idx])
    out = {
        "coef": round(b, 6),
        "pct_contrast_exp_minus_1": round(100.0 * (math.exp(b) - 1.0), 3),
        "converged": bool(res.get("converged", False)),
        "n_obs_used": int(res["n_obs_used"]),
        "units_used": int(res["units_used"]),
        "years_used": int(res["years_used"]),
    }
    if "n_zeros_used" in res:
        out["n_zeros_used"] = int(res["n_zeros_used"])
        out["n_obs_dropped_zero_fe"] = int(res["n_obs_dropped_zero_fe"])
    for k in res["se_by_cutoff"]:
        se = float(res["se_by_cutoff"][k][idx])
        p = float(res["p_by_cutoff"][k][idx])
        out[k] = {
            "se": round(se, 6),
            "z": round(b / max(se, 1e-18), 4),
            "p_value": round(p, 6),
            "ci_low": round(b - 1.959963984540054 * se, 6),
            "ci_high": round(b + 1.959963984540054 * se, 6),
            "min_eig_raw": round(float(res["min_eig_by_cutoff"][k]), 6),
        }
    return out


def add_period_interactions(df, x_col, prefix="x"):
    out = df.copy()
    x = out[x_col].values.astype(float)
    yr = out["year"].values.astype(int)
    out[f"{prefix}_74_83"] = x * (yr <= 1983).astype(float)
    out[f"{prefix}_89"] = x * (yr == 1989).astype(float)
    out[f"{prefix}_90_95"] = x * ((yr >= 1990) & (yr <= 1995)).astype(float)
    out[f"{prefix}_96_00"] = x * (yr >= 1996).astype(float)
    out[f"{prefix}_90_00"] = x * (yr >= 1990).astype(float)
    out[f"{prefix}_90_91"] = x * ((yr >= 1990) & (yr <= 1991)).astype(float)
    out[f"{prefix}_90_92"] = x * ((yr >= 1990) & (yr <= 1992)).astype(float)
    out[f"{prefix}_92_00"] = x * (yr >= 1992).astype(float)
    out[f"{prefix}_trend"] = x * (yr - 1988).astype(float)
    return out


t_start = time.time()
print("=== PILLAR 1: WITHIN-BAHIA HISTORICAL SPREAD ANALYSIS (FROZEN V2.2 EXECUTION) ===", flush=True)

# 1. Load Frozen Foundation Data
amc = pd.read_csv(V2_DIR / "brazil_ibge_amc_closed_1974_2000.csv.gz")
exp = pd.read_csv(V2_DIR / "bahia_pereira1996_amc_exposure.csv")
shift_draws = pd.read_csv(V2_DIR / "bahia_pereira1996_continuous_shift_draws.csv.gz")
seat_pairs = pd.read_csv(V2_DIR / "bahia_placebo_seat_pairs_986.csv")

ba_all = amc[(amc["uf_name"] == "Bahia") & (amc["amc_code"].isin(exp["amc_code"]))].copy()
assert ba_all["amc_code"].nunique() == 89

# Compute 1984-1988 baseline production weights per AMC (complete analysis column, fallback obs_sum only for Castro Alves incomplete rows)
b84_88 = (
    ba_all[ba_all["year"].between(1984, 1988)]
    .groupby("amc_code")
    .agg(base_prod_84_88_complete=("cacao_prod", "mean"), base_prod_84_88_obs=("cacao_prod_obs_sum", "mean"))
    .reset_index()
)
exp = exp.merge(b84_88, on="amc_code", how="left")
exp["in_map"] = exp["primary_zone_code"] <= 5
exp["early_share_Z0_Z1"] = exp["share_Z0"] + exp["share_Z1"]
exp["earliest10_early_bin"] = exp["earliest_touched_10pct_zone"].isin(["Z0_1989_foci", "Z1_Apr1990", "Z2_Nov1990", "Z3_Apr1991"]).astype(float)
exp["seat_early_bin"] = exp["seat_point_zone"].isin(["Z0_1989_foci", "Z1_Apr1990", "Z2_Nov1990", "Z3_Apr1991"]).astype(float)
exp["dist_min_100km"] = exp["dist_min_foci_km"] / 100.0
exp["dist_uru_100km"] = exp["dist_urucuca_km"] / 100.0

ba = ba_all.merge(exp, on=["amc_code", "amc_name", "spatial_cluster_id"], how="left")
ba["log_prod_pos"] = np.where((ba["cacao_prod_complete"]) & (ba["cacao_prod"] > 0), np.log(np.where(ba["cacao_prod"] > 0, ba["cacao_prod"], 1.0)), np.nan)
ba["log_area_pos"] = np.where((ba["common_complete_pya"]) & (ba["cacao_area"] > 0), np.log(np.where(ba["cacao_area"] > 0, ba["cacao_area"], 1.0)), np.nan)
ba["log_yield_recomp_pos"] = np.where(
    (ba["common_complete_pya"]) & (ba["cacao_prod"] > 0) & (ba["cacao_area"] > 0),
    np.log(np.where((ba["cacao_prod"] > 0) & (ba["cacao_area"] > 0), 1000.0 * ba["cacao_prod"] / np.where(ba["cacao_area"] > 0, ba["cacao_area"], 1.0), 1.0)),
    np.nan,
)
ba["is_zero_prod"] = np.where(ba["cacao_prod_complete"], (ba["cacao_prod"] == 0.0).astype(float), np.nan)

# Complete-case slices
ba_comp_89 = ba[ba["cacao_prod_complete"]].copy()
ba_in36 = ba_comp_89[ba_comp_89["in_map"]].copy()
assert len(ba_comp_89) == 2399, f"Expected 2399 complete All-89 rows, got {len(ba_comp_89)}"
assert int((ba_comp_89["cacao_prod"] == 0).sum()) == 176
assert int(((ba_comp_89["cacao_prod"] == 0) & (ba_comp_89["year"] >= 1989)).sum()) == 55
assert len(ba_in36) == 972, f"Expected 972 complete In-Map 36 rows, got {len(ba_in36)}"

codes_89 = sorted(exp["amc_code"].astype(int).tolist())
codes_36 = sorted(exp[exp["in_map"]]["amc_code"].astype(int).tolist())
exp_89_ord = exp.set_index("amc_code").loc[codes_89]
exp_36_ord = exp.set_index("amc_code").loc[codes_36]
coords_89 = exp_89_ord[["centroid_x_km", "centroid_y_km"]].values
coords_36 = exp_36_ord[["centroid_x_km", "centroid_y_km"]].values
D_89 = np.linalg.norm(coords_89[:, None, :] - coords_89[None, :, :], axis=2)
D_36 = np.linalg.norm(coords_36[:, None, :] - coords_36[None, :, :], axis=2)

# ---------------------------------------------------------------------------
# 2. P1-Primary (Unweighted/No-Offset PPML, In-Map 36 AMCs) & P1-Corrob-OLS
# ---------------------------------------------------------------------------
df36 = add_period_interactions(ba_in36, "early_share_Z0_Z3", prefix="e")
p1_cols = ["e_74_83", "e_89", "e_90_95", "e_96_00"]
res_p1_ppml = ppml_lib.fit_ppml_fe_conley(
    df36, "amc_code", "year", "cacao_prod", p1_cols, D_36, codes_36, (50.0, 100.0, 150.0), nw_lag=3
)
# Conditional modeled tonnage contrast Delta Q_{90-95} = sum(Q_hat - exp(alpha_hat + gamma_hat))
mask_90_95_used = (res_p1_ppml["used_years"] >= 1990) & (res_p1_ppml["used_years"] <= 1995)
q_hat_9095 = float(np.sum(res_p1_ppml["fitted_mu"][mask_90_95_used]))
q_cf_9095 = float(np.sum(np.exp(res_p1_ppml["eta_fe_only"][mask_90_95_used])))
delta_q_9095 = q_hat_9095 - q_cf_9095
pct_delta_q_9095 = 100.0 * delta_q_9095 / max(q_cf_9095, 1e-9)

mask_96_00_used = (res_p1_ppml["used_years"] >= 1996) & (res_p1_ppml["used_years"] <= 2000)
q_hat_9600 = float(np.sum(res_p1_ppml["fitted_mu"][mask_96_00_used]))
q_cf_9600 = float(np.sum(np.exp(res_p1_ppml["eta_fe_only"][mask_96_00_used])))

p1_primary_summary = {
    "periods": {c: extract_coef_summary(res_p1_ppml, c) for c in p1_cols},
    "conditional_modeled_tonnage_contrast_90_95": {
        "sum_Q_hat_tonnes": round(q_hat_9095, 1),
        "sum_Q_cf_no_9095_interaction_tonnes": round(q_cf_9095, 1),
        "delta_Q_tonnes_6yr_total": round(delta_q_9095, 1),
        "delta_Q_pct_of_cf": round(pct_delta_q_9095, 2),
        "note": "Conditional model contrast setting only the 1990-95 early_share interaction to 0; NOT total Bahia disease loss.",
    },
    "conditional_modeled_tonnage_contrast_96_00": {
        "sum_Q_hat_tonnes": round(q_hat_9600, 1),
        "sum_Q_cf_tonnes": round(q_cf_9600, 1),
        "delta_Q_tonnes_5yr_total": round(q_hat_9600 - q_cf_9600, 1),
        "delta_Q_pct_of_cf": round(100.0 * (q_hat_9600 - q_cf_9600) / max(q_cf_9600, 1e-9), 2),
    },
}

print("\n[P1-Primary] Unweighted PPML (N=36 In-Map AMCs, 972 rows, ref=1984-88):")
for c in p1_cols:
    s = p1_primary_summary["periods"][c]
    c100 = s["conley_100km_L3"]
    print(f"  {c:10s}: beta={s['coef']:+.4f} ({s['pct_contrast_exp_minus_1']:+.1f}%) | Conley100_L3 SE={c100['se']:.4f}, P={c100['p_value']:.4f} | 95% CI [{c100['ci_low']:+.4f}, {c100['ci_high']:+.4f}]", flush=True)

# P1-Corrob-OLS: Weighted & Unweighted log FE-OLS (ref=1984-88) + extensive margin I(Q==0)
res_p1_ols_w = ppml_lib.fit_fe_ols_conley(
    df36, "amc_code", "year", "log_prod_pos", p1_cols, D_36, codes_36, weight_col="base_prod_84_88_complete", cutoff_kms=(50.0, 100.0, 150.0), nw_lag=3
)
res_p1_ols_u = ppml_lib.fit_fe_ols_conley(
    df36, "amc_code", "year", "log_prod_pos", p1_cols, D_36, codes_36, weight_col=None, cutoff_kms=(50.0, 100.0, 150.0), nw_lag=3
)
res_p1_ext = ppml_lib.fit_fe_ols_conley(
    df36, "amc_code", "year", "is_zero_prod", p1_cols, D_36, codes_36, weight_col=None, cutoff_kms=(100.0,), nw_lag=3
)
print("\n[P1-Corrob-OLS] 1984-88 Prod-Weighted Log FE-OLS (N=36 In-Map):")
for c in p1_cols:
    s = extract_coef_summary(res_p1_ols_w, c)
    c100 = s["conley_100km_L3"]
    print(f"  {c:10s}: beta={s['coef']:+.4f} ({s['pct_contrast_exp_minus_1']:+.1f}%) | Conley100_L3 SE={c100['se']:.4f}, P={c100['p_value']:.4f}", flush=True)

# ---------------------------------------------------------------------------
# 3. Yearly Dynamic Event Study (1974-2000, ref=1988) + Official CRAN HonestDiD 0.2.8
# ---------------------------------------------------------------------------
es_years = [y for y in range(1974, 2001) if y != 1988]
df36_es = df36.copy()
es_cols = []
for yr in es_years:
    cn = f"e_y{yr}"
    df36_es[cn] = df36_es["early_share_Z0_Z3"].values * (df36_es["year"].values == yr).astype(float)
    es_cols.append(cn)

res_es_ols_w = ppml_lib.fit_fe_ols_conley(
    df36_es, "amc_code", "year", "log_prod_pos", es_cols, D_36, codes_36, weight_col="base_prod_84_88_complete", cutoff_kms=(50.0, 100.0, 150.0), nw_lag=3
)
res_es_ppml = ppml_lib.fit_ppml_fe_conley(
    df36_es, "amc_code", "year", "cacao_prod", es_cols, D_36, codes_36, cutoff_kms=(50.0, 100.0, 150.0), nw_lag=3
)

# Save full dynamic event study table
es_rows = []
for yr in range(1974, 2001):
    ell = yr - 1989
    if yr == 1988:
        es_rows.append({"year": yr, "event_time": ell, "ppml_beta": 0.0, "ppml_se100": 0.0, "ppml_p100": None, "ols_w_beta": 0.0, "ols_w_se100": 0.0, "ols_w_p100": None})
    else:
        idx = es_cols.index(f"e_y{yr}")
        es_rows.append({
            "year": yr,
            "event_time": ell,
            "ppml_beta": round(float(res_es_ppml["beta"][idx]), 6),
            "ppml_se100": round(float(res_es_ppml["se_by_cutoff"]["conley_100km_L3"][idx]), 6),
            "ppml_p100": round(float(res_es_ppml["p_by_cutoff"]["conley_100km_L3"][idx]), 6),
            "ols_w_beta": round(float(res_es_ols_w["beta"][idx]), 6),
            "ols_w_se100": round(float(res_es_ols_w["se_by_cutoff"]["conley_100km_L3"][idx]), 6),
            "ols_w_p100": round(float(res_es_ols_w["p_by_cutoff"]["conley_100km_L3"][idx]), 6),
        })
df_es_out = pd.DataFrame(es_rows)
df_es_out.to_csv(RES_DIR / "p1_dynamic_event_study.csv", index=False)

# Assemble full event-time beta & joint Conley 100 km L=3 covariance (including ell=-1 [1988] as zero row/col)
full_years = list(range(1974, 2001))
full_ells = [y - 1989 for y in full_years]  # -15..+11, with 1988 -> -1, 1989 -> 0, 1990 -> 1 .. 1995 -> 6 .. 2000 -> 11
def build_full_es_vec_cov(res_es, key="conley_100km_L3"):
    m = len(full_years)
    b_full = np.zeros(m, dtype=float)
    V_full = np.zeros((m, m), dtype=float)
    nonref = [i for i, y in enumerate(full_years) if y != 1988]
    b_full[nonref] = res_es["beta"]
    V_sub = res_es["cov_by_cutoff"][key]
    for a_i, ia in enumerate(nonref):
        for b_i, ib in enumerate(nonref):
            V_full[ia, ib] = V_sub[a_i, b_i]
    return b_full, V_full

b_ols_full, V_ols_full = build_full_es_vec_cov(res_es_ols_w)
b_ppml_full, V_ppml_full = build_full_es_vec_cov(res_es_ppml)

# Pre-trend joint Wald test on 1979..1987 (ells -10..-2) using rank/nullspace guard!
pre_idx_79_87 = [full_years.index(y) for y in range(1979, 1988)]
pre_wald_ols = causal_lib._safe_wald_pretrend_test(b_ols_full[pre_idx_79_87], V_ols_full[np.ix_(pre_idx_79_87, pre_idx_79_87)], df2=len(codes_36) - 1)
pre_wald_ppml = causal_lib._safe_wald_pretrend_test(b_ppml_full[pre_idx_79_87], V_ppml_full[np.ix_(pre_idx_79_87, pre_idx_79_87)], df2=len(codes_36) - 1)

# Official CRAN HonestDiD 0.2.8 jobs queued for parallel multi-core R execution at end of script!
MBAR_GRID = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
MSD_GRID = (0.0, 0.005, 0.01, 0.02, 0.05)
hd_jobs = {
    "ols_w_1990_95": (b_ols_full, V_ols_full, (1, 6)),
    "ols_w_1990_00": (b_ols_full, V_ols_full, (1, 11)),
    "ppml_1990_95": (b_ppml_full, V_ppml_full, (1, 6)),
}

# ---------------------------------------------------------------------------
# 4. P1-S1 (1990-2000), P1-S2 (B1 1990-91 & 1990-92), P1-S3 (Matched Margins + 1992 Splits)
# ---------------------------------------------------------------------------
s1_ppml = ppml_lib.fit_ppml_fe_conley(df36, "amc_code", "year", "cacao_prod", ["e_74_83", "e_89", "e_90_00"], D_36, codes_36, (50.0, 100.0, 150.0), nw_lag=3)
s1_olsw = ppml_lib.fit_fe_ols_conley(df36, "amc_code", "year", "log_prod_pos", ["e_74_83", "e_89", "e_90_00"], D_36, codes_36, "base_prod_84_88_complete", (50.0, 100.0, 150.0), nw_lag=3)

# Short-run B1: strictly restricted to 1974-1991 (and 1974-1992 unknown-control sensitivity)
df36_b91 = df36[df36["year"] <= 1991].copy()
df36_b92 = df36[df36["year"] <= 1992].copy()
s2_b91_ppml = ppml_lib.fit_ppml_fe_conley(df36_b91, "amc_code", "year", "cacao_prod", ["e_74_83", "e_89", "e_90_91"], D_36, codes_36, (50.0, 100.0, 150.0), nw_lag=3)
s2_b92_ppml = ppml_lib.fit_ppml_fe_conley(df36_b92, "amc_code", "year", "cacao_prod", ["e_74_83", "e_89", "e_90_92"], D_36, codes_36, (50.0, 100.0, 150.0), nw_lag=3)
s2_b91_olsw = ppml_lib.fit_fe_ols_conley(df36_b91, "amc_code", "year", "log_prod_pos", ["e_74_83", "e_89", "e_90_91"], D_36, codes_36, "base_prod_84_88_complete", (100.0,), nw_lag=3)
s2_b92_olsw = ppml_lib.fit_fe_ols_conley(df36_b92, "amc_code", "year", "log_prod_pos", ["e_74_83", "e_89", "e_90_92"], D_36, codes_36, "base_prod_84_88_complete", (100.0,), nw_lag=3)

# S3 Matched Positive-Area Margins (Q, A, Y_recomp on EXACT identical rows!) + pre/post-1992 yield splits
df36_pos = df36[df36["log_prod_pos"].notna() & df36["log_area_pos"].notna() & df36["log_yield_recomp_pos"].notna()].copy()
s3_margins = {}
for mcol in ["log_prod_pos", "log_area_pos", "log_yield_recomp_pos"]:
    rw = ppml_lib.fit_fe_ols_conley(df36_pos, "amc_code", "year", mcol, p1_cols, D_36, codes_36, "base_prod_84_88_complete", (100.0,), nw_lag=3)
    ru = ppml_lib.fit_fe_ols_conley(df36_pos, "amc_code", "year", mcol, p1_cols, D_36, codes_36, None, (100.0,), nw_lag=3)
    s3_margins[mcol] = {
        "weighted": {c: extract_coef_summary(rw, c) for c in p1_cols},
        "unweighted": {c: extract_coef_summary(ru, c) for c in p1_cols},
    }
# Verify exact linear margin identity log Q = log A + log Y_recomp on matched positive-area rows!
for c in p1_cols:
    bQ = s3_margins["log_prod_pos"]["weighted"][c]["coef"]
    bA = s3_margins["log_area_pos"]["weighted"][c]["coef"]
    bY = s3_margins["log_yield_recomp_pos"]["weighted"][c]["coef"]
    assert abs(bQ - (bA + bY)) < 1e-5, f"Margin identity mismatch: {bQ} vs {bA}+{bY}"

# 1991->1992 unverified area step yield splits: (i) pre-1992 (1989-91 vs 1984-88), (ii) post-1992 (1992-2000 vs 1984-88), (iii) post-1992 vs 1992 baseline
df36_pos_pre92 = df36_pos[df36_pos["year"] <= 1991].copy()
df36_pos_pre92["e_89_91"] = df36_pos_pre92["early_share_Z0_Z3"] * df36_pos_pre92["year"].between(1989, 1991).astype(float)
df36_pos_post92 = df36_pos[df36_pos["year"] >= 1992].copy()
df36_pos_post92["e_93_95"] = df36_pos_post92["early_share_Z0_Z3"] * df36_pos_post92["year"].between(1993, 1995).astype(float)
df36_pos_post92["e_96_00_p"] = df36_pos_post92["early_share_Z0_Z3"] * df36_pos_post92["year"].between(1996, 2000).astype(float)
s3_yield_1992_splits = {
    "pre1992_89_91_vs_84_88": extract_coef_summary(
        ppml_lib.fit_fe_ols_conley(df36_pos_pre92, "amc_code", "year", "log_yield_recomp_pos", ["e_74_83", "e_89_91"], D_36, codes_36, "base_prod_84_88_complete", (100.0,), nw_lag=3), "e_89_91"
    ),
    "post1992_92_00_vs_84_88": extract_coef_summary(
        ppml_lib.fit_fe_ols_conley(df36_pos, "amc_code", "year", "log_yield_recomp_pos", ["e_74_83", "e_89", "e_90_91", "e_92_00"], D_36, codes_36, "base_prod_84_88_complete", (100.0,), nw_lag=3), "e_92_00"
    ),
    "post1992_93_95_vs_1992_base": extract_coef_summary(
        ppml_lib.fit_fe_ols_conley(df36_pos_post92, "amc_code", "year", "log_yield_recomp_pos", ["e_93_95", "e_96_00_p"], D_36, codes_36, "base_prod_84_88_complete", (100.0,), nw_lag=3), "e_93_95"
    ),
    "post1992_96_00_vs_1992_base": extract_coef_summary(
        ppml_lib.fit_fe_ols_conley(df36_pos_post92, "amc_code", "year", "log_yield_recomp_pos", ["e_93_95", "e_96_00_p"], D_36, codes_36, "base_prod_84_88_complete", (100.0,), nw_lag=3), "e_96_00_p"
    ),
}

# ---------------------------------------------------------------------------
# 5. P1-S4 Robustness Suite: S4a (Joint Pre-Trend), S4b (36 LOAO), S4c (TPS + 200 Shifts), S4d, S4e
# ---------------------------------------------------------------------------
# S4a: EXACT frozen joint pre-trend extrapolation model (zero post-1988 leverage on gamma_trend!)
df36_s4a = df36.copy()
s4a_cols = ["e_trend"] + [f"e_y{tau}" for tau in range(1989, 2001)]
for tau in range(1989, 2001):
    df36_s4a[f"e_y{tau}"] = df36_s4a["early_share_Z0_Z3"].values * (df36_s4a["year"].values == tau).astype(float)

res_s4a_ppml = ppml_lib.fit_ppml_fe_conley(df36_s4a, "amc_code", "year", "cacao_prod", s4a_cols, D_36, codes_36, (50.0, 100.0, 150.0), nw_lag=3)
res_s4a_olsw = ppml_lib.fit_fe_ols_conley(df36_s4a, "amc_code", "year", "log_prod_pos", s4a_cols, D_36, codes_36, "base_prod_84_88_complete", (50.0, 100.0, 150.0), nw_lag=3)

w_90_95 = np.zeros(len(s4a_cols))
for tau in range(1990, 1996):
    w_90_95[s4a_cols.index(f"e_y{tau}")] = 1.0 / 6.0
w_90_00 = np.zeros(len(s4a_cols))
for tau in range(1990, 2001):
    w_90_00[s4a_cols.index(f"e_y{tau}")] = 1.0 / 11.0

s4a_summary = {
    "ppml_gamma_trend_per_yr": extract_coef_summary(res_s4a_ppml, "e_trend"),
    "ppml_90_95_conley100_L3": ppml_lib.linear_contrast_inference(res_s4a_ppml["beta"], res_s4a_ppml["cov_by_cutoff"]["conley_100km_L3"], w_90_95),
    "ppml_90_95_conley50_L3": ppml_lib.linear_contrast_inference(res_s4a_ppml["beta"], res_s4a_ppml["cov_by_cutoff"]["conley_50km_L3"], w_90_95),
    "ppml_90_95_conley150_L3": ppml_lib.linear_contrast_inference(res_s4a_ppml["beta"], res_s4a_ppml["cov_by_cutoff"]["conley_150km_L3"], w_90_95),
    "ppml_90_00_conley100_L3": ppml_lib.linear_contrast_inference(res_s4a_ppml["beta"], res_s4a_ppml["cov_by_cutoff"]["conley_100km_L3"], w_90_00),
    "ols_w_gamma_trend_per_yr": extract_coef_summary(res_s4a_olsw, "e_trend"),
    "ols_w_90_95_conley100_L3": ppml_lib.linear_contrast_inference(res_s4a_olsw["beta"], res_s4a_olsw["cov_by_cutoff"]["conley_100km_L3"], w_90_95),
    "ols_w_90_00_conley100_L3": ppml_lib.linear_contrast_inference(res_s4a_olsw["beta"], res_s4a_olsw["cov_by_cutoff"]["conley_100km_L3"], w_90_00),
}
print("\n[P1-S4a] Joint Pre-Trend Extrapolated (1974-88 linear trend, zero post-88 leverage on trend):")
print(f"  PPML  gamma_trend={s4a_summary['ppml_gamma_trend_per_yr']['coef']:+.4f}/yr (P={s4a_summary['ppml_gamma_trend_per_yr']['conley_100km_L3']['p_value']:.4f}) | 1990-95={s4a_summary['ppml_90_95_conley100_L3']['est']:+.4f} (SE={s4a_summary['ppml_90_95_conley100_L3']['se']:.4f}, P={s4a_summary['ppml_90_95_conley100_L3']['p_value']:.4f})", flush=True)
print(f"  OLS_w gamma_trend={s4a_summary['ols_w_gamma_trend_per_yr']['coef']:+.4f}/yr (P={s4a_summary['ols_w_gamma_trend_per_yr']['conley_100km_L3']['p_value']:.4f}) | 1990-95={s4a_summary['ols_w_90_95_conley100_L3']['est']:+.4f} (SE={s4a_summary['ols_w_90_95_conley100_L3']['se']:.4f}, P={s4a_summary['ols_w_90_95_conley100_L3']['p_value']:.4f})", flush=True)

# Supplementary two-step AMC-specific 1974-1988 linear detrending on log_prod_pos (explicitly labeled unpropagated SE)
df36_2s = df36_pos.copy()
amc_slopes_pre = {}
for ac, grp in df36_2s[df36_2s["year"] <= 1988].groupby("amc_code"):
    tt = grp["year"].values.astype(float) - 1988.0
    yy = grp["log_prod_pos"].values.astype(float)
    tc = tt - tt.mean()
    amc_slopes_pre[int(ac)] = float(np.dot(tc, yy - yy.mean()) / max(np.dot(tc, tc), 1e-12))
df36_2s["log_prod_amc_detrended"] = df36_2s["log_prod_pos"] - df36_2s["amc_code"].map(amc_slopes_pre) * (df36_2s["year"] - 1988.0)
res_2s_olsw = ppml_lib.fit_fe_ols_conley(df36_2s, "amc_code", "year", "log_prod_amc_detrended", p1_cols, D_36, codes_36, "base_prod_84_88_complete", (100.0,), nw_lag=3)
s4a_summary["supp_twostep_amc_detrended_ols_w_90_95_unpropagated_se"] = extract_coef_summary(res_2s_olsw, "e_90_95")

# S4b: Leave-One-AMC-Out (LOAO across all 36 in-map AMCs!)
loao_rows = []
for drop_ac in codes_36:
    sub = df36[df36["amc_code"] != drop_ac].copy()
    keep_c = [c for c in codes_36 if c != drop_ac]
    keep_i = [codes_36.index(c) for c in keep_c]
    D_sub = D_36[np.ix_(keep_i, keep_i)]
    r_p = ppml_lib.fit_ppml_fe_conley(sub, "amc_code", "year", "cacao_prod", p1_cols, D_sub, keep_c, (100.0,), nw_lag=3)
    r_o = ppml_lib.fit_fe_ols_conley(sub, "amc_code", "year", "log_prod_pos", p1_cols, D_sub, keep_c, "base_prod_84_88_complete", (100.0,), nw_lag=3)
    loao_rows.append({
        "dropped_amc_code": drop_ac,
        "dropped_amc_name": str(exp_36_ord.loc[drop_ac, "amc_name"]),
        "base_prod_84_88": round(float(exp_36_ord.loc[drop_ac, "base_prod_84_88_complete"]), 1),
        "early_share_Z0_Z3": float(exp_36_ord.loc[drop_ac, "early_share_Z0_Z3"]),
        "ppml_90_95_beta": round(float(r_p["beta"][2]), 6),
        "ppml_90_95_se100": round(float(r_p["se_by_cutoff"]["conley_100km_L3"][2]), 6),
        "ppml_90_95_p100": round(float(r_p["p_by_cutoff"]["conley_100km_L3"][2]), 6),
        "olsw_90_95_beta": round(float(r_o["beta"][2]), 6),
        "olsw_90_95_p100": round(float(r_o["p_by_cutoff"]["conley_100km_L3"][2]), 6),
    })
df_loao = pd.DataFrame(loao_rows)
df_loao.to_csv(RES_DIR / "p1_loao_36.csv", index=False)
print(f"\n[P1-S4b] LOAO (36 AMCs): PPML 90-95 range [{df_loao['ppml_90_95_beta'].min():+.4f}, {df_loao['ppml_90_95_beta'].max():+.4f}] (P range [{df_loao['ppml_90_95_p100'].min():.4f}, {df_loao['ppml_90_95_p100'].max():.4f}])", flush=True)

# S4c: Continuous Map-Uncertainty Suite on FIXED 36 AMCs (TPS warp + 200 shared rigid-shift draws!)
df36_tps = add_period_interactions(ba_in36, "early_share_Z0_Z3_tps", prefix="tps")
res_tps_ppml = ppml_lib.fit_ppml_fe_conley(df36_tps, "amc_code", "year", "cacao_prod", ["tps_74_83", "tps_89", "tps_90_95", "tps_96_00"], D_36, codes_36, (100.0,), nw_lag=3)
res_tps_olsw = ppml_lib.fit_fe_ols_conley(df36_tps, "amc_code", "year", "log_prod_pos", ["tps_74_83", "tps_89", "tps_90_95", "tps_96_00"], D_36, codes_36, "base_prod_84_88_complete", (100.0,), nw_lag=3)

draws_36 = shift_draws.set_index("amc_code").loc[codes_36]
shift_res_rows = []
base_36_sorted = ba_in36.sort_values(["amc_code", "year"]).reset_index(drop=True)
yr_36 = base_36_sorted["year"].values.astype(int)
m_74_83 = (yr_36 <= 1983).astype(float)
m_89 = (yr_36 == 1989).astype(float)
m_90_95 = ((yr_36 >= 1990) & (yr_36 <= 1995)).astype(float)
m_96_00 = (yr_36 >= 1996).astype(float)
ac_36_vec = base_36_sorted["amc_code"].values.astype(int)
ac_to_row = {c: i for i, c in enumerate(codes_36)}
row_idx_36 = np.array([ac_to_row[c] for c in ac_36_vec], dtype=int)

for d_i in range(200):
    col_d = f"draw_{d_i:03d}"
    xv = draws_36[col_d].values[row_idx_36]
    base_36_sorted["d_74_83"] = xv * m_74_83
    base_36_sorted["d_89"] = xv * m_89
    base_36_sorted["d_90_95"] = xv * m_90_95
    base_36_sorted["d_96_00"] = xv * m_96_00
    rp = ppml_lib.fit_ppml_fe_conley(base_36_sorted, "amc_code", "year", "cacao_prod", ["d_74_83", "d_89", "d_90_95", "d_96_00"], D_36, codes_36, (100.0,), nw_lag=3)
    ro = ppml_lib.fit_fe_ols_conley(base_36_sorted, "amc_code", "year", "log_prod_pos", ["d_74_83", "d_89", "d_90_95", "d_96_00"], D_36, codes_36, "base_prod_84_88_complete", (100.0,), nw_lag=3)
    shift_res_rows.append({
        "draw_id": d_i,
        "ppml_90_95_beta": round(float(rp["beta"][2]), 6),
        "ppml_90_95_p100": round(float(rp["p_by_cutoff"]["conley_100km_L3"][2]), 6),
        "olsw_90_95_beta": round(float(ro["beta"][2]), 6),
        "olsw_90_95_p100": round(float(ro["p_by_cutoff"]["conley_100km_L3"][2]), 6),
    })
df_shift200 = pd.DataFrame(shift_res_rows)
df_shift200.to_csv(RES_DIR / "p1_shift200_sensitivity.csv", index=False)
print(f"[P1-S4c] 200-Shift Stress Range (fixed 36 AMCs): PPML 90-95 2.5-97.5% [{np.percentile(df_shift200['ppml_90_95_beta'], 2.5):+.4f}, {np.percentile(df_shift200['ppml_90_95_beta'], 97.5):+.4f}] | TPS={res_tps_ppml['beta'][2]:+.4f}", flush=True)

# S4d (drop Itubera_AMC) & S4e (Drop Camacan+Urucuca, Z0_Z1, earliest10, seat_zone, interior only)
def run_sub_spec(sub_df, x_var, label_tag):
    sub_codes = sorted(sub_df["amc_code"].unique().astype(int).tolist())
    sub_idx = [codes_89.index(c) for c in sub_codes]
    D_sub = D_89[np.ix_(sub_idx, sub_idx)]
    sd = add_period_interactions(sub_df, x_var, prefix="s")
    rp = ppml_lib.fit_ppml_fe_conley(sd, "amc_code", "year", "cacao_prod", ["s_74_83", "s_89", "s_90_95", "s_96_00"], D_sub, sub_codes, (100.0,), nw_lag=3)
    ro = ppml_lib.fit_fe_ols_conley(sd, "amc_code", "year", "log_prod_pos", ["s_74_83", "s_89", "s_90_95", "s_96_00"], D_sub, sub_codes, "base_prod_84_88_complete", (100.0,), nw_lag=3)
    return {
        "label": label_tag,
        "n_amcs": len(sub_codes),
        "ppml_90_95": extract_coef_summary(rp, "s_90_95"),
        "ppml_96_00": extract_coef_summary(rp, "s_96_00"),
        "olsw_90_95": extract_coef_summary(ro, "s_90_95"),
    }

s4_other = {
    "S4d_drop_Itubera_coverage_uncertain": run_sub_spec(ba_in36[ba_in36["amc_code"] != 2917300], "early_share_Z0_Z3", "Drop Itubera_AMC (N=35)"),
    "S4e_drop_Z0_Camacan_Urucuca": run_sub_spec(ba_in36[~ba_in36["amc_code"].isin([2905602, 2932705])], "early_share_Z0_Z3", "Drop Camacan & Urucuca (N=34)"),
    "S4e_early_share_Z0_Z1_Apr1990": run_sub_spec(ba_in36, "early_share_Z0_Z1", "Apr 1990 share Z0+Z1 (N=36)"),
    "S4e_earliest_touched_10pct_Z0_Z3": run_sub_spec(ba_in36, "earliest10_early_bin", "Earliest touched 10% in Z0-Z3 (N=36)"),
    "S4e_seat_point_in_Z0_Z3": run_sub_spec(ba_in36, "seat_early_bin", "Municipal seat in Z0-Z3 (N=36)"),
    "S4e_interior_non_straddling": run_sub_spec(ba_in36[~ba_in36["straddles_contour"]], "early_share_Z0_Z3", "Non-straddling interior only (N=15)"),
}

# ---------------------------------------------------------------------------
# 6. P1-S5 & P1-S6: All-Bahia (N=89) Distance Gradient + Exhaustive Seat-Based Spatial Placebo (89 & 986!)
# ---------------------------------------------------------------------------
df89 = add_period_interactions(ba_comp_89, "dist_min_100km", prefix="d")
df89_u = add_period_interactions(ba_comp_89, "dist_uru_100km", prefix="u")
d_cols = ["d_74_83", "d_89", "d_90_95", "d_96_00"]
u_cols = ["u_74_83", "u_89", "u_90_95", "u_96_00"]

res_89_ppml = ppml_lib.fit_ppml_fe_conley(df89, "amc_code", "year", "cacao_prod", d_cols, D_89, codes_89, (50.0, 100.0, 150.0), nw_lag=3)
res_89_ppml_9000 = ppml_lib.fit_ppml_fe_conley(df89, "amc_code", "year", "cacao_prod", ["d_74_83", "d_89", "d_90_00"], D_89, codes_89, (50.0, 100.0, 150.0), nw_lag=3)
res_89_olsw = ppml_lib.fit_fe_ols_conley(df89, "amc_code", "year", "log_prod_pos", d_cols, D_89, codes_89, "base_prod_84_88_obs", (50.0, 100.0, 150.0), nw_lag=3)
res_89_olsu = ppml_lib.fit_fe_ols_conley(df89, "amc_code", "year", "log_prod_pos", d_cols, D_89, codes_89, None, (50.0, 100.0, 150.0), nw_lag=3)
res_89_uru_ppml = ppml_lib.fit_ppml_fe_conley(df89_u, "amc_code", "year", "cacao_prod", u_cols, D_89, codes_89, (100.0,), nw_lag=3)

# All-89 Joint Pre-Trend Extrapolation (S4a-style, removing pre-1989 geographic growth gradient!)
df89_det = df89.copy()
d_det_cols = ["d_trend"] + [f"d_y{tau}" for tau in range(1989, 2001)]
for tau in range(1989, 2001):
    df89_det[f"d_y{tau}"] = df89_det["dist_min_100km"].values * (df89_det["year"].values == tau).astype(float)
res_89_det_ppml = ppml_lib.fit_ppml_fe_conley(df89_det, "amc_code", "year", "cacao_prod", d_det_cols, D_89, codes_89, (100.0,), nw_lag=3)
res_89_det_olsw = ppml_lib.fit_fe_ols_conley(df89_det, "amc_code", "year", "log_prod_pos", d_det_cols, D_89, codes_89, "base_prod_84_88_obs", (100.0,), nw_lag=3)
w89_90_95 = np.zeros(len(d_det_cols))
for tau in range(1990, 1996): w89_90_95[d_det_cols.index(f"d_y{tau}")] = 1.0 / 6.0
w89_90_00 = np.zeros(len(d_det_cols))
for tau in range(1990, 2001): w89_90_00[d_det_cols.index(f"d_y{tau}")] = 1.0 / 11.0

# All-89 Dynamic Event Study (ref=1988) + Official CRAN HonestDiD 0.2.8
df89_es = df89.copy()
d_es_cols = []
for yr in es_years:
    cn = f"d_y{yr}"
    df89_es[cn] = df89_es["dist_min_100km"].values * (df89_es["year"].values == yr).astype(float)
    d_es_cols.append(cn)
res_89_es_olsw = ppml_lib.fit_fe_ols_conley(df89_es, "amc_code", "year", "log_prod_pos", d_es_cols, D_89, codes_89, "base_prod_84_88_obs", (100.0,), nw_lag=3)
b89_full, V89_full = build_full_es_vec_cov(res_89_es_olsw)
hd_jobs["all89_90_95"] = (b89_full, V89_full, (1, 6))
hd_jobs["all89_90_00"] = (b89_full, V89_full, (1, 11))

# S6 Castro Alves Completeness Sensitivities (D1 drop Castro Alves N=88; D2 *_obs_sum)
df88_d1 = df89[df89["amc_code"] != 2907301].copy()
keep_88 = [c for c in codes_89 if c != 2907301]
idx_88 = [codes_89.index(c) for c in keep_88]
res_88_d1_ppml = ppml_lib.fit_ppml_fe_conley(df88_d1, "amc_code", "year", "cacao_prod", d_cols, D_89[np.ix_(idx_88, idx_88)], keep_88, (100.0,), nw_lag=3)
df89_d2 = add_period_interactions(ba.copy(), "dist_min_100km", prefix="d")
res_89_d2_ppml = ppml_lib.fit_ppml_fe_conley(df89_d2, "amc_code", "year", "cacao_prod_obs_sum", d_cols, D_89, codes_89, (100.0,), nw_lag=3)

# Consistent Exhaustive SEAT-BASED Spatial Placebo Benchmark (Pollmann 2022)
# Outcome units = AMC grid centroids; Observed & ALL candidate foci = unrounded seat_x_km, seat_y_km!
# Observed statistic is read directly from the exact candidate row (zero discrepancy / exact tie consistency!)
print("\n[P1-S5 Spatial Placebo] Running consistent exhaustive 89-seat & 986-seat-pair benchmarks...", flush=True)
cent_89 = exp_89_ord[["centroid_x_km", "centroid_y_km"]].values
seat_89 = exp_89_ord[["seat_x_km", "seat_y_km"]].values
D_cent_to_seat = np.linalg.norm(cent_89[:, None, :] - seat_89[None, :, :], axis=2) / 100.0  # (89 outcome AMCs x 89 focus seats)

# Build fast cross-sectional period-change vectors for exact exhaustive 986-pair benchmark (unadjusted & detrended)
# AND exact PPML on all 89 single seats + all 986 seat pairs!
ba_sort = ba_comp_89.sort_values(["amc_code", "year"]).reset_index(drop=True)
ac89_idx_map = {c: i for i, c in enumerate(codes_89)}
row89_u = np.array([ac89_idx_map[c] for c in ba_sort["amc_code"].values], dtype=int)
yr89_v = ba_sort["year"].values.astype(int)
m89_7483 = (yr89_v <= 1983).astype(float)
m89_89 = (yr89_v == 1989).astype(float)
m89_9095 = ((yr89_v >= 1990) & (yr89_v <= 1995)).astype(float)
m89_9600 = (yr89_v >= 1996).astype(float)
m89_9000 = (yr89_v >= 1990).astype(float)

# Vectorized exact OLS/WLS on 1990-95 and 1990-2000 log change (positive-area complete) + exact PPML!
# First: fast exact PPML across all 89 single seats
single_seat_rows = []
for s_i, sc in enumerate(codes_89):
    xv = D_cent_to_seat[row89_u, s_i]
    ba_sort["p_74_83"] = xv * m89_7483
    ba_sort["p_89"] = xv * m89_89
    ba_sort["p_90_95"] = xv * m89_9095
    ba_sort["p_96_00"] = xv * m89_9600
    rp = ppml_lib.fit_ppml_fe_conley(ba_sort, "amc_code", "year", "cacao_prod", ["p_74_83", "p_89", "p_90_95", "p_96_00"], D_89, codes_89, cutoff_kms=(), nw_lag=3)
    single_seat_rows.append({
        "amc_code": sc,
        "amc_name": str(exp_89_ord.loc[sc, "amc_name"]),
        "is_observed_urucuca": (sc == 2932705),
        "ppml_90_95_beta": float(rp["beta"][2]),
        "ppml_96_00_beta": float(rp["beta"][3]),
    })
df_sp89 = pd.DataFrame(single_seat_rows)
obs_u_row = df_sp89[df_sp89["is_observed_urucuca"]].iloc[0]
# Deterministic exhaustive rank: count(|b_cand| >= |b_obs|) / N_total (counts observed ONCE!)
rank_sp89_9095 = float((df_sp89["ppml_90_95_beta"].abs() >= abs(obs_u_row["ppml_90_95_beta"]) - 1e-12).sum() / len(df_sp89))
rank_sp89_9600 = float((df_sp89["ppml_96_00_beta"].abs() >= abs(obs_u_row["ppml_96_00_beta"]) - 1e-12).sum() / len(df_sp89))

# Second: exact PPML across ALL 986 seat pairs from bahia_placebo_seat_pairs_986.csv!
pair_rows = []
for _, pr in seat_pairs.iterrows():
    ia = ac89_idx_map[int(pr["amc_a"])]
    ib = ac89_idx_map[int(pr["amc_b"])]
    xv = np.minimum(D_cent_to_seat[row89_u, ia], D_cent_to_seat[row89_u, ib])
    ba_sort["p_74_83"] = xv * m89_7483
    ba_sort["p_89"] = xv * m89_89
    ba_sort["p_90_95"] = xv * m89_9095
    ba_sort["p_96_00"] = xv * m89_9600
    rp = ppml_lib.fit_ppml_fe_conley(ba_sort, "amc_code", "year", "cacao_prod", ["p_74_83", "p_89", "p_90_95", "p_96_00"], D_89, codes_89, cutoff_kms=(), nw_lag=3)
    pair_rows.append({
        "pair_id": int(pr["pair_id"]),
        "amc_a": int(pr["amc_a"]),
        "amc_b": int(pr["amc_b"]),
        "seat_dist_km": float(pr["seat_dist_km"]),
        "is_observed_foci_pair": bool(pr["is_observed_foci_pair"]),
        "ppml_90_95_beta": round(float(rp["beta"][2]), 6),
        "ppml_96_00_beta": round(float(rp["beta"][3]), 6),
    })
df_sp986 = pd.DataFrame(pair_rows)
df_sp986.to_csv(RES_DIR / "p1_s5_placebo_986_seat_pairs_ppml.csv", index=False)
obs_p_row = df_sp986[df_sp986["is_observed_foci_pair"]].iloc[0]
rank_sp986_9095 = float((df_sp986["ppml_90_95_beta"].abs() >= abs(obs_p_row["ppml_90_95_beta"]) - 1e-12).sum() / len(df_sp986))
rank_sp986_9600 = float((df_sp986["ppml_96_00_beta"].abs() >= abs(obs_p_row["ppml_96_00_beta"]) - 1e-12).sum() / len(df_sp986))
print(f"  All-89 PPML 90-95 obs={obs_p_row['ppml_90_95_beta']:+.4f} (986-pair two-sided rank={rank_sp986_9095:.4f}) | 96-00 obs={obs_p_row['ppml_96_00_beta']:+.4f} (rank={rank_sp986_9600:.4f})", flush=True)
print(f"  All-89 PPML Detrended (S4a-style) 90-95={ppml_lib.linear_contrast_inference(res_89_det_ppml['beta'], res_89_det_ppml['cov_by_cutoff']['conley_100km_L3'], w89_90_95)['est']:+.4f} (P={ppml_lib.linear_contrast_inference(res_89_det_ppml['beta'], res_89_det_ppml['cov_by_cutoff']['conley_100km_L3'], w89_90_95)['p_value']:.4f})", flush=True)

# Run all 5 official CRAN HonestDiD 0.2.8 jobs in parallel across 5 CPU cores (exact default gridPoints=1000!)
print("\n[HonestDiD 0.2.8] Running all 5 Pillar 1 R HonestDiD jobs in parallel (max_workers=5)...", flush=True)
def _run_hd_job(item):
    k_name, (b_v, V_m, pw_t) = item
    t0_j = time.time()
    hr = causal_lib.honest_did_official_r(
        b_v, V_m, full_ells, post_window=pw_t, pre_window=(-10, -2),
        mbar_grid=MBAR_GRID, m_sd_grid=MSD_GRID, alpha=0.05, expected_version="0.2.8"
    )
    hr.pop("session_info_text", None)
    print(f"  [HD DONE {time.time()-t0_j:.1f}s] {k_name:16s}: theta={hr['theta_hat']:+.4f} | RM={hr['mbar_max_grid_excluding_zero']} ({hr['rm_status']}) | SD={hr['m_sd_max_grid_excluding_zero']} ({hr['sd_status']})", flush=True)
    return k_name, hr

hd_res_map = {}
with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
    for k_name, hr in ex.map(_run_hd_job, hd_jobs.items()):
        hd_res_map[k_name] = hr

hd_ols_9095 = hd_res_map["ols_w_1990_95"]
hd_ols_9000 = hd_res_map["ols_w_1990_00"]
hd_ppml_9095 = hd_res_map["ppml_1990_95"]
hd_89_9095 = hd_res_map["all89_90_95"]
hd_89_9000 = hd_res_map["all89_90_00"]

# ---------------------------------------------------------------------------
# 7. Save Complete Pillar 1 Results JSON (Strict RFC 8259 JSON, zero NaN!)
# ---------------------------------------------------------------------------
p1_results = sanitize_json({
    "execution_timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    "elapsed_seconds": round(time.time() - t_start, 2),
    "P1_Primary_PPML_InMap36": p1_primary_summary,
    "P1_Corrob_OLS_InMap36": {
        "weighted_1984_88": {c: extract_coef_summary(res_p1_ols_w, c) for c in p1_cols},
        "unweighted": {c: extract_coef_summary(res_p1_ols_u, c) for c in p1_cols},
        "extensive_margin_I_Q_eq_0": {c: extract_coef_summary(res_p1_ext, c) for c in p1_cols},
    },
    "P1_Dynamic_EventStudy_and_HonestDiD": {
        "pre_wald_1979_87_ols_w": pre_wald_ols,
        "pre_wald_1979_87_ppml": pre_wald_ppml,
        "honestdid_ols_w_1990_95_ref1988": hd_ols_9095,
        "honestdid_ols_w_1990_00_ref1988": hd_ols_9000,
        "honestdid_ppml_1990_95_ref1988": hd_ppml_9095,
    },
    "P1_S1_LongRun_1990_2000": {
        "ppml": extract_coef_summary(s1_ppml, "e_90_00"),
        "ols_w": extract_coef_summary(s1_olsw, "e_90_00"),
    },
    "P1_S2_ShortRun_B1": {
        "1990_91_strict_pre_Apr1992_ppml": extract_coef_summary(s2_b91_ppml, "e_90_91"),
        "1990_91_strict_pre_Apr1992_olsw": extract_coef_summary(s2_b91_olsw, "e_90_91"),
        "1990_92_unknown_control_sens_ppml": extract_coef_summary(s2_b92_ppml, "e_90_92"),
        "1990_92_unknown_control_sens_olsw": extract_coef_summary(s2_b92_olsw, "e_90_92"),
    },
    "P1_S3_Matched_PositiveArea_Margins": {
        "n_obs_matched_pos": int(len(df36_pos)),
        "margins": s3_margins,
        "yield_1992_step_splits": s3_yield_1992_splits,
    },
    "P1_S4_Robustness": {
        "S4a_joint_pretrend_extrapolation": s4a_summary,
        "S4b_LOAO_36_summary": {
            "ppml_90_95_min": round(float(df_loao["ppml_90_95_beta"].min()), 6),
            "ppml_90_95_max": round(float(df_loao["ppml_90_95_beta"].max()), 6),
            "ppml_90_95_median": round(float(df_loao["ppml_90_95_beta"].median()), 6),
            "ppml_90_95_p100_min": round(float(df_loao["ppml_90_95_p100"].min()), 6),
            "ppml_90_95_p100_max": round(float(df_loao["ppml_90_95_p100"].max()), 6),
            "most_influential_towards_zero": df_loao.sort_values("ppml_90_95_beta", ascending=False).head(3).to_dict(orient="records"),
            "most_influential_away_from_zero": df_loao.sort_values("ppml_90_95_beta", ascending=True).head(3).to_dict(orient="records"),
        },
        "S4c_continuous_map_uncertainty_fixed36": {
            "tps_warp_ppml_90_95": extract_coef_summary(res_tps_ppml, "tps_90_95"),
            "tps_warp_olsw_90_95": extract_coef_summary(res_tps_olsw, "tps_90_95"),
            "shift200_ppml_90_95_p025": round(float(np.percentile(df_shift200["ppml_90_95_beta"], 2.5)), 6),
            "shift200_ppml_90_95_median": round(float(np.median(df_shift200["ppml_90_95_beta"])), 6),
            "shift200_ppml_90_95_p975": round(float(np.percentile(df_shift200["ppml_90_95_beta"], 97.5)), 6),
            "shift200_olsw_90_95_p025": round(float(np.percentile(df_shift200["olsw_90_95_beta"], 2.5)), 6),
            "shift200_olsw_90_95_p975": round(float(np.percentile(df_shift200["olsw_90_95_beta"], 97.5)), 6),
        },
        "S4d_and_S4e_alternative_exposures": s4_other,
    },
    "P1_S5_S6_All89_Distance_and_Placebo": {
        "all89_dist_min_ppml": {c: extract_coef_summary(res_89_ppml, c) for c in d_cols},
        "all89_dist_min_ppml_90_00": extract_coef_summary(res_89_ppml_9000, "d_90_00"),
        "all89_dist_min_olsw": {c: extract_coef_summary(res_89_olsw, c) for c in d_cols},
        "all89_dist_min_olsu": {c: extract_coef_summary(res_89_olsu, c) for c in d_cols},
        "all89_dist_uru_ppml": {c: extract_coef_summary(res_89_uru_ppml, c) for c in u_cols},
        "all89_detrended_ppml_gamma_trend": extract_coef_summary(res_89_det_ppml, "d_trend"),
        "all89_detrended_ppml_90_95": ppml_lib.linear_contrast_inference(res_89_det_ppml["beta"], res_89_det_ppml["cov_by_cutoff"]["conley_100km_L3"], w89_90_95),
        "all89_detrended_ppml_90_00": ppml_lib.linear_contrast_inference(res_89_det_ppml["beta"], res_89_det_ppml["cov_by_cutoff"]["conley_100km_L3"], w89_90_00),
        "all89_detrended_olsw_90_95": ppml_lib.linear_contrast_inference(res_89_det_olsw["beta"], res_89_det_olsw["cov_by_cutoff"]["conley_100km_L3"], w89_90_95),
        "all89_honestdid_olsw_90_95": hd_89_9095,
        "all89_honestdid_olsw_90_00": hd_89_9000,
        "S6_castro_D1_drop_AMC_N88_ppml_90_95": extract_coef_summary(res_88_d1_ppml, "d_90_95"),
        "S6_castro_D2_obs_sum_ppml_90_95": extract_coef_summary(res_89_d2_ppml, "d_90_95"),
        "spatial_placebo_pollmann2022_exhaustive": {
            "single_seat_89_urucuca_obs_90_95": round(float(obs_u_row["ppml_90_95_beta"]), 6),
            "single_seat_89_urucuca_rank_90_95": round(rank_sp89_9095, 5),
            "single_seat_89_urucuca_obs_96_00": round(float(obs_u_row["ppml_96_00_beta"]), 6),
            "single_seat_89_urucuca_rank_96_00": round(rank_sp89_9600, 5),
            "two_seat_986_pairs_obs_90_95": round(float(obs_p_row["ppml_90_95_beta"]), 6),
            "two_seat_986_pairs_rank_90_95": round(rank_sp986_9095, 5),
            "two_seat_986_pairs_obs_96_00": round(float(obs_p_row["ppml_96_00_beta"]), 6),
            "two_seat_986_pairs_rank_96_00": round(rank_sp986_9600, 5),
            "rank_formula": "count_over_all_N(|b_cand| >= |b_obs|) / N_total (observed included once)",
        },
    },
})

out_p = RES_DIR / "v2_pillar1_bahia_results.json"
out_p.write_text(json.dumps(p1_results, indent=2, allow_nan=False), encoding="utf-8")
print(f"\n[DONE] Saved Pillar 1 results -> {out_p} in {time.time() - t_start:.1f}s", flush=True)
