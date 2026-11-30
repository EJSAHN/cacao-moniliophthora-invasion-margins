"""Frozen V2 Execution Script 3: Auxiliary, Descriptive & Exploratory Modules (§4 of Plan V2.2).

Strictly scoped per V2_PRE_EXECUTION_ANALYSIS_PLAN.md §4:
  1. Bahia vs Espirito Santo (1974-2000 Closed AMC Panel) — AUXILIARY ONLY:
     - Multi-year baseline sensitivity (1984-88 primary; plus 1982-88, 1986-88, 1988)
     - Both statewide observed-sum ratio (all 107 closed BA AMCs vs all 33 closed ES AMCs, 0.0 t state diff)
       and unweighted established-AMC mean log difference (89 complete BA AMCs vs 8 complete ES AMCs)
     - Matched common_complete_pya production, area, and recomputed yield (1000*Q/A)
     - In-time placebos (1979-84 vs 1974-78; 1984-88 vs 1979-83)
     - Closed statewide Bahia descriptive trajectory (1974-2000 and 1974-2025)
  2. State-Level ASCM (1974-2000 truncated pre-2001 ES WB onset; 3 donors: ES, Para, Amazonas) — DESCRIPTIVE ONLY:
     - Shared fixed_donor_weights fit on log_cacao_prod enforced across prod, area, and yield_recomp.
  3. Ghana District Wet-Season Rainfall-Slope Heterogeneity (Albright et al. 2026 Zenodo data) — EXPLORATORY ONLY:
     - Explicitly framed as geographic wet-season sensitivity heterogeneity, NOT causal P. megakarya attribution
       (citing Ali et al. 2016 Plant Pathology 65(7):1095-1108, DOI:10.1111/ppa.12496).
     - Unweighted (excludes post-outcome production_2022_23_tonnes), Conley spatial SEs (50/100/150 km),
       lat/lon + dry-season slope controls, and 4-rainfall-product Holm FWER correction.
  4. Conditional Transboundary Biosecurity Stress Scenarios (Cote d'Ivoire + Ghana) — CONDITIONAL SCENARIO ONLY:
     - Exact dynamic cumulative loss sum_{h=1..15}[1 - exp(ATT_h)] using real estimated CS joint covariance
       from results/v2/p2_cs_joint_covs.npz (zero Jensen shortcut, zero covariance transplantation).
     - Reports BOTH All_Invaded (N=18) AND Mon_Pre5Mean1k_7 (N=7) / Mon_PreMax1k_8 (N=8) sensitivities.
     - Conditional immediate-onset (t=0) probability-reduction accounting threshold in percentage points (pp; no empirical ROI claim).
"""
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
from scipy import linalg, stats

_spec_cl = importlib.util.spec_from_file_location("causal_lib", ROOT / "code" / "03_causal_estimators_lib.py")
causal_lib = importlib.util.module_from_spec(_spec_cl)
_spec_cl.loader.exec_module(causal_lib)

V2_DIR = ROOT / "data" / "v2"
CUR_DIR = ROOT / "data" / "curated"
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


def conley_cs_ols(y, X, D_km, cutoff_km=100.0):
    """Cross-sectional OLS with Bartlett Conley spatial SEs (PSD spectral floor)."""
    n, k = X.shape
    XtX = X.T @ X
    beta = linalg.solve(XtX, X.T @ y, assume_a="pos")
    resid = y - X @ beta
    u = X * resid[:, None]
    K = np.maximum(0.0, 1.0 - D_km / float(cutoff_km))
    meat = 0.5 * (u.T @ K @ u + (u.T @ K @ u).T)
    eigs, vecs = linalg.eigh(meat)
    meat_psd = (vecs * np.maximum(eigs, 0.0)) @ vecs.T
    bread = linalg.inv(XtX)
    V = bread @ meat_psd @ bread
    se = np.sqrt(np.maximum(np.diag(V), 1e-18))
    t_st = beta / se
    p_v = 2.0 * stats.norm.sf(np.abs(t_st))
    return beta, se, p_v


t_start = time.time()
print("=== AUXILIARY, DESCRIPTIVE & EXPLORATORY MODULES (FROZEN V2.2 EXECUTION) ===", flush=True)

# ---------------------------------------------------------------------------
# 1. AUXILIARY: Bahia vs Espirito Santo (1974-2000 Closed Complete-Case AMC Panel)
# ---------------------------------------------------------------------------
amc = pd.read_csv(V2_DIR / "brazil_ibge_amc_closed_1974_2000.csv.gz")
amc25 = pd.read_csv(V2_DIR / "brazil_ibge_amc_closed_1974_2025.csv.gz")
exp = pd.read_csv(V2_DIR / "bahia_pereira1996_amc_exposure.csv")

# Established AMCs: >=5 positive prod years in 1974-1988 (89 BA, 8 ES)
pre_pos = amc[(amc["year"] <= 1988) & (amc["cacao_prod_obs_sum"] > 0)].groupby(["uf_name", "amc_code"])["year"].nunique()
ba_est = sorted(int(c) for (u, c), cnt in pre_pos.items() if u == "Bahia" and cnt >= 5)
es_est = sorted(int(c) for (u, c), cnt in pre_pos.items() if u == "Espirito Santo" and cnt >= 5)
assert len(ba_est) == 89 and len(es_est) == 8

sub_baes = amc[amc["amc_code"].isin(ba_est + es_est)].copy()

# Bahia statewide descriptive trajectory (complete obs_sum = exact IBGE state tonnage conservation!)
ba_yr_tot = amc25[amc25["uf_name"] == "Bahia"].groupby("year").agg(
    ba_prod_tonnes=("cacao_prod_obs_sum", "sum"),
    ba_area_ha=("cacao_area_obs_sum", "sum"),
).reset_index()
ba_yr_tot["ba_yield_recomp_kg_ha"] = 1000.0 * ba_yr_tot["ba_prod_tonnes"] / ba_yr_tot["ba_area_ha"]
es_yr_tot = amc[amc["uf_name"] == "Espirito Santo"].groupby("year").agg(
    es_prod_tonnes=("cacao_prod_obs_sum", "sum"),
    es_area_ha=("cacao_area_obs_sum", "sum"),
).reset_index()
es_yr_tot["es_yield_recomp_kg_ha"] = 1000.0 * es_yr_tot["es_prod_tonnes"] / es_yr_tot["es_area_ha"]
ba_es_series = ba_yr_tot[ba_yr_tot["year"] <= 2000].merge(es_yr_tot, on="year", how="left")
ba_es_series.to_csv(RES_DIR / "aux_bahia_es_state_series_1974_2000.csv", index=False)

ba_desc = {
    "ba_mean_prod_1974_83": round(float(ba_yr_tot[ba_yr_tot["year"].between(1974, 1983)]["ba_prod_tonnes"].mean()), 1),
    "ba_mean_prod_1984_88": round(float(ba_yr_tot[ba_yr_tot["year"].between(1984, 1988)]["ba_prod_tonnes"].mean()), 1),
    "ba_peak_prod_year": int(ba_yr_tot.loc[ba_yr_tot["ba_prod_tonnes"].idxmax(), "year"]),
    "ba_peak_prod_tonnes": round(float(ba_yr_tot["ba_prod_tonnes"].max()), 1),
    "ba_mean_prod_1990_95": round(float(ba_yr_tot[ba_yr_tot["year"].between(1990, 1995)]["ba_prod_tonnes"].mean()), 1),
    "ba_mean_prod_1996_00": round(float(ba_yr_tot[ba_yr_tot["year"].between(1996, 2000)]["ba_prod_tonnes"].mean()), 1),
    "ba_trough_1990_05_year": int(ba_yr_tot[ba_yr_tot["year"].between(1990, 2005)].sort_values("ba_prod_tonnes").iloc[0]["year"]),
    "ba_trough_1990_05_tonnes": round(float(ba_yr_tot[ba_yr_tot["year"].between(1990, 2005)]["ba_prod_tonnes"].min()), 1),
    "ba_pct_drop_84_88_to_96_00": round(100.0 * (ba_yr_tot[ba_yr_tot["year"].between(1996, 2000)]["ba_prod_tonnes"].mean() / ba_yr_tot[ba_yr_tot["year"].between(1984, 1988)]["ba_prod_tonnes"].mean() - 1.0), 2),
    "ba_pct_drop_84_88_to_2000": round(100.0 * (float(ba_yr_tot[ba_yr_tot["year"] == 2000]["ba_prod_tonnes"].iloc[0]) / ba_yr_tot[ba_yr_tot["year"].between(1984, 1988)]["ba_prod_tonnes"].mean() - 1.0), 2),
    "ba_area_step_1991_to_1992_pct": round(100.0 * (float(ba_yr_tot[ba_yr_tot["year"] == 1992]["ba_area_ha"].iloc[0]) / float(ba_yr_tot[ba_yr_tot["year"] == 1991]["ba_area_ha"].iloc[0]) - 1.0), 2),
}

# Multi-year baseline sensitivity (1984-88 primary, 1982-88, 1986-88, 1988) — Weighted (state-sum) & Unweighted (complete matched AMCs)
baes_baselines = {}
for b_lbl, (b0, b1) in [("1984_88_primary", (1984, 1988)), ("1982_88", (1982, 1988)), ("1986_88", (1986, 1988)), ("1988_single_yr", (1988, 1988))]:
    entry = {}
    for w_lbl, (p0, p1) in [("post_1990_95", (1990, 1995)), ("post_1996_00", (1996, 2000)), ("post_1990_00", (1990, 2000))]:
        # State-level weighted DiD (log ratio of state totals, exact Q = A * Y_recomp / 1000!)
        ba_b_q = ba_es_series[ba_es_series["year"].between(b0, b1)]["ba_prod_tonnes"].mean()
        ba_p_q = ba_es_series[ba_es_series["year"].between(p0, p1)]["ba_prod_tonnes"].mean()
        es_b_q = ba_es_series[ba_es_series["year"].between(b0, b1)]["es_prod_tonnes"].mean()
        es_p_q = ba_es_series[ba_es_series["year"].between(p0, p1)]["es_prod_tonnes"].mean()
        did_w_q = math.log(ba_p_q / ba_b_q) - math.log(es_p_q / es_b_q)

        ba_b_a = ba_es_series[ba_es_series["year"].between(b0, b1)]["ba_area_ha"].mean()
        ba_p_a = ba_es_series[ba_es_series["year"].between(p0, p1)]["ba_area_ha"].mean()
        es_b_a = ba_es_series[ba_es_series["year"].between(b0, b1)]["es_area_ha"].mean()
        es_p_a = ba_es_series[ba_es_series["year"].between(p0, p1)]["es_area_ha"].mean()
        did_w_a = math.log(ba_p_a / ba_b_a) - math.log(es_p_a / es_b_a)
        did_w_y = did_w_q - did_w_a

        # Unweighted AMC mean log change on matched positive complete_pya cells
        pos_m = sub_baes[(sub_baes["common_complete_pya"]) & (sub_baes["cacao_prod"] > 0) & (sub_baes["cacao_area"] > 0)].copy()
        pos_m["lq"] = np.log(pos_m["cacao_prod"])
        pos_m["la"] = np.log(pos_m["cacao_area"])
        pos_m["ly"] = np.log(1000.0 * pos_m["cacao_prod"] / pos_m["cacao_area"])
        unw = {}
        for nm in ["lq", "la", "ly"]:
            mb = pos_m[pos_m["year"].between(b0, b1)].groupby(["uf_name", "amc_code"])[nm].mean()
            mp = pos_m[pos_m["year"].between(p0, p1)].groupby(["uf_name", "amc_code"])[nm].mean()
            diff = (mp - mb).dropna()
            ba_d = diff.xs("Bahia", level="uf_name")
            es_d = diff.xs("Espirito Santo", level="uf_name")
            unw[nm] = round(float(ba_d.mean() - es_d.mean()), 4)

        entry[w_lbl] = {
            "weighted_log_Q": round(did_w_q, 4),
            "weighted_pct_Q": round(100.0 * (math.exp(did_w_q) - 1.0), 2),
            "weighted_log_A": round(did_w_a, 4),
            "weighted_pct_A": round(100.0 * (math.exp(did_w_a) - 1.0), 2),
            "weighted_log_Y": round(did_w_y, 4),
            "weighted_pct_Y": round(100.0 * (math.exp(did_w_y) - 1.0), 2),
            "unweighted_log_Q": unw["lq"],
            "unweighted_pct_Q": round(100.0 * (math.exp(unw["lq"]) - 1.0), 2),
            "unweighted_log_A": unw["la"],
            "unweighted_log_Y": unw["ly"],
        }
    baes_baselines[b_lbl] = entry

# In-time placebos (pre-1989)
in_time_placebos = {}
for pl_lbl, (b0, b1), (p0, p1) in [("placebo_79_84_vs_74_78", (1974, 1978), (1979, 1984)), ("placebo_84_88_vs_79_83", (1979, 1983), (1984, 1988))]:
    ba_b = ba_es_series[ba_es_series["year"].between(b0, b1)]["ba_prod_tonnes"].mean()
    ba_p = ba_es_series[ba_es_series["year"].between(p0, p1)]["ba_prod_tonnes"].mean()
    es_b = ba_es_series[ba_es_series["year"].between(b0, b1)]["es_prod_tonnes"].mean()
    es_p = ba_es_series[ba_es_series["year"].between(p0, p1)]["es_prod_tonnes"].mean()
    val = math.log(ba_p / ba_b) - math.log(es_p / es_b)
    in_time_placebos[pl_lbl] = {"weighted_log_Q": round(val, 4), "weighted_pct_Q": round(100.0 * (math.exp(val) - 1.0), 2)}

print(f"[1. AUX Bahia vs ES] 1984-88 base -> 1990-00 weighted Q={baes_baselines['1984_88_primary']['post_1990_00']['weighted_pct_Q']:+.1f}% (vs 1988-only base={baes_baselines['1988_single_yr']['post_1990_00']['weighted_pct_Q']:+.1f}%) | 1996-00={baes_baselines['1984_88_primary']['post_1996_00']['weighted_pct_Q']:+.1f}%", flush=True)

# ---------------------------------------------------------------------------
# 2. DESCRIPTIVE SUPPLEMENT: State-Level ASCM (1974-2000, 3 Donors, Shared Weights)
# ---------------------------------------------------------------------------
state_df = pd.read_csv(CUR_DIR / "brazil_ibge_state_panel.csv.gz")
state_df["log_yield_recomp"] = np.log(1000.0 * state_df["cacao_prod"] / state_df["cacao_area"])
donors_3 = ["Espírito Santo", "Pará", "Amazonas"]
pw_q = state_df.pivot_table(index="unit_name", columns="year", values="log_cacao_prod")
pw_a = state_df.pivot_table(index="unit_name", columns="year", values="log_cacao_area")
pw_y = state_df.pivot_table(index="unit_name", columns="year", values="log_yield_recomp")

ascm_q = causal_lib.augmented_synthetic_control(pw_q, "Bahia", 1989, donors_3, pre_window=(-15, -1), post_window=(1, 11))
shared_w = ascm_q["donor_weights_all"]
ascm_a = causal_lib.augmented_synthetic_control(pw_a, "Bahia", 1989, donors_3, pre_window=(-15, -1), post_window=(1, 11), fixed_donor_weights=shared_w)
ascm_y = causal_lib.augmented_synthetic_control(pw_y, "Bahia", 1989, donors_3, pre_window=(-15, -1), post_window=(1, 11), fixed_donor_weights=shared_w)

# Verify shared-weight accounting identity across Q = A + Y_recomp!
assert abs(ascm_q["mean_post_gap"] - (ascm_a["mean_post_gap"] + ascm_y["mean_post_gap"])) < 1e-6
ascm_summary = {
    "role": "DESCRIPTIVE_SUPPLEMENTARY_ONLY (3 donors; truncated at 2000 pre-ES onset; shared fixed donor weights)",
    "donors": donors_3,
    "shared_donor_weights": {k: round(float(v), 4) for k, v in shared_w.items()},
    "post_1990_2000_prod": {"mean_gap": round(float(ascm_q["mean_post_gap"]), 4), "pct_gap": round(float(ascm_q["pct_post_gap"]), 2), "pre_rmspe": round(float(ascm_q["pre_rmspe"]), 4), "rmspe_ratio": round(float(ascm_q["rmspe_ratio"]), 2)},
    "post_1990_2000_area": {"mean_gap": round(float(ascm_a["mean_post_gap"]), 4), "pct_gap": round(float(ascm_a["pct_post_gap"]), 2)},
    "post_1990_2000_yield_recomp": {"mean_gap": round(float(ascm_y["mean_post_gap"]), 4), "pct_gap": round(float(ascm_y["pct_post_gap"]), 2)},
}
print(f"[2. DESC State ASCM 1974-2000] Q={ascm_summary['post_1990_2000_prod']['pct_gap']:+.1f}% | A={ascm_summary['post_1990_2000_area']['pct_gap']:+.1f}% | Y={ascm_summary['post_1990_2000_yield_recomp']['pct_gap']:+.1f}% | w={ascm_summary['shared_donor_weights']}", flush=True)

# ---------------------------------------------------------------------------
# 3. EXPLORATORY ONLY: Ghana District Wet-Season Rainfall-Slope Heterogeneity
#    (Albright et al. 2026 Zenodo data; Ali et al. 2016 Plant Pathology 10.1111/ppa.12496)
# ---------------------------------------------------------------------------
gh = pd.read_csv(CUR_DIR / "ghana_albright_districts.csv")
# Local tangent-plane Euclidean distance matrix (km) across 66 Ghana districts
lat0_gh = float(gh["lat"].mean())
gh_x = (gh["lon"].values - float(gh["lon"].mean())) * 111.320 * math.cos(math.radians(lat0_gh))
gh_y = (gh["lat"].values - lat0_gh) * 110.646
gh_xy = np.column_stack([gh_x, gh_y])
D_gh = np.linalg.norm(gh_xy[:, None, :] - gh_xy[None, :, :], axis=2)

# Test geographic wet-season sensitivity heterogeneity across ALL 4 rainfall products (Holm FWER!)
# Unweighted (excludes post-outcome production_2022_23_tonnes!), both raw and controlling for lat, lon, dry-season slope
gh_products = [
    ("TAMSAT_main", "beta_wet_extreme", "beta_dry_mean"),
    ("CHIRPS", "beta_wet_chirps", "beta_dry_chirps"),
    ("PERSIANN", "beta_wet_persiann", "beta_dry_persiann"),
    ("TAMSAT_025", "beta_wet_tamsat025", "beta_dry_tamsat025"),
]

gh_results = {}
for group_lbl, group_col in [
    ("western_volta_vs_rest", "is_western_volta_megakarya"),
    ("west_ashanti_ba_vs_east_central", "is_high_megakarya_broad"),
]:
    prod_res = []
    for p_name, wet_col, dry_col in gh_products:
        sub_g = gh[[wet_col, dry_col, group_col, "lat", "lon"]].dropna().copy()
        idx_g = sub_g.index.values
        D_sub = D_gh[np.ix_(idx_g, idx_g)]
        y_g = sub_g[wet_col].values.astype(float)
        g_ind = sub_g[group_col].values.astype(float)
        X_raw = np.column_stack([np.ones(len(sub_g)), g_ind])
        X_ctrl = np.column_stack([np.ones(len(sub_g)), g_ind, sub_g["lat"].values, sub_g["lon"].values, sub_g[dry_col].values])
        b_r, se_r, p_r = conley_cs_ols(y_g, X_raw, D_sub, cutoff_km=100.0)
        b_c, se_c, p_c = conley_cs_ols(y_g, X_ctrl, D_sub, cutoff_km=100.0)
        _, se_c50, p_c50 = conley_cs_ols(y_g, X_ctrl, D_sub, cutoff_km=50.0)
        _, se_c150, p_c150 = conley_cs_ols(y_g, X_ctrl, D_sub, cutoff_km=150.0)
        prod_res.append({
            "product": p_name,
            "n_districts": int(len(sub_g)),
            "unadjusted_diff": round(float(b_r[1]), 5),
            "unadjusted_conley100_se": round(float(se_r[1]), 5),
            "unadjusted_conley100_p": round(float(p_r[1]), 5),
            "geo_dry_ctrl_diff": round(float(b_c[1]), 5),
            "geo_dry_ctrl_conley100_se": round(float(se_c[1]), 5),
            "geo_dry_ctrl_conley100_p": round(float(p_c[1]), 5),
            "geo_dry_ctrl_conley50_p": round(float(p_c50[1]), 5),
            "geo_dry_ctrl_conley150_p": round(float(p_c150[1]), 5),
        })
    # Apply Holm FWER across the 4 rainfall products (both unadjusted & controlled!)
    for p_field, holm_field in [("unadjusted_conley100_p", "unadjusted_holm_fwer_p"), ("geo_dry_ctrl_conley100_p", "geo_dry_ctrl_holm_fwer_p")]:
        order = np.argsort([r[p_field] for r in prod_res])
        m_tests = len(prod_res)
        running_max = 0.0
        for rank_k, orig_i in enumerate(order):
            adj = min(1.0, (m_tests - rank_k) * prod_res[orig_i][p_field])
            running_max = max(running_max, adj)
            prod_res[orig_i][holm_field] = round(float(running_max), 5)
    gh_results[group_lbl] = prod_res

print("[3. EXPLORATORY Ghana Wet-Season Slope Heterogeneity (Conley 100 km + 4-Product Holm FWER)]:", flush=True)
for r in gh_results["western_volta_vs_rest"]:
    print(f"  {r['product']:12s} | raw={r['unadjusted_diff']:+.4f} (P={r['unadjusted_conley100_p']:.4f}, Holm={r['unadjusted_holm_fwer_p']:.4f}) | lat/lon/dry ctrl={r['geo_dry_ctrl_diff']:+.4f} (P={r['geo_dry_ctrl_conley100_p']:.4f}, Holm={r['geo_dry_ctrl_holm_fwer_p']:.4f})", flush=True)

# ---------------------------------------------------------------------------
# 4. CONDITIONAL SCENARIO ONLY: Transboundary Biosecurity Stress Scenarios
#    Uses EXACT dynamic cumulative sum sum_{h=1..15}[1 - exp(ATT_h)] with REAL CS joint covariance!
# ---------------------------------------------------------------------------
gpanel = pd.read_csv(CUR_DIR / "global_multicrop_panel.csv.gz")
wa_recent = gpanel[(gpanel["country_fao"].isin(["Côte d'Ivoire", "Ghana"])) & (gpanel["year"].between(2020, 2024))]
wa_mean_prod_t = float(wa_recent.groupby("year")["cacao_prod"].sum().mean())
wa_civ_t = float(wa_recent[wa_recent["country_fao"] == "Côte d'Ivoire"]["cacao_prod"].mean())
wa_gha_t = float(wa_recent[wa_recent["country_fao"] == "Ghana"]["cacao_prod"].mean())
world_recent_t = float(gpanel[gpanel["year"].between(2020, 2024)].groupby("year")["cacao_prod"].sum().mean())

cov_npz = np.load(RES_DIR / "p2_cs_joint_covs.npz")
ells_p2 = cov_npz["ells"]
idx_1_15 = [int(np.where(ells_p2 == h)[0][0]) for h in range(1, 16)]

rng_sc = np.random.default_rng(20261129)
M_SCEN = 20000
REF_PRICES_USD_T = [2500.0, 3500.0, 5000.0]
DISC_RATE = 0.05
disc_factors = np.array([(1.0 + DISC_RATE) ** (-h) for h in range(1, 16)], dtype=float)

scenarios = {}
for sc_name, att_key, v_key in [
    ("Mon_Pre5Mean1k_7_PRIMARY", "mon7_att", "mon7_V"),
    ("Mon_PreMax1k_8_S1", "mon8_att", "mon8_V"),
    ("All_Invaded_18_S2", "all18_att", "all18_V"),
]:
    att_15 = cov_npz[att_key][idx_1_15].astype(float)
    V_15 = cov_npz[v_key][np.ix_(idx_1_15, idx_1_15)].astype(float)
    V_15 = 0.5 * (V_15 + V_15.T)
    eigs, vecs = linalg.eigh(V_15)
    V_15_psd = (vecs * np.maximum(eigs, 0.0)) @ vecs.T

    # Exact point cumulative 15-yr proportional loss = sum_{h=1..15}[1 - exp(ATT_h)] (in annual-crop-equivalents!)
    point_cum_yr_equiv = float(np.sum(1.0 - np.exp(att_15)))
    point_pv_yr_equiv = float(np.sum(disc_factors * (1.0 - np.exp(att_15))))

    # Exact joint Gaussian MC propagation (ZERO Jensen shortcut, ZERO cross-region covariance transplantation!)
    draws = rng_sc.multivariate_normal(att_15, V_15_psd, size=M_SCEN)
    cum_draws_yr_eq = np.sum(1.0 - np.exp(draws), axis=1)
    pv_draws_yr_eq = np.sum((1.0 - np.exp(draws)) * disc_factors[None, :], axis=1)

    cum_mt_pt = wa_mean_prod_t * point_cum_yr_equiv / 1e6
    cum_mt_lo = wa_mean_prod_t * float(np.percentile(cum_draws_yr_eq, 2.5)) / 1e6
    cum_mt_hi = wa_mean_prod_t * float(np.percentile(cum_draws_yr_eq, 97.5)) / 1e6
    spans_zero = bool(cum_mt_lo <= 0.0 <= cum_mt_hi)

    price_table = {}
    for price in REF_PRICES_USD_T:
        pv_usd_bn_pt = (wa_mean_prod_t * point_pv_yr_equiv * price) / 1e9
        pv_usd_bn_lo = (wa_mean_prod_t * float(np.percentile(pv_draws_yr_eq, 2.5)) * price) / 1e9
        pv_usd_bn_hi = (wa_mean_prod_t * float(np.percentile(pv_draws_yr_eq, 97.5)) * price) / 1e9
        # Conditional immediate-onset (t=0) probability-reduction accounting ratio (percentage points, pp):
        # delta_p_BE_pp = 100 * PV(15-yr annual biosecurity cost) / PV(Conditional t=0 15-yr Stress Loss)
        pv_annuity_15 = float(np.sum(disc_factors))
        be = {}
        be_pp = {}
        for c_yr_m in [10.0, 25.0, 50.0]:
            pv_cost_bn = (c_yr_m * pv_annuity_15) / 1000.0
            val_pp = round(100.0 * pv_cost_bn / pv_usd_bn_pt, 3) if pv_usd_bn_pt > 0 else None
            be[f"cost_{int(c_yr_m)}M_yr_breakeven_15yr_prob_pct"] = val_pp  # documented legacy alias (pp of t=0 prob)
            be_pp[f"cost_{int(c_yr_m)}M_yr_t0_prob_reduction_pp"] = val_pp
        price_table[f"price_{int(price)}_usd_t"] = {
            "pv_loss_usd_bn_point": round(pv_usd_bn_pt, 2),
            "pv_loss_usd_bn_ci95": [round(pv_usd_bn_lo, 2), round(pv_usd_bn_hi, 2)],
            "t0_probability_reduction_pp": be_pp,
            "breakeven_thresholds": be,
            "threshold_unit_note": "Percentage-point (pp) reduction in immediate-onset (t=0) invasion probability equating PV(15-yr budget) to PV(conditional t=0 stress loss); breakeven_thresholds retained as legacy alias.",
        }

    scenarios[sc_name] = {
        "annual_crop_equivalents_15yr_point": round(point_cum_yr_equiv, 3),
        "annual_crop_equivalents_15yr_ci95": [round(float(np.percentile(cum_draws_yr_eq, 2.5)), 3), round(float(np.percentile(cum_draws_yr_eq, 97.5)), 3)],
        "cum_loss_million_tonnes_point": round(cum_mt_pt, 2),
        "cum_loss_million_tonnes_ci95": [round(cum_mt_lo, 2), round(cum_mt_hi, 2)],
        "ci95_spans_zero": spans_zero,
        "valuation_and_breakeven_5pct_discount": price_table,
    }
    print(f"[4. SCENARIO {sc_name:24s}] 15-yr cum loss={cum_mt_pt:+.2f} Mt (95% CI [{cum_mt_lo:+.2f}, {cum_mt_hi:+.2f}] Mt; spans_zero={spans_zero})", flush=True)

aux_out = sanitize_json({
    "execution_timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    "elapsed_seconds": round(time.time() - t_start, 2),
    "aux_1_bahia_descriptive_and_es_comparison": {
        "role": "AUXILIARY_ONLY (1 treated vs 1 control state; 90.77% ES concentration in Linhares; ES 1987-89 drop)",
        "bahia_statewide_descriptive": ba_desc,
        "multi_baseline_did": baes_baselines,
        "in_time_placebos": in_time_placebos,
    },
    "aux_2_state_ascm_descriptive": ascm_summary,
    "aux_3_ghana_exploratory": {
        "role": "EXPLORATORY_ONLY (geographic wet-season sensitivity heterogeneity; NOT causal P. megakarya attribution; Ali et al. 2016 DOI 10.1111/ppa.12496 confirms presence in Eastern/Brong Ahafo/Central)",
        "results": gh_results,
    },
    "aux_4_conditional_biosecurity_scenarios": {
        "role": "CONDITIONAL_SCENARIO_ANALYSIS_ONLY (exact dynamic sum_{h=1..15}[1-exp(ATT_h)] with real estimated CS joint covariance; no empirical ROI claim)",
        "west_africa_2020_24_baseline": {
            "cote_divoire_mean_tonnes": round(wa_civ_t, 1),
            "ghana_mean_tonnes": round(wa_gha_t, 1),
            "combined_civ_gha_mean_tonnes": round(wa_mean_prod_t, 1),
            "share_of_world_57panel_pct": round(100.0 * wa_mean_prod_t / max(world_recent_t, 1.0), 2),
        },
        "eudr_framing_note": "EU Deforestation Regulation (applicable 2026-12-30 large operators / 2027-06-30 SMEs) is an EU market-access regulation, not a physical ban on West African land conversion.",
        "scenarios": scenarios,
    },
})

out_aux = RES_DIR / "v2_auxiliary_and_scenarios_results.json"
out_aux.write_text(json.dumps(aux_out, indent=2, allow_nan=False), encoding="utf-8")
print(f"\n[DONE] Saved auxiliary & scenario results -> {out_aux} in {time.time() - t_start:.1f}s", flush=True)
