"""V2.3 Bounded Post-Execution Amendment Runner (Preserves Frozen V2.2 Primaries & V2.2 Archive).

Executes ONLY the bounded V2.3 corrections documented in protocol/V2_3_AMENDMENT_LOG.md:
  - A2: Unified stratified Webb WCB on ALL Pillar 2 balanced windows + 5,000-perm Fisher RI on ALL
        LOTO runs (N=7 and N=8) + exact t(df) CIs saved to CSVs & JSON.
  - A3: Guatemala 2000->2001 FAOSTAT data-break verification & 4-baseline sensitivity (with vs without
        Guatemala, 5,000-perm RI & t(df) CIs).
  - A4: Strict-support Stacked 3-Way FE DDD (both treated AND control country-years require cacao,
        coffee, and banana simultaneously, 10 eligible controls) alongside relabeled available-crop
        stacked DDD, plus DDD pre-trend Wald P & Peru composition summary.
  - A5: Pillar 1 dynamic joint covariance archive (p1_dynamic_joint_covs.npz), exact pre-1989-only
        PPML gamma_trend verification, and 200-shift full min-max vs 2.5-97.5% range.
  - A1: Official CRAN R HonestDiD 0.2.8 V2.3 rerun across ALL 33 jobs (5 P1 + 28 P2, 12-core parallel,
        input-SHA256-keyed cache!) with support_post_window=(0, 15) on all 14 balanced P2 contrasts,
        explicit grid_lb/grid_ub boundary censoring detection ('grid_censored_unresolved'), R warning
        capture, None-vs-0.0 mbar_max & sign separation, full betahat/sigma payload archival, and
        exact V2.2 -> V2.3 before/after diff table.
"""
import concurrent.futures
import hashlib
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
from scipy import stats

import v2_ppml_conley_lib as ppml_lib

_spec_cl = importlib.util.spec_from_file_location("causal_lib", ROOT / "code" / "03_causal_estimators_lib.py")
causal_lib = importlib.util.module_from_spec(_spec_cl)
_spec_cl.loader.exec_module(causal_lib)

V2_DIR = ROOT / "data" / "v2"
CUR_DIR = ROOT / "data" / "curated"
RES_DIR = ROOT / "results" / "v2"
V22_DIR = RES_DIR / "v2_2_preserved"
HD_CACHE_DIR = ROOT / "scratch" / "v2_3_hd_sha_cache"
HD_CACHE_DIR.mkdir(parents=True, exist_ok=True)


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


def build_gpanel():
    g = pd.read_csv(CUR_DIR / "global_multicrop_panel.csv.gz")
    pos_qa = (g["cacao_prod"] > 0) & (g["cacao_area"] > 0)
    g["cacao_yield_recomp"] = np.where(pos_qa, 1000.0 * g["cacao_prod"] / np.where(pos_qa, g["cacao_area"], 1.0), np.nan)
    g["log_cacao_yield_recomp"] = np.where(pos_qa, np.log(np.where(pos_qa, g["cacao_yield_recomp"], 1.0)), np.nan)
    g["log_cacao_prod_matched"] = np.where(pos_qa, np.log(np.where(pos_qa, g["cacao_prod"], 1.0)), np.nan)
    g["log_cacao_area_matched"] = np.where(pos_qa, np.log(np.where(pos_qa, g["cacao_area"], 1.0)), np.nan)
    both_cb = g["log_coffee_prod"].notna() & g["log_banana_prod"].notna()
    g["ddd_strict_2crop_prod"] = np.where(both_cb, g["log_cacao_prod"] - 0.5 * (g["log_coffee_prod"] + g["log_banana_prod"]), np.nan)
    g["ddd_coffee_only_prod"] = np.where(g["log_coffee_prod"].notna(), g["log_cacao_prod"] - g["log_coffee_prod"], np.nan)
    g["ddd_banana_only_prod"] = np.where(g["log_banana_prod"].notna(), g["log_cacao_prod"] - g["log_banana_prod"], np.nan)
    return g


def summarize_cs_stratified(cs_res, w0, w1, B_wcb=4999, seed=20261129):
    """Exact window summary using STRATIFIED Webb WCB (uniformly across 1-15 AND balanced windows!)."""
    es = cs_res["event_study"]
    ells_all = list(es["event_time"].astype(int))
    idx_w = [i for i, e in enumerate(ells_all) if w0 <= e <= w1 and np.isfinite(es.iloc[i]["att"])]
    est = float(np.mean(es.iloc[idx_w]["att"].values))
    psi_w = np.mean(cs_res["Psi_es"][:, idx_w], axis=1)
    se = math.sqrt(max(float(np.sum(psi_w ** 2)), 0.0))
    n_tr = int(cs_res["n_treated_units"])
    df_t = max(n_tr - 1, 1)
    t_crit = float(stats.t.ppf(0.975, df_t))
    t_stat = est / se if se > 0 else np.nan
    p_t = float(2.0 * stats.t.sf(abs(t_stat), df_t)) if np.isfinite(t_stat) else np.nan
    is_tr = cs_res["is_treated_unit"]
    wcb_strat = causal_lib.wild_cluster_bootstrap_from_psi(est, psi_w, is_treated_unit=is_tr, B=B_wcb, seed=seed)
    wcb_pool = causal_lib.wild_cluster_bootstrap_from_psi(est, psi_w, is_treated_unit=None, B=B_wcb, seed=seed)
    return {
        "att": round(est, 6),
        "pct_change": round(100.0 * (math.exp(est) - 1.0), 3),
        "se": round(se, 6),
        "df_t": df_t,
        "ci_low": round(est - t_crit * se, 6),
        "ci_high": round(est + t_crit * se, 6),
        "pct_ci_low": round(100.0 * (math.exp(est - t_crit * se) - 1.0), 3),
        "pct_ci_high": round(100.0 * (math.exp(est + t_crit * se) - 1.0), 3),
        "p_t_df": round(p_t, 6) if np.isfinite(p_t) else None,
        "p_wcb_stratified": round(float(wcb_strat["p_wcb"]), 6),
        "p_wcb_pooled_v2_2": round(float(wcb_pool["p_wcb"]), 6),
        "n_event_times": len(idx_w),
    }


def multi_baseline_did_att_and_ri(df_sub, ycol, base_ells, post_window=(1, 15), n_perm=5000, seed=20261129):
    """Exact cohort-time ATT(1-15) using multi-year pre-baseline mean (base_ells) relative to never-treated controls.

    For each treated unit i (cohort g) and post horizon ell in [w0, w1]:
      delta_y(i, ell) = y(i, g+ell) - mean_{b in base_ells} y(i, g+b)
      delta_ctrl(g, ell) = mean_{c in C_valid} [y(c, g+ell) - mean_{b in base_ells} y(c, g+b)]
      att(i, ell) = delta_y(i, ell) - delta_ctrl(g, ell)
    Averaged equally across active units at each ell, then equally across ell in post_window (exact CS equal-horizon analog!).
    Computes leave-one-unit-out stratified jackknife SE, t(df) CI, and exact 5,000-perm Fisher RI.
    """
    piv = df_sub.pivot_table(index="country_fao", columns="year", values=ycol)
    units_all = list(piv.index)
    coh_map = df_sub.groupby("country_fao")["cohort"].first().to_dict()
    tr_units = sorted([u for u in units_all if pd.notna(coh_map[u])])
    ctrl_units = sorted([u for u in units_all if pd.isna(coh_map[u])])
    Y = piv.values
    yrs = list(piv.columns.astype(int))
    yr_to_c = {y: idx for idx, y in enumerate(yrs)}
    u_to_r = {u: idx for idx, u in enumerate(units_all)}

    def _compute_att(tr_list, ctrl_list, cohort_lookup):
        ell_vals = []
        for ell in range(post_window[0], post_window[1] + 1):
            unit_atts = []
            for u in tr_list:
                g = int(cohort_lookup[u])
                t_post = g + ell
                if t_post not in yr_to_c:
                    continue
                b_cols = [yr_to_c[g + b] for b in base_ells if (g + b) in yr_to_c]
                if not b_cols:
                    continue
                ru = u_to_r[u]
                yp = Y[ru, yr_to_c[t_post]]
                yb_vals = Y[ru, b_cols]
                if not np.isfinite(yp) or not np.all(np.isfinite(yb_vals)):
                    continue
                dy_tr = yp - float(np.mean(yb_vals))
                c_deltas = []
                for c in ctrl_list:
                    rc = u_to_r[c]
                    cp = Y[rc, yr_to_c[t_post]]
                    cb_vals = Y[rc, b_cols]
                    if np.isfinite(cp) and np.all(np.isfinite(cb_vals)):
                        c_deltas.append(cp - float(np.mean(cb_vals)))
                if not c_deltas:
                    continue
                unit_atts.append(dy_tr - float(np.mean(c_deltas)))
            if unit_atts:
                ell_vals.append(float(np.mean(unit_atts)))
        return float(np.mean(ell_vals)) if ell_vals else np.nan

    obs = _compute_att(tr_units, ctrl_units, coh_map)

    # Stratified Delete-1-Cluster Jackknife SE (matching 03_causal_estimators_lib._stratified_jackknife_cov)
    n_tr = len(tr_units)
    n_ctrl = len(ctrl_units)
    loo_tr = np.array([_compute_att([x for x in tr_units if x != u], ctrl_units, coh_map) for u in tr_units])
    loo_ct = np.array([_compute_att(tr_units, [x for x in ctrl_units if x != c], coh_map) for c in ctrl_units])
    var_tr = ((n_tr - 1.0) / max(n_tr, 1.0)) * float(np.sum((loo_tr - obs) ** 2))
    var_ct = ((n_ctrl - 1.0) / max(n_ctrl, 1.0)) * float(np.sum((loo_ct - obs) ** 2))
    se = math.sqrt(max(var_tr + var_ct, 0.0))
    df_t = max(n_tr - 1, 1)
    t_crit = float(stats.t.ppf(0.975, df_t))
    p_t = float(2.0 * stats.t.sf(abs(obs / se), df_t)) if se > 0 else np.nan

    # Exact Fisher RI permuting treated cohort labels across all N_tr + N_ctrl units
    rng = np.random.default_rng(seed)
    coh_vals = [int(coh_map[u]) for u in tr_units]
    pool_u = tr_units + ctrl_units
    n_pool = len(pool_u)
    perm_stats = []
    for _ in range(n_perm):
        idx_p = rng.choice(n_pool, size=n_tr, replace=False)
        p_tr = [pool_u[i] for i in idx_p]
        p_tr_set = set(p_tr)
        p_ct = [u for u in pool_u if u not in p_tr_set]
        p_coh = {u: coh_vals[k] for k, u in enumerate(p_tr)}
        val = _compute_att(p_tr, p_ct, p_coh)
        if np.isfinite(val):
            perm_stats.append(val)
    perm_arr = np.asarray(perm_stats, dtype=float)
    p_ri2 = float((1 + np.sum(np.abs(perm_arr) >= abs(obs))) / (1 + len(perm_arr)))
    mc_se = math.sqrt(p_ri2 * (1.0 - p_ri2) / max(len(perm_arr), 1))
    return {
        "base_ells": list(base_ells),
        "n_treated": n_tr,
        "n_control": n_ctrl,
        "att": round(obs, 6),
        "pct_change": round(100.0 * (math.exp(obs) - 1.0), 3),
        "se": round(se, 6),
        "df_t": df_t,
        "ci_low": round(obs - t_crit * se, 6),
        "ci_high": round(obs + t_crit * se, 6),
        "pct_ci_low": round(100.0 * (math.exp(obs - t_crit * se) - 1.0), 3),
        "pct_ci_high": round(100.0 * (math.exp(obs + t_crit * se) - 1.0), 3),
        "p_t_df": round(p_t, 6) if np.isfinite(p_t) else None,
        "p_ri_two_sided": round(p_ri2, 6),
        "mc_se_ri": round(mc_se, 6),
        "n_valid_perms": int(len(perm_arr)),
    }


# Top-level worker for 5,000-perm LOTO (Windows spawn-safe)
_W_GPANEL = None


def _init_loto_worker():
    global _W_GPANEL
    _W_GPANEL = build_gpanel()


def _run_loto_worker(args):
    group_lbl, drop_c, tr_list, ctrl_list, t0_map, w_bal, seed = args
    g = _W_GPANEL
    tr_s = set(tr_list)
    sub = g[g["country_fao"].isin(tr_s | set(ctrl_list))].copy()
    sub["cohort"] = sub["country_fao"].map(lambda c: float(t0_map[c]) if c in tr_s else np.nan)
    cs = causal_lib.callaway_santanna_event_study(
        sub, "country_fao", "year", "log_cacao_prod_matched", "cohort", control_group="never_treated", event_min=-10, event_max=15, n_boot=4999, seed=seed
    )
    w15 = summarize_cs_stratified(cs, 1, 15, B_wcb=4999, seed=seed)
    wb = summarize_cs_stratified(cs, w_bal[0], w_bal[1], B_wcb=4999, seed=seed)
    ri15 = causal_lib.fisher_randomization_inference(sub, "country_fao", "year", "log_cacao_prod_matched", "cohort", window=(1, 15), n_perm=5000, seed=seed)
    p2 = float(ri15["p_ri_two_sided"])
    return group_lbl, {
        "dropped_country": drop_c,
        "att_1_15": w15["att"],
        "pct_1_15": w15["pct_change"],
        "se_1_15": w15["se"],
        "df_t": w15["df_t"],
        "ci_low_1_15": w15["ci_low"],
        "ci_high_1_15": w15["ci_high"],
        "p_t_df": w15["p_t_df"],
        "p_wcb_stratified": w15["p_wcb_stratified"],
        "p_ri_2s": round(p2, 6),
        "mc_se_ri": round(math.sqrt(p2 * (1.0 - p2) / max(int(ri15["n_valid_perms"]), 1)), 6),
        "n_perm_ri": int(ri15["n_valid_perms"]),
        f"att_bal_{w_bal[0]}_{w_bal[1]}": wb["att"],
        f"p_wcb_strat_bal_{w_bal[0]}_{w_bal[1]}": wb["p_wcb_stratified"],
    }


def _run_gtm_worker(args):
    tag, b_lbl, b_ells, tr_list, ctrl_list, t0_map, seed = args
    g = _W_GPANEL
    tr_s = set(tr_list)
    sub = g[g["country_fao"].isin(tr_s | set(ctrl_list))].copy()
    sub["cohort"] = sub["country_fao"].map(lambda c: float(t0_map[c]) if c in tr_s else np.nan)
    res = multi_baseline_did_att_and_ri(sub, "log_cacao_prod_matched", b_ells, post_window=(1, 15), n_perm=5000, seed=seed)
    return tag, b_lbl, res


def main():
    t0 = time.time()
    print("=== V2.3 BOUNDED AMENDMENTS (A1-A5) EXECUTION ===", flush=True)

    # Load preserved V2.2 results cleanly
    p1 = json.loads((V22_DIR / "v2_pillar1_bahia_results.json").read_text(encoding="utf-8"))
    p2 = json.loads((V22_DIR / "v2_pillar2_global_results.json").read_text(encoding="utf-8"))
    reg = pd.read_csv(V2_DIR / "v2_registry_evidence_table.csv")
    elig = pd.read_csv(V2_DIR / "v2_global_treated_eligibility_and_support.csv")
    gpanel = build_gpanel()

    c1_set = sorted(set(reg[reg["v2_role"] == "control_no_documented_focal_agent"]["country_fao"]))
    t0_map = dict(zip(elig["country_fao"], elig["t0_primary"].astype(int)))
    set_2c = set(elig[elig["strict_2crop_complete_over_obs_window"]]["country_fao"])
    set_cof = set(elig[elig["coffee_complete_over_obs_window"]]["country_fao"])
    set_ban = set(elig[elig["banana_complete_over_obs_window"]]["country_fao"])
    mon7 = sorted(set(elig[elig["elig_Mon_Pre5Mean1k_7"]]["country_fao"]))
    mon8 = sorted(set(elig[elig["elig_Mon_PreMax1k_8"]]["country_fao"]))
    mon12 = sorted(set(elig[elig["is_moniliophthora"]]["country_fao"]))
    core15 = sorted(set(elig[elig["elig_Core_Documented_15"]]["country_fao"]))
    all18 = sorted(set(elig["country_fao"]))
    SEED = 20261129

    def make_sub(tr_list):
        ts = set(tr_list)
        s = gpanel[gpanel["country_fao"].isin(ts | set(c1_set))].copy()
        s["cohort"] = s["country_fao"].map(lambda c: float(t0_map[c]) if c in ts else np.nan)
        return s

    # -----------------------------------------------------------------------
    # A2: Unified Stratified Webb WCB + Exact t(df) CIs + 5,000-perm LOTO
    # -----------------------------------------------------------------------
    print("\n[A2] Unifying stratified Webb WCB across all Pillar 2 windows & running 5,000-perm LOTO...", flush=True)
    hd_queue = []  # (target_dict, key_out, v22_old, lbl, beta, V, ells, target_pw, support_pw, pre_pw)

    # Rebuild exact CS objects for all 14 P2 specs that have HonestDiD jobs (fast: ~2s total!)
    p2_hd_specs = [
        (p2["P2_Primary_Mon_Pre5Mean1k_7_vs_C1"]["log_cacao_prod_PRIMARY"], mon7, "log_cacao_prod_matched", "P2_Primary_log_cacao_prod_PRIMARY", (1, 12)),
        (p2["P2_Primary_Mon_Pre5Mean1k_7_vs_C1"]["log_cacao_area_matched"], mon7, "log_cacao_area_matched", "P2_Primary_log_cacao_area_matched", (1, 12)),
        (p2["P2_Primary_Mon_Pre5Mean1k_7_vs_C1"]["log_cacao_yield_recomp_matched"], mon7, "log_cacao_yield_recomp", "P2_Primary_log_cacao_yield_recomp_matched", (1, 12)),
        (p2["P2_Primary_Mon_Pre5Mean1k_7_vs_C1"]["log_cacao_yield_official_FAO"], mon7, "log_cacao_yield", "P2_Primary_log_cacao_yield_official_FAO", (1, 12)),
        (p2["P2_S1_S2_Treated_Hierarchy_vs_C1"]["Mon_PreMax1k_8"]["log_cacao_prod"], mon8, "log_cacao_prod_matched", "Mon_PreMax1k_8_log_cacao_prod", (1, 8)),
        (p2["P2_S1_S2_Treated_Hierarchy_vs_C1"]["Moniliophthora_All_12"]["log_cacao_prod"], mon12, "log_cacao_prod_matched", "Moniliophthora_All_12_log_cacao_prod", (1, 8)),
        (p2["P2_S1_S2_Treated_Hierarchy_vs_C1"]["Core_Documented_15"]["log_cacao_prod"], core15, "log_cacao_prod_matched", "Core_Documented_15_log_cacao_prod", (1, 8)),
        (p2["P2_S1_S2_Treated_Hierarchy_vs_C1"]["All_Invaded_18"]["log_cacao_prod"], all18, "log_cacao_prod_matched", "All_Invaded_18_log_cacao_prod", (1, 8)),
        (p2["P2_S4_Fixed_Availability_DDD_Suite"]["Mon_Pre5Mean1k_7"]["DDD_strict_2crop_prod"], sorted(set(mon7) & set_2c), "ddd_strict_2crop_prod", "Mon_Pre5Mean1k_7_DDD_strict_2crop_prod", (1, 12)),
        (p2["P2_S4_Fixed_Availability_DDD_Suite"]["Mon_Pre5Mean1k_7"]["DDD_coffee_only_full_prod"], sorted(set(mon7) & set_cof), "ddd_coffee_only_prod", "Mon_Pre5Mean1k_7_DDD_coffee_only_full_prod", (1, 12)),
        (p2["P2_S4_Fixed_Availability_DDD_Suite"]["Mon_Pre5Mean1k_7"]["DDD_banana_only_full_prod"], sorted(set(mon7) & set_ban), "ddd_banana_only_prod", "Mon_Pre5Mean1k_7_DDD_banana_only_full_prod", (1, 12)),
        (p2["P2_S4_Fixed_Availability_DDD_Suite"]["Mon_PreMax1k_8"]["DDD_strict_2crop_prod"], sorted(set(mon8) & set_2c), "ddd_strict_2crop_prod", "Mon_PreMax1k_8_DDD_strict_2crop_prod", (1, 8)),
        (p2["P2_S4_Fixed_Availability_DDD_Suite"]["Mon_PreMax1k_8"]["DDD_coffee_only_full_prod"], sorted(set(mon8) & set_cof), "ddd_coffee_only_prod", "Mon_PreMax1k_8_DDD_coffee_only_full_prod", (1, 8)),
        (p2["P2_S4_Fixed_Availability_DDD_Suite"]["Mon_PreMax1k_8"]["DDD_banana_only_full_prod"], sorted(set(mon8) & set_ban), "ddd_banana_only_prod", "Mon_PreMax1k_8_DDD_banana_only_full_prod", (1, 8)),
    ]

    wcb_reconcile = []
    cs_store_prim = {}
    for target_d, tr_l, ycol, lbl, w_bal in p2_hd_specs:
        sub = make_sub(tr_l)
        cs = causal_lib.callaway_santanna_event_study(
            sub, "country_fao", "year", ycol, "cohort", control_group="never_treated", event_min=-10, event_max=15, n_boot=4999, seed=SEED
        )
        if lbl in ("P2_Primary_log_cacao_prod_PRIMARY", "P2_Primary_log_cacao_area_matched", "P2_Primary_log_cacao_yield_recomp_matched"):
            cs_store_prim[lbl] = cs
        w15 = summarize_cs_stratified(cs, 1, 15, B_wcb=4999, seed=SEED)
        wb = summarize_cs_stratified(cs, w_bal[0], w_bal[1], B_wcb=4999, seed=SEED)
        b_key = f"att_bal_{w_bal[0]}_{w_bal[1]}"
        target_d["att_1_15"].update(w15)
        target_d[b_key].update(wb)
        wcb_reconcile.append({
            "spec": lbl,
            "att_1_15_wcb_strat": w15["p_wcb_stratified"],
            "att_bal_window": list(w_bal),
            "att_bal_wcb_pooled_v2_2": wb["p_wcb_pooled_v2_2"],
            "att_bal_wcb_stratified_v2_3": wb["p_wcb_stratified"],
        })
        es = cs["event_study"]
        ells = list(es["event_time"].astype(int))
        beta = es["att"].values.astype(float).copy()
        V = cs["V_es"].copy()
        # Queue BOTH full (1, 15) AND balanced (1, 12)/(1, 8) WITH EXACT FROZEN support_post_window=(0, 15)!
        hd_queue.append((target_d, "honestdid_1_15", target_d.get("honestdid_1_15"), f"{lbl}_1_15", beta, V, ells, (1, 15), (0, 15), (-8, -2)))
        hd_bkey = f"honestdid_bal_{w_bal[0]}_{w_bal[1]}"
        hd_queue.append((target_d, hd_bkey, target_d.get(hd_bkey), f"{lbl}_bal_{w_bal[0]}_{w_bal[1]}", beta, V, ells, w_bal, (0, 15), (-8, -2)))

    # Export updated p2_primary_event_study.csv with exact t(6) CIs for prod, area, yield!
    es_q = cs_store_prim["P2_Primary_log_cacao_prod_PRIMARY"]["event_study"]
    es_a = cs_store_prim["P2_Primary_log_cacao_area_matched"]["event_study"]
    es_y = cs_store_prim["P2_Primary_log_cacao_yield_recomp_matched"]["event_study"]
    es_out = es_q[["event_time", "att", "se", "ci_low", "ci_high", "n_treated_units"]].rename(
        columns={"att": "att_prod", "se": "se_prod", "ci_low": "ci_low_prod_t6", "ci_high": "ci_high_prod_t6", "n_treated_units": "K_treated"}
    ).merge(
        es_a[["event_time", "att", "se", "ci_low", "ci_high"]].rename(
            columns={"att": "att_area", "se": "se_area", "ci_low": "ci_low_area_t6", "ci_high": "ci_high_area_t6"}
        ), on="event_time"
    ).merge(
        es_y[["event_time", "att", "se", "ci_low", "ci_high"]].rename(
            columns={"att": "att_yield_recomp", "se": "se_yield_recomp", "ci_low": "ci_low_yield_t6", "ci_high": "ci_high_yield_t6"}
        ), on="event_time"
    )
    es_out.to_csv(RES_DIR / "p2_primary_event_study.csv", index=False)
    print(f"  P2-Primary ATT_bal(1-12) WCB: pooled_v2_2={wcb_reconcile[0]['att_bal_wcb_pooled_v2_2']:.4f} -> stratified_v2_3={wcb_reconcile[0]['att_bal_wcb_stratified_v2_3']:.4f}", flush=True)

    # Run all 15 LOTO jobs at full 5,000 Fisher RI permutations (reuse freshly written 5,000-perm CSVs if present!)
    l7_p = RES_DIR / "p2_primary_loto_7.csv"
    l8_p = RES_DIR / "p2_s1_mon8_loto.csv"
    if l7_p.exists() and l8_p.exists():
        _d7 = pd.read_csv(l7_p)
        _d8 = pd.read_csv(l8_p)
        if "n_perm_ri" in _d7.columns and "n_perm_ri" in _d8.columns and _d7["n_perm_ri"].min() >= 5000 and _d8["n_perm_ri"].min() >= 5000:
            loto7_rows = _d7.to_dict("records")
            loto8_rows = _d8.to_dict("records")
            print(f"  Reused existing 5,000-perm LOTO CSVs (7 + 8 rows) cleanly ({time.time()-t0:.1f}s)", flush=True)
        else:
            loto7_rows, loto8_rows = [], []
    else:
        loto7_rows, loto8_rows = [], []
    if not loto7_rows or not loto8_rows:
        loto_jobs = []
        for drop_c in mon7:
            loto_jobs.append(("mon7", drop_c, [c for c in mon7 if c != drop_c], c1_set, t0_map, (1, 12), SEED))
        for drop_c in mon8:
            loto_jobs.append(("mon8", drop_c, [c for c in mon8 if c != drop_c], c1_set, t0_map, (1, 8), SEED))
        loto7_rows, loto8_rows = [], []
        with concurrent.futures.ProcessPoolExecutor(max_workers=8, initializer=_init_loto_worker) as pool:
            for glbl, row in pool.map(_run_loto_worker, loto_jobs):
                if glbl == "mon7":
                    loto7_rows.append(row)
                else:
                    loto8_rows.append(row)
        loto7_rows.sort(key=lambda r: r["dropped_country"])
        loto8_rows.sort(key=lambda r: r["dropped_country"])
        pd.DataFrame(loto7_rows).to_csv(l7_p, index=False)
        pd.DataFrame(loto8_rows).to_csv(l8_p, index=False)
        print(f"  Completed 15 LOTO runs at full 5,000 RI permutations ({time.time()-t0:.1f}s)", flush=True)
    p2["P2_Primary_LOTO_7"] = loto7_rows
    p2["P2_S1_Mon8_LOTO"] = loto8_rows

    # -----------------------------------------------------------------------
    # A3: Guatemala 2000->2001 FAOSTAT Data-Break Sensitivity (Claude #2, 8-core parallel + disk cache!)
    # -----------------------------------------------------------------------
    print("\n[A3] Running Guatemala 2000->2001 FAOSTAT Data-Break Sensitivity (8-core parallel, 4 baselines x 5,000 RI)...", flush=True)
    gtm_ser = gpanel[(gpanel["country_fao"] == "Guatemala") & (gpanel["year"].between(1997, 2005))][
        ["year", "cacao_prod", "cacao_area", "cacao_yield_recomp"]
    ].to_dict("records")
    mon6_nogtm = [c for c in mon7 if c != "Guatemala"]
    gtm_baselines = [
        ("ref_m1_primary", [-1]),
        ("pre_3yr_m3_m1", [-3, -2, -1]),
        ("pre_5yr_m5_m1", [-5, -4, -3, -2, -1]),
        ("pre_5yr_excl_m1_m6_m2", [-6, -5, -4, -3, -2]),
    ]
    gtm_cache = HD_CACHE_DIR / "a3_guatemala_v23.json"
    if gtm_cache.exists():
        gtm_results = json.loads(gtm_cache.read_text(encoding="utf-8"))
        print("  Loaded cached A3 Guatemala 4-baseline results.", flush=True)
    else:
        gtm_jobs = []
        for b_lbl, b_ells in gtm_baselines:
            gtm_jobs.append(("with_guatemala_N7", b_lbl, b_ells, mon7, c1_set, t0_map, SEED))
            gtm_jobs.append(("excluding_guatemala_N6", b_lbl, b_ells, mon6_nogtm, c1_set, t0_map, SEED))
        gtm_results = {"guatemala_1997_2005_series": gtm_ser, "with_guatemala_N7": {}, "excluding_guatemala_N6": {}}
        with concurrent.futures.ProcessPoolExecutor(max_workers=8, initializer=_init_loto_worker) as pool:
            for tag, b_lbl, r_val in pool.map(_run_gtm_worker, gtm_jobs):
                gtm_results[tag][b_lbl] = r_val
        gtm_cache.write_text(json.dumps(sanitize_json(gtm_results), indent=2, allow_nan=False), encoding="utf-8")
    for b_lbl, _ in gtm_baselines:
        r7 = gtm_results["with_guatemala_N7"][b_lbl]
        r6 = gtm_results["excluding_guatemala_N6"][b_lbl]
        print(
            f"  {b_lbl:22s} | With GTM (N=7): {r7['att']:+.4f} ({r7['pct_change']:+5.1f}%, CI [{r7['ci_low']:+.3f},{r7['ci_high']:+.3f}], RI={r7['p_ri_two_sided']:.4f}) | Excl GTM (N=6): {r6['att']:+.4f} ({r6['pct_change']:+5.1f}%, CI [{r6['ci_low']:+.3f},{r6['ci_high']:+.3f}], RI={r6['p_ri_two_sided']:.4f})",
            flush=True,
        )
    p2["P2_Amend_Guatemala_DataBreak"] = gtm_results

    # -----------------------------------------------------------------------
    # A4: Strict-Support Stacked 3-Way FE DDD (Both Treated AND Controls!)
    # -----------------------------------------------------------------------
    print("\n[A4] Computing Strict-Both-Crops Stacked 3-Way FE DDD (10 matched controls)...", flush=True)
    for gname, tr_l in [("Mon_Pre5Mean1k_7", mon7), ("Mon_PreMax1k_8", mon8)]:
        alt_d = p2["P2_S5_Alternative_Estimators"][gname]
        # Preserve original accurately renamed as available_crop
        alt_d["Stacked_3Way_DDD_available_crop_1_15"] = alt_d["Stacked_3Way_DDD_strict2crop_1_15"]
        alt_d["Stacked_3Way_DDD_available_crop_pretrend"] = alt_d["Stacked_3Way_DDD_pretrend"]

        # Build strictly matched 3-crop panel: EVERY country-year (treated AND control) must have non-missing cacao, coffee, AND banana!
        valid_tr_2c = sorted(set(tr_l) & set_2c)
        sub_2c = gpanel[gpanel["country_fao"].isin(set(valid_tr_2c) | set(c1_set))].copy()
        sub_2c["cohort"] = sub_2c["country_fao"].map(lambda c: float(t0_map[c]) if c in set(valid_tr_2c) else np.nan)
        both_mask = sub_2c["log_cacao_prod_matched"].notna() & sub_2c["log_coffee_prod"].notna() & sub_2c["log_banana_prod"].notna()
        sub_strict = sub_2c[both_mask].copy()
        stk_frames = []
        for c_nm, col_nm in [("cacao", "log_cacao_prod_matched"), ("coffee", "log_coffee_prod"), ("banana", "log_banana_prod")]:
            tmp = sub_strict[["country_fao", "year", "cohort", col_nm]].rename(columns={col_nm: "log_prod"}).copy()
            tmp["crop"] = c_nm
            stk_frames.append(tmp)
        df_stk_strict = pd.concat(stk_frames, ignore_index=True)
        ddd_strict = causal_lib.triple_diff_stacked_iw(df_stk_strict, "country_fao", "year", "crop", "cacao", "log_prod", "cohort", event_min=-10, event_max=15)
        alt_d["Stacked_3Way_DDD_strict_both_crops_1_15"] = ddd_strict["window_summaries"]["post_1_15"]
        alt_d["Stacked_3Way_DDD_strict_both_crops_pretrend"] = ddd_strict["pre_trend_test"]
        alt_d["Stacked_3Way_DDD_strict_both_crops_support"] = {
            "n_treated_units": int(ddd_strict["n_treated_units"]),
            "n_control_units": int(ddd_strict["n_control_units"]),
            "n_obs_stacked": int(ddd_strict["n_obs"]),
        }
        sp_av = alt_d["Stacked_3Way_DDD_available_crop_1_15"]
        sp_st = alt_d["Stacked_3Way_DDD_strict_both_crops_1_15"]
        print(
            f"  {gname:18s} | Avail-crop (12 ctrl): {sp_av['att']:+.4f} ({sp_av['pct_change']:+.1f}%, P={sp_av['p_value']:.4f}, preP={alt_d['Stacked_3Way_DDD_available_crop_pretrend']['p_f']:.2e}) | Strict-both-crops ({ddd_strict['n_control_units']} ctrl): {sp_st['att']:+.4f} ({sp_st['pct_change']:+.1f}%, P={sp_st['p_value']:.4f}, preP={ddd_strict['pre_trend_test']['p_f']:.2e})",
            flush=True,
        )

    # -----------------------------------------------------------------------
    # A5: Pillar 1 Dynamic Joint Covariances Archive + Pre-Only PPML Check + 200-Shift Min/Max
    # -----------------------------------------------------------------------
    print("\n[A5] Archiving Pillar 1 dynamic joint covariances & verifying pre-1989-only PPML gamma_trend...", flush=True)
    amc = pd.read_csv(V2_DIR / "brazil_ibge_amc_closed_1974_2000.csv.gz")
    exp = pd.read_csv(V2_DIR / "bahia_pereira1996_amc_exposure.csv")
    ba_all = amc[(amc["uf_name"] == "Bahia") & (amc["amc_code"].isin(exp["amc_code"]))].copy()
    b84_88 = ba_all[ba_all["year"].between(1984, 1988)].groupby("amc_code").agg(base_prod_84_88_complete=("cacao_prod", "mean")).reset_index()
    exp = exp.merge(b84_88, on="amc_code", how="left")
    exp["in_map"] = exp["primary_zone_code"] <= 5
    exp["dist_min_100km"] = exp["dist_min_foci_km"] / 100.0
    ba = ba_all.merge(exp, on=["amc_code", "amc_name", "spatial_cluster_id"], how="left")
    ba["log_prod_pos"] = np.where((ba["cacao_prod_complete"]) & (ba["cacao_prod"] > 0), np.log(np.where(ba["cacao_prod"] > 0, ba["cacao_prod"], 1.0)), np.nan)
    ba36 = ba[(ba["in_map"]) & (ba["cacao_prod_complete"])].copy()
    ba89_pos = ba[(ba["cacao_prod_complete"]) & (ba["cacao_prod"] > 0)].copy()

    codes_36 = sorted(ba36["amc_code"].unique())
    xy_36 = exp.set_index("amc_code").loc[codes_36, ["centroid_x_km", "centroid_y_km"]].values
    D_36 = np.linalg.norm(xy_36[:, None, :] - xy_36[None, :, :], axis=2)
    codes_89 = sorted(exp["amc_code"].unique())
    xy_89 = exp.set_index("amc_code").loc[codes_89, ["centroid_x_km", "centroid_y_km"]].values
    D_89 = np.linalg.norm(xy_89[:, None, :] - xy_89[None, :, :], axis=2)

    # Pre-1989-only PPML gamma_trend verification
    ba36_pre = ba36[ba36["year"] <= 1988].copy()
    ba36_pre["x_trend"] = ba36_pre["early_share_Z0_Z3"] * (ba36_pre["year"] - 1988)
    res_pre_only = ppml_lib.fit_ppml_fe_conley(ba36_pre, "amc_code", "year", "cacao_prod", ["x_trend"], D_36, codes_36, cutoff_kms=(100.0,), nw_lag=3)
    gamma_pre_only = float(res_pre_only["beta"][0])
    gamma_joint = float(p1["P1_S4_Robustness"]["S4a_joint_pretrend_extrapolation"]["ppml_gamma_trend_per_yr"]["coef"])
    p1["P1_S4_Robustness"]["S4a_joint_pretrend_extrapolation"]["v2_3_clarification"] = {
        "model_name": "Joint Full-Panel Trend-Adjusted PPML (shared unit FEs across 1974-2000)",
        "pre_1989_only_ppml_gamma_trend": round(gamma_pre_only, 6),
        "joint_full_panel_ppml_gamma_trend": round(gamma_joint, 6),
        "diff_joint_minus_pre_only": round(gamma_joint - gamma_pre_only, 6),
        "note": "In balanced linear weighted FE-OLS, gamma_trend equals pre-1989-only OLS to machine precision; in nonlinear PPML, shared unit FEs induce a small (+0.000393) post-1988 influence.",
    }
    print(f"  P1-S4a PPML pre-only gamma={gamma_pre_only:.6f} vs joint={gamma_joint:.6f} (diff={gamma_joint - gamma_pre_only:+.6f})", flush=True)

    # Record exact 200-shift min/max alongside 2.5-97.5%
    sh_df = pd.read_csv(RES_DIR / "p1_shift200_sensitivity.csv")
    s4c = p1["P1_S4_Robustness"]["S4c_continuous_map_uncertainty_fixed36"]
    s4c["shift200_ppml_90_95_min"] = round(float(sh_df["ppml_90_95_beta"].min()), 6)
    s4c["shift200_ppml_90_95_max"] = round(float(sh_df["ppml_90_95_beta"].max()), 6)
    s4c["shift200_olsw_90_95_min"] = round(float(sh_df["olsw_90_95_beta"].min()), 6)
    s4c["shift200_olsw_90_95_max"] = round(float(sh_df["olsw_90_95_beta"].max()), 6)
    print(f"  200-shift PPML: 2.5-97.5% [{s4c['shift200_ppml_90_95_p025']:+.4f}, {s4c['shift200_ppml_90_95_p975']:+.4f}] | full min-max [{s4c['shift200_ppml_90_95_min']:+.6f}, {s4c['shift200_ppml_90_95_max']:+.6f}]", flush=True)

    # Rebuild P1 dynamic joint covariances for archival & V2.3 HonestDiD rerun
    dyn_yrs = [y for y in range(1974, 2001) if y != 1988]
    dyn_cols = [f"es_{y}" for y in dyn_yrs]
    for y, c in zip(dyn_yrs, dyn_cols):
        ba36[c] = ba36["early_share_Z0_Z3"] * (ba36["year"] == y).astype(float)
        ba89_pos[c] = ba89_pos["dist_min_100km"] * (ba89_pos["year"] == y).astype(float)

    res_p1_ppml_dyn = ppml_lib.fit_ppml_fe_conley(ba36, "amc_code", "year", "cacao_prod", dyn_cols, D_36, codes_36, cutoff_kms=(100.0,), nw_lag=3)
    res_p1_olsw_dyn = ppml_lib.fit_fe_ols_conley(ba36, "amc_code", "year", "log_prod_pos", dyn_cols, D_36, codes_36, weight_col="base_prod_84_88_complete", cutoff_kms=(100.0,), nw_lag=3)
    res_p1_89_dyn = ppml_lib.fit_fe_ols_conley(ba89_pos, "amc_code", "year", "log_prod_pos", dyn_cols, D_89, codes_89, weight_col="base_prod_84_88_complete", cutoff_kms=(100.0,), nw_lag=3)

    def _pack_dyn_with_ref(res_obj):
        ells_full = [y - 1989 for y in range(1974, 2001)]
        n_e = len(ells_full)
        b_full = np.zeros(n_e, dtype=float)
        V_full = np.zeros((n_e, n_e), dtype=float)
        keep_pos = [i for i, y in enumerate(range(1974, 2001)) if y != 1988]
        b_full[keep_pos] = res_obj["beta"]
        V_full[np.ix_(keep_pos, keep_pos)] = res_obj["cov_by_cutoff"]["conley_100km_L3"]
        return np.array(ells_full, dtype=int), b_full, V_full

    ells_p1, b36_ppml, V36_ppml = _pack_dyn_with_ref(res_p1_ppml_dyn)
    _, b36_olsw, V36_olsw = _pack_dyn_with_ref(res_p1_olsw_dyn)
    _, b89_olsw, V89_olsw = _pack_dyn_with_ref(res_p1_89_dyn)
    np.savez(
        RES_DIR / "p1_dynamic_joint_covs.npz",
        ells=ells_p1,
        inmap36_ppml_beta=b36_ppml, inmap36_ppml_V100L3=V36_ppml,
        inmap36_olsw_beta=b36_olsw, inmap36_olsw_V100L3=V36_olsw,
        all89_olsw_beta=b89_olsw, all89_olsw_V100L3=V89_olsw,
    )

    # Queue all 5 Pillar 1 HonestDiD jobs (exact frozen pre=[-10..-2] = 1979..1987, post=[0..6] or [0..11])
    p1_hd_blk = p1["P1_Dynamic_EventStudy_and_HonestDiD"]
    hd_queue.append((p1_hd_blk, "honestdid_ols_w_1990_95_ref1988", p1_hd_blk.get("honestdid_ols_w_1990_95_ref1988"), "P1_inmap36_olsw_1990_95", b36_olsw, V36_olsw, list(ells_p1), (1, 6), (0, 6), (-10, -2)))
    hd_queue.append((p1_hd_blk, "honestdid_ols_w_1990_00_ref1988", p1_hd_blk.get("honestdid_ols_w_1990_00_ref1988"), "P1_inmap36_olsw_1990_00", b36_olsw, V36_olsw, list(ells_p1), (1, 11), (0, 11), (-10, -2)))
    hd_queue.append((p1_hd_blk, "honestdid_ppml_1990_95_ref1988", p1_hd_blk.get("honestdid_ppml_1990_95_ref1988"), "P1_inmap36_ppml_1990_95_supp", b36_ppml, V36_ppml, list(ells_p1), (1, 6), (0, 6), (-10, -2)))
    p1_s5_blk = p1["P1_S5_S6_All89_Distance_and_Placebo"]
    hd_queue.append((p1_s5_blk, "all89_honestdid_olsw_90_95", p1_s5_blk.get("all89_honestdid_olsw_90_95"), "P1_all89_olsw_1990_95", b89_olsw, V89_olsw, list(ells_p1), (1, 6), (0, 6), (-10, -2)))
    hd_queue.append((p1_s5_blk, "all89_honestdid_olsw_90_00", p1_s5_blk.get("all89_honestdid_olsw_90_00"), "P1_all89_olsw_1990_00", b89_olsw, V89_olsw, list(ells_p1), (1, 11), (0, 11), (-10, -2)))

    # Save fast Python amendments immediately BEFORE starting the 33 parallel R HonestDiD jobs!
    py_summary = sanitize_json({
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "wcb_stratification_reconciliation": wcb_reconcile,
        "guatemala_databreak_sensitivity": gtm_results,
        "loto7_5000perms": loto7_rows,
        "loto8_5000perms": loto8_rows,
        "stacked_ddd_strict_vs_avail": {
            g: {
                "avail_1_15": p2["P2_S5_Alternative_Estimators"][g]["Stacked_3Way_DDD_available_crop_1_15"],
                "avail_pre": p2["P2_S5_Alternative_Estimators"][g]["Stacked_3Way_DDD_available_crop_pretrend"],
                "strict_1_15": p2["P2_S5_Alternative_Estimators"][g]["Stacked_3Way_DDD_strict_both_crops_1_15"],
                "strict_pre": p2["P2_S5_Alternative_Estimators"][g]["Stacked_3Way_DDD_strict_both_crops_pretrend"],
                "strict_support": p2["P2_S5_Alternative_Estimators"][g]["Stacked_3Way_DDD_strict_both_crops_support"],
            }
            for g in ["Mon_Pre5Mean1k_7", "Mon_PreMax1k_8"]
        },
        "p1_s4a_clarification": p1["P1_S4_Robustness"]["S4a_joint_pretrend_extrapolation"]["v2_3_clarification"],
    })
    (RES_DIR / "v2_3_python_amendments.json").write_text(json.dumps(py_summary, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[SAVED] Fast Python V2.3 amendments -> results/v2/v2_3_python_amendments.json ({time.time()-t0:.1f}s)", flush=True)

    # -----------------------------------------------------------------------
    # A1: Official CRAN R HonestDiD 0.2.8 V2.3 Rerun (ALL 33 Jobs, Input-SHA256-Keyed Cache!)
    # -----------------------------------------------------------------------
    print(f"\n[A1] Running ALL {len(hd_queue)} Official CRAN R HonestDiD 0.2.8 V2.3 jobs (12 cores, input-SHA256 cache)...", flush=True)
    MBAR_GRID = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
    MSD_GRID = (0.0, 0.005, 0.01, 0.02, 0.05)
    bridge_sha = hashlib.sha256((ROOT / "code" / "r_honestdid_bridge.R").read_bytes()).hexdigest()

    hd_payload_archive = {}
    hd_before_after_diffs = []

    def _run_hd_v23(item):
        target_d, key_out, v22_old, lbl, beta, V, ells, target_pw, supp_pw, pre_pw = item
        # Compute deterministic cache key from exact numeric inputs + support + target + bridge SHA!
        et_to_i = {int(e): i for i, e in enumerate(ells)}
        keep = list(range(pre_pw[0], -1)) + list(range(0, supp_pw[1] + 1))
        k_idx = [et_to_i[e] for e in keep]
        sig_sub = np.asarray(V, dtype=float)[np.ix_(k_idx, k_idx)]
        sig_sub = 0.5 * (sig_sub + sig_sub.T)
        key_blob = json.dumps({
            "b": np.round(np.asarray(beta, dtype=float)[k_idx], 12).tolist(),
            "s": np.round(sig_sub, 12).tolist(),
            "keep": keep,
            "tpw": list(target_pw),
            "spw": list(supp_pw),
            "bridge_sha": bridge_sha,
        }, sort_keys=True).encode("utf-8")
        c_sha = hashlib.sha256(key_blob).hexdigest()[:24]
        c_file = HD_CACHE_DIR / f"{lbl}__{c_sha}.json"

        t_j = time.time()
        if c_file.exists():
            hr_full = json.loads(c_file.read_text(encoding="utf-8"))
            tag = "CACHED"
        else:
            hr = causal_lib.honest_did_official_r(
                beta, V, ells, post_window=target_pw, support_post_window=supp_pw, pre_window=pre_pw,
                mbar_grid=MBAR_GRID, m_sd_grid=MSD_GRID, alpha=0.05, expected_version="0.2.8",
                return_payload=True,
            )
            hr.pop("session_info_text", None)
            hr_full = sanitize_json(hr)
            c_file.write_text(json.dumps(hr_full, indent=2, allow_nan=False), encoding="utf-8")
            tag = f"{time.time()-t_j:5.1f}s"

        # Strip heavy payload from main P1/P2 JSONs; keep full payload in dedicated archive!
        hr_slim = {k: v for k, v in hr_full.items() if k != "input_payload"}
        target_d[key_out] = hr_slim
        hd_payload_archive[lbl] = hr_full

        # Before/after diff against V2.2
        old_rm0 = v22_old["relative_magnitudes"][0] if (v22_old and v22_old.get("relative_magnitudes")) else None
        new_rm0 = hr_slim["relative_magnitudes"][0] if hr_slim.get("relative_magnitudes") else None
        old_post_len = len(v22_old.get("post_event_times", [])) if v22_old else None
        new_post_len = len(hr_slim.get("post_event_times", []))
        diff_row = {
            "job": lbl,
            "v2_2_num_post": old_post_len,
            "v2_3_num_post": new_post_len,
            "v2_2_rm_status": v22_old.get("rm_status") if v22_old else None,
            "v2_3_rm_status": hr_slim.get("rm_status"),
            "v2_3_rm_n_censored": hr_slim.get("rm_n_grid_censored"),
            "v2_3_mbar_max_any": hr_slim.get("mbar_max_grid_excluding_zero"),
            "v2_3_mbar_max_neg": hr_slim.get("mbar_max_grid_excluding_zero_neg"),
            "v2_3_sd_max_any": hr_slim.get("m_sd_max_grid_excluding_zero"),
            "v2_3_sd_max_neg": hr_slim.get("m_sd_max_grid_excluding_zero_neg"),
            "v2_2_rm0_ci": [old_rm0["ci_low"], old_rm0["ci_high"]] if old_rm0 else None,
            "v2_3_rm0_ci": [new_rm0["ci_low"], new_rm0["ci_high"]] if new_rm0 else None,
            "rm_warnings": hr_slim.get("rm_warnings", []),
        }
        hd_before_after_diffs.append(diff_row)
        print(
            f"  [HD {tag:6s}] {lbl:46s} | post={old_post_len}->{new_post_len} | RM={hr_slim['rm_status']} (cens={hr_slim['rm_n_grid_censored']}/7, max_neg={hr_slim['mbar_max_grid_excluding_zero_neg']}) | SD max_neg={hr_slim['m_sd_max_grid_excluding_zero_neg']}",
            flush=True,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        list(ex.map(_run_hd_v23, hd_queue))

    hd_before_after_diffs.sort(key=lambda r: r["job"])
    p1["v2_3_amended_timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    p2["v2_3_amended_timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S")

    (RES_DIR / "v2_pillar1_bahia_results.json").write_text(json.dumps(sanitize_json(p1), indent=2, allow_nan=False), encoding="utf-8")
    (RES_DIR / "v2_pillar2_global_results.json").write_text(json.dumps(sanitize_json(p2), indent=2, allow_nan=False), encoding="utf-8")
    (RES_DIR / "v2_3_honestdid_payloads_and_rerun.json").write_text(
        json.dumps(sanitize_json({
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "elapsed_seconds": round(time.time() - t0, 2),
            "n_jobs_total": len(hd_queue),
            "v2_2_to_v2_3_diffs": hd_before_after_diffs,
            "full_payloads_and_outputs": hd_payload_archive,
        }), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(f"\n[DONE V2.3 AMENDMENTS] Saved updated P1, P2, and 33-job HonestDiD payload archive in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
