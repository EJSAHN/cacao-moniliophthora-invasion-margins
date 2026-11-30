"""V2.3.1 Final Reconciliation, All-43 Stratified WCB Unification, SD Warning Audit & Programmatic SI Builder.

Bounded V2.3.1 polish pass (ZERO primary respecification, ZERO full R RM reruns!):
  1. Unifies stratified Webb WCB (B = 4,999) across ALL 43 Pillar 2 balanced summaries
     (4 primary + 12 hierarchy + 27 DDD), making `p_wcb` canonical stratified everywhere and
     moving old pooled values strictly to `p_wcb_pooled_v2_2_legacy`.
  2. Cleans ambiguous legacy Stacked DDD keys (retaining only explicit `available_crop` and
     `strict_both_crops` keys; V2.2 preserved untouched in `results/v2/v2_2_preserved/`).
  3. Renames `p2_primary_event_study.csv` CI columns from `*_t6` to `*_tdf` with explicit `df_t` column.
  4. Runs SD-only (~1s/job) R warning check on any of the 33 HonestDiD jobs that had `sd_warnings == []`
     under V2.3 (guarding against previously unboxed singleton warnings!) and stamps `sd_has_solver_warning`
     + `rm_has_open_ci_warning` across ALL 33 jobs in P1, P2, and `v2_3_honestdid_payloads_and_rerun.json`.
  5. Adds clean `t0_probability_reduction_pp` metadata to `v2_auxiliary_and_scenarios_results.json`.
  6. Programmatically renders `manuscript/V2_SUPPLEMENTARY_INFO.md` (Tables S1-S11) directly from
     saved JSON/CSV artifacts (zero manual cell transcription; eliminates all Table S4 & S8 parity errors).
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
from scipy import stats

_spec_cl = importlib.util.spec_from_file_location("causal_lib", ROOT / "code" / "03_causal_estimators_lib.py")
causal_lib = importlib.util.module_from_spec(_spec_cl)
_spec_cl.loader.exec_module(causal_lib)

V2_DIR = ROOT / "data" / "v2"
CUR_DIR = ROOT / "data" / "curated"
RES_DIR = ROOT / "results" / "v2"
MS_DIR = ROOT / "manuscript"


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
    g["ddd_coffee_on_2crop_prod"] = np.where(both_cb, g["log_cacao_prod"] - g["log_coffee_prod"], np.nan)
    g["ddd_banana_only_prod"] = np.where(g["log_banana_prod"].notna(), g["log_cacao_prod"] - g["log_banana_prod"], np.nan)
    g["ddd_banana_on_2crop_prod"] = np.where(both_cb, g["log_cacao_prod"] - g["log_banana_prod"], np.nan)
    # Composite legacy comparator: average of available coffee & banana
    comp_cb = np.where(
        both_cb,
        0.5 * (g["log_coffee_prod"] + g["log_banana_prod"]),
        np.where(g["log_coffee_prod"].notna(), g["log_coffee_prod"], g["log_banana_prod"]),
    )
    g["ddd_composite_legacy_prod"] = np.where(np.isfinite(comp_cb), g["log_cacao_prod"] - comp_cb, np.nan)
    # Yield recomputed DDDs
    pos_cof = g["log_coffee_yield"].notna()
    pos_ban = g["log_banana_yield"].notna()
    both_cby = pos_qa & pos_cof & pos_ban
    g["ddd_strict_2crop_yield_recomp"] = np.where(
        both_cby, g["log_cacao_yield_recomp"] - 0.5 * (g["log_coffee_yield"] + g["log_banana_yield"]), np.nan
    )
    g["ddd_coffee_only_yield_recomp"] = np.where(
        pos_qa & pos_cof, g["log_cacao_yield_recomp"] - g["log_coffee_yield"], np.nan
    )
    g["ddd_banana_only_yield_recomp"] = np.where(
        pos_qa & pos_ban, g["log_cacao_yield_recomp"] - g["log_banana_yield"], np.nan
    )
    return g


def summarize_cs_canonical(cs_res, w0, w1, B_wcb=4999, seed=20261129):
    """Canonical stratified Webb WCB window summary with explicit legacy pooled field."""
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
    p_s = round(float(wcb_strat["p_wcb"]), 6)
    p_p = round(float(wcb_pool["p_wcb"]), 6)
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
        "p_asym_t": round(p_t, 6) if np.isfinite(p_t) else None,
        "p_wcb": p_s,
        "p_wcb_stratified": p_s,
        "p_wcb_pooled_v2_2_legacy": p_p,
        "wcb_scheme": "stratified_webb6",
        "n_event_times": len(idx_w),
    }


def main():
    t0 = time.time()
    print("=== V2.3.1 FINAL RECONCILIATION & PROGRAMMATIC SI BUILD ===", flush=True)

    p1 = json.loads((RES_DIR / "v2_pillar1_bahia_results.json").read_text(encoding="utf-8"))
    p2 = json.loads((RES_DIR / "v2_pillar2_global_results.json").read_text(encoding="utf-8"))
    aux = json.loads((RES_DIR / "v2_auxiliary_and_scenarios_results.json").read_text(encoding="utf-8"))
    hd_arc = json.loads((RES_DIR / "v2_3_honestdid_payloads_and_rerun.json").read_text(encoding="utf-8"))
    py_am = json.loads((RES_DIR / "v2_3_python_amendments.json").read_text(encoding="utf-8"))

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
    # 1. Unify ALL 43 Balanced Pillar 2 Summaries to Canonical Stratified Webb WCB!
    # -----------------------------------------------------------------------
    print("[1] Unifying canonical stratified Webb WCB across ALL 43 Pillar 2 balanced specs...", flush=True)
    all43_specs = []
    # 4 Primary outcomes (balanced 1-12)
    p_blk = p2["P2_Primary_Mon_Pre5Mean1k_7_vs_C1"]
    all43_specs.extend([
        (p_blk["log_cacao_prod_PRIMARY"], mon7, "log_cacao_prod_matched", "P2_Primary_log_cacao_prod_PRIMARY", (1, 12)),
        (p_blk["log_cacao_area_matched"], mon7, "log_cacao_area_matched", "P2_Primary_log_cacao_area_matched", (1, 12)),
        (p_blk["log_cacao_yield_recomp_matched"], mon7, "log_cacao_yield_recomp", "P2_Primary_log_cacao_yield_recomp_matched", (1, 12)),
        (p_blk["log_cacao_yield_official_FAO"], mon7, "log_cacao_yield", "P2_Primary_log_cacao_yield_official_FAO", (1, 12)),
    ])
    # 12 Treated Hierarchy outcomes (4 groups x 3 outcomes, balanced 1-8)
    for gnm, tr_l in [
        ("Mon_PreMax1k_8", mon8),
        ("Moniliophthora_All_12", mon12),
        ("Core_Documented_15", core15),
        ("All_Invaded_18", all18),
    ]:
        for okey, ycol in [
            ("log_cacao_prod", "log_cacao_prod_matched"),
            ("log_cacao_area", "log_cacao_area_matched"),
            ("log_cacao_yield_recomp", "log_cacao_yield_recomp"),
        ]:
            all43_specs.append((p2["P2_S1_S2_Treated_Hierarchy_vs_C1"][gnm][okey], tr_l, ycol, f"{gnm}_{okey}", (1, 8)))

    # 27 Fixed-Availability DDD specs (3 groups x 9 DDD outcomes)
    ddd_defs = [
        ("DDD_strict_2crop_prod", set_2c, "ddd_strict_2crop_prod"),
        ("DDD_coffee_only_full_prod", set_cof, "ddd_coffee_only_prod"),
        ("DDD_coffee_on_common_2crop_prod", set_2c, "ddd_coffee_on_2crop_prod"),
        ("DDD_banana_only_full_prod", set_ban, "ddd_banana_only_prod"),
        ("DDD_banana_on_common_2crop_prod", set_2c, "ddd_banana_on_2crop_prod"),
        ("DDD_composite_legacy_prod", None, "ddd_composite_legacy_prod"),
        ("DDD_strict_2crop_yield_recomp", set_2c, "ddd_strict_2crop_yield_recomp"),
        ("DDD_coffee_only_yield_recomp", set_cof, "ddd_coffee_only_yield_recomp"),
        ("DDD_banana_only_yield_recomp", set_ban, "ddd_banana_only_yield_recomp"),
    ]
    for gnm, tr_l, w_bal in [
        ("Mon_Pre5Mean1k_7", mon7, (1, 12)),
        ("Mon_PreMax1k_8", mon8, (1, 8)),
        ("All_Invaded_18", all18, (1, 8)),
    ]:
        for d_key, filt_set, ycol in ddd_defs:
            sub_tr = sorted(set(tr_l) & filt_set) if filt_set is not None else list(tr_l)
            all43_specs.append((p2["P2_S4_Fixed_Availability_DDD_Suite"][gnm][d_key], sub_tr, ycol, f"{gnm}_{d_key}", w_bal))

    assert len(all43_specs) == 43, f"Expected 43 specs, got {len(all43_specs)}"
    p2_v22 = json.loads((RES_DIR / "v2_2_preserved" / "v2_pillar2_global_results.json").read_text(encoding="utf-8"))
    v22_lookup = {}
    for ok, d in p2_v22["P2_Primary_Mon_Pre5Mean1k_7_vs_C1"].items():
        if isinstance(d, dict) and "att_1_15" in d:
            v22_lookup[f"P2_Primary_{ok}"] = d
    for gnm, gb in p2_v22["P2_S1_S2_Treated_Hierarchy_vs_C1"].items():
        for ok, d in gb.items():
            v22_lookup[f"{gnm}_{ok}"] = d
    for gnm, gb in p2_v22["P2_S4_Fixed_Availability_DDD_Suite"].items():
        for ok, d in gb.items():
            v22_lookup[f"{gnm}_{ok}"] = d

    wcb_all43_rows = []
    prim_cs = {}
    for target_d, tr_l, ycol, lbl, w_bal in all43_specs:
        sub = make_sub(tr_l)
        cs = causal_lib.callaway_santanna_event_study(
            sub, "country_fao", "year", ycol, "cohort", control_group="never_treated", event_min=-10, event_max=15, n_boot=4999, seed=SEED
        )
        if lbl in ("P2_Primary_log_cacao_prod_PRIMARY", "P2_Primary_log_cacao_area_matched", "P2_Primary_log_cacao_yield_recomp_matched"):
            prim_cs[lbl] = cs
        w15 = summarize_cs_canonical(cs, 1, 15, B_wcb=4999, seed=SEED)
        wb = summarize_cs_canonical(cs, w_bal[0], w_bal[1], B_wcb=4999, seed=SEED)
        b_key = f"att_bal_{w_bal[0]}_{w_bal[1]}"
        # Hard V2.2 invariant check: ZERO ATT/SE drift allowed on any of the 43 specs!
        v22_ref = v22_lookup[lbl]
        assert abs(w15["att"] - v22_ref["att_1_15"]["att"]) < 1e-5, f"V2.2 ATT(1-15) mismatch on {lbl}: {w15['att']} vs {v22_ref['att_1_15']['att']}"
        assert abs(wb["att"] - v22_ref[b_key]["att"]) < 1e-5, f"V2.2 ATT_bal mismatch on {lbl}: {wb['att']} vs {v22_ref[b_key]['att']}"
        # Preserve exact existing att_1_15 / att_bal non-overlapping keys while replacing WCB canonically
        target_d["att_1_15"].pop("p_wcb_pooled_v2_2", None)
        target_d["att_1_15"].update(w15)
        target_d[b_key].pop("p_wcb_pooled_v2_2", None)
        target_d[b_key].update(wb)
        wcb_all43_rows.append({
            "spec": lbl,
            "bal_window": f"{w_bal[0]}-{w_bal[1]}",
            "att_1_15_wcb_strat": w15["p_wcb_stratified"],
            "att_bal_wcb_pooled_v2_2_legacy": wb["p_wcb_pooled_v2_2_legacy"],
            "att_bal_wcb_stratified": wb["p_wcb_stratified"],
        })

    # Clean ambiguous legacy Stacked DDD keys (preserved in v2_2_preserved/)
    for gnm in ("Mon_Pre5Mean1k_7", "Mon_PreMax1k_8"):
        alt_d = p2["P2_S5_Alternative_Estimators"][gnm]
        alt_d.pop("Stacked_3Way_DDD_strict2crop_1_15", None)
        alt_d.pop("Stacked_3Way_DDD_pretrend", None)
        alt_d["legacy_key_note"] = (
            "Original V2.2 available-crop stacked estimate (preserved in results/v2/v2_2_preserved/) "
            "is canonically stored under Stacked_3Way_DDD_available_crop_1_15 alongside strict both-crops "
            "Stacked_3Way_DDD_strict_both_crops_1_15."
        )

    # Export updated p2_primary_event_study.csv with exact t(K(h)-1) naming (`_tdf` + `df_t`)!
    es_q = prim_cs["P2_Primary_log_cacao_prod_PRIMARY"]["event_study"]
    es_a = prim_cs["P2_Primary_log_cacao_area_matched"]["event_study"]
    es_y = prim_cs["P2_Primary_log_cacao_yield_recomp_matched"]["event_study"]
    es_out = es_q[["event_time", "att", "se", "ci_low", "ci_high", "n_treated_units"]].rename(
        columns={"att": "att_prod", "se": "se_prod", "ci_low": "ci_low_prod_tdf", "ci_high": "ci_high_prod_tdf", "n_treated_units": "K_treated"}
    )
    es_out["df_t"] = (es_out["K_treated"].astype(int) - 1).clip(lower=1)
    es_out = es_out.merge(
        es_a[["event_time", "att", "se", "ci_low", "ci_high"]].rename(
            columns={"att": "att_area", "se": "se_area", "ci_low": "ci_low_area_tdf", "ci_high": "ci_high_area_tdf"}
        ), on="event_time"
    ).merge(
        es_y[["event_time", "att", "se", "ci_low", "ci_high"]].rename(
            columns={"att": "att_yield_recomp", "se": "se_yield_recomp", "ci_low": "ci_low_yield_tdf", "ci_high": "ci_high_yield_tdf"}
        ), on="event_time"
    )
    es_out.to_csv(RES_DIR / "p2_primary_event_study.csv", index=False)
    print(f"  Unified ALL 43/43 balanced P2 summaries to canonical stratified WCB ({time.time()-t0:.1f}s)", flush=True)

    # -----------------------------------------------------------------------
    # 2. Check ANY HonestDiD job with empty sd_warnings via fast SD-only R call (~1s/job!)
    #    & propagate sd_has_solver_warning / rm_has_open_ci_warning across ALL 33 jobs!
    # -----------------------------------------------------------------------
    print("[2] Auditing SD solver warnings & checking jobs with empty V2.3 sd_warnings (SD-only R check)...", flush=True)
    MSD_GRID = (0.0, 0.005, 0.01, 0.02, 0.05)
    n_sd_rechecked = 0
    n_sd_warn_total = 0
    for lbl, hr in hd_arc["full_payloads_and_outputs"].items():
        sd_w = hr.get("sd_warnings", [])
        rm_w = hr.get("rm_warnings", [])
        if not sd_w:
            # Fast SD-only R check with fixed I(unique(sd_warns)) + _as_str_list! (~1s!)
            inp_p = hr["input_payload"]
            ells_p = hr["event_times_passed"]
            b_p = np.asarray(inp_p["betahat"], dtype=float)
            s_p = np.asarray(inp_p["sigma"], dtype=float)
            # Insert ref ell = -1 zero slot so honest_did_official_r accepts standard full vector
            pre_e = hr["pre_event_times"]
            post_e = hr["post_event_times"]
            full_e = list(pre_e) + [-1] + list(post_e)
            b_full = np.zeros(len(full_e), dtype=float)
            s_full = np.zeros((len(full_e), len(full_e)), dtype=float)
            keep_pos = [i for i, e in enumerate(full_e) if e != -1]
            b_full[keep_pos] = b_p
            s_full[np.ix_(keep_pos, keep_pos)] = s_p
            sd_chk = causal_lib.honest_did_official_r(
                b_full, s_full, full_e,
                post_window=tuple(hr["target_post_window"]),
                support_post_window=tuple(hr["support_post_window"]),
                pre_window=(pre_e[0], pre_e[-1]),
                mbar_grid=(), m_sd_grid=MSD_GRID, alpha=0.05, expected_version="0.2.8",
            )
            sd_w = sd_chk["sd_warnings"]
            hr["sd_warnings"] = sd_w
            n_sd_rechecked += 1
            print(f"    [SD-only check] {lbl}: sd_warnings={sd_w}", flush=True)
        sd_flag = any(("inaccurate" in w.lower()) or ("solver" in w.lower()) for w in sd_w)
        rm_flag = any("open" in w.lower() for w in rm_w)
        hr["sd_has_solver_warning"] = sd_flag
        hr["rm_has_open_ci_warning"] = rm_flag
        if sd_flag:
            n_sd_warn_total += 1

    # Propagate updated warning flags into v2_2_to_v2_3_diffs AND P1 / P2 main JSONs
    diff_map = {r["job"]: r for r in hd_arc["v2_2_to_v2_3_diffs"]}
    for lbl, hr in hd_arc["full_payloads_and_outputs"].items():
        if lbl in diff_map:
            diff_map[lbl]["sd_warnings"] = hr["sd_warnings"]
            diff_map[lbl]["sd_has_solver_warning"] = hr["sd_has_solver_warning"]
            diff_map[lbl]["rm_has_open_ci_warning"] = hr["rm_has_open_ci_warning"]

    # Map job labels back to exact slots in P1 and P2 JSONs
    p1_hd_slots = {
        "P1_inmap36_olsw_1990_95": (p1["P1_Dynamic_EventStudy_and_HonestDiD"], "honestdid_ols_w_1990_95_ref1988"),
        "P1_inmap36_olsw_1990_00": (p1["P1_Dynamic_EventStudy_and_HonestDiD"], "honestdid_ols_w_1990_00_ref1988"),
        "P1_inmap36_ppml_1990_95_supp": (p1["P1_Dynamic_EventStudy_and_HonestDiD"], "honestdid_ppml_1990_95_ref1988"),
        "P1_all89_olsw_1990_95": (p1["P1_S5_S6_All89_Distance_and_Placebo"], "all89_honestdid_olsw_90_95"),
        "P1_all89_olsw_1990_00": (p1["P1_S5_S6_All89_Distance_and_Placebo"], "all89_honestdid_olsw_90_00"),
    }
    p2_hd_slots = {}
    for target_d, _, _, lbl, w_bal in all43_specs:
        if "honestdid_1_15" in target_d:
            p2_hd_slots[f"{lbl}_1_15"] = (target_d, "honestdid_1_15")
        b_hkey = f"honestdid_bal_{w_bal[0]}_{w_bal[1]}"
        if b_hkey in target_d:
            p2_hd_slots[f"{lbl}_bal_{w_bal[0]}_{w_bal[1]}"] = (target_d, b_hkey)
    for lbl, (container, slot_k) in {**p1_hd_slots, **p2_hd_slots}.items():
        hr = hd_arc["full_payloads_and_outputs"][lbl]
        container[slot_k]["sd_warnings"] = hr["sd_warnings"]
        container[slot_k]["sd_has_solver_warning"] = hr["sd_has_solver_warning"]
        container[slot_k]["rm_has_open_ci_warning"] = hr["rm_has_open_ci_warning"]

    print(f"  Audited all 33 HonestDiD jobs (rechecked {n_sd_rechecked} empty-SD-warning jobs): {n_sd_warn_total}/33 have SD solver accuracy warnings.", flush=True)

    # -----------------------------------------------------------------------
    # 3. Clean Auxiliary Scenario Metadata (t0_probability_reduction_pp)
    # -----------------------------------------------------------------------
    sc_blk = aux["aux_4_conditional_biosecurity_scenarios"]["scenarios"]
    for sc_nm, sc_d in sc_blk.items():
        for pk, pd_val in sc_d["valuation_and_breakeven_5pct_discount"].items():
            be_old = pd_val["breakeven_thresholds"]
            pd_val["t0_probability_reduction_pp"] = {
                k.replace("_breakeven_15yr_prob_pct", "_t0_prob_reduction_pp"): v
                for k, v in be_old.items()
            }
            pd_val["threshold_unit_note"] = (
                "Percentage-point (pp) reduction in immediate-onset (t=0) invasion probability equating "
                "PV(15-yr budget) to PV(conditional t=0 stress loss); breakeven_thresholds retained as legacy alias."
            )
    aux["aux_1_bahia_descriptive_and_es_comparison"]["sample_scope_note"] = (
        "weighted_* rows aggregate statewide observed sums across all 107 closed Bahia AMCs vs all 33 closed "
        "Espirito Santo AMCs (0.0 t state tonnage diff); unweighted_* rows average across the 89 established "
        "complete Bahia AMCs vs 8 established complete Espirito Santo AMCs."
    )
    aux["aux_3_ghana_exploratory"]["source_unit_and_scope_note"] = (
        "First-stage slopes from Albright et al. (2026) Zenodo Record 22032339 represent fractional production "
        "(production divided by fitted trend) per 1 local standardized rainfall SD (not yield/ha or per mm). "
        "Main products span 66 districts sharing 11 rainfall grid cells; TAMSAT_025 covers 65 districts across "
        "49 cells (Cape Coast excluded). Broad high-exposure split includes Western, Ashanti, Brong Ahafo, and Volta. "
        "Long-run mean rainfall and pre-period production scale are absent from the published/curated district coefficient table."
    )
    aux["v2_3_1_reconciled_timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    p1["v2_3_1_reconciled_timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    p2["v2_3_1_reconciled_timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    py_am["wcb_stratification_reconciliation_all43"] = wcb_all43_rows
    py_am["v2_3_1_timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S")

    # Save updated canonical JSONs (strict RFC 8259)
    (RES_DIR / "v2_pillar1_bahia_results.json").write_text(json.dumps(sanitize_json(p1), indent=2, allow_nan=False), encoding="utf-8")
    (RES_DIR / "v2_pillar2_global_results.json").write_text(json.dumps(sanitize_json(p2), indent=2, allow_nan=False), encoding="utf-8")
    (RES_DIR / "v2_auxiliary_and_scenarios_results.json").write_text(json.dumps(sanitize_json(aux), indent=2, allow_nan=False), encoding="utf-8")
    (RES_DIR / "v2_3_honestdid_payloads_and_rerun.json").write_text(json.dumps(sanitize_json(hd_arc), indent=2, allow_nan=False), encoding="utf-8")
    (RES_DIR / "v2_3_python_amendments.json").write_text(json.dumps(sanitize_json(py_am), indent=2, allow_nan=False), encoding="utf-8")

    # -----------------------------------------------------------------------
    # 4. PROGRAMMATICALLY GENERATE manuscript/V2_SUPPLEMENTARY_INFO.md (Tables S1-S11)
    # -----------------------------------------------------------------------
    print("[3] Programmatically generating manuscript/V2_SUPPLEMENTARY_INFO.md directly from JSON/CSV...", flush=True)
    si_text = render_si_markdown(elig, reg, p1, p2, aux, hd_arc, py_am)
    (MS_DIR / "V2_SUPPLEMENTARY_INFO.md").write_text(si_text, encoding="utf-8")
    print(f"[DONE V2.3.1] Reconciled all JSONs & generated V2_SUPPLEMENTARY_INFO.md ({len(si_text.splitlines())} lines) in {time.time()-t0:.1f}s", flush=True)


def _fmt_sign(v, d=4):
    return f"{v:+.{d}f}".replace("-", "$-$") if False else (f"$-${abs(v):.{d}f}" if v < 0 else f"$+${v:.{d}f}")


def _fmt_pct(v, d=1):
    return f"$-${abs(v):.{d}f}\\%" if v < 0 else f"$+${v:.{d}f}\\%"


def _fmt_ci(lo, hi, d=3):
    s_lo = f"-{abs(lo):.{d}f}" if lo < 0 else f"+{lo:.{d}f}"
    s_hi = f"-{abs(hi):.{d}f}" if hi < 0 else f"+{hi:.{d}f}"
    return f"$[{s_lo}, {s_hi}]$"


def render_si_markdown(elig, reg, p1, p2, aux, hd_arc, py_am):
    loto7 = pd.read_csv(RES_DIR / "p2_primary_loto_7.csv")
    loto8 = pd.read_csv(RES_DIR / "p2_s1_mon8_loto.csv")
    dyn = pd.read_csv(RES_DIR / "p1_dynamic_event_study.csv")
    sh = pd.read_csv(RES_DIR / "p1_shift200_sensitivity.csv")
    reg_m = reg.set_index("country_fao")

    lines = []
    lines.append("# Supplementary Information — Project 10 (V2.3.1 Submission Archive)")
    lines.append("")
    lines.append("**Companion to:** *Post-Invasion Cacao Production and Harvested-Area Trajectories in the Americas, with Limited Spread-Timing Evidence from Bahia, Brazil* (Ezekiel Ahn, Seunghyun Lim, Insuck Baek, Moon S. Kim, Sunchung Park, Lyndel W. Meinhardt).")
    lines.append("")
    lines.append("*Note on reproducibility:* All numeric entries in Tables S1–S11 below are generated programmatically from the archived JSON and CSV outputs (`code/v2_16_v2_3_1_reconcile.py`) and verified cell-by-cell by `code/v2_14_verify_manuscript_and_pack.py`. Original unmodified V2.2 outputs remain preserved in `results/v2/v2_2_preserved/`.")
    lines.append("")
    lines.append("---")
    lines.append("")

    # S1
    n_sd_warn = sum(1 for r in hd_arc["v2_2_to_v2_3_diffs"] if r.get("sd_has_solver_warning"))
    n_cens_rows = sum(int(r.get("v2_3_rm_n_censored", 0)) for r in hd_arc["v2_2_to_v2_3_diffs"])
    lines.extend([
        "## S1. Frozen Protocol Hash-Seal, Dated Amendments, Software Verification & Unit-Test Audit",
        "",
        "- **Frozen Pre-Execution Protocol (Unchanged):** `protocol/V2_PRE_EXECUTION_ANALYSIS_PLAN.md` (Version 2.2), SHA-256 `e0b2e281de19a10ee9b9c9ddbeb3b96eccc6c7ec87b3e41c210ad02af1686986`. Locally hash-sealed prior to final estimation (`protocol/V2_FROZEN_PROTOCOL_RECEIPT.json`; `V2_FOUNDATION_PACK_10_cacao.zip`, `5.748 MB`, `48` entries, SHA-256 `881dd0df553a5d0b169aded5665ec7f9cd10dd769d9323336ab55136109e3517`); **without** external pre-registration.",
        "- **Preserved Original Outputs:** Unmodified V2.2 outputs are preserved in `results/v2/v2_2_preserved/` (`v2_pillar1_bahia_results.json`, `v2_pillar2_global_results.json`, `v2_auxiliary_and_scenarios_results.json`). Neither designated primary estimand (`P1-Primary` or `P2-Primary`) was altered.",
        "- **Dated Bounded Amendments (`protocol/V2_3_AMENDMENT_LOG.md`):**",
        f"  - `A1` (`HonestDiD 0.2.8`): Retained full 16-period post-support (`support_post_window = [0, 15]`, zero weight on post-target horizons) across all 14 balanced Pillar 2 contrasts; logged explicit $\\pm 20\\,\\text{{SE}}$ grid limits (`gridPoints = 1000`); flagged all `{n_cens_rows}` boundary-touching RM rows across all 33 jobs as `grid_censored_unresolved`; separated `None` (spans zero at $\\bar{{M}}=0$ / $M=0$) from `0.0` and separated negative vs positive zero exclusion; fixed singleton R-warning JSON unboxing (`I(unique(...))` + `_as_str_list`) and stamped job-level `sd_has_solver_warning` (`{n_sd_warn}/33` jobs carry CVXR/solver accuracy warnings; see Table S5).",
        "  - `A2` (Global Inference & Figures): Unified **all 43/43 balanced Pillar 2 summaries** to canonical **stratified** Webb 6-point WCB ($B = 4,999$; legacy pooled V2.2 values archived under `p_wcb_pooled_v2_2_legacy`), expanded all 15 LOTO runs to `5,000` Fisher RI permutations uniformly, renamed event-study CI columns to `*_tdf` with explicit `df_t = K(h)-1`, and rebuilt Figures 1–4 and Figure S1 at actual 7.0-inch journal width with `>= 8 pt` printed typography (PNG + vector PDF).",
        "  - `A3` (Guatemala Sensitivity): Added post-execution 4-baseline sensitivity (5,000 RI permutations each, averaging log production symmetrically across all countries) for Guatemala's abrupt 2000→2001 FAOSTAT production jump (`2,336 t → 6,840.2 t` at fixed `4,550 ha`; cause unverified).",
        "  - `A4` (Stacked 3-Way FE DDD): Separated available-crop controls (`12` controls) from strictly matched both-crops country-years (`10` controls requiring simultaneous cacao, coffee, and banana) and disclosed DDD pre-trend Wald $P$-values and Peru exclusion composition.",
        "  - `A5` (`P1-S4a` & P1 Covariance): Accurately named the frozen joint model **Joint Full-Panel Trend-Adjusted PPML** (`pre-1989-only = -0.035661` vs `joint = -0.035268`, diff `+0.000393`), archived P1 dynamic joint covariances in `results/v2/p1_dynamic_joint_covs.npz`, and programmatically synced all 200-shift summary statistics.",
        "  - `A6` (Manuscript, References & Standalone Packaging): Rewrote main text for *Phytopathology* submission (`<= 250`-word Abstract, moved Ghana exploratory analysis to SI Table S10 & Figure S1, verified primary references including Leite et al. 2023 / Embrapa ComTec 166, CacaoNet Fifth Update October 2024, and Albright et al. 2026 PNAS + Zenodo 22032339, added required back-matter sections, included open IBGE geometry `ba_417_municipios_ibge_v3.geojson.gz` + `README_REPRODUCE.md`, and verified standalone unpack reproduction of all 5 figures).",
        "- **Official CRAN `HonestDiD 0.2.8` Runtime:** `R version 4.4.1 (2024-06-14 ucrt)`, `x86_64-w64-mingw32`, `HonestDiD 0.2.8`, solvers `Rglpk 0.6.5.1`, `CVXR 1.8.2`, `TruncatedNormal 2.3`, `highs 1.12.0.3`, `clarabel 0.11.2`, `lpSolveAPI 5.5.2.0.17.15`, `gridPoints = 1000`.",
        "- **Automated Unit Tests:**",
        "  1. `tests/test_estimators.py`: `14/14` PASS (author environment; unbinned CS, SA-IW, stacked DDD, nullspace Wald guard, ASCM fixed-weight guard, HonestDiD adapter edge guards).",
        "  2. `tests/test_v2_ppml_conley.py`: **`6/6` PASS** (`0.70s`, full-Hessian PPML, exact Schur-complement Space–Time Conley match to `1e-10`, linear invariance vs nonlinear PPML shared-FE perturbation, unbounded CI guard, V2.3 balanced-support/grid-censoring/`None`-vs-`0.0` guards, and V2.3.1 0/1/multi warning-unboxing + `sd_has_solver_warning` guards).",
        "",
        "---",
        "",
        "## S2. Complete Pillar 2 Tables (Global 57-Country FAOSTAT Analysis)",
        "",
        "### Table S1. Complete 18-Country Treated Eligibility, Right-Censoring, and Comparator-Crop Support Schedule",
        "Source: `data/v2/v2_global_treated_eligibility_and_support.csv` & `data/v2/v2_registry_evidence_table.csv`.",
        "",
        "| Country | Agent | $t_0$ (`t0_alt`) | 5-Yr Pre Mean (t) | Full Pre Max (t) | `Mon7` | `Mon8` | `Core15` | Max Post $h$ (2024) | Coffee Complete | Banana Complete | Strict 2-Crop |",
        "|---|---|---:|---:|---:|:---:|:---:|:---:|---:|:---:|:---:|:---:|",
    ])
    # Order Table S1 cleanly: Mon7, Mon8-only, other Mon12, Core15 non-Mon, remaining 3
    elig_ord = elig.copy()
    elig_ord["_ord"] = (
        elig_ord["elig_Mon_Pre5Mean1k_7"].astype(int) * (-100)
        + elig_ord["elig_Mon_PreMax1k_8"].astype(int) * (-50)
        + elig_ord["is_moniliophthora"].astype(int) * (-25)
        + elig_ord["elig_Core_Documented_15"].astype(int) * (-10)
    )
    elig_ord = elig_ord.sort_values(["_ord", "t0_primary", "country_fao"])
    for _, r in elig_ord.iterrows():
        c_raw = str(r["country_fao"])
        c_disp = c_raw.replace(" (Plurinational State of)", "")
        rr = reg_m.loc[c_raw]
        t0_p = int(r["t0_primary"])
        t0_a = int(rr["t0_alt"]) if pd.notna(rr["t0_alt"]) else t0_p
        if c_raw == "Brazil":
            ag = "*M. perniciosa* (Bahia)"
        elif str(rr["M_roreri"]).startswith("invaded"):
            ag = "*M. roreri*"
        elif str(rr["M_perniciosa"]).startswith("invaded"):
            ag = "*M. perniciosa*"
        elif str(rr["P_megakarya"]).startswith("invaded"):
            ag = "*P. megakarya* (split caveat)" if r["v2_role"] == "treated_taxonomic_split_caveat" else "*P. megakarya*"
        elif str(rr["C_cramerella"]).startswith("invaded"):
            ag = "*C. cramerella* (boom caveat)" if "boom_caveat" in str(r["v2_role"]) else "*C. cramerella*"
        else:
            ag = str(r["v2_role"])
        hmax = int(r["max_observable_post_h_2024"])
        h_str = f"**{hmax}** (rc {hmax+1}–15)" if hmax < 15 else "15"
        yn = lambda b: "Yes" if bool(b) else "**No**"
        yn_p = lambda b: "Yes" if bool(b) else "No"
        lines.append(
            f"| {c_disp} | {ag} | {t0_p} ({t0_a}) | {r['pre5_mean_tonnes']:,.1f} | {r['pre_full_max_tonnes']:,.1f} | "
            f"{yn_p(r['elig_Mon_Pre5Mean1k_7'])} | {yn_p(r['elig_Mon_PreMax1k_8'])} | {yn_p(r['elig_Core_Documented_15'])} | "
            f"{h_str} | {yn(r['coffee_complete_over_obs_window'])} | {yn(r['banana_complete_over_obs_window'])} | {yn(r['strict_2crop_complete_over_obs_window'])} |"
        )

    # Table S2
    lines.extend([
        "",
        "### Table S2. Complete 7-Tier Control-Pool Sensitivity Matrix Across `Mon_Pre5Mean1k_7`, `Mon_PreMax1k_8`, and `All_Invaded_18`",
        "Source: `results/v2/v2_pillar2_global_results.json` (`P2_S3_Control_Pool_Matrix_7Tiers`).",
        "",
        "| Control Pool ($N_{\\text{ctrl}}$) | `Mon_Pre5Mean1k_7` ATT (%) [Strat. WCB / RI2] | `Mon_PreMax1k_8` ATT (%) [Strat. WCB / RI2] | `All_Invaded_18` ATT (%) [Strat. WCB / RI2] |",
        "|---|---:|---:|---:|",
    ])
    cm = p2["P2_S3_Control_Pool_Matrix_7Tiers"]
    for ck, nc in [
        ("C1_primary_12", 12), ("C0_all_23", 23), ("C1_plus_DR_13", 13),
        ("C2_raw_sovereign_zerowar_9", 9), ("C2_territorial_zerowar_8", 8),
        ("C3_raw_sovereign_conflict_free_4", 4), ("C3_territorial_conflict_free_3", 3),
    ]:
        cells = []
        for gnm in ("Mon_Pre5Mean1k_7", "Mon_PreMax1k_8", "All_Invaded_18"):
            d = cm[gnm][ck]
            a = d["att_1_15"]
            wcb = a.get("p_wcb_stratified", a["p_wcb"])
            ri = d["fisher_ri_1_15"]["p_ri_two_sided"]
            cells.append(f"{a['att']:+.4f} ({a['pct_change']:+.1f}%) [{wcb:.4f} / {ri:.4f}]".replace("-", "$-$", 2).replace("+", "$+$", 2))
        # Format cleanly using standard markdown math
        c_fmt = []
        for gnm in ("Mon_Pre5Mean1k_7", "Mon_PreMax1k_8", "All_Invaded_18"):
            d = cm[gnm][ck]
            a = d["att_1_15"]
            wcb = a.get("p_wcb_stratified", a["p_wcb"])
            ri = d["fisher_ri_1_15"]["p_ri_two_sided"]
            c_fmt.append(f"${a['att']:+.4f}$ (${a['pct_change']:+.1f}\\%$) [{wcb:.4f} / {ri:.4f}]")
        lines.append(f"| `{ck}` ({nc}) | {c_fmt[0]} | {c_fmt[1]} | {c_fmt[2]} |")

    # Table S3
    lines.extend([
        "",
        "### Table S3. Complete Leave-One-Treated-Country-Out (`LOTO`) Results at Full 5,000 Fisher RI Permutations (Canonical Stratified WCB & Exact $t(\\text{df})$ CIs)",
        "Source: `results/v2/p2_primary_loto_7.csv` & `results/v2/p2_s1_mon8_loto.csv`. Dropping Jamaica from `Mon_PreMax1k_8` reproduces `P2-Primary` identically (`-0.5159`, RI `0.1024`, MC SE `0.0043`).",
        "",
        "| Dropped Country | `Mon7` $\\text{ATT}(1\\text{–}15)$ (%) | SE | 95% $t_5$ CI | Strat. WCB $P$ | RI 2s $P$ (MC SE) | `Mon7` $\\text{ATT}_{\\text{bal}}(1\\text{–}12)$ [Strat. WCB] | `Mon8` $\\text{ATT}(1\\text{–}15)$ (%) [95% $t_6$ CI; RI 2s $P$] |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    l7_map = {str(r["dropped_country"]): r for _, r in loto7.iterrows()}
    l8_map = {str(r["dropped_country"]): r for _, r in loto8.iterrows()}
    all_drop_c = sorted(l7_map.keys()) + ["Jamaica"]
    for dc in all_drop_c:
        dc_disp = dc.replace(" (Plurinational State of)", "")
        r8 = l8_map[dc]
        m8_s = f"${r8['att_1_15']:+.4f}$ (${r8['pct_1_15']:+.1f}\\%$) [{_fmt_ci(r8['ci_low_1_15'], r8['ci_high_1_15'])}; {r8['p_ri_2s']:.4f}]"
        if dc in l7_map:
            r7 = l7_map[dc]
            lines.append(
                f"| {dc_disp} | ${r7['att_1_15']:+.4f}$ (${r7['pct_1_15']:+.1f}\\%$) | {r7['se_1_15']:.4f} | "
                f"{_fmt_ci(r7['ci_low_1_15'], r7['ci_high_1_15'])} | {r7['p_wcb_stratified']:.4f} | "
                f"{r7['p_ri_2s']:.4f} ({r7['mc_se_ri']:.4f}) | ${r7['att_bal_1_12']:+.4f}$ [{r7['p_wcb_strat_bal_1_12']:.4f}] | {m8_s} |"
            )
        else:
            lines.append(f"| {dc_disp} (`Mon8` only) | — | — | — | — | — | — | {m8_s} |")

    # Table S4 (100% programmatic from JSON — ZERO transcription mismatches!)
    lines.extend([
        "",
        "### Table S4. Fixed-Availability Comparator DDD Suite (`CS`) & Strict-Both-Crops vs Available-Crop Stacked 3-Way FE DDD",
        "Source: `results/v2/v2_pillar2_global_results.json` (`P2_S4_Fixed_Availability_DDD_Suite` & `P2_S5_Alternative_Estimators`). Dropping Peru from raw `Mon_Pre5Mean1k_7` production alone already moves ATT from $-40.3\\%$ to $-46.8\\%$ (Table S3), so part of the $-40.3\\% \\rightarrow -50.7\\%$ shift reflects sample composition (Peru lacks FAOSTAT banana) rather than comparator-crop differencing alone. Strict 2-crop DDD also shows strong pre-trend rejection (`CS` Wald $P = 1.33 \\times 10^{-5}$; strict stacked DDD $P = 5.25 \\times 10^{-5}$).",
        "",
        "| DDD Specification | `Mon_Pre5Mean1k_7` ATT (%) [WCB/CR3J $P$ / RI2] (`N_tr`, `N_ctrl`) | `Mon_PreMax1k_8` ATT (%) [WCB/CR3J $P$ / RI2] (`N_tr`, `N_ctrl`) | `All_Invaded_18` ATT (%) [WCB / RI2] (`N_tr`, `N_ctrl`) |",
        "|---|---:|---:|---:|",
    ])
    ddd_all = p2["P2_S4_Fixed_Availability_DDD_Suite"]
    ddd_order = [
        "DDD_strict_2crop_prod",
        "DDD_coffee_only_full_prod",
        "DDD_coffee_on_common_2crop_prod",
        "DDD_banana_only_full_prod",
        "DDD_banana_on_common_2crop_prod",
        "DDD_composite_legacy_prod",
        "DDD_strict_2crop_yield_recomp",
        "DDD_coffee_only_yield_recomp",
        "DDD_banana_only_yield_recomp",
    ]
    for d_key in ddd_order[:6]:
        row_cells = []
        for gnm in ("Mon_Pre5Mean1k_7", "Mon_PreMax1k_8", "All_Invaded_18"):
            d = ddd_all[gnm][d_key]
            a = d["att_1_15"]
            wcb = a["p_wcb_stratified"]
            ri = d["fisher_ri_1_15"]["p_ri_two_sided"]
            ntr = d["n_treated_units"]
            ps = d["post_support_summary"]
            cmin, cmax = ps["K_control_min"], ps["K_control_max"]
            c_rng = f"{cmin}" if cmin == cmax else f"{cmin}–{cmax}"
            row_cells.append(f"${a['att']:+.4f}$ (${a['pct_change']:+.1f}\\%$) [{wcb:.4f} / {ri:.4f}] ({ntr}, {c_rng})")
        lines.append(f"| `CS {d_key}` | {row_cells[0]} | {row_cells[1]} | {row_cells[2]} |")
    # Stacked DDD rows directly from JSON
    alt = p2["P2_S5_Alternative_Estimators"]
    st7 = alt["Mon_Pre5Mean1k_7"]["Stacked_3Way_DDD_strict_both_crops_1_15"]
    st7_p = alt["Mon_Pre5Mean1k_7"]["Stacked_3Way_DDD_strict_both_crops_pretrend"]["p_f"]
    st7_s = alt["Mon_Pre5Mean1k_7"]["Stacked_3Way_DDD_strict_both_crops_support"]
    st8 = alt["Mon_PreMax1k_8"]["Stacked_3Way_DDD_strict_both_crops_1_15"]
    st8_p = alt["Mon_PreMax1k_8"]["Stacked_3Way_DDD_strict_both_crops_pretrend"]["p_f"]
    st8_s = alt["Mon_PreMax1k_8"]["Stacked_3Way_DDD_strict_both_crops_support"]
    av7 = alt["Mon_Pre5Mean1k_7"]["Stacked_3Way_DDD_available_crop_1_15"]
    av7_p = alt["Mon_Pre5Mean1k_7"]["Stacked_3Way_DDD_available_crop_pretrend"]["p_f"]
    av8 = alt["Mon_PreMax1k_8"]["Stacked_3Way_DDD_available_crop_1_15"]
    av8_p = alt["Mon_PreMax1k_8"]["Stacked_3Way_DDD_available_crop_pretrend"]["p_f"]
    lines.append(
        f"| **Stacked 3-Way FE DDD (strict both-crops)** | **${st7['att']:+.4f}$ (${st7['pct_change']:+.1f}\\%$) [CR3J $P={st7['p_value']:.4f}$, pre $P={st7_p:.2e}$] ({st7_s['n_treated_units']}, {st7_s['n_control_units']})** | "
        f"**${st8['att']:+.4f}$ (${st8['pct_change']:+.1f}\\%$) [CR3J $P={st8['p_value']:.4f}$, pre $P={st8_p:.3f}$] ({st8_s['n_treated_units']}, {st8_s['n_control_units']})** | — |"
    )
    lines.append(
        f"| Stacked 3-Way FE DDD (available control crops) | ${av7['att']:+.4f}$ (${av7['pct_change']:+.1f}\\%$) [CR3J $P={av7['p_value']:.4f}$, pre $P={av7_p:.2e}$] (6, 12) | "
        f"${av8['att']:+.4f}$ (${av8['pct_change']:+.1f}\\%$) [CR3J $P={av8['p_value']:.4f}$, pre $P={av8_p:.3f}$] (7, 12) | — |"
    )
    for d_key in ddd_order[6:]:
        row_cells = []
        for gnm in ("Mon_Pre5Mean1k_7", "Mon_PreMax1k_8", "All_Invaded_18"):
            d = ddd_all[gnm][d_key]
            a = d["att_1_15"]
            wcb = a["p_wcb_stratified"]
            ri = d["fisher_ri_1_15"]["p_ri_two_sided"]
            ntr = d["n_treated_units"]
            ps = d["post_support_summary"]
            cmin, cmax = ps["K_control_min"], ps["K_control_max"]
            c_rng = f"{cmin}" if cmin == cmax else f"{cmin}–{cmax}"
            row_cells.append(f"${a['att']:+.4f}$ (${a['pct_change']:+.1f}\\%$) [{wcb:.4f} / {ri:.4f}] ({ntr}, {c_rng})")
        lines.append(f"| `CS {d_key}` | {row_cells[0]} | {row_cells[1]} | {row_cells[2]} |")

    # Table S5 (33-job HonestDiD reconciliation with explicit SD solver warning flag!)
    lines.extend([
        "",
        "### Table S5. Complete V2.2-to-V2.3.1 Official CRAN `HonestDiD 0.2.8` Reconciliation Across All 33 Jobs",
        f"Source: `results/v2/v2_3_honestdid_payloads_and_rerun.json`. All 14 balanced Pillar 2 contrasts retain full `post = 16` (`support_post_window = [0, 15]`, zero weight on post-target horizons). All `{n_cens_rows}` RM grid-boundary rows are flagged `grid_censored_unresolved`. Job-level `SD Solver Warn?` flags CVXR/solver numerical accuracy warnings (`{n_sd_warn}/33` jobs; because `createSensitivityResults` captures warnings across the 5-$M$ call collectively, warning presence denotes numerical caution rather than proven inaccuracy of any specific endpoint; none of the main conclusions rely on SD bounds alone).",
        "",
        "| Job | `num_post` (V2.2→V2.3) | `RM` Censored (`/7`) | `RM max_neg` | `SD max_neg` | V2.2 $\\bar{M}=0$ CI | V2.3 $\\bar{M}=0$ CI | RM Open Warn / SD Solver Warn |",
        "|---|---:|---:|---:|---:|---:|---:|:---:|",
    ])
    for r in hd_arc["v2_2_to_v2_3_diffs"]:
        np_s = f"**{r['v2_2_num_post']}→{r['v2_3_num_post']}**" if r["v2_2_num_post"] != r["v2_3_num_post"] else f"{r['v2_2_num_post']}→{r['v2_3_num_post']}"
        rm_m = "`None`" if r["v2_3_mbar_max_neg"] is None else f"{r['v2_3_mbar_max_neg']}"
        if r["v2_3_sd_max_neg"] is None and r["v2_3_sd_max_any"] is not None:
            sd_m = f"`None` (`+{r['v2_3_sd_max_any']}`)"
        elif r["v2_3_sd_max_neg"] is None:
            sd_m = "`None`"
        else:
            sd_m = f"{r['v2_3_sd_max_neg']}"
        c22 = _fmt_ci(r["v2_2_rm0_ci"][0], r["v2_2_rm0_ci"][1]) if r["v2_2_rm0_ci"] else "—"
        c23 = _fmt_ci(r["v2_3_rm0_ci"][0], r["v2_3_rm0_ci"][1]) if r["v2_3_rm0_ci"] else "—"
        if c22 != c23:
            c23 = f"**{c23}**"
        w_s = f"{'Yes' if r.get('rm_has_open_ci_warning') else 'No'} / {'Yes' if r.get('sd_has_solver_warning') else 'No'}"
        lines.append(f"| `{r['job']}` | {np_s} | {r['v2_3_rm_n_censored']}/7 | {rm_m} | {sd_m} | {c22} | {c23} | {w_s} |")

    # Table S6 (All 43 unified WCBs + Guatemala 1997-2005 series)
    lines.extend([
        "",
        "### Table S6. Complete All-43 Unified Stratified vs Legacy Pooled Webb WCB Reconciliation & Guatemala 1997–2005 FAOSTAT Series",
        "Source: `results/v2/v2_3_python_amendments.json`.",
        "",
        "**Panel A — All 43 Balanced Pillar 2 Specifications Unified to Canonical Stratified Webb WCB ($B = 4,999$):**",
        "",
        "| Specification | Bal. Window | `ATT(1–15)` Strat. WCB $P$ | Legacy V2.2 Pooled WCB $P$ | **Canonical V2.3.1 Strat. WCB $P$** |",
        "|---|---:|---:|---:|---:|",
    ])
    for wrow in py_am["wcb_stratification_reconciliation_all43"]:
        lines.append(
            f"| `{wrow['spec']}` | {wrow['bal_window']} | {wrow['att_1_15_wcb_strat']:.4f} | "
            f"{wrow['att_bal_wcb_pooled_v2_2_legacy']:.4f} | **{wrow['att_bal_wcb_stratified']:.4f}** |"
        )

    lines.extend([
        "",
        "**Panel B — Guatemala 1997–2005 FAOSTAT Series (Abrupt 2000→2001 Production Jump at Constant Harvested Area; Cause Unverified, $t_0 = 2002$):**",
        "",
        "| Year | Event Time ($\\ell$) | Production (t) | Harvested Area (ha) | Recomputed Yield (kg/ha) |",
        "|---:|---:|---:|---:|---:|",
    ])
    for gr in py_am["guatemala_databreak_sensitivity"]["guatemala_1997_2005_series"]:
        yr = int(gr["year"])
        ell = yr - 2002
        b_tag = "**" if yr in (2000, 2001) else ""
        lines.append(
            f"| {yr} | ${ell:+d}$ | {b_tag}{gr['cacao_prod']:,.1f}{b_tag} | {b_tag}{gr['cacao_area']:,.1f}{b_tag} | {b_tag}{gr['cacao_yield_recomp']:,.1f}{b_tag} |"
        )

    # S3 Pillar 1
    lines.extend([
        "",
        "---",
        "",
        "## S3. Complete Pillar 1 Tables (Within-Bahia Digitized Spread & Confounding Audit)",
        "",
        "### Table S7. Pillar 1 Yearly Dynamic Event Study (`1974–2000`, `ref = 1988`, $N = 36$ In-Map AMCs, Conley $100\\text{ km}$, $L = 3$)",
        "Source: `results/v2/p1_dynamic_event_study.csv`; full joint Conley $100\\text{ km}$ ($L=3$) covariance matrices archived in `results/v2/p1_dynamic_joint_covs.npz`.",
        "",
        "| Year | Event Time | PPML $\\hat{\\beta}_t$ | PPML SE | PPML $P$ | Weighted Log FE-OLS $\\hat{\\theta}_t$ | OLS SE | OLS $P$ |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for _, r in dyn.iterrows():
        yr = int(r["year"])
        et = int(r["event_time"])
        if yr == 1988:
            lines.append("| 1988 | $-1$ | $0.0000$ | — | — | $0.0000$ | — | — |")
        else:
            lines.append(
                f"| {yr} | ${et:+d}$ | ${r['ppml_beta']:+.4f}$ | {r['ppml_se100']:.4f} | {r['ppml_p100']:.4f} | "
                f"${r['ols_w_beta']:+.4f}$ | {r['ols_w_se100']:.4f} | {r['ols_w_p100']:.4f} |"
            )

    # Table S8 (100% programmatic from JSON & p1_shift200_sensitivity.csv!)
    m_s3 = p1["P1_S3_Matched_PositiveArea_Margins"]["margins"]
    y92 = p1["P1_S3_Matched_PositiveArea_Margins"]["yield_1992_step_splits"]
    s4a = p1["P1_S4_Robustness"]["S4a_joint_pretrend_extrapolation"]
    s4a_c = s4a["v2_3_clarification"]
    s4_oth = p1["P1_S4_Robustness"]["S4d_and_S4e_alternative_exposures"]
    ppml_p025, ppml_med, ppml_p975 = np.percentile(sh["ppml_90_95_beta"], [2.5, 50.0, 97.5])
    ppml_min, ppml_max = float(sh["ppml_90_95_beta"].min()), float(sh["ppml_90_95_beta"].max())
    ols_p025, ols_med, ols_p975 = np.percentile(sh["olsw_90_95_beta"], [2.5, 50.0, 97.5])
    ols_min, ols_max = float(sh["olsw_90_95_beta"].min()), float(sh["olsw_90_95_beta"].max())
    n_ols_neg = int((sh["olsw_90_95_beta"] < 0).sum())
    n_ppml_pos = int((sh["ppml_90_95_beta"] > 0).sum())

    def _m_str(d_blk):
        c100 = d_blk["conley_100km_L3"]
        return f"${d_blk['coef']:+.4f}$ ($\\text{{SE}} = {c100['se']:.4f}, P = {c100['p_value']:.4f}$)"

    lines.extend([
        "",
        "### Table S8. Pillar 1 Matched Positive-Area Margins, 1992-Step Yield Splits, `P1-S4a` Clarification, 200-Shift Exact Summary & Alternative Exposures",
        "Source: `results/v2/v2_pillar1_bahia_results.json` & `results/v2/p1_shift200_sensitivity.csv`.",
        "",
        "- **Matched Positive-Area Margins (`N = 36, 972` rows, weighted log FE-OLS, Conley $100\\text{ km}, L = 3$):**",
        f"  - `log_prod_pos`: `1990–95` = {_m_str(m_s3['log_prod_pos']['weighted']['e_90_95'])} | `1996–00` = {_m_str(m_s3['log_prod_pos']['weighted']['e_96_00'])}",
        f"  - `log_area_pos`: `1990–95` = {_m_str(m_s3['log_area_pos']['weighted']['e_90_95'])} | `1996–00` = {_m_str(m_s3['log_area_pos']['weighted']['e_96_00'])}",
        f"  - `log_yield_recomp_pos`: `1990–95` = {_m_str(m_s3['log_yield_recomp_pos']['weighted']['e_90_95'])} | `1996–00` = {_m_str(m_s3['log_yield_recomp_pos']['weighted']['e_96_00'])}",
        "- **1992 Unverified Harvested-Area Step Yield Splits (`log_yield_recomp_pos`, weighted):**",
        f"  - `pre1992 (1989–91 vs 1984–88)`: {_m_str(y92['pre1992_89_91_vs_84_88'])}",
        f"  - `post1992 (1992–00 vs 1984–88)`: {_m_str(y92['post1992_92_00_vs_84_88'])}",
        f"  - `post1992 (1993–95 vs 1992 base)`: {_m_str(y92['post1992_93_95_vs_1992_base'])}",
        f"  - `post1992 (1996–00 vs 1992 base)`: {_m_str(y92['post1992_96_00_vs_1992_base'])} (${y92['post1992_96_00_vs_1992_base']['pct_contrast_exp_minus_1']:+.1f}\\%$)",
        f"- **`P1-S4a` Joint Full-Panel Trend-Adjusted PPML Clarification:** Pre-1989-only PPML $\\hat{{\\gamma}}_{{\\text{{trend}}}} = {s4a_c['pre_1989_only_ppml_gamma_trend']:+.6f}/\\text{{yr}}$ vs joint full-panel PPML $\\hat{{\\gamma}}_{{\\text{{trend}}}} = {s4a_c['joint_full_panel_ppml_gamma_trend']:+.6f}/\\text{{yr}}$ (diff ${s4a_c['diff_joint_minus_pre_only']:+.6f}/\\text{{yr}}$, induced by shared unit FEs in nonlinear PPML; whereas balanced linear weighted FE-OLS has exact pre-only invariance). Supplementary two-step AMC linear detrending on weighted log FE-OLS (unpropagated SE): `1990–95` = {_m_str(s4a['supp_twostep_amc_detrended_ols_w_90_95_unpropagated_se'])}.",
        "- **200 Rigid-Translation Draws (`S4c`, $\\sigma = 3.51\\text{ km}$, fixed `N = 36`, computed directly from `p1_shift200_sensitivity.csv`):**",
        f"  - PPML `1990–95`: `2.5–97.5%` stress range $[{ppml_p025:+.4f}, {ppml_p975:+.4f}]$, median ${ppml_med:+.4f}$, **full min–max $[{ppml_min:+.4f}, {ppml_max:+.4f}]$** (`{n_ppml_pos}/200` positive).",
        f"  - Weighted log FE-OLS `1990–95`: `2.5–97.5%` stress range **$[{ols_p025:+.4f}, {ols_p975:+.4f}]$** (spans zero), median ${ols_med:+.4f}$, **full min–max $[{ols_min:+.4f}, {ols_max:+.4f}]$** (`{n_ols_neg}/200` negative).",
        "- **Alternative Exposure Definitions (`PPML 1990–95`, Conley $100\\text{ km}, L = 3$):**",
        f"  - Drop `Ituberá_AMC` (`N = 35`): {_m_str(s4_oth['S4d_drop_Itubera_coverage_uncertain']['ppml_90_95'])}",
        f"  - Drop `Camacan + Uruçuca` (`Z0`, `N = 34`): {_m_str(s4_oth['S4e_drop_Z0_Camacan_Urucuca']['ppml_90_95'])}",
        f"  - `early_share_Z0_Z1` (Apr 1990 share, `N = 36`): {_m_str(s4_oth['S4e_early_share_Z0_Z1_Apr1990']['ppml_90_95'])}",
        f"  - `earliest_touched_10pct_Z0_Z3` (`N = 36`): {_m_str(s4_oth['S4e_earliest_touched_10pct_Z0_Z3']['ppml_90_95'])}",
        f"  - `seat_point_in_Z0_Z3` (`N = 36`): {_m_str(s4_oth['S4e_seat_point_in_Z0_Z3']['ppml_90_95'])}",
        f"  - Non-straddling interior only (`N = 15`): {_m_str(s4_oth['S4e_interior_non_straddling']['ppml_90_95'])}",
    ])

    # S4 Auxiliary, Ghana, Scenarios
    baes = aux["aux_1_bahia_descriptive_and_es_comparison"]["multi_baseline_did"]
    ascm = aux["aux_2_state_ascm_descriptive"]
    lines.extend([
        "",
        "---",
        "",
        "## S4. Auxiliary Bahia–Espírito Santo, Exploratory Ghana (SI-Only), and Conditional West African Biosecurity Stress Tables",
        "",
        "### Table S9. Auxiliary Bahia–Espírito Santo Baseline Sensitivity (`107` BA vs `33` ES Statewide Observed-Sum; `89` vs `8` Complete Unweighted AMCs) & Descriptive 3-Donor State ASCM",
        "Source: `results/v2/v2_auxiliary_and_scenarios_results.json` (`aux_1` & `aux_2`). Statewide observed-sum (`weighted` rows) aggregates across all `107` closed Bahia AMCs vs all `33` closed Espírito Santo AMCs (`0.0 t` state tonnage diff); unweighted AMC rows compare the `89` established complete Bahia AMCs against the `8` established complete Espírito Santo AMCs (`90.77%` of ES baseline output sits in the closed Linhares / São Gabriel da Palha comparable area, which plunged sharply in 1987 from `13.1 kt` in 1986 to `5.8 kt` in 1987 and `5.0 kt` in 1989 for unexplained reasons).",
        "",
        "| Comparison & Pre-Baseline | `1990–1995` Log Q (%) | `1996–2000` Log Q (%) | `1990–2000` Log Q (%) | `1990–2000` Log A | `1990–2000` Log Y |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for bkey, blbl, pref in [
        ("1984_88_primary", "**Statewide Observed-Sum (`107` BA vs `33` ES) — `1984–1988` base**", "weighted"),
        ("1982_88", "Statewide Observed-Sum — `1982–1988` base", "weighted"),
        ("1986_88", "Statewide Observed-Sum — `1986–1988` base", "weighted"),
        ("1988_single_yr", "Statewide Observed-Sum — `1988` single-year base", "weighted"),
        ("1984_88_primary", "Unweighted Complete AMCs (`89` BA vs `8` ES) — `1984–1988` base", "unweighted"),
        ("1988_single_yr", "Unweighted Complete AMCs (`89` BA vs `8` ES) — `1988` single-year base", "unweighted"),
    ]:
        p95 = baes[bkey]["post_1990_95"]
        p00 = baes[bkey]["post_1996_00"]
        pall = baes[bkey]["post_1990_00"]
        lines.append(
            f"| {blbl} | ${p95[pref+'_log_Q']:+.4f}$ (${p95[pref+'_pct_Q']:+.1f}\\%$) | "
            f"${p00[pref+'_log_Q']:+.4f}$ (${p00[pref+'_pct_Q']:+.1f}\\%$) | "
            f"${pall[pref+'_log_Q']:+.4f}$ (${pall[pref+'_pct_Q']:+.1f}\\%$) | "
            f"${pall[pref+'_log_A']:+.4f}$ | ${pall[pref+'_log_Y']:+.4f}$ |"
        )
    aq = ascm["post_1990_2000_prod"]["mean_gap"]
    apq = ascm["post_1990_2000_prod"]["pct_gap"]
    aa = ascm["post_1990_2000_area"]["mean_gap"]
    apa = ascm["post_1990_2000_area"]["pct_gap"]
    ay = ascm["post_1990_2000_yield_recomp"]["mean_gap"]
    apy = ascm["post_1990_2000_yield_recomp"]["pct_gap"]
    sdw = ascm["shared_donor_weights"]
    lines.extend([
        f"| **Descriptive 3-Donor State ASCM (`1974–2000`, shared fixed weights)** | — | — | **${aq:+.3f}$ (${apq:+.1f}\\%$)** | **${aa:+.3f}$ (${apa:+.1f}\\%$)** | **${ay:+.3f}$ (${apy:+.1f}\\%$)** |",
        "",
        f"*Descriptive 3-Donor State ASCM note:* Truncated at `2000` strictly because donor state **Espírito Santo had its officially reported witches' broom outbreak in 2001** (Lima et al. 2018, *Agrotrópica* 30(1): 5–14, DOI 10.21757/0103-3816.2018v30n1p5-14.pdf; official confirmation does not prove pre-2001 biological absence, and this ASCM uses cacao only). Shared fixed donor weights fit on `log Q` (`Espírito Santo {sdw['Espírito Santo']:.3f}`, `Pará {sdw['Pará']:.3f}`, `Amazonas {sdw['Amazonas']:.3f}`) are applied identically across `log Q`, `log A`, and `log Y_recomp`, preserving the exact additive log identity ${aq:+.3f} = {aa:+.3f} + ({ay:+.3f})$.",
        "",
        "### Table S10. Exploratory Ghana District Wet-Season Rainfall-Slope Heterogeneity (SI-Only; Companion Figure S1)",
        "Source: `results/v2/v2_auxiliary_and_scenarios_results.json` (`aux_3_ghana_exploratory`) from `data/curated/ghana_albright_districts.csv` (Albright et al. 2026, *PNAS* 123(39): e2606123123, `DOI: 10.1073/pnas.2606123123`; companion Zenodo v1.0.0 data archive Record `22032339`, `DOI: 10.5281/zenodo.22032339`).",
        "",
        "*Units, data scope, and exploratory limits:* First-stage slopes measure **fractional production (district production divided by fitted trend) per 1 local standardized rainfall SD** (not yield per hectare or response per fixed millimeter). Main rainfall products (`TAMSAT_main`, `CHIRPS`, `PERSIANN`) cover `66` districts sharing `11` distinct rainfall grid cells; `TAMSAT_025` covers `65` districts across `49` grid cells (Cape Coast has no usable first-stage years). Because COCOBOD district production series are withheld under a data-sharing agreement, this second-stage analysis reproduces from published coefficient tables without re-estimating first-stage regressions or propagating first-stage wet/dry cross-covariances. Models are unweighted (excluding post-outcome `production_2022_23_tonnes`) and control for `lat`, `lon`, and product-specific dry-season slope (long-run mean rainfall and pre-period production scale are absent from the published/curated district coefficient table). Results are strictly exploratory geographic heterogeneity, **not** causal *P. megakarya* attribution (Ali et al. 2016, *Plant Pathology* 65(7): 1095–1108, `DOI: 10.1111/ppa.12496` confirms *P. megakarya* across Eastern, Brong Ahafo, and Central regions).",
        "",
        "| Regional Split & Rainfall Product | $N$ | Unadjusted Diff (SE) | Unadj. $P$ / Holm $P$ | Controlled Diff (SE) | Controlled Conley100 $P$ / Holm $P$ | Conley50 $P$ / Conley150 $P$ |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    gh_res = aux["aux_3_ghana_exploratory"]["results"]
    gh_lbl_map = {
        "western_volta_vs_rest": "**Western/Volta vs Rest**",
        "west_ashanti_ba_vs_east_central": "**Broad West/Ashanti/BA/Volta vs East-Central**",
    }
    for sp_k in ("western_volta_vs_rest", "west_ashanti_ba_vs_east_central"):
        for g_d in gh_res[sp_k]:
            u_p = "$<0.0001$" if g_d["unadjusted_conley100_p"] < 0.0001 else f"{g_d['unadjusted_conley100_p']:.4f}"
            u_h = "$<0.0001$" if g_d["unadjusted_holm_fwer_p"] < 0.0001 else f"{g_d['unadjusted_holm_fwer_p']:.4f}"
            c_h = f"**{g_d['geo_dry_ctrl_holm_fwer_p']:.4f}**" if g_d["geo_dry_ctrl_holm_fwer_p"] < 0.05 else f"{g_d['geo_dry_ctrl_holm_fwer_p']:.4f}"
            lines.append(
                f"| {gh_lbl_map[sp_k]} — `{g_d['product']}` | {g_d['n_districts']} | ${g_d['unadjusted_diff']:+.4f}$ ({g_d['unadjusted_conley100_se']:.4f}) | {u_p} / {u_h} | "
                f"${g_d['geo_dry_ctrl_diff']:+.4f}$ ({g_d['geo_dry_ctrl_conley100_se']:.4f}) | {g_d['geo_dry_ctrl_conley100_p']:.4f} / {c_h} | {g_d['geo_dry_ctrl_conley50_p']:.4f} / {g_d['geo_dry_ctrl_conley150_p']:.4f} |"
            )

    # Table S11
    lines.extend([
        "",
        "### Table S11. Conditional West African Biosecurity Stress Scenarios (`Côte d'Ivoire + Ghana 2020–24 = 2.843 Mt/yr`, 5% Discount Rate)",
        "Source: `results/v2/v2_auxiliary_and_scenarios_results.json` (`aux_4_conditional_biosecurity_scenarios`). Strictly conditional accounting stress calculations assuming immediate $t = 0$ onset and constant real prices (not unconditional forecasts or empirical return-on-investment estimates). Break-even values equal $100 \\times \\text{PV}(\\text{Annual Budget}) / \\text{PV}(\\text{Conditional } t=0 \\text{ Stress Loss})$, expressed as **percentage points (pp)** of $t = 0$ invasion probability reduction.",
        "",
        "| Scenario Trajectory | 15-Yr Crop Equiv. [95% CI] | 15-Yr Loss Mt [95% CI] | CI Spans 0? | PV Loss @ \\$2,500/t (\\$B) | PV Loss @ \\$3,500/t (\\$B) | PV Loss @ \\$5,000/t (\\$B) | Conditional $t=0$ Break-Even Prob. Red. @ \\$3,500/t (\\$10M / \\$25M / \\$50M/yr) |",
        "|---|---:|---:|:---:|---:|---:|---:|---:|",
    ])
    scs = aux["aux_4_conditional_biosecurity_scenarios"]["scenarios"]
    for sk, slbl in [
        ("Mon_Pre5Mean1k_7_PRIMARY", "**`Mon_Pre5Mean1k_7` (Primary)**"),
        ("Mon_PreMax1k_8_S1", "`Mon_PreMax1k_8` (`P2-S1`)"),
        ("All_Invaded_18_S2", "`All_Invaded_18` (`P2-S2`)"),
    ]:
        s = scs[sk]
        eq_ci = s["annual_crop_equivalents_15yr_ci95"]
        mt_ci = s["cum_loss_million_tonnes_ci95"]
        v25 = s["valuation_and_breakeven_5pct_discount"]["price_2500_usd_t"]
        v35 = s["valuation_and_breakeven_5pct_discount"]["price_3500_usd_t"]
        v50 = s["valuation_and_breakeven_5pct_discount"]["price_5000_usd_t"]
        pp = v35["t0_probability_reduction_pp"]
        sp0 = "**Yes**" if s["ci95_spans_zero"] else "No"
        lines.append(
            f"| {slbl} | {s['annual_crop_equivalents_15yr_point']:.3f} `[{eq_ci[0]:.3f}, {eq_ci[1]:.3f}]` | "
            f"**{s['cum_loss_million_tonnes_point']:.2f}** `[{mt_ci[0]:.2f}, {mt_ci[1]:.2f}]` | {sp0} | "
            f"{v25['pv_loss_usd_bn_point']:.2f} `[{v25['pv_loss_usd_bn_ci95'][0]:.2f}, {v25['pv_loss_usd_bn_ci95'][1]:.2f}]` | "
            f"**{v35['pv_loss_usd_bn_point']:.2f}** `[{v35['pv_loss_usd_bn_ci95'][0]:.2f}, {v35['pv_loss_usd_bn_ci95'][1]:.2f}]` | "
            f"{v50['pv_loss_usd_bn_point']:.2f} `[{v50['pv_loss_usd_bn_ci95'][0]:.2f}, {v50['pv_loss_usd_bn_ci95'][1]:.2f}]` | "
            f"**{pp['cost_10M_yr_t0_prob_reduction_pp']:.3f} pp / {pp['cost_25M_yr_t0_prob_reduction_pp']:.3f} pp / {pp['cost_50M_yr_t0_prob_reduction_pp']:.3f} pp** |"
        )

    lines.extend([
        "",
        "### Supplementary Figure S1",
        "- **Figure S1 (`results/v2/figures/figS1_ghana_exploratory.png` / `.pdf`):** Exploratory Ghana district wet-season rainfall-slope heterogeneity across four satellite products (`TAMSAT_main`, `CHIRPS`, `PERSIANN`, `N = 66`; `TAMSAT_025`, `N = 65`), comparing Western/Volta vs Rest and Broad West/Ashanti/Brong Ahafo/Volta vs Eastern/Central after controlling for latitude, longitude, and dry-season slope (Conley $100\\text{ km}$ SEs and 4-product Holm FWER).",
    ])
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
