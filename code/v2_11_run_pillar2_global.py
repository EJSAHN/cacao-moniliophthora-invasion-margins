"""Frozen V2 Execution Script 2: Pillar 2 — Global Multi-Country FAOSTAT Analysis.

Executes EVERY pre-committed Pillar 2 specification in V2_PRE_EXECUTION_ANALYSIS_PLAN.md (V2.2):
  - P2-Primary: Mon_Pre5Mean1k_7 (N=7) vs C1 (N=12), raw log_cacao_prod + matched accounting
    margins (log_cacao_area, log_cacao_yield_recomp = log(1000*Q/A), official FAO log_cacao_yield),
    Callaway-Sant'Anna ATT(1-15) + balanced ATT_bal(1-12), Fisher RI (5,000 perms, seed=20261129),
    Webb 6-pt WCB (B=4,999), LOTO (all 7 countries), exact K_treated(ell) & K_control(ell) logs,
    rank/nullspace-guarded pre-trend Wald test, and official CRAN HonestDiD 0.2.8 (C-LF & FLCI).
  - P2-S1: Mon_PreMax1k_8 (N=8, adds Jamaica) vs C1 + ATT_bal(1-8), RI 5,000, WCB 4,999, LOTO (8), HonestDiD.
  - P2-S2: Treated hierarchy (Moniliophthora_All N=12, Core_Documented N=15, All_Invaded N=18) vs C1.
  - P2-S3: Complete 7-tier control matrix (C0=23, C1=12, C1+DR=13, C2_raw=9, C2_terr=8, C3_terr=3, C3_raw=4).
  - P2-S4: Fixed-availability comparator DDD (DDD_strict_2crop, DDD_coffee_only [full & common-2crop],
    DDD_banana_only [full & common-2crop], DDD_composite), explicitly logging actual contributing
    control counts per cohort x event-time x crop.
  - P2-S5: Alternative estimators (unbinned Sun-Abraham IW, Stacked 3-Way FE DDD — both internally
    bin_tails=False), official FAO yield, and regional-establishment timing (t0_regional_estab_year / t0_alt).
  - Parallelized across CPU cores (ProcessPoolExecutor for independent CS+WCB+RI specs; ThreadPoolExecutor
    for independent R HonestDiD 0.2.8 subprocesses) with identical deterministic per-spec seed=20261129.
"""
import concurrent.futures
import importlib.util
import json
import math
import pickle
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


def summarize_cs_window(cs_res, w0, w1, B_wcb=4999, seed=20261129):
    es = cs_res["event_study"]
    ells_all = list(es["event_time"].astype(int))
    idx_w = [i for i, e in enumerate(ells_all) if w0 <= e <= w1 and np.isfinite(es.iloc[i]["att"])]
    if not idx_w:
        return {"att": None, "se": None, "p_asym_t": None, "p_wcb": None}
    est = float(np.mean(es.iloc[idx_w]["att"].values))
    psi_w = np.mean(cs_res["Psi_es"][:, idx_w], axis=1)
    se = math.sqrt(max(float(np.sum(psi_w ** 2)), 0.0))
    n_tr = int(cs_res["n_treated_units"])
    df_t = max(n_tr - 1, 1)
    t_crit = float(stats.t.ppf(0.975, df_t))
    t_stat = est / se if se > 0 else np.nan
    p_asym = float(2.0 * stats.t.sf(abs(t_stat), df_t)) if np.isfinite(t_stat) else np.nan
    wcb = causal_lib.wild_cluster_bootstrap_from_psi(
        est, psi_w, is_treated_unit=cs_res.get("is_treated_unit"), B=B_wcb, seed=seed
    )
    return {
        "att": round(est, 6),
        "pct_change": round(100.0 * (math.exp(est) - 1.0), 3),
        "se": round(se, 6),
        "ci_low": round(est - t_crit * se, 6),
        "ci_high": round(est + t_crit * se, 6),
        "pct_ci_low": round(100.0 * (math.exp(est - t_crit * se) - 1.0), 3),
        "pct_ci_high": round(100.0 * (math.exp(est + t_crit * se) - 1.0), 3),
        "p_asym_t": round(p_asym, 6) if np.isfinite(p_asym) else None,
        "p_wcb": round(float(wcb["p_wcb"]), 6),
        "n_event_times": len(idx_w),
    }


def extract_support_schedule(cs_res, label):
    att_gt = cs_res["att_gt"]
    rows = []
    if len(att_gt) == 0:
        return rows
    for ell, grp in att_gt.groupby("event_time"):
        rows.append({
            "spec": label,
            "event_time": int(ell),
            "n_cohorts": int(grp["cohort"].nunique()),
            "n_treated_units": int(grp["n_treated"].sum()),
            "n_control_min": int(grp["n_control"].min()),
            "n_control_max": int(grp["n_control"].max()),
            "n_control_median": round(float(grp["n_control"].median()), 1),
        })
    return rows


# Top-level worker state for Windows ProcessPoolExecutor (read-only panel loaded once per worker)
_WORKER_GPANEL = None


def _init_worker():
    global _WORKER_GPANEL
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
    g["ddd_coffee_on_2crop_prod"] = np.where(both_cb, g["log_cacao_prod"] - g["log_coffee_prod"], np.nan)
    g["ddd_banana_on_2crop_prod"] = np.where(both_cb, g["log_cacao_prod"] - g["log_banana_prod"], np.nan)
    g["ddd_composite_prod"] = g["ddd_prod_cb"]
    if "log_coffee_yield" in g.columns and "log_banana_yield" in g.columns:
        both_cby = g["log_coffee_yield"].notna() & g["log_banana_yield"].notna()
        g["ddd_strict_2crop_yield_recomp"] = np.where(both_cby & pos_qa, g["log_cacao_yield_recomp"] - 0.5 * (g["log_coffee_yield"] + g["log_banana_yield"]), np.nan)
        g["ddd_coffee_only_yield_recomp"] = np.where(g["log_coffee_yield"].notna() & pos_qa, g["log_cacao_yield_recomp"] - g["log_coffee_yield"], np.nan)
        g["ddd_banana_only_yield_recomp"] = np.where(g["log_banana_yield"].notna() & pos_qa, g["log_cacao_yield_recomp"] - g["log_banana_yield"], np.nan)
    _WORKER_GPANEL = g


def _run_cs_worker(job):
    """Independent deterministic worker for CS + Webb WCB (4,999) + Fisher RI (5,000)."""
    job_id, tr_list, ctrl_list, t0_lookup, ycol, label, w_main, w_bal, n_perm_ri, run_hd, need_support, need_es_cov, seed = job
    g = _WORKER_GPANEL
    tr_set = set(tr_list)
    ctrl_set = set(ctrl_list)
    df_sub = g[g["country_fao"].isin(tr_set | ctrl_set)].copy()
    df_sub["cohort"] = df_sub["country_fao"].map(lambda c: float(t0_lookup[c]) if c in tr_set else np.nan)

    cs = causal_lib.callaway_santanna_event_study(
        df_sub, "country_fao", "year", ycol, "cohort", control_group="never_treated", event_min=-10, event_max=15, n_boot=4999, seed=seed
    )
    w_1_15 = summarize_cs_window(cs, w_main[0], w_main[1], B_wcb=4999, seed=seed)
    if w_main == (1, 15) and "post_1_15" in cs["window_summaries"]:
        w_1_15["p_wcb_stratified"] = round(float(cs["window_summaries"]["post_1_15"]["p_wcb"]), 6)

    ri = causal_lib.fisher_randomization_inference(
        df_sub, "country_fao", "year", ycol, "cohort", window=w_main, n_perm=n_perm_ri, seed=seed
    )
    p_ri2 = float(ri["p_ri_two_sided"])
    mc_se = math.sqrt(p_ri2 * (1.0 - p_ri2) / max(int(ri["n_valid_perms"]), 1))

    res_out = {
        "label": label,
        "outcome": ycol,
        "n_treated_units": int(cs["n_treated_units"]),
        "n_control_units_pool": int(cs["n_control_units"]),
        "att_1_15": w_1_15,
        "fisher_ri_1_15": {
            "obs_stat": round(float(ri["obs_stat"]), 6),
            "p_ri_two_sided": round(p_ri2, 6),
            "p_ri_one_sided_neg": round(float(ri["p_ri_one_sided_neg"]), 6),
            "mc_se_two_sided": round(mc_se, 6),
            "n_valid_perms": int(ri["n_valid_perms"]),
        },
        "pre_trend_wald_m10_m2": cs["pre_trend_test"],
    }

    att_gt = cs["att_gt"]
    if len(att_gt) > 0:
        ag_post = att_gt[att_gt["event_time"].between(w_main[0], w_main[1])]
        if len(ag_post) > 0:
            res_out["post_support_summary"] = {
                "K_treated_min": int(ag_post.groupby("event_time")["n_treated"].sum().min()),
                "K_treated_max": int(ag_post.groupby("event_time")["n_treated"].sum().max()),
                "K_control_min": int(ag_post["n_control"].min()),
                "K_control_max": int(ag_post["n_control"].max()),
            }

    if w_bal is not None:
        wb = summarize_cs_window(cs, w_bal[0], w_bal[1], B_wcb=4999, seed=seed)
        ri_b = causal_lib.fisher_randomization_inference(
            df_sub, "country_fao", "year", ycol, "cohort", window=w_bal, n_perm=n_perm_ri, seed=seed
        )
        pb = float(ri_b["p_ri_two_sided"])
        res_out[f"att_bal_{w_bal[0]}_{w_bal[1]}"] = wb
        res_out[f"fisher_ri_bal_{w_bal[0]}_{w_bal[1]}"] = {
            "p_ri_two_sided": round(pb, 6),
            "p_ri_one_sided_neg": round(float(ri_b["p_ri_one_sided_neg"]), 6),
            "mc_se_two_sided": round(math.sqrt(pb * (1.0 - pb) / max(int(ri_b["n_valid_perms"]), 1)), 6),
        }

    hd_payload = None
    if run_hd:
        es = cs["event_study"]
        hd_payload = (list(es["event_time"].astype(int)), es["att"].values.astype(float).copy(), cs["V_es"].copy(), w_main, w_bal)

    supp = extract_support_schedule(cs, need_support) if need_support else None
    es_cov = None
    if need_es_cov:
        es_cov = (cs["event_study"].copy(), cs["V_es"].copy())

    return job_id, res_out, hd_payload, supp, es_cov


def main():
    t_start = time.time()
    print("=== PILLAR 2: GLOBAL MULTI-COUNTRY FAOSTAT ANALYSIS (FROZEN V2.2 — PARALLEL EXECUTION) ===", flush=True)

    reg = pd.read_csv(V2_DIR / "v2_registry_evidence_table.csv")
    elig = pd.read_csv(V2_DIR / "v2_global_treated_eligibility_and_support.csv")
    _init_worker()
    gpanel = _WORKER_GPANEL

    # Verify exact rowwise accounting identity log(Q) = log(A) + log(Y_recomp) - log(1000) to 1e-12!
    max_acct_err = float(np.nanmax(np.abs(gpanel["log_cacao_prod_matched"] - (gpanel["log_cacao_area_matched"] + gpanel["log_cacao_yield_recomp"] - math.log(1000.0)))))
    assert max_acct_err < 1e-11, f"Accounting identity failed: {max_acct_err}"

    has_cy = "log_coffee_yield" in gpanel.columns and "log_banana_yield" in gpanel.columns

    # Frozen Control Pools
    c1_set = sorted(set(reg[reg["v2_role"] == "control_no_documented_focal_agent"]["country_fao"]))
    c0_set = sorted(set(reg[reg["v2_role"].str.startswith("control_")]["country_fao"]))
    c1_dr_set = sorted(set(c1_set) | {"Dominican Republic"})
    c2_raw_set = sorted(set(reg[(reg["v2_role"] == "control_no_documented_focal_agent") & (~reg["ucdp_v25_1_war_flag"])]["country_fao"]))
    c2_terr_set = sorted(set(reg[(reg["v2_role"] == "control_no_documented_focal_agent") & (reg["ucdp_1961_2024_zerowar_territory"])]["country_fao"]))
    c3_terr_set = sorted(set(reg[(reg["v2_role"] == "control_no_documented_focal_agent") & (reg["ucdp_1961_2024_conflict_free_territory"])]["country_fao"]))
    c3_raw_set = sorted(set(reg[(reg["v2_role"] == "control_no_documented_focal_agent") & (~reg["ucdp_v25_1_any_flag"])]["country_fao"]))

    assert len(c0_set) == 23 and len(c1_set) == 12 and len(c1_dr_set) == 13
    assert len(c2_raw_set) == 9 and len(c2_terr_set) == 8 and len(c3_terr_set) == 3 and len(c3_raw_set) == 4

    CONTROL_POOLS = {
        "C1_primary_12": c1_set,
        "C0_all_23": c0_set,
        "C1_plus_DR_13": c1_dr_set,
        "C2_raw_sovereign_zerowar_9": c2_raw_set,
        "C2_territorial_zerowar_8": c2_terr_set,
        "C3_territorial_conflict_free_3": c3_terr_set,
        "C3_raw_sovereign_conflict_free_4": c3_raw_set,
    }

    t0_map_primary = dict(zip(elig["country_fao"], elig["t0_primary"].astype(int)))
    t0_map_alt = dict(zip(reg[reg["v2_role"].str.startswith("treated_")]["country_fao"], reg[reg["v2_role"].str.startswith("treated_")]["t0_alt"].astype(int)))

    TREATED_GROUPS = {
        "Mon_Pre5Mean1k_7": (sorted(set(elig[elig["elig_Mon_Pre5Mean1k_7"]]["country_fao"])), (1, 12)),
        "Mon_PreMax1k_8": (sorted(set(elig[elig["elig_Mon_PreMax1k_8"]]["country_fao"])), (1, 8)),
        "Moniliophthora_All_12": (sorted(set(elig[elig["is_moniliophthora"]]["country_fao"])), (1, 8)),
        "Core_Documented_15": (sorted(set(elig[elig["elig_Core_Documented_15"]]["country_fao"])), (1, 8)),
        "All_Invaded_18": (sorted(set(elig["country_fao"])), (1, 8)),
    }

    SEED = 20261129
    jobs = []

    # 1. P2-Primary margins (4 jobs) + LOTO 7 (7 jobs)
    for m_lbl, m_col in [
        ("log_cacao_prod_PRIMARY", "log_cacao_prod_matched"),
        ("log_cacao_area_matched", "log_cacao_area_matched"),
        ("log_cacao_yield_recomp_matched", "log_cacao_yield_recomp"),
        ("log_cacao_yield_official_FAO", "log_cacao_yield"),
    ]:
        supp_lbl = "P2_Primary_Mon7_C1_raw_prod" if m_lbl == "log_cacao_prod_PRIMARY" else None
        need_es = m_lbl in ("log_cacao_prod_PRIMARY", "log_cacao_area_matched", "log_cacao_yield_recomp_matched")
        jobs.append((("P2_PRIM", m_lbl), TREATED_GROUPS["Mon_Pre5Mean1k_7"][0], c1_set, t0_map_primary, m_col, f"P2_Primary_{m_lbl}", (1, 15), (1, 12), 5000, True, supp_lbl, need_es, SEED))

    for drop_c in TREATED_GROUPS["Mon_Pre5Mean1k_7"][0]:
        tr_sub = [c for c in TREATED_GROUPS["Mon_Pre5Mean1k_7"][0] if c != drop_c]
        jobs.append((("LOTO7", drop_c), tr_sub, c1_set, t0_map_primary, "log_cacao_prod_matched", f"LOTO_drop_{drop_c}", (1, 15), (1, 12), 2000, False, None, False, SEED))

    # 2. P2-S1 & S2 treated hierarchy (12 jobs) + LOTO 8 (8 jobs)
    for gname in ["Mon_PreMax1k_8", "Moniliophthora_All_12", "Core_Documented_15", "All_Invaded_18"]:
        tr_s, wb_win = TREATED_GROUPS[gname]
        for m_lbl, m_col in [("log_cacao_prod", "log_cacao_prod_matched"), ("log_cacao_area", "log_cacao_area_matched"), ("log_cacao_yield_recomp", "log_cacao_yield_recomp")]:
            is_prod = (m_lbl == "log_cacao_prod")
            supp_lbl = f"{gname}_C1_raw_prod" if is_prod else None
            need_es = is_prod and (gname in ("Mon_PreMax1k_8", "All_Invaded_18"))
            jobs.append((("HIER", gname, m_lbl), tr_s, c1_set, t0_map_primary, m_col, f"{gname}_{m_lbl}", (1, 15), wb_win, 5000, is_prod, supp_lbl, need_es, SEED))

    for drop_c in TREATED_GROUPS["Mon_PreMax1k_8"][0]:
        tr_sub = [c for c in TREATED_GROUPS["Mon_PreMax1k_8"][0] if c != drop_c]
        jobs.append((("LOTO8", drop_c), tr_sub, c1_set, t0_map_primary, "log_cacao_prod_matched", f"LOTO8_drop_{drop_c}", (1, 15), (1, 8), 2000, False, None, False, SEED))

    # 3. P2-S3 7-tier control matrix (21 jobs)
    for gname in ["Mon_Pre5Mean1k_7", "Mon_PreMax1k_8", "All_Invaded_18"]:
        tr_s = TREATED_GROUPS[gname][0]
        for cname, cset in CONTROL_POOLS.items():
            jobs.append((("CTRL", gname, cname), tr_s, cset, t0_map_primary, "log_cacao_prod_matched", f"{gname}_{cname}", (1, 15), None, 5000, False, None, False, SEED))

    # 4. P2-S4 fixed-availability DDD suite (27 jobs)
    ddd_specs = [
        ("DDD_strict_2crop_prod", "ddd_strict_2crop_prod"),
        ("DDD_coffee_only_full_prod", "ddd_coffee_only_prod"),
        ("DDD_coffee_on_common_2crop_prod", "ddd_coffee_on_2crop_prod"),
        ("DDD_banana_only_full_prod", "ddd_banana_only_prod"),
        ("DDD_banana_on_common_2crop_prod", "ddd_banana_on_2crop_prod"),
        ("DDD_composite_legacy_prod", "ddd_composite_prod"),
    ]
    if has_cy:
        ddd_specs.extend([
            ("DDD_strict_2crop_yield_recomp", "ddd_strict_2crop_yield_recomp"),
            ("DDD_coffee_only_yield_recomp", "ddd_coffee_only_yield_recomp"),
            ("DDD_banana_only_yield_recomp", "ddd_banana_only_yield_recomp"),
        ])
    set_2c = set(elig[elig["strict_2crop_complete_over_obs_window"]]["country_fao"])
    set_cof = set(elig[elig["coffee_complete_over_obs_window"]]["country_fao"])
    set_ban = set(elig[elig["banana_complete_over_obs_window"]]["country_fao"])
    for gname in ["Mon_Pre5Mean1k_7", "Mon_PreMax1k_8", "All_Invaded_18"]:
        tr_s, wb_win = TREATED_GROUPS[gname]
        tr_set = set(tr_s)
        for d_lbl, d_col in ddd_specs:
            if "strict_2crop" in d_lbl or "on_common_2crop" in d_lbl:
                valid_tr = sorted(tr_set & set_2c)
            elif "coffee_only" in d_lbl:
                valid_tr = sorted(tr_set & set_cof)
            elif "banana_only" in d_lbl:
                valid_tr = sorted(tr_set & set_ban)
            else:
                valid_tr = tr_s
            run_hd_flag = (gname in ("Mon_Pre5Mean1k_7", "Mon_PreMax1k_8") and d_lbl in ("DDD_strict_2crop_prod", "DDD_coffee_only_full_prod", "DDD_banana_only_full_prod"))
            supp_lbl = f"Mon7_C1_{d_lbl}" if (gname == "Mon_Pre5Mean1k_7" and d_lbl.endswith("_prod")) else None
            jobs.append((("DDD", gname, d_lbl), valid_tr, c1_set, t0_map_primary, d_col, f"{gname}_{d_lbl}", (1, 15), wb_win, 5000, run_hd_flag, supp_lbl, False, SEED))

    # 5. P2-S5 Alt timing (2 jobs)
    for gname in ["All_Invaded_18", "Moniliophthora_All_12"]:
        tr_s = TREATED_GROUPS[gname][0]
        jobs.append((("ALTT", gname), tr_s, c1_set, t0_map_alt, "log_cacao_prod_matched", f"{gname}_alt_timing", (1, 15), None, 5000, False, None, False, SEED))

    PY_CKPT = ROOT / "scratch" / "p2_python_checkpoint.pkl"
    PY_CKPT.parent.mkdir(parents=True, exist_ok=True)
    if PY_CKPT.exists():
        print(f"[Checkpoint] Loading cached 81-spec CS+WCB+RI results from {PY_CKPT.name}...", flush=True)
        with open(PY_CKPT, "rb") as _f:
            completed, hd_payloads, support_rows, es_cov_store = pickle.load(_f)
    else:
        print(f"[Parallel CS+WCB+RI] Dispatching {len(jobs)} independent specs across 8 CPU cores...", flush=True)
        completed = {}
        hd_payloads = {}
        support_rows = []
        es_cov_store = {}
        done_n = 0
        with concurrent.futures.ProcessPoolExecutor(max_workers=8, initializer=_init_worker) as pool:
            for job_id, res_out, hd_pl, supp, es_cov in pool.map(_run_cs_worker, jobs):
                completed[job_id] = res_out
                if hd_pl is not None:
                    hd_payloads[job_id] = hd_pl
                if supp is not None:
                    support_rows.extend(supp)
                if es_cov is not None:
                    es_cov_store[job_id] = es_cov
                done_n += 1
                if done_n % 10 == 0 or done_n == len(jobs):
                    print(f"  [CS+WCB+RI progress] {done_n}/{len(jobs)} specs completed ({time.time() - t_start:.1f}s)", flush=True)
        with open(PY_CKPT, "wb") as _f:
            pickle.dump((completed, hd_payloads, support_rows, es_cov_store), _f)
        print(f"[Checkpoint] Saved 81-spec CS+WCB+RI checkpoint -> {PY_CKPT.name}", flush=True)

    # Assemble structured result dicts
    p2_primary_margins = {m_lbl: completed[("P2_PRIM", m_lbl)] for m_lbl in ["log_cacao_prod_PRIMARY", "log_cacao_area_matched", "log_cacao_yield_recomp_matched", "log_cacao_yield_official_FAO"]}
    att_q_check = p2_primary_margins["log_cacao_prod_PRIMARY"]["att_1_15"]["att"]
    att_a_check = p2_primary_margins["log_cacao_area_matched"]["att_1_15"]["att"]
    att_y_check = p2_primary_margins["log_cacao_yield_recomp_matched"]["att_1_15"]["att"]
    assert abs(att_q_check - (att_a_check + att_y_check)) < 1e-4, f"Global margin ATT identity mismatch: {att_q_check} vs {att_a_check}+{att_y_check}"

    # Save P2-Primary event study CSV
    es_q, V_q = es_cov_store[("P2_PRIM", "log_cacao_prod_PRIMARY")]
    es_a, _ = es_cov_store[("P2_PRIM", "log_cacao_area_matched")]
    es_y, _ = es_cov_store[("P2_PRIM", "log_cacao_yield_recomp_matched")]
    es_p2_df = es_q[["event_time", "att", "se", "ci_low", "ci_high", "n_treated_units"]].rename(
        columns={"att": "att_prod", "se": "se_prod", "ci_low": "ci_low_prod", "ci_high": "ci_high_prod", "n_treated_units": "K_treated"}
    ).merge(
        es_a[["event_time", "att", "se"]].rename(columns={"att": "att_area", "se": "se_area"}), on="event_time"
    ).merge(
        es_y[["event_time", "att", "se"]].rename(columns={"att": "att_yield_recomp", "se": "se_yield_recomp"}), on="event_time"
    )
    es_p2_df.to_csv(RES_DIR / "p2_primary_event_study.csv", index=False)

    # Save LOTO CSVs
    loto_p2_prim = []
    for drop_c in TREATED_GROUPS["Mon_Pre5Mean1k_7"][0]:
        r_l = completed[("LOTO7", drop_c)]
        loto_p2_prim.append({
            "dropped_country": drop_c,
            "att_1_15": r_l["att_1_15"]["att"],
            "pct_1_15": r_l["att_1_15"]["pct_change"],
            "se_1_15": r_l["att_1_15"]["se"],
            "p_wcb": r_l["att_1_15"].get("p_wcb_stratified", r_l["att_1_15"]["p_wcb"]),
            "p_ri_2s": r_l["fisher_ri_1_15"]["p_ri_two_sided"],
            "att_bal_1_12": r_l["att_bal_1_12"]["att"],
        })
    pd.DataFrame(loto_p2_prim).to_csv(RES_DIR / "p2_primary_loto_7.csv", index=False)

    loto_mon8 = []
    for drop_c in TREATED_GROUPS["Mon_PreMax1k_8"][0]:
        r_l = completed[("LOTO8", drop_c)]
        loto_mon8.append({"dropped_country": drop_c, "att_1_15": r_l["att_1_15"]["att"], "pct_1_15": r_l["att_1_15"]["pct_change"], "p_ri_2s": r_l["fisher_ri_1_15"]["p_ri_two_sided"]})
    pd.DataFrame(loto_mon8).to_csv(RES_DIR / "p2_s1_mon8_loto.csv", index=False)

    # Save joint covariances NPZ
    es_m8, V_m8 = es_cov_store[("HIER", "Mon_PreMax1k_8", "log_cacao_prod")]
    es_a18, V_a18 = es_cov_store[("HIER", "All_Invaded_18", "log_cacao_prod")]
    np.savez(
        RES_DIR / "p2_cs_joint_covs.npz",
        ells=es_q["event_time"].values.astype(int),
        mon7_att=es_q["att"].values.astype(float),
        mon7_V=V_q,
        mon8_att=es_m8["att"].values.astype(float),
        mon8_V=V_m8,
        all18_att=es_a18["att"].values.astype(float),
        all18_V=V_a18,
    )

    p2_treated_hierarchy = {
        gname: {m_lbl: completed[("HIER", gname, m_lbl)] for m_lbl in ["log_cacao_prod", "log_cacao_area", "log_cacao_yield_recomp"]}
        for gname in ["Mon_PreMax1k_8", "Moniliophthora_All_12", "Core_Documented_15", "All_Invaded_18"]
    }
    p2_control_matrix = {
        gname: {cname: completed[("CTRL", gname, cname)] for cname in CONTROL_POOLS}
        for gname in ["Mon_Pre5Mean1k_7", "Mon_PreMax1k_8", "All_Invaded_18"]
    }
    p2_ddd_suite = {
        gname: {d_lbl: completed[("DDD", gname, d_lbl)] for d_lbl, _ in ddd_specs}
        for gname in ["Mon_Pre5Mean1k_7", "Mon_PreMax1k_8", "All_Invaded_18"]
    }
    p2_alt_timing = {gname: completed[("ALTT", gname)] for gname in ["All_Invaded_18", "Moniliophthora_All_12"]}
    pd.DataFrame(support_rows).to_csv(RES_DIR / "p2_support_treated_and_controls.csv", index=False)

    # 5. P2-S5 Alternative Estimators (Unbinned Sun-Abraham IW & Stacked 3-Way FE DDD — both internally bin_tails=False!)
    print("\n[P2-S5] Alternative Estimators (Unbinned SA-IW & Stacked 3-Way FE DDD):", flush=True)
    p2_alt_estimators = {}
    for gname in ["Mon_Pre5Mean1k_7", "Mon_PreMax1k_8"]:
        tr_set = set(TREATED_GROUPS[gname][0])
        sub_sa = gpanel[gpanel["country_fao"].isin(tr_set | set(c1_set))].copy()
        sub_sa["cohort"] = sub_sa["country_fao"].map(lambda c: float(t0_map_primary[c]) if c in tr_set else np.nan)
        sa_prod = causal_lib.sun_abraham_event_study(sub_sa, "country_fao", "year", "log_cacao_prod_matched", "cohort", event_min=-10, event_max=15)
        sa_area = causal_lib.sun_abraham_event_study(sub_sa, "country_fao", "year", "log_cacao_area_matched", "cohort", event_min=-10, event_max=15)
        sa_yrec = causal_lib.sun_abraham_event_study(sub_sa, "country_fao", "year", "log_cacao_yield_recomp", "cohort", event_min=-10, event_max=15)

        valid_tr_2c = tr_set & set_2c
        sub_2c = gpanel[gpanel["country_fao"].isin(valid_tr_2c | set(c1_set))].copy()
        sub_2c["cohort"] = sub_2c["country_fao"].map(lambda c: float(t0_map_primary[c]) if c in valid_tr_2c else np.nan)
        stk_frames = []
        for c_nm, col_nm in [("cacao", "log_cacao_prod_matched"), ("coffee", "log_coffee_prod"), ("banana", "log_banana_prod")]:
            tmp = sub_2c[["country_fao", "year", "cohort", col_nm]].rename(columns={col_nm: "log_prod"}).copy()
            tmp["crop"] = c_nm
            stk_frames.append(tmp)
        df_stk = pd.concat(stk_frames, ignore_index=True)
        ddd_stk = causal_lib.triple_diff_stacked_iw(df_stk, "country_fao", "year", "crop", "cacao", "log_prod", "cohort", event_min=-10, event_max=15)

        p2_alt_estimators[gname] = {
            "SA_IW_raw_prod_1_15": sa_prod["window_summaries"]["post_1_15"],
            "SA_IW_raw_prod_pretrend": sa_prod["pre_trend_test"],
            "SA_IW_area_1_15": sa_area["window_summaries"]["post_1_15"],
            "SA_IW_yield_recomp_1_15": sa_yrec["window_summaries"]["post_1_15"],
            "Stacked_3Way_DDD_strict2crop_1_15": ddd_stk["window_summaries"]["post_1_15"],
            "Stacked_3Way_DDD_pretrend": ddd_stk["pre_trend_test"],
        }
        sp = sa_prod["window_summaries"]["post_1_15"]
        sd = ddd_stk["window_summaries"]["post_1_15"]
        print(f"  {gname:18s} | SA_IW prod={sp['att']:+.4f} ({sp['pct_change']:+.1f}%, SE={sp['se']:.4f}, P={sp['p_value']:.4f}) | Stacked DDD={sd['att']:+.4f} ({sd['pct_change']:+.1f}%, SE={sd['se']:.4f}, P={sd['p_value']:.4f})", flush=True)

    # Save intermediate Python checkpoint BEFORE launching R HonestDiD so any restart resumes in 0s!
    CACHE_DIR = ROOT / "scratch" / "p2_hd_cache"
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # 6. Parallel Official CRAN HonestDiD 0.2.8 execution across 12 cores (exact default gridPoints=1000, per-job disk cache!)
    hd_jobs = []
    for job_id, (ells, beta, V, w_main, w_bal) in hd_payloads.items():
        target_dict = completed[job_id]
        lbl = target_dict["label"]
        hd_jobs.append((target_dict, "honestdid_1_15", f"{lbl}_1_15", beta, V, ells, w_main))
        if w_bal is not None:
            hd_jobs.append((target_dict, f"honestdid_bal_{w_bal[0]}_{w_bal[1]}", f"{lbl}_bal_{w_bal[0]}_{w_bal[1]}", beta, V, ells, w_bal))

    print(f"\n[HonestDiD 0.2.8] Executing {len(hd_jobs)} Pillar 2 R HonestDiD jobs in parallel (max_workers=12, cached in scratch/p2_hd_cache/)...", flush=True)
    MBAR_P2 = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
    MSD_P2 = (0.0, 0.005, 0.01, 0.02, 0.05)

    def _run_p2_hd(job):
        target_dict, key_out, lbl, beta, V, ells, pw = job
        cfile = CACHE_DIR / f"{lbl}.json"
        if cfile.exists():
            hr = json.loads(cfile.read_text(encoding="utf-8"))
            target_dict[key_out] = hr
            print(f"  [HD CACHED     ] {lbl:48s}: theta={hr['theta_hat']:+.4f} | RM={hr['mbar_max_grid_excluding_zero']} ({hr['rm_status']}) | SD={hr['m_sd_max_grid_excluding_zero']} ({hr['sd_status']})", flush=True)
            return
        t0_j = time.time()
        try:
            hr = causal_lib.honest_did_official_r(
                beta, V, ells, post_window=pw, pre_window=(-8, -2),
                mbar_grid=MBAR_P2, m_sd_grid=MSD_P2, alpha=0.05, expected_version="0.2.8"
            )
            hr.pop("session_info_text", None)
            hr_clean = sanitize_json(hr)
            cfile.write_text(json.dumps(hr_clean, indent=2, allow_nan=False), encoding="utf-8")
            target_dict[key_out] = hr_clean
            print(f"  [HD DONE {time.time()-t0_j:5.1f}s] {lbl:48s}: theta={hr_clean['theta_hat']:+.4f} | RM={hr_clean['mbar_max_grid_excluding_zero']} ({hr_clean['rm_status']}) | SD={hr_clean['m_sd_max_grid_excluding_zero']} ({hr_clean['sd_status']})", flush=True)
        except Exception as exc:
            target_dict[f"{key_out}_error"] = str(exc)
            print(f"  [HD ERR  {time.time()-t0_j:5.1f}s] {lbl:48s}: {exc}", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        list(ex.map(_run_p2_hd, hd_jobs))

    p2_results = sanitize_json({
        "execution_timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "elapsed_seconds": round(time.time() - t_start, 2),
        "P2_Primary_Mon_Pre5Mean1k_7_vs_C1": p2_primary_margins,
        "P2_Primary_LOTO_7": loto_p2_prim,
        "P2_S1_S2_Treated_Hierarchy_vs_C1": p2_treated_hierarchy,
        "P2_S1_Mon8_LOTO": loto_mon8,
        "P2_S3_Control_Pool_Matrix_7Tiers": p2_control_matrix,
        "P2_S4_Fixed_Availability_DDD_Suite": p2_ddd_suite,
        "P2_S5_Alternative_Estimators": p2_alt_estimators,
        "P2_S5_Regional_Establishment_Timing": p2_alt_timing,
    })
    out_p2 = RES_DIR / "v2_pillar2_global_results.json"
    out_p2.write_text(json.dumps(p2_results, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\n[DONE] Saved Pillar 2 results -> {out_p2} in {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
