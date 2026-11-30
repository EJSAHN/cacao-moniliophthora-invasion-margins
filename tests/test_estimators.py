"""Day-1 Unit Tests for Causal Inference Library (Synthetic Ground Truth & Zero-Effect Placebos).

Must pass 100% BEFORE running confirmatory inference on real cacao data!
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))
from _env import bootstrap_env

PROJECT_ROOT = bootstrap_env()

import importlib.util
import unittest
import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location(
    "causal_lib", PROJECT_ROOT / "code" / "03_causal_estimators_lib.py"
)
causal_lib = importlib.util.module_from_spec(spec)
spec.loader.exec_module(causal_lib)


def make_synthetic_staggered_panel(
    seed: int = 42,
    true_effect: float = -0.45,
    heterogeneous: bool = True,
    add_macro_shock: bool = False,
):
    rng = np.random.default_rng(seed)
    n_units = 45
    years = np.arange(1965, 2020)
    # 12 singleton cohorts (exact analogue of real cross-country cacao invasions where N_g = 1!)
    cohorts_assign = [1978, 1980, 1985, 1988, 1989, 1991, 1997, 2002, 2004, 2005, 2006, 2010]
    unit_fe = rng.normal(6.0, 0.6, size=n_units)
    time_fe = 0.008 * (years - 1965) + rng.normal(0.0, 0.05, size=len(years))

    rows_cacao = []
    rows_stacked = []
    for i in range(n_units):
        g = cohorts_assign[i] if i < len(cohorts_assign) else np.nan
        placebo_fe = unit_fe[i] + rng.normal(0.5, 0.2)
        for j, t in enumerate(years):
            # Shared country-year macro shock (e.g., civil war / currency crash starting at t >= g)
            macro = 0.0
            if add_macro_shock and np.isfinite(g) and t >= g:
                macro = -0.35 * (1.0 if i % 2 == 0 else 0.7)
            tau = 0.0
            if np.isfinite(g) and t >= g:
                ell = t - g
                ramp = min((ell + 1) / 3.0, 1.0)
                coh_mult = (1.2 if g < 1995 else 0.8) if heterogeneous else 1.0
                tau = true_effect * ramp * coh_mult

            eps_c = rng.normal(0.0, 0.06)
            eps_p = rng.normal(0.0, 0.06)
            y_cacao = unit_fe[i] + time_fe[j] + macro + tau + eps_c
            y_placebo = placebo_fe + 0.7 * time_fe[j] + macro + eps_p
            rows_cacao.append({
                "unit": f"U{i:02d}",
                "year": int(t),
                "cohort": g,
                "y_cacao": y_cacao,
                "y_placebo": y_placebo,
                "y_ddd": y_cacao - y_placebo,
            })
            rows_stacked.append({"unit": f"U{i:02d}", "year": int(t), "cohort": g, "crop": "cacao", "y": y_cacao})
            rows_stacked.append({"unit": f"U{i:02d}", "year": int(t), "cohort": g, "crop": "coffee", "y": y_placebo})
    return pd.DataFrame(rows_cacao), pd.DataFrame(rows_stacked)


class TestCausalEstimators(unittest.TestCase):
    def test_01_sun_abraham_singleton_cohorts_truth_and_null(self):
        df, _ = make_synthetic_staggered_panel(seed=101, true_effect=-0.45, heterogeneous=False)
        res = causal_lib.sun_abraham_event_study(
            df, "unit", "year", "y_cacao", "cohort", event_min=-8, event_max=15
        )
        att_1_15 = res["window_summaries"]["post_1_15"]["att"]
        self.assertAlmostEqual(att_1_15, -0.44, delta=0.05)
        self.assertLess(res["window_summaries"]["post_1_15"]["p_value"], 1e-6)
        self.assertGreater(res["pre_trend_test"]["p_f"], 0.05)

        # Pure zero-effect placebo
        df0, _ = make_synthetic_staggered_panel(seed=102, true_effect=0.0, heterogeneous=False)
        res0 = causal_lib.sun_abraham_event_study(
            df0, "unit", "year", "y_cacao", "cohort", event_min=-8, event_max=15
        )
        self.assertAlmostEqual(res0["window_summaries"]["post_1_15"]["att"], 0.0, delta=0.05)
        self.assertGreater(res0["window_summaries"]["post_1_15"]["p_value"], 0.10)
        self.assertGreater(res0["pre_trend_test"]["p_f"], 0.05)

    def test_02_callaway_santanna_matches_sun_abraham(self):
        df, _ = make_synthetic_staggered_panel(seed=202, true_effect=-0.50, heterogeneous=True)
        sa = causal_lib.sun_abraham_event_study(df, "unit", "year", "y_cacao", "cohort", event_min=-8, event_max=15)
        cs = causal_lib.callaway_santanna_event_study(df, "unit", "year", "y_cacao", "cohort", event_min=-8, event_max=15, n_boot=499)
        self.assertAlmostEqual(
            sa["window_summaries"]["post_1_15"]["att"],
            cs["window_summaries"]["post_1_15"]["att"],
            delta=0.02,
        )
        # SEs from stratified CR3J and CS influence function should closely agree even with N_g=1!
        self.assertAlmostEqual(
            sa["window_summaries"]["post_1_15"]["se"],
            cs["window_summaries"]["post_1_15"]["se"],
            delta=0.02,
        )
        self.assertLess(cs["window_summaries"]["post_1_15"]["p_value"], 1e-4)

    def test_03_ddd_cancels_macro_confounding_exact_identity(self):
        df, df_stack = make_synthetic_staggered_panel(seed=303, true_effect=-0.40, heterogeneous=False, add_macro_shock=True)
        naive = causal_lib.sun_abraham_event_study(df, "unit", "year", "y_cacao", "cohort", event_min=-6, event_max=10)
        ddd_pair = causal_lib.sun_abraham_event_study(df, "unit", "year", "y_ddd", "cohort", event_min=-6, event_max=10)
        ddd_stack = causal_lib.triple_diff_stacked_iw(df_stack, "unit", "year", "crop", "cacao", "y", "cohort", event_min=-6, event_max=10)

        # Naive cacao DiD is severely confounded downward (~ -0.68 vs true -0.39)
        self.assertLess(naive["window_summaries"]["post_1_10"]["att"], -0.60)
        # Both pairwise DDD and stacked 3-way FE DDD recover exact true -0.39 and agree to 1e-7!
        self.assertAlmostEqual(ddd_pair["window_summaries"]["post_1_10"]["att"], -0.39, delta=0.05)
        self.assertAlmostEqual(
            ddd_pair["window_summaries"]["post_1_10"]["att"],
            ddd_stack["window_summaries"]["post_1_10"]["att"],
            places=7,
        )
        self.assertAlmostEqual(
            ddd_pair["window_summaries"]["post_1_10"]["se"],
            ddd_stack["window_summaries"]["post_1_10"]["se"],
            places=6,
        )

    def test_04_webb_wcb_and_fisher_ri_size_and_power(self):
        df_tr, _ = make_synthetic_staggered_panel(seed=404, true_effect=-0.45, heterogeneous=False)
        sa_tr = causal_lib.sun_abraham_event_study(df_tr, "unit", "year", "y_cacao", "cohort", event_min=-6, event_max=10)
        wcb_tr = causal_lib.wild_cluster_bootstrap_from_psi(
            sa_tr["window_summaries"]["post_1_10"]["att"],
            sa_tr["window_psi"]["post_1_10"],
            sa_tr["is_treated_unit"], B=999, seed=404
        )
        ri_tr = causal_lib.fisher_randomization_inference(
            df_tr, "unit", "year", "y_cacao", "cohort", window=(1, 10), n_perm=499, seed=404
        )
        self.assertLess(wcb_tr["p_wcb"], 0.01)
        self.assertLess(ri_tr["p_ri_two_sided"], 0.01)

        # Pure zero-effect null check (both WCB and Fisher RI must NOT false-reject!)
        df_0, _ = make_synthetic_staggered_panel(seed=405, true_effect=0.0, heterogeneous=False)
        sa_0 = causal_lib.sun_abraham_event_study(df_0, "unit", "year", "y_cacao", "cohort", event_min=-6, event_max=10)
        wcb_0 = causal_lib.wild_cluster_bootstrap_from_psi(
            sa_0["window_summaries"]["post_1_10"]["att"],
            sa_0["window_psi"]["post_1_10"],
            sa_0["is_treated_unit"], B=999, seed=405
        )
        ri_0 = causal_lib.fisher_randomization_inference(
            df_0, "unit", "year", "y_cacao", "cohort", window=(1, 10), n_perm=499, seed=405
        )
        self.assertGreater(wcb_0["p_wcb"], 0.10)
        self.assertGreater(ri_0["p_ri_two_sided"], 0.10)

    def test_05_honest_did_breakdown_and_ascm(self):
        df, _ = make_synthetic_staggered_panel(seed=505, true_effect=-0.50, heterogeneous=False)
        sa = causal_lib.sun_abraham_event_study(df, "unit", "year", "y_cacao", "cohort", event_min=-8, event_max=12)
        hd = causal_lib.honest_did_sensitivity(
            sa["event_study"]["att"].values, sa["V_es"], sa["event_times"],
            post_window=(1, 12), pre_window=(-8, -2)
        )
        # Valid joint-covariance two-step breakdown incorporates V_pre (strictly smaller than plug-in!)
        self.assertGreater(hd["mbar_breakdown"], 0.4)
        self.assertLess(hd["mbar_breakdown"], hd["mbar_breakdown_plugin_ignores_pre_var"])
        self.assertGreater(hd["mbar_breakdown_plugin_ignores_pre_var"], 1.5)
        self.assertGreater(hd["m_sd_breakdown"], 0.005)

        # Pure null must yield breakdown = 0.0
        df0, _ = make_synthetic_staggered_panel(seed=506, true_effect=0.0, heterogeneous=False)
        sa0 = causal_lib.sun_abraham_event_study(df0, "unit", "year", "y_cacao", "cohort", event_min=-8, event_max=12)
        hd0 = causal_lib.honest_did_sensitivity(
            sa0["event_study"]["att"].values, sa0["V_es"], sa0["event_times"],
            post_window=(1, 12), pre_window=(-8, -2)
        )
        self.assertEqual(hd0["mbar_breakdown"], 0.0)

        # ASCM single-country shock check (U00 invaded in 1978)
        piv = df.pivot_table(index="unit", columns="year", values="y_cacao")
        donors = [f"U{i:02d}" for i in range(12, 45)]
        ascm = causal_lib.augmented_synthetic_control(piv, "U00", 1978, donors, pre_window=(-10, -1), post_window=(0, 12))
        self.assertAlmostEqual(ascm["mean_post_gap"], -0.49, delta=0.10)
        self.assertLess(ascm["p_placebo_neg_gap"], 0.05)

    def test_06_chatgpt_tail_binning_counterexamples(self):
        # Probe A: short_window_tail_probe (true effect = 0 everywhere in [-2, 2], rises after +2)
        rows_a = []
        for u, g in [("A", 5.0), ("B", 10.0), ("C", np.nan), ("D", np.nan), ("E", np.nan)]:
            for t in range(21):
                ell = t - g
                y = float(ell - 2) if np.isfinite(g) and ell > 2 else 0.0
                rows_a.append((u, t, g, y))
        df_a = pd.DataFrame(rows_a, columns=["unit", "year", "cohort", "outcome"])
        events_a = list(range(-2, 3))
        # Default bin_tails=False MUST be contamination-free (< 1e-9)
        unbinned_a = causal_lib._sun_abraham_point(df_a, "unit", "year", "outcome", "cohort", events_a, -1, [])[0]
        self.assertLess(float(np.max(np.abs(unbinned_a))), 1e-9)
        # Explicit legacy bin_tails=True reproduces the exact -0.375 contamination counterexample
        binned_a = causal_lib._sun_abraham_point(df_a, "unit", "year", "outcome", "cohort", events_a, -1, [], bin_tails=True)[0]
        self.assertAlmostEqual(float(binned_a[events_a.index(2)]), -0.375, places=6)

        # Probe B: manuscript_window_tail_probe ([-10, +20] on 1961-2024; effect rises after +20)
        rows_b = []
        for u, g in [("A", 1978.0), ("B", 1989.0), ("C", np.nan), ("D", np.nan), ("E", np.nan)]:
            for t in range(1961, 2025):
                ell = t - g
                y = 0.05 * (ell - 20) if np.isfinite(g) and ell > 20 else 0.0
                rows_b.append((u, t, g, y))
        df_b = pd.DataFrame(rows_b, columns=["unit", "year", "cohort", "outcome"])
        events_b = list(range(-10, 21))
        unbinned_b = causal_lib._sun_abraham_point(df_b, "unit", "year", "outcome", "cohort", events_b, -1, [])[0]
        self.assertLess(float(np.max(np.abs(unbinned_b))), 1e-9)
        binned_b = causal_lib._sun_abraham_point(df_b, "unit", "year", "outcome", "cohort", events_b, -1, [], bin_tails=True)[0]
        post_idx = [events_b.index(e) for e in range(1, 16)]
        self.assertAlmostEqual(float(np.mean(binned_b[post_idx])), 0.025, places=6)

    def test_07_chatgpt_honest_did_pre_covariance_probe(self):
        # Exact ChatGPT preperiod_covariance_probe: pre_variance 1e-8 vs 100.0
        events = np.arange(-3, 4)
        beta = np.array([0.03, 0.02, 0.0, -0.3, -0.4, -0.5, -0.6])
        res = []
        for pre_var in [1e-8, 100.0]:
            V = np.eye(7) * 0.01
            V[:2, :2] = np.eye(2) * pre_var
            V[2, :] = 0.0
            V[:, 2] = 0.0
            h = causal_lib.honest_did_sensitivity(
                beta, V, events, post_window=(1, 3), pre_window=(-3, -2), mbar_grid=[0, 1]
            )
            res.append(h)
        rm1_lo_small = res[0]["relative_magnitudes"][1]["flci_low"]
        rm1_lo_huge = res[1]["relative_magnitudes"][1]["flci_low"]
        # Primary joint-covariance CI MUST widen drastically when pre_variance jumps to 100
        self.assertLess(rm1_lo_huge, rm1_lo_small - 5.0)
        self.assertGreater(res[0]["mbar_breakdown"], 5.0)
        self.assertLess(res[1]["mbar_breakdown"], 0.05)
        # Plug-in diagnostic (clearly labeled ignores_pre_var) reproduces constant plug-in behavior
        self.assertAlmostEqual(
            res[0]["mbar_breakdown_plugin_ignores_pre_var"],
            res[1]["mbar_breakdown_plugin_ignores_pre_var"],
            places=6,
        )

    def test_08_callaway_santanna_joint_pretrend_test(self):
        df_clean, _ = make_synthetic_staggered_panel(seed=808, true_effect=-0.40, heterogeneous=False)
        cs_clean = causal_lib.callaway_santanna_event_study(
            df_clean, "unit", "year", "y_cacao", "cohort", event_min=-8, event_max=10, n_boot=299
        )
        self.assertIn("pre_trend_test", cs_clean)
        self.assertTrue(np.isfinite(cs_clean["pre_trend_test"]["p_f"]))
        self.assertGreater(cs_clean["pre_trend_test"]["p_f"], 0.05)

        # Inject strong linear pre-trend into treated units before cohort year -> joint test must reject!
        df_bad = df_clean.copy()
        m_tr = df_bad["cohort"].notna()
        df_bad.loc[m_tr, "y_cacao"] += 0.06 * (df_bad.loc[m_tr, "year"] - df_bad.loc[m_tr, "cohort"])
        cs_bad = causal_lib.callaway_santanna_event_study(
            df_bad, "unit", "year", "y_cacao", "cohort", event_min=-8, event_max=10, n_boot=299
        )
        self.assertTrue(np.isfinite(cs_bad["pre_trend_test"]["p_f"]))
        self.assertLess(cs_bad["pre_trend_test"]["p_f"], 1e-4)

    def test_09_ascm_post_window_and_shared_weight_identity(self):
        # 1) Exact post_window=(1, 15) inclusion of gap_post[0] on synthetic step shock ONLY at ell=1
        years = list(range(1975, 2005))
        rng = np.random.default_rng(909)
        mat = {}
        for d in ["D1", "D2", "D3", "D4"]:
            mat[d] = 5.0 + 0.02 * np.arange(len(years)) + rng.normal(0.0, 0.01, len(years))
        # Treated matches 0.5*D1 + 0.5*D2 pre-1990, then drops -1.5 ONLY at year 1991 (ell=1), 0 thereafter
        tr = 0.5 * mat["D1"] + 0.5 * mat["D2"]
        tr[years.index(1991)] -= 1.5
        mat["T0"] = tr
        piv = pd.DataFrame(mat, index=years).T
        res = causal_lib.augmented_synthetic_control(
            piv, "T0", 1990, ["D1", "D2", "D3", "D4"], pre_window=(-10, -1), post_window=(1, 10)
        )
        # If gap_post[0] (1991) were erroneously dropped, mean_post_gap would be ~0.0 instead of ~ -0.15!
        self.assertAlmostEqual(res["mean_post_gap"], -0.15, delta=0.02)
        self.assertEqual(res["post_years_used"], list(range(1991, 2001)))
        self.assertEqual(set(res["donors_used"]), {"D1", "D2", "D3", "D4"})

        # 2) Exact additive identity under fixed_donor_weights: log_prod = log_area + log_yield
        piv_area = piv * 0.4 + 1.0
        piv_yield = piv - piv_area
        w_fixed = res["donor_weights_all"]
        r_p = causal_lib.augmented_synthetic_control(piv, "T0", 1990, ["D1", "D2", "D3", "D4"], pre_window=(-10, -1), post_window=(1, 10), fixed_donor_weights=w_fixed)
        r_a = causal_lib.augmented_synthetic_control(piv_area, "T0", 1990, ["D1", "D2", "D3", "D4"], pre_window=(-10, -1), post_window=(1, 10), fixed_donor_weights=w_fixed)
        r_y = causal_lib.augmented_synthetic_control(piv_yield, "T0", 1990, ["D1", "D2", "D3", "D4"], pre_window=(-10, -1), post_window=(1, 10), fixed_donor_weights=w_fixed)
        self.assertAlmostEqual(r_p["mean_post_gap"], r_a["mean_post_gap"] + r_y["mean_post_gap"], places=10)

        # 3) Real Bahia State ASCM post_window=(1, 15) matches verified 1-15 average (-38.06%, -48.96%, +0.66%)
        st_path = PROJECT_ROOT / "data" / "curated" / "brazil_ibge_state_panel.csv.gz"
        if st_path.exists():
            st = pd.read_csv(st_path)
            donors_br = ["Espírito Santo", "Pará", "Rondônia", "Amazonas"]
            expected_pct = {"log_cacao_prod": -38.0555, "log_cacao_yield": -48.9575, "log_cacao_area": 0.6579}
            for col, exp_p in expected_pct.items():
                pw = st.pivot_table(index="unit_name", columns="year", values=col)
                ra = causal_lib.augmented_synthetic_control(pw, "Bahia", 1989, donors_br, pre_window=(-15, -1), post_window=(1, 15))
                got_p = 100.0 * (np.exp(ra["mean_post_gap"]) - 1.0)
                self.assertAlmostEqual(got_p, exp_p, delta=0.05)
                # Confirm Rondônia exclusion is explicitly logged in donors_used!
                self.assertEqual(sorted(ra["donors_used"]), ["Amazonas", "Espírito Santo", "Pará"])

    def test_10_singular_covariance_pretrend_guardrail(self):
        # ChatGPT CS_singular_pretrend probe: pre_beta=[1, -1] lies in zero-variance nullspace of rank-1 V_pre!
        rows = []
        for i, v in enumerate([-0.1, 0.0, 0.1, 0.0, 0.0, 0.0]):
            for t in range(2000, 2007):
                y = 0.0
                if i < 3:
                    if t == 2001:
                        y = 1.0 + v
                    elif t == 2002:
                        y = -1.0 + v
                rows.append({"u": i, "t": t, "g": 2004.0 if i < 3 else np.nan, "y": y})
        cs = causal_lib.callaway_santanna_event_study(pd.DataFrame(rows), "u", "t", "y", "g", event_min=-3, event_max=2, n_boot=99)
        pt = cs["pre_trend_test"]
        # Must NOT return spurious p=1.0; must flag singular nullspace nonzero contrast with NaN p-values!
        self.assertTrue(pt["singular_nullspace_nonzero"])
        self.assertEqual(pt["status"], "singular_covariance_nonzero_nullspace_contrast")
        self.assertTrue(np.isnan(pt["p_f"]))
        self.assertTrue(np.isnan(pt["p_chi2"]))

    def test_11_missing_reference_period_guardrail(self):
        # ChatGPT missing_reference_SA_DDD probe: treated cohort 2005 has 0 obs at ref_time=-1 (t=2004)
        rows = []
        for i in range(6):
            for t in range(2000, 2011):
                if i < 3 and t == 2004:
                    continue
                rows.append({"u": i, "t": t, "g": 2005.0 if i < 3 else np.nan, "y": -1.0 if (i < 3 and t >= 2005) else 0.0})
        d = pd.DataFrame(rows)
        ev = list(range(-3, 4))
        att, cnt, _ = causal_lib._sun_abraham_point(d, "u", "t", "y", "g", ev, -1, [])
        stacked = pd.concat([d.assign(crop="cacao"), d.assign(crop="coffee", y=0.0)], ignore_index=True)
        ddd, cnt_d, _ = causal_lib._triple_diff_point(stacked, "u", "t", "crop", "cacao", "y", "g", ev, -1)
        # Unidentified cohort MUST be dropped cleanly -> all-NaN estimates, zero ref counts (never fake +.6/-.4!)
        self.assertTrue(np.all(np.isnan(att)))
        self.assertTrue(np.all(np.isnan(ddd)))
        self.assertEqual(cnt[ev.index(-1)], 0)
        self.assertEqual(cnt_d[ev.index(-1)], 0)

    def test_12_ascm_missing_fixed_donor_guardrail(self):
        # ChatGPT ASCM_shared_weights_missing_donor probe: D missing 1 post obs under fixed weights
        years = list(range(1990, 2009))
        rng = np.random.default_rng(874)
        panel = pd.DataFrame(rng.normal(size=(5, len(years))), index=["T", "A", "B", "C", "D"], columns=years)
        panel.loc["D", 2002] = np.nan
        w = {"A": 0.1, "B": 0.2, "C": 0.3, "D": 0.4}
        res = causal_lib.augmented_synthetic_control(
            panel, "T", 2000, list(w), pre_window=(-10, -1), post_window=(1, 8), fixed_donor_weights=w
        )
        self.assertEqual(res.get("error"), "missing_fixed_weight_donors")
        self.assertEqual(res.get("missing_donors"), ["D"])

    def test_13_official_r_honestdid_parity(self):
        # Official CRAN HonestDiD 0.2.8 parity against ChatGPT's independent fixtures!
        et = [-3, -2, -1, 0, 1, 2]
        # Fixture A: cross-covariance responsiveness (asymmetric pre/post cross-cov so Delta_pre cov != 0)
        b = np.array([0.05, 0.02, 0.0, -0.2, -0.4, -0.5])
        rm1_lows, sd0_widths = [], []
        for rho in [-0.004, 0.0, 0.004]:
            V = np.eye(6) * 0.01
            V[2, :] = 0.0
            V[:, 2] = 0.0
            V[1, 3:6] = rho
            V[3:6, 1] = rho
            hr = causal_lib.honest_did_official_r(
                b, V, et, post_window=(1, 2), pre_window=(-3, -2), mbar_grid=(1.0,), m_sd_grid=(0.0,)
            )
            self.assertTrue(hr["method_identity"].startswith("official_R_HonestDiD_v"))
            # Confirm ell=0 preserved in post_event_times with weight 0.0 (no temporal compression!)
            self.assertEqual(hr["post_event_times"], [0, 1, 2])
            self.assertEqual(hr["l_vec"], [0.0, 0.5, 0.5])
            rm1_lows.append(hr["relative_magnitudes"][0]["ci_low"])
            sd0 = hr["smoothness_sd"][0]
            sd0_widths.append(sd0["ci_high"] - sd0["ci_low"])
        # Official C-LF RM1 AND optimal FLCI SD0 BOTH respond strictly to pre/post cross-covariance!
        self.assertGreater(max(rm1_lows) - min(rm1_lows), 1e-3)
        self.assertGreater(max(sd0_widths) - min(sd0_widths), 1e-2)

        # Fixture B: heteroskedastic Delta^SD(0) optimal FLCI analytic benchmark ([0.048938, 0.150762])
        b2 = np.array([0.1, 0.2, 0.0, -0.4, -0.4, -0.4])
        V2 = np.diag([1.0, 0.0001, 0.0, 0.0001, 0.0001, 0.0001])
        hr2 = causal_lib.honest_did_official_r(
            b2, V2, et, post_window=(1, 2), pre_window=(-3, -2), mbar_grid=(), m_sd_grid=(0.0,)
        )
        sd0_opt = hr2["smoothness_sd"][0]
        self.assertAlmostEqual(sd0_opt["ci_low"], 0.0489381, delta=1e-3)
        self.assertAlmostEqual(sd0_opt["ci_high"], 0.1507620, delta=1e-3)
        self.assertTrue(bool(hr2.get("session_info_text")))

    def test_14_honestdid_adapter_edge_guards(self):
        # Verify lb <= ub guard (inverted [1, -1] rejected) AND partial-grid failure detection!
        import json as _json
        from unittest import mock

        et = [-3, -2, -1, 0, 1, 2]
        b = np.array([0.05, 0.02, 0.0, -0.2, -0.4, -0.5])
        V = np.eye(6) * 0.01
        V[2, :] = 0.0
        V[:, 2] = 0.0

        def _make_fake_run(payload):
            def _fake_run(cmd, capture_output=True, text=True, check=False, timeout=180):
                out_path = Path(cmd[-1])
                out_path.write_text(_json.dumps(payload), encoding="utf-8")
                return mock.Mock(returncode=0, stdout="", stderr="")
            return _fake_run

        # Case 1: Inverted finite interval [1.0, -1.0] MUST NOT be ok / excludes_zero=True!
        inv_payload = {
            "r_version": "R 4.4.1",
            "honestdid_version": "0.2.8",
            "rm_results": [{"Mbar": 0.5, "lb": 1.0, "ub": -1.0, "method": "C-LF", "Delta": "DeltaRM"}],
            "sd_results": [],
        }
        with mock.patch("subprocess.run", side_effect=_make_fake_run(inv_payload)):
            res_inv = causal_lib.honest_did_official_r(
                b, V, et, post_window=(1, 2), pre_window=(-3, -2), mbar_grid=(0.5,), m_sd_grid=(), expected_version="0.2.8"
            )
        self.assertEqual(res_inv["rm_status"], "invalid_inverted_ci")
        self.assertFalse(res_inv["relative_magnitudes"][0]["excludes_zero"])
        self.assertTrue(res_inv["relative_magnitudes"][0]["invalid_inverted_ci"])
        self.assertTrue(np.isnan(res_inv["mbar_max_grid_excluding_zero"]))

        # Case 2: Partial grid failure (1 valid row + 1 missing/NaN row) MUST expose partial_grid_failure!
        part_payload = {
            "r_version": "R 4.4.1",
            "honestdid_version": "0.2.8",
            "rm_results": [
                {"Mbar": 0.5, "lb": -0.7, "ub": -0.1, "method": "C-LF", "Delta": "DeltaRM"},
                {"Mbar": 1.0, "lb": None, "ub": None, "method": "C-LF", "Delta": "DeltaRM"},
            ],
            "sd_results": [],
        }
        with mock.patch("subprocess.run", side_effect=_make_fake_run(part_payload)):
            res_part = causal_lib.honest_did_official_r(
                b, V, et, post_window=(1, 2), pre_window=(-3, -2), mbar_grid=(0.5, 1.0), m_sd_grid=(), expected_version="0.2.8"
            )
        self.assertEqual(res_part["rm_status"], "partial_grid_failure")
        self.assertEqual(res_part["rm_n_valid"], 1)
        self.assertEqual(res_part["rm_n_invalid"], 1)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestCausalEstimators)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
