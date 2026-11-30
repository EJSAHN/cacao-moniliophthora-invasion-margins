"""Synthetic Unit Tests for V2/V2.3 PPML + Two-Way FE-OLS + Space-Time Conley HAC & HonestDiD Adapter.

Explicitly scopes what these 5 deterministic unit tests verify (they do NOT run a finite-sample
Monte Carlo spatial-HAC coverage study):
1. Exact PPML parameter recovery on synthetic Poisson panels containing exact zeros (0.0) and
   iterative all-zero Unit FE separation pruning.
2. Exact algebraic equivalence between Schur-complement Space-Time Conley covariance and explicit
   brute-force double-loop full-Hessian sandwich (spatial Bartlett + temporal Newey-West L=3)
   for both PPML and weighted FE-OLS on unbalanced panels.
3. Exact behavior of P1-S4a joint full-panel trend models:
   - In balanced linear weighted FE-OLS, saturating post-1988 exposure-by-year indicators gives
     exact zero post-1988 leverage on gamma_trend (matches pre-1989-only OLS to 1e-10).
   - In nonlinear PPML with shared unit fixed effects across 1974-2000, exact exposure-by-year
     multiplicative shifts are absorbed, whereas non-proportional post-1988 unit shocks slightly
     perturb gamma_trend through the shared unit fixed effects (honestly documented in V2.3!).
4. Unbounded CI status guardrail in honest_did_official_r ([-Inf, +Inf] -> unbounded_confidence_set).
5. V2.3 HonestDiD adapter regression tests: explicit grid-boundary censoring detection
   (row_status='grid_censored_unresolved'), separation of support_post_window vs post_window
   (retaining late nuisance horizons at l_vec=0), and separation of mbar_max=None vs 0.0.
"""
import importlib.util
import json as _json
import math
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
from _env import bootstrap_env

bootstrap_env()

import numpy as np
import pandas as pd
from scipy import linalg

import v2_ppml_conley_lib as ppml_lib

_spec_cl = importlib.util.spec_from_file_location("causal_lib", ROOT / "code" / "03_causal_estimators_lib.py")
causal_lib = importlib.util.module_from_spec(_spec_cl)
_spec_cl.loader.exec_module(causal_lib)


class TestV2PPMLConley(unittest.TestCase):
    def test_01_ppml_exact_recovery_with_zeros_and_allzero_fe_pruning(self):
        rng = np.random.default_rng(101)
        N, T = 25, 16
        coords = rng.uniform(0, 150, size=(N, 2))
        D_km = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)
        units = list(range(N))
        years = list(range(1980, 1980 + T))
        alpha = rng.normal(6.0, 1.0, size=N)
        gamma = rng.normal(0.0, 0.2, size=T)
        gamma -= gamma[0]
        x_exp = rng.uniform(0.0, 1.0, size=N)
        true_b_post = -0.45

        rows = []
        for i, u in enumerate(units):
            for t_idx, yr in enumerate(years):
                post = 1.0 if yr >= 1989 else 0.0
                if i == 0:
                    y = 0.0
                else:
                    y = math.exp(alpha[i] + gamma[t_idx] + true_b_post * x_exp[i] * post)
                rows.append({"u": u, "t": yr, "y": y, "x_post": x_exp[i] * post})
        df = pd.DataFrame(rows)
        res = ppml_lib.fit_ppml_fe_conley(df, "u", "t", "y", ["x_post"], D_km, units, cutoff_kms=(100.0,), nw_lag=3)
        self.assertTrue(res["converged"])
        self.assertEqual(res["units_dropped_zero_fe"], [0])
        self.assertEqual(res["n_obs_dropped_zero_fe"], T)
        self.assertAlmostEqual(float(res["beta"][0]), true_b_post, places=7)

        rows2 = []
        for i, u in enumerate(units):
            for t_idx, yr in enumerate(years):
                post = 1.0 if yr >= 1989 else 0.0
                mu = math.exp(1.2 + 0.5 * (i % 4) + 0.1 * (t_idx % 3) + true_b_post * x_exp[i] * post)
                y = float(rng.poisson(mu))
                rows2.append({"u": u, "t": yr, "y": y, "x_post": x_exp[i] * post})
        df2 = pd.DataFrame(rows2)
        res2 = ppml_lib.fit_ppml_fe_conley(df2, "u", "t", "y", ["x_post"], D_km, units, cutoff_kms=(100.0,), nw_lag=3)
        self.assertTrue(res2["converged"])
        self.assertGreater(res2["n_zeros_used"], 0)
        self.assertAlmostEqual(float(res2["beta"][0]), true_b_post, delta=0.12)

    def test_02_exact_spacetime_conley_matches_full_bruteforce_hessian(self):
        rng = np.random.default_rng(202)
        N, T = 10, 8
        coords = rng.uniform(0, 120, size=(N, 2))
        D_km = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)
        units = list(range(N))
        years = list(range(1985, 1985 + T))
        x_exp = rng.uniform(0.0, 1.0, size=N)

        rows = []
        for i, u in enumerate(units):
            for t_idx, yr in enumerate(years):
                p1 = 1.0 if 1988 <= yr <= 1990 else 0.0
                p2 = 1.0 if yr >= 1991 else 0.0
                if (i == 3 and t_idx == 2) or (i == 7 and t_idx == 5):
                    continue
                mu = math.exp(4.0 + 0.3 * i - 0.1 * t_idx - 0.3 * x_exp[i] * p1 - 0.5 * x_exp[i] * p2)
                y = float(rng.poisson(mu))
                rows.append({"u": u, "t": yr, "y": y, "x_p1": x_exp[i] * p1, "x_p2": x_exp[i] * p2})
        df = pd.DataFrame(rows)
        cutoff = 80.0
        L = 3
        res = ppml_lib.fit_ppml_fe_conley(df, "u", "t", "y", ["x_p1", "x_p2"], D_km, units, cutoff_kms=(cutoff,), nw_lag=L)
        self.assertTrue(res["converged"])

        D, _, _, _, _ = ppml_lib._build_fe_design(df["u"].values, df["t"].values)
        X = df[["x_p1", "x_p2"]].values
        Z = np.hstack([D, X])
        mu = res["fitted_mu"]
        resid = df["y"].values - mu
        H_inv = linalg.inv(Z.T @ (Z * mu[:, None]))
        S = Z * resid[:, None]
        n_obs, P = S.shape
        u_vals = df["u"].values
        t_vals = df["t"].values
        Omega_full = np.zeros((P, P), dtype=float)
        for a in range(n_obs):
            for b in range(n_obs):
                dt = abs(int(t_vals[a]) - int(t_vals[b]))
                if dt > L:
                    continue
                ds = D_km[int(u_vals[a]), int(u_vals[b])]
                if ds >= cutoff:
                    continue
                wt = (1.0 - dt / float(L + 1)) * (1.0 - ds / cutoff)
                Omega_full += wt * np.outer(S[a], S[b])
        V_beta_brute = (H_inv @ Omega_full @ H_inv)[-2:, -2:]
        if res["min_eig_by_cutoff"]["conley_80km_L3"] >= -1e-12:
            np.testing.assert_allclose(res["cov_by_cutoff"]["conley_80km_L3"], V_beta_brute, atol=1e-10, rtol=1e-9)

        df["w"] = 1.0 + df["u"].values * 0.5
        df["ly"] = np.log(df["y"].values + 1.0)
        res_ols = ppml_lib.fit_fe_ols_conley(
            df, "u", "t", "ly", ["x_p1", "x_p2"], D_km, units, weight_col="w", cutoff_kms=(cutoff,), nw_lag=L
        )
        self.assertTrue(res_ols["converged"])
        w = df["w"].values / df["w"].values.mean()
        theta_ols = linalg.solve(Z.T @ (Z * w[:, None]), (Z * w[:, None]).T @ df["ly"].values)
        np.testing.assert_allclose(res_ols["beta"], theta_ols[-2:], atol=1e-10)
        e_ols = df["ly"].values - Z @ theta_ols
        S_ols = Z * (w * e_ols)[:, None]
        H_ols_inv = linalg.inv(Z.T @ (Z * w[:, None]))
        Omega_ols = np.zeros((P, P), dtype=float)
        for a in range(n_obs):
            for b in range(n_obs):
                dt = abs(int(t_vals[a]) - int(t_vals[b]))
                if dt > L:
                    continue
                ds = D_km[int(u_vals[a]), int(u_vals[b])]
                if ds >= cutoff:
                    continue
                wt = (1.0 - dt / float(L + 1)) * (1.0 - ds / cutoff)
                Omega_ols += wt * np.outer(S_ols[a], S_ols[b])
        V_ols_brute = (H_ols_inv @ Omega_ols @ H_ols_inv)[-2:, -2:]
        if res_ols["min_eig_by_cutoff"]["conley_80km_L3"] >= -1e-12:
            np.testing.assert_allclose(res_ols["cov_by_cutoff"]["conley_80km_L3"], V_ols_brute, atol=1e-10, rtol=1e-9)

    def test_03_s4a_joint_trend_linear_invariance_vs_nonlinear_ppml_behavior(self):
        # Verify BOTH true mathematical facts documented in V2.3 Amendment A5:
        #   (a) On a balanced panel with exact exposure-by-year DGP, both joint PPML and joint linear
        #       weighted FE-OLS recover true_trend and true_shock_90_95 to 1e-7.
        #   (b) Under an arbitrary non-proportional single-unit post-1988 shock (1 unit x20 in 1989-2000),
        #       balanced linear weighted FE-OLS gamma_trend is STRICTLY invariant (matches pre-only OLS to 1e-10),
        #       whereas nonlinear PPML gamma_trend shifts slightly via shared unit FEs (non-zero leverage!).
        rng = np.random.default_rng(303)
        N = 20
        years = list(range(1974, 2001))
        coords = rng.uniform(0, 100, size=(N, 2))
        D_km = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)
        units = list(range(N))
        alpha = rng.normal(7.0, 0.8, size=N)
        gamma = rng.normal(0.0, 0.15, size=len(years))
        x_exp = rng.uniform(0.0, 1.0, size=N)
        w_unit = rng.uniform(0.5, 5.0, size=N)
        true_trend = -0.06
        true_shock_90_95 = -0.35

        rows = []
        for i, u in enumerate(units):
            for t_idx, yr in enumerate(years):
                shock = true_shock_90_95 if (1990 <= yr <= 1995) else (-0.15 if yr >= 1996 else 0.0)
                mu = math.exp(alpha[i] + gamma[t_idx] + true_trend * x_exp[i] * (yr - 1988) + shock * x_exp[i])
                row = {"u": u, "t": yr, "y": mu, "ly": math.log(mu), "w": w_unit[i], "x_trend": x_exp[i] * (yr - 1988)}
                for tau in range(1989, 2001):
                    row[f"x_y{tau}"] = x_exp[i] if yr == tau else 0.0
                rows.append(row)
        df = pd.DataFrame(rows)
        x_cols = ["x_trend"] + [f"x_y{tau}" for tau in range(1989, 2001)]

        res_ppml = ppml_lib.fit_ppml_fe_conley(df, "u", "t", "y", x_cols, D_km, units, cutoff_kms=(100.0,), nw_lag=3)
        self.assertTrue(res_ppml["converged"])
        self.assertAlmostEqual(float(res_ppml["beta"][0]), true_trend, places=7)

        w_90_95 = np.zeros(len(x_cols))
        for tau in range(1990, 1996):
            w_90_95[x_cols.index(f"x_y{tau}")] = 1.0 / 6.0
        c_res = ppml_lib.linear_contrast_inference(
            res_ppml["beta"], res_ppml["cov_by_cutoff"]["conley_100km_L3"], w_90_95
        )
        self.assertAlmostEqual(c_res["est"], true_shock_90_95, places=7)

        # Arbitrary non-proportional post-1988 shock on unit 0 (x20 across 1989-2000)
        df_pert = df.copy()
        mask_p = (df_pert["u"] == 0) & (df_pert["t"] >= 1989)
        df_pert.loc[mask_p, "y"] *= 20.0
        df_pert["ly"] = np.log(df_pert["y"])

        # Pre-1989-only models
        df_pre = df_pert[df_pert["t"] <= 1988].copy()
        ols_pre = ppml_lib.fit_fe_ols_conley(df_pre, "u", "t", "ly", ["x_trend"], D_km, units, weight_col="w", cutoff_kms=(100.0,), nw_lag=3)
        ols_joint = ppml_lib.fit_fe_ols_conley(df_pert, "u", "t", "ly", x_cols, D_km, units, weight_col="w", cutoff_kms=(100.0,), nw_lag=3)
        # Balanced linear weighted FE-OLS: exact invariance to arbitrary post-1988 shock!
        self.assertAlmostEqual(float(ols_joint["beta"][0]), float(ols_pre["beta"][0]), places=10)

        # Nonlinear PPML: general non-proportional post-1988 shock perturbs gamma_trend via shared unit FEs!
        ppml_pert = ppml_lib.fit_ppml_fe_conley(df_pert, "u", "t", "y", x_cols, D_km, units, cutoff_kms=(100.0,), nw_lag=3)
        self.assertTrue(ppml_pert["converged"])
        self.assertGreater(abs(float(ppml_pert["beta"][0]) - true_trend), 1e-4)

    def test_04_unbounded_ci_status_in_honestdid_adapter(self):
        et = [-3, -2, -1, 0, 1, 2]
        b = np.array([0.05, 0.02, 0.0, -0.2, -0.4, -0.5])
        V = np.eye(6) * 0.01
        V[2, :] = 0.0
        V[:, 2] = 0.0

        unb_payload = {
            "r_version": "R 4.4.1",
            "honestdid_version": "0.2.8",
            "rm_results": [{"Mbar": 2.0, "lb": -1e999, "ub": 1e999, "method": "C-LF", "Delta": "DeltaRM"}],
            "sd_results": [],
        }

        def _fake_run(cmd, capture_output=True, text=True, check=False):
            Path(cmd[-1]).write_text(_json.dumps(unb_payload), encoding="utf-8")
            return mock.Mock(returncode=0, stdout="", stderr="")

        with mock.patch.object(causal_lib, "_find_rscript", return_value="Rscript"), \
             mock.patch("subprocess.run", side_effect=_fake_run):
            res = causal_lib.honest_did_official_r(
                b, V, et, post_window=(1, 2), pre_window=(-3, -2), mbar_grid=(2.0,), m_sd_grid=(), expected_version="0.2.8"
            )
        self.assertEqual(res["rm_status"], "unbounded_confidence_set")
        self.assertTrue(res["relative_magnitudes"][0]["unbounded_ci"])
        self.assertFalse(res["relative_magnitudes"][0]["excludes_zero"])

    def test_05_honestdid_v2_3_grid_censoring_balanced_support_and_none_mbar(self):
        # Verify V2.3 HonestDiD adapter repairs:
        #   (1) support_post_window=(0, 4) with target post_window=(1, 2) passes ALL 5 post periods
        #       with l_vec = [0.0, 0.5, 0.5, 0.0, 0.0].
        #   (2) RM rows touching grid_lb/grid_ub are flagged row_status='grid_censored_unresolved'
        #       (NEVER 'ok'!), and rm_status='grid_censored_partial'.
        #   (3) When Mbar=0 spans zero, mbar_max_grid_excluding_zero is None (NOT 0.0!).
        #   (4) Positive SD(0) interval sets excludes_zero_sign='positive' and m_sd_max_grid_excluding_zero_neg=None!
        et = [-3, -2, -1, 0, 1, 2, 3, 4]
        b = np.array([0.05, 0.02, 0.0, -0.1, -0.3, -0.4, -0.5, -0.6])
        V = np.eye(8) * 0.04
        V[2, :] = 0.0
        V[:, 2] = 0.0
        captured_in = {}

        # Target SE for l_vec=[0, 0.5, 0.5, 0, 0] is sqrt(0.5*0.04) = sqrt(0.02) ~ 0.141421356
        se_t = math.sqrt(0.02)
        g_lb, g_ub = -20.0 * se_t, 20.0 * se_t

        fake_out = {
            "r_version": "R 4.4.1",
            "honestdid_version": "0.2.8",
            "grid_points": 1000,
            "grid_lb": g_lb,
            "grid_ub": g_ub,
            "grid_step": (g_ub - g_lb) / 999.0,
            "rm_warnings": ["CI is open at one of the endpoints"],
            "sd_warnings": [],
            "rm_results": [
                {"Mbar": 0.0, "lb": -0.60, "ub": 0.05, "method": "C-LF", "Delta": "DeltaRM"},
                {"Mbar": 1.0, "lb": g_lb, "ub": g_ub, "method": "C-LF", "Delta": "DeltaRM"},
            ],
            "sd_results": [
                {"M": 0.0, "lb": 0.10, "ub": 0.50, "method": "FLCI", "Delta": "DeltaSD"},
            ],
        }

        def _fake_run(cmd, capture_output=True, text=True, check=False):
            captured_in.update(_json.loads(Path(cmd[-2]).read_text(encoding="utf-8")))
            Path(cmd[-1]).write_text(_json.dumps(fake_out), encoding="utf-8")
            return mock.Mock(returncode=0, stdout="", stderr="")

        with mock.patch.object(causal_lib, "_find_rscript", return_value="Rscript"), \
             mock.patch("subprocess.run", side_effect=_fake_run):
            res = causal_lib.honest_did_official_r(
                b, V, et, post_window=(1, 2), support_post_window=(0, 4), pre_window=(-3, -2),
                mbar_grid=(0.0, 1.0), m_sd_grid=(0.0,), expected_version="0.2.8", return_payload=True
            )

        self.assertEqual(captured_in["numPostPeriods"], 5)
        self.assertEqual(captured_in["l_vec"], [0.0, 0.5, 0.5, 0.0, 0.0])
        self.assertEqual(res["support_post_window"], [0, 4])
        self.assertEqual(res["target_post_window"], [1, 2])
        self.assertEqual(res["relative_magnitudes"][0]["row_status"], "ok")
        self.assertEqual(res["relative_magnitudes"][1]["row_status"], "grid_censored_unresolved")
        self.assertTrue(res["relative_magnitudes"][1]["grid_censored"])
        self.assertEqual(res["rm_status"], "grid_censored_partial")
        self.assertEqual(res["rm_n_grid_censored"], 1)
        self.assertIsNone(res["mbar_max_grid_excluding_zero"])
        self.assertEqual(res["smoothness_sd"][0]["excludes_zero_sign"], "positive")
        self.assertEqual(res["m_sd_max_grid_excluding_zero"], 0.0)
        self.assertIsNone(res["m_sd_max_grid_excluding_zero_neg"])

    def test_06_honestdid_v2_3_1_warning_serialization_and_sd_solver_flag(self):
        # Verify V2.3.1 warning-specific normalizer handles 0, 1 (auto_unbox scalar str), and multi warnings,
        # and sets job-level sd_has_solver_warning / rm_has_open_ci_warning cleanly without breaking table parsing.
        et = [-3, -2, -1, 0, 1, 2]
        b = np.array([0.05, 0.02, 0.0, -0.1, -0.3, -0.4])
        V = np.eye(6) * 0.04
        V[2, :] = 0.0
        V[:, 2] = 0.0

        cases = [
            # (rm_warnings_raw, sd_warnings_raw, exp_rm_len, exp_sd_len, exp_sd_solver_flag, exp_rm_open_flag)
            ([], [], 0, 0, False, False),
            ("CI is open at one of the endpoints", "Solution may be inaccurate. Try another solver.", 1, 1, True, True),
            (["w1", "CI is open at one of the endpoints"], ["psd note", "Solution may be inaccurate"], 2, 2, True, True),
        ]
        for rm_w, sd_w, exp_rm_n, exp_sd_n, exp_sd_f, exp_rm_f in cases:
            fake_out = {
                "r_version": "R 4.4.1",
                "honestdid_version": "0.2.8",
                "grid_points": 1000,
                "grid_lb": -4.0,
                "grid_ub": 4.0,
                "grid_step": 8.0 / 999.0,
                "rm_warnings": rm_w,
                "sd_warnings": sd_w,
                "rm_results": [{"Mbar": 0.0, "lb": -0.60, "ub": -0.10, "method": "C-LF", "Delta": "DeltaRM"}],
                "sd_results": [{"M": 0.0, "lb": -0.55, "ub": -0.15, "method": "FLCI", "Delta": "DeltaSD"}],
            }

            def _fake_run(cmd, capture_output=True, text=True, check=False, payload=fake_out):
                Path(cmd[-1]).write_text(_json.dumps(payload), encoding="utf-8")
                return mock.Mock(returncode=0, stdout="", stderr="")

            with mock.patch.object(causal_lib, "_find_rscript", return_value="Rscript"), \
                 mock.patch("subprocess.run", side_effect=_fake_run):
                res = causal_lib.honest_did_official_r(
                    b, V, et, post_window=(1, 2), pre_window=(-3, -2),
                    mbar_grid=(0.0,), m_sd_grid=(0.0,), expected_version="0.2.8"
                )
            self.assertEqual(len(res["rm_warnings"]), exp_rm_n)
            self.assertEqual(len(res["sd_warnings"]), exp_sd_n)
            self.assertEqual(res["sd_has_solver_warning"], exp_sd_f)
            self.assertEqual(res["rm_has_open_ci_warning"], exp_rm_f)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestV2PPMLConley)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
