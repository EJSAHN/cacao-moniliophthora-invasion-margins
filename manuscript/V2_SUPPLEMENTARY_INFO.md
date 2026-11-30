# Supplementary Information — Project 10 (V2.3.1 Submission Archive)

**Companion to:** *Post-Invasion Cacao Production and Harvested-Area Trajectories in the Americas, with Limited Spread-Timing Evidence from Bahia, Brazil* (Ezekiel Ahn, Seunghyun Lim, Insuck Baek, Moon S. Kim, Sunchung Park, Lyndel W. Meinhardt).

*Note on reproducibility:* All numeric entries in Tables S1–S11 below are generated programmatically from the archived JSON and CSV outputs (`code/v2_16_v2_3_1_reconcile.py`) and verified cell-by-cell by `code/v2_14_verify_manuscript_and_pack.py`. Original unmodified V2.2 outputs remain preserved in `results/v2/v2_2_preserved/`.

---

## S1. Frozen Protocol Hash-Seal, Dated Amendments, Software Verification & Unit-Test Audit

- **Frozen Pre-Execution Protocol (Unchanged):** `protocol/V2_PRE_EXECUTION_ANALYSIS_PLAN.md` (Version 2.2), SHA-256 `e0b2e281de19a10ee9b9c9ddbeb3b96eccc6c7ec87b3e41c210ad02af1686986`. Locally hash-sealed prior to final estimation (`protocol/V2_FROZEN_PROTOCOL_RECEIPT.json`; `V2_FOUNDATION_PACK_10_cacao.zip`, `5.748 MB`, `48` entries, SHA-256 `881dd0df553a5d0b169aded5665ec7f9cd10dd769d9323336ab55136109e3517`); **without** external pre-registration.
- **Preserved Original Outputs:** Unmodified V2.2 outputs are preserved in `results/v2/v2_2_preserved/` (`v2_pillar1_bahia_results.json`, `v2_pillar2_global_results.json`, `v2_auxiliary_and_scenarios_results.json`). Neither designated primary estimand (`P1-Primary` or `P2-Primary`) was altered.
- **Dated Bounded Amendments (`protocol/V2_3_AMENDMENT_LOG.md`):**
  - `A1` (`HonestDiD 0.2.8`): Retained full 16-period post-support (`support_post_window = [0, 15]`, zero weight on post-target horizons) across all 14 balanced Pillar 2 contrasts; logged explicit $\pm 20\,\text{SE}$ grid limits (`gridPoints = 1000`); flagged all `102` boundary-touching RM rows across all 33 jobs as `grid_censored_unresolved`; separated `None` (spans zero at $\bar{M}=0$ / $M=0$) from `0.0` and separated negative vs positive zero exclusion; fixed singleton R-warning JSON unboxing (`I(unique(...))` + `_as_str_list`) and stamped job-level `sd_has_solver_warning` (`33/33` jobs carry CVXR/solver accuracy warnings; see Table S5).
  - `A2` (Global Inference & Figures): Unified **all 43/43 balanced Pillar 2 summaries** to canonical **stratified** Webb 6-point WCB ($B = 4,999$; legacy pooled V2.2 values archived under `p_wcb_pooled_v2_2_legacy`), expanded all 15 LOTO runs to `5,000` Fisher RI permutations uniformly, renamed event-study CI columns to `*_tdf` with explicit `df_t = K(h)-1`, and rebuilt Figures 1–4 and Figure S1 at actual 7.0-inch journal width with `>= 8 pt` printed typography (PNG + vector PDF).
  - `A3` (Guatemala Sensitivity): Added post-execution 4-baseline sensitivity (5,000 RI permutations each, averaging log production symmetrically across all countries) for Guatemala's abrupt 2000→2001 FAOSTAT production jump (`2,336 t → 6,840.2 t` at fixed `4,550 ha`; cause unverified).
  - `A4` (Stacked 3-Way FE DDD): Separated available-crop controls (`12` controls) from strictly matched both-crops country-years (`10` controls requiring simultaneous cacao, coffee, and banana) and disclosed DDD pre-trend Wald $P$-values and Peru exclusion composition.
  - `A5` (`P1-S4a` & P1 Covariance): Accurately named the frozen joint model **Joint Full-Panel Trend-Adjusted PPML** (`pre-1989-only = -0.035661` vs `joint = -0.035268`, diff `+0.000393`), archived P1 dynamic joint covariances in `results/v2/p1_dynamic_joint_covs.npz`, and programmatically synced all 200-shift summary statistics.
  - `A6` (Manuscript, References & Standalone Packaging): Rewrote main text for *Phytopathology* submission (`<= 250`-word Abstract, moved Ghana exploratory analysis to SI Table S10 & Figure S1, verified primary references including Leite et al. 2023 / Embrapa ComTec 166, CacaoNet Fifth Update October 2024, and Albright et al. 2026 PNAS + Zenodo 22032339, added required back-matter sections, included open IBGE geometry `ba_417_municipios_ibge_v3.geojson.gz` + `README_REPRODUCE.md`, and verified standalone unpack reproduction of all 5 figures).
- **Official CRAN `HonestDiD 0.2.8` Runtime:** `R version 4.4.1 (2024-06-14 ucrt)`, `x86_64-w64-mingw32`, `HonestDiD 0.2.8`, solvers `Rglpk 0.6.5.1`, `CVXR 1.8.2`, `TruncatedNormal 2.3`, `highs 1.12.0.3`, `clarabel 0.11.2`, `lpSolveAPI 5.5.2.0.17.15`, `gridPoints = 1000`.
- **Automated Unit Tests:**
  1. `tests/test_estimators.py`: `14/14` PASS (author environment; unbinned CS, SA-IW, stacked DDD, nullspace Wald guard, ASCM fixed-weight guard, HonestDiD adapter edge guards).
  2. `tests/test_v2_ppml_conley.py`: **`6/6` PASS** (`0.70s`, full-Hessian PPML, exact Schur-complement Space–Time Conley match to `1e-10`, linear invariance vs nonlinear PPML shared-FE perturbation, unbounded CI guard, V2.3 balanced-support/grid-censoring/`None`-vs-`0.0` guards, and V2.3.1 0/1/multi warning-unboxing + `sd_has_solver_warning` guards).

---

## S2. Complete Pillar 2 Tables (Global 57-Country FAOSTAT Analysis)

### Table S1. Complete 18-Country Treated Eligibility, Right-Censoring, and Comparator-Crop Support Schedule
Source: `data/v2/v2_global_treated_eligibility_and_support.csv` & `data/v2/v2_registry_evidence_table.csv`.

| Country | Agent | $t_0$ (`t0_alt`) | 5-Yr Pre Mean (t) | Full Pre Max (t) | `Mon7` | `Mon8` | `Core15` | Max Post $h$ (2024) | Coffee Complete | Banana Complete | Strict 2-Crop |
|---|---|---:|---:|---:|:---:|:---:|:---:|---:|:---:|:---:|:---:|
| Costa Rica | *M. roreri* | 1978 (1979) | 6,535.4 | 12,600.0 | Yes | Yes | Yes | 15 | Yes | Yes | Yes |
| Peru | *M. roreri* | 1988 (1989) | 9,168.2 | 14,080.0 | Yes | Yes | Yes | 15 | Yes | **No** | **No** |
| Brazil | *M. perniciosa* (Bahia) | 1989 (1989) | 384,680.0 | 459,477.0 | Yes | Yes | Yes | 15 | Yes | Yes | Yes |
| Honduras | *M. roreri* | 1997 (1997) | 2,891.2 | 3,656.0 | Yes | Yes | Yes | 15 | Yes | Yes | Yes |
| Guatemala | *M. roreri* | 2002 (2002) | 3,262.6 | 6,840.2 | Yes | Yes | Yes | 15 | Yes | Yes | Yes |
| Mexico | *M. roreri* | 2005 (2005) | 42,983.6 | 59,128.0 | Yes | Yes | Yes | 15 | Yes | Yes | Yes |
| Bolivia | *M. roreri* | 2012 (2012) | 4,596.7 | 4,745.0 | Yes | Yes | Yes | **12** (rc 13–15) | Yes | Yes | Yes |
| Jamaica | *M. roreri* | 2016 (2016) | 936.0 | 3,186.0 | No | Yes | Yes | **8** (rc 9–15) | Yes | Yes | Yes |
| Nicaragua | *M. roreri* | 1980 (1979) | 572.8 | 626.0 | No | No | Yes | 15 | Yes | Yes | Yes |
| Belize | *M. roreri* | 2004 (2004) | 29.8 | 167.0 | No | No | Yes | 15 | **No** | Yes | **No** |
| Saint Lucia | *M. perniciosa* | 2006 (2006) | 43.1 | 300.0 | No | No | Yes | 15 | **No** | Yes | **No** |
| El Salvador | *M. roreri* | 2009 (2006) | 177.0 | 483.0 | No | No | Yes | 15 | Yes | **No** | **No** |
| Malaysia | *C. cramerella* | 1980 (1986) | 19,191.4 | 28,515.0 | No | No | Yes | 15 | Yes | Yes | Yes |
| Côte d'Ivoire | *P. megakarya* | 1993 (2003) | 799,583.2 | 832,177.0 | No | No | Yes | 15 | Yes | Yes | Yes |
| Papua New Guinea | *C. cramerella* | 2006 (2006) | 42,080.0 | 47,800.0 | No | No | Yes | 15 | Yes | Yes | Yes |
| Togo | *P. megakarya* (split caveat) | 1982 (1982) | 14,380.0 | 29,000.0 | No | No | No | 15 | Yes | Yes | Yes |
| Ghana | *P. megakarya* (split caveat) | 1985 (1985) | 212,200.0 | 580,500.0 | No | No | No | 15 | Yes | Yes | Yes |
| Indonesia | *C. cramerella* (boom caveat) | 1991 (1993) | 83,343.4 | 142,347.0 | No | No | No | 15 | Yes | Yes | Yes |

### Table S2. Complete 7-Tier Control-Pool Sensitivity Matrix Across `Mon_Pre5Mean1k_7`, `Mon_PreMax1k_8`, and `All_Invaded_18`
Source: `results/v2/v2_pillar2_global_results.json` (`P2_S3_Control_Pool_Matrix_7Tiers`).

| Control Pool ($N_{\text{ctrl}}$) | `Mon_Pre5Mean1k_7` ATT (%) [Strat. WCB / RI2] | `Mon_PreMax1k_8` ATT (%) [Strat. WCB / RI2] | `All_Invaded_18` ATT (%) [Strat. WCB / RI2] |
|---|---:|---:|---:|
| `C1_primary_12` (12) | $-0.5159$ ($-40.3\%$) [0.0456 / 0.1024] | $-0.5655$ ($-43.2\%$) [0.0256 / 0.0612] | $-0.2117$ ($-19.1\%$) [0.3364 / 0.3417] |
| `C0_all_23` (23) | $-0.4237$ ($-34.5\%$) [0.0714 / 0.1428] | $-0.4932$ ($-38.9\%$) [0.0386 / 0.0716] | $-0.1591$ ($-14.7\%$) [0.4138 / 0.4219] |
| `C1_plus_DR_13` (13) | $-0.4974$ ($-39.2\%$) [0.0454 / 0.0996] | $-0.5477$ ($-42.2\%$) [0.0234 / 0.0684] | $-0.2057$ ($-18.6\%$) [0.3336 / 0.3475] |
| `C2_raw_sovereign_zerowar_9` (9) | $-0.4277$ ($-34.8\%$) [0.0952 / 0.1068] | $-0.4730$ ($-37.7\%$) [0.0498 / 0.0720] | $-0.1424$ ($-13.3\%$) [0.4916 / 0.5211] |
| `C2_territorial_zerowar_8` (8) | $-0.4066$ ($-33.4\%$) [0.1412 / 0.1300] | $-0.4512$ ($-36.3\%$) [0.0782 / 0.0840] | $-0.1125$ ($-10.6\%$) [0.6068 / 0.6377] |
| `C3_raw_sovereign_conflict_free_4` (4) | $-0.4321$ ($-35.1\%$) [0.1904 / 0.1876] | $-0.5037$ ($-39.6\%$) [0.1068 / 0.1100] | $-0.1345$ ($-12.6\%$) [0.6380 / 0.6437] |
| `C3_territorial_conflict_free_3` (3) | $-0.3771$ ($-31.4\%$) [0.3874 / 0.2945] | $-0.4557$ ($-36.6\%$) [0.2470 / 0.1806] | $-0.0522$ ($-5.1\%$) [0.8734 / 0.8680] |

### Table S3. Complete Leave-One-Treated-Country-Out (`LOTO`) Results at Full 5,000 Fisher RI Permutations (Canonical Stratified WCB & Exact $t(\text{df})$ CIs)
Source: `results/v2/p2_primary_loto_7.csv` & `results/v2/p2_s1_mon8_loto.csv`. Dropping Jamaica from `Mon_PreMax1k_8` reproduces `P2-Primary` identically (`-0.5159`, RI `0.1024`, MC SE `0.0043`).

| Dropped Country | `Mon7` $\text{ATT}(1\text{–}15)$ (%) | SE | 95% $t_5$ CI | Strat. WCB $P$ | RI 2s $P$ (MC SE) | `Mon7` $\text{ATT}_{\text{bal}}(1\text{–}12)$ [Strat. WCB] | `Mon8` $\text{ATT}(1\text{–}15)$ (%) [95% $t_6$ CI; RI 2s $P$] |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bolivia | $-0.5661$ ($-43.2\%$) | 0.2619 | $[-1.239, +0.107]$ | 0.0498 | 0.1088 (0.0044) | $-0.5083$ [0.0404] | $-0.6185$ ($-46.1\%$) [$[-1.233, -0.004]$; 0.0612] |
| Brazil | $-0.4968$ ($-39.2\%$) | 0.2602 | $[-1.166, +0.172]$ | 0.0932 | 0.1452 (0.0050) | $-0.4297$ [0.0828] | $-0.5548$ ($-42.6\%$) [$[-1.177, +0.068]$; 0.0878] |
| Costa Rica | $-0.3745$ ($-31.2\%$) | 0.2203 | $[-0.941, +0.192]$ | 0.1032 | 0.2685 (0.0063) | $-0.3184$ [0.0850] | $-0.4402$ ($-35.6\%$) [$[-0.979, +0.099]$; 0.1688] |
| Guatemala | $-0.5779$ ($-43.9\%$) | 0.2579 | $[-1.241, +0.085]$ | 0.0376 | 0.0994 (0.0042) | $-0.4962$ [0.0428] | $-0.6319$ ($-46.8\%$) [$[-1.242, -0.022]$; 0.0562] |
| Honduras | $-0.4728$ ($-37.7\%$) | 0.2608 | $[-1.143, +0.198]$ | 0.0960 | 0.1552 (0.0051) | $-0.4146$ [0.0850] | $-0.5293$ ($-41.1\%$) [$[-1.150, +0.091]$; 0.0902] |
| Mexico | $-0.4916$ ($-38.8\%$) | 0.2650 | $[-1.173, +0.190]$ | 0.0932 | 0.1620 (0.0052) | $-0.4222$ [0.0838] | $-0.5489$ ($-42.2\%$) [$[-1.178, +0.081]$; 0.1058] |
| Peru | $-0.6317$ ($-46.8\%$) | 0.2133 | $[-1.180, -0.083]$ | 0.0088 | 0.0498 (0.0031) | $-0.5296$ [0.0150] | $-0.6844$ ($-49.6\%$) [$[-1.195, -0.174]$; 0.0270] |
| Jamaica (`Mon8` only) | — | — | — | — | — | — | $-0.5159$ ($-40.3\%$) [$[-1.090, +0.058]$; 0.1024] |

### Table S4. Fixed-Availability Comparator DDD Suite (`CS`) & Strict-Both-Crops vs Available-Crop Stacked 3-Way FE DDD
Source: `results/v2/v2_pillar2_global_results.json` (`P2_S4_Fixed_Availability_DDD_Suite` & `P2_S5_Alternative_Estimators`). Dropping Peru from raw `Mon_Pre5Mean1k_7` production alone already moves ATT from $-40.3\%$ to $-46.8\%$ (Table S3), so part of the $-40.3\% \rightarrow -50.7\%$ shift reflects sample composition (Peru lacks FAOSTAT banana) rather than comparator-crop differencing alone. Strict 2-crop DDD also shows strong pre-trend rejection (`CS` Wald $P = 1.33 \times 10^{-5}$; strict stacked DDD $P = 5.25 \times 10^{-5}$).

| DDD Specification | `Mon_Pre5Mean1k_7` ATT (%) [WCB/CR3J $P$ / RI2] (`N_tr`, `N_ctrl`) | `Mon_PreMax1k_8` ATT (%) [WCB/CR3J $P$ / RI2] (`N_tr`, `N_ctrl`) | `All_Invaded_18` ATT (%) [WCB / RI2] (`N_tr`, `N_ctrl`) |
|---|---:|---:|---:|
| `CS DDD_strict_2crop_prod` | $-0.7078$ ($-50.7\%$) [0.0002 / 0.0282] (6, 9–10) | $-0.7626$ ($-53.4\%$) [0.0008 / 0.0114] (7, 9–10) | $-0.3370$ ($-28.6\%$) [0.1250 / 0.1578] (14, 9–10) |
| `CS DDD_coffee_only_full_prod` | $-0.7322$ ($-51.9\%$) [0.0134 / 0.0330] (7, 11) | $-0.7750$ ($-53.9\%$) [0.0078 / 0.0244] (8, 11) | $-0.3670$ ($-30.7\%$) [0.1022 / 0.1420] (16, 11) |
| `CS DDD_coffee_on_common_2crop_prod` | $-0.8151$ ($-55.7\%$) [0.0044 / 0.0268] (6, 9–10) | $-0.8587$ ($-57.6\%$) [0.0020 / 0.0166] (7, 9–10) | $-0.4449$ ($-35.9\%$) [0.0428 / 0.0940] (14, 9–10) |
| `CS DDD_banana_only_full_prod` | $-0.6320$ ($-46.8\%$) [0.0022 / 0.0626] (6, 10–11) | $-0.6958$ ($-50.1\%$) [0.0024 / 0.0278] (7, 10–11) | $-0.2549$ ($-22.5\%$) [0.2464 / 0.2963] (16, 10–11) |
| `CS DDD_banana_on_common_2crop_prod` | $-0.6005$ ($-45.1\%$) [0.0026 / 0.0752] (6, 9–10) | $-0.6665$ ($-48.6\%$) [0.0038 / 0.0300] (7, 9–10) | $-0.2291$ ($-20.5\%$) [0.3820 / 0.3851] (14, 9–10) |
| `CS DDD_composite_legacy_prod` | $-0.6703$ ($-48.8\%$) [0.0038 / 0.0444] (7, 12) | $-0.7197$ ($-51.3\%$) [0.0018 / 0.0264] (8, 12) | $-0.2673$ ($-23.5\%$) [0.2316 / 0.2929] (18, 12) |
| **Stacked 3-Way FE DDD (strict both-crops)** | **$-0.7030$ ($-50.5\%$) [CR3J $P=0.0097$, pre $P=5.25e-05$] (6, 10)** | **$-0.7581$ ($-53.1\%$) [CR3J $P=0.0045$, pre $P=0.194$] (7, 10)** | — |
| Stacked 3-Way FE DDD (available control crops) | $-0.7468$ ($-52.6\%$) [CR3J $P=0.0129$, pre $P=9.93e-06$] (6, 12) | $-0.8016$ ($-55.1\%$) [CR3J $P=0.0062$, pre $P=0.054$] (7, 12) | — |
| `CS DDD_strict_2crop_yield_recomp` | $-0.2486$ ($-22.0\%$) [0.2130 / 0.3309] (6, 9–10) | $-0.2570$ ($-22.7\%$) [0.1706 / 0.2939] (7, 9–10) | $-0.1562$ ($-14.5\%$) [0.2100 / 0.3353] (14, 9–10) |
| `CS DDD_coffee_only_yield_recomp` | $-0.1571$ ($-14.5\%$) [0.4176 / 0.5215] (7, 11) | $-0.1666$ ($-15.3\%$) [0.3586 / 0.4843] (8, 11) | $-0.0504$ ($-4.9\%$) [0.7316 / 0.7978] (16, 11) |
| `CS DDD_banana_only_yield_recomp` | $-0.3236$ ($-27.6\%$) [0.2194 / 0.2871] (6, 10–11) | $-0.3279$ ($-28.0\%$) [0.1902 / 0.2460] (7, 10–11) | $-0.3075$ ($-26.5\%$) [0.0666 / 0.0638] (16, 10–11) |

### Table S5. Complete V2.2-to-V2.3.1 Official CRAN `HonestDiD 0.2.8` Reconciliation Across All 33 Jobs
Source: `results/v2/v2_3_honestdid_payloads_and_rerun.json`. All 14 balanced Pillar 2 contrasts retain full `post = 16` (`support_post_window = [0, 15]`, zero weight on post-target horizons). All `102` RM grid-boundary rows are flagged `grid_censored_unresolved`. Job-level `SD Solver Warn?` flags CVXR/solver numerical accuracy warnings (`33/33` jobs; because `createSensitivityResults` captures warnings across the 5-$M$ call collectively, warning presence denotes numerical caution rather than proven inaccuracy of any specific endpoint; none of the main conclusions rely on SD bounds alone).

| Job | `num_post` (V2.2→V2.3) | `RM` Censored (`/7`) | `RM max_neg` | `SD max_neg` | V2.2 $\bar{M}=0$ CI | V2.3 $\bar{M}=0$ CI | RM Open Warn / SD Solver Warn |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `All_Invaded_18_log_cacao_prod_1_15` | 16→16 | 1/7 | `None` | `None` | $[-0.623, +0.193]$ | $[-0.623, +0.193]$ | No / Yes |
| `All_Invaded_18_log_cacao_prod_bal_1_8` | **9→16** | 1/7 | `None` | `None` | $[-0.449, +0.122]$ | **$[-0.443, +0.116]$** | No / Yes |
| `Core_Documented_15_log_cacao_prod_1_15` | 16→16 | 2/7 | `None` | 0.0 | $[-0.723, +0.081]$ | $[-0.723, +0.081]$ | No / Yes |
| `Core_Documented_15_log_cacao_prod_bal_1_8` | **9→16** | 1/7 | `None` | 0.0 | $[-0.538, +0.052]$ | $[-0.538, +0.052]$ | No / Yes |
| `Mon_Pre5Mean1k_7_DDD_banana_only_full_prod_1_15` | 16→16 | 4/7 | 0.0 | 0.005 | $[-1.024, -0.241]$ | $[-1.024, -0.241]$ | Yes / Yes |
| `Mon_Pre5Mean1k_7_DDD_banana_only_full_prod_bal_1_12` | **13→16** | 4/7 | 0.0 | 0.005 | $[-0.865, -0.170]$ | $[-0.865, -0.170]$ | Yes / Yes |
| `Mon_Pre5Mean1k_7_DDD_coffee_only_full_prod_1_15` | 16→16 | 4/7 | 0.0 | `None` | $[-1.224, -0.241]$ | $[-1.224, -0.241]$ | Yes / Yes |
| `Mon_Pre5Mean1k_7_DDD_coffee_only_full_prod_bal_1_12` | **13→16** | 4/7 | 0.0 | `None` | $[-1.011, -0.154]$ | $[-1.011, -0.154]$ | Yes / Yes |
| `Mon_Pre5Mean1k_7_DDD_strict_2crop_prod_1_15` | 16→16 | 5/7 | 0.0 | 0.0 | $[-1.042, -0.379]$ | $[-1.042, -0.379]$ | Yes / Yes |
| `Mon_Pre5Mean1k_7_DDD_strict_2crop_prod_bal_1_12` | **13→16** | 5/7 | 0.0 | `None` | $[-0.871, -0.282]$ | $[-0.871, -0.282]$ | Yes / Yes |
| `Mon_PreMax1k_8_DDD_banana_only_full_prod_1_15` | 16→16 | 3/7 | 0.0 | 0.01 | $[-1.089, -0.303]$ | $[-1.089, -0.303]$ | Yes / Yes |
| `Mon_PreMax1k_8_DDD_banana_only_full_prod_bal_1_8` | **9→16** | 2/7 | 0.0 | 0.02 | $[-0.821, -0.066]$ | $[-0.821, -0.066]$ | Yes / Yes |
| `Mon_PreMax1k_8_DDD_coffee_only_full_prod_1_15` | 16→16 | 4/7 | 0.0 | `None` | $[-1.240, -0.309]$ | $[-1.240, -0.309]$ | Yes / Yes |
| `Mon_PreMax1k_8_DDD_coffee_only_full_prod_bal_1_8` | **9→16** | 3/7 | 0.0 | `None` | $[-0.778, -0.090]$ | **$[-0.771, -0.097]$** | Yes / Yes |
| `Mon_PreMax1k_8_DDD_strict_2crop_prod_1_15` | 16→16 | 5/7 | 0.0 | 0.005 | $[-1.092, -0.436]$ | $[-1.092, -0.436]$ | Yes / Yes |
| `Mon_PreMax1k_8_DDD_strict_2crop_prod_bal_1_8` | **9→16** | 3/7 | 0.0 | 0.01 | $[-0.775, -0.146]$ | $[-0.775, -0.146]$ | Yes / Yes |
| `Mon_PreMax1k_8_log_cacao_prod_1_15` | 16→16 | 3/7 | 0.0 | 0.0 | $[-1.005, -0.133]$ | $[-1.005, -0.133]$ | Yes / Yes |
| `Mon_PreMax1k_8_log_cacao_prod_bal_1_8` | **9→16** | 2/7 | 0.0 | 0.0 | $[-0.730, -0.072]$ | $[-0.730, -0.072]$ | Yes / Yes |
| `Moniliophthora_All_12_log_cacao_prod_1_15` | 16→16 | 3/7 | 0.0 | 0.0 | $[-0.872, -0.123]$ | $[-0.872, -0.123]$ | No / Yes |
| `Moniliophthora_All_12_log_cacao_prod_bal_1_8` | **9→16** | 3/7 | 0.0 | 0.005 | $[-0.655, -0.124]$ | $[-0.655, -0.124]$ | No / Yes |
| `P1_all89_olsw_1990_00` | 12→12 | 4/7 | `None` | `None` | $[-0.962, +0.070]$ | $[-0.962, +0.070]$ | No / Yes |
| `P1_all89_olsw_1990_95` | 7→7 | 3/7 | 0.0 | 0.005 | $[-1.134, -0.091]$ | $[-1.134, -0.091]$ | No / Yes |
| `P1_inmap36_olsw_1990_00` | 12→12 | 4/7 | `None` | `None` | $[-0.589, +0.261]$ | $[-0.589, +0.261]$ | No / Yes |
| `P1_inmap36_olsw_1990_95` | 7→7 | 3/7 | `None` | `None` | $[-0.293, +0.427]$ | $[-0.293, +0.427]$ | No / Yes |
| `P1_inmap36_ppml_1990_95_supp` | 7→7 | 2/7 | `None` | `None` | $[-0.149, +0.448]$ | $[-0.149, +0.448]$ | No / Yes |
| `P2_Primary_log_cacao_area_matched_1_15` | 16→16 | 1/7 | 0.0 | 0.0 | $[-0.826, -0.029]$ | $[-0.826, -0.029]$ | Yes / Yes |
| `P2_Primary_log_cacao_area_matched_bal_1_12` | **13→16** | 1/7 | 0.0 | 0.0 | $[-0.743, -0.054]$ | **$[-0.743, -0.061]$** | Yes / Yes |
| `P2_Primary_log_cacao_prod_PRIMARY_1_15` | 16→16 | 3/7 | 0.0 | 0.0 | $[-0.973, -0.061]$ | $[-0.973, -0.061]$ | Yes / Yes |
| `P2_Primary_log_cacao_prod_PRIMARY_bal_1_12` | **13→16** | 3/7 | 0.0 | 0.0 | $[-0.835, -0.059]$ | **$[-0.827, -0.067]$** | Yes / Yes |
| `P2_Primary_log_cacao_yield_official_FAO_1_15` | 16→16 | 4/7 | `None` | `None` (`+0.005`) | $[-0.361, +0.173]$ | $[-0.361, +0.173]$ | Yes / Yes |
| `P2_Primary_log_cacao_yield_official_FAO_bal_1_12` | **13→16** | 4/7 | `None` | `None` (`+0.005`) | $[-0.290, +0.199]$ | $[-0.290, +0.199]$ | Yes / Yes |
| `P2_Primary_log_cacao_yield_recomp_matched_1_15` | 16→16 | 4/7 | `None` | `None` (`+0.005`) | $[-0.361, +0.173]$ | $[-0.361, +0.173]$ | Yes / Yes |
| `P2_Primary_log_cacao_yield_recomp_matched_bal_1_12` | **13→16** | 4/7 | `None` | `None` (`+0.005`) | $[-0.290, +0.199]$ | $[-0.290, +0.199]$ | Yes / Yes |

### Table S6. Complete All-43 Unified Stratified vs Legacy Pooled Webb WCB Reconciliation & Guatemala 1997–2005 FAOSTAT Series
Source: `results/v2/v2_3_python_amendments.json`.

**Panel A — All 43 Balanced Pillar 2 Specifications Unified to Canonical Stratified Webb WCB ($B = 4,999$):**

| Specification | Bal. Window | `ATT(1–15)` Strat. WCB $P$ | Legacy V2.2 Pooled WCB $P$ | **Canonical V2.3.1 Strat. WCB $P$** |
|---|---:|---:|---:|---:|
| `P2_Primary_log_cacao_prod_PRIMARY` | 1-12 | 0.0456 | 0.0346 | **0.0408** |
| `P2_Primary_log_cacao_area_matched` | 1-12 | 0.0678 | 0.0392 | **0.0520** |
| `P2_Primary_log_cacao_yield_recomp_matched` | 1-12 | 0.4966 | 0.7232 | **0.7132** |
| `P2_Primary_log_cacao_yield_official_FAO` | 1-12 | 0.4966 | 0.7238 | **0.7142** |
| `Mon_PreMax1k_8_log_cacao_prod` | 1-8 | 0.0256 | 0.0272 | **0.0376** |
| `Mon_PreMax1k_8_log_cacao_area` | 1-8 | 0.0434 | 0.0166 | **0.0262** |
| `Mon_PreMax1k_8_log_cacao_yield_recomp` | 1-8 | 0.4192 | 0.8774 | **0.8746** |
| `Moniliophthora_All_12_log_cacao_prod` | 1-8 | 0.0202 | 0.0106 | **0.0110** |
| `Moniliophthora_All_12_log_cacao_area` | 1-8 | 0.1110 | 0.0118 | **0.0136** |
| `Moniliophthora_All_12_log_cacao_yield_recomp` | 1-8 | 0.2804 | 0.9076 | **0.9054** |
| `Core_Documented_15_log_cacao_prod` | 1-8 | 0.1438 | 0.1286 | **0.1290** |
| `Core_Documented_15_log_cacao_area` | 1-8 | 0.3976 | 0.1192 | **0.1192** |
| `Core_Documented_15_log_cacao_yield_recomp` | 1-8 | 0.2390 | 0.9904 | **0.9904** |
| `All_Invaded_18_log_cacao_prod` | 1-8 | 0.3364 | 0.2894 | **0.2898** |
| `All_Invaded_18_log_cacao_area` | 1-8 | 0.5782 | 0.1852 | **0.1866** |
| `All_Invaded_18_log_cacao_yield_recomp` | 1-8 | 0.3842 | 0.7218 | **0.7200** |
| `Mon_Pre5Mean1k_7_DDD_strict_2crop_prod` | 1-12 | 0.0002 | 0.0004 | **0.0008** |
| `Mon_Pre5Mean1k_7_DDD_coffee_only_full_prod` | 1-12 | 0.0134 | 0.0166 | **0.0234** |
| `Mon_Pre5Mean1k_7_DDD_coffee_on_common_2crop_prod` | 1-12 | 0.0044 | 0.0030 | **0.0058** |
| `Mon_Pre5Mean1k_7_DDD_banana_only_full_prod` | 1-12 | 0.0022 | 0.0030 | **0.0038** |
| `Mon_Pre5Mean1k_7_DDD_banana_on_common_2crop_prod` | 1-12 | 0.0026 | 0.0060 | **0.0086** |
| `Mon_Pre5Mean1k_7_DDD_composite_legacy_prod` | 1-12 | 0.0038 | 0.0054 | **0.0048** |
| `Mon_Pre5Mean1k_7_DDD_strict_2crop_yield_recomp` | 1-12 | 0.2130 | 0.3066 | **0.3118** |
| `Mon_Pre5Mean1k_7_DDD_coffee_only_yield_recomp` | 1-12 | 0.4176 | 0.5578 | **0.5524** |
| `Mon_Pre5Mean1k_7_DDD_banana_only_yield_recomp` | 1-12 | 0.2194 | 0.3178 | **0.3194** |
| `Mon_PreMax1k_8_DDD_strict_2crop_prod` | 1-8 | 0.0008 | 0.0092 | **0.0258** |
| `Mon_PreMax1k_8_DDD_coffee_only_full_prod` | 1-8 | 0.0078 | 0.0264 | **0.0340** |
| `Mon_PreMax1k_8_DDD_coffee_on_common_2crop_prod` | 1-8 | 0.0020 | 0.0052 | **0.0208** |
| `Mon_PreMax1k_8_DDD_banana_only_full_prod` | 1-8 | 0.0024 | 0.0294 | **0.0492** |
| `Mon_PreMax1k_8_DDD_banana_on_common_2crop_prod` | 1-8 | 0.0038 | 0.0420 | **0.0572** |
| `Mon_PreMax1k_8_DDD_composite_legacy_prod` | 1-8 | 0.0018 | 0.0192 | **0.0292** |
| `Mon_PreMax1k_8_DDD_strict_2crop_yield_recomp` | 1-8 | 0.1706 | 0.4490 | **0.4440** |
| `Mon_PreMax1k_8_DDD_coffee_only_yield_recomp` | 1-8 | 0.3586 | 0.7798 | **0.7762** |
| `Mon_PreMax1k_8_DDD_banana_only_yield_recomp` | 1-8 | 0.1902 | 0.4680 | **0.4658** |
| `All_Invaded_18_DDD_strict_2crop_prod` | 1-8 | 0.1250 | 0.1724 | **0.1764** |
| `All_Invaded_18_DDD_coffee_only_full_prod` | 1-8 | 0.1022 | 0.1594 | **0.1614** |
| `All_Invaded_18_DDD_coffee_on_common_2crop_prod` | 1-8 | 0.0428 | 0.0640 | **0.0694** |
| `All_Invaded_18_DDD_banana_only_full_prod` | 1-8 | 0.2464 | 0.2412 | **0.2418** |
| `All_Invaded_18_DDD_banana_on_common_2crop_prod` | 1-8 | 0.3820 | 0.4118 | **0.4120** |
| `All_Invaded_18_DDD_composite_legacy_prod` | 1-8 | 0.2316 | 0.2824 | **0.2812** |
| `All_Invaded_18_DDD_strict_2crop_yield_recomp` | 1-8 | 0.2100 | 0.6012 | **0.5986** |
| `All_Invaded_18_DDD_coffee_only_yield_recomp` | 1-8 | 0.7316 | 0.8030 | **0.8024** |
| `All_Invaded_18_DDD_banana_only_yield_recomp` | 1-8 | 0.0666 | 0.3438 | **0.3428** |

**Panel B — Guatemala 1997–2005 FAOSTAT Series (Abrupt 2000→2001 Production Jump at Constant Harvested Area; Cause Unverified, $t_0 = 2002$):**

| Year | Event Time ($\ell$) | Production (t) | Harvested Area (ha) | Recomputed Yield (kg/ha) |
|---:|---:|---:|---:|---:|
| 1997 | $-5$ | 2,364.0 | 4,550.0 | 519.6 |
| 1998 | $-4$ | 2,392.0 | 4,550.0 | 525.7 |
| 1999 | $-3$ | 2,381.0 | 4,550.0 | 523.3 |
| 2000 | $-2$ | **2,336.0** | **4,550.0** | **513.4** |
| 2001 | $-1$ | **6,840.2** | **4,550.0** | **1,503.3** |
| 2002 | $+0$ | 7,497.9 | 4,060.0 | 1,846.8 |
| 2003 | $+1$ | 7,933.3 | 3,500.0 | 2,266.7 |
| 2004 | $+2$ | 8,214.6 | 3,350.0 | 2,452.1 |
| 2005 | $+3$ | 8,569.0 | 3,145.0 | 2,724.6 |

---

## S3. Complete Pillar 1 Tables (Within-Bahia Digitized Spread & Confounding Audit)

### Table S7. Pillar 1 Yearly Dynamic Event Study (`1974–2000`, `ref = 1988`, $N = 36$ In-Map AMCs, Conley $100\text{ km}$, $L = 3$)
Source: `results/v2/p1_dynamic_event_study.csv`; full joint Conley $100\text{ km}$ ($L=3$) covariance matrices archived in `results/v2/p1_dynamic_joint_covs.npz`.

| Year | Event Time | PPML $\hat{\beta}_t$ | PPML SE | PPML $P$ | Weighted Log FE-OLS $\hat{\theta}_t$ | OLS SE | OLS $P$ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1974 | $-15$ | $+0.3071$ | 0.2181 | 0.1590 | $+0.3784$ | 0.2784 | 0.1742 |
| 1975 | $-14$ | $+0.5683$ | 0.1944 | 0.0035 | $+0.6615$ | 0.2696 | 0.0142 |
| 1976 | $-13$ | $+0.3548$ | 0.2610 | 0.1741 | $+0.5275$ | 0.3405 | 0.1213 |
| 1977 | $-12$ | $+0.2260$ | 0.2013 | 0.2616 | $+0.3051$ | 0.2721 | 0.2621 |
| 1978 | $-11$ | $+0.2924$ | 0.2203 | 0.1843 | $+0.3752$ | 0.3221 | 0.2441 |
| 1979 | $-10$ | $+0.2567$ | 0.2238 | 0.2515 | $+0.3199$ | 0.3124 | 0.3058 |
| 1980 | $-9$ | $+0.2924$ | 0.2455 | 0.2337 | $+0.3894$ | 0.3194 | 0.2228 |
| 1981 | $-8$ | $+0.1232$ | 0.1836 | 0.5023 | $+0.0530$ | 0.2596 | 0.8382 |
| 1982 | $-7$ | $+0.0460$ | 0.1716 | 0.7885 | $-0.0248$ | 0.2118 | 0.9067 |
| 1983 | $-6$ | $+0.0315$ | 0.1701 | 0.8532 | $-0.0655$ | 0.2094 | 0.7544 |
| 1984 | $-5$ | $-0.0535$ | 0.2343 | 0.8194 | $-0.1166$ | 0.3037 | 0.7010 |
| 1985 | $-4$ | $+0.0070$ | 0.2062 | 0.9729 | $-0.0255$ | 0.2570 | 0.9208 |
| 1986 | $-3$ | $-0.0268$ | 0.1741 | 0.8776 | $-0.0596$ | 0.2193 | 0.7859 |
| 1987 | $-2$ | $+0.1724$ | 0.1328 | 0.1944 | $+0.1408$ | 0.1691 | 0.4052 |
| 1988 | $-1$ | $0.0000$ | — | — | $0.0000$ | — | — |
| 1989 | $+0$ | $-0.0482$ | 0.1572 | 0.7592 | $-0.0416$ | 0.1783 | 0.8153 |
| 1990 | $+1$ | $+0.1871$ | 0.1548 | 0.2266 | $+0.1376$ | 0.1816 | 0.4485 |
| 1991 | $+2$ | $+0.2570$ | 0.1614 | 0.1112 | $+0.1802$ | 0.1903 | 0.3437 |
| 1992 | $+3$ | $+0.0315$ | 0.1474 | 0.8310 | $+0.0066$ | 0.1883 | 0.9722 |
| 1993 | $+4$ | $+0.2243$ | 0.1735 | 0.1963 | $+0.1308$ | 0.1944 | 0.5010 |
| 1994 | $+5$ | $+0.1953$ | 0.1949 | 0.3162 | $+0.0850$ | 0.2208 | 0.7001 |
| 1995 | $+6$ | $-0.0023$ | 0.2512 | 0.9926 | $-0.1365$ | 0.2781 | 0.6236 |
| 1996 | $+7$ | $+0.1191$ | 0.2720 | 0.6615 | $-0.0565$ | 0.3050 | 0.8531 |
| 1997 | $+8$ | $+0.1334$ | 0.3090 | 0.6659 | $-0.1785$ | 0.4243 | 0.6741 |
| 1998 | $+9$ | $+0.2482$ | 0.2797 | 0.3748 | $+0.0570$ | 0.3568 | 0.8731 |
| 1999 | $+10$ | $-0.5043$ | 0.2868 | 0.0787 | $-0.7834$ | 0.4430 | 0.0770 |
| 2000 | $+11$ | $-0.8556$ | 0.2911 | 0.0033 | $-1.2253$ | 0.4484 | 0.0063 |

### Table S8. Pillar 1 Matched Positive-Area Margins, 1992-Step Yield Splits, `P1-S4a` Clarification, 200-Shift Exact Summary & Alternative Exposures
Source: `results/v2/v2_pillar1_bahia_results.json` & `results/v2/p1_shift200_sensitivity.csv`.

- **Matched Positive-Area Margins (`N = 36, 972` rows, weighted log FE-OLS, Conley $100\text{ km}, L = 3$):**
  - `log_prod_pos`: `1990–95` = $+0.0795$ ($\text{SE} = 0.1612, P = 0.6219$) | `1996–00` = $-0.4251$ ($\text{SE} = 0.3317, P = 0.1999$)
  - `log_area_pos`: `1990–95` = $-0.0355$ ($\text{SE} = 0.1085, P = 0.7438$) | `1996–00` = $-0.1655$ ($\text{SE} = 0.1724, P = 0.3369$)
  - `log_yield_recomp_pos`: `1990–95` = $+0.1150$ ($\text{SE} = 0.1123, P = 0.3059$) | `1996–00` = $-0.2596$ ($\text{SE} = 0.2082, P = 0.2124$)
- **1992 Unverified Harvested-Area Step Yield Splits (`log_yield_recomp_pos`, weighted):**
  - `pre1992 (1989–91 vs 1984–88)`: $+0.1581$ ($\text{SE} = 0.1023, P = 0.1223$)
  - `post1992 (1992–00 vs 1984–88)`: $-0.1069$ ($\text{SE} = 0.1554, P = 0.4916$)
  - `post1992 (1993–95 vs 1992 base)`: $-0.0981$ ($\text{SE} = 0.1035, P = 0.3433$)
  - `post1992 (1996–00 vs 1992 base)`: $-0.4172$ ($\text{SE} = 0.1754, P = 0.0174$) ($-34.1\%$)
- **`P1-S4a` Joint Full-Panel Trend-Adjusted PPML Clarification:** Pre-1989-only PPML $\hat{\gamma}_{\text{trend}} = -0.035661/\text{yr}$ vs joint full-panel PPML $\hat{\gamma}_{\text{trend}} = -0.035268/\text{yr}$ (diff $+0.000393/\text{yr}$, induced by shared unit FEs in nonlinear PPML; whereas balanced linear weighted FE-OLS has exact pre-only invariance). Supplementary two-step AMC linear detrending on weighted log FE-OLS (unpropagated SE): `1990–95` = $+0.3741$ ($\text{SE} = 0.1967, P = 0.0571$).
- **200 Rigid-Translation Draws (`S4c`, $\sigma = 3.51\text{ km}$, fixed `N = 36`, computed directly from `p1_shift200_sensitivity.csv`):**
  - PPML `1990–95`: `2.5–97.5%` stress range $[+0.0221, +0.2927]$, median $+0.1434$, **full min–max $[+0.0050, +0.3416]$** (`200/200` positive).
  - Weighted log FE-OLS `1990–95`: `2.5–97.5%` stress range **$[-0.0206, +0.2212]$** (spans zero), median $+0.0836$, **full min–max $[-0.0357, +0.2592]$** (`18/200` negative).
- **Alternative Exposure Definitions (`PPML 1990–95`, Conley $100\text{ km}, L = 3$):**
  - Drop `Ituberá_AMC` (`N = 35`): $+0.1314$ ($\text{SE} = 0.1384, P = 0.3424$)
  - Drop `Camacan + Uruçuca` (`Z0`, `N = 34`): $+0.2324$ ($\text{SE} = 0.0964, P = 0.0159$)
  - `early_share_Z0_Z1` (Apr 1990 share, `N = 36`): $+0.1884$ ($\text{SE} = 0.1997, P = 0.3456$)
  - `earliest_touched_10pct_Z0_Z3` (`N = 36`): $+0.0286$ ($\text{SE} = 0.0628, P = 0.6488$)
  - `seat_point_in_Z0_Z3` (`N = 36`): $+0.0462$ ($\text{SE} = 0.1040, P = 0.6570$)
  - Non-straddling interior only (`N = 15`): $+0.3556$ ($\text{SE} = 0.1370, P = 0.0094$)

---

## S4. Auxiliary Bahia–Espírito Santo, Exploratory Ghana (SI-Only), and Conditional West African Biosecurity Stress Tables

### Table S9. Auxiliary Bahia–Espírito Santo Baseline Sensitivity (`107` BA vs `33` ES Statewide Observed-Sum; `89` vs `8` Complete Unweighted AMCs) & Descriptive 3-Donor State ASCM
Source: `results/v2/v2_auxiliary_and_scenarios_results.json` (`aux_1` & `aux_2`). Statewide observed-sum (`weighted` rows) aggregates across all `107` closed Bahia AMCs vs all `33` closed Espírito Santo AMCs (`0.0 t` state tonnage diff); unweighted AMC rows compare the `89` established complete Bahia AMCs against the `8` established complete Espírito Santo AMCs (`90.77%` of ES baseline output sits in the closed Linhares / São Gabriel da Palha comparable area, which plunged sharply in 1987 from `13.1 kt` in 1986 to `5.8 kt` in 1987 and `5.0 kt` in 1989 for unexplained reasons).

| Comparison & Pre-Baseline | `1990–1995` Log Q (%) | `1996–2000` Log Q (%) | `1990–2000` Log Q (%) | `1990–2000` Log A | `1990–2000` Log Y |
|---|---:|---:|---:|---:|---:|
| **Statewide Observed-Sum (`107` BA vs `33` ES) — `1984–1988` base** | $+0.0733$ ($+7.6\%$) | $-0.5977$ ($-45.0\%$) | $-0.2316$ ($-20.7\%$) | $+0.0931$ | $-0.3247$ |
| Statewide Observed-Sum — `1982–1988` base | $+0.1168$ ($+12.4\%$) | $-0.5542$ ($-42.5\%$) | $-0.1881$ ($-17.1\%$) | $+0.1040$ | $-0.2921$ |
| Statewide Observed-Sum — `1986–1988` base | $-0.0952$ ($-9.1\%$) | $-0.7662$ ($-53.5\%$) | $-0.4001$ ($-33.0\%$) | $+0.0752$ | $-0.4753$ |
| Statewide Observed-Sum — `1988` single-year base | $-0.4837$ ($-38.4\%$) | $-1.1547$ ($-68.5\%$) | $-0.7886$ ($-54.5\%$) | $+0.0278$ | $-0.8164$ |
| Unweighted Complete AMCs (`89` BA vs `8` ES) — `1984–1988` base | $-0.4573$ ($-36.7\%$) | $-0.6294$ ($-46.7\%$) | $-0.5374$ ($-41.6\%$) | $-0.1985$ | $-0.3389$ |
| Unweighted Complete AMCs (`89` BA vs `8` ES) — `1988` single-year base | $-0.6165$ ($-46.0\%$) | $-0.7759$ ($-54.0\%$) | $-0.6951$ ($-50.1\%$) | $-0.2496$ | $-0.4455$ |
| **Descriptive 3-Donor State ASCM (`1974–2000`, shared fixed weights)** | — | — | **$-0.248$ ($-22.0\%$)** | **$+0.170$ ($+18.5\%$)** | **$-0.418$ ($-34.1\%$)** |

*Descriptive 3-Donor State ASCM note:* Truncated at `2000` strictly because donor state **Espírito Santo had its officially reported witches' broom outbreak in 2001** (Lima et al. 2018, *Agrotrópica* 30(1): 5–14, DOI 10.21757/0103-3816.2018v30n1p5-14.pdf; official confirmation does not prove pre-2001 biological absence, and this ASCM uses cacao only). Shared fixed donor weights fit on `log Q` (`Espírito Santo 0.510`, `Pará 0.064`, `Amazonas 0.151`) are applied identically across `log Q`, `log A`, and `log Y_recomp`, preserving the exact additive log identity $-0.248 = +0.170 + (-0.418)$.

### Table S10. Exploratory Ghana District Wet-Season Rainfall-Slope Heterogeneity (SI-Only; Companion Figure S1)
Source: `results/v2/v2_auxiliary_and_scenarios_results.json` (`aux_3_ghana_exploratory`) from `data/curated/ghana_albright_districts.csv` (Albright et al. 2026, *PNAS* 123(39): e2606123123, `DOI: 10.1073/pnas.2606123123`; companion Zenodo v1.0.0 data archive Record `22032339`, `DOI: 10.5281/zenodo.22032339`).

*Units, data scope, and exploratory limits:* First-stage slopes measure **fractional production (district production divided by fitted trend) per 1 local standardized rainfall SD** (not yield per hectare or response per fixed millimeter). Main rainfall products (`TAMSAT_main`, `CHIRPS`, `PERSIANN`) cover `66` districts sharing `11` distinct rainfall grid cells; `TAMSAT_025` covers `65` districts across `49` grid cells (Cape Coast has no usable first-stage years). Because COCOBOD district production series are withheld under a data-sharing agreement, this second-stage analysis reproduces from published coefficient tables without re-estimating first-stage regressions or propagating first-stage wet/dry cross-covariances. Models are unweighted (excluding post-outcome `production_2022_23_tonnes`) and control for `lat`, `lon`, and product-specific dry-season slope (long-run mean rainfall and pre-period production scale are absent from the published/curated district coefficient table). Results are strictly exploratory geographic heterogeneity, **not** causal *P. megakarya* attribution (Ali et al. 2016, *Plant Pathology* 65(7): 1095–1108, `DOI: 10.1111/ppa.12496` confirms *P. megakarya* across Eastern, Brong Ahafo, and Central regions).

| Regional Split & Rainfall Product | $N$ | Unadjusted Diff (SE) | Unadj. $P$ / Holm $P$ | Controlled Diff (SE) | Controlled Conley100 $P$ / Holm $P$ | Conley50 $P$ / Conley150 $P$ |
|---|---:|---:|---:|---:|---:|---:|
| **Western/Volta vs Rest** — `TAMSAT_main` | 66 | $-0.0602$ (0.0105) | $<0.0001$ / $<0.0001$ | $-0.0678$ (0.0188) | 0.0003 / **0.0012** | 0.0002 / 0.0003 |
| **Western/Volta vs Rest** — `CHIRPS` | 66 | $-0.0261$ (0.0173) | 0.1321 / 0.1321 | $-0.0402$ (0.0302) | 0.1821 / 0.2622 | 0.1637 / 0.1954 |
| **Western/Volta vs Rest** — `PERSIANN` | 66 | $-0.0352$ (0.0151) | 0.0196 / 0.0545 | $-0.0476$ (0.0157) | 0.0024 / **0.0071** | 0.0024 / 0.0036 |
| **Western/Volta vs Rest** — `TAMSAT_025` | 65 | $-0.0303$ (0.0128) | 0.0182 / 0.0545 | $-0.0286$ (0.0189) | 0.1311 / 0.2622 | 0.1199 / 0.1236 |
| **Broad West/Ashanti/BA/Volta vs East-Central** — `TAMSAT_main` | 66 | $-0.0333$ (0.0159) | 0.0366 / 0.1466 | $-0.0516$ (0.0272) | 0.0583 / 0.1749 | 0.0320 / 0.0718 |
| **Broad West/Ashanti/BA/Volta vs East-Central** — `CHIRPS` | 66 | $-0.0007$ (0.0120) | 0.9559 / 1.0000 | $-0.0227$ (0.0302) | 0.4513 / 0.4513 | 0.3721 / 0.4784 |
| **Broad West/Ashanti/BA/Volta vs East-Central** — `PERSIANN` | 66 | $-0.0072$ (0.0134) | 0.5913 / 1.0000 | $-0.0327$ (0.0207) | 0.1150 / 0.2300 | 0.0793 / 0.1270 |
| **Broad West/Ashanti/BA/Volta vs East-Central** — `TAMSAT_025` | 65 | $-0.0111$ (0.0143) | 0.4376 / 1.0000 | $-0.0443$ (0.0200) | 0.0268 / 0.1073 | 0.0176 / 0.0265 |

### Table S11. Conditional West African Biosecurity Stress Scenarios (`Côte d'Ivoire + Ghana 2020–24 = 2.843 Mt/yr`, 5% Discount Rate)
Source: `results/v2/v2_auxiliary_and_scenarios_results.json` (`aux_4_conditional_biosecurity_scenarios`). Strictly conditional accounting stress calculations assuming immediate $t = 0$ onset and constant real prices (not unconditional forecasts or empirical return-on-investment estimates). Break-even values equal $100 \times \text{PV}(\text{Annual Budget}) / \text{PV}(\text{Conditional } t=0 \text{ Stress Loss})$, expressed as **percentage points (pp)** of $t = 0$ invasion probability reduction.

| Scenario Trajectory | 15-Yr Crop Equiv. [95% CI] | 15-Yr Loss Mt [95% CI] | CI Spans 0? | PV Loss @ \$2,500/t (\$B) | PV Loss @ \$3,500/t (\$B) | PV Loss @ \$5,000/t (\$B) | Conditional $t=0$ Break-Even Prob. Red. @ \$3,500/t (\$10M / \$25M / \$50M/yr) |
|---|---:|---:|:---:|---:|---:|---:|---:|
| **`Mon_Pre5Mean1k_7` (Primary)** | 5.787 `[0.602, 8.765]` | **16.45** `[1.71, 24.92]` | No | 26.36 `[2.96, 40.39]` | **36.90** `[4.14, 56.55]` | 52.72 `[5.92, 80.79]` | **0.281 pp / 0.703 pp / 1.406 pp** |
| `Mon_PreMax1k_8` (`P2-S1`) | 6.294 `[1.409, 9.041]` | **17.89** `[4.00, 25.70]` | No | 29.18 `[6.91, 42.22]` | **40.85** `[9.67, 59.10]` | 58.36 `[13.82, 84.43]` | **0.254 pp / 0.635 pp / 1.270 pp** |
| `All_Invaded_18` (`P2-S2`) | 2.811 `[-3.631, 6.653]` | **7.99** `[-10.32, 18.91]` | **Yes** | 12.86 `[-15.68, 30.55]` | **18.00** `[-21.96, 42.77]` | 25.71 `[-31.37, 61.09]` | **0.577 pp / 1.442 pp / 2.883 pp** |

### Supplementary Figure S1
- **Figure S1 (`results/v2/figures/figS1_ghana_exploratory.png` / `.pdf`):** Exploratory Ghana district wet-season rainfall-slope heterogeneity across four satellite products (`TAMSAT_main`, `CHIRPS`, `PERSIANN`, `N = 66`; `TAMSAT_025`, `N = 65`), comparing Western/Volta vs Rest and Broad West/Ashanti/Brong Ahafo/Volta vs Eastern/Central after controlling for latitude, longitude, and dry-season slope (Conley $100\text{ km}$ SEs and 4-product Holm FWER).
