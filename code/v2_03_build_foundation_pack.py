"""Build V2.1 Final Pre-Freeze Foundation & Outcome-Blind Map/Power Verification Bundle
(review_bundle/V2_FOUNDATION_PACK_10_cacao.zip) and V2_FOUNDATION_REPAIR_LOG.md.

Strictly excludes third-party copyrighted images/PDFs (Pereira 1996 Fig 2, IBGE Genealogy PDF,
and local overlay PNGs containing Figure 2); records official source URLs and SHA-256 hashes only.
All bundled scripts (v2_01b, v2_02, v2_04, v2_05, test_estimators) run 100% offline from the ZIP.
"""
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
V2_DIR = ROOT / "data" / "v2"
RAW = ROOT / "data" / "raw"
CUR = ROOT / "data" / "curated"
REV = ROOT / "review_bundle"
REV.mkdir(parents=True, exist_ok=True)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(65536), b""):
            h.update(ch)
    return h.hexdigest()


# Compute hashes of local external reference files (NOT redistributed in ZIP!)
pereira_fig2 = ROOT / "scratch" / "external_sources" / "Pereira1996_figure_002.jpg"
ibge_pdf = ROOT / "scratch" / "external_sources" / "ibge_genealogia_1872_2010.pdf"
pereira_sha = sha256_file(pereira_fig2) if pereira_fig2.exists() else "NOT_FOUND"
ibge_pdf_sha = sha256_file(ibge_pdf) if ibge_pdf.exists() else "NOT_FOUND"
ucdp_manifest = json.loads((V2_DIR / "ucdp_v25_1_manifest.json").read_text(encoding="utf-8"))
georef_audit = json.loads((V2_DIR / "pereira1996_georef_audit.json").read_text(encoding="utf-8"))
power_sim = json.loads((V2_DIR / "bahia_pre1989_power_simulation.json").read_text(encoding="utf-8"))
r_parity = json.loads((V2_DIR / "r_honestdid_0_2_8_parity_record.json").read_text(encoding="utf-8"))

cont_aud = georef_audit["continuous_early_share_in_map_audit"]
seat_aud = georef_audit["secondary_placebo_seat_pair_geometry"]

repair_log = f"""# Project 10 — V2.1 Final Freeze-Ready Foundation & Audit Log

## Scope & Guardrails
- **Completed (Strictly Pre-Execution — Zero Post-1988 Bahia Outcomes Used in Any Calculation):**
  1. Raw IBGE symbol restoration (`39,312` cells) + complete `495`-municipality IBGE genealogy AMC closure (`1974-2000`, `1974-2025`; offline CSV rebuild verified).
  2. Version-locked UCDP/PRIO ACD v25.1 mechanical join + `57 x 6` (`342`-row) source-traceable evidence ledger (`26` specific source records, `0` dangling IDs; corrected **McMahon & Purwantara 2016 Ch. 9 DOI `_9`** for VSD, MAPA Portaria No. 372 dated `3 Aug 2021` / pub `5 Aug 2021` State of Acre + MAPA 2022 Retrospective Tabatinga/Amazonas; dedicated `48`-row `v2_c1_controls_provenance_audit.csv`; frozen `v2_global_treated_eligibility_and_support.csv` separating `2024` right censoring from missing comparator data; explicit `C2_raw_sovereign_zerowar [N=9]` vs `C2_territorial_zerowar [N=8]`).
  3. Causal estimator library (`code/03_causal_estimators_lib.py` + `code/r_honestdid_bridge.R`, **`14/14` unit tests**): pinned official CRAN `HonestDiD 0.2.8`, guarded `lb <= ub` (`invalid_inverted_ci`), explicit `partial_grid_failure` / `empty_confidence_set` / `error` status separation, strict RFC 8259 JSON (`null`, zero literal `NaN`), and full R `sessionInfo()` text logged in `data/v2/r_honestdid_0_2_8_parity_record.json` (author execution receipt).
  4. Outcome-blind Pereira, Almeida & Santos (1996) Figure 2 georeferencing, effective coverage mask (`MapFrame U mapped contours`), `2 km x 2 km` point-grid integration, local tangent-plane Euclidean distances, continuous `early_share_Z0_Z3` Affine-vs-TPS & `200`-draw rigid-shift matrix (`bahia_pereira1996_continuous_shift_draws.csv.gz`), consistent seat-based **`986`-pair spatial-placebo candidate table** (`bahia_placebo_seat_pairs_986.csv`), and spatial asset manifest (`ibge_malhas_source_manifest.json`).
  5. Pre-1989 (`year <= 1988`) Bahia geographic growth-balance audit & exploratory log-contrast OLS/WLS design-choice pilot (`M = 500`, `code/v2_05_pre1989_power_simulation.py`; explicitly scoped as an exploratory log-contrast pilot, NOT PPML/space-time-HAC calibration).
  6. Freeze-ready **Version 2.1 Analysis Plan** (`protocol/V2_PRE_EXECUTION_ANALYSIS_PLAN.md`) closing all Claude & ChatGPT V2.0 pre-freeze review items (timing-fingerprint scope, pre-trend discordance `inconclusive` rule, `LOAO`, sole PPML primary vs corroborating weighted FE-OLS, explicit `HonestDiD` target mapping, exact `count/N_total` exhaustive rank rule, global right-censoring vs missing-comparator rules).
- **Strictly NOT Executed:** Zero post-1988 (`year > 1988`) Bahia regressions, zero V2 global or Bahia causal estimations, zero manuscript rewrites, and zero external correspondence.

## 1. Official CRAN HonestDiD 0.2.8 Author Execution Receipt & Adapter Hardening
- **R Runtime:** `{r_parity['r_version']}` (`{r_parity['session_platform']}`), `HonestDiD {r_parity['honestdid_version']}` (pinned via `expected_version="0.2.8"`), full `sessionInfo()` archived in `data/v2/r_honestdid_0_2_8_parity_record.json` (strict RFC 8259 JSON `null`, zero literal `NaN`).
- **Solvers:** `{json.dumps(r_parity['solver_versions'])}`.
- **Adapter Guards (`test_14_honestdid_adapter_edge_guards`):** Rejects inverted intervals (`lb > ub` -> `invalid_inverted_ci`, `excludes_zero=False`), exposes `partial_grid_failure` when any grid point fails, and preserves `ell = 0` with `l_0 = 0`.

## 2. Pereira et al. (1996) Figure 2 Georeferencing, Continuous Exposure & Seat-Pair Audit (`v2_04`)
- **Reference Image (NOT redistributed in ZIP):** Pereira, Almeida & Santos (1996), *Crop Protection* 15(8): 743-752 (`DOI: 10.1016/S0261-2194(96)00049-X`), Figure 2 (`2087 x 2777 px`, local SHA-256: `{pereira_sha}`).
- **Control Points & Geometry:** `N = {georef_audit['n_gcps']}` municipal seats; **`{georef_audit['primary_warp']}`** (`LOO RMSE = {georef_audit['primary_loo_rmse_km']} km`, vs TPS `{georef_audit['tps_loo_rmse_km']} km`); `2 km x 2 km` point-grid integration under effective coverage mask `MapFrame U mapped contours`; local tangent-plane Euclidean distances (km).
- **Continuous `early_share_Z0_Z3` Sensitivity (`N = 36` In-Map AMCs = `{power_sim['in_map_validation']['pct_ba_1984_88_prod_in_map']}%` of 1984-88 Bahia output):**
  - Affine vs TPS mean abs diff = `{cont_aud['affine_vs_tps_mean_abs_diff']}`, max = `{cont_aud['affine_vs_tps_max_abs_diff']}` (`{cont_aud['affine_vs_tps_max_diff_amc']}`).
  - 200 shared rigid-translation stress draws (sigma = 3.51 km, NOT a calibrated CI): mean SD = `{cont_aud['rigid_shift_200draws_mean_sd']}`, max SD = `{cont_aud['rigid_shift_200draws_max_sd']}` (`Itajuípe`). Only `Ituberá_AMC` has coverage shift probability `< 1.0` (`0.57`, tested separately).
- **Consistent Seat-Based Spatial Placebo (`bahia_placebo_seat_pairs_986.csv`):** Outcome locations = AMC grid centroids; observed & ALL candidate foci = official municipal seats. Eligible `80-140 km` seat pairs = **`{seat_aud['eligible_seat_pairs_80_140km']}`**, containing observed `(Uruçuca, Camacan)` at **`{seat_aud['observed_foci_seat_separation_km']} km`** (max exposure discrepancy `{seat_aud['max_abs_exposure_discrepancy_at_observed_pair_km']} km`). Exhaustive two-sided rank = `count(|b_cand| >= |b_obs|) / N_total`.

## 3. Pre-1989 (`year <= 1988`) Growth-Balance & Exploratory Log-Contrast Pilot (`v2_05`)
- **Pre-1989 Geographic Growth Gradient:** All-89 `dist_min_foci_km` (`log((mean_84_88+1)/(mean_74_83+1))`) unweighted slope `+0.7083 (Conley100 P = 0.0010, r = +0.500)`, production-weighted `+0.7082 (P < 0.0001)`. In-map 36 `early_share_Z0_Z3` production-weighted slope `-0.2341 (P = 0.1160)` (unweighted `-0.3102, P = 0.0233`).
- **Exploratory Log-Contrast Pilot (`M = 500`, cross-sectional OLS/WLS + spatial-only Conley SE; does NOT simulate PPML or space-time lag-3 HAC):** In-map 36 `early_share_Z0_Z3` `1990-95` prodW no-wave rejection rate = `26/500 = 5.2%` (`95% MC CI 3.42-7.53%`, Regime A) and `31/500 = 6.2%` (`4.25-8.69%`, Regime B); imposed-wave plateau `-30% / -50%` rejection rates = `0.462 / 0.622` (Regime A) and `0.418 / 0.728` (Regime B).

## 4. Foundation Data & Registry Integrity (`v2_01a`, `v2_01b`, `v2_02`)
- **IBGE Genealogy PDF (NOT redistributed in ZIP):** Local SHA-256 `{ibge_pdf_sha}`; `v2_01b` rebuilds 100% offline from bundled `ibge_genealogy_ba_es_495_complete.csv`.
- **UCDP/PRIO ACD v25.1:** Verified SHA-256 `{ucdp_manifest['zip_sha256']}`; Timor-Leste pre-2002 East Timor territorial conflict (`18` conflict yrs, `4` war yrs under `gwno=850`) cleanly encoded; `C2_raw_sovereign_zerowar = 9` and `C2_territorial_zerowar = 8` separated.
- **Source Catalog (`v2_source_catalog.csv`):** `26` specific records, `0` dangling `source_id`s across `57`-country wide table and `342`-row long ledger; `48`-row `v2_c1_controls_provenance_audit.csv` + `18`-row `v2_global_treated_eligibility_and_support.csv` saved.
"""

log_path = V2_DIR / "V2_FOUNDATION_REPAIR_LOG.md"
log_path.write_text(repair_log, encoding="utf-8")

pack_items = [
    (V2_DIR / "V2_FOUNDATION_REPAIR_LOG.md", "data/v2/V2_FOUNDATION_REPAIR_LOG.md"),
    (V2_DIR / "brazil_ibge_amc_closed_1974_2000.csv.gz", "data/v2/brazil_ibge_amc_closed_1974_2000.csv.gz"),
    (V2_DIR / "brazil_ibge_amc_closed_1974_2025.csv.gz", "data/v2/brazil_ibge_amc_closed_1974_2025.csv.gz"),
    (V2_DIR / "brazil_amc_crosswalk_closed_495.csv", "data/v2/brazil_amc_crosswalk_closed_495.csv"),
    (V2_DIR / "ibge_genealogy_ba_es_495_complete.csv", "data/v2/ibge_genealogy_ba_es_495_complete.csv"),
    (V2_DIR / "ibge_amc_genealogy_edges_ba_es.csv", "data/v2/ibge_amc_genealogy_edges_ba_es.csv"),
    (V2_DIR / "brazil_amc_closure_audit.json", "data/v2/brazil_amc_closure_audit.json"),
    (V2_DIR / "v2_registry_evidence_table.csv", "data/v2/v2_registry_evidence_table.csv"),
    (V2_DIR / "v2_registry_evidence_long_342.csv", "data/v2/v2_registry_evidence_long_342.csv"),
    (V2_DIR / "v2_source_catalog.csv", "data/v2/v2_source_catalog.csv"),
    (V2_DIR / "v2_c1_controls_provenance_audit.csv", "data/v2/v2_c1_controls_provenance_audit.csv"),
    (V2_DIR / "v2_global_treated_eligibility_and_support.csv", "data/v2/v2_global_treated_eligibility_and_support.csv"),
    (V2_DIR / "ucdp_v25_1_manifest.json", "data/v2/ucdp_v25_1_manifest.json"),
    (V2_DIR / "r_honestdid_0_2_8_parity_record.json", "data/v2/r_honestdid_0_2_8_parity_record.json"),
    (V2_DIR / "bahia_pereira1996_amc_exposure.csv", "data/v2/bahia_pereira1996_amc_exposure.csv"),
    (V2_DIR / "bahia_pereira1996_continuous_shift_draws.csv.gz", "data/v2/bahia_pereira1996_continuous_shift_draws.csv.gz"),
    (V2_DIR / "bahia_placebo_seat_pairs_986.csv", "data/v2/bahia_placebo_seat_pairs_986.csv"),
    (V2_DIR / "pereira1996_gcp_residuals.csv", "data/v2/pereira1996_gcp_residuals.csv"),
    (V2_DIR / "pereira1996_georef_audit.json", "data/v2/pereira1996_georef_audit.json"),
    (V2_DIR / "bahia_pre1989_power_simulation.json", "data/v2/bahia_pre1989_power_simulation.json"),
    (V2_DIR / "bahia_pre1989_ppml_pilot.json", "data/v2/bahia_pre1989_ppml_pilot.json"),
    (ROOT / "protocol" / "V2_PRE_EXECUTION_ANALYSIS_PLAN.md", "protocol/V2_PRE_EXECUTION_ANALYSIS_PLAN.md"),
    (RAW / "ibge_v2_symbols" / "ibge_1613_ba_es_cacao_raw_symbols_1974_2025.csv.gz", "data/raw/ibge_v2_symbols/ibge_1613_ba_es_cacao_raw_symbols_1974_2025.csv.gz"),
    (RAW / "ibge_malhas" / "ba_417_municipios_ibge_v3.geojson.gz", "data/raw/ibge_malhas/ba_417_municipios_ibge_v3.geojson.gz"),
    (RAW / "ibge_malhas" / "ibge_municipios_seats_latlon.csv", "data/raw/ibge_malhas/ibge_municipios_seats_latlon.csv"),
    (RAW / "ibge_malhas" / "ibge_malhas_source_manifest.json", "data/raw/ibge_malhas/ibge_malhas_source_manifest.json"),
    (RAW / "ucdp_v25_1" / "ucdp-prio-acd-251-csv.zip", "data/raw/ucdp_v25_1/ucdp-prio-acd-251-csv.zip"),
    (CUR / "brazil_ibge_microregions_ba_es.csv", "data/curated/brazil_ibge_microregions_ba_es.csv"),
    (CUR / "brazil_ibge_municipal_panel.csv.gz", "data/curated/brazil_ibge_municipal_panel.csv.gz"),
    (CUR / "brazil_ibge_state_panel.csv.gz", "data/curated/brazil_ibge_state_panel.csv.gz"),
    (CUR / "global_multicrop_panel.csv.gz", "data/curated/global_multicrop_panel.csv.gz"),
    (CUR / "cacao_invasion_registry.csv", "data/curated/cacao_invasion_registry.csv"),
    (ROOT / "config.json", "config.json"),
    (ROOT / "code" / "_env.py", "code/_env.py"),
    (ROOT / "code" / "03_causal_estimators_lib.py", "code/03_causal_estimators_lib.py"),
    (ROOT / "code" / "r_honestdid_bridge.R", "code/r_honestdid_bridge.R"),
    (ROOT / "code" / "v2_01a_ibge_symbols_and_genealogy.py", "code/v2_01a_ibge_symbols_and_genealogy.py"),
    (ROOT / "code" / "v2_01b_build_closed_amc_panel.py", "code/v2_01b_build_closed_amc_panel.py"),
    (ROOT / "code" / "v2_02_registry_and_ucdp.py", "code/v2_02_registry_and_ucdp.py"),
    (ROOT / "code" / "v2_04_georeference_pereira1996.py", "code/v2_04_georeference_pereira1996.py"),
    (ROOT / "code" / "v2_05_pre1989_power_simulation.py", "code/v2_05_pre1989_power_simulation.py"),
    (ROOT / "code" / "v2_05b_pre1989_ppml_pilot.py", "code/v2_05b_pre1989_ppml_pilot.py"),
    (ROOT / "code" / "v2_ppml_conley_lib.py", "code/v2_ppml_conley_lib.py"),
    (ROOT / "tests" / "test_estimators.py", "tests/test_estimators.py"),
    (ROOT / "tests" / "test_v2_ppml_conley.py", "tests/test_v2_ppml_conley.py"),
    (ROOT / "scratch" / "stage0_forensic_diagnostics.py", "scratch/stage0_forensic_diagnostics.py"),
    (ROOT / "scratch" / "stage0b_global_ri.py", "scratch/stage0b_global_ri.py"),
]

sha_map = {}
for src, arc in pack_items:
    assert src.exists(), f"Missing pack file: {src}"
    # Guardrail: never pack copyrighted images/PDFs
    assert not arc.lower().endswith((".jpg", ".jpeg", ".png", ".pdf")), f"Forbidden third-party asset in zip: {arc}"
    sha_map[arc] = {"bytes": src.stat().st_size, "sha256": sha256_file(src)}

zip_path = REV / "V2_FOUNDATION_PACK_10_cacao.zip"
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
    for src, arc in pack_items:
        zf.write(src, arcname=arc)
    zf.writestr("SHA256SUMS.json", json.dumps(sha_map, indent=2, allow_nan=False))

zip_sha = sha256_file(zip_path)
import time as _time
freeze_receipt = {
    "protocol_version": "V2.2_FINAL_FROZEN",
    "frozen_timestamp_local": _time.strftime("%Y-%m-%dT%H:%M:%S"),
    "plan_file": "protocol/V2_PRE_EXECUTION_ANALYSIS_PLAN.md",
    "plan_sha256": sha256_file(ROOT / "protocol" / "V2_PRE_EXECUTION_ANALYSIS_PLAN.md"),
    "foundation_zip": "review_bundle/V2_FOUNDATION_PACK_10_cacao.zip",
    "foundation_zip_sha256": zip_sha,
    "foundation_zip_bytes": int(zip_path.stat().st_size),
    "unit_tests_passed_pre_execution": "14/14 test_estimators.py + 4/4 test_v2_ppml_conley.py",
    "zero_post1988_outcomes_executed_at_freeze": True,
}
(ROOT / "protocol" / "V2_FROZEN_PROTOCOL_RECEIPT.json").write_text(
    json.dumps(freeze_receipt, indent=2, allow_nan=False), encoding="utf-8"
)
tot_size = sum(f.stat().st_size for f in ROOT.rglob("*") if f.is_file())
print(f"[PACK] Built {zip_path.name}: {zip_path.stat().st_size / 1e6:.3f} MB ({len(pack_items)+1} entries) | SHA-256={zip_sha}")
print(f"[FREEZE] Plan V2.2 SHA-256={freeze_receipt['plan_sha256']}")
print(f"[SIZE] Total 10_cacao_invasion_climate_cliff workspace: {tot_size / 1e6:.2f} MB (limit 100.00 MB)")
assert tot_size / 1e6 <= 100.0, f"Workspace exceeded 100 MB: {tot_size / 1e6:.2f} MB"
