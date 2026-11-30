# Post-Invasion Cacao Production and Harvested-Area Trajectories in the Americas, with Limited Spread-Timing Evidence from Bahia, Brazil

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24666742.svg)](https://doi.org/10.5281/zenodo.24666742)

Reproducible analysis code, harmonized public panels, primary-source pathogen registry evidence tables, archived official R `HonestDiD 0.2.8` input/output payloads, unit tests, and publication figure scripts for:

> **Ahn, E., Lim, S., Baek, I., Kim, M. S., Park, S., & Meinhardt, L. W. (2026).** *Post-Invasion Cacao Production and Harvested-Area Trajectories in the Americas, with Limited Spread-Timing Evidence from Bahia, Brazil.* Sustainable Perennial Crops Laboratory & Environmental Microbial and Food Safety Laboratory, Agricultural Research Service, United States Department of Agriculture (USDA-ARS), Beltsville, MD 20705, USA.

- **Repository:** https://github.com/EJSAHN/cacao-moniliophthora-invasion-margins
- **Zenodo Archive:** https://doi.org/10.5281/zenodo.24666742

---

## Summary of Primary Empirical Results

| Scale / Specification | Main Metric | Estimate | Uncertainty / Inference |
| :--- | :--- | :---: | :--- |
| Global Americas *Moniliophthora* (`N = 7` vs `12` primary controls) | 15-yr Log Production ATT(1–15) | `-0.5159` (`-40.3%`) | SE `0.2347`, 95% *t*6 CI `[-1.090, +0.058]`, strat. WCB *P* = `0.0456`, Fisher RI *P* = `0.1024` |
| Global Accounting Margin: Harvested Area (`log A`) | 15-yr Log Area ATT(1–15) | `-0.4239` (`-34.6%`) | `82.2%` accounting ratio of log production point estimate; strat. WCB *P* = `0.0678`, RI *P* = `0.1418` |
| Global Accounting Margin: Recomputed Yield (`log Y_recomp`) | 15-yr Log Yield ATT(1–15) | `-0.0920` (`-8.8%`) | strat. WCB *P* = `0.4966`, Fisher RI *P* = `0.6057` |
| Global All Documented Invasions (`N = 18` vs `12` controls) | 15-yr Log Production ATT(1–15) | `-0.2117` (`-19.1%`) | strat. WCB *P* = `0.3364`, Fisher RI *P* = `0.3417` |
| Parallel-Trends Sensitivity (CRAN `HonestDiD 0.2.8`, C-LF) | Relative-Magnitude Bound `M-bar` | Excludes 0 only at `M-bar = 0` | Spans zero at `M-bar = 0.25` (`[-1.932, +1.086]`); grid-censored at `M-bar >= 1.0` |
| Within-Bahia Early-Mapped Share (`N = 36` AMCs, `972` obs) | Primary PPML `1990–1995` vs `1984–1988` | `+0.1382` (`+14.8%`) | Conley 100 km *L* = 3 SE `0.1370`, *P* = `0.3128` (no support for negative gradient) |
| Within-Bahia Joint Trend-Adjusted PPML (`N = 36`) | Trend-Adjusted `1990–1995` | `+0.3823` (`+46.6%`) | Conley 100 km *L* = 3 SE `0.1887`, *P* = `0.0428` |
| Statewide Bahia Pre-1989 Confounding (`N = 89` AMCs) | Distance Growth Gradient (`/100 km`) | `+0.708 / 100 km` | *P* < `0.0001`, *r* = `+0.500`; 986-pair spatial-placebo rank `0.0964` |

---

## Public Primary Data Sources & Redistribution Policy

All primary datasets are publicly accessible:
1. **FAOSTAT** Crops and Livestock Products (`1961–2024`): https://www.fao.org/faostat/en/#data/QCL
2. **IBGE** Produção Agrícola Municipal (PAM, SIDRA Table 1613, `1974–2025`), Territorial Genealogy (`1872–2010`), and Municipal Digital Meshes: https://apisidra.ibge.gov.br/ and https://www.ibge.gov.br/
3. **UCDP/PRIO** Armed Conflict Dataset v25.1 (`1946–2024`): https://ucdp.uu.se/downloads/
4. **Albright, Berkoh-Oforiwaa & Huybers (*PNAS* 2026)** Zenodo archive (`10.5281/zenodo.22032339`, used in Supplementary Information §S4): https://doi.org/10.5281/zenodo.22032339

Copyrighted third-party source images and PDFs (e.g., *Pereira et al. 1996* Fig. 2 scan and *IBGE 2011* PDF) are **not redistributed** in this repository.

---

## Quickstart Reproduction

### Software Environment
- **Python 3.10+**: `pip install -r requirements.txt` (`numpy`, `pandas`, `scipy`, `matplotlib`, `python-docx`, `lxml`).
- **R 4.4.1 (optional — only needed to re-execute CRAN `HonestDiD 0.2.8` from scratch)**: `HonestDiD 0.2.8`, `jsonlite`, `Rglpk`, `CVXR`, `TruncatedNormal`, `highs`, `clarabel`, `lpSolveAPI`. All 33 official CRAN `HonestDiD 0.2.8` input matrices and outputs are archived in `results/v2/v2_3_honestdid_payloads_and_rerun.json`.

### Run Steps

```bash
# 1. Run pure-Python unit tests (portable without R installed; < 1 s)
python tests/test_v2_ppml_conley.py

# 2. Reproduce all 5 publication figures (PNG + Vector PDF, 7.0 in, >= 8 pt)
python code/v2_13_make_figures.py --subset all

# 3. Reconcile canonical all-43 stratified WCB summaries and rebuild SI tables (~4 s)
python code/v2_16_v2_3_1_reconcile.py

# 4. Export and audit coauthor Word manuscript (.docx with native OMML equations)
python code/v2_17_export_coauthor_docx.py

# 5. (Optional) Full end-to-end re-estimation (requires R HonestDiD 0.2.8 for R bounds)
python code/v2_10_run_pillar1_bahia.py
python code/v2_11_run_pillar2_global.py
python code/v2_12_run_auxiliary_modules.py
python code/v2_15_run_v2_3_amendments.py
python code/v2_16_v2_3_1_reconcile.py
```

---

## Repository Structure

```text
cacao-moniliophthora-invasion-margins/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── protocol/                     # Locally hash-sealed pre-execution plan, receipt & amendment log
├── code/                         # Estimators, R HonestDiD bridge, pipeline, figures & DOCX exporter
├── tests/                        # Automated unit test suites (20/20 passing)
├── data/
│   ├── v2/                       # Closed Bahia/ES AMC panels, exposure table, pathogen registry
│   ├── curated/                  # Harmonized FAOSTAT, IBGE state, and Ghana Albright tables
│   └── raw/ibge_malhas/          # Open IBGE municipal meshes & municipal seat coords (kelvins/municipios-brasileiros) for Fig. 2A
├── results/v2/                   # Machine-readable JSON/CSV/NPZ results & 5 PNG/PDF figures
└── manuscript/                   # Full manuscript and programmatic Supplementary Information (MD)
```

---

## Funding & USDA Notice

This work was supported by the U.S. Department of Agriculture, Agricultural Research Service, In-House Projects Nos. 8042-21220-258-000-D and 8042-21000-303-000-D. Mention of any trade names or commercial products in this article is solely for the purpose of providing specific information and does not imply recommendation or endorsement by the U.S. Department of Agriculture. USDA is an equal opportunity provider and employer, and all agency services are available without discrimination.
