"""V2 Foundation Step 2: Version-Locked UCDP/PRIO v25.1 Integration +
Source-Traceable 57-Country x 6-Pathogen Evidence Ledger + Comparator Crop-Support Audit.

Provenance statement:
- Re-audited from external phytopathological records and version-locked UCDP/PRIO ACD v25.1
  after prior exploratory Stage 0 exposure (disclosed; not an outcome-blind independent survey).
- Classification section imports metadata columns ONLY via read_csv(usecols=...) — reads NO
  cacao production/area/yield outcomes. Comparator crop-support & calendar completeness audit
  at the end reads non-missingness flags (.notna()) only, performing zero causal estimation.
- Separates observation, sampling, diagnostic-confirmation, regional-establishment, and
  publication/acceptance years; never auto-copies observation year into diagnostic confirmation.
- Emits both wide 57-country table (v2_registry_evidence_table.csv), long 342-row
  country x pathogen source-traceable ledger (v2_registry_evidence_long_342.csv),
  and source catalog (v2_source_catalog.csv).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
from _env import bootstrap_env

bootstrap_env()

import hashlib
import io
import json
import zipfile
import numpy as np
import pandas as pd

RAW_V2 = ROOT / "data" / "raw" / "ucdp_v25_1"
RAW_V2.mkdir(parents=True, exist_ok=True)
V2_DIR = ROOT / "data" / "v2"
V2_DIR.mkdir(parents=True, exist_ok=True)
CUR = ROOT / "data" / "curated"

UCDP_URL = "https://ucdp.uu.se/downloads/ucdpprio/ucdp-prio-acd-251-csv.zip"
UCDP_ZIP = RAW_V2 / "ucdp-prio-acd-251-csv.zip"
EXPECTED_UCDP_SHA256 = "b49f7e80510d8a5779a52d872aef5b26456b3f5cbdd3ec32031339488e81813f"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(65536), b""):
            h.update(ch)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. Load & SHA-256 Verify Official UCDP/PRIO Armed Conflict Dataset v25.1
#    (Includes all 4 ACD conflict types: extrasystemic, interstate, intrastate,
#     internationalized internal; gwno_loc = ACD location/incompatibility code!)
# ---------------------------------------------------------------------------
if not UCDP_ZIP.exists():
    import requests  # lazy import only if downloading live
    print(f"[FETCH] Downloading official UCDP/PRIO v25.1: {UCDP_URL}", flush=True)
    r = requests.get(UCDP_URL, timeout=30)
    r.raise_for_status()
    UCDP_ZIP.write_bytes(r.content)

ucdp_sha = sha256_file(UCDP_ZIP)
assert ucdp_sha == EXPECTED_UCDP_SHA256, f"UCDP SHA-256 mismatch: {ucdp_sha} != {EXPECTED_UCDP_SHA256}"
with zipfile.ZipFile(UCDP_ZIP, "r") as zf:
    csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
    ucdp_df = pd.read_csv(io.BytesIO(zf.read(csv_names[0])))
print(f"[UCDP v25.1] Verified SHA-256={ucdp_sha[:16]}... | {len(ucdp_df):,} rows ({ucdp_df['year'].min()}-{ucdp_df['year'].max()})", flush=True)

COUNTRY_TO_GWNO_ISO3 = {
    "Angola": (540, "AGO"),
    "Belize": (80, "BLZ"),
    "Benin": (434, "BEN"),
    "Bolivia (Plurinational State of)": (145, "BOL"),
    "Brazil": (140, "BRA"),
    "Cameroon": (471, "CMR"),
    "Central African Republic": (482, "CAF"),
    "Colombia": (100, "COL"),
    "Comoros": (581, "COM"),
    "Congo": (484, "COG"),
    "Costa Rica": (94, "CRI"),
    "Côte d'Ivoire": (437, "CIV"),
    "Cuba": (40, "CUB"),
    "Democratic Republic of the Congo": (490, "COD"),
    "Dominica": (54, "DMA"),
    "Dominican Republic": (42, "DOM"),
    "Ecuador": (130, "ECU"),
    "El Salvador": (92, "SLV"),
    "Equatorial Guinea": (411, "GNQ"),
    "Fiji": (950, "FJI"),
    "Gabon": (481, "GAB"),
    "Ghana": (452, "GHA"),
    "Grenada": (55, "GRD"),
    "Guatemala": (90, "GTM"),
    "Guinea": (438, "GIN"),
    "Guyana": (110, "GUY"),
    "Haiti": (41, "HTI"),
    "Honduras": (91, "HND"),
    "India": (750, "IND"),
    "Indonesia": (850, "IDN"),
    "Jamaica": (51, "JAM"),
    "Liberia": (450, "LBR"),
    "Madagascar": (580, "MDG"),
    "Malaysia": (820, "MYS"),
    "Mexico": (70, "MEX"),
    "Nicaragua": (93, "NIC"),
    "Nigeria": (475, "NGA"),
    "Panama": (95, "PAN"),
    "Papua New Guinea": (910, "PNG"),
    "Peru": (135, "PER"),
    "Philippines": (840, "PHL"),
    "Saint Lucia": (56, "LCA"),
    "Saint Vincent and the Grenadines": (57, "VCT"),
    "Samoa": (990, "WSM"),
    "Sao Tome and Principe": (403, "STP"),
    "Sierra Leone": (451, "SLE"),
    "Solomon Islands": (940, "SLB"),
    "Sri Lanka": (780, "LKA"),
    "Suriname": (115, "SUR"),
    "Thailand": (800, "THA"),
    "Timor-Leste": (860, "TLS"),
    "Togo": (461, "TGO"),
    "Trinidad and Tobago": (52, "TTO"),
    "Uganda": (500, "UGA"),
    "United Republic of Tanzania": (510, "TZA"),
    "Vanuatu": (935, "VUT"),
    "Venezuela (Bolivarian Republic of)": (101, "VEN"),
}

# Mechanical gwno_loc country-year lookup across ALL 4 UCDP conflict types (1961-2024)
ucdp_61_24 = ucdp_df[ucdp_df["year"].between(1961, 2024)].copy()
gwno_conflict_years = {}
for _, row in ucdp_61_24.iterrows():
    yr = int(row["year"])
    inten = int(row["intensity_level"])  # per-conflict intensity: 1 = 25-999 deaths, 2 = >=1000 war
    for tok in str(row["gwno_loc"]).split(","):
        tok = tok.strip()
        if not tok or not tok.isdigit():
            continue
        gw = int(tok)
        d = gwno_conflict_years.setdefault(gw, {"any_25": set(), "war_1000": set()})
        d["any_25"].add(yr)
        if inten >= 2:
            d["war_1000"].add(yr)

# Machine-readable pre-independence territorial conflict lookup (Timor-Leste under Indonesia gwno=850!)
timor_terr_rows = ucdp_61_24[ucdp_61_24["territory_name"].astype(str).str.contains("East Timor", case=False, na=False)]
timor_pre_indep_any = [int(y) for y in sorted(timor_terr_rows["year"].astype(int).unique())]
timor_pre_indep_war = [int(y) for y in sorted(timor_terr_rows[timor_terr_rows["intensity_level"] >= 2]["year"].astype(int).unique())]
print(f"[UCDP Timor-Leste Territorial Check] Pre-2002 territory_name='East Timor' under gwno=850: {len(timor_pre_indep_any)} yrs ({timor_pre_indep_any[:5]}..{timor_pre_indep_any[-3:]}), war={len(timor_pre_indep_war)} yrs", flush=True)

# ---------------------------------------------------------------------------
# 2. Source Catalog (every country x pathogen decision links to an explicit source_id!)
# ---------------------------------------------------------------------------
SOURCE_CATALOG = [
    ("SRC_PLOETZ_2016", "Ploetz (2016), Cacao Diseases: A History of Old Enemies and New Encounters, Ch. 2", "https://doi.org/10.1007/978-3-319-24789-2_2", "Global distribution & chronology review through 2015/2016 (pp. 33-59)", "2026-11-28"),
    ("SRC_EPPO_CACAONET_2024_C1", "Ploetz (2016) Ch. 2 (pp. 33-59); CacaoNet Safe Movement Guidelines (2024, relevant pathogen distribution sections; p. 59 for Phytophthora spp.); EPPO Global Database distribution records (MONPRO, CRNPPE, PHYTMG, AROCCR)", "https://gd.eppo.int/taxon/MONPRO/distribution", "Primary C1 (N=12) checked-source disposition (note: source update dates vary, e.g. EPPO MONPRO 2019-10-11, CacaoNet 2024; see v2_c1_controls_provenance_audit.csv)", "2026-11-29"),
    ("SRC_PHILLIPS_WILKINSON_2007", "Phillips-Mora & Wilkinson (2007), Phytopathology 97(12):1644-1647 (p. 1645)", "https://doi.org/10.1094/PHYTO-97-12-1644", "M. roreri Mesoamerican chronology (Costa Rica 1978, Nicaragua 1980, Honduras 1997, Guatemala 2002 via J. Sanchez pers. comm., Belize 2004, Mexico 2005); EPPO GT also references earlier unverified CABI/Campollo citations", "2026-11-30"),
    ("SRC_PHILLIPS_2007", "Phillips-Mora et al. (2007), Plant Pathology 56:911-922", "https://doi.org/10.1111/j.1365-3059.2007.01646.x", "M. roreri biogeography and Andean/tropical America distribution (Peru 1988)", "2026-11-28"),
    ("SRC_PHILLIPS_2006_BZ", "Phillips-Mora et al. (2006), Plant Pathology 55:584", "https://doi.org/10.1111/j.1365-3059.2006.01378.x", "First report M. roreri Belize (2004)", "2026-11-28"),
    ("SRC_PHILLIPS_2006_MX", "Phillips-Mora et al. (2006), Plant Pathology 55:584", "https://doi.org/10.1111/j.1365-3059.2006.01418.x", "First report M. roreri Mexico (2005)", "2026-11-28"),
    ("SRC_PHILLIPS_2015_BO", "Phillips-Mora et al. (2015), New Disease Reports 31:29", "https://doi.org/10.5197/j.2044-0588.2015.031.029", "First report M. roreri Bolivia (2012)", "2026-11-28"),
    ("SRC_JOHNSON_2017_JM", "Johnson et al. (2017), New Disease Reports 36:2", "https://doi.org/10.5197/j.2044-0588.2017.036.002", "First report M. roreri Jamaica (2016)", "2026-11-28"),
    ("SRC_PEREIRA_1989_1996", "Pereira et al. (1989) Agrotropica 1(1):79-81; (1990) Trop. Agric. 67:188-189; Pereira, Almeida & Santos (1996) Crop Protection 15:743-752", "https://doi.org/10.1016/S0261-2194(96)00049-X", "Bahia M. perniciosa 1989 discovery, Camacan pre-1989 caveat, Fig. 2 spread", "2026-11-28"),
    ("SRC_MAPA_2021_BR_MR", "MAPA Brazil Portaria No. 372 (dated 3 Aug 2021, published 5 Aug 2021, State of Acre quarantine) & Portaria No. 249 (4 Aug 2021); MAPA 2022 Retrospective (Tabatinga/Amazonas)", "https://www.gov.br/agricultura/pt-br/assuntos/sanidade-animal-e-vegetal/sanidade-vegetal/planos-de-contingencia-pragas-ausentes/PORTARIA_N__372__DE_3_DE_AGOSTO_DE_2021_declaraodequarentena.pdf", "Acre (2021) State quarantine & Amazonas/Tabatinga (2022) M. roreri frontline phytosanitary records", "2026-11-29"),
    ("SRC_MAPA_2022_AM_MR", "MAPA Brazil 2022 Retrospective (Seguranca dos Alimentos: confirmed Tabatinga/Amazonas M. roreri outbreak)", "https://www.gov.br/agricultura/pt-br/campanhas/expirados/retrospectiva-2022/seguranca-dos-alimentos", "2022 Amazonas (Tabatinga) M. roreri official detection record", "2026-11-29"),
    ("SRC_KELLY_2009_LC", "Kelly, Reeder, Rhodes & Edwards (2009), Plant Pathology 58:798 / NDRS 18:16 (2008)", "https://doi.org/10.1111/j.1365-3059.2009.02024.x", "Saint Lucia M. perniciosa: Nov 2006 obs, May 2007 samples, Oct 2008 accept, 2009 pub", "2026-11-28"),
    ("SRC_BRASIER_1979_PMEG", "Brasier & Griffin (1979); Guest (2007) Phytopathology 97:1650; Akrofi (2015) Forest Phytophthoras 3(1)", "https://doi.org/10.1094/PHYTO-97-12-1650", "Post-1979 taxonomic split of P. megakarya from P. palmivora (Togo 1982, Ghana 1985)", "2026-11-28"),
    ("SRC_NYASSE_1999_STP", "Nyasse et al. (1999), Mycological Research 103:1225-1234", "https://doi.org/10.1017/S0953756299008369", "P. megakarya isolates confirmed in Sao Tome and Principe (arrival date unknown)", "2026-11-28"),
    ("SRC_YEN_2010_PNG", "Yen, Waters & Hamilton (2010), Risk Analysis 30:293-309", "https://doi.org/10.1111/j.1539-6924.2009.01297.x", "March 2006 C. cramerella detection in East New Britain, PNG", "2026-11-28"),
    ("SRC_MCB_MYS", "Malaysian Cocoa Board / Ploetz (2016)", "https://croped.koko.my/article/details/3", "C. cramerella Sabah 1980, Sarawak 1983, Peninsular Malaysia 1986", "2026-11-28"),
    ("SRC_EPPO_DR_MIN", "EPPO Global Database CRNPPE (DO) vs Dominican Ministry of Agriculture Regulated Pests List (2020, p.7)", "https://gd.eppo.int/taxon/CRNPPE/distribution/DO", "Source conflict: EPPO lists present (1990/CABI Map 037); Ministry 2020 lists absent", "2026-11-28"),
    ("SRC_EPPO_ACIAR_WS", "EPPO AROCCR (WS) vs ACIAR Cocoa Pod Borer Fact Sheet #175", "https://gd.eppo.int/taxon/AROCCR/distribution/WS", "EPPO lists C. cramerella present; ACIAR notes non-damaging pod-rind biotype", "2026-11-28"),
    ("SRC_EPPO_TH_CPB", "EPPO AROCCR (TH) / Bradley (1986) / Keane & Prior (1991)", "https://gd.eppo.int/taxon/AROCCR/distribution/TH", "C. cramerella present (undated cacao host/biotype caveat) & VSD range", "2026-11-28"),
    ("SRC_EPPO_SB_VU", "EPPO AROCCR (SB, VU) & ACIAR Fact Sheet #175", "https://gd.eppo.int/taxon/AROCCR/distribution", "Listed 'Absent, unreliable record' in EPPO; skin-mining biotype note for Solomon Is.", "2026-11-28"),
    ("SRC_EVANS_2002_VC", "Evans (2002) / EPPO Global Database CRNPPE (VC)", "https://gd.eppo.int/taxon/CRNPPE/distribution/VC", "Undated M. perniciosa presence record for Saint Vincent and the Grenadines", "2026-11-29"),
    ("SRC_IPPC_CGB_DM", "Cocoa Growers' Bulletin 32 (1981) & IPPC Dominica Regulated Pest List", "https://www.ippc.int/en/countries/dominica/publications/2012/12/pest-list-of-the-commonwealth-of-dominica/", "Undated M. perniciosa presence record for Dominica", "2026-11-29"),
    ("SRC_CACAONET_2024_PMEG", "CacaoNet Safe Movement Guidelines (2024, p. 59 for Phytophthora spp.) vs historical regional suitability/CABI overlap flags", "https://www.cacaonet.org/fileadmin/templates/CacaoNet/Uploads/publications/Safe_Movement_Guidelines_2024_ENGLISH_VERSION.pdf", "CacaoNet p. 59 excludes AGO/BEN/CAF/COG/COD/GIN for P. megakarya; retained ONLY as unverified sensitivity flag", "2026-11-29"),
    ("SRC_CACAONET_2024_AO_MP", "CacaoNet Safe Movement Guidelines (2024, p. 47) & EPPO Global Database CRNPPE (AO)", "https://gd.eppo.int/taxon/CRNPPE/distribution/AO", "2019 M. perniciosa fruiting-body detection on unidentified non-cacao branches in Angola (reported 2024), distinct from confirmed cacao-plantation invasion", "2026-11-30"),
    ("SRC_MULLER_2016_CSSV", "Muller (2016), Cacao Swollen Shoot Virus (CSSV): History, Biology, and Genome, Cacao Diseases Ch. 10", "https://doi.org/10.1007/978-3-319-24789-2_10", "West African CSSV distribution (GHA, CIV, TGO, NGA, SLE)", "2026-11-29"),
    ("SRC_MCMAHON_2016_VSD", "McMahon & Purwantara (2016), Vascular Streak Dieback (Ceratobasidium theobromae), Cacao Diseases Ch. 9 (pp. 307-335); Keane & Prior (1991); Chandra Mohanan & Kaveriappa (1981)", "https://doi.org/10.1007/978-3-319-24789-2_9", "Asian/Oceanian VSD range incl. India (Kerala ~1981), THA, IDN, MYS, PNG, PHL", "2026-11-29"),
    ("SRC_USAID_HTI_CUB", "USAID/SECID Haiti plant health surveys & Cuba cushion-gall differentiation (Ploetz 2016 Ch. 2)", "https://doi.org/10.1007/978-3-319-24789-2_2", "No confirmed M. perniciosa; historical cushion-gall / green point gall confusion noted", "2026-11-28"),
    ("SRC_UCDP_V25_1", "UCDP/PRIO Armed Conflict Dataset v25.1 (1946-2024) & Codebook v25.1", "https://ucdp.uu.se/downloads/ucdpprio/ucdp-prio-acd-251.pdf", "Mechanical gwno_loc (incompatibility location) across all 4 conflict types + East Timor territorial check", "2026-11-29"),
]
df_src = pd.DataFrame(SOURCE_CATALOG, columns=["source_id", "citation", "url_or_doi", "page_or_section", "access_date"])
df_src.to_csv(V2_DIR / "v2_source_catalog.csv", index=False)

# ---------------------------------------------------------------------------
# 3. Build 57-Country Wide Table + 342-Row Source-Traceable Long Ledger
#    Strictly import metadata columns ONLY via usecols= (ZERO outcome columns!)
# ---------------------------------------------------------------------------
META_COLS = ["country_fao", "area_code", "continent", "status", "pathogen_species", "pathogen_guild", "t0", "t0_alt", "primary_citation", "primary_doi"]
v1_reg = pd.read_csv(CUR / "cacao_invasion_registry.csv", usecols=META_COLS)

CSSV_SET = {"Ghana", "Côte d'Ivoire", "Togo", "Nigeria", "Sierra Leone"}
VSD_SET = {"Indonesia", "Malaysia", "Papua New Guinea", "Philippines", "India", "Thailand"}
UNVERIFIED_PMEG_SENSITIVITY_FLAG = {"Angola", "Benin", "Central African Republic", "Congo", "Democratic Republic of the Congo", "Guinea"}

# Exact per-country treated date table (NO auto-copying of t0_obs into t0_diag_confirm_year!)
# Tuple: (t0_obs, t0_sample, t0_diag_confirm, t0_regional_estab, t0_pub_accept, source_id, ev_quality, scope, note, doi)
TREATED_EXACT_DATES = {
    "Brazil": (1989, 1989, 1989, None, 1989, "SRC_PEREIRA_1989_1996", "primary_first_report_with_predetection_caveat", "subnational_major_belt_bahia", "Pereira et al. (1989) Agrotropica 1(1):79-81; (1990) Trop. Agric. 67:188-189; (1996) Crop Protection 15:743-752 (May 1989 Urucuca, Oct 1989 Camacan pre-1989 infection & eradication caveat); Acre 2021 / Amazonas 2022 M. roreri EMBRAPA/MAPA", "10.1016/S0261-2194(96)00049-X"),
    "Togo": (1982, None, None, None, 1982, "SRC_BRASIER_1979_PMEG", "secondary_post1979_taxonomic_caveat", "national_post1979_detection", "Post-1979 detection after Brasier & Griffin (1979) split P. megakarya from P. palmivora; true arrival year unknown", "10.1094/PHYTO-97-12-1650"),
    "Ghana": (1985, None, None, None, 1985, "SRC_BRASIER_1979_PMEG", "secondary_post1979_taxonomic_caveat", "national_post1979_detection", "Post-1979 detection after Brasier & Griffin (1979) split P. megakarya from P. palmivora; true arrival year unknown", "10.5399/osu/fp.3.1.3386"),
    "Côte d'Ivoire": (1993, None, None, 2003, 2016, "SRC_PLOETZ_2016", "secondary_review", "national", "Border incursion ~1993; interior establishment ~2003 (Ploetz 2016)", "10.1007/978-3-319-24789-2_2"),
    "Indonesia": (1991, None, None, 1993, 2016, "SRC_PLOETZ_2016", "secondary_review", "subnational_sulawesi_boom", "Historically present N. Sulawesi/Java (1860s); 1991-1993 S./C. Sulawesi boom invasion (Ploetz 2016)", "10.1007/978-3-319-24789-2_2"),
    "Papua New Guinea": (2006, 2006, 2006, None, 2010, "SRC_YEN_2010_PNG", "primary_journal_report", "subnational_enb_province", "Yen et al. (2010) Risk Analysis 30:293-309: March 2006 detection & confirmation in East New Britain", "10.1111/j.1539-6924.2009.01297.x"),
    "Malaysia": (1980, 1980, 1980, 1986, 2016, "SRC_MCB_MYS", "secondary_review", "subnational_sabah_1980_peninsular_1986", "Aug 1980 Tawau, Sabah; 1983 Sarawak; 1986 Peninsular Malaysia (Malaysian Cocoa Board / Ploetz 2016)", "10.1007/978-3-319-24789-2_2"),
    "Saint Lucia": (2006, 2007, None, None, 2008, "SRC_KELLY_2009_LC", "primary_first_report", "national_island", "Kelly et al. (2009) Plant Pathology 58:798 (NDRS 18:16): Nov 2006 symptoms obs; May 2007 samples sent; exact diagnostic date unstated; NDRS accepted Oct 2008; Plant Pathology pub 2009", "10.1111/j.1365-3059.2009.02024.x"),
    "Costa Rica": (1978, None, None, None, 2007, "SRC_PHILLIPS_WILKINSON_2007", "published_chronology", "national", "Phillips-Mora & Wilkinson (2007) Phytopathology 97(12):1644-1647 (p. 1645); Phillips-Mora et al. (2007) Plant Pathology 56:911-922", "10.1094/PHYTO-97-12-1644"),
    "Nicaragua": (1980, None, None, None, 2007, "SRC_PHILLIPS_WILKINSON_2007", "published_chronology", "national", "Phillips-Mora & Wilkinson (2007) Phytopathology 97(12):1644-1647 (p. 1645); Phillips-Mora et al. (2007) Plant Pathology 56:911-922", "10.1094/PHYTO-97-12-1644"),
    "Peru": (1988, None, None, None, 2007, "SRC_PHILLIPS_2007", "biogeography_review", "national", "Phillips-Mora et al. (2007) Plant Pathology 56:911-922", "10.1111/j.1365-3059.2007.01646.x"),
    "Honduras": (1997, None, None, None, 2007, "SRC_PHILLIPS_WILKINSON_2007", "published_chronology", "national", "Phillips-Mora & Wilkinson (2007) Phytopathology 97(12):1644-1647 (p. 1645); Phillips-Mora et al. (2007) Plant Pathology 56:911-922", "10.1094/PHYTO-97-12-1644"),
    "Guatemala": (2002, None, None, None, 2007, "SRC_PHILLIPS_WILKINSON_2007", "published_chronology_pers_comm", "national", "Phillips-Mora & Wilkinson (2007) Phytopathology 97(12):1644-1647 (p. 1645; published chronology reporting 2002 based on J. Sanchez personal communication, not independent diagnostic proof; EPPO GT also references earlier CABI/Campollo citations)", "10.1094/PHYTO-97-12-1644"),
    "Belize": (2004, 2004, None, None, 2006, "SRC_PHILLIPS_2006_BZ", "primary_first_report", "national", "Phillips-Mora et al. (2006) Plant Pathology 55:584", "10.1111/j.1365-3059.2006.01378.x"),
    "Mexico": (2005, 2005, None, None, 2006, "SRC_PHILLIPS_2006_MX", "primary_first_report", "national", "Phillips-Mora et al. (2006) Plant Pathology 55:584", "10.1111/j.1365-3059.2006.01418.x"),
    "El Salvador": (2009, None, None, None, 2016, "SRC_PLOETZ_2016", "secondary_review", "national", "Ploetz (2016) Cacao Diseases (pp. 33-59) & CacaoNet (2010) cite ~2009 report; t0_alt=2006 is a prespecified unverified earlier-entry sensitivity coding without primary-source date confirmation", "10.1007/978-3-319-24789-2_2"),
    "Bolivia (Plurinational State of)": (2012, 2012, None, None, 2015, "SRC_PHILLIPS_2015_BO", "primary_first_report", "national", "Phillips-Mora et al. (2015) New Disease Reports 31:29", "10.5197/j.2044-0588.2015.031.029"),
    "Jamaica": (2016, 2016, None, None, 2017, "SRC_JOHNSON_2017_JM", "primary_first_report", "national", "Johnson et al. (2017) New Disease Reports 36:2", "10.5197/j.2044-0588.2017.036.002"),
}

rows = []
long_rows = []
for _, r in v1_reg.iterrows():
    c = r["country_fao"]
    gw, iso3 = COUNTRY_TO_GWNO_ISO3[c]
    u_info = gwno_conflict_years.get(gw, {"any_25": set(), "war_1000": set()})
    yrs_25 = sorted(u_info["any_25"])
    yrs_1000 = sorted(u_info["war_1000"])

    # Pre-independence territorial conflict coverage (Timor-Leste under gwno=850)
    terr_pre_indep_yrs = len(timor_pre_indep_any) if c == "Timor-Leste" else 0
    terr_pre_indep_war_yrs = len(timor_pre_indep_war) if c == "Timor-Leste" else 0
    sovereignty_caveat = (c == "Timor-Leste")
    full_1961_2024_conflict_free_terr = (len(yrs_25) == 0) and (terr_pre_indep_yrs == 0)
    full_1961_2024_zerowar_terr = (len(yrs_1000) == 0) and (terr_pre_indep_war_yrs == 0)

    # Per-pathogen dict: status, evidence_status, source_id, note
    # Truthful temporal coverage: default non-C1 rows linked to Ploetz (2016) cover through 2015/2016
    # only; the 12 primary C1 controls are explicitly updated below to SRC_EPPO_CACAONET_2024_C1 (through 2024/2026).
    agents = {
        "M_roreri": ("no_report_in_sources", "no_report_in_ploetz2016_post2016_unaudited", "SRC_PLOETZ_2016", "No report in Ploetz (2016) through 2015/2016; post-2016 not exhaustively re-audited outside C1/treated"),
        "M_perniciosa": ("no_report_in_sources", "no_report_in_ploetz2016_post2016_unaudited", "SRC_PLOETZ_2016", "No report in Ploetz (2016) through 2015/2016; post-2016 not exhaustively re-audited outside C1/treated"),
        "P_megakarya": ("no_report_in_sources", "no_report_in_ploetz2016_post2016_unaudited", "SRC_PLOETZ_2016", "No report in Ploetz (2016) through 2015/2016; post-2016 not exhaustively re-audited outside C1/treated"),
        "C_cramerella": ("no_report_in_sources", "no_report_in_ploetz2016_post2016_unaudited", "SRC_PLOETZ_2016", "No report in Ploetz (2016) through 2015/2016; post-2016 not exhaustively re-audited outside C1/treated"),
        "CSSV": (
            ("present_co_circulating", "secondary_compendium", "SRC_MULLER_2016_CSSV", "West African CSSV co-circulating range (Muller 2016 Ch. 10)")
            if c in CSSV_SET else ("no_report_in_sources", "no_report_in_ploetz2016_post2016_unaudited", "SRC_MULLER_2016_CSSV", "Not in documented West African CSSV range (Muller 2016 Ch. 10)")
        ),
        "VSD": (
            ("present_co_circulating", "secondary_compendium", "SRC_MCMAHON_2016_VSD", "Asian/Oceanian VSD range (McMahon & Purwantara 2016 Ch. 9, pp. 307-335)")
            if c in VSD_SET else ("no_report_in_sources", "no_report_in_ploetz2016_post2016_unaudited", "SRC_MCMAHON_2016_VSD", "Not in documented VSD range (McMahon & Purwantara 2016 Ch. 9, pp. 307-335)")
        ),
    }

    absence_evidence = ""
    if c == "Haiti":
        absence_evidence = "USAID/SECID plant health surveys report M. perniciosa absent (cushion gall confusion noted)"
        agents["M_perniciosa"] = ("no_report_in_sources", "survey_reported_absent", "SRC_USAID_HTI_CUB", absence_evidence)
    elif c == "Cuba":
        absence_evidence = "Historical confusion with green point gall (Albonectria rigidiuscula); no confirmed M. perniciosa"
        agents["M_perniciosa"] = ("no_report_in_sources", "historical_misidentification_cleared", "SRC_USAID_HTI_CUB", absence_evidence)
    elif c == "Timor-Leste":
        absence_evidence = "UCDP sovereignty caveat: pre-2002 East Timor conflict (18 yrs: 1975-88, 1992, 1997-99) coded under Indonesia gwno=850; independent gwno=860 starts 2002"
    elif c == "Solomon Islands":
        absence_evidence = "EPPO AROCCR lists C. cramerella 'Absent, unreliable record'; ACIAR notes skin-mining/non-damaging biotype caveat"
        agents["C_cramerella"] = ("no_report_in_sources", "eppo_absent_unreliable_record", "SRC_EPPO_SB_VU", absence_evidence)
    elif c == "Vanuatu":
        absence_evidence = "EPPO AROCCR lists C. cramerella 'Absent, unreliable record'"
        agents["C_cramerella"] = ("no_report_in_sources", "eppo_absent_unreliable_record", "SRC_EPPO_SB_VU", absence_evidence)

    event_scope = "none"
    t0_obs = t0_sample = t0_diag = t0_reg_estab = t0_pub = t0_alt = None
    source_conflict = False
    ev_quality = "secondary_compendium"
    v2_role = "control_no_documented_focal_agent"
    src_id_country = "SRC_PLOETZ_2016"
    src_note = "No documented 1961-2024 report of 4 focal agents in consulted sources (Ploetz 2016 / EPPO / CacaoNet 2024)"
    doi_v2 = "10.1007/978-3-319-24789-2_2"

    if r["status"] == "always_endemic":
        v2_role = "always_endemic_pre1961"
        event_scope = "endemic_baseline"
        ev_quality = "compendium_endemic"
        src_note = f"Pre-1961 endemic baseline ({r['pathogen_species']}); Ploetz (2016)"
        sp = str(r["pathogen_species"])
        if "roreri" in sp:
            agents["M_roreri"] = ("endemic_pre1961", "compendium_endemic", "SRC_PLOETZ_2016", src_note)
        if "perniciosa" in sp:
            agents["M_perniciosa"] = ("endemic_pre1961", "compendium_endemic", "SRC_PLOETZ_2016", src_note)
        if "megakarya" in sp:
            agents["P_megakarya"] = ("endemic_pre1961", "compendium_endemic", "SRC_PLOETZ_2016", src_note)
        if "cramerella" in sp:
            agents["C_cramerella"] = ("endemic_pre1961", "compendium_endemic", "SRC_PLOETZ_2016", src_note)
    elif c in TREATED_EXACT_DATES:
        t0_obs, t0_sample, t0_diag, t0_reg_estab, t0_pub, src_id_country, ev_quality, event_scope, src_note, doi_v2 = TREATED_EXACT_DATES[c]
        t0_alt = int(r["t0_alt"]) if pd.notna(r["t0_alt"]) else (t0_reg_estab if t0_reg_estab is not None else t0_obs)
        if c == "Brazil":
            v2_role = "treated_invaded_subnat_belt"
            agents["M_perniciosa"] = ("invaded_subnat_major_belt", ev_quality, "SRC_PEREIRA_1989_1996", src_note)
            agents["M_roreri"] = ("invaded_2021_acre_2022_amazonas_frontline", "primary_nppo_alert", "SRC_MAPA_2021_BR_MR", "MAPA Portaria No. 372 (dated 3 Aug 2021, pub 5 Aug 2021, State of Acre quarantine) & MAPA 2022 Retrospective (Tabatinga/Amazonas, SRC_MAPA_2022_AM_MR)")
        elif c in ("Togo", "Ghana"):
            v2_role = "treated_taxonomic_split_caveat"
            agents["P_megakarya"] = ("invaded_taxonomic_caveat", ev_quality, src_id_country, src_note)
        elif c == "Côte d'Ivoire":
            v2_role = "treated_invaded_documented"
            agents["P_megakarya"] = ("invaded_dated", ev_quality, src_id_country, src_note)
        elif c == "Indonesia":
            v2_role = "treated_subnat_boom_caveat"
            agents["C_cramerella"] = ("invaded_subnat_boom", ev_quality, src_id_country, src_note)
        elif c in ("Papua New Guinea", "Malaysia"):
            v2_role = "treated_invaded_documented"
            agents["C_cramerella"] = ("invaded_dated", ev_quality, src_id_country, src_note)
        elif c == "Saint Lucia":
            v2_role = "treated_invaded_documented"
            agents["M_perniciosa"] = ("invaded_dated", ev_quality, src_id_country, src_note)
        else:
            v2_role = "treated_invaded_documented"
            agents["M_roreri"] = ("invaded_dated", ev_quality, src_id_country, src_note)
    else:
        if c == "Sao Tome and Principe":
            v2_role = "excluded_present_undated"
            ev_quality = "primary_molecular_study"
            src_id_country = "SRC_NYASSE_1999_STP"
            src_note = "Nyasse et al. (1999) Mycological Research: P. megakarya isolates confirmed; arrival date unknown -> exclude"
            doi_v2 = "10.1017/S0953756299008369"
            agents["P_megakarya"] = ("present_undated", ev_quality, src_id_country, src_note)
        elif c == "Saint Vincent and the Grenadines":
            v2_role = "excluded_present_undated"
            ev_quality = "secondary_compendium"
            src_id_country = "SRC_EVANS_2002_VC"
            src_note = "CABI/EPPO CRNPPE (VC) & Evans (2002): M. perniciosa recorded pre-2002; arrival date uncertain -> exclude"
            doi_v2 = ""
            agents["M_perniciosa"] = ("present_undated", ev_quality, src_id_country, src_note)
        elif c == "Dominica":
            v2_role = "excluded_present_undated"
            ev_quality = "compendium_posting_date_caveat"
            src_id_country = "SRC_IPPC_CGB_DM"
            src_note = "Cocoa Growers Bulletin 32 (1981) & IPPC Dominica records list M. perniciosa (exact arrival date unverified) -> exclude"
            doi_v2 = ""
            agents["M_perniciosa"] = ("present_undated", ev_quality, src_id_country, src_note)
        elif c == "Dominican Republic":
            source_conflict = True
            v2_role = "control_source_conflict_flagged"
            ev_quality = "conflicting_eppo_vs_national_ministry"
            src_id_country = "SRC_EPPO_DR_MIN"
            src_note = "SOURCE CONFLICT: EPPO CRNPPE lists M. perniciosa present (1990/CABI Map 037), whereas Dominican Ministry of Agriculture 2020 Regulated Pests List (p.7) lists absent"
            doi_v2 = ""
            agents["M_perniciosa"] = ("source_conflict", ev_quality, src_id_country, src_note)
        elif c == "Samoa":
            source_conflict = True
            v2_role = "control_biotype_or_overlap_flagged"
            ev_quality = "eppo_vs_aciar_biotype"
            src_id_country = "SRC_EPPO_ACIAR_WS"
            src_note = "EPPO AROCCR lists C. cramerella present; ACIAR Fact Sheet #175 notes distinct pod-rind-only/non-damaging biotype caveat"
            doi_v2 = ""
            agents["C_cramerella"] = ("present_non_damaging_biotype_caveat", ev_quality, src_id_country, src_note)
        elif c == "Thailand":
            v2_role = "control_biotype_or_overlap_flagged"
            ev_quality = "eppo_and_vsd_compendium"
            src_id_country = "SRC_EPPO_TH_CPB"
            src_note = "EPPO AROCCR records C. cramerella (undated cacao host/biotype caveat) & Keane & Prior (1991) include Thailand in VSD range"
            doi_v2 = ""
            agents["C_cramerella"] = ("present_undated_eppo", ev_quality, src_id_country, src_note)
        elif c == "India":
            v2_role = "control_vsd_or_cssv_flagged"
            ev_quality = "primary_vsd_report"
            src_id_country = "SRC_MCMAHON_2016_VSD"
            src_note = "No report of 4 focal agents; VSD (Ceratobasidium theobromae) reported Kottayam, Kerala (~1981)"
            doi_v2 = ""
        elif c == "Sierra Leone":
            v2_role = "control_vsd_or_cssv_flagged"
            ev_quality = "compendium_cssv_present"
            src_id_country = "SRC_MULLER_2016_CSSV"
            src_note = "No report of 4 focal agents; CSSV present in West African range (Muller 2016 Ch. 10)"
            doi_v2 = ""
        elif c in UNVERIFIED_PMEG_SENSITIVITY_FLAG:
            v2_role = "control_biotype_or_overlap_flagged"
            ev_quality = "unverified_historical_sensitivity_flag"
            src_id_country = "SRC_CACAONET_2024_PMEG"
            src_note = "Unverified historical P. megakarya regional-overlap sensitivity flag (CacaoNet 2024 p. 59 excludes; country-level specimen proof absent -> test both included and excluded)"
            doi_v2 = ""
            agents["P_megakarya"] = ("unverified_historical_sensitivity_flag", ev_quality, src_id_country, src_note)
            if c == "Angola":
                src_note += "; also note 2019 M. perniciosa fruiting-body detection on unidentified non-cacao branches (CacaoNet 2024 p. 47; EPPO CRNPPE AO, 2024), distinct from confirmed cacao-plantation invasion"
                agents["M_perniciosa"] = (
                    "non_cacao_host_detection_2019",
                    "cacaonet2024_eppo_2019_noncacao_detection",
                    "SRC_CACAONET_2024_AO_MP",
                    "2019 M. perniciosa fruiting-body detection on unidentified non-cacao branches in Angola (CacaoNet 2024 p. 47; EPPO CRNPPE AO, 2024), distinct from confirmed cacao-plantation invasion",
                )

    # For the 12 primary C1 controls, link the checked distribution sources truthfully
    # (Explicitly distinguishes "no report in checked sources" from proof of biological absence,
    #  and distinguishes source update dates from 2026-11-29 access date!)
    if v2_role == "control_no_documented_focal_agent":
        src_id_country = "SRC_EPPO_CACAONET_2024_C1"
        ev_quality = "checked_c1_ploetz2016_eppo_cacaonet2024"
        src_note = "Primary C1 control: no report of 4 focal agents in checked distribution sources (Ploetz 2016 Ch. 2; CacaoNet 2024 relevant distribution sections, p. 59 for Phytophthora spp.; EPPO MONPRO/CRNPPE/PHYTMG/AROCCR; accessed 2026-11-29; see v2_c1_controls_provenance_audit.csv)"
        for focal_ag in ("M_roreri", "M_perniciosa", "P_megakarya", "C_cramerella"):
            if agents[focal_ag][1] == "no_report_in_ploetz2016_post2016_unaudited":
                agents[focal_ag] = (
                    "no_report_in_sources",
                    "no_report_in_checked_sources_ploetz_eppo_cacaonet",
                    "SRC_EPPO_CACAONET_2024_C1",
                    "No report in checked sources (Ploetz 2016; CacaoNet 2024; EPPO Global Database; accessed 2026-11-29; does not establish post-source-update surveillance absence)",
                )

    ucdp_in_window_25 = False
    ucdp_in_window_1000 = False
    if t0_obs is not None:
        ucdp_in_window_25 = any(t0_obs - 5 <= y <= t0_obs + 15 for y in yrs_25)
        ucdp_in_window_1000 = any(t0_obs - 5 <= y <= t0_obs + 15 for y in yrs_1000)

    for ag_nm, (ag_stat, ag_ev, ag_src, ag_nt) in agents.items():
        long_rows.append({
            "country_fao": c,
            "iso3": iso3,
            "gwno": gw,
            "pathogen": ag_nm,
            "agent_status": ag_stat,
            "evidence_status": ag_ev,
            "source_id": ag_src,
            "notes": ag_nt,
        })

    rows.append({
        "country_fao": c,
        "iso3": iso3,
        "gwno": gw,
        "area_code": int(r["area_code"]),
        "continent": r["continent"],
        "v1_status": r["status"],
        "v2_role": v2_role,
        "event_scope": event_scope,
        "t0_primary_treatment": t0_obs,
        "t0_obs_year": t0_obs,
        "t0_sample_year": t0_sample,
        "t0_diag_confirm_year": t0_diag,
        "t0_regional_estab_year": t0_reg_estab,
        "t0_pub_or_accept_year": t0_pub,
        "t0_alt": t0_alt,
        "M_roreri": agents["M_roreri"][0],
        "M_perniciosa": agents["M_perniciosa"][0],
        "P_megakarya": agents["P_megakarya"][0],
        "C_cramerella": agents["C_cramerella"][0],
        "CSSV": agents["CSSV"][0],
        "VSD": agents["VSD"][0],
        "source_conflict_flag": source_conflict,
        "evidence_quality": ev_quality,
        "primary_source_id": src_id_country,
        "ucdp_v25_1_any_yrs_61_24": len(yrs_25),
        "ucdp_v25_1_war_yrs_61_24": len(yrs_1000),
        "ucdp_v25_1_any_flag": len(yrs_25) > 0,
        "ucdp_v25_1_war_flag": len(yrs_1000) > 0,
        "ucdp_territory_pre_indep_yrs": terr_pre_indep_yrs,
        "ucdp_territory_pre_indep_war_yrs": terr_pre_indep_war_yrs,
        "ucdp_sovereignty_coverage_caveat": sovereignty_caveat,
        "ucdp_1961_2024_conflict_free_territory": full_1961_2024_conflict_free_terr,
        "ucdp_1961_2024_zerowar_territory": full_1961_2024_zerowar_terr,
        "ucdp_in_event_window_25": ucdp_in_window_25,
        "ucdp_in_event_window_1000": ucdp_in_window_1000,
        "ucdp_years_sample": ";".join(map(str, yrs_25[:15])) + ("..." if len(yrs_25) > 15 else ""),
        "absence_or_conflict_note": absence_evidence,
        "primary_source_v2": src_note,
        "primary_doi_v2": doi_v2,
    })

reg_v2 = pd.DataFrame(rows)
long_v2 = pd.DataFrame(long_rows)
assert len(reg_v2) == 57 and len(long_v2) == 342
valid_sids = set(df_src["source_id"])
assert set(long_v2["source_id"]).issubset(valid_sids), f"Dangling long source_id: {set(long_v2['source_id']) - valid_sids}"
assert set(reg_v2["primary_source_id"]).issubset(valid_sids), f"Dangling wide source_id: {set(reg_v2['primary_source_id']) - valid_sids}"
reg_v2.to_csv(V2_DIR / "v2_registry_evidence_table.csv", index=False)
long_v2.to_csv(V2_DIR / "v2_registry_evidence_long_342.csv", index=False)

print("\n=== V2 Registry Role Counts (Mechanically Joined to UCDP v25.1) ===")
print(reg_v2["v2_role"].value_counts().to_string())

ctrl_no_doc = reg_v2[reg_v2["v2_role"] == "control_no_documented_focal_agent"]
print(f"\ncontrols_without_documented_focal_agent (no 4 focal, no conflict/biotype/overlap/VSD/CSSV flags): {len(ctrl_no_doc)}")
print("  Countries:", list(ctrl_no_doc["country_fao"]))
print(f"  Raw gwno_loc zero-conflict (0 yrs >=25, incl. Timor post-2002 code): {(~ctrl_no_doc['ucdp_v25_1_any_flag']).sum()} -> {list(ctrl_no_doc[~ctrl_no_doc['ucdp_v25_1_any_flag']]['country_fao'])}")
print(f"  Full 1961-2024 conflict-free territory (excl. Timor pre-2002 18 yrs): {ctrl_no_doc['ucdp_1961_2024_conflict_free_territory'].sum()} -> {list(ctrl_no_doc[ctrl_no_doc['ucdp_1961_2024_conflict_free_territory']]['country_fao'])}")
print(f"  Raw gwno_loc zero-war C2_raw (0 yrs >=1000 deaths, 1961-2024): {(~ctrl_no_doc['ucdp_v25_1_war_flag']).sum()} -> {list(ctrl_no_doc[~ctrl_no_doc['ucdp_v25_1_war_flag']]['country_fao'])}")
print(f"  Full territorial zero-war C2_terr (excl. Timor pre-2002 4 war yrs): {ctrl_no_doc['ucdp_1961_2024_zerowar_territory'].sum()} -> {list(ctrl_no_doc[ctrl_no_doc['ucdp_1961_2024_zerowar_territory']]['country_fao'])}")

# ---------------------------------------------------------------------------
# 4. Primary C1 (N=12) Controls Explicit 48-Row Provenance Audit Table
#    (Separates source update/coverage dates from 2026-11-29 access date!)
# ---------------------------------------------------------------------------
EPPO_META = {
    "M_roreri": ("MONPRO", "https://gd.eppo.int/taxon/MONPRO/distribution", "EPPO MONPRO distribution (page update 2019-10-11); Ploetz (2016 Ch. 2, pp. 33-59); CacaoNet (2024, M. roreri distribution section)"),
    "M_perniciosa": ("CRNPPE", "https://gd.eppo.int/taxon/CRNPPE/distribution", "EPPO CRNPPE distribution; Ploetz (2016 Ch. 2, pp. 33-59); CacaoNet (2024, M. perniciosa distribution section)"),
    "P_megakarya": ("PHYTMG", "https://gd.eppo.int/taxon/PHYTMG/distribution", "EPPO PHYTMG distribution; Ploetz (2016 Ch. 2, pp. 33-59); CacaoNet (2024, p. 59 Phytophthora spp. table)"),
    "C_cramerella": ("AROCCR", "https://gd.eppo.int/taxon/AROCCR/distribution", "EPPO AROCCR distribution; Ploetz (2016 Ch. 2, pp. 33-59); CacaoNet (2024, C. cramerella distribution section)"),
}
c1_rows = []
c1_iso = dict(zip(reg_v2["country_fao"], reg_v2["iso3"]))
c1_countries = sorted(ctrl_no_doc["country_fao"].tolist())
long_lookup = {(r["country_fao"], r["pathogen"]): r for _, r in long_v2.iterrows()}
for c in c1_countries:
    for ag in ("M_roreri", "M_perniciosa", "P_megakarya", "C_cramerella"):
        lr = long_lookup[(c, ag)]
        eppo_code, eppo_url, src_cov = EPPO_META[ag]
        c1_rows.append({
            "country_fao": c,
            "iso3": c1_iso[c],
            "pathogen": ag,
            "eppo_taxon_code": eppo_code,
            "source_id": lr["source_id"],
            "checked_sources_and_update_scope": src_cov,
            "primary_locator_url": eppo_url,
            "access_date": "2026-11-29",
            "disposition": lr["agent_status"],
            "evidence_status": lr["evidence_status"],
            "coverage_caveat": "No report found in listed sources up to each source's own update date; access on 2026-11-29 does not certify post-update surveillance absence.",
            "country_specific_note": lr["notes"],
        })
df_c1_prov = pd.DataFrame(c1_rows)
assert len(df_c1_prov) == 48
df_c1_prov.to_csv(V2_DIR / "v2_c1_controls_provenance_audit.csv", index=False)

# ---------------------------------------------------------------------------
# 5. Global Eligibility & Observable-Window Support Table
#    Explicitly separates (a) end-of-dataset right censoring (year > 2024),
#    (b) actual missing comparator crops within observable calendar years,
#    and (c) pre-t0 eligibility (uses year < t0 cacao_prod ONLY; ZERO post-t0 outcomes!).
# ---------------------------------------------------------------------------
gpanel = pd.read_csv(
    CUR / "global_multicrop_panel.csv.gz",
    usecols=["country_fao", "year", "cacao_prod", "log_cacao_prod", "log_cacao_area", "log_coffee_prod", "log_banana_prod"],
)
has_cf = gpanel["log_coffee_prod"].notna()
has_bn = gpanel["log_banana_prod"].notna()
n_comp = has_cf.astype(int) + has_bn.astype(int)
print("\n=== Global Panel Comparator Crop Support & Calendar Completeness Audit ===")
print(f"  Total country-years: {len(gpanel)} | 2 crops: {(n_comp==2).sum()} | 1 crop only: {(n_comp==1).sum()} | 0 crops: {(n_comp==0).sum()}")

tr_v2 = reg_v2[reg_v2["v2_role"].str.startswith("treated_")].copy()
elig_rows = []
cal_gaps = []
for _, tr in tr_v2.iterrows():
    c = tr["country_fao"]
    t0 = int(tr["t0_primary_treatment"])
    is_monilio = (tr["M_roreri"].startswith("invaded") or tr["M_perniciosa"].startswith("invaded"))
    c_all = gpanel[gpanel["country_fao"] == c]
    # STRICTLY pre-t0 cacao_prod for size eligibility only (ZERO post-t0 values accessed!)
    c_pre5 = c_all[c_all["year"].between(t0 - 5, t0 - 1)]["cacao_prod"].dropna()
    c_pre_full = c_all[c_all["year"] < t0]["cacao_prod"].dropna()
    pre5_mean = float(c_pre5.mean()) if len(c_pre5) > 0 else np.nan
    pre_max = float(c_pre_full.max()) if len(c_pre_full) > 0 else np.nan

    # Observable event window [-10, min(15, 2024 - t0)] (separating right censoring from missing data!)
    max_obs_h = min(15, 2024 - t0)
    right_censored_post_h = list(range(max_obs_h + 1, 16))
    obs_win = c_all[c_all["year"].between(max(1961, t0 - 10), min(t0 + 15, 2024))]
    req_post_yrs = set(range(t0 + 1, min(t0 + 15, 2024) + 1))
    obs_post = c_all[c_all["year"].between(t0 + 1, min(t0 + 15, 2024))]
    miss_cal = sorted(req_post_yrs - set(obs_post["year"].astype(int)))

    ref_row = c_all[c_all["year"] == (t0 - 1)]
    ref_ok_raw = bool(len(ref_row) == 1 and ref_row["log_cacao_prod"].notna().iloc[0] and ref_row["log_cacao_area"].notna().iloc[0])
    ref_ok_cf = bool(len(ref_row) == 1 and ref_row["log_coffee_prod"].notna().iloc[0])
    ref_ok_bn = bool(len(ref_row) == 1 and ref_row["log_banana_prod"].notna().iloc[0])

    n_obs_win = len(obs_win)
    cf_complete_obs = bool(ref_ok_cf and n_obs_win > 0 and obs_win["log_coffee_prod"].notna().all())
    bn_complete_obs = bool(ref_ok_bn and n_obs_win > 0 and obs_win["log_banana_prod"].notna().all())
    strict2_complete_obs = bool(cf_complete_obs and bn_complete_obs)

    n_cf_only = int((obs_post["log_coffee_prod"].notna() & obs_post["log_banana_prod"].isna()).sum())
    n_bn_only = int((obs_post["log_coffee_prod"].isna() & obs_post["log_banana_prod"].notna()).sum())
    n2 = int((obs_post["log_coffee_prod"].notna() & obs_post["log_banana_prod"].notna()).sum())
    if miss_cal or n_cf_only > 0 or n_bn_only > 0:
        cal_gaps.append({"country": c, "t0": t0, "post_2crop": n2, "post_coffee_only": n_cf_only, "post_banana_only": n_bn_only, "missing_calendar_yrs": miss_cal})

    elig_rows.append({
        "country_fao": c,
        "iso3": tr["iso3"],
        "v2_role": tr["v2_role"],
        "t0_primary": t0,
        "is_moniliophthora": is_monilio,
        "pre5_mean_tonnes": round(pre5_mean, 2) if np.isfinite(pre5_mean) else None,
        "pre_full_max_tonnes": round(pre_max, 2) if np.isfinite(pre_max) else None,
        "elig_Mon_Pre5Mean1k_7": bool(is_monilio and np.isfinite(pre5_mean) and pre5_mean >= 1000.0),
        "elig_Mon_PreMax1k_8": bool(is_monilio and np.isfinite(pre_max) and pre_max >= 1000.0),
        "elig_Core_Documented_15": bool(tr["v2_role"] in ("treated_invaded_documented", "treated_invaded_subnat_belt")),
        "max_observable_post_h_2024": max_obs_h,
        "right_censored_horizons_gt2024": ";".join(map(str, right_censored_post_h)),
        "missing_calendar_yrs_within_obs_post": ";".join(map(str, miss_cal)),
        "ref_year_raw_qa_complete": ref_ok_raw,
        "coffee_complete_over_obs_window": cf_complete_obs,
        "banana_complete_over_obs_window": bn_complete_obs,
        "strict_2crop_complete_over_obs_window": strict2_complete_obs,
    })

df_elig = pd.DataFrame(elig_rows).sort_values(["t0_primary", "country_fao"]).reset_index(drop=True)
assert int(df_elig["elig_Mon_Pre5Mean1k_7"].sum()) == 7
assert int(df_elig["elig_Mon_PreMax1k_8"].sum()) == 8
assert int(df_elig["elig_Core_Documented_15"].sum()) == 15
df_elig.to_csv(V2_DIR / "v2_global_treated_eligibility_and_support.csv", index=False)

print("  Treated countries with single-crop DDD or missing calendar years in post(1-15):")
print(pd.DataFrame(cal_gaps).to_string(index=False))

(V2_DIR / "ucdp_v25_1_manifest.json").write_text(json.dumps({
    "source_url": UCDP_URL,
    "codebook_url": "https://ucdp.uu.se/downloads/ucdpprio/ucdp-prio-acd-251.pdf",
    "dataset_version": "UCDP/PRIO Armed Conflict Dataset v25.1",
    "zip_sha256": ucdp_sha,
    "expected_sha256_verified": True,
    "rows_total": int(len(ucdp_df)),
    "rows_1961_2024": int(len(ucdp_61_24)),
    "conflict_types_included": "All 4 ACD types (1=extrasystemic, 2=interstate, 3=intrastate, 4=internationalized internal)",
    "location_field_definition": "gwno_loc = ACD incompatibility/government claim code (not guaranteed local cacao battleground)",
    "intensity_1_definition": "25-999 battle-related deaths/year (per-conflict threshold)",
    "intensity_2_definition": ">=1000 battle-related deaths/year war (per-conflict threshold)",
    "timor_leste_pre_indep_east_timor_yrs_under_gwno850": timor_pre_indep_any,
}, indent=2, allow_nan=False), encoding="utf-8")
print("[DONE] Saved v2_registry_evidence_table.csv, v2_registry_evidence_long_342.csv, v2_source_catalog.csv, v2_c1_controls_provenance_audit.csv, v2_global_treated_eligibility_and_support.csv, ucdp_v25_1_manifest.json")
