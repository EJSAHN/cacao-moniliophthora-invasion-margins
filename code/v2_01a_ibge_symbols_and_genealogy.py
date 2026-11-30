"""V2 Foundation Step 1A:
1. Re-fetch IBGE SIDRA Tabela 1613 for Bahia (29) & Espirito Santo (32) cacao (2722)
   vars 214 (prod), 216 (area colhida), 112 (yield), 2313 (area destinada), 1974-2025,
   PRESERVING EVERY RAW IBGE CELL SYMBOL ('-', '..', '...', 'X', numeric '0', positive).
2. Extract ALL Bahia (29*) & Espirito Santo (32*) municipal genealogy entries from official
   IBGE 1872-2010 PDF by reversing RTL spans properly.
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
from _env import bootstrap_env
bootstrap_env()

import re
import time
import fitz
import requests
import numpy as np
import pandas as pd

RAW_V2 = ROOT / "data" / "raw" / "ibge_v2_symbols"
RAW_V2.mkdir(parents=True, exist_ok=True)
V2_DIR = ROOT / "data" / "v2"
V2_DIR.mkdir(parents=True, exist_ok=True)
CUR = ROOT / "data" / "curated"

# --- Part A: Parse IBGE 1872-2010 PDF properly (inspecting span dir / reversing RTL spans) ---
doc = fitz.open(str(ROOT / "scratch" / "external_sources" / "ibge_genealogia_1872_2010.pdf"))
loc = pd.read_csv(CUR / "brazil_ibge_microregions_ba_es.csv")
code_to_name = dict(zip(loc["unit_code"].astype(int), loc["muni_name_ibge"]))
muni = pd.read_csv(CUR / "brazil_ibge_municipal_panel.csv.gz")
cacao_codes = set(muni[(muni["uf_name"].isin(["Bahia", "Espirito Santo"])) & (muni["cacao_prod"] > 0)]["unit_code"].astype(int))

# Inspect how codes appear across all 97 pages via span-level extraction
def extract_page_clean_lines(page):
    d = page.get_text("dict")
    w = page.rect.width
    col_w = w / 4.0
    cols = [[], [], [], []]
    for blk in d["blocks"]:
        if blk["type"] != 0:
            continue
        for ln in blk["lines"]:
            bx0, by0, bx1, by1 = ln["bbox"]
            if by0 < 95:
                continue
            dx, dy = ln["dir"]
            # Build text from spans; if text runs right-to-left or contains reversed digits, normalize
            spans_sorted = sorted(ln["spans"], key=lambda s: s["bbox"][0])
            txt = "".join(s["text"] for s in spans_sorted)
            # Check if line looks reversed (e.g., ends with '92' or '23' 7-digit reversed code or 'odarbmem')
            if re.search(r"odarbmem|0102 a|5991|1991|0891|0791|\d{5}(?:92|23)\b", txt):
                txt = txt[::-1]
            c_idx = min(3, max(0, int(((bx0 + bx1) / 2.0) / col_w)))
            cols[c_idx].append((by0, bx0, txt.strip()))
    out = []
    for c_idx in range(4):
        items = sorted(cols[c_idx], key=lambda t: (round(t[0] / 2.5), t[1]))
        merged = []
        for y, x, t in items:
            if not t:
                continue
            if merged and abs(y - merged[-1][0]) < 2.5:
                merged[-1] = (merged[-1][0], merged[-1][1] + " " + t)
            else:
                merged.append((y, t))
        out.extend([t[1] for t in merged])
    return out

# Scan ALL 97 pages to locate every page containing 29xxxxx or 32xxxxx
ba_records, es_records = {}, {}
for pno in range(1, len(doc) + 1):
    lines = extract_page_clean_lines(doc[pno - 1])
    joined = "\n".join(lines)
    has29 = bool(re.search(r"\b29\d{5}\b", joined))
    has32 = bool(re.search(r"\b32\d{5}\b", joined))
    if not (has29 or has32):
        continue
    cur_code = None
    buf = []
    for ln in lines:
        m = re.match(r"^(29\d{5}|32\d{5})\s+(.*)$", ln)
        if m:
            if cur_code is not None:
                tgt = ba_records if str(cur_code).startswith("29") else es_records
                tgt[cur_code] = " | ".join(buf)
            cur_code = int(m.group(1))
            buf = [m.group(2).strip()]
        elif cur_code is not None:
            buf.append(ln)
    if cur_code is not None:
        tgt = ba_records if str(cur_code).startswith("29") else es_records
        tgt[cur_code] = " | ".join(buf)

print(f"[GENEALOGY] Parsed Bahia={len(ba_records)} / 417, Espirito Santo={len(es_records)} / 78", flush=True)
all_gen = {**ba_records, **es_records}
found_cacao = sum(1 for c in cacao_codes if c in all_gen)
print(f"[GENEALOGY] Cacao-active BA+ES municipalities found in IBGE PDF: {found_cacao} / {len(cacao_codes)}", flush=True)

# Print EVERY cacao-active BA+ES municipality with 'desmembrado' or created post-1970 census!
post70_list = []
for c in sorted(cacao_codes):
    rec = all_gen.get(c, "NOT_FOUND")
    yrs = [int(y) for y in re.findall(r"\b(18\d\d|19\d\d|20\d\d)\b", rec)]
    min_y = min(yrs) if yrs else None
    if min_y is None or min_y >= 1980:
        post70_list.append((c, code_to_name.get(c, ""), min_y, rec))
print(f"\n=== ALL Cacao-Active BA+ES Municipalities Created After 1970 Census ({len(post70_list)}) ===", flush=True)
for c, nm, my, rec in post70_list:
    print(f"  {c} | {nm:26s} | min_yr={my} | {rec[:150]}")

pd.DataFrame([
    {"unit_code": c, "muni_name": code_to_name.get(c, ""), "cacao_active": c in cacao_codes, "genealogy_text": rec}
    for c, rec in sorted(all_gen.items())
]).to_csv(V2_DIR / "ibge_genealogy_ba_es_complete.csv", index=False)

# --- Part B: Fetch Raw IBGE SIDRA Symbols (preserving '-', '..', '...', 'X', '0', positive!) ---
raw_sym_gz = RAW_V2 / "ibge_1613_ba_es_cacao_raw_symbols_1974_2025.csv.gz"
if raw_sym_gz.exists():
    print(f"\n[SKIP] Raw symbols file already cached: {raw_sym_gz.name}", flush=True)
else:
    print("\n[FETCH] Querying IBGE SIDRA Tabela 1613 preserving ALL raw cell symbols for BA & ES cacao...", flush=True)
    # Only query the 176 cacao-active municipalities (+ any AMC constituent) OR query all BA/ES munis in chunks
    # Querying by state x 4-yr chunk for vars 214,216,112,2313 on cacao (2722) stays < 8,000 cells per request!
    sym_rows = []
    chunks = [(1974, 1981), (1982, 1989), (1990, 1997), (1998, 2005), (2006, 2013), (2014, 2021), (2022, 2025)]
    for uf_c, uf_nm in [("29", "Bahia"), ("32", "Espirito Santo")]:
        for y0, y1 in chunks:
            url = f"https://apisidra.ibge.gov.br/values/t/1613/n6/in%20n3%20{uf_c}/v/214,216,112,2313/p/{y0}-{y1}/c82/2722"
            for att in range(4):
                try:
                    r = requests.get(url, timeout=45)
                    r.raise_for_status()
                    payload = r.json()
                    break
                except Exception:
                    if att == 3:
                        raise
                    time.sleep(1.5 * (att + 1))
            for row in payload[1:]:
                uc = int(row["D1C"])
                # Keep ALL rows for any BA/ES municipality that ever produced cacao (or is an AMC parent/child)
                if uc in cacao_codes or uc in {2900801, 2906907, 2917300, 2927705, 2933505, 2907301, 2928703, 2917607, 2901304, 2910404, 3203601, 3204609, 3204708, 3200102}:
                    sym_rows.append({
                        "unit_code": uc,
                        "unit_name": row.get("D1N", ""),
                        "uf_name": uf_nm,
                        "var_code": int(row["D2C"]),
                        "var_name": row.get("D2N", ""),
                        "year": int(row["D3C"]),
                        "raw_symbol": str(row.get("V", "")),
                    })
            time.sleep(0.25)
        print(f"  Fetched raw symbols for {uf_nm} (cumulative rows={len(sym_rows):,})", flush=True)
    df_sym = pd.DataFrame(sym_rows)
    df_sym.to_csv(raw_sym_gz, index=False, compression="gzip")
    print(f"[DONE] Saved {len(df_sym):,} raw IBGE symbol cells -> {raw_sym_gz.name}", flush=True)

df_sym = pd.read_csv(raw_sym_gz, dtype={"raw_symbol": str})
# Audit exact IBGE symbol distribution by variable!
def classify_sym(s):
    if s in ("-", "..", "...", "X"):
        return s
    try:
        v = float(s)
        return "numeric_zero" if v == 0.0 else "numeric_pos"
    except Exception:
        return f"other:{s}"

df_sym["sym_class"] = df_sym["raw_symbol"].map(classify_sym)
print("\n=== IBGE Raw Symbol Distribution Across Cacao-Active BA+ES Municipalities (1974-2025) ===")
print(pd.crosstab(df_sym["var_name"], df_sym["sym_class"]).to_string())

# Specifically audit the 82 missing rows across 11 pre-1984 Bahia municipalities (1989-2005) ChatGPT identified!
ba_pre84 = set(muni[(muni["uf_name"] == "Bahia") & (muni["year"] <= 1984) & (muni["cacao_prod"] > 0)]["unit_code"].astype(int))
p214_8905 = df_sym[(df_sym["unit_code"].isin(ba_pre84)) & (df_sym["var_code"] == 214) & (df_sym["year"].between(1989, 2005))]
nonpos = p214_8905[p214_8905["sym_class"] != "numeric_pos"]
print(f"\n=== Exact Raw IBGE Symbols for Pre-1984 Bahia Munis Non-Positive Prod (1989-2005): {len(nonpos)} rows ===")
print(pd.crosstab(nonpos["unit_name"], nonpos["sym_class"]).to_string())
