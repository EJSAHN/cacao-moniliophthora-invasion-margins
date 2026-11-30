"""V2.3.1 Print-Ready Publication Figure Generator (7.0-in Journal Width, >=8 pt Typography, PNG + Vector PDF).

Generates:
  - Figure 1 (`fig1_global_moniliophthora_margins.png/.pdf`): 7.0 x 9.8 in, exact saved t(K(h)-1) CIs
    across Panels A, B, C, D1 (zero 1.96*SE), exact `ATT(log Q) = ATT(log A) + ATT(log Y)` label in B,
    and full-width Panel D2 separating resolved HonestDiD 0.2.8 bounds from grid-censored (+/-20 SE) limits.
  - Figure 2 (`fig2_bahia_spread_and_dynamics.png/.pdf`): 7.0 x 8.4 in, IBGE AMC choropleth (requires
    bundled open IBGE `ba_417_municipios_ibge_v3.geojson.gz`), yearly dynamic gradient, and full-width
    robustness forest plot.
  - Figure 3 (`fig3_bahia_confounding_and_auxiliary.png/.pdf`): 7.0 x 8.0 in, pre-1989 peripheral
    expansion, exhaustive 986-seat-pair spatial placebo, statewide trajectories, and BA-ES / 3-donor ASCM.
  - Figure 4 (`fig4_biosecurity_scenarios.png/.pdf`): 7.0 x 3.6 in, 2-panel conditional West African
    15-year stress loss and immediate-onset (t=0) break-even probability reduction (pp).
  - Figure S1 (`figS1_ghana_exploratory.png/.pdf`): 7.0 x 3.9 in, SI-only exploratory Ghana district
    wet-season rainfall-slope heterogeneity (N=66; TAMSAT_025 N=65; Broad West/Ashanti/BA/Volta split).

All canvases are laid out directly at 7.0-inch double-column journal width with every text element >= 8.0 pt.
"""
import argparse
import gzip
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
from _env import bootstrap_env

bootstrap_env()

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Polygon
import numpy as np
import pandas as pd

V2_DIR = ROOT / "data" / "v2"
MALHA_DIR = ROOT / "data" / "raw" / "ibge_malhas"
RES_DIR = ROOT / "results" / "v2"
FIG_DIR = RES_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Strict print-width typography: canvas width = 7.0 in, EVERY font >= 8.0 pt!
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "savefig.dpi": 300,
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
})

C_BLUE = "#0072B2"
C_VERM = "#D55E00"
C_TEAL = "#009E73"
C_GOLD = "#E69F00"
C_PURP = "#CC79A7"
C_DARK = "#222222"
C_GRAY = "#7F8C8D"
C_LGRAY = "#D5DBDB"

LAT0 = -14.80
LON0 = -39.30
KM_PER_DEG_LAT = 110.646
KM_PER_DEG_LON = 111.320 * math.cos(math.radians(LAT0))


def latlon_to_xy_km(lat, lon):
    return (lon - LON0) * KM_PER_DEG_LON, (lat - LAT0) * KM_PER_DEG_LAT


def save_fig_both(fig, stem: str, tag: str):
    out_png = FIG_DIR / f"{stem}.png"
    out_pdf = FIG_DIR / f"{stem}.pdf"
    # Fixed 7.0-in canvas (no bbox_inches='tight' distortion that shrinks physical print width!)
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"[{tag}] Saved {out_png.name} ({out_png.stat().st_size / 1024:.1f} KB) + {out_pdf.name}", flush=True)


# ---------------------------------------------------------------------------
# FIGURE 1: Pillar 2 Global Margins, Exact t(df) CIs & HonestDiD Grid Status
# ---------------------------------------------------------------------------
def make_fig1():
    p2 = json.loads((RES_DIR / "v2_pillar2_global_results.json").read_text(encoding="utf-8"))
    es = pd.read_csv(RES_DIR / "p2_primary_event_study.csv")
    loto = pd.read_csv(RES_DIR / "p2_primary_loto_7.csv")

    fig = plt.figure(figsize=(7.0, 9.8))
    gs = fig.add_gridspec(
        3, 2, height_ratios=[1.05, 1.32, 0.72],
        left=0.215, right=0.98, top=0.96, bottom=0.06, hspace=0.40, wspace=0.62
    )

    # Panel A: Dynamic Event Study (EXACT saved t(K(h)-1) CIs!)
    axA = fig.add_subplot(gs[0, 0])
    ells = es["event_time"].values
    axA.axhline(0, color=C_DARK, lw=0.75, ls="--", alpha=0.7)
    axA.axvline(-0.5, color=C_GRAY, lw=0.85, ls=":", alpha=0.85)
    axA.axvspan(0.5, 15.5, color="#FDEBD0", alpha=0.28, zorder=0)

    lo_col = next(c for c in ("ci_low_prod_tdf", "ci_low_prod_t6", "ci_low_prod") if c in es.columns)
    hi_col = next(c for c in ("ci_high_prod_tdf", "ci_high_prod_t6", "ci_high_prod") if c in es.columns)
    axA.fill_between(ells, es[lo_col], es[hi_col], color=C_VERM, alpha=0.15, label=r"95% $t$ CI")
    axA.plot(ells, es["att_prod"], "-o", color=C_VERM, lw=1.6, ms=3.2, label=r"Prod. ($\log\,Q$)")
    axA.plot(ells, es["att_area"], "-s", color=C_BLUE, lw=1.35, ms=2.8, label=r"Area ($\log\,A$)")
    axA.plot(ells, es["att_yield_recomp"], "-^", color=C_TEAL, lw=1.25, ms=2.8, label=r"Yield ($\log\,Y$)")

    p_m = p2["P2_Primary_Mon_Pre5Mean1k_7_vs_C1"]
    q_att = p_m["log_cacao_prod_PRIMARY"]["att_1_15"]
    q_ri = p_m["log_cacao_prod_PRIMARY"]["fisher_ri_1_15"]
    axA.text(0.03, 0.03,
             f"ATT(1\u201315): {q_att['att']:+.3f} ({q_att['pct_change']:+.1f}%)\n"
             f"$t_6$ CI [{q_att['ci_low']:+.2f}, {q_att['ci_high']:+.2f}]; RI $P$ = {q_ri['p_ri_two_sided']:.3f}",
             transform=axA.transAxes, fontsize=8.0,
             bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=C_VERM, alpha=0.96, lw=0.6))

    axA.set_title(r"A. Primary Dynamic Margins ($N$ = 7)", loc="left", pad=5)
    axA.set_xlabel("Years relative to detection (years)")
    axA.set_ylabel("CS ATT (log units)")
    axA.set_xlim(-10.5, 15.6)
    axA.set_ylim(-2.65, 1.32)
    axA.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.96, fontsize=8.0,
               handlelength=1.2, columnspacing=0.75, labelspacing=0.20, borderpad=0.30)

    # Panel B: Treated Hierarchy — EXACT saved t(df) CIs on Production + Exact ATT Log Identity
    axB = fig.add_subplot(gs[0, 1])
    hier_specs = [
        (r"$\mathit{Moniliophthora}$" + "\n" + r"$\geq$1 kt mean ($N$=7)", p_m["log_cacao_prod_PRIMARY"], p_m["log_cacao_area_matched"], p_m["log_cacao_yield_recomp_matched"]),
    ]
    for k_nm, disp in [
        ("Mon_PreMax1k_8", r"$\mathit{Moniliophthora}$" + "\n" + r"$\geq$1 kt max ($N$=8)"),
        ("Moniliophthora_All_12", "All Americas\n" + r"$\mathit{Moniliophthora}$" + "\n" + r"($N$=12)"),
        ("Core_Documented_15", "Documented\n" + r"core ($N$=15)"),
        ("All_Invaded_18", "All invasions\n" + r"($N$=18)"),
    ]:
        blk = p2["P2_S1_S2_Treated_Hierarchy_vs_C1"][k_nm]
        hier_specs.append((disp, blk["log_cacao_prod"], blk["log_cacao_area"], blk["log_cacao_yield_recomp"]))

    y_pos = np.arange(len(hier_specs))[::-1]
    h_bar = 0.24
    for yi, (lbl, dq, da, dy) in zip(y_pos, hier_specs):
        q15 = dq["att_1_15"]
        aq, qlo, qhi = q15["att"], q15["ci_low"], q15["ci_high"]
        aa = da["att_1_15"]["att"]
        ay = dy["att_1_15"]["att"]
        axB.barh(yi + h_bar, aq, height=h_bar, color=C_VERM, alpha=0.88, label=r"$Q$" if yi == y_pos[0] else "")
        axB.errorbar(aq, yi + h_bar, xerr=[[aq - qlo], [qhi - aq]], fmt="none", ecolor=C_DARK, elinewidth=0.95, capsize=2.2)
        axB.barh(yi, aa, height=h_bar, color=C_BLUE, alpha=0.85, label=r"$A$" if yi == y_pos[0] else "")
        axB.barh(yi - h_bar, ay, height=h_bar, color=C_TEAL, alpha=0.85, label=r"$Y$" if yi == y_pos[0] else "")
        txt_x = max(0.06, qhi + 0.04)
        axB.text(txt_x, yi + 0.04, f"{q15['pct_change']:+.1f}%", va="center", ha="left", fontsize=8.0, color=C_DARK)

    axB.axvline(0, color=C_DARK, lw=0.75, ls="--")
    axB.set_yticks(y_pos)
    axB.set_yticklabels([x[0] for x in hier_specs], fontsize=8.0)
    axB.set_xlim(-1.18, 0.72)
    axB.set_ylim(-1.05, 4.65)
    axB.set_xlabel(r"ATT($\log\,Q$) = ATT($\log\,A$) + ATT($\log\,Y$)")
    axB.set_title("B. Treated Hierarchy", loc="left", pad=5)
    axB.legend(loc="lower right", frameon=True, framealpha=0.96, ncol=3, fontsize=8.0, columnspacing=0.8, handlelength=1.2)

    # Panel C: Control Pools, Fixed-Availability DDD & Estimators (EXACT saved t(df) CIs!)
    axC = fig.add_subplot(gs[1, 0])
    rows_c = []
    cm7 = p2["P2_S3_Control_Pool_Matrix_7Tiers"]["Mon_Pre5Mean1k_7"]
    for c_key, c_lbl in [
        ("C1_primary_12", "Primary controls (12)"),
        ("C0_all_23", "All controls (23)"),
        ("C1_plus_DR_13", "Primary + DR (13)"),
        ("C2_raw_sovereign_zerowar_9", "Zero-war sov. (9)"),
        ("C2_territorial_zerowar_8", "Zero-war terr. (8)"),
        ("C3_raw_sovereign_conflict_free_4", "Conflict-free sov. (4)"),
        ("C3_territorial_conflict_free_3", "Conflict-free terr. (3)"),
    ]:
        a = cm7[c_key]["att_1_15"]
        rows_c.append((c_lbl, a["att"], a["ci_low"], a["ci_high"], C_BLUE))

    ddd7 = p2["P2_S4_Fixed_Availability_DDD_Suite"]["Mon_Pre5Mean1k_7"]
    for d_key, d_lbl in [
        ("DDD_strict_2crop_prod", "DDD 2-crop (6)"),
        ("DDD_coffee_only_full_prod", "DDD coffee (7)"),
        ("DDD_banana_only_full_prod", "DDD banana (6)"),
    ]:
        a = ddd7[d_key]["att_1_15"]
        rows_c.append((d_lbl, a["att"], a["ci_low"], a["ci_high"], C_TEAL))

    alt7 = p2["P2_S5_Alternative_Estimators"]["Mon_Pre5Mean1k_7"]
    sa_a = alt7["SA_IW_raw_prod_1_15"]
    rows_c.append(("Sun\u2013Abraham IW (7)", sa_a["att"], sa_a["ci_low"], sa_a["ci_high"], C_PURP))
    st_a = alt7["Stacked_3Way_DDD_strict_both_crops_1_15"]
    rows_c.append(("Stacked DDD (6)", st_a["att"], st_a["ci_low"], st_a["ci_high"], C_PURP))

    yc = np.arange(len(rows_c))[::-1]
    axC.axvline(0, color=C_DARK, lw=0.75, ls="--")
    for yi, (lbl, est, lo_v, hi_v, col) in zip(yc, rows_c):
        axC.errorbar(est, yi, xerr=[[est - lo_v], [hi_v - est]], fmt="o", color=col, ecolor=col, ms=3.8, elinewidth=1.05, capsize=2.0)
    axC.axhline(4.5, color=C_LGRAY, lw=0.8, ls=":")
    axC.axhline(1.5, color=C_LGRAY, lw=0.8, ls=":")
    axC.set_yticks(yc)
    axC.set_yticklabels([r[0] for r in rows_c], fontsize=8.0)
    axC.set_xlim(-1.55, 0.70)
    axC.set_xlabel(r"ATT(1–15) (log units; 95% $t(\mathit{df})$ CI)")
    axC.set_title("C. Controls, DDD & Estimators", loc="left", pad=5)

    # Panel D1: Leave-One-Country-Out (N=7 Primary, exact 95% t(5) CIs!)
    axD1 = fig.add_subplot(gs[1, 1])
    loto_s = loto.sort_values("att_1_15")
    yl = np.arange(len(loto_s))
    short_names = [n.replace(" (Plurinational State of)", "") for n in loto_s["dropped_country"]]
    axD1.axvline(0, color=C_DARK, lw=0.75, ls="--")
    axD1.axvline(q_att["att"], color=C_VERM, lw=0.95, ls=":", label=f"Full $N$ = 7 ({q_att['att']:+.2f})")
    xerr_l = [loto_s["att_1_15"] - loto_s["ci_low_1_15"], loto_s["ci_high_1_15"] - loto_s["att_1_15"]]
    axD1.errorbar(loto_s["att_1_15"], yl, xerr=xerr_l, fmt="o", color=C_VERM, ms=4.0, elinewidth=1.05, capsize=2.2)
    for yi, (_, r) in zip(yl, loto_s.iterrows()):
        axD1.text(r["ci_high_1_15"] + 0.04, yi, f"{r['att_1_15']:+.2f}", va="center", ha="left", fontsize=8.0, color=C_DARK)
    axD1.set_yticks(yl)
    axD1.set_yticklabels([f"\u2212{s}" for s in short_names], fontsize=8.0)
    axD1.set_xlim(-1.35, 0.56)
    axD1.set_ylim(-1.35, 6.65)
    axD1.set_xlabel(r"Leave-one-out ATT(1–15) (95% $t_5$ CI)")
    axD1.set_title("D1. Leave-One-Country-Out", loc="left", pad=5)
    axD1.legend(loc="lower right", fontsize=8.0, frameon=True, framealpha=0.96)

    # Panel D2 (Full 7.0-in width!): HonestDiD 0.2.8 Resolved vs Grid-Censored!
    axD2 = fig.add_subplot(gs[2, :])
    hd_rm = p_m["log_cacao_prod_PRIMARY"].get("honestdid_1_15", {}).get("relative_magnitudes", [])
    hd_rm_bal = p_m["log_cacao_prod_PRIMARY"].get("honestdid_bal_1_12", {}).get("relative_magnitudes", [])
    axD2.axhline(0, color=C_DARK, lw=0.75, ls="--")
    for series_rows, dx, col_excl, col_span in [
        (hd_rm, -0.032, C_VERM, C_GRAY),
        (hd_rm_bal, +0.032, C_BLUE, "#95A5A6"),
    ]:
        for r in series_rows:
            x = r["Mbar"] + dx
            l_v, h_v = r["ci_low"], r["ci_high"]
            if l_v is None or h_v is None:
                continue
            cens = bool(r.get("grid_censored", r.get("row_status") == "grid_censored_unresolved"))
            if cens:
                axD2.plot([x, x], [l_v, h_v], color=col_span, lw=1.4, ls=":")
                axD2.scatter([x, x], [l_v, h_v], marker="d", s=18, facecolors="white", edgecolors=col_span, lw=0.9, zorder=4)
            else:
                col_b = col_excl if r.get("excludes_zero") else col_span
                axD2.plot([x, x], [l_v, h_v], color=col_b, lw=2.4, solid_capstyle="round")

    axD2.plot([], [], color=C_VERM, lw=2.4, label="ATT(1\u201315) excl. 0")
    axD2.plot([], [], color=C_BLUE, lw=2.4, label=r"$\mathrm{ATT}_{\mathrm{bal}}$(1–12) excl. 0")
    axD2.plot([], [], color=C_GRAY, lw=2.4, label="Resolved (spans 0)")
    axD2.plot([], [], color=C_GRAY, lw=1.4, ls=":", marker="d", mfc="white", ms=4.5, label="Grid-censored (\u00b120 SE)")
    axD2.set_xlabel(r"Relative-magnitude bound $\bar{M}$ (HonestDiD 0.2.8)")
    axD2.set_ylabel("95% C-LF CI (log units)")
    axD2.set_title("D2. Rambachan\u2013Roth Bounds (Grid-Censored Flagged)", loc="left", pad=5)
    axD2.set_xlim(-0.14, 2.16)
    axD2.set_ylim(-9.8, 5.6)
    axD2.legend(loc="lower center", fontsize=8.0, frameon=True, framealpha=0.96, ncol=2, columnspacing=1.2, handlelength=1.4)

    save_fig_both(fig, "fig1_global_moniliophthora_margins", "FIG 1")


# ---------------------------------------------------------------------------
# FIGURE 2: Pillar 1 Within-Bahia Digitized Exposure Map & Dynamic Gradient
# ---------------------------------------------------------------------------
def make_fig2():
    p1 = json.loads((RES_DIR / "v2_pillar1_bahia_results.json").read_text(encoding="utf-8"))
    exp = pd.read_csv(V2_DIR / "bahia_pereira1996_amc_exposure.csv")
    dyn = pd.read_csv(RES_DIR / "p1_dynamic_event_study.csv")
    cw = pd.read_csv(V2_DIR / "brazil_amc_crosswalk_closed_495.csv")
    cw_ba = cw[cw["uf_code"] == 29].copy()
    seats = pd.read_csv(MALHA_DIR / "ibge_municipios_seats_latlon.csv")
    seats["codigo_ibge"] = seats["codigo_ibge"].astype(int)
    ba_seats = seats[seats["codigo_ibge"] // 100000 == 29].set_index("codigo_ibge")

    muni_to_amc = dict(zip(cw_ba["unit_code"].astype(int), cw_ba["amc_code_1974_2025"].astype(int)))
    gj = json.loads(gzip.decompress((MALHA_DIR / "ba_417_municipios_ibge_v3.geojson.gz").read_bytes()))
    exp_map = exp.set_index("amc_code").to_dict("index")

    fig = plt.figure(figsize=(7.0, 8.4))
    gs = fig.add_gridspec(
        2, 2, height_ratios=[1.08, 1.02], width_ratios=[1.0, 1.15],
        left=0.10, right=0.98, top=0.96, bottom=0.07, hspace=0.35, wspace=0.58
    )

    # Panel A: IBGE AMC Choropleth
    axA = fig.add_subplot(gs[0, 0])
    cmap = plt.cm.YlOrRd
    patches_in, vals_in, patches_out = [], [], []
    for feat in gj["features"]:
        code = int(feat["properties"]["codarea"])
        ac = muni_to_amc.get(code)
        if ac not in exp_map:
            continue
        info = exp_map[ac]
        geom = feat["geometry"]
        polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
        for poly in polys:
            ext = np.asarray(poly[0], dtype=float)
            xk, yk = latlon_to_xy_km(ext[:, 1], ext[:, 0])
            pg = Polygon(np.column_stack([xk, yk]), closed=True)
            if info["primary_zone_code"] <= 5:
                patches_in.append(pg)
                vals_in.append(float(info["early_share_Z0_Z3"]))
            else:
                patches_out.append(pg)

    axA.add_collection(PatchCollection(patches_out, facecolor="#ECEFF1", edgecolor="#B0BEC5", linewidth=0.32, zorder=1))
    pc_in = PatchCollection(patches_in, cmap=cmap, edgecolor="#37474F", linewidth=0.40, zorder=2)
    pc_in.set_array(np.asarray(vals_in))
    pc_in.set_clim(0.0, 1.0)
    axA.add_collection(pc_in)

    ux, uy = latlon_to_xy_km(float(ba_seats.loc[2932705, "latitude"]), float(ba_seats.loc[2932705, "longitude"]))
    cx, cy = latlon_to_xy_km(float(ba_seats.loc[2905602, "latitude"]), float(ba_seats.loc[2905602, "longitude"]))
    axA.plot([ux, cx], [uy, cy], color="#1A5276", lw=1.1, ls="--", zorder=4)
    axA.scatter([ux, cx], [uy, cy], marker="*", s=75, facecolor="#00FFFF", edgecolor=C_DARK, lw=0.7, zorder=5)
    axA.annotate("Uru\u00e7uca", xy=(ux, uy), xytext=(ux + 42, uy + 24), fontsize=8.0, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", lw=0.7, color=C_DARK))
    axA.annotate("Camacan", xy=(cx, cy), xytext=(cx + 42, cy - 30), fontsize=8.0, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", lw=0.7, color=C_DARK))
    axA.text(0.5 * (ux + cx) - 102, 0.5 * (uy + cy) - 4, "93.2 km", fontsize=8.0, color="#1A5276", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.82))

    cbar = fig.colorbar(pc_in, ax=axA, fraction=0.052, pad=0.03, shrink=0.76)
    cbar.set_label("Early share (Apr 1991, 0\u20131)", fontsize=8.0)
    cbar.ax.tick_params(labelsize=8.0)
    axA.set_xlim(-165, 148)
    axA.set_ylim(-255, 225)
    axA.set_aspect("equal", adjustable="box")
    axA.set_xlabel("East\u2013West (km)")
    axA.set_ylabel("North\u2013South (km)")
    axA.set_title("A. Bahia Exposure Map", loc="left", pad=6)

    # Panel B: 1974-2000 Yearly Dynamic Gradient (Conley 100 km L=3)
    axB = fig.add_subplot(gs[0, 1])
    yrs = dyn["year"].values
    axB.axhline(0, color=C_DARK, lw=0.75, ls="--", alpha=0.7)
    axB.axvline(1988.5, color=C_GRAY, lw=0.85, ls=":", alpha=0.9)
    axB.axvspan(1989.5, 1995.5, color="#D6EAF8", alpha=0.38, zorder=0, label="1990\u201395 window")
    axB.axvspan(1998.5, 2000.5, color="#FADBD8", alpha=0.38, zorder=0, label="1999\u20132000 dip")

    p_lo = dyn["ppml_beta"] - 1.959964 * dyn["ppml_se100"]
    p_hi = dyn["ppml_beta"] + 1.959964 * dyn["ppml_se100"]
    axB.fill_between(yrs, p_lo, p_hi, color=C_BLUE, alpha=0.16)
    axB.plot(yrs, dyn["ppml_beta"], "-o", color=C_BLUE, lw=1.6, ms=3.2, label="PPML (ref. 1988)")
    axB.plot(yrs, dyn["ols_w_beta"], "--s", color=C_VERM, lw=1.25, ms=2.8, alpha=0.88, label="Weighted OLS")

    axB.annotate("2000: \u22120.86\n(post-hoc)", xy=(2000, -0.856), xytext=(1988.5, -1.48),
                 fontsize=8.0, color=C_VERM, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=C_VERM, alpha=0.95, lw=0.6),
                 arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.85))
    axB.set_xlim(1973.5, 2000.9)
    axB.set_ylim(-1.68, 1.48)
    axB.set_xlabel("Calendar year")
    axB.set_ylabel("Early-share gradient (log units)")
    axB.set_title(r"B. Yearly Dynamic Gradient ($N$ = 36)", loc="left", pad=6)
    axB.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.95, ncol=1, labelspacing=0.22, handlelength=1.4)

    # Panel C (Full 7.0-in width!): Primary, Joint-Trend & Robustness Forest Plot
    axC = fig.add_subplot(gs[1, :])
    pos_c = axC.get_position()
    axC.set_position([0.33, pos_c.y0, 0.64, pos_c.height])

    prim = p1["P1_Primary_PPML_InMap36"]["periods"]["e_90_95"]
    cor = p1["P1_Corrob_OLS_InMap36"]["weighted_1984_88"]["e_90_95"]
    s4a_p = p1["P1_S4_Robustness"]["S4a_joint_pretrend_extrapolation"]["ppml_90_95_conley100_L3"]
    s4a_o = p1["P1_S4_Robustness"]["S4a_joint_pretrend_extrapolation"]["ols_w_90_95_conley100_L3"]
    s2_b1 = p1["P1_S2_ShortRun_B1"]["1990_91_strict_pre_Apr1992_ppml"]
    s4c = p1["P1_S4_Robustness"]["S4c_continuous_map_uncertainty_fixed36"]
    s4b = p1["P1_S4_Robustness"]["S4b_LOAO_36_summary"]
    s4e_z0 = p1["P1_S4_Robustness"]["S4d_and_S4e_alternative_exposures"]["S4e_drop_Z0_Camacan_Urucuca"]["ppml_90_95"]
    s1_96 = p1["P1_Primary_PPML_InMap36"]["periods"]["e_96_00"]
    c_96 = p1["P1_Corrob_OLS_InMap36"]["weighted_1984_88"]["e_96_00"]

    specs = [
        ("Primary PPML (1990\u201395)", prim["coef"], prim["conley_100km_L3"]["ci_low"], prim["conley_100km_L3"]["ci_high"], C_BLUE, "ci"),
        ("Weighted OLS (1990\u201395)", cor["coef"], cor["conley_100km_L3"]["ci_low"], cor["conley_100km_L3"]["ci_high"], C_VERM, "ci"),
        ("Joint-trend PPML", s4a_p["est"], s4a_p["ci_low"], s4a_p["ci_high"], C_TEAL, "ci"),
        ("Joint-trend weighted OLS", s4a_o["est"], s4a_o["ci_low"], s4a_o["ci_high"], C_TEAL, "ci"),
        ("Short-run 1990\u201391 PPML", s2_b1["coef"], s2_b1["conley_100km_L3"]["ci_low"], s2_b1["conley_100km_L3"]["ci_high"], C_BLUE, "ci"),
        (r"Drop 1989 foci ($N$ = 34)", s4e_z0["coef"], s4e_z0["conley_100km_L3"]["ci_low"], s4e_z0["conley_100km_L3"]["ci_high"], C_GOLD, "ci"),
        ("Thin-plate spline PPML", s4c["tps_warp_ppml_90_95"]["coef"], s4c["tps_warp_ppml_90_95"]["conley_100km_L3"]["ci_low"], s4c["tps_warp_ppml_90_95"]["conley_100km_L3"]["ci_high"], C_BLUE, "ci"),
        ("200-shift PPML (2.5\u201397.5%)", s4c["shift200_ppml_90_95_median"], s4c["shift200_ppml_90_95_p025"], s4c["shift200_ppml_90_95_p975"], C_PURP, "range"),
        ("36-unit leave-one-out range", s4b["ppml_90_95_median"], s4b["ppml_90_95_min"], s4b["ppml_90_95_max"], C_PURP, "range"),
        ("Late 1996\u20132000 PPML", s1_96["coef"], s1_96["conley_100km_L3"]["ci_low"], s1_96["conley_100km_L3"]["ci_high"], C_GRAY, "ci"),
        ("Late 1996\u20132000 OLS", c_96["coef"], c_96["conley_100km_L3"]["ci_low"], c_96["conley_100km_L3"]["ci_high"], C_GRAY, "ci"),
    ]

    yc = np.arange(len(specs))[::-1]
    axC.axvline(0, color=C_DARK, lw=0.8, ls="--")
    axC.axvspan(-1.20, 0.0, color="#FADBD8", alpha=0.16, zorder=0)
    for yi, (lbl, pt, lo_v, hi_v, col, kind) in zip(yc, specs):
        if kind == "ci":
            axC.errorbar(pt, yi, xerr=[[pt - lo_v], [hi_v - pt]], fmt="o", color=col, ms=4.2, elinewidth=1.15, capsize=2.2)
        else:
            axC.plot([lo_v, hi_v], [yi, yi], color=col, lw=3.2, alpha=0.80, solid_capstyle="round")
            axC.scatter([pt], [yi], color=C_DARK, s=18, zorder=4)
        axC.text(hi_v + 0.04, yi, f"{pt:+.2f}", va="center", ha="left", fontsize=8.0, color=C_DARK)

    axC.set_yticks(yc)
    axC.set_yticklabels([s[0] for s in specs], fontsize=8.0)
    axC.set_xlim(-1.20, 1.25)
    axC.set_xlabel("Early-share log contrast (95% Conley 100 km CI or stress range)")
    axC.set_title("C. Within-Bahia 1990-95 Contrasts & Robustness", loc="left", pad=6)
    axC.text(0.02, 0.96, "Shaded (<0):\nhypothesized\nearly decline",
             transform=axC.transAxes, va="top", fontsize=8.0, color="#922B21",
             bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#E6B0AA", alpha=0.94, lw=0.6))

    save_fig_both(fig, "fig2_bahia_spread_and_dynamics", "FIG 2")


# ---------------------------------------------------------------------------
# FIGURE 3: Bahia Confounding, 986 Placebos & Auxiliary ES / Log-Scale ASCM
# ---------------------------------------------------------------------------
def make_fig3():
    p1 = json.loads((RES_DIR / "v2_pillar1_bahia_results.json").read_text(encoding="utf-8"))
    aux = json.loads((RES_DIR / "v2_auxiliary_and_scenarios_results.json").read_text(encoding="utf-8"))
    exp = pd.read_csv(V2_DIR / "bahia_pereira1996_amc_exposure.csv")
    amc = pd.read_csv(V2_DIR / "brazil_ibge_amc_closed_1974_2000.csv.gz")
    plac = pd.read_csv(RES_DIR / "p1_s5_placebo_986_seat_pairs_ppml.csv")
    baes = pd.read_csv(RES_DIR / "aux_bahia_es_state_series_1974_2000.csv")

    fig = plt.figure(figsize=(7.0, 8.0))
    gs = fig.add_gridspec(
        2, 2, height_ratios=[1.0, 1.05],
        left=0.11, right=0.98, top=0.95, bottom=0.07, hspace=0.40, wspace=0.46
    )

    # Panel A: Pre-1989 Geographic Growth Confounding
    axA = fig.add_subplot(gs[0, 0])
    ba = amc[(amc["uf_name"] == "Bahia") & (amc["amc_code"].isin(exp["amc_code"]))].copy()
    m74 = ba[ba["year"].between(1974, 1983)].groupby("amc_code")["cacao_prod_obs_sum"].mean()
    m84 = ba[ba["year"].between(1984, 1988)].groupby("amc_code")["cacao_prod_obs_sum"].mean()
    gdf = exp[["amc_code", "dist_min_foci_km", "primary_zone_code"]].copy()
    gdf["m74"] = gdf["amc_code"].map(m74)
    gdf["m84"] = gdf["amc_code"].map(m84)
    gdf["growth"] = np.log((gdf["m84"] + 1.0) / (gdf["m74"] + 1.0))
    gdf["in_map"] = gdf["primary_zone_code"] <= 5

    for flag, col, lbl in [(True, C_BLUE, "In-map (36)"), (False, C_GOLD, "Outside (53)")]:
        sub = gdf[gdf["in_map"] == flag]
        sz = 14.0 + 110.0 * np.sqrt(sub["m84"] / max(gdf["m84"].max(), 1.0))
        axA.scatter(sub["dist_min_foci_km"], sub["growth"], s=sz, c=col, alpha=0.72, edgecolor=C_DARK, lw=0.4, label=lbl)

    x_km = gdf["dist_min_foci_km"].values / 100.0
    slope_w, int_w = np.polyfit(x_km, gdf["growth"].values, 1, w=np.sqrt(np.maximum(gdf["m84"].values, 1.0)))
    xs = np.linspace(0, gdf["dist_min_foci_km"].max(), 100)
    axA.plot(xs, int_w + slope_w * (xs / 100.0), color=C_VERM, lw=1.6, label="+0.708 / 100 km")
    axA.axhline(0, color=C_DARK, lw=0.7, ls="--", alpha=0.6)
    axA.text(0.03, 0.85, "$P$ < 0.0001\n$r$ = +0.500",
             transform=axA.transAxes, fontsize=8.0,
             bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=C_VERM, alpha=0.94, lw=0.6))
    axA.set_xlim(-10, 330)
    axA.set_ylim(-2.35, 3.65)
    axA.set_xlabel("Distance to focus (km)")
    axA.set_ylabel("Pre-1989 log growth (log units)")
    axA.set_title("A. Pre-1989 Expansion", loc="left", pad=5)
    axA.legend(loc="lower right", fontsize=8.0, frameon=True, framealpha=0.96, handlelength=1.1, labelspacing=0.16, borderpad=0.30)

    # Panel B: Exhaustive 986-Seat-Pair Spatial-Placebo Benchmark
    axB = fig.add_subplot(gs[0, 1])
    vals = plac["ppml_90_95_beta"].dropna().astype(float).values
    sp = p1["P1_S5_S6_All89_Distance_and_Placebo"]["spatial_placebo_pollmann2022_exhaustive"]
    obs_b = sp["two_seat_986_pairs_obs_90_95"]
    obs_rk = sp["two_seat_986_pairs_rank_90_95"]

    axB.hist(vals, bins=26, color="#AEB6BF", edgecolor="white", alpha=0.9, label="986 seat pairs")
    axB.axvline(0, color=C_DARK, lw=0.75, ls="--")
    axB.axvline(obs_b, color=C_VERM, lw=1.9, label=f"Observed ({obs_b:+.2f})")
    axB.text(0.28, 0.62,
             f"Rank = {obs_rk:.4f}\n(96\u201300: {sp['two_seat_986_pairs_obs_96_00']:+.2f},\nrank = {sp['two_seat_986_pairs_rank_96_00']:.3f})",
             transform=axB.transAxes, fontsize=8.0,
             bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=C_VERM, alpha=0.95, lw=0.6))
    axB.set_ylim(0, 122)
    axB.set_xlabel("All-89 PPML slope (log units / 100 km)")
    axB.set_ylabel("Candidate pairs (count)")
    axB.set_title("B. 986-Pair Spatial Placebo", loc="left", pad=5)
    axB.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.95, handlelength=1.2, labelspacing=0.2)

    # Panel C: Bahia vs ES Indexed Trajectory & Unverified 1991->1992 Area Step
    axC = fig.add_subplot(gs[1, 0])
    ba_base_q = baes[baes["year"].between(1984, 1988)]["ba_prod_tonnes"].mean()
    es_base_q = baes[baes["year"].between(1984, 1988)]["es_prod_tonnes"].mean()
    ba_base_a = baes[baes["year"].between(1984, 1988)]["ba_area_ha"].mean()

    axC.plot(baes["year"], 100.0 * baes["ba_prod_tonnes"] / ba_base_q, "-o", color=C_VERM, lw=1.6, ms=2.9, label="Bahia prod.")
    axC.plot(baes["year"], 100.0 * baes["es_prod_tonnes"] / es_base_q, "-s", color=C_BLUE, lw=1.4, ms=2.8, label="ES prod.")
    axC.plot(baes["year"], 100.0 * baes["ba_area_ha"] / ba_base_a, "--^", color=C_TEAL, lw=1.35, ms=2.7, label="Bahia area")
    axC.axvline(1989, color=C_DARK, lw=0.8, ls=":")
    axC.axvspan(1986.7, 1989.3, color="#D6EAF8", alpha=0.35, zorder=0)
    axC.annotate("ES drop", xy=(1988, 100.0 * baes.loc[baes["year"] == 1988, "es_prod_tonnes"].iloc[0] / es_base_q),
                 xytext=(1974.5, 148), fontsize=8.0, color=C_BLUE, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.8))
    axC.annotate("+11.7% step", xy=(1992, 100.0 * baes.loc[baes["year"] == 1992, "ba_area_ha"].iloc[0] / ba_base_a),
                 xytext=(1990.2, 166), fontsize=8.0, color=C_TEAL, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.8))
    axC.set_xlim(1973.5, 2000.6)
    axC.set_ylim(28, 185)
    axC.set_xlabel("Calendar year")
    axC.set_ylabel("Index (1984\u201388 = 100)")
    axC.set_title("C. Statewide Trends & 1992 Step", loc="left", pad=5)
    axC.legend(loc="lower left", fontsize=8.0, frameon=True, framealpha=0.95, handlelength=1.4, labelspacing=0.2)

    # Panel D: Auxiliary Bahia-ES Baseline Sensitivity & Log-Scale Descriptive ASCM
    axD = fig.add_subplot(gs[1, 1])
    mb = aux["aux_1_bahia_descriptive_and_es_comparison"]["multi_baseline_did"]
    ascm = aux["aux_2_state_ascm_descriptive"]

    labels_d = [
        "BA\u2013ES 82\u201388",
        "BA\u2013ES 84\u201388",
        "BA\u2013ES 86\u201388",
        "BA\u2013ES 1988",
        "BA\u2013ES 96\u201300",
        r"ASCM $\log\,Q$",
        r"ASCM $\log\,A$",
        r"ASCM $\log\,Y$",
    ]
    vals_d = [
        mb["1982_88"]["post_1990_00"]["weighted_log_Q"],
        mb["1984_88_primary"]["post_1990_00"]["weighted_log_Q"],
        mb["1986_88"]["post_1990_00"]["weighted_log_Q"],
        mb["1988_single_yr"]["post_1990_00"]["weighted_log_Q"],
        mb["1984_88_primary"]["post_1996_00"]["weighted_log_Q"],
        ascm["post_1990_2000_prod"]["mean_gap"],
        ascm["post_1990_2000_area"]["mean_gap"],
        ascm["post_1990_2000_yield_recomp"]["mean_gap"],
    ]
    cols_d = [C_BLUE, C_BLUE, C_BLUE, C_VERM, "#5DADE2", C_DARK, C_TEAL, C_GOLD]
    yd = np.arange(len(labels_d))[::-1]

    axD.axvline(0, color=C_DARK, lw=0.8, ls="--")
    axD.barh(yd, vals_d, height=0.60, color=cols_d, alpha=0.88)
    for yi, v in zip(yd, vals_d):
        xpos = v - 0.03 if v < 0 else v + 0.03
        ha = "right" if v < 0 else "left"
        axD.text(xpos, yi, f"{v:+.2f}", va="center", ha=ha, fontsize=8.0, fontweight="bold", color=C_DARK)
    axD.axhline(2.5, color=C_LGRAY, lw=0.85, ls=":")
    axD.set_yticks(yd)
    axD.set_yticklabels(labels_d, fontsize=8.0)
    axD.set_xlim(-1.18, 0.56)
    axD.set_xlabel("Log gap (\u22120.25 = +0.17 \u2212 0.42)")
    axD.set_title("D. BA\u2013ES Fragility & ASCM", loc="left", pad=5)

    save_fig_both(fig, "fig3_bahia_confounding_and_auxiliary", "FIG 3")


# ---------------------------------------------------------------------------
# FIGURE 4: Conditional West African Biosecurity Stress Scenarios (2-Panel!)
# ---------------------------------------------------------------------------
def make_fig4():
    aux = json.loads((RES_DIR / "v2_auxiliary_and_scenarios_results.json").read_text(encoding="utf-8"))
    sc = aux["aux_4_conditional_biosecurity_scenarios"]["scenarios"]

    fig = plt.figure(figsize=(7.0, 3.7))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.08], left=0.10, right=0.98, top=0.89, bottom=0.19, wspace=0.32)

    # Panel A: Conditional 15-Year Cumulative Loss Scenarios
    axA = fig.add_subplot(gs[0, 0])
    sc_keys = [
        ("Mon_Pre5Mean1k_7_PRIMARY", r"$\mathit{Moniliophthora}$" + "\n" + r"mean ($N$=7)", C_VERM),
        ("Mon_PreMax1k_8_S1", r"$\mathit{Moniliophthora}$" + "\n" + r"max ($N$=8)", C_BLUE),
        ("All_Invaded_18_S2", "All invasions\n" + r"($N$=18)", C_GRAY),
    ]
    xs = np.arange(len(sc_keys))
    axA.axhline(0, color=C_DARK, lw=0.8, ls="--")
    for xi, (k, lbl, col) in zip(xs, sc_keys):
        d = sc[k]
        pt = d["cum_loss_million_tonnes_point"]
        lo, hi = d["cum_loss_million_tonnes_ci95"]
        axA.bar(xi, pt, width=0.52, color=col, alpha=0.82, edgecolor=C_DARK, lw=0.6)
        axA.errorbar(xi, pt, yerr=[[pt - lo], [hi - pt]], fmt="none", ecolor=C_DARK, elinewidth=1.2, capsize=3.5)
        note = "spans 0" if d["ci95_spans_zero"] else f"[{lo:.1f}, {hi:.1f}]"
        axA.text(xi, hi + 1.2, f"{pt:.2f} Mt\n{note}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=col)

    axA.set_xticks(xs)
    axA.set_xticklabels([x[1] for x in sc_keys], fontsize=8.0)
    axA.set_ylim(-14.5, 34.5)
    axA.set_ylabel("Conditional 15-yr loss (Mt)")
    axA.set_title("A. West Africa Loss Scenarios", loc="left", pad=6)

    # Panel B: Conditional Immediate-Onset (t=0) Break-Even Prob. Reduction (pp)
    axB = fig.add_subplot(gs[0, 1])
    vt = sc["Mon_Pre5Mean1k_7_PRIMARY"]["valuation_and_breakeven_5pct_discount"]
    costs = np.array([10.0, 25.0, 50.0])
    # Zero-overlap offsets for the 10M points: blue above, orange left, teal below
    for p_key, p_lbl, col, mk, cfg_10 in [
        ("price_2500_usd_t", "USD 2,500/t (PV 26.4B)", C_BLUE, "o", (0.0, +0.10, "center", "bottom")),
        ("price_3500_usd_t", "USD 3,500/t (PV 36.9B)", C_VERM, "s", (-1.8, 0.00, "right", "center")),
        ("price_5000_usd_t", "USD 5,000/t (PV 52.7B)", C_TEAL, "^", (0.0, -0.10, "center", "top")),
    ]:
        pp = vt[p_key].get("t0_probability_reduction_pp") or vt[p_key]["breakeven_thresholds"]
        k10 = next(k for k in pp if "10M" in k)
        k25 = next(k for k in pp if "25M" in k)
        k50 = next(k for k in pp if "50M" in k)
        ys = [pp[k10], pp[k25], pp[k50]]
        axB.plot(costs, ys, f"-{mk}", color=col, lw=1.7, ms=4.8, label=p_lbl)
        dx10, dy10, ha10, va10 = cfg_10
        for ci, (cx, cy) in enumerate(zip(costs, ys)):
            if ci == 0:
                axB.text(cx + dx10, cy + dy10, f"{cy:.2f}", ha=ha10, va=va10, fontsize=8.0, color=col)
            elif ci == 1 and p_key == "price_5000_usd_t":
                axB.text(cx, cy - 0.10, f"{cy:.2f}", ha="center", va="top", fontsize=8.0, color=col)
            else:
                axB.text(cx, cy + 0.09, f"{cy:.2f}", ha="center", va="bottom", fontsize=8.0, color=col)

    axB.set_xticks(costs)
    axB.set_xticklabels(["10M", "25M", "50M"], fontsize=8.0)
    axB.set_xlim(1, 58)
    axB.set_ylim(-0.05, 2.50)
    axB.set_xlabel("Annual budget (USD/yr)")
    axB.set_ylabel(r"Break-even $t$ = 0 prob. (pp)")
    axB.set_title(r"B. Conditional $t$ = 0 Ratio (pp)", loc="left", pad=6)
    axB.legend(loc="upper left", fontsize=8.0, frameon=True, framealpha=0.96, handlelength=1.4, labelspacing=0.22)

    save_fig_both(fig, "fig4_biosecurity_scenarios", "FIG 4")


# ---------------------------------------------------------------------------
# FIGURE S1 (SI-ONLY): Exploratory Ghana Wet-Season Rainfall Heterogeneity
# ---------------------------------------------------------------------------
def make_figS1():
    aux = json.loads((RES_DIR / "v2_auxiliary_and_scenarios_results.json").read_text(encoding="utf-8"))
    gh = aux["aux_3_ghana_exploratory"]["results"]

    fig = plt.figure(figsize=(7.0, 3.8))
    ax = fig.add_axes([0.22, 0.16, 0.75, 0.74])
    wv = gh["western_volta_vs_rest"]
    br = gh["west_ashanti_ba_vs_east_central"]
    prod_disp = {
        "TAMSAT_main": "TAMSAT (main)",
        "CHIRPS": "CHIRPS",
        "PERSIANN": "PERSIANN",
        "TAMSAT_025": "TAMSAT (0.25\u00b0)",
    }
    prods = [f"{prod_disp.get(r['product'], r['product'])}\n($N$ = {r['n_districts']})" for r in wv]
    yg = np.arange(len(prods))[::-1]
    off = 0.17

    ax.axvline(0, color=C_DARK, lw=0.8, ls="--")
    for yi, r1, r2 in zip(yg, wv, br):
        d1, se1, h1 = r1["geo_dry_ctrl_diff"], r1["geo_dry_ctrl_conley100_se"], r1["geo_dry_ctrl_holm_fwer_p"]
        col1 = C_VERM if h1 < 0.05 else C_GOLD
        ax.errorbar(d1, yi + off, xerr=1.959964 * se1, fmt="o", color=col1, ms=5.0, elinewidth=1.3, capsize=2.8,
                    label=r"Western/Volta vs Rest ($P_{\mathrm{Holm}}$ < 0.05)" if (yi == yg[0]) else "")
        ax.text(d1 - 1.959964 * se1 - 0.004, yi + off, f"$P_{{\\mathrm{{Holm}}}}$={h1:.3f}", va="center", ha="right",
                fontsize=8.0, color=col1, fontweight="bold" if h1 < 0.05 else "normal")

        d2, se2, h2 = r2["geo_dry_ctrl_diff"], r2["geo_dry_ctrl_conley100_se"], r2["geo_dry_ctrl_holm_fwer_p"]
        ax.errorbar(d2, yi - off, xerr=1.959964 * se2, fmt="s", color=C_BLUE, ms=4.5, elinewidth=1.15, capsize=2.5, alpha=0.88,
                    label="Broad West/Ashanti/BA/Volta vs East-Cent." if (yi == yg[0]) else "")
        # Keep label strictly right of the dashed zero line when whisker ends just left of 0
        x_lbl2 = max(d2 + 1.959964 * se2 + 0.004, 0.005)
        ax.text(x_lbl2, yi - off, f"$P_{{\\mathrm{{Holm}}}}$={h2:.2f}", va="center", ha="left", fontsize=8.0, color=C_BLUE)

    ax.errorbar([], [], xerr=[], fmt="o", color=C_GOLD, ms=5.0, label=r"Western/Volta vs Rest ($P_{\mathrm{Holm}} \geq$ 0.05)")
    ax.set_yticks(yg)
    ax.set_yticklabels(prods, fontsize=8.0)
    ax.set_xlim(-0.195, 0.125)
    ax.set_ylim(-1.20, 3.55)
    ax.set_xlabel("Wet-season slope diff. (frac. prod. per local rainfall SD; Conley 100 km)")
    ax.set_title("Figure S1. Exploratory Ghana Rainfall Heterogeneity (SI-Only)", loc="left", pad=6)
    ax.legend(loc="lower center", fontsize=8.0, frameon=True, framealpha=0.96, ncol=1, labelspacing=0.22)

    save_fig_both(fig, "figS1_ghana_exploratory", "FIG S1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", choices=["ready", "all"], default="all")
    args = ap.parse_args()
    if args.subset == "all":
        make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_figS1()


if __name__ == "__main__":
    main()
