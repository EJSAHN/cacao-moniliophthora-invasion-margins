"""V2 Step 4 (Outcome-Blind — Zero Post-1988 Cacao Outcomes Used in Any Calculation!):
Georeference Pereira, Almeida & Santos (1996) Figure 2 against IBGE Bahia Municipal
Seat Coordinates & Polygons, Trace All 5 Spread Contours + Effective Coverage Mask
(defined explicitly as MapFrame U all mapped contours), Compute 2 km x 2 km Point-Grid
Area-Overlap Exposure Shares & Local Tangent-Plane Euclidean Distances, Quantify Both
Discrete and Continuous (early_share_Z0_Z3) Affine-vs-TPS and Rigid-Shift Sensitivity,
and Freeze the Consistent 986 Seat-Based Spatial-Placebo Pair Table.

Copyright note: Pereira1996_figure_002.jpg is used locally for scientific digitization only and
is NEVER redistributed. Outputs contain only derived numeric coordinates, polygon vertices,
and AMC exposure tables.
"""
import gzip
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
from _env import bootstrap_env

bootstrap_env()

import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath
from scipy.linalg import solve

MALHA_DIR = ROOT / "data" / "raw" / "ibge_malhas"
MAP_WORK = ROOT / "scratch" / "map_work"
V2_DIR = ROOT / "data" / "v2"
V2_DIR.mkdir(parents=True, exist_ok=True)

# Local tangent-plane projection centered on Bahia cacao belt (-14.80 S, -39.30 W) in km (WGS84)
LAT0 = -14.80
LON0 = -39.30
KM_PER_DEG_LAT = 110.646
KM_PER_DEG_LON = 111.320 * math.cos(math.radians(LAT0))


def latlon_to_xy_km(lat, lon):
    return (lon - LON0) * KM_PER_DEG_LON, (lat - LAT0) * KM_PER_DEG_LAT


# ---------------------------------------------------------------------------
# 1. Official IBGE Bahia Municipal Seat Coordinates & 33 Verified Town GCPs
#    (Read from 50-px grid crops of Pereira1996_figure_002.jpg, 2087 x 2777 px;
#     misprinted 'P. Brasil' west of Ibicarai intentionally excluded.)
# ---------------------------------------------------------------------------
seats = pd.read_csv(MALHA_DIR / "ibge_municipios_seats_latlon.csv")
seats["codigo_ibge"] = seats["codigo_ibge"].astype(int)
ba_seats = seats[seats["codigo_ibge"] // 100000 == 29].set_index("codigo_ibge")

GCPS_VERIFIED = [
    (2918001, "Jequie", 743, 197),
    (2924678, "Pirai do Norte", 1643, 134),
    (2905800, "Camamu", 1830, 315),
    (2918308, "Jitauna", 943, 381),
    (2912905, "Ibirataia", 1215, 439),
    (2900603, "Aiquara", 980, 495),
    (2913903, "Ipiau", 1140, 526),
    (2915106, "Itagi", 783, 545),
    (2903102, "Barra do Rocha", 1235, 577),
    (2932309, "Ubata", 1355, 622),       # Fixed code: 2932309 Ubata
    (2915205, "Itagiba", 980, 672),
    (2911501, "Gongogi", 1395, 718),
    (2920700, "Marau", 1945, 535),
    (2914901, "Itacare", 1945, 715),
    (2916609, "Itapitanga", 1290, 862),
    (2908002, "Coaraci", 1298, 1130),
    (2915502, "Itajuipe", 1530, 1138),
    (2903300, "Barro Preto (L. Junior)", 1395, 1235),
    (2914802, "Itabuna", 1600, 1265),
    (2913606, "Ilheus", 1860, 1250),
    (2912103, "Ibicarai", 1253, 1340),   # Fixed code: 2912103 Ibicarai
    (2916203, "Itape", 1437, 1367),
    (2904704, "Buerarema", 1580, 1442),
    (2929354, "Sao Jose da Vitoria", 1545, 1538),
    (2915403, "Itaju do Colonia", 1062, 1658),
    (2902252, "Arataca", 1425, 1815),
    (2932507, "Una", 1838, 1825),
    (2905602, "Camacan", 1298, 1938),
    (2928059, "Santa Luzia", 1563, 1958),
    (2923902, "Pau Brasil", 1170, 1995),
    (2920908, "Mascote", 1577, 2110),
    (2925402, "Potiragua", 945, 2158),
    (2906303, "Canavieiras", 1938, 2222),
]

gcp_rows = []
for code, lbl, px, py in GCPS_VERIFIED:
    r = ba_seats.loc[code]
    xk, yk = latlon_to_xy_km(float(r["latitude"]), float(r["longitude"]))
    gcp_rows.append({
        "unit_code": code, "label_on_map": lbl, "ibge_name": r["nome"],
        "px": px, "py": py, "lat": float(r["latitude"]), "lon": float(r["longitude"]),
        "x_km": xk, "y_km": yk,
    })
df_gcp = pd.DataFrame(gcp_rows)
P = df_gcp[["px", "py"]].values.astype(float)
XY = df_gcp[["x_km", "y_km"]].values.astype(float)
N_GCP = len(df_gcp)


def fit_affine(P_in, XY_in):
    A = np.column_stack([P_in[:, 0], P_in[:, 1], np.ones(len(P_in))])
    coef, _, _, _ = np.linalg.lstsq(A, XY_in, rcond=None)
    return coef


def pred_affine(P_q, coef):
    A = np.column_stack([P_q[:, 0], P_q[:, 1], np.ones(len(P_q))])
    return A @ coef


def fit_tps_scaled(P_in, XY_in, reg=1e-2):
    # Scale inputs to [-1, 1] for exact conditioning (zero LinAlgWarning!)
    mu = P_in.mean(axis=0)
    sd = P_in.std(axis=0) + 1e-12
    Pn = (P_in - mu) / sd
    n = len(Pn)
    diff = Pn[:, None, :] - Pn[None, :, :]
    r2 = np.sum(diff ** 2, axis=2)
    K = np.where(r2 > 0, 0.5 * r2 * np.log(np.maximum(r2, 1e-18)), 0.0)
    P_aug = np.column_stack([np.ones(n), Pn])
    M = np.zeros((n + 3, n + 3))
    M[:n, :n] = K + reg * np.eye(n)
    M[:n, n:] = P_aug
    M[n:, :n] = P_aug.T
    rhs = np.vstack([XY_in, np.zeros((3, 2))])
    sol = solve(M, rhs)
    return (mu, sd, Pn, sol)


def pred_tps_scaled(P_q, model):
    mu, sd, Pn, sol = model
    Pq = (P_q - mu) / sd
    n = len(Pn)
    diff = Pq[:, None, :] - Pn[None, :, :]
    r2 = np.sum(diff ** 2, axis=2)
    K = np.where(r2 > 0, 0.5 * r2 * np.log(np.maximum(r2, 1e-18)), 0.0)
    P_aug = np.column_stack([np.ones(len(Pq)), Pq])
    return K @ sol[:n] + P_aug @ sol[n:]


# Exact LOO CV comparison: Affine vs Regularized TPS (selection strictly outcome-blind!)
loo_aff = np.array([
    float(np.linalg.norm(pred_affine(P[i:i+1], fit_affine(np.delete(P, i, 0), np.delete(XY, i, 0)))[0] - XY[i]))
    for i in range(N_GCP)
])
aff_rmse = float(np.sqrt(np.mean(loo_aff ** 2)))

best_tps_reg, best_tps_rmse, best_loo_tps = None, 1e9, None
for reg in [1e-3, 1e-2, 5e-2, 0.1, 0.25, 0.5, 1.0, 2.0]:
    loo_t = np.array([
        float(np.linalg.norm(pred_tps_scaled(P[i:i+1], fit_tps_scaled(np.delete(P, i, 0), np.delete(XY, i, 0), reg=reg))[0] - XY[i]))
        for i in range(N_GCP)
    ])
    rmse_t = float(np.sqrt(np.mean(loo_t ** 2)))
    if rmse_t < best_tps_rmse:
        best_tps_rmse, best_tps_reg, best_loo_tps = rmse_t, reg, loo_t

df_gcp["loo_err_affine_km"] = np.round(loo_aff, 3)
df_gcp["loo_err_tps_km"] = np.round(best_loo_tps, 3)
df_gcp.to_csv(V2_DIR / "pereira1996_gcp_residuals.csv", index=False)

# Pre-committed outcome-blind warp rule: use Affine if its LOO RMSE <= 5.0 km AND within 0.5 km of TPS
# (prevents overfitting local hand-drawn quirks); otherwise use lowest-LOO-RMSE regularized TPS.
use_tps = (best_tps_rmse + 0.5 < aff_rmse)
primary_warp_name = f"TPS_reg_{best_tps_reg}" if use_tps else "Affine_2D"
primary_loo_rmse = best_tps_rmse if use_tps else aff_rmse
print(f"[1] Georeferencing LOO CV (N={N_GCP} verified IBGE town seats):")
print(f"    Affine 2D       : LOO RMSE = {aff_rmse:.3f} km | median = {np.median(loo_aff):.3f} km | max = {np.max(loo_aff):.3f} km")
print(f"    TPS (reg={best_tps_reg:g}) : LOO RMSE = {best_tps_rmse:.3f} km | median = {np.median(best_loo_tps):.3f} km | max = {np.max(best_loo_tps):.3f} km")
print(f"    Selected primary warp: {primary_warp_name} (LOO RMSE = {primary_loo_rmse:.3f} km | gate <= 5.0 km: {'PASS' if primary_loo_rmse <= 5.0 else 'FAIL'})")
print("\n    Top 6 Affine LOO residuals:")
print(df_gcp.sort_values("loo_err_affine_km", ascending=False)[["label_on_map", "ibge_name", "loo_err_affine_km", "loo_err_tps_km"]].head(6).to_string(index=False))

aff_fwd = fit_affine(P, XY)
tps_fwd = fit_tps_scaled(P, XY, reg=best_tps_reg)
aff_inv = fit_affine(XY, P)
tps_inv = fit_tps_scaled(XY, P, reg=best_tps_reg)


def map_px_to_km(pts_px, use_tps_flag=use_tps):
    return pred_tps_scaled(pts_px, tps_fwd) if use_tps_flag else pred_affine(pts_px, aff_fwd)


def map_km_to_px(pts_km, use_tps_flag=use_tps):
    return pred_tps_scaled(pts_km, tps_inv) if use_tps_flag else pred_affine(pts_km, aff_inv)


# ---------------------------------------------------------------------------
# 2. Digitized Nested Spread Contour Polygons in Pixel Coordinates (Pereira Fig. 2)
#    Traced directly from 50-px grid crops; verified visually on overlay PNG!
#    Hierarchy: Z0 (1989 foci) -> Z1 (18-04-90) -> Z2 (22-11-90) -> Z3 (21-04-91) -> Z4 (20-04-92)
#               -> Z5 (inside cocoa-belt map boundary, unshaded as of 20-04-92)
#               -> outside_map_frame (outside Figure 2 zoomed domain)
# ---------------------------------------------------------------------------
# Z0: 1989 Primary foci (\\\\ downward-right diagonal ovals)
Z0_POLYS_PX = [
    # Northern focus (Urucuca primary focus oval, NW of Urucuca label)
    [(1442, 975), (1470, 968), (1505, 995), (1516, 1045), (1500, 1082), (1465, 1072), (1442, 1025)],
    # Southern focus (Camacan primary focus oval, SSE of Camacan dot)
    [(1285, 1955), (1315, 1955), (1345, 1995), (1340, 2042), (1308, 2052), (1280, 2020), (1276, 1980)],
]

# Z1: 1 year later (18-04-90, cross-hatched xxxx regions — cumulative includes Z0)
Z1_POLYS_PX = [
    # Northern cross-hatched lobe (Ibirapitanga, Ubaitaba, A. Leal, Itacare, Urucuca, NE Ilheus coast)
    [
        (1530, 500), (1600, 465), (1710, 455), (1830, 470), (1880, 515),
        (1890, 585), (1960, 610), (1955, 720), (1940, 815), (1895, 915),
        (1885, 1040), (1865, 1175), (1872, 1270), (1845, 1280), (1805, 1245),
        (1785, 1190), (1755, 1135), (1700, 1090), (1640, 1075), (1575, 1055),
        (1515, 1040), (1485, 970), (1515, 900), (1530, 820), (1575, 745),
        (1555, 675), (1525, 615), (1505, 555),
    ],
    # Southern cross-hatched lobe (Jussari, Camacan; stops north of Pau Brasil Z2 dark-stipple band!)
    [
        (1245, 1630), (1325, 1630), (1405, 1665), (1450, 1730), (1458, 1815),
        (1450, 1915), (1420, 1995), (1365, 2055), (1315, 2055), (1278, 1985),
        (1220, 1945), (1130, 1935), (1048, 1935), (1045, 1865), (1075, 1780),
        (1135, 1700), (1195, 1650),
    ],
]

# Z2: 1.5 years later (22-11-90, dark stipple/near-solid bands — cumulative includes Z1)
Z2_POLYS_PX = [
    # Northern dark band (W flank of A. Leal / Urucuca)
    [
        (1505, 725), (1580, 720), (1585, 815), (1530, 910), (1515, 1030),
        (1475, 1080), (1440, 1050), (1435, 955), (1438, 865), (1460, 775),
    ],
    # Southern dark band (Pau Brasil SW lobe)
    [
        (1055, 1910), (1165, 1905), (1265, 1945), (1325, 2020), (1320, 2085),
        (1225, 2100), (1130, 2080), (1065, 2015), (1042, 1955),
    ],
]

# Z3: 2 years later (21-04-91, //// upward-right diagonal hatching — cumulative includes Z2)
Z3_POLYS_PX = [
    # Northern/central //// belt (Itagiba, B. Rocha, Gongogi, Ubata edge, Itajuipe, Ibirapitanga north rim)
    [
        (1015, 550), (1095, 560), (1175, 565), (1245, 520), (1300, 535),
        (1320, 620), (1375, 650), (1425, 600), (1485, 510), (1555, 445),
        (1655, 425), (1765, 425), (1870, 445), (1895, 515), (1915, 600),
        (1930, 720), (1880, 980), (1855, 1255), (1795, 1235), (1685, 1225),
        (1585, 1245), (1515, 1245), (1460, 1190), (1435, 1105), (1410, 995),
        (1380, 945), (1345, 885), (1275, 855), (1175, 815), (1055, 795),
        (985, 755), (945, 685), (955, 610),
    ],
    # Marau peninsula eastern //// strip
    [
        (1895, 530), (1945, 470), (1985, 360), (2005, 240), (2035, 230),
        (2055, 295), (2035, 415), (1985, 525), (1935, 565),
    ],
    # Southern //// lobe (Arataca, Santa Luzia, Mascote)
    [
        (1400, 1680), (1495, 1695), (1595, 1755), (1665, 1835), (1705, 1930),
        (1710, 2025), (1675, 2100), (1585, 2145), (1465, 2150), (1365, 2120),
        (1305, 2060), (1325, 1900), (1360, 1775),
    ],
]

# Z4: 3 years later (20-04-92, continuous fine gray stipple covering nearly the whole central belt)
Z4_POLYS_PX = [
    [
        # Northern top rim: Jequie -> Ibirataia -> Pirai do Norte -> Camamu -> coast
        (740, 120), (880, 130), (1050, 160), (1205, 185), (1330, 235),
        (1450, 185), (1585, 110), (1660, 75), (1735, 105), (1835, 85),
        (1895, 145), (1905, 215), (1955, 235), (1905, 265), (1875, 325),
        (1955, 345), (1960, 445), (1910, 480), (1960, 650), (1945, 800),
        (1895, 950), (1865, 1180), (1875, 1275),
        # South of Ilheus coast -> Buerarema -> Sao Jose da Vitoria -> Arataca/Una border -> Canavieiras!
        (1865, 1365), (1845, 1455), (1775, 1555), (1725, 1605), (1655, 1645),
        (1655, 1735), (1705, 1825), (1765, 1925), (1845, 2025), (1925, 2125),
        (1955, 2215), (1935, 2265), (1845, 2315), (1700, 2365), (1525, 2395),
        (1350, 2390), (1185, 2355), (1055, 2295), (960, 2210), (915, 2115),
        (900, 1985), (925, 1835), (975, 1705), (1065, 1615), (1185, 1530),
        (1320, 1465), (1440, 1450),
        # Central waist west side: Buerarema/Ibicarai/P.Brasil/Coaraci/Itapitanga/Itagi/Jequie
        (1335, 1405), (1225, 1425), (1140, 1410), (1105, 1335), (1145, 1215),
        (1155, 1145), (1115, 1085), (1150, 995), (1185, 915), (1140, 825),
        (1005, 785), (925, 725), (835, 655), (725, 565), (655, 435),
        (625, 305), (650, 185),
    ]
]

# Explicit Map Coverage Boundary of the Cocoa-Growing Region in Figure 2
# (Thick black outer cocoa-region border from top y~40 to bottom y~2490, left x~210 to Atlantic coast)
MAP_FRAME_POLY_PX = [
    (210, 45), (1045, 40), (1065, 135), (1105, 215), (1150, 145), (1185, 155),
    (1205, 200), (1330, 235), (1450, 185), (1585, 110), (1660, 75), (1735, 105),
    (1835, 85), (1895, 145), (1905, 215), (1955, 235), (2045, 230), (2055, 320),
    (1995, 520), (1960, 720), (1895, 960), (1875, 1275), (1905, 1495), (1925, 1785),
    (1920, 1985), (1950, 2165), (1955, 2265), (2005, 2315), (2015, 2385),
    (1945, 2365), (1760, 2365), (1655, 2405), (1525, 2405), (1490, 2495),
    (1400, 2460), (1285, 2465), (1255, 2415), (1265, 2365), (1065, 2375),
    (975, 2425), (915, 2430), (890, 2345), (925, 2245), (905, 2180),
    (935, 2125), (965, 2045), (1020, 1935), (960, 1720), (910, 1555),
    (915, 1485), (1010, 1445), (1015, 1370), (965, 1295), (1035, 1235),
    (1095, 1150), (1090, 1045), (1120, 915), (1085, 845), (1000, 790),
    (865, 685), (795, 705), (745, 650), (655, 635), (625, 545), (565, 480),
    (545, 390), (455, 325), (415, 395), (375, 395), (315, 345), (225, 305),
    (220, 225), (295, 210), (215, 95),
]

# Render Visual Contour Verification Overlay locally ONLY if private reference JPG is present
# (gracefully skipped in offline foundation-pack reproductions without third-party copyrighted image!)
img_path = ROOT / "scratch" / "external_sources" / "Pereira1996_figure_002.jpg"
if img_path.exists():
    from PIL import Image, ImageDraw
    MAP_WORK.mkdir(parents=True, exist_ok=True)
    base_img = Image.open(img_path).convert("RGBA")
    overlay = Image.new("RGBA", base_img.size, (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    odraw.polygon(MAP_FRAME_POLY_PX, fill=(180, 220, 255, 35), outline=(0, 100, 220, 220))
    for poly in Z4_POLYS_PX:
        odraw.polygon(poly, fill=(255, 220, 60, 55), outline=(180, 130, 0, 230))
    for poly in Z3_POLYS_PX:
        odraw.polygon(poly, fill=(255, 140, 0, 70), outline=(210, 80, 0, 240))
    for poly in Z2_POLYS_PX:
        odraw.polygon(poly, fill=(200, 40, 180, 85), outline=(160, 0, 140, 240))
    for poly in Z1_POLYS_PX:
        odraw.polygon(poly, fill=(230, 30, 30, 85), outline=(190, 0, 0, 250))
    for poly in Z0_POLYS_PX:
        odraw.polygon(poly, fill=(0, 220, 80, 145), outline=(0, 130, 30, 255))
    comp = Image.alpha_composite(base_img, overlay).convert("RGB")
    comp.resize((1044, 1388), Image.Resampling.LANCZOS).save(MAP_WORK / "verify_contours_on_pereira.png")
    print("[2] Saved contour verification overlay -> scratch/map_work/verify_contours_on_pereira.png")
else:
    print("[2] Offline mode (Pereira1996_figure_002.jpg absent): skipping local overlay PNG; running full numeric warp & AMC audit.")

# ---------------------------------------------------------------------------
# 3. Dissolve Official IBGE Bahia Municipal Polygons to 1974-2000 Closed AMCs
#    and Compute Exact Area-Overlap Zone Shares + Geodesic Distances + Jitter Stability
# ---------------------------------------------------------------------------
cw = pd.read_csv(V2_DIR / "brazil_amc_crosswalk_closed_495.csv")
cw_ba = cw[cw["uf_code"] == 29].copy()
muni_to_amc2000 = dict(zip(cw_ba["unit_code"].astype(int), cw_ba["amc_code_1974_2000"].astype(int)))
amc2000_names = dict(zip(cw_ba["amc_code_1974_2000"].astype(int), cw_ba["amc_name_1974_2000"]))
amc2000_clusters = dict(zip(cw_ba["amc_code_1974_2000"].astype(int), cw_ba["spatial_cluster_1974_2000"]))

# Identify the 89 pre-1989 established Bahia closed AMCs STRICTLY from year <= 1988!
amc_panel = pd.read_csv(V2_DIR / "brazil_ibge_amc_closed_1974_2000.csv.gz")
pre89_ba = amc_panel[(amc_panel["uf_name"] == "Bahia") & (amc_panel["year"] <= 1988) & (amc_panel["cacao_prod_obs_sum"] > 0)]
est_cnt = pre89_ba.groupby("amc_code")["year"].nunique()
est_ba_amcs = sorted(int(c) for c in est_cnt[est_cnt >= 5].index)
assert len(est_ba_amcs) == 89, f"Expected 89 established BA AMCs, got {len(est_ba_amcs)}"

# Note: 2022 IBGE mesh includes 2001 Bahia splits (Luis Eduardo Magalhaes -> Barreiras, Barrocas -> Serrinha);
# neither is among the 89 established Bahia AMCs, and we explicitly merge ALL 2025 constituents into their
# 1974-2000 parent root (via cw_ba['amc_code_1974_2025']) so 2001+ children restore exact 1974-2000 territory!
muni_to_amc_geom = dict(zip(cw_ba["unit_code"].astype(int), cw_ba["amc_code_1974_2025"].astype(int)))

gj = json.loads(gzip.decompress((MALHA_DIR / "ba_417_municipios_ibge_v3.geojson.gz").read_bytes()))
amc_rings_km = {ac: [] for ac in est_ba_amcs}
for feat in gj["features"]:
    code = int(feat["properties"]["codarea"])
    ac = muni_to_amc_geom.get(code)
    if ac not in amc_rings_km:
        continue
    geom = feat["geometry"]
    polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
    for poly in polys:
        ext = np.asarray(poly[0], dtype=float)
        xk, yk = latlon_to_xy_km(ext[:, 1], ext[:, 0])
        amc_rings_km[ac].append(np.column_stack([xk, yk]))

# Precompute Matplotlib Path objects for contours in km space (under BOTH primary warp & alternate warp!)
def build_zone_paths_km(use_tps_flag):
    def conv(plist):
        return [MplPath(map_px_to_km(np.asarray(p, dtype=float), use_tps_flag=use_tps_flag)) for p in plist]
    return {
        "Z0": conv(Z0_POLYS_PX),
        "Z1": conv(Z1_POLYS_PX),
        "Z2": conv(Z2_POLYS_PX),
        "Z3": conv(Z3_POLYS_PX),
        "Z4": conv(Z4_POLYS_PX),
        "FRAME": conv([MAP_FRAME_POLY_PX]),
    }

paths_primary = build_zone_paths_km(use_tps)
paths_alt = build_zone_paths_km(not use_tps)


def classify_points_km(pts_km, zpaths):
    # Returns integer codes: 0=Z0, 1=Z1, 2=Z2, 3=Z3, 4=Z4, 5=Z5_inside_unshaded, 6=outside_map_frame
    n = len(pts_km)
    cls = np.full(n, 6, dtype=int)
    in_frame = np.zeros(n, dtype=bool)
    for p in zpaths["FRAME"]:
        in_frame |= p.contains_points(pts_km)
    cls[in_frame] = 5
    for code, key in [(4, "Z4"), (3, "Z3"), (2, "Z2"), (1, "Z1"), (0, "Z0")]:
        m = np.zeros(n, dtype=bool)
        for p in zpaths[key]:
            m |= p.contains_points(pts_km)
        cls[m] = code
    return cls


# Focus coordinates (official IBGE municipal seats of Urucuca 2932705 & Camacan 2905602)
uru_xy = np.array(latlon_to_xy_km(float(ba_seats.loc[2932705, "latitude"]), float(ba_seats.loc[2932705, "longitude"])))
cam_xy = np.array(latlon_to_xy_km(float(ba_seats.loc[2905602, "latitude"]), float(ba_seats.loc[2905602, "longitude"])))
obs_seat_sep_km = float(np.linalg.norm(uru_xy - cam_xy))

ZONE_LABELS = {0: "Z0_1989_foci", 1: "Z1_Apr1990", 2: "Z2_Nov1990", 3: "Z3_Apr1991", 4: "Z4_Apr1992", 5: "Z5_inside_unshaded", 6: "outside_map_frame"}
ZONE_MONTHS = {0: 0.0, 1: 11.0, 2: 18.0, 3: 23.0, 4: 35.0}

# Write/verify spatial source provenance manifest (retrieval URLs, versions, access date, hashes)
def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(65536), b""):
            h.update(ch)
    return h.hexdigest()

gj_path = MALHA_DIR / "ba_417_municipios_ibge_v3.geojson.gz"
seats_path = MALHA_DIR / "ibge_municipios_seats_latlon.csv"
malha_manifest = {
    "ba_417_municipios_ibge_v3.geojson.gz": {
        "source_name": "IBGE Malhas Territoriais API v3 (Bahia UF=29, intrarregiao=municipio, qualidade=intermediaria)",
        "retrieval_url": "https://servicodados.ibge.gov.br/api/v3/malhas/estados/29?formato=application/vnd.geo+json&qualidade=intermediaria&intrarregiao=municipio",
        "access_date": "2026-11-29",
        "bytes": int(gj_path.stat().st_size),
        "sha256": _sha256_file(gj_path),
    },
    "ibge_municipios_seats_latlon.csv": {
        "source_name": "Brazilian Municipal Seat Coordinates (IBGE 7-digit codigo_ibge derived table, kelvins/municipios-brasileiros)",
        "retrieval_url": "https://raw.githubusercontent.com/kelvins/municipios-brasileiros/main/csv/municipios.csv",
        "access_date": "2026-11-29",
        "bytes": int(seats_path.stat().st_size),
        "sha256": _sha256_file(seats_path),
    },
    "coordinate_approximation": {
        "type": "local_tangent_plane_euclidean_km",
        "origin_lat": LAT0,
        "origin_lon": LON0,
        "km_per_deg_lat": KM_PER_DEG_LAT,
        "km_per_deg_lon": round(KM_PER_DEG_LON, 6),
        "note": "Distances are Euclidean in this local tangent-plane approximation (not ellipsoidal geodesics).",
    },
}
(MALHA_DIR / "ibge_malhas_source_manifest.json").write_text(json.dumps(malha_manifest, indent=2), encoding="utf-8")

# Sample each AMC polygon on a regular 2.0 km x 2.0 km point grid (point-grid integration!)
rng_jit = np.random.default_rng(20261129)
N_JITTER = 200
jit_shifts = rng_jit.normal(0.0, primary_loo_rmse / math.sqrt(2.0), size=(N_JITTER, 2))  # rigid translation radial RMS = primary_loo_rmse

exp_rows = []
shift_draw_rows = []
for ac in est_ba_amcs:
    rings = amc_rings_km[ac]
    all_pts = np.vstack(rings)
    xmin, ymin = all_pts.min(axis=0)
    xmax, ymax = all_pts.max(axis=0)
    gx = np.arange(xmin + 1.0, xmax, 2.0)
    gy = np.arange(ymin + 1.0, ymax, 2.0)
    if len(gx) == 0:
        gx = np.array([0.5 * (xmin + xmax)])
    if len(gy) == 0:
        gy = np.array([0.5 * (ymin + ymax)])
    XX, YY = np.meshgrid(gx, gy)
    cand = np.column_stack([XX.ravel(), YY.ravel()])
    inside = np.zeros(len(cand), dtype=bool)
    for rg in rings:
        inside |= MplPath(rg).contains_points(cand)
    pts_in = cand[inside]
    if len(pts_in) == 0:
        pts_in = np.array([[0.5 * (xmin + xmax), 0.5 * (ymin + ymax)]])

    cent_xy = pts_in.mean(axis=0)
    area_km2 = float(len(pts_in) * 4.0)  # 2 km x 2 km cells = 4 km^2 each
    seat_r = ba_seats.loc[ac]
    seat_xy = np.array(latlon_to_xy_km(float(seat_r["latitude"]), float(seat_r["longitude"])))

    # Local tangent-plane Euclidean distances (km) from AMC grid centroid (and root municipal seat) to official focus seats
    d_uru = float(np.linalg.norm(cent_xy - uru_xy))
    d_cam = float(np.linalg.norm(cent_xy - cam_xy))
    d_min = min(d_uru, d_cam)
    d_uru_seat = float(np.linalg.norm(seat_xy - uru_xy))
    d_cam_seat = float(np.linalg.norm(seat_xy - cam_xy))

    # Primary warp (Affine 2D) 2x2 km point-grid area shares under effective mask = FRAME U contours
    cls_p = classify_points_km(pts_in, paths_primary)
    shares = {k: float(np.mean(cls_p == k)) for k in range(7)}
    in_map_share = 1.0 - shares[6]
    early_z03_primary = float(shares[0] + shares[1] + shares[2] + shares[3])

    # Classify coverage status explicitly (NEVER force outside-frame AMCs into Z5!)
    if in_map_share < 0.50:
        if cent_xy[1] > 115.0:
            maj_zone = "outside_map_frame_north"
        elif cent_xy[1] < -115.0:
            maj_zone = "outside_map_frame_south"
        else:
            maj_zone = "outside_map_frame_west"
        maj_code = 6
        earliest_10 = maj_zone
    else:
        in_shares = [shares[k] for k in range(6)]
        maj_code = int(np.argmax(in_shares))
        maj_zone = ZONE_LABELS[maj_code]
        e_cands = [k for k in range(6) if (shares[k] / max(in_map_share, 1e-9)) >= 0.10]
        earliest_10 = ZONE_LABELS[min(e_cands)] if e_cands else maj_zone

    max_in_share = max(shares[k] for k in range(6)) / max(in_map_share, 1e-9) if in_map_share >= 0.50 else shares[6]
    straddles = bool(in_map_share >= 0.50 and max_in_share < 0.75)

    # Alternate warp check (Affine vs TPS agreement — BOTH discrete majority zone AND continuous early_share_Z0_Z3!)
    cls_alt = classify_points_km(pts_in, paths_alt)
    shares_alt = {k: float(np.mean(cls_alt == k)) for k in range(7)}
    early_z03_alt = float(shares_alt[0] + shares_alt[1] + shares_alt[2] + shares_alt[3])
    alt_code = 6 if (1.0 - shares_alt[6]) < 0.50 else int(np.argmax([shares_alt[k] for k in range(6)]))
    warp_agrees = (alt_code == maj_code)

    # Municipal seat point-in-polygon zone
    seat_code = int(classify_points_km(seat_xy[None, :], paths_primary)[0])
    seat_zone = ZONE_LABELS[seat_code]

    # Shared rigid-translation stress draws (200 draws, radial RMS = primary_loo_rmse; NOT a calibrated CI!)
    same_cnt = 0
    in_map_cnt = 0
    early_draws = np.zeros(N_JITTER, dtype=float)
    for d_idx, sh in enumerate(jit_shifts):
        cj = classify_points_km(pts_in + sh[None, :], paths_primary)
        out_sh = float(np.mean(cj == 6))
        early_draws[d_idx] = float(np.mean(cj <= 3))
        if (1.0 - out_sh) < 0.50:
            jc = 6
        else:
            in_map_cnt += 1
            jc = int(np.argmax([float(np.mean(cj == k)) for k in range(6)]))
        if jc == maj_code:
            same_cnt += 1
    jit_stab = same_cnt / N_JITTER
    in_map_shift_prob = in_map_cnt / N_JITTER

    row_draws = {"amc_code": ac}
    for d_idx in range(N_JITTER):
        row_draws[f"draw_{d_idx:03d}"] = round(float(early_draws[d_idx]), 5)
    shift_draw_rows.append(row_draws)

    exp_rows.append({
        "amc_code": ac,
        "amc_name": amc2000_names[ac],
        "spatial_cluster_id": amc2000_clusters[ac],
        "centroid_x_km": round(float(cent_xy[0]), 3),
        "centroid_y_km": round(float(cent_xy[1]), 3),
        "seat_x_km": round(float(seat_xy[0]), 3),
        "seat_y_km": round(float(seat_xy[1]), 3),
        "seat_lat": float(seat_r["latitude"]),
        "seat_lon": float(seat_r["longitude"]),
        "area_km2_grid": area_km2,
        "dist_urucuca_km": round(d_uru, 2),
        "dist_camacan_km": round(d_cam, 2),
        "dist_min_foci_km": round(d_min, 2),
        "dist_urucuca_seat_km": round(d_uru_seat, 2),
        "dist_min_foci_seat_km": round(min(d_uru_seat, d_cam_seat), 2),
        "in_map_coverage_share": round(in_map_share, 4),
        "share_Z0": round(shares[0], 4),
        "share_Z1": round(shares[1], 4),
        "share_Z2": round(shares[2], 4),
        "share_Z3": round(shares[3], 4),
        "share_Z4": round(shares[4], 4),
        "share_Z5_unshaded": round(shares[5], 4),
        "share_outside_map": round(shares[6], 4),
        "early_share_Z0_Z3": round(early_z03_primary, 4),
        "early_share_Z0_Z3_tps": round(early_z03_alt, 4),
        "early_share_Z0_Z3_shift_sd": round(float(np.std(early_draws, ddof=1)), 4),
        "early_share_Z0_Z3_shift_p025": round(float(np.percentile(early_draws, 2.5)), 4),
        "early_share_Z0_Z3_shift_p975": round(float(np.percentile(early_draws, 97.5)), 4),
        "in_map_shift_prob": round(in_map_shift_prob, 4),
        "primary_zone_majority": maj_zone,
        "primary_zone_code": maj_code,
        "earliest_touched_10pct_zone": earliest_10,
        "seat_point_zone": seat_zone,
        "straddles_contour": straddles,
        "warp_affine_vs_tps_agrees": warp_agrees,
        "jitter_stability_prob": round(jit_stab, 4),
    })

df_exp = pd.DataFrame(exp_rows).sort_values(["primary_zone_code", "dist_min_foci_km"]).reset_index(drop=True)
df_exp.to_csv(V2_DIR / "bahia_pereira1996_amc_exposure.csv", index=False)

df_draws = pd.DataFrame(shift_draw_rows).sort_values("amc_code").reset_index(drop=True)
df_draws.to_csv(V2_DIR / "bahia_pereira1996_continuous_shift_draws.csv.gz", index=False, compression="gzip")

# Build and verify consistent SEAT-BASED spatial-placebo candidate pair table (80-140 km seat separation)
# Outcome units = AMC grid centroids; Observed & ALL candidate foci = official municipal seats!
df_exp_by_code = df_exp.set_index("amc_code").loc[est_ba_amcs]
cent_mat = df_exp_by_code[["centroid_x_km", "centroid_y_km"]].values
seat_mat = df_exp_by_code[["seat_x_km", "seat_y_km"]].values
seat_pair_rows = []
for i in range(len(est_ba_amcs)):
    for j in range(i + 1, len(est_ba_amcs)):
        sd_km = float(np.linalg.norm(seat_mat[i] - seat_mat[j]))
        if 80.0 <= sd_km <= 140.0:
            ca, cb = est_ba_amcs[i], est_ba_amcs[j]
            is_obs = ({ca, cb} == {2932705, 2905602})
            seat_pair_rows.append({
                "pair_id": len(seat_pair_rows) + 1,
                "amc_a": ca,
                "name_a": amc2000_names[ca],
                "amc_b": cb,
                "name_b": amc2000_names[cb],
                "seat_dist_km": round(sd_km, 3),
                "is_observed_foci_pair": is_obs,
            })
df_pairs = pd.DataFrame(seat_pair_rows)
assert len(df_pairs) == 986, f"Expected 986 seat pairs in [80, 140] km, got {len(df_pairs)}"
assert int(df_pairs["is_observed_foci_pair"].sum()) == 1, "Observed (Urucuca, Camacan) seat pair missing!"
# Verify candidate-exposure function at observed pair reproduces stored dist_min_foci_km identically (within rounding)
idx_uru = est_ba_amcs.index(2932705)
idx_cam = est_ba_amcs.index(2905602)
cand_obs_dist = np.minimum(
    np.linalg.norm(cent_mat - seat_mat[idx_uru][None, :], axis=1),
    np.linalg.norm(cent_mat - seat_mat[idx_cam][None, :], axis=1),
)
max_seat_cand_diff = float(np.max(np.abs(cand_obs_dist - df_exp_by_code["dist_min_foci_km"].values)))
assert max_seat_cand_diff <= 0.015, f"Observed vs candidate seat-distance mismatch: {max_seat_cand_diff}"
df_pairs.to_csv(V2_DIR / "bahia_placebo_seat_pairs_986.csv", index=False)

in_map = df_exp[df_exp["primary_zone_code"] <= 5]
warp_diff_inmap = np.abs(in_map["early_share_Z0_Z3"].values - in_map["early_share_Z0_Z3_tps"].values)
top_shift_sd = in_map.sort_values("early_share_Z0_Z3_shift_sd", ascending=False)[
    ["amc_name", "early_share_Z0_Z3", "early_share_Z0_Z3_shift_sd", "early_share_Z0_Z3_shift_p025", "early_share_Z0_Z3_shift_p975"]
].head(5).to_dict(orient="records")

summary = {
    "n_gcps": N_GCP,
    "affine_loo_rmse_km": round(aff_rmse, 3),
    "best_tps_reg": best_tps_reg,
    "tps_loo_rmse_km": round(best_tps_rmse, 3),
    "primary_warp": primary_warp_name,
    "primary_loo_rmse_km": round(primary_loo_rmse, 3),
    "area_integration_method": "2km_x_2km_point_grid_integration",
    "distance_metric": "local_tangent_plane_euclidean_km",
    "effective_coverage_mask_definition": "union_of_map_frame_and_mapped_contours",
    "n_established_ba_amcs": int(len(df_exp)),
    "n_inside_map_coverage": int(len(in_map)),
    "n_outside_map_coverage": int(len(df_exp) - len(in_map)),
    "zone_counts_all_89": df_exp["primary_zone_majority"].value_counts().to_dict(),
    "n_straddles_contour_in_map": int(in_map["straddles_contour"].sum()),
    "affine_vs_tps_majority_agreement_all_89": f"{int(df_exp['warp_affine_vs_tps_agrees'].sum())}/{len(df_exp)}",
    "affine_vs_tps_majority_agreement_in_map": f"{int(in_map['warp_affine_vs_tps_agrees'].sum())}/{len(in_map)}",
    "continuous_early_share_in_map_audit": {
        "affine_vs_tps_mean_abs_diff": round(float(np.mean(warp_diff_inmap)), 5),
        "affine_vs_tps_max_abs_diff": round(float(np.max(warp_diff_inmap)), 5),
        "affine_vs_tps_max_diff_amc": str(in_map.iloc[int(np.argmax(warp_diff_inmap))]["amc_name"]),
        "rigid_shift_200draws_mean_sd": round(float(in_map["early_share_Z0_Z3_shift_sd"].mean()), 5),
        "rigid_shift_200draws_max_sd": round(float(in_map["early_share_Z0_Z3_shift_sd"].max()), 5),
        "rigid_shift_200draws_top5_variable_amcs": top_shift_sd,
        "in_map_amcs_with_coverage_prob_lt_1": in_map[in_map["in_map_shift_prob"] < 1.0][["amc_name", "in_map_shift_prob"]].to_dict(orient="records"),
        "interpretation_note": "200 shared rigid-translation draws represent a spatial-shift stress range, NOT a calibrated confidence interval or full tracing/distortion model.",
    },
    "jitter_mean_majority_stability_all_89": round(float(df_exp["jitter_stability_prob"].mean()), 4),
    "jitter_mean_majority_stability_in_map": round(float(in_map["jitter_stability_prob"].mean()), 4),
    "jitter_ge90pct_majority_stable_in_map": f"{int((in_map['jitter_stability_prob'] >= 0.90).sum())}/{len(in_map)}",
    "jitter_lt75pct_majority_uncertain_in_map": list(in_map[in_map["jitter_stability_prob"] < 0.75]["amc_name"]),
    "secondary_placebo_seat_pair_geometry": {
        "outcome_location_type": "AMC_2km_grid_centroid",
        "focus_location_type": "official_municipal_seat_for_observed_and_all_candidates",
        "observed_foci_seat_separation_km": round(obs_seat_sep_km, 3),
        "eligible_seat_pairs_80_140km": int(len(df_pairs)),
        "observed_pair_included": True,
        "max_abs_exposure_discrepancy_at_observed_pair_km": round(max_seat_cand_diff, 5),
    },
}
(V2_DIR / "pereira1996_georef_audit.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

print("\n=== PEREIRA (1996) FIG. 2 OUTCOME-BLIND EXPOSURE SUMMARY ===")
print(json.dumps(summary, indent=2, ensure_ascii=False))
print("\nIn-map AMCs by primary majority zone:")
for z, grp in in_map.groupby("primary_zone_majority", sort=False):
    names = [f"{r['amc_name']}({r['early_share_Z0_Z3']:.2f}±{r['early_share_Z0_Z3_shift_sd']:.2f})" for _, r in grp.iterrows()]
    print(f"  {z:22s} (n={len(grp):2d}): {', '.join(names)}")
