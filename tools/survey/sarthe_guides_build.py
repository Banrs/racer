"""Builds tools/survey/anchors/sarthe_guides.json from points read/snapped on 3-5 cm crops (sarthe_snap.py).

    python sarthe_guides_build.py            -> anchors/sarthe_guides.json (next to this script)

The junction-mouth bridges and the flight exclusions were first placed at centre stations of run 2 (edge points of
planform_run2.npz, a frozen copy that no longer exists); those L93 points are frozen below (MOUTHS, CH), so the
builder needs no planform file. For a new item at a station s of the current planform, use ept() / cpt()
(they read SURVEY_DATA/sarthe/planform.npz)."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / 'anchors' / 'sarthe_guides.json'

def hermite(a0, a1, b0, b1, step=4.0):
    """Smooth curve from a1 (heading a0->a1) to b0 (heading b0->b1); returns interior points (excl. ends)."""
    a0, a1, b0, b1 = map(np.array, (a0, a1, b0, b1))
    L = np.linalg.norm(b0 - a1)
    ta = (a1 - a0) / np.linalg.norm(a1 - a0) * L; tb = (b1 - b0) / np.linalg.norm(b1 - b0) * L
    t = np.linspace(0, 1, max(3, int(L / step) + 1))[1:-1]
    h00 = 2*t**3 - 3*t**2 + 1; h10 = t**3 - 2*t**2 + t; h01 = -2*t**3 + 3*t**2; h11 = t**3 - t**2
    P = h00[:, None]*a1 + h10[:, None]*ta + h01[:, None]*b0 + h11[:, None]*tb
    return [[round(float(x), 2), round(float(y), 2)] for x, y in P]

def r2(p): return [round(p[0], 2), round(p[1], 2)]

G = {"crs": "EPSG:2154",
     "note": ("Sarthe guides, read on 3-5 cm co-registered crops (sarthe_zoneview.py shift guides, sarthe_review.py --guides) "
              "and snapped to the paint with sarthe_snap.py in the 2025, 2022 and 2019 flights. 'snap' runs are starting "
              "positions (<0.3 m): the fine stage snaps them to the paint. A 'taper' is held as drawn. 'bridges' carry no "
              "measurement (junction mouths: the spline spans them). 'nostep': stations whose edge is a dashed paint line "
              "(asphalt steps are not used). 'changes': a flight left out where the paint moved."),
     "guides": [], "bridges": [], "nostep": [], "changes": [], "anchors": []}

# ---- A: Tertre Rouge exit onto the D338. L: island edge -> across the mouth of the public road from Le Mans -> NE rive line
a_island = [[492833.80, 6765932.04], [492840.94, 6765925.04], [492847.96, 6765917.94]]
ne = [[492884.95, 6765881.89], [492889.89, 6765873.28], [492894.99, 6765864.53], [492899.80, 6765855.80],
      [492904.80, 6765847.22], [492909.78, 6765838.66], [492914.96, 6765829.92], [492919.81, 6765821.37],
      [492924.95, 6765812.88], [492930.29, 6765804.30], [492935.41, 6765795.60], [492940.28, 6765786.93],
      [492945.36, 6765778.42], [492950.50, 6765769.82], [492955.65, 6765761.28], [492960.68, 6765752.65],
      [492965.57, 6765743.92], [492970.15, 6765735.33], [492975.41, 6765726.95], [492980.70, 6765718.40],
      [492986.05, 6765709.83], [492991.25, 6765701.27], [492996.32, 6765692.64], [493001.48, 6765684.09],
      [493006.72, 6765675.58]]
# the continuous NE line at 2180-2222 is the flare of the public junction; it ends 2 m outside the dashed rive line,
# which starts at s~2228: the race edge is bridged from the island tip straight onto the dashed rive line
A = a_island + hermite(a_island[-2], a_island[-1], ne[6], ne[7], step=5.0) + ne[6:]
G['guides'].append({"side": "L", "name": "A: Tertre Rouge exit: island edge, mouth of the public D338 from Le Mans, NE rive line of the D338",
                    "runs": [{"mode": "snap", "pts": A}]})
G['bridges'].append({"side": "L", "name": "A: mouth of the public D338 (closed in race configuration)",
                     "from": [492849.5, 6765916.3], "to": [492913.5, 6765832.0]})

# ---- A-R: SW: the circuit exit's continuous edge line, tapering into the D338's SW dashed rive line by s~2300
cont = [[492878.87, 6765865.95], [492884.78, 6765857.90], [492890.49, 6765849.70], [492895.96, 6765841.32],
        [492901.43, 6765832.93], [492906.57, 6765824.56], [492911.85, 6765816.08], [492917.09, 6765807.57]]
dashed = [[492937.93, 6765773.45], [492943.03, 6765764.86], [492948.19, 6765756.30], [492953.3, 6765747.7]]
G['guides'].append({"side": "R", "name": "A-R: Tertre Rouge exit: continuous SW edge line, taper into the D338 SW dashed rive line",
                    "runs": [{"mode": "snap", "pts": cont},
                             {"mode": "taper", "note": "continuous line converges onto the dashed rive line (2 lines < 1 m apart: not measurable)",
                              "from": cont[-1], "to": dashed[0]},
                             {"mode": "snap", "pts": dashed}]})

# ---- B: Corvette -> Maison Blanche, R: the white line (not the far edge of the asphalt run-off), dashed 12550-12610, line A into the kerb
B = [[491737.49, 6763559.71], [491745.19, 6763566.62], [491752.04, 6763573.99], [491758.65, 6763582.55], [491764.02, 6763590.90],
     [491768.52, 6763599.86], [491772.33, 6763609.57], [491775.13, 6763618.92], [491777.08, 6763628.57], [491778.08, 6763638.73],
     [491778.29, 6763648.20], [491777.70, 6763658.57], [491776.80, 6763668.87], [491775.78, 6763678.90], [491774.66, 6763688.78],
     [491773.48, 6763698.72], [491772.40, 6763707.69], [491771.24, 6763718.61], [491770.17, 6763728.55], [491769.08, 6763738.46],
     [491767.79, 6763748.34], [491766.71, 6763758.31], [491765.68, 6763767.25], [491764.53, 6763777.16], [491763.39, 6763787.10],
     [491762.24, 6763797.01], [491761.12, 6763806.91], [491759.97, 6763816.81], [491758.96, 6763827.48], [491758.41, 6763837.12]]
G['guides'].append({"side": "R", "name": "B: Corvette-Maison Blanche R: white line (asphalt run-off outside), dashed line, inner line into the kerb",
                    "runs": [{"mode": "snap", "pts": B}]})

# ---- C: Maison Blanche -> Ford, L: the white line (not the outer line of the light run-off strip); across the mouth of the loop road
C = [[491764.42, 6763960.35], [491763.70, 6763970.29], [491762.55, 6763978.55], [491761.19, 6763986.07], [491759.48, 6763994.53],
     [491757.59, 6764003.40], [491755.40, 6764013.28], [491753.15, 6764023.00], [491750.91, 6764032.77], [491748.58, 6764042.44],
     [491746.30, 6764052.20], [491744.00, 6764061.94], [491741.74, 6764071.67], [491739.48, 6764081.34], [491737.11, 6764091.13],
     [491734.87, 6764100.82], [491732.56, 6764110.57], [491730.26, 6764120.31], [491727.94, 6764129.99], [491725.68, 6764139.77],
     [491723.38, 6764149.44], [491721.07, 6764159.24], [491718.79, 6764169.01], [491716.52, 6764178.58], [491714.20, 6764188.30],
     [491711.90, 6764198.13], [491709.67, 6764207.79], [491707.35, 6764217.57], [491705.06, 6764227.32], [491702.80, 6764236.91],
     [491700.46, 6764246.62], [491698.24, 6764256.35], [491695.92, 6764266.07], [491693.64, 6764275.79], [491691.42, 6764285.52],
     [491689.12, 6764295.24], [491686.84, 6764304.83], [491684.51, 6764314.65], [491682.27, 6764324.40], [491680.23, 6764333.16],
     [491679.51, 6764336.08], [491677.60, 6764344.24], [491675.70, 6764352.39], [491673.79, 6764360.55], [491671.88, 6764368.70],
     [491670.88, 6764373.00], [491669.83, 6764377.53], [491667.53, 6764387.25]]
G['guides'].append({"side": "L", "name": "C: Maison Blanche-Ford L: white line (light run-off strip outside); straight across the loop-road mouth",
                    "runs": [{"mode": "snap", "pts": C}]})
G['bridges'].append({"side": "L", "name": "C: mouth of the loop road (kerb curves away to the left)",
                     "from": [491679.2, 6764337.5], "to": [491672.1, 6764367.5]})

# ---- D: pit entry, R: white edge line, dashed separation line, solid line, yellow wedge + kerb inner edge, chicane's right line
D = [[491717.49, 6764214.63], [491715.18, 6764224.36], [491712.94, 6764234.10], [491711.82, 6764239.00], [491710.74, 6764244.01],
     [491709.55, 6764249.00], [491708.34, 6764253.99], [491707.18, 6764258.85], [491706.53, 6764261.78], [491705.12, 6764267.62],
     [491703.71, 6764273.45], [491702.32, 6764279.28], [491700.91, 6764285.12], [491699.52, 6764290.95], [491698.11, 6764296.79],
     [491696.74, 6764302.63], [491695.34, 6764308.46], [491693.97, 6764314.30], [491692.62, 6764320.14], [491692.04, 6764323.01],
     [491691.30, 6764326.00], [491690.60, 6764329.00], [491689.90, 6764332.00], [491688.99, 6764334.95], [491688.11, 6764338.43],
     [491687.29, 6764341.92], [491686.66, 6764344.97], [491685.94, 6764349.01], [491684.67, 6764352.96], [491683.68, 6764356.99],
     [491682.70, 6764361.03], [491681.76, 6764365.04], [491680.58, 6764370.02], [491679.47, 6764375.04], [491678.25, 6764380.07],
     [491677.04, 6764385.12], [491675.90, 6764390.18], [491674.66, 6764395.15], [491673.29, 6764400.09], [491672.03, 6764404.21],
     [491671.14, 6764406.26], [491669.92, 6764408.79], [491668.47, 6764411.28], [491666.75, 6764413.80], [491664.93, 6764416.14],
     [491663.37, 6764417.82]]
G['guides'].append({"side": "R", "name": "D: pit entry R: edge line, dashed separation line, solid line, yellow wedge and kerb inner edge, Ford chicane right line",
                    "runs": [{"mode": "snap", "pts": D}]})
G['nostep'].append({"side": "R", "name": "D: dashed pit-entry separation line (gaps show the pit lane's far edge)",
                    "from": [491707.5, 6764257.5], "to": [491692.0, 6764323.5]})

# ---- public-road sections (rive lines, dashed in places; stiff fit): centre points of the first run at the stations
ROADS = [("D338 Hunaudieres: Tertre Rouge merge taper end to the Daytona chicane approach (s 2245-3995)", [492912.02, 6765822.23], [493474.47, 6764175.69]),
         ("D338: Daytona chicane exit to the Michelin chicane approach (s 4300-5965)", [493549.33, 6763913.64], [494004.96, 6762313.56]),
         ("D338: Michelin chicane exit to the Mulsanne approach, incl. the Mulsanne kink (s 6280-7690)", [494082.01, 6762044.32], [494131.73, 6760646.51]),
         ("D140: Mulsanne exit to the Indianapolis approach (s 7830-9590)", [494026.18, 6760621.64], [492488.43, 6761428.93]),
         ("D139: Arnage exit to the Porsche curves approach (s 10215-11420)", [492059.46, 6761611.72], [491652.90, 6762732.90])]
G['road'] = [{"side": "LR", "name": nm, "from": a, "to": b} for nm, a, b in ROADS]

# ---- helpers: L93 edge / centre points of the current planform (SURVEY_DATA/sarthe/planform.npz) at centre stations
_F = {}
def _plan():
    if not _F:
        sys.path.insert(0, str(HERE))
        from sarthe_sources import frame, SDATA
        _F['fr'] = frame(); _F['f'] = np.load(SDATA / 'planform.npz')
    return _F['fr'], _F['f']
def ept(tag, s):
    fr, f = _plan(); c = f['centre'][s]; E = f['E' + tag]; i = int(np.argmin(np.hypot(*(E - c).T)))
    e, n = fr.native(2154, *E[i]); return [round(float(e), 2), round(float(n), 2)]
def cpt(s):
    fr, f = _plan(); e, n = fr.native(2154, *f['centre'][s]); return [round(float(e), 2), round(float(n), 2)]

# ---- junction mouths on the public roads: no measurement, and the starting edge's offset is interpolated across
# ('fill'), so the spline cannot follow the side road's paint or the coarse edge's bulge into the mouth
# (side, run-2 centre stations a-b, name, L93 edge points at a and b: ept() of run 2, frozen)
MOUTHS = [("L", 3835, 3888, "D338 crossing road", [493434.7, 6764330.19], [493449.93, 6764279.63]),
          ("R", 3838, 3892, "D338 crossing road", [493427.69, 6764325.02], [493442.47, 6764273.12]),
          ("L", 4026, 4070, "D338 side road before the Daytona chicane", [493487.01, 6764146.83], [493480.16, 6764100.8]),
          ("L", 4216, 4270, "Daytona chicane exit: side road (a trailer is parked on the edge in 2025)",
           [493517.45, 6763991.43], [493545.25, 6763942.74]),
          ("L", 4333, 4418, "merge after the Daytona chicane", [493562.51, 6763882.2], [493586.03, 6763800.74]),
          ("R", 4333, 4408, "merge after the Daytona chicane", [493554.66, 6763880.08], [493575.17, 6763807.99]),
          ("L", 4746, 4818, "D338 side road", [493675.6, 6763485.47], [493695.88, 6763416.56]),
          ("R", 4750, 4815, "D338 side road", [493668.9, 6763479.33], [493686.94, 6763416.94]),
          ("L", 6438, 6512, "D338 side road", [494129.23, 6761892.64], [494140.38, 6761819.57]),
          ("L", 9968, 10020, "D140 crossing before Arnage", [492259.2, 6761616.81], [492210.2, 6761599.83]),
          ("R", 9970, 10018, "D140 crossing before Arnage", [492254.49, 6761623.36], [492209.21, 6761607.57])]
for side, a, b, nm, pa, pb in MOUTHS:
    G['bridges'].append({"side": side, "name": f"{nm} (s {a}-{b})", "fill": True, "from": pa, "to": pb})

# ---- Mulsanne exit, L (outer): the corner's outer line, then a smooth curve across the mouth of the road south (the
# fine run followed a lane line of the junction 1.5-3 m inside) onto the D140's south rive line at s 7800
mu_a = [[494124.13, 6760608.79], [494120.22, 6760602.73], [494115.66, 6760598.69]]
mu_b = [[494053.18, 6760608.91], [494038.94, 6760613.58], [494024.9, 6760618.2]]
tip = [494100.0, 6760594.7]      # tip of the kerbed island south of the junction: the curve passes over it, not through
MU = mu_a + hermite(mu_a[-2], mu_a[-1], tip, [494095.0, 6760595.4], step=4.0) + [tip] +      hermite([494105.0, 6760594.2], tip, mu_b[0], mu_b[1], step=5.0) + mu_b
G['guides'].append({"side": "L", "name": "Mulsanne exit L: outer corner line, across the junction mouth to the D140 south rive line",
                    "runs": [{"mode": "snap", "pts": MU}]})
G['bridges'].append({"side": "L", "name": "Mulsanne exit: mouth of the road south (closed in race configuration)",
                     "from": [494114.0, 6760597.6], "to": [494055.0, 6760608.3]})

# ---- flights left out where the paint differs from the later flights
# (flight, sides, run-2 centre stations a-b, name, {side: (L93 edge point at a, at b)}: ept() of run 2, frozen)
CH = [("2019", "L", 2045, 2140, "Tertre Rouge exit: 2019 left line 0.3-0.4 m outside the 2022/2025 line (repainted)",
       {"L": ([492783.26, 6765973.45], [492855.32, 6765910.32])}),
      ("2019", "LR", 7100, 7600, "D338 before Mulsanne: 2019 lines 0.5 m off (resurfaced and repainted since)",
       {"L": ([494156.3, 6761231.23], [494162.08, 6760730.9]), "R": ([494148.19, 6761231.06], [494152.44, 6760732.72])}),
      ("2019", "LR", 7830, 9600, "D140: 2019 lines up to 0.2-0.35 m off (2023 works on the D140)",
       {"L": ([494024.63, 6760618.04], [492477.91, 6761433.14]), "R": ([494026.96, 6760625.45], [492482.71, 6761439.25])}),
      ("2022", "L", 11515, 11720, "Porsche curves entry: 2022 reads the 0.5 m light-blue band as a line (its centre, +0.25 m); the edge is the band's inner edge (2025 step)",
       {"L": ([491621.4, 6762824.09], [491731.06, 6762993.13])})]
for fl, side, a, b, nm, pts in CH:
    for t in side:
        G['changes'].append({"flight": fl, "side": t, "name": nm, "from": pts[t][0], "to": pts[t][1]})

# ---- cloud phase-1 review (2026-12-09; stations are centre stations of run cw3). Owner decision: on the D338, D140 and
# D139 the race edge is the painted rive line; paved shoulders outside it are paved run-off.
# Michelin chicane exit, R: the circuit's continuous right line (-4.6 m) ends at s ~6205 and the D338's dashed west
# rive line (-4.3 m) starts at s ~6245; between them the public road's lane line diverging into the (closed) bypass
# crossed the edge, and the fit followed it 1.2 m into the track (a 6.6 m pinch). A junction mouth like the Daytona
# exit merge: no measurement, the starting edge's offset interpolated across.
G['bridges'].append({"side": "R", "name": "Michelin chicane exit: mouth of the D338 bypass (closed in race configuration) (s 6200-6250)",
                     "fill": True, "from": [494064.98, 6762121.45], "to": [494070.2, 6762070.85]})
# Edge smoothness pass (2026-12-10; stations of the cw5 planform). Two edge bows invented where the paint is missing:
# R 5996-6022 (Michelin chicane entry, chicane exit slip mouth): the dashed rive line ends at s ~5995 and the kerb's inner
# line starts at s ~6022; across the mouth the fit sagged 0.6-0.9 m outward (diverging lane lines). L 12290-12334
# (Karting): between the end of the blue strip and the resumed white line (no paint) the fit bowed 0.4 m onto a faint
# diagonal lane line merging from the left. Both: no measurement, the starting edge's offset interpolated across.
G['bridges'].append({"side": "R", "name": "Edge smoothness: Michelin chicane mouth, R sag (s 5996-6022)",
                     "fill": True, "from": [494009.87, 6762281.68], "to": [494024.4, 6762257.4]})
G['bridges'].append({"side": "L", "name": "Edge smoothness: Karting, L bow onto a merging lane line (s 12290-12334)",
                     "fill": True, "from": [491667.49, 6763505.36], "to": [491697.09, 6763539.13]})
# Indianapolis approach, L: still the public D140 (centre line, dashed rive lines). From s ~9676 the left rive line
# curves 1.5 m inward to +3.0 m while a grey shoulder (2.3-2.5 m) and the blue run-off continue outside; the fit had
# taken the blue paint's inner edge. The race edge follows the dashed rive line (points snapped in 2025, 2022 and 2019
# with sarthe_snap.py; each point's flights agree within 0.3 m) to its last dash at s ~9816, then a drawn taper (no
# paint: grey asphalt) onto the inner edge of the Indianapolis apex kerb, which starts at s ~9822.
INDY = [[492431.88, 6761488.52], [492430.13, 6761493.01], [492428.44, 6761497.74], [492424.13, 6761512.78],
        [492422.9, 6761517.63], [492419.01, 6761532.11], [492417.71, 6761536.95], [492413.88, 6761551.43],
        [492412.6, 6761556.26], [492411.26, 6761561.07], [492407.42, 6761575.58], [492406.06, 6761580.39],
        [492404.78, 6761585.19], [492400.31, 6761600.5], [492399.24, 6761604.36], [492397.48, 6761610.1],
        [492395.14, 6761617.69], [492393.23, 6761623.2], [492391.1, 6761628.51]]
INDY_KERB = [[492381.48, 6761640.68], [492378.23, 6761643.01], [492375.62, 6761644.47], [492371.89, 6761645.92]]
G['guides'].append({"side": "L", "name": "Indianapolis approach L: D140 dashed rive line (shoulder and blue run-off outside), taper onto the apex kerb",
                    "runs": [{"mode": "snap", "pts": INDY},
                             {"mode": "taper", "note": "rive line ends 1.2 m inside the apex kerb's inner edge; grey asphalt between (no paint)",
                              "from": INDY[-1], "to": INDY_KERB[0]},
                             {"mode": "snap", "pts": INDY_KERB}]})
G['nostep'].append({"side": "L", "name": "Indianapolis approach: dashed D140 rive line (the gaps show the shoulder and the blue run-off)",
                    "from": INDY[0], "to": INDY[-1]})
# Indianapolis approach, repainted rive lines (stations of run cw4). Line centres vs the cw4 fit, 5 m medians:
#   L 9685-9775: 2025 +0.15..+0.34 m, LiDAR HD intensity (Jan 2024) +0.09..+0.23 m, 2022 and 2019 within +-0.06 m;
#   R 9615-9695: 2025 +0.13..+0.33 m, LiDAR +0.10..+0.31 m where it reads a dash, 2022 and 2019 within +-0.1 m.
# On both sides the centre line and the other edge agree in all flights at the same stations (no image shift), and
# the LiDAR away from these stretches reads within 0.05 m of the fit. The lines were repainted outward between the
# 2022 flight and January 2024: the race edge is the current (2025) paint, so 2022 and 2019 are left out there.
for t, a, b in (("L", [492427.46, 6761501.21], [492402.58, 6761592.83]),
                ("R", [492471.42, 6761449.45], [492432.03, 6761515.44])):
    for fl in ("2022", "2019"):
        G['changes'].append({"flight": fl, "side": t,
                             "name": f"Indianapolis approach {t}: D140 rive line repainted outward after the 2022 flight "
                                     "(2025 and the Jan 2024 LiDAR agree)", "from": a, "to": b})

with open(OUT, 'w', encoding='ascii', newline='\n') as f:
    json.dump(G, f, indent=1)
print('written', OUT, len(G['guides']), 'guides')
