"""Builds anchors/nordschleife_kerbs_inventory.json from the hand readings below (run from tools/survey).

Every kerb was read by eye on 2023 DOP strips (strips_lap.npz flight '2023', brightness-equalised for the tree shadow):
4 px/m sheets of the whole lap, both sides (e -0.5..3 m), to find kerbs, joins and gaps, then 12 px/m tiles of every
kerb end (+-8 m) and of every doubtful stretch. The 2025 LiDAR reflectance does not show red/white kerbs (red and white
paint are both bright in the near infrared, like the grass beyond), so the second source for presence and the current
(2025) state is the onboard catalogue anchors/nurburgring_kerb_evidence.json (Dailymotion onboards 2023-2025, Mapillary
June 2023/2026; contact sheets under SURVEY_DATA/nurburgring/review/kerb_evidence), matched kerb by kerb below (`ev`:
its entry indices), and for every kerb the 2023 photo and the catalogue disagree on, the 2025 Porsche onboard frames
(dm:x9q6aew) were viewed again here.
"""
import json

EV = json.load(open('anchors/nurburgring_kerb_evidence.json', encoding='utf-8'))['kerbs']
SRC = 'DOP 2023 strips by eye (4 px/m sheets, 12 px/m end tiles)'
K = []


def k(id, side, s0, s1, ev, notes='', tin=0, tout=0, bodies=None, profile=None, eye=None):
    d = dict(id=id, side=side, s0=s0, s1=s1)
    if tin:
        d['tin'] = tin
    if tout:
        d['tout'] = tout
    if bodies is None:                       # full-width stretches, at most ~120 m each, 1 m inside the ends/tapers
        a, b = s0 + tin + 1, s1 - tout - 1
        n = max(1, int(round((b - a) / 120)))
        cut = [round(a + (b - a) * i / n, 1) for i in range(n + 1)]
        bodies = [[cut[i], cut[i + 1]] for i in range(n)]
    d['bodies'] = bodies
    if profile:
        d['profile'] = profile
    if eye:
        d['eye'] = eye
        notes = (notes + ', ' if notes else '') + 'by eye e %.2f..%.2f (kerb_build falls back to it)' % tuple(eye)
    d['scheme'] = 'redWhite'
    chk = []
    for i in ev:
        for x in EV[i]['seen_in']:
            tag = x['src'] + ('@%gs' % x['t'] if x.get('t') is not None else '')
            if tag not in chk:
                chk.append(tag)
    d['evidence'] = ev
    d['checked'] = ('onboard' if any(c.startswith('dm:') for c in chk) else 'photo' if chk else 'DOP only')
    d['notes'] = SRC + (', ' + notes if notes else '') + ('; catalogue %s (%s): %s' % (
        ', '.join('#%d %s %s' % (i, EV[i]['seg'], EV[i]['side']) for i in ev),
        ', '.join(sorted(set(EV[i]['confidence'] for i in ev))), ' '.join(chk)) if ev else '; not in the catalogue')
    K.append(d)


# ---- T13 straight .. Hatzenbach
k('T13 straight left', 'L', 100, 165, [0], 'starts on the curve of the GP-link mouth (e ~3 m at s 100, on the line by ~108): '
  'modelled as an 8 m entry taper', tin=8, eye=[0.08, 0.8])
k('Sabine-Schmitz-Kurve inside', 'L', 182.5, 321, [2], 'one kerb, a short S-jog at 242-247 m')
k('Sabine-Schmitz-Kurve exit', 'R', 268.5, 329, [3])
k('Hatzenbogen 1 right', 'R', 391, 450.5, [4])
k('Hatzenbogen 2 right', 'R', 589.5, 663.5, [5], 'right side only in 2023 (catalogue open item: side unresolved in 2025)')
k('Hatzenbach 2 left', 'L', 940, 1003, [6], 'shadow; end +-3 m; the red/white beyond 1020-1100 L is the painted wall '
  '(catalogue no_kerb hatzenbach3 L), not logged')
k('Hatzenbach 3 right', 'R', 992, 1057.5, [7], eye=[0.08, 1.0])
k('Hatzenbach 5 left', 'L', 1167.5, 1215, [8])
k('Hatzenbach 6 right', 'R', 1244.5, 1299, [9])
k('Hatzenbach 6-7 left', 'L', 1302.5, 1371, [10, 11], 'one kerb in 2023 (catalogue lists two)')
k('Hocheichen 1 right', 'R', 1495.5, 1558, [12])
k('Hocheichen 2 left', 'L', 1573, 1682, [13])
k('Hocheichen 2 exit right', 'R', 1672.5, 1707.5, [14], 'red/white in 2023 (catalogue open item: apron or kerb)')
# ---- Flugplatz .. Schwedenkreuz
k('Flugplatz 2 right', 'R', 2326.5, 2382.5, [15])
k('Flugplatz 5 right', 'R', 2444, 2482.5, [16], 'start in shadow')
k('Flugplatz 6 left', 'L', 2605, 2656.5, [17])
k('Flugplatz 9-11 left', 'L', 2776.5, 2904, [18, 19], 'one kerb in 2023')
k('Flugplatz 15 to Schwedenkreuz 4 left', 'L', 3000.5, 3202.5, [20, 21, 22], 'one kerb in 2023')
k('Schwedenkreuz 10 left', 'L', 3549.5, 3747, [23], 'faded paint 3586-3700', eye=[0.08, 0.75])
k('Aremberg right', 'R', 3845.5, 4026, [24], 'one kerb, shadow from 3966; end +-2 m; catalogue: rounded/raised profile '
  'in a 2023 close-up (not set: single source)')
k('Aremberg left', 'L', 3980.5, 4044.5, [25], 'ends at the bridge shadow')
# ---- Fuchsroehre (resurfaced 2023/24: the DOP predates it; kept only where the 2025 onboards show the kerb)
k('Fuchsroehre 4 right', 'R', 4305, 4345.5, [26], 'shadow')
k('Fuchsroehre 5 left', 'L', 4397, 4450.5, [27], 'shadow; the catalogue files it under fuchsroehre4 L (onboard timing +-40 m)')
k('Fuchsroehre 7 left', 'L', 4749, 4820, [28], 'shadow')
k('Fuchsroehre 7 right', 'R', 4834, 4939, [29], 'shadow')
# ---- Adenauer Forst .. Kallenhard
k('Adenauer Forst 2-3 right', 'R', 5072, 5146, [30, 31])
k('Adenauer Forst 5 left', 'L', 5129, 5292.5, [32], 'continuous through the shadow 5170-5249')
k('Adenauer Forst 5-8 right', 'R', 5202, 5359.5, [33, 34], 'shadow to 5265, faded paint beyond; one kerb')
k('Adenauer Forst 8-10 left', 'L', 5336.5, 5417.5, [35])
k('Metzgesfeld 5 left', 'L', 5961, 6068, [36])
k('Kallenhard 1 left', 'L', 6187, 6276, [37], 'end in shadow +-2 m')
k('Kallenhard 2 right', 'R', 6277, 6357, [38], 'start in shadow +-2 m', eye=[0.08, 0.9])
k('Kallenhard 5-6 right', 'R', 6461, 6595, [39, 40], 'one kerb in 2023')
k('Kallenhard 10 / Spiegelkurve 1 left', 'L', 6767, 6860.5, [41, 42], 'one kerb in 2023')
k('Spiegelkurve 3 right', 'R', 6856.5, 6903, [43], 'partly in shadow, end +-2 m')
k('Dreifach-Rechts 2-3 right', 'R', 6966.5, 7177.5, [44, 45], 'one kerb in 2023 (shadow 6966-7140)')
# ---- Wehrseifen .. Bergwerk
k('Wehrseifen 2 right', 'R', 7353, 7426, [46])
k('Wehrseifen 3 left', 'L', 7412.5, 7502.5, [47])
k('Wehrseifen 5 right', 'R', 7482, 7590, [48], 'faded paint, start +-3 m; end in shadow')
k('Breidscheid 1 right', 'R', 7763.5, 7872.5, [49])
k('Breidscheid bridge left', 'L', 7910, 8132.5, [50, 51, 53], 'one kerb, continuous over the bridge deck 8011-8027 '
  '(the catalogue open item: the Breidscheid kerb is on the LEFT, confirmed)')
k('Breidscheid 2 right', 'R', 7978.5, 8045.5, [52])
k('Ex-Muehle right', 'R', 8147, 8257, [54])
k('Lauda-Links left', 'L', 8669, 8741, [55], 'shadow', eye=[0.08, 0.8])
k('Bergwerk right', 'R', 8890.5, 9056, [56], 'shadow to ~8980')
k('Bergwerk 2 left', 'L', 9015, 9076.5, [57], 'start in shadow +-2 m')
# ---- Kesselchen .. Steilstrecke
k('Kesselchen 5 left', 'L', 10670.5, 10739, [58])
k('Mutkurve left', 'L', 10849, 10896.5, [59])
k('Klostertal right', 'R', 11277.5, 11342.5, [60], 'in the resurfaced Kesselchen/Klostertal zone; 2025 onboard shows it')
k('Steilstrecke 2 left', 'L', 11505.5, 11634, [61], 'ends where the edge steps out (11634-11671, red/white ~2 m off the line, '
  'not logged)')
k('Steilstrecke 5-9 left', 'L', 11671, 11997.5, [63, 64], 'one kerb in 2023 (shadow 11721-11795 and ~11957-11968), '
  'runs into the Karussell entry', eye=[0.08, 1.0])
k('Steilstrecke 3 right', 'R', 11586.5, 11745.5, [62])
k('Steilstrecke 9 / Karussell entry right', 'R', 11893.5, 11996, [65])
# ---- Hohe Acht .. Bruennchen
k('Hohe Acht 1 right', 'R', 12156, 12314.5, [67], 'shadow; start +-3 m')
k('Hohe Acht 3 right', 'R', 12458.5, 12507, [68], 'shadow', eye=[0.08, 0.75])
k('Hohe Acht 4 left', 'L', 12558, 12612.5, [69], 'shadow; start +-2 m')
k('Hohe Acht 5 right', 'R', 12752, 12792, [70], 'shadow; seen in 2023 too (resolves the catalogue open item)')
k('Hohe Acht 6 left', 'L', 12809, 12861.5, [71])
k('Hohe Acht 7 right', 'R', 12871.5, 12954, [72])
k('Hohe Acht 7-8 left', 'L', 12950, 13044.5, [73, 74], 'one kerb in 2023')
k('Hohe Acht 8 right', 'R', 13049, 13142.5, [75], 'shadow to 13124')
k('Hohe Acht 8 exit left', 'L', 13132.5, 13217.5, [76])
k('Hedwigshoehe right', 'R', 13356, 13459, [77])
k('Wippermann 1 left', 'L', 13475.5, 13580.5, [78])
k('Wippermann 2 right', 'R', 13586.5, 13645.5, [79], 'faded end')
k('Wippermann 2 left', 'L', 13646, 13796.5, [80])
k('Eschbach 1 right', 'R', 13792.5, 13890, [81])
k('Eschbach 3 left', 'L', 14027.5, 14154, [82])
k('Bruennchen 1 right', 'R', 14210, 14301, [83])
k('Bruennchen 3 left', 'L', 14295.5, 14414.5, [84])
k('Bruennchen 4 right', 'R', 14414.5, 14531.5, [85])
k('Bruennchen 4 left', 'L', 14498, 14606, [86], eye=[0.08, 0.95])
# ---- Eiskurve .. Pflanzgarten (resurfaced 2024/25 from ~14521 to 15686)
k('Eiskurve left', 'L', 14709, 14795, [87], 'shadow at the end')
k('Pflanzgarten 2 left', 'L', 15060, 15109, [88], eye=[0.08, 0.85])
k('Pflanzgarten 3 right', 'R', 15146, 15195, [89])
k('Pflanzgarten 5 left', 'L', 15217.5, 15307, [90, 92])
k('Pflanzgarten 6 right', 'R', 15315, 15385, [91], '2023 shows one kerb 15315-15474; the 2025 Porsche onboard (t340-342) '
  'shows it ending before Pflanzgarten 7 (no kerb at t342, s~15391; catalogue: Pflanzgarten 7 R removed in the 2024/25 '
  'resurfacing), so cut at 15385 (+-10 m)')
k('Sprunghuegel left', 'L', 15513.5, 15885, [93], 'one kerb in 2023, shadow from ~15560')
# ---- Stefan-Bellof-S .. Galgenkopf
k('Stefan-Bellof-S 1 right', 'R', 15924, 16025.5, [94])
k('Stefan-Bellof-S 3 right', 'R', 16120.5, 16201, [95, 96])
k('Schwalbenschwanz 2 right', 'R', 16521, 16601.5, [97])
k('Schwalbenschwanz 7 left', 'L', 16702.5, 16821, [98])
k('Schwalbenschwanz 9 right', 'R', 16775, 16947.5, [99])
k('Mini-Karussell entry left', 'L', 16930, 16962, [100], 'start in shadow; the kerb then bows ~1.5 m off the line round the '
  'concrete dish 16962-17006 (not logged: the strip measure cannot see the concrete between)')
k('Mini-Karussell exit left', 'L', 17006, 17324.5, [101])
k('Galgenkopf 1 right', 'R', 17334, 17451, [102], 'start +-3 m')
k('Galgenkopf 3 right', 'R', 17578.5, 17709.5, [103])
# ---- Antoniusbuche .. Hohenrain
k('Antoniusbuche left', 'L', 19808.5, 19984, [104], 'starts just after the bridge')
k('Tiergarten left', 'L', 20200.5, 20296, [105], 'end in shadow')
k('Hohenrain 1 right', 'R', 20327.5, 20406, [106])
k('Hohenrain 3 right', 'R', 20545.5, 20640, [107], 'curves away from the line at the chicane (8 m exit taper)', tout=8)
k('Hohenrain 4 left', 'L', 20593.5, 20742, [108])

ABOUT = ('Nordschleife (game layout nordschleife) kerbs, logged by hand: read by eye window by window over the whole lap '
         '(0-20786) and both sides on the 2023 DOP strips (brightness-equalised for tree shadow; 4 px/m sheets, then 12 px/m '
         'tiles of every end and doubtful stretch: nurburgring_kerbs_work/kerb_overview.py, kerb_tiles.py), and checked kerb by kerb against the onboard '
         'catalogue anchors/nurburgring_kerb_evidence.json (`evidence`: its entry indices; `checked`: onboard = at least one '
         'onboard frame, photo = Mapillary only). The 2025 LiDAR reflectance does not show red/white kerbs (both colours read '
         'as bright as the grass), so the catalogue is the second source and the current state; where the 2023 photo and the '
         '2025 onboards disagree, the 2025 Porsche frames were viewed again and the 2025 state is logged. Lap stations (m from '
         'the T13 timing line). All red/white (scheme redWhite; kerb_build measures them on brightness against the asphalt, '
         'the DOP red is too muted for kerbs.colour_masks). Square ends except two tapered ends (GP-link mouth, Hohenrain '
         'chicane). Profiles: none set (default), the footage does not resolve them. Not logged although red/white in the '
         '2023 photo: painted walls (Hatzenbach 3 L 1020-1100, Hatzenbach 7 R 1356-1409); kerbs gone by 2025 or not in any '
         '2025 onboard (Hatzenbach 1 L 807-858, Fuchsroehre 2 L 4236-4272, Fuchsroehre 6 R 4562-4630, Fuchsroehre 9 L '
         '4965-4994, Ex-Muehle 3 L 8200-8275, Senkenlinks 11 L 9902-9955, Eiskurve 2 R 14777-14866, Pflanzgarten 7 R '
         '15385-15474, Stefan-Bellof-S 1-2 L 16018-16099); bridge-deck stripes at Galgenkopf 4 / Doettinger Hoehe 17862-17921 '
         'both sides (24h-2024 onboard and June 2023 Mapillary show no kerb there; probably painted parapets).')

json.dump(dict(about=ABOUT, kerbs=K), open('anchors/nordschleife_kerbs_inventory.json', 'w', encoding='utf-8', newline='\n'),
          indent=1, ensure_ascii=False)
print(len(K), 'kerbs', sum(x['side'] == 'L' for x in K), 'L', sum(x['side'] == 'R' for x in K), 'R')
