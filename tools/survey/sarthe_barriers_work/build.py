"""build.py: assemble runs/L*.py and runs/R*.py into ../anchors/sarthe_barriers.json and run the consistency checks
(the Spa method, tools/survey/spa_barriers_work/build.py).

Each runs/<side><n>.py defines RUNS = [(type, [(s, e), ...]), ...], GAPS = [(s0, s1)], FENCE = [(s0, s1)] in LAP
stations (s = m from the finish line in travel order, as strips_lap.npz and strip_grid.py); runs/<side>1.py is generated
by draft.py from spec_<side>.py, later files (hand) are applied in numeric order. The checks run in lap stations; the
JSON is written in PLANFORM stations as the contract asks: s_plan = (s_lap + s0_index) mod n
(circuit_export.barriers_from_json converts back with s_lap = (s_plan - s0_index) mod n and unwraps each run)."""
import glob, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from common import write_anchor
OUT = os.path.join(HERE, '..', 'anchors', 'sarthe_barriers.json')
TYPES = {'armco', 'wall', 'tires', 'pitwall', 'none'}
SD = os.path.join(os.environ.get('SURVEY_DATA', ''), 'sarthe')
lap = np.load(os.path.join(SD, 'lap.npz'))
S0I, N, LAP = float(lap['s0_index']), len(lap['centre']), float(lap['L'])
NOTE = ('Circuit de la Sarthe (24h lap), first trackside barrier per side, race-week configuration. Run limits, types '
        'and gaps set by hand on the 0.25 m orthophotos (2025, 2022) beside the LiDAR HD object height (January 2024) '
        'on the straightened lap strips; positions traced from numbers (LiDAR face for walls/tyres/Tecpro, the rail '
        'line in both photo flights for armco). Types checked against race-week onboards and street views '
        '(anchors/sarthe_raceday.json, sarthe_kerb_evidence.json). Junction mouths of the public roads are closed in '
        'line with the armco (removable race sections). See tools/survey/HANDOFF_sarthe.md (phase 2: barriers).')
res_lap = {'L': [], 'R': [], 'gaps': {'L': [], 'R': []}, 'fence': {'L': [], 'R': []}}
for side in 'LR':
    files = sorted(glob.glob(os.path.join(HERE, 'runs', f'{side}*.py')), key=lambda p: int(re.findall(r'\d+', os.path.basename(p))[0]))
    for p in files:
        ns = {}
        exec(open(p).read(), ns)
        for item in ns['RUNS']:        # (type, pts[, note]): the note says what the type was checked against
            t, pts = item[0], item[1]
            res_lap[side].append({'type': t, 'pts': [[float(s), float(e)] for s, e in pts]})
            if len(item) > 2 and item[2]:
                res_lap[side][-1]['note'] = item[2]
        res_lap['gaps'][side] += [list(map(float, g)) for g in ns.get('GAPS', [])]
        res_lap['fence'][side] += [list(map(float, g)) for g in ns.get('FENCE', [])]
    res_lap[side].sort(key=lambda r: r['pts'][0][0])
    prev = None
    for r in res_lap[side]:
        pts = r['pts']
        assert r['type'] in TYPES, r['type']
        for a, b in zip(pts, pts[1:]):
            assert b[0] >= a[0], (side, r['type'], a, b)
            assert b[0] - a[0] <= 25.01, ('vertex spacing', side, a, b)
        for s, e in pts:
            assert -1 <= e <= 70, (side, s, e)
        if prev is not None and abs(pts[0][0] - prev) > 1:
            print(f'{side}: coverage break {prev} -> {pts[0][0]}')
        prev = pts[-1][0]
    if res_lap[side]:
        first = res_lap[side][0]['pts'][0][0]
        cnt = {}
        for r in res_lap[side]:
            cnt[r['type']] = cnt.get(r['type'], 0) + r['pts'][-1][0] - r['pts'][0][0]
        print(f'{side}: {len(res_lap[side])} runs, lap s {first} .. {prev}' + ('' if first <= 0.5 and prev >= N - 1 else '  (INCOMPLETE)')
              + ' | ' + ', '.join(f'{k} {v:.0f} m' for k, v in sorted(cnt.items())))
    else:
        print(f'{side}: no runs (INCOMPLETE)')

to_plan = lambda s: round((s + S0I) % N, 2)
res = {'note': NOTE, 'units': ('s = PLANFORM station (m; lap station = (s - s0_index) mod n, s0_index %.4f, n %d), '
                               'e = m beyond the white-line centre of that side' % (S0I, N)),
       'L': [], 'R': [], 'gaps': {'L': [], 'R': []}, 'fence': {'L': [], 'R': []}}
for side in 'LR':
    res[side] = [dict({'type': r['type'], 'pts': [[to_plan(s), round(e, 2)] for s, e in r['pts']]}, **({'note': r['note']} if 'note' in r else {}))
                 for r in res_lap[side]]
    res['gaps'][side] = [[to_plan(a), to_plan(b)] for a, b in res_lap['gaps'][side]]
    # circuit_export applies fence ranges without unwrapping: keep each range on one side of the planform seam
    # (lap s = n - s0_index = 0.0974), so a lap range starting at 0 starts at 0.1
    res['fence'][side] = [[to_plan(max(a, 0.1)), to_plan(b)] for a, b in res_lap['fence'][side]]
    for a, b in res_lap['fence'][side]:
        assert b > a and b <= N, ('fence range', side, a, b)
write_anchor(OUT, res)
print('wrote', os.path.normpath(OUT))
