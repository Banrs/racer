"""build.py: assemble runs/L*.py and runs/R*.py into ../anchors/spa_barriers.json and run the consistency checks.
Each runs/<side><n>.py defines RUNS = [(type, [(s, e), ...]), ...], GAPS = [(s0, s1)], FENCE = [(s0, s1)].
Files are applied in numeric order; a file may reassign RUNS[-1] to override its last run (L7.py does)."""
import glob, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from common import write_anchor
OUT = os.path.join(HERE, '..', 'anchors', 'spa_barriers.json')
TYPES = {'armco', 'wall', 'wallFence', 'tires', 'pitwall', 'fence', 'none'}
LAP = 6996
NOTE = ('Spa-Francorchamps first trackside barrier per side, hand-annotated from 0.25 m orthophotos (2024 sharpest, '
        '2026 newest) and 2021-22 LiDAR heights on the straightened strips. PARTIAL: see tools/survey/HANDOFF_spa_barriers.md '
        'for the covered s ranges.')
res = {'note': NOTE, 'units': 's = lap station (m), e = m beyond the white-line centre of that side',
       'L': [], 'R': [], 'gaps': {'L': [], 'R': []}, 'fence': {'L': [], 'R': []}}
for side in 'LR':
    files = sorted(glob.glob(os.path.join(HERE, 'runs', f'{side}*.py')), key=lambda p: int(re.findall(r'\d+', os.path.basename(p))[0]))
    for p in files:
        ns = {}
        exec(open(p).read(), ns)
        for t, pts in ns['RUNS']:
            res[side].append({'type': t, 'pts': [[float(s), float(e)] for s, e in pts]})
        res['gaps'][side] += [list(map(float, g)) for g in ns.get('GAPS', [])]
        res['fence'][side] += [list(map(float, g)) for g in ns.get('FENCE', [])]
    # checks
    prev = None
    for r in res[side]:
        pts = r['pts']
        assert r['type'] in TYPES, r['type']
        for a, b in zip(pts, pts[1:]):
            assert b[0] >= a[0], (side, r['type'], a, b)
        for s, e in pts:
            assert -1 <= e <= 70, (side, s, e)
        if prev is not None and abs(pts[0][0] - prev) > 1:
            print(f'{side}: coverage break {prev} -> {pts[0][0]}')
        prev = pts[-1][0]
    if res[side]:
        print(f'{side}: {len(res[side])} runs, s {res[side][0]["pts"][0][0]} .. {prev}' + ('' if prev >= LAP - 1 else '  (INCOMPLETE)'))
    else:
        print(f'{side}: no runs (INCOMPLETE)')
write_anchor(OUT, res)
print('wrote', os.path.normpath(OUT))
