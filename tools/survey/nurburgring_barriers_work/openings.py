"""Openings along the built barrier line: stretches >= MINLEN m where no LiDAR return >= 0.2 m lies within +-1 m of the
line (rows +-0.5 m). Decks (no ground model under the parapets) are excluded by the caller's list.
    python nurburgring_barriers_work/openings.py <layout> [--min 5]   -> prints (side, s0, s1) in LAP stations
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import nurburgring_ground as NG
from circuit_export import barriers_from_json

name = NG.layout_name(sys.argv[1])
mn = float(sys.argv[sys.argv.index('--min') + 1]) if '--min' in sys.argv else 5.0
D = NG.out_dir(name)
lap = np.load(D / 'lap.npz'); n = len(lap['centre'])
X = np.load(D / 'strips_lap.npz'); T = np.load(D / 'top_lap.npz'); S, E = X['s'], X['e']
B = json.load(open(Path(__file__).resolve().parents[1] / 'anchors' / f'{name}_barriers.json', encoding='utf-8'))
run, types = barriers_from_json(B, lap, n)
for k, side in enumerate('LR'):
    H = T['s' + side] - X['t' + side]
    e = np.interp(S, np.arange(n), run[:, k], period=n)
    hit = np.zeros(len(S), bool)
    for i in range(len(S)):
        if e[i] >= 69:
            hit[i] = True; continue
        c = (E >= e[i] - 1.0) & (E <= e[i] + 1.0)
        hit[i] = (H[max(i - 1, 0):i + 2][:, c] >= 0.2).any()
    idx = np.flatnonzero(~hit)
    if not len(idx):
        continue
    for g in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
        if S[g[-1]] - S[g[0]] >= mn:
            print(side, round(float(S[g[0]]), 1), round(float(S[g[-1]]), 1), f'e {e[g[0]]:.1f}')
