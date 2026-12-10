"""Character map of a photo strip, for reading run-off boundaries by eye with numbers (runoff_inventory.py).

    python runoff_chars.py <L|R> <s0> <s1> <ds> [e1=16] [flights=2024,2026] [--plan]

One line per station (every ds m), one character per 0.25 m of e from the white-line centre, per flight:
  ',' grass (vegetation by colour), '#' dark asphalt, '=' light asphalt/concrete, ':' gravel/sand (beige),
  'W' white paint, 'R' red, 'Y' yellow, 'G' green paint, 'B' blue, '|' the barrier (run width from the committed
  assets), ' ' beyond it. The colour rules are rough: they help reading, they decide nothing.
  --plan: planform stations (strips.npz, as the barrier anchors use), no barrier drawn; '^' where the LiDAR object
  height (MNS - MNT 2021-22) is over 0.4 m.
"""
import json
import sys
import zlib
from pathlib import Path

import numpy as np

from common import DATA

REPO = Path(__file__).resolve().parents[2]


def char(rgb):
    r, g, b = [float(x) for x in rgb]
    mx, mn = max(r, g, b), min(r, g, b)
    sat = (mx - mn) / max(mx, 1)
    lum = (r + g + b) / 3
    if lum > 200 and sat < 0.18:
        return 'W'
    if sat > 0.35 and r > g * 1.4 and r > b * 1.4:
        return 'R'
    if sat > 0.35 and r > 150 and g > 120 and b < 0.6 * g:
        return 'Y'
    if g > r * 1.08 and g > b * 1.0 and sat > 0.12:
        return 'G' if (b > r * 1.05 and lum > 110) else ','
    if b > r * 1.15 and b > g * 1.0 and sat > 0.2:
        return 'B'
    if r > b * 1.18 and g > b * 1.1 and lum > 120:
        return ':'
    return '=' if lum > 135 else '#'


def main(side, s0, s1, ds, e1=16.0, flights=('2024', '2026'), plan=False):
    X = np.load(DATA / 'spa' / ('strips.npz' if plan else 'strips_lap.npz'))
    s, e = X['s'], X['e']
    rows = json.loads(zlib.decompress((REPO / 'src' / 'assets' / 'spa_sections.bin').read_bytes(), -15))
    k = 0 if side == 'L' else 1
    cols = np.flatnonzero((e >= 0) & (e < e1))
    print('      ' + ' '.join(''.join(str(int(e[c]) % 10) if abs(e[c] - round(e[c])) < 1e-6 else '.' for c in cols) for _ in flights))
    for st in np.arange(s0, s1 + 1e-9, ds):
        r = int(round(st / (s[1] - s[0]))) % len(s)
        run = 1e9 if plan else rows[int(round(st)) % len(rows)][k]
        parts = []
        for f in flights:
            line = ''.join(' ' if e[c] > run + 0.12 else ('|' if e[c] > run - 0.13 else char(X[f'{f}{side}'][r, c])) for c in cols)
            parts.append(line)
        if plan:
            h = X[f's21{side}'][r, cols] - X[f't21{side}'][r, cols]
            parts.append(''.join('^' if v > 0.4 else '.' for v in np.nan_to_num(h)))
        print(f'{st:6.0f} ' + ' '.join(parts))


if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if x != '--plan']
    main(a[0], float(a[1]), float(a[2]), float(a[3]), float(a[4]) if len(a) > 4 else 16.0,
         tuple(a[5].split(',')) if len(a) > 5 else ('2024', '2026'), '--plan' in sys.argv)
