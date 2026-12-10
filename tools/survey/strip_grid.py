"""Gridded view of one side of the straightened strips, for reading barrier/feature positions.

    python strip_grid.py <circuit> <side L|R> <s0> <s1> [flight] [--json anchors/<file>.json]

Left panel: orthophoto strip; right panel: object height (MNS - MNT, 0 black .. 2 m white, > 2 m red).
Travel runs up the page. Columns: metres beyond the side's white-line centre (e, grid every 1 m, labelled every
5 m, e = 0 dashed cyan). Rows: station s (grid every 10 m, labelled every 10 m). 4 px per metre along, 12 px per
metre across. With --json, the barrier polylines for that side are drawn in magenta (type initial letter at each
vertex). Output: SURVEY_DATA/<circuit>/review/grid_<side>_<s0>_<s1>.png

Spa reads its planform strips (strips.npz: MNS s21 / MNT t21, stations = planform). Other circuits read their lap
strips (strips_lap.npz: top surface s<side> / ground t<side>; flight default the strips' first): there s0, s1 and the
row labels are LAP stations, and the JSON's planform stations are converted (lap = planform - s0_index, mod n).
"""
import json
import sys

import numpy as np
from PIL import Image, ImageDraw

from common import DATA, strip_flights

AX = 4      # px per m along
LX = 12     # px per m across


def load(circuit):
    """(strips, top-surface key prefix, ground key prefix, planform->lap station map or None)."""
    D = DATA / circuit
    if (D / 'strips.npz').exists():
        return np.load(D / 'strips.npz'), 's21', 't21', None
    lap = np.load(D / 'lap.npz')
    s0i, n = float(lap['s0_index']), len(lap['centre'])
    X = np.load(D / 'strips_lap.npz')
    if 'sL' not in X.files and (D / 'top_lap.npz').exists():      # top surface kept in its own file (Nürburgring)
        T, X0 = np.load(D / 'top_lap.npz'), X
        X = type('Strips', (), {'files': X0.files + ['sL', 'sR'],
                                '__getitem__': lambda self, k: T[k] if k in ('sL', 'sR') else X0[k]})()
    return X, 's', 't', (lambda st: (np.asarray(st, float) - s0i) % n, n)


def render(circuit, side, s0, s1, flight=None, guides=None):
    X, top, ground, tolap = load(circuit)
    flight = flight or ('2024' if tolap is None else strip_flights(X)[0])
    s, e = X['s'], X['e']
    ds, de = s[1] - s[0], e[1] - e[0]
    r = np.flatnonzero((s >= s0) & (s <= s1))
    o = X[f'{flight}{side}'][r]
    h = np.nan_to_num(X[f'{top}{side}'][r] - X[f'{ground}{side}'][r])
    g = (np.clip(h / 2, 0, 1) * 255).astype(np.uint8)
    hv = np.stack([g, g, g], -1); hv[h > 2] = (255, 60, 60)
    ry, rx = int(round(AX * ds)), int(round(LX * de))
    up = lambda a: np.repeat(np.repeat(a, ry, 0), rx, 1)[::-1]
    O, Hh = up(o), up(hv)
    W = O.shape[1]; gap = 70
    canvas = np.zeros((O.shape[0] + 30, 2 * W + gap + 60, 3), np.uint8)
    canvas[30:, 60:60 + W] = O; canvas[30:, 60 + W + gap:60 + 2 * W + gap] = Hh
    im = Image.fromarray(canvas); dr = ImageDraw.Draw(im)
    H = O.shape[0]
    ytop = lambda st: 30 + (s[r[-1]] - st) * AX + ry / 2
    xcol = lambda ee: (ee - e[0]) * LX + rx / 2
    for x0 in (60, 60 + W + gap):
        for m in range(int(np.ceil(e[0])), int(e[-1]) + 1):
            x = x0 + xcol(m); col = (0, 255, 255) if m == 0 else (255, 255, 0) if m % 5 == 0 else (90, 90, 40)
            for y in range(30, 30 + H, 2 if m % 5 == 0 else 4):
                im.putpixel((int(x), y), col)
            if m % 5 == 0:
                dr.text((x - 6, 2 + (m % 10 == 0) * 12), str(m), fill=col)
        for st in range(int(np.ceil(s0 / 10) * 10), int(s1) + 1, 10):
            y = ytop(st)
            if 30 <= y < 30 + H:
                for x in range(int(x0), int(x0 + W), 3):
                    im.putpixel((x, int(y)), (255, 128, 0) if st % 50 == 0 else (110, 70, 30))
                dr.text((x0 - 58 if x0 == 60 else x0 - gap + 2, y - 6), str(st), fill=(255, 160, 0))
    if guides:
        for run in guides.get(side, []):
            pts = np.asarray(run['pts'], float)
            if tolap is not None:
                f, n = tolap
                sl = f(pts[:, 0]); sl = np.r_[sl[0], sl[0] + np.cumsum(((np.diff(sl) + n / 2) % n) - n / 2)]
                sl += n * np.round((0.5 * (s0 + s1) - sl.mean()) / n)       # the lap turn nearest the window
                pts = np.c_[sl, pts[:, 1]]
            for x0 in (60, 60 + W + gap):
                xy = [(x0 + xcol(p[1]), ytop(p[0])) for p in pts]
                dr.line(xy, fill=(255, 0, 255), width=2)
                for (x, y) in xy:
                    if 30 <= y < 30 + H:
                        dr.ellipse((x - 3, y - 3, x + 3, y + 3), outline=(255, 0, 255))
                        dr.text((x + 4, y - 5), run['type'][0].upper(), fill=(255, 0, 255))
    out = DATA / circuit / 'review' / f'grid_{side}_{int(s0)}_{int(s1)}.png'
    im.save(out)
    return out


if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if not x.startswith('--')]
    gj = None
    if '--json' in sys.argv:
        gj = json.load(open(sys.argv[sys.argv.index('--json') + 1], encoding='utf-8'))
        a = [x for x in a if not x.endswith('.json')]
    circuit, side, s0, s1 = a[0], a[1], float(a[2]), float(a[3])
    flight = a[4] if len(a) > 4 else None
    print(render(circuit, side, s0, s1, flight, gj))
