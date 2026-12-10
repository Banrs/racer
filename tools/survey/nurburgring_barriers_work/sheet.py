"""Contact sheet for barrier reading: panels of PANEL m of one side, each = 2023 DOP | object height (0-2 m grey,
>2 m red, from top_lap.npz), travel up, e from E0 to E1 (grid 5 m; e=0 cyan), 1 px per 0.5 m along, 4 px per m across.
    python nurburgring_barriers_work/sheet.py <layout> <L|R> s0 s1 [--json anchors/x.json] [--e1 40] [--flight 2025lidar]
-> SURVEY_DATA/<layout>/review/bar/sheet_<side>_<s0>.png  (LAP stations; the JSON's planform stations converted)
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import nurburgring_ground as NG

PANEL = 500.0


def main(name, side, s0, s1, js=None, e1=30.0, flight='2023', step=1):
    D = NG.out_dir(name)
    X = np.load(D / 'strips_lap.npz'); T = np.load(D / 'top_lap.npz'); lap = np.load(D / 'lap.npz')
    S, E = X['s'], X['e']; n = len(lap['centre']); s0i = float(lap['s0_index'])
    ce = np.flatnonzero((E >= -2) & (E <= e1))[::step]
    cw = 0.25 * step
    runs = []
    if js:
        J = json.load(open(js, encoding='utf-8'))
        for r in J.get(side, []):
            p = np.asarray(r['pts'], float); sl = (p[:, 0] - s0i) % n
            sl = np.r_[sl[0], sl[0] + np.cumsum(((np.diff(sl) + n / 2) % n) - n / 2)]
            runs.append((r['type'], sl, p[:, 1]))
    panels = []
    a = s0
    while a < s1:
        b = min(a + PANEL, s1)
        r = np.flatnonzero((S >= a) & (S < b))
        o = X[flight + side][r][:, ce]
        h = (T['s' + side][r] - X['t' + side][r])[:, ce]
        g = (np.clip(np.nan_to_num(h) / 2, 0, 1) * 255).astype(np.uint8)
        hv = np.stack([g, g, g], -1); hv[h > 2] = (255, 60, 60)
        up = lambda q: np.repeat(q, 1, 0)[::-1]
        W = len(ce); Hh = int(PANEL / 0.5)
        P = np.zeros((Hh + 16, 2 * W + 46, 3), np.uint8)
        P[16 + Hh - len(r):16 + Hh, 40:40 + W] = up(o); P[16 + Hh - len(r):16 + Hh, 44 + W:44 + 2 * W] = up(hv)
        im = Image.fromarray(P); dr = ImageDraw.Draw(im)
        y_of = lambda st: 16 + Hh - (st - a) / 0.5
        for x0 in (40, 44 + W):
            for m in range(0, int(e1) + 1, 5):
                x = x0 + (m - E[ce[0]]) / cw
                dr.line([(x, 16), (x, 16 + Hh)], fill=(0, 200, 200) if m == 0 else (90, 90, 0), width=1)
            for st in np.arange(np.ceil(a / 50) * 50, b, 50):
                y = y_of(st); dr.line([(x0, y), (x0 + W, y)], fill=(255, 128, 0) if st % 100 == 0 else (110, 70, 30))
                if x0 == 40 and st % 100 == 0:
                    dr.text((0, y - 5), str(int(st)), fill=(255, 160, 0))
            for typ, sl, ee in runs:
                for k in range(-1, 2):
                    ss = sl + k * n
                    if ss.max() < a or ss.min() > b:
                        continue
                    xy = [(x0 + (e - E[ce[0]]) / cw, y_of(q)) for q, e in zip(ss, ee)]
                    dr.line(xy, fill=(255, 0, 255) if typ != 'none' else (0, 255, 0), width=1)
                    for (x, y), q in zip(xy, ss):
                        if a <= q <= b:
                            dr.text((x + 2, y - 5), typ[0].upper(), fill=(255, 0, 255))
        dr.text((40, 2), f'{side} {a:.0f}-{b:.0f}', fill=(255, 255, 255))
        panels.append(np.asarray(im)); a = b
    out = np.concatenate(panels, 1)
    (D / 'review' / 'bar').mkdir(parents=True, exist_ok=True)
    p = D / 'review' / 'bar' / f'sheet_{side}_{int(s0)}{"_j" if js else ""}.png'
    Image.fromarray(out).save(p); print(p)


if __name__ == '__main__':
    a = [x for x in sys.argv[1:]]
    js = a[a.index('--json') + 1] if '--json' in a else None
    e1 = float(a[a.index('--e1') + 1]) if '--e1' in a else 30.0
    fl = a[a.index('--flight') + 1] if '--flight' in a else '2023'
    stp = int(a[a.index('--step') + 1]) if '--step' in a else 1
    pos = [x for i, x in enumerate(a) if not x.startswith('--') and (i == 0 or not a[i - 1].startswith('--'))]
    main(NG.layout_name(pos[0]), pos[1], float(pos[2]), float(pos[3]), js, e1, fl, stp)
