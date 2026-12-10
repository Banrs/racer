"""Compact barrier-reading view of one side of the Sarthe lap strips (SURVEY_DATA/sarthe/strips_lap.npz).

    python sarthe_barriers_work/view.py <L|R> <lap s0> <lap s1> [--e0 -2] [--e1 40] [--px 1] [--json] [--tag x]

Panels: 2025 | 2022 photo | LiDAR object height (top - ground: 0 black .. 1.5 m white, > 1.5 m red). Travel runs up
the page; e (m beyond the side's white-line centre) to the right on both sides. Grid: e every 1 m (5 m yellow,
labelled), s every 10 m (50 m labelled). --px: px per metre along (default 1; 2 = full row resolution).
--json: the runs of anchors/sarthe_barriers.json in magenta (type initial every 25 m), fence ranges as a cyan bar at
the panel's left edge, gaps as a yellow bar. Output: SURVEY_DATA/sarthe/review/bar/v_<side>_<s0>_<s1>[_tag].png
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import DATA  # noqa: E402

D = DATA / 'sarthe'
OUT = D / 'review' / 'bar'
JSON = HERE.parent / 'anchors' / 'sarthe_barriers.json'
XS = 4            # px per m across (native 0.25 m columns)


def opt(a, k, d, f=float):
    return f(a[a.index(k) + 1]) if k in a else d


def lap_runs(side):
    """The JSON's runs for a side, in LAP stations: [(type, [[s, e], ...]), ...], gaps, fence."""
    if not JSON.exists():
        return [], [], []
    J = json.load(open(JSON))
    lap = np.load(D / 'lap.npz'); s0i, n = float(lap['s0_index']), len(lap['centre'])
    conv = lambda st: (np.asarray(st, float) - s0i) % n
    runs = []
    for r in J[side]:
        p = np.asarray(r['pts'], float)
        sl = conv(p[:, 0])
        sl = np.r_[sl[0], sl[0] + np.cumsum(((np.diff(sl) + n / 2) % n) - n / 2)]     # unwrap
        runs.append((r['type'], np.column_stack([sl, p[:, 1]])))
    g = [conv(np.asarray(x, float)) for x in J.get('gaps', {}).get(side, [])]
    f = [conv(np.asarray(x, float)) for x in J.get('fence', {}).get(side, [])]
    return runs, g, f


def render(side, s0, s1, e0=-2.0, e1=40.0, px=1, use_json=False, tag=''):
    X = np.load(D / 'strips_lap.npz')
    s, e = X['s'], X['e']
    rstep = max(1, int(round(1 / (px * (s[1] - s[0])))))
    r = np.flatnonzero((s >= s0) & (s <= s1))[::rstep]
    c = np.flatnonzero((e >= e0 - 1e-6) & (e <= e1 + 1e-6))
    pan = []
    for f in ('2025', '2022'):
        pan.append(X[f + side][r][:, c])
    h = np.nan_to_num(X['s' + side][r][:, c] - X['t' + side][r][:, c])
    g = (np.clip(h / 1.5, 0, 1) * 255).astype(np.uint8)
    hv = np.stack([g, g, g], -1); hv[h > 1.5] = (200, 40, 40)
    pan.append(hv)
    H, W = len(r), len(c)
    gap, left, top = 8, 46, 14
    im = Image.new('RGB', (left + 3 * W + 2 * gap + 4, H + top + 2), (0, 0, 0))
    for k, p in enumerate(pan):
        im.paste(Image.fromarray(p[::-1].astype(np.uint8)), (left + k * (W + gap), top))
    dr = ImageDraw.Draw(im)
    yof = lambda st: top + (s[r[-1]] - st) * px
    xof = lambda k, ee: left + k * (W + gap) + (ee - e[c[0]]) * XS
    for k in range(3):
        for m in range(int(np.ceil(e0)), int(e1) + 1):
            col = (0, 200, 200) if m == 0 else (200, 200, 0) if m % 5 == 0 else (60, 60, 30)
            x = int(xof(k, m))
            for y in range(top, top + H, 2 if m % 5 == 0 else 6):
                im.putpixel((x, y), col)
            if m % 5 == 0 and k == 0 or (k > 0 and m % 10 == 0):
                dr.text((x - 4, 1), str(m), fill=col)
    for st in np.arange(np.ceil(s[r[0]] / 10) * 10, s[r[-1]] + 1e-6, 10):
        y = int(yof(st))
        big = st % 50 == 0
        for k in range(3):
            for x in range(int(xof(k, e[c[0]])), int(xof(k, e[c[-1]])), 2 if big else 8):
                im.putpixel((x, y), (120, 120, 120) if big else (50, 50, 50))
        if big:
            dr.text((2, y - 5), '%d' % st, fill=(255, 255, 0))
    if use_json:
        runs, gaps, fence = lap_runs(side)
        for t, p in runs:
            m = (p[:, 0] >= s[r[0]] - 30) & (p[:, 0] <= s[r[-1]] + 30)
            if m.sum() < 1:
                continue
            q = p[np.flatnonzero(m).min() - (1 if np.flatnonzero(m).min() > 0 else 0): np.flatnonzero(m).max() + 2]
            for k in range(3):
                pts = [(xof(k, min(max(ee, e[c[0]]), e[c[-1]])), yof(st)) for st, ee in q]
                if len(pts) > 1:
                    dr.line(pts, fill=(255, 0, 255), width=1)
                for st in np.arange(np.ceil(q[0, 0] / 25) * 25, q[-1, 0], 25):
                    if s[r[0]] <= st <= s[r[-1]]:
                        ee = np.interp(st, q[:, 0], q[:, 1])
                        dr.text((xof(k, min(ee, e[c[-1]])) + 2, yof(st) - 5), t[0], fill=(255, 0, 255))
        for lst, col, x0 in ((fence, (0, 255, 255), left - 6), (gaps, (255, 255, 0), left - 10)):
            for a, b in lst:
                if b < a:
                    b += len(np.load(D / 'lap.npz')['centre'])
                for off in (0, -len(np.load(D / 'lap.npz')['centre'])):
                    ya, yb = yof(a + off), yof(b + off)
                    if yb < top + H and ya > top:
                        dr.line([(x0, max(top, yb)), (x0, min(top + H, ya))], fill=col, width=3)
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f'v_{side}_{int(s0)}_{int(s1)}{("_" + tag) if tag else ""}.png'
    im.save(p)
    return p


if __name__ == '__main__':
    a = sys.argv[1:]
    pos = [x for i, x in enumerate(a) if not x.startswith('--') and (i == 0 or not a[i - 1].startswith('--') or a[i - 1] == '--json')]
    print(render(pos[0], float(pos[1]), float(pos[2]), opt(a, '--e0', -2.0), opt(a, '--e1', 40.0), opt(a, '--px', 1, int),
                 '--json' in a, opt(a, '--tag', '', str)))
