"""Close-up strips for annotating kerbs by hand (anchors/<circuit>_kerbs.json).

    python kerb_sheet.py <circuit> <s0> <s1> [flights, comma separated: default the strips' first two]

Per flight, the left (mirrored) and right sides' orthophoto strips, e = -0.5 .. 3.5 m beyond each white-line centre,
40 px per metre across (grid every 0.25 m, every 1 m brighter, e = 0 cyan) and 8 px per metre along (grid every
1 m, every 5 m brighter and labelled). Travel runs up the page. Nothing is drawn over the photo but the grid.
With --json, the annotated kerbs' outlines are drawn on the right-hand copy of each panel pair.
Output: SURVEY_DATA/<circuit>/review/ksheet_<s0>_<s1>.png
"""
import json
import sys

import numpy as np
from PIL import Image, ImageDraw

from common import DATA, strip_flights

AX, LX = 8, 40
E_LO, E_HI = -0.5, 3.5


def width_at(k, s):
    """Annotated kerb k's (inner, outer) at station s, or None outside it."""
    v = np.asarray(k['shape'], float)          # [[s, inner, outer], ...] vertices, linear between
    if s < v[0, 0] or s > v[-1, 0]:
        return None
    return float(np.interp(s, v[:, 0], v[:, 1])), float(np.interp(s, v[:, 0], v[:, 2]))


def render(circuit, s0, s1, flights=None, kerbs=None):
    X = np.load(DATA / circuit / 'strips_lap.npz')
    flights = flights or strip_flights(X)[:2]
    s, e = X['s'], X['e']
    ds, de = s[1] - s[0], e[1] - e[0]
    r = np.flatnonzero((s >= s0) & (s <= s1))
    cols = np.flatnonzero((e >= E_LO - 1e-6) & (e <= E_HI + 1e-6))
    ry, rx = int(round(AX * ds)), int(round(LX * de))
    W = len(cols) * rx; H = len(r) * ry
    panels = [(f, side) for f in flights for side in 'LR']
    pw = W + 16
    im = Image.new('RGB', (54 + len(panels) * pw + 20 * (len(flights) - 1), H + 30))
    dr = ImageDraw.Draw(im)
    ytop = lambda st: 30 + (s[r[-1]] - st) * AX + ry / 2
    x = 54
    for f, side in panels:
        o = X[f + side][r][:, cols]
        if side == 'L':
            o = o[:, ::-1]
        im.paste(Image.fromarray(np.repeat(np.repeat(o, ry, 0), rx, 1)[::-1]), (x, 30))
        xe = (lambda ee, x=x: x + (E_HI - ee) * LX) if side == 'L' else (lambda ee, x=x: x + (ee - E_LO) * LX)
        dr.text((x + 2, 2), f'{f} {side}', fill=(255, 255, 255))
        for q in np.arange(E_LO, E_HI + 1e-6, 0.25):
            xx = int(round(xe(q)))
            c = (0, 200, 200) if abs(q) < 1e-6 else (120, 120, 60) if abs(q - round(q)) < 1e-6 else (55, 55, 40)
            for y in range(30, 30 + H, 2 if abs(q - round(q)) < 1e-6 else 5):
                im.putpixel((min(xx, im.width - 1), y), c)
            if abs(q - round(q)) < 1e-6:
                dr.text((xx - 3, 16), '%d' % q, fill=c)
        if kerbs:
            for k in kerbs:
                if k['side'] != side:
                    continue
                pts_i, pts_o = [], []
                for st in np.arange(max(s0, k['shape'][0][0]), min(s1, k['shape'][-1][0]) + 1e-6, 0.5):
                    w = width_at(k, st)
                    if w:
                        pts_i.append((xe(w[0]), ytop(st))); pts_o.append((xe(w[1]), ytop(st)))
                if len(pts_i) > 1:
                    dr.line(pts_i, fill=(0, 255, 255), width=1); dr.line(pts_o, fill=(255, 0, 255), width=1)
        x += pw
        if side == 'R':
            x += 20
    for st in range(int(np.ceil(s0)), int(s1) + 1):
        y = int(round(ytop(st)))
        if 30 <= y < 30 + H:
            big = st % 5 == 0
            for xx in range(54, im.width, 2 if big else 6):
                im.putpixel((xx, y), (200, 120, 0) if big else (70, 45, 20))
            if big:
                dr.text((2, y - 6), str(st), fill=(255, 170, 0))
    out = DATA / circuit / 'review' / f'ksheet_{int(s0)}_{int(s1)}.png'
    im.save(out)
    return out


if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if not x.startswith('--')]
    kj = None
    if '--json' in sys.argv:
        p = sys.argv[sys.argv.index('--json') + 1]
        kj = json.load(open(p, encoding='utf-8'))['kerbs']
        a = [x for x in a if x != p]
    fl = tuple(a[3].split(',')) if len(a) > 3 else None
    print(render(a[0], float(a[1]), float(a[2]), fl, kj))
