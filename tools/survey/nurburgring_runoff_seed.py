"""Nürburgring run-off inventory helper (anchors/<layout>_runoff_inventory.json, format in runoff_inventory.py), for
the layouts nordschleife and nurburgring24h: a strips cache with the DOM1 object height, review views with the
inventory's bands drawn on them, a per-row classifier calibrated on these strips, and the build from the hand table
(nurburgring_runoff_hand.py).

    python nurburgring_runoff_seed.py cache <layout>       strips_lap.npz arrays -> RUNOFF_CACHE/<layout>/*.npy, plus
                                                           h<side> = DOM1 2025 (1 m first-return surface) - t<side>
    python nurburgring_runoff_seed.py view <layout> <s0> <s1> [e1=24] [src=seed|inv] [sides=LR]
        -> SURVEY_DATA/<layout>/review/runoff/rv_<s0>_<s1>.png. Per side (L mirrored, so the road is in the middle):
        2023 DOP RGB | 2025 LiDAR reflectance | DOM1 object height (0..1.5 m grey->red; > 0.4 m red) | bands
        (grey paved, paint colour, beige gravel, green grass; dark stripe at the barrier line). Travel is up the page,
        grid every 5 m in e (white tick 10 m) and 10 m in s (labels 50 m on the left).
    python nurburgring_runoff_seed.py chars <layout> <side> <s0> <s1> [ds=5] [e1=20]
        one line per station: the classifier letter per 0.5 m (P paved, W white, R red, Y yellow, B blue,
        G gravel, V grass, . shadow/unknown) and the object height ('#' > 0.4 m).
    python nurburgring_runoff_seed.py build <layout>      hand table -> anchors/<layout>_runoff_inventory.json + check

Barrier ('wall'): the first object > BAR_H high (DOM1 - ground) beyond the road, the line the export runs 'wall' to
(its own barrier file); here it is only shown, to read bands against.
RUNOFF_CACHE default: /tmp/runoff_cache.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import median_filter, uniform_filter1d

from common import DATA

HERE = Path(__file__).parent
CACHE = Path(os.environ.get('RUNOFF_CACHE', '/tmp/runoff_cache'))
SURF_RGB = {'paved': (105, 105, 110), 'gravel': (215, 195, 140), 'grass': (60, 140, 50)}
PAINT_RGB = {'white': (245, 245, 245), 'red': (200, 30, 25), 'yellow': (240, 200, 0), 'green': (20, 120, 80),
             'blue': (20, 60, 160), 'lightBlue': (110, 170, 230)}
BAR_H = 0.4


def inv_path(layout):
    return HERE / 'anchors' / f'{layout}_runoff_inventory.json'


def cache(layout):
    d = CACHE / layout
    d.mkdir(parents=True, exist_ok=True)
    Z = np.load(DATA / layout / 'strips_lap.npz')
    for k in Z.files:
        np.save(d / f'{k}.npy', Z[k])
        print(k, flush=True)
    import nurburgring_ground as NG
    from nurburgring_sources import RAW, EPSG, frame
    from raster import GeoTiffMosaic
    from nurburgring_strips import row_frames, points
    fr = frame()
    P = np.load(DATA / layout / 'lap.npz')
    s, cc, nn, wl, wr = row_frames(P['centre'], P['wl'], P['wr'])
    E, N = fr.native(EPSG, P['centre'][:, 0], P['centre'][:, 1])
    e0, e1 = int((np.min(E) - 200) // 1000), int((np.max(E) + 200) // 1000)
    n0, n1 = int((np.min(N) - 200) // 1000), int((np.max(N) + 200) // 1000)
    files = [RAW / 'dom1' / f'dom1_32_{e}_{n}_1_rp_2025.tif' for e in range(e0, e1 + 1) for n in range(n0, n1 + 1)]
    M = GeoTiffMosaic([f for f in files if f.exists()], EPSG, fr)
    for side, sg, w in (('L', +1, wl), ('R', -1, wr)):
        Q = points(cc, nn, w, sg)
        t = np.load(d / f't{side}.npy')
        h = np.zeros(t.shape, np.float16)
        for r0 in range(0, len(Q), 1500):
            q = Q[r0:r0 + 1500]
            h[r0:r0 + 1500] = np.nan_to_num(M.sample(q[..., 0], q[..., 1]) - t[r0:r0 + 1500], nan=0).astype(np.float16)
        np.save(d / f'h{side}.npy', h)
        print('h' + side, 'p50 %.2f p95 %.2f' % tuple(np.percentile(h[::7].astype(float), [50, 95])), flush=True)
    np.save(d / 'n.npy', np.array(len(P['centre'])))


class Strips:
    def __init__(self, layout):
        self.d = CACHE / layout
        self.s = np.load(self.d / 's.npy'); self.e = np.load(self.d / 'e.npy')
        self.n = int(np.load(self.d / 'n.npy'))
        self._c = {}

    def __getitem__(self, k):
        if k not in self._c:
            self._c[k] = np.load(self.d / f'{k}.npy', mmap_mode='r')
        return self._c[k]

    def rows(self, s0, s1):
        st = np.arange(s0, s1 + 1e-9, 0.5)
        return st, np.round((st % self.n) / 0.5).astype(int) % len(self.s)

    def window(self, side, s0, s1, e0, e1):
        st, r = self.rows(s0, s1)
        c = np.flatnonzero((self.e >= e0 - 1e-9) & (self.e <= e1 + 1e-9))
        g = lambda k: np.asarray(self[k + side][r][:, c])
        return st, self.e[c], g('2023'), g('2025lidar')[..., 0], g('h').astype(float)


# ------------------------------------------------------------------ classifier (calibrated on these strips)
def classify(rgb, refl):
    """Letters per cell: P paved, W white, R red, Y yellow, B blue, G gravel, V grass, '.' unknown (deep shadow)."""
    f = rgb.astype(float)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    v = f.max(-1); mn = f.min(-1); sat = (v - mn) / np.maximum(v, 1)
    out = np.full(r.shape, 'P', '<U1')
    veg = (g > r + 4) & (g >= b) | ((g - b > 18) & (g >= r - 6))
    out[veg] = 'V'
    grav = (r > b + 22) & (r >= g - 4) & (v > 120) & (sat > 0.12) & ~veg
    out[grav] = 'G'
    out[(v > 185) & (sat < 0.15)] = 'W'
    out[(r > 120) & (r > g * 1.6) & (r > b * 1.6)] = 'R'
    out[(r > 150) & (g > 120) & (b < 0.6 * g) & (r - g < 50)] = 'Y'
    out[(b > r + 30) & (b > g + 5)] = 'B'
    shade = v < 45
    # in shadow: the LiDAR reflectance (bright = vegetation/gravel, dark = asphalt) decides P vs V
    out[shade & (refl < 95)] = 'P'
    out[shade & (refl >= 95)] = 'V'
    out[shade & (refl == 0)] = '.'
    return out


def chars(layout, side, s0, s1, ds=5.0, e1=20.0):
    S = Strips(layout)
    for s in np.arange(s0, s1 + 1e-9, ds):
        st, e, rgb, refl, h = S.window(side, s - 1, s + 1, -1, e1)
        lab = classify(rgb, refl)[2]
        hh = h.max(0)
        line = ''.join('#' if hh[j] > BAR_H else lab[j] for j in range(0, len(e), 2))
        print(f'{s:8.1f} {line}')


# ------------------------------------------------------------------ inventory bands per row
def bands_at(doc, side, st):
    Z = sorted([z for z in doc['zones'] if z['side'] == side], key=lambda z: z['s0'])
    res = []
    for s in st:
        z = next((z for z in Z if z['s0'] <= s < z['s1']), None)
        if z is None:
            res.append([]); continue
        row = []
        for b in z['bands']:
            out = None if b['out'] == 'wall' else float(np.interp(s, [p[0] for p in b['out']], [p[1] for p in b['out']]))
            row.append((b['surface'], b['paint'], out))
        res.append(row)
    return res


def view(layout, s0, s1, e1=24.0, src='inv', sides='LR', e0=-1.0, tag='', zoom=1, sub=1):
    S = Strips(layout)
    P = inv_path(layout) if src == 'inv' else DATA / layout / 'runoff_seed.json'
    doc = json.load(open(P, encoding='utf-8')) if P.exists() else {'zones': []}
    panels = {}
    for side in sides:
        st, e, rgb, refl, h = S.window(side, s0, s1, e0, e1)
        nr, nc = len(st), len(e)
        hp = np.clip(h / 1.5, 0, 1)
        himg = np.stack([hp * 255, hp * 200 * (h < BAR_H), hp * 200 * (h < BAR_H)], -1)
        himg[h > BAR_H] = (230, 40, 40)
        bimg = np.zeros((nr, nc, 3)); bimg[:] = (30, 30, 30)
        for i, row in enumerate(bands_at(doc, side, st)):
            inner = 0.0
            for surf, paint, out in row:
                o = e1 + 1 if out is None else out
                m = (e >= inner) & (e < o)
                bimg[i, m] = PAINT_RGB[paint] if paint else SURF_RGB[surf]
                inner = max(inner, o)
        rs = np.clip((refl.astype(float) - 70) / 160 * 255, 0, 255); rs[refl == 0] = 0
        ims = [rgb.astype(float), np.repeat(rs[..., None], 3, -1), himg, bimg]
        # band boundaries on the photo panels
        for i, row in enumerate(bands_at(doc, side, st)):
            for surf, paint, out in row:
                if out is not None and e0 <= out <= e1:
                    j = int(round((out - e0) / 0.25))
                    for k in (0, 1, 2):
                        ims[k][i, min(j, nc - 1)] = (255, 0, 255)
        for k in range(4):
            a = ims[k]
            for j, ee in enumerate(e):
                if abs(ee % 5) < 1e-6:
                    a[:, j] = a[:, j] * 0.6 + (200 if abs(ee % 10) < 1e-6 else 90) * 0.4
            a[(np.round(st) % 10 == 0) & (np.abs(st - np.round(st)) < 0.01)] *= 0.7
            if zoom > 1:
                a = np.repeat(a, zoom, 1)
            ims[k] = a[:, ::-1] if side == 'L' else a
        panels[side] = ims
    gap = np.full((len(st), 3, 3), 255.0)
    if 'L' in panels:
        seq = [panels['L'][3], panels['L'][2], panels['L'][1], panels['L'][0]]
    else:
        seq = []
    if 'R' in panels:
        seq += [panels['R'][0], panels['R'][1], panels['R'][2], panels['R'][3]]
    parts = []
    for i, a in enumerate(seq):
        parts.append(a)
        parts.append(gap if i != len(seq) // 2 - 1 else np.full((len(st), 12, 3), (0, 0, 255.0)))
    img = np.concatenate(parts[:-1], 1)[::-1]
    if sub > 1:
        img = img[::sub]
    lab = np.full((img.shape[0], 34, 3), 255.0)
    img = np.concatenate([lab, img], 1)
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    dr = ImageDraw.Draw(im)
    for s in np.arange(np.ceil(s0 / 50) * 50, s1 + 1e-9, 50 * sub):
        y = img.shape[0] - 1 - int(round((s - s0) / 0.5 / sub))
        dr.text((1, max(0, y - 5)), str(int(s)), fill=(0, 0, 0))
    out = DATA / layout / 'review' / 'runoff' / f'rv_{int(s0)}_{int(s1)}{tag}.png'
    out.parent.mkdir(parents=True, exist_ok=True)
    im.save(out)
    print(out)


# ------------------------------------------------------------------ seed (classifier) and build (hand table)
def smooth_line(ss, ee, med=21, sm=6):
    ee = median_filter(ee, size=min(med, len(ee) | 1), mode='nearest')
    return uniform_filter1d(ee, size=max(1, min(sm, len(ee))), mode='nearest')


def thin(ss, ee, tol=0.08):
    import runoff_inventory as RI
    pts = RI._thin(np.column_stack([ss, ee]), tol)
    return [[round(float(s), 1), round(float(e), 2)] for s, e in pts]


def measure(S, side, s0, s1, kind, lo, hi, med=21, sm=6, flight='2023'):
    """Per 0.5 m row: the outer end of the run of cells (from lo) that are of class `kind` (letters), searched in
    [lo, hi]; smoothed; thinned. kind may be e.g. 'PWRY' (paved incl. paint)."""
    st, e, rgb, refl, h = S.window(side, s0, s1, -1, max(hi + 1, 2))
    lab = classify(rgb, refl)
    if flight == '2025lidar':
        # reflectance only: dark = asphalt
        lab = np.where(refl < 95, 'P', 'V'); lab[refl == 0] = '.'
    ok = np.isin(lab, list(kind + '.'))
    from scipy.ndimage import binary_closing
    ok = binary_closing(ok, structure=np.ones((3, 3)))
    ee = np.full(len(st), np.nan)
    j0 = int(np.searchsorted(e, lo))
    jh = int(np.searchsorted(e, hi))
    for i in range(len(st)):
        j = j0
        while j < min(jh, len(e) - 1) and ok[i, j]:
            j += 1
        ee[i] = e[j]
    ee = smooth_line(st, ee, med, sm)
    return thin(st, ee)


def build(layout):
    import importlib
    import runoff_inventory as RI
    H = importlib.import_module('nurburgring_runoff_hand')
    S = Strips(layout)
    zones = H.zones(layout, S)
    for z in zones:
        assert z['bands'][-1]['out'] == 'wall', z['id']
        assert z['checked'] and not z['checked'].startswith('draft'), z['id']
    zones.sort(key=lambda z: (z['side'], z['s0']))
    doc = {'about': H.ABOUT[layout], 'zones': zones}
    RI.check(doc, layout, n=S.n)
    inv_path(layout).write_text(json.dumps(doc, indent=1, ensure_ascii=False) + '\n', encoding='utf-8', newline='\n')
    print('written', inv_path(layout), {s: sum(1 for z in zones if z['side'] == s) for s in 'LR'})


# ------------------------------------------------------------------ automatic draft (read by eye afterwards)
CODE = {0: ('grass', None), 1: ('paved', None), 2: ('gravel', None)}
REFL_ASPH = 178          # LiDAR reflectance grey below this = asphalt/concrete (asphalt 85-130, paint/grass 160-220)


def cell_class(rgb, refl):
    """0 grass, 1 paved, 2 gravel per cell. Lit photo: green = grass, beige = gravel, grey = paved (concrete and paint
    read bright in the LiDAR too); dark asphalt in the LiDAR is paved whatever the photo. Shadow: the LiDAR decides."""
    f = rgb.astype(float)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    v = f.max(-1); sat = (v - f.min(-1)) / np.maximum(v, 1)
    lit = v > 70
    veg = (g > r + 3) & (g >= b - 2)
    grav = (r > b + 22) & (r >= g - 2) & (v > 110) & (sat > 0.12) & (sat < 0.5)
    c = np.zeros(r.shape, np.int8)
    c[lit & ~veg & (sat < 0.14) & (refl < 190)] = 1                          # grey photo, LiDAR not grass-bright
    c[lit & grav & ~veg] = 2
    c[lit & ~veg & (sat < 0.14) & (v > 170) & (refl >= 195)] = 2          # pale crushed stone: bright in both
    c[(refl > 0) & (refl < REFL_ASPH)] = 1
    c[~lit & (refl >= REFL_ASPH)] = 0
    return c


def _run_end(ok, e, start_max):
    """Per row: the outer end (m) of the run of True cells that starts at e <= start_max; 0 where none."""
    nr, nc = ok.shape
    jmax = int(np.searchsorted(e, start_max, 'right'))
    first = np.argmax(ok[:, :jmax], 1)
    has = ok[:, :jmax].any(1)
    out = np.zeros(nr)
    for i in np.flatnonzero(has):
        j = first[i]
        k = j + int(np.argmin(ok[i, j:])) if not ok[i, j:].all() else nc
        out[i] = e[k - 1] + 0.125
    return out


def per_row(S, side, e1=30.0):
    """Per 0.5 m row: paved extent (LiDAR dark asphalt run from the line, or lit grey concrete), gravel extent after
    it (DOP beige), barrier (first DOM1 object > 0.3 m)."""
    from scipy.ndimage import median_filter as mf, binary_closing
    out = {k: [] for k in ('pav', 'grv', 'bar')}
    for a in range(0, S.n, 500):
        st, e, rgb, refl, h = S.window(side, a, min(a + 500, S.n) - 0.5, 0.25, e1)
        c = cell_class(rgb, refl)
        c = mf(c, size=(7, 3), mode='nearest')
        dark = binary_closing((c == 1), structure=np.ones((1, 3)))
        pav = _run_end(dark, e, 1.0)
        grv = np.zeros(len(st))
        g = c == 2
        for i in range(len(st)):
            j = int(np.searchsorted(e, pav[i] + 1e-6))
            if j < len(e) and g[i, j:j + 4].any():
                k = j + int(np.argmax(g[i, j:j + 4]))
                kk = k + (int(np.argmin(g[i, k:])) if not g[i, k:].all() else len(e) - k)
                grv[i] = e[kk - 1] + 0.125
        hb = mf((h > 0.3).astype(np.int8), size=(9, 1), mode='nearest')
        bar = np.where(hb.any(1), e[np.argmax(hb, 1)], e1)
        out['pav'].append(pav); out['grv'].append(grv); out['bar'].append(bar)
    return {k: np.concatenate(v) for k, v in out.items()}


def draft(layout, sides="LR", min_zone=25.0, min_pav=1.3, min_grv=1.5, e1=30.0):
    from scipy.ndimage import median_filter as mf
    S = Strips(layout)
    n = S.n
    zones = []
    for side in sides:
        R = per_row(S, side, e1)
        bar = mf(R['bar'], size=21, mode='nearest')
        pav = np.minimum(mf(R['pav'], size=21, mode='nearest'), bar)
        grv = np.minimum(mf(R['grv'], size=21, mode='nearest'), bar)
        cat = (pav >= min_pav).astype(int) + 2 * ((grv - np.maximum(pav, 0.25)) >= min_grv)
        cat = mf(cat, size=61, mode="nearest")
        nr = len(cat)
        st = np.arange(nr) * 0.5
        cut = [0] + [i for i in range(1, nr) if cat[i] != cat[i - 1]] + [nr]
        spans = []
        for a, b in zip(cut, cut[1:]):
            if spans and (b - a) * 0.5 < min_zone:
                spans[-1][1] = b
            else:
                spans.append([a, b])
        bounds = sorted(set([0] + [int(round(st[a])) for a, _ in spans[1:]] + [n]))
        for a, b in zip(bounds, bounds[1:]):
            ra, rb = a * 2, min(b * 2, nr)
            k = int(np.bincount(cat[ra:rb]).argmax())
            rr = np.arange(ra, rb)
            line = lambda x: thin(st[rr], smooth_line(st[rr], x[rr], 21, 6), 0.1)
            bands = []
            if k & 1:
                bands.append(('paved', line(pav)))
            if k & 2:
                bands.append(('gravel', line(np.maximum(grv, pav))))
            bands.append(('grass', 'wall'))
            if k == 1 and np.median(bar[rr] - pav[rr]) < 0.75:
                bands = [('paved', 'wall')]
            if k & 2 and np.median(bar[rr] - grv[rr]) < 0.75:
                bands = bands[:-2] + [('gravel', 'wall')]
            zones.append({'id': f'{side}{a}', 'side': side, 's0': float(a), 's1': float(b),
                          'bands': [{'surface': s_, 'paint': None, 'out': o} for s_, o in bands],
                          'checked': 'draft: classifier, not checked'})
    doc = {'about': 'draft', 'zones': zones}
    P = DATA / layout / 'runoff_seed.json'
    P.write_text(json.dumps(doc, indent=1) + '\n', encoding='utf-8', newline='\n')
    np.savez_compressed(DATA / layout / 'runoff_rows.npz', **{f'{k}{side}': v for side in sides for k, v in per_row(S, side).items()}) if False else None
    print('draft', P, {s: sum(1 for z in zones if z['side'] == s) for s in 'LR'})


if __name__ == '__main__':
    a = sys.argv[1:]
    kw = dict(x.split('=', 1) for x in a if '=' in x)
    p = [x for x in a if '=' not in x]
    if p[0] == 'cache':
        cache(p[1])
    elif p[0] == 'view':
        view(p[1], float(p[2]), float(p[3]), float(kw.get('e1', 24)), kw.get('src', 'inv'), kw.get('sides', 'LR'),
             tag=kw.get('tag', ''), zoom=int(kw.get('zoom', 1)), sub=int(kw.get('sub', 1)))
    elif p[0] == 'chars':
        chars(p[1], p[2], float(p[3]), float(p[4]), float(kw.get('ds', 5)), float(kw.get('e1', 20)))
    elif p[0] == 'build':
        build(p[1])
    elif p[0] == 'draft':
        draft(p[1], kw.get('sides', 'LR'), e1=float(kw.get('e1', 30)))
