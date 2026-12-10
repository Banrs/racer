"""Circuit de la Sarthe run-off inventory helper (anchors/sarthe_runoff_inventory.json, format in runoff_inventory.py):
review views of the lap strips with the inventory's band boundaries drawn on them, and a per-row classifier used to
draft boundaries that are then read by eye and corrected.

    python sarthe_runoff_seed.py view <L|R> <s0> <s1> [e1=25] [--ax 2] [--lx 8] [--e0 -1] [--tag x]
        -> SURVEY_DATA/sarthe/review/runoff/rv_<side>_<s0>_<s1>[_tag].png
        Panels (travel up the page, e to the right from the white-line centre, grid 1 m / 10 m, labels 5 m / 50 m):
        2025 RGB | 2022 RGB | 2025 NDVI (grey: paved/gravel ~0, green: vegetation) | LiDAR object height (sL - tL,
        0..1 m grey, > 1 m red) | the inventory's bands (grey paved, paint colour over it, beige gravel, green grass;
        hatched past the last explicit band = 'wall'). Each explicit band boundary is drawn on the photo panels.
    python sarthe_runoff_seed.py chars <L|R> <s0> <s1> [ds=5] [e1=20]
        one line per station: per 0.25 m cell the classifier's letter for 2025 / 2022 and the object height
        ('#' > 0.3 m), for reading boundaries with numbers.
    python sarthe_runoff_seed.py prof <L|R> <s> [e1=20]
        per cell at one station (2 m mean along s): RGB 2025, RGB 2022, NDVI, height.

Data: strips_lap.npz (SURVEY_DATA/sarthe). Set RUNOFF_CACHE to a directory of the npz's arrays saved as .npy files
(np.save per key) to memory-map them instead of decompressing on every call.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from common import DATA

HERE = Path(__file__).parent
CIRCUIT = 'sarthe'
INV = HERE / 'anchors' / f'{CIRCUIT}_runoff_inventory.json'
SURF_RGB = {'paved': (105, 105, 110), 'gravel': (215, 195, 140), 'grass': (60, 140, 50)}
PAINT_RGB = {'white': (245, 245, 245), 'red': (200, 30, 25), 'yellow': (240, 200, 0), 'green': (20, 120, 80),
             'blue': (20, 60, 160), 'lightBlue': (110, 170, 230)}
LINE_RGB = [(255, 0, 255), (0, 255, 255), (255, 255, 0), (255, 140, 0), (120, 255, 120), (255, 80, 80)]


class Strips:
    def __init__(self):
        cache = os.environ.get('RUNOFF_CACHE')
        if cache and Path(cache, 's.npy').exists():
            self._get = lambda k: np.load(Path(cache, k + '.npy'), mmap_mode='r')
        else:
            Z = np.load(DATA / CIRCUIT / 'strips_lap.npz')
            self._get = lambda k: Z[k]
        self.s = np.asarray(self._get('s')); self.e = np.asarray(self._get('e'))
        self.n = len(np.load(DATA / CIRCUIT / 'lap.npz')['centre'])
        self._c = {}

    def __getitem__(self, k):
        if k not in self._c:
            self._c[k] = self._get(k)
        return self._c[k]

    def rows(self, s0, s1):
        """Row indices for lap stations s0..s1 (s may pass the lap length: wraps)."""
        st = np.arange(s0, s1 + 1e-9, 0.5)
        return st, np.round((st % self.n) / 0.5).astype(int) % len(self.s)

    def window(self, side, s0, s1, e0, e1):
        st, r = self.rows(s0, s1)
        c = np.flatnonzero((self.e >= e0 - 1e-9) & (self.e <= e1 + 1e-9))
        g = lambda k: np.asarray(self[k + side][r][:, c])
        o25, o22, ir = g('2025'), g('2022'), g('2025ir').astype(float)
        ndvi = (ir[..., 0] - ir[..., 1]) / np.maximum(ir[..., 0] + ir[..., 1], 1)
        h = np.nan_to_num(g('s') - g('t'))
        return st, self.e[c], o25, o22, ndvi, h


def load_inv(src=None):
    P = {'seed': DATA / CIRCUIT / 'runoff_seed.json', 'inv': INV}.get(src) if src else (INV if INV.exists() else DATA / CIRCUIT / 'runoff_seed.json')
    return json.load(open(P, encoding='utf-8')) if P and P.exists() else {'zones': []}


def bands_at(doc, side, st, n):
    """Per station: list of (surface, paint, out or None for wall) of the zone covering it."""
    Z = sorted([z for z in doc['zones'] if z['side'] == side], key=lambda z: z['s0'])
    res = []
    for s in st:
        hit = None
        for z in Z:
            for sh in (0, n, -n):
                if z['s0'] <= s + sh < z['s1']:
                    hit = (z, s + sh)
            if hit:
                break
        if not hit:
            res.append(None); continue
        z, ss = hit
        bl = []
        for b in z['bands']:
            if b['out'] == 'wall':
                bl.append((b['surface'], b['paint'], None))
            else:
                p = np.asarray(b['out'], float)
                bl.append((b['surface'], b['paint'], float(np.interp(ss, p[:, 0], p[:, 1]))))
        res.append((z['id'], bl))
    return res


def ndvi_rgb(v):
    a = np.clip((v + 0.1) / 0.7, 0, 1)
    g = (40 + 180 * a).astype(np.uint8)
    out = np.stack([g, g, g], -1)
    veg = v > 0.2
    out[veg] = np.stack([(30 + 0 * a[veg]), (80 + 175 * a[veg]), (30 + 0 * a[veg])], -1).astype(np.uint8)
    return out


def view(side, s0, s1, e1=25.0, e0=-1.0, AX=2, LX=8, tag='', src=None, pansel='01234'):
    S = Strips()
    st, e, o25, o22, ndvi, h = S.window(side, s0, s1, e0, e1)
    doc = load_inv(src)
    B = bands_at(doc, side, st, S.n)
    de = 0.25
    # band panel
    bp = np.zeros(o25.shape, np.uint8) + 30
    for i, b in enumerate(B):
        if b is None:
            continue
        inner = 0.0
        for j, (sf, pt, out) in enumerate(b[1]):
            hi = e1 + 1 if out is None else out
            m = (e + de / 2 > inner) & (e - de / 2 < hi) & (e >= 0)
            col = PAINT_RGB[pt] if (sf == 'paved' and pt) else SURF_RGB[sf]
            bp[i, m] = col
            if out is None:
                bp[i, m & ((np.arange(len(e)) + i // 2) % 6 == 0)] = (0, 0, 0)
            inner = max(inner, hi)
    hv = (np.clip(h, 0, 1) * 255).astype(np.uint8)
    hv = np.stack([hv, hv, hv], -1); hv[h > 1] = (255, 60, 60)
    panels = [o25, o22, ndvi_rgb(ndvi), hv, bp]
    names = ['2025', '2022', 'NDVI 2025', 'object h', 'inventory']
    sel = [int(c) for c in pansel]
    panels = [panels[k] for k in sel]; names = [names[k] for k in sel]
    up = lambda a: np.repeat(np.repeat(a, AX // 2, 0) if AX >= 2 else a[::2], LX // 4, 1)[::-1]
    P = [up(p) for p in panels]
    Hh, W = P[0].shape[:2]
    gap, top, left = 34, 28, 44
    canvas = np.zeros((Hh + top + 4, left + len(P) * (W + gap), 3), np.uint8)
    x0s = [left + k * (W + gap) for k in range(len(P))]
    for x0, p in zip(x0s, P):
        canvas[top:top + Hh, x0:x0 + W] = p
    im = Image.fromarray(canvas); dr = ImageDraw.Draw(im)
    py = AX / 2 if AX >= 2 else 0.5            # px per row (0.5 m)
    if AX < 2:
        Hh = P[0].shape[0]
    ypix = lambda s: top + Hh - ((s - st[0]) / 0.5 + 0.5) * py
    xpix = lambda x0, ee: x0 + (ee - e[0] + de / 2) * LX
    for k, x0 in enumerate(x0s):
        dr.text((x0, 2), names[k], fill=(255, 255, 255))
        for m in range(int(np.ceil(e[0])), int(np.floor(e[-1])) + 1):
            x = int(xpix(x0, m)); col = (0, 255, 255) if m == 0 else (255, 255, 0) if m % 5 == 0 else (80, 80, 40)
            for y in range(top, top + Hh, 2 if m % 5 == 0 else 5):
                im.putpixel((x, y), col)
            if m % 5 == 0:
                dr.text((x - 5, 14), str(m), fill=col)
        for sv in range(int(np.ceil(st[0] / 10) * 10), int(st[-1]) + 1, 10):
            y = int(ypix(sv))
            col = (255, 128, 0) if sv % 50 == 0 else (110, 70, 30)
            for x in range(int(x0), int(x0 + W), 3 if sv % 50 == 0 else 6):
                im.putpixel((x, y), col)
            if k == 0 and sv % (50 if AX < 4 else 10) == 0:
                dr.text((2, y - 6), str(sv), fill=(255, 160, 0))
        if names[k] != 'inventory':
            # band boundaries
            nb = max((len(b[1]) for b in B if b), default=0)
            for j in range(nb):
                pts = []
                for i, b in enumerate(B):
                    if b and j < len(b[1]) and b[1][j][2] is not None:
                        pts.append((xpix(x0, b[1][j][2]) - LX * de / 2, ypix(st[i])))
                    else:
                        if len(pts) > 1:
                            dr.line(pts, fill=LINE_RGB[j % len(LINE_RGB)], width=2)
                        pts = []
                if len(pts) > 1:
                    dr.line(pts, fill=LINE_RGB[j % len(LINE_RGB)], width=2)
    # zone starts
    last = None
    for i, b in enumerate(B):
        zid = b[0] if b else None
        if zid != last and zid is not None:
            y = int(ypix(st[i]))
            dr.line([(x0s[-1], y), (x0s[-1] + W, y)], fill=(255, 0, 255), width=1)
            dr.text((x0s[-1] + 2, y - 11), zid, fill=(255, 0, 255))
        last = zid
    out = DATA / CIRCUIT / 'review' / 'runoff' / f'rv_{side}_{int(s0)}_{int(s1)}{"_" + tag if tag else ""}.png'
    out.parent.mkdir(parents=True, exist_ok=True)
    im.save(out)
    return out


# ------------------------------------------------------------------------------------------------ classifier
def classify(rgb, ndvi=None):
    """Per cell letter (rough colour rules, for reading only): ',' vegetation, '#' dark asphalt, '=' light
    asphalt/concrete, ':' gravel/sand (beige), 'r' red-brown surfacing, 'W' white, 'R' red, 'Y' yellow, 'G' green
    paint, 'b' light blue, 'B' blue, '.' deep shadow. With ndvi (2025 colour-infrared), vegetation is NDVI-led."""
    a = rgb.astype(float)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    mx, mn = a.max(-1), a.min(-1)
    lum = a.mean(-1)
    sat = (mx - mn) / np.maximum(mx, 1)
    warm = ((r + g) / 2 - b) / np.maximum(lum, 1)
    out = np.full(r.shape, '#', '<U1')
    out[lum >= 140] = '='
    out[(warm > 0.1) & (lum >= 110)] = ':'
    out[(r > g * 1.1) & (r > b * 1.2) & (sat > 0.15)] = 'r'
    if ndvi is not None:
        veg = (ndvi > 0.12) | ((ndvi > -0.02) & (warm > 0.06))
    else:
        veg = ((g > r * 1.02) & (g > b * 1.05) & (sat > 0.1)) | ((warm > 0.12) & (lum < 110))
    out[veg] = ','
    out[lum < 50] = '.'
    out[(b > r * 1.25) & (b > g * 1.02) & (sat > 0.25) & (lum > 80)] = 'B'
    out[(b > r * 1.25) & (g > r * 1.25) & (lum > 120) & (sat > 0.25)] = 'b'
    gp = (g > r * 1.25) & (g > b * 1.03) & (sat > 0.2)
    out[gp & ((ndvi < 0.05) if ndvi is not None else (lum > 90))] = 'G'
    out[(sat > 0.45) & (r > g * 1.5) & (r > b * 1.5) & (lum > 50)] = 'R'
    out[(sat > 0.45) & (r > 140) & (g > 110) & (b < 0.6 * g)] = 'Y'
    out[(lum > 200) & (sat < 0.15)] = 'W'
    out[(lum > 195) & (warm > 0.08)] = 'y'
    return out


# ------------------------------------------------------------------------------------------------ seed
LETTER = {',': 'grass', ':': 'gravel', '#': 'paved', '=': 'paved', 'r': 'paved', 'W': 'white', 'R': 'red',
          'Y': 'yellow', 'G': 'green', 'B': 'blue', 'b': 'lightBlue', '.': None}
CLS = ['unk', 'grass', 'gravel', 'paved', 'white', 'red', 'yellow', 'green', 'blue', 'lightBlue', 'obj']
CI = {c: i for i, c in enumerate(CLS)}
SEED = DATA / CIRCUIT / 'runoff_seed.json'
MIN_BAND = 0.75     # m: thinner runs in a row go to their neighbours
MIN_ZONE = 15.0     # m: shorter stretches of one band sequence join the zone before
E_START = 0.25      # m: first cell used (the white line's outer half lies inside)


def to_band(c):
    """class name -> (surface, paint)"""
    if c in ('grass', 'gravel'):
        return c, None
    if c == 'paved':
        return 'paved', None
    return 'paved', c


def labels(S, side, r0, r1):
    """Per cell class index for rows r0..r1: 2025 (NDVI-led vegetation), 2022 where 2025 is deep shadow, kerb
    colours near the edge filled from outside, LiDAR objects (0.45 m+, not tall vegetation) as 'obj'."""
    e = S.e
    o25 = np.asarray(S['2025' + side][r0:r1]); o22 = np.asarray(S['2022' + side][r0:r1])
    ir = np.asarray(S['2025ir' + side][r0:r1]).astype(np.float32)
    ndvi = (ir[..., 0] - ir[..., 1]) / np.maximum(ir[..., 0] + ir[..., 1], 1)
    h = np.nan_to_num(np.asarray(S['s' + side][r0:r1]) - np.asarray(S['t' + side][r0:r1]))
    look = {k: CI[v] if v else 0 for k, v in LETTER.items()}
    f = np.vectorize(lambda ch: look[ch], otypes=[np.int8])
    L25 = f(classify(o25, ndvi)); L22 = f(classify(o22))
    lab = np.where(L25 == 0, L22, L25)
    obj = (h > 0.45) & ~((h > 2.5) & (ndvi > 0.15))
    lab[obj] = CI['obj']
    near = e < 2.5
    kerb = near[None, :] & ((lab == CI['yellow']) | (lab == CI['blue']) | (lab == CI['red']))
    lab[kerb] = 0
    return lab


def mode_filter(lab, size=(5, 3)):
    from scipy.ndimage import uniform_filter
    best = np.zeros(lab.shape, np.float32) - 1; out = np.zeros_like(lab)
    for c in range(1, len(CLS)):
        m = uniform_filter((lab == c).astype(np.float32), size, mode='nearest')
        w = m > best
        out[w] = c; best[w] = m[w]
    out[best <= 0] = 0
    return out


def row_seq(lab_row, e):
    """(sequence of class indices, their outer ends) from E_START to the first object (barrier)."""
    c0 = int(np.searchsorted(e, E_START - 1e-6))
    cells = lab_row[c0:]
    ee = e[c0:]
    stop = len(cells)
    ob = np.flatnonzero(cells == CI['obj'])
    if len(ob):
        stop = ob[0]
    seq, end = [], []
    last = 0
    for j in range(stop):
        c = int(cells[j])
        if c == 0:
            c = last
        if c == 0:
            continue
        if not seq or seq[-1] != c:
            seq.append(c); end.append(0.0)
        end[-1] = ee[j] + 0.125
        last = c
    if not seq:
        return (CI['grass'],), [ee[stop - 1] + 0.125 if stop else E_START]
    ks, ke, prev = [], [], E_START - 0.125
    for c, en in zip(seq, end):
        if en - prev < MIN_BAND and ks:
            ke[-1] = en
        elif ks and ks[-1] == c:
            ke[-1] = en
        else:
            ks.append(c); ke.append(en)
        prev = en
    # merge equal neighbours left by the thinning
    s2, e2 = [], []
    for c, en in zip(ks, ke):
        if s2 and s2[-1] == c:
            e2[-1] = en
        else:
            s2.append(c); e2.append(en)
    return tuple(s2), e2


def snap_edge(F, x0, e, w=0.75, k=3):
    """Per row, the cell edge within x0 +- w with the largest step of the feature stack F (rows, cols, ch):
    mean of k cells outside minus k cells inside. Returns (position, step size)."""
    n, m, _ = F.shape
    pos = np.full(n, np.nan); amp = np.zeros(n)
    for i in range(n):
        if not np.isfinite(x0[i]):
            continue
        lo = max(k, int(np.searchsorted(e, x0[i] - w))); hi = min(m - k, int(np.searchsorted(e, x0[i] + w)) + 1)
        if hi <= lo:
            continue
        best, bj = -1, lo
        for j in range(lo, hi):
            d = np.linalg.norm(F[i, j:j + k].mean(0) - F[i, j - k:j].mean(0))
            if d > best:
                best, bj = d, j
        pos[i] = e[bj] - 0.125; amp[i] = best
    return pos, amp


def features(S, side, r0, r1, flight='2025'):
    from scipy.ndimage import uniform_filter1d
    o = np.asarray(S[flight + side][r0:r1]).astype(np.float32) / 255
    F = [o]
    if flight == '2025':
        ir = np.asarray(S['2025ir' + side][r0:r1]).astype(np.float32)
        nd = (ir[..., 0] - ir[..., 1]) / np.maximum(ir[..., 0] + ir[..., 1], 1)
        F.append(nd[..., None])
    F = np.concatenate(F, -1)
    return uniform_filter1d(F, 5, axis=0, mode='nearest')


def smooth_line(ss, ee, sigma_rows=3, med=11):
    from scipy.ndimage import median_filter, gaussian_filter1d
    ok = np.isfinite(ee)
    if ok.sum() < 2:
        return np.full(len(ss), np.nanmedian(ee) if ok.any() else E_START)
    ee = np.interp(ss, ss[ok], ee[ok])
    ee = median_filter(ee, size=min(med, len(ee) | 1), mode='nearest')
    return gaussian_filter1d(ee, sigma_rows, mode='nearest')


def thin_out(ss, ee, tol=0.08):
    import runoff_inventory as INV
    pts = INV._thin(np.column_stack([ss, ee]), tol)
    out = [[round(float(s), 1), round(float(x), 2)] for s, x in pts]
    return out


def seed(sides='LR'):
    S = Strips()
    e = S.e
    old = json.load(open(SEED, encoding='utf-8')) if SEED.exists() else {'zones': []}
    zones = [z for z in old['zones'] if z['side'] not in sides]
    N = len(S.s)
    for side in sides:
        lab = np.zeros((N, len(e)), np.int8)
        for r0 in range(0, N, 3000):
            lab[r0:r0 + 3000] = labels(S, side, r0, min(N, r0 + 3000))
        lab = mode_filter(lab)
        seqs, ends = [], []
        for i in range(N):
            q, en = row_seq(lab[i], e)
            seqs.append(q); ends.append(en)
        # stretches at whole metres: the sequence of each metre = that of its first row
        n = S.n
        mseq = [seqs[2 * i] for i in range(n)]
        cut = [0] + [i for i in range(1, n) if mseq[i] != mseq[i - 1]] + [n]
        spans = []
        for a, b in zip(cut, cut[1:]):
            if spans and b - a < MIN_ZONE:
                spans[-1][1] = b
            else:
                spans.append([a, b])
        if len(spans) > 1 and spans[0][1] - spans[0][0] < MIN_ZONE:
            spans[1][0] = spans[0][0]; spans.pop(0)
        F25 = features(S, side, 0, N)
        for a, b in spans:
            rows = np.arange(2 * a, 2 * b)
            q = max(set(seqs[i] for i in rows), key=lambda x: sum(1 for i in rows if seqs[i] == x))
            ss = rows * 0.5
            bands = []
            for j, c in enumerate(q):
                sf, pt = to_band(CLS[c])
                if j == len(q) - 1:
                    bands.append({'surface': sf, 'paint': pt, 'out': 'wall'}); continue
                x0 = np.array([ends[i][j] if seqs[i] == q else np.nan for i in rows])
                x0 = smooth_line(ss, x0, sigma_rows=1, med=9)
                pos, amp = snap_edge(F25[rows], x0, e)
                pos[np.abs(pos - x0) > 0.7] = np.nan
                xs = smooth_line(ss, pos, sigma_rows=3, med=11)
                bands.append({'surface': sf, 'paint': pt, 'out': thin_out(ss, xs)})
            zones.append({'id': f'{side}{a}', 'side': side, 's0': float(a), 's1': float(b), 'bands': bands,
                          'checked': 'seed: classifier, not checked'})
        print(side, 'zones', sum(1 for z in zones if z['side'] == side), flush=True)
    zones.sort(key=lambda z: (z['side'], z['s0']))
    SEED.write_text(json.dumps({'zones': zones}, indent=0) + '\n', encoding='utf-8', newline='\n')


# ------------------------------------------------------------------------------------------------ hand build
PAINTS = ('white', 'red', 'yellow', 'green', 'blue', 'lightBlue')


def two_seg(F, lo, hi, minseg=2):
    """Per row, the cell edge in columns lo..hi (per-row arrays) that best splits F (rows, cols, ch) into two
    constant segments (least squares). Returns (column of the first outer cell or -1, step size)."""
    n = F.shape[0]
    pos = np.full(n, -1); amp = np.zeros(n)
    for i in range(n):
        a, b = int(lo[i]), int(hi[i])
        if b - a < 2 * minseg + 1:
            continue
        x = F[i, a:b]
        c1 = np.cumsum(x, 0); c2 = np.cumsum((x * x).sum(-1))
        m = len(x); k = np.arange(minseg, m - minseg + 1)
        sl, sr = c1[k - 1], c1[-1] - c1[k - 1]
        cost = c2[-1] - (sl * sl).sum(-1) / k - (sr * sr).sum(-1) / (m - k)
        j = int(np.argmin(cost))
        pos[i] = a + k[j]
        amp[i] = float(np.linalg.norm(sl[j] / k[j] - sr[j] / (m - k[j])))
    return pos, amp


def _curve(spec, ss):
    if isinstance(spec, (int, float)):
        return np.full(len(ss), float(spec))
    p = np.asarray(spec, float)
    return np.interp(ss, p[:, 0], p[:, 1])


def measure(S, side, rows, ss, g, w, flight, minamp, feat='all', lo=None, hi=None, split=None, snap=True, mask=False):
    """Per row: the boundary position (m) found by two_seg in g - w .. g + w (or lo .. hi) on the feature stack:
    'all' RGB (+ 2 NDVI for 2025), 'ndvi' NDVI for 2025 / warmth and saturation for 2022, 'rgb' RGB only,
    'lum' luminance only. NaN where the step is under minamp."""
    from scipy.ndimage import uniform_filter1d
    e = S.e
    r = rows % len(S.s)
    o = np.asarray(S[flight + side][r]).astype(np.float32) / 255
    nd = None
    if flight == '2025':
        ir = np.asarray(S['2025ir' + side][r]).astype(np.float32)
        nd = ((ir[..., 0] - ir[..., 1]) / np.maximum(ir[..., 0] + ir[..., 1], 1))[..., None]
    if feat == 'ndvi':
        if nd is not None:
            F = 2 * nd
        else:
            lum = o.mean(-1, keepdims=True)
            warm = ((o[..., :1] + o[..., 1:2]) / 2 - o[..., 2:]) / np.maximum(lum, 0.02)
            sat = (o.max(-1, keepdims=True) - o.min(-1, keepdims=True)) / np.maximum(o.max(-1, keepdims=True), 0.02)
            F = np.concatenate([warm, sat], -1)
    elif feat == 'veg':
        lum = o.mean(-1, keepdims=True)
        F = 2 * np.maximum(o[..., 1:2] - o[..., 2:], (o[..., :1] + o[..., 1:2]) / 2 - o[..., 2:]) / np.maximum(lum, 0.02)
    elif feat == 'lum':
        F = o.mean(-1, keepdims=True)
    elif feat == 'rgb' or nd is None:
        F = o
    else:
        F = np.concatenate([o, 2 * nd], -1)
    F = uniform_filter1d(F, 5, axis=0, mode='nearest')
    lo = np.searchsorted(e, g - w if lo is None else lo); hi = np.searchsorted(e, g + w if hi is None else hi) + 1
    if split:
        # class split first: inner letters left, outer letters right, then the colour step within +- 0.5 m
        L = classify((o * 255).astype(np.uint8), nd[..., 0] if nd is not None else None)
        ind = np.isin(L, list(split[0])).astype(np.float32) - np.isin(L, list(split[1])).astype(np.float32)
        ind = uniform_filter1d(ind, 5, axis=0, mode='nearest')
        cpos = np.full(len(r), -1)
        for i in range(len(r)):
            a, b = int(lo[i]), int(hi[i])
            if b - a < 3:
                continue
            seg = ind[i, a:b]
            # score(k) = sum(seg[:k]) - sum(seg[k:]) = 2 cumsum[k] - total
            cs = np.concatenate([[0], np.cumsum(seg)]); sc = 2 * cs - cs[-1]
            k = int(np.argmax(sc[1:-1])) + 1
            cpos[i] = a + k
        if snap:
            lo = np.where(cpos > 0, cpos - 4, lo); hi = np.where(cpos > 0, cpos + 4, hi)
        else:
            x = np.where(cpos > 0, e[np.maximum(cpos, 0)] - 0.125, np.nan)
            return x, np.ones(len(r))
    c, amp = two_seg(F, lo, hi)
    x = np.where(c > 0, e[np.maximum(c, 0)] - 0.125, np.nan)
    x[amp < minamp] = np.nan
    if mask:
        # rows where the boundary cannot be seen: tree canopy over it (LiDAR top > 2 m above ground) or deep shadow
        h = np.nan_to_num(np.asarray(S['s' + side][r]) - np.asarray(S['t' + side][r]))
        lum = o.mean(-1)
        idx = np.arange(len(e))[None, :]
        cols = (idx >= np.broadcast_to(lo, (len(r),))[:, None]) & (idx < np.broadcast_to(hi, (len(r),))[:, None])
        cov = np.where(cols, (h > 2.0), False).sum(1) / np.maximum(cols.sum(1), 1)
        dark = np.where(cols, lum < 0.22, False).sum(1) / np.maximum(cols.sum(1), 1)
        x[(cov > 0.1) | (dark > 0.3)] = np.nan
    return x, amp


def smooth_line2(ss, x, sm, med):
    from scipy.ndimage import median_filter, gaussian_filter1d
    ok = np.isfinite(x)
    if ok.sum() < 2:
        return None
    y = np.interp(ss, ss[ok], x[ok])
    if med > 1:
        y = median_filter(y, size=min(med, len(y) | 1 if len(y) % 2 == 0 else len(y)), mode='nearest')
    if sm > 0:
        y = gaussian_filter1d(y, sm, mode='nearest')
    return y


def reach_guide(S, side, rows, d):
    """Guide for a paved-to-verge boundary: per row the first e >= 0.6 m where at least 1 m of non-asphalt (2025
    NDVI > thr) begins, median over 41 rows (20 m), clipped to rmin..rmax."""
    from scipy.ndimage import uniform_filter1d, median_filter
    e = S.e
    r = rows % len(S.s)
    ir = np.asarray(S['2025ir' + side][r]).astype(np.float32)
    nd = (ir[..., 0] - ir[..., 1]) / np.maximum(ir[..., 0] + ir[..., 1], 1)
    non = uniform_filter1d((nd > d.get('thr', -0.12)).astype(np.float32), 5, axis=0) > 0.5
    run = uniform_filter1d(non.astype(np.float32), 4, axis=1, origin=-2) > 0.99
    run[:, e < 0.6] = False
    x = np.where(run.any(1), e[np.argmax(run, 1)] - 0.125, np.nan)
    x = np.clip(x, d.get('rmin', 1.0), d.get('rmax', 8.0))
    k = d.get('rmed', 41)
    x = median_filter(np.nan_to_num(x, nan=d.get('rmax', 8.0)), size=min(k, len(x) | 1 if len(x) % 2 == 0 else len(x)), mode='nearest')
    return x


def build_zone(S, H, log):
    side, s0, s1 = H['side'], H['s0'], H['s1']
    ss = np.arange(2 * s0, 2 * s1) * 0.5
    rows = np.round(ss / 0.5).astype(int)
    bands, stats = [], []
    prev = np.zeros(len(ss))
    for j, (cls, spec) in enumerate(H['bands']):
        sf, pt = ('paved', cls) if cls in PAINTS else (cls, None)
        if spec == 'wall':
            bands.append({'surface': sf, 'paint': pt, 'out': 'wall'}); continue
        if isinstance(spec, dict) and 'fix' in spec:
            out = np.maximum(_curve(spec['fix'], ss), prev); prev = out     # a band never ends inside the previous one
            bands.append({'surface': sf, 'paint': pt, 'out': thin_out(ss, out, 0.05)}); continue
        d = spec if isinstance(spec, dict) else {'g': spec}
        gg = d.get('g', 0.0)
        g = reach_guide(S, side, rows, d) if gg == 'reach' else _curve(gg if gg is not None else 0.0, ss)
        w = d.get('w', 0.75)
        lo = (prev + d.get('gap', 0.25) if isinstance(d.get('lo'), str) else _curve(d['lo'], ss)) if 'lo' in d else None
        hi = _curve(d['hi'], ss) if 'hi' in d else None
        ft = d.get('feat', 'all')
        f25, f22 = ft if isinstance(ft, tuple) else (ft, ft)
        sp, sn = d.get('split'), d.get('snap', True)
        mk = d.get('mask', False)
        x25, a25 = measure(S, side, rows, ss, g, w, '2025', d.get('amp', 0.03), f25, lo, hi, sp, sn, mk)
        x22, a22 = measure(S, side, rows, ss, g, w, '2022', d.get('amp', 0.03), f22, lo, hi, sp, sn, mk)
        src = d.get('use', '2025')
        if src == 'agree':
            # both flights, only where they agree (owner rule: never one source alone)
            x = np.where(np.abs(x25 - x22) <= d.get('tol', 0.5), (x25 + x22) / 2, np.nan)
        else:
            x = x25 if src == '2025' else x22 if src == '2022' else np.nanmean(np.stack([x25, x22]), 0)
        road = H.get('road', False)
        y = smooth_line2(ss, x, d.get('sm', 16 if road else 3), d.get('med', 41 if road else 11))
        if y is None:
            y = g; log.append(f"  {H['side']}{s0} band {j}: no edge found, guide kept")
        dd = np.abs(x22 - y); dd = dd[np.isfinite(dd)]
        d25 = np.abs(x25 - y); d25 = d25[np.isfinite(d25)]
        ag = np.isfinite(x).mean() * 100
        st = (f"b{j} {cls}: used {ag:.0f}% 2025 found {np.isfinite(x25).mean() * 100:.0f}% resid p50 {np.median(d25) if len(d25) else np.nan:.2f}"
              f" | 2022 found {np.isfinite(x22).mean() * 100:.0f}% within 0.25 m {np.mean(dd <= 0.25) * 100 if len(dd) else 0:.0f}%"
              f" 0.5 m {np.mean(dd <= 0.5) * 100 if len(dd) else 0:.0f}% median {np.median(dd) if len(dd) else np.nan:.2f}")
        stats.append(st)
        y = np.maximum(y, prev)                                         # a band never ends inside the previous one
        prev = y
        bands.append({'surface': sf, 'paint': pt, 'out': thin_out(ss, y, d.get('thin', 0.08))})
    z = {'id': H.get('id', f'{side}{s0}'), 'side': side, 's0': float(s0), 's1': float(s1), 'bands': bands,
         'checked': H['checked']}
    if H.get('notes'):
        z['notes'] = H['notes']
    log.append(f"{z['id']} {s0}-{s1}: " + ('; '.join(stats) if stats else 'fixed'))
    return z


def build(only=None):
    """anchors/sarthe_runoff_inventory.json from the hand table (sarthe_runoff_hand.HAND); zones of the table
    are written in order; `only` (side, s0, s1) rebuilds just the zones overlapping that range, keeping the rest."""
    import sarthe_runoff_hand as RH
    import importlib; importlib.reload(RH)
    S = Strips()
    old = json.load(open(INV, encoding='utf-8')) if INV.exists() else {'zones': []}
    keep = {(z['side'], z['s0']): z for z in old['zones']}
    zones, log = [], []
    for H in RH.HAND:
        if only and not (H['side'] == only[0] and H['s0'] < only[2] and H['s1'] > only[1]):
            z = keep.get((H['side'], float(H['s0'])))
            if z is not None and z['s1'] == H['s1']:
                zones.append(z); continue
        zones.append(build_zone(S, H, log))
    zones.sort(key=lambda z: (z['side'], z['s0']))
    doc = {'about': ('Le Mans (Circuit de la Sarthe, 24h layout) run-off inventory: the run-off beside the track as '
                     'zones of bands with smooth boundaries, read by eye on the 2025 and 2022 lap strips, NDVI and LiDAR '
                     '(tools/survey/sarthe_runoff_seed.py, hand table sarthe_runoff_hand.py). See runoff_inventory.py '
                     'for the format. Public roads (D338, D140, D139): the race edge is the painted rive line; the '
                     'paved shoulder outside it is paved run-off (paint null), then the verge to the armco.'),
           'zones': zones}
    INV.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + '\n', encoding='utf-8', newline='\n')
    print('\n'.join(log))


def chars(side, s0, s1, ds=5.0, e1=20.0):
    S = Strips()
    st, e, o25, o22, ndvi, h = S.window(side, s0, s1, -0.5, e1)
    c25 = classify(o25, ndvi); c22 = classify(o22)
    k = int(round(ds / 0.5))
    hdr = ''.join('|' if abs(x - round(x)) < 1e-6 and int(round(x)) % 5 == 0 else ' ' for x in e)
    print(f'{"":>8} {hdr}   {hdr}')
    for i in range(0, len(st), k):
        hh = ''.join('#' if v > 0.3 else ' ' for v in h[i])
        print(f'{st[i]:8.1f} {"".join(c25[i])}   {"".join(c22[i])}   {hh}')


def runs(side, s0, s1, letters, ds=5.0, e1=40.0, flight='2025'):
    """Per ds m: start/end e of the longest run of the given classifier letters (5-row majority), for guides."""
    from scipy.ndimage import uniform_filter1d
    S = Strips()
    st, e, o25, o22, ndvi, h = S.window(side, s0, s1, 0.0, e1)
    L = classify(o25, ndvi) if flight == '2025' else classify(o22)
    m = uniform_filter1d(np.isin(L, list(letters)).astype(float), 5, axis=0) > 0.5
    k = int(round(ds / 0.5))
    out = []
    for i in range(0, len(st), k):
        row = m[i]; best = (0, 0, 0)
        j = 0
        while j < len(row):
            if row[j]:
                j2 = j
                while j2 + 1 < len(row) and row[j2 + 1]:
                    j2 += 1
                if j2 - j + 1 > best[0]:
                    best = (j2 - j + 1, j, j2)
                j = j2 + 1
            else:
                j += 1
        if best[0]:
            out.append(f'{st[i]:.0f}: {e[best[1]] - 0.125:.2f}-{e[best[2]] + 0.125:.2f}')
        else:
            out.append(f'{st[i]:.0f}: -')
    print('  '.join(out))


def prof(side, s, e1=20.0):
    S = Strips()
    st, e, o25, o22, ndvi, h = S.window(side, s - 1, s + 1, -1, e1)
    m = lambda a: a.astype(float).mean(0)
    a25, a22, nd, hh = m(o25), m(o22), ndvi.mean(0), h.mean(0)
    for j, x in enumerate(e):
        print(f'{x:6.2f}  {a25[j, 0]:4.0f}{a25[j, 1]:4.0f}{a25[j, 2]:4.0f}  {a22[j, 0]:4.0f}{a22[j, 1]:4.0f}{a22[j, 2]:4.0f}  '
              f'{nd[j]:+.2f}  {hh[j]:5.2f}')


if __name__ == '__main__':
    a = sys.argv[1:]
    opt = lambda k, d: type(d)(a[a.index(k) + 1]) if k in a else d
    pos = [x for i, x in enumerate(a) if not x.startswith('--') and (i == 0 or not a[i - 1].startswith('--'))]
    cmd = pos[0]
    if cmd == 'view':
        print(view(pos[1], float(pos[2]), float(pos[3]), float(pos[4]) if len(pos) > 4 else 25.0,
                   opt('--e0', -1.0), opt('--ax', 2), opt('--lx', 8), opt('--tag', ''), opt('--src', '') or None, opt('--panels', '01234')))
    elif cmd == 'build':
        build((pos[1], float(pos[2]), float(pos[3])) if len(pos) > 3 else None)
    elif cmd == 'seed':
        seed(pos[1] if len(pos) > 1 else 'LR')
    elif cmd == 'chars':
        chars(pos[1], float(pos[2]), float(pos[3]), float(pos[4]) if len(pos) > 4 else 5.0,
              float(pos[5]) if len(pos) > 5 else 20.0)
    elif cmd == 'runs':
        runs(pos[1], float(pos[2]), float(pos[3]), pos[4], float(pos[5]) if len(pos) > 5 else 5.0,
             float(pos[6]) if len(pos) > 6 else 40.0, opt('--flight', '2025'))
    elif cmd == 'prof':
        prof(pos[1], float(pos[2]), float(pos[3]) if len(pos) > 3 else 20.0)
