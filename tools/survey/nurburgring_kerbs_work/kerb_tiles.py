"""End-window tiles: python tiles.py circ listfile out.png [--half=10] [--per=8]
list lines: label side s_center   (travel left->right; L panels e up, R panels e down; top 2023eq, below lidar stretched)"""
import sys
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import uniform_filter
sys.path.insert(0, '/home/user/racer/tools/survey')
from common import DATA
opt = dict(a.lstrip('-').split('=') for a in sys.argv if a.startswith('--') and '=' in a)
pos = [a for a in sys.argv[1:] if not a.startswith('--')]
circ, lf, outp = pos
HALF = float(opt.get('half', 10)); PER = int(opt.get('per', 8))
E0, E1 = float(opt.get('e0', -0.5)), float(opt.get('e1', 3.0))
PA, PX = int(opt.get('pa', 8)), int(opt.get('px', 20))
NF = int(opt.get('nf', 1))
X = np.load(DATA / circ / 'strips_lap.npz')
s, e = X['s'], X['e']
fl = [str(f) for f in X['flights']]
cols = np.flatnonzero((e >= E0 - 1e-6) & (e <= E1 + 1e-6))
items = [l.split() for l in open(lf) if l.strip() and not l.startswith('#')]
TW = int(2 * HALF * PA); PH = len(cols) * PX // 4
TH = 12 + NF * PH + 3 * (NF - 1) + 18
nrow = int(np.ceil(len(items) / PER))
im = Image.new('RGB', (PER * (TW + 8) + 4, nrow * TH + 2), (0, 0, 0))
dr = ImageDraw.Draw(im)
def eqc(o, lum_ref):
    o = o.astype(np.float32); m = uniform_filter(o.mean(-1), (31, 9), mode='nearest')
    return np.clip(o * (140 / (m[..., None] + 8)), 0, 255).astype(np.uint8)
def stretch(o):
    v = o.astype(np.float32).mean(-1); ok = v > 3
    lo, hi = (np.percentile(v[ok], [3, 97]) if ok.sum() > 20 else (0, 255))
    v = np.clip((v - lo) / max(hi - lo, 1) * 255, 0, 255)
    return np.repeat(v[..., None], 3, -1).astype(np.uint8)
for i, (lab, side, sc) in enumerate(items):
    sc = float(sc); x0 = 4 + (i % PER) * (TW + 8); y0 = 2 + (i // PER) * TH
    r = np.flatnonzero((s >= sc - HALF - 8) & (s < sc + HALF + 8))
    keep = (s[r] >= sc - HALF) & (s[r] < sc + HALF)
    for j, f in enumerate(fl[:NF]):
        o = X[f + side][r][:, cols]
        o = eqc(o, None) if j == 0 else stretch(o)
        o = o[keep]
        o = np.repeat(np.repeat(o, PA // 2, 0), PX // 4, 1).transpose(1, 0, 2)
        if side == 'L': o = o[::-1]
        im.paste(Image.fromarray(np.ascontiguousarray(o)), (x0, y0 + 12 + j * (PH + 3)))
    dr.text((x0, y0), f'{lab} {side} {sc:.0f}', fill=(255, 255, 255))
    for st in np.arange(np.ceil(sc - HALF), sc + HALF, 1):
        x = int(x0 + (st - (sc - HALF)) * PA)
        yb = y0 + 12 + NF * PH + 3 * (NF - 1)
        c = (0, 255, 0) if abs(st - sc) < 0.5 else (255, 170, 0) if st % 5 == 0 else (110, 70, 0)
        dr.line([(x, yb), (x, yb + (6 if st % 5 == 0 or abs(st - sc) < 0.5 else 2))], fill=c)
        if st % 5 == 0:
            dr.text((x - 8, yb + 6), '%d' % (st % 1000), fill=(255, 190, 0))
        # e=0 marker rows
    # mark e=0 on both panels as small cyan ticks at the tile's left edge
    for j in range(NF):
        for q in np.arange(np.ceil(E0 * 2) / 2, E1 + 1e-6, 0.5):
            e0r = (q - E0) * PX if side == 'R' else (E1 - q) * PX
            yy = int(y0 + 12 + j * (PH + 3) + e0r)
            dr.line([(x0 - 3, yy), (x0 - 1, yy)], fill=(0, 255, 255) if q == 0 else (255, 0, 255) if q % 1 == 0 else (120, 120, 120))
            if '--egrid' in sys.argv and q % 1 == 0:
                for xx in range(x0, x0 + TW, 4):
                    im.putpixel((xx, yy), (255, 0, 255) if q else (0, 255, 255))
im.save(outp); print(outp, im.size)
