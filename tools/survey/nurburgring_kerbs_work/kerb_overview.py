"""Medium kerb sheet, travel left->right; per row RL m; top L (e up), bottom R (e down).
python med.py circ a0 a1 flight [--eq] [--pa=4] [--px=16] [--rl=340] [--e0=-0.5] [--e1=3]"""
import sys
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import uniform_filter
sys.path.insert(0, '/home/user/racer/tools/survey')
from common import DATA
opt = dict(a.lstrip('-').split('=') for a in sys.argv if a.startswith('--') and '=' in a)
EQ = '--eq' in sys.argv
pos = [a for a in sys.argv[1:] if not a.startswith('--')]
circ, a0, a1, fl = pos[0], float(pos[1]), float(pos[2]), pos[3]
PA, PX, RL = int(opt.get('pa', 4)), int(opt.get('px', 16)), float(opt.get('rl', 340))
E0, E1 = float(opt.get('e0', -0.5)), float(opt.get('e1', 3))
X = np.load(DATA / circ / 'strips_lap.npz')
s, e = X['s'], X['e']
cols = np.flatnonzero((e >= E0 - 1e-6) & (e <= E1 + 1e-6))
def eqf(o):
    o = o.astype(np.float32); lum = o.mean(-1)
    m = uniform_filter(lum, (31, 9), mode='nearest')
    if fl.startswith('2025'):
        d = lum - m; sd = np.sqrt(uniform_filter(d * d, (31, 9), mode='nearest')) + 2
        v = np.clip(128 + 60 * d / sd, 0, 255); return np.repeat(v[..., None], 3, -1).astype(np.uint8)
    return np.clip(o * (140 / (m[..., None] + 8)), 0, 255).astype(np.uint8)
nr = int(np.ceil((a1 - a0) / RL))
P = len(cols) * PX // 4
RH = 2 * P + 3 + 12
im = Image.new('RGB', (int(RL * PA) + 30, nr * RH + 2), (0, 0, 0))
dr = ImageDraw.Draw(im)
for k in range(nr):
    c0 = a0 + k * RL; c1 = min(a1, c0 + RL)
    r = np.flatnonzero((s >= c0 - 30) & (s < c1 + 30))
    y = 2 + k * RH + 12
    for side in 'LR':
        o = X[fl + side][r][:, cols]
        if EQ: o = eqf(o)
        keep = (s[r] >= c0) & (s[r] < c1); o = o[keep]
        o = np.repeat(np.repeat(o, PA // 2, 0), PX // 4, 1).transpose(1, 0, 2)
        if side == 'L': o = o[::-1]
        yy = y if side == 'L' else y + P + 3
        im.paste(Image.fromarray(np.ascontiguousarray(o)), (15, yy))
    yl = y + P + 1   # between panels: e=-0.5 edges meet; mark e=0 rows
    for st in np.arange(np.ceil(c0), c1, 1):
        x = int(15 + (st - c0) * PA)
        if st % 10 == 0:
            col = (255, 170, 0); h = 4
        elif st % 5 == 0:
            col = (200, 100, 0); h = 3
        else:
            col = (90, 60, 0); h = 1
        dr.line([(x, y - h), (x, y - 1)], fill=col)
        dr.line([(x, yl), (x, yl + 1)], fill=col if st % 5 == 0 else (40, 40, 40))
        if st % 20 == 0:
            dr.text((x - 12, y - 13), '%d' % st, fill=(255, 190, 0))
    for ee in (0.0,):
        pass
out = DATA / circ / 'review' / (f'kmed_{fl}_{int(a0)}' + ('eq' if EQ else '') + '.png')
im.save(out); print(out, im.size)
