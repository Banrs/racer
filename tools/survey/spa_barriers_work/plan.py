"""Plan view: plan.py s0 s1 [flight] [mpp] [--json] [--pad m]"""
import sys, json, os
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image, ImageDraw
from common import DATA
from spa_sources import frame, ortho
from spa_strips import row_frames
OUT = __import__('os').environ.get('SURVEY_DATA', 'D:/Coding/ClaudeCode/game2-survey-v3') + r'/spa/review/bar'
a = sys.argv[1:]
s0, s1 = float(a[0]), float(a[1])
flight = a[2] if len(a) > 2 and not a[2].startswith('--') else '2024'
mpp = float(a[3]) if len(a) > 3 and not a[3].startswith('--') else 0.25
pad = float(a[a.index('--pad') + 1]) if '--pad' in a else 40
P = np.load(DATA / 'spa' / 'planform.npz')
s, cc, nn, wl, wr = row_frames(P['centre'], P['wl'], P['wr'], 1.0)
n = len(s)
idx = np.arange(int(s0), int(s1) + 1) % n
pts = cc[idx]
x0, y0 = pts.min(0) - pad; x1, y1 = pts.max(0) + pad
fr = frame(); o = ortho(fr, 'ortho' + flight)
img = o.render(x0, y0, x1, y1, mpp)
im = Image.fromarray((np.clip(np.nan_to_num(img), 0, 1) * 255).astype(np.uint8)); dr = ImageDraw.Draw(im)
px = lambda P: ((P[..., 0] - x0) / mpp, (y1 - P[..., 1]) / mpp)
def poly(Q, col, w=1):
    X, Y = px(Q); dr.line(list(zip(X, Y)), fill=col, width=w)
L = cc + nn * wl[:, None]; R = cc - nn * wr[:, None]
ii = np.arange(int(s0) - 200, int(s1) + 200) % n
poly(cc[ii], (0, 255, 255)); poly(L[ii], (0, 255, 0)); poly(R[ii], (255, 0, 0))
for st in range(int(np.floor((s0 - 200) / 10) * 10), int(s1) + 200, 10):
    k = st % n
    X, Y = px(cc[k]); 
    if 0 <= X < im.width and 0 <= Y < im.height:
        dr.text((X + 2, Y - 6), str(k), fill=(255, 255, 0) if st % 50 == 0 else (200, 200, 120))
        if st % 50 == 0:
            a1 = cc[k] + nn[k] * (wl[k] + 70); a2 = cc[k] - nn[k] * (wr[k] + 70)
            poly(np.array([a2, a1]), (255, 200, 0))
if '--json' in a:
    G = json.load(open(str(__import__('pathlib').Path(__file__).resolve().parents[1]) + r'/anchors/spa_barriers.json', encoding='utf-8'))
    for side, sg, w in (('L', 1, wl), ('R', -1, wr)):
        for run in G[side]:
            p = np.asarray(run['pts'], float)
            ss = np.arange(p[0, 0], p[-1, 0] + 0.01, 0.5)
            if len(ss) < 2: ss = p[:, 0]
            ee = np.interp(ss, p[:, 0], p[:, 1])
            k0 = np.floor(ss).astype(int) % n; k1 = (k0 + 1) % n; u = (ss - np.floor(ss))[:, None]
            c = cc[k0] * (1 - u) + cc[k1] * u; nv = nn[k0] * (1 - u) + nn[k1] * u; nv /= np.hypot(nv[:, 0], nv[:, 1])[:, None]
            ww = w[k0] * (1 - u[:, 0]) + w[k1] * u[:, 0]
            Q = c + sg * nv * (ww + ee)[:, None]
            poly(Q, (255, 0, 255) if side == 'L' else (255, 128, 255), 2)
if '--grid' in a:
    for gx in range(0, im.width, 25):
        col = (255, 255, 255) if gx % 100 == 0 else (120, 120, 120)
        for gy in range(0, im.height, 3 if gx % 100 == 0 else 6): im.putpixel((gx, gy), col)
        if gx % 100 == 0: dr.text((gx + 2, 2), str(gx), fill=(255, 255, 255))
    for gy in range(0, im.height, 25):
        col = (255, 255, 255) if gy % 100 == 0 else (120, 120, 120)
        for gx in range(0, im.width, 3 if gy % 100 == 0 else 6): im.putpixel((gx, gy), col)
        if gy % 100 == 0: dr.text((2, gy + 2), str(gy), fill=(255, 255, 255))
tag = f'plan_{int(s0)}_{int(s1)}_{flight}' + ('_j' if '--json' in a else '')
out = os.path.join(OUT, tag + '.png'); im.save(out); print(out, im.size)
json.dump(dict(x0=float(x0), y1=float(y1), mpp=mpp), open(out[:-4] + '.geo.json', 'w'))
