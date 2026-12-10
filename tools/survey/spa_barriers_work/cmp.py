"""Compare flights: cmp.py side s0 s1 e0 e1 [--flights 2024,2025p,2026] [--noh] [--json] [--z zoom]
Panels: each flight photo cropped to e0..e1 plus height panel, same grid as strip_grid."""
import sys, json, os
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image, ImageDraw
from common import DATA
OUT = __import__('os').environ.get('SURVEY_DATA', 'D:/Coding/ClaudeCode/game2-survey-v3') + r'/spa/review/bar'
a = sys.argv[1:]
side, s0, s1, e0, e1 = a[0], float(a[1]), float(a[2]), float(a[3]), float(a[4])
fl = a[a.index('--flights') + 1].split(',') if '--flights' in a else ['2024', '2025p', '2026']
z = float(a[a.index('--z') + 1]) if '--z' in a else 1.0
za = float(a[a.index('--za') + 1]) if '--za' in a else z
AX, LX = 4 * za, 12 * z
X = np.load(DATA / 'spa' / 'strips.npz')
s, e = X['s'], X['e']
r = np.flatnonzero((s >= s0) & (s <= s1)); c = np.flatnonzero((e >= e0 - 1e-6) & (e <= e1 + 1e-6))
panels = []
for f in fl:
    panels.append((f, X[f'{f}{side}'][r][:, c]))
if '--noh' not in a:
    h = np.nan_to_num(X[f's21{side}'][r][:, c] - X[f't21{side}'][r][:, c])
    g = (np.clip(h / 2, 0, 1) * 255).astype(np.uint8); hv = np.stack([g, g, g], -1); hv[h > 2] = (255, 60, 60)
    panels.append(('h21', hv))
ry = int(round(AX * 0.5)); rx = int(round(LX * 0.25))
G = json.load(open(str(__import__('pathlib').Path(__file__).resolve().parents[1]) + r'/anchors/spa_barriers.json', encoding='utf-8')) if '--json' in a else None
ims = []
for name, arr in panels:
    up = np.repeat(np.repeat(arr, ry, 0), rx, 1)[::-1]
    im = Image.fromarray(np.ascontiguousarray(up)); dr = ImageDraw.Draw(im)
    H, W = up.shape[:2]
    ytop = lambda st: (s[r[-1]] - st) * AX + ry / 2
    xcol = lambda ee: (ee - e[c[0]]) * LX + rx / 2
    for m in range(int(np.ceil(e0)), int(e1) + 1):
        x = int(xcol(m)); col = (0, 255, 255) if m == 0 else (255, 255, 0) if m % 5 == 0 else (90, 90, 40)
        for y in range(0, H, 2 if m % 5 == 0 else 5):
            if 0 <= x < W: im.putpixel((x, y), col)
    for st in range(int(np.ceil(s0 / 10) * 10), int(s1) + 1, 10 if za < 2 else 5):
        y = int(ytop(st))
        if 0 <= y < H:
            for x in range(0, W, 3): im.putpixel((x, y), (255, 128, 0) if st % 50 == 0 else (110, 70, 30))
    if G:
        for run in G[side]:
            p = np.asarray(run['pts'], float)
            xy = [(xcol(q[1]), ytop(q[0])) for q in p]
            dr.line(xy, fill=(255, 0, 255), width=1)
            for (x, y) in xy:
                if 0 <= y < H: dr.ellipse((x - 2, y - 2, x + 2, y + 2), outline=(255, 0, 255))
    ims.append((name, im))
H = ims[0][1].height; Wt = sum(i.width for _, i in ims) + 50 * len(ims) + 10
can = Image.new('RGB', (Wt, H + 28)); dr = ImageDraw.Draw(can)
x = 0
for name, im in ims:
    for st in range(int(np.ceil(s0 / 10) * 10), int(s1) + 1, 10 if za < 2 else 5):
        y = (s[r[-1]] - st) * AX + ry / 2 + 28
        if 28 <= y < H + 28: dr.text((x + 2, y - 6), str(st), fill=(255, 160, 0))
    x += 48
    can.paste(im, (x, 28)); dr.text((x + 2, 1), name, fill=(255, 255, 255))
    for m in range(int(np.ceil(e0 / 5) * 5), int(e1) + 1, 5):
        xx = x + (m - e[c[0]]) * LX + rx / 2; dr.text((xx - 5, 14), str(m), fill=(255, 255, 0))
    x += im.width + 2
tag = f'cmp_{side}_{int(s0)}_{int(s1)}_e{int(e0)}_{int(e1)}' + ('_j' if G else '') + (f'_z{z:g}_{za:g}' if (z != 1 or za != 1) else '')
out = os.path.join(OUT, tag + '.png'); can.save(out); print(out, can.size)
