"""Gridded plan view (EPSG:3812, 1 m / 5 m grid) of a zone with the current edges drawn on it.
    python zoneview.py <name> <E0> <N0> <E1> <N1> [mpp] [flight]
Green = left edge, red = right edge (fine fit where available), labels = station numbers every 10 m."""
import sys, numpy as np, pyproj
from PIL import Image, ImageDraw
from common import DATA, Frame
from spa_sources import frame, ortho
name = sys.argv[1]; E0, N0, E1, N1 = map(float, sys.argv[2:6])
mpp = float(sys.argv[6]) if len(sys.argv) > 6 else 0.05; flight = sys.argv[7] if len(sys.argv) > 7 else '2024'
fr = frame(); o = ortho(fr, 'ortho' + flight)
tr = Frame._best(pyproj.CRS.from_epsg(3812), pyproj.CRS.from_epsg(31370))
xs = np.arange(E0 + mpp / 2, E1, mpp); ys = np.arange(N1 - mpp / 2, N0, -mpp)
X, Y = np.meshgrid(xs, ys); A, B = tr.transform(X, Y)
im = Image.fromarray((np.clip(np.nan_to_num(o.sample_native(A, B)), 0, 1) * 255).astype(np.uint8)); dr = ImageDraw.Draw(im)
g = 1.0 if (E1 - E0) <= 60 else 5.0; lab = 5.0 if g == 1.0 else 10.0
for e in np.arange(np.ceil(E0 / g) * g, E1, g):
    x = int((e - E0) / mpp); c = (255, 255, 0) if e % lab == 0 else (100, 100, 40)
    for yy in range(0, im.height, 3): im.putpixel((x, yy), c)
    if e % lab == 0: dr.text((x + 2, 2), f'{e % 1000:g}', fill=(255, 255, 0))
for nn in np.arange(np.ceil(N0 / g) * g, N1, g):
    y = int((N1 - nn) / mpp)
    if y >= im.height: continue
    c = (0, 255, 255) if nn % lab == 0 else (40, 100, 100)
    for xx in range(0, im.width, 3): im.putpixel((xx, y), c)
    if nn % lab == 0: dr.text((2, y + 2), f'{nn % 1000:g}', fill=(0, 255, 255))
f = np.load(DATA / 'spa' / (sys.argv[8] if len(sys.argv) > 8 else 'planform.npz'))
def draw(P, col, every=10, lab=True, dy=-10):
    Ee, Nn = fr.native(3812, P[:, 0], P[:, 1])
    px = (Ee - E0) / mpp; py = (N1 - Nn) / mpp
    idx = np.nonzero((px > -50) & (px < im.width + 50) & (py > -50) & (py < im.height + 50))[0]
    for a, b in zip(idx[:-1], idx[1:]):
        if b == a + 1: dr.line([(px[a], py[a]), (px[b], py[b])], fill=col, width=1)
    if lab:
        for i in idx:
            if i % every == 0: dr.text((px[i] + 3, py[i] + dy), str(i), fill=col)
if 'EL' in f:
    draw(f['EL'], (0, 255, 0)); draw(f['ER'], (255, 40, 40), dy=2)
    draw(f['centre'], (255, 0, 255), every=20)
else:
    for side, col in ((0, (0, 255, 0)), (1, (255, 40, 40))):
        draw(f[f'Ein{side}'] + f[f'o{side}'] * f[f'z{side}'][:, None], col)
p = DATA / 'spa' / 'review' / f'zone_{name}_{flight}.png'; im.save(p); print(p, im.size)
