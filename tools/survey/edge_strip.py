"""Straightened high-zoom strip along one edge, one panel per flight (2024, 2025 spring, 2026).
Rows: u from +W (outside, top) to -W (track). Base = coarse edge (cyan). Green = fitted edge.
Dots: yellow = line centre, orange = step (half-max), per that panel's flight.
    python edge_strip.py <side> <s0> <s1> [W] [px per m along]"""
import sys, numpy as np
from PIL import Image, ImageDraw
from common import DATA
from spa_sources import frame, ortho
side, s0, s1 = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
W = float(sys.argv[4]) if len(sys.argv) > 4 else 1.5
PXU, PXS = 60, int(sys.argv[5]) if len(sys.argv) > 5 else 12
src = sys.argv[6] if len(sys.argv) > 6 else 'fine_test.npz'
f = np.load(DATA/'spa'/src); E = f[f'Ein{side}']; o = f[f'o{side}']; z = f[f'z{side}']; n = len(E)
fr = frame()
ss = np.arange(0, (s1 - s0) * PXS) / PXS + s0
i0 = np.floor(ss).astype(int); fr_ = ss - i0
lerp = lambda a: a[i0 % n] * (1 - fr_[:, None] if a.ndim > 1 else 1 - fr_) + a[(i0 + 1) % n] * (fr_[:, None] if a.ndim > 1 else fr_)
Ei = lerp(E); oi = lerp(o); oi /= np.linalg.norm(oi, axis=1)[:, None]
u = W - (np.arange(int(2 * W * PXU)) + 0.5) / PXU
P = Ei[None] + oi[None] * u[:, None, None]
row = lambda uu: (W - uu) * PXU
panels = []
for nm in ('2024', '2025p', '2026'):
    a = np.clip(np.nan_to_num(ortho(fr, 'ortho' + nm).sample(P[..., 0], P[..., 1])), 0, 1)
    pic = Image.fromarray((a * 255).astype(np.uint8)); dr = ImageDraw.Draw(pic)
    dr.line([(0, row(0)), (len(ss), row(0))], fill=(0, 200, 255), width=1)
    dr.line(list(zip(range(len(ss)), row(lerp(z)))), fill=(0, 255, 0), width=1)
    for key, col in (('line', (255, 255, 0)), ('step', (255, 140, 0))):
        v = f[f'{nm}_{key}{side}']
        for i in range(s0, s1 + 1):
            if np.isfinite(v[i % n]):
                x = (i - s0) * PXS; y = row(v[i % n]); dr.rectangle([x - 1, y - 1, x + 1, y + 1], outline=col)
    for i in range(s0 - s0 % 5, s1 + 1, 5):
        if i < s0: continue
        x = (i - s0) * PXS; dr.line([(x, 0), (x, 5)], fill=(255, 255, 255)); dr.text((x + 1, 4), str(i), fill=(255, 255, 255))
    dr.text((2, pic.height - 12), nm, fill=(255, 255, 255))
    panels.append(pic)
out = Image.new('RGB', (panels[0].width, sum(p.height + 3 for p in panels)), (0, 0, 0))
y = 0
for p in panels: out.paste(p, (0, y)); y += p.height + 3
p = DATA/'spa'/'review'/f'edge_{side}_{s0}_{s1}.png'; out.save(p); print(p, out.size)
