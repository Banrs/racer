"""sections.py A.json B.json out.jpg [--s a,b,c] [--w a,b,c] : sections of two top-skin grids drawn over each other.
A in grey, B in red; a rail's faired point where it crosses a section is a blue dot. Transverse sections (h against w)
first, then longitudinal ones (h against s). Each panel is drawn to scale, heights not exaggerated."""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
a = sys.argv[1:]
def opt(flag, default):
    if flag in a:
        i = a.index(flag); v = a[i + 1]; del a[i:i + 2]; return v
    return default
SS = [float(x) for x in opt("--s", "-2.45,-2.3,-2.15,-2.0,-1.8,-1.6,-1.4,-1.2,-1.0,-0.88,-0.7,-0.45,-0.2,0.1,0.35,0.6,0.85,1.1,1.35,1.6,1.85,2.1").split(",") if x]
WW = [float(x) for x in opt("--w", "0,0.15,0.3,0.45,0.6,0.7,0.8,0.9,1.0").split(",") if x]
PX = float(opt("--px", 1100))            # pixels per metre
A, B = (json.loads(Path(p).read_text()) for p in a[:2])
g = A["grid"]; ns, nw, d, s0 = g["ns"], g["nw"], g["d"], g["s0"]
def grid(D):
    h = np.asarray(D["grid"]["h"], float).reshape(ns, nw) * g["unit"]; m = np.asarray(D["grid"]["mask"]).reshape(ns, nw)
    return np.where(m > 0, h, np.nan), m
hA, m = grid(A); hB, _ = grid(B)
font = ImageFont.truetype("arial.ttf", 15)
def panel(x, ya, yb, mk, label, dots, x0, x1):
    lo = np.nanmin([np.nanmin(ya), np.nanmin(yb)]) - .02; hi = np.nanmax([np.nanmax(ya), np.nanmax(yb)]) + .03
    W, H = int((x1 - x0) * PX) + 20, int((hi - lo) * PX) + 26
    im = Image.new("RGB", (W, H), (250, 250, 250)); dr = ImageDraw.Draw(im)
    X = lambda v: 10 + (v - x0) * PX; Y = lambda v: H - 4 - (v - lo) * PX
    for k in range(len(x) - 1):
        if mk[k] == 3: dr.rectangle([X(x[k]), 20, X(x[k + 1]), H - 2], fill=(226, 228, 240))
    for y, col, wd in ((ya, (120, 120, 120), 2), (yb, (220, 30, 30), 2)):
        pts = [(X(u), Y(v)) for u, v in zip(x, y)]
        for p, q, v0, v1 in zip(pts, pts[1:], y, y[1:]):
            if not (np.isnan(v0) or np.isnan(v1)): dr.line([p, q], fill=col, width=wd)
    for u, v in dots: dr.ellipse([X(u) - 3, Y(v) - 3, X(u) + 3, Y(v) + 3], outline=(20, 60, 230), width=2)
    dr.text((6, 2), label, fill=(0, 0, 0), font=font)
    return im
def crossings(axis, at):
    out = []
    for r in B["rails"]:
        p = np.asarray(r["pts"], float)
        v = p[:, axis] - at
        for k in np.nonzero(v[:-1] * v[1:] <= 0)[0]:
            t = v[k] / (v[k] - v[k + 1]) if v[k] != v[k + 1] else 0
            q = p[k] + t * (p[k + 1] - p[k]); out.append((q[1 - axis], q[2]))
    return out
tiles = []
w = d * np.arange(nw); s = s0 + d * np.arange(ns)
for at in SS:
    i = int(round((at - s0) / d)); tiles.append(panel(w, hA[i], hB[i], m[i], f"s = {s[i]:+.3f}", crossings(0, s[i]), 0, w[-1]))
for at in WW:
    j = int(round(at / d)); tiles.append(panel(s, hA[:, j], hB[:, j], m[:, j], f"w = {w[j]:.3f}", crossings(1, w[j]), s[0], s[-1]))
cols = int(opt("--cols", 2)); nt = len(SS)
rowsT = [tiles[k:k + cols] for k in range(0, nt, cols)] + [[t] for t in tiles[nt:]]
Wd = max(sum(t.size[0] for t in r) + 8 * (len(r) - 1) for r in rowsT); Ht = sum(max(t.size[1] for t in r) + 8 for r in rowsT)
sheet = Image.new("RGB", (Wd, Ht), (40, 44, 52)); y = 0
for r in rowsT:
    x = 0
    for t in r: sheet.paste(t, (x, y)); x += t.size[0] + 8
    y += max(t.size[1] for t in r) + 8
sheet.save(a[2], quality=92); print(a[2], sheet.size)
