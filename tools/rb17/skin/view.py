"""view.py FIELD.json out.jpg [--rails] [--k] : picture of a top-skin grid (prior.json or a solved field sampled the same way).
Left: hillshade lit from the nose side; right: mean curvature (red convex, blue concave, +/-8 per metre)."""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
a = sys.argv[1:]
d = json.loads(Path(a[0]).read_text()); g = d["grid"]
ns, nw, dd = g["ns"], g["nw"], g["d"]
h = np.asarray(g["h"], float).reshape(ns, nw) * g["unit"]; m = np.asarray(g["mask"]).reshape(ns, nw)
ok = m > 0
hs, hw = np.gradient(np.where(ok, h, np.nan), dd)
n = np.stack([-hs, -hw, np.ones_like(hs)], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True)
L1 = np.array([-.55, .35, .76]); L2 = np.array([.5, -.5, .7])
lit = np.clip(.15 + .75 * np.clip(n @ L1, 0, 1) ** 1.2 + .25 * np.clip(n @ L2, 0, 1) ** 8, 0, 1)
hss, _ = np.gradient(hs, dd); _, hww = np.gradient(hw, dd)
K = -(hss + hww) / 2
S = int(a[a.index("--scale") + 1]) if "--scale" in a else 3
CROP = [float(x) for x in a[a.index("--crop") + 1].split(",")] if "--crop" in a else None
KS = float(a[a.index("--k") + 1]) if "--k" in a else 8
def up(x): return np.kron(x, np.ones((S, S)))
img = (up(np.nan_to_num(lit)) * 255).astype(np.uint8)
rgb = np.stack([img] * 3, -1)
mm = up(m)
rgb[mm == 0] = (16, 18, 24)
tint = {3: (.45, .45, .6), 4: (.9, 1, .9), 5: (1, .92, .85)}
for z, t in tint.items(): rgb[mm == z] = (rgb[mm == z] * np.array(t)).astype(np.uint8)
kk = np.clip(np.nan_to_num(K) / KS, -1, 1); kk = up(kk)
kim = np.zeros(kk.shape + (3,), np.uint8)
kim[..., 0] = (255 * np.clip(1 + np.minimum(kk, 0) * 0 - np.maximum(-kk, 0), 0, 1)).astype(np.uint8)
kim[..., 1] = (255 * (1 - np.abs(kk))).astype(np.uint8)
kim[..., 2] = (255 * np.clip(1 - np.maximum(kk, 0), 0, 1)).astype(np.uint8)
kim[mm == 0] = (16, 18, 24)
def draw(arr):
    im = Image.fromarray(arr.transpose(1, 0, 2)[::-1])     # s to the right, w up
    if "--rails" in a:
        dr = ImageDraw.Draw(im)
        for r in d["rails"]:
            col = {"edge": (255, 60, 60), "line": (60, 220, 120), "measured": (255, 220, 0), "crease": (80, 200, 255)}.get(r["kind"], (255, 255, 255))
            pts = [((p[0] - g["s0"]) / dd * S, im.size[1] - 1 - p[1] / dd * S) for p in r["pts"]]
            if r.get("closed"): pts.append(pts[0])
            dr.line(pts, fill=col, width=1)
    return im
A, B = draw(rgb), draw(kim)
if CROP:
    box = (int((CROP[0] - g["s0"]) / dd * S), 0, int((CROP[1] - g["s0"]) / dd * S), A.size[1])
    A, B = A.crop(box), B.crop(box)
sheet = Image.new("RGB", (A.size[0], A.size[1] * 2 + 6), (0, 0, 0)); sheet.paste(A, (0, 0)); sheet.paste(B, (0, A.size[1] + 6))
sheet.save(a[1], quality=92); print(a[1], sheet.size)
