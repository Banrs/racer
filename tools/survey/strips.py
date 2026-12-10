"""Straightened review strips: the orthophoto resampled into (station along, offset across) with a metre grid, so an
edge's true offset can be read off directly and compared with what the pipeline measured.

    strip(sampler, ref, s0, s1, path, D=16, lines={'name': (offsets array, (r,g,b))}, px_per_m=10)
Rows are offsets from +D (top, left of travel) to -D (bottom); columns are stations s0..s1.
"""
import numpy as np
from PIL import Image, ImageDraw

from common import tangents_closed


def strip(sampler, ref, s0, s1, path, D=16.0, lines=None, px_per_m=10, ds_px=None, label_every=10):
    n = len(ref)
    t, nr = tangents_closed(ref)
    ds = 1.0 / (ds_px or px_per_m)                 # station step per column
    st = np.arange(s0, s1, ds)
    i0 = np.floor(st).astype(int); u = st - i0
    a = ref[i0 % n]; b = ref[(i0 + 1) % n]
    P = a + (b - a) * u[:, None]
    N = nr[i0 % n] * (1 - u[:, None]) + nr[(i0 + 1) % n] * u[:, None]
    N /= np.linalg.norm(N, axis=1)[:, None]
    dd = np.arange(D, -D, -1.0 / px_per_m)
    X = P[None, :, 0] + N[None, :, 0] * dd[:, None]
    Y = P[None, :, 1] + N[None, :, 1] * dd[:, None]
    img = sampler(X, Y)[..., :3]
    img = np.clip(np.nan_to_num(img), 0, 1)
    im = Image.fromarray((img * 255).astype(np.uint8))
    dr = ImageDraw.Draw(im)
    H = im.height
    row = lambda d: (D - d) * px_per_m
    for d in range(int(-D), int(D) + 1):
        y = row(d)
        col = (255, 255, 255) if d == 0 else (160, 160, 160)
        for x in range(0, im.width, 6 if d else 3):
            im.putpixel((x, int(min(H - 1, y))), col)
        if d % 2 == 0:
            dr.text((2, y - 10), f'{d:+d}', fill=(255, 255, 0))
    for k, s in enumerate(range(int(np.ceil(s0 / label_every) * label_every), int(s1), label_every)):
        x = (s - s0) / ds
        dr.line([(x, 0), (x, 6)], fill=(255, 255, 0))
        dr.text((x + 2, 2), str(s % n), fill=(255, 255, 0))
    for name, (vals, colr) in (lines or {}).items():
        v = np.interp(st, np.arange(-n, 2 * n), np.r_[vals, vals, vals])
        pts = [(k, row(v[k])) for k in range(len(st))]
        dr.line(pts, fill=colr, width=1)
    im.save(path)
    return path
