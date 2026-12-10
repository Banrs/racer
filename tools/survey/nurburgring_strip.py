"""Straightened strips along a reference polyline (local frame), one panel per source, for reading edges by eye.
    python nurburgring_strip.py <npz> <key> <s0> <s1> [D] [px_per_m] [sources] [name]
npz: file in SURVEY_DATA/nurburgring with a closed polyline <key> (e.g. 'osm', 'ref', 'centre'); overlays drawn from
its EL/ER (if present) as offsets along the reference normals. sources: comma list of dop, refl, pw (default all).
Rows: offset +D (left, top) .. -D (right, bottom); columns: stations s0..s1.
"""
import sys

import numpy as np
from PIL import Image, ImageDraw

from common import tangents_closed
from nurburgring_sources import ND, frame
from nurburgring_raster import DopMosaic, LidarMosaic

def _dopreg(fr):
    from nurburgring_register import dop_shift
    return DopMosaic(fr, shift=dop_shift()).sample


_MAKE = {'dop': lambda fr: DopMosaic(fr).sample,
         'dopreg': _dopreg,
         'refl': lambda fr: LidarMosaic(fr, sigma=0.15, minw=0.03).sample,
         'pw': lambda fr: LidarMosaic(fr, attr='pw', lo=5.0, hi=6.0, sigma=0.15, minw=0.03).sample}
_CACHE = {}


def source(name, fr):
    if name not in _CACHE:
        _CACHE[name] = _MAKE[name](fr)
    return _CACHE[name]


def offsets_of(P, ref, nr, idx):
    """Signed offset along ref normals of closed polyline P near stations idx (nearest-point projection)."""
    from scipy.spatial import cKDTree
    d, j = cKDTree(P).query(ref[idx])
    return ((P[j] - ref[idx]) * nr[idx]).sum(1)


def strip_panels(ref, s0, s1, D=12.0, ppm=10, ds_px=10, sources=('dop', 'refl', 'pw'), lines=None, fr=None):
    fr = fr or frame()
    n = len(ref)
    t, nr = tangents_closed(ref)
    st = np.arange(s0, s1, 1.0 / ds_px)
    i0 = np.floor(st).astype(int); u = st - i0
    P = ref[i0 % n] * (1 - u[:, None]) + ref[(i0 + 1) % n] * u[:, None]
    N = nr[i0 % n] * (1 - u[:, None]) + nr[(i0 + 1) % n] * u[:, None]
    N /= np.linalg.norm(N, axis=1)[:, None]
    dd = np.arange(D, -D, -1.0 / ppm)
    X = P[None, :, 0] + N[None, :, 0] * dd[:, None]; Y = P[None, :, 1] + N[None, :, 1] * dd[:, None]
    ims = []
    for s in sources:
        a = np.clip(np.nan_to_num(source(s, fr)(X, Y)[..., :3]), 0, 1)
        im = Image.fromarray((a * 255).astype(np.uint8)); dr = ImageDraw.Draw(im)
        row = lambda d: (D - d) * ppm
        for d in range(int(-D), int(D) + 1):
            y = int(min(im.height - 1, row(d)))
            for x in range(0, im.width, 6 if d else 3):
                im.putpixel((x, y), (255, 255, 255) if d == 0 else (150, 150, 150))
            if d % 2 == 0:
                dr.text((2, row(d) - 10), f'{d:+d}', fill=(255, 255, 0))
        for k in range(int(np.ceil(s0 / 10) * 10), int(s1), 10):
            x = (k - s0) * ds_px
            dr.line([(x, 0), (x, 6)], fill=(255, 255, 0)); dr.text((x + 2, 2), str(k % n), fill=(255, 255, 0))
        for nm, (vals, col) in (lines or {}).items():
            v = np.interp(st, np.arange(-n, 2 * n), np.r_[vals, vals, vals])
            dr.line([(k, row(v[k])) for k in range(len(st))], fill=col, width=1)
        dr.text((2, im.height - 12), s, fill=(255, 255, 255))
        ims.append(im)
    out = Image.new('RGB', (ims[0].width, sum(i.height + 4 for i in ims))); y = 0
    for i in ims:
        out.paste(i, (0, y)); y += i.height + 4
    return out


def main():
    npz, key = sys.argv[1], sys.argv[2]
    s0, s1 = int(sys.argv[3]), int(sys.argv[4])
    D = float(sys.argv[5]) if len(sys.argv) > 5 else 12.0
    ppm = int(sys.argv[6]) if len(sys.argv) > 6 else 10
    srcs = tuple((sys.argv[7] if len(sys.argv) > 7 else 'dop,refl,pw').split(','))
    name = sys.argv[8] if len(sys.argv) > 8 else f'{key}_{s0}_{s1}'
    f = np.load(ND / npz)
    ref = f[key]
    lines = {}
    t, nr = tangents_closed(ref)
    idx = np.arange(len(ref))
    for k, col in (('EL', (0, 255, 0)), ('ER', (255, 60, 60))):
        if k in f.files:
            lines[k] = (offsets_of(f[k], ref, nr, idx), col)
    out = strip_panels(ref, s0, s1, D, ppm, ppm, srcs, lines)
    p = ND / 'review' / f'strip_{name}.png'
    out.save(p); print(p, out.size)


if __name__ == '__main__':
    main()
