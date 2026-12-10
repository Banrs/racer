"""Centreline normals and their edge hits over a box (EPSG:25832), on the LiDAR reflectance or the DOP: the fold check
by eye at tight corners. Every centre station's ray to each edge is drawn (green left, red right; YELLOW where the
reconstructed edge point steps backward along the measured edge, i.e. a fold), centre stations in magenta.

    python nurburgring_rays.py <npz> <name> <E0> <N0> <E1> <N1> [mpp] [lidar|dop]
    -> SURVEY_DATA/nurburgring/review/rays_<name>.png
"""
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

from common import tangents_closed, resample_closed
from nurburgring_sources import ND, frame, EPSG
from nurburgring_view import make_sampler


def main():
    npz, name = sys.argv[1], sys.argv[2]
    E0, N0, E1, N1 = map(float, sys.argv[3:7])
    mpp = float(sys.argv[7]) if len(sys.argv) > 7 else 0.1
    src = sys.argv[8] if len(sys.argv) > 8 else 'lidar'
    fr = frame()
    f = np.load(ND / npz)
    xs = np.arange(E0 + mpp / 2, E1, mpp); ys = np.arange(N1 - mpp / 2, N0, -mpp)
    X, Y = np.meshgrid(xs, ys)
    a = np.clip(np.nan_to_num(make_sampler(src, fr)(X, Y)), 0, 1)
    im = Image.fromarray((a * 200).astype(np.uint8)); dr = ImageDraw.Draw(im)

    def px(P):
        e, n = fr.native(EPSG, P[:, 0], P[:, 1])
        return np.c_[(np.asarray(e) - E0) / mpp, (N1 - np.asarray(n)) / mpp]
    c = f['centre']; t, nv = tangents_closed(c)
    for nm, col in (('EL', (0, 255, 0)), ('ER', (255, 60, 60))):
        dr.line([tuple(p) for p in px(f[nm])], fill=col, width=1)
    q = px(c)
    inside = np.nonzero((q[:, 0] > -30) & (q[:, 0] < im.width + 30) & (q[:, 1] > -30) & (q[:, 1] < im.height + 30))[0]
    bad = set()
    for nm, w, sg in (('EL', f['wl'], 1), ('ER', f['wr'], -1)):
        D, _ = resample_closed(f[nm], 0.1)
        j = cKDTree(D).query(c + sg * nv * np.nan_to_num(w)[:, None])[1]
        ds = np.diff(np.r_[j, j[0]]); ds = (ds + len(D) // 2) % len(D) - len(D) // 2
        bad |= set(np.nonzero(ds < 0)[0].tolist())
    for i in inside:
        p0 = q[i]
        for w, sg, col in ((f['wl'][i], 1, (120, 255, 120)), (f['wr'][i], -1, (255, 150, 150))):
            if np.isfinite(w):
                b = px((c[i] + sg * nv[i] * w)[None])[0]
                dr.line([tuple(p0), tuple(b)], fill=(255, 255, 0) if i in bad else col, width=1)
        dr.ellipse([p0[0] - 1.5, p0[1] - 1.5, p0[0] + 1.5, p0[1] + 1.5], fill=(255, 0, 255))
        if i % 20 == 0:
            dr.text((p0[0] + 3, p0[1] + 3), str(i), fill=(255, 0, 255))
    p = ND / 'review' / f'rays_{name}.png'
    p.parent.mkdir(parents=True, exist_ok=True)
    im.save(p)
    print(p, im.size, 'folds (centre stations, whole lap):', sorted(bad))


if __name__ == '__main__':
    main()
