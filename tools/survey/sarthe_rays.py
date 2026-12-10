"""Centreline normals and their edge hits over a zone of the Sarthe planform (Lambert-93), to check for folds.
    python sarthe_rays.py <name> <s> [half] [mpp] [npz] [flight]      (box of half-size `half` m around centre station s)
    python sarthe_rays.py --all [npz]                                    (fold count over the whole lap, no image)
Rays drawn every station: green/red to the left/right edge hit; yellow where the reconstructed edge point steps
backwards along the measured edge (a fold). Output SURVEY_DATA/sarthe/review/rays_<name>.png."""
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

from common import tangents_closed, resample_closed
from sarthe_sources import frame, SDATA, EPSG
from sarthe_register import shifted_sampler


def folds(f):
    c = f['centre']; t, nv = tangents_closed(c)
    bad = {}
    for nm, w, sg in (('EL', f['wl'], 1), ('ER', f['wr'], -1)):
        D, _ = resample_closed(f[nm], 0.1)
        j = cKDTree(D).query(c + sg * nv * np.nan_to_num(w)[:, None])[1]
        ds = np.diff(np.r_[j, j[0]]); ds = (ds + len(D) // 2) % len(D) - len(D) // 2
        bad[nm] = np.nonzero(ds < 0)[0]
    # normals crossing: consecutive rays whose end points swap order on either side
    return bad


def main(argv):
    if argv[1] == '--all':
        f = np.load(SDATA / (argv[2] if len(argv) > 2 else 'planform.npz'))
        b = folds(f)
        print('folds L', len(b['EL']), b['EL'][:20], ' R', len(b['ER']), b['ER'][:20])
        return
    name = argv[1]; s = int(argv[2]); half = float(argv[3]) if len(argv) > 3 else 40
    mpp = float(argv[4]) if len(argv) > 4 else 0.06; npz = argv[5] if len(argv) > 5 else 'planform.npz'
    flight = argv[6] if len(argv) > 6 else '2025'
    f = np.load(SDATA / npz); fr = frame()
    c = f['centre']; t, nv = tangents_closed(c)
    E, N = fr.native(EPSG, *c[s % len(c)])
    E0, N0, E1, N1 = E - half, N - half, E + half, N + half
    xs = np.arange(E0 + mpp / 2, E1, mpp); ys = np.arange(N1 - mpp / 2, N0, -mpp); X, Y = np.meshgrid(xs, ys)
    a = shifted_sampler(fr, flight)(*fr.local(EPSG, X, Y))
    im = Image.fromarray((np.clip(np.nan_to_num(a), 0, 1) * 200).astype(np.uint8)); dr = ImageDraw.Draw(im)

    def px(P):
        e, n = fr.native(EPSG, P[:, 0], P[:, 1]); return np.c_[(e - E0) / mpp, (N1 - n) / mpp]
    for nm, col in (('EL', (0, 255, 0)), ('ER', (255, 60, 60))):
        dr.line([tuple(p) for p in px(f[nm])], fill=col, width=1)
    q = px(c)
    inside = np.nonzero((q[:, 0] > -30) & (q[:, 0] < im.width + 30) & (q[:, 1] > -30) & (q[:, 1] < im.height + 30))[0]
    b = folds(f); bad = set(b['EL'].tolist()) | set(b['ER'].tolist())
    for i in inside:
        p0 = q[i]
        for w, sg, col in ((f['wl'][i], 1, (120, 255, 120)), (f['wr'][i], -1, (255, 150, 150))):
            if np.isfinite(w):
                p1 = px((c[i] + sg * nv[i] * w)[None])[0]
                dr.line([tuple(p0), tuple(p1)], fill=(255, 255, 0) if i in bad else col, width=1)
        dr.ellipse([p0[0] - 2, p0[1] - 2, p0[0] + 2, p0[1] + 2], fill=(255, 0, 255))
        if i % 5 == 0:
            dr.text((p0[0] + 3, p0[1] - 12), str(i), fill=(255, 255, 0))
    p = SDATA / 'review' / f'rays_{name}.png'; im.save(p)
    print(p, im.size, 'folds in view:', sorted(bad & set(inside.tolist())))


if __name__ == '__main__':
    main(sys.argv)
