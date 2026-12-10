"""Spa-Francorchamps: straightened colour strips beyond each road edge, for run-off/kerb/barrier classification.

Rows every ROW m along the centreline; columns at E (m beyond the side's white-line centre, negative = on the road).
Flights: 2024 (sharp), 2025p, 2026 RGB and 2026 colour-infrared (band 0 = NIR).  -> SURVEY_DATA/spa/strips.npz (uint8)
Heights (MNT 2021-22, MNT 2013-14, MNS 2021-22) on the same grid, float32.

On the game lap: python spa_strips.py --lap  -> strips_lap.npz.
Review images: python spa_strips.py --render [flight]  -> spa/review/strip_<flight>_<k>.png, 500 m per image.
"""
import sys

import numpy as np
from PIL import Image, ImageDraw

from common import DATA, tangents_closed
from spa_sources import frame, ortho
from spa_surface import grid_sampler

ROW = 0.5
E = np.arange(-4.0, 70.0 + 1e-9, 0.25)
FLIGHTS = ('2024', '2025p', '2026', '2026ir')
GRIDS = (('MNT_2021_2022', 't21'), ('MNT_2013_2014', 't13'), ('MNS_2021_2022', 's21'))


def row_frames(c, wl, wr, step=ROW):
    """Centre, left normal and widths interpolated at stations 0, step, 2 step, ... of the closed centreline."""
    n = len(c)
    t, nv = tangents_closed(c)
    s = np.arange(0, n, step)
    i0 = np.floor(s).astype(int) % n; i1 = (i0 + 1) % n; u = (s - np.floor(s))[:, None]
    lerp = lambda a: a[i0] * (1 - u[:, 0] if a.ndim == 1 else 1 - u) + a[i1] * (u[:, 0] if a.ndim == 1 else u)
    nn = lerp(nv); nn /= np.hypot(nn[:, 0], nn[:, 1])[:, None]
    return s, lerp(c), nn, lerp(wl), lerp(wr)


def points(cc, nn, w, side):
    d = side * (w[:, None] + E[None, :])
    return cc[:, None, :] + nn[:, None, :] * d[..., None]


def run(src='planform.npz', dst='strips.npz'):
    fr = frame()
    P = np.load(DATA / 'spa' / src)
    s, cc, nn, wl, wr = row_frames(P['centre'], P['wl'], P['wr'])
    out = dict(s=s, e=E)
    pts = {'L': points(cc, nn, wl, +1), 'R': points(cc, nn, wr, -1)}
    for f in FLIGHTS:
        o = ortho(fr, 'ortho' + f)
        for side, Q in pts.items():
            v = o.sample(Q[..., 0], Q[..., 1])
            out[f'{f}{side}'] = np.where(np.isfinite(v), np.clip(v, 0, 1) * 255, 0).astype(np.uint8)
        print(f, flush=True)
    for name, key in GRIDS:
        g = grid_sampler(fr, name)
        for side, Q in pts.items():
            out[f'{key}{side}'] = g(Q[..., 0], Q[..., 1]).astype(np.float32)
        print(name, flush=True)
    np.savez_compressed(DATA / 'spa' / dst, **out)


def render(flight='2024', rows_per=1000):
    X = np.load(DATA / 'spa' / 'strips.npz')
    L, R, s = X[f'{flight}L'], X[f'{flight}R'], X['s']
    img = np.concatenate([R[:, ::-1], np.zeros((len(s), 6, 3), np.uint8) + 255, L], axis=1)[::-1]   # travel up
    n = len(s)
    for k in range(0, n, rows_per):
        a, b = n - min(n, k + rows_per), n - k
        im = Image.fromarray(img[a:b]).resize((img.shape[1] * 2, (b - a)), Image.NEAREST)
        dr = ImageDraw.Draw(im)
        for r in range(0, b - a, 20):
            st = s[n - 1 - (a + r)]
            dr.text((2, r), '%d' % st, fill=(255, 255, 0))
        p = DATA / 'spa' / 'review' / f'strip_{flight}_{k // rows_per:02d}.png'
        im.save(p)
    print('rendered', (n + rows_per - 1) // rows_per)


if __name__ == '__main__':
    if '--render' in sys.argv:
        render(*(a for a in sys.argv[1:] if a != '--render'))
    elif '--lap' in sys.argv:
        run('lap.npz', 'strips_lap.npz')       # on the game lap (station 0 = control line)
    else:
        run()


def render_heights(k, rows_per=1000, flight='2024'):
    """Ortho strip beside the object-height strip (MNS - MNT 2021-22: 0 m black .. 2 m white, >2 m red)."""
    X = np.load(DATA / 'spa' / 'strips.npz')
    s = X['s']; n = len(s)
    def obj(side):
        h = np.nan_to_num(X[f's21{side}'] - X[f't21{side}'])
        g = (np.clip(h / 2.0, 0, 1) * 255).astype(np.uint8)
        im = np.stack([g, g, g], -1)
        im[h > 2] = (255, 60, 60)
        return im
    a, b = k * rows_per, min(n, (k + 1) * rows_per)
    sep = np.full((b - a, 6, 3), 255, np.uint8)
    o = np.concatenate([X[f'{flight}R'][a:b, ::-1], sep, X[f'{flight}L'][a:b]], 1)
    h = np.concatenate([obj('R')[a:b, ::-1], sep, obj('L')[a:b]], 1)
    img = np.concatenate([o, np.zeros((b - a, 12, 3), np.uint8), h], 1)[::-1]
    im = Image.fromarray(img).resize((img.shape[1] * 2, b - a), Image.NEAREST)
    dr = ImageDraw.Draw(im)
    for r in range(0, b - a, 20):
        dr.text((2, r), '%d' % s[b - 1 - r], fill=(255, 255, 0))
    p = DATA / 'spa' / 'review' / f'strip_obj_{k:02d}.png'
    im.save(p)
    return p
