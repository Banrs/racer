"""Circuit de la Sarthe: straightened strips beyond each road edge on the game lap (SURVEY_DATA/sarthe/strips_lap.npz),
for the kerb sheets, the run-off inventory, barriers and structures.

Rows every ROW m of lap station (lap.npz, station 0 on the control line); columns at E = m beyond each side's
white-line centre (negative = on the road), along the lap centre's normals (as spa_strips.py).
  <flight>L / <flight>R  uint8 RGB, the co-registered flights (sarthe_register.shifted_sampler): 2025 (9 Jul 2025),
                         2022, 2019; `flights` lists them, the current one first and the independent check second.
  2025irL / 2025irR      the 2025 colour-infrared tiles (R = NIR, G = red, B = green), same flight as 2025 RGB, so
                         shifted with 2025's field. Not in `flights` (false colour).
  tL / tR                float32 ground heights (m, IGN69): LiDAR HD ground/deck (sarthe_ground.py), holes filled
                         from IGN's LiDAR HD MNT 1 m (same survey). cfg terrain_key = 't'.
  sL / sR                float32 LiDAR top surface (every real return, per 0.5 m cell max): sL - tL is the height
                         of barriers, fences, walls, trees, buildings. NaN where no return.
    python sarthe_strips.py                 -> strips_lap.npz
    python sarthe_strips.py --render [fl]   -> SDATA/review/strip_<fl>_<k>.png, 500 m per image (R mirrored, travel up)
    python sarthe_strips.py --objects [k..] -> SDATA/review/strip_obj_<k>.png: 2025 beside the object height (sL - tL)
"""
import sys

import numpy as np
from PIL import Image, ImageDraw

from sarthe_sources import frame, SDATA, ortho
from sarthe_register import shifted_sampler, load as load_register
from sarthe_ground import GroundMosaic, mnt_1m
from scipy.spatial import cKDTree

ROW = 0.5
E = np.arange(-4.0, 70.0 + 1e-9, 0.25)
FLIGHTS = ('2025', '2022', '2019')
CHUNK = 2000


def row_frames(c, wl, wr, step=ROW):
    """Centre, left normal and widths at stations 0, step, 2 step, ... of the closed centreline (spa_strips.py)."""
    from common import tangents_closed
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


def ir_sampler(fr):
    """2025 colour-infrared tiles with the 2025 RGB flight's shift field (the same flight)."""
    o = ortho(fr, '2025ir')
    reg = load_register()
    tree = cKDTree(reg['ref']); t = reg['2025']

    def sample(x, y):
        x = np.asarray(x, float); y = np.asarray(y, float)
        d = t[tree.query(np.column_stack([x.ravel(), y.ravel()]))[1]]
        return o.sample(x + d[:, 0].reshape(x.shape), y + d[:, 1].reshape(y.shape))
    return sample


def run():
    fr = frame()
    P = np.load(SDATA / 'lap.npz')
    s, cc, nn, wl, wr = row_frames(P['centre'], P['wl'], P['wr'])
    out = dict(s=s, e=E, flights=np.array(FLIGHTS))
    pts = {'L': points(cc, nn, wl, +1), 'R': points(cc, nn, wr, -1)}
    srcs = [(f, shifted_sampler(fr, f), 'rgb') for f in FLIGHTS] + [('2025ir', ir_sampler(fr), 'rgb')]
    mnt = mnt_1m(fr)
    srcs += [('t', GroundMosaic(fr, 'z', fill=mnt.sample).sample, 'z'), ('s', GroundMosaic(fr, 'top').sample, 'z')]
    for key, smp, kind in srcs:
        for side, Q in pts.items():
            shape = Q.shape[:2] + ((3,) if kind == 'rgb' else ())
            a = np.zeros(shape, np.uint8) if kind == 'rgb' else np.full(shape, np.nan, np.float32)
            for r0 in range(0, len(Q), CHUNK):
                q = Q[r0:r0 + CHUNK]
                v = smp(q[..., 0], q[..., 1])
                if kind == 'rgb':
                    a[r0:r0 + CHUNK] = np.where(np.isfinite(v), np.clip(v[..., :3], 0, 1) * 255, 0).astype(np.uint8)
                else:
                    a[r0:r0 + CHUNK] = v
            out[f'{key}{side}'] = a
            extra = '' if kind == 'rgb' else ', NaN %.3f %%' % (100 * np.isnan(a).mean())
            print(f'{key}{side}{extra}', flush=True)
    np.savez_compressed(SDATA / 'strips_lap.npz', **out)
    print('written', SDATA / 'strips_lap.npz', len(s), 'rows x', len(E), 'columns')


def render(flight='2025', rows_per=1000):
    X = np.load(SDATA / 'strips_lap.npz')
    L, R, s = X[f'{flight}L'], X[f'{flight}R'], X['s']
    img = np.concatenate([R[:, ::-1], np.zeros((len(s), 6, 3), np.uint8) + 255, L], axis=1)[::-1]   # travel up
    n = len(s)
    (SDATA / 'review').mkdir(exist_ok=True)
    for k in range(0, n, rows_per):
        a, b = n - min(n, k + rows_per), n - k
        im = Image.fromarray(img[a:b]).resize((img.shape[1] * 2, (b - a)), Image.NEAREST)
        dr = ImageDraw.Draw(im)
        for r in range(0, b - a, 20):
            dr.text((2, r), '%d' % s[n - 1 - (a + r)], fill=(255, 255, 0))
        im.save(SDATA / 'review' / f'strip_{flight}_{k // rows_per:02d}.png')
    print('rendered', (n + rows_per - 1) // rows_per, 'images of', flight)


def render_objects(k, rows_per=1000, flight='2025'):
    """2025 strip beside the LiDAR object height (sL - tL: 0 m black .. 2 m white, > 2 m red), 500 m per image."""
    X = np.load(SDATA / 'strips_lap.npz')
    s = X['s']; n = len(s)

    def obj(side):
        h = np.nan_to_num(X[f's{side}'] - X[f't{side}'])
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
    p = SDATA / 'review' / f'strip_obj_{k:02d}.png'
    im.save(p)
    return p


if __name__ == '__main__':
    if '--render' in sys.argv:
        render(*(a for a in sys.argv[1:] if a != '--render'))
    elif '--objects' in sys.argv:
        ks = [int(a) for a in sys.argv[1:] if a != '--objects'] or range(28)
        for k in ks:
            print(render_objects(k))
    else:
        run()
