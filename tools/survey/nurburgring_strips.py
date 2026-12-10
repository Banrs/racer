"""Nürburgring phase 2 step 3: straightened strips beyond each road edge on the game lap
(SURVEY_DATA/<name>/strips_lap.npz), for the kerb sheets, the run-off inventory, barriers and structures.

Rows every ROW m of lap station (lap.npz, station 0 on the control line); columns at E = m beyond each side's white-line
centre (negative = on the road), along the lap centre's normals (as spa_strips.py / sarthe_strips.py).
  <flight>L / <flight>R  uint8 RGB (L is the left of travel, to be mirrored for display like the Spa strips):
      2023       the LVermGeoRP DOP20 2023 (0.20 m, leaf-on) with the registration shift field
                 (nurburgring_register.dop_shift) that puts it on the 2025 LiDAR (median 0.07 m): the only 20 cm
                 flight (historical RLP flights are 40 cm). Out of date on the four resurfaced zones
                 (nurburgring_register.STALE: Fuchsroehre, Adenauer Forst, Kesselchen, Pflanzgarten).
      2025lidar  the 2025 LiDAR ground reflectance (March 2025, leaf-off, 0.1 m cells, dB -16..0 -> grey): the current
                 state of paint and surfaces, and an independent check (other sensor, date and shadows).
  `flights` lists them, sharpest first (measured, see the end of the run).
  tL / tR                float32 ground heights (m): the LiDAR ground, holes filled from the DGM1 2025 (1 m).
                         cfg terrain_key = 't'.
    python nurburgring_strips.py <layout>                    -> strips_lap.npz
    python nurburgring_strips.py <layout> --render <flight> s0 s1 -> SURVEY_DATA/<name>/review/strip_<flight>_<s0>.png
"""
import sys

import numpy as np
from PIL import Image, ImageDraw

import nurburgring_ground as NG
from common import tangents_closed
from nurburgring_sources import frame

ROW = 0.5
E = np.arange(-4.0, 70.0 + 1e-9, 0.25)
FLIGHTS = ('2023', '2025lidar')
CHUNK = 1500
DB_LO, DB_HI = -16.0, 0.0


def row_frames(c, wl, wr, step=ROW):
    """Centre, left normal and widths at stations 0, step, 2 step, ... of the closed centreline."""
    n = len(c)
    t, nv = tangents_closed(c)
    s = np.arange(0, n, step)
    i0 = np.floor(s).astype(int) % n; i1 = (i0 + 1) % n; u = (s - np.floor(s))
    lerp = lambda a: a[i0] * (1 - u if a.ndim == 1 else (1 - u)[:, None]) + a[i1] * (u if a.ndim == 1 else u[:, None])
    nn = lerp(nv); nn /= np.hypot(nn[:, 0], nn[:, 1])[:, None]
    return s, lerp(c), nn, lerp(wl), lerp(wr)


def points(cc, nn, w, side):
    d = side * (w[:, None] + E[None, :])
    return cc[:, None, :] + nn[:, None, :] * d[..., None]


def samplers(fr, c):
    from nurburgring_raster import DopMosaic
    from nurburgring_register import dop_shift
    D = DopMosaic(fr, shift=dop_shift())
    R = NG.Reflectance(fr)
    G = NG.Ground(fr)
    M = NG.dgm1(fr, c)

    def lidar(x, y):
        g = (np.clip((NG.reflectance_db(R.value(x, y)) - DB_LO) / (DB_HI - DB_LO), 0, 1))
        return np.repeat(g[..., None], 3, -1)

    def ground(x, y):
        z = G.value(x, y)
        h = np.isnan(z)
        if h.any():
            z = np.where(h, M.sample(x, y), z)
        return z
    return [('2023', D.sample, 'rgb'), ('2025lidar', lidar, 'rgb'), ('t', ground, 'z')]


def run(name):
    fr = frame()
    P = np.load(NG.out_dir(name) / 'lap.npz')
    s, cc, nn, wl, wr = row_frames(P['centre'], P['wl'], P['wr'])
    out = dict(s=s, e=E, flights=np.array(FLIGHTS))
    pts = {'L': points(cc, nn, wl, +1), 'R': points(cc, nn, wr, -1)}
    for key, smp, kind in samplers(fr, P['centre']):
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
            extra = ('' if kind == 'rgb' else ', NaN %.4f %%' % (100 * np.isnan(a).mean())) if kind != 'rgb' else \
                ', black (no data) %.3f %%' % (100 * (a.max(-1) == 0).mean())
            print(f'{name} {key}{side}{extra}', flush=True)
    for k, v in out.items():
        if v.dtype.kind == 'f' and k not in ('s', 'e'):
            assert not np.isnan(v).all()
    assert np.all(np.diff(s) > 0)
    np.savez_compressed(NG.out_dir(name) / 'strips_lap.npz', **out)
    print('written', NG.out_dir(name) / 'strips_lap.npz', len(s), 'rows x', len(E), 'columns')


def render(name, flight, s0, s1):
    X = np.load(NG.out_dir(name) / 'strips_lap.npz')
    s = X['s']
    a, b = int(np.searchsorted(s, s0)), int(np.searchsorted(s, s1))
    L, R = X[f'{flight}L'][a:b], X[f'{flight}R'][a:b]
    img = np.concatenate([R[:, ::-1], np.zeros((b - a, 6, 3), np.uint8) + 255, L], axis=1)[::-1]   # travel up, R mirrored
    im = Image.fromarray(img).resize((img.shape[1] * 2, (b - a) * 2), Image.NEAREST)
    dr = ImageDraw.Draw(im)
    for r in range(0, b - a, 20):
        dr.text((2, r * 2), '%d' % s[b - 1 - r], fill=(255, 255, 0))
    d = NG.out_dir(name) / 'review'
    d.mkdir(exist_ok=True)
    p = d / f'strip_{flight}_{int(s0)}.png'
    im.save(p)
    print('rendered', p, im.size)
    return p


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    nm = NG.layout_name(args[0])
    if '--render' in sys.argv:
        render(nm, args[1], float(args[2]), float(args[3]))
    else:
        run(nm)
