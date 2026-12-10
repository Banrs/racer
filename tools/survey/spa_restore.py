"""Spa-Francorchamps: rebuild SURVEY_DATA/spa from the committed game assets and the public sources, on a machine
without the original survey folder.

The committed centreline (src/assets/spa_centerline.bin) is the lap in the game frame: local survey frame minus C0,
the control line's position. C0 is not stored, so it is found again:
  1. a rigid fit of the centreline to the OSM lap (OSM is good to a metre or so), then
  2. a translation search matching the committed road heights (profile column 0 + DATUM) to the SPW MNT 2021-22
     LiDAR along the whole lap (the lap climbs and falls 100 m, so heights pin the plan position to centimetres).

Then:
  lap.npz       centre (local frame), wl, wr (white-line offsets from the profile), C0, s0_index, L, ds
  planform.npz  the same line in planform stations (the lap starts at planform station S0_INDEX; anchors such as
                spa_barriers.json are in planform stations)
  surface.npz   F21/off lanes rebuilt from the committed profile (centre and crown points), so spa_export.py
                reproduces the accepted road exactly
  grid/         MNT 2021-22, MNT 2013-14 and MNS 2021-22 blocks along the corridor (spw.fetch_blocks)
  ortho<flight>/ orthophoto tiles along the corridor (spw.wms_tile; 500 m, 2000 px, EPSG:31370)

    python spa_restore.py register | fetch | lap | all
"""
import json
import sys
import zlib
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

import export_survey as X
import spw
from common import DATA
from spa_sources import frame, osm_lap

REPO = Path(__file__).resolve().parents[2]
ASSETS = REPO / 'src' / 'assets'
SPA = DATA / 'spa'
DATUM = 350.0
S0_INDEX = 6625.80          # planform station of the control line (HANDOFF.md section 3)
CORRIDOR = 80.0             # m either side of the centreline fetched
BLOCK = 50                  # m, LiDAR blocks (spa_surface.grid_sampler reads 50 m blocks)
TILE, TILE_PX = 500, 2000   # orthophoto tiles (spa_sources.ortho)
FLIGHTS = {'2024': 'ORTHO_2024', '2025p': 'ORTHO_2025_PRINTEMPS', '2026': 'ORTHO_2026_PRINTEMPS',
           '2026ir': 'ORTHO_2026_PRINTEMPS_IR', '2025e': 'ORTHO_2025_ETE'}


def assets():
    C = X.unpack_rows((ASSETS / 'spa_centerline.bin').read_bytes(), 2).astype(float)
    raw = zlib.decompress((ASSETS / 'spa_profile.bin').read_bytes(), -15)
    cols = len(raw) // 4 // len(C)
    P = X.unpack_rows((ASSETS / 'spa_profile.bin').read_bytes(), cols).astype(float)
    return C, P, cols


def register():
    fr = frame()
    C, P, _ = assets()
    o, _ = osm_lap(fr)
    tree = cKDTree(o)
    R, T = np.eye(2), o.mean(0) - C.mean(0)
    for _ in range(80):
        d, j = tree.query(C @ R.T + T)
        w = d < np.percentile(d, 90)
        a, b = C[w], o[j[w]]
        ma, mb = a.mean(0), b.mean(0)
        U, _, Vt = np.linalg.svd((a - ma).T @ (b - mb)); R = Vt.T @ U.T; T = mb - ma @ R.T
    rot = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    print(f'OSM fit: C0 = {T.round(3)}, rotation {rot:.4f} deg (the game frame is the survey frame: expect ~0)')
    pick = np.arange(0, len(C), 4)
    pts, game = C[pick], P[pick, 0] + DATUM
    to3812 = fr.from_local(3812)

    def score(T, offs):
        # point-major order: each request covers a short stretch of the lap (a wide extent times out)
        Q = (pts[:, None] + T + offs[None, :, :]).reshape(-1, 2)
        x, y = to3812.transform(Q[:, 0], Q[:, 1])
        xy = np.column_stack([x, y])
        h = np.concatenate([spw.identify(spw.SERVICES['MNT_2021_2022'][0], xy[k:k + 2000]) for k in range(0, len(xy), 2000)])
        r = h.reshape(len(pts), len(offs)).T - game[None]
        r = r - np.nanmedian(r, 1, keepdims=True)
        return np.sqrt(np.nanmean(np.clip(r, -0.5, 0.5) ** 2, 1))

    for span, step in ((1.2, 0.3), (0.3, 0.075), (0.075, 0.025)):
        g = np.arange(-span, span + 1e-9, step)
        offs = np.array([[a, b] for a in g for b in g])
        sc = score(T, offs)
        k = int(np.argmin(sc))
        T = T + offs[k]
        print(f'height search +-{span} m: best offset {offs[k].round(3)}, RMS {sc[k] * 100:.1f} cm (worst {sc.max() * 100:.1f} cm)')
    SPA.mkdir(parents=True, exist_ok=True)
    json.dump({'C0': T.tolist(), 'note': 'control line in the local frame, from spa_restore.register'},
              open(SPA / 'restore_C0.json', 'w'))
    return T


def corridor_xy(step=10.0):
    C, P, cols = assets()
    C0 = np.array(json.load(open(SPA / 'restore_C0.json'))['C0'])
    c = C + C0
    t = np.roll(c, -1, 0) - np.roll(c, 1, 0); t /= np.hypot(*t.T)[:, None]
    nv = np.column_stack([-t[:, 1], t[:, 0]])
    k = np.arange(0, len(c), 2)
    off = np.arange(-CORRIDOR, CORRIDOR + 1e-9, step)
    Q = c[k, None, :] + nv[k, None, :] * off[None, :, None]
    return Q.reshape(-1, 2)


def fetch():
    fr = frame()
    Q = corridor_xy()
    x, y = fr.from_local(3812).transform(Q[:, 0], Q[:, 1])
    blocks = sorted({(int(np.floor(a / BLOCK) * BLOCK), int(np.floor(b / BLOCK) * BLOCK)) for a, b in zip(x, y)})
    # each point's neighbours too: bilinear samples at block edges need the next block
    blocks = sorted({(bx + dx * BLOCK, by + dy * BLOCK) for bx, by in blocks for dx in (-1, 0, 1) for dy in (-1, 0, 1)})
    x2, y2 = fr.from_local(31370).transform(Q[:, 0], Q[:, 1])
    tiles = sorted({(int(np.floor(a / TILE) * TILE), int(np.floor(b / TILE) * TILE)) for a, b in zip(x2, y2)})
    print(len(tiles), 'orthophoto tiles per flight;', len(blocks), 'LiDAR blocks per grid', flush=True)
    from concurrent.futures import ThreadPoolExecutor
    # photos first (the barrier and run-off reading needs them most), then the LiDAR grids
    for f, layer in FLIGHTS.items():
        folder = SPA / f'ortho{f}'
        with ThreadPoolExecutor(4) as ex:
            list(ex.map(lambda t: spw.wms_tile(layer, (t[0], t[1], t[0] + TILE, t[1] + TILE), TILE_PX,
                                               folder / f'{t[0]}_{t[1]}.png'), tiles))
        print(f, 'done', flush=True)
    for name in ('MNT_2021_2022', 'MNS_2021_2022', 'MNT_2013_2014'):
        spw.fetch_blocks(name, blocks, BLOCK, SPA / 'grid')
        print(name, 'done', flush=True)


def lap():
    C, P, cols = assets()
    side = (cols - 1) // 2
    C0 = np.array(json.load(open(SPA / 'restore_C0.json'))['C0'])
    n = len(C)
    c = C + C0
    L = float(np.hypot(*(np.roll(c, -1, 0) - c).T).sum())
    wl, wr = P[:, 1], P[:, 1 + side]
    d = dict(centre=c, wl=wl, wr=wr, C0=c[0].copy(), s0_index=S0_INDEX, L=L, ds=L / n)
    np.savez(SPA / 'lap.npz', **d)
    # planform: planform station s is lap station s - S0_INDEX (mod n)
    sp = (np.arange(n) - S0_INDEX) % n
    i0 = np.floor(sp).astype(int); u = (sp - i0)[:, None]; i1 = (i0 + 1) % n
    lerp = lambda a: a[i0] * (1 - u[:, 0]) + a[i1] * u[:, 0] if a.ndim == 1 else a[i0] * (1 - u) + a[i1] * u
    np.savez(SPA / 'planform.npz', centre=lerp(c), wl=lerp(wl), wr=lerp(wr))
    # road surface lanes from the profile: right crown (outer to inner), centre, left crown
    k = lambda s, j: 1 + side * s + j
    offs, hs = [], []
    for j in range(6, -1, -1):
        offs.append(-P[:, k(1, 1)] * (j + 1) / 8); hs.append(P[:, k(1, 4 + j)])
    offs.append(np.zeros(n)); hs.append(P[:, 0])
    for j in range(7):
        offs.append(P[:, k(0, 1)] * (j + 1) / 8); hs.append(P[:, k(0, 4 + j)])
    off = np.stack(offs, 1); F = np.stack(hs, 1) + DATUM
    np.savez(SPA / 'surface.npz', F21=F, off=off)
    print(f'lap {L:.2f} m, {n} stations; planform, surface written')


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if what in ('register', 'all'):
        register()
    if what in ('lap', 'all'):
        lap()
    if what in ('fetch', 'all'):
        fetch()
