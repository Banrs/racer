"""Last export step for a surveyed circuit: kerb cross-sections, smooth run-off and barrier heights, and run-off
surface and paint maps without classifier noise.

spa_export.py calls finish() on what it has measured, before writing the assets. The same step can also be applied to
assets written before it existed (profile rows of 39 columns), without the survey data:

    python finish_survey.py spa          (rewrites src/assets/spa_profile.bin and spa_sections.bin once; it refuses a
                                          profile that already has the finished layout)

What it does, and why (HANDOFF.md section 4):

Kerbs (4b). The survey mesh used to lay each kerb on the road plane, so kerbs looked flat. A kerb now has a cross-
section: it starts flush at its inner edge, rises over `ramp` m to `h` m above the road plane, runs at that height to
its outer edge, and steps down by `drop` m over FOOT m to what lies beyond. The values come from the kerb's `profile`
in anchors/<circuit>_kerbs_inventory.json (copied into <circuit>_kerbs.json by kerb_build.py), else DEFAULT_KERB.
LiDAR cannot resolve a few centimetres, so the heights are set by hand from onboard footage, never measured from it.
DEFAULT_KERB is the common modern circuit kerb (flush inner edge, about 50 mm at the outer edge); kerbs without their
own profile are NOT yet checked against onboards. The height fades in over the first TAPER_H m of width, so a
tapered kerb end comes down to the road with its width.

Heights (4c). The run-off, barrier-base and shelf heights were raw LiDAR terrain samples per station, bumpy at
3-5 cm RMS second difference where the road is 1 mm. Each is smoothed as an offset from the road plane at the kerb's
outer edge (so the road's grade and camber are untouched): a running median over MEDIAN m removes single-station
spikes, then a robust Whittaker smoother with the cut-off wavelengths in WAVELENGTH (longer further out) removes the
short-wave noise and keeps banks and ditches longer than that.

Run-off surfaces and paint (4a). The surface classes and paint come from a per-pixel photo classification, so photo
noise, shadows and cars became islands and ragged edges. Per side, on the (station x 0.25 m cell) grid inside the
run: a majority filter (MODE_S stations x MODE_E cells) evens the boundaries, then every connected patch smaller than
MIN_AREA m2 (MIN_PAINT m2 for paint) is given to the classes around it. Paint keeps thin lines: its majority filter
runs along the track only. This cleans the classifier's output; it does not replace the hand-checked run-off inventory
the handoff asks for (anchors/<circuit>_runoff_inventory.json), which needs the photo strips and onboards.
"""
import json
import sys
import zlib
from pathlib import Path

import numpy as np
from scipy import ndimage

import export_survey as X
from fitspline import robust_whittaker, lam_for_wavelength

REPO = Path(__file__).resolve().parents[2]
ASSETS = REPO / 'src' / 'assets'
ANCHORS = Path(__file__).parent / 'anchors'

OLD_COLUMNS, COLUMNS = 39, 45
OLD_SIDE, SIDE = 19, 22
# per side (SIDE columns): stripe, kerbStart, kerbWidth, wall, crown x7, roadY, kerbH, kerbRamp, kerbDrop, outerY,
# nearY, midY, farY, wallY, shelfY, lane (the shelf's outer offset where a pit lane lies beyond the barrier, else 0)
DEFAULT_KERB = {'h': 0.05, 'ramp': 0.35, 'drop': 0.05}
TAPER_H = 0.6               # m of kerb width over which the height comes in at a tapered end
MEDIAN = 7                  # m, running median before smoothing
FEATURE, FEATURE_WL, FEATURE_PAD = 0.12, 3.5, 8   # m off, m wavelength, stations
WAVELENGTH = {'nearY': 10.0, 'midY': 12.0, 'farY': 16.0, 'wallY': 24.0, 'shelfY': 24.0}
MODE_S, MODE_E = 7, 3       # majority window (stations, cells) for surface classes
MODE_PAINT_S = 5            # majority window along the track for paint
MIN_AREA = 6.0              # m2: smaller surface patches are classifier noise
MIN_PAINT = 2.0             # m2: smaller paint patches likewise

HEIGHT_COLS = ['nearY', 'midY', 'farY', 'wallY', 'shelfY']
NAMES = ['stripe', 'start', 'width', 'wall'] + [f'crown{j}' for j in range(7)] + \
        ['roadY', 'kerbH', 'kerbRamp', 'kerbDrop', 'outerY'] + HEIGHT_COLS + ['lane']
COL = {k: j for j, k in enumerate(NAMES)}


def widen(P):
    """39-column rows (per side ... roadY, rise, outerY, near..shelf) -> the finished layout with zero kerb profiles and no lane."""
    n = len(P)
    Q = np.zeros((n, COLUMNS), np.float32)
    Q[:, 0] = P[:, 0]
    for k in range(2):
        a, b = 1 + OLD_SIDE * k, 1 + SIDE * k
        Q[:, b:b + 12] = P[:, a:a + 12]                 # stripe .. roadY
        Q[:, b + 15:b + 21] = P[:, a + 13:a + 19]       # outerY .. shelfY
    return Q


def kerb_profiles(Q, kerbs, ds):
    """Fill kerbH/kerbRamp/kerbDrop per station from the kerbs' profiles (kerbs: <circuit>_kerbs.json entries)."""
    n = len(Q)
    st = np.arange(n) * ds
    for k, side in enumerate('LR'):
        b = 1 + SIDE * k
        h = np.zeros(n); ramp = np.zeros(n); drop = np.zeros(n)
        for kb in kerbs:
            if kb['side'] != side:
                continue
            v = np.asarray(kb['shape'], float)
            m = (st >= v[0, 0]) & (st <= v[-1, 0])
            p = {**DEFAULT_KERB, **(kb.get('profile') or {})}
            h[m], ramp[m], drop[m] = p['h'], p['ramp'], p['drop']
        width = Q[:, b + COL['width']]
        fade = np.clip(width / TAPER_H, 0, 1)
        Q[:, b + COL['kerbH']] = np.where(width > 0, h * fade, 0)
        Q[:, b + COL['kerbRamp']] = np.where(width > 0, np.minimum(ramp, 0.5 * width), 0)
        Q[:, b + COL['kerbDrop']] = np.where(width > 0, np.minimum(drop, h) * fade, 0)
    return Q


def smooth_heights(Q, report=None):
    """Smooth the run-off, barrier-base and shelf heights along the lap as offsets from the centre height (so the
    road's grade is untouched). Stiff (WAVELENGTH) where the ground is even; where a pass at that stiffness misses a
    real feature (a bank, a ditch, the foot of a slope: more than FEATURE m off the median) the smoother is made
    supple (FEATURE_WL) over that stretch and FEATURE_PAD m either side, so the feature keeps its height and only
    its noise goes."""
    ref = Q[:, 0].astype(float)
    n = len(Q)
    for k in range(2):
        b = 1 + SIDE * k
        for name in HEIGHT_COLS:
            y = Q[:, b + COL[name]].astype(float)
            r = ndimage.median_filter(y - ref, size=MEDIAN, mode='wrap')
            z, _ = robust_whittaker(r, np.ones(n), lam_for_wavelength(WAVELENGTH[name]))
            miss = ndimage.maximum_filter1d((np.abs(r - z) > FEATURE).astype(float), 2 * FEATURE_PAD + 1, mode='wrap')
            soft = np.clip(ndimage.gaussian_filter1d(miss, FEATURE_PAD / 2, mode='wrap') * 2, 0, 1)
            wl = np.exp(np.log(WAVELENGTH[name]) * (1 - soft) + np.log(FEATURE_WL) * soft)
            z, _ = robust_whittaker(r, np.ones(n), lam_for_wavelength(wl))
            out = ref + z
            if report is not None:
                report.append(('LR'[k], name, rough(y), rough(out), float(np.abs(out - y).max()), float(soft.mean())))
            Q[:, b + COL[name]] = out
    return Q


def rough(y):
    d2 = np.roll(y, -1) - 2 * y + np.roll(y, 1)
    return float(np.sqrt((d2 ** 2).mean()))


def _rle_decode(runs, ncell, fill):
    out = np.full(ncell, fill, np.int16)
    start = 0
    for j in range(0, len(runs), 2):
        end = X.cell_end(runs[j])
        out[start:min(end, ncell)] = runs[j + 1]
        start = end
    return out


def _mode(grid, valid, size, labels):
    """Majority label in a (stations, cells) window, among valid cells, wrapping along the lap."""
    best = np.full(grid.shape, -1, np.int16); top = np.full(grid.shape, -1.0)
    for lab in labels:
        c = ndimage.uniform_filter(((grid == lab) & valid).astype(np.float32), size=size, mode=('wrap', 'nearest'))
        # ties keep the cell's own label
        c = c + 1e-4 * (grid == lab)
        better = c > top
        best[better] = lab; top[better] = c[better]
    return np.where(valid, best, grid)


def _drop_islands(grid, valid, min_cells, labels):
    """Give every connected patch of a label smaller than min_cells to the labels around it (nearest cell)."""
    small = np.zeros(grid.shape, bool)
    for lab in labels:
        cc, nlab = ndimage.label((grid == lab) & valid)
        if not nlab:
            continue
        # patches that cross the lap's start join their other end (wrap along the stations)
        first, last = cc[0], cc[-1]
        for a, b2 in set(zip(first[(first > 0) & (last > 0)], last[(first > 0) & (last > 0)])):
            cc[cc == b2] = a
        size = np.bincount(cc.ravel())
        small |= (cc > 0) & (size[cc] < min_cells)
    if not small.any():
        return grid
    keep = valid & ~small
    _, (ii, jj) = ndimage.distance_transform_edt(~keep, sampling=(1.0, 0.25), return_indices=True)
    out = grid.copy()
    out[small] = grid[ii[small], jj[small]]
    return out


def clean_sections(rows, step, ds, report=None):
    """rows: sections JSON rows [runL, runR, bandsL, bandsR, paintL, paintR]. Returns cleaned rows (same format)."""
    n = len(rows)
    out = [list(r) for r in rows]
    cell_area = step * ds
    for k in range(2):
        ncell = [int(np.ceil(r[k] / step)) for r in rows]
        span = max(ncell) + 1
        valid = np.arange(span)[None, :] < np.asarray(ncell)[:, None]
        surf = np.stack([_rle_decode(r[2 + k], span, X.SURF_GRASS) for r in rows])
        paint = np.stack([_rle_decode(r[4 + k], span, 0) for r in rows])
        surf0, paint0 = surf.copy(), paint.copy()
        # the kerb's own cells (paved, unpainted, from the white line) are left as they are
        labels = (X.SURF_GRASS, X.SURF_GRAVEL, X.SURF_RUNOFF)
        surf = _mode(surf, valid, (MODE_S, MODE_E), labels)
        surf = _drop_islands(surf, valid, MIN_AREA / cell_area, labels)
        paved = valid & (surf == X.SURF_RUNOFF)
        paint = np.where(paved, paint, 0)
        plabels = tuple(int(v) for v in np.unique(paint))
        paint = _mode(paint, paved, (MODE_PAINT_S, 1), plabels)
        paint = _drop_islands(paint, paved, MIN_PAINT / cell_area, plabels)
        paint = np.where(paved, paint, 0)
        if report is not None:
            report.append(('LR'[k], float((surf != surf0)[valid].mean()), float((paint != paint0)[valid].mean())))
        # a boundary the clean-up left where it was keeps its exact position (a fraction of a cell, if it had one)
        for i in range(n):
            out[i][2 + k] = X.with_fractions(X.bands_rle(surf[i], step, ncell[i]), X.run_edges(rows[i][2 + k]))
            out[i][4 + k] = X.with_fractions(X.bands_rle(paint[i], step, ncell[i]), X.run_edges(rows[i][4 + k]))
    return out


def finish(profile39, sections, kerbs, ds, step, lane=None, verbose=True):
    """Profile rows of 39 columns and sections rows as spa_export.py measured them -> (45-column profile, sections).
    lane: optional (n, 2) per side (offset from the centreline of the pit lane's outer edge, or 0; lane height): the
    shelf runs out to it at that height, unsmoothed (a pit lane is laid level, not a noisy bank)."""
    rep_h, rep_s = [], []
    Q = smooth_heights(kerb_profiles(widen(profile39), kerbs, ds), rep_h)
    if lane is not None:
        for k in range(2):
            b = 1 + SIDE * k
            on = lane[k][0] > Q[:, b + COL['wall']]
            Q[:, b + COL['lane']] = np.where(on, lane[k][0], 0)
            Q[:, b + COL['shelfY']] = np.where(on, lane[k][1], Q[:, b + COL['shelfY']])
    S = clean_sections(sections, step, ds, rep_s)
    if verbose:
        print('heights: RMS second difference per station, before -> after (m), largest change (m)')
        for side, name, a, b, mx, soft in rep_h:
            print(f'  {side} {name:6s} {a:.4f} -> {b:.4f}   max {mx:.3f}   supple over {100 * soft:.0f} % of the lap')
        print('run-off cells changed: surface / paint')
        for side, a, b in rep_s:
            print(f'  {side} {100 * a:.1f} % / {100 * b:.1f} %')
    return Q, S


def main(circuit):
    prof = ASSETS / f'{circuit}_profile.bin'; secs = ASSETS / f'{circuit}_sections.bin'
    C = X.unpack_rows((ASSETS / f'{circuit}_centerline.bin').read_bytes(), 2).astype(float)
    n = len(C)
    values = len(zlib.decompress(prof.read_bytes(), -15)) // 4
    if values == n * COLUMNS:
        raise SystemExit(f'{prof.name} already has the {COLUMNS}-column layout: it has been finished')
    if values != n * OLD_COLUMNS:
        raise SystemExit(f'{prof.name} does not match the centreline ({n} stations)')
    P = X.unpack_rows(prof.read_bytes(), OLD_COLUMNS).copy()
    ds = float(np.hypot(*(np.roll(C, -1, 0) - C).T).sum()) / n
    rows = json.loads(zlib.decompress(secs.read_bytes(), -15))
    layout = (REPO / 'src' / 'world' / 'circuits' / f'{circuit}_layout.js').read_text(encoding='utf-8')
    step = float(layout.split(f'{circuit.upper()}_BAND_STEP = ')[1].split(';')[0])
    kerbs = json.load(open(ANCHORS / f'{circuit}_kerbs.json', encoding='utf-8'))['kerbs']
    Q, S = finish(P, rows, kerbs, ds, step)
    prof.write_bytes(X.pack_rows(Q))
    secs.write_bytes(X.pack_json(S))
    print(f'wrote {prof.name} ({COLUMNS} columns) and {secs.name}')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'spa')
