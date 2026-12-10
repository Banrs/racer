"""Write a surveyed circuit's game assets (generic driver; formats in export_survey.py). Drivers: spa_export.py,
sarthe_export.py, nurburgring_export.py.

Inputs, for a circuit `name` (SURVEY_DATA/<name>/ and tools/survey/anchors/):
  lap.npz          centre (n, 2: local frame, station 0 on the control line, 1 m apart), wl, wr (white-line centre
                   offsets), C0, s0_index (planform index of lap station 0), L, ds
  surface.npz      <surface_key> (n, lanes) road heights on the lanes `off` (surface.py)
  strips_lap.npz   s (rows, lap stations), e (columns, m beyond each white-line centre), <terrain_key>L/R terrain
                   heights on that grid (float32); for kerb sheets and the classifier, <flight>L/R colour (uint8) and
                   optionally `flights` (common.strip_flights)
  anchors/<name>_barriers.json        barrier lines in planform stations (spa_barriers_work/build.py format)
  anchors/<name>_kerbs.json           hand-annotated kerbs (kerb_build.py), lap stations
  anchors/<name>_runoff_inventory.json  run-off zones (runoff_inventory.py), lap stations; required when the
                   circuit has no photo classifier (classifier=False), and then it must tile the whole lap
  anchors/<name>_pitlane.json         optional pit lane beyond the barrier
Outputs: src/assets/<name>_centerline.bin, <name>_profile.bin, <name>_sections.bin and src/world/circuits/<layout_js>
exporting <CONST>_GEOMETRY, _TURNS, _BAND_STEP, _SECTIONS, _ZONES, _KERBS.
"""
import json
import os
from pathlib import Path

import numpy as np

import export_survey as X
import finish_survey as FS
import runoff as RO
import runoff_inventory as INV
from common import DATA

HERE = Path(__file__).parent
# anchors folder; SURVEY_ANCHORS overrides it (dry runs with stand-in anchors only; default off)
ANCHORS = Path(os.environ.get('SURVEY_ANCHORS') or HERE / 'anchors')
REPO = HERE.parents[1]
ASSETS = REPO / 'src' / 'assets'
CIRCUITS = REPO / 'src' / 'world' / 'circuits'
KERB_PAD_S = 6.0           # m along the track beyond a kerb's ends where kerb colour is the kerb's (see export)
KERB_PAD_E = 0.5           # m beyond a kerb's outer edge likewise
# 'none': no barrier within the strip (the run width stays the anchors' e, e.g. 70 m); the game draws nothing there
GAME_BARRIER = {'armco': 'armco', 'wall': 'wall', 'wallFence': 'wallFence', 'tires': 'tires', 'pitwall': 'pitwall',
                'fence': 'wallFence', 'none': 'none'}
STEP_BREAK = 1.5           # m: two runs whose ends meet further apart than this step (the game draws no barrier between)


def unwrap(sl, n):
    """Lap stations of a polyline's vertices (mod n), unwrapped so they increase along it."""
    return np.r_[sl[0], sl[0] + np.cumsum(((np.diff(sl) + n / 2) % n) - n / 2)]


def barrier_runs(B, lapd, n):
    """Barrier polylines in planform stations (s, e) -> lap stations. The lap re-samples the planform from the
    control line with the same spacing, so a planform station s is lap station s - s0_index (mod n); e is measured
    from the same white lines. Returns per lap station and side: e (NaN where no run reaches), game type, and the
    index of the run in B[side] (-1 where none reaches)."""
    s0 = lapd['s0_index']
    run = np.full((n, 2), np.nan); types = np.full((n, 2), 'armco', dtype=object); rid = np.full((n, 2), -1)
    for k, side in enumerate('LR'):
        for j, r in enumerate(B.get(side, [])):
            p = np.asarray(r['pts'], float)
            sl = unwrap((p[:, 0] - s0) % n, n)
            st = np.arange(np.ceil(sl.min()), np.floor(sl.max()) + 1)
            e = np.interp(st, sl, p[:, 1])
            ii = st.astype(int) % n
            # where two runs share a station (their joint), the nearer one is the barrier the cars meet
            near = np.isnan(run[ii, k]) | (e < run[ii, k])
            run[ii[near], k] = e[near]; types[ii[near], k] = GAME_BARRIER[r['type']]; rid[ii[near], k] = j
        # catch-fenced stretches (the anchors' fence ranges): a wall there carries the fence
        for f0, f1 in B.get('fence', {}).get(side, []):
            st = np.arange(np.ceil(f0 - s0), np.floor(f1 - s0) + 1).astype(int) % n
            types[st[types[st, k] == 'wall'], k] = 'wallFence'
    return run, types, rid


def barriers_from_json(B, lapd, n):
    """(run width per lap station and side, game barrier type) from the anchors (barrier_runs), gaps of a station
    or two between runs filled along the lap; (None, None) if more than 1 % of a side is not covered."""
    run, types, _ = barrier_runs(B, lapd, n)
    for k in range(2):
        bad = np.isnan(run[:, k])
        if bad.mean() > 0.01:
            return None, None
        if bad.any():
            x = np.arange(n)
            run[bad, k] = np.interp(x[bad], x[~bad], run[~bad, k], period=n)
    return run, types


def load_barriers(name, lapd):
    """(run width per lap station and side, game barrier type, the anchors) from anchors/<name>_barriers.json, or
    (None, None, None)."""
    path = ANCHORS / f'{name}_barriers.json'
    if not path.exists():
        return None, None, None
    B = json.load(open(path, encoding='utf-8'))
    run, types = barriers_from_json(B, lapd, len(lapd['centre']))
    if run is None:
        print(f'barriers: anchors/{name}_barriers.json does not yet cover the lap on both sides')
    return run, types, B


def load_kerbs(name):
    path = ANCHORS / f'{name}_kerbs.json'
    return json.load(open(path, encoding='utf-8'))['kerbs'] if path.exists() else []


def kerbs_on_lap(kerbs, lapd, side):
    """Per lap station, one side's hand-annotated kerbs: present, inner, outer (m beyond the white-line centre),
    scheme (1 red/white, 2 red/yellow, 3 yellow/blue), and the side's kerbs."""
    n, ds = len(lapd['centre']), lapd['ds']
    kj = [k for k in kerbs if k['side'] == side]
    present = np.zeros(n, bool); inner = np.full(n, np.nan); outer = np.full(n, np.nan); scheme = np.zeros(n, int)
    st = np.arange(n) * ds
    for k in kj:
        v = np.asarray(k['shape'], float)
        m = (st >= v[0, 0]) & (st <= v[-1, 0])
        if (present & m).any():
            raise ValueError('kerbs overlap on side %s at %s' % (side, k['id']))
        present |= m
        inner[m] = np.interp(st[m], v[:, 0], v[:, 1]); outer[m] = np.interp(st[m], v[:, 0], v[:, 2])
        scheme[m] = {'redWhite': 1, 'redYellow': 2, 'yellowBlue': 3}[k['scheme']]
    return present, inner, outer, scheme, kj


def pit_lane(name, lapd, side, w, wall, T, datum):
    """The pit lane beyond the barrier on one side (anchors/<name>_pitlane.json, planform stations, hand-read on the
    strips and plans): per lap station the lane's outer edge as an offset from the centreline (0 where there is no
    lane) and the lane's height (LiDAR terrain across the lane, median, smoothed along it)."""
    path = ANCHORS / f'{name}_pitlane.json'
    n = len(lapd['centre'])
    out, y = np.zeros(n), np.zeros(n)
    if not path.exists():
        return out, y
    J = json.load(open(path, encoding='utf-8')).get(side)
    if not J:
        return out, y
    p = np.asarray(J['outer'], float)
    sl = unwrap((p[:, 0] - lapd['s0_index']) % n, n)
    st = np.arange(np.ceil(sl.min()), np.floor(sl.max()) + 1)
    ii = st.astype(int) % n
    e_out = np.interp(st, sl, p[:, 1])
    on = np.zeros(n, bool); on[ii] = True
    eo = np.zeros(n); eo[ii] = e_out
    run = wall - w
    # heights across the lane, 0.5 m inside both its edges
    frac = np.linspace(0, 1, 7)[None, :]
    eq = (run + 0.5)[:, None] + (np.maximum(eo - run - 1.0, 0.1))[:, None] * frac
    h = np.nanmedian(T.at_stations(eq), axis=1) - datum
    from fitspline import robust_whittaker, lam_for_wavelength
    z, _ = robust_whittaker(np.where(on, h, np.nan), on.astype(float), lam_for_wavelength(20.0))
    out[on] = w[on] + eo[on]
    y[on] = z[on]
    return out, y


def old_fit(lapd, path, report=True):
    """Rigid fit (centroids, then ICP) of the previous game layout (old_layout.mjs dump) onto the surveyed lap.
    Returns dict(O (the dump), R, T (old map xy -> lap map xy: xy @ R.T + T), xy(old xy) -> lap map xy,
    station(old s) -> lap station (nearest lap point, not unwrapped), residual (m per old point))."""
    from scipy.spatial import cKDTree
    O = json.load(open(path, encoding='utf-8'))
    old = np.asarray(O['pts'], float)
    c = lapd['centre'] - lapd['C0']; ds = float(lapd['ds'])
    tree = cKDTree(c)
    R = np.eye(2); T = c.mean(0) - old.mean(0)
    for it in range(60):
        q = old @ R.T + T; d, j = tree.query(q)
        w = d < max(np.percentile(d, 90), 2.0)
        a, b = old[w], c[j[w]]
        ma, mb = a.mean(0), b.mean(0)
        U, S, Vt = np.linalg.svd((a - ma).T @ (b - mb))
        Rn = Vt.T @ U.T
        if np.linalg.det(Rn) < 0:
            Vt[-1] *= -1; Rn = Vt.T @ U.T
        R = Rn; T = mb - ma @ R.T
    d, _ = tree.query(old @ R.T + T)
    if report:
        print('old layout fit: rotation %.3f deg, shift %.1f, %.1f m; residual median %.2f m, 95%% %.2f m, max %.1f m'
              % (np.degrees(np.arctan2(R[1, 0], R[0, 0])), T[0], T[1], np.median(d), np.percentile(d, 95), d.max()))
    m = len(old); dso = O['length'] / m

    def xy(p):
        return np.asarray(p, float) @ R.T + T

    def station(s):
        i = np.round(np.asarray(s, float) / dso).astype(int) % m
        return tree.query(old[i] @ R.T + T)[1] * ds

    return dict(O=O, R=R, T=T, xy=xy, station=station, residual=d)


def segs_from_old(lapd, path, report=True):
    """Every segment of the circuit's previous game layout (old_layout.mjs dump: straights and corners), moved onto
    the surveyed lap by old_fit, each segment end to its nearest lap station, kept in order. Corners keep id, name
    and minor, with turn `a` and tightest radius `r` measured on the lap; straights are {id, s0, s1} (no r: track.js
    keeps them as position references only)."""
    from common import curvature_closed, circular_smooth
    F = old_fit(lapd, path, report)
    O = F['O']
    c = lapd['centre'] - lapd['C0']; n = len(c); ds = float(lapd['ds'])
    st = np.asarray(F['station']([v for g in O['segs'] for v in (g['s0'], g['s1'])]), float)
    st[0] = ((st[0] + n * ds / 2) % (n * ds)) - n * ds / 2        # the first end near station 0
    st = unwrap(st, n * ds)
    if np.any(np.diff(st) < 0):
        bad = np.flatnonzero(np.diff(st) < 0) // 2
        raise ValueError('old segments out of order after the fit near %s' % [O['segs'][k]['id'] for k in bad[:5]])
    kap = circular_smooth(curvature_closed(c), 3)
    out = []
    for k, g in enumerate(O['segs']):
        s0, s1 = round(float(st[2 * k]), 2), round(float(st[2 * k + 1]), 2)
        e = dict(id=g['id'], s0=s0, s1=s1)
        if 'r' in g:
            span = np.arange(int(round(s0 / ds)), int(round(s1 / ds)) + 1) % n
            e = dict(id=g['id'], name=g.get('name'), s0=s0, s1=s1, a=round(float(np.degrees(np.sum(kap[span]) * ds)), 2),
                     r=round(float(1 / max(np.abs(kap[span]).max(), 1e-6)), 2))
            if g.get('minor'):
                e['minor'] = True
        out.append(e)
    return out


def joint_step(A, B, a, b, s0, n):
    """How far (m, across the track) run B starts from where run A ends: A's last vertex to B's first where they meet
    (within 1.5 m along the lap), else the two lines at the boundary between lap stations a and b (b follows a)."""
    ae, bs = A['pts'][-1], B['pts'][0]
    if abs(((bs[0] - ae[0] + n / 2) % n) - n / 2) <= 1.5:
        return abs(bs[1] - ae[1])
    x = a + (((b - a) % n) / 2)

    def at(r):
        p = np.asarray(r['pts'], float)
        sl = unwrap((p[:, 0] - s0) % n, n)
        c = sl[0] + (x - sl[0]) % n                 # x on or after the run's start; before it if that is nearer
        return np.interp(c - n if c - sl[-1] > sl[0] + n - c else c, sl, p[:, 1])
    return abs(at(B) - at(A))


def barrier_zones(btype, ds, B=None, rid=None, s0=None):
    """Runs of equal barrier type per side: [(side, from, to, type)], or (side, from, to, type, 'step') for a run that
    starts with a step: the game ends the barrier before it rather than draw one across the run-off between the two.
    Zone ends fall midway between stations (ds: the game's station spacing, track.js), so that the game puts every
    station in exactly one zone, as here. With the anchors B (rid, s0: barrier_runs' run index per station, the
    planform station of lap station 0): stations between two runs that meet with a step of more than STEP_BREAK m, or
    next to a 'none' run, have no barrier ('none'), and nor do the anchors' gaps (openings: marshals' gates, junction
    mouths) from the station nearest their start to the one nearest their end."""
    n = len(btype)
    zones = []
    edge = lambda i: round(min(max(i - 0.5, 0), n - 0.5) * ds, 1)
    for k, side in enumerate('LR'):
        t = btype[:, k].copy()
        # a station or two left between two runs (the anchors' rounding) takes the type before it (round the lap)
        for i in range(n):
            if t[i] != t[i - 1] and t[i] != t[(i + 1) % n]:
                t[i] = t[i - 1]
        step = np.zeros(n, bool)
        if B is not None:
            runs, r = B.get(side, []), rid[:, k]
            cov = np.flatnonzero(r >= 0)
            for a, b in zip(cov, np.roll(cov, -1)):
                if r[a] == r[b]:
                    continue
                between = np.arange(a + 1, b if b > a else b + n) % n
                if 'none' in (runs[r[a]]['type'], runs[r[b]]['type']):
                    t[between] = 'none'
                elif joint_step(runs[r[a]], runs[r[b]], a, b, s0, n) > STEP_BREAK:
                    t[between] = 'none'; step[b] = True
            for g0, g1 in B.get('gaps', {}).get(side, []):
                i0, i1 = int(round(g0 - s0)), int(round(g1 - s0))
                if i1 <= i0:            # across the planform origin
                    i1 += n
                t[np.arange(i0 + 1, i1) % n] = 'none'
        start = 0
        for i in range(1, n + 1):
            if i == n or t[i] != t[start] or step[i]:
                zones.append((side, edge(start), edge(i), t[start]) + (('step',) if step[start] else ()))
                start = i
    return zones


def export(cfg):
    """cfg: name, const (JS prefix), layout_js, datum, band_step, surface_key, terrain_key, classifier (False; True
    for Spa's runoff.features flights; or a callable (Xs, side) -> per-pixel (class, paint) in runoff.py's codes),
    corners (callable lapd -> [corner]), barriers (optional callable lapd, Xs -> (run, types), when the anchors
    are missing), header (comment lines for the layout file)."""
    name, datum, step = cfg['name'], cfg['datum'], cfg['band_step']
    D = DATA / name
    lapd = dict(np.load(D / 'lap.npz'))
    S = np.load(D / 'surface.npz')
    Xs = np.load(D / 'strips_lap.npz')
    c = lapd['centre']; n = len(c); wl, wr = lapd['wl'], lapd['wr']
    srf = X.LaneSurface(S[cfg['surface_key']], S['off'])
    e = Xs['e']; ds_row = float(Xs['s'][1] - Xs['s'][0])
    rows = (np.round(np.arange(n) / ds_row).astype(int)) % len(Xs['s'])

    run, btype, B = load_barriers(name, lapd)
    if run is None:
        if not cfg.get('barriers'):
            raise SystemExit(f'{name}: anchors/{name}_barriers.json is missing or does not cover the lap')
        run, btype = cfg['barriers'](lapd, Xs)
        B = None                # (provisional: no runs, steps or gaps)
    kerbs = load_kerbs(name)
    inv_path = INV.path(name)
    if not cfg['classifier']:
        if not inv_path.exists():
            raise SystemExit(f'{name}: no photo classifier, so anchors/{name}_runoff_inventory.json is required')
        INV.check(INV.load(name), name, n)
    profile = np.zeros((n, 39), np.float32)
    profile[:, 0] = srf.at(np.zeros((n, 1)))[:, 0] - datum
    sections = [[0.0, 0.0, None, None, None, None] for _ in range(n)]
    kerb_runs = []
    lanes = [None, None]
    for k, (side, sign, w) in enumerate((('L', 1, wl), ('R', -1, wr))):
        present, inner, outer, scheme, kj = kerbs_on_lap(kerbs, lapd, side)
        start = np.where(present, w + inner, w)
        width = np.where(present, outer - inner, 0.0)
        wall = w + run[:, k]
        # the kerb ends at least 0.3 m short of the barrier
        width = np.clip(np.minimum(width, wall - 0.3 - start), 0, None)
        end = start + width
        frac = (np.arange(1, 8) / 8)[None, :]
        crown = srf.at(sign * start[:, None] * frac) - datum
        roadY = srf.at(sign * start[:, None])[:, 0] - datum
        outerY = srf.at(sign * end[:, None])[:, 0] - datum
        T = X.Terrain(Xs[cfg['terrain_key'] + side], e, ds_row)
        runlen = np.maximum(wall - end, 0.0)
        eq = np.stack([end + runlen * f for f in (0.25, 0.5, 0.75, 1.0)] + [wall + 3.0], 1) - w[:, None]
        ter = T.at_stations(eq) - datum
        lanes[k] = pit_lane(name, lapd, side, w, wall, T, datum)
        base = 1 + 19 * k
        profile[:, base + 0] = w; profile[:, base + 1] = start; profile[:, base + 2] = width; profile[:, base + 3] = wall
        profile[:, base + 4:base + 11] = crown
        profile[:, base + 11] = roadY; profile[:, base + 12] = 0.0; profile[:, base + 13] = outerY
        profile[:, base + 14:base + 19] = ter
        # surface bands from the white-line centre to the barrier
        cells = np.arange(0, e[-1], step) + step / 2
        if cfg['classifier']:
            # True: Spa's flights (runoff.features); or the circuit's own callable (Xs, side) -> per-pixel (cls, paint)
            cls, paint = cfg['classifier'](Xs, side) if callable(cfg['classifier']) else RO.classify(*RO.features(Xs, side))
            cls = RO.mode_filter(cls)
            cls = np.where(cls == RO.UNKNOWN, RO.GRASS, cls)
            paint = RO.paint_filter(paint, cls)
            code = np.where(cls == RO.PAVED, X.SURF_RUNOFF, np.where(cls == RO.GRAVEL, X.SURF_GRAVEL, X.SURF_GRASS))
            col = np.clip(np.searchsorted(e, cells), 0, len(e) - 1)
        # kerb colour the paint classifier picks up at a kerb's ends and just beyond its outer edge is the kerb's own
        # blocks blurred in the photo, not painted run-off: red/yellow within KERB_PAD_S of an end (out to the
        # kerb's outer edge + KERB_PAD_E) or within KERB_PAD_E beyond its edge along it is cleared
        near = np.full(n, -1.0)
        st = np.arange(n) * lapd['ds']
        for kk in kj:
            v = np.asarray(kk['shape'], float)
            m = (st >= v[0, 0] - KERB_PAD_S) & (st <= v[-1, 0] + KERB_PAD_S)
            near[m] = np.maximum(near[m], v[:, 2].max() + KERB_PAD_E)
        for i in range(n):
            if cfg['classifier']:
                lab = code[rows[i], col].copy()
                pnt = paint[rows[i], col].copy()
            else:                       # placeholder: the inventory below sets every band
                lab = np.full(len(cells), X.SURF_GRASS, np.int16)
                pnt = np.zeros(len(cells), np.int16)
            pnt[lab != X.SURF_RUNOFF] = 0
            reach = max(near[i], outer[i] + KERB_PAD_E if present[i] else -1.0)
            if reach > 0:
                pnt[(cells < reach) & ((pnt == RO.PAINT_RED) | (pnt == RO.PAINT_YELLOW))] = 0
            if present[i]:
                lab[(cells < outer[i])] = X.SURF_RUNOFF
                pnt[(cells < outer[i])] = 0
            ncell = int(np.ceil(run[i, k] / step))
            sections[i][2 + k] = X.bands_rle(lab, step, ncell)
            sections[i][4 + k] = X.bands_rle(pnt, step, ncell)
            sections[i][k] = round(float(run[i, k]), 3)
        for kk in kj:
            kerb_runs.append(dict(side=side, from_=round(kk['shape'][0][0], 1), to=round(kk['shape'][-1][0], 1), scheme=kk['scheme']))
    # zone ends at the game's station spacing (the closed float32 centreline it reads, as track.js measures it)
    xy = (c - lapd['C0']).astype(np.float32)
    ds_game = np.linalg.norm(np.diff(np.r_[xy, xy[:1]].astype(float), axis=0), axis=1).mean()
    zones = barrier_zones(btype, ds_game, B, barrier_runs(B, lapd, n)[2], lapd['s0_index']) if B else barrier_zones(btype, ds_game)
    corners = cfg['corners'](lapd)
    # the hand-made run-off inventory replaces the classifier's bands wherever it has zones; the run widths stay the
    # barrier lines'
    if inv_path.exists():
        kerb_out = np.stack([np.where(profile[:, 1 + 19 * k + 2] > 0,
                                      np.maximum(profile[:, 1 + 19 * k + 1] + profile[:, 1 + 19 * k + 2] - profile[:, 1 + 19 * k], 0), 0)
                             for k in (0, 1)], 1)
        sections = INV.sections_from_inventory(rows=sections, kerb=kerb_out, circuit=name)
        print('run-off: bands from the inventory')
    # kerb cross-sections, smooth run-off and barrier heights, run-off maps without classifier islands
    profile, sections = FS.finish(profile, sections, kerbs, lapd['ds'], step, lane=lanes)
    (ASSETS / f'{name}_centerline.bin').write_bytes(X.pack_rows(xy))
    (ASSETS / f'{name}_profile.bin').write_bytes(X.pack_rows(profile))
    (ASSETS / f'{name}_sections.bin').write_bytes(X.pack_json(sections))
    layout = dict(centerlineAsset=f'{name}_centerline.bin', corners=corners)
    turns = [g['id'] for g in corners]
    C = cfg['const']
    js = (''.join('// ' + h + '\n' for h in cfg['header']) +
          f'const {C}_GEOMETRY = {json.dumps(layout, ensure_ascii=False)};\n'
          f'const {C}_TURNS = {json.dumps(turns)};\n'
          f'const {C}_BAND_STEP = {step};\n'
          f"const {C}_SECTIONS = \"{name}_sections.bin\";\n"
          f'const {C}_ZONES = {json.dumps(zones)};\n'
          f'const {C}_KERBS = {json.dumps([dict(side=r["side"], from_=r["from_"], to=r["to"], scheme=r["scheme"]) for r in kerb_runs]).replace(chr(34) + "from_" + chr(34), chr(34) + "from" + chr(34))};\n'
          f'\nexport {{ {C}_GEOMETRY, {C}_TURNS, {C}_BAND_STEP, {C}_SECTIONS, {C}_ZONES, {C}_KERBS }};\n')
    (CIRCUITS / cfg['layout_js']).write_bytes(js.encode('utf-8'))
    print('%s: lap %.3f m, %d stations; kerb runs %d; zones %d; corners %d' % (name, lapd['L'], n, len(kerb_runs), len(zones), len(corners)))
    for g in corners:
        if 'r' in g:            # corners; straights ({id, s0, s1}) are position references only
            print('  %-4s %-24s s %7.1f..%7.1f  turn %7.1f  r %6.1f' % (g['id'], g['name'], g['s0'], g['s1'], g['a'], g['r']))
    return dict(lap=lapd, profile=profile, sections=sections, zones=zones, corners=corners)
