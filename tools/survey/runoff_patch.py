"""Partial re-export of a surveyed layout: regenerate ONLY what depends on the barrier, run-off and kerb anchors
(anchors/<layout>_barriers.json, <layout>_runoff_inventory.json, <layout>_kerbs.json), keeping the road exactly as
shipped (centreline, white lines, surface and crown heights, camber). For a machine without the survey intermediates
(surface.npz, strips_lap.npz) that circuit_export.export needs; SURVEY_DATA/<layout>/lap.npz (shipped_lap.py) gives
the lap's station count (the kerbs' station spacing is the export's: DS_EXPORT).

What it regenerates, with circuit_export's / runoff_inventory's / finish_survey's own functions:
  kerbs          (first) per side the rows where the kerb anchors give another kerb start (white line + inner) or
                 width (outer - inner, clipped 0.3 m short of the barrier) than the shipped one (> KERB_TOL): there
                 start, width, kerbH/kerbRamp/kerbDrop (finish_survey.kerb_profiles), and the road heights at the new
                 positions (crown x7 at start/8 .. 7 start/8, roadY at start, outerY at the outer edge) read from the
                 shipped cross-section's road points (centre, crown x7, roadY, outerY: linear between them, as the game
                 draws the road and the kerb plane). Where the outer edge stays (<= KERB_TOL) outerY and every height
                 beyond the kerb are kept bit for bit; where it moves inward the run-off heights are re-read at their new
                 fractions of the run like a barrier move (below). The run widths and `wall` do not depend on the kerb
                 (wall = white line + run), and the bands start at the kerb's outer edge (runoff_inventory), so beyond
                 an unmoved outer edge nothing changes. It refuses an outer edge that moves outward or a kerb that
                 appears where there was none (the road beyond the shipped kerb needs the surface), and kerb ends or
                 schemes that change the layout file's <C>_KERBS line.
  sections.bin   every row: run widths (barrier_runs over the anchors, gaps of a station or two filled), the run-off
                 surface and paint bands (sections_from_inventory: the inventory tiles the lap, so it sets every
                 row, band ends at the inventory's exact boundaries to 0.01 cell; then finish_survey.clean_sections)
  profile.bin    per side the barrier offset `wall` (white line + run width) and, at stations whose run width
                 changes, the heights that are sampled at fractions of the run (nearY, midY, farY at 1/4, 1/2, 3/4;
                 wallY at the barrier; shelfY 3 m beyond it): these are terrain heights (strips_lap.npz), which are not
                 here, so they are re-read from the shipped cross-section at the new positions (linear between the
                 shipped samples, level beyond them). Everything else is kept bit for bit.
  <layout js>    the <C>_ZONES line (zones_patch.py)
It refuses (says why) a change it cannot make from the shipped assets: a barrier that would clip a kerb (the kerb's
outer road height needs the surface), or one that moves where a pit lane lies beyond it (the lane's heights need the
terrain).

Exactness: with the anchors the assets were exported from, every file comes out byte-identical (all four layouts).
That needs the export's s0_index to more than the handoffs' 0.1 mm (shipped_lap.S0_EXPORT), and two rules: a run
width counts as unchanged where the shipped 1 mm value is a rounding of the anchors' (Spa's shipped widths round some
exact half-millimetre ties either way), and there the shipped `wall` is kept (the export added the run to a float64
white line; float32 white line + run is off by an ulp at some stations).

    python runoff_patch.py <layout> [--check]      layouts: spa sarthe nordschleife nurburgring24h
    --check   only report what would change: per side the windows of stations whose run width changes (largest
              change), the sections rows whose bands change, the profile columns, the zones line
"""
import argparse
import json
import zlib

import numpy as np

import circuit_export as CE
import export_survey as X
import finish_survey as FS
import runoff_inventory as INV
import shipped_lap as SL
import zones_patch as ZP
from common import DATA

STEP = INV.STEP             # m: band cells (every surveyed layout's BAND_STEP)
TIE = 1e-9                  # m: float noise about a half-millimetre rounding tie
KERB_TOL = 1e-4             # m: a kerb start / width / outer edge within this of the shipped one is unchanged (float32)
# The station spacing the export placed the kerbs (and their profiles) with, where it is not lap.npz's: Le Mans kept the
# old lap's L / n (13624.359 m, HANDOFF_sarthe.md) after a local re-sample; fitted to the shipped taper rows, with which
# every shipped kerb start and width is reproduced to 1e-6 m (lap.npz's mean chord, 1.0000054, is off by up to 4 cm).
DS_EXPORT = {'sarthe': 1.000026326}
FRACS = (0.25, 0.5, 0.75, 1.0)      # nearY, midY, farY, wallY: fractions of the run beyond the kerb (export)
SHELF = 3.0                 # m beyond the barrier: shelfY (export)


def windows(idx, n):
    """Stretches of consecutive stations (round the lap) -> [(first, last)]."""
    if not len(idx):
        return []
    cut = np.flatnonzero(np.diff(idx) > 1)
    out = [[int(idx[a]), int(idx[b])] for a, b in zip(np.r_[0, cut + 1], np.r_[cut, len(idx) - 1])]
    if len(out) > 1 and out[0][0] == 0 and out[-1][1] == n - 1:
        out[0][0] = out.pop()[0] - n
    return out


def pit_stations(layout, s0, n):
    """Lap stations beside a pit lane (anchors/<layout>_pitlane.json), per side."""
    path = CE.ANCHORS / f'{layout}_pitlane.json'
    J = json.load(open(path, encoding='utf-8')) if path.exists() else {}
    out = {}
    for side in 'LR':
        if J.get(side):
            p = np.asarray(J[side]['outer'], float)
            sl = CE.unwrap((p[:, 0] - s0) % n, n)
            out[side] = np.arange(np.ceil(sl.min()), np.floor(sl.max()) + 1).astype(int) % n
    return out


def resample(e_old, y_old, e_new):
    """Heights y_old at offsets e_old (n, k) re-read at e_new (n, j): linear, level beyond the ends."""
    out = np.empty(e_new.shape)
    tie = np.arange(e_old.shape[1]) * 1e-6          # a zero run puts the samples on one spot
    for i in range(len(e_new)):
        out[i] = np.interp(e_new[i] + tie, e_old[i] + tie, y_old[i])
    return out


def road_at(d_old, y_old, d_new):
    """Road heights y_old at offsets d_old (n, k; increasing) re-read at d_new (n, j) inside them: linear."""
    out = np.empty(d_new.shape)
    for i in range(len(d_new)):
        out[i] = np.interp(d_new[i], d_old[i], y_old[i])
    return out


def kerb_patch(P, lapd, kerbs, layout):
    """(profile with the kerb anchors' starts and widths, report): see the module notes (kerbs)."""
    n = len(P)
    lk = dict(lapd, ds=DS_EXPORT.get(layout, float(lapd['ds'])))
    Q = P.copy()
    rep = dict(sides=[], refuse=[])
    for k, side in enumerate('LR'):
        b = 1 + FS.SIDE * k
        col = lambda name: b + FS.COL[name]
        w, wall = P[:, col('stripe')].astype(float), P[:, col('wall')].astype(float)
        s_old, w_old = P[:, col('start')].astype(float), P[:, col('width')].astype(float)
        present, inner, outer, _, _ = CE.kerbs_on_lap(kerbs, lk, side)
        start = np.where(present, w + inner, w)
        width = np.where(present, np.clip(np.minimum(outer - inner, wall - 0.3 - start), 0, None), 0.0)
        s32, w32 = start.astype(np.float32), width.astype(np.float32)
        ch = np.flatnonzero((np.abs(s32 - s_old) > KERB_TOL) | (np.abs(w32 - w_old) > KERB_TOL))
        rep['sides'].append(dict(side=side, windows=windows(ch, n), changed=len(ch)))
        if not len(ch):
            continue
        e_old = s_old + np.where(w_old > 0, w_old, 0)
        e_new = s32.astype(float) + np.where(w32 > 0, w32, 0)
        moved = ch[np.abs(e_new - e_old)[ch] > KERB_TOL]
        out = moved[(e_new > e_old + KERB_TOL)[moved] | (w_old[moved] <= 0)]
        if len(out):
            rep['refuse'].append(f'{side}: a kerb outer edge moves outward (or a kerb appears) at lap stations '
                                 f'{windows(out, n)}: the road there needs the surface (circuit_export.py)')
            continue
        # the shipped road points across the white line and the kerb, outward from the centre
        crown = [col(f'crown{j}') for j in range(7)]
        d_old = np.c_[np.zeros(len(ch)), s_old[ch, None] * np.arange(1, 8) / 8, s_old[ch], e_old[ch] + 1e-6]
        y_old = np.c_[P[ch, 0], P[ch][:, crown], P[ch, col('roadY')], P[ch, col('outerY')]].astype(float)
        sn = s32[ch].astype(float)
        Q[ch, col('start')], Q[ch, col('width')] = s32[ch], w32[ch]
        Q[np.ix_(ch, crown)] = road_at(d_old, y_old, sn[:, None] * np.arange(1, 8) / 8)
        Q[ch, col('roadY')] = road_at(d_old, y_old, sn[:, None])[:, 0]
        kp = FS.kerb_profiles(Q.copy(), kerbs, lk['ds'])
        for c in ('kerbH', 'kerbRamp', 'kerbDrop'):
            Q[ch, col(c)] = kp[ch, col(c)]
        if len(moved):
            # the outer edge moves inward: the road height there, and the run-off heights at their new fractions of
            # the run (barrier unchanged), re-read from the shipped cross-section (outer edge, near .. shelf)
            jm = np.searchsorted(ch, moved)
            Q[moved, col('outerY')] = road_at(d_old[jm], y_old[jm], e_new[moved, None])[:, 0]
            at = lambda end: np.stack([end + np.maximum(wall[moved] - end, 0) * f for f in FRACS] + [wall[moved] + SHELF], 1)
            names = ['outerY'] + FS.HEIGHT_COLS
            ya = P[moved][:, [col(c) for c in names]].astype(float)
            Q[np.ix_(moved, [col(c) for c in FS.HEIGHT_COLS])] = resample(
                np.c_[e_old[moved], at(e_old[moved])], ya, np.c_[e_new[moved], at(e_new[moved])])[:, 1:]
    return Q, rep


def kerb_out(P):
    """Per station and side, where the run-off bands start: the kerb's outer edge beyond the white line, or 0
    (runoff_inventory._kerb_out, on these rows)."""
    out = np.zeros((len(P), 2))
    for k in range(2):
        b = 1 + FS.SIDE * k
        stripe, start, width = P[:, b], P[:, b + 1], P[:, b + 2]
        out[:, k] = np.where(width > 0, np.maximum(start + width - stripe, 0), 0)
    return out


def kerbs_line(layout, kerbs):
    """The layout file's <C>_KERBS line as circuit_export writes it from these anchors, and the shipped one."""
    const = ZP.FILES[layout][1]
    runs = [dict(side=side, from_=round(kk['shape'][0][0], 1), to=round(kk['shape'][-1][0], 1), scheme=kk['scheme'])
            for side in 'LR' for kk in kerbs if kk['side'] == side]
    line = (f'const {const}_KERBS = {json.dumps([dict(side=r["side"], from_=r["from_"], to=r["to"], scheme=r["scheme"]) for r in runs])};'
            .replace('"from_"', '"from"'))
    lines = (CE.CIRCUITS / ZP.FILES[layout][0]).read_bytes().decode('utf-8').split('\n')
    old = [l for l in lines if l.startswith(f'const {const}_KERBS = ')]
    return line, old[0] if len(old) == 1 else None


def regenerate(layout):
    """(new profile, new sections rows, report) from the shipped assets and the anchors."""
    P = X.unpack_rows((CE.ASSETS / f'{layout}_profile.bin').read_bytes(), FS.COLUMNS)
    rows = json.loads(zlib.decompress((CE.ASSETS / f'{layout}_sections.bin').read_bytes(), -15))
    n = len(rows)
    lapd = dict(np.load(DATA / layout / 'lap.npz'))
    if len(lapd['centre']) != n or len(P) != n:
        raise SystemExit(f'{layout}: lap.npz ({len(lapd["centre"])}), profile ({len(P)}) and sections ({n}) disagree')
    if abs(float(lapd['s0_index']) - SL.S0_EXPORT[layout]) > 1e-3:
        raise SystemExit(f'{layout}: lap.npz is not the shipped lap (s0_index), see shipped_lap.py')
    s0 = lapd['s0_index'] = SL.S0_EXPORT[layout]      # the export's, to the precision the run widths pin it
    B = json.load(open(CE.ANCHORS / f'{layout}_barriers.json', encoding='utf-8'))
    run, _ = CE.barriers_from_json(B, lapd, n)
    if run is None:
        raise SystemExit(f'{layout}: the barrier anchors do not cover the lap on both sides')
    INV.check(INV.load(layout), layout, n)
    kerbs = CE.load_kerbs(layout)
    pits = pit_stations(layout, s0, n)
    # the kerbs first: the barrier step below then works on the patched kerb rows
    P, krep = kerb_patch(P, lapd, kerbs, layout)
    Q = P.copy()
    rep = dict(sides=[], refuse=list(krep['refuse']), kerbs=krep['sides'])
    line, shipped = kerbs_line(layout, kerbs)
    if line != shipped:
        rep['refuse'].append(f'the kerb anchors change the {ZP.FILES[layout][0]} kerbs line (kerb ends or schemes)')
    for k, side in enumerate('LR'):
        b = 1 + FS.SIDE * k
        col = lambda name: b + FS.COL[name]
        w, start, width = P[:, col('stripe')], P[:, col('start')], P[:, col('width')]
        old = np.array([r[k] for r in rows])
        new = np.round(run[:, k], 3)
        # changed: the shipped width (1 mm) is not a rounding of the anchors' (a half-millimetre tie either way is)
        ch = np.flatnonzero(np.abs(run[:, k] - old) > 0.0005 + TIE)
        # the barrier offset: white line + run (float32, as exported); the shipped value where the run is unchanged
        wall = P[:, col('wall')].astype(float)
        wall[ch] = w[ch].astype(float) + run[ch, k]
        Q[ch, col('wall')] = wall[ch]
        # the kerb ends 0.3 m short of the barrier (export): a kerb it would clip (or free) needs the full export
        present, inner, outer, _, _ = CE.kerbs_on_lap(kerbs, lapd, side)
        kw = lambda wl: np.where(present, np.clip(np.minimum(outer - inner, wl - 0.3 - start), 0, None), 0.0)
        clip = ch[np.abs(kw(wall) - kw(P[:, col('wall')].astype(float)))[ch] > 1e-4]
        if len(clip):
            rep['refuse'].append(f'{side}: the barrier would change kerb widths at lap stations {windows(clip, n)}')
        pit = np.intersect1d(ch, pits.get(side, []))
        if len(pit):
            rep['refuse'].append(f'{side}: run widths change beside the pit lane at lap stations {windows(pit, n)}')
        # heights sampled across the run: re-read from the shipped cross-section at the new positions
        end = (start + width).astype(float)[ch]
        names = FS.HEIGHT_COLS
        y_old = P[ch][:, [col(c) for c in names]].astype(float)

        def at(wl):
            r = np.maximum(wl - end, 0.0)
            return np.stack([end + r * f for f in FRACS] + [wl + SHELF], 1)
        if len(ch):
            Q[np.ix_(ch, [col(c) for c in names])] = resample(at(P[ch, col('wall')].astype(float)), y_old, at(wall[ch]))
        win = [(a0, a1, float(np.abs(new[np.arange(a0, a1 + 1) % n] - old[np.arange(a0, a1 + 1) % n]).max()))
               for a0, a1 in windows(ch, n)]
        rep['sides'].append(dict(side=side, windows=win, changed=len(ch),
                                 max=max([m for _, _, m in win], default=0.0)))
        for i in ch:
            rows[i][k] = float(new[i])
    # the run-off bands: every row from the inventory (it tiles the lap), then the export's clean-up
    secs = INV.sections_from_inventory(rows=[[r[0], r[1], [], [], [], []] for r in rows], kerb=kerb_out(Q),
                                       circuit=layout)
    secs = FS.clean_sections(secs, STEP, float(lapd['ds']))
    return Q, secs, rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('layout', choices=list(ZP.FILES))
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    layout = a.layout
    prof, sec = CE.ASSETS / f'{layout}_profile.bin', CE.ASSETS / f'{layout}_sections.bin'
    P = X.unpack_rows(prof.read_bytes(), FS.COLUMNS)
    rows = json.loads(zlib.decompress(sec.read_bytes(), -15))
    Q, secs, rep = regenerate(layout)
    n = len(rows)
    for s in rep['kerbs']:
        print(f'{layout} {s["side"]}: kerb start / width changes at {s["changed"]} stations' +
              (f' {s["windows"]}' if s['changed'] else ''))
    for s in rep['sides']:
        print(f'{layout} {s["side"]}: run width changes at {s["changed"]} stations' +
              (f', largest {s["max"]:.3f} m' if s['changed'] else ''))
        for a0, a1, mx in s['windows']:
            print(f'    lap {a0}..{a1} ({a1 - a0 + 1} stations), largest {mx:.3f} m')
    cols = [FS.NAMES[(j - 1) % FS.SIDE] + ' ' + 'LR'[(j - 1) // FS.SIDE] for j in range(1, FS.COLUMNS)
            if not np.array_equal(P[:, j].view('<u4'), Q[:, j].view('<u4'))]
    if not np.array_equal(P[:, 0].view('<u4'), Q[:, 0].view('<u4')):
        cols.insert(0, 'centre height')
    print(f'{layout}: profile columns changed: {", ".join(cols) or "none"}')
    for k, side in enumerate('LR'):
        bands = [i for i in range(n) if secs[i][2 + k] != rows[i][2 + k] or secs[i][4 + k] != rows[i][4 + k]]
        widths = [i for i in range(n) if secs[i][k] != rows[i][k]]
        print(f'{layout} {side}: sections rows changed: run width {len(widths)}, bands {len(bands)}'
              + (f' {windows(np.array(bands), n)}' if bands else ''))
    for r in rep['refuse']:
        print('REFUSED ' + r)
    if rep['refuse']:
        raise SystemExit(f'{layout}: needs the full export (circuit_export.py); nothing written')
    if a.check:
        changed, summary, _ = ZP.apply(layout, check=True, verify=False)
        print(f'{layout}: zones {summary}' + (' (would change)' if changed else ' (unchanged)'))
        return
    pb, sb = X.pack_rows(Q), X.pack_json(secs)
    for path, data in ((prof, pb), (sec, sb)):
        if path.read_bytes() != data:
            path.write_bytes(data)
            print(f'  wrote {path.relative_to(CE.REPO)}')
    # the zones line, checked against the profile just written
    changed, summary, path = ZP.apply(layout, check=False, verify=True)
    print(f'{layout}: zones {summary}' + (f'; wrote {path.relative_to(CE.REPO)}' if changed else ' (unchanged)'))


if __name__ == '__main__':
    main()
