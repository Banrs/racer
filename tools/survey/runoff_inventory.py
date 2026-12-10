"""Run-off inventory: anchors/<circuit>_runoff_inventory.json, the run-off beside the track as zones of bands with
smooth boundaries, edited by hand (HANDOFF.md 4a). The export (circuit_export.py) builds the run-off bands from it
when it exists, instead of from the photo classifier. Circuit default: spa.

Format (stations are lap stations, e is metres from that side's white-line centre):
  {"about": ..., "zones": [{"id", "side": "L"|"R", "s0", "s1",
     "bands": [{"surface": "paved"|"gravel"|"grass", "paint": null|"white"|"red"|"yellow"|"green"|"blue"|"lightBlue",
                "out": [[s, e], ...] | "wall"}, ...],
     "checked": "what it was checked against", "notes": ...}]}
  Zones tile each side without gaps or overlaps (a zone runs from s0 to s1, s1 may pass the lap length). Bands run
  outward from the kerb's outer edge (or the white line where there is no kerb); a band's `out` is its outer boundary,
  interpolated linearly between vertices along s (vertices every few metres follow a curve closely); "wall" runs it
  to the barrier. A band whose out is at or inside the one before has no width there: that is how a band starts or
  ends gradually. Beyond the last band, out to the barrier, is grass.

    python runoff_inventory.py seed [side] [circuit]  write the inventory from the (cleaned) classifier output in
                                               src/assets/<circuit>_sections.bin: one zone per stretch with the same
                                               sequence of bands, boundaries smoothed and thinned to 0.1 m. Every zone
                                               starts with checked = "seed: classifier, not checked".
    python runoff_inventory.py check [circuit]  consistency checks (tiling, monotone s, known names)
"""
import json
import os
import sys
import zlib
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

import export_survey as X
from common import write_anchor

HERE = Path(__file__).parent
# anchors folder; SURVEY_ANCHORS overrides it (dry runs with stand-in anchors only; default off)
ANCHORS = Path(os.environ.get('SURVEY_ANCHORS') or HERE / 'anchors')
REPO = HERE.parents[1]
PATH = HERE / 'anchors' / 'spa_runoff_inventory.json'


def path(circuit='spa'):
    return ANCHORS / f'{circuit}_runoff_inventory.json'
STEP = 0.25
SURF = {'paved': X.SURF_RUNOFF, 'gravel': X.SURF_GRAVEL, 'grass': X.SURF_GRASS}
SURF_NAME = {v: k for k, v in SURF.items()}
PAINT = {None: 0, 'white': 1, 'red': 2, 'yellow': 3, 'green': 4, 'blue': 5, 'lightBlue': 6}
PAINT_NAME = {v: k for k, v in PAINT.items()}
MIN_ZONE = 10.0             # m: shorter stretches of a band sequence join the zone before them (seed)
MIN_BAND = 0.5              # m: thinner bands at a station are left out of its sequence (seed)
TOL = 0.1                   # m: polyline thinning tolerance (seed)


def _sections(circuit='spa'):
    return json.loads(zlib.decompress((REPO / 'src' / 'assets' / f'{circuit}_sections.bin').read_bytes(), -15))


def _decode(runs, ncell, fill):
    out = np.full(ncell, fill, np.int16)
    start = 0
    for j in range(0, len(runs), 2):
        end = X.cell_end(runs[j])
        out[start:min(end, ncell)] = runs[j + 1]
        start = end
    return out


def _kerb_out(n, circuit='spa'):
    """Per lap station and side, where the bands start: the kerb's outer edge (m beyond the white line) or 0."""
    b = (REPO / 'src' / 'assets' / f'{circuit}_profile.bin').read_bytes()
    cols = len(zlib.decompress(b, -15)) // 4 // n
    P = X.unpack_rows(b, cols)
    side = (cols - 1) // 2
    out = np.zeros((n, 2))
    for k in range(2):
        b0 = 1 + side * k
        stripe, start, width = P[:, b0], P[:, b0 + 1], P[:, b0 + 2]
        out[:, k] = np.where(width > 0, np.maximum(start + width - stripe, 0), 0)
    return out


def _thin(pts, tol):
    """Douglas-Peucker on (s, e) points."""
    pts = np.asarray(pts, float)
    if len(pts) <= 2:
        return pts
    a, b = pts[0], pts[-1]
    d = np.abs((b[0] - a[0]) * (pts[:, 1] - a[1]) - (b[1] - a[1]) * (pts[:, 0] - a[0])) / max(np.hypot(*(b - a)), 1e-9)
    i = int(np.argmax(d))
    if d[i] <= tol:
        return np.array([a, b])
    return np.vstack([_thin(pts[:i + 1], tol)[:-1], _thin(pts[i:], tol)])


def seed(sides='LR', circuit='spa'):
    rows = _sections(circuit)
    n = len(rows)
    kerb = _kerb_out(n, circuit)
    P = path(circuit)
    old = json.load(open(P, encoding='utf-8')) if P.exists() else {'zones': []}
    zones = [z for z in old['zones'] if z['side'] not in sides]
    for k, side in enumerate('LR'):
        if side not in sides:
            continue
        # per station: the band sequence beyond the kerb and each band's outer end
        seqs, ends, runs = [], [], []
        for i, r in enumerate(rows):
            run = r[k]
            ncell = int(np.ceil(run / STEP)) + 1
            surf = _decode(r[2 + k], ncell, X.SURF_GRASS)
            paint = _decode(r[4 + k], ncell, 0)
            e0 = kerb[i, k]
            c0 = int(np.floor(e0 / STEP))
            lab = [(int(surf[c]), int(paint[c]) if surf[c] == X.SURF_RUNOFF else 0) for c in range(c0, max(c0 + 1, int(np.ceil(run / STEP))))]
            seq, end = [], []
            for c, l in enumerate(lab):
                if not seq or seq[-1] != l:
                    seq.append(l); end.append(0.0)
                end[-1] = min((c0 + c + 1) * STEP, run)
            # thin bands (seams, blur) go to their neighbours: the band before keeps going to their end
            keep_s, keep_e, prev = [], [], e0
            for l, en in zip(seq, end):
                if en - prev < MIN_BAND and keep_s:
                    keep_e[-1] = en
                elif keep_s and keep_s[-1] == l:
                    keep_e[-1] = en
                else:
                    keep_s.append(l); keep_e.append(en)
                prev = en
            seq, end = keep_s, keep_e
            # the last band reaches the barrier
            seqs.append(tuple(seq)); ends.append(end); runs.append(run)
        # stretches of equal sequence; short ones join the stretch before
        cut = [0] + [i for i in range(1, n) if seqs[i] != seqs[i - 1]] + [n]
        spans = [[a, b] for a, b in zip(cut, cut[1:])]
        merged = []
        for a, b in spans:
            if merged and b - a < MIN_ZONE:
                merged[-1][1] = b
            else:
                merged.append([a, b])
        for zi, (a, b) in enumerate(merged):
            seq = max(set(seqs[a:b]), key=lambda q: sum(1 for x in seqs[a:b] if x == q))
            bands = []
            for j, (sc, pc) in enumerate(seq):
                last = j == len(seq) - 1
                if last:
                    out = 'wall'
                else:
                    ss = np.arange(a, b)
                    ee = np.array([ends[i][j] if seqs[i] == seq and j < len(ends[i]) else np.nan for i in ss])
                    ok = np.isfinite(ee)
                    if ok.sum() < 2:
                        ee = np.full(len(ss), np.nanmedian(ee) if ok.any() else kerb[a, k] + STEP)
                    else:
                        ee = np.interp(ss, ss[ok], ee[ok])
                    ee = median_filter(ee, size=min(9, len(ee) | 1), mode='nearest')
                    pts = _thin(np.column_stack([ss + 0.0, ee]), TOL)
                    out = [[round(float(s), 1), round(float(e), 2)] for s, e in pts]
                    if out[-1][0] < b - 1:
                        out.append([float(b - 1), out[-1][1]])
                bands.append({'surface': SURF_NAME[sc], 'paint': PAINT_NAME[pc], 'out': out})
            zones.append({'id': f'{side}{a}', 'side': side, 's0': float(a), 's1': float(b), 'bands': bands,
                          'checked': 'seed: classifier, not checked'})
    zones.sort(key=lambda z: (z['side'], z['s0']))
    doc = {'about': __doc__.split('\n\n')[0].replace('\n', ' ') + ' See runoff_inventory.py for the format.',
           'zones': zones}
    write_anchor(P, doc)
    print('zones', {s: sum(1 for z in zones if z['side'] == s) for s in 'LR'})


def load(circuit='spa'):
    return json.load(open(path(circuit), encoding='utf-8'))


def check(doc=None, circuit='spa', n=None):
    doc = doc or load(circuit)
    n = n or len(_sections(circuit))
    for side in 'LR':
        Z = sorted([z for z in doc['zones'] if z['side'] == side], key=lambda z: z['s0'])
        cover = 0.0
        for z in Z:
            assert z['s0'] == cover, f"{side}: zone {z['id']} starts at {z['s0']}, expected {cover}"
            cover = z['s1']
            for b in z['bands']:
                assert b['surface'] in SURF and b['paint'] in PAINT, z['id']
                if b['out'] != 'wall':
                    s = [p[0] for p in b['out']]
                    assert all(x <= y for x, y in zip(s, s[1:])), z['id']
        assert cover == n, f'{side}: covers to {cover}, lap {n}'
    print('inventory ok:', len(doc['zones']), 'zones')


def sections_from_inventory(rows=None, kerb=None, circuit='spa'):
    """The sections rows (as track.js reads them) with the run-off bands from the inventory; run widths from rows
    (default: the committed asset). A cell takes the band its centre is in; each band end is written where the
    boundary is, to 0.01 cell (export_survey.with_fractions), so the game draws it there rather than on a cell edge."""
    rows = [list(r) for r in (rows or _sections(circuit))]
    n = len(rows)
    kerb = _kerb_out(n, circuit) if kerb is None else kerb
    doc = load(circuit)
    for z in doc['zones']:
        k = 0 if z['side'] == 'L' else 1
        for i in range(int(z['s0']), int(z['s1'])):
            ii = i % n
            run = rows[ii][k]
            ncell = max(1, int(np.ceil(run / STEP)))
            cells = (np.arange(ncell) + 0.5) * STEP
            surf = np.full(ncell, X.SURF_GRASS, np.int16)
            paint = np.zeros(ncell, np.int16)
            inner = kerb[ii, k]
            surf[cells < inner] = X.SURF_RUNOFF                  # under the kerb (the kerb mesh covers it)
            seq = [(inner, X.SURF_RUNOFF, 0)]                    # (outer end m, surface, paint) of each band
            for b in z['bands']:
                out = run if b['out'] == 'wall' else float(np.interp(i, [p[0] for p in b['out']], [p[1] for p in b['out']]))
                m = (cells >= inner) & (cells < out)
                surf[m] = SURF[b['surface']]
                paint[m] = PAINT[b['paint']] if b['surface'] == 'paved' else 0
                if out > inner:
                    seq.append((out, SURF[b['surface']], PAINT[b['paint']] if b['surface'] == 'paved' else 0))
                inner = max(inner, out)
            # the exact boundaries between bands of different surface / paint (in cells)
            seq = [q for q in seq if q[0] > 0]
            edges = [[(a[0] / STEP, a[1 + c], b[1 + c]) for a, b in zip(seq, seq[1:]) if a[1 + c] != b[1 + c]] for c in (0, 1)]
            rows[ii][2 + k] = X.with_fractions(X.bands_rle(surf, STEP, ncell), edges[0])
            rows[ii][4 + k] = X.with_fractions(X.bands_rle(paint, STEP, ncell), edges[1])
    return rows


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'check'
    if cmd == 'seed':
        circ = sys.argv[3] if len(sys.argv) > 3 else 'spa'
        seed(sys.argv[2] if len(sys.argv) > 2 else 'LR', circ)
        check(circuit=circ)
    else:
        check(circuit=sys.argv[2] if len(sys.argv) > 2 else 'spa')
