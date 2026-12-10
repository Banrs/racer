"""Hand-annotated kerbs -> measured outlines: python kerb_build.py <circuit>

Reads anchors/<circuit>_kerbs_inventory.json (kerbs read by eye on kerb_sheet.py strips and checked against onboard
footage: ends, entry/exit tapers, full-width body stretches) and writes anchors/<circuit>_kerbs.json, each kerb
with `shape`: [[s, inner, outer], ...] (m beyond the white-line centre, linear between vertices).

Per body stretch (on the sharpest flight, 2024 at Spa, checked against the second, spring 2025; common.strip_flights):
  outer  where the kerb's block pattern stops: the mean of two independent half-plateau crossings, the
         along-track light/dark alternation energy and the kerb-colour x alternation profile (kerbs.band_edges);
         when they differ by more than 0.4 m (painted run-off or stripes beyond the kerb) the colour one.
  inner  the white line's outer edge (LINE_EDGE) unless both flights show asphalt between line and kerb (colour
         inner >= 0.3 m in each), then the measured inner.
  eye    a kerb may carry `eye`: [inner, outer], its band read by eye on the sheets; a body whose measure fails (deep
         tree shadow) or differs from it in width by more than EYE_TOL (a pale apron or wall read as kerb) takes it.
Scheme redWhite (Nuerburgring) measures colour as brightness against the asphalt (redwhite_signal).
An inventory kerb that already carries `shape` (and width, bodies; e.g. the 24h's Nordschleife kerbs, mapped from
anchors/nordschleife_kerbs.json by nurburgring_kerbs_work/make_inv_24h.py) is copied unmeasured.
A kerb has one width: the length-weighted median of its bodies' widths, unless the inventory marks it `steps` (two
widths joined, seen on the strips). Its inner edge may move between bodies (kerbs that run off the line's curve).
Tapers: the width grows linearly from 0 over `tin` m from s0, and falls to 0 over `tout` m to s1.
A kerb's cross-section, `profile` {h, ramp, drop} (m: top height at the outer edge, width of the rise from the
road, step down at the outer edge), is set by hand from onboard footage and copied as it is; without one,
finish_survey.DEFAULT_KERB applies.
"""
import json
import sys

import numpy as np
from scipy.ndimage import uniform_filter1d

from common import DATA, strip_flights
import kerbs as K

LINE_EDGE = 0.08            # the white line's outer edge beyond its centre (m)
GAP_MIN = 0.3               # asphalt between line and kerb counts from this (m)
AGREE = 0.4                 # the two outer-edge measures must agree to this to be averaged (m)
EYE_TOL = 0.25              # a body's measured width further than this from the kerb's by-eye band: the band is used (m)
PALE_E0 = 0.15              # yellowBlue / redWhite kerbs: colour columns from here out (inside it is the white line) (m)
RW_ROAD = -0.3              # redWhite: asphalt reference columns, up to this e (m)
RW_REL = 1.15               # redWhite: kerb paint is at least this much brighter than that asphalt
RW_STEP = 0.25              # redWhite: a full block step is this fraction of the asphalt's luminance


def kerb_signal(A, scheme, eb):
    """kerbs.signal, except for yellow/blue kerbs (scheme 'yellowBlue', Le Mans): the orthos render their yellow blocks
    near-white and the blue grey-blue, which kerbs.colour_masks does not count as kerb colour, so their colour signal is
    the pale blocks (light, unsaturated) beyond the white line's columns. Other schemes are unchanged."""
    if scheme == 'redWhite':
        return redwhite_signal(A, eb)
    c, fl = K.signal(A)
    if scheme == 'yellowBlue':
        B = A.astype(np.float32) / 255
        c = ((B.mean(-1) > 0.68) & (B.max(-1) - B.min(-1) < 0.2)).astype(np.float32)
        c[:, eb < PALE_E0] = 0
    return c, fl


def redwhite_signal(A, eb):
    """Red/white kerbs on an ortho whose reds are muted and whose kerbs often lie in tree shadow (Nuerburgring DOP20
    2023: red blocks ~(165,140,130) in sun, kerbs ~(28,33,45) in shadow), where kerbs.colour_masks finds no red. Kerb
    paint, red and white alike, is brighter than the asphalt beside it in sun and in shadow, so the colour signal is
    the luminance against the row's asphalt just inside the white line (e <= RW_ROAD), above RW_REL, beyond the white
    line's columns (e >= PALE_E0); the alternation is that of the row-to-row luminance steps against RW_STEP x the asphalt's
    luminance (red and white blocks every metre or so; uniform pale aprons and grass step far less). Not used for any other scheme."""
    B = A.astype(np.float32) / 255
    lum = B.mean(-1)
    road = np.median(lum[:, eb <= RW_ROAD], axis=1)
    road = uniform_filter1d(road, 21, mode='nearest')[:, None] + 1e-3
    c = (lum / road > RW_REL).astype(np.float32)
    c[:, eb < PALE_E0] = 0
    fl = np.zeros(lum.shape, np.float32)
    fl[:-1] = np.clip(np.abs(np.diff(lum, axis=0)) / (RW_STEP * road[:-1]), 0, 1)
    fl[-1] = fl[-2]
    return c, fl


def energy_profile(X, f, side, a, b, band):
    s = X['s']
    r = np.flatnonzero((s >= a - 4) & (s <= b + 4))
    A = X[f + side][r][:, band].astype(np.float32) / 255
    E = 0
    for F in (A.mean(-1), A[..., 0] - A[..., 2]):          # luminance, and red against yellow/white
        E = E + (F - uniform_filter1d(F, 9, axis=0, mode='nearest')) ** 2
    keep = (s[r] >= a) & (s[r] <= b)
    return np.sqrt(E[keep].mean(0))


def energy_outer(p, eb, lo):
    ok = np.flatnonzero(eb >= lo + 0.2)
    j = ok[np.argmax(p[ok][:8])]
    pk = p[j]
    for _ in range(3):
        j1 = j
        while j1 + 1 < len(p) and p[j1 + 1] >= 0.5 * pk:
            j1 += 1
        pk = np.median(p[j:j1 + 1])
    half = 0.5 * pk
    j1 = j
    while j1 + 1 < len(p) and p[j1 + 1] >= half:
        j1 += 1
    if j1 + 1 >= len(p):
        return None
    return float(eb[j1] + (eb[j1 + 1] - eb[j1]) * (p[j1] - half) / max(p[j1] - p[j1 + 1], 1e-6))


def measure_body(X, side, a, b, scheme=None):
    e, s = X['e'], X['s']
    band = (e >= -0.5) & (e <= K.E1)
    eb = e[band]
    r = np.flatnonzero((s >= a) & (s <= b))
    col = {}
    fls = strip_flights(X)[:2]
    for f in fls:
        c, fl = kerb_signal(X[f + side][r][:, band], scheme, eb)
        col[f] = K.band_edges(c.mean(0), fl.mean(0), eb) or K.band_edges(c.mean(0), fl.mean(0), eb, start_max=2.5)
    c24 = col[fls[0]]
    chk = col[fls[1]] if len(fls) > 1 else None
    gap = bool(c24 is not None and c24[0] >= GAP_MIN and (chk is None or chk[0] >= GAP_MIN))
    inner = float(c24[0]) if gap else LINE_EDGE
    eo = energy_outer(energy_profile(X, fls[0], side, a, b, band), eb, inner)
    co = float(c24[1]) if c24 else None
    if eo is not None and co is not None:
        # redWhite (brightness colour signal): pale aprons beyond the kerb read as colour, shadow as energy: the smaller
        outer = (eo + co) / 2 if abs(eo - co) <= AGREE else (min(eo, co) if scheme == 'redWhite' else co)
    else:
        outer = co if co is not None else eo
    return dict(inner=inner, outer=outer, energy=eo, colour=co, gap=gap)


def build(circuit):
    X = np.load(DATA / circuit / 'strips_lap.npz')
    inv = json.load(open(f'anchors/{circuit}_kerbs_inventory.json', encoding='utf-8'))
    out = []
    for k in inv['kerbs']:
        if 'shape' in k:                    # measured on another layout's strips and mapped here (the 24h's
            out.append({q: k[q] for q in ('id', 'side', 'scheme', 'shape', 'width', 'profile', 'bodies', 'mapped_from')
                        if q in k})          # Nordschleife part): copied as it is, so both layouts carry the same kerb
            print('%-26s %s %6.1f-%6.1f  width %.2f  copied (%s)' % (k['id'], k['side'], k['shape'][0][0], k['shape'][-1][0],
                                                                  k['width'], k.get('mapped_from', '')))
            continue
        B = [(a, b, measure_body(X, k['side'], a, b, k.get('scheme'))) for a, b in k['bodies']]
        for a, b, m in B:
            eye = k.get('eye')              # by-eye band [inner, outer], read on the sheets: the fallback where the
            if eye is None:                 # measure fails (deep shadow) or reads something else (pale apron, wall)
                if m['outer'] is None:
                    raise ValueError('%s [%s-%s]: no measured outer edge; give the kerb an `eye` band' % (k['id'], a, b))
                continue
            m['eye'] = bool(m['outer'] is None or abs(m['outer'] - m['inner'] - (eye[1] - eye[0])) > EYE_TOL)
            if m['eye']:
                m.update(inner=float(eye[0]), outer=float(eye[1]))
        L = np.array([b - a for a, b, _ in B], float)
        W = np.array([m['outer'] - m['inner'] for _, _, m in B])
        order = np.argsort(W); cw = np.cumsum(L[order])
        width = float(W[order][np.searchsorted(cw, cw[-1] / 2)])
        widths = W if k.get('steps') else np.full(len(B), width)
        s0, s1, tin, tout = k['s0'], k['s1'], k.get('tin', 0), k.get('tout', 0)
        inn = [m['inner'] for _, _, m in B]
        v = []
        # entry: from s0 (zero width at its first body's inner edge) to full width at s0 + tin
        if tin:
            v.append([s0, inn[0], inn[0]])
        v.append([s0 + tin, inn[0], inn[0] + widths[0]])
        for i, (a, b, m) in enumerate(B):
            if i:
                v.append([a, inn[i], inn[i] + widths[i]])
            if i + 1 < len(B):
                v.append([b, inn[i], inn[i] + widths[i]])
        v.append([s1 - tout, inn[-1], inn[-1] + widths[-1]])
        if tout:
            v.append([s1, inn[-1], inn[-1]])
        v = [[round(float(x), 2) for x in p] for p in v]
        out.append(dict(id=k['id'], side=k['side'], scheme=k.get('scheme', 'redYellow'), shape=v,
                        width=round(width, 2), **({'profile': k['profile']} if 'profile' in k else {}), bodies=[dict(s=[a, b], **{q: (round(m[q], 3) if isinstance(m[q], float) else m[q]) for q in m}) for a, b, m in B]))
        print('%-26s %s %6.1f-%6.1f  width %.2f  %s' % (k['id'], k['side'], s0, s1, width, '  '.join('[%d-%d] %.2f..%.2f%s%s' % (a, b, m['inner'], m['outer'], '*' if m['gap'] else '', ' eye' if m.get('eye') else '') for a, b, m in B)))
    doc = dict(about=inv['about'] + ' Measured by kerb_build.py.', kerbs=out)
    with open(f'anchors/{circuit}_kerbs.json', 'w', encoding='utf-8', newline='\n') as fh:
        json.dump(doc, fh, indent=1, ensure_ascii=False)


if __name__ == '__main__':
    build(sys.argv[1])
