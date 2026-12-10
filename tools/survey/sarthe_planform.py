"""Circuit de la Sarthe planform: both track edges to sub-pixel accuracy, then the centreline as their midline.

Stages (the Spa method, spa_planform.py + planform.py, adapted):
  1. Coarse edges (+-1 m): asphalt / white-line evidence across a reference line in the 2025 and 2022 orthophotos,
     Viterbi per side, robust spline. The reference starts as the OSM lap and is re-centred between the edges, but never
     more than OSM_TIE from OSM (so it cannot wander into the pit lane, escape roads or the public roads beside the
     chicanes). 'bridges' (anchors/sarthe_guides.json) are stretches of one edge with no edge to see (junction mouths,
     roads crossing): the coarse fit and the fine fit carry no measurement there and the spline spans them.
     'anchors' pin single coarse points read off zoom crops.
  2. Guides (anchors/sarthe_guides.json, planform.load_guides format, Lambert-93) replace the coarse edge where its
     normals cannot see the right feature.
  3. Fine edges: each edge is measured along its own normals in the 2025, 2022 and 2019 flights: the first feature
     outward of the asphalt (fine.measure, as at Spa): a white line's centre, else the half-maximum point of the asphalt
     step. On the public roads (D338 Hunaudieres, D140, D139) the race track is the carriageway between the outer
     painted lines: the darker, recently resurfaced asphalt ends there and older, lighter shoulders run on to the verge
     (see the report); those lines are dashed, so asphalt steps are not used there. These 'road' sections (public
     roads between the circuit's corners) are fitted stiffer: the edge the fine stage starts from is smoothed (its
     offset from a 20 m-smoothed copy, Gaussian ROAD_PRESMOOTH m, so curves do not shrink) and the spline starts at
     ROAD_WAVE, shortened to no less than ROAD_MIN; elsewhere 40 m down to 6 m (as at Spa). Robust multi-flight spline,
     shortened only where the data show a real bend; a leave-one-flight-out fit per flight for the independent check;
     'changes' drop a flight where the paint moved since it was flown. 'nostep' items: further stations where only
     line centres count (dashed separation lines).
     The flights are co-registered (sarthe_register.py: a smooth shift field per flight, mean of the flights kept).
  4. Centreline: planform.centre_from_edges (medial line, 30 m smoothing, hairpin fix), widths along its normals.

    python tools/survey/sarthe_planform.py coarse            -> SURVEY_DATA/sarthe/planform_coarse.npz
    python tools/survey/sarthe_planform.py fine              -> SURVEY_DATA/sarthe/planform.npz
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from common import tangents_closed, circular_smooth, resample_closed, curvature_closed
from centreline import edge_evidence
from edges import viterbi_edge
from scipy.ndimage import uniform_filter1d
from fitspline import robust_whittaker, robust_whittaker_multi, lam_for_wavelength
from sarthe_sources import frame, osm_lap, ortho, SDATA, EPSG
from sarthe_register import shifted_sampler
import planform

HERE = Path(__file__).parent
GUIDES = HERE / 'anchors' / 'sarthe_guides.json'
DMIN, DMAX = 1.0, 16.0
OSM_TIE = 4.0
FLIGHTS = ('2025', '2022', '2019')
CIRCUIT_WAVE, CIRCUIT_MIN = 40.0, 6.0      # fine fit wavelength (start, shortest) on the circuit (as at Spa)
ROAD_WAVE, ROAD_MIN = 120.0, 30.0          # ... on the public-road sections (paint lines smooth over hundreds of m)
ROAD_PRESMOOTH = 6.0                       # Gaussian sigma (m) applied to the starting edge's offsets on roads


# ---------------------------------------------------------------- annotations (bridges, anchors, sections)
def load_notes(fr):
    if not GUIDES.exists():
        return {}
    return json.load(open(GUIDES, encoding='utf-8'))


def station_of(fr, ref, e, n):
    x, y = fr.local(EPSG, e, n)
    return int(cKDTree(ref).query([x, y])[1])


def ranges(fr, ref, items):
    """[(side, i0, i1, item)] station ranges (travel order, may wrap) of items with 'from'/'to' L93 points."""
    out = []
    for it in items:
        i0 = station_of(fr, ref, *it['from']); i1 = station_of(fr, ref, *it['to'])
        out.append((it.get('side', 'LR'), i0, i1, it))
    return out


def range_mask(n, i0, i1):
    m = np.zeros(n, bool)
    k = (np.arange((i1 - i0) % n + 1) + i0) % n
    m[k] = True
    return m


def side_masks(fr, ref, items):
    n = len(ref)
    M = [np.zeros(n, bool), np.zeros(n, bool)]
    for side, i0, i1, it in ranges(fr, ref, items):
        for s in (0, 1):
            if 'LR'[s] in side:
                M[s] |= range_mask(n, i0, i1)
    return M


def load_anchors(fr, ref, notes):
    """Single-point anchors {station: offset} per side (pin the coarse Viterbi to a feature read off a zoom crop)."""
    t, nr = tangents_closed(ref)
    res = ({}, {})
    for a in notes.get('anchors', []):
        x, y = fr.local(EPSG, a['e'], a['n'])
        i = int(cKDTree(ref).query([x, y])[1])
        res[0 if a['side'] == 'L' else 1][i] = float(((np.array([x, y]) - ref[i]) * nr[i]).sum())
    return res


# ---------------------------------------------------------------- stage 1: coarse edges
def tie_to(osm, pts, r):
    d, j = cKDTree(osm).query(pts)
    k = np.minimum(1.0, r / np.maximum(d, 1e-9))
    return osm[j] + (pts - osm[j]) * k[:, None]


def viterbi_side(offs, score, side, anchors):
    return viterbi_edge(offs, score, side, dmin=DMIN, dmax=DMAX, anchors=anchors)


def fit_coarse(ref, D, W, anchors, bridge):
    k = curvature_closed(circular_smooth(ref, 3))
    wave = np.where(np.abs(k) > 1 / 60, 10.0, np.where(np.abs(k) > 1 / 150, 18.0, 30.0))
    out = []
    for s in (0, 1):
        y = D[s].copy(); w = W[s].copy()
        w[bridge[s]] = 0.0
        wv = np.where(bridge[s], 60.0, wave)                     # span junction mouths with a stiff curve
        lam = lam_for_wavelength(circular_smooth(wv, 8))
        for i, v in anchors[s].items():
            y[i] = v; w[i] = 25.0
        out.append(robust_whittaker(y, w, lam, scale=0.12)[0])
    return out


def coarse(fr, osm, imgs, notes, passes=3):
    ref = osm.copy()
    for it in range(passes):
        t, nr = tangents_closed(ref)
        anchors = load_anchors(fr, ref, notes)
        bridge = side_masks(fr, ref, notes.get('bridges', []))
        offs, _, sa = edge_evidence(imgs['2025'], ref, None, D=DMAX + 1)
        _, _, sb = edge_evidence(imgs['2022'], ref, None, D=DMAX + 1)
        D, W, EV = [], [], []
        for side in (0, 1):
            d, _ = viterbi_side(offs, sa[side] + 0.8 * sb[side], side, anchors[side])
            da, ea = viterbi_side(offs, sa[side], side, anchors[side])
            db, eb = viterbi_side(offs, sb[side], side, anchors[side])
            agree = np.abs(da - db) < 0.35
            W.append(np.where(agree & ((ea > 0.45) | (eb > 0.45)), 1.0, np.where(np.maximum(ea, eb) > 0.7, 0.4, 0.0)))
            D.append(d); EV.append((da, db, ea, eb))
        zl, zr = fit_coarse(ref, D, W, anchors, bridge)
        mid = (zl + zr) / 2
        print(f'coarse pass {it}: |mid| p95 {np.percentile(np.abs(mid), 95):.2f} max {np.abs(mid).max():.2f}  '
              f'width median {np.median(zl - zr):.2f}  confident L {np.mean(W[0] > 0):.2f} R {np.mean(W[1] > 0):.2f}',
              flush=True)
        if it < passes - 1:
            ref, _ = resample_closed(tie_to(osm, ref + nr * mid[:, None], OSM_TIE), 1.0)
    t, nr = tangents_closed(ref)
    return dict(ref=ref, EL=ref + nr * zl[:, None], ER=ref + nr * zr[:, None], zl=zl, zr=zr,
                dL=D[0], dR=D[1], wL=W[0], wR=W[1], daL=EV[0][0], dbL=EV[0][1], daR=EV[1][0], dbR=EV[1][1])


def run_coarse():
    fr = frame()
    imgs = {nm: ortho(fr, nm).sample for nm in ('2025', '2022')}
    lap, _ = osm_lap(fr)
    osm, _ = resample_closed(circular_smooth(lap, 4), 1.0)
    k = int(np.argmin(np.hypot(osm[:, 0], osm[:, 1])))
    osm = np.roll(osm, -k, axis=0)
    notes = load_notes(fr)
    r = coarse(fr, osm, imgs, notes)
    np.savez(SDATA / 'planform_coarse.npz', osm=osm, **r)
    print('saved', SDATA / 'planform_coarse.npz')



# ---------------------------------------------------------------- stage 3: fine edges
import fine


def measure_flights(samplers, E, side, win):
    """fine.measure (first feature outward of the asphalt) along E's outward normals, per flight."""
    u = np.arange(fine.U0, fine.U1 + fine.DD / 2, fine.DD)
    o = fine.outward_normals(E, side)
    return o, {nm: fine.measure(fine.profiles(smp, E, o, u), u, win) for nm, smp in samplers.items()}


def adaptive_fit(Y, W, long_wave, min_wave, tol=0.08, iters=8, scale=0.06):
    """fine.adaptive_fit (shared, unchanged) with per-station wavelength bounds: start at long_wave, shorten (x0.6 per
    pass) only where the locally averaged residual shows a systematic miss larger than tol, never below min_wave."""
    long_wave = np.asarray(long_wave, float); min_wave = np.asarray(min_wave, float)
    wave = long_wave.copy()
    for _ in range(iters):
        z, Wk = robust_whittaker_multi(Y, W, lam_for_wavelength(wave), scale=scale)
        R = np.where(Wk > 0, np.nan_to_num(Y) - z[None], 0.0)
        num = uniform_filter1d((R * Wk).sum(0), 7, mode='wrap'); den = uniform_filter1d(Wk.sum(0), 7, mode='wrap')
        rm = np.where(den > 0.2, num / np.maximum(den, 1e-9), 0.0)
        miss = np.abs(rm) > tol
        if not miss.any():
            break
        grow = uniform_filter1d(miss.astype(float), 21, mode='wrap') > 0
        if not (grow & (wave > min_wave + 1e-6)).any():
            break
        wave = np.where(grow, np.maximum(min_wave, wave * 0.6), wave)
        wave = np.maximum(min_wave, np.exp(circular_smooth(np.log(wave), 4)))
    return z, Wk, wave


def presmooth(E, mask, fixed, sigma=ROAD_PRESMOOTH, blend=15.0):
    """Smooth closed 1 m edge E where mask: its offset from a 20 m-smoothed copy is Gaussian-smoothed (sigma m), so the
    shape does not shrink in curves; blended in and out over `blend` m; fixed (drawn taper) stations are kept."""
    if not mask.any():
        return E
    ref = circular_smooth(E, 20.0)
    t, nr = tangents_closed(ref)
    d = ((E - ref) * nr).sum(1)
    ds = circular_smooth(d, sigma)
    w = circular_smooth(mask.astype(float), blend / 2.5)
    w = np.clip(np.where(mask, 1.0, w), 0, 1)
    w[fixed] = 0.0
    return E + nr * ((ds - d) * w)[:, None]


def runs_of(mask):
    """[(a, b)] inclusive index runs of a periodic boolean mask (a may be > b when a run wraps)."""
    n = len(mask)
    if not mask.any():
        return []
    if mask.all():
        return [(0, n - 1)]
    k0 = int(np.argmin(mask))                     # start scanning at a False station
    out, i = [], 0
    while i < n:
        j = (k0 + i) % n
        if mask[j]:
            a = j
            while mask[(k0 + i + 1) % n] and i + 1 < n:
                i += 1
            out.append((a, (k0 + i) % n))
        i += 1
    return out


def fill_bridges(E, mask, iters=3):
    """Across bridged stations of closed 1 m edge E, replace its offset from a 20 m-smoothed copy by a cubic Hermite
    interpolation from 4 m of edge on either side (value and slope), so the starting edge cannot bulge into a junction
    mouth (the fine stage takes no measurement there and would keep any bulge)."""
    n = len(E)
    for _ in range(iters):
        ref = circular_smooth(E, 20.0)
        t, nr = tangents_closed(ref)
        d = ((E - ref) * nr).sum(1)
        dn = d.copy()
        for a, b in runs_of(mask):
            L = (b - a) % n + 2
            ia = np.arange(a - 5, a) % n; ib = np.arange(b + 1, b + 6) % n
            pa = np.polyfit(np.arange(-5, 0), d[ia], 1); pb = np.polyfit(np.arange(L, L + 5), d[ib], 1)
            y0, m0 = np.polyval(pa, -1), pa[0]; y1, m1 = np.polyval(pb, L), pb[0]
            T = L + 1
            u = (np.arange(1, L) + 1) / T
            h00 = 2 * u ** 3 - 3 * u ** 2 + 1; h10 = u ** 3 - 2 * u ** 2 + u; h01 = -2 * u ** 3 + 3 * u ** 2; h11 = u ** 3 - u ** 2
            dn[(np.arange(L - 1) + a) % n] = h00 * y0 + h10 * T * m0 + h01 * y1 + h11 * T * m1
        E = E + nr * (dn - d)[:, None]
    return E


def taper_mask(fr, E, side):
    """Stations of E on a drawn 'taper' of this side. planform.finish keeps only the last guide's fixed mask per side
    (each splice starts from the previous edge and drops its mask), so the tapers are found again here."""
    from scipy.spatial import cKDTree as _T
    m = np.zeros(len(E), bool)
    for G in planform.load_guides(fr, GUIDES):
        if G['side'] != side or not G['F'].any():
            continue
        Dp, Df = planform._densify(G['P'], G['F'])
        if Df.any():
            m |= _T(Dp[Df]).query(E)[0] < 0.3
    return m


def fit_layers(per, E, o, layers, exclude=(), fixed=None, skip=None, nostep=None, drop=None, waves=None):
    """fine.fit_layers with per-station masks: skip = stations with no measurement (bridges); nostep = stations where
    asphalt steps are not used (dashed paint lines: the gaps show other features); drop = {flight: mask} stations
    where a flight is left out (a real change since that flight); waves = (long_wave, min_wave) arrays."""
    n = len(E)
    Y, W, names = [], [], []
    if fixed is not None and fixed.any():
        Y.append(np.where(fixed, 0.0, np.nan)); W.append(np.full(n, 20.0)); names.append('fixed')
    for nm, key, wt in layers:
        if nm not in per or nm in exclude:
            continue
        m = per[nm]
        v = m[key].copy()
        if key == 'step':
            v[np.isfinite(m['line']) | m['clipped']] = np.nan
            if nostep is not None:
                v[nostep] = np.nan
        if drop is not None and nm in drop:
            v[drop[nm]] = np.nan
        if fixed is not None:
            v[fixed] = np.nan
        if skip is not None:
            v[skip] = np.nan
        Y.append(v); W.append(np.full(n, wt)); names.append(f'{nm}_{key}')
    Y = np.array(Y); W = np.array(W)
    if waves is None:
        waves = (np.full(n, CIRCUIT_WAVE), np.full(n, CIRCUIT_MIN))
    z, Wk, wave = adaptive_fit(Y, W, *waves)
    return dict(E=E + o * z[:, None], z=z, Y=Y, W=W, Wk=Wk, wave=wave, layers=names, o=o)


def masks_on(fr, E, items, side, flight=None):
    """Station mask on closed polyline E (1 m) of the items ({'side', 'from', 'to'[, 'flight']} in L93) for side."""
    n = len(E)
    m = np.zeros(n, bool)
    tree = cKDTree(E)
    for it in items:
        if 'LR'[side] not in it.get('side', 'LR'):
            continue
        if flight is not None and it.get('flight') != flight:
            continue
        i0 = int(tree.query(fr.local(EPSG, *it['from']))[1]); i1 = int(tree.query(fr.local(EPSG, *it['to']))[1])
        m |= range_mask(n, i0, i1)
    return m


# observation layers (flight, measurement, weight): white-line centres from every flight; asphalt half-max steps from
# 2025 and 2022 at lower weight (steps are blur- and exposure-sensitive; they only count where no line is seen). The
# 2019 flight's steps are left out: hazier, they sit 0.18 m inside the fit on both edges (first run's check).
LAYERS = (('2025', 'line', 1.0), ('2022', 'line', 0.8), ('2019', 'line', 0.8),
          ('2025', 'step', 0.35), ('2022', 'step', 0.3))

STASH = {}


def make_fine_edge(fr, notes):
    """A planform.fine_edge replacement (planform.py is shared and not edited): bridges (no measurement), dashed-line
    sections without steps, per-flight exclusions where the paint changed, and step checks per flight."""
    def fine_edge(samplers, E, side, fixed, layers):
        fixed = fixed | taper_mask(fr, E, side)
        skip = masks_on(fr, E, notes.get('bridges', []), side)
        fill = masks_on(fr, E, [b for b in notes.get('bridges', []) if b.get('fill')], side)
        road = masks_on(fr, E, notes.get('road', []), side)
        nostep = masks_on(fr, E, notes.get('nostep', []), side) | road
        drop = {fl: masks_on(fr, E, notes.get('changes', []), side, fl) for fl in samplers}
        rw = circular_smooth(road.astype(float), 6.0)
        waves = (np.exp(np.log(CIRCUIT_WAVE) + rw * np.log(ROAD_WAVE / CIRCUIT_WAVE)),
                 np.exp(np.log(CIRCUIT_MIN) + rw * np.log(ROAD_MIN / CIRCUIT_MIN)))
        kw = dict(fixed=fixed, skip=skip, nostep=nostep, drop=drop, waves=waves)
        E = fill_bridges(E, fill & ~fixed)
        E = presmooth(E, road, fixed)
        o, per = measure_flights(samplers, E, side, win=1.2)
        r = fit_layers(per, E, o, layers, **kw)
        E1 = r['E']
        o, per = measure_flights(samplers, E1, side, win=0.6)
        r = fit_layers(per, E1, o, layers, **kw)
        r['per'] = per; r['indep'] = {}; r['indep_step'] = {}
        r.update(skip=skip, nostep=nostep, drop=drop, road=road, fixed=fixed)
        for fl in samplers:
            rr = fit_layers(per, E1, o, layers, exclude=(fl,), **kw)
            gone = skip | drop[fl]
            ln = np.where(gone, np.nan, per[fl]['line'])
            st = np.where(gone | nostep | np.isfinite(per[fl]['line']) | per[fl]['clipped'], np.nan, per[fl]['step'])
            r['indep'][fl] = ln - rr['z']
            r['indep_step'][fl] = st - rr['z']
        print(f'  side {"LR"[side]}: road {road.sum()}, bridged {skip.sum()}, no-step {nostep.sum()}, fixed {fixed.sum()}, dropped '
              + ' '.join(f'{fl} {drop[fl].sum()}' for fl in samplers)
              + f', wave p5 {np.percentile(r["wave"], 5):.1f} m', flush=True)
        STASH[side] = r
        return r
    return fine_edge


def run_fine(layers=LAYERS):
    fr = frame()
    notes = load_notes(fr)
    c0 = np.load(SDATA / 'planform_coarse.npz')
    samplers = {nm: shifted_sampler(fr, nm) for nm in FLIGHTS}
    planform.fine_edge = make_fine_edge(fr, notes)
    out = planform.finish(fr, c0['ref'], c0['EL'], c0['ER'], samplers, SDATA / 'planform.npz',
                          guides_path=GUIDES, layers=layers, extra=dict(osm=c0['osm']))
    # verification arrays planform.finish does not save: step checks, bridge / no-step / exclusion masks
    for side, r in STASH.items():
        tag = 'LR'[side]
        out[f'skip{tag}'] = r['skip']; out[f'nostep{tag}'] = r['nostep']; out[f'wk{tag}'] = r['Wk']
        out[f'road{tag}'] = r['road']; out[f'fixed{tag}'] = r['fixed']
        for fl in samplers:
            out[f'indepstep_{fl}{tag}'] = r['indep_step'][fl]
            out[f'drop_{fl}{tag}'] = r['drop'][fl]
    np.savez(SDATA / 'planform.npz', **out)
    return out


if __name__ == '__main__':
    if sys.argv[1] == 'coarse':
        run_coarse()
    elif sys.argv[1] == 'fine':
        run_fine()
