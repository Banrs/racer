"""Spa-Francorchamps planform: both track edges to sub-pixel accuracy, then the centreline as their midline.

Stages
  1. Coarse edges (+-1 m): white-line / asphalt evidence across a reference line, Viterbi per side, robust spline.
     The reference starts as the OSM lap and is re-centred between the edges, but never more than OSM_TIE from OSM
     (an unconstrained reference drifted into the pit lane and the Bus Stop escape road). PICC road edges are a weak
     prior; manual anchors (anchors/spa.json) pin single points.
  2-4 are generic (planform.py):
  2. Guides (anchors/spa_guides.json) replace the coarse edge where its normals cannot see the paint (La Source apex,
     the pit-exit merge). They are drawn on gridded orthophotos; 'snap' runs are refined by stage 3, a 'taper' (no
     paint to follow) is kept.
  3. Fine edges (fine.py): each edge is measured along its own normals in three flights (Sep 2024, spring 2025,
     Apr 2026): white-line centres from all flights, asphalt steps only from the sharp 2024 flight; robust spline that
     starts with a 40 m wavelength and shortens only where the data show a real bend. Two passes.
  4. Centreline: medial line of the two fine edges, smoothed (30 m wavelength, 12 m in tight corners) so one-sided
     width changes do not make it jog; in hairpins it runs parallel to the rounded inner edge so its normals cannot
     cross. Widths left and right are the exact distances to the edges along its normals.

    python tools/survey/spa_planform.py [--reuse-coarse]  ->  SURVEY_DATA/spa/planform.npz
"""
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from common import DATA, tangents_closed, circular_smooth, resample_closed, curvature_closed
from centreline import edge_evidence
from edges import viterbi_edge
from fitspline import robust_whittaker, lam_for_wavelength
from spa_sources import frame, osm_lap, ortho, picc_lines
import planform

HERE = Path(__file__).parent
PICC_OFFSET = 0.3      # PICC road edge lies this far outside the white-line centre (measured, both sides)
PRIOR_W = 0.015        # weak pull toward PICC: a tie-breaker, never a match for clear paint
DMIN, DMAX = -1.5, 15.0
OSM_TIE = 4.0          # the coarse reference stays within this of the OSM lap
FLIGHTS = ('2024', '2025p', '2026')


# ---------------------------------------------------------------- stage 1: coarse edges
def picc_edges(fr, ref):
    """PICC road-edge offsets per station (left, right; NaN where none)."""
    t, nr = tangents_closed(ref)
    pts = []
    for p, a in picc_lines(fr):
        if a.get('NATUR_CODE') != 'VOB':
            continue
        for k in range(len(p) - 1):
            a0, b0 = p[k, :2], p[k + 1, :2]
            m = max(2, int(np.hypot(*(b0 - a0)) / 0.25))
            pts.append(a0 + (b0 - a0) * np.linspace(0, 1, m, endpoint=False)[:, None])
    P = np.vstack(pts)
    d, j = cKDTree(ref).query(P)
    lat = ((P - ref[j]) * nr[j]).sum(1)
    along = ((P - ref[j]) * t[j]).sum(1)
    ok = (np.abs(along) < 0.6) & (np.abs(lat) < 14) & (np.abs(lat) > 2.5)
    out = []
    for side in (0, 1):
        sel = ok & ((lat > 0) if side == 0 else (lat < 0))
        best = np.full(len(ref), np.nan)
        order = np.argsort(-np.abs(lat[sel]))           # innermost PICC edge per station wins
        best[j[sel][order]] = lat[sel][order]
        out.append(best)
    return out


def load_anchors(fr, ref):
    path = HERE / 'anchors' / 'spa.json'
    if not path.exists():
        return {}, {}
    A = json.load(open(path))
    t, nr = tangents_closed(ref)
    tree = cKDTree(ref)
    res = ({}, {})
    for a in A['anchors']:
        x, y = fr.local(3812, a['e'], a['n'])
        _, i = tree.query([x, y])
        res[0 if a['side'] == 'L' else 1][int(i)] = float(((np.array([x, y]) - ref[i]) * nr[i]).sum())
    return res


def viterbi_prior(offs, score, side, prior, pw, anchors):
    sel = (offs >= DMIN) & (offs <= DMAX) if side == 0 else (offs <= -DMIN) & (offs >= -DMAX)
    pen = np.zeros_like(score)
    pen[:, sel] = pw[:, None] * (offs[None, sel] - prior[:, None]) ** 2
    return viterbi_edge(offs, score, side, dmin=DMIN, dmax=DMAX, anchors=anchors, penalty=pen)


def fit_coarse(ref, dl, dr, wl, wr, anchors):
    k = curvature_closed(circular_smooth(ref, 3))
    wave = np.where(np.abs(k) > 1 / 60, 10.0, np.where(np.abs(k) > 1 / 150, 18.0, 30.0))
    lam = lam_for_wavelength(circular_smooth(wave, 8))
    out = []
    for d, w, anc in ((dl, wl, anchors[0]), (dr, wr, anchors[1])):
        y = d.copy(); w = w.copy()
        for i, v in anc.items():
            y[i] = v; w[i] = 25.0
        out.append(robust_whittaker(y, w, lam, scale=0.12)[0])
    return out


def coarse(fr, osm, imgs):
    ref = osm.copy()
    for it in range(3):
        t, nr = tangents_closed(ref)
        pl, pr = picc_edges(fr, ref)
        prior = [np.where(np.isfinite(pl), pl - PICC_OFFSET, np.nan), np.where(np.isfinite(pr), pr + PICC_OFFSET, np.nan)]
        anchors = load_anchors(fr, ref)
        offs, _, sc26 = edge_evidence(imgs['2026'], ref, imgs['2026ir'], D=DMAX + 1)
        _, _, sc24 = edge_evidence(imgs['2024'], ref, None, D=DMAX + 1)
        D, W = [], []
        for side in (0, 1):
            have = np.isfinite(prior[side])
            pw = np.where(have, PRIOR_W, 0.0); pfill = np.where(have, prior[side], 0.0)
            d, _ = viterbi_prior(offs, sc24[side] + 0.7 * sc26[side], side, pfill, pw, anchors[side])
            d24, e24 = viterbi_prior(offs, sc24[side], side, pfill, pw, anchors[side])
            d26, e26 = viterbi_prior(offs, sc26[side], side, pfill, pw, anchors[side])
            agree = np.abs(d24 - d26) < 0.35
            W.append(np.where(agree & ((e24 > 0.45) | (e26 > 0.45)), 1.0, np.where(np.maximum(e24, e26) > 0.7, 0.4, 0.0)))
            D.append(d)
        zl, zr = fit_coarse(ref, D[0], D[1], W[0], W[1], anchors)
        mid = (zl + zr) / 2
        print(f'coarse pass {it}: |mid| p95 {np.percentile(np.abs(mid), 95):.2f} max {np.abs(mid).max():.2f}  '
              f'width median {np.median(zl - zr):.2f}  confident L {np.mean(W[0] > 0):.2f} R {np.mean(W[1] > 0):.2f}', flush=True)
        if it < 2:
            ref, _ = resample_closed(tie_to(osm, ref + nr * mid[:, None], OSM_TIE), 1.0)
    t, nr = tangents_closed(ref)
    return ref, ref + nr * zl[:, None], ref + nr * zr[:, None]


def run(reuse_coarse=False):
    fr = frame()
    imgs = {nm: ortho(fr, 'ortho' + nm).sample for nm in FLIGHTS}
    imgs['2026ir'] = ortho(fr, 'ortho2026ir').sample
    lap, _ = osm_lap(fr)
    osm, _ = resample_closed(circular_smooth(lap, 4), 1.0)
    cache = DATA / 'spa' / 'planform_coarse.npz'
    if reuse_coarse and cache.exists():
        c0 = np.load(cache); ref, EL, ER = c0['ref'], c0['EL'], c0['ER']
    else:
        ref, EL, ER = coarse(fr, osm, imgs)
        np.savez(cache, ref=ref, EL=EL, ER=ER)
    samplers = {nm: imgs[nm] for nm in FLIGHTS}
    return planform.finish(fr, ref, EL, ER, samplers, DATA / 'spa' / 'planform.npz',
                           guides_path=HERE / 'anchors' / 'spa_guides.json', extra=dict(osm=osm))

if __name__ == '__main__':
    import sys
    run('--reuse-coarse' in sys.argv)
