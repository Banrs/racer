"""Generic planform stages shared by every circuit (see spa_planform.py for the reference use).

  guides    load_guides(fr, path) + splice(E, G): hand-drawn guide polylines replace a traced edge where its normals
            cannot see the paint; 'snap' runs are refined by the fine stage, a 'taper' is kept as drawn.
  fine      fine_edge(samplers, E, side, fixed, layers): sub-pixel edge from several flights (fine.py), two passes,
            plus a leave-one-flight-out fit per flight for independent verification.
  centre    centre_from_edges(L, R, c): medial line (equal nearest distances), smoothed CENTRE_WAVE so one-sided width
            changes do not make it jog; fix_hairpins() keeps its normals from crossing inside hairpins; widths are the
            exact hits along the final normals. edge_order_check() verifies the reconstructed edges do not fold.
  finish    finish(...): stages 2-4 end to end, writes <out>.npz and prints the verification numbers.
"""
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from common import tangents_closed, circular_smooth, resample_closed, curvature_closed
from fitspline import whittaker, lam_for_wavelength
import fine

CENTRE_WAVE = 30.0     # centreline smoothing wavelength (m): one-sided width changes must not make it jog;
                       # the per-side widths carry all edge detail
FOLD_RATIO = 0.55      # inner half-width / centreline radius above this: hairpin treatment
HAIRPIN_ROUND = 6.0    # rounding (Gaussian sigma, m) of the inner edge the hairpin centreline runs parallel to


def tie_to(osm, pts, r):
    d, j = cKDTree(osm).query(pts)
    k = np.minimum(1.0, r / np.maximum(d, 1e-9))
    return osm[j] + (pts - osm[j]) * k[:, None]


def load_guides(fr, path):
    """Guide polylines (JSON with 'crs': 'EPSG:<code>'), in the frame of fr."""
    path = Path(path)
    out = []
    if not path.exists():
        return out
    G = json.load(open(path))
    epsg = int(G.get('crs', 'EPSG:3812').split(':')[1])
    for g in G['guides']:
        runs = g['runs']
        pts, fixed = [], []
        for k, r in enumerate(runs):
            if r['mode'] == 'snap':
                P = np.array([fr.local(epsg, e, n) for e, n in r['pts']])
                pts.append(P); fixed.append(np.zeros(len(P), bool))
            else:                                       # taper between two parallel paint lines
                A = np.array(fr.local(epsg, *r['from'])); B = np.array(fr.local(epsg, *r['to']))
                prev = np.array([fr.local(epsg, e, n) for e, n in runs[k - 1]['pts'][-2:]])
                nxt = np.array([fr.local(epsg, e, n) for e, n in runs[k + 1]['pts'][:2]])
                d = (prev[1] - prev[0]) / np.linalg.norm(prev[1] - prev[0]) + (nxt[1] - nxt[0]) / np.linalg.norm(nxt[1] - nxt[0])
                d /= np.linalg.norm(d)
                L = float((B - A) @ d); perp = (B - A) - L * d
                tt = np.linspace(0, 1, max(3, int(L / 0.5)))
                P = A + np.outer(tt * L, d) + np.outer((1 - np.cos(np.pi * tt)) / 2, perp)
                pts.append(P); fixed.append(np.ones(len(P), bool))
        P = np.vstack(pts); F = np.concatenate(fixed)
        keep = np.r_[True, np.hypot(*np.diff(P, axis=0).T) > 1e-6]
        out.append(dict(side=0 if g['side'] == 'L' else 1, name=g.get('name', ''), P=P[keep], F=F[keep]))
    return out


def _densify(P, F, step=0.25):
    seg = np.hypot(*np.diff(P, axis=0).T)
    out, fl = [], []
    for k in range(len(P) - 1):
        m = max(1, int(np.ceil(seg[k] / step)))
        t = np.arange(m) / m
        out.append(P[k] + np.outer(t, P[k + 1] - P[k])); fl.append(np.full(m, F[k] and F[k + 1]))
    out.append(P[-1:]); fl.append(F[-1:])
    return np.vstack(out), np.concatenate(fl)


def splice(E, G):
    """Replace the part of closed edge E between the guide's ends by the guide (drawn in travel order)."""
    tree = cKDTree(E)
    ia = int(tree.query(G['P'][0])[1]); ib = int(tree.query(G['P'][-1])[1])
    n = len(E)
    keep = (np.arange(ib + 1, ib + 1 + ((ia - ib - 1) % n)) % n)
    Dp, Df = _densify(G['P'], G['F'])
    newE = np.vstack([E[keep], Dp])
    print(f'  guide "{G["name"][:50]}": replaces stations {ia}..{ib} ({(ib - ia) % n} m of coarse edge) with '
          f'{np.hypot(*np.diff(G["P"], axis=0).T).sum():.0f} m of guide')
    R, _ = resample_closed(newE, 1.0)
    d, j = cKDTree(Dp).query(R)
    fixed = (d < 0.3) & Df[j]
    # the hand-drawn guide and the traced edge differ by up to ~0.5 m where they meet: blend over +-10 m so the
    # junction has no notch (the fine stage only applies smooth corrections and would keep one)
    Rs = circular_smooth(R, 4.0)
    m = len(R)
    for P in (G['P'][0], G['P'][-1]):
        k = int(cKDTree(R).query(P)[1])
        off = (np.arange(m) - k + m // 2) % m - m // 2
        wgt = np.clip(1 - np.abs(off) / 10.0, 0, 1)
        wgt = np.where(fixed, 0, (1 - np.cos(np.pi * wgt)) / 2)
        R = R * (1 - wgt[:, None]) + Rs * wgt[:, None]
    R, _ = resample_closed(R, 1.0)
    d, j = cKDTree(Dp).query(R)
    fixed = (d < 0.3) & Df[j]
    return R, fixed


def fine_edge(samplers, E, side, fixed, layers=fine.LAYERS):
    o, per = fine.measure_all(samplers, E, side, win=1.2)
    r = fine.fit_layers(per, E, o, layers=layers, fixed=fixed)
    E1 = r['E']
    o, per = fine.measure_all(samplers, E1, side, win=0.6)
    r = fine.fit_layers(per, E1, o, layers=layers, fixed=fixed)
    r['per'] = per
    r['indep'] = {}
    for fl in samplers:
        rr = fine.fit_layers(per, E1, o, layers=layers, exclude=(fl,), fixed=fixed)
        r['indep'][fl] = per[fl]['line'] - rr['z']
    return r


def ray_hits(c, nv, P, radius=40.0):
    """Distance along nv from each c to closed polyline P (nearest hit ahead; NaN if none)."""
    tree = cKDTree(P)
    lists = tree.query_ball_point(c, radius)
    I = np.concatenate([np.full(len(l), i) for i, l in enumerate(lists)]).astype(int)
    J = np.concatenate([np.asarray(l, int) for l in lists])
    a = P[J]; b = P[(J + 1) % len(P)]; e = b - a
    ac = a - c[I]; n = nv[I]
    det = -n[:, 0] * e[:, 1] + n[:, 1] * e[:, 0]
    with np.errstate(divide='ignore', invalid='ignore'):
        s = (ac[:, 0] * -e[:, 1] - ac[:, 1] * -e[:, 0]) / det
        u = (n[:, 0] * ac[:, 1] - n[:, 1] * ac[:, 0]) / det
    ok = (np.abs(det) > 1e-9) & (u >= 0) & (u <= 1) & (s > 0.05)
    out = np.full(len(c), np.inf)
    np.minimum.at(out, I[ok], s[ok])
    out[~np.isfinite(out)] = np.nan
    return out


def _dense(P, step=0.2):
    Q, _ = resample_closed(P, step)
    return Q


def centre_from_edges(L, R, c, iters=20):
    """Medial line between the edges: each point is moved along its normal until its nearest-point distances to the
    two edges are equal (in a hairpin this is an arc around the apex, so its normals sweep across the apex; equal
    distances along the normals would miss a sharp apex). The shift field is smoothed (CENTRE_WAVE) each pass.
    Widths left and right are then the exact hits along the final normals."""
    tl, tr = cKDTree(_dense(L)), cKDTree(_dense(R))
    for k in range(iters):
        t, nv = tangents_closed(c)
        dL = tl.query(c)[0]; dR = tr.query(c)[0]
        m = (dL - dR) / 2                       # move toward the farther edge
        # smoothing wavelength: CENTRE_WAVE on straights and fast curves, down to 12 m in tight corners (radius < 25 m),
        # where a stiffer line would start turning too late for its normals to sweep the apex
        rad = 1 / np.maximum(np.abs(curvature_closed(circular_smooth(c, 2))), 1e-6)
        wave = np.clip(12 + (CENTRE_WAVE - 12) * (rad - 25) / 75, 12, CENTRE_WAVE)
        wave = np.exp(circular_smooth(np.log(wave), 5))
        ms = whittaker(m, np.ones(len(m)), lam_for_wavelength(wave))
        c, _ = resample_closed(c + nv * ms[:, None], 1.0)
        if k % 5 == 4 or k == iters - 1:
            print(f'  centre pass {k}: |dL-dR|/2 p95 {np.percentile(np.abs(m), 95):.3f} max {np.abs(m).max():.3f}')
    c, zones = fix_hairpins(c, L, R)
    t, nv = tangents_closed(c)
    return c, ray_hits(c, nv, L), ray_hits(c, -nv, R)


def _equidistant(P0, inward, inner_tree, outer_tree, dmax=25.0, step=0.05):
    """For each base point: distance along its inward normal to the point equidistant from the real inner and outer
    edges."""
    ds = np.arange(0.2, dmax, step)
    P = (P0[:, None, :] + inward[:, None, :] * ds[None, :, None]).reshape(-1, 2)
    f = (outer_tree.query(P)[0] - inner_tree.query(P)[0]).reshape(len(P0), len(ds))
    k = np.clip(np.argmax(f <= 0, axis=1), 1, len(ds) - 1)
    f0, f1 = f[np.arange(len(P0)), k - 1], f[np.arange(len(P0)), k]
    return ds[k - 1] + step * f0 / np.maximum(f0 - f1, 1e-9)


def fix_hairpins(c, L, R):
    """Where the inner half-width approaches the centreline's turning radius, normals would cross before reaching the
    inner edge (the road mesh would fold). There the centreline becomes a curve parallel to a rounded copy of the inner
    edge (Gaussian, HAIRPIN_ROUND m), placed where it is equidistant from the real edges. Its normals are the rounded
    edge's normals, which meet only inside the infield, beyond the real apex, so they sweep across the apex in order.
    Blended in and out over 15 m."""
    n = len(c)
    t, nv = tangents_closed(c)
    k = curvature_closed(circular_smooth(c, 1))
    wl, wr = ray_hits(c, nv, L), ray_hits(c, -nv, R)
    win = np.where(k > 0, wl, wr)
    ratio = np.nan_to_num(win * np.abs(k), nan=9.0)
    bad = ratio > FOLD_RATIO
    if not bad.any():
        return c, []
    zone = np.convolve(np.r_[bad[-40:], bad, bad[:40]].astype(float), np.ones(81), 'same')[40:-40] > 0
    z0 = int(np.argmin(zone))                         # a station outside every zone: work in a lap rolled to start there
    c = np.roll(c, -z0, axis=0); k = np.roll(k, -z0); zone = np.roll(zone, -z0); ratio = np.roll(ratio, -z0)
    zones, i = [], 0
    while i < n:
        if zone[i]:
            j = i
            while j + 1 < n and zone[j + 1]:
                j += 1
            zones.append((i, j)); i = j + 1
        else:
            i += 1
    c = c.copy()
    for a, b in zones:
        idx = np.arange(a, b + 1)
        side = 0 if np.mean(k[idx]) > 0 else 1        # inner side
        Ein = _dense(L if side == 0 else R, 0.1); Eout = _dense(R if side == 0 else L, 0.1)
        _, jm = cKDTree(Ein).query(c[idx[len(idx) // 2]])
        Ein = np.roll(Ein, len(Ein) // 2 - jm, axis=0)   # zone in the middle of the index range: no wrap
        Es = circular_smooth(Ein, HAIRPIN_ROUND / 0.1)            # rounded inner edge (0.1 m spacing)
        te, ne = tangents_closed(Es)
        inward = -ne if side == 0 else ne
        _, j = cKDTree(Es).query(c[idx])
        sub = np.arange(max(0, j.min() - 400), min(len(Es), j.max() + 400))
        d = _equidistant(Es[sub], inward[sub], cKDTree(Ein), cKDTree(Eout))
        # the distance must change slowly along the edge or the centreline's normals tilt off the edge's and cross:
        # Gaussian over 6 m of rounded edge
        g = np.exp(-0.5 * (np.arange(-180, 181) / 60.0) ** 2); g /= g.sum()
        d = np.convolve(np.pad(d, 180, mode='edge'), g, 'same')[180:-180]
        O = Es[sub] + inward[sub] * d[:, None]
        Oi = O[cKDTree(O).query(c[idx])[1]]
        bl = np.clip(np.minimum(idx - a, b - idx) / 15.0, 0, 1)
        bl = (1 - np.cos(np.pi * bl)) / 2
        c[idx] = c[idx] * (1 - bl[:, None]) + Oi * bl[:, None]
        print(f'  hairpin fix: lap stations {(a + z0) % n}-{(b + z0) % n} ({"LR"[side]} inner), max ratio {ratio[idx].max():.2f}, '
              f'inner distance {d.min():.1f}..{d.max():.1f} m')
    c = np.roll(c, z0, axis=0)
    c, _ = resample_closed(circular_smooth(c, 1.5), 1.0)
    return c, zones


def edge_order_check(c, w, side_sign, E):
    """Reconstructed edge points c + n*w must advance monotonically along the measured edge E (no folds)."""
    t, nv = tangents_closed(c)
    P = c + side_sign * nv * w[:, None]
    tree = cKDTree(E)
    d, j = tree.query(P)
    dj = np.diff(np.r_[j, j[0]])
    n = len(E)
    dj = (dj + n // 2) % n - n // 2
    return d, dj


def finish(fr, ref, EL, ER, samplers, out_path, guides_path=None, layers=fine.LAYERS, extra=None):
    """Stages 2-4: splice guides into the coarse edges, fine edges, centreline + widths. samplers: dict flight ->
    sampler(x, y) in the local frame. Saves an npz with centre, wl, wr, EL, ER and the verification arrays."""
    edges = {0: (resample_closed(EL, 1.0)[0], None), 1: (resample_closed(ER, 1.0)[0], None)}
    if guides_path and Path(guides_path).exists():
        for G in load_guides(fr, guides_path):
            E, _ = edges[G['side']]
            edges[G['side']] = splice(E, G)
    out = dict(ref=ref, **(extra or {}))
    for side in (0, 1):
        E, fixed = edges[side]
        if fixed is None:
            fixed = np.zeros(len(E), bool)
        r = fine_edge(samplers, E, side, fixed, layers)
        tag = 'LR'[side]
        out[f'E{tag}'] = r['E']; out[f'z{tag}'] = r['z']; out[f'wave{tag}'] = r['wave']; out[f'fixed{tag}'] = fixed
        out[f'Ein{tag}'] = r['E'] - r['o'] * r['z'][:, None]; out[f'o{tag}'] = r['o']
        for fl in samplers:
            for key in ('line', 'step', 'clipped'):
                out[f'{fl}_{key}{tag}'] = r['per'][fl][key]
            out[f'indep_{fl}{tag}'] = r['indep'][fl]
        v = np.concatenate([r['indep'][fl][np.isfinite(r['indep'][fl])] for fl in samplers])
        print(f'edge {tag}: {len(E)} m, independent line checks n {len(v)}: p50 {np.median(np.abs(v)):.3f} '
              f'p95 {np.percentile(np.abs(v), 95):.3f} within 1 px {np.mean(np.abs(v) <= 0.25):.3f}', flush=True)
    c, dl, dr = centre_from_edges(out['EL'], out['ER'], ref)
    out.update(centre=c, wl=dl, wr=dr)
    for nm, w, sg, E in (('L', dl, 1, out['EL']), ('R', dr, -1, out['ER'])):
        d, dj = edge_order_check(c, np.nan_to_num(w), sg, E)
        print(f'  reconstructed edge {nm}: off measured edge max {d.max():.3f} m (1 m vertices); backward steps '
              f'{(dj < 0).sum()}, jumps > 3 m {(dj > 3).sum()}')
    print(f'centreline {len(c)} m; width median {np.nanmedian(dl + dr):.2f} min {np.nanmin(dl + dr):.2f} '
          f'max {np.nanmax(dl + dr):.2f}; NaN widths L {np.isnan(dl).sum()} R {np.isnan(dr).sum()}')
    np.savez(out_path, **out)
    return out

