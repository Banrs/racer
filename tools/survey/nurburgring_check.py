"""Verification numbers and suspect lists for a Nürburgring planform npz (planform.finish output).

    python nurburgring_check.py <npz> [--own]

Prints, per edge: measurement coverage by source and kind, independent checks restricted to stations where the
leave-one-out fit is supported by the other source (its lines within +-5 m), smoothness (Spa-style: per-side width
minus its 30 m-smoothed copy (Gaussian FWHM 30 m); also the edge polyline's deviation from a 30 m-smoothed copy, which
curvature dominates, and the fit wavelength), and runs of stations worth a look: unmeasured gaps > 15 m, places where
the fit left the coarse edge by > 0.8 m, width jumps, DOP-LiDAR disagreements > 0.2 m.
    python nurburgring_check.py <24h npz> <nordschleife npz> --shared     (shared-section identity)
--own: statistics only over the edge stations the run measured itself (not held: for the 24h layout, the GP part and
the links; the shared part is the Nordschleife run's).
"""
import sys

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.spatial import cKDTree

from common import circular_smooth, tangents_closed, closed_length
from nurburgring_sources import ND


def runs(mask, min_len=1):
    n = len(mask); out = []; i = 0
    if mask.all():
        return [(0, n - 1)]
    k0 = int(np.argmin(mask))                     # start outside a run so wrap-around runs stay whole
    m = np.roll(mask, -k0)
    while i < n:
        if m[i]:
            j = i
            while j + 1 < n and m[j + 1]:
                j += 1
            if j - i + 1 >= min_len:
                out.append(((i + k0) % n, (j + k0) % n))
            i = j + 1
        else:
            i += 1
    return sorted(out)


def smooth_dev(E, wave=30.0):
    """Lateral deviation of a closed 1 m polyline from its Gaussian-smoothed copy (sigma ~ wave/(2*pi))."""
    S = circular_smooth(E, wave / (2 * np.pi))
    t, nl = tangents_closed(S)
    return ((E - S) * nl).sum(1)


def supported(per_line, k=5):
    return uniform_filter1d(np.isfinite(per_line).astype(float), 2 * k + 1, mode='wrap') > 0


def width_wiggle(w, fwhm=30.0):
    """Spa-style smoothness: per-side width (offset of the edge along the centre normals) minus its Gaussian-smoothed
    copy (FWHM fwhm m)."""
    w = np.asarray(w, float)
    ok = np.isfinite(w)
    w = np.where(ok, w, np.interp(np.arange(len(w)), np.nonzero(ok)[0], w[ok]))
    return w - circular_smooth(w, fwhm / 2.355)


STALE = None     # function E (local) -> bool: sections resurfaced after the 2023 DOP (nurburgring_register.stale_mask)


def main(npz, own=False):
    global STALE
    from nurburgring_sources import frame
    from nurburgring_register import stale_mask
    STALE = stale_mask(frame())
    f = np.load(ND / npz)
    keys = f.files
    srcs = sorted({k[len('indep_'):-1] for k in keys if k.startswith('indep_')})
    c = f['centre']
    print(f'{npz}: centreline {closed_length(c):.1f} m, stations {len(c)}')
    for tag in 'LR':
        E = f[f'E{tag}']; n = len(E)
        sel = ~f[f'fixed{tag}'] if own and f'fixed{tag}' in keys else np.ones(n, bool)
        print(f'--- edge {tag} ({n} stations{f", {sel.sum()} measured by this run" if own else ""})')
        for s in srcs:
            line = f[f'{s}_line{tag}']; step = f[f'{s}_step{tag}']
            print(f'  {s}: line {np.isfinite(line).mean():.3f}  step {np.isfinite(step).mean():.3f}  '
                  f'any {(np.isfinite(line) | np.isfinite(step)).mean():.3f}')
        stale = STALE(E) if STALE is not None else np.zeros(n, bool)
        for s in srcs:
            d = f[f'indep_{s}{tag}']
            others = [o for o in srcs if o != s]
            sup = np.zeros(n, bool)
            for o in others:
                sup |= supported(f[f'{o}_line{tag}'])
            for lab, ok in (('', np.isfinite(d) & sup & sel), (' [no stale]', np.isfinite(d) & sup & sel & ~stale)):
                if ok.sum() and (lab == '' or stale.any()):
                    a = np.abs(d[ok])
                    print(f'  indep {s:6s} vs fit without it{lab}: n {ok.sum():6d}  median {np.median(a):.3f}  p95 '
                          f'{np.percentile(a, 95):.3f}  within 0.20 m {np.mean(a <= 0.2):.3f}  within 0.25 m '
                          f'{np.mean(a <= 0.25):.3f}  (signed median {np.median(d[ok]):+.3f})')
        sd = smooth_dev(E)[sel]
        ww = np.abs(width_wiggle(f['wl' if tag == 'L' else 'wr']))
        print(f'  smoothness (Spa): width minus 30 m-smoothed width p50 {np.median(ww) * 1000:.1f} mm p95 '
              f'{np.percentile(ww, 95) * 1000:.1f} mm p99 {np.percentile(ww, 99) * 1000:.1f} mm max {ww.max() * 1000:.0f} mm'
              f' at centre station {int(np.argmax(ww))}')
        print(f'  edge polyline minus 30 m-smoothed copy (curvature-dominated) p50 {np.median(np.abs(sd)) * 1000:.1f} mm'
              f' p95 {np.percentile(np.abs(sd), 95) * 1000:.1f} mm; fit wavelength < 15 m at '
              f'{np.mean(f[f"wave{tag}"][sel] < 15):.3f} of stations')
        # unmeasured runs (no line or step from any source within the station)
        meas = np.zeros(n, bool)
        for s in srcs:
            meas |= np.isfinite(f[f'{s}_line{tag}']) | np.isfinite(f[f'{s}_step{tag}'])
        gaps = runs(~meas, 15)
        print(f'  unmeasured runs >= 15 m: {gaps}')
        z = f[f'z{tag}']
        far = runs(np.abs(z) > 0.8, 3)
        print(f'  fit > 0.8 m from the (spliced) coarse edge: {far}')
        if 'lidar' in srcs and 'dop' in srcs:
            dd = f[f'indep_dop{tag}']
            bad = uniform_filter1d(np.nan_to_num(np.abs(dd) > 0.2).astype(float), 11, mode='wrap') > 0.5
            print(f'  DOP line off the fit without DOP by > 0.2 m (11 m runs): {runs(bad, 5)}')
        # map edge stations to centre stations for reporting
        j = cKDTree(c).query(E)[1]
        f2 = {'gaps': [(int(j[a]), int(j[b])) for a, b in gaps]}
        print(f'  (gaps in centre stations: {f2["gaps"]})')
    wl, wr = f['wl'], f['wr']
    w = wl + wr
    jump = np.abs(np.diff(np.r_[w, w[0]]))
    print(f'width: median {np.nanmedian(w):.2f} min {np.nanmin(w):.2f} max {np.nanmax(w):.2f}; per-metre width change > 0.1 m at '
          f'{runs(jump > 0.1, 1)[:40]}')


def seg_dist(P, E):
    """Distance from each point of P to the polyline E (closed, 1 m vertices): point-to-segment."""
    tree = cKDTree(E)
    _, j = tree.query(P, k=2)
    best = np.full(len(P), np.inf)
    n = len(E)
    for jj in (j[:, 0], j[:, 1]):
        for a, b in ((jj, (jj + 1) % n), ((jj - 1) % n, jj)):
            A, B = E[a], E[b]
            d = B - A; L2 = np.maximum((d ** 2).sum(1), 1e-12)
            t = np.clip(((P - A) * d).sum(1) / L2, 0, 1)
            best = np.minimum(best, np.hypot(*(P - (A + d * t[:, None])).T))
    return best


def shared_identity(npz24, npzns):
    """24h edges / centre against the Nordschleife ones where the 24h run held them (fixed stations)."""
    a = np.load(ND / npz24); b = np.load(ND / npzns)
    print(f'shared-section identity {npz24} vs {npzns}:')
    for tag in 'LR':
        fx = a[f'fixed{tag}']
        d = seg_dist(a[f'E{tag}'][fx], b[f'E{tag}'])
        print(f'  edge {tag}: {fx.sum()} held stations; distance to the NS edge median {np.median(d) * 1000:.1f} mm '
              f'p95 {np.percentile(d, 95) * 1000:.1f} mm max {d.max() * 1000:.1f} mm')
    # centre: 24h centre stations whose both edges are held, 100 m away from the ends of the held part
    c = a['centre']
    jl = cKDTree(a['EL']).query(c)[1]; jr = cKDTree(a['ER']).query(c)[1]
    held = a['fixedL'][jl] & a['fixedR'][jr]
    core = uniform_filter1d(held.astype(float), 201, mode='wrap') > 0.999
    d = seg_dist(c[core], b['centre'])
    print(f'  centre (>= 100 m inside the held part, {core.sum()} stations): distance to the NS centre median '
          f'{np.median(d) * 1000:.1f} mm p95 {np.percentile(d, 95) * 1000:.1f} mm max {d.max() * 1000:.1f} mm')


if __name__ == '__main__':
    if '--shared' in sys.argv:
        args = [x for x in sys.argv[1:] if not x.startswith('--')]
        shared_identity(args[0], args[1])
    else:
        main(sys.argv[1], own='--own' in sys.argv)
