"""Flag stretches where a planform edge sits on a WIDE or COLOURED bright band rather than a thin white line.

fine.measure accepts a luminance ridge up to ~0.5 m wide as a 'line' and takes its centre; on a light-blue band or a
kerb block beside the white line that puts the edge at the band's centre (handoff section 6). For every edge vertex
and flight (co-registered): the brightness profile along the outward normal, the ridge nearest the fitted edge
(within +-RIDGE m), its full width at half maximum and its chroma. Stretches of at least MINRUN m whose median width
exceeds WMAX, or whose chroma exceeds CMAX, are listed (centre stations) for a look on close-up crops. A flag is a
place to look at, not a measurement.
    python sarthe_bands.py [npz] [--flights 2025,2022]
"""
import sys

import numpy as np
from scipy.ndimage import uniform_filter1d, median_filter
from scipy.spatial import cKDTree

import fine
from sarthe_sources import frame, SDATA
from sarthe_register import shifted_sampler

# thresholds from the first run (cw4): the circuit's white edge lines read FWHM 0.46 m median, p90 0.60 m, chroma
# about 0.05 in these flights, so only clearly wider or more coloured ridges are flagged
RIDGE, WMAX, CMAX, MINRUN = 0.3, 0.62, 0.12, 6


def ridge_props(rgb, u):
    """Per station: (ridge centre, FWHM, chroma at the peak, contrast) of the ridge nearest u = 0."""
    n = rgb.shape[0]
    rgb = np.nan_to_num(rgb[..., :3])
    lum = rgb.mean(-1)
    inb = (u > -2.4) & (u < -0.7)
    aref = median_filter(np.median(lum[:, inb], axis=1), 9, mode='wrap')
    e = uniform_filter1d(lum - aref[:, None], 3, axis=1)
    chroma = rgb.max(-1) - rgb.min(-1)
    out = np.full((n, 4), np.nan)
    win = np.nonzero(np.abs(u) <= RIDGE)[0]
    for i in range(n):
        j = win[int(np.argmax(e[i, win]))]
        ep = e[i, j]
        if ep < 0.08:
            continue
        h = ep / 2
        a = j
        while a > 0 and e[i, a] > h:
            a -= 1
        b = j
        while b < len(u) - 1 and e[i, b] > h:
            b += 1
        if a == 0 or b == len(u) - 1:
            continue
        ua = u[a] + (h - e[i, a]) / max(e[i, a + 1] - e[i, a], 1e-6) * (u[1] - u[0])
        ub = u[b] - (h - e[i, b]) / max(e[i, b - 1] - e[i, b], 1e-6) * (u[1] - u[0])
        out[i] = ((ua + ub) / 2, ub - ua, chroma[i, j], ep)
    return out


def runs(mask):
    n = len(mask); res = []; i = 0
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            res.append((i, j)); i = j + 1
        else:
            i += 1
    return res


def main(argv):
    pos = [a for a in argv[1:] if not a.startswith('--')]
    npz = pos[0] if pos else 'planform.npz'
    fls = argv[argv.index('--flights') + 1].split(',') if '--flights' in argv else ['2025', '2022']
    f = np.load(SDATA / npz); fr = frame()
    CT = cKDTree(f['centre'])
    u = np.arange(-2.6, 1.0 + 1e-9, fine.DD)
    res = {}
    for tag, side in (('L', 0), ('R', 1)):
        E = f[f'E{tag}']
        o = fine.outward_normals(E, side)
        cs = CT.query(E)[1]
        skip = f[f'skip{tag}'] if f'skip{tag}' in f else np.zeros(len(E), bool)
        for fl in fls:
            pr = ridge_props(fine.profiles(shifted_sampler(fr, fl), E, o, u), u)
            res[f'{tag}{fl}'] = pr
            w = pr[:, 1]; c = pr[:, 2]
            wm = uniform_filter1d(np.nan_to_num(w, nan=0.0), 5, mode='wrap')
            cm = uniform_filter1d(np.nan_to_num(c, nan=0.0), 5, mode='wrap')
            ok = np.isfinite(w)
            print(f'{tag} {fl}: ridge at {ok.mean() * 100:.0f} % of vertices; FWHM median {np.nanmedian(w):.3f} m, '
                  f'p90 {np.nanpercentile(w, 90):.3f}; ridge centre vs edge median {np.nanmedian(pr[:, 0]):+.3f}', flush=True)
            for nm, m in (('wide', (wm > WMAX) & ~skip), ('coloured', (cm > CMAX) & ~skip)):
                for a, b in runs(m):
                    if b - a + 1 < MINRUN:
                        continue
                    idx = np.arange(a, b + 1)
                    print(f'   {nm:8s} centre s {cs[a]:5d}-{cs[b]:5d} ({b - a + 1:3d} m): FWHM {np.nanmedian(w[idx]):.2f} m, '
                          f'chroma {np.nanmedian(c[idx]):.2f}, ridge centre {np.nanmedian(pr[idx, 0]):+.2f} m')
    np.savez(SDATA / 'bands.npz', **res)


if __name__ == '__main__':
    main(sys.argv)
