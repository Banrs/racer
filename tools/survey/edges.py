"""Track-edge tracking along a reference line, from orthophoto samplers.

For every station of a closed reference line (uniform 1 m spacing) the images are sampled across the track and each
sample is classified (track asphalt, white paint, kerb paint, vegetation, other). The track edge on a side is where
the asphalt that carries the reference line ends: at a white line, a kerb, grass or gravel. Each side's edge is linked
from station to station by a Viterbi path over lateral offsets with a smoothness penalty and a jump limit, so a
shadowed or worn stretch is bridged smoothly rather than snapped to the nearest bright feature.

The result is a measurement, not the answer: callers compare it with independent sources before using it.
"""
import numpy as np
from scipy.ndimage import grey_opening, maximum_filter1d


def cross_profiles(sampler, ref, nrm, D=18.0, dd=0.05, chunk=400):
    """Samples across the track: (n, m, bands) with offsets (m,) from -D to D (+ = left)."""
    offs = np.arange(-D, D + dd / 2, dd)
    n = len(ref)
    out = None
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        P = ref[a:b, None, :] + nrm[a:b, None, :] * offs[None, :, None]
        v = sampler(P[..., 0], P[..., 1])
        if out is None:
            out = np.empty((n, len(offs), v.shape[-1]), np.float32)
        out[a:b] = v
    return offs, out


def classify(rgb, nir=None, offs=None, core=2.0, along=15):
    """Per-sample classes from RGB (0..1) and optional NIR. Returns dict of float masks (0/1) and luminance.

    Asphalt is judged against the colour of the road itself: the median across the middle `core` m of each station,
    smoothed over `along` stations, so a lighter new surface or a hazy image is still asphalt and a concrete strip
    beside it is not.
    """
    from scipy.ndimage import uniform_filter1d
    R, G, B = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    lum = (R + G + B) / 3
    chroma = np.max(rgb, -1) - np.min(rgb, -1)
    if nir is not None:
        ndvi = (nir - R) / np.maximum(nir + R, 1e-3)
        veg = ndvi > 0.22
    else:
        veg = (G > R + 0.03) & (G > B - 0.02) & (lum < 0.5)
    red = (R > G + 0.12) & (R > B + 0.12)                          # red kerb / red paint
    yellow = (R > 0.5) & (G > 0.5) & (B < 0.93 * G) & (B < R)       # yellow kerb (hazy images keep B fairly high)
    green_paint = (G > R + 0.08) & ~veg
    if offs is not None:
        mid = np.abs(offs) <= core
        ref = np.nanmedian(rgb[:, mid, :], axis=1)                   # (n, 3)
        ref = uniform_filter1d(ref, along, axis=0, mode='wrap')
        dcol = np.linalg.norm(rgb - ref[:, None, :], axis=-1)
        rl = ref.mean(-1)[:, None]
        # shadows darken the road without changing its hue much: allow darker, not lighter
        dl = lum - rl
        asphalt = (~veg) & (chroma < 0.14) & (dl < 0.09) & (dl > -0.3) & (dcol < 0.3) & ~red & ~green_paint
        white = (dl > 0.16) & (chroma < 0.16) & ~yellow & ~veg
    else:
        white = (lum > 0.6) & (chroma < 0.14) & ~yellow
        asphalt = (~veg) & (chroma < 0.13) & (lum > 0.1) & (lum < 0.6) & ~red & ~green_paint
    return dict(lum=lum, veg=veg.astype(np.float32), red=red.astype(np.float32), yellow=yellow.astype(np.float32),
                green=green_paint.astype(np.float32), white=white.astype(np.float32), asphalt=asphalt.astype(np.float32))


def _box(a, lo, hi):
    """Mean of a over the window [i+lo, i+hi) along axis 1 for every i (clipped at the ends)."""
    m = a.shape[1]
    cs = np.cumsum(np.pad(a, ((0, 0), (1, 0))), axis=1)
    idx = np.arange(m)
    a0 = np.clip(idx + lo, 0, m); a1 = np.clip(idx + hi, 0, m)
    return (cs[:, a1] - cs[:, a0]) / np.maximum(a1 - a0, 1)


def boundary_scores(offs, cls, side, dd=0.05):
    """Evidence (0..1) that the track's asphalt ends at each offset, for one side (0: d > 0, 1: d < 0).

    The inboard 1.2 m must be asphalt; the outboard 0.3 m must not be (white line, kerb paint, vegetation, green paint
    or anything bright). A white line gets full weight; a bare change of material slightly less.
    """
    k = lambda m: int(round(m / dd))
    s = 1 if side == 0 else -1
    asph, white = cls['asphalt'], cls['white']
    paint = np.clip(cls['red'] + cls['yellow'] + cls['green'] + white, 0, 1)
    nonasph = np.clip(1 - asph, 0, 1)
    if s > 0:
        inb = _box(asph, -k(1.2), -k(0.1))
        out = _box(nonasph, 0, k(0.3))
        ridge = _box(white, -k(0.05), k(0.3))
        mat = _box(np.clip(paint + cls['veg'], 0, 1), 0, k(0.5))
    else:
        inb = _box(asph, k(0.1) + 1, k(1.2) + 1)
        out = _box(nonasph, -k(0.3) + 1, 1)
        ridge = _box(white, -k(0.3) + 1, k(0.05) + 1)
        mat = _box(np.clip(paint + cls['veg'], 0, 1), -k(0.5) + 1, 1)
    inb = np.clip((inb - 0.6) / 0.35, 0, 1)
    out = np.clip((out - 0.5) / 0.4, 0, 1)
    score = inb * out * np.maximum(np.clip(ridge * 3, 0, 1), 0.75 * np.clip(mat * 1.5, 0, 1))
    # keep only local maxima along the profile: one boundary per transition
    peak = score >= maximum_filter1d(score, size=7, axis=1)
    return np.where(peak, score, 0.0)


def viterbi_edge(offs, score, side, dmin=2.0, dmax=17.0, jump=0.35, smooth=8.0, miss=0.15, wrap=300, prior=None,
                 prior_w=0.0, anchors=None, penalty=None):
    """Best smooth path of a side's edge offset. score: (n, m). Returns offsets (n,) and the evidence on the path.

    Cost per station: -score at the chosen offset (or a miss penalty where there is no evidence) + smooth * step^2 (m).
    anchors: {station: offset} hard constraints (±0.3 m). Closed loops are unrolled `wrap` stations at both ends.
    """
    n, m = score.shape
    sel = (offs >= dmin) & (offs <= dmax) if side == 0 else (offs <= -dmin) & (offs >= -dmax)
    cols = np.where(sel)[0]
    S = score[:, cols]
    od = offs[cols]
    dd = od[1] - od[0]
    K = int(np.ceil(jump / abs(dd)))
    gain = np.maximum(S, 0) - miss
    if penalty is not None:
        gain = gain - penalty[:, cols]
    if prior is not None:
        gain = gain - prior_w * (np.abs(od[None, :]) - np.abs(prior[:, None])) ** 2
    if anchors:
        for st, d in anchors.items():
            gain[st % n, np.abs(od - d) > 0.3] -= 1e3
    order = np.r_[np.arange(n - wrap, n), np.arange(n), np.arange(0, wrap)]
    G = gain[order]
    T = len(order)
    shifts = np.arange(-K, K + 1)
    pen = smooth * (shifts * dd) ** 2
    acc = G[0].copy()
    back = np.zeros((T, len(cols)), np.int16)
    for t in range(1, T):
        best = np.full(len(cols), -np.inf); arg = np.zeros(len(cols), np.int16)
        for k, s in enumerate(shifts):
            cand = np.full(len(cols), -np.inf)
            if s >= 0:
                cand[s:] = acc[:len(cols) - s] - pen[k]
            else:
                cand[:s] = acc[-s:] - pen[k]
            better = cand > best
            best[better] = cand[better]; arg[better] = s
        acc = best + G[t]
        back[t] = arg
    path = np.zeros(T, np.int64)
    path[-1] = int(np.argmax(acc))
    for t in range(T - 1, 0, -1):
        path[t - 1] = path[t] - back[t, path[t]]
    path = path[wrap:wrap + n]
    return od[path], S[np.arange(n), path]
