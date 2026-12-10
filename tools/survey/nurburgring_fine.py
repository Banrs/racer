"""Sub-pixel edge measurements for the Nürburgring: the 2025 LiDAR (reflectance + echo pulse width) and the 2023 DOP.

planform.finish() measures every source with fine.measure_all(); this module provides a replacement (installed by
nurburgring_planform.py at run time, the shared fine.py is not edited) that measures LiDAR samplers with
measure_lidar() and image samplers with fine.measure() plus a canopy / not-asphalt mask.

LiDAR edge features (u = offset along the edge's outward normal, + = away from the track), measured on the
Nordschleife (Hatzenbach-Quiddelbacher Hoehe, 1.2 km, profiles aligned on the DOP's white-line centres):
  reflectance (RIEGL, dB, 1064 nm): asphalt -10..-7; white paint -3..-2.5 at its centre; the verge right next to the
  paint -4.5 (soil, short grass), grass further out -4..-3. So a white edge line is a reflectance RIDGE (it falls by
  1-2 dB beyond its peak), centred within 0.03 m of the DOP's line centre; a kerb or a grass verge straight at the
  asphalt is a rise to a plateau. (Echo pulse width also peaks on the paint, 5.7 ns vs 5.2 asphalt and 5.6 grass, so it
  separates nothing the reflectance does not.)
  Per station (profiles averaged along the edge over ALONG_SIGMA, normalised convolution of the points):
    line: first reflectance rise outward of the asphalt whose peak falls away again by DIP_MIN of its height within
          DIP_SEARCH -> the peak (parabolic sub-sample);
    step: otherwise the rise's half-maximum point (blur does not move it).

The returned dicts have the keys fine.fit_layers() expects (line, step, clipped, ...) plus 'kind', 'u_r' and 'dip'.
"""
import numpy as np
from scipy.ndimage import uniform_filter1d, median_filter

import fine
from common import circular_smooth

DD = fine.DD
WMIN = 0.03         # supported profile sample: Gaussian-weighted points per 0.1 m cell (13 pts/m2 -> ~0.13)
ALONG_SIGMA = 1.5        # m (stations): along-edge Gaussian averaging of the LiDAR profiles
RISE_MIN = 0.05          # least rise of linear reflectance above the asphalt (~0.13) that counts as a feature
RISE_REL = 1.0           # ... and at least this fraction of the asphalt level: a lighter asphalt patch (+2..3 dB) is no edge
PEAK_SEARCH = 0.45       # m beyond the rise onset searched for the feature's peak
DIP_SEARCH = 0.45        # m beyond the peak searched for the fall that makes it a line (ridge)
DIP_MIN = 0.12           # least fall beyond the peak, as a fraction of the peak's rise above the asphalt
# Lighter-strip fix: an older, lighter asphalt strip (x1.6-1.8 the inboard asphalt in linear reflectance, below the
# RISE_REL threshold) can lie between the dark asphalt and the white edge line; the coarse edge stops at the strip, up to
# ~1.8 m inside the line. In the first fine pass, where nothing rises within the window, the search continues outward to
# REACH m (profiles extended to U1_LIDAR) for the first rise (paint x5-8; a kerb, concrete or grass x2.5+ still stops it).
REACH = 2.6
U1_LIDAR = 3.2
# ... and where the lighter asphalt is a GRADIENT up to faded paint (Kallenhard: dark -9.4 dB rising over 3 m to x2.4,
# the line only x4, x1.9 over the asphalt next to it): (a) where the peak search ends still rising, climb on to the first
# local maximum within LINE_CLIMB m (first pass: up to REACH) and take it if it is a narrow ridge; (b) a ridge (never a step) only needs to rise
# RISE_REL_LINE x the inboard level, so faded paint on lighter asphalt still counts as a line.
LINE_CLIMB = 0.9
RISE_REL_LINE = 0.5
# A climbed peak counts as paint only if 0.3 m before it the profile is no higher than the minimum within DIP_SEARCH
# beyond it (x CLIMB_NARROW of the dip): faded paint stands out on both sides (Kallenhard: x2.4 before, x2.8 beyond the
# x4 line); the bright rim of a verge rises over ~0.6 m and falls back only a little (0.5 -> 1.0 on 2026-12-10 after
# such humps were taken as lines at NS R 2950-3010, 19550-19610).
CLIMB_NARROW = 1.0


class LidarProfiles:
    """A LiDAR source for the fine stage: reflectance and pulse-width mosaics (nurburgring_raster.LidarMosaic)."""
    lidar = True

    def __init__(self, refl, pw, along=ALONG_SIGMA):
        self.refl, self.pw, self.along = refl, pw, along

    def __call__(self, x, y):              # plain sampling (review tools): reflectance as grey
        return self.refl.sample(x, y)

    def profiles(self, E, o, u):
        """Along-edge averaged profiles (n, m) of reflectance (dB) and pulse width (ns), NaN where unsupported."""
        P = E[:, None, :] + o[:, None, :] * u[None, :, None]
        out = []
        for mos in (self.refl, self.pw):
            S = np.zeros((len(E), len(u))); W = np.zeros((len(E), len(u)))
            for a in range(0, len(E), 400):
                b = min(len(E), a + 400)
                v, w = mos.value(P[a:b, :, 0], P[a:b, :, 1], weight=True)
                ok = np.isfinite(v)
                S[a:b] = np.where(ok, v * w, 0); W[a:b] = np.where(ok, w, 0)
            if self.along > 0:
                S = circular_smooth(S, self.along); W = circular_smooth(W, self.along)
            V = np.where(W > WMIN, S / np.maximum(W, 1e-9), np.nan)
            out.append(V)
        return out


def _first_rise(prof, ref, T, j_lo, j_hi, k_pk):
    """First half-maximum rise of prof above ref beyond j_lo. Returns (u-index float, peak index, peak rise) or None;
    'inside' (-1) when already above at j_lo."""
    d = prof - ref
    above = np.nonzero(d[j_lo:j_hi] > T)[0]
    if not len(above):
        return None
    j0 = j_lo + above[0]
    if j0 == j_lo:
        return -1
    seg = d[j0:j0 + k_pk]
    jp = j0 + int(np.nanargmax(seg)); dp = d[jp]
    half = dp / 2
    k = jp
    while k > j_lo and d[k] > half:
        k -= 1
    f = (half - d[k]) / max(d[k + 1] - d[k], 1e-6)
    return k + float(np.clip(f, 0, 1)), jp, dp


def measure_lidar(R, Wd, u, win=fine.WIN, reach=None, climb=None):
    """R, Wd: (n, m) reflectance (dB) and pulse width (ns) profiles. Returns the fine.measure-style dict.
    reach: where nothing rises within +-win, search on outward up to this offset (lighter-strip fix; 'ext' flags)."""
    n = R.shape[0]
    climb = np.ones(n, bool) if climb is None else np.asarray(climb, bool)
    inb = (u > -2.4) & (u < -0.7)
    out = {k: np.full(n, np.nan) for k in ('step', 'line', 'contrast', 'line_contrast', 'u_r', 'dip')}
    out['clipped'] = np.zeros(n, bool); out['inside'] = np.zeros(n, bool); out['ext'] = np.zeros(n, bool)
    out['why'] = np.zeros(n, np.int8)
    out['kind'] = np.zeros(n, np.int8)      # kind: 1 line (ridge), 2 line found by climbing a gradient, 3 step,
                                            # 4 line found with the lower ridge threshold
    with np.errstate(all='ignore'):
        aref = np.nanmedian(R[:, inb], axis=1)
        rnoise = 1.4826 * np.nanmedian(np.abs(R[:, inb] - aref[:, None]), axis=1)
    aref = median_filter(np.nan_to_num(aref, nan=0.15), 9, mode='wrap')
    rnoise = median_filter(np.nan_to_num(rnoise, nan=0.03), 9, mode='wrap')
    Tr = np.maximum(np.maximum(RISE_MIN, 4 * rnoise), RISE_REL * aref)
    Tl = np.maximum(np.maximum(RISE_MIN, 4 * rnoise), RISE_REL_LINE * aref)
    j_lo, j_hi = np.searchsorted(u, -win), np.searchsorted(u, win)
    k_pk = int(round(PEAK_SEARCH / DD)); k_ln = int(round(DIP_SEARCH / DD)); k_cl = int(round(LINE_CLIMB / DD))
    j_rc = np.searchsorted(u, reach) if reach is not None else j_hi
    for i in range(n):
        r = R[i]
        if not np.isfinite(r[j_lo:min(len(u), j_hi + k_pk + k_ln)]).all():
            out['why'][i] = 1
            continue
        fr = _first_rise(r, aref[i], Tr[i], j_lo, j_hi, k_pk)
        ridge_only = False
        if fr is None:                               # (b) faded paint on lighter asphalt: a ridge with a lower rise
            fr = _first_rise(r, aref[i], Tl[i], j_lo, j_hi, k_pk)
            ridge_only = fr is not None and fr != -1
        if fr is None and j_rc > j_hi:
            # lighter-strip fix: on outward, within the run of supported samples
            bad = np.nonzero(~np.isfinite(r[j_hi:]))[0]
            lim = min(j_rc, (j_hi + bad[0] if len(bad) else len(u)) - k_pk - k_ln - k_cl)
            if lim > j_hi:
                fr = _first_rise(r, aref[i], Tr[i], j_hi - 1, lim, k_pk)
                if fr is None:
                    fr = _first_rise(r, aref[i], Tl[i], j_hi - 1, lim, k_pk)
                    ridge_only = fr is not None and fr != -1
                if fr is not None and fr != -1:
                    out['ext'][i] = True
        if fr is None:
            out['why'][i] = 2
            continue
        if fr == -1:
            out['inside'][i] = True; out['why'][i] = 3
            continue
        jr, jp, dp = fr
        out['u_r'][i] = u[0] + jr * DD; out['contrast'][i] = dp
        # a paint line is a reflectance ridge: the peak falls away again on its far side (to asphalt, or to the darker
        # verge next to the paint); a kerb, concrete or a grass verge straight at the asphalt rises to a plateau.
        far = r[jp:jp + k_ln] - aref[i]
        dip = (dp - np.min(far)) / dp
        ridge = dip > DIP_MIN and dp - np.min(far) > 3 * rnoise[i]
        if not ridge and k_cl and climb[i] and np.argmax(far) > 0:
            # (a) still rising beyond the peak search (a gradient of lighter asphalt up to the paint): climb on
            sm = uniform_filter1d(r, 11)                 # 0.2 m box: noise must not stop the climb
            jmax = max(jp + k_cl, j_rc)                  # first pass: as far as the outward reach
            j = jp
            while (j + 1 < len(u) and j < jmax and np.isfinite(sm[j + 1])
                   and sm[j + 1] >= sm[j] - 0.25 * rnoise[i]):
                j += 1
            j = max(jp, j - 5 + int(np.argmax(r[max(jp, j - 5):j + 6])))     # the raw peak near the smoothed one
            if j < jmax and j + k_ln <= len(u):
                dm = r[j] - aref[i]
                farm = r[j:j + k_ln] - aref[i]
                kb = int(round(0.3 / DD))
                if np.isfinite(farm).all() and dm > 0 and j - kb >= 0:
                    dipm = (dm - np.min(farm)) / dm
                    narrow = r[j - kb] - aref[i] <= dm - CLIMB_NARROW * (dm - np.min(farm))   # paint, not a verge hump
                    if dipm > DIP_MIN and dm - np.min(farm) > 3 * rnoise[i] and narrow:
                        jp, dp, dip, ridge = j, dm, dipm, True
                        out['kind'][i] = 2                   # flagged: line found by climbing
        out['dip'][i] = dip
        if ridge:
            out['line'][i] = u[0] + fine._parabola(r - aref[i], jp) * DD
            out['line_contrast'][i] = dp
            if out['kind'][i] != 2:
                out['kind'][i] = 4 if ridge_only else 1
        elif not ridge_only:
            out['step'][i] = out['u_r'][i]; out['kind'][i] = 3
        else:
            out['why'][i] = 2
    return out


def measure_fall(V, u, win=fine.WIN, rel=0.25):
    """First DARKENING outward of the inboard surface (e.g. the Karussell's concrete bowl, bright in both sources,
    ending at a dark drainage gutter): half-minimum point of the fall. V: (n, m) profiles (luminance or linear
    reflectance). Returns positions (NaN where none)."""
    n = V.shape[0]
    inb = (u > -2.0) & (u < -0.6)
    out = np.full(n, np.nan)
    with np.errstate(all='ignore'):
        ref = np.nanmedian(V[:, inb], axis=1)
    j_lo, j_hi = np.searchsorted(u, -win), np.searchsorted(u, win)
    k = int(round(0.5 / DD))
    for i in range(n):
        v = V[i]
        if not np.isfinite(ref[i]) or not np.isfinite(v[j_lo:j_hi + k]).all():
            continue
        d = ref[i] - v                                  # darkening
        T = rel * ref[i]
        below = np.nonzero(d[j_lo:j_hi] > T)[0]
        if not len(below) or below[0] == 0:
            continue
        j0 = j_lo + below[0]
        jt = j0 + int(np.argmax(d[j0:j0 + k])); dt = d[jt]
        jj = jt
        while jj > j_lo and d[jj] > dt / 2:
            jj -= 1
        f = (dt / 2 - d[jj]) / max(d[jj + 1] - d[jj], 1e-9)
        out[i] = u[jj] + np.clip(f, 0, 1) * DD
    return out


KLINE_INB = (-0.75, -0.2)   # m: inboard reference window of mode 'kline' (the dark strip just inside the line)
KLINE_WIN = 0.45            # m: its search window round the guide
KLINE_T = 0.6               # least ridge height above the inboard reference, as a fraction of that reference


def measure_kline(V, u, lidar=True):
    """Mode 'kline' (Karussell, Mini-Karussell): the white edge line beyond a dark asphalt strip that itself lies beyond
    a bright concrete bowl. The guide is drawn on the line, so the ordinary inboard window (-2.4..-0.7 m) would sit on
    the concrete: here the reference is the strip just inside the line (KLINE_INB) and the search stays within
    KLINE_WIN of the guide. V: (n, m) linear reflectance (LiDAR) or luminance (DOP). Returns (line, step): the ridge's
    peak (parabolic), or, where the paint runs straight into an equally bright kerb (no fall beyond it), the rise's
    half-maximum point (LiDAR only)."""
    n = V.shape[0]
    line = np.full(n, np.nan); step = np.full(n, np.nan)
    inb = (u > KLINE_INB[0]) & (u < KLINE_INB[1])
    with np.errstate(all='ignore'):
        ref = np.nanmedian(V[:, inb], axis=1)
    j_lo, j_hi = np.searchsorted(u, -KLINE_WIN), np.searchsorted(u, KLINE_WIN)
    k_ln = int(round(0.3 / DD))
    for i in range(n):
        v = V[i]
        if not np.isfinite(ref[i]) or not np.isfinite(v[j_lo:j_hi + k_ln]).all():
            continue
        d = v - ref[i]
        T = KLINE_T * ref[i] if lidar else max(0.08, KLINE_T * ref[i])
        above = np.nonzero(d[j_lo:j_hi] > T)[0]
        if not len(above) or above[0] == 0:
            continue
        j0 = j_lo + above[0]
        jp = j0 + int(np.argmax(d[j0:j0 + k_ln])); dp = d[jp]
        far = d[jp:jp + k_ln]
        if far.min() < (1 - 2 * DIP_MIN) * dp:              # ridge: falls again beyond the peak
            line[i] = u[0] + fine._parabola(d, jp) * DD
        elif lidar:
            k = jp
            while k > j_lo and d[k] > dp / 2:
                k -= 1
            f = (dp / 2 - d[k]) / max(d[k + 1] - d[k], 1e-9)
            step[i] = u[k] + np.clip(f, 0, 1) * DD
    return line, step


def canopy_mask(rgb, u):
    """Stations whose inboard DOP profile does not look like asphalt (tree crowns, deep shadow): no measurement."""
    inb = (u > -2.4) & (u < -0.7)
    m = np.nanmedian(rgb[:, inb, :3], axis=1)
    lum = m.mean(-1); chroma = m.max(-1) - m.min(-1)
    green = (m[:, 1] > m[:, 0] + 0.02) & (m[:, 1] > m[:, 2])
    bad = (chroma > 0.09) | green | (lum < 0.12) | ~np.isfinite(lum)
    return median_filter(bad.astype(np.uint8), 5, mode='wrap').astype(bool)


ZONES = None          # set by install(): function (E, side) -> per-station mode name ('' = ordinary)
# Zone modes: ''      ordinary;
#             'hold'  no measurement (the edge stays where the guide / coarse edge put it: junction mouths, the part of
#                     the 24h layout taken from the Nordschleife run);
#             'line'  white-line centres only, no steps (edges inside paved run-off: the GP part, lay-bys);
#             'kline' the white edge line beyond a dark strip and a bright concrete bowl (Karussell, Mini-Karussell; the
#                     guide is drawn on the line: measure_kline);
#             'fall'  the first DARKENING outward instead of the first rise (superseded by 'kline' at the Karussell);
#             'climb' the LiDAR may climb a lighter-asphalt gradient to faded paint (kind 2). Only in these zones: elsewhere
#                     the climb took the bright rim of the verge for paint (NS R 2950-3010, 19550-19610, Fuchsroehre).
PAD = 12              # stations of padding measured round each run of non-held stations (along-edge filters)


def _runs(mask):
    """Index arrays (circular) of the runs of True in mask."""
    n = len(mask)
    if mask.all():
        return [np.arange(n)]
    k0 = int(np.argmin(mask))
    m = np.roll(mask, -k0)
    d = np.diff(np.r_[0, m.astype(np.int8), 0])
    return [(np.arange(a, b) + k0) % n for a, b in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0])]


def _measure_one(nm, smp, E, o, win, first, mode):
    lidar = getattr(smp, 'lidar', False)
    if lidar:
        u = np.arange(fine.U0, (U1_LIDAR if first else fine.U1) + DD / 2, DD)
        R, Wd = smp.profiles(E, o, u)
        m = measure_lidar(R, Wd, u, win, reach=REACH if first else None, climb=mode == 'climb')
        V = R
    else:
        u = np.arange(fine.U0, fine.U1 + DD / 2, DD)
        rgb = fine.profiles(smp, E, o, u)
        m = fine.measure(rgb, u, win)
        bad = canopy_mask(rgb, u)
        for k in ('step', 'line', 'contrast', 'line_contrast'):
            m[k][bad] = np.nan
        m['canopy'] = bad
        # sections resurfaced after the image was flown: measured (for the record) but not fitted
        m['stale'] = getattr(smp, 'stale', lambda E: np.zeros(len(E), bool))(E)
        V = rgb[..., :3].mean(-1)
    fall = mode == 'fall'
    if fall.any():
        fv = measure_fall(V[fall], u, win)
        m['line'][fall] = fv if lidar else np.where(m['canopy'][fall], np.nan, fv)
        m['step'][fall] = np.nan
        if lidar:
            m['kind'][fall] = 5
    kl = mode == 'kline'
    if kl.any():
        ln, st = measure_kline(V[kl], u, lidar)
        m['line'][kl] = ln if lidar else np.where(m['canopy'][kl], np.nan, ln)
        m['step'][kl] = st
        if lidar:
            m['kind'][kl] = np.where(np.isfinite(ln), 6, np.where(np.isfinite(st), 7, 0))
            m['why'][kl] = np.where(np.isfinite(ln) | np.isfinite(st), 0, 2)
            m['inside'][kl] = False
            m['ext'][kl] = False
    m['step'][mode == 'line'] = np.nan
    return m


def measure_all(samplers, E, side, win=fine.WIN):
    """Replacement for fine.measure_all (same signature and result). The first pass (win > 1) uses the LiDAR's
    outward reach (lighter-strip fix). Stations in 'hold' zones are not measured: the others are measured run by run
    (padded by PAD stations, so the along-edge filters see no held stations)."""
    n = len(E)
    o = fine.outward_normals(E, side)
    mode = ZONES(E, side) if ZONES is not None else np.full(n, '')
    hold = mode == 'hold'
    first = win > 1.0
    per = {}
    for nm, smp in samplers.items():
        if not hold.any():
            m = _measure_one(nm, smp, E, o, win, first, mode)
        else:
            m = None
            for idx in _runs(~hold):
                pad = (np.arange(-PAD, len(idx) + PAD) + idx[0]) % n if len(idx) + 2 * PAD < n else idx   # wraps
                mm = _measure_one(nm, smp, E[pad], o[pad], win, first, mode[pad])
                if m is None:            # full-length arrays: NaN / False / 0, why 4 = held
                    m = {k: (np.full(n, np.nan) if v.dtype.kind == 'f' else np.zeros(n, v.dtype)) for k, v in mm.items()}
                    m['why'][:] = 4
                keep = np.isin(pad, idx)
                for k, v in mm.items():
                    m[k][pad[keep]] = v[keep]
        per[nm] = m
    return o, per


# Observation layers (source, measurement, weight). 'step_gap': a step from that source only where the LiDAR has no
# points at all (bridge decks: the ground class leaves them out). Steps of any source are used only where no source in
# use has a line within STEP_SUPPRESS stations: a white line, where there is one, is the edge, and the LiDAR step at a
# line that is not a ridge (paint as bright as the verge in the near infrared) lies ~0.16 m inside its centre.
LAYERS = (('lidar', 'line', 1.0), ('dop', 'line', 1.0), ('lidar', 'step', 0.35), ('dop', 'step_gap', 0.2))
LIDAR_ONLY = (('lidar', 'line', 1.0), ('lidar', 'step', 0.35))
STEP_SUPPRESS = 6


def fit_layers(per, E, o, layers=LAYERS, exclude=(), fixed=None):
    """Replacement for fine.fit_layers (same signature and result) with cross-source step suppression."""
    n = len(E)
    used = [(nm, key, wt) for nm, key, wt in layers if nm in per and nm not in exclude]
    have_line = np.zeros(n, bool)
    for nm, key, wt in used:
        if key == 'line':
            have_line |= np.isfinite(per[nm]['line']) & ~per[nm].get('stale', np.zeros(n, bool))
    k = 2 * STEP_SUPPRESS + 1
    near_line = uniform_filter1d(have_line.astype(float), k, mode='wrap') > 0
    lidar_blind = np.zeros(n, bool)
    for nm in per:
        if 'kind' in per[nm]:
            lidar_blind |= per[nm]['why'] == 1
    Y, W, names = [], [], []
    if fixed is not None and fixed.any():
        Y.append(np.where(fixed, 0.0, np.nan)); W.append(np.full(n, 20.0)); names.append('fixed')
    for nm, key, wt in used:
        m = per[nm]
        if key == 'line':
            v = m['line'].copy()
            if 'stale' in m:
                v[m['stale']] = np.nan
        else:
            v = m['step'].copy()
            v[near_line | m['clipped'] | m.get('stale', np.zeros(n, bool))] = np.nan
            if key == 'step_gap':
                v[~lidar_blind] = np.nan
        if fixed is not None:
            v[fixed] = np.nan
        Y.append(v); W.append(np.full(n, wt)); names.append(f'{nm}_{key}')
    if not names:                                   # nothing left to fit (leave-one-out of the only source)
        z = np.full(n, np.nan)
        return dict(E=E + o * z[:, None], z=z, Y=np.zeros((0, n)), W=np.zeros((0, n)), Wk=np.zeros((0, n)),
                    wave=np.full(n, np.nan), layers=names, o=o)
    Y = np.array(Y); W = np.array(W)
    z, Wk, wave = fine.adaptive_fit(Y, W)
    return dict(E=E + o * z[:, None], z=z, Y=Y, W=W, Wk=Wk, wave=wave, layers=names, o=o)


def install(zones=None):
    """Make planform.finish() use these measurements and layer rules (run-time only; fine.py is not edited).
    zones: function (E, side) -> per-station mode ('', 'hold', 'line', 'fall'; see ZONES)."""
    global ZONES
    ZONES = zones
    fine.measure_all = measure_all
    fine.fit_layers = fit_layers
