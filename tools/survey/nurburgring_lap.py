"""Nürburgring phase 2 step 1: the game lap (SURVEY_DATA/<name>/lap.npz) of a layout from its phase-1 planform, station
0 on the painted timing line.

    python nurburgring_lap.py <nordschleife|nurburgring24h>     -> SURVEY_DATA/<name>/lap.npz
    (also: ns, 24h)

Control lines (read on the 2025 LiDAR reflectance and the registered 2023 DOP, nurburgring_lap.measure_line):
  nurburgring24h  the thin transverse line on the GP pit straight at the front of the start grid (the grid slot marks
                  lie behind it): the frame ORIGIN of nurburgring_sources.py, OSM node raceway=start-finish. The
                  planform's index 0 is this line to within 0.3 m (measured below). A second, chequered band (0.8 m
                  wide) crosses the straight 238 m earlier, in the grid (OSM "Start-Ziel" node): CONTROL_ALT;
                  `--line=chequered` builds lap_chequered.npz from it. DECISION (orchestrator, 2026-12-10): the 24h
                  station 0 is the CHEQUERED control/finish band, as at Spa / Le Mans; the phase-2 driver builds the
                  24h lap.npz with `python nurburgring_phase2.py nurburgring24h --line=chequered`.
  nordschleife    the thin transverse line (0.35 m wide, full width between the white lines, square to the track) on
                  the T13 straight in front of the Tribuene T13 grandstand: 52 m before the planform's index 0 (the
                  OSM start NS_START of nurburgring_sources) and 41 m after the T13 gantry / L 93 bridge (planform ~20694).
                  The previous game layout's own station 0 (old_fit, circuit_export) lands 3.2 m before it, and the
                  timing line read off the 2025 Porsche onboard lap (HANDOFF) falls at planform ~20746 +-30. The game's
                  grid (old 152.3, gantry 156) has no painted line of its own there (checked on both sources).
The line is measured at every run (profile across the line over the whole track width, half-maximum mid-line of the
~0.35 m paint; LiDAR and DOP averaged), the fractional planform index is s0_index, and the lap is built from it
(lap.build). The check re-measures the line on the finished lap: it must sit at lap station 0.
"""
import sys

import numpy as np

import lap
import nurburgring_ground as NG
from common import tangents_closed
from nurburgring_sources import frame

# layout -> (guess planform index, half window m, band of across offsets (m, left +) used for the profile,
#            line shape)
CONTROL = {
    'nordschleife': dict(guess=20735.0, win=3.5, band=(-6.0, 6.0)),
    'nurburgring24h': dict(guess=0.0, win=2.0, band=(-3.5, 2.0)),   # grid-slot marks lie outside this band
}
CONTROL_ALT = {'nurburgring24h': dict(guess=25121.5, win=3.0, band=(-6.0, 6.0))}   # the chequered band (24h station 0)
OFFICIAL_M = {'nordschleife': 20832.0, 'nurburgring24h': 25378.0}
MPP = 0.05


def _halfmax_mid(a, prof):
    base = np.median(prof)
    k = int(np.argmax(prof - base))
    h = base + (prof[k] - base) / 2
    l = k
    while l > 0 and prof[l] > h:
        l -= 1
    r = k
    while r < len(prof) - 1 and prof[r] > h:
        r += 1
    xl = a[l] + (h - prof[l]) / (prof[l + 1] - prof[l]) * (a[l + 1] - a[l])
    xr = a[r - 1] + (prof[r - 1] - h) / (prof[r - 1] - prof[r]) * (a[r] - a[r - 1])
    return 0.5 * (xl + xr), xr - xl, base, float(prof[k])


def measure_line(c, i, win, band, fr=None, srcs=None):
    """Position of the transverse line near index i of the closed centreline c: signed distance along the centreline's
    tangent at i (m), per source ('lidar' linear reflectance, 'dop' registered luminance), with the paint's FWHM."""
    fr = fr or frame()
    t, nv = tangents_closed(c)
    i = int(round(i)) % len(c)
    along = np.arange(-win - 3, win + 3, MPP)
    across = np.arange(band[0], band[1], MPP)
    A, B = np.meshgrid(along, across)
    X = c[i, 0] + t[i, 0] * A + nv[i, 0] * B
    Y = c[i, 1] + t[i, 1] * A + nv[i, 1] * B
    if srcs is None:
        from nurburgring_raster import DopMosaic
        from nurburgring_register import dop_shift
        R = NG.Reflectance(fr)
        D = DopMosaic(fr, shift=dop_shift())
        srcs = dict(lidar=R.value, dop=lambda x, y: D.sample(x, y).mean(-1))
    out = {}
    w = np.abs(along) <= win
    for name, f in srcs.items():
        img = f(X, Y)
        prof = np.nanmean(img[:, w], 0)
        mid, fw, base, peak = _halfmax_mid(along[w], prof)
        out[name] = (float(mid), float(fw))
    return i, out


def control_index(c, guess, win, band, fr=None):
    """Fractional index of the control line, and the per-source readings."""
    i, rd = measure_line(c, guess, win, band, fr)
    return float(i) + float(np.mean([v[0] for v in rd.values()])), rd


def run(name, alt=False, fn=None):
    """alt: the CONTROL_ALT line (24h: the chequered band). fn: output file name (default lap.npz, lap_chequered.npz with
    alt; nurburgring_phase2.py --line=chequered writes the chequered lap as lap.npz)."""
    fr = frame()
    P = NG.planform(name)
    cfg = (CONTROL_ALT if alt else CONTROL)[name]
    n = len(P['centre'])
    s0, rd = control_index(P['centre'], cfg['guess'], cfg['win'], cfg['band'], fr)
    s0 %= n
    print(f'{name}: control line measured at planform index {s0:.3f} (guess {cfg["guess"]}); along-offsets from the '
          f'guess point: ' + ', '.join(f'{k} {v[0]:+.3f} m (FWHM {v[1]:.2f})' for k, v in rd.items()))
    out = lap.build(P, s0)
    C0 = out['C0']
    c = out['centre']
    # the line must now sit at lap station 0: re-measure along the lap's own tangent
    i, rd2 = measure_line(c, 0.0, cfg['win'], cfg['band'], fr)
    print('  check on the lap: line at ' + ', '.join(f'{k} {v[0]:+.3f} m' for k, v in rd2.items()) + ' from lap station 0')
    d0 = np.hypot(*(C0 - np.zeros(2)))
    print(f'  C0 (local frame, origin = GP start line) = ({C0[0]:+.3f}, {C0[1]:+.3f}) m; {d0:.3f} m from the origin')
    print(f'  lap length {out["L"]:.2f} m (official {OFFICIAL_M[name]:.0f}), n {len(c)}, ds {out["ds"]:.6f} m')
    w = out['wl'] + out['wr']
    print(f'  width at station 0: {out["wl"][0]:.2f} + {out["wr"][0]:.2f} m; lap width median {np.median(w):.2f}, '
          f'range {w.min():.2f}-{w.max():.2f} m')
    assert np.isfinite(c).all() and np.isfinite(out['wl']).all() and np.isfinite(out['wr']).all()
    d = NG.out_dir(name)
    fn = fn or ('lap_chequered.npz' if alt else 'lap.npz')
    np.savez(d / fn, centre=c, wl=out['wl'], wr=out['wr'], C0=C0, s0_index=out['s0_index'], L=out['L'],
             ds=out['ds'])
    print('  written', d / fn)
    return out


if __name__ == '__main__':
    names = [NG.layout_name(a) for a in sys.argv[1:] if not a.startswith('--')]
    if not names:
        raise SystemExit(__doc__)
    for nm in names:
        run(nm, alt='--line=chequered' in sys.argv)
