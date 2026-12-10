"""Nürburgring phase 2 steps 1-3 for one layout, end to end (re-runnable after a planform revision):
lap.npz -> surface.npz -> strips_lap.npz in SURVEY_DATA/<name>/ (about 12 min for the Nordschleife, 15 for the 24h).

    export SURVEY_DATA=/home/user/survey-data SURVEY_ARCHIVE=/home/user/survey-archive
    python nurburgring_phase2.py <nordschleife|nurburgring24h> [more layouts] [--line=chequered]
    --line=chequered: lap.npz from the layout's CONTROL_ALT line (nurburgring_lap.py). Decision 2026-12-10: the 24h is
    built with it (station 0 = the chequered control/finish band, 238.2 m before the thin grid line), the
    Nordschleife without it (station 0 = the thin line on the T13 straight):
        python nurburgring_phase2.py nordschleife
        python nurburgring_phase2.py nurburgring24h --line=chequered
    python nurburgring_shared.py            # afterwards, with both layouts built: 24h = Nordschleife on the shared part
"""
import sys

import nurburgring_ground as NG
import nurburgring_lap, nurburgring_surface, nurburgring_strips

if __name__ == '__main__':
    names = [NG.layout_name(a) for a in sys.argv[1:] if not a.startswith('--')]
    alt = '--line=chequered' in sys.argv
    if not names:
        raise SystemExit(__doc__)
    for nm in names:
        nurburgring_lap.run(nm, alt=alt and nm in nurburgring_lap.CONTROL_ALT, fn='lap.npz')
        nurburgring_surface.run(nm)
        nurburgring_strips.run(nm)
