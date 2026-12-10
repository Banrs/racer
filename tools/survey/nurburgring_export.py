"""Nürburgring (Nordschleife and the 24h layout): write the game assets from the survey (circuit_export.py does the
work; formats in export_survey.py).

    python nurburgring_export.py [nordschleife] [nurburgring24h]      (default: both)

Inputs per layout (SURVEY_DATA/<name>): lap.npz, surface.npz, strips_lap.npz (keys F / t), oldlayouts/<name>.json
(the previous game layout: its segment ids stay valid as position references, see circuit_export.segs_from_old), and
tools/survey/anchors/<name>_barriers.json (planform stations), <name>_kerbs.json, <name>_runoff_inventory.json
(required: no photo classifier) and optionally <name>_pitlane.json.

Outputs: src/assets/<name>_centerline.bin, <name>_profile.bin, <name>_sections.bin;
src/world/circuits/<name>_survey.js (NORDSCHLEIFE_* / N24_*: GEOMETRY, TURNS, BAND_STEP, SECTIONS, ZONES, KERBS).
"""
import sys

import circuit_export as CE
from common import DATA

DATUM = 280.0         # world y = surveyed height - 280 m (the circuit module's datum)
BAND_STEP = 0.25
HEADER = ['Surveyed Nürburgring (tools/survey/nurburgring_export.py). Edges: GeoBasis-DE / LVermGeoRP LiDAR (March 2025)',
          'paint lines, cross-checked on the DOP20 orthophoto (2023); road surface from the same LiDAR. Station 0: T13',
          '(Nordschleife), the chequered control/finish band on the GP straight (24h). Segment ids are those of the previous',
          'game layout, mapped onto the lap.']


def cfg(name, const):
    return dict(name=name, const=const, layout_js=f'{name}_survey.js', datum=DATUM, band_step=BAND_STEP,
                surface_key='F', terrain_key='t', classifier=False,
                corners=lambda lapd: CE.segs_from_old(lapd, DATA / 'oldlayouts' / f'{name}.json'), header=HEADER)


LAYOUTS = {'nordschleife': cfg('nordschleife', 'NORDSCHLEIFE'), 'nurburgring24h': cfg('nurburgring24h', 'N24')}


def main(names):
    for n in names or list(LAYOUTS):
        CE.export(LAYOUTS[n])


if __name__ == '__main__':
    main(sys.argv[1:])
