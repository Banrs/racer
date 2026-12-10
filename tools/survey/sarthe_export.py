"""Circuit de la Sarthe (Le Mans 24h layout): write the game assets from the survey (circuit_export.py does the work;
formats in export_survey.py).

Inputs (SURVEY_DATA/sarthe): lap.npz (sarthe_lap.py), surface.npz (sarthe_surface.py), strips_lap.npz
(sarthe_strips.py), oldlayouts/sarthe.json (the previous game layout: its segment ids stay valid as position
references, see circuit_export.segs_from_old), and tools/survey/anchors/sarthe_barriers.json (planform stations),
sarthe_kerbs.json (kerb_build.py) and sarthe_runoff_inventory.json (required: there is no photo classifier for
Le Mans, every run-off zone is read by hand).

Outputs: src/assets/sarthe_centerline.bin, sarthe_profile.bin, sarthe_sections.bin;
src/world/circuits/sarthe_survey.js (SARTHE_SURVEY_GEOMETRY, _TURNS, _BAND_STEP, _SECTIONS, _ZONES, _KERBS).
Run: python sarthe_export.py
"""
import circuit_export as CE
from common import DATA

DATUM = 40.0          # world y = surveyed height - 40 m (the circuit module's datum)
BAND_STEP = 0.25

SARTHE = dict(
    name='sarthe', const='SARTHE_SURVEY', layout_js='sarthe_survey.js', datum=DATUM, band_step=BAND_STEP,
    surface_key='F', terrain_key='t', classifier=False,
    corners=lambda lapd: CE.segs_from_old(lapd, DATA / 'oldlayouts' / 'sarthe.json'),
    header=['Surveyed Circuit de la Sarthe (tools/survey/sarthe_export.py). Edges: IGN BD ORTHO 2025, checked on 2022',
            'and 2019; road surface from IGN LiDAR HD (Jan 2024). On the public roads the race edge is the painted rive',
            'line. Station 0 is the finish line. Segment ids are those of the previous game layout, mapped onto the lap.'])


def main():
    CE.export(SARTHE)


if __name__ == '__main__':
    main()
