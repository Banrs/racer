"""Surveyed structures over the track -> the circuit module's bridges and gantries: python overhead_export.py <name> <CONST>

Reads tools/survey/anchors/<name>_structures.json
  {about, bridges: [{s (lap station), kind: 'footbridge' | 'gantry' | 'road', name, evidence, style?, clear?, start?}]}
and writes src/world/circuits/<name>_overhead.js exporting <CONST>_OVERHEAD = {bridges, gantries}:
  bridges   the footbridges [{s, name, kind}] (kind: the game's footbridge style 'modern' | 'classic' | 'tyre' from the
            entry's `style`, else null for the venue default)
  gantries  the overhead portals [{s, name, clear}] (clear: the beam's clearance over the road in m, from the LiDAR,
            else null for the default), except the one marked `start` (the start gantry: the module's startGrid.gantry)
  start     the start gantry's station, or null
Road bridges (kind 'road') are listed in a comment only: the game has no road-bridge builder yet.
"""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).parent
# anchors folder; SURVEY_ANCHORS overrides it (dry runs with stand-in anchors only; default off)
ANCHORS = Path(os.environ.get('SURVEY_ANCHORS') or HERE / 'anchors')
CIRCUITS = HERE.parents[1] / 'src' / 'world' / 'circuits'


def main(name, const):
    doc = json.load(open(ANCHORS / f'{name}_structures.json', encoding='utf-8'))
    items = sorted(doc['bridges'], key=lambda b: b['s'])
    r1 = lambda v: None if v is None else round(float(v), 1)
    bridges = [dict(s=r1(b['s']), name=b.get('name', ''), kind=b.get('style')) for b in items if b['kind'] == 'footbridge']
    gantries = [dict(s=r1(b['s']), name=b.get('name', ''), clear=r1(b.get('clear'))) for b in items
                if b['kind'] == 'gantry' and not b.get('start')]
    start = next((r1(b['s']) for b in items if b['kind'] == 'gantry' and b.get('start')), None)
    roads = [b for b in items if b['kind'] == 'road']
    out = {'bridges': bridges, 'gantries': gantries, 'start': start}
    lines = [f'// Structures over the track, from tools/survey/anchors/{name}_structures.json (overhead_export.py):',
             '// lap stations of the surveyed footbridges and overhead portals; evidence in the anchors file.']
    lines += [f"// road bridge (not built): s {r1(b['s'])} {b.get('name', '')}" for b in roads]
    js = '\n'.join(lines) + f'\nconst {const}_OVERHEAD = {json.dumps(out, ensure_ascii=False)};\n\nexport {{ {const}_OVERHEAD }};\n'
    (CIRCUITS / f'{name}_overhead.js').write_bytes(js.encode('utf-8'))
    print(f'{name}: {len(bridges)} footbridges, {len(gantries)} portals, start gantry {start}, {len(roads)} road bridges')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
