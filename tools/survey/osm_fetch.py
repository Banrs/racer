"""Fetch OSM ways (with their nodes) from the OSM API into SURVEY_DATA/osm/<name>.json in Overpass JSON form
(common.osm_elements reads it). For when Overpass is unreachable.

    python osm_fetch.py spa            (the ways of spa_sources.OSM_LAP)
"""
import json
import sys
import time
import urllib.request

from common import DATA

API = 'https://www.openstreetmap.org/api/0.6/way/{}/full.json'
UA = {'User-Agent': 'circuit-survey/1.0'}


def fetch(ids):
    elements, seen = [], set()
    for w in ids:
        for attempt in range(4):
            try:
                with urllib.request.urlopen(urllib.request.Request(API.format(w), headers=UA), timeout=60) as r:
                    d = json.load(r)
                break
            except Exception:
                time.sleep(2 * (attempt + 1))
        else:
            raise RuntimeError(f'way {w}: no answer')
        for e in d['elements']:
            if (e['type'], e['id']) not in seen:
                seen.add((e['type'], e['id'])); elements.append(e)
    return {'elements': elements}


if __name__ == '__main__':
    name = sys.argv[1] if len(sys.argv) > 1 else 'spa'
    if name == 'spa':
        from spa_sources import OSM_LAP as ids
    else:
        raise SystemExit('unknown circuit')
    (DATA / 'osm').mkdir(parents=True, exist_ok=True)
    json.dump(fetch(ids), open(DATA / 'osm' / f'{name}.json', 'w', encoding='utf-8'))
    print('wrote', DATA / 'osm' / f'{name}.json')
