"""Gather public source data. No game assets are used to select or align the routes."""
from pathlib import Path
import argparse
import json
import os
import time
import numpy as np
import pyproj
import requests

CACHE = Path(os.environ.get('ALPENGLOW_SURVEY', Path(__file__).resolve().parents[2] / 'research_notes/layout'))
ACQUIRE = CACHE / 'acquire'
IMAGERY = CACHE / 'imagery'
SURVEY = CACHE / 'survey'
RAW = CACHE / 'raw'
OSM = 'https://api.openstreetmap.org/api/0.6'
RELATIONS = {'spa': 284560, 'sarthe': 2126739, 'nordschleife': 38566}
EPSG = {'spa': 3812, 'sarthe': 2154, 'nordschleife': 25832, 'nurburgring24h': 25832}
# The 24h layout has no single route relation. These are OSM way IDs, in race order.
# At T1 take the 24h Variante. Retain the full southern loop and take the final chicane.
GP = [1149161210, 1149161208, 31010602, 1149161208, 1443047846, 1443047847, 1079809244,
      820679447, 820679448, 820679446, 1113009623, 820679445, 820330155, 820330154,
      1113009624, 820330153, 820330152, 1079809245, 1443047845, 1443047844, 27852990,
      820679450, 1149161210, 26543901, 27852583]
WALLONIE = 'https://geoservices.wallonie.be/arcgis'
RLP = 'https://geobasis-rlp.de/data'
IGN = 'https://data.geopf.fr'


def download(path, url, params=None, *, fmt=None, delay=0, retry=2):
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + '.part')
    print(path.name, flush=True)
    for attempt in range(retry+1):
        try:
            time.sleep(delay + 4 * attempt)
            with requests.get(url, params=params, headers={'User-Agent': 'Alpenglow-track-survey/1.0'},
                              stream=True, timeout=(16, 100)) as r:
                r.raise_for_status()
                with part.open('wb') as stream:
                    for chunk in r.iter_content(1024 * 256):
                        stream.write(chunk)
            with part.open('rb') as f:
                header = f.read(240)
            if fmt and not header.startswith(fmt):
                raise ValueError(f'{path.name}: unexpected response {header!r}')
            part.replace(path)
            return
        except (ValueError, requests.RequestException) as err:
            if attempt == retry:
                raise
            print('retry', path.name, err, flush=True)


def osm():
    for name, relation in RELATIONS.items():
        download(ACQUIRE / f'{name}.json', f'{OSM}/relation/{relation}/full.json', fmt=b'{', delay=1)
    ways = ACQUIRE / 'gp-ways.json'
    download(ways, f'{OSM}/ways.json', {'ways': ','.join(map(str, sorted(set(GP))))}, fmt=b'{', delay=1)
    nodes = sorted({j for w in json.loads(ways.read_bytes())['elements'] for j in w['nodes']})
    for i in range(0, len(nodes), 300):
        download(ACQUIRE / f'gp-nodes-{i}.json', f'{OSM}/nodes.json',
                 {'nodes': ','.join(map(str, nodes[i:i+300]))}, fmt=b'{', delay=1)


def osm_features(name):
    files = [ACQUIRE / f'{name}.json'] if name != 'nurburgring24h' else [
        ACQUIRE / 'nordschleife.json', ACQUIRE / 'gp-ways.json', *sorted(ACQUIRE.glob('gp-nodes-*.json'))]
    elements = [e for f in files for e in json.loads(f.read_bytes())['elements']]
    nodes = {e['id']: (e['lon'], e['lat']) for e in elements if e['type'] == 'node'}
    ways = {e['id']: e['nodes'] for e in elements if e['type'] == 'way'}
    rel = next(e for e in elements if e['type'] == 'relation' and
               e['id'] == RELATIONS.get(name, RELATIONS['nordschleife']))
    ids = [m['ref'] for m in rel['members'] if m['type'] == 'way']
    return nodes, ways, ids


def projected(name, coords):
    tf = pyproj.Transformer.from_crs(4258, EPSG[name], always_xy=True)
    return np.column_stack(tf.transform(*np.array(coords).T))


def photo(source, x, y):
    if source == 'dop':
        filename = f'dop20rgb_32_{x//1000}_{y//1000}_2_rp_2023.jp2'
        download(IMAGERY / source / filename, f'{RLP}/dop20rgb/current/jp2/{filename}', fmt=b'\0\0\0\x0c')
        return
    belgium = source.startswith('spw')
    if belgium:
        layer = {'spw26': 'ORTHO_2026_PRINTEMPS', 'spw24': 'ORTHO_2024',
                 'spwir': 'ORTHO_2026_PRINTEMPS_IR'}[source]
        url = f'{WALLONIE}/services/IMAGERIE/{layer}/MapServer/WMSServer'
        crs, layer, pixels = 3812, '0', 2000
    else:
        url = f'{IGN}/wms-r/wms'
        layer = {'ign25': 'HR.ORTHOIMAGERY.ORTHOPHOTOS', 'ign22': 'ORTHOIMAGERY.ORTHOPHOTOS2022',
                 'ignir': 'ORTHOIMAGERY.ORTHOPHOTOS.IRC'}[source]
        crs, pixels = 2154, 2500
    q = dict(SERVICE='WMS', VERSION='1.3.0', REQUEST='GetMap', LAYERS=layer, STYLES='', CRS=f'EPSG:{crs}',
             BBOX=f'{x},{y},{x+500},{y+500}', WIDTH=pixels, HEIGHT=pixels, FORMAT='image/png')
    download(IMAGERY / source / f'{x}_{y}.png', url, q, fmt=b'\x89PNG', delay=1)


def covering_tiles(points, width, pad):
    tiles = set()
    for ix in (-pad, 0, pad):
        for iy in (-pad, 0, pad):
            tiles.update(map(tuple, (((points + [ix, iy]) // width) * width).astype(int).tolist()))
    return sorted(tiles)


def orthos(source):
    name = ('nurburgring24h' if source == 'dop' else 'spa' if source.startswith('spw') else 'sarthe')
    nodes, ways, ids = osm_features(name)
    if name == 'nurburgring24h':
        ids += GP
    coords = projected(name, [nodes[j] for w in ids for j in ways[w]])
    tiles = covering_tiles(coords, 2000 if source == 'dop' else 500, 140)
    print(source, len(tiles))
    for x, y in tiles:
        photo(source, x, y)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets', nargs='+')
    for dataset in parser.parse_args().datasets:
        if dataset == 'osm':
            osm()
        else:
            orthos(dataset)
