"""Assemble a complete Cycles film before denoising and colour development."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import OpenEXR
import film_record


def assemble(asset, tiles, view, output):
    with asset.open('rb') as source:
        digest = hashlib.file_digest(source, 'sha256').hexdigest()
    rigs = json.loads(Path(__file__).with_name('cameras.json').read_text())
    matches = []
    supplied = tiles/'render.json'
    manifests = [supplied] if supplied.is_file() else (tiles/view).glob('*/render.json')
    for path in manifests:
        info = json.loads(path.read_text())
        if info['source'] == digest and info['camera'] == rigs['views'][view]:
            matches.append((path.parent, info))
    if len(matches) != 1:
        raise ValueError(f'Expected one set of tiles for the released {view} camera, found {len(matches)}')
    directory, info = matches[0]
    w, h = info['resolution']
    cols, rows = info['grid']
    if info['samples'] != 36 or (w, h) != (3840, 2160) or w % cols or h % rows:
        raise ValueError('Unexpected studio render settings')
    width, height = w // cols, h // rows
    channels = {}
    names = [
        'ViewLayer.' + group + '.' + component
        for group, components in (('Combined', 'RGBA'), ('Denoising Albedo', 'RGB'), ('Denoising Normal', 'XYZ'))
        for component in components
    ]
    for row in range(rows):
        for column in range(cols):
            file = directory / f'{row}-{column}.exr'
            with OpenEXR.File(str(file), separate_channels=True) as source:
                for name in names:
                    pixels = source.channels()[name].pixels
                    if pixels.shape != (height, width) or not np.isfinite(pixels).all():
                        raise ValueError(f'Invalid {name} channel in {file}')
                    if name not in channels:
                        channels[name] = np.empty((h, w), dtype=pixels.dtype)
                    channels[name][row*height:(row+1)*height, column*width:(column+1)*width] = pixels
    header = {
        'compression': OpenEXR.ZIP_COMPRESSION,
        'rb17SourceSHA256': digest,
        'rb17RegisteredCamera': json.dumps(rigs['views'][view], sort_keys=True),
    }
    output.parent.mkdir(exist_ok=True, parents=True)
    pending = output.with_suffix('.partial.exr')
    with OpenEXR.File(header, channels) as complete:
        complete.write(str(pending))
    with OpenEXR.File(str(pending), header_only=True) as check:
        a, b = check.header()['dataWindow']
        assert list(b-a+1) == [w, h]
    pending.replace(output)
    film_record.record_film(output,digest,rigs['views'][view],w,h,info['samples'],info.get('lightingAndSampling'))
    print(f'Assembled {view} at {w} × {h} with {len(channels)} full-resolution channels.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('asset', type=Path)
    parser.add_argument('tiles', type=Path)
    parser.add_argument('view')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    assemble(args.asset, args.tiles, args.view, args.output)
