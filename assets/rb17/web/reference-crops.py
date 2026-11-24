"""Extract photographic comparison windows without resampling or changing their colour profile."""
import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, PngImagePlugin


def checksum(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def extract(cameras, regions, references, destination):
    Image.MAX_IMAGE_PIXELS = None
    destination.mkdir(parents=True, exist_ok=True)
    views = json.loads(cameras.read_text())['views']
    windows = json.loads(regions.read_text())['regions']
    results = {}
    for key, (left, top, width, height) in windows.items():
        view = views[key]
        number = view['plate']
        original = references / f'studio-{number:03}.jpg'
        output = destination / f'{key}.png'
        with Image.open(original) as source:
            assert list(source.size) == view['originalPixels']
            assert source.getexif().get(274, 1) == 1
            assert 0 <= left <= source.width-width and 0 <= top <= source.height-height
            crop = source.crop((left, top, left+width, top+height)).convert('RGB')
            info = PngImagePlugin.PngInfo()
            info.add_text('Source', f'Top Gear, 2026 RB17 final design, photograph {number}')
            info.add_text('Original pixels', f'{source.width} x {source.height}')
            info.add_text('Original pixel window', f'{left}, {top}, {width}, {height}')
            profile = source.info.get('icc_profile')
            crop.save(output, pnginfo=info, icc_profile=profile, compress_level=6)
        with Image.open(output) as decoded:
            assert crop.tobytes() == decoded.convert('RGB').tobytes()
            assert decoded.info.get('icc_profile') == profile
        results[key] = {'original': checksum(original), 'photographNumber': number,
                        'originalPixels': view['originalPixels'], 'region': windows[key],
                        'png': checksum(output)}
    (destination / 'sources.json').write_text(json.dumps(results, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cameras', 'regions', 'references', 'destination'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    extract(args.cameras, args.regions, args.references, args.destination)
