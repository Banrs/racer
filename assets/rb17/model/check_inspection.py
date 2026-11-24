"""Check a saved source-sized surface against independently rendered camera crops."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import bpy
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import native_inspection
import studio


def check_crop(scene, name, region, plate, directory):
    x, y, width, height = region
    info = studio.CAMERAS['views'][name]
    plate_width, plate_height = info['originalPixels']
    frame_width, frame_height = studio.CAMERAS['frame']
    focal, principal_x, principal_y = info['lens']
    camera = studio.configure_camera(name)
    camera.data.lens = camera.data.sensor_width * focal * plate_width / (frame_width * width)
    camera.data.shift_x = (x + width / 2 - principal_x * plate_width / frame_width) / width
    camera.data.shift_y = (principal_y * plate_height / frame_height - y - height / 2) / width
    scene.render.resolution_x, scene.render.resolution_y = width, height
    scene.render.filepath = str(directory / 'independent-crop.png')
    bpy.ops.render.render(write_still=True)

    with Image.open(scene.render.filepath) as source:
        rgba = source.convert('RGBA')
    background = (128, 140, 151)
    reference = Image.new('RGB', (width, height), background)
    reference.paste(rgba.convert('RGB'), mask=rgba.getchannel('A'))
    with Image.open(plate) as saved:
        assert saved.size == (plate_width, plate_height)
        actual = saved.crop((x, y, x + width, y + height)).convert('RGB')
    ref = np.asarray(reference, dtype=np.int16)
    sample = np.asarray(actual, dtype=np.int16)
    difference = np.abs(ref - sample).max(axis=2)
    occupied = np.asarray(rgba.getchannel('A')) > 127
    occupied_count = int(occupied.sum())
    if occupied_count < 2000:
        raise ValueError(f'{name} crop contains too little geometry')
    report = {
        'regionInSourcePixels': list(region),
        'coveredPixels': occupied_count,
        'medianAbsoluteRGBError': float(np.median(difference[occupied])),
        'p99AbsoluteRGBError': float(np.percentile(difference[occupied], 99)),
        'fractionWithinEightRGBLevels': float(np.mean(difference[occupied] <= 8)),
    }
    # The plate is a quality-97, 4:4:4 JPEG. Subpixel coverage and
    # compression can differ slightly from a fresh lossless RGBA raster.
    if report['medianAbsoluteRGBError'] > 2 or report['fractionWithinEightRGBLevels'] < .96:
        raise ValueError(f'{name} native crop did not reproduce the saved plate: {report}')
    return report


def check(asset, directory):
    manifest = json.loads((directory / 'inspection.json').read_text())
    with asset.open('rb') as stream:
        checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
    assert checksum == manifest['sourceSHA256']
    scene, points = native_inspection.surface_scene(asset)
    results = {}
    with TemporaryDirectory() as temp:
        for name in studio.CAMERAS['reviewViews']:
            info = studio.CAMERAS['views'][name]
            w, h = info['originalPixels']
            cx, cy = info['inspectionCentre']
            width, height = 616, 416
            # For the top plate, straddle an internal horizontal tile boundary.
            if name == 'top':
                cam = studio.configure_camera(name)
                bpy.context.view_layer.update()
                f, px, py = info['lens']
                fw, fh = studio.CAMERAS['frame']
                l, t, r, b = native_inspection.projected_window(cam, points, f*w/fw, px*w/fw, py*h/fh, w, h)
                row = min(range(t + 2048, b, 2048), key=lambda k: abs(k - cy*h))
                cy = row/h
            region = (round(cx*w - width/2), round(cy*h - height/2), width, height)
            results[name] = check_crop(scene, name, region, directory/(name + '.jpg'), Path(temp))
    return {'sourceGLBSHA256': checksum, 'crops': results}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('asset', type=Path)
    parser.add_argument('inspection', type=Path)
    parser.add_argument('report', type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
    result = check(args.asset, args.inspection)
    args.report.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))
