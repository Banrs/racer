"""Read the painted nose in original side, oblique and plan photographs and native renders."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

Image.MAX_IMAGE_PIXELS = None

# Generous review windows on the common photographic frame. The edge itself
# is measured in the original JPEG. The mesh builder never reads this module.
WINDOWS = {
    'hero': (112, 467, 210, 529),
    'profile': (100, 462, 185, 545),
    'top': (137, 448, 162, 451),
}
THRESHOLDS = (12, 16, 20, 24)


def checksum(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def photo_edges(rgb, left):
    smooth = ndimage.gaussian_filter(rgb.astype(np.float32), sigma=(1.8, 1.8, 0))
    wall = np.median(smooth[:, :64], axis=1)[:, None, :]
    contrast = np.linalg.norm(smooth - wall, axis=2)
    edges = []
    for threshold in THRESHOLDS:
        foreground = ndimage.binary_opening(contrast > threshold, iterations=3)
        components, _ = ndimage.label(foreground)
        counts = np.bincount(components.ravel())
        touching = np.unique(components[:, -1])
        regions = touching[(touching > 0) & (counts[touching] > 200)]
        if not len(regions):
            raise ValueError('The crop does not contain a continuous painted nose edge')
        xs = np.nonzero(np.isin(components, regions))[1]
        edges.append(int(left + xs.min()))
    return edges


def surface_edges(rgb, left):
    bg = np.array([128, 140, 151], dtype=np.int16)
    contrast = np.max(np.abs(rgb.astype(np.int16) - bg), axis=2)
    edges = []
    for threshold in THRESHOLDS:
        foreground = ndimage.binary_opening(contrast > threshold, structure=np.ones((2, 2)))
        xs = np.nonzero(foreground)[1]
        if not len(xs):
            raise ValueError('The crop does not include the modeled lead edge')
        edges.append(int(left + xs.min()))
    return edges


def plan_paint_edges(rgb, left):
    # The carbon blade can extend in front of the painted lip. Its dark edge
    # and the upward luminance step onto the painted skin are distinct here.
    luma = rgb.astype(np.float32) @ np.array([.2126,.7152,.0722])
    profile = np.median(luma,axis=0)
    gradient = np.gradient(ndimage.gaussian_filter1d(profile,1.))
    peak = int(np.argmax(gradient))
    if gradient[peak] < 3 or peak < 5 or peak >= len(profile)-5:
        raise ValueError('Could not identify the painted centreline in the plan photograph')
    edges = []
    for ratio in (.3,.45,.6,.72):
        i = peak
        while i > 0 and gradient[i-1] >= ratio*gradient[peak]:
            i -= 1
        edges.append(int(left+i))
    return edges


def measure(release, references):
    camera_file = Path(__file__).with_name('cameras.json')
    rigs = json.loads(camera_file.read_text())
    manifest = json.loads((release/'inspection/inspection.json').read_text())
    source = checksum(release/'rb17.glb')
    assert source == manifest['sourceSHA256']
    result = {'sourceGLBSHA256': source, 'cameraFileSHA256': checksum(camera_file), 'views': {}}
    for name, window in WINDOWS.items():
        info = rigs['views'][name]
        original = references / ('studio-%03d.jpg' % info['plate'])
        model = release / 'inspection' / (name + '.jpg')
        assert checksum(model) == manifest['views'][name]['sha256']
        width, height = info['originalPixels']
        fw, fh = rigs['frame']
        scale = (width/fw, height/fh) * 2
        box = tuple(round(a * s) for a, s in zip(window, scale))
        with Image.open(original) as im, Image.open(model) as surface:
            assert im.size == surface.size == (width, height)
            read_photo = plan_paint_edges if name == 'top' else photo_edges
            read_surface = plan_paint_edges if name == 'top' else surface_edges
            observed = read_photo(np.asarray(im.crop(box).convert('RGB')), box[0])
            rendered = read_surface(np.asarray(surface.crop(box).convert('RGB')), box[0])
        tip = int(round(float(np.median(rendered))))
        result['views'][name] = {
            'originalPixels': [width, height],
            'originalPhotoSHA256': checksum(original),
            'surfaceSHA256': checksum(model),
            'reviewWindowNativePixels': list(box),
            'nose': {
                'publishedPhotoNativeEdgeReadings': observed,
                'surfaceNativeEdgeReadings': rendered,
                'surfaceTipNativePixels': tip,
                'horizontalDifferenceNativePixels': round(float(np.median(rendered) - np.median(observed))),
            },
        }
    result['method'] = ('Unmarked native photographs and outline-free mesh renders. Four contrast '
                        'thresholds read the visible painted silhouette in side and oblique views. '
                        'The plan check reads the positive luminance step from the carbon edge to '
                        'the centreline paint at four fractions of its local gradient. Geometry and '
                        'registered cameras remain fixed during all three checks.')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('release', type=Path)
    parser.add_argument('references', type=Path)
    args = parser.parse_args()
    data = measure(args.release, args.references)
    (args.release/'native-photo-review.json').write_text(json.dumps(data, indent=2) + '\n')
    print(json.dumps({k: v['nose'] for k, v in data['views'].items()}))
