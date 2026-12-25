#!/usr/bin/env python3
"""Packs the scanned ground materials into src/assets/materials.bin (read by src/render/textures.js).

  python3 -I tools/materials.py <cache dir>      needs numpy and Pillow with AVIF; downloads what the cache lacks

Every layer is a CC0 scan from Poly Haven (polyhaven.com) or ambientCG (ambientcg.com), taken to 1024 x 1024 and graded
for the game:
  - most of the variation broader than a fifth of the tile is removed: it is what shows a repeat, and the shaders add
    their own over metres and hundreds of metres;
  - the mean colour is the reflectance the lighting works with (MATERIALS below: mean), hue and contrast around it are
    the scan's, by the shares given (hue, contrast);
  - height is spread about the mean and deviation the shaders' height blends and water levels expect; roughness keeps
    the scan's variation about a set mean.
Layout: u32 count, then per layer three u32 byte lengths, then the AVIF files: colour (sRGB); normal x, normal y,
roughness (y down the image, as the shaders' height gradients have it); height, ambient occlusion.
"""
import io, json, os, struct, sys, urllib.request, zipfile
import numpy as np
from PIL import Image

S = 1024
# layer (order of MAT in textures.js), scan, mean linear albedo, hue share, contrast, height mean and deviation, roughness
# mean, relief (scale of the scan's slopes)
MATERIALS = [
    ('asphalt', 'ambientcg:Asphalt015', (0.080, 0.078, 0.075), 0.6, 0.9, 0.62, 0.20, 0.74, 1.0),
    ('concrete', 'polyhaven:brushed_concrete', (0.369, 0.362, 0.342), 0.7, 0.45, 0.59, 0.10, 0.84, 1.0),
    ('rock', 'polyhaven:rock_face_03', (0.240, 0.223, 0.200), 0.35, 1.0, 0.60, 0.17, 0.86, 1.0),
    ('grass', 'ambientcg:Grass004', (0.066, 0.091, 0.048), 0.35, 0.7, 0.49, 0.12, 0.86, 0.8),
    ('gravel', 'polyhaven:gravel_floor_02', (0.373, 0.353, 0.315), 1.0, 1.0, 0.47, 0.20, 0.90, 1.0),
    ('bark', 'polyhaven:bark_brown_02', (0.107, 0.083, 0.066), 0.35, 1.0, 0.60, 0.22, 0.90, 1.0),
    ('forest floor', 'polyhaven:forest_leaves_03', (0.105, 0.070, 0.038), 0.7, 1.0, 0.52, 0.18, 0.88, 1.0),
    ('snow', 'polyhaven:snow_02', (0.842, 0.874, 0.910), 0.3, 0.06, 0.48, 0.07, 0.62, 0.5),
    ('dirt', 'polyhaven:brown_mud_dry', (0.150, 0.124, 0.093), 0.6, 0.9, 0.36, 0.16, 0.90, 1.0),
    ('galvanised steel', 'ambientcg:Metal038', (0.454, 0.467, 0.481), 0.3, 0.6, 0.52, 0.02, 0.60, 0.5),
    ('wood', 'polyhaven:wood_planks_grey', (0.209, 0.129, 0.069), 0.3, 1.0, 0.63, 0.12, 0.78, 1.0),
]
AGENT = {'User-Agent': 'Mozilla/5.0 (materials.py)'}
get = lambda url: urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=120).read()


def files(cache, scan):
    """The scan's maps at 2K, downloaded once: colour, normal (y up), roughness, displacement, occlusion (or None)."""
    site, name = scan.split(':')
    folder = os.path.join(cache, name)
    os.makedirs(folder, exist_ok=True)
    path = lambda kind: os.path.join(folder, kind)
    if not os.listdir(folder):
        if site == 'polyhaven':
            maps = json.loads(get(f'https://api.polyhaven.com/files/{name}'))
            for kind, (key, ext) in dict(colour=('Diffuse', 'jpg'), normal=('nor_gl', 'jpg'), rough=('Rough', 'jpg'), height=('Displacement', 'png'), ao=('AO', 'jpg')).items():
                open(path(kind), 'wb').write(get(maps[key]['2k'][ext]['url']))
        else:
            pack = zipfile.ZipFile(io.BytesIO(get(f'https://ambientcg.com/get?file={name}_2K-JPG.zip')))
            for kind, key in dict(colour='Color', normal='NormalGL', rough='Roughness', height='Displacement', ao='AmbientOcclusion').items():
                file = f'{name}_2K-JPG_{key}.jpg'
                if file in pack.namelist():
                    open(path(kind), 'wb').write(pack.read(file))
    return [path(k) if os.path.exists(path(k)) else None for k in ('colour', 'normal', 'rough', 'height', 'ao')]


def image(path, bands):
    """Half size by box filter, in 0..1; colour stays as stored."""
    a = np.asarray(Image.open(path).convert('RGB') if bands == 3 else Image.open(path)).astype(np.float32)
    if bands == 1 and a.ndim == 3: a = a[..., 0]
    a = a.reshape(2 * S, 2 * S, bands) / (65535 if a.max() > 255 else 255)
    if bands == 3 and path.endswith('colour'): a = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
    return a.reshape(S, 2, S, 2, bands).mean((1, 3))


def level(a, keep=0.25, width=S / 5):
    """Takes all but `keep` of the variation broader than `width` texels out, wrapping round the tile's edges."""
    f = np.fft.fftfreq(S)[:, None], np.fft.rfftfreq(S)[None]
    low = np.exp(-2 * (np.pi * width / 2.355) ** 2 * (f[0] ** 2 + f[1] ** 2)) * (1 - keep)
    low[0, 0] = 0
    return np.stack([a[..., c] - np.fft.irfft2(np.fft.rfft2(a[..., c]) * low, (S, S)) for c in range(a.shape[-1])], -1)


def avif(a, quality, subsampling):
    out = io.BytesIO()
    Image.fromarray(np.clip(a * 255 + 0.5, 0, 255).astype(np.uint8), 'RGB').save(out, 'AVIF', quality=quality, subsampling=subsampling, speed=6)
    return out.getvalue()


def pack(cache, layer):
    name, scan, mean, hue, contrast, h_mean, h_dev, r_mean, relief = layer
    colour, normal, rough, height, ao = files(cache, scan)
    c = level(np.log(np.maximum(image(colour, 3), 1e-3)))             # (ratios: a tone and its shade part by a factor)
    c -= c.mean((0, 1))
    grey = c.mean(-1, keepdims=True)
    c = np.exp((grey + (c - grey) * hue) * contrast)
    c = np.clip(c / c.mean((0, 1)) * np.array(mean), 0, 1)
    h = level(image(height, 1))[..., 0]
    h = np.clip(h_mean + (h - h.mean()) / h.std() * h_dev, 0, 1)
    n = image(normal, 3) * 2 - 1
    n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-4) * np.array([relief, -relief, 1])
    n[..., :2] -= n[..., :2].mean((0, 1))                             # (a scan lying at a slant)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    r = level(image(rough, 1))[..., 0]
    r = np.clip(r - r.mean() + r_mean, 0.05, 1)
    a = image(ao, 1)[..., 0] if ao else np.ones((S, S), np.float32)
    a = np.clip(a / np.percentile(a, 80), 0, 1)                       # (open ground is not in shade)
    srgb = np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)
    parts = [avif(srgb, 62, '4:2:0'), avif(np.stack([n[..., 0] * 0.5 + 0.5, n[..., 1] * 0.5 + 0.5, r], -1), 58, '4:4:4'),
             avif(np.stack([h, a, h], -1), 55, '4:4:4')]
    print(f'{name:17s} {scan:32s} {" + ".join(str(len(p) // 1024) for p in parts)} KB, slope {np.hypot(n[..., 0], n[..., 1]).mean():.2f}')
    return parts


if __name__ == '__main__':
    if len(sys.argv) < 2: sys.exit(__doc__)
    layers = [pack(sys.argv[1], m) for m in MATERIALS]
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../src/assets/materials.bin')
    with open(out, 'wb') as f:
        f.write(struct.pack('<I', len(layers)) + b''.join(struct.pack('<3I', *map(len, p)) for p in layers) + b''.join(b for p in layers for b in p))
    print(f'{os.path.getsize(out) / 1e6:.2f} MB')
