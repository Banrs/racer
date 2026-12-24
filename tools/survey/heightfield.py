"""Terrain heightfield and forest mask assets for a surveyed circuit.

Decoded by src/world/track/surveyedroad.js (surveyHeights, land) and src/world/terrain/terraingen.js (surveyCode):
  <name>_heights.bin  the grid, row 0 at the SOUTH edge, x0/y0 its south-west node in the game map frame (metres
                      east/north of the control line: the local frame minus lap.npz C0), `spacing` m between nodes.
                      float32 heights (encoding 'float32'), or uint16 steps of zStep above zMin ('uint16') stored as
                      the zigzag residual (mod 2^16) of the plane predictor west + south - south-west (west alone in
                      row 0, south alone in column 0); either way little-endian with the byte planes shuffled (all
                      first bytes, then all second bytes, ...), deflate-raw.
                      Heights are absolute (the circuit's datum is subtracted in the game).
  <name>_forest.bin   optional: one bit per node, same order, least significant bit first, deflate-raw.
  src/world/circuits/<name>_terrain.js  exports <CONST>_HEIGHTS = {x0, y0, spacing, nx, ny, offset, encoding,
                      [zMin, zStep], asset, [forestAsset]}, for env.heightfield.

Library: grid(sample, bbox, spacing) samples a terrain function on the node grid; write(...) packs and writes.
Each circuit's driver supplies the terrain sampler (its LiDAR ground model / DGM) and the canopy mask.
"""
import json
import zlib
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
ASSETS = REPO / 'src' / 'assets'
CIRCUITS = REPO / 'src' / 'world' / 'circuits'


def _deflate(b):
    co = zlib.compressobj(9, zlib.DEFLATED, -15)
    return co.compress(b) + co.flush()


def pack_heights(H, encoding='float32', z_step=0.02):
    """(ny, nx) heights, row 0 south -> (bytes, extra metadata)."""
    H = np.asarray(H, np.float64)
    if not np.isfinite(H).all():
        raise ValueError('heightfield has holes: fill them before packing')
    if encoding == 'uint16':
        z_min = float(np.floor(H.min() / z_step) * z_step)
        q = np.round((H - z_min) / z_step)
        if q.max() > 65535:
            raise ValueError('relief %.1f m too large for uint16 at %.3f m steps' % (H.max() - z_min, z_step))
        return pack_steps(q), {'zMin': round(z_min, 4), 'zStep': z_step}
    if encoding != 'float32':
        raise ValueError(encoding)
    planes = np.ascontiguousarray(H, '<f4').view(np.uint8).reshape(-1, 4).T.ravel()
    return _deflate(planes.tobytes()), {}


def pack_steps(q):
    """(ny, nx) uint16 steps -> zigzag plane-predictor residuals (mod 2^16), byte planes, deflated."""
    q = np.asarray(q).astype(np.int64)
    d = q.copy()
    d[:, 1:] -= q[:, :-1]
    d[1:] -= q[:-1]
    d[1:, 1:] += q[:-1, :-1]
    d = (d + 32768) % 65536 - 32768
    z = np.ascontiguousarray((d << 1) ^ (d >> 63), '<u2')
    return _deflate(z.view(np.uint8).reshape(-1, 2).T.ravel().tobytes())


def unpack_heights(b, nx, ny, encoding='float32', z_min=0.0, z_step=1.0):
    raw = np.frombuffer(zlib.decompress(b, -15), np.uint8)
    k = 4 if encoding == 'float32' else 2
    a = raw.reshape(k, -1).T.copy().view('<f4' if k == 4 else '<u2').ravel().reshape(ny, nx)
    if k == 4:
        return a.astype(np.float32)
    a = (a.astype(np.int64) >> 1) ^ -(a.astype(np.int64) & 1)
    a = np.cumsum(np.cumsum(a, axis=0), axis=1) % 65536
    return (z_min + a * z_step).astype(np.float32)


def pack_forest(mask):
    bits = np.packbits(np.asarray(mask, bool).ravel(), bitorder='little')
    return _deflate(bits.tobytes())


def grid(sample, bbox, spacing):
    """Node grid over bbox = (xmin, ymin, xmax, ymax) in the map frame, snapped outward to `spacing`. sample(x, y) takes
    arrays of map-frame coordinates and returns heights (NaN where it has none). Returns (H, x0, y0)."""
    x0 = np.floor(bbox[0] / spacing) * spacing; y0 = np.floor(bbox[1] / spacing) * spacing
    nx = int(np.ceil((bbox[2] - x0) / spacing)) + 1; ny = int(np.ceil((bbox[3] - y0) / spacing)) + 1
    xs = x0 + np.arange(nx) * spacing
    H = np.empty((ny, nx))
    for j in range(ny):                               # row by row (south first): bounded memory
        H[j] = sample(xs, np.full(nx, y0 + j * spacing))
    return H, float(x0), float(y0)


def fill_holes(H, iters=200):
    """Fill NaN nodes by repeated neighbour averaging (water, gaps at the edge of the data)."""
    H = H.copy()
    bad = ~np.isfinite(H)
    if not bad.any():
        return H
    H[bad] = np.nanmean(H)
    for _ in range(iters):
        P = np.pad(H, 1, mode='edge')
        avg = (P[:-2, 1:-1] + P[2:, 1:-1] + P[1:-1, :-2] + P[1:-1, 2:]) / 4
        H[bad] = avg[bad]
    return H


def write(name, const, H, x0, y0, spacing, forest=None, encoding='float32', z_step=0.02, comment=''):
    """Write <name>_heights.bin (+ <name>_forest.bin) and <name>_terrain.js. Returns the JS object."""
    ny, nx = H.shape
    b, meta = pack_heights(H, encoding, z_step)
    # round trip: the game reads exactly what was meant
    back = unpack_heights(b, nx, ny, encoding, meta.get('zMin', 0.0), meta.get('zStep', 1.0))
    tol = 1e-3 if encoding == 'float32' else z_step / 2 + 1e-4      # + float32 rounding of the decoded heights
    assert np.abs(back - H).max() <= tol, 'heightfield round trip'
    (ASSETS / f'{name}_heights.bin').write_bytes(b)
    obj = dict(x0=round(x0, 3), y0=round(y0, 3), spacing=spacing, nx=nx, ny=ny, offset=[0, 0], encoding=encoding, **meta,
               asset=f'{name}_heights.bin')
    if forest is not None:
        assert forest.shape == H.shape
        (ASSETS / f'{name}_forest.bin').write_bytes(pack_forest(forest))
        obj['forestAsset'] = f'{name}_forest.bin'
    js = (f'// {comment}\n' if comment else '') + \
        f'const {const}_HEIGHTS = {json.dumps(obj, separators=(",", ":"))};\n\nexport {{ {const}_HEIGHTS }};\n'
    (CIRCUITS / f'{name}_terrain.js').write_bytes(js.encode('utf-8'))
    print('%s: heightfield %d x %d at %g m (%.1f..%.1f m), %d KB%s' % (name, nx, ny, spacing, H.min(), H.max(), len(b) // 1024,
          ', forest %.0f %%' % (100 * forest.mean()) if forest is not None else ''))
    return obj


if __name__ == '__main__':
    # self-check on the committed Spa assets: decode, re-encode, decode again
    import sys
    js = (CIRCUITS / 'spa_terrain.js').read_text(encoding='utf-8')
    h = json.loads(js.split('const SPA_HEIGHTS = ')[1].split(';')[0])
    H = unpack_heights((ASSETS / h['asset']).read_bytes(), h['nx'], h['ny'], h['encoding'])
    b, _ = pack_heights(H, 'float32')
    assert np.array_equal(unpack_heights(b, h['nx'], h['ny']), H)
    b16, m = pack_heights(H, 'uint16', 0.02)
    print('spa: float32 %d KB, uint16@2cm %d KB; heights %.2f..%.2f' % (len(b) // 1024, len(b16) // 1024, H.min(), H.max()))
    sys.exit(0)
