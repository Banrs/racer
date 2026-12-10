"""Raster mosaics sampled in a circuit's local frame.

TileMosaic: square image tiles named '<x0>_<y0>.png' (lower-left corner, metres) in one projected CRS, each `size` m on
a side and `px` pixels wide, rows from the top (north). GeoTiffMosaic: GeoTIFF tiles read with rasterio.
"""
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None


class TileMosaic:
    def __init__(self, folder, epsg, size, px, frame, bands=3):
        self.folder, self.epsg, self.size, self.px, self.frame = Path(folder), epsg, size, px, frame
        self.mpp = size / px
        self.bands = bands
        self.cache = {}

    def _tile(self, bx, by):
        key = (bx, by)
        if key not in self.cache:
            p = self.folder / f'{bx}_{by}.png'
            if p.exists():
                im = np.asarray(Image.open(p).convert('RGB' if self.bands == 3 else 'L'), dtype=np.float32) / 255.0
                if im.ndim == 2:
                    im = im[..., None]
                self.cache[key] = im
            else:
                self.cache[key] = None
        return self.cache[key]

    def sample_native(self, X, Y):
        """Bilinear sample at native CRS coordinates. Returns (..., bands), NaN outside."""
        X = np.asarray(X, float); Y = np.asarray(Y, float)
        shp = X.shape
        X = X.ravel(); Y = Y.ravel()
        out = np.full((X.size, self.bands), np.nan, np.float32)
        # pixel centre coordinates: column c covers [x0 + c*mpp, x0+(c+1)*mpp]
        bx = (np.floor(X / self.size) * self.size).astype(np.int64)
        by = (np.floor(Y / self.size) * self.size).astype(np.int64)
        for key in set(zip(bx.tolist(), by.tolist())):
            im = self._tile(*key)
            if im is None:
                continue
            sel = np.where((bx == key[0]) & (by == key[1]))[0]
            fx = (X[sel] - key[0]) / self.mpp - 0.5
            fy = (key[1] + self.size - Y[sel]) / self.mpp - 0.5
            c0 = np.clip(np.floor(fx).astype(int), 0, self.px - 2); r0 = np.clip(np.floor(fy).astype(int), 0, self.px - 2)
            u = np.clip(fx - c0, 0, 1)[:, None]; v = np.clip(fy - r0, 0, 1)[:, None]
            out[sel] = (im[r0, c0] * (1 - u) * (1 - v) + im[r0, c0 + 1] * u * (1 - v)
                        + im[r0 + 1, c0] * (1 - u) * v + im[r0 + 1, c0 + 1] * u * v)
        return out.reshape(shp + (self.bands,))

    def sample(self, x, y):
        X, Y = self.frame.native(self.epsg, np.asarray(x, float), np.asarray(y, float))
        return self.sample_native(X, Y)

    def render(self, x0, y0, x1, y1, mpp):
        """An image of the local-frame box (north up) at mpp metres per pixel: (H, W, bands) array, row 0 = north."""
        xs = np.arange(x0 + mpp / 2, x1, mpp)
        ys = np.arange(y1 - mpp / 2, y0, -mpp)
        X, Y = np.meshgrid(xs, ys)
        return self.sample(X, Y)


class GeoTiffMosaic:
    """Single-band GeoTIFF tiles (e.g. DTM tiles). Bilinear, in the frame of `frame`."""

    def __init__(self, files, epsg, frame):
        import rasterio
        self.frame, self.epsg = frame, epsg
        self.tiles = []
        for f in files:
            with rasterio.open(f) as ds:
                a = ds.read(1).astype(np.float32)
                nod = ds.nodata
                if nod is not None:
                    a[a == nod] = np.nan
                t = ds.transform
                self.tiles.append((t.c, t.f, t.a, t.e, a))       # x0 (left), y0 (top), dx, dy (<0), data

    def sample_native(self, X, Y):
        X = np.asarray(X, float); Y = np.asarray(Y, float)
        out = np.full(X.shape, np.nan)
        for x0, y0, dx, dy, a in self.tiles:
            h, w = a.shape
            fx = (X - x0) / dx - 0.5; fy = (Y - y0) / dy - 0.5
            inside = (fx >= 0) & (fy >= 0) & (fx <= w - 1) & (fy <= h - 1) & np.isnan(out)
            if not inside.any():
                continue
            c0 = np.minimum(np.floor(fx[inside]).astype(int), w - 2); r0 = np.minimum(np.floor(fy[inside]).astype(int), h - 2)
            u = fx[inside] - c0; v = fy[inside] - r0
            out[inside] = (a[r0, c0] * (1 - u) * (1 - v) + a[r0, c0 + 1] * u * (1 - v)
                           + a[r0 + 1, c0] * (1 - u) * v + a[r0 + 1, c0 + 1] * u * v)
        return out

    def sample(self, x, y):
        X, Y = self.frame.native(self.epsg, np.asarray(x, float), np.asarray(y, float))
        return self.sample_native(X, Y)
