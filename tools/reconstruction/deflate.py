"""Recompress browser assets losslessly. Car files also contain a header and optional images."""
from pathlib import Path
import sys
import zlib
import zopfli.zlib


def encode(raw):
    stream = zopfli.zlib.compress(raw, numiterations=5)[2:-4]
    if zlib.decompress(stream, -15) != raw:
        raise ValueError('DEFLATE round trip failed')
    return stream


if __name__ == '__main__':
    models = sys.argv[1:2] == ['--models']
    for path in map(Path, sys.argv[2 if models else 1:]):
        data = path.read_bytes()
        car = models and path.stem != 'driver'
        prefix, tail = b'', b''
        if car:
            end = 8 + int.from_bytes(data[:4], 'little')
            prefix, data, tail = data[4:8], data[8:end], data[end:]
        decoder = zlib.decompressobj(-15)
        raw = decoder.decompress(data) + decoder.flush()
        if not decoder.eof or decoder.unused_data:
            raise ValueError(f'{path} must contain one complete stream')
        packed = encode(raw)
        if len(packed) < len(data):
            tmp = path.with_suffix('.bin.part')
            if car:
                packed = len(packed).to_bytes(4, 'little') + prefix + packed + tail
            tmp.write_bytes(packed)
            tmp.replace(path)
