"""Convert a uint16 survey/heightfield.py stream to the current lossless format.

Pass the layout, the original file, and a separate destination. Spa uses
float planes. It only needs deflate.py.
"""
import argparse
from pathlib import Path
import zlib
import numpy as np
from deflate import encode

SHAPE = {'sarthe': (1359,827), 'nurburgring': (1392,1350)}


def read_original(data, shape):
    planes = np.frombuffer(zlib.decompress(data,-15),np.uint8).reshape(2,*shape)
    z = planes[0].astype(np.int32) | (planes[1].astype(np.int32)<<8)
    error = (z>>1)^-(z&1)
    return (error.cumsum(0).cumsum(1)&65535).astype(np.int32)


def pack(q):
    """Predict a locally planar surface from six earlier samples.
    The rounded regression weights sum to 16. Use a three-sample plane
    where the stencil crosses a map edge. See landscape in surveyedroad.js.
    """
    rows,cols = q.shape
    pad = np.pad(q,((2,0),(2,1)))
    def at(y,x):
        return pad[2+y:2+y+rows,2+x:2+x+cols]
    w,s,sw,se,ww,ss = at(0,-1),at(-1,0),at(-1,-1),at(-1,1),at(0,-2),at(-2,0)
    pred = w+s-sw
    interior = (14*w+9*s-4*sw+4*se-3*ww-4*ss+8)>>4
    pred[2:,2:-1] = interior[2:,2:-1]
    d = (q-pred).astype(np.int16).astype(np.int32)
    z = (d<<1)^(d>>31)
    # Group residuals by the bit length of the four neighbouring codes'
    # sum. The decoder knows this context before seeing the current code.
    pad = np.pad(z,((2,0),(2,1)))
    key = np.frexp(at(0,-1)+at(-1,0)+at(-1,-1)+at(-1,1))[1].ravel()
    counts = np.bincount(key,minlength=33).astype('<u4')
    codes = z.ravel()[np.argsort(key,kind='stable')]
    return counts.tobytes()+codes.astype('u1').tobytes()+(codes>>8).astype('u1').tobytes()


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name',choices=SHAPE)
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    if args.source.resolve()==args.output.resolve():
        parser.error('Choose an output separate from the original survey')
    original = read_original(args.source.read_bytes(),SHAPE[args.name])
    args.output.write_bytes(encode(pack(original)))
