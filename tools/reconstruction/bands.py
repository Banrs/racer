"""Sweeping blocks of colour in the paved escape areas.

Controls are in the same survey plates as the junctions. Draw each side of a
band independently: they fan out, split and converge, and are not a parallel
offset to the edge of the circuit. Shown on both SPW flights and the IGN
ortho. Avoid picking up logos, stacked tyres and shadows as paint.
"""
import numpy as np
from pit_controls import plate
from junctions import line
from ground_cover import PAVED, RED, YELLOW, GREEN, NAVY, CYAN


def two(near,far):
    return np.vstack((near,far[::-1]))


def curve(frame):
    def build(s):
        return line(frame,*[tuple(map(float,t.split(','))) for t in s.split()],step=.67)
    return build


def white_sweeps():
    # Separate the tapered strokes from the large fields. A 50 cm
    # raster cannot resolve their tips no matter how it is filtered.
    arc = curve(plate(763840.598,626932.222,.659034,-.752114))
    # Fine white crescents through yellow and red, and the two outside
    # pinstripes that sweep across the top of the hill.
    yield (arc('-50,2.7 -33,9.47 -16,14.72 5,16.81 21,14.2 33,9.31 41,4.42'),
                    arc('-50,2.7 -33,10.12 -16,15.51 5,17.63 21,14.98 33,9.85 41,4.42'))
    yield (arc('-24,19.42 -5,22.9 13,22.12 34,16.2 50,8.1 72,-8.49 96,-30.4'),
                    arc('-24,19.42 -5,23.54 13,22.83 34,16.99 50,8.88 72,-7.44 96,-30.4'))
    yield (arc('2,26.81 18,24.64 34,20.35 57,7.61 77,-10.72 99,-31.15'),
                    arc('2,26.81 18,25.15 34,20.95 57,8.48 77,-9.96 99,-31.15'))
    arc = curve(plate(763450.181,627040.708,-.515842,.856684))
    yield (arc('-181.5,-5.12 -176,-9.61 -168,-12.61 -159,-13.56 -148,-13.11 -131,-11.37 -111,-9.6 -93,-8.35'),
                    arc('-181.5,-5.12 -176,-8.82 -168,-11.76 -159,-12.72 -148,-12.31 -131,-10.64 -111,-9.03 -93,-8.35'))
    yield (arc('-170,-19.34 -137,-19 -110,-17.75 -88,-16.7 -62,-15.1 -40,-12.62'),
                    arc('-170,-19.34 -137,-18.23 -110,-16.27 -88,-15.16 -62,-13.81 -40,-12.62'))
    yield (arc('-212,103.59 -183,91.64 -159.3,81.71 -144.84,71.1 -139.08,57.95 -144.32,48.62 -166.1,32.12 -175.9,23.54'),
                    arc('-212,103.59 -183,92.1 -159.3,82.37 -144.24,71.49 -138.37,57.95 -143.85,48.29 -165.66,31.86 -175.9,23.54'))
    yield (arc('-238,109.78 -194,90.76 -162.49,77.61 -151.27,64.13 -153.27,52.56 -164.17,40.47 -177.52,25.9'),
                    arc('-238,109.78 -194,91.15 -162.49,78.23 -150.69,64.13 -152.66,52.56 -163.74,40.27 -177.52,25.9'))


def belgium():
    # Raidillon looking up the hill. Narrow crescents at the Eau Rouge
    # end separated from the red/yellow bands by unpainted pavement.
    arc = curve(plate(763840.598,626932.222,.659034,-.752114))
    a = arc('-69,-9.6 -52,-4.9 -28,2.3 -13,5 2,6.1 14,6 31,2.8 51,-3.1 67,-9 86,-18.7 105,-30.9 123,-43.2')
    b = arc('-69,-9.6 -48,9.8 -39,18 -26,24.8 -11,28.6 5,29.4 23,27.2 39,22.7 53,16.6 69,6.4 82,-6 103,-27.8 123,-43.2')
    yield NAVY,two(a,b)
    a = arc('-67,-9.8 -48,-4.2 -28,2.5 -21,4.7 -15,5.6')
    b = arc('-67,-7.6 -45,-1.0 -26,4.94 -15,5.6')
    yield RED,two(a,b)
    a = arc('-61,-3.21 -41,1.56 -17,7.55 2.7,9.3 14,8.29')
    b = arc('-61,-3.21 -43,2.33 -24,8.73 -10,10.71 2,10.6 14,8.29')
    yield RED,two(a,b)
    a = arc('-61,-2.6 -40,3.87 -26,8.46 -8,13.5 8,13.31 21,10.26 31,6.24 43,1.9')
    b = arc('-61,-2.6 -44,6.52 -21,14.8 -7,17.9 8.6,17.29 27,12.82 35,8.19 43,1.9')
    yield RED,two(a,b)
    c = arc('-61,-2.6 -45,7.51 -16,19.43 3,20.84 20,18.68 39,11.82 57,.46 71,-8.88')
    d = arc('-61,-2.6 -45,10.73 -24,19.46 -11,22.74 0,22.85 18,21.66 35,16.3 53,7.48 71,-8.88')
    yield YELLOW,two(b,c)
    yield YELLOW,two(c,d)
    a = arc('-60,-1.9 -41,13.21 -21,20.81 -3,23.16 13,22.93 30,19.5 46,14.12 62,3.92')
    b = arc('-60,-1.9 -41,14.57 -29,20.07 -15,24.54 -4,25.98 10,25.52 26,22.46 43,16.69 62,3.92')
    yield YELLOW,two(a,b)
    # Right at the crest, continuing along Kemmel, framed down the straight.
    arc = curve(plate(763941.65,626713.07,.556171,-.831068))
    a = arc('-128,3.02 -110,-6.38 -97,-11.62 -78,-17.04 -54,-20.03 -27,-21.07 15,-21.61 30,-21.27 72,-14.67 98,-9.37 122,-4.5')
    b = arc('-128,3.02 -102,-7.08 -80,-13.2 -62,-15.87 -16,-16.03 16,-14.94 55,-11.3 88,-7.59 107,-4.56')
    c = arc('-128,5.51 -110,.16 -96,-3.45 -80,-6.51 -65,-8.53 -47,-10.02 -24,-10.04 9,-7.79 49,-4.61 107,-4.56')
    yield RED,two(a,b)
    yield YELLOW,two(b,c)
    yield YELLOW,two(arc('-79,-4.83 -58,-9.61 -43,-10.2'),arc('-79,-4.83 -73,-4.95 -43,-10.2'))
    # Bus Stop and the exit past the pit entry.
    arc = curve(plate(763450.181,627040.708,-.515842,.856684))
    a = arc('-242.4,108 -216,95.4 -190.9,83.51 -174,75.77 -166.48,69.31 -162.9,59.3 -163,52.25 -166.76,44.46 -177.95,29.32 -180.92,22.21 -180.59,17.54')
    b = arc('-241,111.5 -210,98.53 -184,87.23 -163.23,78.4 -153.64,71.2 -149.31,62.98 -149.6,54.92 -155,46.57 -170.21,32.45 -178.7,23.04 -180.59,17.54')
    c = arc('-239.39,114.89 -210,102.71 -177.5,88.81 -157.71,79.71 -146.37,71.59 -141.64,61.88 -142.54,53.91 -148.81,45.52 -164.01,33.48 -180.59,14.1')
    d = arc('-238.21,117.44 -211,106.15 -177.49,92.14 -155.34,82.75 -144.34,74.3 -135.9,62.31 -134.42,55.42 -138.86,46.85 -156.67,32.9 -180.59,14.1')
    yield NAVY,two(a,d)
    yield RED,two(a,b)
    yield YELLOW,two(b,c)
    a = arc('-192,-13.1 -185.44,-17.11 -176,-18.87 -153,-20.17 -112,-21.85 -94,-21.95 -81,-20.93 -67,-18.54 -50,-15.28 -25,-9')
    b = arc('-187.23,-8.59 -181.7,-13.21 -174,-16.45 -159.34,-17.76 -132,-17.11 -75,-14.26 -49.58,-12.1 -25,-9')
    c = arc('-184.45,-4.21 -180.3,-9.75 -174,-13.36 -167.14,-14.4 -114,-11.85 -70,-9.74 -25,-8.13')
    yield RED,two(a,b)
    yield YELLOW,two(b,c)
    # The short green extension behind T19 and the bright stripes into
    # the white bands. WEC #51, driving into the start straight at 2:03.
    yield GREEN,two(arc('-173,-9 -148,-10.11 -117,-9.79 -85,-9.69 -84,-8.15'),
                    arc('-172,-8.02 -142,-7.72 -103,-7.71 -85,-7.62'))
    # Left-side kerb backing from the narrowing bands to the apex.
    # The leading band reaches under the painted blocks. The bright
    # green return shrinks to a point just short of the end of the kerb.
    yield GREEN,two(arc('-174.9,29.67 -178.32,25.42 -181.23,20.55 -182.49,16.02 -181.54,11.5 -178,7.5 -174.51,6.01 -168.15,5.51'),
                    arc('-174.9,29.67 -177.76,25.04 -180.41,20.28 -181.33,16.71 -180.88,12.74 -178.82,9.45 -174.58,7.07 -168.15,5.51'))
    # The green island is bounded by the actual solid strokes on the
    # fast lane and T19, down to the apex of the painted triangle.
    yield GREEN,two(arc('-195.25,16.948 -194.8,11.61 -193.68,7.76 -191.93,4.17 -189.62,.92 -186.8,-1.92 -184.45,-4.21'),
                    arc('-195.25,16.948 -198.61,11.01 -200.45,5.16 -200.27,-2.11 -197.33,-9 -193.0,-14.4'))


def france():
    # Dunlop chicane. The bare asphalt between the two sweeps matters,
    # as does the triangular end of the gravel in the inside of the right.
    arc = curve(plate(491870.454,6765468.907,.447209,.894429))
    a = arc('-10.76,-11.64 -5,-13.53 1,-15.31 8,-15.18 15,-12.75 32,-3.43 51,6.74 57,9.17 64.25,9.15 83,1.39 115,-12.14')
    b = arc('-10.76,-11.64 -3,-11.85 4,-11.41 10,-9.72 22,-3.86 41,6.68 52.1,13.2 62,15.94 71,14.34 82,8.61 99,-2.16 115,-12.14')
    yield PAVED,two(arc('-17,-8 -8,-15 -1,-22 16,-19 45,-3.7 62,6.4 80,-3.45 132,-28 159,-35'),
                    arc('-17,-7.5 5,-11.25 26,1 45,9.2 63,15.5 85,7 132,-21 159,-35'))
    yield CYAN,two(a,b)
    a = arc('-.19,-19.52 5,-22.14 12,-20.83 28,-12.4 48,.64 57.32,7.01 64.73,7.9 77,1.53 106,-14.4 149,-34.15')
    b = arc('-.19,-19.52 7,-19.01 19,-13.23 44,-.39 55.6,7.7 64.8,8.86 75.6,4.36 108,-11.8 149,-34.15')
    yield YELLOW,two(a,b)
    # Ford chicane
    arc = curve(plate(491605.428,6764537.696,-.352436,.935836))
    a = arc('19.26,.08 26.71,8.89 31.05,11.44 35.5,11.17 40.57,8 46.11,1.39 53.28,-3.07')
    b = arc('18.22,2.24 22.31,7.7 27.16,12.77 31.8,14.39 36.1,13.78 43.7,8.11 51.95,1.24')
    yield CYAN,two(a,b)
    a = arc('17.44,-8.7 25.15,1.33 31.65,5.48 40.19,-.65 48.84,-6.4 55.8,-10.74')
    b = arc('17.19,-6.31 25.2,4.09 31.89,8.93 38.63,5.09 48.64,-3.14 54.91,-6.67')
    yield YELLOW,two(a,b)


def shapes(name):
    if name=='spa':
        yield from belgium()
    elif name=='sarthe':
        yield from france()
