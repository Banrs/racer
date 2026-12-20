"""Road markings on the Le Mans road sections.

There are three distinct alignments here: the widths used for the 24h,
the normal traffic lanes and public-road bypasses at the chicanes.
Retain the OBSERVED dashed stripes, even on wide stretches where neither is
the racing limit. National road intersections are not changes in track width.
"""
import numpy as np
from scipy.interpolate import CubicSpline
from pit_controls import plate
from junctions import line


def road_marks(t):
    # Station and offset of the middle of the carriageway from the
    # fitted race reference, in metres. The long white marks either
    # side of the hatched junctions are 20 m and the short ones 3 m.
    def road(controls,extent,shoulders,median):
        s,d = np.array(controls).T
        center = CubicSpline(s,d,bc_type='natural')
        for limits,distances in [(shoulders,(-extent,extent)),(median,(0.,))]:
            for start,end,on,off in limits:
                u = np.arange(start,end+1)
                for lateral in distances:
                    p = t['path'][u]+t['N'][u]*(center(u)+lateral)[:,None]
                    yield p,.155 if lateral else .138,1,on,off

    yield from road([(2214,.12),(2260,.04),(2362,.53),(2425,.54),
                     (2492,.02),(2535,-.04),(2605,-.47),(2668,-.55)],4.1,
                    [(2261,2676,3,3.5)],[(2214,2676,0,0)])
    yield from road([(2712,.11),(2830,.06),(2988,-.06),(3160,-.09),
                     (3305,-.1),(3665,.05),(3800,.15),(4025,.06)],4.08,
                    [(2721,2872,20,6),(2881,3061,20,6),(3097,4014,3,3.5)],
                    [(3083,3166,0,0),(3166,3345,3,1.3),(3345,4007,3,10)])
    yield from road([(4250,-.81),(4415,-.87),(4620,-.85),(4814,-.68),
                     (5115,-.55),(5450,-.56),(5667,-.44),(5851,-.18),(5988,.02)],4.06,
                    [(4267,4362,20,6),(4424,4529,20,6),(4557,4759,20,6),(4826,5991,3,3.5)],
                    [(4255,4354,0,0),(4413,4527,0,0),(4555,4761,0,0),
                     (4824,5018,0,0),(5018,5188,3,1.3),(5188,5981,3,10)])
    yield from road([(6245,1.2),(6325,.64),(6403,.11),(6550,-.38),
                     (6680,-.43),(6930,-.49),(7180,-.55),(7420,-.87),(7550,-.88)],4.06,
                    [(6252,6713,3,3.5),(6713,6763,20,6),(6777,7007,3,3.5),(7027,7550,20,6)],
                    [(6246,6402,0,0),(6402,6550,3,10),(6550,6795,3,1.3),
                     (6810,7003,3,1.3),(7027,7150,0,0),(7150,7310,3,10),(7310,7530,0,0)])
    yield from road([(7786,-1.22),(7822,-1.22),(7894,-.52),(7954,-.31),
                     (8114,-.34),(8389,-.42),(8480,-.32),(8721,.06),(8870,.13),
                     (9030,.33),(9214,.51),(9462,.43),(9637,-.87),(9718,-1.32),(9803,-1.23)],3.87,
                    [(7867,9562,3,3.5)],
                    [(7787,7870,0,0),(7870,7980,3,1.33),(7980,8109,3,10),
                     (8109,8237,3,1.33),(8237,8390,0,0),(8410,8728,3,1.33),
                     (8728,9042,3,10),(9076,9436,3,10),(9436,9621,0,0),(9621,9802,3,1.33)])
    yield from road([(9908,.12),(9990,-.14),(10082,-.17),(10132,.08)],3.86,
                    [(9911,10126,3,3.5)],[(9920,9940,0,0)])
    yield from road([(10251,-.24),(10345,-.08),(10438,-.02),(10644,-.02),
                     (10914,-.24),(11240,-.31),(11417,-.18),(11480,-.91)],4.61,
                    [(10255,11451,3,3.5)],[(10251,10296,0,0),(10296,10436,3,1.33),
                     (10436,11144,3,10),(11144,11352,3,1.33),(11352,11457,0,0)])

    # Mulsanne Corner. The road around the slip island is closed to race
    # traffic. Hatched lines on the approach remain outside the race line.
    frame = plate(494124.17,6760622.492,-.302432,-.953171)
    for path in [
            [(-94,14.54),(-51,27.13),(-20.31,39.02),(-6.32,47.83)],
            [(-94,14.54),(-69,21.63),(-46,26.81),(-23,29.1),(2.07,29.84)],
            [(28.67,16.78),(29.98,1.19),(29.99,-49),(30,-103.2)],
            [(44.36,16.91),(38.91,.97),(36.3,-17.37),(35.9,-38.2)]]:
        yield line(frame,*path),.16,1,0.,0.
    for x in np.arange(-65,-25,4.6):
        lo = np.interp(x,[-65,-47,-25],[22.6,26.61,28.91])
        hi = np.interp(x,[-65,-47,-25],[23.25,28.51,36.71])
        yield line(frame,(x,hi),(x+6.,lo+1)),.48,1,0.,0.
