"""Interpretation of ambiguous observations. Distances in WINDOWS only pick which
of several parallel stripes to measure on the search strip. They never set track width.
PICKS are sparse observations in the source CRS where the search rays intersect.
"""

WINDOWS = {
    ('spa', 'R'): [
        # La Source. Follow the edge of the pit merge past the painted splitter.
        [(451,10.5), (460,10.2), (467,10.5), (475,10.3), (491,9.8), (515,8.8), (530,7.6)],
        # At the end of the Endurance lane, two white stripes cross. Follow Kemmel.
        [(1500,5.2), (1525,5.6), (1540,6.0), (1564,6.9), (1610,7.1), (1645,6.6), (1668,5.3)],
        # Fagnes. The white painted concrete further out is beyond the grass.
        [(4462,4.8), (4504,4.6), (4550,4.5), (4585,5.2), (4612,5.2)],
        # Bus Stop. Cross the pit entry on the dashed continuation of the stripe.
        [(6775,6.1), (6800,6.1), (6830,5.6), (6858,8.2), (6890,9.9)],
    ],
}

PICKS = {
    ('spa','R'): [
        # Inside La Source at the red/yellow kerb. Lambert 2008 E,N. The small-radius
        # return is hidden by the fan of normals from the public road graph.
        (377,415,[(763265.3,627372.8),(763266.7,627374.0),(763268.4,627374.8),
                  (763270.2,627375.25),(763271.6,627375.25)])
    ],
}

# Both surveys see a second bright line 3.7 m further out at the exit of
# the Karussell. The earlier return is the asphalt/concrete boundary.
karussell = [(12095,5.5),(12108,5.4),(12135,5.75),(12150,5.45),(12165,4.5),(12180,4.1)]
WINDOWS['nordschleife','L'] = [karussell]
WINDOWS['nurburgring24h','L'] = [[(s+4258.5,d) for s,d in karussell]]
WINDOWS['nurburgring24h','R'] = [
    # Dashed white extension across the pit exit, not the speed-lane boundary.
    [(408,8.7),(430,8.9),(445,8.8),(460,8.3),(473,7.8),(480,7.9),(495,6.6)],
]


def grid_points(origin, observations):
    x,y = origin
    return [(x+u,y+v) for u,v in observations]


# During the 24h the Arena is closed and the tyre walls across the
# Yokohama-S are removed. The racing surface under them is visible either
# side of the divide. Interpolate *between* tangent controls over the gap.
def gp_bypass(observations):
    return grid_points((353000,5577000),observations)


def home(observations):
    from pit_controls import gp
    return [(x,y) for x,y,l,r in gp(*[(u,v,0,0) for u,v in observations])]


PICKS['nurburgring24h','R'] = [
    (648,721,gp_bypass([(466.4,557.3),(464.1,567.0),(461.6,578.6),(458.9,590.7),
                    (455.8,600.7),(452.4,605.7),(447.1,608.1),(441.4,608.2),
                    (432.3,605.1)])),
    # End of the return towards the Dunlop-Kehre. Both options are tarmac.
    (743,817,gp_bypass([(397.6,575.3),(391.6,567.1),(384.4,556.8),(378.6,546.7),
                    (375.1,539.1),(372.6,531.9),(370.4,520.6)])),
    # Route coordinates only at the two openings. The actual boundaries
    # here are open curves and a shared GP corner (junctions.py). Never
    # generate paint, a kerb, runoff, or a wall on these virtual chords.
    (4136,4221,home([(-151,-145.66),(-170,-133.91),(-193,-119.89),
                     (-206.7,-111.23)])),
    (4250,4316,home([(-245,-87.05),(-254,-82.86),(-262,-80.62),
                     (-269.2,-79.15),(-275,-77.91),(-280,-77.75),
                     (-287,-78.79),(-294,-80.88),(-300,-83.31)])),
    (24994,25136,home([(-344,5.46),(-337,4.17),(-320,.85),(-300,-2.84),
                     (-280,-5.86),(-260,-7.17),(-248,-7.62),(-237,-7.70),
                     (-229,-7.64)]))
]

# Places where both paint lines are straight over a long baseline. Spans
# are search chainage; negative values cross the timing line. Fit lines in
# the source plane, allowing taper where opposite bearings differ.
STRAIGHTS = {
    'spa': [
        (-145,337,'parallel'), (783,1007,'taper'), (1336,1543,'taper'),
        (1674,2025,'taper'), (2064,2346,'taper'), (3169,3245,'taper'),
        (3368,3433,'parallel'), (4173,4428,'taper'), (5028,5092,'parallel'),
        (5645,5790,'taper'), (6010,6120,'taper'), (6582,6703,'taper'),
    ],
    'nurburgring24h': [
        (-190,-71,'parallel'), (0,370,'taper'), (973,1090,'parallel'),
        (1408,1470,'parallel'), (2516,2825,'parallel'), (3204,3461,'parallel'),
    ],
    'nordschleife': [
        (2056,2280,'taper'),(3350,3450,'parallel'),
        (11130,11187,'taper'),(16329,16410,'taper'),
        (18020,18510,'parallel'),(19145,19725,'parallel'),
    ],
}

# Locations on transverse timing stripes measured in the national grids.
# The ruling is the plane through this point perpendicular to the road.
CONTROL = {'spa':(763450.5,627040.9), 'nurburgring24h':(353946.3,5577951.0),
           'nordschleife':(354171.1,5578200.8), 'sarthe':(491586.,6764739.2)}


def survey(frame, *points):
    from pit_controls import plate
    return [(x,y) for x,y,_,_ in plate(*frame)(*[(u,v,0,0) for u,v in points])]


# Le Mans. Independent grid measurements at the crossings of the Bugatti
# and public road networks. The reference stations bracket the observations.
from pit_controls import FORD_AXES
DUNLOP = 491628.9868,6765176.1353,.2340029,.9722359
MULSANNE = 494080.1318,6760605.6562,-.9416227,.3366699
KINK = 494159.1258,6760758.7846,-.125568,-.992085
INDY = 492234.7322,6761612.2086,-.9741806,-.2257702
SECOND = 494073.2862,6762068.9048,.362368,-.9320351
PORSCHE = 491633.3721,6762771.7149,-.45871,.888586
KARTING = 491697.4645,6763533.2208,.7646748,.6444163

PICKS['sarthe','L'] = [
    (6223,6410,survey(SECOND,(-11.,8.93),(3.,7.61),(32.,5.11),
                      (78.,1.08),(120.,-2.41),(153.,-5.34))),
    # Bypass the roundabout. The narrowing is on the braking approach.
    (7535,7630,survey(KINK,(-24,5.88),(-7,6.92),(9,6.64),
                      (23,5.61),(37,3.93),(54,1.57))),
    # The paint converges to an arrow across the exit of Mulsanne.
    (7739,7870,survey(MULSANNE,(-22.04,4.75),(-14.18,6.14),(-5.18,6.88),
                      (8.18,7.01),(23,7.04),(36,7.12),(47,8.02),(62,10.34),
                      (81,11.69),(97,12.17))),
    (9942,10080,survey(INDY,(-22,1.55),(11,5.02),(36,7.7),(70,11.48))),
    # Short circuit cuts across the outside blue stripe at Karting.
    (12265,12330,survey(KARTING,(-46.8,-3.17),(-36.4,.25),(-25.5,2.54),
                         (-17,3.62),(-6,4.51),(3.3,4.66))),
]
PICKS['sarthe','R'] = [
    (390,540,survey(DUNLOP,(-41,-6.74),(-22,-6.41),(0,-6.55),
                    (23,-7.48),(42,-8.72),(64,-10.4),(79,-11.43),(93,-12.35))),
    (6206,6450,survey(SECOND,(-34.52,2.56),(-23.25,-2.3),(-14.33,-5.37),
                      (2,-7.42),(47,-11.04),(104,-15.88),(173,-21.97))),
    (7756,7885,survey(MULSANNE,(3,-2.77),(31,-1.72),(49,-1.06),(63,-.84),(87,-.84))),
    (9942,10080,survey(INDY,(-22,-6.1),(11,-2.56),(36,.08),(70,3.77))),
    (11413,11488,survey(PORSCHE,(-34,-6.95),(-17,-7.13),(-1,-7.53),
                         (13,-9.27),(24,-11.85))),
    (13037,13167,survey(FORD_AXES,(-505,-161.6),(-476,-152.9),
                         (-444,-143.21),(-418,-135.42))),
]
WINDOWS['sarthe','R'] = [
    [(1239,5.4),(1250,5.6),(1273,5.4),(1292,5.5)],
    # Blue and yellow runoff has two more strong stripes behind the white line.
    [(12732,3.95),(12786,4.12),(12826,4.38),(12860,3.89),
     (12910,3.52),(12950,3.61),(12985,3.87),(13023,4.1)],
]
STRAIGHTS['sarthe'] = [(-64,258,'parallel'),(9942,10088,'parallel')]
