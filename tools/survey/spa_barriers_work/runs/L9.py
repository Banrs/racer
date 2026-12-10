# L side, s = 6325 .. 6996 (Bus Stop chicane, the pit straight's far side, to La Source). Read on the restored
# strips (spa_restore.py: same planform, same flights) with lum.py tables on 2024 and 2026, and for the chicane by
# ray-casting (w2se.py) onto the tyre wall outlined on a north-up plan (plan_6340_6560_2024).
# 6325-6384: the catch-fenced barrier that the L8 line steps out to at the red gate posts: track-side edge of the dark
#   line (2024; shadow falls away from the track) e 16.0 at 6325 -> 11.6 at 6365, then curving away around the outside
#   of the chicane's first right-hander (13.3 at 6370, ~20 at 6375, 25 at 6378, beyond 70 by 6384).
# 6384-6388: nothing within 70.
# 6388-6424: rays cross the chicane infield and hit the back (SW) face of the diagonal red/yellow tyre wall that
#   borders the beige run-off along the left of the 6460-6545 section (ray-cast, the plan outline picked by eye:
#   +-1 m). 6426-6462: the rays pass beyond the wall's tip over the other leg of the chicane: nothing within 70
#   (the game clips a barrier where it enters another part of the track's run-off).
# 6462-6535: the same tyre wall's track face (tyre colour from e ~4.0 on 2024; the earlier worker read the LiDAR
#   face at 3.0-3.25 on the PC copy; 3.6 taken until the restored MNS is checked).
# 6535-6546: the wall's end turns away; a red/yellow tyre line runs across at 6540-6542 (e 8..25).
# 6546-6575: a low concrete wall angling in from e 4.8 to the pit-straight line.
# 6575-6860: low concrete wall, bright top e 2.75-3.5 in 2024 (3.0-3.75 in 2026, relief displacement); track-side
#   edge 2.65 (2024) / 2.9 (2026): 2.8.
# 6860-6880: the wall angles out to e 11.65; 6880-6982 wall at 11.65 (grass to bright top between 11.5 and 11.75).
# 6982-6996: the La Source approach tyre stack (yellow/red) curving in to meet L1.py's (0, 7.98).
RUNS = [
 ('armco', [(6325, 16.0), (6330, 15.5), (6335, 14.8), (6340, 14.25), (6345, 13.75), (6350, 13.25), (6355, 12.75),
            (6360, 12.1), (6365, 11.6), (6370, 13.3), (6375, 20.0), (6378, 25.0), (6381, 40.0), (6384, 70.0)]),
 ('none', [(6384, 70.0), (6388, 70.0)]),
 ('tires', [(6388, 64.2), (6392, 47.9), (6396, 41.3), (6400, 37.0), (6404, 33.1), (6408, 28.7), (6412, 24.6),
            (6416, 22.6), (6420, 26.4), (6424, 39.6), (6426, 70.0)]),
 ('none', [(6426, 70.0), (6462, 70.0)]),
 ('tires', [(6462, 5.2), (6464, 4.9), (6468, 4.4), (6472, 4.0), (6476, 3.7), (6480, 3.6), (6500, 3.6), (6520, 3.6),
            (6535, 3.6), (6537, 6.0), (6540, 8.0), (6546, 8.0)]),
 ('wall', [(6546, 4.8), (6556, 4.2), (6566, 3.3), (6575, 2.8), (6600, 2.8), (6650, 2.8), (6700, 2.8), (6750, 2.8),
           (6800, 2.8), (6850, 2.8), (6860, 3.2), (6865, 5.4), (6870, 7.5), (6875, 9.6), (6880, 11.65), (6900, 11.65),
           (6930, 11.65), (6960, 11.65), (6982, 11.65)]),
 ('tires', [(6982, 11.6), (6986, 10.8), (6990, 9.6), (6993, 8.8), (6996, 7.98)]),
]
GAPS = []
FENCE = [(6325, 6384)]
