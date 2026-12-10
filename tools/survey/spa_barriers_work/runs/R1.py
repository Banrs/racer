# R side, s = 0 .. 1160 (planform stations: La Source to the top of Raidillon). Read on the restored strips
# (spa_restore.py) with LiDAR object heights (MNS - MNT 2021-22, runs > 0.4 m), lum/ridge tables and zoomed panels.
# 0-73: white-topped wall on the inside of La Source, between the track and the pit-exit lane; shadow falls toward
#   the track (2024), so the face is where the bright top starts: e 3.4 at 5 -> 1.0 at 45-73 (LiDAR peaks 0.4-0.5 m
#   further out). It ends at 73, at the start of the green gore.
# 73-88: the gore (painted, open): rays reach the pit-exit lane's outer wall at the gore's top edge (~e 11 at 80).
# 88-145: the outer wall of the pit-exit lane (dark line, 2024 and 2026), e 7.3 at 88 -> 9.3 from 110. Between it and
#   the track: the exit lane, divided from the track by a painted line only.
# 145-150: red impact block at the divider's end, e ~5.6. 150-160: a diagonal wall from behind it to the track edge.
# 160-665: concrete wall right at the track edge (bright top e 0.25-1.0 in 2024 and 2026; LiDAR ridge peaking at e 1.0,
#   0.5-0.9 m high, the whole way): face e 0.4. Behind it the old pit lane and garages.
# 665-730: the wall ends; rays reach the old pit exit's road and the hedges and buildings beside it (LiDAR 1.3-1.7 m
#   at e 10.5-16): no barrier, 'none' along those structures.
# 730-850: nothing within 70 m (grass, then a two-lane service road and the paddock): an open boundary (none),
# kept continuous a few metres beyond the service road (see the run below).
# 850-895: tree line at e 25-30 (LiDAR 13-20 m): none along it.
# 895-925: a diagonal fence/armco line (faint LiDAR ridge) from e 11.5 out to the Tecpro wall.
# 925-1095: Eau Rouge run-off's Tecpro wall (red/yellow blocks, 2024 and 2026), face e 22.5, bending in to 17.5 at
#   its end. The 2022 LiDAR shows older barriers at e 4-10 and 18-21 (before the run-off was rebuilt): not used.
# 1095-1155: a second block line diagonally inward, face from e ~24 to 6.5 (photo and LiDAR agree within 0.5 m).
# 1155-1160: open: next file.
# Fence (2026-09-15 Mapillary 360 photos, sequence G9rSe5ijQDBhvHVxKkI7Yg, levelled views at lap 479-1019): a tall catch
#   fence stands on/behind the pit-exit lane's outer wall (88-145) and the track-edge wall (150-665) the whole way.
RUNS = [
 ('wall', [(0, 3.5), (5, 3.4), (15, 2.9), (25, 2.4), (35, 1.8), (45, 1.2), (55, 1.0), (65, 0.95), (73, 0.95)]),
 ('none', [(73, 11.0), (80, 11.0), (86, 9.0), (88, 7.3)]),
 ('wall', [(88, 7.3), (90, 7.2), (95, 7.8), (100, 8.4), (105, 9.0), (110, 9.3), (140, 9.3), (145, 9.2)]),
 ('tires', [(145, 5.6), (150, 5.6)]),
 ('wall', [(150, 5.5), (153, 3.6), (156, 1.8), (158, 0.8), (160, 0.4), (200, 0.4), (300, 0.4), (400, 0.4), (500, 0.4),
           (600, 0.4), (665, 0.4)]),
 # open boundary 665-850 (no barrier: grass and forest edge): kept continuous a few metres beyond the two-lane
 # service road beside Raidillon-Kemmel (its far edge 14 m at 729 to 23 m at 769, 2024 strip), so the game's
 # boundary does not step out to 70 m and back
 ('none', [(665, 18.0), (680, 16.0), (690, 10.5), (700, 11.2), (710, 15.8), (720, 16.2), (729, 18.0), (739, 20.5),
           (749, 22.75), (759, 25.0), (769, 27.0), (779, 27.5), (789, 28.0), (799, 28.5), (809, 29.0), (819, 29.5), (849, 30.0)]),
 ('none', [(850, 30.0), (860, 29.0), (870, 30.0), (880, 25.0), (890, 25.5), (895, 11.5)]),
 ('armco', [(895, 11.5), (900, 13.0), (910, 18.5), (920, 24.0), (925, 22.5)]),
 ('tires', [(925, 22.5), (960, 22.5), (1000, 22.7), (1040, 22.8), (1050, 22.0), (1060, 21.0), (1070, 20.0), (1080, 19.5),
            (1090, 18.0), (1095, 17.5)]),
 ('tires', [(1095, 24.5), (1100, 21.5), (1110, 13.8), (1120, 11.1), (1130, 10.1), (1140, 8.4), (1150, 6.8), (1155, 6.5)]),
]
GAPS = [(73, 88)]
FENCE = [(88, 145), (150, 665)]
