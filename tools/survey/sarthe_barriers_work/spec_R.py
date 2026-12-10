# R side (right of travel), LAP stations. Hand-set run limits, types, sources and search windows (see draft.py).
# Evidence: R = ridges_txt / view.py LiDAR, P = 2025/2022 ortho, E = race-day evidence.
SEG = [
    # pit wall with its debris fence (LiDAR ridge e 0.4-0.9, h 1.9-2.6) to the pit exit at ~393
    (0, 393, 'pitwall', 'ridge', (-1, 2.5)),
    # pit-exit lane alongside (no barrier between it and the track: LiDAR < 0.25 m there), outer wall h 1.2
    (393, 836, 'wall', 'ridge', [(393, 9, 19), (836, 9, 19)], {'step': True}),
    # the wall swings out round the Dunlop chicane run-off (first-ridge rows + 0.4 m face bias)
    (836, 856, 'wall', 'pts', [(836, 15.7), (840, 19.8), (844, 24.5), (848, 33.3), (851, 41.0), (856, 62.0)]),
    (856, 905, 'wall', 'ridge', (55, 70)),
    # Dunlop chicane right part: barrier beyond the strip
    (905, 1004, 'none', 'none', None),
    (1004, 1135, 'tires', 'ridge', [(1004, 3, 25), (1060, 3, 12), (1135, 15, 30)]),
    (1135, 1275, 'tires', 'ridge', [(1135, 25, 40), (1200, 38, 50), (1275, 38, 50)], {'h': 0.35}),
    (1275, 1428, 'none', 'none', None),
    (1428, 1471, 'tires', 'ridge', (14, 32)),
    (1471, 1494, 'none', 'none', None),
    (1494, 1622, 'tires', 'ridge', [(1494, 55, 68), (1526, 40, 60), (1600, 25, 40), (1622, 15, 25)]),
    # the barrier comes in through the trees to the armco along the Esses (first-ridge rows, then the photo line)
    (1622, 1650, 'armco', 'pts', [(1622, 19.8), (1636, 10.5), (1650, 5.0)]),
    (1650, 1850, 'armco', 'photo', (3, 6.5)),
    # Tertre Rouge inside: blue/yellow paint, armco along the service road curve (LiDAR h ~0.8)
    (1850, 2000, 'armco', 'ridge', [(1850, 3.5, 12), (1920, 14, 26), (2000, 3.5, 12)], {'h': 0.35}),
    (2000, 2125, 'armco', 'ridge', (2, 7), {'h': 0.35}),
    # side-road mouth ~2145-2200 (Tertre Rouge, E: island with chevron ~2165): closed in line with the armco
    (2125, 2200, 'armco', 'pts', [(2125, 4.0), (2143, 4.1), (2200, 3.3)]),
    # D338 Hunaudieres (public road, permanent armco, E)
    (2200, 3840, 'armco', 'photo', (1.5, 8)),        # incl. the D92 crossroads mouth 3838-3892, closed in line
    (3840, 3856, 'armco', 'pts', [(3840, 3.4), (3856, 3.6)]),
    (3856, 4072, 'wall', 'ridge', (2, 6)),
    (4072, 4240, 'armco', 'ridge', [(4072, 6, 20), (4112, 20, 35), (4150, 8, 30), (4193, 6, 14), (4240, 4, 10)]),
    (4240, 4300, 'wall', 'ridge', (3, 10)),
    (4300, 5965, 'armco', 'photo', (2, 8)),           # mouths 4333-4408 (merge), 4750-4815 closed in line
    (5965, 6280, 'armco', 'ridge', (1, 70)),          # Michelin chicane, bypass mouth 6200-6250 closed in line
    (6280, 7690, 'armco', 'photo', (2, 8)),
    (7690, 7830, 'tires', 'ridge', (1, 70)),          # Mulsanne corner inside: kerb, tyre stacks behind (E)
    (7830, 9700, 'armco', 'photo', (2, 8)),           # D140 (incl. the Indianapolis approach: shoulder, grass, armco, E)
    (9700, 10215, 'armco', 'ridge', (1, 70)),         # Indianapolis, Arnage
    (10215, 11420, 'armco', 'photo', (2, 8)),         # D139
    # Porsche curves to the finish (private circuit). Types from the LiDAR height (armco 0.85 m, walls 1.1-1.5 m)
    (11420, 11700, 'armco', 'ridge', (1, 40), {'h': 0.35}),
    (11700, 13255, 'wall', 'ridge', (1, 45)),
    (13255, 13340, 'wall', 'pts', [(13255, 16.4), (13340, 50.9)]),   # across the loop-road crossing to the run-off
    (13340, 13395, 'tires', 'ridge', (45, 66)),       # Ford chicane run-off, far side
    (13395, 13511, 'none', 'none', None),             # beyond the strip
    (13511, 13560, 'pitwall', 'ridge', (-1, 12)),     # pit wall starts at the pit entry and comes in to the edge
    (13560, 13624.4, 'pitwall', 'ridge', (-1, 2.5)),
]
FENCE = [(0, 393), (13000, 13255), (13511, 13623.9)]
GAPS = []
# What each segment's type was checked against (copied into the run notes of the JSON):
NOTES = {
    0: 'pit wall + fence: LiDAR h 1.6-2.6; kerb evidence pit_straight (pit wall, then the pit-exit lane)',
    393: 'wall: LiDAR h 1.2; not resolved on the onboards',
    836: 'wall: hand points on the LiDAR rows',
    856: 'wall: LiDAR h 1.2',
    1004: 'tyre wall: onboard K25 (dm:x9letie) / onboard T26 (dm:xafj4ji) 17-19.5 s, onboard N23 (dm:x8lqncl) 52-57.5 s (yellow/blue tyre walls round the chicane gravel)',
    1135: 'tyre wall: onboard N23 (dm:x8lqncl) 58.5-61.5 s (yellow/blue walls at the Esses gravel edges)',
    1428: 'tyre wall: onboard N23 (dm:x8lqncl) 58.5-61.5 s',
    1494: 'tyre wall: onboard N23 (dm:x8lqncl) 58.5-61.5 s',
    1622: 'armco: rail line in 2025, 2022 and 2019 within 0.03 m; LiDAR rail returns',
    1650: 'armco: rail line in 2025, 2022 and 2019 within 0.03 m; LiDAR rail returns',
    1850: 'armco: LiDAR h 0.5-0.8 (rails)',
    2000: 'armco: LiDAR h 0.8 (rails)',
    2125: 'armco closure across the Tertre Rouge mouth (sarthe_raceday.json: armco on the circuit right from ~2200)',
    2200: 'permanent 2-3-rail armco on the public road, all epochs (sarthe_raceday.json); position on the 2025 rail line + LiDAR rail returns',
    3840: 'permanent 2-3-rail armco on the public road, all epochs (sarthe_raceday.json); position on the 2025 rail line + LiDAR rail returns; D92 crossroads closed in line',
    3856: 'wall: onboard N23 (dm:x8lqncl) 104-108 s, onboard F24 (dm:x90fnhk) 33.5-37.5 s (BOSCH-board walls); LiDAR h 1.13',
    4072: 'armco (was tires): ACO 2025 corner photos (aco:60679) Daytona chicane; onboard F24 (dm:x90fnhk) 35.5-38.5 s',
    4240: 'wall: LiDAR h 2.1 only',
    4300: 'permanent 2-3-rail armco on the public road, all epochs (sarthe_raceday.json); position on the 2025 rail line + LiDAR rail returns',
    5965: 'armco (was tires): ACO 2025 corner photos (aco:60679) Michelin chicane; onboard F24 (dm:x90fnhk) 60-66 s, onboard N23 (dm:x8lqncl) 136-143 s',
    6280: 'permanent 2-3-rail armco on the public road, all epochs (sarthe_raceday.json); position on the 2025 rail line + LiDAR rail returns',
    7690: 'tires: Panoramax pmx:374ec577 (tyre stacks behind the inside kerb at Mulsanne)',
    7830: 'permanent 2-3-rail armco on the public road, all epochs (sarthe_raceday.json); position on the 2025 rail line + LiDAR rail returns',
    9700: 'armco: onboard N23 (dm:x8lqncl) 192-201 s, onboard F24 (dm:x90fnhk) 115-123 s (Indianapolis: boards on a low barrier); Arnage armco (sarthe_raceday.json)',
    10215: 'permanent 2-3-rail armco on the public road, all epochs (sarthe_raceday.json); position on the 2025 rail line + LiDAR rail returns',
    11420: 'armco: LiDAR h 0.75 only',
    11700: 'wall: onboard K25 (dm:x9letie) 181-183 s, onboard T26 (dm:xafj4ji) 177-179 s, onboard F24 (dm:x90fnhk) 152-154 s (blue-painted wall with Michelin boards; kerb evidence pont2); onboard K25 (dm:x9letie) 201-202 s (concrete wall with catch fence before the Ford chicane)',
    13255: 'wall: hand points across the loop-road crossing',
    13340: 'tires: onboard N23 (dm:x8lqncl) 259-260 s, onboard K25 (dm:x9letie) 203 s (yellow/blue barrier at the Ford chicane)',
    13511: 'pit wall + fence: LiDAR h 1.7',
    13560: 'pit wall + fence: LiDAR h 1.4',
}
