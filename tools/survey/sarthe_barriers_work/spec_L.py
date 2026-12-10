# L side (left of travel), LAP stations. Hand-set run limits, types, sources and search windows (see draft.py).
# Evidence: R = ridges_txt / view.py LiDAR, P = 2025/2022 ortho, E = race-day evidence (anchors/sarthe_raceday.json,
# sarthe_kerb_evidence.json).
SEG = [
    # pit straight: wall with a catch fence behind (LiDAR ridge e ~3.3, h 1.3; fence line just behind; grandstands)
    (0, 195, 'wall', 'ridge', (1.5, 6)),
    # Courbe Dunlop outside: yellow/blue tyre wall beyond the green strip and gravel (E: kerb_evidence passerelle_curve1)
    (195, 552, 'tires', 'ridge', [(195, 1.5, 6), (300, 5, 14), (400, 12, 26), (552, 30, 42)]),
    (552, 769, 'tires', 'ridge', [(552, 33, 45), (700, 45, 66), (769, 60, 70)]),
    # Dunlop chicane: the far side of the sand trap is beyond the strip (e > 70)
    (769, 905, 'none', 'none', None),
    # chicane exit: tyre wall with yellow/black chevrons (P), then towards the Dunlop bridge
    (905, 1030, 'tires', 'ridge', [(905, 20, 40), (1000, 18, 34), (1030, 8, 22)]),
    (1030, 1240, 'tires', 'ridge', [(1030, 6, 18), (1100, 8, 18), (1240, 12, 26)]),
    # Esses: around the big sand trap (tyre wall with yellow/white boards, P), then the barrier beyond the strip
    (1240, 1410, 'tires', 'ridge', [(1240, 18, 40), (1320, 30, 50), (1410, 40, 56)]),
    (1410, 1520, 'armco', 'ridge', [(1410, 44, 58), (1520, 40, 56)], {'h': 0.35}),
    # the barrier comes back across the run-off almost square to the track (first-ridge rows, hand-smoothed)
    (1520, 1566, 'armco', 'pts', [(1520, 44.0), (1540, 30.5), (1550, 27.5), (1556, 21.0), (1562, 16.0), (1566, 7.3)]),
    # La Chapelle: wall close to the track (ridge h 1.25, fence behind)
    (1566, 1782, 'wall', 'ridge', [(1566, 2, 12), (1600, 2, 7), (1782, 2, 6)]),
    (1782, 1925, 'armco', 'ridge', [(1782, 3, 7), (1855, 3, 7), (1925, 10, 16)], {'h': 0.35}),
    # Tertre Rouge run-off (blue/yellow paint) and the barrier beyond it
    (1925, 1988, 'none', 'none', None),
    (1988, 2060, 'armco', 'ridge', [(1988, 30, 50), (2030, 14, 30), (2060, 6, 18)]),
    # Tertre Rouge exit to the D338 merge: race week, screen-covered barrier flush with the circuit left edge to ~2200 (E)
    (2060, 2200, 'wall', 'pts', [(2060, 8.0), (2085, 2.0), (2100, 0.6), (2200, 0.6)]),
    (2200, 2360, 'armco', 'pts', [(2200, 0.6), (2360, 1.25)]),
    # D338 Hunaudieres (public road, permanent armco, E): rail line in 2025, LiDAR rail returns as the check
    (2360, 2500, 'armco', 'photo', [(2360, 0.5, 2.5), (2500, 2.5, 4.5)]),
    (2500, 3540, 'armco', 'photo', (2, 6)),
    # lay-by / car-park entrances 3550-3700 (the 2025 line follows the lay-by kerb at e ~2): closed in line with the armco
    (3540, 3700, 'armco', 'pts', [(3540, 4.3), (3700, 5.2)]),
    (3700, 3876, 'armco', 'photo', (2, 8)),           # incl. the D92 crossroads mouth 3835-3888, closed in line
    # Daytona chicane approach: concrete wall (ridge h 1.2)
    (3876, 4045, 'wall', 'ridge', (2, 8)),
    (4045, 4240, 'armco', 'ridge', [(4045, 3, 20), (4083, 30, 62), (4160, 30, 62), (4237, 3, 20)]),
    (4240, 4300, 'wall', 'ridge', (3, 12)),
    (4300, 5965, 'armco', 'photo', (2, 8)),           # mouths 4333-4418 (merge), 4746-4818 closed in line
    (5965, 6280, 'armco', 'ridge', (1, 70)),          # Michelin chicane
    (6280, 7690, 'armco', 'photo', (2, 8)),           # mouth 6438-6512 closed in line (orange removable armco, E)
    # Mulsanne corner outside: sand run-off, armco beyond it across the straight-on stub (E: onboards 2025/2026)
    (7690, 7830, 'armco', 'ridge', (1, 70)),
    (7830, 9590, 'armco', 'photo', (2, 8)),           # D140
    # Indianapolis and Arnage: first barrier beyond the sand traps (Arnage: armco with chevrons, E)
    (9590, 10215, 'armco', 'ridge', (1, 70)),
    (10215, 11420, 'armco', 'photo', (2, 8)),         # D139
    # Porsche curves to the finish (private circuit). Types from the LiDAR height (armco 0.7-0.85 m, walls 1.1-1.3 m)
    (11420, 11600, 'armco', 'ridge', (1, 70), {'h': 0.35}),
    (11600, 11860, 'tires', 'ridge', (1, 70)),        # barrier at the end of the run-off, coming back in (h 1.2)
    (11860, 12450, 'armco', 'ridge', (1, 70)),        # armco + catch fence close to the track (onboards)
    (12450, 12830, 'wall', 'ridge', (1, 70)),         # low walls with advertising
    (12830, 13230, 'wall', 'ridge', (1, 40)),         # low wall with MMA advertising past the Passerelle Porsche and the loop-road mouth (E)
    (13230, 13550, 'tires', 'ridge', (1, 70)),        # Ford chicane run-off
    (13550, 13624.4, 'wall', 'ridge', (1, 8)),        # pit-straight wall (+ catch fence)
]
FENCE = [(0, 195), (1566, 1782), (11860, 12450), (13550, 13623.9)]   # (11860-12450: fence behind armco; the export uses fences on walls only)
GAPS = []
# What each segment's type was checked against (copied into the run notes of the JSON):
NOTES = {
    0: 'wall + catch fence: LiDAR h 1.3 with the fence line behind; onboards K25 204-205 s, N23 261-262 s (Motul-board walls at the pit-straight start)',
    195: 'tyre wall: ACO 2025 corner photos (aco:60679) Dunlop curve (yellow/blue tyre wall behind the gravel); kerb evidence passerelle_curve1',
    552: 'tyre wall: ACO 2025 corner photos (aco:60679) Dunlop curve; kerb evidence passerelle_curve1',
    905: 'tyre wall: onboard K25 (dm:x9letie) 14-19.5 s, onboard T26 (dm:xafj4ji) 14-19.5 s, onboard N23 (dm:x8lqncl) 52-57.5 s (yellow/blue tyre walls round the chicane gravel up to the Dunlop bridge)',
    1030: 'tyre wall: onboard K25 (dm:x9letie) / onboard T26 (dm:xafj4ji) 17-19.5 s (yellow/blue walls beside the Dunlop bridge)',
    1240: 'tyre wall: onboard N23 (dm:x8lqncl) 58.5-61.5 s (yellow/blue tyre walls at the far edges of the Esses gravel)',
    1410: 'armco: LiDAR h 0.66 only (far side of the Esses run-off, too far to resolve on the onboards)',
    1520: 'armco: LiDAR h 0.66 only',
    1566: 'wall + fence: LiDAR h 1.2 with a fence line; not resolved on the onboards (kept)',
    1782: 'armco: LiDAR h 0.76 (rail height); not resolved on the onboards',
    1988: 'armco (was wall): ACO 2025 corner photos (aco:60679) Tertre Rouge (double-rail armco beyond the blue/yellow paint)',
    2060: 'race-week screen-covered barrier flush with the circuit edge (sarthe_raceday.json, 2025 onboard); typed wall',
    2200: 'permanent 2-3-rail armco on the public road, all epochs (sarthe_raceday.json); position on the 2025 rail line + LiDAR rail returns',
    2360: 'permanent 2-3-rail armco on the public road, all epochs (sarthe_raceday.json); position on the 2025 rail line + LiDAR rail returns',
    2500: 'permanent 2-3-rail armco on the public road, all epochs (sarthe_raceday.json); position on the 2025 rail line + LiDAR rail returns',
    3540: 'permanent 2-3-rail armco on the public road, all epochs (sarthe_raceday.json); position on the 2025 rail line + LiDAR rail returns; lay-by entrances closed in line',
    3700: 'permanent 2-3-rail armco on the public road, all epochs (sarthe_raceday.json); position on the 2025 rail line + LiDAR rail returns',
    3876: 'wall: onboard N23 (dm:x8lqncl) 104-108 s, onboard F24 (dm:x90fnhk) 33.5-37.5 s (white walls with BOSCH boards both sides of the Daytona approach); LiDAR h 1.2',
    4045: 'armco (was tires): ACO 2025 corner photos (aco:60679) Daytona chicane (double-rail armco with catch fence); onboard F24 (dm:x90fnhk) 35.5-38.5 s (low barrier with BOSCH boards round the run-off)',
    4240: 'wall: LiDAR h 1.27 only',
    4300: 'permanent 2-3-rail armco on the public road, all epochs (sarthe_raceday.json); position on the 2025 rail line + LiDAR rail returns',
    5965: 'armco (was tires): ACO 2025 corner photos (aco:60679) Michelin chicane (armco with Michelin boards); onboard F24 (dm:x90fnhk) 60-66 s, onboard N23 (dm:x8lqncl) 136-143 s (grey rails round the chicane)',
    6280: 'permanent 2-3-rail armco on the public road, all epochs (sarthe_raceday.json); position on the 2025 rail line + LiDAR rail returns',
    7690: 'armco: onboard N23 (dm:x8lqncl) 160-164 s, onboard F24 (dm:x90fnhk) 86-90 s, onboard K25 (dm:x9letie) 114-118 s: sand run-off straight ahead and on the left, armco across its far side with a spectator bank; no open escape road; the D338 left armco ends at a red/white element at the turn-in',
    7830: 'permanent 2-3-rail armco on the public road, all epochs (sarthe_raceday.json); position on the 2025 rail line + LiDAR rail returns',
    9590: 'armco: onboard N23 (dm:x8lqncl) 192-201 s, onboard F24 (dm:x90fnhk) 115-123 s, onboard T26 (dm:xafj4ji) 141-149 s, ACO 2025 corner photos (aco:60679) Indianapolis: low barrier carrying Goodyear boards beyond the blue run-off (boards hide the rail; armco kept); Arnage: armco with chevrons (sarthe_raceday.json)',
    10215: 'permanent 2-3-rail armco on the public road, all epochs (sarthe_raceday.json); position on the 2025 rail line + LiDAR rail returns',
    11420: 'armco: LiDAR h 0.75; onboard K25 (dm:x9letie) 172-176 s, onboard T26 (dm:xafj4ji) 171-175 s (grey armco on the left at the Porsche-curves entry)',
    11600: 'tires: LiDAR h 1.2 at the end of the run-off; not resolved on the onboards (kept)',
    11860: 'armco + catch fence (was wall): onboard K25 (dm:x9letie) 181-186 s, onboard N23 (dm:x8lqncl) 238-240 s (grey double-rail armco with fence posts on the left through the Porsche curves); ACO 2025 corner photos (aco:60679) Porsche curves',
    12450: 'wall: ACO 2025 corner photos (aco:60679) karting esses (advertising boards on a low wall); LiDAR h 1.1',
    12830: 'wall: MMA advertising wall, onboard K25 (dm:x9letie) 196-200 s, onboard T26 (dm:xafj4ji) 193-194 s (kerb evidence mb_straight)',
    13230: 'tires: onboard N23 (dm:x8lqncl) 258-259 s, onboard K25 (dm:x9letie) 202-203 s (yellow/blue tyre wall in the Ford chicane)',
    13550: 'wall + fence: onboard K25 (dm:x9letie) 204-205 s, onboard N23 (dm:x8lqncl) 261-262 s, onboard T26 (dm:xafj4ji) 198-199 s (Motul-board walls); ACO 2025 corner photos (aco:60679) Ford/Motul (concrete wall with catch fence)',
}
