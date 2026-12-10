"""Hand table for anchors/sarthe_runoff_inventory.json (built by `python sarthe_runoff_seed.py build`).

One entry per zone: side, s0, s1 (whole lap metres; zones tile each side), bands from the kerb's outer edge (or the
white line) outward as (class, out). class: 'paved' | 'gravel' | 'grass' | a paint ('white', 'red', 'yellow',
'green', 'blue', 'lightBlue': paved with that paint). out:
  'wall'                          to the barrier
  {'fix': x | [[s, e], ...]}      drawn by hand, not measured
  x | [[s, e], ...] | {'g': ..., 'w': 0.75, 'sm': 3, 'med': 11, 'use': '2025'}
                                  measured: per 0.5 m row, the colour step (2025 RGB + NDVI; 2022 RGB as the check)
                                  that best splits the profile within g +- w into two segments; median (med rows)
                                  and Gaussian (sm rows) smoothed, thinned to 0.08 m. The build prints, per boundary,
                                  how often an edge was found and how closely 2022 agrees.
checked: what the zone was checked against. notes: what was seen.
"""

C25 = '2025+2022 strips by eye'

CK = '2025+2022 strips by eye; LiDAR object height'
CKR = '2025+2022 strips by eye; 2025 NDVI step; raceday Q1 (public-road cross-section)'
CKM = '2025+2022 strips by eye; raceday Q2 (mouths closed in race configuration)'
SH = {'g': 'reach', 'w': 1.5, 'feat': ('ndvi', 'veg'), 'use': 'agree', 'mask': True, 'sm': 50, 'med': 201, 'rmin': 1.5, 'rmax': 5.5, 'rmed': 201}
NOTE_SH = ('Public road: paved shoulder outside the rive line (paved run-off, owner decision), measured on the 2025 '
           'NDVI step (asphalt -0.2, dry verge ~0), then the verge to the armco.')
NOTE_MOUTH = ('Junction mouth, closed in race configuration (raceday Q2): its asphalt is run-off up to the removable '
              'barrier set in line with the armco; the side road beyond is not modelled.')


NOTE_D140L = ('D140 (Route du Golf), pine forest: paved shoulder ~2.1-3.1 m beyond the rive line (bluish asphalt, both '
              'flights; ends in a straight edge in the LiDAR intensity), then a sandy, needle-covered verge under the pines '
              'to the armco. Unpaved forest tracks leave at ~8545, 9145 and 9365 (closed by the armco; not modelled as mouths).')
NOTE_D140L_C = 'Dense canopy: edge from the LiDAR ground intensity step (2025 shadowed, NDVI step overshoots onto the sand strip).'


def shoulder(side, s0, s1, sh=None, notes=None, checked=None):
    d = dict(SH); d.update(sh or {})
    return dict(side=side, s0=s0, s1=s1, road=True, bands=[('paved', d), ('grass', 'wall')],
                checked=checked or CKR, notes=(NOTE_SH + (' ' + notes if notes else '')))


def mouth(side, s0, s1, notes=None, checked=None):
    return dict(side=side, s0=s0, s1=s1, bands=[('paved', 'wall')], checked=checked or CKM,
                notes=NOTE_MOUTH + (' ' + notes if notes else ''))

HAND = [
    # ---------------------------------------------------------------- L: pit straight, Dunlop curve, Dunlop chicane
    dict(side='L', s0=0, s1=300, bands=[('paved', 'wall')], checked=CK,
         notes='Pit straight, grandstand side: light concrete-coloured asphalt from the white line to the wall at ~4.3 m.'),
    dict(side='L', s0=300, s1=352, bands=[('paved', 'wall')], checked=CK,
         notes='Start of the Dunlop curve: the wall turns away (4.5 -> 8 m); asphalt from the kerb to the wall.'),
    dict(side='L', s0=352, s1=390, bands=[('paved', {'lo': 2.4, 'hi': 5.0}), ('gravel', 'wall')], checked=CK,
         notes='2025: dark asphalt strip beyond the kerb (2022: green paint), then the Dunlop gravel trap.'),
    dict(side='L', s0=390, s1=722, bands=[('green', {'lo': 2.4, 'hi': 4.2}), ('gravel', 'wall')], checked=CK,
         notes='Dunlop curve: green strip beyond the long white/blue kerb, then the gravel trap to the tyre wall '
               '(30-70 m out). Both flights.'),
    dict(side='L', s0=722, s1=908, bands=[('paved', {'lo': 2.4, 'hi': 4.2}), ('gravel', 'wall')], checked=CK,
         notes='2025: the green strip is resurfaced dark (2022: green), then the gravel trap.'),
    dict(side='L', s0=908, s1=1012, bands=[('green', {'lo': 2.4, 'hi': 4.2}), ('paved', {'lo': 'prev', 'hi': 12.5}),
                                            ('gravel', 'wall')], checked=CK,
         notes='Dunlop chicane entry, outside: green strip, a dark asphalt run-off (~10.9 m), the gravel trap.'),
    dict(side='L', s0=1012, s1=1076, bands=[('green', {'lo': 2.4, 'hi': 4.2}), ('paved', 'wall')], checked=CK,
         notes='Dunlop chicane exit: green strip then asphalt (junction with the Bugatti circuit) to the barrier; the '
               'Passerelle Goodyear at 1041-1047.'),
    dict(side='L', s0=1076, s1=1095, bands=[('paved', {'lo': 1.0, 'hi': 13.0, 'split': ('#=.', ',:')}), ('grass', 'wall')],
         checked=CK, notes='End of the Bugatti junction asphalt (diagonal), then dry grass. At 1076-1084 the junction '
                           'asphalt (to 13 m) runs on behind the tyre wall (10.3-11.5 m, barrier inventory).'),
    dict(side='L', s0=1095, s1=1228, bands=[('grass', 'wall')], checked=CK + '; NDVI',
         notes='Dry grass (NDVI -0.05, July in both flights) from the white/blue kerb to the barrier at 12-15 m.'),
    dict(side='L', s0=1228, s1=1246, bands=[('grass', {'fix': [[1228, 22.0], [1238, 14.0], [1245.5, 5.0]]}), ('gravel', 'wall')],
         checked=CK, notes='Grass giving way diagonally to the gravel trap (drawn by hand).'),
    dict(side='L', s0=1246, s1=1403, bands=[('paved', {'g': 4.8, 'w': 1.0}), ('gravel', 'wall')], checked=CK + '; NDVI',
         notes='Asphalt strip (~4.8 m), then the gravel trap to the tyre wall 30-45 m out. The gravel ends square at ~1403.'),
    dict(side='L', s0=1403, s1=1640, bands=[('grass', 'wall')], checked=CK + '; NDVI',
         notes='Dry grass from the edge (NDVI -0.03..-0.06, not asphalt) to the barrier (beyond 30 m; 5-10 m from 1560 '
               'where the Bugatti circuit runs behind it).'),
    dict(side='L', s0=1640, s1=1912, bands=[('grass', 'wall')], checked=CK + '; NDVI',
         notes='Esses to Tertre Rouge, left: dry grass (NDVI -0.06..-0.09) from the kerb to the armco at ~4.5 m '
               '(LiDAR 1.1 m); a service road runs behind it.'),
    dict(side='L', s0=1912, s1=1918, bands=[('lightBlue', {'lo': 3.0, 'hi': 6.5, 'split': ('bB', '#=.')}),
                                            ('paved', {'fix': 15.0}), ('gravel', 'wall')], checked=CK,
         notes='Tertre Rouge outside: start of the light-blue band. The asphalt edge (15 m, drawn) lies behind the '
               'end of the armco coming in diagonally (11-12.5 m, barrier inventory).'),
    dict(side='L', s0=1918, s1=2040, bands=[('lightBlue', {'lo': 3.0, 'hi': 6.5, 'split': ('bB', '#=.')}),
                                            ('paved', {'lo': 'prev', 'hi': 9.0, 'split': ('#=.', 'yY:')}),
                                            ('yellow', {'lo': 'prev', 'hi': 12.5, 'split': ('yY:', '#=.')}),
                                            ('paved', {'lo': [[1918, 12.5], [2020, 12.5], [2030, 10.5]], 'hi': 17.5, 'split': ('#=.', ':')}),
                                            ('gravel', 'wall')], checked=CK,
         notes='Tertre Rouge outside: white/blue kerb, light-blue band (dark blue outer edge), asphalt, yellow band, '
               'asphalt, then gravel to the barrier of the D338 from Le Mans. Both flights.'),
    dict(side='L', s0=2040, s1=2240, bands=[('paved', 'wall')], checked=CK + '; raceday Q2 (Tertre Rouge mouth)',
         notes='Tertre Rouge exit / mouth of the public D338 from Le Mans (guide A bridge 2132-2237). Race week: a '
               'continuous screened barrier along the circuit left edge to ~2200 (2025 onboard), so only the asphalt '
               'up to that barrier is run-off; the D338 branch beyond it (21-26 m out) is not. The out-of-season closure '
               'fence on the track surface (2090-2130) and the bridge deck over the Chemin aux Boeufs (2085-2102) are '
               'not modelled.'),
    # ---------------------------------------------------------------- R
    dict(side='R', s0=0, s1=390, bands=[('paved', 'wall')], checked=CK,
         notes='Pit straight, pit side: asphalt from the white line to the pit wall (~1 m).'),
    dict(side='R', s0=390, s1=466, bands=[('paved', 'wall')], checked=CK,
         notes='Pit exit lane alongside (hatched chevrons, lane lines) up to its wall (13-17 m).'),
    dict(side='R', s0=466, s1=568, bands=[('paved', {'g': [[466, 9.0], [490, 6.5], [515, 4.7], [521, 5.8], [568, 5.8]], 'w': 0.75}),
                                          ('gravel', {'g': [[466, 9.0], [480, 10.5], [500, 11.3], [568, 11.5]], 'w': 0.75}),
                                          ('paved', 'wall')], checked=CK,
         notes='Gravel island between the pit exit lane and the outer lane (tip at ~466); 2025 a white/blue kerb and '
               'asphalt on its inner side (2022: green strip at 520-560). The separation ends at 565-572.'),
    dict(side='R', s0=568, s1=804, bands=[('paved', {'lo': 2.2, 'hi': 4.5}), ('gravel', {'lo': 7.5, 'hi': 10.0}),
                                          ('paved', 'wall')], checked=CK,
         notes='Dunlop curve, inside: 2025 a dark asphalt strip beyond the white/blue kerb (2022: green paint), a gravel '
               'strip to the white line at ~8.8 m, then the asphalt lane inside the wall (~14 m).'),
    dict(side='R', s0=804, s1=833, bands=[('paved', 'wall')], checked=CK,
         notes='Asphalt from the kerb to the wall; the wall turns away at ~830.'),
    dict(side='R', s0=833, s1=845, bands=[('paved', {'g': [[835, 5.88], [840, 5.88], [845, 5.62], [850, 4.12]], 'w': 1.0, 'split': ('#=.', 'bB')}),
                                          ('lightBlue', {'g': [[835, 9.38], [840, 10.88], [845, 10.12], [850, 8.62]], 'w': 1.0, 'split': ('bB', '#=.')}),
                                          ('paved', 'wall')], checked=CK,
         notes='Dunlop chicane entry, outside: the light-blue band begins (2025 layout).'),
    dict(side='R', s0=845, s1=870, bands=[('paved', {'g': [[840, 5.88], [845, 5.62], [850, 4.12], [855, 3.88], [860, 4.62], [865, 5.38], [870, 6.12], [875, 6.88]], 'w': 1.0, 'split': ('#=.', 'bB')}),
                                          ('lightBlue', {'g': [[840, 10.88], [845, 10.12], [850, 8.62], [855, 8.38], [860, 9.12], [865, 9.88], [870, 10.62], [875, 11.38]], 'w': 1.0, 'split': ('bB', '#=.')}),
                                          ('paved', {'g': [[845, 13.62], [850, 11.88], [855, 11.88], [860, 12.38], [865, 13.12], [870, 13.88], [875, 14.62]], 'w': 1.0, 'split': ('#=.', 'yW')}),
                                          ('yellow', {'g': [[845, 16.88], [850, 15.12], [855, 15.12], [860, 15.62], [865, 16.38], [870, 17.12], [875, 17.88]], 'w': 1.0, 'split': ('yW', ':,')}),
                                          ('gravel', 'wall')], checked=CK,
         notes='Dunlop chicane, outside (2025 layout, reprofiled since 2022: in 2022 the light-blue band ran straight at '
               '4-7 m and the yellow band at 10-13 m): asphalt, a curved light-blue band, asphalt, a pale yellow band, '
               'the gravel trap to the tyre wall.'),
    dict(side='R', s0=870, s1=926, bands=[('green', {'lo': 1.8, 'hi': 4.5, 'split': ('G', '#=.')}),
                                          ('paved', {'g': [[865, 5.38], [870, 6.12], [875, 6.88], [880, 7.62], [885, 8.12], [890, 8.88], [895, 9.12], [900, 8.88], [905, 8.62], [910, 7.88], [915, 6.62], [920, 5.38], [926, 2.4]], 'w': 1.0, 'split': ('#=.', 'bB')}),
                                          ('lightBlue', {'g': [[865, 9.88], [870, 10.62], [875, 11.38], [880, 12.38], [885, 12.62], [890, 13.38], [895, 13.62], [900, 13.62], [905, 13.38], [910, 12.88], [915, 11.88], [920, 11.38], [925, 8.88], [930, 7.12]], 'w': 1.0, 'split': ('bB', '#=.')}),
                                          ('paved', {'g': [[865, 13.12], [870, 13.88], [875, 14.62], [880, 15.38], [885, 16.12], [890, 16.62], [895, 16.88], [900, 16.88], [905, 16.62], [910, 16.38], [915, 15.88], [920, 15.12], [925, 12.12], [930, 10.38]], 'w': 1.0, 'split': ('#=.', 'yW')}),
                                          ('yellow', {'g': [[865, 16.38], [870, 17.12], [875, 17.88], [880, 18.38], [885, 18.12], [890, 18.38], [895, 18.38], [900, 18.38], [905, 18.38], [910, 18.12], [915, 17.88], [920, 16.88], [925, 14.38], [930, 13.38]], 'w': 1.0, 'split': ('yW', ':,')}),
                                          ('gravel', 'wall')], checked=CK,
         notes='Dunlop chicane, outside (2025 layout): a green strip beyond the kerb, asphalt, the light-blue band, '
               'asphalt, the yellow band, gravel.'),
    dict(side='R', s0=926, s1=975, bands=[('lightBlue', {'g': [[920, 11.38], [925, 8.88], [930, 7.12], [935, 6.62], [940, 5.88], [945, 5.12], [950, 4.62], [955, 3.88], [960, 3.38], [965, 2.62], [970, 1.88], [975, 1.2]], 'w': 1.0, 'split': ('bB', '#=.')}),
                                          ('paved', {'g': [[920, 15.12], [925, 12.12], [930, 10.38], [935, 9.88], [940, 9.12], [945, 8.38], [950, 7.88], [955, 7.12], [960, 6.5], [965, 5.8], [970, 5.12], [975, 4.62], [980, 3.88]], 'w': 1.0, 'split': ('#=.', 'yW')}),
                                          ('yellow', {'g': [[920, 16.88], [925, 14.38], [930, 13.38], [935, 13.12], [940, 12.38], [945, 11.62], [950, 11.12], [955, 10.38], [960, 9.7], [965, 9.0], [970, 8.38], [975, 7.88], [980, 7.12]], 'w': 1.0, 'split': ('yW', ':,')}),
                                          ('gravel', 'wall')], checked=CK,
         notes='Dunlop chicane middle, outside (2025): the light-blue band from the edge, asphalt, yellow, gravel.'),
    dict(side='R', s0=975, s1=1008, bands=[('paved', {'g': [[970, 5.12], [975, 4.62], [980, 3.88], [985, 3.38], [990, 2.62], [995, 2.12], [1000, 1.38], [1005, 0.88], [1010, 0.5]], 'w': 1.0, 'split': ('#=.', 'yW')}),
                                          ('yellow', {'g': [[970, 8.38], [975, 7.88], [980, 7.12], [985, 6.62], [990, 5.88], [995, 5.38], [1000, 4.38], [1005, 3.12], [1010, 3.12]], 'w': 1.0, 'split': ('yW', ':,')}),
                                          ('gravel', 'wall')], checked=CK,
         notes='Dunlop chicane exit, outside: asphalt narrowing, the yellow band, gravel.'),
    dict(side='R', s0=1008, s1=1035, bands=[('yellow', {'g': [[1005, 3.12], [1010, 3.12], [1015, 2.62], [1020, 2.12], [1025, 1.38], [1030, 0.88], [1035, 0.5]], 'w': 1.0, 'split': ('yW', ':,')}),
                                          ('gravel', 'wall')], checked=CK,
         notes='Dunlop chicane exit, outside: the yellow band from the edge, then gravel.'),
    dict(side='R', s0=1035, s1=1095, bands=[('paved', 'wall')], checked=CK,
         notes='Passerelle Goodyear (1041-1047) and the Bugatti circuit junction: asphalt to the barrier.'),
    dict(side='R', s0=1095, s1=1245, bands=[('grass', {'g': 3.6, 'w': 1.0}), ('gravel', 'wall')], checked=CK + '; NDVI',
         notes='A dry grass strip (NDVI -0.06) then the gravel trap to the tyre wall (curving out beyond 30 m).'),
    dict(side='R', s0=1245, s1=1311, bands=[('paved', {'g': [[1245, 0.5], [1260, 1.4], [1268, 2.3], [1272, 3.5], [1276, 5.0], [1280, 6.6], [1284, 8.7],
                                                             [1288, 10.7], [1292, 13.5], [1296, 17.0], [1300, 19.5], [1304, 22.0], [1308, 26.5], [1311, 28.5]], 'w': 1.0}),
                                            ('grass', 'wall')], checked=CK + '; NDVI',
         notes='The Bugatti circuit road joins the right edge: asphalt out to its edge line, then dry grass (NDVI -0.04).'),
    dict(side='R', s0=1311, s1=1335, bands=[('paved', {'fix': 2.0}),
                                            ('gravel', {'fix': [[1311, 2.0], [1316, 9.5], [1320, 12.3], [1324, 16.0], [1328, 19.3], [1332, 22.5], [1334.5, 24.5]]}),
                                            ('paved', {'fix': [[1311, 28.5], [1320, 33.0], [1334.5, 40.0]]}),
                                            ('grass', 'wall')], checked=CK + ' (char map, drawn by hand)',
         notes='The Bugatti road runs off diagonally: a 2 m asphalt edge strip, a gravel wedge, the road, dry grass beyond.'),
    dict(side='R', s0=1335, s1=1402, bands=[('grass', {'g': 3.7, 'w': 1.0}), ('gravel', 'wall')], checked=CK + '; NDVI',
         notes='Dry grass strip, gravel trap.'),
    dict(side='R', s0=1402, s1=1450, bands=[('grass', {'g': 5.4, 'w': 1.0}), ('gravel', 'wall')], checked=CK + '; NDVI',
         notes='Dry grass strip, gravel; the Bugatti circuit runs 15-30 m out behind its barrier.'),
    dict(side='R', s0=1450, s1=1645, bands=[('paved', {'g': 5.0, 'w': 1.0}), ('gravel', 'wall')], checked=CK + '; NDVI',
         notes='Asphalt strip (NDVI -0.2) to ~5 m, then gravel.'),
    dict(side='R', s0=1645, s1=1840, bands=[('grass', 'wall')], checked=CK + '; NDVI',
         notes='Esses, right: dry grass (NDVI -0.02..-0.05) from the kerb to the armco at ~5 m; service road behind it.'),
    dict(side='R', s0=1840, s1=1868, bands=[('lightBlue', {'g': 4.4, 'w': 0.75}), ('paved', 'wall')],
         checked=CK, notes='Tertre Rouge inside: light-blue band, then asphalt out to the armco (10-15 m).'),
    dict(side='R', s0=1868, s1=1965, bands=[('lightBlue', {'g': 4.4, 'w': 0.75}),
                                            ('paved', {'lo': 'prev', 'hi': 9.0, 'split': ('#=.', 'yY:')}),
                                            ('yellow', {'lo': 'prev', 'hi': 12.5, 'split': ('yY:', '#=.')}),
                                            ('paved', 'wall')], checked=CK,
         notes='Tertre Rouge inside: light-blue band, asphalt, yellow band, asphalt to the armco (curving out to ~22 m).'),
    dict(side='R', s0=1965, s1=2000, bands=[('lightBlue', {'g': [[1965, 4.4], [1980, 4.2], [1995, 3.0], [2000, 1.5]], 'w': 0.75}), ('paved', 'wall')],
         checked=CK, notes='Tertre Rouge exit inside: light-blue band ending, asphalt to the armco.'),
    dict(side='R', s0=2000, s1=2050, bands=[('paved', 'wall')], checked=CK, notes='Asphalt to the armco (~5-8 m).'),
    dict(side='R', s0=2050, s1=2135, bands=[('paved', {'g': 4.5, 'w': 1.0}), ('grass', 'wall')], checked=CK,
         notes='Tertre Rouge exit, right: asphalt to the armco at ~4.6 m; a road runs behind it.'),
    mouth('R', 2135, 2152, notes='Road from the Tertre Rouge roundabout.'),
    dict(side='R', s0=2152, s1=2245, bands=[('paved', {'g': 4.0, 'w': 1.0}), ('grass', 'wall')], checked=CK,
         notes='Merge onto the D338: asphalt to the armco at 3.5-4.5 m; a dirt strip and grass behind it. At 2160-2185 '
               'the asphalt (4.5 m) runs ~0.7 m behind the rail line (barrier inventory 3.6-3.8 m).'),
    # ---------------------------------------------------------------- D338 Hunaudieres, first part
    shoulder('R', 2245, 2700),
    mouth('R', 2700, 2756, notes='Exit slip road diverging to the right.'),
    shoulder('R', 2756, 2868),
    mouth('R', 2868, 2888, notes='Side road.'),
    shoulder('R', 2888, 3013, notes='From ~2960 the asphalt widens into the gore of the slip road (4.9 m at 3010); the '
                                    'armco rail line stays at 3.5-3.6 m (barrier inventory), so the widening lies behind it.'),
    mouth('R', 3013, 3062, notes='Entry slip road merging from the right.'),
    shoulder('R', 3062, 3343, notes='3062-3110: the merge taper of the slip road (5.4 -> 4.3 m) lies behind the armco '
                                    '(rail line 3.7-3.9 m, barrier inventory). Further on the measured asphalt edge is '
                                    '0.3-0.4 m beyond the rail line: the asphalt runs under the rail.'),
    mouth('R', 3343, 3353, notes='Field access.'),
    shoulder('R', 3353, 3650),
    shoulder('R', 3650, 3700, sh={'g': 3.9, 'w': 1.0}, notes='Under tree canopy in both flights: the edge carried over from both sides.'),
    mouth('R', 3700, 3760, notes='Driveways to the houses / restaurant beside the road (asphalt behind the shoulder).'),
    shoulder('R', 3760, 3838),
    mouth('R', 3838, 3892, notes='Crossing road (planform bridge 3838-3892).'),
    shoulder('R', 3892, 4060),
    dict(side='R', s0=4060, s1=4185, bands=[('paved', {'g': 10.4, 'w': 1.0}), ('gravel', 'wall')], checked=CK,
         notes='Daytona chicane entry, right: a wide asphalt run-off (~10.4 m), then the gravel trap to the barrier. '
               'At 4060-4078 the barrier (end of the wall at ~5 m, then the armco swinging out; barrier inventory) is '
               'still inside the run-off edge: the asphalt there lies behind it.'),
    dict(side='R', s0=4185, s1=4245, bands=[('paved', 'wall')], checked=CK,
         notes='Daytona chicane, right: asphalt out to the armco at ~10 m.'),
    shoulder('R', 4245, 4333),
    mouth('R', 4333, 4408, notes='Merge after the Daytona chicane (planform bridge 4333-4408).'),
    dict(side='L', s0=2240, s1=2390, road=True, bands=[('paved', 'wall')],
         checked='2025+2022 strips by eye (canopy); barrier inventory armco line 0.8-1.2 m (rail line + LiDAR rail returns)',
         notes='Public road under a row of trees: the canopy hides the shoulder in both flights (LiDAR top surface is '
               'the canopy). The armco stands only 0.8-1.2 m beyond the rive line (barrier inventory), as in the next '
               'zone (L2390: asphalt edge 1.4-1.6 m measured, armco 1.3-1.7 m), so the paved shoulder runs to the armco '
               'with no verge.'),
    shoulder('L', 2390, 2865),
    mouth('L', 2865, 2888, notes='Side road.'),
    shoulder('L', 2888, 3700, notes='3530-3690: 4-lane section, the rive line 1.2 m further out and the shoulder narrower; '
                                    'houses beside the road at 3540-3700.'),
    mouth('L', 3700, 3835, notes='Paved forecourt of the buildings beside the road (restaurant), to the fence.'),
    mouth('L', 3835, 3888, notes='Crossing road (planform bridge 3835-3888).'),
    shoulder('L', 3888, 4026),
    mouth('L', 4026, 4075, notes='The public D338 bypass of the Daytona chicane leaves here (planform bridge 4026-4070).'),
    dict(side='L', s0=4075, s1=4200, bands=[('paved', {'g': 10.5, 'w': 1.0}),
                                            ('gravel', {'fix': [[4075, 18.0], [4080, 27.0], [4085, 35.4], [4090, 38.3], [4145, 37.9],
                                                                [4150, 37.4], [4155, 36.6], [4160, 34.5], [4165, 31.1], [4170, 27.6],
                                                                [4175, 24.4], [4180, 21.6], [4185, 18.4], [4190, 15.9], [4195, 12.4], [4199.5, 10.5]]}),
                                            ('paved', 'wall')], checked=CK + ' (gravel edge from the char map)',
         notes='Daytona chicane, left: asphalt run-off (~10.5 m, white markings), the gravel trap, then the bypass road '
               '(closed in race configuration) diagonally beyond it.'),
    mouth('L', 4200, 4270, notes='The bypass rejoins at the chicane exit (planform bridge 4216-4270; a trailer parked in 2025).'),
    shoulder('L', 4270, 4333),
    mouth('L', 4333, 4418, notes='Merge after the Daytona chicane (planform bridge 4333-4418), hatched.'),
    # ---------------------------------------------------------------- D338, Daytona chicane to Michelin chicane
    shoulder('L', 4418, 4525),
    mouth('L', 4525, 4592, notes='D92 crossroads (in the ACO closure list).'),
    shoulder('L', 4592, 4746),
    mouth('L', 4746, 4818, notes='Side road (planform bridge 4746-4818).'),
    shoulder('L', 4818, 5410),
    mouth('L', 5410, 5432, notes='Side road / access.'),
    shoulder('L', 5432, 6000),
    shoulder('R', 4408, 4500),
    mouth('R', 4500, 4590, notes='D92 crossroads (in the ACO closure list) and accesses beside it.'),
    shoulder('R', 4590, 4750),
    mouth('R', 4750, 4815, notes='Side road (planform bridge 4750-4815).'),
    shoulder('R', 4815, 5040),
    mouth('R', 5040, 5056, notes='Access.'),
    shoulder('R', 5056, 6005),
    # ---------------------------------------------------------------- Michelin chicane
    dict(side='L', s0=6000, s1=6145, bands=[('paved', {'lo': 3.0, 'hi': 11.0, 'split': ('#=.', ':,')}), ('gravel', 'wall')],
         checked=CK, notes='Michelin chicane entry, left: asphalt run-off (~5-7.5 m), gravel trap to the tyre wall (15-30 m).'),
    dict(side='L', s0=6145, s1=6250, bands=[('paved', {'lo': 6.0, 'hi': 13.0, 'split': ('#=.', ':,'), 'use': '2022', 'sm': 6, 'med': 21}),
                                            ('gravel', 'wall')],
         checked=CK + '; 2022 edge (2025: sand spread over the asphalt)',
         notes='Michelin chicane, left: asphalt run-off (~10 m), gravel trap to the barrier. In 2025 sand from the trap '
               'lies over the outer part of the asphalt in patches; the edge is taken from 2022, where it is clean.'),
    mouth('L', 6250, 6296, notes='Michelin chicane exit: junction on the left (planform: road section from 6280).'),
    mouth('R', 6005, 6045, notes='The public D338 bypass of the Michelin chicane leaves here.'),
    dict(side='R', s0=6045, s1=6175, bands=[('paved', {'g': 10.2, 'w': 1.0}),
                                            ('gravel', {'fix': [[6045, 10.2], [6048, 20.0], [6052, 30.0], [6055, 36.0], [6140, 36.0],
                                                                [6145, 33.0], [6155, 26.0], [6165, 18.0], [6174.5, 10.2]]}),
                                            ('paved', 'wall')], checked=CK + ' (gravel edge drawn from the photo and LiDAR)',
         notes='Michelin chicane, right: asphalt run-off (~10 m), the gravel trap, the bypass road (closed in race '
               'configuration) beyond it.'),
    mouth('R', 6175, 6250, notes='The bypass rejoins at the chicane exit (planform bridge 6200-6250).'),
    # ---------------------------------------------------------------- D338, Michelin to Mulsanne
    shoulder('L', 6296, 6437),
    mouth('L', 6437, 6512, notes='Side road (planform bridge 6438-6512): in March 2025 already closed by an orange removable '
                                 'armco section in line with the permanent armco (raceday Q2), so set back ~3-4 m from the rive line.'),
    shoulder('L', 6512, 7590),
    shoulder('R', 6250, 6630),
    mouth('R', 6630, 6652, notes='Side road.'),
    shoulder('R', 6652, 7600),
    dict(side='R', s0=7600, s1=7900, bands=[('paved', 'wall')], checked=CK,
         notes='Mulsanne corner inside and the D140 start: asphalt run-off to the barrier (~9.5 m, then ~5 m along the '
               'paddock/parking area). 2022 shows a dark structure at 7690-7750 (5-10 m) that is gone in 2025.'),
    # ---------------------------------------------------------------- Mulsanne corner, outside
    dict(side='L', s0=7590, s1=7650, bands=[('paved', 'wall')], checked=CK + '; raceday Q2 (Mulsanne)',
         notes='Mulsanne: the straight-on D338 stub to the Mulsanne roundabout is an escape road inside the closed area '
               '(raceday Q2): asphalt (the far carriageway beyond the hatched median) out to the armco on the stub\'s outer road '
               'edge (barrier inventory: e 5 at 7590, 8.6 at 7600, 25 at 7650; ortho rail line + Jan 2024 LiDAR rail '
               'returns under the pines). The old e=5 line ran through this asphalt and is gone.'),
    dict(side='L', s0=7650, s1=7722, bands=[('paved', {'g': [[7650, 3.9], [7660, 3.4], [7670, 2.6], [7680, 2.1], [7690, 2.2], [7700, 2.2], [7710, 1.9], [7721.5, 2.3]], 'w': 0.75}),
                                            ('gravel', {'g': [[7650, 5.5], [7655, 8.4], [7660, 9.6], [7665, 11.1], [7670, 12.1], [7675, 13.1], [7680, 14.1], [7685, 14.9],
                                                              [7690, 15.6], [7695, 15.4], [7700, 14.6], [7705, 13.9], [7710, 13.4], [7715, 11.4], [7721.5, 6.4]], 'w': 1.0}),
                                            ('paved', 'wall')], checked=CK + '; 2022 top-down crop; raceday Q2 (Mulsanne); barrier inventory',
         notes='Mulsanne escape road: a gravel island (teardrop, 2-15.6 m) in the D338 stub between the circuit '
               'carriageway and the one to the Mulsanne roundabout, asphalt around it (2022 top-down crop, 2025 strips). '
               'The first barrier is the armco along the stub\'s outer road edge (barrier inventory: e 25 at 7650, 36.5 at '
               '7687, 44 at 7701, ~51 at 7706, then the far-side line at ~50); the bands run to it. LiDAR (Jan 2024) has '
               'rail returns on that line to ~7664 and none on the open verge 7664-7706 (kept there as a race-week '
               'barrier, unconfirmed; race-week onboards: sand run-off straight ahead and on the left, armco across its '
               'far side).'),
    dict(side='L', s0=7722, s1=7736, bands=[('paved', 'wall')], checked=CK, notes='Mulsanne: junction asphalt.'),
    dict(side='L', s0=7736, s1=7747, bands=[('paved', {'fix': [[7736, 10.0], [7739, 5.6], [7741, 3.1], [7743, 1.9], [7746.5, 1.0]]}),
                                            ('green', {'fix': [[7736, 10.5], [7737, 12.1], [7739, 13.1], [7741, 11.9], [7743, 7.6], [7745, 3.9], [7746.5, 1.2]]}),
                                            ('paved', 'wall')], checked=CK + ' (char map)',
         notes='Mulsanne: a green-painted triangle in the junction asphalt (both flights).'),
    dict(side='L', s0=7747, s1=7812, bands=[('paved', {'fix': [[7747, 36.0], [7750, 34.4], [7755, 17.6], [7760, 8.1], [7765, 3.9], [7770, 3.1], [7775, 2.0], [7785, 1.5], [7811.5, 1.0]]}),
                                            ('gravel', {'fix': [[7747, 40.0], [7755, 47.4], [7760, 49.4], [7765, 48.4], [7770, 45.6], [7775, 40.9], [7780, 36.6],
                                                                [7785, 32.4], [7790, 28.4], [7795, 25.4], [7800, 20.6], [7805, 16.4], [7811.5, 12.0]]}),
                                            ('paved', 'wall')], checked=CK + ' (char map; LiDAR barrier line)',
         notes='Mulsanne outside: the gravel trap (light, neutral gravel in 2025), junction asphalt below its diagonal '
               'lower edge, the road south (planform bridge 7739-7797, closed in race configuration) beyond it.'),
    dict(side='L', s0=7812, s1=7848, bands=[('paved', 'wall')], checked=CK, notes='Mulsanne exit: asphalt to the barrier at ~5 m.'),
    mouth('L', 7848, 7882, notes='Junction at the Mulsanne exit (D140).'),
    # ---------------------------------------------------------------- D140 (Route du Golf), Mulsanne to Indianapolis
    shoulder('L', 7882, 7945, sh={'g': 2.5, 'w': 1.0},
             notes='D140 start: the armco runs at ~5 m and closes in towards the edge.'),
    dict(side='L', s0=7945, s1=8218, bands=[('paved', 'wall')], checked=CK + '; raceday Q1',
         notes='D140 after Mulsanne: the armco stands right at the rive line (~0.3-0.5 m, LiDAR and its shadow in both '
               'flights), so there is no run-off; a dry sandy area with catch-fence posts lies behind it.'),
    # D140 left shoulder, split by what the evidence supports (Jan 2024 LiDAR ground intensity under the canopy, 20 m
    # windows: lane asphalt ~85, shoulder 170-240, sandy verge 300-650 raw; the right shoulder shows the same ~180).
    # Open and light-canopy stretches: photo (2025 NDVI step + 2022, 'agree') and LiDAR step agree within 0.1-0.5 m
    # (LiDAR bias changes sign along the road): the photo value stays. Dense canopy: 2025 is in shadow, the NDVI step
    # lands on the outer edge of a pale sand strip (2022 canopy gaps at 9265-9300 show the grey asphalt tone ending
    # at ~2.0-2.2 m, then the beige strip to ~3.3), the LiDAR step is 0.5-1.0 m inside it: fixed there.
    shoulder('L', 8218, 8880, sh={'g': 2.6, 'w': 1.0}, checked=CKR + '; LiDAR HD 2024 ground intensity step (agrees, +-0.4 m)',
             notes=NOTE_D140L),
    shoulder('L', 8880, 9040, sh={'fix': [[8880, 2.9], [8900, 2.65], [8920, 2.5], [8940, 2.45], [8960, 2.45], [8980, 2.55],
                                           [9000, 2.55], [9020, 2.7], [9040, 2.76]]},
             checked=CKR + '; LiDAR HD 2024 ground intensity step (dense canopy; fixed)', notes=NOTE_D140L + ' ' + NOTE_D140L_C),
    shoulder('L', 9040, 9170, sh={'g': 2.6, 'w': 1.0}, checked=CKR + '; LiDAR HD 2024 ground intensity step (agrees, +-0.3 m)',
             notes=NOTE_D140L),
    shoulder('L', 9170, 9350, sh={'fix': [[9170, 3.02], [9185, 2.55], [9200, 2.45], [9220, 2.35], [9240, 2.25], [9260, 2.4],
                                           [9280, 2.35], [9300, 2.2], [9320, 2.1], [9335, 2.4], [9350, 2.9]]},
             checked=CKR + '; LiDAR HD 2024 ground intensity step (dense canopy; fixed); 2022 canopy gaps at 9265-9305',
             notes=NOTE_D140L + ' ' + NOTE_D140L_C + ' Raceday Q1 (0.5-1 m, one forward camera at 9200-9400) is not '
                   'supported: the asphalt-like ground (intensity ~175, flat, same as the right shoulder) is >= 2.0 m wide '
                   'at every station, narrowest (~2.1 m) at 9300-9330.'),
    shoulder('L', 9350, 9600, sh={'g': 2.6, 'w': 1.0}, checked=CKR + '; LiDAR HD 2024 ground intensity step (resolved 9350-9440 and 9560-9600, +-0.3 m)',
             notes=NOTE_D140L + ' 9440-9560 is under dense pine canopy with a weak LiDAR intensity step (verge ~230-330 '
                   'against shoulder ~200-270, no consistent edge): unresolved, the photo value stays.'),
    shoulder('R', 7900, 9600,
             notes='D140 (Route du Golf), right: a reddish-grey paved shoulder ~2.2-2.7 m wide in both flights (raceday '
                   'Q1: ~2-3 m reddish paved), then a sandy, pinkish verge (NDVI -0.07) to the armco (4-5 m, set back '
                   'to ~11 m at 8900-9250). At 8090-8240 a widened lane (dashed line diverging to ~3 m) takes the '
                   'asphalt to ~5.4 m. A pale forest track crosses at ~9140-9155 (closed by race-day barriers; kept '
                   'as verge).'),
    # ---------------------------------------------------------------- Indianapolis
    dict(side='L', s0=9600, s1=9657, bands=[('paved', {'g': 2.7, 'w': 1.0, 'feat': ('ndvi', 'veg'), 'sm': 8, 'med': 21}), ('grass', 'wall')],
         checked=CK + '; NDVI',
         notes='Indianapolis approach, outside: asphalt to ~2.7 m, then a dry verge (NDVI -0.06..-0.1) to the armco and '
               'catch fence, which swing out from ~5 m to ~10 m.'),
    dict(side='L', s0=9657, s1=9663, bands=[('paved', {'fix': 1.9}), ('lightBlue', {'fix': 5.4}),
                                            ('blue', {'fix': [[9657, 6.0], [9660, 7.9], [9662.5, 8.4]]}), ('gravel', 'wall')],
         checked=CK + ' (char runs)', notes='Indianapolis: start of the painted run-off (straight edge across, both flights).'),
    dict(side='L', s0=9663, s1=9819, bands=[('paved', {'g': 1.75, 'w': 0.5}), ('lightBlue', {'g': 5.4, 'w': 0.6, 'use': '2025'}),
                                            ('blue', {'g': 8.45, 'w': 0.5}), ('yellow', {'g': 11.45, 'w': 0.5}), ('gravel', 'wall')],
         checked=CK + ' (char runs of both flights)',
         notes='Indianapolis, outside of the right kink: light-blue painted run-off (~1.75-5.4 m), a mid-blue band '
               '(to ~8.4 m), a pale-yellow band (~8.6-11.5 m), then the gravel trap to the barrier. 2022 has the same '
               'light-blue and yellow bands, but the outer part of the blue band (~6.2-8.4 m) is plain asphalt there '
               '(the mid-blue was painted after 2022); the light/mid blue split is taken from 2025.'),
    dict(side='L', s0=9819, s1=9825, bands=[('paved', {'fix': 1.7}), ('lightBlue', {'fix': [[9819, 5.4], [9822.5, 4.6], [9824.5, 1.7]]}),
                                            ('blue', {'fix': [[9819, 8.3], [9821, 7.7], [9822.5, 4.6], [9824.5, 1.7]]}), ('paved', 'wall')],
         checked=CK + ' (char runs)',
         notes='Indianapolis: the painted run-off ends on a diagonal at the service road crossing (asphalt).'),
    dict(side='L', s0=9825, s1=9967, bands=[('paved', {'g': 2.8, 'w': 1.0, 'feat': ('ndvi', 'veg'), 'sm': 8, 'med': 21}), ('grass', 'wall')],
         checked=CK + '; NDVI',
         notes='Indianapolis left-hander, inside: asphalt to ~2.8 m, then dry grass (NDVI ~0) to the armco at ~5-7 m.'),
    mouth('L', 9967, 10020, notes='Crossing of the D140 side road between Indianapolis and Arnage (planform bridge 9967-10020); '
                                 'stop lines across the mouth in both flights.'),
    dict(side='R', s0=9600, s1=9768, bands=[('paved', {'g': 2.1, 'w': 0.75, 'feat': ('ndvi', 'veg'), 'sm': 8, 'med': 21}), ('grass', 'wall')],
         checked=CK + '; NDVI',
         notes='Indianapolis, inside of the right kink: kerb, a narrow asphalt strip to ~2.1 m, then a wide mown grass '
               'area (dry, NDVI -0.06, mowing stripes in 2022) to the tree line; tree canopy over it at 9715-9765.'),
    dict(side='R', s0=9768, s1=9835, bands=[('paved', 'wall')], checked=CK,
         notes='Indianapolis: armco at ~2-3 m from the edge, a service area with cabins behind it.'),
    dict(side='R', s0=9835, s1=9860, bands=[('paved', {'g': 1.0, 'w': 0.5, 'use': '2025'}), ('blue', {'g': 7.3, 'w': 0.6, 'use': '2025'}), ('paved', 'wall')],
         checked=CK + ' (2025 only for the paint; 2022 asphalt)',
         notes='Indianapolis left-hander entry, outside: a mid-blue painted area (~1-7.3 m) on the asphalt mouth of the '
               'service road; new since 2022 (plain asphalt then). The tyre wall begins at ~9850, 25 m out.'),
    dict(side='R', s0=9860, s1=9928, bands=[('paved', {'g': 1.3, 'w': 0.5}), ('gravel', 'wall')],
         checked=CK + '; NDVI (-0.13)',
         notes='Indianapolis left-hander, outside: kerb, then the gravel trap to the tyre wall (25 m -> 9.5 m).'),
    dict(side='R', s0=9928, s1=9967, bands=[('paved', 'wall')], checked=CK,
         notes='Indianapolis exit: asphalt to the armco at ~7 m.'),
    mouth('R', 9967, 10020, notes='Crossing of the D140 side road between Indianapolis and Arnage (planform bridge 9967-10020).'),
    # ---------------------------------------------------------------- Indianapolis to Arnage, Arnage
    dict(side='L', s0=10020, s1=10135, bands=[('paved', {'g': 2.75, 'w': 1.0, 'feat': ('ndvi', 'veg'), 'sm': 8, 'med': 21}), ('grass', 'wall')],
         checked=CK + '; NDVI; 2022 top-down crop',
         notes='Link road to Arnage (circuit-only road): asphalt to ~2.75 m, then a dry verge to the armco at ~5 m.'),
    dict(side='L', s0=10135, s1=10172, bands=[('paved', 'wall')], checked=CK + '; 2022 top-down crop; raceday Q2 (Arnage)',
         notes='Arnage, outside: the asphalt of the old crossroads and the straight-on escape road towards the '
               'roundabout (no public mouth since 2016, raceday Q2), run-off up to the race barrier.'),
    dict(side='L', s0=10172, s1=10210, bands=[('paved', {'lo': 4.0, 'hi': 16.0, 'split': ('#=.', ':'), 'sm': 6, 'med': 21}), ('gravel', 'wall')],
         checked=CK + '; 2022 top-down crop; raceday Q2 (Arnage: sand run-off)',
         notes='Arnage exit, outside: asphalt (old junction) to the sand trap, the sand to the armco.'),
    dict(side='R', s0=10020, s1=10150, bands=[('paved', {'g': 2.75, 'w': 1.0, 'feat': ('ndvi', 'veg'), 'sm': 8, 'med': 21}), ('grass', 'wall')],
         checked=CK + '; NDVI; 2022 top-down crop',
         notes='Link road to Arnage: asphalt to ~2.75 m, then dry grass (NDVI ~0) to the armco at ~10 m.'),
    dict(side='R', s0=10150, s1=10183, bands=[('paved', {'g': 2.6, 'w': 1.0, 'feat': ('ndvi', 'veg'), 'sm': 6, 'med': 21}), ('grass', 'wall')],
         checked=CK + '; 2022 top-down crop', notes='Arnage, inside: kerb and asphalt to ~2.5-3 m, then a grass triangle.'),
    mouth('R', 10183, 10213, checked=CK + '; 2022 top-down crop; raceday Q2',
          notes='Arnage exit, inside: the service road and parking (cabins) meet the track; closed in race configuration.'),
    # ---------------------------------------------------------------- D139, Arnage to the Porsche curves
    shoulder('L', 10210, 10672, sh={'g': 2.5, 'w': 1.0},
             notes='D139, left: asphalt to ~2.5 m (2025 NDVI step and both flights; raceday Q1 at 10900: ~2.5 m '
                   'shoulder), then grass to the armco at ~4-5 m.'),
    mouth('L', 10672, 10692, checked=CKM + '; 2022 top-down crop', notes='Side road to the south-west.'),
    shoulder('L', 10692, 10805, sh={'g': 2.5, 'w': 1.0}),
    mouth('L', 10805, 10815, checked=CKM + '; 2022 top-down crop', notes='Narrow lane to the fields (gap in the armco).'),
    shoulder('L', 10815, 11102, sh={'g': 2.5, 'w': 1.0}),
    mouth('L', 11102, 11120, checked=CKM + '; 2022 top-down crop', notes='Side road to the west (planform mouth candidate 11105-11113).'),
    shoulder('L', 11120, 11468, sh={'g': 2.5, 'w': 1.0}),
    shoulder('R', 10213, 11340, sh={'g': 2.3, 'w': 1.0},
             notes='D139, right: asphalt to ~2.3 m (2025 NDVI step, both flights), then grass to the armco at ~4.5 m. '
                   'Narrow driveways and forest tracks (e.g. ~10695, ~11085) are left as verge.'),
    shoulder('R', 11340, 11480, sh={'g': None, 'lo': 1.5, 'hi': 6.5, 'sm': 16, 'med': 41},
             notes='The asphalt widens towards the Virage du Raccordement (~4 m), then grass to the armco, which swings out.'),
    # ---------------------------------------------------------------- Virage du Raccordement, Porsche curves
    dict(side='L', s0=11468, s1=11518, bands=[('paved', 'wall')], checked=CK + '; 2022 top-down crop',
         notes='Virage du Raccordement: the D139 continues straight on to the left (public road, closed in race '
               'configuration); its asphalt is run-off up to the race-day barrier, whose line is not known.'),
    dict(side='L', s0=11518, s1=11548, bands=[('lightBlue', {'g': 1.6, 'w': 0.6}), ('paved', 'wall')], checked=CK + '; 2022 top-down crop',
         notes='Porsche curves entry: light-blue strip (~1.6 m), then the gore asphalt of the D139 fork.'),
    dict(side='L', s0=11548, s1=11690, bands=[('lightBlue', {'g': 1.6, 'w': 0.6}),
                                              ('paved', {'g': [[11548, 19.0], [11555, 14.6], [11560, 12.6], [11565, 10.6], [11570, 8.9], [11575, 7.6],
                                                               [11580, 6.4], [11585, 5.6], [11590, 5.1], [11595, 4.6], [11600, 4.4], [11610, 4.2],
                                                               [11630, 4.0], [11689.5, 3.9]], 'w': 1.0, 'feat': 'lum', 'sm': 4, 'med': 11}),
                                              ('gravel', 'wall')], checked=CK + ' (gravel edge: char runs of both flights, then the luminance step)',
         notes='Porsche curves, first right-hander, outside: light-blue strip (~1.6 m, both flights), asphalt run-off '
               'narrowing from ~19 m to ~3.9 m, then the large gravel trap to the tyre wall.'),
    dict(side='L', s0=11690, s1=11752, bands=[('grass', {'g': [[11690, 3.9], [11700, 4.1], [11705, 4.5], [11710, 4.9], [11715, 5.4], [11720, 5.7],
                                                               [11725, 5.9], [11730, 6.0], [11735, 6.0], [11740, 5.5], [11751.5, 5.5]], 'w': 0.75, 'feat': 'lum', 'sm': 4, 'med': 11}),
                                              ('gravel', 'wall')], checked=CK + '; NDVI (-0.03)',
         notes='End of the light-blue strip: a dry grass strip (brown in both flights, NDVI -0.03) to the tip of the gravel trap.'),
    dict(side='L', s0=11752, s1=11825, bands=[('grass', {'g': 5.9, 'w': 0.75, 'feat': ('ndvi', 'veg'), 'sm': 6, 'med': 21}), ('paved', 'wall')],
         checked=CK + '; NDVI; 2022 top-down crop',
         notes='Porsche curves: kerb, dry grass to ~5.9 m, then the service road asphalt (closed) to the barrier at ~9.5 m.'),
    dict(side='L', s0=11825, s1=11960, bands=[('grass', 'wall')], checked=CK + '; NDVI (-0.06)',
         notes='Porsche curves towards the road bridge (~11900-11915): dry grass from the kerb to the armco at ~4.5 m; '
               'a footbridge/gantry over the track at ~11850.'),
    dict(side='R', s0=11480, s1=11532, bands=[('paved', {'g': 0.75, 'w': 0.5, 'feat': ('ndvi', 'veg'), 'sm': 6, 'med': 21}), ('grass', 'wall')],
         checked=CK + '; NDVI', notes='Virage du Raccordement, inside: a narrow asphalt edge, then dry grass to the armco.'),
    dict(side='R', s0=11532, s1=11700, bands=[('grass', 'wall')], checked=CK + '; NDVI (-0.03); 2022 top-down crop',
         notes='Porsche curves, inside of the first right-hander: kerb, then a wide dry grass area (PORSCHE lettering) '
               'to the armco.'),
    dict(side='R', s0=11700, s1=11790, bands=[('paved', 'wall')], checked=CK + '; LiDAR (barrier closing in)',
         notes='Asphalt from the edge to the barrier, which closes in from ~10 m to ~3.5 m.'),
    dict(side='R', s0=11790, s1=11960, bands=[('paved', 'wall')], checked=CK + '; 2022 top-down crop',
         notes='Porsche curves: the armco ~1.5-2 m from the edge, kerb and asphalt up to it.'),
    # ---------------------------------------------------------------- Porsche curves, middle
    dict(side='L', s0=11960, s1=12064, bands=[('grass', 'wall')], checked=CK + '; NDVI (-0.07); LiDAR HD 2024 intensity (not asphalt)',
         notes='Porsche curves, inside of the left-hander: dry, brownish verge from the kerb to the armco at ~5 m.'),
    dict(side='L', s0=12064, s1=12118, bands=[('paved', 'wall')], checked=CK + '; LiDAR HD 2024 intensity (asphalt)',
         notes='Asphalt from the kerb to the armco at ~4.5-5 m.'),
    dict(side='L', s0=12118, s1=12130, bands=[('lightBlue', {'fix': [[12118, 0.3], [12121, 2.6], [12124, 3.35], [12129.5, 3.35]]}),
                                              ('blue', {'fix': [[12118, 0.3], [12121, 2.6], [12124, 4.4], [12129.5, 4.4]]}), ('paved', 'wall')],
         checked=CK + ' (char runs of both flights)', notes='Start of the painted run-off (straight edge across).'),
    dict(side='L', s0=12130, s1=12198, bands=[('lightBlue', {'g': 3.35, 'w': 0.6}), ('blue', {'g': 4.4, 'w': 0.6}), ('gravel', 'wall')],
         checked=CK + ' (char runs of both flights); LiDAR HD 2024 intensity',
         notes='Porsche curves, right-hander, outside: light-blue painted run-off (~0.3-3.35 m), a ~1 m darker blue '
               'band, then the gravel trap. Same in both flights.'),
    dict(side='L', s0=12198, s1=12218, bands=[('lightBlue', {'g': 3.35, 'w': 0.6}), ('blue', {'g': 4.2, 'w': 0.6}),
                                              ('paved', {'fix': [[12198, 5.4], [12205, 6.2], [12217.5, 6.4]]}),
                                              ('yellow', {'fix': [[12198, 5.4], [12205, 6.7], [12210, 7.6], [12215, 8.9], [12217.5, 9.1]]}),
                                              ('gravel', 'wall')], checked=CK + ' (char runs of both flights)',
         notes='The gravel trap ends on a diagonal; a pale-yellow band starts beyond the asphalt.'),
    dict(side='L', s0=12218, s1=12262, bands=[('lightBlue', {'g': 3.35, 'w': 0.6}), ('blue', {'g': 4.2, 'w': 0.6}), ('paved', {'g': 6.45, 'w': 0.6}),
                                              ('yellow', {'fix': [[12218, 9.1], [12222, 9.2], [12225, 9.4], [12250, 9.4], [12252, 8.6], [12255, 8.1],
                                                                  [12258, 7.6], [12260, 6.9], [12261.5, 6.5]]}), ('paved', 'wall')],
         checked=CK + ' (char runs of both flights)',
         notes='Light blue, darker blue, asphalt, a pale-yellow band (~6.45-9.4 m), then the service road asphalt '
               '(closed in race configuration) to the barrier.'),
    dict(side='L', s0=12262, s1=12283, bands=[('lightBlue', {'fix': [[12262, 3.35], [12278, 3.35], [12280, 2.6], [12282.5, 0.3]]}),
                                              ('blue', {'fix': [[12262, 4.1], [12278, 4.1], [12280, 2.6], [12282.5, 0.3]]}), ('paved', 'wall')],
         checked=CK + ' (char runs of both flights)', notes='End of the painted run-off; asphalt beyond.'),
    dict(side='L', s0=12283, s1=12343, bands=[('paved', {'g': [[12283, 21.2], [12285, 20.6], [12290, 19.4], [12295, 18.1], [12300, 16.9], [12305, 15.6],
                                                               [12310, 14.3], [12315, 12.9], [12320, 11.6], [12325, 10.3], [12330, 10.0], [12335, 9.6],
                                                               [12342.5, 9.3]], 'w': 1.0, 'feat': 'lum', 'sm': 4, 'med': 11}), ('gravel', 'wall')],
         checked=CK + ' (char runs of both flights, then the luminance step)',
         notes='Asphalt run-off (~21 m narrowing to ~9 m), then a brownish gravel trap.'),
    dict(side='L', s0=12343, s1=12618, bands=[('paved', 'wall')], checked=CK + '; 2022 top-down crop; LiDAR HD 2024 intensity (asphalt)',
         notes='Wide asphalt run-off to the barrier (service road junction), then asphalt to the armco at ~6.5 m '
               '(Corvette approach, inside).'),
    dict(side='R', s0=11960, s1=11998, bands=[('paved', 'wall')], checked=CK + '; LiDAR (tyre wall)',
         notes='Porsche curves, left-hander entry, outside: asphalt to the curved tyre wall (~5 -> 13 m).'),
    dict(side='R', s0=11998, s1=12145, bands=[('paved', {'g': 4.1, 'w': 0.75, 'use': '2022', 'feat': 'lum', 'sm': 6, 'med': 21}), ('gravel', 'wall')],
         checked='2025+2022 strips by eye; LiDAR HD 2024 intensity (gravel-like, ~500-580, from ~4 m); 2022 edge',
         notes='Porsche curves, left-hander, outside: asphalt to ~4.1 m, then the gravel trap to the tyre wall. In 2022 '
               'the gravel is light beige; in 2025 the same area is mid grey (lum ~115, NDVI -0.10, i.e. not asphalt-like), '
               'and the Jan 2024 LiDAR intensity matches gravel: kept as gravel (re-graveled with a darker stone?).'),
    dict(side='R', s0=12145, s1=12425, bands=[('grass', 'wall')], checked=CK + '; NDVI (-0.05)',
         notes='Porsche curves, inside of the right-hander and the following straight: kerb, then dry grass to the '
               'armco at ~7-9 m (service area behind it).'),
    # ---------------------------------------------------------------- Corvette, Maison Blanche, Passerelle Porsche
    dict(side='L', s0=12618, s1=12770, bands=[('grass', 'wall')], checked=CK + '; NDVI (-0.03); LiDAR HD 2024 intensity (not asphalt)',
         notes='Corvette, inside: dry grass from the kerb to the armco at ~6 m.'),
    dict(side='L', s0=12770, s1=12812, bands=[('paved', 'wall')], checked=CK + '; LiDAR HD 2024 intensity (asphalt to 20 m)',
         notes='An asphalt access area beside the track (closed), to the barrier.'),
    dict(side='L', s0=12812, s1=13168, bands=[('grass', 'wall')], checked=CK + '; NDVI (-0.04); LiDAR HD 2024 intensity (not asphalt)',
         notes='Maison Blanche to the Ford loop road, left: dry grass from the kerb to the wall at ~6-6.5 m; the '
               'Passerelle Porsche crosses at ~12997-13009.'),
    mouth('L', 13168, 13215, checked=CKM + '; 2022 top-down crop; LiDAR HD 2024 intensity',
          notes='Ford loop road (planform bridge C, 13178-13209): race week 2026 shows the left wall continuing past the '
                'mouth (raceday Q2), so the closure is in line with the wall; the asphalt up to it is run-off. Small '
                'paint marks (blue, yellow) on the mouth asphalt are not modelled.'),
    dict(side='L', s0=13215, s1=13224, bands=[('paved', 'wall')], checked=CK, notes='Ford chicane entry: asphalt.'),
    dict(side='L', s0=13224, s1=13285, bands=[('paved', {'g': 2.6, 'w': 0.75, 'feat': 'lum', 'sm': 4, 'med': 11}), ('gravel', 'wall')],
         checked=CK + '; LiDAR HD 2024 intensity', notes='First Ford chicane, outside: asphalt to ~2.6 m, then the gravel trap.'),
    dict(side='L', s0=13285, s1=13320, bands=[('paved', 'wall')], checked=CK + '; LiDAR HD 2024 intensity', notes='Asphalt run-off.'),
    dict(side='L', s0=13320, s1=13362, bands=[('paved', {'g': 5.3, 'w': 0.75, 'feat': ('ndvi', 'veg'), 'sm': 6, 'med': 21}), ('grass', 'wall')],
         checked=CK + '; NDVI', notes='Second Ford chicane approach: asphalt to ~5.3 m, then dry grass.'),
    dict(side='L', s0=13362, s1=13398, bands=[('paved', {'g': 5.2, 'w': 0.75, 'feat': 'lum', 'sm': 6, 'med': 21}), ('gravel', 'wall')],
         checked=CK + ' (char runs of both flights); NDVI (-0.12)', notes='Asphalt to ~5.2 m, then the gravel trap.'),
    dict(side='L', s0=13398, s1=13433, bands=[('paved', {'fix': 0.8}),
                                              ('green', {'fix': [[13398, 3.0], [13400, 3.3], [13405, 4.8], [13410, 5.0], [13415, 4.6], [13420, 3.8], [13425, 3.4], [13432.5, 3.2]]}),
                                              ('paved', {'fix': [[13398, 5.2], [13405, 5.6], [13415, 5.6], [13420, 4.4], [13425, 3.9], [13432.5, 5.0]]}),
                                              ('gravel', 'wall')], checked=CK + ' (char runs of both flights)',
         notes='A green-painted patch (~1-5 m) beside the kerb, asphalt, then the gravel trap.'),
    dict(side='L', s0=13433, s1=13444, bands=[('paved', 'wall')], checked=CK + '; LiDAR HD 2024 intensity', notes='Asphalt crossing between the two gravel areas.'),
    dict(side='L', s0=13444, s1=13552, bands=[('paved', {'g': 1.35, 'w': 0.6}), ('green', {'g': 2.6, 'w': 0.6}), ('gravel', 'wall')],
         checked=CK + ' (char runs of both flights); NDVI (-0.11)',
         notes='Last Ford chicane exit, outside: a green-painted strip (~1.35-2.6 m) along the edge, then the gravel trap to the wall.'),
    dict(side='L', s0=13552, s1=13570, bands=[('paved', {'fix': 0.6}), ('green', {'fix': [[13552, 2.9], [13555, 3.5], [13560, 3.4], [13565, 3.4], [13569.5, 0.6]]}), ('paved', 'wall')],
         checked=CK + ' (char runs of both flights)', notes='End of the green strip; asphalt to the wall.'),
    dict(side='L', s0=13570, s1=13624, bands=[('paved', 'wall')], checked=CK + '; LiDAR HD 2024 intensity',
         notes='Pit straight start, grandstand side: asphalt to the wall.'),
    dict(side='R', s0=12425, s1=12437, bands=[('paved', 'wall')], checked=CK, notes='Corvette approach: asphalt.'),
    dict(side='R', s0=12437, s1=12592, bands=[('paved', {'g': 9.0, 'w': 0.75, 'feat': 'lum', 'sm': 4, 'med': 11}), ('gravel', 'wall')],
         checked=CK + ' (char runs of both flights)',
         notes='Corvette, outside: asphalt run-off (~9 m; painted white and yellow hatching on it at ~12460-12530, not '
               'modelled), then the large gravel trap.'),
    dict(side='R', s0=12592, s1=12653, bands=[('paved', {'g': [[12592, 5.1], [12615, 5.1], [12620, 5.6], [12625, 6.1], [12630, 6.6], [12635, 6.9],
                                                               [12640, 7.4], [12645, 7.9], [12652.5, 8.2]], 'w': 0.6, 'feat': 'lum', 'sm': 3, 'med': 7}),
                                              ('gravel', 'wall')], checked=CK + ' (char runs of both flights)',
         notes='Corvette exit: the asphalt narrows to ~5 m, then widens again to the end of the gravel trap.'),
    dict(side='R', s0=12653, s1=12664, bands=[('paved', {'g': 8.6, 'w': 0.75, 'feat': ('ndvi', 'veg'), 'sm': 4, 'med': 11}), ('grass', 'wall')],
         checked=CK + '; LiDAR HD 2024 intensity', notes='Asphalt to ~8.6 m, then grass.'),
    dict(side='R', s0=12664, s1=12714, bands=[('grass', {'fix': [[12664, 3.4], [12670, 3.6], [12680, 3.7], [12685, 4.0], [12690, 4.6], [12695, 6.4],
                                                                 [12700, 7.6], [12705, 9.4], [12710, 11.4], [12713.5, 14.5]]}),
                                              ('paved', {'fix': [[12664, 8.6], [12680, 9.3], [12690, 10.5], [12700, 13.5], [12705, 15.5], [12710, 17.5], [12713.5, 19.5]]}),
                                              ('grass', 'wall')], checked=CK + '; LiDAR HD 2024 intensity (edges drawn from it and the photos)',
         notes='Kerb, dry grass, then a curving service road (no barrier between it and the track), grass beyond.'),
    dict(side='R', s0=12714, s1=12755, bands=[('grass', {'fix': [[12714, 15.0], [12720, 16.5], [12725, 14.6], [12730, 12.6], [12735, 11.6], [12740, 10.6],
                                                                 [12745, 9.6], [12750, 8.5], [12754.5, 1.0]]}), ('paved', 'wall')],
         checked=CK + '; LiDAR HD 2024 intensity', notes='A dry grass wedge between the track and a wide service asphalt.'),
    dict(side='R', s0=12755, s1=12778, bands=[('paved', 'wall')], checked=CK + '; LiDAR HD 2024 intensity', notes='Asphalt to the barrier at ~10 m.'),
    dict(side='R', s0=12778, s1=12810, bands=[('lightBlue', {'g': 3.3, 'w': 0.6}), ('blue', {'g': 4.3, 'w': 0.6}), ('paved', 'wall')],
         checked=CK + ' (char runs of both flights)',
         notes='Maison Blanche, outside: light-blue painted run-off (~3.3 m), a ~1 m darker blue band, asphalt.'),
    dict(side='R', s0=12810, s1=12822, bands=[('lightBlue', {'g': 3.3, 'w': 0.6}), ('blue', {'g': 4.3, 'w': 0.6}), ('paved', {'fix': 6.4}),
                                              ('yellow', {'fix': [[12810, 6.4], [12812, 7.4], [12815, 8.9], [12821.5, 9.3]]}), ('paved', 'wall')],
         checked=CK + ' (char runs of both flights)', notes='The pale-yellow band starts (diagonal).'),
    dict(side='R', s0=12822, s1=12942, bands=[('lightBlue', {'g': 3.3, 'w': 0.6}), ('blue', {'g': 4.3, 'w': 0.6}), ('paved', {'g': 6.4, 'w': 0.5}),
                                              ('yellow', {'g': 9.3, 'w': 0.5}),
                                              ('gravel', {'fix': [[12822, 10.4], [12825, 12.0], [12830, 14.5], [12835, 16.1], [12840, 17.9], [12845, 19.2], [12850, 20.8],
                                                                  [12855, 21.9], [12860, 23.1], [12865, 24.1], [12870, 24.9], [12875, 25.1], [12885, 25.1], [12890, 25.0],
                                                                  [12895, 24.6], [12900, 24.3], [12905, 23.4], [12910, 22.3], [12915, 21.1], [12920, 19.5], [12925, 17.8],
                                                                  [12930, 15.9], [12935, 14.1], [12941.5, 11.0]]}), ('paved', 'wall')],
         checked=CK + ' (char runs of both flights)',
         notes='Maison Blanche, outside: light blue, darker blue, asphalt, pale-yellow band (~6.4-9.3 m), then a '
               'lens-shaped gravel trap (to ~25 m) with asphalt beyond. Identical in both flights.'),
    dict(side='R', s0=12942, s1=12973, bands=[('lightBlue', {'g': 3.3, 'w': 0.6}), ('blue', {'g': 4.3, 'w': 0.6}), ('paved', {'g': 6.4, 'w': 0.5}),
                                              ('yellow', {'fix': [[12942, 9.2], [12945, 9.1], [12950, 8.9], [12955, 8.4], [12960, 7.9], [12965, 7.6], [12970, 7.1], [12972.5, 6.5]]}),
                                              ('paved', 'wall')], checked=CK + ' (char runs of both flights)', notes='The yellow band ends (diagonal).'),
    dict(side='R', s0=12973, s1=13000, bands=[('paved', 'wall')], checked=CK + '; LiDAR HD 2024 intensity', notes='Asphalt, towards the Passerelle Porsche.'),
    # ---------------------------------------------------------------- pit entry, Ford chicanes
    dict(side='R', s0=13000, s1=13090, bands=[('grass', 'wall')], checked=CK + '; NDVI (-0.05); LiDAR HD 2024 intensity',
         notes='Pit entry side: dry grass from the kerb to the pit wall at ~4.5-5 m (pit lane beyond).'),
    dict(side='R', s0=13090, s1=13212, bands=[('paved', {'g': [[13090, 0.6], [13100, 1.0], [13110, 1.9], [13120, 2.8], [13130, 3.4], [13140, 4.6], [13150, 5.3],
                                                               [13160, 6.1], [13170, 6.8], [13180, 7.6], [13190, 8.1], [13200, 8.3], [13211.5, 8.6]],
                                                         'w': 0.75, 'feat': ('ndvi', 'veg'), 'sm': 6, 'med': 21}), ('grass', 'wall')],
         checked=CK + '; NDVI; LiDAR HD 2024 intensity (asphalt wedge)',
         notes='The pit-entry asphalt widens from the edge (0.6 -> 8.6 m), dry grass to the pit wall beyond it.'),
    dict(side='R', s0=13212, s1=13252, bands=[('paved', 'wall')], checked=CK + '; NDVI', notes='Ford chicane entry, right: asphalt (pit entry side) to the barrier.'),
    dict(side='R', s0=13252, s1=13284, bands=[('paved', {'g': 4.6, 'w': 0.75, 'feat': ('ndvi', 'veg'), 'sm': 6, 'med': 21}), ('grass', 'wall')],
         checked=CK + '; NDVI', notes='Asphalt to ~4.6 m, then dry grass.'),
    dict(side='R', s0=13284, s1=13324, bands=[('paved', 'wall')], checked=CK + '; NDVI; LiDAR HD 2024 intensity', notes='Asphalt run-off.'),
    dict(side='R', s0=13324, s1=13380, bands=[('paved', {'g': 4.7, 'w': 0.75, 'feat': ('ndvi', 'veg'), 'sm': 6, 'med': 21}), ('grass', 'wall')],
         checked=CK + '; NDVI',
         notes='Asphalt to ~4.7 m (yellow hatching on it, not modelled), dry grass to ~10.5 m, an internal road beyond.'),
    dict(side='R', s0=13380, s1=13416, bands=[('paved', 'wall')], checked=CK + '; NDVI', notes='Asphalt run-off.'),
    dict(side='R', s0=13416, s1=13472, bands=[('paved', {'g': 1.25, 'w': 0.5}), ('green', {'g': 2.3, 'w': 0.5}), ('lightBlue', {'g': 5.7, 'w': 0.5}),
                                              ('blue', {'g': 6.6, 'w': 0.5}), ('paved', {'g': 8.35, 'w': 0.5}), ('yellow', {'g': 11.6, 'w': 0.6}), ('paved', 'wall')],
         checked=CK + ' (char runs of both flights)',
         notes='Last Ford chicane, outside: kerb, a dark green strip (~1.25-2.3 m), light blue (to ~5.7 m), a darker blue '
               'band (to ~6.6 m), asphalt, a pale-yellow band (~8.35-11.6 m), then asphalt with the LE MANS lettering. '
               'Same in both flights.'),
    dict(side='R', s0=13472, s1=13494, bands=[('paved', 'wall')], checked=CK + '; NDVI', notes='Asphalt.'),
    dict(side='R', s0=13494, s1=13518, bands=[('paved', {'g': 2.0, 'w': 1.25, 'feat': ('ndvi', 'veg'), 'sm': 4, 'med': 11}), ('grass', 'wall')],
         checked=CK + '; NDVI (-0.06)', notes='A dry grass triangle between the track and the pit exit.'),
    dict(side='R', s0=13518, s1=13624, bands=[('paved', 'wall')], checked=CK + '; NDVI; LiDAR HD 2024 intensity',
         notes='Pit straight start, pit side: asphalt (pit exit lane area) to the pit wall.'),
]
