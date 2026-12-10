import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from common import write_anchor
YB = 'yellowBlue'
S = '2025+2022 strips'
S3 = '2025+2022+2019 strips'
K = []
def k(id, side, s0, s1, bodies, notes, tin=0, tout=0, profile=None):
    d = dict(id=id, side=side, s0=s0, s1=s1)
    if tin: d['tin'] = tin
    if tout: d['tout'] = tout
    d['bodies'] = bodies
    if profile: d['profile'] = profile
    d['scheme'] = YB
    d['notes'] = notes
    K.append(d)

# ---- pit straight 0-296: no kerbs either side (pit wall R, sand/grass L)
k('Dunlop curve outside', 'L', 296, 797, [[312, 550], [550, 783]],
  S3 + ', one piece with white tapered noses 296-311 / 784-797; green strip beyond; by eye e 0.15..1.35; '
  'dm:x9letie 8.5-12.5 s, dm:xafj4ji 9-13 s (01_dunlop_curve, 01b colours zoom); catalogue passerelle_curve1 L (match)', tin=15, tout=13)
k('Dunlop curve apex to chicane', 'R', 572, 832, [[578, 700], [700, 830]],
  S3 + ', one continuous kerb from the end of the pit-exit separation diagonal (~572) to the blue run-off border of the '
  'chicane (~831); by eye e 0.2..1.35; 01_dunlop_curve / 02_dunlop_chicane frames; catalogue passerelle_curve3 R + '
  'passerelle_approach R (both match, one piece)', tin=5)
k('Dunlop chicane left to La Passerelle', 'L', 799, 1147, [[814, 1030], [1085, 1133]],
  S3 + ', continuous in 2025 from the left-hander apex past the footbridge to the La Chapelle turn-in; 2022/2019 had a gap '
  '~1038-1068 (nose 1068-1082) that 2025 fills; footbridge hides 1038-1053; by eye e 0.15..1.4; 02_dunlop_chicane, '
  '03_chapelle_esses (dm:x9letie 15-22 s, dm:xafj4ji 14-20 s); catalogue passerelle_chicane1 L, passerelle_chicane_link L, '
  'passerelle_chicane2 L, passerelle_bend L (all match, one kerb)', tin=13, tout=12)
k('Dunlop chicane right', 'R', 850, 937, [[857, 929]],
  S3 + ', noses 850-856 / 930-937, light-blue run-off beyond; by eye e 0.15..1.2; 02_dunlop_chicane; catalogue '
  'passerelle_chicane2 R (match)', tin=6, tout=7)
k('La Chapelle apex', 'R', 1183, 1263, [[1196, 1261]],
  S3 + ', entry nose 1183-1195, ends at the junction line ~1263; by eye e 0.2..1.1; 03_chapelle_esses (dm:x9letie ~22 s); '
  'catalogue la_chapelle R (match; confirmed, was medium)', tin=12)
k('Esses left apex', 'L', 1455, 1525, [[1457, 1523]],
  S3 + ', square ends; by eye e 0.45..1.3 (2025) / 0.25..1.2 (2022); 04_esses_detail (dm:x9letie 25-27 s); catalogue esses1 L (match)')
k('Esses right apex', 'R', 1552, 1595, [[1554, 1593]],
  S3 + ', square ends; by eye e 0.15..1.25; 04_esses_detail; catalogue esses2 R (match)')
k('Esses right exit', 'L', 1652, 1703, [[1654, 1701]],
  S3 + ' (2022/2019 also show a grey unpainted band 1703-1727, not logged); by eye e 0.5..1.5 (asphalt gap ~0.4 m from '
  'the line); dm:x9letie 32.0 s yellow blocks at the left edge (04_esses_detail crop); NOT in catalogue (catalogue no_kerb '
  'esses3 L disagrees)')
k('Tertre Rouge entry', 'L', 1796, 1899, [[1800, 1896]],
  '2025 strip only: 2022 and 2019 show no kerb here (installed between the 2022 flight and June 2023); by eye e 0.15..1.0; '
  'dm:x8lqncl 73.5 s and dm:x9letie 34 s show it (05_tertre_rouge); catalogue tertre_rouge_link1 L (match)')
k('Tertre Rouge apex', 'R', 1895, 1937, [[1897, 1935]],
  S3 + '; by eye e 0.1..1.1; 05_tertre_rouge, 05b/05c zooms (dm:x9letie 35-36 s, dm:x8lqncl 75 s); catalogue tertre_rouge1 R (match)')
k('Tertre Rouge exit', 'L', 1953, 2037, [[1956, 2034]],
  S3 + ', kerb ends 2037, beyond it only the light-blue run-off and yellow band (run-off, not kerb); by eye e 0.2..1.1; '
  '05_tertre_rouge (dm:x9letie 37-38 s); catalogue tertre_rouge2 L (match; shorter than its 150 m estimate)')
# ---- 2250-4000 Hunaudieres: no kerbs (rive lines)
k('Daytona chicane first right', 'R', 4037, 4072, [[4039, 4070]],
  S3 + '; sits off the line: by eye e 0.85..1.7 (asphalt between line and kerb); 06_chicane1, 20_pmx_chicane1_2025-03 '
  '(dm:xafj4ji 62-63 s); catalogue premiere_chicane1 R (match)')
k('Daytona chicane left', 'L', 4077, 4152, [[4079, 4150]],
  S3 + ', square start at 4077, nothing on L before it; by eye e 0.9..1.75 (gap from line); 06_chicane1, '
  '06b_daytona_chicane_N23_dense (dm:x8lqncl 105.5-107 s, green posts behind); catalogue premiere_chicane2 L (match); '
  'catalogue premiere_chicane1 L (entry outside) is this kerb seen early, not a separate one')
k('Daytona chicane last right', 'R', 4206, 4275, [[4208, 4273]],
  S3 + '; by eye e 0.95..1.9 (gap from line); 06b_daytona_chicane_N23_dense (dm:x8lqncl 110.5-111 s); catalogue premiere_chicane3 R (match)')
# ---- 4300-5990 no kerbs
k('Michelin chicane first left', 'L', 5996, 6052, [[5998, 6050]],
  S3 + ', square ends; by eye e 1.1..2.15 (gap from line); 07_chicane2, 21_pmx_chicane2_2025-03; catalogue deuxieme_chicane1 L (match)')
k('Michelin chicane right', 'R', 6055, 6131, [[6057, 6129]],
  S3 + ', square ends; by eye e 1.1..2.1 (gap from line); 07_chicane2 (dm:x8lqncl 138-140 s); catalogue deuxieme_chicane2 R (match)')
k('Michelin chicane last left', 'L', 6173, 6247, [[6175, 6245]],
  S3 + ', square ends; by eye e 1.15..2.15 (gap from line); 07_chicane2 (dm:x8lqncl 141 s); catalogue deuxieme_chicane3 L (match)')
# ---- 6290-7550 no kerbs (L 6430-6440 small grating-like patch on the line, not a kerb)
k('Mulsanne kink to Mulsanne apex', 'R', 7553, 7748, [[7556, 7650], [7650, 7745]],
  S3 + ', one continuous kerb of 1 m blocks from the inside of the kink round the Mulsanne apex; by eye e 0.0..0.95; '
  'profile from the March 2025 street image pmx:374ec577 (22b_pmx_mulsanne_kerb_zoom: raised rounded yellow/blue blocks '
  'curving round the apex and running straight back along the approach); dm:x8lqncl 157-159 s yellow band along the R edge, '
  '08_mulsanne (dm:x9letie 116-117 s posts behind it); catalogue mulsanne R (match, longer); catalogue no_kerb mulsanne_kink2 R disagrees',
  profile={'h': 0.08, 'ramp': 0.3, 'drop': 0.05})
k('Mulsanne exit', 'L', 7770, 7817, [[7774, 7786], [7789, 7815]],
  S3 + ', inner edge runs off the line at the start (by eye e 1.0..2.4 at 7772-7786, e 0.65..1.5 at 7789-7815), square end 7817; '
  '08_mulsanne (dm:x9letie 117-119 s); catalogue mulsanne L (match). The green island with flat yellow/blue edge blocks at '
  'L 7738-7752 lies across the closed D338 stub (e 1-14), off the race edge: not logged')
# ---- Route du Golf: no kerbs except two inside-bend shoulder kerbs
k('Route du Golf first bend', 'R', 8456, 8510, [[8458, 8508]],
  S3 + ' (permanent, not race-week paint), square ends, 15 m before the banner portal at 8525-8530; by eye e 0.05..0.95; '
  'dm:xafj4ji 127-129 s (18_golf, 18b_T26 zoom: striped band on the R shoulder under the ROLEX portal); = catalogue golf2 R '
  '"painted stripe" (catalogue station was an onboard estimate; it is a kerb, and not race_only)')
k('Route du Golf second bend', 'R', 9030, 9068, [[9032, 9066]],
  S3 + ', square ends, before the portal at 9090-9095; by eye e 0.1..1.05; dm:x9letie 137.5-138.5 s light band on the R '
  'shoulder (18_golf, weak); NOT in catalogue (catalogue no_kerb golf1 R disagrees)')
k('Courbe du Golf apex', 'R', 9635, 9667, [[9637, 9665]],
  S3 + '; by eye e 0.2..1.1; 09_indianapolis (dm:xafj4ji 141-142 s); catalogue indy_entry R (match)')
k('Indianapolis entry outside', 'R', 9765, 9786, [[9767, 9784]],
  S3 + ', short kerb on the right of the braking zone; by eye e 0.15..1.05; dm:xafj4ji 143-144 s yellow/blue on the R '
  '(09_indianapolis, probable); NOT in catalogue (its indianapolis_link note "right side no kerb" disagrees)')
k('Indianapolis apex', 'L', 9826, 9872, [[9835, 9870]],
  S3 + ', entry taper 9826-9834 off the end of the light-blue run-off; by eye e 0.2..1.3; raised ribbed/stepped concrete '
  'blocks in the March 2025 street image (23c_pmx_indianapolis_apex_kerb_zoom) and under cars in the ACO 2025 photo '
  '(31b); dm:x9letie 148.5 s, dm:x90fnhk 120-121 s; catalogue indianapolis L (match)',
  tin=8, profile={'h': 0.1, 'ramp': 0.45, 'drop': 0.1})
k('Indianapolis exit', 'R', 9870, 9935, [[9921, 9933]],
  S3 + ' (permanent), sand-coloured area behind 9865-9920 (it reads as kerb colour, so the body is 9921-9933 only), light-blue run-off before it; by eye e 0.35..1.4; '
  'dm:x8lqncl 200.5 s, dm:xafj4ji 148 s (09_indianapolis); catalogue indy_arnage R (match; race_only false)')
k('Arnage entry outside', 'L', 10113, 10134, [[10115, 10132]],
  S3 + ', square ends; by eye e 0.2..1.05; dm:x8lqncl 206 s and dm:xafj4ji 152 s yellow/blue on the left (10_arnage); NOT in catalogue')
k('Arnage apex', 'R', 10150, 10176, [[10152, 10174]],
  S3 + ' (permanent); by eye e 0.3..1.1; dm:x9letie 156.5 s, dm:x8lqncl 208 s (10_arnage); catalogue arnage R (match; race_only false)')
k('Arnage exit', 'L', 10185, 10228, [[10187, 10226]],
  S3 + ' (permanent), square ends; sits well off the line: by eye e 1.9..2.85; dm:x9letie 157.5 s, dm:x8lqncl 209 s '
  '(10_arnage, 31b ACO photo); catalogue arnage L (match; race_only false)')
# ---- 10280-11530 no kerbs
k('Porsche Curves first right', 'R', 11533, 11590, [[11535, 11588]],
  S + ', square ends; by eye e 0.15..1.1; 11_porsche_a (dm:x8lqncl 231-233 s, dm:xafj4ji 174-175 s); catalogue courbes1 R '
  '(match). L opposite 11517-11690 is light-blue painted run-off with no kerb in front (catalogue courbes2 L settled)')
k('Virage du Pont first left', 'L', 11748, 11816, [[11750, 11814]],
  S + ', square ends; by eye e 0.15..1.1; 11_porsche_a / 12_porsche_b (dm:x9letie 178 s); catalogue pont1 L (match). '
  'R opposite 11740-11931: wall face with Michelin boards, not a kerb (catalogue pont2 R agrees)')
k('Virage du Pont second left', 'L', 11976, 12022, [[11978, 12020]],
  S + ', square ends; by eye e 0.15..1.1; 12_porsche_b (dm:x8lqncl 239 s left kerb); NOT in catalogue (its pont1 L entry '
  'covers only the first left)')
k('Karting right', 'R', 12143, 12271, [[12146, 12268]],
  S + ', sand behind; by eye e 0.15..1.05; 12_porsche_b (dm:x8lqncl 241-243 s, dm:xafj4ji 181.5-183 s); catalogue karting1 R '
  '(match). L opposite 12125-12285 is light-blue run-off (catalogue karting2 L agrees, no kerb)')
k('Karting left flick', 'L', 12388, 12467, [[12390, 12465]],
  S + '; by eye e 0.2..1.1 (white paint bars beyond at 12388-12396, 12428-12446); dm:x9letie 192 s and dm:x8lqncl 247.5 s '
  'kerb on the left (13_maison_blanche); NOT in catalogue')
k('Maison Blanche right', 'R', 12666, 12692, [[12668, 12690]],
  S + ', square ends; by eye e 0.15..1.15; dm:xafj4ji 184-184.5 s (13_maison_blanche); catalogue maison_blanche1 R (match)')
k('Maison Blanche left', 'L', 12765, 12784, [[12767, 12782]],
  S3 + ', short apex kerb of the left flick; by eye e 0.3..1.15; not resolved in the onboards (strips only, three flights '
  'agree); NOT in catalogue')
k('Ford chicane entry (pit-entry side)', 'R', 13183, 13246, [[13186, 13244]],
  S3 + ', starts at the yellow wedge of the pit-entry gore; block colours as the other yellow/blue kerbs in the ortho; '
  'by eye e 0.1..1.0; dm:x9letie 202.75-203.5 s ("40" board), dm:xafj4ji 197.5 s (14_ford_a, 15_ford_b); catalogue mb_straight R (match)')
k('Ford chicane 1 left apex', 'L', 13241, 13271, [[13243, 13269]],
  S3 + '; by eye e 0.3..1.1, sand behind; dm:x8lqncl 260.5 s (16_ford_n23), dm:x9letie 204.25 s; catalogue raccord_chicane1 L (match)')
k('Ford chicane 1 right apex', 'R', 13288, 13319, [[13311, 13318]],
  S3 + ' show pale kerb-width blocks at e ~0.3..1.5 crossed by asphalt seams at 13290-13296 and 13306-13310 (no clear 1 m '
  'alternation at this resolution, extent approximate); dm:x8lqncl 261.5 s shows yellow/blue blocks at this apex '
  '(16_ford_n23); catalogue raccord_chicane2 R (match)')
k('Ford chicane 2 left apex', 'L', 13394, 13434, [[13396, 13419]],
  S3 + ', blocks 13395-13420 then a white end 13420-13434; green strip behind; by eye e 0.2..1.0; dm:x8lqncl 264.5 s, '
  'dm:x9letie 205 s (15_ford_b, 16_ford_n23); catalogue raccordement1 L (match)', tout=4)
k('Ford chicane 2 right apex', 'R', 13413, 13452, [[13421, 13449]],
  S3 + ', white start 13413-13420, multicolour (green/light-blue/yellow) painted area behind at e 1.5-12, 13398-13472; '
  'by eye e 0.3..1.35; dm:x9letie 205.75 s, dm:xafj4ji 199.75 s, dm:x8lqncl 265.5 s, ACO 2025 photo (30_aco); '
  'catalogue raccordement2 R (match)')
k('Ford exit (Motul turn)', 'L', 13446, 13566, [[13464, 13548]],
  S3 + ', white start 13446-13462, tapered white end 13550-13566, green strip and gravel beyond; by eye e 0.15..1.3; '
  'dm:x9letie 210-211.75 s, dm:xafj4ji 205-205.75 s, dm:x8lqncl 267.5-268.5 s, ACO 2025 photo (30b); catalogue '
  'raccordement_exit L (match). The 2025 moved white line at the kerb outer edge is not separable from the kerb edge in the 9 Jul 2025 ortho', tout=16)

about = ('Le Mans (Circuit de la Sarthe, 24h layout) kerbs, logged by hand: read by eye window by window over the whole lap and '
 'both sides (0-13,624) on kerb_sheet.py strips (IGN ortho 9 Jul 2025, cross-checked on 2022 and, at every kerb end, 2019) '
 'with strip_grid.py context, and checked against anchors/sarthe_kerb_evidence.json (onboards 2023-2026, ACO 2025 race-week '
 'photos, March 2025 street images). Lap stations (m from the finish line, clockwise). Each kerb: s0..s1 its ends; tin/tout '
 'the lengths of its tapered white noses (width growing from 0 at the white-line side); bodies: the full-width stretches '
 'its edges are measured over; notes: what it was checked against and its by-eye band (e m beyond the white-line centre, '
 'half-max of the block alternation). All yellow/blue (ACO): no red/white or red/yellow kerb anywhere; in the ortho the '
 'yellow blocks render near-white and the blue grey-blue, so kerb_build.py measures yellowBlue kerbs on the pale blocks beyond the white line (kerb_signal) instead of the red/yellow masks (kerb_measure.py, which has no scheme, still prints - for them; the by-eye bands in the notes are the check). 41 kerbs (20 L, 21 R); 40 in two or three flights, 1 (Tertre '
 'Rouge entry, new after 2022) in 2025 plus onboards; 40 also seen in onboard frames or photos (3 of them weakly), 1 (Maison Blanche left) on the strips only. 34 correspond to catalogue kerb entries (several catalogue entries are one kerb on the strips; catalogue premiere_chicane1 L is the start of the Daytona left kerb; the Mulsanne R kerb runs back through the kink, which the catalogue had as no-kerb; catalogue golf2 R race-week stripe is the permanent Golf bend 1 R kerb); 7 are not in the catalogue (Esses right exit L, Golf bend 2 R, Indianapolis entry R, Arnage entry L, Pont second left L, Karting left flick L, Maison Blanche left L). '
 'Profiles only at Indianapolis (raised ribbed) and Mulsanne (raised rounded), '
 'set by eye from the March 2025 street images; all others flat default. Painted run-off, hatching and walls are not kerbs '
 'and are left to the run-off inventory.')
doc = dict(about=about, kerbs=K)
write_anchor('/home/user/racer/tools/survey/anchors/sarthe_kerbs_inventory.json', doc)
from collections import Counter
print(len(K), Counter(x['side'] for x in K))
for side in 'LR':
    ks = sorted([x for x in K if x['side'] == side], key=lambda x: x['s0'])
    for a, b in zip(ks, ks[1:]):
        assert a['s1'] <= b['s0'], (a['id'], b['id'])
    for x in ks:
        for p, q in x['bodies']:
            assert x['s0'] + x.get('tin', 0) <= p < q <= x['s1'] - x.get('tout', 0), x['id']
print('ok')
