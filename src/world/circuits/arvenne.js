// Circuit du Val d'Arvenne: a fictional alpine circuit by a lake (5.2 km, clockwise). Plain data only; see
// src/world/circuits/index.js for the definition format.
//
// Authoring space is a map: x = east, y = north, angles CCW from east, positive turn = LEFT.
// Positions along the lap are written [segment id, offset m, 'start' | 'end'].
const ARVENNE = {
  id: 'arvenne',
  name: "Circuit du Val d'Arvenne",
  shortName: "Val d'Arvenne",
  laps: 3,
  credits: [],

  // { s: length } is a straight; { r, a, ease } is a corner of radius r (m), signed angle a (degrees, + = left)
  // entered and left through clothoid easements of length `ease`.
  layout: {
    startHeadingDeg: -90,                                                   // south
    closeWith: ['descent', 'shore1'],                                       // straights solved so the loop closes
    segments: [
      { id: 'sf', s: 480 },                                                   // start/finish line -> T1, heading south
      { id: 'tribunes', r: 150, a: -55, ease: 45, name: 'Courbe des Tribunes' },
      { id: 'link1', s: 60 },
      { id: 'esseL', r: 90, a: 50, ease: 30, name: 'Les Mélèzes' },
      { id: 'esseR', r: 75, a: -95, ease: 28 },
      { id: 'climb1', s: 180 },
      { id: 'kinkL', r: 220, a: 25, ease: 40, name: 'La Montée' },
      { id: 'climb2', s: 120 },
      { id: 'bascule', r: 85, a: -80, ease: 32, name: 'La Bascule' },
      { id: 'forest1', s: 480 },                                              // Ligne Droite des Épicéas, part I
      { id: 'torrent1', r: 36, a: -40, ease: 12, name: 'Chicane du Torrent' },
      { id: 'torrentA', s: 20 },
      { id: 'torrent2', r: 30, a: 80, ease: 12 },
      { id: 'torrentB', s: 20 },
      { id: 'torrent3', r: 36, a: -40, ease: 12 },
      { id: 'forest2', s: 440 },                                              // part II
      { id: 'kinkR', r: 400, a: -12, ease: 40, name: 'Courbe du Rivage' },
      { id: 'lacApproach', s: 150 },
      { id: 'lac', r: 30, a: -95, ease: 14, name: 'Virage du Lac' },
      { id: 'shore1', s: 64.31 },                                          // (solved: closeWith)
      { id: 'promL', r: 120, a: 50, ease: 34, name: 'Le Promontoire' },
      { id: 'promLink', s: 40 },
      { id: 'promR', r: 110, a: -68, ease: 32 },
      { id: 'shoreK', s: 110 },
      { id: 'alpage', r: 300, a: 58, ease: 60, name: "Courbe de l'Alpage" },
      { id: 'shore2', s: 140 },
      { id: 'belvedere', r: 95, a: -108, ease: 34, name: 'Le Belvédère' },
      { id: 'descent', s: 246.01 },                                        // (solved: closeWith)
      { id: 'sweepL', r: 160, a: 30, ease: 36, name: 'Courbe des Prés' },
      { id: 'link2', s: 30 },
      { id: 'telepherique', r: 100, a: -60, ease: 32, name: 'Virage du Téléphérique' },
      { id: 'chaletsApproach', s: 70 },
      { id: 'chalets1', r: 30, a: 38, ease: 11, name: 'Chicane des Chalets' },
      { id: 'chaletsA', s: 16 },
      { id: 'chalets2', r: 28, a: -76, ease: 11 },
      { id: 'chaletsB', s: 16 },
      { id: 'chalets3', r: 30, a: 38, ease: 11 },
      { id: 'finish', s: 220 },                                               // final chicane -> start/finish line
    ],
    // Elevation control points: [segment id, fraction along it, metres above the lake surface], smoothstep between.
    elev: [
      ['sf', 0.0, 14.0], ['sf', 0.6, 14.0], ['sf', 1.0, 14.6], ['tribunes', 1.0, 16.6], ['esseL', 1.0, 20.0],
      ['esseR', 1.0, 27.0], ['climb1', 1.0, 36.0], ['kinkL', 1.0, 40.5], ['climb2', 1.0, 44.6],
      ['bascule', 0.5, 46.6], ['bascule', 1.0, 45.4], ['forest1', 0.5, 36.0], ['forest1', 1.0, 27.6],
      ['torrent2', 0.5, 26.2], ['torrent3', 1.0, 25.2], ['forest2', 0.5, 16.0], ['forest2', 1.0, 9.0],
      ['lacApproach', 0.5, 5.6], ['lac', 0.0, 4.2], ['lac', 1.0, 3.6], ['shore1', 1.0, 3.6],
      ['promL', 1.0, 4.4], ['promR', 1.0, 3.8], ['shoreK', 1.0, 3.6], ['alpage', 0.5, 3.8], ['alpage', 1.0, 4.4], ['shore2', 1.0, 6.6], ['belvedere', 0.5, 9.6],
      ['belvedere', 1.0, 12.6], ['descent', 0.5, 15.6], ['descent', 1.0, 15.2], ['sweepL', 1.0, 14.7],
      ['telepherique', 1.0, 14.2], ['chalets2', 0.5, 14.0], ['finish', 0.5, 14.0],
    ],
    elevSmooth: 26,
  },

  // Half-width overrides: [from, to, halfWidth].
  halfWidth: 6.0,
  widths: [
    [['chalets3', 20, 'end'], ['sf', -60, 'end'], 7.0],
  ],

  // Lateral zones outside the track edge. `width` = distance from track edge to the barrier.
  zoneDefault: { runoff: 'grass', width: 5.0, barrier: 'armco' },
  zones: [
    // Pit straight: pit wall on the right (infield), spectator wall + debris fence on the left.
    { side: 'R', from: ['chalets3', 25, 'end'], to: ['sf', -110, 'end'], runoff: 'asphalt', width: 2.6, barrier: 'pitwall' },
    { side: 'L', from: ['chalets3', 12, 'end'], to: ['sf', -150, 'end'], runoff: 'grass', width: 4.2, barrier: 'wallFence' },
    // Courbe des Tribunes (fast right): painted asphalt run-off outside.
    { side: 'L', from: ['sf', -150, 'end'], to: ['link1', 10, 'end'], runoff: 'asphalt', width: 26, barrier: 'tires' },
    { side: 'R', from: ['sf', -110, 'end'], to: ['link1', 0, 'end'], runoff: 'grass', width: 7, barrier: 'armco' },
    // Les Mélèzes (left then right, climbing).
    { side: 'R', from: ['link1', 10, 'start'], to: ['esseL', 25, 'end'], runoff: 'gravel', width: 18, barrier: 'tires' },
    { side: 'L', from: ['esseL', 30, 'start'], to: ['esseR', 45, 'end'], runoff: 'gravel', width: 22, barrier: 'tires' },
    // La Bascule (crest, right).
    { side: 'L', from: ['climb2', 25, 'start'], to: ['bascule', 45, 'end'], runoff: 'gravel', width: 24, barrier: 'tires' },
    { side: 'R', from: ['bascule', -10, 'start'], to: ['bascule', 10, 'end'], runoff: 'grass', width: 6.5, barrier: 'armco' },
    // Forest straight: guardrails close on both sides.
    { side: 'L', from: ['forest1', 60, 'start'], to: ['forest1', -120, 'end'], runoff: 'grass', width: 4.4, barrier: 'armco' },
    { side: 'R', from: ['forest1', 30, 'start'], to: ['forest1', -40, 'end'], runoff: 'grass', width: 4.4, barrier: 'armco' },
    // Chicane du Torrent (right, left, right): escape road straight on, gravel around the middle.
    { side: 'L', from: ['forest1', -120, 'end'], to: ['torrent2', 22, 'start'], runoff: 'asphalt', width: 21, barrier: 'tires' },
    { side: 'R', from: ['torrent1', 12, 'start'], to: ['torrent3', 30, 'end'], runoff: 'gravel', width: 15, barrier: 'tires' },
    { side: 'L', from: ['torrent2', 22, 'start'], to: ['torrent3', 20, 'end'], runoff: 'grass', width: 9, barrier: 'armco' },
    { side: 'L', from: ['forest2', 40, 'start'], to: ['kinkR', 0, 'end'], runoff: 'grass', width: 4.4, barrier: 'armco' },
    { side: 'R', from: ['forest2', 50, 'start'], to: ['kinkR', 0, 'end'], runoff: 'grass', width: 4.4, barrier: 'armco' },
    // Virage du Lac (hard braking, right): the deep gravel bed.
    { side: 'L', from: ['lacApproach', 25, 'start'], to: ['lac', 55, 'end'], runoff: 'gravel', width: 42, barrier: 'tires' },
    { side: 'R', from: ['lac', -30, 'start'], to: ['lac', 20, 'end'], runoff: 'grass', width: 8, barrier: 'armco' },
    // Lakeside: low rail on the water side, gravel outside the long left.
    { side: 'L', from: ['shore1', 55, 'start'], to: ['shore2', -40, 'end'], runoff: 'grass', width: 5, barrier: 'armco' },
    { side: 'R', from: ['shore1', 15, 'start'], to: ['promL', 30, 'end'], runoff: 'gravel', width: 14, barrier: 'tires' },
    { side: 'L', from: ['promLink', 0, 'start'], to: ['promR', 40, 'end'], runoff: 'gravel', width: 15, barrier: 'tires' },
    { side: 'R', from: ['shoreK', -25, 'end'], to: ['alpage', 45, 'end'], runoff: 'gravel', width: 16, barrier: 'tires' },
    // Le Belvédère (right, uphill).
    { side: 'L', from: ['shore2', 30, 'start'], to: ['belvedere', 45, 'end'], runoff: 'gravel', width: 23, barrier: 'tires' },
    { side: 'R', from: ['belvedere', -10, 'start'], to: ['belvedere', 15, 'end'], runoff: 'grass', width: 7, barrier: 'armco' },
    // Final sector: concrete walls close to the road.
    { side: 'L', from: ['belvedere', 45, 'end'], to: ['link2', 0, 'end'], runoff: 'asphalt', width: 3.2, barrier: 'wallFence' },
    { side: 'R', from: ['belvedere', 15, 'end'], to: ['chaletsApproach', 10, 'start'], runoff: 'asphalt', width: 3.2, barrier: 'wallFence' },
    { side: 'L', from: ['link2', 0, 'end'], to: ['chaletsApproach', 30, 'start'], runoff: 'asphalt', width: 13, barrier: 'tires' },
    // Chicane des Chalets (left, right, left).
    { side: 'R', from: ['chaletsApproach', 10, 'start'], to: ['chalets2', 12, 'start'], runoff: 'asphalt', width: 19, barrier: 'tires' },
    { side: 'L', from: ['chaletsApproach', 30, 'start'], to: ['chalets1', 0, 'start'], runoff: 'grass', width: 6, barrier: 'wallFence' },
    { side: 'L', from: ['chalets1', 0, 'start'], to: ['chalets3', 12, 'end'], runoff: 'gravel', width: 13, barrier: 'tires' },
    { side: 'R', from: ['chalets2', 12, 'start'], to: ['chalets3', 25, 'end'], runoff: 'grass', width: 7, barrier: 'wall' },
  ],

  sectors: [['forest1', 0, 'start'], ['lac', 0, 'end']],
  formationDistance: 560, flyingDistance: 894,
  straightModeZones: [
    { start: 5040, end: 395 }, // final chicane exit to Tribunes, across the line
    { start: 1620, end: 1910 }, // first Épicéas straight
    { start: 2270, end: 2600 }, // second Épicéas straight
  ],
  startGrid: { start: 0, poleBar: -10.3, rowGap: 16, poleSide: 1, gantry: 3 },

  // ---- world
  env: {
    kind: 'alpine',
    // FAR 2048^2 over 24.576 km, NEAR 2048^2 over 3.072 km (1.5 m texels), forest mask 1024^2 over the near map
    terrain: { center: [-667, -23], farSize: 24576, farRes: 2048, nearSize: 3072, nearRes: 2048, forestRes: 1024, leafSize: 48, levels: 10 },
    // Mountain envelope by compass direction, every 45 degrees clockwise from east (+X): [peak height, start radius, full radius]
    envelope: [
      [2500, 1500, 5600],   // E   the great wall that catches the alpenglow
      [1250, 2700, 7400],   // SE  the valley runs on
      [1500, 520, 4700],    // S   hillside the circuit climbs
      [1350, 900, 5200],    // SW
      [760, 4300, 9200],    // W   low ridge beyond the lake
      [430, 5200, 10800],   // NW  the notch where the sun goes down
      [2050, 3500, 7400],   // N   cliffs across the water
      [2300, 2100, 6200],   // NE
    ],
    // Lake outline (world x, z). The south-east shore follows the lakeside part of the circuit; the fill around the
    // road then forms the actual bank, so the water always ends a natural distance from the barriers.
    lake: {
      level: 0,
      before: [[-2050, 420], [-1700, 60], [-1560, -260], [-1470, -400]],
      shore: { from: ['lac', -8, 'start'], to: ['belvedere', 40, 'start'], step: 26, offset: 2 },
      after: [[-330, -1010], [-120, -1300], [140, -1750], [420, -2350], [200, -3100], [-700, -3600], [-2300, -3900],
        [-3900, -3500], [-4900, -2500], [-5200, -1300], [-4700, -300], [-3600, 350], [-2700, 560]],
    },
    // [from, to, bias, reach]: positive bias plants forest beside that stretch, negative clears it
    forest: [
      [['esseL', 0, 'start'], ['forest2', 0, 'end'], 0.55, 380],          // Les Mélèzes through the forest straight
      [['kinkR', 0, 'start'], ['lacApproach', -20, 'end'], 0.3, 200],
      [['telepherique', 0, 'start'], ['sf', 0, 'end'], -0.9, 330],        // stadium section stays open
      [['shore1', 0, 'start'], ['shore2', 0, 'end'], -0.35, 160],         // meadows by the lake
      [['belvedere', 0, 'start'], ['sweepL', 0, 'end'], 0.2, 240],
    ],
    // planted trees stay inside this ellipse around the terrain centre; beyond it the terrain shader paints forest
    trees: { ellipse: 1330, larches: [['link1', 0, 'start'], ['climb2', 0, 'end']] },
    snowLine: 1380, treeLine: 980,
    // Level building sites: centre (x, z), half extents (hx, hz) along world X / Z, height y, blend width (m).
    sites: [
      { name: 'paddock', x: -46, z: 50, hx: 37, hz: 245, y: 14.0, blend: 16 },
      { name: 'tribune', x: 33, z: 110, hx: 22, hz: 185, y: 14.0, blend: 14 },
    ],
  },

  // ---- venue (see src/world/trackside/trackside.js)
  venue: {
    grandstand: { a0: -46, a1: 262 },
    pits: { a0: -130, a1: 230, lane: [-186, 286], storeys: 2, paddock: 88 },
    // footbridges only where a real circuit has one: this circuit is fictional, so none
    bridges: [],
    // corner stands: [position, side (0 left, 1 right), gap behind the barrier, length, rows]
    stands: [
      [['tribunes', 40, 'start'], 0, 5, 108, 14], [['esseR', 30, 'start'], 0, 5, 84, 11], [['bascule', 35, 'start'], 0, 5, 84, 11],
      [['torrentA', 0, 'start'], 1, 5, 92, 12], [['lac', 20, 'start'], 0, 6, 124, 16], [['belvedere', 40, 'start'], 0, 5, 92, 12], [['chaletsA', 5, 'start'], 0, 5, 84, 12],
    ],
    // floodlight masts before and after these corners (and mid-corner on long ones): [segment id, side]
    lit: [['tribunes', 0], ['esseL', 1], ['esseR', 0], ['bascule', 0], ['torrent1', 0], ['torrentB', 1], ['lac', 0], ['promL', 1], ['promR', 0], ['alpage', 1], ['belvedere', 0], ['sweepL', 1], ['telepherique', 0], ['chalets1', 1], ['chaletsB', 0]],
    paddockMasts: { from: -160, to: 270, step: 86, side: 1, gap: 78, height: 30 },
    marshal: { every: 330 },
    boards: ['esseL', 'bascule', 'torrent1', 'lac', 'belvedere', 'chalets1', 'tribunes'],
    // paved ground beyond the barriers: areas and roads through points [metres along the start straight, metres left of it]
    paving: [
      { road: [[-190, 88], [90, 90], [330, 88], [430, 112], [560, 178]], width: 7 },
      { road: [[-30, 60], [-30, 92]], width: 9 }, { road: [[236, 60], [236, 92]], width: 9 }, { road: [[100, 60], [100, 100]], width: 14 },
      { area: [[-60, 100], [214, 100], [214, 176], [-60, 176]] },
      { road: [[-140, -74], [-230, -92], [-330, -150]], width: 7 },
    ],
    // houses: [anchor, [[ds, d, yaw, width, depth, height], ...]]
    houses: [
      [['chalets2', 0, 'start'], [[-40, -62, 0.3, 11, 8, 5.2], [10, -78, -0.2, 13, 9, 5.8], [60, -66, 0.5, 10, 7.5, 5.0], [-90, -84, 0.1, 12, 8, 5.4], [110, -90, -0.4, 14, 9, 6.0]]],
      [['promLink', 0, 'start'], [[0, 70, 0.4, 12, 8, 5.4], [60, 88, -0.3, 10, 7.5, 5.0]]],
    ],
    houseStyle: 'chalet',
  },

  signs: {
    banner: "CIRCUIT DU VAL D'ARVENNE",
    wordmark: "ALPENGLOW  ·  TROPHÉE DU VAL D'ARVENNE",
  },
};

export { ARVENNE };
