// What the menus and the race need to know of the cars drawn in code. Their generators (rb17.js, arete.js) are
// not part of the game: tools/bake.mjs runs them and keeps what they make.
const RB17_META = {
  id: 'redbull_rb17',
  name: 'Red Bull RB17',
  shortName: 'RB17',
  class: 'track',
  primary: '#c4cad4',
  accent: '#0c1c3d',
  pattern: 5,
  asset: 'redbull_rb17.bin',
};

const ARETE_META = {
  id: 'alpenglow_arete_gt3',
  name: 'Alpenglow Arête GT3',
  shortName: 'Arête GT3',
  class: 'gt3',
  primary: '#d8d3c8',
  accent: '#d2452a',
  pattern: 0,
  livery: { regions: true, colors: [[.045, .05, .06], [.87, .86, .83], [.055, .075, .15], [.95, .27, .13]] },
  dims: { useForPhysics: true, wheelbase: 2.7, trackF: 1.716, trackR: 1.716, wheelRadius: 0.34, wheelRadiusR: 0.355, length: 4.79, width: 2.22, bodyworkWidth: 2.05, height: 1.39 },
  asset: 'alpenglow_arete_gt3.bin',
};

export { RB17_META, ARETE_META };
