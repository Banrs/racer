// Material zones of the driver figure (one per vertex; a triangle takes the zone of its first vertex), shaded in
// render/people.js. The body asset (driverbody.js) carries 0..4, the helmet asset (helmetasset.js) 5..9.
const PZONE = {
  SUIT: 0,        // fireproof overall: woven aramid, team colours
  GLOVE: 1,       // gauntlet glove: suede palm, printed back
  BOOT: 2,        // racing boot upper
  SOLE: 3,        // boot sole: thin rubber
  BALACLAVA: 4,   // knitted fireproof hood over the neck
  SHELL: 5,       // helmet shell: painted, lacquered
  VISOR: 6,       // helmet visor: dark tinted, mirror-like
  TRIM: 7,        // rubber gaskets and edge beading, visor pivots
  PAD: 8,         // helmet lining and neck roll: dark fabric
  VENT: 9,        // recessed vent openings: near black
};

export { PZONE };
