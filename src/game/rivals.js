// The rivals as drivers: each of the nineteen (game/teams.js DRIVERS, ids 1..19) has a way of racing that stays theirs
// from race to race. A style sets the traits the AI already drives by (sim/ai.js: aggression in attack and defence,
// patience behind another car, consistency under pressure, confidence on the brakes) and three things the race
// adds to them (sim/race.js opts.drivers): how the driver goes in the rain (wet), how the tyres last under them
// (tyres) and what a single lap alone is worth to them (quali: game/qualifying.js). The last three run from -1 to 1
// around a driver with no bias. The engineer has a word about each when they are near (game/engineer.js).
import { clamp, mulberry32 } from '../core/math.js';
import { DRIVERS } from './teams.js';

// label, what the paddock says of the style, the engineer's word when one is ahead and when one is behind,
// then [aggression, patience, consistency, lateBrake, wet, tyres, quali]
const STYLES = {
  brakes: ['Late braker', 'Brakes later than anyone, and runs deep doing it.', 'Runs deep on the brakes: cut back on the exit', 'A late braker: cover the inside', [0.85, 0.3, 0.62, 0.95, 0, -0.3, 0.3]],
  charger: ['Hard charger', 'Attacks from the first corner and pays for it in tyres.', 'Hard on the tyres: the pace will fall away', 'A hard charger: expect the lunge', [0.95, 0.1, 0.5, 0.8, -0.2, -0.8, 0.4]],
  metronome: ['Metronome', 'The same lap every lap. Does not make the mistake you are waiting for.', 'Will not crack: you have to make the move', 'No mistakes coming from behind: hit your marks', [0.45, 0.7, 0.97, 0.4, 0.2, 0.4, -0.2]],
  rain: ['Rain master', 'Finds grip on a wet track where nobody else looks.', 'Quickest when it is wet: watch the line they take', 'Strong in the wet: keep it tidy', [0.6, 0.55, 0.8, 0.55, 1, 0.2, 0]],
  tyres: ['Tyre whisperer', 'Gentle on the tyres, and quickest when everyone else’s are gone.', 'Saves the tyres for the end: pass early', 'Easy on the tyres: stronger late in the race', [0.4, 0.8, 0.85, 0.35, 0.2, 1, -0.4]],
  onelap: ['One-lap specialist', 'A front-row regular on Saturday. Sunday is harder.', 'Quicker over one lap than a race: keep the pressure on', 'Quick alone, less so in a fight: hold your line', [0.6, 0.45, 0.68, 0.6, -0.3, -0.5, 1]],
  wall: ['The wall', 'Places the car exactly where you wanted to go.', 'Defends hard: set the pass up a corner early', 'Firm in a fight: cover once and commit', [0.9, 0.9, 0.8, 0.45, 0, 0, 0]],
  shadow: ['Shadow', 'Sits in your mirrors for laps and waits.', 'Use the tow', 'Waits for your mistake: do not give one', [0.5, 1, 0.9, 0.7, 0.1, 0.3, -0.1]],
  wild: ['Wild card', 'Brilliant or in the gravel, sometimes in the same lap.', 'Cracks under pressure: fill the mirrors', 'Unpredictable: leave a car’s width', [0.8, 0.2, 0.3, 0.7, -0.6, -0.4, 0.2]],
};
// the style of each driver, by id (0: the player)
const STYLE_OF = [null, 'brakes', 'rain', 'metronome', 'charger', 'onelap', 'tyres', 'wall', 'shadow', 'wild',
  'metronome', 'brakes', 'charger', 'rain', 'wall', 'wild', 'onelap', 'tyres', 'shadow', 'charger'];

// One rival: { id, style (the label), about, ahead, behind, aggression, patience, consistency, lateBrake (0..1),
// wet, tyres, quali (-1..1) }. Two drivers of a style differ a little (drawn from the id), never from race to race.
const RIVALS = DRIVERS.map((_, id) => {
  const key = STYLE_OF[id];
  if (!key) return null;
  const [style, about, ahead, behind, t] = STYLES[key], r = mulberry32(id * 0x9e3779b1 + 77), j = (v, lo, hi) => clamp(v + (r() - 0.5) * 0.12, lo, hi);
  return Object.freeze({ id, style, about, ahead, behind, aggression: j(t[0], 0.3, 1), patience: j(t[1], 0, 1), consistency: j(t[2], 0, 1), lateBrake: j(t[3], 0, 1),
    wet: j(t[4], -1, 1), tyres: j(t[5], -1, 1), quali: j(t[6], -1, 1) });
});
const rivalOf = (id) => RIVALS[id] || null;

export { RIVALS, rivalOf };
