// The joints and edges drawn on the canopy, solved from 001 to 005 and 012 as points in mm [s aft, w right].
// Lines run from the front to the back; loops are the right half of the car, counterclockwise from above.
import { linspace, pchipPts } from './cad.js';
import { back, band, loop, split, through } from './outline.js';
import { skin } from './canopySkin.js';
import { JOINT } from './ductShape.js';
import { GH_S1, greenhouseEdge } from './package.js';
import { FOOT, GAP } from './intake.js';

// Open joints, metres: round the door, between glass and carbon, round the covers in the door, between fixed panels.
const SHUT = .0036, SEAT = .0015, GROOVE = .0027, SEAM = GAP;

// ---- Measured lines ----
// At the foot of the screen pillar both panes, the carbon strip beneath them and the joint across the strip meet (002, 012). At its head
// both panes meet the roof and the door.
const PILLAR_BASE = [-766.2, 485.6], PILLAR_HEAD = [-589.4, 299.2];
// The windscreen's edge from the middle of its foot to that corner, and the lip of the cowl that comes up to it from ahead.
const BESIDE_SCREEN = [
  [-1476, 168], [-1448, 191.3], [-1407, 224.7], [-1377, 245.3], [-1315, 282.2], [-1250, 314.8], [-1130, 366.6], [-964.7, 426], [-806.3, 474.4], PILLAR_BASE,
];
const GLASS_EDGE = through([[-1570, 0], [-1567, 31.8], [-1549.3, 85.4], [-1531.4, 115.2], [-1507, 141], ...BESIDE_SCREEN], { even: true });
const LIP = through([
  [-1643, 0], [-1640, 34], [-1635, 50], [-1626, 60], [-1612, 68], [-1590, 78], [-1577, 85.5], [-1560, 97], [-1530, 119.7], [-1503, 144.4], ...BESIDE_SCREEN,
], { even: true });
const ROOF_BOW = through([PILLAR_HEAD, [-598, 293.7], [-700.6, 211.9], [-755.8, 133.4], [-772.9, 90.9], [-784.9, 37.3], [-787.8, 0]], { even: true });
// The door's shut line: across the carbon strip, up the screen pillar, across the roof and down behind the side window.
const PILLAR_FOOT = through([[-766.7, 493.8], PILLAR_BASE]);
const PILLAR = through([PILLAR_BASE, [-750, 474], [-732, 462], [-716, 451.3], [-686.8, 427.6], [-626.9, 361], PILLAR_HEAD]);
const DOOR_TOP = through([
  PILLAR_HEAD, [-533.8, 177.2], [-496.6, 115], [-437.5, 85.7], [-360.9, 82.8], [-207.2, 83], [-71.6, 105.7], [-7.9, 135.9], [32.9, 180.2], [44.3, 241.2], [45.5, 379.9], [47.6, 535.7],
]);
// The side window's edge against the woven door, and along the sill.
const WINDOW_TOP = through([
  PILLAR_HEAD, [-560.6, 315.7], [-500, 342.1], [-440, 361.4], [-370, 378.4], [-305, 389.6], [-239.4, 398.7], [-193.5, 405.9], [-169.9, 411.4], [-150, 418.5],
  [-130, 429.1], [-109.7, 442.6], [-70, 470.3], [-30, 496.1], [10.4, 520.3], [33, 534.2], [44, 540.8],
]);
const WINDOW_SILL = through([
  PILLAR_BASE, [-740, 492.3], [-700, 501.8], [-655, 511.3], [-600, 520.9], [-535, 530], [-470, 537.2], [-400, 543], [-330, 547], [-260, 549.3], [-190, 549],
  [-125, 546.6], [-60, 542.3], [-10, 537.5], [44, 531.1],
]);
// The clear glass inside the black border, printed on the inner face: seen there, GLASS under the skin, in 001 to 004, 007 and 012.
const CLEAR_SCREEN = through([
  [-922.6, 0], [-921, 21.4], [-910, 57.3], [-873.2, 84], [-823.3, 116], [-778.8, 169.3], [-741.9, 215], [-708, 253], [-677.5, 292], [-671.5, 332],
  [-685, 364], [-709, 389.5], [-739, 412], [-768, 431], [-797, 443.5], [-827, 447], [-862, 443.5], [-952, 418], [-1055, 379.5], [-1172, 331.5], [-1275, 283],
  [-1353, 238], [-1425, 188.5], [-1475, 145], [-1512, 94], [-1534, 42], [-1541, 0],
], { even: true });
const [CLEAR_BACK, CLEAR_FRONT] = [CLEAR_SCREEN[0], CLEAR_SCREEN.at(-1)].map(([s]) => s);     // where it crosses the middle
const CLEAR_WINDOW = through([
  [-665, 496], [-659, 501], [-645, 505.5], [-600, 513.5], [-520, 524], [-430, 533], [-330, 541], [-240, 544], [-150, 540.5], [-75, 535], [-48, 531.5], [-37, 527],
  [-36.5, 520.5], [-47, 512], [-78, 495.5], [-112, 473], [-146, 450], [-180, 430.5], [-225, 415], [-294, 404.5], [-400, 387], [-490, 368], [-525, 362.5],
  [-544, 370], [-565, 396], [-592, 429], [-626, 462], [-650, 481], [-662, 490],
], { closed: true });

// The cover over the roof hinge, 23 mm wide and square at its ends, lies across the shut line.
const HINGE = band(skin, through([[-686.5, 198.7], [-622, 247.5], [-541, 293], [-466, 323.8], [-426.5, 336.3]]), .0125, .0078, 'groove');
// The door handle: a flush paddle at the door's rear edge and the recess in the engine cover to reach behind it. One line goes round
// both, from the recess's tip forward along the outboard edge and back along the inboard one (003 to 007, 012).
const HANDLE = through([
  [151, 441.6], [149.4, 444.2], [145, 446.1], [130, 450.4], [100, 458.4], [70, 465.2], [47, 469.9], [38, 471.3], [31, 471.2], [25.4, 469.4],
  [20, 466.3], [10, 458.5], [0, 448.4], [-5, 442.4], [-6.9, 438.4], [-4.6, 435], [0, 432.7], [6, 431], [20, 429.8], [45, 428.4],
  [70, 426.7], [95, 425.7], [115, 425.7], [130, 427], [139, 429.7], [145.6, 433.8], [149.6, 438.2],
], { closed: true });
const PADDLE = loop(skin, [HANDLE, 'groove']);

// The roof carries the intake. Its rear edge leaves the duct at the joint, runs out and forward to the corner of the door (005, 007, 012).
const TOE = through([[14, 165], [33, 169.4], [58, 173.6], [86, 177.5], [108, 178.6], [124, 175.8], [134, 168], [137, 158.6], [137, 150], [137, 130]]);
const CORNER_PIECE = through([[-742, 168.4], [-710, 168], [-684, 168], [-658.6, 172], [-633, 183.6], [-607, 197], [-581.5, 209.6], [-550, 226]]);
// A flange of the painted clam shows beside the engine cover. Its width in plan, mm, along the car in metres.
const flange = pchipPts([
  [.030, 5.6], [.150, 6.2], [.300, 7.6], [.400, 10.3], [.490, 12], [.600, 11.1], [.750, 10.2], [1, 9.4], [1.2, 10.1], [1.5, 10.5], [1.8, 10.5], [2, 11.7], [GH_S1, 12.9],
]);

// ---- Lines along the car and across it ----
const dense = (from, to, step, least = 1) => linspace(from, to, least + Math.ceil(Math.abs(to - from) / step));
const middle = (from, to) => dense(from, to, .002, 2).map(s => [s, 0]);
const sill = (from, to) => dense(from, to, .0015).map(s => [s, greenhouseEdge(s).w]);
const tail = (from, to) => sill(from, to).map(([s, w]) => [s, w - flange.eval(s) / 1000]);
const across = (s, from, to) => dense(from, to, .002).map(w => [s, w]);

// ---- The lines cut where they meet ----
const [WINDOW_EDGE] = split(WINDOW_TOP, WINDOW_SILL), [WINDOW_BASE] = split(WINDOW_SILL, WINDOW_TOP);
const [DOOR_ROOF, JAMB] = split(DOOR_TOP, TOE), [, TOE_LINE] = split(TOE, DOOR_TOP);
const DOOR_FOOT = DOOR_TOP.at(-1)[0];        // station of the shut line's end at the sill

// ---- Panes ----
// The border of the screen is open on the centre line; its `clear` edge is where the black ends.
const SCREEN_REST = [[back(ROOF_BOW), 'seat'], [back(PILLAR), 'shut'], [back(GLASS_EDGE), 'seat']];
const SCREEN = loop(skin, [middle(-1.570, -.7878), 'middle'], ...SCREEN_REST);
const SCREEN_BORDER = loop(skin, [middle(-1.570, CLEAR_FRONT), 'middle'], [back(CLEAR_SCREEN), 'clear'], [middle(CLEAR_BACK, -.7878), 'middle'], ...SCREEN_REST);
const WINDOW = loop(skin, [WINDOW_EDGE, 'seat'], [back(WINDOW_BASE), 'seat'], [PILLAR, 'shut']);
const WINDOW_CLEAR = loop(skin, [back(CLEAR_WINDOW), 'clear']);

// ---- Carbon ----
const ROOF = loop(skin,
  [middle(-.7878, FOOT[0][0]), 'middle'],
  [[FOOT[0], [.05, .10], [JOINT, .15]], 'foot'],
  [back(split(TOE_LINE, [[.13, .15], [.14, .15]])[0]), 'seam'],
  [back(DOOR_ROOF), 'shut'],
  [ROOF_BOW, 'seat']);
const DOOR = loop(skin,
  [DOOR_TOP, 'shut'],
  [sill(DOOR_FOOT, PILLAR_FOOT[0][0]), 'sill'],
  [PILLAR_FOOT, 'shut'],
  [WINDOW_BASE, 'seat'],
  [back(WINDOW_EDGE), 'seat']);

// ---- The openings as the mouldings on the inside see them ----
// The door above the carbon strip, the shell round the screen and over the roof, and its end over the bulkhead.
const DOOR_EDGE = [...PILLAR, ...DOOR_TOP.slice(1)];
const SHELL_START = -1.600, DOOR_START = -.750, JAMB_S = .020, LAST = .200;
const [ROOF_RAIL, JAMB_RAIL] = split(DOOR_TOP, [[JAMB_S, .1], [JAMB_S, .3]]);
const INNER_DOOR = loop(skin, [DOOR_EDGE.filter(([s]) => s > DOOR_START), 'shut'], [sill(DOOR_FOOT, DOOR_START), 'sill']);
const INNER_SHELL = loop(skin,
  [middle(SHELL_START, CLEAR_FRONT), 'middle'],
  [back(CLEAR_SCREEN), 'clear'],
  [middle(CLEAR_BACK, JAMB_S), 'middle'],
  [across(JAMB_S, 0, ROOF_RAIL.at(-1)[1]), 'end'],
  [back(ROOF_RAIL), 'shut'],
  [back(PILLAR), 'shut'],
  [back(PILLAR_FOOT), 'shut'],
  [sill(PILLAR_FOOT[0][0], SHELL_START), 'sill'],
  [across(SHELL_START, greenhouseEdge(SHELL_START).w, 0), 'end']);
const INNER_REAR = loop(skin,
  [middle(JAMB_S, LAST), 'middle'],
  [across(LAST, 0, greenhouseEdge(LAST).w), 'end'],
  [sill(LAST, DOOR_FOOT), 'sill'],
  [back(JAMB_RAIL), 'shut'],
  [across(JAMB_S, JAMB_RAIL[0][1], 0), 'end']);

export { CORNER_PIECE, DOOR, DOOR_EDGE, GLASS_EDGE, GROOVE, HANDLE, HINGE, INNER_DOOR, INNER_REAR, INNER_SHELL, JAMB, LIP, PADDLE, PILLAR_FOOT, ROOF, SCREEN, SCREEN_BORDER, SEAM, SEAT, SHUT, TOE_LINE, WINDOW, WINDOW_CLEAR, middle, sill, tail };
