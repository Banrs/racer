// Fictional entry list shared by the race session and the paddock dressing.
import { lerp, srgbHex, srgbToLinear } from '../core/math.js';

function teamLivery(primary, accent) {
  const base = srgbHex(primary), trim = srgbHex(accent);
  return [base, trim, base.map((c) => lerp(c, 0.016, 0.86)), trim.map((c, i) => lerp(c, base[i] * 0.55 + 0.45, 0.50))];
}

// The same for a livery laid out in regions (render/carlivery.js): the dark parts, the body, a second dark, the band.
function regionLivery(primary, accent) {
  const [base, trim, dark] = teamLivery(primary, accent);
  return [dark.map((c) => c * 0.6), base, dark, trim];
}

const TYRE_COLORS = {
  soft: srgbHex('#fa202a'), medium: srgbHex('#ffcf24'),
  hard: srgbHex('#f3f5fc'), inter: srgbHex('#24c254'), wet: srgbHex('#2a7df0'),
};

// The sidewall marking of a car's tyres: its compound's (sim/compound.js ids) in a race with tyres that wear;
// otherwise a field that looks the part.
function tyreColor(slot, isPlayer, weather, compound) {
  if (TYRE_COLORS[compound]) return TYRE_COLORS[compound];
  if (weather === 'rain' || weather === 'storm') return TYRE_COLORS.inter;
  if (isPlayer || slot < 5) return TYRE_COLORS.soft;
  return slot % 2 === 0 ? TYRE_COLORS.medium : TYRE_COLORS.hard;
}

// Paints car i of the renderer's cars: a team's colours, or the works livery of the model itself (factory).
function paintCar(cars, i, model, { color, accent, pattern, factory, number }, tyre) {
  cars.setLivery(i, srgbHex(color), srgbHex(accent), pattern);
  if (cars.setLiveryColors && (model.textures?.livery || model.livery?.regions || model.class === 'f1')) {
    const colors = factory && model.livery?.colors ? model.livery.colors.map((rgb) => rgb.map(srgbToLinear)) : (model.livery?.regions ? regionLivery : teamLivery)(color, accent);
    cars.setLiveryColors(i, colors, tyre);
  }
  cars.setNumber?.(i, number);
}

const TEAMS = [
  { name: 'Alpenglow Works', primary: '#ff6a45', accent: '#101a30', patterns: [1, 3], numbers: [7, 8] },
  { name: 'Nordlicht Motorsport', primary: '#0fb5a6', accent: '#0b0d10', patterns: [0, 2], numbers: [11, 12] },
  { name: 'Scuderia Vento', primary: '#f2c81b', accent: '#1c1d21', patterns: [3, 1], numbers: [23, 24] },
  { name: 'Helvetia Hybrid', primary: '#f1f2ee', accent: '#c81e2a', patterns: [2, 0], numbers: [31, 32] },
  { name: 'Kestrel Racing', primary: '#0e4a2f', accent: '#d8b24a', patterns: [4, 2], numbers: [5, 6] },
  { name: 'Sakura Prototype', primary: '#f4f1f5', accent: '#e23a8e', patterns: [1, 4], numbers: [37, 38] },
  { name: 'Borealis Engineering', primary: '#1c53e0', accent: '#c9ced6', patterns: [0, 3], numbers: [50, 51] },
  { name: 'Atlas Endurance', primary: '#5b6068', accent: '#b9e61e', patterns: [4, 1], numbers: [63, 64] },
  { name: 'Mistral Sport', primary: '#7fc4ee', accent: '#11264d', patterns: [2, 3], numbers: [70, 71] },
  { name: 'Obsidian Racing', primary: '#0c0c0e', accent: '#c7743a', patterns: [0, 4], numbers: [93, 94] },
];
const DRIVERS = [
  ['YOU', 'You'], ['MAR', 'L. Marchetti'], ['LIN', 'E. Lindqvist'], ['HAR', 'S. Hartmann'], ['ROM', 'F. Romano'], ['NAV', 'C. Navarro'],
  ['BRG', 'H. Bergström'], ['KEL', 'M. Keller'], ['SIN', 'O. Sinclair'], ['THO', 'W. Thornbury'], ['ISH', 'N. Ishikawa'], ['TAN', 'B. Tanaka'],
  ['OKA', 'T. Okafor'], ['ADE', 'K. Adeyemi'], ['KOW', 'M. Kowalczyk'], ['NOV', 'I. Novak'], ['DEL', 'A. Delacroix'], ['LAU', 'V. Laurent'],
  ['FER', 'J. Ferreira'], ['CAS', 'G. Castellanos'],
];

export { teamLivery, regionLivery, tyreColor, paintCar, TEAMS, DRIVERS };
