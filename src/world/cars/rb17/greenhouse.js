// Everything of carbon and glass above the painted shoulders: cowl, canopy, engine cover, mirrors and wiper.
// Car frame [s aft, w right, h up] in metres.
import { addFrame, addLinings } from './aperture.js';
import { sdfPolygon } from './cad.js';
import { GLASS_SINK, addCanopy } from './canopy.js';
import { SCREEN } from './canopyLines.js';
import { FIRST, skin } from './canopySkin.js';
import { addCowl, cowl } from './cowl.js';
import { creaseEdge } from './ductShape.js';
import { deckCourses, trough } from './engineCover.js';
import { addFittings } from './fittings.js';
import { addIntake } from './intake.js';
import { MIRROR_RADIUS, addMirrors } from './mirrors.js';
import { back } from './outline.js';
import { GH_S1, greenhouseEdge } from './package.js';
import { addSpine } from './spine.js';
import { PIPE } from './tailpipe.js';
import { addWiper } from './wiper.js';

// ---- The outer skin as other parts see it ----
// It is the cowl ahead of the windscreen and the hollow deck behind the tailpipe.
const DECK_FROM = PIPE.centre[0] + PIPE.run;
function outerSurface(s, w) {
  if (s < FIRST) return cowl;
  return s > DECK_FROM && w < creaseEdge(s) ? trough : skin;
}

// Length of the section at station s on the skin, from the centre line out to w.
const CHORDS = 24;
function girth(s, w) {
  let length = 0, last = skin.height(s, 0);
  for (let i = 1; i <= CHORDS; i++) {
    const h = skin.height(s, w * i / CHORDS);
    length += Math.hypot(w / CHORDS, h - last);
    last = h;
  }
  return length;
}

// The outer skin at station s and distance w from the centre: its point, normal and height. v is the share of the way round
// the section.
function ghEvalAtSW(s, w) {
  const half = greenhouseEdge(s).w, at = Math.min(Math.abs(w), half);
  const { p, n } = outerSurface(s, at).frame(Math.min(s, GH_S1), at);
  return { p, n, h: p[2], get v() { return half > 0 ? girth(s, at) / girth(s, half) : 0; } };
}

// Distance on the skin from the edge of the windscreen, negative inside it, at the share v of the section at station s.
const screenSide = SCREEN.filter(([, , tag]) => tag !== 'middle').map(([s, w]) => [s, girth(s, w)]);
const screenOutline = [SCREEN[0], ...back(screenSide.slice(1)).map(([s, x]) => [s, -x]), ...screenSide];
const windscreenTrim = (s, v) => sdfPolygon(s, v * girth(s, greenhouseEdge(s).w), screenOutline);

function addGreenhouse(mesh, glazing) {
  addCowl(mesh);
  addCanopy(mesh, glazing);
  addLinings(mesh);
  addFrame(mesh);
  addFittings(mesh);
  addIntake(mesh);
  addSpine(mesh);
  addMirrors(mesh);
  addWiper(mesh, ghEvalAtSW, GLASS_SINK);
}

export { MIRROR_RADIUS, addGreenhouse, deckCourses, ghEvalAtSW, windscreenTrim };
