// Small actuator in the bay under the tail, on the left only: a tube with a cap on top, the bar beside it and two arms that
// carry ball joints. Outlines from 009, distances along the car from 007 and 008. Car frame [s aft, w right, h up].
import { ZONE } from '../../carslot.js';
import { emitRevolve } from './cad.js';
import { CREASE, bar, block, loft } from './rearShapes.js';

function addBayActuator(mesh) {
  const bright = { zone: ZONE.MACHINED, mirror: false };
  const turned = (from, to, rows, sides) => bar(mesh, from, to, rows, sides, bright);
  const box = (s, w, h) => block(mesh, [s, w, h], .0004);

  // tube, collar and cap with its pin
  turned([2.2190, -.1296, .4520], [2.2190, -.1296, 1], [[0, .0032], [.0008, .0039], [.0642, .0039], [.0650, .0032]], 16);
  turned([2.2170, -.1300, .5285], [2.2170, -.1300, 1], [[0, .0060], [.0008, .0067], [.0090, .0067]], 20);
  turned([2.2170, -.1308, .5385], [2.2170, -.1308, 1], [[0, .0068], [.0008, .0075], [.0128, .0075], [.0140, .0063]], 20);
  turned([2.2170, -.1314, .5520], [2.2170, -.1328, .5650], [[0, .0019], [.0060, .0017], [.0110, .0010], [.0131, .0004]], 10);

  // bar with its raised strip, and the foot below
  box([2.2140, 2.2222], [-.1175, -.1055], [.4520, .5170]);
  box([2.2140, 2.2222], [-.1175, -.1055], [.4215, .4410]);
  for (const h of [.4400, .5160]) box([2.2150, 2.2218], [-.1095, -.1056], [h, h + .0045]);
  box([2.2130, 2.2200], [-.1145, -.1080], [.4120, .4218]);

  // arms, ball joints and their links
  for (const [s, h] of [[2.2270, .5236], [2.2300, .4476]]) {
    turned([s, -.1290, h], [s, 0, h], [[0, .0013], [.0110, .0013]], 8);
    turned([s, -.1183, h], [s, 0, h], [[0, .0016], [.0004, .0020], [.0124, .0020], [.0128, .0016]], 10);
  }
  for (const [s, h] of [[2.2290, .5297], [2.2300, .4412]]) emitRevolve(mesh, [s, -.1317, h], 's', [{ r: .0013, a: -.0030 }, { r: .0042, a: -.0030, sharp: true },
    { r: .0042, a: .0016 }, { r: .0036, a: .0023, sharp: true }, { r: .0013, a: .0023, sharp: true }], 16, bright);
  // The collar would shine through the upper eye.
  bar(mesh, [2.2262, -.1317, .5297], [2.2270, -.1317, .5297], [[0, .0015], [.0008, .0015]], 6, { zone: ZONE.TRIM, mirror: false });
  turned([2.2290, -.1316, .5258], [2.2290, -.1313, .5070], [[0, .0016], [.0141, .0018], [.0161, .0012], [.0188, .0009]], 8);
  turned([2.2300, -.1317, .4445], [2.2270, -.1313, .4660], [[0, .0016], [.0217, .0016]], 8);
  turned([2.2200, -.1180, .5290], [2.2200, 0, .5290], [[0, .0012], [.0090, .0012]], 8);
  box([2.2160, 2.2230], [-.1096, -.1055], [.5262, .5312]);

  // bolts on either side of the cap
  for (const [from, to] of [[-.1570, -.1445], [-.1180, -.1085]]) turned([2.2175, from, .5446], [2.2175, to, .5446], [[0, .0021], [to - from, .0021]], 10);
  box([2.2135, 2.2205], [-.1630, -.1600], [.5412, .5472]);
  box([2.2135, 2.2205], [-.1030, -.1000], [.5405, .5470]);

  // strap with a flared end, and the dark plate that carries it all
  const cut = (outline, front, back, zone) => loft(mesh, [front, back].map(s => [...outline, outline[0]].map(([w, h]) => [s, w, h])), { zone, mirror: false, crease: CREASE });
  cut([[-.1590, .5410], [-.1552, .5410], [-.1550, .5670], [-.1538, .5725], [-.1515, .5752], [-.1570, .5792], [-.1582, .5770], [-.1590, .5670]], 2.2183, 2.2207, ZONE.MACHINED);
  cut([[-.1640, .4300], [-.1640, .5750], [-.1350, .5600], [-.0990, .5400], [-.0990, .4180], [-.1350, .4180]], 2.1960, 2.2035, ZONE.TRIM);
}

export { addBayActuator };
