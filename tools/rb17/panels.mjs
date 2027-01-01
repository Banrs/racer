// Print one fitted RB17 panel <name>, or pack a JSON file of updates into panelNets.json.br.
// Coordinates are millimetres. Keep them on the grid specified by step.
import { readFileSync, writeFileSync, renameSync } from 'node:fs';
import { brotliCompressSync } from 'node:zlib';
import { PANEL_DATA } from '../../src/world/cars/rb17/panelData.js';

function encode(name, { net, ...p }) {
  const rows = p.u.length + 4, cols = p.v.length + 4;
  if (!(Number.isFinite(p.step) && p.step > 0 && net.length === rows && net.every(row => row.length === 3 * cols))) {
    throw Error('Check grid scale and dimensions of ' + name);
  }
  // Reverse the two prefix sums in panelData.js, in reverse order.
  p.axes = [0, 1, 2].map(axis => {
    const values = net.flatMap(row => {
      const stations = [];
      for (let j = axis; j < row.length; j += 3) {
        const v = row[j] / p.step, point = Math.round(v);
        if (!Number.isFinite(row[j]) || !Number.isSafeInteger(point) || Math.abs(v - point) > 1e-6) {
          throw Error(`Off grid in ${name}: ${row[j]} mm`);
        }
        stations.push(point);
      }
      return stations;
    });
    for (let k = values.length - 1; k >= cols; k--) values[k] -= values[k - cols];
    for (let k = values.length - 1; k > 0; k--) if (k % cols) values[k] -= values[k - 1];
    return values;
  });
  return p;
}

const [panel, updates] = process.argv.slice(2);
if (panel === '--pack' && updates) {
  for (const [name, data] of Object.entries(JSON.parse(readFileSync(updates, 'utf8')))) {
    if (!Object.hasOwn(PANEL_DATA, name)) throw Error('Unknown panel ' + name);
    PANEL_DATA[name] = data;
  }
  const inputs = Object.fromEntries(Object.entries(PANEL_DATA).map(([name, p]) => [name, encode(name, p)]));
  const file = new URL('../../src/world/cars/rb17/panelNets.json.br', import.meta.url);
  const temp = new URL(file.href + '.part');
  writeFileSync(temp, brotliCompressSync(JSON.stringify(inputs)));
  renameSync(temp, file);
} else if (Object.hasOwn(PANEL_DATA, panel)) {
  const { net, ...data } = PANEL_DATA[panel];
  // One row per u station. Drop insignificant binary round-off in the text export.
  const lines = net.map(row => '      ' + JSON.stringify(row.map(x => +x.toFixed(6))));
  console.log(JSON.stringify({ [panel]: { ...data, net: [] } }, null, 2)
    .replace('"net": []', `"net": [\n${lines.join(',\n')}\n    ]`));
} else {
  console.log('Usage  node tools/rb17/panels.mjs <panel>  or  --pack <updates.json>\n' + Object.keys(PANEL_DATA).join(' '));
  if (panel) process.exitCode = 1;
}
