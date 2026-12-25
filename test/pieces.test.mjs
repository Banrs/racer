// Long work cut into pieces (core/pieces.js): the pictures get their turn, and the outcome is the same.
import test from 'node:test';
import assert from 'node:assert/strict';
import { breathe, finish, inPieces, pace } from '../src/core/pieces.js';

const spin = (ms) => { const end = performance.now() + ms; while (performance.now() < end); };
function* job(steps, ms) { let sum = 0; for (let i = 0; i < steps; i++) { spin(ms); sum += i; yield; } return sum; }

test('a job in pieces gives way whenever a piece is used up, and ends with the same result', async (t) => {
  t.after(() => { pace.piece = Infinity; });
  let turns = 0, on = true;
  const others = () => { turns++; if (on) setImmediate(others); };
  setImmediate(others);
  pace.piece = 4;
  assert.equal(await inPieces(job(40, 1)), finish(job(40, 0)));
  assert.ok(turns >= 5, turns + ' turns');
  // (a step of its own counts toward the piece as well)
  spin(5); turns = 0; await breathe(); assert.ok(turns > 0);
  on = false;
});
test('while nothing moves, or the page is hidden, it runs straight through', async (t) => {
  t.after(() => { pace.piece = Infinity; delete globalThis.document; });
  let turns = 0; const timer = setInterval(() => { turns++; }, 0);
  pace.piece = Infinity; await inPieces(job(20, 1)); assert.equal(turns, 0);
  pace.piece = 1; globalThis.document = { hidden: true }; await inPieces(job(20, 1)); assert.equal(turns, 0);
  clearInterval(timer);
});
test('what goes wrong in a job comes out of it', async () => {
  function* broken() { yield; throw new Error('no ground'); }
  await assert.rejects(inPieces(broken()), /no ground/); assert.throws(() => finish(broken()), /no ground/);
});
