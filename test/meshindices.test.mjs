import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readMeshIndices } from '../src/world/meshindices.js';

test('legacy deltas and recent references preserve the same triangle order and stream boundary', () => {
  const expected = [10, 12, 11, 10, 11, 82];
  for (const [recent, stream] of [
    [false, [20, 4, 1, 1, 2, 142, 1]],
    [true, [25, 9, 6, 1, 0, 147, 1]],
  ]) {
    const indices = new Uint32Array(expected.length);
    assert.equal(readMeshIndices(Uint8Array.of(0, ...stream, 255), 1, indices, recent), 1 + stream.length);
    assert.deepEqual([...indices], expected);
  }
  assert.throws(() => readMeshIndices(Uint8Array.of(0), 0, new Uint32Array(1), true), /reference/);
  assert.throws(() => readMeshIndices(Uint8Array.of(128), 0, new Uint32Array(1), false), /stream/);
});
