import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { Script } from 'node:vm';

test('the bundled game parses as a classic browser script', () => {
  // The in-page module registry rewrites ES imports and exports. A valid
  // module can still produce invalid JavaScript during that transformation.
  const page = readFileSync(new URL('../Alpenglow.html', import.meta.url), 'utf8');
  const script = page.match(/<script>([\s\S]*?)<\/script>/);
  assert.ok(script, 'main game script');
  new Script(script[1], { filename: 'Alpenglow.html' });
});
