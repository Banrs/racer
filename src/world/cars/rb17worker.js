// The RB17 is built from code: about 4 s of CPU each time the game starts, and 1 s more for its LODs. Where the page
// carries that code (core/worker.js: the built page) a worker builds both, and the main thread goes on with the
// renderer and the circuit meanwhile. Anywhere else, or if the worker cannot run, the model is built here (and its LODs
// by Cars.init). Either way the same code runs on the same bytes, so the model is the same.
import { assetBytes } from '../../core/assets.js';
import { workerScript } from '../../core/worker.js';
import { buildModelLods } from '../../render/carlod.js';
import { buildRB17Car } from './rb17.js';

async function buildRB17() {
  const panels = await assetBytes('rb17_panels.bin');
  const script = workerScript();
  if (script && typeof Worker === 'function') {
    try {
      return await buildInWorker(script, panels);
    } catch (error) {
      console.warn('Alpenglow: the car worker failed, so the RB17 is built on the main thread.', error);
    }
  }
  return buildRB17Car({ panels });
}

function buildInWorker(script, panels) {
  const url = URL.createObjectURL(new Blob([script], { type: 'text/javascript' }));
  return new Promise((resolve, reject) => {
    let worker = null;
    const end = (settle, value) => { worker?.terminate(); URL.revokeObjectURL(url); settle(value); };
    try {
      worker = new Worker(url);
    } catch (error) {
      end(reject, error);                              // (a page whose policy forbids workers from blob: URLs)
      return;
    }
    worker.onmessage = ({ data }) => (data.error ? end(reject, new Error(data.error)) : end(resolve, data.model));
    worker.onerror = (event) => { event.preventDefault(); end(reject, new Error(event.message || 'the car worker did not start')); };
    worker.onmessageerror = () => end(reject, new Error('the car worker sent a model that could not be read'));
    const copy = panels.slice();                       // (the bytes stay here for a build on the main thread)
    worker.postMessage({ panels: copy }, [copy.buffer]);
  });
}

// In the car worker: builds the RB17 from the bytes it is sent, and its LODs (model.lods, render/carlod.js), and sends
// them back in one message, so the LODs that are the body itself stay the same object; the arrays are moved, not copied.
function serve() {
  self.onmessage = async ({ data }) => {
    try {
      const model = await buildRB17Car({ panels: data.panels });
      model.lods = buildModelLods(model);
      self.postMessage({ model }, [...buffersOf(model)]);
    } catch (error) {
      self.postMessage({ error: String(error?.stack || error) });
    }
  };
}
// The buffers behind a model's typed arrays, once each.
function buffersOf(value, found = new Set()) {
  if (ArrayBuffer.isView(value)) found.add(value.buffer);
  else if (value && typeof value === 'object') for (const v of Object.values(value)) buffersOf(v, found);
  return found;
}

export { buildRB17, serve };
