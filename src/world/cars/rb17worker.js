// The RB17 and the Arête are built from code: about 2 s of CPU each, every time the game starts, and under 1 s more for
// their LODs. Where the page carries that code (core/worker.js: the built page) a worker each builds them, and the main
// thread goes on with the renderer and the circuit meanwhile. Anywhere else, or if a worker cannot run, the model is built
// here (and its LODs by Cars.init). Either way the same code runs, so the model is the same.
import { workerScript } from '../../core/worker.js';
import { buildModelLods } from '../../render/carlod.js';
import { ARETE_META, buildAreteCar } from './arete.js';
import { RB17_META, buildRB17Car } from './rb17.js';

const BUILDERS = { [RB17_META.id]: buildRB17Car, [ARETE_META.id]: buildAreteCar };

// The cars built from code, each as a promise of its model.
function buildCodeCars() {
  const script = workerScript();
  return Object.keys(BUILDERS).map((id) => buildOne(script, id));
}
async function buildOne(script, id) {
  if (script && typeof Worker === 'function') {
    try {
      return await buildInWorker(script, id);
    } catch (error) {
      console.warn(`Alpenglow: the car worker failed, so ${id} is built on the main thread.`, error);
    }
  }
  return BUILDERS[id]();
}

function buildInWorker(script, id) {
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
    worker.postMessage({ id });
  });
}

// In the car worker: builds the car it is asked for, and its LODs (model.lods, render/carlod.js), and sends
// them back in one message, so the LODs that are the body itself stay the same object; the arrays are moved, not copied.
function serve() {
  self.onmessage = async ({ data }) => {
    try {
      const model = BUILDERS[data.id]();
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

export { buildCodeCars, serve };
