// The garage: every car the game has, turning in the studio (game/studio.js), with the figures it is driven on.
// It is made from the car list alone (settings.js MENU_CARS), so a car added there appears by itself.
import { MENU_CARS, el } from './settings.js';
import { fact } from './browse.js';
import { carGroups, className, drivesAs, factRows } from '../game/carfacts.js';

// call: main.js's handlers (onStudio(id, dir) -> the studio's camera once the car stands there; null puts the player's own car back)
function createGarage({ settings, setSetting, call }) {
  let camera = null, free = null, open = false;
  const link = (text, href) => Object.assign(el('a', '', text), { href, target: '_blank', rel: 'noopener noreferrer' });
  const page = {
    name: 'garage', title: 'Garage',
    help: [[['←', '→'], 'D-pad', 'Car'], [['A', 'D'], 'R stick', 'Turn'], [['↑', '↓'], 'LT RT', 'Zoom'], [['Enter'], 'A', 'Select'], [['Esc'], 'B', 'Back']],
    groups: () => carGroups(MENU_CARS).map(({ label, cars }) => ({ label, items: cars })),
    current: () => settings.car,
    // (the car already stands there behind the title: the camera only glides to its place in this page)
    open(id) {
      open = true;
      Promise.resolve(call('onStudio', id)).then((c) => { if (!open) return; camera = c ?? null; if (camera && free) camera.frame = free; });
    },
    show(id, { kicker, name, facts, note, stage }, dir) {
      const car = MENU_CARS.find((c) => c.id === id);
      kicker.textContent = className(car); name.textContent = car.name;
      facts.replaceChildren(...factRows(car).map((row) => fact(...row)));
      const as = drivesAs(car);
      note.replaceChildren('Figures from the game’s own simulation' + (as ? ', which drives it as a ' + as : '') + '.');
      if (car.source) note.append(' Model: ', link(car.author, car.source), ', ', link(car.licence, car.licenceUrl), '.');
      stage.setAttribute('role', 'img'); stage.setAttribute('aria-label', car.name + ' in the studio');
      if (open) call('onStudio', id, dir);
    },
    layout(f) { free = f; if (camera) camera.frame = f; },
    look: {
      hold: () => camera?.hold?.(), drag: (...args) => camera?.drag(...args), release: (dt) => camera?.release(dt), zoom: (k) => camera?.zoomBy(k),
    },
    choose: (id) => setSetting('car', id),
    close() { if (open) { open = false; camera = null; call('onStudio', null); } },
  };
  return page;
}

export { createGarage };
