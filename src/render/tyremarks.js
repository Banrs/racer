// What is moulded and painted on a tyre's sidewall, as a strip that runs once round it: u = the angle, v = the radius from
// the bead (0) to the shoulder (1). r: how far the rubber stands out, g: paint, b and a: the means of both round the ring,
// which is all that is left of them on a wheel at speed. cars.js reads it for every car.
const SIZE = [2048, 64];

function tyreMarks() {
  const canvas = document.createElement('canvas'), [w, h] = [canvas.width, canvas.height] = SIZE;
  const layer = (draw) => {
    const x = canvas.getContext('2d', { willReadFrequently: true });
    x.setTransform(1, 0, 0, 1, 0, 0); x.fillStyle = '#000'; x.fillRect(0, 0, w, h);
    x.textAlign = 'center'; x.textBaseline = 'middle';
    draw(x);
    return x.getImageData(0, 0, w, h).data;
  };
  const text = (x, words, at, size, weight = 700) => {
    x.setTransform(1.39, 0, 0, -1, at[0] * w, at[1] * h);     // (a row is 1.22 mm of tyre, a column 0.88 mm; v grows outwards: the letters stand on the rim)
    x.font = `italic ${weight} ${size}px "Helvetica Neue", Arial, sans-serif`; x.fillStyle = '#fff'; x.fillText(words, 0, 1);
  };
  const names = (x) => { for (const u of [0.3, 0.8]) text(x, 'ALPENGLOW', [u, 0.55], 34, 800); };
  const painted = layer(names);
  const raised = layer((x) => {
    x.fillStyle = '#5a5a5a';
    for (const v of [0.07, 0.11, 0.15, 0.9, 0.94]) x.fillRect(0, Math.round(v * h), w, 1);
    names(x);
    for (const u of [0.08, 0.55]) { text(x, 'COMPETITION', [u, 0.62], 13); text(x, '31/71 R18   TUBELESS   NOT FOR HIGHWAY', [u, 0.38], 8, 500); }
  });
  const out = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) {
    let r = 0, g = 0;
    for (let i = y * w; i < (y + 1) * w; i++) { r += out[i * 4] = raised[i * 4]; g += out[i * 4 + 1] = painted[i * 4]; }
    for (let i = y * w; i < (y + 1) * w; i++) { out[i * 4 + 2] = r / w; out[i * 4 + 3] = g / w; }
  }
  return new ImageData(out, w, h);
}

export { tyreMarks };
