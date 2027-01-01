# Tools

Run `npm ci` before rebuilding. Use `npm run build` before launching a tool that opens the game.
The offline page has no external dependencies. `npm run check` can verify a clean checkout before installation.

For a smaller release, install `zopfli` in a Python environment and run `node tools/bake.mjs --compact`
followed by `node tools/build.mjs --compact`. Set `PYTHON` to select an interpreter. These steps try a
slower DEFLATE encoder for meshes and code and keep only verified size reductions. Both paths
preserve images, decoded modules and model data. The standard `npm run check` verifies either format.

| Tool | Use |
| --- | --- |
| `build.mjs` | `src/` to `Alpenglow.html` |
| `bake.mjs` | The cars and the driver to `src/assets/`: runs their generators, reads the scans in `cars/` and the body in `driver/`; `npm run build` starts it |
| `devserver.mjs` | Serves the repository to a browser and saves captures to `shots/` |
| `headless.mjs` | A race without a browser: speed, repeatability, the rivals' lap times (`--lap`) |
| `aidbench.mjs` | What the driving aids do on a flat pad (`skidpad.mjs`), per class and level |
| `bots.mjs`, `netlag.mjs` | Drivers for a race server; how late and how unsteady one sees another |
| `smoke.mjs`, `screens.mjs` | A network race, and pictures of the surveyed circuits, on software WebGPU (CI, by hand) |
| `menucheck.mjs`, `lenscheck.mjs`, `glasscheck.mjs`, `spraycheck.mjs`, `graphicsbench.mjs` | Checks and timings on a GPU, in Chrome |
| `outlines.mjs` | The circuits' outlines for the track selector, after a change to a circuit's track |
| `reconstruction/` | The surveyed circuits ([README](reconstruction/README.md)) |
| `rb17/`, `arete/` | The cars made in code ([RB17](../docs/RB17.md), [Arête](../docs/ARETE.md)) |
| `import_car.py`, `import_gt3.py`, `import_fbx.py` | The Ferraris' models, to `cars/`; then `bake.mjs` |
| `tailor_driver.mjs` | The drivers' overall, to `driver/`; then `bake.mjs` |

`gamepage.mjs` opens the game for the browser tools.

## Data whose tools are gone

The last commit with these tools is `8ba9094`: `git show 8ba9094:tools/<path>`.

**Terrain and woods around the surveyed circuits** (`*_heights.bin`, `*_forest.bin`, `src/world/circuits/*_terrain.js`), by
`survey/`. Row 0 is the southern edge, `x0`, `y0` the south-western node, in metres.

- *Heights* are float32 byte planes for Spa, and uint16 steps of `zStep` above `zMin` for the others. After generating a
  uint16 field with the old `survey/heightfield.py` use [the current packer](reconstruction/README.md) to convert it.
  `surveyedroad.js` reads the packed heights and forest masks (deflated, one bit per node, lowest first).
- *Le Mans* (`survey/sarthe_terrain.py`): IGN LiDAR HD ground model at 1 m, survey of January 2024, median of 5 m blocks, the lap and 700 m
  around it. Woods are canopy of 3 m and more without BD TOPO's buildings, from 0.1 ha, and 15 m clear of the lap.
- *Nürburgring* (`survey/nurburgring_terrain.py`): GeoBasis-RLP DGM1 of 2025, median of 6 m blocks, 1,000 m around the lap. Woods are
  DOM1 - DGM1 of 3 m and more where it is rough (roofs are flat), from 0.1 ha, and 15 m clear of the lap.
- *Spa* (`269f085`; no script was kept): SPW's ground model from the flights of 2021 and 2022, on 5 m.

**Bridges and buildings.** `*_overhead.js` were read off the point clouds; `survey/anchors/*_structures.json` has the evidence for
each. `sarthe_structures.js` holds OpenStreetMap footprints, moved onto the lap by a rigid fit. Edit the `.js` files.

**The drivers' body** (`import_driver.mjs`, output in `e13e68c`): MakeHuman's base mesh, default rig (163 bones brought down to 22, which
`bake/driverskin.mjs` spreads over the game's 73) and targets for a lean 1.77 m athlete, all CC0. `tailor_driver.mjs` starts from
that output and keeps its gloves, hood, collar and belt.
