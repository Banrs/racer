# RB17 r05 Blender archive

This source and its adapter reproduce the earlier r05 study. Current exterior work continues in the native JavaScript car. [Current handoff](../../../HANDOFF.md)

Units are metres. The origin is on the ground at the axle midpoint; X points to the tail, Y across the car, Z up.

## Layout

- `package.py`: wheelbase, tyre sizes, axle heights, half-tracks and ground plane.
- `coachwork_master.py`, `forebody_stations.py`, `nose_section.py`: the bicubic NURBS master and its transverse sections.
- `body.py`, `surfacing.py`, `cockpit_package.py`, `canopy.py`: the painted shell, openings, panel returns and cockpit.
- `sidepod.py`, `aero.py`, `exterior_details.py`: sidepods, wings, floor, diffuser, lamps and fittings.
- `wheels.py`, `wheel_tub.py`, `front_wheelhouse.py`, `suspension.py`: wheels, wheel bays and suspension.
- `paint_finish.py`, `studio.py`, `lighting_map.py`: materials, and the studio lights and camera saved in the `.blend`.
- `build.py`: builds everything, checks tyre clearance, writes the GLB and the `.blend`.
- `compact_glb.mjs`: reindexes the GLB with glTF-Transform (called by `build.py`).
- `verify.py`: triangle and vertex counts of the instanced GLB, including seams.
- `pack_alpenglow.py`, `check_alpenglow.mjs`: the game adapter and its check against the 500,000-triangle / 250,000-vertex budget.
- `check_coachwork.py`, `check_sidepod.py`, `check_forebody.py`, `check_front_fence.py`: self-intersection and clearance checks.
- `master_surface.py`: writes the NURBS master to a Rhino `.3dm`.

## Commands

Run from `assets/rb17/`.

```sh
blender -b --python-exit-code 1 -P model/build.py -- --output output
python3 model/verify.py output/rb17.glb output/model-report.json
python3 model/pack_alpenglow.py output/rb17.glb output/rb17-alpenglow.js
node model/check_alpenglow.mjs output/rb17-alpenglow.js output/rb17.glb > output/abi.json
blender -b output/rb17-master.blend --python-exit-code 1 -P model/check_sidepod.py -- output/sidepod-audit.json
blender -b --python-exit-code 1 -P model/check_forebody.py -- output/rb17.glb output/bonnet-clearance.json
python3 model/master_surface.py output/rb17-master-net.json output/rb17-master.3dm
```

`build.py --stage surface` builds the body without the small fittings.

## Archived r05 game adapter

`pack_alpenglow.py` produced `rb17-alpenglow.js` for an earlier game revision. That prototype loaded the script before startup and called the following before `getCarModel()`.

```js
await globalThis.RB17Alpenglow.install(__m["world/carslot.js"]);
```

The prototype passed `car: globalThis.RB17Alpenglow.physics` to `Game.start()`. The present game registers the procedural RB17 in its native catalogue. [Current registration](../../../src/world/carassets.js)
