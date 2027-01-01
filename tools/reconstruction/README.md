# Circuit reconstruction

The four `src/assets/*_circuit.bin` files contain the race roads, kerbs, pit routes, walls, markings and surrounding ground. They are ready for `npm run build`. Python and the survey inputs are only needed to change the geometry. The older track generators and packed profiles have no role in this build. Val d'Arvenne keeps its own procedural road.

## Reproduce a survey

Use an empty local working directory when changing source products. These commands run from this directory with CPython 3.14. The default cache is the gitignored `research_notes/layout/` at the repository root. Set `ALPENGLOW_SURVEY` to an absolute path to keep a separate build. Allow roughly 25 GB for inputs and intermediate files, plus temporary space for downloaded point tiles.

```sh
python3 -m venv ../../research_notes/survey-venv
source ../../research_notes/survey-venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v test_reconstruction

# Acquire public observations once. Each command resumes using the same cache.
python sources.py osm spw26 spw24 ign25 ignir dop
python cloud.py de
python ranges.py
python relief.py
python relief.py mns

# Reconstruct all four courses and compare the output before installing.
python rebuild.py --out ../../research_notes/circuits
for f in ../../research_notes/circuits/*_circuit.bin; do
  cmp "$f" "../../src/assets/${f##*/}" || exit 1
done
```

`ranges.py` requests the octree nodes intersecting the French road corridor. A server that cannot return byte ranges can use the larger downloads via `python cloud.py fr`. The German reader crops full LAS tiles. Both retain individual observations, classifications and return values. Spa uses the Walloon laser-derived terrain and surface grids, with reduced resolution for narrow kerbs.

To rerun offline from identical observations, place only `acquire/`, `imagery/` and `raw/` in a fresh cache. OSM relations, current-year services and the tiles served at the same URL can change over time. Preserve these inputs for exact comparisons. A new flight can require revised controls. The 2023 RLP filenames and IGN campaign in this version refer to the surveys used for the committed build.

`python rebuild.py` writes directly to `src/assets/`. For an incremental edit use `--start` with the earliest affected stage. For example, changing a gravel footprint requires `--start mesh` because it also affects the extent of the triangulation. A change confined to the spread of a grass margin can use `--start materials`. Rebuild earlier stages for new observations. From the project root run `npm run build`, `npm run check` and `npm test` after installing a new set.

The version 7 circuit format preserves face order, winding and every quantized measurement. Each fan of triangles with the same minimum vertex predicts its two other indices from exposed edges of earlier fans. The last index can also refer to an adjacent face in the same fan. A column stores zigzag integers in byte planes. Its header gives the plane count in the upper bits and the number of cumulative sums in the low two bits. Height rows store differences across the road.

The bend at a station predicts the rotation of the left vector from one station back to one station ahead. The mean of two consecutive tangents predicts the next centreline point. We store integer corrections for both. A paint segment can borrow the end of another segment as its start. A zero start X encodes a relative segment index in Y, so literal nonnegative X values are stored one higher.

Most apron points lie on the staggered lattice from `mesh.Extent`. The encoder predicts the two lattice indices and the height of a triangle's last vertex by completing a [parallelogram](https://github.com/google/draco/blob/main/src/draco/compression/attributes/prediction_schemes/mesh_prediction_scheme_parallelogram_shared.h) across a shared edge. If that edge is unavailable, it uses the first vertex of the latest adjacent fan or the previous point.

The survey and local map projections are [conformal](https://proj.org/en/stable/operations/projections/tmerc.html). A cubic in the complex plane fitted on a 4096 m radius circle maps the lattice back to a predicted local position. Projecting that point onto the nearer road edge predicts its station and lateral offset. Corrections retain every millimetre of geometry and every centimetre of station and offset, including irregular pit vertices. Keep the arithmetic order in `pack.py` and `src/world/track/surveyedroad.js` synchronized. `test/survey-ground.test.mjs` checks the decoded arrays against the source survey.

The 32×32 ground-cover cores use 128 byte streams. The four high bits of the stream number record which of the left, upper, upper-left and upper-right cells touch a material boundary. The three low bits compare the left, upper and upper-left materials in pairs. The predictor continues the left material unless it matches the upper-left one, in which case it takes the upper material. Its distance nibble is always 15. Missing neighbours default to 240. Stream sizes are little-endian 32-bit counts. The edge rows and columns follow the streams as plain bytes.

The final pack uses Zopfli at five iterations and emits raw DEFLATE. `deflate.py` checks the decoded bytes and keeps the smaller file. Use it for the circuits after `tidy.mjs`, for the forest masks, and for Spa's float32 height planes.

When regenerating the original uint16 heightfields, convert each into a separate file with `python heights.py nurburgring original.bin ../../src/assets/nurburgring_heights.bin` or the corresponding `sarthe` command. The predictor uses six earlier heights and falls back to a three-point plane on the borders. The four preceding error codes determine a stream by the bit length of their sum. This separates flat fields from rough terrain. Stream counts occupy the first 33 little-endian words, followed by the low and high byte planes. The decoder restores the original 2 cm steps exactly.

## What to review

- `route.py` selects a search corridor in the national grid. `stripes.py` collects candidate paint and reflectance observations. `alignment.py`, `landmarks.py`, `ribbon.py` and `fairing.py` fit the two physical edges, constrain changes in width and suppress short-period heading errors. The paired section axis used for timing is derived afterwards. The flare at Bus Stop belongs to the left edge.
- `junctions.py` describes each road opening, shared paved area and separate line through it. `markings.py` joins the branches at surveyed tips and fits short cubic strokes in metres. `pit_controls.py`, `pitlanes.py` and `pitheight.py` provide distinct routes for the two Spa exits, Le Mans, T13 and the two approaches to the 24h pit lane. The unused GP loop remains behind its race-day barriers. Keep the fast-lane separators independent of the apron. Use `divider` for a taper and `splice` for a single continuous stroke across a change of survey frame. Rebuild from `materials` when changing the flush red and white blocks, since the contact field includes their paved footprint.
- `pavement.py` fits transverse heights. `kerbs.py` combines the observed runs, block spacing and measured excess heights with local engineering estimates. Both Nordschleife configurations share forest geometry. `walls.py` and the venue wall files define finite barrier runs for collisions and rendering.
- `mesh.py` joins each outer kerb row directly to a triangulated shoulder. The only open perimeter is buried in the surrounding terrain. The main road, kerbs and pits use this same surface for wheel contact. Distant terrain, woodland and existing trackside structures remain separate.
- `footings.py` computes `wallBase` at the collision vertices. It checks the race-facing ground against the back of the wall, uses exposed ground strips at steep banks and fits grade along each connected run. The same height guides the verge mesh and the visible wall. Keep gates open and opposing pit walls independent. Rebuild from `walls` after changing the tags used by Spa's pit faces. For a change confined to the height fit, rebuild from `mesh`.
- Each circuit's `venue.stadium` gives signed lap distances from the finish line and signal sites. `src/world/trackside/pitwall.js` lays the timing decks between surveyed walls. Spa's downhill garages (`garages.js`) follow the collision segments.
- `landcover.py` reads the paved ground beyond the barriers (paddocks, service roads, car parks, paths) off the orthophotos into `src/assets/*_paved.bin`, on 2.5 m cells. `src/world/terrain/grounds.js` draws it, and levels the land under the stands and paddocks.
- The upper storeys, stands, lighting and equipment are design interpretations. Review pit entry, the wall from both sides and the exit from driver height.
- The venue `*_beds.py` files specify the gravel outlines, hard aprons and grass interruptions. `bands.py` defines the painted fans. `materials.py` encodes their distances on half-metre cells with shared page borders. `loose_edges.py` limits fractional gravel to observed windows where grass and aggregate meet. The GPU and per-wheel simulation interpolate the same encoded fraction. Grip, resistance, disturbance and sink in the transition are gameplay estimates.
- `tidy.mjs` runs once on each packed file, after `pack.py`: it averages the edges of paving, turf and paint along the road, removes small islands and smooths each edge. The ground under flat painted kerbs stays as it is.
- Use `python inspect_map.py spa spw26 6780` for an exploratory view of the source imagery and search corridor. Its input is distance along the guide. For precise work use the projected metres of the relevant control plate or the final station arrays in `survey/`. Review both the aerial and the driver's view at merges and changes of grade.

## Checks and limits

`points.split` reserves roughly one observation in eleven by horizontal position. `surface_check.py` casts against the completed surface at those positions. The table shows the reference build's **absolute vertical residuals**, including above-ground returns in the check set. These values quantify agreement with observations from the same campaign. They do not establish survey accuracy, current-year resurfacing, friction or the exact height of a kerb.

| Layout | Check samples | Median | 95th percentile | 3D section axis |
| --- | ---: | ---: | ---: | ---: |
| Spa | 26,861 | 0.74 cm | 2.57 cm | 7,005.2 m |
| Le Mans | 544,673 | 2.14 cm | 6.82 cm | 13,622.1 m |
| Nordschleife | 273,244 | 1.01 cm | 3.24 cm | 20,820.1 m |
| Nürburgring 24h | 352,867 | 0.94 cm | 3.06 cm | 25,398.1 m |

The game measures horizontal station distances and stores the official lap lengths separately. The fitted axis is left at ground scale. Recent event diagrams and onboards inform route choices, timing, gates and visible details. Temporary installations, hidden edges and changes since the flights are approximations.

In `test/`, `barriers` checks wall grades, shared ends, clearance to ground and the rendered lower edges at both detail levels. It also checks the separate elevations at Spa’s pit wall, the bank in front of the downhill grandstand and the upper bed beside the final Nürburgring GP turn. `survey-ground` checks seams, triangle winding, tyre forces and the reduced meshes. `survey-paint` checks openings, pit stripes at quarter-metre intervals, local width regressions, the grid tangent and the contact surface under painted kerbs. `trackside` keeps the scenery out of the pit lanes, and `survey-race` drives all six access routes, starts, bankings and a race around the Nordschleife.

## References

- **Belgium** — Service public de Wallonie (SPW), [2021–22 LiDAR](https://geoportail.wallonie.be/lidar), [MNT](<https://geoportail.wallonie.be/catalogue/a004e570-99d6-4fe5-b83d-49b774409278.html>), MNS, 2024 and [spring 2026 orthophotos](<https://geoportail.wallonie.be/catalogue/0757bc5d-d918-47f4-8e70-8600c9286be5.html>). [FIA 2026 Belgian GP circuit and pit plans](<https://www.fia.com/system/files/decision-document/2026_belgian_grand_prix_-_competition_notes_-_circuit_map_pit_lane_drawing_emergency_exits_map_and_red_zone.pdf>), [competition notes](<https://www.fia.com/system/files/decision-document/2026_belgian_grand_prix_-_race_directors_competition_notes.pdf>) and [onboard at Bus Stop](https://www.youtube.com/watch?v=Y5llUL_TgxA&t=118s).
- **France** — IGN, [LiDAR HD](<https://geoservices.ign.fr/sites/default/files/2023-09/DC_LiDAR_HD_1-0_PTS.pdf>) and [BD ORTHO](<https://geoservices.ign.fr/sites/default/files/2025-04/DC_BDORTHO_2-0.pdf>) including infrared, Licence Ouverte / Etalab 2.0. [WEC 2026 briefing and timekeeping plan](<https://fiawec.alkamelsystems.com/Results_NoticeBoard/14_2026/03_24%20Hours%20of%20Le%20Mans/006_Doc%206%20-%20BRIEFING%20NOTES.pdf>), [ACO kerb notes](<https://www.24h-lemans.com/en/news/24-hours-of-le-mans-track-curbs-a-drivers-friend-and-foe-55357>) and [Ferrari onboard at Mulsanne](https://www.youtube.com/watch?v=kM_bSsPqMXc&t=1533s).
- **Germany** — © GeoBasis-DE / LVermGeoRP 2026 [Daten bearbeitet], [RLP open data](<https://lvermgeo.rlp.de/geodaten-geoshop/open-data/seite>), [DOP20](<https://lvermgeo.rlp.de/fileadmin/lvermgeo/pdf/produktblaetter/DOP.pdf>) and laser point clouds, [Datenlizenz Deutschland – Namensnennung – Version 2.0](https://www.govdata.de/dl-de/by-2-0). [2026 ADAC course plan](<https://www.24h-information.de/formulare/5620/Ausschreibung_ADAC_24h_NBR_Qualifiers_2026_genehmigt_low.pdf>), [GP configuration](<https://24h-information.de/formulare/5568/LOG_B_32_Fahrerbesprechung-deutsch-24h-2023.pdf#page=3>), [GP to Nordschleife onboard](https://www.youtube.com/watch?v=XBEl57BHb1k&t=92s) and [forest section onboard](https://www.youtube.com/watch?v=cghNQiz0NGM&t=1423s).
- **Search corridor** — © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), ODbL 1.0. Route identifiers and coordinate systems are listed in `sources.py`.

Photos, point clouds and video frames stay out of the game bundle and repository.
