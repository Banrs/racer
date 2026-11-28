# Multiplayer plan: LAN first, then the private Mac server

Status: plan, 2026-11-28. Nothing here is built yet.

## Decisions

These are the user's answers from 2026-11-28.

| Question | Decision |
| --- | --- |
| Source | Unbundle `Alpenglow.html` into `src/` ES modules, with a build script that reproduces the file byte for byte. This copy replaces the one kept outside the repository. |
| Car physics | Each player's browser simulates its own car, as esports racing titles do. The server runs the AI cars and race control. |
| First milestone | Ghost racing: a shared race with no contact between a human car and any other car. Contact comes in milestone 2. |
| Field | Net code sized for a full grid of 20 humans. About 4 humans is the expected case, with AI filling the rest. |
| Devices | Desktop only: Chrome/Edge on Windows and Linux, Safari and Chrome on macOS. No mobile. |
| Internet access | Tailscale, for the private Mac server. |
| Testing | Automated tests run in the cloud session. The user tests on several real machines once a milestone is done. All work goes through a PR. |

## What the current code gives us

Findings from reviewing the 2026-11-28 build (commit `17e64fb`):

- **The sim runs without a browser.** `sim/*`, `world/track.js`, `world/surveyedroad.js`, `world/runoff.js`, `world/circuits/*` and `core/math.js` never touch `window`, `document`, the GPU or storage. A 20-car race extracted from the bundle runs in Node 22. In the cloud container it runs at 9–10× real time on one core, and the user's machines are 10–25× faster than that container. Building a track takes 0.04–0.9 s there, and building a `Race` takes 0.8–2 s, almost all of it the racing line.
- **Fixed-step physics.** `race.step(dt)` runs fixed 1/360 s substeps from an accumulator. `race.alpha`, `car.savePrev()` and `car.sampleRender()` interpolate for rendering.
- **Seeded randomness.** Every random draw in the sim is seeded (`mulberry32` per race, car and AI driver). Two runs in the same JS engine give the same state hash. `Math.random()` is used only for cosmetic things: the demo camera and gravel bits.
- **Plain data at the edges.** Input is a plain object (`steer, throttle, brake, handbrake, boost, shiftUp, shiftDown, keyboardSteer`). Shaping happens in `game/input.js`, before the sim sees it. Race events are a queue of plain objects.
- **A narrow interface to the game.** `Game` reads the race through `race.cars`, `order`, `phase`, `alpha`, `events`, `startLights`, `timeToGreen`, `time` and `player`. Render, audio and effects read fields on `Car` objects.
- **An existing car snapshot.** `game/flashback.js` already snapshots and restores a car's full dynamic state, using a `SKIP` list of references and scratch fields.

### Gaps

1. **No source in the repository.** This is fixed in phase 0.
2. **`Race` assumes one human.** `playerIndex`, `player`, `_input`, `_prevUp`/`_prevDown`, `_earlyRelease`, `_humanAssists`, `playerControl` and `respawnPlayer()` all assume a single human. So do the overtake events, and `_finish()`, which ends the session when *the* player finishes.
3. **JS engines differ.** Chrome (V8) and Safari (JavaScriptCore) do not promise identical `Math.sin`/`exp`/`pow` results. Lockstep or deterministic replay across browsers is therefore out, and the design syncs state instead.
4. **WebGPU needs a secure context.** `http://192.168.x.x` gives other machines no `navigator.gpu`, so the server must serve HTTPS. The claude.ai artifact cannot reach a LAN server either, so multiplayer runs from the server's own copy.
5. **Browsers cannot listen for connections.** A game needs a server process.
6. **Hidden tabs.** Browsers throttle `requestAnimationFrame` in hidden tabs, so a player's own car would stop simulating. The car must be handed to the AI while its tab is hidden.

## Architecture

```
            ┌──────────────────────────── server (Node 22, any PC or the Mac) ────────────────────────────┐
            │  HTTPS: serves Alpenglow.html       WSS: lobby + race traffic (same origin)                  │
            │  Session: headless Race from src/sim — AI cars, formation, lights, timing, classification     │
            │           human cars are 'remote': state injected from their owners, never stepped here       │
            └───────────────▲───────────────────────────────────────────────┬─────────────────────────────┘
          own car state 60 Hz│ + controls, respawns                          │ snapshots 30–60 Hz (all cars),
                             │                                               │ race state, events, clock
            ┌────────────────┴───────────── browser (each player) ──────────▼─────────────────────────────┐
            │  Race in role 'client': own car 'local' (stepped at 360 Hz with this machine's input),       │
            │  every other car 'remote' (interpolated proxies fed to the unchanged renderer, audio and fx)  │
            └──────────────────────────────────────────────────────────────────────────────────────────────┘
```

### Who owns what

| State | Owner |
| --- | --- |
| A human car's physics | That player's browser |
| AI cars | Server |
| Phase, formation lap, start lights, green time | Server |
| Lap, sector and finish timing, gaps, order, classification, penalties | Server, computed from the timestamped states it receives |
| Who controls a car (human, AI, handover) | Server |
| Camera, HUD, audio, effects, assists, controls | Each browser, locally |

### The race in three roles

`Race` gains a role and a per-car driving mode, and `playerIndex` becomes a set of human slots.

- **Roles.** `solo` is today's single-player game and must stay unchanged. `host` is the server. `client` is a browser in a network race.
- **Car modes:**
  - `ai`: driven by `AIDriver`, as now.
  - `local`: stepped with this machine's input, as the player car is now.
  - `remote`: never stepped. Its state is written from the network each tick, with `savePrev()` called first so interpolation and timing keep working.
- **Input per human.** Inputs are kept per slot (`inputs: Map<slot, input>`). The edge detection (`_prevUp`, `_prevDown`, `_earlyRelease`) and `_humanAssists` move onto the car.
- **Session end.** It ends when every human has finished or retired, or when `complete` becomes true. It no longer ends when one human finishes.
- **Client role.** The browser skips `_aiTick` decisions, `_timing` and phase changes, and takes those values from server snapshots. It still runs its own car's wall collisions, and from milestone 2 its own car's contacts.
- **Single-player check.** `race.player` keeps meaning "the car this screen drives", so `Game.snapshot()`, `results()` and the HUD keep working. A headless state hash of a single-player race must match before and after the refactor.

### Net modules

Each net module sits behind an interface, so the transport can change later.

- **`src/net/protocol.js`:** message types and a binary codec (`DataView`, little-endian, versioned). Messages:
  - `hello` / `welcome` (version check, name, slot, server clock)
  - `lobby` (players, settings, ready flags)
  - `load` / `loaded` (circuit and race options, the seed, entries)
  - `start` (server time of the formation or grid)
  - `input` (rare: shift edges, respawn)
  - `carState` (client to server)
  - `snapshot` (server to clients)
  - `events`
  - `handover` (server gives a car to its human, or takes it back)
  - `ping` / `pong`
  - `bye`
- **`src/net/carstate.js`:** packs and unpacks the state that a remote car needs for timing, rendering, audio and effects. That is pose, velocity, angular velocity, `s` and `d`, rpm, gear, pedals, steer, boost, aero channels, and per wheel the compression, spin, steer angle, slip, load, surface, contact flag and brake glow. Also a respawn counter, so a jump is never mistaken for motion.
  - **Size.** About 70 values, quantized to roughly 120–160 bytes per car.
  - **Bandwidth, 20 cars at 30 Hz.** About 90 KB/s to each client, and about 9 KB/s from each client.
  - **Bandwidth, 20 humans on a home upload.** Snapshot rate and fields drop for distant cars (pose only beyond about 300 m), and later snapshots go out as deltas.
- **`src/net/clock.js`:** NTP-style offset and round-trip estimate from pings. It gives each client the server's clock and the race clock.
- **`src/net/interp.js`:** a snapshot buffer per remote car. Rendering runs at `serverTime − delay`. The delay starts at about 50 ms on a LAN and adapts to jitter. Short extrapolation covers late packets.
- **`src/net/client.js`:** the WebSocket connection, reconnects and the net stats behind the debug overlay.
- **`server/`:**
  - `server.mjs`: HTTPS for static files and WSS. Uses the `ws` package, the only new dependency.
  - `lobby.mjs`
  - `session.mjs`: a headless `Race` in `host` role, ticked from the wall clock.
  - `certs/`: kept out of git.
  - Run with `npm run serve`. The server imports `src/` directly.

### Starting a race

1. **Lobby.** The first player to join is the host. The host picks the circuit, laps, weather, time of day, AI count and difficulty, field mix, ghost or contact (milestone 2), and an assists policy. The policy either allows any assists or caps them.
2. **Load.** Every client builds the same `Race`: same options, seed, entries and grip. Each also builds the circuit's world, which is the slow part. The server waits until every client reports `loaded`.
3. **Formation and grid.** The server drives every car, humans included, through the formation lap and the start lights, as the AI does today. Clients render it.
4. **Green.**
   - At green, the server sends each human its car's state in a `handover`. The car becomes `local` on its owner's machine and `remote` on the server.
   - Control starts at the green time on the server clock, so every player gets the car at the same moment whatever their latency.
   - On a standing start, holding the throttle on the grid primes the launch, as now. The server judges jump starts from the received positions.
5. **During the race.**
   - Clients send `carState` 60 times a second, stamped with their race-clock time. The server's timing uses those stamps, not arrival times, so lap times do not depend on latency.
   - The server sanity-checks each state (speed, teleport distance) and treats a respawn counter change as a respawn.
6. **Finish.** A finished human's car goes back to the server's cooldown AI, as `_finish` does now. Results come from the server's classification.

### Disconnects, hidden tabs, pause

- **Disconnects.** When a player disconnects, the server switches their car to AI (`aiActive = true`, `ai.syncToCar()`) from the last state it received. A player who rejoins gets their slot back through a `handover`.
- **Hidden tabs.** When a tab is hidden (`visibilitychange`), its car is handed to the AI and handed back when the tab is visible again.
- **Pause.** There is no pause in a network race. Esc opens the menu while the race runs on.
- **Flashback** is off. **Respawn** stays: it is local, and the car is briefly ghosted, as now.
- **Formation skip** is host only.

### Contact (milestone 2)

Each owner resolves contacts for the cars it owns, against the best estimate of the others, and applies impulse and push-apart to its own car only.

- **The server** resolves AI against everything, using human states extrapolated to now.
- **A browser** resolves its own car against proxies extrapolated to now. Those proxies are separate from the delayed proxies used for rendering, so contacts line up with what the physics sees.
- **The limit.** On a LAN (a few ms) this feels like a shared sim. Over the internet, contacts between humans get softer the higher the latency. That is a known limit of having each player's browser run its own car.
- **Ghosting.** There will be a contact-ghosting option for laggy players.

### HTTPS and connecting

- **LAN.** `npm run serve -- --lan` uses a certificate made with `mkcert` for the host's LAN IP and `<hostname>.local`. Each player installs the mkcert root once; Chrome, Edge and Safari all read the operating system's certificate store. The console prints the join URL.
- **Tailscale.** `npm run serve -- --tailscale` runs plain HTTP on localhost behind `tailscale serve`, which terminates TLS with a real `*.ts.net` certificate and passes WebSockets through. There is nothing to install apart from Tailscale, so this also works on a LAN.
- **Development.** `http://localhost` works on the host machine itself with no certificate.

### Private Mac server (milestone 3)

- `server/macos/`: a `launchd` agent that keeps the server running and restarts it, with logs in `~/Library/Logs/Alpenglow/`.
- `tailscale serve --bg` exposes it as `https://<mac>.<tailnet>.ts.net`. Friends join the tailnet or are shared the machine. No router ports are opened.
- The Mac must not sleep while hosting (Energy settings, or `caffeinate` in the agent).
- Tuning for the internet: adaptive interpolation delay, extrapolation, delta snapshots, distance-based detail levels, reconnects that keep the slot.
- Sessions that run without a host: the server keeps a lobby open, and whoever joins first becomes host.

## Phases and the PR

All work goes on `claude/relaxed-shannon-85kp7h`, in one draft PR. The PR is marked ready for testing when milestone 1 passes its automated tests, and milestones 2 and 3 follow on the same branch or in follow-up PRs.

| Phase | Work | Done when |
| --- | --- | --- |
| 0 | `tools/unbundle.mjs` (one-shot) → `src/`. `tools/build.mjs` rebuilds `Alpenglow.html`, turning `import`/`export` into `__m[...]` registry entries. `tools/headless.mjs` races without a browser. | The rebuild is byte-identical to the committed file. The headless race runs on every circuit. |
| 1 | `Race` roles, car modes and multiple humans, with no networking yet. | The single-player state hash is unchanged. A headless race with 4 scripted humans and 16 AI finishes with a sane classification. |
| 2 | `net/protocol`, `net/carstate`, `net/clock`, `net/interp`. | The codec round-trips and stays within its quantization error. Interpolation is tested under simulated jitter. |
| 3 | `server/`: HTTPS/WSS, lobby, the host-role session, snapshots, handover, disconnect to AI. | Node bot clients complete a race against the server through the latency, jitter and loss proxy. |
| 4 | Browser client: Multiplayer screen (server URL, name, car, ready, host settings), `client` role, remote proxies through the existing render and audio, the net debug overlay. | Headless Chromium joins, loads, reaches the HUD and receives snapshots (correctness only; it renders in software). |
| 5 | LAN polish: mkcert and Tailscale modes, join URL, hidden-tab handover, reconnects. | **Milestone 1: ghost racing on a LAN.** Ready for the user to test. |
| 6 | Contact: owner-resolved contacts, extrapolated collision proxies, ghosting option. | **Milestone 2.** |
| 7 | Mac: `launchd`, `tailscale serve`, internet tuning, delta snapshots. | **Milestone 3.** |

## Testing

The cloud container is 10–25× slower than the user's machines, and it renders WebGPU in software. It tests correctness only. Feel and performance are tested on real hardware.

- **Automated, in the cloud session.**
  - The rebuild is byte-identical.
  - The single-player headless hash is unchanged.
  - Codec unit tests.
  - Multi-human headless races.
  - **Bot clients:** Node processes that run their own car with `AIDriver` producing the inputs, so they drive like players. They connect through a proxy that adds latency (0, 30, 80, 150 ms), jitter and loss.
  - **Checks:** the race finishes; the classification and lap times are consistent; remote cars' error against their owner's state stays bounded; nothing leaks over a full race.
  - A Playwright smoke test of the browser client.
- **Net debug overlay** (toggled by a key): round trip, jitter, snapshot rate, interpolation delay, bytes per second, late and extrapolated packets. A "copy report" button gives the user something to paste back.
- **The user's test checklist** goes in the PR description:
  - start the server
  - join from each machine
  - run a 3-lap race with 2–4 players
  - disconnect and rejoin
  - hide a tab during the race
  - try a different circuit
  - report the overlay numbers

## Risks

- **Unbundling.** The bundle may not round-trip exactly; renamed destructurings, for example, need `import { a as b }`. If that happens, the build is allowed to differ only in whitespace, and that difference is documented.
- **Safari.** It has WebGPU but different limits, and 2026 builds have been fixed for Apple GPUs before. The user should test early.
- **Time per circuit.** Building the world (terrain, trees) is slow on weaker machines. The lobby shows each player's loading progress, and the start waits for everyone.
- **Upload bandwidth with 20 humans** on a home connection. Distance-based detail levels and deltas are planned before milestone 3.
