# Multiplayer

Network races for up to 20 drivers, with AI filling the rest of the grid. A small Node server runs the race. Anyone on the same network can host one, and a Mac at home can host one for friends over Tailscale.

## Hosting from the game file (no repository)

The race server is carried inside `Alpenglow.html`. On the computer that hosts:

1. Install [Node.js](https://nodejs.org) once (the LTS download). Nothing else is needed: the server uses no packages.
2. Open the file, choose **Multiplayer**, then **Host a race**. It shows one command, with this file's path already filled in. Press **Copy command**, then paste it into PowerShell (Windows) or Terminal (Mac) and run it.
3. Keep that window open: it is the server, and it prints the address other players use (this computer's network address and port 8642).
4. Back in the game, the Multiplayer page shows **Race server running on this computer**. Press **Connect**.

Other players on the same network open their own copy of the file, choose **Multiplayer**, enter the host's address (for example `192.168.0.62:8642`) as **Server**, and press **Connect**. The lobby shows the address too. A copy opened from a file has WebGPU, so no HTTPS is needed this way. Everyone needs the same version of the file: send the other players the host's copy. A copy of another version is turned away when it connects (the game says so), and the Multiplayer page warns when the server on this computer was started from another version. Some networks (schools, offices, hotels) keep the computers on them apart, and then players cannot reach each other.

## Hosting from the repository

The server needs Node 22 or later and no packages. From the repository root:

```sh
npm run serve                  # http://localhost:8642
```

Players can join as above, with their own copy of the file. To have them open the game from the server instead, the server must be HTTPS: browsers only give WebGPU to secure pages (`https://…`, `http://localhost` or a file), and a plain `http://192.168.x.x` page on another machine gets none. There are two ways to get it.

### Tailscale (simplest, and the same at home and away)

Every player installs [Tailscale](https://tailscale.com) and joins the host's tailnet, or the host shares the machine with them. In the tailnet's admin console, MagicDNS and HTTPS certificates must be on.

```sh
npm run serve -- --tailscale   # plain HTTP on 127.0.0.1 only
tailscale serve --bg 8642      # HTTPS on https://<machine>.<tailnet>.ts.net/
```

Players open `https://<machine>.<tailnet>.ts.net/`. Nothing is opened on the router.

### LAN with mkcert

On the host machine, with [mkcert](https://github.com/FiloSottile/mkcert):

```sh
mkcert -install
mkdir -p server/certs
mkcert -cert-file server/certs/cert.pem -key-file server/certs/key.pem <host's LAN IP> <hostname>.local localhost
npm run serve -- --lan         # prints the https:// address to join
```

Every other player's machine must trust the mkcert root once. `mkcert -CAROOT` prints the folder that holds `rootCA.pem`. Copy that file to each machine and add it to the system's trusted roots:

- **macOS:** open it in Keychain Access, then set Trust to Always Trust.
- **Windows:** `certutil -addstore Root rootCA.pem`.
- **Linux:** copy it to `/usr/local/share/ca-certificates/` and run `update-ca-certificates`.

Chrome, Edge and Safari all use the system's trusted roots.

### Hosting on a Mac

Put the repository somewhere outside Desktop, Documents and Downloads: macOS blocks background services from reading those folders. Then:

```sh
server/macos/install.sh        # login agent: starts at login, restarts itself, keeps the Mac awake while it runs
tailscale serve --bg 8642
```

The log is in `~/Library/Logs/Alpenglow/server.log`. To update, `git pull` and then run `server/macos/install.sh` again. To remove it, run `server/macos/install.sh uninstall`.

## Racing

1. Open the game: your own copy of the file, or the server's address. A copy built with `--single-player` has no multiplayer.
2. Choose **Multiplayer**, enter a name, and press **Connect**. Leave Server empty to join the server on this computer (or the one the page came from); otherwise enter the host's address.
3. The player on the host's computer chooses the settings (with nobody playing there, anyone in the lobby can). The others see those settings, and their machines build the host's circuit while they wait. Each player picks their own car.
4. The host presses **Start race**. Drivers take the host's grid position and the places in front of it, in the order they joined.
5. Contact is **Ghost cars** by default: human cars pass through everyone. **Full contact** turns collisions on.

During a network race:

- **Pause:** Esc opens the menu, but the race goes on.
- **Leave race:** you disconnect, and the server's AI drives your car home.
- **Hidden tab:** if you switch away from the tab, the AI holds your car until you come back.
- **Results:** they lead back to the lobby.
- **F8:** shows a connection read-out (round trip, jitter, how far behind the other cars are drawn, snapshot rate, bandwidth). Click it to copy it.

## How it works

Each driver's own browser simulates their car, as in esports racing titles, so the controls have no network lag. The server runs the AI field and race control: formation, lights, timing, results.

- **[src/sim/race.js](../src/sim/race.js).** A `Race` has a role (`solo`, `host` or `client`), and each car can be *remote*: its state is written from the network instead of simulated. The host's lap timing uses the race time each remote state is stamped with, so latency does not change lap times. Contact moves only the cars a machine owns; each side resolves its own half.
- **`src/net/`.**
  - **Car state ([carstate.js](../src/net/carstate.js)):** one 128-byte record per car.
  - **Messages ([protocol.js](../src/net/protocol.js)):** binary WebSocket messages.
  - **Clock sync ([clock.js](../src/net/clock.js)):** from ping/pong.
  - **Prediction and smoothing ([interp.js](../src/net/interp.js), [client.js](../src/net/client.js)):** other cars are drawn at the current server clock; each remote car's newest stamped state is carried forward by its velocity, recent acceleration, and body rotation rate (up to 250 ms), and corrections from new snapshots fade out over 80 ms instead of snapping.
  - **Shared client ([client.js](../src/net/client.js)):** used by the game and by the bot drivers.
- **`server/`.**
  - **[room.mjs](../server/room.mjs):** the lobby, and the race in the `host` role. It steps at 120 Hz, sends 60 Hz snapshots (10 Hz for cars more than 500 m from a driver) plus immediate forwards of incoming human states, 5 Hz timing, and batched events.
  - **Handovers:** at the green each driver gets their car's state. If they leave, hide the tab or finish, the server's AI takes the car back.
  - **[server.mjs](../server/server.mjs):** serves the page, `/status`, and `/net`.
- **The game.** [src/game/online.js](../src/game/online.js) runs the lobby and race flow. `Game.start` ([src/game/game.js](../src/game/game.js)) takes the drivers, seed and host's slot, so every machine builds the same field. The race itself is the offline game, drawing a `client` race.
- **Traffic.** Drivers send 128-byte `CAR` states up to 120 Hz while driving, and receive `SNAPSHOT` updates at up to 60 Hz (10 Hz beyond 500 m; snapshots are skipped if a client's send buffer exceeds 64 KB).

## Testing

- `npm test`: the suite in [test/](../test/). The network parts are `net.test.mjs`, `server.test.mjs` and `start.test.mjs`. They cover the race roles, the codec, clock sync and prediction, and server races with bot drivers and Le Mans starts.
- `node tools/bots.mjs --host --url ws://localhost:8642/net`: AI-driven network clients ([tools/bots.mjs](../tools/bots.mjs)), with latency and jitter per bot (`--latency 0,30,80 --jitter 5`). Drop `--host` to join a lobby a person hosts.
- `node tools/netlag.mjs [--seconds 20] [--latency 0] [--jitter 0]`: measures remote-car lag (ms) and frame-to-frame stutter (cm) in-process ([tools/netlag.mjs](../tools/netlag.mjs)).
- CI ([.github/workflows/ci.yml](../.github/workflows/ci.yml)): `npm run check` and `npm test` on every push. The browser smoke test, [tools/smoke.mjs](../tools/smoke.mjs), runs only when started by hand, because it is slow on GitHub's CPU-only runners. It hosts a lobby from headless Chromium with a bot, starts a race, drives off the grid, and saves screenshots as an artifact.
- `node tools/headless.mjs [circuit]`: a race with no browser ([tools/headless.mjs](../tools/headless.mjs)), timed, with a hash of every car's pose. The same options in the same engine give the same hash, which checks that solo play is unchanged.

## Known limits

- **The grid.** The server holds the car on the grid until the green, so a network race has no launch revving and no jump starts.
- **Contact between two humans.** It is approximate: each driver's machine resolves its own half against where the other car is predicted to be now. On a LAN this is close to a shared simulation. Over the internet it gets softer as latency rises.
- **Mixed fields.** Human drivers are not limited to their class's half of the grid.
- **Joining late.** A player who joins during a race waits in the lobby for the next one.
- **Hotlap and flashback** are offline only.
