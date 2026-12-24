# Multiplayer

Network races for up to 20 drivers (AI fills remaining grid slots) hosted on a zero-dependency Node 22+ server.

## Hosting from `Alpenglow.html` (no repository)

The race server is embedded inside `Alpenglow.html`. On the host (with [Node.js](https://nodejs.org) LTS installed):

1. Open `Alpenglow.html`, go to **Multiplayer › Host a race**, copy the command (it targets PowerShell on Windows or Terminal on Mac), and run it — keep that window open.
2. Return to **Multiplayer** and press **Connect**; other LAN players open the **same copy** of `Alpenglow.html`, enter the printed `<ip>:8642` as **Server**, and connect.

Opening `Alpenglow.html` via `file://` grants WebGPU without HTTPS. Mismatched builds are rejected on connect, and client-isolated networks (offices/hotels/schools) may block peer reachability.

## Hosting from the repository

```sh
npm run serve                  # http://localhost:8642
```

For players to load the page directly from the server, browsers require HTTPS (plain `http://192.168.x.x` lacks WebGPU):

### Tailscale (same setup at home and away)

With [Tailscale](https://tailscale.com) installed and MagicDNS + HTTPS certificates enabled:

```sh
npm run serve -- --tailscale   # HTTP on 127.0.0.1 only
tailscale serve --bg 8642      # https://<machine>.<tailnet>.ts.net/
```

### LAN with mkcert

```sh
mkcert -install && mkdir -p server/certs
mkcert -cert-file server/certs/cert.pem -key-file server/certs/key.pem <host-IP> <hostname>.local localhost
npm run serve -- --lan
```

Copy `rootCA.pem` from `mkcert -CAROOT` to each client machine and add it to the OS trust store (Keychain Access *Always Trust* on macOS, `certutil -addstore Root rootCA.pem` on Windows, `/usr/local/share/ca-certificates/` + `update-ca-certificates` on Linux).

### Hosting on a Mac

Clone outside Desktop/Documents/Downloads (which macOS blocks for background agents), then run:

```sh
server/macos/install.sh        # LaunchAgent at login, auto-restarts, keeps Mac awake (uninstall: ... uninstall)
tailscale serve --bg 8642
```

Logs go to `~/Library/Logs/Alpenglow/server.log`. Update with `git pull && server/macos/install.sh`.

## Racing

1. Open `Alpenglow.html` or the server URL (builds with `--single-player` omit Multiplayer).
2. In **Multiplayer**, enter a name and **Connect** (leave Server empty for the local/origin server).
3. The host-machine player (or anyone in the lobby on a headless server) chooses settings; once **Start race** is pressed, each client builds the circuit.
4. Players take the host's grid slot and the places ahead in join order. Contact defaults to **Ghost cars** (or **Full contact**).
5. In-race: **Esc** opens the menu without pausing the race, and while it is open the server AI drives your car, as when you leave or switch away from the tab (a tab hidden since before the race loaded included); **F8** toggles network stats (click to copy).

## How it works

Each browser simulates only its own car (zero control latency); the server runs AI and race control:

- **[src/sim/race.js](../src/sim/race.js):** `solo`/`host`/`client` roles. Remote cars are written from snapshots; host timing uses sender-stamped race time; contact moves only locally owned cars. Each machine puts its own car back when it leaves the circuit; the host waits 3 s past the limit for that, then takes the car, puts it back itself and hands it over again when the driver's machine asks.
- **`src/net/`:** 126-byte car records ([carstate.js](../src/net/carstate.js)), binary WebSocket messages ([protocol.js](../src/net/protocol.js)), clock sync + extrapolated state buffer (up to 250 ms, 80 ms correction fade) + shared client ([client.js](../src/net/client.js)).
- **`server/`:** [room.mjs](../server/room.mjs) steps at 120 Hz, sends 60 Hz snapshots of the cars it drives (10 Hz beyond 500 m, skips if send buffer > 64 KB), forwards each human car's state the moment it arrives, with its driver's own stamp (a car its driver has is in no snapshot), sends 5 Hz timing and batched events to the drivers in the race, and manages AI handovers. A driver's state is taken only if it can be the car's next one: every field in range, the lap position the one its position gives, no faster than 130 m/s by its own stamps (65 m to spare), stamped no earlier than its last state; it is timed no earlier than 1 s before it arrives. A driver whose car sends no such state for 2 s (a stalled page, a hanging link, a broken client) loses it to the AI until their machine asks for it again, which a running page does at its next frame. An error inside a race ends that race for its players with the reason in their lobby; the server stays up. Once every driver is home the race stays up 30 s, or 8 s once every car is classified, so the results show before the lobby returns. [server.mjs](../server/server.mjs) serves `/`, `/status`, `/net`, reads up to 600 car states and 60 other messages a second from a connection (the rest is ignored, the player stays; a link that stood still for 4 s fits) and drops one that has not joined in 10 s, a player turned away included; [ws.mjs](../server/ws.mjs) takes messages of up to 64 KB in up to 64 frames (a peer that sends more is dropped) from up to 64 connections, pings every client each 5 s and drops one silent for 20 s, so a dead link leaves the room (and a browser that hears nothing for 5 s mid-race reports the link lost).
- **[src/game/online.js](../src/game/online.js) & [game.js](../src/game/game.js):** manage lobby sync and deterministic seeded fields.

## Testing & known limits

- **Tests:** `npm test` (`net.test.mjs`, `server.test.mjs`, `room.test.mjs`, `online.test.mjs`, `start.test.mjs`), `node tools/bots.mjs --host`, `node tools/netlag.mjs`. CI runs `check` and `test` on `main` pushes and PRs; `tools/smoke.mjs` is manual (`workflow_dispatch`).
- **Limits:** cars are held on the grid until green (no launch revving/jump starts); human-human contact uses predicted remote poses (softens with latency); mixed-field humans aren't restricted to their class half; late joiners wait for the next race; hotlap and flashback are offline-only. The server checks a driver's car against what a car can do, not against the road: a modified client can still pass through a barrier or hold 130 m/s where no car could, and one that pretends to lag gains up to 1 s on its times. A web page open in a browser on the host's own computer can connect to the server there and, if it is first, becomes the host player: it could choose the settings and start races, nothing more. On a server nobody plays on, the first browser to finish loading sets the race's laps, weather, start and car dimensions for everybody.
