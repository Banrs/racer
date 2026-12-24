// Network races in the browser: the Multiplayer menu's connection and lobby, and the flow of a race whose field the
// race server runs (server/room.mjs). The racing itself is the offline game: Game, the HUD and the renderer draw a
// 'client' Race (src/sim/race.js), which NetClient (src/net/client.js) keeps in step with the server.
//
//   const online = createOnline(hooks)
//     hooks: { ui, game(), switchCircuit(id) (resolves once the world is up), startRace(options), toTitle() (opens the lobby) }
//   online.connect(url, name) · online.leave() · online.backToLobby() · online.start() · online.skip()
//   online.setting(key, value)   a lobby setting changed in the menu (sent if this player hosts)
//   online.update(dt)            every frame, before the game steps · online.away(hidden) · online.active
import { NetClient } from '../net/client.js';
import { assistsOf } from '../ui/settings.js';

const LOBBY_KEYS = ['circuit', 'gridSize', 'weather', 'timeOfDay', 'field', 'startF1', 'startLM', 'difficulty', 'grid', 'contact'];

// The server's WebSocket next to the page (same host and port), or one given as host[:port].
function serverUrl(address) {
  const secure = location.protocol === 'https:';
  if (!address) return `${secure ? 'wss' : 'ws'}://${location.host}/net`;
  if (/^wss?:\/\//.test(address)) return address;
  const m = /^https?:\/\/([^/]+)/.exec(address);
  if (m) return `${address.startsWith('https') ? 'wss' : 'ws'}://${m[1]}/net`;
  return `${secure ? 'wss' : 'ws'}://${address.replace(/\/.*$/, '')}/net`;
}

function createOnline(hooks) {
  const { ui } = hooks;
  // applying: the room's settings are going into the menu · failed: why the server is stopping the race (until its 'end')
  let net = null, lobby = null, status = '', racing = false, raceToken = 0, applying = false, failed = '';

  const view = () => ({ lobby, me: net?.id ?? 0, isHost: !!net?.isHost, status, connected: !!net });
  const show = () => ui.showLobby(view());
  const say = (text) => { status = text; show(); };

  async function race(config) {
    const client = net, token = ++raceToken;
    const me = config.humans.find((h) => h.id === client.id);
    if (!me) return;                                    // (joined after the start: the next race)
    const s = config.settings;
    say('Building the circuit…');
    await hooks.switchCircuit(s.circuit);
    // (left, or ended by the server, while it was being built: what was built is not wanted)
    if (net !== client || token !== raceToken) { hooks.toTitle(); show(); return; }
    const st = ui.settings;
    hooks.startRace({
      car: config.humans[0].car || st.car, playerSlot: me.slot, difficulty: s.difficulty, field: s.field,
      startF1: s.startF1, startLM: s.startLM, weather: s.weather, timeOfDay: s.timeOfDay,
      assists: assistsOf(st),
      net: { role: 'client', seed: config.seed, humans: config.humans, heroSlot: config.humans[0].slot, ghostHumans: s.contact !== 'full', cars: config.cars ?? 20 },
    });
    const game = hooks.game();
    game.afterStep = () => { if (net === client && game.race === client.race) client.afterStep(); };
    client.follow(game.race);
    // (a tab hidden since before the race was built: no change of visibility will say so, and it cannot drive)
    if (typeof document !== 'undefined' && document.hidden) client.away(true);
    client.loaded(game.raceOptions);
    racing = true;
    status = '';
  }

  const online = {
    get active() { return !!net; },
    get net() { return net; },

    connect(address, name) {
      online.leave();
      // (the browser refuses an address that is none, a space or a port that is no port in it, as the socket is made)
      let ws;
      try { ws = new WebSocket(serverUrl(address)); } catch (e) {
        say(e.name === 'SyntaxError' ? `“${address}” is not a server address: one looks like 192.168.1.20:8642.` : 'Could not connect: ' + e.message);
        return;
      }
      status = 'Connecting…';
      const client = net = new NetClient(ws.url, { name, car: ui.settings.car }, {
        lobby: (l) => {
          lobby = l;
          // everyone sees (and builds) the room's settings. The host player's menu goes to the room as it stands when
          // they join, so what they see is what the room races with; anyone else's menu follows the room (and says
          // nothing back: see setting).
          if (!client.isHostPlayer) {
            applying = true;
            try { for (const k of LOBBY_KEYS) if (k in l.settings) ui.setSetting(k, l.settings[k], false); } finally { applying = false; }
          }
          else if (!client.sentSettings && l.state === 'lobby') {
            client.sentSettings = true;
            client.settings(Object.fromEntries(LOBBY_KEYS.map((k) => [k, ui.settings[k]])));
          }
          if (status === 'Connecting…') status = '';
          if (!racing) show();
        },
        race: (config) => { race(config).catch((e) => say('The race could not start: ' + e.message)); },
        go: () => { ui.message('All drivers ready', 'info', 3); hooks.onGo?.(); },
        handover: (to) => { if (to === 'host') ui.message(hooks.game()?.race?.player?.finished ? 'The car cools down' : 'The car is in the server’s hands', 'info', 3); },
        // (a driver still in the race goes back to the lobby; one on the results, or already back, stays where they are)
        end: () => {
          raceToken++;
          const inRace = racing;
          racing = false; status = failed; failed = '';    // (an end while the circuit was still building; the server's reason for one stays up)
          if (inRace && ui.screen !== 'results') online.backToLobby(); else show();
        },
        error: (text) => {
          if (client !== net) return;
          if (client.closed) {                         // the connection is gone: back to the menu
            net = null; lobby = null;
            if (racing) { racing = false; hooks.toTitle(); ui.message(text, 'warn', 6); }
          } else failed = text;                        // the server stopped the race: its 'end' follows
          say(text);
        },
      }, () => ws);
      show();
    },

    leave() {
      raceToken++;
      const n = net;
      net = null; lobby = null; racing = false; status = failed = '';
      if (n) n.close();
      show();
    },

    // after the results (or when the server ends the race): the lobby again, still connected
    backToLobby() { racing = false; hooks.toTitle(); show(); },

    start() { if (net?.isHost) net.start(); },
    skip() { if (net?.isHost && net.race?.phase === 'formation') net.skip(); },
    // (a setting the room itself just put in the menu is no change of this player's: sent back, two of them would
    // chase each other round the room for good)
    setting(key, value) { if (!applying && net?.isHost && LOBBY_KEYS.includes(key) && lobby?.state === 'lobby') net.settings({ [key]: value }); },
    profile() { if (net) net.profile({ car: ui.settings.car }); },
    away(hidden) { if (net && racing) net.away(hidden); },
    update(dt) { net?.update(dt); },
  };
  return online;
}

export { createOnline };
