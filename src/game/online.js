// Network races in the browser: the Multiplayer menu's connection and lobby, and the flow of a race whose field the
// race server runs (server/room.mjs). The racing itself is the offline game: Game, the HUD and the renderer draw a
// 'client' Race (src/sim/race.js), which NetClient (src/net/client.js) keeps in step with the server.
//
//   const online = createOnline(hooks)
//     hooks: { ui, game(), switchCircuit(id) (resolves once the world is up), startRace(options), toTitle() }
//   online.connect(url, name) · online.leave() · online.backToLobby() · online.start() · online.skip()
//   online.setting(key, value)   a lobby setting changed in the menu (sent if this player hosts)
//   online.update(dt)            every frame, before the game steps · online.away(hidden) · online.active
import { NetClient } from '../net/client.js';

const LOBBY_KEYS = ['circuit', 'gridSize', 'weather', 'timeOfDay', 'field', 'setup', 'skipFormationLap', 'difficulty', 'grid', 'contact'];
const ASSIST_KEYS = ['aids', 'abs', 'tc', 'sc', 'steerHelp', 'autoGears', 'autoBoost'];

// The server's WebSocket next to the page (same host and port), or one given as host[:port].
function serverUrl(address) {
  const secure = location.protocol === 'https:';
  if (!address) return `${secure ? 'wss' : 'ws'}://${location.host}/net`;
  return /^wss?:\/\//.test(address) ? address : `${secure ? 'wss' : 'ws'}://${address.replace(/\/.*$/, '')}/net`;
}

function createOnline(hooks) {
  const { ui } = hooks;
  let net = null, lobby = null, status = '', racing = false;

  const view = () => ({ lobby, me: net?.id ?? 0, isHost: !!net?.isHost, status, connected: !!net });
  const show = () => ui.showLobby(view());
  const say = (text) => { status = text; show(); };

  async function race(config) {
    const me = config.humans.find((h) => h.id === net.id);
    if (!me) return;                                    // (joined after the start: the next race)
    const s = config.settings;
    say('Building the circuit…');
    await hooks.switchCircuit(s.circuit);
    if (!net) return;
    const st = ui.settings;
    hooks.startRace({
      car: config.humans[0].car || st.car, playerSlot: me.slot, difficulty: s.difficulty, setup: s.setup, field: s.field,
      skipFormationLap: s.skipFormationLap, weather: s.weather, timeOfDay: s.timeOfDay,
      assists: Object.fromEntries(ASSIST_KEYS.map((k) => [k, st[k]])),
      net: { role: 'client', seed: config.seed, humans: config.humans, heroSlot: config.humans[0].slot, ghostHumans: s.contact !== 'full', cars: config.cars ?? 20 },
    });
    const game = hooks.game(), client = net;
    game.afterStep = () => { if (net === client && game.race === client.race) client.afterStep(); };
    net.follow(game.race);
    net.loaded(game.raceOptions);
    racing = true;
    status = '';
  }

  const online = {
    get active() { return !!net; },
    get net() { return net; },

    connect(address, name) {
      online.leave();
      status = 'Connecting…';
      const client = net = new NetClient(serverUrl(address), { name, car: ui.settings.car }, {
        lobby: (l) => {
          lobby = l;
          // everyone sees (and builds) the room's settings. The host player's menu goes to the room as it stands when
          // they join, so what they see is what the room races with; anyone else's menu follows the room.
          if (!client.isHostPlayer) { for (const k of LOBBY_KEYS) if (k in l.settings) ui.setSetting(k, l.settings[k], false); }
          else if (!client.sentSettings && l.state === 'lobby') {
            client.sentSettings = true;
            client.settings(Object.fromEntries(LOBBY_KEYS.map((k) => [k, ui.settings[k]])));
          }
          if (status === 'Connecting…') status = '';
          if (!racing) show();
        },
        race: (config) => { race(config).catch((e) => say('The race could not start: ' + e.message)); },
        go: () => ui.message('All drivers ready', 'info', 3),
        handover: (to) => { if (to === 'host') ui.message(hooks.game().race.player?.finished ? 'The car cools down' : 'The car is in the server’s hands', 'info', 3); },
        end: () => { racing = false; if (ui.screen !== 'results') online.backToLobby(); },
        error: (text) => {
          if (client !== net) return;
          if (client.closed) {                         // the connection is gone: back to the menu
            net = null; lobby = null;
            if (racing) { racing = false; hooks.toTitle(); ui.message(text, 'warn', 6); }
          }
          say(text);
        },
      });
      show();
    },

    leave() {
      if (!net) return;
      const n = net;
      net = null; lobby = null; racing = false; status = '';
      n.close();
    },

    // after the results (or when the server ends the race): the lobby again, still connected
    backToLobby() { racing = false; hooks.toTitle(); show(); },

    start() { if (net?.isHost) net.start(); },
    skip() { if (net?.isHost) net.skip(); },
    setting(key, value) { if (net?.isHost && LOBBY_KEYS.includes(key) && lobby?.state === 'lobby') net.settings({ [key]: value }); },
    profile() { if (net) net.profile({ car: ui.settings.car }); },
    away(hidden) { if (net && racing) net.away(hidden); },
    update(dt) { net?.update(dt); },
  };
  return online;
}

export { createOnline };
