// The Multiplayer pages of the title menu: the connection, the lobby (the server's players over the host's settings) and how
// to host a race. A race server on this computer is looked for while they are open, so the page can say whether one runs
// and Connect finds it with the Server field left empty.
import { el } from './settings.js';
import { loadText, saveText } from '../core/store.js';

const NAME_KEY = 'alpenglow.name', SERVER_KEY = 'alpenglow.server', PORT = 8642;
// eslint-disable-next-line no-undef
const BUILD = typeof __BUILD === 'string' ? __BUILD : '';
const card = (...kids) => { const n = el('div', 'ag-card ag-lobby'); n.append(...kids); return n; };
const textField = (label, key, placeholder) => () => {
  const row = el('label', 'ag-row ag-field'), input = el('input');
  input.value = loadText(key); input.placeholder = placeholder; input.maxLength = 64; input.spellcheck = false;
  input.addEventListener('input', () => saveText(key, input.value));
  row.append(el('span', 'lab', label), input);
  return row;
};

// The command that starts the server carried in the game's own file (tools/build.mjs): node reads the file and runs it.
function hostCommand(windows) {
  const p = decodeURIComponent(location.pathname), path = /^\/[A-Za-z]:\//.test(p) ? p.slice(1).replace(/\//g, '\\') : p;
  const quoted = path.replace(/'/g, windows ? "''" : "'\\''");
  return `node -e "const f=process.argv[1],h=require('fs').readFileSync(f,'utf8'),m='<script type=text/plain id=alpenglow-server>',a=h.lastIndexOf(m)+m.length;new Function('require','gameFile',h.slice(a,h.indexOf('<\/script>',a)))(require,f)" '${quoted}'`;   // (<\/: this is inside the game's own script)
}

// menu: the title menu; back: its Back row; raceRows(): the rows that set up the race; open(): whether the title is on show
function createLobby({ call, message, menu, back, raceRows, open }) {
  const o = { view: { connected: false, status: '' } };            // (game/online.js view)
  const served = location.protocol.startsWith('http'), windows = /Windows/.test(navigator.userAgent);
  let local = null, probing = 0;                                   // (the answer of the server on this computer)
  const here = () => !o.view.connected && (menu.page === 'online' || menu.page === 'host');

  async function probe() {
    if (!open()) { o.watch(false); return; }
    let found = null;
    try {
      const r = await fetch((served ? location.origin : 'http://127.0.0.1:' + PORT) + '/status', { cache: 'no-store', signal: AbortSignal.timeout(1500) });
      const s = r.ok && await r.json();
      if (s?.app === 'alpenglow') found = s;
    } catch { /* nothing there */ }
    const changed = JSON.stringify(found) !== JSON.stringify(local);
    local = found;
    if (changed && open() && here() && document.activeElement?.tagName !== 'INPUT') menu.show(menu.page, menu.index);
  }
  // looks for it every two seconds while one of the pages is up
  o.watch = (on = here()) => {
    if (on === !!probing) return;
    clearInterval(probing); probing = 0;
    if (on) { probe(); probing = setInterval(probe, 2000); }
  };
  const otherVersion = () => !!(local && BUILD && local.build && local.build !== BUILD);
  const localLine = () => el('p', local && !otherVersion() ? 'ok' : '', !local ? 'No race server running on this computer.'
    : otherVersion() ? `The race server on this computer (${local.name}) runs a different version of the game: start it from this copy of the file`
      : `Race server running on this computer (${local.name})` + (local.players ? ` · ${local.players} in the lobby` : ''));

  function hostCard() {
    const steps = el('ol');
    const step = (title, words, ...more) => { const li = el('li'); li.append(el('b', '', title), words, ...more); steps.append(li); };
    step('Install Node.js', ' once, from nodejs.org (the LTS download). Many computers already have it.');
    step(windows ? 'Open PowerShell' : 'Open Terminal', (windows ? ' (Start menu, type PowerShell)' : ' (Spotlight, type Terminal)') + ' and run:', el('code', '', hostCommand(windows)));
    step('Keep that window open', ': it is the server. Closing it stops the race.');
    step('Back here, Connect', ': this page finds the server on this computer by itself.');
    step('Other players', ' on your network open their copy of this file, Multiplayer, and enter the address the server window shows (your computer’s address, port ' + PORT + ').');
    return card(...(local ? [localLine()] : []), steps);
  }
  function lobbyCard() {
    const { connected, status, lobby: l, me } = o.view, box = card();
    if (!connected) box.append(localLine());
    if (connected && l?.server) box.append(el('p', '', 'Hosted by ' + l.server + (l.host ? '' : ' · anyone here can set up and start the race')));
    if (connected && l?.join?.length) box.append(el('p', '', 'Others on your network join with ' + l.join.join(' or ')));
    if (status) box.append(el('p', '', status));
    for (const p of o.players()) {
      const row = el('div', 'pl' + (p.id === me ? ' me' : ''));
      row.append(el('span', '', p.name), el('span', 'ag-cap', [p.id === l.host && 'Host', p.racing && l.state !== 'lobby' && 'Racing'].filter(Boolean).join(' · ')));
      box.append(row);
    }
    if (connected && l && l.state !== 'lobby') box.append(el('p', '', 'A race is under way: you join the next one.'));
    return box;
  }
  function copyCommand() {
    (navigator.clipboard?.writeText(hostCommand(windows)) ?? Promise.reject()).then(() => message('Command copied', 'info', 2), () => message('Select the command and copy it', 'warn', 3));
  }

  o.players = () => (o.view.connected && o.view.lobby?.players) || [];
  // whether this player sets up the race: alone, or as the host of a lobby that waits
  o.canSet = () => !o.view.connected || (o.view.isHost && o.view.lobby?.state === 'lobby');
  o.connect = () => {
    const address = loadText(SERVER_KEY).trim() || (served || !local ? '' : '127.0.0.1:' + local.port);
    if (!address && !served) message('No race server found: enter an address or host a race', 'warn', 4);
    else call('onConnect', { address, name: loadText(NAME_KEY).trim() || 'Driver' });
  };
  o.pages = {
    online: {
      get title() { return o.view.connected ? 'Lobby' : 'Multiplayer'; },
      get items() {
        if (!o.view.connected) return [{ node: lobbyCard }, { node: textField('Name', NAME_KEY, 'Driver') },
          { node: textField('Server', SERVER_KEY, served ? 'This page’s server' : local ? 'This computer' : 'address:port') },
          { label: 'Connect', primary: true, run: o.connect, hint: 'Leave Server blank for a local race.' },
          ...(served ? [] : [{ label: 'Host a race', page: 'host', hint: 'Start a server on your network.' }]),
          back];
        return [{ node: lobbyCard },
          ...(o.canSet() ? [{ label: 'Start race', primary: true, run: () => call('onLobbyStart'), hint: 'AI fills the remaining grid slots.' }] : []),
          ...raceRows(),
          { label: 'Leave', run: () => call('onLeave'), hint: 'Disconnect from the race server.' }];
      },
    },
    host: { title: 'Host a race', get items() { return [
      { node: hostCard },
      { label: 'Copy command', primary: true, run: copyCommand, hint: 'Copies the command in step 2.' },
      ...(local ? [{ label: 'Connect', run: () => { menu.back(); o.connect(); }, hint: 'Join the server on this computer.' }] : []),
      back,
    ]; } },
  };
  return o;
}

export { createLobby };
