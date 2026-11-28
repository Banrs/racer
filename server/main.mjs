#!/usr/bin/env node
// The race server from the repository: serves the built Alpenglow.html at the repository root.
//
//   npm run serve -- [--port 8642] [--grid-size 20] [--lan | --tailscale | --cert <file> --key <file>]
//   --grid-size   the lobby's grid size to begin with: the drivers and AI rivals up to this many cars (0: drivers only)
//   --lan         HTTPS on every interface with server/certs/cert.pem and key.pem (made with mkcert; see
//                 docs/MULTIPLAYER.md, "Hosting"): lets other machines open the game from this server
//   --tailscale   plain HTTP on 127.0.0.1 only, behind `tailscale serve`, which adds HTTPS on the machine's ts.net name
//   --cert/--key  HTTPS with these files
// Without HTTPS other machines open their own copy of the game file and connect to this server from its
// Multiplayer page (browsers only give WebGPU to secure pages, and a local file is one).
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { startServer, options } from './server.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const argv = process.argv.slice(2), lan = argv.indexOf('--lan');
if (lan >= 0) argv.splice(lan, 1, '--cert', path.join(ROOT, 'server/certs/cert.pem'), '--key', path.join(ROOT, 'server/certs/key.pem'));
const game = path.join(ROOT, 'Alpenglow.html');
// the build's version (tools/build.mjs writes it at the top of the game's script): players need the same one
const build = fs.existsSync(game) ? /const __BUILD = '([0-9a-f]+)';/.exec(fs.readFileSync(game, 'utf8'))?.[1] : undefined;
try { await startServer(options(argv, { game, build })); } catch (e) { console.error('server: ' + e.message); process.exit(1); }
