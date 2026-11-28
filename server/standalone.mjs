// The race server carried inside the game file (tools/build.mjs embeds it). The Multiplayer › Host a race page gives
// the command that runs it: node reads the game file, takes this bundle out of it and runs it with
// `gameFile` (the file's path) and `require` in scope; the server then serves that same file.
import { startServer, options } from './server.mjs';

/* global gameFile, __BUILD */
startServer(options(process.argv.slice(2), { game: gameFile, build: __BUILD })).catch((e) => {
  console.error(e.code === 'EADDRINUSE' ? 'A server is already running on this port (another window?).' : 'server: ' + e.message);
  process.exit(1);
});
