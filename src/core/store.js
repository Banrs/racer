// JSON kept in the browser's localStorage under the game's own keys. Storage can be missing or full (a private
// window, a file:// page in some browsers): what could not be written is then still read back for as long as the page
// is open, so a season or a driver's card works for the session and is simply gone the next time.
const unsaved = new Map();        // key -> the JSON that storage would not take this session

function loadJSON(key, fallback = null) {
  let text = unsaved.get(key);
  if (text === undefined) { try { text = window.localStorage.getItem(key); } catch { /* no storage */ } }
  try { return JSON.parse(text ?? 'null') ?? fallback; } catch { return fallback; }
}
function saveJSON(key, value) {
  const text = JSON.stringify(value);
  try { window.localStorage.setItem(key, text); unsaved.delete(key); return true; } catch { unsaved.set(key, text); return false; }
}

export { loadJSON, saveJSON };
