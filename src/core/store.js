// Text and JSON kept in the browser's localStorage under the game's own keys. Storage can be missing or full (a private
// window, a file:// page in some browsers): what could not be written is then still read back for as long as the page
// is open, so a season or a driver's card works for the session and is simply gone the next time.
const unsaved = new Map();        // key -> the text that storage would not take this session

function loadText(key) {
  if (unsaved.has(key)) return unsaved.get(key);
  try { return window.localStorage.getItem(key) ?? ''; } catch { return ''; }
}
function saveText(key, text) {
  try { window.localStorage.setItem(key, text); unsaved.delete(key); return true; } catch { unsaved.set(key, text); return false; }
}
function loadJSON(key, fallback = null) {
  try { return JSON.parse(loadText(key)) ?? fallback; } catch { return fallback; }
}
const saveJSON = (key, value) => saveText(key, JSON.stringify(value));

export { loadText, saveText, loadJSON, saveJSON };
