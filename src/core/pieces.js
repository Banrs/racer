// Long work in pieces, with room for the pictures between them. A job is a generator that yields wherever it may be
// interrupted, every millisecond or so. finish() runs one straight through; inPieces() lets the browser draw whenever a piece
// is used up, and breathe() does the same between two steps that are not jobs.
const pace = { piece: Infinity };                         // the longest piece (ms). Infinity: nothing moves meanwhile
let since = 0;                                            // when this one began

// (a hidden page draws nothing, and its timers come once a second)
const due = () => performance.now() - since >= pace.piece && !globalThis.document?.hidden;
// A timer, not a message: browsers hold back timers set one after another by 4 ms, which leaves the machine some air
const rest = () => new Promise((done) => setTimeout(() => { since = performance.now(); done(); }, 0));
async function breathe() { if (due()) await rest(); }
async function inPieces(job) {
  for (;;) {
    const { done, value } = job.next();
    if (done) return value;
    if (due()) await rest();
  }
}
function finish(job) {
  for (;;) { const { done, value } = job.next(); if (done) return value; }
}

export { pace, breathe, inPieces, finish };
