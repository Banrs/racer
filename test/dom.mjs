// The few DOM members src/ui uses, so the tests can run the real createUI and createMenu in Node. Layout is all zeros,
// and fire(node, type, event) calls a node's own listeners (nothing bubbles).
const text = (data) => ({ textContent: String(data) });
class El {
  childNodes = []; listeners = {}; attrs = {}; classes = new Set(); scrollTop = 0; value = '';
  style = { setProperty(key, value) { this[key] = value; } };
  constructor(tag) { this.tagName = tag.toUpperCase(); }
  dataset = new Proxy(this.attrs, { get: (a, k) => a['data-' + k], set: (a, k, v) => { a['data-' + k] = String(v); return true; }, deleteProperty: (a, k) => delete a['data-' + k] });
  get classList() {
    const c = this.classes;
    return { add: (...n) => n.forEach((x) => c.add(x)), remove: (...n) => n.forEach((x) => c.delete(x)), contains: (x) => c.has(x), toggle: (x, on = !c.has(x)) => (on ? c.add(x) : c.delete(x), on) };
  }
  get className() { return [...this.classes].join(' '); }
  set className(v) { this.classes = new Set(v.split(' ').filter(Boolean)); }
  get children() { return this.childNodes.filter((n) => n instanceof El); }
  get firstChild() { return this.childNodes[0]; }
  get lastChild() { return this.childNodes.at(-1); }
  get textContent() { return this.childNodes.map((n) => n.textContent).join(''); }
  set textContent(v) { this.childNodes = v === '' ? [] : [text(v)]; }
  set innerHTML(html) {
    this.childNodes = [];
    const open = [this];
    for (const [, close, tag, attrs, self, chars] of html.matchAll(/<(\/?)(\w+)((?:\s+[\w-]+(?:="[^"]*")?)*)\s*(\/?)>|([^<]+)/g)) {
      if (close) open.pop();
      else if (!tag) { if (chars.trim()) open.at(-1).append(chars); }
      else {
        const n = new El(tag);
        for (const [, k, v = ''] of attrs.matchAll(/([\w-]+)(?:="([^"]*)")?/g)) if (k === 'class') n.className = v; else if (k === 'hidden') n.hidden = true; else n.setAttribute(k, v);
        open.at(-1).append(n);
        if (!self) open.push(n);
      }
    }
  }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return this.attrs[k] ?? null; }
  removeAttribute(k) { delete this.attrs[k]; }
  append(...kids) { for (const k of kids) { const n = typeof k === 'string' ? text(k) : k; n.parentNode = this; this.childNodes.push(n); } }
  appendChild(n) { this.append(n); }
  insertAdjacentHTML() {}
  replaceChildren(...kids) { this.childNodes = []; this.append(...kids); }
  remove() { const kids = this.parentNode.childNodes; kids.splice(kids.indexOf(this), 1); }
  contains(n) { for (; n; n = n.parentNode) if (n === this) return true; return false; }
  // one class or one attribute: '.name', '[key]' or '[key=value]'
  querySelectorAll(sel) {
    const [, cls, key, value] = sel.match(/^(?:\.([\w-]+)|\[([\w-]+)(?:=([\w-]+))?\])$/);
    const hit = (n) => (cls ? n.classes.has(cls) : key in n.attrs && (value === undefined || n.attrs[key] === value));
    return this.children.flatMap((n) => [...(hit(n) ? [n] : []), ...n.querySelectorAll(sel)]);
  }
  querySelector(sel) { return this.querySelectorAll(sel)[0] ?? null; }
  addEventListener(type, fn) { (this.listeners[type] ??= []).push(fn); }
  focus() { document.activeElement = this; }
  blur() { document.activeElement = document.body; }
  animate() { return { cancel() {} }; }
  getBoundingClientRect() { return { top: 0, bottom: 0, left: 0, width: 0, height: 0 }; }
  getContext() { return new Proxy({}, { get: (c, k) => c[k] ?? (() => ({ addColorStop() {}, width: 0 })) }); }
  offsetWidth = 0; offsetHeight = 0; clientWidth = 0; clientHeight = 0; scrollHeight = 0;
}

const fire = (node, type, e = {}) => { for (const fn of node.listeners[type] ?? []) fn({ target: node, preventDefault() {}, ...e }); };
const storage = new Map();       // what localStorage holds; storage.refuse makes it throw, as in some private windows
const refused = () => { if (storage.refuse) throw new Error('storage refused'); };
globalThis.document = { createElement: (tag) => new El(tag), getElementById: () => null, head: new El('head'), body: new El('body'), fonts: { ready: Promise.resolve() } };
document.activeElement = document.body;
globalThis.window = Object.assign(new El('window'), {
  devicePixelRatio: 1, matchMedia: () => ({ matches: false }),
  localStorage: { getItem: (k) => { refused(); return storage.get(k) ?? null; }, setItem: (k, v) => { refused(); storage.set(k, String(v)); } },
});
globalThis.localStorage = window.localStorage;
globalThis.devicePixelRatio = window.devicePixelRatio;
globalThis.location = new URL('file:///Alpenglow.html');
globalThis.matchMedia = window.matchMedia;
globalThis.requestAnimationFrame = () => 0;
globalThis.ResizeObserver = class { observe() {} };
globalThis.fetch = () => Promise.reject(new Error('no server'));

export { El, fire, storage };
