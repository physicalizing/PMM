// Page chrome shared by the task pages: the header (title, one-line intro, links), the task tabs, the footer, the
// loading panel inside the viewer, and the small widgets of the left column (text tabs, option lists, cards, sliders).
// Pages are plain HTML: <header class="top"></header><nav class="tasks"></nav><main ...>...</main><footer class="bottom"></footer>
// and call chrome({ task }) once. Nothing here knows about a task.

// the tabs, in their order; terrain/ (our rough-terrain page) is no tab: it opens by its URL and pfnn/ reuses its modules
export const TASKS = [
  { id: 'loco', href: '../loco/index.html', title: 'Locomotion', intro: 'Steer with the keyboard: the generator plans, the tracker walks it in physics.' },
  { id: 'pfnn', href: '../pfnn/index.html', title: 'Terrain vs PFNN', intro: 'One joystick, two characters on PFNN\'s heightmaps: the official PFNN, and PFNN\'s own procedure trained on Geno with its plans executed in physics.' },
  { id: 'gesture', href: '../gesture/index.html', title: 'Speech to gesture', intro: 'Pick a speech clip; the generator gestures along and physics executes it.' },
  { id: 'dance', href: '../dance/index.html', title: 'Music to dance', intro: 'Pick a song; the generator dances to it and the tracker performs it in physics.' },
  { id: 'between', href: '../between/index.html', title: 'In-betweening', intro: 'Pick an example, or drag your own start and target poses in; the generator fills the gap, physics executes it.' },
  { id: 'swim', href: '../swim/index.html', title: 'Swimming', intro: 'Steer a swimmer with 694 muscles: the generator plans its strokes from its own motion, physics executes them in water.' },
];
// the header shows the paper's title only
export const TITLE = 'Physicalizing the Motion Manifold through Supervised Tracking';
// whether the page took the phone path (shared/runtime.mjs MOBILE: the same user-agent test)
const PHONE = /iPhone|iPad|iPod|Android/i.test(globalThis.navigator?.userAgent ?? '');
export const LINKS = [
  { text: 'Paper', href: 'https://arxiv.org/abs/2612.26671' },
  { text: 'Code', href: 'https://github.com/physicalizing/PMM' },
  { text: 'Homepage', href: 'https://physicalizing.github.io/' },
];

// Embedding (e.g. an iframe on the project homepage): ?embed hides the header and footer (style.css html.embed) and
// ?theme=light|dark fixes the theme instead of following the OS. Both are applied when this module loads, before the
// stage reads its colours, and the task tabs carry them to the next page (EMBED_QUERY).
const QUERY = new URLSearchParams(globalThis.location?.search ?? '');
const EMBED = QUERY.has('embed');
const THEME = ['light', 'dark'].includes(QUERY.get('theme')) ? QUERY.get('theme') : null;
if (globalThis.document) {
  if (EMBED) document.documentElement.classList.add('embed');
  if (THEME) document.documentElement.dataset.theme = THEME;
}
const EMBED_QUERY = [EMBED ? 'embed=1' : null, THEME ? `theme=${THEME}` : null].filter(Boolean).join('&');

// Leaving a page ends its workers: on an iPhone the tab left behind (kept in the back-forward cache) held on to
// its workers' WebAssembly memory (MuJoCo, onnxruntime), and the next tab's onnxruntime ran out of memory. Every page
// imports this module before it starts a worker, so Worker is wrapped here to know them all; workers' own workers end
// with them. A page shown again from that cache reloads, since its workers are gone.
if (globalThis.document && globalThis.Worker) {
  const live = new Set(), Native = globalThis.Worker;
  globalThis.Worker = class extends Native {
    constructor(...args) { super(...args); live.add(this); }
    terminate() { live.delete(this); super.terminate(); }
  };
  addEventListener('pagehide', () => { for (const w of [...live]) w.terminate(); });
  addEventListener('pageshow', (e) => { if (e.persisted) location.reload(); });
}

export const $ = (sel, root = document) => root.querySelector(sel);
export const el = (tag, attrs = {}, ...kids) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === 'class') e.className = v;
    else if (k === 'style' && typeof v === 'object') for (const [sk, sv] of Object.entries(v)) { if (sk.startsWith('--')) e.style.setProperty(sk, sv); else e.style[sk] = sv; }
    else if (k.startsWith('on') && typeof v === 'function') e.addEventListener(k.slice(2), v);
    else if (k === 'text') e.textContent = v;
    else if (k === 'html') e.innerHTML = v;
    else e.setAttribute(k, v === true ? '' : v);
  }
  for (const c of kids.flat()) if (c != null) e.append(c);
  return e;
};

/** Fills header.top, nav.tasks and footer.bottom; `task` is one of TASKS' ids (pages that are not a task pass none,
 * and `root`: the path from them to demo/, for the task tabs). */
export function chrome({ task, root: base = './' } = {}) {
  const t = TASKS.find((x) => x.id === task);
  const header = $('header.top');
  if (header) {
    header.replaceChildren(
      el('h1', { text: TITLE }),
      el('div', { class: 'links' }, LINKS.map((l) => (l.href ? el('a', { href: l.href, target: '_blank', rel: 'noopener', text: l.text }) : el('span', { class: 'soon', title: 'coming soon', text: l.text })))),
    );
  }
  const nav = $('nav.tasks');
  if (nav) {
    const root = task ? '../' : base; // a task page, also one out of the tabs, sits one folder down
    nav.replaceChildren(...TASKS.map((x, i) => el('a', { href: root + x.id + '/index.html' + (EMBED_QUERY ? '?' + EMBED_QUERY : ''), class: x.id === task ? 'on' : null, 'aria-current': x.id === task ? 'page' : null },
      el('span', { class: 'n', text: String(i + 1).padStart(2, '0') }), x.title)),
      // a page of its own, not a task: the locomotion controller on another character
      el('a', { href: root + 'character/index.html', class: 'more', target: '_blank', rel: 'noopener', text: 'Customized character' }));
    // phones: the tabs scroll sideways in one row (style.css); the current one (e.g. 06 Swimming) is scrolled into sight
    const on = nav.querySelector('a.on');
    const reveal = () => { if (on && nav.scrollWidth > nav.clientWidth) nav.scrollLeft = Math.max(0, on.offsetLeft + on.offsetWidth - nav.clientWidth); };
    reveal();
    document.fonts?.ready.then(reveal); // the web font changes the tabs' widths
  }
  const footer = $('footer.bottom');
  if (footer && !footer.childElementCount) {
    footer.append(el('span', { text: `Networks: onnxruntime-web (WebAssembly / WebGPU) · rendering: three.js${PHONE ? ' · phone' : ''}` }));
  }
}

/** A loading panel over the viewer: rows of [label, bar, status]. Returns { set(key, frac, text), done(key, text), fail(msg), close() }. */
export function loadingPanel(view, title, rows) {
  const box = el('div', {}, el('h2', { text: title }));
  const r = {};
  for (const [key, label] of rows) {
    const i = el('i'), em = el('em', { text: 'waiting…' }), row = el('div', { class: 'row' }, el('span', { text: label }), el('b', {}, i), em);
    r[key] = { row, i, em };
    box.append(row);
  }
  const err = el('p', { class: 'err' });
  box.append(err);
  const wrap = el('div', { class: 'loading' }, box);
  view.append(wrap);
  return {
    set(key, frac, text) { const x = r[key]; if (!x) return; x.i.style.width = `${Math.round(100 * Math.max(0, Math.min(1, frac)))}%`; if (text != null) x.em.textContent = text; },
    done(key, text = 'ready') { const x = r[key]; if (!x) return; x.i.style.width = '100%'; x.em.textContent = text; x.row.classList.add('done'); },
    fail(msg) { err.textContent = msg; },
    close() { wrap.remove(); },
  };
}

/** Text tabs: options [{id, text, disabled}] → element; onChange(id). */
export function tabs(options, value, onChange) {
  const root = el('div', { class: 'tabs', role: 'tablist' });
  const set = (id) => { for (const b of root.children) b.setAttribute('aria-selected', String(b.dataset.id === id)); };
  for (const o of options) root.append(el('button', { role: 'tab', 'data-id': o.id, disabled: o.disabled, text: o.text, onclick: () => { set(o.id); onChange(o.id); } }));
  set(value);
  root.select = (id) => { set(id); };
  return root;
}

/** Option list (rows with a left bar): options [{id, text, sub}] → element; onChange(id). */
export function list(options, value, onChange) {
  const root = el('div', { class: 'list' });
  const set = (id) => { for (const b of root.children) b.setAttribute('aria-pressed', String(b.dataset.id === id)); };
  for (const o of options) root.append(el('button', { 'data-id': o.id, onclick: () => { set(o.id); onChange(o.id); } }, o.text, o.sub ? el('span', { class: 'sub', text: o.sub }) : null));
  set(value);
  root.select = set;
  return root;
}

/** A labelled slider row: returns the element; onInput(value) on every change. */
export function slider(label, { min, max, step, value, fmt = (v) => String(v) }, onInput) {
  const out = el('output', { text: fmt(value) });
  const input = el('input', { type: 'range', min, max, step, value, 'aria-label': label });
  input.addEventListener('input', () => { const v = Number(input.value); out.textContent = fmt(v); onInput(v); });
  const row = el('label', { class: 'slider' }, el('span', { text: label }), input, out);
  row.input = input;
  row.set = (v) => { input.value = v; out.textContent = fmt(Number(v)); };
  return row;
}

/** the baselines' papers: wherever a baseline's name shows, it links here */
export const PAPERS = {
  CAMDM: 'https://arxiv.org/abs/2404.15121', // Taming Diffusion Probabilistic Models for Character Control
  LDA: 'https://arxiv.org/abs/2211.09707', // Listen, Denoise, Action!
  'It Takes Two': 'https://arxiv.org/abs/2412.02419',
  PFNN: 'https://doi.org/10.1145/3072959.3073663', // Phase-Functioned Neural Networks for Character Control (not on arXiv)
};

/** a method's name as a link to its paper (a new tab), the header links' look (a faint ↗ after it); clicks and drags stay
 * on the link: a switch it sits in does not toggle, the viewer under it does not orbit */
export function paperLink(name, text = name) {
  const a = el('a', { class: 'paper', href: PAPERS[name], target: '_blank', rel: 'noopener', title: `${name}: the paper (opens a new tab)`, text });
  for (const ev of ['click', 'pointerdown', 'mousedown', 'dragstart']) a.addEventListener(ev, (e) => e.stopPropagation());
  return a;
}

/** A role switch: a small square filled with the role colour when on (text: a string or nodes, e.g. a paperLink). */
export function roleSwitch(text, color, checked, onChange) {
  const input = el('input', { type: 'checkbox' });
  input.checked = checked;
  input.addEventListener('change', () => onChange(input.checked));
  const row = el('label', { class: 'switch', style: { '--sw': color } }, input, text);
  row.input = input;
  return row;
}

/** The scene's display options (the same on every page): which switches, their labels and keys. */
export const DISPLAY = {
  mesh: { text: 'Mesh', value: true },
  skeleton: { text: 'Skeleton', value: false },
  ragdoll: { text: 'Ragdoll', value: true, title: 'the collision bodies of the simulated character: beside it while the mesh shows, in its place without' },
  trajectory: { text: 'Trajectory', value: true, title: 'the controller\'s plan: the 45 frames G sees, then grey' },
  reference: { text: 'Reference', value: true, title: 'the 60 Hz reference the tracker follows (root path)' },
  follow: { text: 'Follow', value: true, title: 'the cameras follow the characters' },
  footprints: { text: 'Footprints', value: true, title: 'foot skate, as in the paper\'s video: while a foot is planted (the task\'s skate rule) its sole is stamped faintly on the ground and kept 3 s; a planted foot builds a solid print, a sliding one a smear' },
  splashes: { text: 'Splashes', value: true, title: 'spray where a hand, a foot or the head crosses the surface fast' }, // swim/
};

/**
 * The display options of the 3D scene, one look on every page: a one-row toolbar of switches (class "ov display":
 * the viewer's bottom left, above the timeline when there is one; style.css places it), each choice kept in
 * localStorage under `demo.display2.<page>.<id>`.
 *
 *   const disp = displayOptions('loco', { items: ['mesh', 'skeleton', 'ragdoll', 'follow'], onChange: apply });
 *   view.append(disp);
 *   disp.values                   // {mesh: true, skeleton: false, ragdoll: true, follow: true}
 *   disp.set('ragdoll', true)     // e.g. from a key; calls onChange
 *   apply(disp.values)            // the page applies the initial values itself
 *
 * items: ids of DISPLAY (default mesh, skeleton, ragdoll, follow); Footprints (on by default) is always the last item
 * (shared/prints.mjs; prints: false leaves it out); defaults: {id: bool} over DISPLAY's values; keys: {id: 'C'} shown as
 * a hint; titles: {id: 'tooltip'} in place of DISPLAY's;
 * panel: false gives the bare group (to put inside a panel of the page's own).
 * onChange(values, id). Apply with actor.setDisplay(values) (footprints included) and stage.mode = values.follow ?
 * 'follow' : 'fixed'. The URL can override for one visit (not stored): ?display=skeleton,ragdoll,-mesh,footprints.
 */
export function displayOptions(page, { items = ['mesh', 'skeleton', 'ragdoll', 'follow'], defaults = {}, keys = {}, titles = {}, onChange = () => {}, panel = true, label = 'Display', prints = true } = {}) {
  items = [...items.filter((id) => id !== 'footprints'), ...(prints ? ['footprints'] : [])];
  const store = (id) => `demo.display2.${page}.${id}`; // display2: the current defaults (Ragdoll on)
  const values = {}, inputs = {};
  for (const id of items) {
    let v = defaults[id] ?? DISPLAY[id]?.value ?? false;
    try { const x = localStorage.getItem(store(id)); if (x === '1' || x === '0') v = x === '1'; } catch { /* storage off */ }
    values[id] = v;
  }
  for (const w of (new URLSearchParams(location.search).get('display') || '').split(',').filter(Boolean)) {
    const id = w.replace(/^-/, '');
    if (id in values) values[id] = !w.startsWith('-');
  }
  const save = (id) => { try { localStorage.setItem(store(id), values[id] ? '1' : '0'); } catch { /* storage off */ } };
  const group = el('div', { class: 'disp' }, items.map((id) => {
    const input = el('input', { type: 'checkbox' });
    input.checked = values[id];
    input.addEventListener('change', () => { values[id] = input.checked; save(id); onChange({ ...values }, id); });
    inputs[id] = input;
    const d = DISPLAY[id] ?? { text: id };
    return el('label', { class: 'switch', title: [titles[id] ?? d.title, keys[id] && `key ${keys[id]}`].filter(Boolean).join(' · ') || null }, input, d.text,
      keys[id] ? el('kbd', { text: keys[id] }) : null);
  }));
  const root = panel ? el('div', { class: 'ov display' }, el('div', { class: 'label', text: label }), group) : group;
  root.values = values;
  root.set = (id, v) => { if (!(id in values) || values[id] === v) return; values[id] = v; inputs[id].checked = v; save(id); onChange({ ...values }, id); };
  root.toggle = (id) => root.set(id, !values[id]);
  return root;
}

/** Reads a CSS custom property of :root (colours for three.js). */
export const cssVar = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

export const fmtTime = (s) => `${Math.floor(s / 60)}:${(s % 60).toFixed(1).padStart(4, '0')}`;
