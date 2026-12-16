// Template substitutions are always text unless produced by this tag.
class Fragment {
  constructor(value) {
    this.value = value;
  }
  toString() {
    return this.value;
  }
}
function escapeValue(value) {
  if (value instanceof Fragment) return value.value;
  if (Array.isArray(value)) return value.map(escapeValue).join('');
  return String(value ?? '').replace(
    /[&<>"']/g,
    (c) =>
      ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[
        c
      ],
  );
}
export function html(strings, ...values) {
  return new Fragment(
    strings.reduce(
      (result, part, i) =>
        result + part + (i < values.length ? escapeValue(values[i]) : ''),
      '',
    ),
  );
}
const paths = {
  inspector: 'M3 5h18v14H3z M15 5v14 M17 8h2m-2 3h2',
  appearance: 'M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0 M12 3v18 M15 6v12 M18 9v6',
  settings:
    'M10 3h4l.7 2.5 2 .9 2.3-.7 2 3.4-1.7 1.8v2.2l1.7 1.8-2 3.4-2.3-.7-2 .9L14 21h-4l-.7-2.5-2-.9-2.3.7-2-3.4 1.7-1.8v-2.2L3 9.1l2-3.4 2.3.7 2-.9z M15 12a3 3 0 1 0-6 0 3 3 0 0 0 6 0',
  sidebar: 'M3 5h18v14H3z M9 5v14 M5 8h2m-2 3h2',
  list: 'M5 6h2m3 0h10 M5 12h2m3 0h10 M5 18h2m3 0h10',
  lanes: 'M3 5v15h18 M6 7h7 M10 12h8 M14 17h6',
  grid: 'M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z',
  library: 'M4 4v16 M8 4v16 M12 4v16 M16 5l4 14',
  runs: 'M9 5l10 7-10 7z M4 5v14',
  cpu: 'M6 6h12v12H6z M9 9h6v6H9z M9 3v3m6-3v3M9 18v3m6-3v3M3 9h3m-3 6h3m12-6h3m-3 6h3',
  trace: 'M2 13h5l3-8 4 15 3-9 2 2h3',
  plug: 'M5 4l4 4m5-8 0 0 M10 2l4 4 M5 11l6-6 5 5-6 6z M12 14l2 2q2 2 5-1l2-2',
  book: 'M3 4q5-1 9 2 4-3 9-2v15q-5-1-9 2-4-3-9-2z M12 6v15',
  chat: 'M5 3h13a2 2 0 012 2v8a2 2 0 01-2 2H9l-5 4v-4a2 2 0 01-2-2V6a3 3 0 013-3z',
  server: 'M3 3h18v7H3z M3 14h18v7H3z M6 6.5h1m-1 11h1',
  chevron: 'M9 5l7 7-7 7',
  arrow: 'M4 12h15m-6-6 6 6-6 6',
  layers: 'M2 8l10-5 10 5-10 5z M2 12l10 5 10-5 M2 16l10 5 10-5',
  memory: 'M3 6h18v11H3z M6 9h3v5H6z M12 9h3v5h-3z M5 17v3m4-3v3m4-3v3m4-3v3',
  code: 'M8 6l-6 6 6 6m8-12 6 6-6 6m-3-15-3 18',
  math: 'M5 7h8M9 3v8m4 4h7m-7 4h7',
  agent: 'M4 7h12v11H4z M7 11h1m3 0h1 M10 3v4m6 4h4v8',
  long: 'M4 5h11a4 4 0 010 8H8a3 3 0 000 6h10m-3-3 3 3-3 3',
  plus: 'M12 4v16M4 12h16',
  upload: 'M12 16V3m-5 5 5-5 5 5 M4 16v4h16v-4',
  download: 'M12 3v13m-5-5 5 5 5-5 M4 17v4h16v-4',
  close: 'M5 5l14 14m0-14L5 19',
  stop: 'M6 6h12v12H6z',
  start: 'M7 4.5 19 12 7 19.5z',
  refresh: 'M20 10a8 8 0 10-1 7m1-13v6h-6',
  clock: 'M12 3a9 9 0 100 18 9 9 0 000-18z M12 7v5l3 2',
  menu: 'M3 6h18M3 12h18M3 18h18',
  search: 'M10 3a7 7 0 100 14 7 7 0 000-14z M15 15l6 6',
  disk: 'M5 5h14l3 11v3H2v-3z M2 15h20m-6 2h2',
  gauge: 'M3 17a9 9 0 1118 0 M6 17h12m-6-3 4-5',
  selfcheck:
    'M9 5H6a2 2 0 0 0-2 2v13a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7a2 2 0 0 0-2-2h-3M9 3h6v4H9zM8 14l3 3 5-6',
  check: 'M3 12l6 6L21 6',
  trash: 'M3 6h18M9 6V3h6v3 M6 6l1 15h10l1-15',
  braces: 'M9 3H7v6l-3 3 3 3v6h2m6-18h2v6l3 3-3 3v6h-2',
};
export function icon(name) {
  return html`<svg aria-hidden="true" class="ico" viewBox="0 0 24 24">
    <path d="${paths[name] || paths.library}" />
  </svg>`;
}
export function btn(label, action, glyph, kind = '', id = '') {
  return html`<button
    type="button"
    class="btn ${kind}"
    data-action="${action}"
    data-id="${id}"
  >
    ${glyph ? icon(glyph) : ''}${label}
  </button>`;
}
export function kv(label, value) {
  return html`<div class="kv">
    <span>${label}</span><b>${value ?? 'Unavailable'}</b>
  </div>`;
}
export function number(value, digits = 0) {
  return Number.isFinite(value)
    ? value.toLocaleString('en-US', { maximumFractionDigits: digits })
    : '—';
}
export function bytes(value) {
  if (!Number.isFinite(value)) return '—';
  for (const [size, unit] of [
    [2 ** 30, 'GiB'],
    [2 ** 20, 'MiB'],
    [2 ** 10, 'KiB'],
  ]) {
    if (value >= size) return number(value / size, 1) + ' ' + unit;
  }
  return number(value) + ' B';
}
export function date(value) {
  return Number.isFinite(value)
    ? new Date(value).toLocaleString('en-US', {
        month: 'short',
        day: 'numeric',
        hour: '2-digit',
        minute: '2-digit',
        second: '2-digit',
        hour12: false,
      })
    : '—';
}
export function pill(label, type = '') {
  return html`<span class="pill ${type}">${label}</span>`;
}
export function progress(value, max, label) {
  return Number.isFinite(value) && max > 0
    ? html`<progress
        class="meter"
        aria-label="${label}"
        max="${max}"
        value="${Math.min(max, value)}"
      ></progress>`
    : '';
}
export function section(title, action = '') {
  return html`<div class="sectionhead">
    <h2>${title}</h2>
    ${action}
  </div>`;
}
export function empty(title, hint) {
  return html`<div class="empty"><strong>${title}</strong>${hint}</div>`;
}
export function heading(title, description, actions = '') {
  return html`<div class="pagehead">
    <div>
      <h1>${title}</h1>
      <p class="sub">${description}</p>
    </div>
    <div class="actions">${actions}</div>
  </div>`;
}
export function engineArt() {
  const lanes = Array.from(
    { length: 9 },
    (_, i) =>
      html`<path
        d="M ${40 + i * 11} 0v${12 + i * 2}l23 23v32 M ${40 + i * 11} 200v-${13 + i * 2}l23-23v-32 M 222 ${22 + i * 7}h-18l-19 19h-18"
      />`,
  );
  return html`<svg
    class="engine-art"
    viewBox="0 0 222 200"
    aria-hidden="true"
    preserveAspectRatio="xMaxYMid slice"
  >
    <g fill="none" stroke="#487b65" stroke-width=".8">
      ${lanes}
      <rect x="60" y="59" width="106" height="82" rx="9" />
      <rect x="65" y="64" width="96" height="72" rx="7" />
      <path d="M0 79h28l14 14h17m-59 32h25l12-12h22m107 0h27l12 12h24" />
    </g>
    <g fill="none" stroke="#8ac9a4" stroke-width="1.4">
      <path d="m81 96 31-15 31 15-31 15z m0 7 31 15 31-15m-62 7 31 15 31-15" />
    </g>
  </svg>`;
}
