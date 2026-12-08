import {
  html,
  icon,
  btn,
  kv,
  bytes,
  number,
  date,
  pill,
  progress,
  section,
  empty,
  heading,
  engineArt,
} from './ui.js';

export const groups = [
  [
    'Workspace',
    [
      ['overview', 'Overview', 'grid'],
      ['datasets', 'Datasets', 'library'],
      ['runs', 'Evaluation runs', 'runs'],
    ],
  ],
  [
    'Observability',
    [
      ['hardware', 'Hardware & cache', 'cpu'],
      ['traces', 'Request traces', 'trace'],
    ],
  ],
  [
    '',
    [
      ['connection', 'Connection', 'plug'],
      ['guide', 'Quick start', 'book'],
    ],
  ],
];
const types = {
  agent: 'Agent',
  math: 'Math',
  code: 'Code',
  long: 'Long horizon',
  custom: 'Custom',
};
export function navigation(s) {
  const nav = (items) =>
    items.map(
      ([id, label, glyph]) =>
        html`<button
          class="nav ${s.page === id ? 'current' : ''}"
          aria-current="${s.page === id ? 'page' : 'false'}"
          data-page="${id}"
        >
          ${icon(glyph)}${label}
        </button>`,
    );
  const side = html`<div class="brand">
      <img src="/brand.svg" alt="" />
      <div><b>Nanoattention</b><small>STUDIO</small></div>
    </div>
    ${groups.slice(0, 2).map(
      ([title, items]) =>
        html`<div class="navgroup">${title}</div>
          ${nav(items)}`,
    )}
    <div class="sidefoot">
      ${nav(groups[2][1])}
      <div class="build">Studio / v${s.ws.version}</div>
    </div>`;
  const label = groups.flatMap((g) => g[1]).find((i) => i[0] === s.page)?.[1];
  const top = html`<div class="crumb">
      <button
        class="btn icon mobilemenu"
        type="button"
        data-action="menu"
        aria-label="Toggle navigation"
      >
        ${icon('menu')}</button
      >${icon('layers')}Workspace <span>/</span><strong>${label}</strong>
    </div>
    <div class="badge ${s.d.online ? '' : 'off'}">
      <span class="dot"></span
      >${s.d.online ? 'Server online' : 'Server offline'}
    </div>`;
  return [side, top];
}
export function tiles(items) {
  return html`<div class="dataset-grid">
    ${items.map(
      (d) =>
        html`<button
          class="card dataset-tile"
          data-action="dataset"
          data-id="${d.id}"
        >
          <span class="iconbox ${d.category}">${icon(d.category)}</span
          ><span
            ><b>${d.name}</b>
            <p>${d.description}</p>
            ${pill(types[d.category] || 'Dataset')}
            <span class="xs muted">${d.count} cases</span></span
          ><span class="arrow">${icon('chevron')}</span>
        </button>`,
    )}
  </div>`;
}
function metric(label, value, hint, glyph) {
  return html`<div class="card inset">
    <div class="cardtop">
      <span class="eyebrow">${label}</span>${icon(glyph)}
    </div>
    <div class="metric-value">${value}</div>
    <div class="muted xs">${hint}</div>
  </div>`;
}
function runsTable(runs) {
  if (!runs.length)
    return empty(
      'No evaluations yet',
      'Choose a dataset and run a case to see its score and timing here.',
    );
  return html`<div class="table-scroll">
    <table>
      <thead>
        <tr>
          <th>Dataset</th>
          <th>Status</th>
          <th>Passed / planned</th>
          <th>Started</th>
          <th></th>
        </tr>
      </thead>
      <tbody>
        ${runs.map(
          (r) =>
            html`<tr>
              <td>
                <button class="btn flat" data-action="run" data-id="${r.id}">
                  ${r.name}
                </button>
              </td>
              <td>
                ${pill(r.status, r.status === 'complete' ? 'good' : r.status === 'running' ? 'busy' : '')}
              </td>
              <td>${r.passed} / ${r.total}</td>
              <td>${date(r.started)}</td>
              <td>${btn('Inspect', 'run', 'arrow', 'flat', r.id)}</td>
            </tr>`,
        )}
      </tbody>
    </table>
  </div>`;
}
function traceTable(items) {
  if (!items.length)
    return empty(
      'No recorded calls',
      'Enable tracing, then make an API call or run an evaluation.',
    );
  return html`<div class="table-scroll">
    <table>
      <thead>
        <tr>
          <th>Request</th>
          <th>Endpoint</th>
          <th>HTTP</th>
          <th>Wall time</th>
          <th>Output</th>
          <th>Time</th>
        </tr>
      </thead>
      <tbody>
        ${items.map(
          (t) =>
            html`<tr>
              <td>
                ${btn(t.id.slice(4, 14), 'trace', null, 'flat trace-id', t.id)}
              </td>
              <td class="mono">${t.route}</td>
              <td>${pill(t.status, t.status < 400 ? 'good' : 'bad')}</td>
              <td>${number(t.total_ms, 1)} ms</td>
              <td>${number(t.output_tokens)}</td>
              <td>${date(t.time)}</td>
            </tr>`,
        )}
      </tbody>
    </table>
  </div>`;
}
function viewAll(label, page) {
  return btn(label, 'navigate', 'arrow', 'flat', page);
}
function sorted(list) {
  return [...list].sort(
    (a, b) =>
      ['agent', 'math', 'code', 'long', 'custom'].indexOf(a.category) -
      ['agent', 'math', 'code', 'long', 'custom'].indexOf(b.category),
  );
}
export function overview(s) {
  const { d, ws } = s,
    h = d.hardware || {},
    n = d.native || {},
    t = s.traces.find((t) => t.output_tokens > 0);
  const id = d.model === 'qwen4-35b-a3b' ? 'Qwen4-35B-A3B' : d.model;
  return html`${heading('Workspace overview', 'Inference, evaluations and request diagnostics in one workspace.', btn('New evaluation', 'new-run', 'plus', 'primary'))}
    <div class="hero-grid">
      <div class="engine">
        ${engineArt()}<span class="eyebrow">Inference engine</span>
        <h2>${id || 'Connect an engine'}</h2>
        <p>
          ${d.online ? (d.external ? 'OpenAI-compatible endpoint' : h.chip + ' · Native Metal runtime') : 'Start a local server or connect to an existing endpoint.'}
        </p>
        <div class="engine-meta">
          ${d.online && !d.external ? html`<span class="chip">DFlash2</span><span class="chip">${number(d.context)} context</span>` : btn('Connection settings', 'navigate', 'plug', '', 'connection')}
        </div>
      </div>
      <div class="card inset">
        <div class="cardtop">
          <span class="eyebrow">Unified memory</span>${icon('memory')}
        </div>
        <div class="metric-value">${bytes(h.ram_bytes)}</div>
        <div class="muted xs">${h.chip || 'Inference host unavailable'}</div>
        ${progress(n.metal_allocated_bytes, h.ram_bytes, 'Metal allocation as a share of physical memory')}
        <div class="meterline xs muted">
          <span>Metal allocated</span><b>${bytes(n.metal_allocated_bytes)}</b>
        </div>
      </div>
    </div>
    <div class="metric-grid">
      ${metric('Decode speed', t?.decode_tps == null ? '—' : number(t.decode_tps, 1) + ' tok/s', 'Latest recorded generation', 'gauge')}${metric('Hot prefix cache', bytes(n.prefix_storage_bytes), 'Budget ' + bytes(n.prefix_budget_bytes), 'layers')}${metric('Evaluations', number(ws.runs.length), ws.runs.length ? 'Latest ' + date(ws.runs[0].started) : 'No completed runs yet', 'runs')}
    </div>
    ${section('Evaluation library', viewAll('All datasets', 'datasets'))}${tiles(sorted(ws.datasets).slice(0, 4))}${section('Recent evaluations', viewAll('View history', 'runs'))}
    <div class="card">${runsTable(ws.runs.slice(0, 3))}</div>`;
}
export function library(s) {
  return html`${heading('Datasets', 'Browse the offline library or bring your own evaluation cases.', [btn('Import JSON', 'import', 'upload'), btn('Create dataset', 'create', 'plus', 'primary')])}
    <div class="filters">
      <label class="search"
        >${icon('search')}<input
          id="search"
          placeholder="Search datasets"
          aria-label="Search datasets"
          value="${s.search}" /></label
      ><select aria-label="Filter by category" id="category">
        <option value="">All categories</option>
        ${Object.entries(types).map(([k, v]) => html`<option value="${k}">${v}</option>`)}
      </select>
    </div>
    <div id="matches">${matches(s)}</div>`;
}
export function matches(s) {
  const term = s.search.trim().toLowerCase();
  const rows = sorted(
    s.ws.datasets.filter(
      (d) =>
        (!s.category || d.category === s.category) &&
        (d.name + ' ' + d.description + ' ' + d.id)
          .toLowerCase()
          .includes(term),
    ),
  );
  return rows.length
    ? tiles(rows)
    : empty('No matching datasets', 'Try another name or category.');
}
export function runList(s) {
  return html`${heading('Evaluation runs', 'Inspect results, per-case scores and the API calls behind each run.', btn('New evaluation', 'new-run', 'plus', 'primary'))}
    <div class="card">${runsTable(s.ws.runs)}</div>`;
}
function factCard(title, glyph, rows) {
  return html`<section class="card inset">
    <div class="cardtop">
      <h2>${title}</h2>
      ${icon(glyph)}
    </div>
    ${rows.map(([k, v]) => kv(k, v))}
  </section>`;
}
export function hardware(s) {
  const { d } = s,
    h = d.hardware || {},
    n = d.native || {};
  return html`${heading('Hardware & cache', 'Measurements from the selected inference server.', btn('Refresh', 'refresh', 'refresh'))}${d.external || !d.online ? html`<div class="note warn">This endpoint has no available Nanoattention diagnostics.</div>` : ''}
    <div class="grid2">
      ${factCard('Inference host', 'cpu', [
        ['Processor', h.chip],
        ['Operating system', h.os],
        ['Architecture', h.arch],
        ['CPU cores', h.cpu_cores],
        ['GPU cores', h.gpu_cores],
        ['Last sample', date(h.sampled_at)],
      ])}${factCard('Unified memory', 'memory', [
        ['Physical memory', bytes(h.ram_bytes)],
        ['Active pages', bytes(h.active_bytes)],
        ['Inactive pages', bytes(h.inactive_bytes)],
        ['Wired pages', bytes(h.wired_bytes)],
        ['Compressor footprint', bytes(h.compressed_bytes)],
        ['Free pages', bytes(h.free_bytes)],
        ['Swap used', bytes(h.swap_used_bytes)],
      ])}${factCard('Metal & KV', 'layers', [
        ['Metal allocated', bytes(n.metal_allocated_bytes)],
        ['Recommended working set', bytes(n.metal_recommended_bytes)],
        ['KV allocated', bytes(n.kv_allocated_bytes)],
        ['KV valid', bytes(n.kv_valid_bytes)],
        ['Resident slots', number(n.resident_slots)],
        ['Last native sample', date(n.sampled_at)],
      ])}${factCard('Prefix storage', 'disk', [
        ['Hot prefix cache', bytes(n.prefix_storage_bytes)],
        ['Hot budget', bytes(n.prefix_budget_bytes)],
        ['Disk cache', bytes(n.prefix_disk_bytes)],
        ['Disk budget', bytes(n.prefix_disk_limit)],
        ['Disk free on host', bytes(h.disk_free_bytes)],
        ['Parked ring state', bytes(n.parked_ring_bytes)],
      ])}${factCard('Runtime', 'server', [
        ['Context tokens', number(d.context)],
        ['Native worker starts', number(d.worker_starts)],
        ['Worker failures', number(d.failures)],
        ['Admission capacity', number(n.admission_capacity)],
      ])}
    </div>
    <p class="note">
      Apple silicon shares physical memory between the CPU and GPU. Metal
      allocation and its recommended working set measure different things.
      Native counters refresh after generation; a dash means the server has no
      sample.
    </p>`;
}
export function traces(s) {
  return html`${heading('Request traces', 'Inspect one recorded API call at a time.', [btn('Refresh', 'refresh', 'refresh'), btn('Clear history', 'clear-traces', 'trash', 'danger')])}
    <section class="card inset">
      <div class="rowend">
        <div>
          <h3>Record API calls</h3>
          <p class="muted xs">
            Store timings, token counts and cache counters on the inference
            server.
          </p>
        </div>
        <input
          type="checkbox"
          role="switch"
          class="switch"
          id="trace-switch"
          aria-label="Record API calls"
          ${s.d.tracing ? html`checked` : ''}
          ${!s.d.online || s.d.external ? html`disabled` : ''}
        />
      </div>
    </section>
    ${section('Recent requests', pill(s.traces.length + ' visible'))}
    <div class="card">${traceTable(s.traces)}</div>
    <p class="note">
      Individual requests can override recording with X-Nano-Trace set to on or
      off. Request text, tool arguments and credentials are excluded from
      traces.
    </p>`;
}
export function connection(s) {
  return html`${heading('Connection', 'Choose the inference server for evaluations and diagnostics.')}
    <form id="connection-form" class="card inset form-limit">
      <h2>Inference endpoint</h2>
      <label class="field"
        >Base URL<input
          required
          type="url"
          name="url"
          value="${s.ws.url}"
          placeholder="http://127.0.0.1:18767/v1" /></label
      ><label class="field"
        >API key<input
          name="key"
          type="password"
          autocomplete="off"
          placeholder="Enter a key when switching servers"
      /></label>
      <p class="muted xs">
        Use HTTP on loopback or HTTPS for a remote server. A supplied key stays
        in this Studio process until it closes.
      </p>
      <div class="sectionhead">
        <button class="btn primary" type="submit">Test & connect</button>
      </div>
    </form>`;
}
export function guide() {
  return html`${heading('Quick start', 'Connect an engine and verify your first agent tool call.')}
    <div class="help-grid">
      <section class="card inset">
        <h2>Start the local engine</h2>
        <p class="sub">
          From the source checkout on an Apple silicon Mac with the native
          toolchain installed, run the following commands. The first model
          download requires network access.
        </p>
        <pre>
uv sync --locked --extra inference
make native
uv run nanoagent models fetch
uv run nanoagent serve</pre>
      </section>
      <section class="card inset">
        <h2>Run an evaluation</h2>
        <p class="sub">
          Open Datasets, choose Agent work orders and run one case. The
          evaluator checks the tool call and compares the answer with a fresh
          receipt. Open the result for per-case timing.
        </p>
        ${viewAll('Browse datasets', 'datasets')}
      </section>
      <section class="card inset">
        <h2>Connect a harness</h2>
        <p class="sub">
          Use the server base URL, model ID qwen4-35b-a3b and the local key
          printed by nanoagent key. The CLI can also launch Pi with a separate
          provider profile.
        </p>
        <pre>uv run nanoagent pi -- --thinking off --print "Say hello."</pre>
      </section>
    </div>`;
}
