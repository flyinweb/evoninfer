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
} from './ui.js';

import { lanes, live, requestOverview } from './timeline.js';

export const groups = [
  [
    'Workspace',
    [
      ['overview', 'Overview', 'grid'],
      ['profiles', 'Profiles', 'layers'],
      ['playground', 'Playground', 'code'],
      ['usage', 'Usage', 'gauge'],
    ],
  ],
  [
    'Evaluation',
    [
      ['datasets', 'Datasets', 'library'],
      ['runs', 'Evaluation runs', 'runs'],
    ],
  ],
  [
    'Diagnostics',
    [
      ['reports', 'Self-check', 'selfcheck'],
      ['hardware', 'Hardware & cache', 'cpu'],
      ['traces', 'Request traces', 'trace'],
    ],
  ],
  [
    '',
    [
      ['setup', 'Model setup', 'cpu'],
      ['settings', 'Settings', 'settings'],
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
export function quickSummary(s) {
  const u = s.localSummary;
  return localTelemetry(s) && validLoad(u) && measured(u.totals?.requests)
    ? `${number(u.open_connections)} connected · ${number(u.totals.requests)} ${u.totals.requests === 1 ? 'request' : 'requests'} today (UTC)`
    : 'Usage';
}
export function navigation(s) {
  const nav = (items) =>
    items.map(
      ([id, label, glyph]) =>
        html`<button
          class="nav ${s.page === id ? 'current' : ''}"
          aria-current="${s.page === id ? 'page' : 'false'}"
          data-page="${id}"
          title="${label}"
          aria-label="${label}"
        >
          ${icon(glyph)}<span>${label}</span>
        </button>`,
    );
  const side = html`<div class="brand">
      <img src="/brand.png" alt="" />
      <div><b>EvonWork</b><small>EvonInfer</small></div>
    </div>
    ${groups.slice(0, -1).map(
      ([title, items]) =>
        html`<div class="navgroup">${title}</div>
          ${nav(items)}`,
    )}
    <div class="sidefoot">
      ${nav(groups.at(-1)[1])}
      <div class="build">
        <span class="build-mark"></span>EvonInfer
        <span>v${s.ws.version}</span>
      </div>
    </div>`;
  const label =
    s.page === 'bot'
      ? 'Workspace'
      : groups.flatMap((g) => g[1]).find((i) => i[0] === s.page)?.[1];
  const bot = s.page === 'bot';
  const unknown = s.snapshotLost && s.page === 'overview';
  const engine = !s.d.online
    ? {
        action: 'start-local',
        label: 'Start engine',
        short: 'Start',
        glyph: 'start',
      }
    : s.d.restart_supported
      ? {
          action: 'quick-restart',
          label: 'Restart engine',
          short: 'Restart',
          glyph: 'refresh',
        }
      : {
          action: 'engine-settings',
          label: 'Engine settings',
          short: 'Settings',
          glyph: 'settings',
        };
  const pending = s.restarting ? 'Restarting…' : s.starting ? 'Starting…' : '';
  const top = html`<nav class="mode-switch" aria-label="Workspace">
      <button
        type="button"
        data-action="switch-mode"
        data-id="bot"
        title="Chat and tasks with EvonBot"
        aria-pressed="${bot}"
      >
        ${icon('chat')}Work
      </button>
      <button
        type="button"
        data-action="switch-mode"
        data-id="server"
        title="Models, API and diagnostics in EvonInfer"
        aria-pressed="${!bot}"
      >
        ${icon('server')}Server
      </button>
    </nav>
    ${
      !bot
        ? html`<div class="crumb">
            <button
              class="btn icon mobilemenu"
              type="button"
              data-action="menu"
              aria-controls="sidebar"
              aria-expanded="${window.matchMedia('(max-width: 759px)').matches ? document.body.classList.contains('menu-open') : document.body.classList.contains('sidebar-expanded')}"
              aria-label="Toggle navigation"
            >
              ${icon('sidebar')}</button
            ><strong>${label}</strong>
          </div>`
        : html`<strong class="bot-context-name">EvonBot</strong>`
    }
    <div class="top-status">
      ${!bot && !unknown && s.settings && s.ws.url === s.settings.local_endpoint && s.localSummary?.online ? html`<button class="engine-control server-quick" type="button" data-page="usage" title="Open local Server usage"><span id="server-quick">${quickSummary(s)}</span></button>` : ''}
      ${!bot && !unknown && s.settings && s.ws.url === s.settings.local_endpoint && (s.localSummary?.stop_supported || s.localSummary?.policy?.loaded) ? html`<button class="engine-control server-stop" type="button" data-action="stop-local" aria-label="Stop Server" title="Stop Server">${icon('stop')}<span>Stop</span></button>` : ''}
      ${bot ? html`<button type="button" class="btn workspace-help" data-action="work-permissions" title="Work permissions" aria-label="Work permissions">${icon('plug')}</button><button type="button" class="btn bot-activity-toggle" data-action="inspector" aria-controls="bot-inspector" aria-label="Model activity" hidden>${icon('trace')}<span>Model activity</span></button>` : ''}
      ${
        bot
          ? html`<button
              type="button"
              class="btn workspace-help"
              data-action="workspace-guide"
              aria-controls="workspace-guide"
              aria-label="Workspace guide"
              title="Workspace guide"
            >
              ${icon('book')}
            </button>`
          : unknown
            ? html`<div class="badge off">
                <span class="dot"></span
                ><span class="status-label">Status unknown</span>
              </div>`
            : serverBadge(s.d)
      }
      ${
        !bot &&
        !unknown &&
        s.page !== 'settings' &&
        s.settings &&
        s.ws.url === s.settings.local_endpoint
          ? html`<button
              type="button"
              class="engine-control"
              aria-label="${pending || engine.label}"
              title="${pending || engine.label}"
              data-action="${engine.action}"
              ${pending ? 'disabled' : ''}
            >
              ${icon(engine.glyph)}<span class="engine-label"
                >${pending || engine.label}</span
              >
              <span class="engine-short" aria-hidden="true"
                >${pending || engine.short}</span
              >
            </button>`
          : ''
      }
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
function capacity(title, used, limit, description, format = bytes) {
  const known = measured(used) && measured(limit) && limit > 0;
  return html`<div
    class="server-capacity ${known && used > limit ? 'over-budget' : ''}"
  >
    <div class="profile-line">
      <strong>${title}</strong>
      <span
        >${known ? format(used) + ' / ' + format(limit) : limit === 0 ? 'Disabled' : 'No reading'}</span
      >
    </div>
    ${known ? progress(used, limit, title) : ''}
    <small>${description}</small>
  </div>`;
}
function localTelemetry(s) {
  const { d, localSummary: u } = s;
  return (
    d.online &&
    !d.external &&
    u?.online &&
    s.ws.url === s.settings?.local_endpoint &&
    d.runtime_id &&
    u.runtime_id === d.runtime_id
  );
}

// Keep only counts from this engine in memory. Hidden windows leave gaps.
export function sampleLoad(s) {
  const u = s.localSummary;
  if (!localTelemetry(s) || !validLoad(u)) {
    s.loadSamples = [];
    return;
  }
  const bucket = Math.floor(u.as_of / 5000);
  s.loadSamples = (s.loadSamples || []).filter(
    (row) =>
      row.runtime === u.runtime_id &&
      row.bucket > bucket - 12 &&
      row.bucket < bucket,
  );
  s.loadSamples.push({
    runtime: u.runtime_id,
    bucket,
    waiting: u.queued,
    active: u.generating,
  });
}

function trend(rows) {
  if (!rows?.length) return '';
  const last = rows.at(-1).bucket;
  const peak = Math.max(...rows.map((r) => r.active + r.waiting));
  const waiting = Math.max(...rows.map((r) => r.waiting));
  const scale = 36 / Math.max(1, peak);
  return html`<div class="load-history">
    <div>
      <strong>Last minute</strong>
      <small>Peak queue · ${number(waiting)} waiting</small>
      <small>${rows.length} of 12 samples · gaps are unobserved</small>
    </div>
    <svg
      role="img"
      aria-label="In-progress and queued requests, oldest to newest. Peak combined load: ${peak}."
      viewBox="0 0 240 42"
      preserveAspectRatio="none"
    >
      ${rows.map((row) => {
        const x = 222 - 20 * (last - row.bucket),
          y = 40 - scale * row.active;
        return html`<g
          ><title>
            ${row === rows.at(-1) ? 'Now' : (last - row.bucket) * 5 + 's ago'} ·
            ${row.active} in progress · ${row.waiting} waiting
          </title>
          <rect x="${x}" y="40" width="16" height="2" fill="currentColor" />
          <rect
            x="${x}"
            y="${y}"
            width="16"
            height="${40 - y}"
            class="load-active" />
          <rect
            x="${x}"
            y="${y - scale * row.waiting}"
            width="16"
            height="${scale * row.waiting}"
            class="load-waiting"
        /></g>`;
      })}
    </svg>
    <div class="load-key"><small>In progress</small><small>Waiting</small></div>
  </div>`;
}

function measured(value) {
  return Number.isSafeInteger(value) && value >= 0;
}

export function serverBadge(d) {
  const issue = d.online && !d.external && memoryStatus(d);
  const label = !d.online
    ? 'Server offline'
    : !issue
      ? 'Server online'
      : d.memory_guard?.blocked === true
        ? 'Requests blocked'
        : 'Check memory';
  return html`<div
    class="badge ${!d.online || issue ? 'off' : ''}"
    title="${issue || label}"
  >
    <span class="dot"></span><span class="status-label">${label}</span>
  </div>`;
}

function budgetCheck(g) {
  const c = g.last_budget_check;
  if (
    !measured(g.limit_bytes) ||
    !g.limit_bytes ||
    !['cold', 'resident'].includes(c?.phase) ||
    !measured(c.measured_bytes) ||
    !measured(c.startup_bytes) ||
    !measured(c.measured_bytes + c.startup_bytes)
  )
    return null;
  return { ...c, needed: c.measured_bytes + c.startup_bytes };
}

function memoryStatus(d) {
  const g = d.memory_guard || {};
  if (g.blocked === true)
    return 'Requests blocked. Choose a lighter profile and restart the engine.';
  if (d.hardware?.pressure === 'Critical')
    return 'macOS is short on memory. Close other apps or switch to a lighter profile before retrying.';
  if (
    measured(g.accounted_bytes) &&
    measured(g.limit_bytes) &&
    g.limit_bytes > 0 &&
    g.accounted_bytes > g.limit_bytes
  )
    return 'Engine usage is above its limit. Review the profile before retrying.';
  const check = budgetCheck(g);
  if (!d.worker_pid && check?.phase === 'cold' && check.needed > g.limit_bytes)
    return 'The last startup check exceeded the engine limit. Try a lighter profile.';
  return '';
}

function memoryMap(d) {
  if (!d.online || d.external) return '';
  const g = d.memory_guard || {},
    h = d.hardware || {},
    n = d.native || {};
  const limit = g.limit_bytes,
    used = g.accounted_bytes;
  const bounded = measured(limit) && limit > 0;
  const warning = memoryStatus(d);
  const check = budgetCheck(g);
  const cold = check?.phase === 'cold';
  const needed = check?.needed;
  const margin = bounded && measured(used) ? limit - used : null;
  const summary =
    margin === null
      ? 'Waiting for an engine reading'
      : margin < 0
        ? bytes(-margin) + ' over the engine limit'
        : bytes(margin) + ' below the engine limit';
  const released = new Map([
    ['idle_timeout', 'The model was idle. The next request can reload it.'],
    [
      'system_pressure',
      'macOS needed memory. Wait for pressure to ease before retrying.',
    ],
    [
      'memory_budget',
      'The engine reached its limit. Review the profile and retry.',
    ],
  ]).get(g.last_unload);
  return html`<section
    class="card inset memory-map"
    aria-label="Memory and cache guide"
  >
    <div class="profile-line">
      <div>
        <h2>
          ${g.blocked === true ? 'Engine limit exceeded' : h.pressure === 'Critical' ? 'Critical memory pressure' : warning && !d.worker_pid && cold ? 'Model could not fit' : summary}
        </h2>
        <p class="${warning ? 'memory-alert' : ''}">
          ${warning || (!d.worker_pid && released) || (h.pressure === 'Warning' ? 'Memory pressure is rising. Check other apps before increasing the engine limit.' : 'The engine limit caps usage. Space below it is not free memory on this Mac.')}
        </p>
      </div>
      ${btn('Review profiles', 'navigate', 'layers', '', 'profiles')}
    </div>
    <div class="server-capacities">
      ${capacity('Engine now', used, limit, 'Includes the server and its worker.')}
      ${capacity('Session peak', g.peak_bytes, limit, 'Highest observed use since the server started.')}
      ${capacity('Limit on this Mac', limit, h.ram_bytes, 'CPU and GPU share this memory. The limit is not reserved.')}
    </div>
    ${
      check
        ? html`<div
            class="budget-check ${needed > limit ? 'memory-alert' : ''}"
          >
            <strong
              >${cold ? 'Last startup check' : 'Last running check'}</strong
            >
            <span
              >${bytes(check.measured_bytes)}
              measured${cold || check.startup_bytes ? ' + ' + bytes(check.startup_bytes) + ' to start' : ''}
              ·
              ${needed > limit ? bytes(needed - limit) + ' over limit' : bytes(limit - needed) + ' below limit'}</span
            >
            ${needed > limit && cold ? html`<span>Startup includes the space needed to load the model, even when current usage is low.</span>` : ''}
          </div>`
        : ''
    }
    <details id="memory-explain">
      <summary>How does the server reuse previous work?</summary>
      <div class="server-capacities">
        ${capacity('Conversation state', n.kv_valid_bytes, n.kv_allocated_bytes, 'Saved attention data lets the model continue without rereading every token.')}
        ${capacity('Hot prefix cache', n.prefix_storage_bytes, n.prefix_budget_bytes, 'Matching input, such as repeated tool instructions, can be reused from memory.')}
        ${capacity('Disk prefix cache', n.prefix_disk_bytes, n.prefix_disk_limit, 'Stored on the SSD. A matching prefix can be restored into memory.')}
      </div>
      <div class="profile-line">
        <p>
          These readings can overlap. Cache size alone cannot tell you how much
          input a request reused.
        </p>
        ${btn('Inspect requests', 'navigate', 'trace', 'flat', 'traces')}
      </div>
    </details>
  </section>`;
}

function validLoad(u) {
  return (
    [u.as_of, u.open_connections, u.queued, u.generating].every(measured) &&
    u.as_of > 0 &&
    u.queued + u.generating <= u.open_connections
  );
}

function connectionMap(u, samples, slots) {
  const total = u.open_connections;
  const parts = [
    ['In progress', u.generating, 'active', 0],
    ['Waiting', u.queued, 'waiting', u.generating],
    [
      'Other',
      total - u.queued - u.generating,
      'other',
      u.generating + u.queued,
    ],
  ];
  const waiting = samples.filter((r) => r.waiting > 0).length;
  const hint = !total
    ? 'No connections at this reading.'
    : u.queued
      ? measured(slots) && slots > 0 && u.generating === slots
        ? 'All configured slots are busy. Check active clients first. Adding slots can increase memory use.'
        : 'Requests are waiting. The slot count alone cannot explain this queue. Inspect live activity for the current stage.'
      : waiting
        ? 'The queue has cleared since an earlier sample.'
        : 'No queue observed. Brief waits can happen between samples.';
  return html`<div class="connection-map">
    <div class="profile-line">
      <strong
        >${number(total)} open
        ${total === 1 ? 'connection' : 'connections'}</strong
      >
      <small
        >Queue seen in ${waiting} of ${samples.length}
        ${samples.length === 1 ? 'sample' : 'samples'}</small
      >
    </div>
    ${
      total
        ? html`<svg
            role="img"
            aria-label="${parts.map(([name, count]) => name + ' ' + number(count)).join(', ')}"
            viewBox="0 0 ${total} 8"
            preserveAspectRatio="none"
          >
            ${parts.map(([, count, kind, offset]) => html`<rect class="load-${kind}" x="${offset}" width="${count}" height="8" />`)}
          </svg>`
        : ''
    }
    <div class="connection-key">
      ${parts.map(([name, count, kind]) => html`<span><i class="load-${kind}"></i>${name} · ${number(count)}</span>`)}
    </div>
    <p>${hint}</p>
    <small
      >In progress includes reading input and generating output. Other
      connections may be idle or handling a different request. One client can
      open several connections.</small
    >
  </div>`;
}

function unavailableHealth(s) {
  if (!s.d.online || s.d.external || s.ws.url !== s.settings?.local_endpoint)
    return '';
  const u = s.localSummary;
  const reason = !u?.online
    ? 'The engine responded, but its activity summary did not. Check the connection and owner key.'
    : !localTelemetry(s)
      ? 'The readings could not be matched to this engine. This can happen during a restart.'
      : 'The connection counts or sample time are missing or inconsistent.';
  const warning = memoryStatus(s.d);
  return html`<section
    class="server-health card inset"
    aria-label="Server health"
    data-unavailable
  >
    <div class="profile-line">
      <h2>Live activity unavailable</h2>
      <div class="actions">
        ${btn('Check again', 'refresh-health', 'refresh')}
        ${warning ? btn('Memory details', 'navigate', 'memory', '', 'hardware') : btn('Connection settings', 'navigate', 'plug', 'flat', 'connection')}
      </div>
    </div>
    ${warning ? html`<p class="memory-alert">${warning}</p>` : ''}
    <p>${reason} Counts will return automatically after a valid reading.</p>
  </section>`;
}

export function health(s) {
  if (!localTelemetry(s) || !validLoad(s.localSummary))
    return unavailableHealth(s);
  const { d, localSummary: u } = s;
  const p = d.engine_profile || {},
    guard = d.memory_guard || {},
    n = d.native || {};
  const report = d.verified_report_id;
  const errors = u.totals?.errors;
  const usageAction =
    u.queued > 0
      ? btn('Active clients', 'navigate', 'gauge', '', 'usage')
      : errors > 0
        ? btn(
            number(errors) + (errors === 1 ? ' error today' : ' errors today'),
            'usage-today',
            'trace',
          )
        : btn('Usage by key', 'navigate', 'gauge', '', 'usage');
  const warning = memoryStatus(d);
  const trouble =
    warning ||
    (u.queued > 0
      ? 'Requests are waiting. Check which clients are active.'
      : !report
        ? 'Run a self-check to verify streaming and tool calls.'
        : u.generating
          ? 'Processing requests'
          : 'Ready for requests');
  return html`<section
    class="server-health card inset"
    aria-label="Server health"
  >
    <div class="profile-line">
      <div>
        <h2>${u.profile_name || 'Local server'}</h2>
        <p class="${warning ? 'memory-alert' : ''}">${trouble}</p>
      </div>
      <div class="actions">
        ${warning ? btn('Memory details', 'navigate', 'memory', '', 'hardware') : usageAction}
        ${btn('Self-check', 'navigate', 'selfcheck', '', 'reports')}
      </div>
    </div>
    <div class="server-capacities">
      ${capacity('In progress', u.generating, p.slots, number(u.queued) + ' waiting · ' + number(u.open_connections) + ' connections', number)}
      ${capacity('Engine memory', guard.accounted_bytes, guard.limit_bytes, 'Current usage against the engine limit.')}
      ${capacity('Prefix cache', n.prefix_storage_bytes, n.prefix_budget_bytes, 'Memory used to reuse earlier input.')}
    </div>
    ${trend(s.loadSamples)}
    <details id="server-explain">
      <summary>How requests run</summary>
      ${connectionMap(u, s.loadSamples, p.slots)}
      ${btn('Watch live requests', 'watch-live', 'trace', 'flat')}
      ${!d.tracing ? html`<small>Recording is off. Only requests that opt in to tracing appear in the live view.</small>` : ''}
      <ol class="server-pipeline">
        <li>
          <strong>Queue</strong>
          <p>
            Requests wait for a free conversation slot. An open connection can
            be idle.
          </p>
          ${btn('Connection details', 'navigate', 'gauge', 'flat', 'usage')}
        </li>
        <li>
          <strong>Read input</strong>
          <p>
            Matching text can reuse cached work. Cache size measures storage,
            not the fraction of hits.
          </p>
          ${btn('Hardware & cache', 'navigate', 'cpu', 'flat', 'hardware')}
        </li>
        <li>
          <strong>Generate</strong>
          <p>
            ${p.dflash === true ? 'DFlash2 proposes tokens. The main model checks them before delivery.' : 'The model sends each accepted token as the response grows.'}
          </p>
          ${btn('Request traces', 'navigate', 'trace', 'flat', 'traces')}
        </li>
      </ol>
      <small
        >${report ? 'Startup checks passed for this engine.' : 'No verified startup report for this engine.'}
        · Sampled every 5 seconds while visible.</small
      >
    </details>
  </section>`;
}
export function overview(s) {
  if (s.snapshotLost)
    return html`${heading('Server overview', '')}
      <section class="server-health card inset" aria-label="Server health">
        <h2>Unable to refresh server status</h2>
        <p role="status">
          The console could not get a complete update. The engine may still be
          running. Live readings will return automatically when the connection
          recovers.
        </p>
        <div class="actions">
          ${btn('Check again', 'refresh-health', 'refresh')}
        </div>
      </section>`;
  const { d, ws } = s,
    h = d.hardware || {},
    n = d.native || {},
    guard = d.memory_guard || {};
  const trace = s.traces.find((t) => t.output_tokens > 0);
  const model = d.model === 'qwen4-35b-a3b' ? 'Qwen4-35B-A3B' : d.model;
  const gpu = h.gpu_system_in_use_bytes;
  const local = d.online && !d.external;
  return html`${heading('Server overview', '', html`${btn('New evaluation', 'new-run', 'plus', 'flat')}${d.online ? btn('Open Playground', 'navigate', 'code', '', 'playground') : ''}${btn(d.online ? 'Manage profiles' : 'Set up this Mac', 'navigate', 'layers', 'primary', 'profiles')}`)}
    <section class="runtime-hero">
      <div class="hero-content">
        <div class="hero-label">${icon('cpu')} Inference engine</div>
        <h2>${model || 'Connect an engine'}</h2>
        <p>
          ${local ? [h.chip || 'Local server', d.engine_profile?.kernel].filter(Boolean).join(' · ') : d.online ? 'OpenAI-compatible endpoint' : 'Set up a local profile or connect to an existing server.'}
        </p>
        <div class="hero-foot">
          ${local ? html`${d.engine_profile?.dflash === true ? html`<span>DFlash2</span><i></i>` : ''}<span>${number(d.context)} token context</span>` : btn('Connection settings', 'navigate', 'plug', '', 'connection')}
        </div>
      </div>
      <div class="silicon" aria-hidden="true">
        <div class="silicon-shadow"></div>
        <div class="silicon-layer back"></div>
        <div class="silicon-layer middle"></div>
        <div class="silicon-layer die"><span></span></div>
      </div>
    </section>
    ${health(s)} ${requestOverview(s)}
    <div class="metric-grid overview-stats">
      ${metric('Unified memory', bytes(h.ram_bytes), h.pressure ? 'Pressure · ' + h.pressure : 'Inference host', 'memory')}
      ${metric('GPU in use', bytes(gpu), 'Entire inference host', 'cpu')}
      ${metric('Decode speed', trace?.decode_tps ? number(trace.decode_tps, 1) + ' tok/s' : '—', 'Last recorded generation', 'gauge')}
    </div>
    <div class="overview-bottom">
      <section>
        ${section('Evaluation library', viewAll('All datasets', 'datasets'))}${tiles(sorted(ws.datasets).slice(0, 4))}
      </section>
      <section>
        ${section('Engine activity', viewAll('Hardware', 'hardware'))}
        <div class="card activity">
          ${kv('Worker', d.worker_pid ? 'PID ' + d.worker_pid : local ? 'Unloaded' : '—')}
          ${kv('Engine footprint', bytes(guard.accounted_bytes))}
          ${kv('Engine budget', bytes(guard.limit_bytes))}
          ${progress(guard.accounted_bytes, guard.limit_bytes, 'Total engine budget used')}
          ${kv('Hot prefix cache', bytes(n.prefix_storage_bytes))}
          ${btn('Memory settings', 'memory-settings', 'settings', 'flat')}
        </div>
      </section>
    </div>
    ${section('Recent evaluations', viewAll('View history', 'runs'))}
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
  return html`${heading('Hardware & cache', 'Measurements from the selected inference server.', btn('Refresh', 'refresh', 'refresh'))}${d.external || !d.online ? html`<div class="note warn">${d.local_host ? 'Showing this Mac. Connect the engine for model memory and cache counters.' : 'Extended diagnostics are unavailable on this endpoint.'}</div>` : ''}
    ${memoryMap(d)}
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
        ['Memory pressure', h.pressure],
        ['GPU in use · entire Mac', bytes(h.gpu_system_in_use_bytes)],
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
        ['Worker PID', d.worker_pid || 'Unloaded'],
        ['Total engine budget', bytes(d.memory_guard?.limit_bytes)],
        ['Accounted footprint', bytes(d.memory_guard?.accounted_bytes)],
        ['Peak in this session', bytes(d.memory_guard?.peak_bytes)],
        ['Last release', d.memory_guard?.last_unload || '—'],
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
  return html`${heading('Request traces', 'Follow requests from arrival through delivery.', [btn('Refresh', 'refresh', 'refresh'), btn('Clear history', 'clear-traces', 'trash', 'danger')])}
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
    ${section(
      s.traceMode === 'live' ? 'Activity' : 'Recent requests',
      html`<div class="segmented" aria-label="Trace view">
        ${[
          ['list', 'List', 'list'],
          ['lanes', 'Swimlanes', 'lanes'],
          ['live', 'Live', 'trace'],
        ].map(
          ([id, name, symbol]) =>
            html`<button
              data-action="trace-mode"
              data-id="${id}"
              aria-pressed="${s.traceMode === id}"
            >
              ${icon(symbol)}${name}
            </button>`,
        )}
      </div>`,
    )}
    <div class="card">
      ${s.traceError ? html`<p class="note warn">${s.traceError}</p>` : ''}
      ${s.traceMode === 'live' ? live(s) : s.traceError ? '' : s.traceMode === 'lanes' ? lanes(s.traces) : traceTable(s.traces)}
    </div>
    <p class="note">
      Individual requests can override recording with X-Evoninfer-Trace set to
      on or off. Request text, tool arguments and credentials are excluded from
      traces.
    </p>`;
}
export function connection(s, embedded = false) {
  return html`${embedded ? '' : heading('Connection', 'Choose the inference server for evaluations and diagnostics.')}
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
        in this EvonWork session until it closes.
      </p>
      <div class="sectionhead">
        <button class="btn primary" type="submit">Test & connect</button>
      </div>
    </form>`;
}
export function guide() {
  return html`${heading('Quick start', 'Connect an engine and verify your first agent tool call.', btn('Workspace guide', 'workspace-guide', 'book'))}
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
uv run evoninfer models fetch
uv run evoninfer serve</pre>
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
          printed by evoninfer key. The CLI can also launch Pi with a separate
          provider profile.
        </p>
        <pre>uv run evoninfer pi -- --thinking off --print "Say hello."</pre>
      </section>
    </div>`;
}
