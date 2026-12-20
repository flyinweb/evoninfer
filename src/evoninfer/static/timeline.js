import { html, number, empty, date, btn, progress } from './ui.js';

const phases = {
  request: 'Request',
  queue: 'Queue',
  prepare: 'Prepare',
  inference: 'Inference',
  prefill: 'Prefill',
  decode: 'Decode',
  recovery: 'Recovery',
  delivery: 'Delivery',
  first_event: 'First event',
};

const sources = {
  T: 'Target',
  D: 'DFlash2',
  L: 'Span lookup',
  H: 'Request hint',
  C: 'History',
  F: 'Forced',
  '?': 'Unknown',
};

function tokenPath(t) {
  const count = t.committed ?? t.output_tokens;
  const path = t.token_path || '';
  if (!path) return '';
  const start = count - path.length + 1;
  const routes = t.expert_path || [];
  const latest = routes.findLastIndex(Boolean);
  return html`<span
      class="token-strip"
      role="img"
      aria-label="Token sources, ${start} to ${count}: ${[...path].map((c) => sources[c]).join(', ')}"
    >
      ${[...path].map(
        (code, i) =>
          html`<i
            data-source="${code}"
            title="Token ${number(start + i)} · ${sources[code]}${routes[i] ? ' · Final-layer experts ' + routes[i].join(', ') : ''}"
          ></i>`,
      )} </span
    >${
      latest >= 0
        ? html`<span class="expert-row">
            <span>Token ${number(start + latest)} · Final-layer experts</span>
            <code>${routes[latest].join(' ')}</code>
          </span>`
        : ''
    }`;
}

function expertRows(t) {
  if (!t.expert_path) return '';
  const start = t.output_tokens - t.token_path.length + 1;
  return html`<details class="expert-list">
    <summary>Inspect final-layer expert routes</summary>
    ${t.expert_path.map((row, i) =>
      row
        ? html`<div class="expert-row">
            <span
              >Token ${number(start + i)} · ${sources[t.token_path[i]]}</span
            >
            <code>${row.join(' ')}</code>
          </div>`
        : '',
    )}
  </details>`;
}

function sourceLegend() {
  return html`<div class="legend">
    ${Object.entries(sources).map(
      ([code, name]) =>
        html`<span>
          <i class="legend-dot" data-source="${code}"></i>${name}</span
        >`,
    )}
  </div>`;
}

export function activeRequests(activity, tracing) {
  if (!activity) return html`<p class="muted">Checking active requests…</p>`;
  if (activity.error) return html`<p class="note warn">${activity.error}</p>`;
  if (!activity.items.length)
    return empty(
      'No active traces',
      tracing
        ? 'Send a request from Work or the API to follow it here.'
        : 'Enable recording or send a request with X-Evoninfer-Trace set to on.',
    );
  return html`<div class="rowend">
      <h3>In flight</h3>
      <span class="muted xs">${number(activity.items.length)} active</span>
    </div>
    ${activity.items.map(
      (t) =>
        html`<div class="flight-row">
          <div class="flight-meta">
            <b>${t.id.slice(4, 12)}</b>
            <strong class="${t.phase === 'queue' ? 'waiting' : ''}"
              >${phases[t.phase] || 'Receiving'}</strong
            >
            ${t.slot != null ? html`<span>Slot ${t.slot}</span>` : ''}
            ${t.queue_ms != null ? html`<span>Queued ${duration(t.queue_ms)}</span>` : ''}
            <span>${duration(t.elapsed_ms)} elapsed</span>
            ${t.committed != null ? html`<span>${number(t.committed)} committed</span>` : ''}
          </div>
          ${tokenPath(t)}
        </div>`,
    )}`;
}

export function recentPaths(items) {
  const recent = items
    .filter((t) => ['/v1/chat/completions', '/v1/responses'].includes(t.route))
    .slice(0, 6);
  if (!recent.length) return '';
  return html`<h3>Recently finished</h3>
    ${recent.map(
      (t) =>
        html`<button
          class="flight-row"
          type="button"
          data-action="trace"
          data-id="${t.id}"
        >
          <span class="flight-meta">
            <b>${t.id.slice(4, 12)}</b>
            <span>${date(t.time)}</span>
            <span
              >${t.status >= 400 ? 'Failed' : 'Completed'} ·
              ${duration(t.total_ms)}</span
            >
            ${t.output_tokens != null ? html`<span>${number(t.output_tokens)} output tokens</span>` : ''}
            ${t.draft_policy === 'low-acceptance' ? html`<span>Draft paused · Low acceptance</span>` : ''}
            ${t.draft_policy === 'memory-pressure' ? html`<span>Draft paused · Memory pressure</span>` : ''}
            ${t.native?.speculative_proposed > 0 ? html`<span>${number(t.native.speculative_accepted)} / ${number(t.native.speculative_proposed)} proposals accepted</span>` : ''}
          </span>
          ${tokenPath(t)}
        </button>`,
    )}`;
}

export function live(s) {
  if (!s.d.online || s.d.external)
    return empty(
      'Live traces unavailable',
      'Connect to a running EvonInfer server with its owner key.',
    );
  return html`<div class="inset">
    <div id="live-requests">${activeRequests(s.activity, s.d.tracing)}</div>
    ${sourceLegend()}
    <p class="timeline-note">
      Each mark shows one committed token, oldest first. Native streams show up
      to the last 64. Buffered calls show timings only.
    </p>
    <div id="recent-paths">${recentPaths(s.traces)}</div>
  </div>`;
}

function duration(ms) {
  if (!Number.isFinite(ms) || ms < 0) return '—';
  return ms < 1000 ? number(ms, 2) + ' ms' : number(ms / 1000, 2) + ' s';
}
const remedies = new Map([
  [
    'queue_full',
    [
      'The queue was full. Check active clients before retrying.',
      'Usage by key',
      'usage',
    ],
  ],
  [
    'memory_budget',
    [
      'The engine reached its memory limit. Check the footprint and choose a lighter profile.',
      'Hardware & cache',
      'hardware',
    ],
  ],
  [
    'context_length_exceeded',
    [
      'The input and reserved reply exceeded the context window. Shorten the conversation or review the profile limit.',
      'Review profiles',
      'profiles',
    ],
  ],
  [
    'client_disconnected',
    [
      'The client disconnected. Check its timeout and connection before sending again.',
      'Connection',
      'connection',
    ],
  ],
  [
    'structured_output_invalid',
    [
      'The reply did not match the requested format. Check the schema and output limit in Playground.',
      'Review in Playground',
      'playground',
    ],
  ],
  [
    'structured_output_refused',
    [
      'The model declined the structured reply. Review the task and schema in Playground.',
      'Review in Playground',
      'playground',
    ],
  ],
]);

export function measurements(t) {
  const native = t.native || {};
  const ms = (seconds) => (Number.isFinite(seconds) ? seconds * 1000 : null);
  return [
    [
      'Queue',
      t.queue_ms,
      'Check active clients and available conversation slots.',
    ],
    [
      'Read input',
      ms(native.prefill_seconds),
      'Keep shared instructions at the start so the engine can reuse them.',
    ],
    [
      'Generate',
      ms(native.decode_seconds),
      'Longer replies take more steps. Compare output length and decode speed.',
    ],
  ];
}

function interpretation(t, stages, link) {
  if (t.error || t.status >= 400) {
    const [text, label, page] = remedies.get(t.error) || [
      'Check the error code and the last recorded stage before retrying.',
    ];
    return html`<div class="request-failure">
      <strong>HTTP ${t.status}</strong>
      ${t.error ? html`<code>${t.error}</code>` : ''}
      <p>${text}</p>
      ${link && page ? btn(label, 'navigate', 'arrow', 'flat', page) : ''}
    </div>`;
  }
  if (!stages.every(([, v]) => Number.isFinite(v) && v >= 0))
    return 'Some stage timings are missing. Compare only the recorded values.';
  const longest = Math.max(...stages.map(([, v]) => v));
  const leaders = stages.filter(([, v]) => v === longest);
  if (
    leaders.length !== 1 ||
    !Number.isFinite(t.total_ms) ||
    longest > t.total_ms ||
    longest < t.total_ms / 2
  )
    return 'Compare the stages on the timeline. Preparation and delivery can also take time.';
  const label = {
    Queue: 'Waiting for a slot',
    'Read input': 'Reading input',
    Generate: 'Generating the reply',
  }[leaders[0][0]];
  return html`<strong
      >${label} took ${duration(longest)} of ${duration(t.total_ms)}.</strong
    >
    ${leaders[0][2]}`;
}

export function requestOverview(s) {
  if (!s.d.online || s.d.external) return '';
  const t = s.traces.find((row) =>
    ['/v1/chat/completions', '/v1/responses'].includes(row.route),
  );
  if (!t)
    return html`<div class="request-overview profile-line">
      <span class="muted"
        >${s.traceError || (s.d.tracing ? 'Send a message to see where the time goes.' : 'Record a request to see queue, input and generation times.')}</span
      >
      ${btn('View traces', 'navigate', 'trace', 'flat', 'traces')}
    </div>`;
  const stages = measurements(t);
  return html`<section
    class="request-overview card inset"
    aria-label="Last recorded request"
  >
    <div class="profile-line">
      <div>
        <h2>Last recorded request</h2>
        <small
          >${date(t.time)} · ${duration(t.total_ms)} total ·
          ${number(t.output_tokens)} output
          tokens${s.d.tracing ? '' : ' · Recording off'}</small
        >
      </div>
      ${btn('Inspect request', 'trace', 'trace', '', t.id)}
    </div>
    <div class="stage-meters">
      ${stages.map(
        ([name, v]) =>
          html`<div>
            <div class="profile-line">
              <strong>${name}</strong
              ><span
                >${Number.isFinite(v) && v >= 0 ? duration(v) : 'No reading'}</span
              >
            </div>
            ${v >= 0 && v <= t.total_ms ? progress(v, t.total_ms, name + ' time in milliseconds') : ''}
          </div>`,
      )}
    </div>
    <div class="request-advice">${interpretation(t, stages, true)}</div>
    <small>Bars share the same scale. Stages can overlap.</small>
  </section>`;
}

function split(title, first, second, labels, explanation) {
  const total = first + second;
  if (
    ![first, second, total].every((n) => Number.isSafeInteger(n) && n >= 0) ||
    !total
  )
    return '';
  return html`<div class="request-split">
    <div class="profile-line">
      <strong>${title}</strong
      ><b>${number((first / total) * 100, 1)}% ${labels[0]}</b>
    </div>
    ${progress(first, total, title + ' · ' + labels[0])}
    <small
      >${number(first)} ${labels[0]} · ${number(second)} ${labels[1]}</small
    >
    <p>${explanation}</p>
  </div>`;
}

export function requestInsights(t) {
  const n = t.native || {};
  const reused = n.reused_prefix_tokens,
    fresh = n.new_prefill_tokens;
  const consistent =
    Number.isSafeInteger(t.input_tokens) && reused + fresh === t.input_tokens;
  const proposed = n.speculative_proposed,
    accepted = n.speculative_accepted;
  return html`<div class="request-insights">
    <div class="request-advice">
      ${interpretation(t, measurements(t), false)}
    </div>
    ${consistent ? split('Input tokens', reused, fresh, ['reused', 'read now'], 'A matching prefix lets the engine skip earlier input. This share applies to this request only.') : ''}
    ${Number.isSafeInteger(proposed) ? split('Draft proposals', accepted, proposed - accepted, ['accepted', 'rejected'], 'The main model checks each proposal. Acceptance alone cannot tell you how much time was saved.') : ''}
  </div>`;
}

function band(spans, origin, scale) {
  return html`<svg
    class="lane-plot"
    viewBox="0 0 1000 18"
    preserveAspectRatio="none"
    aria-hidden="true"
  >
    <path
      class="plot-grid"
      d="M0 0v18 M250 0v18 M500 0v18 M750 0v18 M999 0v18"
    />
    ${spans
      .filter((x) => Object.hasOwn(phases, x.phase))
      .map((x) => {
        const left = Math.min(
          999,
          Math.max(0, ((origin + x.start_ms) / scale) * 1000),
        );
        const width = Math.min(
          1000 - left,
          Math.max(2, ((x.end_ms - x.start_ms) / scale) * 1000),
        );
        return html`<rect
          class="bar bar-${x.phase}"
          x="${left}"
          y="3"
          rx="2"
          width="${width}"
          height="12"
          ><title>
            ${phases[x.phase]} · ${duration(x.end_ms - x.start_ms)}
          </title></rect
        >`;
      })}
  </svg>`;
}
function ruler(end) {
  return html`<div class="lane-ruler">
    ${[0, 0.25, 0.5, 0.75, 1].map((i) => html`<span>${duration(i * end)}</span>`)}
  </div>`;
}
export function detail(t) {
  const spans = t.spans || [];
  if (!spans.length)
    return html`<p class="timeline-note">
      This record contains aggregate timing only. Record a new inference request
      to see individual phases.
    </p>`;
  const scale = Math.max(1, t.total_ms, ...spans.map((x) => x.end_ms));
  return html`<div class="phase-inspector">
    ${
      t.token_path
        ? html`<h3>Last ${t.token_path.length} committed tokens</h3>
            ${tokenPath(t)}${sourceLegend()}${expertRows(t)}`
        : ''
    }
    <div class="phase-row">
      <span>Elapsed</span>${ruler(scale)}<span></span>
    </div>
    ${Object.entries(phases).map(([key, label]) => {
      const rows = spans.filter((x) => x.phase === key);
      if (!rows.length) return '';
      return html`<div class="phase-row">
        <span><i class="legend-dot bar-${key}"></i>${label}</span
        >${band(rows, 0, scale)}<b
          >${duration(rows.reduce((a, x) => a + x.end_ms - x.start_ms, 0))}</b
        >
      </div>`;
    })}
  </div>`;
}
export function lanes(items) {
  if (!items.length)
    return empty(
      'No recorded calls',
      'Enable recording, then run one evaluation.',
    );
  const ordered = items.slice(0, 12).sort((a, b) => a.time - b.time);
  const baseline = ordered[0].time;
  const scale = Math.max(
    1,
    ...ordered.map((t) => t.time - baseline + t.total_ms),
  );
  return html`<div class="swimlane">
    <div class="lane-row axis">
      <span>Request</span>${ruler(scale)}<span>Wall time</span>
    </div>
    ${ordered.map(
      (t) =>
        html`<button
          class="lane-row"
          type="button"
          data-action="trace"
          data-id="${t.id}"
          aria-label="Inspect request ${t.id}, ${duration(t.total_ms)}"
        >
          <span class="lane-name"
            ><i class="result-dot ${t.status >= 400 ? 'failed' : ''}"></i
            ><b>${t.id.slice(4, 12)}</b><small>${date(t.time)}</small></span
          >
          ${band([{ phase: 'request', start_ms: 0, end_ms: t.total_ms }, ...(t.spans || []).filter((p) => p.phase !== 'inference')], t.time - baseline, scale)}
          <span class="lane-time">${duration(t.total_ms)}</span>
        </button>`,
    )}
    <div class="legend">
      ${Object.entries(phases).map(([k, l]) => html`<span><i class="legend-dot bar-${k}"></i>${l}</span>`)}
    </div>
    <p class="timeline-note">
      The latest ${ordered.length} requests share one clock. Select a request to
      inspect overlapping phases. Gray shows the measured request interval.
    </p>
  </div>`;
}
