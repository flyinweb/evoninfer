import { html, number, empty, date } from './ui.js';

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

function duration(ms) {
  return ms < 1000 ? number(ms, 2) + ' ms' : number(ms / 1000, 2) + ' s';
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
