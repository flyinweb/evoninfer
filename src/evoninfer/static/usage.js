import { html, heading, btn, date, number } from './ui.js';

const dayMs = 86400000;
const utcLabel = (ms) =>
  new Date(ms).toLocaleDateString('en-US', {
    timeZone: 'UTC',
    month: 'short',
    day: 'numeric',
  });

// Older endpoints only have period totals. Incomplete history is not zero traffic.
function series(u) {
  if (!Array.isArray(u.daily) || u.days <= 1 || u.daily.length !== u.days)
    return [];
  const valid = (n) => Number.isSafeInteger(n) && n >= 0;
  const keys = new Map(
    u.keys.map((k) => [
      k.id,
      { requests: 0, errors: 0, input_tokens: 0, output_tokens: 0 },
    ]),
  );
  const rows = [];
  for (const d of u.daily) {
    if (
      !d ||
      !valid(d.start_ms) ||
      d.start_ms !== u.from_ms + rows.length * dayMs ||
      !valid(d.denied_requests) ||
      !Array.isArray(d.keys)
    )
      return [];
    const seen = new Set();
    let requests = 0,
      errors = 0;
    for (const k of d.keys) {
      if (
        !k ||
        !keys.has(k.id) ||
        seen.has(k.id) ||
        !valid(k.requests) ||
        !valid(k.errors) ||
        k.errors > k.requests
      )
        return [];
      const counts = keys.get(k.id);
      for (const field of Object.keys(counts)) {
        if (!valid(k[field])) return [];
        counts[field] += k[field];
      }
      seen.add(k.id);
      requests += k.requests;
      errors += k.errors;
    }
    rows.push({ ...d, requests, errors });
  }
  if (
    u.keys.some((k) =>
      Object.entries(keys.get(k.id)).some(([name, total]) => k[name] !== total),
    )
  )
    return [];
  const sum = (field) => rows.reduce((n, r) => n + r[field], 0);
  return sum('requests') === u.totals.requests &&
    sum('errors') === u.totals.errors &&
    sum('denied_requests') === u.denied_requests
    ? rows
    : [];
}

function traffic(rows, selected) {
  if (!rows.length) return '';
  const peak = Math.max(1, ...rows.map((r) => r.requests + r.denied_requests));
  return html`<section class="usage-chart" aria-label="Daily API traffic">
    <div class="usage-bar">
      <h2>Daily requests</h2>
      <div class="traffic-key">
        <span>Successful</span><span>Errors</span><span>Unauthorized</span>
      </div>
    </div>
    <div class="traffic-days" data-days="${rows.length}">
      ${rows.map((row) => {
        const label = utcLabel(row.start_ms);
        const ok = row.requests - row.errors;
        const title = `${label} UTC · ${number(ok)} successful · ${number(row.errors)} errors · ${number(row.denied_requests)} unauthorized`;
        const y = (value) => 100 - (100 * value) / peak;
        return html`<button
          type="button"
          data-action="usage-day"
          data-id="${row.start_ms}"
          aria-pressed="${row === selected}"
          title="${title}"
          aria-label="${title}"
        >
          ${rows.length === 7 ? html`<b>${number(row.requests + row.denied_requests)}</b>` : ''}
          <svg
            aria-hidden="true"
            viewBox="0 0 24 100"
            preserveAspectRatio="none"
          >
            <rect width="24" y="${y(ok)}" height="${(100 * ok) / peak}" />
            <rect
              width="24"
              y="${y(row.requests)}"
              height="${(100 * row.errors) / peak}"
            />
            <rect
              width="24"
              y="${y(row.requests + row.denied_requests)}"
              height="${(100 * row.denied_requests) / peak}"
            />
          </svg>
          <span
            >${rows.length === 7 ? label : new Date(row.start_ms).getUTCDate()}</span
          >
        </button>`;
      })}
    </div>
    <div class="usage-bar">
      <small
        >${utcLabel(rows[0].start_ms)} – ${utcLabel(rows.at(-1).start_ms)} UTC ·
        Select a day to inspect its keys.</small
      >
      <button
        type="button"
        class="btn flat"
        data-action="usage-day"
        data-id=""
        aria-pressed="${!selected}"
      >
        All days
      </button>
    </div>
  </section>`;
}

// Timings are optional and intentionally contain no credential identity.
// Match the displayed time window only. Never attribute an event to a key.
function recentErrors(s, selected) {
  if (!s.d.online || s.d.external) return '';
  const start = selected?.start_ms ?? s.usage.from_ms;
  const end = selected ? start + dayMs : s.usage.as_of + 1;
  const recent = s.traces
    .filter((t) => t.status >= 400 && t.time >= start && t.time < end)
    .slice(0, 3);
  return html`<div class="traffic-records">
      <span
        >${
          s.traceError ||
          (recent.length
            ? 'Recent errors in this period · All keys · Traces omit key identity.'
            : 'No matching errors in recent traces. Usage counts continue when recording is off.')
        }</span
      >
      ${btn('Request traces', 'navigate', 'trace', 'flat', 'traces')}
    </div>
    ${s.traceError ? '' : recent.map((t) => btn(`HTTP ${t.status} · ${date(t.time)}`, 'trace', 'trace', 'flat', t.id))}`;
}

function diagnosis(s, scope, keys, selected) {
  const failures = keys
    .filter((k) => k.errors > 0)
    .sort((a, b) => b.errors - a.errors);
  const failed = failures[0];
  return html`<div class="traffic-notes">
    <strong
      >${number(scope.requests - scope.errors)} successful ·
      ${number(scope.errors)} errors · ${number(scope.denied_requests)}
      unauthorized</strong
    >
    ${
      failed
        ? html`<div>
            <span
              >${failed.name} had ${number(failed.errors)}
              ${failed.errors === 1 ? 'error' : 'errors'} in
              ${number(failed.requests)}
              ${failed.requests === 1 ? 'request' : 'requests'}.
            </span>
          </div>`
        : ''
    }
    ${scope.denied_requests ? html`<div>Unauthorized calls are counted separately. Check the key configured on the client.</div>` : ''}
    ${failed ? recentErrors(s, selected) : ''}
    ${!scope.requests && !scope.denied_requests ? html`<div>No completed requests recorded for this period.</div>` : ''}
  </div>`;
}

export function usage(s) {
  const periods = [
    [1, 'Today'],
    [7, '7 days'],
    [30, '30 days'],
  ];
  const bar = html`<div class="usage-bar">
    <nav class="actions" aria-label="Usage period">
      ${periods.map(([days, label]) => html`<button type="button" class="btn" data-action="usage-period" data-id="${days}" aria-pressed="${s.usageDays === days}">${label}</button>`)}
    </nav>
    ${s.ws.url === s.settings?.local_endpoint ? btn('Manage keys', 'manage-keys', 'settings') : ''}
  </div>`;
  const title = heading('Usage', 'Live connections and API traffic by key.');
  const u = s.usage;
  if (!u)
    return html`${title}${bar}
      <p role="status">${s.usageError || 'Loading usage…'}</p>`;
  const rows = series(u);
  const selected = rows.find((row) => row.start_ms === s.usageDay);
  const scope = selected || { ...u.totals, denied_requests: u.denied_requests };
  const keyed = new Map(u.keys.map((k) => [k.id, k]));
  const keys = selected
    ? selected.keys
        .map((k) => ({ ...keyed.get(k.id), ...k }))
        .sort((a, b) => b.requests - a.requests)
    : u.keys;
  const metrics = [
    ['Open connections', u.open_connections],
    ['Generating now', u.generating],
    ['Queued now', u.queued],
    [
      s.usageDays === 1
        ? 'Authenticated today'
        : `Authenticated · ${s.usageDays} days`,
      u.totals.requests,
    ],
  ];
  return html`${title}${bar}
    <dl class="usage-metrics">
      ${metrics.map(
        ([label, value]) =>
          html`<div>
            <dt>${label}</dt>
            <dd>${number(value)}</dd>
          </div>`,
      )}
    </dl>
    ${traffic(rows, selected)}
    <section class="usage-breakdown" aria-labelledby="key-usage">
      <h2 id="key-usage">
        Usage by key ·
        ${selected ? utcLabel(selected.start_ms) + ' UTC' : s.usageDays === 1 ? 'Today UTC' : s.usageDays + ' days'}
      </h2>
      ${diagnosis(s, scope, keys, selected)}
      ${
        keys.length
          ? html` <table class="usage-table">
              <thead>
                <tr>
                  ${['Key', ...(selected ? [] : ['Connected now']), 'Requests', 'Errors', 'Input tokens', 'Output tokens', 'Last request'].map((label) => html`<th scope="col">${label}</th>`)}
                </tr>
              </thead>
              <tbody>
                ${keys.map(
                  (k) =>
                    html`<tr>
                      <th scope="row">
                        ${k.name}${k.revoked ? html` <small>Revoked</small>` : ''}${k.id !== 'owner' ? html`<small class="usage-key-id">${k.id.slice(-8)}</small>` : ''}
                      </th>
                      ${
                        selected
                          ? ''
                          : html`<td data-label="Connected now">
                              <span
                                >${number(k.open_connections)}${k.generating ? html`<small class="usage-live">${number(k.generating)} generating</small>` : ''}${k.queued ? html`<small class="usage-live">${number(k.queued)} queued</small>` : ''}</span
                              >
                            </td>`
                      }
                      <td data-label="Requests">${number(k.requests)}</td>
                      <td
                        data-label="Errors"
                        class="${k.errors ? 'usage-errors' : ''}"
                      >
                        ${number(k.errors)}
                      </td>
                      <td data-label="Input tokens">
                        ${number(k.input_tokens)}
                      </td>
                      <td data-label="Output tokens">
                        ${number(k.output_tokens)}
                      </td>
                      <td data-label="Last request">
                        ${k.last_used ? date(k.last_used) : '—'}
                      </td>
                    </tr>`,
                )}
              </tbody>
            </table>`
          : ''
      }
      <p class="settings-hint">
        Errors count authenticated calls with HTTP status 400 or higher. Last
        request times are local. Updated ${date(u.as_of)}
      </p>
    </section>`;
}
