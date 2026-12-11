import { html, heading, btn, date, number } from './ui.js';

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
  const metrics = [
    ['Open connections', u.open_connections],
    ['Generating now', u.generating],
    ['Queued now', u.queued],
    [
      s.usageDays === 1
        ? 'API requests today'
        : `API requests · ${s.usageDays} days`,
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
    <section class="usage-breakdown" aria-labelledby="key-usage">
      <h2 id="key-usage">Usage by key</h2>
      <table class="usage-table">
        <thead>
          <tr>
            ${['Key', 'Connected', 'Requests', 'Errors', 'Input tokens', 'Output tokens', 'Last request'].map((label) => html`<th scope="col">${label}</th>`)}
          </tr>
        </thead>
        <tbody>
          ${u.keys.map(
            (k) =>
              html`<tr>
                <th scope="row">
                  ${k.name}${k.revoked ? html` <small>Revoked</small>` : ''}${k.id !== 'owner' ? html`<small class="usage-key-id">${k.id.slice(-8)}</small>` : ''}
                </th>
                <td data-label="Connected">
                  <span
                    >${number(k.open_connections)}${k.generating ? html`<small class="usage-live">${number(k.generating)} generating</small>` : ''}${k.queued ? html`<small class="usage-live">${number(k.queued)} queued</small>` : ''}</span
                  >
                </td>
                <td data-label="Requests">${number(k.requests)}</td>
                <td data-label="Errors">${number(k.errors)}</td>
                <td data-label="Input tokens">${number(k.input_tokens)}</td>
                <td data-label="Output tokens">${number(k.output_tokens)}</td>
                <td data-label="Last request">
                  ${k.last_used ? date(k.last_used) : '—'}
                </td>
              </tr>`,
          )}
        </tbody>
      </table>
      <p class="settings-hint">
        ${number(u.denied_requests)} unauthorized requests · UTC calendar days ·
        Updated ${date(u.as_of)}
      </p>
    </section>`;
}
