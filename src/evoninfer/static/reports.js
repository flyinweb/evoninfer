import { html, icon, heading, btn, number, bytes } from './ui.js';

const modes = {
  startup: 'Engine startup',
  serve: 'Startup check',
  verify: 'Live check',
  preflight: 'Preflight',
  download: 'File preparation',
};
const states = {
  pass: 'Passed',
  fail: 'Failed',
  warning: 'Needs review',
  skipped: 'Skipped',
  partial: 'Partial',
};
const stamp = (value) =>
  new Date(value).toLocaleString('en-US', {
    dateStyle: 'medium',
    timeStyle: 'medium',
  });
const toggle = (value) =>
  typeof value === 'boolean' ? (value ? 'On' : 'Off') : '—';

export function download(report) {
  const link = document.createElement('a');
  link.href = URL.createObjectURL(
    new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' }),
  );
  link.download = 'evoninfer-' + report.id + '.json';
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}
function facts(rows) {
  return html`<dl class="report-facts">
    ${rows
      .filter(([, v]) => v != null && v !== '—')
      .map(
        ([k, v]) =>
          html`<div>
            <dt>${k}</dt>
            <dd>${v}</dd>
          </div>`,
      )}
  </dl>`;
}
function profile(r) {
  const h = r.hardware,
    c = r.selection,
    a = r.active,
    b = r.resources,
    m = r.measurements;
  const limits = (p) => [
    ['Weights', p.weights],
    ['Engine memory limit', bytes(p.engine_limit_bytes)],
    ['Context tokens', number(p.context)],
    ['Conversation slots', number(p.slots)],
    ['DFlash2', toggle(p.dflash ?? p.draft)],
    ['Adaptive draft control', toggle(p.adaptive_draft)],
    ['First checkpoint', number(p.prefix_first_tokens)],
    ['Prompt microbatch', number(p.prompt_microbatch ?? p.prompt_batch)],
    ['Max output tokens', number(p.max_tokens)],
    ['PLE cache (MiB)', number(p.ple_cache_mib)],
    ['Compact prefill', toggle(p.compact_prefill)],
    ['Recurrent checkpoints', number(p.recurrent_checkpoints)],
    ['Experimental 32K window', toggle(p.experimental_window)],
    ['Joined prompt tails', toggle(p.joined_tail)],
    ['Disk prefix reuse', toggle(p.persistent_prefix)],
    ['Recirculation', toggle(p.recirculation)],
  ];
  return html`<section class="card inset report-profile">
    <h2>Recorded configuration</h2>
    <div class="report-groups">
      ${
        h
          ? html`<div>
              <h3>Mac</h3>
              ${facts([
                ['Startup code', r.startup_code],
                ['Incident', r.incident],
                ['Chip', h.chip],
                ['Unified memory', bytes(h.ram_bytes)],
                ['CPU cores', number(h.cpu_cores)],
                ['GPU cores', number(h.gpu_cores)],
                ['System', h.os],
                ['Architecture', h.arch],
              ])}
            </div>`
          : ''
      }
      ${
        c
          ? html`<div>
              <h3>Selected profile</h3>
              ${facts([['Weights', c.variant], ['Kernel selection', c.kernel], ['Use case', c.use_case || c.workload], ['Agent profile', c.agent_profile], ...limits(c)])}
            </div>`
          : ''
      }
      ${
        b
          ? html`<div>
              <h3>Resource plan</h3>
              ${facts([
                ['Engine budget', bytes(b.budget_bytes)],
                [
                  'Reserved outside engine',
                  h?.ram_bytes && b.budget_bytes
                    ? bytes(h.ram_bytes - b.budget_bytes)
                    : null,
                ],
                ['Weight files', bytes(b.weight_bytes)],
                ['Download', bytes(b.download_bytes)],
                ['Additional disk', bytes(b.additional_disk_bytes)],
              ])}
            </div>`
          : ''
      }
      ${
        a && Object.keys(a).length
          ? html`<div>
              <h3>Engine at test time</h3>
              ${facts([['Running kernel', a.kernel], ...limits(a)])}
            </div>`
          : ''
      }
      ${
        m
          ? html`<div>
              <h3>Measured during the check</h3>
              ${facts([
                [
                  'First visible token',
                  Number.isFinite(m.ttft_ms) ? number(m.ttft_ms) + ' ms' : null,
                ],
                ['Engine lifetime peak', bytes(m.peak_bytes)],
                ['Tool test requests', number(m.tool_requests)],
              ])}
              <p class="muted xs">
                This short probe does not measure sustained throughput.
              </p>
            </div>`
          : ''
      }
    </div>
    ${
      r.recommendation
        ? html`<div class="report-advice">
            <strong
              >Hardware recommendation ·
              ${r.recommendation.variant}${r.recommendation.draft ? ' + DFlash2' : ''}</strong
            >
            <p>${r.recommendation.reason}</p>
          </div>`
        : ''
    }
    <details>
      <summary>Build and model revisions</summary>
      ${facts([['Report ID', r.id], ['Engine instance', r.runtime_id], ['Time in UTC', r.created], ['Client fingerprint', r.client_build || 'Unavailable'], ...(r.snapshots || []).map((p) => [p.name, p.revision])])}
    </details>
    <details>
      <summary>Preview exported JSON</summary>
      <pre>${JSON.stringify(r, null, 2)}</pre>
    </details>
  </section>`;
}

export function label(r) {
  return r.status === 'partial' &&
    ['verify', 'startup'].includes(r.mode) &&
    ['Streaming answer', 'Agent tools'].every((name) =>
      r.checks.some((c) => c.name === name && c.status === 'pass'),
    )
    ? 'Live tests passed'
    : states[r.status];
}

function reportView(r, data, d) {
  const counts = ['pass', 'warning', 'fail', 'skipped'].map((status) => [
    status,
    r.checks.filter((row) => row.status === status).length,
  ]);
  const live = ['verify', 'serve', 'startup'].includes(r.mode);
  const title = label(r);
  const otherBuild =
    r.client_build && data.client_build && r.client_build !== data.client_build;
  const linked = live && d.online && r.id === d.verified_report_id;
  return html`<article aria-label="Selected report" class="report-main">
    <section class="card inset">
      <div class="report-top">
        <div>
          <div class="report-label">${modes[r.mode]} · ${stamp(r.created)}</div>
          <h2>${title}</h2>
          <p class="muted">
            ${r.model}${r.selection?.variant ? ' · ' + r.selection.variant : ''}${r.hardware?.chip ? ' · ' + r.hardware.chip : ''}
          </p>
        </div>
        ${btn('Export JSON', 'report-download', 'download', '', r.id)}
      </div>
      ${r.decision ? html`<p class="report-scope">${r.decision}</p>` : ''}
      <div class="report-counts">
        ${counts.map(([k, n]) => html`<span data-result="${k}"><b>${n}</b> ${states[k]}</span>`)}
      </div>
      <p class="report-scope">
        ${otherBuild ? 'Recorded with a different client build. ' : ''}${linked ? 'Verified on the current engine instance.' : live ? 'Historical result. This report does not verify the current engine.' : r.mode === 'download' ? 'Files only. No inference was tested.' : 'Configuration only. No inference was tested.'}
      </p>
      <ul class="report-checks">
        ${r.checks.map(
          (row) =>
            html`<li data-result="${row.status}">
              <div>
                <strong>${row.name}</strong>
                <p>${row.message}</p>
              </div>
              <span class="report-status">${states[row.status]}</span>
            </li>`,
        )}
      </ul>
    </section>
    ${profile(r)}
  </article>`;
}
function isLocal(s) {
  return s.settings && s.ws.url === s.settings.local_endpoint;
}
export function page(s) {
  const h = s.health || {},
    data = h.data,
    offline = !s.d.online || s.d.external;
  const title = heading(
    'Self-check',
    'Check this Mac and inspect past results.',
    btn('Refresh', 'report-refresh', 'refresh'),
  );
  if (!isLocal(s))
    return html`${title}
      <div class="card inset">
        <h2>Local reports are private</h2>
        <p>Select this Mac’s engine to view reports or run checks.</p>
        ${btn('Open connection', 'navigate', 'plug', '', 'connection')}
      </div>`;
  const error = h.error
    ? html`<p role="alert" class="note warn">${h.error}</p>`
    : '';
  if (!data)
    return html`${title}${error || html`<p role="status">Loading local reports…</p>`}`;
  const rows = data.reports;
  const selected = rows.find((r) => r.id === h.selected) || rows[0];
  const busy = data.running || h.pending;
  return html`${title}
    <div class="reports">
      <section class="card report-controls" aria-label="Available checks">
        <div>
          <div>
            <h2>Preflight</h2>
            <p>
              Check
              ${data.saved ? 'the last prepared weights and saved limits' : 'the recommended configuration'}
              without downloading files or running inference.
            </p>
          </div>
          <button
            type="button"
            class="btn"
            data-action="report-preflight"
            ${busy ? 'disabled' : ''}
          >
            ${icon('cpu')}Run preflight
          </button>
        </div>
        <div>
          <div>
            <h2>
              Live engine
              <span
                class="report-status"
                data-result="${offline ? 'skipped' : 'pass'}"
                >${offline ? 'Offline' : 'Online'}</span
              >
            </h2>
            <p>
              ${offline ? 'Start the local engine to test streaming and tool use.' : 'Send a short prompt and a sample tool task to this Mac. No personal files are used.'}
            </p>
          </div>
          ${offline ? btn('Model setup', 'navigate', 'layers', '', 'setup') : html`<button type="button" class="btn primary" data-action="report-live" ${busy ? 'disabled' : ''}>${icon('runs')}Run live check</button>`}
        </div>
      </section>
      ${error}
      ${busy ? html`<p role="status" class="report-notice">${data.running ? data.progress : h.pending}…</p>` : ''}
      ${data.tuning_blocked ? html`<p class="note warn">Local tuning is paused. Run a successful startup or live check to resume recommendations.</p>` : ''}
      <div class="reports-layout">
        ${
          selected
            ? reportView(selected, data, s.d)
            : html`<section class="card inset report-empty">
                <h2>No reports yet</h2>
                <p>
                  Start with a preflight to check your Mac, memory limits and
                  model files. Startup checks are also saved here automatically.
                </p>
              </section>`
        }
        <section aria-label="Report history" class="card inset report-history">
          <h2>History</h2>
          <p class="muted">
            The last 10 reports stay on this Mac. Exports include hardware and
            configuration details. Keys, paths and conversations are excluded.
          </p>
          ${rows.map(
            (r, i) =>
              html`<button
                type="button"
                data-action="report-select"
                data-id="${r.id}"
                aria-pressed="${selected.id === r.id ? 'true' : 'false'}"
              >
                <strong>${modes[r.mode]}${i === 0 ? ' · Latest' : ''}</strong
                ><span>${stamp(r.created)}</span>
                <span class="report-status" data-result="${r.status}"
                  >${label(r)}</span
                >
              </button>`,
          )}
        </section>
      </div>
    </div>`;
}

let sequence = 0;
export async function open(s, ux, reset = false) {
  const seq = ++sequence;
  if (reset || !s.health) s.health = { selected: s.nextReport };
  s.nextReport = null;
  const h = s.health;
  if (!isLocal(s)) {
    s.health = null;
    ux.render();
    return;
  }
  try {
    const data = await ux.api('setup/reports');
    if (seq !== sequence || s.page !== 'reports' || !isLocal(s)) return;
    if (h.data?.running && !data.running) h.selected = null;
    if (h.selected && !data.reports.some((r) => r.id === h.selected)) {
      h.selected = null;
      h.error =
        'That report is no longer in the last ten. Showing the latest available result.';
    } else h.error = '';
    h.data = data;
  } catch (e) {
    if (seq === sequence) h.error = e.message;
  }
  if (seq === sequence && s.page === 'reports') ux.render();
}
export async function action(name, id, s, ux) {
  if (name === 'report-open') {
    s.nextReport = id;
    ux.navigate('reports');
    return;
  }
  if (name === 'report-refresh') {
    await ux.sync();
    return open(s, ux);
  }
  const h = s.health;
  if (!h?.data || !isLocal(s)) return;
  if (name === 'report-download') {
    const r = h.data.reports.find((item) => item.id === id);
    if (r) download(r);
    return;
  }
  if (name === 'report-select') {
    h.selected = id;
    ux.render();
    document
      .querySelector('.report-main')
      ?.scrollIntoView({ block: 'nearest' });
    document
      .querySelector('.report-history [aria-pressed=true]')
      ?.focus({ preventScroll: true });
    return;
  }
  if (h.pending || h.data.running) return;
  h.pending =
    name === 'report-preflight'
      ? 'Checking configuration'
      : 'Starting the live check';
  h.error = '';
  ux.render();
  try {
    if (name === 'report-preflight') {
      const r = await ux.api('setup/reports', 'POST', {});
      h.selected = r.id;
    } else if (name === 'report-live') {
      const plan = await ux.api('setup/review', 'POST', { intent: 'verify' });
      if (plan.blocks.length) throw Error(plan.blocks[0]);
      await ux.api('setup/start', 'POST', {
        choice: plan.choice,
        token: plan.token,
        confirmation: plan.confirmation,
      });
      h.selected = null;
    }
    if (s.page === 'reports' && h === s.health) await open(s, ux);
  } catch (e) {
    h.error = e.message;
  } finally {
    h.pending = '';
    if (s.page === 'reports' && s.health === h) ux.render();
  }
}
