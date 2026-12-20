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
  empty,
} from './ui.js';
const dialog = document.getElementById('dialog');
export function show(title, body) {
  dialog.innerHTML = String(
    html`<div class="dialog-head">
        <h2 id="dialog-title">${title}</h2>
        <button
          type="button"
          class="btn icon"
          aria-label="Close dialog"
          data-action="close"
        >
          ${icon('close')}
        </button>
      </div>
      <div class="dialog-body">
        ${body}
        <p id="dialog-error" role="alert"></p>
      </div>`,
  );
  if (!dialog.open) dialog.showModal();
}
dialog.addEventListener('close', () => {
  if (!dialog.open) dialog.replaceChildren();
});
export function close() {
  if (dialog.open) {
    dialog.close();
    dialog.replaceChildren();
  }
}
export function dataset(d, s) {
  const custom = !s.ws.datasets.find((x) => x.id === d.id)?.builtin;
  show(
    d.name,
    html`<p>${d.description}</p>
      ${kv('Dataset ID', d.id)}${kv('Source', d.source)}${kv('Cases', d.cases.length)}
      <h3 class="trace-block">Case preview</h3>
      ${d.cases.map(
        (c, i) =>
          html`<details>
            <summary>${c.id} · ${c.kind}</summary>
            <p>${c.prompt}</p>
            ${
              c.expected != null
                ? html`<p class="muted">Expected answer · ${c.expected}</p>
                    ${btn('Open prompt in Playground', 'dataset-prompt', 'code', 'flat', d.id + '/' + i)}`
                : ''
            }
          </details>`,
      )}
      <div class="actions">
        ${custom ? btn('Delete', 'delete-dataset', 'trash', 'danger', d.id) : ''}${btn('Export JSON', 'export', 'download', '', d.id)}${btn('Run evaluation', 'new-run', 'runs', 'primary', d.id)}
      </div>`,
  );
}
export function runForm(s, id) {
  const set =
    s.ws.datasets.find((d) => d.id === id) ||
    s.ws.datasets.find((d) => d.id === 'agent-tools') ||
    s.ws.datasets[0];
  show(
    'New evaluation',
    html`<form id="run-form">
      <label class="field"
        >Dataset<select name="dataset" id="run-dataset">
          ${s.ws.datasets.map((d) => html`<option value="${d.id}">${d.name} · ${d.count} cases</option>`)}
        </select></label
      >
      <div class="grid2">
        <label class="field"
          >Case limit<input
            name="limit"
            type="number"
            required
            min="1"
            max="${set.count}"
            value="1" /></label
        ><label class="field"
          >Reasoning effort<select name="effort">
            <option value="off">Off</option>
            <option value="low">Low</option>
            <option value="high">High</option>
            <option value="xhigh">Extra high</option>
          </select></label
        >
      </div>
      <div id="code-opt"></div>
      <p class="muted xs">
        Cases run in dataset order. The result records the dataset checksum,
        model calls and per-case scores.
      </p>
      ${!s.d.online ? html`<div class="note warn">Connect an inference server to start an evaluation. ${btn('Open connection', 'navigate', null, 'flat', 'connection')}</div>` : ''}
      <div class="actions">
        <button
          type="submit"
          class="btn primary"
          ${s.d.online ? '' : html`disabled`}
        >
          ${icon('runs')}Start evaluation
        </button>
      </div>
    </form>`,
  );
  const select = document.getElementById('run-dataset');
  select.value = set.id;
  updateRun(s);
}
export function updateRun(s) {
  const form = document.querySelector('#run-form');
  if (!form) return;
  const set = s.ws.datasets.find((d) => d.id === form.elements.dataset.value);
  form.elements.limit.max = set.count;
  form.elements.limit.value = Math.min(
    set.count,
    Math.max(1, Number(form.elements.limit.value)),
  );
  const code = set.id === 'aider-python';
  document.getElementById('code-opt').innerHTML = String(
    code
      ? html`<div class="note warn">
            This suite executes generated Python inside the macOS code grader.
            ${s.ws.code_available ? '' : 'The macOS grading runtime is unavailable. Reopen the installed EvonWork app to try again.'}
          </div>
          ${s.ws.allow_code ? '' : html`<label class="checkbox-field"><input name="consent" type="checkbox" required /><span>Allow code grading for this run</span></label>`}`
      : '',
  );
  form.querySelector('[type="submit"]').disabled =
    !s.d.online || (code && !s.ws.code_available);
}
function runCase(c) {
  return html`<details>
    <summary>
      ${pill(c.passed ? 'Passed' : 'Failed', c.passed ? 'good' : 'bad')} ${c.id}
      · ${number(c.elapsed_ms / 1000, 2)} s
    </summary>
    <p>${c.detail}</p>
    ${c.answer ? html`<p class="mono xs">${c.answer}</p>` : ''}${(c.turns || []).map((t) => html`<span class="pill ${t.correct ? 'good' : 'bad'}">Turn ${t.turn}</span> `)}${(c.requests || []).map((t) => (t.traced ? btn('Inspect ' + t.id.slice(4, 14), 'trace', 'trace', 'flat', t.id) : html`<div class="xs muted">Request ${t.id || 'ID unavailable'} · tracing off</div>`))}
  </details>`;
}

export function runDetail(r) {
  show(
    r.name,
    html`${kv('Status', html`<span data-run-status>${r.status}</span>`)}${kv('Passed / planned', html`<span data-run-score aria-live="polite">${r.passed} / ${r.total}</span>`)}${kv('Started', date(r.started))}${kv('Reasoning', r.effort)}
      <details>
        <summary>Reproducibility</summary>
        <p class="mono xs">Run ${r.id}<br />SHA-256 ${r.digest}</p>
      </details>
      <div data-run-cases="${r.id}" data-count="${r.cases.length}">
        ${r.status === 'running' && !r.cases.length ? empty('Waiting for the first case', 'Case results appear as they complete.') : ''}${r.cases.map(runCase)}
      </div>
      <div class="actions">
        ${r.status === 'running' ? btn('Cancel evaluation', 'cancel', 'close', 'danger', r.id) : ''}${btn('Refresh result', 'run', 'refresh', '', r.id)}
      </div>`,
  );
}

export function updateOpenRun(runs) {
  const cases = dialog.open && dialog.querySelector('[data-run-cases]');
  if (!cases) return;
  const run = runs.find((item) => item.id === cases.dataset.runCases);
  const count = Number(cases.dataset.count);
  const status = dialog.querySelector('[data-run-status]');
  if (!run || status.textContent !== 'running' || run.cases.length < count)
    return;
  if (run.cases.length === count && run.status === 'running') return;
  cases.querySelector('.empty')?.remove();
  for (const item of run.cases.slice(count)) {
    cases.insertAdjacentHTML('beforeend', String(runCase(item)));
  }
  cases.dataset.count = run.cases.length;
  status.textContent = run.status;
  dialog.querySelector('[data-run-score]').textContent =
    run.passed + ' / ' + run.total;
  if (run.status !== 'running')
    dialog.querySelector('[data-action="cancel"]')?.remove();
}

import {
  detail as phaseTimeline,
  requestInsights,
  measurements,
} from './timeline.js';

function human(key) {
  return key.replaceAll('_', ' ');
}
export function traceDetail(t) {
  const [queue, read, generate] = measurements(t);
  const phases = [
    ['Queue wait', queue[1]],
    ['Prepare', t.prepare_ms],
    ['Native prefill', read[1]],
    ['Native decode', generate[1]],
    ['First SSE event', t.first_event_ms],
    ['Delivery', t.delivery_ms],
    ['Total wall time', t.total_ms],
  ];
  show(
    'Request inspection',
    html`<div class="trace-id">${t.id}</div>
      ${kv('Endpoint', t.route)}${kv('HTTP status', t.status)}${kv('Time', date(t.time))}${kv('Input / output tokens', number(t.input_tokens) + ' / ' + number(t.output_tokens))}${kv('Decode speed', number(t.decode_tps, 2) + ' tok/s')}
      ${requestInsights(t)}
      <h3 class="trace-block">Execution timeline</h3>
      ${phaseTimeline(t)}
      <h3 class="trace-block">Request timing</h3>
      ${phases.filter(([, v]) => Number.isFinite(v)).map(([k, v]) => html`<div class="phaserow"><span>${k}</span>${progress(v, Math.max(1, t.total_ms), k)}<b>${number(v, 1)} ms</b></div>`)}
      <p class="muted xs">
        First event and delivery are elapsed times from request arrival. Native
        phases may overlap.
      </p>
      ${
        Object.keys(t.native || {}).length
          ? html`<details class="trace-block">
              <summary>Native counters</summary>
              ${Object.entries(t.native || {}).map(([k, v]) => kv(human(k), k.endsWith('_bytes') || k === 'prefix_disk_limit' ? bytes(v) : number(v, 4)))}
            </details>`
          : ''
      }`,
  );
}
export function importForm() {
  show(
    'Import a dataset',
    html`<form id="import-form">
      <label class="field"
        >JSON file<input
          type="file"
          id="upload"
          class="filepick"
          accept=".json,application/json" /></label
      ><label class="field"
        >Dataset JSON<textarea
          name="json"
          id="import-json"
          required
          rows="10"
          placeholder="Paste schema version 1 JSON or choose a file"
        ></textarea>
      </label>
      <p class="muted xs">
        Up to 100 exact-text or numeric cases, 512 KiB per import. Choose a
        unique lowercase dataset ID.
      </p>
      <div class="actions">
        <button class="btn primary" type="submit">Import dataset</button>
      </div>
    </form>`,
  );
}
export function caseFields(i) {
  return html`<fieldset class="case-editor">
    <legend>Case ${i}</legend>
    <label class="field"
      >Prompt<textarea
        name="prompt"
        required
        maxlength="8192"
        rows="2"
      ></textarea>
    </label>
    <div class="grid2">
      <label class="field"
        >Scoring<select name="kind">
          <option value="exact">Exact text</option>
          <option value="number">Number</option>
        </select></label
      ><label class="field"
        >Expected answer<input name="expected" required maxlength="512"
      /></label>
    </div>
  </fieldset>`;
}
export function createForm() {
  show(
    'Create a dataset',
    html`<form id="create-form">
      <div class="grid2">
        <label class="field"
          >Name<input
            name="name"
            required
            maxlength="80"
            placeholder="Support handoffs" /></label
        ><label class="field"
          >Dataset ID<input
            name="id"
            required
            pattern="[a-z0-9][a-z0-9-]{0,63}"
            placeholder="support-handoffs"
        /></label>
      </div>
      <label class="field"
        >Description<input name="description" maxlength="512"
      /></label>
      <div id="case-list">${caseFields(1)}</div>
      <div class="actions">
        ${btn('Add case', 'add-case', 'plus')}<button
          class="btn primary"
          type="submit"
        >
          Save dataset
        </button>
      </div>
    </form>`,
  );
}
