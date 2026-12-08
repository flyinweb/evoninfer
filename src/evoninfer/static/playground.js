import { html, icon, btn, number } from './ui.js';
import { detail } from './timeline.js';
import { formattedAnswer } from './playground-format.js';
import { show } from './dialogs.js';
import {
  newSession,
  examples,
  makeBody,
  curlCommand,
  fixtureFor,
  receive,
} from './playground-protocol.js';

export { newSession };
const modelFor = (s) => s.play.model || s.d.model || 'qwen4-35b-a3b';
const current = (p) => p.runs.find((r) => r.seq === p.selected);
const pretty = (obj) => JSON.stringify(obj, null, 2);
function options(items, value) {
  return items.map(
    ([id, label]) =>
      html`<option value="${id}" ${id === value ? 'selected' : ''}>
        ${label}
      </option>`,
  );
}
function button(id, label, glyph, on) {
  return html`<button type="button" data-pg="${id}" aria-pressed="${on}">
    ${glyph ? icon(glyph) : ''}${label}
  </button>`;
}
function selectField(label, key, items, value) {
  return html`<label class="field"
    >${label}<select data-pg-field="${key}">
      ${options(items, value)}
    </select></label
  >`;
}
function flag(label, key, value) {
  return html`<label class="pg-check"
    ><input
      type="checkbox"
      data-pg-field="${key}"
      ${value ? 'checked' : ''}
    />${label}</label
  >`;
}
function composer(s) {
  const p = s.play;
  const endpointControl = selectField(
    'API endpoint',
    'endpoint',
    [
      ['chat/completions', 'Chat Completions'],
      ['responses', 'Responses'],
    ],
    p.endpoint,
  );
  return html`<form id="pg-form" class="card pg-compose">
    <fieldset ${p.busy ? 'disabled' : ''}>
      <div class="pg-toolbar">
        <div class="segmented" aria-label="Input mode">
          ${button('compose', 'Message', 'agent', p.mode === 'compose')}${button('json', 'API debug', 'code', p.mode === 'json')}
        </div>
        <span class="pg-model" title="${modelFor(s)}"
          ><i class="legend-dot bar-decode"></i>${modelFor(s)}</span
        >
      </div>
      ${
        p.mode === 'compose'
          ? html`<label class="pg-label" for="pg-prompt"
                >${p.history.length ? 'Follow-up message' : 'Your message'}</label
              >
              <textarea
                id="pg-prompt"
                data-pg-field="prompt"
                rows="5"
                maxlength="524288"
                placeholder="Ask a question, write code, or try an example…"
              >
${p.prompt}</textarea>
              <div class="pg-presets">
                <span>Try</span
                >${Object.entries(examples).map(([id, e]) => html`<button type="button" class="pg-chip" data-pg="example" data-example="${id}">${icon(e.icon)}${e.label}</button>`)}
              </div>
              ${p.agent ? html`<div class="pg-tool">${icon('braces')} read_ci_run <span>Local fixture</span><button type="button" data-pg="remove-tool" aria-label="Remove fixture tool">${icon('close')}</button></div>` : ''}`
          : html`<div class="pg-debug-endpoint">${endpointControl}</div>
              <label class="pg-label" for="pg-json">Request JSON</label>
              <textarea
                id="pg-json"
                data-pg-field="raw"
                rows="10"
                spellcheck="false"
                autocapitalize="off"
                autocomplete="off"
              >
${p.raw}</textarea>`
      }
      <details class="pg-options" id="pg-options" ${p.options ? 'open' : ''}>
        <summary>Request options</summary>
        <div class="pg-settings">
          ${p.mode === 'compose' ? endpointControl : ''}
          ${
            p.mode === 'compose'
              ? html`<label class="field"
                    >Output token limit<input
                      data-pg-field="limit"
                      type="number"
                      min="1"
                      max="${s.d.external ? 1048576 : s.d.engine_profile?.max_tokens || 4096}"
                      required
                      value="${p.limit}"
                  /></label>
                  ${selectField(
                    'Reasoning effort',
                    'effort',
                    [
                      ['off', 'Off'],
                      ['low', 'Low'],
                      ['high', 'High'],
                      ['xhigh', 'Extra high'],
                    ],
                    p.effort,
                  )}
                  ${selectField(
                    'Output format',
                    'format',
                    [
                      ['text', 'Text'],
                      ['json_object', 'JSON object'],
                    ],
                    p.format,
                  )}
                  <label class="field pg-span"
                    >Model ID<input
                      data-pg-field="model"
                      value="${modelFor(s)}"
                      required
                  /></label>
                  <label class="field pg-span"
                    >System instructions<textarea
                      data-pg-field="system"
                      rows="2"
                      placeholder="Optional instructions for the model"
                    >
${p.system}</textarea>
                  </label>`
              : ''
          }
          <div class="pg-flags pg-span">
            ${p.mode === 'compose' ? flag('Stream response', 'stream', p.stream) : ''}${flag('Record this trace', 'trace', p.trace)}
          </div>
        </div>
      </details>
    </fieldset>
    <div class="pg-sendbar">
      <span class="pg-shortcut">⌘ / Ctrl + Enter</span>
      ${p.busy ? html`<button type="button" class="btn" data-pg="stop">${icon('close')}Stop receiving</button>` : html`<button class="btn primary pg-send" type="submit">${icon('arrow')}Send request</button>`}
    </div>
  </form>`;
}
function output(p) {
  const r = p.runs[0];
  const pendingTool = fixtureFor({ calls: p.history.at(-1)?.tool_calls || [] });
  if (!r)
    return html`<div class="pg-empty">
      ${icon('runs')}
      <div>
        <b>Generation output</b>
        <p>Send a message to see the model’s reply here.</p>
      </div>
    </div>`;
  return html`<div class="pg-resultbody">
    <div class="pg-responsehead">
      <h2>Generation output</h2>
      <span class="pg-state">${r.state}</span>
    </div>
    ${
      r.prompt
        ? html`<details class="pg-sent">
            <summary>Sent message</summary>
            <p>${r.prompt}</p>
          </details>`
        : ''
    }
    ${
      r.reasoning
        ? html`<details>
            <summary>Reasoning</summary>
            <pre>${r.reasoning}</pre>
          </details>`
        : ''
    }
    ${r.text ? html`<div class="pg-answer">${formattedAnswer(r.text)}</div>` : ''}
    ${r.calls.filter(Boolean).map(
      (c) =>
        html`<div class="pg-call">
          <strong>${icon('braces')}${c.function.name}</strong>
          <pre>${c.function.arguments}</pre>
        </div>`,
    )}
    ${p.mode === 'compose' && pendingTool && !p.busy ? html`<button type="button" class="btn" data-pg="observe">${icon('arrow')}Return fixture result</button>` : ''}
    ${r.error ? html`<p class="pg-error" role="alert">${r.error}</p>` : ''}
    <div class="pg-metrics">
      ${r.finish ? html`<span>Finish <b>${r.finish}</b></span>` : ''}${
        r.usage
          ? html`<span
                >Input
                <b
                  >${number(r.usage.prompt_tokens ?? r.usage.input_tokens)}</b
                ></span
              ><span
                >Output
                <b
                  >${number(r.usage.completion_tokens ?? r.usage.output_tokens)}</b
                ></span
              >`
          : ''
      }${r.elapsed != null ? html`<span>Wall time <b>${number(r.elapsed / 1000, 2)} s</b></span>` : ''}
    </div>
  </div>`;
}
function inspected(s) {
  const p = s.play,
    r = current(p);
  if (r)
    return {
      r,
      endpoint: r.endpoint,
      url: r.url,
      body: r.body,
      trace: r.trace,
    };
  return {
    endpoint: p.endpoint,
    url: s.ws.url,
    body: makeBody(p, modelFor(s), false, s.d.external),
    trace: p.trace,
  };
}
function traceView(r) {
  if (!r)
    return html`<p class="pg-help">
      Send a request with “Record this trace” enabled to inspect its execution.
    </p>`;
  if (r.traceData)
    return html`<div class="pg-trace">
      <h3>Execution timeline</h3>
      ${detail(r.traceData)}
      <div class="pg-metrics">
        ${r.traceData.decode_tps != null ? html`<span>Decode <b>${number(r.traceData.decode_tps, 1)} tok/s</b></span>` : ''}${r.traceData.native?.static_prefix_reused != null ? html`<span>Restored <b>${number(r.traceData.native.static_prefix_reused)} tokens</b></span>` : ''}
      </div>
      ${btn('Full request trace', 'trace', 'trace', 'flat', r.id)}
    </div>`;
  return html`<p class="pg-help">
    ${r.traceNote || (r.done ? 'This endpoint supplied no recording for this request.' : 'Timing appears when the inference server finishes the request.')}
  </p>`;
}
function wireView(text, label) {
  const limit = 24576;
  return html`<pre class="pg-wire" tabindex="0" aria-label="${label}">
${text.slice(0, limit)}</pre>
    ${text.length > limit ? html`<p class="pg-help">Showing the first 24,576 characters. The copy action includes the complete payload.</p>` : ''}`;
}
function inspector(s) {
  const p = s.play,
    r = current(p);
  let request;
  try {
    request = inspected(s);
  } catch {}
  const wire = r?.wire || '';
  return html`<div class="pg-inspecttop">
      <h2>API inspector</h2>
      <select id="pg-scope" aria-label="Inspected request">
        <option value="0">Current draft</option>
        ${p.runs.map((r) => html`<option value="${r.seq}" ${r.seq === p.selected ? 'selected' : ''}>Request ${r.seq} · ${r.state}</option>`)}
      </select>
    </div>
    <div class="pg-route">
      <b>POST</b><code>/v1/${r?.endpoint || p.endpoint}</code>
    </div>
    <div class="pg-tabs" aria-label="Inspector views">
      ${[
        ['request', 'Request'],
        ['response', 'Response'],
        ['trace', 'Trace'],
      ].map(([t, label]) => button('tab-' + t, label, null, t === p.inspector))}
    </div>
    ${
      p.inspector === 'request'
        ? html`<div class="pg-codebar">
              <span>JSON body</span
              ><button type="button" class="btn flat" data-pg="curl">
                Copy cURL
              </button>
            </div>
            ${request ? wireView(pretty(request.body), 'Request body') : html`<p class="pg-help">Enter valid request JSON to preview or copy it.</p>`}`
        : ''
    }
    ${
      p.inspector === 'response'
        ? html`<div class="pg-codebar">
              <span
                >${r?.status ? 'HTTP ' + r.status : 'Response body'}
                ${r?.contentType || ''}</span
              >
              <div class="actions">
                ${r?.formatted ? html`<button type="button" class="btn flat" data-pg="wire-mode">${r.rawView ? 'Show formatted' : 'Show raw'}</button>` : ''}${wire ? html`<button type="button" class="btn flat" data-pg="copy-wire">Copy body</button>` : ''}
              </div>
            </div>
            ${wire ? wireView((r.rawView ? null : r.formatted) || wire, 'Response body') : html`<p class="pg-help">${r?.error || 'Response JSON or the incoming event stream appears here.'}</p>`}`
        : ''
    }
    ${p.inspector === 'trace' ? traceView(r) : ''}
    ${r?.id ? html`<div class="pg-requestid">Request ID <code>${r.id}</code></div>` : ''}`;
}
export function page(s) {
  const p = s.play;
  return html`<div class="pg-heading">
      <div>
        <h1>Playground</h1>
        <p class="sub">Generate a response and inspect the API call.</p>
      </div>
      <button
        class="btn"
        type="button"
        data-pg="new"
        ${p.busy ? 'disabled' : ''}
      >
        ${icon('plus')}New session
      </button>
    </div>
    ${!s.d.online ? html`<div class="note warn">The inference server is offline. ${btn('Open connection', 'navigate', 'plug', 'flat', 'connection')}</div>` : ''}
    <div class="pg-layout">
      <div class="pg-column">
        ${composer(s)}
        <section
          class="card pg-output"
          id="pg-output"
          aria-label="Generation result"
        >
          ${output(p)}
        </section>
      </div>
      <section
        class="card pg-inspector"
        id="pg-inspector"
        aria-label="API inspector"
      >
        ${inspector(s)}
      </section>
    </div>
    <div id="pg-live" class="pg-sr" role="status" aria-live="polite"></div>`;
}
function partial(s, includeOutput = true) {
  const box = document.getElementById('pg-inspector');
  if (!box) return;
  const focus = document.activeElement,
    pg = box.contains(focus) ? focus.dataset.pg : null,
    scroll = box.querySelector('.pg-wire')?.scrollTop || 0;
  box.innerHTML = String(inspector(s));
  if (pg)
    box.querySelector('[data-pg="' + pg + '"]')?.focus({ preventScroll: true });
  const wire = box.querySelector('.pg-wire');
  if (wire) wire.scrollTop = scroll;
  if (includeOutput)
    document.getElementById('pg-output').innerHTML = String(output(s.play));
}
async function retrieve(s, r, api) {
  if (!r.recorded || !/^req_[a-f0-9]{32}$/.test(r.id || '')) {
    r.traceNote = r.trace
      ? 'The endpoint did not report a recorded evoninfer trace.'
      : 'Recording was off for this call.';
    return;
  }
  for (let attempt = 0; attempt < 5; attempt++) {
    if (r.url !== s.ws.url) {
      r.traceNote =
        'Switch back to the original server to inspect this request.';
      return;
    }
    try {
      r.traceData = await api('traces/' + r.id);
      return;
    } catch {}
    await new Promise((resolve) => setTimeout(resolve, 100 * (attempt + 1)));
  }
  r.traceNote =
    'The server could not provide this trace. Check access in Request traces.';
}
async function send(s, { render, api }, observation) {
  const p = s.play;
  if (p.busy) return;
  if (!s.d.online) throw Error('Connect an inference server before sending.');
  if (!observation && p.mode === 'compose' && !p.prompt.trim())
    throw Error('Enter a message first.');
  const last = p.runs[0];
  if (
    !observation &&
    p.mode === 'compose' &&
    p.history.at(-1)?.tool_calls?.length
  )
    throw Error(
      'Return the tool result in API debug or start a new session before sending a follow-up.',
    );
  const composed = p.mode === 'compose';
  if (observation && !composed) return;
  const tool = observation
    ? fixtureFor({ calls: p.history.at(-1)?.tool_calls || [] })
    : null;
  if (observation && !tool) return;
  const userTurn = tool || { role: 'user', content: p.prompt };
  const body = observation
    ? makeBody(
        { ...p, history: [...p.history, tool] },
        modelFor(s),
        true,
        s.d.external,
      )
    : makeBody(p, modelFor(s), false, s.d.external);
  const r = {
    seq: (last?.seq || 0) + 1,
    endpoint: p.endpoint,
    url: s.ws.url,
    body,
    trace: p.trace,
    prompt: composed
      ? tool
        ? 'Local tool result · ' + tool.content
        : p.prompt
      : '',
    state: 'Sending',
    text: '',
    wire: '',
    reasoning: '',
    calls: [],
    recorded: false,
  };
  const controller = new AbortController();
  p.controller = controller;
  p.busy = true;
  p.selected = r.seq;
  p.runs.unshift(r);
  p.runs.splice(12);
  render();
  let queued = false;
  const update = () => {
    if (!queued) {
      queued = true;
      requestAnimationFrame(() => {
        queued = false;
        if (!r.done && s.page === 'playground') partial(s);
      });
    }
  };
  const start = performance.now();
  try {
    const response = await fetch('/api/playground/' + r.endpoint, {
      method: 'POST',
      credentials: 'same-origin',
      cache: 'no-store',
      signal: controller.signal,
      headers: {
        'Content-Type': 'application/json',
        'X-Nano-UI': '1',
        'X-Evoninfer-Trace': r.trace ? 'on' : 'off',
        'X-Evoninfer-Endpoint': r.url,
      },
      body: JSON.stringify(body),
    });
    r.state = 'Receiving';
    await receive(r, response, update);
    r.state =
      r.finish === 'length' || r.finish === 'max_output_tokens'
        ? 'Length limit'
        : 'Complete';
    if (composed) {
      if (!observation) p.prompt = '';
      p.history.push(userTurn, {
        role: 'assistant',
        content: r.text,
        ...(r.calls.length ? { tool_calls: r.calls } : {}),
      });
    }
  } catch (error) {
    r.state = controller.signal.aborted ? 'Stopped' : 'Failed';
    r.error = controller.signal.aborted
      ? 'Stopped receiving. The server may still be finishing the request.'
      : error.message;
  } finally {
    r.elapsed = performance.now() - start;
    r.done = true;
    p.busy = false;
    p.controller = null;
    if (s.page === 'playground') {
      render();
      document.getElementById('pg-live').textContent =
        'Request ' + r.seq + ' ' + r.state.toLowerCase() + '.';
    }
    await retrieve(s, r, api);
    if (s.page === 'playground') partial(s);
  }
}
export function bind(s, callbacks) {
  const { render, notice } = callbacks;
  document.addEventListener('submit', (e) => {
    if (e.target.id === 'pg-form') {
      e.preventDefault();
      send(s, callbacks, false).catch((e) => notice(e.message));
    }
  });
  document.addEventListener('input', (e) => {
    const el = e.target,
      key = el.dataset.pgField;
    if (!key) return;
    s.play[key] =
      el.type === 'checkbox'
        ? el.checked
        : el.type === 'number'
          ? el.valueAsNumber
          : el.value;
    partial(s, false);
  });
  document.addEventListener(
    'toggle',
    (e) => {
      if (e.target.id === 'pg-options') s.play.options = e.target.open;
    },
    true,
  );
  document.addEventListener('change', (e) => {
    if (e.target.id === 'pg-scope') {
      s.play.selected = Number(e.target.value);
      partial(s, false);
      document.getElementById('pg-scope').focus();
    }
  });
  document.addEventListener('keydown', (e) => {
    if (
      (e.metaKey || e.ctrlKey) &&
      e.key === 'Enter' &&
      s.page === 'playground' &&
      !document.querySelector('dialog[open]')
    ) {
      e.preventDefault();
      document.getElementById('pg-form')?.requestSubmit();
    }
  });
  document.addEventListener('click', (e) => {
    const el = e.target.closest('[data-pg]');
    if (!el) return;
    const p = s.play,
      action = el.dataset.pg;
    async function handle() {
      if (action.startsWith('tab-')) {
        p.inspector = action.slice(4);
        partial(s, false);
        return;
      }
      if (action === 'wire-mode') {
        const r = current(p);
        if (r) r.rawView = !r.rawView;
        partial(s, false);
        return;
      }
      if (action === 'stop') {
        p.controller?.abort();
        return;
      }
      if (action === 'curl' || action === 'copy-wire') {
        const a = inspected(s),
          text =
            action === 'curl'
              ? curlCommand(a.url, a.endpoint, a.body, a.trace)
              : a.r?.wire;
        if (!text) throw Error('There is no response to copy.');
        try {
          await navigator.clipboard.writeText(text);
        } catch {
          show(
            action === 'curl' ? 'Copy cURL command' : 'Copy response body',
            html`<label class="field"
              >Use your system Copy command<textarea
                id="pg-copy"
                rows="9"
                readonly
              >
${text}</textarea>
            </label>`,
          );
          document.getElementById('pg-copy').select();
          return;
        }
        notice(
          action === 'curl'
            ? 'cURL copied. Set EVONINFER_API_KEY in your shell.'
            : 'Response copied.',
        );
        return;
      }
      if (p.busy) return;
      if (action === 'observe') {
        await send(s, callbacks, true);
        return;
      }
      if (action === 'new') {
        s.play = newSession();
        render();
        document.getElementById('pg-prompt').focus();
        return;
      }
      if (action === 'example') {
        const example = examples[el.dataset.example];
        if (!example) return;
        if (el.dataset.example === 'math') {
          const set = await callbacks.api('datasets/gsm8k');
          if (s.play !== p || p.busy || s.page !== 'playground') return;
          const index = (p.mathIndex || 0) % set.cases.length;
          p.mathIndex = index + 1;
          p.prompt = set.cases[index].prompt;
          notice('Loaded GSM8K case ' + set.cases[index].id + '.');
        } else p.prompt = example.prompt;
        p.agent = el.dataset.example === 'agent';
        p.selected = 0;
      }
      if (action === 'remove-tool') p.agent = false;
      if (action === 'json' && p.mode !== 'json') {
        p.raw = pretty(makeBody(p, modelFor(s), false, s.d.external));
        p.mode = 'json';
        p.selected = 0;
      }
      if (action === 'compose') {
        p.mode = 'compose';
        p.selected = 0;
      }
      render();
      document
        .getElementById(p.mode === 'compose' ? 'pg-prompt' : 'pg-json')
        ?.focus({ preventScroll: true });
    }
    handle().catch((e) => notice(e.message));
  });
}
