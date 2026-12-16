import { html, icon, heading, btn, bytes, date } from './ui.js';
import { connection } from './views.js';

const panes = [
  ['engine', 'cpu', 'Engine'],
  ['memory', 'memory', 'Memory & cache'],
  ['access', 'plug', 'Access'],
  ['recording', 'trace', 'Recording'],
  ['appearance', 'appearance', 'Appearance'],
];
const controls = {
  port: ['API port', 'Loopback listener for the local engine.', 1, 65535],
  context: [
    'Context window',
    'Shared by messages, tool definitions and the reply. Allow 32,768 or more for Standard mode in Work.',
    128,
    1048576,
  ],
  max_tokens: [
    'Maximum output',
    'Maximum tokens in one completion.',
    1,
    1048575,
  ],
  slots: [
    'Conversation slots',
    'Independent resident conversations sharing one worker.',
    1,
    8,
  ],
  total_mib: [
    'Total engine budget',
    'MiB for the API and model worker. Zero reserves 25% of RAM for other apps.',
    0,
    1048576,
  ],
  metal_limit_mib: [
    'Metal buffer budget',
    'MiB for model buffers. Zero follows the device and total budget.',
    0,
    1048576,
  ],
  hot_mib: [
    'Hot prefix cache',
    'MiB of unified memory. Zero selects the adaptive budget, up to 12 GiB.',
    0,
    65536,
  ],
  disk_mib: [
    'Disk prefix cache',
    'MiB on local storage. Zero disables this tier.',
    0,
    65536,
  ],
  idle_seconds: [
    'Unload when idle',
    'Seconds after the last request. Zero keeps weights resident.',
    0,
    86400,
  ],
};
function field(key, p) {
  const [title, hint, min, max] = controls[key];
  return html`<label class="setting-row"
    ><span><b>${title}</b><small>${hint}</small></span
    ><input
      type="number"
      name="${key}"
      min="${min}"
      max="${max}"
      step="1"
      required
      value="${p[key]}"
  /></label>`;
}
function choose(key, label, hint, choices, p) {
  return html`<label class="setting-row"
    ><span><b>${label}</b><small>${hint}</small></span
    ><select name="${key}">
      ${choices.map((v) => html`<option value="${v}" ${v === p[key] ? html`selected` : ''}>${v}</option>`)}
    </select></label
  >`;
}
export function settings(s) {
  const pref = s.settings;
  if (!pref) return html`<p>Loading settings…</p>`;
  const p = s.draft || pref.profile,
    pane = s.pane,
    local = s.ws.url === pref.local_endpoint,
    guard = s.d.memory_guard || {};
  const nav = html`<nav class="settings-panes" aria-label="Settings sections">
    ${panes.map(([id, g, label]) => html`<button type="button" data-action="settings-pane" data-id="${id}" aria-pressed="${id === pane}">${icon(g)}${label}</button>`)}
  </nav>`;
  const form =
    pane === 'engine'
      ? html`<div class="actions">
            <h2>Local inference</h2>
            ${btn('Model setup', 'navigate', 'layers', '', 'setup')}
          </div>
          ${local && s.d.context ? html`<p class="settings-hint">Running context · ${s.d.context.toLocaleString('en-US')} tokens</p>` : ''}
          <div class="settings-group">
            ${['port', 'context', 'max_tokens', 'slots'].map((k) => field(k, p))}${choose('effort', 'Reasoning effort', 'Default for requests without an explicit effort.', ['off', 'low', 'high', 'xhigh'], p)}
          </div>
          ${
            local && pref.background?.available
              ? html`<div class="settings-group">
                  <label class="setting-row" for="background-service">
                    <span
                      ><b>Run Server in the background</b
                      ><small
                        >Applies at the next start. Keep the API running after
                        quitting EvonWork, start at login and recover after a
                        crash. Turning this off stops a managed server.</small
                      ></span
                    >
                    <input
                      type="checkbox"
                      role="switch"
                      class="switch"
                      id="background-service"
                      ${pref.background.enabled ? 'checked' : ''}
                    />
                  </label>
                </div>`
              : ''
          }`
      : html`<h2>Memory policy</h2>
          <div class="settings-group">
            ${['total_mib', 'metal_limit_mib', 'hot_mib', 'disk_mib'].map((k) => field(k, p))}${choose('prefix_first_tokens', 'First prefix checkpoint', 'Later checkpoints use the 2,048-token grid.', [256, 512, 1024, 2048], p)}${field('idle_seconds', p)}
          </div>
          <p class="settings-hint">
            ${guard.limit_bytes ? 'Current engine budget: ' + bytes(guard.limit_bytes) + '. ' : ''}The
            engine checks model buffer allocations and monitors the API and
            worker footprint every 250 ms.
          </p>`;
  let body;
  if (pane === 'appearance')
    body = html`<h2>Workspace appearance</h2>
      <div class="settings-group">
        <label class="setting-row" for="workspace-material">
          <span
            ><b>Control surfaces</b
            ><small
              >Use translucent navigation and toolbars, or choose a solid
              surface. Your system’s accessibility settings take
              priority.</small
            ></span
          >
          <select id="workspace-material">
            <option
              value="system"
              ${pref.material !== 'solid' ? 'selected' : ''}
            >
              Follow system
            </option>
            <option
              value="solid"
              ${pref.material === 'solid' ? 'selected' : ''}
            >
              Solid
            </option>
          </select>
        </label>
        <label class="setting-row"
          ><span
            ><b>Color appearance</b
            ><small>Choose the Refract palette for EvonWork.</small></span
          ><select id="workspace-tone">
            ${[
              ['dark', 'Dark'],
              ['light', 'Light'],
              ['system', 'Follow system'],
            ].map(
              ([v, t]) =>
                html`<option value="${v}" ${v === pref.tone ? 'selected' : ''}>
                  ${t}
                </option>`,
            )}
          </select></label
        >
      </div>`;
  else if (pane === 'access')
    body = html`<h2>Connection & credentials</h2>
      ${connection(s, true)}
      <div class="settings-group">
        <div class="setting-row">
          <span
            ><b>Owner API key</b
            ><small
              >Copy your local credential for SDKs and agent tools.</small
            ></span
          ><button
            class="btn"
            data-action="copy-key"
            ${local ? '' : html`disabled`}
          >
            Copy key
          </button>
        </div>
        <form class="setting-row credential-row" id="key-form">
          <label
            ><b>Change owner key</b
            ><small>Existing API clients will need the new key.</small
            ><input
              aria-label="New local API key"
              type="password"
              name="key"
              minlength="16"
              maxlength="256"
              autocomplete="new-password"
              required
              ${!local || pref.key_managed ? html`disabled` : ''} /></label
          ><button
            class="btn"
            ${!local || pref.key_managed ? html`disabled` : ''}
          >
            Change key
          </button>
        </form>
      </div>
      ${pref.key_managed ? html`<p class="settings-hint">An environment variable manages the owner key.</p>` : ''}
      <h2>Application keys</h2>
      <p class="settings-hint">
        Give each agent or SDK its own inference-only key. Its secret is shown
        once.
      </p>
      <div class="settings-group">
        <form class="setting-row credential-row" id="issue-key-form">
          <label
            ><b>Key name</b
            ><input
              name="name"
              aria-label="Application key name"
              placeholder="e.g. Pi on this Mac"
              maxlength="64"
              required
              ${local ? '' : html`disabled`} /></label
          ><button class="btn primary" ${local ? '' : html`disabled`}>
            Generate key
          </button>
        </form>
        ${(pref.keys || []).map(
          (k) =>
            html`<div class="setting-row">
              <span
                ><b>${k.name}</b
                ><small
                  >Created ${date(k.created)} ·
                  ${k.last_used ? 'Last used ' + date(k.last_used) : 'Never used'}</small
                ></span
              >${btn('Revoke', 'revoke-key', null, 'danger', k.id)}
            </div>`,
        )}
      </div>`;
  else if (pane === 'recording')
    body = html`<h2>Request recording</h2>
      <div class="settings-group">
        <label class="setting-row"
          ><span
            ><b>Record API calls</b
            ><small
              >Save redacted phase timings and token counts on the connected
              engine.</small
            ></span
          ><input
            type="checkbox"
            role="switch"
            id="trace-switch"
            aria-label="Record API calls"
            class="switch"
            ${s.d.tracing ? html`checked` : ''}
            ${!s.d.online || s.d.external ? html`disabled` : ''}
        /></label>
      </div>
      ${btn('Open request traces', 'navigate', 'trace', '', 'traces')}`;
  else
    body = html`<form id="profile-form">
        ${form}
        <div class="profile-actions">
          <span id="save-state" aria-live="polite"
            >${s.restarting ? 'Restarting the local engine…' : s.dirty ? 'Unsaved changes' : 'Saved settings apply at the next engine start.'}</span
          >
          <div class="actions">
            <button
              class="btn"
              type="submit"
              value="save"
              ${s.restarting ? 'disabled' : ''}
            >
              Save settings
            </button>
            ${local && s.d.online && s.d.restart_supported ? html`<button class="btn primary" id="restart-engine" type="submit" value="restart" ${s.restarting ? 'disabled' : ''}>${s.dirty ? 'Save and restart' : 'Restart engine'}</button>` : local && !s.d.online ? btn('Start engine', 'start-local', 'start') : ''}
          </div>
        </div>
        ${local && s.d.online && !s.d.restart_supported ? html`<p class="settings-hint">This running server needs an engine update for in-app restart.</p>` : ''}
      </form>
      ${
        pane === 'memory' && local
          ? html`<div class="settings-group">
              <div class="setting-row">
                <span
                  ><b>Release model memory</b
                  ><small
                    >Unload an idle worker now. The next request reloads
                    it.</small
                  ></span
                >${btn('Unload model', 'unload', null)}
              </div>
            </div>`
          : ''
      }`;
  const identity = s.ws.build
    ? `EvonWork ${s.ws.version} · Build ${s.ws.build}`
    : `EvonWork ${s.ws.version} · Web`;
  return html`${heading('Settings', identity)}
    <div class="settings-layout">
      ${nav}
      <section class="preferences">${body}</section>
    </div>`;
}
