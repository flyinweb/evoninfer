import { html, icon, btn } from './ui.js';
import { handle } from './lens.js';

const surface = document.getElementById('bot-surface');
let current = '',
  opening = false,
  watch,
  error = '',
  autoAttempt = false;
let activityKey = '';
const outcomes = {
  complete: 'Completed',
  length_limit: 'Output limit reached',
  empty_reply: 'No visible answer',
  interrupted: 'Connection interrupted',
  model_error: 'Model error',
  http_error: 'Request failed',
};
function activityLabel(call) {
  const status = outcomes[call.outcome] || call.route.split('/').pop();
  return call.purpose === 'compaction' ? `History summary · ${status}` : status;
}
function activity(s) {
  const info = s.bot || {};
  return html`<h2>Model activity</h2>
    <label class="bot-record"
      ><input
        type="checkbox"
        id="bot-recording"
        ${info.recording ? 'checked' : ''}
      />Record timings for this workspace</label
    >
    <p class="bot-model">
      ${icon('cpu')}${info.model || 'Waiting for the engine'}
    </p>
    ${
      info.calls?.length
        ? html`<ol class="bot-calls">
            ${info.calls.slice(0, 40).map((c) => html`<li><b>${activityLabel(c)}</b><span>HTTP ${c.status} · ${(c.elapsed_ms / 1000).toFixed(2)} s</span>${c.request_id ? html`<code>${c.request_id}</code>` : ''}</li>`)}
          </ol>`
        : html`<p class="sub">
            ${info.recording ? 'Completed model calls appear here as you work.' : 'Timing recording is off.'}
          </p>`
    }
    ${btn('Open request traces', 'navigate', 'trace', '', 'traces')}
    ${btn('Chat storage', 'chat-storage', 'settings', 'flat')}`;
}
function welcome(s) {
  const state = s.bot || {};
  const local = s.ws.url === s.settings?.local_endpoint;
  const reconnect = state.conflict || state.update_required;
  const starting =
    opening ||
    state.starting ||
    s.starting ||
    s.localSummary?.startup?.state === 'starting';
  const issue = error || state.error;
  const connected = s.d.online && state.available;
  const known =
    s.localSummary?.policy?.installed || s.localSummary?.has_saved_profile;
  const preparing =
    starting || (connected && !reconnect && !issue && !autoAttempt);
  return html`<section class="work-entry" aria-live="polite">
    <div>
      <img src="/brand.png" width="62" height="62" alt="" />
      <h1>
        ${preparing ? 'Getting ready…' : !state.available ? 'Install EvonBot' : reconnect ? 'Reconnect to your model' : issue ? 'Work needs attention' : local ? 'Your AI, on this Mac' : 'Connect to your server'}
      </h1>
      <p>
        ${preparing ? 'Opening your conversations.' : issue || (!state.available ? 'Open the Mac app or install the optional agent runtime.' : reconnect ? 'Keep your saved conversations and use the current server settings.' : !local ? 'Check your selected server or choose this Mac in Connection.' : known ? 'Start your saved model to continue chatting.' : 'Chat, write and explore code. Choose what you want to do and we’ll match a model to this Mac. No project folder needed.')}
      </p>
      ${!state.available ? html`<pre>uv run --extra bot evoninfer console</pre>` : ''}
      <div class="actions">
        ${
          preparing
            ? html`<span class="work-pulse" role="status">Starting Work</span>`
            : connected
              ? btn(
                  reconnect ? 'Reconnect' : 'Try again',
                  reconnect ? 'bot-reconnect' : 'bot-open',
                  null,
                  'primary',
                )
              : !local
                ? btn(
                    'Connection settings',
                    'navigate',
                    'plug',
                    'primary',
                    'connection',
                  )
                : html`${known ? btn('Start model', 'start-local', 'play', 'primary') : ''}${btn(known ? 'Choose a profile' : 'Set up on this Mac', 'navigate', 'layers', known ? 'flat' : 'primary', 'profiles')}`
        }
      </div>
      ${issue ? btn('Chat storage', 'chat-storage', 'settings', 'flat') : ''}
      <small
        >${local ? 'Local inference · Chats stay on this Mac by default' : 'Your selected server processes messages.'}</small
      >
    </div>
  </section>`;
}
function macRow(id, title, purpose) {
  return html`<div class="permission-row" data-permission=${id}>
    <div>
      <strong>${title}</strong>
      <span role="status">Checking…</span>
      <p class="sub">${purpose}</p>
    </div>
    <button
      type="button"
      class="btn"
      data-action="work-request"
      data-id="${id}"
      aria-label="Request ${title}"
      disabled
    >
      Request
    </button>
    <button
      type="button"
      class="btn flat"
      data-action="work-settings"
      data-id="${id}"
      aria-label="Open ${title} settings"
      hidden
    >
      Open Settings
    </button>
  </div>`;
}
export function permissions(data, plugins = {}, site = '') {
  return html`<section class="work-access">
      <h3>Websites</h3>
      ${plugins.browser_plugin ? '' : html`<p class="notice">Private browsing requires the bundled Apple silicon client on macOS 15.8.3 or later. You can prepare website permissions here.</p>`}
      <div class="website-modes" role="group" aria-label="Website access">
        ${[
          ['all', 'All websites'],
          ['ask', 'Ask first'],
        ].map(
          ([mode, label]) =>
            html`<button
              type="button"
              class="btn"
              data-action="work-site-mode"
              data-id="${mode}"
              aria-pressed="${data.mode === mode}"
            >
              ${label}
            </button>`,
        )}
      </div>
      ${
        data.mode === 'all'
          ? html`<p>
              Work can visit any HTTP or HTTPS site, follow links and fill forms
              without asking about each site. Websites receive these requests.
            </p>`
          : html`<p>
                Work asks before visiting a new site in each task. Add an
                address to allow future visits, including clicks and form entry.
                Each subdomain needs its own entry.
              </p>
              <div class="website-entry">
                <label class="field"
                  >Website<input
                    id="work-site"
                    type="text"
                    value="${site}"
                    autocomplete="off"
                    placeholder="https://example.com"
                /></label>
                ${btn('Add website', 'work-site-add', 'plus')}
              </div>
              ${
                data.sites.length
                  ? html`<ul class="allowed-sites">
                      ${data.sites.map((site) => html`<li><code>${site}</code> ${btn('Remove', 'work-site-remove', null, 'flat', site)}</li>`)}
                    </ul>`
                  : html`<p class="sub">
                      Every website currently requires approval.
                    </p>`
              } `
      }
    </section>
    ${
      plugins.computer_plugin
        ? html`<section id="mac-permissions" class="work-access">
            <div class="access-title">
              <h3>Mac apps and signed-in tabs</h3>
              ${btn('Refresh', 'work-refresh', null, 'flat')}
            </div>
            <p>
              The private browser has its own session. To use a signed-in tab,
              ask “Read the current tab in Safari.” You'll be asked to approve
              the app.
            </p>
            <div class="permission-rows">
              ${macRow('accessibility', 'Accessibility', 'Read and control approved apps.')}
              ${macRow('screen', 'Screen Recording', 'Allow screenshots of approved windows.')}
            </div>
            <p class="sub" data-permission-note role="status">
              Select Request to let macOS ask for access for EvonWork Computer
              Use.
            </p>
          </section>`
        : html`<p class="sub">
            Mac app control requires the bundled Computer use helper on Apple
            silicon and macOS 14 or later.
          </p>`
    }`;
}

export async function updateMacPermissions(api, action = 'status', pane) {
  const panel = document.getElementById('mac-permissions');
  if (!panel || panel.getAttribute('aria-busy') === 'true') return;
  panel.setAttribute('aria-busy', 'true');
  const note = panel.querySelector('[data-permission-note]');
  const rows = panel.querySelectorAll('[data-permission]');
  panel
    .querySelectorAll('button')
    .forEach((button) => (button.disabled = true));
  try {
    if (action === 'request') note.textContent = 'Waiting for macOS…';
    const state = await api('bot/mac-permission', 'POST', { action, pane });
    if (action === 'settings') {
      note.textContent =
        'Enable EvonWork Computer Use in System Settings, then return to Work.';
      return;
    }
    for (const row of rows) {
      const id = row.dataset.permission;
      const granted = state[id] === true;
      if (id === pane) row.dataset.requested = 'true';
      row.dataset.granted = String(granted);
      row.querySelector('[role="status"]').textContent = granted
        ? 'Allowed'
        : 'Not allowed';
      row.querySelector('[data-action="work-request"]').hidden =
        granted || !!row.dataset.requested;
      row.querySelector('[data-action="work-settings"]').hidden =
        !granted && !row.dataset.requested;
    }
    note.textContent =
      state.accessibility && state.screen
        ? 'Both permissions are enabled. You can revoke them in System Settings.'
        : panel.querySelector('[data-requested][data-granted="false"]')
          ? 'If macOS did not show a prompt, open Settings and enable EvonWork Computer Use. Restart it if macOS asks.'
          : 'Select Request to let macOS ask for access for EvonWork Computer Use.';
  } catch (error) {
    for (const row of rows) {
      delete row.dataset.granted;
      row.querySelector('[role="status"]').textContent = 'Unknown';
    }
    note.textContent = error.message;
  } finally {
    panel.removeAttribute('aria-busy');
    panel
      .querySelectorAll('button')
      .forEach((button) => (button.disabled = false));
  }
}
export function paintBot(s, api, onLens) {
  const info = s.bot || {};
  const key = info.ready
    ? 'ready-' + info.instance
    : 'landing-' +
      [
        info.available,
        info.browser_plugin,
        info.computer_plugin,
        info.conflict,
        info.update_required,
        info.starting,
        opening,
        info.error,
        s.d.online,
        error,
        s.localSummary?.startup?.state,
        s.localSummary?.has_saved_profile,
        s.ws.url,
      ].join('|');
  if (current !== key) {
    current = key;
    activityKey = '';
    if (info.ready) {
      surface.innerHTML = String(
        html`<section class="bot-live">
          <iframe
            id="bot-client"
            src="/bot/frame"
            title="EvonBot"
            allow="clipboard-write"
            referrerpolicy="no-referrer"
          ></iframe>
          <section
            class="card bot-inspector"
            id="bot-inspector"
            aria-label="Model activity"
            hidden
          >
            ${handle()}
            <div class="bot-activity-body"></div>
          </section>
        </section>`,
      );
    } else {
      surface.innerHTML = String(welcome(s));
    }
    onLens?.();
  }
  const toggle = document.querySelector('.bot-activity-toggle');
  if (toggle) toggle.hidden = !info.ready;
  if (info.ready) {
    const box = surface.querySelector('#bot-inspector');
    box.hidden = !s.botInspector;
    toggle?.setAttribute('aria-expanded', String(!!s.botInspector));
    const calls = JSON.stringify([info.model, info.calls, info.recording]);
    if (activityKey !== calls) {
      box.querySelector('.bot-activity-body').innerHTML = String(activity(s));
      activityKey = calls;
    }
  } else if (
    !info.conflict &&
    !info.update_required &&
    !info.error &&
    !error &&
    s.d.online &&
    info.available &&
    !info.starting &&
    !opening &&
    !autoAttempt
  ) {
    autoAttempt = true;
    openBot(s, api, onLens).catch(() => {});
  }
}
export async function openBot(s, api, onLens, reconnect = false) {
  if (opening) return;
  opening = true;
  error = '';
  autoAttempt = true;
  paintBot(s, api, onLens);
  try {
    await api(reconnect ? 'bot/reconnect' : 'bot/start', 'POST', {
      workspace: '',
    });
    clearTimeout(watch);
    const poll = async () => {
      try {
        s.bot = await api('bot');
        opening = s.bot.starting;
        if (opening) watch = setTimeout(poll, 550);
      } catch (e) {
        opening = false;
        error = e.message;
      }
      if (s.page === 'bot') paintBot(s, api, onLens);
    };
    await poll();
  } catch (e) {
    opening = false;
    error = e.message;
    paintBot(s, api, onLens);
  }
}
