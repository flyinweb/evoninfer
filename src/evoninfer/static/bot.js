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
            ${info.calls.slice(0, 8).map((c) => html`<li><b>${outcomes[c.outcome] || c.route.split('/').pop()}</b><span>HTTP ${c.status} · ${(c.elapsed_ms / 1000).toFixed(2)} s</span>${c.request_id ? html`<code>${c.request_id}</code>` : ''}</li>`)}
          </ol>`
        : html`<p class="sub">
            ${info.recording ? 'Completed model calls appear here as you work.' : 'Timing recording is off.'}
          </p>`
    }
    ${btn('Open request traces', 'navigate', 'trace', '', 'traces')}`;
}
function welcome(s) {
  const state = s.bot || {},
    online = s.d.online,
    starting = opening || state.starting;
  return html`<section class="bot-welcome">
    <div class="bot-intro">
      <div class="bot-mark">${icon('agent')}</div>
      <h1>EvonBot</h1>
      <p>Ask a question, work with files, or continue a saved conversation.</p>
    </div>
    <div class="bot-launch card">
      <h2>${starting ? 'Opening workspace…' : 'Open your workspace'}</h2>
      ${
        state.available
          ? html`<div class="bot-folder-label">
                <label for="bot-folder">Working folder</label
                >${s.ws.host?.os?.startsWith('macOS') || /Mac/.test(navigator.platform) ? btn('Choose folder…', 'bot-folder', null, 'flat') : ''}
              </div>
              <input
                id="bot-folder"
                type="text"
                autocomplete="off"
                spellcheck="false"
                value="${state.workspace || ''}"
                placeholder="Use a private workspace"
              />
              <p class="sub">
                Leave this blank to chat in a private workspace. Choose a folder
                to give EvonBot access to your project files.
              </p>`
          : html`<p class="sub">
                EvonWork includes EvonBot. For the web client, install the agent
                runtime with this command.
              </p>
              <pre>uv run --extra bot evoninfer console</pre>`
      }
      ${
        state.browser_plugin
          ? html`<details class="bot-automation">
              <summary>Browser and Mac control</summary>
              <p class="sub">
                For a website, start a new session and choose Browser. Work uses
                a local headless browser and asks for each site. For Mac apps,
                enable Computer use in Plugins, then choose PTC mode.
              </p>
            </details>`
          : ''
      }
      <p class="bot-error" role="status">
        ${error || state.error || (state.update_required ? 'Reopen EvonBot to use the current engine settings with your saved conversations.' : state.conflict ? 'This workspace is using a different inference connection.' : !online ? 'Connect an inference server to open EvonBot.' : '')}
      </p>
      <div class="actions">
        ${state.available ? html`<button class="btn primary" type="button" data-action="${state.conflict || state.update_required ? 'bot-reconnect' : 'bot-open'}" ${starting || !online ? 'disabled' : ''}>${icon('arrow')}${starting ? 'Opening…' : state.update_required ? 'Reopen workspace' : state.conflict ? 'Reconnect workspace' : 'Open workspace'}</button>` : ''}${!online || !state.available ? btn('Set up Server', 'navigate', 'layers', '', 'setup') : ''}
      </div>
    </div>
  </section>`;
}
export function paintBot(s, api, onLens) {
  const info = s.bot || {};
  const key = info.ready
    ? 'ready-' + info.instance
    : 'landing-' +
      [
        info.available,
        info.browser_plugin,
        info.conflict,
        info.update_required,
        info.starting,
        opening,
        info.error,
        s.d.online,
        error,
        info.workspace,
      ].join('|');
  if (current !== key) {
    const folder = surface.querySelector('#bot-folder')?.value;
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
      if (folder && surface.querySelector('#bot-folder'))
        surface.querySelector('#bot-folder').value = folder;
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
    info.workspace &&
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
  const folder = surface.querySelector('#bot-folder')?.value.trim() || '';
  paintBot(s, api, onLens);
  try {
    await api(reconnect ? 'bot/reconnect' : 'bot/start', 'POST', {
      workspace: folder,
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
