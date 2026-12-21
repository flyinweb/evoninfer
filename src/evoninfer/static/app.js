import { html, btn, heading } from './ui.js';
import * as v from './views.js';
import * as dlg from './dialogs.js';
import { settings } from './settings.js';
import { paintStartup } from './startup.js';
import { usage } from './usage.js';
import * as reports from './reports.js';
import { activeRequests, recentPaths, requestOverview } from './timeline.js';
import * as pg from './playground.js';
import * as profiles from './profiles.js';
import * as onboarding from './setup.js';
import { setTone } from './signal.js';
import { attachLens } from './lens.js';
import { paintBot, openBot, permissions, updateMacPermissions } from './bot.js';

const main = document.getElementById('main');
const modal = document.getElementById('dialog');
const wideWorkspace = window.matchMedia('(min-width: 991px)');
const nativeMode = window.webkit?.messageHandlers?.evonWorkspaceMode;
document.documentElement.toggleAttribute('data-native-toolbar', !!nativeMode);
const pages = {
  playground: pg.page,
  setup: onboarding.page,
  profiles: profiles.page,
  reports: reports.page,
  overview: v.overview,
  usage,
  datasets: v.library,
  runs: v.runList,
  hardware: v.hardware,
  traces: v.traces,
  connection: v.connection,
  guide: v.guide,
  settings,
};
const s = {
  ws: { datasets: [], runs: [], version: '0.9.0' },
  d: { online: false },
  starting: false,
  restarting: false,
  traces: [],
  page: 'bot',
  serverPage: Object.hasOwn(pages, sessionStorage.getItem('evon-server-page'))
    ? sessionStorage.getItem('evon-server-page')
    : 'overview',
  botInspector: false,
  inspectorOpen: wideWorkspace.matches,
  inspectorChosen: false,
  play: pg.newSession(),
  search: '',
  category: '',
  pane: 'engine',
  usageDays: 7,
  usage: null,
  traceMode:
    ['lanes', 'live'].find(
      (mode) => mode === localStorage.getItem('evoninfer-trace-view'),
    ) || 'list',
  activity: null,
  dirty: false,
};
let serial = 0,
  timer;
async function api(path, method = 'GET', body) {
  const r = await fetch('/api/' + path, {
    method,
    credentials: 'same-origin',
    cache: 'no-store',
    headers: {
      'X-Nano-UI': '1',
      ...(body === undefined ? {} : { 'Content-Type': 'application/json' }),
    },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const data = await r.json();
  if (!r.ok) {
    if (data.error?.diagnostic) {
      s.startupError = { state: 'failed', diagnostic: data.error.diagnostic };
      paintStartup(s, nativeMode);
      throw Error(
        data.error.diagnostic.title + ' · ' + data.error.diagnostic.code,
      );
    }
    throw Error(data.error?.message || 'EvonWork request failed');
  }
  if (
    method === 'POST' &&
    ['engine/start', 'engine/restart', 'setup/start'].includes(path)
  ) {
    s.startupError = null;
    s.localSummary ??= {};
    s.localSummary.startup = data.review_required
      ? { state: 'review', diagnostic: data.diagnostic }
      : null;
    if (data.review_required) s.reviewRequested = true;
  }
  return data;
}
function notice(message) {
  const box = document.getElementById('toast');
  box.textContent = message;
  clearTimeout(timer);
  timer = setTimeout(() => (box.textContent = ''), 4500);
}
function errors(e) {
  const node = modal.open && document.getElementById('dialog-error');
  if (node) {
    node.className = 'note warn';
    node.textContent = e.message;
  } else notice(e.message);
}
const botSurface = document.getElementById('bot-surface');
const workspaceGuide = document.getElementById('workspace-guide');
const guideKey = 'evon-workspace-guide-v1';
new ResizeObserver(() => {
  document.body.style.setProperty(
    '--guide-height',
    workspaceGuide.offsetHeight + 'px',
  );
}).observe(workspaceGuide);

function dismissWorkspaceGuide() {
  if (workspaceGuide.hidden) return;
  workspaceGuide.hidden = true;
  if (nativeMode) {
    // The Mac sidecar gets a different localhost origin on each launch.
    api('settings/workspace-guide', 'POST', { seen: true }).catch(errors);
  } else {
    localStorage.setItem(guideKey, 'seen');
  }
}
function showWorkspaceGuide() {
  workspaceGuide.hidden = false;
  workspaceGuide
    .querySelector('[data-id="' + (s.page === 'bot' ? 'bot' : 'server') + '"]')
    .focus();
}
function bindLens() {
  nativeMode?.postMessage({
    mode: s.page === 'bot' ? 'bot' : 'server',
    inspector: s.page === 'playground' || (s.page === 'bot' && !!s.bot?.ready),
  });
  attachLens(
    document.querySelector(
      s.page === 'bot' ? '#bot-inspector' : '#pg-inspector',
    ),
    s.page,
  );
}
function render() {
  const inBot = s.page === 'bot';
  document.documentElement.dataset.inference =
    s.ws.url === s.settings?.local_endpoint ? 'local' : 'remote';
  document.body.dataset.mode = inBot ? 'bot' : 'server';
  document.querySelector('.skip').href = inBot ? '#bot-surface' : '#main';
  main.hidden = inBot;
  botSurface.hidden = !inBot;
  paintStartup(s, nativeMode);
  const [side, top] = v.navigation(s);
  document.getElementById('sidebar').innerHTML = String(side);
  document.getElementById('topbar').innerHTML = String(top);
  if (s.page !== 'traces' || s.traceMode !== 'live') {
    clearTimeout(activityTimer);
    s.activity = null;
  }
  if (inBot) {
    paintBot(s, api, bindLens);
    bindLens();
    document.title = 'EvonBot · EvonWork';
    return;
  }
  const explain = main.querySelector(
    '#server-explain[open], #memory-explain[open]',
  )?.id;
  main.innerHTML = String(pages[s.page](s));
  const refreshed = explain && document.getElementById(explain);
  if (explain && refreshed) refreshed.open = true;
  if (s.page === 'traces' && s.traceMode === 'live') scheduleActivity();
  bindLens();
  if (s.page === 'playground') {
    pg.restoreScroll(s.play);
  }
  const select = document.getElementById('category');
  if (select) select.value = s.category;
  document.title =
    (s.page === 'overview'
      ? 'Server overview'
      : v.groups.flatMap((g) => g[1]).find((i) => i[0] === s.page)[1]) +
    ' · EvonWork';
}
let activityTimer,
  pollingActivity = false;
function viewingActivity() {
  return (
    s.page === 'traces' &&
    s.traceMode === 'live' &&
    !document.hidden &&
    s.d.online &&
    !s.d.external
  );
}
function scheduleActivity(delay = 0) {
  clearTimeout(activityTimer);
  if (viewingActivity() && !pollingActivity)
    activityTimer = setTimeout(refreshActivity, delay);
}
document.addEventListener('visibilitychange', () => scheduleActivity());
function paintRecentPaths() {
  const recent = document.getElementById('recent-paths');
  if (recent && !recent.contains(document.activeElement))
    recent.innerHTML = String(recentPaths(s.traces));
}
async function refreshActivity() {
  if (!viewingActivity()) return;
  const endpoint = s.ws.url;
  pollingActivity = true;
  try {
    const result = await api('activity');
    if (!viewingActivity() || endpoint !== s.ws.url) return;
    const active = new Set(result.items.map((item) => item.id));
    const finished = s.activity?.items?.some((item) => !active.has(item.id));
    s.activity = result;
    // Move completed calls into history at the next live tick. The regular
    // console sync also picks up calls that finish between two snapshots.
    if (finished) {
      const history = await api('traces').catch(() => null);
      if (history && viewingActivity() && s.activity === result) {
        s.traces = history.items;
        paintRecentPaths();
      }
    }
  } catch {
    if (viewingActivity() && endpoint === s.ws.url)
      s.activity = {
        error:
          'Live activity unavailable. Check the server version and owner key.',
      };
  } finally {
    pollingActivity = false;
    const target = document.getElementById('live-requests');
    if (target && viewingActivity() && endpoint === s.ws.url)
      target.innerHTML = String(activeRequests(s.activity, s.d.tracing));
    scheduleActivity(s.activity?.error ? 5000 : 500);
  }
}
async function sync(foreground = true) {
  const seq = ++serial;
  const [ws, d, settings, bot, localSummary] = await Promise.all([
    api('workspace'),
    api('diagnostics'),
    api('settings'),
    api('bot'),
    api('local-server').catch(() =>
      s.localSummary?.startup ? { startup: s.localSummary.startup } : null,
    ),
  ]).catch((error) => {
    if (seq === serial && s.ws.url && !s.snapshotLost) {
      s.snapshotLost = true;
      s.loadSamples = [];
      if (s.page === 'overview') render();
    }
    throw error;
  });
  let traces = [],
    traceError = '';
  if (d.online && !d.external) {
    const history = await api('traces').catch(() => null);
    if (Array.isArray(history?.items)) traces = history.items;
    else
      traceError =
        'Request history unavailable. Check the server connection and owner key.';
  }
  const changedConnection = s.ws.url && s.ws.url !== ws.url;
  const changedEngine =
    s.d.runtime_id !== d.runtime_id ||
    s.d.verified_report_id !== d.verified_report_id;
  const saved =
    !s.ws.url || changedConnection ? await api('playground/session') : null;
  if (seq !== serial || (saved && saved.endpoint !== ws.url)) return;
  document.documentElement.dataset.material = settings.material;
  setTone(settings.tone);
  const first = !s.ws.url;
  if (first && !s.deepLink)
    s.page = settings.mode === 'server' ? s.serverPage : 'bot';
  const recovered = s.snapshotLost;
  s.snapshotLost = false;
  const onlineChanged = s.d.online !== d.online;
  if (changedConnection) s.usageDay = null;
  if (changedConnection || onlineChanged || s.d.external !== d.external)
    s.activity = null;
  if (saved) {
    s.play.controller?.abort();
    s.play = pg.restoreConversation(saved);
  }
  if (
    changedConnection ||
    (d.online && (onlineChanged || changedEngine)) ||
    localSummary?.startup?.state === 'starting'
  )
    s.startupError = null;
  Object.assign(s, { ws, d, traces, traceError, bot, localSummary });
  paintStartup(s, nativeMode);
  dlg.updateOpenRun(ws.runs);
  if (!foreground && s.page === 'bot') paintBot(s, api, bindLens);
  if (!s.dirty) {
    s.settings = settings;
    s.draft = { ...settings.profile };
    if (!settings.revision && d.online && ws.url === settings.local_endpoint) {
      for (const name of Object.keys(s.draft)) {
        if (Object.hasOwn(d.engine_profile || {}, name))
          s.draft[name] = d.engine_profile[name];
      }
    }
  }
  v.sampleLoad(s);
  if (
    foreground ||
    (recovered && s.page === 'overview') ||
    (s.page === 'traces' &&
      s.traceMode === 'live' &&
      (changedConnection || onlineChanged)) ||
    (s.page === 'playground' && (changedConnection || onlineChanged)) ||
    (!modal.open &&
      ['overview', 'hardware', 'runs', 'traces'].includes(s.page) &&
      (document.activeElement === main ||
        !main.contains(document.activeElement)))
  )
    render();
  else if (s.page === 'overview') {
    // Do not freeze telemetry while a keyboard user reads the disclosure.
    const overview = main.querySelector('.request-overview');
    if (overview && !overview.contains(document.activeElement))
      overview.outerHTML = String(requestOverview(s));
    const live = main.querySelector('.server-health');
    if (!live) {
      if (v.health(s) || onlineChanged || changedEngine) render();
    } else {
      const scratch = document.createElement('div');
      scratch.innerHTML = String(v.health(s));
      if (
        !scratch.firstElementChild ||
        changedEngine ||
        onlineChanged ||
        changedConnection ||
        live.hasAttribute('data-unavailable') !==
          scratch.firstElementChild.hasAttribute('data-unavailable')
      )
        render();
      else if (live.hasAttribute('data-unavailable')) {
        const focus =
          live.contains(document.activeElement) &&
          document.activeElement.dataset.action;
        live.replaceWith(scratch.firstElementChild);
        if (focus)
          main
            .querySelector(`.server-health [data-action="${focus}"]`)
            ?.focus({ preventScroll: true });
      } else {
        for (const selector of [
          '.connection-map',
          '.server-capacities',
          '.load-history',
          '.profile-line > div:first-child',
          '.profile-line > .actions',
        ]) {
          const before = live.querySelector(selector),
            after = scratch.querySelector(selector);
          if (before && after && !before.contains(document.activeElement))
            before.replaceWith(after);
          else if (selector === '.load-history' && !before && after)
            live.querySelector('details').before(after);
          else if (selector === '.load-history' && before && !after)
            before.remove();
        }
      }
    }
  } else if (s.page === 'hardware' && !modal.open) {
    // Keep the expanded explanation and keyboard focus while readings change.
    const focus = document.activeElement;
    const key = focus.closest('summary, button');
    const selectors = [
      '#memory-explain summary',
      '[data-id="profiles"]',
      '[data-id="traces"]',
      '[data-action="refresh"]',
    ];
    const target =
      key && selectors.find((selector) => main.querySelector(selector) === key);
    render();
    if (target) main.querySelector(target)?.focus({ preventScroll: true });
  } else if (viewingActivity()) paintRecentPaths();
  if (!foreground) {
    const badge = document.querySelector('#topbar .badge');
    if (badge) badge.outerHTML = String(v.serverBadge(s.d));
    const bar = document.getElementById('server-quick');
    if (bar) {
      const label = v.quickSummary(s);
      if (bar.textContent !== label) bar.textContent = label;
    }
  }
  if (
    !foreground &&
    s.page === 'profiles' &&
    s.profiles?.step === 'home' &&
    !s.profiles.pending
  ) {
    if (changedEngine || onlineChanged || changedConnection)
      await profiles.open(s, { api, render, notice });
    else {
      const live = document.getElementById('profile-activity');
      if (live && localSummary?.online)
        live.innerHTML = String(profiles.activity(localSummary));
    }
  }
  if (s.page === 'usage' && !modal.open) await refreshUsage();
  if (
    s.page === 'reports' &&
    (first ||
      changedConnection ||
      changedEngine ||
      onlineChanged ||
      s.health?.data?.running)
  )
    await reports.open(s, { api, render }, changedConnection);
}
let usageSequence = 0;
async function refreshUsage() {
  const version = ++usageSequence,
    days = s.usageDays,
    endpoint = s.ws.url;
  let result, error;
  try {
    result = await api('usage/' + days);
  } catch {
    error =
      'Usage is unavailable. Connect to a running EvonInfer server with its owner key.';
  }
  if (
    version !== usageSequence ||
    s.page !== 'usage' ||
    days !== s.usageDays ||
    endpoint !== s.ws.url
  )
    return;
  s.usage = result;
  s.usageError = error;
  if (
    !Array.isArray(result?.daily) ||
    !result.daily.some((day) => day?.start_ms === s.usageDay)
  )
    s.usageDay = null;
  paintUsage();
}
function paintUsage() {
  const focused = document.activeElement?.closest(
    '[data-action="usage-period"],[data-action="manage-keys"],[data-action="usage-day"],.usage-breakdown [data-action]',
  );
  const action = focused?.dataset.action,
    id = focused?.dataset.id;
  main.innerHTML = String(usage(s));
  if (focused)
    main
      .querySelector(
        `[data-action="${action}"]${id !== undefined ? `[data-id="${CSS.escape(id)}"]` : ''}`,
      )
      ?.focus({ preventScroll: true });
}
function navigate(page, push = true) {
  s.startGuide =
    page === 'profiles' &&
    ['bot', 'playground'].includes(s.page) &&
    !s.d.online;
  dismissWorkspaceGuide();
  if (page !== 'bot' && !Object.hasOwn(pages, page))
    page = s.settings?.mode === 'server' ? 'overview' : 'bot';
  const mode = page === 'bot' ? 'bot' : 'server';
  if (page !== 'bot') {
    s.serverPage = page;
    sessionStorage.setItem('evon-server-page', page);
  }
  if (s.settings && mode !== s.settings.mode) {
    s.settings.mode = mode;
    api('settings/mode', 'POST', { mode }).catch(errors);
  }
  dlg.close();
  s.page = page;
  if (page === 'usage') {
    s.usage = null;
    s.usageDay = null;
    s.usageError = '';
    refreshUsage().catch(errors);
  }
  if (page === 'reports') reports.open(s, { api, render }, true).catch(errors);
  if (page === 'profiles')
    profiles.open(s, { api, render, notice }).catch(errors);
  if (page === 'setup')
    onboarding.open(s, { api, render, notice }).catch(errors);
  if (push && location.hash !== '#' + page)
    history.pushState(null, '', '#' + page);
  document.body.classList.remove('menu-open');
  render();
  (page === 'bot' ? botSurface : main).focus({ preventScroll: true });
  window.scrollTo(0, 0);
}
function showInspector(open, focus = false) {
  s.inspectorOpen = open;
  const panel = document.getElementById('pg-inspector');
  if (!panel) return;
  const hadFocus = panel.contains(document.activeElement);
  panel.hidden = !open;
  panel.closest('.pg-layout').dataset.inspector = open ? 'open' : 'closed';
  const toggle = document.getElementById('inspector-toggle');
  toggle.setAttribute('aria-expanded', String(open));
  if (open && focus) document.getElementById('pg-scope')?.focus();
  if (!open && (focus || hadFocus)) toggle.focus();
}
wideWorkspace.addEventListener('change', (e) => {
  if (!s.inspectorChosen) showInspector(e.matches);
});
async function act(action, id, el) {
  if (action.startsWith('startup-')) {
    const box = document.getElementById('server-startup');
    const details = box.querySelector('details');
    if (action === 'startup-dismiss') {
      s.dismissedIncident = box.dataset.incident;
      s.startupError = null;
      paintStartup(s, nativeMode);
    } else if (action === 'startup-review') {
      s.reviewRequested = true;
      navigate('setup');
    } else if (action === 'startup-github') {
      await api('engine/report-issue', 'POST', {});
    } else {
      details.open = true;
      const preview = details.querySelector('pre');
      preview.focus();
      if (action === 'startup-copy') {
        try {
          await navigator.clipboard.writeText(preview.textContent);
          notice('Diagnostic copied.');
        } catch {
          window.getSelection().selectAllChildren(preview);
          notice('Copy the selected diagnostic text.');
        }
      }
    }
    return;
  }
  if (action.startsWith('report-'))
    return reports.action(action, id, s, { api, render, navigate, sync });
  if (
    [
      'work-permissions',
      'work-site-add',
      'work-site-remove',
      'work-site-mode',
    ].includes(action)
  ) {
    let data;
    if (action === 'work-permissions') data = await api('bot/sites');
    else if (action === 'work-site-mode') {
      if (el.getAttribute('aria-pressed') === 'true') return;
      data = await api('bot/sites', 'POST', { action: 'mode', mode: id });
    } else {
      const add = action === 'work-site-add';
      data = await api('bot/sites', 'POST', {
        action: add ? 'add' : 'remove',
        site: add ? document.getElementById('work-site').value : id,
      });
    }
    dlg.show(
      'Work permissions',
      permissions(data, s.bot, action === 'work-permissions' ? id : ''),
    );
    const selected = modal.querySelector(
      '.website-modes [aria-pressed="true"]',
    );
    (document.getElementById('work-site') || selected)?.focus();
    await updateMacPermissions(api);
    return;
  }
  if (['work-refresh', 'work-request', 'work-settings'].includes(action)) {
    if (action === 'work-refresh') await updateMacPermissions(api);
    else
      await updateMacPermissions(
        api,
        action === 'work-request' ? 'request' : 'settings',
        id,
      );
    return;
  }
  if (action === 'engine-settings' || (action === 'quick-restart' && s.dirty)) {
    s.pane = 'engine';
    navigate('settings');
    return;
  }
  if (action === 'stop-local') {
    el.disabled = true;
    try {
      await api('local-server', 'POST', {
        action: 'stop',
        runtime_id: s.localSummary?.runtime_id,
      });
      notice('Stopping local Server.');
    } finally {
      await sync();
    }
    return;
  }
  if (action === 'start-local') {
    if (s.localSummary?.startup?.state === 'starting') {
      navigate('setup');
      return;
    }
    if (s.starting) return;
    s.starting = true;
    el.disabled = true;
    render();
    try {
      const job = await api('engine/start', 'POST', {});
      if (job.background) {
        notice('Starting the background server.');
        await sync();
        return;
      }
      if (job.review_required) navigate('profiles');
      else if (s.page !== 'bot') navigate('setup');
    } finally {
      s.starting = false;
      render();
    }
    return;
  }
  if (action === 'quick-restart') {
    if (s.restarting) return;
    s.restarting = true;
    render();
    try {
      const receipt = await api('engine/restart', 'POST', {
        revision: s.settings.revision,
        runtime_id: s.d.runtime_id,
      });
      notice(
        `Engine restarted · ${receipt.context.toLocaleString('en-US')} tokens.`,
      );
    } finally {
      s.restarting = false;
      await sync();
    }
    return;
  }
  if (action === 'watch-live') {
    s.traceMode = 'live';
    navigate('traces');
    return;
  }
  if (action === 'refresh-health') {
    await sync();
    if (s.page === 'overview')
      main
        .querySelector(
          '.server-health [data-action="refresh-health"], #server-explain summary',
        )
        ?.focus({ preventScroll: true });
    return;
  }
  if (action === 'usage-today') {
    s.usageDays = 1;
    navigate('usage');
    return;
  }
  if (action === 'usage-day') {
    if (!s.usage) return;
    s.usageDay = id && Number(id) !== s.usageDay ? Number(id) : null;
    paintUsage();
    return;
  }
  if (action === 'usage-period') {
    s.usageDay = null;
    s.usageDays = Number(id);
    s.usage = null;
    await refreshUsage();
    return;
  }
  if (action === 'manage-keys') {
    s.pane = 'access';
    navigate('settings');
    return;
  }
  if (action === 'workspace-guide') {
    showWorkspaceGuide();
    return;
  }
  if (action === 'dismiss-workspace-guide') {
    dismissWorkspaceGuide();
    (nativeMode
      ? s.page === 'bot'
        ? botSurface
        : main
      : document.querySelector('.mode-switch [aria-pressed="true"]')
    ).focus({ preventScroll: true });
    return;
  }
  if (action === 'switch-mode' || action === 'guide-mode') {
    navigate(id === 'bot' ? 'bot' : s.serverPage);
    return;
  }
  if (['chat-storage', 'chat-choose', 'chat-select'].includes(action)) {
    const data = await api(
      'bot/storage',
      action === 'chat-storage' ? 'GET' : 'POST',
      action === 'chat-storage'
        ? undefined
        : {
            action: action === 'chat-choose' ? 'choose' : 'select',
            id: id || '',
            encrypted: !!document.getElementById('chat-encryption')?.checked,
          },
    );
    dlg.show(
      'Chat storage',
      html`<p>
          Conversations stay outside the app. Removing EvonWork keeps them
          unless you also delete its data.
        </p>
        <p class="sub">
          Choose where to save future chats. Switching libraries takes effect
          next time Work starts. Existing history stays in its original library.
        </p>
        ${data.items.map(
          (i) =>
            html`<div class="profile-confirm">
              <strong>${i.id ? 'Chat library' : 'This Mac · Default'}</strong>
              <p class="chat-path">${i.path}</p>
              ${i.id === data.selected ? html`<strong>${data.active === i.id ? 'Selected' : 'Selected for next start'}</strong>` : btn('Use this library', 'chat-select', null, '', i.id)}
            </div>`,
        )}
        <p>
          ${data.protected === true ? 'Selected volume · Disk encryption verified' : data.protected === false ? 'Selected volume · Disk encryption off' : 'Selected volume · Encryption unknown'}
        </p>
        ${
          data.mac
            ? html`<label class="checkbox-field"
                  ><input type="checkbox" id="chat-encryption" checked /><span
                    >Require an encrypted volume for the new library</span
                  ></label
                >
                <p class="sub">
                  Choose a private folder outside cloud sync. FileVault or
                  encrypted APFS protects the disk while locked. Files remain
                  readable to your signed-in account.
                </p>
                ${btn('New library…', 'chat-choose', 'plus')}`
            : ''
        }`,
    );
    return;
  }
  if (action === 'bot-reconnect') {
    if (
      window.confirm(
        s.bot?.update_required
          ? 'Reopen this workspace with the updated EvonBot? Active tasks will stop. Your saved conversations will be available.'
          : 'Reconnect EvonBot to the selected inference server? This ends active EvonBot tasks and keeps saved conversations.',
      )
    )
      await openBot(s, api, bindLens, true);
    return;
  }
  if (action === 'bot-open') {
    dismissWorkspaceGuide();
    await openBot(s, api, bindLens);
    return;
  }
  if (action.startsWith('profile-')) {
    await profiles.action(action, id, s, {
      api,
      render,
      notice,
      navigate,
      sync,
    });
    return;
  }
  if (action.startsWith('setup-')) {
    await onboarding.action(action, s, { api, render, navigate, notice, sync });
    return;
  }
  if (action === 'menu') {
    if (s.page === 'bot') {
      document
        .getElementById('bot-client')
        ?.contentWindow.postMessage('evoninfer-sidebar', location.origin);
      return;
    }
    const compact = window.matchMedia('(max-width: 759px)').matches;
    const active = document.body.classList.toggle(
      compact ? 'menu-open' : 'sidebar-expanded',
    );
    document
      .querySelector('.mobilemenu')
      ?.setAttribute('aria-expanded', String(active));
    if (compact && active) document.querySelector('#sidebar .current')?.focus();
    return;
  }
  if (action === 'inspector') {
    if (modal.open) return;
    if (s.page === 'bot') {
      s.botInspector = !s.botInspector;
      paintBot(s, api, bindLens);
      if (s.botInspector) botSurface.querySelector('.lens-grip')?.focus();
      else document.querySelector('.bot-activity-toggle')?.focus();
      return;
    }
    s.inspectorChosen = true;
    if (s.page !== 'playground') {
      s.inspectorOpen = true;
      navigate('playground');
      showInspector(true, true);
    } else showInspector(!s.inspectorOpen, true);
    return;
  }
  if (action === 'memory-settings') {
    s.pane = 'memory';
    navigate('settings');
    return;
  }
  if (action === 'trace-mode') {
    s.traceMode = id;
    localStorage.setItem('evoninfer-trace-view', id);
    render();
    main
      .querySelector('[data-action="trace-mode"][aria-pressed="true"]')
      .focus();
    return;
  }
  if (action === 'settings-pane') {
    s.pane = id;
    render();
    main
      .querySelector('[data-action="settings-pane"][aria-pressed="true"]')
      .focus();
    return;
  }
  if (action === 'revoke-key') {
    const key = s.settings.keys.find((k) => k.id === id);
    if (!key) return;
    dlg.show(
      'Revoke application key?',
      html`<p>Clients using “${key.name}” will lose access immediately.</p>
        <div class="actions">
          ${btn('Keep key', 'close', null)}${btn('Revoke key', 'confirm-revoke', null, 'danger', id)}
        </div>`,
    );
    return;
  }
  if (action === 'confirm-revoke') {
    await api('keys/' + id, 'DELETE');
    dlg.close();
    await sync();
    notice('Application key revoked.');
    return;
  }
  if (action === 'copy-issued') {
    const field = document.getElementById('issued-key');
    try {
      await navigator.clipboard.writeText(field.value);
      notice('Application key copied.');
    } catch {
      field.focus();
      field.select();
      notice('Use your system Copy command.');
    }
    return;
  }
  if (action === 'copy-key') {
    const value = await api('local-key', 'POST', {});
    try {
      await navigator.clipboard.writeText(value.key);
      notice('Local API key copied.');
    } catch {
      dlg.show(
        'Copy local API key',
        html`<label class="field"
            >Local API key<input
              id="manual-key"
              readonly
              value="${value.key}"
              autocomplete="off"
          /></label>
          <p class="settings-hint">
            The key is selected. Use your system Copy command.
          </p>`,
      );
      document.getElementById('manual-key').select();
    }
    return;
  }
  if (action === 'unload') {
    await api('unload', 'POST', {});
    await sync();
    notice('Model memory released.');
    return;
  }
  if (action === 'navigate') {
    navigate(id);
    return;
  }
  if (action === 'close') {
    dlg.close();
    return;
  }
  if (action === 'refresh') {
    await sync();
    if (s.page === 'traces' && s.traceError) {
      notice(s.traceError);
      return;
    }
    notice('Workspace updated.');
    return;
  }
  if (action === 'dataset-prompt') {
    if (s.play.busy) throw Error('Finish the active Playground request first.');
    const [dataset, index] = id.split('/');
    const item = (await api('datasets/' + dataset)).cases[Number(index)];
    if (!item?.prompt) throw Error('This case has no individual prompt.');
    if (s.play.busy) throw Error('Finish the active Playground request first.');
    s.play.mode = 'compose';
    s.play.selected = 0;
    s.play.prompt = item.prompt;
    navigate('playground');
    document.getElementById('pg-prompt').focus();
    return;
  }
  if (action === 'dataset') {
    dlg.dataset(await api('datasets/' + id), s);
    return;
  }
  if (action === 'new-run') {
    dlg.runForm(s, id);
    return;
  }
  if (action === 'run') {
    dlg.runDetail(await api('runs/' + id));
    return;
  }
  if (action === 'trace') {
    dlg.traceDetail(await api('traces/' + id));
    return;
  }
  if (action === 'import') {
    dlg.importForm();
    return;
  }
  if (action === 'create') {
    dlg.createForm();
    return;
  }
  if (action === 'add-case') {
    const count = document.querySelectorAll('#case-list fieldset').length;
    if (count >= 100) throw Error('A dataset can contain up to 100 cases.');
    document
      .getElementById('case-list')
      .insertAdjacentHTML('beforeend', String(dlg.caseFields(count + 1)));
    return;
  }
  if (action === 'export') {
    const data = await api('datasets/' + id),
      raw = JSON.stringify(data, null, 2) + '\n';
    dlg.show(
      'Export dataset',
      html`<label class="field"
          >Dataset JSON<textarea readonly rows="10" id="export-json">
${raw}</textarea>
        </label>
        <div class="actions">
          ${btn('Copy JSON', 'copy', null, '')}${btn('Save JSON file', 'save', null, 'primary', id)}
        </div>`,
    );
    return;
  }
  if (action === 'copy') {
    await navigator.clipboard.writeText(
      document.getElementById('export-json').value,
    );
    notice('Dataset copied.');
    return;
  }
  if (action === 'save') {
    const a = document.createElement('a'),
      url = URL.createObjectURL(
        new Blob([document.getElementById('export-json').value], {
          type: 'application/json',
        }),
      );
    a.href = url;
    a.download = id + '.json';
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 30000);
    return;
  }
  if (action === 'delete-dataset' || action === 'clear-traces') {
    const dataset = action === 'delete-dataset';
    dlg.show(
      dataset ? 'Delete this dataset?' : 'Clear request history?',
      html`<p>
          ${dataset ? 'This removes the imported dataset from your workspace. Existing evaluation results remain available.' : 'This removes recorded requests from the selected inference server.'}
        </p>
        <div class="actions">
          ${btn('Keep', 'close', null)}${btn('Confirm deletion', dataset ? 'confirm-dataset' : 'confirm-traces', 'trash', 'danger', id)}
        </div>`,
    );
    return;
  }
  if (action === 'confirm-dataset' || action === 'confirm-traces') {
    await api(
      action === 'confirm-dataset' ? 'datasets/' + id : 'traces',
      'DELETE',
    );
    dlg.close();
    await sync();
    notice('Deletion complete.');
    return;
  }
  if (action === 'cancel') {
    await api('runs/' + id + '/cancel', 'POST', {});
    dlg.runDetail(await api('runs/' + id));
    notice(
      'Cancellation requested. The current model call may still be running.',
    );
  }
}
window.addEventListener('focus', () => updateMacPermissions(api));
window.addEventListener('message', (event) => {
  if (
    event.origin === location.origin &&
    event.source === document.getElementById('bot-client')?.contentWindow &&
    (event.data === 'evonwork-show-permissions' ||
      event.data?.type === 'evonwork-show-permissions')
  ) {
    let site = '';
    if (
      typeof event.data.site === 'string' &&
      /^https?:\/\//.test(event.data.site)
    ) {
      try {
        const url = new URL(event.data.site);
        if (url.origin === event.data.site) site = url.origin;
      } catch {
        /* A malformed suggestion never becomes a permission. */
      }
    }
    act('work-permissions', site).catch(errors);
  }
});
document.addEventListener('click', (e) => {
  const el = e.target.closest('[data-action],[data-page]');
  if (!el) {
    if (
      document.body.classList.contains('menu-open') &&
      !e.target.closest('#sidebar')
    ) {
      document.body.classList.remove('menu-open');
      document
        .querySelector('.mobilemenu')
        .setAttribute('aria-expanded', 'false');
    }
    return;
  }
  if (el.dataset.page) {
    navigate(el.dataset.page);
    return;
  }
  act(el.dataset.action, el.dataset.id, el).catch(errors);
});
document.addEventListener('input', (e) => {
  if (e.target.closest('#profile-form') && e.target.name) {
    s.draft[e.target.name] =
      e.target.name === 'effort' ? e.target.value : Number(e.target.value);
    s.dirty = true;
    document.getElementById('save-state').textContent = 'Unsaved changes';
    const restart = document.getElementById('restart-engine');
    if (restart) restart.textContent = 'Save and restart';
  }
  if (e.target.id === 'search') {
    s.search = e.target.value;
    document.querySelector('#matches').innerHTML = String(v.matches(s));
  }
});
document.addEventListener('change', async (e) => {
  const el = e.target;
  try {
    if (el.id === 'background-service') {
      el.disabled = true;
      try {
        s.settings.background = await api('engine/background', 'POST', {
          enabled: el.checked,
        });
      } finally {
        await sync();
      }
      return;
    }
    if (el.matches('[data-profile-field]'))
      await profiles.change(el, s, { api, render, notice });
    if (el.form?.id === 'setup-options')
      await onboarding.update(s, { api, render }, el);
    if (el.id === 'category') {
      s.category = el.value;
      document.querySelector('#matches').innerHTML = String(v.matches(s));
    }
    if (el.id === 'run-dataset') dlg.updateRun(s);
    if (el.id === 'bot-recording') {
      el.disabled = true;
      try {
        await api('bot/recording', 'POST', { enabled: el.checked });
        s.bot = await api('bot');
        paintBot(s, api, bindLens);
      } finally {
        el.disabled = false;
      }
    }
    if (el.id === 'workspace-tone') {
      const { tone } = await api('settings/tone', 'POST', { tone: el.value });
      serial++;
      s.settings.tone = tone;
      setTone(tone);
      notice('Workspace appearance saved.');
    }
    if (el.id === 'workspace-material') {
      el.disabled = true;
      try {
        const { material } = await api('settings/material', 'POST', {
          material: el.value,
        });
        serial++;
        document.documentElement.dataset.material = material;
        s.settings.material = material;
        notice('Workspace appearance saved.');
      } finally {
        el.value = s.settings.material;
        el.disabled = false;
      }
    }
    if (el.id === 'trace-switch') {
      el.disabled = true;
      try {
        await api('tracing', 'POST', { enabled: el.checked });
        await sync();
      } catch (error) {
        el.checked = !el.checked;
        el.disabled = false;
        throw error;
      }
    }
    if (el.id === 'upload' && el.files.length) {
      if (el.files[0].size > 512 * 1024) throw Error('File exceeds 512 KiB.');
      document.getElementById('import-json').value = await el.files[0].text();
    }
  } catch (error) {
    errors(error);
  }
});
document.addEventListener('submit', async (e) => {
  if (e.target.id === 'pg-form') return;
  e.preventDefault();
  const form = e.target,
    formId = form.getAttribute('id'),
    fd = new FormData(form),
    button = e.submitter;
  if (button) button.disabled = true;
  try {
    if (formId === 'profile-form') {
      if (s.restarting) return;
      const restart = button?.value === 'restart',
        runtime = s.d.runtime_id;
      if (restart) {
        s.restarting = true;
        form.querySelectorAll('input,select,button').forEach((el) => {
          el.disabled = true;
        });
        document.getElementById('save-state').textContent =
          'Restarting the local engine…';
      }
      try {
        if (!restart || s.dirty || !s.settings.revision) {
          const saved = await api('settings', 'POST', {
            revision: s.settings.revision,
            profile: s.draft,
          });
          Object.assign(s.settings, saved);
          s.dirty = false;
        }
        if (restart) {
          const receipt = await api('engine/restart', 'POST', {
            revision: s.settings.revision,
            runtime_id: runtime,
          });
          notice(
            `Engine restarted · ${receipt.context.toLocaleString('en-US')} tokens.`,
          );
        } else notice('Settings saved for the next engine start.');
      } finally {
        s.restarting = false;
        await sync();
      }
    }
    if (formId === 'issue-key-form') {
      const key = await api('keys', 'POST', { name: fd.get('name') });
      form.reset();
      await sync();
      dlg.show(
        'Application key created',
        html`<p>Save this key for <b>${key.name}</b> before closing.</p>
          <label class="field"
            >New application key<input
              id="issued-key"
              readonly
              autocomplete="off"
              value="${key.key}"
          /></label>
          <div class="actions">
            ${btn('Copy key', 'copy-issued', null, 'primary')}${btn('Done', 'close', null)}
          </div>`,
      );
    }
    if (formId === 'key-form') {
      await api('rotate-key', 'POST', { key: fd.get('key') });
      form.reset();
      await sync();
      notice('Local API key changed.');
    }
    if (formId === 'connection-form') {
      await api('connection', 'POST', {
        url: fd.get('url'),
        key: fd.get('key'),
      });
      form.elements.key.value = '';
      await sync();
      notice('Connected to inference server.');
    }
    if (formId === 'run-form') {
      const result = await api('runs', 'POST', {
        dataset: fd.get('dataset'),
        limit: Number(fd.get('limit')),
        effort: fd.get('effort'),
        allow_code: fd.has('consent'),
      });
      navigate('runs');
      await sync();
      dlg.runDetail(await api('runs/' + result.id));
    }
    if (formId === 'import-form' || formId === 'create-form') {
      const data =
        formId === 'import-form'
          ? JSON.parse(fd.get('json'))
          : {
              version: 1,
              id: fd.get('id'),
              name: fd.get('name'),
              description: fd.get('description'),
              category: 'custom',
              cases: Array.from(form.querySelectorAll('fieldset'), (c, i) => ({
                id: 'case-' + (i + 1),
                prompt: c.querySelector('[name="prompt"]').value,
                expected: c.querySelector('[name="expected"]').value,
                kind: c.querySelector('select').value,
              })),
            };
      await api('datasets', 'POST', data);
      s.search = '';
      s.category = '';
      navigate('datasets');
      await sync();
      notice('Dataset saved.');
    }
  } catch (error) {
    errors(error);
  } finally {
    if (button) button.disabled = false;
  }
});
window.addEventListener('evoninfer-settings', () => navigate('settings'));
window.addEventListener('evon-workspace-guide', showWorkspaceGuide);
window.addEventListener('evon-workspace-mode', (event) => {
  if (event.detail === 'bot' || event.detail === 'server')
    navigate(event.detail === 'bot' ? 'bot' : s.serverPage);
});
window.addEventListener('evoninfer-sidebar', () => act('menu').catch(errors));
window.addEventListener('evoninfer-inspector', () =>
  act('inspector').catch(errors),
);
window.matchMedia('(max-width: 759px)').addEventListener('change', () => {
  document.body.classList.remove('menu-open', 'sidebar-expanded');
  document.querySelector('.mobilemenu')?.setAttribute('aria-expanded', 'false');
});
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && !workspaceGuide.hidden && !modal.open) {
    act('dismiss-workspace-guide').catch(errors);
    return;
  }
  if (
    e.key === 'Escape' &&
    !modal.open &&
    document.activeElement?.closest('#pg-inspector')
  ) {
    act('inspector').catch(errors);
    return;
  }
  if ((e.metaKey || e.ctrlKey) && e.altKey && e.code === 'Digit0') {
    e.preventDefault();
    if (!modal.open) act('inspector').catch(errors);
  }
  if ((e.metaKey || e.ctrlKey) && e.key === ',') {
    e.preventDefault();
    navigate('settings');
  }
  if (e.key === 'Escape' && document.body.classList.contains('menu-open')) {
    document.body.classList.remove('menu-open');
    document.querySelector('.mobilemenu').focus();
    document
      .querySelector('.mobilemenu')
      .setAttribute('aria-expanded', 'false');
  }
});
window.addEventListener('popstate', () =>
  navigate(location.hash.slice(1), false),
);
modal.addEventListener('click', (e) => {
  if (e.target === modal) {
    const r = modal.getBoundingClientRect();
    if (
      e.clientX < r.left ||
      e.clientX > r.right ||
      e.clientY < r.top ||
      e.clientY > r.bottom
    )
      dlg.close();
  }
});
window.addEventListener('evon-open-profiles', () => navigate('profiles'));
window.addEventListener('evon-model-setup', () => {
  s.reviewRequested = true;
  navigate('setup');
  sync(false).catch(errors);
});
async function start() {
  const hash = location.hash.slice(1),
    ticket = new URLSearchParams(hash).get('ticket');
  if (ticket) {
    history.replaceState(null, '', location.pathname);
    await api('session', 'POST', { ticket });
  }
  s.deepLink = Object.hasOwn(pages, hash) || hash === 'bot';
  if (s.deepLink) {
    s.page = hash;
    if (hash !== 'bot') s.serverPage = hash;
  }
  await sync();
  if (!s.deepLink || s.page === 'bot') {
    workspaceGuide.hidden = nativeMode
      ? !!s.settings.workspace_guide_seen
      : localStorage.getItem(guideKey) === 'seen';
  }
  if (s.page === 'profiles') await profiles.open(s, { api, render, notice });
  if (s.page === 'setup') await onboarding.open(s, { api, render, notice });
  profiles.monitor(s, { api, render, notice });
  setInterval(() => {
    if (!document.hidden) sync(false).catch(() => {});
  }, 5000);
}
pg.bind(s, { render, api, notice });
start().catch((e) => {
  main.innerHTML = String(
    html`${heading('Open your workspace', e.message)}
      <div class="card inset">
        <h2>Start a secure session</h2>
        <p class="sub">
          Launch EvonWork from Applications, or reopen a running web console
          with the CLI.
        </p>
        <pre>evoninfer open</pre>
      </div>`,
  );
});
