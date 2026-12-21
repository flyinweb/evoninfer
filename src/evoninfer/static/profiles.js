// Named configurations share one model owner and an independent download queue.
import { html, icon, btn, progress, number } from './ui.js';
import { gib, transfer, facts } from './transfer.js';
import { packages, packageKey } from './setup.js';

const scenes = [
  ['agent', 'chat', 'Everyday work', 'Ask questions, write and use tools.'],
  ['code', 'code', 'Coding agent', 'Make repeated edits in one project.'],
  ['repo', 'library', 'Read a codebase', 'Read long files before answering.'],
  ['light', 'memory', 'Lightweight', 'Leave more memory for other apps.'],
  ['parallel', 'server', 'Shared server', 'Serve up to four conversations.'],
];
const busy = (j) =>
  ['running', 'queued', 'pausing', 'cancelling'].includes(j.state);
const label = (x, c) =>
  packages(x.data).find((v) => v.key === packageKey(c))?.name ||
  c.weight_release ||
  c.variant;
const find = (x, id) => x.library.items.find((p) => p.id === id);
const title = (text) => html`<h1>${text}</h1>`;
const button = (text, action, id, kind = '') =>
  btn(text, 'profile-' + action, null, kind, id);
const back = () => button('All profiles', 'home', null, 'flat');
const jobLabel = (job) =>
  ({
    running: 'Preparing files',
    ready: 'Files ready',
    queued: 'Download queued',
    pausing: 'Pausing download',
    paused: 'Download paused',
    cancelling: 'Cancelling download',
    cancelled: 'Download cancelled',
    failed: 'File preparation failed',
  })[job.state] || 'Check download';
function downloads(x) {
  const jobs = x.library.downloads;
  if (!jobs.length) return '';
  return html`<section class="profile-downloads" aria-label="Downloads">
    <h2>Downloads</h2>
    <p class="sub">
      Files are checked before use. Downloads never switch the running profile.
    </p>
    ${jobs.map(
      (j) =>
        html`<article class="card inset">
          <div class="profile-line">
            <h3>${j.name}</h3>
            <strong>${jobLabel(j)}</strong>
          </div>
          <p>${j.detail}</p>
          ${transfer(j.transfer, j.workers, j.state)}
          <div class="actions">
            ${['running', 'queued'].includes(j.state) ? button('Pause', 'pause', j.id) : ''}
            ${['paused', 'failed'].includes(j.state) ? button('Resume', 'resume', j.id) : ''}
            ${['running', 'queued', 'paused'].includes(j.state) ? button('Cancel download', 'cancel', j.id, 'flat') : ''}
            ${['ready', 'failed', 'cancelled'].includes(j.state) ? button('Dismiss', 'dismiss', j.id, 'flat') : ''}
          </div>
        </article>`,
    )}
  </section>`;
}
function tips(x) {
  const examples = [
    [
      'chat',
      'Work with a folder',
      'Open Work, choose a folder and ask “Which files changed this week?”',
    ],
    [
      'trace',
      'Follow a model call',
      'Open Server → Request traces to inspect timing, cache reuse and output.',
    ],
    [
      'layers',
      'Keep a lighter setup',
      'Duplicate a profile and choose a smaller memory budget. Both can share installed weights.',
    ],
  ];
  const [glyph, name, text] = examples[x.tip || 0];
  return html`<aside class="profile-tips" aria-label="While you wait">
    ${icon(glyph)}
    <div>
      <small>While you wait · ${(x.tip || 0) + 1} / 3</small>
      <h3>${name}</h3>
      <span>${text}</span>
    </div>
    ${button(x.paused ? 'Play tips' : 'Pause tips', 'tips', null, 'flat')}
  </aside>`;
}
function summary(x, c, budget) {
  return facts([
    ['Weight package', label(x, c) + (c.draft ? ' + DFlash2' : '')],
    ['Engine limit', gib(budget)],
    ['Context', number(c.context) + ' tokens'],
    ['Conversations', c.slots],
  ]);
}
export function activity(u) {
  return facts([
    ...(Number.isFinite(u.memory_bytes)
      ? [['Engine memory', gib(u.memory_bytes)]]
      : []),
    ['Connections', number(u.open_connections)],
    ['In progress', number(u.generating)],
    ['Queued', number(u.queued)],
  ]);
}
function home(x, s) {
  const items = x.library.items,
    last = x.data.last_ready;
  const online = s.localSummary?.online;
  const current =
    online && last?.result?.runtime_id === s.localSummary?.runtime_id
      ? last
      : null;
  const active = current && find(x, current.profile_id);
  const jobs = x.library.downloads;
  return html`<div class="profile-line">
      ${title('Profiles')}
      <div class="actions">
        ${items.length > 1 ? button('Compare', 'compare') : ''}${items.length ? btn('New profile', 'profile-new', 'plus', 'primary') : ''}
      </div>
    </div>
    <p class="sub">
      One profile runs at a time. Keep working while other weights download.
    </p>
    ${
      online
        ? html`<section class="card inset profile-live">
            <div class="profile-line">
              <h2>${s.localSummary.profile_name || 'Local server'}</h2>
              <strong>● Running</strong>
            </div>
            ${current ? html`<p>${label(x, current.choice)} · ${number(current.choice.context)} tokens</p>` : ''}
            <div id="profile-activity">${activity(s.localSummary)}</div>
            <div class="actions">
              ${btn('Playground', 'navigate', 'code', '', 'playground')}${btn('Diagnostics', 'navigate', 'trace', 'flat', 'overview')}${s.localSummary.stop_supported ? btn('Stop server', 'stop-local', null, 'flat') : ''}
            </div>
          </section>`
        : ''
    }
    ${
      !items.length
        ? html`<section class="card inset profile-live">
            <h2>Set up Qwen on this Mac</h2>
            <p>
              Choose what you want to do. EvonWork checks your Mac and
              recommends weights, memory and a local engine.
            </p>
            ${button('Get started', 'new', null, 'primary')}
          </section>`
        : ''
    }
    <div class="profile-list">
      ${items.map((item) => {
        const j = jobs.find((j) => j.id === item.download);
        const running =
          active?.id === item.id &&
          Object.entries(item.choice).every(
            ([k, v]) => current.choice[k] === v,
          ) &&
          Object.keys(item.choice).length ===
            Object.keys(current.choice).length;
        const status = running
          ? 'Running'
          : j && j.state !== 'ready'
            ? jobLabel(j)
            : item.verified
              ? 'Verified'
              : item.prepared
                ? 'Files ready'
                : 'Saved';
        return html`<article class="card inset">
          <div class="profile-line">
            <h3>${item.name}</h3>
            <span>${status}</span>
          </div>
          <small
            >Qwen4-35B-A3B${item.id === x.library.default ? ' · Default' : ''}</small
          >
          ${summary(x, item.choice, item.budget)}
          <div class="actions">
            ${j && busy(j) ? button('View download', 'details') : running ? btn('Playground', 'navigate', null, '', 'playground') : button(!item.prepared ? 'Review setup' : online ? 'Review switch' : 'Review & start', 'launch', item.id, 'primary')}
            ${button('Edit', 'edit', item.id)}${button('Duplicate', 'duplicate', item.id, 'flat')}
          </div>
          <div class="actions">
            ${item.verified ? button(item.id === x.library.default ? 'Clear default' : 'Make default', 'default', item.id, 'flat') : ''}
            ${button('Delete', 'remove', item.id, 'flat')}
          </div>
          ${
            x.removing === item.id
              ? html`<div class="profile-confirm">
                  Remove this profile? Weight files, downloads and the current
                  engine will be kept.
                  <div class="actions">
                    ${button('Keep profile', 'home')}${button('Delete profile', 'delete', item.id)}
                  </div>
                </div>`
              : ''
          }
        </article>`;
      })}
    </div>
    <div id="profile-downloads">${downloads(x)}</div>
    <div id="profile-tips">${jobs.some(busy) ? tips(x) : ''}</div>
    ${
      items.length
        ? html`<details class="setup-detail">
            <summary>Model library · shared weights</summary>
            ${library(x)}
          </details>`
        : ''
    }`;
}
function library(x) {
  const groups = new Map();
  for (const p of x.library.items) {
    const key = JSON.stringify([
      packageKey(p.choice),
      p.choice.library,
      p.choice.source_folder,
    ]);
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(p);
  }
  return html`${[...groups.values()].map((group) => html`<p><strong>${label(x, group[0].choice)}</strong> · ${group.length} profile(s) · ${group.map((p) => p.name).join(', ')}</p>`)}
    <p class="sub">
      Profiles use the same files when their library and snapshot match.
      Removing a profile never deletes weights.
    </p>`;
}
function wizard(x) {
  const p = x.plan,
    c = p?.choice,
    stage = x.step;
  if (stage === 'compare')
    return html`${back()}${title('Compare profiles')}
      <div class="profile-list">
        ${x.library.items.map(
          (i) =>
            html`<section class="card inset">
              <h2>${i.name}</h2>
              ${summary(x, i.choice, i.budget)}
              <p>${i.choice.kernel} · ${i.use_case || 'Custom settings'}</p>
              <small
                >${i.verified ? 'Last local check · ' + number(i.verified.ttft_ms) + ' ms to first token · ' + gib(i.verified.peak_bytes) + ' peak' : 'No verified local run'}</small
              >
            </section>`,
        )}
      </div>`;
  if (stage === 'scene')
    return html`${back()}${title('What will you use this Mac for?')}
      <p class="sub">
        1 of 3 · Pick a starting point. You can change it later.
      </p>
      <div class="scene-options profile-scenes">
        ${scenes.filter(([key]) => key !== 'parallel' || (x.data.native && x.data.budget_bytes >= 48 * 2 ** 30)).map(([key, glyph, text, desc]) => html`<button data-action="profile-scene" data-id="${key}" aria-pressed="${x.scene === key}"><strong>${icon(glyph)}${text}${key === x.scene ? icon('check') : ''}</strong><span>${desc}</span></button>`)}
      </div>
      <div class="profile-example">
        <small>Try asking</small>
        <p>
          “${
            {
              agent:
                'Turn these meeting notes into a follow-up email with an owner for each action.',
              code: 'Fix the failing test, then check whether the same bug exists in the next file.',
              repo: 'Trace how a request gets from the API to the database.',
              light:
                'Summarize this note while I keep working in my other apps.',
              parallel:
                'Help me draft release notes while a teammate reviews their code.',
            }[x.scene]
          }”
        </p>
      </div>
      <div class="actions">
        ${button('Next', 'hardware', null, 'primary')}${btn('Advanced setup', 'navigate', null, 'flat', 'setup')}
      </div>`;
  const switching = stage === 'launch' && p.listening;
  const alternatives = packages(x.data);
  const custom =
    x.selection &&
    packageKey(c) !==
      (x.tier === 'light' ? 'GGUF UD-IQ1_S' : x.data.recommended);
  const hint = p.scenarios.find((row) => row.title === p.use_case)?.description;
  const room = x.data.host.ram_bytes - p.budget;
  const other = p.blocks.filter((_, i) => p.block_reasons[i] !== 7);
  const canSwitch =
    switching &&
    x.runtime &&
    x.runtime === x.data.last_ready?.result?.runtime_id;
  return html`${back()}${title(stage === 'hardware' ? 'Choose how to run Qwen' : stage === 'launch' ? (switching ? 'Switch profile' : 'Start profile') : 'Review your profile')}
    <p class="sub">
      ${stage === 'hardware' ? '2 of 3 · ' : stage === 'review' ? '3 of 3 · ' : ''}${x.data.host.chip}
      · ${gib(x.data.host.ram_bytes)} unified memory · ${x.data.host.gpu_cores}
      GPU cores
    </p>
    <section class="card inset">
      ${
        stage === 'hardware'
          ? html`
              <div class="scene-options">
                ${[
                  [
                    'auto',
                    'Recommended',
                    'Balance speed and accuracy for this Mac.',
                  ],
                  [
                    'light',
                    'Lightweight',
                    'Keep more memory free for other apps. Answers may be less accurate.',
                  ],
                ]
                  .filter(
                    ([key]) =>
                      key !== 'light' ||
                      (x.data.paged && x.data.budget_bytes > 12 * 2 ** 30),
                  )
                  .map(
                    ([k, t, d]) =>
                      html`<button
                        aria-pressed="${!custom && x.tier === k}"
                        data-action="profile-tier"
                        data-id="${k}"
                      >
                        <strong
                          >${t}${!custom && x.tier === k ? icon('check') : ''}</strong
                        ><span>${d}</span>
                      </button>`,
                  )}
              </div>
              <p>
                ${custom || c.weight_release ? 'Custom package. Changing precision can affect answers and tool accuracy.' : hint || 'Your settings are based on available memory.'}
              </p>
              <details
                class="profile-details"
                ${custom || c.weight_release ? 'open' : ''}
              >
                <summary>Change model or weights</summary>
                <div class="setup-grid">
                  <label class="field"
                    >Model<select>
                      <option>Qwen4-35B-A3B</option>
                    </select></label
                  >
                  <label class="field"
                    >Weight package<select data-profile-field="package">
                      ${alternatives.map((v) => html`<option value="${v.key}" ${packageKey(c) === v.key ? 'selected' : ''}>${v.name} · ${gib(v.weight_bytes)}${v.release ? ' · Experimental' : ''}</option>`)}
                    </select></label
                  >
                </div>
              </details>
            `
          : html`<h2>${x.name}</h2>
              <p>Qwen4-35B-A3B · ${p.use_case || 'Custom settings'}</p>`
      }
      ${x.warning ? html`<p role="status" class="setup-note">${x.warning}</p>` : ''}
      ${
        stage === 'launch' && switching && !p.download
          ? html`<h3>Current profile</h3>
              ${canSwitch ? summary(x, x.data.last_ready.choice, x.data.last_ready.choice.total_mib ? x.data.last_ready.choice.total_mib * 2 ** 20 : x.data.budget_bytes) : html`<p>Stop the current server manually before switching. Its verified startup record is unavailable.</p>`}
              <h3>Selected profile</h3>`
          : ''
      }
      ${
        stage === 'launch'
          ? summary(x, c, p.budget)
          : facts([
              ['Weight package', label(x, c) + (c.draft ? ' + DFlash2' : '')],
              ['Download', gib(p.download)],
              ['Outside engine budget', gib(room)],
            ])
      }
      <div class="profile-memory">
        <div class="profile-line">
          <strong>${gib(p.budget)} engine limit</strong
          ><span>${gib(x.data.host.ram_bytes)} installed</span>
        </div>
        ${progress(p.budget, x.data.host.ram_bytes, 'Planned engine memory limit')}
      </div>
      <details class="profile-details">
        <summary>How this works</summary>
        <p>
          The bar shows the maximum budget, not live usage.
          ${p.paged ? 'Some weights stay on SSD and load as needed. Disk size can exceed the memory limit.' : 'The engine keeps model weights in unified memory.'}
        </p>
        ${facts([
          ['Context', number(c.context) + ' tokens'],
          ['Conversations', c.slots],
          ['Additional storage', gib(p.disk_needed)],
          ['Download limit', c.download_workers + ' connections'],
        ])}
        ${p.notes.map((n) => html`<p>${n}</p>`)}
      </details>
      ${p.download === 0 ? html`<p>Existing files will be checked before use.</p>` : ''}
      ${other.map((msg) => html`<p role="alert" class="setup-note">${msg}</p>`)}
      ${stage === 'hardware' ? html`<label class="field">Profile name<input id="profile-name" maxlength="64" value="${x.name}" /></label>` : ''}
      ${switching && canSwitch && !p.download ? html`<p>The server waits for requests to finish, then briefly goes offline. If startup fails, EvonWork will try to restore the previous profile.</p>` : ''}
      ${stage !== 'hardware' && !other.length && !p.download && (p.experimental || switching) && (!p.listening || canSwitch) ? html`<label class="checkbox-field"><input type="checkbox" id="profile-consent" /><span>I approve this local trial and its memory budget${switching ? ' and the service interruption' : ''}.</span></label>` : ''}
      ${stage !== 'hardware' && p.download && !p.listening ? html`<p>We’ll notify you after verification. Start the model when you’re ready.</p>` : stage !== 'hardware' && p.listening && p.download ? html`<p>The current server stays online. You’ll be notified when the files are ready. Switch manually.</p>` : ''}
      <div class="actions">
        ${
          stage === 'hardware'
            ? html`${button('Next', 'review', null, 'primary')}${button('Back', 'scene-back')}`
            : html` ${p.storage_ready && (p.download || other.length || (p.listening && stage !== 'launch')) ? button(p.download ? 'Save & download' : 'Save & verify files', 'prepare', null, p.download ? 'primary' : '') : ''}
              ${!p.download && !other.length && (!p.listening || canSwitch) ? button(switching ? 'Confirm switch' : stage === 'launch' ? 'Start profile' : 'Save & start', 'start', null, p.download ? '' : 'primary') : ''}
              ${stage !== 'launch' ? button('Save profile', 'save', null, p.listening && !p.download ? 'primary' : '') : ''}${button('Back', 'back')}`
        }
        ${button('Advanced', 'advanced', null, 'flat')}
      </div>
    </section>`;
}
export function page(s) {
  const x = s.profiles;
  if (!x) return html`<p role="status">Checking this Mac…</p>`;
  if (!x.data.local)
    return html`<h1>Profiles</h1>
      <p>Connect to this Mac to manage profiles.</p>
      ${btn('Connection settings', 'navigate', null, '', 'connection')}`;
  return html`<div class="profiles">
    ${x.step === 'home' ? home(x, s) : wizard(x)}
  </div>`;
}

let generation = 0;
export async function open(s, ux) {
  const id = ++generation;
  s.profiles = null;
  const data = await ux.api('setup');
  if (id !== generation || s.page !== 'profiles') return;
  s.profiles = {
    data,
    library: data.library_state,
    step: 'home',
    paused: matchMedia('(prefers-reduced-motion: reduce)').matches,
  };
  if (s.startGuide && data.local && !data.library_state.items.length)
    Object.assign(s.profiles, { step: 'scene', scene: 'agent' });
  s.startGuide = false;
  ux.render();
}
function readName(x) {
  const input = document.getElementById('profile-name');
  if (input) x.name = input.value.trim();
}
async function recommend(x, ux, selection) {
  const ticket = ++generation;
  x.selection = selection;
  const light = x.tier === 'light';
  const variant =
    selection?.variant || (light ? 'GGUF UD-IQ1_S' : x.data.recommended);
  const base = {
    variant,
    intent: 'serve',
    total_mib: light ? 12288 : x.data.budget_mib,
    ...(selection?.release ? { weight_release: selection.release } : {}),
  };
  let p = await ux.api('setup/review', 'POST', { ...base, workload: 'agent' });
  const scenesAvailable = p.scenarios.filter((a) => !a.unavailable);
  const task =
    x.scene === 'light'
      ? 'agent'
      : x.scene === 'code'
        ? scenesAvailable.some((a) => a.recipe.workload === 'edit')
          ? 'edit'
          : 'repo'
        : x.scene;
  const card = scenesAvailable.find((a) => a.recipe.workload === task);
  if (card && task !== 'agent')
    p = await ux.api('setup/review', 'POST', { ...base, ...card.recipe });
  if (ticket !== generation) return;
  x.warning = card
    ? ''
    : 'This package has no matching preset here. Review the fallback settings or choose a different package.';
  x.plan = p;
  x.step = 'hardware';
  ux.render();
}
export async function change(el, s, ux) {
  const x = s.profiles;
  readName(x);
  const selected = packages(x.data).find((row) => row.key === el.value);
  if (selected) {
    x.pending = true;
    try {
      await recommend(x, ux, selected);
    } catch (err) {
      ux.render();
      throw err;
    } finally {
      x.pending = false;
    }
  }
}
async function save(ux, action, name, plan, item) {
  return ux.api('setup/profiles', 'POST', {
    action,
    name,
    choice: plan.choice,
    token: plan.profile_token,
    approved: plan.download,
    id: item?.id,
    revision: item?.revision,
  });
}
function unique(x, base) {
  let n = 1,
    name = base;
  while (
    x.library.items.some((i) => i.name.toLowerCase() === name.toLowerCase())
  )
    name = base.slice(0, 59) + ' ' + ++n;
  return name;
}
export async function action(action, id, s, ux) {
  const op = action.slice('profile-'.length);
  if (op.startsWith('advanced-')) {
    const plan = s.setup.plan;
    await save(
      ux,
      op.slice(9),
      document.getElementById('advanced-name').value,
      plan,
      s.setup.edit,
    );
    ux.navigate('profiles');
    return;
  }
  const x = s.profiles;
  if (!x || x.pending) return;
  readName(x);
  const item = find(x, id);
  x.pending = true;
  try {
    if (op === 'scene-back') x.step = 'scene';
    else if (op === 'new') {
      Object.assign(x, {
        step: 'scene',
        scene: 'agent',
        previousScene: null,
        plan: null,
        item: null,
        warning: '',
        name: '',
      });
    } else if (op === 'scene') x.scene = id;
    else if (op === 'hardware' || op === 'tier') {
      if (op === 'hardware' && x.scene === x.previousScene && x.plan) {
        x.step = 'hardware';
        ux.render();
        return;
      }
      if (op === 'hardware') x.previousScene = x.scene;
      if (op === 'hardware')
        x.name = unique(x, scenes.find((a) => a[0] === x.scene)[2]);
      x.tier =
        id ||
        (x.scene === 'light' &&
        x.data.paged &&
        x.data.budget_bytes > 12 * 2 ** 30
          ? 'light'
          : 'auto');
      await recommend(x, ux);
      return;
    } else if (op === 'review') {
      if (!x.name) throw Error('Enter a profile name.');
      x.step = 'review';
    } else if (op === 'home' || op === 'back') {
      x.removing = null;
      x.step = op === 'back' && x.step === 'review' ? 'hardware' : 'home';
    } else if (op === 'compare') x.step = 'compare';
    else if (op === 'remove') x.removing = id;
    else if (op === 'tips') x.paused = !x.paused;
    else if (op === 'details') {
      document
        .getElementById('profile-downloads')
        ?.scrollIntoView({ block: 'start' });
      return;
    } else if (
      ['pause', 'resume', 'cancel', 'dismiss', 'default', 'delete'].includes(op)
    ) {
      const result = await ux.api('setup/profiles', 'POST', {
        action: op,
        id,
        revision: item?.revision,
      });
      x.library = result.library;
      x.removing = null;
    } else if (['edit', 'duplicate', 'advanced'].includes(op)) {
      s.profileEdit =
        op === 'advanced'
          ? { ...x.item, name: x.name, choice: x.plan.choice }
          : op === 'edit'
            ? item
            : {
                name: unique(x, item.name.slice(0, 57) + ' copy'),
                choice: item.choice,
              };
      ux.navigate('setup');
      return;
    } else if (op === 'launch') {
      const [p, local, data] = await Promise.all([
        ux.api('setup/review', 'POST', item.choice),
        ux.api('local-server'),
        ux.api('setup'),
      ]);
      Object.assign(x, {
        step: 'launch',
        plan: p,
        name: item.name,
        item,
        data,
        runtime: local.runtime_id,
        warning: '',
      });
    } else if (['save', 'prepare', 'start'].includes(op)) {
      const p = x.plan;
      const switchNow = op === 'start' && p.listening;
      const accepted =
        document.getElementById('profile-consent')?.checked || false;
      if (op === 'start' && (p.experimental || switchNow) && !accepted)
        throw Error('Confirm the trial and memory budget before starting.');
      let key = x.item?.id;
      if (!key || op !== 'start') {
        const result = await save(
          ux,
          op === 'prepare' ? 'prepare' : 'save',
          x.name,
          p,
          x.item,
        );
        x.library = result.library;
        key = result.saved;
        x.item = find(x, key);
      }
      if (op === 'start') {
        await ux.api('setup/start', 'POST', {
          choice: p.choice,
          token: p.token,
          confirmation: p.confirmation,
          profile_id: key,
          accept_trial: accepted,
          ...(switchNow ? { switch_runtime: x.runtime } : {}),
        });
        ux.navigate('setup');
        return;
      }
      x.step = 'home';
      ux.notice(
        op === 'prepare'
          ? 'Added to Downloads. We’ll notify you when the files are ready.'
          : 'Profile saved.',
      );
    }
    if (s.page === 'profiles' && s.profiles === x) {
      ux.render();
      if (
        ![
          'pause',
          'resume',
          'dismiss',
          'cancel',
          'remove',
          'delete',
          'default',
          'tips',
        ].includes(op)
      )
        document.querySelector('.profiles')?.scrollIntoView({ block: 'start' });
    }
  } finally {
    x.pending = false;
  }
}
export function monitor(s, ux) {
  let nextTip = 0,
    nextCheck = 0;
  const tick = async () => {
    try {
      const x = s.profiles;
      if (!s.settings || s.ws.url !== s.settings.local_endpoint) return;
      const active = x?.library?.downloads.some(busy);
      if (!active && Date.now() < nextCheck) return;
      nextCheck = Date.now() + 5000;
      const data = await ux.api('setup/profiles');
      for (const notice of data.notices || []) {
        const key = 'evon-files-' + notice.id;
        if (
          Date.now() / 1000 - notice.time > 86400 ||
          localStorage.getItem(key)
        )
          continue;
        localStorage.setItem(key, 'seen');
        ux.notice(notice.name + ' · Files verified. Open Profiles to switch.');
        window.webkit?.messageHandlers?.evonFilesReady?.postMessage(notice.id);
      }
      if (!x || x !== s.profiles || x.pending || !x.library) return;
      const changed = JSON.stringify(data) !== JSON.stringify(x.library);
      const transitioned =
        x.library.downloads.map((j) => j.state).join() !==
        data.downloads.map((j) => j.state).join();
      x.library = data;
      if (s.page !== 'profiles' || x.step !== 'home') return;
      if (transitioned) ux.render();
      else if (changed) {
        const region = document.getElementById('profile-downloads');
        if (region) {
          const focused = region.contains(document.activeElement)
            ? document.activeElement.dataset
            : null;
          region.innerHTML = String(downloads(x));
          if (focused)
            Array.from(region.querySelectorAll('button'))
              .find(
                (b) =>
                  b.dataset.action === focused.action &&
                  b.dataset.id === focused.id,
              )
              ?.focus({ preventScroll: true });
        }
      }
      if (active && !x.paused && Date.now() > nextTip) {
        nextTip = Date.now() + 9000;
        x.tip = ((x.tip || 0) + 1) % 3;
        const region = document.getElementById('profile-tips');
        if (region && !region.contains(document.activeElement))
          region.innerHTML = String(tips(x));
      }
    } catch {
      /* A sleeping Mac or an offline host will be rechecked. */
    } finally {
      setTimeout(tick, 1000);
    }
  };
  tick();
}
