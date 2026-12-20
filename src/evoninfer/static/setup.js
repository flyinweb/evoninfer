import { download, label } from './reports.js';
import { html, icon, btn, number, progress } from './ui.js';

import { gib, transfer } from './transfer.js';
const intents = {
  serve: 'Prepare and start',
  download: 'Download files only',
  verify: 'Test running engine',
};
let sequence = 0,
  poll;
function metric(label, value, hint) {
  return html`<div>
    <small>${label}</small
    ><strong>${value}</strong>${hint ? html`<span>${hint}</span>` : ''}
  </div>`;
}
function field(label, name, choices, value) {
  return html`<label class="field"
    >${label}<select name="${name}" form="setup-options">
      ${Object.entries(choices).map(([key, text]) => html`<option value="${key}" ${key === value ? 'selected' : ''}>${text}</option>`)}
    </select></label
  >`;
}
function messages(p) {
  return html`${p.notes.map((msg) => html`<p class="setup-note">${msg}</p>`)}`;
}
const lowMemory = 'GGUF UD-IQ1_S';
function isPaged(o, variant) {
  return o.paged && (o.paged_variants || [lowMemory]).includes(variant);
}
function canDraft(o, c) {
  return (
    c.variant === 'MLX Q4' ||
    (isPaged(o, c.variant) &&
      c.variant === 'GGUF UD-IQ2_XXS' &&
      o.sparse_rows &&
      o.paged_metal &&
      c.kernel !== 'cpu' &&
      !c.kernel.startsWith('iq2-'))
  );
}
function kernels(o, variant, release) {
  if (isPaged(o, variant)) {
    if (!o.paged_metal) return { auto: 'Automatic · disk-backed CPU' };
    return {
      auto: o.sparse_rows
        ? 'Automatic · Metal + Splash SSD cache'
        : 'Automatic · Metal + SSD',
      ...(variant === lowMemory && o.sparse_rows && o.reader_features?.prefill
        ? {
            standard: 'Standard · no disk prefix reuse',
            ...(o.reader_features.compact
              ? { compact: 'Compact · agent prefill' }
              : {}),
          }
        : {}),
      ...(o.sparse_rows && variant !== lowMemory
        ? {
            'iq2-cold-32k': '32K · large first request',
            'iq2-32k': '32K · small batches',
          }
        : {}),
      ...(o.sparse_rows &&
      variant === lowMemory &&
      o.reader_features?.prefill &&
      o.reader_features?.compact
        ? {
            'cold-32k': '32K · large first request',
            'branch-32k': '32K · repeated edits',
          }
        : {}),
      ...(!release &&
      variant === lowMemory &&
      o.sparse_rows &&
      o.reader_features?.feedback
        ? { recirculation: 'Recirculation · experimental' }
        : {}),
      ...(!release && variant === lowMemory
        ? { cpu: 'CPU only · disk-backed' }
        : {}),
    };
  }
  if (variant !== 'MLX Q4') return { auto: 'Download only' };
  return {
    auto: 'Automatic · standard Q4 Metal',
    standard: 'Standard Q4 Metal',
    ...Object.fromEntries(
      Object.entries(o.kernels).map(([id, k]) => [id, k.label]),
    ),
  };
}
function readiness(p, o) {
  if (!p) return html`<p role="status">Checking this Mac…</p>`;
  const blocked = p.blocks.length > 0;
  const serving = p.choice.intent === 'serve';
  const score = p.tool_reference;
  const title = blocked
    ? serving
      ? 'Cannot start this configuration'
      : 'Action needed'
    : serving
      ? 'Ready to prepare and test on this Mac'
      : p.choice.intent === 'download'
        ? 'Download only · files stay on this Mac'
        : 'Ready to test the running server';
  return html`<div
    class="setup-readiness ${blocked ? 'blocked' : ''}"
    role="status"
  >
    <strong>${title}</strong>
    ${serving ? html`<span>${gib(o.host.ram_bytes)} installed · ${gib(p.budget)} engine limit · ${gib(o.host.ram_bytes - p.budget)} for macOS and apps</span>` : ''}
    ${p.choice.kernel === 'recirculation' ? html`<p>Experimental · Two passes per token. Slower replies, no disk prefix reuse and no proven quality gain. Choose Automatic to switch back.</p>` : ''}
    ${p.prefill?.compact ? html`<p>Compact prefill · Joined prompt tails · ${p.prefill.persist ? 'Private disk prefix reuse on' : 'Disk prefix reuse off'}. Repeated tasks can skip matching instructions and tool definitions.</p>` : ''}
    ${p.prefill?.join_tail && !p.prefill.compact ? html`<p>Joined prompt tails only. This reader lacks compact prefill.</p>` : ''}
    ${p.blocks.map((msg, i) => html`<p>${msg} <code>${p.block_codes?.[i]}</code></p>`)}
    ${
      score
        ? html`<p>
            <strong
              >${score.delta < -5 ? 'Tool accuracy warning' : 'Tool accuracy reference'}</strong
            >
            · ${score.passed}/${score.count} on ${score.chip} (${score.ram}
            GiB), source build.
            ${
              score.variant === 'MLX Q4' && !score.draft
                ? 'Target-only Q4 is the control.'
                : html`Change vs Q4 (${score.q4}/${score.count}) ·
                  ${score.delta > 0 ? '+' : ''}${score.delta} percentage points.
                  Newly missed ${score.regressions}, recovered
                  ${score.recoveries}.`
            }
            ${score.delta < -5 ? 'Compare IQ1_S on your own tools before choosing.' : ''}
          </p>`
        : ''
    }
    ${serving && p.paged && !blocked ? html`<p>${p.kernel} · One conversation. Qwen4 reads selected weights from SSD. Lower precision can affect tool accuracy. Setup verifies a streamed answer and a tool call before saving this engine.</p>` : ''}
  </div>`;
}
function estimate(p) {
  if (p.choice.intent === 'verify')
    return html`<p>
      Run a streamed response and a read-only tool fixture through
      <code>${p.endpoint}</code>. The current engine supplies its active
      configuration.
    </p>`;
  const saved = p.snapshots.reduce(
    (n, snapshot) =>
      n + snapshot.files.reduce((total, f) => total + f.partial, 0),
    0,
  );
  return html`<div class="setup-stats">
    ${metric('Model download', gib(p.download), `${saved ? gib(saved) + ' saved · ' : ''}Up to ${p.choice.download_workers} connections`)}
    ${metric('Additional model storage', gib(p.disk_needed), 'At installation')}
    ${metric('Weight files on disk', gib(p.weights), p.paged ? 'Read on demand from SSD' : p.choice.draft ? 'Target and DFlash2' : 'Target only')}
    ${p.choice.intent === 'serve' ? metric('Engine memory limit', gib(p.budget), p.paged ? 'Worker and API combined' : p.headroom < 0 ? gib(-p.headroom) + ' short for the weights alone' : gib(p.headroom) + ' after weight files') : ''}
  </div>`;
}
// The signed catalog identifies a release independently of its reader.
// Keep the composite menu key out of the setup API and saved choices.
export function packages(o) {
  return o.variants.flatMap((v) => {
    const stock = { ...v, key: v.name, variant: v.name };
    if (v.name !== lowMemory) return [stock];
    return [
      stock,
      ...(o.weight_updates?.weights || [])
        .filter((w) => w.compatible)
        .map((w) => ({
          ...stock,
          key: 'release:' + w.id,
          release: w.id,
          name: w.name,
          weight_bytes: w.files.reduce((sum, f) => sum + f.bytes, 0),
        })),
    ];
  });
}
export function packageKey(c) {
  return c.weight_release ? 'release:' + c.weight_release : c.variant;
}
function packageName(x, c) {
  return c.weight_release ? weightName(x, c.weight_release) : c.variant;
}
function packageFields(x, rows) {
  const c = x.choice;
  const model = x.data.model;
  const choices = Object.fromEntries(
    rows.map((v) => [
      v.key,
      v.name +
        ' · ' +
        gib(v.weight_bytes) +
        (v.release
          ? ' · Experimental'
          : v.variant === lowMemory
            ? ' · Original'
            : ''),
    ]),
  );
  if (c.weight_release && !choices[packageKey(c)])
    choices[packageKey(c)] = packageName(x, c) + ' · Unavailable';
  return html`<div class="setup-grid setup-selection">
      ${
        c.intent === 'verify'
          ? ''
          : html`${field('Model', 'model', { [model]: 'Qwen4-35B-A3B' }, model)}
            ${field('Weight package', 'variant', choices, packageKey(c))}`
      }
      ${field('Setup action', 'intent', intents, c.intent)}
    </div>
    ${x.sceneNotice ? html`<p role="status" class="setup-note">${x.sceneNotice}</p>` : ''}`;
}
function variants(o, c, rows) {
  return html`<details class="setup-detail">
    <summary>Compare all ${rows.length} weight packages</summary>
    <div class="table-scroll">
      <table>
        <thead>
          <tr>
            <th>Package</th>
            <th>Files</th>
            <th>Reader</th>
            <th>Availability</th>
          </tr>
        </thead>
        <tbody>
          ${rows.map(
            (v) =>
              html`<tr
                class="${v.key === packageKey(c) ? 'setup-selected' : ''}"
              >
                <td>${v.name}${v.release ? ' · Experimental' : ''}</td>
                <td>${gib(v.weight_bytes)}</td>
                <td>${v.reader}</td>
                <td>
                  ${v.release ? (isPaged(o, v.variant) && o.sparse_rows && o.paged_metal ? 'Local · Metal + SSD' : 'Download only') : isPaged(o, v.variant) ? (o.paged_metal ? 'Local · Metal + SSD' : 'Local · disk-backed CPU') : v.status === 'release' && o.native ? 'Local · Q4 Metal' : 'Download only'}
                </td>
              </tr>`,
          )}
        </tbody>
      </table>
    </div>
  </details>`;
}
function files(p) {
  return p.snapshots.map(
    (snapshot) =>
      html`<details class="setup-detail">
        <summary>${snapshot.name} · ${snapshot.files.length} files</summary>
        <p>
          <a
            href="https://huggingface.co/${snapshot.repository}/tree/${snapshot.revision}"
            target="_blank"
            rel="noreferrer"
            >${snapshot.repository}</a
          ><br /><code>${snapshot.revision}</code>
        </p>
        <p>
          Model directory · ${gib(snapshot.free_bytes)} free on this volume<br /><code
            >${snapshot.directory}</code
          >
        </p>
        <div class="table-scroll">
          <table>
            <thead>
              <tr>
                <th>File</th>
                <th>Size</th>
                <th>Action</th>
              </tr>
            </thead>
            <tbody>
              ${snapshot.files.map(
                (f) =>
                  html`<tr>
                    <td>
                      <details>
                        <summary>${f.path}</summary>
                        <code>${f.digest}</code
                        >${f.source ? html`<br /><code>${f.source}</code>` : ''}
                      </details>
                    </td>
                    <td>${gib(f.size)}</td>
                    <td>
                      ${f.copy ? 'Verify and link or copy' : f.verified ? 'Verified locally' : f.source ? 'Verify existing file' : f.partial ? 'Resume download' : 'Download'}
                    </td>
                  </tr>`,
              )}
            </tbody>
          </table>
        </div>
      </details>`,
  );
}
function storageField(name, label, value, mac) {
  return html`<div class="setup-storage">
    <label class="field"
      >${label}<input
        type="text"
        name="${name}"
        value="${value || ''}"
        placeholder="${name === 'library' ? 'Default model library' : 'Search configured locations'}"
        spellcheck="false"
        autocomplete="off" /></label
    >${mac ? btn('Choose folder…', 'setup-folder-' + name, null, '') : ''}
  </div>`;
}
function estimateContent(x) {
  const { choice: c, plan: p } = x;
  const suggested = p?.suggested || x.data;
  const fit = suggested.hardware_profile;
  const differs =
    Boolean(c.weight_release) ||
    c.variant !== suggested.recommended ||
    (fit &&
      (c.draft !== fit.draft ||
        c.context !== fit.context ||
        c.kernel !== 'auto' ||
        c.slots !== 1));
  return html`<h3>
      ${c.intent === 'verify' ? 'Verification' : 'Estimated resources'}
    </h3>
    ${
      c.intent !== 'verify'
        ? html`<p class="setup-recommend">
            <strong
              >${differs ? 'Hardware default' : 'Recommended'} ·
              ${suggested.recommended}</strong
            ><span>${suggested.reason}</span>
            ${
              fit
                ? html`<span
                      >${fit.engine} · ${number(fit.context)} tokens · 1
                      conversation</span
                    >
                    ${fit.device.family && fit.engine.startsWith('Metal') ? html`<span>Apple GPU family ${fit.device.family}${isPaged(x.data, fit.variant) ? ' · CPU dispatch: ' + fit.device.cpu : ''}</span>` : ''}
                    ${isPaged(x.data, fit.variant) ? html`<span>Lower precision can change tool choices and arguments. Verify on your own tasks.</span>` : ''}`
                : ''
            }
            ${differs ? btn('Use recommendation', 'setup-recommend', null, 'flat') : ''}
          </p>`
        : ''
    }
    ${p ? estimate(p) : html`<p role="status">${x.error || 'Calculating the selected configuration…'}</p>`}`;
}
function receipt(report) {
  return html`<div class="setup-report">
    <h3>Self-check · ${label(report)}</h3>
    <small
      >${report.mode} · ${new Date(report.created).toLocaleString()} ·
      ${report.selection?.variant || report.model}</small
    >
    ${report.measurements ? html`<p class="setup-note">First visible token · ${number(report.measurements.ttft_ms)} ms · ${report.measurements.tool_requests} tool-test requests · Peak ${gib(report.measurements.peak_bytes)}</p>` : ''}
    ${report.checks.map(
      (row) =>
        html`<div class="check-line" data-status="${row.status}">
          <strong>${row.name}</strong><b>${row.status}</b
          ><span>${row.message}</span>
        </div>`,
    )}
    <div class="actions">
      ${btn('View full report', 'report-open', 'selfcheck', '', report.id)}${btn('Export JSON', 'setup-export-' + report.id, null, 'flat')}
    </div>
  </div>`;
}

function diagnostics(x) {
  const t = x.tuning,
    reports = x.data.reports || [];
  return html`<div class="setup-health">
    <div class="actions">
      ${btn('Run preflight', 'setup-preflight', 'cpu', 'flat')}
      ${btn('Local tuning', 'setup-tune', 'settings', 'flat')}
      ${reports.length ? btn('Reports (' + reports.length + ')', 'report-open', 'selfcheck', 'flat') : ''}
    </div>
    ${
      x.showReports && reports.length
        ? html`<p class="setup-note">
              Saved on this Mac. The last ten reports exclude paths, prompts and
              keys.
            </p>
            ${receipt(reports[0])}
            <p class="setup-note">
              For a live check, select Test running engine under Setup action
              and confirm the review.
            </p>`
        : ''
    }
    ${
      t
        ? html`<h3>Local tuning · ${t.enabled ? 'Learning' : 'Off'}</h3>
            <p>${t.reason}</p>
            <div class="actions">
              ${btn(t.enabled ? 'Freeze tuning' : 'Enable tuning', t.enabled ? 'setup-policy-freeze' : 'setup-policy-enable')}
              ${btn('Reset evidence', 'setup-policy-reset', null, 'flat')}
              ${btn('Refresh', 'setup-tune', null, 'flat')}
            </div>
            <p class="setup-note">
              Calibrate the running engine twice per profile. Each run uses the
              full suite with reasoning off. Review a profile to fill the form
              before starting a different engine.
            </p>
            <div class="actions">
              ${['agent-tools', 'long-iteration', 'gsm8k'].map((k) => btn(k, 'setup-policy-' + k, null, t.suite === k ? 'primary' : 'flat'))}
            </div>
            ${t.enabled ? btn('Calibrate current engine · ' + t.suite, 'setup-calibrate', 'runs') : ''}
            ${t.options.map((item, i) => {
              const r = item.recipe;
              const label = [
                r.variant,
                r.draft ? 'DFlash2' : 'Target only',
                r.kernel === 'cpu' ? 'CPU' : '',
                r.prompt_batch ? r.prompt_batch + '-token microbatch' : '',
                r.prefix_first_tokens
                  ? r.prefix_first_tokens + '-token checkpoint'
                  : '',
                r.agent_profile === 'throughput' ? 'Throughput' : '',
              ]
                .filter(Boolean)
                .join(' · ');
              return html`<div class="check-line">
                <strong
                  >${i === 0 ? 'Hardware baseline' : t.winner === i ? 'Recommended' : 'Candidate'}</strong
                >
                <span
                  >${label} · ${item.repeats}/2 clean
                  runs${item.median_ms ? ' · Median total ' + number(item.median_ms) + ' ms · P95 ' + number(item.p95_ms) + ' ms' : ''}</span
                >
                ${btn('Review profile', 'setup-apply-' + i, null, t.winner === i ? 'primary' : 'flat')}
              </div>`;
            })} `
        : ''
    }
  </div>`;
}

const sceneIcons = {
  agent: 'chat',
  repo: 'search',
  edit: 'code',
  long: 'long',
  parallel: 'server',
};

function scenarioPicker(x, reviewOnly = false) {
  const p = x.plan,
    c = p?.choice || x.choice;
  const cards =
    p?.scenarios || (c.variant === x.scenarioVariant ? x.scenarios : []);
  if (c.intent !== 'serve' || !cards?.length) return '';
  const selected = cards.find((card) =>
    p
      ? card.title === p.use_case
      : card.recipe.workload === c.workload && !x.error,
  );
  const reference = p && !p.admission_blocks?.length && selected?.reference;
  return html`<section class="setup-scenes" aria-label="Use case">
    ${
      reviewOnly
        ? ''
        : html`<h3>What will you use this Mac for?</h3>
            <div
              class="scene-options"
              role="group"
              aria-label="Choose a use case"
            >
              ${cards.map(
                (card) =>
                  html`<button
                    type="button"
                    data-action="setup-scene-${card.recipe.workload}"
                    aria-pressed="${selected === card}"
                    ${card.unavailable ? 'disabled' : ''}
                  >
                    <strong
                      >${icon(sceneIcons[card.recipe.workload])}${card.title}${
                        selected === card ? icon('check') : ''
                      }</strong
                    >
                    <span>${card.unavailable || card.task}</span>
                  </button>`,
              )}
            </div>`
    }
    <div class="scene-detail" aria-live="polite">
      <div>
        <strong
          >${
            reviewOnly
              ? selected?.title || 'Custom settings'
              : selected
                ? 'Example'
                : 'Custom settings'
          }</strong
        >
        <p>
          ${
            selected
              ? '“' + selected.example + '”'
              : 'Choose a use case to restore its settings. Your weights, folders and memory budget stay the same.'
          }
        </p>
        <small
          >${packageName(x, c)} · ${number(c.context)} tokens · ${c.slots}
          ${c.slots === 1 ? 'conversation' : 'conversations'}${
            c.draft ? ' · DFlash2' : ''
          }${c.kernel?.endsWith('-32k') ? ' · Experimental' : ''}</small
        >
      </div>
      <div>
        <strong>What to expect</strong>
        ${selected ? html`<p>${selected.description}</p>` : ''}
        ${
          !p
            ? ''
            : reference
              ? html`<p class="scene-result">${reference}</p>
                  <small
                    >M2 Max · 96 GiB · ${selected.reference_gib} GiB engine
                    limit · Dec 2026 source build. Speed on this Mac may
                    differ.</small
                  >`
              : html`<small
                  >${
                    p.admission_blocks?.length
                      ? 'Resolve the setup issues below before testing.'
                      : 'No matching timing. Use Local tuning to test on this Mac.'
                  }</small
                >`
        }
      </div>
    </div>
  </section>`;
}

function weightName(x, id) {
  return x.data.weight_updates?.weights.find((w) => w.id === id)?.name || id;
}

function modelUpdates(x) {
  const u = x.data.weight_updates;
  if (!u) return '';
  const c = x.choice;
  const choices = u.weights.filter((w) => w.compatible);
  const selected = choices.find((w) => w.id === c.weight_release);
  const active = x.data.last_ready?.choice?.weight_release;
  const eligible =
    c.variant === lowMemory &&
    !c.weight_release &&
    c.intent !== 'verify' &&
    choices[0]?.delta;
  return html`<section class="weight-channel">
    <div>
      <h3>Model releases</h3>
      <p class="sub">
        ${u.error || 'Signed index ' + u.serial + ' · ' + u.reader}
        ${active ? ' · Last verified ' + weightName(x, active) : ''}
      </p>
    </div>
    ${selected ? html`<p>IQ1_S expert refit · ${selected.id} · ${gib(selected.files.reduce((sum, f) => sum + f.bytes, 0))} on disk. Metal with SSD-backed rows. No performance guarantee. To switch back, choose GGUF UD-IQ1_S (Original) and run setup again.</p>` : eligible ? html`<p>Original is the default. Existing IQ1_S files can reduce the refit download to ${gib(choices[0]?.delta?.bytes)}. Your original files stay in place.</p>` : ''}
    ${u.weights.some((w) => !w.compatible) ? html`<p>A newer model requires a compatible EvonWork update.</p>` : ''}
    <div class="actions">
      ${btn(x.checking ? 'Checking…' : 'Check model updates', 'setup-model-check', null, 'flat')}${btn(u.enabled ? 'Disable daily checks' : 'Enable daily checks', 'setup-model-toggle', null, 'flat')}
    </div>
    <small role="status"
      >${x.modelStatus || (u.checked ? 'Last verified ' + new Date(u.checked * 1000).toLocaleString() : 'No online check yet')}
      ·
      ${u.enabled ? 'Checks when you open setup, at most once a day.' : 'Automatic checks are off.'}
      Checks contact GitHub and never download model files.</small
    >
  </section>`;
}

function options(x) {
  const rows = packages(x.data);
  const o = x.data,
    c = x.choice,
    p = x.plan;
  return html`<section class="card inset setup-card">
    <div class="setup-title">
      <span class="setup-glyph">${icon('cpu')}</span>
      <div>
        <h2>${o.host.chip}</h2>
        <p>
          ${gib(o.host.ram_bytes)} unified memory ·
          ${o.host.gpu_cores ? o.host.gpu_cores + ' GPU cores · ' : ''}${o.host.os}
          · ${o.host.arch} · Memory pressure ${o.pressure}
        </p>
      </div>
    </div>
    <div class="setup-scenes-host">${scenarioPicker(x)}</div>
    ${packageFields(x, rows)}
    <div class="setup-readiness-host">${readiness(p, o)}</div>
    ${diagnostics(x)}
    <div class="setup-columns">
      <form id="setup-options">
        <h3>Configuration</h3>
        <div class="setup-grid">
          ${c.intent === 'verify' ? '' : field('Download connections', 'download_workers', Object.fromEntries(Array.from({ length: 8 }, (_, i) => [i + 1, i === 3 ? '4 (default)' : String(i + 1)])), String(c.download_workers ?? 4))}
          ${c.intent === 'verify' ? '' : html`<label class="checkbox-field"><input name="draft" type="checkbox" ${c.draft ? 'checked' : ''} ${canDraft(o, c) ? '' : 'disabled'} /><span>Include DFlash2 draft weights</span></label>`}
          ${
            c.intent === 'serve'
              ? html`${field('Inference kernel', 'kernel', kernels(o, c.variant, c.weight_release), c.kernel || 'auto')}
                  ${c.prompt_batch ? html`<p>Prompt microbatch · ${c.prompt_batch} tokens</p>` : ''}
                  ${c.prefix_first_tokens ? html`<p>First prefix checkpoint · ${c.prefix_first_tokens} tokens</p>` : ''}
                  ${c.draft && c.variant === 'MLX Q4' ? field('Agent profile', 'agent_profile', { default: 'Standard', throughput: 'Agent throughput · verified proposals' }, c.agent_profile || 'default') : ''}
                  <label class="field"
                    >Context window (tokens)<input
                      name="context"
                      type="number"
                      min="128"
                      max="1048576"
                      value="${c.context}"
                  /></label>
                  <label class="field"
                    >Concurrent conversations<input
                      name="slots"
                      type="number"
                      min="1"
                      max="8"
                      value="${c.slots}"
                  /></label>
                  <label class="field"
                    >Engine budget (MiB)<input
                      name="total_mib"
                      type="number"
                      min="0"
                      max="${Math.floor(o.host.ram_bytes / 2 ** 20)}"
                      value="${c.total_mib}"
                    /><small>Zero uses 75% of physical memory.</small></label
                  >`
              : ''
          }
        </div>
        ${
          c.intent === 'verify'
            ? ''
            : html`<details class="setup-detail" ${x.storageOpen ? 'open' : ''}>
                <summary>Model storage and existing weights</summary>
                ${storageField('library', 'Install library', c.library, o.host.os.startsWith('macOS '))}
                ${storageField('source_folder', 'Reuse weights from', c.source_folder, o.host.os.startsWith('macOS '))}
                <p class="setup-note">
                  An explicit install library receives its own evoninfer-models
                  folder. A complete source snapshot can be used in place with
                  the default library.
                </p>
              </details>`
        }
        ${modelUpdates(x)}
      </form>
      <section class="setup-summary" aria-label="Configuration estimate">
        ${estimateContent(x)}
      </section>
    </div>
    ${variants(o, c, rows)}
    <div class="actions">
      <button
        type="button"
        class="btn primary"
        data-action="setup-review"
        ${!p ? 'disabled' : ''}
      >
        Review configuration ${icon('arrow')}</button
      ><button
        type="button"
        class="btn"
        data-action="setup-download"
        ${p?.download_available && p.blocks.length ? '' : 'hidden'}
      >
        Switch to download only
      </button>
      ${btn('Connection settings', 'navigate', null, 'flat', 'connection')}
    </div>
  </section>`;
}
function review(x) {
  const p = x.plan,
    c = p.choice,
    o = x.data;
  return html`<section class="card inset setup-card">
    <h2>
      ${c.intent === 'verify' ? 'Verify the running engine' : packageName(x, c) + (c.draft ? ' + DFlash2' : '')}
    </h2>
    <p class="sub">
      ${c.intent === 'verify' ? '' : 'Qwen4-35B-A3B · '}${intents[c.intent]}
    </p>
    ${c.weight_release ? html`<p class="setup-note">${weightName(x, c.weight_release)} · ${c.weight_release} · ${p.snapshots[0].mode === 'delta' ? 'Incremental reconstruction from IQ1_S' : 'Verified two-file layout'} · Hugging Face (flyinweb/evoninfer-weights) with GitHub fallback (memorylake-ai/evoninfer-weights). SHA-256 checked before use.</p>` : ''}
    ${c.prompt_batch ? html`<p>Prompt microbatch · ${c.prompt_batch} tokens</p>` : ''}
    ${c.prefix_first_tokens ? html`<p>First prefix checkpoint · ${c.prefix_first_tokens} tokens</p>` : ''}
    ${scenarioPicker(x, true)} ${readiness(p, o)} ${estimate(p)}
    ${
      c.intent === 'serve'
        ? html`<dl class="setup-facts">
            <div>
              <dt>Kernel</dt>
              <dd>${p.kernel}</dd>
            </div>
            <div>
              <dt>Agent profile</dt>
              <dd>
                ${c.agent_profile === 'throughput' ? 'Agent throughput · target-verified proposals' : 'Standard'}
              </dd>
            </div>
            <div>
              <dt>Context and concurrency</dt>
              <dd>${number(c.context)} tokens · ${c.slots} conversation(s)</dd>
            </div>
            <div>
              <dt>Full-model evidence</dt>
              <dd>
                ${p.peak ? gib(p.peak) + ' historical peak on the 96 GiB M2 Max at 16,384 tokens / up to eight slots' : 'Pending for this configuration'}
              </dd>
            </div>
            <div>
              <dt>Runtime</dt>
              <dd>
                ${o.runtime_dependencies ? 'The included launcher prepares locked Python dependencies. First use may download runtime files in addition to the model.' : 'The inference runtime is already installed.'}
                The engine started here closes with EvonWork.
              </dd>
            </div>
          </dl>`
        : ''
    }
    ${c.intent === 'serve' && !p.paged && !p.blocks.length ? html`<p class="setup-note">Disk prefix cache growth limit · ${gib(p.prefix_disk_bytes)}. This allowance is separate from the installation size.</p>` : ''}
    ${messages(p)}${files(p)}
    ${
      c.intent !== 'verify'
        ? html`<div class="profile-save">
            <label class="field"
              >Profile name<input
                id="advanced-name"
                maxlength="64"
                value="${x.edit?.name || p.use_case || packageName(x, c)}"
            /></label>
            <div class="actions">
              ${btn('Save profile', 'profile-advanced-save', null, '')}
              ${p.storage_ready ? btn(p.download ? 'Save & download' : 'Save & verify files', 'profile-advanced-prepare', null, '') : ''}
            </div>
            <small
              >Saving or downloading keeps your current server running.</small
            >
          </div>`
        : ''
    }
    ${p.experimental && !p.blocks.length ? html`<label class="checkbox-field"><input id="setup-trial" type="checkbox" />Run this experimental local configuration with the selected budget.</label>` : ''}
    <div class="actions">
      ${btn('Back to choices', 'setup-back', null, '')}${
        c.intent === 'serve' && p.blocks.length
          ? html`${p.download_available ? btn('Review download only', 'setup-download', null, 'primary') : ''}${btn('Connection settings', 'navigate', null, 'flat', 'connection')}`
          : html`<button
              class="btn primary"
              data-action="setup-confirm"
              ${p.blocks.length || x.pending ? 'disabled' : ''}
            >
              ${c.intent === 'verify' ? 'Run verification' : c.intent === 'serve' ? (p.download ? 'Download and start' : 'Use existing weights and start') : p.download ? 'Download ' + gib(p.download) : 'Verify existing files'}
            </button>`
      }
    </div>
  </section>`;
}
function jobView(x) {
  const j = x.job,
    resumable = j.state === 'paused' && j.choice.intent !== 'verify',
    r = j.result;
  return html`<section
    class="card inset setup-card"
    aria-label="Setup progress"
  >
    <div class="setup-title">
      <span class="setup-glyph"
        >${icon(j.state === 'ready' ? 'check' : 'layers')}</span
      >
      <div>
        <h2>${j.stage}</h2>
        <p>
          ${intents[j.choice.intent]} ·
          ${j.choice.intent === 'verify' ? 'Current engine' : packageName(x, j.choice)}
        </p>
      </div>
    </div>
    <div role="status">
      <p>${j.detail}</p>
      ${j.transfer?.files?.length && !r ? transfer(j.transfer, j.choice.download_workers, j.state) : j.total ? html`${progress(j.completed, j.total, 'Selected file progress')}<small>${gib(j.completed)} of ${gib(j.total)} processed</small>` : ''}
    </div>
    ${
      r
        ? html`<div class="setup-stats">
              ${metric('First visible token', number(r.ttft_ms) + ' ms', 'Short streaming check')}${metric('Agent fixture', r.agent, number(r.tool_requests) + ' API calls')}${metric('Accounted peak', gib(r.peak_bytes), 'Engine lifetime')}
            </div>
            <p>First response · <strong>${r.text}</strong></p>
            ${html`<p>Active kernel · ${r.kernel || 'Unreported by this engine'}</p>`}
            ${r.profile?.context ? html`<p>Active configuration · ${number(r.profile.context)} tokens · ${r.profile.slots} conversation(s) · DFlash2 ${typeof r.profile.dflash === 'boolean' ? (r.profile.dflash ? 'on' : 'off') : 'unreported'}</p>` : ''}`
        : ''
    }
    ${j.selfcheck ? receipt(j.selfcheck) : ''}
    ${j.report_unavailable ? html`<p role="alert">Report unavailable. Run a new self-check.</p>` : ''}
    <div class="actions">
      ${j.state === 'running' ? btn(x.pausing ? 'Pause requested' : 'Pause setup', 'setup-pause', null, '') : btn(j.state === 'ready' ? 'Review choices' : resumable ? 'Resume download…' : 'Review and retry', resumable ? 'setup-resume' : 'setup-back', null, '')}
      ${j.state === 'ready' && r ? btn('Open Playground', 'setup-playground', 'arrow', 'primary') : ''}
    </div>
  </section>`;
}
export function page(s) {
  const x = s.setup || {},
    step = x.step || 'choose';
  const heading = html`<div class="setup-heading">
    <h1>Model setup</h1>
    <p class="sub">Choose a use case, model and weight package.</p>
  </div>`;
  if (!x.data)
    return html`${heading}
      <p role="status">
        ${x.error || 'Checking this Mac and the local model library…'}
      </p>`;
  if (!x.data.local)
    return html`${heading}
      <section class="card inset">
        <h2>Connected to a different engine</h2>
        <p>Choose this Mac’s local endpoint to manage its files and runtime.</p>
        ${btn('Set up this Mac', 'setup-local', 'cpu', 'primary')}
        ${btn('Open connection', 'navigate', 'plug', '', 'connection')}
      </section>`;
  return html`${heading}
    <nav class="setup-steps" aria-label="Setup stages">
      ${[
        ['choose', 'Choose'],
        ['review', 'Review'],
        ['progress', 'Prepare & verify'],
      ].map(
        ([id, label]) =>
          html`<span aria-current="${step === id ? 'step' : 'false'}"
            >${label}</span
          >`,
      )}
    </nav>
    ${step === 'review' && x.plan ? review(x) : step === 'progress' && x.job ? jobView(x) : options(x)}`;
}
function paint(s, ux) {
  if (s.page === 'setup') ux.render();
}
function paintEstimate(x) {
  const card = document.getElementById('setup-options')?.closest('.setup-card');
  if (!card) return;
  if (!x.tuning && !x.showReports)
    card.querySelector('.setup-health').outerHTML = String(diagnostics(x));
  card.querySelector('.setup-scenes-host').innerHTML = String(
    scenarioPicker(x),
  );
  card.querySelector('.setup-readiness-host').innerHTML = String(
    readiness(x.plan, x.data),
  );
  card.querySelector('.setup-summary').innerHTML = String(estimateContent(x));
  card.querySelector('[data-action="setup-review"]').disabled = !x.plan;
  card.querySelector('[data-action="setup-download"]').hidden = !(
    x.plan?.download_available && x.plan.blocks.length
  );
}
async function price(s, ux, keepForm = false) {
  const x = s.setup,
    ticket = ++sequence;
  x.plan = null;
  x.error = '';
  if (keepForm) paintEstimate(x);
  try {
    const plan = await ux.api('setup/review', 'POST', x.choice);
    if (ticket !== sequence) return;
    x.plan = plan;
    x.scenarios = plan.scenarios;
    x.scenarioVariant = plan.choice.variant;
  } catch (e) {
    if (ticket === sequence) x.error = e.message;
  }
  if (ticket === sequence && s.page === 'setup') {
    if (keepForm) paintEstimate(x);
    else paint(s, ux);
  }
}
function watch(s, ux) {
  clearTimeout(poll);
  if (s.setup?.job?.state !== 'running') return;
  poll = setTimeout(async () => {
    try {
      const result = await ux.api('setup/job');
      if (result.job) s.setup.job = result.job;
      if (result.job?.diagnostic && result.job.choice.intent === 'serve')
        (s.localSummary ??= {}).startup = {
          state: 'failed',
          diagnostic: result.job.diagnostic,
        };
      if (result.job?.selfcheck) {
        const r = result.job.selfcheck;
        s.setup.data.reports = [
          r,
          ...(s.setup.data.reports || []).filter((old) => old.id !== r.id),
        ].slice(0, 10);
      }
      paint(s, ux);
    } catch (e) {
      ux.notice(e.message);
    }
    watch(s, ux);
  }, 900);
}
export async function open(s, ux) {
  const old = s.setup || {};
  const ticket = ++sequence;
  const data = await ux.api('setup');
  if (ticket !== sequence || s.page !== 'setup') return;
  if (!data.local) {
    s.setup = { data };
    paint(s, ux);
    return;
  }
  const edit = s.profileEdit;
  s.profileEdit = null;
  const review = s.reviewRequested;
  s.reviewRequested = false;
  const same = old.data?.endpoint === data.endpoint;
  const job = data.job;
  const saved = edit
    ? edit.choice
    : review
      ? data.saved_choice
      : same && old.choice
        ? old.choice
        : job?.state === 'running' || job?.state === 'paused'
          ? job.choice
          : data.last_ready?.choice || job?.choice;
  const selected = data.recommended;
  const choice = saved
    ? { ...saved }
    : {
        variant: selected,
        intent: s.d.online
          ? 'verify'
          : (data.native && selected === 'MLX Q4') ||
              (isPaged(data, selected) && data.budget_bytes >= 12 * 2 ** 30)
            ? 'serve'
            : 'download',
        draft: data.draft_recommended,
        kernel: 'auto',
        workload: 'agent',
        context: isPaged(data, selected)
          ? Math.min(16384, data.workloads.agent[0])
          : data.workloads.agent[0],
        slots: data.workloads.agent[1],
        total_mib: data.budget_mib,
      };
  s.setup = {
    data,
    choice,
    edit,
    job,
    step: edit
      ? 'choose'
      : job?.state === 'running' ||
          (!review && job && (!same || old.step === 'progress'))
        ? 'progress'
        : 'choose',
  };
  if (s.setup.step === 'choose') await price(s, ux);
  else paint(s, ux);
  watch(s, ux);
  if (
    data.weight_updates?.enabled &&
    Date.now() / 1000 - data.weight_updates.checked >= 86400
  ) {
    const state = s.setup;
    ux.api('setup/weights', 'POST', { check: 'automatic' })
      .then((result) => {
        if (s.setup !== state) return;
        state.data.weight_updates = result;
        if (
          state.step === 'choose' &&
          s.page === 'setup' &&
          document.activeElement.form?.id !== 'setup-options'
        )
          paint(s, ux);
      })
      .catch(() => {
        state.modelStatus = 'Offline · using the saved model index';
      });
  }
}
export async function update(s, ux, el) {
  const x = s.setup,
    c = x.choice,
    name = el.name;
  if (!name || name === 'model') return;
  const item =
    name === 'variant' && packages(x.data).find((v) => v.key === el.value);
  if (name === 'variant' && !item) return;
  const recipe = item && x.plan?.switch_recipes?.[item.variant];
  x.sceneNotice =
    item && x.plan?.use_case && !recipe
      ? 'This package does not support the selected use case on this Mac. Review the new settings below.'
      : '';
  x.tuning = null;
  x.showReports = false;
  if (name === 'variant' || name === 'intent') delete c.prefix_first_tokens;
  if (['variant', 'intent', 'kernel'].includes(name)) delete c.prompt_batch;
  x.storageOpen = Boolean(
    document.querySelector('#setup-options details[open]'),
  );
  c[name] =
    el.type === 'checkbox'
      ? el.checked
      : el.type === 'number' || name === 'download_workers'
        ? Number(el.value)
        : el.value;
  if (item) {
    c.variant = item.variant;
    if (item.release) c.weight_release = item.release;
    else delete c.weight_release;
  }
  if (c.intent === 'verify') delete c.weight_release;
  if (name === 'kernel') {
    const preset = x.scenarios?.find(
      (card) => card.recipe.kernel === c.kernel && c.kernel?.endsWith('-32k'),
    );
    if (preset) Object.assign(c, preset.recipe);
    else if (isPaged(x.data, c.variant) && c.context === 32768) {
      c.context = 16384;
      c.workload = 'agent';
    }
  }
  if (name === 'intent' && c.intent !== 'serve') {
    c.kernel = 'auto';
    c.workload = 'agent';
  }
  if (name === 'variant') {
    c.workload = 'agent';
    c.draft = false;
    c.kernel = 'auto';
  }
  if (['variant', 'intent'].includes(name) && isPaged(x.data, c.variant)) {
    c.slots = 1;
    c.context = Math.min(c.context, 16384);
  }
  if (recipe) Object.assign(c, recipe);
  if (!canDraft(x.data, c)) c.draft = false;
  // Apply dependent fields immediately. A later estimate may arrive after the
  // operator has tabbed away, started typing or pressed Space on a checkbox.
  if (!c.draft || c.variant !== 'MLX Q4' || c.intent !== 'serve')
    c.agent_profile = 'default';
  if (
    ['intent', 'variant', 'draft', 'kernel', 'weight_release'].includes(name)
  ) {
    const focused = document.activeElement === el;
    x.plan = null;
    paint(s, ux);
    if (focused)
      document
        .getElementById('setup-options')
        ?.elements.namedItem(name)
        ?.focus({ preventScroll: true });
  }
  await price(s, ux, true);
}
export async function action(id, s, ux) {
  const x = s.setup;
  if (id === 'setup-model-check' || id === 'setup-model-toggle') {
    if (x.checking) return;
    x.checking = true;
    const u = x.data.weight_updates;
    const manual = id === 'setup-model-check';
    try {
      const result = await ux.api(
        'setup/weights',
        'POST',
        manual ? { check: 'manual' } : { enabled: !u.enabled },
      );
      x.data.weight_updates = result;
      x.modelStatus = manual
        ? result.serial > u.serial
          ? 'New model options available'
          : 'Model index is up to date'
        : '';
    } catch (error) {
      x.modelStatus = error.message;
    } finally {
      x.checking = false;
      if (s.setup === x && s.page === 'setup') paint(s, ux);
    }
    return;
  }
  if (id.startsWith('setup-scene-')) {
    x.sceneNotice = '';
    const card = x.scenarios?.find(
      (item) => 'setup-scene-' + item.recipe.workload === id,
    );
    if (
      !card ||
      card.unavailable ||
      x.choice.intent !== 'serve' ||
      x.choice.variant !== x.scenarioVariant
    )
      return;
    x.tuning = null;
    x.showReports = false;
    delete x.choice.prompt_batch;
    delete x.choice.prefix_first_tokens;
    Object.assign(x.choice, card.recipe);
    x.plan = null;
    paint(s, ux);
    await price(s, ux, true);
    if (
      s.setup === x &&
      x.choice.workload === card.recipe.workload &&
      document.activeElement === document.body
    )
      document
        .querySelector(`[data-action="${id}"]`)
        ?.focus({ preventScroll: true });
    return;
  }
  if (id === 'setup-calibrate' && x.tuning?.enabled) {
    await ux.api('setup/calibrate', 'POST', { suite: x.tuning.suite });
    ux.navigate('runs');
    await ux.sync();
    return;
  }
  if (id.startsWith('setup-export-')) {
    const report = [...(x.data.reports || []), x.job?.selfcheck].find(
      (r) => r?.id === id.slice('setup-export-'.length),
    );
    if (!report) return;
    download(report);
    return;
  }
  if (id === 'setup-preflight') {
    const report = await ux.api('setup/selfcheck', 'POST', x.choice);
    x.data.reports = [report, ...(x.data.reports || [])].slice(0, 10);
    x.showReports = true;

    x.tuning = null;
    paint(s, ux);
    return;
  }
  if (id === 'setup-tune' || id.startsWith('setup-policy-')) {
    const body = { choice: x.choice };
    if (id !== 'setup-tune') body.action = id.slice('setup-policy-'.length);
    const ticket = sequence;
    const tuning = await ux.api('setup/adaptive', 'POST', body);
    if (ticket !== sequence || s.setup !== x) return;
    x.tuning = tuning;
    x.showReports = false;
    paint(s, ux);
    return;
  }
  if (id.startsWith('setup-apply-')) {
    const item = x.tuning?.options[Number(id.slice('setup-apply-'.length))];
    if (!item) return;
    delete x.choice.prefix_first_tokens;
    delete x.choice.prompt_batch;
    Object.assign(x.choice, item.recipe, { intent: 'serve' });
    x.tuning = null;
    await price(s, ux);
    return;
  }
  if (id === 'setup-folder-library' || id === 'setup-folder-source_folder') {
    const { folder } = await ux.api('setup/folder', 'POST', {});
    if (folder) {
      x.tuning = null;
      x.showReports = false;
      x.choice[id.slice(13)] = folder;
      x.storageOpen = true;
      await price(s, ux);
    }
    return;
  }
  if (id === 'setup-playground') {
    await ux.sync();
    ux.navigate('playground');
    return;
  }
  if (id === 'setup-local') {
    await ux.api('setup/local', 'POST', {});
    await ux.sync();
    await open(s, ux);
    return;
  }
  if (id === 'setup-recommend' && x.plan) {
    x.sceneNotice = '';
    delete x.choice.weight_release;
    const tip = x.plan.suggested;
    delete x.choice.prefix_first_tokens;
    delete x.choice.prompt_batch;
    x.tuning = null;
    Object.assign(x.choice, {
      variant: tip.recommended,
      ...(tip.hardware_profile
        ? { slots: 1, context: tip.hardware_profile.context, workload: 'agent' }
        : isPaged(x.data, tip.recommended)
          ? { slots: 1, context: Math.min(x.choice.context, 16384) }
          : {}),
      draft: tip.draft_recommended,
      agent_profile: 'default',
      kernel: 'auto',
    });
    await price(s, ux);
  }
  if (id === 'setup-download') {
    delete x.choice.prefix_first_tokens;
    delete x.choice.prompt_batch;
    x.choice.intent = 'download';
    x.choice.workload = 'agent';
    x.choice.kernel = 'auto';
    if (isPaged(x.data, x.choice.variant))
      x.choice.context = Math.min(x.choice.context, 16384);
    x.choice.agent_profile = 'default';
    await price(s, ux);
  }
  if (id === 'setup-back' || id === 'setup-resume') {
    x.step = id === 'setup-resume' ? 'review' : 'choose';
    x.pausing = false;
    await price(s, ux);
  }
  if (id === 'setup-review') {
    if (!x.plan) return;
    x.step = 'review';
    paint(s, ux);
    document.querySelector('#main h2')?.scrollIntoView({ block: 'nearest' });
  }
  if (id === 'setup-confirm') {
    if (x.pending || !x.plan || x.plan.blocks.length) return;
    const accept_trial =
      document.querySelector('#setup-trial')?.checked || false;
    if (x.plan.experimental && !accept_trial)
      throw Error(
        'Acknowledge the experimental configuration before starting.',
      );
    x.pending = true;
    try {
      x.job = await ux.api('setup/start', 'POST', {
        choice: x.plan.choice,
        token: x.plan.token,
        confirmation: x.plan.confirmation,
        accept_trial,
      });
      x.step = 'progress';
      x.pausing = false;
      watch(s, ux);
    } catch (e) {
      x.step = 'choose';
      await price(s, ux);
      throw e;
    } finally {
      x.pending = false;
      paint(s, ux);
    }
  }
  if (id === 'setup-pause' && !x.pausing) {
    await ux.api('setup/pause', 'POST', { id: x.job.id });
    x.pausing = true;
    paint(s, ux);
  }
}
