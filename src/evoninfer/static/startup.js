import { html, btn } from './ui.js';

// Preserve the preview across polls. Only the displayed fields can be copied.
export function paintStartup(s, nativeMode) {
  const box = document.getElementById('server-startup');
  const local = s.ws.url && s.ws.url === s.settings?.local_endpoint;
  const status = s.startupError || s.localSummary?.startup;
  const d = status?.diagnostic;
  const pending = status?.state === 'starting' && status.background;
  box.hidden =
    s.page === 'bot' ||
    !local ||
    (d && d.incident === s.dismissedIncident) ||
    (!d && !pending);
  if (box.hidden) {
    box.replaceChildren();
    delete box.dataset.incident;
    return;
  }
  const key = d?.incident || 'pending';
  if (box.dataset.incident === key) return;
  box.dataset.incident = key;
  if (pending) {
    box.innerHTML =
      '<p role="status">Starting the background server… Waiting for a response from the local engine.</p>';
    return;
  }
  const report = [
    'EvonWork ' +
      s.ws.version +
      (s.ws.build ? ' (build ' + s.ws.build + ')' : ' (development build)'),
    d.code + ' · ' + d.title,
    'Incident ' +
      d.incident +
      ' · ' +
      new Date(d.timestamp * 1000).toISOString(),
    [
      d.os,
      d.chip,
      d.memory_gib && d.memory_gib + ' GiB RAM',
      d.gpu_cores && d.gpu_cores + ' GPU cores',
    ]
      .filter(Boolean)
      .join(' · '),
    [
      d.weights,
      d.context && d.context + ' tokens',
      d.slots && d.slots + (d.slots === 1 ? ' slot' : ' slots'),
      d.budget_mib &&
        (d.budget_mib % 1024 === 0
          ? d.budget_mib / 1024 + ' GiB budget'
          : d.budget_mib + ' MiB budget'),
      typeof d.draft === 'boolean' && (d.draft ? 'Draft on' : 'Draft off'),
    ]
      .filter(Boolean)
      .join(' · '),
    Number.isInteger(d.exit_code) && 'Process exit ' + d.exit_code,
  ]
    .filter(Boolean)
    .join('\n');
  box.innerHTML = String(
    html`<div role="alert">
        <strong>${d.title}</strong> <code>${d.code}</code>
        <p>${d.action}</p>
      </div>
      <div class="actions">
        ${btn('Review setup', 'startup-review', null, '')}
        ${btn('Copy diagnostic', 'startup-copy', null, '')}
        ${btn('Report issue…', 'startup-report', null, '')}
        ${btn('Dismiss', 'startup-dismiss', null, '')}
      </div>
      <details>
        <summary>Diagnostic preview</summary>
        <pre tabindex="0">${report}</pre>
        <p>
          Copy the text above and paste it into the public GitHub form. No logs,
          credentials or conversations are attached. You decide what to submit.
        </p>
        ${nativeMode ? btn('Open GitHub form', 'startup-github', null, '') : html`<a href="https://github.com/flyinweb/evoninfer/issues/new?template=bug.yml" target="_blank" rel="noopener noreferrer">Open GitHub form ↗</a>`}
      </details>`,
  );
  box.scrollIntoView({ block: 'nearest' });
}
