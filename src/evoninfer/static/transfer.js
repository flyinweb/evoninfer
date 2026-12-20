import { html, progress, bytes, number } from './ui.js';
export const gib = (n) =>
  Number.isFinite(n)
    ? n === 0
      ? '0 B'
      : Math.abs(n) < 2 ** 20
        ? number(n) + ' B'
        : Math.abs(n) < 2 ** 30
          ? number(n / 2 ** 20, 2) + ' MiB'
          : number(n / 2 ** 30, 2) + ' GiB'
    : 'Unknown';
const pct = (n, total) =>
  total ? Math.min(100, Math.floor((100 * n) / total)) : 0;
function duration(n) {
  if (n == null) return 'Estimating…';
  if (n < 60) return Math.max(1, n) + ' sec';
  if (n < 3600) return Math.ceil(n / 60) + ' min';
  return Math.floor(n / 3600) + ' h ' + Math.floor((n % 3600) / 60) + ' min';
}
export function facts(values) {
  return html`<dl class="profile-facts">
    ${values.map(
      ([name, value]) =>
        html`<div>
          <dt>${name}</dt>
          <dd>${value}</dd>
        </div>`,
    )}
  </dl>`;
}
export function transfer(t, workers, state) {
  if (!t?.files?.length) return '';
  const live =
    state === 'running' && Math.abs(Date.now() / 1000 - t.sampled_at) < 7;
  const rate = live && t.bytes_per_second;
  const done = t.files.reduce((n, f) => n + f.done, 0);
  const total = t.files.reduce((n, f) => n + f.size, 0);
  const pending = t.files.some((f) => !f.local && f.done < f.size);
  return html`<section class="transfer" aria-label="File progress">
    <div class="profile-line">
      <strong>${pct(done, total)}% · ${gib(done)} of ${gib(total)}</strong>
      <span
        >${t.files.filter((f) => f.stage === 'Verified').length} of
        ${t.files.length} verified</span
      >
    </div>
    ${progress(done, total, 'All files')}
    ${facts([
      ['Active connections', (live ? t.connections : 0) + ' / ' + workers],
      [
        'Download speed',
        rate ? bytes(rate) + '/s' : live && pending ? 'Measuring…' : '—',
      ],
      [
        'Download left',
        pending && state === 'running'
          ? duration(rate ? t.seconds_left : null)
          : '—',
      ],
    ])}
    <ul class="transfer-files">
      ${t.files.map(
        (f) =>
          html`<li>
            <div class="profile-line">
              <strong>${f.path}</strong
              ><span
                >${f.local ? 'Local · ' : ''}${f.stage}${live && f.connections ? ' · ' + f.connections + ' active' : ''}</span
              >
            </div>
            ${progress(f.done, f.size, f.package + ' · ' + f.path)}
            <small
              >${f.package} · ${gib(f.done)} / ${gib(f.size)} ·
              ${pct(f.done, f.size)}%</small
            >
          </li>`,
      )}
    </ul>
  </section>`;
}
