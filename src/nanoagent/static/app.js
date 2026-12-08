import { html, btn, heading } from './ui.js';
import * as v from './views.js';
import * as dlg from './dialogs.js';

const main = document.getElementById('main');
const modal = document.getElementById('dialog');
const pages = {
  overview: v.overview,
  datasets: v.library,
  runs: v.runList,
  hardware: v.hardware,
  traces: v.traces,
  connection: v.connection,
  guide: v.guide,
};
const s = {
  ws: { datasets: [], runs: [], version: '0.1.0' },
  d: { online: false },
  traces: [],
  page: 'overview',
  search: '',
  category: '',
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
  if (!r.ok) throw Error(data.error?.message || 'Studio request failed');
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
function render() {
  const [side, top] = v.navigation(s);
  document.getElementById('sidebar').innerHTML = String(side);
  document.getElementById('topbar').innerHTML = String(top);
  main.innerHTML = String(pages[s.page](s));
  const select = document.getElementById('category');
  if (select) select.value = s.category;
  document.title =
    (s.page === 'overview'
      ? 'Workspace'
      : v.groups.flatMap((g) => g[1]).find((i) => i[0] === s.page)[1]) +
    ' · Nanoattention Studio';
}
async function sync(foreground = true) {
  const seq = ++serial;
  const [ws, d] = await Promise.all([api('workspace'), api('diagnostics')]);
  let traces = [];
  if (d.online && !d.external) {
    traces = (await api('traces')).items;
  }
  if (seq !== serial) return;
  Object.assign(s, { ws, d, traces });
  if (
    foreground ||
    (!modal.open &&
      ['overview', 'hardware', 'runs', 'traces'].includes(s.page) &&
      (document.activeElement === main ||
        !main.contains(document.activeElement)))
  )
    render();
}
function navigate(page, push = true) {
  if (!Object.hasOwn(pages, page)) page = 'overview';
  dlg.close();
  s.page = page;
  if (push && location.hash !== '#' + page)
    history.pushState(null, '', '#' + page);
  document.body.classList.remove('menu-open');
  render();
  main.focus({ preventScroll: true });
  window.scrollTo(0, 0);
}
async function act(action, id, el) {
  if (action === 'menu') {
    document.body.classList.toggle('menu-open');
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
    notice('Workspace updated.');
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
document.addEventListener('click', (e) => {
  const el = e.target.closest('[data-action],[data-page]');
  if (!el) return;
  if (el.dataset.page) {
    navigate(el.dataset.page);
    return;
  }
  act(el.dataset.action, el.dataset.id, el).catch(errors);
});
document.addEventListener('input', (e) => {
  if (e.target.id === 'search') {
    s.search = e.target.value;
    document.querySelector('#matches').innerHTML = String(v.matches(s));
  }
});
document.addEventListener('change', async (e) => {
  const el = e.target;
  try {
    if (el.id === 'category') {
      s.category = el.value;
      document.querySelector('#matches').innerHTML = String(v.matches(s));
    }
    if (el.id === 'run-dataset') dlg.updateRun(s);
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
  e.preventDefault();
  const form = e.target,
    formId = form.getAttribute('id'),
    fd = new FormData(form),
    button = e.submitter;
  if (button) button.disabled = true;
  try {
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
async function start() {
  const hash = location.hash.slice(1),
    ticket = new URLSearchParams(hash).get('ticket');
  if (ticket) {
    history.replaceState(null, '', location.pathname);
    await api('session', 'POST', { ticket });
  }
  s.page = Object.hasOwn(pages, hash) ? hash : 'overview';
  await sync();
  setInterval(() => {
    if (!document.hidden) sync(false).catch(() => {});
  }, 5000);
}
start().catch((e) => {
  main.innerHTML = String(
    html`${heading('Open your workspace', e.message)}
      <div class="card inset">
        <h2>Start a secure session</h2>
        <p class="sub">
          Launch Nanoattention Studio from Applications, or reopen a running web
          console with the CLI.
        </p>
        <pre>nanoagent open</pre>
      </div>`,
  );
});
