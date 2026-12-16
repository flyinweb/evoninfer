// Exercise the seven registered Work tools against a disposable loopback form.
import assert from 'node:assert/strict';
import { randomUUID } from 'node:crypto';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const [harness] = process.argv.slice(2);
if (!harness)
  throw new Error('Pass the staged or installed harness directory.');
const plugin = path.resolve(
  harness,
  'node/node_modules/@evoninfer/work-browser/index.js',
);
const { apply } = await import(pathToFileURL(plugin));
if (!process.argv.includes('--legacy')) {
  for (const profile of [
    'dsh-base/cordis.patch.yml',
    'dsh-web-app/presets/standard.patch.yml',
    'dsh-web-app/presets/ptc.patch.yml',
    'dsh-web-app/presets/cordis.patch.yml',
  ]) {
    const config = path.resolve(
      harness,
      'node/node_modules/@deepseek-ai',
      profile,
    );
    assert.match(
      await readFile(config, 'utf8'),
      /id: tool-web\s+name: '@deepseek-ai\/dsh-tool-web'\s+config:\s+fetch: false\s/,
      'URL visits must follow Work site approval in ' + profile,
    );
  }
  const { initializeWorkPlugins } = await import(
    pathToFileURL(
      path.resolve(
        harness,
        'node/node_modules/@deepseek-ai/dsh-app-boot/lib/work-profile.js',
      ),
    )
  );
  const existing = { dsh: { profile: { bundles: ['custom-plugin'] } } };
  const upgraded = initializeWorkPlugins(existing, true, true);
  assert.deepEqual(
    new Set(upgraded.dsh.profile.bundles),
    new Set([
      'custom-plugin',
      '@evoninfer/work-browser',
      '@deepseek-ai/dsh-cua-bundle',
    ]),
  );
  upgraded.dsh.profile.bundles = ['custom-plugin'];
  assert.equal(initializeWorkPlugins(upgraded, true, true), upgraded);
  const onOlderMacOS = initializeWorkPlugins(existing, false, true);
  const afterOSUpgrade = initializeWorkPlugins(onOlderMacOS, true, true);
  assert.ok(
    afterOSUpgrade.dsh.profile.bundles.includes('@evoninfer/work-browser'),
  );
}
const marker = randomUUID();
let foreignLoads = 0;
const other = createServer((_req, response) => {
  foreignLoads++;
  response.setHeader('content-type', 'text/html; charset=utf-8');
  response.end('<h1>Second test site</h1>');
});
await new Promise((ready) => other.listen(0, '127.0.0.1', ready));
const second = 'http://127.0.0.1:' + other.address().port;
let requests = 0;
const site = createServer((req, res) => {
  requests++;
  res.setHeader('content-type', 'text/html; charset=utf-8');
  if (req.url === '/handoff') {
    res.writeHead(302, { Location: second + '/' });
    res.end();
    return;
  }
  if (req.url === '/scripted') {
    res.end(
      '<title>Plan</title><label>Plan<select id="plan"><option value="day">Day</option><option value="week">Week</option></select></label>' +
        '<button id="preview">Preview plan</button><output id="status">Ready</output><a href="/handoff">Handoff</a>' +
        '<script>document.getElementById("preview").onclick=()=>{document.getElementById("status").textContent=document.getElementById("plan").value+" ' +
        marker +
        '"}</script>',
    );
    return;
  }
  res.end(
    req.url === '/verify?code=GREEN'
      ? '<h1>Receipt ' + marker + '</h1>'
      : '<title>Local form</title><a href="' +
          second +
          '">Second site</a><form action="/verify"><label>Code <input name="code"></label><button>Show receipt</button></form>',
  );
});
await new Promise((ready) => site.listen(0, '127.0.0.1', ready));
const url = 'http://127.0.0.1:' + site.address().port;
const tools = new Map();
const settings = await mkdtemp(path.join(tmpdir(), 'evon-default-sites-'));
const rulesPath = path.join(settings, 'permissions.json');
process.env.EVONWORK_SITE_POLICY = rulesPath;
const legacy =
  process.argv.includes('--legacy') || process.argv.includes('--ask-only');
let grant = false;
let refusal = 'rejected';
let prompts = 0;
let dispose;
apply({
  on: () => {},
  agentPresets: { composedPreset: (ctx) => ctx },
  effect: (setup) => {
    dispose = setup();
  },
  tools: {
    register(tool, scope) {
      if (scope) {
        for (const preset of ['standard', 'evon-essentials', 'ptc'])
          assert.equal(scope.when({ agent: { ctx: preset } }), true);
        assert.equal(scope.when({ agent: { ctx: 'chat-only' } }), false);
      }
      tools.set(tool.name, tool);
    },
  },
  approval: {
    async request(request) {
      assert.ok(
        [url, second].some((origin) => request.reason.endsWith(origin + '?')),
      );
      prompts++;
      return grant ? 'allowed-once' : refusal;
    },
  },
});
const invoke = (name, args, id = 'test-task') =>
  tools.get(name).execute(args, { agent: { id }, callId: randomUUID() });
function ref(page, label) {
  const element = page
    .split('\n')
    .find(
      (line) =>
        line.replaceAll("'", '"').includes(label) &&
        /\[ref=[^\]]+\]/.test(line),
    );
  assert.ok(element, 'Missing accessible element ' + label);
  return element.match(/\[ref=([^\]]+)\]/)[1];
}
try {
  assert.deepEqual([...tools.keys()].sort(), [
    'browser_back',
    'browser_click',
    'browser_close',
    'browser_open',
    'browser_read',
    'browser_select',
    'browser_type',
  ]);
  await assert.rejects(
    invoke('browser_open', { url: 'file:///any' }),
    /HTTP or HTTPS/,
  );
  assert.equal(prompts, 0);
  if (!legacy && !process.argv.includes('--measure')) {
    const start = await invoke('browser_open', { url });
    const next = await invoke('browser_click', {
      ref: ref(start, 'link "Second site"'),
    });
    assert.match(next, /Second test site/);
    const redirected = await invoke('browser_open', { url: url + '/handoff' });
    assert.match(redirected, /Second test site/);
    assert.ok(foreignLoads >= 2);
    await assert.rejects(
      invoke('browser_open', { url: 'https://user:secret@example.org' }),
      /without credentials/,
    );
    assert.equal(prompts, 0);
    await writeFile(
      rulesPath,
      JSON.stringify({ mode: 'ask', revision: 'restricted', sites: [] }),
    );
    await assert.rejects(invoke('browser_read', {}), /browser_open first/);
    await invoke('browser_close', {});
    requests = foreignLoads = 0;
  }
  await writeFile(
    rulesPath,
    JSON.stringify({ mode: 'ask', revision: 'a', sites: [] }),
  );
  await assert.rejects(invoke('browser_open', { url }), /not approved/);
  assert.equal(requests, 0);
  await assert.rejects(invoke('browser_read', {}), /browser_open first/);
  grant = true;
  const started = performance.now();
  const first = await invoke('browser_open', { url });
  const firstPageMs = performance.now() - started;
  assert.ok(!first.includes(marker));
  await invoke('browser_type', {
    ref: ref(first, 'textbox "Code"'),
    text: 'GREEN',
  });
  const form = await invoke('browser_read', {});
  const submitted = await invoke('browser_click', {
    ref: ref(form, 'button "Show receipt"'),
  });
  const formMs = performance.now() - started;
  if (process.argv.includes('--measure'))
    await new Promise((resolve) => setTimeout(resolve, 500));
  assert.ok(
    submitted.includes(marker),
    'Receipt must come from the submitted form.',
  );
  await assert.rejects(
    invoke('browser_read', {}, 'other-task'),
    /browser_open first/,
  );
  await assert.rejects(invoke('browser_read', { offset: -1 }), /nonnegative/);
  const previous = await invoke('browser_back', {});
  assert.ok(previous.includes('Show receipt'));
  await assert.rejects(
    invoke('browser_click', { ref: ref(previous, 'link "Second site"') }),
    /approval/,
  );
  assert.equal(foreignLoads, 0);
  assert.equal(prompts, 2);
  await invoke('browser_close', {});
  await assert.rejects(invoke('browser_read', {}), /browser_open first/);
  grant = false;
  await assert.rejects(invoke('browser_open', { url }), /not approved/);
  assert.equal(prompts, 3);
  if (!process.argv.includes('--measure')) {
    grant = true;
    let plan = await invoke('browser_open', { url: url + '/scripted' });
    plan = await invoke('browser_select', {
      ref: ref(plan, 'combobox'),
      value: 'week',
    });
    plan = await invoke('browser_click', { ref: ref(plan, 'Preview plan') });
    assert.ok(plan.includes('week ' + marker));
    try {
      const denied = await invoke('browser_click', {
        ref: ref(plan, 'Handoff'),
      });
      assert.match(denied, /Navigation failed[\s\S]*UrlBlocked/);
    } catch (error) {
      if (error.code === 'ERR_ASSERTION') throw error;
      assert.match(error.message, /approval/);
    }
    assert.equal(foreignLoads, 0);
    const approved = await invoke('browser_open', { url: second });
    assert.ok(approved.includes('Second test site'));
    assert.equal(prompts, 5);
    await invoke('browser_close', {});
    if (!process.argv.includes('--legacy')) {
      const directory = await mkdtemp(path.join(tmpdir(), 'evon-site-check-'));
      const oldPolicy = process.env.EVONWORK_SITE_POLICY;
      try {
        const policy = path.join(directory, 'sites.json');
        process.env.EVONWORK_SITE_POLICY = policy;
        await writeFile(
          policy,
          JSON.stringify({ revision: '1', sites: [url] }),
        );
        grant = false;
        await invoke('browser_open', { url });
        assert.equal(prompts, 5);
        await writeFile(policy, JSON.stringify({ revision: '2', sites: [] }));
        await assert.rejects(invoke('browser_read', {}), /not approved/);
        assert.equal(prompts, 6);
        await invoke('browser_close', {});
        const before = requests;
        if (!legacy) {
          for (const reason of ['cancelled', 'unavailable']) {
            refusal = reason;
            await assert.rejects(
              invoke('browser_open', { url }),
              new RegExp(reason),
            );
            assert.equal(requests, before);
          }
          await writeFile(
            policy,
            JSON.stringify({ revision: 'bad', mode: 'typo', sites: [] }),
          );
          await assert.rejects(invoke('browser_open', { url }), /Cannot read/);
          assert.equal(requests, before);
          await writeFile(
            policy,
            JSON.stringify({ revision: '3', mode: 'all', sites: [] }),
          );
          assert.match(await invoke('browser_open', { url }), /Show receipt/);
          assert.equal(prompts, 8);
          await invoke('browser_close', {});
        }
      } finally {
        if (oldPolicy === undefined) delete process.env.EVONWORK_SITE_POLICY;
        else process.env.EVONWORK_SITE_POLICY = oldPolicy;
        await rm(directory, { recursive: true, force: true });
      }
    }
  }
  if (process.argv.includes('--measure')) {
    process.stdout.write(
      JSON.stringify({
        first_page_ms: firstPageMs,
        form_ms: formMs,
        receipt_verified: true,
      }) + '\n',
    );
  } else
    process.stdout.write(
      'Browser passed consent, form entry, receipt, history, isolation and cleanup.\n',
    );
} finally {
  await dispose();
  await rm(settings, { recursive: true, force: true });
  other.closeAllConnections();
  await new Promise((resolve) => other.close(resolve));
  site.closeAllConnections();
  await new Promise((resolve) => site.close(resolve));
}
