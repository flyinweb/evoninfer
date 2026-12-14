// Exercise the seven registered Work tools against a disposable loopback form.
import assert from 'node:assert/strict';
import { randomUUID } from 'node:crypto';
import { createServer } from 'node:http';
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
const marker = randomUUID();
let foreignLoads = 0;
const other = createServer((_req, response) => {
  foreignLoads++;
  response.end('Second test site');
});
await new Promise((ready) => other.listen(0, '127.0.0.1', ready));
const second = 'http://127.0.0.1:' + other.address().port;
const site = createServer((req, res) => {
  res.setHeader('content-type', 'text/html; charset=utf-8');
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
let grant = false;
let prompts = 0;
let dispose;
apply({
  effect: (setup) => {
    dispose = setup();
  },
  tools: {
    register(tool) {
      tools.set(tool.name, tool);
    },
  },
  approval: {
    async request(request) {
      assert.ok(request.reason.includes(url));
      prompts++;
      return grant ? 'allowed-once' : 'rejected';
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
  await assert.rejects(invoke('browser_open', { url }), /not approved/);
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
  other.closeAllConnections();
  await new Promise((resolve) => other.close(resolve));
  site.closeAllConnections();
  await new Promise((resolve) => site.close(resolve));
}
