import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { Client } from '@modelcontextprotocol/sdk/client/index.js';
import { StdioClientTransport } from '@modelcontextprotocol/sdk/client/stdio.js';

const binary = fileURLToPath(new URL('./bin/lightpanda', import.meta.url));
const IDLE_MS = 10 * 60 * 1000;
const PAGE_CHARS = 3600;
const nativeTools = 'goto,tree,click,fill,selectOption,getUrl';

export function siteURL(value) {
  const url = new URL(value);
  if (
    !['http:', 'https:'].includes(url.protocol) ||
    url.username ||
    url.password ||
    url.hostname.includes('*')
  ) {
    throw new Error('Enter an HTTP or HTTPS URL without credentials.');
  }
  return url;
}

/** Keep one private browser per task. Ask-first sessions isolate each origin. */
export class BrowserTask {
  approved = new Map();
  refs = new Map();
  history = [];
  revision = 0;
  currentURL = '';
  origin = '';
  allSites = false;
  queue = Promise.resolve();
  idle;
  client;
  transport;
  directory;

  constructor(onClose) {
    this.onClose = onClose;
  }

  dispatch(operation) {
    clearTimeout(this.idle);
    const result = this.queue.then(operation);
    this.queue = result.catch(() => {});
    return result;
  }

  scheduleClose() {
    clearTimeout(this.idle);
    this.idle = setTimeout(() => {
      void this.close().catch(() => {});
    }, IDLE_MS);
    this.idle.unref();
  }

  async open(origin, allSites) {
    if (
      this.client &&
      this.allSites === allSites &&
      (allSites || this.origin === origin)
    )
      return;
    await this.release();
    this.directory = await mkdtemp(path.join(tmpdir(), 'evonwork-browser-'));
    try {
      const rules = path.join(this.directory, 'sites.txt');
      // Lightpanda applies document and iframe rules at request time, including redirects.
      // Escape each origin as a literal regexp; never interpolate URL text into a filter.
      const escaped = origin.replace(/[.*+?^${}()|[\]\\/]/g, '\\$&');
      const allowed = allSites
        ? '@@|http://$document,subdocument\n@@|https://$document,subdocument\n'
        : '@@/^' + escaped + '\\//$document,subdocument\n';
      await writeFile(rules, '*$document,subdocument\n' + allowed, {
        mode: 0o600,
      });
      this.transport = new StdioClientTransport({
        command: '/usr/bin/sandbox-exec',
        args: [
          '-D',
          'ENGINE=' + binary,
          '-D',
          'TASK_DIR=' + this.directory,
          '-p',
          '(version 1)(allow default)(deny file-read-data file-write* (subpath "/Users"))' +
            '(allow file-read-data (literal (param "ENGINE")))' +
            '(allow file-read* file-write* (subpath (param "TASK_DIR")))(deny network-inbound)',
          binary,
          'mcp',
          '--tools',
          nativeTools,
          '--adblock-lists',
          rules,
          '--log-level',
          'error',
        ],
        cwd: this.directory,
        env: {
          HOME: this.directory,
          TMPDIR: this.directory,
          XDG_CACHE_HOME: this.directory,
          LIGHTPANDA_DISABLE_TELEMETRY: 'true',
          LIGHTPANDA_DISABLE_CORE_DUMP: '1',
        },
        stderr: 'ignore',
      });
      this.client = new Client({ name: 'EvonWork', version: '1' });
      await this.client.connect(this.transport);
      this.origin = origin;
      this.allSites = allSites;
    } catch (error) {
      await this.release();
      throw error;
    }
  }

  async invoke(name, args, signal) {
    const result = await this.client.callTool(
      { name, arguments: args },
      undefined,
      { signal, timeout: 30_000 },
    );
    const text = result.content
      .filter((part) => part.type === 'text')
      .map((part) => part.text)
      .join('\n');
    if (result.isError) {
      if (text.includes('UrlBlocked'))
        throw new Error(
          'Navigation requires approval. Open the destination with browser_open.',
        );
      throw new Error(text.slice(0, 600));
    }
    return text;
  }

  async location(signal) {
    const url = siteURL((await this.invoke('getUrl', {}, signal)).trim());
    if (!this.allSites && url.origin !== this.origin)
      throw new Error(
        'Navigation requires approval. Use browser_open for ' +
          url.origin +
          '.',
      );
    this.origin = url.origin;
    return url.href;
  }

  async snapshot(signal, offset) {
    const url = await this.location(signal);
    const tree = await this.invoke('tree', { maxBytes: 32768 }, signal);
    if ((await this.location(signal)) !== url)
      throw new Error('The page changed. Read its current controls again.');
    if (url !== this.currentURL) {
      this.revision++;
      this.currentURL = url;
      this.history.push(url);
      if (this.history.length > 64) this.history.shift();
    }
    this.refs.clear();
    const content = tree.replace(
      /^(\s*)(\d+) (\[i\] )?([^\n]*)/gm,
      (_line, indent, id, interactive, label) => {
        if (!interactive) return indent + label;
        const ref = 'f' + this.revision + 'e' + id;
        this.refs.set(ref, Number(id));
        return indent + label + ' [ref=' + ref + ']';
      },
    );
    const text = 'Page URL: ' + url + '\n' + content;
    const next = offset + PAGE_CHARS;
    return (
      text.slice(offset, next) +
      (next < text.length
        ? '\nContinue with browser_read at offset ' + next + '.'
        : '')
    );
  }

  async act(name, args, signal, authorize, allSites = false) {
    if (this.client && this.allSites !== allSites) {
      // A running browser's document filter cannot be changed in place.
      await this.release();
      this.approved.clear();
    }
    if (name === 'browser_open') {
      const url = siteURL(args.url);
      await authorize(url.origin);
      await this.open(url.origin, allSites);
      await this.invoke(
        'goto',
        { url: url.href, waitUntil: 'domcontentloaded' },
        signal,
      );
    } else {
      if (!this.client) throw new Error('Open a page with browser_open first.');
      await authorize(this.origin);
      const location = await this.location(signal);
      if (name === 'browser_back') {
        if (this.history.length < 2)
          throw new Error('There is no earlier page on this site.');
        const previous = this.history.at(-2);
        await this.invoke(
          'goto',
          { url: previous, waitUntil: 'domcontentloaded' },
          signal,
        );
        this.history.splice(-2);
      } else if (name !== 'browser_read') {
        const backendNodeId = this.refs.get(args.ref);
        if (location !== this.currentURL || !backendNodeId)
          throw new Error('Use a current element ref from browser_read.');
        if (name === 'browser_click')
          await this.invoke(
            'click',
            { backendNodeId, waitForPopup: false },
            signal,
          );
        if (name === 'browser_type')
          await this.invoke(
            'fill',
            { backendNodeId, value: args.text },
            signal,
          );
        if (name === 'browser_select')
          await this.invoke(
            'selectOption',
            { backendNodeId, value: args.value },
            signal,
          );
      }
    }
    return this.snapshot(signal, args.offset ?? 0);
  }

  close() {
    this.onClose();
    clearTimeout(this.idle);
    this.approved.clear();
    return this.dispatch(() => this.release());
  }

  async release() {
    try {
      if (this.client) await this.client.close();
    } finally {
      try {
        await this.transport?.close();
      } finally {
        if (this.directory)
          await rm(this.directory, { recursive: true, force: true });
        this.client = this.transport = this.directory = undefined;
        this.currentURL = this.origin = '';
        this.history = [];
        this.refs.clear();
      }
    }
  }
}
