import { constants, accessSync } from 'node:fs';
import { mkdtemp, rm } from 'node:fs/promises';
import { homedir, tmpdir } from 'node:os';
import path from 'node:path';

import { createConnection } from '@playwright/mcp';
import { Client } from '@modelcontextprotocol/sdk/client/index.js';
import { InMemoryTransport } from '@modelcontextprotocol/sdk/inMemory.js';
import { chromium } from 'playwright-core';

const IDLE_MS = 10 * 60 * 1000;
const PAGE_CHARS = 3600;
const browserApps = [
  'Google Chrome.app/Contents/MacOS/Google Chrome',
  'Microsoft Edge.app/Contents/MacOS/Microsoft Edge',
  'Chromium.app/Contents/MacOS/Chromium',
];

function browserPath() {
  const candidates = [
    '/Applications',
    path.join(homedir(), 'Applications'),
  ].flatMap((dir) => browserApps.map((app) => path.join(dir, app)));
  candidates.push(chromium.executablePath());
  for (const candidate of candidates) {
    try {
      accessSync(candidate, constants.X_OK);
      return candidate;
    } catch {
      // Try the next supported installation.
    }
  }
  throw new Error(
    'Install Chrome, Chromium or Microsoft Edge on the Mac running Work, then reopen this Browser task.',
  );
}

export function siteURL(value) {
  const url = new URL(value);
  if (
    !['http:', 'https:'].includes(url.protocol) ||
    url.username ||
    url.password
  ) {
    throw new Error('Enter an HTTP or HTTPS URL without credentials.');
  }
  return url;
}

/** One isolated browser and in-process MCP connection per Work task. */
export class BrowserTask {
  origins = new Set();
  blocked = new Set();
  idle;
  starting;
  browser;
  context;
  client;
  server;
  directory;
  closing;

  constructor(onClose) {
    this.onClose = onClose;
  }

  start() {
    this.starting ??= this.launch();
    return this.starting;
  }

  async launch() {
    const executablePath = browserPath();
    this.directory = await mkdtemp(path.join(tmpdir(), 'evonwork-browser-'));
    try {
      this.browser = await chromium.launch({
        executablePath,
        headless: false,
        chromiumSandbox: true,
      });
      this.context = await this.browser.newContext({
        acceptDownloads: false,
        serviceWorkers: 'block',
      });
      await this.context.route('**/*', (route) => {
        const request = route.request();
        const origin = new URL(request.url()).origin;
        if (request.isNavigationRequest() && !this.origins.has(origin)) {
          if (request.frame() === request.frame().page().mainFrame())
            this.blocked.add(origin);
          return route.abort('blockedbyclient');
        }
        return route.continue();
      });
      // Incoming pages cannot acquire a second interactive surface.
      this.context.on('page', (page) => {
        if (this.context.pages()[0] !== page) void page.close().catch(() => {});
      });
      this.server = await createConnection(
        {
          browser: { browserName: 'chromium' },
          codegen: 'none',
          imageResponses: 'omit',
          outputDir: this.directory,
          snapshot: { mode: 'none' },
          ignoreRoots: true,
        },
        async () => this.context,
      );
      this.client = new Client({ name: 'EvonWork', version: '1' });
      const [clientSide, serverSide] = InMemoryTransport.createLinkedPair();
      await this.server.connect(serverSide);
      await this.client.connect(clientSide);
      this.browser.once('disconnected', () => {
        void this.close().catch(() => {});
      });
    } catch (error) {
      await this.release();
      throw error;
    }
  }

  assertPageAccess() {
    for (const page of this.context.pages()) {
      for (const frame of page.frames()) {
        const value = frame.url();
        if (['about:blank', 'about:srcdoc'].includes(value)) continue;
        if (
          frame !== page.mainFrame() &&
          value === 'chrome-error://chromewebdata/'
        )
          continue;
        const url = new URL(value);
        if (!this.origins.has(url.origin)) {
          throw new Error(
            'Use browser_open to request access to the destination site before reading or interacting with it.',
          );
        }
      }
    }
  }

  async call(name, args, signal, offset = 0) {
    if (!this.client) throw new Error('Open a page with browser_open first.');
    this.blocked.clear();
    if (name !== 'browser_navigate') this.assertPageAccess();
    const invoke = (tool, input) =>
      this.client.callTool({ name: tool, arguments: input }, undefined, {
        signal,
      });
    let result = await invoke(name, args);
    if (this.blocked.size) {
      throw new Error(
        'Navigation requires approval. Use browser_open for ' +
          [...this.blocked].join(', '),
      );
    }
    this.assertPageAccess();
    if (!result.isError && name !== 'browser_snapshot') {
      result = await invoke('browser_snapshot', {});
      this.assertPageAccess();
    }
    const text = result.content
      .filter((part) => part.type === 'text')
      .map((part) => part.text)
      .join('\n');
    if (result.isError) throw new Error(text.slice(0, 600));
    const next = offset + PAGE_CHARS;
    return (
      text.slice(offset, next) +
      (text.length > next
        ? '\nContinue with browser_read at offset ' + next + '.'
        : '')
    );
  }

  scheduleClose() {
    clearTimeout(this.idle);
    this.idle = setTimeout(() => {
      void this.close().catch(() => {});
    }, IDLE_MS);
    this.idle.unref();
  }

  close() {
    if (!this.closing) {
      this.onClose();
      clearTimeout(this.idle);
      this.origins.clear();
      this.closing = (async () => {
        try {
          await this.starting;
        } catch {
          /* launch released partial resources */
        }
        await this.release();
      })();
    }
    return this.closing;
  }

  async release() {
    try {
      await this.client?.close();
    } finally {
      try {
        await this.browser?.close();
      } finally {
        if (this.directory)
          await rm(this.directory, { recursive: true, force: true });
      }
    }
  }
}
