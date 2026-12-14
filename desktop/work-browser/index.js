import { defineTool } from '@deepseek-ai/dsh-tools';
import { BrowserTask, siteURL } from './browser.js';

export const name = 'evon-work-browser';
export const inject = ['tools', 'approval'];

const ref = {
  type: 'string',
  required: true,
  description: 'Element ref from the current page, such as e12.',
};
const actions = [
  [
    'browser_open',
    'Open an HTTP(S) page in the task browser. Work asks permission for each new site.',
    {
      url: { type: 'string', required: true, description: 'Full page URL.' },
    },
    'browser_navigate',
  ],
  [
    'browser_read',
    'Read the current page as accessible text and element refs.',
    {
      offset: {
        type: 'integer',
        description: 'Starting character for a long snapshot.',
      },
    },
    'browser_snapshot',
  ],
  [
    'browser_click',
    'Click a referenced page control.',
    { ref },
    'browser_click',
  ],
  [
    'browser_type',
    'Fill a referenced text field.',
    {
      ref,
      text: { type: 'string', required: true, description: 'Text to enter.' },
    },
    'browser_type',
  ],
  [
    'browser_select',
    'Choose an option in a referenced menu.',
    {
      ref,
      value: {
        type: 'string',
        required: true,
        description: 'Option label or value.',
      },
    },
    'browser_select_option',
  ],
  [
    'browser_back',
    'Go back to the previous page.',
    {},
    'browser_navigate_back',
  ],
  [
    'browser_close',
    'Close this browser and forget the approved sites.',
    {},
    null,
  ],
];

export function apply(ctx) {
  const tasks = new Map();
  ctx.effect(
    () => () => Promise.all([...tasks.values()].map((task) => task.close())),
  );
  for (const [name, description, parameters, upstream] of actions) {
    ctx.tools.register(
      defineTool({
        name,
        description,
        parameters,
        output: {
          schema: { type: 'string' },
          render: (_args, text) => [{ type: 'text', text }],
        },
        async execute(args, exec) {
          const agent = exec.agent;
          if (!agent?.id)
            throw new Error('Browser tools require a live Work task.');
          const key = agent.id;
          let task = tasks.get(key);
          if (name === 'browser_close') {
            await task?.close();
            return 'Browser closed.';
          }
          if (!task && name !== 'browser_open')
            throw new Error('Open a page with browser_open first.');
          if (!task) {
            task = new BrowserTask(() => tasks.delete(key));
            tasks.set(key, task);
          }
          clearTimeout(task.idle);
          try {
            let input = {};
            if (
              args.offset !== undefined &&
              (!Number.isSafeInteger(args.offset) || args.offset < 0)
            )
              throw new Error('Use a nonnegative character offset.');
            if (name === 'browser_open') {
              const url = siteURL(args.url);
              if (!task.origins.has(url.origin)) {
                const outcome = await ctx.approval.request({
                  agent,
                  toolName: name,
                  callId: exec.callId,
                  signal: exec.signal,
                  reason:
                    'Allow this Browser task to read pages, fill forms and click controls on ' +
                    url.origin +
                    '?',
                });
                if (outcome !== 'allowed-once')
                  throw new Error('The site was not approved.');
                task.origins.add(url.origin);
              }
              await task.start();
              input = { url: url.href };
            } else if (args.ref !== undefined) {
              if (!/^(?:f\d+)*e\d+$/.test(args.ref))
                throw new Error('Use an element ref from browser_read.');
              input = { target: args.ref };
              if (name === 'browser_type') input.text = args.text;
              if (name === 'browser_select') input.values = [args.value];
            }
            return await task.call(
              upstream,
              input,
              exec.signal,
              args.offset ?? 0,
            );
          } finally {
            if (tasks.get(key) === task) {
              if (task.client) task.scheduleClose();
              else await task.close();
            }
          }
        },
      }),
    );
  }
}
