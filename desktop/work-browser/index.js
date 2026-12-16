import { readFile } from 'node:fs/promises';
import { defineTool } from '@deepseek-ai/dsh-tools';
import { BrowserTask } from './browser.js';

export const name = 'evon-work-browser';
export const inject = ['tools', 'approval', 'agentPresets'];

async function sitePolicy() {
  try {
    if (process.env.EVONWORK_SITE_POLICY) {
      const policy = JSON.parse(
        await readFile(process.env.EVONWORK_SITE_POLICY, 'utf8'),
      );
      if (
        typeof policy?.revision !== 'string' ||
        !policy.revision ||
        !Array.isArray(policy.sites) ||
        !policy.sites.every((s) => typeof s === 'string') ||
        ![undefined, 'all', 'ask'].includes(policy.mode)
      )
        throw new Error('Invalid website permissions');
      // Files written before the mode switch contain explicit owner rules.
      return { mode: 'ask', ...policy };
    }
  } catch (error) {
    if (error.code !== 'ENOENT')
      throw new Error(
        'Cannot read website permissions. Open Work permissions and try again.',
      );
  }
  return { revision: 'initial', mode: 'all', sites: [] };
}

const ref = {
  type: 'string',
  required: true,
  description: 'Element ref from the current page, such as e12.',
};
const actions = [
  [
    'browser_open',
    'Open any HTTP(S) page in a private browser. Work enforces the website settings. For an existing signed-in browser window use computer_use.',
    {
      url: { type: 'string', required: true, description: 'Full page URL.' },
    },
  ],
  [
    'browser_read',
    'Read the current page without interacting. Each action already returns the updated page. Use offset 0 to refresh it.',
    {
      offset: {
        type: 'integer',
        description: 'Starting character for a long snapshot.',
      },
    },
  ],
  [
    'browser_click',
    'Click once and return the updated page. Report the result directly when it answers the request. Never repeat a submission.',
    { ref },
  ],
  [
    'browser_type',
    'Fill a referenced text field.',
    {
      ref,
      text: { type: 'string', required: true, description: 'Text to enter.' },
    },
  ],
  [
    'browser_select',
    'Choose an option in a referenced menu.',
    {
      ref,
      value: {
        type: 'string',
        required: true,
        description: 'Option value.',
      },
    },
  ],
  ['browser_back', 'Reopen the previous URL on this site.', {}],
  ['browser_close', 'Close this browser and forget the approved sites.', {}],
];

export function apply(ctx) {
  const tasks = new Map();
  ctx.on('agent/disposed', ({ agent }) => tasks.get(agent.id)?.close());
  ctx.effect(
    () => () => Promise.all([...tasks.values()].map((task) => task.close())),
  );
  for (const [name, description, parameters] of actions) {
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
          if (
            args.offset !== undefined &&
            (!Number.isSafeInteger(args.offset) || args.offset < 0)
          )
            throw new Error('Use a nonnegative character offset.');
          try {
            return await task.dispatch(async () => {
              const policy = await sitePolicy();
              return task.act(
                name,
                args,
                exec.signal,
                async (origin) => {
                  if (
                    policy.mode === 'all' ||
                    policy.sites.includes(origin) ||
                    task.approved.get(origin) === policy.revision
                  )
                    return;
                  const outcome = await ctx.approval.request({
                    agent,
                    toolName: name,
                    callId: exec.callId,
                    signal: exec.signal,
                    reason:
                      'Allow this task to read pages, fill forms and click controls in a private browser on ' +
                      origin +
                      '?',
                  });
                  if (outcome !== 'allowed-once') {
                    if (outcome === 'unavailable')
                      throw new Error('Website approval is unavailable.');
                    if (outcome === 'cancelled')
                      throw new Error('Website approval was cancelled.');
                    throw new Error('The site was not approved.');
                  }
                  if ((await sitePolicy()).revision !== policy.revision)
                    throw new Error(
                      'Website permissions changed. Open the page again.',
                    );
                  task.approved.set(origin, policy.revision);
                },
                policy.mode === 'all',
              );
            });
          } finally {
            if (tasks.get(key) === task) {
              if (task.client) task.scheduleClose();
              else await task.close();
            }
          }
        },
      }),
      {
        when: ({ agent }) =>
          ['standard', 'evon-essentials', 'ptc'].includes(
            ctx.agentPresets.composedPreset(agent.ctx),
          ),
      },
    );
  }
}
