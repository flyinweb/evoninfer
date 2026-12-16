// Ordinary Work conversations use the same native executor and app grants as PTC.
export function registerWorkComputer(ctx, native) {
  const methods = [
    'getCapabilities',
    'findApps',
    'getApp',
    'listWindows',
    'getState',
    'invoke',
    'setValue',
    'typeText',
    'pressKey',
    'screenshot',
  ];
  ctx.tools.register(
    {
      name: 'computer_use',
      description:
        'Use a Mac app or an already signed-in browser. Check Mac permissions with getCapabilities, select the requested app with getApp, then read getState. Use identifiers from the returned state.',
      parameters: {
        type: 'object',
        properties: {
          method: {
            type: 'string',
            enum: methods,
          },
          params: {
            type: 'object',
            description:
              'getCapabilities: {}. findApps: {query}. getApp: {selector}, e.g. Google Chrome. listWindows/getState: {appHandle}. invoke/setValue: {appHandle,windowId,snapshotId,elementId} plus value for setValue. typeText/pressKey: {appHandle,windowId,text or key}. screenshot: {appHandle,windowId}.',
          },
        },
        required: ['method', 'params'],
        additionalProperties: false,
      },
      output: native.output,
      async execute(request, execution) {
        if (!methods.includes(request.method))
          throw new Error('This action is unavailable to a Work task.');
        if (request.method === 'getState') {
          request = {
            ...request,
            params: { maxElements: 100, ...request.params },
          };
        }
        const result = await native.execute(request, execution);
        if (request.method === 'getCapabilities') {
          return {
            platform: result.platform,
            permissions: result.permissions,
            nextStep: result.permissions?.accessibility
              ? 'Select the requested Mac app with getApp.'
              : 'Open Work permissions and request Accessibility for EvonWork Computer Use.',
          };
        }
        return result;
      },
    },
    {
      when: ({ agent }) =>
        ['standard', 'evon-essentials'].includes(
          ctx.get('agentPresets')?.composedPreset(agent.ctx),
        ),
    },
  );
}
