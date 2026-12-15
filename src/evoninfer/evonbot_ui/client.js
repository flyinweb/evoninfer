// Use the Harness client module contract and its public composition slots.
window.__ModuleLoader__.load({
  id: '@evoninfer/evonbot-ui',
  factory(require) {
    const h = require('react').createElement;
    function mark({ size = 32 }) {
      return h('img', {
        src: '/_evoninfer/brand.svg',
        width: size,
        height: size,
        alt: '',
        className: 'evonbot-mark',
      });
    }
    function name() {
      return h('span', { className: 'evonbot-wordmark' }, 'EvonBot');
    }
    return {
      inject: ['slots'],
      apply(ctx) {
        ctx.slots.inject('plugins.bundle.config', () =>
          ctx.slots.register(
            { name: 'plugins.bundle.config', key: '@evoninfer/work-browser' },
            () =>
              h(
                'section',
                null,
                h(
                  'p',
                  null,
                  'Use a private browser from any Work conversation. Approve a site once or add it to your allowed websites.',
                ),
                h(
                  'button',
                  {
                    type: 'button',
                    onClick: () => {
                      // Only a request to display the dialog crosses the frame.
                      parent.postMessage('evonwork-show-permissions', '*');
                    },
                  },
                  'Manage allowed websites',
                ),
              ),
          ),
        );
        for (const [slot, component] of [
          ['sidebar.brand.mark', mark],
          ['sidebar.brand.name', name],
          ['conversation.hero.brand.mark', mark],
        ]) {
          ctx.slots.inject(slot, () =>
            ctx.slots.register({ name: slot, priority: 100 }, component),
          );
        }
      },
    };
  },
});
