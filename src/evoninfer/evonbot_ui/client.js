// Use the Harness client module contract and its public composition slots.
window.__ModuleLoader__.load({
  id: '@evoninfer/evonbot-ui',
  factory(require) {
    const h = require('react').createElement;
    function mark({ size = 32 }) {
      return h('img', {
        src: '/_evoninfer/brand.png',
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
                  'Browse all websites in a private session, or ask before visiting new sites. Work does not import your personal browser logins.',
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
                  'Work permissions',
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
