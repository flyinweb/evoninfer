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
