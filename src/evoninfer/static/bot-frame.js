const frame = document.querySelector('iframe');
const destination = new URL(frame.src).origin;
function appearance() {
  const data = parent.document.documentElement.dataset;
  frame.contentWindow.postMessage(
    {
      type: 'evoninfer-appearance',
      local: data.inference === 'local',
      tone: data.tone,
      material: data.material,
    },
    destination,
  );
}
frame.addEventListener('load', appearance);
new MutationObserver(appearance).observe(parent.document.documentElement, {
  attributes: true,
  attributeFilter: ['data-tone', 'data-material', 'data-inference'],
});

window.addEventListener('message', (e) => {
  if (
    e.origin === destination &&
    e.source === frame.contentWindow &&
    (e.data === 'evonwork-show-permissions' ||
      e.data?.type === 'evonwork-show-permissions')
  )
    parent.postMessage(
      { type: 'evonwork-show-permissions', site: e.data.site },
      location.origin,
    );
  if (
    e.origin === location.origin &&
    e.source === parent &&
    e.data === 'evoninfer-sidebar'
  )
    frame.contentWindow.postMessage({ type: 'evoninfer-sidebar' }, destination);
});
