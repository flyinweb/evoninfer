// The upstream presenter can restore its own saved theme after frame load.
// Keep its body selectors in sync with the appearance chosen in EvonWork.
function syncTone() {
  const tone = document.documentElement.dataset.evoninferTone;
  if (tone)
    document.body.toggleAttribute('data-ds-dark-theme', tone === 'dark');
}
new MutationObserver(syncTone).observe(document.body, {
  attributes: true,
  attributeFilter: ['data-ds-dark-theme'],
});
// Only the authenticated, direct Studio wrapper may update presentation.
window.addEventListener('message', (e) => {
  if (
    e.source !== window.parent ||
    !/^http:\/\/(localhost|127\.0\.0\.1):\d+$/.test(e.origin)
  )
    return;
  if (e.data?.type === 'evoninfer-sidebar') {
    document.querySelector('[data-sidebar-toggle]')?.click();
    return;
  }
  if (e.data?.type !== 'evoninfer-appearance') return;
  const root = document.documentElement;
  root.dataset.evoninferTone = e.data.tone === 'light' ? 'light' : 'dark';
  root.dataset.evoninferMaterial =
    e.data.material === 'solid' ? 'solid' : 'system';
  // Use the upstream palette for dialogs, code, menus and form controls as well.
  syncTone();
});
