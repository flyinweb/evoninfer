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
  document.body.toggleAttribute(
    'data-ds-dark-theme',
    root.dataset.evoninferTone === 'dark',
  );
});
