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

// Review only opens the owner's dialog. A chat message can never add a site.
const assistant = '[data-chat-flow-kind="assistant-step"][data-chat-turn]';
function reviewWebsite(p) {
  if (p.closest('pre, code') || p.querySelector('.work-site-review')) return;
  const text = p.textContent.trim();
  let site = '';
  const reply = text.match(
    /^Website (?:access declined|approval unavailable|approval cancelled)(?: for (https?:\/\/\S+))?\. I stopped before making this request\./,
  );
  if (reply) {
    site = reply[1] || '';
  } else if (text.startsWith('<tool_call>')) {
    // Old saved replies sometimes contain a literal call after a refusal.
    // Require both the exact call shape and an error from this assistant turn.
    const legacy = text.match(
      /^<tool_call>\s*<function=browser_open>\s*<parameter=url>\s*(https?:\/\/[^\s<>]+)\s*<\/parameter>\s*<\/function>\s*<\/tool_call>$/,
    );
    if (!legacy || p.closest('blockquote') || p.querySelector('code')) return;
    const turn = p.closest(assistant).dataset.chatTurn;
    const refused = Array.from(document.querySelectorAll(assistant)).some(
      (step) =>
        step.dataset.chatTurn === turn &&
        step.textContent.includes('Error: The site was not approved.'),
    );
    if (!refused) return;
    try {
      site = new URL(legacy[1]).origin;
    } catch {
      return;
    }
    p.textContent =
      'Website access was declined. Review this site or ask me to try again.';
  } else return;
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'work-site-review';
  button.textContent = site ? 'Review website' : 'Work permissions';
  button.addEventListener('click', () => {
    parent.postMessage({ type: 'evonwork-show-permissions', site }, '*');
  });
  p.append(button);
}
function inspectReply(node) {
  const el = node.nodeType === Node.ELEMENT_NODE ? node : node.parentElement;
  if (!el || el.closest('.work-site-review')) return;
  const p = el.closest('p');
  if (p?.closest(assistant)) reviewWebsite(p);
  else if (!p && el.firstElementChild)
    el.querySelectorAll(assistant + ' p').forEach(reviewWebsite);
}
new MutationObserver((records) => {
  for (const mutation of records) {
    if (mutation.type === 'characterData') inspectReply(mutation.target);
    else mutation.addedNodes.forEach(inspectReply);
  }
}).observe(document.body, {
  childList: true,
  subtree: true,
  characterData: true,
});
inspectReply(document.body);
