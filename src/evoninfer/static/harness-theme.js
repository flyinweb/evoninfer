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
  root.dataset.inference = e.data.local === true ? 'local' : 'remote';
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

// Offer a project picker only for file work. Neither a suggestion nor
// model output can grant access or submit a prompt.
const fileIntent =
  /(?:read|edit|open|write|save|search|scan|inspect|summari[sz]e|list)\b.{0,60}(?:files?\b|folders?\b|directory|repository|repo\b|project|\.[a-z0-9]{1,8}\b)|(?:读|写|查看|打开|搜索|修改|保存|总结|分析).{0,36}(?:目录|项目|文件|仓库|代码库|\.[a-z0-9]{1,8}\b)/i;
function workShortcuts() {
  const card = document.querySelector('[data-composer-card]');
  if (
    !card ||
    !card.parentElement ||
    card.nextElementSibling?.classList.contains('evon-starters')
  )
    return;
  const group = document.createElement('div');
  group.className = 'evon-starters';
  const zh =
    document.documentElement.lang.startsWith('zh') ||
    navigator.language.startsWith('zh');
  const copy = (en, cn) => (zh ? cn : en);
  function add(label, run) {
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = label;
    b.addEventListener('click', run);
    group.append(b);
    return b;
  }
  function draft(prompt) {
    const editor = card.querySelector('[contenteditable=true]');
    if (!editor) return;
    editor.focus();
    if (!editor.innerText.trim())
      document.execCommand('insertText', false, prompt);
  }
  add(copy('Draft an email', '起草邮件'), () =>
    draft(
      copy(
        'Write a short, friendly email about ',
        '帮我写一封简短友好的邮件，主题是',
      ),
    ),
  );
  add(copy('Make a plan', '制定计划'), () =>
    draft(
      copy(
        'Break this goal into three concrete steps: ',
        '把这个目标拆成三个可执行的步骤：',
      ),
    ),
  );
  const folder = add(copy('Work with a folder…', '使用本机文件夹…'), () => {
    const picker = document.querySelector('[data-evon-add-folder]');
    if (picker) picker.click();
    else
      note.textContent = copy(
        'Open the sidebar and select Add workspace to choose a folder.',
        '打开侧栏，点「添加工作区」选择文件夹。',
      );
  });
  const note = document.createElement('small');
  const idle = copy(
    'Chats are saved on this device. Review tool requests before approving.',
    '对话保存在本机。请在授权前核对工具请求。',
  );
  note.setAttribute('role', 'status');
  note.textContent = idle;
  group.append(note);
  card.after(group);
  function updateHint() {
    const show = fileIntent.test(
      card.querySelector('[contenteditable=true]')?.innerText || '',
    );
    const start = Boolean(
      document.querySelector('[data-slot="conversation.hero.brand.mark"]'),
    );
    group.hidden = !start && !show;
    for (const b of group.querySelectorAll('button'))
      b.hidden = b !== folder && !start;
    folder.classList.toggle('relevant', show);
    const message = show
      ? copy(
          'Need files from another folder? Choose it to start a chat there. Only choose a project you trust.',
          '要访问其他目录？选择可信的项目文件夹，在那里新建对话。',
        )
      : idle;
    if (note.textContent !== message) note.textContent = message;
  }
  group.updateHint = updateHint;
  new MutationObserver(updateHint).observe(card, {
    subtree: true,
    childList: true,
    characterData: true,
  });
  updateHint();
}
let scheduled = false;
new MutationObserver(() => {
  if (scheduled) return;
  scheduled = true;
  requestAnimationFrame(() => {
    scheduled = false;
    workShortcuts();
    for (const group of document.querySelectorAll('.evon-starters')) {
      if (!group.previousElementSibling?.matches('[data-composer-card]'))
        group.remove();
      else group.updateHint?.();
    }
  });
}).observe(document.body, { subtree: true, childList: true });
workShortcuts();
