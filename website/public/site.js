'use strict';

const compactTabs = window.matchMedia('(max-width: 800px)');
const panels = new Map();
const navigation = document.querySelector('#navigation');
const menuButton = document.querySelector('.menu-toggle');
document.documentElement.classList.add('enhanced');

for (const group of document.querySelectorAll('[data-tabs]')) {
  const list = group.querySelector('[data-tablist]');
  const links = Array.from(list.querySelectorAll('[data-tab]'));
  const items = links.map((link) => ({
    link,
    panel: document.getElementById(link.hash.slice(1)),
  }));

  function activate(active) {
    for (const item of items) {
      const selected = item === active;
      item.link.setAttribute('aria-selected', String(selected));
      item.link.tabIndex = selected ? 0 : -1;
      item.panel.hidden = !selected;
    }
  }

  function setOrientation() {
    const vertical = list.hasAttribute('data-vertical') && !compactTabs.matches;
    list.setAttribute('aria-orientation', vertical ? 'vertical' : 'horizontal');
  }

  list.setAttribute('role', 'tablist');
  setOrientation();
  compactTabs.addEventListener('change', setOrientation);
  for (const [index, item] of items.entries()) {
    item.link.setAttribute('role', 'tab');
    item.link.setAttribute('aria-controls', item.panel.id);
    item.panel.setAttribute('role', 'tabpanel');
    item.panel.setAttribute('aria-labelledby', item.link.id);
    item.panel.tabIndex = 0;
    panels.set(item.panel.id, { show: () => activate(item), list });
    item.link.addEventListener('click', (event) => {
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey)
        return;
      event.preventDefault();
      activate(item);
      history.replaceState(null, '', item.link.hash);
    });
    item.link.addEventListener('keydown', (event) => {
      const vertical = list.getAttribute('aria-orientation') === 'vertical';
      const previous = vertical ? 'ArrowUp' : 'ArrowLeft';
      const next = vertical ? 'ArrowDown' : 'ArrowRight';
      let target;
      if (event.key === previous)
        target = (index + items.length - 1) % items.length;
      else if (event.key === next) target = (index + 1) % items.length;
      else if (event.key === 'Home') target = 0;
      else if (event.key === 'End') target = items.length - 1;
      else return;
      event.preventDefault();
      items[target].link.focus();
      items[target].link.click();
    });
  }
  activate(items[0]);
}

function revealHash(scroll) {
  const id = window.location.hash.slice(1);
  const entry = panels.get(id);
  if (entry) {
    entry.show();
    if (scroll) entry.list.scrollIntoView({ block: 'start' });
  } else if (id === 'agent-lab') {
    panels.get('concurrent').show();
  }
}
revealHash(true);
window.addEventListener('hashchange', () => revealHash(true));
for (const link of document.querySelectorAll('a[href^="#"]:not([data-tab])')) {
  link.addEventListener('click', () => {
    const id = link.hash.slice(1);
    if (id === 'agent-lab') panels.get('concurrent').show();
    else panels.get(id)?.show();
  });
}

function closeMenu() {
  navigation.classList.remove('open');
  menuButton.setAttribute('aria-expanded', 'false');
  menuButton.setAttribute('aria-label', 'Open navigation');
}
menuButton.addEventListener('click', () => {
  const open = navigation.classList.toggle('open');
  menuButton.setAttribute('aria-expanded', String(open));
  menuButton.setAttribute(
    'aria-label',
    open ? 'Close navigation' : 'Open navigation',
  );
});
document.addEventListener('click', (event) => {
  if (
    !event.target.closest('.menu-toggle') &&
    navigation.classList.contains('open')
  )
    closeMenu();
});
document.addEventListener('keydown', (event) => {
  if (event.key === 'Escape' && navigation.classList.contains('open')) {
    closeMenu();
    menuButton.focus();
  }
});
window.matchMedia('(max-width: 640px)').addEventListener('change', closeMenu);

const viewer = document.querySelector('#viewer');
const viewerImage = document.querySelector('#viewer-image');
const zoom = document.querySelector('#zoom');
const closeViewer = viewer.querySelector('.icon-btn');
let opener;
for (const link of document.querySelectorAll('[data-expand]')) {
  link.addEventListener('click', (event) => {
    if (
      !viewer.showModal ||
      event.metaKey ||
      event.ctrlKey ||
      event.shiftKey ||
      event.altKey
    )
      return;
    event.preventDefault();
    opener = link;
    viewerImage.src = link.href;
    viewerImage.alt = link.querySelector('img').alt;
    viewer.querySelector('#viewer-title').textContent = link
      .closest('figure')
      .querySelector('h3').textContent;
    viewer.showModal();
    closeViewer.focus();
  });
}
zoom.addEventListener('click', () => {
  const expanded = viewer.classList.toggle('actual-size');
  zoom.setAttribute('aria-pressed', String(expanded));
  zoom.textContent = expanded ? 'Fit to window' : 'Actual size';
});
closeViewer.addEventListener('click', () => viewer.close());
viewer.addEventListener('click', (event) => {
  if (event.target === viewer) {
    const r = viewer.getBoundingClientRect();
    if (
      event.clientX < r.left ||
      event.clientX > r.right ||
      event.clientY < r.top ||
      event.clientY > r.bottom
    )
      viewer.close();
  }
});
viewer.addEventListener('close', () => {
  viewer.classList.remove('actual-size');
  zoom.setAttribute('aria-pressed', 'false');
  zoom.textContent = 'Actual size';
  viewerImage.removeAttribute('src');
  opener?.focus();
});

const copy = document.querySelector('#copy-start');
let copyTimer;
copy.addEventListener('click', async () => {
  const command = document.querySelector('#start-command');
  const label = copy.querySelector('span');
  const status = document.querySelector('#status');
  try {
    await navigator.clipboard.writeText(command.textContent);
    label.textContent = 'Copied';
    status.textContent = 'Launch commands copied.';
  } catch {
    const range = document.createRange();
    range.selectNodeContents(command);
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    label.textContent = 'Text selected';
    status.textContent = 'Commands selected. Use your system copy command.';
  }
  clearTimeout(copyTimer);
  copyTimer = setTimeout(() => {
    label.textContent = 'Copy';
    status.textContent = '';
  }, 3000);
});
