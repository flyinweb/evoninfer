'use strict';

const compactTabs = window.matchMedia('(max-width: 800px)');
const compactNav = window.matchMedia(
  '(max-width: 800px), (pointer: coarse) and (max-height: 500px)',
);
const panels = new Map();
const navigation = document.querySelector('#navigation');
const menuButton = document.querySelector('.menu-toggle');
const scrim = document.querySelector('.menu-scrim');
const workload = document.querySelector('#workload-choice');
let defaultWorkload;
document.documentElement.classList.add('enhanced');

const botName = document.querySelector('#bot-name');
const previewName = document.querySelector('[data-bot-name]');
function showBotName() {
  previewName.textContent = botName.value.trim() || botName.placeholder;
}
botName.disabled = false;
botName.addEventListener('input', showBotName);
window.addEventListener('pageshow', showBotName);

const networkFigure = document.querySelector('.shared-art');
const networkPicker = networkFigure.querySelector('.network-picker');
const networkPhoto = networkFigure.querySelector('img');
const networkSource = networkFigure.querySelector('source');
const networkHotspots = networkFigure.querySelector('.network-hotspots');
const networkCaption = networkFigure.querySelector('.network-description');
const overviewCaption = networkCaption.textContent.trim();
const overviewAlt = networkPhoto.alt;
const mobileMedia = networkSource.media;
function showNetworkView() {
  const choice = networkPicker.querySelector('input:checked');
  const overview = choice.value === 'network';
  networkFigure.dataset.networkView = choice.value;
  networkHotspots.hidden = !overview;
  networkSource.media = overview ? mobileMedia : 'not all';
  networkCaption.textContent = overview
    ? overviewCaption
    : choice.dataset.caption;
  networkPhoto.alt = overview ? overviewAlt : '';
}
networkPicker.hidden = false;
networkPicker.addEventListener('change', showNetworkView);
window.addEventListener('pageshow', showNetworkView);
showNetworkView();

function selections() {
  return Array.from(
    document.querySelectorAll('[data-tab][aria-selected="true"]'),
    (link) => link.hash.slice(1),
  );
}

function rememberPanels() {
  history.replaceState({ ...history.state, evonPanels: selections() }, '');
}

function pushPanel(id) {
  if (location.hash !== '#' + id) {
    rememberPanels();
    panels.get(id).show();
    history.pushState({ evonPanels: selections() }, '', '#' + id);
  } else panels.get(id).show();
}

for (const capture of document.querySelectorAll('[data-expand]')) {
  const image = capture.querySelector('img');
  const status = document.createElement('span');
  status.className = 'capture-state';
  status.hidden = image.complete && image.naturalWidth > 0;
  status.textContent = 'Loading screenshot…';
  capture.append(status);
  image.addEventListener('load', () => {
    status.hidden = true;
  });
  image.addEventListener('error', () => {
    status.textContent = 'Screenshot unavailable · Open image';
    status.hidden = false;
    capture.dataset.unavailable = 'true';
  });
}

for (const group of document.querySelectorAll('[data-tabs]')) {
  const list = group.querySelector('[data-tablist]');
  const links = Array.from(list.querySelectorAll('[data-tab]'));
  const items = links.map((link) => ({
    link,
    panel: document.getElementById(link.hash.slice(1)),
  }));
  const chooser = group.querySelector('#workload-choice');
  if (chooser) {
    defaultWorkload = items[0].panel.id;
    for (const { link, panel } of items) {
      chooser.add(new Option(link.textContent.trim(), panel.id));
    }
    chooser.addEventListener('change', () => pushPanel(chooser.value));
  }

  function activate(active) {
    for (const item of items) {
      const selected = item === active;
      item.link.setAttribute('aria-selected', String(selected));
      item.link.tabIndex = selected ? 0 : -1;
      item.panel.hidden = !selected;
    }
    if (chooser) chooser.value = active.panel.id;
    const screenshot = active.panel.querySelector(
      '[data-expand] img, .hero-art img',
    );
    if (screenshot) screenshot.loading = 'eager';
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
    const tabScrollTarget = group.classList.contains('hero') ? group : list;
    panels.set(item.panel.id, {
      show: () => activate(item),
      scroll: () =>
        (chooser?.offsetHeight
          ? chooser.parentElement
          : tabScrollTarget
        ).scrollIntoView({
          block: 'start',
        }),
    });
    item.link.addEventListener('click', (event) => {
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey)
        return;
      event.preventDefault();
      pushPanel(item.panel.id);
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

const fourClientChart = document.getElementById('four-client');
panels.set(fourClientChart.id, {
  show: panels.get('mac-runtimes').show,
  scroll: () => fourClientChart.scrollIntoView({ block: 'start' }),
});

function drawMenu(open) {
  navigation.classList.toggle('open', open);
  scrim.hidden = !open;
  for (const region of document.querySelectorAll('main, footer'))
    if (region.inert !== open) region.inert = open;
  menuButton.setAttribute('aria-expanded', String(open));
  menuButton.setAttribute(
    'aria-label',
    open ? 'Close navigation' : 'Open navigation',
  );
  menuButton
    .querySelector('use')
    .setAttribute('href', open ? '#i-close' : '#i-menu');
}

function dismissMenu() {
  drawMenu(false);
  menuButton.focus({ preventScroll: true });
  if (history.state?.evonMenu) history.back();
}

menuButton.addEventListener('click', () => {
  if (navigation.classList.contains('open')) {
    dismissMenu();
  } else {
    rememberPanels();
    history.pushState({ evonMenu: true }, '');
    drawMenu(true);
    navigation.querySelector('a').focus({ preventScroll: true });
  }
});
scrim.addEventListener('click', dismissMenu);
document.addEventListener('keydown', (event) => {
  if (event.key === 'Escape' && navigation.classList.contains('open'))
    dismissMenu();
});
compactNav.addEventListener('change', () => {
  if (!compactNav.matches && navigation.classList.contains('open'))
    dismissMenu();
});

const projectChoice = document.querySelector('#project-choice');
const projects = new Map();
for (const row of document.querySelectorAll(
  '.compare-table tbody tr:not(.own)',
)) {
  const name =
    row.dataset.project ||
    row.querySelector('th').firstChild.textContent.trim();
  const slug = name
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/-$/, '');
  projects.set(slug, row);
  projectChoice.add(new Option(name, slug));
}
function showComparison(slug) {
  const selected = projects.has(slug) ? slug : '';
  projectChoice.value = selected;
  for (const [id, row] of projects)
    row.hidden = Boolean(selected && id !== selected);
}
projectChoice.addEventListener('change', () => {
  const peer = projectChoice.value;
  showComparison(peer);
  const hash = peer ? '#compare-' + peer : '#compare';
  if (location.hash !== hash) history.pushState(null, '', hash);
});

const viewer = document.querySelector('#viewer');
const viewerImage = document.querySelector('#viewer-image');
const viewContent = viewer.querySelector('.viewer-content');
const zoom = document.querySelector('#zoom');
const closeViewer = viewer.querySelector('.icon-btn');
const captures = Array.from(document.querySelectorAll('[data-expand]'));
let opener;
let currentCapture = 0;
let returningTo;
let returnFocus;
let touchStart;

function resetZoom() {
  viewer.classList.remove('actual-size');
  zoom.setAttribute('aria-pressed', 'false');
  zoom.textContent = 'Actual size';
  viewContent.scrollTo(0, 0);
}

function displayScreenshot(index) {
  currentCapture = index;
  const link = captures[index];
  const figure = link.closest('figure');
  const thumbnail = link.querySelector('img');
  viewerImage.src = thumbnail.currentSrc || link.href;
  viewerImage.alt = thumbnail.alt;
  viewer.querySelector('#viewer-title').textContent =
    figure.querySelector('h3').textContent;
  viewer.querySelector('#viewer-position').textContent =
    index + 1 + ' of ' + captures.length;
  resetZoom();
  if (!viewer.open) {
    opener ??= link;
    viewer.showModal();
    closeViewer.focus({ preventScroll: true });
  }
}

function stepScreenshot(offset) {
  const index = (currentCapture + offset + captures.length) % captures.length;
  const id = captures[index].closest('figure').id;
  history.replaceState(history.state, '', '#preview-' + id);
  displayScreenshot(index);
}

function dismissViewer() {
  if (history.state?.evonPreview) {
    returningTo = history.state.evonReturn;
    returnFocus = opener;
    viewer.close();
    history.back();
  } else {
    const id = captures[currentCapture].closest('figure').id;
    history.replaceState(null, '', '#' + id);
    syncLocation(true);
  }
}

function syncLocation(scroll) {
  const id = location.hash.slice(1);
  const preview = captures.findIndex(
    (link) => 'preview-' + link.closest('figure').id === id,
  );
  if (preview >= 0 && viewer.showModal) {
    if (!viewer.open) {
      const figure = captures[preview].closest('figure');
      const panel = panels.get(figure.id);
      panel?.show();
      if (scroll) {
        if (panel) panel.scroll();
        else figure.scrollIntoView({ block: 'start' });
      }
    }
    displayScreenshot(preview);
    return;
  }
  const remembered = history.state?.evonPanels;
  remembered?.forEach((panelId) => panels.get(panelId)?.show());
  if (id === 'compare' || id.startsWith('compare-')) {
    showComparison(id.slice('compare-'.length));
    if (scroll && id !== 'compare')
      projectChoice.parentElement.scrollIntoView({ block: 'start' });
  }
  const wasOpen = viewer.open;
  if (wasOpen) viewer.close();
  const entry = panels.get(id);
  if (entry) {
    entry.show();
    if (scroll && !wasOpen) entry.scroll();
  } else if (!remembered && id === 'agent-lab')
    panels.get(defaultWorkload).show();
  else if (!remembered && id === 'product')
    panels.get(captures[0].closest('figure').id).show();
}
window.addEventListener('popstate', () =>
  drawMenu(Boolean(compactNav.matches && history.state?.evonMenu)),
);
window.addEventListener('hashchange', () => {
  const scroll = location.hash !== returningTo;
  const trigger = returnFocus || (viewer.open ? opener : null);
  returnFocus = undefined;
  returningTo = undefined;
  syncLocation(scroll);
  if (trigger && !viewer.open)
    requestAnimationFrame(() => {
      if (!viewer.open && trigger.offsetHeight)
        trigger.focus({ preventScroll: true });
    });
});
window.addEventListener('pageshow', () =>
  drawMenu(Boolean(compactNav.matches && history.state?.evonMenu)),
);
for (const link of document.querySelectorAll(
  'a:not([data-tab]):not([data-expand])',
)) {
  link.addEventListener('click', (event) => {
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey)
      return;
    if (navigation.classList.contains('open')) {
      drawMenu(false);
      if (link.getAttribute('href').startsWith('#')) {
        event.preventDefault();
        history.replaceState(null, '', link.hash);
        syncLocation(false);
        const target = document.getElementById(link.hash.slice(1));
        target.scrollIntoView({ block: 'start' });
        const heading = target.querySelector('h1,h2') ?? target;
        heading.tabIndex = -1;
        heading.focus({ preventScroll: true });
        return;
      }
      history.replaceState(null, '');
    }
    if (
      link.hash &&
      link.origin === location.origin &&
      link.pathname === location.pathname
    ) {
      if (link.hash === '#agent-lab') panels.get(defaultWorkload).show();
      else {
        const id = link.hash.slice(1);
        const panel = document.getElementById(id);
        const entry = panels.get(id);
        if (entry && panel.getAttribute('role') === 'tabpanel') {
          event.preventDefault();
          pushPanel(id);
          entry.scroll();
          document
            .getElementById(panel.getAttribute('aria-labelledby'))
            .focus({ preventScroll: true });
        } else entry?.show();
      }
    }
  });
}
for (const [index, link] of captures.entries()) {
  link.addEventListener('click', (event) => {
    if (
      !viewer.showModal ||
      link.dataset.unavailable ||
      event.metaKey ||
      event.ctrlKey ||
      event.shiftKey ||
      event.altKey
    )
      return;
    event.preventDefault();
    rememberPanels();
    opener = link;
    history.pushState(
      { evonPreview: true, evonReturn: location.hash },
      '',
      '#preview-' + link.closest('figure').id,
    );
    displayScreenshot(index);
  });
}
zoom.addEventListener('click', () => {
  if (viewer.classList.contains('actual-size')) resetZoom();
  else {
    viewer.classList.add('actual-size');
    zoom.setAttribute('aria-pressed', 'true');
    zoom.textContent = 'Fit to window';
  }
});
document
  .querySelector('#viewer-prev')
  .addEventListener('click', () => stepScreenshot(-1));
document
  .querySelector('#viewer-next')
  .addEventListener('click', () => stepScreenshot(1));
viewer.addEventListener('keydown', (event) => {
  if (
    !viewer.classList.contains('actual-size') &&
    ['ArrowLeft', 'ArrowRight'].includes(event.key)
  ) {
    event.preventDefault();
    stepScreenshot(event.key === 'ArrowLeft' ? -1 : 1);
  }
});
viewContent.addEventListener(
  'touchstart',
  (event) => {
    touchStart =
      event.touches.length === 1 &&
      !viewer.classList.contains('actual-size') &&
      (window.visualViewport?.scale ?? 1) <= 1
        ? [event.touches[0].clientX, event.touches[0].clientY]
        : null;
  },
  { passive: true },
);
viewContent.addEventListener('touchcancel', () => {
  touchStart = null;
});
viewContent.addEventListener(
  'touchend',
  (event) => {
    if (!touchStart || event.touches.length) return;
    const dx = event.changedTouches[0].clientX - touchStart[0];
    const dy = event.changedTouches[0].clientY - touchStart[1];
    touchStart = null;
    if (Math.abs(dx) > 55 && Math.abs(dx) > 2 * Math.abs(dy))
      stepScreenshot(dx < 0 ? 1 : -1);
  },
  { passive: true },
);
closeViewer.addEventListener('click', dismissViewer);
viewer.addEventListener('cancel', (event) => {
  event.preventDefault();
  dismissViewer();
});
viewer.addEventListener('click', (event) => {
  if (event.target !== viewer) return;
  const r = viewer.getBoundingClientRect();
  if (
    event.clientX < r.left ||
    event.clientX > r.right ||
    event.clientY < r.top ||
    event.clientY > r.bottom
  )
    dismissViewer();
});
viewer.addEventListener('close', () => {
  if (viewer.open) return;
  resetZoom();
  viewerImage.removeAttribute('src');
  if (opener?.offsetHeight) opener.focus({ preventScroll: true });
  opener = undefined;
});
syncLocation(true);

const shareSetup = document.querySelector('#share-setup');
const setupLink = document.querySelector('#setup-link');
const setupUrl =
  document.querySelector('link[rel="canonical"]').href + '#start';
shareSetup.parentElement.hidden = false;
shareSetup.textContent = navigator.share
  ? 'Share Mac setup'
  : 'Copy Mac setup link';
shareSetup.addEventListener('click', async () => {
  try {
    if (navigator.share) {
      await navigator.share({ title: 'Build EvonWork for Mac', url: setupUrl });
    } else {
      await navigator.clipboard.writeText(setupUrl);
      shareSetup.textContent = 'Setup link copied';
      document.querySelector('#status').textContent = 'Mac setup link copied.';
    }
  } catch (error) {
    if (error.name === 'AbortError') return;
    setupLink.hidden = false;
    setupLink.value = setupUrl;
    setupLink.focus();
    setupLink.select();
  }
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
