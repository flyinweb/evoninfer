// Interactive comparisons use the published Q-104 fixture entirely offline.
const directions = [...document.querySelectorAll('.direction')];
const links = [...document.querySelectorAll('.gallery-head nav a')];
function selectDirection() {
  const id =
    directions.find((el) => '#' + el.id === location.hash)?.id || 'refract';
  directions.forEach((el) => el.classList.toggle('active', el.id === id));
  links.forEach((el) => {
    if (el.hash === '#' + id) el.setAttribute('aria-current', 'page');
    else el.removeAttribute('aria-current');
  });
}
window.addEventListener('hashchange', selectDirection);
selectDirection();

const grip = document.querySelector('.grip');
const lens = grip.closest('.lens');
const stage = lens.parentElement;
let origin;
function moveLens(left, top) {
  lens.style.left =
    Math.max(0, Math.min(stage.clientWidth - lens.offsetWidth, left)) + 'px';
  lens.style.top =
    Math.max(0, Math.min(stage.clientHeight - lens.offsetHeight, top)) + 'px';
}
grip.onpointerdown = (event) => {
  if (getComputedStyle(lens).position !== 'absolute') return;
  origin = [event.clientX - lens.offsetLeft, event.clientY - lens.offsetTop];
  grip.setPointerCapture(event.pointerId);
};
grip.onpointermove = (event) => {
  if (origin) moveLens(event.clientX - origin[0], event.clientY - origin[1]);
};
grip.onlostpointercapture = () => (origin = undefined);
grip.onkeydown = (event) => {
  const delta = {
    ArrowLeft: [-12, 0],
    ArrowRight: [12, 0],
    ArrowUp: [0, -12],
    ArrowDown: [0, 12],
  }[event.key];
  if (!delta || getComputedStyle(lens).position !== 'absolute') return;
  event.preventDefault();
  moveLens(lens.offsetLeft + delta[0], lens.offsetTop + delta[1]);
};
window.addEventListener('resize', () => {
  lens.style.removeProperty('left');
  lens.style.removeProperty('top');
});

const runs = [
  {
    title: 'Tool call',
    file: 'tool-call.json',
    data: { name: 'read_ci_run', arguments: { ticket: 'Q-104' } },
  },
  {
    title: 'Tool response',
    file: 'tool-result.json',
    data: { status: 'passed', receipt: 'ev-104-cedar' },
  },
];
function showRun(index) {
  const run = runs[index];
  document.querySelector('#source-tab').textContent = run.file;
  document.querySelector('#source-heading').textContent = run.title;
  document.querySelector('#source-code code').textContent = JSON.stringify(
    run.data,
    null,
    2,
  )
    .split('\n')
    .map((l, i) => String(i + 1).padStart(2, '0') + '   ' + l)
    .join('\n');
  document
    .querySelectorAll('[data-run]')
    .forEach((el, i) => el.setAttribute('aria-pressed', i === index));
}
document
  .querySelectorAll('[data-run]')
  .forEach((el, i) => (el.onclick = () => showRun(i)));
showRun(1);

const steps = [
  [
    'Review the request',
    'Confirm which CI run the user asked the agent to inspect.',
    'Requested ticket',
    'Q-104',
    'Playground',
    'Agent tool',
    'The user asked for both the status and the receipt.',
  ],
  [
    'Inspect the tool',
    'Check the tool name and arguments before reading the returned evidence.',
    'Fixture tool',
    'read_ci_run',
    'Argument',
    'ticket = Q-104',
    'The fixture returned one status and one receipt.',
  ],
  [
    'Verify the receipt',
    'Compare the assistant’s answer with the receipt returned by the local CI fixture.',
    'Tool receipt',
    'ev-104-cedar',
    'Ticket Q-104',
    '✓  Status passed',
    'The assistant returned the same status and receipt.',
  ],
];
document.querySelectorAll('[data-step]').forEach(
  (button, i) =>
    (button.onclick = () => {
      document.querySelector('#guide-index').textContent =
        'Step ' + (i + 1) + ' of 3';
      [
        'guide-title',
        'guide-copy',
        'evidence-label',
        'evidence-main',
        'evidence-left',
        'evidence-right',
        'guide-proof',
      ].forEach(
        (id, k) => (document.getElementById(id).textContent = steps[i][k]),
      );
      document
        .querySelectorAll('[data-step]')
        .forEach((el, k) => el.setAttribute('aria-pressed', i === k));
    }),
);

const menu = document.querySelector('#aqua-menu');
const initialMenu = menu.innerHTML;
let openPanel = 'more';
function openAdaptive(panel) {
  openPanel = openPanel === panel ? '' : panel;
  menu.hidden = !openPanel;
  if (openPanel === 'more') menu.innerHTML = initialMenu;
  if (openPanel === 'request')
    menu.innerHTML =
      '<span>Tool arguments</span><code>{"ticket":"Q-104"}</code>';
  if (openPanel === 'receipt')
    menu.innerHTML = '<span>Returned receipt</span><code>ev-104-cedar</code>';
  document
    .querySelectorAll('.floating-actions button')
    .forEach((el) =>
      el.setAttribute('aria-expanded', String(openPanel === el.dataset.panel)),
    );
}
document.querySelector('#adaptive').onclick = (event) => {
  const trigger = event.target.closest('[data-panel]');
  if (trigger) openAdaptive(trigger.dataset.panel);
};
