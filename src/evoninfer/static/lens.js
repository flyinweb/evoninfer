import { html, icon } from './ui.js';
import { solid } from './signal.js';

export function handle() {
  return html`<canvas class="lens-rim" aria-hidden="true"></canvas>
    <div class="lens-handle">
      <button
        class="lens-grip"
        type="button"
        title="Drag or use arrow keys to move. Home resets."
        aria-label="Move inspector"
      >
        <i></i></button
      ><button
        class="lens-reset"
        type="button"
        title="Reset inspector position"
        aria-label="Reset inspector position"
      >
        ${icon('refresh')}
      </button>
    </div>`;
}
const positions = new Map();
const compact = matchMedia('(max-width:990px)');
const reduce = matchMedia('(prefers-reduced-motion:reduce)');
let disconnect;
export function attachLens(panel, key) {
  disconnect?.();
  disconnect = null;
  if (!panel) return;
  let [x, y] = positions.get(key) || [0, 0];
  let active,
    frame = 0,
    animation;
  const grip = panel.querySelector('.lens-grip'),
    canvas = panel.querySelector('.lens-rim');
  const scene = document.getElementById('studio-scene'),
    ctx = canvas.getContext('2d');
  const ac = new AbortController();
  const on = (target, type, listener, opts = {}) =>
    target.addEventListener(type, listener, { ...opts, signal: ac.signal });
  function paint() {
    frame = 0;
    if (
      !ctx ||
      !panel.getClientRects().length ||
      solid.matches ||
      document.documentElement.dataset.material === 'solid'
    )
      return;
    const rect = panel.getBoundingClientRect(),
      w = rect.width,
      h = rect.height;
    const scale = Math.min(devicePixelRatio, 1.5, 1200 / Math.max(w, h));
    const cw = Math.round(w * scale),
      ch = Math.round(h * scale);
    if (cw < 8 || ch < 8) return;
    if (canvas.width !== cw || canvas.height !== ch) {
      canvas.width = cw;
      canvas.height = ch;
    }
    ctx.setTransform(cw / w, 0, 0, ch / h, 0, 0);
    ctx.clearRect(0, 0, w, h);
    // Snell's law maps the curved lip to a displaced sample of the actual scene.
    const rim = Math.min(10, w / 10, h / 10),
      radius = 22;
    for (let layer = 0; layer < 8; layer++) {
      const inset = (rim * layer) / 8,
        next = (rim * (layer + 1)) / 8;
      const angle = (1 - layer / 8) * 1.13;
      const distance = 17 * Math.tan(angle - Math.asin(Math.sin(angle) / 1.46));
      ctx.save();
      ctx.beginPath();
      ctx.roundRect(inset, inset, w - 2 * inset, h - 2 * inset, radius - inset);
      ctx.roundRect(next, next, w - 2 * next, h - 2 * next, radius - next);
      ctx.clip('evenodd');
      const sx = scene.width / innerWidth,
        sy = scene.height / innerHeight;
      ctx.globalAlpha = 0.35 + 0.38 * (1 - layer / 8);
      ctx.drawImage(
        scene,
        (rect.left - distance) * sx,
        (rect.top - distance) * sy,
        (w + 2 * distance) * sx,
        (h + 2 * distance) * sy,
        0,
        0,
        w,
        h,
      );
      ctx.restore();
    }
  }
  const schedule = () => {
    if (!frame) frame = requestAnimationFrame(paint);
  };
  function move(nx, ny) {
    const r = panel.getBoundingClientRect(),
      left = r.left - x,
      top = r.top - y;
    x = compact.matches
      ? 0
      : Math.max(12 - left, Math.min(nx, innerWidth - 12 - r.width - left));
    y = compact.matches
      ? 0
      : Math.max(54 - top, Math.min(ny, Math.max(60, innerHeight - 64) - top));
    panel.style.translate = x + 'px ' + y + 'px';
    positions.set(key, [x, y]);
    schedule();
  }
  on(grip, 'pointerdown', (e) => {
    if (compact.matches || e.button !== 0) return;
    animation?.cancel();
    grip.setPointerCapture(e.pointerId);
    active = { id: e.pointerId, px: e.clientX, py: e.clientY, x, y };
    panel.classList.add('dragging');
    e.preventDefault();
    grip.focus();
  });
  on(grip, 'pointermove', (e) => {
    if (active?.id === e.pointerId)
      move(active.x + e.clientX - active.px, active.y + e.clientY - active.py);
  });
  on(grip, 'lostpointercapture', () => {
    if (!active) return;
    active = null;
    panel.classList.remove('dragging');
    if (!reduce.matches)
      animation = panel.animate(
        [{ scale: '1.006' }, { scale: '.999' }, { scale: '1' }],
        { duration: 160 },
      );
    schedule();
  });
  on(grip, 'keydown', (e) => {
    const dirs = {
      ArrowLeft: [-1, 0],
      ArrowRight: [1, 0],
      ArrowUp: [0, -1],
      ArrowDown: [0, 1],
    };
    if (e.key === 'Home') {
      e.preventDefault();
      move(0, 0);
    } else if (dirs[e.key]) {
      e.preventDefault();
      const [dx, dy] = dirs[e.key];
      move(x + dx * (e.shiftKey ? 32 : 8), y + dy * (e.shiftKey ? 32 : 8));
    }
  });
  on(grip, 'dblclick', () => move(0, 0));
  on(panel.querySelector('.lens-reset'), 'click', () => move(0, 0));
  on(window, 'scroll', schedule, { passive: true });
  on(window, 'evoninfer-scene', schedule);
  on(compact, 'change', () => move(0, 0));
  on(window, 'resize', () => move(x, y));
  const observer = new ResizeObserver(schedule);
  observer.observe(panel);
  // Restore the offset after measuring the untransformed element.
  panel.style.translate = 'none';
  const saved = [x, y];
  x = 0;
  y = 0;
  if (panel.getClientRects().length) move(...saved);
  disconnect = () => {
    observer.disconnect();
    ac.abort();
    cancelAnimationFrame(frame);
    animation?.cancel();
  };
}
