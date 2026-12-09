// The same stationary backdrop supplies the window and the inspector's optical rim.
const scene = document.getElementById('studio-scene');
export const solid = matchMedia(
  '(prefers-reduced-transparency: reduce), (prefers-contrast: more), (forced-colors: active)',
);
const system = matchMedia('(prefers-color-scheme: dark)');
let choice = 'dark';
export function setTone(value) {
  choice = value || 'dark';
  const tone =
    choice === 'system' ? (system.matches ? 'dark' : 'light') : choice;
  if (document.documentElement.dataset.tone !== tone) {
    document.documentElement.dataset.tone = tone;
    document.querySelector('meta[name="theme-color"]').content =
      tone === 'dark' ? '#151925' : '#eef1f5';
    paint();
  }
}
function paint() {
  const w = Math.min(window.innerWidth * devicePixelRatio, 1560);
  const h = Math.max(1, Math.round((w * innerHeight) / innerWidth));
  scene.width = w;
  scene.height = h;
  const ctx = scene.getContext('2d');
  if (!ctx) return;
  const dark = document.documentElement.dataset.tone !== 'light';
  ctx.scale(w / 1440, h / 900);
  ctx.fillStyle = dark ? '#141825' : '#eef0f4';
  ctx.fillRect(0, 0, 1440, 900);
  function glow(x, y, r, color) {
    const g = ctx.createRadialGradient(x, y, 0, x, y, r);
    g.addColorStop(0, color);
    g.addColorStop(1, 'transparent');
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, 1440, 900);
  }
  glow(1210, 285, 590, dark ? '#223d51' : '#bfdae5');
  glow(1210, 800, 520, dark ? '#44364d' : '#ddd0e0');
  const curve = (dx, dy) => {
    ctx.beginPath();
    ctx.moveTo(425 + dx, 1050 + dy);
    ctx.bezierCurveTo(
      722 + dx,
      558 + dy,
      1105 + dx,
      338 + dy,
      1520 + dx,
      201 + dy,
    );
  };
  const palette = dark
    ? ['#444260', '#675976', '#d8a8d7', '#b7f2f1', '#a1e6e8', '#61b6d1']
    : ['#b4aaca', '#c2aace', '#d6aabb', '#f4ffff', '#a5dadd', '#83baca'];
  const band = ctx.createLinearGradient(450, 900, 1470, 195);
  band.addColorStop(0, palette[5]);
  band.addColorStop(0.48, palette[3]);
  band.addColorStop(0.88, palette[4]);
  band.addColorStop(1, palette[3]);
  // Broad translucent layers keep the face legible. The narrow edges survive sampling.
  for (const [dy, width, color, opacity] of [
    [23, 126, palette[0], 0.23],
    [23, 84, palette[1], 0.28],
    [12, 45, palette[2], 0.36],
    [1, 29, band, 0.36],
    [0, 16, band, 0.83],
    [-7, 2, palette[3], 0.85],
    [166, 65, palette[2], 0.15],
    [169, 14, '#efa99d', 0.34],
    [169, 3, '#ffd6cb', 0.81],
    [259, 10, '#aaa8d5', 0.35],
    [258, 2, '#dadbff', 0.85],
    [-139, 2, palette[4], 0.11],
  ]) {
    ctx.filter = width > 30 ? 'blur(13px)' : width >= 10 ? 'blur(4px)' : 'none';
    ctx.globalAlpha = opacity;
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    curve(0, dy);
    ctx.stroke();
  }
  ctx.globalAlpha = 1;
  window.dispatchEvent(new Event('evoninfer-scene'));
}
let resize;
window.addEventListener('resize', () => {
  cancelAnimationFrame(resize);
  resize = requestAnimationFrame(paint);
});
system.addEventListener('change', () => setTone(choice));
paint();
