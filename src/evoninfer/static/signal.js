// A static interference pattern for the Playground masthead. Reuse one bitmap
// across view changes so painting the ornament never joins the token stream.
const dark = matchMedia('(prefers-color-scheme: dark)');
let bitmap;

function signalBitmap() {
  const canvas = document.createElement('canvas');
  canvas.width = 1240;
  canvas.height = 260;
  const ctx = canvas.getContext('2d');
  if (!ctx) return canvas;
  const gradient = ctx.createLinearGradient(140, 20, 1240, 205);
  const colors = dark.matches
    ? ['#4b9cab', '#91f8eb', '#779dff', '#dfb5ff', '#fdc4a8']
    : ['#89cdbb', '#2b9da4', '#6781ce', '#ab7cbf', '#e99d8f'];
  colors.forEach((color, i) => gradient.addColorStop(i / 4, color));
  ctx.strokeStyle = gradient;
  ctx.lineWidth = 1.5;
  for (let strand = 0; strand < 64; strand++) {
    const v = strand / 63;
    ctx.globalAlpha = 0.42 + 0.38 * Math.sin(Math.PI * v);
    ctx.beginPath();
    for (let x = 0; x <= canvas.width; x += 3) {
      const t = x / canvas.width;
      const sweep = 145 - 66 * Math.sin(t * 7.2 - 0.6);
      const fold = 65 * Math.sin(t * 9 + v * 2.1 + 0.7);
      const twist = (v - 0.5) * (62 + 106 * Math.cos(t * 7.8));
      const y = sweep + fold + twist;
      if (x === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }
  return canvas;
}

export function drawSignal(canvas) {
  if (!canvas) return;
  bitmap ??= signalBitmap();
  canvas.getContext('2d')?.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
}

dark.addEventListener('change', () => {
  bitmap = null;
  drawSignal(document.querySelector('.signal-field'));
});
