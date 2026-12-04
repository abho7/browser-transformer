// The loss plot, on a plain canvas. drawLosses records the series it drew so
// M4's E5 can compare them with the trainer's values; the sabotage options
// exist only for that check.

/**
 * Draw training losses (one per step) and validation losses ([step, loss])
 * on `canvas` (or only compute the series when canvas is null). Returns
 * { train, validation }: the series actually drawn, as [step, loss] pairs.
 * sabotage 'moving-average': the training series as a 100-step moving average.
 * sabotage 'drop-10th': every 10th training point left out.
 */
export function drawLosses(canvas, train, validation, { sabotage } = {}) {
  let tr = train.map((l, i) => [i + 1, l]);
  if (sabotage === 'moving-average') tr = tr.map(([s], i) => { const a = Math.max(0, i - 99); const w = train.slice(a, i + 1); return [s, w.reduce((x, y) => x + y, 0) / w.length]; });
  if (sabotage === 'drop-10th') tr = tr.filter((_, i) => (i + 1) % 10 !== 0);
  const va = validation.map(([s, l]) => [s, l]);
  if (canvas) {
    const ctx = canvas.getContext('2d');
    const W = canvas.width, H = canvas.height, pad = 40;
    const css = getComputedStyle(canvas);
    const fg = css.getPropertyValue('--fg').trim() || '#222', muted = css.getPropertyValue('--muted').trim() || '#888';
    const trainColor = css.getPropertyValue('--train').trim() || '#3b6fd6', valColor = css.getPropertyValue('--val').trim() || '#d9822b';
    ctx.clearRect(0, 0, W, H);
    const all = [...tr, ...va];
    const maxStep = Math.max(4000, ...all.map(([s]) => s));
    const lo = Math.min(1, ...all.map(([, l]) => l)), hi = Math.max(4.5, ...all.map(([, l]) => l));
    const x = (s) => pad + ((W - 2 * pad) * s) / maxStep, y = (l) => H - pad - ((H - 2 * pad) * (l - lo)) / (hi - lo);
    ctx.strokeStyle = muted; ctx.fillStyle = muted; ctx.lineWidth = 1; ctx.font = '12px system-ui, sans-serif';
    ctx.beginPath(); ctx.moveTo(pad, pad); ctx.lineTo(pad, H - pad); ctx.lineTo(W - pad, H - pad); ctx.stroke();
    for (const l of [1, 2, 3, 4]) if (l >= lo && l <= hi) ctx.fillText(String(l), 8, y(l) + 4);
    for (const s of [0, 1000, 2000, 3000, 4000]) ctx.fillText(String(s), x(s) - 10, H - pad + 16);
    ctx.fillStyle = fg; ctx.fillText('loss (nats per character) by step', pad, pad - 12);
    const line = (pts, color, width) => { if (!pts.length) return; ctx.strokeStyle = color; ctx.lineWidth = width; ctx.beginPath(); pts.forEach(([s, l], i) => (i ? ctx.lineTo(x(s), y(l)) : ctx.moveTo(x(s), y(l)))); ctx.stroke(); };
    line(tr, trainColor, 1);
    line(va, valColor, 2);
    ctx.fillStyle = valColor; for (const [s, l] of va) ctx.fillRect(x(s) - 2.5, y(l) - 2.5, 5, 5);
    ctx.fillStyle = trainColor; ctx.fillText('training (every step)', W - pad - 250, pad);
    ctx.fillStyle = valColor; ctx.fillText('validation (every 250 steps)', W - pad - 250, pad + 16);
  }
  return { train: tr, validation: va };
}
