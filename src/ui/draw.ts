/** Canvas drawing helpers for heatmaps, curves and similarity matrices. */

export function fitCanvas(canvas: HTMLCanvasElement): { ctx: CanvasRenderingContext2D; w: number; h: number } {
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(1, Math.round(rect.width));
  const h = Math.max(1, Math.round(rect.height || Number(canvas.getAttribute("height")) || 200));
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext("2d")!;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

const STOPS: [number, number, number][] = [
  [6, 9, 22],
  [15, 60, 90],
  [14, 140, 150],
  [52, 211, 153],
  [236, 253, 245],
];

export function sequential(v: number): string {
  const a = Math.max(0, Math.min(1, v));
  const x = a * (STOPS.length - 1);
  const i = Math.min(STOPS.length - 2, Math.floor(x));
  const f = x - i;
  const c0 = STOPS[i]!;
  const c1 = STOPS[i + 1]!;
  return `rgb(${Math.round(c0[0] + (c1[0] - c0[0]) * f)}, ${Math.round(c0[1] + (c1[1] - c0[1]) * f)}, ${Math.round(c0[2] + (c1[2] - c0[2]) * f)})`;
}

export function diverging(v: number): string {
  const a = Math.min(1, Math.abs(v));
  if (v >= 0) return `rgb(${Math.round(12 + 40 * a)}, ${Math.round(18 + 200 * a)}, ${Math.round(30 + 150 * a)})`;
  return `rgb(${Math.round(20 + 220 * a)}, ${Math.round(16 + 90 * a)}, ${Math.round(40 + 110 * a)})`;
}

export interface HeatmapGeometry {
  left: number;
  top: number;
  cell: number;
  n: number;
}

function shortLabel(s: string, max: number): string {
  return s.length > max ? s.slice(0, max - 1) + "…" : s;
}

/** Draw a causal attention heatmap with token labels on both axes. */
export function drawAttention(
  canvas: HTMLCanvasElement,
  att: ArrayLike<number>,
  labels: string[],
  hover: { i: number; j: number } | null,
  compact = false,
): HeatmapGeometry {
  const { ctx, w, h } = fitCanvas(canvas);
  ctx.clearRect(0, 0, w, h);
  const n = labels.length;
  const left = compact ? 2 : Math.min(110, Math.max(40, w * 0.18));
  const top = compact ? 2 : Math.min(100, Math.max(36, h * 0.18));
  const cell = Math.max(1, Math.min((w - left - 6) / n, (h - top - 6) / n));
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      const v = att[i * n + j] ?? 0;
      ctx.fillStyle = j > i ? "rgba(255,255,255,0.015)" : sequential(Math.pow(v, 0.6));
      ctx.fillRect(left + j * cell, top + i * cell, Math.max(cell - 0.6, cell * 0.9), Math.max(cell - 0.6, cell * 0.9));
    }
  }
  if (!compact && cell >= 7) {
    const fs = Math.min(11, Math.max(7, cell * 0.55));
    ctx.font = `${fs}px ui-monospace, Menlo, monospace`;
    ctx.textBaseline = "middle";
    const maxChars = Math.max(3, Math.floor(left / (fs * 0.62)) - 1);
    for (let k = 0; k < n; k++) {
      ctx.fillStyle = hover && hover.i === k ? "#fff" : "#93a0c4";
      ctx.textAlign = "right";
      ctx.fillText(shortLabel(labels[k]!, maxChars), left - 5, top + k * cell + cell / 2);
      ctx.save();
      ctx.fillStyle = hover && hover.j === k ? "#fff" : "#93a0c4";
      ctx.translate(left + k * cell + cell / 2, top - 5);
      ctx.rotate(-Math.PI / 2);
      ctx.textAlign = "left";
      ctx.fillText(shortLabel(labels[k]!, 12), 0, 0);
      ctx.restore();
    }
  }
  if (hover && !compact && hover.i < n && hover.j < n) {
    ctx.strokeStyle = "#fbbf24";
    ctx.lineWidth = 1.5;
    ctx.strokeRect(left + hover.j * cell, top + hover.i * cell, cell, cell);
  }
  return { left, top, cell, n };
}

/** Heatmap of a [rows, cols] activation matrix with row labels. */
export function drawMatrix(
  canvas: HTMLCanvasElement,
  data: ArrayLike<number>,
  rows: number,
  cols: number,
  labels: string[],
): void {
  const { ctx, w, h } = fitCanvas(canvas);
  ctx.clearRect(0, 0, w, h);
  let max = 1e-9;
  for (let i = 0; i < data.length; i++) max = Math.max(max, Math.abs(data[i]!));
  const left = Math.min(110, Math.max(40, w * 0.12));
  const cw = (w - left - 6) / cols;
  const ch = (h - 8) / rows;
  ctx.font = `${Math.min(11, Math.max(7, ch * 0.6))}px ui-monospace, Menlo, monospace`;
  ctx.textBaseline = "middle";
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      ctx.fillStyle = diverging(data[i * cols + j]! / max);
      ctx.fillRect(left + j * cw, 4 + i * ch, Math.max(cw - 0.3, 0.5), Math.max(ch - 0.3, 0.5));
    }
    if (ch >= 8) {
      ctx.fillStyle = "#93a0c4";
      ctx.textAlign = "right";
      ctx.fillText(shortLabel(labels[i] ?? "", 12), left - 5, 4 + i * ch + ch / 2);
    }
  }
}

/** Cosine-similarity matrix between rows of an embedding matrix. */
export function drawSimilarity(
  canvas: HTMLCanvasElement,
  emb: ArrayLike<number>,
  n: number,
  dim: number,
  labels: string[],
): void {
  const sim = new Float32Array(n * n);
  for (let a = 0; a < n; a++) {
    for (let b = 0; b < n; b++) {
      let dot = 0;
      let na = 0;
      let nb = 0;
      for (let c = 0; c < dim; c++) {
        const x = emb[a * dim + c]!;
        const y = emb[b * dim + c]!;
        dot += x * y;
        na += x * x;
        nb += y * y;
      }
      sim[a * n + b] = dot / Math.sqrt(na * nb || 1);
    }
  }
  const { ctx, w, h } = fitCanvas(canvas);
  ctx.clearRect(0, 0, w, h);
  const left = Math.min(100, Math.max(40, w * 0.2));
  const top = Math.min(90, Math.max(30, h * 0.2));
  const cell = Math.max(1, Math.min((w - left - 6) / n, (h - top - 6) / n));
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      ctx.fillStyle = diverging(sim[i * n + j]!);
      ctx.fillRect(left + j * cell, top + i * cell, Math.max(cell - 0.6, cell * 0.9), Math.max(cell - 0.6, cell * 0.9));
    }
  }
  if (cell >= 7) {
    ctx.font = `${Math.min(11, Math.max(7, cell * 0.55))}px ui-monospace, Menlo, monospace`;
    ctx.textBaseline = "middle";
    for (let k = 0; k < n; k++) {
      ctx.fillStyle = "#93a0c4";
      ctx.textAlign = "right";
      ctx.fillText(shortLabel(labels[k]!, 10), left - 5, top + k * cell + cell / 2);
      ctx.save();
      ctx.translate(left + k * cell + cell / 2, top - 5);
      ctx.rotate(-Math.PI / 2);
      ctx.textAlign = "left";
      ctx.fillText(shortLabel(labels[k]!, 10), 0, 0);
      ctx.restore();
    }
  }
}

/** Merge-frequency curve on a log scale. */
export function drawMergeCurve(canvas: HTMLCanvasElement, counts: number[]): void {
  const { ctx, w, h } = fitCanvas(canvas);
  ctx.clearRect(0, 0, w, h);
  if (!counts.length) return;
  const pad = { l: 44, r: 10, t: 10, b: 20 };
  const iw = w - pad.l - pad.r;
  const ih = h - pad.t - pad.b;
  const logs = counts.map((c) => Math.log10(Math.max(1, c)));
  const maxL = Math.max(...logs, 1);
  const X = (i: number) => pad.l + (i / Math.max(1, counts.length - 1)) * iw;
  const Y = (l: number) => pad.t + ih - (l / maxL) * ih;
  ctx.strokeStyle = "rgba(150,170,220,0.12)";
  ctx.fillStyle = "#7f8cb0";
  ctx.font = "10px system-ui, sans-serif";
  for (let e = 0; e <= Math.ceil(maxL); e++) {
    ctx.beginPath();
    ctx.moveTo(pad.l, Y(e));
    ctx.lineTo(w - pad.r, Y(e));
    ctx.stroke();
    ctx.textAlign = "right";
    ctx.fillText(String(Math.round(10 ** e)), pad.l - 5, Y(e) + 3);
  }
  ctx.textAlign = "center";
  for (let i = 0; i <= 4; i++)
    ctx.fillText(String(Math.round(((counts.length - 1) * i) / 4)), X(((counts.length - 1) * i) / 4), h - 6);
  const grad = ctx.createLinearGradient(0, pad.t, 0, pad.t + ih);
  grad.addColorStop(0, "rgba(52,211,153,0.35)");
  grad.addColorStop(1, "rgba(52,211,153,0)");
  ctx.beginPath();
  ctx.moveTo(X(0), Y(0));
  logs.forEach((l, i) => ctx.lineTo(X(i), Y(l)));
  ctx.lineTo(X(logs.length - 1), Y(0));
  ctx.closePath();
  ctx.fillStyle = grad;
  ctx.fill();
  ctx.beginPath();
  logs.forEach((l, i) => (i ? ctx.lineTo(X(i), Y(l)) : ctx.moveTo(X(i), Y(l))));
  ctx.strokeStyle = "#34d399";
  ctx.lineWidth = 1.8;
  ctx.stroke();
}
