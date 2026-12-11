/** AdamW optimiser, learning-rate schedule and mini-batch helpers for training the GPT. */
import { Random } from "./rng";
import type { GPT } from "./gpt";

export class AdamW {
  t = 0;
  private m: Float32Array[];
  private v: Float32Array[];

  constructor(
    readonly model: GPT,
    public lr: number,
    readonly weightDecay = 0.05,
    readonly beta1 = 0.9,
    readonly beta2 = 0.95,
    readonly eps = 1e-8,
  ) {
    this.m = model.params.map((p) => new Float32Array(p.data.length));
    this.v = model.params.map((p) => new Float32Array(p.data.length));
  }

  step(): void {
    this.t++;
    const c1 = 1 - this.beta1 ** this.t;
    const c2 = 1 - this.beta2 ** this.t;
    this.model.params.forEach((p, i) => {
      const m = this.m[i]!;
      const v = this.v[i]!;
      const wd = p.decay ? this.weightDecay : 0;
      for (let j = 0; j < p.data.length; j++) {
        const g = p.grad[j]!;
        m[j] = this.beta1 * m[j]! + (1 - this.beta1) * g;
        v[j] = this.beta2 * v[j]! + (1 - this.beta2) * g * g;
        p.data[j] = p.data[j]! - this.lr * (m[j]! / c1 / (Math.sqrt(v[j]! / c2) + this.eps) + wd * p.data[j]!);
      }
    });
  }
}

export function cosineLR(step: number, total: number, peak: number, warmup: number, minRatio = 0.1): number {
  if (step < warmup) return (peak * (step + 1)) / warmup;
  const p = Math.min(1, (step - warmup) / Math.max(1, total - warmup));
  return peak * (minRatio + (1 - minRatio) * 0.5 * (1 + Math.cos(Math.PI * p)));
}

export function clipGrads(model: GPT, maxNorm: number): number {
  let sq = 0;
  for (const p of model.params) for (let i = 0; i < p.grad.length; i++) sq += p.grad[i]! * p.grad[i]!;
  const norm = Math.sqrt(sq);
  if (norm > maxNorm) {
    const s = maxNorm / norm;
    for (const p of model.params) for (let i = 0; i < p.grad.length; i++) p.grad[i] = p.grad[i]! * s;
  }
  return norm;
}

/** One optimisation step over `batch` random windows of `blockSize` tokens. Returns the mean loss. */
export function trainBatch(
  model: GPT,
  opt: AdamW,
  data: ArrayLike<number>,
  batch: number,
  rng: Random,
  clip = 1,
): number {
  const T = model.config.blockSize;
  model.zeroGrad();
  let loss = 0;
  // Gradients are averaged over the batch by scaling afterwards.
  for (let b = 0; b < batch; b++) {
    const start = rng.int(data.length - T - 1);
    const x = Array.from({ length: T }, (_, i) => data[start + i]!);
    const y = Array.from({ length: T }, (_, i) => data[start + i + 1]!);
    loss += model.lossAndBackward(x, y);
  }
  const scale = 1 / batch;
  for (const p of model.params) for (let i = 0; i < p.grad.length; i++) p.grad[i] = p.grad[i]! * scale;
  clipGrads(model, clip);
  opt.step();
  return loss / batch;
}

export function evaluate(model: GPT, data: ArrayLike<number>, windows = 8): number {
  const T = model.config.blockSize;
  if (data.length < T + 2) return NaN;
  const rng = new Random(777);
  let loss = 0;
  for (let w = 0; w < windows; w++) {
    const start = rng.int(data.length - T - 1);
    const x = Array.from({ length: T }, (_, i) => data[start + i]!);
    const y = Array.from({ length: T }, (_, i) => data[start + i + 1]!);
    const logits = model.forward(x);
    const V = model.config.vocabSize;
    for (let t = 0; t < T; t++) {
      let max = -Infinity;
      for (let v = 0; v < V; v++) max = Math.max(max, logits[t * V + v]!);
      let z = 0;
      for (let v = 0; v < V; v++) z += Math.exp(logits[t * V + v]! - max);
      loss += -(logits[t * V + y[t]!]! - max - Math.log(z));
    }
  }
  return loss / (windows * T);
}
