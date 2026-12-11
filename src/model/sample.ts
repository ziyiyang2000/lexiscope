/** Next-token distributions and autoregressive sampling. */
import { Random } from "./rng";
import type { GPT } from "./gpt";

export interface SamplingOptions {
  temperature: number;
  topK: number;
  topP: number;
}

export function softmax(logits: ArrayLike<number>, temperature = 1): Float64Array {
  const t = Math.max(temperature, 1e-4);
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) max = Math.max(max, logits[i]! / t);
  const out = new Float64Array(logits.length);
  let z = 0;
  for (let i = 0; i < logits.length; i++) {
    out[i] = Math.exp(logits[i]! / t - max);
    z += out[i]!;
  }
  for (let i = 0; i < out.length; i++) out[i] = out[i]! / z;
  return out;
}

/** Temperature scaling followed by top-k and nucleus (top-p) truncation, renormalised. */
export function samplingDistribution(logits: ArrayLike<number>, o: SamplingOptions): Float64Array {
  const p = softmax(logits, o.temperature);
  const order = Array.from(p.keys()).sort((a, b) => p[b]! - p[a]!);
  const out = new Float64Array(p.length);
  let cum = 0;
  let kept = 0;
  for (const id of order) {
    if (o.topK > 0 && kept >= o.topK) break;
    out[id] = p[id]!;
    cum += p[id]!;
    kept++;
    if (o.topP < 1 && cum >= o.topP) break;
  }
  let z = 0;
  for (let i = 0; i < out.length; i++) z += out[i]!;
  for (let i = 0; i < out.length; i++) out[i] = out[i]! / z;
  return out;
}

/** Logits for the token following the last position of `context` (cropped to the block size). */
export function lastLogits(model: GPT, context: number[]): Float32Array {
  const T = model.config.blockSize;
  const ctx = context.length > T ? context.slice(context.length - T) : context;
  const logits = model.forward(ctx);
  const V = model.config.vocabSize;
  return logits.slice((ctx.length - 1) * V, ctx.length * V);
}

export function generateTokens(
  model: GPT,
  prompt: number[],
  count: number,
  o: SamplingOptions,
  rng: Random,
  stopAt?: number,
): number[] {
  const ctx = prompt.length ? prompt.slice() : [0];
  const out: number[] = [];
  for (let i = 0; i < count; i++) {
    const dist = samplingDistribution(lastLogits(model, ctx), o);
    const id = rng.choice(dist);
    ctx.push(id);
    out.push(id);
    if (stopAt !== undefined && id === stopAt && i > 3) break;
  }
  return out;
}
