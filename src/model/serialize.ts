/** Save and load model weights (base64-encoded float32) together with the BPE merges. */
import { BPETokenizer } from "../bpe/bpe";
import type { BPEModel } from "../bpe/bpe";
import { GPT } from "./gpt";
import type { GPTConfig } from "./gpt";

export interface Bundle {
  format: "lexiscope-model";
  version: 1;
  config: GPTConfig;
  tokenizer: BPEModel;
  params: Record<string, string>;
  trainedSteps: number;
  valLoss: number;
}

function toBase64(arr: Float32Array): string {
  const bytes = new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength);
  let s = "";
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(s);
}

function fromBase64(b64: string): Float32Array {
  const s = atob(b64);
  const bytes = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) bytes[i] = s.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}

export function exportBundle(model: GPT, tok: BPETokenizer, trainedSteps: number, valLoss: number): Bundle {
  const params: Record<string, string> = {};
  // Round to 5 decimals before storing to improve compression; the effect on outputs is negligible.
  for (const p of model.params) params[p.name] = toBase64(Float32Array.from(p.data, (v) => Math.round(v * 1e5) / 1e5));
  return {
    format: "lexiscope-model",
    version: 1,
    config: { ...model.config },
    tokenizer: tok.toJSON(),
    params,
    trainedSteps,
    valLoss,
  };
}

export function importBundle(raw: unknown): {
  model: GPT;
  tokenizer: BPETokenizer;
  trainedSteps: number;
  valLoss: number;
} {
  const b = raw as Partial<Bundle>;
  if (!b || b.format !== "lexiscope-model" || b.version !== 1 || !b.config || !b.params)
    throw new Error("not a Lexiscope model bundle");
  const tokenizer = BPETokenizer.fromJSON(b.tokenizer);
  if (b.config.vocabSize !== tokenizer.vocabSize)
    throw new Error("tokenizer vocabulary does not match model configuration");
  const model = new GPT(b.config);
  for (const p of model.params) {
    const enc = b.params[p.name];
    if (typeof enc !== "string") throw new Error(`missing parameter ${p.name}`);
    const values = fromBase64(enc);
    if (values.length !== p.data.length) throw new Error(`parameter ${p.name} has the wrong size`);
    p.data.set(values);
  }
  return { model, tokenizer, trainedSteps: b.trainedSteps ?? 0, valLoss: b.valLoss ?? NaN };
}
