import { describe, expect, it } from "vitest";
import { GPT } from "../src/model/gpt";
import type { ModelTrace } from "../src/model/gpt";
import { Random } from "../src/model/rng";

const cfg = { vocabSize: 13, blockSize: 8, nLayer: 2, nHead: 2, nEmbd: 8 };
const tokens = [1, 5, 2, 7, 3, 3];
const targets = [5, 2, 7, 3, 3, 9];

describe("GPT", () => {
  it("starts near uniform loss ln(V)", () => {
    const m = new GPT(cfg);
    const loss = m.lossAndBackward(tokens, targets);
    expect(Math.abs(loss - Math.log(cfg.vocabSize))).toBeLessThan(0.15);
  });

  it("is causal", () => {
    const m = new GPT(cfg, 7);
    const a = m.forward([1, 5, 2, 7, 3]);
    const b = m.forward([1, 5, 2, 9, 9]);
    for (let t = 0; t < 3; t++)
      for (let v = 0; v < cfg.vocabSize; v++) expect(a[t * 13 + v]).toBeCloseTo(b[t * 13 + v]!, 6);
  });

  it("records attention maps that are causal distributions", () => {
    const m = new GPT(cfg, 3);
    const trace = {} as ModelTrace;
    m.forward(tokens, { trace });
    expect(trace.layers.length).toBe(2);
    for (const layer of trace.layers) {
      expect(layer.attention.length).toBe(2);
      for (const att of layer.attention) {
        for (let i = 0; i < tokens.length; i++) {
          let s = 0;
          for (let j = 0; j < tokens.length; j++) {
            if (j > i) expect(att[i * tokens.length + j]).toBe(0);
            s += att[i * tokens.length + j]!;
          }
          expect(s).toBeCloseTo(1, 5);
        }
      }
    }
  });

  it("matches directional finite-difference derivatives for every parameter", () => {
    const m = new GPT(cfg, 11);
    m.zeroGrad();
    m.lossAndBackward(tokens, targets);
    const saved = m.params.map((p) => p.grad.slice());
    const rng = new Random(5);
    const eps = 1e-3;
    for (const p of m.params) {
      const dir = Array.from({ length: p.data.length }, () => rng.normal());
      let analytic = 0;
      for (let i = 0; i < dir.length; i++) analytic += dir[i]! * saved[m.params.indexOf(p)]![i]!;
      const orig = p.data.slice();
      for (let i = 0; i < dir.length; i++) p.data[i] = orig[i]! + eps * dir[i]!;
      const plus = m.lossAndBackward(tokens, targets);
      for (let i = 0; i < dir.length; i++) p.data[i] = orig[i]! - eps * dir[i]!;
      const minus = m.lossAndBackward(tokens, targets);
      p.data.set(orig);
      const numeric = (plus - minus) / (2 * eps);
      const scale = Math.max(Math.abs(analytic), Math.abs(numeric));
      if (scale < 1e-3) expect(Math.abs(analytic - numeric), p.name).toBeLessThan(1e-3);
      else expect(Math.abs(analytic - numeric) / scale, `${p.name}: ${analytic} vs ${numeric}`).toBeLessThan(0.05);
    }
  });

  it("overfits one sequence with plain SGD", () => {
    const m = new GPT(cfg, 2);
    let loss = Infinity;
    for (let step = 0; step < 300; step++) {
      m.zeroGrad();
      loss = m.lossAndBackward(tokens, targets);
      for (const p of m.params) for (let i = 0; i < p.data.length; i++) p.data[i] = p.data[i]! - 0.5 * p.grad[i]!;
    }
    expect(loss).toBeLessThan(0.05);
  });
});
