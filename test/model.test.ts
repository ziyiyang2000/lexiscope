import { describe, expect, it } from "vitest";
import { makeCorpus } from "../src/model/corpus";
import { trainBPE } from "../src/bpe/bpe";
import { GPT } from "../src/model/gpt";
import { exportBundle, importBundle } from "../src/model/serialize";
import { samplingDistribution, softmax } from "../src/model/sample";
import { AdamW, cosineLR, trainBatch } from "../src/model/train";
import { Random } from "../src/model/rng";

describe("corpus", () => {
  it("is deterministic and uses plural verbs after compound subjects", () => {
    const a = makeCorpus(1, 500);
    expect(a).toBe(makeCorpus(1, 500));
    expect(a).not.toMatch(/ and \w+ (studies|observes|discovers)\b/);
  });
});

describe("serialization", () => {
  it("round-trips model bundles and rejects bad input", () => {
    const tok = trainBPE(makeCorpus(3, 300), { vocabSize: 300 });
    const model = new GPT({ vocabSize: tok.vocabSize, blockSize: 16, nLayer: 1, nHead: 2, nEmbd: 8 });
    const bundle = JSON.parse(JSON.stringify(exportBundle(model, tok, 10, 1.5)));
    const restored = importBundle(bundle);
    const ids = tok.encode("The model");
    const a = model.forward(ids);
    const b = restored.model.forward(ids);
    for (let i = 0; i < a.length; i++) expect(a[i]).toBeCloseTo(b[i]!, 3);
    expect(restored.tokenizer.encode("The model")).toEqual(ids);
    expect(() => importBundle({})).toThrow();
  });
});

describe("sampling", () => {
  it("softmax sums to one and lower temperature sharpens", () => {
    const p = softmax([1, 2, 3]);
    expect(p.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 9);
    expect(softmax([1, 2, 3], 0.2)[2]!).toBeGreaterThan(p[2]!);
  });

  it("top-k and top-p truncate the distribution", () => {
    const k = samplingDistribution([3, 2, 1, 0], { temperature: 1, topK: 1, topP: 1 });
    expect(k[0]).toBeCloseTo(1, 9);
    const p = samplingDistribution([5, 0, 0, 0], { temperature: 1, topK: 0, topP: 0.9 });
    expect(p[0]).toBeCloseTo(1, 9);
  });
});

describe("training", () => {
  it("reduces loss on token sequences", () => {
    const tok = trainBPE(makeCorpus(4, 800), { vocabSize: 320 });
    const data = tok.encode(makeCorpus(4, 800));
    const model = new GPT({ vocabSize: tok.vocabSize, blockSize: 16, nLayer: 1, nHead: 2, nEmbd: 16 });
    const opt = new AdamW(model, 3e-3);
    const rng = new Random(1);
    let first = 0;
    let last = 0;
    for (let s = 0; s < 60; s++) {
      opt.lr = cosineLR(s, 60, 3e-3, 5);
      const l = trainBatch(model, opt, data, 2, rng);
      if (s < 3) first += l / 3;
      if (s >= 57) last += l / 3;
    }
    expect(last).toBeLessThan(first - 0.5);
  }, 120000);
});
