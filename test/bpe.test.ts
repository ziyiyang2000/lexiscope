import { describe, expect, it } from "vitest";
import { BPETokenizer, trainBPE } from "../src/bpe/bpe";
import type { EncodeTrace } from "../src/bpe/bpe";
import { preTokenize } from "../src/bpe/regex";

const corpus =
  "The transformer learns from tokens. The tokens are subwords. Transformers use attention. " +
  "Attention lets tokens look at earlier tokens. The tokenizer splits text into tokens. ".repeat(40) +
  "语言模型使用词元。Transformer 模型 123 456!\n";

describe("pre-tokenisation", () => {
  it("splits text into GPT-2 style chunks and is lossless", () => {
    const text = "Hello world, I'm here!  42 cats\nnext";
    const chunks = preTokenize(text);
    expect(chunks.join("")).toBe(text);
    expect(chunks).toContain(" world");
    expect(chunks).toContain("'m");
    expect(chunks).toContain(" 42");
  });

  it("handles unicode letters and CJK", () => {
    const text = "café 语言模型 naïve";
    expect(preTokenize(text).join("")).toBe(text);
  });

  it("returns nothing for empty text", () => {
    expect(preTokenize("")).toEqual([]);
  });
});

describe("BPE training and encoding", () => {
  const tok = trainBPE(corpus, { vocabSize: 400, minFrequency: 1 });

  it("learns merges beyond the byte alphabet", () => {
    expect(tok.vocabSize).toBeGreaterThan(300);
    expect(tok.vocabSize).toBeLessThanOrEqual(400);
    expect(tok.merges[0]!.count).toBeGreaterThanOrEqual(tok.merges[tok.merges.length - 1]!.count);
  });

  it("round-trips arbitrary text, including unseen scripts and emoji", () => {
    for (const s of ["The transformer", "unseen words: xyzzy", "日本語のテキスト", "emoji 🚀✨", "", "   ", "a\tb\n"]) {
      expect(tok.decode(tok.encode(s))).toBe(s);
    }
  });

  it("compresses training-like text compared with bytes", () => {
    const s = "The tokens are subwords.";
    expect(tok.encode(s).length).toBeLessThan(new TextEncoder().encode(s).length * 0.7);
  });

  it("records merge steps that end at the encoded result", () => {
    const trace: EncodeTrace = { chunks: [], ids: [] };
    const ids = tok.encode("The tokenizer splits", trace);
    expect(trace.ids).toEqual(ids);
    for (const c of trace.chunks) {
      expect(c.steps[0]!.symbols).toEqual(c.bytes);
      expect(c.steps[c.steps.length - 1]!.symbols).toEqual(c.result);
      for (let i = 1; i < c.steps.length; i++)
        expect(c.steps[i]!.symbols.length).toBe(c.steps[i - 1]!.symbols.length - 1);
    }
  });

  it("serialises and restores merges", () => {
    const restored = BPETokenizer.fromJSON(JSON.parse(JSON.stringify(tok.toJSON())));
    const s = "Attention lets tokens look at earlier tokens.";
    expect(restored.encode(s)).toEqual(tok.encode(s));
    expect(() => BPETokenizer.fromJSON({ format: "x" })).toThrow();
    expect(() => BPETokenizer.fromJSON({ format: "lexiscope-bpe", merges: [[999, 1]] })).toThrow();
  });

  it("is deterministic", () => {
    const again = trainBPE(corpus, { vocabSize: 400, minFrequency: 1 });
    expect(again.merges.map((m) => [m.left, m.right])).toEqual(tok.merges.map((m) => [m.left, m.right]));
  });

  it("shows invalid utf-8 fragments as byte escapes", () => {
    expect(tok.tokenText(0xe8)).toMatch(/\\xe8/);
    expect(tok.tokenText(65)).toBe("A");
  });

  it("joins multi-byte characters that span tokens for display", () => {
    const bytes = new BPETokenizer();
    const text = "大A🚀";
    const ids = Array.from(new TextEncoder().encode(text));
    expect(ids.map((id) => bytes.decode([id])).join("")).not.toBe(text);
    const spans = bytes.decodeTokenSpans(ids);
    expect(spans.map((s) => s.text).join("")).toBe(text);
    expect(spans).toEqual([
      { index: 0, text: "大" },
      { index: 3, text: "A" },
      { index: 4, text: "🚀" },
    ]);
  });

  it("shows incomplete trailing bytes as escapes", () => {
    const bytes = new BPETokenizer();
    const ids = [0xe5, 0xa4]; // first two bytes of 大
    expect(bytes.decodeTokenSpans(ids)).toEqual([
      { index: 0, text: "\\xe5" },
      { index: 1, text: "\\xa4" },
    ]);
  });
});
