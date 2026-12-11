// Trains the bundled demo model (BPE tokenizer + GPT) with this repository's own code.
// Usage: npm run train-model
import { build } from "vite";
import { mkdirSync, writeFileSync } from "node:fs";

await build({
  configFile: false,
  logLevel: "error",
  build: {
    lib: { entry: "scripts/train-entry.ts", formats: ["es"], fileName: "train-lib" },
    outDir: "node_modules/.train",
    emptyOutDir: true,
    minify: false,
  },
});
const { makeCorpus, trainBPE, GPT, AdamW, cosineLR, trainBatch, evaluate, Random, exportBundle, generateTokens } =
  await import(`../node_modules/.train/train-lib.js?x=${Date.now()}`);

const VOCAB = Number(process.env.VOCAB ?? 768);
const STEPS = Number(process.env.STEPS ?? 3000);
const corpus = makeCorpus();
const tok = trainBPE(corpus, { vocabSize: VOCAB });
const ids = Int32Array.from(tok.encode(corpus));
const split = Math.floor(ids.length * 0.95);
const train = ids.subarray(0, split);
const val = ids.subarray(split);
const config = { vocabSize: tok.vocabSize, blockSize: 64, nLayer: 3, nHead: 4, nEmbd: 64 };
const model = new GPT(config, 42);
console.log(`corpus ${corpus.length} chars, ${ids.length} tokens, vocab ${tok.vocabSize}, params ${model.numParams}`);
const opt = new AdamW(model, 1e-3);
const rng = new Random(7);
const t0 = Date.now();
for (let s = 0; s < STEPS; s++) {
  opt.lr = cosineLR(s, STEPS, 1e-3, 100);
  const loss = trainBatch(model, opt, train, 8, rng);
  if (s % 250 === 0 || s === STEPS - 1)
    console.log(
      `step ${s + 1} loss ${loss.toFixed(3)} val ${evaluate(model, val).toFixed(3)} ${((Date.now() - t0) / 1000).toFixed(0)}s`,
    );
}
const valLoss = evaluate(model, val, 16);
const bundle = exportBundle(model, tok, STEPS, valLoss);
mkdirSync("public/models", { recursive: true });
writeFileSync("public/models/lexiscope-gpt.json", JSON.stringify(bundle));
const prompt = tok.encode("The language model");
const out = generateTokens(model, prompt, 80, { temperature: 0.7, topK: 0, topP: 0.95 }, new Random(3));
console.log("val loss", valLoss.toFixed(3));
console.log(JSON.stringify("The language model" + tok.decode(out)));
