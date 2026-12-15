<div align="center">

# 🔬 LEXISCOPE

### LLM Tokenizer & Attention Microscope

[![CI](https://github.com/ziyiyang2000/lexiscope/actions/workflows/ci.yml/badge.svg)](https://github.com/ziyiyang2000/lexiscope/actions/workflows/ci.yml)
![TypeScript](https://img.shields.io/badge/TypeScript-strict-3178c6)
![Dependencies](https://img.shields.io/badge/runtime%20dependencies-0-success)
![License](https://img.shields.io/badge/license-MIT-green)

[中文说明](README_zh.md) · **[Open the microscope →](https://ziyiyang2000.github.io/lexiscope/)**

**Look inside a large language model, one token at a time.** Lexiscope implements byte-level Byte Pair
Encoding (BPE) — the sub-word tokenization used by GPT-style LLMs — and a small decoder-only transformer,
both from scratch in TypeScript. Type any text to see how it becomes tokens, replay the BPE merges step by
step, train your own tokenizer in the browser, and inspect the embeddings, causal attention maps and
next-token probabilities of the bundled model.

</div>

![Tokenizer view](docs/tokenizer.png)

> The bundled model is a small, teaching-scale GPT (about 250,000 parameters, 768-token vocabulary) trained
> from scratch on a procedurally generated English corpus. It demonstrates how LLM components work; it is not a
> production or frontier model.

## Highlights

### Tokenizer

- **Byte-level BPE** — the base vocabulary is the 256 byte values, so any text (any language, emoji, code) can be encoded without unknown tokens.
- **GPT-2 style pre-tokenization** — text is first split into chunks (words with an optional leading space, numbers, punctuation runs, whitespace, contractions) and merges never cross chunk boundaries. Implemented without regular-expression look-ahead.
- **Token strip** — every token is shown as a coloured chip with its id; `Ġ` marks a leading space. Click a chip to see its bytes and the merge that created it.
- **Merge replay** — step through or animate how each pre-token is assembled from bytes by applying merges in the order they were learned.
- **Compression statistics** — UTF-8 bytes, characters, token count, bytes per token, and reduction compared with bytes or characters.
- **Train your own tokenizer** — edit the training text, choose a vocabulary size, and train BPE in the browser. Inspect the merge-frequency curve, switch between your tokenizer and the bundled one, and export the merges as JSON.
- **Vocabulary & merge table** with search.

### Model internals

- **Small GPT from scratch** — token + learned positional embeddings, causal multi-head self-attention, pre-norm residual blocks, GELU MLP, final layer norm and language-model head, with explicit forward and backward passes.
- **Causal attention maps** — for any layer and head, or averaged over heads, with token labels on both axes; thumbnails show all heads of a layer at once.
- **Next-token prediction** — top probabilities and entropy for the token following your prompt.
- **Residual stream viewer** — heatmaps of token embeddings, positional embeddings, attention and MLP outputs, and the residual stream after each layer.
- **Embedding similarity** — cosine similarity between the learned embeddings of the prompt tokens.

### Generation

- Autoregressive generation with temperature, top-k and top-p sampling, one token at a time or all at once; each generated token is coloured, and the distribution used for the next token is shown. Multi-byte characters that are split across byte tokens (Chinese, accents, emoji) are joined before display, so they are shown as characters rather than replacement characters.

Also: bilingual UI (English / 中文), zero runtime dependencies, deployed to GitHub Pages by CI.

## Gallery

| Model internals                    | Generation                         |
| ---------------------------------- | ---------------------------------- |
| ![Model internals](docs/model.png) | ![Generation](docs/generation.png) |

| Tokenizer in 中文                              | Mobile layout                                               |
| ---------------------------------------------- | ----------------------------------------------------------- |
| ![Tokenizer in Chinese](docs/tokenizer-zh.png) | <img src="docs/mobile.png" alt="Mobile layout" width="240"> |

<sub>Screenshots are captured from the production build by <code>scripts/screenshots.mjs</code>.</sub>

## Architecture

```mermaid
flowchart LR
    subgraph bpe [src/bpe — tokenizer]
        R[regex.ts<br/>pre-tokenization]
        B[bpe.ts<br/>BPE training, encoding,<br/>merge traces, JSON]
        R --> B
    end
    subgraph model [src/model — transformer]
        C[corpus.ts<br/>procedural training corpus]
        G[gpt.ts<br/>GPT forward / backward + traces]
        T[train.ts<br/>AdamW, schedules, batches]
        S[serialize.ts<br/>base64 weight bundles]
        P[sample.ts<br/>temperature, top-k, top-p]
        C --> B
        B --> T
        G --> T
        T --> S
        G --> P
    end
    UI[main.ts + ui/<br/>tokenizer, model and generation views]
    B --> UI
    S --> UI
    P --> UI
    TR[scripts/train-model.mjs<br/>offline training of the bundled model] --> S
```

## How it works

**BPE training.** Start with byte sequences of every unique pre-token, weighted by frequency. Count adjacent
pairs, merge the most frequent pair into a new token, and update pair counts incrementally. Repeat until the
target vocabulary size is reached.

**BPE encoding.** For a pre-token, repeatedly merge the adjacent pair whose merge was learned earliest (lowest
rank), exactly as GPT-2 does, and record every intermediate state for the replay view.

**Attention.** For each head,

```
A = softmax(Q Kᵀ / √d + causal mask)      out = A V
```

The causal mask prevents a token from attending to future tokens, which is what makes next-token prediction a
valid objective.

**Training objective.** Mean cross-entropy of the next token, optimised with AdamW, gradient clipping, warm-up
and cosine decay. The bundled weights are produced by `scripts/train-model.mjs` using this repository's code and
stored as base64 float32 JSON.

## Correctness checks

The Vitest suite checks, among other things:

- pre-tokenization is lossless and handles Unicode;
- BPE round-trips arbitrary text, including unseen scripts and emoji, and compresses familiar text;
- merge traces start from bytes and end at the encoded tokens;
- merge serialisation round-trips and rejects malformed data;
- the initial GPT loss is close to `ln |V|`, and the model is causal;
- directional finite-difference derivatives match back-propagation for every GPT parameter;
- model bundles round-trip, top-k / top-p sampling behaves as specified, and training reduces the loss.

## Run locally

```bash
git clone https://github.com/ziyiyang2000/lexiscope.git
cd lexiscope
npm install
npm run dev           # http://localhost:5173
npm test              # unit tests
npm run build         # static site in dist/
npm run train-model   # retrain public/models/lexiscope-gpt.json
npm run screenshots   # regenerate docs/*.png (needs Chrome)
```

## Limitations

- The bundled model is tiny (about 250k parameters) and trained on a small synthetic corpus; its generations imitate that corpus and are not useful for real tasks.
- The tokenizer trained in the browser is independent of the bundled model; model views always use the bundled tokenizer, because the model's embeddings are tied to it.
- Everything runs on the CPU in JavaScript.

## Roadmap

- [ ] Train a small model on a user-provided tokenizer directly in the browser
- [ ] Logit lens view: decode intermediate residual streams into token predictions
- [ ] Compare two tokenizers side by side

## License

[MIT](LICENSE) © 2026 Ziyi Yang
