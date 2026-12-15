import "./style.css";
import { BPETokenizer, displayToken, trainBPE } from "./bpe/bpe";
import type { EncodeTrace } from "./bpe/bpe";
import { EXAMPLES, makeCorpus } from "./model/corpus";
import { importBundle } from "./model/serialize";
import type { Bundle } from "./model/serialize";
import type { GPT } from "./model/gpt";
import type { ModelTrace } from "./model/gpt";
import { Random } from "./model/rng";
import { lastLogits, samplingDistribution, softmax } from "./model/sample";
import { applyLang, t } from "./ui/i18n";
import type { Lang } from "./ui/i18n";
import { drawAttention, drawMatrix, drawMergeCurve, drawSimilarity } from "./ui/draw";
import type { HeatmapGeometry } from "./ui/draw";

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;

const TOKEN_COLORS = [
  "rgba(52, 211, 153, 0.28)",
  "rgba(56, 189, 248, 0.28)",
  "rgba(167, 139, 250, 0.30)",
  "rgba(251, 191, 36, 0.26)",
  "rgba(244, 114, 182, 0.26)",
  "rgba(45, 212, 191, 0.26)",
];

const state = {
  lang: "en" as Lang,
  bundled: null as BPETokenizer | null,
  tokenizer: null as BPETokenizer | null,
  trained: null as BPETokenizer | null,
  trainedCounts: [] as number[],
  usingTrained: false,
  model: null as GPT | null,
  bundleInfo: null as { steps: number; valLoss: number } | null,
  selectedToken: -1,
  trace: null as EncodeTrace | null,
  chunk: 0,
  mergeStep: 0,
  mergeTimer: 0,
  modelTrace: null as ModelTrace | null,
  modelIds: [] as number[],
  layer: 0,
  head: 0,
  hover: null as { i: number; j: number } | null,
  geom: null as HeatmapGeometry | null,
  genIds: [] as number[],
  genPromptLen: 0,
};

const esc = (s: string) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

function tokLabel(tok: BPETokenizer, id: number): string {
  return displayToken(tok.tokenText(id));
}

// ------------------------------------------------------------------ tabs
function showTab(name: string) {
  document.querySelectorAll<HTMLElement>(".tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  for (const v of ["tokenizer", "model", "generate"]) $(`view-${v}`).classList.toggle("hidden", v !== name);
  requestAnimationFrame(() => renderAll());
}
document.querySelectorAll<HTMLElement>(".tab").forEach((b) => (b.onclick = () => showTab(b.dataset.tab!)));

// ------------------------------------------------------------------ tokenizer view
const textArea = $<HTMLTextAreaElement>("text");

function renderExamples() {
  const box = $("examples");
  box.innerHTML = "";
  for (const ex of EXAMPLES) {
    const b = document.createElement("button");
    b.className = "chip";
    b.textContent = state.lang === "zh" ? ex.zh : ex.en;
    b.onclick = () => {
      textArea.value = ex.text;
      updateTokenizer();
    };
    box.appendChild(b);
  }
}

function renderTokenStrip(container: HTMLElement, tok: BPETokenizer, ids: number[], selectable = true) {
  container.innerHTML = ids
    .map((id, i) => {
      const label = esc(tokLabel(tok, id)) || "∅";
      const sel = selectable && i === state.selectedToken ? " selected" : "";
      return `<span class="tok${sel}" data-i="${i}" style="background:${TOKEN_COLORS[i % TOKEN_COLORS.length]}"><span>${label}</span><span class="id">${id}</span></span>`;
    })
    .join("");
  if (selectable) {
    container.querySelectorAll<HTMLElement>(".tok").forEach((el) => {
      el.onclick = () => {
        state.selectedToken = Number(el.dataset.i);
        renderTokenizer();
      };
    });
  }
}

function updateTokenizer() {
  const tok = state.tokenizer;
  if (!tok) return;
  const trace: EncodeTrace = { chunks: [], ids: [] };
  tok.encode(textArea.value, trace);
  state.trace = trace;
  if (state.chunk >= trace.chunks.length) state.chunk = 0;
  const chunk = trace.chunks[state.chunk];
  state.mergeStep = chunk ? chunk.steps.length - 1 : 0;
  if (state.selectedToken >= trace.ids.length) state.selectedToken = -1;
  renderTokenizer();
}

function renderTokenizer() {
  const tok = state.tokenizer;
  const trace = state.trace;
  if (!tok || !trace) return;
  const text = textArea.value;
  const ids = trace.ids;
  renderTokenStrip($("token-strip"), tok, ids);
  $("token-ids").textContent = `[${ids.join(", ")}]`;

  const bytes = new TextEncoder().encode(text).length;
  const chars = Array.from(text).length;
  const compare = $<HTMLSelectElement>("compare").value;
  const base = compare === "bytes" ? bytes : chars;
  const L = state.lang;
  const items: [string, string][] = [
    [t(L, "bytes", "UTF-8 bytes"), String(bytes)],
    [t(L, "chars", "Characters"), String(chars)],
    [t(L, "tokenCount", "Tokens"), String(ids.length)],
    [t(L, "compression", "Bytes / token"), ids.length ? (bytes / ids.length).toFixed(2) : "—"],
    [t(L, "reduction", "Fewer than baseline"), base ? `${(((base - ids.length) / base) * 100).toFixed(1)}%` : "—"],
    [t(L, "vocabSize", "Vocabulary"), String(tok.vocabSize)],
  ];
  $("tok-stats").innerHTML = items
    .map(([k, v]) => `<div class="stat"><div class="k">${k}</div><div class="v">${v}</div></div>`)
    .join("");

  const detail = $("token-detail");
  if (state.selectedToken >= 0) {
    const id = ids[state.selectedToken]!;
    const b = Array.from(tok.vocab[id]!, (x) => x.toString(16).padStart(2, "0")).join(" ");
    const merge = tok.merges.find((m) => m.id === id);
    const origin = merge
      ? `${tokLabel(tok, merge.left)} + ${tokLabel(tok, merge.right)} (merge #${merge.rank + 1})`
      : L === "zh"
        ? "基础字节"
        : "base byte";
    detail.textContent =
      L === "zh"
        ? `第 ${state.selectedToken + 1} 个词元 · ID ${id} · 文本 "${tokLabel(tok, id)}" · 字节 [${b}] · 来源：${origin}`
        : `token #${state.selectedToken + 1} · id ${id} · text "${tokLabel(tok, id)}" · bytes [${b}] · origin: ${origin}`;
  } else {
    detail.textContent = "";
  }

  // chunk selector
  const sel = $<HTMLSelectElement>("chunk-select");
  sel.innerHTML = trace.chunks
    .map((c, i) => `<option value="${i}">${esc(displayToken(c.text)).replace(/ /g, "&nbsp;") || "∅"}</option>`)
    .join("");
  sel.value = String(state.chunk);
  renderMergeReplay();
  renderVocab();
}

function renderMergeReplay() {
  const tok = state.tokenizer;
  const trace = state.trace;
  if (!tok || !trace) return;
  const chunk = trace.chunks[state.chunk];
  const view = $("merge-view");
  const slider = $<HTMLInputElement>("merge-slider");
  if (!chunk) {
    view.innerHTML = "";
    slider.max = "0";
    $("merge-step-label").textContent = "";
    return;
  }
  slider.max = String(chunk.steps.length - 1);
  slider.value = String(state.mergeStep);
  const L = state.lang;
  $("merge-step-label").textContent =
    L === "zh"
      ? `${t(L, "step", "步骤")} ${state.mergeStep} / ${chunk.steps.length - 1} · ${chunk.bytes.length} 字节 → ${chunk.result.length} 词元`
      : `step ${state.mergeStep} / ${chunk.steps.length - 1} · ${chunk.bytes.length} bytes → ${chunk.result.length} tokens`;
  view.innerHTML = chunk.steps
    .map((s, idx) => {
      if (idx > state.mergeStep) return "";
      const ev = s.event;
      const syms = s.symbols
        .map((id, p) => {
          const merged = ev && p === ev.position ? " merged" : "";
          return `<span class="sym${merged}" style="background:${TOKEN_COLORS[id % TOKEN_COLORS.length]}">${esc(tokLabel(tok, id))}</span>`;
        })
        .join("");
      const label = ev ? `#${ev.rank + 1}` : L === "zh" ? "字节" : "bytes";
      return `<div class="merge-row${idx === state.mergeStep ? " current" : ""}"><span class="lbl">${label}</span>${syms}</div>`;
    })
    .join("");
  const cur = view.querySelector(".current");
  if (cur) cur.scrollIntoView({ block: "nearest" });
}

function renderVocab() {
  const tok = state.tokenizer;
  if (!tok) return;
  const q = $<HTMLInputElement>("vocab-search").value.trim().toLowerCase();
  const items: string[] = [];
  for (let id = 0; id < tok.vocabSize; id++) {
    const label = tokLabel(tok, id);
    const merge = id >= 256 ? tok.merges[id - 256] : undefined;
    const desc = merge ? `${tokLabel(tok, merge.left)} + ${tokLabel(tok, merge.right)}` : "byte";
    if (q && !label.toLowerCase().includes(q) && !String(id).includes(q)) continue;
    items.push(`<div class="vocab-item"><span>${id} · ${esc(label)}</span><span class="m">${esc(desc)}</span></div>`);
    if (items.length > 800) break;
  }
  $("vocab-table").innerHTML = items.join("");
}

textArea.addEventListener("input", updateTokenizer);
$<HTMLSelectElement>("compare").onchange = () => renderTokenizer();
$<HTMLInputElement>("vocab-search").addEventListener("input", renderVocab);
$<HTMLSelectElement>("chunk-select").onchange = (e) => {
  state.chunk = Number((e.target as HTMLSelectElement).value);
  const chunk = state.trace?.chunks[state.chunk];
  state.mergeStep = chunk ? chunk.steps.length - 1 : 0;
  renderMergeReplay();
};
$<HTMLInputElement>("merge-slider").oninput = (e) => {
  state.mergeStep = Number((e.target as HTMLInputElement).value);
  renderMergeReplay();
};
$("merge-prev").onclick = () => {
  state.mergeStep = Math.max(0, state.mergeStep - 1);
  renderMergeReplay();
};
$("merge-next").onclick = () => {
  const chunk = state.trace?.chunks[state.chunk];
  state.mergeStep = Math.min((chunk?.steps.length ?? 1) - 1, state.mergeStep + 1);
  renderMergeReplay();
};
$("merge-play").onclick = () => {
  if (state.mergeTimer) {
    clearInterval(state.mergeTimer);
    state.mergeTimer = 0;
    $("merge-play").textContent = t(state.lang, "play", "Play");
    return;
  }
  const chunk = state.trace?.chunks[state.chunk];
  if (!chunk) return;
  state.mergeStep = 0;
  $("merge-play").textContent = t(state.lang, "pause", "Pause");
  state.mergeTimer = window.setInterval(() => {
    state.mergeStep++;
    if (state.mergeStep >= chunk.steps.length - 1) {
      state.mergeStep = chunk.steps.length - 1;
      clearInterval(state.mergeTimer);
      state.mergeTimer = 0;
      $("merge-play").textContent = t(state.lang, "play", "Play");
    }
    renderMergeReplay();
  }, 450);
};

// tokenizer training
$<HTMLTextAreaElement>("train-corpus").value = makeCorpus(2026, 2500);
const vocabTarget = $<HTMLInputElement>("vocab-target");
vocabTarget.oninput = () => ($("vocab-target-val").textContent = vocabTarget.value);

$("train-bpe").onclick = () => {
  const corpus = $<HTMLTextAreaElement>("train-corpus").value;
  const target = Number(vocabTarget.value);
  $("train-msg").textContent = state.lang === "zh" ? "训练中…" : "training…";
  setTimeout(() => {
    const t0 = performance.now();
    const tok = trainBPE(corpus, { vocabSize: target });
    state.trained = tok;
    state.trainedCounts = tok.merges.map((m) => m.count);
    state.tokenizer = tok;
    state.usingTrained = true;
    const ms = performance.now() - t0;
    $("train-msg").textContent =
      state.lang === "zh"
        ? `训练完成：${tok.merges.length} 条合并规则，词表 ${tok.vocabSize}，用时 ${ms.toFixed(0)} ms。`
        : `Done: ${tok.merges.length} merges, vocabulary ${tok.vocabSize}, ${ms.toFixed(0)} ms.`;
    drawMergeCurve($<HTMLCanvasElement>("merge-curve"), state.trainedCounts);
    updateTokenizer();
    updateModel();
  }, 20);
};
$("use-trained").onclick = () => {
  if (!state.trained) return;
  state.tokenizer = state.trained;
  state.usingTrained = true;
  updateTokenizer();
  updateModel();
};
$("use-bundled").onclick = () => {
  if (!state.bundled) return;
  state.tokenizer = state.bundled;
  state.usingTrained = false;
  updateTokenizer();
  updateModel();
};
$("export-bpe").onclick = () => {
  const tok = state.tokenizer;
  if (!tok) return;
  const blob = new Blob([JSON.stringify(tok.toJSON())], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "lexiscope-bpe-merges.json";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
};

// ------------------------------------------------------------------ model view
const modelText = $<HTMLTextAreaElement>("model-text");

function updateModel() {
  const model = state.model;
  const tok = state.bundled;
  if (!model || !tok) return;
  let ids = tok.encode(modelText.value);
  if (!ids.length) ids = tok.encode(" ");
  if (ids.length > model.config.blockSize) ids = ids.slice(ids.length - model.config.blockSize);
  state.modelIds = ids;
  const trace = {} as ModelTrace;
  model.forward(ids, { trace });
  state.modelTrace = trace;
  renderModel();
}

function promptLabels(): string[] {
  const tok = state.bundled!;
  return state.modelIds.map((id) => tokLabel(tok, id));
}

function currentAttention(): { att: Float32Array; n: number } | null {
  const tr = state.modelTrace;
  if (!tr) return null;
  const layer = tr.layers[Math.min(state.layer, tr.layers.length - 1)]!;
  const n = tr.T;
  if ($<HTMLSelectElement>("attn-mode").value === "avg") {
    const avg = new Float32Array(n * n);
    for (const h of layer.attention) for (let i = 0; i < n * n; i++) avg[i] = avg[i]! + h[i]! / layer.attention.length;
    return { att: avg, n };
  }
  return { att: layer.attention[Math.min(state.head, layer.attention.length - 1)]!, n };
}

function probBars(container: HTMLElement, probs: ArrayLike<number>, k = 10) {
  const tok = state.bundled!;
  const order = Array.from({ length: probs.length }, (_, i) => i)
    .sort((a, b) => probs[b]! - probs[a]!)
    .slice(0, k);
  let h = 0;
  for (let i = 0; i < probs.length; i++) if (probs[i]! > 0) h -= probs[i]! * Math.log2(probs[i]!);
  container.innerHTML =
    order
      .map(
        (id) =>
          `<div class="bar-row"><span class="name">${esc(tokLabel(tok, id)) || "∅"}</span><div class="track"><div class="fill" style="width:${(probs[id]! * 100).toFixed(1)}%"></div></div><span class="p">${(probs[id]! * 100).toFixed(1)}%</span></div>`,
      )
      .join("") + `<div class="hint">${t(state.lang, "entropy", "Entropy")}: ${h.toFixed(2)} bits</div>`;
}

function renderModel() {
  const model = state.model;
  const tok = state.bundled;
  const tr = state.modelTrace;
  if (!model || !tok || !tr) return;
  renderTokenStrip($("model-tokens"), tok, state.modelIds, false);
  const L = state.lang;
  const c = model.config;
  const rows: [string, string][] = [
    [t(L, "params", "Parameters"), model.numParams.toLocaleString()],
    [t(L, "layers", "Layers"), String(c.nLayer)],
    [t(L, "heads", "Attention heads"), String(c.nHead)],
    [t(L, "embd", "Embedding dim"), String(c.nEmbd)],
    [t(L, "contextLen", "Context length"), String(c.blockSize)],
    [t(L, "vocabSize", "Vocabulary"), String(c.vocabSize)],
    [t(L, "trainedSteps", "Training steps"), state.bundleInfo ? String(state.bundleInfo.steps) : "—"],
    [t(L, "valLoss", "Validation loss"), state.bundleInfo ? state.bundleInfo.valLoss.toFixed(3) : "—"],
  ];
  $("model-info").innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("");

  const labels = promptLabels();
  const cur = currentAttention();
  if (cur) state.geom = drawAttention($<HTMLCanvasElement>("attn"), cur.att, labels, state.hover);

  // thumbnails of all heads
  const grid = $("head-grid");
  const layer = tr.layers[Math.min(state.layer, tr.layers.length - 1)]!;
  grid.innerHTML = layer.attention
    .map(
      (_, h) =>
        `<div class="head-cell${h === state.head ? " active" : ""}" data-h="${h}"><canvas></canvas><div>${t(L, "head", "Head")} ${h + 1}</div></div>`,
    )
    .join("");
  grid.querySelectorAll<HTMLElement>(".head-cell").forEach((el) => {
    const h = Number(el.dataset.h);
    drawAttention(el.querySelector("canvas")!, layer.attention[h]!, labels, null, true);
    el.onclick = () => {
      state.head = h;
      $<HTMLSelectElement>("attn-mode").value = "single";
      $<HTMLSelectElement>("head").value = String(h);
      renderModel();
    };
  });

  probBars($("prob-bars"), softmax(lastLogits(model, state.modelIds)));

  // residual stream
  const sel = $<HTMLSelectElement>("residual-select");
  const options: { key: string; label: string; data: Float32Array }[] = [
    { key: "tok", label: L === "zh" ? "词元嵌入" : "token embeddings", data: tr.tokenEmb },
    { key: "pos", label: L === "zh" ? "位置嵌入" : "positional embeddings", data: tr.posEmb },
  ];
  tr.layers.forEach((l, i) => {
    options.push({
      key: `attn${i}`,
      label: `${L === "zh" ? "层" : "layer"} ${i + 1} · ${L === "zh" ? "注意力输出" : "attention output"}`,
      data: l.attnOut,
    });
    options.push({
      key: `mlp${i}`,
      label: `${L === "zh" ? "层" : "layer"} ${i + 1} · ${L === "zh" ? "MLP 输出" : "MLP output"}`,
      data: l.mlpOut,
    });
    options.push({
      key: `res${i}`,
      label: `${L === "zh" ? "层" : "layer"} ${i + 1} · ${L === "zh" ? "残差流" : "residual stream"}`,
      data: l.output,
    });
  });
  options.push({ key: "final", label: L === "zh" ? "最终层归一化" : "final layer norm", data: tr.finalNorm });
  const prev = sel.value;
  sel.innerHTML = options.map((o) => `<option value="${o.key}">${o.label}</option>`).join("");
  sel.value = options.some((o) => o.key === prev) ? prev : `res${tr.layers.length - 1}`;
  const chosen = options.find((o) => o.key === sel.value)!;
  drawMatrix($<HTMLCanvasElement>("residual"), chosen.data, tr.T, c.nEmbd, labels);

  drawSimilarity($<HTMLCanvasElement>("similarity"), tr.tokenEmb, tr.T, c.nEmbd, labels);
}

modelText.addEventListener("input", updateModel);
$<HTMLSelectElement>("residual-select").onchange = () => renderModel();
$<HTMLSelectElement>("attn-mode").onchange = () => renderModel();
$<HTMLSelectElement>("layer").onchange = (e) => {
  state.layer = Number((e.target as HTMLSelectElement).value);
  renderModel();
};
$<HTMLSelectElement>("head").onchange = (e) => {
  state.head = Number((e.target as HTMLSelectElement).value);
  renderModel();
};
const attnCanvas = $<HTMLCanvasElement>("attn");
attnCanvas.addEventListener("mousemove", (e) => {
  const g = state.geom;
  const cur = currentAttention();
  if (!g || !cur) return;
  const r = attnCanvas.getBoundingClientRect();
  const j = Math.floor((e.clientX - r.left - g.left) / g.cell);
  const i = Math.floor((e.clientY - r.top - g.top) / g.cell);
  const labels = promptLabels();
  if (i >= 0 && j >= 0 && i < g.n && j < g.n) {
    state.hover = { i, j };
    $("attn-tip").textContent = `"${labels[i]}" → "${labels[j]}" : ${((cur.att[i * g.n + j] ?? 0) * 100).toFixed(1)}%`;
  } else {
    state.hover = null;
  }
  renderModel();
});
attnCanvas.addEventListener("mouseleave", () => {
  state.hover = null;
  renderModel();
});

// ------------------------------------------------------------------ generation view
function samplingOpts() {
  return {
    temperature: Number($<HTMLInputElement>("temp").value),
    topK: Number($<HTMLInputElement>("topk").value),
    topP: Number($<HTMLInputElement>("topp").value),
  };
}

function resetGeneration() {
  const tok = state.bundled;
  if (!tok) return;
  const ids = tok.encode($<HTMLTextAreaElement>("gen-prompt").value);
  state.genIds = ids.length ? ids : tok.encode("\n");
  state.genPromptLen = state.genIds.length;
  renderGeneration();
}

function renderGeneration() {
  const tok = state.bundled;
  const model = state.model;
  if (!tok || !model) return;
  const promptBytes = tok.decodeBytes(state.genIds.slice(0, state.genPromptLen));
  const dec = new TextDecoder();
  const out = $("gen-output");
  // Colour generated tokens individually. Multi-byte characters split across
  // tokens are joined first, so Chinese, accents and emoji stay readable.
  let html = `<span class="prompt">${esc(dec.decode(promptBytes))}</span>`;
  const genTokens = state.genIds.slice(state.genPromptLen);
  for (const span of tok.decodeTokenSpans(genTokens)) {
    html += `<span class="g" style="background:${TOKEN_COLORS[span.index % TOKEN_COLORS.length]}">${esc(span.text)}</span>`;
  }
  out.innerHTML = html;
  const dist = samplingDistribution(lastLogits(model, state.genIds), samplingOpts());
  probBars($("gen-probs"), dist, 8);
}

function generateStep(rng: Random): void {
  const model = state.model!;
  const dist = samplingDistribution(lastLogits(model, state.genIds), samplingOpts());
  state.genIds.push(rng.choice(dist));
}

let genCounter = 0;
$("gen-step").onclick = () => {
  if (!state.model) return;
  generateStep(new Random(Number($<HTMLInputElement>("gen-seed").value) + state.genIds.length * 7919 + genCounter++));
  renderGeneration();
};
$("gen-run").onclick = () => {
  if (!state.model) return;
  resetGeneration();
  const rng = new Random(Number($<HTMLInputElement>("gen-seed").value) || 1);
  const n = Number($<HTMLInputElement>("gen-len").value);
  let i = 0;
  const tick = () => {
    for (let k = 0; k < 2 && i < n; k++, i++) generateStep(rng);
    renderGeneration();
    if (i < n) setTimeout(tick, 30);
  };
  tick();
};
$("gen-reset").onclick = () => resetGeneration();
$<HTMLTextAreaElement>("gen-prompt").addEventListener("input", resetGeneration);

const bindOut = (id: string, out: string, f: (v: number) => string) => {
  const el = $<HTMLInputElement>(id);
  const o = $(out);
  const upd = () => (o.textContent = f(Number(el.value)));
  el.addEventListener("input", () => {
    upd();
    if (state.model) renderGeneration();
  });
  upd();
};
bindOut("temp", "temp-val", (v) => v.toFixed(2));
bindOut("topk", "topk-val", (v) => (v === 0 ? t(state.lang, "off", "off") : String(v)));
bindOut("topp", "topp-val", (v) => v.toFixed(2));
bindOut("gen-len", "gen-len-val", (v) => String(v));

// ------------------------------------------------------------------ language
function setLang(lang: Lang) {
  state.lang = lang;
  applyLang(lang);
  $("lang").textContent = lang === "zh" ? "EN" : "中文";
  renderExamples();
  if (state.model) $("status").textContent = t(lang, "ready", "model ready");
  renderAll();
}
$("lang").onclick = () => setLang(state.lang === "en" ? "zh" : "en");

function renderAll() {
  renderTokenizer();
  if (state.modelTrace) renderModel();
  if (state.model) renderGeneration();
  if (state.trainedCounts.length) drawMergeCurve($<HTMLCanvasElement>("merge-curve"), state.trainedCounts);
}
window.addEventListener("resize", () => renderAll());

// ------------------------------------------------------------------ load
async function load() {
  try {
    let bundle: Bundle | null = null;
    try {
      const res = await fetch("./models/lexiscope-gpt.json");
      const type = res.headers.get("content-type") ?? "";
      if (res.ok && !type.includes("text/html")) bundle = (await res.json()) as Bundle;
    } catch {
      bundle = null;
    }
    if (!bundle) {
      // No bundled model: still offer the tokenizer, trained on the sample corpus.
      const tok = trainBPE(makeCorpus(), { vocabSize: 768 });
      state.bundled = tok;
      state.tokenizer = tok;
      $("status").textContent =
        state.lang === "zh" ? "未找到内置模型，仅分词器可用" : "bundled model not found; tokenizer only";
      updateTokenizer();
      return;
    }
    const { model, tokenizer, trainedSteps, valLoss } = importBundle(bundle);
    state.model = model;
    state.bundled = tokenizer;
    state.tokenizer = tokenizer;
    state.bundleInfo = { steps: trainedSteps, valLoss };
    const layerSel = $<HTMLSelectElement>("layer");
    const headSel = $<HTMLSelectElement>("head");
    layerSel.innerHTML = Array.from(
      { length: model.config.nLayer },
      (_, i) => `<option value="${i}">${i + 1}</option>`,
    ).join("");
    headSel.innerHTML = Array.from(
      { length: model.config.nHead },
      (_, i) => `<option value="${i}">${i + 1}</option>`,
    ).join("");
    $("status").textContent = t(state.lang, "ready", "model ready");
    $("status").classList.add("ready");
    updateTokenizer();
    updateModel();
    resetGeneration();
    // Show the bundled tokenizer's own merge statistics.
    state.trainedCounts = [];
    drawMergeCurve(
      $<HTMLCanvasElement>("merge-curve"),
      tokenizer.merges.map((m) => m.count),
    );
  } catch (e) {
    $("status").textContent = e instanceof Error ? e.message : String(e);
  }
}

const params = new URLSearchParams(location.search);
textArea.value = params.get("text") ?? EXAMPLES[0]!.text;
modelText.value = params.get("prompt") ?? "The language model predicts the next";
$<HTMLTextAreaElement>("gen-prompt").value = "Attention lets tokens";
setLang(params.get("lang") === "zh" ? "zh" : "en");
if (params.get("tab")) showTab(params.get("tab")!);
void load().then(() => {
  // Train a tokenizer on the sample corpus so the merge curve is populated on first view.
  const t0 = performance.now();
  const tok = trainBPE($<HTMLTextAreaElement>("train-corpus").value, { vocabSize: Number(vocabTarget.value) });
  state.trained = tok;
  state.trainedCounts = tok.merges.map((m) => m.count);
  $("train-msg").textContent =
    state.lang === "zh"
      ? `已在示例语料上训练：${tok.merges.length} 条合并规则，用时 ${(performance.now() - t0).toFixed(0)} ms。当前分词使用内置分词器。`
      : `Trained on the sample corpus: ${tok.merges.length} merges in ${(performance.now() - t0).toFixed(0)} ms. Tokenization currently uses the bundled tokenizer.`;
  drawMergeCurve($<HTMLCanvasElement>("merge-curve"), state.trainedCounts);
});

(window as unknown as { lexiscope: unknown }).lexiscope = { state, showTab };
