/**
 * A compact GPT-style decoder-only transformer over BPE tokens, written from scratch
 * with explicit forward and backward passes (no autodiff tape).
 *
 *   x₀ = wte[token] + wpe[position]
 *   for each block:  x ← x + Attn(LN₁(x));  x ← x + MLP(LN₂(x))
 *   logits = LN_f(x) · W_lm
 *
 * The forward pass can record every intermediate activation and attention map,
 * which the microscope UI displays.
 */
import { Random } from "./rng";

export interface GPTConfig {
  vocabSize: number;
  blockSize: number;
  nLayer: number;
  nHead: number;
  nEmbd: number;
}

export interface Param {
  name: string;
  data: Float32Array;
  grad: Float32Array;
  rows: number;
  cols: number;
  decay: boolean;
}

export interface LayerTrace {
  /** Residual stream entering the block: [T, C] */
  input: Float32Array;
  /** Attention weights, one [T, T] matrix per head. */
  attention: Float32Array[];
  /** Output of the attention sub-layer before the residual add. */
  attnOut: Float32Array;
  /** Output of the MLP sub-layer before the residual add. */
  mlpOut: Float32Array;
  /** Residual stream leaving the block. */
  output: Float32Array;
}

export interface ModelTrace {
  tokens: number[];
  tokenEmb: Float32Array;
  posEmb: Float32Array;
  layers: LayerTrace[];
  finalNorm: Float32Array;
  logits: Float32Array;
  T: number;
}

const GELU_C = Math.sqrt(2 / Math.PI);

function gelu(x: number): number {
  return 0.5 * x * (1 + Math.tanh(GELU_C * (x + 0.044715 * x * x * x)));
}

function geluGrad(x: number): number {
  const u = GELU_C * (x + 0.044715 * x * x * x);
  const t = Math.tanh(u);
  return 0.5 * (1 + t) + 0.5 * x * (1 - t * t) * GELU_C * (1 + 3 * 0.044715 * x * x);
}

/** out[M, N] = a[M, K] · b[K, N] */
function mm(a: Float32Array, b: Float32Array, out: Float32Array, M: number, K: number, N: number): void {
  out.fill(0);
  for (let i = 0; i < M; i++) {
    for (let k = 0; k < K; k++) {
      const aik = a[i * K + k]!;
      if (aik === 0) continue;
      for (let j = 0; j < N; j++) out[i * N + j] = out[i * N + j]! + aik * b[k * N + j]!;
    }
  }
}

/** da += dout · bᵀ ; db += aᵀ · dout */
function mmBackward(
  a: Float32Array,
  b: Float32Array,
  dout: Float32Array,
  da: Float32Array | null,
  db: Float32Array | null,
  M: number,
  K: number,
  N: number,
): void {
  if (da) {
    for (let i = 0; i < M; i++) {
      for (let k = 0; k < K; k++) {
        let s = 0;
        for (let j = 0; j < N; j++) s += dout[i * N + j]! * b[k * N + j]!;
        da[i * K + k] = da[i * K + k]! + s;
      }
    }
  }
  if (db) {
    for (let k = 0; k < K; k++) {
      for (let i = 0; i < M; i++) {
        const aik = a[i * K + k]!;
        if (aik === 0) continue;
        for (let j = 0; j < N; j++) db[k * N + j] = db[k * N + j]! + aik * dout[i * N + j]!;
      }
    }
  }
}

interface LNCache {
  xhat: Float32Array;
  rstd: Float32Array;
}

function layerNorm(
  x: Float32Array,
  g: Float32Array,
  b: Float32Array,
  out: Float32Array,
  T: number,
  C: number,
  cache?: LNCache,
): void {
  for (let t = 0; t < T; t++) {
    const o = t * C;
    let mean = 0;
    for (let c = 0; c < C; c++) mean += x[o + c]!;
    mean /= C;
    let v = 0;
    for (let c = 0; c < C; c++) v += (x[o + c]! - mean) ** 2;
    const rstd = 1 / Math.sqrt(v / C + 1e-5);
    if (cache) cache.rstd[t] = rstd;
    for (let c = 0; c < C; c++) {
      const xh = (x[o + c]! - mean) * rstd;
      if (cache) cache.xhat[o + c] = xh;
      out[o + c] = xh * g[c]! + b[c]!;
    }
  }
}

function layerNormBackward(
  dout: Float32Array,
  cache: LNCache,
  g: Float32Array,
  dx: Float32Array,
  dg: Float32Array,
  db: Float32Array,
  T: number,
  C: number,
): void {
  for (let t = 0; t < T; t++) {
    const o = t * C;
    let s1 = 0;
    let s2 = 0;
    for (let c = 0; c < C; c++) {
      const dxh = dout[o + c]! * g[c]!;
      s1 += dxh;
      s2 += dxh * cache.xhat[o + c]!;
      dg[c] = dg[c]! + dout[o + c]! * cache.xhat[o + c]!;
      db[c] = db[c]! + dout[o + c]!;
    }
    const rstd = cache.rstd[t]!;
    for (let c = 0; c < C; c++) {
      const dxh = dout[o + c]! * g[c]!;
      dx[o + c] = dx[o + c]! + (rstd / C) * (C * dxh - s1 - cache.xhat[o + c]! * s2);
    }
  }
}

interface Block {
  ln1g: Param;
  ln1b: Param;
  wqkv: Param;
  wo: Param;
  ln2g: Param;
  ln2b: Param;
  fcw: Param;
  fcb: Param;
  projw: Param;
  projb: Param;
}

interface BlockCache {
  input: Float32Array;
  ln1: Float32Array;
  ln1c: LNCache;
  qkv: Float32Array;
  att: Float32Array[]; // heads × [T, T]
  attout: Float32Array; // concatenated heads [T, C]
  attproj: Float32Array;
  res1: Float32Array;
  ln2: Float32Array;
  ln2c: LNCache;
  fc: Float32Array; // pre-activation [T, 4C]
  fca: Float32Array; // post-GELU
  mlpproj: Float32Array;
  output: Float32Array;
}

export class GPT {
  readonly params: Param[] = [];
  readonly wte: Param;
  readonly wpe: Param;
  readonly blocks: Block[] = [];
  readonly lnfg: Param;
  readonly lnfb: Param;
  readonly lmHead: Param;

  constructor(
    readonly config: GPTConfig,
    seed = 42,
  ) {
    const { vocabSize, blockSize, nLayer, nHead, nEmbd: C } = config;
    if (C % nHead !== 0) throw new Error("nEmbd must be divisible by nHead");
    const rng = new Random(seed);
    const make = (
      name: string,
      rows: number,
      cols: number,
      init: "normal" | "zeros" | "ones",
      decay: boolean,
      std = 0.02,
    ) => {
      const data = new Float32Array(rows * cols);
      if (init === "normal") for (let i = 0; i < data.length; i++) data[i] = rng.normal(std);
      if (init === "ones") data.fill(1);
      const p: Param = { name, data, grad: new Float32Array(rows * cols), rows, cols, decay };
      this.params.push(p);
      return p;
    };
    const residStd = 0.02 / Math.sqrt(2 * nLayer);
    this.wte = make("wte", vocabSize, C, "normal", false);
    this.wpe = make("wpe", blockSize, C, "normal", false);
    for (let l = 0; l < nLayer; l++) {
      const n = `h${l}.`;
      this.blocks.push({
        ln1g: make(n + "ln1.g", 1, C, "ones", false),
        ln1b: make(n + "ln1.b", 1, C, "zeros", false),
        wqkv: make(n + "attn.qkv", C, 3 * C, "normal", true),
        wo: make(n + "attn.proj", C, C, "normal", true, residStd),
        ln2g: make(n + "ln2.g", 1, C, "ones", false),
        ln2b: make(n + "ln2.b", 1, C, "zeros", false),
        fcw: make(n + "mlp.fc", C, 4 * C, "normal", true),
        fcb: make(n + "mlp.fc.b", 1, 4 * C, "zeros", false),
        projw: make(n + "mlp.proj", 4 * C, C, "normal", true, residStd),
        projb: make(n + "mlp.proj.b", 1, C, "zeros", false),
      });
    }
    this.lnfg = make("lnf.g", 1, C, "ones", false);
    this.lnfb = make("lnf.b", 1, C, "zeros", false);
    this.lmHead = make("lm_head", C, vocabSize, "normal", true);
  }

  get numParams(): number {
    return this.params.reduce((s, p) => s + p.data.length, 0);
  }

  zeroGrad(): void {
    for (const p of this.params) p.grad.fill(0);
  }

  /** Forward pass for one sequence. Returns logits [T, V] and, optionally, cached activations for backward / visualisation. */
  forward(tokens: ArrayLike<number>, opts: { cache?: ForwardCache; trace?: ModelTrace } = {}): Float32Array {
    const { nHead: H, nEmbd: C, vocabSize: V, blockSize } = this.config;
    const T = tokens.length;
    if (T === 0) throw new Error("empty sequence");
    if (T > blockSize) throw new Error(`sequence of ${T} tokens exceeds block size ${blockSize}`);
    const d = C / H;
    const cache = opts.cache;
    const trace = opts.trace;

    const x0 = new Float32Array(T * C);
    for (let t = 0; t < T; t++) {
      const id = tokens[t]!;
      if (id < 0 || id >= this.config.vocabSize) throw new Error(`token id ${id} out of range`);
      for (let c = 0; c < C; c++) x0[t * C + c] = this.wte.data[id * C + c]! + this.wpe.data[t * C + c]!;
    }
    if (trace) {
      trace.tokens = Array.from(tokens as ArrayLike<number>);
      trace.tokenEmb = new Float32Array(T * C);
      trace.posEmb = new Float32Array(T * C);
      for (let t = 0; t < T; t++) {
        trace.tokenEmb.set(this.wte.data.subarray(tokens[t]! * C, tokens[t]! * C + C), t * C);
        trace.posEmb.set(this.wpe.data.subarray(t * C, t * C + C), t * C);
      }
      trace.layers = [];
      trace.T = T;
    }

    let x: Float32Array = x0;
    const blockCaches: BlockCache[] = [];
    for (const blk of this.blocks) {
      const bc: BlockCache = {
        input: x,
        ln1: new Float32Array(T * C),
        ln1c: { xhat: new Float32Array(T * C), rstd: new Float32Array(T) },
        qkv: new Float32Array(T * 3 * C),
        att: [],
        attout: new Float32Array(T * C),
        attproj: new Float32Array(T * C),
        res1: new Float32Array(T * C),
        ln2: new Float32Array(T * C),
        ln2c: { xhat: new Float32Array(T * C), rstd: new Float32Array(T) },
        fc: new Float32Array(T * 4 * C),
        fca: new Float32Array(T * 4 * C),
        mlpproj: new Float32Array(T * C),
        output: new Float32Array(T * C),
      };
      layerNorm(x, blk.ln1g.data, blk.ln1b.data, bc.ln1, T, C, bc.ln1c);
      mm(bc.ln1, blk.wqkv.data, bc.qkv, T, C, 3 * C);
      const scale = 1 / Math.sqrt(d);
      for (let h = 0; h < H; h++) {
        const att = new Float32Array(T * T);
        for (let i = 0; i < T; i++) {
          let max = -Infinity;
          for (let j = 0; j <= i; j++) {
            let s = 0;
            for (let e = 0; e < d; e++) s += bc.qkv[i * 3 * C + h * d + e]! * bc.qkv[j * 3 * C + C + h * d + e]!;
            s *= scale;
            att[i * T + j] = s;
            if (s > max) max = s;
          }
          let z = 0;
          for (let j = 0; j <= i; j++) {
            const ev = Math.exp(att[i * T + j]! - max);
            att[i * T + j] = ev;
            z += ev;
          }
          for (let j = 0; j <= i; j++) att[i * T + j] = att[i * T + j]! / z;
          for (let j = 0; j <= i; j++) {
            const a = att[i * T + j]!;
            for (let e = 0; e < d; e++)
              bc.attout[i * C + h * d + e] = bc.attout[i * C + h * d + e]! + a * bc.qkv[j * 3 * C + 2 * C + h * d + e]!;
          }
        }
        bc.att.push(att);
      }
      mm(bc.attout, blk.wo.data, bc.attproj, T, C, C);
      for (let i = 0; i < T * C; i++) bc.res1[i] = x[i]! + bc.attproj[i]!;
      layerNorm(bc.res1, blk.ln2g.data, blk.ln2b.data, bc.ln2, T, C, bc.ln2c);
      mm(bc.ln2, blk.fcw.data, bc.fc, T, C, 4 * C);
      for (let i = 0; i < T * 4 * C; i++) {
        const v = bc.fc[i]! + blk.fcb.data[i % (4 * C)]!;
        bc.fc[i] = v;
        bc.fca[i] = gelu(v);
      }
      mm(bc.fca, blk.projw.data, bc.mlpproj, T, 4 * C, C);
      for (let i = 0; i < T * C; i++) bc.output[i] = bc.res1[i]! + bc.mlpproj[i]! + blk.projb.data[i % C]!;
      if (trace) {
        trace.layers.push({
          input: bc.input.slice(),
          attention: bc.att.map((a) => a.slice()),
          attnOut: bc.attproj.slice(),
          mlpOut: bc.mlpproj.slice(),
          output: bc.output.slice(),
        });
      }
      blockCaches.push(bc);
      x = bc.output;
    }
    const lnf = new Float32Array(T * C);
    const lnfc: LNCache = { xhat: new Float32Array(T * C), rstd: new Float32Array(T) };
    layerNorm(x, this.lnfg.data, this.lnfb.data, lnf, T, C, lnfc);
    const logits = new Float32Array(T * V);
    mm(lnf, this.lmHead.data, logits, T, C, V);
    if (trace) {
      trace.finalNorm = lnf.slice();
      trace.logits = logits.slice();
    }
    if (cache) {
      cache.tokens = Array.from(tokens as ArrayLike<number>);
      cache.blocks = blockCaches;
      cache.lnf = lnf;
      cache.lnfc = lnfc;
      cache.T = T;
    }
    return logits;
  }

  /**
   * Forward + backward for next-token prediction on one sequence.
   * `targets[t]` is the token that follows `tokens[t]`; returns the mean cross-entropy.
   */
  lossAndBackward(tokens: ArrayLike<number>, targets: ArrayLike<number>): number {
    const { nHead: H, nEmbd: C, vocabSize: V } = this.config;
    const cache: ForwardCache = {
      tokens: [],
      blocks: [],
      lnf: new Float32Array(0),
      lnfc: { xhat: new Float32Array(0), rstd: new Float32Array(0) },
      T: 0,
    };
    const logits = this.forward(tokens, { cache });
    const T = cache.T;
    const d = C / H;
    const dlogits = new Float32Array(T * V);
    let loss = 0;
    for (let t = 0; t < T; t++) {
      const o = t * V;
      let max = -Infinity;
      for (let v = 0; v < V; v++) max = Math.max(max, logits[o + v]!);
      let z = 0;
      for (let v = 0; v < V; v++) {
        dlogits[o + v] = Math.exp(logits[o + v]! - max);
        z += dlogits[o + v]!;
      }
      const y = targets[t]!;
      loss += -(logits[o + y]! - max - Math.log(z));
      for (let v = 0; v < V; v++) dlogits[o + v] = (dlogits[o + v]! / z - (v === y ? 1 : 0)) / T;
    }
    loss /= T;

    // head
    const dlnf = new Float32Array(T * C);
    mmBackward(cache.lnf, this.lmHead.data, dlogits, dlnf, this.lmHead.grad, T, C, V);
    let dx: Float32Array = new Float32Array(T * C);
    layerNormBackward(dlnf, cache.lnfc, this.lnfg.data, dx, this.lnfg.grad, this.lnfb.grad, T, C);

    for (let l = this.blocks.length - 1; l >= 0; l--) {
      const blk = this.blocks[l]!;
      const bc = cache.blocks[l]!;
      // residual: output = res1 + mlpproj + bias
      const dres1 = dx.slice();
      const dmlp = dx;
      for (let i = 0; i < T * C; i++) blk.projb.grad[i % C] = blk.projb.grad[i % C]! + dmlp[i]!;
      const dfca = new Float32Array(T * 4 * C);
      mmBackward(bc.fca, blk.projw.data, dmlp, dfca, blk.projw.grad, T, 4 * C, C);
      const dfc = new Float32Array(T * 4 * C);
      for (let i = 0; i < T * 4 * C; i++) {
        dfc[i] = dfca[i]! * geluGrad(bc.fc[i]!);
        blk.fcb.grad[i % (4 * C)] = blk.fcb.grad[i % (4 * C)]! + dfc[i]!;
      }
      const dln2 = new Float32Array(T * C);
      mmBackward(bc.ln2, blk.fcw.data, dfc, dln2, blk.fcw.grad, T, C, 4 * C);
      layerNormBackward(dln2, bc.ln2c, blk.ln2g.data, dres1, blk.ln2g.grad, blk.ln2b.grad, T, C);

      // residual: res1 = input + attproj
      const dinput = dres1.slice();
      const dattproj = dres1;
      const dattout = new Float32Array(T * C);
      mmBackward(bc.attout, blk.wo.data, dattproj, dattout, blk.wo.grad, T, C, C);
      const dqkv = new Float32Array(T * 3 * C);
      const scale = 1 / Math.sqrt(d);
      for (let h = 0; h < H; h++) {
        const att = bc.att[h]!;
        for (let i = 0; i < T; i++) {
          // dV and dA
          const dA = new Float32Array(i + 1);
          for (let j = 0; j <= i; j++) {
            let s = 0;
            for (let e = 0; e < d; e++) {
              const g = dattout[i * C + h * d + e]!;
              s += g * bc.qkv[j * 3 * C + 2 * C + h * d + e]!;
              dqkv[j * 3 * C + 2 * C + h * d + e] = dqkv[j * 3 * C + 2 * C + h * d + e]! + att[i * T + j]! * g;
            }
            dA[j] = s;
          }
          let dot = 0;
          for (let j = 0; j <= i; j++) dot += dA[j]! * att[i * T + j]!;
          for (let j = 0; j <= i; j++) {
            const ds = att[i * T + j]! * (dA[j]! - dot) * scale;
            for (let e = 0; e < d; e++) {
              dqkv[i * 3 * C + h * d + e] = dqkv[i * 3 * C + h * d + e]! + ds * bc.qkv[j * 3 * C + C + h * d + e]!;
              dqkv[j * 3 * C + C + h * d + e] = dqkv[j * 3 * C + C + h * d + e]! + ds * bc.qkv[i * 3 * C + h * d + e]!;
            }
          }
        }
      }
      const dln1 = new Float32Array(T * C);
      mmBackward(bc.ln1, blk.wqkv.data, dqkv, dln1, blk.wqkv.grad, T, C, 3 * C);
      layerNormBackward(dln1, bc.ln1c, blk.ln1g.data, dinput, blk.ln1g.grad, blk.ln1b.grad, T, C);
      dx = dinput;
    }

    for (let t = 0; t < T; t++) {
      const id = cache.tokens[t]!;
      for (let c = 0; c < C; c++) {
        this.wte.grad[id * C + c] = this.wte.grad[id * C + c]! + dx[t * C + c]!;
        this.wpe.grad[t * C + c] = this.wpe.grad[t * C + c]! + dx[t * C + c]!;
      }
    }
    return loss;
  }
}

export interface ForwardCache {
  tokens: number[];
  blocks: BlockCache[];
  lnf: Float32Array;
  lnfc: LNCache;
  T: number;
}
