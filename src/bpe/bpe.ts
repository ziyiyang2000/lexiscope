/**
 * Byte-level Byte Pair Encoding (BPE), the sub-word tokenisation used by GPT-style
 * large language models.
 *
 * Training starts from the 256 raw bytes and repeatedly merges the most frequent
 * adjacent pair of tokens into a new token. Because the base alphabet is bytes,
 * every possible text can be encoded without unknown tokens.
 */
import { preTokenize } from "./regex";

export interface Merge {
  rank: number;
  left: number;
  right: number;
  /** Id of the new token produced by this merge. */
  id: number;
  /** Occurrences of the pair when it was merged (training corpora only). */
  count: number;
}

export interface MergeEvent {
  /** Index of the first symbol of the merged pair in the sequence before the merge. */
  position: number;
  left: number;
  right: number;
  id: number;
  rank: number;
}

export interface EncodeTrace {
  chunks: {
    text: string;
    bytes: number[];
    steps: { symbols: number[]; event: MergeEvent | null }[];
    result: number[];
  }[];
  ids: number[];
}

export interface BPEModel {
  format: "lexiscope-bpe";
  version: 1;
  merges: [number, number][];
}

const key = (a: number, b: number) => a * 0x100000 + b;

export class BPETokenizer {
  /** Bytes represented by each token id. */
  readonly vocab: Uint8Array[] = [];
  readonly merges: Merge[] = [];
  private ranks = new Map<number, { rank: number; id: number }>();

  constructor() {
    for (let b = 0; b < 256; b++) this.vocab.push(Uint8Array.of(b));
  }

  get vocabSize(): number {
    return this.vocab.length;
  }

  addMerge(left: number, right: number, count = 0): Merge {
    const id = this.vocab.length;
    const bytes = new Uint8Array(this.vocab[left]!.length + this.vocab[right]!.length);
    bytes.set(this.vocab[left]!, 0);
    bytes.set(this.vocab[right]!, this.vocab[left]!.length);
    this.vocab.push(bytes);
    const m: Merge = { rank: this.merges.length, left, right, id, count };
    this.merges.push(m);
    this.ranks.set(key(left, right), { rank: m.rank, id });
    return m;
  }

  /**
   * Apply BPE merges to a sequence of symbols: repeatedly merge the adjacent pair
   * whose merge was learned earliest (lowest rank), as GPT-2 does.
   */
  applyMerges(symbols: number[], record?: { symbols: number[]; event: MergeEvent | null }[]): number[] {
    let seq = symbols.slice();
    if (record) record.push({ symbols: seq.slice(), event: null });
    while (seq.length >= 2) {
      let bestRank = Infinity;
      let bestPos = -1;
      let bestId = -1;
      for (let i = 0; i < seq.length - 1; i++) {
        const r = this.ranks.get(key(seq[i]!, seq[i + 1]!));
        if (r && r.rank < bestRank) {
          bestRank = r.rank;
          bestPos = i;
          bestId = r.id;
        }
      }
      if (bestPos < 0) break;
      const left = seq[bestPos]!;
      const right = seq[bestPos + 1]!;
      seq = [...seq.slice(0, bestPos), bestId, ...seq.slice(bestPos + 2)];
      if (record)
        record.push({ symbols: seq.slice(), event: { position: bestPos, left, right, id: bestId, rank: bestRank } });
    }
    return seq;
  }

  encode(text: string, trace?: EncodeTrace): number[] {
    const enc = new TextEncoder();
    const ids: number[] = [];
    if (trace) {
      trace.chunks = [];
      trace.ids = [];
    }
    for (const chunk of preTokenize(text)) {
      const bytes = Array.from(enc.encode(chunk));
      const steps: { symbols: number[]; event: MergeEvent | null }[] | undefined = trace ? [] : undefined;
      const out = this.applyMerges(bytes, steps);
      ids.push(...out);
      if (trace && steps) trace.chunks.push({ text: chunk, bytes, steps, result: out });
    }
    if (trace) trace.ids = ids.slice();
    return ids;
  }

  decodeBytes(ids: ArrayLike<number>): Uint8Array {
    let len = 0;
    for (let i = 0; i < ids.length; i++) len += this.vocab[ids[i]!]!.length;
    const out = new Uint8Array(len);
    let o = 0;
    for (let i = 0; i < ids.length; i++) {
      out.set(this.vocab[ids[i]!]!, o);
      o += this.vocab[ids[i]!]!.length;
    }
    return out;
  }

  decode(ids: ArrayLike<number>): string {
    return new TextDecoder("utf-8").decode(this.decodeBytes(ids));
  }

  /**
   * Decode a token sequence for display while keeping token boundaries.
   * A multi-byte character split across tokens is shown once, on the token that
   * supplied its first byte, instead of as replacement characters on each byte.
   * Bytes that do not form a complete character are shown as `\xNN` escapes.
   * Tokens that only continue a character produce no piece of their own.
   */
  decodeTokenSpans(ids: ArrayLike<number>): { index: number; text: string }[] {
    const bytes: number[] = [];
    const owner: number[] = [];
    for (let i = 0; i < ids.length; i++) {
      const chunk = this.vocab[ids[i]!];
      if (!chunk) throw new Error(`token id ${ids[i]} is outside the vocabulary`);
      for (const b of chunk) {
        bytes.push(b);
        owner.push(i);
      }
    }
    const pieces: { index: number; text: string }[] = [];
    const push = (index: number, text: string) => {
      const last = pieces[pieces.length - 1];
      if (last && last.index === index) last.text += text;
      else pieces.push({ index, text });
    };
    const escape = (b: number) => `\\x${b.toString(16).padStart(2, "0")}`;
    let i = 0;
    while (i < bytes.length) {
      const lead = bytes[i]!;
      const len = utf8Length(lead);
      if (len === 1) {
        push(owner[i]!, String.fromCharCode(lead));
        i += 1;
        continue;
      }
      if (len > 1 && validUtf8(bytes, i, len)) {
        push(owner[i]!, new TextDecoder("utf-8").decode(Uint8Array.from(bytes.slice(i, i + len))));
        i += len;
        continue;
      }
      push(owner[i]!, escape(lead));
      i += 1;
    }
    return pieces;
  }

  /** Token text for display; invalid UTF-8 fragments are shown as byte escapes. */
  tokenText(id: number): string {
    const bytes = this.vocab[id]!;
    try {
      return new TextDecoder("utf-8", { fatal: true }).decode(bytes);
    } catch {
      return Array.from(bytes, (b) => `\\x${b.toString(16).padStart(2, "0")}`).join("");
    }
  }

  toJSON(): BPEModel {
    return { format: "lexiscope-bpe", version: 1, merges: this.merges.map((m) => [m.left, m.right]) };
  }

  static fromJSON(raw: unknown): BPETokenizer {
    const m = raw as Partial<BPEModel>;
    if (!m || m.format !== "lexiscope-bpe" || !Array.isArray(m.merges)) throw new Error("not a Lexiscope BPE model");
    const tok = new BPETokenizer();
    for (const pair of m.merges) {
      if (!Array.isArray(pair) || pair.length !== 2) throw new Error("malformed merge");
      const [a, b] = pair;
      if (
        !Number.isInteger(a) ||
        !Number.isInteger(b) ||
        a! < 0 ||
        b! < 0 ||
        a! >= tok.vocabSize ||
        b! >= tok.vocabSize
      ) {
        throw new Error("merge refers to an unknown token");
      }
      tok.addMerge(a!, b!);
    }
    return tok;
  }
}

export interface TrainOptions {
  vocabSize: number;
  /** Stop if the best pair occurs fewer times than this. */
  minFrequency?: number;
  onProgress?: (done: number, total: number) => void;
}

interface Word {
  syms: number[];
  count: number;
}

/**
 * Train BPE merges on a corpus. Unique pre-tokenised chunks are counted once and
 * weighted by frequency; pair statistics are updated incrementally after every merge.
 */
export function trainBPE(text: string, opts: TrainOptions): BPETokenizer {
  const tok = new BPETokenizer();
  const enc = new TextEncoder();
  const counts = new Map<string, number>();
  for (const chunk of preTokenize(text)) counts.set(chunk, (counts.get(chunk) ?? 0) + 1);
  const words: Word[] = Array.from(counts, ([chunk, count]) => ({ syms: Array.from(enc.encode(chunk)), count }));

  // pair -> total weighted count, and pair -> set of word indices containing it
  const pairCounts = new Map<number, number>();
  const pairWords = new Map<number, Set<number>>();
  const addPairs = (w: number, sign: number) => {
    const s = words[w]!.syms;
    const c = words[w]!.count * sign;
    for (let i = 0; i < s.length - 1; i++) {
      const k = key(s[i]!, s[i + 1]!);
      pairCounts.set(k, (pairCounts.get(k) ?? 0) + c);
      if (sign > 0) {
        let set = pairWords.get(k);
        if (!set) pairWords.set(k, (set = new Set()));
        set.add(w);
      }
    }
  };
  for (let w = 0; w < words.length; w++) addPairs(w, 1);

  const target = Math.max(256, opts.vocabSize);
  const minFreq = opts.minFrequency ?? 2;
  while (tok.vocabSize < target) {
    let bestKey = -1;
    let bestCount = 0;
    for (const [k, c] of pairCounts) {
      if (c > bestCount || (c === bestCount && c > 0 && (bestKey < 0 || k < bestKey))) {
        bestCount = c;
        bestKey = k;
      }
    }
    if (bestKey < 0 || bestCount < minFreq) break;
    const left = Math.floor(bestKey / 0x100000);
    const right = bestKey % 0x100000;
    const merge = tok.addMerge(left, right, bestCount);
    const affected = Array.from(pairWords.get(bestKey) ?? []);
    for (const w of affected) {
      const word = words[w]!;
      addPairs(w, -1);
      const s = word.syms;
      const out: number[] = [];
      for (let i = 0; i < s.length; i++) {
        if (i < s.length - 1 && s[i] === left && s[i + 1] === right) {
          out.push(merge.id);
          i++;
        } else out.push(s[i]!);
      }
      word.syms = out;
      addPairs(w, 1);
    }
    pairCounts.delete(bestKey);
    pairWords.delete(bestKey);
    opts.onProgress?.(tok.vocabSize - 256, target - 256);
  }
  return tok;
}

/** GPT-2 style display: spaces shown as Ġ and line breaks as ↵. */
export function displayToken(text: string): string {
  return text.replace(/ /g, "Ġ").replace(/\n/g, "↵").replace(/\t/g, "⇥");
}

function utf8Length(lead: number): number {
  if (lead <= 0x7f) return 1;
  if (lead >= 0xc2 && lead <= 0xdf) return 2;
  if (lead >= 0xe0 && lead <= 0xef) return 3;
  if (lead >= 0xf0 && lead <= 0xf4) return 4;
  return 0;
}

function validUtf8(bytes: number[], i: number, len: number): boolean {
  if (i + len > bytes.length) return false;
  for (let k = 1; k < len; k++) {
    const b = bytes[i + k]!;
    if (b < 0x80 || b > 0xbf) return false;
  }
  const b1 = bytes[i + 1]!;
  const lead = bytes[i]!;
  if (lead === 0xe0 && b1 < 0xa0) return false;
  if (lead === 0xed && b1 > 0x9f) return false;
  if (lead === 0xf0 && b1 < 0x90) return false;
  if (lead === 0xf4 && b1 > 0x8f) return false;
  return true;
}
