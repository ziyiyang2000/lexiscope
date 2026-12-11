/**
 * GPT-2 style pre-tokenisation, implemented without regular-expression look-ahead
 * so it behaves identically in every browser. Text is split into chunks
 * (contractions, words with an optional leading space, numbers, punctuation runs,
 * whitespace) and BPE merges never cross chunk boundaries.
 */

const CONTRACTIONS = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"];

const isLetter = (cp: string) => /\p{L}/u.test(cp);
const isNumber = (cp: string) => /\p{N}/u.test(cp);
const isSpace = (cp: string) => /\s/u.test(cp);

export function preTokenize(text: string): string[] {
  const cps = Array.from(text);
  const chunks: string[] = [];
  let i = 0;
  while (i < cps.length) {
    const start = i;
    const c = cps[i]!;

    // Contractions
    if (c === "'") {
      const two = (cps[i] ?? "") + (cps[i + 1] ?? "");
      const three = two + (cps[i + 2] ?? "");
      if (CONTRACTIONS.includes(three.toLowerCase())) {
        chunks.push(cps.slice(i, i + 3).join(""));
        i += 3;
        continue;
      }
      if (CONTRACTIONS.includes(two.toLowerCase())) {
        chunks.push(cps.slice(i, i + 2).join(""));
        i += 2;
        continue;
      }
    }

    // Optional leading space followed by letters
    let j = i;
    if (c === " " && j + 1 < cps.length && isLetter(cps[j + 1]!)) j++;
    if (isLetter(cps[j]!)) {
      while (j < cps.length && isLetter(cps[j]!)) j++;
      chunks.push(cps.slice(start, j).join(""));
      i = j;
      continue;
    }

    // Optional leading space followed by numbers
    j = i;
    if (c === " " && j + 1 < cps.length && isNumber(cps[j + 1]!)) j++;
    if (isNumber(cps[j]!)) {
      while (j < cps.length && isNumber(cps[j]!)) j++;
      chunks.push(cps.slice(start, j).join(""));
      i = j;
      continue;
    }

    // Optional leading space followed by punctuation / symbols
    j = i;
    if (c === " " && j + 1 < cps.length && !isSpace(cps[j + 1]!) && !isLetter(cps[j + 1]!) && !isNumber(cps[j + 1]!))
      j++;
    if (!isSpace(cps[j]!) && !isLetter(cps[j]!) && !isNumber(cps[j]!)) {
      while (j < cps.length && !isSpace(cps[j]!) && !isLetter(cps[j]!) && !isNumber(cps[j]!)) j++;
      chunks.push(cps.slice(start, j).join(""));
      i = j;
      continue;
    }

    // Whitespace run. Trailing whitespace before a non-space keeps the last space for the next chunk
    // only when that space precedes content; GPT-2 keeps whitespace runs together otherwise.
    j = i;
    while (j < cps.length && isSpace(cps[j]!)) j++;
    if (j < cps.length && j - i > 1) j--;
    chunks.push(cps.slice(i, j).join(""));
    i = j;
  }
  return chunks;
}
