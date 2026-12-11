/**
 * Procedurally generated English text used to train the demo tokenizer and model.
 * A small stochastic grammar produces varied sentences about science, nature,
 * computing and everyday life, so the corpus has realistic word statistics
 * without redistributing third-party text.
 */
import { Random } from "./rng";

/** Third-person singular verb → plural form ("studies" → "study", "observes" → "observe"). */
function plural(verb: string): string {
  if (verb.endsWith("ies")) return verb.slice(0, -3) + "y";
  if (verb.endsWith("s")) return verb.slice(0, -1);
  return verb;
}

const pick = <T>(r: Random, xs: readonly T[]): T => xs[r.int(xs.length)]!;

const NAMES = [
  "Alice",
  "Ben",
  "Clara",
  "David",
  "Emma",
  "Felix",
  "Grace",
  "Henry",
  "Isla",
  "Jack",
  "Lena",
  "Marco",
  "Nina",
  "Oscar",
  "Priya",
  "Quinn",
];
const PEOPLE = [
  "researcher",
  "student",
  "engineer",
  "teacher",
  "scientist",
  "programmer",
  "artist",
  "doctor",
  "writer",
  "farmer",
  "pilot",
  "musician",
];
const ADJ = [
  "small",
  "large",
  "bright",
  "quiet",
  "ancient",
  "modern",
  "curious",
  "careful",
  "rapid",
  "gentle",
  "complex",
  "simple",
  "hidden",
  "distant",
  "powerful",
  "strange",
];
const NOUNS = [
  "model",
  "network",
  "river",
  "mountain",
  "library",
  "garden",
  "machine",
  "planet",
  "language",
  "signal",
  "pattern",
  "forest",
  "ocean",
  "engine",
  "circuit",
  "algorithm",
  "dataset",
  "telescope",
  "village",
  "market",
];
const VERBS = [
  "studies",
  "builds",
  "observes",
  "improves",
  "describes",
  "explores",
  "measures",
  "designs",
  "tests",
  "explains",
  "discovers",
  "repairs",
];
const PLACES = [
  "in the laboratory",
  "near the river",
  "at the university",
  "in the city",
  "on the island",
  "inside the library",
  "under the stars",
  "across the valley",
  "at the station",
  "in the workshop",
];
const TIMES = [
  "every morning",
  "late at night",
  "during the summer",
  "after the storm",
  "before sunrise",
  "each winter",
  "on weekends",
  "throughout the year",
];
const TECH = [
  "A language model predicts the next token from the tokens before it.",
  "Transformers use attention to combine information across a sequence.",
  "The tokenizer splits text into subword tokens before the model reads it.",
  "Embeddings turn discrete tokens into vectors of real numbers.",
  "Training adjusts the weights to reduce the prediction loss.",
  "Each attention head can focus on a different part of the context.",
  "Neural networks learn patterns from large amounts of data.",
  "The matrix multiplication is the most expensive operation in a transformer.",
  "Gradients tell the optimizer how to change each parameter.",
  "A tensor is a multi dimensional array of numbers.",
];

function sentence(r: Random): string {
  switch (r.int(8)) {
    case 0:
      return `${pick(r, NAMES)} ${pick(r, VERBS)} the ${pick(r, ADJ)} ${pick(r, NOUNS)} ${pick(r, PLACES)}.`;
    case 1:
      return `The ${pick(r, ADJ)} ${pick(r, PEOPLE)} ${pick(r, VERBS)} a ${pick(r, ADJ)} ${pick(r, NOUNS)} ${pick(r, TIMES)}.`;
    case 2:
      return `${pick(r, TIMES).replace(/^./, (c) => c.toUpperCase())}, ${pick(r, NAMES)} and ${pick(r, NAMES)} ${plural(pick(r, VERBS))} the ${pick(r, NOUNS)}.`;
    case 3:
      return pick(r, TECH);
    case 4:
      return `Every ${pick(r, NOUNS)} contains a ${pick(r, ADJ)} ${pick(r, NOUNS)}, and the ${pick(r, PEOPLE)} ${pick(r, VERBS)} it.`;
    case 5:
      return `${pick(r, NAMES)} is a ${pick(r, ADJ)} ${pick(r, PEOPLE)} who ${pick(r, VERBS)} ${pick(r, NOUNS)}s ${pick(r, PLACES)}.`;
    case 6:
      return `Why does the ${pick(r, NOUNS)} change ${pick(r, TIMES)}? The ${pick(r, PEOPLE)} ${pick(r, VERBS)} the answer.`;
    default:
      return `If the ${pick(r, NOUNS)} is ${pick(r, ADJ)}, the ${pick(r, ADJ)} ${pick(r, PEOPLE)} will ${pick(r, VERBS).replace(/s$/, "")} it ${pick(r, PLACES)}.`;
  }
}

export function makeCorpus(seed = 2026, sentences = 9000): string {
  const r = new Random(seed);
  const out: string[] = [];
  for (let i = 0; i < sentences; i++) {
    out.push(sentence(r));
    if (r.float() < 0.12) out.push("\n");
  }
  return out.join(" ").replace(/ \n /g, "\n") + "\n";
}

export const EXAMPLES: { id: string; en: string; zh: string; text: string }[] = [
  {
    id: "llm",
    en: "LLM sentence",
    zh: "大语言模型句子",
    text: "Large language models predict the next token using attention.",
  },
  { id: "code", en: "Code", zh: "代码", text: "def attention(q, k, v):\n    return softmax(q @ k.T / sqrt(d)) @ v" },
  { id: "zh", en: "Chinese", zh: "中文", text: "大语言模型通过注意力机制理解上下文。" },
  { id: "emoji", en: "Emoji & accents", zh: "表情与重音符号", text: "naïve café 🚀✨ — 1234567" },
];
