export type Lang = "en" | "zh";

export const zh: Record<string, string> = {
  tagline: "大语言模型分词器与注意力显微镜",
  tabTokenizer: "分词器",
  tabModel: "模型内部",
  tabGenerate: "文本生成",
  loading: "正在加载模型…",
  ready: "模型已就绪",
  inputText: "输入文本",
  compare: "对比基准",
  utf8Bytes: "UTF-8 字节",
  characters: "字符",
  tokens: "词元（Token）",
  tokenHint: "每个色块是一个词元；Ġ 表示前导空格。点击色块查看详情。",
  tokenIds: "词元 ID",
  mergeReplay: "BPE 合并过程回放",
  play: "播放",
  pause: "暂停",
  chunk: "预分词片段",
  mergeHint: "BPE 从原始 UTF-8 字节开始，反复合并“最早学到”的相邻词元对，直到没有可用的合并规则。",
  trainTokenizer: "训练你自己的 BPE 分词器",
  trainBtn: "训练",
  vocabTarget: "词表大小",
  useTrained: "使用训练好的分词器",
  useBundled: "使用内置分词器",
  exportMerges: "导出合并规则",
  curveHint: "每一步合并时的词元对频率（对数坐标）。越早的合并对应越常见的词元对。",
  vocabulary: "词表与合并规则表",
  promptTokens: "提示词 → 词元",
  attentionMaps: "因果注意力图",
  layer: "层",
  head: "头",
  view: "视图",
  singleHead: "单个注意力头",
  avgHeads: "所有头的平均",
  allHeads: "本层全部注意力头",
  attnHint: "行是查询词元，列是键词元。格子越亮表示注意力越强。悬停可查看数值。",
  nextToken: "下一个词元预测",
  residual: "残差流与激活",
  tensorSel: "张量",
  residualHint: "行是词元，列是嵌入维度。颜色表示每个数值的符号和大小。",
  similarity: "词元嵌入相似度",
  similarityHint: "提示词中各词元的输入嵌入之间的余弦相似度。",
  sampling: "采样设置",
  prompt: "提示词",
  temperature: "温度",
  maxTokens: "最大词元数",
  stepToken: "生成一个词元",
  generateBtn: "生成",
  resetBtn: "重置",
  seed: "随机种子",
  output: "生成的文本",
  stepDist: "下一个词元的分布",
  footer:
    "Lexiscope 用 TypeScript 从零实现了字节级 BPE 分词和小型 GPT 风格 Transformer（仅解码器大语言模型架构）。所有计算都在浏览器本地完成。",
  off: "关闭",
  bytes: "UTF-8 字节数",
  chars: "字符数",
  tokenCount: "词元数",
  compression: "字节 / 词元",
  reduction: "相对基准减少",
  vocabSize: "词表大小",
  merges: "合并规则数",
  step: "步骤",
  trained: "训练完成",
  entropy: "熵",
  search: "搜索词元…",
  params: "参数量",
  layers: "层数",
  heads: "注意力头数",
  embd: "嵌入维度",
  contextLen: "上下文长度",
  trainedSteps: "训练步数",
  valLoss: "验证损失",
};

export function applyLang(lang: Lang): void {
  document.documentElement.lang = lang === "zh" ? "zh-CN" : "en";
  document.querySelectorAll<HTMLElement>("[data-i18n]").forEach((el) => {
    const key = el.dataset.i18n!;
    if (!el.dataset.en) el.dataset.en = el.textContent ?? "";
    el.textContent = lang === "zh" ? (zh[key] ?? el.dataset.en) : el.dataset.en;
  });
  document.querySelectorAll<HTMLInputElement>("[data-i18n-placeholder]").forEach((el) => {
    const key = el.dataset.i18nPlaceholder!;
    if (!el.dataset.enPh) el.dataset.enPh = el.placeholder;
    el.placeholder = lang === "zh" ? (zh[key] ?? el.dataset.enPh) : el.dataset.enPh;
  });
}

export function t(lang: Lang, key: string, en: string): string {
  return lang === "zh" ? (zh[key] ?? en) : en;
}
