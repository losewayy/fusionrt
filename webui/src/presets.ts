import type { Locale } from './i18n'

export type PresetKey = 'struct' | 'prose' | 'conv'

const prompts: { key: PresetKey; label: Record<Locale, string>; prompt: Record<Locale, string> }[] = [
  {
    key: 'struct',
    label: { 'zh-CN': '结构化代码 (struct)', en: 'Structured output (struct)' },
    prompt: {
      'zh-CN': '用 JSON 输出当前模型的推理后端、上下文上限、KV 精度与权重格式。',
      en: 'Reply with JSON describing the active backend, context limit, KV precision and weight format.',
    },
  },
  {
    key: 'prose',
    label: { 'zh-CN': '长文解释 (prose)', en: 'Long explanation (prose)' },
    prompt: {
      'zh-CN': '简明解释为什么单一 CUDA Graph 能降低 MoE 冷专家等待时间。',
      en: 'Explain briefly why a single CUDA graph reduces MoE cold-expert stalls.',
    },
  },
  {
    key: 'conv',
    label: { 'zh-CN': '日常问答 (conv)', en: 'Everyday question (conv)' },
    prompt: {
      'zh-CN': '我只有 12 GB 显存，想跑 35B MoE 模型，有什么需要注意的？',
      en: 'I only have 12 GB of VRAM and want to run a 35B MoE model. What should I watch out for?',
    },
  },
]

export function quickPrompts(locale: Locale) {
  return prompts.map(({ key, label, prompt }) => ({ key, label: label[locale], prompt: prompt[locale] }))
}
