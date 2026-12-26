export interface CanonicalModelSpec {
  id: string;
  label: string;
  num_layers: number;
  hidden_size: number;
  num_kv_heads: number;
  head_dim: number;
  kv_dim: number;
  intermediate_size: number;
  total_model_params: number;
  params_b: number;
}

const RAW_MODELS: readonly [
  string,
  string,
  number,
  number,
  number,
  number,
  number,
][] = [
  ['Qwen/Qwen2.5-3B-Instruct', 'Qwen2.5-3B', 36, 2048, 2, 11008, 3_085_938_688],
  ['Qwen/Qwen2.5-7B-Instruct', 'Qwen2.5-7B', 28, 3584, 4, 18944, 7_615_616_512],
  ['meta-llama/Llama-3-8B-Instruct', 'Llama-3-8B', 32, 4096, 8, 14336, 8_030_261_248],
  ['Qwen/Qwen2.5-14B-Instruct', 'Qwen2.5-14B', 48, 5120, 8, 13824, 14_770_033_664],
  ['Qwen/Qwen2.5-32B-Instruct', 'Qwen2.5-32B', 64, 5120, 8, 27648, 32_763_876_352],
  ['meta-llama/Llama-3.3-70B-Instruct', 'Llama-3.3-70B', 80, 8192, 8, 28672, 70_553_706_496],
];

export const MODEL_CATALOG: readonly CanonicalModelSpec[] = RAW_MODELS.map(
  ([id, label, num_layers, hidden_size, num_kv_heads, intermediate_size, total_model_params]) => ({
    id,
    label,
    num_layers,
    hidden_size,
    num_kv_heads,
    head_dim: 128,
    kv_dim: num_kv_heads * 128,
    intermediate_size,
    total_model_params,
    params_b: total_model_params / 1e9,
  })
);

const ALIASES: Record<string, string> = {
  'meta-llama/Meta-Llama-3-8B-Instruct': 'meta-llama/Llama-3-8B-Instruct',
  'meta-llama/Meta-Llama-3-70B-Instruct': 'meta-llama/Llama-3.3-70B-Instruct',
};

export function findModelSpec(modelId: string): CanonicalModelSpec | undefined {
  const canonical = ALIASES[modelId] ?? modelId;
  return MODEL_CATALOG.find((m) => m.id === canonical);
}
