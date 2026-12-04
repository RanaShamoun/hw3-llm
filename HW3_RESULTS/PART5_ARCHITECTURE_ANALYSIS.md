# Part 5: Architecture Analysis

## Models and method

I inspected `Qwen/Qwen3.5-0.8B` and compared it with the similarly sized,
full-attention `Qwen/Qwen2.5-0.5B`. Configuration values were read with
`AutoConfig.from_pretrained`; parameter totals were counted from a meta-device
model skeleton, so the model weights were not downloaded. The Qwen3.5 count is
for its language-model `text_config`, not its separate vision encoder.

## Configuration and component parameters

| Model | Total LM parameters | Layers | Attention layout | Hidden | MLP width | Q/KV heads | Head dim | Vocab | Native context |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| Qwen3.5-0.8B | 752,393,024 | 24 (18 linear, 6 full) | hybrid | 1,024 | 3,584 | 8 / 2 | 256 (full-attn) | 248,320 | 262,144 |
| Qwen2.5-0.5B | 494,032,768 | 24 full | full attention with GQA | 896 | 4,864 | 14 / 2 | 64 | 151,936 | 32,768 |

| Component | Qwen3.5-0.8B | Qwen2.5-0.5B |
|---|---:|---:|
| Embedding/output (tied) | 254,279,680 (33.8%) | 136,134,656 (27.6%) |
| Full softmax attention | 44,043,264 (5.9%) | 44,067,840 (8.9%) |
| Linear attention | 189,778,752 (25.2%) | 0 |
| MLP / experts | 264,241,152 (35.1%) | 313,786,368 (63.5%) |
| Norms and other | 50,176 (<0.1%) | 43,904 (<0.1%) |

Embedding/output parameters are counted once because both model configs tie the
word embeddings. Qwen's full attention uses grouped-query attention (GQA), so
the number of key/value heads is smaller than the query-head count.

## KV-cache arithmetic

Assume BF16 keys and values (2 bytes per element), batch size one, and no
additional cache metadata:

`KV bytes = 2 (key and value) × full-attention layers × KV heads × head_dim × context × 2 bytes`

| Model / comparison | At 32,768 tokens | At 262,144 tokens |
|---|---:|---:|
| Qwen3.5-0.8B hybrid (6 full-attention layers) | 402,653,184 B = 0.403 GB | 3,221,225,472 B = 3.221 GB |
| Qwen3.5-0.8B if all 24 layers were full attention with the same dimensions | 1.611 GB | 12.885 GB |
| Qwen2.5-0.5B full attention + GQA (24 layers) | 0.403 GB | 3.221 GB* |

`*` Qwen2.5-0.5B's 262,144-token value is a linear extrapolation, not a supported
configuration; its native context is 32,768 tokens.

At 32k the real Qwen2.5-0.5B baseline happens to have the same KV size as
Qwen3.5-0.8B: Qwen2.5 has four times as many full-attention layers but a
four-times smaller head dimension. Thus it would be misleading to claim that
the hybrid model always uses less cache than every similarly sized full-
attention model. The controlled, same-dimensions comparison shows the hybrid
design's direct cache saving: at 262k, 3.221 GB instead of 12.885 GB, a 4x
reduction.

The 18 Gated DeltaNet layers instead retain a fixed state. Using the config's
16 key heads and 128-wide keys/values, the state is approximately
`18 × 16 × 128 × 128 × 4 bytes = 18.9 MB` in FP32 (about 9.4 MB in BF16);
unlike a KV cache, it does not grow with sequence length.

## Why use hybrid attention?

Hybrid attention keeps full attention in 6 of 24 layers and replaces the other
18 layers' growing KV caches with fixed-size recurrent states. In this model,
the native context rises from Qwen2.5-0.5B's 32k to 262k tokens while the
hybrid's full-attention KV allocation grows linearly from 0.403 GB to 3.221
GB. Relative to using full attention in all 24 Qwen3.5 layers, the cache is
four times smaller at either length, plus about 19 MB of FP32 recurrent state.
This trades some global-attention layers for a bounded state in most layers;
it does not eliminate the cost of the remaining full-attention layers.

## Sources

- [Qwen3.5-0.8B model card](https://huggingface.co/Qwen/Qwen3.5-0.8B)
- [Qwen2.5-0.5B model card](https://huggingface.co/Qwen/Qwen2.5-0.5B)
- `../DeepDataMiningLearning/llm/TUTORIAL_nanolm.md`, §3.3, which documents the
  Qwen3.5 layer pattern and fixed-state comparison.
