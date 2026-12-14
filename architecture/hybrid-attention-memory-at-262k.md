# Why Qwen3.5 mixes 18 linear and 6 full layers: memory at 262K tokens

_Learned: 2026-12-13_

**The problem:** Qwen3.5-0.8B reads up to 262,144 tokens. With normal attention in every layer, the KV cache alone would be far bigger than the model.

**What worked:** working out the memory for each design from the config (bf16, 2 bytes a number; K and V each 256 numbers per KV set).

| Design | KV memory at 262,144 tokens |
|---|---|
| Qwen3.5 as built: 6 full layers, 2 KV sets (GQA) | **3.2 GB** (+ 18.9 MB of sheets) |
| All 24 layers full, GQA kept | 12.9 GB |
| All 24 layers full, 8 KV sets (no GQA) | 51.5 GB |

Per layer, the full layer grows with the text and the linear layer doesn't:

| Tokens | 1 full layer | 1 linear layer (16 sheets, float32) |
|---|---|---|
| 100 | 0.2 MB | 1 MB |
| 1,000 | 2 MB | 1 MB |
| 10,000 | 20 MB | 1 MB |
| 262,144 | 537 MB | 1 MB |

```python
kv_bytes = full_layers * kv_sets * head_dim * 2 * 2 * tokens   # K and V, 2 bytes each
kv_bytes = 6 * 2 * 256 * 2 * 2 * 262_144                       # 3,221,225,472 bytes = 3.2 GB
```

**Why it matters:** for short texts the linear layers are actually a bit heavier. Over long texts they're what makes 262K fit. The 6 full layers are kept because the sheets blur, and exact recall of one old detail needs a real lookup.

Links: [Qwen3.5-0.8B config](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json)
