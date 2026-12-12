# Grouped-query attention: query heads share K and V to shrink the KV cache

_Learned: 2026-12-09_

**The problem:** when a model writes text, it keeps every earlier token's K and V in memory (the KV cache). With one K and V per head, that cache grows fast and reading it is the slowest part of each new token.

**What worked:** keep one Q per head, but let a group of heads share one K and V. Each head still asks its own question, so the scores stay different. Only the thing being searched is shared.

For a mini-gpt-sized model (8 layers, 8 heads × 64, fp32), here's the KV cache for one 512-token chunk:

| K/V sets | QKV table rows | KV cache per token | KV cache for 512 tokens |
|---|---|---|---|
| 8 (normal multi-head) | 1,536 | 32 KB | 16.8 MB |
| 4 | 1,024 | 16 KB | 8.4 MB |
| 2 | 768 | 8 KB | 4.2 MB |
| 1 (multi-query) | 640 | 4 KB | 2.1 MB |

Real configs I checked: Llama 4 Scout has 40 query heads and 8 K/V sets (5 per group), Qwen3.5-0.8B has 8 and 2, and Muse Glimmer has 32 and 2 (16 per group).

```python
q = q.view(B, T, n_head, hd)                             # 8 query heads
k = k.view(B, T, n_kv_head, hd)                          # e.g. 2 K/V heads
v = v.view(B, T, n_kv_head, hd)
k = k.repeat_interleave(n_head // n_kv_head, dim=2)      # each K/V serves 4 query heads
v = v.repeat_interleave(n_head // n_kv_head, dim=2)
```

**Why it matters:** the cache shrinks in line with the group size and quality barely moves. That's why almost every new model uses it. A trained multi-head model can be converted by averaging the K and V rows in each group, then training a little more.

Links: [GQA paper](https://arxiv.org/abs/2305.13245), [MQA paper](https://arxiv.org/abs/1911.02150)
