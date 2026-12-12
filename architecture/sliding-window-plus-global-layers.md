# Sliding-window layers plus a few global layers for long text

_Learned: 2026-12-09_

**The problem:** with full attention, every token is matched against every earlier token. The work grows with the square of the length, and the KV cache grows with every token.

**What worked:** most layers use a sliding window, where each token only sees the last W tokens. A few layers stay global and see everything.

- The window is only a mask on the scores. No weights change.
- Far information still arrives through the stack: reach is about layers × W. Mistral 7B: 32 × 4,096 ≈ 131K tokens. That route is blurrier than a direct look, though.
- The global layers bring back exact far recall.

Patterns from the real configs:

| Model | Window | Pattern |
|---|---|---|
| Gemma 4 E2B | 512 | 4 sliding, then 1 global, repeated; the last layer is always global |
| Muse Glimmer 30B | 2,048 | 3 sliding, then 1 global, repeated across 52 layers |
| Mistral 7B | 4,096 | every layer sliding |

KV cache for a mini-gpt-shaped model (8 layers, width 512, fp32) holding a 32,768-token text:

| | Full attention | Window 4,096 |
|---|---|---|
| Per layer | 134 MB | 17 MB |
| 8 layers | 1.07 GB | 134 MB |

```python
i = torch.arange(T)[:, None]
j = torch.arange(T)[None, :]
mask = (j <= i) & (j > i - window)                 # causal, and only the last `window` tokens
scores = scores.masked_fill(~mask, float("-inf"))
```

**Why it matters:** with a window, cost and memory stop growing once the text is longer than the window. Mixing in a few global layers is the usual fix for the recall you lose.

Links: [Mistral 7B](https://arxiv.org/abs/2310.06825), [Longformer](https://arxiv.org/abs/2004.05150), [Gemma 4 E2B config](https://huggingface.co/google/gemma-4-E2B-it/blob/main/config.json)
