# Two full-attention layers win back most of what linear attention loses

_Learned: 2026-12-18_

**The problem:** linear attention keeps one fixed-size summary sheet per head instead of every earlier token. I wanted to know how much that costs, and how many full layers a hybrid needs.

**What worked:** three 8-layer versions of my 30M GPT, trained the same way (200M tokens, Gated DeltaNet for the linear layers):

| Layers | Val loss | vs all full |
|---|---|---|
| 8 full | 3.431 | — |
| 6 linear + 2 full (layers 4 and 8, Qwen3.5's 3:1 pattern) | 3.469 | +0.038 |
| 8 linear | 3.642 | +0.210 |

Two full layers recovered 82% of the gap (0.173 of 0.210). A summary can't do exact lookups, like copying a name from 300 tokens back. A few full layers do those for the whole model.

The hybrid also learned slowly at first and kept catching up:

| Step | 100 | 300 | 500 | 763 (end) |
|---|---|---|---|---|
| Hybrid behind all full by | 0.625 | 0.143 | 0.052 | 0.038 |

```python
is_full = lambda i: (i + 1) % 4 == 0      # layers 4 and 8 of 8: full attention, the rest linear
```

**Why it matters:** this is why hybrids like Qwen3.5 keep 1 full layer in 4: most of the quality for a quarter of the growing memory. The gap was still closing at the end, so on longer training a hybrid may get very close.

Links: [mini-gpt experiments](https://github.com/Mohamedrasheq/mini-gpt/tree/main/experiments), [Gated DeltaNet](https://arxiv.org/abs/2412.06464)
