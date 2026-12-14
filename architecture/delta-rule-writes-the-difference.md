# The delta rule: write only the difference into the sheet

_Learned: 2026-12-14_

**The problem:** plain linear attention adds `k ⊗ v` to its sheet on every write. When a new token uses a label the sheet already holds, the two values pile up instead of the new one taking over.

**What worked:** first read what the sheet holds for this `k`, then write only the difference, scaled by a write strength β between 0 and 1. That's the "Delta" in Gated DeltaNet, which 18 of Qwen3.5-0.8B's 24 layers use.

Tiny example. The sheet already holds [5, 1] under the label k = [1, 0]. A new token arrives with the same k and v = [4, 4].

| Rule | Write | Sheet now holds |
|---|---|---|
| Plain add | [4, 4] | [9, 5] (a pile of both) |
| Delta, β = 1 | [4, 4] − [5, 1] = [−1, 3] | [4, 4] (replaced) |
| Delta, β = 0.5 | 0.5 × [−1, 3] | [4.5, 2.5] (halfway) |

```python
S = torch.zeros(d_k, d_v)
for q_t, k_t, v_t, b_t, g_t in zip(Q, K, V, beta, g):
    S = g_t * S                                   # fade the old memory first
    old = k_t @ S                                 # what the sheet holds for this label
    S = S + b_t * torch.outer(k_t, v_t - old)     # write only the difference
    out_t = q_t @ S                               # read
```

The clean replace only works because `k` is scaled to length 1 before writing.

**Why it matters:** a fixed-size sheet fills up fast. Replacing instead of piling keeps it usable over long texts, and β lets the model decide per token how hard to overwrite.

Links: [DeltaNet](https://arxiv.org/abs/2406.06484), [Gated DeltaNet](https://arxiv.org/abs/2412.06464)
