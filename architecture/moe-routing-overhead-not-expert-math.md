# A slow MoE layer was slow from routing, not from the expert math

_Learned: 2026-12-24_

**The problem:** my MoE GPT trained at half the speed of the dense one. I assumed running the experts one by one in a Python loop was the cause, and tried faster ways to compute them.

**What worked:** measuring three versions on the same L4. All three give the same loss and gradients.

| Experts computed as | Tokens/s | vs dense |
|---|---|---|
| dense (no experts) | 123–125K | 100% |
| loop: one expert after another | 58K | 47% |
| padded: one batched matmul, every expert padded to the busiest | 38K | 31% |
| grouped: one grouped matmul call | 61K | 49% |

Grouped matmul helped only a little (58K → 61K). The real cost is the work around the experts, which dense never does:

```python
idx = scores.topk(k).indices              # pick experts per token
order = idx.flatten().argsort()            # sort tokens by expert
counts = idx.flatten().bincount(minlength=E)
ys = run_experts(x[order // k], counts)    # the useful work
y = ys[order.argsort()]                    # put tokens back, then mix
```

That cost is about the same whatever the expert size. My experts have 352 units, so routing costs about as much as the experts themselves. Padding was slowest, most likely because uneven load (the busiest expert got 1.8× its share) means many padded rows.

**Why it matters:** before optimising a kernel, check how much of the time it actually takes. MoE speed gains need experts large enough that routing becomes a small share.

Links: [mini-gpt experiments](https://github.com/Mohamedrasheq/mini-gpt/tree/main/experiments), [MegaBlocks](https://arxiv.org/abs/2211.15841)
