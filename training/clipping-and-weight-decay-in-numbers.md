# Gradient clipping and weight decay, seen in a real training log

_Learned: 2026-12-11_

**The problem:** "clip 1.0" and "weight decay 0.1" were defaults I'd copied without knowing what they did during my run.

**What worked:** I checked them against mini-gpt's log and settings: clip 1.0, weight decay 0.1 on the 2-D tables only, warmup 300, and a learning rate peaking at 1.5e-3 with cosine decay to 1.5e-4 over 7,630 steps.

**Clipping:** the total size of all the gradients ("grad norm") is capped at 1.0. If it's larger, every gradient is scaled down by the same factor. The direction is kept and only the size shrinks.

| Step | Grad norm | Clipped? |
|---|---|---|
| 10 | 1.78 | yes, scaled by 0.56 |
| 40 | 0.69 | no |
| 7,630 | 0.18 | no |

It mostly acts early on and during spikes.

**Weight decay:** each step also shrinks every table weight by `lr × 0.1` of itself. The learning rates add up to about 6.27 over the run, so a weight that no gradient supports ends at about e^(−0.627) ≈ 0.53 of its start (0.40 → ~0.21). Useful weights stay large because the gradient keeps pushing them back.

Norm gains (1-D) are left out. They should stay near 1, and pulling them toward 0 would shrink every vector.

```python
decay = [p for p in model.parameters() if p.dim() >= 2]      # tables
no_decay = [p for p in model.parameters() if p.dim() < 2]    # norm gains
opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                         {"params": no_decay, "weight_decay": 0.0}], lr=1.5e-3, betas=(0.9, 0.95))
norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # returns the size before clipping
```

**Why it matters:** logging the grad norm shows when clipping is actually working. Weight decay quietly prunes unused weights over the run, which keeps training stable and reduces memorising.

Links: [AdamW (decoupled weight decay)](https://arxiv.org/abs/1711.05101), [mini-gpt](https://github.com/Mohamedrasheq/mini-gpt)
