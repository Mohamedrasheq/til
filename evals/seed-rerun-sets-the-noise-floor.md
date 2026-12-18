# Run the baseline twice to learn which differences are real

_Learned: 2026-12-17_

**The problem:** I was testing Qwen3.5 features on my 30M GPT with short 200M-token runs. A change that lowers the loss by 0.01 could be a real gain or just a lucky start.

**What worked:** before testing anything, I trained the baseline twice with everything the same except the random seed (1337 and 1). The seed changes the starting weights and the order of the data.

| Run | Seed | Val loss (FineWeb-Edu) |
|---|---|---|
| Baseline | 1337 | 3.5114 |
| Baseline | 1 | 3.5171 |
| **Gap from luck alone** | | **0.0058** |

From then on, a change only counted if it moved the loss by more than 0.0058:

| Change | vs baseline | Verdict |
|---|---|---|
| QK-norm | −0.038 | 6.5× the gap: real |
| Multi-token prediction | −0.008 | 1.4× the gap: too close to call |
| Full vs partial RoPE (best mix) | −0.004 | inside the gap: no difference |

```python
gap = abs(loss_seed_1337 - loss_seed_1)
verdict = "better" if delta < -gap else "worse" if delta > gap else "about the same"
```

**Why it matters:** one extra run costs one run, and it stops you from keeping features that only won by luck. One pair of seeds is a rough noise level, not a precise one. For decisions that are close, rerun the change itself with a second seed.

Links: [mini-gpt experiments](https://github.com/Mohamedrasheq/mini-gpt/tree/main/experiments)
