# Mixture of experts: total weights vs active weights per token

_Learned: 2026-12-09_

**The problem:** I wanted a model to hold more knowledge without making each token slower.

**What worked:** replace the single feed-forward block with several smaller "experts" plus a small router. The router scores the experts for each token and only the top few run.

Router example (4 experts, top-2): the scores are 2.1, 0.3, 1.5 and −0.8. Experts 1 and 3 are kept, and softmax over 2.1 and 1.5 gives weights of 0.65 and 0.35. The other two experts don't run at all for this token.

Doing the sums for mini-gpt (width 512, 8 layers), with 8 experts of 704 detectors each and top-2:

| | Dense (now) | MoE: 8 experts, top-2 |
|---|---|---|
| Feed-forward weights per layer | 2.16M | 8.65M (+ a 4K router) |
| Total weights | 29.9M | 81.8M |
| Active per token | 29.9M | 29.9M |

Real models: Llama 4 Scout is 109B total and 17B active (16 experts, 1 picked plus a shared one). Gemma 4 26B A4B is 25.2B total and 3.8B active (8 of 128 experts plus 1 shared).

```python
w, idx = router(x).topk(2)            # x: one token's vector
w = w.softmax(-1)                     # 2.1, 1.5 -> 0.65, 0.35
out = sum(wi * experts[i](x) for wi, i in zip(w, idx.tolist()))
```

**Why it matters:** you pay in memory, not speed. Every expert has to be loaded, because the next token may pick any of them. Training also needs a balance rule, or the router keeps picking the same few favourites. Copying a trained dense FFN into every expert ("upcycling") is a cheap way to start.

Links: [Switch Transformer](https://arxiv.org/abs/2101.03961), [Mixtral](https://arxiv.org/abs/2401.04088), [DeepSeekMoE](https://arxiv.org/abs/2401.06066)
