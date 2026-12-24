# MoE beats dense at the same work per token, but not at the same GPU time

_Learned: 2026-12-23_

**The problem:** I swapped the feed-forward block of my 32M GPT for Mixture of Experts layers and wanted to know if it is really better. MoE holds more weights, so the comparison had to be fair.

**What worked:** keep the work per token fixed. Dense uses 1408 feed-forward units per token, and every MoE design also uses 1408 (for example 4 experts × 352). Same data, seed and 200M tokens.

| Design | Val loss | vs dense | Weights total / per token | Tokens/s (A100) |
|---|---|---|---|---|
| Dense | 3.431 | – | 32M / 32M | 533K |
| 8 experts, pick 2 | 3.321 | −0.110 | 84M / 32M | 301K |
| 16 experts, pick 4 | **3.309** | **−0.122** | 84M / 32M | 227K |
| 16, pick 3 + 1 shared | 3.318 | −0.113 | 88M / 32M | 235K |

Every MoE design won by about 20× the seed noise (0.006). But MoE ran about 2.4× slower. In the time the best MoE took for 200M tokens, dense could read about 460M tokens, and dense at that point was already at 3.234, better than MoE's 3.309.

```python
same_time_tokens = moe_tokens * dense_speed / moe_speed   # 200M * 533K / 227K ≈ 470M
```

Two more things from the curves: the 16 small experts started worst (+0.42 at step 50) and led by step 250, and the gap to dense peaked at −0.170 around step 300 before settling at −0.122.

**Why it matters:** "better" depends on what you hold equal. Per token, MoE wins. Per GPU-hour at this size, dense wins. In large models the experts are big, the overhead is small, and MoE wins on both.

Links: [mini-gpt experiments](https://github.com/Mohamedrasheq/mini-gpt/tree/main/experiments), [DeepSeekMoE](https://arxiv.org/abs/2401.06066)
