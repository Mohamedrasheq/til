# "Effective" parameters (per-layer embeddings) vs "active" parameters (MoE)

_Learned: 2026-12-11_

**The problem:** Gemma 4 E2B is named "2B" but has 5.1B weights, and Gemma 4 26B A4B is "26B" but runs like 4B. Both say "it runs smaller than its size", and I mixed the two up.

**What worked:** separate the weights that are **multiplied** for every token from the ones that are only **looked up**.

| | Effective (E2B, Per-Layer Embeddings) | Active (MoE, 26B A4B) |
|---|---|---|
| Total / working | 5.1B / 2.3B | 25.2B / 3.8B |
| What's skipped | nothing. All attention and FFN weights run | the experts the router didn't pick |
| The cheap part | 35 per-layer token tables (262K rows each): only this token's row is read | — |
| Who picks | the token ID (a fixed lookup) | a learned router (depends on context) |
| Fast memory needed | about the 2.3B; the tables can stay in slow storage | all 25.2B |

A lookup reads one row and does no multiplying. A per-layer row is a learned note about the word itself. It's the same for "bank" in every sentence, so it adds word knowledge but no reasoning. Context still comes from attention.

```python
ple_row = ple_tables[layer](token_ids)       # lookup: 1 row per token, no matmul
x = x + up(act(gate(x)) * ple_row)           # small gated mix-in (simplified, Gemma 3n style)
```

**Why it matters:** per-layer embeddings are a phone trick: more knowledge for little fast memory and little work. A dense model with the same total size still reasons better, because all of its weights work on the context.

Links: [Gemma 4 E2B model card](https://huggingface.co/google/gemma-4-E2B-it), [Gemma 3n overview](https://ai.google.dev/gemma/docs/gemma-3n)
