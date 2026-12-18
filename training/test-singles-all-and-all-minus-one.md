# Test features alone, all together, and all-minus-one

_Learned: 2026-12-17_

**The problem:** I had four attention features to try (QK-norm, output gate, GQA, partial RoPE). Testing each one alone is cheap, but features can help or hurt each other, and all 16 combinations cost too many runs.

**What worked:** 9 runs instead of 16. Each feature alone, all four together, then all four minus one feature at a time. "Minus one" shows what each feature adds when the others are already there. 200M tokens each; the noise level between two seeds was 0.006.

| Feature | Alone vs baseline | Removing it from all four |
|---|---|---|
| Output gate | −0.041 (helps) | +0.066 (much worse) |
| QK-norm | −0.038 (helps) | +0.059 (much worse) |
| Partial RoPE | **+0.023 (hurts)** | **+0.019 (worse)** |
| GQA | +0.043 (hurts) | −0.025 (better) |

- **Partial RoPE flipped:** it hurt alone but helped inside the full mix. A run with QK-norm + gate + full RoPE and no GQA matched the partial-RoPE version within noise (3.4312 vs 3.4351), so partial RoPE mostly helped when GQA was present.
- **GQA** hurt in both views, so it was dropped. At a 512-token context its memory saving doesn't matter.
- The best design came from the "minus GQA" run, which the singles alone would not have shown.

```python
runs = [[f] for f in features] + [features] + [[g for g in features if g != f] for f in features]
```

**Why it matters:** n + 1 + n runs catch most interactions without testing every combination. Read the "minus one" column to decide what to keep.

Links: [mini-gpt experiments](https://github.com/Mohamedrasheq/mini-gpt/tree/main/experiments)
