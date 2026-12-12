# RoPE's pair speeds work like the digits of a number

_Learned: 2026-12-10_

**The problem:** I knew RoPE turns Q and K by "position × speed", but I couldn't see why each pair needs a different speed.

**What worked:** think of digits. The ones digit changes every step but repeats every 10. The hundreds digit is slow, but it separates big numbers. No single digit is enough, but together they give every number a unique code. RoPE does the same with angles.

- Speeds come from a fixed rule, never learned: `speed_i = base^(-i / (head_dim/2))`.
- With base 10,000 and head size 64 (32 pairs), pair 1 = 57.3° per position, pair 2 = 43.0°, pair 3 = 32.2°, pair 9 = 5.73° and pair 32 = 0.0076°.
- Each pair is 0.75× the one before (10,000^(−1/32)). Every 8 pairs is 10× slower.

| Distance | Fast pair (57.3°) | Slow pair (0.573°) |
|---|---|---|
| 1 | 57° | 0.6° |
| 2 | 115° | 1.1° (hard to tell from 1) |
| 44 | 2,521° = **1°** after full turns (looks like 0) | 25° |

Each pair alone is confusing, but the row of all 32 angles is unique for every distance. Distance is never stored anywhere. It only shows up in the match score, as the gap between Q's turn and K's turn.

```python
speeds = base ** (-torch.arange(0, head_dim, 2) / head_dim)   # radians per position, one per pair
angles = pos[:, None] * speeds[None, :]                        # turn = position x speed
```

**Why it matters:** the base only sets how slow the slowest pair is, which is how far apart the model can tell positions. Going past the trained length gives the slow pairs angles they never saw. Long-context tricks fix that by slowing the speeds down and then training a little more.

Links: [RoFormer (RoPE)](https://arxiv.org/abs/2104.09864), [Llama 3 paper (base 500,000)](https://arxiv.org/abs/2407.21783)
