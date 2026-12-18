# How big a benchmark change has to be before it means anything

_Learned: 2026-12-18_

**The problem:** my v2 model scored higher than v1 on 7 of 8 benchmarks. Some moves were 0.2 points, on test sets of about 1,000 to 67,000 questions. I didn't know which ones were real.

**What worked:** an accuracy measured on N questions wobbles by about √(p(1 − p) / N). A difference between two models wobbles about 1.4× that. I treated anything below that as noise.

| Test | Questions | v1 → v2 | Noise (about) | Real? |
|---|---|---|---|---|
| LAMBADA | 5,153 | 22.1 → 24.0 | ±0.8 | yes, more than 2× the noise |
| BLiMP | 67,000 | 76.05 → 76.24 | ±0.2 | no |
| HellaSwag | 10,042 | 27.9 → 27.6 | ±0.6 | no |
| PIQA | 1,838 | 58.2 → 58.5 | ±1.6 | no |
| WinoGrande | 1,267 | 50.7 → 51.5 | ±2.0 | no |

```python
import math
noise = 100 * math.sqrt(2 * p * (1 - p) / n)     # points, for a difference between two models
```

This is a rough rule. Both models answer the same questions, so a paired test can be tighter, but it needs every per-question answer.

**Why it matters:** small test sets can't show small gains. Report which changes are bigger than the noise, not "better on 7 of 8".

Links: [mini-gpt evaluate.py](https://github.com/Mohamedrasheq/mini-gpt/blob/main/evaluate.py)
