# Track the gap over training to tell a head start from a lasting gain

_Learned: 2026-12-18_

**The problem:** a change can look good at the end of a short run because it only makes the model learn faster early. With more training, the plain model catches up and the gain is gone.

**What worked:** I compared the validation loss at every checkpoint, not only at the end, and watched the gap.

Multi-token prediction (200M tokens):

| Step | 100 | 300 | 500 | 763 (end) |
|---|---|---|---|---|
| Ahead by | 0.014 | 0.027 | 0.019 | 0.008 |

It peaked early and kept shrinking toward zero: a head start. Dropped (it also made training 17% slower).

QK-norm + output gate, trained on the full 2B tokens:

| Step | 500 | 2,000 | 6,000 | 7,000 | 7,630 (end) |
|---|---|---|---|---|---|
| Ahead by | 0.106 | 0.070 | 0.060 | 0.059 | 0.058 |

It shrank early, then went flat: a lasting gain. Kept. It reached the old model's final loss after about 31% fewer tokens.

```python
for a, b in zip(base["evals"], new["evals"]):
    print(a["step"], round(a["fineweb"] - b["fineweb"], 3))
```

**Why it matters:** in a short run, a fading gain and a lasting gain look the same at the last checkpoint. The shape of the gap tells them apart, at no extra cost.

Links: [mini-gpt experiments](https://github.com/Mohamedrasheq/mini-gpt/tree/main/experiments), [mini-gpt-30m v2](https://huggingface.co/rasheq/mini-gpt-30m)
