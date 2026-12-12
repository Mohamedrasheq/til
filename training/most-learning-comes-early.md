# Most of the learning happens in the first slice of the data

_Learned: 2026-12-11_

**The problem:** I wanted to know whether training my 30M GPT on more tokens was worth the extra cost.

**What worked:** I read the validation loss at each saved step from the run's history file. mini-gpt was trained on 2B tokens: 1.8B FineWeb-Edu and 0.2B TinyStories, at 262,144 tokens per step, for 7,630 steps.

| Step | Tokens seen | FineWeb-Edu loss | Drop |
|---|---|---|---|
| 0 | 0 | 9.11 | — |
| 1,000 | 0.26B | 3.47 | −5.64 |
| 2,000 | 0.52B | 3.27 | −0.19 |
| 4,000 | 1.05B | 3.12 | −0.15 |
| 7,630 | 2.0B | 3.00 | −0.12 |

- The starting loss of 9.11 is about ln(8,192) = 9.01. That's pure guessing across the 8,192-token vocabulary.
- The first 13% of the tokens did about 95% of the improvement. After that, each doubling helped less.
- The middle rows were taken while the learning rate was still high. A separate run that stopped at 1B, with its own decay, would land a little lower than 3.12.

```python
for e in json.load(open("results/model7/history.json"))["evals"]:
    print(e["step"], round(e["step"] * 262_144 / 1e9, 2), round(e["fineweb"], 2))
```

**Why it matters:** a small model nears its ceiling quickly, so the extra tokens buy small gains. Still worth it if the model will be used a lot: at 67 tokens per weight, mini-gpt is already past the ~20 that Chinchilla suggests.

Links: [mini-gpt](https://github.com/Mohamedrasheq/mini-gpt), [Chinchilla](https://arxiv.org/abs/2203.15556)
