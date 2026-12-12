# Merging fine-tuned models: average, task vectors and TIES

_Learned: 2026-12-11_

**The problem:** I had two fine-tunes of the same base, one for maths and one for code, and wanted one model with both skills without training again.

**What worked:** merging doesn't add layers. It combines matching weights into one model of the same size. The models must share the same architecture and, normally, the same base model.

One weight as an example: the base is 0.50, the maths fine-tune is 0.70 (change +0.20) and the code fine-tune is 0.40 (change −0.10).

| Method | How | Result |
|---|---|---|
| Average | (0.70 + 0.40) ÷ 2 | 0.55 |
| Task arithmetic | base + both changes = 0.50 + 0.20 − 0.10 | 0.60 |
| TIES | the changes disagree in sign, so keep the stronger side and drop the other | 0.70 |
| DARE | randomly drop most small changes and rescale the rest (usually used with TIES) | varies |

A plain average lets opposite changes cancel each other out. TIES and DARE reduce that clash, so more of each skill survives.

```python
t_math, t_code = math_w - base_w, code_w - base_w   # task vectors: +0.20, -0.10
merged = base_w + t_math + t_code                    # task arithmetic: 0.60
```

**Why it matters:** merging needs no GPU training and takes minutes on a CPU (mergekit). Results vary, so always re-run your test set on the merged model. For a LoRA adapter, "merging" just means adding `B @ A` into its table.

Links: [Task arithmetic](https://arxiv.org/abs/2212.04089), [TIES-Merging](https://arxiv.org/abs/2306.01708), [DARE](https://arxiv.org/abs/2311.03099), [mergekit](https://github.com/arcee-ai/mergekit)
