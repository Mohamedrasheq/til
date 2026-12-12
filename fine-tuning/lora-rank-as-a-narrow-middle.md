# LoRA rank is the width of a narrow middle between two small tables

_Learned: 2026-12-11_

**The problem:** "rank 8" sounded like a layer or a quality setting. I wanted to see exactly what gets trained.

**What worked:** next to each frozen table, LoRA adds two thin tables in a row. The same input goes to both paths, and the outputs are added.

- **A** has `r` rows of 512 numbers. It squeezes the 512 input numbers down to `r` numbers.
- **B** has 1,536 rows of `r` numbers. It expands those `r` numbers back to 1,536.
- Row length always equals the input size, and the number of rows equals the output size.
- B starts at zero, so training begins with "no change".

For a mini-gpt QKV table (1,536 × 512 = 786,432 weights):

| Rank | A | B | Trained | Share of the table |
|---|---|---|---|---|
| 1 | 1 × 512 | 1,536 × 1 | 2,048 | 0.3% |
| 8 | 8 × 512 | 1,536 × 8 | 16,384 | 2.1% |
| 64 | 64 × 512 | 1,536 × 64 | 131,072 | 16.7% |

With rank 8 on all five tables in all 8 layers, that's 0.57M trained weights, about 2% of the model.

```python
A = nn.Linear(512, r, bias=False)             # r rows of 512: squeeze
B = nn.Linear(r, 1536, bias=False)            # 1,536 rows of r: expand
nn.init.zeros_(B.weight)                      # starts as "no change"
qkv = W_frozen(x) + (alpha / r) * B(A(x))     # same input, outputs added
```

**Why it matters:** rank is how much room the adjustment has. Small ranks are enough for style and format. Bigger ranks can learn bigger changes. The adapter holds only the change for your domain, so it's small, swappable and removable.

Links: [LoRA paper](https://arxiv.org/abs/2106.09685), [PEFT LoRA docs](https://huggingface.co/docs/peft/main/en/conceptual_guides/lora)
