# Linear attention sheets belong to one text, not to the model

_Learned: 2026-12-14_

**The problem:** I first pictured the sheets as something the model builds up over all its training data, like weights.

**What worked:** a sheet is scratch paper for a single text. It starts at zero, every token of that text nudges it, and it's thrown away when the text ends. That's true in training and in use. Training changes the **weights** (the tables, the conv and the rules for g and β) through backprop. The sheets never change a weight.

| | Sheets | Weights |
|---|---|---|
| Holds | a summary of the current text | what the model learned |
| Lifetime | one text or one chat | kept after training |
| Changed by | each token's write | backprop, once per training step |

Qwen3.5-0.8B has 18 linear layers × 16 heads = **288 sheets** of 128 × 128 numbers each. In float32 that's 18.9 MB, the same at 10 tokens or 262,144. A training batch of 8 texts runs 8 separate sets of 288 sheets.

```python
S = torch.zeros(B, n_layers_linear, n_heads, d_k, d_v)   # fresh for every text, never saved
```

**Why it matters:** it's the same role the KV cache plays in a full layer, with a fixed size. What you download from Hugging Face is only weights; every chat builds its own sheets from zero.

Links: [Gated DeltaNet](https://arxiv.org/abs/2412.06464)
