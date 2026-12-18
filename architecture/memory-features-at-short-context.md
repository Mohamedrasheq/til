# Memory-saving attention features cost quality when the text is short

_Learned: 2026-12-18_

**The problem:** Qwen3.5 uses GQA, hybrid linear-attention layers and partial RoPE. I added each one to my 30M GPT (512-token context) to see what it buys.

**What worked:** all three made the model worse at 512 tokens, because what they save only matters with long texts.

| Feature | Loss vs plain full attention (200M tokens) | What it saves |
|---|---|---|
| GQA (2 K/V sets for 8 heads) | +0.043 | KV cache 4× smaller |
| Hybrid: 6 linear + 2 full layers | +0.038, and 38% slower to train | memory stops growing in 6 of 8 layers |
| All 8 layers linear | +0.210 | memory fixed at any length |

What the saving is worth, for this model while it writes text:

| Text length | All full | Hybrid | All linear |
|---|---|---|---|
| 512 tokens | 8 MB | 2.8 MB | 1.1 MB |
| 32K tokens | 512 MB | 129 MB | 1.1 MB |
| 262K tokens | 4 GB | 1 GB | 1.1 MB |

At 512 tokens the saving is 5 MB. At 262K tokens (Qwen3.5's context) it's 3 GB.

```python
kv_bytes = full_layers * 2 * width * 2 * tokens    # K and V, bf16, grows with the text
sheet_bytes = linear_layers * heads * head_dim**2 * 4   # fixed size
```

Linear layers were also slower here. Full attention's cost grows with the text, so at 512 tokens it's still cheap.

**Why it matters:** a feature from a big model solves that model's problem. Check whether you have the same problem before copying it. For a short-context model, plain full attention was both better and faster.

Links: [mini-gpt experiments](https://github.com/Mohamedrasheq/mini-gpt/tree/main/experiments), [Gated DeltaNet](https://arxiv.org/abs/2412.06464)
