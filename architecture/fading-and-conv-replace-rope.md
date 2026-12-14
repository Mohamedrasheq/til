# Linear layers get word order from fading and a short conv, without RoPE

_Learned: 2026-12-14_

**The problem:** Qwen3.5-0.8B only uses RoPE in its 6 full-attention layers. I wanted to know how the other 18 (linear) layers know which word came first.

**What worked:** two parts of the Gated DeltaNet layer already carry order.

**Fading (far order).** Before each write, the whole sheet is multiplied by g, a number between 0 and 1 that the layer picks per token and per head. Old writes get shrunk again on every step, so their age shows as weakness. With g = 0.9 every step:

| Written how many tokens ago | Strength left |
|---|---|
| 1 | 90% |
| 10 | 35% |
| 50 | 0.5% |

**Conv (near order).** Before the q, k, v numbers are split into heads, each of the 6,144 numbers is blended with the same number from the 3 tokens before it (4 learned weights per number). For "on" in "The cat sat on", one number becomes 0.05×0.10 + 0.10×0.40 + 0.25×(−0.20) + 0.60×0.27 ≈ 0.16.

Order inside the layer: tables → **conv** → split into 16 heads → **fade** → write → read.

```python
conv = nn.Conv1d(6144, 6144, kernel_size=4, groups=6144, padding=3)   # one 4-weight filter per number
qkv = F.silu(conv(in_proj_qkv(x).transpose(1, 2))[..., :T]).transpose(1, 2)   # cut the right side: causal
```

**Why it matters:** the full layers read their stored K rows as an unordered set, so they need RoPE. The linear layers write tokens in order, fade old ones and see their neighbours through the conv, so RoPE would add little.

Links: [Gated DeltaNet](https://arxiv.org/abs/2412.06464), [Qwen3.5-0.8B config](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json) (`linear_conv_kernel_dim: 4`)
