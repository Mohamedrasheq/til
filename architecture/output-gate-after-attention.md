# An output gate after attention lets a head say "nothing found"

_Learned: 2026-12-13_

**The problem:** softmax always adds up to 100%, so every head hands on a mix of earlier tokens' V, even when none of them was useful. Models without a gate learn a workaround: they park most of the weight on the first token (the "attention sink").

**What worked:** Qwen3.5's full-attention layers multiply each head's mix by `sigmoid(gate)`, where the gate is one more table times the current token's notebook. Every number of the mix gets its own knob between 0 and 1.

The order inside the layer: Q·K → softmax → mix of V → **× sigmoid(gate)** → join heads → O table.

Same mix, two different tokens:

| Gate before sigmoid | After sigmoid | Mix [0.18, 1.64] becomes |
|---|---|---|
| [3, 3] | [0.95, 0.95] | [0.17, 1.56] (passes) |
| [−4, −4] | [0.02, 0.02] | [0.004, 0.03] (almost muted) |

In the model file the gate rows sit inside `q_proj`: it's 4,096 × 1,024, which is Q (2,048) and the gate (2,048) stacked. The config flag is `attn_output_gate: true`. That's about 2.1M extra weights per full layer.

```python
q, gate = q_proj(x).view(B, T, n_head, 2 * hd).chunk(2, dim=-1)   # each head: 256 q + 256 gate
y = attention(q, k, v)                     # scores -> softmax -> mix of V (transposes left out)
y = y * torch.sigmoid(gate)                # the gate works on the mix, never on q
out = o_proj(y.reshape(B, T, -1))
```

**Why it matters:** softmax picks *where* to look, the gate picks *how much* of what was found gets through. In mini-gpt it would be one extra table and one line between `scaled_dot_product_attention` and `self.proj`.

Links: [Gated Attention for LLMs](https://arxiv.org/abs/2505.06708), [Attention sinks](https://arxiv.org/abs/2309.17453), [Qwen3.5-0.8B config](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json)
