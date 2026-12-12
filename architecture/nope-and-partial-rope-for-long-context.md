# NoPE layers and partial RoPE for very long context

_Learned: 2026-12-11_

**The problem:** at huge distances, RoPE's turned pairs give angles the model never saw in training. That adds noise exactly where long-context recall needs to be sharp.

**What worked:** reading the real `config.json` files of three 2025–2026 model families showed the same idea. Local layers keep precise RoPE. Global layers drop most or all of it, so they can find far tokens by meaning.

| Model | Local layers | Global layers | Config fields |
|---|---|---|---|
| Llama 4 Scout | 3 of every 4: RoPE, attention only inside 8,192-token chunks | 1 of every 4: **NoPE** (no rotation), sees everything | `no_rope_layers`, `attention_chunk_size`, `attn_temperature_tuning` |
| Gemma 4 | sliding window, full RoPE (base 10,000) | **partial RoPE**: only 25% of dims rotated (base 1,000,000) | `partial_rotary_factor: 0.25`, `rope_type: proportional` |
| Muse Glimmer | 3 sliding (2,048) with RoPE (base 500,000) | full attention, **NoPE** (base 0) | `layer_rope_theta` |

How a NoPE layer still knows the order:
- It reads notebooks that the RoPE layers before it have already filled with order information.
- It can only look backwards, which gives a rough sense of position.

```python
rot = int(head_dim * 0.25)                                          # e.g. 25% of dims get RoPE
q = torch.cat([apply_rope(q[..., :rot], pos), q[..., rot:]], -1)   # the rest are never turned
# a NoPE layer simply skips apply_rope for q and k
```

The snippet is a simplified sketch. The exact "proportional" formula is in Gemma's technical report.

**Why it matters:** splitting the work like this ("local layers handle order, global layers handle meaning") is how recent models reach 128K–10M tokens of context.

Links: [NoPE and length generalisation](https://arxiv.org/abs/2305.19466), [Gemma 4 E2B config](https://huggingface.co/google/gemma-4-E2B-it/blob/main/config.json), [Muse Glimmer config](https://huggingface.co/meta-models/Muse-Glimmer-30B/blob/main/config.json)
