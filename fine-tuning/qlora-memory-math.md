# QLoRA memory maths, and why you merge into a 16-bit base

_Learned: 2026-12-11_

**The problem:** with LoRA, every weight still has to be on the GPU, so I couldn't see where the memory saving comes from.

**What worked:** count how many numbers each weight needs.

- A trained weight with AdamW needs about 4 numbers: the weight, its gradient and two running averages.
- A frozen weight needs only itself. Gradients pass through it, but nothing is stored for it.
- QLoRA also stores the frozen base in 4-bit (NF4, which puts more of its 16 levels near zero, where most weights sit).

Rough totals for an 8B model, before activations:

| Method | Frozen base | Training extras | Total |
|---|---|---|---|
| Full fine-tune | — | all 8B weights × 4 numbers | ~130 GB |
| LoRA | 16 GB (bf16) | only the adapter | ~17 GB |
| QLoRA | ~4.5 GB (NF4 + scales) | only the adapter | ~6 GB |

The base is unpacked to bf16 only for the moment each layer uses it. The adapter tables stay in 16-bit, so their small updates aren't lost to rounding.

```python
BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                   bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
```

**Merging:** load the base in 16-bit, add `B @ A`, and save. Quantize again afterwards if you need to. If you merge straight into the 4-bit base, the change gets lost. With a group scale of 0.057, the gap between 4-bit levels is 0.057, so an update of +0.002 just rounds away.

**Why it matters:** QLoRA is what makes 7–8B fine-tunes fit on a single 16 GB GPU, at about LoRA's quality. It's slower, because the base is unpacked at every step.

Links: [QLoRA paper](https://arxiv.org/abs/2305.14314), [bitsandbytes docs](https://huggingface.co/docs/bitsandbytes/main/en/index)
