# Multi-token prediction: a one-layer drafter that the main model checks

_Learned: 2026-12-13_

**The problem:** generating text runs all 24 layers to get a single token.

**What worked:** Qwen3.5-0.8B ships one extra block (`mtp_num_hidden_layers: 1`) that guesses one token further ahead.

- It takes the main model's final notebook and the embedding of the token just predicted, joins them (two norms, then `fc`: 2,048 → 1,024), runs one full-attention layer and one FFN, and uses the shared output head.
- The weight names in the file: `mtp.pre_fc_norm_hidden`, `mtp.pre_fc_norm_embedding`, `mtp.fc`, `mtp.layers.0.*`, `mtp.norm`.

The draft is never trusted on its own:

1. The main model reads "The cat" and predicts "sat". The MTP block drafts "on".
2. Next pass, the main model runs "sat" and "on" together.
3. Its own answer at "sat" checks the draft. If it's also "on", the draft is kept, and the answer at "on" is already the following token.
4. If its answer is different, it keeps its own token and drops the draft.

So a right draft gives 2 tokens from one big pass, and a wrong one costs only the cheap 1-layer guess. In training the extra prediction is also an extra lesson per position.

The model card's vLLM command turns it on:

```bash
vllm serve Qwen/Qwen3.5-0.8B --speculative-config '{"method":"qwen3_next_mtp","num_speculative_tokens":2}'
```

**Why it matters:** faster generation with output identical to the main model alone. Plain `transformers` generation ignores the MTP weights, so it's only a serving-time speed-up there.

Links: [Multi-token prediction](https://arxiv.org/abs/2404.19737), [DeepSeek-V3 report](https://arxiv.org/abs/2412.19437), [Qwen3.5-0.8B model card](https://huggingface.co/Qwen/Qwen3.5-0.8B)
