# Loss-free expert balancing: bias on the scores, and a step sized to the run

_Learned: 2026-12-23_

**The problem:** I wanted to balance MoE experts without an extra loss, the way DeepSeek-V3 does: one bias number per expert, nudged after each step (busy expert down, quiet expert up). My first two tries failed in CPU tests.

**What worked:** two fixes.

1. **Add the bias to the router scores (logits), not to the probabilities, and use it only to choose.** On the probabilities, every token picked the same experts. The mixing weights still come from the plain softmax.
2. **Size the step to the run.** DeepSeek's 0.001 suits hundreds of thousands of steps. With my 763 steps it left 21 of 128 experts dead and one layer stuck on 3 experts. 0.01 was better, 0.03 best.

```python
probs = scores.softmax(-1)
idx = (scores + bias).topk(k).indices       # bias only decides who is picked
w = probs.gather(-1, idx); w = w / w.sum(-1, keepdim=True)
# after each optimizer step:
bias += rate * (load.mean() - load).sign()  # busy -> down, quiet -> up
```

On the GPU run (16 experts, pick 3 + 1 shared) the busiest expert ended at 1.03× its even share, vs 1.86× with an aux loss. Val loss was the same (3.320 vs 3.318), so near-perfect balance didn't buy quality here. The aux loss already kept every expert alive.

**Why it matters:** settings from a paper come with that paper's run length. A fixed step per update has to match how many updates you get.

Links: [DeepSeek-V3](https://arxiv.org/abs/2412.19437), [Auxiliary-loss-free balancing](https://arxiv.org/abs/2408.15664), [mini-gpt experiments](https://github.com/Mohamedrasheq/mini-gpt/tree/main/experiments)
