# Linear attention keeps a fixed-size summary sheet instead of a KV cache

_Learned: 2026-12-09_

**The problem:** normal attention compares each new token with every earlier token. The work and the cache both grow with the length of the text.

**What worked:** I understood it once I saw it as a sheet that never grows. There's no softmax.

- **Write:** each token adds `K ⊗ V` (its K times its V, as a small table) onto the sheet.
- **Read:** each token's Q reads the sheet once.

Tiny example with 2-number vectors:

| Token | K | V |
|---|---|---|
| Ben | [1, 0] | [5, 1] |
| ran | [0, 1] | [2, 3] |
| home | [1, 1] | [0, 4] |

The sheet after all three is rows [5, 5] and [2, 7]. A later token with Q = [2, 1] reads 2 × [5, 5] + 1 × [2, 7] = **[12, 17]**.

That's the same answer as "score each token with Q·K (2, 1, 3), then add up score × V" with no softmax. The sheet just saves the work.

A plain sheet only piles things up, so real models add forgetting. With a decay of 0.5 before each write, the same Q reads **[3.5, 14]**: Ben's old part has faded and the recent tokens dominate.

```python
S = torch.zeros(d_k, d_v)
for q_t, k_t, v_t in zip(Q, K, V):
    S = decay * S + torch.outer(k_t, v_t)   # write: the sheet stays d_k x d_v forever
    out_t = q_t @ S                          # read: no softmax, no growing cache
```

**Why it matters:** cost per token stays flat however long the text gets. Exact recall from far back is weak, though, so models mix the two. Qwen3.5-0.8B has 18 linear layers (Gated DeltaNet) and 6 full-attention layers.

Links: [Transformers are RNNs](https://arxiv.org/abs/2006.16236), [Gated DeltaNet](https://arxiv.org/abs/2412.06464), [Qwen3.5-0.8B config](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json)
