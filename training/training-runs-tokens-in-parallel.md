# Training runs all tokens of a text at once, but the layers one after another

_Learned: 2026-12-14_

**The problem:** I pictured training like generation: one token goes in, passes all the layers, then the next token.

**What worked:** in training the whole text is already known, so nothing has to wait.

- Layer 1 runs on **all** 4,000 tokens together, then layer 2 on all 4,000, and so on up to layer 24.
- Inside a layer, the same 8 heads run on every token at once: 4,000 tokens × 8 heads = 32,000 questions in one go, from only 8 heads' worth of weights.
- The causal mask still stops token 10 from seeing tokens 11 and after.
- Every position predicts its own next token, so one pass gives 4,000 predictions. Their errors are averaged into one loss, then one backprop and one weight update.

Generation is the one that goes token by token, because the next token doesn't exist until the model writes it. That's why only generation needs a KV cache.

```python
x, y = tokens[:-1], tokens[1:]                                  # 4,001 tokens -> 4,000 inputs and targets
logits = model(x)                                               # one forward pass, all positions together
loss = F.cross_entropy(logits.view(-1, vocab), y.view(-1))      # average of 4,000 errors
loss.backward(); opt.step()                                     # one backprop, one nudge
```

**Why it matters:** this is why GPU training is fast: thousands of lessons per pass. My mini-gpt worked the same way with 512-token pieces.

Links: [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
