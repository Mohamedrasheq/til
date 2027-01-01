# Running the output layer only on the answer tokens

_Learned: 2026-12-30_

**The problem:** fine-tuning FunctionGemma 270M for tool calling, every example is about 1,850 tokens: the date, 27 tool definitions and the user's sentence, followed by a short answer. The vocab has 262,144 entries, so the usual forward pass makes a logits tensor of 1,850 × 262,144 values per example. In fp32 that is about 1.9 GB per example, just for logits, even though the loss only looks at the few dozen answer tokens.

**What worked:** run the model body on the full sequence, then pick out the hidden states at the answer positions and send only those through `lm_head`. The loss is the same, because the prompt positions were masked to -100 anyway. Gemma also applies a soft cap to its final logits, so that has to be done by hand once you skip the model's own head.

```python
hidden = model.model(input_ids=ids, attention_mask=mask).last_hidden_state
targets = labels[:, 1:]
keep = targets != -100                       # answer positions only
logits = model.lm_head(hidden[:, :-1][keep]).float()
cap = getattr(model.config, "final_logit_softcapping", None)
if cap:
    logits = torch.tanh(logits / cap) * cap  # Gemma's soft cap
loss = torch.nn.functional.cross_entropy(logits, targets[keep])
```

**Why it matters:** with long prompts and a big vocab, the logits are the largest tensor in the step. Skipping them for masked positions frees memory for a bigger micro-batch with no change to what the model learns.
