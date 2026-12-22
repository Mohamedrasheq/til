# The fine-tuned model answered, then kept writing "user ..."

_Learned: 2026-12-21_

**The problem:** with plain `model.generate()`, my router wrote the right answer `{"route": "track_order"}` and then carried on with "user" and another answer, so `json.loads` failed with "Extra data". In vLLM benchmarks it had looked fine.

**What worked:** the saved `generation_config.json` listed only `<|endoftext|>` (248044) as the end token. Chat turns end with `<|im_end|>` (248046), so `generate()` never stopped. vLLM hadn't shown the problem because the forced-choice answer ends where the grammar ends. I added both end tokens, and removed `_from_model_config: true`, which can make transformers ignore the file and rebuild the settings from `config.json`.

```python
import json
p = f"{model_dir}/generation_config.json"
cfg = json.load(open(p))
cfg.update({"eos_token_id": [248046, 248044], "pad_token_id": 248044, "do_sample": False})
for k in ["temperature", "top_p", "top_k", "_from_model_config"]:
    cfg.pop(k, None)
json.dump(cfg, open(p, "w"), indent=2)
```

I caught it because the upload notebook first runs the model card's own example and checks that the output is exactly `{"route": "track_order"}`.

**Why it matters:** the stop token comes from a settings file, not from the weights. Before publishing, test the code from the model card with the library people will actually use.
