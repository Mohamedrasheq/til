# Converting a fine-tuned Gemma 3 to GGUF failed until I copied back tokenizer.model

_Learned: 2027-01-01_

**The problem:** I fine-tuned FunctionGemma 270M (a Gemma 3 model) and saved it with `save_pretrained`. llama.cpp's `convert_hf_to_gguf.py` then stopped with `assert max(tokenizer.vocab.values()) < vocab_size`. An official GGUF of the base model exists, so the model itself was not the problem.

**What worked:** the saved folder had `tokenizer.json` but no `tokenizer.model`. For Gemma 3, the converter reads `tokenizer.model` (SentencePiece) when it is there, and otherwise falls back to a BPE path that loads the full vocab, including two extra image tokens with ids 262144 and 262145. The model's `vocab_size` is 262144, so the check fails. Copying the base model's `tokenizer.model` into the folder sent the converter down the SentencePiece path, and the 292 MB Q8_0 file came out right.

```python
import shutil
from huggingface_hub import hf_hub_download

shutil.copy(hf_hub_download("google/functiongemma-270m-it", "tokenizer.model"), "out/best/tokenizer.model")
```

```bash
python llama.cpp/convert_hf_to_gguf.py out/best --outtype q8_0 --outfile model-q8_0.gguf
```

**Why it matters:** the tokenizer never changed during fine-tuning, but the saved folder is missing one file the converter depends on. Check the fine-tuned folder against the base model's file list before converting.

Links: [llama.cpp conversion/gemma.py](https://github.com/ggml-org/llama.cpp/blob/b13793/conversion/gemma.py), [the published model](https://huggingface.co/rasheq/functiongemma-270m-phone-assistant-ios)
