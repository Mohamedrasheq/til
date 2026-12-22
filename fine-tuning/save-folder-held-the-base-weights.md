# My fine-tune scored exactly like the base model: the save folder also held the base weights

_Learned: 2026-12-20_

**The problem:** three fine-tuned routers (10K, 20K and all training examples) got the same benchmark scores as the untrained Qwen3.5-0.8B. On one test only 1 of 1,910 answers differed from the base model. Training loss had gone down, so the training itself had worked.

**What worked:** I opened the saved weights on the CPU. Our own file was trained (84.6% of the weights outside the embedding table differed from the base), but the folder held a second file. My save step copied "missing" files from the base model's cache folder, and that included the base weights file `model.safetensors-00001-of-00001.safetensors`. vLLM loads every `.safetensors` file in the folder. Both files had the same tensor names, so the base weights replaced ours when the model loaded.

The fix: copy only the small config files, and fail loudly if the folder ends up with more than one weights file.

```python
for f in base_dir.iterdir():
    if (f.is_file() and f.suffix in (".json", ".jinja", ".txt")
            and not (out / f.name).exists() and not f.name.endswith(".index.json")):
        shutil.copy(f, out / f.name)

weights = list(out.glob("*.safetensors"))
assert len(weights) == 1, f"expected one weights file, found {[w.name for w in weights]}"
```

**Why it matters:** when a fine-tune scores the same as its base model, check the files before you blame the data or the learning rate. The data-size results from that run were lost, and a quick look at the folder would have caught it.
