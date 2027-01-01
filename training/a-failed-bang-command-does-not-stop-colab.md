# A failed `!` command does not stop a Colab notebook

_Learned: 2027-01-01_

**The problem:** after training, a notebook cell converted the model to GGUF with `!python convert_hf_to_gguf.py ...`. The converter crashed with a traceback, but the cell still counted as finished and Run all moved on. The scoring and packing cells ran, the runtime shut down at the end, and I only found out the GGUF was missing when I went to download it.

**What worked:** in Colab (and Jupyter), a `!` line runs in a shell, and its exit code is ignored. For any step whose output matters, I now use `subprocess.run(..., check=True)`, which raises and stops Run all, and then assert that the file really exists and has a sane size.

```python
import os, subprocess

subprocess.run(["python", "llama.cpp/convert_hf_to_gguf.py", "out/best",
                "--outtype", "q8_0", "--outfile", GGUF], check=True)
assert os.path.getsize(GGUF) > 200e6, "GGUF missing or too small"
```

**Why it matters:** with Run all plus an automatic shutdown at the end, a silent failure in the middle costs a whole rerun. A loud failure costs one cell.
