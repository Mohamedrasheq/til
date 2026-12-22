# Checking my ONNX conversion by rebuilding the public base files first

_Learned: 2026-12-22_

**The problem:** for a browser demo I needed my fine-tuned Qwen3.5-0.8B as 4-bit ONNX. The public `onnx-community/Qwen3.5-0.8B-ONNX` only has the base model, and a wrong transpose or norm offset would still run, just with worse answers.

**What worked:** I swapped my weights into the public graphs. To find each weight's transform, I compared the base checkpoint with the public ONNX file (transposed matrices, `1 + w` for norms, `-exp(A_log)`). Then the check: run my converter on the **base** weights and compare with the public files. The full-precision files came out the same apart from bf16 rounding on one small norm weight. The 4-bit files came out byte for byte the same once I matched one detail: blocks that are all zeros are stored with scale 1.

```python
# 4 bits per weight, blocks of 32, same format as the public *_q4 files
lo, hi = np.minimum(b.min(-1), 0), np.maximum(b.max(-1), 0)
scale = (hi - lo) / 15
scale = np.where(scale < 1e-30, 1, scale)          # all-zero blocks: scale 1
zp = np.clip(np.round(-lo / scale), 0, 15)
q = np.clip(np.round(b / scale[..., None] + zp[..., None]), 0, 15)
```

Then, on 100 benchmark items, compared with the GPU answers:

| Version | Same answer as GPU |
|---|---|
| ONNX, full precision | 99 / 100 |
| ONNX, 4-bit (620 MB) | 95 / 100 |
| Browser code (JS) on the 4-bit files | the same 95, item for item |

**Why it matters:** "it runs" proves nothing for a conversion. Rebuilding a known file exactly checks the converter, and a small answer comparison measures what the 4-bit shrink costs.

Links: [onnx-community/Qwen3.5-0.8B-ONNX](https://huggingface.co/onnx-community/Qwen3.5-0.8B-ONNX), [demo](https://huggingface.co/spaces/rasheq/qwen3.5-router)
