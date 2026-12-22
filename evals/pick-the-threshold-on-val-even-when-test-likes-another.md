# Picking a threshold on validation data, even when the test set prefers another

_Learned: 2026-12-21_

**The problem:** my router says `other` too often. A fix: when it answers `other`, ask again without `other` and switch to that route if the model was only slightly more sure of `other` (log-probability margin below T). The open question was which T to use.

**What worked:** I tried T from 0 to 8 and picked it on the validation sets only. Validation barely moved and chose T = 0.5 (mean 95.09 vs 95.08 at T = 0). The public tests would have liked a much bigger T:

| T | CLINC150 | HWU64 | SGD turn |
|---|---|---|---|
| 0 (rule off) | 88.1 | 68.8 | 76.6 |
| 0.5 (picked on val) | 89.0 | 69.2 | 77.3 |
| 3 (best on test) | 90.7 | 73.0 | 79.7 |

I kept 0.5 and published the rule as an optional tip.

```python
for T in grid:                                   # grid = [0, 0.25, 0.5, ..., 6, 8], 14 values
    val_score[T] = mean(acc(apply_margin(val_items, T)) for val_items in val_sets)
T_best = max(grid, key=val_score.get)            # the test sets are never looked at here
```

**Why it matters:** choosing T = 3 because the test set liked it is training on the test set. The extra points would be real for these four test sets and unknown for anyone's own routes.
