# mRoPE gives image tokens a row and a column, and interleaving shares the speeds

_Learned: 2026-12-13_

**The problem:** RoPE gives each token one position number. A patch of an image sits in a grid, so one number can't say "row 3, column 7".

**What worked:** every token gets three numbers: (time, row, column). The 32 rotated pairs of each head are shared out between them: `mrope_section: [11, 11, 10]`.

Text tokens get the same number three times, so for plain text it acts exactly like normal RoPE. A 2×2 image after "Read this":

| Token | (time, row, column) |
|---|---|
| Read | (0, 0, 0) |
| this | (1, 1, 1) |
| top-left patch | (2, 2, 2) |
| top-right patch | (2, 2, 3) |
| bottom-left patch | (2, 3, 2) |
| bottom-right patch | (2, 3, 3) |

`mrope_interleaved: true` matters too. In blocks (pairs 1–11 time, 12–22 row, 23–32 column), time would only get the fast pairs and column only the slow ones. Interleaved, the pairs take turns (time, row, column, time, …), so each direction gets both fast and slow speeds.

```python
angle = pos_for_this_pair * speed[pair]   # same rule as RoPE; only the position used changes
# pos_for_this_pair is time, row or column, depending on which direction the pair belongs to
```

**Why it matters:** this is how a vision-language model knows one patch is below or beside another. On a receipt or a screenshot, a number only makes sense next to its label, so layout carries real meaning.

Links: [Qwen2-VL (mRoPE)](https://arxiv.org/abs/2409.12191), [Qwen3.5-0.8B config](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json)
