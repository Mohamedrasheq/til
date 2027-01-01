# Two training runs on the same data gave per-tool scores up to 40 points apart

_Learned: 2027-01-01_

**The problem:** I trained FunctionGemma 270M twice for 27 phone tools, with the same data and training settings. On the same 1,010-case test set, run one scored 86.2% fully right and run two 82.8%. The overall numbers were close, but single tools swung hard:

| Tool (30 cases each) | Run one | Run two |
|---|---|---|
| complete_reminder | 86.7% | 53.3% |
| schedule_notification | 96.7% | 66.7% |
| set_brightness | 100.0% | 60.0% |
| set_alarm | 76.7% | 100.0% |
| copy_text | 40.0% | 66.7% |

**What worked:** treating per-tool numbers as noisy. With 30 cases per tool, one case is 3.3 points, and a handful of borderline sentences can flip between runs. Tools that are easy to confuse (an alarm vs a notification, a reminder vs completing one) move together: when one wins the shared sentences, the other loses them. I report the overall score and the per-kind scores (one tool, several tools, no tool, ask first) as the main result, and I only act on a per-tool gap if it shows up in more than one run.

```python
# points per case for a slice of the test set
for n in (30, 80, 810, 1010):
    print(n, round(100 / n, 2))   # 30 -> 3.33, 810 -> 0.12
```

**Why it matters:** one run can make a tool look "fixed" or "broken" when nothing changed. Before writing targeted training data for a weak tool, check it is weak in a second run too.

Links: [the published model](https://huggingface.co/rasheq/functiongemma-270m-phone-assistant-ios)
