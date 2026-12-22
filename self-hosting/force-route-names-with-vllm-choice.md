# Limiting a router's answer to the listed names with vLLM `choice`

_Learned: 2026-12-20_

**The problem:** my router answers `{"route": "<name>"}` for a list of routes it gets with every request. Sometimes it wrote a name that wasn't in the list, often a mix of two real ones. That was 3.6% of answers overall and 11.6% on SGD, where the route names are long (`restaurants_find_restaurants`).

**What worked:** vLLM's structured outputs take a `choice` list. I passed one full answer string per listed route, so decoding can only produce one of them. Invalid answers dropped to 0, and SGD turn accuracy went from 67.3 to 76.4. The model and the prompt stayed the same.

```python
import json
from vllm import SamplingParams
from vllm.sampling_params import StructuredOutputsParams

choices = [json.dumps({"route": r["name"]}) for r in routes]   # 'other' included
params = SamplingParams(temperature=0, max_tokens=64,
                        structured_outputs=StructuredOutputsParams(choice=choices))
out = llm.generate([prompt], params)[0].outputs[0].text          # always one of the choices
```

Older vLLM versions call it `GuidedDecodingParams(choice=...)`.

**Why it matters:** when the answer is one item from a known list, forcing it is cheaper than training the mistake away. Run every model in a comparison the same way (all forced or all free), or the table isn't fair.

Links: [vLLM structured outputs](https://docs.vllm.ai/en/latest/features/structured_outputs.html)
