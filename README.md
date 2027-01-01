# TIL: Today I Learned

Short notes on things I figure out while building with LLMs: agents, tool calling, MCP, RAG, evals, self-hosted models, voice and vision.

Each note is one small finding: the problem, the fix and a snippet. This README is rebuilt automatically on every push.

<!-- index starts -->
**104 notes so far.**

## Most recent

- [Two training runs on the same data gave per-tool scores up to 40 points apart](evals/same-data-two-runs-different-per-tool-scores.md) · evals · 2027-01-01
- [Converting a fine-tuned Gemma 3 to GGUF failed until I copied back tokenizer.model](self-hosting/gguf-of-a-gemma-fine-tune-needs-tokenizer-model.md) · self-hosting · 2027-01-01
- [A failed `!` command does not stop a Colab notebook](training/a-failed-bang-command-does-not-stop-colab.md) · training · 2027-01-01
- [Running the output layer only on the answer tokens](fine-tuning/output-layer-only-on-answer-tokens.md) · fine-tuning · 2026-12-30
- [A slow MoE layer was slow from routing, not from the expert math](architecture/moe-routing-overhead-not-expert-math.md) · architecture · 2026-12-24

## agents

- [Asking a clarifying question instead of guessing a date or target](agents/ask-instead-of-guess.md) · 2025
- [Cancelling in-flight agent work when the user keeps talking](agents/cancel-stale-requests.md) · 2025
- [Classifying the message before picking a model](agents/classify-then-route.md) · 2025
- [Confirming every write before the tool actually runs](agents/confirm-writes-before-tool-calls.md) · 2025
- [Returning interactive cards from an agent instead of plain text](agents/dynamic-cards-in-chat.md) · 2025
- [A reviewer agent that only opens a PR after a checklist passes](agents/reviewer-agent-validated-prs.md) · 2025
- [One chat agent, different tools per user role](agents/role-based-tool-access.md) · 2025
- [Letting code resolve targets after the model extracts actions](agents/structured-actions-resolved-in-code.md) · 2025

## architecture

- [Grouped-query attention: query heads share K and V to shrink the KV cache](architecture/gqa-shares-k-and-v.md) · 2026-12-09
- [Linear attention keeps a fixed-size summary sheet instead of a KV cache](architecture/linear-attention-summary-sheet.md) · 2026-12-09
- [Mixture of experts: total weights vs active weights per token](architecture/moe-active-vs-total.md) · 2026-12-09
- [Sliding-window layers plus a few global layers for long text](architecture/sliding-window-plus-global-layers.md) · 2026-12-09
- [RoPE's pair speeds work like the digits of a number](architecture/rope-speeds-like-digits.md) · 2026-12-10
- ["Effective" parameters (per-layer embeddings) vs "active" parameters (MoE)](architecture/effective-vs-active-parameters.md) · 2026-12-11
- [NoPE layers and partial RoPE for very long context](architecture/nope-and-partial-rope-for-long-context.md) · 2026-12-11
- [Why Qwen3.5 mixes 18 linear and 6 full layers: memory at 262K tokens](architecture/hybrid-attention-memory-at-262k.md) · 2026-12-13
- [mRoPE gives image tokens a row and a column, and interleaving shares the speeds](architecture/interleaved-mrope.md) · 2026-12-13
- [Multi-token prediction: a one-layer drafter that the main model checks](architecture/mtp-drafts-the-next-next-token.md) · 2026-12-13
- [An output gate after attention lets a head say "nothing found"](architecture/output-gate-after-attention.md) · 2026-12-13
- [The delta rule: write only the difference into the sheet](architecture/delta-rule-writes-the-difference.md) · 2026-12-14
- [Linear layers get word order from fading and a short conv, without RoPE](architecture/fading-and-conv-replace-rope.md) · 2026-12-14
- [Linear attention sheets belong to one text, not to the model](architecture/linear-attention-sheets-are-per-text.md) · 2026-12-14
- [Memory-saving attention features cost quality when the text is short](architecture/memory-features-at-short-context.md) · 2026-12-18
- [Two full-attention layers win back most of what linear attention loses](architecture/two-full-layers-rescue-linear-attention.md) · 2026-12-18
- [MoE beats dense at the same work per token, but not at the same GPU time](architecture/moe-wins-per-token-loses-per-gpu-hour.md) · 2026-12-23
- [A slow MoE layer was slow from routing, not from the expert math](architecture/moe-routing-overhead-not-expert-math.md) · 2026-12-24

## evals

- [Dropping invented facts with a post-generation code check](evals/code-checks-for-invented-facts.md) · 2025
- [Re-running a live phrase suite before shipping an agent](evals/live-phrase-checks.md) · 2025
- [Scoring free-text answers with a rubric and an LLM grader](evals/rubric-scoring-with-an-llm-grader.md) · 2025
- [Comparing a commercial model to an open-weight one with rule-based checks](evals/rule-based-eval-open-vs-commercial.md) · 2025
- [A fresh test set from a different AI showed my 99% was really 91%](evals/a-fresh-test-set-from-a-different-ai.md) · 2026-11-16
- [Comparing loss across models with different tokenizers](evals/loss-per-character-across-tokenizers.md) · 2026-11-20
- [Testing a language model's grammar with minimal pairs](evals/minimal-pairs-grammar-test.md) · 2026-11-20
- [Scoring a base model on multiple-choice tests without generating text](evals/multiple-choice-by-log-prob.md) · 2026-11-20
- [Scoring untrained models first, on the same test](evals/untrained-baselines-on-the-same-test.md) · 2026-11-24
- [Most "model mistakes" were label mistakes](evals/check-the-image-before-blaming-the-model.md) · 2026-11-25
- [Long answers loop, and a bigger answer limit doesn't fix it](evals/loop-guard-for-cut-off-answers.md) · 2026-11-25
- [Finding test receipts that also sit in train, without downloading the images](evals/finding-test-leaks-from-the-zip-index.md) · 2026-11-27
- [Run the baseline twice to learn which differences are real](evals/seed-rerun-sets-the-noise-floor.md) · 2026-12-17
- [How big a benchmark change has to be before it means anything](evals/benchmark-noise-from-test-size.md) · 2026-12-18
- [Picking a threshold on validation data, even when the test set prefers another](evals/pick-the-threshold-on-val-even-when-test-likes-another.md) · 2026-12-21
- [Two training runs on the same data gave per-tool scores up to 40 points apart](evals/same-data-two-runs-different-per-tool-scores.md) · 2027-01-01

## extraction

- [Sending low-confidence fields to human review instead of guessing](extraction/human-review-for-low-confidence-fields.md) · 2025
- [Schema-driven extraction with a confidence score per field](extraction/schema-extraction-with-confidence.md) · 2025
- [Not printed on the receipt means empty, never a guess](extraction/not-printed-means-empty.md) · 2026-11-26

## fine-tuning

- [Full fine-tuning a small BERT model into a text classifier](fine-tuning/full-fine-tuning-a-small-classifier.md) · 2026-11-12
- [Using the model's own doubts to find wrong labels](fine-tuning/finding-label-noise-with-the-model.md) · 2026-11-16
- [Freezing the validation and test sets between training runs](fine-tuning/freeze-val-and-test-between-runs.md) · 2026-11-16
- [Masking links made my scam detector blind to fake domains](fine-tuning/masking-can-hide-the-clue.md) · 2026-11-16
- [Synthetic data teaches, real data judges](fine-tuning/synthetic-data-for-training-only.md) · 2026-11-16
- [Checking that the model only learns the answer](fine-tuning/check-the-answer-mask.md) · 2026-11-24
- [Hand-made label fixes that fail loudly when they go stale](fine-tuning/label-fixes-that-fail-loudly.md) · 2026-11-26
- [LoRA rank is the width of a narrow middle between two small tables](fine-tuning/lora-rank-as-a-narrow-middle.md) · 2026-12-11
- [Merging fine-tuned models: average, task vectors and TIES](fine-tuning/merging-with-task-vectors.md) · 2026-12-11
- [QLoRA memory maths, and why you merge into a 16-bit base](fine-tuning/qlora-memory-math.md) · 2026-12-11
- [The router said "other" for weather and jokes because training never showed those as routes](fine-tuning/missing-data-looked-like-other.md) · 2026-12-20
- [My fine-tune scored exactly like the base model: the save folder also held the base weights](fine-tuning/save-folder-held-the-base-weights.md) · 2026-12-20
- [The fine-tuned model answered, then kept writing "user ..."](fine-tuning/generation-config-stop-token.md) · 2026-12-21
- [Running the output layer only on the answer tokens](fine-tuning/output-layer-only-on-answer-tokens.md) · 2026-12-30

## rag

- [Hybrid search in Postgres with pgvector and full-text ranks](rag/hybrid-search-pgvector.md) · 2025
- [Checking citations on the server before the answer streams](rag/server-checked-citations.md) · 2025
- [Staying inside retrieved passages and keeping figures as written](rag/stay-inside-retrieved-passages.md) · 2025
- [Translating a regional-language question into search terms first](rag/translate-queries-before-retrieval.md) · 2025
- [A two-pass multimodal pipeline: observe, then summarise and tag](rag/two-pass-multimodal-summaries.md) · 2025

## self-hosting

- [When I'd use Ollama vs vLLM](self-hosting/ollama-vs-vllm.md) · 2025
- [Prompt-tuning a smaller open model against a commercial baseline](self-hosting/prompt-tuning-open-models.md) · 2025
- [Scale-to-zero serverless GPU: living with cold starts](self-hosting/scale-to-zero-serverless-gpu.md) · 2025
- [Getting reliable JSON out of a self-hosted model on vLLM](self-hosting/structured-json-from-vllm.md) · 2025
- [A one-off training run on Hugging Face Jobs with a hard stop](self-hosting/one-off-training-on-hugging-face-jobs.md) · 2026-11-24
- [Limiting a router's answer to the listed names with vLLM `choice`](self-hosting/force-route-names-with-vllm-choice.md) · 2026-12-20
- [Checking my ONNX conversion by rebuilding the public base files first](self-hosting/check-an-onnx-converter-on-the-base-model.md) · 2026-12-22
- [Converting a fine-tuned Gemma 3 to GGUF failed until I copied back tokenizer.model](self-hosting/gguf-of-a-gemma-fine-tune-needs-tokenizer-model.md) · 2027-01-01

## training

- [Choosing a BPE vocabulary size for a tiny dataset](training/bpe-vocab-size-for-a-tiny-dataset.md) · 2026-11-19
- [Learning and applying BPE on 2 GB of text in plain Python](training/fast-bpe-on-gigabytes-in-plain-python.md) · 2026-11-19
- [Keeping the best checkpoint, not the last one](training/keep-the-best-checkpoint-not-the-last.md) · 2026-11-19
- [Reading perplexity as "how many choices the model is torn between"](training/perplexity-as-number-of-choices.md) · 2026-11-19
- [Scoring the test set in one fixed pass, then explaining the gap](training/score-the-test-set-in-one-fixed-pass.md) · 2026-11-19
- [Splitting a text corpus by position, not by random lines](training/split-a-text-corpus-by-position.md) · 2026-11-19
- [Temperature and top-k when sampling from a small model](training/temperature-and-top-k.md) · 2026-11-19
- [Word pieces need more data than characters](training/word-pieces-need-more-data.md) · 2026-11-19
- [bf16 mixed precision is not quantization](training/bf16-mixed-precision.md) · 2026-11-20
- [Pool.imap reads ahead the whole input: feed it in small groups](training/bounded-multiprocessing-for-big-files.md) · 2026-11-20
- [Checking whether a tokenizer fits new data before training on it](training/check-tokenizer-fit-on-new-data.md) · 2026-11-20
- [One pass over a big dataset: train and val stay together](training/one-pass-over-a-big-dataset.md) · 2026-11-20
- [RoPE, SwiGLU and RMSNorm: the three upgrades to a GPT-2 style block](training/rope-swiglu-rmsnorm.md) · 2026-11-20
- [Sizing a training run with tokens per parameter](training/tokens-per-parameter.md) · 2026-11-20
- [A training run on a cloud notebook that survives a disconnect](training/resumable-training-on-a-cloud-notebook.md) · 2026-11-21
- [A 10% share of the old data keeps the old skill](training/small-share-of-old-data-keeps-a-skill.md) · 2026-11-21
- [Gradient clipping and weight decay, seen in a real training log](training/clipping-and-weight-decay-in-numbers.md) · 2026-12-11
- [Most of the learning happens in the first slice of the data](training/most-learning-comes-early.md) · 2026-12-11
- [Training runs all tokens of a text at once, but the layers one after another](training/training-runs-tokens-in-parallel.md) · 2026-12-14
- [Test features alone, all together, and all-minus-one](training/test-singles-all-and-all-minus-one.md) · 2026-12-17
- [Track the gap over training to tell a head start from a lasting gain](training/head-start-or-lasting-gain.md) · 2026-12-18
- [Loss-free expert balancing: bias on the scores, and a step sized to the run](training/loss-free-bias-placement-and-step.md) · 2026-12-23
- [A failed `!` command does not stop a Colab notebook](training/a-failed-bang-command-does-not-stop-colab.md) · 2027-01-01

## vision

- [Detecting key movement events from pose landmarks](vision/detecting-events-from-pose-landmarks.md) · 2025
- [Measuring joint angles from MediaPipe world landmarks](vision/joint-angles-from-mediapipe.md) · 2025
- [Pose estimation in the browser vs on a serverless GPU](vision/pose-in-the-browser-vs-gpu.md) · 2025
- [Locking onto one person with re-identification tracking](vision/reid-tracking-in-multi-person-video.md) · 2025
- [Turning vision metrics into a structured, safety-checked LLM report](vision/structured-llm-reports-from-vision-metrics.md) · 2025
- [A pixel budget instead of a fixed size for receipt images](vision/pixel-budget-for-tall-receipts.md) · 2026-11-23

## voice

- [Ignoring background noise and garbled speech before the agent replies](voice/ignoring-noise-and-garbled-speech.md) · 2025
- [Carrying per-user memory across voice sessions](voice/per-user-memory-across-voice-sessions.md) · 2025
- [Streaming STT and TTS so a voice agent doesn't pause mid-reply](voice/streaming-stt-tts-without-gaps.md) · 2025

<!-- index ends -->
