# Experiment design: weight quantization crossed with KV-cache quantization

## Question

On a 24 GB card, a 27B model at about 4 bits per weight leaves room for roughly 64K tokens of context with an uncompressed (f16) KV cache. Going further means quantizing the KV cache to 8 or 4 bits. Published quantization studies test weight quantization alone. This experiment asks:

1. How much accuracy does a quantized KV cache cost?
2. Does that cost depend on how aggressively the weights are quantized?
3. Does it grow with context length?

## Hypothesis

Stated before any data: low-bit weights make KV-cache quantization worse, and the damage grows with context. The pilot contradicts the first half at short context. The hypothesis is kept as written so the record shows what was predicted.

## Design

A full factorial grid:

| Factor | Levels in the planned full run |
| --- | --- |
| Weight quantization | Three quants of one model from one quantizer, for example Q3, Q4, Q5 |
| KV cache type | f16, q8_0, q4_0 (keys and values set to the same type) |
| Context size | 16K, 32K, 64K, and 128K where it fits |

Each cell is one `llama-server` process with that weight file, KV type and context size. Every cell receives byte-identical prompts, so every comparison is paired at the level of the individual question.

Fixed across cells: temperature 0, seed 1, thinking disabled, one slot, flash attention on.

## Tasks

Each context size gets three generated documents. A document fills the context with log-like filler lines and has three kinds of planted content. Ten questions of each kind are asked per document, so 30 per document and 90 per cell.

| Task | What is planted | What is asked | Scored as correct when |
| --- | --- | --- | --- |
| needle | Ten `REGISTRY asset X has serial <8 hex>` lines spread through the document | The serial of one asset | The exact serial appears in the answer |
| state | Ten counters, each set three times at different depths | The most recent value of one counter | The first integer in the answer equals the last value set |
| tool | A catalog of ten tools at the very start, each tied to a department code and an argument name | A JSON tool call for a request from one department | Tool name, argument name and value all match |

The tool catalog sits at the start of the context on purpose. That is where an agent's tool definitions live, and it is the farthest point from the question.

For tool questions the harness also records which channel failed: invalid JSON, a tool name that is not in the catalog (a hallucinated tool), a wrong tool from the catalog, or a wrong argument name.

Documents are generated once per context size and stored, so a rerun or a resumed run uses the same prompts. The document prefix is shared by all questions about it, so the server's prompt cache means the long context is processed once per document.

## Analysis

- Accuracy per cell with a 95% Wilson interval, overall and per task.
- KV effect within each weight quant: accuracy against the f16 cell of the same weights, with counts of questions lost and gained and an exact McNemar test.
- Output agreement: the share of answers textually identical to the f16 run. This moves before accuracy does.
- Interaction: for each KV type and context, the KV effect on a lower-precision model minus the KV effect on the highest-precision model, with a 95% interval from a paired bootstrap over questions. Negative means low-bit weights lose more.
- Speed: prompt tokens per second from the first question of each document, generation tokens per second from all questions.

## What 90 questions per cell can show

With 90 paired questions a difference of about 15 points is detectable and a difference of 5 points is not. Raise `--docs` if a result is borderline. Several cells are compared, so a single p-value near 0.05 should not be read as a finding.

## Known weaknesses

- The tasks are synthetic exact-recall and tool selection. They test whether the model can read precise strings out of a quantized cache. They do not test multi-step agent work, reasoning or code quality.
- Thinking is off. Real agent use has it on, and reasoning tokens also pass through the quantized cache.
- Keys and values are quantized together. Separate K and V settings need a small change to the harness and are part of the validation protocol.
- If a large model answers everything correctly at every setting, the test is saturated and a null result means nothing. The protocol says to make the tasks harder in that case.
- A large effect could be a bug in a runtime's quantized-KV code path. The check is that q8_0 lands between f16 and q4_0, and that the effect reproduces on a second llama.cpp build.
- Cells that need CPU offload to fit give the same answers but meaningless speed numbers.

## Pilot

Qwen3-1.7B, weights Q4_K_M and Q8_0, CPU build of llama.cpp at commit 02227e8, in a container without a GPU. Results and raw outputs are in `kvgrid/results/pilot-qwen3-1.7b-cpu/`, summarized in `kvgrid/README.md`.

The 4K cells completed. The 16K cells were cut off by a two-hour limit after the first one, so the pilot says nothing about context length.

What the pilot established: the harness separates configurations, q8_0 is indistinguishable from f16 at this size, q4_0 is clearly worse, and the interaction ran opposite to the hypothesis (the Q8_0 weights lost 18 points more than the Q4_K_M weights, interval 3 to 32). What it did not establish: whether any of this holds for a 27B model, on a GPU, or at long context.
