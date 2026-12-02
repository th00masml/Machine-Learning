# Experiment design: weight quantization crossed with KV-cache quantization

## Question

On a 24 GB card, a 27B model at about 4 bits per weight leaves room for roughly 64K tokens of context with an uncompressed (f16) KV cache. Going further means quantizing the KV cache to 8 or 4 bits. Published quantization studies test weight quantization alone. This experiment asks:

1. How much accuracy does a quantized KV cache cost?
2. Does that cost depend on how aggressively the weights are quantized?
3. Does it grow with context length?

## Prior work

The closest published work is a community benchmark from 6 November 2026 ([erli.xyz](https://erli.xyz/posts/qwen38-27b-quant-kv-comparison/)): 35 weight quants of Qwen3.8-27B, each with 16-, 8- and 4-bit KV caches, on prompts up to 64K tokens, scored by KL divergence and top-1 agreement against the full-precision model. It found an 8-bit cache free and a 4-bit cache adding a roughly fixed penalty that grew 15 to 30% between the first 4K tokens and 16K to 32K. An August 2026 video ran a full two-by-two grid on Mistral 7B with answer-flip counts on 500 questions and found the two kinds of quantization interacting in both directions. The agent-focused quantization papers (arXiv 2607.27275, 2611.26157) keep the KV cache at 16 bits and name low-bit caches as future work.

What this experiment adds: task-level scoring (exact recall, state tracking, tool selection with error channels) instead of distribution drift, and contexts beyond 64K where they fit. It should be presented as a complement to the erli.xyz benchmark, and its results compared with that benchmark's where they overlap.

## Hypothesis

Stated before any data: low-bit weights make KV-cache quantization worse, and the damage grows with context. The pilot contradicts the first half at short context. The hypothesis is kept as written so the record shows what was predicted.

## Design

A full factorial grid:

| Factor | Levels in the planned full run |
| --- | --- |
| Weight quantization | Three quants of one model from one quantizer. Q3 and Q4 matter most, because the literature puts the threshold for agent work between them; Q5 serves as the reference |
| KV cache type | f16, q8_0, q4_0 (keys and values set to the same type) |
| Context size | 16K, 32K, 64K, and 128K where it fits |

Each cell is one `llama-server` process with that weight file, KV type and context size. Every cell receives byte-identical prompts, so every comparison is paired at the level of the individual question.

Fixed across cells: temperature 0, seed 1, thinking disabled, one slot, flash attention on.

Before a cell runs, the harness refuses to start if its port is already answering, and after the server loads it checks the reported context size and model file against what was asked. An interrupted earlier run can leave a server behind, and without these checks its answers would be saved under the new cell's label.

## Tasks

Each context size gets a set of generated documents, eight by default. A document fills the context with log-like filler lines and has three kinds of planted content. Ten questions of each kind are asked per document, so 30 per document and 240 per cell at the default. The planted content of document N is the same at every context size; only the amount of filler changes, so context length is not confounded with which questions are asked.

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

## What the numbers can support

All questions on one document read the same cached context, so a bad cache for one document moves thirty answers together. The unit of replication is the document, not the question. Intervals therefore resample whole documents, and the McNemar p-value, which treats questions as independent, is shown only as a rough guide. With fewer than about eight documents the interval is not trustworthy and the report says so.

llama.cpp is not guaranteed to be bit-reproducible between server launches on a GPU even at temperature 0. `--noise-check` runs the f16 cell twice so that its self-disagreement can be reported as the floor.

Several cells are compared, so a single p-value near 0.05 should not be read as a finding.

## Known weaknesses

- The tasks are synthetic exact-recall and tool selection. They test whether the model can read precise strings out of a quantized cache. They do not test multi-step agent work, reasoning or code quality.
- Thinking is off. Real agent use has it on, and reasoning tokens also pass through the quantized cache.
- Keys and values are quantized together unless a `K:V` type is given. K-only and V-only cells are part of the validation protocol.
- A tool argument given as a quoted number is accepted and flagged. Strict typing was tried and rejected: it changed about a quarter of the pilot's answers for a reason unrelated to the cache.
- If a large model answers everything correctly at every setting, the test is saturated and a null result means nothing. The protocol says to make the tasks harder in that case.
- A large effect could be a bug in a runtime's quantized-KV code path. The check is that q8_0 lands between f16 and q4_0, and that the effect reproduces on a second llama.cpp build.
- Cells that need CPU offload to fit give the same answers but meaningless speed numbers.

## Pilot

Qwen3-1.7B, weights Q4_K_M and Q8_0, CPU build of llama.cpp at commit 02227e8, in a container without a GPU. Results and raw outputs are in `kvgrid/results/pilot-qwen3-1.7b-cpu/`, summarized in `kvgrid/README.md`.

The 4K cells completed. The 16K cells were cut off by a two-hour limit after the first one, so the pilot says nothing about context length.

What the pilot established: the harness separates configurations, q8_0 is indistinguishable from f16 at this size, q4_0 is clearly worse, and the interaction ran opposite to the hypothesis (the Q8_0 weights lost 20 points more than the Q4_K_M weights, with only three documents and no noise floor, so no interval is claimed). What it did not establish: whether any of this holds for a 27B model, on a GPU, or at long context.
