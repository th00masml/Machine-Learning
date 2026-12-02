# kvgrid

Tests whether quantizing the KV cache hurts more when the weights are already low-bit, and how that changes with context length. One Python file, standard library only, drives a llama.cpp `llama-server`. Prior work measured the same cross as distribution drift up to 64K (erli.xyz, November 2026); this harness scores task outcomes. The design and its weaknesses are in `../docs/experiment-design.md`; the protocol for the full run is in `../docs/validation-protocol.md`.

## What it measures

For every combination of weight file, KV cache type (`f16`, `q8_0`, `q4_0`) and context size, it starts a server, loads a generated document that fills the context, and asks the same questions:

- needle: return an 8-character hex serial planted somewhere in the document
- state: return the latest of three values a counter was set to at different depths
- tool: pick the right tool and argument name from a catalog at the very start of the context and emit a JSON call

Every cell sees byte-identical prompts, temperature 0, thinking off, so comparisons are paired. The report gives accuracy with intervals, the KV effect inside each weight quant (McNemar), the interaction between weight and KV quantization (paired bootstrap), tool-call error channels including hallucinated tool names, and speed.

## Run it on a 24 GB card

Build or download llama.cpp with CUDA, then fetch three weight quants of the same model from one quantizer, for example from `unsloth/Qwen3.8-27B-GGUF`: `UD-Q3_K_XL` (13.1 GB), `UD-Q4_K_M` (16.6 GB), `UD-Q5_K_M` (19.9 GB). The Q3 and Q4 pair matters most: published results put the threshold for agent work between them.

```
python kvgrid.py run --server /path/to/llama-server \
  --model q3=Qwen3.8-27B-UD-Q3_K_XL.gguf \
  --model q4=Qwen3.8-27B-UD-Q4_K_M.gguf \
  --model q5=Qwen3.8-27B-UD-Q5_K_M.gguf \
  --kv f16 q8_0 q4_0 --ctx 16384 32768 65536 \
  --noise-check --docs 8 --questions 10 --out results/qwen38-27b
python kvgrid.py report results/qwen38-27b
```

List models from lowest to highest precision. The last one is the reference for the interaction estimate.

Cells that do not fit in VRAM fail to start and are recorded as such. The run is resumable: rerun the same command with a lower `--ngl` (for example `--ngl 40`) and only the missing cells run, spilling some layers to system RAM. That is slow but gives the same answers, and it is the only way to get an `f16` KV reference at 64K for the larger weight files.

`--noise-check` adds a second, identical f16 cell per model and context. Its row in the report shows how many answers differ between two runs that should be the same, which is the floor every other difference has to clear.

A KV type can be written `K:V` to quantize keys and values differently, for example `--kv f16 q4_0 q4_0:f16 f16:q4_0`.

All questions on one document share a cached context, so they are not independent. The report's intervals resample whole documents, and they need documents to work with: the default is 8 per context, and fewer than that is flagged as unreliable. Raise `--docs` for tighter intervals.

`python kvgrid.py rescore DIR` re-applies the current scoring rules to stored outputs.

## Before you run: check the machine

The GPU power limit and free VRAM change both the speed numbers and which cells fit. Do the preflight in `../docs/machine-setup.md` and record the power limit with the results. On the target workstation the card was found capped at 153 W, which halves prompt speed.

## Pilot result (small model, CPU, partial)

A pilot ran in a cloud container without a GPU: Qwen3-1.7B (unsloth GGUF), weights Q4_K_M and Q8_0, llama.cpp commit 02227e8, 3 documents x 30 questions per cell. The numbers below were re-scored on 2 December 2026 after a code review found that a well-formed tool call followed by stray characters was being counted as invalid JSON; two answers in one cell changed. The 4K-context cells all finished. The 16K cells were cut off by a time limit after the first one, so there is no long-context result yet. Raw outputs and the full report are in `results/pilot-qwen3-1.7b-cpu/`.

At 4K context, accuracy over 90 questions:

| weights | KV f16 | KV q8_0 | KV q4_0 |
|---|---|---|---|
| Q4_K_M | 0.71 | 0.72 | 0.57 |
| Q8_0 | 0.77 | 0.72 | 0.42 |

- A q8_0 KV cache made no measurable difference (changes of +0.01 and -0.04, neither significant; about 90% of answers identical to the f16 run).
- A q4_0 KV cache cost 14 points on Q4_K_M weights and 34 points on Q8_0 weights. Only 31% to 39% of answers matched the f16 run.
- The interaction went against the starting hypothesis. The higher-precision weights lost more from q4_0, by 20 points. Low-bit weights did not make KV quantization worse here.
- No trustworthy interval can be given. The pilot has three documents per cell, and the questions on a document are not independent. The document-level interval for the interaction is 10 to 33 points, which three documents cannot support. There was also no repeated f16 run, so the run-to-run noise floor is unknown.
- On tool questions with Q8_0 weights, q4_0 raised wrong-tool picks from 10% to 40% and wrong argument names from 0% to 17%.
- About a quarter of all answers gave the tool argument as a quoted number where the catalog asks for an integer. That is counted as correct and reported separately, because scoring it as wrong would let a typing habit swamp the cache effect.

What this does not show: anything about a 27B model, anything past 4K context, or anything on a GPU build. A 1.7B model may be far more fragile than a 27B. Treat it as evidence that the harness discriminates and that q4_0 deserves the test, not as the answer.

## Limits

The tasks are synthetic retrieval and tool selection over log-like text. They measure whether the model can still read exact strings and names out of a quantized cache. They do not measure multi-step agent work. Thinking is disabled to keep runs deterministic and short.
