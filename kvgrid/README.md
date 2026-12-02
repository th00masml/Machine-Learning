# kvgrid

Tests whether quantizing the KV cache hurts more when the weights are already low-bit, and how that changes with context length. One Python file, standard library only, drives a llama.cpp `llama-server`.

## What it measures

For every combination of weight file, KV cache type (`f16`, `q8_0`, `q4_0`) and context size, it starts a server, loads a generated document that fills the context, and asks the same questions:

- needle: return an 8-character hex serial planted somewhere in the document
- state: return the latest of three values a counter was set to at different depths
- tool: pick the right tool and argument name from a catalog at the very start of the context and emit a JSON call

Every cell sees byte-identical prompts, temperature 0, thinking off, so comparisons are paired. The report gives accuracy with intervals, the KV effect inside each weight quant (McNemar), the interaction between weight and KV quantization (paired bootstrap), tool-call error channels including hallucinated tool names, and speed.

## Run it on a 24 GB card

Build or download llama.cpp with CUDA, then fetch three weight quants of the same model from one quantizer, for example from `unsloth/Qwen3.8-27B-GGUF`: `UD-Q3_K_XL` (13.1 GB), `UD-Q4_K_M` (16.6 GB), `UD-Q5_K_M` (19.9 GB).

```
python kvgrid.py run --server /path/to/llama-server \
  --model q3=Qwen3.8-27B-UD-Q3_K_XL.gguf \
  --model q4=Qwen3.8-27B-UD-Q4_K_M.gguf \
  --model q5=Qwen3.8-27B-UD-Q5_K_M.gguf \
  --kv f16 q8_0 q4_0 --ctx 16384 32768 65536 \
  --docs 3 --questions 10 --out results/qwen38-27b
python kvgrid.py report results/qwen38-27b
```

List models from lowest to highest precision. The last one is the reference for the interaction estimate.

Cells that do not fit in VRAM fail to start and are recorded as such. The run is resumable: rerun the same command with a lower `--ngl` (for example `--ngl 40`) and only the missing cells run, spilling some layers to system RAM. That is slow but gives the same answers, and it is the only way to get an `f16` KV reference at 64K for the larger weight files.

Raise `--docs` for tighter intervals. 3 documents with 10 questions per task is 90 questions per cell, enough to see a 15-point effect and not a 5-point one.

## Before you run: check the machine

Record these with the results, because they change speed numbers and which cells fit.

- Power limit: `nvidia-smi -q -d POWER`. On the target 4090 the current limit was found at 153 W against a 450 W default. With that limit Ollama still measured 70 tok/s generation and 1,008 tok/s prompt processing on a 38K-token prompt (Qwen3.8-27B Q4_K_M, 64K context), and raising the limit to 450 W took prompt processing on the same prompt to 1,991 tok/s. At 280 W the same test gave 2,066 tok/s prompt processing and 113 tok/s generation, and at 220 W it gave 1,628 and 110, so 280 W already delivers full speed, 220 W keeps generation and about 80% of prompt speed, and the 153 W cap costs about half of prompt speed and over a third of generation speed. The machine is audibly loud under load at 280 W and above. Pick a limit, note it, and keep it fixed for the whole run. A repeated identical prompt is served from Ollama's prompt cache and reports a meaningless prompt speed; vary the first line between measurements.
- Free VRAM: with no model loaded, `nvidia-smi` should show the desktop baseline. On Windows with game launchers, Notion and similar apps open, the card sat at 23.4 of 24.5 GB with the model loaded. Close them before a run.
- Windows shared memory: the NVIDIA driver can move overflow into system RAM without an error, which makes a cell slow instead of failing. Set "CUDA - Sysmem Fallback Policy" to "Prefer No Sysmem Fallback" in the NVIDIA Control Panel so cells that do not fit fail cleanly.
- Speed readings from an interactive `ollama run --verbose` session can mislead: one reading showed 10.7 tok/s prompt processing for 466 tokens while a clean API call on the same machine state gave 1,008 tok/s. Trust single, fresh requests.

## Pilot result (small model, CPU, partial)

A pilot ran in a cloud container without a GPU: Qwen3-1.7B (unsloth GGUF), weights Q4_K_M and Q8_0, llama.cpp commit 02227e8, 3 documents x 30 questions per cell. The 4K-context cells all finished. The 16K cells were cut off by a time limit after the first one, so there is no long-context result yet. Raw outputs and the full report are in `results/pilot-qwen3-1.7b-cpu/`.

At 4K context, accuracy over 90 questions:

| weights | KV f16 | KV q8_0 | KV q4_0 |
|---|---|---|---|
| Q4_K_M | 0.71 | 0.72 | 0.54 |
| Q8_0 | 0.77 | 0.72 | 0.42 |

- A q8_0 KV cache made no measurable difference (changes of +0.01 and -0.04, neither significant; about 90% of answers identical to the f16 run).
- A q4_0 KV cache cost 17 points on Q4_K_M weights (p = 0.014) and 34 points on Q8_0 weights (p < 0.001). Only 31% to 39% of answers matched the f16 run.
- The interaction went against the starting hypothesis. The higher-precision weights lost more from q4_0, by 18 points (95% interval 3 to 32). Low-bit weights did not make KV quantization worse here.
- On tool questions with Q8_0 weights, q4_0 raised wrong-tool picks from 10% to 40% and wrong argument names from 0% to 17%.

What this does not show: anything about a 27B model, anything past 4K context, or anything on a GPU build. A 1.7B model may be far more fragile than a 27B. Treat it as evidence that the harness discriminates and that q4_0 deserves the test, not as the answer.

## Limits

The tasks are synthetic retrieval and tool selection over log-like text. They measure whether the model can still read exact strings and names out of a quantized cache. They do not measure multi-step agent work. Thinking is disabled to keep runs deterministic and short.
