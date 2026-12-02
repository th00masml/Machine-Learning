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

## Limits

The tasks are synthetic retrieval and tool selection over log-like text. They measure whether the model can still read exact strings and names out of a quantized cache. They do not measure multi-step agent work. Thinking is disabled to keep runs deterministic and short.
