# Local LLMs on a single 24 GB GPU

A working project on what you gain and lose by running large language models locally on one RTX 4090, with the claims tested instead of taken from other people's benchmarks.

It has three parts: a research report, an experiment on quantization, and measured notes from the workstation the experiments run on.

## The question

Local-LLM guidance says 4-bit quantization is near-lossless and that a 24 GB card runs a 27B model with a long context. The long context only fits if the KV cache is quantized too. One community benchmark (erli.xyz, November 2026) has measured weight quantization crossed with KV-cache quantization on Qwen3.8-27B up to 64K tokens, as drift in the output distribution. No published work was found that scores the same combination on task outcomes such as tool-call errors and exact recall, and nothing covers 128K. That narrower gap is what the experiment here targets.

The working hypothesis was that low-bit weights make KV-cache quantization hurt more. The first data does not support it (see Status).

## Layout

| Path | What it is |
| --- | --- |
| `docs/research-report.md` | The research report: current state, overlooked points, expert disagreements, counterarguments, what changed in 2026, sources. |
| `docs/experiment-design.md` | Hypothesis, design, tasks, statistics and known weaknesses of the quantization experiment. |
| `docs/validation-protocol.md` | Step-by-step protocol for the full run on the 4090 and for re-checking the report. |
| `docs/machine-setup.md` | Measured facts about the target workstation: model, context, power limit, speed, how to measure. |
| `docs/agent-test.md` | A small multi-file coding task for testing a local model as a coding agent, and the result so far. |
| `kvgrid/` | The benchmark harness (`kvgrid.py`), its usage notes and results. |
| `scripts/measure-ollama.ps1` | PowerShell script that measures Ollama prompt and generation speed and checks for context truncation. |
| `agent-test/` | The three starting files for the coding-agent task. |

## Status

As of 2 December 2026.

| Item | State |
| --- | --- |
| Research report | Verified on 2 December 2026 by four independent checks against primary sources. Seventeen corrections applied and listed at the end of the report. |
| Harness | Working. Reviewed on 2 December 2026; the defects found are fixed and the pilot re-scored. |
| Pilot (Qwen3-1.7B, CPU) | 4K context complete, 16K cut off by a time limit. |
| Full run (Qwen3.8-27B, RTX 4090) | Not started. Needs a local session on the workstation. |
| Workstation speed | Measured through Ollama at four power limits. |
| Local coding agent | Chat and edit work in Continue. Agent mode fails on tool-call arguments; cause not yet isolated. |

Pilot result at 4K context, accuracy over 90 questions per cell:

| weights | KV f16 | KV q8_0 | KV q4_0 |
| --- | --- | --- | --- |
| Q4_K_M | 0.71 | 0.72 | 0.57 |
| Q8_0 | 0.77 | 0.72 | 0.42 |

An 8-bit KV cache cost nothing measurable. A 4-bit KV cache cost 14 to 34 points, and the higher-precision weights lost more, which is the opposite of the hypothesis. This is one 1.7B model at short context on a CPU build with three documents per cell, so it justifies the full run and settles nothing. The numbers were re-scored after a code review found a scoring defect; see `kvgrid/README.md`.

## Next steps

1. Run the full grid on the 4090 following `docs/validation-protocol.md`.
2. Block and log outbound traffic from local agents before using them on private data (see `docs/machine-setup.md`).
3. Isolate the Continue agent-mode failure with the direct tool-call test in `docs/agent-test.md`.

## Quick start

On the workstation, with a CUDA build of llama.cpp and the GGUF files downloaded:

```
python kvgrid/kvgrid.py run --server /path/to/llama-server \
  --model q3=Qwen3.8-27B-UD-Q3_K_XL.gguf \
  --model q4=Qwen3.8-27B-UD-Q4_K_M.gguf \
  --model q5=Qwen3.8-27B-UD-Q5_K_M.gguf \
  --kv f16 q8_0 q4_0 --noise-check --ctx 16384 32768 65536 --out kvgrid/results/qwen38-27b
python kvgrid/kvgrid.py report kvgrid/results/qwen38-27b
```

Read `docs/machine-setup.md` first. The GPU power limit and free VRAM change both the speed numbers and which cells fit.

## Conventions

- Every number in the docs says where it came from: measured here, vendor-reported, or taken from an enthusiast site.
- Results are committed with the llama.cpp commit, GGUF filenames and GPU power limit that produced them.
- A null or opposite result is reported as it is.

## Use of AI

This project is developed with the help of Claude (Anthropic). Claude drafts and edits the text, writes and fixes code, and checks claims against sources. The idea, the direction, the experiments on my own hardware and the conclusions are mine, and I am responsible for everything published here.
