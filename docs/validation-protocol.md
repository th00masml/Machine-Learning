# Validation protocol

What to do in a local session on the RTX 4090 workstation. Part 1 is the quantization experiment on a 27B model. Part 2, re-checking the research report, was done on 2 December 2026; what remains of it is listed below.

Read `machine-setup.md` and `experiment-design.md` first.

## Part 1: the experiment

1. Check the machine. `nvidia-smi` for the GPU, about 50 GB of free disk for weights, and whether a CUDA build of llama.cpp is installed. Build or install a recent one if not. Record the llama.cpp commit.
2. Do the preflight in `machine-setup.md`: record the power limit, close GPU-using apps, record baseline VRAM, set the sysmem fallback policy.
3. Download three weight quants of one model from one quantizer. From `unsloth/Qwen3.8-27B-GGUF`: `Qwen3.8-27B-UD-Q3_K_XL.gguf` (13.1 GB), `Qwen3.8-27B-UD-Q4_K_M.gguf` (16.6 GB), `Qwen3.8-27B-UD-Q5_K_M.gguf` (19.9 GB).
4. Sanity-check one small cell before the grid:
   - the server log shows the requested KV cache type was applied,
   - outputs contain no `<think>` block,
   - accuracy with f16 KV is neither at the floor nor 100% everywhere.
5. If a 27B answers everything correctly in every cell, the test is saturated. Make the tasks harder (more needles, more near-duplicate tools, longer state chains) before drawing any conclusion.
6. Run the grid: KV types `f16 q8_0 q4_0`, contexts `16384 32768 65536`, plus `131072` for cells that fit.
7. Cells that do not fit are recorded as failed. Rerun the same command with a lower `--ngl` to fill in the missing reference cells. Slow, same answers. The run is resumable.
8. Rule out a bug before believing a large effect:
   - q8_0 should land between f16 and q4_0,
   - test K-only and V-only quantization with `--kv q4_0:f16 f16:q4_0`,
   - run with `--noise-check` and compare every effect with the `f16-repeat` row.
9. Use at least 8 documents and 10 questions per task per cell (the default). Intervals resample documents, so more documents, not more questions, is what tightens them.
10. Check the report's "Output health" table. Empty or cut-off answers mean the runtime or template is being measured, not quantization.

## Part 2: the report

The report was verified on 2 December 2026 by four independent checks against primary sources, and seventeen corrections were applied (listed at the end of `research-report.md`). What that pass could not settle, and a local session can:

- Whether multi-token prediction was active in the Ollama speed measurements. The model reports `draft_num_predict 4`. Measure with it on and off, including prompt speed, which the llama.cpp pull request says roughly halves with it on.
- Wall power under load, to replace the GPU-only electricity figure.
- Whether this build of Qwen3.8-27B writes unrequested network fetches in shell contexts, as a Cloud Security Alliance note reports from Zenity Labs. Run the agent test with outbound traffic logged.
- A comparison with the erli.xyz benchmark where the grids overlap: does task accuracy move where KL divergence moved?
- Zenity Labs' own post, which was read only through the CSA summary.

## Done means

- Raw results and `report.md` committed under `kvgrid/results/`, with the llama.cpp commit, GGUF filenames, GPU driver and power limit noted.
- A findings section in `kvgrid/README.md`: what the data shows and what it does not, with intervals. A null or opposite result is a valid outcome.
- Any further correction to `research-report.md` added to its corrections list.
- The status table in the root `README.md` updated.
- Work committed on the working branch. No pull request unless asked.
