# Validation protocol

What to do in a local session on the RTX 4090 workstation. Two parts: run the quantization experiment on a 27B model, then re-check the research report. Treat everything in `research-report.md` as a hypothesis.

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
   - test K-only and V-only quantization. This needs a small change to `kvgrid.py`, which currently sets `-ctk` and `-ctv` to the same type.
9. Use at least 3 documents and 10 questions per task per cell. If an effect is borderline, raise `--docs`.

## Part 2: the report

Verify the claims the report rests on, reading full papers where it used abstracts.

- The three quantization papers (arXiv 2607.27275, 2611.26157, 2609.32042) and the Hugging Face post on Q4_K_M against Q5_K_M. Do the full texts support what the report says about them?
- Numbers the report marks as low confidence: Terminal-Bench 4.0 for the 27B, the enthusiast speed and VRAM tables, used-GPU prices, OpenRouter pricing.
- The claim that nobody has published a weight and KV quantization cross at long context. Search properly. If prior work exists, cite it and compare.
- Replace borrowed numbers with measured ones where this machine can produce them: decode and prompt speed for the 27B, VRAM at 64K with f16 KV, Ollama's default context on this card.

Two findings from the workstation already bear on the report and should be folded in:

- The report cites 64K with f16 KV fitting in 23.05 GB. On Windows with a normal desktop the card sat at 23.0 to 23.4 GB of 24.5 GB with the model loaded, so the margin is close to nothing.
- Measured generation through Ollama was 110 to 113 tok/s at 220 W and above, well over the 57 to 68 tok/s the report quotes, and prompt processing reached about 2,000 tok/s against the quoted 1,250.

## Done means

- Raw results and `report.md` committed under `kvgrid/results/`, with the llama.cpp commit, GGUF filenames, GPU driver and power limit noted.
- A findings section in `kvgrid/README.md`: what the data shows and what it does not, with intervals. A null or opposite result is a valid outcome.
- `research-report.md` corrected wherever a claim did not survive, with each correction noted.
- The status table in the root `README.md` updated.
- Work committed on the working branch. No pull request unless asked.
