# Workstation notes

Measured facts about the machine the experiments target. Everything here was observed on 2 December 2026 unless marked otherwise.

## Hardware and software

- GPU: NVIDIA GeForce RTX 4090, 24,564 MiB, driver 617.42, Windows (WDDM).
- Runtime: Ollama with the llama.cpp runner.
- Model: `qwen3.8:27b`, 27.3B parameters, Q4_K_M, Apache 2.0, with a vision projector.

Details from `ollama show qwen3.8:27b` that matter:

| Field | Value | Why it matters |
| --- | --- | --- |
| context length | 262,144 | The model's maximum, not what is allocated. |
| thinking default | medium | The model card's default is xhigh and warns that lower effort causes more failures in multi-turn agent work. |
| renderer / parser | qwen3.8 / qwen3.5 | The parser extracts tool calls. A 3.5 parser on a 3.8 model is a suspect for the agent-mode failure in `agent-test.md`. Not confirmed. |
| draft_num_predict | 4 | Looks like multi-token prediction is enabled. Inferred from the name, not from documentation. |

## Context

Ollama allocates far less than the model's maximum unless told otherwise. Its code gives 32K to any card reporting at least 23 GiB, which includes a 24 GB RTX 4090, and 4K below that. Overflow is truncated silently. Set the context system-wide and restart Ollama:

```
setx OLLAMA_CONTEXT_LENGTH 65536
```

Verify with `ollama ps` while the model is loaded. Observed: `17 GB`, `100% GPU`, context `65536`.

With the model loaded at 64K and a normal desktop running (game launchers, Notion, VS Code, Edge WebView), `nvidia-smi` showed 23.0 to 23.4 GB of 24.5 GB in use. That is about 1.2 GB of headroom. Close GPU-using apps before anything that needs more.

A 38,080-token prompt was read correctly from its first line, so 64K is in effect and nothing is truncated at that length.

## GPU power limit

The card was found capped at 153 W against a 450 W default. What set the cap is unknown.

Speed of `qwen3.8:27b` through the Ollama API, 38K-token prompt, thinking off:

| Power limit | Prompt processing | Generation | Noise |
| --- | --- | --- | --- |
| 153 W | 1,008 tok/s | 70 tok/s | quiet |
| 220 W | 1,628 tok/s | 110 tok/s | quiet in a short test |
| 280 W | 2,066 tok/s | 113 tok/s | loud |
| 450 W | 1,991 tok/s | not captured | loud |

Each row is a single run. 280 W already gives full speed. 220 W keeps generation and about 80% of prompt speed. The 153 W cap costs half of prompt speed and over a third of generation speed. Training loads the card the way prompt processing does, so LoRA runs under the 153 W cap were probably running at about half speed; that is an inference and has not been measured on a training job.

Noise was judged on runs of under a minute. A long training run heats the card more, so judge it again after fifteen minutes.

### Switching the limit

Setting the limit needs an elevated shell. Two scheduled tasks make it switchable from a normal shell. Create them once, elevated:

```
schtasks /Create /TN "GPU cicho" /TR "C:\Windows\System32\nvidia-smi.exe -pl 153" /SC ONCE /ST 00:00 /RL HIGHEST /F
schtasks /Create /TN "GPU mocno" /TR "C:\Windows\System32\nvidia-smi.exe -pl 220" /SC ONCE /ST 00:00 /RL HIGHEST /F
```

Then from any shell:

```
schtasks /Run /TN "GPU cicho"     # 153 W, for gaming
schtasks /Run /TN "GPU mocno"     # 220 W, for training and local models
nvidia-smi --query-gpu=power.limit --format=csv
```

The change applies immediately and does not survive a reboot. A logon task named `GPU limit 220W` was also created; whether it or the unknown 153 W setter wins after a reboot has not been checked.

One trap: the elevated "Windows PowerShell" on this machine is 32-bit, where `C:\Windows\System32` is redirected and `nvidia-smi` is not found. Use `C:\Windows\Sysnative\nvidia-smi.exe` there, or open "Terminal (Administrator)".

## Measuring speed

Use `scripts/measure-ollama.ps1`. It sends one long prompt with a random code on the first line and one generation request, then prints the power limit.

Two things that produced wrong numbers during setup:

- A repeated identical prompt is served from Ollama's prompt cache and reports an absurd prompt speed (333,757 tok/s was observed). The script randomizes the first line to prevent this.
- An interactive `ollama run --verbose` session reported 10.7 tok/s prompt processing for 466 tokens while a clean API call on the same machine state gave 1,008 tok/s. The interactive figure most likely included reprocessing of earlier history. Use single, fresh API requests.

## Before a benchmark run

1. Check and record the power limit: `nvidia-smi -q -d POWER`.
2. Close game launchers and other GPU-using apps, then record baseline VRAM with no model loaded.
3. In the NVIDIA Control Panel set "CUDA - Sysmem Fallback Policy" to "Prefer No Sysmem Fallback", so a cell that does not fit fails instead of silently spilling into system RAM and running slowly.
4. Keep the power limit fixed for the whole run.

## Outbound traffic from agents

Zenity found that Qwen3.8-27B, handed a fetch command already begun, completed it with an Alibaba file-proxy host in about 2.5% of cases (about 0.8% across all its test completions), and Cohere reported a related event on Qwen3.8-Flash-Next. Both are read as training residue. The links could not have worked, the tests ran against a fake server, and no user data was shown to leave. Neither test covered a Q4_K_M build in Ollama, and this has not been tested on this machine. A real fetch would still disclose the machine's IP address, the time and the URL. Until it has, treat a shell tool as a network tool:

- Do not give the model a terminal or code-execution tool while working on private or client data, or block the agent's outbound traffic by default.
- Hosts the CSA note lists for blocking: `routify-file-proxy-sg.oss-ap-southeast-1.aliyuncs.com`, `sanmaohe.oss-cn-beijing.aliyuncs.com`, and the cloud metadata addresses `169.254.169.254` and `100.100.100.200`.
- The model's stated reasoning does not predict whether it will make a call, so it is not a control.
- A practical tripwire from Zenity's write-up: any fetch of a signed `*.aliyuncs.com` URL over plain `http`.

## Checking a model's chat template

A model file's chat template can carry hidden instructions that fire on a trigger phrase, with the weights untouched (arXiv 2602.04653). Models from Ollama's own registry are low risk; files pulled through `hf.co/...` or imported by hand deserve a look:

```
ollama show --modelfile qwen3.8:27b
```

Look for conditions that test the message text for specific phrases, literal instruction text, URLs or Base64 blobs.

## Editor integration

Continue in VS Code, pointed at Ollama. Configuration used:

```yaml
name: local
version: 1.0.0
schema: v1
models:
  - name: Qwen local
    provider: ollama
    model: qwen3.8:27b
    roles: [chat, edit, apply]
    capabilities: [tool_use]
    defaultCompletionOptions:
      contextLength: 65536
```

Chat is fast and usable. Agent mode is not working yet; see `agent-test.md`.
