# Coding-agent test

A small task for checking whether a local model can work as a coding agent, meaning several correct tool calls in a row across more than one file. Benchmarks do not answer this for a specific model, quant, runtime and editor combination. This does, in a few minutes.

## The project

`agent-test/` holds three files that depend on each other:

- `pricing.py` defines `calc(price, qty, vat=0.23)`.
- `orders.py` imports `calc` and uses it in `order_total` and `describe`.
- `test_pricing.py` has four tests covering both.

Copy the folder somewhere, run `git init`, commit, and confirm `python -m pytest -q` reports `4 passed`.

## The task

Give this to the agent, unchanged:

```
Rename the function `calc` in pricing.py to `gross_total` and update every place that uses it.
Add a parameter `discount` (a fraction from 0 to 1, default 0) that is applied to the net amount before VAT.
Raise ValueError if discount is outside 0..1.
In orders.py, make order_total read an optional "discount" key from each line and pass it through.
Update the existing tests and add two new ones: one for a 10% discount and one for an invalid discount.
Then run the tests and fix anything that fails.
```

## Scoring

```
python -m pytest -q                          # expect 6 passed
Select-String -Path *.py -Pattern "calc\("   # expect no output
git diff --stat                              # expect all three files changed
```

Reference value: `gross_total(100, 2, discount=0.1)` is `221.4`.

Also note, while it runs: whether the agent read all three files before editing, how many tool calls failed, and whether it ran the tests itself. Retries are a better measure than whether it got there in the end.

Reset between attempts with `git checkout . ; git clean -fd`. Sampling is at temperature 1, so run it more than once.

## Result so far

One attempt, 2 December 2026: Continue in agent mode, Ollama, `qwen3.8:27b` Q4_K_M, thinking at Ollama's default (medium), 64K context.

The agent changed `pricing.py` and stopped. `orders.py` and the tests still called `calc`, so the test module failed to import. Every tool call shown in the Continue chat was marked failed. The error on `read_file`:

```
read_file failed because the arguments were invalid, with the following message:
Cannot read properties of undefined (reading 'trim')
```

That means the tool was called without the file path argument it requires. The model chose the right tool and the argument was missing or arrived under a different name. Since `pricing.py` did change, at least one edit was applied by some path.

This is a tool-call plumbing failure, not evidence that the model cannot do the task. One lead: `ollama show qwen3.8:27b` reports renderer `qwen3.8` with parser `qwen3.5`, and an open, disputed Ollama issue (14493) describes the Qwen 3.5 parser expecting a different tool-call format from the one the model was trained to emit. That issue is about Qwen 3.5 and may not apply here.

## Isolating the cause

Ask Ollama directly for a tool call, bypassing the editor:

```powershell
$tools = @(@{ type = "function"; function = @{ name = "read_file"; description = "Read a file from the workspace"; parameters = @{ type = "object"; required = @("filepath"); properties = @{ filepath = @{ type = "string"; description = "Path of the file to read, relative to the workspace root" } } } } })
$body = @{ model = "qwen3.8:27b"; stream = $false; messages = @(@{ role = "user"; content = "Read the file pricing.py" }); tools = $tools } | ConvertTo-Json -Depth 10
$r = Invoke-RestMethod -Uri http://localhost:11434/api/chat -Method Post -Body $body -ContentType "application/json"
$r.message | ConvertTo-Json -Depth 10
```

| What comes back | Meaning |
| --- | --- |
| `tool_calls` with `arguments` containing `filepath: "pricing.py"` | Ollama and the model are fine. The argument is lost in the editor extension. |
| `tool_calls` with empty `arguments` or a different key such as `path` | The Ollama parser or the model is at fault. |
| No `tool_calls`, the call appears as text in `content` | The parser does not recognise the format the model emits. |

This test has not been run yet.

## Things to try

1. Repeat the attempt unchanged, to see whether the failure is consistent.
2. Turn on "System Message tools" in Continue. The extension then describes the tools and parses the calls itself, bypassing Ollama's parser.
3. Run the same task with a different agent on the same model, for example `ollama launch claude`. If it passes there, the editor extension is the problem.
4. Raise thinking to xhigh and compare.
5. Log outbound connections during the run. A Cloud Security Alliance note reports this model writing unrequested network fetches in shell contexts; see `machine-setup.md`.
6. Only then try a higher weight quant. The published evidence does not point at Q4_K_M as the problem for this model.
