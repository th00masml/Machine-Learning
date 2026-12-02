# Measures prompt-processing and generation speed of an Ollama model, and checks
# that a long prompt is not truncated. Usage: .\measure-ollama.ps1 [-Model qwen3.8:27b] [-Lines 1600]
param(
    [string]$Model = "qwen3.8:27b",
    [int]$Lines = 1600,
    [string]$Url = "http://localhost:11434"
)

# A random code on the first line defeats Ollama's prompt cache and doubles as a truncation check.
$body = 1..$Lines | ForEach-Object { "[{0:D6}] gateway request completed node=cedar-{1} ms={2}" -f $_, ($_ % 97), (($_ * 37) % 900) }
$code = -join (1..8 | ForEach-Object { '{0:x}' -f (Get-Random -Maximum 16) })
$doc = "SECRET CODE: $code`n" + ($body -join "`n")
$prompt = "$doc`n`nQuestion: what is the SECRET CODE given at the very top of this document? Reply with the code only."

$req = @{ model = $Model; prompt = $prompt; stream = $false; think = $false } | ConvertTo-Json
$r = Invoke-RestMethod -Uri "$Url/api/generate" -Method Post -Body $req -ContentType "application/json"
"Expected code:   $code"
"Answer:          " + $r.response.Trim()
"Prompt tokens:   " + $r.prompt_eval_count
"Prompt speed:    {0:N0} tok/s" -f ($r.prompt_eval_count / ($r.prompt_eval_duration / 1e9))

$req2 = @{ model = $Model; stream = $false; think = $false; prompt = "Write a Python function that parses log lines like '[000001] gateway request completed node=cedar-1 ms=37' into dicts. Include a docstring and three unit tests." } | ConvertTo-Json
$r2 = Invoke-RestMethod -Uri "$Url/api/generate" -Method Post -Body $req2 -ContentType "application/json"
"Generated:       " + $r2.eval_count + " tokens"
"Generation:      {0:N1} tok/s" -f ($r2.eval_count / ($r2.eval_duration / 1e9))

nvidia-smi --query-gpu=power.limit,power.draw,temperature.gpu,memory.used --format=csv
