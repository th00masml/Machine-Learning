#!/usr/bin/env python3
"""kvgrid: weight quantization x KV-cache quantization x context length.

Runs one llama-server per (model file, KV cache type, context size) cell,
asks the same procedurally generated questions in every cell, and reports
the KV-cache effect per weight quant and the interaction between the two.

Stdlib only. Needs a llama.cpp `llama-server` binary and GGUF files.

    python kvgrid.py run --server ./llama-server \
        --model q4=/models/m-Q4_K_M.gguf --model q8=/models/m-Q8_0.gguf \
        --kv f16 q8_0 q4_0 --ctx 8192 32768 65536 --out results/run1
    python kvgrid.py report results/run1

List models from lowest to highest precision. The last one is the reference
for the interaction estimate; `f16` is the reference KV type.

A KV type may be written `K:V` to quantize keys and values differently, for
example `q4_0:f16`. `--noise-check` adds a second f16 cell per model and
context, so the report shows how much two identical runs differ.
`python kvgrid.py rescore DIR` re-scores stored outputs after a scoring fix.
"""
import argparse
import json
import math
import os
import random
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

SYSTEM = ("You answer questions about the document you are given. "
          "Be exact. Reply with only the answer, no explanation.")
WORDS = ("amber basalt cedar delta ember fjord garnet harbor indigo juniper kestrel lumen "
         "marble nectar onyx pewter quartz russet sable tundra umber velvet willow xenon "
         "yarrow zephyr anchor birch cobalt dune echo flint glacier heron iris jade "
         "krypton lotus mesa nimbus opal prairie quill ridge slate thistle").split()
SERVICES = "gateway billing search ingest scheduler mailer cache auth".split()
EVENTS = ("request completed", "connection recycled", "batch flushed", "heartbeat ok",
          "queue drained", "snapshot written", "index refreshed", "retry scheduled")
TOOL_STEMS = ("invoice_lookup", "invoice_search", "shipment_lookup", "shipment_trace",
              "ticket_lookup", "ticket_search", "account_lookup", "account_audit")
PARAMS = ("ref", "id", "key", "number", "code", "handle")


# ---------------------------------------------------------------- HTTP

def http(port, path, body=None, timeout=3600):
    url = f"http://127.0.0.1:{port}{path}"
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def count_tokens(port, text):
    return len(http(port, "/tokenize", {"content": text})["tokens"])


# ---------------------------------------------------------------- documents

def filler_line(rng, i):
    return (f"[{i:06d}] {rng.choice(SERVICES)} {rng.choice(EVENTS)} "
            f"node={rng.choice(WORDS)}-{rng.randint(1, 99)} ms={rng.randint(1, 900)}")


def make_document(seed, n_questions, n_filler):
    """Return (prefix_text, questions). Deterministic in (seed, n_questions, n_filler)."""
    rng = random.Random(seed)
    pairs = rng.sample([(a, b) for a in WORDS for b in WORDS if a != b], 3 * n_questions)
    depts = [f"{a}-{b}".upper() for a, b in pairs[:n_questions]]
    assets = [f"{a}-{b}" for a, b in pairs[n_questions:2 * n_questions]]
    counters = [f"{a}_{b}" for a, b in pairs[2 * n_questions:]]

    # Tool catalog sits at the very start, like an agent system prompt.
    tools, catalog = [], ["TOOL CATALOG", ""]
    names = rng.sample([f"{s}_v{v}" for s in TOOL_STEMS for v in range(1, 5)], n_questions)
    for dept, name in zip(depts, names):
        param = rng.choice(PARAMS)
        tools.append({"dept": dept, "name": name, "param": param})
        catalog.append(f"- tool `{name}`: for requests from department {dept}. "
                       f"Takes one integer argument named `{param}`.")

    special = []  # (relative position 0..1, line)
    serials = {}
    for k, asset in enumerate(assets):
        serials[asset] = f"{rng.getrandbits(32):08x}"
        pos = (k + rng.random()) / n_questions
        special.append((pos, f"REGISTRY asset {asset} has serial {serials[asset]}"))
    finals = {}
    for counter in counters:
        for pos in sorted(rng.random() for _ in range(3)):
            finals[counter] = rng.randint(1000, 9999)
            special.append((pos, f"LEDGER counter {counter} is now {finals[counter]}"))

    lines = [filler_line(rng, i) for i in range(n_filler)]
    for pos, line in sorted(special, reverse=True):
        lines.insert(int(pos * n_filler), line)
    prefix = "\n".join(catalog) + "\n\nDOCUMENT\n\n" + "\n".join(lines) + "\n\n"

    questions = []
    for asset in assets:
        questions.append({"task": "needle", "gold": serials[asset],
                          "q": f"What is the serial of asset {asset}? Reply with the serial only."})
    for counter in counters:
        questions.append({"task": "state", "gold": str(finals[counter]),
                          "q": f"What is the most recent value of counter {counter}? "
                               "Reply with the number only."})
    for tool in tools:
        record = rng.randint(10000, 99999)
        questions.append({"task": "tool", "gold": {"tool": tool["name"], "param": tool["param"],
                                                    "value": record, "catalog": names},
                          "q": f"A request arrives from department {tool['dept']} about record "
                               f"{record}. Using the tool catalog, reply with only a JSON object "
                               'of the form {"tool": "<name>", "arguments": {"<argument>": <value>}}.'})
    for i, q in enumerate(questions):
        q["qid"] = f"{q['task']}{i:03d}"
    return prefix, questions


def load_or_build_doc(port, out, ctx, doc_idx, n_questions, margin):
    """Docs are built once per (ctx, doc) and reused so every cell sees identical prompts."""
    path = out / "docs" / f"ctx{ctx}_doc{doc_idx}.json"
    if path.exists():
        doc = json.loads(path.read_text())
        stored = (doc.get("n_questions", n_questions), doc.get("margin", margin))
        if stored != (n_questions, margin):
            raise SystemExit(f"{path} was built with questions/margin {stored}, not {(n_questions, margin)}. "
                             "Use the same settings or a new --out directory.")
        return doc
    # Planted content depends on the document index alone, so the same assets, counters,
    # tools and questions appear at every context size and only the filler grows.
    seed, target = 7919 + doc_idx, ctx - margin
    per_line = count_tokens(port, "\n".join(filler_line(random.Random(0), i) for i in range(200))) / 200
    base = count_tokens(port, make_document(seed, n_questions, 0)[0])
    n_filler = max(0, int((target - base) / per_line))
    for _ in range(6):
        prefix, questions = make_document(seed, n_questions, n_filler)
        tokens = count_tokens(port, prefix)
        if target - 150 <= tokens <= target:
            break
        n_filler = max(0, n_filler + int((target - 75 - tokens) / per_line))
    for _ in range(40):  # never store a document that overflows the context
        if tokens <= target or n_filler == 0:
            break
        n_filler = max(0, n_filler - int((tokens - target) / per_line) - 2)
        prefix, questions = make_document(seed, n_questions, n_filler)
        tokens = count_tokens(port, prefix)
    doc = {"ctx": ctx, "doc": doc_idx, "prefix": prefix, "prefix_tokens": tokens, "questions": questions,
           "n_questions": n_questions, "margin": margin}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc))
    return doc


# ---------------------------------------------------------------- scoring

def score(task, gold, output):
    text = re.sub(r"<think>.*?</think>", "", output, flags=re.S).strip()
    if task == "needle":
        return {"correct": gold.lower() in text.lower()}
    if task == "state":
        found = re.search(r"\d+", text.replace(",", ""))
        return {"correct": bool(found) and found.group() == gold}
    result = {"correct": False, "valid_json": False, "in_catalog": False, "right_tool": False,
              "right_param": False, "right_value": False, "value_as_string": False,
              "trailing_text": False}
    start = text.find("{")
    try:
        # Decode the first JSON value only: text after it must not spoil a well-formed call.
        obj, end = json.JSONDecoder().raw_decode(text[start:]) if start >= 0 else (None, 0)
    except json.JSONDecodeError:
        obj, end = None, 0
    if not isinstance(obj, dict) or not isinstance(obj.get("arguments"), dict):
        return result
    result["valid_json"] = True
    result["trailing_text"] = bool(text[start + end:].strip().strip("`").strip())
    result["in_catalog"] = obj.get("tool") in gold["catalog"]
    result["right_tool"] = obj.get("tool") == gold["tool"]
    result["right_param"] = list(obj["arguments"].keys()) == [gold["param"]]
    value = next(iter(obj["arguments"].values()), None)
    # The catalog asks for an integer. Small models often quote it ("12345"), mostly for argument names
    # that sound like text (`ref`, `code`). That is counted as right and flagged, because marking it wrong
    # makes typing habits, not the cache, drive the result.
    result["value_as_string"] = isinstance(value, str)
    result["right_value"] = not isinstance(value, bool) and str(value).strip() == str(gold["value"])
    result["correct"] = result["right_tool"] and result["right_param"] and result["right_value"]
    return result


# ---------------------------------------------------------------- running

def kv_types(label):
    """A KV label is a llama.cpp cache type, `K:V` for different key and value types, or `f16-repeat`."""
    if label == "f16-repeat":
        return "f16", "f16"
    if ":" in label:
        k, v = label.split(":", 1)
        return k, v
    return label, label


def file_label(label):
    return label.replace(":", "_")


def port_in_use(port):
    try:
        socket.create_connection(("127.0.0.1", port), timeout=1).close()
        return True
    except OSError:
        return False


def stop(proc):
    proc.terminate()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def start_server(args, model_path, kv, ctx, log_path):
    """Return (process, None) for a server confirmed to be ours, or (None, reason)."""
    if port_in_use(args.port):
        # An older server here would answer for the new cell and its results would be mislabelled.
        raise SystemExit(f"Port {args.port} is already in use, probably by a llama-server left from an "
                         "interrupted run. Stop it or pass another --port.")
    ktype, vtype = kv_types(kv)
    cmd = [args.server, "-m", model_path, "-c", str(ctx), "-np", "1", "-fa", "on",
           "-ctk", ktype, "-ctv", vtype, "--jinja", "-rea", "off", "-ngl", str(args.ngl),
           "--port", str(args.port), "--no-webui"]
    if args.threads:
        cmd += ["-t", str(args.threads)]
    log = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    deadline = time.time() + args.load_timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            return None, "server exited while loading (out of memory?)"
        try:
            if http(args.port, "/health", timeout=5).get("status") == "ok":
                break
        except (urllib.error.URLError, ConnectionError, OSError):
            pass
        time.sleep(1)
    else:
        stop(proc)
        return None, "server did not become ready in time"
    if proc.poll() is not None:
        return None, "server exited right after loading"
    try:
        props = http(args.port, "/props", timeout=30)
    except (urllib.error.URLError, ConnectionError, OSError, ValueError):
        props = {}
    n_ctx = (props.get("default_generation_settings") or {}).get("n_ctx")
    served = props.get("model_path")
    if isinstance(n_ctx, int) and abs(n_ctx - ctx) > 512:
        stop(proc)
        return None, f"server reports context {n_ctx}, asked for {ctx}"
    if served and os.path.basename(served) != os.path.basename(model_path):
        stop(proc)
        return None, f"server reports model {served}, asked for {model_path}"
    return proc, None


def run_cell(args, out, name, model_path, kv, ctx):
    stem = f"{name}__{file_label(kv)}__{ctx}"
    cell_path = out / "cells" / f"{stem}.jsonl"
    failed_path = out / "cells" / f"{stem}.failed"
    if cell_path.exists():
        print(f"skip  {name} kv={kv} ctx={ctx} (done)", flush=True)
        return
    cell_path.parent.mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(exist_ok=True)
    proc, reason = start_server(args, model_path, kv, ctx, out / "logs" / f"{stem}.log")
    if proc is None:
        print(f"FAIL  {name} kv={kv} ctx={ctx}: {reason}", flush=True)
        failed_path.write_text(reason + "\n")
        return
    rows, started = [], time.time()
    try:
        for d in range(args.docs):
            doc = load_or_build_doc(args.port, out, ctx, d, args.questions, args.margin)
            for q in doc["questions"]:
                reply = http(args.port, "/v1/chat/completions", {
                    "messages": [{"role": "system", "content": SYSTEM},
                                 {"role": "user", "content": doc["prefix"] + "QUESTION: " + q["q"]}],
                    "temperature": 0, "seed": 1, "max_tokens": args.max_tokens,
                    "cache_prompt": True, "chat_template_kwargs": {"enable_thinking": False}})
                choice = reply["choices"][0]
                output = choice["message"].get("content") or ""
                timings = reply.get("timings", {})
                rows.append({"model": name, "kv": kv, "ctx": ctx, "doc": d, "qid": f"d{d}-{q['qid']}",
                             "task": q["task"], "output": output,
                             "finish_reason": choice.get("finish_reason"),
                             "reasoning_chars": len(choice["message"].get("reasoning_content") or ""),
                             "prompt_tokens": reply.get("usage", {}).get("prompt_tokens"),
                             "prompt_tps": timings.get("prompt_per_second"),
                             "prompt_n": timings.get("prompt_n"),
                             "gen_tps": timings.get("predicted_per_second"),
                             **score(q["task"], q["gold"], output)})
    finally:
        stop(proc)
    tmp = cell_path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tmp.rename(cell_path)
    failed_path.unlink(missing_ok=True)
    acc = sum(r["correct"] for r in rows) / len(rows)
    print(f"done  {name} kv={kv} ctx={ctx}: acc={acc:.3f} n={len(rows)} "
          f"{time.time() - started:.0f}s", flush=True)


def cmd_run(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    models = [m.split("=", 1) for m in args.model]
    kvs = list(args.kv)
    if args.noise_check and "f16-repeat" not in kvs:
        kvs.insert(kvs.index("f16") + 1 if "f16" in kvs else 0, "f16-repeat")
    config_path = out / "config.json"
    ctxs, docs = sorted(set(args.ctx)), args.docs
    if config_path.exists():
        old = json.loads(config_path.read_text())
        same = ([m[0] for m in old["models"]] == [m[0] for m in models]
                and old["questions"] == args.questions and old.get("margin", args.margin) == args.margin)
        if not same:
            # A different model list would silently change the reference model and the sign of the interaction.
            raise SystemExit(f"{config_path} describes a different run (models, --questions or --margin). "
                             "Repeat the original settings or use a new --out directory.")
        kvs = old["kv"] + [kv for kv in kvs if kv not in old["kv"]]
        ctxs, docs = sorted(set(old["ctx"]) | set(ctxs)), max(old["docs"], docs)
    config_path.write_text(json.dumps(
        {"models": models, "kv": kvs, "ctx": ctxs, "docs": docs, "questions": args.questions,
         "margin": args.margin, "ngl": args.ngl}, indent=1))
    for ctx in sorted(set(args.ctx)):  # smallest contexts first so partial runs are still usable
        for name, path in models:
            for kv in kvs:
                run_cell(args, out, name, path, kv, ctx)


def cmd_rescore(args):
    """Apply the current scoring rules to stored outputs. Gold answers come from the stored documents."""
    out = Path(args.out)
    gold = {}
    for path in (out / "docs").glob("*.json"):
        doc = json.loads(path.read_text())
        for q in doc["questions"]:
            gold[(doc["ctx"], f"d{doc['doc']}-{q['qid']}")] = q["gold"]
    changed = 0
    for path in sorted((out / "cells").glob("*.jsonl")):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in rows:
            new = score(row["task"], gold[(row["ctx"], row["qid"])], row["output"])
            changed += new["correct"] != row["correct"]
            row.update(new)
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"rescored {out}: {changed} answers changed between right and wrong")


# ---------------------------------------------------------------- report

def wilson(k, n):
    if n == 0:
        return (0.0, 0.0)
    z, p = 1.96, k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


def by_document(rng, diff):
    """95% interval for the mean of per-question values, resampling documents (qid is `d<doc>-...`)."""
    groups = {}
    for qid, value in diff.items():
        groups.setdefault(qid.split("-", 1)[0], []).append(value)
    docs = list(groups.values())
    if len(docs) < 2:
        return "one document, no interval"
    boots = []
    for _ in range(2000):
        picked = [v for g in rng.choices(docs, k=len(docs)) for v in g]
        boots.append(sum(picked) / len(picked))
    boots.sort()
    note = f" ({len(docs)} docs, unreliable)" if len(docs) < 8 else ""
    return f"{boots[50]:+.3f} to {boots[1949]:+.3f}{note}"


def norm(text):
    return " ".join(re.sub(r"<think>.*?</think>", "", text, flags=re.S).split())


def cmd_report(args):
    out = Path(args.out)
    config = json.loads((out / "config.json").read_text())
    models = [m[0] for m in config["models"]]
    cells = {}
    for path in sorted((out / "cells").glob("*.jsonl")):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if rows:
            cells[(rows[0]["model"], rows[0]["kv"], rows[0]["ctx"])] = {r["qid"]: r for r in rows}
    ctxs = sorted({k[2] for k in cells})
    kvs = [kv for kv in config["kv"] if any(k[1] == kv for k in cells)]
    L = ["# kvgrid report", "",
         f"Models (low to high precision): {', '.join(models)}. KV types: {', '.join(kvs)}. "
         f"Reference KV type: f16. Reference model: {models[-1]}.", ""]

    L += ["## Accuracy", "", "Share of questions answered exactly right, with 95% Wilson interval.", "",
          "| ctx | model | kv | n | all | needle | state | tool |", "|---|---|---|---|---|---|---|---|"]
    for ctx in ctxs:
        for m in models:
            for kv in kvs:
                rows = list(cells.get((m, kv, ctx), {}).values())
                if not rows:
                    continue
                parts = []
                for task in (None, "needle", "state", "tool"):
                    sub = [r for r in rows if task in (None, r["task"])]
                    k = sum(r["correct"] for r in sub)
                    lo, hi = wilson(k, len(sub))
                    parts.append(f"{k / len(sub):.2f} ({lo:.2f}-{hi:.2f})")
                L.append(f"| {ctx} | {m} | {kv} | {len(rows)} | " + " | ".join(parts) + " |")

    L += ["", "## KV-cache effect within each weight quant", "",
          "Same questions, same weights, quantized KV cache against f16 KV cache. "
          "`lost` = right with f16 and wrong here, `gained` = the reverse. The p-value is an exact McNemar "
          "test that treats questions as independent, which they are not: all questions on a document share "
          "one cached context, so it overstates certainty. The interval resamples whole documents and is the "
          "one to trust; with fewer than about eight documents it is itself unreliable. "
          "`same output` is the share of answers identical to the f16 run. A `f16-repeat` row is a second "
          "identical f16 run: its lost, gained and same-output figures are the noise floor for every other row.", "",
          "| ctx | model | kv | delta acc | 95% interval (by document) | lost | gained | p | same output |",
          "|---|---|---|---|---|---|---|---|---|"]
    deltas = {}
    rng = random.Random(0)
    for ctx in ctxs:
        for m in models:
            ref = cells.get((m, "f16", ctx))
            for kv in kvs:
                test = cells.get((m, kv, ctx))
                if kv == "f16" or not ref or not test:
                    continue
                qids = sorted(set(ref) & set(test))
                diff = {q: int(test[q]["correct"]) - int(ref[q]["correct"]) for q in qids}
                deltas[(m, kv, ctx)] = diff
                b = sum(d == -1 for d in diff.values())
                c = sum(d == 1 for d in diff.values())
                same = sum(norm(test[q]["output"]) == norm(ref[q]["output"]) for q in qids) / len(qids)
                L.append(f"| {ctx} | {m} | {kv} | {sum(diff.values()) / len(qids):+.3f} | "
                         f"{by_document(rng, diff)} | {b} | {c} | {mcnemar(b, c):.3f} | {same:.2f} |")

    L += ["", "## Interaction: does low-bit weight quantization make KV quantization worse?", "",
          f"Difference between the KV effect on each model and the KV effect on {models[-1]}. "
          "Negative means the lower-precision weights lose more from the same KV quantization. "
          "95% interval from a paired bootstrap that resamples whole documents (2000 resamples).", "",
          "| ctx | kv | model | interaction | 95% interval (by document) |", "|---|---|---|---|---|"]
    for ctx in ctxs:
        for kv in kvs:
            hi = deltas.get((models[-1], kv, ctx))
            for m in models[:-1]:
                lo = deltas.get((m, kv, ctx))
                if not hi or not lo:
                    continue
                qids = sorted(set(hi) & set(lo))
                dd = {q: lo[q] - hi[q] for q in qids}
                L.append(f"| {ctx} | {kv} | {m} | {sum(dd.values()) / len(dd):+.3f} | {by_document(rng, dd)} |")

    L += ["", "## Tool-call error channels", "",
          "Share of tool questions. `not in catalog` is a hallucinated tool name.", "",
          "| ctx | model | kv | invalid JSON | not in catalog | wrong tool | wrong argument name | wrong value |",
          "|---|---|---|---|---|---|---|---|"]
    for ctx in ctxs:
        for m in models:
            for kv in kvs:
                rows = [r for r in cells.get((m, kv, ctx), {}).values() if r["task"] == "tool"]
                if not rows:
                    continue
                n = len(rows)
                valid = [r for r in rows if r["valid_json"]]
                L.append(f"| {ctx} | {m} | {kv} | {1 - len(valid) / n:.2f} | "
                         f"{sum(not r['in_catalog'] for r in valid) / n:.2f} | "
                         f"{sum(r['in_catalog'] and not r['right_tool'] for r in valid) / n:.2f} | "
                         f"{sum(r['right_tool'] and not r['right_param'] for r in valid) / n:.2f} | "
                         f"{sum(r['right_tool'] and r['right_param'] and not r['correct'] for r in valid) / n:.2f} |")

    L += ["", "## Output health", "", "Share of all answers. A cell with many empty or cut-off answers is "
          "measuring the runtime or the template, not quantization.", "",
          "| ctx | model | kv | empty | stopped at token limit | had reasoning text | tool call with trailing text "
          "| tool value quoted as string |", "|---|---|---|---|---|---|---|---|"]
    for ctx in ctxs:
        for m in models:
            for kv in kvs:
                rows = list(cells.get((m, kv, ctx), {}).values())
                if not rows:
                    continue
                n = len(rows)
                L.append(f"| {ctx} | {m} | {kv} | {sum(not norm(r['output']) for r in rows) / n:.2f} | "
                         f"{sum(r.get('finish_reason') == 'length' for r in rows) / n:.2f} | "
                         f"{sum(bool(r.get('reasoning_chars')) for r in rows) / n:.2f} | "
                         f"{sum(bool(r.get('trailing_text')) for r in rows) / n:.2f} | "
                         f"{sum(bool(r.get('value_as_string')) for r in rows) / n:.2f} |")

    L += ["", "## Speed", "", "Prompt speed is taken from the first question of each document, "
          "the only one that processes the whole context.", "",
          "| ctx | model | kv | prompt tok/s | generation tok/s |", "|---|---|---|---|---|"]
    for ctx in ctxs:
        for m in models:
            for kv in kvs:
                rows = list(cells.get((m, kv, ctx), {}).values())
                cold = [r["prompt_tps"] for r in rows if r.get("prompt_n") and r["prompt_n"] > ctx / 2]
                gen = [r["gen_tps"] for r in rows if r.get("gen_tps")]
                if rows and cold and gen:
                    L.append(f"| {ctx} | {m} | {kv} | {sum(cold) / len(cold):.0f} | {sum(gen) / len(gen):.1f} |")

    failed = sorted(p.stem for p in (out / "cells").glob("*.failed") if not p.with_suffix(".jsonl").exists())
    if failed:
        L += ["", "## Cells that did not start", "", ", ".join(failed)]
    text = "\n".join(L) + "\n"
    (out / "report.md").write_text(text)
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run")
    run.add_argument("--server", required=True, help="path to llama-server")
    run.add_argument("--model", action="append", required=True, metavar="NAME=PATH",
                     help="repeatable, lowest precision first")
    run.add_argument("--kv", nargs="+", default=["f16", "q8_0", "q4_0"])
    run.add_argument("--ctx", nargs="+", type=int, default=[8192, 32768, 65536])
    run.add_argument("--docs", type=int, default=8, help="documents per context size; intervals resample these")
    run.add_argument("--questions", type=int, default=10, help="questions per task per document")
    run.add_argument("--margin", type=int, default=700, help="tokens kept free for question and answer")
    run.add_argument("--max-tokens", type=int, default=96)
    run.add_argument("--ngl", type=int, default=99, help="layers on GPU; lower it to let big cells spill to RAM")
    run.add_argument("--threads", type=int, default=0)
    run.add_argument("--port", type=int, default=8791)
    run.add_argument("--load-timeout", type=int, default=900)
    run.add_argument("--out", required=True)
    run.add_argument("--noise-check", action="store_true",
                     help="add a second identical f16 cell per model and context as a noise floor")
    run.set_defaults(func=cmd_run)
    res = sub.add_parser("rescore")
    res.add_argument("out")
    res.set_defaults(func=cmd_rescore)
    rep = sub.add_parser("report")
    rep.add_argument("out")
    rep.set_defaults(func=cmd_report)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
