#!/usr/bin/env python3
"""Per-episode record of a run directory: success, LLM calls, input / output tokens, the call at which each chunk was
triggered and the chunk exits.  Writes <run_dir>/RECORD.md and <run_dir>/RECORD.csv.

    python3 scripts/summarize.py runs/<name> [runs/<name> ...]
"""
import csv, glob, json, os, re, sys

ORDER = ["libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_spatial_task", "libero_spatial_swap", "libero_object_task",
         "libero_object_swap", "libero_goal_task", "libero_goal_swap", "libero_10_task", "libero_10_swap"]


def episode_key(d):
    """sort key of an episode directory <suite>_t<task>_s<seed>: suite order, then task index."""
    b = os.path.basename(d); s, rest = b.rsplit("_t", 1)
    return (ORDER.index(s) if s in ORDER else 99, int(rest.split("_")[0]))


def record(d):
    """one row of the record, read from the logs of an episode directory."""
    episode = os.path.basename(d); c = glob.glob(d + "/codex_*.txt"); t = glob.glob(d + "/transcript_*.json")
    turn, chunk_at, exits = 0, [], []
    if c:
        for line in open(c[0]):
            m = re.match(r"\[agent\] === turn (\d+)/", line)
            if m: turn = int(m.group(1)); continue
            if re.match(r"\[tool<-\] (approach|verify_and_finish)\b", line): chunk_at.append(turn)
    if os.path.exists(d + "/chunkact_log.jsonl"):
        for l in open(d + "/chunkact_log.jsonl"):
            try: exits.append(json.loads(l).get("exit"))
            except Exception: pass
    try: term = any(s.get("terminated") for s in json.load(open(d + "/states.json"))["steps"])
    except Exception: term = False
    calls = tin = tout = None; status = "running"
    if t:
        r = json.load(open(t[0])); st = r.get("stats") or {}
        calls, tin, tout = st.get("turns_used"), st.get("total_input_tokens"), st.get("total_output_tokens"); status = "done"
    else:
        m = None
        for line in open(d + "/console.log") if os.path.exists(d + "/console.log") else []:
            mm = re.search(r"\[usage\] in=(\d+) cached=\d+ out=(\d+)", line)
            if mm: m = mm
        if m: tin, tout = int(m.group(1)), int(m.group(2))
        calls = turn
    return {"episode": episode, "status": status, "success": int(bool(term)), "llm_calls": calls, "input_tokens": tin, "output_tokens": tout,
            "chunk_at": " ".join(map(str, chunk_at)) or "-", "n_chunk_calls": len(chunk_at), "exits": " > ".join(x or "?" for x in exits) or "-"}


for run in sys.argv[1:]:
    run = run.rstrip("/")
    rows = [record(d) for d in sorted((d for d in glob.glob(f"{run}/*_s[0-9]*") if os.path.isdir(d) and re.fullmatch(r".*_t\d+_s\d+", os.path.basename(d))), key=episode_key)]
    if not rows: print(run, "no episodes"); continue
    with open(f"{run}/RECORD.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    done = [r for r in rows if r["status"] == "done"]
    ok = sum(r["success"] for r in done); ti = sum(r["input_tokens"] or 0 for r in done); to = sum(r["output_tokens"] or 0 for r in done)
    lines = [f"# {os.path.basename(run)}: per-episode record", "", f"done {len(done)}/{len(rows)} episodes, success {ok}/{len(done)}, LLM calls total {sum(r['llm_calls'] or 0 for r in done)}, "
             f"input tokens {ti/1e6:.2f}M, output tokens {to/1e3:.1f}k", "",
             "| episode | success | LLM calls | input tokens | output tokens | chunk triggered at call # | chunk exits |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['episode']} | {'yes' if r['success'] else ('no' if r['status']=='done' else 'running')} | {r['llm_calls']} | {r['input_tokens']} | {r['output_tokens']} | {r['chunk_at']} | {r['exits']} |")
    open(f"{run}/RECORD.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
