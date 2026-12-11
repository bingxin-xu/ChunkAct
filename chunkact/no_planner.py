#!/usr/bin/env python3
"""ChunkAct without a planner: the LLM is replaced by SAM3 text grounding and a fixed retry policy, so an episode makes
zero LLM requests.  The chunk tools (chunkact/executor.py) are the same as in the planner runs.

Loop: ground the object of the next sub-goal by name with the `segment` tool -> `approach(pixels, prompt)` -> on a typed
exit, re-ground on the latest image and call again (receptacle pixels when the chunk asks for them, `verify_and_finish`
when the placement is done but the task has not terminated) until the task terminates, CHUNKACT_WALL_S seconds (default 600)
or CHUNKACT_MAX_CALLS chunk calls (default 20).  Trace in <output_dir>/no_planner_log.json.
"""
from __future__ import annotations

import json, os, sys, time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import executor as E  # noqa: E402,F401  (installs approach / verify_and_finish)
import language as L  # noqa: E402
from rpent.planner import codex as codex_mod  # noqa: E402
from rpent.planner.base import PlannerResult  # noqa: E402


def _sam3_pixels(toolkit, phrase, trace, shift_cols=0):
    """3 agentview pixels [row, col] on the object named `phrase`, from the segment tool on the LATEST image; tries the phrase,
    its short form and its last noun -> (pixels, how) or (None, reason)."""
    tried = []
    for pr in dict.fromkeys([phrase, L.short_phrase(phrase), (L.short_phrase(phrase) or phrase).split()[-1]]):
        if not pr:
            continue
        try:
            r = toolkit.execute_tool("segment", {"prompt": pr, "camera": "agentview", "step": -1}).result
        except Exception as ex:
            tried.append((pr, "error " + str(ex)[:120])); continue
        if not isinstance(r, dict) or r.get("found") is False or not r.get("box"):
            why = (r.get("error") or r.get("segmentation_error") or r.get("world_error")) if isinstance(r, dict) else None   # the tool's own reason:
            tried.append((pr, f"not found ({str(why)[:120]})" if why else "not found")); continue                          # a server error also arrives as found = False
        x1, y1, x2, y2 = [float(v) for v in r["box"]]
        cp = r.get("centroid_pixel")
        col, row = (float(cp[0]), float(cp[1])) if cp else ((x1 + x2) / 2, (y1 + y2) / 2)
        col += shift_cols
        d = max(3, int(min(x2 - x1, y2 - y1) * 0.15))
        px = [[int(row), int(col)], [int(row), int(min(col + d, 1023))], [int(min(row + d, 1023)), int(col)]]
        return px, f"sam3 '{pr}' score {round(float(r.get('score') or 0), 2)}"
    return None, "sam3: " + "; ".join(f"{a}: {b}" for a, b in tried)


def _no_planner_solve(self, *, system_prompt, user_message, toolkit, max_turns, **kw):
    """planner replaced by: SAM3 grounding of the goal's object (and receptacle when asked) + approach / verify_and_finish + a fixed
    retry policy (re-ground on the latest image and call again) until the task terminates, CHUNKACT_WALL_S seconds or CHUNKACT_MAX_CALLS calls."""
    out_dir = Path(toolkit._state_output_dir); t0 = time.time()
    obs = toolkit.execute_tool("view_env_state", {"step": 0}).result
    lang = os.environ.get("CHUNKACT_INSTRUCTION") or obs.get("task_language") or ""
    goals = L.all_goals(lang); wall = float(os.environ.get("CHUNKACT_WALL_S", "600")); max_calls = int(os.environ.get("CHUNKACT_MAX_CALLS", "20"))
    trace = [{"lang": lang, "goals": goals, "mode": "no planner: sam3 grounding + chunk + fixed retries", "wall_s": wall, "max_calls": max_calls}]
    done, calls, want, ex = set(), 0, None, None
    recv_px = None; last_px = {}
    def call(tool, args):                                      # run one chunk tool, log it in the trace -> (chunk report, task terminated?)
        nonlocal calls
        calls += 1
        r = toolkit.execute_tool(tool, args).result
        rep = r.get("chunkact") or {"exit": "error", "note": r.get("error")}
        trace.append({"call": calls, "tool": tool, "args": {k: v for k, v in args.items()}, "exit": rep.get("exit"), "note": (rep.get("note") or "")[:200],
                      "stages": rep.get("stages"), "done_goals": rep.get("done_goals"), "terminated": bool(r.get("terminated")), "t": round(time.time() - t0, 1)})
        return rep, bool(r.get("terminated"))
    while calls < max_calls and not toolkit.solved() and time.time() - t0 < wall:
        rem = [i for i, g in enumerate(goals) if i not in done and g["chunk"]]
        if not rem:                                            # everything the chunk covers is done but the task is not: redo the last placement
            rem = [i for i, g in enumerate(goals) if g["chunk"]][-1:]
            if not rem:
                trace.append({"stop": "no covered sub-goal"}); break
        gi = rem[0]
        if want:
            m = [i for i in rem if L.words(goals[i]["subject"] or "") & L.words(want)]
            gi = m[0] if m else gi
            want = None
        g = goals[gi]; args = {}
        if g["kind"] in ("place", "beside", "push"):
            px, how = _sam3_pixels(toolkit, g["subject"] or "", trace)
            trace.append({"ground": g["subject"], "how": how, "pixels": px})
            if px is None:
                break
            args = {"pixels": px, "prompt": L.short_phrase(g["subject"])}
            if recv_px is not None:
                args["receptacle_pixels"] = recv_px; recv_px = None
            last_px[gi] = px
        rep, term = call("approach", args)
        done = set(rep.get("done_goals") or []); ex = rep.get("exit")
        if term or toolkit.solved():
            break
        if ex in ("need_receptacle_pixels", "receptacle_rejected") and g.get("object"):
            shift = 0
            if g["kind"] == "beside":                          # "to the right of the plate" = image-right of its mask (no planner to judge the spot)
                shift = 180 if g.get("predicate") == "right_of" else -180
            rpx, rhow = _sam3_pixels(toolkit, g["object"], trace, shift_cols=shift)
            trace.append({"ground_receptacle": g["object"], "how": rhow, "pixels": rpx})
            if rpx is None:
                break
            recv_px = rpx; continue                            # same goal again, with the receptacle pixels
        if ex == "wrong_object_under_gripper":
            continue                                           # re-ground on the latest image; the chunk confirms when the pixels agree
        if ex in ("need_pixels", "subgoal_unverified"):
            want = ((rep.get("next") or {}).get("object")) or None; continue
        if ex in ("placed_not_terminated", "done_covered", "not_terminated", "delivered_unverified"):
            rep2, term2 = call("verify_and_finish", {}); ex = rep2.get("exit")
            if term2 or toolkit.solved():
                break
            continue                                           # still not done: the loop re-grounds and redoes the remaining / last goal
        continue                                               # grasp_failed, lost_*, carry_stalled, error ...: re-ground and call again
    ok = bool(toolkit.solved())
    trace.append({"solved": ok, "calls": calls, "elapsed_s": round(time.time() - t0, 1), "wall_hit": time.time() - t0 >= wall})
    json.dump(trace, open(out_dir / "no_planner_log.json", "w"), indent=1, default=str)
    return PlannerResult(finish_result={"status": "success" if ok else "failure", "summary": f"no-planner run: solved={ok} calls={calls}"},
                         stats={"total_input_tokens": 0, "total_output_tokens": 0, "turns_used": 0, "tool_calls": calls, "elapsed_s": round(time.time() - t0, 1)})


codex_mod.CodexPlanner.solve = _no_planner_solve

if __name__ == "__main__":
    from rpent.cli.main import main

    sys.exit(main())
