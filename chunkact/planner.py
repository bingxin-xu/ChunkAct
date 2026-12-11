#!/usr/bin/env python3
"""ChunkAct planner entry: the OFFICIAL Harness VLA planner (RPent, unchanged) + the chunk tools of chunkact/executor.py.

Differences from the official baseline, and nothing else:
  1. two more runtime tools, `approach` and `verify_and_finish` (executor.py), registered on the LIBERO toolkit;
  2. a prompt section that names them and says when to use them (text only: no task, scene or simulator information);
  3. auto-finish: when a chunk returns with `exit == "terminated"`, OR any runtime tool result reports the task terminated
     (the closing chunk `verify_and_finish` is then applied automatically), the finish is recorded from that tool result
     and the Codex turn is interrupted, so no further planner request is spent on auditing / confirming / finishing.
No planner-hygiene rules, no request cap of our own, no timeout of our own: those come from the official CLI flags.
Run through scripts/run_episode.sh.
"""
from __future__ import annotations

import asyncio, json, os, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / os.environ.get("CHUNKACT_RPENT_DIR", "rpent")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import executor  # noqa: E402,F401  (installs approach / verify_and_finish on the toolkit)
from rpent.planner import codex as _cx  # noqa: E402

_NAME_ANCHOR = "Use bare tool names in this prompt: `move_to`, `pi0_pick`,"
_BAR = "═" * 71
CHUNK_PROMPT = f"""{_BAR}
COMPOSITE TOOLS: approach, verify_and_finish
{_BAR}

This section OVERRIDES the primitive-only wording above for these two tools.

Two more structured tools belong to this runtime and are ALLOWED: `approach` and `verify_and_finish`. They are NOT
teleports: each one runs the same physical primitives you would call yourself (`move_to`, `move_pose`, `pi0_pick`,
`pi0_doubled`, `set_gripper`, `release`), checks every step from proprioception and returns ONE merged result (state,
images, report). Like the other runtime tools they are DEFERRED: load them with `tool_search` (query "rpent approach
verify_and_finish") before acting.

USE `approach` FIRST, right after reading the memory layers and guides and after `view_env_state({{"step": 0}})`:

1. Instruction with an object to pick: call `approach` with `pixels` = 1-5 `[row, col]` pixels on that object in
   `agentview_high.png` (1024x1024, same convention as `back_project`), or `prompt` = a plain visual phrase when exactly
   ONE such object is in the scene (never a brand or label name). If the instruction moves MORE THAN ONE object, point
   at the first one and give BOTH arguments: `pixels` on it and `prompt` = its name exactly as the instruction writes it.
   You do not need `back_project`, `segment` or `move_to` first.
   Instruction with nothing to pick (open a drawer, turn on the stove): call `approach` with no arguments.
   If the task language is a paraphrase (polite phrasing, synonyms, descriptions instead of object names), ALSO pass
   `instruction` = the same task rewritten in plain LIBERO form ("put the black bowl on the plate"); the tool parses that text.
   "push X to ..." or "put X to the right/left of ...": also pass `receptacle_pixels` (1-5 pixels on the spot where X
   must end up) - the tool cannot derive that zone itself.
2. The tool runs everything it can: the fixture steps of the instruction (open / close the drawer, turn on the stove),
   the grasp, the carry, the lowering, the release and the retreat, and continues with the next object of the
   instruction when it can find it by name. It stops where a precondition fails and says what to do next.
3. Read the report `chunkact.exit`:
   - `terminated`: the task is DONE. Nothing more to do: the finish is recorded for you.
   - `need_pixels`: call `approach` again with pixels on the object named in `chunkact.next` (and `prompt` = its name).
   - `need_receptacle_pixels`: call `approach` again with the same pixels AND `receptacle_pixels`.
   - `wrong_object_under_gripper`: look at the wrist image; if the gripper IS above the correct object call `approach`
     again with the SAME pixels (that confirms it and the grasp proceeds), otherwise `approach` again with better pixels.
   - `receptacle_rejected`: call `approach` again with `receptacle_pixels` on the surface where the object must rest.
   - anything else (`grasp_failed`, `lost_*`, `placed_not_terminated`, `not_covered`, `done_covered`, ...): the tool
     stopped there and the returned state and images are current; re-perceive and continue with the primitives (or
     with `approach` again for a remaining object).

For the sub-goals the tool covers, its call REPLACES the mandatory pre-task perception pass and the pre-grasp
localisation: the tool does that perception itself. Everything it reports as not covered (microwave, anything it says
it cannot derive) and any recovery is done with the primitives exactly as described above.

CLOSING: `verify_and_finish` REPLACES the audit-and-finish steps. When you believe the instruction is complete - after
your own primitives placed / pushed / opened something, or after a chunk stopped and you finished the rest - call
`verify_and_finish` (no arguments) instead of writing the audit file or calling `finish`. It re-checks the task
predicate, runs the memory's release-and-retreat rules if the predicate is still silent, and when the task is
terminated the finish is recorded for you (nothing else to write). If it returns `not_terminated`, read its note and the
images, then continue with `approach` or the primitives and call it again. Whenever ANY tool result already shows the
task terminated, the finish is recorded the same way: do not write an audit, do not call `finish`.
"""
_BANNER = r"═{20,}\n[^\n]*%s[^\n]*\n═{20,}\n"


def strip_memory(text: str) -> str:
    """CHUNKACT_MEMORY=none: the planner receives NOTHING that comes from memory. Removed from the
    rendered prompt: the MEMORY PROFILE section, the PROVEN LEVERS section (seed-0 lessons, per-task recipes, magic numbers
    that the official prompt embeds), the READ-MEMORY workflow step, the seed-0 reference sentences and every remaining
    "read the memory" phrase, and the three guides (they embed memory: READ THE AUTO-MEMORY, offsets, prompt ladder, calibration
    records). Nothing is added in their place. Rules, runtime and the remaining workflow steps stay."""
    if not text:
        return text
    m1 = re.search(_BANNER % "MEMORY PROFILE", text); m2 = re.search(_BANNER % "RUNTIME", text)
    if m1 and m2 and m2.start() > m1.start():
        text = text[:m1.start()] + text[m2.start():]
    blocks = re.split(r"(\n[ \t]*\n)", text)                 # keep separators
    out = []
    for b in blocks:
        bl = b.strip()
        drop = (bl.startswith("ALWAYS apply the manipulation offsets from memory")
                or re.match(r"\d+\.\s+READ EACH AVAILABLE LOCAL MEMORY LAYER", bl)
                or bl.startswith("If a layer is absent, state that explicitly"))
        if not drop:
            out.append(b)
    text = "".join(out)
    text = re.sub(r"\d+\.\s+READ THE GUIDES once each:\n(\s+- `robots/libero/guides/[^`]+`\n)+", "", text)   # the guides carry memory too
    text = text.replace("and the relevant memory/guides BEFORE", "BEFORE")
    text = text.replace("full schemas in the tool list/guides", "full schemas in the tool list")
    text = re.sub(r"Read the guides, then call", "Call", text)
    text = text.replace("Do NOT infer the task from object names, from sibling\n   recipes, or by guessing", "Do NOT infer the task from object names or by guessing")
    text = text.replace("right after reading the memory layers and guides and after", "right after")
    text = text.replace("runs the memory's release-and-retreat rules", "runs its release-and-retreat rules")
    text = re.sub(r"\s*Use the PROVEN LEVERS below to\s*\n?>?\s*get the single attempt right the first time\.", "", text)
    text = re.sub(r"Read matching memory and available\s+seed-0 references for the current task and scene, then localize", "Then localize", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


CHUNK_BEGIN_NOTE = ("\"localize the target\" means: load and call `approach` (pixels on `agentview_high.png`, or a plain visual "
                    "phrase; no arguments for an instruction with nothing to pick) - see COMPOSITE TOOL above. Use `back_project` / "
                    "`segment` / `move_to` / `pi0_pick` directly only when `approach` reports that it stopped.")


def with_chunk_tools(prompt: str) -> str:
    """the official prompt plus the chunk-tool section.  With CHUNKACT_MEMORY=none (memory-free test time, set by
    scripts/run_episode.sh) every memory-derived part of the prompt is removed and only the object descriptions are added."""
    if not prompt or "COMPOSITE TOOL: approach" in prompt:
        return prompt
    if _NAME_ANCHOR in prompt:
        prompt = prompt.replace(_NAME_ANCHOR, "Use bare tool names in this prompt: `approach`, `verify_and_finish`, `move_to`, `pi0_pick`,", 1)
    else:
        print("[chunkact] WARNING: tool-name anchor not found in the system prompt; only the appended section names the tools", flush=True)
    out = prompt.rstrip("\n") + "\n\n" + CHUNK_PROMPT
    if os.environ.get("CHUNKACT_MEMORY", "0") == "none":                                 # object descriptions only: chunkact/object_appearance.md
        out = strip_memory(out) + "\n\n" + (Path(__file__).resolve().parent / "object_appearance.md").read_text().strip() + "\n"
    return out


_orig_solve = _cx.CodexPlanner.solve


def _solve_with_chunk_tools(self, *, system_prompt, user_message, **kw):
    """CodexPlanner.solve with the chunk-tool section added to the prompt (and memory removed under CHUNKACT_MEMORY=none)."""
    if os.environ.get("CHUNKACT_MEMORY", "0") == "none" and user_message:
        user_message = strip_memory(user_message)
    if system_prompt:
        system_prompt = with_chunk_tools(system_prompt)
        if user_message and CHUNK_BEGIN_NOTE not in user_message:
            user_message = user_message.rstrip("\n") + "\n\n" + CHUNK_BEGIN_NOTE + "\n"
    else:
        user_message = with_chunk_tools(user_message)
        if user_message and CHUNK_BEGIN_NOTE not in user_message:
            user_message = user_message + "\n" + CHUNK_BEGIN_NOTE + "\n"
    return _orig_solve(self, system_prompt=system_prompt, user_message=user_message, **kw)


_cx.CodexPlanner.solve = _solve_with_chunk_tools

# ---- auto-finish: a chunk that saw `terminated` ends the episode without another planner request -----------------------
_CHUNK_TOOLS = ("approach", "verify_and_finish")
_orig_capture = _cx._Recorder._maybe_capture_finish


def _chunk_result_terminated(item, any_tool=False):
    """the chunk report inside a completed tool item.  The Codex item wraps the MCP result as content blocks whose text is
    itself a JSON MCP result (content blocks again) whose text is the tool's JSON payload: unwrap up to 4 levels.
    any_tool: for an ordinary runtime tool, the payload is the captured env state; `terminated: true` there means the LIBERO
    predicate fired during that primitive - the closing chunk's "already terminated" branch applies without another request."""
    data = _cx._jsonable(item)
    node = data.get("result") if isinstance(data, dict) else None
    for _ in range(4):
        if isinstance(node, str):
            try:
                node = json.loads(node)
            except Exception:
                return None
        if isinstance(node, dict):
            if isinstance(node.get("chunkact"), dict):
                return node["chunkact"] if node["chunkact"].get("exit") == "terminated" else None
            if any_tool and node.get("terminated") is True and not node.get("truncated"):
                return {"exit": "terminated", "note": "verify_and_finish: the task terminated inside this primitive (auto-applied)"}
            content = node.get("content")
            if isinstance(content, list):
                texts = [b.get("text") for b in content if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str)]
                node = texts[0] if texts else None
                continue
        return None
    return None


_NEVER_FINISH = ("finish", "view_env_state", "view_camera_meta", "reset", "env", "task", "suite", "seed", "segment", "sam3", "molmo", "back_project")


def _capture_with_chunks(self, name, item):
    """record the finish and interrupt the planner turn as soon as a tool result shows the task terminated."""
    if self.finish_result is None and name.lower() not in _NEVER_FINISH:
        rep = _chunk_result_terminated(item, any_tool=name.lower() not in _CHUNK_TOOLS)
        if rep is not None:
            self.finish_result = {"_finish": True, "status": "success",
                                  "summary": f"auto-finish: the task terminated inside `{name}` ({rep.get('note', '')[:120]})",
                                  "auto_finish": True}
            turn = getattr(self, "_chunkact_turn", None)                       # dashboard path (async turn)
            state = getattr(self, "_chunkact_state", None)                     # CLI path: _run_session thread, sync turn in state["turn"]
            try:
                if turn is not None:
                    asyncio.get_event_loop().create_task(turn.interrupt())
                elif state is not None and state.get("turn") is not None:
                    state["turn"].interrupt()                                # same call the official max-turns limit makes on this path
                else:
                    print("[chunkact] auto-finish recorded but no turn handle to interrupt", flush=True)
            except Exception as e:
                if "no active turn" not in str(e):
                    print(f"[chunkact] could not interrupt the turn after auto-finish: {e}", flush=True)
            return
    return _orig_capture(self, name, item)


_cx._Recorder._maybe_capture_finish = _capture_with_chunks
_orig_run_session = _cx.CodexPlanner._run_session


def _run_session_with_state(self, prompt, output_path, raw_stream_path, last_message_path, recorder, state, mcp_url, input_queue=None):
    """hand the session state (which holds the live turn) to the recorder, so the auto-finish can interrupt the turn."""
    recorder._chunkact_state = state                                           # the CLI path keeps the live turn in state["turn"]
    return _orig_run_session(self, prompt, output_path, raw_stream_path, last_message_path, recorder, state, mcp_url, input_queue)


_cx.CodexPlanner._run_session = _run_session_with_state
_orig_consume = _cx._CodexDashboardSession._consume_turn


async def _consume_with_turn(self, turn, done):
    """the same for the dashboard path: give the recorder the live turn."""
    self._recorder._chunkact_turn = turn
    return await _orig_consume(self, turn, done)


_cx._CodexDashboardSession._consume_turn = _consume_with_turn

if __name__ == "__main__":
    from rpent.cli.main import main

    sys.exit(main())
